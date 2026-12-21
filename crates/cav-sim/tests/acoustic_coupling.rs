//! `TASK-S31-15`: Acoustic infrasound physical coupling (`docs/research/audio.md` §§4.3, 4.4, 5.4,
//! `SA-15b`–`SA-15d`).
//!
//! Verifies end-to-end through `cav_sim::read`, `cav_core::acoustics`, and `cav_core::forward`:
//! - Single `SoundEmitterSpec` power `W` shared with audio waveform generation (`SA-15b`),
//! - Engine forward gradient read of a monopole's signed `delta_rho = p / c^2` matching exact
//!   shell-theorem `T_rr = 2 G M / d^3 - 4 pi G rho(d)` (`RadialTrr`) and `T_tt = -G M / d^3`
//!   (`TransverseTtt`) plus Poisson trace `T_rr + 2 T_tt = -4 pi G rho` and signed octree sidecar
//!   (`AcousticMassOctree` + `AcousticMassOctreeLedger`, `SA-15c`),
//! - Bit-identical `to_bits()` equality across all tower channels when acoustic physics is off (`SA-15d`),
//! - All 4 paired failing controls: isothermal sound speed, peak-as-RMS, `2 G M / d^3` alone without
//!   `-4 pi G rho(d)`, and non-zero residue when off.

use cav_core::Vec3;
use cav_core::acoustics::{
    AcousticMassOctree, AcousticMassOctreeLedger, AcousticMediumState, GradientComponent, GradientLaw,
    INFRA_BANDS, MonopoleWave,
};
use cav_core::constants::BIG_G;
use cav_core::forward::{Channel, Instrument, Reader};
use cav_core::time::Time;

const TWO_PI: f64 = std::f64::consts::TAU;
const FOUR_PI: f64 = 4.0 * std::f64::consts::PI;
use cav_sim::read::{
    self, AcousticCouplingControl, SourceId, gradiometer_sensitivity, phase_to_gradient_s2, reading,
    reading_with_acoustic_control, signal, signal_with_acoustic_control, sources,
};
use cav_sim::{
    EmitterDirectivity, EmitterGainLaw, EmitterPlacement, SceneSpec, SoundEmitterKind, SoundEmitterSpec,
    TowerSpec, dev,
};
use cav_validate::Measured;

fn infrasound_monopole_emitter(
    label: &str,
    position: [f64; 3],
    freq_hz: f64,
    power_w: f64,
    physical_coupling: bool,
) -> SoundEmitterSpec {
    SoundEmitterSpec {
        label: label.into(),
        placement: EmitterPlacement::World { position },
        kind: SoundEmitterKind::Tone { frequency_hz: freq_hz, phase_turns: 0.0 },
        power_w,
        band_power_w: None,
        infra_power_w: None,
        physical_coupling,
        directivity: EmitterDirectivity::Monopole,
        gain_law: EmitterGainLaw::FreeField,
    }
}

fn gradient_probe_scene(
    freq_hz: f64,
    power_w: f64,
    emitter_pos: [f64; 3],
    physical_coupling: bool,
) -> (SceneSpec, f64) {
    let mut scene = dev::void();
    scene.duration = 2.0;
    // Compact vertical gradiometer (`2T = 0.01 s`, `Δr = 0.1 m`, `1` kick) with symmetric launch so
    // finite flight-averaging and baseline corrections are < 2e-4 at `1.0 Hz` and `d = 100 m`.
    scene.array.instrument.half_sequence = 0.005;
    scene.array.instrument.ifo_separation = 0.1;
    scene.array.instrument.kicks = 1;
    scene.array.instrument.cycle = 0.5;
    let inst = scene.array.instrument.instrument();
    scene.array.instrument.launch_velocity = inst.symmetric_launch();
    let inst = scene.array.instrument.instrument();
    scene.array.towers = vec![TowerSpec::at("probe", [0.0, 0.0, 0.0])];
    scene.emitters =
        vec![infrasound_monopole_emitter("monopole", emitter_pos, freq_hz, power_w, physical_coupling)];
    scene.validate().unwrap();
    let (_, centroid_z) = gradiometer_sensitivity(&inst);
    (scene, centroid_z)
}

cav_validate::case! {
    test: validation_sa15c_monopole_shell_gradient_and_sidecar,
    name: "audio.coupling_sa15c",
    subsystem: "audio",
    slice: "S31",
    reference: ClosedForm,
    against: "SA-15c: engine gradient read (cav_sim::read) and signed delta_rho octree sidecar (AcousticMassOctree) of a monopole match exact shell-theorem T_rr = 2 G M / d^3 - 4 pi G rho(d) (RadialTrr) and T_tt = -G M / d^3 (TransverseTtt) within ledger/quadrature; control 2 G M / d^3 alone fails",
    unit: Relative,
    tolerance: 1e-3,
    measure: {
        let medium = AcousticMediumState::standard_20c();
        let d = 100.0_f64;
        let readout_t = Time::from_seconds(0.3 / TWO_PI + 0.005);
        let t_mid = Time::from_seconds(0.3 / TWO_PI);

        // Build probe scene first to obtain exact gradiometer centroid height `centroid_z`.
        let (_, centroid_z) = gradient_probe_scene(1.0, 1.0, [0.0, 0.0, 0.0], true);
        let mut worst_rel = 0.0_f64;
        let mut max_ctrl3_err = 0.0_f64;

        for &(freq_hz, phase_sec_num) in &[(1.0_f64, 0.3_f64), (1.0_f64, 1.7_f64), (0.1_f64, 0.3_f64), (0.1_f64, 1.7_f64)] {
            let readout_eval = Time::from_seconds(phase_sec_num / (TWO_PI * freq_hz) + 0.005);
            let t_eval = Time::from_seconds(phase_sec_num / (TWO_PI * freq_hz));
            // Choose power W so p_rms(d) = 1.0 Pa.
            let w = (FOUR_PI * d * d * 1.0) / medium.impedance_rayl();
            let wave = MonopoleWave::new(Vec3::ZERO, w, freq_hz);
            let exact = wave.gradient_at(BIG_G, d, t_eval);
            let grad_amp = exact.t_rr_s2.abs().max(exact.t_tt_s2.abs());

            // 1. Radial component (`GradientComponent::RadialTrr`): source displaced along -Z from centroid.
            let (rad_scene, _) = gradient_probe_scene(freq_hz, w, [0.0, 0.0, centroid_z - d], true);
            let rad_inst = rad_scene.array.instrument.instrument();
            let rad_sig = read::signal_at(&rad_scene, vec![readout_eval]).unwrap();
            assert!(rad_sig.settled, "radial acoustic signal must settle");
            let engine_trr =
                phase_to_gradient_s2(&rad_inst, rad_sig.channel(0, Channel::Gradiometer)[0]).unwrap();
            let shell_trr = exact.component_s2(GradientComponent::RadialTrr, GradientLaw::ShellWithLocalDensity);
            let rel_trr = (engine_trr - shell_trr).abs() / grad_amp;
            assert!(
                rel_trr <= 1.0e-3,
                "SA-15c RadialTrr f={freq_hz} t={phase_sec_num}: engine={engine_trr:e} vs shell={shell_trr:e} (rel={rel_trr:e})"
            );
            worst_rel = worst_rel.max(rel_trr);

            // Control 3: `2 G M / d^3` alone (omitting `-4 pi G delta_rho(d)`) MUST fail against engine read.
            let ctrl3_trr = exact.component_s2(GradientComponent::RadialTrr, GradientLaw::OmitLocalDensityControl);
            let ctrl3_err = (engine_trr - ctrl3_trr).abs() / grad_amp;
            assert!(
                ctrl3_err > 0.01,
                "control 3 (2GM/d^3 alone) must fail significantly at f={freq_hz}: {ctrl3_err:e}"
            );
            max_ctrl3_err = max_ctrl3_err.max(ctrl3_err);

            // 2. Transverse component (`GradientComponent::TransverseTtt`): source displaced along +X at z = centroid_z.
            let (trans_scene, _) = gradient_probe_scene(freq_hz, w, [d, 0.0, centroid_z], true);
            let trans_sig = read::signal_at(&trans_scene, vec![readout_eval]).unwrap();
            assert!(trans_sig.settled, "transverse acoustic signal must settle");
            let engine_ttt =
                phase_to_gradient_s2(&rad_inst, trans_sig.channel(0, Channel::Gradiometer)[0]).unwrap();
            let shell_ttt = exact.component_s2(GradientComponent::TransverseTtt, GradientLaw::ShellWithLocalDensity);
            let rel_ttt = (engine_ttt - shell_ttt).abs() / grad_amp;
            assert!(
                rel_ttt <= 1.0e-3,
                "SA-15c TransverseTtt f={freq_hz} t={phase_sec_num}: engine={engine_ttt:e} vs shell={shell_ttt:e} (rel={rel_ttt:e})"
            );
            worst_rel = worst_rel.max(rel_ttt);

            // 3. Poisson trace identity from engine-recovered tensor components:
            //    T_rr + 2 * T_tt + 4 * pi * G * delta_rho(d) == 0.
            let trace_engine = engine_trr + 2.0 * engine_ttt;
            let trace_expected = -FOUR_PI * BIG_G * exact.delta_rho_kg_m3;
            let trace_rel = (trace_engine - trace_expected).abs() / grad_amp;
            assert!(
                trace_rel <= 1.0e-3,
                "SA-15c trace f={freq_hz}: engine={trace_engine:e} vs -4piGrho={trace_expected:e}"
            );
        }

        // 4. Signed `delta_rho = p / c^2` octree sidecar verification (`AcousticMassOctree` & `Summary::bound`).
        let d_oct = 16.0_f64;
        let w_oct = (FOUR_PI * d_oct * d_oct * 1.0) / medium.impedance_rayl();
        let mut oct_inst = Instrument::aion10();
        oct_inst.half_sequence = 0.005;
        oct_inst.ifo_separation = 0.1;
        oct_inst.kicks = 1.0;
        oct_inst.launch_velocity = oct_inst.symmetric_launch();
        let (_, oct_centroid) = gradiometer_sensitivity(&oct_inst);
        let reader = Reader::new(oct_inst);
        let tower_rad = Vec3::new(0.0, 0.0, d_oct - oct_centroid);
        let wave_oct = MonopoleWave::new(Vec3::ZERO, w_oct, 5.0);
        let oct_exact_tree = AcousticMassOctree::from_monopole_ball(
            &wave_oct,
            t_mid,
            24.0,
            2.0,
            0.5,
            Vec3::new(0.0, 0.0, d_oct),
            3.0,
        )
        .unwrap()
        .with_node_tolerance(0.0);
        let oct_multipole = oct_exact_tree.clone().with_node_tolerance(1.0e-12);
        let leaf_audited = reader.read_to(tower_rad, &oct_exact_tree, readout_t, 1.0e-12);
        let mul_audited = reader.read_to(tower_rad, &oct_multipole, readout_t, 1.0e-12);
        let ledger_read = reader.read(tower_rad, &AcousticMassOctreeLedger(&oct_multipole), readout_t);
        let mul_err = (mul_audited.reading.gradiometer(oct_inst.sign)
            - leaf_audited.reading.gradiometer(oct_inst.sign))
        .abs();
        let oct_ledger_rad = ledger_read.lower + ledger_read.upper + 1.0e-15;
        assert!(
            mul_err <= oct_ledger_rad,
            "octree multipole error {mul_err:e} exceeds Summary::bound ledger {oct_ledger_rad:e}"
        );

        let oct_grad = phase_to_gradient_s2(&oct_inst, leaf_audited.reading.gradiometer(oct_inst.sign)).unwrap();
        let exact_oct_grad = wave_oct.gradient_at(BIG_G, d_oct, t_mid);
        let oct_rel = (oct_grad - exact_oct_grad.t_rr_s2).abs() / exact_oct_grad.t_rr_s2.abs();
        assert!(oct_rel < 0.02, "octree T_rr rel={oct_rel:e} >= 2 %");

        eprintln!(
            "SA-15c: worst_kinematic_rel={worst_rel:e}, ctrl3_max_err={max_ctrl3_err:.3}x, \
             oct_mul_err={mul_err:e} <= ledger={oct_ledger_rad:e}, oct_vs_shell={oct_rel:.4}"
        );
        assert!(max_ctrl3_err > 0.45, "peak control 3 error too small: {max_ctrl3_err}");
        Measured::Error(worst_rel)
    },
}

cav_validate::case! {
    test: validation_sa15d_acoustic_off_is_bit_identical,
    name: "audio.coupling_sa15d",
    subsystem: "audio",
    slice: "S31",
    reference: Exact,
    against: "SA-15d: with acoustic physical coupling off, signal and reading (lower, upper, gradiometer, estimate, settled, warnings) are bit-identical (0 differing bits) to a scene without audio; control non-zero residue fails",
    unit: Count,
    tolerance: 0.0,
    measure: {
        let base = dev::superposition();
        assert!(base.emitters.is_empty());
        let base_sig = signal(&base).unwrap();
        let base_read = reading(&base, Time::from_seconds(2.73), &|| false).unwrap();

        let mut with_audio_off = base.clone();
        with_audio_off.emitters = vec![
            infrasound_monopole_emitter("infra-off", [1.5, -2.0, 1.0], 1.0, 2.5, false),
            SoundEmitterSpec {
                label: "audible-only".into(),
                placement: EmitterPlacement::World { position: [-1.0, 3.0, 1.2] },
                kind: SoundEmitterKind::Tone { frequency_hz: 440.0, phase_turns: 0.0 },
                power_w: 0.2,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
        ];
        with_audio_off.validate().unwrap();
        assert!(sources(&with_audio_off).iter().all(|s| !matches!(s, SourceId::Emitter(_))));

        let off_sig = signal(&with_audio_off).unwrap();
        let off_sig_ctrl = signal_with_acoustic_control(&with_audio_off, false, AcousticCouplingControl::Physical).unwrap();
        let off_read = reading(&with_audio_off, Time::from_seconds(2.73), &|| false).unwrap();
        let off_read_ctrl = reading_with_acoustic_control(
            &with_audio_off,
            Time::from_seconds(2.73),
            false,
            AcousticCouplingControl::Physical,
        )
        .unwrap();

        let count_diff = |a: &[f64], b: &[f64]| -> usize {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
        };
        let mut differing = 0usize;
        for sig in [&off_sig, &off_sig_ctrl] {
            differing += count_diff(&base_sig.lower, &sig.lower);
            differing += count_diff(&base_sig.upper, &sig.upper);
            differing += count_diff(&base_sig.gradiometer, &sig.gradiometer);
            differing += usize::from(base_sig.estimate.to_bits() != sig.estimate.to_bits());
            differing += usize::from(base_sig.settled != sig.settled);
            differing += usize::from(base_sig.warnings != sig.warnings);
        }
        for rd in [&off_read, &off_read_ctrl] {
            assert_eq!(base_read.towers.len(), rd.towers.len());
            for (a, b) in base_read.towers.iter().zip(&rd.towers) {
                differing += usize::from(a.lower.to_bits() != b.lower.to_bits());
                differing += usize::from(a.upper.to_bits() != b.upper.to_bits());
                differing += usize::from(a.gradiometer.to_bits() != b.gradiometer.to_bits());
            }
            differing += usize::from(base_read.estimate.to_bits() != rd.estimate.to_bits());
            differing += usize::from(base_read.settled != rd.settled);
            differing += usize::from(base_read.warnings != rd.warnings);
        }

        // Paired failing control 4: residue when off breaks bit-identity (signal & reading).
        let leaky_off = signal_with_acoustic_control(
            &with_audio_off,
            false,
            AcousticCouplingControl::NonZeroResidueWhenOffControl,
        )
        .unwrap();
        let leaky_read = reading_with_acoustic_control(
            &with_audio_off,
            Time::from_seconds(2.73),
            false,
            AcousticCouplingControl::NonZeroResidueWhenOffControl,
        )
        .unwrap();
        let ctrl4_diff = count_diff(&base_sig.gradiometer, &leaky_off.gradiometer);
        assert!(ctrl4_diff > 0, "control 4 (non-zero residue when off) must fail bit-identity");
        assert_ne!(leaky_read.towers[0].gradiometer.to_bits(), base_read.towers[0].gradiometer.to_bits());

        // Control: switching physical_coupling ON produces non-zero physical phase shift.
        let mut with_audio_on = with_audio_off;
        with_audio_on.emitters[0].physical_coupling = true;
        assert!(sources(&with_audio_on).iter().any(|s| matches!(s, SourceId::Emitter(0))));
        let on_sig = signal(&with_audio_on).unwrap();
        assert!(count_diff(&base_sig.gradiometer, &on_sig.gradiometer) > 0);

        eprintln!("SA-15d: off_differing_bits={differing}, ctrl4_leaky_bits={ctrl4_diff}");
        Measured::Error(differing as f64)
    },
}

#[test]
fn sa15_moving_body_emitter_controls_and_shifted_scene_precision_far_hold() {
    let mut scene = dev::pass();
    scene.emitters = vec![SoundEmitterSpec {
        label: "moving-infra".into(),
        placement: EmitterPlacement::Body { body: scene.bodies[0].label.clone() },
        kind: SoundEmitterKind::Tone { frequency_hz: 1.0, phase_turns: 0.0 },
        power_w: 10.0,
        band_power_w: None,
        infra_power_w: Some({
            let mut b = [0.0; INFRA_BANDS];
            b[3] = 6.0;
            b[4] = 4.0;
            b
        }),
        physical_coupling: true,
        directivity: EmitterDirectivity::Monopole,
        gain_law: EmitterGainLaw::FreeField,
    }];
    scene.validate().unwrap();

    let emitter_diff = |s: &SceneSpec, ctrl: AcousticCouplingControl| -> Vec<f64> {
        let on = signal_with_acoustic_control(s, true, ctrl).unwrap();
        let off = signal_with_acoustic_control(s, false, AcousticCouplingControl::Physical).unwrap();
        assert!(on.settled && off.settled);
        on.gradiometer.iter().zip(&off.gradiometer).map(|(a, b)| a - b).collect()
    };

    let near_em = emitter_diff(&scene, AcousticCouplingControl::Physical);
    let peak = near_em.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(peak > 1.0e-18, "moving infrasound emitter should produce measurable phase: {peak:e}");

    // Also match direct `SourceId::Emitter(0)` contribution vs `on - off` (within linear superposition).
    let shots_near = read::shots(&scene).unwrap();
    let contrib = read::contribution(&scene, SourceId::Emitter(0), &shots_near, &|| false).unwrap();
    assert!(contrib.settled);
    let contrib_diff =
        contrib.gradiometer.iter().zip(&near_em).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs())) / peak;
    assert!(contrib_diff < 1.0e-8, "SourceId::Emitter(0) vs on-off diff: {contrib_diff:e}");

    // Precision-far invariance under dyadic shift `10^4 m`.
    let far_scene = scene.shifted([8192.0, -4096.0, 2048.0]).unwrap();
    let far_em = emitter_diff(&far_scene, AcousticCouplingControl::Physical);
    let worst_shift_rel = near_em.iter().zip(&far_em).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs())) / peak;
    assert!(worst_shift_rel < 1.0e-11, "precision-far shift error {worst_shift_rel:e} >= 1e-11");

    // Control 1 & 2 on the moving engine path:
    // - Isothermal `c_iso = c_ad / sqrt(gamma)` yields significant density/phase overshoot (> 25 %).
    let iso_em = emitter_diff(&scene, AcousticCouplingControl::IsothermalSoundSpeedControl);
    let iso_peak = iso_em.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let iso_ratio = iso_peak / peak;
    assert!(iso_ratio > 1.25, "control 1 isothermal overshoot must exceed 25%: {iso_ratio}");

    // - Peak-as-RMS scales `p` and therefore phase linearly by exactly sqrt(2) (2x intensity).
    let peak_em = emitter_diff(&scene, AcousticCouplingControl::PeakInsteadOfRmsControl);
    let peak_amp = peak_em.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(((peak_amp / peak) - std::f64::consts::SQRT_2).abs() < 1.0e-11);
}
