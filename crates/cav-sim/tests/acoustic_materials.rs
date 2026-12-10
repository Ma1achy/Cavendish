//! Verification and paired failing-control tests for acoustic material data (`TASK-S31-01`,
//! `docs/research/audio.md` §2.2, `SA-3`, `docs/slices/S31/TASK-S31-01-report.md`).

use cav_sim::materials::{
    self, AcousticMaterialError, DEFAULT_MAX_TL_DB, EAR_BAND_CENTRES_HZ, EAR_BANDS, MAX_TL_LIMIT_DB,
    MaterialSpec, find, library, limp_mass_law_tl_db,
};
use cav_sim::world::store::WorldKeys;
use cav_sim::{BodySpec, Motion, ShapeKind, ShapeSpec, dev, read};

/// 64-point midpoint quadrature of energy transmission `tau(f) = 10^(-TL(f)/10)` over one octave
/// `[centre_hz / sqrt(2), centre_hz * sqrt(2)]`, returned as effective band transmission loss
/// `-10 * lg(mean_tau)` (`dB`).
fn octave_band_average_tl_db(mat: &MaterialSpec, thickness_m: f64, centre_hz: f64) -> f64 {
    let root2 = 2.0_f64.sqrt();
    let f_lo = centre_hz / root2;
    let f_hi = centre_hz * root2;
    let n = 64usize;
    let df = (f_hi - f_lo) / (n as f64);
    let mut tau_sum = 0.0;
    for i in 0..n {
        let f = f_lo + ((i as f64) + 0.5) * df;
        let tl = mat.transmission_loss_db(thickness_m, f).unwrap();
        tau_sum += 10.0_f64.powf(-0.1 * tl);
    }
    -10.0 * (tau_sum / (n as f64)).log10()
}

#[test]
fn sa3_band_level_below_half_coincidence_matches_mass_law_and_impedance_control_fails() {
    let concrete = find(&[], "concrete").unwrap();
    let brick = find(&[], "brick").unwrap();
    let glass = find(&[], "glass").unwrap();
    let steel = find(&[], "steel").unwrap();

    // Every octave band whose upper edge (or centre) sits below f_c / 2 across four slabs:
    // - 6 mm glass: f_c = 1 995.0 Hz, f_c / 2 = 997.5 Hz -> bands 63, 125, 250, 500 Hz
    // - 3 mm steel: f_c = 4 104.3 Hz, f_c / 2 = 2 052.1 Hz -> bands 63 .. 1 000 Hz (full octave <= f_c/2)
    //   and 2 000 Hz centre (< f_c / 2)
    // - 110 mm brick: f_c = 209.4 Hz, f_c / 2 = 104.7 Hz -> 63 Hz band
    // - 40 mm concrete: f_c = 449.9 Hz, f_c / 2 = 225.0 Hz -> 63, 125 Hz bands
    let mut worst_centre_diff_db = 0.0_f64;
    let mut worst_band_avg_diff_db = 0.0_f64;
    let root2 = 2.0_f64.sqrt();

    for (name, mat, h) in [
        ("glass 6 mm", glass, 0.006),
        ("steel 3 mm", steel, 0.003),
        ("brick 110 mm", brick, 0.11),
        ("concrete 40 mm", concrete, 0.04),
    ] {
        let fc = mat.coincidence_frequency_hz(h).unwrap();
        let half_fc = 0.5 * fc;
        let band_tls = mat.band_transmission_loss_db(h).unwrap();
        let mut checked = 0usize;
        for (b, &f) in EAR_BAND_CENTRES_HZ.iter().enumerate() {
            if f < half_fc {
                let mass_db = mat.limp_mass_law_tl_db(h, f).unwrap();
                if mass_db < DEFAULT_MAX_TL_DB {
                    let diff = (band_tls[b] - mass_db).abs();
                    worst_centre_diff_db = worst_centre_diff_db.max(diff);
                    assert!(
                        diff <= 0.5,
                        "{name} at {f} Hz (< f_c/2 = {half_fc:.1} Hz): slab {0:.3} dB vs mass law {mass_db:.3} dB",
                        band_tls[b]
                    );
                    checked += 1;
                }
                if f * root2 <= half_fc && mass_db + 3.0 < DEFAULT_MAX_TL_DB {
                    let avg_db = octave_band_average_tl_db(mat, h, f);
                    let avg_diff = (avg_db - mass_db).abs();
                    worst_band_avg_diff_db = worst_band_avg_diff_db.max(avg_diff);
                    assert!(
                        avg_diff <= 0.5,
                        "{name} octave {f} Hz average {avg_db:.3} dB vs mass law {mass_db:.3} dB (diff {avg_diff:.3} dB)"
                    );
                }
            }
        }
        assert!(checked >= 1, "{name} must have at least one audible band below f_c / 2");
    }

    // 200 mm concrete has f_c = 89.98 Hz (f_c / 2 = 44.99 Hz): check sub-45 Hz frequencies directly.
    let fc_c200 = concrete.coincidence_frequency_hz(0.20).unwrap();
    for &f in &[16.0, 25.0, 31.5, 40.0] {
        assert!(f < 0.5 * fc_c200);
        let tl_slab = concrete.transmission_loss_db(0.20, f).unwrap();
        let tl_mass = concrete.limp_mass_law_tl_db(0.20, f).unwrap();
        let diff = (tl_slab - tl_mass).abs();
        worst_centre_diff_db = worst_centre_diff_db.max(diff);
        assert!(diff <= 0.5, "200 mm concrete at {f} Hz: {tl_slab:.3} vs {tl_mass:.3} dB");
    }

    // C1 rule-of-thumb cross-check (`docs/research/audio/audio_materials.py` C1):
    // 200 mm concrete (`m'' = 480 kg/m²`) matches `20 lg(f m'') - 42.4 dB` within 0.3 dB over 0.5..4 kHz.
    let m_c200 = concrete.density * 0.20;
    let mut worst_rule_diff_db = 0.0_f64;
    for &f in &[500.0, 1_000.0, 2_000.0, 4_000.0] {
        let exact_mass = limp_mass_law_tl_db(m_c200, f).unwrap();
        let rule_of_thumb = 20.0 * (f * m_c200).log10() - 42.4;
        worst_rule_diff_db = worst_rule_diff_db.max((exact_mass - rule_of_thumb).abs());
    }
    assert!(worst_rule_diff_db <= 0.3, "rule-of-thumb diff {worst_rule_diff_db:.3} dB > 0.3 dB");

    // Failing control arm (SA-3 / C1): half-space impedance mismatch alone on 200 mm concrete at
    // 500 Hz gives 37.3 dB against the mass law's 65.2 dB (~27.9 dB off, failing <= 0.5 dB).
    let slab_c200 = concrete.elastic_slab(0.20).unwrap();
    let tl_half_c200 = slab_c200.half_space_impedance_tl_db();
    let tl_mass_c200_500 = concrete.limp_mass_law_tl_db(0.20, 500.0).unwrap();
    let half_space_err_db = (tl_mass_c200_500 - tl_half_c200).abs();

    eprintln!(
        "SA-3a: worst_centre_diff={worst_centre_diff_db:.4} dB, worst_octave_avg_diff={worst_band_avg_diff_db:.4} dB, \
         c1_rule_diff={worst_rule_diff_db:.3} dB; control half_space_500Hz={tl_half_c200:.2} dB vs mass_law={tl_mass_c200_500:.2} dB (off by {half_space_err_db:.2} dB)"
    );
    assert!(
        half_space_err_db > 27.0 && (half_space_err_db - 27.9).abs() < 0.3,
        "control (half-space impedance) must be ~27.9 dB off at 500 Hz, got {half_space_err_db:.2} dB"
    );
}

#[test]
fn sa3_coincidence_frequency_and_sharp_damping_dip_hold_and_controls_fail() {
    let c0 = 343.2_f64;
    let cases = [
        ("concrete", 0.20, (60.0, 120.0)),
        ("brick", 0.11, (170.0, 250.0)),
        ("glass", 0.006, (1_800.0, 2_300.0)),
        ("steel", 0.003, (3_800.0, 4_400.0)),
        ("lead", 0.010, (4_500.0, 5_300.0)),
    ];

    let mut worst_fc_rel_err = 0.0_f64;
    for (label, h, (lo_hz, hi_hz)) in cases {
        let mat = find(&[], label).unwrap();
        let fc = mat.coincidence_frequency_hz(h).unwrap();
        let e = mat.young.unwrap();
        let nu = mat.poisson.unwrap();
        let m_areal = mat.density * h;
        let b_ref = e * h.powi(3) / (12.0 * (1.0 - nu * nu));
        let fc_ref = (c0 * c0 / (2.0 * std::f64::consts::PI)) * (m_areal / b_ref).sqrt();
        let rel_err = ((fc - fc_ref) / fc_ref).abs();
        worst_fc_rel_err = worst_fc_rel_err.max(rel_err);
        assert!(rel_err <= 0.02, "{label} f_c {fc:.2} Hz missed {fc_ref:.2} Hz by {rel_err:.4}");
        assert!(
            (lo_hz..=hi_hz).contains(&fc),
            "{label} ({h} m) f_c = {fc:.1} Hz outside textbook window [{lo_hz}, {hi_hz}] Hz"
        );
    }

    // Above f_c / 2: Sharp coincidence damping dip at f = f_c and +9 dB/octave rise above f_c.
    let glass = find(&[], "glass").unwrap();
    let fc_glass = glass.coincidence_frequency_hz(0.006).unwrap();
    let sharp_at_fc = glass.uncapped_transmission_loss_db(0.006, fc_glass).unwrap();
    let sharp_at_2fc = glass.uncapped_transmission_loss_db(0.006, 2.0 * fc_glass).unwrap();
    let limp_at_fc = glass.limp_mass_law_tl_db(0.006, fc_glass).unwrap();
    let rise_per_octave = sharp_at_2fc - sharp_at_fc;
    let expected_9db = 30.0 * 2.0_f64.log10(); // 9.0309 dB/octave
    assert!(
        (rise_per_octave - expected_9db).abs() < 0.05,
        "Sharp damping-controlled slope {rise_per_octave:.3} dB/oct != {expected_9db:.3} dB/oct"
    );

    // Monotonicity in loss_factor eta at f = f_c.
    let mut g_low = glass.clone();
    let mut g_mid = glass.clone();
    let mut g_high = glass.clone();
    g_low.loss_factor = Some(0.001);
    g_mid.loss_factor = Some(0.01);
    g_high.loss_factor = Some(0.10);
    let tl_low = g_low.uncapped_transmission_loss_db(0.006, fc_glass).unwrap();
    let tl_mid = g_mid.uncapped_transmission_loss_db(0.006, fc_glass).unwrap();
    let tl_high = g_high.uncapped_transmission_loss_db(0.006, fc_glass).unwrap();
    assert!(tl_low < tl_mid && tl_mid < tl_high);

    // Failing control 1: pure limp-mass law at f = f_c ignores coincidence and over-predicts by > 25 dB.
    let coincidence_overshoot_db = limp_at_fc - sharp_at_fc;
    assert!(
        coincidence_overshoot_db > 25.0,
        "control (limp mass law at f_c) must overshoot damped coincidence by > 25 dB, got {coincidence_overshoot_db:.2} dB"
    );

    // Failing control 2: halving thickness doubles f_c (+100 %, failing <= 2 %).
    let fc_wrong_h = glass.coincidence_frequency_hz(0.003).unwrap();
    assert!(((fc_wrong_h - fc_glass) / fc_glass).abs() > 0.99);

    eprintln!(
        "SA-3b: worst_fc_rel_err={worst_fc_rel_err:.2e}, glass_fc={fc_glass:.1} Hz, sharp(f_c)={sharp_at_fc:.2} dB \
         vs limp(f_c)={limp_at_fc:.2} dB (overshoot={coincidence_overshoot_db:.2} dB), slope={rise_per_octave:.2} dB/oct"
    );
}

#[test]
fn sa3_flanking_cap_and_open_door_contrast_hold_and_uncapped_or_low_cap_controls_fail() {
    let concrete = find(&[], "concrete").unwrap();
    let brick = find(&[], "brick").unwrap();

    // Production flanking cap (`DEFAULT_MAX_TL_DB = 60.0 dB`): neither 200 mm nor 400 mm concrete
    // exceeds 60.0 dB in any audible band.
    let capped_200 = concrete.band_transmission_loss_db(0.20).unwrap();
    let capped_400 = concrete.band_transmission_loss_db(0.40).unwrap();
    assert!(capped_200.iter().all(|&tl| tl <= DEFAULT_MAX_TL_DB));
    assert!(capped_400.iter().all(|&tl| tl <= DEFAULT_MAX_TL_DB));
    assert!((capped_200[5] - 60.0).abs() < 1.0e-12, "200 mm concrete hits 60 dB cap at >= 2 kHz");
    assert!((capped_400[4] - 60.0).abs() < 1.0e-12, "400 mm concrete hits 60 dB cap at >= 1 kHz");

    // Closed vs open doorway (`TL_open = 0 dB`):
    // - Across every band in `500 Hz .. 4 kHz` (bands 3..=6), opening a doorway in a 110 mm brick
    //   wall (`39.9 .. 60.0 dB`) or 200 mm concrete wall (`52.5 .. 60.0 dB`) raises the transmitted
    //   level by >= 30.0 dB.
    // - On a thin 25 mm oak door (`f_c = 635 Hz`, `eta = 0.01`, `nu = 0.35` isotropic panel),
    //   `1 kHz` sits inside Sharp's coincidence dip (`23.09 dB` vs limp-mass `43.09 dB`), while
    //   `250 Hz` (`< f_c / 2`: `31.05 dB`) and `2 .. 8 kHz` (`32.12, 41.15, 50.18 dB`) all rise by
    //   >= 30.0 dB when opened.
    for &f in &[500.0, 1_000.0, 2_000.0, 4_000.0] {
        let brick_tl = brick.transmission_loss_db(0.11, f).unwrap();
        let concrete_tl = concrete.transmission_loss_db(0.20, f).unwrap();
        assert!(brick_tl >= 30.0, "110 mm brick at {f} Hz: {brick_tl:.2} dB < 30 dB");
        assert!(concrete_tl >= 30.0, "200 mm concrete at {f} Hz: {concrete_tl:.2} dB < 30 dB");
    }
    let mut oak_door = find(&[], "oak").unwrap().clone();
    oak_door.poisson = Some(0.35);
    let door_25mm_1k_dip = oak_door.transmission_loss_db(0.025, 1_000.0).unwrap();
    let door_25mm_2k = oak_door.transmission_loss_db(0.025, 2_000.0).unwrap();
    let door_25mm_4k = oak_door.transmission_loss_db(0.025, 4_000.0).unwrap();
    let door_25mm_250 = oak_door.transmission_loss_db(0.025, 250.0).unwrap();
    assert!(door_25mm_1k_dip < oak_door.limp_mass_law_tl_db(0.025, 1_000.0).unwrap() - 15.0);
    for (what, open_gain_db) in [
        ("25 mm oak door at 250 Hz (< f_c/2)", door_25mm_250),
        ("25 mm oak door at 2 kHz", door_25mm_2k),
        ("25 mm oak door at 4 kHz", door_25mm_4k),
    ] {
        assert!(open_gain_db >= 30.0, "{what} open-door level rise {open_gain_db:.2} dB < 30 dB");
    }
    let brick_110_500 = brick.transmission_loss_db(0.11, 500.0).unwrap();
    let concrete_200_500 = concrete.transmission_loss_db(0.20, 500.0).unwrap();

    // Failing control 1: with `max_tl` absent (`uncapped_elastic_slab`), thick walls exceed 60 dB.
    let uncapped_200 = concrete.uncapped_elastic_slab(0.20).unwrap().uncapped_band_transmission_loss_db();
    let uncapped_400 = concrete.uncapped_elastic_slab(0.40).unwrap().uncapped_band_transmission_loss_db();
    let max_uncapped_200 = uncapped_200.into_iter().fold(0.0_f64, f64::max);
    let max_uncapped_400 = uncapped_400.into_iter().fold(0.0_f64, f64::max);
    assert!(max_uncapped_200 > 60.0, "control (uncapped 200 mm concrete) must exceed 60 dB");
    assert!(max_uncapped_400 > 60.0, "control (uncapped 400 mm concrete) must exceed 60 dB");

    // Failing control 2: an over-low perceptual cap (`max_tl = 20 dB`, or Steam Audio's wood
    // preset transmission fractions 0.070 / 0.014 / 0.005 -> 11.5 .. 23.0 dB, audio_materials.py C4)
    // raises the level by < 30 dB when a door is opened.
    let mut over_capped = concrete.clone();
    over_capped.max_tl = Some(20.0);
    let low_cap_rise_db = over_capped.transmission_loss_db(0.20, 1_000.0).unwrap();
    assert!(low_cap_rise_db < 30.0, "control (20 dB cap) must fail >= 30 dB door contrast");
    for steam_fraction in [0.070_f64, 0.014, 0.005, 0.015, 0.002] {
        let steam_tl_db = -10.0 * steam_fraction.log10();
        assert!(steam_tl_db < 30.0, "control (Steam Audio preset {steam_tl_db:.1} dB) must be < 30 dB");
    }

    eprintln!(
        "SA-3c: capped_200_max={:.1} dB, capped_400_max={:.1} dB, door_contrasts=[oak_250={door_25mm_250:.1}, \
         oak_1k_dip={door_25mm_1k_dip:.1}, oak_2k={door_25mm_2k:.1}, oak_4k={door_25mm_4k:.1}, \
         brick_500={brick_110_500:.1}, concrete_500={concrete_200_500:.1}] dB; controls: uncapped_200_max={max_uncapped_200:.1} dB, \
         uncapped_400_max={max_uncapped_400:.1} dB, low_cap_rise={low_cap_rise_db:.1} dB",
        capped_200.into_iter().fold(0.0, f64::max),
        capped_400.into_iter().fold(0.0, f64::max),
    );
}

#[test]
fn missing_elastic_constants_and_bad_acoustic_specs_are_refused_by_name() {
    // 1. Brick's E and nu are filled in scenes/materials.ron, so brick succeeds.
    let brick = find(&[], "brick").unwrap();
    assert_eq!(brick.young, Some(15.0e9));
    assert_eq!(brick.poisson, Some(0.15));
    assert!(brick.coincidence_frequency_hz(0.11).is_ok());
    assert!(brick.transmission_loss_db(0.11, 500.0).is_ok());

    // 2. Materials without E (`water`, `dry soil`, `lava`, `MaterialSpec::plain`) refuse with
    //    MissingYoungModulus; materials with E but without nu (`oak` in library) refuse with
    //    MissingPoissonRatio; stripping brick's E or nu also refuses (control).
    for no_e in ["water", "dry soil", "lava"] {
        let mat = find(&[], no_e).unwrap();
        assert_eq!(mat.coincidence_frequency_hz(0.10), Err(AcousticMaterialError::MissingYoungModulus));
        assert_eq!(mat.transmission_loss_db(0.10, 500.0), Err(AcousticMaterialError::MissingYoungModulus));
    }
    let plain = MaterialSpec::plain("custom", 1_800.0, "#808080");
    assert_eq!(plain.transmission_loss_db(0.10, 500.0), Err(AcousticMaterialError::MissingYoungModulus));

    let oak = find(&[], "oak").unwrap();
    assert_eq!(oak.coincidence_frequency_hz(0.025), Err(AcousticMaterialError::MissingPoissonRatio));
    assert_eq!(oak.transmission_loss_db(0.025, 500.0), Err(AcousticMaterialError::MissingPoissonRatio));

    let mut uncalibrated_brick = brick.clone();
    uncalibrated_brick.young = None;
    assert_eq!(
        uncalibrated_brick.transmission_loss_db(0.11, 500.0),
        Err(AcousticMaterialError::MissingYoungModulus)
    );
    let mut no_nu_brick = brick.clone();
    no_nu_brick.poisson = None;
    assert_eq!(
        no_nu_brick.transmission_loss_db(0.11, 500.0),
        Err(AcousticMaterialError::MissingPoissonRatio)
    );

    // 3. Invalid thickness, density or frequency is refused.
    for bad_h in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            brick.transmission_loss_db(bad_h, 500.0),
            Err(AcousticMaterialError::InvalidThickness { .. })
        ));
    }
    for bad_f in [0.0, -100.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            brick.transmission_loss_db(0.11, bad_f),
            Err(AcousticMaterialError::InvalidFrequency { .. })
        ));
    }
    let mut weightless = brick.clone();
    weightless.density = 0.0;
    assert_eq!(
        weightless.transmission_loss_db(0.11, 500.0),
        Err(AcousticMaterialError::InvalidDensity { density_kg_m3: 0.0 })
    );

    // 4. `MaterialSpec::validate` refuses out-of-range absorption, scattering, loss_factor and max_tl
    //    with exact field paths.
    for band in 0..EAR_BANDS {
        for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            let mut m = plain.clone();
            let mut abs = [0.05; EAR_BANDS];
            abs[band] = bad;
            m.absorption = Some(abs);
            let why = m.validate("materials[0]").unwrap_err().0;
            assert!(
                why.starts_with(&format!("materials[0].absorption[{band}]")),
                "band {band} ({bad}): {why}"
            );
        }
    }
    for bad in [-0.1, 1.1, f64::NAN, f64::NEG_INFINITY] {
        let mut m = plain.clone();
        m.scattering = Some(bad);
        let why = m.validate("materials[0]").unwrap_err().0;
        assert!(why.starts_with("materials[0].scattering"), "{bad}: {why}");
    }
    for bad in [0.0, 1.0e-308, -0.01, 1.01, f64::NAN, f64::INFINITY] {
        let mut m = plain.clone();
        m.loss_factor = Some(bad);
        let why = m.validate("materials[0]").unwrap_err().0;
        assert!(why.starts_with("materials[0].loss_factor"), "{bad}: {why}");
    }
    for bad in [0.0, 1.0e-12, -10.0, MAX_TL_LIMIT_DB + 1.0, f64::NAN, f64::INFINITY] {
        let mut m = plain.clone();
        m.max_tl = Some(bad);
        let why = m.validate("materials[0]").unwrap_err().0;
        assert!(why.starts_with("materials[0].max_tl"), "{bad}: {why}");
    }
    // `poisson: Some(0.5)` is valid material data (`MaterialSpec::validate` accepts `[-1, 0.5]`),
    // while `elastic_slab` refuses the `0.5` incompressible boundary with `InvalidPoissonRatio`.
    let mut rubber = plain.clone();
    rubber.young = Some(1.0e7);
    rubber.poisson = Some(0.5);
    assert_eq!(rubber.validate("materials[0]"), Ok(()));
    assert_eq!(rubber.elastic_slab(0.05), Err(AcousticMaterialError::InvalidPoissonRatio { poisson: 0.5 }));

    // Boundary values that ARE valid pass cleanly.
    let mut boundary = plain;
    boundary.absorption = Some([0.0, 1.0, 0.0, 1.0, 0.5, 0.25, 0.75, 1.0]);
    boundary.scattering = Some(0.0);
    boundary.loss_factor = Some(1.0e-6);
    boundary.max_tl = Some(MAX_TL_LIMIT_DB);
    assert_eq!(boundary.validate("materials[0]"), Ok(()));

    // Control: raw RON deserialisation accepts bad numbers when `validate` is skipped.
    let bad_ron = "(label: \"x\", density: 1000.0, colour: \"#808080\", \
                   absorption: Some((0.1, -0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 1.4)), \
                   scattering: Some(1.5), loss_factor: Some(0.0))";
    let parsed_unchecked: MaterialSpec = ron::from_str(bad_ron).expect("RON reads unchecked data");
    assert!(parsed_unchecked.validate("materials[0]").is_err());
}

#[test]
fn library_entries_surface_absorption_schema_and_gravity_invariance_hold() {
    // 1. Every one of the 20 library entries is valid and carries acoustic data + source.
    let all = library();
    assert_eq!(all.len(), 20);
    assert_eq!(materials::validate(all), Ok(()));
    for m in all {
        assert!(m.source.as_deref().is_some_and(|s| !s.trim().is_empty()), "{} lacks source", m.label);
        assert!(m.absorption.is_some(), "{} lacks absorption", m.label);
        assert!(m.scattering.is_some(), "{} lacks scattering", m.label);
        assert!(m.loss_factor.is_some(), "{} lacks loss_factor", m.label);
    }

    // 2. C3 audit (`docs/research/audio/audio_materials.py` C3): measured surface absorption of
    //    concrete, brick and oak over 125 Hz .. 2 kHz (bands 1..=5) exceeds half-space impedance
    //    absorption `4 Z_0 Z / (Z_0 + Z)^2` by > 10x (54x to 330x).
    let mut oak_iso = find(&[], "oak").unwrap().clone();
    oak_iso.poisson = Some(0.35);
    for (name, mat) in [
        ("concrete", find(&[], "concrete").unwrap().clone()),
        ("brick", find(&[], "brick").unwrap().clone()),
        ("oak", oak_iso),
    ] {
        let half_alpha = mat.elastic_slab(0.10).unwrap().half_space_normal_transmission();
        let abs = mat.absorption.unwrap();
        for b in 1..=5 {
            let ratio = abs[b] / half_alpha;
            assert!(
                ratio > 10.0,
                "{name} band {b} ({} Hz): surface alpha {} / half-space {half_alpha:.2e} = {ratio:.1}x <= 10x",
                EAR_BAND_CENTRES_HZ[b],
                abs[b]
            );
        }
    }

    // 3. Backwards-compatible file forms & deny_unknown_fields.
    let plain = MaterialSpec::plain("stone", 2_600.0, "#7c7c7c");
    let plain_json = serde_json::to_value(&plain).unwrap();
    for absent_key in ["absorption", "scattering", "loss_factor", "max_tl"] {
        assert!(plain_json.get(absent_key).is_none(), "plain material wrote `{absent_key}`");
    }
    let plain_ron = ron::to_string(&plain).unwrap();
    assert!(!plain_ron.contains("absorption") && !plain_ron.contains("loss_factor"));

    let mut full = plain.clone();
    full.young = Some(50.0e9);
    full.poisson = Some(0.25);
    full.absorption = Some([0.01, 0.01, 0.02, 0.02, 0.03, 0.03, 0.04, 0.04]);
    full.scattering = Some(0.10);
    full.loss_factor = Some(0.005);
    full.max_tl = Some(58.0);
    let json_rt: MaterialSpec = serde_json::from_str(&serde_json::to_string(&full).unwrap()).unwrap();
    let ron_rt: MaterialSpec = ron::from_str(&ron::to_string(&full).unwrap()).unwrap();
    assert_eq!(json_rt, full);
    assert_eq!(ron_rt, full);
    assert!(
        serde_json::from_str::<MaterialSpec>(
            r##"{"label":"x","density":1000.0,"colour":"#808080","absorbtion":[0,0,0,0,0,0,0,0]}"##
        )
        .is_err(),
        "control: misspelled `absorbtion` must be rejected by deny_unknown_fields"
    );

    // 4. Gravity forward-read and `WorldKeys` bit-identity invariance: adding or editing acoustic
    //    fields on both a voxel body's material and a world's material changes 0 bits of the
    //    gradiometer signal and 0 bits of `WorldKeys::of(&world).octree()`.
    let mut base_scene = dev::world_box();
    base_scene.duration = 4.0;
    base_scene.materials = vec![plain];
    let mut body_shape = ShapeSpec::new(ShapeKind::Cuboid { size: [0.6, 0.6, 0.6] }, 0.2, 2);
    body_shape.material = Some("stone".into());
    base_scene.bodies.push(BodySpec::shaped(
        "block",
        1.0,
        body_shape,
        Motion::Static { position: [1.5, 0.5, 1.2] },
    ));

    let mut acoustic_scene = base_scene.clone();
    acoustic_scene.materials[0].absorption = Some([0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20]);
    acoustic_scene.materials[0].scattering = Some(0.25);
    acoustic_scene.materials[0].loss_factor = Some(0.02);
    acoustic_scene.materials[0].max_tl = Some(55.0);
    let w_mat = &mut acoustic_scene.world.as_mut().unwrap().materials[0];
    w_mat.absorption = Some([0.02, 0.02, 0.03, 0.04, 0.05, 0.05, 0.06, 0.07]);
    w_mat.scattering = Some(0.15);
    w_mat.loss_factor = Some(0.015);
    w_mat.max_tl = Some(62.0);

    let key_base = WorldKeys::of(base_scene.world.as_ref().unwrap()).octree();
    let key_acoustic = WorldKeys::of(acoustic_scene.world.as_ref().unwrap()).octree();
    assert_eq!(key_base, key_acoustic, "acoustic fields must not alter WorldKeys::octree");

    let sig_base = read::signal(&base_scene).unwrap();
    let sig_acoustic = read::signal(&acoustic_scene).unwrap();
    let bits = |xs: &[f64]| -> Vec<u64> { xs.iter().map(|v| v.to_bits()).collect() };
    assert_eq!(bits(&sig_base.gradiometer), bits(&sig_acoustic.gradiometer));
    assert_eq!(bits(&sig_base.lower), bits(&sig_acoustic.lower));
    assert_eq!(bits(&sig_base.upper), bits(&sig_acoustic.upper));

    // Control: perturbing density by +1 % changes BOTH WorldKeys::octree and the forward signal.
    let mut denser_scene = base_scene;
    denser_scene.materials[0].density *= 1.01;
    denser_scene.world.as_mut().unwrap().materials[0].density *= 1.01;
    let key_denser = WorldKeys::of(denser_scene.world.as_ref().unwrap()).octree();
    let sig_denser = read::signal(&denser_scene).unwrap();
    assert_ne!(key_denser, key_base, "control: density change must move WorldKeys::octree");
    assert_ne!(
        bits(&sig_denser.gradiometer),
        bits(&sig_base.gradiometer),
        "control: density change must move forward signal"
    );
}
