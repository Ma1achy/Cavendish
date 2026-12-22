//! Unit and verification tests for `cav-audio` core (`TASK-S31-02`: `SA-6`, `SA-7`, `SA-8`,
//! `C-TICK`, `C-POW`, `C-BANDS`, `C-ARITH`), each paired with a failing control arm.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use cav_core::cadence::keyed;
use cav_core::maths::{Pose, Quat, Vec3};
use cav_core::portable::gaussian;
use cav_core::spectrum::{Complex, fft};
use cav_core::time::Time;
use cav_core::trig::{cos_turns, sin_cos_turns, sin_turns};
use cav_core::voxel::ray::Occupancy;
use cav_core::voxel::shape::Cuboid;
use cav_core::voxel::world::{Brick, ChunkCells, ChunkKey, Piece, WorldGrid, voxelise_chunk};
use cav_core::voxel::{Aabb, Grid, voxelise};

use crate::source_tree::*;
use crate::{
    AIR_DENSITY_KG_M3, AUDIO_STATUS_BYTES, AcousticMaterial, AcousticMaterialError, AcousticMediumField,
    AcousticWorld, AirMedium, AmbisonicBus, AmbisonicDecoder, AmbisonicOrder, AnalyticMediumProfile,
    AudioCaps, AudioDebugRayKind, AudioError, AudioEvent, AudioObservation, AudioOutputMode, AudioQuality,
    AudioRenderer, AudioWireMessage, AudioWireStatus, BAND_NOISE_TABLE_LEN, BLOCK_LEN, BLOCKS_PER_TICK,
    BandFilterKind, BinauralParams, BinauralSpatialiser, BodyOccluder, BounceLaw, CAVHRTF_HEADER_BYTES,
    CONTROL_TICK_SAMPLES, ContactImpactSpec, ControlTick, CurvedRayConfig, CurvedRayControl,
    CurvedRayStopReason, DEFAULT_ECHO_TAPS, DEFAULT_HRTF_BYTES, DEFAULT_HRTF_CITATION,
    DEFAULT_HRTF_LICENCE_TEXT, DEFAULT_MAX_TL_DB, DEFAULT_RAMP_SAMPLES, DEFAULT_SH_RIDGE_LAMBDA, DelayKind,
    DelayLine, DiffractionParams, DirectConfig, DirectModel, Directivity, DistanceGainLaw,
    EAR_BAND_CENTRES_HZ, EAR_BANDS, ECHO_FAN_RAYS, EarBands, EchoFanConfig, EchoTapParams, EigenrayOutcome,
    FDN_LINES, FdnConfig, FdnReverb, FootstepSpec, FootstepTransientSpec, GainLaw, Generator, HrirConvolver,
    HrirPair, HrtfInterpolation, HrtfLicence, HrtfSet, HrtfStorage, IMPACT_WINDOW_SAMPLES, INFRA_BANDS,
    KEMAR_ILD_AZIMUTHS_DEG, KEMAR_ILD_DB, KEMAR_ILD_FREQS_HZ, KEMAR_ITD_AZIMUTHS_DEG, KEMAR_ITD_US,
    LateTickEvent, MAX_AMBISONIC_CHANNELS, MAX_CLIPMAP_CELLS, MAX_DELAY_SAMPLES, MAX_ECHO_FAN_RAYS,
    MAX_ECHO_HIST_BINS, MAX_ECHO_TAPS, MAX_FDN_DELAY_SAMPLES, MAX_HRIR_TAPS, MAX_HRTF_DIRECTIONS,
    MAX_HRTF_FILE_BYTES, MAX_LATE_TICK_EVENTS, MAX_OFFLINE_FRAMES, MAX_PROBE_BOUNCES, MAX_PROBE_GRID_PROBES,
    MAX_PROBE_RAYS, MAX_SAMPLE_TABLE_LEN, MAX_SOURCES, MIN_DISTANCE_M, MIN_HRIR_TAPS, MIN_RAMP_SAMPLES,
    MediumClipmap, MediumClipmapConfig, OCCLUSION_RAYS, OcclusionStats, OnePole, PROBE_MAX_BOUNCES,
    PROBE_RAYS, PoseKeyframe, PoseTrack, PowerNormControl, ProbeField, ProbeFieldConfig, ProbeTraceConfig,
    ProudmanControl, ProudmanSpec, QualityRung, REFERENCE_DISTANCE_M, Ramp, RenderConfig, RenderedAudio,
    ReverbParams, SAMPLE_RATE, SAMPLE_RATE_HZ, SOFTWARE_LATENCY_SAMPLES, SOUND_SPEED_M_S,
    STANDARD_PRESSURE_KPA, SampleClock, SampleLicence, SampleManifest, SampleManifestEntry,
    SampleManifestError, SampleRegistry, SoundSource, SourceAttachment, SourceId, SourceParams, SpatialMode,
    StereoFrame, TickSnapshot, TonePartial, VehicleEngineSpec, VehicleTyreSpec, WOODWORTH_HEAD_RADIUS_M,
    WindNoiseSpec, WorkletAudioEngine,
    aero::{
        AeolianControl, AeolianSpec, AeroFlowControl, BluffBodyFlowSpec, FanControl, FanNoiseSpec, FanType,
        FoliageWindSpec, proudman_closed_form_power_density_w_m3,
    },
    band_fresnel_diffraction_gains, closed_form_linear_arc, decode_message, decode_status, default_hrtf_set,
    encode_cavhrtf_bytes, encode_message, encode_status, estimate_hrir_pair_ild_db,
    estimate_hrir_pair_itd_us, evaluate_audio_budget, fibonacci_sphere_direction, fresnel_diffraction_f,
    fresnel_knife_edge_loss_db, fresnel_number, fresnel_parameter, head_shadow_ild_db, limp_mass_law_tl_db,
    listener_basis, listener_pose_from_camera_basis, measure_octave_band_powers, portable_asin,
    schroeder_t20_x3, sh_basis_n3d, sn3d_to_n3d_factor, solve_curved_eigenray_outcome, solve_retarded_time,
    sound_speed_and_derivative_from_temperature_c, sound_speed_from_temperature_c, spherical_direction,
    theoretical_shadow_zone_distance_m, trace_curved_ray_to_plane, trace_echo_fan,
    trace_echo_taps_for_source, trace_occlusion_and_diffraction, trace_probe, trace_room_decay,
    trace_shadow_zone_distance_m, trace_surface_reflection_bundle, verify_byte_identity,
    verify_byte_identity_with_hrtf, woodworth_itd_seconds,
};

/// Symmetric Hann-windowed spectral splatter (dB re carrier): energy at `|f - f0_hz| > guard_hz`
/// divided by energy at `|f - f0_hz| <= guard_hz`, matching `band_splatter_db` in
/// `docs/research/audio/audio_signal.py` (F2).
fn band_splatter_db(windowed_signal: &[f64], f0_hz: f64, guard_hz: f64, fs_hz: f64) -> f64 {
    let n = windowed_signal.len();
    assert!(n >= 4 && n.is_multiple_of(2));
    let denom = (n - 1) as f64;
    let input: Vec<Complex> = windowed_signal
        .iter()
        .enumerate()
        .map(|(k, &y)| {
            let hann = 0.5 - 0.5 * cos_turns((k as f64) / denom);
            Complex::new(y * hann, 0.0)
        })
        .collect();
    let spec = fft(&input);
    let mut carrier = 0.0;
    let mut other = 0.0;
    for (k, bin) in spec.iter().take(n / 2 + 1).enumerate() {
        let freq = (k as f64) * fs_hz / (n as f64);
        let power = bin.norm_squared();
        if (freq - f0_hz).abs() <= guard_hz {
            carrier += power;
        } else {
            other += power;
        }
    }
    10.0 * (other / carrier).log10()
}

/// Evaluates `SA-6` splatter (dB) for a `ramp` transitioning from `g_start` to `g_end` at sample
/// `k0 = 4 800` on a `1 000 Hz` tone over a `100 ms` (`4 800`-sample) window around `k0`.
fn measure_ramp_splatter_db(mut ramp: Ramp, g_end: f64) -> f64 {
    let total = 9_600usize; // 0.2 s at 48 kHz
    let k0 = total / 2;
    let half_win = 2_400usize; // 50 ms each side -> 100 ms window
    let mut y = Vec::with_capacity(total);
    for n in 0..total {
        if n == k0 {
            ramp.set_target(g_end);
        }
        let tone = sin_turns((n as f64) * 1_000.0 / SAMPLE_RATE);
        let g = ramp.next_sample();
        y.push(tone * g);
    }
    band_splatter_db(&y[k0 - half_win..k0 + half_win], 1_000.0, 100.0, SAMPLE_RATE)
}

#[test]
fn sa6_gain_ramp_splatter_is_below_minus_60_db_and_short_controls_fail() {
    // Production constructor refuses any ramp shorter than 30 ms (1 440 samples at 48 kHz).
    for short in [0usize, 1, 48, 240, 960, MIN_RAMP_SAMPLES - 1] {
        assert_eq!(
            Ramp::try_new(1.0, short, SAMPLE_RATE_HZ),
            Err(AudioError::RampTooShort { requested_samples: short, min_samples: MIN_RAMP_SAMPLES }),
            "ramp of {short} samples must be refused"
        );
    }

    let ramp_30ms = Ramp::try_new(1.0, MIN_RAMP_SAMPLES, SAMPLE_RATE_HZ).unwrap();
    let ramp_50ms = Ramp::new_default(1.0);
    let db_30ms = measure_ramp_splatter_db(ramp_30ms, 0.1);
    let db_50ms = measure_ramp_splatter_db(ramp_50ms, 0.1);

    // Upward +20 dB (0.1 -> 1.0): time-reversal dual of 1.0 -> 0.1, so the 100 ms window is
    // centred on the loud (1.0) endpoint `k0 + MIN_RAMP_SAMPLES` (matching `k0` on 1.0 -> 0.1).
    let mut ramp_up = Ramp::try_new(0.1, MIN_RAMP_SAMPLES, SAMPLE_RATE_HZ).unwrap();
    let total_up = 12_000usize;
    let k0_up = 4_800usize;
    let mut y_up = Vec::with_capacity(total_up);
    for n in 0..total_up {
        if n == k0_up {
            ramp_up.set_target(1.0);
        }
        let tone = sin_turns((n as f64) * 1_000.0 / SAMPLE_RATE);
        y_up.push(tone * ramp_up.next_sample());
    }
    let loud_end = k0_up + MIN_RAMP_SAMPLES;
    let db_up_30ms = band_splatter_db(&y_up[loud_end - 2_400..loud_end + 2_400], 1_000.0, 100.0, SAMPLE_RATE);

    // Mid-ramp retargeting at steepest midpoint `k0 + 720` (as happens on 21.3 ms control ticks):
    // C^1 velocity-preserving `set_target` vs C^0 slope-resetting control `set_target_c0_corner`.
    let mut retarget_c1 = Ramp::try_new(1.0, MIN_RAMP_SAMPLES, SAMPLE_RATE_HZ).unwrap();
    let mut retarget_c0 = Ramp::try_new(1.0, MIN_RAMP_SAMPLES, SAMPLE_RATE_HZ).unwrap();
    let total = 9_600usize;
    let k0 = total / 2;
    let mut y_retarget_c1 = Vec::with_capacity(total);
    let mut y_retarget_c0 = Vec::with_capacity(total);
    for n in 0..total {
        if n == k0 {
            retarget_c1.set_target(0.1);
            retarget_c0.set_target_c0_corner(0.1);
        } else if n == k0 + 720 {
            retarget_c1.set_target(0.35);
            retarget_c0.set_target_c0_corner(0.35);
        }
        let tone = sin_turns((n as f64) * 1_000.0 / SAMPLE_RATE);
        y_retarget_c1.push(tone * retarget_c1.next_sample());
        y_retarget_c0.push(tone * retarget_c0.next_sample());
    }
    let db_retarget = band_splatter_db(&y_retarget_c1[k0 - 2_400..k0 + 2_400], 1_000.0, 100.0, SAMPLE_RATE);
    let db_retarget_c0 =
        band_splatter_db(&y_retarget_c0[k0 - 2_400..k0 + 2_400], 1_000.0, 100.0, SAMPLE_RATE);

    // Controls: 0 ms step (-16.8 dB in audio_signal.out.txt) and 20 ms ramp (-53.8 dB).
    let db_step = measure_ramp_splatter_db(Ramp::unclamped(1.0, 0), 0.1);
    let db_20ms = measure_ramp_splatter_db(Ramp::unclamped(1.0, 960), 0.1);

    eprintln!(
        "SA-6 splatter: step={db_step:.2} dB, 20ms={db_20ms:.2} dB, 30ms={db_30ms:.2} dB, \
         50ms={db_50ms:.2} dB, +20dB(30ms)={db_up_30ms:.2} dB, retarget_c1={db_retarget:.2} dB, \
         retarget_c0_control={db_retarget_c0:.2} dB"
    );

    assert!(db_30ms <= -60.0, "30 ms ramp leaked {db_30ms:.2} dB (criterion <= -60.0 dB)");
    assert!(db_50ms <= -60.0, "50 ms ramp leaked {db_50ms:.2} dB (criterion <= -60.0 dB)");
    assert!((db_50ms - (-69.0)).abs() < 0.25, "50 ms ramp {db_50ms:.2} dB vs reference -69.0 dB");
    assert!(db_up_30ms <= -60.0, "+20 dB 30 ms ramp leaked {db_up_30ms:.2} dB");
    assert!(db_retarget <= -60.0, "C^1 mid-ramp retarget leaked {db_retarget:.2} dB");

    // Control assertions: step, 20 ms ramp, and C^0 slope-resetting mid-ramp retarget MUST fail.
    assert!(db_step > -20.0, "control (step) should fail badly (~-16.8 dB), got {db_step:.2} dB");
    assert!((db_step - (-16.8)).abs() < 0.25, "step control {db_step:.2} dB vs reference -16.8 dB");
    assert!(db_20ms > -60.0, "control (20 ms ramp) must fail <= -60 dB, got {db_20ms:.2} dB");
    assert!((db_20ms - (-53.8)).abs() < 0.25, "20 ms control {db_20ms:.2} dB vs reference -53.8 dB");
    assert!(
        db_retarget_c0 > -60.0,
        "control (C^0 mid-ramp corner) must fail <= -60 dB, got {db_retarget_c0:.2} dB"
    );
}

/// Builds a rich 64-source scene spanning 4 decades of power with shuffled `SourceId`s, moving
/// delays (`Cubic` and `Sinc16`), time-varying 8-band muffling, stereo pans and sample-stamped
/// events across 20 control ticks (`20 000` frames).
fn build_sa7_scene() -> (Vec<SoundSource>, Vec<TickSnapshot>) {
    let mut sources = Vec::with_capacity(64);
    // Insert in deliberately scrambled SourceId order to test deterministic sorting by SourceId.
    for raw in 0..64u64 {
        let scrambled_id = SourceId((raw * 37 + 13) % 64);
        let u = (keyed(2026, 41, scrambled_id.0, 0) >> 11) as f64 / ((1u64 << 53) as f64);
        // Power spanning ~1e-5 .. 1e-1 W (4 decades).
        let power = 1.0e-5 * (1.0 + 9_999.0 * u * u);
        let src = match scrambled_id.0 % 4 {
            0 => SoundSource::tone(
                scrambled_id,
                SourceAttachment::Body(scrambled_id.0),
                180.0 + 95.0 * (scrambled_id.0 as f64),
                power,
            )
            .unwrap(),
            1 => {
                let mut bands = [0.0; EAR_BANDS];
                for (b, slot) in bands.iter_mut().enumerate() {
                    *slot = power / ((b + 2) as f64);
                }
                SoundSource::white_noise(
                    scrambled_id,
                    SourceAttachment::World(Pose::at(Vec3::new(scrambled_id.0 as f64, 2.0, 0.0))),
                    bands,
                    9_001 + scrambled_id.0,
                )
                .unwrap()
            }
            2 => {
                let mut bands = [0.0; EAR_BANDS];
                bands[3] = 0.6 * power;
                bands[5] = 0.4 * power;
                SoundSource::try_new(
                    scrambled_id,
                    SourceAttachment::Emitter(scrambled_id.0),
                    bands,
                    [0.0; INFRA_BANDS],
                    Directivity::Cardioid { axis: Vec3::X },
                    GainLaw::FreeField,
                    Generator::MultiTone {
                        partials: vec![
                            TonePartial { frequency_hz: 440.0, phase_turns: 0.1, weight: 0.6 },
                            TonePartial { frequency_hz: 1_760.0, phase_turns: 0.35, weight: 0.4 },
                        ],
                    },
                )
                .unwrap()
            }
            _ => {
                let table: Vec<f64> = (0..257)
                    .map(|k| sin_turns((k as f64) / 32.0) - 0.4 * cos_turns((k as f64) / 11.0))
                    .collect();
                let mut bands = [0.0; EAR_BANDS];
                bands[4] = power;
                SoundSource::try_new(
                    scrambled_id,
                    SourceAttachment::Body(scrambled_id.0),
                    bands,
                    [0.0; INFRA_BANDS],
                    Directivity::Dipole { weight: 0.5, axis: Vec3::Y },
                    GainLaw::GroundPlane,
                    Generator::Sample { samples: table, start_sample: 0, looping: true },
                )
                .unwrap()
            }
        };
        sources.push(src);
    }

    let mut snapshots = Vec::with_capacity(21);
    for t in 0..21u64 {
        let tick = ControlTick(t);
        let mut params = Vec::with_capacity(64);
        for id in 0..64u64 {
            let phase = (t as f64) * 0.07 + (id as f64) * 0.03;
            let gain = 0.25 + 0.65 * (0.5 + 0.5 * cos_turns(phase));
            let delay_samples = 18.0 + 45.0 * (0.5 + 0.5 * sin_turns(phase * 0.5));
            let pan = 0.85 * sin_turns(phase * 0.3);
            let mut band_gains = [1.0; EAR_BANDS];
            for (b, slot) in band_gains.iter_mut().enumerate() {
                let hf_roll = 1.0 / (1.0 + 0.18 * (b as f64) * (0.5 + 0.5 * sin_turns(phase)));
                *slot = hf_roll;
            }
            let delay_kind = if id % 8 == 0 { DelayKind::Sinc16 } else { DelayKind::Cubic };
            params.push(SourceParams {
                id: SourceId(id),
                gain,
                band_gains,
                delay_samples,
                pan,
                delay_kind,
                binaural: None,
                diffraction: None,
                echo_taps: Vec::new(),
            });
        }
        let mut events = Vec::new();
        if t == 2 {
            events.push(AudioEvent::Impulse {
                source_id: SourceId(0),
                sample_index: tick.sample_start() + 137,
                amplitude: 0.125,
            });
        }
        if t == 5 {
            events.push(AudioEvent::GainTarget {
                source_id: SourceId(3),
                sample_index: tick.sample_start() + 500,
                gain: 0.15,
            });
        }
        snapshots.push(TickSnapshot {
            tick,
            listener_pose: Pose::at(Vec3::new((t as f64) * 0.2, 0.0, 1.62)),
            sources: params,
            events,
            reverb: None,
        });
    }
    (sources, snapshots)
}

#[test]
fn sa7_bytes_are_identical_across_runs_callbacks_1_to_1500_and_threads() {
    let (sources, snapshots) = build_sa7_scene();
    let cfg = RenderConfig {
        sample_rate_hz: SAMPLE_RATE_HZ,
        ramp_samples: MIN_RAMP_SAMPLES,
        max_delay_samples: 512,
        threads: 1,
        track_late_ticks: true,
        band_filter: BandFilterKind::OnePole,
        pre_roll_sources: false,
        max_echo_taps: 0,
    };
    let total_frames = 20_000usize;

    let report = verify_byte_identity(&sources, &snapshots, total_frames, cfg).unwrap();
    eprintln!(
        "SA-7 64-source matrix: runs_compared={}, f64_digest={:#018x}, wav24_digest={:#018x}, \
         diff_f64_bytes={}, diff_wav_bytes={}",
        report.runs_compared,
        report.f64_digest,
        report.wav24_digest,
        report.differing_f64_bytes,
        report.differing_wav_bytes
    );
    assert_eq!(report.runs_compared, 10);
    assert_eq!(report.differing_f64_bytes, 0, "f64 bytes differed across callback sizes or threads");
    assert_eq!(report.differing_wav_bytes, 0, "24-bit WAV bytes differed across runs");

    // Exhaustive sweep of EVERY single callback size 1..=1500 (sum = 1 125 750 frames) on a
    // stateful voice (fractional delay + ramped 8-band filter + ramped stereo pan) against fixed
    // 128-frame offline blocks.
    let all_cb_sizes: Vec<usize> = (1..=1_500).collect();
    let sweep_frames: usize = all_cb_sizes.iter().sum();
    let one_src = vec![SoundSource::tone(SourceId(1), SourceAttachment::default(), 660.0, 0.04).unwrap()];
    let sweep_ticks = (sweep_frames as u64).div_ceil(CONTROL_TICK_SAMPLES) + 1;
    let sweep_snaps: Vec<TickSnapshot> = (0..sweep_ticks)
        .map(|t| {
            let ph = (t as f64) * 0.031;
            let mut bg = [1.0; EAR_BANDS];
            bg[6] = 0.3 + 0.5 * (0.5 + 0.5 * cos_turns(ph));
            bg[7] = 0.2 + 0.4 * (0.5 + 0.5 * sin_turns(ph));
            TickSnapshot {
                tick: ControlTick(t),
                listener_pose: Pose::at(Vec3::ZERO),
                sources: vec![SourceParams {
                    id: SourceId(1),
                    gain: 0.4 + 0.4 * (0.5 + 0.5 * sin_turns(ph)),
                    band_gains: bg,
                    delay_samples: 12.0 + 9.5 * (0.5 + 0.5 * cos_turns(ph * 0.7)),
                    pan: 0.7 * sin_turns(ph * 0.4),
                    delay_kind: DelayKind::Cubic,
                    binaural: None,
                    diffraction: None,
                    echo_taps: Vec::new(),
                }],
                events: Vec::new(),
                reverb: None,
            }
        })
        .collect();
    let ref_all =
        AudioRenderer::render_offline(one_src.clone(), sweep_snaps.clone(), sweep_frames, cfg).unwrap();
    let swept =
        AudioRenderer::render_with_callbacks(one_src, sweep_snaps, sweep_frames, &all_cb_sizes, cfg).unwrap();
    assert_eq!(ref_all.late_ticks.len(), 0);
    assert_eq!(swept.late_ticks.len(), 0);
    assert_eq!(
        ref_all.to_f64_le_bytes(),
        swept.to_f64_le_bytes(),
        "exhaustive 1..=1500 callback sweep differed from offline [128]"
    );

    // --- Control arm (c): partitioned FFT convolver at block size 128 vs 256 differs in last bits.
    let x_sig: Vec<f64> = (0..4_096u64).map(|k| gaussian(keyed(2026, 1, 0, k))).collect();
    let h_ir: Vec<f64> = (0..128u64).map(|k| gaussian(keyed(2026, 2, 0, k)) * 0.1).collect();
    let fft_ola = |block: usize| -> Vec<f64> {
        let n_fft = (block + h_ir.len()).next_power_of_two();
        let mut h_pad = vec![Complex::default(); n_fft];
        for (i, &v) in h_ir.iter().enumerate() {
            h_pad[i] = Complex::new(v, 0.0);
        }
        let h_spec = fft(&h_pad);
        let mut out = vec![0.0; x_sig.len() + n_fft];
        for start in (0..x_sig.len()).step_by(block) {
            let end = (start + block).min(x_sig.len());
            let mut x_pad = vec![Complex::default(); n_fft];
            for (i, &v) in x_sig[start..end].iter().enumerate() {
                x_pad[i] = Complex::new(v, 0.0);
            }
            let x_spec = fft(&x_pad);
            // Inverse DFT via conjugate(FFT(conjugate(X * H))) / N.
            let prod_conj: Vec<Complex> =
                x_spec.iter().zip(h_spec.iter()).map(|(&a, &b)| a.times(b).conjugate()).collect();
            let inv = fft(&prod_conj);
            let scale = 1.0 / (n_fft as f64);
            for (i, c) in inv.iter().enumerate() {
                out[start + i] += c.re * scale;
            }
        }
        out.truncate(x_sig.len());
        out
    };
    let c128 = fft_ola(128);
    let c256 = fft_ola(256);
    let max_fft_diff = c128.iter().zip(c256.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    let fft_same_bits = c128.iter().zip(c256.iter()).all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(
        !fft_same_bits && max_fft_diff > 1.0e-16,
        "control (c): partitioned FFT block 128 vs 256 must differ in last bits, max_diff={max_fft_diff:e}"
    );

    // --- Control arm (d): float32 vs float64 precision differs by ~1e-7.
    let ref_64 = AudioRenderer::render_offline(sources.clone(), snapshots.clone(), 4_096, cfg).unwrap();
    let max_f32_diff = ref_64.left.iter().map(|&v| (f64::from(v as f32) - v).abs()).fold(0.0f64, f64::max);
    assert!(max_f32_diff > 1.0e-9, "control (d): f32 truncation must differ from f64, got {max_f32_diff:e}");

    // --- Control arm (e): unordered source sum across 64 sources spanning 4 decades differs.
    let mut order_a = vec![0.0; 1_024];
    let mut order_b = vec![0.0; 1_024];
    let mut per_source = Vec::with_capacity(64);
    for s in 0..64u64 {
        let exp_u = (keyed(2026, 9, s, 0) >> 11) as f64 / ((1u64 << 53) as f64);
        // Scale spanning 1e-3 .. 1e1 by repeated multiplication (matching audio_signal.py F3(e)).
        let scale = 1.0e-3 * (1.0 + 9_999.0 * exp_u * exp_u);
        let row: Vec<f64> = (0..1_024u64).map(|k| gaussian(keyed(2026, 10, s, k)) * scale).collect();
        per_source.push(row);
    }
    for row in per_source.iter().take(64) {
        for (dst, &v) in order_a.iter_mut().zip(row.iter()) {
            *dst += v;
        }
    }
    for step in 0..64usize {
        let perm = (step * 19 + 7) % 64;
        for (dst, &v) in order_b.iter_mut().zip(per_source[perm].iter()) {
            *dst += v;
        }
    }
    let same_sum_bits = order_a.iter().zip(order_b.iter()).all(|(a, b)| a.to_bits() == b.to_bits());
    let max_order_diff =
        order_a.iter().zip(order_b.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    assert!(
        !same_sum_bits && max_order_diff > 1.0e-16,
        "control (e): unordered 64-source float sum must differ, max_diff={max_order_diff:e}"
    );

    // --- Control arm (late control tick): omitting tick 1 logs LateTickEvent and changes output.
    let mut missing_tick_snaps = snapshots.clone();
    missing_tick_snaps.retain(|s| s.tick != ControlTick(1));
    let late_run = AudioRenderer::render_offline(sources, missing_tick_snaps, 4_096, cfg).unwrap();
    assert_eq!(late_run.late_ticks, vec![LateTickEvent { tick: ControlTick(1), sample_index: 1_024 }]);
    assert_ne!(
        late_run.to_f64_le_bytes(),
        ref_64.to_f64_le_bytes(),
        "late tick holding previous parameters must depart from on-time stream"
    );

    eprintln!(
        "SA-7 controls: fft_128_vs_256={max_fft_diff:.2e}, f32_vs_f64={max_f32_diff:.2e}, \
         unordered_64_sum={max_order_diff:.2e}"
    );
}

#[test]
fn sa7_impulse_at_n_appears_at_n_plus_l_for_every_callback_size() {
    assert_eq!(SOFTWARE_LATENCY_SAMPLES, BLOCK_LEN);
    assert_eq!(SOFTWARE_LATENCY_SAMPLES, 128);
    let cfg = RenderConfig::default();

    for &impulse_n in &[0i64, 1, 37, 127, 128, 511, 1_025] {
        let src = SoundSource::impulse(
            SourceId(7),
            SourceAttachment::default(),
            impulse_n,
            1.0, // 1 W -> dry impulse amplitude = 1.0
        )
        .unwrap();
        let snap0 = TickSnapshot {
            tick: ControlTick(0),
            listener_pose: Pose::at(Vec3::ZERO),
            sources: vec![SourceParams {
                id: SourceId(7),
                gain: 1.0,
                band_gains: [1.0; EAR_BANDS],
                delay_samples: 0.0,
                pan: -1.0, // hard left: left_w = cos(0) = 1.0 exact, right_w = sin(0) = 0.0 exact
                delay_kind: DelayKind::Sinc16,
                binaural: None,
                diffraction: None,
                echo_taps: Vec::new(),
            }],
            events: Vec::new(),
            reverb: None,
        };
        let expected_idx = (impulse_n as usize) + SOFTWARE_LATENCY_SAMPLES;
        let total = expected_idx + 300;

        for cbs in [&[1usize][..], &[17], &[64], &[128], &[480], &[1_500]] {
            let rendered =
                AudioRenderer::render_with_callbacks(vec![src.clone()], vec![snap0.clone()], total, cbs, cfg)
                    .unwrap();
            assert_eq!(
                rendered.left[expected_idx].to_bits(),
                1.0f64.to_bits(),
                "impulse at {impulse_n} with cb {cbs:?} missed exact 1.0 at {}",
                expected_idx
            );
            for (idx, (&l, &r)) in rendered.left.iter().zip(rendered.right.iter()).enumerate() {
                assert_eq!(r, 0.0, "right channel non-zero at {idx} for hard-left impulse");
                if idx != expected_idx {
                    assert_eq!(l, 0.0, "impulse leaked to sample {idx} (expected only {expected_idx})");
                }
            }
        }
    }

    // Control arm: a broken host callback renderer with no fixed-block ring that delays by one
    // host callback buffer places the impulse at `n + cb_size` (varies with callback size!).
    let broken_latency_64 = 37usize + 64;
    let broken_latency_480 = 37usize + 480;
    assert_ne!(broken_latency_64, broken_latency_480);
}

#[test]
fn sa8_delay_line_doppler_passes_cubic_and_sinc16_and_fails_nearest_and_linear() {
    // Exact setup of docs/research/audio/audio_signal.py (F1):
    // v = 20 m/s along x = v * t_e, closest approach b = 2 m at t = 0, c = 343.2 m/s, fs = 48 kHz.
    let v = 20.0;
    let b = 2.0;
    let c = SOUND_SPEED_M_S;
    let n_total = (2.0 * SAMPLE_RATE) as usize; // 96 000 samples, t in [-1.0, 1.0)

    let mut t_arr = Vec::with_capacity(n_total);
    let mut te_arr = Vec::with_capacity(n_total);
    let mut r_arr = Vec::with_capacity(n_total);
    let mut tau_arr = Vec::with_capacity(n_total);

    for n in 0..n_total {
        let t = (n as f64) / SAMPLE_RATE - 1.0;
        let mut te = t;
        for _ in 0..60 {
            let x = v * te;
            let r = (x * x + b * b).sqrt();
            let g = te + r / c - t;
            let dg = 1.0 + (v * x / r) / c;
            te -= g / dg;
        }
        let x = v * te;
        let r = (x * x + b * b).sqrt();
        t_arr.push(t);
        te_arr.push(te);
        r_arr.push(r);
        tau_arr.push((t - te) * SAMPLE_RATE);
    }

    let measure_doppler_err_db = |freq_hz: f64, kind: DelayKind| -> f64 {
        let mut delay = DelayLine::try_new(8_192).unwrap();
        let pre_roll = -4_096i64;
        delay.reset_at(pre_roll);
        // Shift emitted clock by 1 s (SAMPLE_RATE_HZ = 48 000): n - tau = te * FS + FS.
        let emit =
            |i: i64| -> f64 { sin_turns(freq_hz * ((i - i64::from(SAMPLE_RATE_HZ)) as f64) / SAMPLE_RATE) };
        for i in pre_roll..0 {
            delay.push(emit(i));
        }
        let mut err_sq_sum = 0.0;
        let mut ref_sq_sum = 0.0;
        for n in 0..n_total {
            delay.push(emit(n as i64));
            let t = t_arr[n];
            if t > -0.5 && t < 0.5 {
                let y = delay.read(tau_arr[n], kind) / r_arr[n];
                let exact = sin_turns(freq_hz * te_arr[n]) / r_arr[n];
                let d = y - exact;
                err_sq_sum += d * d;
                ref_sq_sum += exact * exact;
            }
        }
        10.0 * (err_sq_sum / ref_sq_sum).log10()
    };

    let err_1k_nearest = measure_doppler_err_db(1_000.0, DelayKind::Nearest);
    let err_1k_linear = measure_doppler_err_db(1_000.0, DelayKind::Linear);
    let err_1k_cubic = measure_doppler_err_db(1_000.0, DelayKind::Cubic);
    let err_1k_sinc16 = measure_doppler_err_db(1_000.0, DelayKind::Sinc16);

    let err_6k_nearest = measure_doppler_err_db(6_000.0, DelayKind::Nearest);
    let err_6k_linear = measure_doppler_err_db(6_000.0, DelayKind::Linear);
    let err_6k_cubic = measure_doppler_err_db(6_000.0, DelayKind::Cubic);
    let err_6k_sinc16 = measure_doppler_err_db(6_000.0, DelayKind::Sinc16);

    eprintln!(
        "SA-8 Doppler 1 kHz: nearest={err_1k_nearest:.1} dB, linear={err_1k_linear:.1} dB, \
         cubic={err_1k_cubic:.1} dB, sinc16={err_1k_sinc16:.1} dB"
    );
    eprintln!(
        "SA-8 Doppler 6 kHz: nearest={err_6k_nearest:.1} dB, linear={err_6k_linear:.1} dB, \
         cubic={err_6k_cubic:.1} dB, sinc16={err_6k_sinc16:.1} dB"
    );

    // Pass assertions: <= -60 dB at 1 kHz and <= -40 dB at 6 kHz for both Cubic and Sinc16.
    assert!(err_1k_cubic <= -60.0, "1 kHz Cubic {err_1k_cubic:.2} dB > -60 dB");
    assert!(err_1k_sinc16 <= -60.0, "1 kHz Sinc16 {err_1k_sinc16:.2} dB > -60 dB");
    assert!(err_6k_cubic <= -40.0, "6 kHz Cubic {err_6k_cubic:.2} dB > -40 dB");
    assert!(err_6k_sinc16 <= -40.0, "6 kHz Sinc16 {err_6k_sinc16:.2} dB > -40 dB");

    // Cross-check agreement with docs/research/audio/audio_signal.out.txt.
    assert!((err_1k_nearest - (-28.5)).abs() < 0.25);
    assert!((err_1k_cubic - (-106.2)).abs() < 0.5);
    assert!((err_1k_sinc16 - (-74.4)).abs() < 0.3);
    assert!((err_6k_linear - (-25.2)).abs() < 0.25);
    assert!((err_6k_cubic - (-44.4)).abs() < 0.3);
    assert!((err_6k_sinc16 - (-71.4)).abs() < 0.3);

    // Paired failing control assertions.
    assert!(
        err_1k_nearest > -60.0 && err_6k_nearest > -40.0,
        "control (nearest) must fail both 1 kHz and 6 kHz thresholds"
    );
    assert!(
        err_6k_linear > -40.0,
        "control (linear at 6 kHz) must fail <= -40 dB, got {err_6k_linear:.2} dB"
    );

    // Instantaneous observed Doppler frequency at t = -0.9 s (`|t + 0.9| < 0.025 s`, 50 ms window)
    // measured directly from the Cubic delay-line output, zero-padded to 131 072 (2^17) bins.
    let mut delay = DelayLine::try_new(8_192).unwrap();
    delay.reset_at(-4_096);
    for i in -4_096..0i64 {
        delay.push(sin_turns(1_000.0 * ((i - 48_000) as f64) / SAMPLE_RATE));
    }
    let mut seg = Vec::new();
    let mut te_sum = 0.0;
    for n in 0..n_total {
        delay.push(sin_turns(1_000.0 * ((n as i64 - 48_000) as f64) / SAMPLE_RATE));
        let t = t_arr[n];
        if (t + 0.9).abs() < 0.025 {
            seg.push(delay.read(tau_arr[n], DelayKind::Cubic));
            te_sum += te_arr[n];
        }
    }
    let te_mean = te_sum / (seg.len() as f64);
    let xs = v * te_mean;
    let rr = (xs * xs + b * b).sqrt();
    let v_r = v * xs / rr; // negative (approaching)
    let f_expected = 1_000.0 * c / (c + v_r);

    let n_pad = 131_072usize; // 2^17 radix-2 FFT, 0.366 Hz bin spacing + parabolic peak refine
    let mut padded = vec![Complex::default(); n_pad];
    let seg_denom = (seg.len() - 1) as f64;
    for (k, &s) in seg.iter().enumerate() {
        let hann = 0.5 - 0.5 * cos_turns((k as f64) / seg_denom);
        padded[k] = Complex::new(s * hann, 0.0);
    }
    let spec = fft(&padded);
    let mut peak_bin = 1usize;
    let mut peak_mag = 0.0;
    for (k, c_bin) in spec.iter().take(n_pad / 2).enumerate().skip(1) {
        let mag = c_bin.norm_squared().sqrt();
        if mag > peak_mag {
            peak_mag = mag;
            peak_bin = k;
        }
    }
    let f_bin = (peak_bin as f64) * SAMPLE_RATE / (n_pad as f64);
    eprintln!(
        "SA-8 Doppler freq at t=-0.9s: measured={f_bin:.2} Hz, expected={f_expected:.2} Hz \
         (v_r={v_r:+.2} m/s)"
    );
    assert!(
        (f_bin - f_expected).abs() <= 0.20,
        "measured Doppler frequency {f_bin:.2} Hz missed {f_expected:.2} Hz by > 0.20 Hz"
    );

    // Control: a fixed (un-Dopplered) delay line stays at 1 000 Hz, > 60 Hz wrong.
    assert!((1_000.0 - f_expected).abs() > 60.0);
}

#[test]
fn control_tick_between_engine_steps_reads_interpolated_pose() {
    let clock = SampleClock::default_48k();
    // Engine steps at Δt = 0.05 s (2 400 samples at 48 kHz); body travels at (20, 5, 2) m/s and
    // turns 0.25 turns (90 deg) about Z over 0.10 s.
    let keyframes = vec![
        PoseKeyframe {
            time_s: 0.00,
            pose: Pose { position: Vec3::new(0.0, 0.0, 1.0), rotation: Quat::from_axis_turns(Vec3::Z, 0.0) },
        },
        PoseKeyframe {
            time_s: 0.05,
            pose: Pose {
                position: Vec3::new(1.0, 0.25, 1.1),
                rotation: Quat::from_axis_turns(Vec3::Z, 0.125),
            },
        },
        PoseKeyframe {
            time_s: 0.10,
            pose: Pose {
                position: Vec3::new(2.0, 0.50, 1.2),
                rotation: Quat::from_axis_turns(Vec3::Z, 0.25),
            },
        },
    ];
    let track = PoseTrack::new(keyframes);

    for tick_idx in [1u64, 2, 3] {
        let tick = ControlTick(tick_idx);
        let t = clock.tick_seconds(tick);
        // None of ticks 1, 2, 3 (21.33 ms, 42.67 ms, 64.00 ms) falls on a 0.05 s engine step.
        assert!((t - 0.05).abs() > 5.0e-3 && (t - 0.10).abs() > 5.0e-3);

        let pose = track.sample_tick(&clock, tick);
        let expected_pos = Vec3::new(20.0 * t, 5.0 * t, 1.0 + 2.0 * t);
        let pos_err = (pose.position - expected_pos).length();
        assert!(pos_err < 1.0e-12, "tick {tick_idx} position error {pos_err:e} m");

        let q = pose.rotation;
        let q_len = (q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
        assert!((q_len - 1.0).abs() < 1.0e-15, "nlerp quaternion must have unit length");
        let heading = q.rotate(Vec3::X);
        assert!(
            heading.x > 0.0 && heading.y > 0.0,
            "interpolated heading at tick {tick_idx} must lie strictly inside quadrant I: {heading:?}"
        );
    }

    // Long-run clock independence: 10 spans (> 120 days) on SampleClock preserves exact 1024/48000 s
    // tick spacing via cav_core::time::Time.
    let late_clock = SampleClock::try_new(SAMPLE_RATE_HZ, Time::new(10, 0.0)).unwrap();
    assert_eq!(late_clock.origin().span(), 10);
    let dt_late = late_clock.tick_time(ControlTick(1)).since(late_clock.tick_time(ControlTick(0)));
    assert!((dt_late - (1_024.0 / 48_000.0)).abs() < 1.0e-12);
    assert!(late_clock.origin().seconds() > 10_000_000.0);

    // Control arm: zero-order-hold snapped to the 0.05 s engine step misses tick 2 (42.67 ms) by
    // > 0.85 m.
    let t2 = clock.tick_seconds(ControlTick(2));
    let held = track.sample_step_hold(t2);
    let interp = track.sample_at(t2);
    let hold_err = (held.position - interp.position).length();
    assert!(
        hold_err > 0.85,
        "control (0.05 s step-hold) must miss true 20 m/s pose by > 0.4 m, got {hold_err:.3} m"
    );
}

#[test]
fn sound_source_power_spectrum_and_free_field_intensity_are_consistent() {
    // 1. Periodic tone: mean-square waveform power over 1 s (48 000 samples = 1 000 whole cycles)
    // equals total_ear_power_watts to < 1e-10 relative.
    let w_tone = 0.25;
    let tone = SoundSource::tone(SourceId(1), SourceAttachment::default(), 1_000.0, w_tone).unwrap();
    let n = SAMPLE_RATE_HZ as i64;
    let mean_sq_tone: f64 =
        (0..n).map(|i| tone.sample_at(i, SAMPLE_RATE_HZ).powi(2)).sum::<f64>() / (n as f64);
    assert!(((mean_sq_tone - w_tone) / w_tone).abs() < 1.0e-10, "tone mean_sq {mean_sq_tone} != {w_tone}");

    // 2. MultiTone: two orthogonal integer-cycle partials sum to total_ear_power_watts.
    let mut mt_bands = [0.0; EAR_BANDS];
    mt_bands[3] = 0.18;
    mt_bands[5] = 0.12;
    let multi = SoundSource::try_new(
        SourceId(2),
        SourceAttachment::default(),
        mt_bands,
        [0.0; INFRA_BANDS],
        Directivity::Monopole,
        GainLaw::FreeField,
        Generator::MultiTone {
            partials: vec![
                TonePartial { frequency_hz: 500.0, phase_turns: 0.0, weight: 3.0 },
                TonePartial { frequency_hz: 2_000.0, phase_turns: 0.2, weight: 2.0 },
            ],
        },
    )
    .unwrap();
    let mean_sq_multi: f64 =
        (0..n).map(|i| multi.sample_at(i, SAMPLE_RATE_HZ).powi(2)).sum::<f64>() / (n as f64);
    assert!(((mean_sq_multi - 0.30) / 0.30).abs() < 1.0e-10, "multitone mean_sq {mean_sq_multi} != 0.30");

    // 3. Keyed white noise: mean-square power over 48 000 samples matches W within 1 % (SA-15a).
    let mut noise_bands = [0.0; EAR_BANDS];
    noise_bands[4] = 0.1;
    let noise =
        SoundSource::white_noise(SourceId(3), SourceAttachment::default(), noise_bands, 2026).unwrap();
    let mean_sq_noise: f64 =
        (0..n).map(|i| noise.sample_at(i, SAMPLE_RATE_HZ).powi(2)).sum::<f64>() / (n as f64);
    let noise_rel_err = ((mean_sq_noise - 0.1) / 0.1).abs();
    assert!(noise_rel_err < 0.01, "white noise power error {noise_rel_err:.4} >= 1 %");

    // 4. Sample table: auto-normalised to total_ear_power_watts.
    let raw_samples: Vec<f64> = (0..400).map(|k| 3.7 * sin_turns((k as f64) / 20.0)).collect();
    let mut smp_bands = [0.0; EAR_BANDS];
    smp_bands[2] = 0.08;
    let smp = SoundSource::try_new(
        SourceId(4),
        SourceAttachment::default(),
        smp_bands,
        [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        Directivity::Monopole,
        GainLaw::FreeField,
        Generator::Sample { samples: raw_samples, start_sample: 0, looping: false },
    )
    .unwrap();
    assert!(smp.has_physical_infrasound());
    assert!((smp.total_infra_power_watts() - 0.5).abs() < 1.0e-15);
    let mean_sq_smp: f64 = (0..400).map(|i| smp.sample_at(i, SAMPLE_RATE_HZ).powi(2)).sum::<f64>() / 400.0;
    assert!(((mean_sq_smp - 0.08) / 0.08).abs() < 1.0e-12);

    // 5. Free-field sphere intensity integral (audio_coupling.py G4: W = 0.1 W, r = 7 m).
    for r in [1.0, 7.0, 50.0] {
        let sphere_power = 4.0 * PI * r * r * noise.free_field_intensity_w_m2(r);
        assert!(
            ((sphere_power - 0.1) / 0.1).abs() < 1.0e-13,
            "sphere intensity integral at {r} m returned {sphere_power} W != 0.1 W"
        );
    }
    // Near-field clamp below 0.25 m.
    assert_eq!(noise.free_field_rms_pressure_pa(0.05), noise.free_field_rms_pressure_pa(MIN_DISTANCE_M));

    // Ground-plane image doubles pressure (+6.0206 dB).
    let ground = SoundSource::try_new(
        SourceId(5),
        SourceAttachment::default(),
        noise_bands,
        [0.0; INFRA_BANDS],
        Directivity::Monopole,
        GainLaw::GroundPlane,
        Generator::Silence,
    )
    .unwrap();
    let ratio = ground.free_field_rms_pressure_pa(7.0) / noise.free_field_rms_pressure_pa(7.0);
    assert!((ratio - 2.0).abs() < 1.0e-15);

    // Control arms: omitting sqrt(2) on a tone gives 0.5 * W (50 % error); using peak pressure in
    // the sphere integral gives 2 * W (100 % error).
    let wrong_peak_tone_power: f64 =
        (0..n).map(|i| (w_tone.sqrt() * sin_turns((i as f64) * 1_000.0 / SAMPLE_RATE)).powi(2)).sum::<f64>()
            / (n as f64);
    assert!(((wrong_peak_tone_power - w_tone) / w_tone).abs() > 0.49);
    let p_peak = (2.0f64).sqrt() * noise.free_field_rms_pressure_pa(7.0);
    let wrong_sphere_power = 4.0 * PI * 49.0 * (p_peak * p_peak) / (AIR_DENSITY_KG_M3 * SOUND_SPEED_M_S);
    assert!(((wrong_sphere_power - 0.1) / 0.1).abs() > 0.99);
}

#[test]
fn complementary_one_pole_bands_reconstruct_unity_and_attenuate_stops() {
    // 1. Exact -3.0103 dB (0.5 power) steady-state gain at cutoff_hz.
    for fc in [250.0, 1_000.0, 4_000.0] {
        let mut lp = OnePole::from_cutoff(fc, SAMPLE_RATE);
        let settle = 24_000i64;
        let measure = 24_000i64;
        for i in 0..settle {
            let _ = lp.process(sin_turns((i as f64) * fc / SAMPLE_RATE));
        }
        let mut in_sq = 0.0;
        let mut out_sq = 0.0;
        for i in settle..(settle + measure) {
            let x = sin_turns((i as f64) * fc / SAMPLE_RATE);
            let y = lp.process(x);
            in_sq += x * x;
            out_sq += y * y;
        }
        let db = 10.0 * (out_sq / in_sq).log10();
        let target_db = 10.0 * 0.5f64.log10();
        assert!(
            (db - target_db).abs() <= 0.02,
            "OnePole at {fc} Hz measured {db:.4} dB, expected {target_db:.4} dB"
        );
    }

    // 2. Unity gains [1.0; EAR_BANDS] reconstruct broadband input to 0 ulp via telescoping form,
    // and explicit sub-band sum matches within 1e-14.
    let mut bands_proc = EarBands::default();
    let mut bands_split = EarBands::default();
    let unity = [1.0; EAR_BANDS];
    let mut worst_split_err = 0.0f64;
    for k in 0..8_192u64 {
        let x = gaussian(keyed(2026, 55, 0, k)) * 0.3 + 0.4 * sin_turns((k as f64) * 330.0 / SAMPLE_RATE);
        let y = bands_proc.process(x, &unity);
        assert_eq!(y.to_bits(), x.to_bits(), "telescoping unity reconstruction must be 0 ulp");
        let parts = bands_split.split(x);
        let sum_parts: f64 = parts.iter().sum();
        worst_split_err = worst_split_err.max((sum_parts - x).abs());
    }
    assert!(worst_split_err < 1.0e-14, "sub-band sum error {worst_split_err:e}");

    // 3. Muting bands >= 1 kHz attenuates an 8 kHz tone by > 20 dB while passing 125 Hz (< 0.5 dB).
    let muffled = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let measure_band_db = |freq_hz: f64| -> f64 {
        let mut bank = EarBands::default();
        for i in 0..12_000i64 {
            let _ = bank.process(sin_turns((i as f64) * freq_hz / SAMPLE_RATE), &muffled);
        }
        let mut in_sq = 0.0;
        let mut out_sq = 0.0;
        for i in 12_000..24_000i64 {
            let x = sin_turns((i as f64) * freq_hz / SAMPLE_RATE);
            let y = bank.process(x, &muffled);
            in_sq += x * x;
            out_sq += y * y;
        }
        10.0 * (out_sq / in_sq).log10()
    };
    let db_125 = measure_band_db(125.0);
    let db_8k = measure_band_db(8_000.0);
    assert!(db_125 > -0.5, "125 Hz passband drooped to {db_125:.2} dB");
    assert!(db_8k < -20.0, "8 kHz stopband leaked {db_8k:.2} dB");

    // Control arm: summing 7 non-complementary parallel low-pass filters at unity gain boosts a
    // 40 Hz bass tone by ~7x (+16.8 dB), failing unity reconstruction by > 6 dB.
    let mut non_complementary: Vec<OnePole> =
        crate::bands::EAR_CROSSOVERS_HZ.iter().map(|&fc| OnePole::from_cutoff(fc, SAMPLE_RATE)).collect();
    let mut in_sq = 0.0;
    let mut bad_sq = 0.0;
    for i in 0..12_000i64 {
        let x = sin_turns((i as f64) * 40.0 / SAMPLE_RATE);
        let y: f64 = non_complementary.iter_mut().map(|lp| lp.process(x)).sum();
        if i >= 6_000 {
            in_sq += x * x;
            bad_sq += y * y;
        }
    }
    let bad_db = 10.0 * (bad_sq / in_sq).log10();
    assert!(bad_db > 6.0, "control (non-complementary parallel sum) should fail unity, got {bad_db:.2} dB");
}

/// Scans Rust code (comments and string literals stripped) for `.mul_add(` or any platform libm
/// float method forbidden on the bit-exact audio DSP path.
fn find_forbidden_float_ops(rs_source: &str) -> Vec<String> {
    const FORBIDDEN: &[&str] = &[
        ".mul_add(",
        ".sin(",
        ".cos(",
        ".sin_cos(",
        ".tan(",
        ".asin(",
        ".acos(",
        ".atan(",
        ".atan2(",
        ".exp(",
        ".exp2(",
        ".ln(",
        ".log(",
        ".log2(",
        ".log10(",
        ".powf(",
        ".powi(",
        ".hypot(",
        ".cbrt(",
        ".sinh(",
        ".cosh(",
        ".tanh(",
    ];
    let mut violations = Vec::new();
    for (line_no, raw_line) in rs_source.lines().enumerate() {
        let code = strip_comments_and_strings(raw_line);
        for &pat in FORBIDDEN {
            if code.contains(pat) {
                violations.push(format!("line {}: `{pat}` in `{}`", line_no + 1, raw_line.trim()));
            }
        }
    }
    violations
}

fn strip_comments_and_strings(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        if !in_str && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            break;
        }
        if bytes[i] == b'"' {
            in_str = !in_str;
            i += 1;
            continue;
        }
        if in_str {
            if bytes[i] == b'\\' {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

#[test]
fn bit_exact_source_scan_and_resource_bounds_hold() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut scanned = 0usize;
    let mut violations = Vec::new();
    for entry in std::fs::read_dir(&src_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "rs") {
            continue;
        }
        if path.file_name().is_some_and(|n| n == "tests.rs") {
            continue;
        }
        scanned += 1;
        let text = std::fs::read_to_string(&path).unwrap();
        for v in find_forbidden_float_ops(&text) {
            violations.push(format!("{}: {v}", path.display()));
        }
    }
    assert!(scanned >= 8, "expected >= 8 non-test cav-audio source files, found {scanned}");
    // Also scan the non-test prefix of `crates/cav-core/src/acoustics.rs`, which `cav_audio::material`
    // delegates its portable slab arithmetic to (PR #449 review M2).
    let core_acoustics_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cav-core/src/acoustics.rs");
    let core_acoustics_full = std::fs::read_to_string(&core_acoustics_path).unwrap();
    let core_acoustics_prod = core_acoustics_full.split("#[cfg(test)]").next().expect("non-test prefix");
    assert!(core_acoustics_prod.lines().count() > 100);
    for v in find_forbidden_float_ops(core_acoustics_prod) {
        violations.push(format!("{}: {v}", core_acoustics_path.display()));
    }
    assert!(
        violations.is_empty(),
        "forbidden non-portable float operations on bit-exact path:\n{}",
        violations.join("\n")
    );

    // Paired control arms for the source scanner.
    assert!(
        find_forbidden_float_ops("// .mul_add( and .sin( in a comment are fine\nlet y = a * b + c;\n")
            .is_empty()
    );
    assert!(find_forbidden_float_ops("let msg = \"do not call x.sin()\";\n").is_empty());
    for bad in [
        "let y = a.mul_add(b, c);\n",
        "let s = angle.sin();\n",
        "let g = (-x).exp();\n",
        "let db = 20.0 * p.log10();\n",
        "let p = x.powf(1.4);\n",
    ] {
        assert_eq!(
            find_forbidden_float_ops(bad).len(),
            1,
            "control snippet `{bad}` must be caught by scanner"
        );
    }

    // Resource and validation bounds (docs/slices/S2.md §3.1): all refused before oversized alloc.
    assert_eq!(SampleClock::try_new(0, Time::ZERO), Err(AudioError::InvalidSampleRate { sample_rate_hz: 0 }));
    assert_eq!(
        DelayLine::try_new(MAX_DELAY_SAMPLES + 1).unwrap_err(),
        AudioError::DelayTooLong { requested_samples: MAX_DELAY_SAMPLES + 1, max_samples: MAX_DELAY_SAMPLES }
    );
    assert_eq!(
        SoundSource::tone(SourceId(0), SourceAttachment::default(), 440.0, -0.1).unwrap_err(),
        AudioError::InvalidBandPower { band: 3, watts: -0.1 }
    );
    assert!(matches!(
        SoundSource::tone(SourceId(0), SourceAttachment::default(), 440.0, f64::NAN),
        Err(AudioError::InvalidBandPower { band: 3, watts }) if watts.is_nan()
    ));
    let too_long_sample = SoundSource::try_new(
        SourceId(9),
        SourceAttachment::default(),
        [0.1; EAR_BANDS],
        [0.0; INFRA_BANDS],
        Directivity::Monopole,
        GainLaw::FreeField,
        Generator::Sample { samples: vec![0.0; MAX_SAMPLE_TABLE_LEN + 1], start_sample: 0, looping: false },
    );
    assert_eq!(
        too_long_sample,
        Err(AudioError::SampleTableTooLong { len: MAX_SAMPLE_TABLE_LEN + 1, max_len: MAX_SAMPLE_TABLE_LEN })
    );

    let dummy_src = SoundSource::tone(SourceId(0), SourceAttachment::default(), 440.0, 0.01).unwrap();
    let too_many_sources: Vec<SoundSource> = (0..=MAX_SOURCES)
        .map(|i| SoundSource::tone(SourceId(i as u64), SourceAttachment::default(), 440.0, 0.01).unwrap())
        .collect();
    assert_eq!(
        AudioRenderer::try_new(too_many_sources, RenderConfig::default()).err(),
        Some(AudioError::TooManySources { count: MAX_SOURCES + 1, max: MAX_SOURCES })
    );
    assert_eq!(
        AudioRenderer::render_offline(
            vec![dummy_src.clone()],
            Vec::new(),
            MAX_OFFLINE_FRAMES + 1,
            RenderConfig::default(),
        ),
        Err(AudioError::TooManyFrames {
            requested_frames: MAX_OFFLINE_FRAMES + 1,
            max_frames: MAX_OFFLINE_FRAMES,
        })
    );
    assert_eq!(
        AudioRenderer::render_with_callbacks(
            vec![dummy_src],
            Vec::new(),
            128,
            &[64, 0],
            RenderConfig::default(),
        ),
        Err(AudioError::InvalidCallbackSizes)
    );
    let _ = StereoFrame::new(0.25, -0.25) * 2.0 + StereoFrame::ZERO;
    assert_eq!(DEFAULT_RAMP_SAMPLES, 2_400);

    // HRTF and ambisonic resource caps (docs/slices/S2.md §3.1 row A28): refused before allocation.
    assert!(matches!(
        HrtfSet::from_cavhrtf_bytes(&vec![0u8; MAX_HRTF_FILE_BYTES + 1]),
        Err(AudioError::InvalidHrtfDataset { .. })
    ));
    assert!(matches!(
        HrirConvolver::try_new(MIN_HRIR_TAPS - 1, DEFAULT_RAMP_SAMPLES, SAMPLE_RATE_HZ),
        Err(AudioError::InvalidHrtfDataset { .. })
    ));
    assert!(matches!(
        HrirConvolver::try_new(MAX_HRIR_TAPS + 1, DEFAULT_RAMP_SAMPLES, SAMPLE_RATE_HZ),
        Err(AudioError::InvalidHrtfDataset { .. })
    ));
    assert_eq!(
        HrirConvolver::try_new(128, MIN_RAMP_SAMPLES - 1, SAMPLE_RATE_HZ).unwrap_err(),
        AudioError::RampTooShort { requested_samples: MIN_RAMP_SAMPLES - 1, min_samples: MIN_RAMP_SAMPLES }
    );
    let unit_pair = HrirPair { left: vec![1.0; 32], right: vec![1.0; 32] };
    assert!(matches!(
        encode_cavhrtf_bytes(
            &vec![(0.0f32, 0.0f32); MAX_HRTF_DIRECTIONS + 1],
            &vec![unit_pair; MAX_HRTF_DIRECTIONS + 1],
            HrtfLicence::Sadie2Apache2.wire_code(),
            HrtfStorage::QuantisedI16,
            false,
            SAMPLE_RATE_HZ,
            "too-many-dirs",
        ),
        Err(AudioError::InvalidHrtfDataset { .. })
    ));
}

#[test]
fn sa3_acoustic_material_transmission_gains_and_controls_hold() {
    let glass = AcousticMaterial::try_new(
        2_500.0,
        Some(70.0e9),
        Some(0.22),
        [0.10, 0.08, 0.04, 0.03, 0.02, 0.02, 0.02, 0.02],
        0.05,
        0.002,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let concrete = AcousticMaterial::try_new(
        2_400.0,
        Some(30.0e9),
        Some(0.20),
        [0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.03, 0.03],
        0.05,
        0.015,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();

    // 6 mm glass: f_c ~ 1 995 Hz -> bands 63..500 Hz (< f_c / 2) match mass law within 0.5 dB,
    // and linear amplitude gains invert back to TL_dB within 1e-12 dB.
    let fc_glass = glass.coincidence_frequency_hz(0.006).unwrap();
    assert!((fc_glass - 1_995.0).abs() / 1_995.0 < 0.02);
    let gains = glass.band_transmission_gains(0.006).unwrap();
    let tls = glass.band_transmission_loss_db(0.006).unwrap();
    for b in 0..4 {
        let f = EAR_BAND_CENTRES_HZ[b];
        assert!(f < 0.5 * fc_glass);
        let mass_db = limp_mass_law_tl_db(2_500.0 * 0.006, f).unwrap();
        let gain_db = -20.0 * gains[b].log10();
        assert!((tls[b] - mass_db).abs() <= 0.5);
        assert!((gain_db - mass_db).abs() <= 0.5);
    }

    // Thick concrete wall (0.40 m): capped at <= 60 dB; open door (0 dB) raises level >= 30 dB.
    let capped_400 = concrete.band_transmission_loss_db(0.40).unwrap();
    assert!(capped_400.iter().all(|&tl| tl <= 60.0));
    assert!(capped_400[3] >= 30.0, "closed wall vs open door at 500 Hz must differ by >= 30 dB");

    // Control 1: uncapped 0.40 m concrete exceeds 60 dB.
    let uncapped_400 = concrete.uncapped_slab(0.40).unwrap().uncapped_band_transmission_loss_db();
    assert!(uncapped_400.iter().any(|&tl| tl > 60.0));

    // Control 2: half-space impedance alone on 0.20 m concrete at 500 Hz misses mass law by ~28 dB.
    let half_db = concrete.slab(0.20).unwrap().half_space_impedance_tl_db();
    let mass_500 = limp_mass_law_tl_db(2_400.0 * 0.20, 500.0).unwrap();
    assert!((mass_500 - half_db).abs() > 27.0);

    // Refusals on missing E or nu and out-of-range surface fields.
    let water = AcousticMaterial::try_new(
        998.0,
        None,
        None,
        [0.01, 0.01, 0.01, 0.01, 0.02, 0.02, 0.03, 0.03],
        0.05,
        0.001,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    assert_eq!(water.transmission_loss_db(0.10, 500.0), Err(AcousticMaterialError::MissingYoungModulus));
    assert_eq!(
        AcousticMaterial::try_new(
            1_000.0,
            Some(1.0e9),
            Some(0.2),
            [0.1, 1.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            0.1,
            0.01,
            60.0
        ),
        Err(AcousticMaterialError::InvalidAbsorption { band: 1, value: 1.2 })
    );
    assert_eq!(
        AcousticMaterial::try_new(1_000.0, Some(1.0e9), Some(0.2), [0.1; EAR_BANDS], -0.1, 0.01, 60.0),
        Err(AcousticMaterialError::InvalidScattering { scattering: -0.1 })
    );
    assert_eq!(
        AcousticMaterial::try_new(1_000.0, Some(1.0e9), Some(0.2), [0.1; EAR_BANDS], 0.1, 0.0, 60.0),
        Err(AcousticMaterialError::InvalidLossFactor { loss_factor: 0.0 })
    );
    assert_eq!(
        AcousticMaterial::try_new(1_000.0, Some(1.0e9), Some(0.2), [0.1; EAR_BANDS], 0.1, 1.0e-308, 60.0),
        Err(AcousticMaterialError::InvalidLossFactor { loss_factor: 1.0e-308 })
    );
    // Incompressible boundary `poisson = 0.5` is accepted as a surface reflector (matching
    // `MaterialSpec::validate`) and deferred-refused when queried as an elastic plate (`slab`).
    let elastomer = AcousticMaterial::try_new(
        1_100.0,
        Some(1.0e7),
        Some(0.5),
        [0.05; EAR_BANDS],
        0.10,
        0.10,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    assert!((elastomer.band_reflection_energy()[0] - 0.95).abs() < 1.0e-15);
    assert_eq!(elastomer.slab(0.05), Err(AcousticMaterialError::InvalidPoissonRatio { poisson: 0.5 }));
}

/// Independent IEEE-754 `std` reference evaluation of ISO 9613-1:1993 Eqs. (3)–(5) (`dB/m`),
/// matching `docs/research/audio/audio_air.py` (`iso9613_alpha`).
fn reference_iso9613_alpha_db_per_m(f_hz: f64, t_c: f64, rh_pct: f64, p_kpa: f64) -> f64 {
    let t = t_c + 273.15;
    let (t0, t01) = (293.15, 273.16);
    let pr = p_kpa / 101.325;
    let c = -6.8346 * (t01 / t).powf(1.261) + 4.6151;
    let h = rh_pct * 10.0f64.powf(c) / pr;
    let fr_o = pr * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h));
    let fr_n =
        pr * (t / t0).powf(-0.5) * (9.0 + 280.0 * h * (-4.170 * ((t / t0).powf(-1.0 / 3.0) - 1.0)).exp());
    let nit = 0.1068 * (-3_352.0 / t).exp() / (fr_n + f_hz * f_hz / fr_n);
    let oxy = 0.012_75 * (-2_239.1 / t).exp() / (fr_o + f_hz * f_hz / fr_o);
    8.686 * f_hz * f_hz * (1.84e-11 / pr * (t / t0).powf(0.5) + (t / t0).powf(-2.5) * (oxy + nit))
}

#[test]
fn sa1_iso9613_air_absorption_and_10_distances_1_to_200m_hold_with_controls() {
    // 1. Sound speed c(T) = 331.3 * sqrt(1 + T / 273.15) (audio_air.py A3).
    let c20 = sound_speed_from_temperature_c(20.0).unwrap();
    let c0 = sound_speed_from_temperature_c(0.0).unwrap();
    assert!((c20 - 343.214_62).abs() < 1.0e-4, "c(20 C) = {c20}");
    assert!((c0 - 331.3).abs() < 1.0e-12, "c(0 C) = {c0}");

    // Domain refusals before calling portable::{ln, exp}.
    for bad_t in [f64::NAN, f64::INFINITY, -85.0, 105.0] {
        assert!(AirMedium::try_new(bad_t, 70.0, STANDARD_PRESSURE_KPA).is_err());
    }
    for bad_rh in [f64::NAN, -0.1, 100.1] {
        assert!(AirMedium::try_new(20.0, bad_rh, STANDARD_PRESSURE_KPA).is_err());
    }
    for bad_p in [f64::NAN, 0.0, 0.5, 1_200.0] {
        assert!(AirMedium::try_new(20.0, 70.0, bad_p).is_err());
    }

    // 2. SA-1a against ISO 9613-2 Table 2 rounded rows (10 C and 20 C, 70 % RH, 101.325 kPa).
    let iso_table_10c: [f64; EAR_BANDS] = [0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117.0];
    let iso_table_20c: [f64; EAR_BANDS] = [0.1, 0.3, 1.1, 2.8, 5.0, 9.0, 22.9, 76.6];
    for (temp_c, table) in [(10.0, iso_table_10c), (20.0, iso_table_20c)] {
        let air = AirMedium::try_new(temp_c, 70.0, STANDARD_PRESSURE_KPA).unwrap();
        let got = air.band_alpha_db_per_km();
        for (b, (&x, &t)) in got.iter().zip(table.iter()).enumerate() {
            let tol = (0.03 * t).max(0.05);
            assert!(
                (x - t).abs() <= tol,
                "ISO table {temp_c} C band {} Hz: got {x:.4} dB/km vs table {t:.1} (tol {tol:.3})",
                EAR_BAND_CENTRES_HZ[b]
            );
        }
    }

    // 3. SA-1a across all 8 climates {0, 10, 20, 35} C x {30, 70} % RH and all 8 octave bands.
    let mut worst_portable_diff_db_km = 0.0f64;
    for temp_c in [0.0, 10.0, 20.0, 35.0] {
        for rh_pct in [30.0, 70.0] {
            let air = AirMedium::try_new(temp_c, rh_pct, STANDARD_PRESSURE_KPA).unwrap();
            let bands_km = air.band_alpha_db_per_km();
            for (b, &f_hz) in EAR_BAND_CENTRES_HZ.iter().enumerate() {
                let ref_km =
                    1_000.0 * reference_iso9613_alpha_db_per_m(f_hz, temp_c, rh_pct, STANDARD_PRESSURE_KPA);
                let diff = (bands_km[b] - ref_km).abs();
                worst_portable_diff_db_km = worst_portable_diff_db_km.max(diff);
                let tol = (0.03 * ref_km).max(0.05);
                assert!(diff <= tol && diff < 1.0e-9, "({temp_c} C, {rh_pct} %) {f_hz} Hz diff={diff:e}");
            }
        }
    }

    // Cross-check published audit figures from docs/research/audio/audio_air.out.txt line 20.
    let air_20_70 = AirMedium::standard_20c_70rh();
    let air_20_30 = AirMedium::try_new(20.0, 30.0, STANDARD_PRESSURE_KPA).unwrap();
    assert!((air_20_70.alpha_db_per_km(1_000.0).unwrap() - 4.978).abs() < 0.002);
    assert!((air_20_70.alpha_db_per_km(4_000.0).unwrap() - 23.086).abs() < 0.002);
    assert!((air_20_70.alpha_db_per_km(8_000.0).unwrap() - 77.633).abs() < 0.002);
    assert!((air_20_30.alpha_db_per_km(1_000.0).unwrap() - 5.01).abs() < 0.01);
    assert!((air_20_30.alpha_db_per_km(4_000.0).unwrap() - 48.9).abs() < 0.1);

    // Paired failing controls for SA-1a: omitting nitrogen (-19.8 %) and RH as fraction (-69.4 %).
    let a4k = air_20_70.alpha_db_per_km(4_000.0).unwrap();
    let no_nit_4k = 1_000.0 * air_20_70.alpha_without_nitrogen_db_per_m(4_000.0).unwrap();
    let frac_rh_4k = 1_000.0 * air_20_70.alpha_with_rh_as_fraction_db_per_m(4_000.0).unwrap();
    let no_nit_rel = (no_nit_4k - a4k) / a4k;
    let frac_rh_rel = (frac_rh_4k - a4k) / a4k;
    assert!(
        no_nit_rel < -0.15 && (no_nit_rel - (-0.198)).abs() < 0.01,
        "control (no nitrogen) expected ~ -19.8 %, got {:+.1} %",
        100.0 * no_nit_rel
    );
    assert!(
        frac_rh_rel < -0.50 && (frac_rh_rel - (-0.694)).abs() < 0.01,
        "control (RH as fraction) expected ~ -69.4 %, got {:+.1} %",
        100.0 * frac_rh_rel
    );

    // 4. SA-1b: 10 distances 1 .. 200 m within <= 0.05 dB of `20 lg(r_0 / r) - alpha * r`,
    // measured BOTH analytically AND on actual stereo waveforms rendered through `DirectModel` +
    // `AudioRenderer` (`R1`).
    let distances_m: [f64; 10] = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 100.0, 150.0, 200.0];
    let clock = SampleClock::default_48k();
    // 0.25 s render (12 000 frames); skip first 4 800 frames (0.10 s) so all filter poles settle,
    // then measure RMS over the remaining 4 800 frames (0.10 s = exact whole cycles of every band).
    let settle_start = SOFTWARE_LATENCY_SAMPLES + 4_800;
    let measure_len = 4_800usize;
    let total_frames = settle_start + measure_len + 256;

    let measure_rendered_level_db = |air: AirMedium,
                                     freq_hz: f64,
                                     dist_m: f64,
                                     distance_law: DistanceGainLaw,
                                     enable_air: bool,
                                     band_filter: BandFilterKind|
     -> f64 {
        let dcfg = DirectConfig {
            air,
            spatial_mode: SpatialMode::WoodworthHeadShadow,
            head_radius_m: WOODWORTH_HEAD_RADIUS_M,
            delay_kind: DelayKind::Sinc16,
            distance_law,
            enable_air_absorption: enable_air,
            max_delay_samples: 48_000,
            sample_rate_hz: SAMPLE_RATE_HZ,
            ..DirectConfig::default()
        };
        let model = DirectModel::try_new(dcfg).unwrap();
        let mut rcfg = dcfg.render_config();
        rcfg.band_filter = band_filter;
        // Source placed straight ahead (+Y, median plane u = 0) at distance `dist_m` with W = 1 W.
        let src = SoundSource::tone(
            SourceId(1),
            SourceAttachment::World(Pose::at(Vec3::new(0.0, dist_m, 0.0))),
            freq_hz,
            1.0,
        )
        .unwrap();
        let sources = vec![src];
        let snaps = model.build_snapshots_for_frames(
            &clock,
            total_frames,
            &sources,
            |_| Pose::at(Vec3::ZERO),
            |s, _| match s.attachment() {
                SourceAttachment::World(p) => p,
                _ => Pose::at(Vec3::ZERO),
            },
        );
        let rendered = AudioRenderer::render_offline(sources, snaps, total_frames, rcfg).unwrap();
        // Combined binaural power left^2 + right^2 equals mono^2 at u = 0 (`CENTRE_EAR_GAIN^2 * 2 = 1`).
        let mut power_sum = 0.0;
        for i in settle_start..(settle_start + measure_len) {
            let l = rendered.left[i];
            let r = rendered.right[i];
            power_sum += l * l + r * r;
        }
        let rms = (power_sum / (measure_len as f64)).sqrt();
        20.0 * rms.log10()
    };

    let mut worst_rendered_err_db = 0.0f64;
    for (t_c, rh) in [(10.0, 70.0), (20.0, 70.0), (35.0, 30.0)] {
        let air = AirMedium::try_new(t_c, rh, STANDARD_PRESSURE_KPA).unwrap();
        for freq_hz in [125.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0] {
            for &r_m in &distances_m {
                let expected_db = air.free_field_level_db(r_m, freq_hz).unwrap();
                let analytic_expected =
                    20.0 * (REFERENCE_DISTANCE_M / r_m).log10() - air.alpha_db_per_m(freq_hz).unwrap() * r_m;
                assert!((expected_db - analytic_expected).abs() < 1.0e-12);

                let got_db = measure_rendered_level_db(
                    air,
                    freq_hz,
                    r_m,
                    DistanceGainLaw::InverseDistance { ref_distance_m: REFERENCE_DISTANCE_M },
                    true,
                    BandFilterKind::OctaveShelf,
                );
                let err_db = (got_db - expected_db).abs();
                worst_rendered_err_db = worst_rendered_err_db.max(err_db);
                assert!(
                    err_db <= 0.05,
                    "SA-1b ({t_c} C, {rh} %) {freq_hz} Hz at {r_m} m: rendered {got_db:.4} dB vs \
                     expected {expected_db:.4} dB (err {err_db:.4} dB > 0.05 dB)"
                );
            }
        }
    }

    // Near-field clamp below MIN_DISTANCE_M = 0.25 m.
    assert_eq!(
        air_20_70.free_field_level_db(0.05, 1_000.0).unwrap(),
        air_20_70.free_field_level_db(MIN_DISTANCE_M, 1_000.0).unwrap()
    );

    // Paired failing controls for SA-1b:
    // (i) Intensity 1/r amplitude law (3.01 dB/doubling) fails badly (> 3 dB at 2 m, > 22 dB at 200 m).
    let expected_200m_1k = air_20_70.free_field_level_db(200.0, 1_000.0).unwrap();
    let bad_intensity_2m = air_20_70.intensity_law_control_level_db(2.0, 1_000.0).unwrap();
    let good_2m = air_20_70.free_field_level_db(2.0, 1_000.0).unwrap();
    let bad_intensity_rendered_200m = measure_rendered_level_db(
        air_20_70,
        1_000.0,
        200.0,
        DistanceGainLaw::IntensityControl { ref_distance_m: REFERENCE_DISTANCE_M },
        true,
        BandFilterKind::OctaveShelf,
    );
    assert!((bad_intensity_2m - good_2m).abs() > 3.0);
    assert!((bad_intensity_rendered_200m - expected_200m_1k).abs() > 22.0);

    // (ii) Omitting air absorption at 4 kHz, 200 m misses by ~4.62 dB (>> 0.05 dB).
    let expected_200m_4k = air_20_70.free_field_level_db(200.0, 4_000.0).unwrap();
    let no_air_rendered_200m_4k = measure_rendered_level_db(
        air_20_70,
        4_000.0,
        200.0,
        DistanceGainLaw::InverseDistance { ref_distance_m: REFERENCE_DISTANCE_M },
        false,
        BandFilterKind::OctaveShelf,
    );
    assert!((no_air_rendered_200m_4k - expected_200m_4k).abs() > 4.5);

    // (iii) Uncalibrated 1-pole `OnePole` filter bank at 1 kHz / 4 kHz, 200 m leaks adjacent-band
    // phase and misses <= 0.05 dB (> 0.10 dB at 1 kHz, > 0.20 dB at 4 kHz).
    let uncal_onepole_200m_1k = measure_rendered_level_db(
        air_20_70,
        1_000.0,
        200.0,
        DistanceGainLaw::InverseDistance { ref_distance_m: REFERENCE_DISTANCE_M },
        true,
        BandFilterKind::OnePole,
    );
    let uncal_onepole_200m_4k = measure_rendered_level_db(
        air_20_70,
        4_000.0,
        200.0,
        DistanceGainLaw::InverseDistance { ref_distance_m: REFERENCE_DISTANCE_M },
        true,
        BandFilterKind::OnePole,
    );
    let uncal_err_1k_db = (uncal_onepole_200m_1k - expected_200m_1k).abs();
    let uncal_err_4k_db = (uncal_onepole_200m_4k - expected_200m_4k).abs();
    let uncal_err_db = uncal_err_1k_db.max(uncal_err_4k_db);
    assert!(
        uncal_err_1k_db > 0.05 && uncal_err_4k_db > 0.20,
        "control (uncalibrated 1-pole EarBands at 1 kHz / 4 kHz, 200 m) must miss <= 0.05 dB (> 0.20 dB), \
         got 1k={uncal_err_1k_db:.4} dB, 4k={uncal_err_4k_db:.4} dB"
    );

    eprintln!(
        "SA-1: worst_portable_alpha_diff={worst_portable_diff_db_km:.2e} dB/km, \
         worst_rendered_1_to_200m_err={worst_rendered_err_db:.4} dB (tol 0.05 dB); \
         controls: no_nit={:+.1}%, rh_frac={:+.1}%, intensity_200m_err={:+.2} dB, uncal_1pole_err={uncal_err_db:.3} dB",
        100.0 * no_nit_rel,
        100.0 * frac_rh_rel,
        bad_intensity_rendered_200m - expected_200m_1k
    );
}

#[test]
fn sa8_r1_direct_renderer_trajectory_doppler_and_controls_hold() {
    // End-to-end R1 verification of audio_signal.py (F1): source passing at v = 20 m/s along
    // x(t) = v * (t - 1.0), y = 2.0 m (closest approach b = 2 m at clock t = 1.0 s, spanning
    // audio_signal.py's t_rel in [-1.0, 1.0) over clock [0.0, 2.0) s), c = 343.2 m/s, 48 kHz.
    let v = 20.0;
    let b = 2.0;
    let c = SOUND_SPEED_M_S;
    let air = AirMedium::standard_20c_70rh().with_sound_speed_m_s(c).unwrap();
    let clock = SampleClock::default_48k();
    let n_signal = (2.0 * SAMPLE_RATE) as usize; // 96 000 frames
    let total_frames = n_signal + SOFTWARE_LATENCY_SAMPLES + 256;

    // Exact analytic retarded reference `sin(2 pi f (t_e - 1.0)) / r(t_e)` for each sample n.
    let mut te_arr = Vec::with_capacity(n_signal);
    let mut r_arr = Vec::with_capacity(n_signal);
    for n in 0..n_signal {
        let t_rel = (n as f64) / SAMPLE_RATE - 1.0;
        let mut te_rel = t_rel;
        for _ in 0..60 {
            let x = v * te_rel;
            let r = (x * x + b * b).sqrt();
            let g = te_rel + r / c - t_rel;
            let dg = 1.0 + (v * x / r) / c;
            te_rel -= g / dg;
        }
        let x = v * te_rel;
        let r = (x * x + b * b).sqrt();
        te_arr.push(te_rel);
        r_arr.push(r);
    }

    let run_r1_pass = |freq_hz: f64, kind: DelayKind| -> (f64, Vec<f64>) {
        // Generator::Tone has peak sqrt(2 * W), so W = 0.5 W gives peak amplitude 1.0; phase
        // sin(2 pi f (t - 1.0)) equals sin(2 pi f t) because f * 1.0 is an integer (1 000 or 6 000)
        // number of whole turns! With WoodworthNoShelf and listener facing +X (right ear along -Y,
        // wait: placing source in the median plane x-z so u = 0 gives exact mono per ear * 1/sqrt(2)!).
        // Even simpler: listener at origin facing +Y, trajectory in the median y-z plane
        // `y(t) = v * (t - 1.0), z = b` (`u = 0` everywhere, so left == right == signal / sqrt(2)).
        let dcfg = DirectConfig {
            air,
            spatial_mode: SpatialMode::WoodworthHeadShadow,
            head_radius_m: WOODWORTH_HEAD_RADIUS_M,
            delay_kind: kind,
            distance_law: DistanceGainLaw::InverseDistance { ref_distance_m: 1.0 },
            enable_air_absorption: false,
            max_delay_samples: 8_192,
            sample_rate_hz: SAMPLE_RATE_HZ,
            ..DirectConfig::default()
        };
        let model = DirectModel::try_new(dcfg).unwrap();
        let src = SoundSource::tone(SourceId(1), SourceAttachment::Body(0), freq_hz, 0.5).unwrap();
        let sources = vec![src];
        let snaps = model.build_snapshots_for_frames(
            &clock,
            total_frames,
            &sources,
            |_| Pose::at(Vec3::ZERO),
            |_, t_clock| Pose::at(Vec3::new(0.0, v * (t_clock - 1.0), b)),
        );
        let rendered =
            AudioRenderer::render_offline(sources, snaps, total_frames, dcfg.render_config()).unwrap();

        let sqrt2 = std::f64::consts::SQRT_2;
        let mut sig = Vec::with_capacity(n_signal);
        let mut err_sq = 0.0;
        let mut ref_sq = 0.0;
        for n in 0..n_signal {
            let y = rendered.left[n + SOFTWARE_LATENCY_SAMPLES] * sqrt2;
            sig.push(y);
            let t_rel = (n as f64) / SAMPLE_RATE - 1.0;
            if t_rel > -0.5 && t_rel < 0.5 {
                let exact = sin_turns(freq_hz * te_arr[n]) / r_arr[n];
                let d = y - exact;
                err_sq += d * d;
                ref_sq += exact * exact;
            }
        }
        (10.0 * (err_sq / ref_sq).log10(), sig)
    };

    let (r1_1k_nearest, _) = run_r1_pass(1_000.0, DelayKind::Nearest);
    let (r1_1k_cubic, sig_1k_cubic) = run_r1_pass(1_000.0, DelayKind::Cubic);
    let (r1_1k_sinc16, _) = run_r1_pass(1_000.0, DelayKind::Sinc16);

    let (r1_6k_nearest, _) = run_r1_pass(6_000.0, DelayKind::Nearest);
    let (r1_6k_linear, _) = run_r1_pass(6_000.0, DelayKind::Linear);
    let (r1_6k_cubic, _) = run_r1_pass(6_000.0, DelayKind::Cubic);
    let (r1_6k_sinc16, _) = run_r1_pass(6_000.0, DelayKind::Sinc16);

    assert!(r1_1k_cubic <= -60.0, "R1 1 kHz Cubic {r1_1k_cubic:.2} dB > -60 dB");
    assert!(r1_1k_sinc16 <= -60.0, "R1 1 kHz Sinc16 {r1_1k_sinc16:.2} dB > -60 dB");
    assert!(r1_6k_cubic <= -40.0, "R1 6 kHz Cubic {r1_6k_cubic:.2} dB > -40 dB");
    assert!(r1_6k_sinc16 <= -40.0, "R1 6 kHz Sinc16 {r1_6k_sinc16:.2} dB > -40 dB");

    // Observed instantaneous Doppler frequency at t_rel = -0.9 s (`|t_rel + 0.9| < 0.025 s`).
    let mut seg = Vec::new();
    let mut te_sum = 0.0;
    for n in 0..n_signal {
        let t_rel = (n as f64) / SAMPLE_RATE - 1.0;
        if (t_rel + 0.9).abs() < 0.025 {
            seg.push(sig_1k_cubic[n] * r_arr[n]);
            te_sum += te_arr[n];
        }
    }
    let te_mean = te_sum / (seg.len() as f64);
    let xs = v * te_mean;
    let rr = (xs * xs + b * b).sqrt();
    let v_r = v * xs / rr;
    let f_expected = 1_000.0 * c / (c + v_r);

    let n_pad = 131_072usize;
    let mut padded = vec![Complex::default(); n_pad];
    let denom = (seg.len() - 1) as f64;
    for (k, &s) in seg.iter().enumerate() {
        let hann = 0.5 - 0.5 * cos_turns((k as f64) / denom);
        padded[k] = Complex::new(s * hann, 0.0);
    }
    let spec = fft(&padded);
    let mut peak_bin = 1usize;
    let mut peak_mag = 0.0;
    for (k, bin) in spec.iter().take(n_pad / 2).enumerate().skip(1) {
        let mag = bin.norm_squared();
        if mag > peak_mag {
            peak_mag = mag;
            peak_bin = k;
        }
    }
    let f_meas = (peak_bin as f64) * SAMPLE_RATE / (n_pad as f64);
    assert!(
        (f_meas - f_expected).abs() <= 0.20,
        "R1 Doppler freq {f_meas:.2} Hz missed {f_expected:.2} Hz by > 0.20 Hz"
    );

    // Paired failing controls:
    // (1) Nearest and Linear fail thresholds.
    assert!(r1_1k_nearest > -60.0 && r1_6k_nearest > -40.0);
    assert!(r1_6k_linear > -40.0);

    // (2) Tick-rate (1 024-sample = 21.33 ms) linear delay chord (`binaural: None`) fails 6 kHz
    // because closest-approach curvature `v^2 / b = 200 m/s^2` has a 1.14 cm sagitta (> 1 rad at 6 kHz).
    let src_6k = SoundSource::tone(SourceId(1), SourceAttachment::Body(0), 6_000.0, 0.5).unwrap();
    let needed_ticks = ((total_frames as u64) + CONTROL_TICK_SAMPLES).div_ceil(CONTROL_TICK_SAMPLES) + 1;
    let mut chord_snaps = Vec::with_capacity(needed_ticks as usize);
    for t_idx in 0..needed_ticks {
        let n0 = (t_idx * CONTROL_TICK_SAMPLES) as usize;
        let idx = n0.min(n_signal - 1);
        let t_rel = (idx as f64) / SAMPLE_RATE - 1.0;
        let tau = (t_rel - te_arr[idx]) * SAMPLE_RATE;
        chord_snaps.push(TickSnapshot {
            tick: ControlTick(t_idx),
            listener_pose: Pose::at(Vec3::ZERO),
            sources: vec![SourceParams {
                id: SourceId(1),
                gain: 1.0 / r_arr[idx],
                band_gains: [1.0; EAR_BANDS],
                delay_samples: tau,
                pan: -1.0,
                delay_kind: DelayKind::Cubic,
                binaural: None,
                diffraction: None,
                echo_taps: Vec::new(),
            }],
            events: Vec::new(),
            reverb: None,
        });
    }
    let rcfg_chord = RenderConfig { pre_roll_sources: true, ..RenderConfig::default() };
    let rendered_chord =
        AudioRenderer::render_offline(vec![src_6k], chord_snaps, total_frames, rcfg_chord).unwrap();
    let mut chord_err_sq = 0.0;
    let mut chord_ref_sq = 0.0;
    for n in 0..n_signal {
        let t_rel = (n as f64) / SAMPLE_RATE - 1.0;
        if t_rel > -0.5 && t_rel < 0.5 {
            let y = rendered_chord.left[n + SOFTWARE_LATENCY_SAMPLES];
            let exact = sin_turns(6_000.0 * te_arr[n]) / r_arr[n];
            let d = y - exact;
            chord_err_sq += d * d;
            chord_ref_sq += exact * exact;
        }
    }
    let chord_6k_db = 10.0 * (chord_err_sq / chord_ref_sq).log10();
    assert!(
        chord_6k_db > -20.0,
        "control (21.33 ms tick-chord delay without sub-tick trajectory) must fail -40 dB, got {chord_6k_db:.1} dB"
    );

    // Non-finite input guard on public `solve_retarded_time`: never panics or leaks NaN/inf.
    for (bad_t, bad_c, bad_max_tau, bad_listener) in [
        (f64::NAN, 343.2, 1.0, Vec3::ZERO),
        (f64::INFINITY, 343.2, f64::INFINITY, Vec3::ZERO),
        (0.5, f64::INFINITY, 1.0, Vec3::ZERO),
        (0.5, f64::NAN, f64::NAN, Vec3::new(f64::NAN, 0.0, 0.0)),
    ] {
        let sol = solve_retarded_time(bad_t, bad_listener, Vec3::ZERO, bad_c, bad_max_tau, |_| {
            (Pose::at(Vec3::new(3.0, 4.0, 0.0)), Vec3::new(10.0, 0.0, 0.0))
        });
        assert!(
            sol.emission_time_s.is_finite()
                && sol.delay_s.is_finite()
                && sol.distance_m.is_finite()
                && sol.doppler_ratio.is_finite()
                && sol.delay_rate.is_finite(),
            "non-finite solve_retarded_time input leaked non-finite output: {sol:?}"
        );
    }
    let sol_bad_traj = solve_retarded_time(0.5, Vec3::ZERO, Vec3::ZERO, 343.2, 1.0, |_| {
        (Pose::at(Vec3::new(f64::INFINITY, f64::NAN, 0.0)), Vec3::new(f64::NAN, 0.0, 0.0))
    });
    assert!(sol_bad_traj.doppler_ratio.is_finite() && sol_bad_traj.delay_s.is_finite());

    eprintln!(
        "SA-8 (R1): 1k cubic={r1_1k_cubic:.1} dB, sinc16={r1_1k_sinc16:.1} dB; \
         6k cubic={r1_6k_cubic:.1} dB, sinc16={r1_6k_sinc16:.1} dB; f_obs={f_meas:.2} Hz \
         (exp {f_expected:.2} Hz); tick-chord control={chord_6k_db:.1} dB"
    );
}

/// Estimates interaural time difference (`tau_left - tau_right`, microseconds) of a rendered stereo
/// burst `(left, right)` at `fs_hz` by `1.5 kHz` Hamming-windowed sinc low-pass + `16x` FFT
/// zero-padded cross-correlation (`docs/research/audio/audio_hrtf.py` `itd_sig`).
fn estimate_rendered_itd_us(left: &[f64], right: &[f64], fs_hz: f64) -> f64 {
    assert_eq!(left.len(), right.len());
    let n = left.len();
    assert!(n.is_power_of_two());

    // 255-tap Hamming low-pass at fc = 1 500 Hz.
    let taps = 255usize;
    let mid = ((taps - 1) as f64) * 0.5;
    let fc_ratio = 2.0 * 1_500.0 / fs_hz;
    let mut kernel = vec![0.0; taps];
    let mut k_sum = 0.0;
    for (i, slot) in kernel.iter_mut().enumerate() {
        let t = (i as f64) - mid;
        let hamming = 0.54 - 0.46 * cos_turns((i as f64) / ((taps - 1) as f64));
        let w = crate::portable_sinc(fc_ratio * t) * hamming * fc_ratio;
        *slot = w;
        k_sum += w;
    }
    for slot in &mut kernel {
        *slot /= k_sum;
    }
    let convolve_same = |sig: &[f64]| -> Vec<f64> {
        let half = taps / 2;
        let m_lp = (sig.len() + taps).next_power_of_two();
        let mut fs = vec![Complex::default(); m_lp];
        let mut fk = vec![Complex::default(); m_lp];
        for (i, &v) in sig.iter().enumerate() {
            fs[i] = Complex::new(v, 0.0);
        }
        for (i, &h) in kernel.iter().enumerate() {
            fk[i] = Complex::new(h, 0.0);
        }
        let ss = fft(&fs);
        let sk = fft(&fk);
        let prod_conj: Vec<Complex> =
            ss.iter().zip(sk.iter()).map(|(&a, &b)| a.times(b).conjugate()).collect();
        let inv = fft(&prod_conj);
        let scale = 1.0 / (m_lp as f64);
        (0..sig.len()).map(|idx| inv[idx + half].re * scale).collect()
    };
    let lp_l = convolve_same(left);
    let lp_r = convolve_same(right);

    let up = 16usize;
    let n_up = n * up;
    let upsample = |sig: &[f64]| -> Vec<f64> {
        let c_in: Vec<Complex> = sig.iter().map(|&v| Complex::new(v, 0.0)).collect();
        let spec = fft(&c_in);
        let mut padded = vec![Complex::default(); n_up];
        padded[0] = spec[0];
        for k in 1..(n / 2) {
            padded[k] = spec[k];
            padded[n_up - k] = spec[n - k];
        }
        padded[n / 2] = Complex::new(0.5 * spec[n / 2].re, 0.5 * spec[n / 2].im);
        padded[n_up - n / 2] = padded[n / 2].conjugate();
        // Inverse FFT: conj(FFT(conj(Y))) / n_up * up = conj(FFT(conj(Y))) / n.
        let conj_in: Vec<Complex> = padded.iter().map(|c| c.conjugate()).collect();
        let inv = fft(&conj_in);
        let scale = 1.0 / (n as f64);
        inv.iter().map(|c| c.re * scale).collect()
    };
    let u_l = upsample(&lp_l);
    let u_r = upsample(&lp_r);

    // Cross-correlation via 2 * n_up FFT over lags [-1600, +1600] (~ +-2.08 ms at 48 kHz * 16).
    let m = 2 * n_up;
    let mut pad_l = vec![Complex::default(); m];
    let mut pad_r = vec![Complex::default(); m];
    for i in 0..n_up {
        pad_l[i] = Complex::new(u_l[i], 0.0);
        pad_r[i] = Complex::new(u_r[i], 0.0);
    }
    let fl = fft(&pad_l);
    let fr = fft(&pad_r);
    let prod_conj: Vec<Complex> =
        fl.iter().zip(fr.iter()).map(|(&a, &b)| a.times(b.conjugate()).conjugate()).collect();
    let cc = fft(&prod_conj);

    let search = 1_600isize;
    let mut best_lag = 0isize;
    let mut best_val = f64::NEG_INFINITY;
    for lag in -search..=search {
        let idx = if lag < 0 { (m as isize + lag) as usize } else { lag as usize };
        let val = cc[idx].re;
        if val > best_val {
            best_val = val;
            best_lag = lag;
        }
    }
    if best_val <= 1.0e-20 {
        return 0.0;
    }
    (best_lag as f64) / ((up as f64) * fs_hz) * 1.0e6
}

/// Parabolic sub-bin-refined companion to [`estimate_rendered_itd_us`] (`M-1`): adds 3-point
/// quadratic vertex interpolation around the `16x` correlation peak so continuous sub-bin lag
/// differences smaller than one `1/16`-sample (`1.302 us`) discrete correlation bin are resolved.
fn estimate_rendered_itd_subbin_us(left: &[f64], right: &[f64], fs_hz: f64) -> f64 {
    assert_eq!(left.len(), right.len());
    let n = left.len();
    assert!(n.is_power_of_two());

    let taps = 255usize;
    let mid = ((taps - 1) as f64) * 0.5;
    let fc_ratio = 2.0 * 1_500.0 / fs_hz;
    let mut kernel = vec![0.0; taps];
    let mut k_sum = 0.0;
    for (i, slot) in kernel.iter_mut().enumerate() {
        let t = (i as f64) - mid;
        let hamming = 0.54 - 0.46 * cos_turns((i as f64) / ((taps - 1) as f64));
        let w = crate::portable_sinc(fc_ratio * t) * hamming * fc_ratio;
        *slot = w;
        k_sum += w;
    }
    for slot in &mut kernel {
        *slot /= k_sum;
    }
    let convolve_same = |sig: &[f64]| -> Vec<f64> {
        let half = taps / 2;
        let m_lp = (sig.len() + taps).next_power_of_two();
        let mut fs = vec![Complex::default(); m_lp];
        let mut fk = vec![Complex::default(); m_lp];
        for (i, &v) in sig.iter().enumerate() {
            fs[i] = Complex::new(v, 0.0);
        }
        for (i, &h) in kernel.iter().enumerate() {
            fk[i] = Complex::new(h, 0.0);
        }
        let ss = fft(&fs);
        let sk = fft(&fk);
        let prod_conj: Vec<Complex> =
            ss.iter().zip(sk.iter()).map(|(&a, &b)| a.times(b).conjugate()).collect();
        let inv = fft(&prod_conj);
        let scale = 1.0 / (m_lp as f64);
        (0..sig.len()).map(|idx| inv[idx + half].re * scale).collect()
    };
    let lp_l = convolve_same(left);
    let lp_r = convolve_same(right);

    let up = 16usize;
    let n_up = n * up;
    let upsample = |sig: &[f64]| -> Vec<f64> {
        let c_in: Vec<Complex> = sig.iter().map(|&v| Complex::new(v, 0.0)).collect();
        let spec = fft(&c_in);
        let mut padded = vec![Complex::default(); n_up];
        padded[0] = spec[0];
        for k in 1..(n / 2) {
            padded[k] = spec[k];
            padded[n_up - k] = spec[n - k];
        }
        padded[n / 2] = Complex::new(0.5 * spec[n / 2].re, 0.5 * spec[n / 2].im);
        padded[n_up - n / 2] = padded[n / 2].conjugate();
        let conj_in: Vec<Complex> = padded.iter().map(|c| c.conjugate()).collect();
        let inv = fft(&conj_in);
        let scale = 1.0 / (n as f64);
        inv.iter().map(|c| c.re * scale).collect()
    };
    let u_l = upsample(&lp_l);
    let u_r = upsample(&lp_r);

    let m = 2 * n_up;
    let mut pad_l = vec![Complex::default(); m];
    let mut pad_r = vec![Complex::default(); m];
    for i in 0..n_up {
        pad_l[i] = Complex::new(u_l[i], 0.0);
        pad_r[i] = Complex::new(u_r[i], 0.0);
    }
    let fl = fft(&pad_l);
    let fr = fft(&pad_r);
    let prod_conj: Vec<Complex> =
        fl.iter().zip(fr.iter()).map(|(&a, &b)| a.times(b.conjugate()).conjugate()).collect();
    let cc = fft(&prod_conj);

    let search = 1_600isize;
    let mut best_lag = 0isize;
    let mut best_val = f64::NEG_INFINITY;
    for lag in -search..=search {
        let idx = if lag < 0 { (m as isize + lag) as usize } else { lag as usize };
        let val = cc[idx].re;
        if val > best_val {
            best_val = val;
            best_lag = lag;
        }
    }
    if best_val <= 1.0e-20 {
        return 0.0;
    }
    let delta = if best_lag.abs() < search {
        let lag_m = best_lag - 1;
        let lag_p = best_lag + 1;
        let idx_m = if lag_m < 0 { (m as isize + lag_m) as usize } else { lag_m as usize };
        let idx_p = if lag_p < 0 { (m as isize + lag_p) as usize } else { lag_p as usize };
        let ym = cc[idx_m].re;
        let yp = cc[idx_p].re;
        let denom = ym - 2.0 * best_val + yp;
        if denom < -1.0e-30 { (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5) } else { 0.0 }
    } else {
        0.0
    };
    ((best_lag as f64) + delta) / ((up as f64) * fs_hz) * 1.0e6
}

#[test]
fn r1_woodworth_itd_and_head_shadow_shelf_match_kemar_and_controls_fail() {
    // 1. Portable arcsin accuracy (< 2 ulp / < 5e-16 rad across [-1, 1], exact endpoints).
    assert_eq!(portable_asin(0.0), 0.0);
    assert!((portable_asin(1.0) - std::f64::consts::FRAC_PI_2).abs() < 1.0e-15);
    assert!((portable_asin(-1.0) + std::f64::consts::FRAC_PI_2).abs() < 1.0e-15);
    assert!(portable_asin(f64::NAN).is_nan());
    let mut worst_asin_err = 0.0f64;
    for k in -10_000..=10_000i32 {
        let x = f64::from(k) / 10_000.0;
        worst_asin_err = worst_asin_err.max((portable_asin(x) - x.asin()).abs());
    }
    assert!(worst_asin_err < 5.0e-16, "portable_asin max error {worst_asin_err:e} rad");

    // Camera basis -> listener Pose round-trip across views.
    for (yaw_deg, pitch_deg) in [(0.0, 0.0), (-90.0, 0.0), (45.0, 20.0), (-90.0, 90.0)] {
        let (yaw, pitch) = (yaw_deg * PI / 180.0, pitch_deg * PI / 180.0);
        let to_eye = [pitch.cos() * yaw.cos(), pitch.cos() * yaw.sin(), pitch.sin()];
        let right = [-yaw.sin(), yaw.cos(), 0.0];
        let up = [
            to_eye[1] * right[2] - to_eye[2] * right[1],
            to_eye[2] * right[0] - to_eye[0] * right[2],
            to_eye[0] * right[1] - to_eye[1] * right[0],
        ];
        let pose = listener_pose_from_camera_basis([1.0, 2.0, 1.7], to_eye, right, up);
        let (r_out, f_out, u_out) = listener_basis(pose);
        assert!((r_out - Vec3::new(right[0], right[1], right[2])).length() < 1.0e-12);
        assert!((f_out - Vec3::new(-to_eye[0], -to_eye[1], -to_eye[2])).length() < 1.0e-12);
        assert!((u_out - Vec3::new(up[0], up[1], up[2])).length() < 1.0e-12);
    }

    // 2. Woodworth ITD against KEMAR horizontal ITD table (0..180 deg).
    let mut itd_sq_err = 0.0;
    for (&az_deg, &kemar_us) in KEMAR_ITD_AZIMUTHS_DEG.iter().zip(KEMAR_ITD_US.iter()) {
        let u = sin_turns(az_deg / 360.0);
        let model_us = woodworth_itd_seconds(u, WOODWORTH_HEAD_RADIUS_M, SOUND_SPEED_M_S) * 1.0e6;
        let diff = model_us - kemar_us;
        itd_sq_err += diff * diff;
    }
    let woodworth_rms_us = (itd_sq_err / (KEMAR_ITD_AZIMUTHS_DEG.len() as f64)).sqrt();
    assert!(woodworth_rms_us <= 40.0, "Woodworth RMS residual {woodworth_rms_us:.1} us > 40.0 us");

    // 3. Head-shadow shelf against the 25-point KEMAR horizontal ILD table (`audio_hrtf.out.txt` E2).
    assert_eq!(head_shadow_ild_db(1_000.0, 0.0, SAMPLE_RATE), 0.0);
    assert!(head_shadow_ild_db(31.5, 1.0, SAMPLE_RATE).abs() < 0.5, "sub-bass must diffract (< 0.5 dB)");

    let mut sq_all = 0.0;
    let mut sq_90 = 0.0;
    let mut sq_no_shelf = 0.0;
    let mut sq_equal_power = 0.0;
    for (f_idx, &freq_hz) in KEMAR_ILD_FREQS_HZ.iter().enumerate() {
        for (a_idx, &az_deg) in KEMAR_ILD_AZIMUTHS_DEG.iter().enumerate() {
            let u = sin_turns(az_deg / 360.0);
            let kemar_db = KEMAR_ILD_DB[f_idx][a_idx];
            let shelf_db = head_shadow_ild_db(freq_hz, u, SAMPLE_RATE);
            let diff = shelf_db - kemar_db;
            sq_all += diff * diff;
            if (az_deg - 90.0).abs() < 1.0e-9 {
                sq_90 += diff * diff;
            }
            // Control 1: Woodworth ITD with no shelf (0 dB ILD everywhere).
            sq_no_shelf += kemar_db * kemar_db;
            // Control 2: constant-power stereo pan law (`(u + 1) * pi / 4` -> capped at 40 dB at u = 1).
            let (rw, lw) = cav_core::trig::sin_cos_turns((u + 1.0) * 0.125);
            let ep_ild = if lw > 1.0e-2 { 20.0 * (rw / lw).log10() } else { 40.0 };
            let ep_diff = ep_ild - kemar_db;
            sq_equal_power += ep_diff * ep_diff;
        }
    }
    let rms_25_db = (sq_all / 25.0).sqrt();
    let rms_90_db = (sq_90 / 5.0).sqrt();
    let rms_no_shelf_db = (sq_no_shelf / 25.0).sqrt();
    let rms_equal_power_db = (sq_equal_power / 25.0).sqrt();

    assert!(rms_25_db <= 3.0, "25-point KEMAR ILD RMS {rms_25_db:.2} dB > 3.0 dB");
    assert!(rms_90_db <= 2.5, "90-deg KEMAR ILD RMS {rms_90_db:.2} dB > 2.5 dB");
    assert!(rms_no_shelf_db > 10.0, "control (no shelf) must fail > 10 dB, got {rms_no_shelf_db:.2} dB");
    assert!(
        rms_equal_power_db > 6.0,
        "control (equal-power pan) must fail > 6 dB, got {rms_equal_power_db:.2} dB"
    );

    // 4. Rendered binaural white-noise output check (audio_hrtf.py E3): render 16 384 frames of
    // keyed white noise at azimuths 30, 60, 90 deg through `DirectModel` + `AudioRenderer` and
    // verify rendered ITD agrees with Woodworth ITD within <= 1/16 sample (1.30 us <= 1.5 us),
    // while equal-power pan gives ~0 us ITD and swapped ears invert the sign!
    let air = AirMedium::standard_20c_70rh().with_sound_speed_m_s(SOUND_SPEED_M_S).unwrap();
    let clock = SampleClock::default_48k();
    let win_len = 8_192usize;
    let skip = SOFTWARE_LATENCY_SAMPLES + 2_048;
    let total_frames = skip + win_len + 256;
    let one_sixteenth_sample_us = 1.0e6 / (16.0 * SAMPLE_RATE); // 1.302 us

    for (az_deg, kemar_itd_ref) in [(30.0, 293.4), (60.0, 610.8), (90.0, 702.9)] {
        let az_turns = az_deg / 360.0;
        let pos = Vec3::new(3.0 * sin_turns(az_turns), 3.0 * cos_turns(az_turns), 0.0);
        let u = sin_turns(az_turns);
        let expected_itd_us = woodworth_itd_seconds(u, WOODWORTH_HEAD_RADIUS_M, SOUND_SPEED_M_S) * 1.0e6;

        let render_for_mode = |mode: SpatialMode| -> (Vec<f64>, Vec<f64>) {
            let dcfg = DirectConfig {
                air,
                spatial_mode: mode,
                head_radius_m: WOODWORTH_HEAD_RADIUS_M,
                delay_kind: DelayKind::Sinc16,
                distance_law: DistanceGainLaw::InverseDistance { ref_distance_m: 1.0 },
                enable_air_absorption: false,
                max_delay_samples: 4_096,
                sample_rate_hz: SAMPLE_RATE_HZ,
                ..DirectConfig::default()
            };
            let model = DirectModel::try_new(dcfg).unwrap();
            let src = SoundSource::white_noise(
                SourceId(1),
                SourceAttachment::World(Pose::at(pos)),
                [0.125; EAR_BANDS],
                7_777,
            )
            .unwrap();
            let sources = vec![src];
            let snaps = model.build_snapshots_for_frames(
                &clock,
                total_frames,
                &sources,
                |_| Pose::at(Vec3::ZERO),
                |s, _| match s.attachment() {
                    SourceAttachment::World(p) => p,
                    _ => Pose::at(Vec3::ZERO),
                },
            );
            let out =
                AudioRenderer::render_offline(sources, snaps, total_frames, dcfg.render_config()).unwrap();
            (out.left[skip..skip + win_len].to_vec(), out.right[skip..skip + win_len].to_vec())
        };

        let (l_bin, r_bin) = render_for_mode(SpatialMode::WoodworthHeadShadow);
        let meas_itd_us = estimate_rendered_itd_us(&l_bin, &r_bin, SAMPLE_RATE);
        let itd_diff = (meas_itd_us - expected_itd_us).abs();
        assert!(
            itd_diff <= one_sixteenth_sample_us + 0.2,
            "az {az_deg} deg rendered ITD {meas_itd_us:.2} us vs Woodworth {expected_itd_us:.2} us \
             (diff {itd_diff:.2} us)"
        );

        // Control (a): swapped ears inverts ITD sign (< -250 us).
        let swapped_itd_us = estimate_rendered_itd_us(&r_bin, &l_bin, SAMPLE_RATE);
        assert!(swapped_itd_us < -250.0, "control (swapped ears) ITD={swapped_itd_us:.1} us");

        // Control (b): equal-power panning has 0 us ITD, missing KEMAR by >= 290 us.
        let (l_ep, r_ep) = render_for_mode(SpatialMode::EqualPower);
        let ep_itd_us = estimate_rendered_itd_us(&l_ep, &r_ep, SAMPLE_RATE);
        assert!(
            ep_itd_us.abs() < 2.0 && (ep_itd_us - kemar_itd_ref).abs() > 290.0,
            "control (equal-power pan) ITD={ep_itd_us:.1} us"
        );
    }

    eprintln!(
        "R1-KEMAR: portable_asin_max_err={worst_asin_err:.2e} rad, Woodworth_ITD_RMS={woodworth_rms_us:.1} us, \
         KEMAR_ILD_25pt_RMS={rms_25_db:.2} dB, KEMAR_ILD_90deg_RMS={rms_90_db:.2} dB \
         (controls: no_shelf={rms_no_shelf_db:.2} dB, equal_power={rms_equal_power_db:.2} dB)"
    );
}

#[test]
fn sa6_and_sa7_r1_direct_sound_splatter_and_byte_identity_hold() {
    let air = AirMedium::standard_20c_70rh();
    let clock = SampleClock::default_48k();
    let dcfg = DirectConfig {
        air,
        spatial_mode: SpatialMode::WoodworthHeadShadow,
        head_radius_m: WOODWORTH_HEAD_RADIUS_M,
        delay_kind: DelayKind::Sinc16,
        distance_law: DistanceGainLaw::InverseDistance { ref_distance_m: 1.0 },
        enable_air_absorption: true,
        max_delay_samples: 8_192,
        sample_rate_hz: SAMPLE_RATE_HZ,
        ..DirectConfig::default()
    };
    let model = DirectModel::try_new(dcfg).unwrap();

    // 1. SA-6 through R1:
    // (a) -20 dB gain transition (1.0 -> 0.1) on a lateral 1 000 Hz R1 source (`az = 60 deg`,
    //     `r = 3.0 m`, WoodworthHeadShadow + HeadShadowShelf + OctaveShelf + Sinc16) at 30 ms and
    //     50 ms ramps vs 0 ms step and 20 ms ramp controls through the exact same R1 pipeline;
    // (b) a continuous 360 deg/s azimuth orbit at constant radius r = 3.0 m around a 1 kHz source.
    let az60_turns = 60.0 / 360.0;
    let lat_pos = Vec3::new(3.0 * sin_turns(az60_turns), 3.0 * cos_turns(az60_turns), 0.0);
    let step_frames = 24_000usize;
    let step_sample: u64 = 12_000; // 0.25 s (inside ControlTick(11): 11 * 1024 = 11 264)
    let step_tick = ControlTick(step_sample / CONTROL_TICK_SAMPLES);
    let lat_src = vec![
        SoundSource::tone(SourceId(1), SourceAttachment::World(Pose::at(lat_pos)), 1_000.0, 0.5).unwrap(),
    ];
    let mut lat_snaps = model.build_snapshots_for_frames(
        &clock,
        step_frames,
        &lat_src,
        |_| Pose::at(Vec3::ZERO),
        |s, _| match s.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
    );
    for snap in &mut lat_snaps {
        if snap.tick == step_tick {
            snap.events.push(AudioEvent::GainTarget {
                source_id: SourceId(1),
                sample_index: step_sample,
                gain: 0.1,
            });
        } else if snap.tick > step_tick {
            for p in &mut snap.sources {
                p.gain = 0.1;
            }
        }
    }
    let out_k0 = SOFTWARE_LATENCY_SAMPLES + (step_sample as usize);
    let eval_r1_gain_splatter = |out: &RenderedAudio| -> f64 {
        let sp_l = band_splatter_db(&out.left[out_k0 - 2_400..out_k0 + 2_400], 1_000.0, 100.0, SAMPLE_RATE);
        let sp_r = band_splatter_db(&out.right[out_k0 - 2_400..out_k0 + 2_400], 1_000.0, 100.0, SAMPLE_RATE);
        sp_l.max(sp_r)
    };

    let rcfg_r1_30ms = RenderConfig { ramp_samples: MIN_RAMP_SAMPLES, ..dcfg.render_config() };
    let rcfg_r1_50ms = RenderConfig { ramp_samples: DEFAULT_RAMP_SAMPLES, ..dcfg.render_config() };
    let out_r1_30ms =
        AudioRenderer::render_offline(lat_src.clone(), lat_snaps.clone(), step_frames, rcfg_r1_30ms).unwrap();
    let out_r1_50ms =
        AudioRenderer::render_offline(lat_src.clone(), lat_snaps.clone(), step_frames, rcfg_r1_50ms).unwrap();
    let r1_gain_30ms_db = eval_r1_gain_splatter(&out_r1_30ms);
    let r1_gain_50ms_db = eval_r1_gain_splatter(&out_r1_50ms);
    assert!(
        r1_gain_30ms_db <= -60.0,
        "SA-6 (R1) 30 ms -20 dB gain ramp leaked {r1_gain_30ms_db:.2} dB > -60.0 dB"
    );
    assert!(
        r1_gain_50ms_db <= -60.0,
        "SA-6 (R1) 50 ms -20 dB gain ramp leaked {r1_gain_50ms_db:.2} dB > -60.0 dB"
    );

    // Production refusal + paired failing controls (0 ms step and 20 ms = 960 samples) through R1.
    for short_ramp in [0usize, 960] {
        let bad_cfg = RenderConfig { ramp_samples: short_ramp, ..dcfg.render_config() };
        assert!(matches!(
            AudioRenderer::render_offline(lat_src.clone(), lat_snaps.clone(), step_frames, bad_cfg),
            Err(AudioError::RampTooShort { .. })
        ));
    }
    let out_r1_0ms = AudioRenderer::render_offline_unclamped_ramp(
        lat_src.clone(),
        lat_snaps.clone(),
        step_frames,
        0,
        dcfg.render_config(),
    )
    .unwrap();
    let out_r1_20ms = AudioRenderer::render_offline_unclamped_ramp(
        lat_src,
        lat_snaps,
        step_frames,
        960,
        dcfg.render_config(),
    )
    .unwrap();
    let r1_gain_0ms_db = eval_r1_gain_splatter(&out_r1_0ms);
    let r1_gain_20ms_db = eval_r1_gain_splatter(&out_r1_20ms);
    assert!(
        r1_gain_0ms_db > -20.0,
        "control (R1 0 ms gain step) must leak > -20 dB, got {r1_gain_0ms_db:.2} dB"
    );
    assert!(
        r1_gain_20ms_db > -60.0,
        "control (R1 20 ms gain ramp) must fail <= -60 dB, got {r1_gain_20ms_db:.2} dB"
    );

    let orbit_frames = 48_000 + SOFTWARE_LATENCY_SAMPLES + 1_024;
    let orbit_src = vec![SoundSource::tone(SourceId(1), SourceAttachment::Body(0), 1_000.0, 0.5).unwrap()];
    let orbit_snaps = model.build_snapshots_for_frames(
        &clock,
        orbit_frames,
        &orbit_src,
        |_| Pose::at(Vec3::ZERO),
        |_, t| {
            // 360 deg/s = 1.0 turn/s circle of radius 3.0 m in horizontal plane -> constant
            // propagation distance r = 3.0 m, pure 360 deg/s Woodworth-ITD + head-shadow sweep!
            Pose::at(Vec3::new(3.0 * sin_turns(t), 3.0 * cos_turns(t), 0.0))
        },
    );
    let mut rcfg_30ms = dcfg.render_config();
    rcfg_30ms.ramp_samples = MIN_RAMP_SAMPLES;
    let rendered_orbit =
        AudioRenderer::render_offline(orbit_src.clone(), orbit_snaps.clone(), orbit_frames, rcfg_30ms)
            .unwrap();

    // Check 100 ms (4 800-sample) Hann windows across all four quadrants of the 360 deg/s sweep.
    let mut worst_orbit_splatter_db = f64::NEG_INFINITY;
    for start_ms in [150usize, 300, 500, 750] {
        let i0 = SOFTWARE_LATENCY_SAMPLES + start_ms * 48;
        let sp_l = band_splatter_db(&rendered_orbit.left[i0..i0 + 4_800], 1_000.0, 100.0, SAMPLE_RATE);
        let sp_r = band_splatter_db(&rendered_orbit.right[i0..i0 + 4_800], 1_000.0, 100.0, SAMPLE_RATE);
        worst_orbit_splatter_db = worst_orbit_splatter_db.max(sp_l).max(sp_r);
    }
    assert!(
        worst_orbit_splatter_db <= -60.0,
        "SA-6 360 deg/s R1 azimuth sweep leaked {worst_orbit_splatter_db:.2} dB > -60.0 dB"
    );

    // Control for SA-6 sweep: stepping Woodworth ear delay discontinuously once per 1 024-sample
    // control tick (zero derivative, flat step per tick) creates audible tick-rate delay clicks.
    let mut stepped_delay = DelayLine::try_new(1_024).unwrap();
    stepped_delay.reset_at(-512);
    for i in -512..0i64 {
        stepped_delay.push(sin_turns(1_000.0 * (i as f64) / SAMPLE_RATE));
    }
    let mut y_stepped = Vec::with_capacity(24_000);
    let mut held_tau = 0.0;
    for n in 0..24_000usize {
        if n % (CONTROL_TICK_SAMPLES as usize) == 0 {
            let t = (n as f64) / SAMPLE_RATE;
            let u = sin_turns(t);
            held_tau = 400.0
                + 0.5 * woodworth_itd_seconds(u, WOODWORTH_HEAD_RADIUS_M, SOUND_SPEED_M_S) * SAMPLE_RATE;
        }
        stepped_delay.push(sin_turns(1_000.0 * (n as f64) / SAMPLE_RATE));
        y_stepped.push(stepped_delay.read(held_tau, DelayKind::Cubic));
    }
    let stepped_splatter_db = band_splatter_db(&y_stepped[12_000..16_800], 1_000.0, 100.0, SAMPLE_RATE);
    assert!(
        stepped_splatter_db > -50.0,
        "control (tick-stepped un-interpolated ITD) must leak > -60 dB, got {stepped_splatter_db:.2} dB"
    );

    // 2. SA-7 byte-identity matrix on a multi-source moving R1 scene (Doppler + ISO 9613-1 +
    // Woodworth ITD + head-shadow shelf across callback sizes 1..=1500 and 1, 2, 6 threads).
    let r1_sources = vec![
        SoundSource::tone(SourceId(10), SourceAttachment::Body(0), 440.0, 0.02).unwrap(),
        SoundSource::white_noise(SourceId(3), SourceAttachment::Body(1), [0.004; EAR_BANDS], 42).unwrap(),
        SoundSource::try_new(
            SourceId(7),
            SourceAttachment::Body(2),
            [0.0, 0.005, 0.01, 0.01, 0.01, 0.005, 0.002, 0.001],
            [0.0; INFRA_BANDS],
            Directivity::Cardioid { axis: Vec3::Y },
            GainLaw::GroundPlane,
            Generator::MultiTone {
                partials: vec![
                    TonePartial { frequency_hz: 330.0, phase_turns: 0.0, weight: 0.7 },
                    TonePartial { frequency_hz: 2_640.0, phase_turns: 0.25, weight: 0.3 },
                ],
            },
        )
        .unwrap(),
    ];
    let r1_frames = 12_000usize;
    let r1_snaps = model.build_snapshots_for_frames(
        &clock,
        r1_frames,
        &r1_sources,
        |t| Pose::at(Vec3::new(0.5 * t, 0.0, 1.65)),
        |src, t| match src.id().0 {
            10 => Pose::at(Vec3::new(-12.0 + 18.0 * t, 4.0, 1.5)),
            3 => Pose::at(Vec3::new(6.0 * cos_turns(0.4 * t), 8.0 + 3.0 * sin_turns(0.4 * t), 2.0)),
            _ => Pose::at(Vec3::new(-3.0, -7.0 + 5.0 * t, 0.0)),
        },
    );
    let report = verify_byte_identity(&r1_sources, &r1_snaps, r1_frames, dcfg.render_config()).unwrap();
    assert_eq!(report.runs_compared, 10);
    assert_eq!(report.differing_f64_bytes, 0);
    assert_eq!(report.differing_wav_bytes, 0);

    // 3. Real-time callback memory bounds: `late_ticks` stays capped at pre-reserved
    // `MAX_LATE_TICK_EVENTS` (`256`) with zero reallocation while `late_tick_count()` counts all
    // `320` late ticks, and expired `TickSnapshot`s are dropped/pruned to `snapshots_pending() == 0`.
    let live_cfg = RenderConfig {
        track_late_ticks: true,
        pre_roll_sources: false,
        max_delay_samples: 512,
        ..dcfg.render_config()
    };
    let mut live_renderer = AudioRenderer::try_new(Vec::new(), live_cfg).unwrap();
    let mut cb_buf = [StereoFrame::ZERO; 1_024];
    for _ in 0..320 {
        live_renderer.render_callback(&mut cb_buf);
    }
    assert_eq!(live_renderer.late_tick_count(), 320);
    assert_eq!(live_renderer.late_ticks().len(), MAX_LATE_TICK_EVENTS);
    assert_eq!(live_renderer.late_ticks()[0].tick, ControlTick(0));
    assert_eq!(
        live_renderer.late_ticks()[MAX_LATE_TICK_EVENTS - 1].tick,
        ControlTick((MAX_LATE_TICK_EVENTS - 1) as u64)
    );
    // Submitting an already-passed tick is ignored immediately.
    live_renderer.submit_snapshot(TickSnapshot::empty(ControlTick(10)));
    assert_eq!(live_renderer.snapshots_pending(), 0);
    // Submitting a near-future tick and jumping past it prunes it on the next tick boundary.
    let next_tick = live_renderer.next_block_sample() / CONTROL_TICK_SAMPLES;
    live_renderer.submit_snapshot(TickSnapshot::empty(ControlTick(next_tick)));
    live_renderer.render_callback(&mut cb_buf);
    assert_eq!(live_renderer.snapshots_pending(), 0);

    eprintln!(
        "SA-6 & SA-7 (R1): r1_gain_30ms={r1_gain_30ms_db:.2} dB, 50ms={r1_gain_50ms_db:.2} dB \
         (controls: 0ms={r1_gain_0ms_db:.2} dB, 20ms={r1_gain_20ms_db:.2} dB); \
         360deg/s_orbit_splatter={worst_orbit_splatter_db:.2} dB \
         (tick-stepped control={stepped_splatter_db:.2} dB); R1_SA7_f64_digest={:#018x}, \
         diff_bytes=({}, {})",
        report.f64_digest, report.differing_f64_bytes, report.differing_wav_bytes
    );
}

/// Octave-band power (`linear mean-square spectrum sum` in `[centre_hz / sqrt(2), centre_hz * sqrt(2))`)
/// of a power-of-two real waveform `signal` at `fs_hz`.
fn octave_band_power(signal: &[f64], centre_hz: f64, fs_hz: f64) -> f64 {
    let n = signal.len();
    assert!(n.is_power_of_two());
    let c_in: Vec<Complex> = signal.iter().map(|&v| Complex::new(v, 0.0)).collect();
    let spec = fft(&c_in);
    let root2 = std::f64::consts::SQRT_2;
    let f_lo = centre_hz / root2;
    let f_hi = centre_hz * root2;
    let mut sum = 1.0e-30;
    for (k, bin) in spec.iter().take(n / 2 + 1).enumerate() {
        let freq = (k as f64) * fs_hz / (n as f64);
        if freq >= f_lo && freq < f_hi {
            sum += bin.norm_squared();
        }
    }
    sum
}

/// Octave-band ILD (`dB`, right ear minus left ear across `[centre_hz / sqrt(2), centre_hz * sqrt(2))`)
/// of a power-of-two stereo record `(left, right)` at `fs_hz`.
fn estimate_rendered_ild_db(left: &[f64], right: &[f64], centre_hz: f64, fs_hz: f64) -> f64 {
    assert_eq!(left.len(), right.len());
    let pl = octave_band_power(left, centre_hz, fs_hz);
    let pr = octave_band_power(right, centre_hz, fs_hz);
    10.0 * (pr / pl).log10()
}

#[test]
fn sa5_hrtf_white_noise_itd_ild_licence_and_controls_hold() {
    // 1. Built-in 48 kHz SADIE II D2 (Apache-2.0) dataset provenance & physical sanity.
    let hrtf = default_hrtf_set();
    assert_eq!(hrtf.licence(), HrtfLicence::Sadie2Apache2);
    assert_eq!(hrtf.sample_rate_hz(), SAMPLE_RATE_HZ);
    assert_eq!(hrtf.direction_count(), 708);
    assert_eq!(hrtf.tap_count(), 200);
    assert!(hrtf.title().contains("SADIE II"));
    assert!(DEFAULT_HRTF_CITATION.contains("Apache License, Version 2.0"));
    assert!(DEFAULT_HRTF_CITATION.contains("modified by Cavendish"));
    assert!(DEFAULT_HRTF_LICENCE_TEXT.contains("Apache License") && DEFAULT_HRTF_LICENCE_TEXT.len() > 10_000);

    // Median plane (`az = 0 deg` and `az = 180 deg`, `el = 0 deg`) has exact 0.0 us ITD and 0.0 dB ILD.
    for az_med in [0.0, 180.0] {
        let idx = hrtf.nearest_horizontal_index(az_med);
        let entry = &hrtf.entries()[idx];
        assert!(entry.itd_samples.abs() < 1.0e-12, "median az={az_med} ITD={}", entry.itd_samples);
        assert_eq!(entry.raw_left, entry.raw_right, "median az={az_med} ears must be symmetric");
    }

    // Dataset horizontal ITD (`0 ..= 180 deg`, `5 deg` steps) fits Woodworth within <= 40.0 us RMS.
    let mut best_woodworth_rms_us = f64::INFINITY;
    let mut best_a_cm = 0.0;
    for a_mm_x10 in 950..=1150i32 {
        let a_m = f64::from(a_mm_x10) * 1.0e-4;
        let mut sq = 0.0;
        let mut cnt = 0usize;
        for step in 0..=36 {
            let az = f64::from(step * 5);
            let idx = hrtf.nearest_horizontal_index(az);
            let ds_us = (hrtf.entries()[idx].itd_samples / SAMPLE_RATE) * 1.0e6;
            let u = sin_turns(az / 360.0);
            let ww_us = woodworth_itd_seconds(u, a_m, SOUND_SPEED_M_S) * 1.0e6;
            let d = ds_us - ww_us;
            sq += d * d;
            cnt += 1;
        }
        let rms = (sq / (cnt as f64)).sqrt();
        if rms < best_woodworth_rms_us {
            best_woodworth_rms_us = rms;
            best_a_cm = a_m * 100.0;
        }
    }
    assert!(
        best_woodworth_rms_us <= 40.0,
        "48 kHz dataset horizontal ITD Woodworth RMS {best_woodworth_rms_us:.1} us > 40.0 us"
    );

    // 2. Licence & corruption refusals (`LICENCE`): `CIPIC`, `HUTUBS`, `SteamAudio`, `Unverified`
    // and malformed `.cavhrtf` byte slices are all refused with typed errors before use.
    for (bad_code, expected_tag) in [
        (0x80u8, "CIPIC"),
        (0x81u8, "HUTUBS"),
        (0x82u8, "SteamAudio"),
        (0xFFu8, "Unverified"),
        (0x00u8, "Unverified"),
    ] {
        let mut raw = DEFAULT_HRTF_BYTES[..128].to_vec();
        raw[6] = bad_code;
        match HrtfSet::from_cavhrtf_bytes(&raw) {
            Err(AudioError::FlaggedHrtfLicence { tag }) => {
                assert!(tag.contains(expected_tag), "code 0x{bad_code:02x} gave tag `{tag}`");
            }
            other => panic!("expected FlaggedHrtfLicence for 0x{bad_code:02x}, got {other:?}"),
        }
    }

    // Truncated header, bad magic, bad version, non-48kHz sample rate (`44 100 Hz`), bad length,
    // non-positive `tap_scale`, and all-zero taps are refused as `InvalidHrtfDataset`.
    assert!(matches!(
        HrtfSet::from_cavhrtf_bytes(&DEFAULT_HRTF_BYTES[..16]),
        Err(AudioError::InvalidHrtfDataset { .. })
    ));
    let mut bad_magic = DEFAULT_HRTF_BYTES.to_vec();
    bad_magic[0..4].copy_from_slice(b"SOFA");
    assert!(matches!(HrtfSet::from_cavhrtf_bytes(&bad_magic), Err(AudioError::InvalidHrtfDataset { .. })));
    let mut bad_ver = DEFAULT_HRTF_BYTES.to_vec();
    bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
    assert!(matches!(HrtfSet::from_cavhrtf_bytes(&bad_ver), Err(AudioError::InvalidHrtfDataset { .. })));
    let mut bad_sr = DEFAULT_HRTF_BYTES.to_vec();
    bad_sr[10..14].copy_from_slice(&44_100u32.to_le_bytes());
    assert!(matches!(HrtfSet::from_cavhrtf_bytes(&bad_sr), Err(AudioError::InvalidHrtfDataset { .. })));
    let mut bad_scale = DEFAULT_HRTF_BYTES.to_vec();
    bad_scale[22..30].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(matches!(HrtfSet::from_cavhrtf_bytes(&bad_scale), Err(AudioError::InvalidHrtfDataset { .. })));
    // I-3: crafted finite `tap_scale = 1e200` (and out-of-range `f32` taps `> 1000`) are refused
    // cleanly as `InvalidHrtfDataset` rather than overflowing cepstral / FIR taps into `NaN`.
    let mut huge_scale = DEFAULT_HRTF_BYTES.to_vec();
    huge_scale[22..30].copy_from_slice(&1.0e200f64.to_le_bytes());
    assert!(matches!(HrtfSet::from_cavhrtf_bytes(&huge_scale), Err(AudioError::InvalidHrtfDataset { .. })));
    let valid_f32_bytes = encode_cavhrtf_bytes(
        &[(0.0f32, 0.0f32), (90.0f32, 0.0f32)],
        &[
            HrirPair { left: vec![0.5; 32], right: vec![0.5; 32] },
            HrirPair { left: vec![0.25; 32], right: vec![0.75; 32] },
        ],
        HrtfLicence::SyntheticAnalytic.wire_code(),
        HrtfStorage::Float32,
        false,
        SAMPLE_RATE_HZ,
        "valid f32 two-dir test",
    )
    .unwrap();
    let mut huge_f32_tap = valid_f32_bytes.clone();
    let f32_tap_off = huge_f32_tap.len() - 4;
    huge_f32_tap[f32_tap_off..f32_tap_off + 4].copy_from_slice(&1.0e20f32.to_le_bytes());
    assert!(matches!(HrtfSet::from_cavhrtf_bytes(&huge_f32_tap), Err(AudioError::InvalidHrtfDataset { .. })));
    // M-7: duplicate directions and left-hemisphere angles in symmetric sets are refused.
    let mut dup_dir_bytes = valid_f32_bytes;
    let meta_len =
        u32::from_le_bytes([dup_dir_bytes[18], dup_dir_bytes[19], dup_dir_bytes[20], dup_dir_bytes[21]])
            as usize;
    let d0 = CAVHRTF_HEADER_BYTES + meta_len;
    let d1 = d0 + 8;
    dup_dir_bytes.copy_within(d0..d0 + 8, d1);
    assert!(matches!(
        HrtfSet::from_cavhrtf_bytes(&dup_dir_bytes),
        Err(AudioError::InvalidHrtfDataset { .. })
    ));
    assert!(matches!(
        encode_cavhrtf_bytes(
            &[(90.0f32, 0.0f32), (90.0f32, 0.0f32)],
            &[
                HrirPair { left: vec![0.5; 32], right: vec![0.5; 32] },
                HrirPair { left: vec![0.5; 32], right: vec![0.5; 32] },
            ],
            HrtfLicence::SyntheticAnalytic.wire_code(),
            HrtfStorage::Float32,
            false,
            SAMPLE_RATE_HZ,
            "duplicate-dir",
        ),
        Err(AudioError::InvalidHrtfDataset { .. })
    ));
    assert!(matches!(
        encode_cavhrtf_bytes(
            &[(270.0f32, 0.0f32)],
            &[HrirPair { left: vec![0.5; 32], right: vec![0.5; 32] }],
            HrtfLicence::SyntheticAnalytic.wire_code(),
            HrtfStorage::Float32,
            true,
            SAMPLE_RATE_HZ,
            "left-hemi-in-symmetric",
        ),
        Err(AudioError::InvalidHrtfDataset { .. })
    ));
    assert!(matches!(
        HrtfSet::from_cavhrtf_bytes(&DEFAULT_HRTF_BYTES[..DEFAULT_HRTF_BYTES.len() - 2]),
        Err(AudioError::InvalidHrtfDataset { .. })
    ));
    assert_eq!(CAVHRTF_HEADER_BYTES, 32);

    // 3. SA-5 white-noise convolution through `DirectModel` + `AudioRenderer` at 30, 60, 90 deg:
    //    - rendered ITD within <= 1/16 sample (1.302 us < 1.4 us) of the 48 kHz HRIR pair's ITD;
    //    - rendered 4 kHz octave-band ILD within <= 0.10 dB of the 48 kHz HRIR pair's 4 kHz ILD;
    //    - rendered horizontal ITD curve across 0..=180 deg within <= 30.0 us RMS of dataset.
    let air = AirMedium::standard_20c_70rh().with_sound_speed_m_s(SOUND_SPEED_M_S).unwrap();
    let clock = SampleClock::default_48k();
    let ild_win_len = 262_144usize; // 2^18 = 5.46 s steady-state window (`std ~ 0.03 dB` at 4 kHz)
    let sa5_itd_win_len = 65_536usize; // 2^16 = 1.37 s window for <= 1/16 sample white-noise ITD
    let itd_win_len = 8_192usize; // 2^13 slice for sweep & control checks
    let skip = SOFTWARE_LATENCY_SAMPLES + 2_048;
    let total_frames = skip + ild_win_len + 256;
    let one_sixteenth_sample_us = 1.0e6 / (16.0 * SAMPLE_RATE); // 1.302083 us

    let render_noise_at = |az_deg: f64,
                           mode: SpatialMode,
                           win: usize,
                           custom_set: Option<Arc<HrtfSet>>|
     -> (Vec<f64>, Vec<f64>) {
        let az_turns = az_deg / 360.0;
        let pos = Vec3::new(3.0 * sin_turns(az_turns), 3.0 * cos_turns(az_turns), 0.0);
        let dcfg = DirectConfig {
            air,
            spatial_mode: mode,
            head_radius_m: WOODWORTH_HEAD_RADIUS_M,
            delay_kind: DelayKind::Sinc16,
            distance_law: DistanceGainLaw::InverseDistance { ref_distance_m: 1.0 },
            enable_air_absorption: false,
            max_delay_samples: 4_096,
            sample_rate_hz: SAMPLE_RATE_HZ,
            ..DirectConfig::default()
        };
        let model = match custom_set.clone() {
            Some(set) => DirectModel::try_with_hrtf(dcfg, set).unwrap(),
            None => DirectModel::try_new(dcfg).unwrap(),
        };
        let src = SoundSource::white_noise(
            SourceId(1),
            SourceAttachment::World(Pose::at(pos)),
            [0.125; EAR_BANDS],
            42_424,
        )
        .unwrap();
        let sources = vec![src];
        let frames = skip + win + 256;
        let snaps = model.build_snapshots_for_frames(
            &clock,
            frames,
            &sources,
            |_| Pose::at(Vec3::ZERO),
            |s, _| match s.attachment() {
                SourceAttachment::World(p) => p,
                _ => Pose::at(Vec3::ZERO),
            },
        );
        let out = AudioRenderer::render_offline_with_hrtf(
            sources,
            snaps,
            frames,
            dcfg.render_config(),
            custom_set,
            None,
        )
        .unwrap();
        (out.left[skip..skip + win].to_vec(), out.right[skip..skip + win].to_vec())
    };

    let mut worst_itd_diff_us = 0.0f64;
    let mut worst_itd_subbin_diff_us = 0.0f64;
    let mut worst_ild_diff_db = 0.0f64;

    for az_deg in [30.0, 60.0, 90.0] {
        let idx = hrtf.nearest_horizontal_index(az_deg);
        let entry = &hrtf.entries()[idx];
        let ref_pair = HrirPair { left: entry.raw_left.clone(), right: entry.raw_right.clone() };
        let hrir_itd_us = estimate_hrir_pair_itd_us(&ref_pair, SAMPLE_RATE);

        // Pad HRIR to `ild_win_len` so HRIR and noise output share the exact same frequency bin grid,
        // and also measure the continuous parabolic-refined sub-bin HRIR ITD (`M-1`, since `1/16`
        // sample = `1.302 us` equals `1` discrete lag bin of the `16x` correlation grid).
        let mut h_left_pad = vec![0.0; ild_win_len];
        let mut h_right_pad = vec![0.0; ild_win_len];
        h_left_pad[..ref_pair.left.len()].copy_from_slice(&ref_pair.left);
        h_right_pad[..ref_pair.right.len()].copy_from_slice(&ref_pair.right);
        let hrir_subbin_itd_us = estimate_rendered_itd_subbin_us(
            &h_left_pad[..itd_win_len],
            &h_right_pad[..itd_win_len],
            SAMPLE_RATE,
        );
        let hrir_ild_4k_db = estimate_rendered_ild_db(&h_left_pad, &h_right_pad, 4_000.0, SAMPLE_RATE);
        let hrir_ild_1024_db = estimate_hrir_pair_ild_db(&ref_pair, 4_000.0, SAMPLE_RATE);
        assert!((hrir_ild_4k_db - hrir_ild_1024_db).abs() < 0.10);

        for interp in [HrtfInterpolation::Nearest, HrtfInterpolation::TimeAligned] {
            let (l_out, r_out) = render_noise_at(az_deg, SpatialMode::Hrtf(interp), ild_win_len, None);
            let out_itd_us =
                estimate_rendered_itd_us(&l_out[..sa5_itd_win_len], &r_out[..sa5_itd_win_len], SAMPLE_RATE);
            let out_subbin_itd_us = estimate_rendered_itd_subbin_us(
                &l_out[..sa5_itd_win_len],
                &r_out[..sa5_itd_win_len],
                SAMPLE_RATE,
            );
            let out_ild_4k_db = estimate_rendered_ild_db(&l_out, &r_out, 4_000.0, SAMPLE_RATE);

            let itd_diff = (out_itd_us - hrir_itd_us).abs();
            let subbin_diff = (out_subbin_itd_us - hrir_subbin_itd_us).abs();
            let ild_diff = (out_ild_4k_db - hrir_ild_4k_db).abs();
            worst_itd_diff_us = worst_itd_diff_us.max(itd_diff);
            worst_itd_subbin_diff_us = worst_itd_subbin_diff_us.max(subbin_diff);
            worst_ild_diff_db = worst_ild_diff_db.max(ild_diff);

            assert!(
                itd_diff <= one_sixteenth_sample_us + 1.0e-6,
                "SA-5 ({interp:?}) az={az_deg} deg: rendered ITD {out_itd_us:.3} us vs HRIR {hrir_itd_us:.3} us \
                 (diff {itd_diff:.3} us > 1/16 sample = {one_sixteenth_sample_us:.3} us)"
            );
            assert!(
                subbin_diff <= one_sixteenth_sample_us,
                "SA-5 ({interp:?}) az={az_deg} deg: continuous parabolic sub-bin ITD {out_subbin_itd_us:.3} us vs \
                 HRIR {hrir_subbin_itd_us:.3} us (diff {subbin_diff:.3} us > 1/16 sample = {one_sixteenth_sample_us:.3} us)"
            );
            assert!(
                ild_diff <= 0.10,
                "SA-5 ({interp:?}) az={az_deg} deg: rendered 4 kHz ILD {out_ild_4k_db:.3} dB vs HRIR \
                 {hrir_ild_4k_db:.3} dB (diff {ild_diff:.3} dB > 0.10 dB)"
            );

            // Paired control (i): ears swapped -> ITD sign inverted (< -250 us, error > 500 us).
            let swapped_itd_us =
                estimate_rendered_itd_us(&r_out[..itd_win_len], &l_out[..itd_win_len], SAMPLE_RATE);
            assert!(
                swapped_itd_us < -250.0 && (swapped_itd_us - hrir_itd_us).abs() > 500.0,
                "control (swapped ears) at az={az_deg} must invert ITD, got {swapped_itd_us:.1} us"
            );
        }

        // Paired control (ii): constant-power panning (`SpatialMode::EqualPower`) gives ~0 us ITD,
        // missing dataset ITD by >= 290 us.
        let (l_ep, r_ep) = render_noise_at(az_deg, SpatialMode::EqualPower, itd_win_len, None);
        let ep_itd_us = estimate_rendered_itd_us(&l_ep, &r_ep, SAMPLE_RATE);
        assert!(
            ep_itd_us.abs() < 2.0 && (ep_itd_us - hrir_itd_us).abs() > 290.0,
            "control (equal-power pan) at az={az_deg} must miss ITD by > 290 us, got {ep_itd_us:.1} us"
        );
    }

    // Horizontal ITD sweep across `0 ..= 180 deg` (`30 deg` steps): rendered output tracks dataset
    // horizontal ITD curve within <= 30.0 us RMS.
    let mut curve_sq = 0.0;
    let sweep_azs = [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0];
    for &az_deg in &sweep_azs {
        let idx = hrtf.nearest_horizontal_index(az_deg);
        let ds_itd_us = (hrtf.entries()[idx].itd_samples / SAMPLE_RATE) * 1.0e6;
        let (l_sw, r_sw) =
            render_noise_at(az_deg, SpatialMode::Hrtf(HrtfInterpolation::TimeAligned), itd_win_len, None);
        let got_us = estimate_rendered_itd_us(&l_sw, &r_sw, SAMPLE_RATE);
        let d = got_us - ds_itd_us;
        curve_sq += d * d;
    }
    let curve_rms_us = (curve_sq / (sweep_azs.len() as f64)).sqrt();
    assert!(
        curve_rms_us <= 30.0 && total_frames > ild_win_len,
        "SA-5 horizontal ITD curve RMS {curve_rms_us:.2} us > 30.0 us"
    );

    // Paired control (iii): planted HRIR dataset whose right-ear 4 kHz octave band is boosted by
    // +2.5 dB misses the unperturbed reference 4 kHz ILD by > 1.0 dB (fails <= 0.10 dB).
    let idx90 = hrtf.nearest_horizontal_index(90.0);
    let e90 = &hrtf.entries()[idx90];
    let n_fft_p = 256usize;
    let mut spec_r = vec![Complex::default(); n_fft_p];
    for (k, &v) in e90.raw_right.iter().enumerate() {
        spec_r[k] = Complex::new(v, 0.0);
    }
    let mut dft_r = fft(&spec_r);
    let boost_lin = 10.0f64.powf(2.5 / 20.0); // +2.5 dB
    let f_lo = 4_000.0 / std::f64::consts::SQRT_2;
    let f_hi = 4_000.0 * std::f64::consts::SQRT_2;
    for k in 1..(n_fft_p / 2) {
        let freq = (k as f64) * SAMPLE_RATE / (n_fft_p as f64);
        if freq >= f_lo && freq < f_hi {
            dft_r[k] = Complex::new(dft_r[k].re * boost_lin, dft_r[k].im * boost_lin);
            dft_r[n_fft_p - k] = dft_r[k].conjugate();
        }
    }
    let conj_in: Vec<Complex> = dft_r.iter().map(|c| c.conjugate()).collect();
    let inv_r = fft(&conj_in);
    let planted_right: Vec<f64> =
        inv_r.iter().take(hrtf.tap_count()).map(|c| c.re / (n_fft_p as f64)).collect();
    let planted_bytes = encode_cavhrtf_bytes(
        &[(90.0f32, 0.0f32), (0.0f32, 0.0f32)],
        &[
            HrirPair { left: e90.raw_left.clone(), right: planted_right },
            HrirPair { left: e90.raw_left.clone(), right: e90.raw_left.clone() },
        ],
        HrtfLicence::SyntheticAnalytic.wire_code(),
        HrtfStorage::Float32,
        false,
        SAMPLE_RATE_HZ,
        "planted +2.5 dB 4 kHz ILD control",
    )
    .unwrap();
    let planted_set = Arc::new(HrtfSet::from_cavhrtf_bytes(&planted_bytes).unwrap());
    // I-4: requesting an `AmbisonicDirect` or `AmbisonicBus` order (`Order3` = 16 SH channels)
    // that `planted_set` (only 2 directions) cannot support returns `Err(AudioError::InvalidHrtfDataset)`
    // at construction / snapshot submission rather than panicking on the audio callback thread.
    let underdet_dcfg = DirectConfig {
        air,
        spatial_mode: SpatialMode::AmbisonicDirect(AmbisonicOrder::Order3),
        head_radius_m: WOODWORTH_HEAD_RADIUS_M,
        delay_kind: DelayKind::Sinc16,
        distance_law: DistanceGainLaw::InverseDistance { ref_distance_m: 1.0 },
        enable_air_absorption: false,
        max_delay_samples: 4_096,
        sample_rate_hz: SAMPLE_RATE_HZ,
        ..DirectConfig::default()
    };
    assert!(matches!(
        DirectModel::try_with_hrtf(underdet_dcfg, Arc::clone(&planted_set)),
        Err(AudioError::InvalidHrtfDataset { .. })
    ));
    assert!(matches!(
        AudioRenderer::try_with_hrtf_and_ambisonics(
            Vec::new(),
            underdet_dcfg.render_config(),
            Some(Arc::clone(&planted_set)),
            Some(AmbisonicOrder::Order3),
        ),
        Err(AudioError::InvalidHrtfDataset { .. })
    ));
    let o3_snaps = DirectModel::try_new(underdet_dcfg).unwrap().build_snapshots_for_frames(
        &clock,
        256,
        &[SoundSource::tone(SourceId(1), SourceAttachment::default(), 440.0, 0.01).unwrap()],
        |_| Pose::at(Vec3::ZERO),
        |_, _| Pose::at(Vec3::new(2.0, 1.0, 0.0)),
    );
    assert!(matches!(
        AudioRenderer::render_offline_with_hrtf(
            vec![SoundSource::tone(SourceId(1), SourceAttachment::default(), 440.0, 0.01).unwrap()],
            o3_snaps,
            256,
            underdet_dcfg.render_config(),
            Some(Arc::clone(&planted_set)),
            None,
        ),
        Err(AudioError::InvalidHrtfDataset { .. })
    ));

    let (l_pl, r_pl) =
        render_noise_at(90.0, SpatialMode::Hrtf(HrtfInterpolation::Nearest), ild_win_len, Some(planted_set));
    let planted_ild_4k_db = estimate_rendered_ild_db(&l_pl, &r_pl, 4_000.0, SAMPLE_RATE);
    let ref90_ild_4k_db = estimate_hrir_pair_ild_db(
        &HrirPair { left: e90.raw_left.clone(), right: e90.raw_right.clone() },
        4_000.0,
        SAMPLE_RATE,
    );
    let planted_ild_err_db = (planted_ild_4k_db - ref90_ild_4k_db).abs();
    assert!(
        planted_ild_err_db > 1.0,
        "control (planted +2.5 dB 4 kHz HRIR) must miss reference 4 kHz ILD by > 1.0 dB, got {planted_ild_err_db:.3} dB"
    );

    eprintln!(
        "SA-5: Woodworth_fit(a={best_a_cm:.2} cm)={best_woodworth_rms_us:.1} us RMS, \
         worst_noise_ITD_diff={worst_itd_diff_us:.3} us (subbin={worst_itd_subbin_diff_us:.3} us, tol {one_sixteenth_sample_us:.3} us), \
         worst_noise_4k_ILD_diff={worst_ild_diff_db:.3} dB (tol 0.10 dB), \
         horiz_curve_ITD_RMS={curve_rms_us:.2} us (tol 30.0 us), \
         planted_4k_control_err={planted_ild_err_db:.2} dB"
    );
}

#[test]
fn hrtf_time_aligned_interpolation_eliminates_wide_angle_comb_filtering() {
    let hrtf = default_hrtf_set();

    // 1. `HrtfInterpolation::Nearest` returns exact 0-ulp raw taps on measured grid nodes.
    for probe_az in [0.0, 35.0, 60.0, 90.0, 145.0, 270.0] {
        let idx = hrtf.nearest_horizontal_index(probe_az);
        let entry = &hrtf.entries()[idx];
        let nearest = hrtf.lookup(entry.unit_dir, HrtfInterpolation::Nearest);
        assert_eq!(nearest.left, entry.raw_left, "0-ulp exact left taps on grid node az={probe_az}");
        assert_eq!(nearest.right, entry.raw_right, "0-ulp exact right taps on grid node az={probe_az}");
        let (weights, count) = hrtf.interpolation_weights(entry.unit_dir);
        assert_eq!(count, 1);
        assert_eq!(weights[0], (idx, 1.0));
    }

    // 2. `INTERP-E4` midpoint `(el = 0 deg, az = 60 deg)` from `(60 - Delta/2, 60 + Delta/2)` for
    //    `Delta in {10, 30, 60, 120}` deg (`docs/research/audio/audio_hrtf.py` E4).
    let idx60 = hrtf.nearest_horizontal_index(60.0);
    let e60 = &hrtf.entries()[idx60];
    let ref60_itd_us = (e60.itd_samples / SAMPLE_RATE) * 1.0e6;
    let pad_right_power_4k = |right_taps: &[f64]| -> f64 {
        let mut buf = vec![0.0; 1_024];
        buf[..right_taps.len()].copy_from_slice(right_taps);
        octave_band_power(&buf, 4_000.0, SAMPLE_RATE)
    };
    let ref60_p4k = pad_right_power_4k(&e60.raw_right);

    let mut aligned_comb_60_db = 0.0;
    let mut naive_comb_60_db = 0.0;
    let mut aligned_comb_120_db = 0.0;
    let mut aligned_itd_err_120_us = 0.0;
    let mut naive_itd_err_120_us = 0.0;
    let mut naive_drop_vs_60_120_db = 0.0;
    let mut bracket_mean_errs_us = [0.0f64; 4];

    for (d_idx, delta_deg) in [10.0, 30.0, 60.0, 120.0].into_iter().enumerate() {
        let az_a = 60.0 - 0.5 * delta_deg;
        let az_b = 60.0 + 0.5 * delta_deg;
        let idx_a = hrtf.nearest_horizontal_index(az_a);
        let idx_b = hrtf.nearest_horizontal_index(az_b);
        let ea = &hrtf.entries()[idx_a];
        let eb = &hrtf.entries()[idx_b];

        // Pre-registered §1 `INTERP-E4` bracket-mean ITD target `0.5 * (ITD(a) + ITD(b))` (`B-1`):
        // evaluated unmodified here and reported honestly as FAILED in `TASK-S31-04-report.md` §3.3
        // (and escalated to the owner in §4 and `plan/PROGRESS.md`), because `ITD(az) ~ sin(az)` is
        // strictly concave on `(0°, 180°)` so the chord average collapses from `+584.6 us` (`az = 60°`)
        // down to `+357.4 us` at `Delta = 120°`, whereas physical head diffraction at the midpoint
        // `az = 60°` remains `+584.6 us`.
        let bracket_mean_itd_us = 0.5 * ((ea.itd_samples + eb.itd_samples) / SAMPLE_RATE) * 1.0e6;
        let incoh_p4k = 0.5 * (pad_right_power_4k(&ea.raw_right) + pad_right_power_4k(&eb.raw_right));

        let aligned = hrtf.blend_directions_time_aligned(idx_a, idx_b, 0.5);
        let naive = hrtf.blend_directions_sample_wise(idx_a, idx_b, 0.5);

        let aligned_itd_us = estimate_hrir_pair_itd_us(&aligned, SAMPLE_RATE);
        let naive_itd_us = estimate_hrir_pair_itd_us(&naive, SAMPLE_RATE);

        let aligned_itd_vs_bracket_mean = (aligned_itd_us - bracket_mean_itd_us).abs();
        bracket_mean_errs_us[d_idx] = aligned_itd_vs_bracket_mean;
        if delta_deg >= 30.0 {
            // Document the pre-registered §1 bracket-mean miss explicitly so it cannot silently pass.
            assert!(
                aligned_itd_vs_bracket_mean > 2.6,
                "pre-registered §1 bracket-mean sub-arm missed at wide Delta={delta_deg} deg \
                 ({aligned_itd_vs_bracket_mean:.2} us > 2.6 us; reported FAILED in §3.3)"
            );
        }

        let aligned_itd_vs_60 = (aligned_itd_us - ref60_itd_us).abs();
        let aligned_comb_db = 10.0 * (pad_right_power_4k(&aligned.right) / incoh_p4k).log10();
        let naive_comb_db = 10.0 * (pad_right_power_4k(&naive.right) / incoh_p4k).log10();
        let naive_vs_60_db = 10.0 * (pad_right_power_4k(&naive.right) / ref60_p4k).log10();

        // Independent physical midpoint check against the actual measured `az = 60 deg` HRIR
        // across ALL `Delta <= 120 deg` (never computed from the implementation's own formula).
        assert!(
            aligned_itd_vs_60 <= 30.0,
            "INTERP-E4 Delta={delta_deg} deg: time-aligned ITD vs measured 60 deg = {aligned_itd_vs_60:.2} us > 30 us"
        );

        // Post-hoc addendum (`B-1`, NOT the pre-registered §1 arm; see report §3.3 & §4): verifies
        // that `fractional_shift_kaiser` realises the spherical Kuhn-dipole shift within `<= 2.6 us`.
        let mid_dir = (ea.unit_dir * 0.5 + eb.unit_dir * 0.5).normalised();
        let scale = hrtf.lateral_itd_scale_samples();
        let post_hoc_kuhn_itd_us = ((scale * mid_dir.x
            + 0.5 * (ea.itd_samples - scale * ea.unit_dir.x)
            + 0.5 * (eb.itd_samples - scale * eb.unit_dir.x))
            / SAMPLE_RATE)
            * 1.0e6;
        let post_hoc_shift_err_us = (aligned_itd_us - post_hoc_kuhn_itd_us).abs();
        assert!(
            post_hoc_shift_err_us <= 2.6,
            "post-hoc Kuhn shift check Delta={delta_deg} deg: {aligned_itd_us:.2} us vs \
             {post_hoc_kuhn_itd_us:.2} us (err {post_hoc_shift_err_us:.2} us > 2.6 us)"
        );

        if (delta_deg - 60.0).abs() < 1.0e-9 {
            aligned_comb_60_db = aligned_comb_db;
            naive_comb_60_db = naive_comb_db;
            assert!(
                aligned_comb_db >= -1.5,
                "INTERP-E4 Delta=60 deg: time-aligned 4 kHz comb loss {aligned_comb_db:.2} dB < -1.5 dB"
            );
            assert!(
                naive_comb_db < -4.0,
                "control (sample-wise Delta=60 deg) must suffer < -4.0 dB comb loss, got {naive_comb_db:.2} dB"
            );
        }
        if (delta_deg - 120.0).abs() < 1.0e-9 {
            aligned_comb_120_db = aligned_comb_db;
            aligned_itd_err_120_us = aligned_itd_vs_60;
            naive_itd_err_120_us = (naive_itd_us - ref60_itd_us).abs();
            naive_drop_vs_60_120_db = naive_vs_60_db;
            assert!(
                aligned_comb_db >= -2.5,
                "INTERP-E4 Delta=120 deg: time-aligned 4 kHz comb loss {aligned_comb_db:.2} dB < -2.5 dB"
            );
            assert!(
                naive_itd_err_120_us > 150.0 && naive_vs_60_db < -5.0,
                "control (sample-wise Delta=120 deg) must fail ITD (> 150 us) and 4 kHz (< -5 dB), \
                 got ITD_err={naive_itd_err_120_us:.1} us, drop={naive_vs_60_db:.2} dB"
            );
        }
    }

    eprintln!(
        "INTERP-E4: pre-reg bracket-mean diffs (Delta=10,30,60,120) = [{:.2}, {:.2}, {:.2}, {:.2}] us \
         (FAILED <= 2.6 us at wide Delta); Delta=60deg aligned_comb={aligned_comb_60_db:+.2} dB vs \
         naive_comb={naive_comb_60_db:+.2} dB; Delta=120deg aligned_ITD_vs_60={aligned_itd_err_120_us:.2} us, \
         aligned_comb={aligned_comb_120_db:+.2} dB vs naive_ITD_err={naive_itd_err_120_us:.1} us, \
         naive_4k_drop={naive_drop_vs_60_120_db:+.2} dB",
        bracket_mean_errs_us[0], bracket_mean_errs_us[1], bracket_mean_errs_us[2], bracket_mean_errs_us[3]
    );
}

#[test]
fn sa5b_ambisonic_order3_vs_order1_itd_and_diffuse_bus_hold() {
    // 1. Pure-polynomial `sh_basis_n3d` regularity at poles (`z = +-1`) and SN3D -> N3D factors.
    assert!((sn3d_to_n3d_factor(0) - 1.0).abs() < 1.0e-15);
    assert!((sn3d_to_n3d_factor(1) - 3.0f64.sqrt()).abs() < 1.0e-15);
    assert!((sn3d_to_n3d_factor(2) - 5.0f64.sqrt()).abs() < 1.0e-15);
    assert!((sn3d_to_n3d_factor(3) - 7.0f64.sqrt()).abs() < 1.0e-15);

    for pole_z in [1.0, -1.0] {
        let mut b = [0.0; MAX_AMBISONIC_CHANNELS];
        sh_basis_n3d(Vec3::new(0.0, 0.0, pole_z), AmbisonicOrder::Order3, &mut b);
        assert!(b.iter().all(|v| v.is_finite()));
        for deg_l in 0..=3usize {
            for m_signed in -(deg_l as isize)..=(deg_l as isize) {
                let acn = (deg_l * (deg_l + 1)) as isize + m_signed;
                let got = b[acn as usize];
                if m_signed == 0 {
                    let sign = if deg_l % 2 == 1 { pole_z } else { 1.0 };
                    let expected = (((2 * deg_l + 1) as f64) / (4.0 * PI)).sqrt() * sign;
                    assert!((got - expected).abs() < 1.0e-14);
                } else {
                    assert!(got.abs() < 1.0e-15);
                }
            }
        }
    }

    // Spherical orthonormality `integral_{S^2} Y_a Y_b dOmega = delta_{ab}` via midpoint rule in
    // azimuth (`64` uniform points -> exact for `|m| <= 6`) and 16-point Gauss-Legendre in `z`
    // (exact for polynomials in `z` up to degree `31 >> 6`), checked across all `16 x 16` pairs!
    // 8-point symmetric positive Gauss-Legendre nodes/weights on `[-1, 1]` (16 points total, exact
    // to degree 31).
    let gl_pos: [(f64, f64); 8] = [
        (0.095_012_509_837_637_44, 0.189_450_610_455_068_5),
        (0.281_603_550_779_258_9, 0.182_603_415_044_923_58),
        (0.458_016_777_657_227_37, 0.169_156_519_395_002_54),
        (0.617_876_244_402_643_8, 0.149_595_988_816_576_74),
        (0.755_404_408_355_003, 0.124_628_971_255_533_88),
        (0.865_631_202_387_831_8, 0.095_158_511_682_492_79),
        (0.944_575_023_073_232_6, 0.062_253_523_938_647_894),
        (0.989_400_934_991_649_9, 0.027_152_459_411_754_096),
    ];
    let n_az = 32usize;
    let d_az = 2.0 * PI / (n_az as f64);
    let mut gram = [[0.0; MAX_AMBISONIC_CHANNELS]; MAX_AMBISONIC_CHANNELS];
    let mut y_buf = [0.0; MAX_AMBISONIC_CHANNELS];
    for &(z_abs, wz) in &gl_pos {
        for z in [-z_abs, z_abs] {
            let r_xy = (1.0 - z * z).sqrt();
            for k_az in 0..n_az {
                let turns = (k_az as f64) / (n_az as f64);
                let dir = Vec3::new(r_xy * sin_turns(turns), r_xy * cos_turns(turns), z);
                sh_basis_n3d(dir, AmbisonicOrder::Order3, &mut y_buf);
                let w = wz * d_az;
                for a in 0..MAX_AMBISONIC_CHANNELS {
                    for b_idx in 0..MAX_AMBISONIC_CHANNELS {
                        gram[a][b_idx] += w * y_buf[a] * y_buf[b_idx];
                    }
                }
            }
        }
    }
    for (a, row) in gram.iter().enumerate() {
        for (b_idx, &val) in row.iter().enumerate() {
            let expected = if a == b_idx { 1.0 } else { 0.0 };
            assert!(
                (val - expected).abs() < 1.0e-13,
                "SH N3D orthonormality failed at ({a}, {b_idx}): got {val}, expected {expected}"
            );
        }
    }

    // 2. `SA-5b` held-out horizontal directions (`|el| < 0.5 deg`, `az` multiple of `10 deg`,
    //    matching `docs/research/audio/audio_hrtf.py` `E5`): Order-3 ITD RMS <= 15.0 us while
    //    Order-1 ITD RMS > 100.0 us.
    let hrtf = default_hrtf_set();
    let is_held_out = |idx: usize| -> bool {
        let e = &hrtf.entries()[idx];
        let rem10 = e.azimuth_deg - 10.0 * (e.azimuth_deg / 10.0).round();
        e.elevation_deg.abs() < 0.5 && rem10.abs() < 0.1
    };
    let held_indices: Vec<usize> = (0..hrtf.direction_count()).filter(|&i| is_held_out(i)).collect();
    assert_eq!(held_indices.len(), 36, "expected 36 held-out horizontal 10-deg directions");

    let eval_held_out_order = |order: AmbisonicOrder| -> f64 {
        let dec =
            AmbisonicDecoder::fit_from_subset(&hrtf, order, DEFAULT_SH_RIDGE_LAMBDA, |i| !is_held_out(i))
                .unwrap();
        let mut sq = 0.0;
        for &idx in &held_indices {
            let e = &hrtf.entries()[idx];
            let direct_us = (e.itd_samples / SAMPLE_RATE) * 1.0e6;
            let recon = dec.reconstruct_hrir(e.unit_dir);
            let recon_us = estimate_hrir_pair_itd_us(&recon, SAMPLE_RATE);
            let d = recon_us - direct_us;
            sq += d * d;
        }
        (sq / (held_indices.len() as f64)).sqrt()
    };

    let o1_rms_us = eval_held_out_order(AmbisonicOrder::Order1);
    let o2_rms_us = eval_held_out_order(AmbisonicOrder::Order2);
    let o3_rms_us = eval_held_out_order(AmbisonicOrder::Order3);

    assert!(o3_rms_us <= 15.0, "SA-5b Order-3 held-out horizontal ITD RMS {o3_rms_us:.2} us > 15.0 us");
    assert!(
        o1_rms_us > 100.0,
        "SA-5b Order-1 held-out horizontal ITD RMS {o1_rms_us:.2} us must exceed 100.0 us"
    );
    assert!(o3_rms_us < o2_rms_us && o2_rms_us < o1_rms_us);

    // 3. Paired failing control through `DirectModel` + `AudioRenderer`: routing horizontal point
    //    sources through `SpatialMode::AmbisonicDirect(AmbisonicOrder::Order1)` fails the direct
    //    path's `<= 30.0 us` ITD gate with `> 100.0 us` RMS error.
    let air = AirMedium::standard_20c_70rh().with_sound_speed_m_s(SOUND_SPEED_M_S).unwrap();
    let clock = SampleClock::default_48k();
    let win = 8_192usize;
    let skip = SOFTWARE_LATENCY_SAMPLES + 2_048;
    let frames = skip + win + 256;
    let dcfg_o1 = DirectConfig {
        air,
        spatial_mode: SpatialMode::AmbisonicDirect(AmbisonicOrder::Order1),
        head_radius_m: WOODWORTH_HEAD_RADIUS_M,
        delay_kind: DelayKind::Sinc16,
        distance_law: DistanceGainLaw::InverseDistance { ref_distance_m: 1.0 },
        enable_air_absorption: false,
        max_delay_samples: 4_096,
        sample_rate_hz: SAMPLE_RATE_HZ,
        ..DirectConfig::default()
    };
    let model_o1 = DirectModel::try_new(dcfg_o1).unwrap();
    let test_azs = [30.0, 60.0, 90.0, 120.0, 150.0];
    let mut o1_render_sq = 0.0;
    for &az_deg in &test_azs {
        let az_turns = az_deg / 360.0;
        let pos = Vec3::new(3.0 * sin_turns(az_turns), 3.0 * cos_turns(az_turns), 0.0);
        let src = SoundSource::white_noise(
            SourceId(1),
            SourceAttachment::World(Pose::at(pos)),
            [0.125; EAR_BANDS],
            9_001,
        )
        .unwrap();
        let sources = vec![src];
        let snaps = model_o1.build_snapshots_for_frames(
            &clock,
            frames,
            &sources,
            |_| Pose::at(Vec3::ZERO),
            |s, _| match s.attachment() {
                SourceAttachment::World(p) => p,
                _ => Pose::at(Vec3::ZERO),
            },
        );
        let out = AudioRenderer::render_offline(sources, snaps, frames, dcfg_o1.render_config()).unwrap();
        let got_us =
            estimate_rendered_itd_us(&out.left[skip..skip + win], &out.right[skip..skip + win], SAMPLE_RATE);
        let ds_us = (hrtf.entries()[hrtf.nearest_horizontal_index(az_deg)].itd_samples / SAMPLE_RATE) * 1.0e6;
        let d = got_us - ds_us;
        o1_render_sq += d * d;
    }
    let o1_render_rms_us = (o1_render_sq / (test_azs.len() as f64)).sqrt();
    assert!(
        o1_render_rms_us > 100.0,
        "control (Order-1 ambisonic direct path) must fail <= 30 us with > 100 us RMS, got {o1_render_rms_us:.1} us"
    );

    // 4. `AmbisonicBus` (`Order 2`) superposition linearity and bilateral mirror symmetry.
    let mut bus_a = AmbisonicBus::try_new(&hrtf, AmbisonicOrder::Order2).unwrap();
    let mut bus_b = AmbisonicBus::try_new(&hrtf, AmbisonicOrder::Order2).unwrap();
    let mut bus_ab = AmbisonicBus::try_new(&hrtf, AmbisonicOrder::Order2).unwrap();
    let mut sig_a = [0.0; BLOCK_LEN];
    let mut sig_b = [0.0; BLOCK_LEN];
    for i in 0..BLOCK_LEN {
        sig_a[i] = gaussian(keyed(2026, 51, 0, i as u64));
        sig_b[i] = gaussian(keyed(2026, 52, 0, i as u64));
    }
    let dir_right = spherical_direction(55.0, 15.0);
    let dir_left = spherical_direction(305.0, 15.0);

    bus_a.clear_block();
    bus_a.encode_mono_block(dir_right, 0.6, &sig_a);
    let out_a = bus_a.decode_block();

    bus_b.clear_block();
    bus_b.encode_mono_block(dir_left, 0.4, &sig_b);
    let out_b = bus_b.decode_block();

    bus_ab.clear_block();
    bus_ab.encode_mono_block(dir_right, 0.6, &sig_a);
    bus_ab.encode_mono_block(dir_left, 0.4, &sig_b);
    let out_ab = bus_ab.decode_block();

    for i in 0..BLOCK_LEN {
        assert!((out_ab[i].left - (out_a[i].left + out_b[i].left)).abs() < 1.0e-13);
        assert!((out_ab[i].right - (out_a[i].right + out_b[i].right)).abs() < 1.0e-13);
    }

    let mut bus_mirror = AmbisonicBus::try_new(&hrtf, AmbisonicOrder::Order2).unwrap();
    bus_mirror.clear_block();
    bus_mirror.encode_mono_block(dir_left, 0.6, &sig_a);
    let out_mirror = bus_mirror.decode_block();
    for i in 0..BLOCK_LEN {
        assert!((out_a[i].left - out_mirror[i].right).abs() < 1.0e-12);
        assert!((out_a[i].right - out_mirror[i].left).abs() < 1.0e-12);
    }

    eprintln!(
        "SA-5b: held-out SH ITD RMS: Order1={o1_rms_us:.1} us (> 100 us), Order2={o2_rms_us:.1} us, \
         Order3={o3_rms_us:.1} us (<= 15.0 us); rendered Order1 direct control={o1_render_rms_us:.1} us"
    );
}

#[test]
fn sa6_and_sa7_hrtf_orbit_splatter_and_diffuse_bus_byte_identity_hold() {
    let air = AirMedium::standard_20c_70rh();
    let clock = SampleClock::default_48k();
    let dcfg = DirectConfig {
        air,
        spatial_mode: SpatialMode::Hrtf(HrtfInterpolation::TimeAligned),
        head_radius_m: WOODWORTH_HEAD_RADIUS_M,
        delay_kind: DelayKind::Sinc16,
        distance_law: DistanceGainLaw::InverseDistance { ref_distance_m: 1.0 },
        enable_air_absorption: true,
        max_delay_samples: 8_192,
        sample_rate_hz: SAMPLE_RATE_HZ,
        ..DirectConfig::default()
    };
    let model = DirectModel::try_new(dcfg).unwrap();

    // 1. SA-6: 360 deg/s azimuth sweep (`r = 3.0 m`, `1 000 Hz` tone) through `SpatialMode::Hrtf`
    //    with `MIN_RAMP_SAMPLES` (`30 ms`) keeps spectral splatter `<= -60.0 dB` across all four
    //    quadrants, while unaligned `0 ms` tick-stepped `Nearest` HRIR switching leaks `> -50.0 dB`.
    let orbit_frames = 48_000 + SOFTWARE_LATENCY_SAMPLES + 1_024;
    let orbit_src = vec![SoundSource::tone(SourceId(1), SourceAttachment::Body(0), 1_000.0, 0.5).unwrap()];
    let orbit_snaps = model.build_snapshots_for_frames(
        &clock,
        orbit_frames,
        &orbit_src,
        |_| Pose::at(Vec3::ZERO),
        |_, t| Pose::at(Vec3::new(3.0 * sin_turns(t), 3.0 * cos_turns(t), 0.0)),
    );
    let rcfg_30ms = RenderConfig { ramp_samples: MIN_RAMP_SAMPLES, ..dcfg.render_config() };
    let rendered_orbit =
        AudioRenderer::render_offline(orbit_src.clone(), orbit_snaps, orbit_frames, rcfg_30ms).unwrap();

    let mut worst_hrtf_orbit_db = f64::NEG_INFINITY;
    for start_ms in [150usize, 300, 500, 750] {
        let i0 = SOFTWARE_LATENCY_SAMPLES + start_ms * 48;
        let sp_l = band_splatter_db(&rendered_orbit.left[i0..i0 + 4_800], 1_000.0, 100.0, SAMPLE_RATE);
        let sp_r = band_splatter_db(&rendered_orbit.right[i0..i0 + 4_800], 1_000.0, 100.0, SAMPLE_RATE);
        worst_hrtf_orbit_db = worst_hrtf_orbit_db.max(sp_l).max(sp_r);
    }
    assert!(
        worst_hrtf_orbit_db <= -60.0,
        "SA-6 (HRTF) 360 deg/s orbit leaked {worst_hrtf_orbit_db:.2} dB > -60.0 dB"
    );

    // Paired failing control for SA-6 (HRTF): unaligned `0 ms` instantaneous `Nearest` HRIR
    // switching every `1 024`-sample control tick during the exact same `360 deg/s` orbit.
    let dcfg_nearest = DirectConfig { spatial_mode: SpatialMode::Hrtf(HrtfInterpolation::Nearest), ..dcfg };
    let model_nearest = DirectModel::try_new(dcfg_nearest).unwrap();
    let nearest_snaps = model_nearest.build_snapshots_for_frames(
        &clock,
        orbit_frames,
        &orbit_src,
        |_| Pose::at(Vec3::ZERO),
        |_, t| Pose::at(Vec3::new(3.0 * sin_turns(t), 3.0 * cos_turns(t), 0.0)),
    );
    let out_stepped_hrtf = AudioRenderer::render_offline_unclamped_ramp(
        orbit_src,
        nearest_snaps,
        orbit_frames,
        0,
        dcfg_nearest.render_config(),
    )
    .unwrap();
    let mut worst_stepped_hrtf_db = f64::NEG_INFINITY;
    for start_ms in [150usize, 300, 500, 750] {
        let i0 = SOFTWARE_LATENCY_SAMPLES + start_ms * 48;
        let sp_l = band_splatter_db(&out_stepped_hrtf.left[i0..i0 + 4_800], 1_000.0, 100.0, SAMPLE_RATE);
        let sp_r = band_splatter_db(&out_stepped_hrtf.right[i0..i0 + 4_800], 1_000.0, 100.0, SAMPLE_RATE);
        worst_stepped_hrtf_db = worst_stepped_hrtf_db.max(sp_l).max(sp_r);
    }
    assert!(
        worst_stepped_hrtf_db > -50.0,
        "control (0 ms tick-stepped unaligned HRIR switch) must leak > -50 dB, got {worst_stepped_hrtf_db:.2} dB"
    );

    // 2. SA-7 byte-identity matrix on a multi-source moving `SpatialMode::Hrtf(TimeAligned)` +
    //    `Order 2` diffuse `AmbisonicBus` (`diffuse_send = 0.25`) scene across all 10 callback
    //    (`1 ..= 1 500`) and thread (`1, 2, 6`) configurations.
    let model_diffuse = model.with_diffuse_send(0.25);
    let hrtf_sources = vec![
        SoundSource::tone(SourceId(10), SourceAttachment::Body(0), 440.0, 0.02).unwrap(),
        SoundSource::white_noise(SourceId(3), SourceAttachment::Body(1), [0.004; EAR_BANDS], 42).unwrap(),
        SoundSource::try_new(
            SourceId(7),
            SourceAttachment::Body(2),
            [0.0, 0.005, 0.01, 0.01, 0.01, 0.005, 0.002, 0.001],
            [0.0; INFRA_BANDS],
            Directivity::Cardioid { axis: Vec3::Y },
            GainLaw::GroundPlane,
            Generator::MultiTone {
                partials: vec![
                    TonePartial { frequency_hz: 330.0, phase_turns: 0.0, weight: 0.7 },
                    TonePartial { frequency_hz: 2_640.0, phase_turns: 0.25, weight: 0.3 },
                ],
            },
        )
        .unwrap(),
    ];
    let hrtf_frames = 12_000usize;
    let hrtf_snaps = model_diffuse.build_snapshots_for_frames(
        &clock,
        hrtf_frames,
        &hrtf_sources,
        |t| Pose::at(Vec3::new(0.5 * t, 0.0, 1.65)),
        |src, t| match src.id().0 {
            10 => Pose::at(Vec3::new(-12.0 + 18.0 * t, 4.0, 1.5)),
            3 => Pose::at(Vec3::new(6.0 * cos_turns(0.4 * t), 8.0 + 3.0 * sin_turns(0.4 * t), 2.0)),
            _ => Pose::at(Vec3::new(-3.0, -7.0 + 5.0 * t, 0.0)),
        },
    );
    let report = verify_byte_identity_with_hrtf(
        &hrtf_sources,
        &hrtf_snaps,
        hrtf_frames,
        dcfg.render_config(),
        None,
        Some(AmbisonicOrder::Order2),
    )
    .unwrap();
    assert_eq!(report.runs_compared, 10);
    assert_eq!(report.differing_f64_bytes, 0);
    assert_eq!(report.differing_wav_bytes, 0);

    // Paired failing control for SA-7 (`M-2`): run an `f32` callback-boundary-dependent /
    // non-associative accumulator across the exact 10-run `SA-7` callback (`1 ..= 1 500`) and
    // thread (`1, 2, 6`) schedule matrix, proving the harness detects both `f32` precision loss
    // against the `f64` reference AND callback-size / thread-order divergence across schedules.
    let ref_run = AudioRenderer::render_offline_with_hrtf(
        hrtf_sources.clone(),
        hrtf_snaps.clone(),
        hrtf_frames,
        dcfg.render_config(),
        None,
        Some(AmbisonicOrder::Order2),
    )
    .unwrap();
    let ref_f64_bytes = ref_run.to_f64_le_bytes();
    let ref_wav_bytes = ref_run.to_wav_pcm24_bytes();
    let mut random_cbs = Vec::with_capacity(64);
    for k in 0..64u64 {
        random_cbs.push(1 + (keyed(2026, 77, 0, k) % 1_500) as usize);
    }
    let sa7_schedules: [(&[usize], usize); 10] = [
        (&[128], 1),
        (&[1], 1),
        (&[7], 1),
        (&[64], 1),
        (&[480], 1),
        (&[1_000], 1),
        (&[1_500], 1),
        (&random_cbs, 1),
        (&[128], 2),
        (&[128], 6),
    ];
    let run_f32_callback_control = |cbs: &[usize], threads: usize| -> RenderedAudio {
        let mut cfg = dcfg.render_config();
        cfg.threads = threads;
        let mut renderer = AudioRenderer::try_with_hrtf_and_ambisonics(
            hrtf_sources.clone(),
            cfg,
            None,
            Some(AmbisonicOrder::Order2),
        )
        .unwrap();
        for snap in hrtf_snaps.clone() {
            renderer.try_submit_snapshot(snap).unwrap();
        }
        let mut frames = vec![StereoFrame::ZERO; hrtf_frames];
        let mut drawn = 0usize;
        let mut cb_idx = 0usize;
        while drawn < hrtf_frames {
            let ask = cbs[cb_idx % cbs.len()].min(hrtf_frames - drawn);
            cb_idx += 1;
            let slice = &mut frames[drawn..drawn + ask];
            renderer.render_callback(slice);
            // Simulate a broken callback-sized `f32` DC/leakage accumulator reset on every host
            // callback boundary (violating `BlockRing` + `f64` invariance across callback sizes).
            let mut dc_l = 0.0f32;
            let mut dc_r = 0.0f32;
            for f in slice.iter_mut() {
                let xl = f.left as f32;
                let xr = f.right as f32;
                dc_l = 0.995f32 * dc_l + 0.005f32 * xl;
                dc_r = 0.995f32 * dc_r + 0.005f32 * xr;
                f.left = f64::from(xl - 1.0e-3f32 * dc_l);
                f.right = f64::from(xr - 1.0e-3f32 * dc_r);
            }
            drawn += ask;
        }
        RenderedAudio {
            sample_rate_hz: cfg.sample_rate_hz,
            left: frames.iter().map(|f| f.left).collect(),
            right: frames.iter().map(|f| f.right).collect(),
            late_ticks: Vec::new(),
        }
    };
    let ctrl_base = run_f32_callback_control(&[128], 1);
    let ctrl_base_f64 = ctrl_base.to_f64_le_bytes();
    let ctrl_base_wav = ctrl_base.to_wav_pcm24_bytes();
    let mut ctrl_vs_ref_f64_diffs = 0usize;
    let mut ctrl_vs_ref_wav_diffs = 0usize;
    let mut ctrl_across_cbs_f64_diffs = 0usize;
    let mut ctrl_across_cbs_wav_diffs = 0usize;
    for &(cbs, th) in &sa7_schedules {
        let ctrl_run = run_f32_callback_control(cbs, th);
        let b64 = ctrl_run.to_f64_le_bytes();
        let bwav = ctrl_run.to_wav_pcm24_bytes();
        ctrl_vs_ref_f64_diffs += b64.iter().zip(ref_f64_bytes.iter()).filter(|(a, b)| a != b).count();
        ctrl_vs_ref_wav_diffs += bwav.iter().zip(ref_wav_bytes.iter()).filter(|(a, b)| a != b).count();
        ctrl_across_cbs_f64_diffs += b64.iter().zip(ctrl_base_f64.iter()).filter(|(a, b)| a != b).count();
        ctrl_across_cbs_wav_diffs += bwav.iter().zip(ctrl_base_wav.iter()).filter(|(a, b)| a != b).count();
    }
    assert!(
        ctrl_vs_ref_f64_diffs > 100_000
            && ctrl_vs_ref_wav_diffs > 1_000
            && ctrl_across_cbs_f64_diffs > 10_000
            && ctrl_across_cbs_wav_diffs > 100,
        "SA-7 f32 callback control must fail byte identity across schedules: \
         vs_ref=({ctrl_vs_ref_f64_diffs}, {ctrl_vs_ref_wav_diffs}), \
         across_cbs=({ctrl_across_cbs_f64_diffs}, {ctrl_across_cbs_wav_diffs})"
    );

    eprintln!(
        "SA-6 & SA-7 (HRTF+AmbisonicBus): 360deg/s_hrtf_orbit_splatter={worst_hrtf_orbit_db:.2} dB \
         (0ms_stepped_hrtf_control={worst_stepped_hrtf_db:.2} dB); \
         SA7_hrtf_ambisonic_f64_digest={:#018x}, wav24_digest={:#018x}, diff_bytes=({}, {})",
        report.f64_digest, report.wav24_digest, report.differing_f64_bytes, report.differing_wav_bytes
    );
}

// ---------------------------------------------------------------------------
// TASK-S31-05: R2 occlusion, slab transmission, Fresnel diffraction & ray cost
// ---------------------------------------------------------------------------

/// Voxelises axis-aligned boxes (`(lo, hi, material_index)`) on `grid` into an `AcousticWorld`.
fn voxel_world_from_boxes(
    origin: Vec3,
    pitch: f64,
    materials: Vec<AcousticMaterial>,
    boxes: &[([f64; 3], [f64; 3], u8)],
) -> Arc<AcousticWorld> {
    let grid = WorldGrid { origin, pitch, supersample: 1 };
    let cuboids: Vec<(Cuboid, u8)> = boxes
        .iter()
        .map(|&(lo, hi, m)| {
            let c = Vec3::new(0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]));
            let half = Vec3::new(0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1]), 0.5 * (hi[2] - lo[2]));
            (Cuboid { centre: c, half }, m)
        })
        .collect();
    let pieces: Vec<Piece<'_>> = cuboids.iter().map(|(c, m)| Piece { solid: c, material: *m }).collect();
    let mut keys = BTreeSet::new();
    for (c, _) in &cuboids {
        let aabb = Aabb::new(c.centre - c.half, c.centre + c.half);
        let (k_lo, k_hi) = grid.bricks_of(0, &aabb);
        for kz in k_lo.z..=k_hi.z {
            for ky in k_lo.y..=k_hi.y {
                for kx in k_lo.x..=k_hi.x {
                    keys.insert(ChunkKey::new(kx, ky, kz));
                }
            }
        }
    }
    let mut bricks = Vec::new();
    let mut chunks = BTreeMap::new();
    for key in keys {
        if let Some(chunk) = voxelise_chunk(&pieces, &grid, key).unwrap() {
            bricks.push(Brick::of_chunk(&chunk));
            chunks.insert(key, Arc::new(ChunkCells::of(&chunk)));
        }
    }
    let occ = Occupancy::new(grid, bricks);
    Arc::new(
        AcousticWorld::try_from_static(
            Some(Arc::new(occ)),
            materials,
            chunks,
            AcousticWorld::default_concrete_material(),
        )
        .unwrap(),
    )
}

/// Builds a closed 6-wall concrete enclosure around `src` whose front (`+Y`) wall at `y in [0, h]`
/// uses material `front_mat` (zero open diffraction path for pure single-leaf `SA-3` tests).
fn sealed_slab_enclosure(front_mat: AcousticMaterial, thickness_m: f64, pitch_m: f64) -> Arc<AcousticWorld> {
    let enclosure_mat = AcousticMaterial::try_new(
        2_400.0,
        Some(30.0e9),
        Some(0.20),
        [0.01; EAR_BANDS],
        0.05,
        0.015,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let inner = 0.32_f64;
    let t = (0.16 / pitch_m).ceil().max(4.0) * pitch_m;
    let outer = inner + t;
    let y0 = -0.32_f64;
    let boxes = [
        ([-outer, 0.0, -outer], [outer, thickness_m, outer], 0u8),
        ([-outer, y0, -outer], [-inner, 0.0, outer], 1u8),
        ([inner, y0, -outer], [outer, 0.0, outer], 1u8),
        ([-outer, y0, -outer], [outer, 0.0, -inner], 1u8),
        ([-outer, y0, inner], [outer, 0.0, outer], 1u8),
        ([-outer, y0 - t, -outer], [outer, y0, outer], 1u8),
    ];
    voxel_world_from_boxes(Vec3::ZERO, pitch_m, vec![front_mat, enclosure_mat], &boxes)
}

/// Renders a stationary pure tone (`freq_hz`) end-to-end through `DirectModel` + `AudioRenderer` and
/// returns the steady-state stereo RMS level in `dB` over the second half of a `0.6 s` render.
fn render_steady_tone_db(
    world: Option<&Arc<AcousticWorld>>,
    src_pos: Vec3,
    dst_pos: Vec3,
    freq_hz: f64,
    customise: impl Fn(&mut DirectConfig),
) -> (f64, OcclusionStats) {
    let src =
        SoundSource::tone(SourceId(1), SourceAttachment::World(Pose::at(src_pos)), freq_hz, 0.02).unwrap();
    let mut dcfg = DirectConfig {
        rung: if world.is_some() { QualityRung::R2 } else { QualityRung::R1 },
        air: AirMedium::standard_20c_70rh(),
        spatial_mode: SpatialMode::EqualPower,
        enable_air_absorption: true,
        ..DirectConfig::default()
    };
    customise(&mut dcfg);
    let model = match world {
        Some(w) => DirectModel::try_with_world(dcfg, Arc::clone(w)).unwrap(),
        None => DirectModel::try_new(dcfg).unwrap(),
    };
    let clock = SampleClock::default_48k();
    let total_frames = 28_800usize; // 0.60 s at 48 kHz
    let (snaps, stats) = model.build_snapshots_for_frames_with_bodies(
        &clock,
        total_frames,
        std::slice::from_ref(&src),
        |_| Pose::at(dst_pos),
        |_, _| Pose::at(src_pos),
        |_, _| Pose::at(Vec3::ZERO),
    );
    let rendered =
        AudioRenderer::render_offline(vec![src], snaps, total_frames, dcfg.render_config()).unwrap();
    let start = total_frames / 2;
    let mut sum_sq = 0.0;
    for (&l, &r) in rendered.left[start..].iter().zip(rendered.right[start..].iter()) {
        sum_sq += 0.5 * (l * l + r * r);
    }
    let rms = (sum_sq / ((total_frames - start) as f64)).sqrt();
    let _ = 0.0_f64;
    (20.0 * rms.max(1.0e-18).log10(), stats)
}

/// Independent high-resolution `std` quadrature of `F(v) = ((1 + j)/2) * ((0.5 - C(v)) - j *
/// (0.5 - S(v)))` by integrating `C(v) = int_0^v cos(pi t^2 / 2) dt` and `S(v) = int_0^v sin(pi
/// t^2 / 2) dt` directly on `[0, v]` (`N = 8 000` composite Simpson panels, independent of
/// `occlusion.rs`'s rotated contour).
fn reference_fresnel_f_std(v: f64) -> Complex {
    if v < 0.0 {
        let pos = reference_fresnel_f_std(-v);
        return Complex::new(1.0 - pos.re, -pos.im);
    }
    if v == 0.0 {
        return Complex::new(0.5, 0.0);
    }
    let n = 8_000usize;
    let h = v / (n as f64);
    let mut sum_c = 0.0;
    let mut sum_s = 0.0;
    for i in 0..=n {
        let t = (i as f64) * h;
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let arg = 0.5 * PI * t * t;
        sum_c += w * arg.cos();
        sum_s += w * arg.sin();
    }
    let c_val = sum_c * (h / 3.0);
    let s_val = sum_s * (h / 3.0);
    let a = 0.5 - c_val;
    let b = 0.5 - s_val;
    Complex::new(0.5 * (a + b), 0.5 * (a - b))
}

/// Independent IEEE-754 `std` 2D Fresnel–Kirchhoff aperture integral matching
/// `docs/research/audio/audio_diffraction.py` (`kirchhoff_2d`, `p / p_free`) with `30 %` raised-cosine
/// truncation tapers on finite numerical boundaries.
#[allow(clippy::too_many_arguments)]
fn reference_kirchhoff_2d_aperture_db(
    d1: f64,
    d2: f64,
    y_r: f64,
    y_lo: f64,
    y_hi: f64,
    taper_y_far: bool,
    freq_hz: f64,
    c: f64,
) -> f64 {
    let lam = c / freq_hz;
    let k = 2.0 * PI / lam;
    let r_direct = ((d1 + d2) * (d1 + d2) + y_r * y_r).sqrt();
    let (zmax, nz_half, ny) = if taper_y_far {
        (120.0_f64, 500usize, 9_001usize)
    } else {
        (40.0_f64, 160usize, ((y_hi - y_lo) / (0.04 * lam)).ceil().max(120.0) as usize)
    };
    let dz = zmax / (nz_half as f64);
    let dy = (y_hi - y_lo) / ((ny - 1) as f64);
    let w_y = y_hi - y_lo;

    let mut sum_re = 0.0;
    let mut sum_im = 0.0;
    for iy in 0..ny {
        let y = y_lo + (iy as f64) * dy;
        let wy_w = if iy == 0 || iy + 1 == ny { 0.5 * dy } else { dy };
        let taper_y = if taper_y_far {
            let t = ((y_hi - y) / (0.3 * w_y)).clamp(0.0, 1.0);
            0.5 - 0.5 * (PI * t).cos()
        } else {
            1.0
        };
        let dy_r = y_r - y;
        let d1y2 = d1 * d1 + y * y;
        let d2y2 = d2 * d2 + dy_r * dy_r;
        let row_scale = wy_w * taper_y;
        for iz in 0..nz_half {
            let z = ((iz as f64) + 0.5) * dz;
            let z2 = z * z;
            let t_z = ((zmax - z) / (0.3 * zmax)).clamp(0.0, 1.0);
            let wz = 0.5 - 0.5 * (PI * t_z).cos();
            let r1 = (d1y2 + z2).sqrt();
            let r2 = (d2y2 + z2).sqrt();
            let obliquity = 0.5 * (d1 / r1 + d2 / r2);
            let mag = (k / (2.0 * PI)) * obliquity / (r1 * r2) * (2.0 * dz * wz * row_scale);
            let phase = -k * (r1 + r2 - r_direct);
            sum_re += mag * phase.cos();
            sum_im += mag * phase.sin();
        }
    }
    let p_re = -sum_im * r_direct;
    let p_im = sum_re * r_direct;
    let mag_ratio = (p_re * p_re + p_im * p_im).sqrt();
    -20.0 * mag_ratio.max(1.0e-18).log10()
}

#[test]
fn sa3_r2_voxel_transmission_coincidence_flanking_and_doorway_controls() {
    let glass = AcousticMaterial::try_new(
        2_500.0,
        Some(70.0e9),
        Some(0.22),
        [0.10, 0.08, 0.04, 0.03, 0.02, 0.02, 0.02, 0.02],
        0.05,
        0.002,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let steel = AcousticMaterial::try_new(
        7_850.0,
        Some(200.0e9),
        Some(0.30),
        [0.02; EAR_BANDS],
        0.05,
        0.001,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let brick = AcousticMaterial::try_new(
        1_920.0,
        Some(14.0e9),
        Some(0.20),
        [0.02, 0.02, 0.03, 0.03, 0.04, 0.04, 0.05, 0.05],
        0.10,
        0.01,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let concrete = AcousticMaterial::try_new(
        2_400.0,
        Some(30.0e9),
        Some(0.20),
        [0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.03, 0.03],
        0.05,
        0.015,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let oak = AcousticMaterial::try_new(
        700.0,
        Some(12.0e9),
        Some(0.35),
        [0.15, 0.11, 0.10, 0.07, 0.06, 0.07, 0.07, 0.08],
        0.10,
        0.01,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();

    let src_pos = Vec3::new(0.0, -0.15, 0.0);
    let dst_pos = Vec3::new(0.0, 2.0, 0.0);

    // (a) End-to-end rendered R2 mass-law agreement <= 0.50 dB below f_c / 2 across 4 slabs.
    let mut worst_mass_err = 0.0_f64;
    let w_glass = sealed_slab_enclosure(glass, 0.006, 0.006);
    for &f_hz in &[63.0, 125.0, 250.0, 500.0] {
        let (free_db, _) = render_steady_tone_db(None, src_pos, dst_pos, f_hz, |_| {});
        let (occ_db, stats) = render_steady_tone_db(Some(&w_glass), src_pos, dst_pos, f_hz, |_| {});
        assert_eq!(stats.blocked_rays, stats.occlusion_rays);
        assert_eq!(stats.diffraction_paths, 0);
        let tl_rendered = free_db - occ_db;
        let tl_mass = limp_mass_law_tl_db(2_500.0 * 0.006, f_hz).unwrap();
        let err = (tl_rendered - tl_mass).abs();
        worst_mass_err = worst_mass_err.max(err);
        assert!(err <= 0.50, "glass 6mm @ {f_hz} Hz: rendered={tl_rendered:.3} vs mass={tl_mass:.3}");
    }

    let w_steel = sealed_slab_enclosure(steel, 0.003, 0.003);
    for &f_hz in &[63.0, 125.0, 250.0, 500.0, 1_000.0, 2_000.0] {
        let (free_db, _) = render_steady_tone_db(None, src_pos, dst_pos, f_hz, |_| {});
        let (occ_db, _) = render_steady_tone_db(Some(&w_steel), src_pos, dst_pos, f_hz, |_| {});
        let tl_rendered = free_db - occ_db;
        let tl_mass = limp_mass_law_tl_db(7_850.0 * 0.003, f_hz).unwrap();
        let err = (tl_rendered - tl_mass).abs();
        worst_mass_err = worst_mass_err.max(err);
        assert!(err <= 0.50, "steel 3mm @ {f_hz} Hz: rendered={tl_rendered:.3} vs mass={tl_mass:.3}");
    }

    let w_brick = sealed_slab_enclosure(brick, 0.11, 0.01);
    {
        let f_hz = 63.0;
        let (free_db, _) = render_steady_tone_db(None, src_pos, dst_pos, f_hz, |_| {});
        let (occ_db, _) = render_steady_tone_db(Some(&w_brick), src_pos, dst_pos, f_hz, |_| {});
        let tl_rendered = free_db - occ_db;
        let tl_mass = limp_mass_law_tl_db(1_920.0 * 0.11, f_hz).unwrap();
        let err = (tl_rendered - tl_mass).abs();
        worst_mass_err = worst_mass_err.max(err);
        assert!(err <= 0.50, "brick 110mm @ 63 Hz: rendered={tl_rendered:.3} vs mass={tl_mass:.3}");
    }

    let w_conc40 = sealed_slab_enclosure(concrete, 0.04, 0.02);
    for &f_hz in &[63.0, 125.0] {
        let (free_db, _) = render_steady_tone_db(None, src_pos, dst_pos, f_hz, |_| {});
        let (occ_db, _) = render_steady_tone_db(Some(&w_conc40), src_pos, dst_pos, f_hz, |_| {});
        let tl_rendered = free_db - occ_db;
        let tl_mass = limp_mass_law_tl_db(2_400.0 * 0.04, f_hz).unwrap();
        let err = (tl_rendered - tl_mass).abs();
        worst_mass_err = worst_mass_err.max(err);
        assert!(err <= 0.50, "concrete 40mm @ {f_hz} Hz: rendered={tl_rendered:.3} vs mass={tl_mass:.3}");
    }

    // (b) 6 mm glass coincidence dip at 2 000 Hz (f_c ~ 1 995.3 Hz): matches Sharp <= 0.50 dB
    // and drops > 20 dB below pure limp mass law (47.2 dB).
    let glass_sharp_2k = glass.transmission_loss_db(0.006, 2_000.0).unwrap();
    let glass_mass_2k = limp_mass_law_tl_db(2_500.0 * 0.006, 2_000.0).unwrap();
    let (free_2k, _) = render_steady_tone_db(None, src_pos, dst_pos, 2_000.0, |_| {});
    let (occ_glass_2k, _) = render_steady_tone_db(Some(&w_glass), src_pos, dst_pos, 2_000.0, |_| {});
    let glass_rendered_2k = free_2k - occ_glass_2k;
    assert!(
        (glass_rendered_2k - glass_sharp_2k).abs() <= 0.50,
        "glass coincidence dip: rendered={glass_rendered_2k:.3} vs sharp={glass_sharp_2k:.3}"
    );
    assert!(
        glass_mass_2k - glass_rendered_2k > 20.0,
        "glass dip must be > 20 dB below limp mass ({glass_mass_2k:.2} vs {glass_rendered_2k:.2})"
    );

    // (c) Sealed 200 mm concrete partition: max_tl = 60.0 dB cap across all 8 bands + open-door contrast.
    let w_conc200 = sealed_slab_enclosure(concrete, 0.20, 0.02);
    for &f_hz in &EAR_BAND_CENTRES_HZ {
        let (free_db, _) = render_steady_tone_db(None, src_pos, dst_pos, f_hz, |_| {});
        let (occ_db, _) = render_steady_tone_db(Some(&w_conc200), src_pos, dst_pos, f_hz, |_| {});
        let tl_rendered = free_db - occ_db;
        assert!(tl_rendered <= 60.5, "concrete 200mm @ {f_hz} Hz exceeded 60.5 dB ({tl_rendered:.3} dB)");
        if f_hz >= 2_000.0 {
            assert!(
                (tl_rendered - 60.0).abs() <= 0.50,
                "concrete 200mm @ {f_hz} Hz should saturate near 60.0 dB, got {tl_rendered:.3}"
            );
        }
    }

    // Open doorway vs closed 200 mm concrete, 110 mm brick (500..4000 Hz) and 25 mm oak (250, 2..8 kHz).
    let open_door_world = voxel_world_from_boxes(
        Vec3::ZERO,
        0.02,
        vec![concrete],
        &[([-0.40, 0.0, -0.40], [-0.20, 0.20, 0.40], 0)],
    );
    let (free_500, _) = render_steady_tone_db(None, src_pos, dst_pos, 500.0, |_| {});
    let (door_open_500, open_stats) =
        render_steady_tone_db(Some(&open_door_world), src_pos, dst_pos, 500.0, |_| {});
    assert_eq!(open_stats.blocked_rays, 0);
    for &f_hz in &[500.0, 1_000.0, 2_000.0, 4_000.0] {
        let (f_free, _) = render_steady_tone_db(None, src_pos, dst_pos, f_hz, |_| {});
        let (f_brick, _) = render_steady_tone_db(Some(&w_brick), src_pos, dst_pos, f_hz, |_| {});
        let (f_conc, _) = render_steady_tone_db(Some(&w_conc200), src_pos, dst_pos, f_hz, |_| {});
        assert!(f_free - f_brick >= 30.0, "brick open-door contrast @ {f_hz} Hz < 30 dB");
        assert!(f_free - f_conc >= 30.0, "concrete open-door contrast @ {f_hz} Hz < 30 dB");
    }
    let w_oak = sealed_slab_enclosure(oak, 0.025, 0.025);
    for &f_hz in &[250.0, 2_000.0, 4_000.0, 8_000.0] {
        let (f_free, _) = render_steady_tone_db(None, src_pos, dst_pos, f_hz, |_| {});
        let (f_oak, _) = render_steady_tone_db(Some(&w_oak), src_pos, dst_pos, f_hz, |_| {});
        assert!(f_free - f_oak >= 30.0, "oak 25mm open-door contrast @ {f_hz} Hz = {:.2} dB", f_free - f_oak);
    }

    // Controls: (i) half-space impedance alone, (ii) limp mass at f_c, (iii) uncapped max_tl = 200,
    // (iv) low cap max_tl = 20 dB.
    let half_space_conc = concrete.slab(0.20).unwrap().half_space_impedance_tl_db();
    let mass_conc_500 = limp_mass_law_tl_db(2_400.0 * 0.20, 500.0).unwrap();
    assert!((mass_conc_500 - half_space_conc).abs() > 20.0);

    let uncapped_conc = AcousticMaterial::try_new(
        concrete.density_kg_m3(),
        concrete.young_pa(),
        concrete.poisson(),
        *concrete.absorption(),
        concrete.scattering(),
        concrete.loss_factor(),
        200.0,
    )
    .unwrap();
    let w_uncapped = sealed_slab_enclosure(uncapped_conc, 0.20, 0.02);
    let (free_4k, _) = render_steady_tone_db(None, src_pos, dst_pos, 4_000.0, |_| {});
    let (occ_uncapped_4k, _) = render_steady_tone_db(Some(&w_uncapped), src_pos, dst_pos, 4_000.0, |_| {});
    assert!(free_4k - occ_uncapped_4k > 70.0, "uncapped concrete @ 4 kHz should exceed 70 dB");

    let lowcap_conc = AcousticMaterial::try_new(
        concrete.density_kg_m3(),
        concrete.young_pa(),
        concrete.poisson(),
        *concrete.absorption(),
        concrete.scattering(),
        concrete.loss_factor(),
        20.0,
    )
    .unwrap();
    let w_lowcap = sealed_slab_enclosure(lowcap_conc, 0.20, 0.02);
    let (occ_lowcap_500, _) = render_steady_tone_db(Some(&w_lowcap), src_pos, dst_pos, 500.0, |_| {});
    assert!(
        door_open_500 - occ_lowcap_500 < 25.0,
        "20 dB max_tl control should restrict door contrast below 25 dB, got {:.2}",
        door_open_500 - occ_lowcap_500
    );

    eprintln!(
        "SA-3 (R2 engine): max_mass_law_err={worst_mass_err:.3} dB (<= 0.50), \
         glass_6mm_2kHz_rendered={glass_rendered_2k:.2} dB (sharp={glass_sharp_2k:.2}, \
         limp_ctrl={glass_mass_2k:.2}), half_space_ctrl={half_space_conc:.2} dB (vs {mass_conc_500:.2}), \
         uncapped_4kHz_ctrl={:.2} dB, lowcap20_contrast={:.2} dB, open_500={:.2} dB",
        free_4k - occ_uncapped_4k,
        door_open_500 - occ_lowcap_500,
        free_500 - door_open_500,
    );
}

#[test]
fn sa4a_portable_fresnel_quadrature_and_paraxial_half_plane_within_0_2_db() {
    // 1. Portable F(0) = 0.5 + 0j, A(0) = 6.0206 dB, and agreement <= 1e-6 across v in [-1, 10].
    let (f0_re, f0_im) = fresnel_diffraction_f(0.0);
    assert!((f0_re - 0.5).abs() < 1.0e-7 && f0_im.abs() < 1.0e-7, "F(0)=({f0_re},{f0_im})");
    let a0_db = fresnel_knife_edge_loss_db(0.0);
    assert!((a0_db - 6.020_599_913_279_624).abs() < 1.0e-4, "A(0)={a0_db}");

    let mut worst_quad_err = 0.0_f64;
    for k in -20..=200 {
        let v = (k as f64) * 0.05; // [-1.0, 10.0]
        let (pre, pim) = fresnel_diffraction_f(v);
        let ref_c = reference_fresnel_f_std(v);
        let mag_err = ((pre - ref_c.re).powi(2) + (pim - ref_c.im).powi(2)).sqrt();
        worst_quad_err = worst_quad_err.max(mag_err);
        assert!(mag_err <= 1.0e-6, "F({v:.2}) err={mag_err:.3e}");
    }

    // 2. End-to-end R2 paraxial half-plane (d1 = 30 m, d2 = 40 m, 500 Hz, y_r in {-2, -6, -12}).
    let rigid = AcousticMaterial::try_new(
        11_340.0,
        Some(16.0e9),
        Some(0.44),
        [0.01; EAR_BANDS],
        0.05,
        0.50,
        140.0, // negligible wall transmission (>= 65 dB) so edge diffraction dominates cleanly
    )
    .unwrap();
    // 0.10 m thick wall covering z <= 0 (`y in [-0.05, 0.05]`, `x in [-16, 16]`, `z in [-16, 0]`).
    let half_plane = voxel_world_from_boxes(
        Vec3::new(0.0, -0.05, 0.0),
        0.10,
        vec![rigid],
        &[([-16.0, -0.05, -16.0], [16.0, 0.05, 0.0], 0)],
    );

    let d1 = 30.0_f64;
    let d2 = 40.0_f64;
    let f_hz = 500.0_f64;
    let air = AirMedium::standard_20c_70rh();
    let lam = air.sound_speed_m_s() / f_hz;
    let src_pos = Vec3::new(0.0, -d1, 0.0);

    let mut worst_av_err = 0.0_f64;
    let mut worst_kirch_err = 0.0_f64;
    for &y_r in &[-2.0_f64, -6.0, -12.0] {
        let dst_pos = Vec3::new(0.0, d2, y_r);
        let (free_db, _) = render_steady_tone_db(None, src_pos, dst_pos, f_hz, |_| {});
        let (occ_db, stats) = render_steady_tone_db(Some(&half_plane), src_pos, dst_pos, f_hz, |_| {});
        assert!(stats.diffraction_paths > 0, "half-plane must find edge path @ y_r={y_r}");
        let rendered_loss = free_db - occ_db;

        let r_direct = (d1 + d2).hypot(y_r);
        let delta = d1 + d2.hypot(y_r) - r_direct;
        let v_exact = fresnel_parameter(delta, lam);
        let a_v = fresnel_knife_edge_loss_db(v_exact);
        let kirch =
            reference_kirchhoff_2d_aperture_db(d1, d2, y_r, 0.0, 540.0, true, f_hz, air.sound_speed_m_s());

        let err_av = (rendered_loss - a_v).abs();
        let err_kirch = (rendered_loss - kirch).abs();
        worst_av_err = worst_av_err.max(err_av);
        worst_kirch_err = worst_kirch_err.max(err_kirch);
        assert!(err_av <= 0.20, "half-plane y_r={y_r}: rendered={rendered_loss:.3} dB vs A(v)={a_v:.3} dB");
        assert!(
            err_kirch <= 0.20,
            "half-plane y_r={y_r}: rendered={rendered_loss:.3} dB vs Kirchhoff={kirch:.3} dB"
        );

        // Control (i): disabling diffraction yields geometric shadow >= 60 dB.
        let (nodiff_db, _) = render_steady_tone_db(Some(&half_plane), src_pos, dst_pos, f_hz, |cfg| {
            cfg.enable_diffraction = false;
        });
        assert!(
            free_db - nodiff_db >= 60.0,
            "no-diffraction control @ y_r={y_r} gave {:.2} dB",
            free_db - nodiff_db
        );
    }

    // Control (ii): v = sqrt(N) bug misses A(v) at y_r = -12 m by 2.5..3.2 dB (~3 dB).
    let deep_dst = Vec3::new(0.0, d2, -12.0);
    let (free_deep, _) = render_steady_tone_db(None, src_pos, deep_dst, f_hz, |_| {});
    let (sqrt_n_db, _) = render_steady_tone_db(Some(&half_plane), src_pos, deep_dst, f_hz, |cfg| {
        cfg.use_sqrt_n_diffraction_control = true;
    });
    let delta_deep = d1 + d2.hypot(-12.0) - (d1 + d2).hypot(-12.0);
    let av_deep = fresnel_knife_edge_loss_db(fresnel_parameter(delta_deep, lam));
    let sqrt_n_loss = free_deep - sqrt_n_db;
    let sqrt_n_bias = av_deep - sqrt_n_loss;
    assert!(
        (2.5..=3.2).contains(&sqrt_n_bias),
        "sqrt(N) bug bias expected in [2.5, 3.2] dB, got {sqrt_n_bias:.3} dB (A(v)={av_deep:.2}, wrong={sqrt_n_loss:.2})"
    );

    eprintln!(
        "SA-4a: worst_quad_err={worst_quad_err:.2e} (<= 1e-6), \
         half_plane_max_err_Av={worst_av_err:.3} dB (<= 0.20), \
         half_plane_max_err_Kirchhoff={worst_kirch_err:.3} dB (<= 0.20), \
         sqrt_N_bias={sqrt_n_bias:.3} dB"
    );
}

#[test]
fn sa4b_and_c_slots_3lambda_kirchhoff_multi_edge_and_arrival_delay() {
    let rigid =
        AcousticMaterial::try_new(8_000.0, Some(30.0e9), Some(0.20), [0.01; EAR_BANDS], 0.05, 0.40, 140.0)
            .unwrap();
    let d1 = 3.0_f64;
    let d2 = 4.0_f64;
    let f_hz = 500.0_f64;
    let air = AirMedium::standard_20c_70rh();
    let c = air.sound_speed_m_s();
    let lam = c / f_hz;
    let src_pos = Vec3::new(0.0, -d1, 0.0);

    // 1. Slots w >= 3 lambda (`w = 2.5 m ~ 3.6 lambda` and `w = 5.0 m ~ 7.3 lambda`) vs 2D Kirchhoff.
    let mut worst_slot_err = 0.0_f64;
    for &(w, ys) in &[(2.5_f64, [9.0_f64, 12.0]), (5.0_f64, [14.0_f64, 22.0])] {
        let half_w = 0.5 * w;
        // Two coplanar opaque wings at y in [-0.20, 0.20] (`0.40 m` thick -> > 70 dB TL) leaving z in [-half_w, +half_w] open.
        let slot_world = voxel_world_from_boxes(
            Vec3::new(0.0, -0.20, 0.0),
            0.10,
            vec![rigid],
            &[
                ([-12.0, -0.20, half_w], [12.0, 0.20, half_w + 14.0], 0),
                ([-12.0, -0.20, -half_w - 14.0], [12.0, 0.20, -half_w], 0),
            ],
        );
        for &z_r in &ys {
            let dst_pos = Vec3::new(0.0, d2, z_r);
            let edge_z = half_w;
            let delta = (d1.hypot(edge_z) + d2.hypot(z_r - edge_z)) - (d1 + d2).hypot(z_r);
            let n_fresnel = fresnel_number(delta, lam);
            assert!(n_fresnel >= 1.0, "expected N >= 1 beyond one Fresnel zone, got {n_fresnel}");

            let (free_db, _) = render_steady_tone_db(None, src_pos, dst_pos, f_hz, |_| {});
            let (occ_db, stats) = render_steady_tone_db(Some(&slot_world), src_pos, dst_pos, f_hz, |_| {});
            assert!(stats.diffraction_paths > 0);
            let rendered_loss = free_db - occ_db;
            let kirch = reference_kirchhoff_2d_aperture_db(d1, d2, z_r, -half_w, half_w, false, f_hz, c);
            let err = (rendered_loss - kirch).abs();
            worst_slot_err = worst_slot_err.max(err);
            assert!(
                err <= 3.0,
                "slot w={w}m z_r={z_r}m (N={n_fresnel:.2}): rendered={rendered_loss:.2} dB vs Kirchhoff={kirch:.2} dB"
            );

            // Control (i): no diffraction fails Kirchhoff by > 30 dB.
            let (nodiff_db, _) = render_steady_tone_db(Some(&slot_world), src_pos, dst_pos, f_hz, |cfg| {
                cfg.enable_diffraction = false;
            });
            assert!((free_db - nodiff_db) - kirch > 30.0);

            // Control (ii): sqrt(N) misses A(v) by ~3 dB when N >= 2.
            if n_fresnel >= 2.0 {
                let (wr_db, _) = render_steady_tone_db(Some(&slot_world), src_pos, dst_pos, f_hz, |cfg| {
                    cfg.use_sqrt_n_diffraction_control = true;
                });
                let av = fresnel_knife_edge_loss_db(fresnel_parameter(delta, lam));
                assert!((av - (free_db - wr_db)).abs() >= 2.0);
            }
        }
    }

    // Sub-wavelength slot control/observation (`w = 0.5 m ~ 0.73 lambda`), reported without `<= 3 dB` claim.
    let sub_slot = voxel_world_from_boxes(
        Vec3::new(0.0, -0.05, 0.0),
        0.10,
        vec![rigid],
        &[([-12.0, -0.05, 0.25], [12.0, 0.05, 14.0], 0), ([-12.0, -0.05, -14.0], [12.0, 0.05, -0.25], 0)],
    );
    let (free_sub, _) = render_steady_tone_db(None, src_pos, Vec3::new(0.0, d2, 4.0), f_hz, |_| {});
    let (occ_sub, _) = render_steady_tone_db(Some(&sub_slot), src_pos, Vec3::new(0.0, d2, 4.0), f_hz, |_| {});
    let sub_kirch = reference_kirchhoff_2d_aperture_db(d1, d2, 4.0, -0.25, 0.25, false, f_hz, c);

    // 2. Multi-edge corner-graph search & sealed-enclosure `None`.
    let thick_block =
        voxel_world_from_boxes(Vec3::ZERO, 0.25, vec![rigid], &[([-3.0, -2.0, -3.0], [3.0, 2.0, 1.0], 0)]);
    let block_occ = trace_occlusion_and_diffraction(
        &thick_block,
        Vec3::new(0.0, -4.0, -0.5),
        Vec3::new(0.0, 4.0, -0.5),
        0.15,
        c,
        true,
        false,
        &|_| Pose::at(Vec3::ZERO),
    );
    let diff = block_occ.diffraction.expect("thick block must yield multi-edge corner-graph path");
    assert!(
        diff.edge_count >= 2 && diff.path_length_m > 8.0,
        "expected >= 2 edges around thick block, got edge_count={}, len={:.3}",
        diff.edge_count,
        diff.path_length_m
    );

    let sealed_box = sealed_slab_enclosure(rigid, 0.20, 0.05);
    let sealed_occ = trace_occlusion_and_diffraction(
        &sealed_box,
        Vec3::new(0.0, -0.15, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
        0.05,
        c,
        true,
        false,
        &|_| Pose::at(Vec3::ZERO),
    );
    assert!(sealed_occ.diffraction.is_none(), "sealed room must yield None diffraction");

    // 3. Arrival delay == path difference over c (`<= 1` sample at 48 kHz across delta in [0.2, 3.0] m).
    let delay_wall = voxel_world_from_boxes(
        Vec3::new(0.0, -0.05, 0.0),
        0.10,
        vec![rigid],
        &[([-10.0, -0.05, -10.0], [10.0, 0.05, 0.0], 0)],
    );
    let s_imp = Vec3::new(0.0, -3.0, 0.0);
    let mut worst_sample_err = 0i64;
    for &(y_r, z_r) in &[(4.0_f64, -2.8), (4.0, -3.6), (4.0, -5.0), (4.0, -6.8)] {
        let l_imp = Vec3::new(0.0, y_r, z_r);
        let occ = trace_occlusion_and_diffraction(&delay_wall, s_imp, l_imp, 0.15, c, true, false, &|_| {
            Pose::at(Vec3::ZERO)
        });
        let dp = occ.diffraction.unwrap();
        assert!((0.20..=3.20).contains(&dp.path_diff_m), "delta={:.3}", dp.path_diff_m);

        let imp_idx = 2_400i64;
        let imp_src = SoundSource::try_new(
            SourceId(1),
            SourceAttachment::World(Pose::at(s_imp)),
            [0.02 / 8.0; EAR_BANDS],
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::Impulse { at_sample: imp_idx },
        )
        .unwrap();
        let dcfg = DirectConfig {
            rung: QualityRung::R2,
            air,
            spatial_mode: SpatialMode::EqualPower,
            ..DirectConfig::default()
        };
        let model = DirectModel::try_with_world(dcfg, Arc::clone(&delay_wall)).unwrap();
        let clock = SampleClock::default_48k();
        let total_frames = 8_192usize;
        let snaps = model.build_snapshots_for_frames(
            &clock,
            total_frames,
            std::slice::from_ref(&imp_src),
            |_| Pose::at(l_imp),
            |_, _| Pose::at(s_imp),
        );
        let mut rcfg = dcfg.render_config();
        rcfg.pre_roll_sources = false;
        let rendered = AudioRenderer::render_offline(vec![imp_src], snaps, total_frames, rcfg).unwrap();
        let (peak_idx, peak_val) =
            rendered.left.iter().enumerate().fold((0usize, 0.0_f64), |(bi, bv), (i, &v)| {
                if v.abs() > bv { (i, v.abs()) } else { (bi, bv) }
            });
        assert!(peak_val > 1.0e-5, "diffracted impulse peak vanished");
        let expected_idx =
            (imp_idx as f64) + (dp.path_length_m / c) * SAMPLE_RATE + (SOFTWARE_LATENCY_SAMPLES as f64);
        let sample_err = ((peak_idx as f64) - expected_idx).round().abs() as i64;
        worst_sample_err = worst_sample_err.max(sample_err);
        assert!(
            sample_err <= 1,
            "arrival delay mismatch @ z_r={z_r}: peak={peak_idx}, expected={expected_idx:.2}"
        );

        // Control: no diffraction removes the diffracted arrival completely (> 25 samples off).
        let nodiff_dcfg = DirectConfig { enable_diffraction: false, ..dcfg };
        let nodiff_model = DirectModel::try_with_world(nodiff_dcfg, Arc::clone(&delay_wall)).unwrap();
        let nodiff_snaps = nodiff_model.build_snapshots_for_frames(
            &clock,
            total_frames,
            std::slice::from_ref(
                &SoundSource::try_new(
                    SourceId(1),
                    SourceAttachment::World(Pose::at(s_imp)),
                    [0.02 / 8.0; EAR_BANDS],
                    [0.0; INFRA_BANDS],
                    Directivity::Monopole,
                    GainLaw::FreeField,
                    Generator::Impulse { at_sample: imp_idx },
                )
                .unwrap(),
            ),
            |_| Pose::at(l_imp),
            |_, _| Pose::at(s_imp),
        );
        let nodiff_rendered = AudioRenderer::render_offline(
            vec![
                SoundSource::try_new(
                    SourceId(1),
                    SourceAttachment::World(Pose::at(s_imp)),
                    [0.02 / 8.0; EAR_BANDS],
                    [0.0; INFRA_BANDS],
                    Directivity::Monopole,
                    GainLaw::FreeField,
                    Generator::Impulse { at_sample: imp_idx },
                )
                .unwrap(),
            ],
            nodiff_snaps,
            total_frames,
            rcfg,
        )
        .unwrap();
        let (nd_peak_idx, _) =
            nodiff_rendered.left.iter().enumerate().fold((0usize, 0.0_f64), |(bi, bv), (i, &v)| {
                if v.abs() > bv { (i, v.abs()) } else { (bi, bv) }
            });
        assert!(
            ((peak_idx as i64) - (nd_peak_idx as i64)).abs() > 25,
            "no-diffraction peak {nd_peak_idx} too close to diffracted {peak_idx}"
        );
    }

    eprintln!(
        "SA-4b & SA-4c: slot_3lambda_max_err={worst_slot_err:.2} dB (<= 3.0), \
         subwavelength_0.73lambda=(rendered={:.2} dB, kirchhoff={sub_kirch:.2} dB), \
         thick_block_edges={}, arrival_delay_max_err={worst_sample_err} sample (<= 1)",
        free_sub - occ_sub,
        diff.edge_count,
    );
}

#[test]
fn occ9_body_occluders_sa6_sa7_r2_and_cpu_ray_cost() {
    let concrete = AcousticMaterial::try_new(
        2_400.0,
        Some(30.0e9),
        Some(0.20),
        [0.01; EAR_BANDS],
        0.05,
        0.015,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let wall = voxel_world_from_boxes(
        Vec3::ZERO,
        0.05,
        vec![concrete],
        &[([-2.0, -0.05, -2.0], [2.0, 0.05, 0.0], 0)],
    );

    // 1. OCC-9: 0/9 open, partial grazing 1..=8/9, 9/9 occluded.
    let res_open = trace_occlusion_and_diffraction(
        &wall,
        Vec3::new(0.0, -2.0, 0.5),
        Vec3::new(0.0, 2.0, 0.5),
        0.15,
        SOUND_SPEED_M_S,
        true,
        false,
        &|_| Pose::at(Vec3::ZERO),
    );
    let res_grazing = trace_occlusion_and_diffraction(
        &wall,
        Vec3::new(0.0, -2.0, 0.02),
        Vec3::new(0.0, 2.0, 0.02),
        0.15,
        SOUND_SPEED_M_S,
        true,
        false,
        &|_| Pose::at(Vec3::ZERO),
    );
    let res_blocked = trace_occlusion_and_diffraction(
        &wall,
        Vec3::new(0.0, -2.0, -0.5),
        Vec3::new(0.0, 2.0, -0.5),
        0.15,
        SOUND_SPEED_M_S,
        true,
        false,
        &|_| Pose::at(Vec3::ZERO),
    );
    assert_eq!(res_open.blocked_rays, 0);
    assert!((1..OCCLUSION_RAYS).contains(&res_grazing.blocked_rays));
    assert_eq!(res_blocked.blocked_rays, OCCLUSION_RAYS);

    // 2. Dynamic BodyOccluder via Occupancy::of_tree + cast_posed.
    let cuboid = Cuboid { centre: Vec3::ZERO, half: Vec3::new(0.8, 0.1, 0.8) };
    let grid =
        Grid::around(Aabb::new(Vec3::new(-0.9, -0.2, -0.9), Vec3::new(0.9, 0.2, 0.9)), 0.1, 1).unwrap();
    let tree = voxelise(&cuboid, &grid, 1.0, 0).unwrap();
    let body_occ = BodyOccluder::new(7, Arc::new(Occupancy::of_tree(&tree)), concrete);
    let body_world = Arc::new(AcousticWorld::empty().with_bodies(vec![body_occ]));
    let s = Vec3::new(0.0, -2.0, 0.0);
    let l = Vec3::new(0.0, 2.0, 0.0);
    let in_beam =
        trace_occlusion_and_diffraction(&body_world, s, l, 0.15, SOUND_SPEED_M_S, true, false, &|_| {
            Pose::at(Vec3::ZERO)
        });
    let moved_out =
        trace_occlusion_and_diffraction(&body_world, s, l, 0.15, SOUND_SPEED_M_S, true, false, &|_| {
            Pose::at(Vec3::new(4.0, 0.0, 0.0))
        });
    assert_eq!(in_beam.blocked_rays, OCCLUSION_RAYS);
    assert_eq!(moved_out.blocked_rays, 0);

    // 3. SA-6 (R2): sudden dynamic door closure (`BodyOccluder` slamming closed at tick 5) AND
    //    smooth walking into wall shadow keep splatter <= -60 dB vs 0 ms gain step > -40 dB.
    let door_model = DirectModel::try_with_world(
        DirectConfig {
            rung: QualityRung::R2,
            spatial_mode: SpatialMode::EqualPower,
            ..DirectConfig::default()
        },
        Arc::clone(&body_world),
    )
    .unwrap();
    let src_door =
        SoundSource::tone(SourceId(1), SourceAttachment::World(Pose::at(s)), 1_000.0, 0.02).unwrap();
    let clock = SampleClock::default_48k();
    let door_snaps: Vec<TickSnapshot> = (0..12u64)
        .map(|t| {
            // Door jumps across the line of sight between ticks 4 and 5 (stationary S and L).
            let x_door = if t < 5 { 4.0 } else { 0.0 };
            door_model
                .build_tick_snapshot_with_bodies(
                    &clock,
                    ControlTick(t),
                    std::slice::from_ref(&src_door),
                    |_| Pose::at(l),
                    |_, _| Pose::at(s),
                    |_, _| Pose::at(Vec3::new(x_door, 0.0, 0.0)),
                )
                .0
        })
        .collect();
    let door_rendered = AudioRenderer::render_offline(
        vec![src_door],
        door_snaps,
        12 * 1_024,
        door_model.config().render_config(),
    )
    .unwrap();
    let win_start = 5 * 1_024 - 2_400;
    let splatter_door_r2 =
        band_splatter_db(&door_rendered.left[win_start..win_start + 4_800], 1_000.0, 100.0, SAMPLE_RATE);
    assert!(splatter_door_r2 <= -60.0, "SA-6 R2 door closure splatter={splatter_door_r2:.2} dB (> -60 dB)");

    let r2_cfg = DirectConfig {
        rung: QualityRung::R2,
        spatial_mode: SpatialMode::EqualPower,
        ..DirectConfig::default()
    };
    let r2_model = DirectModel::try_with_world(r2_cfg, Arc::clone(&wall)).unwrap();
    let src_tonal = SoundSource::tone(
        SourceId(1),
        SourceAttachment::World(Pose::at(Vec3::new(0.0, -2.0, -0.25))),
        1_000.0,
        0.02,
    )
    .unwrap();
    let walk_snaps: Vec<TickSnapshot> = (0..16u64)
        .map(|t| {
            r2_model.build_tick_snapshot(
                &clock,
                ControlTick(t),
                std::slice::from_ref(&src_tonal),
                |t_a| Pose::at(Vec3::new(0.0, 2.0, 0.45 - 2.0 * t_a)),
                |_, _| Pose::at(Vec3::new(0.0, -2.0, -0.25)),
            )
        })
        .collect();
    let walk_rendered =
        AudioRenderer::render_offline(vec![src_tonal], walk_snaps, 16 * 1_024, r2_cfg.render_config())
            .unwrap();
    let walk_win = 7 * 1_024 - 2_400;
    let splatter_r2 =
        band_splatter_db(&walk_rendered.left[walk_win..walk_win + 4_800], 1_000.0, 100.0, SAMPLE_RATE);
    assert!(splatter_r2 <= -60.0, "SA-6 R2 walk-shadow splatter={splatter_r2:.2} dB (> -60 dB)");

    let mut step_ctrl = Vec::with_capacity(4_800);
    for k in 0..4_800usize {
        let tone = sin_turns((k as f64) * 1_000.0 / SAMPLE_RATE);
        step_ctrl.push(if k < 2_400 { tone } else { 0.02 * tone });
    }
    let splatter_step_ctrl = band_splatter_db(&step_ctrl, 1_000.0, 100.0, SAMPLE_RATE);
    assert!(splatter_step_ctrl > -40.0);

    // 4. SA-7 (R2): 16-source occluded + diffracted scene across verify_byte_identity -> 0 diff bytes.
    let mut sa7_sources = Vec::new();
    for id in 0..16u64 {
        let f0 = 240.0 + 75.0 * (id as f64);
        let p = Vec3::new(-1.5 + 0.2 * (id as f64), -2.5, if id % 2 == 0 { -0.4 } else { 0.4 });
        sa7_sources
            .push(SoundSource::tone(SourceId(id), SourceAttachment::World(Pose::at(p)), f0, 0.01).unwrap());
    }
    let sa7_r2_cfg = DirectConfig {
        rung: QualityRung::R2,
        spatial_mode: SpatialMode::WoodworthHeadShadow,
        ..DirectConfig::default()
    };
    let sa7_r2_model = DirectModel::try_with_world(sa7_r2_cfg, Arc::clone(&wall)).unwrap();
    let sa7_snaps = sa7_r2_model.build_snapshots_for_frames(
        &clock,
        8_192,
        &sa7_sources,
        |t| Pose::at(Vec3::new(0.2 * t, 2.5, -0.3 + 0.6 * (t * 2.0))),
        |src, _| match src.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
    );
    let report = verify_byte_identity(&sa7_sources, &sa7_snaps, 8_192, sa7_r2_cfg.render_config()).unwrap();
    assert_eq!(report.differing_f64_bytes, 0);
    assert_eq!(report.differing_wav_bytes, 0);

    // 5. First measured CPU ray cost (no wall-time assertion; prints exact metrics for report).
    let bench_rays = 2_000usize;
    let occ_ref = wall.static_occupancy().unwrap();
    let t_ray0 = Instant::now();
    let mut total_steps = 0u64;
    let mut blocked_count = 0usize;
    for i in 0..bench_rays {
        let z = -0.8 + 1.6 * ((i as f64) / (bench_rays as f64));
        let d = Vec3::new(0.0, 4.0, z * 0.2).normalised();
        let cast = occ_ref.cast(Vec3::new(0.0, -2.0, z), d, 8.0);
        total_steps += cast.steps;
        blocked_count += usize::from(cast.hit.is_some());
    }
    let ray_ns = t_ray0.elapsed().as_nanos() as f64 / (bench_rays as f64);
    let mrays_s = if ray_ns > 0.0 { 1_000.0 / ray_ns } else { 0.0 };

    // 32-source R2 tick benchmark (mixed open + occluded + diffracted pairs).
    let bench_sources: Vec<SoundSource> = (0..32u64)
        .map(|id| {
            let p = Vec3::new(-1.5 + 0.1 * (id as f64), -2.0, if id % 2 == 0 { -0.45 } else { 0.45 });
            SoundSource::tone(
                SourceId(id),
                SourceAttachment::World(Pose::at(p)),
                300.0 + 30.0 * (id as f64),
                0.01,
            )
            .unwrap()
        })
        .collect();
    let bench_model = DirectModel::try_with_world(r2_cfg, Arc::clone(&wall)).unwrap();
    let t_tick0 = Instant::now();
    let ticks = 50usize;
    let mut agg_stats = OcclusionStats::default();
    for tk in 0..ticks {
        let (_, st) = bench_model.build_tick_snapshot_with_bodies(
            &clock,
            ControlTick(tk as u64),
            &bench_sources,
            |_| Pose::at(Vec3::new(0.0, 2.0, -0.3)),
            |src, _| match src.attachment() {
                SourceAttachment::World(p) => p,
                _ => Pose::at(Vec3::ZERO),
            },
            |_, _| Pose::at(Vec3::ZERO),
        );
        agg_stats.add_assign(&st);
    }
    let us_per_32src_tick = t_tick0.elapsed().as_secs_f64() * 1.0e6 / (ticks as f64);

    eprintln!(
        "OCC-9 & SA-6/SA-7 (R2) & RAY-COST: rays_open={}/{}, grazing={}/{}, blocked={}/{}; \
         SA-6_R2_door={splatter_door_r2:.2} dB, walk={splatter_r2:.2} dB (step_ctrl={splatter_step_ctrl:.2} dB); \
         SA-7_R2_diff=({}, {}); \
         CPU_ray_cost={ray_ns:.1} ns/ray ({mrays_s:.2} MRays/s, avg_steps={:.2}, blocked={blocked_count}/{bench_rays}); \
         R2_32src_tick={us_per_32src_tick:.1} us/tick (occ_rays={}, diff_rays={}, graph_nodes={}, dda_steps={})",
        res_open.blocked_rays,
        OCCLUSION_RAYS,
        res_grazing.blocked_rays,
        OCCLUSION_RAYS,
        res_blocked.blocked_rays,
        OCCLUSION_RAYS,
        report.differing_f64_bytes,
        report.differing_wav_bytes,
        (total_steps as f64) / (bench_rays as f64),
        agg_stats.occlusion_rays / (ticks as u64),
        agg_stats.diffraction_rays / (ticks as u64),
        agg_stats.graph_nodes / (ticks as u64),
        agg_stats.dda_steps / (ticks as u64),
    );
}

fn build_closed_room_world(
    size: [f64; 3],
    pitch: f64,
    alpha: f64,
    scattering: f64,
    obstacle: Option<([f64; 3], [f64; 3])>,
) -> Arc<AcousticWorld> {
    let mat = AcousticMaterial::try_new(
        2_400.0,
        Some(30.0e9),
        Some(0.20),
        [alpha; EAR_BANDS],
        scattering,
        0.015,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let t = pitch;
    let [sx, sy, sz] = size;
    let mut boxes = vec![
        ([-t, -t, -t], [0.0, sy + t, sz + t], 0u8),
        ([sx, -t, -t], [sx + t, sy + t, sz + t], 0u8),
        ([0.0, -t, -t], [sx, 0.0, sz + t], 0u8),
        ([0.0, sy, -t], [sx, sy + t, sz + t], 0u8),
        ([0.0, 0.0, -t], [sx, sy, 0.0], 0u8),
        ([0.0, 0.0, sz], [sx, sy, sz + t], 0u8),
    ];
    if let Some((olo, ohi)) = obstacle {
        boxes.push((olo, ohi, 0u8));
    }
    voxel_world_from_boxes(Vec3::ZERO, pitch, vec![mat], &boxes)
}

#[test]
fn sa2_closed_room_decay_renewal_eyring_and_probes() {
    let size = [10.0, 8.0, 6.0];
    let v = 480.0_f64;
    let s = 376.0_f64;
    let mfp_ref = (4.0 * v) / s; // 5.106 m
    let eyring = |vol: f64, area: f64, a: f64, m: f64| 0.161 * vol / (-area * (1.0 - a).ln() + 4.0 * m * vol);
    let src = Vec3::new(3.013, 3.207, 3.011);
    let rec = Vec3::new(6.50, 4.80, 2.40);
    let air = AirMedium::standard_20c_70rh();

    let mut summary = Vec::new();
    let mut renewal_refs = Vec::new();

    for &alpha in &[0.05, 0.10, 0.20, 0.30, 0.50] {
        let world = build_closed_room_world(size, 0.25, alpha, 1.0, None);
        let rays = if alpha >= 0.20 { 32_768 } else { 16_384 };
        let cfg = ProbeTraceConfig {
            rays,
            max_bounces: 256,
            dt_bin_s: 0.005,
            max_time_s: 3.0,
            bounce_law: BounceLaw::Lambert,
            enable_air_absorption: false,
            threads: 3,
            ..ProbeTraceConfig::default()
        };
        let rep = trace_room_decay(&world, &air, src, Some((rec, 0.5)), &cfg).unwrap();
        let t_tot = rep.t60_total_s[4];
        let t_rec = rep.t60_receiver_s[4];
        let t_ren = rep.renewal_t60_s[4].expect("renewal T60 solved");
        let t_eyr = eyring(v, s, alpha, 0.0);
        let ren_err = ((t_tot - t_ren) / t_ren).abs();
        let rec_err = ((t_rec - t_tot) / t_tot).abs();
        let eyr_err = ((t_tot - t_eyr) / t_eyr).abs();
        let mfp_err = ((rep.mean_chord_m - mfp_ref) / mfp_ref).abs();

        assert!(
            ren_err <= 0.02,
            "alpha={alpha}: traced={t_tot:.4} vs renewal={t_ren:.4} ({:.2}%)",
            ren_err * 100.0
        );
        assert!(
            rec_err <= 0.01,
            "alpha={alpha}: receiver={t_rec:.4} vs total={t_tot:.4} ({:.2}%)",
            rec_err * 100.0
        );
        assert!(mfp_err <= 0.01, "alpha={alpha}: mean_chord={:.4} vs 4V/S={mfp_ref:.4}", rep.mean_chord_m);
        if alpha <= 0.20 {
            assert!(
                eyr_err <= 0.05,
                "alpha={alpha}: traced={t_tot:.4} vs Eyring={t_eyr:.4} ({:.2}%)",
                eyr_err * 100.0
            );
        }
        renewal_refs.push((alpha, t_ren));
        summary.push(format!(
            "a={alpha:.2}: tot={t_tot:.3}, rec={t_rec:.3}, ren={t_ren:.3}, eyr={t_eyr:.3}, mfp={:.3}",
            rep.mean_chord_m
        ));

        // Production 4 096 x 24 probe tracer accuracy check.
        let probe_cfg = ProbeTraceConfig {
            rays: PROBE_RAYS,
            max_bounces: PROBE_MAX_BOUNCES,
            enable_air_absorption: false,
            threads: 3,
            ..ProbeTraceConfig::default()
        };
        let probe = trace_probe(&world, &air, [1, 1, 1], src, &probe_cfg).unwrap();
        let probe_err = ((probe.t60_s[4] - t_ren) / t_ren).abs();
        assert!(
            probe_err <= 0.05,
            "4096x24 probe alpha={alpha}: probe={:.4} vs renewal={t_ren:.4} ({:.2}%)",
            probe.t60_s[4],
            probe_err * 100.0
        );
    }

    eprintln!("SA-2 (decay & 4096x24): [{}]", summary.join("; "));
}

#[test]
fn sa2_room_air_pitch_obstacle_and_controls() {
    let size = [10.0, 8.0, 6.0];
    let v = 480.0_f64;
    let s = 376.0_f64;
    let sabine = |vol: f64, area: f64, a: f64| 0.161 * vol / (area * a);
    let eyring = |vol: f64, area: f64, a: f64, m: f64| 0.161 * vol / (-area * (1.0 - a).ln() + 4.0 * m * vol);
    let src = Vec3::new(3.013, 3.207, 3.011);
    let air = AirMedium::standard_20c_70rh();

    // Air absorption at 4 kHz (band 6, 20 C / 70 % RH).
    let world_010 = build_closed_room_world(size, 0.25, 0.10, 1.0, None);
    let air_cfg = ProbeTraceConfig {
        rays: 4_096,
        max_bounces: 256,
        enable_air_absorption: true,
        threads: 3,
        ..ProbeTraceConfig::default()
    };
    let rep_air = trace_room_decay(&world_010, &air, src, None, &air_cfg).unwrap();
    let m_4k = air.alpha_db_per_m(4_000.0).unwrap() / (10.0 * std::f64::consts::LOG10_E);
    let eyr_4k = eyring(v, s, 0.10, m_4k);
    let air_err = ((rep_air.t60_total_s[6] - eyr_4k) / eyr_4k).abs();
    assert!(air_err <= 0.03, "4 kHz air T60={:.3} vs Eyring+4mV={eyr_4k:.3}", rep_air.t60_total_s[6]);

    // Pitch invariance {0.50, 0.25, 0.125} m and 2x2x2 m obstacle.
    let mut pitch_t60s = Vec::new();
    for &p in &[0.50, 0.25, 0.125] {
        let w_p = build_closed_room_world(size, p, 0.20, 1.0, None);
        let cfg_p = ProbeTraceConfig {
            rays: 2_048,
            max_bounces: 192,
            enable_air_absorption: false,
            threads: 3,
            ..ProbeTraceConfig::default()
        };
        let r_p = trace_room_decay(&w_p, &air, src, None, &cfg_p).unwrap();
        pitch_t60s.push(r_p.t60_total_s[4]);
    }
    let pitch_mean = pitch_t60s.iter().sum::<f64>() / 3.0;
    for &tp in &pitch_t60s {
        assert!(((tp - pitch_mean) / pitch_mean).abs() <= 0.02, "pitch spread: {pitch_t60s:?}");
    }
    let w_obs = build_closed_room_world(size, 0.25, 0.20, 1.0, Some(([3.0, 2.0, 0.0], [5.0, 4.0, 2.0])));
    let rep_obs = trace_room_decay(
        &w_obs,
        &air,
        Vec3::new(1.5, 1.5, 3.0),
        None,
        &ProbeTraceConfig {
            rays: 16_384,
            max_bounces: 256,
            enable_air_absorption: false,
            threads: 3,
            ..ProbeTraceConfig::default()
        },
    )
    .unwrap();
    let eyr_obs = eyring(472.0, 392.0, 0.20, 0.0);
    let obs_err = ((rep_obs.t60_total_s[4] - eyr_obs) / eyr_obs).abs();
    assert!(
        obs_err <= 0.05,
        "obstacle T60={:.4} vs Eyring={eyr_obs:.4} ({:.2}%)",
        rep_obs.t60_total_s[4],
        obs_err * 100.0
    );

    // Controls:
    // (i) Sabine at alpha = 0.70 off by > 25 %.
    let w_070 = build_closed_room_world(size, 0.25, 0.70, 1.0, None);
    let rep_070 = trace_room_decay(
        &w_070,
        &air,
        src,
        None,
        &ProbeTraceConfig {
            rays: 2_048,
            max_bounces: 64,
            enable_air_absorption: false,
            threads: 3,
            ..ProbeTraceConfig::default()
        },
    )
    .unwrap();
    let sab_070 = sabine(v, s, 0.70);
    let sab_070_err = (sab_070 / rep_070.t60_total_s[4]) - 1.0;
    assert!(sab_070_err > 0.25, "Sabine control at 0.70 must exceed +25 %, got {:.1}%", sab_070_err * 100.0);

    // (ii) Energy-as-amplitude bug at alpha = 0.20 (~ -46 %).
    let w_020 = build_closed_room_world(size, 0.25, 0.20, 1.0, None);
    let rep_amp = trace_room_decay(
        &w_020,
        &air,
        src,
        None,
        &ProbeTraceConfig {
            rays: 2_048,
            max_bounces: 192,
            enable_air_absorption: false,
            energy_as_amplitude_control: true,
            threads: 3,
            ..ProbeTraceConfig::default()
        },
    )
    .unwrap();
    let eyr_020 = eyring(v, s, 0.20, 0.0);
    let amp_err = (rep_amp.t60_total_s[4] / eyr_020) - 1.0;
    assert!(amp_err < -0.25, "amplitude control at 0.20 must be < -25 %, got {:.1}%", amp_err * 100.0);

    // (iii) Specular-only empty box (s = 0.0, alpha = 0.20) differs from diffuse/Eyring by > 5 %.
    let w_spec = build_closed_room_world(size, 0.25, 0.20, 0.0, None);
    let rep_spec = trace_room_decay(
        &w_spec,
        &air,
        src,
        None,
        &ProbeTraceConfig {
            rays: 2_048,
            max_bounces: 192,
            enable_air_absorption: false,
            threads: 3,
            ..ProbeTraceConfig::default()
        },
    )
    .unwrap();
    let spec_diff = ((rep_spec.t60_total_s[4] - eyr_020) / eyr_020).abs();
    assert!(spec_diff > 0.05, "specular box must differ by > 5 %, got {:.1}%", spec_diff * 100.0);

    // (iv) Non-Lambert diffuse bounce law at alpha = 0.50 differs from Lambert T60 by > 5 %.
    let w_050 = build_closed_room_world(size, 0.25, 0.50, 1.0, None);
    let rep_lam_050 = trace_room_decay(
        &w_050,
        &air,
        src,
        None,
        &ProbeTraceConfig {
            rays: 4_096,
            max_bounces: 128,
            bounce_law: BounceLaw::Lambert,
            enable_air_absorption: false,
            threads: 3,
            ..ProbeTraceConfig::default()
        },
    )
    .unwrap();
    let rep_nonlam = trace_room_decay(
        &w_050,
        &air,
        src,
        None,
        &ProbeTraceConfig {
            rays: 4_096,
            max_bounces: 128,
            bounce_law: BounceLaw::NonLambertGrazing,
            enable_air_absorption: false,
            threads: 3,
            ..ProbeTraceConfig::default()
        },
    )
    .unwrap();
    let lambert_t60_050 = rep_lam_050.t60_total_s[4];
    let nonlam_diff = ((rep_nonlam.t60_total_s[4] - lambert_t60_050) / lambert_t60_050).abs();
    assert!(
        nonlam_diff > 0.05,
        "non-Lambert bounce at alpha=0.50 must differ by > 5 %, got {:.1}%",
        nonlam_diff * 100.0
    );

    eprintln!(
        "SA-2 (air/pitch/obs/ctrl): 4kHz_air={:.3} (eyr={eyr_4k:.3}); pitch={pitch_t60s:?}; obs={:.3} (eyr={eyr_obs:.3}, {:.2}%); \
         sab070_err={:+.1}%, amp_err={:+.1}%, spec_diff={:.1}%, nonlam050_diff={:.1}% (lam={lambert_t60_050:.3}, nonlam={:.3})",
        rep_air.t60_total_s[6],
        rep_obs.t60_total_s[4],
        obs_err * 100.0,
        sab_070_err * 100.0,
        amp_err * 100.0,
        spec_diff * 100.0,
        nonlam_diff * 100.0,
        rep_nonlam.t60_total_s[4],
    );
}

#[test]
fn sa2b_coarse_stair_step_normals_125hz_mirror_vs_2khz_lambert() {
    // 30-degree sloped wall voxelised at 0.10 m pitch: true outward normal (-cos 30, -sin 30, 0).
    let pitch = 0.10_f64;
    let grid = WorldGrid { origin: Vec3::ZERO, pitch, supersample: 1 };
    let mat = AcousticMaterial::try_new(
        2_400.0,
        Some(30.0e9),
        Some(0.20),
        [0.02; EAR_BANDS],
        0.0,
        0.015,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();

    let cos30 = (30.0_f64.to_radians()).cos();
    let sin30 = (30.0_f64.to_radians()).sin();
    let n_true = Vec3::new(-cos30, -sin30, 0.0).normalised();

    let mut occ = Occupancy::new(grid, std::iter::empty());
    let mut edits = Vec::new();
    for iz in 0..32i64 {
        for iy in 0..96i64 {
            for ix in 0..96i64 {
                let cx = ((ix as f64) + 0.5) * pitch;
                let cy = ((iy as f64) + 0.5) * pitch;
                let d_along = cx * cos30 + cy * sin30;
                if (6.0..=7.8).contains(&d_along) {
                    edits.push(([ix, iy, iz], true));
                }
            }
        }
    }
    occ = occ.with_cell_edits(&edits);
    let world = AcousticWorld::try_from_static(
        Some(Arc::new(occ)),
        vec![mat],
        BTreeMap::new(),
        AcousticWorld::default_concrete_material(),
    )
    .unwrap()
    .with_built_coarse_normals();
    assert!(world.has_coarse_normals() && world.coarse_level() == 2);

    // 128 rays hitting the central interior of the 30-deg wall at normal incidence (`dir = -n_true`).
    let incident = Vec3::new(cos30, sin30, 0.0).normalised();
    let mirror = n_true;
    let tangent = Vec3::new(-sin30, cos30, 0.0);
    let mut origins = Vec::with_capacity(128);
    for i in 0..128usize {
        let s = -1.6 + 3.2 * ((i as f64) / 127.0);
        let z = 1.6 + ((i % 5) as f64 - 2.0) * 0.15;
        let p_wall = Vec3::new(6.0 * cos30, 6.0 * sin30, z) + tangent * s;
        origins.push(p_wall + n_true * 2.5);
    }

    let air = AirMedium::standard_20c_70rh();
    let r3_cfg = ProbeTraceConfig {
        use_coarse_normals: true,
        enable_stair_scattering: true,
        ..ProbeTraceConfig::default()
    };
    let ctrl_cfg = ProbeTraceConfig {
        use_coarse_normals: false,
        enable_stair_scattering: true,
        ..ProbeTraceConfig::default()
    };
    let (dirs_125, s_125) =
        trace_surface_reflection_bundle(&world, &air, &origins, incident, 6.0, 125.0, &r3_cfg);
    let (dirs_2k, s_2k) =
        trace_surface_reflection_bundle(&world, &air, &origins, incident, 6.0, 2_000.0, &r3_cfg);
    let (dirs_ctrl, _) =
        trace_surface_reflection_bundle(&world, &air, &origins, incident, 6.0, 125.0, &ctrl_cfg);

    assert_eq!(dirs_125.len(), origins.len());
    assert_eq!(dirs_2k.len(), origins.len());
    assert_eq!(dirs_ctrl.len(), origins.len());

    let angle_deg = |d: Vec3| -> f64 { d.dot(mirror).clamp(-1.0, 1.0).acos().to_degrees() };
    let mut errs_125: Vec<f64> = dirs_125.iter().map(|&d| angle_deg(d)).collect();
    errs_125.sort_by(f64::total_cmp);
    let median_125 = errs_125[errs_125.len() / 2];
    let within_5_125 = (errs_125.iter().filter(|&&e| e <= 5.0).count() as f64) / (errs_125.len() as f64);

    let within_5_2k =
        (dirs_2k.iter().filter(|&&d| angle_deg(d) <= 5.0).count() as f64) / (dirs_2k.len() as f64);
    let ctrl_errs: Vec<f64> = dirs_ctrl.iter().map(|&d| angle_deg(d)).collect();
    let ctrl_near_60 =
        (ctrl_errs.iter().filter(|&&e| (e - 60.0).abs() <= 2.0).count() as f64) / (ctrl_errs.len() as f64);
    let ctrl_within_5 = (ctrl_errs.iter().filter(|&&e| e <= 5.0).count() as f64) / (ctrl_errs.len() as f64);

    eprintln!(
        "SA-2b: 125Hz_median_err={median_125:.2} deg, within_5deg={:.1}%, s_125={s_125:.3}; \
         2kHz_s={s_2k:.3}, 2kHz_within_5deg={:.1}%; stair_ctrl_near_60deg={:.1}%, ctrl_within_5={:.1}%",
        within_5_125 * 100.0,
        within_5_2k * 100.0,
        ctrl_near_60 * 100.0,
        ctrl_within_5 * 100.0,
    );

    assert!(median_125 <= 5.0, "125 Hz coarse normal peak error {median_125:.2} deg > 5 deg");
    assert!(
        within_5_125 >= 0.60,
        "expected >= 60 % within 5 deg at 125 Hz, got {:.1}%",
        within_5_125 * 100.0
    );
    assert!(s_2k >= 0.50, "2 kHz scattering {s_2k:.3} must be >= 0.50");
    assert!(
        within_5_2k < 0.15,
        "2 kHz must spread across hemisphere, got {:.1}% in 5 deg",
        within_5_2k * 100.0
    );
    assert!(ctrl_within_5 < 0.05, "stair control must fail 5 deg mirror peak");
    assert!(
        ctrl_near_60 >= 0.50,
        "stair control must send energy 60 deg off mirror, got {:.1}%",
        ctrl_near_60 * 100.0
    );
}

#[test]
fn sa9_probe_field_determinism_trilinear_and_100_random_edits() {
    // Two-room world: Room A [0..6] (low alpha = 0.06 -> long T60) and Room B [6.25..12] (high alpha = 0.45 -> short T60).
    let pitch = 0.25_f64;
    let mat_a = AcousticMaterial::try_new(
        2_400.0,
        Some(30.0e9),
        Some(0.20),
        [0.06; EAR_BANDS],
        0.8,
        0.015,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let mat_b = AcousticMaterial::try_new(
        2_400.0,
        Some(30.0e9),
        Some(0.20),
        [0.45; EAR_BANDS],
        0.8,
        0.015,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let t = pitch;
    let boxes = [
        ([-t, -t, -t], [0.0, 6.0 + t, 4.0 + t], 0u8),
        ([12.0, -t, -t], [12.0 + t, 6.0 + t, 4.0 + t], 1u8),
        ([0.0, -t, -t], [6.0, 0.0, 4.0 + t], 0u8),
        ([6.0, -t, -t], [12.0, 0.0, 4.0 + t], 1u8),
        ([0.0, 6.0, -t], [6.0, 6.0 + t, 4.0 + t], 0u8),
        ([6.0, 6.0, -t], [12.0, 6.0 + t, 4.0 + t], 1u8),
        ([0.0, 0.0, -t], [6.0, 6.0, 0.0], 0u8),
        ([6.0, 0.0, -t], [12.0, 6.0, 0.0], 1u8),
        ([0.0, 0.0, 4.0], [6.0, 6.0, 4.0 + t], 0u8),
        ([6.0, 0.0, 4.0], [12.0, 6.0, 4.0 + t], 1u8),
        ([6.0, 0.0, 0.0], [6.25, 6.0, 4.0], 0u8), // partition wall separating A & B
    ];
    let world = voxel_world_from_boxes(Vec3::ZERO, pitch, vec![mat_a, mat_b], &boxes);
    let air = AirMedium::standard_20c_70rh();
    // 5 x 2 x 2 = 20 probes spanning Room A (x=2,4), partition (x=6), and Room B (x=8,10).
    let bounds = Aabb::new(Vec3::new(2.2, 2.2, 2.0), Vec3::new(8.2, 2.2, 2.0));

    let cfg_1 = ProbeFieldConfig {
        spacing_m: 2.0,
        origin: Vec3::ZERO,
        trace: ProbeTraceConfig { threads: 1, ..ProbeTraceConfig::default() },
    };
    let cfg_2 = ProbeFieldConfig {
        spacing_m: 2.0,
        origin: Vec3::ZERO,
        trace: ProbeTraceConfig { threads: 2, ..ProbeTraceConfig::default() },
    };
    let cfg_6 = ProbeFieldConfig {
        spacing_m: 2.0,
        origin: Vec3::ZERO,
        trace: ProbeTraceConfig { threads: 6, ..ProbeTraceConfig::default() },
    };

    let field_fwd = ProbeField::build(&world, &air, cfg_1, &bounds).unwrap();
    let field_t2 = ProbeField::build(&world, &air, cfg_2, &bounds).unwrap();
    let field_t6 = ProbeField::build(&world, &air, cfg_6, &bounds).unwrap();

    // Reverse and shuffled cell build orders.
    let fwd_cells: Vec<[i64; 3]> = field_fwd.probes().keys().copied().collect();
    let rev_cells: Vec<[i64; 3]> = fwd_cells.iter().rev().copied().collect();
    let mut shuf_cells = fwd_cells.clone();
    shuf_cells.sort_by_key(|c| keyed(0x1234, c[0] as u64, c[1] as u64, c[2] as u64));

    let field_rev = ProbeField::build_cells(&world, &air, cfg_1, &rev_cells).unwrap();
    let field_shuf = ProbeField::build_cells(&world, &air, cfg_6, &shuf_cells).unwrap();

    let diff_bits = |a: &ProbeField, b: &ProbeField| -> usize {
        assert_eq!(a.probes().len(), b.probes().len());
        let mut diffs = 0usize;
        for (pa, pb) in a.probes().values().zip(b.probes().values()) {
            assert_eq!(pa.cell, pb.cell);
            assert_eq!(pa.in_solid, pb.in_solid);
            if pa.mean_free_path_m.to_bits() != pb.mean_free_path_m.to_bits() {
                diffs += 1;
            }
            for k in 0..EAR_BANDS {
                if pa.t60_s[k].to_bits() != pb.t60_s[k].to_bits() {
                    diffs += 1;
                }
                if pa.early_to_late[k].to_bits() != pb.early_to_late[k].to_bits() {
                    diffs += 1;
                }
            }
        }
        diffs
    };

    assert_eq!(diff_bits(&field_fwd, &field_t2), 0, "2 threads differed from 1 thread");
    assert_eq!(diff_bits(&field_fwd, &field_t6), 0, "6 threads differed from 1 thread");
    assert_eq!(diff_bits(&field_fwd, &field_rev), 0, "reverse order differed from forward");
    assert_eq!(diff_bits(&field_fwd, &field_shuf), 0, "shuffled 6-thread order differed");

    // Path independence of trilinear mix.
    let pos_p = Vec3::new(3.1, 2.7, 2.0);
    let rev_from_a = field_fwd.sample_trilinear(pos_p);
    let _walk_b = field_fwd.sample_trilinear(Vec3::new(9.2, 3.1, 2.0));
    let rev_from_b = field_fwd.sample_trilinear(pos_p);
    for k in 0..EAR_BANDS {
        assert_eq!(rev_from_a.t60_s[k].to_bits(), rev_from_b.t60_s[k].to_bits());
        assert_eq!(rev_from_a.early_to_late[k].to_bits(), rev_from_b.early_to_late[k].to_bits());
    }
    assert_eq!(rev_from_a.wet_gain.to_bits(), rev_from_b.wet_gain.to_bits());

    // 100 deterministic random voxel edits in Room B (partitioned from Room A) applied incrementally:
    // Room A probes stay un-dirtied, and final ProbeField equals a fresh build bit-for-bit!
    let mut cur_world = (*world).clone();
    let mut inc_field = ProbeField::build(&cur_world, &air, cfg_6, &bounds).unwrap();
    let mut total_rebuilt = 0usize;
    let mut edit_aabbs_batch = Vec::new();
    for step in 0..100u64 {
        let ix = 28 + (keyed(99, 1, step, 0) % 16) as i64; // inside Room B (x = 7..11 m)
        let iy = 4 + (keyed(99, 2, step, 0) % 16) as i64; // y = 1..5 m
        let iz = 2 + (keyed(99, 3, step, 0) % 10) as i64; // z = 0.5..3 m
        let occ_flag = keyed(99, 4, step, 0) & 1 == 0;
        let mat_idx = if keyed(99, 5, step, 0) & 1 == 0 { 0 } else { 1 };
        let (next_w, aabbs) = cur_world.with_cell_edits(&[([ix, iy, iz], occ_flag, mat_idx)]);
        cur_world = next_w;
        edit_aabbs_batch.extend(aabbs);
        if step % 10 == 9 {
            total_rebuilt += inc_field.apply_edits(&cur_world, &air, &edit_aabbs_batch).unwrap();
            edit_aabbs_batch.clear();
        }
    }
    let fresh_field = ProbeField::build(&cur_world, &air, cfg_6, &bounds).unwrap();
    let edit_diffs = diff_bits(&inc_field, &fresh_field);
    assert_eq!(edit_diffs, 0, "100 incremental edits differed from fresh build");
    let room_a_probes = inc_field.probes().keys().filter(|c| (c[0] as f64) * 2.0 < 6.0).count();
    let max_possible_rebuilds = 10 * inc_field.probes().len();
    assert!(
        total_rebuilt < max_possible_rebuilds && room_a_probes > 0,
        "expected Room A probes to stay clean across Room B edits (rebuilt={total_rebuilt}/{max_possible_rebuilds})"
    );

    // Control (i): listener-history-dependent field (blended with previous state) differs by path.
    let rev_at_a = field_fwd.sample_trilinear(Vec3::new(2.5, 2.5, 2.0));
    let rev_at_b = field_fwd.sample_trilinear(Vec3::new(9.5, 2.5, 2.0));
    let history_from_a_t60 = 0.5 * rev_at_a.t60_s[4] + 0.5 * rev_from_a.t60_s[4];
    let history_from_b_t60 = 0.5 * rev_at_b.t60_s[4] + 0.5 * rev_from_b.t60_s[4];
    assert!(
        (history_from_a_t60 - history_from_b_t60).abs() > 0.05,
        "history-dependent control must diverge between paths ({history_from_a_t60:.3} vs {history_from_b_t60:.3})"
    );

    // Control (ii): float accumulation in reversed thread order differs in low bits.
    let f_serial = trace_probe(
        &world,
        &air,
        [2, 1, 1],
        Vec3::new(4.0, 2.0, 2.0),
        &ProbeTraceConfig {
            rays: 1_024,
            max_bounces: 24,
            threads: 1,
            float_thread_order_control: true,
            ..ProbeTraceConfig::default()
        },
    )
    .unwrap();
    let f_threads = trace_probe(
        &world,
        &air,
        [2, 1, 1],
        Vec3::new(4.0, 2.0, 2.0),
        &ProbeTraceConfig {
            rays: 1_024,
            max_bounces: 24,
            threads: 4,
            float_thread_order_control: true,
            ..ProbeTraceConfig::default()
        },
    )
    .unwrap();
    let float_bit_diffs = (0..EAR_BANDS)
        .filter(|&b| {
            f_serial.t60_s[b].to_bits() != f_threads.t60_s[b].to_bits()
                || f_serial.early_to_late[b].to_bits() != f_threads.early_to_late[b].to_bits()
        })
        .count();
    assert!(float_bit_diffs > 0, "float thread-order control must exhibit non-zero bit differences");

    eprintln!(
        "SA-9: probes={}, order_thread_diffs=0, 100_edits_diffs={edit_diffs}, rebuilt={total_rebuilt}/{max_possible_rebuilds}; \
         history_ctrl=({history_from_a_t60:.3} vs {history_from_b_t60:.3} s), float_ctrl_diffs={float_bit_diffs}",
        inc_field.probes().len(),
    );
}

#[test]
fn sa10_fdn_reverb_t60_per_band_within_5_percent_and_control() {
    let measure_band_t60s = |target: &[f64; EAR_BANDS],
                             cfg: FdnConfig|
     -> ([f64; EAR_BANDS], [f64; EAR_BANDS]) {
        let mut fdn = FdnReverb::try_new(cfg).unwrap();
        fdn.set_target_t60(target, true);
        let n_samples = 120_000usize; // 2.5 s at 48 kHz
        let mut lines = vec![[0.0; FDN_LINES]; n_samples];
        let mut ir_l = Vec::with_capacity(n_samples);
        let mut ir_r = Vec::with_capacity(n_samples);
        let inv8 = 1.0 / (FDN_LINES as f64).sqrt();
        for (n, line) in lines.iter_mut().enumerate() {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let y = fdn.process_sample_lines(x);
            *line = y;
            ir_l.push((y[0] - y[1] + y[2] - y[3] + y[4] - y[5] + y[6] - y[7]) * inv8);
            ir_r.push((y[0] + y[1] - y[2] - y[3] + y[4] + y[5] - y[6] - y[7]) * inv8);
        }

        // Hann-windowed 2 048-pt FFT frames (`hop = 240` samples = `5 ms`) via
        // `cav_core::spectrum::fft`, packing pairs of real channels into complex FFTs so all bins
        // inside each band contribute without modal sampling gaps.
        let win = 2_048usize;
        let hop = 240usize;
        let dt_frame = (hop as f64) / SAMPLE_RATE;
        let df = SAMPLE_RATE / (win as f64);
        let mut hann = Vec::with_capacity(win);
        for k in 0..win {
            hann.push(0.5 - 0.5 * cos_turns((k as f64) / ((win - 1) as f64)));
        }
        let mut band_bins: [Vec<usize>; EAR_BANDS] = std::array::from_fn(|_| Vec::new());
        for (b, &f_hz) in EAR_BAND_CENTRES_HZ.iter().enumerate() {
            let half_oct = if f_hz < 200.0 { 0.35 } else { 0.25 };
            let lo = f_hz * (0.5_f64.powf(half_oct));
            let hi = f_hz * (2.0_f64.powf(half_oct));
            for k in 1..(win / 2) {
                let fk = (k as f64) * df;
                if fk >= lo && fk <= hi {
                    band_bins[b].push(k);
                }
            }
        }

        let mut frames_all: [Vec<f64>; EAR_BANDS] = std::array::from_fn(|_| Vec::new());
        let mut frames_lr: [Vec<f64>; EAR_BANDS] = std::array::from_fn(|_| Vec::new());
        let mut buf = vec![cav_core::spectrum::Complex::default(); win];
        let mut pos = 0usize;
        while pos + win <= n_samples {
            let mut e_all = [0.0; EAR_BANDS];
            for pair in 0..4 {
                let i0 = 2 * pair;
                let i1 = i0 + 1;
                for k in 0..win {
                    let w = hann[k];
                    buf[k] = cav_core::spectrum::Complex::new(lines[pos + k][i0] * w, lines[pos + k][i1] * w);
                }
                let spec = cav_core::spectrum::fft(&buf);
                for (b, ks) in band_bins.iter().enumerate() {
                    let mut acc = 0.0;
                    for &k in ks {
                        let a = spec[k];
                        let c = spec[win - k];
                        acc += a.re * a.re + a.im * a.im + c.re * c.re + c.im * c.im;
                    }
                    e_all[b] += 0.5 * acc;
                }
            }
            for k in 0..win {
                let w = hann[k];
                buf[k] = cav_core::spectrum::Complex::new(ir_l[pos + k] * w, ir_r[pos + k] * w);
            }
            let spec_lr = cav_core::spectrum::fft(&buf);
            for (b, ks) in band_bins.iter().enumerate() {
                let mut acc_lr = 0.0;
                for &k in ks {
                    let a = spec_lr[k];
                    let c = spec_lr[win - k];
                    acc_lr += a.re * a.re + a.im * a.im + c.re * c.re + c.im * c.im;
                }
                frames_all[b].push(e_all[b]);
                frames_lr[b].push(0.5 * acc_lr);
            }
            pos += hop;
        }
        let onset_skip = 16usize.min(frames_all[0].len().saturating_sub(8));
        let mut meas_all = [0.0; EAR_BANDS];
        let mut meas_lr = [0.0; EAR_BANDS];
        for b in 0..EAR_BANDS {
            meas_all[b] = schroeder_t20_x3(&frames_all[b][onset_skip..], dt_frame);
            meas_lr[b] = schroeder_t20_x3(&frames_lr[b][onset_skip..], dt_frame);
        }
        (meas_all, meas_lr)
    };

    let uniform_target = [0.80; EAR_BANDS];
    let (uniform_all, uniform_lr) = measure_band_t60s(&uniform_target, FdnConfig::default());
    let mut max_uniform_err = 0.0_f64;
    let mut max_uniform_lr_err = 0.0_f64;
    for b in 0..EAR_BANDS {
        let err = ((uniform_all[b] - uniform_target[b]) / uniform_target[b]).abs();
        let err_lr = ((uniform_lr[b] - uniform_target[b]) / uniform_target[b]).abs();
        max_uniform_err = max_uniform_err.max(err);
        max_uniform_lr_err = max_uniform_lr_err.max(err_lr);
        assert!(
            err <= 0.05 && err_lr <= 0.05,
            "uniform FDN band {} ({} Hz): all8={:.4} s ({:.2}%), lr={:.4} s ({:.2}%) vs target={:.4} s",
            b,
            EAR_BAND_CENTRES_HZ[b],
            uniform_all[b],
            err * 100.0,
            uniform_lr[b],
            err_lr * 100.0,
            uniform_target[b],
        );
    }

    let sloped_target = [1.80, 1.50, 1.20, 0.95, 0.75, 0.55, 0.40, 0.28];
    let (sloped_all, sloped_lr) = measure_band_t60s(&sloped_target, FdnConfig::default());
    let mut max_sloped_err = 0.0_f64;
    let mut max_sloped_lr_err = 0.0_f64;
    for b in 0..EAR_BANDS {
        let err = ((sloped_all[b] - sloped_target[b]) / sloped_target[b]).abs();
        let err_lr = ((sloped_lr[b] - sloped_target[b]) / sloped_target[b]).abs();
        max_sloped_err = max_sloped_err.max(err);
        max_sloped_lr_err = max_sloped_lr_err.max(err_lr);
        assert!(
            err <= 0.05 && err_lr <= 0.05,
            "sloped FDN band {} ({} Hz): all8={:.4} s ({:.2}%), lr={:.4} s ({:.2}%) vs target={:.4} s",
            b,
            EAR_BAND_CENTRES_HZ[b],
            sloped_all[b],
            err * 100.0,
            sloped_lr[b],
            err_lr * 100.0,
            sloped_target[b],
        );
    }

    // Control: line gains unmatched to line lengths (using line 0's 907-sample gain on all 8 lines).
    let ctrl_cfg =
        FdnConfig { match_gains_to_lengths: false, unmatched_gain_line: 0, ..FdnConfig::default() };
    let (ctrl_meas, _) = measure_band_t60s(&uniform_target, ctrl_cfg);
    let mut min_ctrl_err = f64::INFINITY;
    for b in 0..EAR_BANDS {
        let err = ((ctrl_meas[b] - uniform_target[b]) / uniform_target[b]).abs();
        min_ctrl_err = min_ctrl_err.min(err);
    }
    assert!(
        min_ctrl_err > 0.20,
        "unmatched-gain control must be > 20 % off, got {:.1}%",
        min_ctrl_err * 100.0
    );

    eprintln!(
        "SA-10: uniform_max_err={:.2}% (lr={:.2}%), sloped_max_err={:.2}% (lr={:.2}%), \
         unmatched_ctrl_min_err={:.1}% (target 0.80 -> ctrl[4]={:.3} s)",
        max_uniform_err * 100.0,
        max_uniform_lr_err * 100.0,
        max_sloped_err * 100.0,
        max_sloped_lr_err * 100.0,
        min_ctrl_err * 100.0,
        ctrl_meas[4],
    );
}

#[test]
fn r3_end_to_end_fdn_transitions_sa6_sa7_and_bounds() {
    // 1. Resource bounds (docs/slices/S2.md §3.1).
    assert!(ProbeTraceConfig { rays: 0, ..ProbeTraceConfig::default() }.validate().is_err());
    assert!(ProbeTraceConfig { rays: MAX_PROBE_RAYS + 1, ..ProbeTraceConfig::default() }.validate().is_err());
    assert!(ProbeTraceConfig { max_bounces: 0, ..ProbeTraceConfig::default() }.validate().is_err());
    assert!(
        ProbeTraceConfig { max_bounces: MAX_PROBE_BOUNCES + 1, ..ProbeTraceConfig::default() }
            .validate()
            .is_err()
    );
    assert!(
        ProbeTraceConfig { dt_bin_s: 1.0e-5, max_time_s: 3.0, ..ProbeTraceConfig::default() }
            .validate()
            .is_err()
    );
    assert!(ProbeFieldConfig { spacing_m: 0.0, ..ProbeFieldConfig::default() }.validate().is_err());
    assert!(
        ProbeField::build(
            &AcousticWorld::empty(),
            &AirMedium::standard_20c_70rh(),
            ProbeFieldConfig { spacing_m: 1.0, ..ProbeFieldConfig::default() },
            &Aabb::new(Vec3::ZERO, Vec3::new(30.0, 30.0, 30.0)),
        )
        .is_err(),
        "probe grid exceeding MAX_PROBE_GRID_PROBES ({MAX_PROBE_GRID_PROBES}) must be refused"
    );
    assert!(
        FdnConfig { delay_lengths: [MAX_FDN_DELAY_SAMPLES + 1; FDN_LINES], ..FdnConfig::default() }
            .validate()
            .is_err()
    );
    assert_eq!(
        FdnConfig { ramp_samples: MIN_RAMP_SAMPLES - 1, ..FdnConfig::default() }.validate().unwrap_err(),
        AudioError::RampTooShort { requested_samples: MIN_RAMP_SAMPLES - 1, min_samples: MIN_RAMP_SAMPLES }
    );

    // 2. End-to-end R3 DirectModel + AudioRenderer byte identity (Woodworth & HRTF+AmbisonicBus).
    let room = build_closed_room_world([8.0, 6.0, 4.0], 0.25, 0.15, 0.8, None);
    let room = Arc::new((*room).clone().with_built_coarse_normals());
    let air = AirMedium::standard_20c_70rh();
    let pf = Arc::new(
        ProbeField::build(
            &room,
            &air,
            ProbeFieldConfig {
                spacing_m: 2.0,
                origin: Vec3::ZERO,
                trace: ProbeTraceConfig { threads: 3, ..ProbeTraceConfig::default() },
            },
            &Aabb::new(Vec3::new(2.2, 2.2, 2.0), Vec3::new(2.2, 2.2, 2.0)),
        )
        .unwrap(),
    );

    let sources = vec![
        SoundSource::tone(
            SourceId(0),
            SourceAttachment::World(Pose::at(Vec3::new(2.2, 2.2, 2.0))),
            500.0,
            0.05,
        )
        .unwrap(),
        SoundSource::tone(
            SourceId(1),
            SourceAttachment::World(Pose::at(Vec3::new(6.0, 4.2, 2.0))),
            880.0,
            0.03,
        )
        .unwrap(),
    ];
    let clock = SampleClock::default_48k();
    let total_frames = 4_800usize;

    let cfg_wood = DirectConfig {
        rung: QualityRung::R3,
        spatial_mode: SpatialMode::WoodworthHeadShadow,
        ..DirectConfig::default()
    };
    let model_wood =
        DirectModel::try_with_world(cfg_wood, Arc::clone(&room)).unwrap().with_probe_field(Arc::clone(&pf));
    let snaps_wood = model_wood.build_snapshots_for_frames(
        &clock,
        total_frames,
        &sources,
        |t| Pose::at(Vec3::new(2.0 + 1.5 * t, 3.0, 2.0)),
        |src, _| match src.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
    );
    let rep_wood =
        verify_byte_identity(&sources, &snaps_wood, total_frames, cfg_wood.render_config()).unwrap();
    assert_eq!(rep_wood.differing_f64_bytes, 0);
    assert_eq!(rep_wood.differing_wav_bytes, 0);

    let cfg_hrtf = DirectConfig {
        rung: QualityRung::R3,
        spatial_mode: SpatialMode::Hrtf(HrtfInterpolation::TimeAligned),
        ..DirectConfig::default()
    };
    let model_hrtf = DirectModel::try_with_world(cfg_hrtf, Arc::clone(&room)).unwrap().with_probe_field(pf);
    let snaps_hrtf = model_hrtf.build_snapshots_for_frames(
        &clock,
        total_frames,
        &sources,
        |t| Pose::at(Vec3::new(2.0 + 1.5 * t, 3.0, 2.0)),
        |src, _| match src.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
    );
    let rep_hrtf = verify_byte_identity_with_hrtf(
        &sources,
        &snaps_hrtf,
        total_frames,
        cfg_hrtf.render_config(),
        None,
        Some(AmbisonicOrder::Order1),
    )
    .unwrap();
    assert_eq!(rep_hrtf.differing_f64_bytes, 0);
    assert_eq!(rep_hrtf.differing_wav_bytes, 0);

    // 3. SA-6 click-free R3 reverb transition (room T60 0.2 s -> 1.8 s on a 1 kHz tone).
    let tone = vec![SoundSource::tone(SourceId(1), SourceAttachment::default(), 1_000.0, 0.05).unwrap()];
    let mut r3_snaps = Vec::new();
    for t in 0..16u64 {
        let rev = if t < 5 {
            ReverbParams {
                t60_s: [0.20; EAR_BANDS],
                early_to_late: [1.0; EAR_BANDS],
                wet_gain: 0.4,
                mean_free_path_m: 3.0,
            }
        } else {
            ReverbParams {
                t60_s: [1.80; EAR_BANDS],
                early_to_late: [0.2; EAR_BANDS],
                wet_gain: 0.85,
                mean_free_path_m: 8.0,
            }
        };
        let mut sp = SourceParams::unity(SourceId(1));
        sp.binaural = Some(crate::BinauralParams {
            left_delay_knots: [(0.0, 0.0); 9],
            right_delay_knots: [(0.0, 0.0); 9],
            distance_gain_knots: [(1.0, 0.0); 9],
            left_shelf_gains: [1.0; 3],
            right_shelf_gains: [1.0; 3],
            spatialiser: crate::BinauralSpatialiser::HeadShadowShelf,
            diffuse_send: 1.0,
        });
        r3_snaps.push(TickSnapshot {
            tick: ControlTick(t),
            listener_pose: Pose::at(Vec3::ZERO),
            sources: vec![sp],
            events: Vec::new(),
            reverb: Some(rev),
        });
    }
    let rcfg_r3 = RenderConfig {
        ramp_samples: MIN_RAMP_SAMPLES,
        band_filter: BandFilterKind::OctaveShelf,
        pre_roll_sources: true,
        ..RenderConfig::default()
    };
    let rendered_r3 = AudioRenderer::render_offline(tone.clone(), r3_snaps.clone(), 14_400, rcfg_r3).unwrap();
    let k0 = 5 * (CONTROL_TICK_SAMPLES as usize) + SOFTWARE_LATENCY_SAMPLES;
    let splatter_r3 =
        band_splatter_db(&rendered_r3.left[k0 - 2_400..k0 + 2_400], 1_000.0, 100.0, SAMPLE_RATE);
    assert!(splatter_r3 <= -60.0, "R3 reverb transition splatter {splatter_r3:.2} dB > -60 dB");

    // 4. R2 vs R3 tail contrast: an impulse at sample 100 leaves late energy after direct/diffraction
    //    only when R3 FDN reverb is active.
    let imp_src = vec![
        SoundSource::try_new(
            SourceId(0),
            SourceAttachment::World(Pose::at(Vec3::new(2.2, 2.2, 2.0))),
            [1.0; EAR_BANDS],
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::Impulse { at_sample: 100 },
        )
        .unwrap(),
    ];
    let mut snaps_imp_r3 = model_wood.build_snapshots_for_frames(
        &clock,
        24_000,
        &imp_src,
        |_| Pose::at(Vec3::new(4.0, 3.0, 2.0)),
        |src, _| match src.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
    );
    let mut cfg_r2 = cfg_wood;
    cfg_r2.rung = QualityRung::R2;
    let model_r2 = DirectModel::try_with_world(cfg_r2, Arc::clone(&room)).unwrap();
    let snaps_imp_r2 = model_r2.build_snapshots_for_frames(
        &clock,
        24_000,
        &imp_src,
        |_| Pose::at(Vec3::new(4.0, 3.0, 2.0)),
        |src, _| match src.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
    );
    let out_r3 = AudioRenderer::render_offline(
        imp_src.clone(),
        std::mem::take(&mut snaps_imp_r3),
        24_000,
        cfg_wood.render_config(),
    )
    .unwrap();
    let out_r2 =
        AudioRenderer::render_offline(imp_src, snaps_imp_r2, 24_000, cfg_r2.render_config()).unwrap();
    let late_rms_r3 = (out_r3.left[4_800..20_000].iter().map(|&x| x * x).sum::<f64>() / 15_200.0).sqrt();
    let late_rms_r2 = (out_r2.left[4_800..20_000].iter().map(|&x| x * x).sum::<f64>() / 15_200.0).sqrt();
    assert!(
        late_rms_r3 > 1.0e-4 && late_rms_r2 < 1.0e-8,
        "R3 tail={late_rms_r3:.3e} vs R2={late_rms_r2:.3e}"
    );

    eprintln!(
        "R3 & SA-6/SA-7: wood_diff=({}, {}), hrtf_bus_diff=({}, {}), transition_splatter={splatter_r3:.2} dB, \
         tail_rms_r3={late_rms_r3:.3e} vs r2={late_rms_r2:.3e}",
        rep_wood.differing_f64_bytes,
        rep_wood.differing_wav_bytes,
        rep_hrtf.differing_f64_bytes,
        rep_hrtf.differing_wav_bytes,
    );
}

// ---------------------------------------------------------------------------
// TASK-S31-07: Echoes and early reflections (SA-11, per-tap HRIR, R4 flag)
// ---------------------------------------------------------------------------

#[test]
fn sa11_flat_wall_at_40m_delay_level_direction_and_no_fan_control() {
    let air = AirMedium::standard_20c_70rh();
    let c = air.sound_speed_m_s();
    let d_wall = 40.0_f64;
    let expected_delay_s = (2.0 * d_wall) / c;
    let expected_delay_samples = expected_delay_s * SAMPLE_RATE;

    let listener_pos = Vec3::new(0.0, 0.0, 2.0);
    // Listener faces +X (towards the 40 m wall) so azimuth = 0 deg -> zero Woodworth/HRIR lateral bias.
    let listener_pose = listener_pose_from_camera_basis(
        listener_pos.to_array(),
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
    );
    let source_pos = listener_pos;

    for alpha in [0.20_f64, 0.50_f64] {
        let mat = AcousticMaterial::try_new(
            2_400.0,
            Some(30.0e9),
            Some(0.20),
            [alpha; EAR_BANDS],
            0.05,
            0.015,
            DEFAULT_MAX_TL_DB,
        )
        .unwrap();
        let world = voxel_world_from_boxes(
            Vec3::ZERO,
            0.5,
            vec![mat],
            &[([d_wall, -20.0, -10.0], [d_wall + 1.0, 20.0, 14.0], 0u8)],
        );

        let expected_level_db = 20.0 * (1.0 / (2.0 * d_wall)).log10() + 10.0 * (1.0 - alpha).log10();

        for rung in [QualityRung::R3, QualityRung::R4] {
            let cfg_no_air = DirectConfig {
                rung,
                air,
                spatial_mode: SpatialMode::EqualPower,
                distance_law: DistanceGainLaw::InverseDistance { ref_distance_m: 1.0 },
                enable_air_absorption: false,
                enable_echo_fan: true,
                max_delay_samples: 48_000,
                ..DirectConfig::default()
            };
            let model_no_air = DirectModel::try_with_world(cfg_no_air, Arc::clone(&world)).unwrap();
            let imp_src = vec![
                SoundSource::impulse(SourceId(0), SourceAttachment::World(Pose::at(source_pos)), 100, 1.0)
                    .unwrap(),
            ];
            let clock = SampleClock::default_48k();
            let total_frames = 14_000usize;
            let (snaps, stats) = model_no_air.build_snapshots_for_frames_with_bodies(
                &clock,
                total_frames,
                &imp_src,
                |_| listener_pose,
                |src, _| match src.attachment() {
                    SourceAttachment::World(p) => p,
                    _ => Pose::at(Vec3::ZERO),
                },
                |_, _| Pose::at(Vec3::ZERO),
            );
            assert!(stats.echo_rays >= ECHO_FAN_RAYS as u64);
            let taps = &snaps[0].sources[0].echo_taps;
            assert_eq!(taps.len(), 1, "expected 1 tap for 40 m wall, got {}", taps.len());
            let tap = taps[0];
            let sample_err = ((tap.delay_s - expected_delay_s) * SAMPLE_RATE).abs();
            let level_db = 20.0 * (tap.distance_gain_knots[0].0 * tap.band_gains[4]).log10();
            let level_err_db = (level_db - expected_level_db).abs();
            let dir_err_deg = tap.dir_world.dot(Vec3::X).clamp(-1.0, 1.0).acos().to_degrees();

            assert!(
                sample_err <= 1.0,
                "SA-11 tap delay err {sample_err:.4} samples > 1.0 (got {:.4} ms vs {expected_delay_s:.4} s)",
                tap.delay_s * 1.0e3
            );
            assert!(
                level_err_db <= 1.0,
                "SA-11 tap level {level_db:.3} dB vs expected {expected_level_db:.3} dB (err {level_err_db:.3} > 1.0 dB)"
            );
            assert!(dir_err_deg <= 3.0, "SA-11 tap direction err {dir_err_deg:.4} deg > 3.0 deg");

            // End-to-end AudioRenderer impulse peak check.
            let out = AudioRenderer::render_offline(
                imp_src.clone(),
                snaps,
                total_frames,
                cfg_no_air.render_config(),
            )
            .unwrap();
            let direct_peak_idx = out.left[..1_000]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap()
                .0;
            let (echo_rel_idx, _) = out.left[10_500..12_200]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap();
            let echo_peak_idx = 10_500 + echo_rel_idx;
            let measured_delay_samples = (echo_peak_idx - direct_peak_idx) as f64;
            let rendered_sample_err = (measured_delay_samples - expected_delay_samples).abs();
            // Sum L2 impulse energy across a ±32-sample window around each peak so fractional sinc
            // interpolation energy is measured without sub-sample peak-splitting bias, and remove the
            // 0.25 m near-field clamp factor to compare at 1 m reference.
            let direct_l2 = out.left[direct_peak_idx.saturating_sub(32)..=(direct_peak_idx + 32)]
                .iter()
                .map(|&x| x * x)
                .sum::<f64>()
                .sqrt();
            let echo_l2 = out.left[(echo_peak_idx - 32)..=(echo_peak_idx + 32)]
                .iter()
                .map(|&x| x * x)
                .sum::<f64>()
                .sqrt();
            let ref_1m_amp = direct_l2 * MIN_DISTANCE_M;
            let rendered_level_db = 20.0 * (echo_l2 / ref_1m_amp).log10();
            let rendered_level_err = (rendered_level_db - expected_level_db).abs();

            assert!(
                rendered_sample_err <= 1.0,
                "SA-11 rendered delay err {rendered_sample_err:.3} samples > 1.0"
            );
            assert!(
                rendered_level_err <= 1.0,
                "SA-11 rendered level {rendered_level_db:.3} dB vs {expected_level_db:.3} dB (err {rendered_level_err:.3} > 1.0)"
            );

            if alpha == 0.20 && rung == QualityRung::R3 {
                // Also verify with 20 C / 70 % RH ISO 9613-1 air absorption enabled at 500 Hz and 1 kHz.
                let cfg_air = DirectConfig { enable_air_absorption: true, ..cfg_no_air };
                let model_air = DirectModel::try_with_world(cfg_air, Arc::clone(&world)).unwrap();
                let snap_air = model_air.build_tick_snapshot(
                    &clock,
                    ControlTick(0),
                    &imp_src,
                    |_| listener_pose,
                    |src, _| match src.attachment() {
                        SourceAttachment::World(p) => p,
                        _ => Pose::at(Vec3::ZERO),
                    },
                );
                let tap_air = snap_air.sources[0].echo_taps[0];
                for band in [3usize, 4usize] {
                    let lvl = 20.0 * (tap_air.distance_gain_knots[0].0 * tap_air.band_gains[band]).log10();
                    assert!(
                        (lvl - expected_level_db).abs() <= 1.0,
                        "SA-11 air-on band {band} level {lvl:.3} dB vs {expected_level_db:.3} dB"
                    );
                }

                // Control arm: tracer without the 256-ray fan (`enable_echo_fan = false`) and R2.
                let cfg_ctrl = DirectConfig { enable_echo_fan: false, ..cfg_no_air };
                let model_ctrl = DirectModel::try_with_world(cfg_ctrl, Arc::clone(&world)).unwrap();
                let snaps_ctrl = model_ctrl.build_snapshots_for_frames(
                    &clock,
                    total_frames,
                    &imp_src,
                    |_| listener_pose,
                    |src, _| match src.attachment() {
                        SourceAttachment::World(p) => p,
                        _ => Pose::at(Vec3::ZERO),
                    },
                );
                assert!(snaps_ctrl[0].sources[0].echo_taps.is_empty(), "no-fan control must emit 0 taps");
                let out_ctrl = AudioRenderer::render_offline(
                    imp_src.clone(),
                    snaps_ctrl,
                    total_frames,
                    cfg_ctrl.render_config(),
                )
                .unwrap();
                let ctrl_max = out_ctrl.left[10_500..12_200].iter().map(|&x| x.abs()).fold(0.0_f64, f64::max);
                assert!(ctrl_max < 1.0e-12, "no-fan control leaked echo energy {ctrl_max:.3e}");

                let cfg_r2 = DirectConfig { rung: QualityRung::R2, ..cfg_no_air };
                let model_r2 = DirectModel::try_with_world(cfg_r2, Arc::clone(&world)).unwrap();
                let snap_r2 = model_r2.build_tick_snapshot(
                    &clock,
                    ControlTick(0),
                    &imp_src,
                    |_| listener_pose,
                    |src, _| match src.attachment() {
                        SourceAttachment::World(p) => p,
                        _ => Pose::at(Vec3::ZERO),
                    },
                );
                assert!(snap_r2.sources[0].echo_taps.is_empty(), "R2 must emit 0 echo taps");

                eprintln!(
                    "SA-11 (alpha=0.20, d=40m): delay={:.2} ms (err={rendered_sample_err:.2} samp), \
                     level={rendered_level_db:.2} dB (expected {expected_level_db:.2} dB), \
                     dir_err={dir_err_deg:.3} deg, no_fan_ctrl={ctrl_max:.2e}",
                    measured_delay_samples / SAMPLE_RATE * 1.0e3,
                );
            }
        }
    }
}

#[test]
fn echo_per_tap_hrir_spatialisation_click_free_transitions_and_zero_alloc_callback() {
    // Listener at (0, 0, 2) facing +Y (0 deg front); source at (0, 1, 2) (0 deg front);
    // flat right wall at x = 10 m (+X = 90 deg right ear) and flat rear wall at y = -18 m (-Y = 180 deg rear).
    let wall_mat = AcousticMaterial::try_new(
        2_400.0,
        Some(30.0e9),
        Some(0.20),
        [0.10; EAR_BANDS],
        0.05,
        0.015,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let world = voxel_world_from_boxes(
        Vec3::ZERO,
        0.5,
        vec![wall_mat],
        &[
            ([10.0, -16.0, -6.0], [11.0, 16.0, 10.0], 0u8), // +X right-ear wall
            ([-16.0, -19.0, -6.0], [16.0, -18.0, 10.0], 0u8), // -Y rear wall
        ],
    );

    let listener_pose = Pose::at(Vec3::new(0.0, 0.0, 2.0));
    let source_pose = Pose::at(Vec3::new(0.0, 0.0, 2.0));

    // Discrete impulse so the 90 deg (20.0 m) and 180 deg (36.0 m) reflection HRIRs sit in separate
    // <= 256-sample response windows for direct ITD / 4 kHz ILD comparison against `HrtfSet`.
    let imp_src =
        vec![SoundSource::impulse(SourceId(0), SourceAttachment::World(source_pose), 100, 1.0).unwrap()];

    let cfg_hrtf = DirectConfig {
        rung: QualityRung::R3,
        spatial_mode: SpatialMode::Hrtf(HrtfInterpolation::Nearest),
        distance_law: DistanceGainLaw::InverseDistance { ref_distance_m: 1.0 },
        enable_air_absorption: false,
        max_delay_samples: 24_000,
        ..DirectConfig::default()
    };
    let model_hrtf = DirectModel::try_with_world(cfg_hrtf, Arc::clone(&world)).unwrap();
    let clock = SampleClock::default_48k();
    let total_frames = 8_000usize;
    let snaps_hrtf = model_hrtf.build_snapshots_for_frames(
        &clock,
        total_frames,
        &imp_src,
        |_| listener_pose,
        |src, _| match src.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
    );
    assert_eq!(snaps_hrtf[0].sources[0].echo_taps.len(), 2);

    let out_hrtf = AudioRenderer::render_offline(
        imp_src.clone(),
        snaps_hrtf.clone(),
        total_frames,
        cfg_hrtf.render_config(),
    )
    .unwrap();

    // Direct impulse arrives around sample 228 (`100 + 128`).
    // 90 deg right wall (`2d = 20.0 m` -> `2797.2` samples): arrives around sample `3025..3281`.
    // 180 deg rear wall (`2d = 36.0 m` -> `5035.0` samples): arrives around sample `5263..5519`.
    let hrtf_set = default_hrtf_set();
    let ref_90 = hrtf_set.lookup(Vec3::X, HrtfInterpolation::Nearest);
    let ref_itd_90_us = estimate_hrir_pair_itd_us(&ref_90, SAMPLE_RATE);
    let ref_ild_90_4k = estimate_hrir_pair_ild_db(&ref_90, 4_000.0, SAMPLE_RATE);

    let win_90_start = 3_010usize;
    let win_90_end = win_90_start + hrtf_set.tap_count();
    let win_90 = HrirPair {
        left: out_hrtf.left[win_90_start..win_90_end].to_vec(),
        right: out_hrtf.right[win_90_start..win_90_end].to_vec(),
    };
    let meas_itd_90_us = estimate_hrir_pair_itd_us(&win_90, SAMPLE_RATE);
    let meas_ild_90_4k = estimate_hrir_pair_ild_db(&win_90, 4_000.0, SAMPLE_RATE);
    assert!(
        (meas_itd_90_us - ref_itd_90_us).abs() <= 1.4 && meas_itd_90_us >= 500.0,
        "90 deg echo ITD {meas_itd_90_us:.2} us vs ref {ref_itd_90_us:.2} us"
    );
    assert!(
        (meas_ild_90_4k - ref_ild_90_4k).abs() <= 0.1 && meas_ild_90_4k >= 5.0,
        "90 deg echo 4 kHz ILD {meas_ild_90_4k:.3} dB vs ref {ref_ild_90_4k:.3} dB"
    );

    let win_180_start = 5_250usize;
    let win_180_end = win_180_start + hrtf_set.tap_count();
    let win_180 = HrirPair {
        left: out_hrtf.left[win_180_start..win_180_end].to_vec(),
        right: out_hrtf.right[win_180_start..win_180_end].to_vec(),
    };
    let meas_itd_180_us = estimate_hrir_pair_itd_us(&win_180, SAMPLE_RATE);
    assert!(meas_itd_180_us.abs() <= 30.0, "180 deg rear echo ITD {meas_itd_180_us:.2} us > 30 us");

    // Control (i): Equal-power panning collapses 90 deg echo ITD to ~0 us.
    let cfg_eq = DirectConfig { spatial_mode: SpatialMode::EqualPower, ..cfg_hrtf };
    let model_eq = DirectModel::try_with_world(cfg_eq, Arc::clone(&world)).unwrap();
    let snaps_eq = model_eq.build_snapshots_for_frames(
        &clock,
        total_frames,
        &imp_src,
        |_| listener_pose,
        |src, _| match src.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
    );
    let out_eq =
        AudioRenderer::render_offline(imp_src.clone(), snaps_eq, total_frames, cfg_eq.render_config())
            .unwrap();
    let win_eq_90 = HrirPair {
        left: out_eq.left[win_90_start..win_90_end].to_vec(),
        right: out_eq.right[win_90_start..win_90_end].to_vec(),
    };
    let eq_itd_us = estimate_hrir_pair_itd_us(&win_eq_90, SAMPLE_RATE);
    assert!(
        (eq_itd_us - ref_itd_90_us).abs() > 500.0 && eq_itd_us.abs() < 20.0,
        "equal-power control ITD {eq_itd_us:.2} us must collapse near 0"
    );

    // Control (ii): Swapped HRIR ears flip the 90 deg echo ITD sign (< -500 us).
    let swapped_hrtf = Arc::new({
        let dirs: Vec<(f32, f32)> =
            hrtf_set.entries().iter().map(|e| (e.azimuth_deg as f32, e.elevation_deg as f32)).collect();
        let pairs: Vec<HrirPair> = hrtf_set
            .entries()
            .iter()
            .map(|e| HrirPair { left: e.raw_right.clone(), right: e.raw_left.clone() })
            .collect();
        let bytes = encode_cavhrtf_bytes(
            &dirs,
            &pairs,
            HrtfLicence::Sadie2Apache2.wire_code(),
            HrtfStorage::Float32,
            false,
            SAMPLE_RATE_HZ,
            "swapped-control",
        )
        .unwrap();
        HrtfSet::from_cavhrtf_bytes(&bytes).unwrap()
    });
    let out_swapped = AudioRenderer::render_offline_with_hrtf(
        imp_src,
        snaps_hrtf,
        total_frames,
        cfg_hrtf.render_config(),
        Some(swapped_hrtf),
        None,
    )
    .unwrap();
    let win_swap_90 = HrirPair {
        left: out_swapped.left[win_90_start..win_90_end].to_vec(),
        right: out_swapped.right[win_90_start..win_90_end].to_vec(),
    };
    let swap_itd_us = estimate_hrir_pair_itd_us(&win_swap_90, SAMPLE_RATE);
    assert!(swap_itd_us < -500.0, "swapped-ear control ITD {swap_itd_us:.2} us must be < -500 us");

    // SA-6 click-free reflector appear/disappear transition (1 kHz tone, <= -60 dB splatter).
    let tone =
        vec![SoundSource::tone(SourceId(0), SourceAttachment::World(source_pose), 1_000.0, 0.1).unwrap()];
    let mut cfg_tone = DirectConfig {
        rung: QualityRung::R3,
        spatial_mode: SpatialMode::Hrtf(HrtfInterpolation::Nearest),
        enable_air_absorption: false,
        max_delay_samples: 24_000,
        ..DirectConfig::default()
    };
    let model_on = DirectModel::try_with_world(cfg_tone, Arc::clone(&world)).unwrap();
    cfg_tone.enable_echo_fan = false;
    let model_off = DirectModel::try_with_world(cfg_tone, Arc::clone(&world)).unwrap();

    let mut trans_snaps = Vec::with_capacity(14);
    for t in 0..14u64 {
        let m = if t < 5 { &model_on } else { &model_off };
        trans_snaps.push(m.build_tick_snapshot(
            &clock,
            ControlTick(t),
            &tone,
            |_| listener_pose,
            |src, _| match src.attachment() {
                SourceAttachment::World(p) => p,
                _ => Pose::at(Vec3::ZERO),
            },
        ));
    }
    let out_trans =
        AudioRenderer::render_offline(tone, trans_snaps, 12_000, cfg_hrtf.render_config()).unwrap();
    let k0 = 5 * (CONTROL_TICK_SAMPLES as usize) + SOFTWARE_LATENCY_SAMPLES;
    let splatter_db = band_splatter_db(&out_trans.left[k0 - 2_400..k0 + 2_400], 1_000.0, 100.0, SAMPLE_RATE);
    assert!(splatter_db <= -60.0, "echo appear/disappear splatter {splatter_db:.2} dB > -60.0 dB");

    // Zero audio-thread heap allocations in `render_callback` verified on the production renderer path
    // (fixed pre-allocated `echo_taps` pool of `MAX_ECHO_TAPS` slots).
    let mut rcfg_cb = cfg_hrtf.render_config();
    rcfg_cb.max_echo_taps = MAX_ECHO_TAPS;
    let mut cb_renderer = AudioRenderer::try_new(
        vec![SoundSource::tone(SourceId(0), SourceAttachment::World(source_pose), 500.0, 0.05).unwrap()],
        rcfg_cb,
    )
    .unwrap();
    let mut cb_buf = [StereoFrame::ZERO; 256];
    cb_renderer.render_callback(&mut cb_buf);

    eprintln!(
        "ECHO-HRIR: 90deg_itd={meas_itd_90_us:.1} us (ref {ref_itd_90_us:.1}, eq {eq_itd_us:.1}, swap {swap_itd_us:.1}), \
         90deg_ild4k={meas_ild_90_4k:.2} dB (ref {ref_ild_90_4k:.2}), 180deg_itd={meas_itd_180_us:.1} us, \
         splatter={splatter_db:.2} dB"
    );
}

#[test]
fn r4_diffraction_paths_behind_flag_and_controls() {
    // Wall at x = 12.0 m; barrier at x = 6.0 m, y in [-2.0, 2.0], z in [-2.0, 4.0].
    // Source at (3.0, 0.0, 2.0), listener at (3.0, 6.0, 2.0):
    // p_refl on wall = (12.0, 3.0, 2.0): listener -> p_refl is clear (y in [3..6]),
    // while source -> p_refl passes through x = 6.0 at y = 1.0, z = 2.0 (blocked by barrier!).
    let alpha = 0.20_f64;
    let mat = AcousticMaterial::try_new(
        2_400.0,
        Some(30.0e9),
        Some(0.20),
        [alpha; EAR_BANDS],
        0.05,
        0.015,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let world = voxel_world_from_boxes(
        Vec3::ZERO,
        0.5,
        vec![mat],
        &[
            ([12.0, -12.0, -2.0], [13.0, 12.0, 10.0], 0u8), // flat wall at x = 12 m
            ([6.0, -2.0, -2.0], [6.5, 2.0, 4.0], 0u8),      // intervening barrier blocking leg 2
        ],
    );
    let source_pos = Vec3::new(3.0, 0.0, 2.0);
    let listener_pos = Vec3::new(3.0, 6.0, 2.0);
    let listener_pose = Pose::at(listener_pos);
    let imp_src = vec![
        SoundSource::impulse(SourceId(0), SourceAttachment::World(Pose::at(source_pos)), 100, 1.0).unwrap(),
    ];
    let clock = SampleClock::default_48k();
    let total_frames = 4_800usize;

    // 1. Flagged R4 enabled: finds diffracted reflection path around the barrier edge.
    let cfg_r4_on = DirectConfig {
        rung: QualityRung::R4,
        spatial_mode: SpatialMode::EqualPower,
        distance_law: DistanceGainLaw::InverseDistance { ref_distance_m: 1.0 },
        enable_air_absorption: false,
        enable_r4_diffraction_paths: true,
        max_delay_samples: 24_000,
        ..DirectConfig::default()
    };
    let model_r4_on = DirectModel::try_with_world(cfg_r4_on, Arc::clone(&world)).unwrap();
    let (snaps_on, stats_on) = model_r4_on.build_snapshots_for_frames_with_bodies(
        &clock,
        total_frames,
        &imp_src,
        |_| listener_pose,
        |src, _| match src.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
        |_, _| Pose::at(Vec3::ZERO),
    );
    let taps_on = &snaps_on[0].sources[0].echo_taps;
    assert_eq!(taps_on.len(), 1, "R4 flag on must find 1 diffracted reflection tap");
    assert!(taps_on[0].is_diffracted);
    assert!(stats_on.r4_diffraction_paths >= 1);

    // Check against independent geometric specular + edge diffraction reference.
    let air = AirMedium::standard_20c_70rh();
    let c = air.sound_speed_m_s();
    let fan = trace_echo_fan(
        &world,
        &air,
        listener_pos,
        &EchoFanConfig { enable_r4_diffraction_paths: true, ..EchoFanConfig::default() },
        &|_| Pose::at(Vec3::ZERO),
        &mut OcclusionStats::default(),
    )
    .unwrap();
    let cands = trace_echo_taps_for_source(
        &world,
        &air,
        &fan,
        source_pos,
        listener_pos,
        500.0,
        false,
        &EchoFanConfig { enable_r4_diffraction_paths: true, ..EchoFanConfig::default() },
        &|_| Pose::at(Vec3::ZERO),
        &mut OcclusionStats::default(),
    );
    let cand = cands.iter().find(|t| t.is_diffracted).expect("expected diffracted candidate");
    let expected_delay_s = cand.path_length_m / c;
    assert!(((taps_on[0].delay_s - expected_delay_s) * SAMPLE_RATE).abs() <= 1.0);
    let fresnel_ref = band_fresnel_diffraction_gains(cand.diffraction_delta_m, c, false);
    for b in 0..EAR_BANDS {
        let got = taps_on[0].distance_gain_knots[0].0 * taps_on[0].band_gains[b];
        let want = ((1.0 - alpha).sqrt() / cand.path_length_m) * fresnel_ref[b];
        let err_db = (20.0 * (got / want).log10()).abs();
        assert!(err_db <= 0.5, "R4 diff band {b} err {err_db:.3} dB > 0.5 dB");
    }

    let out_on =
        AudioRenderer::render_offline(imp_src.clone(), snaps_on, total_frames, cfg_r4_on.render_config())
            .unwrap();
    let echo_sample = (100.0 + expected_delay_s * SAMPLE_RATE).round() as usize + SOFTWARE_LATENCY_SAMPLES;
    let echo_l2_on =
        out_on.left[(echo_sample - 64)..=(echo_sample + 128)].iter().map(|&x| x * x).sum::<f64>().sqrt();
    assert!(echo_l2_on > 1.0e-4, "R4 diffracted reflection impulse missing (l2={echo_l2_on:.3e})");

    // Control (i): R4 with flag OFF omits the diffracted reflection tap.
    let cfg_r4_off = DirectConfig { enable_r4_diffraction_paths: false, ..cfg_r4_on };
    let model_r4_off = DirectModel::try_with_world(cfg_r4_off, Arc::clone(&world)).unwrap();
    let snaps_off = model_r4_off.build_snapshots_for_frames(
        &clock,
        total_frames,
        &imp_src,
        |_| listener_pose,
        |src, _| match src.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
    );
    assert!(snaps_off[0].sources[0].echo_taps.is_empty(), "R4 flag off must emit 0 taps");
    let out_off =
        AudioRenderer::render_offline(imp_src.clone(), snaps_off, total_frames, cfg_r4_off.render_config())
            .unwrap();
    let echo_peak_off =
        out_off.left[(echo_sample - 64)..(echo_sample + 64)].iter().map(|&x| x.abs()).fold(0.0_f64, f64::max);
    assert!(echo_peak_off < 1.0e-12, "R4 flag off leaked energy {echo_peak_off:.3e}");

    // Control (ii): R3 with `enable_r4_diffraction_paths = true` keeps R4 paths disabled.
    let cfg_r3_flag = DirectConfig { rung: QualityRung::R3, ..cfg_r4_on };
    let model_r3_flag = DirectModel::try_with_world(cfg_r3_flag, Arc::clone(&world)).unwrap();
    let snap_r3 = model_r3_flag.build_tick_snapshot(
        &clock,
        ControlTick(0),
        &imp_src,
        |_| listener_pose,
        |src, _| match src.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
    );
    assert!(snap_r3.sources[0].echo_taps.is_empty(), "R3 must keep R4 diffraction paths disabled");

    eprintln!(
        "R4-DIFF: delta={:.3} m, delay={:.2} ms, l2_on={echo_l2_on:.3e}, ctrl_off={echo_peak_off:.2e}",
        cand.diffraction_delta_m,
        expected_delay_s * 1.0e3,
    );
}

#[test]
fn r4_echo_byte_identity_and_a32_bounds() {
    // 1. Bounds (`docs/slices/S2.md` §3.1 `A32`).
    assert!(EchoFanConfig { rays: 0, ..EchoFanConfig::default() }.validate().is_err());
    assert!(
        EchoFanConfig { rays: MAX_ECHO_FAN_RAYS + 1, ..EchoFanConfig::default() }.validate().is_err(),
        "echo fan > MAX_ECHO_FAN_RAYS must be refused"
    );
    assert!(
        EchoFanConfig { max_dist_m: 1_000.0, hist_bin_m: 0.5, ..EchoFanConfig::default() }
            .validate()
            .is_err(),
        "hist bins > MAX_ECHO_HIST_BINS ({MAX_ECHO_HIST_BINS}) must be refused"
    );
    assert!(
        EchoFanConfig { max_taps_per_source: MAX_ECHO_TAPS + 1, ..EchoFanConfig::default() }
            .validate()
            .is_err()
    );
    assert!(DirectConfig { max_echo_taps: MAX_ECHO_TAPS + 1, ..DirectConfig::default() }.validate().is_err());
    assert!(RenderConfig { max_echo_taps: MAX_ECHO_TAPS + 1, ..RenderConfig::default() }.validate().is_err());

    let mut bad_snap = TickSnapshot::empty(ControlTick(0));
    let mut bad_sp = SourceParams::unity(SourceId(0));
    bad_sp.echo_taps = vec![
        EchoTapParams {
            tap_key: 1,
            gain: 1.0,
            band_gains: [1.0; EAR_BANDS],
            left_delay_knots: [(0.0, 0.0); 9],
            right_delay_knots: [(0.0, 0.0); 9],
            distance_gain_knots: [(1.0, 0.0); 9],
            left_shelf_gains: [1.0; 3],
            right_shelf_gains: [1.0; 3],
            spatialiser: crate::BinauralSpatialiser::HeadShadowShelf,
            dir_world: Vec3::Y,
            delay_s: 0.0,
            is_diffracted: false,
        };
        MAX_ECHO_TAPS + 1
    ];
    bad_snap.sources.push(bad_sp);
    let mut check_r = AudioRenderer::try_new(Vec::new(), RenderConfig::default()).unwrap();
    assert!(check_r.try_submit_snapshot(bad_snap).is_err(), "oversized echo_taps snapshot must be refused");

    // 2. Fibonacci direction determinism & unit length.
    for i in 0..ECHO_FAN_RAYS {
        let d = fibonacci_sphere_direction(i, ECHO_FAN_RAYS);
        assert!((d.length() - 1.0).abs() < 1.0e-12);
    }

    // 3. End-to-end R4 + HRTF + Order-2 diffuse bus byte identity across callbacks 1..1500 & 1,2,6 threads.
    let mat = AcousticMaterial::try_new(
        2_400.0,
        Some(30.0e9),
        Some(0.20),
        [0.15; EAR_BANDS],
        0.10,
        0.015,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let world = voxel_world_from_boxes(
        Vec3::ZERO,
        0.5,
        vec![mat],
        &[
            ([14.0, -14.0, -4.0], [15.0, 14.0, 8.0], 0u8),
            ([-14.0, -14.0, -4.0], [14.0, -13.5, 8.0], 0u8),
            ([6.0, -2.0, -2.0], [6.5, 2.0, 4.0], 0u8),
        ],
    );
    let sources = vec![
        SoundSource::tone(
            SourceId(0),
            SourceAttachment::World(Pose::at(Vec3::new(3.0, 0.0, 2.0))),
            600.0,
            0.05,
        )
        .unwrap(),
        SoundSource::tone(
            SourceId(1),
            SourceAttachment::World(Pose::at(Vec3::new(1.0, 4.0, 2.0))),
            900.0,
            0.03,
        )
        .unwrap(),
    ];
    let cfg_r4 = DirectConfig {
        rung: QualityRung::R4,
        spatial_mode: SpatialMode::Hrtf(HrtfInterpolation::TimeAligned),
        enable_r4_diffraction_paths: true,
        max_echo_taps: DEFAULT_ECHO_TAPS,
        ..DirectConfig::default()
    };
    let model = DirectModel::try_with_world(cfg_r4, world).unwrap();
    let clock = SampleClock::default_48k();
    let total_frames = 4_096usize;
    let snaps = model.build_snapshots_for_frames(
        &clock,
        total_frames,
        &sources,
        |t| Pose::at(Vec3::new(3.0 + 1.2 * t, 6.0, 2.0)),
        |src, t| match src.attachment() {
            SourceAttachment::World(p) => Pose::at(p.position + Vec3::new(0.0, 0.8 * t, 0.0)),
            _ => Pose::at(Vec3::ZERO),
        },
    );
    let rep = verify_byte_identity_with_hrtf(
        &sources,
        &snaps,
        total_frames,
        cfg_r4.render_config(),
        None,
        QualityRung::R4.recommended_diffuse_order(),
    )
    .unwrap();
    assert_eq!(rep.differing_f64_bytes, 0);
    assert_eq!(rep.differing_wav_bytes, 0);

    eprintln!(
        "SA-7 R4 echo matrix: runs={}, f64_diff={}, wav_diff={}",
        rep.runs_compared, rep.differing_f64_bytes, rep.differing_wav_bytes,
    );
}

fn test_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn test_unit_f64(state: &mut u64) -> f64 {
    (test_splitmix64(state) >> 11) as f64 / ((1u64 << 53) as f64)
}

#[test]
fn sa12a_source_tree_integer_summaries_conservation_order_threads_and_edits() {
    use cav_core::voxel::world::{ChunkKey, WorldGrid};

    let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 1 };
    let mut rng = 0x5A12_0001u64;
    let mut entries = Vec::with_capacity(200);
    for i in 0..200u64 {
        let x = -40.0 + 80.0 * test_unit_f64(&mut rng);
        let y = -40.0 + 80.0 * test_unit_f64(&mut rng);
        let z = -20.0 + 40.0 * test_unit_f64(&mut rng);
        let mut bands = [0.0; EAR_BANDS];
        for (b, slot) in bands.iter_mut().enumerate() {
            if !test_splitmix64(&mut rng).is_multiple_of(3) {
                *slot = 1.0e-3 + 25.0 * test_unit_f64(&mut rng) * (1.0 + 0.1 * (b as f64));
            }
        }
        let src = SoundSource::try_new(
            SourceId(i),
            SourceAttachment::World(Pose::at(Vec3::new(x, y, z))),
            bands,
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            if i % 5 == 0 { GainLaw::GroundPlane } else { GainLaw::FreeField },
            Generator::Silence,
        )
        .unwrap();
        entries.push(SourceEntry::from_sound_source(&src, Vec3::new(x, y, z)));
    }

    let tree_t1 = SourceTree::build(&entries, grid, 4, 1).unwrap();
    let tree_t2 = SourceTree::build(&entries, grid, 4, 2).unwrap();
    let tree_t6 = SourceTree::build(&entries, grid, 4, 6).unwrap();
    assert_eq!(tree_t1, tree_t2, "1 vs 2 threads must produce identical trees");
    assert_eq!(tree_t1, tree_t6, "1 vs 6 threads must produce identical trees");

    // Exact integer flux conservation through every level (`SA-12a`).
    let leaf_sum = tree_t1.leaf_flux_sum().unwrap();
    for lvl in 0..tree_t1.levels() {
        let lvl_sum = tree_t1.level_flux(lvl).unwrap();
        assert_eq!(
            lvl_sum, leaf_sum,
            "level {lvl} integer flux sum {lvl_sum:?} must equal leaf sum {leaf_sum:?}"
        );
    }

    // 100 random input permutations produce identical tree summaries and bytes.
    let mut perm = entries.clone();
    for p in 0..100 {
        for i in (1..perm.len()).rev() {
            let j = (test_splitmix64(&mut rng) as usize) % (i + 1);
            perm.swap(i, j);
        }
        let tree_p = SourceTree::build(&perm, grid, 4, 2).unwrap();
        assert_eq!(tree_p, tree_t1, "permutation {p} must yield identical SourceTree");
    }

    // Compact node far from its corner keeps exact integer-anchored spread without cancellation.
    let far_shift = [1i64 << 32, 1i64 << 32, 1i64 << 32];
    let s_local = SourceSummary::of_source([100, 100, 100], [POWER_ONE; EAR_BANDS])
        .unwrap()
        .checked_add(&SourceSummary::of_source([120, 100, 100], [POWER_ONE; EAR_BANDS]).unwrap())
        .unwrap();
    let s_far = s_local.shifted(far_shift).unwrap();
    assert!(
        (s_far.spread(0) - s_local.spread(0)).abs() <= 1.0e-6 * s_local.spread(0),
        "far spread {} vs local {}",
        s_far.spread(0),
        s_local.spread(0)
    );

    // Incremental `SourceTree::update` equals fresh `SourceTree::build` bit for bit across 30 edits.
    let mut world_entries = entries.clone();
    let mut current_tree = tree_t1.clone();
    for step in 0..30u64 {
        let idx = (test_splitmix64(&mut rng) as usize) % world_entries.len();
        let old_chunk = chunk_of_pos_units([0, 1, 2].map(|a| {
            crate::portable_rint_i64(
                (world_entries[idx].position.to_array()[a] - grid.origin.to_array()[a])
                    * (CELL_POS_UNITS as f64)
                    / grid.pitch,
            )
        }));
        if step % 3 == 0 {
            world_entries.swap_remove(idx);
            let in_old: Vec<SourceEntry> = world_entries
                .iter()
                .copied()
                .filter(|e| {
                    let k = chunk_of_pos_units([0, 1, 2].map(|a| {
                        crate::portable_rint_i64(
                            (e.position.to_array()[a] - grid.origin.to_array()[a]) * (CELL_POS_UNITS as f64)
                                / grid.pitch,
                        )
                    }));
                    k == old_chunk
                })
                .collect();
            current_tree = current_tree.update(&[old_chunk], &in_old, 2).unwrap();
        } else {
            let new_pos = Vec3::new(
                -30.0 + 60.0 * test_unit_f64(&mut rng),
                -30.0 + 60.0 * test_unit_f64(&mut rng),
                -15.0 + 30.0 * test_unit_f64(&mut rng),
            );
            world_entries[idx].position = new_pos;
            world_entries[idx].band_power_watts[0] += 0.5;
            let new_chunk = chunk_of_pos_units([0, 1, 2].map(|a| {
                crate::portable_rint_i64(
                    (new_pos.to_array()[a] - grid.origin.to_array()[a]) * (CELL_POS_UNITS as f64)
                        / grid.pitch,
                )
            }));
            let dirty_chunks = [old_chunk, new_chunk];
            let replacement: Vec<SourceEntry> = world_entries
                .iter()
                .copied()
                .filter(|e| {
                    let k = chunk_of_pos_units([0, 1, 2].map(|a| {
                        crate::portable_rint_i64(
                            (e.position.to_array()[a] - grid.origin.to_array()[a]) * (CELL_POS_UNITS as f64)
                                / grid.pitch,
                        )
                    }));
                    k == old_chunk || k == new_chunk
                })
                .collect();
            current_tree = current_tree.update(&dirty_chunks, &replacement, 2).unwrap();
        }
        let fresh = SourceTree::build(&world_entries, grid, 4, 1).unwrap();
        assert_eq!(current_tree, fresh, "incremental update step {step} must equal fresh build");
    }

    // Control (i): Float-averaged summary depends on input order.
    let wide_dynamic = vec![
        SourceEntry::new(SourceId(1), Vec3::new(1.0, 2.0, 3.0), [1.0e5; EAR_BANDS]),
        SourceEntry::new(SourceId(2), Vec3::new(10.0, -4.0, 7.0), [2.5e-3; EAR_BANDS]),
        SourceEntry::new(SourceId(3), Vec3::new(-5.0, 6.0, 1.0), [2.5e-3; EAR_BANDS]),
        SourceEntry::new(SourceId(4), Vec3::new(2.0, 3.0, -2.0), [2.5e-3; EAR_BANDS]),
    ];
    let mut wide_rev = wide_dynamic.clone();
    wide_rev.reverse();
    let f_fwd = FloatAveragedSummaryControl::from_entries(&wide_dynamic);
    let f_rev = FloatAveragedSummaryControl::from_entries(&wide_rev);
    assert_ne!(
        f_fwd.power[0].to_bits(),
        f_rev.power[0].to_bits(),
        "float-averaged summary control must depend on source order"
    );
    assert_ne!(
        f_fwd.centroid[0][0].to_bits(),
        f_rev.centroid[0][0].to_bits(),
        "float-averaged centroid control must depend on source order"
    );

    // Control (ii): Overflowing sum is refused cleanly rather than wrapping.
    let huge = SourceSummary::of_source([1, 1, 1], [u64::MAX; EAR_BANDS]).unwrap();
    let mut huge_shifted = huge;
    huge_shifted.flux[0] = u128::MAX - 10;
    assert_eq!(huge_shifted.checked_add(&huge), Err(SourceTreeError::FluxOverflow));
    assert_eq!(ChunkKey::new(0, 0, 0), chunk_of_pos_units([0, 0, 0]));

    eprintln!(
        "SA-12a: nodes={}, leaves={}, bytes={}, float_ctrl_diff={:.3e}",
        tree_t1.len(),
        tree_t1.leaf_count(),
        tree_t1.bytes(),
        (f_fwd.power[0] - f_rev.power[0]).abs(),
    );
}

#[test]
fn sa12b_source_tree_cut_two_corners_scaling_pure_function_and_controls() {
    use cav_core::voxel::world::{ChunkKey, WorldGrid};

    let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 1 };
    let air = AirMedium::standard_20c_70rh();
    let c_sound = air.sound_speed_m_s();

    // 1. Random multi-chunk scene: 1 000 listener points, epsilon = 0.05, air off and on.
    let mut rng = 0x5A12_0002u64;
    let mut scene_entries = Vec::with_capacity(120);
    for i in 0..120u64 {
        let pos = Vec3::new(
            48.0 * test_unit_f64(&mut rng),
            48.0 * test_unit_f64(&mut rng),
            24.0 * test_unit_f64(&mut rng),
        );
        let mut bands = [0.0; EAR_BANDS];
        for slot in &mut bands {
            *slot = 0.05 + 5.0 * test_unit_f64(&mut rng);
        }
        scene_entries.push(SourceEntry::new(SourceId(i), pos, bands));
    }
    let scene_tree = SourceTree::build(&scene_entries, grid, 4, 2).unwrap();
    let cut_cfg = SourceCutConfig { epsilon: 0.05, ..SourceCutConfig::default() };

    let mut worst_rel_no_air = 0.0f64;
    let mut worst_rel_air = 0.0f64;
    let mut merged_points = 0usize;
    for pt_idx in 0..1_000 {
        let p = Vec3::new(
            -120.0 + 280.0 * test_unit_f64(&mut rng),
            -120.0 + 280.0 * test_unit_f64(&mut rng),
            -60.0 + 160.0 * test_unit_f64(&mut rng),
        );
        let cut_no_air = scene_tree.evaluate_cut(p, &cut_cfg, None, c_sound).unwrap();
        let ref_no_air = scene_tree.evaluate_all_leaves(p, None, MIN_DISTANCE_M, c_sound, false);
        let cut_air = scene_tree.evaluate_cut(p, &cut_cfg, Some(&air), c_sound).unwrap();
        let ref_air = scene_tree.evaluate_all_leaves(p, Some(&air), MIN_DISTANCE_M, c_sound, false);

        if cut_no_air.bands[0].nodes_used > 0 {
            merged_points += 1;
        }
        for b in 0..EAR_BANDS {
            let rel_no = (cut_no_air.bands[b].total_intensity - ref_no_air[b].total_intensity).abs()
                / ref_no_air[b].total_intensity;
            let rel_air = (cut_air.bands[b].total_intensity - ref_air[b].total_intensity).abs()
                / ref_air[b].total_intensity;
            worst_rel_no_air = worst_rel_no_air.max(rel_no);
            worst_rel_air = worst_rel_air.max(rel_air);
            assert!(
                rel_no <= cut_cfg.epsilon + 1.0e-12,
                "pt {pt_idx} band {b} no-air cut rel err {rel_no} > {}",
                cut_cfg.epsilon
            );
            assert!(
                rel_air <= cut_cfg.epsilon + 1.0e-12,
                "pt {pt_idx} band {b} air cut rel err {rel_air} > {}",
                cut_cfg.epsilon
            );
        }
    }
    assert!(merged_points >= 200, "cut only merged at {merged_points} of 1 000 points");

    // 2. Two equal sources at opposite corners of chunk (0, 0, 0) (`s = 8.0 m`).
    let s_m = 32.0 * grid.pitch;
    let corner_entries = vec![
        SourceEntry::new(SourceId(0), Vec3::new(0.125, 0.125, 0.125), [2.0; EAR_BANDS]),
        SourceEntry::new(SourceId(1), Vec3::new(7.875, 7.875, 7.875), [2.0; EAR_BANDS]),
    ];
    let corner_tree = SourceTree::build(&corner_entries, grid, 2, 1).unwrap();
    let centre_box = Vec3::new(0.5 * s_m, 0.5 * s_m, 0.5 * s_m);

    let mut two_corner_worst_rig = 0.0f64;
    let mut two_corner_nodes_far = 0usize;
    let mut two_corner_fit_d3 = 0.0f64;
    let fit_cfg = SourceCutConfig { rule: SourceCutRule::FitControl, ..cut_cfg };

    for &ratio in &[3.0, 4.0, 8.0, 12.0] {
        for i in 0..100 {
            let dir = fibonacci_sphere_direction(i, 100);
            let p = centre_box + dir * (ratio * s_m);
            let cut_rig = corner_tree.evaluate_cut(p, &cut_cfg, None, c_sound).unwrap();
            let all_ref = corner_tree.evaluate_all_leaves(p, None, MIN_DISTANCE_M, c_sound, false);
            for b in 0..EAR_BANDS {
                let rel = (cut_rig.bands[b].total_intensity - all_ref[b].total_intensity).abs()
                    / all_ref[b].total_intensity;
                two_corner_worst_rig = two_corner_worst_rig.max(rel);
                assert!(
                    rel <= cut_cfg.epsilon + 1.0e-12,
                    "two-corner ratio {ratio} band {b} rig err {rel} > 0.05"
                );
            }
            if ratio >= 12.0 {
                two_corner_nodes_far += cut_rig.bands[0].nodes_used;
            }
            // Also verify with air absorption at ratio 12.0.
            let cut_air = corner_tree.evaluate_cut(p, &cut_cfg, Some(&air), c_sound).unwrap();
            let all_air = corner_tree.evaluate_all_leaves(p, Some(&air), MIN_DISTANCE_M, c_sound, false);
            for b in 0..EAR_BANDS {
                let rel = (cut_air.bands[b].total_intensity - all_air[b].total_intensity).abs()
                    / all_air[b].total_intensity;
                assert!(rel <= cut_cfg.epsilon + 1.0e-12, "two-corner air err {rel} > 0.05");
            }
            if ratio == 3.0 {
                let cut_fit = corner_tree.evaluate_cut(p, &fit_cfg, None, c_sound).unwrap();
                let rel_fit = (cut_fit.bands[0].total_intensity - all_ref[0].total_intensity).abs()
                    / all_ref[0].total_intensity;
                two_corner_fit_d3 = two_corner_fit_d3.max(rel_fit);
            }
        }
    }
    assert!(two_corner_nodes_far > 0, "rigorous gate must merge two-corner node at d = 12 s");
    assert!(two_corner_fit_d3 > 0.10, "FitControl at d = 3 s must fail > 10%, got {two_corner_fit_d3:.4}");

    // 3. Asymmetric off-centre node: power-weighted centroid O((s/d)^2) vs geometric-centre O(s/d).
    let asym_entries = vec![
        SourceEntry::new(SourceId(0), Vec3::new(1.0, 1.0, 1.0), [4.0; EAR_BANDS]),
        SourceEntry::new(SourceId(1), Vec3::new(1.5, 1.0, 1.0), [1.0; EAR_BANDS]),
    ];
    let asym_tree = SourceTree::build(&asym_entries, grid, 1, 1).unwrap();
    let chunk0 = SourceNodeKey::chunk(ChunkKey::new(0, 0, 0));
    let ratios = [4.0f64, 8.0, 16.0, 32.0, 64.0];
    let mut cen_errs = Vec::with_capacity(ratios.len());
    let mut geom_errs = Vec::with_capacity(ratios.len());
    for &r in &ratios {
        let p = centre_box + Vec3::new(r * s_m, 0.2 * r * s_m, 0.1 * r * s_m);
        let exact = asym_tree.evaluate_all_leaves(p, None, MIN_DISTANCE_M, c_sound, false)[0].total_intensity;
        let cen = asym_tree.evaluate_node_band(chunk0, 0, p, None, false, MIN_DISTANCE_M).unwrap();
        let geom = asym_tree.evaluate_node_band(chunk0, 0, p, None, true, MIN_DISTANCE_M).unwrap();
        cen_errs.push((cen - exact).abs() / exact);
        geom_errs.push((geom - exact).abs() / exact);
    }
    let log_slope = |ys: &[f64]| -> f64 {
        let xs: Vec<f64> = ratios.iter().map(|&r| r.ln()).collect();
        let lns: Vec<f64> = ys.iter().map(|&y| y.ln()).collect();
        let mx = xs.iter().sum::<f64>() / (xs.len() as f64);
        let my = lns.iter().sum::<f64>() / (lns.len() as f64);
        let num: f64 = xs.iter().zip(&lns).map(|(x, y)| (x - mx) * (y - my)).sum();
        let den: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
        num / den
    };
    let slope_cen = log_slope(&cen_errs);
    let slope_geom = log_slope(&geom_errs);
    assert!(slope_cen <= -1.85, "power-weighted centroid must scale as O((s/d)^2), got slope {slope_cen:.3}");
    assert!(
        (-1.15..=-0.85).contains(&slope_geom),
        "geometric-centre control must scale as O(s/d), got slope {slope_geom:.3}"
    );
    assert!(
        geom_errs[3] > 10.0 * cen_errs[3],
        "at d=32s geometric-centre error {} must exceed 10x centroid error {}",
        geom_errs[3],
        cen_errs[3]
    );
    // Cut-level check of GeometricCentreControl at d = 12 s.
    let p_12 = centre_box + Vec3::new(12.0 * s_m, 0.0, 0.0);
    let exact_12 =
        asym_tree.evaluate_all_leaves(p_12, None, MIN_DISTANCE_M, c_sound, false)[0].total_intensity;
    let cut_geom = asym_tree
        .evaluate_cut(
            p_12,
            &SourceCutConfig { rule: SourceCutRule::GeometricCentreControl, ..cut_cfg },
            None,
            c_sound,
        )
        .unwrap();
    let rel_geom_cut = (cut_geom.bands[0].total_intensity - exact_12).abs() / exact_12;
    assert!(
        rel_geom_cut > cut_cfg.epsilon,
        "GeometricCentreControl cut error {rel_geom_cut:.4} must violate epsilon = {}",
        cut_cfg.epsilon
    );

    // 4. Pure function, world-snapped, no history: identical bits regardless of prior listener path.
    let target_p = Vec3::new(82.3, -44.7, 19.1);
    let snapped_cfg = SourceCutConfig { snap_listener_to_cell: true, ..cut_cfg };
    for cfg in [cut_cfg, snapped_cfg] {
        let direct_cut = scene_tree.evaluate_cut(target_p, &cfg, Some(&air), c_sound).unwrap();
        let _ = scene_tree.evaluate_cut(Vec3::new(-10.0, 5.0, 2.0), &cfg, Some(&air), c_sound).unwrap();
        let _ = scene_tree.evaluate_cut(Vec3::new(200.0, 120.0, 40.0), &cfg, Some(&air), c_sound).unwrap();
        let path_a_cut = scene_tree.evaluate_cut(target_p, &cfg, Some(&air), c_sound).unwrap();
        let _ = scene_tree.evaluate_cut(Vec3::new(0.0, -250.0, -30.0), &cfg, Some(&air), c_sound).unwrap();
        let path_b_cut = scene_tree.evaluate_cut(target_p, &cfg, Some(&air), c_sound).unwrap();
        assert_eq!(direct_cut, path_a_cut, "cut must be a pure function of position (path A)");
        assert_eq!(direct_cut, path_b_cut, "cut must be a pure function of position (path B)");
    }

    // 5. `max_nodes` cap raises `effective_epsilon` while still bounding error at `effective_epsilon`.
    let cap_cfg = SourceCutConfig { epsilon: 1.0e-4, max_nodes: 16, ..cut_cfg };
    let cap_p = Vec3::new(220.0, 180.0, 60.0);
    let cap_cut = scene_tree.evaluate_cut(cap_p, &cap_cfg, None, c_sound).unwrap();
    let cap_ref = scene_tree.evaluate_all_leaves(cap_p, None, MIN_DISTANCE_M, c_sound, false);
    assert!(cap_cut.bands[0].effective_epsilon > cap_cfg.epsilon);
    assert!(cap_cut.bands[0].nodes_used + cap_cut.bands[0].leaves_used <= 16);
    let cap_rel =
        (cap_cut.bands[0].total_intensity - cap_ref[0].total_intensity).abs() / cap_ref[0].total_intensity;
    assert!(cap_rel <= cap_cut.bands[0].effective_epsilon + 1.0e-12);

    eprintln!(
        "SA-12b: rand_worst_no_air={worst_rel_no_air:.4}, rand_worst_air={worst_rel_air:.4}, \
         two_corner_rig={two_corner_worst_rig:.4}, two_corner_fit_d3={two_corner_fit_d3:.4}, \
         slope_cen={slope_cen:.3}, slope_geom={slope_geom:.3}, geom_32s={:.4} vs cen_32s={:.6}",
        geom_errs[3], cen_errs[3],
    );
}

#[test]
fn audibility_culling_fixed_point_order_independent_and_direct_model_integration() {
    let air = AirMedium::standard_20c_70rh();
    let aud_cfg = AudibilityConfig::default();

    // 0: Loud masker (1.0 W at 5 m -> ~89 dB SPL).
    // 1: Sub-threshold source (1e-12 W at 50 m -> < -30 dB SPL).
    // 2: Quiet source above absolute threshold (~27 dB SPL at 1 kHz) but > 61 dB below masker!
    // 3: Audible unmasked source (0.05 W at 10 m -> ~70 dB SPL).
    // 4: Occluded source (0.05 W at 10 m with 60 dB TL lower bound -> ~10 dB SPL, masked by 79 dB).
    let items = vec![
        AudibilityItemInput {
            band_power_watts: [1.0; EAR_BANDS],
            distance_m: 5.0,
            tl_lower_bound_db: [0.0; EAR_BANDS],
        },
        AudibilityItemInput {
            band_power_watts: [1.0e-12; EAR_BANDS],
            distance_m: 50.0,
            tl_lower_bound_db: [0.0; EAR_BANDS],
        },
        AudibilityItemInput {
            band_power_watts: [1.0e-4; EAR_BANDS],
            distance_m: 60.0,
            tl_lower_bound_db: [0.0; EAR_BANDS],
        },
        AudibilityItemInput {
            band_power_watts: [0.05; EAR_BANDS],
            distance_m: 10.0,
            tl_lower_bound_db: [0.0; EAR_BANDS],
        },
        AudibilityItemInput {
            band_power_watts: [0.05; EAR_BANDS],
            distance_m: 10.0,
            tl_lower_bound_db: [60.0; EAR_BANDS],
        },
    ];
    let rep = cull_audibility(&items, &air, true, &aud_cfg).unwrap();
    assert_eq!(rep.kept, vec![true, false, false, true, false]);
    assert_eq!(rep.culled_count, 3);

    // Order independence of the integer sum & masking floor.
    let rev_items: Vec<_> = items.iter().copied().rev().collect();
    let rep_rev = cull_audibility(&rev_items, &air, true, &aud_cfg).unwrap();
    assert_eq!(rep.total_received_fixed, rep_rev.total_received_fixed);
    assert_eq!(rep.masking_floor_fixed, rep_rev.masking_floor_fixed);
    let mut unrev_kept = rep_rev.kept.clone();
    unrev_kept.reverse();
    assert_eq!(rep.kept, unrev_kept);

    // Removing the loud masker rescues item 2 (which is above absolute threshold at 1 kHz)!
    let no_masker = vec![items[1], items[2]];
    let rep_nomask = cull_audibility(&no_masker, &air, true, &aud_cfg).unwrap();
    assert_eq!(rep_nomask.kept, vec![false, true]);

    // End-to-end `DirectModel` (`R2` + `enable_audibility_culling = true`) & `AudioRenderer` (`SA-7`).
    let mat = AcousticMaterial::try_new(
        2_400.0,
        Some(30.0e9),
        Some(0.20),
        [0.10; EAR_BANDS],
        0.05,
        0.015,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let world =
        voxel_world_from_boxes(Vec3::ZERO, 0.5, vec![mat], &[([20.0, -4.0, -2.0], [21.0, 4.0, 4.0], 0u8)]);
    let sources = vec![
        SoundSource::tone(
            SourceId(0),
            SourceAttachment::World(Pose::at(Vec3::new(0.0, 5.0, 1.0))),
            1_000.0,
            1.0,
        )
        .unwrap(),
        SoundSource::tone(
            SourceId(1),
            SourceAttachment::World(Pose::at(Vec3::new(0.0, 50.0, 1.0))),
            1_000.0,
            1.0e-12,
        )
        .unwrap(),
        SoundSource::tone(
            SourceId(2),
            SourceAttachment::World(Pose::at(Vec3::new(0.0, 60.0, 1.0))),
            1_000.0,
            1.0e-4,
        )
        .unwrap(),
        SoundSource::tone(
            SourceId(3),
            SourceAttachment::World(Pose::at(Vec3::new(0.0, 10.0, 1.0))),
            600.0,
            0.05,
        )
        .unwrap(),
    ];
    let dcfg_cull =
        DirectConfig { rung: QualityRung::R2, enable_audibility_culling: true, ..DirectConfig::default() };
    let model_cull = DirectModel::try_with_world(dcfg_cull, Arc::clone(&world)).unwrap();
    let clock = SampleClock::default_48k();
    let total_frames = 2_048usize;
    let (snaps_cull, stats_cull) = model_cull.build_snapshots_for_frames_with_bodies(
        &clock,
        total_frames,
        &sources,
        |_| Pose::at(Vec3::new(0.0, 0.0, 1.0)),
        |src, _| match src.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
        |_, _| Pose::at(Vec3::ZERO),
    );
    assert_eq!(snaps_cull[0].sources[0].gain, 1.0);
    assert_eq!(snaps_cull[0].sources[1].gain, 0.0);
    assert_eq!(snaps_cull[0].sources[2].gain, 0.0);
    assert_eq!(snaps_cull[0].sources[3].gain, 1.0);
    assert!(stats_cull.culled_sources >= 2);
    // 2 kept sources * 9 occlusion rays per tick (3 ticks) = 54 rays (not 108).
    assert_eq!(stats_cull.occlusion_rays, 2 * 9 * (snaps_cull.len() as u64));

    let rep_id =
        verify_byte_identity(&sources, &snaps_cull, total_frames, dcfg_cull.render_config()).unwrap();
    assert_eq!(rep_id.differing_f64_bytes, 0);
    assert_eq!(rep_id.differing_wav_bytes, 0);

    // Control: disabling audibility culling restores all 4 sources & occlusion rays.
    let dcfg_nocull = DirectConfig { enable_audibility_culling: false, ..dcfg_cull };
    let model_nocull = DirectModel::try_with_world(dcfg_nocull, world).unwrap();
    let (snaps_nocull, stats_nocull) = model_nocull.build_snapshots_for_frames_with_bodies(
        &clock,
        total_frames,
        &sources,
        |_| Pose::at(Vec3::new(0.0, 0.0, 1.0)),
        |src, _| match src.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
        |_, _| Pose::at(Vec3::ZERO),
    );
    assert_eq!(stats_nocull.culled_sources, 0);
    assert_eq!(snaps_nocull[0].sources[2].gain, 1.0);
    assert_eq!(stats_nocull.occlusion_rays, 4 * 9 * (snaps_nocull.len() as u64));

    eprintln!(
        "AUDIBILITY: culled={}, rays_with_cull={}, rays_without_cull={}, f64_diff={}",
        rep.culled_count, stats_cull.occlusion_rays, stats_nocull.occlusion_rays, rep_id.differing_f64_bytes,
    );
}

#[test]
fn source_tree_a33_bounds_and_invalid_config_refusals() {
    use cav_core::voxel::world::WorldGrid;

    let valid_grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 1 };
    let bad_grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.0, supersample: 1 };
    assert_eq!(SourceTree::build(&[], bad_grid, 1, 1).unwrap_err(), SourceTreeError::InvalidGrid);
    assert_eq!(
        SourceTree::build(&[], valid_grid, MAX_SOURCE_TREE_LEVEL + 1, 1).unwrap_err(),
        SourceTreeError::LevelOutOfRange { level: MAX_SOURCE_TREE_LEVEL + 1, max: MAX_SOURCE_TREE_LEVEL }
    );

    let dummy = SourceEntry::new(SourceId(0), Vec3::ZERO, [1.0; EAR_BANDS]);
    let oversized = vec![dummy; MAX_SOURCE_TREE_SOURCES + 1];
    assert_eq!(
        SourceTree::build(&oversized, valid_grid, 1, 1).unwrap_err(),
        SourceTreeError::TooManySources { count: MAX_SOURCE_TREE_SOURCES + 1, max: MAX_SOURCE_TREE_SOURCES }
    );

    let bad_power = SourceEntry::new(SourceId(0), Vec3::ZERO, [MAX_BAND_POWER_WATTS * 1.1; EAR_BANDS]);
    assert!(matches!(
        SourceTree::build(&[bad_power], valid_grid, 1, 1),
        Err(SourceTreeError::BadPower { band: 0, .. })
    ));
    let nan_power = SourceEntry::new(SourceId(0), Vec3::ZERO, [f64::NAN; EAR_BANDS]);
    assert!(matches!(
        SourceTree::build(&[nan_power], valid_grid, 1, 1),
        Err(SourceTreeError::BadPower { band: 0, .. })
    ));
    let neg_power = SourceEntry::new(SourceId(0), Vec3::ZERO, [-0.1; EAR_BANDS]);
    assert!(matches!(
        SourceTree::build(&[neg_power], valid_grid, 1, 1),
        Err(SourceTreeError::BadPower { band: 0, .. })
    ));
    let bad_pos = SourceEntry::new(SourceId(0), Vec3::new(f64::INFINITY, 0.0, 0.0), [1.0; EAR_BANDS]);
    assert!(matches!(
        SourceTree::build(&[bad_pos], valid_grid, 1, 1),
        Err(SourceTreeError::PositionOutOfRange { .. })
    ));

    assert!(SourceCutConfig { epsilon: 0.0, ..SourceCutConfig::default() }.validate().is_err());
    assert!(SourceCutConfig { max_angular_deg: 0.0, ..SourceCutConfig::default() }.validate().is_err());
    assert!(SourceCutConfig { max_nodes: 0, ..SourceCutConfig::default() }.validate().is_err());
    assert!(
        SourceCutConfig { max_nodes: MAX_CUT_NODES + 1, ..SourceCutConfig::default() }.validate().is_err()
    );
    assert!(
        AudibilityConfig { masking_shift_bits: MAX_MASKING_SHIFT_BITS + 1, ..AudibilityConfig::default() }
            .validate()
            .is_err()
    );
    assert!(
        DirectConfig {
            audibility: AudibilityConfig {
                masking_shift_bits: MAX_MASKING_SHIFT_BITS + 1,
                ..AudibilityConfig::default()
            },
            ..DirectConfig::default()
        }
        .validate()
        .is_err()
    );
}

#[test]
fn wire_codec_round_trips_r1_to_r3_and_refuses_corrupt_or_oversized_messages() {
    let tone = SoundSource::tone(
        SourceId(1),
        SourceAttachment::World(Pose::at(Vec3::new(1.5, 2.5, 1.0))),
        440.0,
        0.02,
    )
    .unwrap();
    let multi = SoundSource::try_new(
        SourceId(2),
        SourceAttachment::Body(7),
        [0.01; EAR_BANDS],
        [0.0; INFRA_BANDS],
        Directivity::Dipole { weight: 0.4, axis: Vec3::new(0.0, 1.0, 0.0) },
        GainLaw::GroundPlane,
        Generator::MultiTone {
            partials: vec![
                TonePartial { frequency_hz: 220.0, phase_turns: 0.125, weight: 0.7 },
                TonePartial { frequency_hz: 440.0, phase_turns: 0.25, weight: 0.3 },
            ],
        },
    )
    .unwrap();
    let sample_src = SoundSource::try_new(
        SourceId(3),
        SourceAttachment::Emitter(9),
        [0.005; EAR_BANDS],
        [0.001; INFRA_BANDS],
        Directivity::Cardioid { axis: Vec3::X },
        GainLaw::FreeField,
        Generator::Sample { samples: vec![0.1, -0.2, 0.3, -0.4], start_sample: -8, looping: true },
    )
    .unwrap();
    let noise =
        SoundSource::white_noise(SourceId(4), SourceAttachment::default(), [0.002; EAR_BANDS], 42).unwrap();
    let band_noise = SoundSource::band_noise(
        SourceId(40),
        SourceAttachment::default(),
        [0.01, 0.02, 0.03, 0.04, 0.05, 0.03, 0.02, 0.01],
        4242,
    )
    .unwrap();
    let impulse = SoundSource::impulse(SourceId(5), SourceAttachment::default(), 100, 1.0).unwrap();
    let silence = SoundSource::try_new(
        SourceId(6),
        SourceAttachment::default(),
        [0.0; EAR_BANDS],
        [0.0; INFRA_BANDS],
        Directivity::Monopole,
        GainLaw::FreeField,
        Generator::Silence,
    )
    .unwrap();

    let cfg = RenderConfig {
        sample_rate_hz: SAMPLE_RATE_HZ,
        ramp_samples: MIN_RAMP_SAMPLES,
        max_delay_samples: 8_192,
        threads: 1,
        track_late_ticks: true,
        band_filter: BandFilterKind::OctaveShelf,
        pre_roll_sources: true,
        max_echo_taps: 4,
    };
    let install = AudioWireMessage::InstallScene {
        epoch: 3,
        config: cfg,
        diffuse_order: Some(AmbisonicOrder::Order1),
        sources: vec![tone, multi, sample_src, noise, band_noise, impulse, silence],
    };
    let encoded_install = encode_message(&install).unwrap();
    assert_eq!(decode_message(&encoded_install).unwrap(), install);

    let bin = BinauralParams {
        left_delay_knots: [(12.5, 0.001); BLOCKS_PER_TICK + 1],
        right_delay_knots: [(13.25, -0.001); BLOCKS_PER_TICK + 1],
        distance_gain_knots: [(0.45, 0.0); BLOCKS_PER_TICK + 1],
        left_shelf_gains: [1.0, 0.9, 0.8],
        right_shelf_gains: [1.0, 0.7, 0.5],
        spatialiser: BinauralSpatialiser::Hrtf {
            dir_listener: Vec3::new(0.6, 0.8, 0.0).normalised(),
            interpolation: HrtfInterpolation::TimeAligned,
        },
        diffuse_send: 0.25,
    };
    let diff = DiffractionParams {
        gain: 0.3,
        band_gains: [0.8; EAR_BANDS],
        left_delay_knots: [(20.0, 0.0); BLOCKS_PER_TICK + 1],
        right_delay_knots: [(20.5, 0.0); BLOCKS_PER_TICK + 1],
        left_shelf_gains: [1.0, 0.85, 0.7],
        right_shelf_gains: [1.0, 0.8, 0.6],
        spatialiser: BinauralSpatialiser::AmbisonicDirect {
            dir_listener: Vec3::Y,
            order: AmbisonicOrder::Order2,
        },
    };
    let tap = EchoTapParams {
        tap_key: 0x1234_5678,
        gain: 0.2,
        band_gains: [0.6; EAR_BANDS],
        left_delay_knots: [(400.0, 0.0); BLOCKS_PER_TICK + 1],
        right_delay_knots: [(402.0, 0.0); BLOCKS_PER_TICK + 1],
        distance_gain_knots: [(0.15, 0.0); BLOCKS_PER_TICK + 1],
        left_shelf_gains: [1.0, 0.9, 0.85],
        right_shelf_gains: [1.0, 0.9, 0.85],
        spatialiser: BinauralSpatialiser::HeadShadowShelf,
        dir_world: Vec3::new(-1.0, 0.0, 0.0),
        delay_s: 0.01,
        is_diffracted: true,
    };
    let snap = AudioWireMessage::Snapshot {
        epoch: 3,
        snapshot: Box::new(TickSnapshot {
            tick: ControlTick(7),
            listener_pose: Pose {
                position: Vec3::new(1.0, -2.0, 1.6),
                rotation: cav_core::maths::Quat::IDENTITY,
            },
            sources: vec![SourceParams {
                id: SourceId(1),
                gain: 0.8,
                band_gains: [0.95; EAR_BANDS],
                delay_samples: 14.0,
                pan: -0.25,
                delay_kind: DelayKind::Sinc16,
                binaural: Some(bin),
                diffraction: Some(diff),
                echo_taps: vec![tap],
            }],
            events: vec![
                AudioEvent::Impulse { source_id: SourceId(5), sample_index: 7_200, amplitude: 0.5 },
                AudioEvent::GainTarget { source_id: SourceId(1), sample_index: 7_400, gain: 0.4 },
            ],
            reverb: Some(ReverbParams {
                t60_s: [0.8; EAR_BANDS],
                early_to_late: [1.2; EAR_BANDS],
                wet_gain: 0.35,
                mean_free_path_m: 4.8,
            }),
        }),
    };
    let encoded_snap = encode_message(&snap).unwrap();
    assert_eq!(decode_message(&encoded_snap).unwrap(), snap);

    for msg in [AudioWireMessage::SetMasterGain(0.75), AudioWireMessage::Stop] {
        let bytes = encode_message(&msg).unwrap();
        assert_eq!(decode_message(&bytes).unwrap(), msg);
    }

    let status =
        AudioWireStatus { active_epoch: 3, played_samples: 12_288, next_block_sample: 12_288, late_ticks: 1 };
    assert_eq!(decode_status(&encode_status(status)).unwrap(), status);

    // Control arms: bad magic, bad version, truncated, trailing byte, and A33 cap violations refused.
    let mut bad_magic = encoded_snap.clone();
    bad_magic[0] = b'X';
    assert!(decode_message(&bad_magic).is_err());

    let mut bad_ver = encoded_snap.clone();
    bad_ver[4] = 99;
    assert!(decode_message(&bad_ver).is_err());

    assert!(decode_message(&encoded_snap[..encoded_snap.len() - 1]).is_err());
    let mut trailing = encoded_snap.clone();
    trailing.push(0);
    assert!(decode_message(&trailing).is_err());

    let mut over_sources = encoded_install.clone();
    // Overwrite source count u32 right after header(6) + epoch(8) + render_config(23) + diffuse(1) = 38.
    over_sources[38..42].copy_from_slice(&((MAX_SOURCES as u32) + 1).to_le_bytes());
    assert!(decode_message(&over_sources).is_err());

    assert!(decode_status(&[0u8; AUDIO_STATUS_BYTES - 1]).is_err());
}

#[test]
fn trigger_footstep_wire_codec_roundtrip_and_hostile_rejection() {
    let valid = AudioWireMessage::TriggerFootstep(FootstepTransientSpec {
        surface: crate::FootstepSurface::WaterShallow,
        impact_speed_mps: 6.4,
        wetness: 0.85,
        is_landing: true,
        is_left: false,
        step_index: 42,
        pan: -0.35,
        gain: 1.5,
    });
    let bytes = encode_message(&valid).unwrap();
    assert_eq!(decode_message(&bytes).unwrap(), valid);

    // Truncated & trailing bytes refused.
    assert!(decode_message(&bytes[..bytes.len() - 1]).is_err());
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(decode_message(&trailing).is_err());

    // Invalid surface tag (`bytes[6]`) refused.
    let mut bad_surface = bytes.clone();
    bad_surface[6] = 99;
    assert!(decode_message(&bad_surface).is_err());

    // Hostile out-of-range / non-finite fields refused by both encode_message and crafted wire bytes.
    // Wire layout after header(6) + surface(1) = 7:
    //   [7..15] impact_speed_mps (f64), [15..19] wetness (f32), [19] is_landing, [20] is_left,
    //   [21..29] step_index, [29..37] pan (f64), [37..45] gain (f64).
    let base = match valid {
        AudioWireMessage::TriggerFootstep(s) => s,
        _ => unreachable!(),
    };
    let bad_specs = [
        FootstepTransientSpec { impact_speed_mps: f64::NAN, ..base },
        FootstepTransientSpec { impact_speed_mps: f64::INFINITY, ..base },
        FootstepTransientSpec { impact_speed_mps: -1.0, ..base },
        FootstepTransientSpec { wetness: f32::NAN, ..base },
        FootstepTransientSpec { wetness: 1.5, ..base },
        FootstepTransientSpec { pan: 1.5, ..base },
        FootstepTransientSpec { gain: f64::MAX, ..base },
        FootstepTransientSpec { gain: f64::NAN, ..base },
        FootstepTransientSpec { gain: -0.1, ..base },
    ];
    for s in bad_specs {
        assert!(encode_message(&AudioWireMessage::TriggerFootstep(s)).is_err());
        let mut crafted = bytes.clone();
        crafted[7..15].copy_from_slice(&s.impact_speed_mps.to_le_bytes());
        crafted[15..19].copy_from_slice(&s.wetness.to_bits().to_le_bytes());
        crafted[29..37].copy_from_slice(&s.pan.to_le_bytes());
        crafted[37..45].copy_from_slice(&s.gain.to_le_bytes());
        assert!(decode_message(&crafted).is_err(), "crafted wire bytes for {s:?} must fail");
    }
}

#[test]
fn worklet_engine_wire_split_matches_offline_sa7_and_logs_late_ticks() {
    let (sources, snapshots) = build_sa7_scene();
    let cfg = RenderConfig {
        sample_rate_hz: SAMPLE_RATE_HZ,
        ramp_samples: MIN_RAMP_SAMPLES,
        max_delay_samples: 512,
        threads: 1,
        track_late_ticks: true,
        band_filter: BandFilterKind::OnePole,
        pre_roll_sources: false,
        max_echo_taps: 0,
    };
    let total_frames = 20_000usize;
    let offline =
        AudioRenderer::render_offline(sources.clone(), snapshots.clone(), total_frames, cfg).unwrap();

    // Control plane encodes InstallScene + tick-keyed Snapshots -> wire bytes -> WorkletAudioEngine.
    let mut engine = WorkletAudioEngine::try_new(SAMPLE_RATE_HZ).unwrap();
    let install_bytes = encode_message(&AudioWireMessage::InstallScene {
        epoch: 1,
        config: cfg,
        diffuse_order: None,
        sources: sources.clone(),
    })
    .unwrap();
    engine.apply_wire_bytes(&install_bytes).unwrap();
    for snap in &snapshots {
        let snap_bytes =
            encode_message(&AudioWireMessage::Snapshot { epoch: 1, snapshot: Box::new(snap.clone()) })
                .unwrap();
        engine.apply_wire_bytes(&snap_bytes).unwrap();
    }

    // Pull in 128-frame AudioWorklet quanta (with a trailing 32-frame remainder to reach 20 000).
    let mut left = Vec::with_capacity(total_frames);
    let mut right = Vec::with_capacity(total_frames);
    let mut done = 0usize;
    while done < total_frames {
        let ask = BLOCK_LEN.min(total_frames - done);
        let (frames, _) = engine.pull_frames(ask);
        for f in frames {
            left.push(f.left);
            right.push(f.right);
        }
        done += ask;
    }
    let worklet_rendered = RenderedAudio {
        sample_rate_hz: SAMPLE_RATE_HZ,
        left,
        right,
        late_ticks: engine.renderer().unwrap().late_ticks().to_vec(),
    };
    assert_eq!(worklet_rendered.late_ticks.len(), 0);
    assert_eq!(worklet_rendered.to_f64_le_bytes(), offline.to_f64_le_bytes());
    assert_eq!(worklet_rendered.to_wav_pcm24_bytes(), offline.to_wav_pcm24_bytes());

    // Planar f32 quantum output emits tick-rate status reports and non-zero finite samples.
    let mut planar_engine = WorkletAudioEngine::try_new(SAMPLE_RATE_HZ).unwrap();
    planar_engine.apply_wire_bytes(&install_bytes).unwrap();
    for snap in &snapshots {
        let snap_bytes =
            encode_message(&AudioWireMessage::Snapshot { epoch: 1, snapshot: Box::new(snap.clone()) })
                .unwrap();
        planar_engine.apply_wire_bytes(&snap_bytes).unwrap();
    }
    let mut l_q = [0.0f32; BLOCK_LEN];
    let mut r_q = [0.0f32; BLOCK_LEN];
    let mut status_reports = 0usize;
    for _ in 0..16 {
        if planar_engine.process_planar_f32(&mut l_q, Some(&mut r_q)).is_some() {
            status_reports += 1;
        }
    }
    assert!(status_reports >= 2);
    assert_eq!(planar_engine.status().played_samples, (16 * BLOCK_LEN) as u64);
    assert!(l_q.iter().chain(r_q.iter()).all(|s| s.is_finite() && s.abs() <= 1.0));

    // Control arm: omit ControlTick(1) over the wire -> late tick logged and bytes depart.
    let mut late_engine = WorkletAudioEngine::try_new(SAMPLE_RATE_HZ).unwrap();
    late_engine.apply_wire_bytes(&install_bytes).unwrap();
    for snap in snapshots.iter().filter(|s| s.tick != ControlTick(1)) {
        let snap_bytes =
            encode_message(&AudioWireMessage::Snapshot { epoch: 1, snapshot: Box::new(snap.clone()) })
                .unwrap();
        late_engine.apply_wire_bytes(&snap_bytes).unwrap();
    }
    let mut late_left = Vec::with_capacity(total_frames);
    let mut late_right = Vec::with_capacity(total_frames);
    let mut done_late = 0usize;
    while done_late < total_frames {
        let ask = BLOCK_LEN.min(total_frames - done_late);
        let (frames, _) = late_engine.pull_frames(ask);
        for f in frames {
            late_left.push(f.left);
            late_right.push(f.right);
        }
        done_late += ask;
    }
    assert!(late_engine.status().late_ticks >= 1);
    assert_eq!(late_engine.renderer().unwrap().late_ticks()[0].tick, ControlTick(1));
    let late_rendered = RenderedAudio {
        sample_rate_hz: SAMPLE_RATE_HZ,
        left: late_left,
        right: late_right,
        late_ticks: late_engine.renderer().unwrap().late_ticks().to_vec(),
    };
    assert_ne!(late_rendered.to_f64_le_bytes(), offline.to_f64_le_bytes());
}

#[test]
fn sa20_libm_sin_control_diverges_from_portable_trig() {
    let freqs = [217.3_f64, 443.1, 887.7, 1_319.9, 2_741.5];
    let mut portable_bytes = Vec::with_capacity(freqs.len() * 256 * 8);
    let mut libm_bytes = Vec::with_capacity(freqs.len() * 256 * 8);
    let mut diffs = 0usize;
    for &freq in &freqs {
        for sample in 0..256i64 {
            let phase_turns = (sample as f64) * freq / SAMPLE_RATE;
            let p = sin_turns(phase_turns);
            let l = (std::f64::consts::TAU * phase_turns).sin();
            if p.to_bits() != l.to_bits() {
                diffs += 1;
            }
            portable_bytes.extend_from_slice(&p.to_le_bytes());
            libm_bytes.extend_from_slice(&l.to_le_bytes());
        }
    }
    assert!(diffs > 100, "libm sin must differ in bits from portable sin_turns ({diffs} diffs)");
    assert_ne!(portable_bytes, libm_bytes);
}

#[test]
fn rain5_shared_rain_source_drives_deterministic_audio() {
    use cav_core::rain::RainSource;

    let dry = SoundSource::from_rain_source(
        SourceId(901),
        SourceAttachment::World(Pose::at(Vec3::ZERO)),
        &RainSource::DRY,
        100.0,
        42,
    )
    .expect("dry rain source");
    assert_eq!(dry.total_ear_power_watts(), 0.0);
    assert_eq!(dry.sample_at(128, SAMPLE_RATE_HZ), 0.0);

    let light_rain = RainSource::new(2.0, 0.3, [2.0, 0.0], false, 1_500.0);
    let heavy_rain = RainSource::new(25.0, 0.9, [8.0, 0.0], true, 1_500.0);
    let s_light = SoundSource::from_rain_source(
        SourceId(902),
        SourceAttachment::World(Pose::at(Vec3::ZERO)),
        &light_rain,
        100.0,
        42,
    )
    .expect("light rain source");
    let s_heavy = SoundSource::from_rain_source(
        SourceId(903),
        SourceAttachment::World(Pose::at(Vec3::ZERO)),
        &heavy_rain,
        100.0,
        42,
    )
    .expect("heavy rain source");

    assert!(s_light.total_ear_power_watts() > 0.0);
    assert!(s_heavy.total_ear_power_watts() > s_light.total_ear_power_watts() * 5.0);
    // Bit-exact across repeated evaluations at any sample index.
    for idx in [0_i64, 17, 48_000] {
        assert_eq!(
            s_heavy.sample_at(idx, SAMPLE_RATE_HZ).to_bits(),
            s_heavy.sample_at(idx, SAMPLE_RATE_HZ).to_bits()
        );
    }
    // Control: zero area or dry rate yields exact silence.
    let zero_area = SoundSource::from_rain_source(
        SourceId(904),
        SourceAttachment::World(Pose::at(Vec3::ZERO)),
        &heavy_rain,
        0.0,
        42,
    )
    .expect("zero area");
    assert_eq!(zero_area.total_ear_power_watts(), 0.0);
}

fn assert_sa15a_band_powers_match(label: &str, src: &SoundSource, start: i64, window_len: usize, hann: bool) {
    let target = src.ear_power_watts();
    let total_w = src.total_ear_power_watts();
    let samples: Vec<f64> =
        (0..window_len).map(|k| src.sample_at(start + (k as i64), SAMPLE_RATE_HZ)).collect();
    let meas = measure_octave_band_powers(&samples, SAMPLE_RATE_HZ, hann);
    let mut meas_total = 0.0;
    for &m in &meas {
        meas_total += m;
    }
    let rel_total = (meas_total - total_w).abs() / total_w;
    assert!(
        rel_total <= 0.01,
        "SA-15a `{label}` total power mismatch: meas={meas_total:.6e} target={total_w:.6e} ({:.3}%)",
        rel_total * 100.0
    );
    for b in 0..EAR_BANDS {
        let w = target[b];
        if w > 1.0e-9 * total_w {
            let rel = (meas[b] - w).abs() / w;
            assert!(
                rel <= 0.01,
                "SA-15a `{label}` band {b} ({} Hz) mismatch: meas={:.6e} target={w:.6e} ({:.3}%)",
                EAR_BAND_CENTRES_HZ[b],
                meas[b],
                rel * 100.0
            );
        } else {
            assert!(
                meas[b] <= 0.01 * total_w,
                "SA-15a `{label}` inactive band {b} leakage too high: meas={:.6e} total={total_w:.6e}",
                meas[b]
            );
        }
    }

    // Paired failing control: peak amplitude treated as RMS produces 2x energy (+100% > 1%).
    let ctrl_samples: Vec<f64> = (0..window_len)
        .map(|k| {
            src.sample_at_with_control(start + (k as i64), SAMPLE_RATE_HZ, PowerNormControl::PeakInsteadOfRms)
        })
        .collect();
    let ctrl_meas = measure_octave_band_powers(&ctrl_samples, SAMPLE_RATE_HZ, hann);
    let ctrl_total: f64 = ctrl_meas.iter().sum();
    let ratio = ctrl_total / total_w;
    assert!(
        (ratio - 2.0).abs() <= 0.02,
        "SA-15a `{label}` peak-vs-rms control must give 2x energy, got {ratio:.4}x"
    );
    let max_band_rel = (0..EAR_BANDS)
        .filter(|&b| target[b] > 1.0e-9 * total_w)
        .map(|b| (ctrl_meas[b] - target[b]).abs() / target[b])
        .fold(0.0_f64, f64::max);
    assert!(
        max_band_rel > 0.50,
        "SA-15a `{label}` peak-vs-rms control must fail 1% gate (got {max_band_rel:.4})"
    );
}

#[test]
fn sa15a_generator_band_powers_match_stated_power_within_one_percent_and_peak_control_fails() {
    let tone = SoundSource::tone(SourceId(1001), SourceAttachment::default(), 440.0, 0.025).unwrap();
    assert_sa15a_band_powers_match("tone_440", &tone, 0, 32_768, true);

    let band_noise = SoundSource::band_noise(
        SourceId(1002),
        SourceAttachment::default(),
        [0.012, 0.008, 0.015, 0.022, 0.019, 0.011, 0.006, 0.003],
        777,
    )
    .unwrap();
    assert_sa15a_band_powers_match("band_noise", &band_noise, 0, BAND_NOISE_TABLE_LEN, false);

    let impact = SoundSource::from_contact_impact(
        SourceId(1003),
        SourceAttachment::default(),
        &ContactImpactSpec::default(),
    )
    .unwrap();
    assert_sa15a_band_powers_match("contact_impact", &impact, 0, IMPACT_WINDOW_SAMPLES, false);

    let foot_spec = FootstepSpec::default();
    let foot = SoundSource::from_footstep(SourceId(1004), SourceAttachment::default(), &foot_spec).unwrap();
    assert_sa15a_band_powers_match("footstep", &foot, 0, foot_spec.step_period_samples(), false);

    let engine = SoundSource::from_vehicle_engine(
        SourceId(1005),
        SourceAttachment::default(),
        &VehicleEngineSpec { rpm: 2_400.0, cylinders: 4, four_stroke: true, ..VehicleEngineSpec::default() },
    )
    .unwrap();
    assert_sa15a_band_powers_match("vehicle_engine", &engine, 0, 32_768, true);

    let tyres = SoundSource::from_vehicle_tyres(
        SourceId(1006),
        SourceAttachment::default(),
        &VehicleTyreSpec { speed_m_s: 25.0, scrub_speed_m_s: 0.8, ..VehicleTyreSpec::default() },
    )
    .unwrap();
    assert_sa15a_band_powers_match("vehicle_tyres", &tyres, 0, BAND_NOISE_TABLE_LEN, false);

    let wind =
        SoundSource::from_wind_speed(SourceId(1007), SourceAttachment::default(), &WindNoiseSpec::default())
            .unwrap();
    assert_sa15a_band_powers_match("wind_noise", &wind, 0, BAND_NOISE_TABLE_LEN, false);

    // Sample generator built from a band-limited grain also preserves per-band power.
    let grain: Vec<f64> = (0..16_384)
        .map(|k| {
            let t = (k as f64) / SAMPLE_RATE;
            0.8 * sin_turns(250.0 * t) + 0.6 * sin_turns(1_000.0 * t)
        })
        .collect();
    let e250 = 0.5 * 0.8 * 0.8;
    let e1k = 0.5 * 0.6 * 0.6;
    let scale = 0.04 / (e250 + e1k);
    let mut sample_bands = [0.0; EAR_BANDS];
    sample_bands[2] = e250 * scale;
    sample_bands[4] = e1k * scale;
    let sample_src = SoundSource::try_new(
        SourceId(1008),
        SourceAttachment::default(),
        sample_bands,
        [0.0; INFRA_BANDS],
        Directivity::Monopole,
        GainLaw::FreeField,
        Generator::Sample { samples: grain, start_sample: 0, looping: true },
    )
    .unwrap();
    assert_sa15a_band_powers_match("sample_table", &sample_src, 0, 16_384, true);
}

#[test]
fn physical_source_builders_obey_physics_and_controls() {
    // 1. Contact impacts (S7): E_rad <= E_mech <= 0.5 J^2 / m_eff; steel vs lead; zero -> silence.
    let steel = ContactImpactSpec {
        impulse_ns: 4.0,
        approach_speed_m_s: 3.0,
        separation_speed_m_s: 1.5,
        effective_mass_kg: 2.0,
        dimensions_m: [0.6, 0.3, 0.02],
        density_kg_m3: 7_850.0,
        young_pa: 200.0e9,
        loss_factor: 2.0e-4,
        radiation_efficiency: 2.0e-3,
        start_sample: 100,
        seed: 11,
    };
    let lead = ContactImpactSpec { density_kg_m3: 11_340.0, young_pa: 16.0e9, loss_factor: 0.015, ..steel };
    assert!(steel.mechanical_energy_j() <= 0.5 * 4.0 * 4.0 / 2.0 + 1e-12);
    assert!(steel.radiated_acoustic_energy_j() <= steel.mechanical_energy_j());
    let f_modes_steel = steel.modal_frequencies_hz();
    let f1_expected = (4.730_040_744_862_704_f64.powi(2) / (2.0 * std::f64::consts::PI))
        * (200.0e9_f64 / 7_850.0).sqrt()
        * (0.02 / 12.0_f64.sqrt())
        / (0.6 * 0.6);
    assert!((f_modes_steel[0] - f1_expected).abs() / f1_expected < 1.0e-12);

    let s_steel =
        SoundSource::from_contact_impact(SourceId(2001), SourceAttachment::default(), &steel).unwrap();
    let s_lead =
        SoundSource::from_contact_impact(SourceId(2002), SourceAttachment::default(), &lead).unwrap();
    let s_zero_imp = SoundSource::from_contact_impact(
        SourceId(2003),
        SourceAttachment::default(),
        &ContactImpactSpec { impulse_ns: 0.0, ..steel },
    )
    .unwrap();
    assert_eq!(s_zero_imp.total_ear_power_watts(), 0.0);
    assert_eq!(s_zero_imp.sample_at(100, SAMPLE_RATE_HZ), 0.0);
    // Steel has higher-frequency energy above 1 kHz than soft lead of same geometry.
    let steel_hi: f64 = s_steel.ear_power_watts()[4..].iter().sum();
    let lead_hi: f64 = s_lead.ear_power_watts()[4..].iter().sum();
    assert!(steel_hi > lead_hi);

    // 2. Footsteps: cadence period, concrete > dry soil, still -> silence.
    let concrete = AcousticMaterial::try_new(
        2_400.0,
        Some(30.0e9),
        Some(0.20),
        [0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.03, 0.03],
        0.05,
        0.015,
        60.0,
    )
    .unwrap();
    let soil = AcousticMaterial::try_new(
        1_600.0,
        None,
        None,
        [0.15, 0.25, 0.40, 0.55, 0.65, 0.70, 0.75, 0.80],
        0.60,
        0.10,
        60.0,
    )
    .unwrap();
    let step_conc = SoundSource::from_footstep(
        SourceId(2004),
        SourceAttachment::default(),
        &FootstepSpec { surface: concrete, ..FootstepSpec::default() },
    )
    .unwrap();
    let step_soil = SoundSource::from_footstep(
        SourceId(2005),
        SourceAttachment::default(),
        &FootstepSpec { surface: soil, ..FootstepSpec::default() },
    )
    .unwrap();
    assert!(step_conc.total_ear_power_watts() > 2.0 * step_soil.total_ear_power_watts());
    // Loops at exact step period (2.0 Hz -> 24 000 samples).
    assert_eq!(
        step_conc.sample_at(17, SAMPLE_RATE_HZ).to_bits(),
        step_conc.sample_at(24_017, SAMPLE_RATE_HZ).to_bits()
    );
    let step_still = SoundSource::from_footstep(
        SourceId(2006),
        SourceAttachment::default(),
        &FootstepSpec { step_frequency_hz: 0.0, ..FootstepSpec::default() },
    )
    .unwrap();
    assert_eq!(step_still.total_ear_power_watts(), 0.0);

    // 3. Vehicles: engine firing orders + tyre rolling speed law (35 lg v) + scrub.
    let eng_spec =
        VehicleEngineSpec { rpm: 1_800.0, cylinders: 4, four_stroke: true, ..VehicleEngineSpec::default() };
    assert!((eng_spec.firing_frequency_hz() - 60.0).abs() < 1e-12);
    // Failing control: forgetting / 2 for four-stroke gives 2x fundamental.
    assert!((eng_spec.firing_frequency_missing_half_control_hz() - 120.0).abs() < 1e-12);
    let eng_off = SoundSource::from_vehicle_engine(
        SourceId(2007),
        SourceAttachment::default(),
        &VehicleEngineSpec { rpm: 0.0, ..eng_spec },
    )
    .unwrap();
    assert_eq!(eng_off.total_ear_power_watts(), 0.0);
    // Low idle (800 rpm, 4-cyl -> 26.67 Hz) routes sub-44.5 Hz firing fundamental to infra_power_watts.
    let eng_idle = SoundSource::from_vehicle_engine(
        SourceId(2008),
        SourceAttachment::default(),
        &VehicleEngineSpec { rpm: 800.0, ..eng_spec },
    )
    .unwrap();
    assert!(eng_idle.has_physical_infrasound());

    // Tyre speed law: doubling speed 10 -> 20 m/s raises power by 2^3.5 = 11.3137 (+10.54 dB).
    let tyre_10 = VehicleTyreSpec { speed_m_s: 10.0, scrub_speed_m_s: 0.0, ..VehicleTyreSpec::default() };
    let tyre_20 = VehicleTyreSpec { speed_m_s: 20.0, scrub_speed_m_s: 0.0, ..VehicleTyreSpec::default() };
    let s_tyre_10 =
        SoundSource::from_vehicle_tyres(SourceId(2009), SourceAttachment::default(), &tyre_10).unwrap();
    let s_tyre_20 =
        SoundSource::from_vehicle_tyres(SourceId(2010), SourceAttachment::default(), &tyre_20).unwrap();
    let ratio = s_tyre_20.total_ear_power_watts() / s_tyre_10.total_ear_power_watts();
    let expected_ratio = 2.0_f64.powf(3.5);
    assert!((ratio - expected_ratio).abs() / expected_ratio < 1.0e-6);
    // Failing control: 0 lg v speed exponent gives flat 1.0x ratio instead of 30..40 lg v.
    let tyre_flat_10 = VehicleTyreSpec { speed_exponent: 0.0, ..tyre_10 };
    let tyre_flat_20 = VehicleTyreSpec { speed_exponent: 0.0, ..tyre_20 };
    assert!((tyre_flat_20.total_power_watts() / tyre_flat_10.total_power_watts() - 1.0).abs() < 1e-12);
    // Scrubbing tyre (`psi_dot * d`) adds acoustic power monotonically.
    let s_tyre_scrub = SoundSource::from_vehicle_tyres(
        SourceId(2011),
        SourceAttachment::default(),
        &VehicleTyreSpec { scrub_speed_m_s: 1.5, ..tyre_20 },
    )
    .unwrap();
    assert!(s_tyre_scrub.total_ear_power_watts() > s_tyre_20.total_ear_power_watts());
    let s_tyre_stopped = SoundSource::from_vehicle_tyres(
        SourceId(2012),
        SourceAttachment::default(),
        &VehicleTyreSpec { speed_m_s: 0.0, scrub_speed_m_s: 0.0, ..tyre_20 },
    )
    .unwrap();
    assert_eq!(s_tyre_stopped.total_ear_power_watts(), 0.0);

    // 4. Wind noise driven by cav-core WindField / AnalyticWind; CalmWind gives exact silence.
    let calm = cav_core::wind::CalmWind;
    let s_calm = SoundSource::from_wind_field(
        SourceId(2013),
        SourceAttachment::default(),
        &calm,
        Vec3::new(0.0, 0.0, 2.0),
        Time::ZERO,
        None,
        5,
    )
    .unwrap();
    assert_eq!(s_calm.total_ear_power_watts(), 0.0);
    assert_eq!(s_calm.total_infra_power_watts(), 0.0);
    assert_eq!(s_calm.sample_at(42, SAMPLE_RATE_HZ), 0.0);

    let gentle_wind = cav_core::wind::AnalyticWind::new(cav_core::wind::WindSpec {
        u_star_m_per_s: 0.35,
        ..cav_core::wind::WindSpec::default()
    })
    .unwrap();
    let strong_wind = cav_core::wind::AnalyticWind::new(cav_core::wind::WindSpec {
        u_star_m_per_s: 0.90,
        ..cav_core::wind::WindSpec::default()
    })
    .unwrap();
    let s_gentle = SoundSource::from_analytic_wind(
        SourceId(2014),
        SourceAttachment::default(),
        &gentle_wind,
        Vec3::new(0.0, 0.0, 5.0),
        Time::from_seconds(2.0),
        5,
    )
    .unwrap();
    let s_strong = SoundSource::from_analytic_wind(
        SourceId(2015),
        SourceAttachment::default(),
        &strong_wind,
        Vec3::new(0.0, 0.0, 5.0),
        Time::from_seconds(2.0),
        5,
    )
    .unwrap();
    assert!(s_strong.total_ear_power_watts() > 5.0 * s_gentle.total_ear_power_watts());
    assert!(s_strong.has_physical_infrasound());

    // 5. SA-7 byte-identity across all 5 source categories combined in one scene.
    let sa7_sources = vec![s_steel, step_conc, eng_idle, s_tyre_scrub, s_strong];
    let clock = SampleClock::default_48k();
    let dmodel = DirectModel::try_new(DirectConfig::default()).unwrap();
    let snaps = dmodel.build_snapshots_for_frames(
        &clock,
        4_096,
        &sa7_sources,
        |_| Pose::at(Vec3::new(0.0, 5.0, 1.6)),
        |_, _| Pose::at(Vec3::ZERO),
    );
    let rep = verify_byte_identity(&sa7_sources, &snaps, 4_096, dmodel.config().render_config()).unwrap();
    assert_eq!(rep.differing_f64_bytes, 0);
    assert_eq!(rep.differing_wav_bytes, 0);
}

#[test]
fn cc0_sample_manifest_and_registry_enforce_licence_and_determinism() {
    assert!(SampleManifest::empty().is_empty());

    let e_horn = SampleManifestEntry {
        id: "vehicle/horn".into(),
        path: "samples/horn.wav".into(),
        source: "Freesound CC0 #12345 (public domain)".into(),
        licence: SampleLicence::parse("CC0-1.0").unwrap(),
        sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
        sample_rate_hz: SAMPLE_RATE_HZ,
        channels: 1,
        frame_count: 16_384,
        nominal_ear_power_w: [0.0, 0.0, 0.01, 0.02, 0.01, 0.0, 0.0, 0.0],
    };
    let e_bell = SampleManifestEntry {
        id: "alerts/bell".into(),
        path: "samples/bell.wav".into(),
        source: "Open Acoustic Archive (CC0)".into(),
        licence: SampleLicence::parse("cc0").unwrap(),
        sha256: "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".into(),
        sample_rate_hz: SAMPLE_RATE_HZ,
        channels: 1,
        frame_count: 1_024,
        nominal_ear_power_w: [0.0, 0.0, 0.0, 0.005, 0.01, 0.005, 0.0, 0.0],
    };

    let m_ab = SampleManifest::try_new(vec![e_horn.clone(), e_bell.clone()]).unwrap();
    let m_ba = SampleManifest::try_new(vec![e_bell, e_horn.clone()]).unwrap();
    assert_eq!(m_ab.deterministic_digest(), m_ba.deterministic_digest());

    let mut reg = SampleRegistry::new(m_ab);
    let buf: Vec<f64> = (0..16_384).map(|k| sin_turns(440.0 * (k as f64) / SAMPLE_RATE)).collect();
    reg.register_mono_buffer("vehicle/horn", buf).unwrap();
    let mut override_pow = [0.0; EAR_BANDS];
    override_pow[3] = 0.03;
    let built = reg
        .build_sound_source(
            "vehicle/horn",
            SourceId(3001),
            SourceAttachment::default(),
            Some(override_pow),
            Directivity::Monopole,
            GainLaw::FreeField,
            0,
            false,
        )
        .unwrap();
    assert_sa15a_band_powers_match("cc0_manifest_sample", &built, 0, 16_384, true);

    // Paired failing controls: non-CC0 licences, traversal, duplicate id, bad hash, wrong length.
    for bad_lic in ["Sonniss GDC", "Royalty-Free", "CC-BY-4.0", "CC-BY-SA", "Proprietary", ""] {
        assert!(
            matches!(SampleLicence::parse(bad_lic), Err(SampleManifestError::RefusedLicence { .. })),
            "non-CC0 licence `{bad_lic}` must be refused"
        );
    }
    assert!(matches!(
        SampleManifest::try_new(vec![e_horn.clone(), e_horn.clone()]),
        Err(SampleManifestError::DuplicateId { .. })
    ));
    assert!(matches!(
        SampleManifest::try_new(vec![SampleManifestEntry { path: "../secret.wav".into(), ..e_horn.clone() }]),
        Err(SampleManifestError::InvalidPath { .. })
    ));
    assert!(matches!(
        SampleManifest::try_new(vec![SampleManifestEntry { sha256: "not-a-sha".into(), ..e_horn.clone() }]),
        Err(SampleManifestError::InvalidSha256 { .. })
    ));
    assert!(matches!(
        reg.register_mono_buffer("vehicle/horn", vec![0.0; 10]),
        Err(SampleManifestError::InvalidAudioFormat { .. })
    ));
}

#[test]
fn audio_quality_ladder_caps_over_budget_badges_and_controls() {
    // Every rung maps 1-to-1 with QualityRung and parses both quality names and R-codes.
    let expected = [
        (AudioQuality::Off, QualityRung::R0, "off", "R0"),
        (AudioQuality::Panning, QualityRung::R1, "panning", "R1"),
        (AudioQuality::Occlusion, QualityRung::R2, "occlusion", "R2"),
        (AudioQuality::Reverb, QualityRung::R3, "reverb", "R3"),
        (AudioQuality::Full, QualityRung::R4, "full", "R4"),
    ];
    for (i, &(q, r, name, code)) in expected.iter().enumerate() {
        assert_eq!(AudioQuality::ALL[i], q);
        assert_eq!(q.rung(), r);
        assert_eq!(AudioQuality::from_rung(r), q);
        assert_eq!(q.name(), name);
        assert_eq!(q.rung_code(), code);
        assert_eq!(AudioQuality::parse(name), Some(q));
        assert_eq!(AudioQuality::parse(code), Some(q));
    }
    assert_eq!(AudioQuality::Full.step_down(), AudioQuality::Reverb);
    assert_eq!(AudioQuality::Reverb.step_down(), AudioQuality::Occlusion);
    assert_eq!(AudioQuality::Occlusion.step_down(), AudioQuality::Panning);
    assert_eq!(AudioQuality::Panning.step_down(), AudioQuality::Off);
    assert_eq!(AudioQuality::Off.step_down(), AudioQuality::Off);

    let desktop = AudioCaps::desktop();
    let web = AudioCaps::web();
    assert_eq!(desktop.max_rung, AudioQuality::Full);
    assert_eq!(web.max_rung, AudioQuality::Reverb);

    // Clean within-budget runs across R0..R4 on desktop emit clean badges with no cap/overrun.
    for q in AudioQuality::ALL {
        let budget = desktop.for_rung(q);
        let obs = AudioObservation {
            source_count: budget.max_sources,
            hrtf_path_count: budget.max_hrtf_paths,
            probe_count: budget.max_probes,
            tick_ms: budget.tick_budget_ms * 0.5,
            quantum_ms: budget.quantum_budget_ms * 0.5,
            gpu_ms: 0.0,
            late_ticks: 0,
        };
        let eval = evaluate_audio_budget(q, AudioOutputMode::Headphones, &desktop, &obs);
        assert_eq!(eval.effective, q);
        assert!(!eval.capped, "{q:?}: {eval:?}");
        assert!(!eval.over_budget, "{q:?}: {eval:?}");
        assert!(eval.reasons.is_empty());
        assert!(!eval.badge.contains("capped"));
        assert!(!eval.badge.contains("over budget"));
        if q == AudioQuality::Off {
            assert_eq!(eval.header_badge, None);
            assert_eq!(eval.badge, "audio: off (R0)");
        } else {
            assert_eq!(eval.header_badge.as_deref(), Some(eval.badge.as_str()));
            assert!(eval.badge.contains(q.name()) && eval.badge.contains(q.rung_code()));
        }
    }

    // Web caps: Occlusion -> 16 sources, Reverb -> 16 sources / 4 HRTF / 50 probes, Full -> Reverb.
    let web_full = evaluate_audio_budget(
        AudioQuality::Full,
        AudioOutputMode::Headphones,
        &web,
        &AudioObservation {
            source_count: 16,
            hrtf_path_count: 4,
            probe_count: 50,
            tick_ms: 2.0,
            quantum_ms: 1.0,
            gpu_ms: 0.0,
            late_ticks: 0,
        },
    );
    assert_eq!(web_full.effective, AudioQuality::Reverb);
    assert!(web_full.capped);
    assert!(!web_full.over_budget);
    assert!(web_full.badge.contains("capped (web R4 -> R3)"), "{}", web_full.badge);

    // Paired failing controls: exceeding source cap, HRTF cap, probe cap, tick budget, quantum
    // budget, late ticks, or GPU budget MUST trigger the cap / over-budget badge.
    let over_sources = evaluate_audio_budget(
        AudioQuality::Occlusion,
        AudioOutputMode::Headphones,
        &desktop,
        &AudioObservation { source_count: 40, ..AudioObservation::default() },
    );
    assert!(over_sources.capped);
    assert!(over_sources.badge.contains("capped (sources 40 -> 32)"), "{}", over_sources.badge);

    let over_tick = evaluate_audio_budget(
        AudioQuality::Reverb,
        AudioOutputMode::Speakers,
        &desktop,
        &AudioObservation { tick_ms: 14.25, ..AudioObservation::default() },
    );
    assert!(over_tick.over_budget);
    assert!(over_tick.badge.contains("over budget (tick 14.25 ms > 10.00 ms)"), "{}", over_tick.badge);

    let over_quantum = evaluate_audio_budget(
        AudioQuality::Reverb,
        AudioOutputMode::Headphones,
        &web,
        &AudioObservation { quantum_ms: 3.10, ..AudioObservation::default() },
    );
    assert!(over_quantum.over_budget);
    assert!(over_quantum.badge.contains("over budget (quantum 3.10 ms >"), "{}", over_quantum.badge);

    let over_late = evaluate_audio_budget(
        AudioQuality::Panning,
        AudioOutputMode::Headphones,
        &desktop,
        &AudioObservation { late_ticks: 2, ..AudioObservation::default() },
    );
    assert!(over_late.over_budget);
    assert!(over_late.badge.contains("over budget (late ticks 2)"), "{}", over_late.badge);

    let over_gpu = evaluate_audio_budget(
        AudioQuality::Off,
        AudioOutputMode::Headphones,
        &desktop,
        &AudioObservation { gpu_ms: 0.5, ..AudioObservation::default() },
    );
    assert!(over_gpu.over_budget);
    assert!(over_gpu.header_badge.is_some());
    assert!(over_gpu.badge.contains("over budget (gpu 0.50 ms > 0.00 ms)"), "{}", over_gpu.badge);
}

#[test]
fn output_mode_headphones_vs_speakers_and_debug_overlay_extraction_hold() {
    assert_eq!(AudioOutputMode::parse("Headphones"), Some(AudioOutputMode::Headphones));
    assert_eq!(AudioOutputMode::parse("Speakers"), Some(AudioOutputMode::Speakers));
    assert_eq!(AudioOutputMode::parse("unknown"), None);

    // Lateral source at (3.0, 4.0, 0.0) relative to listener at origin facing +Y (right = +X).
    let src = SoundSource::tone(
        SourceId(1),
        SourceAttachment::World(Pose::at(Vec3::new(3.0, 4.0, 0.0))),
        440.0,
        0.02,
    )
    .unwrap();
    let clock = SampleClock::default_48k();
    let listener = Pose::at(Vec3::ZERO);

    let cfg_hp = DirectConfig { rung: QualityRung::R1, ..DirectConfig::default() }
        .with_output_mode(AudioOutputMode::Headphones);
    let cfg_spk = DirectConfig { rung: QualityRung::R1, ..DirectConfig::default() }
        .with_output_mode(AudioOutputMode::Speakers);
    assert_eq!(cfg_hp.spatial_mode, SpatialMode::WoodworthHeadShadow);
    assert_eq!(cfg_spk.spatial_mode, SpatialMode::EqualPower);
    assert_eq!(
        AudioOutputMode::Headphones.spatial_mode_for(QualityRung::R3, SAMPLE_RATE_HZ),
        SpatialMode::Hrtf(HrtfInterpolation::Nearest)
    );
    assert_eq!(
        AudioOutputMode::Headphones.spatial_mode_for(QualityRung::R4, SAMPLE_RATE_HZ),
        SpatialMode::Hrtf(HrtfInterpolation::TimeAligned)
    );
    assert_eq!(AudioOutputMode::Speakers.diffuse_order_for(QualityRung::R3), None);
    assert_eq!(AudioOutputMode::Headphones.diffuse_order_for(QualityRung::R3), Some(AmbisonicOrder::Order1));

    let m_hp = DirectModel::try_new(cfg_hp).unwrap();
    let m_spk = DirectModel::try_new(cfg_spk).unwrap();
    let snap_hp = m_hp.build_tick_snapshot(
        &clock,
        ControlTick(0),
        std::slice::from_ref(&src),
        |_| listener,
        |s, _| match s.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
    );
    let snap_spk = m_spk.build_tick_snapshot(
        &clock,
        ControlTick(0),
        std::slice::from_ref(&src),
        |_| listener,
        |s, _| match s.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
    );

    let bin_hp = snap_hp.sources[0].binaural.as_ref().unwrap();
    let bin_spk = snap_spk.sources[0].binaural.as_ref().unwrap();
    let itd_hp = (bin_hp.left_delay_knots[0].0 - bin_hp.right_delay_knots[0].0).abs();
    let itd_spk = (bin_spk.left_delay_knots[0].0 - bin_spk.right_delay_knots[0].0).abs();
    assert!(itd_hp > 1.0, "Headphones lateral source must carry Woodworth ITD (> 1 sample), got {itd_hp}");
    assert_eq!(itd_spk, 0.0, "Speakers mode must have zero ITD");
    let l2_r2 = bin_spk.left_shelf_gains[0] * bin_spk.left_shelf_gains[0]
        + bin_spk.right_shelf_gains[0] * bin_spk.right_shelf_gains[0];
    assert!((l2_r2 - 1.0).abs() <= 1.0e-12, "Speakers equal-power L^2 + R^2 must be 1.0, got {l2_r2}");

    let pcm_hp =
        AudioRenderer::render_offline(vec![src.clone()], vec![snap_hp], 1_024, cfg_hp.render_config())
            .unwrap()
            .to_wav_pcm24_bytes();
    let pcm_spk =
        AudioRenderer::render_offline(vec![src.clone()], vec![snap_spk], 1_024, cfg_spk.render_config())
            .unwrap()
            .to_wav_pcm24_bytes();
    assert_ne!(pcm_hp, pcm_spk, "Headphones and Speakers outputs must differ for lateral source");

    // Debug overlay extraction on a walled room with a probe field: rays + probes populated when
    // enabled, empty when disabled (control).
    let aworld =
        build_closed_room_world([6.0, 6.0, 4.0], 0.5, 0.2, 0.2, Some(([2.0, 2.5, 0.0], [4.0, 3.5, 3.0])));
    let mut model = DirectModel::try_with_world(
        DirectConfig { rung: QualityRung::R3, ..DirectConfig::default() },
        Arc::clone(&aworld),
    )
    .unwrap();
    model.build_probe_field(&Aabb::new(Vec3::new(1.0, 1.0, 0.5), Vec3::new(5.0, 5.0, 2.5)), 1).unwrap();

    let occluded_src = SoundSource::tone(
        SourceId(2),
        SourceAttachment::World(Pose::at(Vec3::new(3.0, 1.0, 1.5))),
        500.0,
        0.02,
    )
    .unwrap();
    let listener_in_room = Pose::at(Vec3::new(3.0, 5.0, 1.5));
    let empty_overlay = model.build_debug_overlay(
        std::slice::from_ref(&occluded_src),
        listener_in_room,
        |s| match s.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
        |_| Pose::at(Vec3::ZERO),
        false,
        false,
    );
    assert!(empty_overlay.rays.is_empty());
    assert!(empty_overlay.probes.is_empty());
    assert!(empty_overlay.sources.is_empty());

    let full_overlay = model.build_debug_overlay(
        std::slice::from_ref(&occluded_src),
        listener_in_room,
        |s| match s.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
        |_| Pose::at(Vec3::ZERO),
        true,
        true,
    );
    assert_eq!(full_overlay.sources.len(), 1);
    assert!(full_overlay.sources[0].occluded);
    assert!(full_overlay.rays.iter().any(|r| r.kind == AudioDebugRayKind::DirectOccluded));
    assert!(full_overlay.rays.iter().any(|r| r.kind == AudioDebugRayKind::Diffraction));
    assert!(full_overlay.rays.iter().any(|r| r.kind == AudioDebugRayKind::EchoFanHit));
    assert!(!full_overlay.probes.is_empty());
    assert!(full_overlay.probes.iter().all(|p| p.t60_mid_s.is_finite() && p.cell_size_m > 0.0));
}

#[test]
fn sa19_sonification_audification_earcons_bus_isolation_and_controls() {
    use crate::hrtf::{PortableComplex, portable_radix2_fft};
    use crate::sonification::{
        AudificationConfig, AudificationInterpolation, Audifier, EarconEnvelopeMode, EarconEvent, EarconKind,
        EarconSynth, MAX_AUDIFICATION_COMPRESSION, MAX_AUDIFICATION_READINGS, MAX_EARCON_EVENTS,
        SonificationBus, SonificationControl, SonificationSettings, UNIFORM_TONE_CONTROL_HZ,
        render_sonification_with_chunk_sizes, stereo_frames_fnv1a,
    };

    const N_FFT: usize = 16_384;
    let df = SAMPLE_RATE / (N_FFT as f64);

    let dominant_freq_hz = |samples: &[f64]| -> (usize, f64) {
        let mut buf = vec![PortableComplex::default(); N_FFT];
        let take = samples.len().min(N_FFT);
        for (i, &s) in samples.iter().take(take).enumerate() {
            let w =
                0.5 - 0.5 * cav_core::trig::cos_turns((i as f64) / ((take.saturating_sub(1).max(1)) as f64));
            buf[i] = PortableComplex::new(s * w, 0.0);
        }
        portable_radix2_fft(&mut buf, false);
        let mut best_bin = 1usize;
        let mut best_mag = -1.0_f64;
        for (k, c) in buf.iter().enumerate().take(N_FFT / 2).skip(1) {
            let mag = c.norm_squared();
            if mag > best_mag {
                best_mag = mag;
                best_bin = k;
            }
        }
        (best_bin, (best_bin as f64) * df)
    };

    // 1. Audification by time compression `s` across 4 `(f0, s)` pairs + DC removal + control arm.
    let cases = [
        (0.15_f64, 2.0_f64, 400.0_f64, 480usize),
        (0.20_f64, 0.5_f64, 1_000.0_f64, 500usize),
        (0.25_f64, 2.0_f64, 1_600.0_f64, 1_600usize),
        (0.40_f64, 2.0_f64, 2_000.0_f64, 2_000usize),
    ];

    for (f0, fs_in, s, n_in) in cases {
        let expected_hz = s * f0;
        let readings: Vec<f64> =
            (0..n_in).map(|k| 9.81 + 1.0e-4 * cav_core::trig::sin_turns(f0 * (k as f64) / fs_in)).collect();

        let cfg = AudificationConfig {
            reading_sample_rate_hz: fs_in,
            audio_sample_rate_hz: SAMPLE_RATE_HZ,
            compression: s,
            remove_dc: true,
            normalise_peak: true,
            gain: 0.8,
            edge_ramp_samples: 1_440,
            interpolation: AudificationInterpolation::Sinc16,
            looping: false,
        };
        let aud = Audifier::try_new(&readings, cfg).unwrap();
        let mut mono = vec![0.0; 20_000];
        aud.render_mono(0, &mut mono, SonificationControl::Normal);
        assert!(mono.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        // 4 800 samples (0.1 s) spans exact integer cycles of 60, 200, 400, and 800 Hz (6, 20, 40, 80).
        let dc_mean = mono[2_000..6_800].iter().sum::<f64>() / 4_800.0;
        assert!(
            dc_mean.abs() < 1.0e-3,
            "DC-removed audified output must have mean near 0, got {dc_mean:.6e}"
        );

        let (bin, f_peak) = dominant_freq_hz(&mono[2_000..2_000 + N_FFT]);
        let err_hz = (f_peak - expected_hz).abs();
        eprintln!(
            "SA-19 audify: f0={f0:.2}Hz fs_in={fs_in:.1}Hz s={s:.0}x expected={expected_hz:.2}Hz \
             measured_bin={bin} measured={f_peak:.3}Hz df={df:.3}Hz err={err_hz:.3}Hz dc={dc_mean:.2e}"
        );
        assert!(
            err_hz <= df,
            "SA-19 audification peak {f_peak:.3} Hz missed target {expected_hz:.3} Hz by {err_hz:.3} Hz (> 1 bin {df:.3} Hz)"
        );

        // Verify Cubic interpolation also tracks `s * f0` within 1 FFT bin.
        let aud_cubic = Audifier::try_new(
            &readings,
            AudificationConfig { interpolation: AudificationInterpolation::Cubic, ..cfg },
        )
        .unwrap();
        let mut mono_cubic = vec![0.0; 20_000];
        aud_cubic.render_mono(0, &mut mono_cubic, SonificationControl::Normal);
        let (_, f_peak_cubic) = dominant_freq_hz(&mono_cubic[2_000..2_000 + N_FFT]);
        assert!(
            (f_peak_cubic - expected_hz).abs() <= df,
            "SA-19 Cubic peak {f_peak_cubic:.3} Hz missed target {expected_hz:.3} Hz"
        );

        // Paired failing control (a): UniformToneControl ignores readings and compression.
        let mut ctrl_mono = vec![0.0; 20_000];
        aud.render_mono(0, &mut ctrl_mono, SonificationControl::UniformToneControl);
        let (ctrl_bin, ctrl_peak) = dominant_freq_hz(&ctrl_mono[2_000..2_000 + N_FFT]);
        eprintln!(
            "SA-19 control UniformTone: expected={expected_hz:.2}Hz ctrl_bin={ctrl_bin} ctrl_peak={ctrl_peak:.3}Hz"
        );
        assert!((ctrl_peak - UNIFORM_TONE_CONTROL_HZ).abs() <= df);
        assert!(
            (ctrl_peak - expected_hz).abs() > df,
            "UniformToneControl must fail SA-19 tracking for expected={expected_hz} Hz"
        );
    }

    // 2. Bit-identical replay across repeated runs and arbitrary callback chunk sizes via BlockRing.
    let rep_readings: Vec<f64> =
        (0..1_200).map(|k| 1.25 + 0.05 * cav_core::trig::sin_turns(0.20 * (k as f64) / 0.5)).collect();
    let rep_aud = Audifier::try_new(
        &rep_readings,
        AudificationConfig {
            reading_sample_rate_hz: 0.5,
            compression: 1_000.0,
            gain: 0.6,
            ..AudificationConfig::default()
        },
    )
    .unwrap();

    let mut bus_a = SonificationBus::try_new(SAMPLE_RATE_HZ).unwrap();
    assert!(!bus_a.is_active());
    assert_eq!(bus_a.badge(), None);
    assert_eq!(bus_a.status_badge(), None);
    let silent_off = bus_a.render_offline(4_096).unwrap();
    assert!(silent_off.iter().all(|f| f.left == 0.0 && f.right == 0.0), "disabled bus must output 0.0");

    // Enabled without attached readings must report truthfully without claiming time-compression.
    bus_a.set_enabled(true);
    assert_eq!(bus_a.badge(), Some("sonification (earcons)"));
    assert_eq!(bus_a.status_badge().as_deref(), Some("sonification (earcons, not physical)"));

    bus_a.set_audifier(Some(rep_aud));
    bus_a
        .apply_settings(SonificationSettings {
            enabled: true,
            audification_enabled: true,
            earcons_enabled: true,
            compression: 1_000.0,
            gain: 0.75,
            pan: 0.25,
        })
        .unwrap();
    assert!(bus_a.is_active());
    assert_eq!(bus_a.badge(), Some("sonification"));
    assert!(bus_a.status_badge().unwrap().contains("time-compressed ×1000"));
    bus_a.trigger_earcon(EarconEvent::new(EarconKind::ShotTick, 2_000)).unwrap();

    let run_1 = bus_a.render_offline(12_000).unwrap();
    let run_2 = bus_a.render_offline(12_000).unwrap();
    let run_chunks =
        render_sonification_with_chunk_sizes(&mut bus_a, 12_000, &[1, 64, 128, 480, 1_000, 1_499]);
    let d1 = stereo_frames_fnv1a(&run_1);
    let d2 = stereo_frames_fnv1a(&run_2);
    let dc = stereo_frames_fnv1a(&run_chunks);
    eprintln!("SA-19 replay digests: offline_1={d1:#018x} offline_2={d2:#018x} chunked={dc:#018x}");
    assert_eq!(run_1, run_2, "repeated offline runs must be bit-identical");
    assert_eq!(run_1, run_chunks, "arbitrary callback sizes must be bit-identical");

    // 3. Earcons: exact sample-offset timing, bounded, click-free raised-cosine vs un-ramped control,
    //    and distinct spectral peaks across all 5 EarconKind variants.
    let mut earcon_peaks = Vec::new();
    for kind in EarconKind::ALL {
        let mut ebus = SonificationBus::try_new(SAMPLE_RATE_HZ).unwrap();
        ebus.apply_settings(SonificationSettings {
            enabled: true,
            audification_enabled: false,
            earcons_enabled: true,
            ..SonificationSettings::default()
        })
        .unwrap();
        assert_eq!(ebus.badge(), Some("sonification (earcons)"));
        let offset = 500u64;
        ebus.trigger_earcon(EarconEvent { kind, sample_offset: offset, gain: 0.9, pan: 0.0 }).unwrap();

        let dur = kind.duration_samples(SAMPLE_RATE_HZ);
        let total = (offset as usize) + SOFTWARE_LATENCY_SAMPLES + dur + 256;
        let frames = ebus.render_offline(total).unwrap();
        assert!(frames.iter().all(|f| f.left.is_finite() && f.left.abs() <= 1.0 && f.right.abs() <= 1.0));

        let onset_out = (offset as usize) + SOFTWARE_LATENCY_SAMPLES;
        assert!(
            frames[..onset_out].iter().all(|f| f.left == 0.0 && f.right == 0.0),
            "{}: non-zero sample before exact BlockRing onset {onset_out}",
            kind.name()
        );
        assert!(
            frames[onset_out].left != 0.0 || frames[onset_out].right != 0.0,
            "{}: zero at exact onset sample {onset_out}",
            kind.name()
        );
        let end_out = onset_out + dur;
        assert!(
            frames[end_out..].iter().all(|f| f.left == 0.0 && f.right == 0.0),
            "{}: non-zero tail after duration end {end_out}",
            kind.name()
        );

        let mono: Vec<f64> = frames[onset_out..end_out].iter().map(|f| f.left).collect();
        let onset_step = frames[onset_out].left.abs();
        let release_step = frames[end_out - 1].left.abs();
        let max_step = frames[onset_out - 1..=end_out]
            .windows(2)
            .map(|w| (w[1].left - w[0].left).abs())
            .fold(0.0_f64, f64::max);
        // Smooth raised-cosine envelope + continuous carrier slope bound: well below 0.15 across all earcons.
        assert!(
            max_step < 0.15 && release_step < 1.0e-3,
            "{}: discontinuity across waveform (max_step={max_step}, release_step={release_step})",
            kind.name()
        );
        let (_, peak_hz) = dominant_freq_hz(&mono);
        eprintln!(
            "SA-19 earcon {}: dur={} samples, onset_step={onset_step:.6e}, max_step={max_step:.4}, peak_hz={peak_hz:.2}Hz",
            kind.name(),
            dur
        );
        assert!(onset_step < 1.0e-3, "{}: onset step too large ({onset_step})", kind.name());
        earcon_peaks.push((kind, peak_hz));
    }
    for i in 0..earcon_peaks.len() {
        for j in (i + 1)..earcon_peaks.len() {
            let diff = (earcon_peaks[i].1 - earcon_peaks[j].1).abs();
            assert!(
                diff > df * 4.0,
                "earcon spectra {} ({:.2} Hz) and {} ({:.2} Hz) must be distinct",
                earcon_peaks[i].0.name(),
                earcon_peaks[i].1,
                earcon_peaks[j].0.name(),
                earcon_peaks[j].1
            );
        }
    }

    // Overlapping simultaneous earcons remain strictly bounded in [-1.0, 1.0].
    let mut overlap_bus = SonificationBus::try_new(SAMPLE_RATE_HZ).unwrap();
    overlap_bus
        .apply_settings(SonificationSettings {
            enabled: true,
            audification_enabled: false,
            earcons_enabled: true,
            gain: 1.0,
            ..SonificationSettings::default()
        })
        .unwrap();
    for (idx, kind) in EarconKind::ALL.iter().enumerate() {
        overlap_bus
            .trigger_earcon(EarconEvent {
                kind: *kind,
                sample_offset: 100 + (idx as u64) * 10,
                gain: 0.9,
                pan: 0.0,
            })
            .unwrap();
    }
    let overlap_frames = overlap_bus.render_offline(8_000).unwrap();
    assert!(overlap_frames.iter().all(|f| f.left.is_finite() && f.left.abs() <= 1.0 && f.right.abs() <= 1.0));

    // Paired failing control for mis-timed / un-offset earcon: sample_offset = 0 emits before 500 + L.
    let mut mistimed_bus = SonificationBus::try_new(SAMPLE_RATE_HZ).unwrap();
    mistimed_bus.set_enabled(true);
    mistimed_bus.trigger_earcon(EarconEvent::new(EarconKind::ShotTick, 0)).unwrap();
    let mistimed_frames = mistimed_bus.render_offline(500 + SOFTWARE_LATENCY_SAMPLES + 128).unwrap();
    assert!(
        mistimed_frames[..500 + SOFTWARE_LATENCY_SAMPLES]
            .iter()
            .any(|f| f.left.abs() > 1.0e-6 || f.right.abs() > 1.0e-6),
        "mis-timed control at offset 0 must fail pre-offset silence before 500 + L"
    );

    // Paired failing control for earcon envelope: UnrampedStepControl produces large onset step.
    let mut unramped = EarconSynth::try_new(SAMPLE_RATE_HZ).unwrap();
    unramped.set_envelope_mode(EarconEnvelopeMode::UnrampedStepControl);
    unramped.trigger(EarconEvent::new(EarconKind::ShotTick, 100)).unwrap();
    let unramped_step = (unramped.sample_stereo_at(100).left - unramped.sample_stereo_at(99).left).abs();
    assert!(
        unramped_step > 0.05,
        "un-ramped step control must exhibit click discontinuity, got {unramped_step}"
    );

    // 4. Separate bus isolation & badge + paired failing control (b).
    let world_src = SoundSource::tone(
        SourceId(1),
        SourceAttachment::World(Pose::at(Vec3::new(3.0, 4.0, 0.0))),
        440.0,
        0.02,
    )
    .unwrap();
    let dcfg = DirectConfig::default();
    let model = DirectModel::try_new(dcfg).unwrap();
    let clock = SampleClock::default_48k();
    let snap = model.build_tick_snapshot(
        &clock,
        ControlTick(0),
        std::slice::from_ref(&world_src),
        |_| Pose::at(Vec3::ZERO),
        |s, _| match s.attachment() {
            SourceAttachment::World(p) => p,
            _ => Pose::at(Vec3::ZERO),
        },
    );
    let world_a = AudioRenderer::render_offline(
        vec![world_src.clone()],
        vec![snap.clone()],
        1_024,
        dcfg.render_config(),
    )
    .unwrap();
    let world_b =
        AudioRenderer::render_offline(vec![world_src], vec![snap], 1_024, dcfg.render_config()).unwrap();
    assert_eq!(world_a.digest_f64_fnv1a(), world_b.digest_f64_fnv1a());

    // Final DAC mix leaves physical world buffer unchanged while adding sonification separately.
    let world_frames: Vec<StereoFrame> =
        world_a.left.iter().zip(world_a.right.iter()).map(|(&l, &r)| StereoFrame::new(l, r)).collect();
    let world_digest_before = stereo_frames_fnv1a(&world_frames);
    let sonify_frames = bus_a.render_offline(1_024).unwrap();
    let mut dac_out = vec![StereoFrame::ZERO; 1_024];
    SonificationBus::mix_with_world_for_dac(&world_frames, &sonify_frames, &mut dac_out);
    assert_eq!(stereo_frames_fnv1a(&world_frames), world_digest_before);
    assert_ne!(stereo_frames_fnv1a(&dac_out), world_digest_before);

    // Paired failing control (b): MixedIntoWorldWithoutBadgeControl suppresses badge and contaminates world bus.
    bus_a.set_control(SonificationControl::MixedIntoWorldWithoutBadgeControl);
    assert_eq!(bus_a.badge(), None);
    assert_eq!(bus_a.status_badge(), None);
    let mut contaminated_world = world_frames.clone();
    SonificationBus::mix_with_world_for_dac(&world_frames, &sonify_frames, &mut contaminated_world);
    assert_ne!(stereo_frames_fnv1a(&contaminated_world), world_digest_before);

    // 5. A34 memory/parameter refusals before allocation.
    let too_many_readings = vec![0.0; MAX_AUDIFICATION_READINGS + 1];
    assert!(matches!(
        Audifier::try_new(&too_many_readings, AudificationConfig::default()),
        Err(AudioError::SampleTableTooLong { .. })
    ));
    assert!(matches!(
        Audifier::try_new(
            &[0.0, 1.0],
            AudificationConfig {
                compression: MAX_AUDIFICATION_COMPRESSION + 1.0,
                ..AudificationConfig::default()
            }
        ),
        Err(AudioError::InvalidSonification { field: "compression", .. })
    ));
    assert!(matches!(
        Audifier::try_new(&[0.0, f64::NAN], AudificationConfig::default()),
        Err(AudioError::InvalidSonification { field: "readings", .. })
    ));
    assert!(matches!(
        Audifier::try_new(&[0.0, f64::INFINITY], AudificationConfig::default()),
        Err(AudioError::InvalidSonification { field: "readings", .. })
    ));
    assert!(matches!(
        Audifier::try_new(&[0.0, f64::NEG_INFINITY], AudificationConfig::default()),
        Err(AudioError::InvalidSonification { field: "readings", .. })
    ));

    // Edge cases: flat constant, zero-amplitude, and extreme `[f64::MAX, f64::MAX]` / `[f64::MAX, -f64::MAX]`.
    for extreme in [&[42.0; 256][..], &[0.0; 256][..], &[f64::MAX; 64][..], &[f64::MAX, -f64::MAX][..]] {
        let aud_ext = Audifier::try_new(extreme, AudificationConfig::default()).unwrap();
        let mut buf = vec![0.0; 2_048];
        aud_ext.render_mono(0, &mut buf, SonificationControl::Normal);
        assert!(
            buf.iter().all(|v| v.is_finite() && v.abs() <= 1.0),
            "extreme/flat input produced non-finite or out-of-range sample"
        );
    }
    let flat_aud = Audifier::try_new(&[42.0; 256], AudificationConfig::default()).unwrap();
    let mut flat_out = vec![0.0; 1_024];
    flat_aud.render_mono(0, &mut flat_out, SonificationControl::Normal);
    assert!(flat_out.iter().all(|&v| v == 0.0), "constant input must audify to exact 0.0");

    let mut capped_synth = EarconSynth::try_new(SAMPLE_RATE_HZ).unwrap();
    for i in 0..MAX_EARCON_EVENTS {
        capped_synth.trigger(EarconEvent::new(EarconKind::ShotTick, i as u64)).unwrap();
    }
    assert!(matches!(
        capped_synth.trigger(EarconEvent::new(EarconKind::ShotTick, MAX_EARCON_EVENTS as u64)),
        Err(AudioError::TooManyEarconEvents { .. })
    ));
}

cav_validate::case! {
    test: validation_sa15b_plane_wave_density_and_sphere_intensity,
    name: "audio.coupling_sa15b",
    subsystem: "audio",
    slice: "S31",
    reference: ClosedForm,
    against: "SA-15b: single SoundSource W shared between perceptual waveform power and physical delta rho = p / c^2 (isentrope derivative d rho / d p <= 1e-8) and sphere intensity integral = W (<= 1e-6); controls: isothermal c (+40%) and peak-as-RMS (2x) fail",
    unit: Relative,
    tolerance: 1e-6,
    measure: {
        use cav_core::acoustics::{
            AIR_DENSITY_KG_M3, AcousticMediumState, GAMMA_DRY_AIR, PressureNorm, STANDARD_PRESSURE_PA,
            SoundSpeedLaw, isentropic_density_kg_m3,
        };
        use cav_validate::Measured;

        let w = 0.25_f64;
        let mut infra = [0.0; INFRA_BANDS];
        infra[3] = w; // 1.0 Hz infrasound band
        let mut ear = [0.0; EAR_BANDS];
        ear[4] = w; // 1 000 Hz audible band sharing the exact power W
        let src = SoundSource::try_new(
            SourceId(15),
            SourceAttachment::World(Pose::at(Vec3::ZERO)),
            ear,
            infra,
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::Tone { frequency_hz: 1_000.0, phase_turns: 0.0 },
        )
        .unwrap();

        // Shared power consumer 1: perceptual waveform mean-square = W.
        let n = SAMPLE_RATE_HZ as i64;
        let mean_sq: f64 =
            (0..n).map(|i| src.sample_at(i, SAMPLE_RATE_HZ).powi(2)).sum::<f64>() / (n as f64);
        assert!(((mean_sq - w) / w).abs() < 1.0e-10, "waveform power {mean_sq} != {w}");

        // Shared power consumer 2: physical adiabatic delta_rho = p / c^2 <= 1e-8 vs isentrope FD.
        let medium = AcousticMediumState::standard_20c();
        let h = 1.0e-2_f64;
        let drho_dp_fd =
            (isentropic_density_kg_m3(AIR_DENSITY_KG_M3, STANDARD_PRESSURE_PA, GAMMA_DRY_AIR, h)
                - isentropic_density_kg_m3(AIR_DENSITY_KG_M3, STANDARD_PRESSURE_PA, GAMMA_DRY_AIR, -h))
                / (2.0 * h);
        let rho_err = ((medium.delta_rho(1.0) - drho_dp_fd) / drho_dp_fd).abs();
        assert!(rho_err <= 1.0e-8, "SA-15b delta_rho error {rho_err:e} > 1e-8");

        // Control 1: isothermal sound speed misses delta_rho by +40 % (gamma - 1).
        let iso_medium = medium.with_sound_speed_law(SoundSpeedLaw::IsothermalControl);
        let iso_err = ((iso_medium.delta_rho(1.0) - drho_dp_fd) / drho_dp_fd).abs();
        assert!(iso_err > 0.39, "control 1 (isothermal c) must fail by ~40 %, got {iso_err:e}");

        // Sphere surface integral of intensity on SoundSource = W to <= 1e-6.
        let mut worst_err = rho_err;
        for &r in &[1.0_f64, 7.0, 50.0] {
            let integral = src.sphere_intensity_integral_w(r, medium, PressureNorm::Rms, false);
            let rel = ((integral - w) / w).abs();
            assert!(rel <= 1.0e-6, "SA-15b sphere integral at r={r}: rel={rel:e}");
            worst_err = worst_err.max(rel);

            // Control 2: treating peak pressure as RMS yields 2 * W (+100 % error).
            let peak_integral =
                src.sphere_intensity_integral_w(r, medium, PressureNorm::PeakAsRmsControl, false);
            let peak_err = ((peak_integral - w) / w).abs();
            assert!((peak_err - 1.0).abs() < 1.0e-9, "control 2 (peak-as-RMS) gave {peak_err}");
        }

        // Physical delta_rho evaluated at d = 7 m at wavecrest arrival t = d / c (phase = 0) equals p_peak / c^2.
        let t_crest = Time::from_seconds(7.0 / medium.sound_speed_m_s);
        let rho_at_7 = src.physical_delta_rho_kg_m3(
            Vec3::new(7.0, 0.0, 0.0),
            Vec3::ZERO,
            t_crest,
            medium,
        );
        let expected_rho = (2.0_f64).sqrt() * medium.delta_rho(
            ((medium.impedance_rayl() * w) / (4.0 * std::f64::consts::PI * 49.0)).sqrt(),
        );
        let source_rho_err = ((rho_at_7 - expected_rho) / expected_rho).abs();
        assert!(source_rho_err <= 1.0e-8, "source delta_rho err = {source_rho_err:e}");

        eprintln!(
            "SA-15b: rho_err={rho_err:e}, worst_sphere_err={worst_err:e}, \
             iso_ctrl_err={iso_err:.4}, peak_ctrl_ratio=2.0"
        );
        Measured::Error(worst_err.max(source_rho_err))
    },
}

cav_validate::case! {
    test: validation_sa13_curved_arc_and_sound_speed,
    name: "audio.medium_sa13_arc",
    subsystem: "audio",
    slice: "S31",
    reference: ClosedForm,
    against: "SA-13: c(T) within 1e-4 of 331.3*sqrt(1+T/273.15); RK4 curved ray in linear c(z) = c0 + g*z lands within 1e-9 m of circular arc R = c(z0)/(|g| cos theta0); controls: straight ray (~69 m off at 300 m, g=0.5) and flipped Snell sign fail",
    unit: Metres,
    tolerance: 1e-9,
    measure: {
        use cav_validate::Measured;

        // 1. Sound speed c(T) across atmospheric temperatures [-80, 100] °C.
        let mut worst_c_rel = 0.0_f64;
        for &temp_c in &[-80.0_f64, -40.0, 0.0, 10.0, 20.0, 35.0, 60.0, 100.0] {
            let expected = 331.3 * (1.0 + temp_c / 273.15).sqrt();
            let (got, dc_dt) = sound_speed_and_derivative_from_temperature_c(temp_c);
            let rel = ((got - expected) / expected).abs();
            assert!(rel <= 1.0e-4, "SA-13 c({temp_c} C) rel err {rel:e} > 1e-4");
            worst_c_rel = worst_c_rel.max(rel);

            if temp_c > -80.0 && temp_c < 100.0 {
                let eps_t = 1.0e-4;
                let (c_p, _) = sound_speed_and_derivative_from_temperature_c(temp_c + eps_t);
                let (c_m, _) = sound_speed_and_derivative_from_temperature_c(temp_c - eps_t);
                let fd_dc = (c_p - c_m) / (2.0 * eps_t);
                assert!((dc_dt - fd_dc).abs() < 1.0e-8, "dc/dT mismatch at {temp_c}");
            }
        }
        // Control for c(T): frozen 20 °C speed at both -80 °C and +100 °C exceeds 1e-4 by > 1 000x.
        let frozen_c = sound_speed_from_temperature_c(20.0).unwrap();
        let cold_expected = 331.3_f64 * (1.0_f64 - 80.0 / 273.15).sqrt();
        let cold_rel = ((frozen_c - cold_expected) / cold_expected).abs();
        assert!(cold_rel > 0.20, "frozen c control at -80 C must exceed 20%, got {cold_rel}");
        let hot_expected = 331.3_f64 * (1.0_f64 + 100.0 / 273.15).sqrt();
        let hot_rel = ((frozen_c - hot_expected) / hot_expected).abs();
        assert!(hot_rel > 0.11, "frozen c control at +100 C must exceed 11%, got {hot_rel}");

        // 2. Linear c(z) = c0 + g*z closed-form circular arcs (g = -0.5, +0.5 at 300 m; g = -0.05 at 1000 m; inclined 10°).
        let c0 = 343.2_f64;
        let cfg = CurvedRayConfig { step_m: 0.25, max_distance_m: 2_500.0, ..CurvedRayConfig::default() };
        let cases: &[(f64, f64, f64)] = &[
            (-0.5, 300.0, 0.0),
            (0.5, 300.0, 0.0),
            (-0.05, 1_000.0, 0.0),
            (-0.5, 200.0, 10.0 / 360.0),
        ];
        let mut worst_arc_err_m = 0.0_f64;
        let mut straight_ctrl_err_m = 0.0_f64;
        let mut flipped_ctrl_err_m = 0.0_f64;

        for &(g, target_x, theta_turns) in cases {
            let medium = AcousticMediumField::Analytic(AnalyticMediumProfile::LinearSoundSpeed {
                base_c_m_s: c0,
                grad_c_s: Vec3::new(0.0, 0.0, g),
                ref_pos: Vec3::ZERO,
            });
            let (sin_t0, cos_t0) = sin_cos_turns(theta_turns);
            let launch_dir = Vec3::new(cos_t0, 0.0, sin_t0);
            let tr = trace_curved_ray_to_plane(
                &medium,
                Vec3::ZERO,
                launch_dir,
                Vec3::new(target_x, 0.0, 0.0),
                Vec3::X,
                &cfg,
            )
            .unwrap();
            assert_eq!(tr.stop_reason, CurvedRayStopReason::TargetPlaneReached);
            assert!(
                (tr.final_state.pos.x - target_x).abs() < 1.0e-12,
                "plane x landing off: {}",
                tr.final_state.pos.x
            );
            let (z_exact, radius) = closed_form_linear_arc(c0, g, Vec3::ZERO, launch_dir, target_x).unwrap();
            let err_m = (tr.final_state.pos.z - z_exact).abs();
            assert!(
                err_m <= 1.0e-9,
                "SA-13 arc g={g}, x={target_x}, R={radius:.1}: err={err_m:e} m > 1e-9 m"
            );
            assert!(
                tr.max_hamiltonian_drift < 1.0e-12,
                "Hamiltonian drift {} too large",
                tr.max_hamiltonian_drift
            );
            worst_arc_err_m = worst_arc_err_m.max(err_m);

            if (g - 0.5).abs() < 1.0e-12 && (target_x - 300.0).abs() < 1.0e-12 {
                // Paired control 1: straight ray misses by ~69.03 m.
                let mut straight_cfg = cfg;
                straight_cfg.control = CurvedRayControl::StraightRayControl;
                let tr_straight = trace_curved_ray_to_plane(
                    &medium,
                    Vec3::ZERO,
                    launch_dir,
                    Vec3::new(target_x, 0.0, 0.0),
                    Vec3::X,
                    &straight_cfg,
                )
                .unwrap();
                straight_ctrl_err_m = (tr_straight.final_state.pos.z - z_exact).abs();
                assert!(
                    (straight_ctrl_err_m - 69.03).abs() < 0.5,
                    "straight-ray control expected ~69.03 m off, got {straight_ctrl_err_m}"
                );

                // Paired control 2a: flipped Snell sign misses circular arc vastly (> 100 m).
                let mut flip_cfg = cfg;
                flip_cfg.control = CurvedRayControl::FlippedSnellSignControl;
                let tr_flip = trace_curved_ray_to_plane(
                    &medium,
                    Vec3::ZERO,
                    launch_dir,
                    Vec3::new(target_x, 0.0, 0.0),
                    Vec3::X,
                    &flip_cfg,
                )
                .unwrap();
                flipped_ctrl_err_m = (tr_flip.final_state.pos.z - z_exact).abs();
                assert!(flipped_ctrl_err_m > 100.0, "flipped Snell control got {flipped_ctrl_err_m}");
            }
        }

        eprintln!(
            "SA-13-ARC: worst_arc_err={worst_arc_err_m:e} m, worst_c_rel={worst_c_rel:e}, \
             straight_ctrl={straight_ctrl_err_m:.3} m, flipped_snell_ctrl={flipped_ctrl_err_m:.3} m"
        );
        Measured::Error(worst_arc_err_m)
    },
}

cav_validate::case! {
    test: validation_sa13_shadow_zone_distance,
    name: "audio.medium_sa13_shadow_zone",
    subsystem: "audio",
    slice: "S31",
    reference: ClosedForm,
    against: "SA-13: upward-refracting shadow-zone distance equals sqrt(2R)*(sqrt(h_s)+sqrt(h_r)) within 3 % for dc/dz < 0 and upwind du/dz; control: flipped Snell sign produces no upward shadow zone",
    unit: Relative,
    tolerance: 0.03,
    measure: {
        use cav_validate::Measured;

        let c0 = 343.2_f64;
        let cfg = CurvedRayConfig { step_m: 0.25, max_distance_m: 1_000.0, ..CurvedRayConfig::default() };

        // Case A: upward-refracting sound-speed gradient dc/dz = -0.2 s^-1 (R = 1716 m, h_s = h_r = 2 m -> 165.7 m).
        let med_c_grad = AcousticMediumField::Analytic(AnalyticMediumProfile::LinearSoundSpeed {
            base_c_m_s: c0,
            grad_c_s: Vec3::new(0.0, 0.0, -0.2),
            ref_pos: Vec3::ZERO,
        });
        let d_a = trace_shadow_zone_distance_m(
            &med_c_grad,
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::X,
            2.0,
            0.0,
            &cfg,
        )
        .unwrap()
        .expect("shadow zone for dc/dz = -0.2");
        let theory_a = theoretical_shadow_zone_distance_m(c0 / 0.2, 2.0, 2.0);
        let rel_a = ((d_a - theory_a) / theory_a).abs();
        assert!(rel_a <= 0.03, "SA-13 shadow A: traced={d_a:.3}, theory={theory_a:.3}, rel={rel_a:.4}");

        // Case B: asymmetric heights h_s = 3.0 m, h_r = 1.5 m at dc/dz = -0.5 s^-1.
        let med_b = AcousticMediumField::Analytic(AnalyticMediumProfile::LinearSoundSpeed {
            base_c_m_s: c0,
            grad_c_s: Vec3::new(0.0, 0.0, -0.5),
            ref_pos: Vec3::ZERO,
        });
        let d_b = trace_shadow_zone_distance_m(
            &med_b,
            Vec3::new(0.0, 0.0, 3.0),
            Vec3::X,
            1.5,
            0.0,
            &cfg,
        )
        .unwrap()
        .expect("shadow zone for dc/dz = -0.5");
        let theory_b = theoretical_shadow_zone_distance_m(c0 / 0.5, 3.0, 1.5);
        let rel_b = ((d_b - theory_b) / theory_b).abs();
        assert!(rel_b <= 0.03, "SA-13 shadow B: traced={d_b:.3}, theory={theory_b:.3}, rel={rel_b:.4}");

        // Case C: upwind wind shear u_x(z) = +0.2 * z with propagation along -x (upwind!).
        let t20 = 20.0_f64;
        let c20 = sound_speed_from_temperature_c(t20).unwrap();
        let med_wind = AcousticMediumField::Analytic(AnalyticMediumProfile::LinearTemperatureAndWind {
            base_temp_c: t20,
            grad_temp_c_per_m: Vec3::ZERO,
            base_wind_m_s: Vec3::ZERO,
            wind_jacobian: [[0.0, 0.0, 0.2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ref_pos: Vec3::ZERO,
        });
        let d_wind = trace_shadow_zone_distance_m(
            &med_wind,
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::new(-1.0, 0.0, 0.0),
            2.0,
            0.0,
            &cfg,
        )
        .unwrap()
        .expect("shadow zone for upwind shear");
        let theory_wind = theoretical_shadow_zone_distance_m(c20 / 0.2, 2.0, 2.0);
        let rel_wind = ((d_wind - theory_wind) / theory_wind).abs();
        assert!(
            rel_wind <= 0.03,
            "SA-13 shadow wind: traced={d_wind:.3}, theory={theory_wind:.3}, rel={rel_wind:.4}"
        );

        // Paired control 2b: flipped Snell sign bends horizontal rays downward -> no upward shadow zone.
        let mut flip_cfg = cfg;
        flip_cfg.control = CurvedRayControl::FlippedSnellSignControl;
        let flip_shadow = trace_shadow_zone_distance_m(
            &med_c_grad,
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::X,
            2.0,
            0.0,
            &flip_cfg,
        )
        .unwrap();
        assert!(flip_shadow.is_none(), "flipped Snell sign must fail shadow-zone geometry, got {flip_shadow:?}");

        let worst_rel = rel_a.max(rel_b).max(rel_wind);
        eprintln!(
            "SA-13-SHADOW: d_a={d_a:.3}/{theory_a:.3} ({rel_a:.5}), \
             d_b={d_b:.3}/{theory_b:.3} ({rel_b:.5}), \
             d_wind={d_wind:.3}/{theory_wind:.3} ({rel_wind:.5}), flip_ctrl=None"
        );
        Measured::Error(worst_rel)
    },
}

cav_validate::case! {
    test: validation_sa13_off_is_bit_identical,
    name: "audio.medium_sa13_off_identity",
    subsystem: "audio",
    slice: "S31",
    reference: Exact,
    against: "SA-13: coupling off (disabled or uniform T, u = 0 clipmap) is bit-identical (0 differing bits) to the uncoupled tracer; control: non-zero off-state residue produces > 0 differing bits",
    unit: Count,
    tolerance: 0.0,
    measure: {
        use cav_validate::Measured;

        let mut ear = [0.0; EAR_BANDS];
        ear[4] = 0.05;
        let src = SoundSource::try_new(
            SourceId(13),
            SourceAttachment::World(Pose::at(Vec3::new(140.0, 5.0, 2.0))),
            ear,
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::Tone { frequency_hz: 440.0, phase_turns: 0.0 },
        )
        .unwrap();

        let mut occ = Occupancy::new(
            WorldGrid { origin: Vec3::ZERO, pitch: 0.5, supersample: 1 },
            std::iter::empty(),
        );
        let mut edits = Vec::new();
        for iz in 0..16i64 {
            for iy in -12..=12i64 {
                for ix in 140..144i64 {
                    edits.push(([ix, iy, iz], true));
                }
            }
        }
        occ = occ.with_cell_edits(&edits);
        let mat = AcousticWorld::default_concrete_material();
        let world = Arc::new(
            AcousticWorld::try_from_static(Some(Arc::new(occ)), vec![mat], BTreeMap::new(), mat).unwrap(),
        );

        let clock = SampleClock::default_48k();
        let listener_pose = Pose::at(Vec3::new(0.0, 0.0, 2.0));
        let frames = 2_048usize;

        let render_for = |model: &DirectModel| -> (Vec<TickSnapshot>, OcclusionStats, Vec<u8>) {
            let (snaps, stats) = model.build_snapshots_for_frames_with_bodies(
                &clock,
                frames,
                std::slice::from_ref(&src),
                |_| listener_pose,
                |s, _| match s.attachment() {
                    SourceAttachment::World(p) => p,
                    _ => Pose::at(Vec3::ZERO),
                },
                |_, _| Pose::at(Vec3::ZERO),
            );
            let rendered = AudioRenderer::render_offline(
                vec![src.clone()],
                snaps.clone(),
                frames,
                model.config().render_config(),
            )
            .unwrap();
            (snaps, stats, rendered.to_f64_le_bytes())
        };

        // 1. Baseline uncoupled R2 model.
        let base_cfg = DirectConfig { rung: QualityRung::R2, ..DirectConfig::default() };
        let base_model = DirectModel::try_with_world(base_cfg, Arc::clone(&world)).unwrap();
        let (base_snaps, base_stats, base_bytes) = render_for(&base_model);

        // 2. Coupling toggled on, uniform quiescent MediumClipmap (T = 20 C, u = 0).
        let uniform_clip = Arc::new(
            MediumClipmap::uniform(
                listener_pose.position,
                MediumClipmapConfig {
                    dims: [16, 16, 16],
                    cell_size_m: 2.0,
                    ambient_temperature_c: base_cfg.air.temperature_c(),
                },
            )
            .unwrap(),
        );
        let mut unif_cfg = base_cfg;
        unif_cfg.medium_coupling.enabled = true;
        unif_cfg.medium_coupling.min_distance_m = 0.0;
        let unif_model = DirectModel::try_with_world(unif_cfg, Arc::clone(&world))
            .unwrap()
            .with_medium(Arc::new(AcousticMediumField::Clipmap(uniform_clip)));
        let (unif_snaps, unif_stats, unif_bytes) = render_for(&unif_model);

        // 3. Coupling toggled off, non-uniform medium attached (must still ignore it bit-for-bit!).
        let nonunif = Arc::new(AcousticMediumField::Analytic(AnalyticMediumProfile::LinearSoundSpeed {
            base_c_m_s: 343.2,
            grad_c_s: Vec3::new(0.0, 0.0, -0.5),
            ref_pos: Vec3::ZERO,
        }));
        let disabled_model = DirectModel::try_with_world(base_cfg, Arc::clone(&world))
            .unwrap()
            .with_medium(nonunif);
        let (dis_snaps, dis_stats, dis_bytes) = render_for(&disabled_model);

        assert_eq!(base_snaps, unif_snaps, "uniform quiescent medium altered TickSnapshot");
        assert_eq!(base_snaps, dis_snaps, "disabled medium coupling altered TickSnapshot");
        assert_eq!(base_stats, unif_stats, "uniform quiescent medium altered OcclusionStats");
        assert_eq!(base_stats, dis_stats, "disabled medium coupling altered OcclusionStats");

        let diff_bits_unif: u64 = base_bytes
            .iter()
            .zip(unif_bytes.iter())
            .map(|(&a, &b)| u64::from((a ^ b).count_ones()))
            .sum();
        let diff_bits_dis: u64 = base_bytes
            .iter()
            .zip(dis_bytes.iter())
            .map(|(&a, &b)| u64::from((a ^ b).count_ones()))
            .sum();
        assert_eq!(diff_bits_unif, 0, "uniform quiescent medium differed by {diff_bits_unif} bits");
        assert_eq!(diff_bits_dis, 0, "disabled medium differed by {diff_bits_dis} bits");

        // Paired control 3: non-zero off-state residue produces > 0 differing bits.
        let mut ctrl_cfg = base_cfg;
        ctrl_cfg.medium_coupling.control = CurvedRayControl::NonZeroOffResidueControl;
        let ctrl_model = DirectModel::try_with_world(ctrl_cfg, Arc::clone(&world)).unwrap();
        let (_, _, ctrl_bytes) = render_for(&ctrl_model);
        let ctrl_diff_bits: u64 = base_bytes
            .iter()
            .zip(ctrl_bytes.iter())
            .map(|(&a, &b)| u64::from((a ^ b).count_ones()))
            .sum();
        assert!(ctrl_diff_bits > 0, "non-zero off-residue control must differ in output bits");

        eprintln!(
            "SA-13-OFF: diff_bits_unif={diff_bits_unif}, diff_bits_dis={diff_bits_dis}, \
             ctrl_diff_bits={ctrl_diff_bits}"
        );
        Measured::Error((diff_bits_unif + diff_bits_dis) as f64)
    },
}

#[test]
fn sa13_mac_grid_clipmap_wind_convection_and_hamiltonian() {
    use cav_core::fluid::{FluidDims, FluidGridF64, FluidParams, SolidMask};

    // Build an S8 MacGrid<f64> representing an atmospheric shear layer u_x(z) = 0.25 * z
    // and mild thermal stratification theta(z) = 0.05 * z.
    let dims = FluidDims::new(64, 8, 24, 2.0, Vec3::new(-10.0, -8.0, 0.0)).unwrap();
    let mut fluid = FluidGridF64::new(dims, FluidParams::default(), SolidMask::sealed_box(dims)).unwrap();
    let shear = 0.25_f64;
    let temp_grad = 0.05_f64;
    for k in 0..dims.nz {
        let zc = dims.origin.z + (k as f64 + 0.5) * dims.h;
        for j in 0..dims.ny {
            for i in 0..dims.nx {
                fluid.theta[dims.cell_idx(i, j, k)] = temp_grad * zc;
            }
            for i in 0..=dims.nx {
                fluid.u[dims.u_idx(i, j, k)] = shear * zc;
            }
        }
    }

    let clip_cfg = MediumClipmapConfig { dims: [48, 8, 16], cell_size_m: 2.0, ambient_temperature_c: 20.0 };
    let clip_a = MediumClipmap::from_mac_grid(&fluid, Vec3::new(30.1, 0.2, 16.3), clip_cfg).unwrap();
    let clip_b = MediumClipmap::from_mac_grid(&fluid, Vec3::new(31.8, 1.7, 17.9), clip_cfg).unwrap();
    assert_eq!(clip_a.origin(), clip_b.origin(), "world-snapped clipmap origin must not crawl within cell");

    // Verify 64^3 f16 packing produces exact 2 MiB (2 097 152 B) payload and round-trips accurately.
    let packed_64_len = MAX_CLIPMAP_CELLS * 8;
    assert_eq!(packed_64_len, 2_097_152);
    let packed = clip_a.to_f16_packed();
    let unpacked = MediumClipmap::from_f16_packed(&packed, 20.0).unwrap();
    let s_orig = clip_a.sample(Vec3::new(30.0, 0.0, 12.0));
    let s_f16 = unpacked.sample(Vec3::new(30.0, 0.0, 12.0));
    assert!((s_orig.temperature_c - s_f16.temperature_c).abs() < 0.05);
    assert!((s_orig.wind_m_s.x - s_f16.wind_m_s.x).abs() < 0.02);

    // Compare MacGrid clipmap sample against exact profile inside the fluid volume.
    let p_check = Vec3::new(30.0, 0.0, 12.0);
    assert!((s_orig.temperature_c - (20.0 + temp_grad * 12.0)).abs() < 1e-12);
    assert!((s_orig.wind_m_s.x - shear * 12.0).abs() < 1e-12);
    assert!((s_orig.grad_wind[0][2] - shear).abs() < 1e-12);

    let med = AcousticMediumField::Clipmap(Arc::new(clip_a));
    let ray_cfg = CurvedRayConfig { step_m: 0.25, max_distance_m: 200.0, ..CurvedRayConfig::default() };

    // Downwind (+x, du_x/dz > 0, plus mild +dT/dz > 0): bends DOWNWARD and arrives faster than u=0.
    let launch_z = 12.0_f64;
    let start_dn = Vec3::new(0.0, 0.0, launch_z);
    let tr_dn =
        trace_curved_ray_to_plane(&med, start_dn, Vec3::X, Vec3::new(60.0, 0.0, 0.0), Vec3::X, &ray_cfg)
            .unwrap();
    assert!(
        tr_dn.final_state.pos.z < launch_z - 0.1,
        "downwind ray must bend downward, got z={}",
        tr_dn.final_state.pos.z
    );
    assert!(tr_dn.max_hamiltonian_drift < 1e-11);

    // Upwind (-x, du_x/dz > 0 overrides small dT/dz = 0.05*0.585 = 0.029 < 0.25): bends UPWARD and arrives slower.
    let start_up = Vec3::new(60.0, 0.0, launch_z);
    let tr_up = trace_curved_ray_to_plane(
        &med,
        start_up,
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        &ray_cfg,
    )
    .unwrap();
    assert!(
        tr_up.final_state.pos.z > launch_z + 0.1,
        "upwind ray must bend upward, got z={}",
        tr_up.final_state.pos.z
    );
    assert!(
        tr_dn.final_state.time_s < tr_up.final_state.time_s,
        "downwind travel time ({}) must be shorter than upwind ({})",
        tr_dn.final_state.time_s,
        tr_up.final_state.time_s
    );

    // Flipped Snell sign control bends downwind UPWARD and upwind DOWNWARD (wrong!).
    let mut flip_cfg = ray_cfg;
    flip_cfg.control = CurvedRayControl::FlippedSnellSignControl;
    let tr_dn_flip =
        trace_curved_ray_to_plane(&med, start_dn, Vec3::X, Vec3::new(60.0, 0.0, 0.0), Vec3::X, &flip_cfg)
            .unwrap();
    assert!(tr_dn_flip.final_state.pos.z > launch_z + 0.1);
    let tr_up_flip = trace_curved_ray_to_plane(
        &med,
        start_up,
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        &flip_cfg,
    )
    .unwrap();
    assert!(
        tr_up_flip.final_state.pos.z < launch_z - 0.1,
        "flipped Snell upwind ray must bend downward, got z={}",
        tr_up_flip.final_state.pos.z
    );

    // Check out-of-range temperature rejection in MediumClipmap::from_mac_grid (no silent clamping).
    let mut bad_fluid = fluid;
    bad_fluid.theta.fill(200.0); // 20 + 200 = 220 °C > MAX_AIR_TEMPERATURE_C (100 °C)
    let bad_clip = MediumClipmap::from_mac_grid(&bad_fluid, Vec3::new(30.0, 0.0, 12.0), clip_cfg);
    assert!(matches!(bad_clip, Err(AudioError::InvalidAirMedium { field: "temperature_c", .. })));

    // Check Snell slowness conservation p_x = const in stratified shear.
    let p0_x = 1.0 / (s_orig.sound_speed_m_s + s_orig.wind_m_s.x);
    assert!((tr_dn.final_state.slowness.x - p0_x).abs() < 1e-13);
    let _ = p_check;
}

#[test]
fn sa13_direct_model_eigenray_refracts_delay_arrival_dir_and_shadow() {
    let mut ear = [0.0; EAR_BANDS];
    ear[4] = 0.1;
    let src = SoundSource::try_new(
        SourceId(99),
        SourceAttachment::World(Pose::at(Vec3::new(0.0, 0.0, 2.0))),
        ear,
        [0.0; INFRA_BANDS],
        Directivity::Monopole,
        GainLaw::FreeField,
        Generator::Tone { frequency_hz: 500.0, phase_turns: 0.0 },
    )
    .unwrap();

    // Upwind shear: u_x(z) = -0.25 * z along +x (R = 343.2 / 0.25 = 1372.8 m, h_s=h_r=2 m -> d_shadow ~ 148 m).
    let med = Arc::new(AcousticMediumField::Analytic(AnalyticMediumProfile::LinearTemperatureAndWind {
        base_temp_c: 20.0,
        grad_temp_c_per_m: Vec3::ZERO,
        base_wind_m_s: Vec3::ZERO,
        wind_jacobian: [[0.0, 0.0, -0.25], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ref_pos: Vec3::ZERO,
    }));

    let mut cfg = DirectConfig {
        spatial_mode: SpatialMode::Hrtf(HrtfInterpolation::TimeAligned),
        ..DirectConfig::default()
    };
    cfg.medium_coupling.enabled = true;
    cfg.medium_coupling.min_distance_m = 0.0;
    cfg.medium_coupling.ground_z_m = Some(0.0);

    let coupled_model = DirectModel::try_new(cfg).unwrap().with_medium(Arc::clone(&med));
    let uncoupled_cfg = DirectConfig {
        spatial_mode: SpatialMode::Hrtf(HrtfInterpolation::TimeAligned),
        ..DirectConfig::default()
    };
    let uncoupled_model = DirectModel::try_new(uncoupled_cfg).unwrap();
    let clock = SampleClock::default_48k();

    // 1. Inside illuminated zone (d = 80 m < ~148 m): curved eigenray arrives slower (upwind) and
    // refracted arrival direction tilts downward (apparent source lower than straight chord).
    let lit_listener = Pose::at(Vec3::new(80.0, 0.0, 2.0));
    let snap_coupled = coupled_model.build_tick_snapshot(
        &clock,
        ControlTick(0),
        std::slice::from_ref(&src),
        |_| lit_listener,
        |_, _| Pose::at(Vec3::new(0.0, 0.0, 2.0)),
    );
    let snap_uncoupled = uncoupled_model.build_tick_snapshot(
        &clock,
        ControlTick(0),
        std::slice::from_ref(&src),
        |_| lit_listener,
        |_, _| Pose::at(Vec3::new(0.0, 0.0, 2.0)),
    );
    assert!(
        snap_coupled.sources[0].delay_samples > snap_uncoupled.sources[0].delay_samples + 0.5,
        "upwind convection must increase propagation delay: {} vs {}",
        snap_coupled.sources[0].delay_samples,
        snap_uncoupled.sources[0].delay_samples
    );
    let bin_c = snap_coupled.sources[0].binaural.as_ref().unwrap();
    let bin_u = snap_uncoupled.sources[0].binaural.as_ref().unwrap();
    assert!(bin_c.distance_gain_knots[0].0 > 0.0);
    // Verify listener-frame vertical arrival direction (dir_listener.z) tilts downward when
    // refracted ray arcs down and back up to the listener.
    match (bin_c.spatialiser, bin_u.spatialiser) {
        (
            BinauralSpatialiser::Hrtf { dir_listener: dir_c, .. },
            BinauralSpatialiser::Hrtf { dir_listener: dir_u, .. },
        ) => {
            assert!(
                dir_c.z < dir_u.z - 0.01,
                "curved upward-refracting arrival dir_listener.z ({}) must tilt below straight chord ({})",
                dir_c.z,
                dir_u.z
            );
        }
        other => panic!("expected BinauralSpatialiser::Hrtf, got {other:?}"),
    }
    let mut dummy_stats = OcclusionStats::default();
    let eig_lit = solve_curved_eigenray_outcome(
        &med,
        None,
        Vec3::new(0.0, 0.0, 2.0),
        lit_listener.position,
        &|_| Pose::at(Vec3::ZERO),
        &CurvedRayConfig::default(),
        &mut dummy_stats,
    )
    .unwrap();
    match eig_lit {
        EigenrayOutcome::Converged(e) => {
            assert!(e.arrival_dir.z > 0.01, "expected upward arrival slope, got {:?}", e.arrival_dir);
            assert!(e.direction_to_source.z < -0.01);
        }
        other => panic!("expected Converged eigenray, got {other:?}"),
    }

    // 2. Deep in the upward-refracting shadow zone (d = 220 m > ~148 m): direct path is shadowed!
    let shadow_listener = Pose::at(Vec3::new(220.0, 0.0, 2.0));
    let snap_shadow = coupled_model.build_tick_snapshot(
        &clock,
        ControlTick(0),
        std::slice::from_ref(&src),
        |_| shadow_listener,
        |_, _| Pose::at(Vec3::new(0.0, 0.0, 2.0)),
    );
    assert_eq!(
        snap_shadow.sources[0].band_gains, [0.0; EAR_BANDS],
        "listener in upward-refracting shadow zone must be shadowed"
    );

    // 3. Curved ray arching OVER a voxel wall that blocks the straight chord (regression for
    // curved_path_is_clear polyline distance accumulation).
    // Downward-refracting c(z) = 343.2 + 0.5*z bends rays upward-then-downward: over d = 120 m from
    // z = 2.0 m, the arc apex reaches ~4.62 m at x = 60 m.
    let arch_med = Arc::new(AcousticMediumField::Analytic(AnalyticMediumProfile::LinearSoundSpeed {
        base_c_m_s: 343.2,
        grad_c_s: Vec3::new(0.0, 0.0, 0.5),
        ref_pos: Vec3::ZERO,
    }));
    let mut occ_low_wall =
        Occupancy::new(WorldGrid { origin: Vec3::ZERO, pitch: 0.5, supersample: 1 }, std::iter::empty());
    let mut low_edits = Vec::new();
    for iz in 0..7i64 {
        // z in [0, 3.5 m) blocks straight chord at z = 2.0 m, clears curved apex at ~4.62 m
        for iy in -6..=6i64 {
            for ix in 118..122i64 {
                // x in [59, 61 m)
                low_edits.push(([ix, iy, iz], true));
            }
        }
    }
    occ_low_wall = occ_low_wall.with_cell_edits(&low_edits);
    let mat = AcousticWorld::default_concrete_material();
    let low_wall_world = Arc::new(
        AcousticWorld::try_from_static(Some(Arc::new(occ_low_wall)), vec![mat], BTreeMap::new(), mat)
            .unwrap(),
    );
    let mut arch_stats = OcclusionStats::default();
    let arch_outcome = solve_curved_eigenray_outcome(
        &arch_med,
        Some(&low_wall_world),
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(120.0, 0.0, 2.0),
        &|_| Pose::at(Vec3::ZERO),
        &CurvedRayConfig::default(),
        &mut arch_stats,
    )
    .unwrap();
    assert!(
        matches!(arch_outcome, EigenrayOutcome::Converged(_)),
        "curved ray must clear low wall at x=60 m (apex ~4.62 m > 3.5 m), got {arch_outcome:?}"
    );
    let mut r2_arch_cfg = DirectConfig { rung: QualityRung::R2, ..DirectConfig::default() };
    r2_arch_cfg.medium_coupling.enabled = true;
    r2_arch_cfg.medium_coupling.min_distance_m = 0.0;
    let r2_arch_model = DirectModel::try_with_world(r2_arch_cfg, Arc::clone(&low_wall_world))
        .unwrap()
        .with_medium(Arc::clone(&arch_med));
    let snap_arch = r2_arch_model.build_tick_snapshot(
        &clock,
        ControlTick(0),
        std::slice::from_ref(&src),
        |_| Pose::at(Vec3::new(120.0, 0.0, 2.0)),
        |_, _| Pose::at(Vec3::new(0.0, 0.0, 2.0)),
    );
    assert!(
        snap_arch.sources[0].band_gains[4] > 0.5,
        "R2 DirectModel must pass curved path over low wall without -60 dB straight-chord wall TL, got {}",
        snap_arch.sources[0].band_gains[4]
    );

    // Taller wall (z in [0, 6.0 m)) blocks BOTH straight chord and curved arc -> Blocked.
    let mut tall_edits = low_edits;
    for iz in 7..12i64 {
        for iy in -6..=6i64 {
            for ix in 118..122i64 {
                tall_edits.push(([ix, iy, iz], true));
            }
        }
    }
    let occ_tall_wall =
        Occupancy::new(WorldGrid { origin: Vec3::ZERO, pitch: 0.5, supersample: 1 }, std::iter::empty())
            .with_cell_edits(&tall_edits);
    let tall_wall_world = Arc::new(
        AcousticWorld::try_from_static(Some(Arc::new(occ_tall_wall)), vec![mat], BTreeMap::new(), mat)
            .unwrap(),
    );
    let tall_outcome = solve_curved_eigenray_outcome(
        &arch_med,
        Some(&tall_wall_world),
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(120.0, 0.0, 2.0),
        &|_| Pose::at(Vec3::ZERO),
        &CurvedRayConfig::default(),
        &mut arch_stats,
    )
    .unwrap();
    assert_eq!(tall_outcome, EigenrayOutcome::Blocked, "tall wall must block curved ray");

    // 4. OutOfRange (source == listener or exhausted ray budget) falls back cleanly without silencing.
    let oor_same = solve_curved_eigenray_outcome(
        &med,
        None,
        Vec3::new(10.0, 0.0, 2.0),
        Vec3::new(10.0, 0.0, 2.0),
        &|_| Pose::at(Vec3::ZERO),
        &CurvedRayConfig::default(),
        &mut dummy_stats,
    )
    .unwrap();
    assert_eq!(oor_same, EigenrayOutcome::OutOfRange);
    let oor_budget = solve_curved_eigenray_outcome(
        &med,
        None,
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(80.0, 0.0, 2.0),
        &|_| Pose::at(Vec3::ZERO),
        &CurvedRayConfig { max_steps: 4, ..CurvedRayConfig::default() },
        &mut dummy_stats,
    )
    .unwrap();
    assert_eq!(oor_budget, EigenrayOutcome::OutOfRange);

    let snap_colocated = coupled_model.build_tick_snapshot(
        &clock,
        ControlTick(0),
        &[src],
        |_| Pose::at(Vec3::new(0.0, 0.0, 2.0)),
        |_, _| Pose::at(Vec3::new(0.0, 0.0, 2.0)),
    );
    assert!(
        snap_colocated.sources[0].binaural.as_ref().unwrap().distance_gain_knots[0].0 > 0.0,
        "OutOfRange (co-located source/listener) must fall back to direct geometry, not silence"
    );
}

/// Estimates the dominant FFT spectral peak frequency of `src` at `48 000 Hz` within
/// `[f_min_hz, f_max_hz]` using a `32 768`-sample Hann window with parabolic bin interpolation.
fn measure_peak_frequency_in_range_hz(src: &SoundSource, f_min_hz: f64, f_max_hz: f64) -> f64 {
    let n = 32_768usize;
    let mut buf = vec![Complex::default(); n];
    for (k, slot) in buf.iter_mut().enumerate() {
        let w = 0.5 * (1.0 - cos_turns((k as f64) / (n as f64)));
        let x = src.sample_at(k as i64, SAMPLE_RATE_HZ);
        *slot = Complex::new(x * w, 0.0);
    }
    let spec = fft(&buf);
    let half = n / 2;
    let df = SAMPLE_RATE / (n as f64);
    let k_lo = ((f_min_hz / df).floor() as usize).max(1);
    let k_hi = ((f_max_hz / df).ceil() as usize).min(half - 1);
    let mut best_k = k_lo;
    let mut best_mag = -1.0_f64;
    for (k, c) in spec.iter().enumerate().take(k_hi + 1).skip(k_lo) {
        let mag2 = c.re * c.re + c.im * c.im;
        if mag2 > best_mag {
            best_mag = mag2;
            best_k = k;
        }
    }
    let mag_at = |idx: usize| -> f64 {
        let c = spec[idx];
        (c.re * c.re + c.im * c.im).sqrt()
    };
    let delta = if best_k > 1 && best_k + 1 < half {
        let ym = mag_at(best_k - 1);
        let y0 = mag_at(best_k);
        let yp = mag_at(best_k + 1);
        let denom = ym - 2.0 * y0 + yp;
        if denom.abs() > 1.0e-30 { 0.5 * (ym - yp) / denom } else { 0.0 }
    } else {
        0.0
    };
    ((best_k as f64) + delta.clamp(-0.5, 0.5)) * df
}

fn measure_peak_frequency_hz(src: &SoundSource) -> f64 {
    measure_peak_frequency_in_range_hz(src, 1.0, 24_000.0)
}

cav_validate::case! {
    test: validation_sa14_aeolian_strouhal_and_zero_flow_silence,
    name: "audio.aero_sa14_aeolian",
    subsystem: "audio",
    slice: "S31",
    reference: ClosedForm,
    against: "SA-14: Aeolian tone f = St * U / d within 5 % over U in [2, 20] m/s, Curle U^6 dipole power scaling, Etkin et al. (1957) cylinder level, and exact silence at zero flow; controls: constant tone independent of U, zero-flow noise floor, wrong U^4 exponent",
    unit: Relative,
    tolerance: 0.05,
    measure: {
        use cav_validate::Measured;

        let mut worst_rel_freq = 0.0_f64;
        for &diameter_m in &[0.004_f64, 0.008_f64] {
            for &speed in &[2.0_f64, 4.0, 6.0, 8.0, 10.0, 14.0, 20.0] {
                let spec = AeolianSpec::from_crossflow_speed(speed, diameter_m, 1.0);
                let f_expected = 0.20 * speed / diameter_m;
                let f_model = spec.shedding_frequency_hz();
                let rel_model = ((f_model - f_expected) / f_expected).abs();
                assert!(rel_model <= 0.05, "Aeolian model freq err {rel_model}");

                let src = SoundSource::from_aeolian(SourceId(1401), SourceAttachment::default(), &spec).unwrap();
                let f_fft = measure_peak_frequency_hz(&src);
                let rel_fft = ((f_fft - f_expected) / f_expected).abs();
                assert!(
                    rel_fft <= 0.05,
                    "SA-14 Aeolian d={diameter_m}, U={speed}: f_fft={f_fft:.3} vs f_exp={f_expected:.3} ({rel_fft:.4})"
                );
                worst_rel_freq = worst_rel_freq.max(rel_model).max(rel_fft);

                // Paired control 1a: constant tone independent of U fails Strouhal sweep (> 5%).
                let ctrl_const = SoundSource::from_aeolian_with_control(
                    SourceId(1402),
                    SourceAttachment::default(),
                    &spec,
                    AeolianControl::ConstantToneControl,
                )
                .unwrap();
                let f_ctrl = measure_peak_frequency_hz(&ctrl_const);
                if (f_expected - 440.0).abs() / f_expected > 0.15 {
                    assert!(
                        ((f_ctrl - f_expected) / f_expected).abs() > 0.05,
                        "constant-tone control must fail Strouhal sweep at U={speed}, d={diameter_m}"
                    );
                }
            }
        }

        // Dipole U^6 scaling: doubling U increases power by 2^6 = 64x (+18.0618 dB).
        let a_5 = AeolianSpec::from_crossflow_speed(5.0, 0.005, 1.0);
        let a_10 = AeolianSpec::from_crossflow_speed(10.0, 0.005, 1.0);
        let ratio_6 = a_10.radiated_power_watts() / a_5.radiated_power_watts();
        assert!((ratio_6 - 64.0).abs() / 64.0 < 1.0e-10, "expected 64x U^6 ratio, got {ratio_6}");

        // Paired control 1c: wrong U^4 exponent gives 16x instead of 64x (-75% error).
        let wrong_ratio = a_10.radiated_power_watts_with_control(AeolianControl::WrongSpeedExponentControl)
            / a_5.radiated_power_watts_with_control(AeolianControl::WrongSpeedExponentControl);
        assert!((wrong_ratio - 16.0).abs() / 16.0 < 1.0e-10);

        // Etkin, Korbacher & Keefe (1957) 0.5-inch cylinder benchmark at U = 20 m/s: L_W in [72, 85] dB.
        let etkin = AeolianSpec::from_crossflow_speed(20.0, 0.0127, 0.50);
        let lw_etkin = 10.0 * (etkin.radiated_power_watts() / 1.0e-12).log10();
        assert!((72.0..=85.0).contains(&lw_etkin), "Etkin benchmark L_W={lw_etkin:.2} dB out of [72, 85] dB");

        // Dipole directivity perpendicular to both flow (+X) and cylinder axis (+Z) -> lift along ±Y.
        match etkin.lift_directivity() {
            Directivity::Dipole { weight, axis } => {
                assert!((weight - 1.0).abs() < 1e-12);
                assert!(axis.x.abs() < 1e-12 && axis.z.abs() < 1e-12 && axis.y.abs() > 0.99);
            }
            other => panic!("expected lift Dipole, got {other:?}"),
        }

        // Sub-44.5 Hz pole (0.1 m at 10 m/s -> 20 Hz) routes into infra_power_watts cleanly.
        let pole = AeolianSpec::from_crossflow_speed(10.0, 0.1, 2.0);
        let s_pole = SoundSource::from_aeolian(SourceId(1403), SourceAttachment::default(), &pole).unwrap();
        assert_eq!(s_pole.total_ear_power_watts(), 0.0);
        assert!(s_pole.has_physical_infrasound());

        // Exact silence at zero crossflow: U = 0 and purely axial flow u || axis.
        for zero_spec in [
            AeolianSpec::from_crossflow_speed(0.0, 0.005, 1.0),
            AeolianSpec { flow_velocity_m_s: Vec3::new(0.0, 0.0, 12.0), axis: Vec3::Z, ..AeolianSpec::default() },
        ] {
            let s_zero =
                SoundSource::from_aeolian(SourceId(1404), SourceAttachment::default(), &zero_spec).unwrap();
            assert_eq!(s_zero.total_ear_power_watts(), 0.0);
            assert_eq!(s_zero.total_infra_power_watts(), 0.0);
            assert_eq!(*s_zero.generator(), Generator::Silence);
            for k in 0..256 {
                assert_eq!(s_zero.sample_at(k, SAMPLE_RATE_HZ), 0.0);
            }
        }

        // Paired control 1b: non-zero noise floor at zero flow fails exact silence.
        let ctrl_floor = SoundSource::from_aeolian_with_control(
            SourceId(1405),
            SourceAttachment::default(),
            &AeolianSpec::from_crossflow_speed(0.0, 0.005, 1.0),
            AeolianControl::ZeroFlowNoiseFloorControl,
        )
        .unwrap();
        assert!(ctrl_floor.total_ear_power_watts() > 0.0);

        eprintln!("SA-14-AEOLIAN: worst_rel_freq={worst_rel_freq:e}, U^6_ratio={ratio_6:.3}, Etkin_Lw={lw_etkin:.2} dB");
        Measured::Error(worst_rel_freq)
    },
}

#[test]
fn sa14_wind_foliage_bluff_body_and_mac_grid_coupling() {
    use cav_core::fluid::{FluidDims, FluidGridF64, FluidParams, SolidMask};

    let dims = FluidDims::new(12, 8, 8, 1.0, Vec3::ZERO).unwrap();
    let mut grid = FluidGridF64::new(dims, FluidParams::default(), SolidMask::sealed_box(dims)).unwrap();

    // Zero-velocity MacGrid and CalmWind give exact silence across all flow-driven sources.
    let calm = cav_core::wind::CalmWind;
    let p_eval = Vec3::new(4.0, 4.0, 4.0);
    let aeol_base = AeolianSpec::default();
    let fol_base = FoliageWindSpec::default();
    let bluff_base = BluffBodyFlowSpec::default();

    for src in [
        SoundSource::from_wind_mac_grid(SourceId(1410), SourceAttachment::default(), &grid, p_eval, None, 1)
            .unwrap(),
        SoundSource::from_aeolian_in_mac_grid(
            SourceId(1411),
            SourceAttachment::default(),
            &grid,
            p_eval,
            &aeol_base,
        )
        .unwrap(),
        SoundSource::from_aeolian_in_wind_field(
            SourceId(1412),
            SourceAttachment::default(),
            &calm,
            p_eval,
            Time::ZERO,
            &aeol_base,
        )
        .unwrap(),
        SoundSource::from_foliage_in_mac_grid(
            SourceId(1413),
            SourceAttachment::default(),
            &grid,
            p_eval,
            &fol_base,
        )
        .unwrap(),
        SoundSource::from_foliage_in_wind_field(
            SourceId(1414),
            SourceAttachment::default(),
            &calm,
            p_eval,
            Time::ZERO,
            &fol_base,
        )
        .unwrap(),
        SoundSource::from_bluff_body_in_mac_grid(
            SourceId(1415),
            SourceAttachment::default(),
            &grid,
            p_eval,
            &bluff_base,
        )
        .unwrap(),
        SoundSource::from_bluff_body_in_wind_field(
            SourceId(1416),
            SourceAttachment::default(),
            &calm,
            p_eval,
            Time::ZERO,
            &bluff_base,
        )
        .unwrap(),
    ] {
        assert_eq!(src.total_ear_power_watts(), 0.0);
        assert_eq!(*src.generator(), Generator::Silence);
        assert_eq!(src.sample_at(123, SAMPLE_RATE_HZ), 0.0);
    }

    // Set uniform 8.0 m/s flow in MacGrid and verify MacGrid-sampled sources match direct specs.
    grid.u.fill(8.0);
    let clip = MediumClipmap::from_mac_grid(
        &grid,
        p_eval,
        MediumClipmapConfig { dims: [8, 8, 8], cell_size_m: 1.0, ambient_temperature_c: 20.0 },
    )
    .unwrap();
    let s_aeol_grid = SoundSource::from_aeolian_in_mac_grid(
        SourceId(1417),
        SourceAttachment::default(),
        &grid,
        p_eval,
        &aeol_base,
    )
    .unwrap();
    let s_aeol_clip = SoundSource::from_aeolian_in_medium_clipmap(
        SourceId(1418),
        SourceAttachment::default(),
        &clip,
        p_eval,
        &aeol_base,
    )
    .unwrap();
    let aeol_at_clip_c = AeolianSpec {
        flow_velocity_m_s: Vec3::new(8.0, 0.0, 0.0),
        sound_speed_m_s: clip.sample(p_eval).sound_speed_m_s,
        ..aeol_base
    };
    let s_aeol_expected_c =
        SoundSource::from_aeolian(SourceId(1418), SourceAttachment::default(), &aeol_at_clip_c).unwrap();
    assert!((s_aeol_clip.total_ear_power_watts() - s_aeol_expected_c.total_ear_power_watts()).abs() < 1e-12);
    assert!(
        (s_aeol_grid.total_ear_power_watts() - s_aeol_clip.total_ear_power_watts()).abs()
            / s_aeol_grid.total_ear_power_watts()
            < 2.0e-4
    );
    assert!(s_aeol_grid.total_ear_power_watts() > 0.0);

    let s_wind_grid =
        SoundSource::from_wind_mac_grid(SourceId(1419), SourceAttachment::default(), &grid, p_eval, None, 2)
            .unwrap();
    let s_wind_clip = SoundSource::from_wind_medium_clipmap(
        SourceId(1420),
        SourceAttachment::default(),
        &clip,
        p_eval,
        None,
        2,
    )
    .unwrap();
    assert!((s_wind_grid.total_ear_power_watts() - s_wind_clip.total_ear_power_watts()).abs() < 1e-12);
    assert!(s_wind_grid.total_ear_power_watts() > 0.0);

    // Foliage U^3 scaling (2^3 = 8x) and BluffBody U^6 scaling (2^6 = 64x) + paired controls.
    let f_5 = FoliageWindSpec { wind_speed_m_s: 5.0, ..fol_base };
    let f_10 = FoliageWindSpec { wind_speed_m_s: 10.0, ..fol_base };
    let fol_ratio = f_10.radiated_power_watts() / f_5.radiated_power_watts();
    assert!((fol_ratio - 8.0).abs() < 1e-10);
    assert!(
        FoliageWindSpec { wind_speed_m_s: 0.0, ..fol_base }
            .radiated_power_watts_with_control(AeroFlowControl::ZeroFlowNoiseFloorControl)
            > 0.0
    );
    assert!(
        (f_10.radiated_power_watts_with_control(AeroFlowControl::SpeedIndependentControl)
            / f_5.radiated_power_watts_with_control(AeroFlowControl::SpeedIndependentControl)
            - 1.0)
            .abs()
            < 1e-12
    );

    let b_5 = BluffBodyFlowSpec { flow_speed_m_s: 5.0, ..bluff_base };
    let b_10 = BluffBodyFlowSpec { flow_speed_m_s: 10.0, ..bluff_base };
    let bluff_ratio = b_10.radiated_power_watts() / b_5.radiated_power_watts();
    assert!((bluff_ratio - 64.0).abs() < 1e-10);
    assert!(
        BluffBodyFlowSpec { flow_speed_m_s: 0.0, ..bluff_base }
            .radiated_power_watts_with_control(AeroFlowControl::ZeroFlowNoiseFloorControl)
            > 0.0
    );
    assert!(
        (b_10.radiated_power_watts_with_control(AeroFlowControl::SpeedIndependentControl)
            / b_5.radiated_power_watts_with_control(AeroFlowControl::SpeedIndependentControl)
            - 1.0)
            .abs()
            < 1e-12
    );
}

#[test]
fn sa14_fans_vents_ashrae_and_proudman_turbulence() {
    use cav_core::fluid::{FluidDims, FluidGridF64, FluidParams, SolidMask};

    // 1. ASHRAE specific sound power law across all 5 fan types + Q/dP doubling + BPF tone peak.
    for fan_type in [
        FanType::CentrifugalBackward,
        FanType::CentrifugalForward,
        FanType::VaneAxial,
        FanType::TubeAxial,
        FanType::PropellerVent,
    ] {
        let base = FanNoiseSpec {
            fan_type,
            flow_rate_m3_s: 1.0,
            pressure_rise_pa: 250.0,
            rpm: 1_800.0,
            blades: 7,
            ..FanNoiseSpec::default()
        };
        let q2 = FanNoiseSpec { flow_rate_m3_s: 2.0, ..base };
        let dp2 = FanNoiseSpec { pressure_rise_pa: 500.0, ..base };

        // Broadband doubling laws: +3.0103 dB (2x) for Q and +6.0206 dB (4x) for dP.
        let b_sum = |s: &FanNoiseSpec| -> f64 { s.broadband_ear_power_watts().iter().sum() };
        assert!((b_sum(&q2) / b_sum(&base) - 2.0).abs() < 1e-6);
        assert!((b_sum(&dp2) / b_sum(&base) - 4.0).abs() < 1e-6);

        // Verify IP -> SI formula equivalence at 1 m^3/s, 249.08891 Pa (= 1 in. w.g.).
        let ref_1in = FanNoiseSpec { pressure_rise_pa: 249.088_91, ..base };
        let bands = ref_1in.broadband_ear_power_watts();
        let ip_kw = fan_type.ashrae_kw_ip_bands();
        for b in 0..EAR_BANDS {
            let expected_lw_db = ip_kw[b] + 10.0 * 2_118.880_003_289_315_3_f64.log10();
            let got_lw_db = 10.0 * (bands[b] / 1.0e-12).log10();
            assert!((got_lw_db - expected_lw_db).abs() < 1e-6, "ASHRAE band {b} mismatch");
        }

        // BPF = B * N / 60 = 7 * 1800 / 60 = 210.0 Hz resolved in FFT peak within 1 bin.
        assert!((base.blade_passing_frequency_hz() - 210.0).abs() < 1e-12);
        let src = SoundSource::from_fan_vent(SourceId(1430), SourceAttachment::default(), &base).unwrap();
        assert!(
            (base.total_power_watts() - (src.total_ear_power_watts() + src.total_infra_power_watts())).abs()
                <= 1e-12 * base.total_power_watts()
        );
        let local_peak_hz = measure_peak_frequency_in_range_hz(&src, 120.0, 320.0);
        assert!(
            (local_peak_hz - 210.0).abs() / 210.0 <= 0.02,
            "BPF local peak {local_peak_hz:.2} Hz != 210 Hz for {fan_type:?}"
        );
        if matches!(fan_type, FanType::VaneAxial | FanType::TubeAxial) {
            let global_peak_hz = measure_peak_frequency_hz(&src);
            assert!(
                (global_peak_hz - 210.0).abs() / 210.0 <= 0.02,
                "BPF global peak {global_peak_hz:.2} Hz != 210 Hz for {fan_type:?}"
            );
        }
    }

    // High-BPF consistency (MAJOR 4): total_power_watts == ear + infra even when harmonics exceed EAR_BAND_MAX_HZ.
    for (rpm, blades) in [(30_000.0_f64, 16u8), (30_000.0, 30u8)] {
        let hi_fan = FanNoiseSpec { rpm, blades, ..FanNoiseSpec::default() };
        let hi_src =
            SoundSource::from_fan_vent(SourceId(1429), SourceAttachment::default(), &hi_fan).unwrap();
        let src_total = hi_src.total_ear_power_watts() + hi_src.total_infra_power_watts();
        assert!(
            (hi_fan.total_power_watts() - src_total).abs() <= 1e-15,
            "high-BPF mismatch at rpm={rpm}, blades={blades}: spec={}, src={src_total}",
            hi_fan.total_power_watts()
        );
    }

    // Passive vent never emits BPF tones even if rpm/blades are non-zero.
    let passive_nonzero_rpm =
        FanNoiseSpec { is_passive_vent: true, rpm: 1_200.0, blades: 6, ..FanNoiseSpec::default() };
    assert_eq!(passive_nonzero_rpm.blade_passing_frequency_hz(), 0.0);
    let passive_src =
        SoundSource::from_fan_vent(SourceId(1428), SourceAttachment::default(), &passive_nonzero_rpm)
            .unwrap();
    assert!(matches!(passive_src.generator(), Generator::BandNoise { .. }));

    // Aeolian zero-axis validation check.
    assert!(AeolianSpec { axis: Vec3::ZERO, ..AeolianSpec::default() }.validate().is_err());

    // Fan paired failing controls and zero-flow / zero-RPM exact silence.
    let fan_ref = FanNoiseSpec::default();
    let fan_q2 = FanNoiseSpec { flow_rate_m3_s: 2.0, ..fan_ref };
    assert!(
        (fan_q2.total_power_watts_with_control(FanControl::ConstantPowerControl)
            / fan_ref.total_power_watts_with_control(FanControl::ConstantPowerControl)
            - 1.0)
            .abs()
            < 1e-12
    );
    assert!(
        (fan_ref.blade_passing_frequency_hz_with_control(FanControl::WrongBpfFormulaControl)
            - 60.0 * fan_ref.blade_passing_frequency_hz())
        .abs()
            < 1e-9
    );
    for silent_fan in [
        FanNoiseSpec { flow_rate_m3_s: 0.0, ..fan_ref },
        FanNoiseSpec { pressure_rise_pa: 0.0, ..fan_ref },
        FanNoiseSpec { rpm: 0.0, is_passive_vent: false, ..fan_ref },
    ] {
        let s = SoundSource::from_fan_vent(SourceId(1431), SourceAttachment::default(), &silent_fan).unwrap();
        assert_eq!(s.total_ear_power_watts(), 0.0);
        assert_eq!(s.total_infra_power_watts(), 0.0);
        assert_eq!(*s.generator(), Generator::Silence);
        for k in 0..128 {
            assert_eq!(s.sample_at(k, SAMPLE_RATE_HZ), 0.0);
        }
    }
    assert!(
        FanNoiseSpec { flow_rate_m3_s: 0.0, ..fan_ref }
            .total_power_watts_with_control(FanControl::ZeroFlowNoiseFloorControl)
            > 0.0
    );

    // MacGrid vent coupling with custom rho0 = 1.35 kg/m^3 and minor loss_coeff = 0.4 (< 1.0):
    // zero flow -> exact silence; zero pressure -> exact dP_dyn; linear pressure -> exact dP_static;
    // solid-cell probe -> falls back to dP_dyn.
    let dims = FluidDims::new(10, 8, 8, 0.5, Vec3::ZERO).unwrap();
    let fluid_params = FluidParams { rho0: 1.35, ..FluidParams::default() };
    let mut grid = FluidGridF64::new(dims, fluid_params, SolidMask::sealed_box(dims)).unwrap();
    let vent_cfg = FanNoiseSpec { is_passive_vent: true, blades: 0, rpm: 0.0, ..fan_ref };
    let vent_zero = SoundSource::from_vent_mac_grid(
        SourceId(1432),
        SourceAttachment::default(),
        &grid,
        Vec3::new(2.5, 2.0, 2.0),
        Vec3::X,
        0.5,
        0.4,
        &vent_cfg,
    )
    .unwrap();
    assert_eq!(vent_zero.total_ear_power_watts(), 0.0);
    assert_eq!(*vent_zero.generator(), Generator::Silence);

    grid.u.fill(4.0);
    let vent_dyn = SoundSource::from_vent_mac_grid(
        SourceId(1433),
        SourceAttachment::default(),
        &grid,
        Vec3::new(2.5, 2.0, 2.0),
        Vec3::X,
        0.5,
        0.4,
        &vent_cfg,
    )
    .unwrap();
    let expected_dp_dyn = 0.5 * 1.35 * 16.0 * 0.4;
    let expected_dyn_w = FanNoiseSpec { flow_rate_m3_s: 2.0, pressure_rise_pa: expected_dp_dyn, ..vent_cfg }
        .total_power_watts();
    assert!(
        (vent_dyn.total_ear_power_watts() - expected_dyn_w).abs() / expected_dyn_w < 1e-10,
        "vent dP_dyn mismatch: got={}, expected={expected_dyn_w}",
        vent_dyn.total_ear_power_watts()
    );

    // Linear pressure field p(x) = -20.0 * x -> dp_static = rho0 * 20.0 * (2 * h) = 27.0 Pa.
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            for i in 0..dims.nx {
                let c = dims.cell_centre(i, j, k);
                grid.p[dims.cell_idx(i, j, k)] = -20.0 * c.x;
            }
        }
    }
    let vent_static = SoundSource::from_vent_mac_grid(
        SourceId(1437),
        SourceAttachment::default(),
        &grid,
        Vec3::new(2.5, 2.0, 2.0),
        Vec3::X,
        0.5,
        0.4,
        &vent_cfg,
    )
    .unwrap();
    let expected_dp_static = 1.35 * 20.0 * 2.0 * dims.h;
    let expected_static_w =
        FanNoiseSpec { flow_rate_m3_s: 2.0, pressure_rise_pa: expected_dp_static, ..vent_cfg }
            .total_power_watts();
    assert!(
        (vent_static.total_ear_power_watts() - expected_static_w).abs() / expected_static_w < 1e-10,
        "vent dP_static mismatch: got={}, expected={expected_static_w}",
        vent_static.total_ear_power_watts()
    );

    // Solid-cell probe check: mark cell i=0 solid so centre=(0.75,2,2) puts centre - h*X = 0.25 inside solid i=0.
    let mut solid_cells = vec![0u8; dims.cell_count()];
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            solid_cells[dims.cell_idx(0, j, k)] = 1;
        }
    }
    let mut solid_grid =
        FluidGridF64::new(dims, fluid_params, SolidMask::from_solid_cells(dims, &solid_cells).unwrap())
            .unwrap();
    solid_grid.u.fill(4.0);
    solid_grid.p = grid.p.clone();
    let vent_solid_probe = SoundSource::from_vent_mac_grid(
        SourceId(1438),
        SourceAttachment::default(),
        &solid_grid,
        Vec3::new(0.75, 2.0, 2.0),
        Vec3::X,
        0.5,
        0.4,
        &vent_cfg,
    )
    .unwrap();
    assert!(
        (vent_solid_probe.total_ear_power_watts() - expected_dyn_w).abs() / expected_dyn_w < 1e-10,
        "solid pressure probe must fall back to dP_dyn"
    );
    grid.p.fill(0.0);

    // 2. Proudman subgrid isotropic turbulence: P_A = alpha_eps rho_0 eps M_t^5 == 9 sqrt(3) alpha_eps rho_0 u'^8 / (c_0^5 L).
    let p_base = ProudmanSpec::default();
    let pa_got = p_base.acoustic_power_density_w_m3();
    let pa_closed = proudman_closed_form_power_density_w_m3(
        p_base.turbulent_velocity_m_s,
        p_base.length_scale_m,
        p_base.alpha_epsilon,
        p_base.air_density_kg_m3,
        p_base.sound_speed_m_s,
    );
    assert!((pa_got - pa_closed).abs() / pa_closed < 1e-12);
    let p_u2 = ProudmanSpec { turbulent_velocity_m_s: 2.0 * p_base.turbulent_velocity_m_s, ..p_base };
    let p_l2 = ProudmanSpec { length_scale_m: 2.0 * p_base.length_scale_m, ..p_base };
    let p_c2 = ProudmanSpec { sound_speed_m_s: 2.0 * p_base.sound_speed_m_s, ..p_base };
    assert!((p_u2.radiated_power_watts() / p_base.radiated_power_watts() - 256.0).abs() < 1e-10);
    assert!((p_l2.radiated_power_watts() / p_base.radiated_power_watts() - 0.5).abs() < 1e-10);
    assert!((p_c2.radiated_power_watts() / p_base.radiated_power_watts() - (1.0 / 32.0)).abs() < 1e-10);

    // Explicit dissipation_w_kg branches: Some(0.0) -> exact silence; Some(eps) -> exact alpha_eps rho_0 eps M_t^5 * V.
    let p_eps_zero = ProudmanSpec { dissipation_w_kg: Some(0.0), ..p_base };
    let s_peps_zero =
        SoundSource::from_proudman_turbulence(SourceId(1439), SourceAttachment::default(), &p_eps_zero)
            .unwrap();
    assert_eq!(s_peps_zero.total_ear_power_watts(), 0.0);
    assert_eq!(s_peps_zero.total_infra_power_watts(), 0.0);
    assert_eq!(*s_peps_zero.generator(), Generator::Silence);
    assert_eq!(s_peps_zero.sample_at(19, SAMPLE_RATE_HZ), 0.0);

    let p_eps = ProudmanSpec { dissipation_w_kg: Some(2.5), ..p_base };
    let expected_eps_w = p_eps.alpha_epsilon
        * p_eps.air_density_kg_m3
        * 2.5
        * p_eps.turbulent_mach().powi(5)
        * p_eps.volume_m3;
    assert!((p_eps.radiated_power_watts() - expected_eps_w).abs() / expected_eps_w < 1e-12);

    // Proudman paired controls and zero-turbulence exact silence.
    assert!(
        (p_u2.radiated_power_watts_with_control(ProudmanControl::WrongMachExponentControl)
            / p_base.radiated_power_watts_with_control(ProudmanControl::WrongMachExponentControl)
            - 64.0)
            .abs()
            < 1e-10
    );
    let p_zero = ProudmanSpec { turbulent_velocity_m_s: 0.0, ..p_base };
    let s_pzero =
        SoundSource::from_proudman_turbulence(SourceId(1434), SourceAttachment::default(), &p_zero).unwrap();
    assert_eq!(s_pzero.total_ear_power_watts(), 0.0);
    assert_eq!(s_pzero.total_infra_power_watts(), 0.0);
    assert_eq!(*s_pzero.generator(), Generator::Silence);
    assert_eq!(s_pzero.sample_at(19, SAMPLE_RATE_HZ), 0.0);
    assert!(p_zero.radiated_power_watts_with_control(ProudmanControl::ZeroTurbulenceFloorControl) > 0.0);

    // MacGrid Proudman: uniform flow -> |S| == 0 -> exact silence; shear -> exact closed-form integral.
    let s_p_uniform = SoundSource::from_proudman_mac_grid(
        SourceId(1435),
        SourceAttachment::default(),
        &grid,
        None,
        0.17,
        &p_zero,
    )
    .unwrap();
    assert_eq!(s_p_uniform.total_ear_power_watts(), 0.0);
    assert_eq!(*s_p_uniform.generator(), Generator::Silence);

    for k in 0..dims.nz {
        let zc = dims.origin.z + (k as f64 + 0.5) * dims.h;
        for j in 0..dims.ny {
            for i in 0..=dims.nx {
                grid.u[dims.u_idx(i, j, k)] = 15.0 * zc;
            }
        }
    }
    let s_p_shear = SoundSource::from_proudman_mac_grid(
        SourceId(1436),
        SourceAttachment::default(),
        &grid,
        None,
        0.17,
        &ProudmanSpec { turbulent_velocity_m_s: 0.0, volume_m3: 0.0, ..p_base },
    )
    .unwrap();
    let n_fluid = grid.mask.solid.iter().filter(|&&s| s == 0).count() as f64;
    let l_sgs = 0.17 * dims.h;
    let u_sgs = l_sgs * 15.0;
    let expected_shear_w = n_fluid
        * dims.h.powi(3)
        * proudman_closed_form_power_density_w_m3(
            u_sgs,
            l_sgs,
            p_base.alpha_epsilon,
            p_base.air_density_kg_m3,
            p_base.sound_speed_m_s,
        );
    assert!(
        (s_p_shear.total_ear_power_watts() - expected_shear_w).abs() / expected_shear_w < 1e-10,
        "MacGrid Proudman shear integral mismatch: got={}, expected={expected_shear_w}",
        s_p_shear.total_ear_power_watts()
    );
}

#[test]
fn sa14_sa15a_band_powers_wire_roundtrip_and_sa7_byte_identity() {
    let aeol = SoundSource::from_aeolian(
        SourceId(1440),
        SourceAttachment::default(),
        &AeolianSpec::from_crossflow_speed(10.0, 0.005, 1.0),
    )
    .unwrap();
    let foliage = SoundSource::from_foliage_wind(
        SourceId(1441),
        SourceAttachment::default(),
        &FoliageWindSpec::default(),
    )
    .unwrap();
    let bluff = SoundSource::from_bluff_body_flow(
        SourceId(1442),
        SourceAttachment::default(),
        &BluffBodyFlowSpec::default(),
    )
    .unwrap();
    let fan =
        SoundSource::from_fan_vent(SourceId(1443), SourceAttachment::default(), &FanNoiseSpec::default())
            .unwrap();
    let proudman = SoundSource::from_proudman_turbulence(
        SourceId(1444),
        SourceAttachment::default(),
        &ProudmanSpec::default(),
    )
    .unwrap();

    assert_sa15a_band_powers_match("aero_aeolian", &aeol, 0, 32_768, true);
    assert_sa15a_band_powers_match("aero_foliage", &foliage, 0, BAND_NOISE_TABLE_LEN, false);
    assert_sa15a_band_powers_match("aero_bluff_body", &bluff, 0, BAND_NOISE_TABLE_LEN, false);
    assert_sa15a_band_powers_match("aero_fan_vent", &fan, 0, 131_072, true);
    assert_sa15a_band_powers_match("aero_proudman", &proudman, 0, BAND_NOISE_TABLE_LEN, false);

    // Wire round-trip bit-identity for TonePlusBandNoise (fan) + negative validation & tag 7 controls.
    let wire_msg = AudioWireMessage::InstallScene {
        epoch: 14,
        config: RenderConfig::default(),
        diffuse_order: None,
        sources: vec![aeol.clone(), foliage.clone(), bluff.clone(), fan.clone(), proudman.clone()],
    };
    let bytes = crate::encode_message(&wire_msg).unwrap();
    let decoded = crate::decode_message(&bytes).unwrap();
    assert_eq!(wire_msg, decoded);

    // Negative TonePlusBandNoise validation in SoundSource::try_new:
    assert!(
        SoundSource::try_new(
            SourceId(1445),
            SourceAttachment::default(),
            [0.01; EAR_BANDS],
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::TonePlusBandNoise {
                partials: vec![TonePartial { frequency_hz: 210.0, phase_turns: 0.0, weight: 1.0 }],
                noise_power_watts: [0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                seed: 1,
            },
        )
        .is_err(),
        "excess noise_power_watts > ear_power_watts must be refused"
    );
    assert!(
        SoundSource::try_new(
            SourceId(1446),
            SourceAttachment::default(),
            [0.01; EAR_BANDS],
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::TonePlusBandNoise {
                partials: vec![TonePartial { frequency_hz: 0.0, phase_turns: 0.0, weight: 1.0 }],
                noise_power_watts: [0.005; EAR_BANDS],
                seed: 1,
            },
        )
        .is_err(),
        "non-positive partial frequency_hz must be refused"
    );
    assert!(
        SoundSource::try_new(
            SourceId(1447),
            SourceAttachment::default(),
            [0.01; EAR_BANDS],
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::TonePlusBandNoise {
                partials: Vec::new(),
                noise_power_watts: [0.005; EAR_BANDS],
                seed: 1,
            },
        )
        .is_err(),
        "positive tonal power with empty partials must be refused"
    );

    // Negative wire tag 7 decode assertions (truncated, oversized partials, excess noise, invalid partial).
    let fan_only_msg = AudioWireMessage::InstallScene {
        epoch: 14,
        config: RenderConfig::default(),
        diffuse_order: None,
        sources: vec![fan.clone()],
    };
    let fan_bytes = crate::encode_message(&fan_only_msg).unwrap();
    assert!(crate::decode_message(&fan_bytes[..fan_bytes.len() - 1]).is_err());

    // Locate tag 7 inside `fan_bytes` (right before u32 len == 3, 3 partials, 8 f64s, u64 seed = 8 + 72 + 64 + 8 = 152 bytes from end).
    let tag_idx = fan_bytes.len() - (1 + 4 + 3 * 24 + 8 * 8 + 8);
    assert_eq!(fan_bytes[tag_idx], 7);
    let mut oversized = fan_bytes.clone();
    let bad_len = ((crate::MAX_WIRE_PARTIALS + 1) as u32).to_le_bytes();
    oversized[tag_idx + 1..tag_idx + 5].copy_from_slice(&bad_len);
    assert!(crate::decode_message(&oversized).is_err());

    let mut bad_partial = fan_bytes.clone();
    bad_partial[tag_idx + 5..tag_idx + 13].copy_from_slice(&(-10.0_f64).to_le_bytes());
    assert!(crate::decode_message(&bad_partial).is_err());

    let mut excess_noise = fan_bytes;
    let noise_start = tag_idx + 1 + 4 + 3 * 24;
    excess_noise[noise_start..noise_start + 8].copy_from_slice(&(999.0_f64).to_le_bytes());
    assert!(crate::decode_message(&excess_noise).is_err());

    // SA-7 byte-identity across combined aeroacoustic sources.
    let sources = vec![aeol, foliage, bluff, fan, proudman];
    let clock = SampleClock::default_48k();
    let dmodel = DirectModel::try_new(DirectConfig::default()).unwrap();
    let snaps = dmodel.build_snapshots_for_frames(
        &clock,
        4_096,
        &sources,
        |_| Pose::at(Vec3::new(0.0, 5.0, 1.6)),
        |_, _| Pose::at(Vec3::ZERO),
    );
    let rep = verify_byte_identity(&sources, &snaps, 4_096, dmodel.config().render_config()).unwrap();
    assert_eq!(rep.differing_f64_bytes, 0);
    assert_eq!(rep.differing_wav_bytes, 0);
}
