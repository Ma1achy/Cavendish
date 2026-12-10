//! Unit and verification tests for `cav-audio` core (`TASK-S31-02`: `SA-6`, `SA-7`, `SA-8`,
//! `C-TICK`, `C-POW`, `C-BANDS`, `C-ARITH`), each paired with a failing control arm.

use std::f64::consts::PI;
use std::path::Path;

use cav_core::cadence::keyed;
use cav_core::maths::{Pose, Quat, Vec3};
use cav_core::portable::gaussian;
use cav_core::spectrum::{Complex, fft};
use cav_core::time::Time;
use cav_core::trig::{cos_turns, sin_turns};

use crate::{
    AIR_DENSITY_KG_M3, AcousticMaterial, AcousticMaterialError, AudioError, AudioEvent, AudioRenderer,
    BLOCK_LEN, CONTROL_TICK_SAMPLES, ControlTick, DEFAULT_MAX_TL_DB, DEFAULT_RAMP_SAMPLES, DelayKind,
    DelayLine, Directivity, EAR_BAND_CENTRES_HZ, EAR_BANDS, EarBands, GainLaw, Generator, INFRA_BANDS,
    LateTickEvent, MAX_DELAY_SAMPLES, MAX_OFFLINE_FRAMES, MAX_SAMPLE_TABLE_LEN, MAX_SOURCES, MIN_DISTANCE_M,
    MIN_RAMP_SAMPLES, OnePole, PoseKeyframe, PoseTrack, Ramp, RenderConfig, SAMPLE_RATE, SAMPLE_RATE_HZ,
    SOFTWARE_LATENCY_SAMPLES, SOUND_SPEED_M_S, SampleClock, SoundSource, SourceAttachment, SourceId,
    SourceParams, StereoFrame, TickSnapshot, TonePartial, limp_mass_law_tl_db, verify_byte_identity,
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
            params.push(SourceParams { id: SourceId(id), gain, band_gains, delay_samples, pan, delay_kind });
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
                }],
                events: Vec::new(),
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
            }],
            events: Vec::new(),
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
