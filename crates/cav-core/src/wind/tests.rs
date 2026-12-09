//! Tests for [`super::AnalyticWind`] and [`super::WindField`] (`TASK-S6-33`), checking the
//! pre-registered criteria `WND-1` to `WND-5` in `docs/slices/S6/TASK-S6-33-report.md`, each with
//! paired failing control arms.

use super::*;
use crate::cadence::keyed;
use crate::recipe::banned_calls;
use crate::spectrum::{Complex, fft};
use crate::time::SPAN;

/// 64-bit FNV-1a digest over little-endian `u64` words (`portable::tests::fnv` convention).
fn fnv_words(words: impl IntoIterator<Item = u64>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in words {
        for i in 0..8 {
            h ^= (w >> (8 * i)) & 0xff;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// FNV-1a digest over a slice of `(velocity, phase_turns)` records by exact IEEE-754 `to_bits()`.
fn digest_records(records: &[([u64; 3], u64)]) -> u64 {
    fnv_words(records.iter().flat_map(|&([vx, vy, vz], ph)| [vx, vy, vz, ph]))
}

#[test]
fn wnd1_seekable_scrub_order_threads_and_time_spans_are_bit_identical() {
    let spec = WindSpec {
        seed: 0x2026_0633,
        direction: [3.0, 4.0],
        ground_z_m: 1.5,
        reference_height_m: 10.0,
        u_star_m_per_s: 0.65,
        ..WindSpec::default()
    };
    let wind = AnalyticWind::new(spec).expect("valid WindSpec");
    let dyn_field: &dyn WindField = &wind;

    let positions: Vec<Vec3> = (0..256u64)
        .map(|i| {
            let ux = unit(77, STREAM_WIND, 900, i);
            let uy = unit(77, STREAM_WIND, 901, i);
            let uz = unit(77, STREAM_WIND, 902, i);
            // Include ground/below-ground samples (`z <= 1.5 m`) and crown elevations up to 45 m.
            let z = if i % 16 == 0 { 1.0 } else { 1.5 + 43.5 * uz };
            Vec3::new(-120.0 + 240.0 * ux, -80.0 + 160.0 * uy, z)
        })
        .collect();

    let times: [Time; 16] = [
        Time::from_seconds(-100.25),
        Time::from_seconds(-0.125),
        Time::ZERO,
        Time::from_seconds(0.37),
        Time::from_seconds(12.875),
        Time::from_seconds(142.625),
        Time::from_seconds(SPAN - 0.125),
        Time::from_seconds(SPAN),
        Time::from_seconds(SPAN + 0.125),
        Time::new(3, 19.5),
        Time::new(-7, 44.25),
        Time::new(100, -123.75),
        Time::new(1_000, 0.0),
        Time::new(1_000, 12.375),
        Time::new(1_000, -512.125),
        Time::new(-1_000, 7.625),
    ];

    let total = positions.len() * times.len();
    let probe_mode = wind.u_harmonics()[17];
    let eval = |idx: usize| -> ([u64; 3], u64) {
        let x = positions[idx / times.len()];
        let t = times[idx % times.len()];
        let v = dyn_field.velocity(x, t);
        let ph = wind.harmonic_phase_turns(&probe_mode, x, t);
        ([v.x.to_bits(), v.y.to_bits(), v.z.to_bits()], ph.to_bits())
    };

    // 1. Forward order.
    let forward: Vec<([u64; 3], u64)> = (0..total).map(eval).collect();
    let forward_hash = digest_records(&forward);

    // 2. Reverse order.
    let mut reverse = vec![([0u64; 3], 0u64); total];
    for idx in (0..total).rev() {
        reverse[idx] = eval(idx);
    }
    assert_eq!(forward, reverse, "reverse scrub order must give identical bits");
    assert_eq!(forward_hash, digest_records(&reverse));

    // 3. Deterministic Fisher-Yates shuffled scrub order.
    let mut order: Vec<usize> = (0..total).collect();
    for i in (1..total).rev() {
        let j = (keyed(991, STREAM_WIND, 0, i as u64) as usize) % (i + 1);
        order.swap(i, j);
    }
    assert_ne!(order[..16], (0..16).collect::<Vec<_>>(), "shuffle is non-trivial");
    let mut shuffled = vec![([0u64; 3], 0u64); total];
    for &idx in &order {
        shuffled[idx] = eval(idx);
    }
    assert_eq!(forward, shuffled, "shuffled scrub order must give identical bits");
    assert_eq!(forward_hash, digest_records(&shuffled));

    // 4. Multi-threaded evaluation across 4 worker threads.
    let mut threaded = vec![([0u64; 3], 0u64); total];
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|lane| {
                scope.spawn(move || {
                    (0..total).skip(lane).step_by(4).map(|idx| (idx, eval(idx))).collect::<Vec<_>>()
                })
            })
            .collect();
        for handle in handles {
            for (idx, val) in handle.join().expect("worker joins") {
                threaded[idx] = val;
            }
        }
    });
    assert_eq!(forward, threaded, "4-thread evaluation must give identical bits");

    // 5. Equivalent `Time` representations of the same instant give identical bits.
    let x_test = Vec3::new(17.5, -23.0, 12.0);
    for (t_a, t_b) in [
        (Time::from_seconds(SPAN), Time::new(1, 0.0)),
        (Time::from_seconds(SPAN - 5.0), Time::new(1, -5.0)),
        (Time::from_seconds(-SPAN + 3.5), Time::new(-1, 3.5)),
    ] {
        assert_eq!(t_a, t_b);
        let va = wind.velocity(x_test, t_a);
        let vb = wind.velocity(x_test, t_b);
        assert_eq!(
            [va.x.to_bits(), va.y.to_bits(), va.z.to_bits()],
            [vb.x.to_bits(), vb.y.to_bits(), vb.z.to_bits()],
            "equivalent Time splits must produce identical velocity bits"
        );
        assert_eq!(
            wind.harmonic_phase_turns(&probe_mode, x_test, t_a).to_bits(),
            wind.harmonic_phase_turns(&probe_mode, x_test, t_b).to_bits()
        );
    }

    // 6. Dyadic-period harmonic at year 33 (`span = 1_000`, ~1.05e9 s) repeats bit-for-bit across
    //    whole periods, whereas naive `(f * t.seconds()).fract()` suffers catastrophic cancellation.
    let dyadic_mode = GustHarmonic {
        frequency_hz: 0.25, // period = 4.0 s (exact dyadic)
        bin_width_hz: 0.05,
        amplitude_m_per_s: 1.0,
        phase_turns: 0.125,
        streamwise_wavenumber_per_m: 0.25 / wind.advection_speed_m_per_s(),
        lateral_wavenumber_per_m: 0.0,
    };
    let t_year33 = Time::new(1_000, 3.25);
    let t_year33_plus_4p = t_year33 + 16.0; // +4 periods
    let ph_0 = wind.harmonic_phase_turns(&dyadic_mode, x_test, t_year33);
    let ph_4 = wind.harmonic_phase_turns(&dyadic_mode, x_test, t_year33_plus_4p);
    assert_eq!(
        ph_0.to_bits(),
        ph_4.to_bits(),
        "dyadic harmonic phase at year 33 must repeat to the bit after 4 periods"
    );

    // Control 1a: different seed, direction, or u_* changes the field digest.
    let other_seed = AnalyticWind::new(WindSpec { seed: spec.seed ^ 1, ..spec }).unwrap();
    let other_dir = AnalyticWind::new(WindSpec { direction: [4.0, 3.0], ..spec }).unwrap();
    let other_ustar = AnalyticWind::new(WindSpec { u_star_m_per_s: 0.70, ..spec }).unwrap();
    for (label, other) in [("seed^1", &other_seed), ("direction", &other_dir), ("u_star", &other_ustar)] {
        let recs: Vec<_> = (0..total)
            .map(|idx| {
                let x = positions[idx / times.len()];
                let t = times[idx % times.len()];
                let v = other.velocity(x, t);
                let ph = other.harmonic_phase_turns(&other.u_harmonics()[17], x, t);
                ([v.x.to_bits(), v.y.to_bits(), v.z.to_bits()], ph.to_bits())
            })
            .collect();
        assert_ne!(forward_hash, digest_records(&recs), "control ({label}) must change the digest");
    }

    // Control 1b: a stateful mutable-RNG gust evaluator fails the scrub-order test.
    let stateful_scrub = |visit_order: &[usize]| -> u64 {
        let mut rng_state = 0x1234_5678_9abc_def0u64;
        let mut out = vec![([0u64; 3], 0u64); total];
        for &idx in visit_order {
            rng_state = rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let jitter_turns = ((z >> 11) as f64) / ((1u64 << 53) as f64);
            let x = positions[idx / times.len()];
            let t = times[idx % times.len()];
            let base = wind.mean_velocity(x);
            let gust = wind.direction() * (0.5 * cos_turns(turns(0.4, t) + jitter_turns));
            let v = base + gust;
            out[idx] = ([v.x.to_bits(), v.y.to_bits(), v.z.to_bits()], jitter_turns.to_bits());
        }
        digest_records(&out)
    };
    let forward_indices: Vec<usize> = (0..total).collect();
    let reverse_indices: Vec<usize> = (0..total).rev().collect();
    assert_ne!(
        stateful_scrub(&forward_indices),
        stateful_scrub(&reverse_indices),
        "control: mutable-RNG gust variant must fail the reverse scrub-order test"
    );
    assert_ne!(
        stateful_scrub(&forward_indices),
        stateful_scrub(&order),
        "control: mutable-RNG gust variant must fail the shuffled scrub-order test"
    );

    // Control 1c: naive `(n * t.seconds()).fract()` loses > 20 bits (> 1e-7 turns) at year 33 (`span = 1_000`).
    let t_late = Time::new(1_000, 3.25);
    let phase_loss = [0.37, 1.13, 1.79, 2.71, 3.93]
        .into_iter()
        .map(|n| {
            let exact_turns = turns(n, t_late);
            let naive_prod = n * t_late.seconds();
            let naive_turns = naive_prod - naive_prod.round();
            let diff = naive_turns - exact_turns;
            (diff - diff.round()).abs()
        })
        .fold(0.0f64, f64::max);
    eprintln!(
        "WND-1: 4096-sample digest = {forward_hash:#018x}; year-33 naive f*t phase loss = {phase_loss:.3e} turns"
    );
    assert!(
        phase_loss > 1.0e-7,
        "control: naive f * t.seconds() at span=1000 must lose > 1e-7 turns (got {phase_loss:e} turns)"
    );
}

#[test]
fn wnd2a_modal_quadrature_matches_kaimal_within_five_percent() {
    let u_star = 0.60;
    let base_spec = WindSpec {
        seed: 42,
        direction: [1.0, 0.0],
        ground_z_m: 0.0,
        reference_height_m: 10.0,
        u_star_m_per_s: u_star,
        ..WindSpec::default()
    };

    // 1. Check total variance against the closed-form Kaimal antiderivative across 16 seeds.
    let mut worst_var_rel = 0.0f64;
    for seed in 0..16 {
        let wind = AnalyticWind::new(WindSpec { seed, ..base_spec }).unwrap();
        let f_min = wind.reduced_frequency(base_spec.min_frequency_hz);
        let f_max = wind.reduced_frequency(base_spec.max_frequency_hz);
        let exact_var = u_star * u_star * kaimal_u_variance_fraction(f_min, f_max);
        let modal_var: f64 =
            wind.u_harmonics().iter().map(|h| 0.5 * h.amplitude_m_per_s * h.amplitude_m_per_s).sum();
        let rel = (modal_var / exact_var - 1.0).abs();
        worst_var_rel = worst_var_rel.max(rel);
        assert!(rel <= 1.0e-8, "seed {seed}: total variance rel err {rel:e} > 1e-8");
    }

    // 2. Single-seed check across 12 log-spaced bands covering 0.01 .. 2.0 Hz:
    //    Partition the harmonics whose bins lie within 0.01 .. 2.0 Hz into 12 equal-count groups
    //    and compare `n_c * S_band / u_*^2` against `105 f_c / (1 + 33 f_c)^(5/3)` at each band's
    //    geometric centre `n_c = sqrt(n_lo * n_hi)`.
    let wind = AnalyticWind::new(base_spec).unwrap();
    let edges = log_bin_edges(base_spec.min_frequency_hz, base_spec.max_frequency_hz, base_spec.mode_count);
    let in_range: Vec<usize> =
        (0..base_spec.mode_count).filter(|&m| edges[m + 1] > 0.01 && edges[m] < 2.0).collect();
    let num_bands = 12usize;
    let mut worst_band_rel = 0.0f64;
    for b in 0..num_bands {
        let start = b * in_range.len() / num_bands;
        let end = (b + 1) * in_range.len() / num_bands;
        let m_first = in_range[start];
        let m_last = in_range[end - 1];
        let (band_lo, band_hi) = (edges[m_first], edges[m_last + 1]);
        let band_energy: f64 = (m_first..=m_last)
            .map(|m| {
                let a = wind.u_harmonics()[m].amplitude_m_per_s;
                0.5 * a * a
            })
            .sum();
        let s_mean = band_energy / (band_hi - band_lo);
        let n_centre = (band_lo * band_hi).sqrt();
        let measured_reduced = n_centre * s_mean / (u_star * u_star);
        let target_reduced = kaimal_u_reduced(wind.reduced_frequency(n_centre));
        let rel = (measured_reduced / target_reduced - 1.0).abs();
        worst_band_rel = worst_band_rel.max(rel);
        assert!(
            rel <= 0.05,
            "band {b} [{band_lo:.4}..{band_hi:.4} Hz]: measured {measured_reduced:.5} vs Kaimal {target_reduced:.5} ({:.2}% > 5%)",
            rel * 100.0
        );
    }

    // Control 2a-1: white/flat PSD (`S(n) = const` with identical total variance) misses Kaimal > 50%.
    let total_var: f64 =
        wind.u_harmonics().iter().map(|h| 0.5 * h.amplitude_m_per_s * h.amplitude_m_per_s).sum();
    let s_flat = total_var / (base_spec.max_frequency_hz - base_spec.min_frequency_hz);
    let mut worst_flat_rel = 0.0f64;
    let mut worst_wrong_exp_rel = 0.0f64;
    for b in 0..num_bands {
        let start = b * in_range.len() / num_bands;
        let end = (b + 1) * in_range.len() / num_bands;
        let (band_lo, band_hi) = (edges[in_range[start]], edges[in_range[end - 1] + 1]);
        let n_c = (band_lo * band_hi).sqrt();
        let f_c = wind.reduced_frequency(n_c);
        let target = kaimal_u_reduced(f_c);
        let flat_reduced = n_c * s_flat / (u_star * u_star);
        worst_flat_rel = worst_flat_rel.max((flat_reduced / target - 1.0).abs());
        // Control 2a-2: wrong denominator exponent `1.0` instead of `5/3` (`105 f / (1 + 33 f)`).
        let wrong_exp = 105.0 * f_c / (1.0 + 33.0 * f_c);
        if n_c >= 0.5 {
            worst_wrong_exp_rel = worst_wrong_exp_rel.max((wrong_exp / target - 1.0).abs());
        }
    }
    eprintln!(
        "WND-2a: total-variance err = {worst_var_rel:.3e}; worst 12-band modal err = {:.3}% (<= 5%); \
         controls: white = {:.1}%, wrong-exponent = {:.1}%",
        worst_band_rel * 100.0,
        worst_flat_rel * 100.0,
        worst_wrong_exp_rel * 100.0
    );
    assert!(worst_flat_rel > 0.50, "control: flat PSD must miss Kaimal by > 50% (got {worst_flat_rel})");
    assert!(
        worst_wrong_exp_rel > 0.40,
        "control: wrong exponent 1.0 must miss Kaimal by > 40% in 0.5..2 Hz (got {worst_wrong_exp_rel})"
    );
}

#[test]
fn wnd2b_time_series_fft_psd_matches_kaimal_within_five_percent() {
    // Sample `u(t) = velocity(x_ref, t) · d̂` directly through `WindField::velocity` at `f_s = 8 Hz`
    // (`dt = 0.125 s`, exact dyadic step, Nyquist `4 Hz == max_frequency_hz`, so zero Nyquist aliasing),
    // `N = 16 384` (`T = 2 048 s`, `df = 1 / 2048 ≈ 0.000488 Hz` so even the 0.01 Hz band resolves
    // adjacent log-modes), Hann-windowed one-sided FFT periodogram averaged across 96 seeded
    // realisations into 12 log-spaced bands spanning `0.01 .. 2.0 Hz`.
    let n_samples = 16_384usize;
    let dt = 0.125;
    let df = 1.0 / (n_samples as f64 * dt);
    let n_seeds = 96u64;
    let u_star = 0.60;
    let x_ref = Vec3::new(0.0, 0.0, DEFAULT_REFERENCE_HEIGHT_M);

    // Portable Hann window `w_j = 0.5 * (1 - cos(2π j / N))` and its power normalisation `Σ w_j²`.
    let window: Vec<f64> =
        (0..n_samples).map(|j| 0.5 * (1.0 - cos_turns(j as f64 / n_samples as f64))).collect();
    let window_power: f64 = window.iter().map(|w| w * w).sum();
    let psd_scale = (2.0 * dt) / window_power;

    let mut mean_psd = vec![0.0f64; n_samples / 2];
    let ref_wind = AnalyticWind::new(WindSpec {
        seed: 10_000,
        u_star_m_per_s: u_star,
        lateral_scale: 0.0,
        vertical_scale: 0.0,
        lateral_spread: 0.0,
        ..WindSpec::default()
    })
    .unwrap();

    std::thread::scope(|scope| {
        let window_ref = &window;
        let handles: Vec<_> = (0..4u64)
            .map(|lane| {
                scope.spawn(move || {
                    let mut partial = vec![0.0f64; n_samples / 2];
                    for seed in (lane..n_seeds).step_by(4) {
                        let wind = AnalyticWind::new(WindSpec {
                            seed: 10_000 + seed,
                            u_star_m_per_s: u_star,
                            lateral_scale: 0.0,
                            vertical_scale: 0.0,
                            lateral_spread: 0.0,
                            ..WindSpec::default()
                        })
                        .unwrap();
                        let dir = wind.direction();
                        let mut series: Vec<f64> = (0..n_samples)
                            .map(|j| wind.velocity(x_ref, Time::from_seconds(j as f64 * dt)).dot(dir))
                            .collect();
                        let mean = series.iter().sum::<f64>() / n_samples as f64;
                        for s in &mut series {
                            *s -= mean;
                        }
                        let input: Vec<Complex> =
                            series.iter().zip(window_ref).map(|(&s, &w)| Complex::new(s * w, 0.0)).collect();
                        let spec_fft = fft(&input);
                        for k in 1..n_samples / 2 {
                            partial[k] += (psd_scale * spec_fft[k].norm_squared()) / n_seeds as f64;
                        }
                    }
                    partial
                })
            })
            .collect();
        for handle in handles {
            for (acc, val) in mean_psd.iter_mut().zip(handle.join().expect("PSD worker joins")) {
                *acc += val;
            }
        }
    });

    // Compare across 12 log-spaced bands covering `0.01 .. 2.0 Hz`.
    let band_edges = log_bin_edges(0.01, 2.0, 12);
    let mut worst_fft_rel = 0.0f64;
    for b in 0..12 {
        let (lo, hi) = (band_edges[b], band_edges[b + 1]);
        let mut sum_meas = 0.0;
        let mut sum_targ = 0.0;
        let mut count = 0usize;
        for (k, &s_hat) in mean_psd.iter().enumerate().skip(1) {
            let nu = k as f64 * df;
            if nu >= lo && nu < hi {
                sum_meas += nu * s_hat / (u_star * u_star);
                sum_targ += kaimal_u_reduced(ref_wind.reduced_frequency(nu));
                count += 1;
            }
        }
        assert!(count >= 3, "band {b} [{lo}..{hi} Hz] has too few FFT bins ({count})");
        let meas_avg = sum_meas / count as f64;
        let targ_avg = sum_targ / count as f64;
        let rel = (meas_avg / targ_avg - 1.0).abs();
        worst_fft_rel = worst_fft_rel.max(rel);
        assert!(
            rel <= 0.05,
            "FFT band {b} [{lo:.4}..{hi:.4} Hz]: measured n*S_u/u*^2 = {meas_avg:.5} vs Kaimal {targ_avg:.5} ({:.2}% > 5%)",
            rel * 100.0
        );
    }

    // Also verify 3-D component orthogonality (`u'`, `v'`, `w'` uncorrelated across seeded realisations:
    // Kaimal's integral time scale at 10 m is ~8 s, so pooling 16 seeds x 1 024 samples gives > 1 000
    // independent eddies and standard error < 0.03).
    let mut sum_u2 = 0.0;
    let mut sum_v2 = 0.0;
    let mut sum_w2 = 0.0;
    let mut sum_uv = 0.0;
    let mut sum_uw = 0.0;
    let mut sum_vw = 0.0;
    for seed in 0..16u64 {
        let wind_3d =
            AnalyticWind::new(WindSpec { seed: 777 + seed, u_star_m_per_s: u_star, ..WindSpec::default() })
                .unwrap();
        for j in 0..1_024usize {
            let [gu, gv, gw] = wind_3d.gust_components(x_ref, Time::from_seconds(j as f64 * 0.5));
            sum_u2 += gu * gu;
            sum_v2 += gv * gv;
            sum_w2 += gw * gw;
            sum_uv += gu * gv;
            sum_uw += gu * gw;
            sum_vw += gv * gw;
        }
    }
    assert!(
        sum_u2 > sum_v2 && sum_v2 > sum_w2 && sum_w2 > 0.0,
        "surface-layer anisotropy: sigma_u > sigma_v > sigma_w > 0"
    );
    let corr_uv = (sum_uv / (sum_u2 * sum_v2).sqrt()).abs();
    let corr_uw = (sum_uw / (sum_u2 * sum_w2).sqrt()).abs();
    let corr_vw = (sum_vw / (sum_v2 * sum_w2).sqrt()).abs();
    eprintln!(
        "WND-2b: 96-seed 16384-pt FFT worst 12-band err = {:.2}% (<= 5%); |corr| uv={corr_uv:.3}, uw={corr_uw:.3}, vw={corr_vw:.3}",
        worst_fft_rel * 100.0
    );
    assert!(
        corr_uv <= 0.05 && corr_uw <= 0.05 && corr_vw <= 0.05,
        "components must be uncorrelated: ({corr_uv}, {corr_uw}, {corr_vw})"
    );

    // Control 2b-1: feeding a flat/white-PSD harmonic time series (matching total variance) through
    // the exact same Hann-window + `fft` + `psd_scale` + 12-band estimator fails the 5 % Kaimal gate.
    let total_var: f64 =
        ref_wind.u_harmonics().iter().map(|h| 0.5 * h.amplitude_m_per_s * h.amplitude_m_per_s).sum();
    let s_flat = total_var / (ref_wind.spec().max_frequency_hz - ref_wind.spec().min_frequency_hz);
    let mut flat_series: Vec<f64> = (0..n_samples)
        .map(|j| {
            let t = Time::from_seconds(j as f64 * dt);
            ref_wind
                .u_harmonics()
                .iter()
                .map(|h| {
                    let a_flat = (2.0 * s_flat * h.bin_width_hz).sqrt();
                    a_flat * cos_turns(turns(h.frequency_hz, t) + h.phase_turns)
                })
                .sum::<f64>()
        })
        .collect();
    let flat_mean = flat_series.iter().sum::<f64>() / n_samples as f64;
    for s in &mut flat_series {
        *s -= flat_mean;
    }
    let flat_input: Vec<Complex> =
        flat_series.iter().zip(&window).map(|(&s, &w)| Complex::new(s * w, 0.0)).collect();
    let flat_fft = fft(&flat_input);
    let mut worst_ctrl_fft_rel = 0.0f64;
    for b in 0..12 {
        let (lo, hi) = (band_edges[b], band_edges[b + 1]);
        let mut sum_meas = 0.0;
        let mut sum_targ = 0.0;
        let mut count = 0usize;
        for (k, c) in flat_fft.iter().enumerate().take(n_samples / 2).skip(1) {
            let nu = k as f64 * df;
            if nu >= lo && nu < hi {
                sum_meas += nu * (psd_scale * c.norm_squared()) / (u_star * u_star);
                sum_targ += kaimal_u_reduced(ref_wind.reduced_frequency(nu));
                count += 1;
            }
        }
        worst_ctrl_fft_rel =
            worst_ctrl_fft_rel.max(((sum_meas / count as f64) / (sum_targ / count as f64) - 1.0).abs());
    }
    assert!(
        worst_ctrl_fft_rel > 0.50,
        "control: flat-spectrum series through the FFT PSD estimator must miss Kaimal by > 50% (got {worst_ctrl_fft_rel})"
    );

    // Control 2b-2: if lateral `v'` reuses longitudinal `u'`'s keyed substream (`axis = 0`), the
    // orthogonality check (`|corr| <= 0.05`) fails with `|corr_uv| > 0.99`.
    let w_ctrl =
        AnalyticWind::new(WindSpec { seed: 777, u_star_m_per_s: u_star, ..WindSpec::default() }).unwrap();
    let (mut cu2, mut cv2, mut cuv) = (0.0, 0.0, 0.0);
    for j in 0..512usize {
        let t = Time::from_seconds(j as f64 * 0.5);
        let gu = w_ctrl.gust_components(x_ref, t)[0];
        let gv_shared_key: f64 = w_ctrl
            .u_harmonics()
            .iter()
            .zip(w_ctrl.v_harmonics())
            .map(|(hu, hv)| hv.amplitude_m_per_s * cos_turns(turns(hu.frequency_hz, t) + hu.phase_turns))
            .sum();
        cu2 += gu * gu;
        cv2 += gv_shared_key * gv_shared_key;
        cuv += gu * gv_shared_key;
    }
    let ctrl_corr_uv = (cuv / (cu2 * cv2).sqrt()).abs();
    assert!(
        ctrl_corr_uv > 0.90,
        "control: shared substream keys between u' and v' must fail |corr| <= 0.05 (got {ctrl_corr_uv})"
    );
}

#[test]
fn wnd3_frozen_turbulence_advection_delay_and_crosswind_coherence() {
    let spec = WindSpec::neutral_log_from_reference_speed(2026, [0.6, 0.8], 6.0, 10.0, 0.10)
        .expect("6 m/s at 10 m neutral log wind");
    let wind = AnalyticWind::new(spec).unwrap();
    assert!((wind.advection_speed_m_per_s() - 6.0).abs() <= 1.0e-12);

    let dir = wind.direction();
    let cross = wind.crosswind_direction();
    let z = 10.0;

    // 1a. Exact bit-identity from the origin `x_0 = (0, 0, z)` to `x_2 = x_0 + 32 m * X` when
    //     `U_adv = 8 m/s` and `t - Δt` (`Δt = 4.0 s`) are exact binary floats.
    let exact_wind = AnalyticWind::new(WindSpec {
        seed: 2026,
        direction: [1.0, 0.0],
        u_star_m_per_s: 0.50,
        profile: MeanProfile::PowerLaw { reference_speed_m_per_s: 8.0, exponent: 0.25, displacement_m: 0.0 },
        ..WindSpec::default()
    })
    .unwrap();
    let x_origin = Vec3::new(0.0, 0.0, z);
    let x_down_origin = Vec3::new(32.0, 0.0, z);
    for k in 0..64 {
        let t = Time::from_seconds(10.0 + 0.375 * f64::from(k));
        let g_down = exact_wind.gust_velocity(x_down_origin, t);
        let g_up_retarded = exact_wind.gust_velocity(x_origin, t - 4.0);
        assert_eq!(
            [g_down.x.to_bits(), g_down.y.to_bits(), g_down.z.to_bits()],
            [g_up_retarded.x.to_bits(), g_up_retarded.y.to_bits(), g_up_retarded.z.to_bits()],
            "origin-to-downwind dyadic Taylor advection must be bit-identical at step {k}"
        );
    }

    // 1b. Arbitrary off-origin tree pair `x_1` and `x_2 = x_1 + 24 m * d̂` under oblique `[0.6, 0.8]`
    //     neutral log wind (`U_adv = 6.0 m/s`, `Δt = 4.0 s`): agrees to <= 1e-12 m/s.
    let dx = 24.0;
    let lag_s = dx / wind.advection_speed_m_per_s();
    let x_1 = Vec3::new(13.4, -27.8, z);
    let x_2 = x_1 + dir * dx;
    let mut worst_adv_diff = 0.0f64;
    for k in 0..200 {
        let t = Time::from_seconds(-15.0 + 0.31 * f64::from(k));
        let diff = (wind.gust_velocity(x_2, t) - wind.gust_velocity(x_1, t - lag_s)).length();
        worst_adv_diff = worst_adv_diff.max(diff);
    }
    assert!(worst_adv_diff <= 1.0e-12, "off-origin Taylor advection error {worst_adv_diff:e} > 1e-12 m/s");

    // 1c. Discrete time-series cross-correlation peaks at `lag = Δx / U_adv = 4.0 s` (`40` steps at `dt = 0.1 s`).
    let dt = 0.10;
    let n_series = 2_000usize;
    let max_lag = 80isize;
    let u1: Vec<f64> =
        (0..n_series).map(|j| wind.gust_components(x_1, Time::from_seconds(j as f64 * dt))[0]).collect();
    let u2: Vec<f64> =
        (0..n_series).map(|j| wind.gust_components(x_2, Time::from_seconds(j as f64 * dt))[0]).collect();

    let cross_corr = |a: &[f64], b: &[f64], lag: isize| -> f64 {
        let mut num = 0.0;
        let mut ea = 0.0;
        let mut eb = 0.0;
        let margin = max_lag as usize;
        for (i, &ai) in a.iter().enumerate().take(a.len() - margin).skip(margin) {
            let bj = b[(i as isize + lag) as usize];
            num += ai * bj;
            ea += ai * ai;
            eb += bj * bj;
        }
        num / (ea * eb).sqrt()
    };

    let (best_lag, best_corr) = (-max_lag..=max_lag)
        .map(|lag| (lag, cross_corr(&u1, &u2, lag)))
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap();
    let expected_lag = (lag_s / dt).round() as isize; // +40 samples (u2 lags u1 by +4.0 s)
    assert!(
        (best_lag - expected_lag).abs() <= 1 && best_corr >= 0.999,
        "downwind cross-correlation must peak at lag {expected_lag} (got lag {best_lag}, r={best_corr})"
    );

    // Control 3a: without streamwise phase delay (`κ_u = 0`), peak correlation sits at lag 0 and fails.
    let no_delay_u = |x: Vec3, t: Time| -> f64 {
        let x_v = cross.dot(x);
        wind.u_harmonics()
            .iter()
            .map(|m| {
                let lat = m.lateral_wavenumber_per_m * x_v;
                m.amplitude_m_per_s
                    * cos_turns((turns(m.frequency_hz, t) - (lat - lat.round())) + m.phase_turns)
            })
            .sum()
    };
    let u1_nodelay: Vec<f64> =
        (0..n_series).map(|j| no_delay_u(x_1, Time::from_seconds(j as f64 * dt))).collect();
    let u2_nodelay: Vec<f64> =
        (0..n_series).map(|j| no_delay_u(x_2, Time::from_seconds(j as f64 * dt))).collect();
    let (ctrl_lag, _) = (-max_lag..=max_lag)
        .map(|lag| (lag, cross_corr(&u1_nodelay, &u2_nodelay, lag)))
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap();
    assert_eq!(ctrl_lag, 0, "control: zero streamwise phase delay peaks at lag 0");
    assert!((ctrl_lag - expected_lag).abs() > 1, "control must fail the downwind lag criterion");

    // 2. Cross-wind spatial coherence: nearby branches (`Δy = 0.5 m`) stay coherent (`r >= 0.85`),
    //    while trees across the street (`Δy = 50 m`) decorrelate (`|r| <= 0.25`).
    let corr_crosswind = |w: &AnalyticWind, dy: f64| -> f64 {
        let p_a = x_1;
        let p_b = x_1 + cross * dy;
        let mut num = 0.0;
        let mut ea = 0.0;
        let mut eb = 0.0;
        for j in 0..2_000 {
            let t = Time::from_seconds(j as f64 * 0.2);
            let ua = w.gust_components(p_a, t)[0];
            let ub = w.gust_components(p_b, t)[0];
            num += ua * ub;
            ea += ua * ua;
            eb += ub * ub;
        }
        num / (ea * eb).sqrt()
    };
    let r_crown = corr_crosswind(&wind, 0.5);
    let r_town = corr_crosswind(&wind, 50.0);
    assert!(r_crown >= 0.85, "within-crown cross-wind correlation at 0.5 m must be >= 0.85 (got {r_crown})");
    assert!(r_town.abs() <= 0.25, "town-scale cross-wind correlation at 50 m must be <= 0.25 (got {r_town})");

    // Control 3b: `lateral_spread = 0.0` leaves trees 50 m apart cross-wind locked at `r = 1.0`.
    let plane_wave_wind = AnalyticWind::new(WindSpec { lateral_spread: 0.0, ..spec }).unwrap();
    let r_plane_50m = corr_crosswind(&plane_wave_wind, 50.0);
    eprintln!(
        "WND-3: off-origin Taylor diff = {worst_adv_diff:.3e} m/s; peak lag = {best_lag} samples ({:.2} s, r={best_corr:.6}); \
         cross-wind r(0.5 m) = {r_crown:.3}, r(50 m) = {r_town:+.3} (control lateral_spread=0: {r_plane_50m:.3})",
        best_lag as f64 * dt
    );
    assert!(
        (r_plane_50m - 1.0).abs() < 1.0e-12 && r_plane_50m > 0.25,
        "control: lateral_spread=0 must fail the 50 m cross-wind decorrelation gate"
    );
}

#[test]
fn wnd4_vertical_shear_profiles_calm_limits_and_parameter_validation() {
    // 1. Calm air (`AnalyticWind::calm` and `CalmWind`) yields exact `+0.0` bits everywhere.
    let calm = AnalyticWind::calm();
    assert!(calm.u_harmonics().is_empty() && calm.v_harmonics().is_empty() && calm.w_harmonics().is_empty());
    for z in [-10.0, 0.0, 0.05, 10.0, 100.0] {
        let p = Vec3::new(4.0, -9.0, z);
        let t = Time::from_seconds(37.5);
        let v = calm.velocity(p, t);
        assert_eq!([v.x.to_bits(), v.y.to_bits(), v.z.to_bits()], [0, 0, 0]);
        assert_eq!(CalmWind.velocity(p, t), Vec3::ZERO);
    }

    // 2. Log-law profile: vanishes at/below `ground_z + d_0 + z_0` (and gusts vanish at/below `ground_z + d_0`),
    //    matches `(u_* / κ) ln((z - d_0) / z_0)` to <= 1e-14 relative, and grows strictly monotonically with `z`.
    let log_spec = WindSpec {
        ground_z_m: 2.0,
        reference_height_m: 12.0,
        u_star_m_per_s: 0.48,
        profile: MeanProfile::LogLaw { roughness_length_m: 0.20, displacement_m: 1.0 },
        ..WindSpec::default()
    };
    let log_wind = AnalyticWind::new(log_spec).unwrap();
    // Underground / below displacement (`z <= 3.0 m`): mean AND gust are exact zero.
    for z in [-5.0, 2.0, 3.0] {
        let v = log_wind.velocity(Vec3::new(1.0, 2.0, z), Time::from_seconds(5.0));
        assert_eq!(v, Vec3::ZERO, "no wind at or below ground + displacement (z={z})");
    }
    // Below `ground + d_0 + z_0` (`z = 3.19 m < 3.20 m`), mean speed is exact 0.0; and with exact
    // binary `z_0 = 0.25 m`, `z = 3.25 m` (`3.25 - 2.0 - 1.0 == 0.25` exact in IEEE 754) is exact 0.0.
    assert_eq!(log_wind.mean_speed_at_z(3.19), 0.0);
    let dyadic_log = AnalyticWind::new(WindSpec {
        profile: MeanProfile::LogLaw { roughness_length_m: 0.25, displacement_m: 1.0 },
        ..log_spec
    })
    .unwrap();
    assert_eq!(dyadic_log.mean_speed_at_z(3.25), 0.0);

    let mut prev_u = 0.0;
    for h_above_d0 in [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0, 200.0] {
        let z = 3.0 + h_above_d0;
        let u = log_wind.mean_speed_at_z(z);
        let exact = (0.48 / VON_KARMAN) * (h_above_d0 / 0.20_f64).ln();
        let rel = (u / exact - 1.0).abs();
        assert!(rel <= 1.0e-14, "LogLaw at z={z}: got {u}, exact {exact} (rel {rel:e})");
        assert!(u > prev_u, "LogLaw must grow strictly with height: {u} <= {prev_u} at z={z}");
        prev_u = u;
    }

    // 3. Power-law profile with `u_* = 0` (steady laminar shear, zero gusts) and `u_* > 0`:
    let pow_spec = WindSpec {
        ground_z_m: 0.0,
        reference_height_m: 10.0,
        u_star_m_per_s: 0.0,
        profile: MeanProfile::PowerLaw { reference_speed_m_per_s: 8.0, exponent: 0.22, displacement_m: 0.5 },
        ..WindSpec::default()
    };
    let pow_wind = AnalyticWind::new(pow_spec).unwrap();
    assert_eq!(pow_wind.mean_speed_at_z(0.5), 0.0);
    let mut prev_pow = 0.0;
    for z in [0.75, 1.5, 5.0, 10.0, 25.0, 80.0, 200.0] {
        let u = pow_wind.mean_speed_at_z(z);
        let exact = 8.0 * ((z - 0.5) / 9.5_f64).powf(0.22);
        let rel = (u / exact - 1.0).abs();
        assert!(rel <= 1.0e-14, "PowerLaw at z={z}: got {u}, exact {exact} (rel {rel:e})");
        assert!(u > prev_pow, "PowerLaw must grow strictly with height");
        assert_eq!(pow_wind.gust_velocity(Vec3::new(0.0, 0.0, z), Time::from_seconds(9.0)), Vec3::ZERO);
        prev_pow = u;
    }

    // Control 4a: zero shear exponent (`exponent = 0.0`) is flat and fails strict vertical shear monotonicity.
    let flat_wind = AnalyticWind::new(WindSpec {
        profile: MeanProfile::PowerLaw { reference_speed_m_per_s: 8.0, exponent: 0.0, displacement_m: 0.0 },
        ..pow_spec
    })
    .unwrap();
    assert_eq!(
        flat_wind.mean_speed_at_z(20.0),
        flat_wind.mean_speed_at_z(2.0),
        "control: exponent=0 uniform wind must not pass strict vertical shear monotonicity"
    );

    // 4. Invalid specs are refused with descriptive `WindError` messages.
    let base = WindSpec::default();
    let invalid_cases: &[(&str, WindSpec)] = &[
        ("zero direction", WindSpec { direction: [0.0, 0.0], ..base }),
        ("NaN direction", WindSpec { direction: [f64::NAN, 1.0], ..base }),
        ("non-finite ground_z", WindSpec { ground_z_m: f64::INFINITY, ..base }),
        ("negative u_star", WindSpec { u_star_m_per_s: -0.1, ..base }),
        ("huge u_star", WindSpec { u_star_m_per_s: 150.0, ..base }),
        ("NaN u_star", WindSpec { u_star_m_per_s: f64::NAN, ..base }),
        (
            "z_0 <= 0",
            WindSpec {
                profile: MeanProfile::LogLaw { roughness_length_m: 0.0, displacement_m: 0.0 },
                ..base
            },
        ),
        (
            "negative z_0",
            WindSpec {
                profile: MeanProfile::LogLaw { roughness_length_m: -0.05, displacement_m: 0.0 },
                ..base
            },
        ),
        (
            "negative displacement",
            WindSpec {
                profile: MeanProfile::LogLaw { roughness_length_m: 0.1, displacement_m: -0.1 },
                ..base
            },
        ),
        (
            "z_ref - d_0 <= z_0",
            WindSpec {
                reference_height_m: 1.0,
                profile: MeanProfile::LogLaw { roughness_length_m: 0.5, displacement_m: 0.6 },
                ..base
            },
        ),
        (
            "PowerLaw zero speed with gusts",
            WindSpec {
                u_star_m_per_s: 0.5,
                profile: MeanProfile::PowerLaw {
                    reference_speed_m_per_s: 0.0,
                    exponent: 0.2,
                    displacement_m: 0.0,
                },
                ..base
            },
        ),
        (
            "PowerLaw negative exponent",
            WindSpec {
                profile: MeanProfile::PowerLaw {
                    reference_speed_m_per_s: 5.0,
                    exponent: -0.1,
                    displacement_m: 0.0,
                },
                ..base
            },
        ),
        ("zero modes", WindSpec { mode_count: 0, ..base }),
        ("too many modes", WindSpec { mode_count: MAX_WIND_MODES + 1, ..base }),
        ("min_frequency <= 0", WindSpec { min_frequency_hz: 0.0, ..base }),
        (
            "subnormal/tiny min_frequency 1e-308",
            WindSpec {
                min_frequency_hz: 1.0e-308,
                max_frequency_hz: 100.0,
                mode_count: MAX_WIND_MODES,
                ..base
            },
        ),
        (
            "tiny z_0 1e-308",
            WindSpec {
                reference_height_m: 100.0,
                profile: MeanProfile::LogLaw { roughness_length_m: 1.0e-308, displacement_m: 0.0 },
                ..base
            },
        ),
        (
            "PowerLaw tiny speed 1e-308 with gusts",
            WindSpec {
                u_star_m_per_s: 0.5,
                profile: MeanProfile::PowerLaw {
                    reference_speed_m_per_s: 1.0e-308,
                    exponent: 0.2,
                    displacement_m: 0.0,
                },
                ..base
            },
        ),
        (
            "LogLaw tiny u_star yielding U_adv < 1e-3 m/s",
            WindSpec {
                u_star_m_per_s: 1.0e-9,
                profile: MeanProfile::LogLaw { roughness_length_m: 0.1, displacement_m: 0.0 },
                ..base
            },
        ),
        ("huge ground_z", WindSpec { ground_z_m: 1.0e20, ..base }),
        ("huge reference_height", WindSpec { reference_height_m: 1.0e9, ..base }),
        ("max_frequency <= min_frequency", WindSpec { min_frequency_hz: 2.0, max_frequency_hz: 2.0, ..base }),
        ("negative lateral_scale", WindSpec { lateral_scale: -1.0, ..base }),
        ("negative vertical_scale", WindSpec { vertical_scale: -0.1, ..base }),
        ("negative lateral_spread", WindSpec { lateral_spread: -0.5, ..base }),
    ];
    for (why, bad) in invalid_cases {
        let err = AnalyticWind::new(*bad).expect_err(why);
        assert!(!err.to_string().is_empty(), "{why}: error text must be non-empty");
    }
    assert!(
        WindSpec::neutral_log_from_reference_speed(1, [1.0, 0.0], 6.0, 100.0, 1.0e-308).is_err(),
        "neutral_log_from_reference_speed must refuse tiny roughness_length_m = 1e-308"
    );
    // Extreme finite query position (`1e308`) stays finite (no `+inf - inf = NaN`).
    let v_extreme = log_wind.velocity(Vec3::new(1.0e308, -1.0e308, 1.0e308), Time::ZERO);
    assert!(v_extreme.x.is_finite() && v_extreme.y.is_finite() && v_extreme.z.is_finite());
}

#[test]
fn wnd5_wind_module_calls_no_platform_transcendentals_or_mul_add() {
    let source = include_str!("../wind.rs");
    let hits = banned_calls(source);
    assert!(
        hits.is_empty(),
        "wind.rs must use cav_core::portable and cav_core::trig only, found platform calls: {hits:?}"
    );
    // Control: the same scanner catches `.ln()`, `.powf()` and `.mul_add()`.
    let control = banned_calls(
        "fn bad(x: f64, a: f64, b: f64, c: f64) -> f64 { x.ln() + x.powf(1.67) + a.mul_add(b, c) }",
    );
    assert_eq!(control.len(), 3, "control must flag ln, powf and mul_add: {control:?}");
}
