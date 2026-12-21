use super::flood::{
    FloodEdit, FloodFillVolume, det_pow_f64, evaluate_error_stats, level_irradiance, octahedral_reach_ratio,
};
use super::tests::{PITCH, Rng, TestField, build, params};

#[test]
fn t15_incremental_two_queue_equals_from_scratch_bit_for_bit_over_100_random_edits() {
    let size = [20, 20, 20];
    let mut vol = FloodFillVolume::standard(size);
    let mut rng = Rng(0x2026_1206_5151_0014);

    // Seed an initial set of emitters and occluders.
    let initial = vec![
        FloodEdit { cell: [5, 5, 5], solid: true, emit: [15, 10, 4] },
        FloodEdit { cell: [14, 12, 8], solid: true, emit: [3, 15, 12] },
        FloodEdit { cell: [9, 9, 9], solid: true, emit: [0, 0, 0] },
        FloodEdit { cell: [9, 10, 9], solid: true, emit: [0, 0, 0] },
    ];
    vol.apply_edits(&initial);
    assert_eq!(vol.levels(), vol.rebuild_from_scratch().levels(), "initial seed matches");

    for step in 0..120u32 {
        let count = if step % 7 == 0 { 3 } else { 1 };
        let mut edits = Vec::with_capacity(count);
        for _ in 0..count {
            let cell = [
                rng.below(size[0] as u64) as usize,
                rng.below(size[1] as u64) as usize,
                rng.below(size[2] as u64) as usize,
            ];
            let kind = rng.below(5);
            let edit = match kind {
                // Add / brighten emitter (solid lamp).
                0 => FloodEdit {
                    cell,
                    solid: true,
                    emit: [(rng.below(15) + 1) as u8, (rng.below(15) + 1) as u8, (rng.below(15) + 1) as u8],
                },
                // Remove emitter (back to open air).
                1 => FloodEdit { cell, solid: false, emit: [0, 0, 0] },
                // Recolour emitter (partially increase/decrease channels independently).
                2 => FloodEdit {
                    cell,
                    solid: rng.below(2) == 0,
                    emit: [rng.below(16) as u8, rng.below(16) as u8, rng.below(16) as u8],
                },
                // Place solid occluder (covers / blocks light).
                3 => FloodEdit { cell, solid: true, emit: [0, 0, 0] },
                // Remove solid occluder (opens air path).
                _ => FloodEdit { cell, solid: false, emit: [0, 0, 0] },
            };
            edits.push(edit);
        }
        vol.apply_edits(&edits);
        let expected = vol.rebuild_from_scratch();
        assert_eq!(
            vol.levels(),
            expected.levels(),
            "incremental two-queue BFS must match from-scratch bit for bit at edit {step}"
        );
    }

    // Paired failing control (`T15`): add-only queue leaves ghost light after a lamp is removed.
    let mut control = FloodFillVolume::standard([17, 17, 17]);
    control.set_cell([8, 8, 8], true, [15, 12, 8]);
    assert!(control.level_at([12, 8, 8])[0] > 0);
    control.add_only_control = true;
    control.set_cell([8, 8, 8], false, [0, 0, 0]);
    let oracle = control.rebuild_from_scratch();
    assert_eq!(oracle.level_at([12, 8, 8]), [0, 0, 0], "oracle has zero light after lamp removal");
    assert!(
        control.level_at([12, 8, 8])[0] > 0,
        "add-only control MUST leave ghost light after lamp removal"
    );
    assert_ne!(control.levels(), oracle.levels());
}

#[test]
fn t15_audit_octahedral_reach_rms_log_leak_and_error_stats_within_5_percent() {
    // 1. Audit B (`docs/research/emissive-light/emissive_audit.out.txt` lines 9-12):
    //    level0 = 20, drop = 1 -> axis reach 19, diagonal reach 10.39, axis/diag = 1.828.
    let ratio_20 = octahedral_reach_ratio(20, 1);
    let recorded_audit_ratio = 1.828;
    let rel_ratio_err = (ratio_20 - recorded_audit_ratio).abs() / recorded_audit_ratio;
    assert!(
        rel_ratio_err <= 0.05,
        "octahedral reach ratio {ratio_20:.4} vs recorded {recorded_audit_ratio:.4} ({:.2}%)",
        rel_ratio_err * 100.0
    );

    // Best-scaled RMS log error vs 1/r^2 for r in [1, 12] at level0 = 20 (`emissive_audit.out.txt` = 0.369).
    let n = 41usize;
    let mut single = FloodFillVolume::new([n, n, n], 20, 1);
    single.set_cell([20, 20, 20], true, [20, 0, 0]);
    let mut log_diffs = Vec::new();
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let lvl = single.level_at([x, y, z])[0];
                if lvl == 0 {
                    continue;
                }
                let dx = x as f64 - 20.0;
                let dy = y as f64 - 20.0;
                let dz = z as f64 - 20.0;
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                if (1.0..=12.0).contains(&d) {
                    let disp = det_pow_f64(0.8, 20 - lvl);
                    let truth = 1.0 / (d * d);
                    log_diffs.push(disp.ln() - truth.ln());
                }
            }
        }
    }
    let mean_log_diff = log_diffs.iter().sum::<f64>() / log_diffs.len() as f64;
    let rms_log = (log_diffs.iter().map(|d| (d - mean_log_diff) * (d - mean_log_diff)).sum::<f64>()
        / log_diffs.len() as f64)
        .sqrt();
    let recorded_rms_log = 0.369;
    let rel_rms_err = (rms_log - recorded_rms_log).abs() / recorded_rms_log;
    assert!(
        rel_rms_err <= 0.05,
        "RMS log error {rms_log:.4} vs recorded {recorded_rms_log:.4} ({:.2}%)",
        rel_rms_err * 100.0
    );

    // 1-cell hole wall leak (`emissive_audit.out.txt` line 12: level 14 through hole, level 8 off-line).
    let mut wall = FloodFillVolume::new([n, n, n], 20, 1);
    let mut edits = vec![FloodEdit { cell: [20, 20, 20], solid: true, emit: [20, 0, 0] }];
    for z in 0..n {
        for y in 0..n {
            if !(y == 20 && z == 20) {
                edits.push(FloodEdit { cell: [22, y, z], solid: true, emit: [0, 0, 0] });
            }
        }
    }
    wall.apply_edits(&edits);
    assert_eq!(wall.level_at([26, 20, 20])[0], 14);
    assert_eq!(wall.level_at([26, 26, 20])[0], 8);

    // 2. Fixed benchmark scene against exact `LightScene` reference (`E_MIN = 2^-10 * pi`):
    //    32³ room with a partition wall at x = 14 having a 1-cell hole at (14, 16, 16), and a
    //    single coloured lamp at (11, 16, 16) so flood fill leaks behind the wall where the
    //    reference leaves cells below `E_MIN` (`T15`).
    //    Note: `FloodFillVolume::standard` uses `max_level = 15`, whereas the audit table's
    //    octahedral reach ratio (`1.828`) used `max_level = 20` (`octahedral_max_level = 20` here;
    //    `standard` `max_level = 15` gives `14 / (4 * sqrt(3)) = 2.020726`).
    assert!((octahedral_reach_ratio(15, 1) - 14.0 / (4.0 * 3.0f64.sqrt())).abs() < 1e-6);
    let side = 32usize;
    let mut field = TestField::default();
    let mut flood = FloodFillVolume::standard([side, side, side]);
    let mut flood_edits = Vec::new();
    for z in 0..side {
        for y in 0..side {
            if !(y == 16 && z == 16) {
                field.block.insert([14, y as i64, z as i64]);
                flood_edits.push(FloodEdit { cell: [14, y, z], solid: true, emit: [0, 0, 0] });
            }
        }
    }
    let lamp = [11usize, 16, 16];
    let rad = [4.0, 2.0, 0.5];
    field.lamp([lamp[0] as i64, lamp[1] as i64, lamp[2] as i64], rad, false);
    flood_edits.push(FloodEdit { cell: lamp, solid: true, emit: [15, 12, 8] });
    flood.apply_edits(&flood_edits);

    let built = build(field);
    let scene = built.scene(params());

    let peak = [4.0, 2.0, 0.5];
    let stats = evaluate_error_stats(&flood, peak, 20, |cell| {
        let p = [0, 1, 2].map(|a| (cell[a] as f64 + 0.5) * PITCH);
        let cube = scene.ambient_cube(p);
        let mut best = [0.0f64; 3];
        for face in &cube.faces {
            for c in 0..3 {
                best[c] = best[c].max(face[c]);
            }
        }
        best
    });
    eprintln!(
        "T15_BENCH_STATS octahedral_reach_ratio={:.6} lit_below_e_min_share={:.6} mean_log2_error={:.6} flood_lit={} mutually_lit={}",
        stats.octahedral_reach_ratio,
        stats.lit_below_e_min_share,
        stats.mean_log2_error,
        stats.flood_lit_cells,
        stats.mutually_lit_cells,
    );

    // Recorded benchmark values (32³ 1-cell hole room, `E_MIN = 2^-10 * pi`):
    // every recorded statistic reproduced within 5 % (`T15`).
    let assert_within_5_pct = |name: &str, got: f64, recorded: f64| {
        let rel = (got - recorded).abs() / recorded.max(1e-9);
        assert!(rel <= 0.05, "{name}: {got:.6} vs recorded {recorded:.6} ({:.2}% > 5%)", rel * 100.0);
    };
    assert_within_5_pct("octahedral_reach_ratio", stats.octahedral_reach_ratio, 1.828276);
    assert_within_5_pct("lit_below_e_min_share", stats.lit_below_e_min_share, 0.211301);
    assert_within_5_pct("mean_log2_error", stats.mean_log2_error, 1.981047);

    // Control C (`emissive_audit.out.txt` line 13): component-wise `max()` of two distinct
    // coloured emitters (`[20, 14, 0]` vs `[14, 20, 0]`, distance 4 and 6) misses linear RGB
    // channel summation significantly (20..50 % error depending on overlapping flux balance).
    let mut asym_a = FloodFillVolume::new([33, 33, 33], 20, 1);
    let mut asym_b = FloodFillVolume::new([33, 33, 33], 20, 1);
    asym_a.set_cell([12, 16, 16], true, [20, 14, 0]);
    asym_b.set_cell([20, 16, 16], true, [14, 20, 0]);
    let mut asym_max = FloodFillVolume::new([33, 33, 33], 20, 1);
    asym_max.apply_edits(&[
        FloodEdit { cell: [12, 16, 16], solid: true, emit: [20, 14, 0] },
        FloodEdit { cell: [20, 16, 16], solid: true, emit: [14, 20, 0] },
    ]);
    let recv = [16, 16, 16];
    let max_rgb = asym_max.level_at(recv);
    let ea = asym_a.level_at(recv);
    let eb = asym_b.level_at(recv);
    let max_red = level_irradiance(max_rgb[0], 20, 1.0);
    let sum_red = level_irradiance(ea[0], 20, 1.0) + level_irradiance(eb[0], 20, 1.0);
    let asym_err = (max_red - sum_red).abs() / sum_red;
    assert!(
        asym_err > 0.20 && asym_err <= 0.50,
        "distinct-colour max() overlap error {asym_err:.4} expected in (0.20, 0.50]"
    );

    // Control B: drop_per_step = 2 instead of 1 alters reach and error stats well past 5%.
    let mut drop2 = FloodFillVolume::new([side, side, side], 15, 2);
    drop2.apply_edits(&flood_edits);
    let stats_drop2 = evaluate_error_stats(&drop2, peak, 20, |cell| {
        let p = [0, 1, 2].map(|a| (cell[a] as f64 + 0.5) * PITCH);
        let cube = scene.ambient_cube(p);
        let mut best = [0.0f64; 3];
        for face in &cube.faces {
            for c in 0..3 {
                best[c] = best[c].max(face[c]);
            }
        }
        best
    });
    assert!(
        (stats_drop2.mean_log2_error - stats.mean_log2_error).abs() / stats.mean_log2_error.max(1e-6) > 0.05
            || (stats_drop2.lit_below_e_min_share - stats.lit_below_e_min_share).abs()
                / stats.lit_below_e_min_share.max(1e-6)
                > 0.05,
        "drop = 2 control must deviate from drop = 1 statistics by > 5%"
    );

    // Verify level_irradiance monotonic and bounded.
    assert_eq!(level_irradiance(0, 15, 8.0), 0.0);
    assert!((level_irradiance(15, 15, 8.0) - 8.0).abs() < 1e-12);
}
