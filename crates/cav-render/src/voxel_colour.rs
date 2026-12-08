//! Voxel colour on the CPU: the Rust twin of `voxel_colour.wgsl` (TASK-S21-05), the beauty look's
//! variation of a material's colour over the cells it fills.
//!
//! A material's `colour_rule` ([`cav_sim::materials::ColourRuleSpec`]) says how much its lightness
//! jitters from cell to cell and whether it blends towards another material's colour by height
//! and by face. The renderer turns the rules into a table ([`cav_sim::materials::colour_rules`],
//! [`crate::world::colour_rules_table`]) and the fragment shader reads it at draw time, from the
//! cell the fragment is on; nothing is stored per cell. This module is the same arithmetic in `f32`
//! in the same order, so that the tests can hold the design (the hash, the bounds, the blend) on the
//! CPU, and a GPU test holds the shader to it on the owner's machine.
//!
//! Units and frames: colours are linear-light RGB (`[r, g, b]`, 0 to 1); heights are metres above
//! the world's origin plane (z, up); a cell is `[x, y, z]`, its index in its brick (0 to 31 each),
//! and `brick` is the slot's stable hash (`world::slot_brick_hash`: the brick's key and level).
//!
//! # Criteria, written before any measurement
//!
//! 1. **The hash is a pure function of the cell.** The same `(brick, cell)` gives the same number
//!    every time; the numbers of a brick's 32 768 cells are spread evenly over `[0, 1)` (mean within
//!    0.01 of ½, every tenth of the range holding within 15 % of its share); a change of any one
//!    coordinate, or of the brick, changes the number (no axis ignored). *Controls:* a hash that
//!    ignores `z`, and one that ignores the brick, fail the same checks.
//! 2. **The jitter is bounded, keeps the hue and falls with the level.** The factor is in
//!    `[1 − j/2, 1 + j/2)` at level 0 and `1 + (h − ½) j / (1 + level)` at a level, so the extreme
//!    shrinks as `1 / (1 + level)`; the ratios of the colour's channels are unchanged to 1e-6; with
//!    `j = 0` the colour is the base, bit for bit. *Control:* a fade that is not applied exceeds the
//!    level's bound.
//! 3. **The blend follows the height and the face.** Below the range's start the colour is the
//!    material's own, above its end the target's, and half way (the range's middle) the plain
//!    average; faces the rule excludes keep the material's own colour at any height. *Controls:* the
//!    face sets swapped colour the other faces.
//! 4. **No rule is the identity.** A material whose rows are zero, or a world with no rule, gives
//!    its base colour bit for bit in every face, height and level.

/// The rows of one material in the GPU's table ([`cav_sim::materials::colour_rules`]): its jitter,
/// its blend target (the index plus one, 0 for none), the height range, and its flags.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    /// The first row, `[jitter, target + 1, height from, height to]`.
    pub row0: [f32; 4],
    /// The second row, `[flags, 0, 0, 0]`: bit 0 a height range; `(flags >> 1) & 3` the faces
    /// (0 all, 1 those not facing up, 2 those facing up).
    pub row1: [f32; 4],
}

impl Rule {
    /// The rule of material `index` in a table of [`cav_sim::materials::colour_rules`]'s rows (the
    /// identity past the end, as the GPU's zero-padded table is).
    #[must_use]
    pub fn of(table: &[[f32; 4]], index: usize) -> Self {
        let row = |i: usize| table.get(i).copied().unwrap_or([0.0; 4]);
        Self { row0: row(2 * index), row1: row(2 * index + 1) }
    }
}

/// PCG's output step over a word (`vc_pcg`).
#[must_use]
pub fn pcg(v: u32) -> u32 {
    let mut x = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
    (x >> 22) ^ x
}

/// A number in `[0, 1)` from a cell's place (`vc_cell_unit`): `brick` is the slot's stable hash and
/// `cell` the cell's index in the brick, each 0 to 31.
#[must_use]
pub fn cell_unit(brick: u32, cell: [u32; 3]) -> f32 {
    let index = cell[0] + 32 * cell[1] + 1024 * cell[2];
    let h = pcg(brick ^ pcg(index));
    (h >> 8) as f32 / 16_777_216.0
}

/// `smoothstep(e0, e1, x)` as WGSL defines it.
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Where a fragment is: the cell it is on and the face it sees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellAt {
    /// The face (0 −x, 1 +x, 2 −y, 3 +y, 4 −z, 5 +z).
    pub face: u32,
    /// The brick's level (0 for a chunk).
    pub level: u32,
    /// The slot's stable hash (`world::slot_brick_hash`).
    pub brick: u32,
    /// The cell's index in the brick, each 0 to 31.
    pub cell: [u32; 3],
    /// The cell's centre, metres above the world's origin plane.
    pub height: f32,
}

/// What the shader's `voxel_colour` returns (`voxel_colour.wgsl`): the colour of the cell `cell` of
/// the place `at`, for a material with `rule` whose own colour is `base` and whose blend target (if
/// it has one) is coloured `target`.
#[must_use]
pub fn voxel_colour(base: [f32; 3], target: [f32; 3], rule: Rule, at: CellAt) -> [f32; 3] {
    let CellAt { face, level, brick, cell, height } = at;
    let [jitter, to, h0, h1] = rule.row0;
    if jitter == 0.0 && to == 0.0 {
        return base;
    }
    let mut colour = base;
    if to > 0.5 {
        let mut t = 1.0;
        let flags = rule.row1[0] as u32;
        if flags & 1 != 0 {
            t = smoothstep(h0, h1, height);
        }
        let faces = (flags >> 1) & 3;
        let up = face == 5;
        if (faces == 1 && up) || (faces == 2 && !up) {
            t = 0.0;
        }
        colour = std::array::from_fn(|c| base[c] * (1.0 - t) + target[c] * t);
    }
    let h = cell_unit(brick, cell);
    let factor = 1.0 + jitter * (h - 0.5) / (1.0 + level as f32);
    colour.map(|c| c * factor)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BRICK: u32 = 0x1234_5678;

    fn rule(jitter: f32) -> Rule {
        Rule { row0: [jitter, 0.0, 0.0, 0.0], row1: [0.0; 4] }
    }

    /// A rule blending towards material `to` between heights `from` and `to_h`, on `faces`.
    fn blend(from: f32, to_h: f32, faces: u32) -> Rule {
        Rule { row0: [0.0, 2.0, from, to_h], row1: [(1 + 2 * faces) as f32, 0.0, 0.0, 0.0] }
    }

    /// Every cell of a brick.
    fn cells() -> impl Iterator<Item = [u32; 3]> {
        (0..32u32).flat_map(|z| (0..32u32).flat_map(move |y| (0..32u32).map(move |x| [x, y, z])))
    }

    /// Whether a unit hash `f` of `(brick, cell)` is spread evenly and depends on every axis and on
    /// the brick; the reasons it is not, if it is not.
    fn hash_faults(f: &dyn Fn(u32, [u32; 3]) -> f32) -> Vec<String> {
        let mut faults = Vec::new();
        let values: Vec<f32> = cells().map(|c| f(BRICK, c)).collect();
        let mean = values.iter().map(|v| f64::from(*v)).sum::<f64>() / values.len() as f64;
        if (mean - 0.5).abs() > 0.01 {
            faults.push(format!("mean {mean}"));
        }
        let mut tenths = [0usize; 10];
        for v in &values {
            tenths[((v * 10.0) as usize).min(9)] += 1;
        }
        let share = values.len() as f64 / 10.0;
        if tenths.iter().any(|n| (*n as f64 - share).abs() > 0.15 * share) {
            faults.push(format!("tenths {tenths:?}"));
        }
        // No axis is ignored: stepping one coordinate changes the number for almost every cell.
        for axis in 0..3 {
            let same = cells()
                .filter(|c| c[axis] < 31)
                .filter(|c| {
                    let mut n = *c;
                    n[axis] += 1;
                    f(BRICK, *c) == f(BRICK, n)
                })
                .count();
            if same > 40 {
                faults.push(format!("axis {axis}: {same} neighbours equal"));
            }
        }
        let same_brick = cells().filter(|c| f(BRICK, *c) == f(BRICK ^ 0x8000_0001, *c)).count();
        if same_brick > 40 {
            faults.push(format!("brick ignored: {same_brick} cells equal"));
        }
        faults
    }

    #[test]
    fn the_hash_is_pure_even_and_depends_on_every_axis_and_the_brick() {
        assert_eq!(hash_faults(&cell_unit), Vec::<String>::new());
        assert!(cells().all(|c| cell_unit(BRICK, c) == cell_unit(BRICK, c)), "pure");
        assert!(cells().all(|c| (0.0..1.0).contains(&cell_unit(BRICK, c))));
        // Controls: each planted fault is found by the same check.
        assert!(!hash_faults(&|b, c| cell_unit(b, [c[0], c[1], 0])).is_empty(), "z ignored");
        assert!(!hash_faults(&|b, c| cell_unit(b, [c[0], 0, c[2]])).is_empty(), "y ignored");
        assert!(!hash_faults(&|_, c| cell_unit(BRICK, c)).is_empty(), "brick ignored");
        assert!(!hash_faults(&|b, c| cell_unit(b, c) * 0.5).is_empty(), "half range");
    }

    #[test]
    fn the_jitter_is_bounded_keeps_the_hue_and_falls_with_the_level() {
        let base = [0.4, 0.2, 0.1];
        let j = 0.3;
        for level in [0u32, 1, 3, 7] {
            let bound = j / 2.0 / (1.0 + level as f32);
            let (mut lo, mut hi) = (f32::MAX, f32::MIN);
            for cell in cells() {
                let c = voxel_colour(
                    base,
                    base,
                    rule(j),
                    CellAt { face: 5, level, brick: BRICK, cell, height: 0.0 },
                );
                let factor = c[0] / base[0];
                lo = lo.min(factor);
                hi = hi.max(factor);
                // The hue is unchanged: the channel ratios are the base's.
                assert!((c[1] / c[0] - base[1] / base[0]).abs() < 1e-6, "{c:?}");
                assert!((c[2] / c[0] - base[2] / base[0]).abs() < 1e-6, "{c:?}");
            }
            assert!(hi < 1.0 + bound + 1e-6 && lo >= 1.0 - bound - 1e-6, "level {level}: {lo}..{hi}");
            // It uses the whole bound (a hash stuck at one value would pass the line above).
            assert!(hi - 1.0 > 0.95 * bound && 1.0 - lo > 0.95 * bound, "level {level}: {lo}..{hi}");
        }
        // Control: the level-0 spread breaks level 3's bound, so a fade that is not applied is seen.
        let at_zero = voxel_colour(
            base,
            base,
            rule(j),
            CellAt { face: 5, level: 0, brick: BRICK, cell: [3, 4, 5], height: 0.0 },
        );
        let h = cell_unit(BRICK, [3, 4, 5]);
        assert!(((at_zero[0] / base[0] - 1.0) - j * (h - 0.5)).abs() < 1e-6);
        let widest = cells()
            .map(|c| {
                (voxel_colour(
                    base,
                    base,
                    rule(j),
                    CellAt { face: 5, level: 0, brick: BRICK, cell: c, height: 0.0 },
                )[0] / base[0]
                    - 1.0)
                    .abs()
            })
            .fold(0.0_f32, f32::max);
        assert!(widest > j / 2.0 / 4.0 * 1.5, "the unfaded spread {widest} is wider than level 3's bound");
    }

    #[test]
    fn no_rule_is_the_identity_bit_for_bit() {
        let base = [0.123_456_79, 0.5, 0.987_654_3];
        let none = Rule::of(&[], 7);
        assert_eq!(none, Rule { row0: [0.0; 4], row1: [0.0; 4] });
        for face in 0..6 {
            for level in [0, 4] {
                for h in [-3.0, 0.0, 250.0] {
                    for cell in [[0, 0, 0], [31, 17, 2]] {
                        let c = voxel_colour(
                            base,
                            [1.0; 3],
                            none,
                            CellAt { face, level, brick: BRICK, cell, height: h },
                        );
                        assert_eq!(c.map(f32::to_bits), base.map(f32::to_bits));
                        let zero = voxel_colour(
                            base,
                            [1.0; 3],
                            rule(0.0),
                            CellAt { face, level, brick: BRICK, cell, height: h },
                        );
                        assert_eq!(zero.map(f32::to_bits), base.map(f32::to_bits));
                    }
                }
            }
        }
        // Control: a rule with a jitter is not the identity.
        assert_ne!(
            voxel_colour(
                base,
                base,
                rule(0.5),
                CellAt { face: 5, level: 0, brick: BRICK, cell: [1, 2, 3], height: 0.0 }
            ),
            base
        );
    }

    #[test]
    fn the_blend_follows_the_height_and_the_face() {
        let (own, other) = ([0.2, 0.4, 0.1], [0.8, 0.8, 0.9]);
        let at = |r: Rule, face, h| {
            voxel_colour(own, other, r, CellAt { face, level: 0, brick: BRICK, cell: [1, 1, 1], height: h })
        };
        let all = blend(10.0, 20.0, 0);
        assert_eq!(at(all, 5, 9.0), own, "below the range: its own");
        assert_eq!(at(all, 5, 21.0), other, "above the range: the target's");
        let mid = at(all, 5, 15.0);
        for c in 0..3 {
            assert!((mid[c] - 0.5 * (own[c] + other[c])).abs() < 1e-6, "the middle is the average: {mid:?}");
        }
        // Rising: each step of height moves towards the target and never back.
        let ramp: Vec<f32> = (0..=20).map(|i| at(all, 5, 9.0 + 0.6 * i as f32)[0]).collect();
        assert!(ramp.windows(2).all(|p| p[1] >= p[0]), "{ramp:?}");
        // Faces: `Steep` (1) leaves the top alone, `Flat` (2) leaves the walls alone.
        let steep = blend(10.0, 20.0, 1);
        let flat = blend(10.0, 20.0, 2);
        assert_eq!(at(steep, 5, 30.0), own, "a top face is not steep");
        for wall in [0, 1, 2, 3, 4] {
            assert_eq!(at(steep, wall, 30.0), other, "face {wall} is steep");
            assert_eq!(at(flat, wall, 30.0), own, "face {wall} is not flat");
        }
        assert_eq!(at(flat, 5, 30.0), other);
        // Control: the sets swapped colour the other faces.
        assert_ne!(at(steep, 5, 30.0), at(flat, 5, 30.0));
        // With no height range the blend is whole on its faces at any height.
        let only_steep = Rule { row0: [0.0, 2.0, 0.0, 0.0], row1: [2.0, 0.0, 0.0, 0.0] };
        assert_eq!(at(only_steep, 0, -1000.0), other);
        assert_eq!(at(only_steep, 5, -1000.0), own);
    }

    #[test]
    fn the_rows_the_sim_writes_are_the_rows_the_twin_reads() {
        use cav_sim::materials::{BlendFaces, BlendSpec, ColourRuleSpec, MaterialSpec, colour_rules};
        let mut grass = MaterialSpec::plain("grass", 1500.0, "#4a7a3a");
        grass.colour_rule = Some(ColourRuleSpec {
            jitter: 0.2,
            blend: Some(BlendSpec { to: "rock".into(), height: Some([5.0, 9.0]), faces: BlendFaces::Steep }),
        });
        let rock = MaterialSpec::plain("rock", 2700.0, "#808080");
        let table = colour_rules(&[grass, rock]);
        assert_eq!(table.len(), 4);
        let r = Rule::of(&table, 0);
        assert_eq!(r.row0, [0.2, 2.0, 5.0, 9.0]);
        assert_eq!(r.row1[0], 3.0, "a height range and the steep faces");
        assert_eq!(Rule::of(&table, 1), Rule { row0: [0.0; 4], row1: [0.0; 4] }, "the other has none");
        // Control: no rule anywhere is no table at all.
        assert!(colour_rules(&[MaterialSpec::plain("rock", 1.0, "#808080")]).is_empty());
    }

    #[test]
    fn the_uploaded_table_is_the_rows_then_zeros() {
        // Criteria: 512 rows, the sim's rows first and zeros after, so a material past the list
        // (and a world with none) reads as no rule. Control: a row moved is seen.
        let rows = [[0.2, 2.0, 5.0, 9.0], [3.0, 0.0, 0.0, 0.0]];
        let table = crate::world::colour_rules_table(&rows);
        assert_eq!(table[..2], rows);
        assert!(table[2..].iter().all(|r| *r == [0.0; 4]));
        assert_eq!(Rule::of(&table, 200), Rule { row0: [0.0; 4], row1: [0.0; 4] });
        assert_ne!(crate::world::colour_rules_table(&[rows[1], rows[0]]), table);
        assert_eq!(std::mem::size_of_val(&table), 512 * 16, "the buffer's size (`Persistent::new`)");
    }

    /// The shader lines that are the twin's arithmetic and that the text must still say.
    const SHADER_LINES: [&str; 11] = [
        "var x = v * 747796405u + 2891336453u;",
        "x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;",
        "return (x >> 22u) ^ x;",
        "let index = cell.x + 32u * cell.y + 1024u * cell.z;",
        "let h = vc_pcg(brick ^ vc_pcg(index));",
        "return f32(h >> 8u) / 16777216.0;",
        "return colour * (1.0 + r0.x * (h - 0.5) / (1.0 + f32(level)));",
        "if (faces == 1u && up) || (faces == 2u && !up) {",
        "let up = face == 5u;",
        "t = smoothstep(r0.z, r0.w, height);",
        "colour = mix(base, palette[u32(r0.y) - 1u].rgb, t);",
    ];

    fn missing_lines(source: &str) -> Vec<&'static str> {
        SHADER_LINES.into_iter().filter(|l| !source.contains(l)).collect()
    }

    /// A text guard only: it catches an edit to the shader's arithmetic that the twin does not
    /// share. That the shader *computes* what the twin does is `gpu_the_shader_is_the_twin_cell_by_cell`
    /// (run by the coordinator on a real GPU); this test does not stand in for it.
    #[test]
    fn the_shader_still_says_the_twins_arithmetic() {
        let source = include_str!("voxel_colour.wgsl");
        assert_eq!(missing_lines(source), Vec::<&str>::new());
        // Control: change each line in turn (a stray character) and the guard names that line.
        for line in SHADER_LINES {
            let changed = format!("{}~{}", &line[..4], &line[4..]);
            let planted = source.replace(line, &changed);
            assert_eq!(missing_lines(&planted), vec![line], "a change to `{line}` goes unseen");
        }
    }
}
