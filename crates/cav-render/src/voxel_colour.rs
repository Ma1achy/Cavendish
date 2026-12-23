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

/// Deterministic lattice hash in `[0, 1)` matching `voxel_colour.wgsl::vc_lattice_hash`.
#[must_use]
pub fn lattice_hash(c: [u32; 3], seed: u32) -> f32 {
    let h = pcg(c[0] ^ pcg(c[1] ^ pcg(c[2] ^ seed)));
    (h >> 8) as f32 / 16_777_216.0
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Periodic smooth 3D value noise matching `voxel_colour.wgsl::vc_smooth_noise3`.
#[must_use]
pub fn smooth_noise3(world_pos: [f32; 3], cell_m: f32, period: u32, seed: u32) -> f32 {
    let q = world_pos.map(|p| p / cell_m);
    let q_floor = q.map(f32::floor);
    let f: [f32; 3] = std::array::from_fn(|k| (q[k] - q_floor[k]).clamp(0.0, 1.0));
    let u = f.map(|t| t * t * (3.0 - 2.0 * t));
    let p_i = period as i32;
    let i0 = q_floor.map(|v| (v as i32).rem_euclid(p_i) as u32);
    let i1 = i0.map(|i| (i + 1) % period);

    let c000 = lattice_hash([i0[0], i0[1], i0[2]], seed);
    let c100 = lattice_hash([i1[0], i0[1], i0[2]], seed);
    let c010 = lattice_hash([i0[0], i1[1], i0[2]], seed);
    let c110 = lattice_hash([i1[0], i1[1], i0[2]], seed);
    let c001 = lattice_hash([i0[0], i0[1], i1[2]], seed);
    let c101 = lattice_hash([i1[0], i0[1], i1[2]], seed);
    let c011 = lattice_hash([i0[0], i1[1], i1[2]], seed);
    let c111 = lattice_hash([i1[0], i1[1], i1[2]], seed);

    let x00 = lerp(c000, c100, u[0]);
    let x10 = lerp(c010, c110, u[0]);
    let x01 = lerp(c001, c101, u[0]);
    let x11 = lerp(c011, c111, u[0]);
    let y0 = lerp(x00, x10, u[1]);
    let y1 = lerp(x01, x11, u[1]);
    lerp(y0, y1, u[2])
}

/// Inputs to [`vertex_tint`] for a vertex in world/camera-relative space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VertexTintAt {
    /// Vertex position relative to the view target (`position`, metres).
    pub pos_rel: [f32; 3],
    /// Wrapped camera origin `(origin.x % 256, origin.y % 256, origin.z)`.
    pub origin_mod: [f32; 3],
    /// World-space surface normal Z component (`[-1, 1]`).
    pub normal_z: f32,
    /// Clipmap LOD level (`0..11`).
    pub level: u32,
    /// `WorldUniform::colour[0]` (`>= 0.5` when voxel colour is active).
    pub colour_x: f32,
    /// `WorldUniform::params[2]` (`>= 0.5` when lit / `DrawStyle::Shaded`).
    pub lit: f32,
    /// `WorldUniform::params[1]` (`>= 0.5` when LOD band / level colour overlay is active).
    pub by_level: f32,
    /// Normalised local tree-crown height `[0, 1]` (`0.0` on world terrain/blocks).
    pub crown_xi: f32,
}

/// CPU twin of `voxel_colour.wgsl::vc_gradient_tint` and `world_render.wgsl::voxel_vertex_tint`.
///
/// Returns `[1.0, 1.0, 1.0]` bit-for-bit whenever `colour_x < 0.5` (data look / `voxel_colour:
/// false`), `lit < 0.5` (`Flat` / non-shaded draw), or `by_level >= 0.5` (LOD level overlay).
#[must_use]
pub fn vertex_tint(at: VertexTintAt) -> [f32; 3] {
    if at.colour_x < 0.5 || at.lit < 0.5 || at.by_level >= 0.5 {
        return [1.0, 1.0, 1.0];
    }
    let world_pos = [
        at.pos_rel[0] + at.origin_mod[0],
        at.pos_rel[1] + at.origin_mod[1],
        at.pos_rel[2] + at.origin_mod[2],
    ];
    let p_xy = [world_pos[0].rem_euclid(256.0), world_pos[1].rem_euclid(256.0)];
    let detail_weight = 1.0 / (1.0 + 0.5 * at.level as f32);
    let n_macro_a = smooth_noise3(world_pos, 32.0, 8, 0x6B8B_4567) * 2.0 - 1.0;
    let n_macro_b = smooth_noise3(world_pos, 64.0, 4, 0x327B_23C6) * 2.0 - 1.0;
    let tau_256 = 0.024543693_f32;
    let wave_a = ((p_xy[0] * 7.0 + p_xy[1] * 5.0) * tau_256 + world_pos[2] * 0.14 + 1.5 * n_macro_a).sin();
    let wave_b = ((-p_xy[0] * 4.0 + p_xy[1] * 7.0) * tau_256 + world_pos[2] * 0.10 + 1.3 * n_macro_b).cos();
    let warm_sweep = (0.68 * wave_a + 0.50 * n_macro_a).clamp(-1.0, 1.0);
    let cool_emerald = (0.62 * wave_b + 0.45 * n_macro_b).clamp(-1.0, 1.0);
    let elev = world_pos[2] / (16.0 + world_pos[2].abs());
    let top_sun = at.normal_z.max(0.0);
    let under_cool = (-at.normal_z).max(0.0);
    let lod_macro = n_macro_a * detail_weight;

    let r = 1.0
        + warm_sweep * 0.115
        + cool_emerald * -0.055
        + lod_macro * 0.015
        + elev * 0.075
        + top_sun * 0.055
        + under_cool * -0.065
        + at.crown_xi * 0.085;
    let g = 1.0
        + warm_sweep * 0.075
        + cool_emerald * 0.055
        + lod_macro * 0.018
        + elev * 0.040
        + top_sun * 0.045
        + under_cool * -0.025
        + at.crown_xi * 0.105;
    let b = 1.0
        + warm_sweep * -0.095
        + cool_emerald * 0.045
        + lod_macro * 0.010
        + elev * -0.035
        + top_sun * -0.025
        + under_cool * 0.045
        + at.crown_xi * -0.030;
    [r.clamp(0.76, 1.24), g.clamp(0.76, 1.24), b.clamp(0.76, 1.24)]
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

    fn beauty_at(
        pos_rel: [f32; 3],
        origin_mod: [f32; 3],
        normal_z: f32,
        level: u32,
        crown_xi: f32,
    ) -> [f32; 3] {
        vertex_tint(VertexTintAt {
            pos_rel,
            origin_mod,
            normal_z,
            level,
            colour_x: 1.0,
            lit: 1.0,
            by_level: 0.0,
            crown_xi,
        })
    }

    #[test]
    fn vertex_tint_is_exact_identity_when_data_flat_or_level_overlay() {
        let one = [1.0_f32, 1.0, 1.0].map(f32::to_bits);
        for pos_rel in [[0.0, 0.0, 0.0], [13.7, -42.3, 18.5], [255.9, 128.4, -7.2]] {
            for origin_mod in [[0.0, 0.0, 0.0], [123.4, 211.8, 12.0]] {
                for normal_z in [-1.0_f32, 0.0, 1.0] {
                    for level in [0, 3, 10] {
                        let base = VertexTintAt {
                            pos_rel,
                            origin_mod,
                            normal_z,
                            level,
                            colour_x: 1.0,
                            lit: 1.0,
                            by_level: 0.0,
                            crown_xi: 0.0,
                        };
                        // Data look / voxel_colour off (`colour.x == 0.0`): bit-identical 1.0.
                        let data_tint = vertex_tint(VertexTintAt { colour_x: 0.0, ..base });
                        assert_eq!(data_tint.map(f32::to_bits), one);
                        // Flat / unlit (`lit == 0.0`, e.g. S21-05 `only_voxel_colour`): bit-identical 1.0.
                        let flat_tint = vertex_tint(VertexTintAt { lit: 0.0, ..base });
                        assert_eq!(flat_tint.map(f32::to_bits), one);
                        // LOD level band overlay (`by_level == 1.0`): bit-identical 1.0.
                        let band_tint = vertex_tint(VertexTintAt { by_level: 1.0, ..base });
                        assert_eq!(band_tint.map(f32::to_bits), one);
                    }
                }
            }
        }
    }

    #[test]
    fn beauty_vertex_tint_is_smooth_bounded_deterministic_and_world_locked() {
        // 1. Deterministic and strictly bounded across a broad world grid.
        let mut min_c = [f32::MAX; 3];
        let mut max_c = [f32::MIN; 3];
        let mut unique = std::collections::BTreeSet::new();
        for ix in -8..=8 {
            for iy in -8..=8 {
                for iz in -2..=4 {
                    let p = [ix as f32 * 5.0, iy as f32 * 5.0, iz as f32 * 4.0];
                    let a = beauty_at(p, [0.0, 0.0, 0.0], 1.0, 0, 0.0);
                    let b = beauty_at(p, [0.0, 0.0, 0.0], 1.0, 0, 0.0);
                    assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "deterministic");
                    for c in 0..3 {
                        assert!((0.76..=1.24).contains(&a[c]), "out of bounds at {p:?}: {a:?}");
                        min_c[c] = min_c[c].min(a[c]);
                        max_c[c] = max_c[c].max(a[c]);
                    }
                    unique.insert(a.map(f32::to_bits));
                }
            }
        }
        assert!(unique.len() > 500, "expected rich spatial variation, got {} unique tints", unique.len());
        assert!(max_c[0] - min_c[0] > 0.12 && max_c[1] - min_c[1] > 0.10, "too flat: {min_c:?}..{max_c:?}");

        // 2. Greedy-merged 8 m quad corners vary smoothly across world space and step continuously.
        let corners = [[12.0_f32, 20.0, 4.0], [20.0, 20.0, 4.0], [12.0, 28.0, 4.0], [20.0, 28.0, 4.0]]
            .map(|p| beauty_at(p, [0.0, 0.0, 0.0], 1.0, 0, 0.0));
        assert_ne!(corners[0], corners[1]);
        assert_ne!(corners[0], corners[2]);
        let p0 = beauty_at([15.98, 20.0, 4.0], [0.0, 0.0, 0.0], 1.0, 0, 0.0);
        let p1 = beauty_at([16.02, 20.0, 4.0], [0.0, 0.0, 0.0], 1.0, 0, 0.0);
        for c in 0..3 {
            assert!((p1[c] - p0[c]).abs() < 0.01, "discontinuity across 16 m cell wall: {p0:?} vs {p1:?}");
        }

        // 3. Camera origin wrap across 256 m boundary stays world-locked without swimming.
        let world_x = 264.5_f64;
        let world_y = 519.25_f64;
        let origin_a = [255.0_f64, 510.0, 3.0];
        let origin_b = [257.0_f64, 513.0, 3.0];
        let rel_a = [(world_x - origin_a[0]) as f32, (world_y - origin_a[1]) as f32, 2.0];
        let rel_b = [(world_x - origin_b[0]) as f32, (world_y - origin_b[1]) as f32, 2.0];
        let mod_a = [origin_a[0].rem_euclid(256.0) as f32, origin_a[1].rem_euclid(256.0) as f32, 3.0];
        let mod_b = [origin_b[0].rem_euclid(256.0) as f32, origin_b[1].rem_euclid(256.0) as f32, 3.0];
        let tint_a = beauty_at(rel_a, mod_a, 1.0, 0, 0.0);
        let tint_b = beauty_at(rel_b, mod_b, 1.0, 0, 0.0);
        for c in 0..3 {
            assert!((tint_a[c] - tint_b[c]).abs() < 1e-5, "camera wrap seam: {tint_a:?} vs {tint_b:?}");
        }

        // 4. Top face is warmer than underside; tree crown tip is warmer/brighter than base.
        let top = beauty_at([10.0, 10.0, 5.0], [0.0; 3], 1.0, 0, 0.0);
        let under = beauty_at([10.0, 10.0, 5.0], [0.0; 3], -1.0, 0, 0.0);
        assert!(top[0] > under[0], "sunlit top {top:?} should exceed underside {under:?}");
        let crown_base = beauty_at([10.0, 10.0, 5.0], [0.0; 3], 0.0, 0, 0.0);
        let crown_tip = beauty_at([10.0, 10.0, 5.0], [0.0; 3], 0.0, 0, 1.0);
        assert!(
            crown_tip[1] > crown_base[1],
            "crown tip {crown_tip:?} should brighten over base {crown_base:?}"
        );

        // 5. Zero-crossing / negative boundary continuity (`-1e-6` vs `0.0` vs `+1e-6`).
        let neg = beauty_at([-1.0e-5, -1.0e-5, -1.0e-5], [0.0; 3], 1.0, 0, 0.0);
        let zero = beauty_at([0.0, 0.0, 0.0], [0.0; 3], 1.0, 0, 0.0);
        for c in 0..3 {
            assert!((neg[c] - zero[c]).abs() < 1e-4, "zero-crossing glitch: {neg:?} vs {zero:?}");
        }

        // 6. Coarse LOD attenuates 8 m detail octave cleanly.
        assert!(smooth_noise3([3.0, 5.0, 7.0], 8.0, 32, 0x5E2D_8A19).is_finite());
        let l0 = beauty_at([11.0, 13.0, 2.0], [0.0; 3], 1.0, 0, 0.0);
        let l6 = beauty_at([11.0, 13.0, 2.0], [0.0; 3], 1.0, 6, 0.0);
        assert_ne!(l0, l6);
    }

    #[test]
    fn world_and_rig_shaders_validate_with_per_vertex_gradients() {
        let world_src = crate::world::render_source();
        assert!(world_src.contains("in.vertex_tint"));
        assert!(world_src.contains("vc_gradient_tint"));
        let world_mod = naga::front::wgsl::parse_str(&world_src).unwrap_or_else(|e| {
            panic!("world render_source parse failed:\n{}", e.emit_to_string(&world_src))
        });
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&world_mod)
            .expect("world render_source naga validate");

        let rig_src = crate::rig::render_source();
        assert!(rig_src.contains("in.vertex_tint"));
        assert!(rig_src.contains("rig_vc_gradient_tint"));
        let rig_mod = naga::front::wgsl::parse_str(&rig_src)
            .unwrap_or_else(|e| panic!("rig.wgsl parse failed:\n{}", e.emit_to_string(&rig_src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&rig_mod)
            .expect("rig.wgsl naga validate");
    }

    fn parse_lattice_table(src: &str, ident: &str) -> Vec<f32> {
        let marker = format!("var<private> {ident}");
        let start = src.find(&marker).unwrap_or_else(|| panic!("missing {marker}"));
        let tail = &src[start..];
        let body_start = tail.find("vec4<f32>(").expect("vec4 entries");
        let end = tail[body_start..].find(");").expect("end of array");
        let slice = &tail[body_start..body_start + end + 2];
        let mut out = Vec::with_capacity(576);
        for chunk in slice.split("vec4<f32>(").skip(1) {
            let inner = chunk.split(')').next().expect("closing paren");
            for num in inner.split(',') {
                out.push(num.trim().parse::<f32>().expect("f32 literal"));
            }
        }
        out
    }

    #[test]
    fn vc_smooth_noise3_lattice_tables_are_bit_identical_in_world_and_rig() {
        let expected: Vec<f32> = {
            let mut v = Vec::with_capacity(576);
            for (period, seed) in [(8u32, 0x6B8B_4567_u32), (4u32, 0x327B_23C6_u32)] {
                for z in 0..period {
                    for y in 0..period {
                        for x in 0..period {
                            v.push(lattice_hash([x, y, z], seed));
                        }
                    }
                }
            }
            v
        };
        assert_eq!(expected.len(), 576);

        let vc_vals = parse_lattice_table(include_str!("voxel_colour.wgsl"), "VC_LATTICE");
        let rig_vals = parse_lattice_table(include_str!("rig.wgsl"), "RIG_VC_LATTICE");
        assert_eq!(vc_vals.len(), 576);
        assert_eq!(rig_vals.len(), 576);

        let exp_bits: Vec<u32> = expected.iter().copied().map(f32::to_bits).collect();
        let vc_bits: Vec<u32> = vc_vals.iter().copied().map(f32::to_bits).collect();
        let rig_bits: Vec<u32> = rig_vals.iter().copied().map(f32::to_bits).collect();
        assert_eq!(vc_bits, exp_bits, "VC_LATTICE bit mismatch");
        assert_eq!(rig_bits, exp_bits, "RIG_VC_LATTICE bit mismatch");

        let table_noise = |p: [f32; 3], cell_m: f32, period: u32, base: usize| -> f32 {
            let q = p.map(|v| v / cell_m);
            let q_floor = q.map(f32::floor);
            let f: [f32; 3] = std::array::from_fn(|a| (q[a] - q_floor[a]).clamp(0.0, 1.0));
            let u = f.map(|t| t * t * (3.0 - 2.0 * t));
            let p_i = period as i32;
            let i0: [u32; 3] = std::array::from_fn(|a| (q_floor[a] as i32).rem_euclid(p_i) as u32);
            let i1 = i0.map(|v| (v + 1) % period);
            let at = |x: u32, y: u32, z: u32| vc_vals[base + ((z * period + y) * period + x) as usize];
            let c000 = at(i0[0], i0[1], i0[2]);
            let c100 = at(i1[0], i0[1], i0[2]);
            let c010 = at(i0[0], i1[1], i0[2]);
            let c110 = at(i1[0], i1[1], i0[2]);
            let c001 = at(i0[0], i0[1], i1[2]);
            let c101 = at(i1[0], i0[1], i1[2]);
            let c011 = at(i0[0], i1[1], i1[2]);
            let c111 = at(i1[0], i1[1], i1[2]);
            let x00 = c000 + (c100 - c000) * u[0];
            let x10 = c010 + (c110 - c010) * u[0];
            let x01 = c001 + (c101 - c001) * u[0];
            let x11 = c011 + (c111 - c011) * u[0];
            let y0 = x00 + (x10 - x00) * u[1];
            let y1 = x01 + (x11 - x01) * u[1];
            y0 + (y1 - y0) * u[2]
        };
        for p in [[-13.7_f32, 42.3, -5.2], [0.0, 0.0, 0.0], [123.4, 255.9, 18.5]] {
            assert_eq!(
                table_noise(p, 32.0, 8, 0).to_bits(),
                smooth_noise3(p, 32.0, 8, 0x6B8B_4567).to_bits()
            );
            assert_eq!(
                table_noise(p, 64.0, 4, 512).to_bits(),
                smooth_noise3(p, 64.0, 4, 0x327B_23C6).to_bits()
            );
        }
    }
}
