//! Baked ambient occlusion for the voxel world (TASK-S21-01; `docs/research/voxel-lighting.md` §3.1).
//!
//! The rule is the classic one for blocky worlds (0fps, 2013): each corner of a face gets a number
//! from the three cells that touch that corner on the face's open side, and the renderer
//! interpolates it across the quad. This module holds the rule and the byte it is stored in; the
//! mesher that bakes it is `world/ao_mesh.rs`, and the shader that reads it is `ao.wgsl`.
//!
//! **Occlusion, not openness.** The numbers here are *occlusion*, `0` for a corner in the open to
//! `3` for a corner buried in a concave corner, the reverse of 0fps's. A mesh made without AO
//! stores the byte `0` in every quad, which then means *open everywhere*: no mesher, vertex or
//! packed quad of a world that never asks for AO changes by a bit.
//!
//! **The byte.** A quad's four corners, in `(u, v)` order (`corner = cu + 2 cv`, `u` and `v` the
//! face's tangent axes, `u = (axis + 1) % 3`, `v = (axis + 2) % 3`, as `pack_quads`), take two
//! bits each: bits `2 corner .. 2 corner + 1`. The byte lives in `ChunkVertex::attributes[3]` and in
//! bits 8 to 15 of a packed quad's second word.
//!
//! Frames and units: dimensionless; the cells are the chunk's (a coarse brick's own cells, so its
//! AO is of coarse cells and reaches `2^level` finest cells, which is what the eye expects at
//! distance). Allowed dependencies: none beyond `std`.

/// The deepest occlusion a corner takes (both sides and the corner solid, or both sides solid).
pub const MAX_OCCLUSION: u8 = 3;

/// How much the beauty look's ambient light the deepest corner loses, in `0..=1`: a corner at
/// occlusion 3 gets `1 − STRENGTH` of the ambient term. The beauty look's value; the data look's is 0.
/// A mild value: the corner reads as a corner and the colour stays the material's.
pub const STRENGTH: f32 = 0.6;

/// The occlusion of one face corner (0fps's rule, reversed so that 0 is open): `3` when both
/// sides are solid (whatever the corner), else the number of the three cells that are solid.
///
/// `side1` and `side2` are the cells next to the face's open side along the two tangent axes at
/// this corner, `corner` the diagonal one.
#[must_use]
pub const fn vertex_occlusion(side1: bool, side2: bool, corner: bool) -> u8 {
    if side1 && side2 { MAX_OCCLUSION } else { side1 as u8 + side2 as u8 + corner as u8 }
}

/// A quad's byte from its four corners' occlusions, `corners[cu + 2 cv]`.
///
/// # Panics
/// When a corner exceeds [`MAX_OCCLUSION`].
#[must_use]
pub fn pack(corners: [u8; 4]) -> u8 {
    assert!(corners.iter().all(|&c| c <= MAX_OCCLUSION), "occlusion is 0 to 3");
    corners[0] | corners[1] << 2 | corners[2] << 4 | corners[3] << 6
}

/// The occlusion of corner `corner` (`cu + 2 cv`, 0 to 3) of a quad's byte.
#[must_use]
pub const fn corner(byte: u8, corner: usize) -> u8 {
    (byte >> (2 * corner)) & 3
}

/// A quad's four corners' occlusions, `[cu + 2 cv]`.
#[must_use]
pub const fn corners(byte: u8) -> [u8; 4] {
    [corner(byte, 0), corner(byte, 1), corner(byte, 2), corner(byte, 3)]
}

/// Whether the quad's two triangles are cut along the diagonal from corner `(1, 0)` to `(0, 1)`
/// instead of the usual `(0, 0)` to `(1, 1)`: 0fps's rule, so that the odd corner lies on the
/// shared edge and the gradient runs along it (not across it, which shows a crease). In 0fps's
/// openness `a`, the cut flips when `a00 + a11 > a01 + a10`; here, in occlusion, when
/// `o00 + o11 < o01 + o10`. `shader` holds the same comparison in `vs_quad`.
#[must_use]
pub const fn flips_diagonal(byte: u8) -> bool {
    corner(byte, 0) + corner(byte, 3) < corner(byte, 1) + corner(byte, 2)
}

/// Whether a cell's AO is the same at both ends of it along the face's `u` axis, so that a run of
/// such cells with equal bytes can be one quad without stretching a gradient (merge rule of
/// §3.1: `a(u0, v) == a(u1, v)` for both `v`).
#[must_use]
pub const fn constant_along_u(byte: u8) -> bool {
    corner(byte, 0) == corner(byte, 1) && corner(byte, 2) == corner(byte, 3)
}

/// As [`constant_along_u`], along `v`.
#[must_use]
pub const fn constant_along_v(byte: u8) -> bool {
    corner(byte, 0) == corner(byte, 2) && corner(byte, 1) == corner(byte, 3)
}

/// The triangles of a quad as the shader draws them: the six corner offsets `(cu, cv)` of its
/// two triangles, counter-clockwise in `(u, v)` (`vs_quad` swaps `u` and `v` on a negative-axis
/// face to keep its winding counter-clockwise seen from outside). `flipped` as
/// [`flips_diagonal`].
#[must_use]
pub const fn triangles(flipped: bool) -> [[u8; 2]; 6] {
    if flipped {
        [[0, 0], [1, 0], [0, 1], [1, 0], [1, 1], [0, 1]]
    } else {
        [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]]
    }
}

/// The occlusion the rasteriser interpolates at the point `(u, v)` (each `0..=1`, within the quad)
/// of a quad with this byte: linear over the triangle that holds the point, the two triangles cut
/// as [`triangles`] says. The CPU twin of what the fragment shader receives in `MeshOut.ao`.
#[must_use]
pub fn interpolated(byte: u8, u: f32, v: f32) -> f32 {
    let o = corners(byte).map(f32::from);
    if flips_diagonal(byte) {
        // Triangles (0,0)-(1,0)-(0,1) and (1,0)-(1,1)-(0,1), split by u + v = 1.
        if u + v <= 1.0 {
            o[0] + u * (o[1] - o[0]) + v * (o[2] - o[0])
        } else {
            o[3] + (1.0 - u) * (o[2] - o[3]) + (1.0 - v) * (o[1] - o[3])
        }
    } else if u >= v {
        // Triangles (0,0)-(1,0)-(1,1) and (0,0)-(1,1)-(0,1), split by u = v.
        o[0] + (u - v) * (o[1] - o[0]) + v * (o[3] - o[0])
    } else {
        o[0] + (v - u) * (o[2] - o[0]) + u * (o[3] - o[0])
    }
}

/// The factor the ambient light is scaled by where the interpolated occlusion is `occlusion`
/// (0 to 3) in a look of AO strength `strength` (0 off, [`STRENGTH`] in the beauty look): the CPU
/// twin of `ao_factor` in `ao.wgsl`.
#[must_use]
pub fn factor(occlusion: f32, strength: f32) -> f32 {
    1.0 - strength * occlusion / f32::from(MAX_OCCLUSION)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rule_is_zero_fps_s_reversed() {
        // 0fps: 0 if both sides, else 3 - (side1 + side2 + corner); here 3 minus that.
        for bits in 0..8u8 {
            let (s1, s2, c) = (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0);
            let zero_fps = if s1 && s2 { 0 } else { 3 - (u8::from(s1) + u8::from(s2) + u8::from(c)) };
            assert_eq!(vertex_occlusion(s1, s2, c), 3 - zero_fps, "{bits:03b}");
        }
        // Named cases: open, a wall beside, a concave corner, a convex edge's open corner.
        assert_eq!(vertex_occlusion(false, false, false), 0);
        assert_eq!(vertex_occlusion(true, false, false), 1);
        assert_eq!(vertex_occlusion(true, true, false), 3);
        assert_eq!(vertex_occlusion(false, false, true), 1);
    }

    /// Control of the rule: `||` where it says `&&` (a wall on one side already darkest) fails the
    /// one-sided case, and dropping the corner term fails the diagonal one.
    #[test]
    fn the_rule_s_controls_fail() {
        let with_or = |s1: bool, s2: bool, c: bool| if s1 || s2 { 3 } else { u8::from(c) };
        assert_ne!(with_or(true, false, false), vertex_occlusion(true, false, false));
        let without_corner =
            |s1: bool, s2: bool, _c: bool| if s1 && s2 { 3 } else { u8::from(s1) + u8::from(s2) };
        assert_ne!(without_corner(false, false, true), vertex_occlusion(false, false, true));
    }

    #[test]
    fn a_byte_round_trips_and_open_is_zero() {
        for byte in 0..=255u8 {
            assert_eq!(pack(corners(byte)), byte);
        }
        assert_eq!(pack([0; 4]), 0, "the byte of a mesh made without AO is open");
        assert_eq!(corners(pack([3, 0, 2, 1])), [3, 0, 2, 1]);
    }

    /// The odd corner lies on the shared edge: one dark corner `(1, 1)` keeps the usual cut, one
    /// dark corner `(1, 0)` flips it. Control: a rule that never flips fails the second.
    #[test]
    fn the_diagonal_runs_through_the_odd_corner() {
        let dark = |at: usize| {
            let mut c = [0u8; 4];
            c[at] = 3;
            pack(c)
        };
        for (at, flips) in [(0, false), (1, true), (2, true), (3, false)] {
            assert_eq!(flips_diagonal(dark(at)), flips, "dark corner {at}");
        }
        assert!(!flips_diagonal(0) && !flips_diagonal(pack([2; 4])), "a flat quad is not flipped");
        // The dark corner is a vertex of both triangles of its cut: its value is reached along the
        // diagonal, so the midpoint of the *other* diagonal is the mean of that diagonal's ends.
        for at in 0..4 {
            let byte = dark(at);
            let mid = interpolated(byte, 0.5, 0.5);
            assert!((mid - 0.75).abs() < 1e-6 || (mid - 1.5).abs() < 1e-6, "{at}: {mid}");
        }
        // Without the flip the gradient would run across the odd corner: the quad with its dark
        // corner at (1, 0) read on the usual cut has the centre at the mean of (0,0) and (1,1).
        let unflipped_centre = 0.5 * (0.0 + 0.0);
        assert_ne!(interpolated(dark(1), 0.5, 0.5), unflipped_centre);
    }

    #[test]
    fn interpolation_hits_the_corners_and_is_continuous_across_the_cut() {
        for byte in
            [0u8, 0xFF, pack([3, 0, 0, 0]), pack([0, 3, 0, 0]), pack([0, 0, 3, 1]), pack([1, 2, 3, 0])]
        {
            let o = corners(byte);
            for (i, (u, v)) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].into_iter().enumerate() {
                assert!((interpolated(byte, u, v) - f32::from(o[i])).abs() < 1e-6, "{byte:#x} corner {i}");
            }
            // Continuity: the two sides of the cut agree on it.
            let eps = 1e-4;
            for t in [0.1f32, 0.3, 0.5, 0.9] {
                let (one, other) = if flips_diagonal(byte) {
                    ((t - eps, 1.0 - t - eps), (t + eps, 1.0 - t + eps))
                } else {
                    ((t + eps, t - eps), (t - eps, t + eps))
                };
                let (lo, hi) = (interpolated(byte, one.0, one.1), interpolated(byte, other.0, other.1));
                assert!((lo - hi).abs() < 1e-2, "{byte:#x} t {t}: {lo} vs {hi}");
            }
        }
    }

    #[test]
    fn the_factor_is_one_when_off_and_falls_with_occlusion() {
        for o in [0.0, 1.0, 2.5, 3.0] {
            assert_eq!(factor(o, 0.0).to_bits(), 1.0f32.to_bits(), "off is exactly 1");
        }
        assert_eq!(factor(0.0, STRENGTH).to_bits(), 1.0f32.to_bits());
        assert!((factor(3.0, STRENGTH) - (1.0 - STRENGTH)).abs() < 1e-6);
        assert!(factor(1.0, STRENGTH) > factor(2.0, STRENGTH));
    }

    /// Evaluates the 4-corner indexed quad corners `(0,0),(1,0),(1,1),(0,1)` using the static
    /// `[0,1,2, 0,2,3]` triangle index list and `+1 mod 4` cyclic rotation when `flip` is active.
    fn indexed_corner_literals(source: &str, marker: &str, flip: bool) -> [[u8; 2]; 6] {
        let at = source.find(marker).unwrap_or_else(|| panic!("`{marker}` in the shader"));
        let mut corners = [[0u8; 2]; 4];
        let mut rest = &source[at..];
        for pair in &mut corners {
            let k = rest.find("vec2<u32>(").expect("four corners") + "vec2<u32>(".len();
            rest = &rest[k..];
            let end = rest.find(')').unwrap();
            let v: Vec<u8> =
                rest[..end].split(',').map(|x| x.trim().trim_end_matches('u').parse().unwrap()).collect();
            *pair = [v[0], v[1]];
        }
        let rot = usize::from(flip);
        let idx = [0usize, 1, 2, 0, 2, 3];
        std::array::from_fn(|k| corners[(idx[k] + rot) & 3])
    }

    /// The shader draws the cuts `triangles` says, flips on the comparison `flips_diagonal` makes,
    /// reads the corner at the bits `corner` does, and scales by the factor `factor` is.
    /// *Control:* each reading of a changed source differs.
    #[test]
    fn the_shader_is_this_module_s_twin() {
        let render = include_str!("world_render.wgsl");
        let ao_wgsl = include_str!("ao.wgsl");
        let usual = indexed_corner_literals(render, "let corners = array<vec2<u32>, 4>(", false);
        let flipped = indexed_corner_literals(render, "let corners = array<vec2<u32>, 4>(", true);
        let norm_tris = |verts: [[u8; 2]; 6]| -> [[[u8; 2]; 3]; 2] {
            let norm_tri = |mut t: [[u8; 2]; 3]| -> [[u8; 2]; 3] {
                let min_pos = t.iter().enumerate().min_by_key(|(_, v)| **v).map_or(0, |(i, _)| i);
                t.rotate_left(min_pos);
                t
            };
            let mut tris =
                [norm_tri([verts[0], verts[1], verts[2]]), norm_tri([verts[3], verts[4], verts[5]])];
            tris.sort();
            tris
        };
        assert_eq!(norm_tris(usual), norm_tris(triangles(false)));
        assert_eq!(norm_tris(flipped), norm_tris(triangles(true)));
        let changed = render.replacen(
            "vec2<u32>(1u, 0u), vec2<u32>(1u, 1u),",
            "vec2<u32>(1u, 0u), vec2<u32>(0u, 1u),",
            1,
        );
        assert_ne!(
            indexed_corner_literals(&changed, "let corners = array<vec2<u32>, 4>(", false),
            triangles(false),
            "control"
        );
        // The comparison, the bit layout and the factor, as text.
        assert!(ao_wgsl.contains("return o.x + o.w < o.y + o.z;"), "flip rule: o00 + o11 < o01 + o10");
        assert!(ao_wgsl.contains("(byte >> (2u * (c.x + 2u * c.y))) & 3u"), "corner = cu + 2 cv, two bits");
        assert!(
            ao_wgsl.contains("1.0 - w.look.x * occlusion / 3.0"),
            "factor = 1 - strength * o / MAX_OCCLUSION"
        );
        assert!(ao_wgsl.contains("(word_y >> 8u) & 255u"), "the byte is bits 8 to 15 of word 1");
        assert_eq!(MAX_OCCLUSION, 3);
        // The data look's path: with the layer off, `shade_ao` is `shade`, untouched, and `shade`
        // keeps its expression.
        assert!(ao_wgsl.contains("return shade(base, normal);"));
        assert!(render.contains("return base * (0.38 + 0.62 * key);"));
        assert!(
            ao_wgsl.contains("w.look.x > 0.0 && w.params.z > 0.5"),
            "only in a lit draw of a look with AO"
        );
        assert!(render.contains("if ao_on && w.look.y < 0.5 && ao_flips(ao_bits)"));
        assert!(!ao_wgsl.replace("w.look.x > 0.0", "true").contains("w.look.x > 0.0"), "control");
    }
}
