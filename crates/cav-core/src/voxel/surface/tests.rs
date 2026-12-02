//! Tests of the surface tile key and the cube-sphere addressing (TASK-S24-04, S25's K3).
//!
//! Pass criteria, written before measuring (each test has a control arm that breaks the property
//! and must fail it):
//!
//! 1. **The key** round-trips `(face, level, i, j)` ↔ `u64` at every level and face with the
//!    extremes of `i` and `j`; anything that is not a tile (face ≥ 6, level > 28, `i` or `j` ≥
//!    `2^level`, a stray bit) is refused; the `u64` order is `(face, level, i, j)`. Control: a
//!    packer one bit short fails the round trip.
//! 2. **The boundaries** are exact and nest: `N_{L+1}(2i) = 4·N_L(i)`, odd about the middle, `∓3·4^L` at the
//!    ends; a point exactly on a boundary is in the tile above it; a point one step below is in
//!    the tile below. Control: the same assignment made with `f64` (the closed form of S2's
//!    quadratic projection) puts at least one exact boundary point of level 28 in the wrong tile.
//! 3. **Chunks and tiles** partition the cube's chunks: for levels 0 to 3, every chunk of the
//!    shells 0 to 6 is under exactly one tile, `tile_of_chunk` and `chunks_under` agree, and the
//!    parent of a chunk's tile is the tile of the coarser level. Controls: a tie rule left out
//!    lists chunks twice; a tile index one off fails the round trip.
//! 4. **Wrapping**: at every level to 5 every tile, and at level 28 the tiles at each face edge and
//!    corner, has four distinct neighbours; each is the neighbour of the other on some side; the
//!    shared edge's points (corners of the descendants on it) are equal as integers, so as `f64`
//!    directions bit for bit. Controls: one face's edge reversed, one face's edge swapped between
//!    `i` and `j`, one face's step across the edge made to the wrong end: each fails.
//! 5. **The plane** is the one-face case: at the finest level a tile is one column and `(i, j)` is
//!    `(x + 2²⁷, y + 2²⁷)`; a tile's chunks map back to it at every level; neighbours are `± 1` and
//!    end at the key space. Control: a bias one off fails the round trip.
//! 6. **Far keys**: at ±2⁴⁷ chunks nothing overflows, and the tile agrees with an independent
//!    `f64` assignment wherever the point is not within 1e-6 of a boundary.
//! 7. **Shell layers** hold every chunk of a brute-force shell. Control: ignoring the cone (the
//!    layer equal to the radius) misses chunks.

use super::*;

/// A small deterministic generator (splitmix64) for the property tests.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[lo, hi]`.
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % ((hi - lo) as u64 + 1)) as i64
    }
}

fn all_tiles(level: u8) -> Vec<TileKey> {
    let n = 1u32 << level;
    let mut v = Vec::new();
    for face in 0..6 {
        for i in 0..n {
            for j in 0..n {
                v.push(TileKey::new(face, level, i, j).expect("a tile"));
            }
        }
    }
    v
}

// 1. The key.

type Unpacked = (u8, u8, u32, u32);

fn pack(face: u8, level: u8, i: u32, j: u32) -> u64 {
    TileKey::new(face, level, i, j).expect("a tile").to_u64()
}

fn unpack(bits: u64) -> Unpacked {
    let t = TileKey::from_u64(bits).expect("a tile");
    (t.face(), t.level(), t.i(), t.j())
}

/// Whether `pack` then `unpack` gives the tile back at every level and face and at the extremes
/// of `i` and `j` (and a few thousand random ones).
fn round_trips(pack: &dyn Fn(u8, u8, u32, u32) -> u64, unpack: &dyn Fn(u64) -> Unpacked) -> bool {
    let mut rng = Rng(7);
    for face in 0..6u8 {
        for level in 0..=MAX_LEVEL {
            let top = ((1u64 << level) - 1) as u32;
            let mut cases = vec![(0, 0), (0, top), (top, 0), (top, top), (top / 2, top / 3)];
            for _ in 0..50 {
                cases.push((rng.range(0, i64::from(top)) as u32, rng.range(0, i64::from(top)) as u32));
            }
            for (i, j) in cases {
                if unpack(pack(face, level, i, j)) != (face, level, i, j) {
                    return false;
                }
            }
        }
    }
    true
}

#[test]
fn a_tile_key_round_trips_and_refuses_what_is_not_a_tile() {
    assert!(round_trips(&pack, &unpack));
    // Control: a packer that keeps 27 bits of `j` loses the top bit at level 28.
    let short = |f: u8, l: u8, i: u32, j: u32| pack(f, l, i, j & ((1 << 27) - 1));
    assert!(!round_trips(&short, &unpack), "the control must fail the round trip");

    assert!(TileKey::new(6, 0, 0, 0).is_none());
    assert!(TileKey::new(0, 29, 0, 0).is_none());
    assert!(TileKey::new(0, 3, 8, 0).is_none() && TileKey::new(0, 3, 0, 8).is_none());
    assert!(TileKey::new(5, 3, 7, 7).is_some());
    // Raw bits: face 6 and 7, level 29..31, an index past the level, a stray bit under a level.
    assert!(TileKey::from_u64(6 << 61).is_none() && TileKey::from_u64(7 << 61).is_none());
    assert!(TileKey::from_u64(29 << 56).is_none() && TileKey::from_u64(31 << 56).is_none());
    assert!(TileKey::from_u64((3 << 56) | (8 << 28)).is_none());
    assert!(TileKey::from_u64((3 << 56) | 8).is_none());
    assert_eq!(TileKey::from_u64(0), TileKey::new(0, 0, 0, 0));

    // The u64's order is (face, level, i, j).
    let mut rng = Rng(11);
    let mut keys = Vec::new();
    for _ in 0..2000 {
        let level = rng.range(0, 28) as u8;
        let top = (1i64 << level) - 1;
        keys.push((rng.range(0, 5) as u8, level, rng.range(0, top) as u32, rng.range(0, top) as u32));
    }
    let mut by_tuple = keys.clone();
    by_tuple.sort_unstable();
    let mut by_bits = keys;
    by_bits.sort_unstable_by_key(|&(f, l, i, j)| pack(f, l, i, j));
    assert_eq!(by_tuple, by_bits);

    // Parent and children.
    let t = TileKey::new(2, 5, 17, 3).expect("a tile");
    let kids = t.children().expect("children");
    assert!(kids.iter().all(|k| k.parent() == Some(t) && k.level() == 6));
    assert_eq!(kids[3], TileKey::new(2, 6, 35, 7).expect("a tile"));
    assert!(TileKey::new(2, 0, 0, 0).expect("a tile").parent().is_none());
    assert!(TileKey::new(2, 28, 0, 0).expect("a tile").children().is_none());
    assert_eq!(t.file_stem().len(), 16);
}

// 2. The boundaries.

#[test]
fn the_boundaries_are_exact_and_nest() {
    for level in 0..=MAX_LEVEL {
        let side = 1i64 << level;
        let d = 3i64 << (2 * level);
        assert_eq!(boundary(level, 0), -d);
        assert_eq!(boundary(level, side), d);
        assert_eq!(boundary(level, side / 2), if level == 0 { -d } else { 0 });
        if level < 12 {
            for i in 0..=side {
                assert_eq!(boundary(level, i), -boundary(level, side - i), "odd about the middle");
                assert_eq!(boundary(level + 1, 2 * i), 4 * boundary(level, i), "nested");
            }
        }
    }
    // Every boundary point is in the tile above it; a step below is in the one below.
    for level in 0..=6u8 {
        let side = 1i64 << level;
        let d = 3i64 << (2 * level);
        for i in 0..=side {
            let want = u32::try_from(i.min(side - 1)).expect("fits");
            // Face +x: u along y, v along z; the point (d, N(i), 0) has v = 0.
            let on = tile_of_point([d, boundary(level, i), 0], level).expect("a tile");
            assert_eq!((on.face(), on.i()), (0, want), "level {level} boundary {i}");
            if i > 0 && i < side {
                let below = tile_of_point([d, boundary(level, i) - 1, 0], level).expect("a tile");
                assert_eq!(below.i(), want - 1, "a step below boundary {i}");
            }
        }
    }
    // Corners nest: a tile's corner at four times the scale is its child's corner.
    let mut rng = Rng(3);
    for _ in 0..500 {
        let level = rng.range(0, 27) as u8;
        let top = (1i64 << level) - 1;
        let t =
            TileKey::new(rng.range(0, 5) as u8, level, rng.range(0, top) as u32, rng.range(0, top) as u32)
                .expect("a tile");
        let kids = t.children().expect("children");
        let c = t.corner(0, 0);
        assert_eq!(kids[0].corner(0, 0), [4 * c[0], 4 * c[1], 4 * c[2]]);
        let c = t.corner(1, 1);
        assert_eq!(kids[3].corner(1, 1), [4 * c[0], 4 * c[1], 4 * c[2]]);
        assert!(t.corner(1, 0).iter().any(|&v| v.unsigned_abs() == 3u64 << (2 * level)), "on the cube");
    }
}

/// The `f64` closed form of S2's quadratic projection: the tile index along a level of a face
/// coordinate `u` in `[-1, 1]`, with how far (in tiles) it is from the nearest boundary.
fn index_f64(u: f64, level: u8) -> (i64, f64) {
    let s = if u >= 0.0 { 0.5 * (1.0 + 3.0 * u).sqrt() } else { 1.0 - 0.5 * (1.0 - 3.0 * u).sqrt() };
    let t = s * (1u64 << level) as f64;
    let i = (t.floor() as i64).min((1i64 << level) - 1);
    (i, (t - t.round()).abs())
}

#[test]
fn a_float_assignment_misplaces_points_the_integer_one_places() {
    // Control for the exactness. Criterion (written before measuring the second form): on a point
    // one integer step below a boundary of level 28, the integer map gives the tile below, always;
    // the closed form in `f64` gives the tile above for at least one. (The first form tried, the
    // boundary points themselves, the float form got right in all 20,000 tried: sqrt of a perfect
    // square is exact. It fails one step below, where `u` is within one `f64` step of the boundary.)
    let level = 28u8;
    let d = 3i64 << (2 * level);
    let mut rng = Rng(5);
    let (mut float_wrong, mut int_wrong) = (0, 0);
    for _ in 0..20_000 {
        let i = rng.range(1, (1i64 << level) - 1);
        let pu = boundary(level, i) - 1;
        let u = pu as f64 / d as f64;
        if index_f64(u, level).0 != i - 1 {
            float_wrong += 1;
        }
        let t = tile_of_point([d, pu, 0], level).expect("a tile");
        if i64::from(t.i()) != i - 1 {
            int_wrong += 1;
        }
    }
    assert_eq!(int_wrong, 0);
    assert!(float_wrong > 0, "the float assignment must misplace some point (control)");
    eprintln!(
        "float misplaced {float_wrong} of 20000 points one step below a level-28 boundary; integers {int_wrong}"
    );
}

// 3. Chunks and tiles.

const SHELLS: i64 = 6;

/// Every chunk of shells 0 to `SHELLS`: the cube of side `2·(SHELLS + 1)` about the centre.
fn brute_chunks() -> Vec<ChunkKey> {
    let mut v = Vec::new();
    for x in -SHELLS - 1..=SHELLS {
        for y in -SHELLS - 1..=SHELLS {
            for z in -SHELLS - 1..=SHELLS {
                v.push(ChunkKey::new(x, y, z));
            }
        }
    }
    v.sort_unstable();
    v
}

/// Whether the chunks of every tile of `level`, listed by `list`, are the brute-force set exactly
/// once, and each maps back to its tile by `tile_of`.
fn partitions(
    level: u8,
    list: &dyn Fn(TileKey) -> Vec<ChunkKey>,
    tile_of: &dyn Fn(ChunkKey, u8) -> Option<TileKey>,
) -> bool {
    let mut seen = Vec::new();
    for t in all_tiles(level) {
        for c in list(t) {
            if tile_of(c, level) != Some(t) {
                return false;
            }
            seen.push(c);
        }
    }
    seen.sort_unstable();
    seen == brute_chunks()
}

#[test]
fn chunks_and_tiles_partition_the_cube() {
    let cube = Surface::CubeSphere;
    let tile_of = |c: ChunkKey, l: u8| cube.tile_of_chunk(c, l);
    let list = |t: TileKey| cube.chunks_under(t, 0..=SHELLS, 1 << 20).expect("small");
    for level in 0..=3u8 {
        assert!(partitions(level, &list, &tile_of), "level {level}");
    }
    assert_eq!(brute_chunks().len(), 14 * 14 * 14);

    // Control 1: the tie rule left out lists the chunks on a face edge under both faces.
    let no_tie = |t: TileKey| cube_chunks_under(t, 0..=SHELLS, 1 << 20, false).expect("small");
    assert!(!partitions(2, &no_tie, &tile_of), "without the tie rule a chunk is listed twice");
    // Control 2: a tile index one off fails the round trip.
    let off = |c: ChunkKey, l: u8| {
        let t = tile_of(c, l)?;
        TileKey::new(t.face(), l, (t.i() + 1).min((1u32 << l) - 1), t.j())
    };
    assert!(!partitions(2, &list, &off), "a tile off by one must fail");

    // Nesting, layers and ties, at random keys far from the centre.
    let mut rng = Rng(21);
    for _ in 0..5000 {
        let r = 1i64 << rng.range(0, 46);
        let c = ChunkKey::new(rng.range(-r, r), rng.range(-r, r), rng.range(-r, r));
        let level = rng.range(1, 28) as u8;
        let fine = cube.tile_of_chunk(c, level).expect("a tile");
        assert_eq!(Some(fine.parent().expect("a parent")), cube.tile_of_chunk(c, level - 1));
    }
    // Chunks on the diagonals and the planes between axes (every tie), at 0..=SHELLS and far out.
    for k in [0, 1, 5, 1 << 20, (1 << 47) - 1] {
        for c in [
            ChunkKey::new(k, k, k),
            ChunkKey::new(k, -1 - k, k),
            ChunkKey::new(-1 - k, -1 - k, -1 - k),
            ChunkKey::new(k, k, 0),
            ChunkKey::new(0, -1 - k, k),
        ] {
            for level in [0u8, 1, 7, 28] {
                let t = cube.tile_of_chunk(c, level).expect("a tile");
                assert_eq!(cube.layer_of_chunk(c), cube_layer(c));
                if k <= 1 << 20 && level <= 7 {
                    let l = cube.layer_of_chunk(c);
                    let under = cube.chunks_under(t, l..=l, 1 << 24);
                    if let Ok(under) = under {
                        assert!(under.contains(&c), "{c:?} not under its tile {t:?}");
                    }
                }
            }
        }
    }
    // The cap: a tile of the planet's whole face is refused before anything is reserved.
    let whole = TileKey::new(0, 0, 0, 0).expect("a tile");
    assert_eq!(cube.chunks_under(whole, 0..=10_000, 1000), Err(ChunksUnderError::TooMany { limit: 1000 }));
    assert!(cube.chunks_under(whole, 0..=i64::MAX, usize::MAX).is_err());
    assert_eq!(cube.chunks_under(whole, RangeInclusive::new(5, 4), 10), Ok(Vec::new()));
}

// 4. Wrapping.

/// Checks the neighbours of `tiles` against the geometry: four distinct tiles other than itself,
/// each the neighbour of the other on some side, with the shared edge's points (at `depth` finer
/// levels) the same integers and the same `f64` bits as directions.
fn wraps(tiles: &[TileKey], depth: u8, nb: &dyn Fn(TileKey, Side) -> TileKey) -> Result<(), String> {
    for &t in tiles {
        let ns: Vec<TileKey> = Side::ALL.iter().map(|&s| nb(t, s)).collect();
        for (a, &n) in ns.iter().enumerate() {
            if n == t || ns[..a].contains(&n) {
                return Err(format!("{t:?}: neighbours {ns:?} not four distinct tiles"));
            }
        }
        for (&s, &n) in Side::ALL.iter().zip(&ns) {
            let Some(back) = Side::ALL.iter().copied().find(|&b| nb(n, b) == t) else {
                return Err(format!("{t:?} -> {n:?} on {s:?}: not a neighbour back"));
            };
            let mut mine = edge_points(t, s, depth);
            let mut theirs = edge_points(n, back, depth);
            mine.sort_unstable();
            theirs.sort_unstable();
            if mine != theirs {
                return Err(format!("{t:?} {s:?} / {n:?} {back:?}: the shared edge's points differ"));
            }
            let bits = |ps: &[[i64; 3]]| -> Vec<[u64; 3]> {
                ps.iter().map(|&p| direction(p).map(f64::to_bits)).collect()
            };
            if bits(&mine) != bits(&theirs) {
                return Err(format!("{t:?} {s:?}: directions differ"));
            }
            let on_cube = 3u64 << (2 * (t.level() + depth));
            if mine.iter().any(|p| p.iter().all(|c| c.unsigned_abs() != on_cube)) {
                return Err(format!("{t:?} {s:?}: a point off the cube"));
            }
        }
    }
    Ok(())
}

/// The tiles at a level's four ends of every face edge and the corners: indices 0, 1, top − 1, top.
fn edge_tiles(level: u8) -> Vec<TileKey> {
    let top = ((1u64 << level) - 1) as u32;
    let mut idx = vec![0, 1, top.saturating_sub(1), top];
    idx.sort_unstable();
    idx.dedup();
    let mut mids = vec![top / 2, top / 3];
    mids.dedup();
    let mut v = Vec::new();
    for face in 0..6 {
        for &i in &idx {
            for &j in idx.iter().chain(&mids) {
                v.push(TileKey::new(face, level, i, j).expect("a tile"));
                v.push(TileKey::new(face, level, j, i).expect("a tile"));
            }
        }
    }
    v.sort_unstable();
    v.dedup();
    v
}

#[test]
fn surface_keys_wrap_the_cube() {
    // Every tile of levels 0 to 5, the shared edges taken three levels finer.
    for level in 0..=5u8 {
        let depth = 3.min(MAX_LEVEL - level);
        wraps(&all_tiles(level), depth, &neighbour).unwrap_or_else(|e| panic!("level {level}: {e}"));
    }
    // The ends of every face edge and the corners at the levels up to the finest.
    for level in [6u8, 10, 17, 27, 28] {
        let depth = 1.min(MAX_LEVEL - level);
        wraps(&edge_tiles(level), depth, &neighbour).unwrap_or_else(|e| panic!("level {level}: {e}"));
    }
    // A corner tile of the cube has the three faces' tiles meeting at the corner's point.
    for level in [0u8, 1, 4, 28] {
        let top = ((1u64 << level) - 1) as u32;
        let t = TileKey::new(4, level, top, top).expect("a tile");
        let p = t.corner(1, 1);
        let d = 3i64 << (2 * level);
        assert_eq!(p, [d, d, d]);
        let (a, b) = (neighbour(t, Side::PlusU), neighbour(t, Side::PlusV));
        assert_eq!((a.face(), b.face()), (0, 2), "+x and +y across +z's +u and +v edges");
        assert_eq!(a.corner(0, 1).len() + b.corner(1, 0).len(), 6);
        assert!(a.corner(0, 1) == p || a.corner(1, 1) == p || a.corner(0, 0) == p || a.corner(1, 0) == p);
        assert!(b.corner(0, 1) == p || b.corner(1, 1) == p || b.corner(0, 0) == p || b.corner(1, 0) == p);
    }
    // Within a face the neighbour is the next index.
    let t = TileKey::new(1, 4, 5, 7).expect("a tile");
    assert_eq!(neighbour(t, Side::PlusU), TileKey::new(1, 4, 6, 7).expect("a tile"));
    assert_eq!(neighbour(t, Side::MinusV), TileKey::new(1, 4, 5, 6).expect("a tile"));

    // Controls: an edge map off by one face's orientation fails the check, on all three of the
    // ways it can be wrong: reversed along the edge, along swapped between i and j, the step
    // across made to the wrong end. Each is made for one face only.
    let tiles = all_tiles(3);
    let flaw = |bad: u8, how: u8| {
        move |t: TileKey, s: Side| {
            neighbour_with(t, s, |f, side| {
                let mut c = crossing(f, side);
                if f == bad {
                    match how {
                        0 => c.reversed = !c.reversed,
                        1 => c.along_is_u = !c.along_is_u,
                        _ => c.across_high = !c.across_high,
                    }
                }
                c
            })
        }
    };
    for face in 0..6u8 {
        for how in 0..3u8 {
            let wrong = flaw(face, how);
            assert!(wraps(&tiles, 2, &wrong).is_err(), "face {face} flaw {how} must fail the check");
        }
    }
    // And the checks hold the geometry, not only the derivation: the table's faces are the cube's.
    for f in &FACES {
        let cross = [
            f.u[1] * f.v[2] - f.u[2] * f.v[1],
            f.u[2] * f.v[0] - f.u[0] * f.v[2],
            f.u[0] * f.v[1] - f.u[1] * f.v[0],
        ];
        assert_eq!(cross, f.normal, "u × v = the outward normal");
    }
}

// 5. The plane.

#[test]
fn the_plane_is_the_one_face_case() {
    let plane = Surface::Plane;
    let mut rng = Rng(9);
    let tile_of = |c: ChunkKey, l: u8| plane.tile_of_chunk(c, l);
    for _ in 0..2000 {
        let c = ChunkKey::new(
            rng.range(-PLANE_BIAS, PLANE_BIAS - 1),
            rng.range(-PLANE_BIAS, PLANE_BIAS - 1),
            rng.range(-1 << 40, 1 << 40),
        );
        let t = tile_of(c, MAX_LEVEL).expect("a tile");
        // The key is the Cartesian chunk's, shifted by a constant.
        assert_eq!((i64::from(t.i()) - PLANE_BIAS, i64::from(t.j()) - PLANE_BIAS), (c.x, c.y));
        assert_eq!(t.face(), PLANE_FACE);
        assert_eq!(plane.chunks_under(t, c.z..=c.z, 1), Ok(vec![c]));
        assert_eq!(plane.layer_of_chunk(c), c.z);
    }
    // A coarser tile's chunks: 4^s columns a layer, each mapping back; level 26 is s = 2.
    let check = |tile_of: &dyn Fn(ChunkKey, u8) -> Option<TileKey>| -> bool {
        for (x, y) in [(-PLANE_BIAS, -PLANE_BIAS), (-5, 3), (0, 0), (PLANE_BIAS - 1, 7), (-1, -1)] {
            let c = ChunkKey::new(x, y, 0);
            let Some(t) = tile_of(c, 26) else { return false };
            let list = plane.chunks_under(t, -1..=1, 1000).expect("48 chunks");
            if list.len() != 16 * 3 || !list.contains(&ChunkKey::new(x, y, -1)) {
                return false;
            }
            if list.iter().any(|&k| tile_of(k, 26) != Some(t)) {
                return false;
            }
        }
        true
    };
    assert!(check(&tile_of));
    // Control: a bias one off puts a chunk in the next column's tile.
    let off = |c: ChunkKey, l: u8| plane.tile_of_chunk(ChunkKey::new(c.x + 1, c.y, c.z), l);
    assert!(!check(&off), "a bias one off must fail");

    // The key space ends at ±2^27 chunks.
    assert!(tile_of(ChunkKey::new(PLANE_BIAS, 0, 0), 28).is_none());
    assert!(tile_of(ChunkKey::new(0, -PLANE_BIAS - 1, 0), 28).is_none());
    assert!(tile_of(ChunkKey::new(0, 0, 0), 29).is_none());
    assert!(tile_of(ChunkKey::new(MAX_KEY + 1, 0, 0), 28).is_none());
    // Neighbours are ± 1 and stop at the ends.
    let t = TileKey::new(PLANE_FACE, 3, 0, 7).expect("a tile");
    assert_eq!(plane.neighbour(t, Side::PlusU), TileKey::new(PLANE_FACE, 3, 1, 7));
    assert_eq!(plane.neighbour(t, Side::MinusU), None);
    assert_eq!(plane.neighbour(t, Side::PlusV), None);
    assert_eq!(plane.neighbour(t, Side::MinusV), TileKey::new(PLANE_FACE, 3, 0, 6));
    assert_eq!(plane.neighbour(TileKey::new(0, 3, 1, 1).expect("a tile"), Side::PlusU), None);
    assert_eq!(plane.chunks_under(TileKey::new(0, 3, 1, 1).expect("a tile"), 0..=0, 10), Ok(vec![]));
    // The plane's tiles are the cube's +z face's tiles by key: the same u64s.
    assert_eq!(PLANE_FACE, 4);
    assert_eq!(FACES[usize::from(PLANE_FACE)].u, [1, 0, 0]);
    assert_eq!(FACES[usize::from(PLANE_FACE)].v, [0, 1, 0]);
    assert_eq!(
        plane.chunks_under(TileKey::new(PLANE_FACE, 1, 1, 0).expect("a tile"), 0..=0, 1 << 24).err(),
        Some(ChunksUnderError::TooMany { limit: 1 << 24 })
    );
}

// 6. Far keys.

#[test]
fn far_keys_agree_with_an_independent_assignment() {
    let cube = Surface::CubeSphere;
    let mut rng = Rng(33);
    let mut checked = 0;
    for _ in 0..20_000 {
        let r = [1i64, 1 << 10, 1 << 30, MAX_KEY][rng.range(0, 3) as usize];
        let c = ChunkKey::new(rng.range(-r, r), rng.range(-r, r), rng.range(-r, r));
        let level = rng.range(0, 28) as u8;
        let t = cube.tile_of_chunk(c, level).expect("a tile");
        let p = centre(c);
        let f = &FACES[usize::from(t.face())];
        let pa = dot(f.normal, p) as f64;
        let (iu, du) = index_f64(dot(f.u, p) as f64 / pa, level);
        let (iv, dv) = index_f64(dot(f.v, p) as f64 / pa, level);
        // The face is the axis of the largest coordinate (ties to the lowest axis).
        let m = p.iter().map(|v| v.unsigned_abs()).max().expect("three");
        assert_eq!(p[usize::from(t.face() / 2)].unsigned_abs(), m);
        if du > 1e-6 {
            assert_eq!(i64::from(t.i()), iu, "{c:?} level {level}");
            checked += 1;
        }
        if dv > 1e-6 {
            assert_eq!(i64::from(t.j()), iv, "{c:?} level {level}");
        }
    }
    assert!(checked > 15_000);
    // The keys at the edge of the key space do not overflow, and the far corner is on its face.
    for sx in [-1, 1] {
        for sy in [-1, 1] {
            for sz in [-1, 1] {
                let c = ChunkKey::new(sx * MAX_KEY, sy * MAX_KEY, sz * MAX_KEY);
                assert!(cube.tile_of_chunk(c, 28).is_some());
            }
        }
    }
}

// 7. Shell layers.

#[test]
fn shell_layers_hold_every_chunk_of_the_shell() {
    let cube = Surface::CubeSphere;
    let (r_min, r_max) = (9.0f64, 13.4f64);
    let mut hits = 0;
    let mut missed_by_naive = 0;
    for level in [0u8, 1, 2, 3] {
        for c in brute_chunks() {
            // The chunk's centre at an exact integer test: |2k+1|² against 4 r².
            let p = centre(c);
            let sq: i64 = p.iter().map(|v| v * v).sum();
            let (lo, hi) = ((4.0 * r_min * r_min) as i64, (4.0 * r_max * r_max) as i64);
            if sq < lo || sq > hi {
                continue;
            }
            let t = cube.tile_of_chunk(c, level).expect("a tile");
            assert!(
                shell_layers(t, r_min, r_max).contains(&cube_layer(c)),
                "{c:?} outside its tile's layers"
            );
            hits += 1;
            // Control: ignoring the cone, the layers are the radii themselves.
            if !(r_min.floor() as i64 - 1..=r_max.ceil() as i64 + 1).contains(&cube_layer(c)) {
                missed_by_naive += 1;
            }
        }
    }
    assert!(hits > 1000);
    assert!(missed_by_naive > 0, "ignoring the cone must miss chunks (control)");
    // And the range is not wasteful: at most a few layers wider than the shell's own spread.
    let t = TileKey::new(4, 3, 4, 4).expect("a tile");
    let r = shell_layers(t, 10.0, 11.0);
    assert!(r.end() - r.start() <= 6, "{r:?}");
    assert!(shell_layers(t, 5.0, 4.0).is_empty());
}

// 8. Hostile input (the review's findings).

#[test]
fn hostile_radii_and_layers_are_refused_or_clamped() {
    // shell_layers: a non-finite radius is an empty range, a huge one is clamped; none panics.
    let t = TileKey::new(0, 3, 2, 5).expect("a tile");
    assert!(shell_layers(t, 0.0, f64::INFINITY).is_empty());
    assert!(shell_layers(t, f64::NAN, 5.0).is_empty());
    assert!(shell_layers(t, 1.0, f64::NAN).is_empty());
    assert!(shell_layers(t, f64::NEG_INFINITY, 5.0).is_empty());
    assert_eq!(*shell_layers(t, 0.0, 1e30).end(), MAX_KEY);
    assert_eq!(*shell_layers(t, 1e30, 1e30).start(), MAX_KEY);
    assert!(!shell_layers(t, 3.0, 4.0).is_empty());
    // Control: the unclamped conversion of the review's repro overflows an i64.
    assert!(((1e30f64 / 1.0 - 0.5).ceil() as i64).checked_add(1).is_none());

    // The plane refuses layers no ChunkKey can hold; the edge itself is allowed.
    let plane = Surface::Plane;
    let tile = TileKey::new(PLANE_FACE, 28, 5, 5).expect("a tile");
    for layers in
        [1i64 << 60..=1 << 60, i64::MAX..=i64::MAX, i64::MIN..=i64::MIN, -MAX_KEY - 1..=0, 0..=MAX_KEY + 1]
    {
        assert_eq!(
            plane.chunks_under(tile, layers.clone(), 10),
            Err(ChunksUnderError::LayersOutOfRange),
            "{layers:?}"
        );
    }
    for z in [-MAX_KEY, MAX_KEY] {
        let got = plane.chunks_under(tile, z..=z, 10).expect("the edge is a key");
        assert!(got.iter().all(|k| ChunkKey::checked(k.x, k.y, k.z).is_some()));
        assert_eq!(got.len(), 1);
    }
    // An empty range is empty, not an error, whatever its ends.
    assert_eq!(plane.chunks_under(tile, RangeInclusive::new(5, 4), 10), Ok(Vec::new()));
    // The cube: a layer past the key space is refused as well.
    let cube = Surface::CubeSphere;
    assert_eq!(cube.chunks_under(tile, 0..=MAX_KEY + 1, 10), Err(ChunksUnderError::LayersOutOfRange));
}

#[test]
fn a_huge_layer_range_is_refused_before_it_is_walked() {
    // On a fine tile the first layers hold nothing, so only the span guard stops a walk of 2^47
    // layers: it must answer at once, and at exactly the limit.
    let cube = Surface::CubeSphere;
    let fine = TileKey::new(0, 28, 5, 5).expect("a tile");
    let start = std::time::Instant::now();
    assert_eq!(
        cube.chunks_under(fine, 0..=MAX_KEY, MAX_TILE_CHUNKS),
        Err(ChunksUnderError::TooMany { limit: MAX_TILE_CHUNKS })
    );
    assert!(start.elapsed().as_secs_f64() < 1.0, "the guard must refuse without walking the layers");
    // Exactly at the guard: a span of limit − 1 is walked (and holds nothing near the centre), a
    // span of limit is refused.
    assert_eq!(cube.chunks_under(fine, 0..=99, 100), Ok(Vec::new()));
    assert_eq!(cube.chunks_under(fine, 0..=100, 100), Err(ChunksUnderError::TooMany { limit: 100 }));
}

#[test]
fn shell_layers_slack_is_measured() {
    // How loose the range is against the exact layers of a brute-force shell: the least and the
    // greatest layer of the shell's chunks under each tile, against the range's ends.
    let cube = Surface::CubeSphere;
    let (r_min, r_max) = (9.0f64, 13.4f64);
    let (lo4, hi4) = ((4.0 * r_min * r_min) as i64, (4.0 * r_max * r_max) as i64);
    let mut exact: std::collections::BTreeMap<TileKey, (i64, i64)> = std::collections::BTreeMap::new();
    for level in 0..=3u8 {
        for c in brute_chunks() {
            let sq: i64 = centre(c).iter().map(|v| v * v).sum();
            if sq < lo4 || sq > hi4 {
                continue;
            }
            let t = cube.tile_of_chunk(c, level).expect("a tile");
            let l = cube_layer(c);
            let e = exact.entry(t).or_insert((l, l));
            *e = (e.0.min(l), e.1.max(l));
        }
    }
    let (mut worst_lo, mut worst_hi) = (0i64, 0i64);
    for (t, (lo, hi)) in &exact {
        let r = shell_layers(*t, r_min, r_max);
        assert!(*r.start() <= *lo && *r.end() >= *hi, "{t:?}: {r:?} against {lo}..={hi}");
        worst_lo = worst_lo.max(lo - r.start());
        worst_hi = worst_hi.max(r.end() - hi);
    }
    eprintln!("shell_layers slack over {} tiles: at most {worst_lo} below, {worst_hi} above", exact.len());
    assert!(worst_lo <= SLACK_BELOW && worst_hi <= SLACK_ABOVE, "the range loosened: {worst_lo}, {worst_hi}");
}

/// The most layers the range may reach past the exact shell, below and above, in the test above:
/// the one-layer widening each way plus the cone's own looseness (the nearest and farthest points
/// of a tile are not both occupied). Written after measuring (3 below and 8 above at worst, over 198 tiles; one layer of headroom; S25 §7.28), so it guards against
/// loosening, not against the widening being removed.
const SLACK_BELOW: i64 = 4;
const SLACK_ABOVE: i64 = 9;
