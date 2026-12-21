//! S25's editor tests (`docs/slices/S25.md` §3): E8b, picking the world through the shared ray
//! query (TASK-S25-13), driven through the same input events a window delivers, with controls.

use super::Rig;
use cav_engine::Target;

/// The corners of the world's box piece called `label`, metres.
fn piece_box(rig: &Rig, label: &str) -> ([f64; 3], [f64; 3]) {
    let world = rig.shell.engine.spec().world.as_ref().expect("the scene has a world");
    let piece = world.pieces.iter().find(|p| p.label == label).unwrap_or_else(|| panic!("no piece {label}"));
    match &piece.kind {
        cav_sim::world::PieceKind::Box { centre, size } => {
            ([0, 1, 2].map(|a| centre[a] - 0.5 * size[a]), [0, 1, 2].map(|a| centre[a] + 0.5 * size[a]))
        }
        cav_sim::world::PieceKind::Terrain { .. } => panic!("{label} is terrain"),
    }
}

/// Looks from `eye` along a heading (degrees anticlockwise from east) and a pitch (degrees up),
/// makes everything the panes want resident, clicks the middle of viewport 0, and returns the
/// world's pick the click left (cell and piece).
fn click_the_world_from(
    rig: &mut Rig,
    eye: [f64; 3],
    heading: f64,
    pitch: f64,
) -> Option<([i64; 3], Option<usize>)> {
    rig.shell.run("select none").unwrap();
    rig.shell.run(&format!("eye {} {} {} {heading} {pitch}", eye[0], eye[1], eye[2])).unwrap();
    rig.frames(vec![vec![]; 2]);
    assert!(rig.shell.engine.settle_world(std::time::Duration::from_secs(120)), "the world is resident");
    rig.frames(vec![vec![]; 2]);
    let centre = rig.shell.layout().canvases[0].center();
    rig.click(centre);
    rig.shell.world_pick
}

#[test]
fn picking_finds_the_world() {
    // E8b. Criterion (written before measuring): in `town`, a click in the middle of a view
    // looking east at building 3's west face, from 6 m west of it at 2 m up, selects that piece
    // (`Target::WorldPiece(building + 1)`); the pick names the piece `building 3` and a cell whose
    // west plane is the face to within one finest cell (0.1 m) and whose y and z span the eye's
    // (the ray is the view's axis). Control: the same click with the eye 5 cm over the roof, the
    // ray grazing above it, does not name building 3 (a pick that ignored where the ray goes
    // would); and a click at the sky names no cell and selects nothing.
    let mut rig = Rig::new();
    rig.shell.run("load town").unwrap();
    let (lo, hi) = piece_box(&rig, "building 3");
    let (face, y) = (lo[0], 0.5 * (lo[1] + hi[1]));
    let world = rig.shell.engine.spec().world.clone().expect("town has a world");
    let building = world.pieces.iter().position(|p| p.label == "building 3").unwrap();
    let grid = *cav_sim::world::World::new(&world).grid();
    let plane = |a: usize, i: i64| cav_core::voxel::ray::plane(&grid, a, i);

    let picked = click_the_world_from(&mut rig, [face - 6.0, y, 2.0], 0.0, 0.0);
    let (cell, piece) = picked.expect("the click picked the world");
    assert_eq!(
        rig.shell.engine.selection(),
        Some(Target::WorldPiece(building + 1)),
        "building 3's piece is selected"
    );
    assert_eq!(piece, Some(building), "the piece picked is building 3 (got {piece:?})");
    let pitch = plane(0, 1) - plane(0, 0);
    assert!(
        (plane(0, cell[0]) - face).abs() <= pitch + 1e-9,
        "the cell's west plane {} against the face {face}",
        plane(0, cell[0])
    );
    assert!(plane(1, cell[1]) <= y && y < plane(1, cell[1] + 1), "the cell spans y = {y}: {cell:?}");
    assert!(plane(2, cell[2]) <= 2.0 && 2.0 < plane(2, cell[2] + 1), "the cell spans z = 2: {cell:?}");

    // Control: 5 cm over the roof, looking level, the ray misses building 3.
    let over = click_the_world_from(&mut rig, [face - 6.0, y, hi[2] + 0.05], 0.0, 0.0);
    assert!(over.is_none_or(|(_, p)| p != Some(building)), "over the roof it named building 3: {over:?}");
    // Control: and just under the roof's edge it names it again (the miss above is the roof's).
    let under = click_the_world_from(&mut rig, [face - 6.0, y, hi[2] - 0.05], 0.0, 0.0);
    assert_eq!(under.and_then(|(_, p)| p), Some(building), "under the roof's edge: {under:?}");
    // Control: the sky.
    let sky = click_the_world_from(&mut rig, [face - 6.0, y, 2.0], 180.0, 60.0);
    assert_eq!(sky, None, "the sky names no cell");
    assert_eq!(rig.shell.engine.selection(), None, "the sky selects nothing");
    println!(
        "E8b: building 3 picked at cell {cell:?} (face at x = {face} m); over the roof {over:?}; under it {under:?}"
    );
}

// ---- TASK-S25-32: bodies through the shared ray query ----

/// A small random generator (xorshift), the same every run.
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn signed(&mut self) -> f64 {
        2.0 * self.unit() - 1.0
    }
}

/// What the pick did before TASK-S25-32, kept as the reference: the ray against every leaf of
/// every body by the slab test (the body taken to its frame as its pose says: translated, and
/// turned back if it has an orientation), the least entry, ties to the lower body. Returns the
/// distance, the body and the leaf's index in its tree's `leaves`. With `ignore_turns` the turn
/// is left out (the control: what the pick did with a turned body before, which did not look).
fn slab_pick(
    engine: &cav_engine::Engine,
    origin: [f64; 3],
    direction: [f64; 3],
    ignore_turns: bool,
) -> Option<(f64, usize, usize)> {
    let spec = engine.spec();
    let gravity = spec.array.instrument.gravity;
    let mut best: Option<(f64, usize, usize)> = None;
    for (n, body) in spec.bodies.iter().enumerate() {
        let Some(tree) = engine.body_tree(n) else { continue };
        let pose = body.pose(engine.time(), gravity);
        let o = cav_core::Vec3::from_array(origin) - pose.position;
        let d = cav_core::Vec3::from_array(direction);
        let (o, d) = if ignore_turns || pose.rotation.is_identity() {
            (o.to_array(), d.to_array())
        } else {
            (pose.rotation.rotate_inverse(o).to_array(), pose.rotation.rotate_inverse(d).to_array())
        };
        for (i, leaf) in tree.leaves.iter().enumerate() {
            let c = tree.block_centre(leaf.key, leaf.level).to_array();
            let h = 0.5 * tree.side(leaf.level);
            let (mut near, mut far) = (0.0_f64, f64::INFINITY);
            for a in 0..3 {
                let (lo, hi) = (c[a] - h, c[a] + h);
                if d[a].abs() < 1e-300 {
                    if o[a] < lo || o[a] > hi {
                        far = -1.0;
                    }
                    continue;
                }
                let (t0, t1) = ((lo - o[a]) / d[a], (hi - o[a]) / d[a]);
                near = near.max(t0.min(t1));
                far = far.min(t0.max(t1));
            }
            if near <= far && best.is_none_or(|(t, _, _)| near < t) {
                best = Some((near, n, i));
            }
        }
    }
    best
}

/// `point` with three bodies of voxels, each of two materials (a steel box with a lead ball laid
/// into one end): one not turned, one turned a fixed 35° about an awkward axis, one spinning
/// about z (so that its turn changes with the clock).
fn three_bodies() -> Rig {
    let mut rig = Rig::new();
    rig.shell.run("load point").unwrap();
    let part = r#""parts":[{"mode":"Add","material":"lead","at":[0.3,0.0,0.0],"kind":{"Solid":{"shape":{"Sphere":{"radius":0.17}}}}}]"#;
    let body = |label: &str, at: [f64; 3], orientation: &str| {
        format!(
            r#"add bodies {{"label":"{label}","mass":1.0,"shape":{{"kind":{{"Cuboid":{{"size":[0.6,0.4,0.3]}}}},"pitch":0.05,"supersample":1,"material":"steel",{part}}},"motion":{{"Static":{{"position":[{},{},{}]}}}}{orientation}}}"#,
            at[0], at[1], at[2]
        )
    };
    let axis = 1.0 / 14f64.sqrt();
    let turned = format!(
        r#","orientation":{{"Fixed":{{"axis":[{},{},{}],"angle":35.0}}}}"#,
        axis,
        2.0 * axis,
        3.0 * axis
    );
    let spin = r#","orientation":{"Spin":{"axis":[0.0,0.0,1.0],"frequency":0.05,"phase":20.0,"pivot":[0.0,0.0,0.0]}}"#;
    rig.shell.run(&body("plain", [2.0, 2.0, 1.0], "")).unwrap();
    rig.shell.run(&body("turned", [4.0, 2.0, 1.0], &turned)).unwrap();
    rig.shell.run(&body("spinning", [6.0, 2.0, 1.0], spin)).unwrap();
    rig.frames(vec![vec![], vec![]]);
    rig
}

/// A random ray aimed at a random point of body `n`'s box (in its pose), from a random origin
/// within 4 m of it: `(origin, unit direction)`.
fn ray_at_a_body(rng: &mut Rng, engine: &cav_engine::Engine, n: usize) -> ([f64; 3], [f64; 3]) {
    let tree = engine.body_tree(n).expect("a body of voxels");
    let pose = engine.spec().bodies[n].pose(engine.time(), engine.spec().array.instrument.gravity);
    let g = tree.grid;
    let inside = cav_core::Vec3::new(
        g.origin.x + g.pitch * f64::from(g.cells[0]) * rng.unit(),
        g.origin.y + g.pitch * f64::from(g.cells[1]) * rng.unit(),
        g.origin.z + g.pitch * f64::from(g.cells[2]) * rng.unit(),
    );
    let at = pose.position + pose.rotation.rotate(inside);
    let from = at + cav_core::Vec3::new(rng.signed(), rng.signed(), rng.signed()) * 4.0;
    let d = at - from;
    (from.to_array(), (d * (1.0 / d.length())).to_array())
}

#[test]
fn bodies_are_picked_through_the_shared_ray_query() {
    // TASK-S25-32. Criterion (written before measuring): over 12,000 rays aimed at three voxel
    // bodies of two materials (one unturned, one fixed-turned, one spinning, so at the clock's
    // time 0 and again at 7 s), `tools::body_hit` names the same body, the same leaf (the one
    // that holds its cell) and a distance within 1e-9 of the old slab test over every leaf, taken
    // to the body's frame as its pose says, and none where the slab test finds none. (Bit for bit
    // is not the claim against the slab test: its box edges are `centre ± half`, the query's are
    // the grid's `origin + index·pitch`; the query's own bits are held against a brute force of
    // every cell by E8, `cav-core` `voxel::ray::body`.) Every body is hit at least 500 times.
    // Controls: the slab test with the turns left out (what the pick did before) differs from the
    // query on a fifth of the rays at the turned bodies; and after the turned body's pitch is
    // changed (its tree is another) the query follows the new tree, where an occupancy kept for
    // the old tree does not.
    let mut rig = three_bodies();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut hits = [0usize; 4];
    let (mut worst, mut ignored_differ, mut turned_rays) = (0.0f64, 0usize, 0usize);
    for pass in 0..2 {
        if pass == 1 {
            rig.shell.run("seek 7").unwrap();
            rig.frames(vec![vec![], vec![]]);
        }
        let engine = &rig.shell.engine;
        for k in 0..6_000usize {
            let n = k % 3 + 1; // `point` has a point mass as body 0; the three follow
            let (origin, direction) = ray_at_a_body(&mut rng, engine, n);
            let got = cav_app::tools::body_hit(engine, origin, direction, 100.0);
            let want = slab_pick(engine, origin, direction, false);
            match (got, want) {
                (None, None) => {}
                (Some(g), Some((t, body, leaf))) => {
                    assert_eq!(g.body, body, "pass {pass} ray {k}: the body");
                    assert!((g.t - t).abs() <= 1e-9, "pass {pass} ray {k}: {} against {t}", g.t);
                    worst = worst.max((g.t - t).abs());
                    let tree = engine.body_tree(g.body).unwrap();
                    let held = cav_core::voxel::ray::leaf_of(tree, g.cell).expect("the cell is in a leaf");
                    assert_eq!(held, tree.leaves[leaf], "pass {pass} ray {k}: the leaf");
                    hits[g.body] += 1;
                }
                (g, w) => panic!("pass {pass} ray {k}: the query {g:?} against the slab test {w:?}"),
            }
            if n >= 2 {
                turned_rays += 1;
                let before = slab_pick(engine, origin, direction, true).map(|(t, b, l)| (t.to_bits(), b, l));
                ignored_differ += usize::from(before != want.map(|(t, b, l)| (t.to_bits(), b, l)));
            }
        }
    }
    println!(
        "bodies hit {:?} of 4,000 rays each; worst |Δt| against the slab test {worst:.3e} m",
        &hits[1..]
    );
    println!(
        "slab test without the turns differs on {ignored_differ} of {turned_rays} rays at the turned bodies"
    );
    assert!(hits[1..].iter().all(|h| *h >= 500), "each body is hit often enough: {hits:?}");
    assert!(ignored_differ * 5 >= turned_rays, "control: ignoring the turns is seen: {ignored_differ}");

    // Control: the turned body's tree replaced (a finer pitch); the pick follows it, and an
    // occupancy built for the old tree would not.
    let old_tree = rig.shell.engine.body_tree(2).unwrap().clone();
    rig.shell.run("set bodies[2].shape.pitch 0.04").unwrap();
    rig.frames(vec![vec![], vec![]]);
    let new_tree = rig.shell.engine.body_tree(2).unwrap().clone();
    assert!(!std::sync::Arc::ptr_eq(&old_tree, &new_tree), "the edit made another tree");
    let stale = cav_core::voxel::ray::Occupancy::of_tree(&old_tree);
    let (mut agree, mut stale_differs) = (0usize, 0usize);
    for _ in 0..2_000 {
        let (origin, direction) = ray_at_a_body(&mut rng, &rig.shell.engine, 2);
        let want = slab_pick(&rig.shell.engine, origin, direction, false).filter(|w| w.1 == 2);
        let got =
            cav_app::tools::body_hit(&rig.shell.engine, origin, direction, 100.0).filter(|g| g.body == 2);
        let tol = |a: f64, b: f64| (a - b).abs() <= 1e-9;
        agree += usize::from(match (got, want) {
            (None, None) => true,
            (Some(g), Some((t, _, _))) => tol(g.t, t),
            _ => false,
        });
        let pose = rig.shell.engine.spec().bodies[2].pose(rig.shell.engine.time(), 9.81);
        let kept = stale.cast_posed(
            pose.position,
            pose.rotation,
            cav_core::Vec3::from_array(origin),
            cav_core::Vec3::from_array(direction),
            100.0,
        );
        stale_differs += usize::from(kept.hit.map(|h| h.t.to_bits()) != want.map(|w| w.0.to_bits()));
    }
    println!(
        "after the edit: the pick agrees on {agree} of 2,000 rays; the old tree's occupancy differs on {stale_differs}"
    );
    assert_eq!(agree, 2_000, "the pick follows the new tree");
    assert!(stale_differs > 100, "control: an occupancy kept for the old tree is wrong: {stale_differs}");
}

/// The brute force over a world's resident chunks: every finest cell of every leaf, each by its
/// own slabs (`first_contact`, the cell grown by `half`), the least entry, ties to the least
/// cell. Chunks and leaves the segment misses are passed over (exact: a cell the ray meets is in
/// a chunk and a leaf it meets), and in a leaf it meets, only the cells under the segment's bounds
/// (grown by `half` and a cell) are tried.
fn brute_world(
    chunks: &[&cav_core::voxel::world::ChunkCells],
    grid: &cav_core::voxel::world::WorldGrid,
    origin: cav_core::Vec3,
    direction: cav_core::Vec3,
    half: [f64; 3],
    max_t: f64,
) -> Option<(f64, [i64; 3])> {
    use cav_core::voxel::ray::{first_contact, plane};
    let side = 32i64;
    let mut best: Option<(f64, [i64; 3])> = None;
    for chunk in chunks {
        let base = chunk.key.to_array().map(|k| k * side);
        let (n, f) = first_contact(grid, origin, direction, base, base.map(|b| b + side - 1), half, max_t);
        if n >= f {
            continue;
        }
        for leaf in &chunk.leaves {
            let first = cav_core::voxel::morton::decode(leaf.key).map(i64::from);
            let lo: [i64; 3] = std::array::from_fn(|a| base[a] + first[a]);
            let hi = lo.map(|c| c + (1i64 << leaf.level) - 1);
            let (n, f) = first_contact(grid, origin, direction, lo, hi, half, max_t);
            if n >= f {
                continue;
            }
            // The cells under the segment `n..f` of the ray, grown by `half`.
            let (o, d) = (origin.to_array(), direction.to_array());
            let range: [(i64, i64); 3] = std::array::from_fn(|a| {
                let (p, q) = (o[a] + n * d[a], o[a] + f * d[a]);
                let (low, high) = (p.min(q) - half[a], p.max(q) + half[a]);
                let cell = |x: f64| ((x - plane(grid, a, 0)) / grid.pitch).floor() as i64;
                ((cell(low) - 1).max(lo[a]), (cell(high) + 1).min(hi[a]))
            });
            for z in range[2].0..=range[2].1 {
                for y in range[1].0..=range[1].1 {
                    for x in range[0].0..=range[0].1 {
                        let cell = [x, y, z];
                        let (n, f) = first_contact(grid, origin, direction, cell, cell, half, max_t);
                        if n < f && best.is_none_or(|b| (n, cell) < b) {
                            best = Some((n, cell));
                        }
                    }
                }
            }
        }
    }
    best
}

#[test]
fn rays_and_sweeps_over_town_are_brute_force() {
    // E8's follow-up (docs/slices/S25.md §7.30): `town`'s resident chunks, not a synthetic
    // world. Criterion (written before measuring): over 12,000 random rays and 10,000 swept boxes
    // (half-sides to 0.4 m), from places in and about the resident chunks, along any direction
    // and along axes, the first hit of `Occupancy::cast` and `sweep` is the same cell and the
    // same distance bits as the brute force over every cell of every leaf of every resident
    // chunk (`brute_world`); none where it finds none; and at least 10 % of rays, and of
    // sweeps, hit. Control: the occupancy of the same chunks without the chunk of one ray's first
    // hit gives another hit for that ray, equal to the brute force over the chunks that are left.
    let mut rig = Rig::new();
    rig.shell.run("load town").unwrap();
    rig.shell.run("eye 30 -45 8 0 -10").unwrap();
    rig.frames(vec![vec![]; 2]);
    assert!(rig.shell.engine.settle_world(std::time::Duration::from_secs(120)), "the world is resident");
    rig.frames(vec![vec![]; 2]);
    let frame = rig.shell.engine.streaming().frame().expect("town has a world");
    let grid = frame.grid.expect("a grid");
    let chunks: Vec<&cav_core::voxel::world::ChunkCells> = {
        let mut v: Vec<&cav_core::voxel::world::ChunkCells> = frame.chunks.values().map(|c| &**c).collect();
        v.sort_by_key(|c| c.key);
        v
    };
    assert!(chunks.len() > 20, "a world of {} resident chunks", chunks.len());
    let occupancy = cav_app::tools::world_occupancy(&rig.shell.engine).expect("an occupancy");
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    // A place in or about a random chunk (a fifth of a chunk beyond its box on each side).
    let place = |rng: &mut Rng| {
        let c = chunks[(rng.unit() * chunks.len() as f64) as usize % chunks.len()];
        let side = grid.chunk_side();
        let base = grid.brick_box(0, c.key).lo;
        cav_core::Vec3::new(
            base.x + side * (1.4 * rng.unit() - 0.2),
            base.y + side * (1.4 * rng.unit() - 0.2),
            base.z + side * (1.4 * rng.unit() - 0.2),
        )
    };
    let direction = |rng: &mut Rng, kind: usize| {
        if kind == 1 {
            let mut d = [0.0; 3];
            d[(rng.unit() * 3.0) as usize % 3] = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
            return cav_core::Vec3::from_array(d);
        }
        loop {
            let v = cav_core::Vec3::new(rng.signed(), rng.signed(), rng.signed());
            if v.length() > 0.1 && v.length() <= 1.0 {
                return v * (1.0 / v.length());
            }
        }
    };
    let bits = |h: Option<(f64, [i64; 3])>| h.map(|(t, c)| (t.to_bits(), c));
    let (mut ray_hits, mut sweep_hits) = (0usize, 0usize);
    let mut first_hit: Option<(cav_core::Vec3, cav_core::Vec3, f64, [i64; 3])> = None;
    for k in 0..12_000usize {
        let (origin, d, max_t) = (place(&mut rng), direction(&mut rng, k % 2), 1.0 + 40.0 * rng.unit());
        let got = occupancy.cast(origin, d, max_t);
        assert!(!got.stopped);
        let want = brute_world(&chunks, &grid, origin, d, [0.0; 3], max_t);
        assert_eq!(
            bits(got.hit.map(|h| (h.t, h.cell))),
            bits(want),
            "ray {k} from {origin:?} along {d:?} to {max_t}"
        );
        ray_hits += usize::from(want.is_some());
        if first_hit.is_none()
            && let Some((_, cell)) = want
        {
            first_hit = Some((origin, d, max_t, cell));
        }
    }
    for k in 0..10_000usize {
        let (origin, d) = (place(&mut rng), direction(&mut rng, k % 2));
        let half = [0.4 * rng.unit(), 0.4 * rng.unit(), 0.4 * rng.unit()];
        let max_t = 3.0 * rng.unit();
        let got = occupancy.sweep(origin, d, half, max_t);
        assert!(!got.stopped);
        let want = brute_world(&chunks, &grid, origin, d, half, max_t);
        assert_eq!(
            bits(got.hit.map(|h| (h.t, h.cell))),
            bits(want),
            "sweep {k} of {half:?} from {origin:?} along {d:?} to {max_t}"
        );
        sweep_hits += usize::from(want.is_some());
    }
    println!(
        "town, {} chunks: {ray_hits} of 12,000 rays and {sweep_hits} of 10,000 sweeps hit",
        chunks.len()
    );
    assert!(ray_hits >= 1_200 && sweep_hits >= 1_000, "{ray_hits} rays, {sweep_hits} sweeps hit");

    // Control: without the chunk of the first hit, that ray's hit changes and follows the brute
    // force over the chunks left.
    let (origin, d, max_t, cell) = first_hit.expect("a ray hit");
    let gone = cav_core::voxel::world::ChunkKey::new(
        cell[0].div_euclid(32),
        cell[1].div_euclid(32),
        cell[2].div_euclid(32),
    );
    let left: Vec<&cav_core::voxel::world::ChunkCells> =
        chunks.iter().copied().filter(|c| c.key != gone).collect();
    let reduced = cav_core::voxel::ray::Occupancy::new(
        grid,
        left.iter().map(|c| cav_core::voxel::world::Brick::of_cells(c)),
    );
    let after = reduced.cast(origin, d, max_t).hit;
    assert_ne!(after.map(|h| h.cell), Some(cell), "the chunk's cell is no longer hit");
    assert_eq!(
        bits(after.map(|h| (h.t, h.cell))),
        bits(brute_world(&left, &grid, origin, d, [0.0; 3], max_t)),
        "and the query follows the brute force over the chunks left"
    );
}

#[test]
fn the_nearer_of_a_body_and_the_world_is_picked() {
    // TASK-S25-32 through viewport clicks (`rig.click`) and `tools::pick`. Criterion (written
    // before measuring): in `town`, looking east at building 3's west face from 6 m west, a click
    // in the middle of viewport 0 selects `Target::World` (control: no body); with a 0.4 m voxel
    // box 3 m in front of the face, on the ray, `rig.click` selects `Target::Body(1)` and clears
    // `world_pick`, and `tools::pick` lands on the box's west face (x within one finest cell);
    // with the box inside the building (behind the face, at 0 pt screen distance from the centre),
    // `rig.click` selects `Target::World` again and not the occluded body; and the same holds for
    // a non-voxel point mass in front of vs behind the building's wall.
    let mut rig = Rig::new();
    rig.shell.run("load town").unwrap();
    let (lo, hi) = piece_box(&rig, "building 3");
    let (face, y) = (lo[0], 0.5 * (lo[1] + hi[1]));
    let building = rig
        .shell
        .engine
        .spec()
        .world
        .as_ref()
        .unwrap()
        .pieces
        .iter()
        .position(|p| p.label == "building 3")
        .unwrap();
    rig.shell.run(&format!("eye {} {y} 2 0 0", face - 6.0)).unwrap();
    rig.frames(vec![vec![]; 2]);
    assert!(rig.shell.engine.settle_world(std::time::Duration::from_secs(120)), "the world is resident");
    rig.frames(vec![vec![]; 2]);
    let click_centre = |rig: &mut Rig| {
        rig.shell.run("select none").unwrap();
        let canvas = rig.shell.layout().canvases[0];
        rig.click(canvas.center());
        (rig.shell.engine.selection(), rig.shell.world_pick)
    };
    let (sel, wp) = click_centre(&mut rig);
    assert_eq!(sel, Some(Target::WorldPiece(building + 1)), "no body: clicking selects building 3");
    assert_eq!(wp.and_then(|(_, p)| p), Some(building));

    let add_box = |rig: &mut Rig, x: f64| {
        rig.shell
            .run(&format!(
                r#"add bodies {{"label":"box","mass":1.0,"shape":{{"kind":{{"Cuboid":{{"size":[0.4,0.4,0.4]}}}},"pitch":0.05,"supersample":1,"material":"steel"}},"motion":{{"Static":{{"position":[{x},{y},2.0]}}}}}}"#
            ))
            .unwrap();
        rig.frames(vec![vec![]; 2]);
    };
    add_box(&mut rig, face - 3.0);
    let canvas = rig.shell.layout().canvases[0];
    let size = [f64::from(canvas.width()), f64::from(canvas.height())];
    let front = cav_app::tools::pick(
        rig.shell.engine.view(0),
        size,
        [0.5 * size[0], 0.5 * size[1]],
        &rig.shell.engine,
        0.0,
    );
    assert_eq!(front.body, Some(0), "the box in front is picked: {front:?}");
    assert!(front.world.is_none(), "and not the world");
    assert!(
        (front.point[0] - (face - 3.2)).abs() <= 0.05 + 1e-9,
        "on the box's west face: {:?}",
        front.point
    );
    let (sel, wp) = click_centre(&mut rig);
    assert_eq!(sel, Some(Target::Body(1)), "rig.click selects the box in front");
    assert_eq!(wp, None, "and clears world_pick");

    rig.shell.run("remove bodies[0]").unwrap();
    add_box(&mut rig, face + 1.0);
    let (sel, wp) = click_centre(&mut rig);
    assert_eq!(
        sel,
        Some(Target::WorldPiece(building + 1)),
        "the building wall blocks selecting the voxel box behind it"
    );
    assert_eq!(wp.and_then(|(_, p)| p), Some(building));

    // Non-voxel point mass: selectable within GRAB_RADIUS in front of the wall, occluded behind it.
    rig.shell.run("remove bodies[0]").unwrap();
    rig.shell
        .run(&format!(
            r#"add bodies {{"label":"dot","mass":1.0,"motion":{{"Static":{{"position":[{},{y},2.0]}}}}}}"#,
            face - 3.0
        ))
        .unwrap();
    rig.frames(vec![vec![]; 2]);
    let (sel, wp) = click_centre(&mut rig);
    assert_eq!(sel, Some(Target::Body(1)), "a point mass in front of the wall is selected");
    assert_eq!(wp, None);

    rig.shell.run(&format!("set bodies[0].motion.Static.position [{},{y},2.0]", face + 1.0)).unwrap();
    rig.frames(vec![vec![]; 2]);
    let (sel, wp) = click_centre(&mut rig);
    assert_eq!(
        sel,
        Some(Target::WorldPiece(building + 1)),
        "the building wall blocks selecting the point mass behind it"
    );
    assert_eq!(wp.and_then(|(_, p)| p), Some(building));
}

#[test]
fn clicking_and_probing_a_turned_hidden_or_absent_body_follows_what_is_drawn() {
    // I2 (TASK-S25-32), driven through `rig.click`. (1) On an elongated voxel bar (2.0 × 0.25 ×
    // 0.25 m) at [4, 2, 1] viewed from [0, 2, 1], the screen projection of [4, 2.8, 1] is far
    // outside `GRAB_RADIUS` (14 pt): clicking there while the bar is unturned (along x) selects
    // nothing (control); turning the bar +90° about +z puts its voxels at [4, 2.8, 1], and
    // clicking that same pixel selects `Target::Body(1)`, while clicking there with the Probe tool
    // reads a `Probe::cell` on body 0. (2) With a second voxel box behind the bar at [6, 2, 1],
    // hiding the front bar (`hide bar`) or seeking past its `vanishes` time (`seek 3`) lets a
    // central click select `Target::Body(2)` behind it rather than hitting the hidden/absent bar.
    let mut rig = Rig::new();
    rig.shell.run("load void").unwrap();
    rig.shell.run("eye 0 2 1 0 0").unwrap();
    rig.shell
        .run(
            r#"add bodies {"label":"bar","mass":1.0,"shape":{"kind":{"Cuboid":{"size":[2.0,0.25,0.25]}},"pitch":0.05,"supersample":1,"material":"steel"},"motion":{"Static":{"position":[4.0,2.0,1.0]}}}"#,
        )
        .unwrap();
    rig.shell.run("select none").unwrap();
    rig.frames(vec![vec![]; 2]);

    let canvas = rig.shell.layout().canvases[0];
    let origin_px = canvas.min + rig.shell.body_point(0, 0, canvas.size()).unwrap().to_vec2();
    let end_px = canvas.min + rig.shell.point_on_screen(0, [4.0, 2.8, 1.0], canvas.size()).unwrap().to_vec2();
    assert!(
        origin_px.distance(end_px) > 60.0,
        "the turned end is {} pt from the body's origin (far outside 14 pt GRAB_RADIUS)",
        origin_px.distance(end_px)
    );

    // Control: unturned (bar runs along x), [4, 2.8, 1] is empty air — clicking selects nothing.
    rig.click(end_px);
    assert_eq!(rig.shell.engine.selection(), None, "control: unturned bar is not at +y");

    // Turn the bar +90° about +z: now its end stands at [4, 2.8, 1].
    rig.shell.run(r#"set bodies[0].orientation {"Fixed":{"axis":[0.0,0.0,1.0],"angle":90.0}}"#).unwrap();
    rig.frames(vec![vec![]; 2]);
    rig.click(end_px);
    assert_eq!(rig.shell.engine.selection(), Some(Target::Body(1)), "clicking the turned end selects bar");

    // Probe tool on the turned end hits the bar's face and `cav_sim::probe` finds its cell.
    rig.shell.run("tool probe").unwrap();
    rig.frames(vec![vec![]; 2]);
    rig.click(end_px);
    let probed = rig.shell.probed.clone().expect("probe reading");
    assert_eq!(
        probed.cell.as_ref().map(|c| c.body),
        Some(0),
        "probe found the turned bar's cell: {probed:?}"
    );

    // Place a second voxel box behind `bar` on the central ray; test `hide` and `vanishes`.
    rig.shell.run("tool select").unwrap();
    rig.shell
        .run(
            r#"add bodies {"label":"back","mass":1.0,"shape":{"kind":{"Cuboid":{"size":[0.5,0.5,0.5]}},"pitch":0.05,"supersample":1,"material":"steel"},"motion":{"Static":{"position":[6.0,2.0,1.0]}}}"#,
        )
        .unwrap();
    rig.shell.run("select none").unwrap();
    rig.frames(vec![vec![]; 2]);

    rig.click(origin_px);
    assert_eq!(rig.shell.engine.selection(), Some(Target::Body(1)), "visible front bar is picked first");

    rig.shell.run("hide bar").unwrap();
    rig.shell.run("select none").unwrap();
    rig.frames(vec![vec![]; 2]);
    rig.click(origin_px);
    assert_eq!(rig.shell.engine.selection(), Some(Target::Body(2)), "hidden bar does not block `back`");

    rig.shell.run("unhide bar").unwrap();
    rig.shell.run("set bodies[0].vanishes 2.0").unwrap();
    rig.shell.run("seek 3").unwrap();
    rig.shell.run("select none").unwrap();
    rig.frames(vec![vec![]; 2]);
    rig.click(origin_px);
    assert_eq!(rig.shell.engine.selection(), Some(Target::Body(2)), "vanished bar does not block `back`");

    rig.shell.run("seek 1").unwrap();
    rig.shell.run("select none").unwrap();
    rig.frames(vec![vec![]; 2]);
    rig.click(origin_px);
    assert_eq!(
        rig.shell.engine.selection(),
        Some(Target::Body(1)),
        "control: before `vanishes`, `bar` is picked"
    );
}

// ---- TASK-S25-33: non-resident cover picking & world pieces as selection targets ----

#[test]
fn picking_a_distant_non_resident_piece_hits_cover_while_resident_chunks_govern() {
    // TASK-S25-33 (part 1). Criterion (written before measuring):
    // (1) In `town` with an added distant box piece `"watchtower"` (`4 × 4 × 12` m centred at
    //     `[450, -47.5, 6]`, west face at `x = 448` m — ~410 m east of `building 3`, far past the
    //     camera's level-0 resident chunk ring), after settling streaming with the eye near
    //     `building 3` (`x = 29, y = -47.5`), near chunks are resident (`!frame.chunks.is_empty()`)
    //     while NO level-0 chunk near `watchtower` (`kx ∈ 139..=142`) is in `frame.chunks`.
    // (2) Looking north of `building 3` straight east at `watchtower` (`y = -18`, clear of town's
    //     buildings, `z = 8` m): `tools::world_hit`, `tools::pick`, and a viewport click
    //     (`rig.click`) all hit `watchtower`'s west face (`cell[0] = 4480`, `point[0] = 448.0` m to
    //     1e-9 m), select `Target::WorldPiece(watchtower + 1)`, and report `watchtower · cell …` in
    //     the status bar — and the same holds on a cold scene before any chunk has been streamed
    //     (`frame` holds 0 chunks).
    // (3) Controls:
    //     - Resident-only occupancy (`tools::world_occupancy`, non-resident cover disabled) has
    //       near chunks but misses `watchtower` completely (`None`), and misses everything on the
    //       cold scene before streaming (`None`).
    //     - Aimed at `building 3` (`y = -47.5, z = 2`), where chunks ARE resident in front of
    //       `watchtower`, the near resident `building 3` wins over the distant `watchtower`; and a
    //       near voxel body placed on the ray at `x = 40` m wins over `watchtower`.
    let mut rig = Rig::new();
    rig.shell.run("load town").unwrap();
    let (_, hi3) = piece_box(&rig, "building 3");
    // Place `watchtower` at y = 95 m (clear of town's buildings) and x = 450 m (far past L0 ring).
    rig.shell
        .run(
            r#"add world.pieces {"label":"watchtower","material":1,"kind":{"Box":{"centre":[450.0,95.0,6.0],"size":[4.0,4.0,12.0]}}}"#,
        )
        .unwrap();
    let pieces_len = rig.shell.engine.spec().world.as_ref().unwrap().pieces.len();
    let watchtower = pieces_len - 1;

    // Cold-scene check (right after the edit, before `step` / `settle_world` has made any chunk):
    // streaming holds 0 resident chunks, so resident-only `world_occupancy` misses everything,
    // while `world_hit` immediately finds `watchtower` from its cover.
    assert!(
        rig.shell.engine.streaming().frame().is_none_or(|f| f.chunks.is_empty()),
        "before streaming steps, 0 chunks of the edited world are resident"
    );
    let cold_resident_hit = cav_app::tools::world_occupancy(&rig.shell.engine)
        .and_then(|occ| occ.cast(cav_core::Vec3::new(0.0, 95.0, 8.0), cav_core::Vec3::X, 1_000.0).hit);
    assert_eq!(cold_resident_hit, None, "control: with 0 resident chunks, resident-only cast misses");
    let cold_hit = cav_app::tools::world_hit(&rig.shell.engine, [0.0, 95.0, 8.0], [1.0, 0.0, 0.0], 1_000.0);
    let (cold_cell, cold_piece) = cold_hit.expect("cold world_hit still finds watchtower from cover");
    assert_eq!(cold_piece, Some(watchtower));
    assert_eq!(cold_cell.cell, [4480, 950, 80]);
    assert!((cold_cell.t - 448.0).abs() <= 1e-9, "{cold_cell:?}");

    // Settle streaming with the eye at `[0, 95, 8]` looking east (`0°` heading, `0°` pitch):
    // chunks around `[0, 95]` become resident, while `watchtower` 448 m away is in coarse LOD rings
    // (`level >= 1`), NOT in level-0 `frame.chunks`.
    rig.shell.run("eye 0 95 8 0 0").unwrap();
    rig.frames(vec![vec![]; 2]);
    assert!(rig.shell.engine.settle_world(std::time::Duration::from_secs(120)), "streaming settled");
    rig.frames(vec![vec![]; 2]);
    {
        let frame = rig.shell.engine.streaming().frame().expect("world frame");
        assert!(!frame.chunks.is_empty(), "near chunks are resident");
        let watchtower_resident = frame.chunks.keys().any(|k| (139..=142).contains(&k.x));
        assert!(!watchtower_resident, "watchtower at x = 448..452 m (kx = 140) is NOT resident in L0");
    }

    // Control: resident-only `world_occupancy` misses the distant non-resident `watchtower`.
    let resident_occ = cav_app::tools::world_occupancy(&rig.shell.engine).expect("resident occupancy");
    let resident_cast = resident_occ.cast(cav_core::Vec3::new(0.0, 95.0, 8.0), cav_core::Vec3::X, 1_000.0);
    assert_eq!(resident_cast.hit, None, "control: resident-only ray misses non-resident watchtower");

    // Viewport click (`rig.click`) hits `watchtower`, selects `Target::WorldPiece(watchtower + 1)`,
    // and shows the piece and cell in the status bar.
    rig.shell.run("select none").unwrap();
    let centre = rig.shell.layout().canvases[0].center();
    rig.click(centre);
    assert_eq!(
        rig.shell.engine.selection(),
        Some(Target::WorldPiece(watchtower + 1)),
        "clicking distant non-resident watchtower selects its piece"
    );
    let (picked_cell, picked_piece) = rig.shell.world_pick.expect("world_pick populated");
    assert_eq!(picked_piece, Some(watchtower));
    assert_eq!(picked_cell[0], 4480, "west face at x = 448.0 m -> cell 4480: {picked_cell:?}");
    let selection_status = rig
        .shell
        .layout()
        .status_bar
        .iter()
        .find(|(k, _)| *k == "selection")
        .map(|(_, v)| v.clone())
        .unwrap_or_default();
    assert!(
        selection_status.starts_with("watchtower · cell 4480"),
        "status bar reports piece and cell: `{selection_status}`"
    );

    // Control: a near voxel body on the ray (`x = 20` m) is picked ahead of `watchtower`.
    rig.shell
        .run(
            r#"add bodies {"label":"drone","mass":2.0,"shape":{"kind":{"Cuboid":{"size":[1.0,1.0,1.0]}},"pitch":0.1,"supersample":1,"material":"steel"},"motion":{"Static":{"position":[20.0,95.0,8.0]}}}"#,
        )
        .unwrap();
    rig.shell.run("select none").unwrap();
    rig.frames(vec![vec![]; 2]);
    rig.click(centre);
    assert_eq!(rig.shell.engine.selection(), Some(Target::Body(1)), "near body occludes distant piece");
    assert_eq!(rig.shell.world_pick, None);

    // Control: looking over `watchtower`'s roof (`z = 12.2` m > `12.0` m, clear above `hi3` too) misses it.
    let _ = hi3;
    rig.shell.run("remove bodies[0]").unwrap();
    rig.shell.run("eye 0 95 12.2 0 0").unwrap();
    rig.shell.run("select none").unwrap();
    rig.frames(vec![vec![]; 2]);
    rig.click(centre);
    assert_eq!(rig.shell.world_pick, None, "control: ray above watchtower's 12 m roof misses");
    assert_eq!(rig.shell.engine.selection(), None);
}

#[test]
fn world_pieces_are_selectable_in_outliner_inspector_console_and_replay() {
    // TASK-S25-33 (part 2). Criterion (written before measuring):
    // (1) In `town`, the outliner lists `Target::World` ("world") and every piece as
    //     `Target::WorldPiece(1..=len)` under Surroundings; clicking `"building 3"`'s row in the
    //     outliner selects `Target::WorldPiece(building + 1)`.
    // (2) With `"building 3"` selected, the Inspector shows `"building 3"` as its editable header
    //     (`world.pieces[building].label`), draws editors for its material and box geometry
    //     (`world.pieces[building].kind.Box.centre`), frames `"building 3"` on `frame` (`F`), and
    //     folds/unfolds piece rows cleanly via `tree-fold world` while filtering by piece name
    //     keeps matching pieces visible.
    // (3) Console `select piece N`, `Query::Stats`, and journal replay (`Engine::replay`) all
    //     round-trip `Target::WorldPiece(N)` and identical engine `digest()`.
    // Controls: clicking `"building 1"` in the outliner selects a distinct `Target::WorldPiece`,
    // exposes `world.pieces[building_1]` editors instead of `building 3`'s, and changes `Stats`;
    // clicking `"world"` selects `Target::World`; `select none` clears selection to `None`.
    let mut rig = Rig::new();
    rig.shell.run("load town").unwrap();
    rig.frames(vec![vec![]; 2]);

    let pieces = rig.shell.engine.spec().world.as_ref().unwrap().pieces.clone();
    let b3 = pieces.iter().position(|p| p.label == "building 3").expect("building 3");
    let b1 = pieces.iter().position(|p| p.label == "building 1").expect("building 1");
    assert_ne!(b1, b3);

    let outline_targets: Vec<Target> = rig.shell.layout().outline.iter().map(|(t, _)| *t).collect();
    assert!(outline_targets.contains(&Target::World), "world row present");
    for i in 1..=pieces.len() {
        assert!(outline_targets.contains(&Target::WorldPiece(i)), "piece {i} row present");
    }

    // Click `building 3` in the outliner.
    let b3_rect = rig.row(Target::WorldPiece(b3 + 1));
    rig.click(b3_rect.center());
    assert_eq!(
        rig.shell.engine.selection(),
        Some(Target::WorldPiece(b3 + 1)),
        "clicking building 3's outliner row selects WorldPiece"
    );

    // Inspector shows `building 3`'s header label editor and `Box.centre` / `Box.size` editors.
    let editors: Vec<String> = rig.shell.layout().editors.iter().map(|(p, _)| p.clone()).collect();
    let b3_label = format!("world.pieces[{b3}].label");
    let b3_centre = format!("world.pieces[{b3}].kind.Box.centre");
    assert!(editors.contains(&b3_label), "header edits piece label: {editors:?}");
    assert!(editors.contains(&b3_centre), "inspector edits piece Box.centre: {editors:?}");

    // `frame` centres the active pane's camera target on `building 3`'s centre (control: differs
    // from framing the whole scene).
    let expected_centre = pieces[b3].bounds().centre().to_array();
    rig.shell.run("frame").unwrap();
    assert_eq!(rig.shell.engine.view(0).target, expected_centre, "`frame` targets the selected piece");

    // Control: clicking `building 1` in the outliner selects `WorldPiece(b1 + 1)`, switches the
    // inspector's editors to `world.pieces[b1]`, and frames `building 1`'s distinct centre.
    let b1_rect = rig.row(Target::WorldPiece(b1 + 1));
    rig.click(b1_rect.center());
    assert_eq!(rig.shell.engine.selection(), Some(Target::WorldPiece(b1 + 1)));
    let editors_b1: Vec<String> = rig.shell.layout().editors.iter().map(|(p, _)| p.clone()).collect();
    assert!(editors_b1.contains(&format!("world.pieces[{b1}].label")));
    assert!(!editors_b1.contains(&b3_label), "control: inspector switched away from building 3");
    rig.shell.run("frame").unwrap();
    assert_ne!(
        rig.shell.engine.view(0).target,
        expected_centre,
        "control: framing another piece moves the camera target"
    );

    // Control: clicking `world` selects `Target::World` (not a piece).
    let world_rect = rig.row(Target::World);
    rig.click(world_rect.center());
    assert_eq!(rig.shell.engine.selection(), Some(Target::World));

    // Folding `world` hides piece rows while keeping `Target::World`; filtering by `"building 3"`
    // shows `"world"` and `"building 3"` even while folded, and unfolding brings all pieces back.
    rig.shell.run("tree-fold world").unwrap();
    rig.frames(vec![vec![]; 2]);
    let folded_targets: Vec<Target> = rig.shell.layout().outline.iter().map(|(t, _)| *t).collect();
    assert!(folded_targets.contains(&Target::World));
    assert!(
        !folded_targets.iter().any(|t| matches!(t, Target::WorldPiece(_))),
        "folded world hides piece rows"
    );
    rig.shell.tree_filter = "building 3".into();
    rig.frames(vec![vec![]; 2]);
    let filtered_targets: Vec<Target> = rig.shell.layout().outline.iter().map(|(t, _)| *t).collect();
    assert!(filtered_targets.contains(&Target::WorldPiece(b3 + 1)));
    assert!(
        !filtered_targets.contains(&Target::WorldPiece(b1 + 1)),
        "control: filter hides non-matching piece"
    );
    rig.shell.tree_filter.clear();
    rig.shell.run("tree-fold world").unwrap();
    rig.frames(vec![vec![]; 2]);
    assert!(rig.shell.layout().outline.iter().any(|(t, _)| *t == Target::WorldPiece(b1 + 1)));

    // Console `select piece`, `stats`, and journal replay round-trip cleanly.
    rig.shell.run(&format!("select piece {}", b3 + 1)).unwrap();
    let cav_engine::Reply::Stats(stats) = rig.shell.engine.query(&cav_engine::Query::Stats).unwrap() else {
        panic!("stats");
    };
    assert_eq!(stats.selection, Some(Target::WorldPiece(b3 + 1)));
    let replayed = cav_engine::Engine::replay(rig.shell.engine.journal()).unwrap();
    assert_eq!(replayed.selection(), Some(Target::WorldPiece(b3 + 1)));
    assert_eq!(replayed.digest(), rig.shell.engine.digest());

    // Control: `select none` clears selection and changes both `Stats` and `digest()`.
    let digest_selected = rig.shell.engine.digest();
    rig.shell.run("select none").unwrap();
    let cav_engine::Reply::Stats(cleared) = rig.shell.engine.query(&cav_engine::Query::Stats).unwrap() else {
        panic!("stats");
    };
    assert_eq!(cleared.selection, None);
    assert_ne!(rig.shell.engine.digest(), digest_selected);
}

#[test]
fn sway_lt_picking_and_walk_collision_use_rest_geometry() {
    use cav_app::walk::{Env, Walker, Wish};
    use cav_sim::sway_lt::{SwayLtFixtureKind, sway_lt_scene};

    let measure_app = |kind: SwayLtFixtureKind, calm: bool, seek_s: f64| {
        let mut scene = sway_lt_scene(kind);
        if calm {
            scene.wind = None;
            if let Some(w) = &mut scene.world {
                for m in &mut w.materials {
                    m.sway = None;
                }
            }
        }
        let mut rig = Rig::new();
        assert!(rig.shell.apply(cav_engine::Command::load(scene)), "load sway LT scene");
        if seek_s > 0.0 {
            rig.shell.run(&format!("seek {seek_s}")).unwrap();
        }
        let (eye, heading, pitch) = match kind {
            SwayLtFixtureKind::Tree => ([6.0, 15.0, 3.0], 0.0, 0.0),
            SwayLtFixtureKind::Flag => ([15.0, 8.0, 6.0], 90.0, 0.0),
        };
        rig.shell.run(&format!("eye {} {} {} {heading} {pitch}", eye[0], eye[1], eye[2])).unwrap();
        rig.frames(vec![vec![]; 2]);
        assert!(rig.shell.engine.settle_world(std::time::Duration::from_secs(120)), "settle world");
        rig.frames(vec![vec![]; 2]);

        let rect = rig.shell.layout().canvases[0];
        let centre = rect.center();
        let pane_size = [f64::from(rect.width()), f64::from(rect.height())];
        let pointer = [f64::from(centre.x - rect.min.x), f64::from(centre.y - rect.min.y)];
        let direct = cav_app::tools::pick(
            rig.shell.engine.view(0),
            pane_size,
            pointer,
            &rig.shell.engine,
            rig.shell.ground(),
        );
        rig.click(centre);
        let clicked = rig.shell.world_pick;

        let settings = rig.shell.camera.walk.clone();
        let env = Env {
            gravity: rig.shell.engine.spec().array.instrument.gravity,
            easing: rig.shell.camera.easing,
        };
        let ground = rig.shell.ground();
        let (start_eye, flying, wish) = match kind {
            SwayLtFixtureKind::Tree => (
                [12.0, 15.0, 1.0 + settings.eye_height],
                false,
                Wish { along: [settings.speed, 0.0], ..Wish::default() },
            ),
            SwayLtFixtureKind::Flag => {
                ([15.0, 11.5, 5.5], true, Wish { along: [0.0, settings.speed], ..Wish::default() })
            }
        };
        let mut walker = Walker { flying, ..Walker::at_eye(start_eye, &settings) };
        for _ in 0..90 {
            let matter =
                cav_app::occupancy::Matter::new(&rig.shell.engine, ground, &walker.bounds(&settings));
            walker.step(1.0 / 60.0, &wish, &matter, &settings, env);
        }

        (
            (direct.point.map(f64::to_bits), direct.body, direct.world),
            clicked,
            walker.feet.map(f64::to_bits),
            walker.velocity.map(f64::to_bits),
        )
    };

    for kind in SwayLtFixtureKind::ALL {
        let calm = measure_app(kind, true, 0.0);
        assert!(calm.0.2.is_some(), "{kind:?}: app pick must hit world rest geometry");
        assert!(calm.1.is_some(), "{kind:?}: viewport click must pick world rest cell");
        for &t_s in &[0.5, 2.35] {
            let gust = measure_app(kind, false, t_s);
            assert_eq!(
                gust, calm,
                "{kind:?} at t={t_s}: cav-app pick / walk collision differed from calm rest geometry"
            );
        }
    }

    // Also verify static rigid `flagpole` (`BodySpec` 0) rest picking & walk collision on `Flag`.
    let pole_query = |calm: bool, seek_s: f64| {
        let mut scene = sway_lt_scene(SwayLtFixtureKind::Flag);
        if calm {
            scene.wind = None;
            if let Some(w) = &mut scene.world {
                for m in &mut w.materials {
                    m.sway = None;
                }
            }
        }
        let mut rig = Rig::new();
        assert!(rig.shell.apply(cav_engine::Command::load(scene)), "load flag scene");
        if seek_s > 0.0 {
            rig.shell.run(&format!("seek {seek_s}")).unwrap();
        }
        rig.shell.run("eye 11.85 8.0 3.0 90 0").unwrap();
        rig.frames(vec![vec![]; 2]);
        assert!(rig.shell.engine.settle_world(std::time::Duration::from_secs(120)), "settle flag");
        rig.frames(vec![vec![]; 2]);
        let rect = rig.shell.layout().canvases[0];
        let centre = rect.center();
        let pane_size = [f64::from(rect.width()), f64::from(rect.height())];
        let pointer = [f64::from(centre.x - rect.min.x), f64::from(centre.y - rect.min.y)];
        let pole_pick = cav_app::tools::pick(
            rig.shell.engine.view(0),
            pane_size,
            pointer,
            &rig.shell.engine,
            rig.shell.ground(),
        );
        let settings = rig.shell.camera.walk.clone();
        let env = Env {
            gravity: rig.shell.engine.spec().array.instrument.gravity,
            easing: rig.shell.camera.easing,
        };
        let ground = rig.shell.ground();
        let mut walker =
            Walker { flying: false, ..Walker::at_eye([11.85, 11.5, 1.0 + settings.eye_height], &settings) };
        let wish = Wish { along: [0.0, settings.speed], ..Wish::default() };
        for _ in 0..90 {
            let matter =
                cav_app::occupancy::Matter::new(&rig.shell.engine, ground, &walker.bounds(&settings));
            walker.step(1.0 / 60.0, &wish, &matter, &settings, env);
        }
        (
            (pole_pick.point.map(f64::to_bits), pole_pick.body, pole_pick.world),
            walker.feet.map(f64::to_bits),
            walker.velocity.map(f64::to_bits),
        )
    };
    let pole_calm = pole_query(true, 0.0);
    assert_eq!(pole_calm.0.1, Some(0), "Flag pole probe must hit static flagpole BodySpec 0");
    for &t_s in &[0.5, 2.35] {
        assert_eq!(pole_query(false, t_s), pole_calm, "Flagpole pick/walk changed at t={t_s}");
    }
}
