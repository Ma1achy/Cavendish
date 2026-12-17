//! The emitter tree held to its criteria (TASK-S21-08; T7 and T12 of
//! `docs/research/emissive-light.md` §8). Written before the first run:
//!
//! - **Bit equality.** Over 100 random orders of the chunks, and on 1, 2 and 6 threads, the tree is
//!   the same bytes; and every node's summary equals the sum, made by a separate brute-force
//!   enumeration of the field's faces, of the faces in its box (merged equals unmerged).
//!   *Controls:* an `f32` accumulation of the same chunk fluxes differs between two orders (so the
//!   order test can fail).
//! - **Conservation.** The flux of every lobe and colour summed over a level equals the leaf sum
//!   exactly, at every level; a coarse node's drawn face has its children's total power exactly.
//!   *Control:* the any-cover rule (the brightest child's radiance) inflates a node's power.
//! - **Range.** A total beyond the range is refused with `EmitterFluxOverflow` (or its sister
//!   names), never wrapped. *Control:* a wrapping sum accepts it, and gives a smaller total.
//! - **Edits.** After each of 100 random edits (place, remove, recolour an emitter, place or
//!   remove a block, including blocks against an emitter's face across a chunk border) the updated
//!   tree equals a fresh build. *Controls:* an update that skips the six neighbours, and one that
//!   skips the update, each differ from a fresh build at least once.
//! - **World.** On a real world's chunks the tree's face count equals an independent count of the
//!   exposed faces of the glowing material.

use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::world::{LodSpec, MaterialSpec, PieceKind, PieceSpec, StreamSpec, WorldReadSpec, WorldSpec};
use cav_core::voxel::emitter::{FLUX_ONE, U256};

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn between(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo) as u64) as i64
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i as u64 + 1) as usize);
        }
    }
}

/// A synthetic world: glowing cells and plain solid cells.
#[derive(Clone, Default)]
struct TestField {
    emit: BTreeMap<[i64; 3], Emission>,
    block: BTreeSet<[i64; 3]>,
}

impl TestField {
    fn is_solid(&self, cell: [i64; 3]) -> bool {
        self.block.contains(&cell) || self.emit.contains_key(&cell)
    }
}

impl EmitterField for TestField {
    fn emitters_in(&self, key: ChunkKey) -> Result<Vec<EmittingCell>, String> {
        let lo = key.to_array().map(|k| k * SIDE);
        Ok(self
            .emit
            .iter()
            .filter(|(c, _)| (0..3).all(|a| lo[a] <= c[a] && c[a] < lo[a] + SIDE))
            .map(|(&cell, &emission)| EmittingCell { cell, emission })
            .collect())
    }

    fn solid(&self, cell: [i64; 3]) -> Result<bool, String> {
        Ok(self.is_solid(cell))
    }
}

fn random_emission(rng: &mut Rng) -> Emission {
    let rgb = [0, 1, 2].map(|_| (rng.below(4000) as f64) / 16.0);
    Emission::from_linear_rgb(rgb, rng.below(10) == 0).unwrap()
}

/// A world of lamps and blocks over cells −70 … 70 (chunks −3 … 2, so three levels above the chunks).
fn random_field(seed: u64) -> TestField {
    let mut rng = Rng(seed);
    let mut field = TestField::default();
    for _ in 0..400 {
        let c = [0, 1, 2].map(|_| rng.between(-70, 70));
        field.emit.insert(c, random_emission(&mut rng));
    }
    // Blocks scattered, and some pressed against lamps so faces are covered.
    for _ in 0..3000 {
        let c = [0, 1, 2].map(|_| rng.between(-70, 70));
        if !field.emit.contains_key(&c) {
            field.block.insert(c);
        }
    }
    // Sixty lamps on chunk borders.
    for _ in 0..60 {
        let mut c = [0, 1, 2].map(|_| rng.between(-70, 70));
        c[rng.below(3) as usize] = SIDE * rng.between(-2, 3) - rng.below(2) as i64;
        field.block.remove(&c);
        field.emit.insert(c, random_emission(&mut rng));
    }
    let lamps: Vec<[i64; 3]> = field.emit.keys().copied().collect();
    for (i, lamp) in lamps.iter().enumerate() {
        if i % 3 == 0 {
            let n = Lobe::FACES[rng.below(6) as usize].normal();
            let c = [lamp[0] + n[0], lamp[1] + n[1], lamp[2] + n[2]];
            if !field.emit.contains_key(&c) {
                field.block.insert(c);
            }
        }
    }
    field
}

fn all_chunks() -> Vec<ChunkKey> {
    let mut keys = Vec::new();
    for x in -3..=2 {
        for y in -3..=2 {
            for z in -3..=2 {
                keys.push(ChunkKey::new(x, y, z));
            }
        }
    }
    keys
}

const TOP: u8 = 3;

fn build(field: &TestField, threads: usize) -> EmitterTree {
    EmitterTree::build(field, &all_chunks(), TOP, threads).unwrap()
}

/// A face as the brute force lists it: its lobe, absolute half-voxel position, flux per colour and cell.
type BruteFace = (Lobe, [i64; 3], [u64; 3], [i64; 3]);

/// Every emitting face of the field by a brute-force enumeration that shares no code with the
/// tree's: `(lobe, absolute half-voxel position, flux per colour, the emitting cell)`.
fn brute_faces(field: &TestField) -> Vec<BruteFace> {
    let mut out = Vec::new();
    for (&cell, e) in &field.emit {
        if e.is_dark() {
            continue;
        }
        if e.volume {
            out.push((Lobe::Isotropic, [0, 1, 2].map(|a| 2 * cell[a] + 1), e.face_flux.map(|f| 6 * f), cell));
            continue;
        }
        for (axis, sign) in (0..3).flat_map(|a| [(a, 1i64), (a, -1)]) {
            let mut front = cell;
            front[axis] += sign;
            if field.is_solid(front) {
                continue;
            }
            let mut at = [0, 1, 2].map(|a| 2 * cell[a] + 1);
            at[axis] += sign;
            out.push((Lobe::face(axis, sign > 0), at, e.face_flux, cell));
        }
    }
    out
}

/// The summary of the field's faces whose cells are in `node`, about `node`'s corner, from the
/// brute-force list.
fn brute_node(field: &TestField, node: NodeKey) -> EmitterSummary {
    let corner = EmitterTree::corner(node);
    let mut sum = EmitterSummary::empty();
    for (lobe, at, flux, cell) in brute_faces(field) {
        let c = chunk_of(cell).to_array().map(|k| k.div_euclid(1i64 << node.level));
        if c != node.key.to_array() {
            continue;
        }
        let rel = [0, 1, 2].map(|a| at[a] - corner[a]);
        sum = sum.checked_add(&EmitterSummary::of_face(lobe, rel, flux).unwrap()).unwrap();
    }
    sum
}

#[test]
fn every_node_is_the_sum_of_the_faces_in_its_box() {
    let field = random_field(1);
    let tree = build(&field, 2);
    assert!(tree.levels() == usize::from(TOP) + 1);
    let mut checked = 0;
    for level in 0..tree.levels() {
        for (node, summary) in tree.level(level) {
            assert_eq!(*summary, brute_node(&field, node), "node level {level} {:?}", node.key.to_array());
            checked += 1;
        }
    }
    // No node was missed in the other direction: every brute-force face lies in a node of the tree.
    for (_, _, _, cell) in brute_faces(&field) {
        for level in 0..tree.levels() {
            let key = chunk_of(cell).to_array().map(|k| k.div_euclid(1i64 << level));
            let node = NodeKey { level: level as u8, key: ChunkKey::new(key[0], key[1], key[2]) };
            assert!(tree.get(node).is_some());
        }
    }
    assert!(checked > 100, "the world is too sparse to test anything: {checked} nodes");
    // The covered faces matter: more cells glow than faces are counted a cell on average would suggest.
    let faces = brute_faces(&field).len();
    let uncovered_max = field.emit.len() * 6;
    assert!(faces < uncovered_max, "some faces must be covered ({faces} of at most {uncovered_max})");
}

#[test]
fn the_tree_is_the_same_bytes_in_any_order_and_on_any_thread_count() {
    let field = random_field(2);
    let reference = build(&field, 1);
    let mut rng = Rng(9);
    let mut keys = all_chunks();
    for round in 0..100 {
        rng.shuffle(&mut keys);
        let threads = [1, 2, 6][round % 3];
        let tree = EmitterTree::build(&field, &keys, TOP, threads).unwrap();
        assert_eq!(tree, reference, "round {round} on {threads} threads");
    }
    for threads in [1, 2, 6] {
        assert_eq!(build(&field, threads), reference);
    }
    // Control: summing the chunks' first moments in f32 differs between orders, so an order test on a
    // lossy summary can fail.
    let flux: Vec<f32> = reference.level(0).map(|(_, s)| s.first[0][0] as f32).collect();
    let mut sums = BTreeSet::new();
    let mut order = flux.clone();
    for _ in 0..100 {
        rng.shuffle(&mut order);
        sums.insert(order.iter().sum::<f32>().to_bits());
    }
    assert!(sums.len() > 1, "an f32 accumulation should depend on the order");
    // Control: the chunk list with the empty chunks left out (and duplicates) is the same tree.
    let mut twice = all_chunks();
    twice.extend(all_chunks());
    assert_eq!(EmitterTree::build(&field, &twice, TOP, 2).unwrap(), reference);
}

#[test]
fn flux_is_conserved_through_every_level() {
    let field = random_field(3);
    let tree = build(&field, 2);
    let leaves = tree.level_flux(0).unwrap();
    assert!(leaves.iter().flatten().any(|&f| f > 0));
    for level in 1..tree.levels() {
        assert_eq!(tree.level_flux(level).unwrap(), leaves, "level {level}");
    }
    // The leaf sum is the field's own: the brute-force total flux per lobe.
    let mut want = [[0u128; 3]; 7];
    for (lobe, _, flux, _) in brute_faces(&field) {
        for c in 0..3 {
            want[lobe.index()][c] += u128::from(flux[c]);
        }
    }
    assert_eq!(leaves, want);
}

#[test]
fn a_coarse_nodes_drawn_face_has_its_childrens_power_and_any_cover_does_not() {
    let field = random_field(4);
    let tree = build(&field, 2);
    let mut worst_inflation = 1.0f64;
    let mut parents = 0;
    for level in 1..tree.levels() {
        for (node, _) in tree.level(level) {
            for lobe in Lobe::FACES {
                // Power = radiance × the face's area in finest faces (4^(l+5) for the parent).
                let area = |l: u8| 4f64.powi(i32::from(l) + 5);
                let drawn = tree.coarse_glow(node, lobe);
                let mut children = [0.0f64; 3];
                let mut brightest = [0.0f64; 3];
                for octant in 0..8 {
                    let g = tree.coarse_glow(node.child(octant), lobe);
                    for c in 0..3 {
                        children[c] += g[c] * area(node.level - 1);
                        brightest[c] = brightest[c].max(g[c]);
                    }
                }
                for c in 0..3 {
                    assert_eq!(drawn[c] * area(node.level), children[c], "{lobe:?} colour {c}");
                    let any_cover = brightest[c] * area(node.level);
                    if children[c] > 0.0 {
                        worst_inflation = worst_inflation.max(any_cover / children[c]);
                    }
                }
                parents += 1;
            }
        }
    }
    eprintln!("measured: {parents} (node, lobe) pairs; any-cover worst power inflation {worst_inflation:.2}");
    assert!(parents > 50);
    assert!(worst_inflation > 1.4, "any-cover should inflate a mixed node's power, worst {worst_inflation}");
    // A node with no light draws none.
    assert_eq!(tree.coarse_glow(NodeKey { level: 1, key: ChunkKey::new(900, 0, 0) }, Lobe::PosX), [0.0; 3]);
}

#[test]
fn a_total_beyond_its_range_is_refused_and_a_wrapping_sum_is_not() {
    // One lobe at the top of u128 and a unit in another lobe of the same colour: the chunk's
    // channel total is 2^128, which the shift into the parent (and any sum) refuses.
    let mut full = EmitterSummary::of_face(Lobe::PosX, [3, 3, 3], [1, 1, 1]).unwrap();
    full.flux[Lobe::PosX.index()][1] = u128::MAX;
    full.flux[Lobe::NegZ.index()][1] = 1;
    let err = EmitterTree::from_chunks(vec![(ChunkKey::new(0, 0, 0), full)], 1).unwrap_err();
    match err {
        EmitterTreeError::Range { at, error } => {
            assert_eq!(error, EmitterError::FluxOverflow);
            assert_eq!(at.level, 1);
        }
        other => panic!("wrong refusal: {other}"),
    }
    assert!(err.to_string().contains("EmitterFluxOverflow"));
    // Control: wrapping accepts the same sum, and the total is 0: all the light is lost.
    assert_eq!(u128::MAX.wrapping_add(1), 0, "the wrapping control accepts it and loses all the light");
    // One short of the range is accepted (so the refusal is the range's).
    let mut ok = full;
    ok.flux[Lobe::NegZ.index()][1] = 0;
    let tree = EmitterTree::from_chunks(vec![(ChunkKey::new(0, 0, 0), ok)], 1).unwrap();
    assert_eq!(tree.level_flux(1).unwrap()[0][1], u128::MAX);

    // A second moment at the top of 256 bits is refused on the shift into a parent.
    let mut hot = EmitterSummary::of_face(Lobe::PosZ, [5, 5, 5], [1, 1, 1]).unwrap();
    hot.second[0] = U256::MAX;
    // (An octant other than the first, so that the shift is not by zero.)
    let err = EmitterTree::from_chunks(vec![(ChunkKey::new(1, 0, 0), hot)], 1).unwrap_err();
    assert!(
        matches!(err, EmitterTreeError::Range { error: EmitterError::SecondMomentOverflow, .. }),
        "{err}"
    );
}

/// Random edits to `field` (the cell they change returned): place, remove or recolour a lamp, place
/// or remove a block; one in four presses against a lamp, one in four on a chunk border.
fn random_edit(field: &mut TestField, rng: &mut Rng) -> [i64; 3] {
    let lamps: Vec<[i64; 3]> = field.emit.keys().copied().collect();
    let mut cell = [0, 1, 2].map(|_| rng.between(-70, 70));
    match rng.below(4) {
        0 => {
            // Half the time a lamp on a chunk's border, so that a block against it is in the next chunk.
            let on_border: Vec<[i64; 3]> = lamps
                .iter()
                .copied()
                .filter(|c| c.iter().any(|v| matches!(v.rem_euclid(SIDE), 0 | 31)))
                .collect();
            let pool = if rng.below(2) == 0 && !on_border.is_empty() { &on_border } else { &lamps };
            let lamp = pool[rng.below(pool.len() as u64) as usize];
            let n = Lobe::FACES[rng.below(6) as usize].normal();
            cell = [lamp[0] + n[0], lamp[1] + n[1], lamp[2] + n[2]];
        }
        1 => cell[rng.below(3) as usize] = SIDE * rng.between(-2, 3) - rng.below(2) as i64,
        _ => {}
    }
    let lamp = field.emit.contains_key(&cell);
    match rng.below(5) {
        0 => {
            field.block.remove(&cell);
            field.emit.insert(cell, random_emission(rng));
        }
        1 if lamp => {
            field.emit.remove(&cell);
        }
        2 if lamp => {
            field.emit.insert(cell, random_emission(rng));
        }
        3 if !lamp => {
            field.block.insert(cell);
        }
        _ => {
            field.block.remove(&cell);
        }
    }
    cell
}

#[test]
fn the_tree_after_100_edits_is_a_fresh_build() {
    let mut field = random_field(5);
    let mut rng = Rng(77);
    let mut real = build(&field, 2);
    // The controls follow the same edits: one dirties only the changed cell's own chunk, one
    // never updates.
    let mut own_only = real.clone();
    let skipped = real.clone();
    let (mut own_wrong, mut skip_wrong) = (0, 0);
    let mut remade = Remade::default();
    for step in 0..100 {
        let cell = random_edit(&mut field, &mut rng);
        let (next, r) = real.update(&field, &[cell], 2).unwrap();
        real = next;
        remade.chunks += r.chunks;
        let fresh = build(&field, 2);
        assert_eq!(real, fresh, "step {step}, cell {cell:?}");
        own_only = own_only.update_chunks(&field, &[chunk_of(cell)], 2).unwrap().0;
        own_wrong += usize::from(own_only != fresh);
        skip_wrong += usize::from(skipped != fresh);
    }
    eprintln!(
        "measured: own-chunk-only control stale in {own_wrong} of 100 steps, never-updated control in {skip_wrong}, chunks remade {}",
        remade.chunks
    );
    assert!(own_wrong > 0, "an update that skips the six neighbours must go stale");
    assert!(skip_wrong >= 50, "a tree never updated must differ from a fresh build, {skip_wrong}");
    // Only the changed chunks (at most seven a cell) were summarised again, not the world.
    assert!(remade.chunks <= 100 * 7, "{remade:?}");
    assert!(remade.chunks < 100 * all_chunks().len() / 4);
}

#[test]
fn covering_a_lamp_across_a_chunk_border_needs_the_neighbours() {
    let mut field = TestField::default();
    let lamp = [31, 5, 5];
    field.emit.insert(lamp, Emission::from_linear_rgb([10.0, 5.0, 1.0], false).unwrap());
    let tree = EmitterTree::build(&field, &[ChunkKey::new(0, 0, 0)], 1, 1).unwrap();
    let flux = |t: &EmitterTree, l: Lobe| {
        t.get(NodeKey::chunk(ChunkKey::new(0, 0, 0))).map_or(0, |s| s.flux[l.index()][0])
    };
    assert_eq!(flux(&tree, Lobe::PosX), 10 * u128::from(FLUX_ONE));
    // A block placed in the next chunk, against the lamp's +x face.
    field.block.insert([32, 5, 5]);
    let changed = [32, 5, 5];
    let (real, _) = tree.update(&field, &[changed], 1).unwrap();
    assert_eq!(flux(&real, Lobe::PosX), 0, "the covered face no longer emits");
    assert_eq!(flux(&real, Lobe::NegX), 10 * u128::from(FLUX_ONE));
    assert_eq!(
        real,
        EmitterTree::build(&field, &[ChunkKey::new(0, 0, 0), ChunkKey::new(1, 0, 0)], 1, 1).unwrap()
    );
    // Control: dirtying only the changed cell's own chunk leaves the covered lamp lit.
    let (stale, _) = tree.update_chunks(&field, &[chunk_of(changed)], 1).unwrap();
    assert_eq!(flux(&stale, Lobe::PosX), 10 * u128::from(FLUX_ONE), "the control keeps the covered face lit");
    // Removing the block restores the bytes.
    field.block.remove(&changed);
    let (back, _) = real.update(&field, &[changed], 1).unwrap();
    assert_eq!(back, tree);
}

#[test]
fn an_empty_world_costs_nothing_and_a_volume_cell_is_isotropic() {
    let none = TestField::default();
    let tree = EmitterTree::build(&none, &all_chunks(), TOP, 2).unwrap();
    assert!(tree.is_empty());
    assert_eq!(tree.len(), 0);
    // A flame cell inside a block of stone still emits (volume mode ignores the neighbours) with
    // six times a face's flux, all in the isotropic lobe.
    let mut field = TestField::default();
    for n in Lobe::FACES.iter().map(|l| l.normal()) {
        field.block.insert(n);
    }
    field.emit.insert([0, 0, 0], Emission::from_linear_rgb([2.0, 0.0, 0.0], true).unwrap());
    let tree = EmitterTree::build(&field, &[ChunkKey::new(0, 0, 0)], 0, 1).unwrap();
    let s = tree.get(NodeKey::chunk(ChunkKey::new(0, 0, 0))).unwrap();
    assert_eq!(s.flux[Lobe::Isotropic.index()][0], 6 * 2 * u128::from(FLUX_ONE));
    assert!(Lobe::FACES.iter().all(|l| s.flux[l.index()] == [0; 3]));
    assert_eq!(s.centroid(0).unwrap(), [1.0, 1.0, 1.0]);
    // A lamp wholly enclosed by blocks emits nothing.
    field.emit.insert([0, 0, 0], Emission::from_linear_rgb([2.0, 0.0, 0.0], false).unwrap());
    assert!(EmitterTree::build(&field, &[ChunkKey::new(0, 0, 0)], 0, 1).unwrap().is_empty());
    // A field that fails fails the build with its own words.
    struct Broken;
    impl EmitterField for Broken {
        fn emitters_in(&self, _: ChunkKey) -> Result<Vec<EmittingCell>, String> {
            Err("no chunk".into())
        }
        fn solid(&self, _: [i64; 3]) -> Result<bool, String> {
            Ok(false)
        }
    }
    let err = EmitterTree::build(&Broken, &[ChunkKey::new(0, 0, 0)], 0, 1).unwrap_err();
    assert_eq!(err, EmitterTreeError::Field("no chunk".into()));
}

/// Two touching boxes in a world of 0.25 m cells (chunks of 8 m): one of glowing material 0.
fn two_boxes() -> WorldSpec {
    let block = |label: &str, material: usize, lo: [f64; 3], hi: [f64; 3]| PieceSpec {
        label: label.into(),
        material,
        kind: PieceKind::Box {
            centre: [0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a])),
            size: [0, 1, 2].map(|a| hi[a] - lo[a]),
        },
    };
    WorldSpec {
        pitch: 0.25,
        supersample: 1,
        origin: [0.0; 3],
        materials: vec![
            MaterialSpec::plain("lamp", 1000.0, "#ffd080"),
            MaterialSpec::plain("stone", 2400.0, "#808080"),
        ],
        pieces: vec![
            block("stone", 1, [1.0, 1.0, 0.0], [13.0, 11.0, 3.0]),
            block("lamp", 0, [3.0, 3.0, 3.0], [10.0, 5.0, 4.0]),
        ],
        stream: StreamSpec::default(),
        read: WorldReadSpec::default(),
        lod: LodSpec::default(),
        base: crate::world::BaseSpec::Patch,
        recipe: None,
        hills_frame: [0.0; 2],
        prefabs: std::collections::BTreeMap::new(),
        instances: Vec::new(),
    }
}

#[test]
fn the_trees_faces_on_a_real_world_are_the_exposed_faces_of_the_glowing_material() {
    let world = World::new(&two_boxes());
    let octree = Octree::build(&world, &|| false).unwrap().unwrap();
    let emission = Emission::from_linear_rgb([3.0, 2.0, 1.0], false).unwrap();
    let field = WorldEmitters::new(&world, vec![Some(emission), None]);
    let tree = EmitterTree::for_octree(&field, &octree, 2).unwrap();
    assert_eq!(tree.levels(), octree.levels());
    assert!(!tree.is_empty());

    // Independent count: every occupied cell of every chunk, then each glowing cell's exposed faces.
    let mut occupied: BTreeMap<[i64; 3], u8> = BTreeMap::new();
    for id in octree.level(0) {
        let key = octree.chunk(id).unwrap();
        let chunk = world.chunk(key).unwrap().unwrap();
        let (counts, materials) = chunk.expand();
        for i in 0..counts.len() {
            if counts[i] > 0 {
                let local = [(i & 31) as i64, ((i >> 5) & 31) as i64, (i >> 10) as i64];
                occupied.insert([0, 1, 2].map(|a| key.to_array()[a] * SIDE + local[a]), materials[i]);
            }
        }
    }
    let mut want = [0u128; 6];
    let mut glowing = 0;
    for (&cell, &m) in &occupied {
        if m != 0 {
            continue;
        }
        glowing += 1;
        for lobe in Lobe::FACES {
            let n = lobe.normal();
            if !occupied.contains_key(&[cell[0] + n[0], cell[1] + n[1], cell[2] + n[2]]) {
                want[lobe.index()] += 1;
            }
        }
    }
    assert!(glowing > 100 && want[..5].iter().all(|&n| n > 0), "{glowing} glowing cells, {want:?}");
    let have = tree.level_flux(0).unwrap();
    for lobe in Lobe::FACES {
        assert_eq!(have[lobe.index()][0], want[lobe.index()] * 3 * u128::from(FLUX_ONE), "{lobe:?}");
        assert_eq!(have[lobe.index()][2], want[lobe.index()] * u128::from(FLUX_ONE));
    }
    // The stone that carries the lamp covers its whole underside: no -z face emits, and a covered
    // face is the difference from a count that ignores covering.
    assert_eq!(want[Lobe::NegZ.index()], 0);
    // The same bytes on any thread count, and every level conserves the flux.
    assert_eq!(EmitterTree::for_octree(&field, &octree, 1).unwrap(), tree);
    for level in 1..tree.levels() {
        assert_eq!(tree.level_flux(level).unwrap(), have);
    }
}

#[test]
fn prefab_instance_emissive_lantern_populates_world_emitters_at_world_position() {
    use crate::materials::{GlowMode, GlowSpec};
    use crate::world::{PrefabPart, PrefabSpec, WorldInstanceSpec};

    let make_world = |emissive: bool| {
        let mut lamp_mat = MaterialSpec::plain("lamp-glow", 100.0, "#ffcf70");
        if emissive {
            lamp_mat.glow =
                Some(GlowSpec { colour: "#ffbf55".into(), radiance: 18.0, mode: GlowMode::Surface });
        }
        let mut prefabs = BTreeMap::new();
        prefabs.insert(
            "test-lantern".into(),
            PrefabSpec {
                description: "Test lantern prefab".into(),
                palette: BTreeMap::new(),
                parts: vec![
                    PrefabPart::Cuboid {
                        min: [-0.25, -0.25, 0.0],
                        max: [0.25, 0.25, 2.0],
                        material: "stone".into(),
                        cutout: false,
                        sway: None,
                    },
                    PrefabPart::Cuboid {
                        min: [-0.25, -0.25, 2.0],
                        max: [0.25, 0.25, 2.75],
                        material: "lamp-glow".into(),
                        cutout: false,
                        sway: None,
                    },
                ],
            },
        );
        let world_spec = WorldSpec {
            pitch: 0.25,
            supersample: 1,
            origin: [0.0; 3],
            materials: vec![MaterialSpec::plain("stone", 2400.0, "#808080"), lamp_mat],
            pieces: Vec::new(),
            stream: StreamSpec::default(),
            read: WorldReadSpec::default(),
            lod: LodSpec::default(),
            base: crate::world::BaseSpec::Patch,
            recipe: None,
            hills_frame: [0.0; 2],
            prefabs,
            instances: vec![WorldInstanceSpec {
                label: "lantern-0".into(),
                prefab: "test-lantern".into(),
                position: [20.0, 12.0, 1.0],
                ground_offset_m: None,
                yaw_deg: 0.0,
                scale: 1.0,
                palette: BTreeMap::new(),
            }],
        };
        World::new(&world_spec)
    };

    let lit_world = make_world(true);
    let tree = lit_world.emitters().expect("emitters build succeeds");
    assert!(!tree.is_empty(), "emissive prefab lantern must produce > 0 emitters");
    let leaf_nodes: Vec<(NodeKey, &EmitterSummary)> = tree.level(0).collect();
    assert!(!leaf_nodes.is_empty(), "expected populated chunk nodes in EmitterTree");

    // Verify centroid in world space aligns with the lantern bulb at [20.0, 12.0, 3.0..3.75].
    let (node, summary) = leaf_nodes[0];
    let local_c = summary.centroid(0).expect("centroid in red channel");
    let corner_half = EmitterTree::corner(node);
    let pitch = lit_world.grid.pitch;
    let world_c = [
        (corner_half[0] as f64 + local_c[0]) * 0.5 * pitch,
        (corner_half[1] as f64 + local_c[1]) * 0.5 * pitch,
        (corner_half[2] as f64 + local_c[2]) * 0.5 * pitch,
    ];
    assert!(
        (world_c[0] - 20.0).abs() < 0.5
            && (world_c[1] - 12.0).abs() < 0.5
            && (3.0..=3.8).contains(&world_c[2]),
        "expected world-space emitter centroid near lantern [20, 12, 3.375], got {world_c:?}"
    );
    let total_pos_x: u128 = tree.level_flux(0).unwrap()[Lobe::PosX.index()].iter().sum();
    assert!(total_pos_x > 0);

    // Control: non-emissive lantern material produces 0 emitters.
    let unlit_world = make_world(false);
    let empty_tree = unlit_world.emitters().expect("empty emitters build succeeds");
    assert!(empty_tree.is_empty(), "non-emissive control must produce 0 emitters");
    assert_eq!(empty_tree.len(), 0);
}
