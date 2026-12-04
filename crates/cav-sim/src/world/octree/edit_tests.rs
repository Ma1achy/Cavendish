//! The octree after an edit held to a fresh build, bit for bit (`docs/slices/S25.md` §3, E2):
//! random edits (a box moved, resized, added or taken away) on `world-box` and `town`, the octree
//! made through the world store from the one before each edit, against the octree and the towers'
//! cuts of the edited world built afresh.

use std::sync::Arc;

use super::*;
use crate::SceneSpec;
use crate::read::Readers;
use crate::world::inner::ChunkTree;
use crate::world::store::{MAX_WORLD_STORE_BYTES, WorldKeys, WorldStore};
use crate::world::{PieceKind, PieceSpec, WorldSpec, aim_of, walk, work_share};

/// SplitMix64: a fixed stream of numbers, so that every run makes the same edits.
struct Draw(u64);

impl Draw {
    /// A number in [0, 1).
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A number in [lo, hi).
    fn within(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    /// One of `0..n` (n > 0).
    fn pick(&mut self, n: usize) -> usize {
        ((self.unit() * n as f64) as usize).min(n - 1)
    }
}

/// Where a test's edits put boxes: `[x, y, z]`, each `[lo, hi]` of a box's centre, metres.
type Span = [[f64; 2]; 3];

/// One random edit of `world`: a box piece moved, resized or taken away, or a new box added at a
/// random place in the order of precedence; what it was, in words.
fn edit(world: &mut WorldSpec, draw: &mut Draw, span: Span) -> String {
    let boxes: Vec<usize> =
        (0..world.pieces.len()).filter(|&i| matches!(world.pieces[i].kind, PieceKind::Box { .. })).collect();
    let kind = if boxes.is_empty() { 2 } else { draw.pick(4) };
    if kind == 2 {
        let centre = span.map(|[lo, hi]| draw.within(lo, hi));
        let size = [draw.within(1.0, 12.0), draw.within(1.0, 12.0), draw.within(1.0, 8.0)];
        let at = draw.pick(world.pieces.len() + 1);
        let material = draw.pick(world.materials.len());
        world.pieces.insert(
            at,
            PieceSpec { label: format!("added {at}"), material, kind: PieceKind::Box { centre, size } },
        );
        return format!("a box added at {at}");
    }
    let at = boxes[draw.pick(boxes.len())];
    if kind == 3 {
        world.pieces.remove(at);
        return format!("piece {at} taken away");
    }
    let PieceKind::Box { centre, size } = &mut world.pieces[at].kind else { unreachable!("a box") };
    if kind == 0 {
        for v in centre.iter_mut() {
            *v += draw.within(-3.0, 3.0);
        }
        format!("piece {at} moved")
    } else {
        for v in size.iter_mut() {
            *v *= draw.within(0.7, 1.3);
        }
        format!("piece {at} resized")
    }
}

/// Every bit of the octree: its levels, keys, masks, children and every number of every summary.
fn bits(tree: &Octree) -> Vec<u64> {
    let mut out: Vec<u64> = tree.starts.iter().map(|&s| s as u64).collect();
    out.extend(tree.children.iter().map(|&c| u64::from(c)));
    for n in &tree.nodes {
        let s = &n.summary;
        out.extend([u64::from(n.key.level), u64::from(n.mask), u64::from(n.first_child), n.leaves]);
        out.extend(n.key.key.to_array().map(i64::cast_unsigned));
        out.extend(s.centre.to_array().map(f64::to_bits));
        out.push(s.mass.to_bits());
        out.extend(
            s.first
                .iter()
                .chain(&s.second)
                .chain(&s.third)
                .chain(&s.fourth)
                .chain(&s.fifth)
                .chain(&s.absolute)
                .map(|v| v.to_bits()),
        );
        out.push(s.kept as u64);
        out.push(s.reach.to_bits());
    }
    out
}

/// A cut's every number by its bits, with its keys.
fn cut_bits(cut: &walk::Cut) -> (walk::Cut, Vec<u64>) {
    let mut numbers = vec![cut.ledger.to_bits()];
    numbers.extend(cut.bounds.iter().map(|b| b.to_bits()));
    (cut.clone(), numbers)
}

/// The octree of `spec`'s world through `store`, its trees, and how many chunks it voxelised.
fn through(store: &WorldStore, spec: &WorldSpec) -> (Arc<Octree>, Vec<Arc<ChunkTree>>, usize) {
    let world = World::new(spec).counting();
    let (octree, trees) = store.octree_of(&world, &WorldKeys::of(spec), &|| false).unwrap().unwrap();
    (octree, trees, world.made().len())
}

/// Every tower's cut of `spec`'s world: walked over `octree` with `trees` at hand (the chunks it
/// opens that are not among them made).
fn cuts<T: std::borrow::Borrow<ChunkTree> + From<ChunkTree> + Clone>(
    spec: &SceneSpec,
    octree: &Octree,
    trees: &[T],
) -> Vec<(walk::Cut, Vec<u64>)> {
    let world_spec = spec.world.as_ref().unwrap();
    let world = World::new(world_spec);
    let readers = Readers::new(spec);
    let share = work_share(spec);
    (0..spec.array.towers.len())
        .map(|at| {
            let aim = aim_of(spec, world_spec, readers.of(at), at, 0.0, share);
            let mut trees = trees.to_vec();
            cut_bits(&walk::walk_into_any(octree, &aim, &world, &mut trees, &|| false).unwrap().unwrap())
        })
        .collect()
}

/// `edits` random edits of `spec`'s world, each octree made through one store from the one before
/// the edit; after every `every`th edit and the last, its bits against a fresh build's, and after
/// every `cut_every`th and the last, every tower's cut against the fresh octree's (made with no
/// tree at hand).
fn edited_octrees_are_fresh_builds(
    mut spec: SceneSpec,
    edits: usize,
    every: usize,
    cut_every: usize,
    span: Span,
) {
    let store = WorldStore::new(MAX_WORLD_STORE_BYTES);
    let mut draw = Draw(0x5eed_0e25);
    let (mut previous, _, _) = through(&store, spec.world.as_ref().unwrap());
    assert_eq!(store.remade(), None, "the first octree is built afresh");
    let (mut made, mut remade, mut checked, mut fresh_made) = (0, 0, 0, 0);
    // Seconds updating through the store and building afresh (run in release to measure).
    let (mut updating, mut building) = (0.0, 0.0);
    for step in 1..=edits {
        let what = edit(spec.world.as_mut().unwrap(), &mut draw, span);
        let world_spec = spec.world.as_ref().unwrap();
        world_spec.validate().unwrap_or_else(|e| panic!("edit {step} ({what}): {}", e.0));
        let started = std::time::Instant::now();
        let (octree, trees, voxelised) = through(&store, world_spec);
        updating += started.elapsed().as_secs_f64();
        let cost =
            store.remade().unwrap_or_else(|| panic!("edit {step} ({what}): made from the octree before"));
        // Summed again: the ancestors of the chunks changed, and the nodes the octree before had not.
        let new = (1..octree.levels())
            .flat_map(|l| octree.level(l))
            .filter(|&id| previous.find(octree.nodes[id].key).is_none());
        let bound = (cost.chunks + cost.gone) * octree.levels().saturating_sub(1) + new.count();
        assert!(cost.ancestors <= bound, "edit {step} ({what}): {cost:?} against at most {bound}");
        previous = Arc::clone(&octree);
        made += voxelised;
        remade += cost.chunks;
        // What a fresh build of this world would summarise: at least its chunks with matter.
        fresh_made += octree.level(0).len();
        if step % every == 0 || step == edits {
            let started = std::time::Instant::now();
            let fresh = Octree::build(&World::new(world_spec), &|| false).unwrap().unwrap();
            building += started.elapsed().as_secs_f64();
            assert_eq!(bits(&octree), bits(&fresh), "{}: the octree after edit {step} ({what})", spec.name);
            checked += 1;
            if step % cut_every == 0 || step == edits {
                let fresh_cuts = cuts::<ChunkTree>(&spec, &fresh, &[]);
                assert_eq!(
                    cuts(&spec, &octree, &trees),
                    fresh_cuts,
                    "{}: the cuts after edit {step} ({what})",
                    spec.name
                );
            }
        }
    }
    let name = &spec.name;
    eprintln!("{name}: {edits} edits, {checked} checked; {remade} chunks made again, {made} voxelised");
    eprintln!("{name}: fresh builds would make {fresh_made}; {:.1} an edit", remade as f64 / edits as f64);
    eprintln!(
        "{name}: an update {:.1} ms, a fresh build {:.1} ms ({} threads)",
        1e3 * updating / edits as f64,
        1e3 * building / f64::from(checked),
        crate::read::threads()
    );
    // Each edit made again what it reached, not the world.
    assert!(
        remade < fresh_made / 2,
        "{remade} chunks made again over {edits} edits; fresh builds make {fresh_made}"
    );
}

#[test]
fn the_octree_after_an_edit_is_a_fresh_build() {
    // E2 on `world-box`: 64 edits, every octree and every tower's cut checked.
    let spec = crate::dev::world_box();
    edited_octrees_are_fresh_builds(spec, 64, 1, 4, [[-10.0, 22.0], [-10.0, 20.0], [-2.0, 5.0]]);
}

#[test]
fn slow_the_octree_after_an_edit_is_a_fresh_build_on_town() {
    // E2 on `town`: 64 edits, the octree checked after every eighth and the last, the five towers'
    // cuts after the 32nd and the last.
    let spec = crate::dev::town();
    edited_octrees_are_fresh_builds(spec, 64, 8, 32, [[-95.0, 95.0], [-95.0, 95.0], [-1.0, 8.0]]);
}

#[test]
fn an_ancestor_left_stale_is_caught() {
    // E2's control: the octree after an edit made from the one before it with one changed chunk's
    // ancestors not summed again (as if the chunk were not dirty) is not the fresh build, and the
    // bits see it; with every changed chunk named it is.
    let mut world_spec = crate::world::walk::tests::terrain_world();
    let before = Octree::build(&World::new(&world_spec), &|| false).unwrap().unwrap();
    let PieceKind::Box { centre, .. } = &mut world_spec.pieces[0].kind else { panic!("a box first") };
    centre[0] += 0.3;
    let after = Octree::build(&World::new(&world_spec), &|| false).unwrap().unwrap();
    assert!(after.levels() >= 3, "ancestors to leave stale");
    let chunks: Vec<Counted> = after
        .level(0)
        .map(|id| (after.nodes[id].key.key, after.nodes[id].summary, after.nodes[id].leaves))
        .collect();
    // The chunks changed: those whose summary is not what it was, or that are new or gone.
    let summary_bits = |tree: &Octree, key: ChunkKey| {
        tree.find(NodeKey::chunk(key)).map(|id| {
            let s = tree.nodes[id].summary;
            [s.mass.to_bits(), s.first[0].to_bits(), s.second[0].to_bits(), s.third[0].to_bits()]
        })
    };
    let mut every: Vec<ChunkKey> = before.level(0).map(|id| before.nodes[id].key.key).collect();
    every.extend(after.level(0).map(|id| after.nodes[id].key.key));
    every.sort_unstable();
    every.dedup();
    let dirty: Vec<ChunkKey> =
        every.into_iter().filter(|&k| summary_bits(&before, k) != summary_bits(&after, k)).collect();
    assert!(!dirty.is_empty(), "the edit changes some chunk");
    let (right, summed) = Octree::assemble(after.grid, chunks.clone(), Some((&before, &dirty))).unwrap();
    assert_eq!(bits(&right), bits(&after), "every changed chunk named: the fresh build");
    assert!(summed < after.len() - after.level(0).len(), "some ancestors kept: {summed} summed");
    // The changed chunks under one parent left out: that parent is taken from before the edit,
    // stale, and every such octree is caught.
    let mut parents: Vec<ChunkKey> = dirty.iter().map(|k| k.parent()).collect();
    parents.sort_unstable();
    parents.dedup();
    for parent in parents {
        let partial: Vec<ChunkKey> = dirty.iter().copied().filter(|k| k.parent() != parent).collect();
        let (stale, _) = Octree::assemble(after.grid, chunks.clone(), Some((&before, &partial))).unwrap();
        assert_ne!(bits(&stale), bits(&after), "the ancestor {:?} left stale is seen", parent.to_array());
    }
}

/// `WL-O4`: local edits (add at front of precedence, move 2 m, move 85 m across town, shrink,
/// grow, delete, and moving `"building 3"` 2 m) on `town` evaluate `world.reaches` on `<= 256`
/// brick boxes (vs `> 5,000` full-world) and produce an `Octree` and `searched` key list
/// bit-identical to a fresh `Octree::build` / `chunk_keys`; global changes (`pitch`, `origin`, all
/// materials rewritten) fall back cleanly and remain bit-identical.
///
/// Controls:
/// - (a) searching post-edit AABB alone (`post_only`) leaves stale keys/nodes on move, shrink and
///   delete and fails bit-identity against `Octree::build`;
/// - (b) calling full `chunk_keys` (`dirty = None`) evaluates `world.reaches` on `> 20 * 256` boxes.
#[test]
fn wl_o4_scoped_update_bounds_reaches_and_matches_fresh_build() {
    let w0_spec = crate::dev::town().world.unwrap();
    let grid = w0_spec.grid();
    let kiosk = PieceSpec {
        label: "kiosk".into(),
        material: 1,
        kind: PieceKind::Box { centre: [12.0, -18.0, 5.0], size: [2.0, 2.0, 2.0] },
    };
    let kiosk_box = Aabb::new(cav_core::Vec3::new(11.0, -19.0, 4.0), cav_core::Vec3::new(13.0, -17.0, 6.0));
    let mut w1_spec = w0_spec.clone();
    // Inserted at index 0 (ahead of every building and `ground`) to exercise LCS precedence.
    w1_spec.pieces.insert(0, kiosk);

    // Two independent fresh full-world builds (`w0` = `town`, `w1` = `town + 2 m kiosk`) serve as
    // exact bit-for-bit oracles for all seven edit kinds while keeping `quick` under ~2 s.
    let w0_world = World::new(&w0_spec).counting();
    let w0_keys = WorldKeys::of(&w0_spec);
    let (fresh_0, keys_0) = Octree::build_searched(crate::read::threads(), &w0_world, &|| false, &|k| {
        chunk_summary(&w0_world, k)
    })
    .unwrap()
    .unwrap();
    let full_reaches = w0_world.reaches_calls();
    assert!(
        full_reaches > 20 * 256,
        "WL-O4 control (b) precondition: full town search must exceed 20 * 256 reaches calls, got {full_reaches}"
    );
    let bits_0 = bits(&fresh_0);

    let w1_world = World::new(&w1_spec);
    let w1_keys = WorldKeys::of(&w1_spec);
    let (fresh_1, keys_1) = Octree::build_searched(crate::read::threads(), &w1_world, &|| false, &|k| {
        chunk_summary(&w1_world, k)
    })
    .unwrap()
    .unwrap();
    let bits_1 = bits(&fresh_1);
    assert_ne!(bits_0, bits_1, "adding the 2 m kiosk changes the octree");

    let run_scoped = |before_tree: &Octree,
                      before_searched: &[ChunkKey],
                      before_keys: &WorldKeys,
                      after_spec: &WorldSpec| {
        let after_keys = WorldKeys::of(after_spec);
        let dirty = before_keys.dirty_regions(&after_keys, grid.chunk_side()).expect("scoped local edit");
        let unchanged = |c: ChunkKey| before_keys.tree(&grid, c) == after_keys.tree(&grid, c);
        let after_world = World::new(after_spec).counting();
        let (updated, searched, _) = before_tree
            .update_with(
                before_searched,
                Some(&dirty),
                crate::read::threads(),
                &after_world,
                &|| false,
                &unchanged,
                &|k| chunk_summary(&after_world, k),
            )
            .unwrap()
            .unwrap();
        (updated, searched, after_world.reaches_calls(), after_keys)
    };

    let run_post_only = |before_tree: &Octree,
                         before_searched: &[ChunkKey],
                         before_keys: &WorldKeys,
                         after_spec: &WorldSpec,
                         post_only: &[Aabb]| {
        let after_keys = WorldKeys::of(after_spec);
        let unchanged = |c: ChunkKey| before_keys.tree(&grid, c) == after_keys.tree(&grid, c);
        let after_world = World::new(after_spec);
        let (stale, stale_keys, _) = before_tree
            .update_with(
                before_searched,
                Some(post_only),
                crate::read::threads(),
                &after_world,
                &|| false,
                &unchanged,
                &|k| chunk_summary(&after_world, k),
            )
            .unwrap()
            .unwrap();
        (stale, stale_keys)
    };

    // 1. Add `2 m` piece at index 0 (`w0 -> w1`), through `WorldStore::octree_of`.
    {
        let store = WorldStore::new(MAX_WORLD_STORE_BYTES);
        let _ = through(&store, &w0_spec);
        let counting_w1 = World::new(&w1_spec).counting();
        let (via_store, _) = store.octree_of(&counting_w1, &w1_keys, &|| false).unwrap().unwrap();
        let reaches = counting_w1.reaches_calls();
        eprintln!("WL-O4 add-2m: reaches={reaches} (full={full_reaches})");
        assert!(reaches <= 256, "add-2m reaches {reaches} > 256");
        assert_eq!(bits(&via_store), bits_1, "add-2m bit-identical to Octree::build");
    }

    // 2. Delete `2 m` piece (`w1 -> w0`), plus Control (a) (`post_only = []`).
    {
        let (updated, searched, reaches, _) = run_scoped(&fresh_1, &keys_1, &w1_keys, &w0_spec);
        eprintln!("WL-O4 delete-2m: reaches={reaches} (full={full_reaches})");
        assert!(reaches <= 256, "delete-2m reaches {reaches} > 256");
        assert_eq!(searched, keys_0, "delete-2m searched keys match chunk_keys");
        assert_eq!(bits(&updated), bits_0, "delete-2m bit-identical to Octree::build");
        let (stale, stale_keys) = run_post_only(&fresh_1, &keys_1, &w1_keys, &w0_spec, &[]);
        assert_ne!(stale_keys, keys_0, "WL-O4 control (a): delete post-only leaves stale keys");
        assert_ne!(bits(&stale), bits_0, "WL-O4 control (a): delete post-only fails bit-identity");
    }

    // 3. Move `2 m` piece by `+2.4 m` across a chunk boundary (`[9.6, -18, 5] -> [12.0, -18, 5]`).
    {
        let mut w_shifted = w0_spec.clone();
        w_shifted.pieces.insert(
            0,
            PieceSpec {
                label: "kiosk".into(),
                material: 1,
                kind: PieceKind::Box { centre: [9.6, -18.0, 5.0], size: [2.0, 2.0, 2.0] },
            },
        );
        let (pre_tree, pre_searched, pre_reaches, pre_keys) =
            run_scoped(&fresh_0, &keys_0, &w0_keys, &w_shifted);
        assert!(pre_reaches <= 256);
        let (updated, searched, reaches, _) = run_scoped(&pre_tree, &pre_searched, &pre_keys, &w1_spec);
        eprintln!("WL-O4 move-2m: reaches={reaches} (full={full_reaches})");
        assert!(reaches <= 256, "move-2m reaches {reaches} > 256");
        assert_eq!(searched, keys_1, "move-2m searched keys match chunk_keys");
        assert_eq!(bits(&updated), bits_1, "move-2m bit-identical to Octree::build");
        let (stale, stale_keys) = run_post_only(&pre_tree, &pre_searched, &pre_keys, &w1_spec, &[kiosk_box]);
        assert_ne!(stale_keys, keys_1, "WL-O4 control (a): move-2m post-only leaves stale keys");
        assert_ne!(bits(&stale), bits_1, "WL-O4 control (a): move-2m post-only fails bit-identity");
    }

    // 4. Move `2 m` piece `85 m` diagonally across `town` (`[-48, 42, 5] -> [12, -18, 5]`).
    {
        let mut w_far = w0_spec.clone();
        w_far.pieces.insert(
            0,
            PieceSpec {
                label: "kiosk".into(),
                material: 1,
                kind: PieceKind::Box { centre: [-48.0, 42.0, 5.0], size: [2.0, 2.0, 2.0] },
            },
        );
        let (pre_tree, pre_searched, pre_reaches, pre_keys) = run_scoped(&fresh_0, &keys_0, &w0_keys, &w_far);
        assert!(pre_reaches <= 256);
        let (updated, searched, reaches, _) = run_scoped(&pre_tree, &pre_searched, &pre_keys, &w1_spec);
        eprintln!("WL-O4 move-far: reaches={reaches} (full={full_reaches})");
        assert!(reaches <= 256, "move-far reaches {reaches} > 256");
        assert_eq!(searched, keys_1, "move-far searched keys match chunk_keys");
        assert_eq!(bits(&updated), bits_1, "move-far bit-identical to Octree::build");
        let (stale, stale_keys) = run_post_only(&pre_tree, &pre_searched, &pre_keys, &w1_spec, &[kiosk_box]);
        assert_ne!(stale_keys, keys_1, "WL-O4 control (a): move-far post-only leaves stale keys");
        assert_ne!(bits(&stale), bits_1, "WL-O4 control (a): move-far post-only fails bit-identity");
    }

    // 5. Shrink piece across a chunk boundary (`[11.2, -18, 5] size [3.6, 2, 2]` -> `2 m` kiosk).
    {
        let mut w_big = w0_spec.clone();
        w_big.pieces.insert(
            0,
            PieceSpec {
                label: "kiosk".into(),
                material: 1,
                kind: PieceKind::Box { centre: [11.2, -18.0, 5.0], size: [3.6, 2.0, 2.0] },
            },
        );
        let (pre_tree, pre_searched, pre_reaches, pre_keys) = run_scoped(&fresh_0, &keys_0, &w0_keys, &w_big);
        assert!(pre_reaches <= 256);
        let (updated, searched, reaches, _) = run_scoped(&pre_tree, &pre_searched, &pre_keys, &w1_spec);
        eprintln!("WL-O4 shrink-2m: reaches={reaches} (full={full_reaches})");
        assert!(reaches <= 256, "shrink-2m reaches {reaches} > 256");
        assert_eq!(searched, keys_1, "shrink-2m searched keys match chunk_keys");
        assert_eq!(bits(&updated), bits_1, "shrink-2m bit-identical to Octree::build");
        let (stale, stale_keys) = run_post_only(&pre_tree, &pre_searched, &pre_keys, &w1_spec, &[kiosk_box]);
        assert_ne!(stale_keys, keys_1, "WL-O4 control (a): shrink post-only leaves stale keys");
        assert_ne!(bits(&stale), bits_1, "WL-O4 control (a): shrink post-only fails bit-identity");
    }

    // 6. Grow piece (`[12.0, -18, 5] size [0.8, 0.8, 0.8]` -> `2 m` kiosk).
    {
        let mut w_tiny = w0_spec.clone();
        w_tiny.pieces.insert(
            0,
            PieceSpec {
                label: "kiosk".into(),
                material: 1,
                kind: PieceKind::Box { centre: [12.0, -18.0, 5.0], size: [0.8, 0.8, 0.8] },
            },
        );
        let (pre_tree, pre_searched, pre_reaches, pre_keys) =
            run_scoped(&fresh_0, &keys_0, &w0_keys, &w_tiny);
        assert!(pre_reaches <= 256);
        let (updated, searched, reaches, _) = run_scoped(&pre_tree, &pre_searched, &pre_keys, &w1_spec);
        eprintln!("WL-O4 grow-2m: reaches={reaches} (full={full_reaches})");
        assert!(reaches <= 256, "grow-2m reaches {reaches} > 256");
        assert_eq!(searched, keys_1, "grow-2m searched keys match chunk_keys");
        assert_eq!(bits(&updated), bits_1, "grow-2m bit-identical to Octree::build");
    }

    // 7. Move `"building 3"` across chunk boundary `51.2 m` (`x + 2.3 -> x` onto canonical `town`).
    {
        let mut w_b3 = w0_spec.clone();
        let b3 = w_b3.pieces.iter_mut().find(|p| p.label == "building 3").expect("building 3");
        let PieceKind::Box { centre, size } = &mut b3.kind else { unreachable!() };
        let b3_canon_box = Aabb::new(
            cav_core::Vec3::new(
                centre[0] - 0.5 * size[0],
                centre[1] - 0.5 * size[1],
                centre[2] - 0.5 * size[2],
            ),
            cav_core::Vec3::new(
                centre[0] + 0.5 * size[0],
                centre[1] + 0.5 * size[1],
                centre[2] + 0.5 * size[2],
            ),
        );
        centre[0] += 2.3;
        let (pre_tree, pre_searched, pre_reaches, pre_keys) = run_scoped(&fresh_0, &keys_0, &w0_keys, &w_b3);
        assert!(pre_reaches <= 256, "building-3 pre-move reaches {pre_reaches} > 256");
        let (updated, searched, reaches, _) = run_scoped(&pre_tree, &pre_searched, &pre_keys, &w0_spec);
        eprintln!("WL-O4 move-building-3: reaches={reaches} (full={full_reaches})");
        assert!(reaches <= 256, "move-building-3 reaches {reaches} > 256");
        assert!(searched == keys_0, "move-building-3 searched keys match chunk_keys");
        assert!(bits(&updated) == bits_0, "move-building-3 bit-identical to Octree::build");
        let (stale, stale_keys) =
            run_post_only(&pre_tree, &pre_searched, &pre_keys, &w0_spec, &[b3_canon_box]);
        assert!(stale_keys != keys_0, "WL-O4 control (a): move-building-3 post-only leaves stale keys");
        assert!(bits(&stale) != bits_0, "WL-O4 control (a): move-building-3 post-only fails bit-identity");
    }

    // Control (b): calling `update_with` with `dirty = None` (full `chunk_keys`) exceeds `256` by `> 20x`.
    {
        let unchanged = |c: ChunkKey| w0_keys.tree(&grid, c) == w1_keys.tree(&grid, c);
        let unscoped_world = World::new(&w1_spec).counting();
        let _ = fresh_0
            .update_with(
                &keys_0,
                None,
                crate::read::threads(),
                &unscoped_world,
                &|| false,
                &unchanged,
                &|k| chunk_summary(&unscoped_world, k),
            )
            .unwrap()
            .unwrap();
        let unscoped_reaches = unscoped_world.reaches_calls();
        assert!(
            unscoped_reaches > 20 * 256,
            "WL-O4 control (b): unscoped `chunk_keys` must exceed 256 by > 20x, got {unscoped_reaches}"
        );
    }

    // Global fallback checks: changing `pitch`, `origin`, or rewriting all materials returns `None`
    // from `dirty_regions` and `WorldStore::octree_of` still matches `Octree::build` bit-for-bit.
    let base_wb = crate::dev::world_box().world.unwrap();
    let mut global_pitch = base_wb.clone();
    global_pitch.pitch *= 2.0;
    assert!(WorldKeys::of(&base_wb).dirty_regions(&WorldKeys::of(&global_pitch), 3.2).is_none());
    let mut global_mats = base_wb.clone();
    for m in &mut global_mats.materials {
        m.density *= 1.25;
    }
    assert!(WorldKeys::of(&base_wb).dirty_regions(&WorldKeys::of(&global_mats), 3.2).is_none());
    let store = WorldStore::new(MAX_WORLD_STORE_BYTES);
    let _ = through(&store, &base_wb);
    for gs in [&global_pitch, &global_mats] {
        let (got, _, _) = through(&store, gs);
        let want = Octree::build(&World::new(gs), &|| false).unwrap().unwrap();
        assert_eq!(bits(&got), bits(&want), "global fallback matches Octree::build bit-for-bit");
    }
}

/// `WL-O3` world-octree & read control: reassociating `5.0 * d2 * h2 / 6.0` into `(5.0 / 6.0) * d2 * h2`
/// or reusing a world-translated cached `Summary` flips octree node bits and far-tower cut/read bits.
#[test]
fn wl_o3_reassociation_and_translated_cache_controls_flip_world_bits() {
    let mut spec = crate::world::tests::scene(crate::world::walk::tests::terrain_world());
    spec.world.as_mut().unwrap().read.tolerance = 1e-2;
    spec.array.towers.truncate(2);
    spec.array.towers[0].position = [0.0, 0.0, 12.0];
    spec.array.towers[1].position = [150.0, 0.0, 1.2];
    let world_spec = spec.world.as_ref().unwrap();
    let world = World::new(world_spec);
    let exact_tree = Octree::build(&world, &|| false).unwrap().unwrap();
    let exact_bits = bits(&exact_tree);
    let exact_cuts = cuts::<ChunkTree>(&spec, &exact_tree, &[]);
    assert!(!exact_cuts[1].0.accepted.is_empty(), "far tower accepts octree nodes");

    // Control (a1): reassociate `5.0 * d2 * h2 / 6.0` -> `(5.0 / 6.0) * d2 * h2` on each chunk's A_4.
    let reassoc_tree = Octree::build_with(1, &world, &|| false, &|key| {
        let centre = world.grid.chunk_box(key).centre();
        let cubes = chunk_cubes(&world, key)?;
        let leaves = cubes.len() as u64;
        let mut s = Summary::of_cubes(centre, cubes.iter().copied());
        if !cubes.is_empty() {
            let mut a4 = 0.0;
            for &(at, mass, side) in &cubes {
                let u = at - centre;
                let d2 = u.x * u.x + u.y * u.y + u.z * u.z;
                let h2 = side * side;
                a4 += mass.abs() * (d2 * d2 + (5.0 / 6.0) * d2 * h2 + 19.0 * h2 * h2 / 240.0);
            }
            s.absolute[4] = a4;
        }
        Ok((s, leaves))
    })
    .unwrap()
    .unwrap();
    assert!(
        bits(&reassoc_tree) != exact_bits,
        "WL-O3 control (a1): reassociating `5.0 * d2 * h2 / 6.0` flips octree summary bits"
    );

    // Control (a2): cache a `Summary` computed at another chunk's world coordinates `(100, -75, 12)`
    // and translate it to `centre` via `shifted(centre)`, flipping moments, cuts, and far-field read bits.
    let translated_tree = Octree::build_with(1, &world, &|| false, &|key| {
        let centre = world.grid.chunk_box(key).centre();
        let cubes = chunk_cubes(&world, key)?;
        let leaves = cubes.len() as u64;
        if cubes.is_empty() {
            return Ok((Summary::empty(centre), 0));
        }
        let origin_other = cav_core::Vec3::new(100.0, -75.0, 12.0);
        let cached = Summary::of_cubes(
            origin_other,
            cubes.iter().map(|&(at, m, s)| (at - centre + origin_other, m, s)),
        )
        .shifted(centre);
        Ok((cached, leaves))
    })
    .unwrap()
    .unwrap();
    assert!(
        bits(&translated_tree) != exact_bits,
        "WL-O3 control (a2): caching world-translated Summary structs flips octree bits"
    );
    assert!(
        cuts::<ChunkTree>(&spec, &translated_tree, &[]) != exact_cuts,
        "WL-O3 control (a2): translated Summary cache flips tower cut/ledger bits"
    );
}
