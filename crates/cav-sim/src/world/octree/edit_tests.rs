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
        out.extend(s.first.iter().chain(&s.second).chain(&s.third).chain(&s.absolute).map(|v| v.to_bits()));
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
