//! The world store held to its bits, its count of chunks made and its cap (`docs/slices/S25.md`
//! §3, E1, E5, E9).

use super::*;
use crate::SceneSpec;
use crate::read::Readers;
use crate::world::tests::scene;
use crate::world::walk::tests::terrain_world;
use crate::world::{PieceKind, WorldRead, read_world_in};

/// The terrain world (a building on rolling ground) at 0.9 m, twice its pitch in the octree's
/// tests, so that the tests here are cheap, read at `tolerance` radians by three towers: 12 m
/// above the ground (where the walk opens chunks), and 120 and 210 m off (where it accepts
/// nodes).
fn terrain(tolerance: f64) -> SceneSpec {
    let mut world = terrain_world();
    world.pitch = 0.9;
    world.read.tolerance = tolerance;
    let mut spec = scene(world);
    spec.array.towers.truncate(3);
    for (tower, base) in
        spec.array.towers.iter_mut().zip([[0.0, 0.0, 12.0], [120.0, 0.0, 1.2], [-150.0, -150.0, 1.2]])
    {
        tower.position = base;
    }
    spec
}

/// `spec`'s world read through `store`, every tower at `readout`.
fn read(store: &WorldStore, spec: &SceneSpec, readout: f64) -> WorldRead {
    let readers = Readers::new(spec);
    let readouts = vec![readout; spec.array.towers.len()];
    read_world_in(store, spec, &readers, &readouts, &|| false).unwrap().unwrap()
}

/// Every number a read gives, by its bits, and its cuts.
fn bits(read: &WorldRead) -> (Vec<u64>, Vec<walk::Cut>) {
    let mut out = Vec::new();
    for t in &read.towers {
        let a = t.audited;
        out.extend([a.reading.lower, a.reading.upper, a.estimate.unwrap_or(-1.0), t.gradiometer]);
        out.extend(t.ledger);
        out.push(t.local.audit);
        out.extend([a.nodes as f64, f64::from(a.halvings), f64::from(u8::from(a.settled))]);
    }
    (out.into_iter().map(f64::to_bits).collect(), read.towers.iter().map(|t| t.cut.clone()).collect())
}

/// The worst, over `a`'s and `b`'s towers and both interferometers and the gradiometer, of their
/// difference over what their bounds allow it: the two reads' ledgers, local audits and
/// estimates added (each read's error is within its own; TASK-S25-25), and 1e-13 of the phase
/// for the order of the sums. At most 1 when the two agree within their bounds.
fn over_bounds(a: &WorldRead, b: &WorldRead) -> f64 {
    let mut worst: f64 = 0.0;
    for (x, y) in a.towers.iter().zip(&b.towers) {
        let slack = |t: &crate::world::TowerRead| t.local.audit + t.audited.estimate.unwrap_or(0.0);
        let (sx, sy) = (slack(x), slack(y));
        let phases = [
            (x.audited.reading.lower, y.audited.reading.lower, x.ledger[0] + y.ledger[0] + sx + sy),
            (x.audited.reading.upper, y.audited.reading.upper, x.ledger[1] + y.ledger[1] + sx + sy),
            (
                x.gradiometer,
                y.gradiometer,
                x.ledger[0] + x.ledger[1] + y.ledger[0] + y.ledger[1] + 2.0 * (sx + sy),
            ),
        ];
        for (p, q, allowed) in phases {
            let allowed = allowed + 1e-13 * p.abs().max(q.abs());
            worst = worst.max((p - q).abs() / allowed);
        }
    }
    worst
}

/// The towers' reads patched since they were made by a walk, summed.
fn patched(read: &WorldRead) -> usize {
    read.towers.iter().map(|t| t.patched).sum()
}

/// Whether some chunk is in `made` twice.
fn twice(made: &[ChunkKey]) -> bool {
    let mut sorted = made.to_vec();
    sorted.sort_unstable();
    sorted.windows(2).any(|w| w[0] == w[1])
}

/// `spec` with its first box piece moved `dx` metres along x.
fn moved(spec: &SceneSpec, dx: f64) -> SceneSpec {
    let mut out = spec.clone();
    let piece =
        out.world.as_mut().unwrap().pieces.iter_mut().find(|p| matches!(p.kind, PieceKind::Box { .. }));
    let Some(PieceKind::Box { centre, .. }) = piece.map(|p| &mut p.kind) else { panic!("a box piece") };
    centre[0] += dx;
    out
}

#[test]
fn a_kept_read_is_the_same_bits_as_a_fresh_one() {
    // E1 in the read: a second read of an unchanged world is taken from the store, the same bits
    // as the first and as S5's read (a store that keeps nothing), and makes nothing.
    let spec = terrain(1e-2);
    let fresh = read(&WorldStore::new(0), &spec, 0.0);
    let store = WorldStore::new(MAX_WORLD_STORE_BYTES);
    let keys = tower_keys(&spec);
    assert!(keys.iter().all(|k| store.tower_hits(*k).is_none()));
    let first = read(&store, &spec, 0.0);
    assert_eq!(bits(&first), bits(&fresh), "made through the store: S5's bits");
    assert!(!first.made.is_empty());
    let second = read(&store, &spec, 0.0);
    assert_eq!(bits(&second), bits(&fresh), "taken from the store: the same bits");
    assert_eq!(second.made, [], "a kept read makes no chunk");
    assert!(keys.iter().all(|k| store.tower_hits(*k) == Some(1)), "every tower's read was taken");
    assert_eq!(second.view, first.view);
    // Control: an edited piece misses. Its towers' keys are new (not held before the read), the
    // read differs, and (patched from the read before since TASK-S25-25) it is a fresh read of
    // the edited world within their bounds, though the trees of the chunks the building does not
    // reach were taken from the store.
    let edited = moved(&spec, 2.0);
    let new_keys = tower_keys(&edited);
    assert!(new_keys.iter().all(|k| !keys.contains(k) && store.tower_hits(*k).is_none()));
    let again = read(&store, &edited, 0.0);
    assert_ne!(bits(&again).0, bits(&first).0, "the edit is read");
    assert!(patched(&again) > 0, "patched from the read before");
    let over = over_bounds(&again, &read(&WorldStore::new(0), &edited, 0.0));
    assert!(over <= 1.0, "a fresh read's within their bounds: {over}");
    assert!(
        !again.made.is_empty() && 2 * again.made.len() < first.made.len(),
        "the chunks the building reaches are made again, the rest kept: {} of {}",
        again.made.len(),
        first.made.len()
    );
}

/// Each chunk of `spec`'s world voxelised at most once in a read through a store, none when the
/// store is warm, and some twice through a store that keeps nothing (S5's read).
fn voxelised_once(spec: &SceneSpec) {
    let store = WorldStore::new(MAX_WORLD_STORE_BYTES);
    let first = read(&store, spec, 0.0);
    assert!(!first.made.is_empty());
    assert!(!twice(&first.made), "a chunk voxelised twice in one read");
    let warm = read(&store, spec, 0.0);
    assert_eq!(warm.made.len(), 0, "the store warm: nothing voxelised");
    // Control: the store keeping nothing, the octree's pass and the walks each make the chunks
    // they read, and the counter sees it.
    let none = read(&WorldStore::new(0), spec, 0.0);
    assert!(twice(&none.made), "S5's read voxelises an opened chunk twice");
    assert_eq!(bits(&none), bits(&first));
    eprintln!(
        "{}: {} chunks made once through the store, {} makings without it; the store holds {:?}",
        spec.name,
        first.made.len(),
        none.made.len(),
        store.held()
    );
}

#[test]
fn each_chunk_is_voxelised_once_a_read() {
    voxelised_once(&terrain(1e-4));
}

/// E5 on `town` itself (a minute or more in the test profile).
#[test]
fn slow_each_chunk_is_voxelised_once_a_read_of_town() {
    let mut town = crate::dev::town();
    town.world.as_mut().unwrap().read.tolerance = 1e-2;
    voxelised_once(&town);
}

#[test]
fn a_world_read_does_not_depend_on_the_readout() {
    // The towers' reads are kept with no readout in their key: a static world reads the same
    // bits at any readout (the flight's times reach no world source).
    let spec = terrain(1e-2);
    let none = WorldStore::new(0);
    assert_eq!(bits(&read(&none, &spec, 0.0)), bits(&read(&none, &spec, 2.75)));
    // Control: the two readouts are far enough apart to change what a moving body gives.
    let pass = crate::dev::pass();
    let at = |time: f64| crate::read::reading(&pass, time, &|| false).unwrap().towers;
    assert_ne!(at(0.0), at(2.75));
}

#[test]
fn the_store_holds_to_its_cap() {
    // E9 in the read: the bytes held never pass the cap; the least recently used whole entries
    // go first, and the reads are the same bits whatever was dropped.
    let spec = terrain(1e-2);
    let full = WorldStore::new(MAX_WORLD_STORE_BYTES);
    let whole = read(&full, &spec, 0.0);
    let all = full.held();
    assert_eq!((all.octrees, all.towers), (1, 3));
    assert!(all.trees > 10, "{all:?}");
    let cap = all.bytes / 3;
    let small = WorldStore::new(cap);
    let first = read(&small, &spec, 0.0);
    let held = small.held();
    assert!(held.bytes <= cap, "{} bytes held under a cap of {cap}", held.bytes);
    assert!(held.trees < all.trees, "some trees were dropped: {held:?}");
    // The newest entries stay: the towers' reads, made last.
    assert_eq!(held.towers, 3);
    assert_eq!(bits(&first), bits(&whole));
    let again = read(&small, &spec, 0.0);
    assert_eq!(bits(&again), bits(&whole), "the same bits from what is left");
    assert!(small.held().bytes <= cap);
    // Control: the cap binds (the whole read is more than it), and an entry larger than the cap
    // is not kept at all.
    assert!(all.bytes > cap);
    let tiny = WorldStore::new(64);
    let _ = read(&tiny, &spec, 0.0);
    assert_eq!(tiny.held(), Held::default());
}

#[test]
fn two_reads_of_one_world_at_once_make_it_once() {
    // Natively the signal and the playhead's reading ask for the world at once, on two threads:
    // the second waits for the first and takes what it kept.
    let spec = terrain(1e-2);
    let both = |store: &WorldStore| {
        let (a, b) = std::thread::scope(|scope| {
            let a = scope.spawn(|| read(store, &spec, 0.0));
            let b = scope.spawn(|| read(store, &spec, 1.0));
            (a.join().unwrap(), b.join().unwrap())
        });
        assert_eq!(bits(&a), bits(&b));
        [a.made, b.made].concat()
    };
    assert!(!twice(&both(&WorldStore::new(MAX_WORLD_STORE_BYTES))), "made once between them");
    // Control: a store that keeps nothing: each read makes its own.
    assert!(twice(&both(&WorldStore::new(0))));
}

#[test]
fn slow_every_input_of_a_read_is_in_its_keys() {
    // The S25 interim review's M1: not only a box moved. A material's density changed, a piece's
    // material swapped, the terrain's relief changed, the base made a plane and the plane's
    // density changed: each misses the store (every tower's key new, not held) and reads the bits
    // of a fresh read of the edited world. Control: the world unchanged is taken from the store.
    let spec = terrain(1e-2);
    let store = WorldStore::new(MAX_WORLD_STORE_BYTES);
    let _ = read(&store, &spec, 0.0);
    let held = tower_keys(&spec);
    assert!(held.iter().all(|k| store.tower_hits(*k).is_some()));
    let edit = |f: &dyn Fn(&mut crate::world::WorldSpec)| {
        let mut out = spec.clone();
        f(out.world.as_mut().unwrap());
        out
    };
    let plane = |density: f64| crate::world::BaseSpec::Plane { surface: -20.0, density, thickness: 30.0 };
    let edits: Vec<(&str, SceneSpec)> = vec![
        ("density", edit(&|w| w.materials[1].density *= 1.5)),
        ("material", edit(&|w| w.pieces[0].material = 0)),
        (
            "terrain",
            edit(&|w| {
                if let PieceKind::Terrain { relief, .. } = &mut w.pieces[1].kind {
                    *relief *= 1.3;
                }
            }),
        ),
        ("base", edit(&|w| w.base = plane(2000.0))),
        ("base density", edit(&|w| w.base = plane(2600.0))),
    ];
    let mut seen = vec![held.clone()];
    for (name, edited) in &edits {
        let keys = tower_keys(edited);
        assert!(keys.iter().all(|k| seen.iter().all(|s| !s.contains(k))), "{name}: a key not new");
        assert!(keys.iter().all(|k| store.tower_hits(*k).is_none()), "{name}: held before the read");
        let through = read(&store, edited, 0.0);
        let fresh = read(&WorldStore::new(0), edited, 0.0);
        // Patched from a read before (TASK-S25-25): within the bounds of a fresh read; a change of
        // the base (another ground) is read afresh: its bits.
        if patched(&through) > 0 {
            let over = over_bounds(&through, &fresh);
            assert!(over <= 1.0, "{name}: a fresh read's within their bounds: {over}");
        } else {
            assert!(name.starts_with("base"), "{name}: not patched");
            assert_eq!(bits(&through), bits(&fresh), "{name}: a fresh read's bits");
        }
        seen.push(keys);
    }
    // Control: the world as it was is taken from the store.
    let before = store.tower_hits(held[0]).unwrap_or(0);
    let _ = read(&store, &spec, 0.0);
    assert!(store.tower_hits(held[0]).unwrap_or(0) > before, "the unchanged world is taken");
}

/// `spec`'s world read through a fresh store on 1, 2 and 8 threads ([`crate::pool::on_threads`]):
/// the same bits and cuts each time (E4, TASK-S25-08).
fn same_on_any_thread_count(spec: &SceneSpec) {
    let on = |threads| {
        crate::pool::on_threads(threads, || bits(&read(&WorldStore::new(MAX_WORLD_STORE_BYTES), spec, 0.0)))
    };
    let one = on(1);
    assert!(!one.0.is_empty());
    for threads in [2, 8] {
        assert!(on(threads) == one, "{}: the read on {threads} threads differs from one", spec.name);
    }
}

#[test]
fn the_read_is_the_same_on_any_thread_count() {
    same_on_any_thread_count(&terrain(1e-4));
}

#[test]
fn the_read_is_the_same_on_any_thread_count_control() {
    // The comparison sees the leaves' sums at all: with the last block of leaves lost whenever
    // more than one thread reads (`SumFault::LastLost`, carried to the workers by
    // `pool::with_fault`), the read on 2 and on 8 threads differs from one.
    // Deterministic. (TASK-S25-28: the first control, the blocks added as the threads finished,
    // was caught 2 runs in 3: the order moves a leaf sum by an ulp of it, 456 of the read's 1,152
    // sums, and that is below the read's last bit; the order is held by
    // `the_leaves_sum_the_same_on_any_thread_count` in `world::tests`, at the sums themselves.)
    let spec = terrain(1e-4);
    let on = |threads| {
        crate::pool::with_fault(crate::world::SumFault::LastLost as u8, || {
            crate::pool::on_threads(threads, || {
                bits(&read(&WorldStore::new(MAX_WORLD_STORE_BYTES), &spec, 0.0))
            })
        })
    };
    let one = on(1);
    let differs = [2, 8].map(|threads| on(threads) != one);
    assert_eq!(differs, [true, true], "a block of leaves lost on more threads is caught");
}

/// E4 on `town` itself (a few minutes in the test profile).
#[test]
fn slow_the_read_is_the_same_on_any_thread_count_on_town() {
    let mut town = crate::dev::town();
    town.world.as_mut().unwrap().read.tolerance = 1e-2;
    same_on_any_thread_count(&town);
}

/// TASK-S25-25 (E2b, the owner's ruling of 1 Dec 2026): `spec`'s world read, then edited by
/// `edit`, read again through the same store (patched from the read before: the change alone) and
/// afresh. Returns the patched read's worst difference over the bounds ([`over_bounds`]) and,
/// the control, the same with the old cells not subtracted (the change's cubes the new chunks'
/// alone).
fn patched_against_fresh(spec: &SceneSpec, edit: &dyn Fn(&SceneSpec) -> SceneSpec) -> (f64, f64) {
    let store = WorldStore::new(MAX_WORLD_STORE_BYTES);
    let before = read(&store, spec, 0.0);
    assert_eq!(patched(&before), 0);
    let edited = edit(spec);
    let through = read(&store, &edited, 0.0);
    assert!(patched(&through) > 0, "{}: patched", spec.name);
    let fresh = read(&WorldStore::new(0), &edited, 0.0);
    assert_eq!(patched(&fresh), 0);
    // The control: the same patch with the cubes of the chunks before the edit left out.
    let world_spec = edited.world.as_ref().unwrap();
    let keys = WorldKeys::of(world_spec);
    let world = World::new(world_spec);
    let (octree, trees) = store.octree_of(&world, &keys, &|| false).unwrap().unwrap();
    let (_, changed) = store.edited_from(&keys, &octree).expect("the world before is held");
    let mut empty = world_spec.clone();
    empty.pieces.clear();
    let new_only = crate::world::edit_cubes(&changed, &trees, &world, &World::new(&empty)).unwrap();
    let readers = Readers::new(&edited);
    let share = crate::world::work_share(&edited);
    let mut control = WorldRead::default();
    for (at, tower) in before.towers.iter().enumerate() {
        let aim = crate::world::aim_of(&edited, world_spec, readers.of(at), at, 0.0, share);
        control.towers.push(
            crate::world::patch_tower(
                tower,
                &new_only,
                changed.len(),
                readers.of(at),
                &aim,
                0.0,
                world_spec.read.tolerance,
                share,
            )
            .unwrap(),
        );
    }
    (over_bounds(&through, &fresh), over_bounds(&control, &fresh))
}

#[test]
fn a_patched_read_is_a_fresh_read_within_their_ledgers() {
    for tolerance in [1e-2, 1e-4] {
        let (patched, control) = patched_against_fresh(&terrain(tolerance), &|s| moved(s, 2.0));
        println!(
            "terrain at {tolerance:.0e}: patched {patched:.3e} of the bounds, the control {control:.3e}"
        );
        assert!(patched <= 1.0, "patched: {patched}");
        assert!(control > 1.0, "the control (the old cells not subtracted) is caught: {control}");
    }
}

#[test]
fn slow_a_patched_read_is_a_fresh_read_within_their_ledgers_on_town_and_world_box() {
    let mut town = crate::dev::town();
    town.world.as_mut().unwrap().read.tolerance = 1e-2;
    let world_box = crate::dev::world_box();
    for spec in [town, world_box] {
        let (patched, control) = patched_against_fresh(&spec, &|s| moved(s, 2.0));
        println!("{}: patched {patched:.3e} of the bounds, the control {control:.3e}", spec.name);
        assert!(patched <= 1.0, "{}: patched {patched}", spec.name);
        assert!(control > 1.0, "{}: the control is caught: {control}", spec.name);
    }
}
