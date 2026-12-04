//! Off-frame region saving and compressed chunks (`docs/slices/S25.md` row `K7`, `TASK-S25-14`):
//!
//! - Saving an edited multi-region world behind the frame reloads the exact same chunks and bytes
//!   bit for bit, and saving again after editing one chunk rewrites **only** that chunk's region
//!   file (leaving unchanged region files untouched in both write count and file modification
//!   timestamp; control: `rewrite_unchanged: true` rewrites all regions and fails the criterion).
//! - Off-frame saving does not block `Engine::poll` or view frames while region writes are in
//!   flight (control: `synchronous: true` blocks every step until the write finishes).
//! - The background queue coalesces repeated edits to the same region in place, enforces its byte
//!   cap, cleans up stale `.partial` files, and flushes cleanly on `Drop`.
//! - Streaming's `Cache` writes version-3 compressed region files behind the frame and reloads
//!   resident chunks bit for bit without rewriting unchanged regions.

use std::collections::BTreeMap;
use std::fs::FileTimes;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use cav_core::voxel::region::{VERSION, region_of};
use cav_core::voxel::world::{ChunkCells, ChunkKey};
use cav_engine::world::{RegionSaver, SaverOptions, WorldSave, WriteGate};
use cav_engine::{Command, Engine, ViewCommand};
use cav_sim::world::store::WorldKeys;
use cav_sim::world::{MaterialSpec, PieceKind, PieceSpec, World, WorldSpec};

/// Temporary test directory removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-cache/s25-14")
            .join(format!("{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn mat(label: &str, density: f64, colour: &str) -> MaterialSpec {
    MaterialSpec {
        label: label.into(),
        density,
        colour: colour.into(),
        young: None,
        poisson: None,
        conductivity: None,
        heat_capacity: None,
        expansion: None,
        source: None,
        field: None,
    }
}

/// A compact world centred on `[0, 0, 0]` whose chunks straddle four 8³-chunk regions:
/// `(-1, -1, 0)`, `(0, -1, 0)`, `(-1, 0, 0)` and `(0, 0, 0)`.
fn four_region_spec() -> WorldSpec {
    WorldSpec {
        pitch: 0.25, // 8 m per chunk; chunks [-2..=1, -2..=1, 0] span 4 regions around origin [0,0,0]
        supersample: 2,
        origin: [0.0, 0.0, 0.0],
        materials: vec![
            mat("soil", 1800.0, "#6b5b45"),
            mat("stone", 2500.0, "#888c8d"),
            mat("brick", 1900.0, "#9c4a35"),
        ],
        pieces: vec![
            PieceSpec {
                label: "west hall".into(),
                material: 2,
                kind: PieceKind::Box { centre: [-6.0, -6.0, 3.0], size: [4.0, 4.0, 4.0] },
            },
            PieceSpec {
                label: "east tower".into(),
                material: 1,
                kind: PieceKind::Box { centre: [6.0, 6.0, 3.5], size: [3.5, 3.5, 5.0] },
            },
            PieceSpec {
                label: "ground".into(),
                material: 0,
                kind: PieceKind::Terrain {
                    lo: [-14.0, -14.0],
                    hi: [14.0, 14.0],
                    bottom: 0.2,
                    level: 1.8,
                    relief: 0.6,
                    wavelength: 9.0,
                    seed: 7,
                },
            },
        ],
        stream: Default::default(),
        read: Default::default(),
        lod: Default::default(),
        base: Default::default(),
    }
}

fn region_file(folder: &Path, region: ChunkKey) -> PathBuf {
    folder.join(format!("r.{}.{}.{}.cavr", region.x, region.y, region.z))
}

fn stamp_mtime(path: &Path, time: SystemTime) {
    let f = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    f.set_times(FileTimes::new().set_modified(time)).unwrap();
}

fn mtime(path: &Path) -> SystemTime {
    std::fs::metadata(path).unwrap().modified().unwrap()
}

#[test]
fn saving_an_edited_world_reloads_to_the_bit_and_rewrites_only_dirty_regions() {
    let dir = TempDir::new("dirty-regions");
    let spec = four_region_spec();
    let built = World::new(&spec);
    let mut world = WorldSave::from_world(&built).unwrap();
    let regions = world.region_keys();
    assert_eq!(
        regions,
        vec![
            ChunkKey::new(-1, -1, 0),
            ChunkKey::new(-1, 0, 0),
            ChunkKey::new(0, -1, 0),
            ChunkKey::new(0, 0, 0),
        ],
        "the world spans four distinct regions"
    );

    // Apply edits before the first save: alter a chunk in (-1, -1, 0) and clear one in (0, -1, 0).
    let edited_west = ChunkKey::new(-1, -1, 0);
    let mut west_chunk = world.chunk(edited_west).unwrap().unwrap().unwrap();
    west_chunk.palette = vec![1, 2];
    for leaf in &mut west_chunk.tree.leaves {
        leaf.material = 1;
    }
    assert!(world.edit_chunk(edited_west, Some(&west_chunk)).unwrap());
    assert!(world.edit_chunk(ChunkKey::new(1, -2, 0), None).unwrap());
    assert_eq!(world.dirty_region_count(), 4);

    // First off-frame save + flush: writes all 4 regions and manifest, reloads bit for bit.
    let saver = RegionSaver::new(dir.path().to_path_buf());
    assert_eq!(saver.save(&mut world).unwrap(), 4);
    assert_eq!(world.dirty_region_count(), 0);
    let first = saver.flush().unwrap();
    assert_eq!((first.regions_written, first.regions_skipped), (4, 0));

    let reloaded = WorldSave::load(dir.path(), &built.grid).unwrap();
    assert_eq!(reloaded.dirty_region_count(), 0, "a freshly loaded world has no dirty regions");
    let all_chunks = world.all_chunks().unwrap();
    assert_eq!(reloaded.all_chunks().unwrap(), all_chunks);
    for &key in all_chunks.keys() {
        assert_eq!(reloaded.packed_record(key), world.packed_record(key), "packed bytes at {key:?}");
    }

    // Every written `.cavr` file is version 3, and no `.partial` temp file remains.
    for &r in &regions {
        let bytes = std::fs::read(region_file(dir.path(), r)).unwrap();
        assert_eq!(&bytes[0..4], b"CAVR");
        assert_eq!(&bytes[4..8], &VERSION.to_le_bytes());
    }
    assert!(
        std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .all(|e| !e.file_name().to_string_lossy().contains(".partial"))
    );

    // Stamp a deterministic sentinel mtime on all 4 region files and capture their exact bytes.
    let sentinel = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    let mut before_bytes: BTreeMap<ChunkKey, Vec<u8>> = BTreeMap::new();
    for &r in &regions {
        let p = region_file(dir.path(), r);
        stamp_mtime(&p, sentinel);
        assert_eq!(mtime(&p), sentinel);
        before_bytes.insert(r, std::fs::read(&p).unwrap());
    }

    // Saving again with zero edits submits 0 regions and touches no file.
    assert_eq!(saver.save(&mut world).unwrap(), 0);
    assert_eq!(saver.flush().unwrap(), first);
    for &r in &regions {
        assert_eq!(mtime(&region_file(dir.path(), r)), sentinel, "untouched on no-op save: {r:?}");
    }

    // Even a fresh WorldSave (all 4 regions marked dirty in memory) saved over the same folder is
    // skipped by the manifest hash check without rewriting any region file!
    let mut fresh_copy = reloaded.clone();
    // Touch and revert one chunk so we also exercise manifest-level deduplication:
    let target_chunk = ChunkKey::new(0, 0, 0);
    let orig_cells = fresh_copy.cells(target_chunk).unwrap().unwrap();
    assert!(fresh_copy.edit_cells(target_chunk, None).unwrap());
    assert!(fresh_copy.edit_cells(target_chunk, orig_cells.as_ref()).unwrap());
    assert_eq!(fresh_copy.dirty_region_count(), 1);
    assert_eq!(saver.save(&mut fresh_copy).unwrap(), 1);
    let dedup = saver.flush().unwrap();
    assert_eq!(dedup.regions_written - first.regions_written, 0, "reverted region not rewritten");
    assert_eq!(dedup.regions_skipped - first.regions_skipped, 1);
    for &r in &regions {
        assert_eq!(mtime(&region_file(dir.path(), r)), sentinel, "untouched after revert: {r:?}");
    }

    // Edit ONE chunk in region (0, 0, 0) and save again: ONLY r.0.0.0.cavr is rewritten!
    let one_key = ChunkKey::new(0, 0, 0);
    assert_eq!(region_of(one_key).0, ChunkKey::new(0, 0, 0));
    let mut one_cells = world.cells(one_key).unwrap().unwrap().unwrap();
    one_cells.leaves[0].count = one_cells.leaves[0].count.saturating_sub(1).max(1);
    one_cells.palette = vec![0, 1, 2];
    one_cells.leaves[0].material = 2;
    assert!(world.edit_cells(one_key, Some(&one_cells)).unwrap());
    assert_eq!(world.dirty_region_count(), 1);
    assert!(world.is_region_dirty(ChunkKey::new(0, 0, 0)));

    assert_eq!(saver.save(&mut world).unwrap(), 1);
    let after_one = saver.flush().unwrap();
    assert_eq!(after_one.regions_written - dedup.regions_written, 1, "only 1 region written");

    // Verify r.0.0.0.cavr updated, while the other 3 regions were NOT touched (mtime == sentinel).
    assert!(mtime(&region_file(dir.path(), ChunkKey::new(0, 0, 0))) > sentinel);
    for untouched in [ChunkKey::new(-1, -1, 0), ChunkKey::new(-1, 0, 0), ChunkKey::new(0, -1, 0)] {
        let p = region_file(dir.path(), untouched);
        assert_eq!(mtime(&p), sentinel, "unchanged region {untouched:?} must not be rewritten");
        assert_eq!(&std::fs::read(&p).unwrap(), &before_bytes[&untouched]);
    }
    let after_reload = WorldSave::load(dir.path(), &built.grid).unwrap();
    assert_eq!(after_reload.all_chunks().unwrap(), world.all_chunks().unwrap());

    // Failing control arm: with `rewrite_unchanged: true`, the exact same 1-chunk edit rewrites all
    // 4 region files and advances every file's mtime past `sentinel` (failing K7's criterion).
    let ctrl_dir = TempDir::new("dirty-regions-control");
    let mut ctrl_world = reloaded;
    let ctrl_saver = RegionSaver::with_options(
        ctrl_dir.path().to_path_buf(),
        SaverOptions { rewrite_unchanged: true, ..SaverOptions::default() },
    );
    ctrl_saver.save(&mut ctrl_world).unwrap();
    let ctrl_first = ctrl_saver.flush().unwrap();
    assert_eq!(ctrl_first.regions_written, 4);
    for &r in &regions {
        stamp_mtime(&region_file(ctrl_dir.path(), r), sentinel);
    }
    assert!(ctrl_world.edit_cells(one_key, Some(&one_cells)).unwrap());
    assert_eq!(ctrl_saver.save(&mut ctrl_world).unwrap(), 4);
    let ctrl_second = ctrl_saver.flush().unwrap();
    let ctrl_written = ctrl_second.regions_written - ctrl_first.regions_written;
    let ctrl_touched =
        regions.iter().filter(|&&r| mtime(&region_file(ctrl_dir.path(), r)) > sentinel).count();
    assert_eq!(ctrl_written, 4, "control rewrites all 4 regions instead of 1");
    assert_eq!(ctrl_touched, 4, "control touches all 4 region files on disk");
}

#[test]
fn saving_off_the_frame_does_not_block_the_engine_step() {
    let spec = four_region_spec();
    let built = World::new(&spec);

    // 1. Off-frame save: while the background writer is held mid-write at the gate, the main
    //    thread advances 32 Engine::poll + ViewCommand::Orbit + Engine::frame steps freely.
    let async_dir = TempDir::new("non-blocking-async");
    let mut async_world = WorldSave::from_world(&built).unwrap();
    let saver = RegionSaver::new(async_dir.path().to_path_buf());
    let gate = WriteGate::new();
    saver.set_write_gate(Some(Arc::clone(&gate)));

    let mut engine = Engine::new();
    engine.hold_workers(true);
    engine.apply(Command::load(cav_sim::dev::world_box())).unwrap();

    assert_eq!(saver.save(&mut async_world).unwrap(), 4);
    assert!(gate.wait_entered(Duration::from_secs(5)), "background writer entered disk write");
    assert!(saver.is_saving(), "save is actively in flight");

    let mut steps_while_writing = 0usize;
    for step in 0..32 {
        engine
            .apply(Command::View(ViewCommand::Orbit { pane: 0, yaw: f64::from(step), pitch: 20.0 }))
            .unwrap();
        let _ = engine.poll();
        let _ = engine.frame(0).unwrap();
        if saver.is_saving() {
            steps_while_writing += 1;
        }
    }
    assert_eq!(steps_while_writing, 32, "every engine/UI step ran while the save was mid-write");
    gate.release();
    let report = saver.flush().unwrap();
    assert_eq!(report.regions_written, 4);
    assert_eq!(
        WorldSave::load(async_dir.path(), &built.grid).unwrap().all_chunks().unwrap(),
        async_world.all_chunks().unwrap()
    );

    // 2. Failing control arm (`synchronous: true`): the caller thread blocks inside `save()` while
    //    the write is in flight, so zero engine steps can execute before the gate opens.
    let sync_dir = TempDir::new("non-blocking-sync-control");
    let mut sync_world = WorldSave::from_world(&built).unwrap();
    let sync_saver = RegionSaver::with_options(
        sync_dir.path().to_path_buf(),
        SaverOptions { synchronous: true, ..SaverOptions::default() },
    );
    let sync_gate = WriteGate::new();
    sync_saver.set_write_gate(Some(Arc::clone(&sync_gate)));

    let steps_completed = Arc::new(AtomicUsize::new(0));
    let observed_steps = Arc::clone(&steps_completed);
    let releaser_gate = Arc::clone(&sync_gate);
    let observer = std::thread::spawn(move || {
        assert!(releaser_gate.wait_entered(Duration::from_secs(5)));
        // Give the caller a window to advance if it were non-blocking (it cannot: it is blocked).
        std::thread::sleep(Duration::from_millis(25));
        let during_write = observed_steps.load(Ordering::SeqCst);
        releaser_gate.release();
        during_write
    });

    sync_saver.save(&mut sync_world).unwrap();
    for _ in 0..32 {
        let _ = engine.poll();
        steps_completed.fetch_add(1, Ordering::SeqCst);
    }
    let sync_steps_while_writing = observer.join().unwrap();
    assert_eq!(
        sync_steps_while_writing, 0,
        "control: synchronous saving blocks the caller so 0 engine steps run during the write"
    );
    assert_eq!(steps_completed.load(Ordering::SeqCst), 32);
}

#[test]
fn save_queue_coalesces_edits_enforces_its_cap_and_flushes_on_drop() {
    let dir = TempDir::new("queue-cap-and-drop");
    let spec = four_region_spec();
    let built = World::new(&spec);
    let mut world = WorldSave::from_world(&built).unwrap();

    // Plant a stale `.partial` file as if an earlier process crashed mid-write.
    let stale_partial = dir.path().join("r.0.0.0.cavr.partial.99999.1");
    std::fs::write(&stale_partial, b"half-written crash debris").unwrap();

    // Cap big enough for 2 regions, smaller than all 4 regions together.
    let total_bytes = world.bytes();
    let two_region_cap = (total_bytes * 3 / 5).max(256);
    assert!(two_region_cap < total_bytes, "{two_region_cap} vs {total_bytes}");

    let saver = RegionSaver::with_options(
        dir.path().to_path_buf(),
        SaverOptions { queue_cap_bytes: two_region_cap, ..SaverOptions::default() },
    );
    let gate = WriteGate::new();
    saver.set_write_gate(Some(Arc::clone(&gate)));

    // First region save enters the worker and pauses on `gate`, freeing the pending queue.
    let mut one_region = WorldSave::new(built.grid);
    let key = ChunkKey::new(0, 0, 0);
    let mut cells = world.cells(key).unwrap().unwrap().unwrap();
    one_region.edit_cells(key, Some(&cells)).unwrap();
    assert_eq!(saver.save(&mut one_region).unwrap(), 1);
    assert!(gate.wait_entered(Duration::from_secs(5)));

    // While the worker is busy, 25 repeated edits to the SAME region coalesce in place under the cap!
    for i in 0..25u8 {
        cells.leaves[0].count = 1 + (i % 7);
        one_region.edit_cells(key, Some(&cells)).unwrap();
        assert_eq!(saver.save(&mut one_region).unwrap(), 1);
        assert!(saver.queued_bytes() <= two_region_cap);
    }
    let single_queued = saver.queued_bytes();
    assert!(single_queued > 0 && single_queued <= two_region_cap);

    // Control for the cap: trying to queue all 4 distinct regions at once while the worker is held
    // hits `two_region_cap`, refuses to exceed it, and keeps the unqueued regions marked dirty!
    assert!(saver.save(&mut world).is_err(), "exceeding queue_cap_bytes is refused");
    assert!(saver.queued_bytes() <= two_region_cap, "queue never exceeds its byte cap");
    assert!(world.dirty_region_count() >= 1, "unqueued regions remain marked dirty");

    // Release and queue the rest after flushing; then drop `saver` WITHOUT calling `flush()` on the
    // final edit to verify `Drop` drains and joins cleanly.
    gate.release();
    saver.flush().unwrap();
    while world.dirty_region_count() > 0 {
        let before_dirty = world.dirty_region_count();
        let _ = saver.save(&mut world);
        assert!(saver.queued_bytes() <= two_region_cap);
        assert!(world.dirty_region_count() < before_dirty, "each cycle drains within the cap");
        saver.flush().unwrap();
    }
    cells.leaves[0].count = 5;
    world.edit_cells(key, Some(&cells)).unwrap();
    assert_eq!(saver.save(&mut world).unwrap(), 1);
    drop(saver); // Drop joins the worker after writing the final edit and sweeping partials!

    assert!(!stale_partial.exists(), "stale .partial crash file was cleaned up");
    let loaded = WorldSave::load(dir.path(), &built.grid).unwrap();
    assert_eq!(loaded.all_chunks().unwrap(), world.all_chunks().unwrap());
    assert_eq!(loaded.cells(key).unwrap().unwrap().unwrap().leaves[0].count, 5);
}

#[test]
fn updating_from_an_edited_spec_and_streaming_cache_skip_unchanged_regions() {
    // Part A: `WorldSave::update_from_spec` re-voxelises only changed chunks and rewrites 1 region.
    let dir = TempDir::new("spec-edit-and-cache");
    let save_dir = dir.path().join("world-save");
    let mut spec = four_region_spec();
    let before_keys = WorldKeys::of(&spec);
    let mut save = WorldSave::from_world(&World::new(&spec)).unwrap();
    let saver = RegionSaver::new(save_dir.clone());
    saver.save(&mut save).unwrap();
    let first = saver.flush().unwrap();
    assert_eq!(first.regions_written, 4);

    let sentinel = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    for r in save.region_keys() {
        stamp_mtime(&region_file(&save_dir, r), sentinel);
    }

    // Move only "east tower" (in region (0, 0, 0)) by 0.5 m along x.
    if let PieceKind::Box { centre, .. } = &mut spec.pieces[1].kind {
        centre[0] += 0.5;
    }
    let remade = save.update_from_spec(&before_keys, &spec).unwrap();
    assert!((1..=8).contains(&remade), "only chunks around east tower remade: {remade}");
    assert_eq!(save.dirty_region_count(), 1);
    assert!(save.is_region_dirty(ChunkKey::new(0, 0, 0)));
    saver.save(&mut save).unwrap();
    let second = saver.flush().unwrap();
    assert_eq!(second.regions_written - first.regions_written, 1);
    for untouched in [ChunkKey::new(-1, -1, 0), ChunkKey::new(-1, 0, 0), ChunkKey::new(0, -1, 0)] {
        assert_eq!(mtime(&region_file(&save_dir, untouched)), sentinel);
    }
    let expected = WorldSave::from_world(&World::new(&spec)).unwrap();
    assert_eq!(
        WorldSave::load(&save_dir, save.grid()).unwrap().all_chunks().unwrap(),
        expected.all_chunks().unwrap()
    );

    // Part B: Engine's streaming `Cache` writes compressed v3 regions behind the frame and reloads
    // bit for bit with 0 regions rewritten when warm.
    let cache_dir = dir.path().join("stream-cache");
    let mut cold = Engine::new();
    cold.hold_workers(true);
    cold.set_world_cache(Some(cache_dir.clone()));
    cold.apply(Command::load(cav_sim::dev::world_box())).unwrap();
    assert!(cold.settle_world(Duration::from_secs(30)));
    let cold_made = cold.streaming().made;
    assert!(cold_made > 0);
    let cold_report = cold.flush_world_cache();
    assert!(cold_report.regions_written >= 1);
    let cold_chunks: BTreeMap<ChunkKey, ChunkCells> =
        cold.streaming().frame().unwrap().chunks.iter().map(|(&k, c)| (k, (**c).clone())).collect();
    assert!(!cold_chunks.is_empty());

    // Warm engine over the same cache folder: 0 chunks voxelised, 0 regions rewritten, identical cells!
    let mut warm = Engine::new();
    warm.hold_workers(true);
    warm.set_world_cache(Some(cache_dir));
    warm.apply(Command::load(cav_sim::dev::world_box())).unwrap();
    assert!(warm.settle_world(Duration::from_secs(30)));
    let warm_report = warm.flush_world_cache();
    assert_eq!(warm_report.regions_written, 0, "warm cache rewrites no region");
    assert!(warm.streaming().cached > 0, "chunks came from the compressed region cache");
    let warm_chunks: BTreeMap<ChunkKey, ChunkCells> =
        warm.streaming().frame().unwrap().chunks.iter().map(|(&k, c)| (k, (**c).clone())).collect();
    assert_eq!(warm_chunks, cold_chunks);
}
