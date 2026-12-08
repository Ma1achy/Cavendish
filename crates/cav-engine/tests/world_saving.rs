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

use cav_core::voxel::packed;
use cav_core::voxel::region::{
    HEADER_BYTES, MANIFEST_VERSION, MAX_REGION_KEY, Manifest, Region, VERSION, region_hash, region_of,
    slot_position,
};
use cav_core::voxel::world::{ChunkCells, ChunkKey, MAX_KEY};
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
        friction: None,
        restitution: None,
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
        glow: None,
            colour_rule: None,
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
        hills_frame: [0.0; 2],
        recipe: None,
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

#[test]
fn load_cap_empty_world_save_as_retry_and_out_of_range_keys() {
    let dir = TempDir::new("load-cap-save-as-retry");
    let spec = four_region_spec();
    let built = World::new(&spec);
    let mut world = WorldSave::from_world(&built).unwrap();
    let total_bytes = world.bytes();
    assert!(total_bytes > 40);

    let main_dir = dir.path().join("main-save");
    let saver = RegionSaver::new(main_dir.clone());
    assert_eq!(saver.save(&mut world).unwrap(), 4);
    saver.flush().unwrap();

    // 1. Review I1: `load_with_cap` accumulates bytes across all regions and refuses before
    //    exceeding `cap` (never silently dropping overflow chunks), while exact `total_bytes`
    //    loads every chunk cleanly.
    let tight_cap = total_bytes * 3 / 4;
    let err = WorldSave::load_with_cap(&main_dir, &built.grid, tight_cap).unwrap_err();
    assert!(err.contains("cap"), "tight cap must fail instead of truncating: {err}");
    let exact = WorldSave::load_with_cap(&main_dir, &built.grid, total_bytes).unwrap();
    assert_eq!(exact.bytes(), total_bytes);
    assert_eq!(exact.region_count(), 4);
    assert_eq!(exact.all_chunks().unwrap(), world.all_chunks().unwrap());

    // 2. Review I2 (empty world): saving a 0-region `WorldSave` writes an empty `manifest.cavr`
    //    and round-trips through `WorldSave::load` in both async and sync modes.
    for (sub, sync) in [("empty-async", false), ("empty-sync", true)] {
        let empty_dir = dir.path().join(sub);
        let mut empty = WorldSave::new(built.grid);
        let empty_saver = RegionSaver::with_options(
            empty_dir.clone(),
            SaverOptions { synchronous: sync, ..SaverOptions::default() },
        );
        assert_eq!(empty_saver.save(&mut empty).unwrap(), 0);
        let r1 = empty_saver.flush().unwrap();
        assert!(r1.bytes_written > 0, "empty manifest written on first save ({sub})");
        let loaded_empty = WorldSave::load(&empty_dir, &built.grid).unwrap();
        assert_eq!(loaded_empty.region_count(), 0);
        assert_eq!(loaded_empty.bytes(), 0);
        // Re-saving an already-synced empty world writes 0 additional bytes.
        assert_eq!(empty_saver.save(&mut empty).unwrap(), 0);
        let r2 = empty_saver.flush().unwrap();
        assert_eq!(r2.bytes_written, r1.bytes_written);
    }

    // 3. Review I2 (Save-As): reload (`dirty == false` on all 4 regions), edit 1 chunk (`1` dirty
    //    region + `3` clean regions), and save to a fresh `save_as_dir` — all 4 regions must be
    //    written so `save_as_dir` is a complete save!
    let mut reloaded = WorldSave::load(&main_dir, &built.grid).unwrap();
    assert_eq!(reloaded.dirty_region_count(), 0);
    let one_key = ChunkKey::new(0, 0, 0);
    let mut c0 = reloaded.cells(one_key).unwrap().unwrap().unwrap();
    c0.leaves[0].count = c0.leaves[0].count.saturating_sub(1).max(1);
    c0.palette = vec![0, 1, 2];
    c0.leaves[0].material = 2;
    assert!(reloaded.edit_cells(one_key, Some(&c0)).unwrap());
    assert_eq!(reloaded.dirty_region_count(), 1);

    let save_as_dir = dir.path().join("save-as-copy");
    let save_as = RegionSaver::new(save_as_dir.clone());
    assert_eq!(save_as.save(&mut reloaded).unwrap(), 4, "Save-As queues all 4 regions into new folder");
    let save_as_report = save_as.flush().unwrap();
    assert_eq!(save_as_report.regions_written, 4);
    let save_as_loaded = WorldSave::load(&save_as_dir, &built.grid).unwrap();
    assert_eq!(save_as_loaded.region_count(), 4);
    assert_eq!(save_as_loaded.all_chunks().unwrap(), reloaded.all_chunks().unwrap());

    // Reopening a new `RegionSaver` over `save_as_dir` seeds its on-disk manifest hashes and
    // submits 0 regions when nothing changed!
    let reopened = RegionSaver::new(save_as_dir);
    assert_eq!(reopened.save(&mut reloaded).unwrap(), 0);
    assert_eq!(reopened.flush().unwrap().regions_written, 0);

    // 4. Review I2 (failed-write retry): placing a regular file at `blocker` makes directory
    //    creation inside `blocker` fail; sync mode keeps `dirty == true`, and retrying onto a
    //    valid directory writes all 4 regions in both sync and async modes.
    let blocker = dir.path().join("not-a-directory");
    std::fs::write(&blocker, b"file blocking create_dir_all").unwrap();

    let mut sync_w = WorldSave::from_world(&built).unwrap();
    let bad_sync = RegionSaver::with_options(
        blocker.clone(),
        SaverOptions { synchronous: true, ..SaverOptions::default() },
    );
    assert!(bad_sync.save(&mut sync_w).is_err());
    assert_eq!(sync_w.dirty_region_count(), 4, "sync write failure must not clear dirty flags");
    let retry_sync_dir = dir.path().join("retry-sync");
    let good_sync = RegionSaver::with_options(
        retry_sync_dir.clone(),
        SaverOptions { synchronous: true, ..SaverOptions::default() },
    );
    assert_eq!(good_sync.save(&mut sync_w).unwrap(), 4);
    assert_eq!(WorldSave::load(&retry_sync_dir, &built.grid).unwrap().region_count(), 4);

    let mut async_w = WorldSave::from_world(&built).unwrap();
    let bad_async = RegionSaver::new(blocker);
    let _ = bad_async.save(&mut async_w);
    assert!(bad_async.flush().is_err());
    let retry_async_dir = dir.path().join("retry-async");
    let good_async = RegionSaver::new(retry_async_dir.clone());
    assert_eq!(good_async.save(&mut async_w).unwrap(), 4, "fresh saver retries all unwritten regions");
    good_async.flush().unwrap();
    assert_eq!(
        WorldSave::load(&retry_async_dir, &built.grid).unwrap().all_chunks().unwrap(),
        async_w.all_chunks().unwrap()
    );

    // 5. Review I5 (`WorldSave::load` refuses crafted out-of-range region and slot keys):
    //    (a) manifest with `region = (MAX_KEY, 0, 0)` (> `MAX_REGION_KEY`),
    //    (b) manifest with `region = (MAX_REGION_KEY, 0, 0)` and `.cavr` slot 1 (`x = MAX_KEY + 1`).
    let oob_manifest_dir = dir.path().join("oob-manifest");
    std::fs::create_dir_all(&oob_manifest_dir).unwrap();
    let mut raw_man = Vec::new();
    raw_man.extend(b"CAVM");
    raw_man.extend(MANIFEST_VERSION.to_le_bytes());
    raw_man.extend([built.grid.supersample, 0, 0, 0]);
    raw_man.extend(1u32.to_le_bytes());
    for c in [MAX_KEY, 0, 0] {
        raw_man.extend(c.to_le_bytes());
    }
    raw_man.extend(0x1234u64.to_le_bytes());
    std::fs::write(oob_manifest_dir.join("manifest.cavr"), &raw_man).unwrap();
    assert!(WorldSave::load(&oob_manifest_dir, &built.grid).is_err());

    let oob_slot_dir = dir.path().join("oob-slot");
    std::fs::create_dir_all(&oob_slot_dir).unwrap();
    let edge_reg = ChunkKey::new(MAX_REGION_KEY, 0, 0);
    let mut slots_arr: [Option<Vec<u8>>; 512] = std::array::from_fn(|_| None);
    let dummy_rec = packed::encode_chunk(ChunkKey::new(MAX_KEY, 0, 0), built.grid.supersample, None).unwrap();
    slots_arr[1] = Some(dummy_rec.clone());
    let edge_hash = region_hash(edge_reg, &slots_arr);
    let mut m = Manifest::new(built.grid.supersample);
    m.regions.insert(edge_reg, edge_hash);
    std::fs::write(oob_slot_dir.join("manifest.cavr"), m.encode().unwrap()).unwrap();
    // Hand-craft a raw v3 `.cavr` header with slot 1 pointing at `dummy_rec`.
    let mut raw_reg = Region::new(edge_hash, edge_reg).bytes;
    let at = slot_position(1) as usize;
    raw_reg[at..at + 4].copy_from_slice(&(HEADER_BYTES as u32).to_le_bytes());
    raw_reg[at + 4..at + 8].copy_from_slice(&(dummy_rec.len() as u32).to_le_bytes());
    raw_reg.extend(&dummy_rec);
    std::fs::write(region_file(&oob_slot_dir, edge_reg), &raw_reg).unwrap();
    assert!(WorldSave::load(&oob_slot_dir, &built.grid).is_err(), "slot 1 at +MAX_REGION_KEY > MAX_KEY");
}

#[test]
fn vacated_chunks_sparse_far_pieces_and_engine_drop_flush() {
    let dir = TempDir::new("vacated-sparse-and-drop");

    // 1. Review I3 + I2 pruning: add an elevated "sky tower" at z = 72 m (chunk z = 9, inside
    //    region `(0, 0, 1)`, completely outside "ground"'s chunks in `z = 0`). Moving it to
    //    region `(1, 0, 1)` and then deleting it must clear vacated slots to `None` (matching
    //    `WorldSave::from_world` bit for bit) and prune vacated `.cavr` files and manifest entries!
    let mut spec = four_region_spec();
    spec.pieces.push(PieceSpec {
        label: "sky tower".into(),
        material: 1,
        kind: PieceKind::Box { centre: [4.0, 4.0, 75.0], size: [3.0, 3.0, 4.0] },
    });
    let save_dir = dir.path().join("vacated-save");
    let keys_0 = WorldKeys::of(&spec);
    let mut save = WorldSave::from_world(&World::new(&spec)).unwrap();
    assert!(save.region_keys().contains(&ChunkKey::new(0, 0, 1)));

    let saver = RegionSaver::new(save_dir.clone());
    assert_eq!(saver.save(&mut save).unwrap(), 5);
    saver.flush().unwrap();
    assert!(region_file(&save_dir, ChunkKey::new(0, 0, 1)).is_file());

    let sentinel = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    for r in
        [ChunkKey::new(-1, -1, 0), ChunkKey::new(-1, 0, 0), ChunkKey::new(0, -1, 0), ChunkKey::new(0, 0, 0)]
    {
        stamp_mtime(&region_file(&save_dir, r), sentinel);
    }

    // Move "sky tower" to x = 76 m (region `(1, 0, 1)`), vacating region `(0, 0, 1)`.
    if let PieceKind::Box { centre, .. } = &mut spec.pieces.last_mut().unwrap().kind {
        centre[0] = 76.0;
    }
    let keys_1 = WorldKeys::of(&spec);
    save.update_from_spec(&keys_0, &spec).unwrap();
    let fresh_1 = WorldSave::from_world(&World::new(&spec)).unwrap();
    assert_eq!(save.region_keys(), fresh_1.region_keys(), "vacated region dropped in memory");
    assert_eq!(save.all_chunks().unwrap(), fresh_1.all_chunks().unwrap());
    for r in save.region_keys() {
        assert_eq!(save.hash_of_region(r), fresh_1.hash_of_region(r), "hash matches at {r:?}");
    }

    assert_eq!(saver.save(&mut save).unwrap(), 1);
    saver.flush().unwrap();
    assert!(!region_file(&save_dir, ChunkKey::new(0, 0, 1)).exists(), "vacated region removed from disk");
    assert!(region_file(&save_dir, ChunkKey::new(1, 0, 1)).is_file());
    for untouched in
        [ChunkKey::new(-1, -1, 0), ChunkKey::new(-1, 0, 0), ChunkKey::new(0, -1, 0), ChunkKey::new(0, 0, 0)]
    {
        assert_eq!(mtime(&region_file(&save_dir, untouched)), sentinel);
    }
    let on_disk_1 = Manifest::decode(&std::fs::read(save_dir.join("manifest.cavr")).unwrap()).unwrap();
    assert!(!on_disk_1.regions.contains_key(&ChunkKey::new(0, 0, 1)), "pruned from manifest.cavr");
    assert_eq!(
        WorldSave::load(&save_dir, save.grid()).unwrap().all_chunks().unwrap(),
        fresh_1.all_chunks().unwrap()
    );

    // Delete "sky tower" altogether: `saver.save` returns 0 new regions and prunes `(1, 0, 1)`.
    spec.pieces.pop();
    save.update_from_spec(&keys_1, &spec).unwrap();
    let fresh_2 = WorldSave::from_world(&World::new(&spec)).unwrap();
    assert_eq!(save.region_keys(), fresh_2.region_keys());
    assert_eq!(save.all_chunks().unwrap(), fresh_2.all_chunks().unwrap());
    assert_eq!(saver.save(&mut save).unwrap(), 0);
    saver.flush().unwrap();
    assert!(!region_file(&save_dir, ChunkKey::new(1, 0, 1)).exists());
    assert_eq!(
        WorldSave::load(&save_dir, save.grid()).unwrap().all_chunks().unwrap(),
        fresh_2.all_chunks().unwrap()
    );

    // 2. Review I3 sparse octree discovery: two small boxes separated by 10^6 m (bounding volume
    //    ~10^15 chunks!) are discovered sparsely in milliseconds without iterating empty space.
    let mut far_spec = WorldSpec {
        pitch: 0.25,
        supersample: 1,
        origin: [0.0, 0.0, 0.0],
        materials: vec![mat("rock", 2600.0, "#777777")],
        pieces: vec![
            PieceSpec {
                label: "west".into(),
                material: 0,
                kind: PieceKind::Box { centre: [-500_004.0, 4.0, 2.0], size: [2.0, 2.0, 2.0] },
            },
            PieceSpec {
                label: "east".into(),
                material: 0,
                kind: PieceKind::Box { centre: [500_004.0, 4.0, 2.0], size: [2.0, 2.0, 2.0] },
            },
        ],
        stream: Default::default(),
        read: Default::default(),
        lod: Default::default(),
        base: Default::default(),
        hills_frame: [0.0; 2],
        recipe: None,
    };
    let far_before = WorldKeys::of(&far_spec);
    let mut far_save = WorldSave::from_world(&World::new(&far_spec)).unwrap();
    assert_eq!(far_save.region_count(), 2);
    if let PieceKind::Box { centre, .. } = &mut far_spec.pieces[1].kind {
        centre[0] += 1.0;
    }
    far_save.update_from_spec(&far_before, &far_spec).unwrap();
    assert_eq!(
        far_save.all_chunks().unwrap(),
        WorldSave::from_world(&World::new(&far_spec)).unwrap().all_chunks().unwrap()
    );

    // 3. Review I4.1: dropping `Engine` WITHOUT calling `flush_world_cache()` joins `Maker`
    //    threads first and then runs `Cache::drop`, flushing all compressed region files cleanly.
    let drop_cache_dir = dir.path().join("engine-drop-cache");
    let expected_chunks: BTreeMap<ChunkKey, ChunkCells> = {
        let mut engine = Engine::new();
        engine.hold_workers(true);
        engine.set_world_cache(Some(drop_cache_dir.clone()));
        engine.apply(Command::load(cav_sim::dev::world_box())).unwrap();
        assert!(engine.settle_world(Duration::from_secs(30)));
        engine.streaming().frame().unwrap().chunks.iter().map(|(&k, c)| (k, (**c).clone())).collect()
        // `engine` drops here without `flush_world_cache()`!
    };
    assert!(!expected_chunks.is_empty());

    let mut warm = Engine::new();
    warm.hold_workers(true);
    warm.set_world_cache(Some(drop_cache_dir));
    warm.apply(Command::load(cav_sim::dev::world_box())).unwrap();
    assert!(warm.settle_world(Duration::from_secs(30)));
    assert_eq!(warm.flush_world_cache().regions_written, 0, "Engine::drop already flushed all regions");
    assert!(warm.streaming().cached > 0);
    let warm_chunks: BTreeMap<ChunkKey, ChunkCells> =
        warm.streaming().frame().unwrap().chunks.iter().map(|(&k, c)| (k, (**c).clone())).collect();
    assert_eq!(warm_chunks, expected_chunks);
}
