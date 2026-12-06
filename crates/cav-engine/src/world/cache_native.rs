//! Region files and background off-frame saving, natively (`S25`, `TASK-S25-14`, row `K7`).
//!
//! Two consumers share one compressed region format (`cav_core::voxel::region` version 3, each
//! slot sealed by [`crate::sealed`]) and one atomic write-behind discipline:
//!
//! 1. **[`Cache`]**: streaming's on-disk chunk cache under
//!    `<folder>/v<format>-x<voxeliser>/<world hash>/r.<x>.<y>.<z>.cavr`. [`Cache::store`] packs a
//!    chunk's columns in memory (so [`Cache::load`] sees it at once) and hands the region's slots
//!    to a dedicated background thread (`cav-cache-save`), coalescing multiple chunks of one
//!    region into a single deflated, atomic `.partial` + `rename` write. An unchanged slot or
//!    region is never rewritten. Format-1 (S5) and format-2 (`TASK-S24-02`) files are converted to
//!    format 3 on first use and left untouched at their old paths.
//! 2. **[`RegionSaver`] + [`WorldSave`]**: saving and reloading an edited world's regions under a
//!    folder (`manifest.cavr` + `r.<x>.<y>.<z>.cavr`) behind the frame (`cav-world-save`). Each
//!    saver tracks the region hashes confirmed on disk in its own folder, queues dirty or missing
//!    regions under [`MAX_SAVE_QUEUE_BYTES`], prunes vacated regions, and compares each region's
//!    canonical [`region_hash`] against `manifest.cavr` so an unchanged region file is never
//!    touched or rewritten. [`RegionSaver::flush`] and `Drop` drain and join cleanly.
//!
//! In a browser page (`cache_web.rs`) there is no file system or background thread; `WorldSave`
//! itself lives in `world/save.rs` and compiles identically on both targets.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use cav_core::voxel::packed;
use cav_core::voxel::region::{
    MANIFEST_HEADER_BYTES, MAX_MANIFEST_REGIONS, MAX_REGION_BYTES, Manifest, Region, SLOTS, VERSION,
    checked_chunk_of_slot, convert_v1, convert_v2, region_hash, region_of,
};
use cav_core::voxel::world::{ChunkCells, ChunkKey, VOXELISER_VERSION, WorldGrid};

use super::save::{MAX_WORLD_SAVE_BYTES, RegionSlots, WorldSave};
use crate::sealed;

/// The most bytes of pending region snapshots a [`RegionSaver`] or [`Cache`] queues behind the
/// frame at once (64 MiB). Updates to a region already queued replace its snapshot in place.
pub const MAX_SAVE_QUEUE_BYTES: usize = 64 << 20;

/// The most region tables held in [`Cache`]'s memory at once.
const MAX_CACHED_REGIONS: usize = 256;

/// The most unreadable foreign region files remembered at once before re-checking.
const MAX_PASSED_OVER: usize = 4096;

/// Cumulative counts of region writes performed by a [`RegionSaver`] or [`Cache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaveReport {
    /// Region files created or rewritten on disk.
    pub regions_written: u64,
    /// Candidate regions skipped because their canonical hash matched what was already on disk.
    pub regions_skipped: u64,
    /// Total bytes written across region files and manifests.
    pub bytes_written: u64,
}

/// Configuration of a [`RegionSaver`]; the default is production off-frame saving with dirty and
/// manifest skipping enabled. The boolean overrides exist solely as failing-control arms for `K7`'s
/// tests and must never be enabled by application code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaverOptions {
    /// Control arm for `K7`: ignore dirty flags and manifest hashes and rewrite every region file.
    pub rewrite_unchanged: bool,
    /// Control arm for `K7`: write on the caller's thread instead of the background thread.
    pub synchronous: bool,
    /// Queue byte cap (`0` selects [`MAX_SAVE_QUEUE_BYTES`]; clamped to at most
    /// [`MAX_SAVE_QUEUE_BYTES`]).
    pub queue_cap_bytes: usize,
}

impl SaverOptions {
    fn cap(&self) -> usize {
        if self.queue_cap_bytes == 0 {
            MAX_SAVE_QUEUE_BYTES
        } else {
            self.queue_cap_bytes.min(MAX_SAVE_QUEUE_BYTES)
        }
    }
}

/// Deterministic synchronisation gate for tests that verify off-frame saving does not block the
/// engine/UI step while a region write is mid-flight (and that synchronous saving does).
#[derive(Debug, Default)]
pub struct WriteGate {
    state: Mutex<GateState>,
    on_enter: Condvar,
    on_release: Condvar,
}

#[derive(Debug)]
struct GateState {
    entered: usize,
    held: bool,
}

impl Default for GateState {
    fn default() -> Self {
        Self { entered: 0, held: true }
    }
}

impl WriteGate {
    /// A closed gate: the first write that reaches it pauses until [`Self::release`] is called.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// How many region writes have reached the gate.
    #[must_use]
    pub fn entered(&self) -> usize {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).entered
    }

    /// Waits (up to `timeout`) until at least one region write has entered the gate.
    #[must_use]
    pub fn wait_entered(&self, timeout: Duration) -> bool {
        let guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let (guard, _) = self
            .on_enter
            .wait_timeout_while(guard, timeout, |s| s.entered == 0)
            .unwrap_or_else(PoisonError::into_inner);
        guard.entered > 0
    }

    /// Opens the gate so paused and subsequent writes proceed.
    pub fn release(&self) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        guard.held = false;
        self.on_release.notify_all();
    }

    fn enter(&self) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        guard.entered += 1;
        self.on_enter.notify_all();
        guard = self.on_release.wait_while(guard, |s| s.held).unwrap_or_else(PoisonError::into_inner);
        drop(guard);
    }
}

/// Writes `bytes` to a unique `.partial.<pid>.<seq>` sibling of `path`, syncs it to disk, closes
/// the handle and renames it atomically onto `path` (with a bounded retry on transient
/// `PermissionDenied`, e.g. real-time scanner or indexer handle contention on Windows). Any
/// failure removes the `.partial` file and leaves any previous file at `path` untouched.
fn atomic_write(path: &Path, bytes: &[u8], io_lock: Option<&Mutex<()>>) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    static NEXT_PARTIAL: AtomicU64 = AtomicU64::new(1);
    let seq = NEXT_PARTIAL.fetch_add(1, Ordering::Relaxed);
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("region.cavr");
    let partial = path.with_file_name(format!("{name}.partial.{}.{seq}", std::process::id()));
    let wrote =
        { std::fs::File::create(&partial).and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all())) };
    if let Err(err) = wrote {
        let _ = std::fs::remove_file(&partial);
        return Err(err);
    }
    let _guard = io_lock.map(|m| m.lock().unwrap_or_else(PoisonError::into_inner));
    let mut delay_ms = 2u64;
    for attempt in 0..5u8 {
        match std::fs::rename(&partial, path) {
            Ok(()) => return Ok(()),
            Err(err) if attempt < 4 && err.kind() == std::io::ErrorKind::PermissionDenied => {
                std::thread::sleep(Duration::from_millis(delay_ms));
                delay_ms *= 2;
            }
            Err(err) => {
                let _ = std::fs::remove_file(&partial);
                return Err(err);
            }
        }
    }
    let _ = std::fs::remove_file(&partial);
    Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "rename remained locked after retries"))
}

/// Removes any leftover `.partial` files in `folder` left behind if an earlier process was killed
/// mid-write.
fn sweep_stale_partials(folder: &Path) {
    let Ok(entries) = std::fs::read_dir(folder) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let text = name.to_string_lossy();
        if text.contains(".cavr.partial") {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn saved_region_path(folder: &Path, region: ChunkKey) -> PathBuf {
    folder.join(format!("r.{}.{}.{}.cavr", region.x, region.y, region.z))
}

fn manifest_path(folder: &Path) -> PathBuf {
    folder.join("manifest.cavr")
}

// ---------------------------------------------------------------------------------------------
// Off-frame world region saver (`RegionSaver` + `load_world_save`)

struct PendingSaveRegion {
    slots: Box<[Option<Arc<[u8]>>; SLOTS]>,
    hash: u64,
    bytes: usize,
}

struct SaverQueue {
    supersample: Option<u8>,
    saved_hashes: BTreeMap<ChunkKey, u64>,
    in_flight_hashes: BTreeMap<ChunkKey, u64>,
    manifest_written: bool,
    pending: BTreeMap<ChunkKey, PendingSaveRegion>,
    pending_remove: BTreeSet<ChunkKey>,
    sync_manifest: bool,
    bytes: usize,
    writing: bool,
    closed: bool,
    report: SaveReport,
    error: Option<String>,
    gate: Option<Arc<WriteGate>>,
}

struct SaverShared {
    folder: PathBuf,
    options: SaverOptions,
    queue: Mutex<SaverQueue>,
    wake_worker: Condvar,
    wake_flush: Condvar,
    /// Serialises synchronous control writes with any worker activity on the same folder.
    writer_lock: Mutex<Option<Manifest>>,
}

fn seed_saver_manifest(folder: &Path) -> (Option<u8>, BTreeMap<ChunkKey, u64>, bool) {
    let path = manifest_path(folder);
    if !path.is_file() {
        return (None, BTreeMap::new(), false);
    }
    let max_len = (MANIFEST_HEADER_BYTES + MAX_MANIFEST_REGIONS * 32) as u64;
    let Ok(meta) = std::fs::metadata(&path) else { return (None, BTreeMap::new(), false) };
    if meta.len() > max_len {
        return (None, BTreeMap::new(), false);
    }
    let Ok(bytes) = std::fs::read(&path) else { return (None, BTreeMap::new(), false) };
    let Ok(manifest) = Manifest::decode(&bytes) else { return (None, BTreeMap::new(), false) };
    if manifest.regions.keys().all(|&rk| saved_region_path(folder, rk).is_file()) {
        (Some(manifest.supersample), manifest.regions, true)
    } else {
        (Some(manifest.supersample), BTreeMap::new(), false)
    }
}

/// Writes and updates a [`WorldSave`]'s compressed region files (`r.<x>.<y>.<z>.cavr` and
/// `manifest.cavr`) under a folder on a background thread, leaving unchanged regions untouched.
pub struct RegionSaver {
    shared: Arc<SaverShared>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for RegionSaver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegionSaver")
            .field("folder", &self.shared.folder)
            .field("queued_bytes", &self.queued_bytes())
            .field("report", &self.report())
            .finish_non_exhaustive()
    }
}

impl RegionSaver {
    /// A background region saver writing into `folder`.
    #[must_use]
    pub fn new(folder: PathBuf) -> Self {
        Self::with_options(folder, SaverOptions::default())
    }

    /// A region saver with explicit [`SaverOptions`] (for tests of the queue cap and control arms).
    #[must_use]
    pub fn with_options(folder: PathBuf, options: SaverOptions) -> Self {
        let (supersample, saved_hashes, manifest_written) = seed_saver_manifest(&folder);
        let shared = Arc::new(SaverShared {
            folder,
            options,
            queue: Mutex::new(SaverQueue {
                supersample,
                saved_hashes,
                in_flight_hashes: BTreeMap::new(),
                manifest_written,
                pending: BTreeMap::new(),
                pending_remove: BTreeSet::new(),
                sync_manifest: false,
                bytes: 0,
                writing: false,
                closed: false,
                report: SaveReport::default(),
                error: None,
                gate: None,
            }),
            wake_worker: Condvar::new(),
            wake_flush: Condvar::new(),
            writer_lock: Mutex::new(None),
        });
        let worker = if options.synchronous {
            None
        } else {
            let worker_shared = Arc::clone(&shared);
            std::thread::Builder::new()
                .name("cav-world-save".into())
                .spawn(move || saver_loop(&worker_shared))
                .ok()
        };
        Self { shared, worker }
    }

    /// Installs or clears a [`WriteGate`] for deterministic non-blocking tests.
    pub fn set_write_gate(&self, gate: Option<Arc<WriteGate>>) {
        self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner).gate = gate;
    }

    /// Submits `world`'s dirty or not-yet-saved regions (or all regions when `rewrite_unchanged`
    /// is set) and any vacated-region removals for writing, clearing `dirty` only on regions
    /// accepted into the bounded queue (or written on the synchronous control path). Returns how
    /// many regions were submitted.
    ///
    /// Off the frame (the default), this copies only `Arc` slice handles under a short mutex lock
    /// and returns without touching the file system.
    ///
    /// # Errors
    /// When a previous background write failed, `world`'s `supersample` conflicts with the
    /// saver's, or queuing another region would pass the queue's byte cap.
    pub fn save(&self, world: &mut WorldSave) -> Result<usize, String> {
        let k = world.grid().supersample;
        let cap = self.shared.options.cap();
        let rewrite_all = self.shared.options.rewrite_unchanged;
        let sync_mode = self.shared.options.synchronous || self.worker.is_none();

        let (batch, removals, force_manifest, hit_cap) = {
            let mut q = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(err) = &q.error {
                return Err(err.clone());
            }
            if let Some(prev) = q.supersample
                && prev != k
            {
                return Err(format!("world save: supersample {k} differs from the folder's {prev}"));
            }
            q.supersample = Some(k);

            // Drop any queued snapshots of regions that have since been vacated in `world`.
            let stale_queued: Vec<ChunkKey> =
                q.pending.keys().copied().filter(|rk| !world.regions.contains_key(rk)).collect();
            for rk in stale_queued {
                if let Some(removed) = q.pending.remove(&rk) {
                    q.bytes -= removed.bytes;
                }
            }

            let to_remove: BTreeSet<ChunkKey> = q
                .saved_hashes
                .keys()
                .chain(q.in_flight_hashes.keys())
                .copied()
                .filter(|rk| !world.regions.contains_key(rk))
                .collect();
            let need_empty_manifest = !q.manifest_written && world.regions.is_empty();

            let keys: Vec<ChunkKey> = world
                .regions
                .iter()
                .filter(|&(key, r)| {
                    if rewrite_all || r.dirty {
                        return true;
                    }
                    let effective = q.pending.get(key).map(|p| p.hash).or_else(|| {
                        q.in_flight_hashes.get(key).copied().or_else(|| {
                            if q.pending_remove.contains(key) || to_remove.contains(key) {
                                None
                            } else {
                                q.saved_hashes.get(key).copied()
                            }
                        })
                    });
                    effective != Some(r.hash)
                })
                .map(|(&key, _)| key)
                .collect();

            if !sync_mode {
                if !to_remove.is_empty() || need_empty_manifest {
                    q.pending_remove.extend(to_remove);
                    q.sync_manifest = true;
                }
                world.vacated_dirty.clear();

                let mut accepted = 0usize;
                for key in keys {
                    let Some(region_data) = world.regions.get_mut(&key) else { continue };
                    let region_bytes = region_data.bytes.max(1);
                    let old_queued = q.pending.get(&key).map_or(0, |p| p.bytes);
                    let next_bytes = q.bytes - old_queued + region_bytes;
                    if next_bytes > cap {
                        if accepted > 0 || q.sync_manifest || !q.pending_remove.is_empty() {
                            self.shared.wake_worker.notify_one();
                        }
                        return Err(format!(
                            "world save queue reached its {cap} byte cap ({accepted} region(s) queued; flush before queuing more)"
                        ));
                    }
                    let snapshot = PendingSaveRegion {
                        slots: region_data.slots.clone(),
                        hash: region_data.hash,
                        bytes: region_bytes,
                    };
                    q.pending_remove.remove(&key);
                    q.pending.insert(key, snapshot);
                    q.bytes = next_bytes;
                    region_data.dirty = false;
                    accepted += 1;
                }
                if accepted > 0 || q.sync_manifest || !q.pending_remove.is_empty() {
                    self.shared.wake_worker.notify_one();
                }
                return Ok(accepted);
            }

            let mut batch = BTreeMap::new();
            let mut batch_bytes = 0usize;
            let mut hit_cap = false;
            for key in keys {
                let Some(region_data) = world.regions.get(&key) else { continue };
                let region_bytes = region_data.bytes.max(1);
                if batch_bytes + region_bytes > cap {
                    hit_cap = true;
                    break;
                }
                batch_bytes += region_bytes;
                batch.insert(
                    key,
                    PendingSaveRegion {
                        slots: region_data.slots.clone(),
                        hash: region_data.hash,
                        bytes: region_bytes,
                    },
                );
            }
            let removals: BTreeSet<ChunkKey> =
                to_remove.into_iter().filter(|k| !batch.contains_key(k)).collect();
            let force_manifest = need_empty_manifest || !removals.is_empty();
            (batch, removals, force_manifest, hit_cap)
        };

        let accepted_keys: Vec<ChunkKey> = batch.keys().copied().collect();
        if !batch.is_empty() || !removals.is_empty() || force_manifest {
            write_saver_batch(&self.shared, k, batch, &removals, force_manifest)?;
            for key in &accepted_keys {
                if let Some(r) = world.regions.get_mut(key) {
                    r.dirty = false;
                }
            }
            for rk in &removals {
                world.vacated_dirty.remove(rk);
            }
            if !hit_cap {
                world.vacated_dirty.clear();
            }
        } else if !hit_cap {
            world.vacated_dirty.clear();
        }

        if hit_cap {
            return Err(format!(
                "world save queue reached its {cap} byte cap ({} region(s) written; flush before queuing more)",
                accepted_keys.len()
            ));
        }
        Ok(accepted_keys.len())
    }

    /// Whether the background writer has work queued or is currently writing to disk.
    #[must_use]
    pub fn is_saving(&self) -> bool {
        let q = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
        q.writing || !q.pending.is_empty() || !q.pending_remove.is_empty() || q.sync_manifest
    }

    /// Bytes of region snapshots currently waiting in the background queue.
    #[must_use]
    pub fn queued_bytes(&self) -> usize {
        self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner).bytes
    }

    /// Reports queued background snapshot bytes and queue cap into `ledger` under `"region_cache"`.
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        use cav_prof::memory::btreemap_heap_bytes;
        let q = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
        let pending_tables = q.pending.len() * size_of::<[Option<Arc<[u8]>>; SLOTS]>();
        let total = btreemap_heap_bytes::<ChunkKey, u64>(q.saved_hashes.len())
            + btreemap_heap_bytes::<ChunkKey, u64>(q.in_flight_hashes.len())
            + pending_tables
            + q.bytes;
        ledger.record("region_cache", total as u64, Some(self.shared.options.cap() as u64));
    }

    /// Cumulative [`SaveReport`] recorded so far, without waiting.
    #[must_use]
    pub fn report(&self) -> SaveReport {
        self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner).report
    }

    /// Waits until all queued region saves and `manifest.cavr` have been written and synced to
    /// disk, returning the cumulative [`SaveReport`].
    ///
    /// # Errors
    /// If writing or renaming any region file or the manifest failed.
    pub fn flush(&self) -> Result<SaveReport, String> {
        let guard = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
        let guard = self
            .shared
            .wake_flush
            .wait_while(guard, |q| {
                (q.writing || !q.pending.is_empty() || !q.pending_remove.is_empty() || q.sync_manifest)
                    && q.error.is_none()
            })
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(err) = &guard.error {
            return Err(err.clone());
        }
        Ok(guard.report)
    }
}

impl Drop for RegionSaver {
    fn drop(&mut self) {
        {
            let mut q = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
            q.closed = true;
            if let Some(gate) = &q.gate {
                gate.release();
            }
            self.shared.wake_worker.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn saver_loop(shared: &SaverShared) {
    cav_prof::register_thread("cav-world-save");
    loop {
        let (supersample, batch, removals, force_manifest) = {
            let mut q = shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
            while q.pending.is_empty() && q.pending_remove.is_empty() && !q.sync_manifest && !q.closed {
                q = shared.wake_worker.wait(q).unwrap_or_else(PoisonError::into_inner);
            }
            if q.pending.is_empty() && q.pending_remove.is_empty() && !q.sync_manifest && q.closed {
                shared.wake_flush.notify_all();
                return;
            }
            let batch = std::mem::take(&mut q.pending);
            let removals = std::mem::take(&mut q.pending_remove);
            let force_manifest = std::mem::replace(&mut q.sync_manifest, false);
            q.in_flight_hashes = batch.iter().map(|(&k, p)| (k, p.hash)).collect();
            q.bytes = 0;
            q.writing = true;
            (q.supersample.unwrap_or(1), batch, removals, force_manifest)
        };

        let outcome = write_saver_batch(shared, supersample, batch, &removals, force_manifest);
        cav_prof::flush_current_thread();
        let mut q = shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
        q.in_flight_hashes.clear();
        q.writing = false;
        if let Err(err) = outcome
            && q.error.is_none()
        {
            q.error = Some(err);
        }
        if (q.pending.is_empty() && q.pending_remove.is_empty() && !q.sync_manifest) || q.error.is_some() {
            shared.wake_flush.notify_all();
        }
    }
}

fn load_or_init_manifest(folder: &Path, supersample: u8) -> Result<Manifest, String> {
    let path = manifest_path(folder);
    if !path.exists() {
        sweep_stale_partials(folder);
        return Ok(Manifest::new(supersample));
    }
    let max_len = (MANIFEST_HEADER_BYTES + MAX_MANIFEST_REGIONS * 32) as u64;
    let meta = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if meta.len() > max_len {
        return Err(format!("{}: {} bytes exceeds the manifest cap", path.display(), meta.len()));
    }
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    sweep_stale_partials(folder);
    let manifest = Manifest::decode(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    if manifest.supersample != supersample {
        return Err(format!(
            "{}: manifest supersample {} is not the world's {supersample}",
            path.display(),
            manifest.supersample
        ));
    }
    Ok(manifest)
}

fn write_saver_batch(
    shared: &SaverShared,
    supersample: u8,
    batch: BTreeMap<ChunkKey, PendingSaveRegion>,
    removals: &BTreeSet<ChunkKey>,
    force_manifest: bool,
) -> Result<(), String> {
    let mut manifest_guard = shared.writer_lock.lock().unwrap_or_else(PoisonError::into_inner);
    if manifest_guard.is_none() {
        *manifest_guard = Some(load_or_init_manifest(&shared.folder, supersample)?);
    }
    let manifest = manifest_guard.as_mut().expect("initialised above");
    let gate = shared.queue.lock().unwrap_or_else(PoisonError::into_inner).gate.clone();

    let (mut written, mut skipped, mut bytes_written) = (0u64, 0u64, 0u64);
    let mut manifest_changed = false;
    let mut confirmed: Vec<(ChunkKey, u64)> = Vec::with_capacity(batch.len());

    for &dead_key in removals {
        if batch.contains_key(&dead_key) {
            continue;
        }
        let path = saved_region_path(&shared.folder, dead_key);
        if path.exists() {
            std::fs::remove_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        if manifest.regions.remove(&dead_key).is_some() {
            manifest_changed = true;
        }
    }

    for (region_key, pending) in batch {
        if let Some(gate) = &gate {
            gate.enter();
        }
        let hash = pending.hash;
        let path = saved_region_path(&shared.folder, region_key);
        if !shared.options.rewrite_unchanged
            && manifest.regions.get(&region_key) == Some(&hash)
            && path.is_file()
        {
            skipped += 1;
            confirmed.push((region_key, hash));
            continue;
        }
        let written_bytes = {
            cav_prof::span!(L1, "store.region_write");
            let sealed_slots: [Option<Vec<u8>>; SLOTS] =
                std::array::from_fn(|slot| pending.slots[slot].as_deref().map(sealed::seal));
            let region = Region::from_slots(hash, region_key, &sealed_slots)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            atomic_write(&path, &region.bytes, None).map_err(|e| format!("{}: {e}", path.display()))?;
            region.bytes.len() as u64
        };
        cav_prof::count!(state, "store.bytes_written", written_bytes);
        bytes_written += written_bytes;
        written += 1;
        if manifest.regions.insert(region_key, hash) != Some(hash) {
            manifest_changed = true;
        }
        confirmed.push((region_key, hash));
    }

    let manifest_file = manifest_path(&shared.folder);
    if force_manifest || manifest_changed || !manifest_file.is_file() {
        let encoded = manifest.encode().map_err(|e| format!("{}: {e}", manifest_file.display()))?;
        atomic_write(&manifest_file, &encoded, None)
            .map_err(|e| format!("{}: {e}", manifest_file.display()))?;
        bytes_written += encoded.len() as u64;
    }

    let mut q = shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
    for &dead_key in removals {
        if !q.pending.contains_key(&dead_key) {
            q.saved_hashes.remove(&dead_key);
        }
    }
    for (rk, h) in confirmed {
        q.saved_hashes.insert(rk, h);
    }
    q.manifest_written = true;
    q.report.regions_written += written;
    q.report.regions_skipped += skipped;
    q.report.bytes_written += bytes_written;
    Ok(())
}

/// Reloads a [`WorldSave`] written by [`RegionSaver`] from `folder` onto `grid` within `cap` bytes
/// of canonical packed chunk records, verifying the manifest and every region's header, sealed
/// records, key bounds, and canonical [`region_hash`]. Every loaded region starts clean
/// (`dirty == false`).
///
/// # Errors
/// When `manifest.cavr` or any listed `.cavr` file is missing, past its cap, damaged, or of
/// another `supersample` or hash, or when total packed bytes pass `cap`.
pub fn load_world_save(folder: &Path, grid: &WorldGrid, cap: usize) -> Result<WorldSave, String> {
    let cap = cap.min(MAX_WORLD_SAVE_BYTES);
    let manifest_file = manifest_path(folder);
    let max_manifest = (MANIFEST_HEADER_BYTES + MAX_MANIFEST_REGIONS * 32) as u64;
    let meta = std::fs::metadata(&manifest_file).map_err(|e| format!("{}: {e}", manifest_file.display()))?;
    if meta.len() > max_manifest {
        return Err(format!("{}: {} bytes exceeds the manifest cap", manifest_file.display(), meta.len()));
    }
    let raw_manifest =
        std::fs::read(&manifest_file).map_err(|e| format!("{}: {e}", manifest_file.display()))?;
    cav_prof::count!(state, "store.bytes_read", raw_manifest.len() as u64);
    let manifest =
        Manifest::decode(&raw_manifest).map_err(|e| format!("{}: {e}", manifest_file.display()))?;
    if manifest.supersample != grid.supersample {
        return Err(format!(
            "{}: saved supersample {} is not grid's {}",
            manifest_file.display(),
            manifest.supersample,
            grid.supersample
        ));
    }
    let mut regions = BTreeMap::new();
    let mut total_bytes = 0usize;
    for (&region_key, &expected_hash) in &manifest.regions {
        let path = saved_region_path(folder, region_key);
        let len = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?.len();
        if len > MAX_REGION_BYTES as u64 {
            return Err(format!("{}: {len} bytes exceeds {MAX_REGION_BYTES}", path.display()));
        }
        cav_prof::span!(L1, "store.region_read", len as u32);
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        cav_prof::count!(state, "store.bytes_read", bytes.len() as u64);
        let region = Region::decode(bytes, expected_hash, region_key)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let mut slots: Box<[Option<Arc<[u8]>>; SLOTS]> = Box::new(std::array::from_fn(|_| None));
        let mut region_bytes = 0usize;
        let mut present = 0usize;
        for slot in 0..SLOTS {
            if let Some(raw) = region.get(slot) {
                let key = checked_chunk_of_slot(region_key, slot)
                    .ok_or_else(|| format!("{}: slot {slot} chunk key out of range", path.display()))?;
                let plain = sealed::unseal(raw).map_err(|e| format!("{}: {e}", path.display()))?;
                let next_total =
                    total_bytes.checked_add(plain.len()).filter(|&n| n <= cap).ok_or_else(|| {
                        format!("{}: saved world exceeds its {cap} byte memory cap", folder.display())
                    })?;
                packed::decode_cells(&plain, grid.supersample, key)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                let arc: Arc<[u8]> = Arc::from(plain.into_owned());
                region_bytes += arc.len();
                present += 1;
                total_bytes = next_total;
                slots[slot] = Some(arc);
            }
        }
        let actual_hash = region_hash(region_key, &slots);
        if actual_hash != expected_hash {
            return Err(format!(
                "{}: region content hash {actual_hash:016x} does not match manifest's {expected_hash:016x}",
                path.display()
            ));
        }
        if present > 0 {
            regions.insert(
                region_key,
                RegionSlots { slots, dirty: false, bytes: region_bytes, present, hash: actual_hash },
            );
        }
    }
    Ok(WorldSave::from_loaded_regions(*grid, cap, regions, total_bytes))
}

/// Atomically writes an encoded `"CAVW"` saved world file to `path` via `.partial` + `sync_all` +
/// `rename` (`TASK-S24-07`, `K6`).
pub(super) fn write_world_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    atomic_write(path, bytes, None).map_err(|e| format!("{}: {e}", path.display()))
}

/// Reads an encoded `"CAVW"` saved world file from `path`, checking `metadata().len() <= max_bytes`
/// **before** allocating or reading (`TASK-S24-07`, `X6`).
pub(super) fn read_world_file(path: &Path, max_bytes: usize) -> Result<Vec<u8>, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if meta.len() > max_bytes as u64 {
        return Err(format!("{}: {} bytes exceeds the {max_bytes} byte cap", path.display(), meta.len()));
    }
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

// ---------------------------------------------------------------------------------------------
// Streaming's region-file cache (`Cache`), compressed and written behind the frame

struct CachedRegion {
    /// Canonical `packed` record per slot (validated on load/store so `load` and `write` never
    /// repeat `unseal` or trip over a damaged slot).
    slots: Box<[Option<Arc<[u8]>>; SLOTS]>,
    bytes: usize,
}

struct PendingCacheRegion {
    path: PathBuf,
    world: u64,
    region: ChunkKey,
    slots: Box<[Option<Arc<[u8]>>; SLOTS]>,
    bytes: usize,
}

struct CacheQueue {
    pending: BTreeMap<(u64, ChunkKey), PendingCacheRegion>,
    in_flight: HashSet<(u64, ChunkKey)>,
    /// Canonical hash of the last snapshot written to disk per `(world, region)`.
    on_disk: HashMap<(u64, ChunkKey), u64>,
    bytes: usize,
    writing: bool,
    closed: bool,
    report: SaveReport,
    error: Option<String>,
    gate: Option<Arc<WriteGate>>,
}

struct CacheShared {
    queue: Mutex<CacheQueue>,
    wake_worker: Condvar,
    wake_flush: Condvar,
    io_lock: Mutex<()>,
}

/// Streaming's region-file cache under a folder: reads compressed version-3 regions (converting
/// format 1 and format 2 on first use) and writes new chunks behind the frame on `cav-cache-save`.
pub struct Cache {
    folder: PathBuf,
    voxeliser: u32,
    regions: HashMap<(u64, ChunkKey), CachedRegion>,
    passed_over: HashSet<(u64, ChunkKey)>,
    skipped_regions: HashSet<(u64, ChunkKey)>,
    swept_worlds: HashSet<u64>,
    stopped: bool,
    note: Option<String>,
    converted: usize,
    shared: Arc<CacheShared>,
    worker: Option<JoinHandle<()>>,
}

impl Cache {
    /// The cache under `folder` (created when the first region is written).
    #[must_use]
    pub fn new(folder: PathBuf) -> Self {
        Self::of_voxeliser(folder, VOXELISER_VERSION)
    }

    fn of_voxeliser(folder: PathBuf, voxeliser: u32) -> Self {
        sweep_stale_partials(&folder);
        let shared = Arc::new(CacheShared {
            queue: Mutex::new(CacheQueue {
                pending: BTreeMap::new(),
                in_flight: HashSet::new(),
                on_disk: HashMap::new(),
                bytes: 0,
                writing: false,
                closed: false,
                report: SaveReport::default(),
                error: None,
                gate: None,
            }),
            wake_worker: Condvar::new(),
            wake_flush: Condvar::new(),
            io_lock: Mutex::new(()),
        });
        let worker_shared = Arc::clone(&shared);
        let worker = std::thread::Builder::new()
            .name("cav-cache-save".into())
            .spawn(move || cache_writer_loop(&worker_shared))
            .ok();
        Self {
            folder,
            voxeliser,
            regions: HashMap::new(),
            passed_over: HashSet::new(),
            skipped_regions: HashSet::new(),
            swept_worlds: HashSet::new(),
            stopped: false,
            note: None,
            converted: 0,
            shared,
            worker,
        }
    }

    fn path(&self, world: u64, region: ChunkKey) -> PathBuf {
        self.path_of(VERSION, world, region)
    }

    fn path_of(&self, version: u32, world: u64, region: ChunkKey) -> PathBuf {
        self.folder
            .join(format!("v{version}-x{}", self.voxeliser))
            .join(format!("{world:016x}"))
            .join(format!("r.{}.{}.{}.cavr", region.x, region.y, region.z))
    }

    /// How many format-1 (S5) or format-2 region files this cache has converted to format 3.
    #[must_use]
    pub const fn converted(&self) -> usize {
        self.converted
    }

    /// Non-blocking cumulative [`SaveReport`] of background region writes and skips.
    #[must_use]
    pub fn report(&self) -> SaveReport {
        self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner).report
    }

    /// Resident heap bytes held across cached region slot tables, chunk records, and write-behind queue.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        use cav_prof::memory::{btreemap_heap_bytes, hashmap_heap_bytes, hashset_heap_bytes};
        let q = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
        let region_tables = self.regions.len() * size_of::<[Option<Arc<[u8]>>; SLOTS]>();
        let region_payloads: usize = self
            .regions
            .values()
            .map(|r| r.slots.iter().filter(|s| s.is_some()).count() * 16 + r.bytes)
            .sum();
        let queue_bytes = btreemap_heap_bytes::<(u64, ChunkKey), PendingCacheRegion>(q.pending.len())
            + q.pending.len() * size_of::<[Option<Arc<[u8]>>; SLOTS]>()
            + q.bytes
            + hashset_heap_bytes::<(u64, ChunkKey)>(q.in_flight.capacity())
            + hashmap_heap_bytes::<(u64, ChunkKey), u64>(q.on_disk.capacity());
        hashmap_heap_bytes::<(u64, ChunkKey), CachedRegion>(self.regions.capacity())
            + hashset_heap_bytes::<(u64, ChunkKey)>(self.passed_over.capacity())
            + hashset_heap_bytes::<(u64, ChunkKey)>(self.skipped_regions.capacity())
            + hashset_heap_bytes::<u64>(self.swept_worlds.capacity())
            + region_tables
            + region_payloads
            + queue_bytes
    }

    /// Reports resident region-cache bytes and write-behind queue cap into `ledger` under `"region_cache"`.
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        ledger.record("region_cache", self.resident_bytes() as u64, Some(MAX_SAVE_QUEUE_BYTES as u64));
    }

    /// Waits for all queued background region writes to land on disk and returns the cumulative
    /// [`SaveReport`].
    pub fn flush(&mut self) -> SaveReport {
        let (report, err) = {
            let guard = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
            let mut guard = self
                .shared
                .wake_flush
                .wait_while(guard, |q| q.writing || !q.pending.is_empty())
                .unwrap_or_else(PoisonError::into_inner);
            (guard.report, guard.error.take())
        };
        if let Some(why) = err {
            self.stop_with(&why);
        }
        report
    }

    fn stop_with(&mut self, why: &str) {
        if !self.stopped {
            self.note = Some(format!("the world's chunk cache under {} stops: {why}", self.folder.display()));
            self.stopped = true;
        }
    }

    fn convert(&mut self, world: u64, grid: &WorldGrid, region: ChunkKey) -> Option<()> {
        for old_version in [2u32, 1u32] {
            let old = self.path_of(old_version, world, region);
            let Ok(meta) = std::fs::metadata(&old) else { continue };
            if meta.len() > MAX_REGION_BYTES as u64 {
                continue;
            }
            let Ok(bytes) = std::fs::read(&old) else { continue };
            let converted = if old_version == 2 {
                convert_v2(&bytes, world, region, grid).ok()
            } else {
                convert_v1(&bytes, world, region, grid).ok()
            };
            let Some(converted) = converted else { continue };
            let sealed_slots: [Option<Vec<u8>>; SLOTS] =
                std::array::from_fn(|slot| converted.get(slot).map(sealed::seal));
            let compact = Region::from_slots(world, region, &sealed_slots).ok()?;
            let path = self.path(world, region);
            if atomic_write(&path, &compact.bytes, Some(&self.shared.io_lock)).is_err() {
                return None;
            }
            self.converted += 1;
            return Some(());
        }
        None
    }

    fn pass_over(&mut self, world: u64, region: ChunkKey, path: &Path) {
        if self.passed_over.len() >= MAX_PASSED_OVER {
            self.passed_over.clear();
        }
        if self.passed_over.is_empty() && self.note.is_none() {
            self.note = Some(format!(
                "the world's chunk cache leaves {} alone (it is not a region this build can read); its chunks are made \
                 and not cached",
                path.display()
            ));
        }
        self.passed_over.insert((world, region));
    }

    /// Loads `(world, region)` into `self.regions` if a readable file is on disk (converting v1/v2
    /// first if needed), or marks it `passed_over` if a foreign/damaged file stands at its path.
    /// Returns `false` when `passed_over`.
    fn ensure_region(&mut self, world: u64, grid: &WorldGrid, region: ChunkKey) -> bool {
        if self.passed_over.contains(&(world, region)) {
            return false;
        }
        if self.regions.contains_key(&(world, region)) {
            return true;
        }
        let path = self.path(world, region);
        if self.swept_worlds.len() >= MAX_PASSED_OVER {
            self.swept_worlds.clear();
        }
        if self.swept_worlds.insert(world)
            && let Some(dir) = path.parent()
        {
            sweep_stale_partials(dir);
        }
        let exists = {
            let _guard = self.shared.io_lock.lock().unwrap_or_else(PoisonError::into_inner);
            path.exists()
        };
        if !exists {
            let _ = self.convert(world, grid, region);
        }
        let read_bytes = {
            let _guard = self.shared.io_lock.lock().unwrap_or_else(PoisonError::into_inner);
            if !path.exists() {
                None
            } else {
                match std::fs::metadata(&path) {
                    Ok(meta) if meta.len() <= MAX_REGION_BYTES as u64 => std::fs::read(&path).ok(),
                    _ => Some(Vec::new()), // forces decode failure -> pass_over
                }
            }
        };
        let Some(bytes) = read_bytes else {
            return true;
        };
        cav_prof::span!(L1, "store.region_read", bytes.len() as u32);
        cav_prof::count!(state, "store.bytes_read", bytes.len() as u64);
        let Ok(decoded) = Region::decode(bytes, world, region) else {
            self.pass_over(world, region, &path);
            return false;
        };
        let mut slots: Box<[Option<Arc<[u8]>>; SLOTS]> = Box::new(std::array::from_fn(|_| None));
        let mut region_bytes = 0usize;
        for slot in 0..SLOTS {
            if let Some(raw) = decoded.get(slot) {
                let Some(chunk_key) = checked_chunk_of_slot(region, slot) else {
                    self.pass_over(world, region, &path);
                    return false;
                };
                let Ok(plain) = sealed::unseal(raw) else {
                    self.pass_over(world, region, &path);
                    return false;
                };
                if packed::decode_cells(&plain, grid.supersample, chunk_key).is_err() {
                    self.pass_over(world, region, &path);
                    return false;
                }
                let arc: Arc<[u8]> = Arc::from(plain.into_owned());
                region_bytes += arc.len();
                slots[slot] = Some(arc);
            }
        }
        let disk_hash = region_hash(region, &slots);
        {
            let mut q = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
            q.on_disk.insert((world, region), disk_hash);
        }
        self.evict_if_full();
        self.regions.insert((world, region), CachedRegion { slots, bytes: region_bytes });
        true
    }

    fn evict_if_full(&mut self) {
        if self.regions.len() < MAX_CACHED_REGIONS {
            return;
        }
        let protected: HashSet<(u64, ChunkKey)> = {
            let q = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
            q.pending.keys().chain(q.in_flight.iter()).copied().collect()
        };
        self.regions.retain(|k, _| protected.contains(k));
    }

    /// Canonical [`packed`] bytes of chunk `key` if held on disk or staged in memory.
    pub(super) fn load_record(&mut self, world: u64, grid: &WorldGrid, key: ChunkKey) -> Option<Arc<[u8]>> {
        self.check_worker_error();
        let (region, slot) = region_of(key);
        if !self.ensure_region(world, grid, region) {
            return None;
        }
        self.regions.get(&(world, region))?.slots[slot].clone()
    }

    /// Chunk `key` of world `world` if its record is in the cache: `Some(None)` for a chunk made
    /// empty, `None` when it is not there (or cannot be decoded).
    pub fn load(&mut self, world: u64, grid: &WorldGrid, key: ChunkKey) -> Option<Option<ChunkCells>> {
        let record = self.load_record(world, grid, key)?;
        packed::decode_cells(&record, grid.supersample, key).ok()
    }

    /// Stages chunk `key`'s record (`None` for one made empty) in memory and queues its region to
    /// the background writer thread (`cav-cache-save`) if the slot changed. Never blocks on disk
    /// writes on the caller's thread.
    pub fn store(&mut self, world: u64, grid: &WorldGrid, key: ChunkKey, cells: Option<&ChunkCells>) {
        self.check_worker_error();
        if self.stopped {
            return;
        }
        let (region, slot) = region_of(key);
        if !self.ensure_region(world, grid, region) {
            return;
        }
        let Ok(packed_record) = packed::encode_cells(key, grid.supersample, cells) else {
            return;
        };
        if let Some(existing) = self.regions.get(&(world, region)).and_then(|r| r.slots[slot].as_deref())
            && existing == packed_record.as_slice()
        {
            if self.skipped_regions.len() >= MAX_CACHED_REGIONS {
                self.skipped_regions.clear();
            }
            if self.skipped_regions.insert((world, region)) {
                self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner).report.regions_skipped += 1;
            }
            return;
        }
        self.skipped_regions.remove(&(world, region));
        if !self.regions.contains_key(&(world, region)) {
            self.evict_if_full();
        }
        let entry = self
            .regions
            .entry((world, region))
            .or_insert_with(|| CachedRegion { slots: Box::new(std::array::from_fn(|_| None)), bytes: 0 });
        let old_slot_len = entry.slots[slot].as_ref().map_or(0, |b| b.len());
        let arc: Arc<[u8]> = Arc::from(packed_record);
        entry.bytes = entry.bytes - old_slot_len + arc.len();
        entry.slots[slot] = Some(arc);
        let snapshot_slots = entry.slots.clone();
        let region_bytes = entry.bytes.max(1);
        let path = self.path(world, region);

        if self.worker.is_none() {
            if let Err(why) = write_cache_region(
                &self.shared,
                PendingCacheRegion { path, world, region, slots: snapshot_slots, bytes: region_bytes },
            ) {
                self.stop_with(&why);
            }
            return;
        }

        let mut q = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
        let old_queued = q.pending.get(&(world, region)).map_or(0, |p| p.bytes);
        let next_bytes = q.bytes - old_queued + region_bytes;
        if next_bytes <= MAX_SAVE_QUEUE_BYTES {
            q.pending.insert(
                (world, region),
                PendingCacheRegion { path, world, region, slots: snapshot_slots, bytes: region_bytes },
            );
            q.bytes = next_bytes;
            self.shared.wake_worker.notify_one();
        }
    }

    fn check_worker_error(&mut self) {
        let err = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner).error.take();
        if let Some(why) = err {
            self.stop_with(&why);
        }
    }

    /// What the cache has to say (that it stopped, or passed over a file, and why), once.
    pub fn note(&mut self) -> Option<String> {
        self.check_worker_error();
        self.note.take()
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        {
            let mut q = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
            q.closed = true;
            if let Some(gate) = &q.gate {
                gate.release();
            }
            self.shared.wake_worker.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn cache_writer_loop(shared: &CacheShared) {
    cav_prof::register_thread("cav-cache-save");
    loop {
        let batch = {
            let mut q = shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
            while q.pending.is_empty() && !q.closed {
                q = shared.wake_worker.wait(q).unwrap_or_else(PoisonError::into_inner);
            }
            if q.pending.is_empty() && q.closed {
                shared.wake_flush.notify_all();
                return;
            }
            let batch = std::mem::take(&mut q.pending);
            q.in_flight = batch.keys().copied().collect();
            q.bytes = 0;
            q.writing = true;
            batch
        };

        let gate = shared.queue.lock().unwrap_or_else(PoisonError::into_inner).gate.clone();
        let mut first_err: Option<String> = None;
        for (key, item) in batch {
            if let Some(gate) = &gate {
                gate.enter();
            }
            if let Err(err) = write_cache_region(shared, item)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
            shared.queue.lock().unwrap_or_else(PoisonError::into_inner).in_flight.remove(&key);
        }

        let mut q = shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
        q.in_flight.clear();
        q.writing = false;
        cav_prof::flush_current_thread();
        if let Some(err) = first_err
            && q.error.is_none()
        {
            q.error = Some(err);
        }
        if q.pending.is_empty() {
            shared.wake_flush.notify_all();
        }
    }
}

fn write_cache_region(shared: &CacheShared, item: PendingCacheRegion) -> Result<(), String> {
    let hash = region_hash(item.region, &item.slots);
    let already_same = {
        let q = shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
        q.on_disk.get(&(item.world, item.region)) == Some(&hash)
    };
    let exists = {
        let _guard = shared.io_lock.lock().unwrap_or_else(PoisonError::into_inner);
        item.path.is_file()
    };
    if already_same && exists {
        shared.queue.lock().unwrap_or_else(PoisonError::into_inner).report.regions_skipped += 1;
        return Ok(());
    }
    // Never overwrite a foreign file that appeared after `ensure_region` checked.
    {
        let _guard = shared.io_lock.lock().unwrap_or_else(PoisonError::into_inner);
        if item.path.exists() {
            let ok = std::fs::metadata(&item.path)
                .ok()
                .filter(|m| m.len() <= MAX_REGION_BYTES as u64)
                .and_then(|_| std::fs::read(&item.path).ok())
                .and_then(|b| Region::decode(b, item.world, item.region).ok())
                .is_some();
            if !ok {
                return Ok(());
            }
        }
    }
    let written_bytes = {
        cav_prof::span!(L1, "store.region_write");
        let sealed_slots: [Option<Vec<u8>>; SLOTS] =
            std::array::from_fn(|slot| item.slots[slot].as_deref().map(sealed::seal));
        let region = Region::from_slots(item.world, item.region, &sealed_slots).map_err(|e| e.0)?;
        atomic_write(&item.path, &region.bytes, Some(&shared.io_lock)).map_err(|e| e.to_string())?;
        region.bytes.len() as u64
    };
    cav_prof::count!(state, "store.bytes_written", written_bytes);
    let mut q = shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
    q.on_disk.insert((item.world, item.region), hash);
    q.report.regions_written += 1;
    q.report.bytes_written += written_bytes;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_core::voxel::region::chunk_of_slot;
    use cav_sim::world::World;

    #[test]
    fn a_chunk_comes_back_from_the_cache_to_the_bit() {
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-cache/region");
        let _ = std::fs::remove_dir_all(&folder);
        let spec = cav_sim::dev::world_box().world.unwrap();
        let world = World::new(&spec);
        let hash = spec.hash();
        let mut cache = Cache::new(folder.clone());
        let keys =
            [ChunkKey::new(0, 0, 0), ChunkKey::new(1, 0, 0), ChunkKey::new(0, 1, 0), ChunkKey::new(5, 5, 5)];
        for key in keys {
            assert_eq!(cache.load(hash, &world.grid, key), None, "nothing there yet");
            let cells = world.chunk(key).unwrap().as_ref().map(ChunkCells::of);
            cache.store(hash, &world.grid, key, cells.as_ref());
            // Staged in memory immediately, before the background writer even flushes.
            assert_eq!(cache.load(hash, &world.grid, key), Some(cells), "{key:?}");
        }
        let report = cache.flush();
        assert!(
            (1..=keys.len() as u64).contains(&report.regions_written),
            "at least one region write and at most one per store (got {})",
            report.regions_written
        );
        // A new cache over the same folder reads every one back, empty ones as empty.
        let mut again = Cache::new(folder.clone());
        for key in keys {
            let made = world.chunk(key).unwrap().as_ref().map(ChunkCells::of);
            assert_eq!(again.load(hash, &world.grid, key), Some(made), "{key:?}");
        }
        // Storing all 4 unchanged chunks in that single region rewrites nothing and counts 1
        // skipped region (Minor 2: per region, not 4 per chunk).
        for key in keys {
            let same_cells = world.chunk(key).unwrap().as_ref().map(ChunkCells::of);
            again.store(hash, &world.grid, key, same_cells.as_ref());
        }
        let second = again.flush();
        assert_eq!(second.regions_written, 0);
        assert_eq!(second.regions_skipped, 1, "counted once per skipped region, not once per chunk");
        // Control: another world's hash finds nothing; a damaged file or damaged slot payload is
        // passed over without halting the rest of the cache (I4.3).
        assert_eq!(again.load(hash ^ 1, &world.grid, keys[0]), None);
        let file = again.path(hash, ChunkKey::new(0, 0, 0));
        drop(again);
        let mut damaged_slot = std::fs::read(&file).unwrap();
        let last_byte = damaged_slot.len() - 1;
        damaged_slot[last_byte] ^= 0xFF;
        std::fs::write(&file, &damaged_slot).unwrap();
        let mut over_damaged = Cache::new(folder.clone());
        assert_eq!(over_damaged.load(hash, &world.grid, keys[0]), None);
        // Storing into the passed-over region leaves the file untouched and does NOT stop the cache
        // from serving/storing other regions!
        let cells_0 = world.chunk(keys[0]).unwrap().as_ref().map(ChunkCells::of);
        over_damaged.store(hash, &world.grid, keys[0], cells_0.as_ref());
        let far_key = ChunkKey::new(8, 0, 0);
        over_damaged.store(hash, &world.grid, far_key, None);
        over_damaged.flush();
        assert!(!over_damaged.stopped, "a damaged slot passes over its region without stopping Cache");
        assert_eq!(std::fs::read(&file).unwrap(), damaged_slot, "passed-over region left untouched");
        assert_eq!(over_damaged.load(hash, &world.grid, far_key), Some(None), "healthy regions keep working");
        drop(over_damaged);
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn another_voxeliser_reads_nothing_cached() {
        // The review's I8: a chunk cached by one way of making chunks is not served to another.
        let folder =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-cache/voxeliser");
        let _ = std::fs::remove_dir_all(&folder);
        let spec = cav_sim::dev::world_box().world.unwrap();
        let world = World::new(&spec);
        let hash = spec.hash();
        let key = ChunkKey::new(0, 0, 0);
        let cells = world.chunk(key).unwrap().as_ref().map(ChunkCells::of);
        Cache::new(folder.clone()).store(hash, &world.grid, key, cells.as_ref());
        // Control: the same voxeliser reads it back (Drop flushed the background write).
        assert_eq!(Cache::new(folder.clone()).load(hash, &world.grid, key), Some(cells));
        let mut next = Cache::of_voxeliser(folder.clone(), VOXELISER_VERSION + 1);
        assert_eq!(next.load(hash, &world.grid, key), None);
        assert!(next.path(hash, key).to_string_lossy().contains(&format!("x{}", VOXELISER_VERSION + 1)));
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_region_it_cannot_read_is_left_alone() {
        // The review's I8: a file at a region's path that is not a region this build reads
        // (another version, one being written) is never written over.
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-cache/foreign");
        let _ = std::fs::remove_dir_all(&folder);
        let spec = cav_sim::dev::world_box().world.unwrap();
        let world = World::new(&spec);
        let hash = spec.hash();
        let (key, other) = (ChunkKey::new(0, 0, 0), ChunkKey::new(1, 0, 0));
        let mut cache = Cache::new(folder.clone());
        let path = cache.path(hash, key);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        // A region of another format version: the magic, then version 99.
        let foreign: Vec<u8> = [&b"CAVR"[..], &99u32.to_le_bytes(), &[7u8; 64]].concat();
        std::fs::write(&path, &foreign).unwrap();
        for k in [key, other] {
            let cells = world.chunk(k).unwrap().as_ref().map(ChunkCells::of);
            cache.store(hash, &world.grid, k, cells.as_ref());
            assert_eq!(cache.load(hash, &world.grid, k), None);
        }
        cache.flush();
        assert_eq!(std::fs::read(&path).unwrap(), foreign, "the file is as it was");
        assert!(cache.note().is_some_and(|n| n.contains("leaves") && n.contains("alone")));
        assert!(!cache.stopped, "the rest of the cache goes on");
        // Control: with the file gone, the region is made and its chunks cached.
        drop(cache);
        std::fs::remove_file(&path).unwrap();
        let mut fresh = Cache::new(folder.clone());
        let cells = world.chunk(key).unwrap().as_ref().map(ChunkCells::of);
        fresh.store(hash, &world.grid, key, cells.as_ref());
        assert_eq!(fresh.load(hash, &world.grid, key), Some(cells));
        fresh.flush();
        assert_ne!(std::fs::read(&path).unwrap(), foreign);
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn in_flight_regions_are_not_evicted_while_writer_is_busy() {
        // Review I4.2: if `MAX_CACHED_REGIONS` is reached while `cav-cache-save` has popped a
        // multi-slot region into its in-flight batch, `evict_if_full` must retain that region so a
        // concurrent `store` to another slot of the same region appends to its prior slots rather
        // than overwriting the region with 1 slot.
        let folder =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-cache/inflight-evict");
        let _ = std::fs::remove_dir_all(&folder);
        let spec = cav_sim::dev::world_box().world.unwrap();
        let world = World::new(&spec);
        let hash = spec.hash();
        let mut cache = Cache::new(folder.clone());
        let shared = Arc::clone(&cache.shared);

        let (k0, k1) = (ChunkKey::new(0, 0, 0), ChunkKey::new(1, 0, 0));
        let c0 = world.chunk(k0).unwrap().as_ref().map(ChunkCells::of);
        let c1 = world.chunk(k1).unwrap().as_ref().map(ChunkCells::of);

        // Install a `WriteGate` (no mutex held across `store`) so `cav-cache-save` pops
        // `(hash, (0,0,0))` into `in_flight` and pauses cleanly before writing.
        let gate = WriteGate::new();
        shared.queue.lock().unwrap_or_else(PoisonError::into_inner).gate = Some(Arc::clone(&gate));
        cache.store(hash, &world.grid, k0, c0.as_ref());
        assert!(gate.wait_entered(Duration::from_secs(5)), "writer entered gate with region in flight");

        // Insert `MAX_CACHED_REGIONS + 8` dummy regions to force `evict_if_full`, then store `k1`
        // into `(0, 0, 0)` while `(0, 0, 0)` is in `in_flight`.
        for r in 2..(MAX_CACHED_REGIONS as i64 + 10) {
            cache.regions.insert(
                (hash, ChunkKey::new(r, 0, 0)),
                CachedRegion { slots: Box::new(std::array::from_fn(|_| None)), bytes: 0 },
            );
        }
        cache.evict_if_full();
        assert!(cache.regions.contains_key(&(hash, ChunkKey::new(0, 0, 0))), "in-flight region retained");
        cache.store(hash, &world.grid, k1, c1.as_ref());
        gate.release();
        cache.flush();
        drop(cache);

        let mut reloaded = Cache::new(folder.clone());
        assert_eq!(reloaded.load(hash, &world.grid, k0), Some(c0), "slot 0 preserved across eviction");
        assert_eq!(reloaded.load(hash, &world.grid, k1), Some(c1), "slot 1 preserved across eviction");
        drop(reloaded);
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn s5_s_region_files_are_read_and_converted() {
        // TASK-S24-02 (S25 K1): a region file S5's build wrote (format 1, `i32` keys; made by the
        // baseline binary's `cav bench flythrough --scene world-box --cache`) is read, converted to
        // format 3 (compressed) and gives the same chunks as making them now.
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/s5-region-v1/world-box.0609dcfa06c12c93.r.0.0.0.cavr");
        let old = std::fs::read(&fixture).unwrap();
        assert_eq!(&old[4..8], &1u32.to_le_bytes(), "the fixture is format 1");
        let spec = cav_sim::dev::world_box().world.unwrap();
        let world = World::new(&spec);
        let hash = spec.hash();
        assert_eq!(hash, 0x0609_dcfa_06c1_2c93, "world-box's spec is the one the fixture was made of");
        let region = ChunkKey::new(0, 0, 0);
        let run = |name: &str, bytes: &[u8]| {
            let folder =
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-cache").join(name);
            let _ = std::fs::remove_dir_all(&folder);
            let mut cache = Cache::new(folder.clone());
            let v1 = cache.path_of(1, hash, region);
            std::fs::create_dir_all(v1.parent().unwrap()).unwrap();
            std::fs::write(&v1, bytes).unwrap();
            let mut found = Vec::new();
            for slot in 0..SLOTS {
                let key = chunk_of_slot(region, slot);
                if let Some(cells) = cache.load(hash, &world.grid, key) {
                    found.push((key, cells));
                }
            }
            cache.flush();
            let v3_path = cache.path(hash, region);
            let written = v3_path.exists();
            if written {
                let v3_len = std::fs::metadata(&v3_path).unwrap().len();
                assert!(v3_len < old.len() as u64, "compressed v3 ({v3_len} B) is smaller than v1");
            }
            assert_eq!(std::fs::read(&v1).unwrap(), bytes, "the old file is left as it was");
            let converted = cache.converted();
            drop(cache);
            let _ = std::fs::remove_dir_all(&folder);
            (converted, found, written)
        };
        let (converted, found, written) = run("convert", &old);
        assert_eq!(converted, 1);
        assert!(written, "the converted region is written in format 3");
        assert!(found.iter().filter(|(_, c)| c.is_some()).count() >= 1, "{} chunks", found.len());
        for (key, cells) in &found {
            let made = world.chunk(*key).unwrap().as_ref().map(ChunkCells::of);
            assert_eq!(cells, &made, "{key:?}");
        }
        // Control: the same file with one leaf's byte changed (its last record's last byte, a
        // material index) is not converted, and nothing of it is served.
        let mut damaged = old.clone();
        let last = damaged.len() - 1;
        damaged[last] = 99;
        let (converted, found, written) = run("damaged", &damaged);
        assert_eq!(converted, 0);
        assert!(!written);
        assert!(found.is_empty());
    }
}
