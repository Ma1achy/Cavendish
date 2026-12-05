//! The region-file cache and saver in a browser page (`wasm32`): there is no file system and no
//! background OS thread. Streaming makes chunks again when wanted again, and region-folder reads
//! and saves by path report that a page has no file system (`WorldSave` itself, in `world/save.rs`,
//! works identically in memory on both targets).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use cav_core::voxel::world::{ChunkCells, ChunkKey, WorldGrid};

use super::save::WorldSave;

/// Queue cap constant matching `cache_native.rs`.
pub const MAX_SAVE_QUEUE_BYTES: usize = 64 << 20;

/// Cumulative counts of region writes (always zero in a browser page).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaveReport {
    /// Region files created or rewritten on disk.
    pub regions_written: u64,
    /// Candidate regions skipped because their canonical hash matched what was on disk.
    pub regions_skipped: u64,
    /// Total bytes written across region files and manifests.
    pub bytes_written: u64,
}

/// Configuration of a [`RegionSaver`], matching `cache_native.rs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaverOptions {
    /// Control arm for `K7`: rewrite every region file.
    pub rewrite_unchanged: bool,
    /// Control arm for `K7`: write synchronously on the caller's thread.
    pub synchronous: bool,
    /// Queue byte cap (`0` selects [`MAX_SAVE_QUEUE_BYTES`]).
    pub queue_cap_bytes: usize,
}

/// Synchronisation gate matching `cache_native.rs` (no threads in a page).
#[derive(Debug, Default)]
pub struct WriteGate;

impl WriteGate {
    /// A gate handle.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self)
    }

    /// Always zero in a page.
    #[must_use]
    pub const fn entered(&self) -> usize {
        0
    }

    /// Always `false` in a page.
    #[must_use]
    pub const fn wait_entered(&self, _timeout: Duration) -> bool {
        false
    }

    /// No-op in a page.
    pub const fn release(&self) {}
}

/// Region saver stub in a browser page (no file system by path).
#[derive(Debug)]
pub struct RegionSaver {
    folder: PathBuf,
    options: SaverOptions,
}

impl RegionSaver {
    /// A saver naming `folder` (refuses path writes in a page).
    #[must_use]
    pub const fn new(folder: PathBuf) -> Self {
        Self::with_options(
            folder,
            SaverOptions { rewrite_unchanged: false, synchronous: false, queue_cap_bytes: 0 },
        )
    }

    /// A saver with explicit [`SaverOptions`].
    #[must_use]
    pub const fn with_options(folder: PathBuf, options: SaverOptions) -> Self {
        Self { folder, options }
    }

    /// No-op in a page.
    pub fn set_write_gate(&self, _gate: Option<Arc<WriteGate>>) {}

    /// Refused in a browser page, which has no folder file system.
    ///
    /// # Errors
    /// Always in a browser page.
    pub fn save(&self, _world: &mut WorldSave) -> Result<usize, String> {
        let _ = self.options;
        Err(format!(
            "{}: writing a folder of region files is not supported in a browser page",
            self.folder.display()
        ))
    }

    /// Never saving in a page.
    #[must_use]
    pub const fn is_saving(&self) -> bool {
        false
    }

    /// Zero queued bytes in a page.
    #[must_use]
    pub const fn queued_bytes(&self) -> usize {
        0
    }

    /// Reports zero resident bytes and the configured queue cap into `ledger` under `"region_cache"`.
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        let cap = if self.options.queue_cap_bytes == 0 {
            MAX_SAVE_QUEUE_BYTES
        } else {
            self.options.queue_cap_bytes.min(MAX_SAVE_QUEUE_BYTES)
        };
        ledger.record("region_cache", 0, Some(cap as u64));
    }

    /// Zero writes in a page.
    #[must_use]
    pub fn report(&self) -> SaveReport {
        SaveReport::default()
    }

    /// Nothing queued in a page.
    ///
    /// # Errors
    /// Never in a page.
    pub fn flush(&self) -> Result<SaveReport, String> {
        Ok(SaveReport::default())
    }
}

/// Refused in a browser page, which cannot read region folders by path.
///
/// # Errors
/// Always in a browser page.
pub fn load_world_save(folder: &Path, _grid: &WorldGrid, _cap: usize) -> Result<WorldSave, String> {
    Err(format!(
        "{}: reading saved region files by path is not supported in a browser page",
        folder.display()
    ))
}

/// Refused in a browser page, which cannot write files by path (`encode_saved_world` works in
/// memory on both targets).
pub(super) fn write_world_file(path: &Path, _bytes: &[u8]) -> Result<(), String> {
    Err(format!("{}: writing a saved world file by path is not supported in a browser page", path.display()))
}

/// Refused in a browser page, which cannot read files by path (`decode_saved_world` works in
/// memory on both targets).
pub(super) fn read_world_file(path: &Path, _max_bytes: usize) -> Result<Vec<u8>, String> {
    Err(format!("{}: reading a saved world file by path is not supported in a browser page", path.display()))
}

/// No streaming region cache in a browser page.
pub struct Cache;

impl Cache {
    /// No cache, whatever the folder.
    #[must_use]
    pub fn new(_folder: PathBuf) -> Self {
        Self
    }

    /// Nothing is ever cached in a page.
    #[allow(dead_code)]
    pub(super) fn load_record(
        &mut self,
        _world: u64,
        _grid: &WorldGrid,
        _key: ChunkKey,
    ) -> Option<Arc<[u8]>> {
        None
    }

    /// Nothing is ever there.
    pub fn load(&mut self, _world: u64, _grid: &WorldGrid, _key: ChunkKey) -> Option<Option<ChunkCells>> {
        None
    }

    /// Nothing is written.
    pub fn store(&mut self, _world: u64, _grid: &WorldGrid, _key: ChunkKey, _cells: Option<&ChunkCells>) {}

    /// Zero writes in a page.
    #[must_use]
    pub fn report(&self) -> SaveReport {
        SaveReport::default()
    }

    /// Nothing to flush in a page.
    pub fn flush(&mut self) -> SaveReport {
        SaveReport::default()
    }

    /// Nothing to say.
    pub fn note(&mut self) -> Option<String> {
        None
    }

    /// Zero resident bytes in a browser page.
    #[must_use]
    pub const fn resident_bytes(&self) -> usize {
        0
    }

    /// Reports zero resident bytes into `ledger` under `"region_cache"`.
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        ledger.record("region_cache", 0, Some(MAX_SAVE_QUEUE_BYTES as u64));
    }
}
