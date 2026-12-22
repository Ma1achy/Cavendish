//! Tracked GPU buffer and texture handles, per-kind live/peak accounting, and `wgpu` 30.0.2
//! internal-counter cross-checks (`docs/research/profiler.md` §§3.3, 4.1, 11 `PR-M3`).

use std::ops::Deref;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cav_prof::memory::{GpuKindReport, GpuMemoryKind, MemoryLedger};
use wgpu::util::DeviceExt;

#[derive(Debug, Default)]
struct KindCounters {
    live_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    live_count: AtomicU64,
}

/// Device-scoped GPU resource ledger tracking live/peak bytes and object counts across all nine
/// [`GpuMemoryKind`] categories plus cumulative upload volume (`docs/research/profiler.md` §3.3).
#[derive(Debug, Default)]
pub struct GpuLedger {
    kinds: [KindCounters; 9],
    total_live_bytes: AtomicU64,
    total_peak_bytes: AtomicU64,
    bytes_uploaded: AtomicU64,
    buffers_created: AtomicU64,
    textures_created: AtomicU64,
}

impl GpuLedger {
    /// Creates an empty [`GpuLedger`].
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Records a raw GPU allocation of `bytes` under `kind`, returning an RAII [`GpuAllocationGuard`]
    /// that decrements `live_bytes` and `live_count` on drop.
    #[must_use]
    pub fn track_raw(self: &Arc<Self>, kind: GpuMemoryKind, bytes: u64) -> GpuAllocationGuard {
        let slot = &self.kinds[kind.index()];
        let kind_live = slot.live_bytes.fetch_add(bytes, Ordering::Relaxed).saturating_add(bytes);
        slot.live_count.fetch_add(1, Ordering::Relaxed);
        update_max(&slot.peak_bytes, kind_live);

        let total_live = self.total_live_bytes.fetch_add(bytes, Ordering::Relaxed).saturating_add(bytes);
        update_max(&self.total_peak_bytes, total_live);

        GpuAllocationGuard { ledger: Arc::clone(self), kind, bytes }
    }

    /// Records `bytes` uploaded to the GPU (`write_buffer`, `create_buffer_init`, `write_texture`).
    pub fn record_upload(&self, bytes: u64) {
        if bytes > 0 {
            self.bytes_uploaded.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    pub(crate) fn note_buffer_created(&self) {
        self.buffers_created.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn note_texture_created(&self) {
        self.textures_created.fetch_add(1, Ordering::Relaxed);
    }

    /// Live/peak report for a single [`GpuMemoryKind`].
    #[must_use]
    pub fn kind_report(&self, kind: GpuMemoryKind) -> GpuKindReport {
        let slot = &self.kinds[kind.index()];
        GpuKindReport {
            kind,
            live_bytes: slot.live_bytes.load(Ordering::Relaxed),
            peak_bytes: slot.peak_bytes.load(Ordering::Relaxed),
            live_count: slot.live_count.load(Ordering::Relaxed),
        }
    }

    /// Snapshot of currently live GPU bytes across all nine [`GpuMemoryKind`]s, without allocating.
    #[must_use]
    pub fn snapshot_kinds(&self) -> [u64; 9] {
        std::array::from_fn(|i| self.kinds[i].live_bytes.load(Ordering::Relaxed))
    }

    /// Total live GPU bytes across all [`GpuMemoryKind`]s.
    #[must_use]
    pub fn live_bytes(&self) -> u64 {
        self.total_live_bytes.load(Ordering::Relaxed)
    }

    /// Simultaneous peak GPU bytes across all [`GpuMemoryKind`]s.
    #[must_use]
    pub fn peak_bytes(&self) -> u64 {
        self.total_peak_bytes.load(Ordering::Relaxed)
    }

    /// Cumulative bytes uploaded to the GPU.
    #[must_use]
    pub fn bytes_uploaded(&self) -> u64 {
        self.bytes_uploaded.load(Ordering::Relaxed)
    }

    /// Cumulative tracked buffers created.
    #[must_use]
    pub fn buffers_created(&self) -> u64 {
        self.buffers_created.load(Ordering::Relaxed)
    }

    /// Cumulative tracked textures created.
    #[must_use]
    pub fn textures_created(&self) -> u64 {
        self.textures_created.load(Ordering::Relaxed)
    }

    /// Resets per-kind and total `peak_bytes` down to current `live_bytes`.
    pub fn reset_peaks(&self) {
        for slot in &self.kinds {
            let live = slot.live_bytes.load(Ordering::Relaxed);
            slot.peak_bytes.store(live, Ordering::Relaxed);
        }
        let total = self.total_live_bytes.load(Ordering::Relaxed);
        self.total_peak_bytes.store(total, Ordering::Relaxed);
    }

    /// Copies all nine per-kind GPU reports and cumulative counters into `ledger`.
    pub fn memory(&self, ledger: &mut MemoryLedger) {
        for kind in GpuMemoryKind::ALL {
            let r = self.kind_report(kind);
            ledger.record_gpu_kind(kind, r.live_bytes, r.peak_bytes, r.live_count);
        }
        ledger.record_gpu_totals(
            self.peak_bytes(),
            self.bytes_uploaded(),
            self.buffers_created(),
            self.textures_created(),
        );
    }
}

fn update_max(slot: &AtomicU64, candidate: u64) {
    let mut prev = slot.load(Ordering::Relaxed);
    while candidate > prev {
        match slot.compare_exchange_weak(prev, candidate, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => prev = actual,
        }
    }
}

/// RAII guard for a tracked GPU resource; subtracts `bytes` and `1` handle from its [`GpuLedger`]
/// when dropped.
#[derive(Debug)]
pub struct GpuAllocationGuard {
    ledger: Arc<GpuLedger>,
    kind: GpuMemoryKind,
    bytes: u64,
}

impl GpuAllocationGuard {
    /// Byte size accounted by this guard.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Category accounted by this guard.
    #[must_use]
    pub const fn kind(&self) -> GpuMemoryKind {
        self.kind
    }
}

impl Drop for GpuAllocationGuard {
    fn drop(&mut self) {
        let slot = &self.ledger.kinds[self.kind.index()];
        slot.live_bytes.fetch_sub(self.bytes, Ordering::Relaxed);
        slot.live_count.fetch_sub(1, Ordering::Relaxed);
        self.ledger.total_live_bytes.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// Reference-counted `wgpu::Buffer` paired with an `Arc<GpuAllocationGuard>` so cloning preserves
/// exact single-allocation accounting until the last handle drops.
#[derive(Clone, Debug)]
pub struct TrackedBuffer {
    raw: wgpu::Buffer,
    guard: Arc<GpuAllocationGuard>,
}

impl TrackedBuffer {
    /// Underlying `wgpu::Buffer`.
    #[must_use]
    pub const fn raw(&self) -> &wgpu::Buffer {
        &self.raw
    }

    /// Tracked [`GpuMemoryKind`].
    #[must_use]
    pub fn kind(&self) -> GpuMemoryKind {
        self.guard.kind()
    }
}

impl Deref for TrackedBuffer {
    type Target = wgpu::Buffer;

    fn deref(&self) -> &Self::Target {
        &self.raw
    }
}

/// Reference-counted `wgpu::Texture` paired with an `Arc<GpuAllocationGuard>` so cloning preserves
/// exact single-allocation accounting until the last handle drops.
#[derive(Clone, Debug)]
pub struct TrackedTexture {
    raw: wgpu::Texture,
    guard: Arc<GpuAllocationGuard>,
}

impl TrackedTexture {
    /// Underlying `wgpu::Texture`.
    #[must_use]
    pub const fn raw(&self) -> &wgpu::Texture {
        &self.raw
    }

    /// Tracked [`GpuMemoryKind`].
    #[must_use]
    pub fn kind(&self) -> GpuMemoryKind {
        self.guard.kind()
    }

    /// Accounted byte footprint of this texture.
    #[must_use]
    pub fn byte_size(&self) -> u64 {
        self.guard.bytes()
    }
}

impl Deref for TrackedTexture {
    type Target = wgpu::Texture;

    fn deref(&self) -> &Self::Target {
        &self.raw
    }
}

/// Independent GPU memory readings from `wgpu` 30.0.2's `counters` feature and sub-allocator report
/// (`PR-M3`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackendGpuMemory {
    /// `wgpu::HalCounters::buffer_memory` in bytes.
    pub buffer_memory: u64,
    /// `wgpu::HalCounters::texture_memory` in bytes.
    pub texture_memory: u64,
    /// Live HAL buffer count reported by `wgpu`.
    pub hal_buffers: u64,
    /// Live HAL texture count reported by `wgpu`.
    pub hal_textures: u64,
    /// `wgpu::HalCounters::memory_allocations` count.
    pub memory_allocations: u64,
    /// `wgpu::AllocatorReport::total_allocated_bytes` when supported by the backend.
    pub allocator_allocated_bytes: Option<u64>,
    /// `wgpu::AllocatorReport::total_reserved_bytes` when supported by the backend.
    pub allocator_reserved_bytes: Option<u64>,
}

impl BackendGpuMemory {
    /// Sum of `wgpu`'s `buffer_memory + texture_memory` (falling back to `allocator_allocated_bytes`
    /// only if both HAL counters are zero while the allocator reports active bytes).
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        let hal_sum = self.buffer_memory.saturating_add(self.texture_memory);
        match (hal_sum, self.allocator_allocated_bytes) {
            (0, Some(alloc)) => alloc,
            _ => hal_sum,
        }
    }
}

/// Bytes per sample for `format` on Vulkan / DX12 / WebGPU.
#[must_use]
pub fn format_bytes_per_sample(format: wgpu::TextureFormat) -> u64 {
    match format {
        wgpu::TextureFormat::Depth32FloatStencil8 => 8,
        wgpu::TextureFormat::Depth24Plus
        | wgpu::TextureFormat::Depth24PlusStencil8
        | wgpu::TextureFormat::Depth32Float => 4,
        wgpu::TextureFormat::Depth16Unorm => 2,
        wgpu::TextureFormat::Stencil8 => 1,
        other => u64::from(other.block_copy_size(None).unwrap_or(4)),
    }
}

/// Computes the uncompressed GPU byte footprint across all mip levels, array/3-D layers, and MSAA
/// samples of `desc`.
#[must_use]
pub fn texture_byte_size(desc: &wgpu::TextureDescriptor<'_>) -> u64 {
    let bps = format_bytes_per_sample(desc.format);
    let samples = u64::from(desc.sample_count.max(1));
    let mut total = 0u64;
    for mip in 0..desc.mip_level_count.max(1) {
        let w = u64::from((desc.size.width >> mip).max(1));
        let h = u64::from((desc.size.height >> mip).max(1));
        let d = if desc.dimension == wgpu::TextureDimension::D3 {
            u64::from((desc.size.depth_or_array_layers >> mip).max(1))
        } else {
            u64::from(desc.size.depth_or_array_layers.max(1))
        };
        total = total.saturating_add(
            w.saturating_mul(h).saturating_mul(d).saturating_mul(samples).saturating_mul(bps),
        );
    }
    total
}

impl crate::Gpu {
    /// Shared GPU memory ledger attached to this device.
    #[must_use]
    pub fn ledger(&self) -> &Arc<GpuLedger> {
        &self.ledger
    }

    /// Creates a `wgpu::Buffer` tracked under `kind` in this device's [`GpuLedger`].
    #[must_use]
    pub fn tracked_buffer(&self, kind: GpuMemoryKind, desc: &wgpu::BufferDescriptor<'_>) -> TrackedBuffer {
        let raw = self.device.create_buffer(desc);
        self.ledger.note_buffer_created();
        let guard = Arc::new(self.ledger.track_raw(kind, raw.size()));
        TrackedBuffer { raw, guard }
    }

    /// Creates an initialised `wgpu::Buffer` tracked under `kind`, recording `contents.len()` in
    /// `bytes_uploaded`.
    #[must_use]
    pub fn tracked_buffer_init(
        &self,
        kind: GpuMemoryKind,
        desc: &wgpu::util::BufferInitDescriptor<'_>,
    ) -> TrackedBuffer {
        let raw = self.device.create_buffer_init(desc);
        self.ledger.note_buffer_created();
        self.ledger.record_upload(desc.contents.len() as u64);
        let guard = Arc::new(self.ledger.track_raw(kind, raw.size()));
        TrackedBuffer { raw, guard }
    }

    /// Creates a `wgpu::Texture` tracked under `kind` in this device's [`GpuLedger`].
    #[must_use]
    pub fn tracked_texture(&self, kind: GpuMemoryKind, desc: &wgpu::TextureDescriptor<'_>) -> TrackedTexture {
        let bytes = texture_byte_size(desc);
        let raw = self.device.create_texture(desc);
        self.ledger.note_texture_created();
        let guard = Arc::new(self.ledger.track_raw(kind, bytes));
        TrackedTexture { raw, guard }
    }

    /// Writes `data` into `buffer` at `offset` and records `data.len()` in `bytes_uploaded`.
    pub fn write_buffer(&self, buffer: &wgpu::Buffer, offset: u64, data: &[u8]) {
        self.queue.write_buffer(buffer, offset, data);
        self.ledger.record_upload(data.len() as u64);
    }

    /// Copies this device's per-kind GPU memory ledger into `ledger`.
    pub fn memory(&self, ledger: &mut MemoryLedger) {
        self.ledger.memory(ledger);
    }

    /// Polls deferred resource cleanup and reads `wgpu` 30.0.2's internal HAL memory counters and
    /// sub-allocator report (`PR-M3`).
    #[must_use]
    pub fn backend_memory(&self) -> BackendGpuMemory {
        self.poll_cleanup();
        let c = self.device.get_internal_counters();
        let report = self.device.generate_allocator_report();
        BackendGpuMemory {
            buffer_memory: c.hal.buffer_memory.read().max(0) as u64,
            texture_memory: c.hal.texture_memory.read().max(0) as u64,
            hal_buffers: c.hal.buffers.read().max(0) as u64,
            hal_textures: c.hal.textures.read().max(0) as u64,
            memory_allocations: c.hal.memory_allocations.read().max(0) as u64,
            allocator_allocated_bytes: report.as_ref().map(|r| r.total_allocated_bytes),
            allocator_reserved_bytes: report.as_ref().map(|r| r.total_reserved_bytes),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_prof::memory::check_gpu_ledger_vs_backend;

    #[test]
    fn device_ledger_tracks_live_peak_counts_and_pr_m3_tolerance_with_64_mib_control() {
        let gpu_ledger = GpuLedger::new();
        let g_bricks = gpu_ledger.track_raw(GpuMemoryKind::WorldBricks, 32 << 20);
        let g_targets = Arc::new(gpu_ledger.track_raw(GpuMemoryKind::Targets, 16 << 20));
        let g_targets_clone = Arc::clone(&g_targets);
        gpu_ledger.record_upload(128 * 1024);

        assert_eq!(gpu_ledger.live_bytes(), 48 << 20);
        assert_eq!(gpu_ledger.peak_bytes(), 48 << 20);
        assert_eq!(gpu_ledger.kind_report(GpuMemoryKind::Targets).live_count, 1);

        // Dropping one `Arc` clone leaves the allocation live until the last clone drops.
        drop(g_targets_clone);
        assert_eq!(gpu_ledger.live_bytes(), 48 << 20);

        // Simulated backend sub-allocator rounding (+2 MiB over 48 MiB) passes `10 % + 4 MiB`.
        let ok = check_gpu_ledger_vs_backend(gpu_ledger.live_bytes(), 50 << 20);
        assert!(ok.passed, "{ok:?}");

        // PR-M3 failing control: a 64 MiB buffer allocated outside the ledger trips the check.
        let unledgered_backend = (50 << 20) + (64 << 20);
        let bad = check_gpu_ledger_vs_backend(gpu_ledger.live_bytes(), unledgered_backend);
        assert!(!bad.passed, "64 MiB unledgered buffer must fail PR-M3: {bad:?}");

        drop(g_targets);
        assert_eq!(gpu_ledger.live_bytes(), 32 << 20);
        assert_eq!(gpu_ledger.peak_bytes(), 48 << 20);
        drop(g_bricks);
        assert_eq!(gpu_ledger.live_bytes(), 0);

        let mut mem = MemoryLedger::empty();
        gpu_ledger.memory(&mut mem);
        assert_eq!(mem.gpu_live_bytes(), 0);
        assert_eq!(mem.gpu_peak_bytes(), 48 << 20);
        assert_eq!(mem.gpu_bytes_uploaded(), 128 * 1024);
    }
}
