//! Tracked GPU buffer, texture, and upload choke-points for `cav-render`
//! (`docs/research/profiler.md` §3.3).

use cav_gpu::Gpu;
pub use cav_gpu::memory::{BackendGpuMemory, GpuLedger, TrackedBuffer, TrackedTexture, texture_byte_size};
pub use cav_prof::memory::GpuMemoryKind;
use wgpu::util::BufferInitDescriptor;

/// Allocates an uninitialised GPU buffer tracked under `kind` in `gpu`'s [`GpuLedger`].
#[must_use]
pub fn buffer(
    gpu: &Gpu,
    kind: GpuMemoryKind,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> TrackedBuffer {
    gpu.tracked_buffer(
        kind,
        &wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false },
    )
}

/// Allocates an initialised GPU buffer tracked under `kind` and records `contents.len()` in
/// `bytes_uploaded`.
#[must_use]
pub fn buffer_init(
    gpu: &Gpu,
    kind: GpuMemoryKind,
    label: &str,
    contents: &[u8],
    usage: wgpu::BufferUsages,
) -> TrackedBuffer {
    gpu.tracked_buffer_init(kind, &BufferInitDescriptor { label: Some(label), contents, usage })
}

/// Allocates a GPU texture tracked under `kind` in `gpu`'s [`GpuLedger`].
#[must_use]
pub fn texture(gpu: &Gpu, kind: GpuMemoryKind, desc: &wgpu::TextureDescriptor<'_>) -> TrackedTexture {
    gpu.tracked_texture(kind, desc)
}

/// Writes `data` into `buffer` at `offset` and counts `data.len()` in `gpu`'s `bytes_uploaded`.
pub fn write_buffer(gpu: &Gpu, buffer: &wgpu::Buffer, offset: u64, data: &[u8]) {
    gpu.write_buffer(buffer, offset, data);
}
