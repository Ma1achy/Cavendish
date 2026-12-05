//! The wgpu device, created once and shared: by the renderer now, by the kernels from S5.
//!
//! Vulkan is the default backend on the build PC, with DX12 as the fallback; set `WGPU_BACKEND=dx12`
//! to choose it (research note §1). Creating a device costs a few tenths of a second, so a process
//! makes one [`Gpu`] and keeps it.
//!
//! ## What this crate is for
//! One wgpu device per process and what is needed to get pixels back from it: [`Gpu`], the
//! adapter reports `cav doctor` prints, and [`Gpu::read_rgba8`]. It re-exports `wgpu` so that every
//! crate uses the one pinned version.
//!
//! ## What it may depend on
//! Of the workspace, `cav-core` only (today it needs none of it).
//! It must not hold anything that knows what is being drawn or computed for a scene: no scene
//! spec, no renderer, no engine, no windows.

#![warn(missing_docs)]

pub use wgpu;

/// The optional features a device is made with wherever its adapter has them, natively and in a
/// page (where eframe makes the device, asked for in `cav-app`'s web platform): today the 32-bit
/// float depth with a stencil (`DEPTH32FLOAT_STENCIL8`), so that the stencil the world's stand-ins
/// are tested against (TASK-S25-21) leaves the depth's precision as it was. Without it the
/// renderer falls back to 24-bit depth (`cav_render::renderer::depth_format`).
#[must_use]
pub fn wanted_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    let page_timing =
        if cfg!(target_arch = "wasm32") { wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() };
    adapter.features() & (wgpu::Features::DEPTH32FLOAT_STENCIL8 | page_timing)
}

/// What a native device is asked for beyond [`wanted_features`], all profiling (TASK-S25-38,
/// `docs/research/profiler.md` §3). A page cannot choose: it asks for `timestamp-query` whenever
/// its adapter offers it ([`wanted_features`]) and has no pipeline statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuOptions {
    /// Timestamp queries: per pass, between passes and (where the adapter has it) inside a
    /// pass. Environment: `CAV_GPU_TIMING`.
    pub timing: bool,
    /// Pipeline statistics (vertex and fragment invocations of the scene pass), costlier than
    /// timestamps and so never on by default. Environment: `CAV_GPU_STATS`.
    pub statistics: bool,
}

impl GpuOptions {
    /// The options the environment asks for: `CAV_GPU_TIMING` and `CAV_GPU_STATS`, each on when
    /// set to anything.
    #[must_use]
    pub fn from_env() -> Self {
        let set = |name: &str| std::env::var_os(name).is_some();
        Self { timing: set("CAV_GPU_TIMING") || set("CAV_GPU_STATS"), statistics: set("CAV_GPU_STATS") }
    }
}

/// How many times a thread has waited for the GPU with a blocking poll ([`Gpu::wait_idle`]) in
/// this process. A frame that draws must not add to it (`gpu.blocking_polls`, PR-G1); the
/// picture-taking read-backs do, by design.
static BLOCKING_POLLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The process's count of blocking waits for the GPU so far ([`Gpu::wait_idle`]).
#[must_use]
pub fn blocking_polls() -> u64 {
    BLOCKING_POLLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Counts one blocking wait (the native choke point calls it; nothing else should).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn note_blocking_poll() {
    BLOCKING_POLLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The instance, adapter, device and queue, kept together. Cloning is cheap: wgpu's handles are
/// reference-counted.
#[derive(Clone, Debug)]
pub struct Gpu {
    /// wgpu's entry point: the backends that were enabled (Vulkan and DX12, or what
    /// `WGPU_BACKEND` names).
    pub instance: wgpu::Instance,
    /// The physical adapter the device was made on: the most capable one found.
    pub adapter: wgpu::Adapter,
    /// The device: what buffers, textures and pipelines are made with.
    pub device: wgpu::Device,
    /// The device's queue: what commands and buffer writes are submitted to.
    pub queue: wgpu::Queue,
}

/// What `cav doctor` prints about one adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterReport {
    /// The adapter's name as its driver gives it (the graphics card's model).
    pub name: String,
    /// The backend it is reached through, as wgpu names it: `Vulkan`, `Dx12`.
    pub backend: String,
    /// What sort of adapter it is, as wgpu names it: `DiscreteGpu`, `IntegratedGpu`, `Cpu`.
    pub kind: String,
    /// The driver's name and version; empty when the backend reports neither.
    pub driver: String,
}

impl AdapterReport {
    fn of(info: &wgpu::AdapterInfo) -> Self {
        Self {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            kind: format!("{:?}", info.device_type),
            driver: format!("{} {}", info.driver, info.driver_info).trim().to_owned(),
        }
    }
}

impl std::fmt::Display for AdapterReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} · {} · {}", self.name, self.backend, self.kind)?;
        if !self.driver.is_empty() {
            write!(f, " · driver {}", self.driver)?;
        }
        Ok(())
    }
}

// The platform seam: how a device is made, how errors are caught and how pixels come back
// differ between a process (which may block) and a browser page (which may not). One module each.
#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(target_arch = "wasm32")]
mod web;

impl Gpu {
    /// Wraps a device made elsewhere: in the browser, eframe's (a page cannot block on making
    /// its own, and has one already). The four handles must belong together: the adapter the
    /// device was made on, from that instance, with the device's own queue.
    #[must_use]
    pub const fn from_parts(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Self {
        Self { instance, adapter, device, queue }
    }

    /// The adapter the device was created on.
    #[must_use]
    pub fn adapter_report(&self) -> AdapterReport {
        AdapterReport::of(&self.adapter.get_info())
    }

    /// Copies a single-sample `R32Float` texture (such as `cav_render::PaneTarget`'s resolved
    /// conservative `min`-depth texture) back to the CPU as `width × height` `f32` values, rows
    /// top to bottom (`0.0` at the Reversed-Z infinite far plane / sky, `1.0` at the near plane).
    /// The texture must have been created with `COPY_SRC`. Waits for the GPU: for tests and
    /// offline inspection, never for an interactive frame.
    ///
    /// # Errors
    /// When `texture` is not single-sample `R32Float`, or when the GPU read-back fails (always on
    /// a browser page, where blocking on the GPU is refused).
    pub fn read_r32float(&self, texture: &wgpu::Texture) -> Result<Vec<f32>, String> {
        if texture.format() != wgpu::TextureFormat::R32Float || texture.sample_count() != 1 {
            return Err(format!(
                "expected a 1-sample R32Float texture, got {:?} at {} samples",
                texture.format(),
                texture.sample_count()
            ));
        }
        let bytes = self.read_rgba8(texture)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect())
    }
}
