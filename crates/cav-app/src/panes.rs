//! Where a pane's picture comes from. The shell asks a [`PaneSurface`] for a texture; the real one
//! draws with `cav-render` into a wgpu texture that egui shows as an image (panes are textures, not
//! paint callbacks: research note §1), and a null one lets the shell's layout and input be tested
//! with no GPU.

use std::sync::Arc;

use cav_gpu::Gpu;
use cav_render::{Frame, PaneTarget, Renderer};
use egui::mutex::RwLock;

/// Something that can show a view of the scene as an egui texture.
pub trait PaneSurface {
    /// The texture for pane `pane` at `size` pixels showing `frame`, or `None` if there is no GPU.
    /// `generation` changes whenever the engine's state does: the same `(generation, size)` means
    /// the same picture, so it need not be drawn again.
    fn texture(
        &mut self,
        pane: usize,
        size: [u32; 2],
        generation: u64,
        frame: Frame<'_>,
    ) -> Option<egui::TextureId>;

    /// Why pane `pane` could not be drawn, if the last attempt failed; the shell shows it in the pane.
    fn problem(&self, _pane: usize) -> Option<String> {
        None
    }

    /// Whether a pane's last picture left work for later frames (the world's meshes are made a
    /// few a frame): the shell asks for another frame while it does.
    fn busy(&self) -> bool {
        false
    }

    /// What the last picture could not draw, in words (the world's caps reached): the shell
    /// shows each as a badge. Empty when everything was drawn.
    fn notes(&self) -> Vec<String> {
        Vec::new()
    }

    /// The world's levels pane `pane`'s last picture drew, finest first (0 a chunk's mesh, `k` a
    /// brick of level `k`): what a legend of the level tint keys. Empty when it drew no world.
    fn world_levels(&self, _pane: usize) -> Vec<u8> {
        Vec::new()
    }

    /// Whether this surface draws 3D scene panes via [`Renderer`] (which opens `render.*` `L1`
    /// spans directly under `frame`).
    fn uses_gpu(&self) -> bool {
        false
    }

    /// Updates runtime post-processing quality caps from the window/viewport size (`TASK-S21-22`).
    fn set_post_caps(&mut self, _caps: cav_render::hdr::PostCaps) {}

    /// Installs (or clears) the scene's audio diagnostic overlay (`TASK-S31-11`), returning `true`
    /// when cached pane textures must be redrawn.
    fn set_audio_overlay(&mut self, _overlay: Option<cav_sim::AudioOverlayFrame>) -> bool {
        false
    }

    /// Installs (or clears) the engine's fluid grid for viewer slice/volume/streamline rendering
    /// (`TASK-S8-06`), returning `true` when cached pane textures must be redrawn.
    fn set_fluid_vis(&mut self, _rev: u64, _source: Option<cav_render::fluid_vis::FluidVisSource>) -> bool {
        false
    }

    /// Installs (or clears) a generic uniform-grid free-surface snapshot for 3D surface mesh
    /// rendering (`Smooth` or `Voxel`), returning `true` when cached pane textures must redraw.
    fn set_fluid_free_surface(
        &mut self,
        _rev: u64,
        _data: Option<std::sync::Arc<cav_core::fluid::FluidFreeSurfaceData>>,
    ) -> bool {
        false
    }

    /// Installs (or clears) an adaptive [`cav_core::fluid::OctreeGrid`] for the debug wireframe
    /// overlay, returning `true` when cached pane textures must redraw.
    fn set_fluid_octree(
        &mut self,
        _rev: u64,
        _grid: Option<std::sync::Arc<cav_core::fluid::OctreeGrid>>,
    ) -> bool {
        false
    }

    /// Installs (or clears) per-tower gravitational response maps for `TowerResponse` /
    /// `PhaseContribution` fluid slices/volumes across panes (`TASK-S8-03`), returning `true` when
    /// cached pane textures must redraw.
    fn set_fluid_responses(
        &mut self,
        _responses: std::collections::BTreeMap<
            usize,
            (u64, u64, std::sync::Arc<cav_core::fluid::FluidResponseMap>),
        >,
    ) -> bool {
        false
    }

    /// Resets per-frame render phase timing accumulators at the start of a profiled frame.
    fn begin_frame_telemetry(&mut self) {}

    /// Accumulated `(render_prep_ms, render_submit_ms)` across scene panes drawn this frame.
    fn frame_phase_ms(&self) -> (f64, f64) {
        (0.0, 0.0)
    }

    /// Snapshot of the last drawn scene frame's GPU and world statistics, when backed by a GPU renderer.
    fn render_stats(&self) -> Option<cav_render::RenderFrameStats> {
        None
    }

    /// Latest GPU pass timings from the renderer's non-blocking timestamp ring, when available.
    fn gpu_timing(&self) -> Option<cav_render::gpu_time::GpuFrameTimes> {
        None
    }

    /// Live GPU VRAM totals by ledger kind and rendering subsystem, when backed by a GPU renderer.
    fn gpu_vram(&self) -> Option<cav_render::GpuVramSnapshot> {
        None
    }

    /// Cached `(adapter_name, backend)` strings, when backed by a GPU renderer.
    fn gpu_adapter_info(&self) -> Option<(String, String)> {
        None
    }

    /// Whether the world renderer still has chunk meshes left to upload or build.
    fn world_incomplete(&self) -> bool {
        false
    }

    /// Whether the automatic emissive light volume still has clipmap cells waiting to be filled.
    fn has_pending_light_volume(&self) -> bool {
        false
    }

    /// Total automatic emissive light-volume cells waiting to be filled.
    fn pending_light_volume_cells(&self) -> u64 {
        0
    }

    /// Whether articulated voxel rigs still have bone meshes left to build.
    fn has_pending_rig_builds(&self) -> bool {
        false
    }
}

/// Logical window width threshold (points) at or below which a viewport is treated as a phone
/// layout (`390×844` pt), defaulting HDR post-processing to `off` (`TASK-S21-22`).
pub const PHONE_MAX_LOGICAL_WIDTH_PT: f32 = 600.0;

/// Chooses the platform and viewport [`cav_render::hdr::PostCaps`] (`PostCaps::phone()` on
/// compact phone viewports, `PostCaps::web()` in a browser page, else `PostCaps::desktop()`).
#[must_use]
pub const fn default_post_caps(logical_window_size: [f32; 2]) -> cav_render::hdr::PostCaps {
    let w = logical_window_size[0];
    let h = logical_window_size[1];
    let min_side = if w <= h { w } else { h };
    if w > 0.0 && h > 0.0 && (w <= PHONE_MAX_LOGICAL_WIDTH_PT || min_side <= 500.0) {
        cav_render::hdr::PostCaps::phone()
    } else if crate::platform::DEFAULT_POST_OFF {
        cav_render::hdr::PostCaps::web()
    } else {
        cav_render::hdr::PostCaps::desktop()
    }
}

/// No GPU: the shell draws an empty pane. For tests of layout and input.
#[derive(Debug, Default)]
pub struct NoSurface;

impl PaneSurface for NoSurface {
    fn texture(&mut self, _: usize, _: [u32; 2], _: u64, _: Frame<'_>) -> Option<egui::TextureId> {
        None
    }
}

struct Slot {
    target: PaneTarget,
    id: egui::TextureId,
    generation: u64,
    /// The world's levels its last picture drew, finest first.
    levels: Vec<u8>,
}

/// Panes drawn by `cav-render` and registered with egui's wgpu renderer.
pub struct GpuPanes {
    gpu: Gpu,
    renderer: Renderer,
    egui: Arc<RwLock<egui_wgpu::Renderer>>,
    slots: [Option<Slot>; cav_engine::MAX_PANES],
    /// How many times a pane has been drawn: tells a test or the profiler that an unchanged scene
    /// costs nothing.
    pub draws: u64,
    /// Whether each picture is made whole at once (a picture taken once, headless) rather than
    /// a few of the world's meshes a frame (a window).
    pub complete: bool,
    /// Why each pane's last draw failed, if it did.
    problems: [Option<String>; cav_engine::MAX_PANES],
    last_audio_overlay: Option<cav_sim::AudioOverlayFrame>,
    last_fluid_rev: Option<u64>,
    last_fluid_free_surface_rev: Option<u64>,
    last_fluid_octree_rev: Option<u64>,
    last_fluid_response_keys: std::collections::BTreeMap<usize, (u64, u64)>,
    frame_prep_ms: f64,
    frame_submit_ms: f64,
    adapter_name: String,
    adapter_backend: String,
}

impl GpuPanes {
    /// Panes on `gpu`, shown through `egui`'s renderer (eframe's, or a headless one).
    #[must_use]
    pub fn new(gpu: Gpu, egui: Arc<RwLock<egui_wgpu::Renderer>>) -> Self {
        let renderer = Renderer::new(&gpu);
        renderer.set_background_meshing(true);
        if crate::platform::DEFAULT_POST_OFF {
            renderer.set_post_caps(cav_render::hdr::PostCaps::web());
        }
        let report = gpu.adapter_report();
        Self {
            gpu,
            renderer,
            egui,
            slots: [const { None }; cav_engine::MAX_PANES],
            draws: 0,
            complete: false,
            problems: [const { None }; cav_engine::MAX_PANES],
            last_audio_overlay: None,
            last_fluid_rev: None,
            last_fluid_free_surface_rev: None,
            last_fluid_octree_rev: None,
            last_fluid_response_keys: std::collections::BTreeMap::new(),
            frame_prep_ms: 0.0,
            frame_submit_ms: 0.0,
            adapter_name: report.name,
            adapter_backend: report.backend,
        }
    }

    /// Reports CPU mesh caches (`"mesh_cache.body"`, `"mesh_cache.world"`) into `ledger`.
    pub fn cpu_mesh_memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        self.renderer.cpu_mesh_memory(ledger);
    }

    /// Reports CPU mesh caches and `self.gpu`'s GPU resource ledger into `ledger`.
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        self.renderer.memory(&self.gpu, ledger);
    }
}

impl PaneSurface for GpuPanes {
    fn texture(
        &mut self,
        pane: usize,
        size: [u32; 2],
        generation: u64,
        frame: Frame<'_>,
    ) -> Option<egui::TextureId> {
        let size = [size[0].max(1), size[1].max(1)];
        let slot = self.slots.get_mut(pane)?;
        let resized = slot.as_ref().is_none_or(|s| s.target.size() != size);
        if resized {
            let target = PaneTarget::new(&self.gpu, size);
            // The egui renderer is locked only for the registration, never across the UI.
            let mut egui = self.egui.write();
            let id = match slot.take() {
                Some(old) => {
                    egui.update_egui_texture_from_wgpu_texture(
                        &self.gpu.device,
                        target.encoded_view(),
                        wgpu_filter(),
                        old.id,
                    );
                    old.id
                }
                None => egui.register_native_texture(&self.gpu.device, target.encoded_view(), wgpu_filter()),
            };
            // One less than the wanted generation, so the new texture is drawn below.
            *slot = Some(Slot { target, id, generation: generation.wrapping_sub(1), levels: Vec::new() });
        }
        let slot = slot.as_mut().expect("just filled");
        if slot.generation != generation {
            // Whether it worked or not, this generation has been tried: no retry every frame.
            slot.generation = generation;
            self.draws += 1;
            let draw_res = if self.complete {
                self.renderer.draw_complete(&self.gpu, &slot.target, frame)
            } else {
                self.renderer.draw(&self.gpu, &slot.target, frame)
            };
            if draw_res.is_ok() {
                let stats = self.renderer.last_frame_stats();
                self.frame_prep_ms += stats.prep_ms;
                self.frame_submit_ms += stats.submit_ms;
            }
            self.problems[pane] = draw_res.err();
            slot.levels = self.renderer.world_levels();
            // Meshes, light-volume cells, or rig bones left for later frames: draw again next frame.
            if self.renderer.busy() {
                slot.generation = generation.wrapping_sub(1);
            }
        }
        if self.problems[pane].is_some() { None } else { Some(slot.id) }
    }

    fn problem(&self, pane: usize) -> Option<String> {
        self.problems.get(pane).cloned().flatten()
    }

    fn busy(&self) -> bool {
        self.renderer.busy()
    }

    fn notes(&self) -> Vec<String> {
        self.renderer.world_counts().1
    }

    fn world_levels(&self, pane: usize) -> Vec<u8> {
        self.slots.get(pane).and_then(Option::as_ref).map(|s| s.levels.clone()).unwrap_or_default()
    }

    fn uses_gpu(&self) -> bool {
        true
    }

    fn set_post_caps(&mut self, caps: cav_render::hdr::PostCaps) {
        if self.renderer.post_caps() != caps {
            self.renderer.set_post_caps(caps);
        }
    }

    fn set_audio_overlay(&mut self, overlay: Option<cav_sim::AudioOverlayFrame>) -> bool {
        if self.last_audio_overlay == overlay {
            return false;
        }
        self.last_audio_overlay = overlay.clone();
        self.renderer.set_audio_overlay(overlay);
        for slot in self.slots.iter_mut().flatten() {
            slot.generation = slot.generation.wrapping_sub(1);
        }
        true
    }

    fn set_fluid_vis(&mut self, rev: u64, source: Option<cav_render::fluid_vis::FluidVisSource>) -> bool {
        let key = source.as_ref().map(|_| rev);
        if self.last_fluid_rev == key {
            return false;
        }
        self.last_fluid_rev = key;
        self.renderer.set_fluid_vis(source);
        for slot in self.slots.iter_mut().flatten() {
            slot.generation = slot.generation.wrapping_sub(1);
        }
        true
    }

    fn set_fluid_free_surface(
        &mut self,
        rev: u64,
        data: Option<std::sync::Arc<cav_core::fluid::FluidFreeSurfaceData>>,
    ) -> bool {
        let key = data.as_ref().map(|_| rev);
        if self.last_fluid_free_surface_rev == key {
            return false;
        }
        self.last_fluid_free_surface_rev = key;
        self.renderer.set_fluid_free_surface(data);
        for slot in self.slots.iter_mut().flatten() {
            slot.generation = slot.generation.wrapping_sub(1);
        }
        true
    }

    fn set_fluid_octree(
        &mut self,
        rev: u64,
        grid: Option<std::sync::Arc<cav_core::fluid::OctreeGrid>>,
    ) -> bool {
        let key = grid.as_ref().map(|_| rev);
        if self.last_fluid_octree_rev == key {
            return false;
        }
        self.last_fluid_octree_rev = key;
        self.renderer.set_fluid_octree(grid);
        for slot in self.slots.iter_mut().flatten() {
            slot.generation = slot.generation.wrapping_sub(1);
        }
        true
    }

    fn set_fluid_responses(
        &mut self,
        responses: std::collections::BTreeMap<
            usize,
            (u64, u64, std::sync::Arc<cav_core::fluid::FluidResponseMap>),
        >,
    ) -> bool {
        let next_keys: std::collections::BTreeMap<usize, (u64, u64)> =
            responses.iter().map(|(&tower, (f_rev, s_rev, _))| (tower, (*f_rev, *s_rev))).collect();
        if self.last_fluid_response_keys == next_keys {
            return false;
        }
        self.last_fluid_response_keys = next_keys;
        let maps = responses.into_iter().map(|(tower, (_, _, map))| (tower, map)).collect();
        self.renderer.set_fluid_responses(maps);
        for slot in self.slots.iter_mut().flatten() {
            slot.generation = slot.generation.wrapping_sub(1);
        }
        true
    }

    fn begin_frame_telemetry(&mut self) {
        self.frame_prep_ms = 0.0;
        self.frame_submit_ms = 0.0;
    }

    fn frame_phase_ms(&self) -> (f64, f64) {
        (self.frame_prep_ms, self.frame_submit_ms)
    }

    fn render_stats(&self) -> Option<cav_render::RenderFrameStats> {
        Some(self.renderer.last_frame_stats())
    }

    fn gpu_timing(&self) -> Option<cav_render::gpu_time::GpuFrameTimes> {
        self.renderer.gpu_timing()
    }

    fn gpu_vram(&self) -> Option<cav_render::GpuVramSnapshot> {
        Some(self.renderer.gpu_vram_snapshot(&self.gpu))
    }

    fn gpu_adapter_info(&self) -> Option<(String, String)> {
        Some((self.adapter_name.clone(), self.adapter_backend.clone()))
    }

    fn world_incomplete(&self) -> bool {
        self.renderer.world_incomplete()
    }

    fn has_pending_light_volume(&self) -> bool {
        self.renderer.has_pending_light_volume()
    }

    fn pending_light_volume_cells(&self) -> u64 {
        self.renderer.pending_light_volume_cells()
    }

    fn has_pending_rig_builds(&self) -> bool {
        self.renderer.has_pending_rig_builds()
    }
}

/// The pane's texture is the pane's size in pixels, so the filter only matters while resizing.
const fn wgpu_filter() -> cav_gpu::wgpu::FilterMode {
    cav_gpu::wgpu::FilterMode::Linear
}
