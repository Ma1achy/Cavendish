//! The wgpu passes: one function draws a view of a scene into a texture it is given. The app's
//! panes, `cav render` and MCP `render_view` all call it; none of them needs a window.

use bytemuck::{Pod, Zeroable};
use cav_gpu::Gpu;
use cav_gpu::wgpu;
use cav_sim::DrawStyle;

use crate::camera::Camera;
use crate::scene::{Drawables, Line, Vertex};

/// The colour format of every pane: sRGB, so shaders work in linear light.
pub const COLOUR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// The same bytes without the sRGB decoding on read; see [`PaneTarget::encoded_view`].
const ENCODED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Top half-resolution bloom image size `[width, height]` and linear RGB texels (`U_1`).
pub type HdrBloomTop = ([u32; 2], Vec<[f32; 3]>);
/// The depth and stencil format of every pane on `device`: 32-bit float depth (S4's, so that no
/// picture's depth changes) with an 8-bit stencil, where the device has
/// [`wgpu::Features::DEPTH32FLOAT_STENCIL8`] (asked for natively and in the page wherever the
/// adapter has it, [`cav_gpu::wanted_features`]); else 24-bit depth with its stencil, core in
/// WebGPU. The stencil marks the samples the world's ready items drew, so that a stand-in draws
/// only where they drew nothing (TASK-S25-21, [`crate::world::WorldGpu::draw`]).
#[must_use]
pub fn depth_format(device: &wgpu::Device) -> wgpu::TextureFormat {
    if device.features().contains(wgpu::Features::DEPTH32FLOAT_STENCIL8) {
        wgpu::TextureFormat::Depth32FloatStencil8
    } else {
        wgpu::TextureFormat::Depth24PlusStencil8
    }
}

/// Whether `format` stores IEEE-754 32-bit floating-point depth (`Depth32Float` or
/// `Depth32FloatStencil8`), giving uniform logarithmic precision across `0.05 m … 10,000 km`
/// under Infinite Reversed-Z (`TASK-S25-47`, `WL-R1`). Fixed-point `Depth24PlusStencil8` returns
/// `false` so [`Camera::for_scene`] scales `near` with planetary/plane altitude.
#[must_use]
pub const fn is_float_depth(format: wgpu::TextureFormat) -> bool {
    matches!(format, wgpu::TextureFormat::Depth32Float | wgpu::TextureFormat::Depth32FloatStencil8)
}

/// Hardware polygon depth bias in Reversed-Z (`CompareFunction::GreaterEqual`, where `1.0` is the
/// near plane and `0.0` is infinity / sky): **positive** `constant`, `slope_scale` and `clamp`
/// push a surface **forward towards the camera** (increasing `ndc_z`), while **negative** values
/// push it **back away from the camera** (decreasing `ndc_z`).
#[must_use]
pub const fn reversed_z_depth_bias(constant: i32, slope_scale: f32, clamp: f32) -> wgpu::DepthBiasState {
    wgpu::DepthBiasState { constant, slope_scale, clamp }
}
/// Samples per pixel: lines and edges are antialiased by multisampling.
const SAMPLES: u32 = 4;

/// What to draw. The type is `cav-sim`'s, so that the engine can make one without knowing the renderer.
pub use cav_sim::SceneView as Frame;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    eye_lit: [f32; 4],
    viewport_ground: [f32; 4],
    phase: [f32; 4],
    ground_surface: [f32; 4],
    ground_line: [f32; 4],
    background: [f32; 4],
}

#[derive(Debug)]
enum PaneRouteTargets {
    /// Display route: `samples`× `Rgba8UnormSrgb` resolved in hardware into `colour` (`None` at 1x).
    Display {
        multisampled: Option<wgpu::TextureView>,
        _multisampled_tex: Option<crate::tracked::TrackedTexture>,
    },
    /// HDR route (`TASK-S21-17`): `samples`× `Rgba16Float` + `1x Rgba16Float` bloom resolve.
    Hdr(Box<crate::hdr::HdrPaneTargets>),
}

static GPU_RESOURCE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Monotonic per-process identifier for GPU resource sets (never a raw pointer address).
pub(crate) fn next_gpu_resource_id() -> u64 {
    GPU_RESOURCE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Generation id + lifetime token (`Arc<()>`) for safely caching per-pane [`wgpu::BindGroup`]s
/// referencing a subsystem's textures or buffers without retaining dropped views or leaking VRAM.
#[derive(Clone, Debug)]
pub(crate) struct ResourceStamp {
    pub(crate) id: u64,
    pub(crate) token: std::sync::Arc<()>,
}

impl ResourceStamp {
    pub(crate) fn new() -> Self {
        Self { id: next_gpu_resource_id(), token: std::sync::Arc::new(()) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PaneBgKind {
    CloudsC2MarchDepth,
    CloudsC2Composite,
    CloudsReprojComposite,
    HazeMarch,
    Rain,
    FluidVolume,
    SkyDiscSplatCompute,
    SkyDiscSplatDraw,
    SkyStarsCompute,
    SkyStarsDraw,
    EmitterSplatCompute,
}

#[derive(Debug)]
struct PaneBindGroupEntry {
    kind: PaneBgKind,
    gen_a: u64,
    gen_b: u64,
    extra: u64,
    token_a: std::sync::Weak<()>,
    token_b: Option<std::sync::Weak<()>>,
    group: std::sync::Arc<wgpu::BindGroup>,
}

/// Per-[`PaneTarget`] bind-group cache for passes binding `target.resolved_depth_view`, keyed by
/// subsystem [`ResourceStamp`] ids and automatically evicted whenever a subsystem drops or reallocates
/// its buffers/textures.
#[derive(Debug, Default)]
pub(crate) struct PaneBindGroupCache {
    entries: std::sync::Mutex<Vec<PaneBindGroupEntry>>,
}

impl PaneBindGroupCache {
    pub(crate) fn sweep(&self) {
        let mut guard = self.entries.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|e| {
            e.token_a.strong_count() > 0 && e.token_b.as_ref().is_none_or(|t| t.strong_count() > 0)
        });
    }

    pub(crate) fn get_or_create(
        &self,
        kind: PaneBgKind,
        stamp_a: &ResourceStamp,
        stamp_b: Option<&ResourceStamp>,
        extra: u64,
        make: impl FnOnce() -> wgpu::BindGroup,
    ) -> std::sync::Arc<wgpu::BindGroup> {
        let gen_a = stamp_a.id;
        let gen_b = stamp_b.map_or(0, |b| b.id);
        {
            let mut guard = self.entries.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.retain(|e| {
                e.token_a.strong_count() > 0 && e.token_b.as_ref().is_none_or(|t| t.strong_count() > 0)
            });
            if let Some(found) = guard
                .iter()
                .find(|e| e.kind == kind && e.gen_a == gen_a && e.gen_b == gen_b && e.extra == extra)
            {
                return std::sync::Arc::clone(&found.group);
            }
        }
        let group = std::sync::Arc::new(make());
        let mut guard = self.entries.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(found) =
            guard.iter().find(|e| e.kind == kind && e.gen_a == gen_a && e.gen_b == gen_b && e.extra == extra)
        {
            return std::sync::Arc::clone(&found.group);
        }
        guard.push(PaneBindGroupEntry {
            kind,
            gen_a,
            gen_b,
            extra,
            token_a: std::sync::Arc::downgrade(&stamp_a.token),
            token_b: stamp_b.map(|b| std::sync::Arc::downgrade(&b.token)),
            group: std::sync::Arc::clone(&group),
        });
        group
    }
}

pub(crate) fn resolve_pane_bg(
    cache: Option<&PaneBindGroupCache>,
    kind: PaneBgKind,
    stamp_a: Option<&ResourceStamp>,
    stamp_b: Option<&ResourceStamp>,
    extra: u64,
    make: impl FnOnce() -> wgpu::BindGroup,
) -> std::sync::Arc<wgpu::BindGroup> {
    if let (Some(c), Some(a)) = (cache, stamp_a) {
        c.get_or_create(kind, a, stamp_b, extra, make)
    } else {
        std::sync::Arc::new(make())
    }
}

/// Per-[`PaneTarget`] camera/projection history for Two-Phase Reversed-Z Hi-Z occlusion culling
/// (`TASK-S25-51`, `WL-O2`). Keyed per `PaneTarget` so multiple viewports/panes never corrupt one
/// another's Hi-Z pyramid.
#[derive(Debug)]
struct HizHistory {
    renderer_id: u64,
    world_id: u64,
    projection: Option<cav_sim::Projection>,
    prev_view_proj: cav_core::Mat4,
    prev_origin: cav_core::Vec3,
    prev_eye_world: cav_core::Vec3,
    prev_forward: cav_core::Vec3,
    prev_near: f64,
    valid: bool,
}

impl Default for HizHistory {
    fn default() -> Self {
        Self {
            renderer_id: 0,
            world_id: 0,
            projection: None,
            prev_view_proj: cav_core::Mat4::IDENTITY,
            prev_origin: cav_core::Vec3::ZERO,
            prev_eye_world: cav_core::Vec3::ZERO,
            prev_forward: cav_core::Vec3::ZERO,
            prev_near: 0.02,
            valid: false,
        }
    }
}

type HizDownsamplePassBgs = (u64, Vec<(usize, usize, wgpu::BindGroup)>);

/// The textures one pane is drawn into: the picture itself, the multisampled colour and depth
/// behind it, and the single-sample `R32Float` conservative `min`-resolved Reversed-Z depth (with
/// full Hi-Z mip pyramid). Make one per pane and remake it when the pane's size changes.
#[derive(Debug)]
pub struct PaneTarget {
    id: u64,
    size: [u32; 2],
    samples: u32,
    colour: crate::tracked::TrackedTexture,
    colour_view: wgpu::TextureView,
    encoded_view: wgpu::TextureView,
    /// Active colour route targets (`Rgba8UnormSrgb` display MSAA vs `Rgba16Float` HDR targets),
    /// swapped lazily so display-route panes hold `0` bytes of `Rgba16Float` targets and HDR panes
    /// drop the unused `4x Rgba8UnormSrgb` target (`docs/research/bloom-and-post.md` §§1.3, 4.2).
    route_targets: std::sync::Mutex<PaneRouteTargets>,
    depth: wgpu::TextureView,
    depth_only_view: wgpu::TextureView,
    _depth_tex: crate::tracked::TrackedTexture,
    resolved_depth: crate::tracked::TrackedTexture,
    resolved_depth_view: wgpu::TextureView,
    hiz_full_view: wgpu::TextureView,
    hiz_mip_views: Vec<wgpu::TextureView>,
    depth_resolve_bind_group: std::sync::Mutex<Option<(usize, wgpu::BindGroup)>>,
    hiz_resolve_bg: std::sync::Mutex<Option<(u64, wgpu::BindGroup)>>,
    hiz_cull_bg: std::sync::Mutex<Option<(u64, wgpu::BindGroup)>>,
    hiz_downsample_bgs: std::sync::Mutex<Option<HizDownsamplePassBgs>>,
    hiz_history: std::sync::Mutex<HizHistory>,
    bind_groups: PaneBindGroupCache,
    life_token: std::sync::Arc<()>,
}

impl PaneTarget {
    /// Textures for a pane of `size` pixels, `[width, height]` (each at least 1), at the renderer's
    /// 4 samples a pixel.
    #[must_use]
    pub fn new(gpu: &Gpu, size: [u32; 2]) -> Self {
        Self::with_samples(gpu, size, SAMPLES)
    }

    /// [`PaneTarget::new`] at `samples` a pixel (1 or 4), for a [`Renderer::with_samples`] of the
    /// same count. One sample a pixel is for tests that read each pixel as one item's (no pixel a
    /// blend); never for showing.
    #[must_use]
    pub fn with_samples(gpu: &Gpu, size: [u32; 2], samples: u32) -> Self {
        let size = [size[0].max(1), size[1].max(1)];
        let texture = |label, format, samples, usage, view_formats: &[wgpu::TextureFormat]| {
            crate::tracked::texture(
                gpu,
                crate::tracked::GpuMemoryKind::Targets,
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats,
                },
            )
        };
        use wgpu::TextureUsages as U;
        let colour = texture(
            "pane",
            COLOUR_FORMAT,
            1,
            U::RENDER_ATTACHMENT | U::TEXTURE_BINDING | U::COPY_SRC,
            &[ENCODED_FORMAT],
        );
        let encoded = wgpu::TextureViewDescriptor { format: Some(ENCODED_FORMAT), ..Default::default() };
        let view = wgpu::TextureViewDescriptor::default();
        let depth_tex = texture(
            "pane, depth",
            depth_format(&gpu.device),
            samples,
            U::RENDER_ATTACHMENT | U::TEXTURE_BINDING,
            &[],
        );
        let depth_only =
            wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() };
        let hiz_mips = crate::world::hiz_mip_count(size);
        let resolved_depth = crate::tracked::texture(
            gpu,
            crate::tracked::GpuMemoryKind::Targets,
            &wgpu::TextureDescriptor {
                label: Some("pane, resolved depth"),
                size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                mip_level_count: hiz_mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: U::RENDER_ATTACHMENT | U::TEXTURE_BINDING | U::STORAGE_BINDING | U::COPY_SRC,
                view_formats: &[],
            },
        );
        let resolved_depth_view = resolved_depth.create_view(&wgpu::TextureViewDescriptor {
            base_mip_level: 0,
            mip_level_count: Some(1),
            ..Default::default()
        });
        let hiz_full_view = resolved_depth.create_view(&view);
        let hiz_mip_views: Vec<wgpu::TextureView> = (0..hiz_mips)
            .map(|m| {
                resolved_depth.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: m,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let msaa_tex = (samples > 1)
            .then(|| texture("pane, multisampled", COLOUR_FORMAT, samples, U::RENDER_ATTACHMENT, &[]));
        let multisampled = msaa_tex.as_ref().map(|t| t.create_view(&view));
        Self {
            id: next_gpu_resource_id(),
            size,
            samples,
            colour_view: colour.create_view(&view),
            encoded_view: colour.create_view(&encoded),
            route_targets: std::sync::Mutex::new(PaneRouteTargets::Display {
                multisampled,
                _multisampled_tex: msaa_tex,
            }),
            depth: depth_tex.create_view(&view),
            depth_only_view: depth_tex.create_view(&depth_only),
            _depth_tex: depth_tex,
            resolved_depth_view,
            hiz_full_view,
            hiz_mip_views,
            resolved_depth,
            depth_resolve_bind_group: std::sync::Mutex::new(None),
            hiz_resolve_bg: std::sync::Mutex::new(None),
            hiz_cull_bg: std::sync::Mutex::new(None),
            hiz_downsample_bgs: std::sync::Mutex::new(None),
            hiz_history: std::sync::Mutex::new(HizHistory::default()),
            bind_groups: PaneBindGroupCache::default(),
            life_token: std::sync::Arc::new(()),
            colour,
        }
    }

    /// Unique stable identifier for this pane target within the process.
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    fn ensure_display_route(&self, gpu: &Gpu) {
        let mut guard = self.route_targets.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(*guard, PaneRouteTargets::Display { .. }) {
            return;
        }
        // Release `Rgba16Float` targets before allocating the `Rgba8UnormSrgb` MSAA target so peak
        // VRAM never holds both multisampled colour attachments at once.
        *guard = PaneRouteTargets::Display { multisampled: None, _multisampled_tex: None };
        let msaa_tex = (self.samples > 1).then(|| {
            crate::tracked::texture(
                gpu,
                crate::tracked::GpuMemoryKind::Targets,
                &wgpu::TextureDescriptor {
                    label: Some("pane, multisampled"),
                    size: wgpu::Extent3d {
                        width: self.size[0],
                        height: self.size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: self.samples,
                    dimension: wgpu::TextureDimension::D2,
                    format: COLOUR_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                },
            )
        });
        let multisampled = msaa_tex.as_ref().map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
        *guard = PaneRouteTargets::Display { multisampled, _multisampled_tex: msaa_tex };
    }

    fn ensure_hdr_route(&self, gpu: &Gpu, pipelines: &crate::hdr::HdrPipelines) {
        let mut guard = self.route_targets.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let pipe_id = std::ptr::from_ref(pipelines).addr();
        if let PaneRouteTargets::Hdr(existing) = &*guard
            && existing.pipelines_id == pipe_id
        {
            return;
        }
        // Release the `4x Rgba8UnormSrgb` target first so peak VRAM never holds both `4x` targets.
        *guard = PaneRouteTargets::Display { multisampled: None, _multisampled_tex: None };
        *guard = PaneRouteTargets::Hdr(Box::new(crate::hdr::HdrPaneTargets::new(
            gpu,
            self.size,
            self.samples,
            pipelines,
        )));
    }

    /// Returns `true` when this pane currently holds `Rgba16Float` HDR targets (`false` for data
    /// panes and beauty panes in the display route).
    #[must_use]
    pub fn has_hdr_targets(&self) -> bool {
        matches!(
            *self.route_targets.lock().unwrap_or_else(std::sync::PoisonError::into_inner),
            PaneRouteTargets::Hdr(_)
        )
    }

    /// Reads back the `1x Rgba16Float` plain-average bloom-resolve texture (`width × height` linear
    /// RGB triples, rows top to bottom) when the last draw on this target used the HDR route, or
    /// `Ok(None)` when it used the display route.
    ///
    /// # Errors
    /// When GPU read-back fails.
    pub fn read_hdr_resolved_rgb(&self, gpu: &Gpu) -> Result<Option<Vec<[f32; 3]>>, String> {
        enum ResolveSource {
            Ready(std::sync::Arc<crate::tracked::TrackedTexture>),
            OnDemand { pipeline: wgpu::RenderPipeline, bind_group: wgpu::BindGroup },
        }
        let source = {
            let guard = self.route_targets.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            match &*guard {
                PaneRouteTargets::Hdr(h) => {
                    if let Some(tex) = h
                        .last_resolved
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .as_ref()
                        .and_then(std::sync::Weak::upgrade)
                    {
                        ResolveSource::Ready(tex)
                    } else {
                        ResolveSource::OnDemand {
                            pipeline: h.resolve_pipeline.clone(),
                            bind_group: h.resolve_bind_group.clone(),
                        }
                    }
                }
                PaneRouteTargets::Display { .. } => return Ok(None),
            }
        };
        let tex = match source {
            ResolveSource::Ready(tex) => tex,
            ResolveSource::OnDemand { pipeline, bind_group } => {
                let extent = wgpu::Extent3d {
                    width: self.size[0].max(1),
                    height: self.size[1].max(1),
                    depth_or_array_layers: 1,
                };
                let temp = crate::tracked::texture(
                    gpu,
                    crate::tracked::GpuMemoryKind::Targets,
                    &wgpu::TextureDescriptor {
                        label: Some("hdr resolved readback"),
                        size: extent,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: crate::hdr::HDR_FORMAT,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                        view_formats: &[],
                    },
                );
                let view = temp.create_view(&wgpu::TextureViewDescriptor::default());
                let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("hdr resolve readback"),
                });
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("hdr resolve"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.draw(0..3, 0..1);
                }
                gpu.queue.submit([encoder.finish()]);
                std::sync::Arc::new(temp)
            }
        };
        crate::hdr::read_rgba16float_rgb(gpu, tex.raw()).map(Some)
    }

    /// The pane's size in pixels, `[width, height]`.
    #[must_use]
    pub const fn size(&self) -> [u32; 2] {
        self.size
    }

    /// The finished picture, for showing in a UI.
    #[must_use]
    pub const fn view(&self) -> &wgpu::TextureView {
        &self.colour_view
    }

    /// The finished picture with its bytes read as they are stored (sRGB-encoded), not decoded to
    /// linear light. This is the view a UI wants: egui treats texture values as already encoded,
    /// so giving it the decoding view would darken the picture.
    #[must_use]
    pub const fn encoded_view(&self) -> &wgpu::TextureView {
        &self.encoded_view
    }

    /// The finished picture's texture, for reading back.
    #[must_use]
    pub const fn texture(&self) -> &wgpu::Texture {
        self.colour.raw()
    }

    /// Depth-only view of the pane's attachment (`samples` samples/pixel), used by the
    /// conservative `min` Reversed-Z depth resolve pass.
    #[must_use]
    pub const fn depth_only_view(&self) -> &wgpu::TextureView {
        &self.depth_only_view
    }

    /// Single-sample `R32Float` texture holding the conservative `min`-resolved Reversed-Z depth
    /// of the last drawn frame (`0.0` at infinity / sky, `1.0` at `near`, larger = closer).
    #[must_use]
    pub const fn resolved_depth(&self) -> &wgpu::Texture {
        self.resolved_depth.raw()
    }

    /// View of [`Self::resolved_depth`].
    #[must_use]
    pub const fn resolved_depth_view(&self) -> &wgpu::TextureView {
        &self.resolved_depth_view
    }
}

/// Minimum byte capacity allocated when a grow-only scene vertex buffer is first created.
const MIN_SCENE_BUFFER_BYTES: u64 = 4096;

/// Buffer allocation and upload counters for [`Renderer`]'s persistent scene buffers
/// (`TASK-S25-46`, `WL-M4`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneBufferStats {
    /// Number of `wgpu::Buffer` creations for the scene globals uniform (`1` per [`Renderer`]).
    pub globals_allocs: u64,
    /// Number of `wgpu::BindGroup` creations for the scene globals (`1` per [`Renderer`]).
    pub bind_group_allocs: u64,
    /// Number of `wgpu::Buffer` creations (initial + power-of-two growth) for triangle vertices.
    pub triangle_allocs: u64,
    /// Number of `wgpu::Buffer` creations (initial + power-of-two growth) for thick-line instances.
    pub line_allocs: u64,
    /// Current capacity in bytes of the persistent triangle vertex buffer.
    pub triangle_capacity: u64,
    /// Current capacity in bytes of the persistent line instance buffer.
    pub line_capacity: u64,
    /// Total `queue.write_buffer` uploads issued to the scene buffers.
    pub writes: u64,
}

/// Snapshot of the last drawn scene frame's GPU and world statistics (`Copy`, zero allocations).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RenderFrameStats {
    /// Resident level-0 chunk meshes in `WorldGpu`.
    pub chunks_l0: usize,
    /// Resident coarse cubic bricks in `WorldGpu`.
    pub bricks_coarse: usize,
    /// Resident smooth Dual Contouring coarse surfaces in `WorldGpu`.
    pub surfaces: usize,
    /// Resident level-0 mesh vertices in `WorldGpu`.
    pub vertices: usize,
    /// Total draw calls issued during the last drawn pane (scene + world).
    pub draw_calls: u64,
    /// Indirect draw commands issued during the last drawn pane.
    pub indirect_draws: u64,
    /// Level-0 chunks queued in the last world draw list.
    pub chunks_drawn: u64,
    /// Coarse bricks/surfaces in the last world draw list.
    pub bricks_marched: u64,
    /// Pending automatic light-volume clipmap cells.
    pub pending_light_cells: u64,
    /// Bytes uploaded to the GPU in the last drawn pane.
    pub bytes_uploaded: u64,
    /// CPU time spent in scene/world preparation (`draw_with_world_route_depth` before submit), ms.
    pub prep_ms: f64,
    /// CPU time spent encoding passes and submitting to the GPU queue (`draw_things`), ms.
    pub submit_ms: f64,
}

/// Live GPU VRAM totals by [`cav_prof::memory::GpuMemoryKind`] and by rendering subsystem (`Copy`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuVramSnapshot {
    /// Total live GPU bytes recorded in `GpuLedger`.
    pub total_bytes: u64,
    /// Live GPU bytes per [`cav_prof::memory::GpuMemoryKind`] (`0..9`).
    pub by_kind: [u64; 9],
    /// Live GPU bytes for world chunk/surface geometry arenas.
    pub world_bytes: u64,
    /// Live GPU bytes for emissive lighting (flood-fill, light volume, top-K).
    pub light_bytes: u64,
    /// Live GPU bytes for sun-shadow occupancy and piece shadow maps.
    pub shadow_bytes: u64,
    /// Live GPU bytes for C1/C2 clouds.
    pub clouds_bytes: u64,
    /// Live GPU bytes for volumetric haze.
    pub haze_bytes: u64,
    /// Live GPU bytes for screen-space rain.
    pub rain_bytes: u64,
    /// Live GPU bytes for fluid visualisation.
    pub fluid_vis_bytes: u64,
}

/// Computes the new capacity when a grow-only scene buffer of `current` bytes needs `needed`
/// bytes within `max_buffer_size`; returns `None` when the existing buffer already fits.
fn grow_capacity(needed: u64, current: u64, max_buffer_size: u64) -> Option<u64> {
    if needed == 0 || needed <= current {
        return None;
    }
    let grown = needed
        .max(MIN_SCENE_BUFFER_BYTES)
        .checked_next_power_of_two()
        .map_or(max_buffer_size, |p| p.min(max_buffer_size))
        .max(needed);
    Some(grown)
}

#[derive(Debug)]
struct GrowBuffer {
    buffer: Option<crate::tracked::TrackedBuffer>,
    capacity: u64,
    allocs: u64,
}

impl GrowBuffer {
    const fn new() -> Self {
        Self { buffer: None, capacity: 0, allocs: 0 }
    }

    fn upload(
        &mut self,
        gpu: &Gpu,
        label: &str,
        contents: &[u8],
        usage: wgpu::BufferUsages,
    ) -> Option<(&wgpu::Buffer, u64)> {
        let needed = contents.len() as u64;
        if needed == 0 {
            return None;
        }
        if let Some(new_cap) = grow_capacity(needed, self.capacity, gpu.device.limits().max_buffer_size) {
            cav_prof::count!(work, "gpu.buffers_created", 1);
            self.buffer = Some(crate::tracked::buffer(
                gpu,
                crate::tracked::GpuMemoryKind::Other,
                label,
                new_cap,
                usage | wgpu::BufferUsages::COPY_DST,
            ));
            self.capacity = new_cap;
            self.allocs += 1;
        }
        let buf = self.buffer.as_ref().expect("allocated above");
        crate::tracked::write_buffer(gpu, buf, 0, contents);
        Some((buf.raw(), needed))
    }
}

/// Persistent grow-only scene uniform and vertex buffers (`TASK-S25-46`, `WL-M4`), replacing
/// per-frame `create_buffer_init` and `create_bind_group` allocations.
#[derive(Debug)]
struct SceneBuffers {
    globals: crate::tracked::TrackedBuffer,
    bind_group: wgpu::BindGroup,
    triangles: GrowBuffer,
    lines: GrowBuffer,
    writes: u64,
}

impl SceneBuffers {
    fn new(gpu: &Gpu, globals_layout: &wgpu::BindGroupLayout) -> Self {
        cav_prof::count!(work, "gpu.buffers_created", 1);
        let globals = crate::tracked::buffer(
            gpu,
            crate::tracked::GpuMemoryKind::Globals,
            "globals",
            size_of::<Globals>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout: globals_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() }],
        });
        Self { globals, bind_group, triangles: GrowBuffer::new(), lines: GrowBuffer::new(), writes: 0 }
    }

    const fn stats(&self) -> SceneBufferStats {
        SceneBufferStats {
            globals_allocs: 1,
            bind_group_allocs: 1,
            triangle_allocs: self.triangles.allocs,
            line_allocs: self.lines.allocs,
            triangle_capacity: self.triangles.capacity,
            line_capacity: self.lines.capacity,
            writes: self.writes,
        }
    }
}

/// Lazily compiled `Rgba16Float` scene, world, sky, resolve, and per-sample final-pass pipelines
/// (`TASK-S21-17`), built only on the first draw that enters the HDR route so display-only
/// renderers pay zero extra pipelines or dummy buffers.
#[derive(Debug)]
struct HdrGpuState {
    mesh: wgpu::RenderPipeline,
    line: wgpu::RenderPipeline,
    ground: wgpu::RenderPipeline,
    rig: wgpu::RenderPipeline,
    world: crate::world::WorldPipelines,
    sky: crate::sky::SkyPipelines,
    hdr: crate::hdr::HdrPipelines,
    resolve_scratch: crate::hdr::HdrResolveScratch,
    bloom_pyramid: crate::bloom::BloomPyramid,
    emitter_splat: crate::emitter_splat::EmitterSplatPipelines,
    emitter_splat_state: crate::emitter_splat::EmitterSplatState,
    sky_disc_splat: crate::sky::SkyDiscSplatPipelines,
    sky_disc_splat_state: crate::sky::SkyDiscSplatState,
    auto_exposure: Option<crate::auto_exposure::AutoExposureGpu>,
    sky_stars: crate::sky::SkyStarsPipelines,
    sky_stars_state: crate::sky::SkyStarsState,
}

#[allow(clippy::too_many_arguments)]
fn make_scene_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    depth: wgpu::TextureFormat,
    samples: u32,
    target_format: wgpu::TextureFormat,
    label: &str,
    vertex: &str,
    fragment: &str,
    buffer: Option<&wgpu::VertexBufferLayout<'_>>,
    xray: bool,
) -> wgpu::RenderPipeline {
    // X-ray: additive and see-through, with no depth test. Everything else: opaque with depth.
    let additive = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::SrcAlpha,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent::OVER,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vertex),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[buffer.cloned()],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth,
            depth_write_enabled: Some(!xray),
            depth_compare: Some(if xray {
                wgpu::CompareFunction::Always
            } else {
                wgpu::CompareFunction::GreaterEqual
            }),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(if xray { additive } else { wgpu::BlendState::REPLACE }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// The pipelines. Make one per device and keep it.
#[derive(Debug)]
pub struct Renderer {
    id: u64,
    scene_shader: wgpu::ShaderModule,
    scene_layout: wgpu::PipelineLayout,
    mesh: wgpu::RenderPipeline,
    mesh_xray: wgpu::RenderPipeline,
    line: wgpu::RenderPipeline,
    line_xray: wgpu::RenderPipeline,
    ground: wgpu::RenderPipeline,
    depth_resolve_layout: wgpu::BindGroupLayout,
    depth_resolve: wgpu::RenderPipeline,
    depth_format: wgpu::TextureFormat,
    world: crate::world::WorldPipelines,
    rig: crate::rig::RigPipelines,
    sky: crate::sky::SkyPipelines,
    /// Persistent grow-only uniform and vertex buffers for scene geometry (`TASK-S25-46`).
    scene_buffers: std::sync::Mutex<SceneBuffers>,
    /// The world's GPU copies (chunk meshes, the brick store), kept between frames.
    world_gpu: std::sync::Mutex<crate::world::WorldGpu>,
    /// Persistent instanced voxel-rig cache and GPU quad arena (`TASK-S6-32`).
    rig_gpu: std::sync::Mutex<crate::rig::RigGpu>,
    /// Persistent indexed GPU mesh cache for clipped polyhedra (`Pieces` Slice 1 & 2).
    pieces_gpu: std::sync::Mutex<crate::pieces::PieceGpu>,
    /// Lazily allocated directional depth-only sun shadow map for `BodyDraw::Pieces`.
    piece_shadow_gpu: std::sync::Mutex<Option<crate::pieces::PieceShadowGpu>>,
    /// The beauty look's sky dome state and lazily allocated atmosphere LUTs (`TASK-S21-04`).
    sky_gpu: std::sync::Mutex<crate::sky::SkyGpu>,
    /// C1 clouds configuration and lazily allocated `256 × 256` coverage tile (`TASK-S21-34`).
    clouds_gpu: std::sync::Mutex<crate::clouds::CloudsGpu>,
    /// Optional explicit post-effect override for the beauty look's `Rgba16Float` HDR route
    /// (`TASK-S21-17`). When `None` (the default), [`Self::draw`] resolves [`crate::hdr::HdrPost`]
    /// from the pane's [`crate::look::ResolvedLook::post`].
    hdr_post: std::sync::Mutex<Option<crate::hdr::HdrPost>>,
    /// Runtime post-processing quality caps (frame time, per-pane memory, pane size, web/phone
    /// default `Off`; `TASK-S21-22`).
    post_caps: std::sync::Mutex<crate::hdr::PostCaps>,
    /// Stateful frame-time cap tier tracker for `post_caps` (`TASK-S21-22`).
    post_cap_state: std::sync::Mutex<crate::hdr::PostCapState>,
    /// Lazily compiled `Rgba16Float` pipelines (`None` until a pane enters the HDR route).
    hdr_gpu: std::sync::Mutex<Option<HdrGpuState>>,
    /// Test-only fault and control knob for the `< 6 px` emitter splat rule (`TASK-S21-20`).
    splat_control: std::sync::Mutex<crate::emitter_splat::SplatControl>,
    /// Test-only control for deterministic vs temporal 8-bit sRGB dither (`TASK-S21-40`, `DAY-3`).
    dither_control: std::sync::Mutex<cav_core::photometry::DitherControl>,
    /// Test-only control for auto-exposure percentile rejection vs geometric mean (`TASK-S21-40`, `DAY-2`).
    auto_exposure_control: std::sync::Mutex<cav_core::photometry::AutoExposureControl>,
    /// Optional workgroup-count override for `cs_luminance_histogram` invariance tests (`1` vs `6`).
    auto_exposure_workgroups: std::sync::Mutex<Option<u32>>,
    /// Test-only control for sky-state pre-exposure (`TASK-S21-40`, `DAY-1`).
    pre_exposure_control: std::sync::Mutex<cav_core::photometry::PreExposureControl>,
    /// Monotonic frame index fed solely to `DitherControl::Temporal` (`DAY-3` failing control).
    hdr_frame_counter: std::sync::atomic::AtomicU32,
    /// Warning badge note from the last draw when an adapter lacks `Rgba16Float` support.
    post_note: std::sync::Mutex<Option<String>>,
    /// Volumetric haze medium parameters and explicit-override flag (`TASK-S21-23`).
    haze_params: std::sync::Mutex<crate::haze::HazeParamsState>,
    /// Runtime volumetric haze caps (`TASK-S21-23`).
    haze_caps: std::sync::Mutex<crate::haze::HazeCaps>,
    /// Stateful frame-time cap tracker for `haze_caps` (`TASK-S21-23`).
    haze_cap_state: std::sync::Mutex<crate::haze::HazeCapState>,
    /// Lazily compiled pipelines and half-resolution scratch texture for volumetric haze (`None`
    /// until haze draws with an attached light volume).
    haze_gpu: std::sync::Mutex<Option<crate::haze::HazeGpu>>,
    /// Warning badge note from the last draw when volumetric haze stepped down under a cap.
    haze_note: std::sync::Mutex<Option<String>>,
    /// Per-frame budget caps for `EmissiveQuality::TopK` (`TASK-S21-14`, `T11`).
    topk_caps: std::sync::Mutex<crate::light_topk::TopKCaps>,
    /// Adaptive frame-time cap state for `topk_caps` (`TASK-S21-14`).
    topk_cap_state: std::sync::Mutex<crate::light_topk::TopKCapState>,
    /// Test-only failing-control switch for `EmissiveQuality::TopK` (`T11`).
    topk_control: std::sync::Mutex<crate::light_topk::TopKControl>,
    /// Lazily allocated compute+composite pipelines and half-res history for `EmissiveQuality::TopK`.
    topk_gpu: std::sync::Mutex<Option<crate::light_topk::TopKGpu>>,
    /// Warning badge note from the last draw when `TopK` stepped down under a cap.
    topk_note: std::sync::Mutex<Option<String>>,
    /// Lazily compiled pipeline and uniform buffer for screen-space rain streaks and rainbow
    /// (`None` until a shaded pane draws with `precipitation_mm_h > 0.0`; `TASK-S21-39`).
    rain_gpu: std::sync::Mutex<Option<crate::rain::RainGpu>>,
    /// Test-only failing-control switch for rain wetness and streaks (`TASK-S21-39`).
    rain_control: std::sync::Mutex<crate::rain::RainControl>,
    /// Optional explicit linear-RGB background clear override for invariance tests (`TASK-S21-04`).
    background_colour: std::sync::Mutex<Option<[f32; 3]>>,
    /// Listener, source, ray, and probe diagnostic audio overlay (`TASK-S31-11`).
    audio_overlay: std::sync::Mutex<Option<cav_sim::AudioOverlayFrame>>,
    /// CPU + GPU fluid slice/volume/streamline visualisation state (`TASK-S8-06`).
    fluid_vis: std::sync::Mutex<crate::fluid_vis::FluidVisState>,
    /// The ring of timing queries (`TASK-S25-38`): inert where the device has no timestamp
    /// queries (native: `CAV_GPU_TIMING`; the page: when the browser offers `timestamp-query`).
    timer: crate::gpu_time::GpuTimer,
    /// [`cav_gpu::blocking_polls`] when the last frame ended, so the next frame's counter is the
    /// blocking waits made since.
    polls_seen: std::sync::atomic::AtomicU64,
    /// Last drawn frame's CPU prep/submit timings and draw/world counts.
    last_frame_stats: std::sync::Mutex<RenderFrameStats>,
    /// Samples a pixel the pipelines draw (the targets must match).
    samples: u32,
}

enum HizPyramidMode<'a> {
    Phase1Cull(&'a crate::world::WorldGpu, &'a crate::world::WorldDraw, &'a wgpu::BindGroup),
    EndDirect,
    EndIndirect(&'a wgpu::Buffer),
}

impl Renderer {
    /// Compiles the shaders and builds the pipelines, at 4 samples a pixel.
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        Self::with_samples(gpu, SAMPLES)
    }

    /// [`Renderer::new`] at `samples` a pixel (1 or 4), drawing into targets of the same count
    /// ([`PaneTarget::with_samples`]). One sample a pixel is for tests that read each pixel as one
    /// item's (S25's second interim review, M8); never for showing.
    #[must_use]
    pub fn with_samples(gpu: &Gpu, samples: u32) -> Self {
        let device = &gpu.device;
        let depth = depth_format(device);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cavendish"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });
        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene"),
            bind_group_layouts: &[Some(&globals_layout)],
            immediate_size: 0,
        });
        let mesh_buffer = wgpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4],
        };
        let line_buffer = wgpu::VertexBufferLayout {
            array_stride: size_of::<Line>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4],
        };
        let pipeline = |label: &str,
                        vertex: &str,
                        fragment: &str,
                        buffer: Option<&wgpu::VertexBufferLayout>,
                        xray: bool| {
            make_scene_pipeline(
                device,
                &layout,
                &shader,
                depth,
                samples,
                COLOUR_FORMAT,
                label,
                vertex,
                fragment,
                buffer,
                xray,
            )
        };
        let resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("depth resolve"),
            source: wgpu::ShaderSource::Wgsl(include_str!("depth_resolve.wgsl").into()),
        });
        let multisampled = samples > 1;
        let resolve_binding = u32::from(!multisampled);
        let depth_resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("depth resolve"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: resolve_binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled,
                },
                count: None,
            }],
        });
        let depth_resolve_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("depth resolve"),
            bind_group_layouts: &[Some(&depth_resolve_layout)],
            immediate_size: 0,
        });
        let depth_resolve = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("depth resolve"),
            layout: Some(&depth_resolve_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &resolve_shader,
                entry_point: Some("vs_resolve_depth"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &resolve_shader,
                entry_point: Some(if multisampled {
                    "fs_resolve_depth_msaa"
                } else {
                    "fs_resolve_depth_single"
                }),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R32Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let scene_buffers = std::sync::Mutex::new(SceneBuffers::new(gpu, &globals_layout));
        let mesh = pipeline("mesh", "vs_mesh", "fs_mesh", Some(&mesh_buffer), false);
        let mesh_xray = pipeline("mesh, x-ray", "vs_mesh", "fs_mesh", Some(&mesh_buffer), true);
        let line = pipeline("line", "vs_line", "fs_line", Some(&line_buffer), false);
        let line_xray = pipeline("line, x-ray", "vs_line", "fs_line", Some(&line_buffer), true);
        let ground = pipeline("ground", "vs_ground", "fs_ground", None, false);
        let world = crate::world::WorldPipelines::new(gpu, COLOUR_FORMAT, samples, depth);
        let rig = crate::rig::RigPipelines::new(
            gpu,
            world.light_layout(),
            world.aerial_layout(),
            world.sun_shadow_layout(),
            COLOUR_FORMAT,
            samples,
            depth,
        );
        Self {
            id: next_gpu_resource_id(),
            scene_shader: shader,
            scene_layout: layout,
            mesh,
            mesh_xray,
            line,
            line_xray,
            ground,
            depth_resolve_layout,
            depth_resolve,
            depth_format: depth,
            world,
            rig,
            sky: crate::sky::SkyPipelines::new(gpu, COLOUR_FORMAT, samples, depth),
            scene_buffers,
            world_gpu: std::sync::Mutex::new(crate::world::WorldGpu::default()),
            rig_gpu: std::sync::Mutex::new(crate::rig::RigGpu::default()),
            pieces_gpu: std::sync::Mutex::new(crate::pieces::PieceGpu::default()),
            piece_shadow_gpu: std::sync::Mutex::new(None),
            sky_gpu: std::sync::Mutex::new(crate::sky::SkyGpu::default()),
            clouds_gpu: std::sync::Mutex::new(crate::clouds::CloudsGpu::default()),
            hdr_post: std::sync::Mutex::new(None),
            post_caps: std::sync::Mutex::new(crate::hdr::PostCaps::desktop()),
            post_cap_state: std::sync::Mutex::new(crate::hdr::PostCapState::default()),
            hdr_gpu: std::sync::Mutex::new(None),
            splat_control: std::sync::Mutex::new(crate::emitter_splat::SplatControl::None),
            dither_control: std::sync::Mutex::new(cav_core::photometry::DitherControl::FixedSpatial),
            auto_exposure_control: std::sync::Mutex::new(
                cav_core::photometry::AutoExposureControl::Percentile50To95,
            ),
            auto_exposure_workgroups: std::sync::Mutex::new(None),
            pre_exposure_control: std::sync::Mutex::new(cav_core::photometry::PreExposureControl::Enabled),
            hdr_frame_counter: std::sync::atomic::AtomicU32::new(0),
            post_note: std::sync::Mutex::new(None),
            haze_params: std::sync::Mutex::new(crate::haze::HazeParamsState::default()),
            haze_caps: std::sync::Mutex::new(crate::haze::HazeCaps::desktop()),
            haze_cap_state: std::sync::Mutex::new(crate::haze::HazeCapState::default()),
            haze_gpu: std::sync::Mutex::new(None),
            haze_note: std::sync::Mutex::new(None),
            topk_caps: std::sync::Mutex::new(crate::light_topk::TopKCaps::desktop()),
            topk_cap_state: std::sync::Mutex::new(crate::light_topk::TopKCapState::default()),
            topk_control: std::sync::Mutex::new(crate::light_topk::TopKControl::None),
            topk_gpu: std::sync::Mutex::new(None),
            topk_note: std::sync::Mutex::new(None),
            rain_gpu: std::sync::Mutex::new(None),
            rain_control: std::sync::Mutex::new(crate::rain::RainControl::None),
            background_colour: std::sync::Mutex::new(None),
            audio_overlay: std::sync::Mutex::new(None),
            fluid_vis: std::sync::Mutex::new(crate::fluid_vis::FluidVisState::default()),
            timer: crate::gpu_time::GpuTimer::new(gpu),
            polls_seen: std::sync::atomic::AtomicU64::new(cav_gpu::blocking_polls()),
            last_frame_stats: std::sync::Mutex::new(RenderFrameStats::default()),
            samples,
        }
    }

    fn build_hdr_gpu_state(&self, gpu: &Gpu) -> HdrGpuState {
        let device = &gpu.device;
        let mesh_buffer = wgpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4],
        };
        let line_buffer = wgpu::VertexBufferLayout {
            array_stride: size_of::<Line>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4],
        };
        let make = |label: &str, vertex: &str, fragment: &str, buffer: Option<&wgpu::VertexBufferLayout>| {
            make_scene_pipeline(
                device,
                &self.scene_layout,
                &self.scene_shader,
                self.depth_format,
                self.samples,
                crate::hdr::HDR_FORMAT,
                label,
                vertex,
                fragment,
                buffer,
                false,
            )
        };
        HdrGpuState {
            mesh: make("mesh, hdr", "vs_mesh", "fs_mesh", Some(&mesh_buffer)),
            line: make("line, hdr", "vs_line", "fs_line", Some(&line_buffer)),
            ground: make("ground, hdr", "vs_ground", "fs_ground", None),
            rig: self.rig.make_hdr_pipeline(gpu, self.samples, self.depth_format, crate::hdr::HDR_FORMAT),
            world: self.world.new_sharing_layouts(
                gpu,
                crate::hdr::HDR_FORMAT,
                self.samples,
                self.depth_format,
            ),
            sky: crate::sky::SkyPipelines::new(gpu, crate::hdr::HDR_FORMAT, self.samples, self.depth_format),
            hdr: crate::hdr::HdrPipelines::new(gpu, self.samples),
            resolve_scratch: crate::hdr::HdrResolveScratch::new(),
            bloom_pyramid: crate::bloom::BloomPyramid::new(),
            emitter_splat: crate::emitter_splat::EmitterSplatPipelines::new(
                gpu,
                self.samples,
                self.depth_format,
            ),
            emitter_splat_state: crate::emitter_splat::EmitterSplatState::new(),
            sky_disc_splat: crate::sky::SkyDiscSplatPipelines::new(
                gpu,
                self.sky.layout(),
                self.sky.milky_way_layout(),
                self.samples,
                self.depth_format,
            ),
            sky_disc_splat_state: crate::sky::SkyDiscSplatState::new(),
            auto_exposure: None,
            sky_stars: crate::sky::SkyStarsPipelines::new(
                gpu,
                self.sky.layout(),
                self.samples,
                self.depth_format,
            ),
            sky_stars_state: crate::sky::SkyStarsState::new(),
        }
    }

    /// Draws `frame` into `target`. Returns when the commands are submitted, not when the GPU has
    /// finished; reading the texture back waits for it.
    ///
    /// # Errors
    /// When the scene needs a buffer larger than the device allows, or the GPU refuses the work.
    /// Nothing is drawn then; the target keeps its last picture.
    pub fn draw(&self, gpu: &Gpu, target: &PaneTarget, frame: Frame<'_>) -> Result<(), String> {
        self.draw_with_world(gpu, target, &frame, false)
    }

    /// [`Self::draw`] with every chunk mesh the world wants made now, not a few a frame: for a
    /// picture taken once (`cav render`, figures, tests), which has no later frame to finish in.
    ///
    /// # Errors
    /// As [`Self::draw`].
    pub fn draw_complete(&self, gpu: &Gpu, target: &PaneTarget, frame: Frame<'_>) -> Result<(), String> {
        self.draw_with_world(gpu, target, &frame, true)
    }

    /// Sets an explicit post-effect override for the beauty look's `Rgba16Float` HDR route
    /// (`TASK-S21-17`, [`crate::hdr::HdrPost`]), overriding `LookSpec::post` until
    /// [`Self::clear_hdr_post`] is called.
    pub fn set_hdr_post(&self, post: crate::hdr::HdrPost) {
        *self.hdr_post.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(post);
    }

    /// Clears any explicit [`Self::set_hdr_post`] override so each pane uses its own `LookSpec::post`.
    pub fn clear_hdr_post(&self) {
        *self.hdr_post.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Current explicit post-effect override (or [`crate::hdr::HdrPost::OFF`] when driven by `LookSpec::post`).
    #[must_use]
    pub fn hdr_post(&self) -> crate::hdr::HdrPost {
        self.hdr_post
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .unwrap_or(crate::hdr::HdrPost::OFF)
    }

    /// Returns `Some((size, levels))` when this renderer currently holds an allocated shared
    /// `Rgba16Float` [`crate::bloom::BloomPyramid`], or `None` when no bloom chain is allocated.
    #[must_use]
    pub fn bloom_pyramid_info(&self) -> Option<([u32; 2], usize)> {
        let guard = self.hdr_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let state = guard.as_ref()?;
        (state.bloom_pyramid.levels() > 0)
            .then_some((state.bloom_pyramid.size(), state.bloom_pyramid.levels()))
    }

    /// Sets runtime post-processing caps (`TASK-S21-22`, [`crate::hdr::PostCaps`]) and resets any
    /// prior frame-time step-down state.
    pub fn set_post_caps(&self, caps: crate::hdr::PostCaps) {
        *self.post_caps.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = caps;
        self.post_cap_state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).reset();
    }

    /// Current runtime post-processing caps (`TASK-S21-22`).
    #[must_use]
    pub fn post_caps(&self) -> crate::hdr::PostCaps {
        *self.post_caps.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Clears any sticky frame-time step-down override in `post_cap_state`.
    pub fn reset_post_caps(&self) {
        self.post_cap_state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).reset();
    }

    /// Releases the shared `Rgba16Float` [`crate::bloom::BloomPyramid`], resolve scratch, and
    /// emitter splat buffers back to `GpuLedger` (`0` post scratch bytes retained until the next
    /// HDR draw).
    pub fn clear_bloom_pyramid(&self) {
        if let Some(state) = self.hdr_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut() {
            state.bloom_pyramid.clear();
            state.resolve_scratch.clear();
            state.emitter_splat_state.clear();
            state.sky_disc_splat_state.clear();
            state.sky_stars_state.clear();
        }
    }

    /// Sets the `< 6 px` emitter splat rule control mode (`TASK-S21-20`, `T-BLM5` / `T-BLM5b`).
    pub fn set_splat_control(&self, control: crate::emitter_splat::SplatControl) {
        *self.splat_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = control;
    }

    /// Sets the 8-bit sRGB dither mode (`TASK-S21-40`, `DAY-3`).
    pub fn set_dither_control(&self, control: cav_core::photometry::DitherControl) {
        *self.dither_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = control;
    }

    /// Active 8-bit sRGB dither mode.
    #[must_use]
    pub fn dither_control(&self) -> cav_core::photometry::DitherControl {
        *self.dither_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Sets the auto-exposure luminance histogram reduction mode (`TASK-S21-40`, `DAY-2`).
    pub fn set_auto_exposure_control(&self, control: cav_core::photometry::AutoExposureControl) {
        *self.auto_exposure_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = control;
    }

    /// Overrides the histogram pass workgroup count (`Some(1)` vs `Some(6)` for determinism tests).
    pub fn set_auto_exposure_workgroups(&self, workgroups: Option<u32>) {
        *self.auto_exposure_workgroups.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = workgroups;
    }

    /// Sets the sky-state pre-exposure toggle (`TASK-S21-40`, `DAY-1`).
    pub fn set_pre_exposure_control(&self, control: cav_core::photometry::PreExposureControl) {
        *self.pre_exposure_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = control;
    }

    /// Drops lazily allocated auto-exposure GPU buffers and resets temporal history (`0 B` live).
    pub fn reset_auto_exposure(&self) {
        if let Some(state) = self.hdr_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut() {
            state.auto_exposure = None;
        }
    }

    /// Reads back the latest GPU auto-exposure histogram and metered `EV_auto` (`TASK-S21-40`,
    /// tests only; waits for the GPU).
    ///
    /// # Errors
    /// When GPU read-back or buffer mapping fails.
    pub fn read_auto_exposure(
        &self,
        gpu: &Gpu,
    ) -> Result<Option<crate::auto_exposure::AutoExposureReadback>, String> {
        let guard = self.hdr_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(state) = guard.as_ref() else { return Ok(None) };
        let Some(ae) = state.auto_exposure.as_ref() else { return Ok(None) };
        ae.readback(gpu, state.hdr.auto_exposure_out()).map(Some)
    }

    /// Restores the physical `< 6 px` emitter splat rule (`SplatControl::None`).
    pub fn clear_splat_control(&self) {
        self.set_splat_control(crate::emitter_splat::SplatControl::None);
    }

    /// Active `< 6 px` emitter splat rule control mode.
    #[must_use]
    pub fn splat_control(&self) -> crate::emitter_splat::SplatControl {
        *self.splat_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Reads back the top half-resolution `U_1` `Rgba16Float` bloom texture from the most recent HDR
    /// draw, returning `(top_size, linear_rgb_texels)` (or `None` if no bloom pyramid is active).
    ///
    /// # Errors
    /// When GPU read-back fails.
    pub fn read_hdr_bloom_top_rgb(&self, gpu: &Gpu) -> Result<Option<HdrBloomTop>, String> {
        let guard = self.hdr_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(state) = guard.as_ref() else { return Ok(None) };
        let Some(tex) = state.bloom_pyramid.top_texture() else { return Ok(None) };
        let top_size = [tex.width(), tex.height()];
        let data = crate::hdr::read_rgba16float_rgb(gpu, tex)?;
        Ok(Some((top_size, data)))
    }

    /// Reads back the full-resolution linear bloom contribution (`pane_size[0] × pane_size[1]`
    /// RGB triples, rows top to bottom) matching `hdr_bloom_tent_up` on `Cod13` in `hdr.wgsl`, or
    /// `None` if no bloom pyramid is currently populated.
    ///
    /// # Errors
    /// When GPU read-back fails.
    pub fn read_hdr_bloom_rgb(
        &self,
        gpu: &Gpu,
        pane_size: [u32; 2],
    ) -> Result<Option<Vec<[f32; 3]>>, String> {
        let Some((top_size, top_rgb)) = self.read_hdr_bloom_top_rgb(gpu)? else {
            return Ok(None);
        };
        let (w, h) = (pane_size[0], pane_size[1]);
        let mut out = Vec::with_capacity((w as usize) * (h as usize));
        for y in 0..h {
            for x in 0..w {
                out.push(crate::bloom::tent_upsample_pixel_f32(
                    &top_rgb,
                    top_size,
                    [x as i32, y as i32],
                    false,
                ));
            }
        }
        Ok(Some(out))
    }

    /// Sets volumetric haze medium parameters (`TASK-S21-23`, [`crate::haze::HazeParams`]),
    /// marking them as explicitly overridden so weather-coupled defaults do not overwrite `sigma_s`.
    pub fn set_haze_params(&self, params: crate::haze::HazeParams) {
        self.haze_params.lock().unwrap_or_else(std::sync::PoisonError::into_inner).set(params);
    }

    /// Current volumetric haze medium parameters (`TASK-S21-23`).
    #[must_use]
    pub fn haze_params(&self) -> crate::haze::HazeParams {
        self.haze_params.lock().unwrap_or_else(std::sync::PoisonError::into_inner).params()
    }

    /// Sets runtime volumetric haze caps (`TASK-S21-23`, [`crate::haze::HazeCaps`]) and resets
    /// any sticky frame-time step-down state.
    pub fn set_haze_caps(&self, caps: crate::haze::HazeCaps) {
        *self.haze_caps.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = caps;
        self.haze_cap_state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).reset();
    }

    /// Current runtime volumetric haze caps (`TASK-S21-23`).
    #[must_use]
    pub fn haze_caps(&self) -> crate::haze::HazeCaps {
        *self.haze_caps.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Clears any sticky frame-time step-down override in `haze_cap_state`.
    pub fn reset_haze_caps(&self) {
        self.haze_cap_state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).reset();
    }

    /// Drops the shared half-resolution haze scratch texture (`0` scratch bytes retained until the
    /// next haze draw), while keeping compiled pipelines and uniforms.
    pub fn clear_haze_scratch(&self) {
        if let Some(hg) = self.haze_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut() {
            hg.clear_scratch();
        }
    }

    /// Releases the entire lazily allocated volumetric haze GPU state (`0` bytes retained).
    pub fn clear_haze_gpu(&self) {
        *self.haze_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Total GPU bytes currently held by volumetric haze buffers and half-res scratch (`0` when
    /// haze has never run on a light volume or after [`Self::clear_haze_gpu`]).
    #[must_use]
    pub fn haze_bytes(&self) -> u64 {
        self.haze_gpu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map_or(0, crate::haze::HazeGpu::bytes_live)
    }

    /// Half-resolution `[width, height]` of the current haze scratch texture, if allocated.
    #[must_use]
    pub fn haze_half_res_size(&self) -> Option<[u32; 2]> {
        self.haze_gpu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .and_then(crate::haze::HazeGpu::half_res_size)
    }

    /// Reads back the half-resolution `Rgba16Float` volumetric haze march output (`[r, g, b]` in
    /// linear unit-white radiance, rows top to bottom) when allocated (waits for the GPU: tests
    /// only).
    ///
    /// # Errors
    /// When the GPU read-back or buffer mapping fails.
    pub fn read_haze_half_res_rgb(&self, gpu: &Gpu) -> Result<Option<Vec<[f32; 3]>>, String> {
        let guard = self.haze_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.as_ref().map(|hg| hg.read_half_res_rgb(gpu)).transpose().map(Option::flatten)
    }

    /// Sets per-frame caps for [`cav_sim::look::EmissiveQuality::TopK`] (`TASK-S21-14`, `T11`) and
    /// resets any sticky adaptive step-down state.
    pub fn set_topk_caps(&self, caps: crate::light_topk::TopKCaps) {
        *self.topk_caps.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = caps;
        self.topk_cap_state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).reset();
    }

    /// Current runtime per-frame caps for [`cav_sim::look::EmissiveQuality::TopK`].
    #[must_use]
    pub fn topk_caps(&self) -> crate::light_topk::TopKCaps {
        *self.topk_caps.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Clears sticky adaptive step-down state in `topk_cap_state`.
    pub fn reset_topk_caps(&self) {
        self.topk_cap_state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).reset();
    }

    /// Sets the test-only control switch for [`cav_sim::look::EmissiveQuality::TopK`] (`T11`).
    pub fn set_topk_control(&self, control: crate::light_topk::TopKControl) {
        *self.topk_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = control;
    }

    /// Releases `TopKGpu` pipelines and half-resolution temporal history (`0 B` live).
    pub fn clear_topk_gpu(&self) {
        *self.topk_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Total GPU VRAM currently held by `TopKGpu` (`0` when inactive or after [`Self::clear_topk_gpu`]).
    #[must_use]
    pub fn topk_vram_bytes(&self) -> u64 {
        self.topk_gpu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map_or(0, crate::light_topk::TopKGpu::vram_bytes)
    }

    /// Total GPU VRAM currently held across automatic emissive lighting (`FloodFill`, `LightVolume`,
    /// and `TopK` scratch/history; `0 B` on `Off` and `GlowOnly`).
    #[must_use]
    pub fn emissive_light_vram_bytes(&self) -> u64 {
        let world_bytes = self
            .world_gpu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active_emissive_light_bytes();
        world_bytes + self.topk_vram_bytes()
    }

    /// Sets the test-only failing-control mode for rain streaks and wetness (`TASK-S21-39`).
    pub fn set_rain_control(&self, control: crate::rain::RainControl) {
        *self.rain_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = control;
    }

    /// Sets or clears the listener, source, ray, and probe diagnostic audio overlay
    /// (`TASK-S31-11`).
    pub fn set_audio_overlay(&self, overlay: Option<cav_sim::AudioOverlayFrame>) {
        *self.audio_overlay.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = overlay;
    }

    /// Attaches (or clears) a staggered MAC fluid grid for 2D slice, 3D volume, and 3D RK4
    /// streamline rendering (`TASK-S8-06`).
    pub fn set_fluid_vis(&self, source: Option<crate::fluid_vis::FluidVisSource>) {
        self.fluid_vis.lock().unwrap_or_else(std::sync::PoisonError::into_inner).set_source(source);
    }

    /// Detaches any fluid grid and frees all fluid-vis GPU textures (`0 B` live).
    pub fn clear_fluid_vis(&self) {
        self.set_fluid_vis(None);
    }

    /// Attaches (or clears) a generic uniform-grid free-surface snapshot for 3D surface mesh
    /// rendering (`Smooth` Surface Nets or `Voxel` faces; `0 B` VRAM when disabled).
    pub fn set_fluid_free_surface(
        &self,
        data: Option<std::sync::Arc<cav_core::fluid::FluidFreeSurfaceData>>,
    ) {
        self.fluid_vis.lock().unwrap_or_else(std::sync::PoisonError::into_inner).set_free_surface(data);
    }

    /// Attaches (or clears) an adaptive [`cav_core::fluid::OctreeGrid`] for the debug wireframe
    /// overlay (`0 B` VRAM when disabled).
    pub fn set_fluid_octree(&self, grid: Option<std::sync::Arc<cav_core::fluid::OctreeGrid>>) {
        self.fluid_vis.lock().unwrap_or_else(std::sync::PoisonError::into_inner).set_octree(grid);
    }

    /// Attaches (or clears) a single default tower [`cav_core::fluid::FluidResponseMap`] for
    /// rendering `TowerResponse` and `PhaseContribution` fluid slices/volumes (`TASK-S8-03`).
    pub fn set_fluid_response(&self, response: Option<std::sync::Arc<cav_core::fluid::FluidResponseMap>>) {
        self.fluid_vis.lock().unwrap_or_else(std::sync::PoisonError::into_inner).set_response(response);
    }

    /// Attaches (or clears) the [`cav_core::fluid::FluidResponseMap`] for a specific `tower`
    /// index without aliasing other panes' tower selections (`TASK-S8-03`).
    pub fn set_fluid_response_for_tower(
        &self,
        tower: usize,
        response: Option<std::sync::Arc<cav_core::fluid::FluidResponseMap>>,
    ) {
        self.fluid_vis
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .set_response_for_tower(tower, response);
    }

    /// Installs the full per-tower set of [`cav_core::fluid::FluidResponseMap`] instances used by
    /// active panes (`TASK-S8-03`).
    pub fn set_fluid_responses(
        &self,
        responses: std::collections::BTreeMap<usize, std::sync::Arc<cav_core::fluid::FluidResponseMap>>,
    ) {
        self.fluid_vis.lock().unwrap_or_else(std::sync::PoisonError::into_inner).set_responses(responses);
    }

    /// Clears all attached tower fluid response maps.
    pub fn clear_fluid_response(&self) {
        self.set_fluid_response(None);
    }

    /// Sets the test-only failing-control mode for fluid visualisation (`TASK-S8-06`).
    pub fn set_fluid_vis_control(&self, control: cav_core::fluid::vis::FluidVisControl) {
        self.fluid_vis.lock().unwrap_or_else(std::sync::PoisonError::into_inner).control = control;
    }

    /// Restores production fluid visualisation behaviour (`FluidVisControl::None`).
    pub fn clear_fluid_vis_control(&self) {
        self.set_fluid_vis_control(cav_core::fluid::vis::FluidVisControl::None);
    }

    /// Total GPU bytes currently held by [`crate::fluid_vis::FluidVisGpu`] (`0 B` when disabled).
    #[must_use]
    pub fn fluid_vis_bytes(&self) -> u64 {
        self.fluid_vis.lock().unwrap_or_else(std::sync::PoisonError::into_inner).bytes_live()
    }

    /// Restores physical rain and wetness behaviour (`RainControl::None`).
    pub fn clear_rain_control(&self) {
        self.set_rain_control(crate::rain::RainControl::None);
    }

    /// Releases the lazily allocated rain GPU state (`0 B` retained).
    pub fn clear_rain_gpu(&self) {
        *self.rain_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Total GPU bytes currently held by [`crate::rain::RainGpu`] (`0 B` when rain has never run
    /// with `precipitation_mm_h > 0.0` or after [`Self::clear_rain_gpu`]).
    #[must_use]
    pub fn rain_bytes(&self) -> u64 {
        self.rain_gpu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map_or(0, crate::rain::RainGpu::bytes_live)
    }

    /// Draws `frame` into `target` explicitly demanding the `Rgba16Float` HDR route and per-sample
    /// final pass (refusing data-look panes and non-`Shaded` draw styles with a named
    /// [`crate::hdr::HdrRouteError`], rather than silently skipping to the display route).
    ///
    /// # Errors
    /// - [`crate::hdr::HdrRouteError::DataLookRefused`] when `frame` resolves to the data look.
    /// - [`crate::hdr::HdrRouteError::UnshadedStyleRefused`] when `frame.view.style` is not
    ///   `DrawStyle::Shaded`.
    /// - [`crate::hdr::HdrRouteError::InvalidExposure`] or
    ///   [`crate::hdr::HdrRouteError::InvalidBloomStrength`] when `hdr_post` carries invalid data.
    /// - [`crate::hdr::HdrRouteError::AdapterUnsupported`] when the adapter lacks `Rgba16Float`
    ///   support at this renderer's sample count.
    /// - [`crate::hdr::HdrRouteError::SampleCountMismatch`] or [`crate::hdr::HdrRouteError::Gpu`]
    ///   when target validation or GPU execution fails.
    pub fn draw_hdr_only(
        &self,
        gpu: &Gpu,
        target: &PaneTarget,
        frame: Frame<'_>,
    ) -> Result<(), crate::hdr::HdrRouteError> {
        self.draw_hdr_only_inner(gpu, target, frame, true)
    }

    fn draw_hdr_only_inner(
        &self,
        gpu: &Gpu,
        target: &PaneTarget,
        frame: Frame<'_>,
        build_next_hiz: bool,
    ) -> Result<(), crate::hdr::HdrRouteError> {
        let mut post = if let Some(override_post) =
            *self.hdr_post.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            override_post
        } else {
            match crate::look::ResolvedLook::of_pane(frame.view, frame.scene).post {
                Some(spec) => crate::hdr::HdrPost::from_spec(spec)?,
                None => crate::hdr::HdrPost::OFF,
            }
        };
        if !post.is_active() {
            post.forced = true;
        }
        self.draw_with_world_route_depth(gpu, target, &frame, true, Some(post), false, build_next_hiz)
    }

    /// [`Self::draw_hdr_only`] into an offscreen target of `size` pixels (`[width, height]`),
    /// returning sRGB-encoded RGBA8 bytes (`width × height × 4`).
    ///
    /// # Errors
    /// As [`Self::draw_hdr_only`].
    pub fn render_rgba_hdr_only(
        &self,
        gpu: &Gpu,
        frame: Frame<'_>,
        size: [u32; 2],
    ) -> Result<Vec<u8>, crate::hdr::HdrRouteError> {
        let target = PaneTarget::with_samples(gpu, size, self.samples);
        self.draw_hdr_only_inner(gpu, &target, frame, false)?;
        cav_prof::span!(L1, "render.readback");
        gpu.read_rgba8(target.texture()).map_err(crate::hdr::HdrRouteError::Gpu)
    }

    fn draw_with_world(
        &self,
        gpu: &Gpu,
        target: &PaneTarget,
        frame: &Frame<'_>,
        complete: bool,
    ) -> Result<(), String> {
        self.draw_with_world_route_depth(gpu, target, frame, complete, None, false, true)
            .map_err(|e| e.to_string())
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_with_world_route_depth(
        &self,
        gpu: &Gpu,
        target: &PaneTarget,
        frame: &Frame<'_>,
        complete: bool,
        explicit_hdr: Option<crate::hdr::HdrPost>,
        force_depth_resolve: bool,
        build_next_hiz: bool,
    ) -> Result<(), crate::hdr::HdrRouteError> {
        let result = self.draw_with_world_route_depth_inner(
            gpu,
            target,
            frame,
            complete,
            explicit_hdr,
            force_depth_resolve,
            build_next_hiz,
        );
        if result.is_err() {
            let mut stats = self.last_frame_stats.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            stats.prep_ms = 0.0;
            stats.submit_ms = 0.0;
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_with_world_route_depth_inner(
        &self,
        gpu: &Gpu,
        target: &PaneTarget,
        frame: &Frame<'_>,
        complete: bool,
        explicit_hdr: Option<crate::hdr::HdrPost>,
        force_depth_resolve: bool,
        build_next_hiz: bool,
    ) -> Result<(), crate::hdr::HdrRouteError> {
        use crate::hdr::{HdrControl, HdrRouteError};
        let prep_start = web_time::Instant::now();
        if target.samples != self.samples {
            return Err(HdrRouteError::SampleCountMismatch {
                target: target.samples,
                renderer: self.samples,
            });
        }
        *self.post_note.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self.haze_note.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self.topk_note.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        // The pane's look: its own, else the scene's (written into the view the world prepares by).
        let world_view = crate::look::with_scene_look(frame.view, frame.scene);
        let effective_look = world_view.look.unwrap_or_default();
        let resolved_look = crate::look::ResolvedLook::of(&world_view);

        let mut cap_note: Option<String> = None;
        let mut post = if let Some(demanded) = explicit_hdr {
            demanded
        } else if let Some(override_post) =
            *self.hdr_post.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            override_post
        } else if let Some(spec) = resolved_look.post {
            let caps = *self.post_caps.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let latest_times = self.timer.latest();
            let next_frame = self.timer.next_frame();
            let time_cap_tier = self
                .post_cap_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .update(spec.quality, &caps, latest_times.as_ref(), next_frame);
            let capped = crate::hdr::resolve_capped_post(spec, target.size, &caps, time_cap_tier);
            cap_note = capped.note;
            crate::hdr::HdrPost::from_spec(capped.effective)?
        } else {
            crate::hdr::HdrPost::OFF
        };
        post.dither_control = *self.dither_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        post.auto_exposure_control =
            *self.auto_exposure_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if cap_note.is_some() && !effective_look.is_data_layers() && frame.view.style == DrawStyle::Shaded {
            *self.post_note.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = cap_note;
        }
        let use_hdr_route = if let Some(demanded) = explicit_hdr {
            crate::hdr::validate_hdr_pane(frame.view.style, effective_look, &demanded)?;
            let supported = demanded.control != HdrControl::ForceUnavailable
                && crate::hdr::adapter_supports_hdr(&gpu.adapter, self.samples);
            if !supported {
                *self.post_note.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                    Some(crate::hdr::unavailable_badge(self.samples));
                return Err(HdrRouteError::AdapterUnsupported { samples: self.samples });
            }
            true
        } else if !post.is_active() {
            false
        } else if (effective_look.is_data_layers() || frame.view.style != DrawStyle::Shaded)
            && post.control != HdrControl::BypassDataRefusal
        {
            // Every data pane and non-`Shaded` draw style skips the HDR route (`TASK-S21-17`).
            false
        } else {
            crate::hdr::validate_hdr_pane(frame.view.style, effective_look, &post)?;
            let supported = post.control != HdrControl::ForceUnavailable
                && crate::hdr::adapter_supports_hdr(&gpu.adapter, self.samples);
            if !supported {
                *self.post_note.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                    Some(crate::hdr::unavailable_badge(self.samples));
                false
            } else {
                true
            }
        };

        let pre_ctrl = *self.pre_exposure_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if use_hdr_route {
            post.frame_index = self.hdr_frame_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let [width, height] = target.size;
        let camera = Camera::for_scene(
            frame.view,
            f64::from(width) / f64::from(height),
            frame.scene,
            is_float_depth(self.depth_format),
        );
        let splat_ctrl = *self.splat_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut world = self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        world.hdr_linear = use_hdr_route;
        let splat_active = use_hdr_route && post.bloom_strength > 0.0;
        world.splat_threshold_px = if splat_active { splat_ctrl.threshold_px() } else { 0.0 };
        world.splat_control_code = if splat_active { splat_ctrl.shader_code() } else { 0.0 };
        if let Some(solar) = resolved_look.solar {
            let mut sg = self.sky_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let obs_h = sg.sky.observer_height_m(frame.scene, &camera);
            let default_weather = cav_sim::weather::WeatherSpec::clear();
            let solar_atm = resolved_look
                .weather
                .and_then(|w| {
                    if w == default_weather
                        && sg.sky.atmosphere != cav_core::atmosphere::Atmosphere::clear_50km()
                    {
                        None
                    } else {
                        Some(w.to_atmosphere())
                    }
                })
                .unwrap_or(sg.sky.atmosphere);
            if use_hdr_route {
                let (daylight, pre) = crate::daylight::Daylight::from_solar_photometric(
                    &solar,
                    &solar_atm,
                    obs_h,
                    resolved_look.weather.as_ref(),
                    &sg.sky.night_sky,
                    sg.sky.photometry,
                    pre_ctrl,
                );
                world.daylight = daylight;
                world.set_pre_exposure(pre.scale());
                let sky_cloud =
                    crate::daylight::weather_sky_cloud_transmittance(resolved_look.weather.as_ref()) as f32;
                sg.sky.exposure_scale = pre.scale() * sky_cloud;
                sg.solar_pre_exposed = true;
                let ev_stops = post.exposure.ev.log2().clamp(
                    *cav_core::photometry::EXPOSURE_EV_RANGE.start(),
                    *cav_core::photometry::EXPOSURE_EV_RANGE.end(),
                );
                let night_tone = if post.exposure.night >= 0.5 {
                    cav_core::photometry::NightTone::BlueShift
                } else {
                    cav_core::photometry::NightTone::Off
                };
                if let Ok(expo_u) =
                    crate::exposure::ExposureUniform::new(pre, ev_stops, sg.sky.photometry, night_tone)
                {
                    post.exposure = expo_u;
                }
            } else {
                world.daylight = crate::daylight::Daylight::from_solar(&solar, &solar_atm);
                world.set_pre_exposure(1.0);
                if sg.solar_pre_exposed {
                    sg.sky.exposure_scale = 1.0;
                    sg.solar_pre_exposed = false;
                }
            }
            if solar.moon_enabled {
                sg.sky.moon = crate::sky::MoonDisc {
                    enabled: true,
                    direction: crate::daylight::solar_direction(
                        solar.moon_altitude_deg,
                        solar.moon_azimuth_deg,
                    ),
                    elongation_rad: crate::daylight::solar_moon_elongation_rad(solar.moon_phase_deg),
                    ..sg.sky.moon
                };
            } else {
                sg.sky.moon.enabled = false;
            }
            sg.sky.stars.enabled = true;
            sg.sky.milky_way.enabled =
                crate::sky::MilkyWayField::needed_for_solar_altitude(solar.sun_altitude_deg);
        } else {
            world.set_pre_exposure(1.0);
            let mut sg = self.sky_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if sg.solar_pre_exposed {
                sg.sky.exposure_scale = 1.0;
                sg.solar_pre_exposed = false;
            }
        }
        let mut rig = self.rig_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut pieces = self.pieces_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let use_gpu_pieces = !matches!(frame.view.style, DrawStyle::Wireframe | DrawStyle::XRay)
            && frame.voxels.is_some_and(|v| v.bodies.iter().any(|b| b.pieces.is_some()));
        let (camera, things, world_id, base_want_hiz, hiz_frame, draw, rig_draw, piece_draw) = {
            cav_prof::span!(L1, "render.prepare");
            let has_scene_geom =
                !frame.scene.bodies.is_empty() || frame.lod.is_some_and(|l| !l.boxes.is_empty());
            let want_audio_overlay = frame.view.overlay.audio_rays || frame.view.overlay.audio_probes;
            let audio_overlay = if want_audio_overlay {
                self.audio_overlay.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
            } else {
                None
            };
            let mut things = {
                if has_scene_geom {
                    cav_prof::span!(L2, "render.scene");
                    let t = crate::scene::drawables_hiding_scene(
                        frame.scene,
                        frame.view.style,
                        frame.highlight,
                        camera.origin,
                        frame.time,
                        frame.voxels,
                        &frame.view.hidden,
                        true,
                        use_gpu_pieces,
                    );
                    let t = crate::scene::with_lod(t, frame.lod, camera.origin, frame.view.style);
                    crate::scene::with_audio_overlay(
                        t,
                        audio_overlay.as_ref(),
                        camera.origin,
                        frame.view.style,
                        frame.view.overlay.audio_rays,
                        frame.view.overlay.audio_probes,
                    )
                } else {
                    let t = crate::scene::drawables_hiding_scene(
                        frame.scene,
                        frame.view.style,
                        frame.highlight,
                        camera.origin,
                        frame.time,
                        frame.voxels,
                        &frame.view.hidden,
                        true,
                        use_gpu_pieces,
                    );
                    let t = crate::scene::with_lod(t, frame.lod, camera.origin, frame.view.style);
                    crate::scene::with_audio_overlay(
                        t,
                        audio_overlay.as_ref(),
                        camera.origin,
                        frame.view.style,
                        frame.view.overlay.audio_rays,
                        frame.view.overlay.audio_probes,
                    )
                }
            };
            {
                let mut fv = self.fluid_vis.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let show_streamlines = frame.view.overlay.fluid.streamlines.enabled
                    || fv.control == cav_core::fluid::vis::FluidVisControl::IgnoreFluidToggleControl;
                if show_streamlines {
                    fv.append_streamline_lines(
                        &frame.view.overlay.fluid.streamlines,
                        camera.origin,
                        &mut things.lines,
                    );
                }
            }
            check_sizes(&things, gpu.device.limits().max_buffer_size).map_err(HdrRouteError::Gpu)?;
            let mats = frame.scene.world.as_ref().map_or(&[][..], |w| w.materials.as_slice());
            let _ = world.sync_visual_sway_from_materials(mats);
            let rig_sway_rule = frame
                .scene
                .materials
                .iter()
                .find_map(|m| m.sway.as_ref())
                .map(crate::sway::SwayRule::from_spec)
                .unwrap_or_else(|| {
                    crate::sway::SwayRule::from_spec(&cav_sim::materials::SwayRuleSpec::oak_foliage())
                });
            let mut wind_state = crate::sway::WindFrameState::resolve(
                frame.scene,
                frame.time,
                camera.origin,
                resolved_look.visual_sway,
                0.0,
            );
            if wind_state.wind0[0] >= 0.5 {
                wind_state.wind2[3] = world.max_sway_displacement_m(wind_state.wind0[2], wind_state.wind0[3]);
            }
            world.set_wind_state(wind_state);
            let rain_ctrl = *self.rain_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let wetness = resolved_look.weather.map_or(0.0, |w| w.ground_wetness as f32);
            world.set_rain(wetness, rain_ctrl == crate::rain::RainControl::DryAlbedo);
            let rig_daylight = world.daylight.uniform_with_hdr(
                resolved_look.daylight && frame.view.style == DrawStyle::Shaded,
                use_hdr_route,
            );
            let cam_fwd = camera.forward.to_f32();
            let is_ortho = frame.view.projection == cav_sim::Projection::Orthographic;
            let forward_ortho = [cam_fwd[0], cam_fwd[1], cam_fwd[2], if is_ortho { 1.0 } else { 0.0 }];
            let focal_px = if is_ortho {
                f64::from(target.size[1].max(1)) / (2.0 * camera.half_height.max(1.0e-9))
            } else {
                let eye_dist = camera.eye.length();
                let slope = if eye_dist > 1.0e-9 {
                    (camera.half_height / eye_dist).max(1.0e-9)
                } else {
                    (0.5 * cav_sim::FOV_Y_DEGREES).to_radians().tan().max(1.0e-9)
                };
                f64::from(target.size[1].max(1)) / (2.0 * slope)
            };
            let rig_draw = rig
                .prepare(
                    gpu,
                    &self.rig,
                    frame.scene,
                    crate::rig::RigViewParams {
                        pane_id: target.id(),
                        time: frame.time,
                        origin: camera.origin,
                        eye_rel: camera.eye.to_f32(),
                        eye_world: camera.origin + camera.eye,
                        view_proj: camera.view_proj.to_f32(),
                        focal_px,
                        ortho: is_ortho,
                        allow_lod: !complete,
                        complete,
                        highlight: frame.highlight,
                        style: frame.view.style,
                        hidden: &frame.view.hidden,
                        wind: wind_state,
                        sway_rule: rig_sway_rule,
                        daylight: rig_daylight,
                        forward_ortho,
                        voxel_colour: resolved_look.voxel_colour && frame.view.style == DrawStyle::Shaded,
                        ao_strength: if resolved_look.ambient_occlusion
                            && frame.view.style == DrawStyle::Shaded
                        {
                            crate::ao::STRENGTH
                        } else {
                            0.0
                        },
                        emitter_light: resolved_look.emitter_light
                            && resolved_look.emissive_quality.has_light_volume()
                            && frame.view.style == DrawStyle::Shaded,
                        pre_exposure: world.effective_pre_exposure(),
                    },
                )
                .map_err(HdrRouteError::Gpu)?;
            let world_id = frame.world.map_or(0, |w| w.world);
            let base_want_hiz = frame.world.is_some()
                && !matches!(frame.view.style, DrawStyle::XRay | DrawStyle::Wireframe)
                && !world.per_chunk_draw
                && !world.hiz_culling_disabled;
            let hiz_frame =
                self.build_hiz_frame(target, &camera, frame.view.projection, world_id, base_want_hiz);
            let draw = match frame.world {
                Some(w) => {
                    if resolved_look.emitter_light
                        && resolved_look.emissive_quality.has_light_volume()
                        && frame.view.style == DrawStyle::Shaded
                    {
                        world.prepare_auto_light_for_encoder(
                            gpu,
                            frame.scene,
                            w,
                            &camera,
                            resolved_look.emissive_quality,
                            complete,
                        );
                    } else {
                        world.clear_auto_light_pending();
                    }
                    gpu.checked(|| {
                        // A tower's LOD view names an explicit list; a camera pane on the cut steps the
                        // one-way handover (`TASK-S25-60`, `TASK-S25-64`); else an explicit cut list or
                        // the camera's clipmap (the control).
                        if let Some(list) = frame.lod.and_then(|l| l.list.as_deref()) {
                            world.prepare_list_with_hiz(
                                gpu,
                                &self.world,
                                w,
                                &world_view,
                                &camera,
                                target.size,
                                complete,
                                Some(list),
                                Some((&hiz_frame, base_want_hiz)),
                            )
                        } else if let Some(handover) = frame.lod.and_then(|l| l.handover.as_ref()) {
                            world.prepare_handover_with_hiz(
                                gpu,
                                &self.world,
                                w,
                                &world_view,
                                &camera,
                                target.size,
                                complete,
                                handover,
                                Some((&hiz_frame, base_want_hiz)),
                            )
                        } else {
                            let cut = frame.lod.and_then(|l| l.cut.as_deref());
                            world.prepare_list_with_hiz(
                                gpu,
                                &self.world,
                                w,
                                &world_view,
                                &camera,
                                target.size,
                                complete,
                                cut,
                                Some((&hiz_frame, base_want_hiz)),
                            )
                        }
                    })
                    .map_err(HdrRouteError::Gpu)?
                }
                None => {
                    world.clear_auto_light_pending();
                    None
                }
            };
            let piece_draw = if use_gpu_pieces {
                let prepared = pieces.prepare(
                    gpu,
                    target.id(),
                    frame.world.map(|w| w.world),
                    frame.scene,
                    frame.voxels,
                    &camera,
                    target.size,
                    frame.view.projection == cav_sim::Projection::Orthographic,
                    frame.view.style,
                    frame.highlight,
                    &frame.view.hidden,
                    frame.time,
                );
                if prepared.is_some() {
                    world.prepare_piece_uniform(
                        gpu,
                        &self.world,
                        frame.world.and_then(|w| w.grid.as_ref()),
                        &camera,
                        &world_view,
                        target.size,
                        resolved_look,
                    );
                }
                prepared
            } else {
                None
            };
            (camera, things, world_id, base_want_hiz, hiz_frame, draw, rig_draw, piece_draw)
        };
        // A validation error inside wgpu would otherwise be a panic; here it is an answer.
        {
            cav_prof::span!(L1, "render.encode");
            let sun_direction = resolved_look.solar.map_or(world.daylight.sun_direction, |s| {
                crate::daylight::solar_direction(s.sun_altitude_deg, s.sun_azimuth_deg)
            });
            let haze_params = self
                .haze_params
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .resolve(resolved_look.weather.as_ref());
            let haze_active = world.light_group().is_some()
                && (resolved_look.haze || haze_params.control == crate::haze::HazeControl::ForceOnDataLook);
            let haze_plan = if haze_active {
                let caps = *self.haze_caps.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let latest_times = self.timer.latest();
                let next_frame = self.timer.next_frame();
                let time_cap_steps = self
                    .haze_cap_state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .update(haze_params.steps, &caps, latest_times.as_ref(), next_frame);
                let plan = caps.plan(
                    target.size,
                    haze_params.steps,
                    world.haze_cores().len() as u32,
                    time_cap_steps,
                );
                if plan.note.is_some()
                    && ((!effective_look.is_data_layers() && frame.view.style == DrawStyle::Shaded)
                        || haze_params.control == crate::haze::HazeControl::ForceOnDataLook)
                {
                    *self.haze_note.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                        plan.note.clone();
                }
                Some(plan)
            } else {
                None
            };
            let topk_plan = if resolved_look.emissive_quality == cav_sim::look::EmissiveQuality::TopK
                && resolved_look.emitter_light
                && frame.view.style == DrawStyle::Shaded
                && !world.haze_cores().is_empty()
            {
                let caps = *self.topk_caps.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let ctrl = *self.topk_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let latest_times = self.timer.latest();
                let next_frame = self.timer.next_frame();
                let plan = self
                    .topk_cap_state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .plan(&caps, ctrl, latest_times.as_ref(), next_frame, world.haze_cores().len());
                if plan.note.is_some() && !effective_look.is_data_layers() {
                    *self.topk_note.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                        plan.note.clone();
                }
                Some(plan)
            } else {
                None
            };
            let prep_ms = prep_start.elapsed().as_secs_f64() * 1e3;
            let submit_start = web_time::Instant::now();
            gpu.checked(|| {
                self.draw_things(
                    gpu,
                    target,
                    frame.scene,
                    &camera,
                    &things,
                    frame.view.style,
                    frame.view.projection,
                    world_id,
                    resolved_look,
                    effective_look.is_data_layers(),
                    &frame.view.overlay.fluid,
                    sun_direction,
                    frame.time,
                    complete,
                    &mut world,
                    draw.as_ref(),
                    rig_draw.as_ref(),
                    piece_draw,
                    use_hdr_route.then_some(post),
                    haze_plan.as_ref().map(|p| (&haze_params, p)),
                    topk_plan.as_ref(),
                    force_depth_resolve,
                    base_want_hiz,
                    hiz_frame,
                    build_next_hiz,
                    prep_ms,
                    submit_start,
                );
            })
            .map_err(HdrRouteError::Gpu)
        }
    }

    /// Legacy ray-marched brick overdraw metric (`0.0` since `TASK-S25-48` unified all world LOD
    /// levels onto greedy-meshed `QuadArena` quads), kept so `cav bench flythrough` CSV columns
    /// remain unchanged.
    #[must_use]
    pub fn world_marched(&self) -> f64 {
        self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).marched
    }

    /// What the world's GPU copies hold: `[chunk meshes, bricks, mesh vertices]`, and what could
    /// not be drawn in the last frame.
    #[must_use]
    pub fn world_counts(&self) -> ([usize; 3], Vec<String>) {
        let world = self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut notes = world.notes.clone();
        notes.extend(world.light_notes.iter().cloned());
        if let Some(note) = self.post_note.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone() {
            notes.push(note);
        }
        if let Some(note) = self.haze_note.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone() {
            notes.push(note);
        }
        if let Some(note) = self.topk_note.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone() {
            notes.push(note);
        }
        (world.counts(), notes)
    }

    /// The last frame's meshing: how many chunk meshes have been made in all, and the milliseconds
    /// the last prepare spent making them ([`crate::world::WorldGpu::mesh_ms`]).
    #[must_use]
    pub fn world_meshing(&self) -> (u64, f64) {
        let world = self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        (world.meshed, world.mesh_ms)
    }

    /// What the last frame drew of the world, by `(level, key)` ([`crate::world::WorldGpu::drawn`]).
    #[must_use]
    pub fn world_drawn(&self) -> Vec<(u8, cav_core::voxel::world::ChunkKey)> {
        self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).drawn.clone()
    }

    /// Sorted unique LOD levels drawn of the world in the last frame without cloning `drawn`.
    #[must_use]
    pub fn world_levels(&self) -> Vec<u8> {
        let world = self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut mask = 0u16;
        let mut extra = Vec::new();
        for &(level, _) in &world.drawn {
            if level < 16 {
                mask |= 1u16 << level;
            } else if !extra.contains(&level) {
                extra.push(level);
            }
        }
        let mut levels = Vec::with_capacity(mask.count_ones() as usize + extra.len());
        let mut m = mask;
        while m != 0 {
            let bit = m.trailing_zeros() as u8;
            levels.push(bit);
            m &= m - 1;
        }
        if !extra.is_empty() {
            extra.sort_unstable();
            levels.extend(extra);
        }
        levels
    }

    /// Whether the last picture left chunk meshes to be made in later frames.
    #[must_use]
    pub fn world_incomplete(&self) -> bool {
        self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).incomplete
    }

    /// Whether the scene's automatic light volume still has clipmap cells waiting to be filled.
    #[must_use]
    pub fn has_pending_light_volume(&self) -> bool {
        self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).has_pending_auto_light()
    }

    /// Total number of clipmap cells still pending fill across all levels of the automatic light
    /// volume (`0` when settled or unallocated).
    #[must_use]
    pub fn pending_light_volume_cells(&self) -> u64 {
        self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).pending_auto_light_cells()
    }

    /// Whether articulated voxel rigs still have uncached bone meshes left to build in later frames.
    #[must_use]
    pub fn has_pending_rig_builds(&self) -> bool {
        self.rig_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).has_pending_builds()
    }

    /// Whether the renderer still has background or time-sliced frame work left to finish.
    #[must_use]
    pub fn busy(&self) -> bool {
        self.world_incomplete() || self.has_pending_light_volume() || self.has_pending_rig_builds()
    }

    /// Whether the world's chunk meshes are made off the frame, natively
    /// ([`crate::world::WorldGpu::set_background`], TASK-S25-10): on in the application's window
    /// and the flythrough bench; off by default, so that a test's frames are the same on every
    /// machine.
    pub fn set_background_meshing(&self, on: bool) {
        self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).set_background(on);
    }

    /// Sets the minimum coarse LOD level (`>= 1`) drawn via smooth Dual Contouring
    /// (`SurfaceArena`); levels below it draw as blocky `QuadArena` cubes.
    pub fn set_surface_min_level(&self, level: u8) {
        self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).set_surface_min_level(level);
    }

    /// Sets or clears an explicit linear-RGB background clear override (disabling the sky dome pass
    /// while `Some`), used by `SKY-1` background-clear invariance tests (`gpu_sky.rs`).
    pub fn set_background_colour(&self, colour: Option<[f32; 3]>) {
        *self.background_colour.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = colour;
    }

    /// Allocation and `write_buffer` upload counters of this renderer's persistent scene buffers
    /// (`TASK-S25-46`, `WL-M4`).
    #[must_use]
    pub fn scene_buffer_stats(&self) -> SceneBufferStats {
        self.scene_buffers.lock().unwrap_or_else(std::sync::PoisonError::into_inner).stats()
    }

    /// Cache sharing, batch, and quad-arena diagnostics for articulated voxel rigs (`TASK-S6-32`).
    #[must_use]
    pub fn rig_stats(&self) -> crate::rig::RigGpuStats {
        self.rig_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).stats()
    }

    /// Cache, culling, and GPU upload diagnostics for clipped polyhedra (`Pieces` Slice 1).
    #[must_use]
    pub fn piece_stats(&self) -> crate::pieces::PieceGpuStats {
        self.pieces_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).stats()
    }

    /// Test-only failing-control toggle: injects a stale rig transform (`Time::ZERO` + slight
    /// perturbation) to verify frame hash divergence (`RIG-1`).
    #[doc(hidden)]
    pub fn set_rig_stale_transform_for_test(&self, stale: bool) {
        self.rig_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).test_stale_transform = stale;
    }

    /// Test-only failing-control toggle: renders coplanar rig bone faces unculled and unflipped
    /// with `CompareFunction::GreaterEqual` (`RIG-2`).
    #[doc(hidden)]
    pub fn set_rig_coplanar_control_for_test(&self, unculled: bool) {
        self.rig_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).test_unculled_coplanar =
            unculled;
    }

    /// The world's pipelines and GPU copies, for tests of the culling against its CPU twin.
    pub fn world_parts(&self) -> (&crate::world::WorldPipelines, &std::sync::Mutex<crate::world::WorldGpu>) {
        (&self.world, &self.world_gpu)
    }

    /// Bytes currently allocated on the GPU for active world chunk/surface geometry arenas.
    #[must_use]
    pub fn world_gpu_bytes(&self) -> usize {
        self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).resident_geometry_gpu_bytes()
    }

    /// Bytes currently allocated for the sun-shadow occupancy volume and piece sun shadow map
    /// (`0` until a shaded pane enables `sun_shadows`).
    #[must_use]
    pub fn sun_shadow_bytes(&self) -> u64 {
        let world_bytes =
            self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).sun_shadow_bytes();
        let piece_bytes = self
            .piece_shadow_gpu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map_or(0, crate::pieces::PieceShadowGpu::allocated_bytes);
        world_bytes + piece_bytes
    }

    /// The beauty look's sky-dome configuration and GPU state ([`crate::sky::SkyGpu`]), for
    /// switching between [`crate::sky::SkyMode::Atmosphere`] and [`crate::sky::SkyMode::Analytic`],
    /// tuning the atmosphere medium, or planting test controls.
    #[must_use]
    pub fn sky_gpu(&self) -> &std::sync::Mutex<crate::sky::SkyGpu> {
        &self.sky_gpu
    }

    /// C1 clouds configuration and GPU state ([`crate::clouds::CloudsGpu`]), for setting cloud
    /// presets, wind coupling, or planting test controls (`TASK-S21-34`).
    #[must_use]
    pub fn clouds_gpu(&self) -> &std::sync::Mutex<crate::clouds::CloudsGpu> {
        &self.clouds_gpu
    }

    /// Bytes currently allocated by [`crate::clouds::CloudsGpu`] (`0` until a shaded pane
    /// enables `clouds` with `coverage > 0.0`).
    #[must_use]
    pub fn clouds_bytes(&self) -> u64 {
        self.clouds_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).allocated_bytes()
    }

    /// Snapshot of the last drawn frame's world counts, draw calls, and prep/submit timings.
    #[must_use]
    pub fn last_frame_stats(&self) -> RenderFrameStats {
        *self.last_frame_stats.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Zero-allocation snapshot of live GPU VRAM by ledger kind and rendering subsystem.
    #[must_use]
    pub fn gpu_vram_snapshot(&self, gpu: &Gpu) -> GpuVramSnapshot {
        let ledger = gpu.ledger();
        GpuVramSnapshot {
            total_bytes: ledger.live_bytes(),
            by_kind: ledger.snapshot_kinds(),
            world_bytes: self.world_gpu_bytes() as u64,
            light_bytes: self.emissive_light_vram_bytes(),
            shadow_bytes: self.sun_shadow_bytes(),
            clouds_bytes: self.clouds_bytes(),
            haze_bytes: self.haze_bytes(),
            rain_bytes: self.rain_bytes(),
            fluid_vis_bytes: self.fluid_vis_bytes(),
        }
    }

    /// Reports CPU mesh caches (`"mesh_cache.body"`, `"mesh_cache.world"`, `"mesh_cache.rig"`,
    /// `"mesh_cache.pieces"`) into `ledger`.
    pub fn cpu_mesh_memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        crate::scene::body_mesh_cache_memory(ledger);
        self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).memory(ledger);
        self.rig_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).memory(ledger);
        self.pieces_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).memory(ledger);
    }

    /// Reports CPU mesh caches (`"mesh_cache.body"`, `"mesh_cache.world"`) and `gpu`'s per-kind
    /// GPU resource ledger into `ledger`.
    pub fn memory(&self, gpu: &Gpu, ledger: &mut cav_prof::memory::MemoryLedger) {
        self.cpu_mesh_memory(ledger);
        gpu.memory(ledger);
    }

    fn build_hiz_frame(
        &self,
        target: &PaneTarget,
        camera: &Camera,
        projection: cav_sim::Projection,
        world_id: u64,
        want_hiz: bool,
    ) -> crate::world::HizCullFrame {
        let curr_eye_world = camera.origin + camera.eye;
        let h = target.hiz_history.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev_valid = want_hiz
            && h.valid
            && h.renderer_id == self.id
            && h.world_id == world_id
            && h.projection == Some(projection)
            && (curr_eye_world - h.prev_eye_world).length() <= 1000.0
            && camera.forward.dot(h.prev_forward) >= 0.0;
        let prev_vp = if prev_valid {
            crate::world::shift_view_proj_to_origin(&h.prev_view_proj, camera.origin - h.prev_origin)
        } else {
            camera.view_proj.to_f32()
        };
        crate::world::HizCullFrame {
            prev_view_proj: prev_vp,
            prev_hiz_size: target.size,
            prev_hiz_valid: prev_valid,
            prev_near: if prev_valid { h.prev_near as f32 } else { camera.near as f32 },
            curr_hiz_size: target.size,
        }
    }

    fn encode_depth_resolve(
        &self,
        device: &wgpu::Device,
        target: &PaneTarget,
        encoder: &mut wgpu::CommandEncoder,
        timing: &mut crate::gpu_time::FrameTiming<'_>,
        scope_name: &'static str,
    ) {
        let layout_id = std::ptr::from_ref(&self.depth_resolve_layout).addr();
        let mut cached =
            target.depth_resolve_bind_group.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let bg = match &*cached {
            Some((id, bg)) if *id == layout_id => bg,
            _ => {
                let binding = u32::from(self.samples <= 1);
                let created = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("depth resolve"),
                    layout: &self.depth_resolve_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding,
                        resource: wgpu::BindingResource::TextureView(&target.depth_only_view),
                    }],
                });
                *cached = Some((layout_id, created));
                &cached.as_ref().expect("set above").1
            }
        };
        let mut resolve_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("depth resolve"),
            timestamp_writes: timing.render_writes(scope_name),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target.resolved_depth_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        resolve_pass.set_pipeline(&self.depth_resolve);
        resolve_pass.set_bind_group(0, bg, &[]);
        resolve_pass.draw(0..3, 0..1);
    }

    fn encode_hiz_pyramid_and_cull(
        &self,
        device: &wgpu::Device,
        target: &PaneTarget,
        encoder: &mut wgpu::CommandEncoder,
        timing: &mut crate::gpu_time::FrameTiming<'_>,
        scope_name: &'static str,
        mode: HizPyramidMode<'_>,
    ) -> bool {
        let mip_count = target.hiz_mip_views.len();
        if mip_count == 0 {
            return false;
        }
        let stamp_id = self.world.hiz_stamp().id;
        let (resolve_layout, resolve_pipe, depth_binding) = if self.samples > 1 {
            (self.world.hiz_resolve_msaa_layout(), self.world.hiz_resolve_msaa(), 2)
        } else {
            (self.world.hiz_resolve_single_layout(), self.world.hiz_resolve_single(), 3)
        };
        let mut cached_resolve =
            target.hiz_resolve_bg.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let resolve_bg = match &*cached_resolve {
            Some((id, bg)) if *id == stamp_id => bg,
            _ => {
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("world hiz resolve"),
                    layout: resolve_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&target.hiz_mip_views[0]),
                        },
                        wgpu::BindGroupEntry {
                            binding: depth_binding,
                            resource: wgpu::BindingResource::TextureView(&target.depth_only_view),
                        },
                    ],
                });
                *cached_resolve = Some((stamp_id, bg));
                &cached_resolve.as_ref().expect("set above").1
            }
        };
        let mut cached = target.hiz_downsample_bgs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let bgs = match &*cached {
            Some((id, bgs)) if *id == stamp_id => bgs,
            _ => {
                let mut created = Vec::with_capacity(mip_count.saturating_sub(1).div_ceil(4));
                let mut src_mip = 0usize;
                while src_mip + 1 < mip_count {
                    let k = (mip_count - 1 - src_mip).min(4);
                    let end_mip = src_mip + k;
                    let mut entries = vec![
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&target.hiz_mip_views[src_mip]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&target.hiz_mip_views[src_mip + 1]),
                        },
                    ];
                    for extra in 1..k {
                        entries.push(wgpu::BindGroupEntry {
                            binding: (3 + extra) as u32,
                            resource: wgpu::BindingResource::TextureView(
                                &target.hiz_mip_views[src_mip + 1 + extra],
                            ),
                        });
                    }
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("world hiz downsample"),
                        layout: self.world.hiz_downsample_layout(k),
                        entries: &entries,
                    });
                    created.push((k, end_mip, bg));
                    src_mip = end_mip;
                }
                *cached = Some((stamp_id, created));
                &cached.as_ref().expect("set above").1
            }
        };
        let (phase2_cull, hiz_dispatch_indirect) = match mode {
            HizPyramidMode::Phase1Cull(wg, draw, bg) => (Some((wg, draw, bg)), None),
            HizPyramidMode::EndDirect => (None, None),
            HizPyramidMode::EndIndirect(buf) => (None, Some(buf)),
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("world hiz"),
            timestamp_writes: timing.compute_writes(scope_name),
        });
        pass.set_pipeline(resolve_pipe);
        pass.set_bind_group(0, resolve_bg, &[]);
        if let Some(ind_buf) = hiz_dispatch_indirect {
            pass.dispatch_workgroups_indirect(ind_buf, 16);
        } else {
            pass.dispatch_workgroups(target.size[0].div_ceil(8), target.size[1].div_ceil(8), 1);
        }
        for (p_idx, &(k, end_mip, ref bg)) in bgs.iter().enumerate() {
            pass.set_pipeline(self.world.hiz_downsample(k));
            pass.set_bind_group(0, bg, &[]);
            if let Some(ind_buf) = hiz_dispatch_indirect
                && p_idx < 15
            {
                pass.dispatch_workgroups_indirect(ind_buf, 32 + (p_idx as u64) * 16);
            } else {
                let [dst_w, dst_h] = crate::world::hiz_mip_size(target.size, end_mip as u32);
                if k == 1 {
                    pass.dispatch_workgroups(dst_w.div_ceil(8), dst_h.div_ceil(8), 1);
                } else {
                    pass.dispatch_workgroups(dst_w, dst_h, 1);
                }
            }
        }
        if let Some((world_gpu, draw, p2_bg)) = phase2_cull {
            world_gpu.encode_cull_phase2_in_pass(&self.world, draw, p2_bg, &mut pass);
        }
        true
    }

    /// Resolves `target`'s scene depth into `target.resolved_depth()` on demand when a draw pass
    /// skipped the fullscreen `depth_resolve` pass.
    pub fn resolve_depth(&self, gpu: &Gpu, target: &PaneTarget) {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("depth resolve") });
        let mut timing = crate::gpu_time::FrameTiming::inert();
        self.encode_depth_resolve(&gpu.device, target, &mut encoder, &mut timing, "gpu.depth_resolve");
        gpu.queue.submit([encoder.finish()]);
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn draw_things(
        &self,
        gpu: &Gpu,
        target: &PaneTarget,
        scene: &cav_sim::SceneSpec,
        camera: &Camera,
        things: &Drawables,
        style: DrawStyle,
        projection: cav_sim::Projection,
        world_id: u64,
        look: crate::look::ResolvedLook,
        is_data_look: bool,
        fluid_spec: &cav_sim::fluid_vis::FluidVisSpec,
        sun_direction: [f32; 3],
        time: cav_core::time::Time,
        complete: bool,
        world_gpu: &mut crate::world::WorldGpu,
        world_draw: Option<&crate::world::WorldDraw>,
        rig_draw: Option<&crate::rig::RigDraw<'_>>,
        piece_draw: Option<crate::pieces::PieceDraw<'_>>,
        active_hdr: Option<crate::hdr::HdrPost>,
        active_haze: Option<(&crate::haze::HazeParams, &crate::haze::HazePlan)>,
        active_topk: Option<&crate::light_topk::TopKPlan>,
        force_depth_resolve: bool,
        base_want_hiz: bool,
        hiz_frame: crate::world::HizCullFrame,
        build_next_hiz: bool,
        prep_ms: f64,
        submit_start: web_time::Instant,
    ) {
        let [width, height] = target.size;
        let xray = style == DrawStyle::XRay;
        let lit = style == DrawStyle::Shaded;
        // The ground fades out over a range that grows with the camera's distance.
        let range = (frame_range(camera)).min(camera.far * 0.9) as f32;
        let ground = things.ground;
        let bg_override = *self.background_colour.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let draw_sky = look.sky && bg_override.is_none();
        let sky_cloud_rung =
            look.sky_spec.map(|s| crate::clouds::sky_cloud_rung_override(s.cloud_rung, complete));
        let clouds_c2_will_run = {
            let clouds_guard = self.clouds_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let weather_cloud_spec = look.weather.and_then(|w| {
                if look.sky_spec.is_none()
                    && w == cav_sim::weather::WeatherSpec::clear()
                    && (clouds_guard.spec != cav_core::clouds::CloudSpec::clear()
                        || clouds_guard.test_tile_override.is_some())
                {
                    None
                } else {
                    Some(w.to_cloud_spec())
                }
            });
            clouds_guard.will_run_c2_with(
                look.clouds,
                weather_cloud_spec.as_ref(),
                sky_cloud_rung.map(|(r, _)| r),
            )
        };
        let want_aerial = look.aerial_perspective
            && (world_draw.is_some() || rig_draw.is_some() || piece_draw.is_some() || clouds_c2_will_run);
        let mut sky_lock = (draw_sky || want_aerial)
            .then(|| self.sky_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        let [r, g, b] = bg_override
            .or_else(|| {
                draw_sky.then(|| {
                    sky_lock.as_ref().expect("locked").sky.horizon_clear_colour(
                        camera.forward.to_f32(),
                        sun_direction,
                        look.daylight,
                    )
                })
            })
            .or_else(|| world_draw.and_then(|draw| draw.sky(&world_gpu.daylight)))
            .unwrap_or(things.background);
        let eye = camera.eye.to_f32();
        let globals = Globals {
            view_proj: camera.view_proj.to_f32(),
            eye_lit: [eye[0], eye[1], eye[2], if lit { 1.0 } else { 0.0 }],
            viewport_ground: [width as f32, height as f32, ground.map_or(0.0, |g| g.height), range],
            phase: ground.map_or([0.0; 4], |g| [g.phase[0], g.phase[1], 0.0, 0.0]),
            ground_surface: ground.map_or([0.0; 4], |g| g.surface),
            ground_line: ground.map_or([0.0; 4], |g| g.line),
            background: [r, g, b, 1.0],
        };
        let device = &gpu.device;
        // Held through `queue.submit` so staged `write_buffer` uploads and command submission stay
        // paired in queue order even if multiple panes or threads share one `Renderer`.
        let mut scene_buffers = self.scene_buffers.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let sb = &mut *scene_buffers;
        crate::tracked::write_buffer(gpu, &sb.globals, 0, bytemuck::bytes_of(&globals));
        sb.writes += 1;
        let triangle_bytes = if !things.triangles.is_empty() {
            let out = sb.triangles.upload(
                gpu,
                "triangles",
                bytemuck::cast_slice(&things.triangles),
                wgpu::BufferUsages::VERTEX,
            );
            sb.writes += u64::from(out.is_some());
            out.map(|(_, bytes)| bytes)
        } else {
            None
        };
        let line_bytes = if !things.lines.is_empty() {
            let out = sb.lines.upload(
                gpu,
                "lines",
                bytemuck::cast_slice(&things.lines),
                wgpu::BufferUsages::VERTEX,
            );
            sb.writes += u64::from(out.is_some());
            out.map(|(_, bytes)| bytes)
        } else {
            None
        };

        let mut hdr_lock = if active_hdr.is_some() {
            let mut guard = self.hdr_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.is_none() {
                *guard = Some(self.build_hdr_gpu_state(gpu));
            }
            Some(guard)
        } else {
            None
        };
        if let Some(hg) = hdr_lock.as_ref() {
            target.ensure_hdr_route(gpu, &hg.as_ref().expect("built above").hdr);
        } else {
            target.ensure_display_route(gpu);
        }
        let route_guard = target.route_targets.lock().unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pane") });
        // The timing ring's slot for this frame (inert without timestamp queries). Reads what
        // the GPU has finished, never waits for it.
        let mut timing = self.timer.begin_frame(gpu);
        timing.frame_begin(&mut encoder);
        let extra_fog_density = if look.daylight && (look.aerial_perspective || draw_sky) {
            if world_draw.is_some() || piece_draw.is_some() || rig_draw.is_some() {
                world_gpu.daylight.fog_density.max(0.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let default_weather = cav_sim::weather::WeatherSpec::clear();
        let weather_atm_for_sky = |sky_atm: &cav_core::atmosphere::Atmosphere| {
            look.weather.and_then(|w| {
                if w == default_weather && *sky_atm != cav_core::atmosphere::Atmosphere::clear_50km() {
                    None
                } else {
                    Some(w.to_atmosphere_with_rain())
                }
            })
        };
        let (clouds_atm, clouds_obs_h, clouds_exposure) = if let Some(sg) = sky_lock.as_ref() {
            let base_atm = weather_atm_for_sky(&sg.sky.atmosphere).unwrap_or(sg.sky.atmosphere);
            let cloud_exp = if active_hdr.is_some() && look.solar.is_some() {
                world_gpu.effective_pre_exposure()
            } else {
                sg.sky.exposure_scale
            };
            (
                base_atm.with_fog_density(f64::from(extra_fog_density)),
                sg.sky.observer_height_m(scene, camera),
                cloud_exp,
            )
        } else {
            (
                look.weather
                    .map_or_else(cav_core::atmosphere::Atmosphere::clear_50km, |w| {
                        w.to_atmosphere_with_rain()
                    })
                    .with_fog_density(f64::from(extra_fog_density)),
                crate::sky::observer_height_for_scene(scene, camera),
                1.0,
            )
        };
        let eye_world_z = (camera.origin.z + camera.eye.z) as f32;
        let is_ortho_cam = camera.near <= 0.0;
        let cam_aspect = f64::from(width.max(1)) / f64::from(height.max(1));
        let height_fog = crate::aerial::HeightFogParams::for_look(
            look.weather.as_ref(),
            look.aerial_perspective,
            look.daylight,
            lit,
            &world_gpu.daylight,
            eye_world_z,
        )
        .map(|hf| {
            hf.with_ortho(
                is_ortho_cam,
                (camera.right.z * camera.half_height * cam_aspect) as f32,
                (camera.up.z * camera.half_height) as f32,
            )
        });
        let sky_frame_opt = sky_lock.as_ref().map(|sg| {
            let obs_h = sg.sky.observer_height_m(scene, camera);
            let disc_splat_params = active_hdr.and_then(|post| {
                (post.bloom_strength > 0.0).then_some([
                    crate::emitter_splat::DEFAULT_EMITTER_SPLAT_THRESHOLD_PX,
                    post.sun_glare / post.bloom_strength,
                ])
            });
            let atmosphere_override = weather_atm_for_sky(&sg.sky.atmosphere);
            crate::sky::SkyFrame {
                camera: crate::sky::SkyCamera::of(camera, target.size, obs_h),
                sun_direction,
                tone_map: look.daylight,
                hdr_linear: active_hdr.is_some(),
                extra_fog_density,
                draw_sky,
                want_aerial,
                disc_splat_params,
                atmosphere_override,
                height_fog,
            }
        });
        let (sky_compute_passes, sky_bytes_uploaded) =
            if let (Some(sg), Some(sky_frame)) = (sky_lock.as_mut(), sky_frame_opt.as_ref()) {
                sg.prepare(gpu, &self.sky, self.world.aerial_layout(), &mut encoder, sky_frame, &mut timing)
            } else {
                (0, 0)
            };
        let mut clouds_lock = self.clouds_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let weather_clouds = look.weather.and_then(|w| {
            if look.sky_spec.is_none()
                && w == default_weather
                && (clouds_lock.spec != cav_core::clouds::CloudSpec::clear()
                    || clouds_lock.test_tile_override.is_some())
            {
                None
            } else {
                Some((w.to_cloud_spec(), w.to_cloud_wind_profile(scene.wind.as_ref())))
            }
        });
        let (clouds_prepared, clouds_prep_bytes, clouds_prep_passes, clouds_prep_dispatches) = clouds_lock
            .prepare(
                gpu,
                self.sky.clouds_layout(),
                self.world.aerial_layout(),
                &mut encoder,
                look.clouds,
                weather_clouds.as_ref().map(|(s, w)| (s, w)),
                sky_cloud_rung,
                &clouds_atm,
                time,
                camera,
                target.size,
                clouds_obs_h,
                sun_direction,
                clouds_exposure,
                &mut timing,
            );
        let c2_active = clouds_prepared.as_ref().is_some_and(|cp| cp.c2_active);
        let aerial_group =
            want_aerial.then(|| sky_lock.as_ref().and_then(|sg| sg.aerial_bind_group())).flatten();
        let curr_eye_world = camera.origin + camera.eye;
        let has_world_items = world_draw.is_some_and(crate::world::WorldDraw::has_items);
        let want_world_hiz = base_want_hiz && has_world_items;
        let two_phase_hiz_active =
            want_world_hiz && hiz_frame.prev_hiz_valid && !world_gpu.hiz_disable_phase2_rescue;
        let hiz_cull_bg = (want_world_hiz && hiz_frame.prev_hiz_valid).then(|| {
            let stamp_id = self.world.hiz_stamp().id;
            let mut cached = target.hiz_cull_bg.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            match &*cached {
                Some((id, bg)) if *id == stamp_id => bg.clone(),
                _ => {
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("world cull hiz"),
                        layout: self.world.hiz_cull_layout(),
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&target.hiz_full_view),
                        }],
                    });
                    *cached = Some((stamp_id, bg.clone()));
                    bg
                }
            }
        });
        world_gpu.encode_auto_light(gpu, &mut encoder);
        let sun_patch_ran = if let Some(draw) = world_draw {
            let patched = world_gpu.encode_sun_shadow_patch(&mut encoder);
            // A scope only for a pass that runs: `cull` begins none without draw items, and its
            // timestamps would then never be written.
            let cull_runs = draw.has_items();
            let writes = if cull_runs { timing.compute_writes("gpu.cull") } else { None };
            let p1_hiz_group = hiz_cull_bg.as_ref().unwrap_or_else(|| self.world.hiz_dummy_group());
            world_gpu.cull_phase1_with_hiz(&self.world, &mut encoder, draw, p1_hiz_group, writes);
            patched
        } else {
            false
        };
        let piece_batches_len = piece_draw.as_ref().map_or(0, |p| p.batches.len() as u64);
        let piece_bytes_uploaded = piece_draw.as_ref().map_or(0, |p| p.bytes_uploaded);
        let piece_shadows_on = (look.sun_shadows
            || (style == DrawStyle::Shaded
                && world_gpu.sun_shadow_budget.control
                    == crate::sun_shadow::SunShadowControl::ForceOnDataLook))
            && piece_draw.as_ref().is_some_and(|p| p.bounds.is_some());
        let mut piece_shadow_lock = piece_shadows_on
            .then(|| self.piece_shadow_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        let mut piece_shadow_bytes_uploaded = 0u64;
        let mut piece_shadow_ran = false;
        let mut piece_shadow_draws = 0u64;
        let mut fluid_guard = self.fluid_vis.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let fv_ctrl = fluid_guard.control;
        let fv_ignore_toggle = fv_ctrl == cav_core::fluid::vis::FluidVisControl::IgnoreFluidToggleControl;
        let fluid_source_present = fluid_guard.source.is_some();
        let fluid_slice_on = fluid_source_present && (fluid_spec.slice.enabled || fv_ignore_toggle);
        let fluid_volume_on = fluid_source_present
            && (fluid_spec.volume.enabled || fv_ignore_toggle)
            && (look.fluid_volume || fv_ctrl == cav_core::fluid::vis::FluidVisControl::ForceVolumeOnDataLook);
        let fluid_surface_on =
            fluid_spec.free_surface && (fluid_source_present || fluid_guard.free_surface.is_some());
        let fluid_octree_on = fluid_spec.octree_grid && fluid_guard.octree.is_some();
        fluid_guard.update_target_activity(
            target.id(),
            fluid_slice_on,
            fluid_volume_on,
            fluid_surface_on.then_some(fluid_spec.render_mode),
            fluid_octree_on,
        );
        let fluid_data_look = is_data_look;
        let mut fluid_slice_bytes_uploaded = if fluid_slice_on {
            fluid_guard.prepare_slice(gpu, self.samples, self.depth_format, camera, target.size, fluid_spec)
        } else {
            0
        };
        if fluid_surface_on {
            fluid_slice_bytes_uploaded += fluid_guard.prepare_surface(
                gpu,
                self.samples,
                self.depth_format,
                camera,
                target.size,
                fluid_spec,
                fluid_data_look,
            );
        }
        if fluid_octree_on {
            fluid_slice_bytes_uploaded += fluid_guard.prepare_octree_wire(
                gpu,
                self.samples,
                self.depth_format,
                camera,
                target.size,
                fluid_spec,
            );
        }
        let mut fluid_slice_draws = 0u64;
        if let (Some(ps_opt), Some(piece)) = (piece_shadow_lock.as_deref_mut(), piece_draw.as_ref())
            && let Some(bounds) = piece.bounds
        {
            let ps = ps_opt.get_or_insert_with(|| {
                crate::pieces::PieceShadowGpu::new(gpu, &self.world.piece_group0_layout)
            });
            let eff_sun_dir = if look.daylight { sun_direction } else { [-0.45, -0.55, 0.70] };
            piece_shadow_bytes_uploaded = ps.prepare(gpu, bounds, eff_sun_dir);
            ps.encode_pass(&mut encoder, piece);
            piece_shadow_ran = true;
            piece_shadow_draws = piece.batches.len() as u64;
        }
        let (scene_view, scene_resolve_target, scene_store) = match &*route_guard {
            PaneRouteTargets::Display { multisampled, .. } => (
                multisampled.as_ref().unwrap_or(&target.colour_view),
                multisampled.as_ref().map(|_| &target.colour_view),
                if multisampled.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store },
            ),
            PaneRouteTargets::Hdr(h) => (&h.scene_view, None, wgpu::StoreOp::Store),
        };
        {
            let hdr_state = hdr_lock.as_mut().map(|g| g.as_ref().expect("built above"));
            if world_draw.is_some() || piece_draw.is_some() || rig_draw.is_some() {
                let cloud_shadow_res = clouds_prepared.and_then(|cp| clouds_lock.shadow_resources(cp));
                let sun_shadows_on = world_draw.is_some_and(|d| d.sun_shadows);
                let piece_shadow_ref = piece_shadow_lock.as_deref().and_then(|opt| opt.as_ref());
                world_gpu.prepare_group3(
                    &gpu.device,
                    &self.world,
                    sun_shadows_on,
                    cloud_shadow_res,
                    piece_shadow_ref,
                );
            }
            let (p1_resolve_target, p1_store) = if two_phase_hiz_active {
                (None, wgpu::StoreOp::Store)
            } else {
                (scene_resolve_target, scene_store)
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                timestamp_writes: timing.render_writes("gpu.scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: scene_view,
                    depth_slice: None,
                    resolve_target: p1_resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: r.into(),
                            g: g.into(),
                            b: b.into(),
                            a: 1.0,
                        }),
                        store: p1_store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: wgpu::StoreOp::Discard,
                    }),
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &sb.bind_group, &[]);
            timing.statistics_begin(&mut pass);
            if ground.is_some() {
                pass.set_pipeline(hdr_state.map_or(&self.ground, |h| &h.ground));
                pass.draw(0..6, 0..1);
            }
            if let Some(bytes) = triangle_bytes
                && let Some(triangles) = &sb.triangles.buffer
            {
                let mesh_pipe = match (hdr_state, xray) {
                    (Some(h), _) => &h.mesh,
                    (None, true) => &self.mesh_xray,
                    (None, false) => &self.mesh,
                };
                pass.set_pipeline(mesh_pipe);
                pass.set_vertex_buffer(0, triangles.slice(..bytes));
                pass.draw(0..things.triangles.len() as u32, 0..1);
            }
            if let Some(rig) = rig_draw {
                let (bg1, bg3) = world_gpu.rig_bind_groups(&self.world, world_draw);
                let bg2 = aerial_group.unwrap_or_else(|| self.world.aerial_dummy_group());
                crate::rig::draw_rig_batches(
                    &self.rig,
                    hdr_state.map(|h| &h.rig),
                    [bg1, bg2, bg3],
                    &mut pass,
                    rig,
                    xray,
                );
                pass.set_bind_group(0, &sb.bind_group, &[]);
            }
            if let Some(piece) = piece_draw {
                let world_pipes = hdr_state.map_or(&self.world, |h| &h.world);
                let (bg0, bg1, bg3) = world_gpu.piece_bind_groups(world_pipes, world_draw);
                crate::pieces::draw_piece_batches(
                    world_pipes,
                    bg0,
                    bg1,
                    aerial_group.unwrap_or_else(|| world_pipes.aerial_dummy_group()),
                    bg3,
                    &mut pass,
                    piece,
                );
                pass.set_bind_group(0, &sb.bind_group, &[]);
            }
            // Inner marks (native only; absent on the page, where the pass scope stands): the
            // ground and bodies end here, the chunks end inside the world's draw, the bricks
            // at the world's end and the lines at the pass's.
            let chunks_start = timing.mark(&mut pass);
            let mut chunks_end = None;
            if let Some(draw) = world_draw {
                let world_pipes = hdr_state.map_or(&self.world, |h| &h.world);
                chunks_end =
                    world_gpu.draw_with_aerial(world_pipes, &mut pass, draw, aerial_group, &mut timing);
                pass.set_bind_group(0, &sb.bind_group, &[]);
            }
            let mut lines_start = None;
            let mut sky_start = None;
            if !two_phase_hiz_active {
                if fluid_slice_on
                    && fluid_guard.draw_slice_in_pass(gpu, &mut pass, hdr_state.map(|_| self.samples))
                {
                    fluid_slice_draws += 1;
                    pass.set_bind_group(0, &sb.bind_group, &[]);
                }
                if fluid_surface_on
                    && fluid_guard.draw_surface_in_pass(
                        gpu,
                        &mut pass,
                        hdr_state.map(|_| self.samples),
                        fluid_spec.render_mode,
                    )
                {
                    fluid_slice_draws += 1;
                    pass.set_bind_group(0, &sb.bind_group, &[]);
                }
                if fluid_octree_on
                    && fluid_guard.draw_octree_wire_in_pass(gpu, &mut pass, hdr_state.map(|_| self.samples))
                {
                    fluid_slice_draws += 1;
                    pass.set_bind_group(0, &sb.bind_group, &[]);
                }
                lines_start = timing.mark(&mut pass);
                if let Some(bytes) = line_bytes
                    && let Some(lines) = &sb.lines.buffer
                {
                    let line_pipe = match (hdr_state, xray) {
                        (Some(h), _) => &h.line,
                        (None, true) => &self.line_xray,
                        (None, false) => &self.line,
                    };
                    pass.set_pipeline(line_pipe);
                    pass.set_vertex_buffer(0, lines.slice(..bytes));
                    pass.draw(0..6, 0..things.lines.len() as u32);
                }
                sky_start = draw_sky.then(|| timing.mark(&mut pass)).flatten();
                if draw_sky && let Some(sg) = sky_lock.as_ref() {
                    let sky_pipes = hdr_state.map_or(&self.sky, |h| &h.sky);
                    let sky_cloud_bg = clouds_prepared.and_then(|cp| clouds_lock.sky_bind_group(cp));
                    sg.draw_with_clouds(sky_pipes, &mut pass, sky_cloud_bg);
                }
            }
            timing.statistics_end(&mut pass);
            let edges = timing.pass_edges("gpu.scene");
            timing.between("gpu.scene.ground_bodies", edges.map(|e| e.0), chunks_start);
            timing.between("gpu.scene.chunks", chunks_start, chunks_end);
            if two_phase_hiz_active {
                timing.between("gpu.scene.bricks", chunks_end, edges.map(|e| e.1));
            } else {
                timing.between("gpu.scene.bricks", chunks_end, lines_start);
                if draw_sky {
                    timing.between("gpu.scene.lines", lines_start, sky_start);
                    timing.between("gpu.scene.sky", sky_start, edges.map(|e| e.1));
                } else {
                    timing.between("gpu.scene.lines", lines_start, edges.map(|e| e.1));
                }
            }
        }
        let mut depth_resolve_passes: u64 = 0;
        let mut hiz_passes: u64 = 0;
        let mut scene_phase2_passes: u64 = 0;
        let mut p1_hiz_ran = false;
        if two_phase_hiz_active && let Some(draw) = world_draw {
            let p2_bg = hiz_cull_bg.as_ref().expect("two_phase_hiz_active implies hiz_cull_bg");
            if self.encode_hiz_pyramid_and_cull(
                device,
                target,
                &mut encoder,
                &mut timing,
                "gpu.hiz_phase1",
                HizPyramidMode::Phase1Cull(world_gpu, draw, p2_bg),
            ) {
                hiz_passes += 1;
                p1_hiz_ran = true;
            }

            let hdr_state = hdr_lock.as_mut().map(|g| g.as_ref().expect("built above"));
            let mut pass2 = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene phase 2"),
                timestamp_writes: timing.render_writes("gpu.scene_phase2"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: scene_view,
                    depth_slice: None,
                    resolve_target: scene_resolve_target,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: scene_store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: wgpu::StoreOp::Discard,
                    }),
                }),
                ..Default::default()
            });
            scene_phase2_passes += 1;
            let world_pipes = hdr_state.map_or(&self.world, |h| &h.world);
            let mut inert_timing = crate::gpu_time::FrameTiming::inert();
            world_gpu.draw_with_aerial(world_pipes, &mut pass2, draw, aerial_group, &mut inert_timing);
            if fluid_slice_on
                && fluid_guard.draw_slice_in_pass(gpu, &mut pass2, hdr_state.map(|_| self.samples))
            {
                fluid_slice_draws += 1;
            }
            if fluid_surface_on
                && fluid_guard.draw_surface_in_pass(
                    gpu,
                    &mut pass2,
                    hdr_state.map(|_| self.samples),
                    fluid_spec.render_mode,
                )
            {
                fluid_slice_draws += 1;
            }
            if fluid_octree_on
                && fluid_guard.draw_octree_wire_in_pass(gpu, &mut pass2, hdr_state.map(|_| self.samples))
            {
                fluid_slice_draws += 1;
            }
            pass2.set_bind_group(0, &sb.bind_group, &[]);
            if let Some(bytes) = line_bytes
                && let Some(lines) = &sb.lines.buffer
            {
                let line_pipe = match (hdr_state, xray) {
                    (Some(h), _) => &h.line,
                    (None, true) => &self.line_xray,
                    (None, false) => &self.line,
                };
                pass2.set_pipeline(line_pipe);
                pass2.set_vertex_buffer(0, lines.slice(..bytes));
                pass2.draw(0..6, 0..things.lines.len() as u32);
            }
            if draw_sky && let Some(sg) = sky_lock.as_ref() {
                let sky_pipes = hdr_state.map_or(&self.sky, |h| &h.sky);
                let sky_cloud_bg = clouds_prepared.and_then(|cp| clouds_lock.sky_bind_group(cp));
                sg.draw_with_clouds(sky_pipes, &mut pass2, sky_cloud_bg);
            }
        }
        let haze_active = matches!(
            (active_haze, world_gpu.light_group()),
            (Some((haze_params, haze_plan)), Some(_)) if haze_plan.steps > 0 && haze_params.sigma_s > 0.0
        );
        let rain_source =
            look.weather.map(|w| w.to_rain_source(scene.wind.as_ref())).filter(|r| r.is_raining());
        let topk_occ0 = world_gpu.topk_occ0();
        let topk_will_run = matches!((active_topk, topk_occ0), (Some(p), Some(_)) if p.active && p.k > 0 && !world_gpu.haze_cores().is_empty());
        let run_depth_resolve = force_depth_resolve
            || c2_active
            || haze_active
            || topk_will_run
            || rain_source.is_some()
            || fluid_volume_on
            || active_hdr.is_some();
        let phase2_cpu_writes_depth = fluid_slice_on || (line_bytes.is_some() && !xray);
        let build_end_hiz = want_world_hiz && build_next_hiz;
        if build_end_hiz {
            let mode = match world_gpu.hiz_dispatch_indirect_buffer() {
                Some(buf) if p1_hiz_ran && !phase2_cpu_writes_depth => HizPyramidMode::EndIndirect(buf),
                _ => HizPyramidMode::EndDirect,
            };
            if self.encode_hiz_pyramid_and_cull(device, target, &mut encoder, &mut timing, "gpu.hiz", mode) {
                hiz_passes += 1;
            }
        } else if run_depth_resolve {
            self.encode_depth_resolve(device, target, &mut encoder, &mut timing, "gpu.depth_resolve");
            depth_resolve_passes += 1;
        }
        {
            let mut h = target.hiz_history.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if build_end_hiz {
                h.renderer_id = self.id;
                h.world_id = world_id;
                h.projection = Some(projection);
                h.prev_view_proj = camera.view_proj;
                h.prev_origin = camera.origin;
                h.prev_eye_world = curr_eye_world;
                h.prev_forward = camera.forward;
                h.prev_near = camera.near;
                h.valid = true;
            } else {
                h.valid = false;
            }
        }
        let (clouds_passes, clouds_draws, clouds_enc_bytes) =
            if let Some(cp) = clouds_prepared.filter(|cp| cp.c2_active) {
                let (scene_comp_view, hdr_samples) = match &*route_guard {
                    PaneRouteTargets::Display { .. } => (&target.colour_view, None),
                    PaneRouteTargets::Hdr(h) => (&h.scene_view, Some(self.samples)),
                };
                let aerial_bg = aerial_group.unwrap_or_else(|| self.world.aerial_dummy_group());
                clouds_lock.encode_c2(
                    gpu,
                    &mut encoder,
                    cp.dispatch_mode,
                    camera,
                    target.size,
                    &target.resolved_depth_view,
                    Some(&target.bind_groups),
                    aerial_bg,
                    self.world.aerial_layout(),
                    scene_comp_view,
                    hdr_samples,
                    active_hdr.is_none() && look.daylight,
                    &mut timing,
                )
            } else {
                (0, 0, 0)
            };
        let clouds_bytes_uploaded = clouds_prep_bytes + clouds_enc_bytes;
        let (topk_passes, topk_draws, topk_dispatches, topk_bytes_uploaded) =
            if let (Some(plan), Some((occ0_buf, occ0_box))) = (active_topk, topk_occ0)
                && plan.active
                && plan.k > 0
                && !world_gpu.haze_cores().is_empty()
            {
                let mut topk_guard = self.topk_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let tg = topk_guard.get_or_insert_with(|| crate::light_topk::TopKGpu::new(gpu));
                let ctrl = *self.topk_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let (scene_comp_view, hdr_samples) = match &*route_guard {
                    PaneRouteTargets::Display { .. } => (&target.colour_view, None),
                    PaneRouteTargets::Hdr(h) => (&h.scene_view, Some(self.samples)),
                };
                let (p, d, b) = tg.encode(
                    gpu,
                    &mut encoder,
                    target.id(),
                    &target.life_token,
                    camera,
                    projection == cav_sim::Projection::Orthographic,
                    look.daylight,
                    target.size,
                    &target.resolved_depth_view,
                    scene_comp_view,
                    hdr_samples,
                    world_gpu.haze_cores(),
                    world_gpu.haze_grid_origin(),
                    f64::from(world_gpu.haze_cell0_m()) * 0.5,
                    occ0_buf,
                    occ0_box,
                    plan,
                    ctrl,
                    &mut timing,
                );
                (p, d, u64::from(p > 0), b)
            } else {
                self.clear_topk_gpu();
                (0, 0, 0, 0)
            };
        let (haze_passes, haze_draws, haze_bytes_uploaded) =
            if let (Some((haze_params, haze_plan)), Some(light_group)) =
                (active_haze, world_gpu.light_group())
                && haze_plan.steps > 0
                && haze_params.sigma_s > 0.0
            {
                let mut haze_guard = self.haze_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let hg = haze_guard
                    .get_or_insert_with(|| crate::haze::HazeGpu::new(gpu, self.world.light_layout()));
                let cores = crate::haze::select_nearest_cores(
                    world_gpu.haze_cores(),
                    world_gpu.haze_grid_origin(),
                    camera,
                    haze_plan.max_cores as usize,
                );
                let core_radius_m = haze_params.core_radius_cells.max(0.0) * world_gpu.haze_cell0_m();
                let mut scaled_params = *haze_params;
                scaled_params.sigma_s *= clouds_exposure;
                let uniform = crate::haze::HazeUniform::of(
                    camera,
                    target.size,
                    &scaled_params,
                    core_radius_m,
                    haze_plan.steps,
                    cores.len() as u32,
                    0,
                );
                let (scene_comp_view, hdr_samples) = match &*route_guard {
                    PaneRouteTargets::Display { .. } => (&target.colour_view, None),
                    PaneRouteTargets::Hdr(h) => (&h.scene_view, Some(self.samples)),
                };
                hg.encode(
                    gpu,
                    &mut encoder,
                    target.size,
                    &target.resolved_depth_view,
                    Some(&target.bind_groups),
                    light_group,
                    scene_comp_view,
                    hdr_samples,
                    &uniform,
                    &cores,
                    &mut timing,
                )
            } else {
                (0, 0, 0)
            };
        let rain_ctrl = *self.rain_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (rain_passes, rain_draws, rain_bytes_uploaded) = if let Some(rain_src) = rain_source {
            let mut rain_guard = self.rain_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let rg = rain_guard.get_or_insert_with(|| crate::rain::RainGpu::new(gpu));
            let (scene_comp_view, hdr_samples) = match &*route_guard {
                PaneRouteTargets::Display { .. } => (&target.colour_view, None),
                PaneRouteTargets::Hdr(h) => (&h.scene_view, Some(self.samples)),
            };
            let (sun_col, sky_amb, rain_exposure) = if look.daylight {
                // `world_gpu.daylight` already carries `pre_exposure` on S21-40 HDR+solar routes
                // (and `1.0` otherwise), so scaling `streak_intensity` by `clouds_exposure` too
                // would multiply night rain luminance by `P^2`.
                (world_gpu.daylight.sun_colour, world_gpu.daylight.sky, 1.0)
            } else {
                ([0.85, 0.85, 0.85], [0.22, 0.28, 0.36], clouds_exposure)
            };
            rg.encode(
                gpu,
                &mut encoder,
                camera,
                target.size,
                &target.resolved_depth_view,
                Some(&target.bind_groups),
                scene_comp_view,
                hdr_samples,
                &rain_src,
                time,
                sun_direction,
                sun_col,
                sky_amb,
                rain_exposure,
                rain_ctrl,
                &mut timing,
            )
        } else {
            self.clear_rain_gpu();
            (0, 0, 0)
        };
        let (fluid_vol_passes, fluid_vol_draws, fluid_vol_bytes_uploaded) = if fluid_volume_on {
            let (scene_comp_view, hdr_samples) = match &*route_guard {
                PaneRouteTargets::Display { .. } => (&target.colour_view, None),
                PaneRouteTargets::Hdr(h) => (&h.scene_view, Some(self.samples)),
            };
            fluid_guard.encode_volume(
                gpu,
                self.samples,
                self.depth_format,
                &mut encoder,
                camera,
                target.size,
                &target.resolved_depth_view,
                Some(&target.bind_groups),
                scene_comp_view,
                hdr_samples,
                fluid_spec,
                &mut timing,
            )
        } else {
            (0, 0, 0)
        };
        drop(fluid_guard);
        let (hdr_passes, hdr_draws, hdr_dispatches, hdr_indirect_draws, hdr_bytes_uploaded) =
            match (active_hdr, &*route_guard, hdr_lock.as_mut()) {
                (Some(post), PaneRouteTargets::Hdr(hdr_targets), Some(hg)) => {
                    let state = hg.as_mut().expect("built above");
                    let splat_ctrl =
                        *self.splat_control.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    let aerial_u = sky_lock
                        .as_ref()
                        .and_then(|sg| sg.aerial_uniform())
                        .unwrap_or_else(crate::aerial::AerialUniform::off);
                    let splat = if post.bloom_strength > 0.0 && splat_ctrl.threshold_px() > 0.0 {
                        world_draw.and_then(|draw| {
                            if draw.emitter_quads.is_empty() {
                                return None;
                            }
                            let bufs = world_gpu.emitter_buffers()?;
                            let mut su = draw.splat_uniform;
                            su.counts[1] =
                                u32::from(splat_ctrl == crate::emitter_splat::SplatControl::IgnoreDepth);
                            su.splat_params[1] = post.bloom_strength;
                            // PreExposure is already applied to uploaded palettes on the CPU.
                            su.splat_params[2] = 1.0;
                            su.aerial = aerial_u;
                            Some(crate::emitter_splat::HdrSplatContext {
                                pipelines: &state.emitter_splat,
                                state: &mut state.emitter_splat_state,
                                emitter_quads: draw.emitter_quads.as_slice(),
                                uniform: su,
                                buffers: bufs,
                                resolved_depth_view: &target.resolved_depth_view,
                                hdr_depth_view: &target.depth,
                            })
                        })
                    } else {
                        None
                    };
                    let sky_splat = sky_frame_opt.as_ref().and_then(|sf| {
                        let sg = sky_lock.as_ref()?;
                        if !sg.wants_disc_splat(sf) {
                            return None;
                        }
                        let sky_bg = sg.active_bind_group()?;
                        let mw_bg = sg
                            .milky_way_bind_group()
                            .unwrap_or_else(|| state.sky.milky_way_dummy_bind_group());
                        Some(crate::sky::HdrSkyDiscSplatContext {
                            pipelines: &state.sky_disc_splat,
                            state: &mut state.sky_disc_splat_state,
                            sky_bind_group: sky_bg,
                            milky_way_bind_group: mw_bg,
                            resolved_depth_view: &target.resolved_depth_view,
                            hdr_depth_view: &target.depth,
                        })
                    });
                    let wg_override = *self
                        .auto_exposure_workgroups
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let sky_stars = sky_frame_opt.as_ref().and_then(|sf| {
                        let sg = sky_lock.as_ref()?;
                        if !sg.wants_stars_splat(sf) {
                            return None;
                        }
                        let sky_bg = sg.active_bind_group()?;
                        Some(crate::sky::HdrSkyStarsContext {
                            pipelines: &state.sky_stars,
                            state: &mut state.sky_stars_state,
                            sky_bind_group: sky_bg,
                            resolved_depth_view: &target.resolved_depth_view,
                            hdr_depth_view: &target.depth,
                            stars: sg.sky.stars,
                            photometry: sg.sky.photometry,
                            bloom_active: post.bloom_strength > 0.0,
                        })
                    });
                    state.hdr.encode(
                        gpu,
                        &mut encoder,
                        hdr_targets,
                        target.size,
                        &mut state.resolve_scratch,
                        &mut state.bloom_pyramid,
                        &mut state.auto_exposure,
                        wg_override,
                        &target.colour_view,
                        Some(&target.bind_groups),
                        &post,
                        splat,
                        sky_splat,
                        sky_stars,
                        &mut timing,
                    )
                }
                _ => (0, 0, 0, 0, 0),
            };
        target.bind_groups.sweep();
        timing.frame_end(&mut encoder);
        timing.resolve(&mut encoder);
        gpu.queue.submit([encoder.finish()]);
        world_gpu.finish_auto_light_submit();
        // Asks for the slot's numbers and returns: they are read two or three frames on.
        timing.submitted(gpu);
        drop(route_guard);
        drop(hdr_lock);
        drop(clouds_lock);
        drop(sky_lock);
        drop(scene_buffers);
        // Blocking waits made since the last frame (the picture-taking read-backs make them; a
        // drawn frame must not: PR-G1).
        let polls = cav_gpu::blocking_polls();
        let before = self.polls_seen.swap(polls, std::sync::atomic::Ordering::Relaxed);
        cav_prof::count!(work, "gpu.blocking_polls", polls.saturating_sub(before));

        // Record deterministic GPU command, upload, and world-item counters for this pane draw.
        let scene_bytes = (size_of::<Globals>() as u64)
            + triangle_bytes.unwrap_or(0)
            + line_bytes.unwrap_or(0)
            + rig_draw.map_or(0, |r| r.bytes_uploaded)
            + piece_bytes_uploaded
            + piece_shadow_bytes_uploaded
            + sky_bytes_uploaded
            + clouds_bytes_uploaded
            + haze_bytes_uploaded
            + topk_bytes_uploaded
            + rain_bytes_uploaded
            + fluid_slice_bytes_uploaded
            + fluid_vol_bytes_uploaded
            + hdr_bytes_uploaded;
        cav_prof::count!(work, "gpu.bytes_uploaded", scene_bytes);
        let has_cull = world_draw.is_some_and(crate::world::WorldDraw::has_items);
        // optional atmosphere LUT compute + optional cull compute + scene + optional Hi-Z / phase2 + optional depth_resolve + optional c2 clouds (march + composite) + optional top-K (compute + composite) + optional haze (march + composite) + optional rain + optional hdr (resolve + splat + bloom + final)
        let passes = sky_compute_passes
            + clouds_prep_passes
            + u64::from(sun_patch_ran)
            + u64::from(piece_shadow_ran)
            + u64::from(has_cull)
            + 1
            + scene_phase2_passes
            + depth_resolve_passes
            + hiz_passes
            + clouds_passes
            + topk_passes
            + haze_passes
            + rain_passes
            + fluid_vol_passes
            + hdr_passes;
        cav_prof::count!(work, "gpu.passes", passes);
        let dispatches = clouds_prep_dispatches
            + u64::from(sun_patch_ran)
            + u64::from(has_cull)
            + hiz_passes
            + topk_dispatches
            + hdr_dispatches;
        if dispatches > 0 {
            cav_prof::count!(work, "gpu.dispatches", dispatches);
        }
        let (world_draws, indirect_draws) = world_draw.map_or((0, 0), |d| world_gpu.draw_counts(d));
        let world_pass_mult = 1 + scene_phase2_passes;
        let total_indirect = indirect_draws * world_pass_mult + hdr_indirect_draws;
        let scene_draws = u64::from(ground.is_some())
            + u64::from(triangle_bytes.is_some())
            + rig_draw.map_or(0, |r| r.batches.len() as u64)
            + piece_batches_len
            + piece_shadow_draws
            + u64::from(line_bytes.is_some())
            + u64::from(draw_sky)
            + depth_resolve_passes // depth_resolve fullscreen triangle when active
            + clouds_draws
            + topk_draws
            + haze_draws
            + rain_draws
            + fluid_slice_draws
            + fluid_vol_draws
            + hdr_draws;
        let total_draws = scene_draws + world_draws * world_pass_mult;
        cav_prof::count!(work, "gpu.draw_calls", total_draws);
        if total_indirect > 0 {
            cav_prof::count!(work, "gpu.indirect_draws", total_indirect);
        }
        let (chunks_drawn, bricks_marched) = if let Some(d) = world_draw {
            let counts = crate::world::WorldGpu::item_counts(d);
            cav_prof::count!(work, "gpu.chunks_drawn", counts.0);
            cav_prof::count!(work, "gpu.bricks_marched", counts.1);
            counts
        } else {
            (0, 0)
        };
        let [chunks_l0, bricks_coarse, surfaces, vertices] = world_gpu.counts_detailed();
        let pending_light_cells = world_gpu.pending_auto_light_cells();
        let submit_ms = submit_start.elapsed().as_secs_f64() * 1e3;
        let mut stats = self.last_frame_stats.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        stats.chunks_l0 = chunks_l0;
        stats.bricks_coarse = bricks_coarse;
        stats.surfaces = surfaces;
        stats.vertices = vertices;
        stats.draw_calls = total_draws;
        stats.indirect_draws = total_indirect;
        stats.chunks_drawn = chunks_drawn;
        stats.bricks_marched = bricks_marched;
        stats.pending_light_cells = pending_light_cells;
        stats.bytes_uploaded = scene_bytes;
        stats.prep_ms = prep_ms;
        stats.submit_ms = submit_ms;
    }

    /// The GPU's own time for the newest frame whose numbers have come back (two to three frames
    /// old): per-pass and inner scopes, the whole frame, the CPU alignment with its uncertainty
    /// and, with `CAV_GPU_STATS`, the scene pass's shader invocations. `None` until the first
    /// frame's numbers arrive, and always without timestamp queries (`CAV_GPU_TIMING` natively).
    /// Reading it never waits for the GPU.
    #[must_use]
    pub fn gpu_timing(&self) -> Option<crate::gpu_time::GpuFrameTimes> {
        self.timer.latest()
    }

    /// The timing ring itself: whether the device can time, frames' numbers read, overflow.
    #[must_use]
    pub fn gpu_timer(&self) -> &crate::gpu_time::GpuTimer {
        &self.timer
    }

    /// Draws `frame` at `size` pixels (`[width, height]`) and reads the picture back:
    /// `width × height × 4` bytes, RGBA8, sRGB-encoded, rows top to bottom.
    ///
    /// # Errors
    /// When the read-back fails.
    pub fn render_rgba(&self, gpu: &Gpu, frame: Frame<'_>, size: [u32; 2]) -> Result<Vec<u8>, String> {
        let target = PaneTarget::with_samples(gpu, size, self.samples);
        self.draw_with_world_route_depth(gpu, &target, &frame, true, None, false, false)
            .map_err(|e| e.to_string())?;
        cav_prof::span!(L1, "render.readback");
        gpu.read_rgba8(target.texture())
    }

    /// Draws `frame` at `size` pixels (`[width, height]`) and reads back the conservative
    /// `min`-resolved Reversed-Z depth buffer (`width × height` `f32` values, rows top to bottom:
    /// `0.0` at the infinite far plane / sky, `1.0` at `near`, larger = closer).
    ///
    /// # Errors
    /// When drawing or the GPU read-back fails.
    pub fn render_depth(&self, gpu: &Gpu, frame: Frame<'_>, size: [u32; 2]) -> Result<Vec<f32>, String> {
        let target = PaneTarget::with_samples(gpu, size, self.samples);
        self.draw_with_world_route_depth(gpu, &target, &frame, true, None, true, false)
            .map_err(|e| e.to_string())?;
        cav_prof::span!(L1, "render.readback");
        gpu.read_r32float(target.resolved_depth())
    }

    /// Draws `frame` at `size` pixels (`[width, height]`) and encodes it as a PNG.
    ///
    /// # Errors
    /// When the read-back or the encoding fails.
    pub fn render_png(&self, gpu: &Gpu, frame: Frame<'_>, size: [u32; 2]) -> Result<Vec<u8>, String> {
        let size = [size[0].max(1), size[1].max(1)];
        encode_png(&self.render_rgba(gpu, frame, size)?, size)
    }
}

/// Refuses geometry that would not fit in one buffer of `max_buffer_size` bytes.
fn check_sizes(things: &Drawables, max_buffer_size: u64) -> Result<(), String> {
    let buffers = [
        ("lines", things.lines.len() as u64 * size_of::<Line>() as u64),
        ("triangles", things.triangles.len() as u64 * size_of::<Vertex>() as u64),
    ];
    for (what, bytes) in buffers {
        if bytes > max_buffer_size {
            return Err(format!(
                "the scene's {what} need {bytes} bytes in one buffer; this device allows {max_buffer_size}"
            ));
        }
    }
    Ok(())
}

/// How far the ground grid reaches before it has faded into the background, metres.
fn frame_range(camera: &Camera) -> f64 {
    (camera.eye.length() * 25.0).max(300.0)
}

/// Encodes RGBA8 pixels (rows top to bottom) of a picture `size` = `[width, height]` pixels as
/// a PNG.
///
/// # Errors
/// When `rgba` is not `size[0] × size[1] × 4` bytes, or the encoder fails.
pub fn encode_png(rgba: &[u8], size: [u32; 2]) -> Result<Vec<u8>, String> {
    if rgba.len() != (size[0] as usize) * (size[1] as usize) * 4 {
        return Err(format!("{} bytes is not a {} × {} RGBA picture", rgba.len(), size[0], size[1]));
    }
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, size[0], size[1]);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| format!("PNG header: {e}"))?;
    writer.write_image_data(rgba).map_err(|e| format!("PNG data: {e}"))?;
    writer.finish().map_err(|e| format!("PNG end: {e}"))?;
    Ok(out)
}

/// Decodes a PNG to `(pixels, size)`: RGBA8 bytes, rows top to bottom, and `[width, height]` in
/// pixels. For tests and for checking what was written.
///
/// # Errors
/// When the bytes are not a PNG of 8-bit RGBA.
pub fn decode_png(bytes: &[u8]) -> Result<(Vec<u8>, [u32; 2]), String> {
    let mut reader =
        png::Decoder::new(std::io::Cursor::new(bytes)).read_info().map_err(|e| format!("not a PNG: {e}"))?;
    let size = reader.output_buffer_size().ok_or("the PNG is too large")?;
    let mut pixels = vec![0; size];
    let info = reader.next_frame(&mut pixels).map_err(|e| format!("PNG data: {e}"))?;
    if info.color_type != png::ColorType::Rgba || info.bit_depth != png::BitDepth::Eight {
        return Err(format!("expected 8-bit RGBA, found {:?} {:?}", info.color_type, info.bit_depth));
    }
    pixels.truncate(info.buffer_size());
    Ok((pixels, [info.width, info.height]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_too_big_for_a_buffer_is_refused_before_it_is_made() {
        let line = Line { a: [0.0; 3], width: 1.0, b: [1.0; 3], _pad: 0.0, colour: [1.0; 4] };
        let things = Drawables { lines: vec![line; 100], ..Drawables::default() };
        // 100 lines of 48 bytes fit in 4800 bytes and not in 4799.
        assert_eq!(check_sizes(&things, 4800), Ok(()));
        let why = check_sizes(&things, 4799).unwrap_err();
        assert!(why.contains("lines need 4800 bytes") && why.contains("allows 4799"), "{why}");
    }

    #[test]
    fn png_round_trips_pixels() {
        let size = [5, 3];
        let rgba: Vec<u8> = (0..5 * 3 * 4).map(|i| (i * 7 % 256) as u8).collect();
        let png = encode_png(&rgba, size).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(decode_png(&png).unwrap(), (rgba.clone(), size));
        // Control: a changed pixel is a changed picture, and a wrong size is refused.
        let mut other = rgba.clone();
        other[13] ^= 1;
        assert_ne!(decode_png(&encode_png(&other, size).unwrap()).unwrap().0, rgba);
        assert!(encode_png(&rgba, [5, 4]).is_err());
        assert!(decode_png(b"not a png").is_err());
    }

    #[test]
    fn wl_m4_scene_buffers_grow_only_and_retire_per_frame_buffer_init() {
        // WL-M4 (`docs/research/world-lod-and-town.md` §2.4, §6):
        // Persistent `SceneBuffers` grow by powers of two within `max_buffer_size` and allocate
        // 0 buffers on steady, smaller or empty frames.
        let max_buf = 256 << 20;
        let mut cap = 0u64;
        let mut allocs = 0u64;
        let mut control_per_frame_allocs = 0u64;
        for frame in 0..500u64 {
            let needed = match frame {
                0 => 2_400,
                100 => 0,
                250 => 9_000,
                _ => 1_800 + (frame % 600),
            };
            if needed > 0 {
                control_per_frame_allocs += 1;
            }
            if let Some(new_cap) = grow_capacity(needed, cap, max_buf) {
                assert!(new_cap >= needed && new_cap <= max_buf);
                assert!(new_cap > cap);
                cap = new_cap;
                allocs += 1;
            }
        }
        assert_eq!(allocs, 2, "expected 1 initial + 1 growth allocation across 500 frames");
        assert_eq!(cap, 16_384);
        // Control: per-frame `create_buffer_init` allocates on every non-empty frame (499 >> 2).
        assert_eq!(control_per_frame_allocs, 499);

        // Non-power-of-two `max_buffer_size` clamps cleanly without overflowing it.
        assert_eq!(grow_capacity(9_000, 4_096, 12_000), Some(12_000));
        assert_eq!(grow_capacity(12_000, 12_000, 12_000), None);

        // Source guard: production `renderer.rs` has zero `create_buffer_init` calls.
        let src = include_str!("renderer.rs");
        let prod = src.split("#[cfg(test)]").next().expect("production half");
        let has_init = |s: &str| s.contains(".create_buffer_init(");
        assert!(!has_init(prod), "production renderer.rs still calls create_buffer_init");
        // Control: a planted call is caught.
        assert!(has_init("device.create_buffer_init(&desc)"));
    }

    fn mul_mat4_vec4_f32(m: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 4] {
        let v = [p[0], p[1], p[2], 1.0];
        std::array::from_fn(|row| (0..4).map(|col| m[col][row] * v[col]).sum())
    }

    fn mix_vec4(x: [f32; 4], y: [f32; 4], t: f32) -> [f32; 4] {
        std::array::from_fn(|i| x[i] + t * (y[i] - x[i]))
    }

    /// Exact `f32` CPU twin of `shaders.wgsl`'s Reversed-Z `vs_line` near-plane clip (`a.w - a.z`).
    fn vs_line_clip_reversed_z(mut a: [f32; 4], mut b: [f32; 4]) -> Option<([f32; 4], [f32; 4])> {
        let da = a[3] - a[2];
        let db = b[3] - b[2];
        if da < 0.0 && db < 0.0 {
            return None;
        }
        if da < 0.0 {
            a = mix_vec4(b, a, db / (db - da));
            a[3] = a[2];
        } else if db < 0.0 {
            b = mix_vec4(a, b, da / (da - db));
            b[3] = b[2];
        }
        Some((a, b))
    }

    /// Legacy Forward-Z `vs_line` near-plane clip (`a.z < 0.0`), kept as the failing control.
    fn vs_line_clip_legacy_az(mut a: [f32; 4], mut b: [f32; 4]) -> Option<([f32; 4], [f32; 4])> {
        if a[2] < 0.0 && b[2] < 0.0 {
            return None;
        }
        if a[2] < 0.0 {
            a = mix_vec4(a, b, a[2] / (a[2] - b[2]));
        } else if b[2] < 0.0 {
            b = mix_vec4(b, a, b[2] / (b[2] - a[2]));
        }
        Some((a, b))
    }

    #[test]
    fn wl_r1_vs_line_near_clip_handles_behind_camera_endpoints() {
        // WL-R1 (`docs/research/world-lod-and-town.md` §4.1 item 1, §6):
        // Under Infinite Reversed-Z, `z_clip = +near > 0` for every point, including points behind
        // the camera (`w_clip <= 0`). `vs_line` clips against `a.w - a.z >= 0` from the in-front
        // endpoint so `w > 0`, `ndc_z == 1.0`, and screen-space `xy / w` match the exact 3D near
        // intersection even when the behind-camera endpoint is `10,000 km` behind the eye.
        // Control: `a.z < 0.0` leaves behind-camera segments unclipped, dividing by `w <= 0` (`inf`
        // at the eye and mirrored screen coordinates behind the eye).
        let mut view = cav_sim::ViewSpec::framing(
            &cav_sim::SceneSpec::room(),
            cav_sim::NamedView::South,
            cav_sim::Projection::Perspective,
            DrawStyle::Shaded,
        );
        view.target = [0.0, 1.0, 0.0];
        view.distance = 1.0; // eye at (0, 0, 0) looking +Y, near = 0.02 m
        let cam = Camera::new(&view, 4.0 / 3.0);
        let vp = cam.view_proj.to_f32();
        let eye = cam.eye.to_f32(); // [0, -1, 0] in target-local coords

        // 1. Both endpoints behind the near plane -> cleanly rejected.
        let behind_a = mul_mat4_vec4_f32(&vp, [0.5, eye[1] - 4.0, 0.2]);
        let behind_b = mul_mat4_vec4_f32(&vp, [-0.5, eye[1] + 0.01, -0.1]);
        assert!(vs_line_clip_reversed_z(behind_a, behind_b).is_none());

        // 2. Straddling segments from behind camera (`d = -0.5 m`, `d = 0.0 m` at eye, and
        //    `d = -1e7 m` planetary scale) to `b` at `d = 2.0 m` ahead.
        for d_behind in [-0.5f32, 0.0, -1.0e7] {
            let p_a = [0.4, eye[1] + d_behind, -0.2];
            let p_b = [0.4, eye[1] + 2.0, -0.2];
            let ca = mul_mat4_vec4_f32(&vp, p_a);
            let cb = mul_mat4_vec4_f32(&vp, p_b);
            let (clipped_a, clipped_b) = vs_line_clip_reversed_z(ca, cb).expect("straddling segment");
            assert!(clipped_a[3] > 0.0 && clipped_b[3] > 0.0, "d={d_behind}: non-positive w");
            assert!((clipped_a[2] / clipped_a[3] - 1.0).abs() <= 1e-6, "clipped endpoint sits on ndc_z=1");

            // Exact analytic intersection on `[0.4, eye.y + near, -0.2]`:
            let want_near = mul_mat4_vec4_f32(&vp, [0.4, eye[1] + cam.near as f32, -0.2]);
            let got_ndc_x = clipped_a[0] / clipped_a[3];
            let want_ndc_x = want_near[0] / want_near[3];
            assert!(
                (got_ndc_x - want_ndc_x).abs() < 1e-4,
                "d={d_behind}: clipped ndc_x {got_ndc_x} != analytic {want_ndc_x}"
            );

            // Control: legacy `a.z < 0.0` never triggers (`ca[2] == near > 0`), leaving `a.w <= 0`!
            let (legacy_a, _) = vs_line_clip_legacy_az(ca, cb).expect("legacy fails to reject");
            assert!(legacy_a[3] <= 0.0, "control expected w <= 0, got {}", legacy_a[3]);
            let legacy_ndc_x = legacy_a[0] / legacy_a[3];
            assert!(
                !legacy_ndc_x.is_finite() || legacy_ndc_x < 0.0,
                "control expected inf/NaN or mirrored negative ndc_x, got {legacy_ndc_x}"
            );
        }

        // 3. Reversed-Z Orthographic near-plane clip (`a.w = 1, a.z > 1` behind `-far`).
        let mut ortho_view = view.clone();
        ortho_view.projection = cav_sim::Projection::Orthographic;
        let ortho_cam = Camera::new(&ortho_view, 4.0 / 3.0);
        let ovp = ortho_cam.view_proj.to_f32();
        let oa = mul_mat4_vec4_f32(&ovp, [1.0, eye[1] - (ortho_cam.far as f32 + 100.0), 0.0]);
        let ob = mul_mat4_vec4_f32(&ovp, [1.0, eye[1] + 10.0, 0.0]);
        let (oca, ocb) = vs_line_clip_reversed_z(oa, ob).expect("ortho straddling");
        assert!((oca[2] / oca[3] - 1.0).abs() < 1e-6 && ocb[2] / ocb[3] < 1.0);

        // 4. Conservative `min` MSAA depth resolve & Reversed-Z `DepthBiasState` sign check.
        let msaa_silhouette = [0.42f32, 0.41, 0.0, 0.42];
        let min_resolved = msaa_silhouette.into_iter().reduce(f32::min).unwrap();
        let max_control = msaa_silhouette.into_iter().reduce(f32::max).unwrap();
        assert_eq!(min_resolved, 0.0, "conservative min detects uncovered sky sample (0.0)");
        assert!(max_control > 0.0, "control: max resolve hides uncovered sky sample");

        let fwd_bias = reversed_z_depth_bias(2, 1.5, 1e-4);
        let back_bias = reversed_z_depth_bias(-2, -1.5, -1e-4);
        assert!(fwd_bias.constant > 0 && fwd_bias.slope_scale > 0.0);
        assert!(back_bias.constant < 0 && back_bias.slope_scale < 0.0);
        assert!(is_float_depth(wgpu::TextureFormat::Depth32FloatStencil8));
        assert!(is_float_depth(wgpu::TextureFormat::Depth32Float));
        assert!(!is_float_depth(wgpu::TextureFormat::Depth24PlusStencil8));

        let wgsl = include_str!("shaders.wgsl");
        assert!(wgsl.contains("a.w - a.z") && !wgsl.contains("a.z < 0.0"));
    }
}
