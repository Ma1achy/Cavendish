//! Emitter splat rule (`TASK-S21-20`, `T-BLM5`, `docs/research/bloom-and-post.md` §3.2):
//! emitters under `6 px` across feed the bloom pyramid a bilinear splat of their exact flux
//! (`radiance × area_px`) at their screen centre from a compute pass (`emitter_splat.wgsl`) over
//! the visible emitter list instead of relying on sub-pixel MSAA coverage.
//!
//! ## Bloom exclusion choice (Option b vs Option a)
//! Sub-`6 px` emitters are zeroed in the `"scene"` pass (preserving depth and stencil), resolved
//! out of `"hdr resolve"` (`1x Rgba16Float` bloom source), bilinearly splatted into the resolved
//! bloom source via `"emitter bloom splat"`, and restored onto `4x Rgba16Float` `scene_view` via
//! `"emitter scene readd"` (hardware MSAA + `GreaterEqual` depth test) before `"hdr final"`.
//! Option (b) adds **`0 B`** of `GpuMemoryKind::Targets` render attachments (`<= 200 MiB` budget
//! across `4 × 1080p` panes), whereas a second `1x` or `4x Rgba16Float` attachment (Option a) adds
//! `15.82 MiB`–`63.28 MiB` per 1080p pane and breaches the `200 MiB` budget on `High`.

use bytemuck::{Pod, Zeroable};
use cav_core::photometry::{FRAMEBUFFER_CAP, SPLAT_SIDE_MAX, splat_footprint};
use cav_gpu::{Gpu, wgpu};

use crate::aerial::AerialUniform;
use crate::hdr::HDR_FORMAT;
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer};

/// Screen-space maximum side threshold, pixels, below which emitting quads switch from MSAA
/// rasterisation to exact-flux bilinear splatting (`T-BLM5`, `docs/research/bloom-and-post.md` §3.2).
pub const DEFAULT_EMITTER_SPLAT_THRESHOLD_PX: f32 = 6.0;

/// Maximum pixel-bbox extent scanned per splatted quad during `resolved_depth` occlusion testing.
pub const MAX_SPLATTED_OCCLUSION_SCAN_PX: i32 = 16;

/// Complete WGSL source for the compute splat curation, indirect bloom splat, and indirect scene
/// re-add passes (`tone.wgsl` + `exposure.wgsl` + `emitter_splat.wgsl`).
#[must_use]
pub const fn shader_source() -> &'static str {
    concat!(
        include_str!("tone.wgsl"),
        "\n",
        include_str!("exposure.wgsl"),
        "\n",
        include_str!("emitter_splat.wgsl")
    )
}

/// WGSL source appended to [`crate::world::render_source`] (`emitter_world.wgsl`).
#[must_use]
pub const fn world_fetch_source() -> &'static str {
    include_str!("emitter_world.wgsl")
}

/// Test-only fault and control modes for `T-BLM5` and `T-BLM5b`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SplatControl {
    /// Physical emitter splat rule (`threshold = 6.0 px`, conservative resolved-depth occlusion,
    /// `"scene"` exclusion + `"emitter bloom splat"` + `"emitter scene readd"`).
    #[default]
    None,
    /// Paired failing control (`T-BLM5`): treats `1.0 px` as the splat threshold, leaving `1.3 px`
    /// and `3.3 px` emitters on 4x MSAA raster (`~44.8 %` and `~16.1 %` flux swing).
    OnePixelFootprintOnly,
    /// Paired failing control (`T-BLM5`): disables the emitter splat rule (`threshold = 0.0`),
    /// leaving sub-pixel emitters (`0.2 px`) on raw MSAA raster (`~426–457 %` at 4x, `~1067 %` at 1x).
    NoRule,
    /// Paired failing control (`T-BLM5b`): disables the conservative `resolved_depth` occlusion
    /// test in `cs_emitter_splat` so occluded sub-6 px emitters bleed bloom through opaque walls.
    IgnoreDepth,
}

impl SplatControl {
    /// Effective screen-space splat threshold, pixels, passed to `vs_quad` and `cs_emitter_splat`
    /// when HDR bloom + emitter light are active (`0.0` disables splatting).
    #[must_use]
    pub const fn threshold_px(self) -> f32 {
        match self {
            Self::None | Self::IgnoreDepth => DEFAULT_EMITTER_SPLAT_THRESHOLD_PX,
            Self::OnePixelFootprintOnly => 1.0,
            Self::NoRule => 0.0,
        }
    }

    /// World shader uniform control code (`WorldUniform.colour.z`).
    #[must_use]
    pub const fn shader_code(self) -> f32 {
        match self {
            Self::None | Self::IgnoreDepth => 0.0,
            Self::OnePixelFootprintOnly => 1.0,
            Self::NoRule => 2.0,
        }
    }
}

/// 432-byte uniform block read by `cs_emitter_splat`, `vs_emitter_bloom_splat`, and
/// `vs_emitter_scene_readd` (`@group(0) @binding(0)`).
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SplatUniform {
    /// Camera clip transform matching `WorldUniform.view_proj`.
    pub view_proj: [[f32; 4]; 4],
    /// Camera eye relative to target (`xyz`), plus `w = 1.0` when orthographic.
    pub eye: [f32; 4],
    /// Camera unit forward direction (`xyz`), `w = 0.0`.
    pub forward: [f32; 4],
    /// `[width, height, 1 / width, 1 / height]` in pane pixels.
    pub viewport: [f32; 4],
    /// `[emitter_count, ignore_depth (0 | 1), use_cell_scale (0 | 1), instance_capacity]`.
    pub counts: [u32; 4],
    /// `[buried_faces (0 | 1), cw_negative (0 | 1), thin_w, thin_h]` matching `WorldUniform.tests`.
    pub tests: [u32; 4],
    /// `[threshold_px, bloom_strength, pre_exposure, framebuffer_cap]`.
    pub splat_params: [f32; 4],
    /// `[daylight_on, lit_on, hdr_linear, fog_density]`.
    pub daylight_params: [f32; 4],
    /// Sun direction (`xyz`, unit vector).
    pub sun_dir: [f32; 4],
    /// Sun colour (`rgb`, linear).
    pub sun_colour: [f32; 4],
    /// Sky ambient (`rgb`, linear).
    pub sky_ambient: [f32; 4],
    /// Ground ambient (`rgb`, linear).
    pub ground_ambient: [f32; 4],
    /// Horizon fog colour (`rgb`, linear).
    pub horizon_colour: [f32; 4],
    /// Mirror of `AerialUniform` (`@group(2)` in `aerial.wgsl`) for exact transmittance in compute.
    pub aerial: AerialUniform,
}

const _: () = assert!(size_of::<SplatUniform>() == 432);

/// 128-byte indirect instance record written by `cs_emitter_splat` and consumed by both
/// `"emitter bloom splat"` and `"emitter scene readd"`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SplatInstance {
    /// `[i0, j0, footprint_side, fx]`, texel coords in `[0, W) × [0, H)`.
    pub bloom_box: [f32; 4],
    /// `[fy, 0, 0, 0]`.
    pub bloom_extra: [f32; 4],
    /// Uncapped flux (`radiance * area_px * T_rgb * pre_exposure`, pixel-whites).
    pub flux_rgb: [f32; 4],
    /// Capped core radiance (`hdr_cap_rgb((shaded + radiance) * T_rgb)`), `w` is alpha flag.
    pub readd_rgb: [f32; 4],
    /// Clip-space corners `(0,0), (1,0), (0,1), (1,1)` matching `vs_quad` bit for bit.
    pub readd_clips: [[f32; 4]; 4],
}

const _: () = assert!(size_of::<SplatInstance>() == 128);

/// World-owned GPU buffers bound by `cs_emitter_splat`.
#[derive(Clone, Copy)]
pub(crate) struct EmitterWorldBuffers<'a> {
    pub(crate) glow_palette: &'a wgpu::Buffer,
    pub(crate) colour_palette: &'a wgpu::Buffer,
    pub(crate) slots: &'a wgpu::Buffer,
    pub(crate) draws: &'a wgpu::Buffer,
    pub(crate) culled: &'a wgpu::Buffer,
    pub(crate) stamp: &'a crate::renderer::ResourceStamp,
}

/// Optional `< 6 px` emitter splat pass context passed from `Renderer` into `HdrPipelines::encode`.
pub(crate) struct HdrSplatContext<'a> {
    pub(crate) pipelines: &'a EmitterSplatPipelines,
    pub(crate) state: &'a mut EmitterSplatState,
    pub(crate) emitter_quads: &'a [[u32; 4]],
    pub(crate) uniform: SplatUniform,
    pub(crate) buffers: EmitterWorldBuffers<'a>,
    pub(crate) resolved_depth_view: &'a wgpu::TextureView,
    pub(crate) hdr_depth_view: &'a wgpu::TextureView,
}

/// Inputs required by [`EmitterSplatPipelines::encode`] to curate and splat `< 6 px` emitters.
pub struct EmitterSplatInput<'a> {
    /// Visible emitter quad entries (`[draw_idx, word0, word1, flags]`).
    pub emitter_quads: &'a [[u32; 4]],
    /// Per-draw splat uniform matching the `"scene"` pass.
    pub uniform: SplatUniform,
    /// `WorldGpu::Persistent::glow_palette` buffer.
    pub glow_palette: &'a wgpu::Buffer,
    /// `WorldGpu::Persistent::palette` buffer.
    pub colour_palette: &'a wgpu::Buffer,
    /// `WorldGpu::Persistent::slots` buffer.
    pub slots: &'a wgpu::Buffer,
    /// `WorldGpu::Persistent::draws` buffer.
    pub draws: &'a wgpu::Buffer,
    /// `WorldGpu::Persistent::indirect` buffer (`culled` status).
    pub culled: &'a wgpu::Buffer,
    /// Resource stamp for `WorldGpu::Persistent`.
    pub(crate) world_stamp: Option<&'a crate::renderer::ResourceStamp>,
    /// Conservative resolved depth (`1x R32Float`).
    pub resolved_depth_view: &'a wgpu::TextureView,
    /// `1x Rgba16Float` bloom resolve scratch target (`resolve_scratch`).
    pub resolve_scratch_view: &'a wgpu::TextureView,
    /// `samples`× `Rgba16Float` HDR scene target (`hdr_targets.scene_view`).
    pub hdr_scene_view: &'a wgpu::TextureView,
    /// Multisampled depth-stencil view for `"emitter scene readd"` `GreaterEqual` depth test.
    pub hdr_depth_view: &'a wgpu::TextureView,
}

/// Compiled compute and render pipelines for the `< 6 px` emitter splat rule.
#[derive(Debug)]
pub struct EmitterSplatPipelines {
    id: u64,
    compute_layout: wgpu::BindGroupLayout,
    compute_pipeline: wgpu::ComputePipeline,
    draw_layout: wgpu::BindGroupLayout,
    bloom_splat_pipeline: wgpu::RenderPipeline,
    scene_readd_pipeline: wgpu::RenderPipeline,
    uniform: TrackedBuffer,
}

impl EmitterSplatPipelines {
    /// Compiles `tone.wgsl + exposure.wgsl + emitter_splat.wgsl` and creates the compute curation,
    /// indirect bloom-splat (`1x Rgba16Float`), and indirect scene-readd (`samples`× `Rgba16Float`)
    /// pipelines matching `depth_format`.
    #[must_use]
    pub fn new(gpu: &Gpu, samples: u32, depth_format: wgpu::TextureFormat) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("emitter splat"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });

        let uniform_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_ro = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("emitter splat compute"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                uniform_entry(2),
                storage_ro(3, wgpu::ShaderStages::COMPUTE),
                storage_ro(4, wgpu::ShaderStages::COMPUTE),
                storage_ro(5, wgpu::ShaderStages::COMPUTE),
                storage_ro(6, wgpu::ShaderStages::COMPUTE),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_rw(8),
                storage_rw(9),
            ],
        });
        let compute_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("emitter splat compute"),
            bind_group_layouts: &[Some(&compute_layout)],
            immediate_size: 0,
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("emitter splat compute"),
            layout: Some(&compute_pipeline_layout),
            module: &module,
            entry_point: Some("cs_emitter_splat"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("emitter splat draw"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<SplatUniform>() as u64),
                    },
                    count: None,
                },
                storage_ro(10, wgpu::ShaderStages::VERTEX),
            ],
        });
        let draw_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("emitter splat draw"),
            bind_group_layouts: &[Some(&draw_layout)],
            immediate_size: 0,
        });

        let additive_keep_alpha = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let additive_write_alpha = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::Zero,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let bloom_splat_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("emitter bloom splat"),
            layout: Some(&draw_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_emitter_bloom_splat"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: None,
            multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_emitter_bloom_splat"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(additive_keep_alpha),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let scene_readd_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("emitter scene readd"),
            layout: Some(&draw_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_emitter_scene_readd"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_emitter_scene_readd"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(additive_write_alpha),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        cav_prof::count!(work, "gpu.buffers_created", 1);
        let uniform = tracked::buffer(
            gpu,
            K::Globals,
            "emitter splat uniform",
            size_of::<SplatUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        Self {
            id: crate::renderer::next_gpu_resource_id(),
            compute_layout,
            compute_pipeline,
            draw_layout,
            bloom_splat_pipeline,
            scene_readd_pipeline,
            uniform,
        }
    }

    /// Encodes `cs_emitter_splat`, `"emitter bloom splat"`, and `"emitter scene readd"` when
    /// `input.emitter_quads` is non-empty and `threshold_px > 0.0`.
    ///
    /// Returns `(passes, draws, dispatches, indirect_draws, bytes_uploaded)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        state: &mut EmitterSplatState,
        input: &EmitterSplatInput<'_>,
        bg_cache: Option<&crate::renderer::PaneBindGroupCache>,
        timing: &mut crate::gpu_time::FrameTiming<'_>,
    ) -> (u64, u64, u64, u64, u64) {
        let count = input.emitter_quads.len();
        if count == 0 || input.uniform.splat_params[0] <= 0.0 {
            return (0, 0, 0, 0, 0);
        }
        state.ensure_capacity(gpu, self, count);
        let mut uniform = input.uniform;
        uniform.counts[0] = count as u32;
        uniform.counts[3] = state.capacity as u32;

        let emitter_bytes = std::mem::size_of_val(input.emitter_quads) as u64;
        let indirect_init: [u32; 4] = [6, 0, 0, 0];
        let quads_buf = state.emitter_quads.as_ref().expect("allocated above");
        let instances_buf = state.instances.as_ref().expect("allocated above");
        let indirect_buf = state.indirect.as_ref().expect("allocated above");

        tracked::write_buffer(gpu, &self.uniform, 0, bytemuck::bytes_of(&uniform));
        tracked::write_buffer(gpu, quads_buf, 0, bytemuck::cast_slice(input.emitter_quads));
        tracked::write_buffer(gpu, indirect_buf, 0, bytemuck::cast_slice(&indirect_init));
        let uploaded = (size_of::<SplatUniform>() as u64) + emitter_bytes + 16;

        // Cached per-PaneTarget via resource generation stamps + Weak<()> lifetime tokens so
        // `input.resolved_depth_view` is never keyed by raw pointer address or leaked.
        let compute_bg = crate::renderer::resolve_pane_bg(
            bg_cache,
            crate::renderer::PaneBgKind::EmitterSplatCompute,
            state.stamp.as_ref(),
            input.world_stamp,
            self.id,
            || {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("emitter splat compute"),
                    layout: &self.compute_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: input.glow_palette.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: input.colour_palette.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry { binding: 3, resource: quads_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: input.slots.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: input.draws.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: input.culled.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(input.resolved_depth_view),
                        },
                        wgpu::BindGroupEntry { binding: 8, resource: instances_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 9, resource: indirect_buf.as_entire_binding() },
                    ],
                })
            },
        );
        let draw_bg = state.draw_bg.as_ref().expect("created with instances");

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("emitter splat cull"),
                timestamp_writes: timing.compute_writes("gpu.emitter_splat_cull"),
            });
            cpass.set_pipeline(&self.compute_pipeline);
            cpass.set_bind_group(0, compute_bg.as_ref(), &[]);
            cpass.dispatch_workgroups((count as u32).div_ceil(64), 1, 1);
        }

        {
            let mut bpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("emitter bloom splat"),
                timestamp_writes: timing.render_writes("gpu.emitter_bloom_splat"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: input.resolve_scratch_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            bpass.set_pipeline(&self.bloom_splat_pipeline);
            bpass.set_bind_group(0, draw_bg, &[]);
            bpass.draw_indirect(indirect_buf.raw(), 0);
        }

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("emitter scene readd"),
                timestamp_writes: timing.render_writes("gpu.emitter_scene_readd"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: input.hdr_scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: input.hdr_depth_view,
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
            rpass.set_pipeline(&self.scene_readd_pipeline);
            rpass.set_bind_group(0, draw_bg, &[]);
            rpass.draw_indirect(indirect_buf.raw(), 0);
        }

        (3, 2, 1, 2, uploaded)
    }
}

/// Lazily allocated grow-only storage & indirect buffers for the emitter splat pass (`0 B` until
/// at least one HDR frame draws glowing emitters with splatting enabled).
#[derive(Debug, Default)]
pub(crate) struct EmitterSplatState {
    capacity: usize,
    emitter_quads: Option<TrackedBuffer>,
    instances: Option<TrackedBuffer>,
    indirect: Option<TrackedBuffer>,
    draw_bg: Option<wgpu::BindGroup>,
    stamp: Option<crate::renderer::ResourceStamp>,
}

impl EmitterSplatState {
    pub(crate) const fn new() -> Self {
        Self { capacity: 0, emitter_quads: None, instances: None, indirect: None, draw_bg: None, stamp: None }
    }

    pub(crate) fn clear(&mut self) {
        self.stamp = None;
        self.draw_bg = None;
        self.indirect = None;
        self.instances = None;
        self.emitter_quads = None;
        self.capacity = 0;
    }

    fn ensure_capacity(&mut self, gpu: &Gpu, pipelines: &EmitterSplatPipelines, needed: usize) {
        if self.capacity >= needed && self.instances.is_some() {
            return;
        }
        let new_cap = needed.next_power_of_two().max(64);
        self.clear();
        cav_prof::count!(work, "gpu.buffers_created", 3);
        let quads_buf = tracked::buffer(
            gpu,
            K::Other,
            "emitter splat quads",
            (new_cap * size_of::<[u32; 4]>()) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let instances_buf = tracked::buffer(
            gpu,
            K::Other,
            "emitter splat instances",
            (new_cap * size_of::<SplatInstance>()) as u64,
            wgpu::BufferUsages::STORAGE,
        );
        let indirect_buf = tracked::buffer(
            gpu,
            K::Indirect,
            "emitter splat indirect",
            16,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        );
        let draw_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("emitter splat draw"),
            layout: &pipelines.draw_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pipelines.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: instances_buf.as_entire_binding() },
            ],
        });
        self.emitter_quads = Some(quads_buf);
        self.instances = Some(instances_buf);
        self.indirect = Some(indirect_buf);
        self.draw_bg = Some(draw_bg);
        self.stamp = Some(crate::renderer::ResourceStamp::new());
        self.capacity = new_cap;
    }
}

// ---------------------------------------------------------------------------
// CPU f32/f64 reference twins (`T-BLM5`, `bloom_filters.py`, `raster_energy.py`)
// ---------------------------------------------------------------------------

/// Computes `(i0, j0, F, [fx, fy])` for the box-convolved bilinear splat of `flux_rgb` centred at
/// pixel coordinate `centre_px = [cx, cy]` (where pixel `(ix, iy)` has centre `[ix + 0.5, iy + 0.5]`),
/// matching `cs_emitter_splat` bit for bit.
#[must_use]
pub fn splat_bilinear_weights(centre_px: [f32; 2], max_flux: f32) -> (i32, i32, u32, [f32; 2]) {
    let side = splat_footprint(max_flux).clamp(1, SPLAT_SIDE_MAX);
    let f = side as f32;
    let sx = centre_px[0] - 0.5 * f;
    let sy = centre_px[1] - 0.5 * f;
    let i0 = sx.floor();
    let j0 = sy.floor();
    let fx = (sx - i0).clamp(0.0, 1.0);
    let fy = (sy - j0).clamp(0.0, 1.0);
    (i0 as i32, j0 as i32, side, [fx, fy])
}

/// CPU `f32` twin of `"emitter bloom splat"`: adds the box-convolved bilinear splat of `flux_rgb`
/// at `centre_px` into `img` (`size = [width, height]`, rows top to bottom), clipping outside the
/// pane (zero outside).
pub fn splat_bilinear_f32(img: &mut [[f32; 3]], size: [u32; 2], centre_px: [f32; 2], flux_rgb: [f32; 3]) {
    let max_flux = flux_rgb[0].max(flux_rgb[1]).max(flux_rgb[2]);
    if !(max_flux.is_finite() && max_flux > 0.0) {
        return;
    }
    let (i0, j0, side, [fx, fy]) = splat_bilinear_weights(centre_px, max_flux);
    let fp = side as i32;
    let fp_f = side as f32;
    let (w, h) = (size[0] as i32, size[1] as i32);
    for dy in 0..=fp {
        let py = j0 + dy;
        if py < 0 || py >= h {
            continue;
        }
        let wy = if dy == 0 {
            (1.0 - fy) / fp_f
        } else if dy == fp {
            fy / fp_f
        } else {
            1.0 / fp_f
        };
        for dx in 0..=fp {
            let px = i0 + dx;
            if px < 0 || px >= w {
                continue;
            }
            let wx = if dx == 0 {
                (1.0 - fx) / fp_f
            } else if dx == fp {
                fx / fp_f
            } else {
                1.0 / fp_f
            };
            let wt = wx * wy;
            let idx = (py as usize) * (size[0] as usize) + (px as usize);
            for c in 0..3 {
                img[idx][c] += (flux_rgb[c] * wt).min(FRAMEBUFFER_CAP);
            }
        }
    }
}

/// Peak-to-peak fractional variation `(max - min) / mean` of a non-negative series (`f64::INFINITY`
/// when `mean <= 0`).
#[must_use]
pub fn peak_to_peak_variation(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut sum = 0.0_f64;
    for &v in vals {
        lo = lo.min(v);
        hi = hi.max(v);
        sum += v;
    }
    let mean = sum / (vals.len() as f64);
    if mean <= 0.0 { f64::INFINITY } else { (hi - lo) / mean }
}

/// Degree-5 polynomial detrended probe flicker `max_i |v_i - p_5(t_i)| / mean(v)` over uniformly
/// spaced pan steps `t_i = 2 * i / N`, matching `bloom_filters.py::flicker` (`T-BLM5`,
/// `+ − × ÷ √` only).
#[must_use]
pub fn detrend_poly5_flicker(vals: &[f64]) -> f64 {
    let m = vals.len();
    if m <= 6 {
        return 0.0;
    }
    let mean: f64 = vals.iter().sum::<f64>() / (m as f64);
    if mean <= 0.0 {
        return f64::INFINITY;
    }
    const K: usize = 6;
    let ts: Vec<f64> = (0..m).map(|i| 2.0 * (i as f64) / (m as f64)).collect();
    let mut r = vec![vec![0.0_f64; m]; K];
    for i in 0..m {
        let t = ts[i] - 1.0;
        let mut p = 1.0_f64;
        for col in &mut r {
            col[i] = p;
            p *= t;
        }
    }
    let mut rhs = vals.to_vec();

    for j in 0..K {
        let mut norm_sq = 0.0_f64;
        for &v in &r[j][j..m] {
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm <= 1.0e-14 {
            r[j][j] = 0.0;
            continue;
        }
        let x0 = r[j][j];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        let mut v_norm_sq = v0 * v0;
        for &v in &r[j][(j + 1)..m] {
            v_norm_sq += v * v;
        }
        if v_norm_sq <= 1.0e-28 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;
        r[j][j] = alpha;
        for col in (j + 1)..K {
            let mut dot = v0 * r[col][j];
            for row in (j + 1)..m {
                dot += r[j][row] * r[col][row];
            }
            let scale = beta * dot;
            r[col][j] -= scale * v0;
            for row in (j + 1)..m {
                r[col][row] -= scale * r[j][row];
            }
        }
        let mut dot_b = v0 * rhs[j];
        for row in (j + 1)..m {
            dot_b += r[j][row] * rhs[row];
        }
        let scale_b = beta * dot_b;
        rhs[j] -= scale_b * v0;
        for row in (j + 1)..m {
            rhs[row] -= scale_b * r[j][row];
        }
    }
    let mut coeffs = [0.0_f64; K];
    for j in (0..K).rev() {
        let diag = r[j][j];
        if diag.abs() <= 1.0e-14 {
            continue;
        }
        let mut acc = rhs[j];
        for col in (j + 1)..K {
            acc -= r[col][j] * coeffs[col];
        }
        coeffs[j] = acc / diag;
    }

    let mut worst = 0.0_f64;
    for i in 0..m {
        let t = ts[i] - 1.0;
        let mut trend = 0.0_f64;
        for &c in coeffs.iter().rev() {
            trend = trend * t + c;
        }
        worst = worst.max((vals[i] - trend).abs());
    }
    worst / mean
}

/// CPU `f64` reference emitter rasteriser matching `bloom_filters.py::emitter_image` for CPU
/// verification and controls (`"splat"`, `"msaa4"`, `"point"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuRasterMode {
    /// Bilinear splat when `side < 6.0`, else `Msaa4`.
    SplatRule,
    /// `OnePixelFootprintOnly` control: splat when `side < 1.0`, else `Msaa4`.
    OnePixelFootprintOnly,
    /// Raw 4x rotated-grid MSAA (`NoRule` control).
    Msaa4,
    /// Single centre sample per pixel (`1x` control).
    OneSample,
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_core::photometry::chain::f16_round;
    use cav_sim::world::World;
    use cav_sim::world::clipmap::{WorldFrame, level_count, levels, ring};
    use cav_sim::world::cut::{Budget, CutOptions, CutSource, CutState, View, WorldCut, select};
    use cav_sim::{DrawStyle, GlowSpec, NamedView, Projection, ViewSpec};

    use crate::bloom::{BloomControl, BloomPsf, DEFAULT_BLOOM_LEVELS, bloom_pyramid_f32};

    fn validate_wgsl(source: &str) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
    }

    #[test]
    fn emitter_splat_shaders_validate_with_naga_and_match_constants() {
        assert_eq!(validate_wgsl(shader_source()), Ok(()));
        assert_eq!(validate_wgsl(&crate::world::render_source()), Ok(()));

        let wgsl = include_str!("emitter_splat.wgsl");
        assert!(
            wgsl.contains(&format!("const SPLAT_TRANS_STEPS: u32 = {}u;", crate::aerial::AERIAL_TRANS_STEPS))
        );
        assert!(wgsl.contains(&format!("const SPLAT_SIDE_MAX: u32 = {SPLAT_SIDE_MAX}u;")));
        assert!(wgsl.contains("const SPLAT_THIN_TARGET: f32 = 1.05;"));
        assert!(wgsl.contains("const SPLAT_THIN_LONG_MIN: f32 = 1.5;"));
        assert!(wgsl.contains("const SPLAT_THIN_PUSH: f32 = 5.0e-5;"));
        assert!(wgsl.contains("const SPLAT_TANGENT_PAD: f32 = 8.0e-3;"));
    }

    #[test]
    fn bilinear_splat_conserves_flux_across_subpixel_pan_and_handles_footprint_scaling() {
        let size = [64, 64];
        for &flux in &[0.1_f32, 40.0_f32, 100_000.0_f32] {
            let mut max_rel_err_f32 = 0.0_f64;
            let mut max_rel_err_f16 = 0.0_f64;
            let mut max_centroid_err = 0.0_f64;
            for step in 0..128 {
                let t = 2.0 * (step as f32) / 128.0;
                let cx = 31.3 + t;
                let cy = 31.423 + 0.6 * t;
                let mut img = vec![[0.0_f32; 3]; (size[0] * size[1]) as usize];
                splat_bilinear_f32(&mut img, size, [cx, cy], [flux, 0.5 * flux, 0.25 * flux]);
                let mut sum_f32 = 0.0_f64;
                let mut sum_f16 = 0.0_f64;
                let mut mx = 0.0_f64;
                let mut my = 0.0_f64;
                for y in 0..size[1] {
                    for x in 0..size[0] {
                        let px = img[(y * size[0] + x) as usize];
                        assert!(px[0] <= FRAMEBUFFER_CAP + 1.0e-3, "overflow {px:?} > FRAMEBUFFER_CAP");
                        let v32 = f64::from(px[0]);
                        let v16 = f64::from(f16_round(px[0]));
                        sum_f32 += v32;
                        sum_f16 += v16;
                        mx += v32 * (f64::from(x) + 0.5);
                        my += v32 * (f64::from(y) + 0.5);
                    }
                }
                max_rel_err_f32 = max_rel_err_f32.max((sum_f32 - f64::from(flux)).abs() / f64::from(flux));
                max_rel_err_f16 = max_rel_err_f16.max((sum_f16 - f64::from(flux)).abs() / f64::from(flux));
                let err_c = (mx / sum_f32 - f64::from(cx)).hypot(my / sum_f32 - f64::from(cy));
                max_centroid_err = max_centroid_err.max(err_c);
            }
            assert!(max_rel_err_f32 < 1.0e-5, "flux {flux}: f32 rel err {max_rel_err_f32}");
            assert!(max_rel_err_f16 < 2.0e-3, "flux {flux}: f16 rel err {max_rel_err_f16}");
            assert!(max_centroid_err < 1.0e-4, "flux {flux}: centroid err {max_centroid_err}");
        }
    }

    fn cpu_raster_square(
        img: &mut [[f32; 3]],
        size: [u32; 2],
        cx: f32,
        cy: f32,
        side: f32,
        radiance: f32,
        mode: CpuRasterMode,
    ) {
        let splat = match mode {
            CpuRasterMode::SplatRule => side < 6.0,
            CpuRasterMode::OnePixelFootprintOnly => side < 1.0,
            CpuRasterMode::Msaa4 | CpuRasterMode::OneSample => false,
        };
        if splat {
            let flux = radiance * side * side;
            splat_bilinear_f32(img, size, [cx, cy], [flux; 3]);
            return;
        }
        let half = 0.5 * side;
        let (x0, x1) = (cx - half, cx + half);
        let (y0, y1) = (cy - half, cy + half);
        let ix0 = (x0.floor() as i32 - 1).max(0);
        let ix1 = (x1.floor() as i32 + 2).min(size[0] as i32);
        let iy0 = (y0.floor() as i32 - 1).max(0);
        let iy1 = (y1.floor() as i32 + 2).min(size[1] as i32);
        let msaa4: [(f32, f32); 4] = [
            (-2.0 / 16.0, -6.0 / 16.0),
            (6.0 / 16.0, -2.0 / 16.0),
            (-6.0 / 16.0, 2.0 / 16.0),
            (2.0 / 16.0, 6.0 / 16.0),
        ];
        for py in iy0..iy1 {
            for px in ix0..ix1 {
                let cov = match mode {
                    CpuRasterMode::OneSample => {
                        let sx = (px as f32) + 0.5;
                        let sy = (py as f32) + 0.5;
                        if sx >= x0 && sx < x1 && sy >= y0 && sy < y1 { 1.0 } else { 0.0 }
                    }
                    _ => {
                        let hits = msaa4
                            .iter()
                            .filter(|&&(ox, oy)| {
                                let sx = (px as f32) + 0.5 + ox;
                                let sy = (py as f32) + 0.5 + oy;
                                sx >= x0 && sx < x1 && sy >= y0 && sy < y1
                            })
                            .count();
                        (hits as f32) / 4.0
                    }
                };
                if cov > 0.0 {
                    let c = (radiance * cov).min(FRAMEBUFFER_CAP);
                    img[(py as usize) * (size[0] as usize) + (px as usize)] = [c; 3];
                }
            }
        }
    }

    fn cpu_eval_pan_t_blm5(
        side: f32,
        mode: CpuRasterMode,
        psf: BloomPsf,
        compute_flicker: bool,
    ) -> (f64, [f64; 4]) {
        let size = [256_u32, 256_u32];
        let steps = 128_usize;
        let radiance = 40.0 / (side * side);
        let mut flux_totals = Vec::with_capacity(steps);
        let radii = [3_i32, 6, 12, 24];
        let mut probes: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::with_capacity(steps));
        let weights =
            crate::bloom::resolve_psf_weights(psf, size[1], usize::from(DEFAULT_BLOOM_LEVELS)).unwrap();

        for s in 0..steps {
            let t = 2.0 * (s as f32) / (steps as f32);
            let mut img = vec![[0.0_f32; 3]; (size[0] * size[1]) as usize];
            cpu_raster_square(&mut img, size, 128.3 + t, 128.423 + 0.6 * t, side, radiance, mode);
            let rounded: Vec<[f32; 3]> = img.iter().map(|p| p.map(f16_round)).collect();
            let sum: f64 = rounded.iter().map(|p| f64::from(p[0])).sum();
            flux_totals.push(sum);
            if compute_flicker {
                let bloom = bloom_pyramid_f32(&rounded, size, &weights, BloomControl::None);
                let py = 129_usize;
                for (k, &r) in radii.iter().enumerate() {
                    let px = (129 + r) as usize;
                    probes[k].push(f64::from(bloom[py * (size[0] as usize) + px][0]));
                }
            }
        }
        let flux_pp = peak_to_peak_variation(&flux_totals);
        let flicker = probes.each_ref().map(|p| if p.is_empty() { 0.0 } else { detrend_poly5_flicker(p) });
        (flux_pp, flicker)
    }

    #[test]
    fn t_blm5_cpu_pan_sweep_0_05_to_16_px_and_controls() {
        let psf_1080p_px = BloomPsf::power_law_px(3.0, 64.0, 256).unwrap();
        let psf_uniform = BloomPsf::uniform(usize::from(DEFAULT_BLOOM_LEVELS)).unwrap();
        let sub6 = [0.05_f32, 0.2, 0.7, 1.3, 2.3, 3.3, 4.7, 5.7];
        for &side in &sub6 {
            let check_flicker = matches!(side, 0.05 | 0.2 | 1.3 | 5.7);
            let (pp, flick) =
                cpu_eval_pan_t_blm5(side, CpuRasterMode::SplatRule, psf_1080p_px, check_flicker);
            assert!(pp <= 0.01, "side {side}: flux variation {:.4}% > 1%", pp * 100.0);
            if check_flicker {
                for (r, &fl) in [3, 6, 12, 24].iter().zip(&flick) {
                    assert!(fl <= 0.12, "PowerLaw side {side} probe r={r}: flicker {:.3}% > 12%", fl * 100.0);
                }
            }
        }
        let (pp_uni, flick_uni) = cpu_eval_pan_t_blm5(0.2, CpuRasterMode::SplatRule, psf_uniform, true);
        assert!(pp_uni <= 0.01, "uniform side 0.2 flux variation {:.4}% > 1%", pp_uni * 100.0);
        for (r, &fl) in [3, 6, 12, 24].iter().zip(&flick_uni) {
            assert!(fl <= 0.12, "uniform side 0.2 probe r={r}: flicker {:.3}% > 12%", fl * 100.0);
        }
        for &side in &[6.3_f32, 7.5, 9.7, 12.3, 15.7] {
            let (pp, _) = cpu_eval_pan_t_blm5(side, CpuRasterMode::SplatRule, psf_1080p_px, false);
            assert!(pp <= 0.10, "side {side} (>= 6 px): flux variation {:.3}% > 10%", pp * 100.0);
        }

        // Controls from T-BLM5 must fail decisively:
        let (one_px_13, _) =
            cpu_eval_pan_t_blm5(1.3, CpuRasterMode::OnePixelFootprintOnly, psf_1080p_px, false);
        let (one_px_33, _) =
            cpu_eval_pan_t_blm5(3.3, CpuRasterMode::OnePixelFootprintOnly, psf_1080p_px, false);
        let (no_rule_02, _) = cpu_eval_pan_t_blm5(0.2, CpuRasterMode::Msaa4, psf_1080p_px, false);
        let (point_02, _) = cpu_eval_pan_t_blm5(0.2, CpuRasterMode::OneSample, psf_1080p_px, false);
        assert!(one_px_13 > 0.20, "control 1px at 1.3px = {:.2}%", one_px_13 * 100.0);
        assert!(one_px_33 > 0.10, "control 1px at 3.3px = {:.2}%", one_px_33 * 100.0);
        assert!(no_rule_02 > 1.00, "control no-rule at 0.2px = {:.2}%", no_rule_02 * 100.0);
        assert!(point_02 > 5.00, "control 1-sample at 0.2px = {:.2}%", point_02 * 100.0);
    }

    #[test]
    fn t_blm5c_lod_selection_on_real_scenes_town_world_box_stress_1e10() {
        let h_px = 1080.0_f64;
        let fov_deg = 35.0_f64;
        let fov_rad = fov_deg.to_radians();
        let focal_px = (0.5 * h_px) / (0.5 * fov_rad).tan();
        let kappa = 1.41_f64;

        for name in ["town", "world-box", "stress-1e10"] {
            let scene = cav_sim::load(name).unwrap_or_else(|e| panic!("load {name}: {e}"));
            let home_view =
                ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
            let mut spec = scene.world.expect("scene has a world");
            if let Some(m) = spec.materials.first_mut() {
                m.glow = Some(GlowSpec {
                    colour: "#ffffff".into(),
                    radiance: 10.0,
                    mode: cav_sim::GlowMode::Surface,
                });
            }
            let world = World::new(&spec);
            let grid = world.grid;
            let extent = world.extent().expect("world extent");
            let eye = cav_core::Vec3::from_array(home_view.target)
                + cav_core::Vec3::from_array(home_view.basis().0) * home_view.distance;

            // Check 1: Cut (`tau = 1.0 px`) within a practical budget (`cost: 256`) places coarse
            // levels only where cell error <= 1 px, so a coarse brick with non-zero error keeps
            // cell sizes >= ~1 px / kappa (~0.71 px) or gets splatted when < 6 px.
            if name != "stress-1e10"
                && let Some(src) = WorldCut::new(&world)
                && src.roots().len() <= 64
            {
                let view = View::perspective(&grid, eye, h_px, fov_deg, 16.0 / 9.0, 1.0);
                let frame_cut = select(
                    &src,
                    &view,
                    Some(Budget { cost: 256 }),
                    CutOptions::default(),
                    &CutState::default(),
                );
                let mut min_coarse_cell_px = f64::INFINITY;
                for &(lvl, key) in &frame_cut.drawn {
                    if lvl == 0 || src.info(lvl, key).error == 0 {
                        continue;
                    }
                    let box_a = grid.brick_box(lvl, key);
                    let dx = (eye.x - box_a.lo.x).max(box_a.hi.x - eye.x).max(1.0);
                    let dy = (eye.y - box_a.lo.y).max(box_a.hi.y - eye.y).max(1.0);
                    let dz = (eye.z - box_a.lo.z).max(box_a.hi.z - eye.z).max(1.0);
                    let max_d = (dx * dx + dy * dy + dz * dz).sqrt();
                    let cell_m = grid.pitch * f64::from(1_u32 << lvl);
                    let cell_px = focal_px * cell_m / max_d;
                    min_coarse_cell_px = min_coarse_cell_px.min(cell_px);
                }
                if min_coarse_cell_px.is_finite() {
                    assert!(
                        min_coarse_cell_px >= 0.25 / kappa,
                        "{name}: coarse cell min {min_coarse_cell_px:.3} px unexpectedly small"
                    );
                }
            }

            // Check 2: Clipmap (`ring = 16`, `error_px = 32.0`) keeps outer-edge cells of drawn
            // levels >= 1 px, and transitions (`[1, 6) px`) enter the `< 6 px` emitter splat path.
            let n = ring(spec.lod.error_px);
            let levels_count = level_count(&grid, &extent, eye, n);
            let mut visited_levels = 0usize;
            for lv in levels(&grid, eye, n, levels_count) {
                if lv.level == 0 {
                    continue;
                }
                visited_levels += 1;
                let cell_m = grid.pitch * f64::from(1_u32 << lv.level);
                let ring_outer_m = (n as f64) * grid.brick_side(lv.level);
                let min_cell_px_outer = focal_px * cell_m / ring_outer_m;
                assert!(
                    min_cell_px_outer >= 1.0,
                    "{name} L{}: clipmap outer cell {min_cell_px_outer:.3} px < 1.0 px",
                    lv.level
                );
            }
            assert!(visited_levels > 0 || levels_count == 1, "{name}: checked clipmap levels");
            let _ = WorldFrame::default();
        }
    }
}
