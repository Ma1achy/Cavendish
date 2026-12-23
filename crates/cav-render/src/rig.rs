//! Instanced drawing of articulated voxel rigs (`TASK-S6-32`, `docs/research/sway.md` §9):
//! every distinct `(bone part geometry, mass, material palette)` is voxelised once, greedy-meshed
//! through [`crate::scene`] (`BODY_MESH_CACHE`), uploaded once into a buddy [`QuadArena`], and drawn
//! per unique bone mesh by submitting `32 B` world-space [`RigInstance`] transforms (`f64` camera
//! subtraction first, quaternion rotation + cell unpack in `rig.wgsl`).

use std::mem::size_of;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use cav_core::Vec3;
use cav_core::time::Time;
use cav_core::voxel::VoxTree;
use cav_gpu::{Gpu, wgpu};
use cav_sim::rig::{BoneSpec, CompiledRig, Gait, RigSpec};
use cav_sim::{DrawStyle, MaterialSpec, Poses, SceneSpec, Target};

use crate::scene::{BodyLocalMesh, get_or_build_rig_bone_mesh, rig_fallback_rgb};
use crate::tracked::{self, GpuMemoryKind, TrackedBuffer};
use crate::world::{FastHashMap, QuadArena};

/// Projected finest-voxel pixel size below which an articulated rig switches from `L0` to `L1`.
pub const RIG_LOD_L1_ENTER_PX: f64 = 1.2;
/// Projected finest-voxel pixel size above which an articulated rig returns from `L1` to `L0`.
pub const RIG_LOD_L1_EXIT_PX: f64 = 1.5;
/// Projected finest-voxel pixel size below which an articulated rig switches from `L1` to `L2`.
pub const RIG_LOD_L2_ENTER_PX: f64 = 0.45;
/// Projected finest-voxel pixel size above which an articulated rig returns from `L2` to `L1`.
pub const RIG_LOD_L2_EXIT_PX: f64 = 0.60;

/// Distance level-of-detail tier for an articulated voxel rig body (`L0` full-res, `L1` 2× coarser,
/// `L2` 4× coarser).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RigLod {
    /// Full voxel resolution (`lod_shift = 0`).
    #[default]
    L0 = 0,
    /// 2× coarser voxel shell (`lod_shift = 1`, ~4× fewer quads).
    L1 = 1,
    /// 4× coarser voxel shell (`lod_shift = 2`, ~12–16× fewer quads).
    L2 = 2,
}

/// Selects the visual [`RigLod`] for a projected finest-voxel pixel size `voxel_px` with
/// hysteresis around `1.2 / 1.5 px` (`L0 <-> L1`) and `0.45 / 0.60 px` (`L1 <-> L2`).
///
/// `NaN` and `+inf` fall back safely to full-resolution [`RigLod::L0`]; non-positive (`<= 0.0` or
/// `-inf`) maps to [`RigLod::L2`].
#[must_use]
pub fn select_rig_lod(prev: Option<RigLod>, voxel_px: f64) -> RigLod {
    if voxel_px.is_nan() || voxel_px == f64::INFINITY {
        return RigLod::L0;
    }
    if voxel_px <= 0.0 {
        return RigLod::L2;
    }
    match prev {
        None => {
            if voxel_px >= RIG_LOD_L1_ENTER_PX {
                RigLod::L0
            } else if voxel_px >= RIG_LOD_L2_ENTER_PX {
                RigLod::L1
            } else {
                RigLod::L2
            }
        }
        Some(RigLod::L0) => {
            if voxel_px < RIG_LOD_L2_ENTER_PX {
                RigLod::L2
            } else if voxel_px < RIG_LOD_L1_ENTER_PX {
                RigLod::L1
            } else {
                RigLod::L0
            }
        }
        Some(RigLod::L1) => {
            if voxel_px > RIG_LOD_L1_EXIT_PX {
                RigLod::L0
            } else if voxel_px < RIG_LOD_L2_ENTER_PX {
                RigLod::L2
            } else {
                RigLod::L1
            }
        }
        Some(RigLod::L2) => {
            if voxel_px > RIG_LOD_L1_EXIT_PX {
                RigLod::L0
            } else if voxel_px > RIG_LOD_L2_EXIT_PX {
                RigLod::L1
            } else {
                RigLod::L2
            }
        }
    }
}

/// Projects one finest voxel of side `pitch` (metres) at `body_pos` (radius `body_radius`) to
/// vertical screen pixels given camera `eye_world`, `focal_px`, and `ortho`.
#[must_use]
pub fn projected_rig_voxel_px(
    pitch: f64,
    body_pos: Vec3,
    body_radius: f64,
    eye_world: Vec3,
    focal_px: f64,
    ortho: bool,
) -> f64 {
    if !pitch.is_finite() || pitch <= 0.0 || !focal_px.is_finite() || focal_px <= 0.0 {
        return f64::INFINITY;
    }
    if ortho {
        return pitch * focal_px;
    }
    let dist = ((body_pos - eye_world).length() - body_radius.max(0.0)).max(1.0e-3);
    pitch * focal_px / dist
}

/// Full concatenated WGSL source for the unified instanced rig renderer (`rig.wgsl` + shared
/// `tone.wgsl`, `light_fetch.wgsl`, `aerial.wgsl`, `sun_shadow.wgsl`, and `clouds_shadow.wgsl`).
#[must_use]
pub fn render_source() -> String {
    format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        include_str!("rig.wgsl"),
        include_str!("tone.wgsl"),
        crate::light_volume::fetch_source(),
        crate::aerial::fetch_source(),
        crate::sun_shadow::fetch_source(),
        crate::clouds::shadow_source(),
    )
}

/// Initial quad capacity allocated lazily for rig meshes (`131,072` quads × `32 B` = `4 MiB`).
pub const INITIAL_RIG_QUADS: u32 = 131_072;

/// Hard ceiling on quad capacity inside the rig quad arena (`1,048,576` quads × `32 B` = `32 MiB`).
pub const MAX_RIG_QUADS: u32 = 1_048_576;

/// Frame time budget (milliseconds) for interactive articulated rig bone meshing when
/// `complete == false`. At least one uncached bone mesh is always built per frame so streaming
/// progress is strictly guaranteed.
pub const INTERACTIVE_RIG_BUILD_BUDGET_MS: f64 = 2.0;

const PENDING_BONE_MESH: u32 = u32::MAX;

/// Initial number of distinct bone mesh descriptors in the rig mesh table (`1,024` × `32 B` = `32 KiB`).
pub const INITIAL_RIG_MESHES: u32 = 1_024;

/// Maximum number of distinct bone mesh descriptors retained simultaneously in the rig mesh table.
pub const MAX_RIG_MESHES: u32 = 65_536;

/// Initial instance capacity allocated for per-frame bone transforms (`256` × `32 B` = `8 KiB`).
pub const INITIAL_RIG_INSTANCES: u32 = 256;

/// Maximum number of cached compiled rig modal solvers retained by [`RigGpu`].
pub const MAX_COMPILED_RIG_CACHE_ENTRIES: usize = 1_024;

/// Maximum number of cached per-bone rest [`VoxTree`]s retained by [`RigGpu`].
pub const MAX_RIG_TREE_CACHE_ENTRIES: usize = 1_024;

/// Maximum resident CPU bytes retained by [`RigGpu`] for its cached bone [`VoxTree`]s (`32 MiB`).
pub const MAX_RIG_CPU_CACHE_BYTES: usize = 32 << 20;

const FLAG_SELECTED: u32 = 0x8000_0000;
const FLAG_PAPER: u32 = 0x4000_0000;
const FLAG_TEST_UNFLIPPED: u32 = 0x2000_0000;
const ROOT_H_SHIFT: u32 = 16;
const ROOT_H_QUANT_MAX: u32 = 0x1FFF;
const ROOT_H_MAX_M: f64 = 128.0;
const MESH_ID_MASK: u32 = 0x0000_FFFF;

/// One greedy-meshed quad of a bone's local [`VoxTree`] lattice (`32 B`), matching `RigQuad` in
/// `rig.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuRigQuad {
    /// Packed bone-local lattice coordinates:
    /// `[plane | (u0 << 16), u1 | (v0 << 16), v1 | (face << 16), sway_byte | (ao_byte << 8)]`.
    pub coords: [u32; 4],
    /// Linear-space RGBA colour of this greedy quad.
    pub colour: [f32; 4],
}

/// GPU descriptor of one cached bone mesh in the rig quad arena (`32 B`), matching `RigMesh` in
/// `rig.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuRigMesh {
    /// Bone-local lattice origin in the bone's frame (`xyz`, metres) and cell step (`w`, metres).
    pub origin_pitch: [f32; 4],
    /// `[quad_offset, quad_count, 0, 0]` into `rig_quads`.
    pub quads: [u32; 4],
}

/// GPU uniform payload for projection, visual-only sway, leaf flutter, daylight, aerial view
/// vector, world-locked per-vertex colour gradients, and lighting feature toggles on instanced rigs,
/// matching `RigWind` in `rig.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuRigWind {
    /// Camera-relative view-projection matrix.
    pub view_proj: [[f32; 4]; 4],
    /// Camera eye relative to the target (`xyz`) and lit flag (`w`: `1.0` when shaded).
    pub eye_lit: [f32; 4],
    /// `[enabled (0.0 | 1.0), time_wrapped_s, wind_speed_mps, gust_strength]`.
    pub wind0: [f32; 4],
    /// `[dir_x, dir_y, origin_mod_x, origin_mod_y]`.
    pub wind1: [f32; 4],
    /// `[origin_mod_z, pivot_z_world, default_height_m, inflate_m]`.
    pub wind2: [f32; 4],
    /// `[kind_tag, amplitude_m, frequency_hz, height_or_stiffness]`.
    pub rule0: [f32; 4],
    /// `[wavenumber_rad_per_m, flutter_amplitude_m, flutter_frequency_hz, fade_distance_m]`.
    pub rule1: [f32; 4],
    /// Beauty-look daylight uniform rows (`[enabled, fog_density, hdr_linear, 0]`, sun_dir,
    /// sun_colour, sky_ambient, ground_ambient, horizon_colour).
    pub daylight: [[f32; 4]; 6],
    /// `[forward.x, forward.y, forward.z, ortho (1.0 | 0.0)]` for aerial perspective & fog distance.
    pub forward_ortho: [f32; 4],
    /// `[origin.x % 256, origin.y % 256, origin.z, voxel_colour_active (1.0 | 0.0)]` for
    /// world-locked Cube World-style per-vertex gradients matching `world_render.wgsl`.
    pub origin_mod: [f32; 4],
    /// `[ao_strength, emitter_light (0.0 | 1.0), pre_exposure, 0.0]`.
    pub look: [f32; 4],
}

/// One per-frame instanced bone transform (`32 B`) stored in `rig_instances` (`@group(0) @binding(3)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct RigInstance {
    /// Bone origin relative to the camera's target (`world_bone_origin - camera.origin`, metres,
    /// subtracted in `f64` first).
    pub pos: [f32; 3],
    /// Low `16` bits = `mesh_id` into `rig_meshes`; upper bits = selection, paper, sway & root height flags.
    pub mesh_and_flags: u32,
    /// World orientation quaternion `[x, y, z, w]` matching `cav_core::Quat`.
    pub rot: [f32; 4],
}

/// One contiguous range of [`RigInstance`] records sharing the same `mesh_id`, issued as a single
/// `draw(0..vertex_count, 0..instance_count)` call (`first_instance == 0` for WebGPU core).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RigDrawBatch {
    /// First instance index inside the uploaded [`RigInstance`] slice for the current frame.
    pub first_instance: u32,
    /// Number of bone instances sharing `mesh_id` in this batch.
    pub instance_count: u32,
    /// Vertex count (`4 * quad_count`) for this batch's shared bone mesh.
    pub vertex_count: u32,
}

/// Diagnostic cache, sharing, and allocation statistics for [`RigGpu`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RigGpuStats {
    /// Number of unique bone meshes built and inserted into the quad arena cleanly on miss.
    pub mesh_builds: u64,
    /// Number of bone mesh lookups satisfied directly from the resident GPU slot table.
    pub mesh_hits: u64,
    /// Number of distinct bone meshes currently resident in the rig quad arena.
    pub unique_meshes: usize,
    /// Number of bone instances prepared in the most recent rigged frame (`0` for non-rig scenes).
    pub last_frame_instances: usize,
    /// Number of instanced draw batches in the most recent rigged frame.
    pub last_frame_batches: usize,
    /// Total instanced quads drawn across all batches in the most recent rigged frame.
    pub last_frame_quads_drawn: u64,
    /// Compiled-rig solver cache hits across frames and species instances.
    pub compiled_rig_hits: u64,
    /// Compiled-rig solver cache misses (`RigSpec::compiled()` invocations).
    pub compiled_rig_misses: u64,
    /// Cached bone [`VoxTree`] lookups satisfied without re-voxelising.
    pub vox_tree_hits: u64,
    /// Cached bone [`VoxTree`] misses (`ShapeSpec::tree()` invocations).
    pub vox_tree_misses: u64,
    /// Number of allocations / capacity growths of the GPU rig quad buffer.
    pub quad_allocs: u64,
    /// Number of allocations / capacity growths of the GPU rig mesh metadata buffer.
    pub mesh_allocs: u64,
    /// Number of allocations / capacity growths of the GPU rig instance buffer.
    pub instance_allocs: u64,
    /// Current capacity of the rig quad arena buffer, in quads.
    pub quad_capacity: u32,
    /// Current buddy allocator high-water mark (`QuadArena::top`), in quads.
    pub arena_top: u32,
    /// Instance payload bytes prepared on the most recent rigged frame.
    pub last_instance_bytes: u64,
    /// `rig_quad_refs` bytes uploaded on the most recent rigged frame (`0` on topology cache hit).
    pub last_frame_quad_refs_bytes: u64,
    /// Cumulative number of `rig_quad_refs` buffer uploads performed.
    pub quad_ref_uploads: u64,
    /// Current capacity of the `rig_quad_refs` GPU buffer, in quad references.
    pub quad_refs_capacity: u32,
    /// Number of allocations / capacity growths of the GPU `rig_quad_refs` buffer.
    pub quad_refs_allocs: u64,
    /// Number of rigged bodies per [`RigLod`] tier (`[L0, L1, L2]`) on the most recent frame.
    pub last_frame_lods: [usize; 3],
}

/// CPU-prepared instanced rig draw state (inspectable directly in CPU-only quick tests).
#[derive(Clone, Debug, Default)]
pub struct CpuPreparedRigFrame {
    /// Sorted per-bone instances for the current frame.
    pub instances: Vec<RigInstance>,
    /// Contiguous per-`mesh_id` instanced draw batches.
    pub batches: Vec<RigDrawBatch>,
    /// Total quads referenced by `instances`.
    pub total_quads_drawn: u64,
}

/// GPU-ready rig draw state produced by [`RigGpu::prepare`] for the current scene pass.
pub(crate) struct RigDraw<'a> {
    pub(crate) bind_group: &'a wgpu::BindGroup,
    pub(crate) quad_count: u32,
    pub(crate) batches: &'a [RigDrawBatch],
    pub(crate) unculled: bool,
    pub(crate) bytes_uploaded: u64,
}

/// Optional camera angular-size parameters enabling distance LODs for [`RigGpu`].
#[derive(Clone, Copy, Debug)]
pub struct RigLodView {
    /// Unique pane identifier (`PaneTarget::id`) isolating per-pane hysteresis history.
    pub pane_id: u64,
    /// Camera eye in world coordinates (metres).
    pub eye_world: Vec3,
    /// Vertical focal length in pixels (`viewport_h / (2 * tan(fov_y / 2))` or ortho scale).
    pub focal_px: f64,
    /// Whether the projection is orthographic.
    pub ortho: bool,
}

/// View parameters passed to [`RigGpu::prepare`].
pub(crate) struct RigViewParams<'a> {
    pub(crate) pane_id: u64,
    pub(crate) time: Time,
    pub(crate) origin: Vec3,
    pub(crate) eye_rel: [f32; 3],
    pub(crate) eye_world: Vec3,
    pub(crate) view_proj: [[f32; 4]; 4],
    pub(crate) focal_px: f64,
    pub(crate) ortho: bool,
    pub(crate) allow_lod: bool,
    pub(crate) complete: bool,
    pub(crate) highlight: Option<Target>,
    pub(crate) style: DrawStyle,
    pub(crate) hidden: &'a [String],
    pub(crate) wind: crate::sway::WindFrameState,
    pub(crate) sway_rule: crate::sway::SwayRule,
    pub(crate) daylight: [[f32; 4]; 6],
    pub(crate) forward_ortho: [f32; 4],
    pub(crate) voxel_colour: bool,
    pub(crate) ao_strength: f32,
    pub(crate) emitter_light: bool,
    pub(crate) pre_exposure: f32,
}

/// Compiled render pipelines and `@group(0)` layout for unified batched rig bone meshes.
#[derive(Debug)]
pub(crate) struct RigPipelines {
    shader: wgpu::ShaderModule,
    pub(crate) bind_group_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pub(crate) opaque: wgpu::RenderPipeline,
    pub(crate) xray: wgpu::RenderPipeline,
    pub(crate) unculled: wgpu::RenderPipeline,
    pub(crate) quad_cluster_indices: TrackedBuffer,
}

impl RigPipelines {
    /// Builds the rig quad/mesh/instance/quad_ref bind-group layout and display/x-ray/control pipelines.
    pub(crate) fn new(
        gpu: &Gpu,
        light_layout: &wgpu::BindGroupLayout,
        aerial_layout: &wgpu::BindGroupLayout,
        sun_shadow_layout: &wgpu::BindGroupLayout,
        target_format: wgpu::TextureFormat,
        samples: u32,
        depth: wgpu::TextureFormat,
    ) -> Self {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rig"),
            source: wgpu::ShaderSource::Wgsl(render_source().into()),
        });
        let storage_vs = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rig"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, ..storage_vs },
                wgpu::BindGroupLayoutEntry { binding: 1, ..storage_vs },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 3, ..storage_vs },
                wgpu::BindGroupLayoutEntry { binding: 4, ..storage_vs },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rig"),
            bind_group_layouts: &[
                Some(&bind_group_layout),
                Some(light_layout),
                Some(aerial_layout),
                Some(sun_shadow_layout),
            ],
            immediate_size: 0,
        });
        let opaque = make_rig_pipeline(
            device,
            &pipeline_layout,
            &shader,
            target_format,
            samples,
            depth,
            "rig, opaque",
            Some(wgpu::Face::Back),
            wgpu::CompareFunction::Greater,
            false,
        );
        let xray = make_rig_pipeline(
            device,
            &pipeline_layout,
            &shader,
            target_format,
            samples,
            depth,
            "rig, x-ray",
            Some(wgpu::Face::Back),
            wgpu::CompareFunction::Always,
            true,
        );
        let unculled = make_rig_pipeline(
            device,
            &pipeline_layout,
            &shader,
            target_format,
            samples,
            depth,
            "rig, unculled control",
            None,
            wgpu::CompareFunction::GreaterEqual,
            false,
        );
        let indices = crate::world::quad_cluster_index_array();
        cav_prof::count!(work, "gpu.buffers_created", 1);
        let quad_cluster_indices = tracked::buffer_init(
            gpu,
            GpuMemoryKind::Indirect,
            "rig quad cluster indices",
            bytemuck::cast_slice(&indices),
            wgpu::BufferUsages::INDEX,
        );
        Self { shader, bind_group_layout, pipeline_layout, opaque, xray, unculled, quad_cluster_indices }
    }

    /// Builds the `Rgba16Float` HDR-route opaque rig pipeline on demand inside `HdrGpuState`.
    pub(crate) fn make_hdr_pipeline(
        &self,
        gpu: &Gpu,
        samples: u32,
        depth: wgpu::TextureFormat,
        target_format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        make_rig_pipeline(
            &gpu.device,
            &self.pipeline_layout,
            &self.shader,
            target_format,
            samples,
            depth,
            "rig, hdr",
            Some(wgpu::Face::Back),
            wgpu::CompareFunction::Greater,
            false,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn make_rig_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    samples: u32,
    depth: wgpu::TextureFormat,
    label: &str,
    cull_mode: Option<wgpu::Face>,
    depth_compare: wgpu::CompareFunction,
    xray: bool,
) -> wgpu::RenderPipeline {
    let additive = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::SrcAlpha,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent::OVER,
    };
    let stencil = wgpu::StencilState::default();
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_rig"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState { front_face: wgpu::FrontFace::Ccw, cull_mode, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth,
            depth_write_enabled: Some(!xray),
            depth_compare: Some(depth_compare),
            stencil,
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_rig"),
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

/// Zero-allocation 128-bit binary digest builder (FNV-1a + SplitMix64) for hashing specs.
#[derive(Clone, Copy, Debug)]
struct Digest128 {
    a: u64,
    b: u64,
}

impl Digest128 {
    const fn new() -> Self {
        Self { a: 0xcbf2_9ce4_8422_2325, b: 0x9e37_79b9_7f4a_7c15 }
    }

    fn u64(&mut self, v: u64) {
        self.a = (self.a ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        let mut z = self.b.wrapping_add(v.wrapping_mul(0xbf58_476d_1ce4_e5b9));
        z = (z ^ (z >> 30)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.b = z ^ (z >> 31);
    }

    fn f64(&mut self, v: f64) {
        // Canonicalise `-0.0` to `+0.0` so signed zero matches cleanly across specs.
        let bits = if v == 0.0 { 0 } else { v.to_bits() };
        self.u64(bits);
    }

    fn bytes(&mut self, data: &[u8]) {
        self.u64(data.len() as u64);
        let (chunks, rem) = data.as_chunks::<8>();
        for &chunk in chunks {
            self.u64(u64::from_le_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.u64(u64::from_le_bytes(tail));
        }
    }

    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }

    fn opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(text) => {
                self.u64(1);
                self.str(text);
            }
            None => self.u64(0),
        }
    }

    fn f64s(&mut self, slice: &[f64]) {
        self.u64(slice.len() as u64);
        for &v in slice {
            self.f64(v);
        }
    }

    const fn finish(self) -> u128 {
        ((self.a as u128) << 64) | (self.b as u128)
    }
}

fn feed_axis(h: &mut Digest128, axis: cav_sim::shape::Axis) {
    let tag = match axis {
        cav_sim::shape::Axis::X => 0,
        cav_sim::shape::Axis::Y => 1,
        cav_sim::shape::Axis::Z => 2,
    };
    h.u64(tag);
}

fn feed_outline(h: &mut Digest128, outline: &cav_sim::profile::OutlineSpec) {
    match outline {
        cav_sim::profile::OutlineSpec::Polygon { points } => {
            h.u64(1);
            h.u64(points.len() as u64);
            for p in points {
                h.f64s(&p.0);
            }
        }
        cav_sim::profile::OutlineSpec::Circle { centre, radius } => {
            h.u64(2);
            h.f64s(&centre.0);
            h.f64(*radius);
        }
        cav_sim::profile::OutlineSpec::RoundedRect { centre, size, corner } => {
            h.u64(3);
            h.f64s(&centre.0);
            h.f64s(size);
            h.f64(*corner);
        }
        cav_sim::profile::OutlineSpec::CatmullRom { points, per_span } => {
            h.u64(4);
            h.u64(points.len() as u64);
            for p in points {
                h.f64s(&p.0);
            }
            h.u64(u64::from(*per_span));
        }
    }
}

fn feed_profile(h: &mut Digest128, profile: &cav_sim::profile::ProfileSpec) {
    feed_outline(h, &profile.outline);
    h.u64(profile.holes.len() as u64);
    for hole in &profile.holes {
        feed_outline(h, hole);
    }
}

fn feed_shape_kind(h: &mut Digest128, kind: &cav_sim::ShapeKind) {
    match kind {
        cav_sim::ShapeKind::Sphere { radius } => {
            h.u64(1);
            h.f64(*radius);
        }
        cav_sim::ShapeKind::Shell { outer, inner } => {
            h.u64(2);
            h.f64(*outer);
            h.f64(*inner);
        }
        cav_sim::ShapeKind::Cuboid { size } => {
            h.u64(3);
            h.f64s(size);
        }
        cav_sim::ShapeKind::Cylinder { radius, length, axis } => {
            h.u64(4);
            h.f64(*radius);
            h.f64(*length);
            feed_axis(h, *axis);
        }
        cav_sim::ShapeKind::Ellipsoid { radii } => {
            h.u64(5);
            h.f64s(radii);
        }
        cav_sim::ShapeKind::Cone { radius, height, axis } => {
            h.u64(6);
            h.f64(*radius);
            h.f64(*height);
            feed_axis(h, *axis);
        }
        cav_sim::ShapeKind::Torus { major, minor, axis } => {
            h.u64(7);
            h.f64(*major);
            h.f64(*minor);
            feed_axis(h, *axis);
        }
        cav_sim::ShapeKind::Ring { radius, axis } => {
            h.u64(8);
            h.f64(*radius);
            feed_axis(h, *axis);
        }
        cav_sim::ShapeKind::Rod { from, to } => {
            h.u64(9);
            h.f64s(&from.0);
            h.f64s(&to.0);
        }
        cav_sim::ShapeKind::Sheet { corners } => {
            h.u64(10);
            h.u64(corners.len() as u64);
            for v in corners {
                h.f64s(&v.0);
            }
        }
        cav_sim::ShapeKind::Disc { outer, inner, axis } => {
            h.u64(11);
            h.f64(*outer);
            h.f64(*inner);
            feed_axis(h, *axis);
        }
        cav_sim::ShapeKind::Platonic { solid, edge } => {
            h.u64(12);
            let s_tag = match solid {
                cav_sim::shape::PlatonicSolid::Tetrahedron => 0,
                cav_sim::shape::PlatonicSolid::Cube => 1,
                cav_sim::shape::PlatonicSolid::Octahedron => 2,
                cav_sim::shape::PlatonicSolid::Dodecahedron => 3,
                cav_sim::shape::PlatonicSolid::Icosahedron => 4,
            };
            h.u64(s_tag);
            h.f64(*edge);
        }
        cav_sim::ShapeKind::Polyhedron { vertices } => {
            h.u64(13);
            h.u64(vertices.len() as u64);
            for v in vertices {
                h.f64s(&v.0);
            }
        }
        cav_sim::ShapeKind::Mesh { file, scale, hash } => {
            h.u64(14);
            h.str(file);
            h.f64(*scale);
            h.opt_str(hash.as_deref());
        }
        cav_sim::ShapeKind::Triangles { vertices, triangles } => {
            h.u64(15);
            h.u64(vertices.len() as u64);
            for v in vertices {
                h.f64s(&v.0);
            }
            h.u64(triangles.len() as u64);
            for c in triangles {
                for &idx in &c.0 {
                    h.u64(u64::from(idx));
                }
            }
        }
        cav_sim::ShapeKind::Extrude { profile, height, axis } => {
            h.u64(16);
            feed_profile(h, profile);
            h.f64(*height);
            feed_axis(h, *axis);
        }
        cav_sim::ShapeKind::Revolve { profile, axis, angle } => {
            h.u64(17);
            feed_profile(h, profile);
            feed_axis(h, *axis);
            h.f64(*angle);
        }
        cav_sim::ShapeKind::Sweep { profile, path } => {
            h.u64(18);
            feed_profile(h, profile);
            h.u64(path.points.len() as u64);
            for v in &path.points {
                h.f64s(&v.0);
            }
            let c_tag = match path.curve {
                cav_sim::profile::PathCurve::Polyline => 0,
                cav_sim::profile::PathCurve::CatmullRom => 1,
            };
            h.u64(c_tag);
            h.u64(u64::from(path.per_span));
        }
    }
}

fn feed_shape_spec(h: &mut Digest128, shape: &cav_sim::ShapeSpec) {
    feed_shape_kind(h, &shape.kind);
    h.f64(shape.pitch);
    h.u64(u64::from(shape.supersample));
    h.opt_str(shape.material.as_deref());
    h.u64(shape.parts.len() as u64);
    for part in &shape.parts {
        let mode = match part.mode {
            cav_sim::shape::PartMode::Add => 0,
            cav_sim::shape::PartMode::Paint => 1,
            cav_sim::shape::PartMode::Erase => 2,
        };
        h.u64(mode);
        h.opt_str(part.material.as_deref());
        h.f64s(&part.at);
        match &part.kind {
            cav_sim::shape::PartKind::Solid { shape } => {
                h.u64(1);
                feed_shape_kind(h, shape);
            }
            cav_sim::shape::PartKind::Stroke { radius, points } => {
                h.u64(2);
                h.f64(*radius);
                h.u64(points.len() as u64);
                for v in points {
                    h.f64s(&v.0);
                }
            }
        }
    }
    let rep = match shape.representation {
        cav_sim::Representation::Sampled => 0,
        cav_sim::Representation::Fill => 1,
        cav_sim::Representation::Centroid => 2,
        cav_sim::Representation::Second => 3,
        cav_sim::Representation::Pieces => 4,
        cav_sim::Representation::Exact => 5,
    };
    h.u64(rep);
}

fn feed_bone(h: &mut Digest128, bone: &BoneSpec) {
    h.str(&bone.name);
    h.opt_str(bone.parent.as_deref());
    h.f64s(&bone.head);
    h.f64s(&bone.centre);
    feed_shape_spec(h, &bone.part);
    h.f64(bone.mass);
}

fn feed_gait(h: &mut Digest128, gait: &Gait) {
    match gait {
        Gait::Still => h.u64(0),
        Gait::Clip { name } => {
            h.u64(1);
            h.str(name);
        }
        Gait::Walk { step_frequency, stride, swing } => {
            h.u64(2);
            h.f64(*step_frequency);
            h.f64(*stride);
            h.u64(swing.len() as u64);
            for s in swing {
                h.str(&s.bone);
                h.f64s(&s.axis);
                h.f64(s.amplitude);
                h.f64(s.phase);
                h.u64(u64::from(s.harmonic));
            }
        }
        Gait::Sway(sway) => {
            h.u64(3);
            h.u64(sway.wind.seed);
            h.f64s(&sway.wind.direction);
            h.f64(sway.wind.ground_z);
            h.f64(sway.wind.reference_height);
            h.f64(sway.wind.u_star);
            match sway.wind.profile {
                cav_sim::rig::SwayWindProfile::LogLaw { roughness_length, displacement } => {
                    h.u64(1);
                    h.f64(roughness_length);
                    h.f64(displacement);
                }
                cav_sim::rig::SwayWindProfile::PowerLaw { reference_speed, exponent, displacement } => {
                    h.u64(2);
                    h.f64(reference_speed);
                    h.f64(exponent);
                    h.f64(displacement);
                }
            }
            h.u64(sway.wind.gust_harmonics as u64);
            h.f64(sway.wind.min_frequency);
            h.f64(sway.wind.max_frequency);
            h.f64(sway.wind.lateral_scale);
            h.f64(sway.wind.lateral_spread);
            h.f64(sway.youngs_modulus);
            h.f64(sway.section_radius);
            h.f64(sway.damping_ratio);
            h.f64(sway.drag_coefficient);
            h.f64(sway.air_density);
            h.f64(sway.base_stiffness_factor);
            h.u64(sway.max_modes as u64);
            h.f64(sway.scale);
            h.f64(sway.vogel_exponent);
            h.u64(u64::from(sway.include_mean_lean));
            h.f64s(&sway.anchor);
            h.u64(sway.joints.len() as u64);
            for j in &sway.joints {
                h.str(&j.bone);
                for opt in [j.length, j.radius, j.youngs_modulus, j.drag_area, j.inertia, j.damping_ratio] {
                    match opt {
                        Some(v) => {
                            h.u64(1);
                            h.f64(v);
                        }
                        None => h.u64(0),
                    }
                }
                match j.drag_centre {
                    Some(c) => {
                        h.u64(1);
                        h.f64s(&c);
                    }
                    None => h.u64(0),
                }
            }
        }
    }
}

fn feed_density_field(h: &mut Digest128, field: &cav_sim::materials::DensityFieldSpec) {
    use cav_sim::materials::{DensityFieldSpec, NoiseKindSpec};
    match field {
        DensityFieldSpec::Polynomial { terms } => {
            h.u64(1);
            h.u64(terms.len() as u64);
            for t in terms {
                for &p in &t.powers {
                    h.u64(u64::from(p));
                }
                h.f64(t.coefficient);
            }
        }
        DensityFieldSpec::Noise { kind, wavelength, amplitude, seed } => {
            h.u64(2);
            let k = match kind {
                NoiseKindSpec::Perlin => 0,
                NoiseKindSpec::Value => 1,
            };
            h.u64(k);
            h.f64(*wavelength);
            h.f64(*amplitude);
            h.u64(*seed);
        }
        DensityFieldSpec::Hash { cell, amplitude, seed } => {
            h.u64(3);
            h.f64(*cell);
            h.f64(*amplitude);
            h.u64(*seed);
        }
        DensityFieldSpec::Piecewise { axis, breaks, values } => {
            h.u64(4);
            feed_axis(h, *axis);
            h.f64s(breaks);
            h.f64s(values);
        }
        DensityFieldSpec::Sampled { origin, pitch, dims, values } => {
            h.u64(5);
            h.f64s(origin);
            h.f64(*pitch);
            for &d in dims {
                h.u64(u64::from(d));
            }
            h.f64s(values);
        }
        DensityFieldSpec::Sum(items) => {
            h.u64(6);
            h.u64(items.len() as u64);
            for item in items {
                feed_density_field(h, item);
            }
        }
        DensityFieldSpec::Product(items) => {
            h.u64(7);
            h.u64(items.len() as u64);
            for item in items {
                feed_density_field(h, item);
            }
        }
    }
}

fn hash_materials(materials: &[MaterialSpec]) -> u128 {
    let mut h = Digest128::new();
    h.u64(materials.len() as u64);
    for m in materials {
        h.str(&m.label);
        h.f64(m.density);
        h.str(&m.colour);
        if let Some(field) = &m.field {
            h.u64(1);
            feed_density_field(&mut h, field);
        } else {
            h.u64(0);
        }
        if let Some(sway) = &m.sway {
            h.u64(1);
            h.u64(u64::from(sway.kind.as_u8()));
            h.f64(sway.amplitude_m);
            h.f64(sway.flutter_amplitude_m);
        } else {
            h.u64(0);
        }
    }
    h.finish()
}

fn bone_mesh_key_base(bone: &BoneSpec, palette: &[[u8; 3]], sway_palette: &[u8]) -> Digest128 {
    let mut h = Digest128::new();
    feed_shape_spec(&mut h, &bone.part);
    h.f64(bone.mass);
    h.u64(palette.len() as u64);
    for (idx, &rgb) in palette.iter().enumerate() {
        let sway = sway_palette.get(idx).copied().unwrap_or(0);
        h.u64(
            (u64::from(sway) << 24)
                | (u64::from(rgb[0]) << 16)
                | (u64::from(rgb[1]) << 8)
                | u64::from(rgb[2]),
        );
    }
    h
}

fn finalize_bone_mesh_key(mut h: Digest128, fallback_rgb: [u8; 3], key_salt: u8, lod_shift: u8) -> u128 {
    h.u64(
        (u64::from(fallback_rgb[0]) << 16) | (u64::from(fallback_rgb[1]) << 8) | u64::from(fallback_rgb[2]),
    );
    h.u64((u64::from(lod_shift) << 8) | u64::from(key_salt));
    h.finish()
}

type RigPaletteCacheEntry = (u64, Arc<Vec<CachedBonePaletteKey>>);
type RigPaletteCache = FastHashMap<(u128, u128), RigPaletteCacheEntry>;

fn hash_rig_bones_and_gait(rig: &RigSpec) -> (u128, u128) {
    let mut h = Digest128::new();
    h.u64(rig.bones.len() as u64);
    for bone in &rig.bones {
        feed_bone(&mut h, bone);
    }
    let bones = h.a;
    let bones_b = h.b;
    let bones_digest = ((bones as u128) << 64) | (bones_b as u128);
    feed_gait(&mut h, &rig.gait);
    (bones_digest, h.finish())
}

#[derive(Debug)]
struct RigMeshSlot {
    key: u128,
    block: (u32, u8),
    quad_count: u32,
    mesh: Arc<BodyLocalMesh>,
    gpu_desc: GpuRigMesh,
    last_used: u64,
}

#[derive(Debug)]
struct CachedBonePaletteKey {
    palette: Vec<[u8; 3]>,
    sway_palette: Vec<u8>,
    key_base: Digest128,
}

#[derive(Debug)]
struct CachedSpeciesMeshes {
    generation: u64,
    bone_mesh_ids: Vec<u32>,
    last_used: u64,
}

#[derive(Debug)]
struct LiveBodyPoseExtra {
    mass_bits: u64,
    radius_bits: u64,
    shape: Option<cav_sim::ShapeSpec>,
    contact: Option<cav_sim::ContactRef>,
    tree: Option<Box<cav_sim::TreeRigSpec>>,
}

#[derive(Debug)]
struct CachedBodyPoseKey {
    label: String,
    motion: cav_sim::Motion,
    orientation: Option<cav_sim::Orientation>,
    appears_bits: Option<u64>,
    vanishes_bits: Option<u64>,
    rig: Option<Box<RigSpec>>,
    rig_hashes: Option<(u128, u128)>,
    rig_min_pitch: f64,
    live_extra: Option<LiveBodyPoseExtra>,
}

impl CachedBodyPoseKey {
    fn from_body(body: &cav_sim::BodySpec, any_live: bool) -> Self {
        let rig_hashes = body.rig.as_deref().map(hash_rig_bones_and_gait);
        let rig_min_pitch = body.rig.as_deref().map_or(f64::INFINITY, |rig| {
            rig.bones
                .iter()
                .map(|b| b.part.pitch)
                .filter(|p| p.is_finite() && *p > 0.0)
                .fold(f64::INFINITY, f64::min)
        });
        Self {
            label: body.label.clone(),
            motion: body.motion.clone(),
            orientation: body.orientation.clone(),
            appears_bits: body.appears.map(f64::to_bits),
            vanishes_bits: body.vanishes.map(f64::to_bits),
            rig: body.rig.clone(),
            rig_hashes,
            rig_min_pitch,
            live_extra: any_live.then(|| LiveBodyPoseExtra {
                mass_bits: body.mass.to_bits(),
                radius_bits: body.radius.to_bits(),
                shape: body.shape.clone(),
                contact: body.contact,
                tree: body.tree.clone(),
            }),
        }
    }

    fn matches(&self, body: &cav_sim::BodySpec, any_live: bool) -> bool {
        if self.label != body.label
            || self.motion != body.motion
            || self.orientation != body.orientation
            || self.appears_bits != body.appears.map(f64::to_bits)
            || self.vanishes_bits != body.vanishes.map(f64::to_bits)
            || self.rig != body.rig
        {
            return false;
        }
        if !any_live {
            return self.live_extra.is_none();
        }
        let Some(extra) = &self.live_extra else {
            return false;
        };
        extra.mass_bits == body.mass.to_bits()
            && extra.radius_bits == body.radius.to_bits()
            && extra.shape == body.shape
            && extra.contact == body.contact
            && extra.tree == body.tree
    }
}

#[derive(Debug)]
struct CachedPoses {
    gravity_bits: u64,
    materials: Vec<MaterialSpec>,
    materials_hash: u128,
    bodies: Vec<CachedBodyPoseKey>,
    poses: Poses,
}

impl CachedPoses {
    fn from_scene(scene: &SceneSpec, materials_hash: u128, any_live: bool) -> Self {
        Self {
            gravity_bits: scene.array.instrument.gravity.to_bits(),
            materials: scene.materials.clone(),
            materials_hash,
            bodies: scene.bodies.iter().map(|b| CachedBodyPoseKey::from_body(b, any_live)).collect(),
            poses: Poses::new(scene),
        }
    }

    fn matches(&self, scene: &SceneSpec, materials_hash: u128, any_live: bool) -> bool {
        self.gravity_bits == scene.array.instrument.gravity.to_bits()
            && (!any_live || self.materials_hash == materials_hash)
            && self.bodies.len() == scene.bodies.len()
            && self.bodies.iter().zip(&scene.bodies).all(|(c, b)| c.matches(b, any_live))
    }
}

#[derive(Clone, Debug)]
struct CachedRigBone {
    world_pos: Vec3,
    rot: [f32; 4],
    base_mesh_flags: u32,
    body_index: usize,
}

#[derive(Debug)]
struct CachedRigFrame {
    time: Time,
    eval_time: Time,
    test_stale_transform: bool,
    paper: bool,
    unculled: bool,
    slot_generation: u64,
    materials_hash: u128,
    hidden: Vec<String>,
    body_lods: Vec<RigLod>,
    lod_counts: [usize; 3],
    sorted_bones: Vec<CachedRigBone>,
    instance_mesh_ids: Vec<u32>,
    batches: Vec<RigDrawBatch>,
    active_mesh_ids: Vec<u32>,
    mesh_hits_per_frame: u64,
    compiled_hits_per_frame: u64,
    total_quads: u64,
}

#[derive(Debug)]
struct RigGpuBuffers {
    quads: TrackedBuffer,
    quads_capacity: u32,
    meshes: TrackedBuffer,
    meshes_capacity: u32,
    instances: TrackedBuffer,
    instances_capacity: u32,
    quad_refs: TrackedBuffer,
    quad_refs_capacity: u32,
    wind: TrackedBuffer,
    bind_group: wgpu::BindGroup,
    uploaded_instances: Vec<RigInstance>,
    last_wind: Option<GpuRigWind>,
}

/// Persistent GPU + CPU cache state for unified batched articulated voxel rigs (`TASK-S6-32`).
///
/// Allocated lazily on the first frame containing a filled rigged body so non-rig scenes pay zero
/// GPU allocations or ledger bytes.
#[derive(Debug)]
pub(crate) struct RigGpu {
    arena: QuadArena,
    quad_capacity: u32,
    slots: Vec<Option<RigMeshSlot>>,
    free_slots: Vec<u32>,
    slots_by_key: FastHashMap<u128, u32>,
    slot_generation: u64,

    // Cache `(bones_digest, materials_digest, paper, lod_shift)` -> list of resident `mesh_id`s per bone.
    species_cache: FastHashMap<(u128, u128, bool, u8), CachedSpeciesMeshes>,

    // Cache `(bones_digest, materials_digest)` -> pre-resolved bone palettes & partial Digest128 keys.
    rig_palette_cache: RigPaletteCache,

    // Per-pane, per-body hysteresis LOD history (`pane_id -> (body_index -> RigLod)`).
    lod_history: FastHashMap<u64, FastHashMap<usize, RigLod>>,

    // Bounded LRU cache of `Arc<VoxTree>` per `(bone_part, mass, palette)` digest.
    tree_cache: FastHashMap<u128, (u64, Arc<VoxTree>)>,
    tree_bytes: usize,

    // Bounded LRU cache of precompiled `Arc<CompiledRig>` per full `RigSpec` digest.
    compiled_cache: FastHashMap<u128, (u64, Arc<CompiledRig>)>,

    // Incremental GPU upload bookkeeping.
    dirty_mesh_ids: Vec<u32>,
    dirty_all_quads: bool,
    meshes_dirty: bool,
    quad_refs_dirty: bool,
    uploaded_quad_refs_gen: u64,
    uploaded_quad_refs_mesh_ids: Vec<u32>,
    frame_seq: u64,

    // Reusable per-frame staging scratch.
    scratch_instances: Vec<RigInstance>,
    scratch_instance_mesh_ids: Vec<u32>,
    scratch_raw_meta: Vec<(Vec3, usize)>,
    scratch_batches: Vec<RigDrawBatch>,
    scratch_quad_refs: Vec<[u32; 2]>,
    scratch_body_lods: Vec<RigLod>,
    scratch_bone_mesh_ids: Vec<u32>,
    scratch_staging_quads: Vec<GpuRigQuad>,
    scratch_mesh_table: Vec<GpuRigMesh>,
    frame_poses_cache: FastHashMap<u128, Vec<cav_core::Pose>>,
    cached_poses: Option<CachedPoses>,
    cached_frame: Option<CachedRigFrame>,

    buffers: Option<RigGpuBuffers>,
    stats: RigGpuStats,
    pending_builds: bool,

    // Test-only controls (`#[doc(hidden)]` on `Renderer` / `rig`).
    pub(crate) test_stale_transform: bool,
    pub(crate) test_unculled_coplanar: bool,
}

impl Default for RigGpu {
    fn default() -> Self {
        Self::new()
    }
}

impl RigGpu {
    pub(crate) fn new() -> Self {
        Self {
            arena: QuadArena::default(),
            quad_capacity: INITIAL_RIG_QUADS,
            slots: Vec::new(),
            free_slots: Vec::new(),
            slots_by_key: FastHashMap::default(),
            slot_generation: 0,
            species_cache: FastHashMap::default(),
            rig_palette_cache: FastHashMap::default(),
            lod_history: FastHashMap::default(),
            tree_cache: FastHashMap::default(),
            tree_bytes: 0,
            compiled_cache: FastHashMap::default(),
            dirty_mesh_ids: Vec::new(),
            dirty_all_quads: false,
            meshes_dirty: false,
            quad_refs_dirty: true,
            uploaded_quad_refs_gen: u64::MAX,
            uploaded_quad_refs_mesh_ids: Vec::new(),
            frame_seq: 0,
            scratch_instances: Vec::new(),
            scratch_instance_mesh_ids: Vec::new(),
            scratch_raw_meta: Vec::new(),
            scratch_batches: Vec::new(),
            scratch_quad_refs: Vec::new(),
            scratch_body_lods: Vec::new(),
            scratch_bone_mesh_ids: Vec::with_capacity(64),
            scratch_staging_quads: Vec::new(),
            scratch_mesh_table: Vec::new(),
            frame_poses_cache: FastHashMap::default(),
            cached_poses: None,
            cached_frame: None,
            buffers: None,
            stats: RigGpuStats { quad_capacity: INITIAL_RIG_QUADS, ..RigGpuStats::default() },
            pending_builds: false,
            test_stale_transform: false,
            test_unculled_coplanar: false,
        }
    }

    pub(crate) fn stats(&self) -> RigGpuStats {
        let mut s = self.stats;
        s.unique_meshes = self.slots_by_key.len();
        s.quad_capacity = self.quad_capacity;
        s.arena_top = self.arena.top;
        s
    }

    pub(crate) const fn has_pending_builds(&self) -> bool {
        self.pending_builds
    }

    /// Resident CPU bytes held by cached bone trees, slot metadata, compiled rigs and scratch.
    pub(crate) fn cpu_resident_bytes(&self) -> usize {
        let slot_meta = self.slots.capacity() * size_of::<Option<RigMeshSlot>>()
            + self.free_slots.capacity() * size_of::<u32>()
            + self
                .slots
                .iter()
                .flatten()
                .map(|s| s.mesh.quads.capacity() * size_of::<crate::scene::BodyQuad>())
                .sum::<usize>();
        let species =
            self.species_cache.values().map(|c| c.bone_mesh_ids.capacity() * size_of::<u32>()).sum::<usize>();
        let scratch = self.scratch_instances.capacity() * size_of::<RigInstance>()
            + self.scratch_batches.capacity() * size_of::<RigDrawBatch>()
            + (self.scratch_instance_mesh_ids.capacity()
                + self.uploaded_quad_refs_mesh_ids.capacity()
                + self.scratch_bone_mesh_ids.capacity())
                * size_of::<u32>()
            + self.scratch_quad_refs.capacity() * size_of::<[u32; 2]>()
            + self.scratch_staging_quads.capacity() * size_of::<GpuRigQuad>()
            + self.scratch_mesh_table.capacity() * size_of::<GpuRigMesh>();
        self.tree_bytes + slot_meta + species + scratch
    }

    pub(crate) fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        ledger.record(
            "mesh_cache.rig",
            self.cpu_resident_bytes() as u64,
            Some(MAX_RIG_CPU_CACHE_BYTES as u64),
        );
    }

    fn get_or_compile_rig(&mut self, rig: &RigSpec, full_hash: u128) -> Result<Arc<CompiledRig>, String> {
        let key = full_hash;
        let seq = self.frame_seq;
        if let Some((last, compiled)) = self.compiled_cache.get_mut(&key) {
            *last = seq;
            self.stats.compiled_rig_hits += 1;
            return Ok(Arc::clone(compiled));
        }
        let compiled = Arc::new(rig.compiled()?);
        self.stats.compiled_rig_misses += 1;
        if self.compiled_cache.len() >= MAX_COMPILED_RIG_CACHE_ENTRIES
            && let Some((&oldest_key, _)) = self.compiled_cache.iter().min_by_key(|(_, (t, _))| *t)
        {
            self.compiled_cache.remove(&oldest_key);
        }
        self.compiled_cache.insert(key, (seq, Arc::clone(&compiled)));
        Ok(compiled)
    }

    fn get_or_build_bone_tree(
        &mut self,
        bone: &BoneSpec,
        materials: &[MaterialSpec],
        bone_key: u128,
    ) -> Result<Arc<VoxTree>, String> {
        let seq = self.frame_seq;
        if let Some((last, tree)) = self.tree_cache.get_mut(&bone_key) {
            *last = seq;
            self.stats.vox_tree_hits += 1;
            return Ok(Arc::clone(tree));
        }
        let built = Arc::new(
            bone.part.tree(bone.mass, materials).map_err(|why| format!("bone `{}`: {why}", bone.name))?,
        );
        self.stats.vox_tree_misses += 1;
        let bytes = built.bytes();
        if bytes <= MAX_RIG_CPU_CACHE_BYTES {
            while !self.tree_cache.is_empty()
                && (self.tree_cache.len() >= MAX_RIG_TREE_CACHE_ENTRIES
                    || self.tree_bytes + bytes > MAX_RIG_CPU_CACHE_BYTES)
            {
                let Some((&evict_key, _)) = self.tree_cache.iter().min_by_key(|(_, (t, _))| *t) else {
                    break;
                };
                if let Some((_, removed)) = self.tree_cache.remove(&evict_key) {
                    self.tree_bytes = self.tree_bytes.saturating_sub(removed.bytes());
                }
            }
            self.tree_bytes += bytes;
            self.tree_cache.insert(bone_key, (seq, Arc::clone(&built)));
        }
        Ok(built)
    }

    fn alloc_arena_block(&mut self, quads_needed: u32) -> Result<(u32, u8), String> {
        if quads_needed == 0 {
            return Ok((0, 0));
        }
        if let Some(block) = self.arena.take(quads_needed, self.quad_capacity) {
            return Ok(block);
        }
        // Evict least-recently-used bone slots not touched on the current frame.
        let cur_seq = self.frame_seq;
        while let Some(evict_id) = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(id, slot)| {
                slot.as_ref().filter(|s| s.last_used < cur_seq).map(|s| (id, s.last_used))
            })
            .min_by_key(|&(_, last)| last)
            .map(|(id, _)| id)
        {
            if let Some(removed) = self.slots[evict_id].take() {
                if removed.quad_count > 0 {
                    self.arena.give(removed.block);
                }
                self.slots_by_key.remove(&removed.key);
                self.free_slots.push(evict_id as u32);
                self.slot_generation += 1;
                if let Some(block) = self.arena.take(quads_needed, self.quad_capacity) {
                    return Ok(block);
                }
            }
        }
        // Current frame alone exceeds current quad capacity: grow up to `MAX_RIG_QUADS`.
        while self.quad_capacity < MAX_RIG_QUADS {
            self.quad_capacity = (self.quad_capacity.saturating_mul(2)).min(MAX_RIG_QUADS);
            self.dirty_all_quads = true;
            if let Some(block) = self.arena.take(quads_needed, self.quad_capacity) {
                return Ok(block);
            }
        }
        Err(format!("rig quad arena exhausted: single-frame rigs exceed MAX_RIG_QUADS ({MAX_RIG_QUADS})"))
    }

    fn get_or_build_rig_palette_keys(
        &mut self,
        rig: &RigSpec,
        rig_bones_hash: u128,
        materials: &[MaterialSpec],
        materials_hash: u128,
    ) -> Result<Arc<Vec<CachedBonePaletteKey>>, String> {
        let key = (rig_bones_hash, materials_hash);
        let seq = self.frame_seq;
        if let Some((last, cached)) = self.rig_palette_cache.get_mut(&key) {
            *last = seq;
            return Ok(Arc::clone(cached));
        }
        let mut entries = Vec::with_capacity(rig.bones.len());
        for bone in &rig.bones {
            let resolved =
                bone.part.materials(materials, "").map_err(|why| format!("bone `{}`: {why}", bone.name))?;
            let palette: Vec<[u8; 3]> = resolved.iter().copied().map(MaterialSpec::rgb).collect();
            let sway_palette: Vec<u8> = resolved
                .iter()
                .map(|m| m.sway.as_ref().map_or(0, |s| crate::sway::pack_sway_byte(s.kind, 1.0)))
                .collect();
            let key_base = bone_mesh_key_base(bone, &palette, &sway_palette);
            entries.push(CachedBonePaletteKey { palette, sway_palette, key_base });
        }
        let arc = Arc::new(entries);
        if self.rig_palette_cache.len() >= MAX_COMPILED_RIG_CACHE_ENTRIES
            && let Some((&oldest_key, _)) = self.rig_palette_cache.iter().min_by_key(|(_, (t, _))| *t)
        {
            self.rig_palette_cache.remove(&oldest_key);
        }
        self.rig_palette_cache.insert(key, (seq, Arc::clone(&arc)));
        Ok(arc)
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_bone_mesh_budgeted(
        &mut self,
        bone: &BoneSpec,
        materials: &[MaterialSpec],
        cached_palette: Option<&CachedBonePaletteKey>,
        fallback_rgb: [u8; 3],
        key_salt: u8,
        lod_shift: u8,
        build_start: web_time::Instant,
        build_budget_ms: Option<f64>,
        frame_builds: &mut u32,
    ) -> Result<Option<u32>, String> {
        let owned_palette;
        let (palette, sway_palette, key_base) = if let Some(cp) = cached_palette {
            (cp.palette.as_slice(), cp.sway_palette.as_slice(), cp.key_base)
        } else {
            let resolved =
                bone.part.materials(materials, "").map_err(|why| format!("bone `{}`: {why}", bone.name))?;
            let palette: Vec<[u8; 3]> = resolved.iter().copied().map(MaterialSpec::rgb).collect();
            let sway_palette: Vec<u8> = resolved
                .iter()
                .map(|m| m.sway.as_ref().map_or(0, |s| crate::sway::pack_sway_byte(s.kind, 1.0)))
                .collect();
            let key_base = bone_mesh_key_base(bone, &palette, &sway_palette);
            owned_palette = (palette, sway_palette);
            (owned_palette.0.as_slice(), owned_palette.1.as_slice(), key_base)
        };
        let key = finalize_bone_mesh_key(key_base, fallback_rgb, key_salt, lod_shift);
        let seq = self.frame_seq;
        if let Some(&mesh_id) = self.slots_by_key.get(&key) {
            if let Some(slot) = self.slots[mesh_id as usize].as_mut() {
                slot.last_used = seq;
            }
            self.stats.mesh_hits += 1;
            return Ok(Some(mesh_id));
        }

        if *frame_builds >= 1
            && let Some(budget_ms) = build_budget_ms
            && build_start.elapsed().as_secs_f64() * 1e3 >= budget_ms
        {
            return Ok(None);
        }

        // `VoxTree` is resolution-invariant across LOD shifts of the same bone, so share the tree
        // cache key at `lod_shift = 0`.
        let tree_key =
            if lod_shift == 0 { key } else { finalize_bone_mesh_key(key_base, fallback_rgb, key_salt, 0) };
        let tree = self.get_or_build_bone_tree(bone, materials, tree_key)?;
        let local_mesh =
            get_or_build_rig_bone_mesh(&tree, palette, sway_palette, fallback_rgb, key_salt, lod_shift);
        if self.free_slots.is_empty() && self.slots.len() >= MAX_RIG_MESHES as usize {
            return Err(format!("rig mesh table full: more than {MAX_RIG_MESHES} unique bone meshes"));
        }
        let quad_count = u32::try_from(local_mesh.quads.len())
            .map_err(|_| format!("bone `{}`: too many quads ({})", bone.name, local_mesh.quads.len()))?;
        let block = self.alloc_arena_block(quad_count)?;

        let mesh_id = if let Some(id) = self.free_slots.pop() {
            id
        } else {
            let next = self.slots.len();
            self.slots.push(None);
            next as u32
        };

        let gpu_desc = GpuRigMesh {
            origin_pitch: [
                local_mesh.origin.x as f32,
                local_mesh.origin.y as f32,
                local_mesh.origin.z as f32,
                local_mesh.pitch as f32,
            ],
            quads: [block.0, quad_count, 0, 0],
        };
        self.slots[mesh_id as usize] =
            Some(RigMeshSlot { key, block, quad_count, mesh: local_mesh, gpu_desc, last_used: seq });
        self.slots_by_key.insert(key, mesh_id);
        self.dirty_mesh_ids.push(mesh_id);
        self.meshes_dirty = true;
        self.stats.mesh_builds += 1;
        *frame_builds += 1;
        Ok(Some(mesh_id))
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_rig_meshes_into(
        &mut self,
        rig: &RigSpec,
        rig_bones_hash: u128,
        materials: &[MaterialSpec],
        materials_hash: u128,
        paper: bool,
        lod_shift: u8,
        build_start: web_time::Instant,
        build_budget_ms: Option<f64>,
        frame_builds: &mut u32,
        out: &mut Vec<u32>,
    ) -> Result<(), String> {
        out.clear();
        let cache_key = (rig_bones_hash, materials_hash, paper, lod_shift);
        let cur_gen = self.slot_generation;
        let seq = self.frame_seq;
        if let Some(cached) = self.species_cache.get_mut(&cache_key)
            && cached.generation == cur_gen
            && cached.bone_mesh_ids.len() == rig.bones.len()
        {
            cached.last_used = seq;
            for &id in &cached.bone_mesh_ids {
                if let Some(slot) = self.slots[id as usize].as_mut() {
                    slot.last_used = seq;
                }
                self.stats.mesh_hits += 1;
            }
            out.extend_from_slice(&cached.bone_mesh_ids);
            return Ok(());
        }

        let palette_keys =
            self.get_or_build_rig_palette_keys(rig, rig_bones_hash, materials, materials_hash)?;
        let fallback_rgb = rig_fallback_rgb(paper);
        let key_salt = if paper { 0xfe } else { 0xff };
        let mut any_deferred = false;
        for (bone, cached_pal) in rig.bones.iter().zip(palette_keys.iter()) {
            match self.ensure_bone_mesh_budgeted(
                bone,
                materials,
                Some(cached_pal),
                fallback_rgb,
                key_salt,
                lod_shift,
                build_start,
                build_budget_ms,
                frame_builds,
            )? {
                Some(id) => out.push(id),
                None => {
                    any_deferred = true;
                    out.push(PENDING_BONE_MESH);
                }
            }
        }
        if any_deferred {
            self.pending_builds = true;
            return Ok(());
        }
        // Only record the species cache entry after building all bones without triggering
        // evictions mid-rig (if eviction bumped `slot_generation`, next lookup heals cleanly).
        if self.species_cache.len() >= MAX_COMPILED_RIG_CACHE_ENTRIES
            && let Some((&old_k, _)) = self.species_cache.iter().min_by_key(|(_, v)| v.last_used)
        {
            self.species_cache.remove(&old_k);
        }
        self.species_cache.insert(
            cache_key,
            CachedSpeciesMeshes {
                generation: self.slot_generation,
                bone_mesh_ids: out.clone(),
                last_used: seq,
            },
        );
        Ok(())
    }

    /// Prepares instanced rig transforms and unified batch state purely on the CPU, updating
    /// `BODY_MESH_CACHE`, `VoxTree` cache, `CompiledRig` cache and buddy `QuadArena` state.
    pub(crate) fn prepare_cpu(
        &mut self,
        scene: &SceneSpec,
        time: Time,
        origin: Vec3,
        highlight: Option<Target>,
        style: DrawStyle,
        hidden: &[String],
    ) -> Result<Option<CpuPreparedRigFrame>, String> {
        self.prepare_cpu_with_budget(scene, time, origin, highlight, style, hidden, None, None)
    }

    /// [`Self::prepare_cpu`] with optional distance-based angular-size LOD selection.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_cpu_with_lod(
        &mut self,
        scene: &SceneSpec,
        time: Time,
        origin: Vec3,
        highlight: Option<Target>,
        style: DrawStyle,
        hidden: &[String],
        lod_view: Option<RigLodView>,
    ) -> Result<Option<CpuPreparedRigFrame>, String> {
        self.prepare_cpu_with_budget(scene, time, origin, highlight, style, hidden, lod_view, None)
    }

    /// [`Self::prepare_cpu_with_lod`] with an optional frame build budget (ms) for interactive
    /// time-slicing (`None` = synchronous full build).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_cpu_with_budget(
        &mut self,
        scene: &SceneSpec,
        time: Time,
        origin: Vec3,
        highlight: Option<Target>,
        style: DrawStyle,
        hidden: &[String],
        lod_view: Option<RigLodView>,
        build_budget_ms: Option<f64>,
    ) -> Result<Option<CpuPreparedRigFrame>, String> {
        if !self.prepare_frame_buffers(
            scene,
            time,
            origin,
            highlight,
            style,
            hidden,
            lod_view,
            build_budget_ms,
        )? {
            return Ok(None);
        }
        Ok(Some(CpuPreparedRigFrame {
            instances: self.scratch_instances.clone(),
            batches: self.scratch_batches.clone(),
            total_quads_drawn: self.stats.last_frame_quads_drawn,
        }))
    }

    fn resolve_body_lods(
        &mut self,
        scene: &SceneSpec,
        eval_time: Time,
        hidden: &[String],
        cached_poses: &CachedPoses,
        lod_view: Option<RigLodView>,
    ) {
        self.scratch_body_lods.clear();
        let Some(lv) = lod_view else {
            return;
        };
        if self.lod_history.len() >= 64 && !self.lod_history.contains_key(&lv.pane_id) {
            // Bound cached pane count so ephemeral offscreen targets cannot grow indefinitely.
            self.lod_history.clear();
        }
        let pane_hist = self.lod_history.entry(lv.pane_id).or_default();
        let poses = &cached_poses.poses;
        for (n, body) in scene.bodies.iter().enumerate() {
            if !hidden.is_empty() && hidden.contains(&body.label) {
                continue;
            }
            let Some(_rig) = &body.rig else {
                continue;
            };
            let body_pose = poses.pose(n, eval_time);
            let min_pitch = cached_poses.bodies[n].rig_min_pitch;
            let eff_radius = body.radius.max(6.0);
            let v_px = projected_rig_voxel_px(
                min_pitch,
                body_pose.position,
                eff_radius,
                lv.eye_world,
                lv.focal_px,
                lv.ortho,
            );
            let prev = pane_hist.get(&n).copied();
            let lod = select_rig_lod(prev, v_px);
            pane_hist.insert(n, lod);
            self.scratch_body_lods.push(lod);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_rig_instances(
        &mut self,
        scene: &SceneSpec,
        eval_time: Time,
        time: Time,
        origin: Vec3,
        highlight: Option<Target>,
        paper: bool,
        hidden: &[String],
        materials_hash: u128,
        cached_poses: &CachedPoses,
        bone_mesh_ids: &mut Vec<u32>,
        use_body_lods: bool,
        build_start: web_time::Instant,
        build_budget_ms: Option<f64>,
    ) -> Result<(u64, u64, [usize; 3]), String> {
        let mut bone_hits = 0u64;
        let mut total_quads = 0u64;
        let mut lod_counts = [0usize; 3];
        let mut rig_body_idx = 0usize;
        let mut frame_builds = 0u32;
        let poses = &cached_poses.poses;
        for (n, body) in scene.bodies.iter().enumerate() {
            if !hidden.is_empty() && hidden.contains(&body.label) {
                continue;
            }
            let Some(rig) = &body.rig else {
                continue;
            };
            let lod = if use_body_lods {
                self.scratch_body_lods.get(rig_body_idx).copied().unwrap_or(RigLod::L0)
            } else {
                RigLod::L0
            };
            rig_body_idx += 1;
            let (from, until) = body.exists();
            if !(time >= from && time < until) {
                continue;
            }
            lod_counts[lod as usize] += 1;
            let (bones_hash, full_hash) = cached_poses
                .bodies
                .get(n)
                .and_then(|c| c.rig_hashes)
                .unwrap_or_else(|| hash_rig_bones_and_gait(rig));
            self.resolve_rig_meshes_into(
                rig,
                bones_hash,
                &scene.materials,
                materials_hash,
                paper,
                lod as u8,
                build_start,
                build_budget_ms,
                &mut frame_builds,
                bone_mesh_ids,
            )?;
            bone_hits += rig.bones.len() as u64;
            if bone_mesh_ids.iter().all(|&id| id == PENDING_BONE_MESH) {
                continue;
            }
            if !self.frame_poses_cache.contains_key(&full_hash) {
                let compiled = self.get_or_compile_rig(rig, full_hash)?;
                let evaluated = compiled.transforms(eval_time);
                self.frame_poses_cache.insert(full_hash, evaluated);
            }
            let bone_poses = &self.frame_poses_cache[&full_hash];
            let body_pose = poses.pose(n, eval_time);
            let selected = highlight == Some(Target::Body(n + 1));

            let mut base_flags = if selected { FLAG_SELECTED } else { 0 };
            if paper {
                base_flags |= FLAG_PAPER;
            }
            if self.test_unculled_coplanar {
                base_flags |= FLAG_TEST_UNFLIPPED;
            }

            for ((bone, bone_pose), &mesh_id) in rig.bones.iter().zip(bone_poses).zip(bone_mesh_ids.iter()) {
                if mesh_id == PENDING_BONE_MESH {
                    continue;
                }
                let Some(slot) = &self.slots[mesh_id as usize] else {
                    continue;
                };
                if slot.quad_count == 0 {
                    continue;
                }
                total_quads += u64::from(slot.quad_count);
                let rest_centre = Vec3::from_array(bone.centre);
                let local = if bone_pose.rotation.is_identity() {
                    bone_pose.position + rest_centre
                } else {
                    bone_pose.position + bone_pose.rotation.rotate(rest_centre)
                };
                let world_pos = if body_pose.rotation.is_identity() {
                    body_pose.position + local
                } else {
                    body_pose.position + body_pose.rotation.rotate(local)
                };
                let mut world_rot = if bone_pose.rotation.is_identity() {
                    body_pose.rotation
                } else if body_pose.rotation.is_identity() {
                    bone_pose.rotation
                } else {
                    body_pose.rotation.mul(bone_pose.rotation)
                };
                if self.test_stale_transform {
                    // Planted failing control (`RIG-1`): stale evaluation (`Time::ZERO`) plus a
                    // deterministic bone tilt so stale transforms visibly diverge across the
                    // viewport even when bodies are otherwise at rest.
                    world_rot = world_rot.mul(cav_core::Quat::from_axis_turns(Vec3::Y, 0.05));
                }
                // Subtract `origin` (camera target) in `f64` before casting to `f32` (`REBUILD §3.4`).
                let pos = (world_pos - origin).to_f32();
                let bone_h_above_root = (world_pos.z - body_pose.position.z).clamp(0.0, ROOT_H_MAX_M);
                let h_q = ((bone_h_above_root / ROOT_H_MAX_M) * f64::from(ROOT_H_QUANT_MAX)).round() as u32;
                let root_bits = (h_q & ROOT_H_QUANT_MAX) << ROOT_H_SHIFT;
                self.scratch_instance_mesh_ids.push(mesh_id);
                self.scratch_instances.push(RigInstance {
                    pos,
                    mesh_and_flags: (mesh_id & MESH_ID_MASK) | root_bits | base_flags,
                    rot: [world_rot.x as f32, world_rot.y as f32, world_rot.z as f32, world_rot.w as f32],
                });
                self.scratch_raw_meta.push((world_pos, n));
            }
        }
        Ok((bone_hits, total_quads, lod_counts))
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn prepare_frame_buffers(
        &mut self,
        scene: &SceneSpec,
        time: Time,
        origin: Vec3,
        highlight: Option<Target>,
        style: DrawStyle,
        hidden: &[String],
        lod_view: Option<RigLodView>,
        build_budget_ms: Option<f64>,
    ) -> Result<bool, String> {
        self.pending_builds = false;
        let filled = !matches!(style, DrawStyle::Wireframe);
        if !filled || !scene.bodies.iter().any(|b| b.rig.is_some()) {
            self.stats.last_frame_instances = 0;
            self.stats.last_frame_batches = 0;
            self.stats.last_frame_quads_drawn = 0;
            self.stats.last_instance_bytes = 0;
            self.stats.last_frame_quad_refs_bytes = 0;
            self.stats.last_frame_lods = [0; 3];
            return Ok(false);
        }

        self.frame_seq = self.frame_seq.wrapping_add(1).max(1);
        let paper = style == DrawStyle::Paper;
        let eval_time = if self.test_stale_transform { Time::ZERO } else { time };
        let any_live = scene.bodies.iter().any(|b| b.motion.as_live().is_some());

        let (materials_hash, cached_poses, scene_matched) = match self.cached_poses.take() {
            Some(mut c) => {
                let mat_hash = if c.materials == scene.materials {
                    c.materials_hash
                } else {
                    let h = hash_materials(&scene.materials);
                    c.materials = scene.materials.clone();
                    c.materials_hash = h;
                    h
                };
                if c.matches(scene, mat_hash, any_live) {
                    (mat_hash, c, true)
                } else {
                    (mat_hash, CachedPoses::from_scene(scene, mat_hash, any_live), false)
                }
            }
            None => {
                let mat_hash = hash_materials(&scene.materials);
                (mat_hash, CachedPoses::from_scene(scene, mat_hash, any_live), false)
            }
        };
        if !scene_matched {
            self.lod_history.clear();
        }
        self.resolve_body_lods(scene, eval_time, hidden, &cached_poses, lod_view);

        if scene_matched
            && !any_live
            && let Some(cf) = &self.cached_frame
            && cf.time == time
            && cf.eval_time == eval_time
            && cf.test_stale_transform == self.test_stale_transform
            && cf.paper == paper
            && cf.unculled == self.test_unculled_coplanar
            && cf.slot_generation == self.slot_generation
            && cf.materials_hash == materials_hash
            && cf.hidden.as_slice() == hidden
            && cf.body_lods == self.scratch_body_lods
        {
            self.cached_poses = Some(cached_poses);
            if cf.sorted_bones.is_empty() {
                self.stats.last_frame_instances = 0;
                self.stats.last_frame_batches = 0;
                self.stats.last_frame_quads_drawn = 0;
                self.stats.last_instance_bytes = 0;
                self.stats.last_frame_quad_refs_bytes = 0;
                self.stats.last_frame_lods = cf.lod_counts;
                return Ok(false);
            }
            let seq = self.frame_seq;
            for &mesh_id in &cf.active_mesh_ids {
                if let Some(slot) = self.slots[mesh_id as usize].as_mut() {
                    slot.last_used = seq;
                }
            }
            self.scratch_batches.clear();
            self.scratch_batches.extend_from_slice(&cf.batches);
            self.scratch_instance_mesh_ids.clear();
            self.scratch_instance_mesh_ids.extend_from_slice(&cf.instance_mesh_ids);
            let total_insts = cf.sorted_bones.len();
            self.scratch_instances.resize(total_insts, RigInstance::zeroed());
            let selected_body = match highlight {
                Some(Target::Body(idx)) if idx >= 1 => Some(idx - 1),
                _ => None,
            };
            for (dst, src) in self.scratch_instances.iter_mut().zip(&cf.sorted_bones) {
                let pos = (src.world_pos - origin).to_f32();
                let sel = if selected_body == Some(src.body_index) { FLAG_SELECTED } else { 0 };
                *dst = RigInstance { pos, mesh_and_flags: src.base_mesh_flags | sel, rot: src.rot };
            }
            let instance_bytes = (total_insts * size_of::<RigInstance>()) as u64;
            self.stats.mesh_hits += cf.mesh_hits_per_frame;
            self.stats.compiled_rig_hits += cf.compiled_hits_per_frame;
            self.stats.last_frame_instances = total_insts;
            self.stats.last_frame_batches = self.scratch_batches.len();
            self.stats.last_frame_quads_drawn = cf.total_quads;
            self.stats.last_instance_bytes = instance_bytes;
            self.stats.last_frame_quad_refs_bytes = 0;
            self.stats.last_frame_lods = cf.lod_counts;
            return Ok(true);
        }

        self.cached_frame = None;
        self.scratch_instances.clear();
        self.scratch_instance_mesh_ids.clear();
        self.scratch_raw_meta.clear();
        self.scratch_batches.clear();
        self.frame_poses_cache.clear();

        let mut bone_mesh_ids = std::mem::take(&mut self.scratch_bone_mesh_ids);
        let build_start = web_time::Instant::now();
        let loop_res = self.collect_rig_instances(
            scene,
            eval_time,
            time,
            origin,
            highlight,
            paper,
            hidden,
            materials_hash,
            &cached_poses,
            &mut bone_mesh_ids,
            lod_view.is_some(),
            build_start,
            build_budget_ms,
        );
        self.scratch_bone_mesh_ids = bone_mesh_ids;
        self.cached_poses = Some(cached_poses);
        let (bone_hits, total_quads, lod_counts) = loop_res?;

        if self.scratch_instances.is_empty() || total_quads == 0 {
            if !any_live && !self.pending_builds {
                self.cached_frame = Some(CachedRigFrame {
                    time,
                    eval_time,
                    test_stale_transform: self.test_stale_transform,
                    paper,
                    unculled: self.test_unculled_coplanar,
                    slot_generation: self.slot_generation,
                    materials_hash,
                    hidden: hidden.to_vec(),
                    body_lods: self.scratch_body_lods.clone(),
                    lod_counts,
                    sorted_bones: Vec::new(),
                    instance_mesh_ids: Vec::new(),
                    batches: Vec::new(),
                    active_mesh_ids: Vec::new(),
                    mesh_hits_per_frame: bone_hits,
                    compiled_hits_per_frame: self.frame_poses_cache.len() as u64,
                    total_quads: 0,
                });
            }
            self.stats.last_frame_instances = 0;
            self.stats.last_frame_batches = 0;
            self.stats.last_frame_quads_drawn = 0;
            self.stats.last_instance_bytes = 0;
            self.stats.last_frame_quad_refs_bytes = 0;
            self.stats.last_frame_lods = lod_counts;
            return Ok(false);
        }

        let total_insts = self.scratch_instances.len();
        let total_verts = total_quads
            .checked_mul(4)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("rig batch vertex count overflow: {total_quads} quads"))?;
        self.scratch_batches.push(RigDrawBatch {
            first_instance: 0,
            instance_count: 1,
            vertex_count: total_verts,
        });

        let mut active_mesh_ids: Vec<u32> = self.scratch_instance_mesh_ids.clone();
        active_mesh_ids.sort_unstable();
        active_mesh_ids.dedup();

        if !any_live && !self.pending_builds {
            let sorted_bones = self
                .scratch_instances
                .iter()
                .zip(&self.scratch_raw_meta)
                .map(|(&inst, &(world_pos, body_index))| CachedRigBone {
                    world_pos,
                    rot: inst.rot,
                    base_mesh_flags: inst.mesh_and_flags & !FLAG_SELECTED,
                    body_index,
                })
                .collect();
            self.cached_frame = Some(CachedRigFrame {
                time,
                eval_time,
                test_stale_transform: self.test_stale_transform,
                paper,
                unculled: self.test_unculled_coplanar,
                slot_generation: self.slot_generation,
                materials_hash,
                hidden: hidden.to_vec(),
                body_lods: self.scratch_body_lods.clone(),
                lod_counts,
                sorted_bones,
                instance_mesh_ids: self.scratch_instance_mesh_ids.clone(),
                batches: self.scratch_batches.clone(),
                active_mesh_ids,
                mesh_hits_per_frame: bone_hits,
                compiled_hits_per_frame: self.frame_poses_cache.len() as u64,
                total_quads,
            });
        }

        let instance_bytes = (total_insts * size_of::<RigInstance>()) as u64;
        self.stats.last_frame_instances = total_insts;
        self.stats.last_frame_batches = self.scratch_batches.len();
        self.stats.last_frame_quads_drawn = total_quads;
        self.stats.last_instance_bytes = instance_bytes;
        self.stats.last_frame_lods = lod_counts;

        Ok(true)
    }

    /// Ensures GPU buffers are allocated/sized and uploads dirty bone meshes, cached `quad_refs`,
    /// and this frame's [`RigInstance`] payload. Returns `None` without allocating if there are no
    /// visible filled rigged bodies.
    pub(crate) fn prepare(
        &mut self,
        gpu: &Gpu,
        pipelines: &RigPipelines,
        scene: &SceneSpec,
        view: RigViewParams<'_>,
    ) -> Result<Option<RigDraw<'_>>, String> {
        let lod_view = view.allow_lod.then_some(RigLodView {
            pane_id: view.pane_id,
            eye_world: view.eye_world,
            focal_px: view.focal_px,
            ortho: view.ortho,
        });
        let build_budget_ms = (!view.complete).then_some(INTERACTIVE_RIG_BUILD_BUDGET_MS);
        if !self.prepare_frame_buffers(
            scene,
            view.time,
            view.origin,
            view.highlight,
            view.style,
            view.hidden,
            lod_view,
            build_budget_ms,
        )? {
            return Ok(None);
        }

        let mut bytes_uploaded = 0u64;
        let total_quads = self.stats.last_frame_quads_drawn as u32;
        let needed_instances = (self.scratch_instances.len() as u32).max(INITIAL_RIG_INSTANCES);
        let needed_meshes = (self.slots.len() as u32).max(INITIAL_RIG_MESHES);
        let limits = gpu.device.limits();
        let max_binding_bytes = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);

        if self.buffers.is_none() {
            let quads_cap = self.quad_capacity;
            let meshes_cap = needed_meshes.next_power_of_two();
            let instances_cap = needed_instances.next_power_of_two();
            let quad_refs_cap = quad_refs_capacity_for_limit(total_quads, 0, max_binding_bytes)?
                .expect("initial quad_refs allocation must return a non-zero capacity");
            let quads = tracked::buffer(
                gpu,
                GpuMemoryKind::ChunkMeshes,
                "rig quads",
                u64::from(quads_cap) * size_of::<GpuRigQuad>() as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let meshes = tracked::buffer(
                gpu,
                GpuMemoryKind::ChunkMeshes,
                "rig meshes",
                u64::from(meshes_cap) * size_of::<GpuRigMesh>() as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let instances = tracked::buffer(
                gpu,
                GpuMemoryKind::Other,
                "rig instances",
                u64::from(instances_cap) * size_of::<RigInstance>() as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let quad_refs = tracked::buffer(
                gpu,
                GpuMemoryKind::ChunkMeshes,
                "rig quad refs",
                u64::from(quad_refs_cap) * size_of::<[u32; 2]>() as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let wind = tracked::buffer(
                gpu,
                GpuMemoryKind::Globals,
                "rig wind",
                size_of::<GpuRigWind>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let bind_group = create_rig_bind_group(
                gpu,
                &pipelines.bind_group_layout,
                &quads,
                &meshes,
                &wind,
                &instances,
                &quad_refs,
            );
            self.stats.quad_allocs += 1;
            self.stats.mesh_allocs += 1;
            self.stats.instance_allocs += 1;
            self.stats.quad_refs_allocs += 1;
            self.stats.quad_refs_capacity = quad_refs_cap;
            self.dirty_all_quads = true;
            self.meshes_dirty = true;
            self.quad_refs_dirty = true;
            self.buffers = Some(RigGpuBuffers {
                quads,
                quads_capacity: quads_cap,
                meshes,
                meshes_capacity: meshes_cap,
                instances,
                instances_capacity: instances_cap,
                quad_refs,
                quad_refs_capacity: quad_refs_cap,
                wind,
                bind_group,
                uploaded_instances: Vec::new(),
                last_wind: None,
            });
        }

        {
            let bufs = self.buffers.as_mut().expect("allocated above");
            let mut bind_group_dirty = false;
            if bufs.quads_capacity < self.quad_capacity {
                bufs.quads = tracked::buffer(
                    gpu,
                    GpuMemoryKind::ChunkMeshes,
                    "rig quads",
                    u64::from(self.quad_capacity) * size_of::<GpuRigQuad>() as u64,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                );
                bufs.quads_capacity = self.quad_capacity;
                self.stats.quad_allocs += 1;
                self.dirty_all_quads = true;
                bind_group_dirty = true;
            }
            if bufs.meshes_capacity < needed_meshes {
                let new_cap = needed_meshes.next_power_of_two();
                bufs.meshes = tracked::buffer(
                    gpu,
                    GpuMemoryKind::ChunkMeshes,
                    "rig meshes",
                    u64::from(new_cap) * size_of::<GpuRigMesh>() as u64,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                );
                bufs.meshes_capacity = new_cap;
                self.stats.mesh_allocs += 1;
                self.meshes_dirty = true;
                bind_group_dirty = true;
            }
            if bufs.instances_capacity < needed_instances {
                let new_cap = needed_instances.next_power_of_two();
                bufs.instances = tracked::buffer(
                    gpu,
                    GpuMemoryKind::Other,
                    "rig instances",
                    u64::from(new_cap) * size_of::<RigInstance>() as u64,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                );
                bufs.instances_capacity = new_cap;
                bufs.uploaded_instances.clear();
                self.stats.instance_allocs += 1;
                bind_group_dirty = true;
            }
            if let Some(new_cap) =
                quad_refs_capacity_for_limit(total_quads, bufs.quad_refs_capacity, max_binding_bytes)?
            {
                bufs.quad_refs = tracked::buffer(
                    gpu,
                    GpuMemoryKind::ChunkMeshes,
                    "rig quad refs",
                    u64::from(new_cap) * size_of::<[u32; 2]>() as u64,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                );
                bufs.quad_refs_capacity = new_cap;
                self.stats.quad_refs_allocs += 1;
                self.stats.quad_refs_capacity = new_cap;
                self.quad_refs_dirty = true;
                bind_group_dirty = true;
            }
            if bind_group_dirty {
                bufs.bind_group = create_rig_bind_group(
                    gpu,
                    &pipelines.bind_group_layout,
                    &bufs.quads,
                    &bufs.meshes,
                    &bufs.wind,
                    &bufs.instances,
                    &bufs.quad_refs,
                );
            }
        }

        {
            let bufs = self.buffers.as_ref().expect("allocated above");
            // Upload dirty quads into the quad arena buffer.
            self.scratch_staging_quads.clear();
            if self.dirty_all_quads {
                for slot in self.slots.iter().flatten() {
                    if slot.quad_count == 0 {
                        continue;
                    }
                    pack_mesh_quads(&slot.mesh, &mut self.scratch_staging_quads);
                    let byte_off = u64::from(slot.block.0) * size_of::<GpuRigQuad>() as u64;
                    let data = bytemuck::cast_slice(&self.scratch_staging_quads);
                    tracked::write_buffer(gpu, &bufs.quads, byte_off, data);
                    bytes_uploaded += data.len() as u64;
                }
                self.dirty_all_quads = false;
                self.dirty_mesh_ids.clear();
            } else if !self.dirty_mesh_ids.is_empty() {
                for id in self.dirty_mesh_ids.drain(..) {
                    let Some(slot) = self.slots.get(id as usize).and_then(Option::as_ref) else {
                        continue;
                    };
                    if slot.quad_count == 0 {
                        continue;
                    }
                    pack_mesh_quads(&slot.mesh, &mut self.scratch_staging_quads);
                    let byte_off = u64::from(slot.block.0) * size_of::<GpuRigQuad>() as u64;
                    let data = bytemuck::cast_slice(&self.scratch_staging_quads);
                    tracked::write_buffer(gpu, &bufs.quads, byte_off, data);
                    bytes_uploaded += data.len() as u64;
                }
            }

            if self.meshes_dirty && !self.slots.is_empty() {
                let zeroed = GpuRigMesh::zeroed();
                self.scratch_mesh_table.clear();
                self.scratch_mesh_table
                    .extend(self.slots.iter().map(|s| s.as_ref().map_or(zeroed, |slot| slot.gpu_desc)));
                let data = bytemuck::cast_slice(&self.scratch_mesh_table);
                tracked::write_buffer(gpu, &bufs.meshes, 0, data);
                bytes_uploaded += data.len() as u64;
                self.meshes_dirty = false;
            }
        }

        let dirty_quad_refs_start = self.build_quad_refs_dirty_range(total_quads);
        let bufs = self.buffers.as_mut().expect("allocated above");
        if let Some(prefix_quads) = dirty_quad_refs_start {
            let slice = &self.scratch_quad_refs[prefix_quads..];
            if !slice.is_empty() {
                let ref_bytes = bytemuck::cast_slice(slice);
                let byte_off = (prefix_quads as u64) * size_of::<[u32; 2]>() as u64;
                tracked::write_buffer(gpu, &bufs.quad_refs, byte_off, ref_bytes);
                bytes_uploaded += ref_bytes.len() as u64;
                self.stats.quad_ref_uploads += 1;
                self.stats.last_frame_quad_refs_bytes = ref_bytes.len() as u64;
            } else {
                self.stats.last_frame_quad_refs_bytes = 0;
            }
        } else {
            self.stats.last_frame_quad_refs_bytes = 0;
        }

        if bufs.uploaded_instances.as_slice() != self.scratch_instances.as_slice() {
            let inst_bytes = bytemuck::cast_slice(&self.scratch_instances);
            tracked::write_buffer(gpu, &bufs.instances, 0, inst_bytes);
            bytes_uploaded += inst_bytes.len() as u64;
            bufs.uploaded_instances.clear();
            bufs.uploaded_instances.extend_from_slice(&self.scratch_instances);
        }

        let lit_f = if view.style == DrawStyle::Shaded { 1.0 } else { 0.0 };
        let rig_wind = GpuRigWind {
            view_proj: view.view_proj,
            eye_lit: [view.eye_rel[0], view.eye_rel[1], view.eye_rel[2], lit_f],
            wind0: view.wind.wind0,
            wind1: view.wind.wind1,
            wind2: view.wind.wind2,
            rule0: view.sway_rule.row0,
            rule1: view.sway_rule.row1,
            daylight: view.daylight,
            forward_ortho: view.forward_ortho,
            origin_mod: [
                view.origin.x.rem_euclid(crate::sway::WIND_WRAP_M) as f32,
                view.origin.y.rem_euclid(crate::sway::WIND_WRAP_M) as f32,
                view.origin.z as f32,
                if view.voxel_colour { 1.0 } else { 0.0 },
            ],
            look: [
                view.ao_strength,
                if view.emitter_light { 1.0 } else { 0.0 },
                view.pre_exposure,
                // Pack into `[1.0, 2.0)` normal `f32` bits so subnormal FTZ cannot zero `look.w`.
                f32::from_bits(0x3F80_0000 | (total_quads & 0x007F_FFFF)),
            ],
        };
        if bufs.last_wind != Some(rig_wind) {
            let wind_bytes = bytemuck::bytes_of(&rig_wind);
            tracked::write_buffer(gpu, &bufs.wind, 0, wind_bytes);
            bytes_uploaded += wind_bytes.len() as u64;
            bufs.last_wind = Some(rig_wind);
        }

        let bufs = self.buffers.as_ref().expect("present");
        Ok(Some(RigDraw {
            bind_group: &bufs.bind_group,
            quad_count: total_quads,
            batches: &self.scratch_batches,
            unculled: self.test_unculled_coplanar,
            bytes_uploaded,
        }))
    }
    #[cfg(test)]
    fn build_quad_refs_if_dirty(&mut self, total_quads: u32) -> bool {
        self.build_quad_refs_dirty_range(total_quads).is_some()
    }

    fn build_quad_refs_dirty_range(&mut self, total_quads: u32) -> Option<usize> {
        let full_rebuild = self.quad_refs_dirty || self.uploaded_quad_refs_gen != self.slot_generation;
        let (first_diff, prefix_quads) = if full_rebuild {
            (0usize, 0usize)
        } else {
            let common = self
                .uploaded_quad_refs_mesh_ids
                .iter()
                .zip(&self.scratch_instance_mesh_ids)
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| {
                    self.uploaded_quad_refs_mesh_ids.len().min(self.scratch_instance_mesh_ids.len())
                });
            if common == self.uploaded_quad_refs_mesh_ids.len()
                && common == self.scratch_instance_mesh_ids.len()
            {
                return None;
            }
            let prefix_q: usize = self.scratch_instance_mesh_ids[..common]
                .iter()
                .filter_map(|&id| self.slots.get(id as usize).and_then(Option::as_ref))
                .map(|s| s.quad_count as usize)
                .sum();
            if self.scratch_quad_refs.len() < prefix_q { (0, 0) } else { (common, prefix_q) }
        };
        self.scratch_quad_refs.truncate(prefix_quads);
        let remaining = (total_quads as usize).saturating_sub(prefix_quads);
        self.scratch_quad_refs.reserve(remaining);
        for (offset, &mesh_id) in self.scratch_instance_mesh_ids[first_diff..].iter().enumerate() {
            let inst_idx = first_diff + offset;
            let Some(slot) = &self.slots[mesh_id as usize] else {
                continue;
            };
            let base_q = slot.block.0;
            for q in 0..slot.quad_count {
                self.scratch_quad_refs.push([base_q + q, inst_idx as u32]);
            }
        }
        self.quad_refs_dirty = false;
        self.uploaded_quad_refs_gen = self.slot_generation;
        self.uploaded_quad_refs_mesh_ids.clear();
        self.uploaded_quad_refs_mesh_ids.extend_from_slice(&self.scratch_instance_mesh_ids);
        Some(prefix_quads)
    }
}

/// Computes a bounded `rig_quad_refs` storage capacity (in `[u32; 2]` entries) that never
/// exceeds `max_storage_binding_bytes`, returning `Ok(None)` if `current_cap` already suffices.
fn quad_refs_capacity_for_limit(
    total_quads: u32,
    current_cap: u32,
    max_storage_binding_bytes: u64,
) -> Result<Option<u32>, String> {
    let entry_bytes = size_of::<[u32; 2]>() as u64;
    let max_binding_refs = (max_storage_binding_bytes / entry_bytes).min(u64::from(u32::MAX)) as u32;
    if total_quads > max_binding_refs {
        return Err(format!(
            "rig_quad_refs exceeds WebGPU storage buffer binding limit: {total_quads} quads ({} B) > {max_storage_binding_bytes} B",
            u64::from(total_quads) * entry_bytes
        ));
    }
    if current_cap >= total_quads && current_cap > 0 {
        return Ok(None);
    }
    let min_needed = total_quads.max(INITIAL_RIG_QUADS).min(max_binding_refs);
    let capped = min_needed.checked_next_power_of_two().unwrap_or(max_binding_refs).min(max_binding_refs);
    Ok(Some(capped.max(total_quads)))
}

/// Converts a [`BodyLocalMesh`] into packed [`GpuRigQuad`] records for the shader & CPU tests.
pub(crate) fn pack_mesh_quads(mesh: &BodyLocalMesh, out: &mut Vec<GpuRigQuad>) {
    out.clear();
    out.reserve(mesh.quads.len());
    for q in &mesh.quads {
        out.push(GpuRigQuad {
            coords: [
                u32::from(q.plane) | (u32::from(q.u0) << 16),
                u32::from(q.u1) | (u32::from(q.v0) << 16),
                u32::from(q.v1) | (u32::from(q.face) << 16),
                u32::from(q.sway) | (u32::from(q.ao) << 8),
            ],
            colour: q.colour,
        });
    }
}

/// Issues the single unified batched draw call for all active rig quads cleanly into `pass`
/// (`world_groups` = `[light_volume (@group(1)), aerial (@group(2)), sun_and_cloud_shadows (@group(3))]`).
pub(crate) fn draw_rig_batches<'a>(
    pipelines: &'a RigPipelines,
    hdr_rig: Option<&'a wgpu::RenderPipeline>,
    world_groups: [&'a wgpu::BindGroup; 3],
    pass: &mut wgpu::RenderPass<'a>,
    rig: &'a RigDraw<'a>,
    xray: bool,
) {
    if rig.quad_count == 0 {
        return;
    }
    let pipe = if rig.unculled {
        &pipelines.unculled
    } else if let Some(h) = hdr_rig {
        h
    } else if xray {
        &pipelines.xray
    } else {
        &pipelines.opaque
    };
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, rig.bind_group, &[]);
    pass.set_bind_group(1, world_groups[0], &[]);
    pass.set_bind_group(2, world_groups[1], &[]);
    pass.set_bind_group(3, world_groups[2], &[]);
    pass.set_index_buffer(pipelines.quad_cluster_indices.slice(..), wgpu::IndexFormat::Uint16);
    if rig.quad_count <= 64 {
        pass.draw_indexed(0..(rig.quad_count * 6), 0, 0..1);
    } else {
        pass.draw_indexed(0..384, 0, 0..rig.quad_count.div_ceil(64));
    }
}

fn create_rig_bind_group(
    gpu: &Gpu,
    layout: &wgpu::BindGroupLayout,
    quads: &TrackedBuffer,
    meshes: &TrackedBuffer,
    wind: &TrackedBuffer,
    instances: &TrackedBuffer,
    quad_refs: &TrackedBuffer,
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rig"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: quads.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: meshes.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wind.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: instances.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: quad_refs.as_entire_binding() },
        ],
    })
}

/// Helper for CPU unit & integration tests (constructing a 200-tree 4-species scene and
/// inspecting [`RigGpu::prepare_cpu`] without requiring a GPU adapter).
#[doc(hidden)]
pub mod test_support {
    use super::{CpuPreparedRigFrame, RigGpu, RigGpuStats};
    use cav_core::Vec3;
    use cav_core::time::Time;
    use cav_sim::rig::TreeRigSpec;
    use cav_sim::{BodySpec, DrawStyle, Motion, Orientation, SceneSpec, Target};

    /// Wraps [`RigGpu`] for headless CPU tests of cache sharing, buddy arena reclamation, and
    /// bit-identical `RigInstance` transform generation.
    #[derive(Default)]
    pub struct CpuRigHarness(RigGpu);

    impl CpuRigHarness {
        /// Creates a fresh harness.
        #[must_use]
        pub fn new() -> Self {
            Self(RigGpu::new())
        }

        /// Prepares a frame on the CPU using the exact same mesh-cache, buddy `QuadArena`, and
        /// transform pipeline as [`crate::Renderer`].
        ///
        /// # Errors
        /// Propagates any invalid bone shape/material errors from `RigSpec`.
        pub fn prepare(
            &mut self,
            scene: &SceneSpec,
            time: Time,
            origin: Vec3,
            highlight: Option<Target>,
            style: DrawStyle,
        ) -> Result<Option<CpuPreparedRigFrame>, String> {
            self.0.prepare_cpu(scene, time, origin, highlight, style, &[])
        }

        /// Prepares a frame on the CPU with an optional frame build budget (ms).
        ///
        /// # Errors
        /// Propagates any invalid bone shape/material errors from `RigSpec`.
        pub fn prepare_budgeted(
            &mut self,
            scene: &SceneSpec,
            time: Time,
            origin: Vec3,
            highlight: Option<Target>,
            style: DrawStyle,
            budget_ms: Option<f64>,
        ) -> Result<Option<CpuPreparedRigFrame>, String> {
            self.0.prepare_cpu_with_budget(scene, time, origin, highlight, style, &[], None, budget_ms)
        }

        /// Whether the previous prepare left uncached bone meshes for subsequent frames.
        #[must_use]
        pub const fn has_pending_builds(&self) -> bool {
            self.0.has_pending_builds()
        }

        /// Returns current [`RigGpuStats`].
        #[must_use]
        pub fn stats(&self) -> RigGpuStats {
            self.0.stats()
        }

        /// Toggles the planted stale-transform fault control.
        pub fn set_stale_transform(&mut self, stale: bool) {
            self.0.test_stale_transform = stale;
        }

        /// Verifies that every active bone mesh quad has linear colours matching at least one of
        /// the resolved material sRGB colours (`scenes/materials.ron`).
        #[must_use]
        pub fn all_resident_quad_colours(&self) -> Vec<[f32; 4]> {
            let mut out = Vec::new();
            for slot in self.0.slots.iter().flatten() {
                for q in &slot.mesh.quads {
                    if !out.contains(&q.colour) {
                        out.push(q.colour);
                    }
                }
            }
            out
        }

        /// Exercises buddy reclamation by inserting `count` synthetic quad allocations into the
        /// internal `QuadArena` and giving them all back, returning `(peak_top, restored_top)`.
        #[must_use]
        pub fn churn_quad_arena_roundtrip(&mut self, count: u32, quads_each: u32) -> (u32, u32) {
            let mut blocks = Vec::with_capacity(count as usize);
            for _ in 0..count {
                if let Some(b) = self.0.arena.take(quads_each, super::MAX_RIG_QUADS) {
                    blocks.push(b);
                }
            }
            let peak = self.0.arena.top;
            for b in blocks {
                self.0.arena.give(b);
            }
            (peak, self.0.arena.top)
        }
    }

    /// Builds a `200`-tree town scene (`dev::town()` + `200` multi-part broadleaf oaks over `4`
    /// distinct species), attaching all per-part materials (`scenes/materials.ron` + derived trees)
    /// and optionally disabling `Gait::Sway` (`scale = 0.0` or `Gait::Still`).
    ///
    /// # Errors
    /// Propagates any generator error from [`TreeRigSpec::generate`].
    pub fn build_tree_town(
        tree_count: usize,
        sway_scale: Option<f64>,
        yaw_step_deg: f64,
    ) -> Result<(SceneSpec, usize), String> {
        let mut scene = cav_sim::dev::town();
        let specs = [
            {
                let mut s = TreeRigSpec::from_library_tree();
                s.pitch_m = 0.20;
                s.near_radius_m = 30.0;
                s
            },
            {
                let mut s = TreeRigSpec::sway_oak();
                s.pitch_m = 0.25;
                s.stem_height_m = 6.5;
                s.branch_out_m = 2.6;
                s.near_radius_m = 0.0;
                s
            },
            {
                let mut s = TreeRigSpec::sway_oak();
                s.pitch_m = 0.25;
                s.stem_height_m = 8.0;
                s.branch_count = 8;
                s.foliage_mass_kg = 44.0;
                s.near_radius_m = 30.0;
                s
            },
            {
                let mut s = TreeRigSpec::from_library_tree();
                s.pitch_m = 0.25;
                s.stem_height_m = 7.5;
                s.branch_rise_m = 2.2;
                s.near_radius_m = 30.0;
                s
            },
        ];

        let mut generated = Vec::with_capacity(specs.len());
        let mut expected_species_bones = 0usize;
        let near_ref = [[0.0, 0.0, 0.0]];
        for (sp_idx, mut sp) in specs.into_iter().enumerate() {
            if let Some(scale) = sway_scale {
                if let Some(wind) = sp.wind.as_mut() {
                    wind.u_star = if scale == 0.0 { 0.0 } else { 1.15 };
                    wind.seed = 2026 + sp_idx as u64;
                }
            } else {
                sp.wind = None;
            }
            let mut built = sp.generate(&scene.materials, &near_ref)?;
            if let Some(scale) = sway_scale
                && let cav_sim::Gait::Sway(sway) = &mut built.rig.gait
            {
                sway.scale = scale;
            }
            for mat in &built.materials {
                if !scene.materials.iter().any(|m| m.label == mat.label) {
                    scene.materials.push(mat.clone());
                }
            }
            expected_species_bones += built.rig.bones.len();
            let mass = built.rig.mass(&scene.materials)?;
            generated.push((built.rig, mass));
        }

        let cols = 20usize;
        for i in 0..tree_count {
            let sp = i % generated.len();
            let (rig, mass) = &generated[sp];
            let row = i / cols;
            let col = i % cols;
            let x = -76.0 + (col as f64) * 8.0;
            let y = 18.0 + (row as f64) * 8.0;
            let mut body =
                BodySpec::moving(&format!("oak-{i:03}"), *mass, Motion::Static { position: [x, y, 0.0] });
            body.rig = Some(Box::new(rig.clone()));
            if yaw_step_deg != 0.0 {
                let angle = ((i as f64) * yaw_step_deg) % 360.0;
                body.orientation = Some(Orientation::Fixed { axis: [0.0, 0.0, 1.0], angle });
            }
            scene.bodies.push(body);
        }
        Ok((scene, expected_species_bones))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ao;
    use crate::scene::clear_body_mesh_cache;
    use cav_sim::ShapeSpec;
    use cav_sim::shape::{PartKind, PartMode, PartSpec, ShapeKind};
    use std::collections::HashSet;

    #[test]
    fn rig_batch_collapses_alpine_valley_trees_to_single_draw_with_exact_transforms() {
        clear_body_mesh_cache();
        let scene = cav_sim::load("alpine-valley").expect("load alpine-valley");
        let rigged_bodies = scene.bodies.iter().filter(|b| b.rig.is_some()).count();
        assert!(rigged_bodies >= 20, "expected >= 20 rigged bodies in alpine-valley, got {rigged_bodies}");

        let mut gpu_state = RigGpu::new();
        let frame_a = gpu_state
            .prepare_cpu(&scene, Time::from_seconds(1.5), Vec3::ZERO, None, DrawStyle::Shaded, &[])
            .expect("prepare_cpu t=1.5")
            .expect("rigged frame");
        assert!(
            gpu_state.build_quad_refs_if_dirty(frame_a.total_quads_drawn as u32),
            "first frame must populate quad_refs"
        );
        let stats_a = gpu_state.stats();
        assert_eq!(stats_a.last_frame_batches, 1, "expected 1 batched draw call");
        assert_eq!(frame_a.batches.len(), 1, "expected 1 RigDrawBatch");
        assert!(
            stats_a.unique_meshes > 20,
            "expected > 20 unique bone meshes, got {}",
            stats_a.unique_meshes
        );
        assert!(
            frame_a.instances.len() > 200,
            "expected > 200 bone instances, got {}",
            frame_a.instances.len()
        );
        assert_eq!(
            gpu_state.scratch_quad_refs.len() as u64,
            frame_a.total_quads_drawn,
            "quad_refs must index every quad once"
        );
        assert_eq!(frame_a.batches[0].vertex_count, (frame_a.total_quads_drawn * 4) as u32);

        // Verify every `quad_refs[q]` `[quad_idx, inst_idx]` targets the exact resident slot of
        // `frame_a.instances[inst_idx]`'s `mesh_id`.
        let mut cursor = 0usize;
        let mut covered_meshes = HashSet::new();
        for (inst_idx, inst) in frame_a.instances.iter().enumerate() {
            let mesh_id = inst.mesh_and_flags & 0xffff;
            covered_meshes.insert(mesh_id);
            let slot = gpu_state.slots[mesh_id as usize].as_ref().expect("active slot");
            let base = slot.block.0;
            for q in 0..slot.quad_count {
                let r = gpu_state.scratch_quad_refs[cursor];
                assert_eq!(r[0], base + q, "quad index mismatch at inst={inst_idx} q={q}");
                assert_eq!(r[1], inst_idx as u32, "instance index mismatch at inst={inst_idx} q={q}");
                cursor += 1;
            }
        }
        assert_eq!(cursor, gpu_state.scratch_quad_refs.len());
        assert_eq!(covered_meshes.len(), stats_a.unique_meshes);

        // Verify per-frame sway alters bone transforms while holding batch count at 1 and caching quad_refs.
        let frame_b = gpu_state
            .prepare_cpu(&scene, Time::from_seconds(2.25), Vec3::ZERO, None, DrawStyle::Shaded, &[])
            .expect("prepare_cpu t=2.25")
            .expect("rigged frame");
        assert!(
            !gpu_state.build_quad_refs_if_dirty(frame_b.total_quads_drawn as u32),
            "steady-state swaying frame must reuse cached quad_refs with 0 topology rebuilds"
        );
        assert_eq!(gpu_state.stats().last_frame_batches, 1);
        assert_eq!(frame_a.instances.len(), frame_b.instances.len());
        let moved = frame_a
            .instances
            .iter()
            .zip(&frame_b.instances)
            .filter(|(a, b)| a.pos != b.pos || a.rot != b.rot)
            .count();
        assert!(moved > 0, "wind sway at t=1.5 vs t=2.25 must update swaying tree transforms");
    }

    #[test]
    fn rig_quad_4_corner_ao_matches_world_ao_mesh_reference() {
        clear_body_mesh_cache();
        // Composite stepped solid (floor slab + off-centre pillar): exercises open flat faces (AO 0),
        // convex corners (AO 0), side-occluded floor cells (AO 1), and concave inner corners (AO 2/3).
        let mats = vec![MaterialSpec::plain("stone", 2500.0, "#888888")];
        let shape = ShapeSpec {
            kind: ShapeKind::Cuboid { size: [2.5, 2.5, 0.5] },
            pitch: 0.25,
            supersample: 2,
            material: Some("stone".into()),
            parts: vec![PartSpec {
                mode: PartMode::Add,
                material: Some("stone".into()),
                at: [-0.5, -0.5, 0.75],
                kind: PartKind::Solid { shape: ShapeKind::Cuboid { size: [1.0, 1.0, 1.0] } },
            }],
            representation: cav_sim::Representation::Sampled,
        };
        let tree = shape.tree(500.0, &mats).expect("voxtree");
        let palette = [mats[0].rgb()];
        let sway_palette = [0u8];
        let local_mesh = get_or_build_rig_bone_mesh(&tree, &palette, &sway_palette, [128, 128, 128], 1, 0);
        assert!(!local_mesh.quads.is_empty());

        let mut packed = Vec::new();
        pack_mesh_quads(&local_mesh, &mut packed);

        // Build matching `ChunkCells` at an interior offset (+2 along each axis so negative padding exists).
        let offset = 2i32;
        let min_level = tree.leaves.iter().map(|l| l.level).min().unwrap_or(0);
        let mut min_c = [u32::MAX; 3];
        for leaf in &tree.leaves {
            let [rx, ry, rz] = cav_core::voxel::morton::decode(leaf.key);
            min_c[0] = min_c[0].min(rx >> min_level);
            min_c[1] = min_c[1].min(ry >> min_level);
            min_c[2] = min_c[2].min(rz >> min_level);
        }
        let mut dense = vec![0u8; 32 * 32 * 32];
        for leaf in &tree.leaves {
            let [rx, ry, rz] = cav_core::voxel::morton::decode(leaf.key);
            let lx = ((rx >> min_level) - min_c[0]) as i32;
            let ly = ((ry >> min_level) - min_c[1]) as i32;
            let lz = ((rz >> min_level) - min_c[2]) as i32;
            let span = (1i32) << (leaf.level - min_level);
            for dz in 0..span {
                for dy in 0..span {
                    for dx in 0..span {
                        let cx = lx + dx + offset;
                        let cy = ly + dy + offset;
                        let cz = lz + dz + offset;
                        assert!((1..31).contains(&cx) && (1..31).contains(&cy) && (1..31).contains(&cz));
                        dense[(cx + 32 * cy + 1024 * cz) as usize] = 1;
                    }
                }
            }
        }
        let padded = crate::world::ao_mesh::Padded::new(&crate::world::ao_mesh::cells_of(&dense), [None; 6]);

        let mut any_nonzero_ao = false;
        let mut any_zero_ao = false;
        for q in &packed {
            let plane = (q.coords[0] & 0xffff) as i32;
            let u0 = ((q.coords[0] >> 16) & 0xffff) as i32;
            let u1 = (q.coords[1] & 0xffff) as i32;
            let v0 = ((q.coords[1] >> 16) & 0xffff) as i32;
            let v1 = (q.coords[2] & 0xffff) as i32;
            let face = ((q.coords[2] >> 16) & 0xffff) as usize;
            let ao_byte = ((q.coords[3] >> 8) & 0xff) as u8;
            if ao_byte != 0 {
                any_nonzero_ao = true;
            } else {
                any_zero_ao = true;
            }

            let axis = face / 2;
            let (u_ax, v_ax) = ((axis + 1) % 3, (axis + 2) % 3);
            let width = u1 - u0;
            let height = v1 - v0;
            for j in 0..height {
                for i in 0..width {
                    let mut p = [0i32; 3];
                    p[axis] = plane - i32::from(face % 2 == 1) + offset;
                    p[u_ax] = u0 + i + offset;
                    p[v_ax] = v0 + j + offset;
                    let oracle = ao::corners(padded.face_ao(p, face));
                    for cv in 0..2 {
                        for cu in 0..2 {
                            let u = (i + cu) as f32 / width as f32;
                            let v = (j + cv) as f32 / height as f32;
                            let got = ao::interpolated(ao_byte, u, v);
                            assert!(
                                (got - f32::from(oracle[(cu + 2 * cv) as usize])).abs() <= 1e-5,
                                "RigQuad AO mismatch at face={face} p={p:?} ao_byte={ao_byte:#04x} oracle={oracle:?}"
                            );
                        }
                    }
                }
            }
        }
        assert!(any_nonzero_ao, "stepped floor-pillar joint must produce concave non-zero corner AO");
        assert!(any_zero_ao, "open exterior faces must keep exact zero AO");
    }

    #[test]
    fn rig_render_source_validates_in_naga_with_ao_light_and_shadows() {
        let src = render_source();
        for needle in [
            "@group(1)",
            "@group(2)",
            "@group(3)",
            "rig_ao_corner",
            "rig_light_irradiance_3",
            "sun_shadow_visibility_from_eye",
            "cloud_shadow_visibility",
            "aerial_apply",
        ] {
            assert!(src.contains(needle), "missing `{needle}` in concatenated rig render_source()");
        }
        let module = naga::front::wgsl::parse_str(&src).expect("parse concatenated rig shader");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .expect("validate concatenated rig shader in WebGPU core");
    }

    #[test]
    fn rig_lod_hysteresis_and_alpine_valley_distance_quad_reduction() {
        // Hysteresis transition matrix: L0 -> L1 at < 1.2 px, L1 -> L0 at > 1.5 px; L1 <-> L2 at 0.45 / 0.60 px.
        assert_eq!(select_rig_lod(None, 2.0), RigLod::L0);
        assert_eq!(select_rig_lod(None, 1.2), RigLod::L0);
        assert_eq!(select_rig_lod(None, 0.9), RigLod::L1);
        assert_eq!(select_rig_lod(None, 0.3), RigLod::L2);

        assert_eq!(select_rig_lod(Some(RigLod::L0), 1.25), RigLod::L0);
        assert_eq!(select_rig_lod(Some(RigLod::L0), 1.19), RigLod::L1);
        // Inside hysteresis band [0.45, 1.50] stays L1 cleanly without oscillating back to L0.
        assert_eq!(select_rig_lod(Some(RigLod::L1), 1.20), RigLod::L1);
        assert_eq!(select_rig_lod(Some(RigLod::L1), 1.49), RigLod::L1);
        assert_eq!(select_rig_lod(Some(RigLod::L1), 1.51), RigLod::L0);
        assert_eq!(select_rig_lod(Some(RigLod::L1), 0.44), RigLod::L2);
        // Inside L2 hysteresis band [0.0, 0.60] stays L2 cleanly.
        assert_eq!(select_rig_lod(Some(RigLod::L2), 0.46), RigLod::L2);
        assert_eq!(select_rig_lod(Some(RigLod::L2), 0.59), RigLod::L2);
        assert_eq!(select_rig_lod(Some(RigLod::L2), 0.61), RigLod::L1);

        // Verify non-finite `+inf` and `NaN` fall back safely to full-resolution L0 (not L2),
        // while `<= 0.0` / `-inf` map cleanly to L2.
        for prev in [None, Some(RigLod::L0), Some(RigLod::L1), Some(RigLod::L2)] {
            assert_eq!(select_rig_lod(prev, f64::INFINITY), RigLod::L0);
            assert_eq!(select_rig_lod(prev, f64::NAN), RigLod::L0);
            assert_eq!(select_rig_lod(prev, 0.0), RigLod::L2);
            assert_eq!(select_rig_lod(prev, f64::NEG_INFINITY), RigLod::L2);
        }

        // Real `alpine-valley` distance quad reduction: close-up hero (L0) vs far valley (L1/L2).
        clear_body_mesh_cache();
        let scene = cav_sim::load("alpine-valley").expect("load alpine-valley");
        let mut rig_gpu = RigGpu::new();
        let close_view =
            RigLodView { pane_id: 1, eye_world: Vec3::new(-18.0, 6.0, 6.0), focal_px: 2600.0, ortho: false };
        let close_frame = rig_gpu
            .prepare_cpu_with_lod(
                &scene,
                Time::from_seconds(0.5),
                Vec3::ZERO,
                None,
                DrawStyle::Shaded,
                &[],
                Some(close_view),
            )
            .expect("close prepare")
            .expect("close frame");
        let close_stats = rig_gpu.stats();
        assert!(close_stats.last_frame_lods[0] > 0, "close camera must select L0 trees");

        let far_view = RigLodView {
            pane_id: 2,
            eye_world: Vec3::new(0.0, -450.0, 180.0),
            focal_px: 700.0,
            ortho: false,
        };
        let far_frame = rig_gpu
            .prepare_cpu_with_lod(
                &scene,
                Time::from_seconds(0.5),
                Vec3::ZERO,
                None,
                DrawStyle::Shaded,
                &[],
                Some(far_view),
            )
            .expect("far prepare")
            .expect("far frame");
        let far_stats = rig_gpu.stats();
        assert_eq!(far_stats.last_frame_batches, 1);
        assert!(far_stats.last_frame_lods[1] + far_stats.last_frame_lods[2] > 0, "far camera must use L1/L2");
        assert!(
            far_frame.total_quads_drawn * 2 < close_frame.total_quads_drawn,
            "expected > 2x quad reduction at distance: close={}, far={}",
            close_frame.total_quads_drawn,
            far_frame.total_quads_drawn
        );
    }

    #[test]
    #[ignore = "paired feat-rig-batch-lighting-sway release CPU benchmark"]
    fn bench_alpine_valley_rig_batch_and_lod() {
        clear_body_mesh_cache();
        let scene = cav_sim::load("alpine-valley").expect("load alpine-valley");
        let iters = 60usize;

        // 1. Full L0 baseline comparison (same calls as prepare_cpu).
        let mut gpu_l0 = RigGpu::new();
        let _ = gpu_l0
            .prepare_cpu(&scene, Time::from_seconds(0.0), Vec3::ZERO, None, DrawStyle::Shaded, &[])
            .unwrap()
            .unwrap();
        let l0_stats = gpu_l0.stats();
        let t0 = std::time::Instant::now();
        let mut sink = 0u64;
        for i in 0..iters {
            let f = gpu_l0
                .prepare_cpu(
                    &scene,
                    Time::from_seconds(1.0 + i as f64 * 0.016),
                    Vec3::ZERO,
                    None,
                    DrawStyle::Shaded,
                    &[],
                )
                .unwrap()
                .unwrap();
            sink = sink.wrapping_add(f.total_quads_drawn + (f.instances.len() as u64));
        }
        let l0_prep_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

        // 2. Valley overview view (~240 m back, 1080p 45 deg FOV focal_px = 1304 -> triggers L1 at distance).
        let mut gpu_mid = RigGpu::new();
        let mid_view = Some(RigLodView {
            pane_id: 1,
            eye_world: Vec3::new(-45.0, -240.0, 65.0),
            focal_px: 1304.0,
            ortho: false,
        });
        let _ = gpu_mid
            .prepare_cpu_with_lod(
                &scene,
                Time::from_seconds(0.0),
                Vec3::ZERO,
                None,
                DrawStyle::Shaded,
                &[],
                mid_view,
            )
            .unwrap()
            .unwrap();
        let mid_stats = gpu_mid.stats();
        let t1 = std::time::Instant::now();
        for i in 0..iters {
            let f = gpu_mid
                .prepare_cpu_with_lod(
                    &scene,
                    Time::from_seconds(1.0 + i as f64 * 0.016),
                    Vec3::ZERO,
                    None,
                    DrawStyle::Shaded,
                    &[],
                    mid_view,
                )
                .unwrap()
                .unwrap();
            sink = sink.wrapping_add(f.total_quads_drawn);
        }
        let mid_prep_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

        // 3. Distant panoramic view (`420 m` back, browser 720p/45 deg focal_px = 869 -> L1/L2).
        let mut gpu_far = RigGpu::new();
        let far_view = Some(RigLodView {
            pane_id: 1,
            eye_world: Vec3::new(0.0, -420.0, 140.0),
            focal_px: 869.0,
            ortho: false,
        });
        let _ = gpu_far
            .prepare_cpu_with_lod(
                &scene,
                Time::from_seconds(0.0),
                Vec3::ZERO,
                None,
                DrawStyle::Shaded,
                &[],
                far_view,
            )
            .unwrap()
            .unwrap();
        let far_stats = gpu_far.stats();
        let t2 = std::time::Instant::now();
        for i in 0..iters {
            let f = gpu_far
                .prepare_cpu_with_lod(
                    &scene,
                    Time::from_seconds(1.0 + i as f64 * 0.016),
                    Vec3::ZERO,
                    None,
                    DrawStyle::Shaded,
                    &[],
                    far_view,
                )
                .unwrap()
                .unwrap();
            sink = sink.wrapping_add(f.total_quads_drawn);
        }
        let far_prep_ms = t2.elapsed().as_secs_f64() * 1e3 / iters as f64;

        eprintln!(
            "RIG_BATCH_LOD_BENCH sink={sink}: legacy_mesh_batches={} -> batched_draws={} | \
             L0: insts={} quads={} prep={l0_prep_ms:.3} ms lods={:?} | \
             Mid: quads={} prep={mid_prep_ms:.3} ms lods={:?} | \
             Far: quads={} prep={far_prep_ms:.3} ms lods={:?}",
            l0_stats.unique_meshes,
            l0_stats.last_frame_batches,
            l0_stats.last_frame_instances,
            l0_stats.last_frame_quads_drawn,
            l0_stats.last_frame_lods,
            mid_stats.last_frame_quads_drawn,
            mid_stats.last_frame_lods,
            far_stats.last_frame_quads_drawn,
            far_stats.last_frame_lods,
        );
    }

    #[test]
    fn rig_quad_refs_respects_storage_binding_limit() {
        let limit_128mib = 128u64 << 20;
        let max_refs = (limit_128mib / 8) as u32; // 16_777_216 entries

        // Initial small request allocates INITIAL_RIG_QUADS cleanly.
        assert_eq!(quad_refs_capacity_for_limit(100, 0, limit_128mib).unwrap(), Some(INITIAL_RIG_QUADS));
        // Already large enough -> None (no reallocation).
        assert_eq!(
            quad_refs_capacity_for_limit(INITIAL_RIG_QUADS, INITIAL_RIG_QUADS, limit_128mib).unwrap(),
            None
        );
        // Near-limit request (10M -> next_pot would be 16M == 128 MiB) caps cleanly at max_refs.
        assert_eq!(
            quad_refs_capacity_for_limit(10_000_000, INITIAL_RIG_QUADS, limit_128mib).unwrap(),
            Some(max_refs)
        );
        // Non-power-of-two smaller device limit (e.g. 80 MiB = 10M refs): 9M quads caps to 10M rather than doubling to 16M!
        let limit_80mib = 80u64 << 20;
        let max_80_refs = (limit_80mib / 8) as u32;
        assert_eq!(quad_refs_capacity_for_limit(9_000_000, 16_384, limit_80mib).unwrap(), Some(max_80_refs));
        // Exceeding binding limit returns clean Err instead of allocating invalid buffer.
        assert!(quad_refs_capacity_for_limit(max_80_refs + 1, 16_384, limit_80mib).is_err());
    }

    #[test]
    fn rig_lod_history_is_independent_per_pane_and_survives_non_lod_frames() {
        clear_body_mesh_cache();
        let scene = cav_sim::load("alpine-valley").expect("load alpine-valley");
        let mut rig_gpu = RigGpu::new();

        // Pane 1 starts close (all L0); Pane 2 starts at hysteresis midpoint inside L1 band (~1.35 px:
        // stays L1 if already L1, else L0 if previously unseen; we first push Pane 2 far to enter L1, then move into 1.35 px!).
        let pane1_close = RigLodView {
            pane_id: 101,
            eye_world: Vec3::new(-18.0, 6.0, 6.0),
            focal_px: 2600.0,
            ortho: false,
        };
        let pane2_far = RigLodView {
            pane_id: 202,
            eye_world: Vec3::new(0.0, -450.0, 180.0),
            focal_px: 700.0,
            ortho: false,
        };

        let _ = rig_gpu
            .prepare_cpu_with_lod(
                &scene,
                Time::from_seconds(0.0),
                Vec3::ZERO,
                None,
                DrawStyle::Shaded,
                &[],
                Some(pane1_close),
            )
            .unwrap()
            .unwrap();
        let p1_lods = rig_gpu.stats().last_frame_lods;
        assert_eq!(p1_lods[1] + p1_lods[2], 0, "pane 1 close must be 100% L0");

        let _ = rig_gpu
            .prepare_cpu_with_lod(
                &scene,
                Time::from_seconds(0.0),
                Vec3::ZERO,
                None,
                DrawStyle::Shaded,
                &[],
                Some(pane2_far),
            )
            .unwrap()
            .unwrap();
        let p2_lods = rig_gpu.stats().last_frame_lods;
        assert!(p2_lods[1] + p2_lods[2] > 0, "pane 2 far must select coarse LODs");
        let p2_hist_before = rig_gpu.lod_history.get(&202).cloned().unwrap();

        // Run both a `Wireframe` frame (`Ok(None)`) and a `complete` / `lod_view = None` `Shaded` frame
        // (`Ok(Some(_))`, L0): neither may wipe pane 1/2 histories!
        assert!(
            rig_gpu
                .prepare_cpu_with_lod(
                    &scene,
                    Time::from_seconds(0.0),
                    Vec3::ZERO,
                    None,
                    DrawStyle::Wireframe,
                    &[],
                    None,
                )
                .unwrap()
                .is_none()
        );
        let _ = rig_gpu
            .prepare_cpu_with_lod(
                &scene,
                Time::from_seconds(0.0),
                Vec3::ZERO,
                None,
                DrawStyle::Shaded,
                &[],
                None,
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            rig_gpu.lod_history.get(&202),
            Some(&p2_hist_before),
            "non-LOD draw must preserve pane hysteresis"
        );

        // Interleave pane 1 close -> must remain all L0 without thrashing from pane 2.
        let _ = rig_gpu
            .prepare_cpu_with_lod(
                &scene,
                Time::from_seconds(0.1),
                Vec3::ZERO,
                None,
                DrawStyle::Shaded,
                &[],
                Some(pane1_close),
            )
            .unwrap()
            .unwrap();
        assert_eq!(rig_gpu.stats().last_frame_lods, p1_lods);
        assert_eq!(rig_gpu.lod_history.get(&202), Some(&p2_hist_before));
    }

    #[test]
    fn rig_time_sliced_build_converges_bit_identical_to_complete() {
        clear_body_mesh_cache();
        let scene = cav_sim::load("tree-arboretum").expect("load tree-arboretum");
        let t = Time::from_seconds(0.0);

        // Synchronous `complete == true` baseline (`budget = None`).
        let mut sync_rig = RigGpu::new();
        let sync_frame = sync_rig
            .prepare_cpu_with_budget(&scene, t, Vec3::ZERO, None, DrawStyle::Shaded, &[], None, None)
            .unwrap()
            .expect("tree-arboretum has rigged trees");
        assert!(!sync_rig.has_pending_builds());
        let total_unique = sync_rig.stats().unique_meshes;
        assert!(total_unique > 1, "tree-arboretum must have multiple unique bone meshes");

        // Time-sliced interactive build (`budget = Some(0.0)` builds 1 uncached bone mesh/frame).
        clear_body_mesh_cache();
        let mut sliced_rig = RigGpu::new();
        let mut steps = 0_usize;
        let mut saw_pending = false;
        let mut last_frame = None;
        while steps <= total_unique + 4 {
            steps += 1;
            let frame = sliced_rig
                .prepare_cpu_with_budget(&scene, t, Vec3::ZERO, None, DrawStyle::Shaded, &[], None, Some(0.0))
                .unwrap();
            assert_eq!(sliced_rig.stats().unique_meshes, steps.min(total_unique));
            if sliced_rig.has_pending_builds() {
                saw_pending = true;
            } else {
                last_frame = frame;
                break;
            }
        }
        assert!(saw_pending, "time-sliced build must report pending builds on intermediate frames");
        assert!(!sliced_rig.has_pending_builds(), "must settle within total_unique frames");
        assert_eq!(steps, total_unique);
        let settled = last_frame.expect("settled frame must produce draw output");
        assert_eq!(settled.total_quads_drawn, sync_frame.total_quads_drawn);
        assert_eq!(settled.batches, sync_frame.batches);
        assert_eq!(settled.instances, sync_frame.instances);
        assert_eq!(sliced_rig.stats().unique_meshes, sync_rig.stats().unique_meshes);
    }

    #[test]
    #[ignore = "paired Wave 8G release CPU microbenchmark"]
    fn opt_wave8g_bench_frame1() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. Cloud 3-D noise CPU generation (eliminated on frame 1 by clouds_noise.wgsl).
        let t_cloud0 = Instant::now();
        let shape = cav_core::clouds::build_shape_noise_128(cav_core::clouds::CLOUD_DEFAULT_NOISE_SEED);
        let erosion = cav_core::clouds::build_erosion_noise_32(cav_core::clouds::CLOUD_DEFAULT_NOISE_SEED);
        let cloud_cpu_ms = t_cloud0.elapsed().as_secs_f64() * 1e3;
        black_box((shape.len(), erosion.len()));
        eprintln!("WAVE8G_BENCH cloud_noise_cpu_ms={cloud_cpu_ms:.2} bytes={}", shape.len() + erosion.len());

        // 2. 4K Milky Way generation (eliminated in daylight > +2 deg).
        let t_mw0 = Instant::now();
        let mw = cav_core::sky::MilkyWayMap::generate(
            cav_core::sky::MilkyWayRung::Desktop,
            cav_core::photometry::Photometry::DEFAULT,
            cav_core::sky::MilkyWayControl::None,
        );
        let mw_cpu_ms = t_mw0.elapsed().as_secs_f64() * 1e3;
        black_box(mw.texels_rgba16f.len());
        eprintln!("WAVE8G_BENCH milky_way_4k_cpu_ms={mw_cpu_ms:.2} bytes={}", mw.as_bytes().len());

        // 3. Articulated rig frame-1 CPU prepare: synchronous vs 4.0 ms time-sliced interactive.
        for scene_name in ["alpine-valley", "aegean-village", "tree-arboretum"] {
            let scene = cav_sim::load(scene_name).expect("load scene");
            let t = Time::from_seconds(0.0);

            clear_body_mesh_cache();
            let mut sync_rig = RigGpu::new();
            let t_sync0 = Instant::now();
            let _ = sync_rig
                .prepare_cpu_with_budget(&scene, t, Vec3::ZERO, None, DrawStyle::Shaded, &[], None, None)
                .unwrap();
            let sync_ms = t_sync0.elapsed().as_secs_f64() * 1e3;

            clear_body_mesh_cache();
            let mut sliced_rig = RigGpu::new();
            let mut frames = 0_usize;
            let mut frame1_ms = 0.0_f64;
            let mut max_frame_ms = 0.0_f64;
            loop {
                let tf0 = Instant::now();
                let _ = sliced_rig
                    .prepare_cpu_with_budget(
                        &scene,
                        t,
                        Vec3::ZERO,
                        None,
                        DrawStyle::Shaded,
                        &[],
                        None,
                        Some(INTERACTIVE_RIG_BUILD_BUDGET_MS),
                    )
                    .unwrap();
                let dt = tf0.elapsed().as_secs_f64() * 1e3;
                frames += 1;
                if frames == 1 {
                    frame1_ms = dt;
                }
                max_frame_ms = max_frame_ms.max(dt);
                if !sliced_rig.has_pending_builds() || frames > 512 {
                    break;
                }
            }
            eprintln!(
                "WAVE8G_BENCH rig scene={scene_name} sync_frame1_ms={sync_ms:.2} sliced_frame1_ms={frame1_ms:.2} sliced_max_ms={max_frame_ms:.2} frames_to_settle={frames} unique_meshes={}",
                sliced_rig.stats().unique_meshes
            );
        }
    }

    #[test]
    fn rig_fast_path_min_pitch_palette_cache_and_suffix_quad_refs_match_full_rebuild() {
        clear_body_mesh_cache();
        let mut scene = cav_sim::load("alpine-valley").expect("load alpine-valley");
        let t = Time::from_seconds(0.5);
        let lod_view = Some(RigLodView {
            pane_id: 7,
            eye_world: Vec3::new(-40.0, -120.0, 35.0),
            focal_px: 1300.0,
            ortho: false,
        });

        let mut fast_rig = RigGpu::new();
        let mut ref_rig = RigGpu::new();

        // Time-sliced warm-up exercises `rig_palette_cache` + incremental suffix `quad_refs`.
        for _ in 0..8 {
            let _ = fast_rig
                .prepare_cpu_with_budget(
                    &scene,
                    t,
                    Vec3::ZERO,
                    None,
                    DrawStyle::Shaded,
                    &[],
                    lod_view,
                    Some(0.0),
                )
                .unwrap();
            let _ = fast_rig.build_quad_refs_dirty_range(fast_rig.stats().last_frame_quads_drawn as u32);
        }
        // Settle completely.
        let fast_settled = fast_rig
            .prepare_cpu_with_budget(&scene, t, Vec3::ZERO, None, DrawStyle::Shaded, &[], lod_view, None)
            .unwrap()
            .expect("fast settled");
        let prefix = fast_rig
            .build_quad_refs_dirty_range(fast_settled.total_quads_drawn as u32)
            .expect("settled suffix must update quad_refs");
        assert!(prefix > 0, "incremental suffix update must preserve unchanged prefix quads");

        let ref_settled = ref_rig
            .prepare_cpu_with_budget(&scene, t, Vec3::ZERO, None, DrawStyle::Shaded, &[], lod_view, None)
            .unwrap()
            .expect("ref settled");
        let _ = ref_rig.build_quad_refs_dirty_range(ref_settled.total_quads_drawn as u32);

        assert_eq!(fast_settled.total_quads_drawn, ref_settled.total_quads_drawn);
        assert_eq!(fast_settled.instances.len(), ref_settled.instances.len());
        assert_eq!(fast_rig.scratch_quad_refs, ref_rig.scratch_quad_refs);

        // Steady second frame must hit `cached_frame` + cached `rig_min_pitch` + zero `quad_refs` rebuild.
        let again = fast_rig
            .prepare_cpu_with_budget(&scene, t, Vec3::ZERO, None, DrawStyle::Shaded, &[], lod_view, None)
            .unwrap()
            .expect("steady hit");
        assert!(
            fast_rig.build_quad_refs_dirty_range(again.total_quads_drawn as u32).is_none(),
            "unchanged frame must skip quad_refs rebuild"
        );
        assert_eq!(again.instances, fast_settled.instances);

        // Mutating `scene.materials[0]` and `body.rig.bones[0]` + `gait` IN PLACE (preserving exact
        // `Vec` allocations) must invalidate both caches and match a fresh `RigGpu` bit-for-bit.
        let first_rig_idx = scene.bodies.iter().position(|b| b.rig.is_some()).expect("rigged body");
        scene.materials[0].colour = "#abcdef".to_string();
        let edited_rig = scene.bodies[first_rig_idx].rig.as_mut().unwrap();
        edited_rig.gait = cav_sim::Gait::Still;
        if let Some(bone) = edited_rig.bones.first_mut() {
            bone.mass += 1.0;
        }
        let edited_frame = fast_rig
            .prepare_cpu_with_budget(&scene, t, Vec3::ZERO, None, DrawStyle::Shaded, &[], lod_view, None)
            .unwrap()
            .expect("edited frame");
        let _ = fast_rig.build_quad_refs_dirty_range(edited_frame.total_quads_drawn as u32);
        let mut fresh_edited = RigGpu::new();
        let fresh_frame = fresh_edited
            .prepare_cpu_with_budget(&scene, t, Vec3::ZERO, None, DrawStyle::Shaded, &[], lod_view, None)
            .unwrap()
            .expect("fresh edited");
        let _ = fresh_edited.build_quad_refs_dirty_range(fresh_frame.total_quads_drawn as u32);
        assert_eq!(edited_frame.total_quads_drawn, fresh_frame.total_quads_drawn);
        assert_eq!(edited_frame.instances.len(), fresh_frame.instances.len());
        assert_ne!(
            edited_frame.instances, fast_settled.instances,
            "in-place scene/rig edits must invalidate cached rig poses and meshes"
        );
        let canonical = |rig: &RigGpu, instances: &[RigInstance]| {
            let mut rows: Vec<_> = instances
                .iter()
                .map(|inst| {
                    let mesh_id = (inst.mesh_and_flags & 0xFFFF) as usize;
                    let slot = rig.slots[mesh_id].as_ref().expect("active mesh slot");
                    (
                        inst.pos.map(f32::to_bits),
                        inst.rot.map(f32::to_bits),
                        inst.mesh_and_flags >> 16,
                        slot.key,
                        slot.quad_count,
                    )
                })
                .collect();
            rows.sort_unstable();
            rows
        };
        assert_eq!(
            canonical(&fast_rig, &edited_frame.instances),
            canonical(&fresh_edited, &fresh_frame.instances),
            "in-place edited instances and bone meshes must match fresh RigGpu rebuild"
        );
    }
}
