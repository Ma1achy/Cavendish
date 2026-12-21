//! GPU fluid visualisation: axis-aligned 2D slices, 3D Beer–Lambert volumetric ray marching,
//! and 3D RK4 velocity streamlines (`TASK-S8-06`, `docs/research/fluids.md`).
//!
//! Zero storage buffers: scalar fields upload to 3D `R32Float` + `R8Unorm` solid-mask textures,
//! read via `textureLoad` in `fluid_vis.wgsl` (core WebGPU compatible), and drop to `0 B` VRAM
//! when fluid overlays are disabled.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use cav_core::Vec3;
use cav_core::fluid::vis::{
    FluidSliceData, FluidSliceSpec, FluidVisControl, FluidVisField, FluidVolumeData, SliceAxis,
    StreamlineColourBy, StreamlineSet, StreamlineSpec, colormap_linear, normalise_value,
};
use cav_core::fluid::{FluidDims, FluidGridF32, FluidGridF64, FluidResponseMap, StampedField};
use cav_gpu::{Gpu, wgpu};
use cav_sim::fluid_vis::{
    FluidSliceOverlaySpec, FluidStreamlineColourBy, FluidStreamlinesOverlaySpec, FluidVisSpec,
    FluidVolumeOverlaySpec,
};
use cav_sim::{FOV_Y_DEGREES, FRAMING_ASPECT};

use crate::camera::Camera;
use crate::gpu_time::FrameTiming;
use crate::hdr::HDR_FORMAT;
use crate::renderer::{COLOUR_FORMAT, PaneBgKind, PaneBindGroupCache, ResourceStamp, resolve_pane_bg};
use crate::scene::Line;
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer, TrackedTexture};

const FLAG_OMIT_SOLID_MASK: u32 = 1;
const FLAG_WRONG_COLORMAP: u32 = 2;
const FLAG_VOL_DIVERGING: u32 = 4;
const FLAG_MISSING_DS: u32 = 8;
const FLAG_IGNORE_DEPTH: u32 = 16;
const FLAG_UNIFORM_SLAB: u32 = 32;

const DEFAULT_STREAMLINE_WIDTH_PX: f32 = 2.2;

/// WGSL source for the fluid slice and Beer–Lambert volume passes (`fluid_vis.wgsl`).
#[must_use]
pub fn shader_source() -> &'static str {
    include_str!("fluid_vis.wgsl")
}

/// CPU-resident staggered MAC fluid grid attached to [`crate::Renderer`].
#[derive(Clone, Debug)]
pub enum FluidVisSource {
    /// Double-precision solver grid.
    Grid64(Arc<FluidGridF64>),
    /// Single-precision solver grid.
    Grid32(Arc<FluidGridF32>),
}

impl FluidVisSource {
    /// Grid dimensions and world-space origin/pitch.
    #[must_use]
    pub fn dims(&self) -> FluidDims {
        match self {
            Self::Grid64(g) => g.dims,
            Self::Grid32(g) => g.dims,
        }
    }

    /// Extracts cell-centred scalar values (`R32Float`) and solid-fluid mask (`R8Unorm`).
    #[must_use]
    pub fn extract_volume_data(&self, field: FluidVisField, control: FluidVisControl) -> FluidVolumeData {
        self.extract_volume_data_with_response(field, None, None, control)
    }

    /// Extracts cell-centred scalar values (`R32Float`) and solid-fluid mask (`R8Unorm`), using
    /// an optional tower [`FluidResponseMap`] and [`StampedField`] for response/contribution fields.
    #[must_use]
    pub fn extract_volume_data_with_response(
        &self,
        field: FluidVisField,
        response: Option<&FluidResponseMap>,
        stamped: Option<&StampedField>,
        control: FluidVisControl,
    ) -> FluidVolumeData {
        match self {
            Self::Grid64(g) => g.extract_volume_data_with_response(field, response, stamped, control),
            Self::Grid32(g) => g.extract_volume_data_with_response(field, response, stamped, control),
        }
    }

    /// Samples an axis-aligned 2D slice on CPU (exact reference for GPU slice parity).
    #[must_use]
    pub fn sample_slice(&self, spec: &FluidSliceSpec, control: FluidVisControl) -> FluidSliceData {
        self.sample_slice_with_response(spec, None, None, control)
    }

    /// Samples an axis-aligned 2D slice on CPU with optional tower response context.
    #[must_use]
    pub fn sample_slice_with_response(
        &self,
        spec: &FluidSliceSpec,
        response: Option<&FluidResponseMap>,
        stamped: Option<&StampedField>,
        control: FluidVisControl,
    ) -> FluidSliceData {
        match self {
            Self::Grid64(g) => g.sample_slice_with_response(spec, response, stamped, control),
            Self::Grid32(g) => g.sample_slice_with_response(spec, response, stamped, control),
        }
    }

    /// Generates and integrates 3D velocity streamlines on CPU.
    #[must_use]
    pub fn generate_streamlines(&self, spec: &StreamlineSpec, control: FluidVisControl) -> StreamlineSet {
        match self {
            Self::Grid64(g) => g.generate_streamlines(spec, control),
            Self::Grid32(g) => g.generate_streamlines(spec, control),
        }
    }
}

/// 256-byte uniform block matching `FluidVisUniform` in `fluid_vis.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct FluidVisUniform {
    /// Camera target-relative view-projection matrix.
    pub view_proj: [[f32; 4]; 4],
    /// `[cam_forward.xyz, inv_width]`.
    pub cam_forward: [f32; 4],
    /// `[cam_right_scaled.xyz, inv_height]`.
    pub cam_right: [f32; 4],
    /// `[cam_up_scaled.xyz, near_m]`.
    pub cam_up: [f32; 4],
    /// `[eye_rel.xyz, ortho_far_m]`.
    pub eye_far: [f32; 4],
    /// `[ortho_right.xyz, ortho_half_width_m]`.
    pub ortho_right: [f32; 4],
    /// `[ortho_up.xyz, ortho_half_height_m]`.
    pub ortho_up: [f32; 4],
    /// `[grid_origin_rel.xyz, h_m]`.
    pub origin_rel: [f32; 4],
    /// `[nx_f, ny_f, nz_f, slice_fraction]`.
    pub dims_f: [f32; 4],
    /// `[slice_min, slice_max, 0.0, 0.0]`.
    pub slice_range: [f32; 4],
    /// `[vol_sigma, vol_min, vol_max, 0.0]`.
    pub vol_params: [f32; 4],
    /// `[slice_axis, slice_cmap, vol_cmap, vol_steps]`.
    pub slice_cfg: [u32; 4],
    /// `[nx, ny, nz, flags_bits]`.
    pub dims_flags: [u32; 4],
}

const _: () = assert!(size_of::<FluidVisUniform>() == 256);

impl FluidVisUniform {
    /// Builds [`FluidVisUniform`] from camera, viewport size, grid dimensions, ranges, specs, and control.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn of(
        camera: &Camera,
        pane_size: [u32; 2],
        dims: FluidDims,
        slice: &FluidSliceOverlaySpec,
        slice_range: [f32; 2],
        volume: &FluidVolumeOverlaySpec,
        vol_range: [f32; 2],
        control: FluidVisControl,
    ) -> Self {
        let w = pane_size[0].max(1) as f32;
        let h = pane_size[1].max(1) as f32;
        let aspect = f64::from(pane_size[0].max(1)) / f64::from(pane_size[1].max(1));
        let forward = normalise3(camera.forward.to_f32());
        let right = normalise3(camera.right.to_f32());
        let up = normalise3(camera.up.to_f32());

        let (right_scaled, up_scaled, ortho_half_w, ortho_half_h) = if camera.near > 0.0 {
            let slope = (0.5 * FOV_Y_DEGREES).to_radians().tan() * (FRAMING_ASPECT / aspect).max(1.0);
            let tan_y = slope as f32;
            let tan_x = (slope * aspect) as f32;
            (
                [right[0] * tan_x, right[1] * tan_x, right[2] * tan_x],
                [up[0] * tan_y, up[1] * tan_y, up[2] * tan_y],
                0.0_f32,
                0.0_f32,
            )
        } else {
            let hh = camera.half_height as f32;
            ([0.0; 3], [0.0; 3], hh * aspect as f32, hh)
        };
        let eye = camera.eye.to_f32();
        let origin_rel = (dims.origin - camera.origin).to_f32();

        let slice_field = slice.field.to_core();
        let vol_field = volume.field.to_core();
        let axis_u32 = match cav_sim::fluid_vis::axis_to_core(slice.axis) {
            SliceAxis::X => 0,
            SliceAxis::Y => 1,
            SliceAxis::Z => 2,
        };
        let slice_frac = if slice.fraction.is_finite() { slice.fraction.clamp(0.0, 1.0) } else { 0.5 };
        let vol_sigma = if volume.sigma.is_finite() { volume.sigma.max(0.0) } else { 0.0 };
        let vol_steps = volume.steps.clamp(1, 256);

        let mut flags = 0u32;
        if control == FluidVisControl::OmitSolidMaskControl {
            flags |= FLAG_OMIT_SOLID_MASK;
        }
        if control == FluidVisControl::WrongColourMapControl {
            flags |= FLAG_WRONG_COLORMAP;
        }
        if vol_field.is_diverging() {
            flags |= FLAG_VOL_DIVERGING;
        }
        if control == FluidVisControl::MissingStepLengthControl {
            flags |= FLAG_MISSING_DS;
        }
        if control == FluidVisControl::IgnoreDepthControl {
            flags |= FLAG_IGNORE_DEPTH;
        }
        if volume.uniform_slab {
            flags |= FLAG_UNIFORM_SLAB;
        }

        Self {
            view_proj: camera.view_proj.to_f32(),
            cam_forward: [forward[0], forward[1], forward[2], 1.0 / w],
            cam_right: [right_scaled[0], right_scaled[1], right_scaled[2], 1.0 / h],
            cam_up: [up_scaled[0], up_scaled[1], up_scaled[2], camera.near as f32],
            eye_far: [eye[0], eye[1], eye[2], camera.far as f32],
            ortho_right: [right[0], right[1], right[2], ortho_half_w],
            ortho_up: [up[0], up[1], up[2], ortho_half_h],
            origin_rel: [origin_rel[0], origin_rel[1], origin_rel[2], dims.h as f32],
            dims_f: [dims.nx as f32, dims.ny as f32, dims.nz as f32, slice_frac],
            slice_range: [slice_range[0], slice_range[1], 0.0, 0.0],
            vol_params: [vol_sigma, vol_range[0], vol_range[1], 0.0],
            slice_cfg: [
                axis_u32,
                slice_field.default_colormap().shader_code(),
                vol_field.default_colormap().shader_code(),
                vol_steps,
            ],
            dims_flags: [dims.nx as u32, dims.ny as u32, dims.nz as u32, flags],
        }
    }
}

/// Cached world-space streamline segments before target-relative subtraction.
#[derive(Clone, Debug, PartialEq)]
struct CachedSegment {
    a: Vec3,
    b: Vec3,
    colour: [f32; 4],
}

#[derive(Clone, Debug, PartialEq)]
struct StreamlineCacheKey {
    source_rev: u64,
    axis: cav_sim::Axis,
    fraction_bits: u32,
    rake_u: u16,
    rake_v: u16,
    max_steps: u16,
    dt_bits: u32,
    colour_by: FluidStreamlineColourBy,
    control: FluidVisControl,
}

impl StreamlineCacheKey {
    fn of(source_rev: u64, spec: &FluidStreamlinesOverlaySpec, control: FluidVisControl) -> Self {
        Self {
            source_rev,
            axis: spec.axis,
            fraction_bits: spec.fraction.to_bits(),
            rake_u: spec.rake_u,
            rake_v: spec.rake_v,
            max_steps: spec.max_steps,
            dt_bits: spec.dt.to_bits(),
            colour_by: spec.colour_by,
            control,
        }
    }
}

struct FluidSlotGpu {
    uniform: TrackedBuffer,
    field_tex: TrackedTexture,
    mask_tex: TrackedTexture,
    bind_group: wgpu::BindGroup,
    dims: [u32; 3],
    source_rev: u64,
    response_key: (usize, u64),
    field: FluidVisField,
    control: FluidVisControl,
    auto_range: [f32; 2],
}

impl FluidSlotGpu {
    fn upload(
        gpu: &Gpu,
        layout: &wgpu::BindGroupLayout,
        label: &str,
        vol: &FluidVolumeData,
        source_rev: u64,
        response_key: (usize, u64),
        control: FluidVisControl,
    ) -> Self {
        let dims = [vol.dims.nx.max(1) as u32, vol.dims.ny.max(1) as u32, vol.dims.nz.max(1) as u32];
        let uniform = tracked::buffer(
            gpu,
            K::Globals,
            &format!("fluid vis {label} uniform"),
            size_of::<FluidVisUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let extent = wgpu::Extent3d { width: dims[0], height: dims[1], depth_or_array_layers: dims[2] };
        let field_tex = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some(&format!("fluid vis {label} field")),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
        );
        let mask_tex = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some(&format!("fluid vis {label} mask")),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
        );
        write_volume_textures(gpu, &field_tex, &mask_tex, vol, dims);
        let field_view = field_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mask_view = mask_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("fluid vis {label}")),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&field_view),
                },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&mask_view) },
            ],
        });
        Self {
            uniform,
            field_tex,
            mask_tex,
            bind_group,
            dims,
            source_rev,
            response_key,
            field: vol.field,
            control,
            auto_range: vol.auto_range,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_updated(
        &mut self,
        gpu: &Gpu,
        layout: &wgpu::BindGroupLayout,
        label: &str,
        src: (&FluidVisSource, u64),
        resp: (Option<&FluidResponseMap>, usize, u64),
        field: FluidVisField,
        control: FluidVisControl,
    ) {
        let (source, source_rev) = src;
        let (response, resp_tower, response_rev) = resp;
        let next_key = (resp_tower, response_rev);
        let resp_matches = !field.needs_response() || self.response_key == next_key;
        if self.source_rev == source_rev && resp_matches && self.field == field && self.control == control {
            return;
        }
        let d = source.dims();
        let wanted = [d.nx.max(1) as u32, d.ny.max(1) as u32, d.nz.max(1) as u32];
        let vol = source.extract_volume_data_with_response(field, response, None, control);
        if self.dims != wanted {
            *self = Self::upload(gpu, layout, label, &vol, source_rev, next_key, control);
            return;
        }
        write_volume_textures(gpu, &self.field_tex, &self.mask_tex, &vol, wanted);
        self.source_rev = source_rev;
        self.response_key = next_key;
        self.field = vol.field;
        self.control = control;
        self.auto_range = vol.auto_range;
    }

    fn bytes_live(&self) -> u64 {
        self.uniform.size() + self.field_tex.byte_size() + self.mask_tex.byte_size()
    }
}

fn write_volume_textures(
    gpu: &Gpu,
    field_tex: &TrackedTexture,
    mask_tex: &TrackedTexture,
    vol: &FluidVolumeData,
    dims: [u32; 3],
) {
    let extent = wgpu::Extent3d { width: dims[0], height: dims[1], depth_or_array_layers: dims[2] };
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: field_tex.raw(),
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&vol.values),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(dims[0] * 4),
            rows_per_image: Some(dims[1]),
        },
        extent,
    );
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: mask_tex.raw(),
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &vol.fluid_mask_u8,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(dims[0]),
            rows_per_image: Some(dims[1]),
        },
        extent,
    );
}

/// Lazily allocated GPU pipelines and 3D volume slots for fluid visualisation.
pub struct FluidVisGpu {
    grid_layout: wgpu::BindGroupLayout,
    depth_layout: wgpu::BindGroupLayout,
    slice_pipeline_layout: wgpu::PipelineLayout,
    volume_pipeline_layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
    samples: u32,
    depth_format: wgpu::TextureFormat,
    slice_display_pipeline: wgpu::RenderPipeline,
    slice_hdr_pipeline: Option<(u32, wgpu::RenderPipeline)>,
    volume_display_pipeline: wgpu::RenderPipeline,
    volume_hdr_pipeline: Option<(u32, wgpu::RenderPipeline)>,
    slice_slot: Option<FluidSlotGpu>,
    volume_slot: Option<FluidSlotGpu>,
    depth_stamp: ResourceStamp,
}

impl std::fmt::Debug for FluidVisGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FluidVisGpu")
            .field("samples", &self.samples)
            .field("bytes_live", &self.bytes_live())
            .finish()
    }
}

impl FluidVisGpu {
    /// Compiles `fluid_vis.wgsl` and creates base display pipelines (no 3D textures allocated yet).
    #[must_use]
    pub fn new(gpu: &Gpu, samples: u32, depth_format: wgpu::TextureFormat) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid vis"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let grid_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid vis grid"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let depth_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid vis depth"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let slice_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid slice"),
            bind_group_layouts: &[Some(&grid_layout)],
            immediate_size: 0,
        });
        let volume_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid volume"),
            bind_group_layouts: &[Some(&grid_layout), Some(&depth_layout)],
            immediate_size: 0,
        });
        let slice_display_pipeline = make_slice_pipeline(
            device,
            &slice_pipeline_layout,
            &module,
            COLOUR_FORMAT,
            samples,
            depth_format,
        );
        let volume_display_pipeline =
            make_volume_pipeline(device, &volume_pipeline_layout, &module, COLOUR_FORMAT, 1);

        Self {
            grid_layout,
            depth_layout,
            slice_pipeline_layout,
            volume_pipeline_layout,
            module,
            samples,
            depth_format,
            slice_display_pipeline,
            slice_hdr_pipeline: None,
            volume_display_pipeline,
            volume_hdr_pipeline: None,
            slice_slot: None,
            volume_slot: None,
            depth_stamp: ResourceStamp::new(),
        }
    }

    pub(crate) fn bytes_live(&self) -> u64 {
        self.slice_slot.as_ref().map_or(0, FluidSlotGpu::bytes_live)
            + self.volume_slot.as_ref().map_or(0, FluidSlotGpu::bytes_live)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_slice(
        &mut self,
        gpu: &Gpu,
        camera: &Camera,
        pane_size: [u32; 2],
        src: (&FluidVisSource, u64),
        resp: (Option<&FluidResponseMap>, usize, u64),
        spec: &FluidVisSpec,
        control: FluidVisControl,
    ) -> u64 {
        let (source, source_rev) = src;
        let (response, resp_tower, response_rev) = resp;
        let field = spec.slice.field.to_core();
        let slot = match &mut self.slice_slot {
            Some(s) => {
                s.ensure_updated(
                    gpu,
                    &self.grid_layout,
                    "slice",
                    (source, source_rev),
                    (response, resp_tower, response_rev),
                    field,
                    control,
                );
                s
            }
            None => {
                let vol = source.extract_volume_data_with_response(field, response, None, control);
                let s = FluidSlotGpu::upload(
                    gpu,
                    &self.grid_layout,
                    "slice",
                    &vol,
                    source_rev,
                    (resp_tower, response_rev),
                    control,
                );
                self.slice_slot = Some(s);
                self.slice_slot.as_mut().expect("populated above")
            }
        };
        let u = FluidVisUniform::of(
            camera,
            pane_size,
            source.dims(),
            &spec.slice,
            slot.auto_range,
            &spec.volume,
            slot.auto_range,
            control,
        );
        tracked::write_buffer(gpu, &slot.uniform, 0, bytemuck::bytes_of(&u));
        size_of::<FluidVisUniform>() as u64
    }

    fn draw_slice_in_pass(&mut self, gpu: &Gpu, pass: &mut wgpu::RenderPass<'_>, hdr_samples: Option<u32>) {
        let Some(slot) = self.slice_slot.as_ref() else {
            return;
        };
        let pipe = if let Some(samples) = hdr_samples {
            if self.slice_hdr_pipeline.as_ref().is_none_or(|(s, _)| *s != samples) {
                self.slice_hdr_pipeline = Some((
                    samples,
                    make_slice_pipeline(
                        &gpu.device,
                        &self.slice_pipeline_layout,
                        &self.module,
                        HDR_FORMAT,
                        samples,
                        self.depth_format,
                    ),
                ));
            }
            &self.slice_hdr_pipeline.as_ref().expect("populated above").1
        } else {
            &self.slice_display_pipeline
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &slot.bind_group, &[]);
        pass.draw(0..6, 0..1);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_volume(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        pane_size: [u32; 2],
        resolved_depth_view: &wgpu::TextureView,
        bg_cache: Option<&PaneBindGroupCache>,
        scene_target_view: &wgpu::TextureView,
        hdr_samples: Option<u32>,
        source: &FluidVisSource,
        source_rev: u64,
        resp: (Option<&FluidResponseMap>, usize, u64),
        spec: &FluidVisSpec,
        control: FluidVisControl,
        timing: &mut FrameTiming<'_>,
    ) -> (u64, u64, u64) {
        let (response, resp_tower, response_rev) = resp;
        let field = spec.volume.field.to_core();
        let slot = match &mut self.volume_slot {
            Some(s) => {
                s.ensure_updated(
                    gpu,
                    &self.grid_layout,
                    "volume",
                    (source, source_rev),
                    (response, resp_tower, response_rev),
                    field,
                    control,
                );
                s
            }
            None => {
                let vol = source.extract_volume_data_with_response(field, response, None, control);
                let s = FluidSlotGpu::upload(
                    gpu,
                    &self.grid_layout,
                    "volume",
                    &vol,
                    source_rev,
                    (resp_tower, response_rev),
                    control,
                );
                self.volume_slot = Some(s);
                self.volume_slot.as_mut().expect("populated above")
            }
        };
        let u = FluidVisUniform::of(
            camera,
            pane_size,
            source.dims(),
            &spec.slice,
            slot.auto_range,
            &spec.volume,
            slot.auto_range,
            control,
        );
        tracked::write_buffer(gpu, &slot.uniform, 0, bytemuck::bytes_of(&u));
        let uploaded = size_of::<FluidVisUniform>() as u64;

        let depth_bg =
            resolve_pane_bg(bg_cache, PaneBgKind::FluidVolume, Some(&self.depth_stamp), None, 0, || {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("fluid vis resolved depth"),
                    layout: &self.depth_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                    }],
                })
            });
        let pipe = if let Some(samples) = hdr_samples {
            if self.volume_hdr_pipeline.as_ref().is_none_or(|(s, _)| *s != samples) {
                self.volume_hdr_pipeline = Some((
                    samples,
                    make_volume_pipeline(
                        &gpu.device,
                        &self.volume_pipeline_layout,
                        &self.module,
                        HDR_FORMAT,
                        samples,
                    ),
                ));
            }
            &self.volume_hdr_pipeline.as_ref().expect("populated above").1
        } else {
            &self.volume_display_pipeline
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fluid volume"),
                timestamp_writes: timing.render_writes("gpu.fluid_volume"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: scene_target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &slot.bind_group, &[]);
            pass.set_bind_group(1, depth_bg.as_ref(), &[]);
            pass.draw(0..3, 0..1);
        }
        (1, 1, uploaded)
    }
}

/// CPU + GPU fluid visualisation state held by [`crate::Renderer`].
#[derive(Debug)]
pub(crate) struct FluidVisState {
    pub(crate) source: Option<FluidVisSource>,
    pub(crate) source_rev: u64,
    pub(crate) responses: BTreeMap<usize, (u64, Arc<FluidResponseMap>)>,
    pub(crate) response_rev_counter: u64,
    pub(crate) response_single_default: bool,
    pub(crate) control: FluidVisControl,
    streamline_cache: Option<(StreamlineCacheKey, Vec<CachedSegment>)>,
    active_slice_targets: BTreeSet<u64>,
    active_volume_targets: BTreeSet<u64>,
    pub(crate) gpu: Option<FluidVisGpu>,
}

impl Default for FluidVisState {
    fn default() -> Self {
        Self {
            source: None,
            source_rev: 0,
            responses: BTreeMap::new(),
            response_rev_counter: 0,
            response_single_default: false,
            control: FluidVisControl::None,
            streamline_cache: None,
            active_slice_targets: BTreeSet::new(),
            active_volume_targets: BTreeSet::new(),
            gpu: None,
        }
    }
}

fn lookup_response(
    responses: &BTreeMap<usize, (u64, Arc<FluidResponseMap>)>,
    single_default: bool,
    tower: usize,
) -> (Option<&FluidResponseMap>, usize, u64) {
    if let Some((rev, map)) = responses.get(&tower) {
        (Some(map.as_ref()), tower, *rev)
    } else if single_default
        && responses.len() == 1
        && let Some((&t, (rev, map))) = responses.iter().next()
    {
        (Some(map.as_ref()), t, *rev)
    } else {
        (None, tower, 0)
    }
}

impl FluidVisState {
    pub(crate) fn set_source(&mut self, source: Option<FluidVisSource>) {
        self.source = source;
        self.source_rev = self.source_rev.wrapping_add(1);
        self.streamline_cache = None;
        if self.source.is_none() {
            self.active_slice_targets.clear();
            self.active_volume_targets.clear();
            self.gpu = None;
        }
    }

    pub(crate) fn set_response(&mut self, response: Option<Arc<FluidResponseMap>>) {
        self.responses.clear();
        if let Some(map) = response {
            self.response_rev_counter = self.response_rev_counter.wrapping_add(1).max(1);
            self.responses.insert(map.spec.tower_index, (self.response_rev_counter, map));
            self.response_single_default = true;
        } else {
            self.response_single_default = false;
        }
    }

    pub(crate) fn set_response_for_tower(&mut self, tower: usize, response: Option<Arc<FluidResponseMap>>) {
        self.response_single_default = false;
        if let Some(map) = response {
            self.response_rev_counter = self.response_rev_counter.wrapping_add(1).max(1);
            self.responses.insert(tower, (self.response_rev_counter, map));
        } else {
            self.responses.remove(&tower);
        }
    }

    pub(crate) fn set_responses(&mut self, responses: BTreeMap<usize, Arc<FluidResponseMap>>) {
        self.response_single_default = false;
        let mut next = BTreeMap::new();
        for (tower, map) in responses {
            if let Some((old_rev, old_map)) = self.responses.get(&tower)
                && Arc::ptr_eq(old_map, &map)
            {
                next.insert(tower, (*old_rev, map));
            } else {
                self.response_rev_counter = self.response_rev_counter.wrapping_add(1).max(1);
                next.insert(tower, (self.response_rev_counter, map));
            }
        }
        self.responses = next;
    }

    pub(crate) fn bytes_live(&self) -> u64 {
        self.gpu.as_ref().map_or(0, FluidVisGpu::bytes_live)
    }

    pub(crate) fn append_streamline_lines(
        &mut self,
        spec: &FluidStreamlinesOverlaySpec,
        camera_origin: Vec3,
        out: &mut Vec<Line>,
    ) {
        let Some(source) = self.source.as_ref() else {
            return;
        };
        let key = StreamlineCacheKey::of(self.source_rev, spec, self.control);
        let refresh = self.streamline_cache.as_ref().is_none_or(|(k, _)| *k != key);
        if refresh {
            let core_spec = spec.to_core();
            let set = source.generate_streamlines(&core_spec, self.control);
            let segs = build_cached_segments(&set, spec.colour_by.to_core(), self.control);
            self.streamline_cache = Some((key, segs));
        }
        if let Some((_, segs)) = &self.streamline_cache {
            out.reserve(segs.len());
            for seg in segs {
                out.push(Line {
                    a: (seg.a - camera_origin).to_f32(),
                    width: DEFAULT_STREAMLINE_WIDTH_PX,
                    b: (seg.b - camera_origin).to_f32(),
                    _pad: 0.0,
                    colour: seg.colour,
                });
            }
        }
    }

    pub(crate) fn prepare_slice(
        &mut self,
        gpu: &Gpu,
        samples: u32,
        depth_format: wgpu::TextureFormat,
        camera: &Camera,
        pane_size: [u32; 2],
        spec: &FluidVisSpec,
    ) -> u64 {
        let Some(source) = self.source.as_ref() else {
            return 0;
        };
        let fg = self.gpu.get_or_insert_with(|| FluidVisGpu::new(gpu, samples, depth_format));
        let resp = lookup_response(&self.responses, self.response_single_default, spec.tower);
        fg.prepare_slice(gpu, camera, pane_size, (source, self.source_rev), resp, spec, self.control)
    }

    pub(crate) fn update_target_activity(&mut self, target_id: u64, slice_on: bool, volume_on: bool) {
        if slice_on {
            self.active_slice_targets.insert(target_id);
        } else {
            self.active_slice_targets.remove(&target_id);
            if self.active_slice_targets.is_empty() {
                self.drop_unused_slice_slot();
            }
        }
        if volume_on {
            self.active_volume_targets.insert(target_id);
        } else {
            self.active_volume_targets.remove(&target_id);
            if self.active_volume_targets.is_empty() {
                self.drop_unused_volume_slot();
            }
        }
    }

    pub(crate) fn drop_unused_slice_slot(&mut self) {
        if let Some(fg) = self.gpu.as_mut() {
            fg.slice_slot = None;
            if fg.volume_slot.is_none() {
                self.gpu = None;
            }
        }
    }

    pub(crate) fn drop_unused_volume_slot(&mut self) {
        if let Some(fg) = self.gpu.as_mut() {
            fg.volume_slot = None;
            if fg.slice_slot.is_none() {
                self.gpu = None;
            }
        }
    }

    pub(crate) fn draw_slice_in_pass(
        &mut self,
        gpu: &Gpu,
        pass: &mut wgpu::RenderPass<'_>,
        hdr_samples: Option<u32>,
    ) -> bool {
        let Some(fg) = self.gpu.as_mut() else {
            return false;
        };
        if fg.slice_slot.is_none() {
            return false;
        }
        fg.draw_slice_in_pass(gpu, pass, hdr_samples);
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_volume(
        &mut self,
        gpu: &Gpu,
        samples: u32,
        depth_format: wgpu::TextureFormat,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        pane_size: [u32; 2],
        resolved_depth_view: &wgpu::TextureView,
        bg_cache: Option<&PaneBindGroupCache>,
        scene_target_view: &wgpu::TextureView,
        hdr_samples: Option<u32>,
        spec: &FluidVisSpec,
        timing: &mut FrameTiming<'_>,
    ) -> (u64, u64, u64) {
        let Some(source) = self.source.as_ref() else {
            return (0, 0, 0);
        };
        let fg = self.gpu.get_or_insert_with(|| FluidVisGpu::new(gpu, samples, depth_format));
        let resp = lookup_response(&self.responses, self.response_single_default, spec.tower);
        fg.encode_volume(
            gpu,
            encoder,
            camera,
            pane_size,
            resolved_depth_view,
            bg_cache,
            scene_target_view,
            hdr_samples,
            source,
            self.source_rev,
            resp,
            spec,
            self.control,
            timing,
        )
    }
}

/// Converts a [`StreamlineSet`] to target-relative [`Line`] segments (also used directly in unit tests).
#[must_use]
pub fn build_streamline_lines(
    set: &StreamlineSet,
    colour_by: StreamlineColourBy,
    control: FluidVisControl,
    camera_origin: Vec3,
    line_width_px: f32,
) -> Vec<Line> {
    let segs = build_cached_segments(set, colour_by, control);
    segs.into_iter()
        .map(|seg| Line {
            a: (seg.a - camera_origin).to_f32(),
            width: line_width_px,
            b: (seg.b - camera_origin).to_f32(),
            _pad: 0.0,
            colour: seg.colour,
        })
        .collect()
}

fn build_cached_segments(
    set: &StreamlineSet,
    colour_by: StreamlineColourBy,
    control: FluidVisControl,
) -> Vec<CachedSegment> {
    let mut out = Vec::new();
    let wrong_cm = control == FluidVisControl::WrongColourMapControl;
    for trace in &set.traces {
        for pair in trace.vertices.windows(2) {
            let v0 = pair[0];
            let v1 = pair[1];
            let s_mid = match colour_by {
                StreamlineColourBy::Speed => (0.5 * (v0.speed + v1.speed)) as f32,
                StreamlineColourBy::Theta => (0.5 * (v0.theta + v1.theta)) as f32,
            };
            let norm = normalise_value(s_mid, set.range);
            let t = if wrong_cm { 1.0 - norm } else { norm };
            let rgb = colormap_linear(set.colormap, t);
            out.push(CachedSegment { a: v0.pos, b: v1.pos, colour: [rgb[0], rgb[1], rgb[2], 1.0] });
        }
    }
    out
}

fn make_slice_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    samples: u32,
    depth_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("fluid slice"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_fluid_slice"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_fluid_slice"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn make_volume_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    samples: u32,
) -> wgpu::RenderPipeline {
    let blend = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("fluid volume"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_fluid_volume"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_fluid_volume"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::COLOR,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn normalise3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1.0e-12 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, 1.0] }
}

/// CPU twin of `fv_beer_lambert_slab` for `FV4` validation (shared logic with `fluid_vis.wgsl`).
#[must_use]
pub fn cpu_uniform_slab_transmittance(sigma: f32, path_len: f32, steps: u32, missing_ds: bool) -> f32 {
    let steps = steps.clamp(1, 256);
    let ds = path_len / steps as f32;
    let eff_ds = if missing_ds { 1.0 } else { ds };
    let mut transmittance = 1.0_f32;
    for _ in 0..steps {
        let step_a = 1.0 - (-sigma * eff_ds).exp();
        transmittance *= 1.0 - step_a;
    }
    (1.0 - transmittance).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_core::fluid::vis::FluidColourMap;

    fn validate_wgsl_core(source: &str) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
    }

    #[test]
    fn fluid_vis_wgsl_validates_in_core_webgpu() {
        validate_wgsl_core(shader_source())
            .expect("fluid_vis.wgsl must validate under Capabilities::empty()");
        let broken = shader_source().replace("fn sample_volume", "fn sample_volume_broken");
        assert_ne!(broken, shader_source());
        assert!(validate_wgsl_core(&broken).is_err(), "broken identifier must fail naga");
    }

    #[test]
    fn wgsl_colormap_tables_match_cav_core_linear_stops() {
        let src = shader_source();
        let parse_table = |name: &str| -> Vec<[f32; 3]> {
            let start = src.find(name).expect(name);
            let tail = &src[start..];
            let end = tail.find(");").expect("table end");
            tail[..end]
                .lines()
                .filter_map(|line| {
                    let inner = line.trim().strip_prefix("vec3<f32>(")?.strip_suffix("),")?;
                    let parts: Vec<f32> =
                        inner.split(',').map(|p| p.trim().parse::<f32>().expect("float stop")).collect();
                    Some([parts[0], parts[1], parts[2]])
                })
                .collect()
        };
        let tables = [
            (FluidColourMap::Inferno, "INFERNO_STOPS"),
            (FluidColourMap::Viridis, "VIRIDIS_STOPS"),
            (FluidColourMap::RdBu, "RDBU_STOPS"),
        ];
        for (map, name) in tables {
            let stops = parse_table(name);
            assert_eq!(stops.len(), 17, "{name} must have 17 stops");
            for (stop, wgsl_rgb) in stops.iter().enumerate() {
                let t = stop as f32 / 16.0;
                let cpu_rgb = colormap_linear(map, t);
                for ch in 0..3 {
                    let diff = (wgsl_rgb[ch] - cpu_rgb[ch]).abs();
                    assert!(
                        diff < 1.0e-6,
                        "{name}[{stop}][{ch}] wgsl={} cpu={} diff={diff}",
                        wgsl_rgb[ch],
                        cpu_rgb[ch]
                    );
                }
            }
        }
    }

    #[test]
    fn beer_lambert_slab_accuracy_and_missing_ds_control() {
        let sigma = 1.2_f32;
        let path_len = 0.5_f32;
        let analytic = 1.0 - (-sigma * path_len).exp();
        let prod = cpu_uniform_slab_transmittance(sigma, path_len, 64, false);
        let rel_err = (prod - analytic).abs() / analytic;
        assert!(rel_err < 1.0e-5, "analytic={analytic}, prod={prod}, rel_err={rel_err}");

        // Paired failing control (`MissingStepLengthControl`).
        let broken = cpu_uniform_slab_transmittance(sigma, path_len, 64, true);
        let broken_err = (broken - analytic).abs() / analytic;
        assert!(broken_err > 0.20, "MissingStepLengthControl must err >20%: got {broken_err}");
    }

    #[test]
    fn multipane_target_activity_avoids_thrashing_while_allowing_zero_drop() {
        let mut st = FluidVisState::default();
        st.update_target_activity(1, true, true);
        assert!(st.active_slice_targets.contains(&1));
        assert!(st.active_volume_targets.contains(&1));

        // Pane 2 has fluid off: must NOT clear pane 1's active slot membership.
        st.update_target_activity(2, false, false);
        assert!(st.active_slice_targets.contains(&1));
        assert!(st.active_volume_targets.contains(&1));

        // When pane 1 disables as well, both active sets drain completely.
        st.update_target_activity(1, false, false);
        assert!(st.active_slice_targets.is_empty());
        assert!(st.active_volume_targets.is_empty());

        // Per-tower response map lookup routes distinct towers accurately without aliasing.
        let dims = FluidDims::new(2, 2, 2, 0.5, Vec3::new(-0.5, -0.5, 0.0)).unwrap();
        let r0 = Arc::new(
            FluidResponseMap::build(
                dims,
                cav_core::fluid::FluidResponseSpec::new(
                    0,
                    Vec3::new(2.0, 0.0, 0.0),
                    cav_core::forward::Instrument::aion10(),
                    cav_core::forward::Channel::Gradiometer,
                )
                .unwrap(),
                cav_core::fluid::FluidResponseControl::None,
            )
            .unwrap(),
        );
        let r1 = Arc::new(
            FluidResponseMap::build(
                dims,
                cav_core::fluid::FluidResponseSpec::new(
                    1,
                    Vec3::new(-2.0, 0.0, 0.0),
                    cav_core::forward::Instrument::aion10(),
                    cav_core::forward::Channel::Gradiometer,
                )
                .unwrap(),
                cav_core::fluid::FluidResponseControl::None,
            )
            .unwrap(),
        );
        let mut map = BTreeMap::new();
        map.insert(0, Arc::clone(&r0));
        map.insert(1, Arc::clone(&r1));
        st.set_responses(map);
        let (got0, t0, rev0) = lookup_response(&st.responses, st.response_single_default, 0);
        let (got1, t1, rev1) = lookup_response(&st.responses, st.response_single_default, 1);
        let (got2, t2, rev2) = lookup_response(&st.responses, st.response_single_default, 2);
        assert_eq!(t0, 0);
        assert_eq!(t1, 1);
        assert_eq!(t2, 2);
        assert_ne!(rev0, rev1);
        assert_eq!(rev2, 0);
        assert!(got0.is_some() && (got0.unwrap().spec.tower.x - 2.0).abs() < 1e-12);
        assert!(got1.is_some() && (got1.unwrap().spec.tower.x + 2.0).abs() < 1e-12);
        assert!(got2.is_none(), "missing tower must not alias another tower in multi-tower mode");
    }
}
