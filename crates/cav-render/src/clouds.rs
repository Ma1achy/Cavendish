//! GPU state and `f32` uniform lowering for C1 (`TASK-S21-34`) and C2 (`TASK-S21-35`) clouds
//! (`docs/research/atmosphere.md` §6.1–6.4):
//! - `clouds_c1.wgsl`: 2-D quantized voxel-cell cloud shell inside `sky.wgsl` (`@group(1)` of
//!   `SkyPipelines`), evaluating at most **1 `textureLoad` fetch per pixel** from the `256 × 256`
//!   `R8Unorm` coverage tile (`64 KiB`);
//! - `clouds_shadow.wgsl`: projected ground shadow along the sun direction (`offset = h / tan(elev)`)
//!   inside `@group(3)` of `WorldPipelines`, multiplying `sun_vis` alone;
//! - `clouds_march.wgsl`: half-resolution 2-level hierarchical voxel DDA volumetric cloud march
//!   using Schneider–Vos (2015) `128³` shape + `32³` erosion + `256²` weather textures, 6 cone sun
//!   samples, Wrenninge octaves (`a <= b`), dual-lobe HG, Beer–powder, analytic step integration,
//!   and aerial perspective at `D_cloud`;
//! - `clouds_composite.wgsl`: depth-aware bilateral upsample and alpha-over composite onto the scene
//!   target (`Rgba16Float` HDR or `Rgba8UnormSrgb` display).
//!
//! **Data-look & zero-coverage invariance.** [`CloudsGpu`] stays unallocated (`0 B` in `GpuLedger`)
//! whenever `ResolvedLook::clouds == false` or `CloudSpec::coverage == 0.0`.

use bytemuck::{Pod, Zeroable};
use cav_core::atmosphere::Atmosphere;
use cav_core::clouds::{
    CLOUD_DOME_HEIGHT, CLOUD_DOME_SLICES_MAX, CLOUD_DOME_WIDTH, CLOUD_EROSION_SIDE, CLOUD_MAX_FINE_STEPS,
    CLOUD_SHADOW_MAP_SIDE, CLOUD_SHADOW_MAP_STEPS, CLOUD_SHAPE_SIDE, CLOUD_TILE_SIDE, CloudC1Cpu, CloudC2Cpu,
    CloudControl, CloudShadowMapCpu, CloudSpec, CloudWindProfile, MIN_SHADOW_SUN_Z, build_weather_map,
    cloud_dome_horizon_lat, cloud_dome_quantize_anchor,
};
use cav_core::time::Time;
use cav_gpu::{Gpu, wgpu};

use crate::camera::Camera;
use crate::gpu_time::FrameTiming;
use crate::hdr::HDR_FORMAT;
use crate::renderer::COLOUR_FORMAT;
use crate::sky::SkyCamera;
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer, TrackedTexture};

/// Exact byte size of the `256 × 256` `R8Unorm` C1 cloud coverage texture (`65 536 B = 64 KiB`).
pub const CLOUD_COVERAGE_BYTES: u64 = (CLOUD_TILE_SIDE * CLOUD_TILE_SIDE) as u64;

/// `(128³ shape, 32³ erosion)` `Rgba8Unorm` 3-D cloud noise texel buffers returned by
/// [`CloudsGpu::read_c2_noise_textures`].
pub type C2NoiseTextures = (Vec<u8>, Vec<u8>);

/// Exact byte size of the `128³` `Rgba8Unorm` Schneider–Vos shape noise texture (`8 MiB`).
pub const CLOUD_SHAPE_BYTES: u64 = (CLOUD_SHAPE_SIDE * CLOUD_SHAPE_SIDE * CLOUD_SHAPE_SIDE * 4) as u64;

/// Exact byte size of the `32³` `Rgba8Unorm` Schneider–Vos erosion noise texture (`128 KiB`).
pub const CLOUD_EROSION_BYTES: u64 =
    (CLOUD_EROSION_SIDE * CLOUD_EROSION_SIDE * CLOUD_EROSION_SIDE * 4) as u64;

/// Exact byte size of the `256 × 256` `Rgba8Unorm` C2 weather map (`256 KiB`).
pub const CLOUD_WEATHER_BYTES: u64 = (CLOUD_TILE_SIDE * CLOUD_TILE_SIDE * 4) as u64;

/// Exact byte size of the `256 × 256` `R32Float` C2 2-D cloud transmittance map (`256 KiB`).
pub const CLOUD_SHADOW_MAP_BYTES: u64 = (CLOUD_SHADOW_MAP_SIDE * CLOUD_SHADOW_MAP_SIDE * 4) as u64;

/// Exact byte size of the `512 × 256` `Rgba16Float` Cloud Dome radiance texture (`1 MiB`).
pub const CLOUD_DOME_COLOUR_BYTES: u64 = (CLOUD_DOME_WIDTH * CLOUD_DOME_HEIGHT * 8) as u64;

/// Exact byte size of the `512 × 256` `R32Float` Cloud Dome mean-depth texture (`512 KiB`).
pub const CLOUD_DOME_DEPTH_BYTES: u64 = (CLOUD_DOME_WIDTH * CLOUD_DOME_HEIGHT * 4) as u64;

const DOME_UNIFORM_STRIDE: u64 = 256;

/// Cloud rendering rung (`TASK-S21-34` C1 2-D shell vs `TASK-S21-35` C2 3-D volumetric voxel DDA).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CloudRung {
    /// Clouds disabled (`0 B` GPU memory).
    Off,
    /// C1 2-D quantized voxel-cell shell inside `fs_sky` (`TASK-S21-34`, web/phone rung).
    ShellC1,
    /// C2 3-D hierarchical voxel DDA volumetric clouds (`TASK-S21-35`, desktop beauty default).
    #[default]
    VolumetricC2,
}

/// Volumetric C2 dispatch mode (`TASK-S21-36`, `docs/research/atmosphere.md` §6.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloudDispatchMode {
    /// Half-resolution (`ceil(w/2) × ceil(h/2)`) screen-space 2-level voxel DDA (`TASK-S21-35`
    /// baseline).
    HalfResScreen,
    /// History-free `512 × 256` latitude–longitude Cloud Dome (`TASK-S21-36`) with slice count
    /// `slices` (`1` = `128 × 64` interactive slice, `4` = `256 × 128`, `16` = full `512 × 256`).
    CloudDome {
        /// Number of interleaved `4 × 4` spatial slices accumulated (`1` interactive, `16` full).
        slices: u32,
    },
    /// Schneider & Vos (2015) quarter-resolution (`1/16` per frame) temporal reprojection failing
    /// control: depends on camera path history (`CD-1` control).
    QuarterResReproject,
}

impl Default for CloudDispatchMode {
    fn default() -> Self {
        Self::CloudDome { slices: 1 }
    }
}

/// Resolves a scene's [`cav_sim::CloudRungSpec`] into `(CloudRung, CloudDispatchMode)`, requesting
/// all `16` slices (`512 × 256`, `step_size = 1`) for `Dome` when `complete` is `true`
/// (`draw_complete` / `cav render` / figures) and `1` progressive slice per frame interactively.
#[must_use]
pub(crate) fn sky_cloud_rung_override(
    spec: cav_sim::CloudRungSpec,
    complete: bool,
) -> (CloudRung, CloudDispatchMode) {
    match spec {
        cav_sim::CloudRungSpec::Off => (CloudRung::Off, CloudDispatchMode::HalfResScreen),
        cav_sim::CloudRungSpec::C1 => (CloudRung::ShellC1, CloudDispatchMode::HalfResScreen),
        cav_sim::CloudRungSpec::C2 => (CloudRung::VolumetricC2, CloudDispatchMode::HalfResScreen),
        cav_sim::CloudRungSpec::Dome => (
            CloudRung::VolumetricC2,
            CloudDispatchMode::CloudDome { slices: if complete { CLOUD_DOME_SLICES_MAX } else { 1 } },
        ),
    }
}

fn dome_time_jumped(prev_s: Option<f64>, curr_s: f64, wind_speed_mps: f32) -> bool {
    prev_s.is_none_or(|prev| {
        let dt = curr_s - prev;
        !dt.is_finite() || dt < 0.0 || f64::from(wind_speed_mps) * dt > 40.0
    })
}

/// WGSL source for C1 sky-shell rendering (`clouds_c1.wgsl`).
#[must_use]
pub fn sky_source() -> &'static str {
    include_str!("clouds_c1.wgsl")
}

/// WGSL source for C1/C2 projected ground shadows (`clouds_shadow.wgsl`).
#[must_use]
pub fn shadow_source() -> &'static str {
    include_str!("clouds_shadow.wgsl")
}

/// WGSL source for C2 half-resolution volumetric cloud march (`tone.wgsl` + `aerial.wgsl` +
/// `clouds_common.wgsl` + `clouds_march.wgsl`).
#[must_use]
pub const fn march_shader_source() -> &'static str {
    concat!(
        include_str!("tone.wgsl"),
        "\n",
        include_str!("aerial.wgsl"),
        "\n",
        include_str!("clouds_common.wgsl"),
        "\n",
        include_str!("clouds_march.wgsl")
    )
}

/// WGSL source for the C2 world-snapped `256 × 256` `R32Float` volumetric cloud transmittance map
/// compute pass (`clouds_common.wgsl` + `clouds_shadow_map.wgsl`).
#[must_use]
pub const fn shadow_map_shader_source() -> &'static str {
    concat!(include_str!("clouds_common.wgsl"), "\n", include_str!("clouds_shadow_map.wgsl"))
}

/// WGSL source for C2 depth-aware bilateral upsample & composite (`tone.wgsl` +
/// `clouds_composite.wgsl`).
#[must_use]
pub const fn composite_shader_source() -> &'static str {
    concat!(include_str!("tone.wgsl"), "\n", include_str!("clouds_composite.wgsl"))
}

/// WGSL source for the history-free lat–long Cloud Dome compute march (`tone.wgsl` +
/// `clouds_common.wgsl` + `clouds_dome_march.wgsl`).
#[must_use]
pub const fn dome_march_shader_source() -> &'static str {
    concat!(
        include_str!("tone.wgsl"),
        "\n",
        include_str!("clouds_common.wgsl"),
        "\n",
        include_str!("clouds_dome_march.wgsl")
    )
}

/// WGSL source for the Cloud Dome composite pass (`tone.wgsl` + `aerial.wgsl` +
/// `clouds_dome_composite.wgsl`).
#[must_use]
pub const fn dome_composite_shader_source() -> &'static str {
    concat!(
        include_str!("tone.wgsl"),
        "\n",
        include_str!("aerial.wgsl"),
        "\n",
        include_str!("clouds_dome_composite.wgsl")
    )
}

/// WGSL source for the quarter-resolution temporal reprojection failing control (`tone.wgsl` +
/// `aerial.wgsl` + `clouds_common.wgsl` + `clouds_reproject.wgsl`).
#[must_use]
pub const fn reproject_shader_source() -> &'static str {
    concat!(
        include_str!("tone.wgsl"),
        "\n",
        include_str!("aerial.wgsl"),
        "\n",
        include_str!("clouds_common.wgsl"),
        "\n",
        include_str!("clouds_reproject.wgsl")
    )
}

/// WGSL source for the one-shot core-WebGPU compute generator of the `128³` shape and `32³`
/// erosion 3-D cloud noise textures (`clouds_noise.wgsl`).
#[must_use]
pub const fn noise_shader_source() -> &'static str {
    include_str!("clouds_noise.wgsl")
}

/// 96-byte uniform block bound at `@group(1) @binding(0)` of `sky.wgsl` (`clouds_c1.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct CloudC1Uniform {
    /// `[enabled (1.0 or 0.0), altitude_m, ground_radius_m, observer_height_m]`.
    pub shell: [f32; 4],
    /// `[origin_wrapped_x, origin_wrapped_y, cell_size_m, optical_depth_max]`.
    pub grid: [f32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, single_scatter_albedo]`.
    pub sun_albedo: [f32; 4],
    /// `[sun_irradiance_cloud.r, g, b, g_eff]`.
    pub sun_irrad: [f32; 4],
    /// `[sky_ambient_cloud.r, g, b, 0.0]`.
    pub sky_amb: [f32; 4],
    /// `[g0, g1, w, 0.0]`.
    pub phase: [f32; 4],
}

impl CloudC1Uniform {
    /// All-zero off uniform (`shell[0] = 0.0`), leaving clear-sky pixels bit-for-bit untouched.
    #[must_use]
    pub const fn off() -> Self {
        Self {
            shell: [0.0; 4],
            grid: [0.0; 4],
            sun_albedo: [0.0; 4],
            sun_irrad: [0.0; 4],
            sky_amb: [0.0; 4],
            phase: [0.0; 4],
        }
    }

    /// Lowers a [`CloudC1Cpu`] twin into [`CloudC1Uniform`].
    #[must_use]
    pub const fn of(cpu: &CloudC1Cpu) -> Self {
        if !cpu.enabled {
            return Self::off();
        }
        Self {
            shell: [1.0, cpu.altitude_m, cpu.ground_radius_m, cpu.observer_height_m],
            grid: [
                cpu.origin_wrapped_xy[0],
                cpu.origin_wrapped_xy[1],
                cpu.cell_size_m,
                cpu.optical_depth_max,
            ],
            sun_albedo: [cpu.sun_dir[0], cpu.sun_dir[1], cpu.sun_dir[2], cpu.single_scatter_albedo],
            sun_irrad: [
                cpu.sun_irradiance_cloud[0],
                cpu.sun_irradiance_cloud[1],
                cpu.sun_irradiance_cloud[2],
                cpu.g_eff,
            ],
            sky_amb: [cpu.sky_ambient_cloud[0], cpu.sky_ambient_cloud[1], cpu.sky_ambient_cloud[2], 0.0],
            phase: [cpu.dual_phase[0], cpu.dual_phase[1], cpu.dual_phase[2], 0.0],
        }
    }
}

/// 64-byte uniform block bound at `@group(3) @binding(3)` of `world_render.wgsl` (`clouds_shadow.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct CloudShadowUniform {
    /// `[enabled (1u or 0u), flags (bit 0 = ignore_sun_elev, bit 1 = shadow_on_lamps), tile_side (256u), mode (0u = C1, 1u = C2)]`.
    pub params: [u32; 4],
    /// C1 (`mode 0`): `[target_wrapped_x, target_wrapped_y, cell_size_m, z_cloud_rel_m]`.
    /// C2 (`mode 1`): `[origin_rel_x, origin_rel_y, texel_m, z_top_rel_m]`.
    pub grid: [f32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, optical_depth_max]`.
    pub sun_tau: [f32; 4],
    /// C1 (`mode 0`): `[g_eff, min_sun_z, 0.0, 0.0]`.
    /// C2 (`mode 1`): `[0.0, min_sun_z, ground_rel_z_m, thickness_m]`.
    pub trans: [f32; 4],
}

impl CloudShadowUniform {
    /// All-zero off uniform (`params[0] = 0u`), returning `1.0` immediately.
    #[must_use]
    pub const fn off() -> Self {
        Self { params: [0; 4], grid: [0.0; 4], sun_tau: [0.0; 4], trans: [0.0; 4] }
    }

    /// Lowers a [`CloudC1Cpu`] twin into [`CloudShadowUniform`] (mode `0u`).
    #[must_use]
    pub const fn of(cpu: &CloudC1Cpu, control: CloudControl) -> Self {
        if !cpu.enabled {
            return Self::off();
        }
        let mut flags = if cpu.ignore_sun_elevation { 1 } else { 0 };
        if matches!(control, CloudControl::ShadowOnLampLight) {
            flags |= 2;
        }
        Self {
            params: [1, flags, CLOUD_TILE_SIDE, 0],
            grid: [
                cpu.target_wrapped_xy[0],
                cpu.target_wrapped_xy[1],
                cpu.cell_size_m,
                cpu.ground_rel_z_m + cpu.altitude_m,
            ],
            sun_tau: [cpu.sun_dir[0], cpu.sun_dir[1], cpu.sun_dir[2], cpu.optical_depth_max],
            trans: [cpu.g_eff, MIN_SHADOW_SUN_Z, 0.0, 0.0],
        }
    }

    /// Lowers a [`CloudShadowMapCpu`] twin into [`CloudShadowUniform`] (mode `1u`).
    #[must_use]
    pub const fn of_c2(map: &CloudShadowMapCpu) -> Self {
        if !map.enabled {
            return Self::off();
        }
        let mut flags = if map.ignore_sun_elevation { 1 } else { 0 };
        if map.shadow_on_lamps {
            flags |= 2;
        }
        Self {
            params: [1, flags, map.side, 1],
            grid: [
                map.origin_rel_xy[0],
                map.origin_rel_xy[1],
                map.texel_m,
                map.ground_rel_z_m + map.base_altitude_m + map.thickness_m,
            ],
            sun_tau: [map.sun_dir[0], map.sun_dir[1], map.sun_dir[2], 0.0],
            trans: [0.0, MIN_SHADOW_SUN_Z, map.ground_rel_z_m, map.thickness_m],
        }
    }
}

/// 48-byte uniform block bound at `@group(1) @binding(0)` of `clouds_shadow_map.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct CloudShadowMapUniform {
    /// `[shadow_origin_wrapped_u, shadow_origin_wrapped_v, texel_m, min_sun_z]`.
    pub origin_grid: [f32; 4],
    /// `[sun_u, sun_v, sun_z, 0.0]`.
    pub sun_uvz: [f32; 4],
    /// `[map_side (256u), steps (24u), flags (bit 0 = enabled, bit 1 = ignore_sun_elev), 0u]`.
    pub counts: [u32; 4],
}

impl CloudShadowMapUniform {
    /// Lowers [`CloudShadowMapCpu`] into [`CloudShadowMapUniform`].
    #[must_use]
    pub const fn of(map: &CloudShadowMapCpu) -> Self {
        let flags = (if map.enabled { 1 } else { 0 }) | (if map.ignore_sun_elevation { 2 } else { 0 });
        Self {
            origin_grid: [
                map.shadow_origin_wrapped_uv[0],
                map.shadow_origin_wrapped_uv[1],
                map.texel_m,
                MIN_SHADOW_SUN_Z,
            ],
            sun_uvz: [map.sun_uvz[0], map.sun_uvz[1], map.sun_uvz[2], 0.0],
            counts: [map.side, CLOUD_SHADOW_MAP_STEPS, flags, 0],
        }
    }
}

/// Bind-group layout for `@group(1)` of [`crate::sky::SkyPipelines`] (`clouds_c1.wgsl`).
#[must_use]
pub fn sky_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("clouds c1 sky"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<CloudC1Uniform>() as u64),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
}

/// Minimal `1 × 1` `R8Unorm` off-state binding (`enabled = 0`) for `@group(1)` of `sky.wgsl`.
#[derive(Debug)]
pub struct CloudsSkyDummy {
    _uniform: TrackedBuffer,
    _tex: TrackedTexture,
    /// Off bind group bound when clouds are disabled or `coverage == 0.0`.
    pub bind_group: wgpu::BindGroup,
}

impl CloudsSkyDummy {
    /// Creates the off-state dummy group (`96 B` uniform + `1 B` texture).
    #[must_use]
    pub fn new(gpu: &Gpu, layout: &wgpu::BindGroupLayout) -> Self {
        let uniform = tracked::buffer(
            gpu,
            K::Globals,
            "clouds sky dummy uniform",
            size_of::<CloudC1Uniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        tracked::write_buffer(gpu, &uniform, 0, bytemuck::bytes_of(&CloudC1Uniform::off()));
        let tex = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some("clouds sky dummy tex"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let view = tex.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clouds sky dummy"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
            ],
        });
        Self { _uniform: uniform, _tex: tex, bind_group }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct TileKey {
    cloud_type: cav_core::clouds::CloudType,
    coverage_bits: u64,
    seed: u64,
    override_len: usize,
    override_hash: u64,
}

impl TileKey {
    fn of(spec: &CloudSpec, override_tile: Option<&[u8]>) -> Self {
        let override_hash = override_tile.map_or(0, |bytes| {
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h
        });
        Self {
            cloud_type: spec.cloud_type,
            coverage_bits: spec.coverage.to_bits(),
            seed: spec.seed,
            override_len: override_tile.map_or(0, <[u8]>::len),
            override_hash,
        }
    }
}

/// 288-byte uniform block bound at `@group(0) @binding(0)` of `clouds_march.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct CloudC2Uniform {
    /// `[cam_forward.xyz, inv_half_width]`.
    pub cam_forward: [f32; 4],
    /// `[cam_right_scaled.xyz, inv_half_height]`.
    pub cam_right: [f32; 4],
    /// `[cam_up_scaled.xyz, near_m]`.
    pub cam_up: [f32; 4],
    /// `[eye.xyz, ortho_far_m]`.
    pub eye_far: [f32; 4],
    /// `[ortho_right.xyz, ortho_half_width_m]`.
    pub ortho_right: [f32; 4],
    /// `[ortho_up.xyz, ortho_half_height_m]`.
    pub ortho_up: [f32; 4],
    /// `[base_altitude_m, thickness_m, ground_radius_m, observer_height_m]`.
    pub shell: [f32; 4],
    /// `[voxel_pitch_u, voxel_pitch_v, voxel_pitch_z, domain_size_m]`.
    pub pitch_dom: [f32; 4],
    /// `[basis_u.x, basis_u.y, origin_wrapped_u, origin_wrapped_v]`.
    pub basis_orig: [f32; 4],
    /// `[shear_offset_u, shear_offset_v, weather_cell_m, extinction_per_m]`.
    pub shear_ext: [f32; 4],
    /// `[boil_z_a, boil_z_b, boil_blend, updraft_offset_m]`.
    pub boil: [f32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, single_scatter_albedo]`.
    pub sun_albedo: [f32; 4],
    /// `[sun_irradiance_cloud.r, g, b, powder_strength]`.
    pub sun_irrad: [f32; 4],
    /// `[sky_ambient_top.r, g, b, wrenninge_a]`.
    pub sky_top: [f32; 4],
    /// `[sky_ambient_bottom.r, g, b, wrenninge_b]`.
    pub sky_bot: [f32; 4],
    /// `[g0, g1, w, wrenninge_c]`.
    pub phase_wren: [f32; 4],
    /// `[full_width, full_height, half_width, half_height]`.
    pub dims: [u32; 4],
    /// `[cloud_type_code, flags, max_fine_steps, wrenninge_octaves]`.
    pub counts: [u32; 4],
}

impl CloudC2Uniform {
    /// Lowers `(cpu, camera, pane_size, control, fast_dome_slice, max_fine_steps)` into the exact
    /// `CloudC2Uniform` layout read by `clouds_march.wgsl` and `clouds_dome_march.wgsl`.
    #[must_use]
    pub fn of(
        cpu: &CloudC2Cpu,
        camera: &Camera,
        pane_size: [u32; 2],
        control: CloudControl,
        fast_dome_slice: bool,
        max_fine_steps: u32,
    ) -> Self {
        let full_w = pane_size[0].max(1);
        let full_h = pane_size[1].max(1);
        let half_w = full_w.div_ceil(2);
        let half_h = full_h.div_ceil(2);
        let sky_cam = SkyCamera::of(camera, [full_w, full_h], cpu.observer_height_m);
        let eye = camera.eye.to_f32();
        let right = camera.right.to_f32();
        let up = camera.up.to_f32();
        let aspect = (f64::from(full_w) / f64::from(full_h)) as f32;
        let half_height = camera.half_height as f32;

        let mut flags = u32::from(cpu.enabled);
        if cpu.binary_pop_control {
            flags |= 2;
        }
        if control == CloudControl::DisableAerialPerspective {
            flags |= 4;
        }
        if fast_dome_slice {
            flags |= 8;
        }

        Self {
            cam_forward: [sky_cam.forward[0], sky_cam.forward[1], sky_cam.forward[2], 1.0 / (half_w as f32)],
            cam_right: [
                sky_cam.right_scaled[0],
                sky_cam.right_scaled[1],
                sky_cam.right_scaled[2],
                1.0 / (half_h as f32),
            ],
            cam_up: [sky_cam.up_scaled[0], sky_cam.up_scaled[1], sky_cam.up_scaled[2], camera.near as f32],
            eye_far: [eye[0], eye[1], eye[2], camera.far as f32],
            ortho_right: [right[0], right[1], right[2], half_height * aspect],
            ortho_up: [up[0], up[1], up[2], half_height],
            shell: [cpu.base_altitude_m, cpu.thickness_m, cpu.ground_radius_m, cpu.observer_height_m],
            pitch_dom: [cpu.voxel_pitch_m[0], cpu.voxel_pitch_m[1], cpu.voxel_pitch_m[2], cpu.domain_size_m],
            basis_orig: [cpu.basis_u[0], cpu.basis_u[1], cpu.origin_wrapped_uv[0], cpu.origin_wrapped_uv[1]],
            shear_ext: [
                cpu.shear_offset_uv[0],
                cpu.shear_offset_uv[1],
                cpu.weather_cell_m,
                cpu.extinction_per_m,
            ],
            boil: cpu.boil_params,
            sun_albedo: [cpu.sun_dir[0], cpu.sun_dir[1], cpu.sun_dir[2], cpu.single_scatter_albedo],
            sun_irrad: [
                cpu.sun_irradiance_cloud[0],
                cpu.sun_irradiance_cloud[1],
                cpu.sun_irradiance_cloud[2],
                cpu.powder_strength,
            ],
            sky_top: [
                cpu.sky_ambient_top[0],
                cpu.sky_ambient_top[1],
                cpu.sky_ambient_top[2],
                cpu.wrenninge.a,
            ],
            sky_bot: [
                cpu.sky_ambient_bottom[0],
                cpu.sky_ambient_bottom[1],
                cpu.sky_ambient_bottom[2],
                cpu.wrenninge.b,
            ],
            phase_wren: [cpu.dual_phase[0], cpu.dual_phase[1], cpu.dual_phase[2], cpu.wrenninge.c],
            dims: [full_w, full_h, half_w, half_h],
            counts: [cpu.cloud_type.code(), flags, max_fine_steps.max(1), cpu.wrenninge.octaves],
        }
    }
}

/// 32-byte uniform block bound at `@group(1) @binding(0)` of `clouds_dome_march.wgsl` (dynamic
/// offset stride `256 B` per slice).
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct CloudDomeMarchUniform {
    /// `[slice_idx, sub_samples, dome_w, dome_h]`.
    pub params: [u32; 4],
    /// `[lat_horiz, 0.0, 0.0, 0.0]`.
    pub horizon: [f32; 4],
}

/// 112-byte uniform block bound at `@group(0) @binding(0)` of `clouds_dome_composite.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct CloudDomeCompositeUniform {
    /// `[cam_forward.xyz, inv_full_width]`.
    pub cam_forward: [f32; 4],
    /// `[cam_right_scaled.xyz, inv_full_height]`.
    pub cam_right: [f32; 4],
    /// `[cam_up_scaled.xyz, near_m]`.
    pub cam_up: [f32; 4],
    /// `[ortho_far_m, ortho_half_width_m, ortho_half_height_m, lat_horiz]`.
    pub ortho_lat: [f32; 4],
    /// `[ortho_right.xyz, min_shell_dist_m]`.
    pub ortho_right: [f32; 4],
    /// `[ortho_up.xyz, tone_in_comp]`.
    pub ortho_up: [f32; 4],
    /// `[dome_w, dome_h, step_size, flags]`.
    pub grid: [u32; 4],
}

impl CloudDomeCompositeUniform {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    fn of(
        camera: &Camera,
        pane_size: [u32; 2],
        observer_height_m: f32,
        lat_horiz: f32,
        base_altitude_m: f32,
        slices: u32,
        tone_in_comp: bool,
        control: CloudControl,
    ) -> Self {
        let full_w = pane_size[0].max(1);
        let full_h = pane_size[1].max(1);
        let sky_cam = SkyCamera::of(camera, [full_w, full_h], observer_height_m);
        let right = camera.right.to_f32();
        let up = camera.up.to_f32();
        let aspect = (f64::from(full_w) / f64::from(full_h)) as f32;
        let half_height = camera.half_height as f32;
        let min_shell_dist_m = if observer_height_m < base_altitude_m {
            (base_altitude_m - observer_height_m).max(0.0)
        } else {
            0.0
        };
        let step_size = if slices >= CLOUD_DOME_SLICES_MAX {
            1
        } else if slices >= 4 {
            2
        } else {
            4
        };
        let flags = u32::from(control == CloudControl::DisableAerialPerspective);
        Self {
            cam_forward: [sky_cam.forward[0], sky_cam.forward[1], sky_cam.forward[2], 1.0 / (full_w as f32)],
            cam_right: [
                sky_cam.right_scaled[0],
                sky_cam.right_scaled[1],
                sky_cam.right_scaled[2],
                1.0 / (full_h as f32),
            ],
            cam_up: [sky_cam.up_scaled[0], sky_cam.up_scaled[1], sky_cam.up_scaled[2], camera.near as f32],
            ortho_lat: [camera.far as f32, half_height * aspect, half_height, lat_horiz],
            ortho_right: [right[0], right[1], right[2], min_shell_dist_m],
            ortho_up: [up[0], up[1], up[2], if tone_in_comp { 1.0 } else { 0.0 }],
            grid: [CLOUD_DOME_WIDTH, CLOUD_DOME_HEIGHT, step_size, flags],
        }
    }
}

/// 96-byte uniform block bound at `@group(3) @binding(0)` of `clouds_reproject.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct CloudReprojectUniform {
    /// Previous frame's `view_proj` (`4 × 4` column-major `f32`).
    pub prev_view_proj: [[f32; 4]; 4],
    /// `[curr_origin.x - prev_origin.x, ..., 0.0]`.
    pub delta_origin: [f32; 4],
    /// `[active_slot (0..15), has_prev (0 or 1), 0, 0]`.
    pub params: [u32; 4],
}

/// 16-byte uniform block bound at `@group(0) @binding(0)` of `clouds_composite.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct CloudCompositeUniform {
    /// `[inv_full_width, inv_full_height, tone_in_comp, 0.0]`.
    pub params: [f32; 4],
}

struct CloudsGpuResources {
    coverage_tex: TrackedTexture,
    coverage_view: wgpu::TextureView,
    sky_uniform: TrackedBuffer,
    shadow_uniform: TrackedBuffer,
    sky_bind_group: wgpu::BindGroup,
    last_tile_key: Option<TileKey>,
    last_sky_uniform: Option<CloudC1Uniform>,
    last_shadow_uniform: Option<CloudShadowUniform>,
}

struct CloudsC2Scratch {
    size: [u32; 2],
    tex: TrackedTexture,
    view: wgpu::TextureView,
    stamp: crate::renderer::ResourceStamp,
}

impl CloudsC2Scratch {
    fn new(gpu: &Gpu, pane_size: [u32; 2]) -> Self {
        let half = [pane_size[0].max(1).div_ceil(2), pane_size[1].max(1).div_ceil(2)];
        let tex = tracked::texture(
            gpu,
            K::Targets,
            &wgpu::TextureDescriptor {
                label: Some("clouds c2 half-res"),
                size: wgpu::Extent3d { width: half[0], height: half[1], depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        Self { size: half, tex, view, stamp: crate::renderer::ResourceStamp::new() }
    }
}

#[derive(Clone, PartialEq)]
struct ShadowMapCacheKey {
    weather: TileKey,
    shadow_map_u: CloudShadowMapUniform,
    shell: [u32; 4],
    pitch_dom: [u32; 4],
    basis_xy: [u32; 2],
    shear_ext: [u32; 4],
    boil: [u32; 4],
    counts_xy: [u32; 2],
}

impl ShadowMapCacheKey {
    fn of(weather: &TileKey, shadow_map_u: &CloudShadowMapUniform, march_u: &CloudC2Uniform) -> Self {
        Self {
            weather: weather.clone(),
            shadow_map_u: *shadow_map_u,
            shell: march_u.shell.map(f32::to_bits),
            pitch_dom: march_u.pitch_dom.map(f32::to_bits),
            basis_xy: [march_u.basis_orig[0].to_bits(), march_u.basis_orig[1].to_bits()],
            shear_ext: march_u.shear_ext.map(f32::to_bits),
            boil: march_u.boil.map(f32::to_bits),
            counts_xy: [march_u.counts[0], march_u.counts[1] & 3],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct DomeHardKey {
    weather_key: TileKey,
    slices: u32,
    lat_horiz_bits: u32,
    anchor_bits: [u64; 2],
    obs_h_bits: u32,
    shell_bits: [u32; 4],
    pitch_dom_bits: [u32; 4],
    basis_u_bits: [u32; 2],
    shear_ext_bits: [u32; 4],
    sun_albedo_bits: [u32; 4],
    sun_irrad_bits: [u32; 4],
    sky_top_bits: [u32; 4],
    sky_bot_bits: [u32; 4],
    phase_wren_bits: [u32; 4],
    counts: [u32; 4],
}

impl DomeHardKey {
    fn of(
        weather_key: TileKey,
        slices: u32,
        lat_horiz: f32,
        anchor_xy: [f64; 2],
        obs_h: f32,
        u: &CloudC2Uniform,
    ) -> Self {
        Self {
            weather_key,
            slices,
            lat_horiz_bits: lat_horiz.to_bits(),
            anchor_bits: anchor_xy.map(f64::to_bits),
            obs_h_bits: obs_h.to_bits(),
            shell_bits: u.shell.map(f32::to_bits),
            pitch_dom_bits: u.pitch_dom.map(f32::to_bits),
            basis_u_bits: [u.basis_orig[0].to_bits(), u.basis_orig[1].to_bits()],
            shear_ext_bits: u.shear_ext.map(f32::to_bits),
            sun_albedo_bits: u.sun_albedo.map(f32::to_bits),
            sun_irrad_bits: u.sun_irrad.map(f32::to_bits),
            sky_top_bits: u.sky_top.map(f32::to_bits),
            sky_bot_bits: u.sky_bot.map(f32::to_bits),
            phase_wren_bits: u.phase_wren.map(f32::to_bits),
            counts: [u.counts[0], u.counts[1] & !4, u.counts[2], u.counts[3]],
        }
    }
}

#[derive(Clone, PartialEq)]
struct DomeCacheKey {
    weather_key: TileKey,
    slices: u32,
    lat_horiz_bits: u32,
    shell_bits: [u32; 4],
    pitch_dom_bits: [u32; 4],
    basis_orig_bits: [u32; 4],
    shear_ext_bits: [u32; 4],
    boil_bits: [u32; 4],
    sun_albedo_bits: [u32; 4],
    sun_irrad_bits: [u32; 4],
    sky_top_bits: [u32; 4],
    sky_bot_bits: [u32; 4],
    phase_wren_bits: [u32; 4],
    counts: [u32; 2],
}

impl DomeCacheKey {
    fn of(weather_key: TileKey, slices: u32, lat_horiz: f32, u: &CloudC2Uniform) -> Self {
        Self {
            weather_key,
            slices,
            lat_horiz_bits: lat_horiz.to_bits(),
            shell_bits: u.shell.map(f32::to_bits),
            pitch_dom_bits: u.pitch_dom.map(f32::to_bits),
            basis_orig_bits: u.basis_orig.map(f32::to_bits),
            shear_ext_bits: u.shear_ext.map(f32::to_bits),
            boil_bits: u.boil.map(f32::to_bits),
            sun_albedo_bits: u.sun_albedo.map(f32::to_bits),
            sun_irrad_bits: u.sun_irrad.map(f32::to_bits),
            sky_top_bits: u.sky_top.map(f32::to_bits),
            sky_bot_bits: u.sky_bot.map(f32::to_bits),
            phase_wren_bits: u.phase_wren.map(f32::to_bits),
            counts: [u.counts[0], u.counts[1] & !4],
        }
    }
}

struct CloudsDomeState {
    tex: TrackedTexture,
    depth_tex: TrackedTexture,
    march_uniform: TrackedBuffer,
    comp_uniform: TrackedBuffer,
    march_bg_1: wgpu::BindGroup,
    march_pipeline: wgpu::ComputePipeline,
    comp_bg_0: wgpu::BindGroup,
    comp_pipeline_layout: wgpu::PipelineLayout,
    comp_module: wgpu::ShaderModule,
    comp_display: wgpu::RenderPipeline,
    comp_hdr: Option<(u32, wgpu::RenderPipeline)>,
    last_march_params: Option<(u32, u32)>,
    last_comp_uniform: Option<CloudDomeCompositeUniform>,
    last_dome_key: Option<DomeCacheKey>,
    last_hard_key: Option<DomeHardKey>,
    last_time_s: Option<f64>,
    completed_slices: u32,
    next_slice: u32,
}

impl CloudsDomeState {
    fn new(
        gpu: &Gpu,
        march_layout_0: &wgpu::BindGroupLayout,
        march_depth_layout: &wgpu::BindGroupLayout,
        aerial_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let device = &gpu.device;
        let extent =
            wgpu::Extent3d { width: CLOUD_DOME_WIDTH, height: CLOUD_DOME_HEIGHT, depth_or_array_layers: 1 };
        let tex = tracked::texture(
            gpu,
            K::Targets,
            &wgpu::TextureDescriptor {
                label: Some("clouds dome colour"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = tracked::texture(
            gpu,
            K::Targets,
            &wgpu::TextureDescriptor {
                label: Some("clouds dome depth"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let march_uniform = tracked::buffer(
            gpu,
            K::Globals,
            "clouds dome march uniform",
            DOME_UNIFORM_STRIDE * u64::from(CLOUD_DOME_SLICES_MAX),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let comp_uniform = tracked::buffer(
            gpu,
            K::Globals,
            "clouds dome comp uniform",
            size_of::<CloudDomeCompositeUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        let march_layout_1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clouds dome march 1"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(size_of::<CloudDomeMarchUniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let march_bg_1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clouds dome march 1"),
            layout: &march_layout_1,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: march_uniform.raw(),
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<CloudDomeMarchUniform>() as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
            ],
        });

        let march_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clouds dome march"),
            source: wgpu::ShaderSource::Wgsl(dome_march_shader_source().into()),
        });
        let march_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("clouds dome march"),
            bind_group_layouts: &[Some(march_layout_0), Some(&march_layout_1)],
            immediate_size: 0,
        });
        let march_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("clouds dome march"),
            layout: Some(&march_pipeline_layout),
            module: &march_module,
            entry_point: Some("cs_clouds_dome"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let comp_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("clouds dome composite"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(
                                size_of::<CloudDomeCompositeUniform>() as u64
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        let comp_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clouds dome composite"),
            source: wgpu::ShaderSource::Wgsl(dome_composite_shader_source().into()),
        });
        let comp_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("clouds dome composite"),
            bind_group_layouts: &[Some(&comp_layout), Some(march_depth_layout), Some(aerial_layout)],
            immediate_size: 0,
        });
        let comp_bg_0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clouds dome comp 0"),
            layout: &comp_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: comp_uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
            ],
        });
        let comp_display =
            make_dome_comp_pipeline(device, &comp_pipeline_layout, &comp_module, COLOUR_FORMAT, 1);

        Self {
            tex,
            depth_tex,
            march_uniform,
            comp_uniform,
            march_bg_1,
            march_pipeline,
            comp_bg_0,
            comp_pipeline_layout,
            comp_module,
            comp_display,
            comp_hdr: None,
            last_march_params: None,
            last_comp_uniform: None,
            last_dome_key: None,
            last_hard_key: None,
            last_time_s: None,
            completed_slices: 0,
            next_slice: 0,
        }
    }

    fn bytes_live(&self) -> u64 {
        self.tex.byte_size()
            + self.depth_tex.byte_size()
            + self.march_uniform.size()
            + self.comp_uniform.size()
    }
}

struct CloudsReprojectState {
    size: [u32; 2],
    prev_tex: TrackedTexture,
    prev_view: wgpu::TextureView,
    curr_tex: TrackedTexture,
    curr_view: wgpu::TextureView,
    uniform: TrackedBuffer,
    reproj_bg_3: [wgpu::BindGroup; 2],
    pipeline: wgpu::RenderPipeline,
    prev_view_proj: Option<([[f32; 4]; 4], [f64; 3])>,
    frame_idx: u32,
    stamp: crate::renderer::ResourceStamp,
}

impl CloudsReprojectState {
    fn new(
        gpu: &Gpu,
        pane_size: [u32; 2],
        march_layout_0: &wgpu::BindGroupLayout,
        march_depth_layout: &wgpu::BindGroupLayout,
        aerial_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let device = &gpu.device;
        let half = [pane_size[0].max(1).div_ceil(2), pane_size[1].max(1).div_ceil(2)];
        let make_tex = |label: &str| {
            let tex = tracked::texture(
                gpu,
                K::Targets,
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: half[0], height: half[1], depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                },
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (prev_tex, prev_view) = make_tex("clouds reproj prev");
        let (curr_tex, curr_view) = make_tex("clouds reproj curr");
        let uniform = tracked::buffer(
            gpu,
            K::Globals,
            "clouds reproj uniform",
            size_of::<CloudReprojectUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let layout_3 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clouds reproj 3"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<CloudReprojectUniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clouds reproj"),
            source: wgpu::ShaderSource::Wgsl(reproject_shader_source().into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("clouds reproj"),
            bind_group_layouts: &[
                Some(march_layout_0),
                Some(march_depth_layout),
                Some(aerial_layout),
                Some(&layout_3),
            ],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("clouds reproj"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_clouds_reproj"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_clouds_reproj"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let reproj_bg_3 = [
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("clouds reproj 3 (phase 0)"),
                layout: &layout_3,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&prev_view),
                    },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("clouds reproj 3 (phase 1)"),
                layout: &layout_3,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&curr_view),
                    },
                ],
            }),
        ];
        Self {
            size: half,
            prev_tex,
            prev_view,
            curr_tex,
            curr_view,
            uniform,
            reproj_bg_3,
            pipeline,
            prev_view_proj: None,
            frame_idx: 0,
            stamp: crate::renderer::ResourceStamp::new(),
        }
    }

    fn bytes_live(&self) -> u64 {
        self.prev_tex.byte_size() + self.curr_tex.byte_size() + self.uniform.size()
    }
}

struct CloudsC2Resources {
    shape_tex: TrackedTexture,
    erosion_tex: TrackedTexture,
    weather_tex: TrackedTexture,
    shadow_map_tex: TrackedTexture,
    shadow_map_view: wgpu::TextureView,
    march_uniform: TrackedBuffer,
    shadow_uniform: TrackedBuffer,
    shadow_map_uniform: TrackedBuffer,
    comp_uniform: TrackedBuffer,
    march_layout_0: wgpu::BindGroupLayout,
    march_bg_0: wgpu::BindGroup,
    march_depth_layout: wgpu::BindGroupLayout,
    march_pipeline: wgpu::RenderPipeline,
    shadow_map_bg_1: wgpu::BindGroup,
    shadow_map_pipeline: wgpu::ComputePipeline,
    comp_layout: wgpu::BindGroupLayout,
    comp_display: wgpu::RenderPipeline,
    comp_hdr: Option<(u32, wgpu::RenderPipeline)>,
    comp_module: wgpu::ShaderModule,
    comp_pipeline_layout: wgpu::PipelineLayout,
    scratch: Option<CloudsC2Scratch>,
    dome: Option<CloudsDomeState>,
    reproj: Option<CloudsReprojectState>,
    last_weather_key: Option<TileKey>,
    last_march_uniform: Option<CloudC2Uniform>,
    last_shadow_uniform: Option<CloudShadowUniform>,
    last_shadow_map_uniform: Option<CloudShadowMapUniform>,
    last_shadow_map_key: Option<ShadowMapCacheKey>,
    last_comp_uniform: Option<CloudCompositeUniform>,
    pending_dome_key: Option<DomeCacheKey>,
    pending_hard_key: Option<DomeHardKey>,
    pending_time_s: f64,
    pending_wind_speed_mps: f32,
    pending_dome_slices: u32,
    pending_lat_horiz: f32,
    pending_base_altitude_m: f32,
    pending_observer_height_m: f32,
    stamp: crate::renderer::ResourceStamp,
}

impl CloudsC2Resources {
    fn new(
        gpu: &Gpu,
        aerial_layout: &wgpu::BindGroupLayout,
        encoder: &mut wgpu::CommandEncoder,
        timing: &mut FrameTiming<'_>,
    ) -> Self {
        let device = &gpu.device;

        let shape_tex = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some("clouds c2 shape 128"),
                size: wgpu::Extent3d {
                    width: CLOUD_SHAPE_SIDE,
                    height: CLOUD_SHAPE_SIDE,
                    depth_or_array_layers: CLOUD_SHAPE_SIDE,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
        );
        let shape_view = shape_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let erosion_tex = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some("clouds c2 erosion 32"),
                size: wgpu::Extent3d {
                    width: CLOUD_EROSION_SIDE,
                    height: CLOUD_EROSION_SIDE,
                    depth_or_array_layers: CLOUD_EROSION_SIDE,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
        );
        let erosion_view = erosion_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Populate both 3-D noise textures on the GPU in one core-WebGPU compute pass, avoiding
        // the ~250-600 ms CPU Perlin-Worley build and 8.125 MiB staging upload on frame 1.
        {
            let noise_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("clouds c2 noise"),
                source: wgpu::ShaderSource::Wgsl(noise_shader_source().into()),
            });
            let storage_3d_entry = |binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D3,
                },
                count: None,
            };
            let shape_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("clouds c2 shape noise"),
                entries: &[storage_3d_entry(0)],
            });
            let erosion_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("clouds c2 erosion noise"),
                entries: &[storage_3d_entry(1)],
            });
            let shape_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("clouds c2 shape noise"),
                bind_group_layouts: &[Some(&shape_layout)],
                immediate_size: 0,
            });
            let erosion_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("clouds c2 erosion noise"),
                bind_group_layouts: &[Some(&erosion_layout)],
                immediate_size: 0,
            });
            let shape_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("clouds c2 shape noise"),
                layout: Some(&shape_pipe_layout),
                module: &noise_module,
                entry_point: Some("cs_cloud_shape_noise"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            let erosion_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("clouds c2 erosion noise"),
                layout: Some(&erosion_pipe_layout),
                module: &noise_module,
                entry_point: Some("cs_cloud_erosion_noise"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            let shape_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("clouds c2 shape noise"),
                layout: &shape_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&shape_view),
                }],
            });
            let erosion_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("clouds c2 erosion noise"),
                layout: &erosion_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&erosion_view),
                }],
            });
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clouds noise init"),
                timestamp_writes: timing.compute_writes("gpu.clouds.noise"),
            });
            cpass.set_pipeline(&shape_pipe);
            cpass.set_bind_group(0, &shape_bg, &[]);
            cpass.dispatch_workgroups(CLOUD_SHAPE_SIDE / 4, CLOUD_SHAPE_SIDE / 4, CLOUD_SHAPE_SIDE / 4);
            cpass.set_pipeline(&erosion_pipe);
            cpass.set_bind_group(0, &erosion_bg, &[]);
            cpass.dispatch_workgroups(CLOUD_EROSION_SIDE / 2, CLOUD_EROSION_SIDE / 2, CLOUD_EROSION_SIDE / 2);
        }

        let weather_tex = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some("clouds c2 weather 256"),
                size: wgpu::Extent3d {
                    width: CLOUD_TILE_SIDE,
                    height: CLOUD_TILE_SIDE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
        );
        let weather_view = weather_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let shadow_map_tex = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some("clouds c2 shadow map 256"),
                size: wgpu::Extent3d {
                    width: CLOUD_SHADOW_MAP_SIDE,
                    height: CLOUD_SHADOW_MAP_SIDE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
        );
        let shadow_map_view = shadow_map_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let march_uniform = tracked::buffer(
            gpu,
            K::Globals,
            "clouds c2 march uniform",
            size_of::<CloudC2Uniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let shadow_uniform = tracked::buffer(
            gpu,
            K::Globals,
            "clouds c2 shadow uniform",
            size_of::<CloudShadowUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let shadow_map_uniform = tracked::buffer(
            gpu,
            K::Globals,
            "clouds c2 shadow map uniform",
            size_of::<CloudShadowMapUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let comp_uniform = tracked::buffer(
            gpu,
            K::Globals,
            "clouds c2 comp uniform",
            size_of::<CloudCompositeUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        let march_vis = wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
        let march_layout_0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clouds c2 march 0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: march_vis,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<CloudC2Uniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: march_vis,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: march_vis,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: march_vis,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: march_vis,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let trilinear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("clouds c2 trilinear"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let march_depth_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clouds c2 march depth"),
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

        let march_bg_0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clouds c2 march 0"),
            layout: &march_layout_0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: march_uniform.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shape_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&erosion_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&weather_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&trilinear_sampler),
                },
            ],
        });

        let march_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clouds c2 march"),
            source: wgpu::ShaderSource::Wgsl(march_shader_source().into()),
        });
        let march_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("clouds c2 march"),
            bind_group_layouts: &[Some(&march_layout_0), Some(&march_depth_layout), Some(aerial_layout)],
            immediate_size: 0,
        });
        let march_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("clouds c2 march"),
            layout: Some(&march_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &march_module,
                entry_point: Some("vs_clouds_march"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &march_module,
                entry_point: Some("fs_clouds_march"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let comp_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clouds c2 composite"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<CloudCompositeUniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let shadow_map_layout_1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clouds c2 shadow map 1"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<CloudShadowMapUniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let shadow_map_bg_1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clouds c2 shadow map 1"),
            layout: &shadow_map_layout_1,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: shadow_map_uniform.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_map_view),
                },
            ],
        });
        let shadow_map_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clouds c2 shadow map"),
            source: wgpu::ShaderSource::Wgsl(shadow_map_shader_source().into()),
        });
        let shadow_map_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("clouds c2 shadow map"),
            bind_group_layouts: &[Some(&march_layout_0), Some(&shadow_map_layout_1)],
            immediate_size: 0,
        });
        let shadow_map_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("clouds c2 shadow map"),
            layout: Some(&shadow_map_pipeline_layout),
            module: &shadow_map_module,
            entry_point: Some("cs_cloud_shadow_map"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let comp_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clouds c2 composite"),
            source: wgpu::ShaderSource::Wgsl(composite_shader_source().into()),
        });
        let comp_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("clouds c2 composite"),
            bind_group_layouts: &[Some(&comp_layout)],
            immediate_size: 0,
        });
        let comp_display =
            make_c2_comp_pipeline(device, &comp_pipeline_layout, &comp_module, COLOUR_FORMAT, 1);

        Self {
            shape_tex,
            erosion_tex,
            weather_tex,
            shadow_map_tex,
            shadow_map_view,
            march_uniform,
            shadow_uniform,
            shadow_map_uniform,
            comp_uniform,
            march_layout_0,
            march_bg_0,
            march_depth_layout,
            march_pipeline,
            shadow_map_bg_1,
            shadow_map_pipeline,
            comp_layout,
            comp_display,
            comp_hdr: None,
            comp_module,
            comp_pipeline_layout,
            scratch: None,
            dome: None,
            reproj: None,
            last_weather_key: None,
            last_march_uniform: None,
            last_shadow_uniform: None,
            last_shadow_map_uniform: None,
            last_shadow_map_key: None,
            last_comp_uniform: None,
            pending_dome_key: None,
            pending_hard_key: None,
            pending_time_s: 0.0,
            pending_wind_speed_mps: 0.0,
            pending_dome_slices: 1,
            pending_lat_horiz: 0.0,
            pending_base_altitude_m: 1_200.0,
            pending_observer_height_m: 1.6,
            stamp: crate::renderer::ResourceStamp::new(),
        }
    }

    fn bytes_live(&self) -> u64 {
        let scratch_bytes = self.scratch.as_ref().map_or(0, |s| s.tex.byte_size());
        let dome_bytes = self.dome.as_ref().map_or(0, CloudsDomeState::bytes_live);
        let reproj_bytes = self.reproj.as_ref().map_or(0, CloudsReprojectState::bytes_live);
        CLOUD_SHAPE_BYTES
            + CLOUD_EROSION_BYTES
            + self.weather_tex.byte_size()
            + self.shadow_map_tex.byte_size()
            + self.march_uniform.size()
            + self.shadow_uniform.size()
            + self.shadow_map_uniform.size()
            + self.comp_uniform.size()
            + scratch_bytes
            + dome_bytes
            + reproj_bytes
    }
}

fn make_dome_comp_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    samples: u32,
) -> wgpu::RenderPipeline {
    let blend = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::SrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("clouds dome composite"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_clouds_dome_comp"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_clouds_dome_comp"),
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

fn make_c2_comp_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    samples: u32,
) -> wgpu::RenderPipeline {
    let blend = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::SrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("clouds c2 composite"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_clouds_comp"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_clouds_comp"),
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

/// Persistent GPU resources and configuration for C1 (`TASK-S21-34`) and C2 (`TASK-S21-35`)
/// clouds.
///
/// Lazily allocates GPU resources only when `ResolvedLook::clouds` (or `CloudControl::ForceOnDataLook`)
/// is active AND `spec.is_active()` (`coverage > 0.0`), leaving data-look and clear-sky renderers at
/// `0 B` cloud VRAM.
#[derive(Default)]
pub struct CloudsGpu {
    /// Cloud layer specification (defaults to [`CloudSpec::clear`] with `coverage = 0.0`).
    pub spec: CloudSpec,
    /// Planetary Ekman wind profile coupled to [`cav_core::wind::WindField`].
    pub wind: CloudWindProfile,
    /// Paired failing-control toggle for tests.
    pub control: CloudControl,
    /// Active rendering rung (`ShellC1` or `VolumetricC2`, defaulting to `VolumetricC2`).
    pub rung: CloudRung,
    /// C2 volumetric dispatch mode (`CloudDome { slices: 1 }` default, `HalfResScreen`, or
    /// `QuarterResReproject` failing control).
    pub dispatch_mode: CloudDispatchMode,
    /// Optional explicit `256 × 256` `u8` coverage tile override (for isolated shadow-geometry tests).
    pub test_tile_override: Option<Vec<u8>>,
    frozen_dome_anchor: Option<([f64; 2], f32)>,
    resources: Option<CloudsGpuResources>,
    c2_resources: Option<CloudsC2Resources>,
    resource_gen: u64,
}

impl std::fmt::Debug for CloudsGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CloudsGpu")
            .field("spec", &self.spec)
            .field("wind", &self.wind)
            .field("control", &self.control)
            .field("rung", &self.rung)
            .field("dispatch_mode", &self.dispatch_mode)
            .field("c1_allocated", &self.resources.is_some())
            .field("c2_allocated", &self.c2_resources.is_some())
            .finish()
    }
}

/// Per-frame active state returned by [`CloudsGpu::prepare`] (`Copy`, zero lifetime borrow).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CloudsPrepared {
    pub(crate) c1_active: bool,
    pub(crate) c2_active: bool,
    pub(crate) resource_gen: u64,
    pub(crate) dispatch_mode: CloudDispatchMode,
}

impl CloudsGpu {
    /// GPU bytes currently allocated by `CloudsGpu` (`0 B` until clouds with `coverage > 0` draw).
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        let c1 = if self.resources.is_some() {
            CLOUD_COVERAGE_BYTES + size_of::<CloudC1Uniform>() as u64 + size_of::<CloudShadowUniform>() as u64
        } else {
            0
        };
        let c2 = self.c2_resources.as_ref().map_or(0, CloudsC2Resources::bytes_live);
        c1 + c2
    }

    /// Whether `CloudsGpu` has allocated GPU resources (`0 B` when `false`).
    #[must_use]
    pub const fn has_gpu_resources(&self) -> bool {
        self.resources.is_some() || self.c2_resources.is_some()
    }

    /// Returns `true` when C2 volumetric clouds will actively render for `want_clouds` (and
    /// optional per-frame weather `CloudSpec` override).
    #[must_use]
    pub fn will_run_c2(&self, want_clouds: bool) -> bool {
        self.will_run_c2_with(want_clouds, None, None)
    }

    pub(crate) fn will_run_c2_with(
        &self,
        want_clouds: bool,
        weather_spec: Option<&CloudSpec>,
        rung_override: Option<CloudRung>,
    ) -> bool {
        let active_look = want_clouds || self.control == CloudControl::ForceOnDataLook;
        let spec = weather_spec.unwrap_or(&self.spec);
        let rung = rung_override.unwrap_or(self.rung);
        rung == CloudRung::VolumetricC2 && active_look && spec.is_active()
    }

    /// Drops the half-resolution C2 scratch / dome / reprojection textures while keeping noise LUTs
    /// and pipelines.
    pub fn clear_c2_scratch(&mut self) {
        if let Some(c2) = self.c2_resources.as_mut() {
            c2.scratch = None;
            c2.dome = None;
            c2.reproj = None;
        }
        self.frozen_dome_anchor = None;
    }

    /// Releases all lazily allocated C1 and C2 cloud GPU textures and buffers (`0 B` retained).
    pub fn clear_gpu(&mut self) {
        self.resources = None;
        self.c2_resources = None;
        self.frozen_dome_anchor = None;
    }

    /// Reads back the half-resolution (or Cloud Dome `512 × 256`) `Rgba16Float` C2 cloud march
    /// output (`[r, g, b]` linear unit-whites, rows top to bottom) when allocated (waits for GPU:
    /// tests only).
    ///
    /// # Errors
    /// When GPU read-back fails.
    pub fn read_c2_half_res_rgb(&self, gpu: &Gpu) -> Result<Option<Vec<[f32; 3]>>, String> {
        let Some(c2) = self.c2_resources.as_ref() else { return Ok(None) };
        let tex = match self.dispatch_mode {
            CloudDispatchMode::HalfResScreen => c2.scratch.as_ref().map(|s| s.tex.raw()),
            CloudDispatchMode::CloudDome { .. } => c2.dome.as_ref().map(|d| d.tex.raw()),
            CloudDispatchMode::QuarterResReproject => c2.reproj.as_ref().map(|r| r.prev_tex.raw()),
        };
        let Some(raw_tex) = tex else { return Ok(None) };
        crate::hdr::read_rgba16float_rgb(gpu, raw_tex).map(Some)
    }

    /// Returns the C1 sky bind group when C1 is active for the current frame.
    pub(crate) fn sky_bind_group(&self, prepared: CloudsPrepared) -> Option<&wgpu::BindGroup> {
        if prepared.c1_active { self.resources.as_ref().map(|r| &r.sky_bind_group) } else { None }
    }

    /// Returns `(coverage_view, shadow_uniform, resource_gen)` when C1 or C2 clouds are active
    /// for world shadows.
    pub(crate) fn shadow_resources(
        &self,
        prepared: CloudsPrepared,
    ) -> Option<(&wgpu::TextureView, &TrackedBuffer, u64)> {
        if prepared.c2_active {
            self.c2_resources
                .as_ref()
                .map(|c2| (&c2.shadow_map_view, &c2.shadow_uniform, prepared.resource_gen))
        } else if prepared.c1_active {
            self.resources.as_ref().map(|r| (&r.coverage_view, &r.shadow_uniform, prepared.resource_gen))
        } else {
            None
        }
    }

    /// Reads back the `256 × 256` `R32Float` C2 2-D cloud transmittance map (`exp(-τ)` values, rows
    /// top to bottom) when allocated (waits for GPU: tests only).
    ///
    /// # Errors
    /// When GPU read-back fails.
    pub fn read_c2_shadow_map(&self, gpu: &Gpu) -> Result<Option<Vec<f32>>, String> {
        let Some(c2) = self.c2_resources.as_ref() else { return Ok(None) };
        gpu.read_r32float(c2.shadow_map_tex.raw()).map(Some)
    }

    /// Reads back the GPU-generated `(128³ shape, 32³ erosion)` `Rgba8Unorm` 3-D cloud noise
    /// textures when allocated (waits for GPU: tests only).
    ///
    /// # Errors
    /// When GPU read-back fails.
    /// `(128³ shape, 32³ erosion)` `Rgba8Unorm` 3-D cloud noise texel buffers.
    pub fn read_c2_noise_textures(&self, gpu: &Gpu) -> Result<Option<C2NoiseTextures>, String> {
        let Some(c2) = self.c2_resources.as_ref() else { return Ok(None) };
        let shape = read_3d_rgba8(gpu, c2.shape_tex.raw(), CLOUD_SHAPE_SIDE, "clouds shape readback")?;
        let erosion =
            read_3d_rgba8(gpu, c2.erosion_tex.raw(), CLOUD_EROSION_SIDE, "clouds erosion readback")?;
        Ok(Some((shape, erosion)))
    }

    /// Prepares GPU coverage/weather/noise textures and uniforms for the current frame, dispatching
    /// the C2 world-snapped cloud shadow map compute pass when active. Returns `(prepared,
    /// bytes_uploaded, compute_passes, dispatches)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        &mut self,
        gpu: &Gpu,
        sky_layout: &wgpu::BindGroupLayout,
        aerial_layout: &wgpu::BindGroupLayout,
        encoder: &mut wgpu::CommandEncoder,
        want_clouds: bool,
        weather_override: Option<(&CloudSpec, &CloudWindProfile)>,
        rung_override: Option<(CloudRung, CloudDispatchMode)>,
        atm: &Atmosphere,
        time: Time,
        camera: &Camera,
        pane_size: [u32; 2],
        observer_height_m: f32,
        sun_direction: [f32; 3],
        exposure_scale: f32,
        timing: &mut FrameTiming<'_>,
    ) -> (Option<CloudsPrepared>, u64, u64, u64) {
        let (spec, wind) = match weather_override {
            Some((s, w)) => (s, w),
            None => (&self.spec, &self.wind),
        };
        let (effective_rung, effective_dispatch) = rung_override.unwrap_or((self.rung, self.dispatch_mode));
        let active_look = want_clouds || self.control == CloudControl::ForceOnDataLook;
        let has_override = self
            .test_tile_override
            .as_ref()
            .is_some_and(|v| v.len() == (CLOUD_TILE_SIDE * CLOUD_TILE_SIDE) as usize);
        if effective_rung == CloudRung::Off || !active_look || (!spec.is_active() && !has_override) {
            return (None, 0, 0, 0);
        }

        let camera_world_xy = [camera.origin.x + camera.eye.x, camera.origin.y + camera.eye.y];
        let target_world = camera.origin.to_array();

        if effective_rung == CloudRung::VolumetricC2 && !has_override {
            let (c2_world_xy, c2_obs_h) = match effective_dispatch {
                CloudDispatchMode::CloudDome { .. } => {
                    if self.control == CloudControl::DisableDomeRemarch {
                        *self.frozen_dome_anchor.get_or_insert((camera_world_xy, observer_height_m))
                    } else {
                        self.frozen_dome_anchor = None;
                        cloud_dome_quantize_anchor(camera_world_xy, observer_height_m, spec.altitude_m)
                    }
                }
                CloudDispatchMode::HalfResScreen | CloudDispatchMode::QuarterResReproject => {
                    self.frozen_dome_anchor = None;
                    (camera_world_xy, observer_height_m)
                }
            };
            let cpu_c2 = CloudC2Cpu::build_layout(
                spec,
                wind,
                atm,
                time,
                c2_world_xy,
                c2_obs_h,
                sun_direction,
                exposure_scale,
                self.control,
            );
            let mut uploaded = 0u64;
            let mut noise_passes = 0u64;
            let mut noise_dispatches = 0u64;
            if self.c2_resources.is_none() {
                cav_prof::count!(work, "gpu.buffers_created", 8);
                self.c2_resources = Some(CloudsC2Resources::new(gpu, aerial_layout, encoder, timing));
                self.resource_gen = self.resource_gen.wrapping_add(1);
                noise_passes = 1;
                noise_dispatches = 2;
            }
            let c2 = self.c2_resources.as_mut().expect("allocated above");

            let weather_key = TileKey::of(spec, None);
            if c2.last_weather_key.as_ref() != Some(&weather_key) {
                let bytes = build_weather_map(spec);
                gpu.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: c2.weather_tex.raw(),
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(CLOUD_TILE_SIDE * 4),
                        rows_per_image: Some(CLOUD_TILE_SIDE),
                    },
                    wgpu::Extent3d {
                        width: CLOUD_TILE_SIDE,
                        height: CLOUD_TILE_SIDE,
                        depth_or_array_layers: 1,
                    },
                );
                c2.last_weather_key = Some(weather_key.clone());
                uploaded += bytes.len() as u64;
            }

            let (fast_dome_slice, max_fine_steps) = match effective_dispatch {
                CloudDispatchMode::CloudDome { .. } => (false, CLOUD_MAX_FINE_STEPS),
                CloudDispatchMode::HalfResScreen | CloudDispatchMode::QuarterResReproject => {
                    (false, CLOUD_MAX_FINE_STEPS)
                }
            };
            let march_u =
                CloudC2Uniform::of(&cpu_c2, camera, pane_size, self.control, fast_dome_slice, max_fine_steps);
            if c2.last_march_uniform != Some(march_u) {
                tracked::write_buffer(gpu, &c2.march_uniform, 0, bytemuck::bytes_of(&march_u));
                c2.last_march_uniform = Some(march_u);
                uploaded += size_of::<CloudC2Uniform>() as u64;
            }

            let shadow_map_cpu = CloudShadowMapCpu::layout_with_anchor(
                spec,
                &cpu_c2,
                c2_world_xy,
                camera_world_xy,
                target_world,
                self.control,
            );
            let shadow_u = CloudShadowUniform::of_c2(&shadow_map_cpu);

            let lat_horiz = cloud_dome_horizon_lat(cpu_c2.ground_radius_m, cpu_c2.observer_height_m);
            c2.pending_lat_horiz = lat_horiz;
            c2.pending_base_altitude_m = cpu_c2.base_altitude_m;
            c2.pending_observer_height_m = observer_height_m;
            if let CloudDispatchMode::CloudDome { slices } = effective_dispatch {
                let slices_norm = slices.max(1);
                let wk = c2.last_weather_key.clone().expect("set above");
                let mid_alt = f64::from(cpu_c2.base_altitude_m + 0.5 * cpu_c2.thickness_m);
                let vel = wind.velocity_at_altitude_m(mid_alt);
                let scaled_vel = [vel[0] * spec.wind_scale, vel[1] * spec.wind_scale];
                c2.pending_dome_slices = slices_norm;
                c2.pending_time_s = time.seconds();
                c2.pending_wind_speed_mps =
                    (scaled_vel[0] * scaled_vel[0] + scaled_vel[1] * scaled_vel[1]).sqrt() as f32;
                c2.pending_hard_key = Some(DomeHardKey::of(
                    wk.clone(),
                    slices_norm,
                    lat_horiz,
                    c2_world_xy,
                    c2_obs_h,
                    &march_u,
                ));
                c2.pending_dome_key = Some(DomeCacheKey::of(wk, slices_norm, lat_horiz, &march_u));
            } else {
                c2.pending_dome_key = None;
                c2.pending_hard_key = None;
            }
            if c2.last_shadow_uniform != Some(shadow_u) {
                tracked::write_buffer(gpu, &c2.shadow_uniform, 0, bytemuck::bytes_of(&shadow_u));
                c2.last_shadow_uniform = Some(shadow_u);
                uploaded += size_of::<CloudShadowUniform>() as u64;
            }

            let shadow_map_u = CloudShadowMapUniform::of(&shadow_map_cpu);
            if c2.last_shadow_map_uniform != Some(shadow_map_u) {
                tracked::write_buffer(gpu, &c2.shadow_map_uniform, 0, bytemuck::bytes_of(&shadow_map_u));
                c2.last_shadow_map_uniform = Some(shadow_map_u);
                uploaded += size_of::<CloudShadowMapUniform>() as u64;
            }

            let mut compute_passes = 0u64;
            let mut dispatches = 0u64;
            let shadow_map_key = ShadowMapCacheKey::of(&weather_key, &shadow_map_u, &march_u);
            if c2.last_shadow_map_key.as_ref() != Some(&shadow_map_key) {
                let groups = CLOUD_SHADOW_MAP_SIDE.div_ceil(8);
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("clouds shadow map"),
                    timestamp_writes: timing.compute_writes("gpu.clouds.shadow"),
                });
                cpass.set_pipeline(&c2.shadow_map_pipeline);
                cpass.set_bind_group(0, &c2.march_bg_0, &[]);
                cpass.set_bind_group(1, &c2.shadow_map_bg_1, &[]);
                cpass.dispatch_workgroups(groups, groups, 1);
                c2.last_shadow_map_key = Some(shadow_map_key);
                compute_passes = 1;
                dispatches = 1;
            }

            return (
                Some(CloudsPrepared {
                    c1_active: false,
                    c2_active: true,
                    resource_gen: self.resource_gen,
                    dispatch_mode: effective_dispatch,
                }),
                uploaded,
                compute_passes + noise_passes,
                dispatches + noise_dispatches,
            );
        }

        let mut cpu_c1 = CloudC1Cpu::build_params(
            spec,
            wind,
            atm,
            time,
            camera_world_xy,
            target_world,
            observer_height_m,
            sun_direction,
            exposure_scale,
            self.control,
        );
        if has_override {
            cpu_c1.enabled = true;
        }

        if self.resources.is_none() {
            cav_prof::count!(work, "gpu.buffers_created", 2);
            self.resource_gen = self.resource_gen.wrapping_add(1);
            let coverage_tex = tracked::texture(
                gpu,
                K::Other,
                &wgpu::TextureDescriptor {
                    label: Some("clouds c1 coverage"),
                    size: wgpu::Extent3d {
                        width: CLOUD_TILE_SIDE,
                        height: CLOUD_TILE_SIDE,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
            );
            let coverage_view = coverage_tex.raw().create_view(&wgpu::TextureViewDescriptor::default());
            let sky_uniform = tracked::buffer(
                gpu,
                K::Globals,
                "clouds c1 sky uniform",
                size_of::<CloudC1Uniform>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let shadow_uniform = tracked::buffer(
                gpu,
                K::Globals,
                "clouds c1 shadow uniform",
                size_of::<CloudShadowUniform>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let sky_bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("clouds c1 sky"),
                layout: sky_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: sky_uniform.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&coverage_view),
                    },
                ],
            });
            self.resources = Some(CloudsGpuResources {
                coverage_tex,
                coverage_view,
                sky_uniform,
                shadow_uniform,
                sky_bind_group,
                last_tile_key: None,
                last_sky_uniform: None,
                last_shadow_uniform: None,
            });
        }

        let res = self.resources.as_mut().expect("allocated above");
        let mut uploaded = 0u64;

        let tile_key = TileKey::of(spec, self.test_tile_override.as_deref());
        if res.last_tile_key.as_ref() != Some(&tile_key) {
            let owned;
            let bytes: &[u8] = if let Some(ov) = &self.test_tile_override
                && ov.len() == (CLOUD_TILE_SIDE * CLOUD_TILE_SIDE) as usize
            {
                ov.as_slice()
            } else {
                owned = cav_core::clouds::build_coverage_tile(spec);
                &owned
            };
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: res.coverage_tex.raw(),
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(CLOUD_TILE_SIDE),
                    rows_per_image: Some(CLOUD_TILE_SIDE),
                },
                wgpu::Extent3d { width: CLOUD_TILE_SIDE, height: CLOUD_TILE_SIDE, depth_or_array_layers: 1 },
            );
            res.last_tile_key = Some(tile_key);
            uploaded += bytes.len() as u64;
        }

        let sky_u = CloudC1Uniform::of(&cpu_c1);
        if res.last_sky_uniform != Some(sky_u) {
            tracked::write_buffer(gpu, &res.sky_uniform, 0, bytemuck::bytes_of(&sky_u));
            res.last_sky_uniform = Some(sky_u);
            uploaded += size_of::<CloudC1Uniform>() as u64;
        }

        let shadow_u = CloudShadowUniform::of(&cpu_c1, self.control);
        if res.last_shadow_uniform != Some(shadow_u) {
            tracked::write_buffer(gpu, &res.shadow_uniform, 0, bytemuck::bytes_of(&shadow_u));
            res.last_shadow_uniform = Some(shadow_u);
            uploaded += size_of::<CloudShadowUniform>() as u64;
        }

        (
            Some(CloudsPrepared {
                c1_active: true,
                c2_active: false,
                resource_gen: self.resource_gen,
                dispatch_mode: effective_dispatch,
            }),
            uploaded,
            0,
            0,
        )
    }

    /// Encodes the Cloud Dome compute march (`"clouds dome march"`) before `"scene"`, returning
    /// `(passes, dispatches, bytes_uploaded)`.
    pub(crate) fn encode_dome_march(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        aerial_layout: &wgpu::BindGroupLayout,
        timing: &mut FrameTiming<'_>,
    ) -> (u64, u64, u64) {
        let Some(c2) = self.c2_resources.as_mut() else {
            return (0, 0, 0);
        };
        c2.scratch = None;
        c2.reproj = None;
        if c2.dome.is_none() {
            c2.dome =
                Some(CloudsDomeState::new(gpu, &c2.march_layout_0, &c2.march_depth_layout, aerial_layout));
        }
        let dome = c2.dome.as_mut().expect("allocated above");
        let slices = c2.pending_dome_slices.max(1);
        let sub_samples =
            if slices >= CLOUD_DOME_SLICES_MAX { slices.div_ceil(CLOUD_DOME_SLICES_MAX).max(4) } else { 1 };
        let mut uploaded = 0u64;
        let mut passes = 0u64;
        let mut draws = 0u64;

        let hard_reset = dome.last_hard_key.as_ref() != c2.pending_hard_key.as_ref()
            || dome_time_jumped(dome.last_time_s, c2.pending_time_s, c2.pending_wind_speed_mps);
        if hard_reset {
            dome.completed_slices = 0;
            dome.next_slice = 0;
            dome.last_dome_key = None;
        }

        let need_march = hard_reset
            || dome.completed_slices < CLOUD_DOME_SLICES_MAX
            || dome.last_dome_key.as_ref() != c2.pending_dome_key.as_ref();
        if need_march {
            let params_key = (sub_samples, c2.pending_lat_horiz.to_bits());
            if dome.last_march_params != Some(params_key) {
                for s in 0..CLOUD_DOME_SLICES_MAX {
                    let u = CloudDomeMarchUniform {
                        params: [s, sub_samples, CLOUD_DOME_WIDTH, CLOUD_DOME_HEIGHT],
                        horizon: [c2.pending_lat_horiz, 0.0, 0.0, 0.0],
                    };
                    tracked::write_buffer(
                        gpu,
                        &dome.march_uniform,
                        u64::from(s) * DOME_UNIFORM_STRIDE,
                        bytemuck::bytes_of(&u),
                    );
                }
                dome.last_march_params = Some(params_key);
                uploaded += u64::from(CLOUD_DOME_SLICES_MAX) * size_of::<CloudDomeMarchUniform>() as u64;
            }

            let (start_slice, batch) = if slices >= CLOUD_DOME_SLICES_MAX {
                dome.completed_slices = CLOUD_DOME_SLICES_MAX;
                dome.next_slice = 0;
                (0u32, CLOUD_DOME_SLICES_MAX)
            } else if dome.completed_slices < CLOUD_DOME_SLICES_MAX {
                let start = dome.next_slice;
                let batch = slices.min(CLOUD_DOME_SLICES_MAX - dome.completed_slices);
                dome.completed_slices += batch;
                dome.next_slice = (start + batch) & (CLOUD_DOME_SLICES_MAX - 1);
                (start, batch)
            } else {
                let start = dome.next_slice;
                let batch = slices;
                dome.next_slice = (start + batch) & (CLOUD_DOME_SLICES_MAX - 1);
                (start, batch)
            };

            let wg_x = (CLOUD_DOME_WIDTH / 4).div_ceil(8);
            let wg_y = (CLOUD_DOME_HEIGHT / 4).div_ceil(8);
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("clouds dome march"),
                    timestamp_writes: timing.compute_writes("gpu.clouds.march"),
                });
                cpass.set_pipeline(&dome.march_pipeline);
                cpass.set_bind_group(0, &c2.march_bg_0, &[]);
                for i in 0..batch {
                    let s = (start_slice + i) & (CLOUD_DOME_SLICES_MAX - 1);
                    cpass.set_bind_group(1, &dome.march_bg_1, &[(u64::from(s) * DOME_UNIFORM_STRIDE) as u32]);
                    cpass.dispatch_workgroups(wg_x, wg_y, 1);
                }
            }
            dome.last_hard_key = c2.pending_hard_key.clone();
            dome.last_time_s = Some(c2.pending_time_s);
            dome.last_dome_key = c2.pending_dome_key.clone();
            passes += 1;
            draws += u64::from(batch);
        }
        (passes, draws, uploaded)
    }

    /// Encodes the C2 volumetric march + composite according to [`Self::dispatch_mode`]
    /// (`CloudDome`, `HalfResScreen`, or `QuarterResReproject`), returning
    /// `(passes, draws, bytes_uploaded)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_c2(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        dispatch_mode: CloudDispatchMode,
        camera: &Camera,
        pane_size: [u32; 2],
        resolved_depth_view: &wgpu::TextureView,
        bg_cache: Option<&crate::renderer::PaneBindGroupCache>,
        aerial_group: &wgpu::BindGroup,
        aerial_layout: &wgpu::BindGroupLayout,
        scene_target_view: &wgpu::TextureView,
        hdr_samples: Option<u32>,
        tone_in_comp: bool,
        timing: &mut FrameTiming<'_>,
    ) -> (u64, u64, u64) {
        let Some(c2) = self.c2_resources.as_mut() else {
            return (0, 0, 0);
        };
        let full_w = pane_size[0].max(1);
        let full_h = pane_size[1].max(1);

        match dispatch_mode {
            CloudDispatchMode::CloudDome { .. } => {
                let (passes_m, draws_m, up_m) = self.encode_dome_march(gpu, encoder, aerial_layout, timing);
                let c2 = self.c2_resources.as_mut().expect("allocated above");
                let dome = c2.dome.as_mut().expect("allocated above");
                let completed_slices = dome.completed_slices.max(1);
                let mut uploaded = up_m;
                let mut passes = passes_m;
                let mut draws = draws_m;

                let dc_u = CloudDomeCompositeUniform::of(
                    camera,
                    pane_size,
                    c2.pending_observer_height_m,
                    c2.pending_lat_horiz,
                    c2.pending_base_altitude_m,
                    completed_slices,
                    tone_in_comp,
                    self.control,
                );
                if dome.last_comp_uniform != Some(dc_u) {
                    tracked::write_buffer(gpu, &dome.comp_uniform, 0, bytemuck::bytes_of(&dc_u));
                    dome.last_comp_uniform = Some(dc_u);
                    uploaded += size_of::<CloudDomeCompositeUniform>() as u64;
                }

                let comp_bg_1 = crate::renderer::resolve_pane_bg(
                    bg_cache,
                    crate::renderer::PaneBgKind::CloudsC2MarchDepth,
                    Some(&c2.stamp),
                    None,
                    0,
                    || {
                        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("clouds dome comp depth"),
                            layout: &c2.march_depth_layout,
                            entries: &[wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                            }],
                        })
                    },
                );
                let comp_pipe = if let Some(samples) = hdr_samples {
                    if dome.comp_hdr.as_ref().is_none_or(|(s, _)| *s != samples) {
                        dome.comp_hdr = Some((
                            samples,
                            make_dome_comp_pipeline(
                                &gpu.device,
                                &dome.comp_pipeline_layout,
                                &dome.comp_module,
                                HDR_FORMAT,
                                samples,
                            ),
                        ));
                    }
                    &dome.comp_hdr.as_ref().expect("populated above").1
                } else {
                    &dome.comp_display
                };
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("clouds dome composite"),
                        timestamp_writes: timing.render_writes("gpu.clouds.composite"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: scene_target_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    pass.set_pipeline(comp_pipe);
                    pass.set_bind_group(0, &dome.comp_bg_0, &[]);
                    pass.set_bind_group(1, comp_bg_1.as_ref(), &[]);
                    pass.set_bind_group(2, aerial_group, &[]);
                    pass.draw(0..3, 0..1);
                }
                passes += 1;
                draws += 1;
                (passes, draws, uploaded)
            }
            CloudDispatchMode::HalfResScreen => {
                c2.dome = None;
                c2.reproj = None;
                let half = [full_w.div_ceil(2), full_h.div_ceil(2)];
                if c2.scratch.as_ref().is_none_or(|s| s.size != half) {
                    c2.scratch = Some(CloudsC2Scratch::new(gpu, pane_size));
                }

                let comp_u = CloudCompositeUniform {
                    params: [
                        1.0 / (full_w as f32),
                        1.0 / (full_h as f32),
                        if tone_in_comp { 1.0 } else { 0.0 },
                        0.0,
                    ],
                };
                let mut uploaded = 0u64;
                if c2.last_comp_uniform != Some(comp_u) {
                    tracked::write_buffer(gpu, &c2.comp_uniform, 0, bytemuck::bytes_of(&comp_u));
                    c2.last_comp_uniform = Some(comp_u);
                    uploaded += size_of::<CloudCompositeUniform>() as u64;
                }

                let march_bg_1 = crate::renderer::resolve_pane_bg(
                    bg_cache,
                    crate::renderer::PaneBgKind::CloudsC2MarchDepth,
                    Some(&c2.stamp),
                    None,
                    0,
                    || {
                        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("clouds c2 march depth"),
                            layout: &c2.march_depth_layout,
                            entries: &[wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                            }],
                        })
                    },
                );

                let scratch = c2.scratch.as_ref().expect("allocated above");
                let scratch_view = &scratch.view;
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("clouds march"),
                        timestamp_writes: timing.render_writes("gpu.clouds.march"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: scratch_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    pass.set_pipeline(&c2.march_pipeline);
                    pass.set_bind_group(0, &c2.march_bg_0, &[]);
                    pass.set_bind_group(1, march_bg_1.as_ref(), &[]);
                    pass.set_bind_group(2, aerial_group, &[]);
                    pass.draw(0..3, 0..1);
                }

                let comp_bg = crate::renderer::resolve_pane_bg(
                    bg_cache,
                    crate::renderer::PaneBgKind::CloudsC2Composite,
                    Some(&c2.stamp),
                    Some(&scratch.stamp),
                    0,
                    || {
                        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("clouds c2 composite"),
                            layout: &c2.comp_layout,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: c2.comp_uniform.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::TextureView(scratch_view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                                },
                            ],
                        })
                    },
                );
                let comp_pipe = if let Some(samples) = hdr_samples {
                    if c2.comp_hdr.as_ref().is_none_or(|(s, _)| *s != samples) {
                        c2.comp_hdr = Some((
                            samples,
                            make_c2_comp_pipeline(
                                &gpu.device,
                                &c2.comp_pipeline_layout,
                                &c2.comp_module,
                                HDR_FORMAT,
                                samples,
                            ),
                        ));
                    }
                    &c2.comp_hdr.as_ref().expect("populated above").1
                } else {
                    &c2.comp_display
                };

                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("clouds composite"),
                        timestamp_writes: timing.render_writes("gpu.clouds.composite"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: scene_target_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    pass.set_pipeline(comp_pipe);
                    pass.set_bind_group(0, comp_bg.as_ref(), &[]);
                    pass.draw(0..3, 0..1);
                }
                (2, 2, uploaded)
            }
            CloudDispatchMode::QuarterResReproject => {
                c2.scratch = None;
                c2.dome = None;
                let half = [full_w.div_ceil(2), full_h.div_ceil(2)];
                if c2.reproj.as_ref().is_none_or(|r| r.size != half) {
                    c2.reproj = Some(CloudsReprojectState::new(
                        gpu,
                        pane_size,
                        &c2.march_layout_0,
                        &c2.march_depth_layout,
                        aerial_layout,
                    ));
                }
                let reproj = c2.reproj.as_mut().expect("allocated above");

                let comp_u = CloudCompositeUniform {
                    params: [
                        1.0 / (full_w as f32),
                        1.0 / (full_h as f32),
                        if tone_in_comp { 1.0 } else { 0.0 },
                        0.0,
                    ],
                };
                let mut uploaded = 0u64;
                if c2.last_comp_uniform != Some(comp_u) {
                    tracked::write_buffer(gpu, &c2.comp_uniform, 0, bytemuck::bytes_of(&comp_u));
                    c2.last_comp_uniform = Some(comp_u);
                    uploaded += size_of::<CloudCompositeUniform>() as u64;
                }

                let curr_origin = camera.origin.to_array();
                let (prev_vp, delta_origin, has_prev) = match reproj.prev_view_proj {
                    Some((vp, prev_o)) => (
                        vp,
                        [
                            (curr_origin[0] - prev_o[0]) as f32,
                            (curr_origin[1] - prev_o[1]) as f32,
                            (curr_origin[2] - prev_o[2]) as f32,
                            0.0,
                        ],
                        1u32,
                    ),
                    None => (camera.view_proj.to_f32(), [0.0; 4], 0u32),
                };
                let reproj_u = CloudReprojectUniform {
                    prev_view_proj: prev_vp,
                    delta_origin,
                    params: [reproj.frame_idx & 15, has_prev, 0, 0],
                };
                tracked::write_buffer(gpu, &reproj.uniform, 0, bytemuck::bytes_of(&reproj_u));
                uploaded += size_of::<CloudReprojectUniform>() as u64;

                let phase = (reproj.frame_idx & 1) as usize;
                let march_bg_1 = crate::renderer::resolve_pane_bg(
                    bg_cache,
                    crate::renderer::PaneBgKind::CloudsC2MarchDepth,
                    Some(&c2.stamp),
                    None,
                    0,
                    || {
                        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("clouds reproj depth"),
                            layout: &c2.march_depth_layout,
                            entries: &[wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                            }],
                        })
                    },
                );
                let reproj_bg_3 = &reproj.reproj_bg_3[phase];

                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("clouds reproj march"),
                        timestamp_writes: timing.render_writes("gpu.clouds.march"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &reproj.curr_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    pass.set_pipeline(&reproj.pipeline);
                    pass.set_bind_group(0, &c2.march_bg_0, &[]);
                    pass.set_bind_group(1, march_bg_1.as_ref(), &[]);
                    pass.set_bind_group(2, aerial_group, &[]);
                    pass.set_bind_group(3, reproj_bg_3, &[]);
                    pass.draw(0..3, 0..1);
                }

                let comp_bg = crate::renderer::resolve_pane_bg(
                    bg_cache,
                    crate::renderer::PaneBgKind::CloudsReprojComposite,
                    Some(&c2.stamp),
                    Some(&reproj.stamp),
                    phase as u64,
                    || {
                        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("clouds reproj composite"),
                            layout: &c2.comp_layout,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: c2.comp_uniform.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::TextureView(&reproj.curr_view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                                },
                            ],
                        })
                    },
                );
                let comp_pipe = if let Some(samples) = hdr_samples {
                    if c2.comp_hdr.as_ref().is_none_or(|(s, _)| *s != samples) {
                        c2.comp_hdr = Some((
                            samples,
                            make_c2_comp_pipeline(
                                &gpu.device,
                                &c2.comp_pipeline_layout,
                                &c2.comp_module,
                                HDR_FORMAT,
                                samples,
                            ),
                        ));
                    }
                    &c2.comp_hdr.as_ref().expect("populated above").1
                } else {
                    &c2.comp_display
                };

                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("clouds composite"),
                        timestamp_writes: timing.render_writes("gpu.clouds.composite"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: scene_target_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    pass.set_pipeline(comp_pipe);
                    pass.set_bind_group(0, comp_bg.as_ref(), &[]);
                    pass.draw(0..3, 0..1);
                }

                std::mem::swap(&mut reproj.prev_tex, &mut reproj.curr_tex);
                std::mem::swap(&mut reproj.prev_view, &mut reproj.curr_view);
                reproj.prev_view_proj = Some((camera.view_proj.to_f32(), curr_origin));
                reproj.frame_idx = reproj.frame_idx.wrapping_add(1);
                (2, 2, uploaded)
            }
        }
    }
}

fn read_3d_rgba8(gpu: &Gpu, texture: &wgpu::Texture, side: u32, label: &str) -> Result<Vec<u8>, String> {
    let row_bytes = side * 4;
    let padded_row = row_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let slice_bytes = u64::from(padded_row) * u64::from(side);
    let total_bytes = slice_bytes * u64::from(side);
    let staging = tracked::buffer(
        gpu,
        K::Readback,
        label,
        total_bytes,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    );
    let mut encoder =
        gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: staging.raw(),
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(side),
            },
        },
        wgpu::Extent3d { width: side, height: side, depth_or_array_layers: side },
    );
    gpu.queue.submit([encoder.finish()]);
    let raw = gpu.read_buffer(staging.raw())?;
    drop(staging);

    let mut out = Vec::with_capacity((side * side * side * 4) as usize);
    for z in 0..side {
        let z_off = u64::from(z) * slice_bytes;
        for y in 0..side {
            let start = (z_off + u64::from(y) * u64::from(padded_row)) as usize;
            out.extend_from_slice(&raw[start..start + row_bytes as usize]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_wgsl(src: &str) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(src).map_err(|e| e.emit_to_string(src))?;
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator.validate(&module).map_err(|e| e.emit_to_string_with_path(src, "clouds.wgsl"))?;
        Ok(())
    }

    fn count_texture_fetches(wgsl: &str) -> usize {
        wgsl.matches("textureLoad(").count() + wgsl.matches("textureSample").count()
    }

    /// `C1-3`: Both C1 shaders use at most 1 texture fetch per pixel (`0` `textureSample`), validate
    /// cleanly under `naga`, and are listed in `xtask/src/web.rs`'s `WGSL_MODULES`.
    #[test]
    fn c1_3_shaders_cost_at_most_one_texture_fetch_and_validate() {
        assert_eq!(size_of::<CloudC1Uniform>(), 96);
        assert_eq!(size_of::<CloudShadowUniform>(), 64);

        let sky_wgsl = sky_source();
        let shadow_wgsl = shadow_source();
        assert_eq!(count_texture_fetches(sky_wgsl), 1, "clouds_c1.wgsl must use 1 fetch/px");
        assert_eq!(sky_wgsl.matches("textureSample").count(), 0, "no textureSample in clouds_c1.wgsl");
        assert_eq!(count_texture_fetches(shadow_wgsl), 1, "clouds_shadow.wgsl must use 1 fetch/px");
        assert_eq!(shadow_wgsl.matches("textureSample").count(), 0, "no textureSample in clouds_shadow.wgsl");

        assert_eq!(validate_wgsl(crate::sky::shader_source()), Ok(()));
        assert_eq!(validate_wgsl(&crate::world::render_source()), Ok(()));

        // Paired failing control: adding a second fetch violates the 1-fetch/px budget.
        let with_extra = format!("{sky_wgsl}\n// textureLoad(cloud_coverage_tex, vec2<i32>(0), 0)");
        assert!(count_texture_fetches(&with_extra) > 1);
    }

    /// `C2-4` & `CS-4`: C2 march, shadow-map, & composite WGSL shaders validate in `naga`, use core
    /// WebGPU `textureLoad` only (`0` `textureSample`), and match Rust uniform sizes & constants.
    #[test]
    fn c2_wgsl_validates_in_naga_and_matches_rust_constants() {
        assert_eq!(size_of::<CloudC2Uniform>(), 288);
        assert_eq!(size_of::<CloudCompositeUniform>(), 16);
        assert_eq!(size_of::<CloudShadowMapUniform>(), 48);

        let march_src = march_shader_source();
        let comp_src = composite_shader_source();
        let shadow_map_src = shadow_map_shader_source();
        let dome_march_src = dome_march_shader_source();
        let dome_comp_src = dome_composite_shader_source();
        let reproj_src = reproject_shader_source();
        assert_eq!(validate_wgsl(march_src), Ok(()));
        assert_eq!(validate_wgsl(comp_src), Ok(()));
        assert_eq!(validate_wgsl(shadow_map_src), Ok(()));
        assert_eq!(validate_wgsl(dome_march_src), Ok(()));
        assert_eq!(validate_wgsl(dome_comp_src), Ok(()));
        assert_eq!(validate_wgsl(reproj_src), Ok(()));
        assert_eq!(march_src.matches("textureSample(").count(), 0, "core WebGPU only");
        assert_eq!(comp_src.matches("textureSample").count(), 0, "core WebGPU only");
        assert_eq!(shadow_map_src.matches("textureSample(").count(), 0, "core WebGPU only");
        assert_eq!(dome_march_src.matches("textureSample(").count(), 0, "core WebGPU only");
        assert_eq!(dome_comp_src.matches("textureSample").count(), 0, "core WebGPU only");
        assert_eq!(reproj_src.matches("textureSample(").count(), 0, "core WebGPU only");
        assert_eq!(march_src.matches("textureSampleLevel(").count(), 2, "hardware trilinear shape+erosion");
        assert_eq!(
            shadow_map_src.matches("textureSampleLevel(").count(),
            2,
            "hardware trilinear shape+erosion"
        );
        assert_eq!(
            dome_march_src.matches("textureSampleLevel(").count(),
            2,
            "hardware trilinear shape+erosion"
        );
        assert_eq!(reproj_src.matches("textureSampleLevel(").count(), 2, "hardware trilinear shape+erosion");
        assert_eq!(size_of::<CloudDomeMarchUniform>(), 32);
        assert_eq!(size_of::<CloudDomeCompositeUniform>(), 112);
        assert_eq!(size_of::<CloudReprojectUniform>(), 96);

        let common_only = include_str!("clouds_common.wgsl");
        assert!(common_only.contains(&format!("const C2_SHAPE_SIDE: i32 = {CLOUD_SHAPE_SIDE};")));
        assert!(common_only.contains(&format!("const C2_EROSION_SIDE: i32 = {CLOUD_EROSION_SIDE};")));
        assert!(common_only.contains(&format!("const C2_WEATHER_SIDE: i32 = {CLOUD_TILE_SIDE};")));

        // Paired failing control: removing `aerial.wgsl` leaves `aerial_is_on` unresolved.
        let without_aerial = march_src.replace(include_str!("aerial.wgsl"), "");
        assert!(validate_wgsl(&without_aerial).is_err());

        // Paired failing control: removing `clouds_common.wgsl` leaves `c2_sample_cheap_mode` unresolved.
        let without_common = shadow_map_src.replace(common_only, "");
        assert!(validate_wgsl(&without_common).is_err());
    }

    #[test]
    fn cloud_dome_composite_step_size_and_hard_key_invariance() {
        let view = cav_sim::ViewSpec::framing(
            &cav_sim::SceneSpec::room(),
            cav_sim::NamedView::Iso,
            cav_sim::Projection::Perspective,
            cav_sim::DrawStyle::Shaded,
        );
        let cam = Camera::new(&view, 16.0 / 9.0);
        for (completed, expected_step) in [(1, 4), (2, 4), (3, 4), (4, 2), (12, 2), (15, 2), (16, 1)] {
            let u = CloudDomeCompositeUniform::of(
                &cam,
                [1280, 720],
                4.0,
                0.0,
                1200.0,
                completed,
                false,
                CloudControl::None,
            );
            assert_eq!(u.grid[2], expected_step, "completed={completed} must use step_size={expected_step}");
        }

        let spec = CloudSpec::fair_weather_cumulus();
        let tile = TileKey::of(&spec, None);
        let mut base = CloudC2Uniform {
            cam_forward: [0.0; 4],
            cam_right: [0.0; 4],
            cam_up: [0.0; 4],
            eye_far: [0.0; 4],
            ortho_right: [0.0; 4],
            ortho_up: [0.0; 4],
            shell: [1200.0, 600.0, 6_371_000.0, 4.0],
            pitch_dom: [80.0, 80.0, 30.0, 4096.0],
            basis_orig: [1.0, 0.0, 0.125, 0.25],
            shear_ext: [0.01, 0.02, 1600.0, 0.04],
            boil: [0.1, 0.2, 0.3, 0.4],
            sun_albedo: [0.0, 0.6, 0.8, 0.9],
            sun_irrad: [20.0, 19.0, 17.0, 0.5],
            sky_top: [1.0, 1.5, 2.5, 0.6],
            sky_bot: [0.6, 0.7, 0.9, 0.7],
            phase_wren: [0.6, -0.2, 0.7, 0.8],
            dims: [1280, 720, 640, 360],
            counts: [0, 1, CLOUD_MAX_FINE_STEPS, 4],
        };
        let hk_a = DomeHardKey::of(tile.clone(), 1, 0.0, [0.0, 0.0], 4.0, &base);
        // Wind drift & boil modulation advance cleanly across frames without forcing a hard dome reset.
        base.basis_orig[2] = 0.375;
        base.basis_orig[3] = 0.875;
        base.boil = [0.5, 0.6, 0.7, 0.8];
        let hk_b = DomeHardKey::of(tile.clone(), 1, 0.0, [0.0, 0.0], 4.0, &base);
        assert_eq!(hk_a, hk_b, "DomeHardKey must ignore steady wind/boil evolution");

        // Changing quantized anchor, sun direction, or counts[2..4] must trigger a hard reset.
        let hk_c = DomeHardKey::of(tile.clone(), 1, 0.0, [50.0, 0.0], 4.0, &base);
        assert_ne!(hk_a, hk_c);
        base.sun_albedo[2] = 0.5;
        let hk_d = DomeHardKey::of(tile.clone(), 1, 0.0, [0.0, 0.0], 4.0, &base);
        assert_ne!(hk_b, hk_d);
        base.counts[2] = 32;
        let hk_e = DomeHardKey::of(tile.clone(), 1, 0.0, [0.0, 0.0], 4.0, &base);
        assert_ne!(hk_d, hk_e);
        base.counts[3] = 2;
        let hk_f = DomeHardKey::of(tile, 1, 0.0, [0.0, 0.0], 4.0, &base);
        assert_ne!(hk_e, hk_f);

        // Slow frames (> 0.5 s at modest wind) keep accumulating slices; backward/non-finite/wind-jump seeks reset.
        assert!(!dome_time_jumped(Some(10.0), 11.5, 5.0));
        assert!(dome_time_jumped(Some(10.0), 9.9, 5.0));
        assert!(dome_time_jumped(Some(10.0), f64::NAN, 5.0));
        assert!(dome_time_jumped(Some(10.0), 20.0, 10.0));

        // Single-shot/complete draws (draw_complete / cav render) must render full 16 slices (512 x 256).
        assert_eq!(
            sky_cloud_rung_override(cav_sim::CloudRungSpec::Dome, true),
            (CloudRung::VolumetricC2, CloudDispatchMode::CloudDome { slices: CLOUD_DOME_SLICES_MAX })
        );
        assert_eq!(
            sky_cloud_rung_override(cav_sim::CloudRungSpec::Dome, false),
            (CloudRung::VolumetricC2, CloudDispatchMode::CloudDome { slices: 1 })
        );
    }

    #[test]
    fn c2_noise_compute_wgsl_validates_in_naga_and_matches_cpu_math() {
        let noise_src = noise_shader_source();
        assert_eq!(validate_wgsl(noise_src), Ok(()));
        assert!(noise_src.contains("texture_storage_3d<rgba8unorm, write>"));
        assert_eq!(noise_src.matches("textureSample").count(), 0, "core WebGPU compute only");
        assert!(!noise_src.contains("enable "), "must not require WGSL extensions");
        assert!(!noise_src.contains("read_write"), "must use write-only storage textures");
        assert!(noise_src.contains("@workgroup_size(4, 4, 4)"));
        assert!(noise_src.contains("@workgroup_size(2, 2, 2)"));
        assert!(noise_src.contains("min_dz2 >= min_d2"));
        assert!(!noise_src.contains("oz2 >= min_d2"), "must use exact min_dz bounds, never oz2");

        // Adversarial counterexample check for `fpos = (0.5, 0.9, 0.1)` and `(0.5, 0.9, 0.9)`:
        // `min_dz` / `min_dy` pruning must match an unpruned 27-cell brute-force oracle bit-for-bit,
        // whereas naive `oz2` / `oyz2` pruning would skip a closer neighbor cell.
        let mut pts_adv = [[0.5_f32, 0.5, 0.5]; 27];
        pts_adv[0] = [0.5, 0.95, 0.95]; // (dx=0,dy=0,dz=0): near corner when fpos=(0.5,0.9,0.1)
        pts_adv[2 * 9 + 2 * 3] = [0.5, 0.05, 0.05]; // (dx=0,dy=2,dz=2): near corner when fpos=(0.5,0.9,0.9)
        pts_adv[2 * 9 + 1] = [0.5, 0.05, 0.95]; // (dx=1,dy=0,dz=2): near corner when fpos=(0.5,0.9,0.9)
        pts_adv[3 + 1] = [0.5, 0.95, 0.05]; // (dx=1,dy=1,dz=0)
        for fpos in [[0.5_f32, 0.9, 0.1], [0.5_f32, 0.9, 0.9]] {
            let mut brute = 4.0_f32;
            for dz_i in 0..3_usize {
                let oz = dz_i as f32 - 1.0 - fpos[2];
                for dy_i in 0..3_usize {
                    let oy = dy_i as f32 - 1.0 - fpos[1];
                    for dx_i in 0..3_usize {
                        let ox = dx_i as f32 - 1.0 - fpos[0];
                        let pt = pts_adv[dz_i * 9 + dy_i * 3 + dx_i];
                        let d2 = (pt[0] + ox).powi(2) + (pt[1] + oy).powi(2) + (pt[2] + oz).powi(2);
                        brute = brute.min(d2);
                    }
                }
            }
            let min_dz = [fpos[2], 0.0, 1.0 - fpos[2]];
            let min_dy = [fpos[1], 0.0, 1.0 - fpos[1]];
            let mut pruned = 4.0_f32;
            for (dz_i, &mdz) in min_dz.iter().enumerate() {
                let min_dz2 = mdz * mdz;
                if min_dz2 >= pruned {
                    continue;
                }
                let oz = dz_i as f32 - 1.0 - fpos[2];
                for (dy_i, &mdy) in min_dy.iter().enumerate() {
                    if mdy * mdy + min_dz2 >= pruned {
                        continue;
                    }
                    let oy = dy_i as f32 - 1.0 - fpos[1];
                    for dx_i in 0..3_usize {
                        let ox = dx_i as f32 - 1.0 - fpos[0];
                        let pt = pts_adv[dz_i * 9 + dy_i * 3 + dx_i];
                        let d2 = (pt[0] + ox).powi(2) + (pt[1] + oy).powi(2) + (pt[2] + oz).powi(2);
                        pruned = pruned.min(d2);
                    }
                }
            }
            assert_eq!(pruned.to_bits(), brute.to_bits(), "min_dz/min_dy prune failed for fpos={fpos:?}");
        }

        // Verify the exact 16-bit limb `mul64` / `keyed64` / `unit_f32` WGSL algorithm against
        // `cav_core::cadence::keyed` and `cav_core::clouds::build_erosion_noise_32`.
        const GOLDEN: [u32; 2] = [0x7f4a_7c15, 0x9e37_79b9];
        const MIX_M1: [u32; 2] = [0x1ce4_e5b9, 0xbf58_476d];
        const MIX_M2: [u32; 2] = [0x1331_11eb, 0x94d0_49bb];
        let add64 = |a: [u32; 2], b: [u32; 2]| -> [u32; 2] {
            let lo = a[0].wrapping_add(b[0]);
            let carry = u32::from(lo < a[0]);
            [lo, a[1].wrapping_add(b[1]).wrapping_add(carry)]
        };
        let xor64 = |a: [u32; 2], b: [u32; 2]| -> [u32; 2] { [a[0] ^ b[0], a[1] ^ b[1]] };
        let shr64 = |a: [u32; 2], k: u32| -> [u32; 2] { [(a[0] >> k) | (a[1] << (32 - k)), a[1] >> k] };
        let mul64 = |a: [u32; 2], b: [u32; 2]| -> [u32; 2] {
            let (a0, a1, a2, a3) = (a[0] & 0xffff, a[0] >> 16, a[1] & 0xffff, a[1] >> 16);
            let (b0, b1, b2, b3) = (b[0] & 0xffff, b[0] >> 16, b[1] & 0xffff, b[1] >> 16);
            let p00 = a0 * b0;
            let p01 = a0 * b1;
            let p10 = a1 * b0;
            let lo0 = p00.wrapping_add(p01 << 16);
            let c0 = u32::from(lo0 < p00);
            let lo = lo0.wrapping_add(p10 << 16);
            let c1 = u32::from(lo < lo0);
            let hi = (p01 >> 16)
                .wrapping_add(p10 >> 16)
                .wrapping_add(c0)
                .wrapping_add(c1)
                .wrapping_add(a0 * b2)
                .wrapping_add(a1 * b1)
                .wrapping_add(a2 * b0)
                .wrapping_add(
                    (a0 * b3).wrapping_add(a1 * b2).wrapping_add(a2 * b1).wrapping_add(a3 * b0) << 16,
                );
            [lo, hi]
        };
        let mix64 = |z_in: [u32; 2]| -> [u32; 2] {
            let z = mul64(xor64(z_in, shr64(z_in, 30)), MIX_M1);
            let z = mul64(xor64(z, shr64(z, 27)), MIX_M2);
            xor64(z, shr64(z, 31))
        };
        let keyed64 = |seed: u32, stream: u32, tower: u32, shot: u32| -> u64 {
            let mut w = mix64(add64([seed, 0], GOLDEN));
            w = mix64(add64(xor64(w, [stream, 0]), GOLDEN));
            w = mix64(add64(xor64(w, [tower, 0]), GOLDEN));
            w = mix64(add64(xor64(w, [shot, 0]), GOLDEN));
            u64::from(w[0]) | (u64::from(w[1]) << 32)
        };
        let seed_u64 = cav_core::clouds::CLOUD_DEFAULT_NOISE_SEED;
        let seed_u32 = u32::try_from(seed_u64).unwrap();
        let stream_base = 49_u32;
        for (stream_off, period) in
            [(0, 4_u32), (1, 8), (2, 4), (3, 8), (4, 16), (5, 32), (8, 4), (9, 8), (10, 16)]
        {
            let stream = stream_base + stream_off;
            let n = period * period * period;
            for id in 0..n {
                for shot in 0..3_u32 {
                    let got = keyed64(seed_u32, stream, id, shot);
                    let want =
                        cav_core::cadence::keyed(seed_u64, u64::from(stream), u64::from(id), u64::from(shot));
                    assert_eq!(got, want, "64-bit SplitMix mismatch at stream={stream} id={id} shot={shot}");
                }
                if stream_off <= 1 {
                    let got = keyed64(seed_u32, stream, id, 0);
                    let g_wgsl = (((((got >> 32) as u32) >> 8) * 12) >> 24).min(11);
                    let g_cpu = ((cav_core::cadence::unit(seed_u64, u64::from(stream), u64::from(id), 0)
                        * 12.0)
                        .floor() as u32)
                        .min(11);
                    assert_eq!(g_wgsl, g_cpu, "Perlin gradient index mismatch at stream={stream} id={id}");
                }
            }
        }

        // Verify 32^3 erosion texture values produced with f32 `unit_f32` match CPU within <= 1/255.
        let cpu_erosion = cav_core::clouds::build_erosion_noise_32(seed_u64);
        let side = CLOUD_EROSION_SIDE;
        let unit_f32 = |stream: u32, id: u32, shot: u32| -> f32 {
            let w = keyed64(seed_u32, stream, id, shot);
            (((w >> 32) as u32) >> 8) as f32 * (1.0 / 16_777_216.0)
        };
        let worley_f32 = |period: u32, stream: u32| -> Vec<f32> {
            let p = period as usize;
            let mut pts = Vec::with_capacity(p * p * p);
            for id in 0..(p * p * p) as u32 {
                pts.push([unit_f32(stream, id, 0), unit_f32(stream, id, 1), unit_f32(stream, id, 2)]);
            }
            let scale = period as f32 / side as f32;
            let mut out = vec![0.0_f32; (side * side * side) as usize];
            for iz in 0..side {
                let pz = (iz as f32 + 0.5) * scale;
                let cz = (pz.floor() as usize).min(p - 1);
                let fz = pz - cz as f32;
                for iy in 0..side {
                    let py = (iy as f32 + 0.5) * scale;
                    let cy = (py.floor() as usize).min(p - 1);
                    let fy = py - cy as f32;
                    for ix in 0..side {
                        let px = (ix as f32 + 0.5) * scale;
                        let cx = (px.floor() as usize).min(p - 1);
                        let fx = px - cx as f32;
                        let min_dz = [fz, 0.0, 1.0 - fz];
                        let min_dy = [fy, 0.0, 1.0 - fy];
                        let mut min_d2 = 4.0_f32;
                        for (dz_i, &mdz) in min_dz.iter().enumerate() {
                            let min_dz2 = mdz * mdz;
                            if min_dz2 >= min_d2 {
                                continue;
                            }
                            let oz = dz_i as f32 - 1.0 - fz;
                            let nz = (cz + p + dz_i - 1) % p;
                            for (dy_i, &mdy) in min_dy.iter().enumerate() {
                                if mdy * mdy + min_dz2 >= min_d2 {
                                    continue;
                                }
                                let oy = dy_i as f32 - 1.0 - fy;
                                let ny = (cy + p + dy_i - 1) % p;
                                for dx_i in 0..3_usize {
                                    let ox = dx_i as f32 - 1.0 - fx;
                                    let nx = (cx + p + dx_i - 1) % p;
                                    let pt = pts[(nz * p + ny) * p + nx];
                                    let vx = pt[0] + ox;
                                    let vy = pt[1] + oy;
                                    let vz = pt[2] + oz;
                                    min_d2 = min_d2.min(vx * vx + vy * vy + vz * vz);
                                }
                            }
                        }
                        out[((iz * side + iy) * side + ix) as usize] = (1.0 - min_d2.sqrt()).clamp(0.0, 1.0);
                    }
                }
            }
            out
        };
        let w4 = worley_f32(4, stream_base + 8);
        let w8 = worley_f32(8, stream_base + 9);
        let w16 = worley_f32(16, stream_base + 10);
        let mut max_diff = 0_u8;
        for i in 0..w4.len() {
            let gpu_bytes = [
                (w4[i] * 255.0).round().clamp(0.0, 255.0) as u8,
                (w8[i] * 255.0).round().clamp(0.0, 255.0) as u8,
                (w16[i] * 255.0).round().clamp(0.0, 255.0) as u8,
                255_u8,
            ];
            for c in 0..4 {
                let diff = gpu_bytes[c].abs_diff(cpu_erosion[i * 4 + c]);
                assert!(
                    diff <= 1,
                    "erosion diff at i={i} c={c}: gpu={} cpu={}",
                    gpu_bytes[c],
                    cpu_erosion[i * 4 + c],
                );
                max_diff = max_diff.max(diff);
            }
        }
        assert!(max_diff <= 1, "erosion noise WGSL f32 parity max texel diff = {max_diff} > 1");
    }
}
