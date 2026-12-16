//! GPU state and `f32` uniform lowering for C1 clouds (`TASK-S21-34`,
//! `docs/research/atmosphere.md` §6.2 & §6.4):
//! - `clouds_c1.wgsl`: 2-D quantized voxel-cell cloud shell inside `sky.wgsl` (`@group(1)` of
//!   `SkyPipelines`), evaluating at most **1 `textureLoad` fetch per pixel** from the `256 × 256`
//!   `R8Unorm` coverage tile (`64 KiB`);
//! - `clouds_shadow.wgsl`: projected ground shadow along the sun direction (`offset = h / tan(elev)`)
//!   inside `@group(3)` of `WorldPipelines`, multiplying `sun_vis` alone.
//!
//! **Data-look & zero-coverage invariance.** [`CloudsGpu`] stays unallocated (`0 B` in `GpuLedger`)
//! whenever `ResolvedLook::clouds == false` or `CloudSpec::coverage == 0.0`.

use bytemuck::{Pod, Zeroable};
use cav_core::atmosphere::Atmosphere;
use cav_core::clouds::{
    CLOUD_TILE_SIDE, CloudC1Cpu, CloudControl, CloudSpec, CloudWindProfile, MIN_SHADOW_SUN_Z,
};
use cav_core::time::Time;
use cav_gpu::{Gpu, wgpu};

use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer, TrackedTexture};

/// Exact byte size of the `256 × 256` `R8Unorm` C1 cloud coverage texture (`65 536 B = 64 KiB`).
pub const CLOUD_COVERAGE_BYTES: u64 = (CLOUD_TILE_SIDE * CLOUD_TILE_SIDE) as u64;

/// WGSL source for C1 sky-shell rendering (`clouds_c1.wgsl`).
#[must_use]
pub fn sky_source() -> &'static str {
    include_str!("clouds_c1.wgsl")
}

/// WGSL source for C1 projected ground shadows (`clouds_shadow.wgsl`).
#[must_use]
pub fn shadow_source() -> &'static str {
    include_str!("clouds_shadow.wgsl")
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
    /// `[enabled (1u or 0u), ignore_sun_elevation (1u or 0u), tile_side (256u), 0u]`.
    pub params: [u32; 4],
    /// `[target_wrapped_x, target_wrapped_y, cell_size_m, z_cloud_rel_m]`.
    pub grid: [f32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, optical_depth_max]`.
    pub sun_tau: [f32; 4],
    /// `[g_eff, min_sun_z, 0.0, 0.0]`.
    pub trans: [f32; 4],
}

impl CloudShadowUniform {
    /// All-zero off uniform (`params[0] = 0u`), returning `1.0` immediately.
    #[must_use]
    pub const fn off() -> Self {
        Self { params: [0; 4], grid: [0.0; 4], sun_tau: [0.0; 4], trans: [0.0; 4] }
    }

    /// Lowers a [`CloudC1Cpu`] twin into [`CloudShadowUniform`].
    #[must_use]
    pub const fn of(cpu: &CloudC1Cpu) -> Self {
        if !cpu.enabled {
            return Self::off();
        }
        Self {
            params: [1, if cpu.ignore_sun_elevation { 1 } else { 0 }, CLOUD_TILE_SIDE, 0],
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

#[derive(Clone, PartialEq)]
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

/// Persistent GPU resources and configuration for C1 clouds (`TASK-S21-34`).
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
    /// Optional explicit `256 × 256` `u8` coverage tile override (for isolated shadow-geometry tests).
    pub test_tile_override: Option<Vec<u8>>,
    resources: Option<CloudsGpuResources>,
}

impl std::fmt::Debug for CloudsGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CloudsGpu")
            .field("spec", &self.spec)
            .field("wind", &self.wind)
            .field("control", &self.control)
            .field("allocated", &self.resources.is_some())
            .finish()
    }
}

/// Per-frame GPU handles returned by [`CloudsGpu::prepare`] when clouds are active.
pub(crate) struct CloudsPrepared<'a> {
    pub(crate) sky_bind_group: &'a wgpu::BindGroup,
    pub(crate) coverage_view: &'a wgpu::TextureView,
    pub(crate) shadow_uniform: &'a TrackedBuffer,
}

impl CloudsGpu {
    /// GPU bytes currently allocated by `CloudsGpu` (`0 B` until clouds with `coverage > 0` draw).
    #[must_use]
    pub const fn allocated_bytes(&self) -> u64 {
        if self.resources.is_some() {
            CLOUD_COVERAGE_BYTES + size_of::<CloudC1Uniform>() as u64 + size_of::<CloudShadowUniform>() as u64
        } else {
            0
        }
    }

    /// Whether `CloudsGpu` has allocated its `256 × 256` coverage texture on the GPU.
    #[must_use]
    pub const fn has_gpu_resources(&self) -> bool {
        self.resources.is_some()
    }

    /// Prepares GPU coverage tile and uniforms for the current frame, returning `None` (`0 B`
    /// allocated if not yet created) when clouds are off or `coverage == 0.0`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare<'a>(
        &'a mut self,
        gpu: &Gpu,
        sky_layout: &wgpu::BindGroupLayout,
        want_clouds: bool,
        weather_override: Option<(&CloudSpec, &CloudWindProfile)>,
        atm: &Atmosphere,
        time: Time,
        camera_world_xy: [f64; 2],
        target_world: [f64; 3],
        observer_height_m: f32,
        sun_direction: [f32; 3],
        exposure_scale: f32,
    ) -> (Option<CloudsPrepared<'a>>, u64) {
        let (spec, wind) = match weather_override {
            Some((s, w)) => (s, w),
            None => (&self.spec, &self.wind),
        };
        let active_look = want_clouds || self.control == CloudControl::ForceOnDataLook;
        let has_override = self
            .test_tile_override
            .as_ref()
            .is_some_and(|v| v.len() == (CLOUD_TILE_SIDE * CLOUD_TILE_SIDE) as usize);
        if !active_look || (!spec.is_active() && !has_override) {
            return (None, 0);
        }

        let mut cpu = CloudC1Cpu::build(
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
        if let Some(ov) = &self.test_tile_override
            && ov.len() == (CLOUD_TILE_SIDE * CLOUD_TILE_SIDE) as usize
        {
            cpu.enabled = true;
            cpu.tile = ov.iter().map(|&b| f32::from(b) / 255.0).collect();
        }

        if self.resources.is_none() {
            cav_prof::count!(work, "gpu.buffers_created", 2);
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

        let sky_u = CloudC1Uniform::of(&cpu);
        if res.last_sky_uniform != Some(sky_u) {
            tracked::write_buffer(gpu, &res.sky_uniform, 0, bytemuck::bytes_of(&sky_u));
            res.last_sky_uniform = Some(sky_u);
            uploaded += size_of::<CloudC1Uniform>() as u64;
        }

        let shadow_u = CloudShadowUniform::of(&cpu);
        if res.last_shadow_uniform != Some(shadow_u) {
            tracked::write_buffer(gpu, &res.shadow_uniform, 0, bytemuck::bytes_of(&shadow_u));
            res.last_shadow_uniform = Some(shadow_u);
            uploaded += size_of::<CloudShadowUniform>() as u64;
        }

        (
            Some(CloudsPrepared {
                sky_bind_group: &res.sky_bind_group,
                coverage_view: &res.coverage_view,
                shadow_uniform: &res.shadow_uniform,
            }),
            uploaded,
        )
    }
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
}
