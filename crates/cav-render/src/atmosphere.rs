//! The four Hillaire (2020) / Bruneton (2008) atmosphere lookup tables on the GPU (`TASK-S21-28`,
//! `docs/research/atmosphere.md` §4 & §10):
//!
//! 1. **Transmittance** (`256 × 64`, 2-D `rgba32float`, `256 KiB`)
//! 2. **Multiple scattering** (`32 × 32`, 2-D `rgba32float`, `16 KiB`)
//! 3. **Sky-view** (`200 × 100`, 2-D `rgba32float`, `312.5 KiB`)
//! 4. **Aerial perspective** (`32 × 32 × 32`, 3-D `rgba32float`, `512 KiB`)
//!
//! Total GPU texture footprint is `1 096.5 KiB` (`1.07 MiB`), tracked in `cav-gpu`'s
//! [`crate::tracked::GpuLedger`] under [`GpuMemoryKind::Other`] (`208 B` uniform buffer under
//! [`GpuMemoryKind::Globals`]). Every buffer and texture is allocated once in
//! [`AtmosphereGpu::new`]; [`AtmosphereGpu::rebuild`] only updates the uniform buffer and records
//! the four compute dispatches (`cs_transmittance`, `cs_multiscatter`, `cs_sky_view`, `cs_aerial`
//! in `atmosphere.wgsl`).
//!
//! Core WebGPU compatibility: `rgba32float` is bound as `write`-only storage on output and
//! `Float { filterable: false }` (`textureLoad` + explicit `f32` bilinear blend) on input,
//! avoiding the optional `float32-filterable` extension and eliminating 8-bit hardware sub-texel
//! UV quantisation drift against [`cav_core::atmosphere::AtmosphereLuts`].

use bytemuck::{Pod, Zeroable};
use cav_core::atmosphere::{
    AERIAL_SIDE, AerialCamera, AerialPerspectiveLut, Atmosphere, AtmosphereLuts, MULTI_SCATTER_SIDE,
    MultiScatteringLut, SKY_VIEW_HEIGHT, SKY_VIEW_WIDTH, SkyViewLut, TRANSMITTANCE_HEIGHT,
    TRANSMITTANCE_WIDTH, TransmittanceLut,
};
use cav_gpu::Gpu;

use crate::aerial::{AERIAL_TRANS_HEIGHT, AERIAL_TRANS_WIDTH};
use crate::gpu_time::FrameTiming;
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer, TrackedTexture};

/// Total bytes of the five `rgba32float` atmosphere lookup textures (`1 253 888 B ≈ 1.20 MiB`).
pub const TOTAL_LUT_BYTES: u64 = ((TRANSMITTANCE_WIDTH * TRANSMITTANCE_HEIGHT
    + MULTI_SCATTER_SIDE * MULTI_SCATTER_SIDE
    + SKY_VIEW_WIDTH * SKY_VIEW_HEIGHT
    + AERIAL_SIDE * AERIAL_SIDE * AERIAL_SIDE
    + AERIAL_TRANS_WIDTH * AERIAL_TRANS_HEIGHT) as u64)
    * 16;

/// WGSL source of the four atmosphere LUT compute entry points.
#[must_use]
pub fn compute_source() -> &'static str {
    include_str!("atmosphere.wgsl")
}

/// 16-byte-aligned uniform block uploaded to `@group(0) @binding(0)` of `atmosphere.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct AtmosphereUniform {
    /// `[ground_r, top_r, h_atm, h_max]`, metres.
    pub radii: [f32; 4],
    /// `[rayleigh_s.r, rayleigh_s.g, rayleigh_s.b, 1 / H_R]`, `1/m`.
    pub rayleigh: [f32; 4],
    /// `[mie_s.r, mie_s.g, mie_s.b, 1 / H_M]`, `1/m`.
    pub mie_scatter: [f32; 4],
    /// `[mie_ext.r, mie_ext.g, mie_ext.b, mie_g]`, `1/m` and dimensionless `g`.
    pub mie_extinct: [f32; 4],
    /// `[ozone_a.r, ozone_a.g, ozone_a.b, ozone_centre_m]`, `1/m` and `m`.
    pub ozone: [f32; 4],
    /// `[ground_albedo.r, ground_albedo.g, ground_albedo.b, 1 / ozone_half_width_m]`.
    pub ground: [f32; 4],
    /// `[s_up_ground.r, s_up_ground.g, s_up_ground.b, fault]`.
    pub ground_rescatter: [f32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, observer_height_m]`.
    pub sun_obs: [f32; 4],
    /// `[cam_forward.x, cam_forward.y, cam_forward.z, max_distance_m]`.
    pub cam_forward: [f32; 4],
    /// `[cam_right_scaled.x, cam_right_scaled.y, cam_right_scaled.z, 0.0]`.
    pub cam_right: [f32; 4],
    /// `[cam_up_scaled.x, cam_up_scaled.y, cam_up_scaled.z, 0.0]`.
    pub cam_up: [f32; 4],
    /// `[moon_dir.x, moon_dir.y, moon_dir.z, 0.0]` (second directional light, `atmosphere.md` §5.2).
    pub moon_dir: [f32; 4],
    /// `[E_moon / E_sun (R, G, B), 0.0]` (extraterrestrial irradiance ratio).
    pub moon_irradiance: [f32; 4],
}

impl AtmosphereUniform {
    /// Lowers `(atm, camera, sun_direction, fault)` into the exact `f32` uniform layout read by
    /// `atmosphere.wgsl` with no Moon directional light (`[0.0; 3]`).
    #[must_use]
    pub fn of(atm: &Atmosphere, camera: &AerialCamera, sun_direction: [f32; 3], fault: u32) -> Self {
        Self::of_with_lights(atm, camera, sun_direction, [0.0, 0.0, -1.0], [0.0; 3], fault)
    }

    /// [`Self::of`] with an optional second directional light (the Moon, `atmosphere.md` §5.2).
    #[must_use]
    pub fn of_with_lights(
        atm: &Atmosphere,
        camera: &AerialCamera,
        sun_direction: [f32; 3],
        moon_direction: [f32; 3],
        moon_irradiance_over_sun: [f32; 3],
        fault: u32,
    ) -> Self {
        let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
        let h_max = ((atm.top_radius_m - atm.ground_radius_m) * (atm.top_radius_m + atm.ground_radius_m))
            .max(0.0)
            .sqrt() as f32;
        let s_up = atm.ground_up_scatter_prob();
        let norm3 = |v: [f32; 3]| {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if l > 1.0e-12 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, 1.0] }
        };
        let sun = norm3(sun_direction);
        let moon = norm3(moon_direction);

        Self {
            radii: [atm.ground_radius_m as f32, atm.top_radius_m as f32, h_atm, h_max],
            rayleigh: [
                atm.rayleigh_scattering_per_m[0] as f32,
                atm.rayleigh_scattering_per_m[1] as f32,
                atm.rayleigh_scattering_per_m[2] as f32,
                (1.0 / atm.rayleigh_scale_height_m) as f32,
            ],
            mie_scatter: [
                atm.mie_scattering_per_m[0] as f32,
                atm.mie_scattering_per_m[1] as f32,
                atm.mie_scattering_per_m[2] as f32,
                (1.0 / atm.mie_scale_height_m) as f32,
            ],
            mie_extinct: [
                (atm.mie_scattering_per_m[0] + atm.mie_absorption_per_m[0]) as f32,
                (atm.mie_scattering_per_m[1] + atm.mie_absorption_per_m[1]) as f32,
                (atm.mie_scattering_per_m[2] + atm.mie_absorption_per_m[2]) as f32,
                atm.mie_anisotropy_g as f32,
            ],
            ozone: [
                atm.ozone_absorption_per_m[0] as f32,
                atm.ozone_absorption_per_m[1] as f32,
                atm.ozone_absorption_per_m[2] as f32,
                atm.ozone_centre_height_m as f32,
            ],
            ground: [
                atm.ground_albedo[0] as f32,
                atm.ground_albedo[1] as f32,
                atm.ground_albedo[2] as f32,
                (1.0 / atm.ozone_half_width_m) as f32,
            ],
            ground_rescatter: [s_up[0], s_up[1], s_up[2], fault as f32],
            sun_obs: [sun[0], sun[1], sun[2], camera.observer_height_m],
            cam_forward: [camera.forward[0], camera.forward[1], camera.forward[2], camera.max_distance_m],
            cam_right: [camera.right_scaled[0], camera.right_scaled[1], camera.right_scaled[2], 0.0],
            cam_up: [camera.up_scaled[0], camera.up_scaled[1], camera.up_scaled[2], 0.0],
            moon_dir: [moon[0], moon[1], moon[2], 0.0],
            moon_irradiance: [
                moon_irradiance_over_sun[0].max(0.0),
                moon_irradiance_over_sun[1].max(0.0),
                moon_irradiance_over_sun[2].max(0.0),
                0.0,
            ],
        }
    }
}

/// GPU resources and compute pipelines for the four atmosphere lookup tables.
pub struct AtmosphereGpu {
    transmittance_pipeline: wgpu::ComputePipeline,
    multiscatter_pipeline: wgpu::ComputePipeline,
    sky_view_pipeline: wgpu::ComputePipeline,
    aerial_pipeline: wgpu::ComputePipeline,
    aerial_trans_pipeline: wgpu::ComputePipeline,
    uniform: TrackedBuffer,
    transmittance: TrackedTexture,
    multi_scatter: TrackedTexture,
    sky_view: TrackedTexture,
    aerial_perspective: TrackedTexture,
    _aerial_transmittance: TrackedTexture,
    transmittance_view: wgpu::TextureView,
    multi_scatter_view: wgpu::TextureView,
    sky_view_view: wgpu::TextureView,
    aerial_perspective_view: wgpu::TextureView,
    aerial_transmittance_view: wgpu::TextureView,
    uniform_group: wgpu::BindGroup,
    trans_group: wgpu::BindGroup,
    ms_group: wgpu::BindGroup,
    sky_aerial_group: wgpu::BindGroup,
    aerial_trans_group: wgpu::BindGroup,
    fault: u32,
}

impl AtmosphereGpu {
    /// Allocates the four `rgba32float` LUT textures, uniform buffer, bind groups and compute
    /// pipelines once on `gpu`.
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("atmosphere luts"),
            source: wgpu::ShaderSource::Wgsl(compute_source().into()),
        });

        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("atmosphere uniform"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<AtmosphereUniform>() as u64),
                },
                count: None,
            }],
        });

        let storage_tex =
            |binding: u32, view_dimension: wgpu::TextureViewDimension| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba32Float,
                    view_dimension,
                },
                count: None,
            };
        let read_tex_2d = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let trans_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("atmosphere transmittance"),
            entries: &[storage_tex(0, wgpu::TextureViewDimension::D2)],
        });
        let ms_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("atmosphere multiscatter"),
            entries: &[read_tex_2d(1), storage_tex(2, wgpu::TextureViewDimension::D2)],
        });
        let sky_aerial_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("atmosphere sky & aerial"),
            entries: &[
                read_tex_2d(3),
                read_tex_2d(4),
                storage_tex(5, wgpu::TextureViewDimension::D2),
                storage_tex(6, wgpu::TextureViewDimension::D3),
            ],
        });
        let aerial_trans_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("atmosphere aerial transmittance"),
            entries: &[storage_tex(7, wgpu::TextureViewDimension::D2)],
        });

        let make_pipeline = |label: &str, stage_layout: &wgpu::BindGroupLayout, entry: &str| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&uniform_layout), Some(stage_layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let transmittance_pipeline =
            make_pipeline("atmosphere transmittance", &trans_layout, "cs_transmittance");
        let multiscatter_pipeline = make_pipeline("atmosphere multiscatter", &ms_layout, "cs_multiscatter");
        let sky_view_pipeline = make_pipeline("atmosphere sky view", &sky_aerial_layout, "cs_sky_view");
        let aerial_pipeline = make_pipeline("atmosphere aerial", &sky_aerial_layout, "cs_aerial");
        let aerial_trans_pipeline =
            make_pipeline("atmosphere aerial transmittance", &aerial_trans_layout, "cs_aerial_transmittance");

        let usage = wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;

        let make_tex_2d = |label: &str, width: u32, height: u32| {
            tracked::texture(
                gpu,
                K::Other,
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba32Float,
                    usage,
                    view_formats: &[],
                },
            )
        };

        let transmittance =
            make_tex_2d("atmosphere transmittance", TRANSMITTANCE_WIDTH, TRANSMITTANCE_HEIGHT);
        let multi_scatter = make_tex_2d("atmosphere multiscatter", MULTI_SCATTER_SIDE, MULTI_SCATTER_SIDE);
        let sky_view = make_tex_2d("atmosphere sky view", SKY_VIEW_WIDTH, SKY_VIEW_HEIGHT);
        let aerial_transmittance =
            make_tex_2d("atmosphere aerial transmittance", AERIAL_TRANS_WIDTH, AERIAL_TRANS_HEIGHT);
        let aerial_perspective = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some("atmosphere aerial perspective"),
                size: wgpu::Extent3d {
                    width: AERIAL_SIDE,
                    height: AERIAL_SIDE,
                    depth_or_array_layers: AERIAL_SIDE,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba32Float,
                usage,
                view_formats: &[],
            },
        );

        let transmittance_view = transmittance.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let multi_scatter_view = multi_scatter.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let sky_view_view = sky_view.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let aerial_perspective_view =
            aerial_perspective.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let aerial_transmittance_view =
            aerial_transmittance.raw().create_view(&wgpu::TextureViewDescriptor::default());

        let uniform = tracked::buffer(
            gpu,
            K::Globals,
            "atmosphere uniform",
            size_of::<AtmosphereUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        let uniform_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("atmosphere uniform"),
            layout: &uniform_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }],
        });
        let trans_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("atmosphere transmittance"),
            layout: &trans_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&transmittance_view),
            }],
        });
        let ms_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("atmosphere multiscatter"),
            layout: &ms_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&transmittance_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&multi_scatter_view),
                },
            ],
        });
        let sky_aerial_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("atmosphere sky & aerial"),
            layout: &sky_aerial_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&transmittance_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&multi_scatter_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&sky_view_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&aerial_perspective_view),
                },
            ],
        });
        let aerial_trans_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("atmosphere aerial transmittance"),
            layout: &aerial_trans_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&aerial_transmittance_view),
            }],
        });

        Self {
            transmittance_pipeline,
            multiscatter_pipeline,
            sky_view_pipeline,
            aerial_pipeline,
            aerial_trans_pipeline,
            uniform,
            transmittance,
            multi_scatter,
            sky_view,
            aerial_perspective,
            _aerial_transmittance: aerial_transmittance,
            transmittance_view,
            multi_scatter_view,
            sky_view_view,
            aerial_perspective_view,
            aerial_transmittance_view,
            uniform_group,
            trans_group,
            ms_group,
            sky_aerial_group,
            aerial_trans_group,
            fault: 0,
        }
    }

    /// Plants a shader fault for a failing test control (`1` zeroes `Ψ_ms` in sky-view and aerial
    /// perspective; `0` restores physical behaviour).
    pub fn set_fault(&mut self, fault: u32) {
        self.fault = fault;
    }

    /// View of the `256 × 64` `rgba32float` transmittance LUT.
    #[must_use]
    pub fn transmittance_view(&self) -> &wgpu::TextureView {
        &self.transmittance_view
    }

    /// View of the `32 × 32` `rgba32float` multiple-scattering LUT.
    #[must_use]
    pub fn multi_scatter_view(&self) -> &wgpu::TextureView {
        &self.multi_scatter_view
    }

    /// View of the `200 × 100` `rgba32float` sky-view LUT.
    #[must_use]
    pub fn sky_view_view(&self) -> &wgpu::TextureView {
        &self.sky_view_view
    }

    /// View of the `32 × 32 × 32` `rgba32float` aerial-perspective froxel volume.
    #[must_use]
    pub fn aerial_perspective_view(&self) -> &wgpu::TextureView {
        &self.aerial_perspective_view
    }

    /// View of the `128 × 64` `rgba32float` precomputed `aerial_transmittance` LUT.
    #[must_use]
    pub fn aerial_transmittance_view(&self) -> &wgpu::TextureView {
        &self.aerial_transmittance_view
    }

    /// Encodes the four LUT compute passes into `encoder` without timestamp queries.
    pub fn rebuild(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        atm: &Atmosphere,
        camera: &AerialCamera,
        sun_direction: [f32; 3],
    ) {
        self.rebuild_timed(gpu, encoder, atm, camera, sun_direction, None);
    }

    /// Encodes the four LUT compute passes into `encoder`, stamping pass-level GPU timing scopes
    /// (`gpu.atmosphere.transmittance`, `gpu.atmosphere.multiscatter`, `gpu.atmosphere.sky_view`,
    /// `gpu.atmosphere.aerial`) when `timing` is active.
    pub fn rebuild_timed(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        atm: &Atmosphere,
        camera: &AerialCamera,
        sun_direction: [f32; 3],
        timing: Option<&mut FrameTiming<'_>>,
    ) {
        self.rebuild_timed_with_lights(
            gpu,
            encoder,
            atm,
            camera,
            sun_direction,
            [0.0, 0.0, -1.0],
            [0.0; 3],
            timing,
        );
    }

    /// [`Self::rebuild_timed`] with an optional second directional light (the Moon, `atmosphere.md` §5.2).
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_timed_with_lights(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        atm: &Atmosphere,
        camera: &AerialCamera,
        sun_direction: [f32; 3],
        moon_direction: [f32; 3],
        moon_irradiance_over_sun: [f32; 3],
        mut timing: Option<&mut FrameTiming<'_>>,
    ) {
        let u = AtmosphereUniform::of_with_lights(
            atm,
            camera,
            sun_direction,
            moon_direction,
            moon_irradiance_over_sun,
            self.fault,
        );
        tracked::write_buffer(gpu, &self.uniform, 0, bytemuck::bytes_of(&u));
        cav_prof::count!(work, "atmosphere.lut_rebuilds", 1);

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmosphere transmittance"),
                timestamp_writes: timing
                    .as_deref_mut()
                    .and_then(|t| t.compute_writes("gpu.atmosphere.transmittance")),
            });
            pass.set_pipeline(&self.transmittance_pipeline);
            pass.set_bind_group(0, &self.uniform_group, &[]);
            pass.set_bind_group(1, &self.trans_group, &[]);
            pass.dispatch_workgroups(TRANSMITTANCE_WIDTH.div_ceil(8), TRANSMITTANCE_HEIGHT.div_ceil(8), 1);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmosphere multiscatter"),
                timestamp_writes: timing
                    .as_deref_mut()
                    .and_then(|t| t.compute_writes("gpu.atmosphere.multiscatter")),
            });
            pass.set_pipeline(&self.multiscatter_pipeline);
            pass.set_bind_group(0, &self.uniform_group, &[]);
            pass.set_bind_group(1, &self.ms_group, &[]);
            pass.dispatch_workgroups(MULTI_SCATTER_SIDE.div_ceil(8), MULTI_SCATTER_SIDE.div_ceil(8), 1);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmosphere sky view"),
                timestamp_writes: timing
                    .as_deref_mut()
                    .and_then(|t| t.compute_writes("gpu.atmosphere.sky_view")),
            });
            pass.set_pipeline(&self.sky_view_pipeline);
            pass.set_bind_group(0, &self.uniform_group, &[]);
            pass.set_bind_group(1, &self.sky_aerial_group, &[]);
            pass.dispatch_workgroups(SKY_VIEW_WIDTH.div_ceil(8), SKY_VIEW_HEIGHT.div_ceil(8), 1);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmosphere aerial"),
                timestamp_writes: timing
                    .as_deref_mut()
                    .and_then(|t| t.compute_writes("gpu.atmosphere.aerial")),
            });
            pass.set_pipeline(&self.aerial_pipeline);
            pass.set_bind_group(0, &self.uniform_group, &[]);
            pass.set_bind_group(1, &self.sky_aerial_group, &[]);
            pass.dispatch_workgroups(AERIAL_SIDE.div_ceil(8), AERIAL_SIDE.div_ceil(8), 1);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmosphere aerial transmittance"),
                timestamp_writes: timing
                    .and_then(|t| t.compute_writes("gpu.atmosphere.aerial_transmittance")),
            });
            pass.set_pipeline(&self.aerial_trans_pipeline);
            pass.set_bind_group(0, &self.uniform_group, &[]);
            pass.set_bind_group(1, &self.aerial_trans_group, &[]);
            pass.dispatch_workgroups(AERIAL_TRANS_WIDTH.div_ceil(8), AERIAL_TRANS_HEIGHT.div_ceil(8), 1);
        }
    }

    /// Updates [`AtmosphereUniform`] and re-dispatches only `cs_aerial` (`32 × 32 × 32`), reusing
    /// the resident `transmittance` and `multi_scatter` textures when only the camera frustum
    /// orientation or field of view changed at fixed medium, observer height and sun direction.
    pub fn rebuild_aerial_only_timed(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        atm: &Atmosphere,
        camera: &AerialCamera,
        sun_direction: [f32; 3],
        timing: Option<&mut FrameTiming<'_>>,
    ) {
        self.rebuild_aerial_only_timed_with_lights(
            gpu,
            encoder,
            atm,
            camera,
            sun_direction,
            [0.0, 0.0, -1.0],
            [0.0; 3],
            timing,
        );
    }

    /// [`Self::rebuild_aerial_only_timed`] with an optional second directional light (the Moon).
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_aerial_only_timed_with_lights(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        atm: &Atmosphere,
        camera: &AerialCamera,
        sun_direction: [f32; 3],
        moon_direction: [f32; 3],
        moon_irradiance_over_sun: [f32; 3],
        timing: Option<&mut FrameTiming<'_>>,
    ) {
        let u = AtmosphereUniform::of_with_lights(
            atm,
            camera,
            sun_direction,
            moon_direction,
            moon_irradiance_over_sun,
            self.fault,
        );
        tracked::write_buffer(gpu, &self.uniform, 0, bytemuck::bytes_of(&u));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("atmosphere aerial"),
            timestamp_writes: timing.and_then(|t| t.compute_writes("gpu.atmosphere.aerial")),
        });
        pass.set_pipeline(&self.aerial_pipeline);
        pass.set_bind_group(0, &self.uniform_group, &[]);
        pass.set_bind_group(1, &self.sky_aerial_group, &[]);
        pass.dispatch_workgroups(AERIAL_SIDE.div_ceil(8), AERIAL_SIDE.div_ceil(8), 1);
    }

    /// Reads all four GPU textures back to CPU memory as an [`AtmosphereLuts`] (waits for the GPU;
    /// for `gpu_atmosphere` parity tests and offline inspection only).
    ///
    /// # Errors
    /// Returns an error message when the device is lost or any read-back buffer fails to map.
    pub fn read_all(&self, gpu: &Gpu, max_distance_m: f32) -> Result<AtmosphereLuts, String> {
        Ok(AtmosphereLuts {
            transmittance: TransmittanceLut {
                texels: read_rgba32f_texture(
                    gpu,
                    self.transmittance.raw(),
                    TRANSMITTANCE_WIDTH,
                    TRANSMITTANCE_HEIGHT,
                    1,
                )?,
            },
            multi_scatter: MultiScatteringLut {
                texels: read_rgba32f_texture(
                    gpu,
                    self.multi_scatter.raw(),
                    MULTI_SCATTER_SIDE,
                    MULTI_SCATTER_SIDE,
                    1,
                )?,
            },
            sky_view: SkyViewLut {
                texels: read_rgba32f_texture(gpu, self.sky_view.raw(), SKY_VIEW_WIDTH, SKY_VIEW_HEIGHT, 1)?,
            },
            aerial_perspective: AerialPerspectiveLut {
                texels: read_rgba32f_texture(
                    gpu,
                    self.aerial_perspective.raw(),
                    AERIAL_SIDE,
                    AERIAL_SIDE,
                    AERIAL_SIDE,
                )?,
                max_distance_m,
            },
        })
    }
}

fn read_rgba32f_texture(
    gpu: &Gpu,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    depth: u32,
) -> Result<Vec<[f32; 4]>, String> {
    let unpadded_row = width * 16;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_row = unpadded_row.div_ceil(align) * align;
    let total_bytes = u64::from(padded_row) * u64::from(height) * u64::from(depth);

    let buffer = tracked::buffer(
        gpu,
        K::Readback,
        "atmosphere lut readback",
        total_bytes,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: depth },
    );
    gpu.queue.submit([encoder.finish()]);

    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    gpu.wait_idle()?;
    rx.recv()
        .map_err(|e| format!("atmosphere read-back channel closed: {e}"))?
        .map_err(|e| format!("mapping atmosphere read-back buffer: {e}"))?;
    let mapped = slice.get_mapped_range().map_err(|e| format!("reading mapped atmosphere buffer: {e}"))?;

    let mut out = Vec::with_capacity((width * height * depth) as usize);
    for z in 0..depth {
        for y in 0..height {
            let row_start = ((z * height + y) * padded_row) as usize;
            let row_bytes = &mapped[row_start..row_start + unpadded_row as usize];
            for texel_bytes in row_bytes.as_chunks::<16>().0 {
                out.push(std::array::from_fn(|c| {
                    f32::from_le_bytes([
                        texel_bytes[4 * c],
                        texel_bytes[4 * c + 1],
                        texel_bytes[4 * c + 2],
                        texel_bytes[4 * c + 3],
                    ])
                }));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_wgsl(source: &str) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
    }

    #[test]
    fn the_atmosphere_shader_is_valid_wgsl() {
        validate_wgsl(compute_source()).expect("atmosphere.wgsl must parse and validate in naga");

        // Control: misspelling a helper function is refused by naga.
        let broken = compute_source().replace("fn ray_top_distance", "fn ray_top_distance_broken");
        assert_ne!(broken, compute_source());
        assert!(
            validate_wgsl(&broken).is_err(),
            "control: a call to an undeclared function in atmosphere.wgsl must fail validation"
        );
    }

    #[test]
    fn uniform_lowering_packs_radii_medium_and_camera_consistently() {
        assert_eq!(size_of::<AtmosphereUniform>(), 13 * 16);
        let atm = Atmosphere::clear_50km();
        let cam = AerialCamera::default();
        let u0 = AtmosphereUniform::of(&atm, &cam, [0.0, 3.0, 4.0], 0);
        assert!((u0.sun_obs[1] - 0.6).abs() < 1.0e-6 && (u0.sun_obs[2] - 0.8).abs() < 1.0e-6);
        assert_eq!(u0.radii[2], 100_000.0);
        assert_eq!(u0.ground_rescatter[3], 0.0);

        // Control: planting fault = 1 changes the uniform bytes.
        let u1 = AtmosphereUniform::of(&atm, &cam, [0.0, 3.0, 4.0], 1);
        assert_ne!(bytemuck::bytes_of(&u0), bytemuck::bytes_of(&u1));
    }
}
