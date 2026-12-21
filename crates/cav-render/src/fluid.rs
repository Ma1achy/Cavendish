//! Core WebGPU uniform 3D staggered MAC fluid compute solver (`TASK-S8-01`, `docs/research/fluids.md`).
//!
//! Executes the exact `f32` twin of [`cav_core::fluid::FluidGridF32`] on the GPU using `fluid.wgsl`:
//! 1. Conservative flux-form scalar advection + diffusion (`cs_advect_scalar`)
//! 2. Staggered MAC momentum advection + viscosity + Boussinesq buoyancy (`cs_advect_u/v/w`)
//! 3. Discrete divergence (`cs_divergence`)
//! 4. Geometric Red-Black Multigrid V-cycle / Red-Black SOR pressure projection (`cs_rb_smooth`,
//!    `cs_restrict_residual`, `cs_prolongate_add`)
//! 5. Pressure gradient projection (`cs_project_u/v/w`)
//!
//! Every GPU buffer is allocated once in [`FluidGpu::new`] and accounted through
//! [`crate::tracked`] (`GpuMemoryKind::Other` and `GpuMemoryKind::Globals`).

use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use cav_core::fluid::{
    AdvectionScheme, FluidDims, FluidError, FluidGridF32, FluidParams, PressureSolver, TimeIntegrator,
};
use cav_gpu::Gpu;

use crate::gpu_time::FrameTiming;
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer};

const SLOT_BYTES: usize = 256;
const FIXED_SLOTS: usize = 8;

/// WGSL source of the uniform fluid compute passes (`fluid.wgsl`).
#[must_use]
pub fn compute_source() -> &'static str {
    include_str!("fluid.wgsl")
}

/// Packed uniform block matching `FluidUniform` in `fluid.wgsl` (`80` bytes).
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub struct FluidUniform {
    /// `[nx, ny, nz, rb_color]`.
    pub dims: [u32; 4],
    /// `[cnx, cny, cnz, stride_x]`.
    pub cdims: [u32; 4],
    /// `[stride_y, stride_z, advect_scheme, flags_bits]`.
    pub flags: [u32; 4],
    /// `[h, dt, nu, kappa]`.
    pub phys0: [f32; 4],
    /// `[g_beta, helmholtz_lambda, omega, restrict_scale]`.
    pub phys1: [f32; 4],
}

#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct FluidUniformSlot {
    data: FluidUniform,
    _pad: [u8; SLOT_BYTES - size_of::<FluidUniform>()],
}

impl Default for FluidUniformSlot {
    fn default() -> Self {
        Self { data: FluidUniform::default(), _pad: [0; SLOT_BYTES - size_of::<FluidUniform>()] }
    }
}

const _: () = assert!(size_of::<FluidUniform>() == 80);
const _: () = assert!(size_of::<FluidUniformSlot>() == SLOT_BYTES);

#[derive(Clone, Copy)]
enum GpuPressureMode {
    Multigrid { v_cycles: usize, pre_smooth: usize, post_smooth: usize, coarsest_smooth: usize, omega: f32 },
    RbSor { iterations: usize, omega: f32 },
}

struct LevelBuffers {
    nx: u32,
    ny: u32,
    nz: u32,
    stride: [u32; 3],
    h: f32,
    p: TrackedBuffer,
    rhs: TrackedBuffer,
    faces: TrackedBuffer,
    rb_group: wgpu::BindGroup,
    restrict_group: Option<wgpu::BindGroup>,
    prolongate_group: Option<wgpu::BindGroup>,
}

/// Resident GPU state and compute pipelines for a uniform 3D MAC fluid volume.
pub struct FluidGpu {
    dims: FluidDims,
    ping: usize,
    /// Deliberately broken control arm: when `true`, skips the pressure solve and velocity
    /// projection so discrete divergence grows unmitigated.
    pub skip_projection_control: bool,
    tracked_bytes: u64,

    // Pipelines.
    advect_scalar_pipeline: wgpu::ComputePipeline,
    advect_u_pipeline: wgpu::ComputePipeline,
    advect_v_pipeline: wgpu::ComputePipeline,
    advect_w_pipeline: wgpu::ComputePipeline,
    divergence_pipeline: wgpu::ComputePipeline,
    rb_smooth_pipeline: wgpu::ComputePipeline,
    restrict_pipeline: wgpu::ComputePipeline,
    prolongate_pipeline: wgpu::ComputePipeline,
    project_u_pipeline: wgpu::ComputePipeline,
    project_v_pipeline: wgpu::ComputePipeline,
    project_w_pipeline: wgpu::ComputePipeline,

    // Ping-pong primary state buffers (`0` and `1`).
    u: [TrackedBuffer; 2],
    v: [TrackedBuffer; 2],
    w: [TrackedBuffer; 2],
    theta: [TrackedBuffer; 2],

    // Multigrid level buffers (`levels[0]` holds finest `p`, `rhs`, and `faces`).
    levels: Vec<LevelBuffers>,

    // Dynamic uniform slots and bind group.
    uniforms: TrackedBuffer,
    uniform_group: wgpu::BindGroup,
    uniform_slots: Vec<FluidUniformSlot>,

    // Pre-built per-ping bind groups (`[0]` reads `0` -> writes `1`, `[1]` reads `1` -> writes `0`).
    advect_scalar_groups: [wgpu::BindGroup; 2],
    advect_u_groups: [wgpu::BindGroup; 2],
    advect_v_groups: [wgpu::BindGroup; 2],
    advect_w_groups: [wgpu::BindGroup; 2],
    divergence_groups: [wgpu::BindGroup; 2],
    project_u_groups: [wgpu::BindGroup; 2],
    project_v_groups: [wgpu::BindGroup; 2],
    project_w_groups: [wgpu::BindGroup; 2],
}

impl FluidGpu {
    /// Allocates GPU buffers and pipelines mirroring `grid`'s dimensions, solid mask, and initial
    /// state.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `grid.params` are invalid, `grid.mask.vol_frac` contains
    /// fractional cut-cell values (scheduled for `TASK-S8-02`), or any storage buffer exceeds the
    /// device's `max_storage_buffer_binding_size`.
    pub fn new(gpu: &Gpu, grid: &FluidGridF32) -> Result<Self, FluidError> {
        validate_gpu_params(&grid.params)?;
        if grid.mask.vol_frac.iter().any(|&vf| vf != 0.0 && vf != 1.0) {
            return Err(FluidError::MaskMismatch(
                "FluidGpu requires binary 0/1 vol_frac; fractional cut cells land in TASK-S8-02".into(),
            ));
        }
        let max_storage = gpu.device.limits().max_storage_buffer_binding_size;
        let faces0_bytes = ((grid.dims.nx + 1) * (grid.dims.ny + 1) * (grid.dims.nz + 1) * 16) as u64;
        if faces0_bytes > max_storage {
            return Err(FluidError::InvalidDims(format!(
                "fluid faces buffer ({faces0_bytes} B) exceeds device max_storage_buffer_binding_size ({max_storage} B)"
            )));
        }
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid compute"),
            source: wgpu::ShaderSource::Wgsl(compute_source().into()),
        });

        let ro_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid uniform"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(size_of::<FluidUniform>() as u64),
                },
                count: None,
            }],
        });

        let advect_4_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid advect4"),
            entries: &[ro_entry(0), ro_entry(1), ro_entry(2), ro_entry(3), ro_entry(4), rw_entry(5)],
        });
        let advect_3_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid advect3"),
            entries: &[ro_entry(0), ro_entry(1), ro_entry(2), ro_entry(4), rw_entry(5)],
        });
        let divergence_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid divergence"),
            entries: &[ro_entry(0), ro_entry(1), ro_entry(2), ro_entry(4), rw_entry(5), rw_entry(6)],
        });
        let restrict_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid restrict"),
            entries: &[ro_entry(0), ro_entry(1), ro_entry(4), rw_entry(5), rw_entry(6)],
        });
        let rw1_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid rw1"),
            entries: &[ro_entry(0), ro_entry(4), rw_entry(5)],
        });

        let make_pipeline = |label: &str, group1: &wgpu::BindGroupLayout, entry: &str| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&uniform_layout), Some(group1)],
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

        let advect_scalar_pipeline =
            make_pipeline("fluid advect scalar", &advect_4_layout, "cs_advect_scalar");
        let advect_u_pipeline = make_pipeline("fluid advect u", &advect_3_layout, "cs_advect_u");
        let advect_v_pipeline = make_pipeline("fluid advect v", &advect_3_layout, "cs_advect_v");
        let advect_w_pipeline = make_pipeline("fluid advect w", &advect_4_layout, "cs_advect_w");
        let divergence_pipeline = make_pipeline("fluid divergence", &divergence_layout, "cs_divergence");
        let rb_smooth_pipeline = make_pipeline("fluid rb smooth", &rw1_layout, "cs_rb_smooth");
        let restrict_pipeline = make_pipeline("fluid restrict", &restrict_layout, "cs_restrict_residual");
        let prolongate_pipeline = make_pipeline("fluid prolongate", &rw1_layout, "cs_prolongate_add");
        let project_u_pipeline = make_pipeline("fluid project u", &rw1_layout, "cs_project_u");
        let project_v_pipeline = make_pipeline("fluid project v", &rw1_layout, "cs_project_v");
        let project_w_pipeline = make_pipeline("fluid project w", &rw1_layout, "cs_project_w");

        let mut tracked_bytes = 0u64;
        let storage_rw =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let storage_ro = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;

        let make_init_f32 = |label: &str, data: &[f32], bytes_acc: &mut u64| {
            let bytes = bytemuck::cast_slice(data);
            *bytes_acc += bytes.len() as u64;
            tracked::buffer_init(gpu, K::Other, label, bytes, storage_rw)
        };
        let make_zero_f32 = |label: &str, len: usize, bytes_acc: &mut u64| {
            let byte_len = (len * size_of::<f32>()) as u64;
            *bytes_acc += byte_len;
            tracked::buffer(gpu, K::Other, label, byte_len, storage_rw)
        };

        let u = [
            make_init_f32("fluid u0", &grid.u, &mut tracked_bytes),
            make_zero_f32("fluid u1", grid.u.len(), &mut tracked_bytes),
        ];
        let v = [
            make_init_f32("fluid v0", &grid.v, &mut tracked_bytes),
            make_zero_f32("fluid v1", grid.v.len(), &mut tracked_bytes),
        ];
        let w = [
            make_init_f32("fluid w0", &grid.w, &mut tracked_bytes),
            make_zero_f32("fluid w1", grid.w.len(), &mut tracked_bytes),
        ];
        let theta = [
            make_init_f32("fluid theta0", &grid.theta, &mut tracked_bytes),
            make_zero_f32("fluid theta1", grid.theta.len(), &mut tracked_bytes),
        ];

        let cpu_levels = grid.multigrid_levels();
        let mut levels_raw = Vec::with_capacity(cpu_levels.len());
        for (idx, lvl) in cpu_levels.iter().enumerate() {
            let cells = lvl.nx * lvl.ny * lvl.nz;
            let p = if idx == 0 {
                make_init_f32("fluid p0", &grid.p, &mut tracked_bytes)
            } else {
                make_zero_f32(&format!("fluid p{idx}"), cells, &mut tracked_bytes)
            };
            let rhs = make_zero_f32(&format!("fluid rhs{idx}"), cells, &mut tracked_bytes);
            let packed = lvl.packed_faces_rgba();
            let packed_bytes = bytemuck::cast_slice(&packed);
            tracked_bytes += packed_bytes.len() as u64;
            let faces =
                tracked::buffer_init(gpu, K::Other, &format!("fluid faces{idx}"), packed_bytes, storage_ro);
            levels_raw.push((lvl, p, rhs, faces));
        }

        let mut levels = Vec::with_capacity(levels_raw.len());
        for idx in 0..levels_raw.len() {
            let (lvl, ref p, ref rhs, ref faces) = levels_raw[idx];
            let rb_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("fluid rb lvl{idx}")),
                layout: &rw1_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: rhs.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: faces.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: p.as_entire_binding() },
                ],
            });
            let (restrict_group, prolongate_group) = if idx + 1 < levels_raw.len() {
                let (_, ref p_c, ref rhs_c, _) = levels_raw[idx + 1];
                let rg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("fluid restrict lvl{idx}")),
                    layout: &restrict_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: p.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: rhs.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: faces.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: rhs_c.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: p_c.as_entire_binding() },
                    ],
                });
                let pg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("fluid prolongate lvl{idx}")),
                    layout: &rw1_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: p_c.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: faces.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: p.as_entire_binding() },
                    ],
                });
                (Some(rg), Some(pg))
            } else {
                (None, None)
            };
            levels.push((lvl, rb_group, restrict_group, prolongate_group));
        }

        let mut levels_final = Vec::with_capacity(levels_raw.len());
        for ((lvl, p, rhs, faces), (_, rb_group, restrict_group, prolongate_group)) in
            levels_raw.into_iter().zip(levels)
        {
            levels_final.push(LevelBuffers {
                nx: lvl.nx as u32,
                ny: lvl.ny as u32,
                nz: lvl.nz as u32,
                stride: [lvl.stride[0] as u32, lvl.stride[1] as u32, lvl.stride[2] as u32],
                h: lvl.h as f32,
                p,
                rhs,
                faces,
                rb_group,
                restrict_group,
                prolongate_group,
            });
        }

        let slot_count = FIXED_SLOTS + 4 * levels_final.len();
        let uniform_bytes = (slot_count * SLOT_BYTES) as u64;
        tracked_bytes += uniform_bytes;
        let uniforms = tracked::buffer(
            gpu,
            K::Globals,
            "fluid uniforms",
            uniform_bytes,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let uniform_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid uniform group"),
            layout: &uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniforms,
                    offset: 0,
                    size: NonZeroU64::new(size_of::<FluidUniform>() as u64),
                }),
            }],
        });

        let faces0 = &levels_final[0].faces;
        let p0 = &levels_final[0].p;
        let rhs0 = &levels_final[0].rhs;

        let make_pair = |mk: &dyn Fn(usize, usize) -> wgpu::BindGroup| [mk(0, 1), mk(1, 0)];

        let advect_scalar_groups = make_pair(&|src, dst| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid advect scalar"),
                layout: &advect_4_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: theta[src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: u[src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: v[src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: w[src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: faces0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: theta[dst].as_entire_binding() },
                ],
            })
        });
        let advect_u_groups = make_pair(&|src, dst| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid advect u"),
                layout: &advect_3_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u[src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: v[src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: w[src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: faces0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: u[dst].as_entire_binding() },
                ],
            })
        });
        let advect_v_groups = make_pair(&|src, dst| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid advect v"),
                layout: &advect_3_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u[src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: v[src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: w[src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: faces0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: v[dst].as_entire_binding() },
                ],
            })
        });
        let advect_w_groups = make_pair(&|src, dst| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid advect w"),
                layout: &advect_4_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u[src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: v[src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: w[src].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: theta[dst].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: faces0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: w[dst].as_entire_binding() },
                ],
            })
        });
        let divergence_groups = make_pair(&|_src, dst| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid divergence"),
                layout: &divergence_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u[dst].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: v[dst].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: w[dst].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: faces0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: rhs0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: p0.as_entire_binding() },
                ],
            })
        });
        let project_u_groups = make_pair(&|_src, dst| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid project u"),
                layout: &rw1_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: faces0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: u[dst].as_entire_binding() },
                ],
            })
        });
        let project_v_groups = make_pair(&|_src, dst| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid project v"),
                layout: &rw1_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: faces0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: v[dst].as_entire_binding() },
                ],
            })
        });
        let project_w_groups = make_pair(&|_src, dst| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid project w"),
                layout: &rw1_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: faces0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: w[dst].as_entire_binding() },
                ],
            })
        });

        Ok(Self {
            dims: grid.dims,
            ping: 0,
            skip_projection_control: grid.skip_projection_control,
            tracked_bytes,
            advect_scalar_pipeline,
            advect_u_pipeline,
            advect_v_pipeline,
            advect_w_pipeline,
            divergence_pipeline,
            rb_smooth_pipeline,
            restrict_pipeline,
            prolongate_pipeline,
            project_u_pipeline,
            project_v_pipeline,
            project_w_pipeline,
            u,
            v,
            w,
            theta,
            levels: levels_final,
            uniforms,
            uniform_group,
            uniform_slots: vec![FluidUniformSlot::default(); slot_count],
            advect_scalar_groups,
            advect_u_groups,
            advect_v_groups,
            advect_w_groups,
            divergence_groups,
            project_u_groups,
            project_v_groups,
            project_w_groups,
        })
    }

    /// Total resident GPU buffer bytes allocated and tracked by this [`FluidGpu`].
    #[must_use]
    pub const fn tracked_bytes(&self) -> u64 {
        self.tracked_bytes
    }

    /// Grid dimensions.
    #[must_use]
    pub const fn dims(&self) -> FluidDims {
        self.dims
    }

    /// Uploads `u, v, w, theta, p` from `grid` into the current active ping buffers.
    pub fn upload_state(&self, gpu: &Gpu, grid: &FluidGridF32) {
        let p = self.ping;
        tracked::write_buffer(gpu, &self.u[p], 0, bytemuck::cast_slice(&grid.u));
        tracked::write_buffer(gpu, &self.v[p], 0, bytemuck::cast_slice(&grid.v));
        tracked::write_buffer(gpu, &self.w[p], 0, bytemuck::cast_slice(&grid.w));
        tracked::write_buffer(gpu, &self.theta[p], 0, bytemuck::cast_slice(&grid.theta));
        tracked::write_buffer(gpu, &self.levels[0].p, 0, bytemuck::cast_slice(&grid.p));
    }

    /// Encodes one fluid simulation step of duration `dt` seconds onto `encoder`.
    ///
    /// Note: updates the shared dynamic-offset uniform buffer via `queue.write_buffer`, so callers
    /// advancing with different `dt` or `params` must submit one step per `CommandEncoder`.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `dt` is non-positive/non-finite, `params` are invalid, `omega`
    /// is outside `(0, 2)`, or `params.pressure_solver` is an unsupported Krylov variant
    /// (`Mgpcg`/`Pcg`).
    pub fn step(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
        params: &FluidParams,
    ) -> Result<(), FluidError> {
        self.step_timed(gpu, encoder, dt, params, None)
    }

    /// Encodes one fluid simulation step with optional [`FrameTiming`] pass timestamps.
    ///
    /// Note: updates the shared dynamic-offset uniform buffer via `queue.write_buffer`, so callers
    /// advancing with different `dt` or `params` must submit one step per `CommandEncoder`.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `dt` is non-positive/non-finite, `params` are invalid, `omega`
    /// is outside `(0, 2)`, or `params.pressure_solver` is an unsupported Krylov variant
    /// (`Mgpcg`/`Pcg`).
    pub fn step_timed(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
        params: &FluidParams,
        mut timing: Option<&mut FrameTiming<'_>>,
    ) -> Result<(), FluidError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(FluidError::InvalidParams(format!("dt must be positive and finite, got {dt}")));
        }
        validate_gpu_params(params)?;
        let (mode, omega) = match params.pressure_solver {
            PressureSolver::Multigrid { v_cycles, pre_smooth, post_smooth, coarsest_smooth, omega } => {
                if !omega.is_finite() || omega <= 0.0 || omega >= 2.0 {
                    return Err(FluidError::InvalidParams(format!(
                        "Multigrid omega must be in (0, 2), got {omega}"
                    )));
                }
                (
                    GpuPressureMode::Multigrid {
                        v_cycles,
                        pre_smooth,
                        post_smooth,
                        coarsest_smooth,
                        omega: omega as f32,
                    },
                    omega as f32,
                )
            }
            PressureSolver::RbSor { iterations, omega } => {
                if !omega.is_finite() || omega <= 0.0 || omega >= 2.0 {
                    return Err(FluidError::InvalidParams(format!(
                        "RB-SOR omega must be in (0, 2), got {omega}"
                    )));
                }
                (GpuPressureMode::RbSor { iterations, omega: omega as f32 }, omega as f32)
            }
            PressureSolver::Mgpcg { .. } | PressureSolver::Pcg { .. } => {
                return Err(FluidError::InvalidParams(
                    "FluidGpu supports PressureSolver::Multigrid and PressureSolver::RbSor only; use CPU FluidGridF64/F32 for MGPCG/PCG"
                        .into(),
                ));
            }
        };
        let _ = match mode {
            GpuPressureMode::Multigrid { omega, .. } | GpuPressureMode::RbSor { omega, .. } => omega,
        };

        self.populate_uniform_slots(dt, params, omega);
        tracked::write_buffer(gpu, &self.uniforms, 0, bytemuck::cast_slice(&self.uniform_slots));

        let src = self.ping;
        let nx = self.dims.nx as u32;
        let ny = self.dims.ny as u32;
        let nz = self.dims.nz as u32;

        // 1a. Advect + diffuse scalar first (explicit pass boundary before velocity pass reads theta_next).
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid advect scalar"),
                timestamp_writes: timing
                    .as_deref_mut()
                    .and_then(|t| t.compute_writes("gpu.fluid.advect_scalar")),
            });
            pass.set_pipeline(&self.advect_scalar_pipeline);
            pass.set_bind_group(0, &self.uniform_group, &[slot_offset(0)]);
            pass.set_bind_group(1, &self.advect_scalar_groups[src], &[]);
            pass.dispatch_workgroups(nx.div_ceil(4), ny.div_ceil(4), nz.div_ceil(4));
        }

        // 1b. Advect + diffuse momentum + buoyancy.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid advect vel"),
                timestamp_writes: timing
                    .as_deref_mut()
                    .and_then(|t| t.compute_writes("gpu.fluid.advect_vel")),
            });

            pass.set_pipeline(&self.advect_u_pipeline);
            pass.set_bind_group(0, &self.uniform_group, &[slot_offset(1)]);
            pass.set_bind_group(1, &self.advect_u_groups[src], &[]);
            pass.dispatch_workgroups((nx + 1).div_ceil(4), ny.div_ceil(4), nz.div_ceil(4));

            pass.set_pipeline(&self.advect_v_pipeline);
            pass.set_bind_group(0, &self.uniform_group, &[slot_offset(2)]);
            pass.set_bind_group(1, &self.advect_v_groups[src], &[]);
            pass.dispatch_workgroups(nx.div_ceil(4), (ny + 1).div_ceil(4), nz.div_ceil(4));

            pass.set_pipeline(&self.advect_w_pipeline);
            pass.set_bind_group(0, &self.uniform_group, &[slot_offset(3)]);
            pass.set_bind_group(1, &self.advect_w_groups[src], &[]);
            pass.dispatch_workgroups(nx.div_ceil(4), ny.div_ceil(4), (nz + 1).div_ceil(4));
        }

        if !self.skip_projection_control {
            // 2. Compute divergence and solve pressure via Multigrid V-cycle or RB-SOR.
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("fluid pressure"),
                    timestamp_writes: timing
                        .as_deref_mut()
                        .and_then(|t| t.compute_writes("gpu.fluid.pressure")),
                });

                pass.set_pipeline(&self.divergence_pipeline);
                pass.set_bind_group(0, &self.uniform_group, &[slot_offset(4)]);
                pass.set_bind_group(1, &self.divergence_groups[src], &[]);
                pass.dispatch_workgroups(nx.div_ceil(4), ny.div_ceil(4), nz.div_ceil(4));

                match mode {
                    GpuPressureMode::RbSor { iterations, .. } => {
                        self.dispatch_rb(&mut pass, 0, iterations, false);
                    }
                    GpuPressureMode::Multigrid {
                        v_cycles, pre_smooth, post_smooth, coarsest_smooth, ..
                    } => {
                        for _ in 0..v_cycles {
                            self.dispatch_v_cycle(&mut pass, 0, pre_smooth, post_smooth, coarsest_smooth);
                        }
                    }
                }
            }

            // 3. Subtract pressure gradient on open faces.
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("fluid project"),
                    timestamp_writes: timing.and_then(|t| t.compute_writes("gpu.fluid.project")),
                });

                pass.set_pipeline(&self.project_u_pipeline);
                pass.set_bind_group(0, &self.uniform_group, &[slot_offset(5)]);
                pass.set_bind_group(1, &self.project_u_groups[src], &[]);
                pass.dispatch_workgroups((nx + 1).div_ceil(4), ny.div_ceil(4), nz.div_ceil(4));

                pass.set_pipeline(&self.project_v_pipeline);
                pass.set_bind_group(0, &self.uniform_group, &[slot_offset(6)]);
                pass.set_bind_group(1, &self.project_v_groups[src], &[]);
                pass.dispatch_workgroups(nx.div_ceil(4), (ny + 1).div_ceil(4), nz.div_ceil(4));

                pass.set_pipeline(&self.project_w_pipeline);
                pass.set_bind_group(0, &self.uniform_group, &[slot_offset(7)]);
                pass.set_bind_group(1, &self.project_w_groups[src], &[]);
                pass.dispatch_workgroups(nx.div_ceil(4), ny.div_ceil(4), (nz + 1).div_ceil(4));
            }
        }

        self.ping = 1 - src;
        Ok(())
    }

    fn dispatch_rb(&self, pass: &mut wgpu::ComputePass<'_>, level: usize, sweeps: usize, reverse: bool) {
        let lvl = &self.levels[level];
        let base_slot = FIXED_SLOTS + 4 * level;
        let (first, second) = if reverse { (base_slot + 1, base_slot) } else { (base_slot, base_slot + 1) };
        let wg_x = lvl.nx.div_ceil(4);
        let wg_y = lvl.ny.div_ceil(4);
        let wg_z = lvl.nz.div_ceil(4);
        pass.set_pipeline(&self.rb_smooth_pipeline);
        for _ in 0..sweeps {
            pass.set_bind_group(0, &self.uniform_group, &[slot_offset(first)]);
            pass.set_bind_group(1, &lvl.rb_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);

            pass.set_bind_group(0, &self.uniform_group, &[slot_offset(second)]);
            pass.set_bind_group(1, &lvl.rb_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }
    }

    fn dispatch_v_cycle(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        level: usize,
        pre_smooth: usize,
        post_smooth: usize,
        coarsest_smooth: usize,
    ) {
        let last = self.levels.len() - 1;
        if level == last {
            for s in 0..coarsest_smooth {
                self.dispatch_rb(pass, level, 1, !s.is_multiple_of(2));
            }
            return;
        }
        self.dispatch_rb(pass, level, pre_smooth, false);

        // Restrict residual from `level` -> `level + 1`.
        {
            let coarse = &self.levels[level + 1];
            let restrict_slot = FIXED_SLOTS + 4 * level + 2;
            pass.set_pipeline(&self.restrict_pipeline);
            pass.set_bind_group(0, &self.uniform_group, &[slot_offset(restrict_slot)]);
            pass.set_bind_group(1, self.levels[level].restrict_group.as_ref().expect("restrict group"), &[]);
            pass.dispatch_workgroups(coarse.nx.div_ceil(4), coarse.ny.div_ceil(4), coarse.nz.div_ceil(4));
        }

        self.dispatch_v_cycle(pass, level + 1, pre_smooth, post_smooth, coarsest_smooth);

        // Prolongate correction from `level + 1` -> `level`.
        {
            let fine = &self.levels[level];
            let prolongate_slot = FIXED_SLOTS + 4 * level + 3;
            pass.set_pipeline(&self.prolongate_pipeline);
            pass.set_bind_group(0, &self.uniform_group, &[slot_offset(prolongate_slot)]);
            pass.set_bind_group(1, fine.prolongate_group.as_ref().expect("prolongate group"), &[]);
            pass.dispatch_workgroups(fine.nx.div_ceil(4), fine.ny.div_ceil(4), fine.nz.div_ceil(4));
        }

        self.dispatch_rb(pass, level, post_smooth, true);
    }

    fn populate_uniform_slots(&mut self, dt: f32, params: &FluidParams, omega: f32) {
        let scheme = match params.advect_scheme {
            AdvectionScheme::TvdVanLeer => 0u32,
            AdvectionScheme::Central => 1u32,
            AdvectionScheme::UpwindFirstOrder => 2u32,
        };
        let mut flag_bits = 0u32;
        if params.no_slip {
            flag_bits |= 1;
        }
        if params.non_conservative_scalar_control {
            flag_bits |= 2;
        }
        let phys0 = [self.dims.h as f32, dt, params.nu as f32, params.kappa as f32];
        let phys1 = [(params.gravity * params.beta) as f32, params.helmholtz_lambda as f32, omega, 1.0];
        let base_dims = [self.dims.nx as u32, self.dims.ny as u32, self.dims.nz as u32, 0];
        let flags = [0, 0, scheme, flag_bits];

        for slot in self.uniform_slots.iter_mut().take(FIXED_SLOTS) {
            slot.data = FluidUniform { dims: base_dims, cdims: [0; 4], flags, phys0, phys1 };
        }

        for l in 0..self.levels.len() {
            let lvl = &self.levels[l];
            let l_phys0 = [lvl.h, dt, params.nu as f32, params.kappa as f32];
            let base = FIXED_SLOTS + 4 * l;
            self.uniform_slots[base].data = FluidUniform {
                dims: [lvl.nx, lvl.ny, lvl.nz, 0],
                cdims: [0; 4],
                flags,
                phys0: l_phys0,
                phys1,
            };
            self.uniform_slots[base + 1].data = FluidUniform {
                dims: [lvl.nx, lvl.ny, lvl.nz, 1],
                cdims: [0; 4],
                flags,
                phys0: l_phys0,
                phys1,
            };
            if l + 1 < self.levels.len() {
                let coarse = &self.levels[l + 1];
                let [sx, sy, sz] = coarse.stride;
                let scale = 4.0 / (sx * sy * sz) as f32;
                let rp_phys1 = [phys1[0], phys1[1], omega, scale];
                let rp_cdims = [coarse.nx, coarse.ny, coarse.nz, sx];
                let rp_flags = [sy, sz, scheme, flag_bits];
                self.uniform_slots[base + 2].data = FluidUniform {
                    dims: [lvl.nx, lvl.ny, lvl.nz, 0],
                    cdims: rp_cdims,
                    flags: rp_flags,
                    phys0: l_phys0,
                    phys1: rp_phys1,
                };
                self.uniform_slots[base + 3].data = FluidUniform {
                    dims: [lvl.nx, lvl.ny, lvl.nz, 0],
                    cdims: rp_cdims,
                    flags: rp_flags,
                    phys0: l_phys0,
                    phys1: rp_phys1,
                };
            }
        }
    }

    /// Reads `u, v, w, theta, p` from the GPU back into `out` and recomputes `out.div`
    /// (blocking wait; for GPU parity tests and offline inspection only).
    ///
    /// # Errors
    /// Returns an error if `out.dims != self.dims` or GPU buffer mapping fails.
    pub fn read_state(&self, gpu: &Gpu, out: &mut FluidGridF32) -> Result<(), String> {
        if out.dims != self.dims {
            return Err(format!("output dims {:?} do not match FluidGpu {:?}", out.dims, self.dims));
        }
        let u_bytes = (out.u.len() * size_of::<f32>()) as u64;
        let v_bytes = (out.v.len() * size_of::<f32>()) as u64;
        let w_bytes = (out.w.len() * size_of::<f32>()) as u64;
        let t_bytes = (out.theta.len() * size_of::<f32>()) as u64;
        let p_bytes = (out.p.len() * size_of::<f32>()) as u64;
        let total_bytes = u_bytes + v_bytes + w_bytes + t_bytes + p_bytes;

        let staging = tracked::buffer(
            gpu,
            K::Readback,
            "fluid state readback",
            total_bytes,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );

        let src = self.ping;
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut offset = 0u64;
        encoder.copy_buffer_to_buffer(&self.u[src], 0, &staging, offset, u_bytes);
        offset += u_bytes;
        encoder.copy_buffer_to_buffer(&self.v[src], 0, &staging, offset, v_bytes);
        offset += v_bytes;
        encoder.copy_buffer_to_buffer(&self.w[src], 0, &staging, offset, w_bytes);
        offset += w_bytes;
        encoder.copy_buffer_to_buffer(&self.theta[src], 0, &staging, offset, t_bytes);
        offset += t_bytes;
        encoder.copy_buffer_to_buffer(&self.levels[0].p, 0, &staging, offset, p_bytes);
        gpu.queue.submit([encoder.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        gpu.wait_idle()?;
        rx.recv()
            .map_err(|e| format!("fluid readback channel closed: {e}"))?
            .map_err(|e| format!("mapping fluid readback buffer: {e}"))?;
        let mapped = slice.get_mapped_range().map_err(|e| format!("reading mapped fluid buffer: {e}"))?;

        let copy_f32 = |byte_off: u64, dst: &mut [f32]| {
            let start = byte_off as usize;
            let end = start + std::mem::size_of_val(dst);
            for (d, chunk) in dst.iter_mut().zip(mapped[start..end].as_chunks::<4>().0) {
                *d = f32::from_le_bytes(*chunk);
            }
        };

        let mut off = 0u64;
        copy_f32(off, &mut out.u);
        off += u_bytes;
        copy_f32(off, &mut out.v);
        off += v_bytes;
        copy_f32(off, &mut out.w);
        off += w_bytes;
        copy_f32(off, &mut out.theta);
        off += t_bytes;
        copy_f32(off, &mut out.p);

        drop(mapped);
        staging.unmap();
        out.compute_divergence();
        Ok(())
    }
}

#[inline]
const fn slot_offset(slot: usize) -> u32 {
    (slot * SLOT_BYTES) as u32
}

fn validate_gpu_params(params: &FluidParams) -> Result<(), FluidError> {
    params.validate()?;
    if !params.thermal_bc.is_all_adiabatic() {
        return Err(FluidError::InvalidParams(
            "FluidGpu supports adiabatic thermal walls only; use CPU FluidGridF64/F32 for isothermal Dirichlet walls"
                .into(),
        ));
    }
    if !params.wall_slip.is_uniform(params.no_slip) {
        return Err(FluidError::InvalidParams(
            "FluidGpu supports uniform wall_slip matching FluidParams::no_slip only; use CPU FluidGridF64/F32 for per-face slip"
                .into(),
        ));
    }
    if params.time_integrator != TimeIntegrator::ForwardEuler {
        return Err(FluidError::InvalidParams(
            "FluidGpu supports TimeIntegrator::ForwardEuler only; use CPU FluidGridF64/F32 for SSP-RK2/SSP-RK3"
                .into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f5_fluid_wgsl_validates_for_core_web_and_storage_limit() {
        let src = compute_source();
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("fluid.wgsl failed naga parse:\n{}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("fluid.wgsl failed core WebGPU naga validation: {e:?}"));

        let storage_count = src.matches("var<storage,").count();
        assert!(
            storage_count <= 8,
            "fluid.wgsl declares {storage_count} storage buffers, exceeding WebGPU's 8-buffer default"
        );
        assert!(
            include_str!("../../../xtask/src/web.rs").contains("fluid.wgsl"),
            "fluid.wgsl must be registered in xtask/src/web.rs WGSL_MODULES"
        );

        // Paired failing control: invalid WGSL fails naga parse.
        let broken = src.replacen("fn tvd_face_value", "fn tvd_face_value_broken", 1);
        assert_ne!(broken, src);
        let broken_mod = naga::front::wgsl::parse_str(&broken);
        let valid_err = broken_mod.is_err()
            || naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&broken_mod.unwrap())
            .is_err();
        assert!(valid_err, "control: broken fluid.wgsl must fail naga");
    }

    #[test]
    fn hc1_fluid_device_param_guard_rejects_cavity_only_options() {
        use cav_core::fluid::{DomainThermalBoundaries, DomainWallSlip};

        assert!(validate_gpu_params(&FluidParams::default()).is_ok());

        let dirichlet = FluidParams {
            thermal_bc: DomainThermalBoundaries::differentially_heated_x(0.5, -0.5),
            ..FluidParams::default()
        };
        assert!(matches!(validate_gpu_params(&dirichlet), Err(FluidError::InvalidParams(_))));

        let slab_slip =
            FluidParams { wall_slip: DomainWallSlip::slab_y_free_slip(), ..FluidParams::default() };
        assert!(matches!(validate_gpu_params(&slab_slip), Err(FluidError::InvalidParams(_))));

        let rk2 = FluidParams { time_integrator: TimeIntegrator::SspRk2, ..FluidParams::default() };
        assert!(matches!(validate_gpu_params(&rk2), Err(FluidError::InvalidParams(_))));
    }
}
