//! Core WebGPU compute pass for fluid tower gravitational response dot products and per-cell
//! phase contributions (`TASK-S8-03`, `RC4`, `plan/REBUILD.md` §5).
//!
//! Executes `fluid_response.wgsl` (`4` storage buffers `<= 8`, zero storage buffers in vertex
//! shaders) to compute `c_i = W_i * m_i` and workgroup-reduced partial sums in one GPU pass per
//! frame, with all GPU allocations tracked via [`crate::tracked`].

use bytemuck::{Pod, Zeroable};
use cav_core::fluid::{FluidDims, FluidError, FluidResponseControl, FluidResponseMap};
use cav_gpu::Gpu;

use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer};

const WORKGROUP_SIZE: usize = 256;
const FLAG_OMIT_GEOM: u32 = 1;
const FLAG_WRONG_SIGN: u32 = 2;
const FLAG_ABS_CONTRIB: u32 = 4;

/// WGSL source for `fluid_response.wgsl`.
#[must_use]
pub fn compute_source() -> &'static str {
    include_str!("fluid_response.wgsl")
}

/// Packed uniform block matching `FluidResponseUniform` in `fluid_response.wgsl` (`32` bytes).
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub struct FluidResponseUniform {
    /// `[cell_count, num_workgroups, flags, 0]`.
    pub cfg: [u32; 4],
    /// `[scale, 0, 0, 0]`.
    pub scale: [f32; 4],
}

const _: () = assert!(size_of::<FluidResponseUniform>() == 32);

/// GPU evaluation result from [`FluidResponseGpu::evaluate_masses`].
#[derive(Clone, Debug, PartialEq)]
pub struct GpuResponseEvaluation {
    /// Total phase shift `sum_i c_i` (`rad`) summed across GPU workgroup partial sums.
    pub total_phase_rad: f32,
    /// Per-cell signed phase contributions `c_i` (`rad`) read back from GPU (`None` if omitted).
    pub cell_phase_rad: Option<Vec<f32>>,
    /// Number of workgroups dispatched.
    pub workgroups: u32,
}

/// Resident GPU state and compute pipeline for one-pass fluid response dot products.
pub struct FluidResponseGpu {
    dims: FluidDims,
    cell_count: usize,
    workgroups: u32,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    uniform: TrackedBuffer,
    weights: TrackedBuffer,
    masses: TrackedBuffer,
    contributions: TrackedBuffer,
    partials: TrackedBuffer,
    readback_partials: TrackedBuffer,
    readback_contributions: TrackedBuffer,
}

impl std::fmt::Debug for FluidResponseGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FluidResponseGpu")
            .field("dims", &self.dims)
            .field("cell_count", &self.cell_count)
            .field("bytes_live", &self.bytes_live())
            .finish()
    }
}

impl FluidResponseGpu {
    /// Allocates GPU buffers and compute pipeline for `response`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if `cell_count == 0`, or [`FluidError::InvalidParams`]
    /// if any buffer exceeds `max_storage_buffer_binding_size`.
    pub fn new(gpu: &Gpu, response: &FluidResponseMap) -> Result<Self, FluidError> {
        let cell_count = response.dims.cell_count();
        if cell_count == 0 {
            return Err(FluidError::InvalidDims("fluid grid must have >= 1 cell".into()));
        }
        let array_bytes = (cell_count * size_of::<f32>()) as u64;
        let max_storage = gpu.device.limits().max_storage_buffer_binding_size;
        if array_bytes > max_storage {
            return Err(FluidError::InvalidParams(format!(
                "response buffer {array_bytes} B exceeds device max_storage_buffer_binding_size {max_storage} B"
            )));
        }

        let workgroups = cell_count.div_ceil(WORKGROUP_SIZE) as u32;
        let max_workgroups = gpu.device.limits().max_compute_workgroups_per_dimension;
        if workgroups > max_workgroups {
            return Err(FluidError::InvalidParams(format!(
                "dispatch workgroups {workgroups} exceeds device max_compute_workgroups_per_dimension {max_workgroups}"
            )));
        }
        let partials_bytes = (workgroups as usize * size_of::<f32>()) as u64;

        let uniform = tracked::buffer(
            gpu,
            K::Globals,
            "fluid response uniform",
            size_of::<FluidResponseUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let weights_f32 = response.mass_weights_f32();
        let weights = tracked::buffer_init(
            gpu,
            K::Other,
            "fluid response weights",
            bytemuck::cast_slice(&weights_f32),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let masses = tracked::buffer(
            gpu,
            K::Other,
            "fluid response masses",
            array_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let contributions = tracked::buffer(
            gpu,
            K::Other,
            "fluid response contributions",
            array_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let partials = tracked::buffer(
            gpu,
            K::Other,
            "fluid response partials",
            partials_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let readback_partials = tracked::buffer(
            gpu,
            K::Readback,
            "fluid response partials readback",
            partials_bytes,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let readback_contributions = tracked::buffer(
            gpu,
            K::Readback,
            "fluid response contributions readback",
            array_bytes,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );

        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid response"),
            source: wgpu::ShaderSource::Wgsl(compute_source().into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid response layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid response pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fluid response dot"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("cs_response_dot"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid response bg"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: weights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: masses.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: contributions.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: partials.as_entire_binding() },
            ],
        });

        Ok(Self {
            dims: response.dims,
            cell_count,
            workgroups,
            pipeline,
            bind_group,
            uniform,
            weights,
            masses,
            contributions,
            partials,
            readback_partials,
            readback_contributions,
        })
    }

    /// Total GPU bytes currently allocated by this [`FluidResponseGpu`].
    #[must_use]
    pub fn bytes_live(&self) -> u64 {
        self.uniform.size()
            + self.weights.size()
            + self.masses.size()
            + self.contributions.size()
            + self.partials.size()
            + self.readback_partials.size()
            + self.readback_contributions.size()
    }

    /// Dispatches one GPU pass over `cell_masses_kg`, reading back partial sums and optionally
    /// per-cell contributions.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `cell_masses_kg.len() != cell_count`, or
    /// [`FluidError::InvalidParams`] if any mass is non-finite or GPU readback fails.
    pub fn evaluate_masses(
        &self,
        gpu: &Gpu,
        cell_masses_kg: &[f32],
        control: FluidResponseControl,
        readback_cells: bool,
    ) -> Result<GpuResponseEvaluation, FluidError> {
        if cell_masses_kg.len() != self.cell_count {
            return Err(FluidError::MaskMismatch(format!(
                "cell_masses_kg length {} does not match grid cell count {}",
                cell_masses_kg.len(),
                self.cell_count
            )));
        }
        if cell_masses_kg.iter().any(|m| !m.is_finite()) {
            return Err(FluidError::InvalidParams("cell_masses_kg contains non-finite values".into()));
        }

        let mut flags = 0u32;
        match control {
            FluidResponseControl::None | FluidResponseControl::PointSingularControl => {}
            FluidResponseControl::OmitGeometryWeightControl => flags |= FLAG_OMIT_GEOM,
            FluidResponseControl::WrongSignControl => flags |= FLAG_WRONG_SIGN,
            FluidResponseControl::AbsoluteContributionControl => flags |= FLAG_ABS_CONTRIB,
        }
        let u = FluidResponseUniform {
            cfg: [self.cell_count as u32, self.workgroups, flags, 0],
            scale: [1.0, 0.0, 0.0, 0.0],
        };
        tracked::write_buffer(gpu, &self.uniform, 0, bytemuck::bytes_of(&u));
        tracked::write_buffer(gpu, &self.masses, 0, bytemuck::cast_slice(cell_masses_kg));

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("fluid response dot") });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid response dot"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            self.partials.raw(),
            0,
            self.readback_partials.raw(),
            0,
            self.partials.size(),
        );
        if readback_cells {
            encoder.copy_buffer_to_buffer(
                self.contributions.raw(),
                0,
                self.readback_contributions.raw(),
                0,
                self.contributions.size(),
            );
        }
        gpu.queue.submit([encoder.finish()]);

        let partials_slice = self.readback_partials.slice(..);
        let (tx_p, rx_p) = std::sync::mpsc::channel();
        partials_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx_p.send(res);
        });
        let cells_rx = readback_cells.then(|| {
            let cells_slice = self.readback_contributions.slice(..);
            let (tx_c, rx_c) = std::sync::mpsc::channel();
            cells_slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx_c.send(res);
            });
            rx_c
        });

        gpu.wait_idle().map_err(|e| FluidError::InvalidParams(format!("GPU wait_idle failed: {e}")))?;

        let partials_vec =
            finish_f32_readback(&self.readback_partials, &partials_slice, &rx_p, self.workgroups as usize)?;
        let total_phase_rad: f32 = partials_vec.into_iter().sum();
        let cell_phase_rad = if let Some(rx_c) = cells_rx {
            let cells_slice = self.readback_contributions.slice(..);
            Some(finish_f32_readback(&self.readback_contributions, &cells_slice, &rx_c, self.cell_count)?)
        } else {
            None
        };

        Ok(GpuResponseEvaluation { total_phase_rad, cell_phase_rad, workgroups: self.workgroups })
    }
}

fn finish_f32_readback(
    buf: &TrackedBuffer,
    slice: &wgpu::BufferSlice<'_>,
    rx: &std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    count: usize,
) -> Result<Vec<f32>, FluidError> {
    rx.recv()
        .map_err(|_| FluidError::InvalidParams("GPU buffer map channel closed".into()))?
        .map_err(|e| FluidError::InvalidParams(format!("GPU buffer map failed: {e:?}")))?;
    let view = slice
        .get_mapped_range()
        .map_err(|e| FluidError::InvalidParams(format!("GPU buffer get_mapped_range failed: {e}")))?;
    let floats: &[f32] = bytemuck::cast_slice(&view);
    let out = floats[..count].to_vec();
    drop(view);
    buf.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_wgsl_core(source: &str) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
    }

    #[test]
    fn fluid_response_wgsl_validates_in_core_webgpu_and_within_storage_limit() {
        let src = compute_source();
        validate_wgsl_core(src).expect("fluid_response.wgsl must validate under Capabilities::empty()");
        let storage_bindings = src.matches("var<storage,").count();
        assert!(storage_bindings <= 4, "expected <= 4 storage bindings, found {storage_bindings}");
        let broken = src.replace("workgroupBarrier()", "workgroupBarrier_broken()");
        assert_ne!(broken, src);
        assert!(validate_wgsl_core(&broken).is_err());
    }
}
