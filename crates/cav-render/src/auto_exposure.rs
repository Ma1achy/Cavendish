//! GPU 256-bin `log2` luminance histogram and `[50%, 95%]` percentile automatic exposure
//! (`TASK-S21-24`, `TASK-S21-40`, `docs/research/bloom-and-post.md` §1.4).
//!
//! Lazily allocated ONLY inside `HdrGpuState` when `PostSpec::auto_exposure != AutoExposureSpec::Off`,
//! adding `0 B` VRAM on `LookSpec::data()` and non-`Shaded` draw styles. Uses monotonic `u64`
//! `source_id` keys (zero pointer-keyed GPU bind-group caches).

use bytemuck::{Pod, Zeroable};
use cav_core::photometry::{
    AUTO_EXPOSURE_KEY_TARGET, AUTO_EXPOSURE_TAU_S, AUTO_EXPOSURE_VIRTUAL_DT_S, AutoExposureControl,
    HISTOGRAM_BINS,
};
use cav_gpu::{Gpu, wgpu};
use cav_sim::look::AutoExposureSpec;

use crate::gpu_time::FrameTiming;
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer};

/// Standalone WGSL source for the luminance histogram and percentile reduction passes.
pub const AUTO_EXPOSURE_WGSL: &str = include_str!("auto_exposure.wgsl");

/// 32-byte uniform block read by `auto_exposure.wgsl` (`@binding(0)`).
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct AutoExposureUniform {
    /// `[width, height, control_code, mode_code]`.
    pub dims: [u32; 4],
    /// `[manual_ev, key_target, virtual_dt_s, tau_s]`.
    pub params: [f32; 4],
}

const _: () = assert!(size_of::<AutoExposureUniform>() == 32);

/// 32-byte GPU output & adaptive-state buffer written by `cs_luminance_reduce` (`@binding(3)` in
/// `auto_exposure.wgsl` and `@binding(4)` in `hdr.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct AutoExposureOutput {
    /// `[effective_ev, effective_ev_scale, metered_ev, total_pixels_f32]`.
    pub values: [f32; 4],
    /// `[adaptive_ev_state, initialized_flag, 0.0, 0.0]`.
    pub state: [f32; 4],
}

const _: () = assert!(size_of::<AutoExposureOutput>() == 32);

impl Default for AutoExposureOutput {
    fn default() -> Self {
        Self { values: [0.0, 1.0, 0.0, 0.0], state: [0.0, 0.0, 0.0, 0.0] }
    }
}

/// CPU readback snapshot of the last GPU auto-exposure pass (`TASK-S21-40` tests).
#[derive(Clone, Debug, PartialEq)]
pub struct AutoExposureReadback {
    /// 256-bin integer `log2` luminance histogram.
    pub histogram: [u32; HISTOGRAM_BINS],
    /// Effective final-pass EV (`clamp(auto_ev + manual_ev, -24, 24)`).
    pub effective_ev: f32,
    /// Linear scale `exp2(effective_ev)`.
    pub effective_ev_scale: f32,
    /// Raw metered target EV from `[50%, 95%]` (or geometric mean control) before `manual_ev`.
    pub metered_ev: f32,
    /// Number of pixels accumulated in `histogram`.
    pub total_pixels: u32,
}

/// Compiled compute pipelines and GPU buffers for automatic exposure histogram metering.
#[derive(Debug)]
pub(crate) struct AutoExposureGpu {
    layout: wgpu::BindGroupLayout,
    clear_pipeline: wgpu::ComputePipeline,
    hist_pipeline: wgpu::ComputePipeline,
    reduce_pipeline: wgpu::ComputePipeline,
    uniform: TrackedBuffer,
    histogram: TrackedBuffer,
    cached_group: Option<(u64, wgpu::BindGroup)>,
}

impl AutoExposureGpu {
    pub(crate) fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("auto exposure"),
            source: wgpu::ShaderSource::Wgsl(AUTO_EXPOSURE_WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("auto exposure"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<AutoExposureUniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new((HISTOGRAM_BINS * 4) as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<AutoExposureOutput>() as u64),
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("auto exposure"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make_pipe = |label, entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let clear_pipeline = make_pipe("auto exposure clear", "cs_luminance_clear");
        let hist_pipeline = make_pipe("auto exposure histogram", "cs_luminance_histogram");
        let reduce_pipeline = make_pipe("auto exposure reduce", "cs_luminance_reduce");

        cav_prof::count!(work, "gpu.buffers_created", 2);
        let uniform = tracked::buffer(
            gpu,
            K::Globals,
            "auto exposure uniform",
            size_of::<AutoExposureUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let histogram = tracked::buffer(
            gpu,
            K::Other,
            "auto exposure histogram",
            (HISTOGRAM_BINS * 4) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );

        Self {
            layout,
            clear_pipeline,
            hist_pipeline,
            reduce_pipeline,
            uniform,
            histogram,
            cached_group: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        source_id: u64,
        resolved_view: &wgpu::TextureView,
        out_buffer: &TrackedBuffer,
        pane_size: [u32; 2],
        mode: AutoExposureSpec,
        manual_ev: f32,
        control: AutoExposureControl,
        workgroups_override: Option<u32>,
        timing: &mut FrameTiming<'_>,
    ) -> (u64, u64, u64) {
        let mode_code = match mode {
            AutoExposureSpec::Off => 0,
            AutoExposureSpec::Instant => 1,
            AutoExposureSpec::Adaptive => 2,
        };
        let ctrl_code = match control {
            AutoExposureControl::Percentile50To95 => 0,
            AutoExposureControl::GeometricMeanNoRejection => 1,
        };
        let u = AutoExposureUniform {
            dims: [pane_size[0].max(1), pane_size[1].max(1), ctrl_code, mode_code],
            params: [manual_ev, AUTO_EXPOSURE_KEY_TARGET, AUTO_EXPOSURE_VIRTUAL_DT_S, AUTO_EXPOSURE_TAU_S],
        };
        tracked::write_buffer(gpu, &self.uniform, 0, bytemuck::bytes_of(&u));

        if !self.cached_group.as_ref().is_some_and(|(id, _)| *id == source_id) {
            let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("auto exposure"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(resolved_view),
                    },
                    wgpu::BindGroupEntry { binding: 2, resource: self.histogram.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: out_buffer.as_entire_binding() },
                ],
            });
            self.cached_group = Some((source_id, bg));
        }
        let bg = &self.cached_group.as_ref().expect("set above").1;

        let default_wg = (pane_size[0].max(1) * pane_size[1].max(1)).div_ceil(64).clamp(1, 256);
        let hist_wgs = workgroups_override.unwrap_or(default_wg).max(1);

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("auto exposure clear"),
                timestamp_writes: timing.compute_writes("gpu.auto_exposure_clear"),
            });
            cpass.set_pipeline(&self.clear_pipeline);
            cpass.set_bind_group(0, bg, &[]);
            cpass.dispatch_workgroups(4, 1, 1);
        }
        {
            let mut hpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("auto exposure histogram"),
                timestamp_writes: timing.compute_writes("gpu.auto_exposure_histogram"),
            });
            hpass.set_pipeline(&self.hist_pipeline);
            hpass.set_bind_group(0, bg, &[]);
            hpass.dispatch_workgroups(hist_wgs, 1, 1);
        }
        {
            let mut rpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("auto exposure reduce"),
                timestamp_writes: timing.compute_writes("gpu.auto_exposure_reduce"),
            });
            rpass.set_pipeline(&self.reduce_pipeline);
            rpass.set_bind_group(0, bg, &[]);
            rpass.dispatch_workgroups(1, 1, 1);
        }

        (3, 3, size_of::<AutoExposureUniform>() as u64)
    }

    pub(crate) fn readback(
        &self,
        gpu: &Gpu,
        out_buffer: &TrackedBuffer,
    ) -> Result<AutoExposureReadback, String> {
        let hist_staging = tracked::buffer(
            gpu,
            K::Readback,
            "auto exposure histogram readback",
            (HISTOGRAM_BINS * 4) as u64,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        let out_staging = tracked::buffer(
            gpu,
            K::Readback,
            "auto exposure output readback",
            size_of::<AutoExposureOutput>() as u64,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("auto exposure readback"),
        });
        encoder.copy_buffer_to_buffer(
            self.histogram.raw(),
            0,
            hist_staging.raw(),
            0,
            (HISTOGRAM_BINS * 4) as u64,
        );
        encoder.copy_buffer_to_buffer(
            out_buffer.raw(),
            0,
            out_staging.raw(),
            0,
            size_of::<AutoExposureOutput>() as u64,
        );
        gpu.queue.submit([encoder.finish()]);

        let hist_bytes = gpu.read_buffer(hist_staging.raw())?;
        let out_bytes = gpu.read_buffer(out_staging.raw())?;
        drop(hist_staging);
        drop(out_staging);

        let mut histogram = [0_u32; HISTOGRAM_BINS];
        for (i, chunk) in hist_bytes.as_chunks::<4>().0.iter().enumerate() {
            if i < HISTOGRAM_BINS {
                histogram[i] = u32::from_le_bytes(*chunk);
            }
        }
        let out: AutoExposureOutput = *bytemuck::from_bytes(&out_bytes[..size_of::<AutoExposureOutput>()]);
        Ok(AutoExposureReadback {
            histogram,
            effective_ev: out.values[0],
            effective_ev_scale: out.values[1],
            metered_ev: out.values[2],
            total_pixels: out.values[3].round().max(0.0) as u32,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_exposure_wgsl_validates_in_naga() {
        let module = naga::front::wgsl::parse_str(AUTO_EXPOSURE_WGSL)
            .map_err(|e| e.emit_to_string(AUTO_EXPOSURE_WGSL));
        let module = module.expect("parse auto_exposure.wgsl");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .expect("validate auto_exposure.wgsl");
    }
}
