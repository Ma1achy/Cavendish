//! Rung 4 (`EmissiveQuality::TopK`): per-pixel shadowed top-K (`K = 1..=4`) emitters with
//! golden-ratio blue-noise jittered voxel rays, temporal reprojection (`prev_view_proj`),
//! depth-aware 3x3 spatial filtering, and per-frame caps (`TASK-S21-14`, `T11`,
//! `docs/research/emissive-light.md` §§3.4, 6).

use bytemuck::{Pod, Zeroable};
use cav_core::Vec3;
use cav_gpu::{Gpu, wgpu};

use crate::camera::Camera;
use crate::gpu_time::{FrameTiming, GpuFrameTimes};
use crate::haze::HazeCore;
use crate::hdr::HDR_FORMAT;
use crate::light_volume::Box3;
use crate::renderer::COLOUR_FORMAT;
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer, TrackedTexture};

/// Maximum top-K emitters evaluated per pixel (`K = 4`).
pub const MAX_TOPK_K: u32 = 4;
/// Maximum candidate emitters uploaded for per-pixel top-K selection.
pub const MAX_TOPK_CANDIDATES: usize = 32;
/// Hard shader ceiling on voxel DDA shadow steps per top-K ray (`topk.wgsl`).
pub const MAX_TOPK_RAY_STEPS: u32 = 64;
/// Default desktop per-frame GPU time cap for the top-K pass, milliseconds.
pub const DEFAULT_TOPK_DESKTOP_CAP_MS: f64 = 3.0;
/// Default web/phone per-frame GPU time cap for the top-K pass, milliseconds.
pub const DEFAULT_TOPK_WEB_CAP_MS: f64 = 2.0;

/// Compute WGSL source for `TopKGpu`.
#[must_use]
pub const fn compute_shader_source() -> &'static str {
    include_str!("topk.wgsl")
}

/// Composite WGSL source for `TopKGpu`.
#[must_use]
pub const fn composite_shader_source() -> &'static str {
    include_str!("topk_composite.wgsl")
}

/// Test-only control switch for `TopK` caps and temporal accumulation (`T11`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TopKControl {
    /// Production behaviour: respects per-frame `TopKCaps` and temporal reprojection.
    #[default]
    None,
    /// Control arm: disables frame-time and `K` reduction caps (`K = 4`, `64` steps).
    Uncapped,
    /// Control arm: forces `alpha = 1.0` (no temporal accumulation).
    ForceZeroHistory,
}

/// Per-frame budget caps for [`cav_sim::look::EmissiveQuality::TopK`] (`T11`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TopKCaps {
    /// Maximum emitters shadowed per pixel (`1..=4`).
    pub max_k: u32,
    /// Maximum voxel DDA steps per shadow ray (`<= MAX_TOPK_RAY_STEPS`).
    pub max_ray_steps: u32,
    /// Optional GPU pass time cap in milliseconds; exceeding it steps `K` down and emits a badge.
    pub frame_time_cap_ms: Option<f64>,
}

impl Default for TopKCaps {
    fn default() -> Self {
        Self::desktop()
    }
}

impl TopKCaps {
    /// Desktop / GTX 1660 SUPER cap profile (`K <= 4`, `48` steps, `3.0 ms` GPU time cap).
    #[must_use]
    pub const fn desktop() -> Self {
        Self { max_k: MAX_TOPK_K, max_ray_steps: 48, frame_time_cap_ms: Some(DEFAULT_TOPK_DESKTOP_CAP_MS) }
    }

    /// WebGPU / phone cap profile (`K <= 2`, `24` steps, `2.0 ms` GPU time cap).
    #[must_use]
    pub const fn web() -> Self {
        Self { max_k: 2, max_ray_steps: 24, frame_time_cap_ms: Some(DEFAULT_TOPK_WEB_CAP_MS) }
    }

    /// Uncapped profile for `T11` failing-control testing.
    #[must_use]
    pub const fn uncapped() -> Self {
        Self { max_k: MAX_TOPK_K, max_ray_steps: MAX_TOPK_RAY_STEPS, frame_time_cap_ms: None }
    }
}

/// Per-frame planned `TopK` parameters and optional cap badge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopKPlan {
    /// Whether `TopKGpu` runs this frame (`false` when stepped down to `LightVolume` or empty).
    pub active: bool,
    /// Effective `K` (`1..=4`, `0` when inactive).
    pub k: u32,
    /// Maximum shadow ray steps (`<= MAX_TOPK_RAY_STEPS`).
    pub steps: u32,
    /// Optional user-visible cap badge (`None` when uncapped within budget).
    pub note: Option<String>,
}

/// Adaptive frame-time cap state for `TopKGpu`.
#[derive(Clone, Debug)]
pub struct TopKCapState {
    effective_k: u32,
    last_frame_observed: u64,
    note: Option<String>,
}

impl Default for TopKCapState {
    fn default() -> Self {
        Self { effective_k: MAX_TOPK_K, last_frame_observed: 0, note: None }
    }
}

impl TopKCapState {
    /// Resets adaptive cap state back to full `K = 4`.
    pub fn reset(&mut self) {
        self.effective_k = MAX_TOPK_K;
        self.last_frame_observed = 0;
        self.note = None;
    }

    /// Updates adaptive `K` from the latest GPU frame timestamps and computes this frame's [`TopKPlan`].
    pub fn plan(
        &mut self,
        caps: &TopKCaps,
        control: TopKControl,
        latest_times: Option<&GpuFrameTimes>,
        next_frame: u64,
        candidate_count: usize,
    ) -> TopKPlan {
        if candidate_count == 0 {
            return TopKPlan { active: false, k: 0, steps: 0, note: None };
        }
        if control == TopKControl::Uncapped {
            return TopKPlan { active: true, k: MAX_TOPK_K, steps: MAX_TOPK_RAY_STEPS, note: None };
        }
        let ceiling_k = caps.max_k.clamp(1, MAX_TOPK_K);
        if self.effective_k > ceiling_k {
            self.effective_k = ceiling_k;
        }

        // Note: when `effective_k == 0`, `active == false`, so `gpu.topk` emits no timestamps
        // (`topk_ms == 0.0`). Step-down to `light_volume` intentionally remains sticky across
        // frames until `TopKCapState::reset()` (matching `PostCapState`/`HazeCapState`) to prevent
        // frame-to-frame pass toggling flicker.
        if let (Some(cap_ms), Some(times)) = (caps.frame_time_cap_ms, latest_times)
            && times.frame > self.last_frame_observed
        {
            self.last_frame_observed = times.frame;
            let topk_ms = times
                .scopes
                .iter()
                .filter(|s| s.name == "gpu.topk" || s.name == "gpu.topk_composite")
                .map(|s| s.ms)
                .sum::<f64>();
            if topk_ms > cap_ms && self.effective_k > 0 {
                self.effective_k -= 1;
                self.note = Some(if self.effective_k == 0 {
                    format!(
                        "emissive: top-K stepped down to light_volume ({topk_ms:.2} ms > {cap_ms:.1} ms cap)"
                    )
                } else {
                    format!(
                        "emissive: top-K capped to K={} ({topk_ms:.2} ms > {cap_ms:.1} ms cap)",
                        self.effective_k
                    )
                });
            } else if topk_ms > 0.0 && topk_ms < 0.5 * cap_ms && self.effective_k < ceiling_k {
                self.effective_k += 1;
                if self.effective_k == ceiling_k {
                    self.note = None;
                }
            }
        }

        let _ = next_frame;
        if self.effective_k == 0 {
            return TopKPlan { active: false, k: 0, steps: 0, note: self.note.clone() };
        }
        let note = if self.note.is_some() {
            self.note.clone()
        } else if ceiling_k < MAX_TOPK_K {
            Some(format!("emissive: top-K capped to K={ceiling_k} (platform cap)"))
        } else {
            None
        };
        TopKPlan {
            active: true,
            k: self.effective_k.min(ceiling_k),
            steps: caps.max_ray_steps.clamp(1, MAX_TOPK_RAY_STEPS),
            note,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TopKEmitterGpu {
    pos_rad: [f32; 4],
    power_lobe: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TopKUniform {
    inv_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    eye_ortho: [f32; 4],
    cam_fwd: [f32; 4],
    grid_shift_pitch: [f32; 4],
    prev_delta_valid: [f32; 4],
    dims: [u32; 4],
    counts: [u32; 4],
    occ_lo: [i32; 4],
    occ_hi: [i32; 4],
}

#[derive(Debug)]
struct TopKScratch {
    pane_id: u64,
    pane_token: std::sync::Weak<()>,
    size: [u32; 2],
    _history: [TrackedTexture; 2],
    views: [wgpu::TextureView; 2],
    _depth_hist: [TrackedTexture; 2],
    depth_views: [wgpu::TextureView; 2],
    comp_groups: [wgpu::BindGroup; 2],
    parity: usize,
    prev_view_proj_f64: Option<cav_core::Mat4>,
    prev_origin: Option<Vec3>,
    frame_index: u32,
}

impl TopKScratch {
    fn new(
        gpu: &Gpu,
        pane_id: u64,
        pane_token: std::sync::Weak<()>,
        comp_layout: &wgpu::BindGroupLayout,
        resolved_depth_view: &wgpu::TextureView,
        pane_size: [u32; 2],
    ) -> Self {
        let hw = pane_size[0].max(1).div_ceil(2);
        let hh = pane_size[1].max(1).div_ceil(2);
        let make_hist_tex = |idx| {
            tracked::texture(
                gpu,
                K::Other,
                &wgpu::TextureDescriptor {
                    label: Some(&format!("topk history {pane_id} {idx}")),
                    size: wgpu::Extent3d { width: hw, height: hh, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )
        };
        let make_depth_tex = |idx| {
            tracked::texture(
                gpu,
                K::Other,
                &wgpu::TextureDescriptor {
                    label: Some(&format!("topk prev depth {pane_id} {idx}")),
                    size: wgpu::Extent3d { width: hw, height: hh, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R32Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )
        };
        let t0 = make_hist_tex(0);
        let t1 = make_hist_tex(1);
        let v0 = t0.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let v1 = t1.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let d0 = make_depth_tex(0);
        let d1 = make_depth_tex(1);
        let dv0 = d0.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let dv1 = d1.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let make_comp_bg = |view: &wgpu::TextureView| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("topk composite"),
                layout: comp_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                    },
                ],
            })
        };
        let cg0 = make_comp_bg(&v0);
        let cg1 = make_comp_bg(&v1);
        Self {
            pane_id,
            pane_token,
            size: [hw, hh],
            _history: [t0, t1],
            views: [v0, v1],
            _depth_hist: [d0, d1],
            depth_views: [dv0, dv1],
            comp_groups: [cg0, cg1],
            parity: 0,
            prev_view_proj_f64: None,
            prev_origin: None,
            frame_index: 0,
        }
    }

    fn bytes_live(&self) -> u64 {
        // Two Rgba16Float history textures (8 B/px each) + two R32Float depth textures (4 B/px each).
        u64::from(self.size[0]) * u64::from(self.size[1]) * 24
    }
}

/// GPU pipelines and per-pane ping-pong temporal history for Rung 4 (`EmissiveQuality::TopK`).
#[derive(Debug)]
pub struct TopKGpu {
    compute_layout: wgpu::BindGroupLayout,
    compute_pipeline: wgpu::ComputePipeline,
    comp_layout: wgpu::BindGroupLayout,
    comp_module: wgpu::ShaderModule,
    comp_pipeline_layout: wgpu::PipelineLayout,
    comp_display: wgpu::RenderPipeline,
    comp_hdr: Option<(u32, wgpu::RenderPipeline)>,
    uniform: TrackedBuffer,
    emitters: TrackedBuffer,
    panes: Vec<TopKScratch>,
}

impl TopKGpu {
    /// Allocates `TopKGpu` pipelines and uniform/candidate buffers (history textures allocate lazily).
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;
        let compute_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("topk compute"),
            source: wgpu::ShaderSource::Wgsl(compute_shader_source().into()),
        });
        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("topk compute"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("topk compute"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("topk compute"),
                bind_group_layouts: &[Some(&compute_layout)],
                immediate_size: 0,
            })),
            module: &compute_module,
            entry_point: Some("cs_topk"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let comp_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("topk composite"),
            source: wgpu::ShaderSource::Wgsl(composite_shader_source().into()),
        });
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let comp_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("topk composite"),
            entries: &[tex_entry(0), tex_entry(1)],
        });
        let comp_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("topk composite"),
            bind_group_layouts: &[Some(&comp_layout)],
            immediate_size: 0,
        });
        let uniform = tracked::buffer(
            gpu,
            K::Globals,
            "topk uniform",
            size_of::<TopKUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let emitters = tracked::buffer(
            gpu,
            K::Other,
            "topk emitters",
            (MAX_TOPK_CANDIDATES * size_of::<TopKEmitterGpu>()) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        let comp_display = make_comp_pipeline(device, &comp_pipeline_layout, &comp_module, COLOUR_FORMAT, 1);

        Self {
            compute_layout,
            compute_pipeline,
            comp_layout,
            comp_module,
            comp_pipeline_layout,
            comp_display,
            comp_hdr: None,
            uniform,
            emitters,
            panes: Vec::new(),
        }
    }

    /// Total GPU VRAM currently held by `TopKGpu` history textures and buffers.
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        let scratch: u64 =
            self.panes.iter().filter(|s| s.pane_token.strong_count() > 0).map(TopKScratch::bytes_live).sum();
        scratch + size_of::<TopKUniform>() as u64 + (MAX_TOPK_CANDIDATES * size_of::<TopKEmitterGpu>()) as u64
    }

    /// Drops half-resolution history textures (`0` history bytes live).
    pub fn clear_history(&mut self) {
        self.panes.clear();
    }

    /// Selects nearest `MAX_TOPK_CANDIDATES` emitters, runs the half-res `TopK` compute pass with
    /// temporal reprojection, and composites the filtered result onto `scene_target_view`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        pane_id: u64,
        pane_life: &std::sync::Arc<()>,
        camera: &Camera,
        ortho: bool,
        daylight_on: bool,
        pane_size: [u32; 2],
        resolved_depth_view: &wgpu::TextureView,
        scene_target_view: &wgpu::TextureView,
        hdr_samples: Option<u32>,
        cores: &[HazeCore],
        grid_origin: Vec3,
        pitch: f64,
        occ0_buffer: &wgpu::Buffer,
        occ0_box: Box3,
        plan: &TopKPlan,
        control: TopKControl,
        timing: &mut FrameTiming<'_>,
    ) -> (u64, u64, u64) {
        if !plan.active || cores.is_empty() || plan.k == 0 {
            return (0, 0, 0);
        }
        let vp_f64 = camera.view_proj.m;
        let Some(inv_vp_f64) = crate::world::invert_columns(vp_f64) else {
            return (0, 0, 0);
        };
        let inv_view_proj = inv_vp_f64.map(|col| col.map(|v| v as f32));

        self.panes.retain(|s| s.pane_token.strong_count() > 0);
        let half = [pane_size[0].max(1).div_ceil(2), pane_size[1].max(1).div_ceil(2)];
        let pos = if let Some(idx) = self.panes.iter().position(|s| s.pane_id == pane_id) {
            if self.panes[idx].size != half {
                self.panes[idx] = TopKScratch::new(
                    gpu,
                    pane_id,
                    std::sync::Arc::downgrade(pane_life),
                    &self.comp_layout,
                    resolved_depth_view,
                    pane_size,
                );
            }
            idx
        } else {
            self.panes.push(TopKScratch::new(
                gpu,
                pane_id,
                std::sync::Arc::downgrade(pane_life),
                &self.comp_layout,
                resolved_depth_view,
                pane_size,
            ));
            self.panes.len() - 1
        };
        let scratch = &mut self.panes[pos];

        // Select nearest MAX_TOPK_CANDIDATES emitters relative to camera eye.
        let eye_world = camera.origin + camera.eye;
        let mut ranked: Vec<(f64, usize)> = cores
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let dx = grid_origin.x + f64::from(c.pos_m[0]) - eye_world.x;
                let dy = grid_origin.y + f64::from(c.pos_m[1]) - eye_world.y;
                let dz = grid_origin.z + f64::from(c.pos_m[2]) - eye_world.z;
                (dx * dx + dy * dy + dz * dz, i)
            })
            .collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let cand_list: Vec<TopKEmitterGpu> = ranked
            .into_iter()
            .take(MAX_TOPK_CANDIDATES)
            .map(|(_, i)| {
                let c = &cores[i];
                let pos_rel = [
                    (grid_origin.x + f64::from(c.pos_m[0]) - camera.origin.x) as f32,
                    (grid_origin.y + f64::from(c.pos_m[1]) - camera.origin.y) as f32,
                    (grid_origin.z + f64::from(c.pos_m[2]) - camera.origin.z) as f32,
                ];
                TopKEmitterGpu {
                    pos_rad: [pos_rel[0], pos_rel[1], pos_rel[2], c.eps_m],
                    power_lobe: [
                        c.power_over_4pi[0],
                        c.power_over_4pi[1],
                        c.power_over_4pi[2],
                        c.lobe as f32,
                    ],
                }
            })
            .collect();

        let (prev_vp, prev_valid) = match (scratch.prev_view_proj_f64, scratch.prev_origin) {
            (Some(vp), Some(orig)) => {
                (crate::world::shift_view_proj_to_origin(&vp, camera.origin - orig), [0.0, 0.0, 0.0, 1.0])
            }
            _ => (camera.view_proj.to_f32(), [0.0; 4]),
        };

        let eye_f32 = camera.eye.to_f32();
        let fwd_f32 = camera.forward.to_f32();
        let grid_shift = (camera.origin - grid_origin).to_f32();
        let uniform = TopKUniform {
            inv_view_proj,
            prev_view_proj: prev_vp,
            eye_ortho: [eye_f32[0], eye_f32[1], eye_f32[2], if ortho { 1.0 } else { 0.0 }],
            cam_fwd: [fwd_f32[0], fwd_f32[1], fwd_f32[2], 0.0],
            grid_shift_pitch: [grid_shift[0], grid_shift[1], grid_shift[2], pitch as f32],
            prev_delta_valid: prev_valid,
            dims: [pane_size[0].max(1), pane_size[1].max(1), half[0], half[1]],
            counts: [plan.k, plan.steps, cand_list.len() as u32, scratch.frame_index],
            occ_lo: [
                occ0_box.lo[0] as i32,
                occ0_box.lo[1] as i32,
                occ0_box.lo[2] as i32,
                i32::from(control == TopKControl::ForceZeroHistory),
            ],
            occ_hi: [
                occ0_box.hi[0] as i32,
                occ0_box.hi[1] as i32,
                occ0_box.hi[2] as i32,
                i32::from(daylight_on),
            ],
        };

        tracked::write_buffer(gpu, &self.uniform, 0, bytemuck::bytes_of(&uniform));
        let em_bytes = bytemuck::cast_slice(&cand_list);
        tracked::write_buffer(gpu, &self.emitters, 0, em_bytes);
        let uploaded = (size_of::<TopKUniform>() + em_bytes.len()) as u64;

        let curr_idx = scratch.parity;
        let prev_idx = 1 - curr_idx;
        let compute_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("topk compute"),
            layout: &self.compute_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&scratch.views[prev_idx]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&scratch.views[curr_idx]),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&scratch.depth_views[prev_idx]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&scratch.depth_views[curr_idx]),
                },
                wgpu::BindGroupEntry { binding: 6, resource: self.emitters.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: occ0_buffer.as_entire_binding() },
            ],
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("topk compute"),
                timestamp_writes: timing.compute_writes("gpu.topk"),
            });
            pass.set_pipeline(&self.compute_pipeline);
            pass.set_bind_group(0, &compute_bg, &[]);
            pass.dispatch_workgroups(half[0].div_ceil(8), half[1].div_ceil(8), 1);
        }

        let comp_pipe = if let Some(samples) = hdr_samples {
            if self.comp_hdr.as_ref().is_none_or(|(s, _)| *s != samples) {
                self.comp_hdr = Some((
                    samples,
                    make_comp_pipeline(
                        &gpu.device,
                        &self.comp_pipeline_layout,
                        &self.comp_module,
                        HDR_FORMAT,
                        samples,
                    ),
                ));
            }
            &self.comp_hdr.as_ref().expect("populated above").1
        } else {
            &self.comp_display
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("topk composite"),
                timestamp_writes: timing.render_writes("gpu.topk_composite"),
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
            pass.set_bind_group(0, &scratch.comp_groups[curr_idx], &[]);
            pass.draw(0..3, 0..1);
        }

        scratch.parity = prev_idx;
        scratch.prev_view_proj_f64 = Some(camera.view_proj);
        scratch.prev_origin = Some(camera.origin);
        scratch.frame_index = scratch.frame_index.wrapping_add(1);
        (2, 1, uploaded)
    }
}

fn make_comp_pipeline(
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
        label: Some("topk composite"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_topk_comp"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_topk_comp"),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_time::{FrameSource, GpuScopeTime, ScopeLevel};

    #[test]
    fn topk_wgsl_shaders_validate_with_naga_and_stay_within_browser_limits() {
        for (name, src) in
            [("topk.wgsl", compute_shader_source()), ("topk_composite.wgsl", composite_shader_source())]
        {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name} failed naga parse:\n{}", e.emit_to_string(src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} failed naga WebGPU validation: {e:?}"));

            let storage_bufs = src.matches("var<storage,").count();
            assert!(storage_bufs <= 8, "{name} storage buffers ({storage_bufs}) > 8");
            assert!(!src.contains("textureSample"), "{name} must not use textureSample on r32float");
            assert!(!src.contains(": sampler"), "{name} must not bind filtering samplers");
        }
        assert!(
            !composite_shader_source().contains("discard")
                && !composite_shader_source().contains("frag_depth"),
            "topk_composite.wgsl must keep zero discard/frag_depth"
        );
    }

    #[test]
    fn topk_caps_desktop_web_adaptive_step_down_and_uncapped_control() {
        let mut state = TopKCapState::default();
        let desktop = TopKCaps::desktop();
        let web = TopKCaps::web();
        assert_eq!(web.max_k, 2);
        assert_eq!(web.max_ray_steps, 24);

        // Desktop starts at K=4 with no cap badge when frame time is under budget.
        let p0 = state.plan(&desktop, TopKControl::None, None, 1, 8);
        assert_eq!((p0.active, p0.k, p0.steps, p0.note.is_none()), (true, 4, 48, true));

        // Exceeding frame-time cap steps K down and emits a cap badge.
        let slow = GpuFrameTimes {
            frame: 1,
            frame_ms: 10.0,
            frame_source: FrameSource::Passes,
            alignment: None,
            vertex_invocations: None,
            fragment_invocations: None,
            scopes: vec![
                GpuScopeTime { name: "gpu.topk", level: ScopeLevel::Pass, start_ms: 1.0, ms: 3.5 },
                GpuScopeTime { name: "gpu.topk_composite", level: ScopeLevel::Pass, start_ms: 4.5, ms: 0.4 },
            ],
        };
        let p1 = state.plan(&desktop, TopKControl::None, Some(&slow), 2, 8);
        assert_eq!(p1.k, 3);
        assert!(p1.note.as_deref().is_some_and(|n| n.contains("capped to K=3")));

        // Web profile caps to K<=2, 24 steps and reports platform cap badge.
        let mut web_state = TopKCapState::default();
        let pw = web_state.plan(&web, TopKControl::None, None, 1, 8);
        assert_eq!(pw.k, 2);
        assert_eq!(pw.steps, 24);
        assert!(pw.note.as_deref().is_some_and(|n| n.contains("K=2")));

        // Control: Uncapped bypasses caps & badges.
        let pu = web_state.plan(&web, TopKControl::Uncapped, Some(&slow), 2, 8);
        assert_eq!((pu.k, pu.steps, pu.note), (MAX_TOPK_K, MAX_TOPK_RAY_STEPS, None));
    }
}
