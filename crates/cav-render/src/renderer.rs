//! The wgpu passes: one function draws a view of a scene into a texture it is given. The app's
//! panes, `cav render` and MCP `render_view` all call it; none of them needs a window.

use bytemuck::{Pod, Zeroable};
use cav_gpu::Gpu;
use cav_gpu::wgpu;
use cav_sim::DrawStyle;

use crate::camera::Camera;
use crate::scene::{Drawables, Line, Vertex};

/// The colour format of every pane: sRGB, so shaders work in linear light.
pub const COLOUR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// The same bytes without the sRGB decoding on read; see [`PaneTarget::encoded_view`].
const ENCODED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// The depth and stencil format of every pane on `device`: 32-bit float depth (S4's, so that no
/// picture's depth changes) with an 8-bit stencil, where the device has
/// [`wgpu::Features::DEPTH32FLOAT_STENCIL8`] (asked for natively and in the page wherever the
/// adapter has it, [`cav_gpu::wanted_features`]); else 24-bit depth with its stencil, core in
/// WebGPU. The stencil marks the samples the world's ready items drew, so that a stand-in draws
/// only where they drew nothing (TASK-S25-21, [`crate::world::WorldGpu::draw`]).
#[must_use]
pub fn depth_format(device: &wgpu::Device) -> wgpu::TextureFormat {
    if device.features().contains(wgpu::Features::DEPTH32FLOAT_STENCIL8) {
        wgpu::TextureFormat::Depth32FloatStencil8
    } else {
        wgpu::TextureFormat::Depth24PlusStencil8
    }
}
/// Samples per pixel: lines and edges are antialiased by multisampling.
const SAMPLES: u32 = 4;

/// What to draw. The type is `cav-sim`'s, so that the engine can make one without knowing the renderer.
pub use cav_sim::SceneView as Frame;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    eye_lit: [f32; 4],
    viewport_ground: [f32; 4],
    phase: [f32; 4],
    ground_surface: [f32; 4],
    ground_line: [f32; 4],
    background: [f32; 4],
}

/// The textures one pane is drawn into: the picture itself, and the multisampled colour and depth
/// behind it. Make one per pane and remake it when the pane's size changes.
#[derive(Debug)]
pub struct PaneTarget {
    size: [u32; 2],
    samples: u32,
    colour: wgpu::Texture,
    colour_view: wgpu::TextureView,
    encoded_view: wgpu::TextureView,
    /// The multisampled colour, resolved into `colour`; `None` at one sample a pixel, drawn
    /// straight into `colour`.
    multisampled: Option<wgpu::TextureView>,
    depth: wgpu::TextureView,
}

impl PaneTarget {
    /// Textures for a pane of `size` pixels, `[width, height]` (each at least 1), at the renderer's
    /// 4 samples a pixel.
    #[must_use]
    pub fn new(gpu: &Gpu, size: [u32; 2]) -> Self {
        Self::with_samples(gpu, size, SAMPLES)
    }

    /// [`PaneTarget::new`] at `samples` a pixel (1 or 4), for a [`Renderer::with_samples`] of the
    /// same count. One sample a pixel is for tests that read each pixel as one item's (no pixel a
    /// blend); never for showing.
    #[must_use]
    pub fn with_samples(gpu: &Gpu, size: [u32; 2], samples: u32) -> Self {
        let size = [size[0].max(1), size[1].max(1)];
        let texture = |label, format, samples, usage, view_formats: &[wgpu::TextureFormat]| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats,
            })
        };
        use wgpu::TextureUsages as U;
        let colour = texture(
            "pane",
            COLOUR_FORMAT,
            1,
            U::RENDER_ATTACHMENT | U::TEXTURE_BINDING | U::COPY_SRC,
            &[ENCODED_FORMAT],
        );
        let encoded = wgpu::TextureViewDescriptor { format: Some(ENCODED_FORMAT), ..Default::default() };
        let view = wgpu::TextureViewDescriptor::default();
        Self {
            size,
            samples,
            colour_view: colour.create_view(&view),
            encoded_view: colour.create_view(&encoded),
            multisampled: (samples > 1).then(|| {
                texture("pane, multisampled", COLOUR_FORMAT, samples, U::RENDER_ATTACHMENT, &[])
                    .create_view(&view)
            }),
            depth: texture("pane, depth", depth_format(&gpu.device), samples, U::RENDER_ATTACHMENT, &[])
                .create_view(&view),
            colour,
        }
    }

    /// The pane's size in pixels, `[width, height]`.
    #[must_use]
    pub const fn size(&self) -> [u32; 2] {
        self.size
    }

    /// The finished picture, for showing in a UI.
    #[must_use]
    pub const fn view(&self) -> &wgpu::TextureView {
        &self.colour_view
    }

    /// The finished picture with its bytes read as they are stored (sRGB-encoded), not decoded to
    /// linear light. This is the view a UI wants: egui treats texture values as already encoded,
    /// so giving it the decoding view would darken the picture.
    #[must_use]
    pub const fn encoded_view(&self) -> &wgpu::TextureView {
        &self.encoded_view
    }

    /// The finished picture's texture, for reading back.
    #[must_use]
    pub const fn texture(&self) -> &wgpu::Texture {
        &self.colour
    }
}

/// Minimum byte capacity allocated when a grow-only scene vertex buffer is first created.
const MIN_SCENE_BUFFER_BYTES: u64 = 4096;

/// Buffer allocation and upload counters for [`Renderer`]'s persistent scene buffers
/// (`TASK-S25-46`, `WL-M4`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneBufferStats {
    /// Number of `wgpu::Buffer` creations for the scene globals uniform (`1` per [`Renderer`]).
    pub globals_allocs: u64,
    /// Number of `wgpu::BindGroup` creations for the scene globals (`1` per [`Renderer`]).
    pub bind_group_allocs: u64,
    /// Number of `wgpu::Buffer` creations (initial + power-of-two growth) for triangle vertices.
    pub triangle_allocs: u64,
    /// Number of `wgpu::Buffer` creations (initial + power-of-two growth) for thick-line instances.
    pub line_allocs: u64,
    /// Current capacity in bytes of the persistent triangle vertex buffer.
    pub triangle_capacity: u64,
    /// Current capacity in bytes of the persistent line instance buffer.
    pub line_capacity: u64,
    /// Total `queue.write_buffer` uploads issued to the scene buffers.
    pub writes: u64,
}

/// Computes the new capacity when a grow-only scene buffer of `current` bytes needs `needed`
/// bytes within `max_buffer_size`; returns `None` when the existing buffer already fits.
fn grow_capacity(needed: u64, current: u64, max_buffer_size: u64) -> Option<u64> {
    if needed == 0 || needed <= current {
        return None;
    }
    let grown = needed
        .max(MIN_SCENE_BUFFER_BYTES)
        .checked_next_power_of_two()
        .map_or(max_buffer_size, |p| p.min(max_buffer_size))
        .max(needed);
    Some(grown)
}

#[derive(Debug)]
struct GrowBuffer {
    buffer: Option<wgpu::Buffer>,
    capacity: u64,
    allocs: u64,
}

impl GrowBuffer {
    const fn new() -> Self {
        Self { buffer: None, capacity: 0, allocs: 0 }
    }

    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        contents: &[u8],
        usage: wgpu::BufferUsages,
    ) -> Option<(&wgpu::Buffer, u64)> {
        let needed = contents.len() as u64;
        if needed == 0 {
            return None;
        }
        if let Some(new_cap) = grow_capacity(needed, self.capacity, device.limits().max_buffer_size) {
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: new_cap,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.capacity = new_cap;
            self.allocs += 1;
        }
        let buf = self.buffer.as_ref().expect("allocated above");
        queue.write_buffer(buf, 0, contents);
        Some((buf, needed))
    }
}

/// Persistent grow-only scene uniform and vertex buffers (`TASK-S25-46`, `WL-M4`), replacing
/// per-frame `create_buffer_init` and `create_bind_group` allocations.
#[derive(Debug)]
struct SceneBuffers {
    globals: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    triangles: GrowBuffer,
    lines: GrowBuffer,
    writes: u64,
}

impl SceneBuffers {
    fn new(device: &wgpu::Device, globals_layout: &wgpu::BindGroupLayout) -> Self {
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout: globals_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() }],
        });
        Self { globals, bind_group, triangles: GrowBuffer::new(), lines: GrowBuffer::new(), writes: 0 }
    }

    const fn stats(&self) -> SceneBufferStats {
        SceneBufferStats {
            globals_allocs: 1,
            bind_group_allocs: 1,
            triangle_allocs: self.triangles.allocs,
            line_allocs: self.lines.allocs,
            triangle_capacity: self.triangles.capacity,
            line_capacity: self.lines.capacity,
            writes: self.writes,
        }
    }
}

/// The pipelines. Make one per device and keep it.
#[derive(Debug)]
pub struct Renderer {
    mesh: wgpu::RenderPipeline,
    mesh_xray: wgpu::RenderPipeline,
    line: wgpu::RenderPipeline,
    line_xray: wgpu::RenderPipeline,
    ground: wgpu::RenderPipeline,
    world: crate::world::WorldPipelines,
    /// Persistent grow-only uniform and vertex buffers for scene geometry (`TASK-S25-46`).
    scene_buffers: std::sync::Mutex<SceneBuffers>,
    /// The world's GPU copies (chunk meshes, the brick store), kept between frames.
    world_gpu: std::sync::Mutex<crate::world::WorldGpu>,
    /// Profiling only: the last frame's GPU times, ms (cull, ground and bodies, chunks, bricks,
    /// lines), when the device has timestamp queries (`CAV_GPU_TIMING`).
    gpu_times: std::sync::Mutex<Option<[f64; 5]>>,
    /// For tests: the background drawn in this colour instead of the style's
    /// ([`Self::set_background_colour`]).
    background_colour: std::sync::Mutex<Option<[f32; 3]>>,
    /// Samples a pixel the pipelines draw (the targets must match).
    samples: u32,
}

impl Renderer {
    /// Compiles the shaders and builds the pipelines, at 4 samples a pixel.
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        Self::with_samples(gpu, SAMPLES)
    }

    /// [`Renderer::new`] at `samples` a pixel (1 or 4), drawing into targets of the same count
    /// ([`PaneTarget::with_samples`]). One sample a pixel is for tests that read each pixel as one
    /// item's (S25's second interim review, M8); never for showing.
    #[must_use]
    pub fn with_samples(gpu: &Gpu, samples: u32) -> Self {
        let device = &gpu.device;
        let depth = depth_format(device);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cavendish"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });
        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene"),
            bind_group_layouts: &[Some(&globals_layout)],
            immediate_size: 0,
        });
        let mesh_buffer = wgpu::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4],
        };
        let line_buffer = wgpu::VertexBufferLayout {
            array_stride: size_of::<Line>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4],
        };
        // X-ray: additive and see-through, with no depth test. Everything else: opaque with depth.
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };
        let pipeline = |label: &str,
                        vertex: &str,
                        fragment: &str,
                        buffer: Option<&wgpu::VertexBufferLayout>,
                        xray: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vertex),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[buffer.cloned()],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth,
                    depth_write_enabled: Some(!xray),
                    depth_compare: Some(if xray {
                        wgpu::CompareFunction::Always
                    } else {
                        wgpu::CompareFunction::LessEqual
                    }),
                    // What writes depth marks the stencil as drawn (`world::READY_STENCIL`, the
                    // reference set at the pass's start): the world's seams' band pass tells the
                    // samples nothing drew by a stencil of 0 (TASK-S25-27).
                    stencil: if xray {
                        wgpu::StencilState::default()
                    } else {
                        let f = wgpu::StencilFaceState {
                            compare: wgpu::CompareFunction::Always,
                            fail_op: wgpu::StencilOperation::Keep,
                            depth_fail_op: wgpu::StencilOperation::Keep,
                            pass_op: wgpu::StencilOperation::Replace,
                        };
                        wgpu::StencilState { front: f, back: f, read_mask: 0xff, write_mask: 0xff }
                    },
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fragment),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOUR_FORMAT,
                        blend: Some(if xray { additive } else { wgpu::BlendState::REPLACE }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let scene_buffers = std::sync::Mutex::new(SceneBuffers::new(device, &globals_layout));
        Self {
            mesh: pipeline("mesh", "vs_mesh", "fs_mesh", Some(&mesh_buffer), false),
            mesh_xray: pipeline("mesh, x-ray", "vs_mesh", "fs_mesh", Some(&mesh_buffer), true),
            line: pipeline("line", "vs_line", "fs_line", Some(&line_buffer), false),
            line_xray: pipeline("line, x-ray", "vs_line", "fs_line", Some(&line_buffer), true),
            ground: pipeline("ground", "vs_ground", "fs_ground", None, false),
            world: crate::world::WorldPipelines::new(gpu, COLOUR_FORMAT, samples, depth),
            scene_buffers,
            world_gpu: std::sync::Mutex::new(crate::world::WorldGpu::default()),
            gpu_times: std::sync::Mutex::new(None),
            background_colour: std::sync::Mutex::new(None),
            samples,
        }
    }

    /// Draws `frame` into `target`. Returns when the commands are submitted, not when the GPU has
    /// finished; reading the texture back waits for it.
    ///
    /// # Errors
    /// When the scene needs a buffer larger than the device allows, or the GPU refuses the work.
    /// Nothing is drawn then; the target keeps its last picture.
    pub fn draw(&self, gpu: &Gpu, target: &PaneTarget, frame: Frame<'_>) -> Result<(), String> {
        let [width, height] = target.size;
        let camera = Camera::new(frame.view, f64::from(width) / f64::from(height));
        let things = crate::scene::drawables_hiding(
            frame.scene,
            frame.view.style,
            frame.highlight,
            camera.origin,
            frame.time,
            frame.voxels,
            &frame.view.hidden,
        );
        let things = crate::scene::with_lod(things, frame.lod, camera.origin, frame.view.style);
        check_sizes(&things, gpu.device.limits().max_buffer_size)?;
        self.draw_with_world(gpu, target, &camera, &things, &frame, false)
    }

    /// [`Self::draw`] with every chunk mesh the world wants made now, not a few a frame: for a
    /// picture taken once (`cav render`, figures, tests), which has no later frame to finish in.
    ///
    /// # Errors
    /// As [`Self::draw`].
    pub fn draw_complete(&self, gpu: &Gpu, target: &PaneTarget, frame: Frame<'_>) -> Result<(), String> {
        let [width, height] = target.size;
        let camera = Camera::new(frame.view, f64::from(width) / f64::from(height));
        let things = crate::scene::drawables_hiding(
            frame.scene,
            frame.view.style,
            frame.highlight,
            camera.origin,
            frame.time,
            frame.voxels,
            &frame.view.hidden,
        );
        let things = crate::scene::with_lod(things, frame.lod, camera.origin, frame.view.style);
        check_sizes(&things, gpu.device.limits().max_buffer_size)?;
        self.draw_with_world(gpu, target, &camera, &things, &frame, true)
    }

    fn draw_with_world(
        &self,
        gpu: &Gpu,
        target: &PaneTarget,
        camera: &Camera,
        things: &Drawables,
        frame: &Frame<'_>,
        complete: bool,
    ) -> Result<(), String> {
        if target.samples != self.samples {
            return Err(format!(
                "a target of {} samples a pixel given to a renderer of {}",
                target.samples, self.samples
            ));
        }
        let mut world = self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // A validation error inside wgpu would otherwise be a panic; here it is an answer.
        gpu.checked(|| {
            let draw = frame.world.and_then(|w| {
                let list = frame.lod.and_then(|l| l.list.as_deref());
                world.prepare_list(gpu, &self.world, w, frame.view, camera, target.size, complete, list)
            });
            self.draw_things(
                gpu,
                target,
                camera,
                things,
                frame.view.style,
                draw.as_ref().map(|d| (&*world, d)),
            );
        })
    }

    /// The bricks' boxes the last frame marched, in pixels over the pane's (at most
    /// [`crate::world::MAX_BRICK_OVERDRAW`]).
    #[must_use]
    pub fn world_marched(&self) -> f64 {
        self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).marched
    }

    /// What the world's GPU copies hold: `[chunk meshes, bricks, mesh vertices]`, and what could
    /// not be drawn in the last frame.
    #[must_use]
    pub fn world_counts(&self) -> ([usize; 3], Vec<String>) {
        let world = self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        (world.counts(), world.notes.clone())
    }

    /// The last frame's meshing: how many chunk meshes have been made in all, and the milliseconds
    /// the last prepare spent making them ([`crate::world::WorldGpu::mesh_ms`]).
    #[must_use]
    pub fn world_meshing(&self) -> (u64, f64) {
        let world = self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        (world.meshed, world.mesh_ms)
    }

    /// What the last frame drew of the world, by `(level, key)` ([`crate::world::WorldGpu::drawn`]).
    #[must_use]
    pub fn world_drawn(&self) -> Vec<(u8, cav_core::voxel::world::ChunkKey)> {
        self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).drawn.clone()
    }

    /// Whether the last picture left chunk meshes to be made in later frames.
    #[must_use]
    pub fn world_incomplete(&self) -> bool {
        self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).incomplete
    }

    /// Whether the world's chunk meshes are made off the frame, natively
    /// ([`crate::world::WorldGpu::set_background`], TASK-S25-10): on in the application's window
    /// and the flythrough bench; off by default, so that a test's frames are the same on every
    /// machine.
    pub fn set_background_meshing(&self, on: bool) {
        self.world_gpu.lock().unwrap_or_else(std::sync::PoisonError::into_inner).set_background(on);
    }

    /// For tests: clears every later picture to `colour` (`[red, green, blue]`, linear light, each
    /// 0 to 1) instead of the style's background, or to the style's again with `None`. Two
    /// pictures cleared to two colours tell the pixels with no background sample at all (the same
    /// in both) from those an edge leaves partly background (`stand_in_overlap` in
    /// `crates/cav/tests/gpu_holes.rs`). Never set it in the application.
    pub fn set_background_colour(&self, colour: Option<[f32; 3]>) {
        *self.background_colour.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = colour;
    }

    /// Allocation and `write_buffer` upload counters of this renderer's persistent scene buffers
    /// (`TASK-S25-46`, `WL-M4`).
    #[must_use]
    pub fn scene_buffer_stats(&self) -> SceneBufferStats {
        self.scene_buffers.lock().unwrap_or_else(std::sync::PoisonError::into_inner).stats()
    }

    /// The world's pipelines and GPU copies, for tests of the culling against its CPU twin.
    pub fn world_parts(&self) -> (&crate::world::WorldPipelines, &std::sync::Mutex<crate::world::WorldGpu>) {
        (&self.world, &self.world_gpu)
    }

    fn draw_things(
        &self,
        gpu: &Gpu,
        target: &PaneTarget,
        camera: &Camera,
        things: &Drawables,
        style: DrawStyle,
        world: Option<(&crate::world::WorldGpu, &crate::world::WorldDraw)>,
    ) {
        let [width, height] = target.size;
        let xray = style == DrawStyle::XRay;
        let lit = style == DrawStyle::Shaded;
        // The ground fades out over a range that grows with the camera's distance.
        let range = (frame_range(camera)).min(camera.far * 0.9) as f32;
        let ground = things.ground;
        let [r, g, b] = self
            .background_colour
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .unwrap_or(things.background);
        let eye = camera.eye.to_f32();
        let globals = Globals {
            view_proj: camera.view_proj.to_f32(),
            eye_lit: [eye[0], eye[1], eye[2], if lit { 1.0 } else { 0.0 }],
            viewport_ground: [width as f32, height as f32, ground.map_or(0.0, |g| g.height), range],
            phase: ground.map_or([0.0; 4], |g| [g.phase[0], g.phase[1], 0.0, 0.0]),
            ground_surface: ground.map_or([0.0; 4], |g| g.surface),
            ground_line: ground.map_or([0.0; 4], |g| g.line),
            background: [r, g, b, 1.0],
        };
        let device = &gpu.device;
        let queue = &gpu.queue;
        // Held through `queue.submit` so staged `write_buffer` uploads and command submission stay
        // paired in queue order even if multiple panes or threads share one `Renderer`.
        let mut scene_buffers = self.scene_buffers.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let sb = &mut *scene_buffers;
        queue.write_buffer(&sb.globals, 0, bytemuck::bytes_of(&globals));
        sb.writes += 1;
        let triangle_bytes = if !things.triangles.is_empty() {
            let out = sb.triangles.upload(
                device,
                queue,
                "triangles",
                bytemuck::cast_slice(&things.triangles),
                wgpu::BufferUsages::VERTEX,
            );
            sb.writes += u64::from(out.is_some());
            out.map(|(_, bytes)| bytes)
        } else {
            None
        };
        let line_bytes = if !things.lines.is_empty() {
            let out = sb.lines.upload(
                device,
                queue,
                "lines",
                bytemuck::cast_slice(&things.lines),
                wgpu::BufferUsages::VERTEX,
            );
            sb.writes += u64::from(out.is_some());
            out.map(|(_, bytes)| bytes)
        } else {
            None
        };

        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pane") });
        let queries = device.features().contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES).then(|| {
            device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("timing"),
                ty: wgpu::QueryType::Timestamp,
                count: 6,
            })
        });
        if let Some(q) = &queries {
            encoder.write_timestamp(q, 0);
        }
        if let Some((gpu_world, draw)) = world {
            gpu_world.cull(&self.world, &mut encoder, draw);
        }
        if let Some(q) = &queries {
            encoder.write_timestamp(q, 1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target.multisampled.as_ref().unwrap_or(&target.colour_view),
                    depth_slice: None,
                    resolve_target: target.multisampled.as_ref().map(|_| &target.colour_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: r.into(),
                            g: g.into(),
                            b: b.into(),
                            a: 1.0,
                        }),
                        store: if target.multisampled.is_some() {
                            wgpu::StoreOp::Discard
                        } else {
                            wgpu::StoreOp::Store
                        },
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: wgpu::StoreOp::Discard,
                    }),
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &sb.bind_group, &[]);
            pass.set_stencil_reference(crate::world::READY_STENCIL);
            if ground.is_some() {
                pass.set_pipeline(&self.ground);
                pass.draw(0..6, 0..1);
            }
            if let Some(bytes) = triangle_bytes
                && let Some(triangles) = &sb.triangles.buffer
            {
                pass.set_pipeline(if xray { &self.mesh_xray } else { &self.mesh });
                pass.set_vertex_buffer(0, triangles.slice(..bytes));
                pass.draw(0..things.triangles.len() as u32, 0..1);
            }
            if let Some(q) = &queries {
                pass.write_timestamp(q, 2);
            }
            if let Some((gpu_world, draw)) = world {
                gpu_world.draw(&self.world, &mut pass, draw, queries.as_ref());
                pass.set_bind_group(0, &sb.bind_group, &[]);
            }
            if let Some(q) = &queries {
                pass.write_timestamp(q, 4);
            }
            if let Some(bytes) = line_bytes
                && let Some(lines) = &sb.lines.buffer
            {
                pass.set_pipeline(if xray { &self.line_xray } else { &self.line });
                pass.set_vertex_buffer(0, lines.slice(..bytes));
                pass.draw(0..6, 0..things.lines.len() as u32);
            }
            if let Some(q) = &queries {
                pass.write_timestamp(q, 5);
            }
        }
        let readback = queries.as_ref().map(|q| {
            let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timing resolve"),
                size: 48,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let read = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timing read"),
                size: 48,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.resolve_query_set(q, 0..6, &resolve, 0);
            encoder.copy_buffer_to_buffer(&resolve, 0, &read, 0, 48);
            read
        });
        gpu.queue.submit([encoder.finish()]);
        drop(scene_buffers);
        if let Some(read) = readback {
            let slice = read.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            if let Ok(data) = slice.get_mapped_range() {
                let t: &[u64] = bytemuck::cast_slice(&data);
                let period = f64::from(gpu.queue.get_timestamp_period()) * 1e-6;
                let d = |a: usize, b: usize| t[b].saturating_sub(t[a]) as f64 * period;
                // Index 3 is written between the chunks and the bricks by the world's draw.
                let chunks = if world.is_some() { d(2, 3) } else { 0.0 };
                let bricks = if world.is_some() { d(3, 4) } else { 0.0 };
                *self.gpu_times.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                    Some([d(0, 1), d(1, 2), chunks, bricks, d(4, 5)]);
            }
        }
    }

    /// Profiling only: the last frame's GPU times, ms: the cull pass, the ground and bodies, the
    /// chunks, the bricks and the lines. `None` without timestamp queries (`CAV_GPU_TIMING`).
    #[must_use]
    pub fn gpu_times(&self) -> Option<[f64; 5]> {
        *self.gpu_times.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Draws `frame` at `size` pixels (`[width, height]`) and reads the picture back:
    /// `width × height × 4` bytes, RGBA8, sRGB-encoded, rows top to bottom.
    ///
    /// # Errors
    /// When the read-back fails.
    pub fn render_rgba(&self, gpu: &Gpu, frame: Frame<'_>, size: [u32; 2]) -> Result<Vec<u8>, String> {
        let target = PaneTarget::new(gpu, size);
        self.draw_complete(gpu, &target, frame)?;
        gpu.read_rgba8(target.texture())
    }

    /// Draws `frame` at `size` pixels (`[width, height]`) and encodes it as a PNG.
    ///
    /// # Errors
    /// When the read-back or the encoding fails.
    pub fn render_png(&self, gpu: &Gpu, frame: Frame<'_>, size: [u32; 2]) -> Result<Vec<u8>, String> {
        let size = [size[0].max(1), size[1].max(1)];
        encode_png(&self.render_rgba(gpu, frame, size)?, size)
    }
}

/// Refuses geometry that would not fit in one buffer of `max_buffer_size` bytes.
fn check_sizes(things: &Drawables, max_buffer_size: u64) -> Result<(), String> {
    let buffers = [
        ("lines", things.lines.len() as u64 * size_of::<Line>() as u64),
        ("triangles", things.triangles.len() as u64 * size_of::<Vertex>() as u64),
    ];
    for (what, bytes) in buffers {
        if bytes > max_buffer_size {
            return Err(format!(
                "the scene's {what} need {bytes} bytes in one buffer; this device allows {max_buffer_size}"
            ));
        }
    }
    Ok(())
}

/// How far the ground grid reaches before it has faded into the background, metres.
fn frame_range(camera: &Camera) -> f64 {
    (camera.eye.length() * 25.0).max(300.0)
}

/// Encodes RGBA8 pixels (rows top to bottom) of a picture `size` = `[width, height]` pixels as
/// a PNG.
///
/// # Errors
/// When `rgba` is not `size[0] × size[1] × 4` bytes, or the encoder fails.
pub fn encode_png(rgba: &[u8], size: [u32; 2]) -> Result<Vec<u8>, String> {
    if rgba.len() != (size[0] as usize) * (size[1] as usize) * 4 {
        return Err(format!("{} bytes is not a {} × {} RGBA picture", rgba.len(), size[0], size[1]));
    }
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, size[0], size[1]);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| format!("PNG header: {e}"))?;
    writer.write_image_data(rgba).map_err(|e| format!("PNG data: {e}"))?;
    writer.finish().map_err(|e| format!("PNG end: {e}"))?;
    Ok(out)
}

/// Decodes a PNG to `(pixels, size)`: RGBA8 bytes, rows top to bottom, and `[width, height]` in
/// pixels. For tests and for checking what was written.
///
/// # Errors
/// When the bytes are not a PNG of 8-bit RGBA.
pub fn decode_png(bytes: &[u8]) -> Result<(Vec<u8>, [u32; 2]), String> {
    let mut reader =
        png::Decoder::new(std::io::Cursor::new(bytes)).read_info().map_err(|e| format!("not a PNG: {e}"))?;
    let size = reader.output_buffer_size().ok_or("the PNG is too large")?;
    let mut pixels = vec![0; size];
    let info = reader.next_frame(&mut pixels).map_err(|e| format!("PNG data: {e}"))?;
    if info.color_type != png::ColorType::Rgba || info.bit_depth != png::BitDepth::Eight {
        return Err(format!("expected 8-bit RGBA, found {:?} {:?}", info.color_type, info.bit_depth));
    }
    pixels.truncate(info.buffer_size());
    Ok((pixels, [info.width, info.height]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_too_big_for_a_buffer_is_refused_before_it_is_made() {
        let line = Line { a: [0.0; 3], width: 1.0, b: [1.0; 3], _pad: 0.0, colour: [1.0; 4] };
        let things = Drawables { lines: vec![line; 100], ..Drawables::default() };
        // 100 lines of 48 bytes fit in 4800 bytes and not in 4799.
        assert_eq!(check_sizes(&things, 4800), Ok(()));
        let why = check_sizes(&things, 4799).unwrap_err();
        assert!(why.contains("lines need 4800 bytes") && why.contains("allows 4799"), "{why}");
    }

    #[test]
    fn png_round_trips_pixels() {
        let size = [5, 3];
        let rgba: Vec<u8> = (0..5 * 3 * 4).map(|i| (i * 7 % 256) as u8).collect();
        let png = encode_png(&rgba, size).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(decode_png(&png).unwrap(), (rgba.clone(), size));
        // Control: a changed pixel is a changed picture, and a wrong size is refused.
        let mut other = rgba.clone();
        other[13] ^= 1;
        assert_ne!(decode_png(&encode_png(&other, size).unwrap()).unwrap().0, rgba);
        assert!(encode_png(&rgba, [5, 4]).is_err());
        assert!(decode_png(b"not a png").is_err());
    }

    #[test]
    fn wl_m4_scene_buffers_grow_only_and_retire_per_frame_buffer_init() {
        // WL-M4 (`docs/research/world-lod-and-town.md` §2.4, §6):
        // Persistent `SceneBuffers` grow by powers of two within `max_buffer_size` and allocate
        // 0 buffers on steady, smaller or empty frames.
        let max_buf = 256 << 20;
        let mut cap = 0u64;
        let mut allocs = 0u64;
        let mut control_per_frame_allocs = 0u64;
        for frame in 0..500u64 {
            let needed = match frame {
                0 => 2_400,
                100 => 0,
                250 => 9_000,
                _ => 1_800 + (frame % 600),
            };
            if needed > 0 {
                control_per_frame_allocs += 1;
            }
            if let Some(new_cap) = grow_capacity(needed, cap, max_buf) {
                assert!(new_cap >= needed && new_cap <= max_buf);
                assert!(new_cap > cap);
                cap = new_cap;
                allocs += 1;
            }
        }
        assert_eq!(allocs, 2, "expected 1 initial + 1 growth allocation across 500 frames");
        assert_eq!(cap, 16_384);
        // Control: per-frame `create_buffer_init` allocates on every non-empty frame (499 >> 2).
        assert_eq!(control_per_frame_allocs, 499);

        // Non-power-of-two `max_buffer_size` clamps cleanly without overflowing it.
        assert_eq!(grow_capacity(9_000, 4_096, 12_000), Some(12_000));
        assert_eq!(grow_capacity(12_000, 12_000, 12_000), None);

        // Source guard: production `renderer.rs` has zero `create_buffer_init` calls.
        let src = include_str!("renderer.rs");
        let prod = src.split("#[cfg(test)]").next().expect("production half");
        let has_init = |s: &str| s.contains(".create_buffer_init(");
        assert!(!has_init(prod), "production renderer.rs still calls create_buffer_init");
        // Control: a planted call is caught.
        assert!(has_init("device.create_buffer_init(&desc)"));
    }
}
