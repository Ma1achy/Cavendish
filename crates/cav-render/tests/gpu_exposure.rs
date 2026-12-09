//! TASK-S21-27, the GPU half: the half-float store keeps a night once the light carries the
//! exposure, the cap keeps the sun finite, and the WGSL is its Rust twin. The GPU tier:
//! `cargo xtask gpu`; every test here has `gpu_` in its name. Written without a GPU (the cloud box
//! has none) and **not run**; the coordinator runs them on the owner's PC.
//!
//! Pass criteria, written before the first run (`docs/slices/S21/TASK-S21-27-report.md` §4):
//!
//! 1. **The store.** A ramp of 1 024 pixels, a quarter of the level to the level, is drawn into an
//!    `rgba16float` target. (a) With the pre-exposure of the sky state (`PreExposure::of`) and the cap,
//!    at the moonlit white 2.6e-6 and at the moonless sky 1e-8, every stored value is finite and within
//!    **1.05e-3 relative** (one `f16` unit in the last place is 9.8e-4) of the arithmetic done in `f32`
//!    and rounded, and the 8-bit bytes the reference final pass makes of the read-back have **at least
//!    64 distinct codes** in green. (b) *Control, the S21-18 multiply-only route:* the radiance stored
//!    as it is and multiplied afterwards has **at most 40 codes** at the moonlit level (a card that
//!    keeps subnormals has 34; one that flushes them has fewer) and **exactly 1** at the moonless
//!    level (every stored value zero). (c) The sun, 5.7e4, at +1 stop of pre-exposure with the cap: every
//!    value finite and at most 6e4; *control:* with no cap the last pixel (1.14e5) reads back as
//!    something that is not a finite number within 1 % of 1.14e5 (infinity, NaN or a clamp to 65 504),
//!    and with no pre-exposure the same sun, uncapped, is finite and within 1e-3 of 5.7e4.
//! 2. **The twin.** `expo_cap`, `expo_night_tone` and `expo_final` on 4 096 pseudo-random cases (a
//!    magnitude from 3e-3 to 3e2, a quarter of the cases a thousand times that, scene luminances from
//!    5e-4 to 50 cd/m²) agree with `cav_core::photometry`'s `cap_rgb`, `night_tone` and `exposed`:
//!    **1e-5 relative** for the cap, **3e-4 of the largest channel** for the other two (the GPU's `log`
//!    is not exact). *Controls* (each must break its bound on at least one case): a cap of 65 000, a
//!    tint 1 % off in blue, a mesopic ceiling of 4 cd/m².
//! 3. **The chain.** A sun disc (16 px radius, the sun's colour times 5.7e4) on a sky of 0.5 in a
//!    64 x 64 `rgba16float` target, then the final pass (`expo_final`, the neutral curve, the
//!    `Rgba8UnormSrgb` encode), for an exposure of 0, 0.5, ... 3 stops applied (a) as the pre-exposure
//!    and (b) as the final pass's EV: every stored value finite and at most 65 504; the centre pixel
//!    is white (255, 255, 255); a sky pixel is within **2 codes** of the reference final pass of its
//!    read-back; two runs give the same bytes, bit for bit. *Control:* with no cap, from +1 stop
//!    (pre-exposure arm) the centre of the sun does not read back as a finite number within 1 % of its
//!    value.

use cav_core::photometry::chain::{f16_from_bits, final_pass, store};
use cav_core::photometry::{
    FRAMEBUFFER_CAP, MESOPIC_CD_M2, NIGHT_TINT, NightTone, Photometry, PreExposure, SkyLight, cap_rgb,
    exposed, luminance, night_tone, scale_for_ev,
};
use cav_gpu::Gpu;
use cav_render::exposure::{EXPOSURE_WGSL, ExposureUniform};

const P: Photometry = Photometry::DEFAULT;
const SUN: [f32; 3] = [5.7e4, 5.244e4, 4.446e4];

fn gpu() -> Gpu {
    Gpu::new().expect("the GPU tier needs an adapter")
}

fn uniform(gpu: &Gpu, bytes: &[u8]) -> wgpu::Buffer {
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("uniform"),
        size: bytes.len().next_multiple_of(16) as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(&buffer, 0, bytes);
    buffer
}

fn texture(gpu: &Gpu, size: [u32; 2], format: wgpu::TextureFormat, sampled: bool) -> wgpu::Texture {
    let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
    if sampled {
        usage |= wgpu::TextureUsages::TEXTURE_BINDING;
    }
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("exposure test"),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

const FULLSCREEN: &str = "
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
";

fn pipeline(gpu: &Gpu, body: &str, fragment: &str, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
    let source = format!("{EXPOSURE_WGSL}\n{FULLSCREEN}\n{body}");
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("exposure test"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("exposure test"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(fragment),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn draw(
    gpu: &Gpu,
    pipeline: &wgpu::RenderPipeline,
    entries: &[wgpu::BindGroupEntry],
    target: &wgpu::Texture,
) {
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("exposure test"),
        layout: &pipeline.get_bind_group_layout(0),
        entries,
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("exposure test"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
    gpu.queue.submit([encoder.finish()]);
}

/// The bytes of a texture, rows unpadded.
fn read(gpu: &Gpu, texture: &wgpu::Texture, bytes_per_texel: u32) -> Vec<u8> {
    let (w, h) = (texture.width(), texture.height());
    let row = w * bytes_per_texel;
    let padded = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("exposure read"),
        size: u64::from(padded) * u64::from(h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    gpu.queue.submit([encoder.finish()]);
    let all = gpu.read_buffer(&buffer).expect("read-back");
    (0..h).flat_map(|y| all[(y * padded) as usize..(y * padded + row) as usize].to_vec()).collect()
}

/// Decodes `rgba16float` bytes to `[r, g, b]` triples (alpha dropped).
fn decode_f16(bytes: &[u8]) -> Vec<[f32; 3]> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|t| std::array::from_fn(|c| f16_from_bits(u16::from_le_bytes([t[2 * c], t[2 * c + 1]]))))
        .collect()
}

fn finite(v: [f32; 3]) -> bool {
    v.iter().all(|c| c.is_finite())
}

fn distinct_green(codes: &[[u8; 3]]) -> usize {
    let mut g: Vec<u8> = codes.iter().map(|c| c[1]).collect();
    g.sort_unstable();
    g.dedup();
    g.len()
}

// ------------------------------------------------------------------------ 1. the store

const RAMP: &str = "
struct Params { colour: vec4<f32>, level: f32, pre: f32, mode: f32, width: f32 }
@group(0) @binding(0) var<uniform> params: Params;
@fragment fn fs_ramp(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let t = 0.25 + 0.75 * (pos.x - 0.5) / (params.width - 1.0);
    var c = params.colour.rgb * (params.level * t) * params.pre;
    if (params.mode < 0.5) {
        c = expo_cap(c);
    }
    return vec4<f32>(c, 1.0);
}
";

/// A 1 024 x 1 ramp stored in `rgba16float`: the read-back, and what the same arithmetic in `f32`
/// gives before the store. `capped` false is the S21-18 route and the control of the sun.
fn ramp(gpu: &Gpu, level: f32, pre: f32, capped: bool) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    const W: u32 = 1024;
    let params: [f32; 8] = [1.0, 1.0, 1.0, 0.0, level, pre, if capped { 0.0 } else { 1.0 }, W as f32];
    let buffer = uniform(gpu, bytemuck::cast_slice(&params));
    let target = texture(gpu, [W, 1], wgpu::TextureFormat::Rgba16Float, false);
    let pipe = pipeline(gpu, RAMP, "fs_ramp", wgpu::TextureFormat::Rgba16Float);
    draw(gpu, &pipe, &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }], &target);
    let stored = decode_f16(&read(gpu, &target, 8));
    let want = (0..W)
        .map(|i| {
            let t = 0.25 + 0.75 * i as f32 / (W - 1) as f32;
            let c = [level * t * pre; 3];
            if capped { cap_rgb(c) } else { c }
        })
        .collect();
    (stored, want)
}

#[test]
fn gpu_the_half_float_store_keeps_a_night_when_the_light_carries_the_exposure() {
    let gpu = gpu();
    let cases = [
        ("moonlit", SkyLight::FULL_MOON_NIGHT, P.from_lux(cav_core::photometry::FULL_MOON_LUX) as f32),
        ("moonless", SkyLight::MOONLESS_NIGHT, P.from_lux(cav_core::photometry::MOONLESS_NIGHT_LUX) as f32),
    ];
    for (name, light, level) in cases {
        let pre = PreExposure::of(light, P);
        // (a) The pre-exposed route keeps it.
        let (stored, want) = ramp(&gpu, level, pre.scale(), true);
        for (i, (s, w)) in stored.iter().zip(&want).enumerate() {
            assert!(finite(*s), "{name}: pixel {i} is {s:?}");
            let err = (s[1] - w[1]).abs() / w[1];
            assert!(err <= 1.05e-3, "{name}: pixel {i}: stored {} against {} ({err})", s[1], w[1]);
        }
        let codes: Vec<[u8; 3]> = stored.iter().map(|&s| final_pass(s, 1.0)).collect();
        assert!(distinct_green(&codes) >= 64, "{name}: {} codes", distinct_green(&codes));
        // (b) Control: the multiply-only route does not.
        let (flat, _) = ramp(&gpu, level, 1.0, false);
        let codes: Vec<[u8; 3]> = flat.iter().map(|&s| final_pass(s, pre.scale())).collect();
        let n = distinct_green(&codes);
        if name == "moonlit" {
            assert!(n <= 40, "multiply-only {name}: {n} codes (the control must fail the 64)");
        } else {
            assert_eq!(n, 1, "multiply-only {name}: every stored value must be zero");
            assert!(flat.iter().all(|s| s[1] == 0.0));
        }
    }
}

#[test]
fn gpu_the_cap_keeps_the_sun_finite_where_the_uncapped_sun_overflows() {
    let gpu = gpu();
    // +1 stop of pre-exposure: the last pixel of the ramp is 1.14e5.
    let (capped, _) = ramp(&gpu, 5.7e4, 2.0, true);
    assert!(capped.iter().all(|&s| finite(s) && s[1] <= FRAMEBUFFER_CAP * 1.001), "the cap must hold");
    assert!(
        (capped[1023][1] - FRAMEBUFFER_CAP).abs() <= 32.0,
        "the last pixel is the cap: {}",
        capped[1023][1]
    );
    // Control: no cap.
    let (open, _) = ramp(&gpu, 5.7e4, 2.0, false);
    let last = open[1023][1];
    assert!(
        !(last.is_finite() && (last - 1.14e5).abs() / 1.14e5 < 0.01),
        "uncapped, +1 stop must not read back as 1.14e5: {last}"
    );
    // And the control is the stop, not the sun: with no pre-exposure the uncapped sun fits.
    let (day, _) = ramp(&gpu, 5.7e4, 1.0, false);
    assert!(finite(day[1023]) && (day[1023][1] - 5.7e4).abs() / 5.7e4 < 1e-3, "{}", day[1023][1]);
}

// ------------------------------------------------------------------------ 2. the twin

const TWIN: &str = "
@group(0) @binding(0) var<storage, read> inputs: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> outputs: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> expo: ExposureUniform;
@compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&inputs)) {
        return;
    }
    let c = inputs[i].xyz;
    outputs[3u * i] = vec4<f32>(expo_cap(c), 0.0);
    outputs[3u * i + 1u] = vec4<f32>(expo_night_tone(c, inputs[i].w, 1.0), 0.0);
    outputs[3u * i + 2u] = vec4<f32>(expo_final(c, expo), 0.0);
}
";

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn worst(a: [f32; 3], b: [f32; 3]) -> f32 {
    let scale = b.iter().fold(0.0f32, |m, v| m.max(v.abs())) + 1e-20;
    (0..3).map(|c| (a[c] - b[c]).abs() / scale).fold(0.0, f32::max)
}

#[test]
fn gpu_the_wgsl_functions_are_the_rust_twin() {
    let gpu = gpu();
    let pre = PreExposure::of(SkyLight::FULL_MOON_NIGHT, P);
    let ev_scale = scale_for_ev(3.0);
    let expo = ExposureUniform::new(pre, 3.0, P, NightTone::BlueShift).unwrap();
    let mut rng = Rng(0x5eed);
    let n = 4096usize;
    let mut inputs = Vec::with_capacity(n);
    for i in 0..n {
        let mut mag = 10f32.powf(-2.5 + 5.0 * rng.unit());
        if i % 4 == 0 {
            mag *= 1.0e3;
        }
        let hue = [0.2 + 0.8 * rng.unit(), 0.2 + 0.8 * rng.unit(), 0.2 + 0.8 * rng.unit()];
        let cd = 10f32.powf(-3.3 + 5.0 * rng.unit());
        inputs.push([hue[0] * mag, hue[1] * mag, hue[2] * mag, cd]);
    }
    let input = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("twin in"),
        size: (n * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(&input, 0, bytemuck::cast_slice(&inputs));
    let output = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("twin out"),
        size: (n * 48) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let expo_buffer = uniform(&gpu, bytemuck::bytes_of(&expo));
    let source = format!("{EXPOSURE_WGSL}\n{TWIN}");
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("twin"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipe = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("twin"),
        layout: None,
        module: &module,
        entry_point: Some("cs"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("twin"),
        layout: &pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: expo_buffer.as_entire_binding() },
        ],
    });
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("twin"), timestamp_writes: None });
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(n.div_ceil(64) as u32, 1, 1);
    }
    gpu.queue.submit([encoder.finish()]);
    let bytes = gpu.read_buffer(&output).expect("read-back");
    let out: Vec<[f32; 4]> = bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|v| {
            std::array::from_fn(|k| f32::from_le_bytes([v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]]))
        })
        .collect();

    // The controls: each must break its bound on at least one case.
    let control_cap = |c: [f32; 3]| {
        let m = c[0].max(c[1]).max(c[2]);
        if m > 65_000.0 { c.map(|v| v / m * 65_000.0) } else { c }
    };
    let control_tint = |c: [f32; 3], cd: f32| {
        let w = cav_core::photometry::night_weight(cd);
        let y = luminance(c);
        let tint = [NIGHT_TINT[0], NIGHT_TINT[1], NIGHT_TINT[2] * 1.01];
        std::array::from_fn::<f32, 3, _>(|i| c[i] + w * (y * tint[i] - c[i]))
    };
    let control_ceiling = |c: [f32; 3], cd: f32| {
        // a mesopic ceiling of 4 cd/m2: the weight at the same luminance in a stretched log scale
        let w = if cd >= 4.0 { 0.0 } else { cav_core::photometry::night_weight(cd * MESOPIC_CD_M2 / 4.0) };
        let y = luminance(c);
        std::array::from_fn::<f32, 3, _>(|i| c[i] + w * (y * NIGHT_TINT[i] - c[i]))
    };
    let (mut cap_broken, mut tint_broken, mut ceiling_broken) = (false, false, false);
    for (i, input) in inputs.iter().enumerate() {
        let c = [input[0], input[1], input[2]];
        let cd = input[3];
        let (g_cap, g_night, g_final) = (out[3 * i], out[3 * i + 1], out[3 * i + 2]);
        let g = |v: [f32; 4]| [v[0], v[1], v[2]];
        let (r_cap, r_night) = (cap_rgb(c), night_tone(NightTone::BlueShift, c, cd));
        let r_final = exposed(c, ev_scale, pre, P, NightTone::BlueShift);
        let cap_err =
            (0..3).map(|k| (g(g_cap)[k] - r_cap[k]).abs() / (r_cap[k].abs() + 1e-30)).fold(0.0, f32::max);
        assert!(cap_err <= 1e-5, "case {i}: cap {:?} against {r_cap:?}", g(g_cap));
        assert!(
            worst(g(g_night), r_night) <= 3e-4,
            "case {i}: night tone {:?} against {r_night:?} at {cd} cd/m2",
            g(g_night)
        );
        assert!(worst(g(g_final), r_final) <= 3e-4, "case {i}: final {:?} against {r_final:?}", g(g_final));
        cap_broken |= (0..3)
            .any(|k| (g(g_cap)[k] - control_cap(c)[k]).abs() / (control_cap(c)[k].abs() + 1e-30) > 1e-5);
        tint_broken |= worst(g(g_night), control_tint(c, cd)) > 3e-4;
        ceiling_broken |= worst(g(g_night), control_ceiling(c, cd)) > 3e-4;
    }
    assert!(
        cap_broken && tint_broken && ceiling_broken,
        "the controls must break their bounds: {cap_broken} {tint_broken} {ceiling_broken}"
    );
}

// ------------------------------------------------------------------------ 3. the chain

const DISC: &str = "
struct Disc { sun: vec4<f32>, sky: f32, pre: f32, capped: f32, radius: f32 }
@group(0) @binding(0) var<uniform> disc: Disc;
@fragment fn fs_disc(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    var c = vec3<f32>(disc.sky);
    if (distance(pos.xy, vec2<f32>(32.0, 32.0)) < disc.radius) {
        c = disc.sun.rgb;
    }
    c = c * disc.pre;
    if (disc.capped > 0.5) {
        c = expo_cap(c);
    }
    return vec4<f32>(c, 1.0);
}
";

const FINAL: &str = "
@group(0) @binding(0) var stored: texture_2d<f32>;
@group(0) @binding(1) var<uniform> expo: ExposureUniform;
fn neutral(c_in: vec3<f32>) -> vec3<f32> {
    let start = 0.8 - 0.04;
    let x = min(c_in.x, min(c_in.y, c_in.z));
    var offset = 0.04;
    if (x < 0.08) {
        offset = x - 6.25 * x * x;
    }
    let c = c_in - vec3<f32>(offset);
    let peak = max(c.x, max(c.y, c.z));
    if (peak < start) {
        return c;
    }
    let d = 1.0 - start;
    let new_peak = 1.0 - d * d / (peak + d - start);
    let g = 1.0 - 1.0 / (0.15 * (peak - new_peak) + 1.0);
    let s = c * (new_peak / peak);
    return s + g * (vec3<f32>(new_peak) - s);
}
@fragment fn fs_final(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let s = textureLoad(stored, vec2<i32>(pos.xy), 0).rgb;
    return vec4<f32>(neutral(expo_final(s, expo)), 1.0);
}
";

/// The disc into `rgba16float`, then the final pass into `Rgba8UnormSrgb`: both read back.
fn chain(gpu: &Gpu, pre: f32, ev_scale: f32, capped: bool) -> (Vec<[f32; 3]>, Vec<u8>) {
    let disc: [f32; 8] = [SUN[0], SUN[1], SUN[2], 0.0, 0.5, pre, if capped { 1.0 } else { 0.0 }, 16.0];
    let disc_buffer = uniform(gpu, bytemuck::cast_slice(&disc));
    let f16_target = texture(gpu, [64, 64], wgpu::TextureFormat::Rgba16Float, true);
    let first = pipeline(gpu, DISC, "fs_disc", wgpu::TextureFormat::Rgba16Float);
    draw(
        gpu,
        &first,
        &[wgpu::BindGroupEntry { binding: 0, resource: disc_buffer.as_entire_binding() }],
        &f16_target,
    );
    let expo = ExposureUniform {
        pre,
        ev: ev_scale,
        cd_per_stored: (P.unit_white_cd_m2() / f64::from(pre)) as f32,
        night: 0.0,
    };
    let expo_buffer = uniform(gpu, bytemuck::bytes_of(&expo));
    let view = f16_target.create_view(&wgpu::TextureViewDescriptor::default());
    let out = texture(gpu, [64, 64], wgpu::TextureFormat::Rgba8UnormSrgb, false);
    let second = pipeline(gpu, FINAL, "fs_final", wgpu::TextureFormat::Rgba8UnormSrgb);
    draw(
        gpu,
        &second,
        &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
            wgpu::BindGroupEntry { binding: 1, resource: expo_buffer.as_entire_binding() },
        ],
        &out,
    );
    (decode_f16(&read(gpu, &f16_target, 8)), read(gpu, &out, 4))
}

fn code_at(bytes: &[u8], x: usize, y: usize) -> [u8; 3] {
    let i = (y * 64 + x) * 4;
    [bytes[i], bytes[i + 1], bytes[i + 2]]
}

#[test]
fn gpu_the_chain_is_finite_and_repeatable_from_ev_0_to_3_with_the_sun_in_frame() {
    let gpu = gpu();
    for step in 0..=6 {
        let e = step as f32 * 0.5;
        let s = scale_for_ev(e);
        for (name, pre, ev_scale) in [("pre-exposure", s, 1.0), ("final EV", 1.0, s)] {
            let (stored, bytes) = chain(&gpu, pre, ev_scale, true);
            assert!(
                stored.iter().all(|&v| finite(v) && v.iter().all(|&c| c <= 65_504.0)),
                "{name} +{e}: the store"
            );
            assert_eq!(code_at(&bytes, 32, 32), [255, 255, 255], "{name} +{e}: the sun's centre is white");
            // A sky pixel against the reference final pass of what was stored.
            let sky = stored[2 * 64 + 2];
            let want = final_pass(sky, ev_scale);
            let got = code_at(&bytes, 2, 2);
            assert!(
                (0..3).all(|c| got[c].abs_diff(want[c]) <= 2),
                "{name} +{e}: sky {got:?} against {want:?}"
            );
            // Two runs, the same bytes.
            let (stored2, bytes2) = chain(&gpu, pre, ev_scale, true);
            assert_eq!(bytes, bytes2, "{name} +{e}: 8-bit bytes");
            assert!(
                stored.iter().zip(&stored2).all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits)),
                "{name} +{e}: f16 bytes"
            );
            // The reference store of the same value agrees with the centre.
            let centre = store(cap_rgb(SUN.map(|v| v * pre)));
            assert!((stored[32 * 64 + 32][1] - centre[1]).abs() / centre[1] < 1.05e-3, "{name} +{e}");
        }
        // Control: from +1 stop of pre-exposure an uncapped sun is not a finite number near its value.
        if e >= 1.0 {
            let (open, _) = chain(&gpu, s, 1.0, false);
            let v = open[32 * 64 + 32][1];
            let truth = SUN[1] * s;
            assert!(
                !(v.is_finite() && (v - truth).abs() / truth < 0.01),
                "uncapped +{e}: {v} against {truth}"
            );
        }
    }
}

// ------------------------------------------------------------------------ no adapter needed

/// The test shaders themselves parse and validate (this one runs in the CPU tier, so a slip in a
/// shader written without a GPU shows up before the owner's PC runs the rest).
#[test]
fn the_exposure_test_shaders_validate_in_naga() {
    for (name, body) in [("ramp", RAMP), ("twin", TWIN), ("disc", DISC), ("final", FINAL)] {
        let source = format!("{EXPOSURE_WGSL}\n{FULLSCREEN}\n{body}");
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }
}
