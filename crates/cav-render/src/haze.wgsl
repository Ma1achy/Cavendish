// Cavendish S21 / TASK-S21-23: volumetric haze around glowing emitters from the S21-10 light volume
// (`docs/research/bloom-and-post.md` §5, `glow_volume.py`).
//
// Concatenated after `tone.wgsl` (`hdr_cap_rgb`) and `light_fetch.wgsl` (`LightFetch`, `light_0`,
// `light_1`, `light_2`, `light_texel`, `RAMP_START`, `RAMP_END`).
//
// Half-resolution render pass (`ceil(width / 2) × ceil(height / 2)` `Rgba16Float`):
//   1. Reconstructs each ray from `HazeUniform` and `resolved_depth` (`R32Float`, conservative Reversed-Z).
//   2. Marches `steps` deterministic quadratic-warped midpoint samples along `[0, t_max]` through the
//      3-level S21-10 clipmap, integrating `sigma_s * E(x) / (4 * pi)` where `E(x)` is the trilinear,
//      solid-cell-masked L2 norm of the six ambient-cube faces.
//   3. Replaces the sub-cell near field (`r < core_radius_m`) of the nearest emitters analytically
//      with one closed-form `atan` segment integral while subtracting step overlap so `h >= 2 c`
//      stays pure volume march (`<= 4.5 %`) and `h < 1 c` matches the closed form (`<= 10 %`).

const HAZE_PI: f32 = 3.141592653589793;
const HAZE_INV_4PI: f32 = 0.07957747154594767;
const MAX_HAZE_STEPS: u32 = 64u;
const MAX_HAZE_CORES: u32 = 64u;

struct HazeUniform {
    // [cam_forward.xyz, inv_half_width]
    cam_forward: vec4<f32>,
    // [cam_right_scaled.xyz, inv_half_height]
    cam_right: vec4<f32>,
    // [cam_up_scaled.xyz, near_m] (near_m > 0 for perspective, < 0 for orthographic)
    cam_up: vec4<f32>,
    // [eye.xyz, ortho_far_m] (eye in target-relative metres)
    eye_far: vec4<f32>,
    // [ortho_right.xyz, ortho_half_width_m]
    ortho_right: vec4<f32>,
    // [ortho_up.xyz, ortho_half_height_m]
    ortho_up: vec4<f32>,
    // [sigma_s, max_distance_m, core_radius_m, warp_alpha]
    params: vec4<f32>,
    // [steps, core_count, control_code, frame_index]
    // control_code: 0 = production, 1 = VolumeOnly (no analytic core), 2 = PerFrameDither
    counts: vec4<u32>,
    // [full_width, full_height, half_width, half_height]
    dims: vec4<u32>,
};

struct HazeCoreGpu {
    // [pos_rel.x, pos_rel.y, pos_rel.z, eps_m] (target-relative metres)
    pos_eps: vec4<f32>,
    // [power_over_4pi.r, power_over_4pi.g, power_over_4pi.b, lobe_code]
    // lobe_code: 6.0 = isotropic volume emitter, 0.0..5.0 = Lambertian face lobe
    power_lobe: vec4<f32>,
};

@group(0) @binding(0) var<uniform> haze: HazeUniform;
@group(0) @binding(1) var resolved_depth: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> cores: array<HazeCoreGpu>;

@vertex
fn vs_haze(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(uv * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

// atan(x) for x >= 0: three halvings, then the series to t^9 (`light_volume.wgsl` twin).
fn haze_atan_nonneg(x: f32) -> f32 {
    let flip = x > 1.0;
    var t = select(x, 1.0 / x, flip);
    for (var k = 0; k < 3; k++) {
        t = t / (1.0 + sqrt(1.0 + t * t));
    }
    let z = -(t * t);
    let s = t * (1.0 + z * (1.0 / 3.0 + z * (1.0 / 5.0 + z * (1.0 / 7.0 + z * (1.0 / 9.0)))));
    let r = 8.0 * s;
    return select(r, 0.5 * HAZE_PI - r, flip);
}

fn haze_atan_signed(x: f32) -> f32 {
    let ax = abs(x);
    let r = haze_atan_nonneg(ax);
    return select(-r, r, x >= 0.0);
}

fn haze_hash_unit(v: u32) -> f32 {
    var x = v * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return f32(x >> 8u) / 16777216.0;
}

fn haze_lobe_normal(lobe: u32) -> vec3<f32> {
    var n = vec3<f32>(0.0);
    if lobe < 6u {
        n[lobe / 2u] = select(-1.0, 1.0, (lobe % 2u) == 0u);
    }
    return n;
}

// Samples all 6 faces of the ambient cube at `pos` in clipmap `level` with a single 8-corner
// trilinear weight pass and solid-cell masking, returning the scalar irradiance per RGB channel.
fn haze_cube_level(level: u32, pos: vec3<f32>) -> vec3<f32> {
    if light.on.x == 2u {
        if level == 0u {
            // Isotropic flood-fill across all 6 faces yields |(ex, ey, ez)| = 2 * sqrt(3) * E;
            // `haze_irradiance` already applies the outer fade once via `1.0 - t`.
            return light_flood_raw(pos) * 3.4641016;
        }
        return vec3<f32>(0.0);
    }
    let cell = light.frac[level].w;
    if cell <= 0.0 {
        return vec3<f32>(0.0);
    }
    let at = light.frac[level].xyz + pos / cell - vec3<f32>(0.5);
    let f = floor(at);
    let t = at - f;
    let c0 = light.base[level].xyz + vec3<i32>(f);

    var m0 = vec3<f32>(0.0);
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var m3 = vec3<f32>(0.0);
    var m4 = vec3<f32>(0.0);
    var m5 = vec3<f32>(0.0);
    var kept = 0.0;

    for (var i = 0u; i < 8u; i = i + 1u) {
        let o = vec3<i32>(i32(i & 1u), i32((i >> 1u) & 1u), i32((i >> 2u) & 1u));
        let w3 = mix(vec3<f32>(1.0) - t, t, vec3<f32>(o));
        let w = w3.x * w3.y * w3.z;
        let m = (c0 + o) & vec3<i32>(63);

        let v0 = light_texel(level, vec3<i32>(m.x, m.y, m.z));
        if v0.a < 0.5 {
            let v1 = light_texel(level, vec3<i32>(m.x, m.y, 64 + m.z));
            let v2 = light_texel(level, vec3<i32>(m.x, m.y, 128 + m.z));
            let v3 = light_texel(level, vec3<i32>(m.x, m.y, 192 + m.z));
            let v4 = light_texel(level, vec3<i32>(m.x, m.y, 256 + m.z));
            let v5 = light_texel(level, vec3<i32>(m.x, m.y, 320 + m.z));
            m0 = m0 + w * v0.rgb;
            m1 = m1 + w * v1.rgb;
            m2 = m2 + w * v2.rgb;
            m3 = m3 + w * v3.rgb;
            m4 = m4 + w * v4.rgb;
            m5 = m5 + w * v5.rgb;
            kept = kept + w;
        }
    }

    var f0 = vec3<f32>(0.0);
    var f1 = vec3<f32>(0.0);
    var f2 = vec3<f32>(0.0);
    var f3 = vec3<f32>(0.0);
    var f4 = vec3<f32>(0.0);
    var f5 = vec3<f32>(0.0);
    if kept > 1.0e-4 {
        let inv_kept = 1.0 / kept;
        f0 = m0 * inv_kept;
        f1 = m1 * inv_kept;
        f2 = m2 * inv_kept;
        f3 = m3 * inv_kept;
        f4 = m4 * inv_kept;
        f5 = m5 * inv_kept;
    } else {
        for (var i = 0u; i < 8u; i = i + 1u) {
            let o = vec3<i32>(i32(i & 1u), i32((i >> 1u) & 1u), i32((i >> 2u) & 1u));
            let w3 = mix(vec3<f32>(1.0) - t, t, vec3<f32>(o));
            let w = w3.x * w3.y * w3.z;
            let m = (c0 + o) & vec3<i32>(63);
            f0 = f0 + w * light_texel(level, vec3<i32>(m.x, m.y, m.z)).rgb;
            f1 = f1 + w * light_texel(level, vec3<i32>(m.x, m.y, 64 + m.z)).rgb;
            f2 = f2 + w * light_texel(level, vec3<i32>(m.x, m.y, 128 + m.z)).rgb;
            f3 = f3 + w * light_texel(level, vec3<i32>(m.x, m.y, 192 + m.z)).rgb;
            f4 = f4 + w * light_texel(level, vec3<i32>(m.x, m.y, 256 + m.z)).rgb;
            f5 = f5 + w * light_texel(level, vec3<i32>(m.x, m.y, 320 + m.z)).rgb;
        }
    }

    let ax = max(f0 + f1, vec3<f32>(0.0));
    let ay = max(f2 + f3, vec3<f32>(0.0));
    let az = max(f4 + f5, vec3<f32>(0.0));
    return sqrt(ax * ax + ay * ay + az * az);
}

fn haze_irradiance(pos: vec3<f32>) -> vec3<f32> {
    if light.on.x == 0u {
        return vec3<f32>(0.0);
    }
    var result = vec3<f32>(0.0);
    var share = 1.0;
    for (var k = 0u; k < 3u; k = k + 1u) {
        let cell = light.frac[k].w;
        if cell <= 0.0 {
            continue;
        }
        let centre = light.lo[k].xyz + vec3<i32>(32);
        let rel = vec3<f32>(light.base[k].xyz - centre) + light.frac[k].xyz + pos / cell;
        let q = max(abs(rel.x), max(abs(rel.y), abs(rel.z)));
        var t = clamp((q - RAMP_START) / (RAMP_END - RAMP_START), 0.0, 1.0);
        if light.on.y == 1u {
            t = select(0.0, 1.0, q >= RAMP_START);
        }
        let mine = share * (1.0 - t);
        if mine > 0.0 {
            result = result + mine * haze_cube_level(k, pos);
        }
        share = share * t;
        if share <= 0.0 {
            break;
        }
    }
    return result;
}

@fragment
fn fs_haze_march(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let steps = min(haze.counts.x, MAX_HAZE_STEPS);
    let sigma_s = haze.params.x;
    if steps == 0u || sigma_s <= 0.0 {
        return vec4<f32>(0.0);
    }

    let hx = i32(clip.x);
    let hy = i32(clip.y);
    let full_max = vec2<i32>(i32(haze.dims.x) - 1, i32(haze.dims.y) - 1);
    let base_px = vec2<i32>(hx * 2, hy * 2);
    let p00 = clamp(base_px, vec2<i32>(0), full_max);
    let p10 = clamp(base_px + vec2<i32>(1, 0), vec2<i32>(0), full_max);
    let p01 = clamp(base_px + vec2<i32>(0, 1), vec2<i32>(0), full_max);
    let p11 = clamp(base_px + vec2<i32>(1, 1), vec2<i32>(0), full_max);

    let d00 = textureLoad(resolved_depth, p00, 0).r;
    let d10 = textureLoad(resolved_depth, p10, 0).r;
    let d01 = textureLoad(resolved_depth, p01, 0).r;
    let d11 = textureLoad(resolved_depth, p11, 0).r;
    let d_max = max(max(d00, d10), max(d01, d11));

    let u = (f32(hx) + 0.5) * haze.cam_forward.w;
    let v = (f32(hy) + 0.5) * haze.cam_right.w;
    let sx = 2.0 * u - 1.0;
    let sy = 1.0 - 2.0 * v;

    let near = haze.cam_up.w;
    var ro = haze.eye_far.xyz;
    var rd = haze.cam_forward.xyz;
    var t_hit = haze.params.y;
    if near > 0.0 {
        let raw_dir = haze.cam_forward.xyz + sx * haze.cam_right.xyz + sy * haze.cam_up.xyz;
        let raw_len = length(raw_dir);
        if raw_len > 1.0e-12 {
            rd = raw_dir / raw_len;
        }
        if d_max > 0.0 {
            t_hit = (near / d_max) * raw_len;
        }
    } else {
        let far = haze.eye_far.w;
        ro = haze.eye_far.xyz
            + sx * haze.ortho_right.xyz * haze.ortho_right.w
            + sy * haze.ortho_up.xyz * haze.ortho_up.w;
        if d_max > 0.0 {
            t_hit = max(far * (1.0 - 2.0 * d_max), 0.0);
        }
    }

    let t_max = clamp(t_hit, 0.0, haze.params.y);
    if t_max <= 1.0e-6 {
        return vec4<f32>(0.0);
    }

    let n_cores = min(haze.counts.y, MAX_HAZE_CORES);
    let r_core = haze.params.z;
    let r_core2 = r_core * r_core;
    let alpha = clamp(haze.params.w, 0.05, 1.0);
    let control = haze.counts.z;
    let use_cores = (control != 1u) && (r_core > 0.0) && (n_cores > 0u);

    var hit_ta: array<f32, 16>;
    var hit_tb: array<f32, 16>;
    var hit_n = 0u;
    var hit_overflow = false;
    var core_acc = vec3<f32>(0.0);
    if use_cores {
        for (var k = 0u; k < n_cores; k = k + 1u) {
            let core = cores[k];
            let delta = core.pos_eps.xyz - ro;
            let tc = dot(delta, rd);
            let h2 = max(dot(delta, delta) - tc * tc, 0.0);
            if h2 >= r_core2 {
                continue;
            }
            let half_chord = sqrt(r_core2 - h2);
            let ta = max(0.0, tc - half_chord);
            let tb = min(t_max, tc + half_chord);
            if tb <= ta {
                continue;
            }
            if hit_n < 16u {
                hit_ta[hit_n] = ta;
                hit_tb[hit_n] = tb;
                hit_n = hit_n + 1u;
            } else {
                hit_overflow = true;
            }
            let eps = max(core.pos_eps.w, 1.0e-3);
            let p_mid = ro + (0.5 * (ta + tb)) * rd;
            var face_w = 1.0;
            let lobe_f = core.power_lobe.w;
            if lobe_f < 5.5 {
                let n_f = haze_lobe_normal(u32(lobe_f + 0.5));
                let dir_mid = p_mid - core.pos_eps.xyz;
                let dir_len = length(dir_mid);
                if dir_len > 1.0e-6 {
                    face_w = max(dot(n_f, dir_mid / dir_len), 0.0);
                } else {
                    face_w = 0.0;
                }
            }
            if face_w <= 0.0 {
                continue;
            }
            if light.on.x == 1u {
                let e_mid = haze_irradiance(p_mid);
                let e_peak = max(e_mid.r, max(e_mid.g, e_mid.b));
                let p_peak = max(core.power_lobe.r, max(core.power_lobe.g, core.power_lobe.b)) * face_w;
                let r_mid2 = dot(p_mid - core.pos_eps.xyz, p_mid - core.pos_eps.xyz);
                let cell0 = max(light.frac[0].w, 0.1);
                let e_expected = p_peak / max(r_mid2 + cell0 * cell0, 1.0e-4);
                if e_peak <= 0.02 * e_expected {
                    continue;
                }
            }
            let s = sqrt(h2 + eps * eps);
            let angle = haze_atan_signed((tb - tc) / s) - haze_atan_signed((ta - tc) / s);
            let scale = sigma_s * HAZE_INV_4PI * face_w * angle / s;
            core_acc = core_acc + core.power_lobe.rgb * max(scale, 0.0);
        }
    }

    var vol_acc = vec3<f32>(0.0);
    if light.on.x != 0u {
        let inv_steps = 1.0 / f32(steps);
        for (var i = 0u; i < steps; i = i + 1u) {
            let u0 = f32(i) * inv_steps;
            let u1 = f32(i + 1u) * inv_steps;
            let t0 = t_max * (alpha * u0 + (1.0 - alpha) * u0 * u0);
            let t1 = t_max * (alpha * u1 + (1.0 - alpha) * u1 * u1);
            let dt = t1 - t0;
            var tm = 0.5 * (t0 + t1);
            if control == 2u {
                let seed = u32(hx) * 31u + u32(hy) * 131u + i * 977u + haze.counts.w * 7919u;
                let jitter = haze_hash_unit(seed) - 0.5;
                tm = clamp(tm + jitter * dt, 0.0, t_max);
            }
            var keep = 1.0;
            if use_cores && dt > 1.0e-6 {
                if !hit_overflow {
                    for (var k = 0u; k < hit_n; k = k + 1u) {
                        let overlap = max(0.0, min(t1, hit_tb[k]) - max(t0, hit_ta[k])) / dt;
                        keep = min(keep, 1.0 - overlap);
                    }
                } else {
                    for (var k = 0u; k < n_cores; k = k + 1u) {
                        let core = cores[k];
                        let delta = core.pos_eps.xyz - ro;
                        let tc = dot(delta, rd);
                        let h2 = max(dot(delta, delta) - tc * tc, 0.0);
                        if h2 >= r_core2 {
                            continue;
                        }
                        let half_chord = sqrt(r_core2 - h2);
                        let ta = max(0.0, tc - half_chord);
                        let tb = min(t_max, tc + half_chord);
                        if tb <= ta {
                            continue;
                        }
                        let overlap = max(0.0, min(t1, tb) - max(t0, ta)) / dt;
                        keep = min(keep, 1.0 - overlap);
                    }
                }
            }
            if keep > 0.0 {
                let pos = ro + tm * rd;
                vol_acc = vol_acc + haze_irradiance(pos) * (keep * dt);
            }
        }
    }

    let total = vol_acc * (sigma_s * HAZE_INV_4PI) + core_acc;
    return vec4<f32>(hdr_cap_rgb(max(total, vec3<f32>(0.0))), 1.0);
}
