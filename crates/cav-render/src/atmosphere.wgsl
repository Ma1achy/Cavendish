// Physically based spherical LUT atmosphere compute passes (TASK-S21-28,
// `docs/research/atmosphere.md` §4 & §10; Hillaire 2020 / Bruneton & Neyret 2008).
//
// Four lookup tables in `rgba32float` (full `f32` dynamic range through twilight, core WebGPU
// `write`-only storage textures and `textureLoad` bilinear fetches with no optional filterable-f32
// feature required):
//   1. `cs_transmittance`  : 256 x 64 transmittance to the top of the atmosphere
//   2. `cs_multiscatter`   : 32 x 32 isotropic multiple-scattering transfer `Psi_ms(h, mu_s)`
//   3. `cs_sky_view`       : 200 x 100 horizon-concentrated sky-view dome (sun disc omitted)
//   4. `cs_aerial`         : 32 x 32 x 32 camera-frustum aerial-perspective froxel volume

const PI: f32 = 3.14159265358979323846;
const TAU: f32 = 6.28318530717958647692;
const FRAC_PI_2: f32 = 1.57079632679489661923;

const TRANS_W: u32 = 256u;
const TRANS_H: u32 = 64u;
const TRANS_STEPS: u32 = 256u;

const MS_SIDE: u32 = 32u;
const MS_STEPS: u32 = 20u;
const MS_MU_S_MIN: f32 = -0.45;
const MS_MU_S_SPAN: f32 = 1.45;
const SUN_PENUMBRA_HALF_WIDTH_RAD: f32 = 0.00465047;

const SKY_W: u32 = 200u;
const SKY_H: u32 = 100u;
const SKY_STEPS: u32 = 32u;

const AP_SIDE: u32 = 32u;
const AP_SUBSTEPS: u32 = 2u;
const AP_MIN_DIST: f32 = 1.0;

const AERIAL_TRANS_W: u32 = 128u;
const AERIAL_TRANS_H: u32 = 64u;
const AERIAL_TRANS_STEPS: u32 = 4u;
const AERIAL_TRANS_K: f32 = 1.0;
const AERIAL_TRANS_MIN_D: f32 = 32.0;
const AERIAL_TRANS_MAX_D_FLOOR: f32 = 45000.0;

struct AtmosphereUniform {
    // [ground_r, top_r, h_atm, h_max]
    radii: vec4<f32>,
    // [rayleigh_s.r, rayleigh_s.g, rayleigh_s.b, inv_h_rayleigh]
    rayleigh: vec4<f32>,
    // [mie_s.r, mie_s.g, mie_s.b, inv_h_mie]
    mie_scatter: vec4<f32>,
    // [mie_ext.r, mie_ext.g, mie_ext.b, mie_g]
    mie_extinct: vec4<f32>,
    // [ozone_a.r, ozone_a.g, ozone_a.b, ozone_centre]
    ozone: vec4<f32>,
    // [ground_albedo.r, ground_albedo.g, ground_albedo.b, inv_ozone_half_width]
    ground: vec4<f32>,
    // [s_up_ground.r, s_up_ground.g, s_up_ground.b, fault]
    ground_rescatter: vec4<f32>,
    // [sun_dir.x, sun_dir.y, sun_dir.z, observer_height_m]
    sun_obs: vec4<f32>,
    // [cam_forward.x, cam_forward.y, cam_forward.z, max_distance_m]
    cam_forward: vec4<f32>,
    // [cam_right_scaled.x, cam_right_scaled.y, cam_right_scaled.z, 0.0]
    cam_right: vec4<f32>,
    // [cam_up_scaled.x, cam_up_scaled.y, cam_up_scaled.z, 0.0]
    cam_up: vec4<f32>,
    // [moon_dir.x, moon_dir.y, moon_dir.z, 0.0]
    moon_dir: vec4<f32>,
    // [E_moon / E_sun (R, G, B), 0.0]
    moon_irradiance: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: AtmosphereUniform;

// Stage 1: transmittance output (256 x 64).
@group(1) @binding(0) var out_transmittance: texture_storage_2d<rgba32float, write>;

// Stage 2: transmittance input -> multiple-scattering output (32 x 32).
@group(1) @binding(1) var tex_trans_ms: texture_2d<f32>;
@group(1) @binding(2) var out_multiscatter: texture_storage_2d<rgba32float, write>;

// Stage 3 & 4: transmittance + multiple-scattering inputs -> sky-view (200 x 100) & aerial (32^3).
@group(1) @binding(3) var tex_trans: texture_2d<f32>;
@group(1) @binding(4) var tex_ms: texture_2d<f32>;
@group(1) @binding(5) var out_sky_view: texture_storage_2d<rgba32float, write>;
@group(1) @binding(6) var out_aerial: texture_storage_3d<rgba32float, write>;

// Stage 5: 128 x 64 aerial transmittance LUT T_rgb(log_d, dir_z).
@group(1) @binding(7) var out_aerial_transmittance: texture_storage_2d<rgba32float, write>;

struct MediumSample {
    sr: vec3<f32>,
    sm: vec3<f32>,
    ext: vec3<f32>,
};

fn sample_medium(height_m: f32) -> MediumSample {
    let h = max(height_m, 0.0);
    let dr = exp(-h * params.rayleigh.w);
    let dm = exp(-h * params.mie_scatter.w);
    let doz = max(0.0, 1.0 - abs(h - params.ozone.w) * params.ground.w);
    let sr = params.rayleigh.xyz * dr;
    let sm = params.mie_scatter.xyz * dm;
    let ext = sr + params.mie_extinct.xyz * dm + params.ozone.xyz * doz;
    return MediumSample(sr, sm, ext);
}

fn ray_top_distance(ground_r: f32, top_r: f32, h0: f32, mu: f32) -> f32 {
    let h_atm = top_r - ground_r;
    let hc = clamp(h0, 0.0, h_atm);
    let r = ground_r + hc;
    let delta_t = max(0.0, (h_atm - hc) * (top_r + r));
    let rmu = r * mu;
    let s = sqrt(rmu * rmu + delta_t);
    if mu >= 0.0 {
        return delta_t / max(s + rmu, 1.0e-6);
    }
    return -rmu + s;
}

fn ray_ground_distance(ground_r: f32, h0: f32, mu: f32) -> f32 {
    if mu >= 0.0 {
        return -1.0;
    }
    let hc = max(h0, 0.0);
    let r = ground_r + hc;
    let rmu = r * mu;
    let dg = hc * (2.0 * ground_r + hc);
    let disc = rmu * rmu - dg;
    if disc < 0.0 {
        return -1.0;
    }
    return dg / max(-rmu + sqrt(disc), 1.0e-6);
}

fn altitude_along_ray(ground_r: f32, h0: f32, mu: f32, t: f32) -> f32 {
    let hc = max(h0, 0.0);
    let r = ground_r + hc;
    let dg = max(0.0, hc * (2.0 * ground_r + hc) + t * (2.0 * r * mu + t));
    return dg / (sqrt(ground_r * ground_r + dg) + ground_r);
}

fn horizon_cos(ground_r: f32, h0: f32) -> f32 {
    let hc = max(h0, 0.0);
    let rho = sqrt(max(0.0, hc * (2.0 * ground_r + hc)));
    return -rho / (ground_r + hc);
}

fn phase_rayleigh(cos_theta: f32) -> f32 {
    return 3.0 * (1.0 + cos_theta * cos_theta) / (16.0 * PI);
}

fn phase_cornette_shanks(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let base = max(1.0 + g2 - 2.0 * g * cos_theta, 1.0e-6);
    return 3.0 / (8.0 * PI) * ((1.0 - g2) * (1.0 + cos_theta * cos_theta))
        / ((2.0 + g2) * base * sqrt(base));
}

fn sample_2d_rgb(tex: texture_2d<f32>, width: u32, height: u32, x_unit: f32, y_unit: f32) -> vec3<f32> {
    let px = clamp(x_unit, 0.0, 1.0) * f32(width - 1u);
    let py = clamp(y_unit, 0.0, 1.0) * f32(height - 1u);
    let i0 = min(u32(floor(px)), width - 2u);
    let j0 = min(u32(floor(py)), height - 2u);
    let fx = clamp(px - f32(i0), 0.0, 1.0);
    let fy = clamp(py - f32(j0), 0.0, 1.0);
    let c00 = textureLoad(tex, vec2<i32>(i32(i0), i32(j0)), 0).xyz;
    let c10 = textureLoad(tex, vec2<i32>(i32(i0 + 1u), i32(j0)), 0).xyz;
    let c01 = textureLoad(tex, vec2<i32>(i32(i0), i32(j0 + 1u)), 0).xyz;
    let c11 = textureLoad(tex, vec2<i32>(i32(i0 + 1u), i32(j0 + 1u)), 0).xyz;
    let top = c00 * (1.0 - fx) + c10 * fx;
    let bot = c01 * (1.0 - fx) + c11 * fx;
    return top * (1.0 - fy) + bot * fy;
}

fn lookup_transmittance(tex: texture_2d<f32>, height_m: f32, mu: f32) -> vec3<f32> {
    let ground_r = params.radii.x;
    let top_r = params.radii.y;
    let h_atm = params.radii.z;
    let h_max = params.radii.w;
    let hc = clamp(height_m, 0.0, h_atm);
    let rho = sqrt(max(0.0, hc * (2.0 * ground_r + hc)));
    let mu_horiz = -rho / (ground_r + hc);
    if mu < mu_horiz {
        return vec3<f32>(0.0);
    }
    let x_r = clamp(rho / max(h_max, 1.0e-6), 0.0, 1.0);
    let d = ray_top_distance(ground_r, top_r, hc, mu);
    let d_min = max(0.0, h_atm - hc);
    let d_max = rho + h_max;
    let x_mu = clamp((d - d_min) / max(d_max - d_min, 1.0e-6), 0.0, 1.0);
    return sample_2d_rgb(tex, TRANS_W, TRANS_H, x_mu, x_r);
}

fn lookup_transmittance_sun_penumbra(tex: texture_2d<f32>, height_m: f32, mu_s: f32) -> vec3<f32> {
    let ground_r = params.radii.x;
    let h_atm = params.radii.z;
    let hc = clamp(height_m, 0.0, h_atm);
    let rho = sqrt(max(0.0, hc * (2.0 * ground_r + hc)));
    let mu_horiz = -rho / (ground_r + hc);
    let u = clamp((mu_s - (mu_horiz - SUN_PENUMBRA_HALF_WIDTH_RAD)) / (2.0 * SUN_PENUMBRA_HALF_WIDTH_RAD), 0.0, 1.0);
    if u <= 0.0 {
        return vec3<f32>(0.0);
    }
    let penumbra = u * u * (3.0 - 2.0 * u);
    return lookup_transmittance(tex, hc, max(mu_s, mu_horiz)) * penumbra;
}

fn multiscatter_polar_node_weight(a: u32) -> vec2<f32> {
    var sum_w = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let vk = 1.0 - 2.0 * ((f32(k) + 0.5) / 8.0);
        sum_w = sum_w + (0.15 + 2.55 * vk * vk);
    }
    let v = 1.0 - 2.0 * ((f32(a) + 0.5) / 8.0);
    let v2 = v * v;
    let dz = v * (0.15 + 0.85 * v2);
    let w = (0.15 + 2.55 * v2) / sum_w;
    return vec2<f32>(dz, w);
}

fn lookup_multiscatter(tex: texture_2d<f32>, height_m: f32, sun_zenith_cos: f32) -> vec3<f32> {
    if params.ground_rescatter.w >= 0.5 {
        // Control fault 1: omit multiple scattering in downstream LUTs.
        return vec3<f32>(0.0);
    }
    let h_atm = params.radii.z;
    let x_s = clamp((sun_zenith_cos - MS_MU_S_MIN) / MS_MU_S_SPAN, 0.0, 1.0);
    let x_h = sqrt(clamp(max(height_m, 0.0) / max(h_atm, 1.0e-6), 0.0, 1.0));
    let px = x_s * f32(MS_SIDE - 1u);
    let py = x_h * f32(MS_SIDE - 1u);
    let i0 = min(u32(floor(px)), MS_SIDE - 2u);
    let j0 = min(u32(floor(py)), MS_SIDE - 2u);
    let fx = clamp(px - f32(i0), 0.0, 1.0);
    let fy = clamp(py - f32(j0), 0.0, 1.0);
    let c00 = textureLoad(tex, vec2<i32>(i32(i0), i32(j0)), 0).xyz;
    let c10 = textureLoad(tex, vec2<i32>(i32(i0 + 1u), i32(j0)), 0).xyz;
    let c01 = textureLoad(tex, vec2<i32>(i32(i0), i32(j0 + 1u)), 0).xyz;
    let c11 = textureLoad(tex, vec2<i32>(i32(i0 + 1u), i32(j0 + 1u)), 0).xyz;
    let v0 = c00 * (1.0 - fy) + c01 * fy;
    let v1 = c10 * (1.0 - fy) + c11 * fy;
    var out = vec3<f32>(0.0);
    for (var ch: u32 = 0u; ch < 3u; ch = ch + 1u) {
        let a = v0[ch];
        let b = v1[ch];
        if a > 1.0e-20 && b > 1.0e-20 {
            let log_ratio = clamp(log(b / a), -35.0, 35.0);
            out[ch] = a * exp(fx * log_ratio);
        } else {
            out[ch] = a * (1.0 - fx) + b * fx;
        }
    }
    return out;
}

// ===============================================================================================
// Pass 1: 256 x 64 Transmittance LUT
// ===============================================================================================

@compute @workgroup_size(8, 8, 1)
fn cs_transmittance(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= TRANS_W || gid.y >= TRANS_H {
        return;
    }
    let ground_r = params.radii.x;
    let top_r = params.radii.y;
    let h_atm = params.radii.z;
    let h_max = params.radii.w;

    let x_r = f32(gid.y) / f32(TRANS_H - 1u);
    let rho = x_r * h_max;
    let rho2 = rho * rho;
    let h0 = rho2 / (sqrt(ground_r * ground_r + rho2) + ground_r);
    let r = ground_r + h0;
    let mu_horiz = -rho / r;
    let d_min = max(0.0, h_atm - h0);
    let d_max = rho + h_max;

    let x_mu = f32(gid.x) / f32(TRANS_W - 1u);
    let delta_d = x_mu * (d_max - d_min);
    let d = d_min + delta_d;
    var mu = 1.0;
    if d > 1.0e-6 {
        mu = clamp((2.0 * r * d_min - delta_d * (d + d_min)) / (2.0 * r * d), mu_horiz, 1.0);
    }

    let ray_len = ray_top_distance(ground_r, top_r, h0, mu);
    var tau = vec3<f32>(0.0);
    for (var s: u32 = 0u; s < TRANS_STEPS; s = s + 1u) {
        let u0 = f32(s) / f32(TRANS_STEPS);
        let u1 = f32(s + 1u) / f32(TRANS_STEPS);
        let t0 = ray_len * u0 * u0;
        let t1 = ray_len * u1 * u1;
        let dt = t1 - t0;
        let t = 0.5 * (t0 + t1);
        let h = altitude_along_ray(ground_r, h0, mu, t);
        let med = sample_medium(h);
        tau = tau + med.ext * dt;
    }
    textureStore(out_transmittance, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(exp(-tau), 1.0));
}

// ===============================================================================================
// Pass 2: 32 x 32 Multiple-Scattering LUT
// ===============================================================================================

@compute @workgroup_size(8, 8, 1)
fn cs_multiscatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= MS_SIDE || gid.y >= MS_SIDE {
        return;
    }
    let ground_r = params.radii.x;
    let top_r = params.radii.y;
    let h_atm = params.radii.z;
    let mie_g = params.mie_extinct.w;
    let albedo = params.ground.xyz;
    let s_up_ground = params.ground_rescatter.xyz;

    let x_h = f32(gid.y) / f32(MS_SIDE - 1u);
    let h0 = max(h_atm * x_h * x_h, 0.5);
    let r0 = ground_r + h0;

    let x_s = f32(gid.x) / f32(MS_SIDE - 1u);
    let mu_s = MS_MU_S_MIN + MS_MU_S_SPAN * x_s;
    let sun = vec3<f32>(0.0, sqrt(max(0.0, 1.0 - mu_s * mu_s)), mu_s);

    var l2_sum = vec3<f32>(0.0);
    var fms_sum = vec3<f32>(0.0);

    for (var a: u32 = 0u; a < 8u; a = a + 1u) {
        let nw = multiscatter_polar_node_weight(a);
        let dz = nw.x;
        let w = nw.y * 0.125;
        let sin_th = sqrt(max(0.0, 1.0 - dz * dz));
        for (var b: u32 = 0u; b < 8u; b = b + 1u) {
            let phi = TAU * ((f32(b) + 0.5) / 8.0);
            let dir = vec3<f32>(sin_th * cos(phi), sin_th * sin(phi), dz);

            let tg = ray_ground_distance(ground_r, h0, dz);
            let hit_ground = tg >= 0.0;
            var ray_len = tg;
            if !hit_ground {
                ray_len = ray_top_distance(ground_r, top_r, h0, dz);
            }
            let cos_theta = dot(dir, sun);
            let pr = phase_rayleigh(cos_theta);
            let pm = phase_cornette_shanks(cos_theta, mie_g);

            var t_prefix = vec3<f32>(1.0);
            var l0 = vec3<f32>(0.0);
            var lf = vec3<f32>(0.0);

            for (var s: u32 = 0u; s < MS_STEPS; s = s + 1u) {
                let u0 = f32(s) / f32(MS_STEPS);
                let u1 = f32(s + 1u) / f32(MS_STEPS);
                let t0 = ray_len * u0 * u0;
                let t1 = ray_len * u1 * u1;
                let dt = t1 - t0;
                let t = 0.5 * (t0 + t1);
                let h = altitude_along_ray(ground_r, h0, dz, t);
                let rt = ground_r + h;
                let p = vec3<f32>(t * dir.x, t * dir.y, r0 + t * dz);
                let mu_s_t = clamp(dot(p, sun) / rt, -1.0, 1.0);
                let t_sun = lookup_transmittance_sun_penumbra(tex_trans_ms, h, mu_s_t);
                let med = sample_medium(h);

                let tr = exp(-med.ext * dt);
                let sint = select(vec3<f32>(dt), (vec3<f32>(1.0) - tr) / max(med.ext, vec3<f32>(1.0e-12)), med.ext > vec3<f32>(1.0e-12));
                let s1 = (med.sr * pr + med.sm * pm) * t_sun;
                l0 = l0 + t_prefix * s1 * sint;
                lf = lf + t_prefix * (med.sr + med.sm) * sint;
                t_prefix = t_prefix * tr;
            }

            if hit_ground {
                let gp = vec3<f32>(ray_len * dir.x, ray_len * dir.y, r0 + ray_len * dz);
                let inv_rg = 1.0 / max(length(gp), 1.0);
                let mu_s_g = clamp(dot(gp, sun) * inv_rg, -1.0, 1.0);
                if mu_s_g > 0.0 {
                    let t_sun_g = lookup_transmittance(tex_trans_ms, 0.0, mu_s_g);
                    let brdf = mu_s_g / PI;
                    l0 = l0 + t_prefix * t_sun_g * albedo * brdf;
                }
                lf = lf + t_prefix * albedo * s_up_ground;
            }

            l2_sum = l2_sum + l0 * w;
            fms_sum = fms_sum + lf * w;
        }
    }

    let l2 = l2_sum;
    let fms = min(fms_sum, vec3<f32>(0.99999));
    let psi = l2 / (vec3<f32>(1.0) - fms);
    textureStore(out_multiscatter, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(psi, 1.0));
}

// ===============================================================================================
// Pass 3: 200 x 100 Sky-View LUT
// ===============================================================================================

@compute @workgroup_size(8, 8, 1)
fn cs_sky_view(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= SKY_W || gid.y >= SKY_H {
        return;
    }
    let ground_r = params.radii.x;
    let top_r = params.radii.y;
    let h_atm = params.radii.z;
    let mie_g = params.mie_extinct.w;
    let sun = normalize(params.sun_obs.xyz);
    let h0 = clamp(params.sun_obs.w, 0.5, h_atm - 0.5);
    let r0 = ground_r + h0;

    let sin_horiz = clamp(horizon_cos(ground_r, h0), -1.0, 0.0);
    let lat_horiz = asin(sin_horiz);
    let half_h = SKY_H / 2u;
    let below_horizon = gid.y < half_h;

    var lat = 0.0;
    if below_horizon {
        let s = 1.0 - (f32(gid.y) / f32(half_h - 1u));
        lat = lat_horiz - s * s * (FRAC_PI_2 + lat_horiz);
    } else {
        let s = f32(gid.y - half_h) / f32(half_h - 1u);
        lat = lat_horiz + s * s * (FRAC_PI_2 - lat_horiz);
    }
    let sin_lat = sin(lat);
    let cos_lat = cos(lat);

    let u = f32(gid.x) / f32(SKY_W - 1u);
    let az = TAU * u;
    let dir = vec3<f32>(cos_lat * sin(az), cos_lat * cos(az), sin_lat);

    var ray_len = 0.0;
    if below_horizon {
        let dg0 = h0 * (2.0 * ground_r + h0);
        let rmu = r0 * dir.z;
        let disc = max(rmu * rmu - dg0, 0.0);
        ray_len = dg0 / max(-rmu + sqrt(disc), 1.0e-6);
    } else {
        ray_len = ray_top_distance(ground_r, top_r, h0, dir.z);
    }

    let moon = normalize(params.moon_dir.xyz);
    let moon_irr = params.moon_irradiance.xyz;
    let has_moon = max(moon_irr.x, max(moon_irr.y, moon_irr.z)) > 0.0;

    let cos_theta = dot(dir, sun);
    let pr = phase_rayleigh(cos_theta);
    let pm = phase_cornette_shanks(cos_theta, mie_g);
    var pr_m = 0.0;
    var pm_m = 0.0;
    if has_moon {
        let cm = dot(dir, moon);
        pr_m = phase_rayleigh(cm);
        pm_m = phase_cornette_shanks(cm, mie_g);
    }

    var t_prefix = vec3<f32>(1.0);
    var radiance = vec3<f32>(0.0);

    for (var s: u32 = 0u; s < SKY_STEPS; s = s + 1u) {
        let u0 = f32(s) / f32(SKY_STEPS);
        let u1 = f32(s + 1u) / f32(SKY_STEPS);
        let t0 = ray_len * u0 * u0;
        let t1 = ray_len * u1 * u1;
        let dt = t1 - t0;
        let t = 0.5 * (t0 + t1);

        let h = altitude_along_ray(ground_r, h0, dir.z, t);
        let rt = ground_r + h;
        let p = vec3<f32>(t * dir.x, t * dir.y, r0 + t * dir.z);
        let mu_s_t = clamp(dot(p, sun) / rt, -1.0, 1.0);

        let t_sun = lookup_transmittance_sun_penumbra(tex_trans, h, mu_s_t);
        let psi = lookup_multiscatter(tex_ms, h, mu_s_t);
        let med = sample_medium(h);

        let tr = exp(-med.ext * dt);
        let sint = select(vec3<f32>(dt), (vec3<f32>(1.0) - tr) / max(med.ext, vec3<f32>(1.0e-12)), med.ext > vec3<f32>(1.0e-12));
        var source = (med.sr * pr + med.sm * pm) * t_sun + (med.sr + med.sm) * psi;
        if has_moon {
            let mu_m_t = clamp(dot(p, moon) / rt, -1.0, 1.0);
            let t_moon = lookup_transmittance_sun_penumbra(tex_trans, h, mu_m_t);
            let psi_moon = lookup_multiscatter(tex_ms, h, mu_m_t);
            let moon_src = (med.sr * pr_m + med.sm * pm_m) * t_moon + (med.sr + med.sm) * psi_moon;
            source = source + moon_irr * moon_src;
        }
        radiance = radiance + t_prefix * source * sint;
        t_prefix = t_prefix * tr;
    }

    textureStore(out_sky_view, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(radiance, 1.0));
}

// ===============================================================================================
// Pass 4: 32 x 32 x 32 Aerial-Perspective Froxel Volume (1 thread per (x, y) column)
// ===============================================================================================

@compute @workgroup_size(8, 8, 1)
fn cs_aerial(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= AP_SIDE || gid.y >= AP_SIDE {
        return;
    }
    let ground_r = params.radii.x;
    let top_r = params.radii.y;
    let h_atm = params.radii.z;
    let mie_g = params.mie_extinct.w;
    let sun = normalize(params.sun_obs.xyz);
    let h0 = clamp(params.sun_obs.w, 0.5, h_atm - 0.5);
    let r0 = ground_r + h0;
    let max_d = max(params.cam_forward.w, 1.0);
    let min_d = min(AP_MIN_DIST, max_d * 0.5);
    let log_ratio = log(max_d / min_d);

    let u = (f32(gid.x) + 0.5) / f32(AP_SIDE);
    let v = (f32(gid.y) + 0.5) / f32(AP_SIDE);
    let sx = 2.0 * u - 1.0;
    let sy = 1.0 - 2.0 * v;
    let dir = normalize(params.cam_forward.xyz + sx * params.cam_right.xyz + sy * params.cam_up.xyz);

    // Cap only at the top of the atmosphere: `cs_aerial` is sampled at actual drawn surface
    // distances (`altitude_along_ray` clamps `h >= 0` along downward-pitched views on `Patch`
    // scenes and valleys instead of truncating at the nominal smooth `R_g` sphere).
    let ray_cap = ray_top_distance(ground_r, top_r, h0, dir.z);

    let moon = normalize(params.moon_dir.xyz);
    let moon_irr = params.moon_irradiance.xyz;
    let has_moon = max(moon_irr.x, max(moon_irr.y, moon_irr.z)) > 0.0;

    let cos_theta = dot(dir, sun);
    let pr = phase_rayleigh(cos_theta);
    let pm = phase_cornette_shanks(cos_theta, mie_g);
    var pr_m = 0.0;
    var pm_m = 0.0;
    if has_moon {
        let cm = dot(dir, moon);
        pr_m = phase_rayleigh(cm);
        pm_m = phase_cornette_shanks(cm, mie_g);
    }

    var t_prefix = vec3<f32>(1.0);
    var inscatter = vec3<f32>(0.0);
    var prev_d = 0.0;

    for (var iz: u32 = 0u; iz < AP_SIDE; iz = iz + 1u) {
        let s_frac = f32(iz) / f32(AP_SIDE - 1u);
        let slice_end = min(min_d * exp(log_ratio * s_frac), ray_cap);
        if slice_end > prev_d {
            let seg = slice_end - prev_d;
            let dt = seg / f32(AP_SUBSTEPS);
            for (var sub: u32 = 0u; sub < AP_SUBSTEPS; sub = sub + 1u) {
                let t = prev_d + (f32(sub) + 0.5) * dt;
                let h = altitude_along_ray(ground_r, h0, dir.z, t);
                let rt = ground_r + h;
                let p = vec3<f32>(t * dir.x, t * dir.y, r0 + t * dir.z);
                let mu_s_t = clamp(dot(p, sun) / rt, -1.0, 1.0);

                let t_sun = lookup_transmittance_sun_penumbra(tex_trans, h, mu_s_t);
                let psi = lookup_multiscatter(tex_ms, h, mu_s_t);
                let med = sample_medium(h);

                let tr = exp(-med.ext * dt);
                let sint = select(vec3<f32>(dt), (vec3<f32>(1.0) - tr) / max(med.ext, vec3<f32>(1.0e-12)), med.ext > vec3<f32>(1.0e-12));
                var source = (med.sr * pr + med.sm * pm) * t_sun + (med.sr + med.sm) * psi;
                if has_moon {
                    let mu_m_t = clamp(dot(p, moon) / rt, -1.0, 1.0);
                    let t_moon = lookup_transmittance_sun_penumbra(tex_trans, h, mu_m_t);
                    let psi_moon = lookup_multiscatter(tex_ms, h, mu_m_t);
                    let moon_src = (med.sr * pr_m + med.sm * pm_m) * t_moon + (med.sr + med.sm) * psi_moon;
                    source = source + moon_irr * moon_src;
                }
                inscatter = inscatter + t_prefix * source * sint;
                t_prefix = t_prefix * tr;
            }
            prev_d = slice_end;
        }
        let mean_t = (t_prefix.x + t_prefix.y + t_prefix.z) / 3.0;
        textureStore(out_aerial, vec3<i32>(i32(gid.x), i32(gid.y), i32(iz)), vec4<f32>(inscatter, mean_t));
    }
}

// ===============================================================================================
// Pass 5: 128 x 64 Aerial Transmittance LUT T_rgb(log_d, dir_z)
// ===============================================================================================

@compute @workgroup_size(8, 8, 1)
fn cs_aerial_transmittance(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= AERIAL_TRANS_W || gid.y >= AERIAL_TRANS_H {
        return;
    }
    let ground_r = params.radii.x;
    let h_atm = params.radii.z;
    let h0 = clamp(params.sun_obs.w, 0.5, h_atm - 0.5);
    let r = ground_r + h0;
    let dg0 = h0 * (2.0 * ground_r + h0);

    let half_h = AERIAL_TRANS_H / 2u;
    let half_max = f32(half_h - 1u);
    var dir_z = 0.0;
    if gid.y < half_h {
        let s = 1.0 - f32(gid.y) / half_max;
        dir_z = -(s * AERIAL_TRANS_K) / (1.0 + AERIAL_TRANS_K - s);
    } else {
        let s = f32(gid.y - half_h) / half_max;
        dir_z = (s * AERIAL_TRANS_K) / (1.0 + AERIAL_TRANS_K - s);
    }

    let max_d = max(params.cam_forward.w, AERIAL_TRANS_MAX_D_FLOOR);
    let u = f32(gid.x) / f32(AERIAL_TRANS_W - 1u);
    let d = AERIAL_TRANS_MIN_D * exp2(u * log2(max_d / AERIAL_TRANS_MIN_D));
    let dt = d / f32(AERIAL_TRANS_STEPS);
    var tau = vec3<f32>(0.0);
    for (var s: u32 = 0u; s < AERIAL_TRANS_STEPS; s = s + 1u) {
        let t = (f32(s) + 0.5) * dt;
        let dg = max(0.0, dg0 + t * (2.0 * r * dir_z + t));
        let h = dg / (sqrt(ground_r * ground_r + dg) + ground_r);
        let dr = exp(-h * params.rayleigh.w);
        let dm = exp(-h * params.mie_scatter.w);
        let doz = max(0.0, 1.0 - abs(h - params.ozone.w) * params.ground.w);
        let ext = params.rayleigh.xyz * dr + params.mie_extinct.xyz * dm + params.ozone.xyz * doz;
        tau = tau + ext * dt;
    }
    textureStore(out_aerial_transmittance, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(exp(-tau), 1.0));
}
