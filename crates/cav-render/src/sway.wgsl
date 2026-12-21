// Cavendish S6 / TASK-S6-34: visual-only wind bend and sub-voxel leaf/grass/cloth/rope flutter
// (`docs/research/sway.md` §§3–4; `crates/cav-render/src/sway.rs` is its exact f32 CPU twin).
//
// Appended to `world_render.wgsl` by `world::render_source`. All displacement is a pure function of
// wrapped rest position and time (independent of face normal so shared voxel cube corners never
// tear or z-fight). `MeshOut.local` stays at rest geometry so the light volume, baked AO, sun
// shadows and voxel colour remain rest-locked with zero flicker. In the data look (`w.wind[0].x == 0`),
// this returns `(0.0, 0.0, 0.0)` bit-for-bit.

// Two rows per material (`cav_sim::materials::sway_rules`):
// row0 = [kind_tag, amplitude_m, frequency_hz, height_or_stiffness],
// row1 = [wavenumber_rad_per_m, flutter_amplitude_m, flutter_frequency_hz, fade_distance_m].
@group(0) @binding(7) var<uniform> sway_rules: array<vec4<f32>, 512>;

const SWAY_PI: f32 = 3.14159265;
const SWAY_TAU: f32 = 6.28318530;

// Unpacks the 8-bit sidecar from bits 16..23 of `QuadArena` `word.y`.
fn sway_byte_of(word_y: u32) -> u32 {
    return (word_y >> 16u) & 255u;
}

// Decodes the 3-bit `SwayKind` tag (`0..5`) from a packed sidecar byte.
fn sway_kind_of(byte: u32) -> u32 {
    return byte & 7u;
}

// Decodes the 4-bit quantised bend/flutter weight (`0..1`) from a legacy packed sidecar byte
// (bit `7` is reserved for `0x80`-tagged per-corner pin masks and is never set here).
fn sway_weight_of(byte: u32) -> f32 {
    return f32((byte >> 3u) & 15u) / 15.0;
}

// Smooth cubic-filtered triangle wave in `[-1, 1]` (`GPU Gems 3` ch. 16 style), pure function of phase turns.
fn sway_smooth_wave(turns: f32) -> f32 {
    let tri = abs(fract(turns + 0.5) * 2.0 - 1.0);
    return (tri * tri * (3.0 - 2.0 * tri)) * 2.0 - 1.0;
}

// Distance attenuation for sub-voxel leaf flutter under the `1 px` rule (`sway.md` §3, `visible.py` D1):
// reaches exact `0.0` at `dist_m >= fade_dist_m` (e.g. `72 m` for `3 cm` flutter) and is strictly
// `0.0` at all coarse LOD levels (`level > 0u`) so no LOD swap shows it.
fn sway_flutter_fade(dist_m: f32, level: u32, fade_dist_m: f32) -> f32 {
    if (level > 0u) || (fade_dist_m <= 0.0) || (dist_m >= fade_dist_m) {
        return 0.0;
    }
    return 1.0 - smoothstep(fade_dist_m * 0.65, fade_dist_m, dist_m);
}

// Optional LevelDependentSwayControl failing control (`TASK-S25-65`, `w.band.w > 0.5`):
// scales displacement by `1 + level` on coarse LOD bricks (`level > 0u`) so LOD swaps pop.
fn sway_apply_level_control(disp: vec3<f32>, level: u32) -> vec3<f32> {
    if (w.band.w > 0.5) && (level > 0u) {
        return disp * (1.0 + f32(level));
    }
    return disp;
}

// Pure rest-position + time displacement vector in metres (`world_render` twin of `sway::sway_displace`).
// All displacement depends strictly on continuous unquantised rest position `pos_rel`, `mode`
// (`SwayKind`), canonicalised `sway_rules`, and the per-corner rigid-attachment pin mask in bits
// `3..6` of `sway_byte` (when bit `7` is set) so adjacent voxels of the same `SwayKind` — even
// across material stripes or chunk boundaries — receive identical `(dx, dy, dz)` at shared
// corners with zero gaps or tearing.
fn world_sway_displace(
    pos_rel: vec3<f32>,
    material: u32,
    level: u32,
    word_y: u32,
    corner_uv: vec2<u32>,
) -> vec3<f32> {
    if w.wind[0].x < 0.5 {
        return vec3<f32>(0.0);
    }
    let sb = sway_byte_of(word_y);
    let r0 = sway_rules[2u * material];
    let r1 = sway_rules[2u * material + 1u];

    var mode = u32(r0.x + 0.5);
    var pin = 1.0;
    var legacy_packed = false;
    if sb != 0u {
        mode = sway_kind_of(sb);
        if (sb & 128u) != 0u {
            let c_idx = corner_uv.x + (2u * corner_uv.y);
            pin = f32((sb >> (3u + c_idx)) & 1u);
        } else {
            legacy_packed = true;
            pin = sway_weight_of(sb);
        }
    }
    if (mode == 0u) || (pin <= 0.0) {
        return vec3<f32>(0.0);
    }

    let t = w.wind[0].y;
    let speed = w.wind[0].z;
    let gust = w.wind[0].w;
    let d_hat = w.wind[1].xy;
    let e_v = vec2<f32>(-d_hat.y, d_hat.x);
    let p_w = pos_rel + vec3<f32>(w.wind[1].z, w.wind[1].w, w.wind[2].x);
    let pivot_z_rel = w.wind[2].y;
    let default_h = max(w.wind[2].z, 1.0);
    let along = dot(p_w.xy, d_hat);
    let cross_p = dot(p_w.xy, e_v);
    let u_norm = clamp(speed / 12.0, 0.0, 2.0);
    let dist_m = length(pos_rel - w.eye.xyz);

    if mode == 1u {
        // ---- 1. Foliage: smooth modal cantilever bend + 1 px faded sub-voxel leaf flutter ----
        let h_scale = max(select(default_h, r0.w, r0.w > 0.0), 1.0);
        let xi = clamp((pos_rel.z - pivot_z_rel) / h_scale, 0.0, 1.0);
        let modal_shape = 1.5 * xi * xi - 0.5 * xi * xi * xi;
        let gust_env = 0.65 + 0.35 * sin(along * r1.x - t * r0.z * SWAY_TAU);
        let bend_xy = d_hat * (r0.y * modal_shape * pin * gust_env * (0.25 + 0.75 * u_norm) * gust);

        var flutter = vec3<f32>(0.0);
        let fade = sway_flutter_fade(dist_m, level, r1.w);
        if (fade > 0.0) && (r1.y > 0.0) {
            let px = dot(p_w, vec3<f32>(1.73, 0.91, 1.37));
            let py = dot(p_w, vec3<f32>(0.83, 1.97, 1.13));
            let pz = dot(p_w, vec3<f32>(1.41, 1.29, 2.11));
            let f_scale = r1.y * pin * fade * (0.25 + 0.75 * u_norm) * gust;
            flutter = vec3<f32>(
                sway_smooth_wave(t * r1.z + px * 0.25),
                sway_smooth_wave(t * (r1.z * 1.13) + py * 0.25),
                sway_smooth_wave(t * (r1.z * 0.89) + pz * 0.31),
            ) * f_scale;
        }
        return sway_apply_level_control(vec3<f32>(bend_xy.x, bend_xy.y, 0.0) + flutter, level);
    }

    if mode == 2u {
        // ---- 2. Grass / tall flora: continuous meadow gust ripples + root-pinned bend ----
        let bend = select(pin, pin * pin, legacy_packed);
        let ripple = sway_smooth_wave(((along * r1.x - t * r0.z * max(speed, 0.5)) * 0.15915494) + cross_p * 0.11 + p_w.z * 0.05);
        let lean = (0.45 + 0.55 * ripple) * r0.y * u_norm * gust * bend;
        let horiz = d_hat * lean + e_v * (0.15 * lean * sway_smooth_wave(t * r1.z + cross_p * 0.7 + along * 0.23));
        let drop_z = -0.5 * dot(horiz, horiz) / max(r0.w, 0.5);
        return sway_apply_level_control(vec3<f32>(horiz.x, horiz.y, drop_z), level);
    }

    if mode == 3u {
        // ---- 3. Cloth / sails / banners: continuous world-space travelling wave + downwind billow ----
        let phase = along * r1.x + cross_p * 0.35 + p_w.z * 0.25;
        let travel = sin(phase - t * r0.z * max(speed, 1.0));
        let billow = r0.w * 0.45 * (u_norm * u_norm) * (0.75 + 0.25 * cos(phase * 0.5 - t * r0.z * 0.7));
        let edge_flutter = sin(phase * 3.5 - t * r1.z * max(speed, 1.0)) * r1.y;
        let lat = (travel * r0.y + edge_flutter) * (0.2 + 0.8 * u_norm) * gust;
        return sway_apply_level_control(vec3<f32>(
            d_hat.x * billow + e_v.x * lat,
            d_hat.y * billow + e_v.y * lat,
            0.25 * lat,
        ) * pin, level);
    }

    if mode == 4u {
        // ---- 4. Ropes / cables: continuous span wave pinned at rigid endpoints ----
        let env = select(pin, sin(SWAY_PI * pin), legacy_packed);
        let sway = sway_smooth_wave(t * r0.z + along * 0.05 + cross_p * 0.07);
        let flutter = sin(t * r1.z + along * 0.6 + cross_p * 0.6 + p_w.z * 0.4) * r1.y;
        let horiz = e_v * (sway * r0.y + flutter) * u_norm * gust + d_hat * (r0.w * 0.25 * u_norm * u_norm);
        return sway_apply_level_control(vec3<f32>(horiz.x, horiz.y, -0.15 * abs(sway) * r0.y * u_norm) * env, level);
    }

    if mode == 5u {
        // ---- 5. Hanging ropes / chains / lanterns: continuous pendulum pinned at top bracket ----
        let sway = sway_smooth_wave(t * r0.z + along * 0.05 + cross_p * 0.07);
        let flutter = sin(t * r1.z + along * 0.2 + cross_p * 0.13 + p_w.z * 0.35) * r1.y;
        let horiz = e_v * (sway * r0.y + flutter) * u_norm * gust + d_hat * (r0.w * 0.25 * u_norm * u_norm);
        return sway_apply_level_control(vec3<f32>(horiz.x, horiz.y, -0.15 * abs(sway) * r0.y * u_norm) * pin, level);
    }

    return vec3<f32>(0.0);
}
