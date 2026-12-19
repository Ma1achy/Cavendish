// Cavendish S21 / TASK-S21-24 & TASK-S21-40: automatic exposure by 256-bin log2 luminance
// histogram (`docs/research/bloom-and-post.md` §1.4, `docs/research/atmosphere.md` §§8.2–8.3).
//
// Three compute entry points:
//   1. `cs_luminance_clear`: zeroes the 256-bin integer histogram buffer (`4` workgroups of `64`).
//   2. `cs_luminance_histogram`: grid-stride loop over every pixel of `hdr_resolved`, accumulating
//      into workgroup-shared `atomic<u32>` bins before merging into global `hist`, so `1` and `6`
//      (or any `N >= 1`) workgroups yield the exact same histogram bits.
//   3. `cs_luminance_reduce`: single-thread reduction over `[50%, 95%]` percentile window
//      (rejecting bright emitters covering `< 5%` of the frame) or full-frame geometric mean
//      (`control == 1u`), writing `AutoExposureOutput` (`effective_ev`, `ev_scale`, `metered_ev`).

const AE_BINS: u32 = 256u;
const AE_LOG2_MIN: f32 = -20.0;
const AE_LOG2_MAX: f32 = 16.0;
const AE_LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
const AE_EV_MIN: f32 = -24.0;
const AE_EV_MAX: f32 = 24.0;

struct AutoExposureUniform {
    // [width, height, control_code (0 = 50..95% percentile, 1 = geometric mean), mode (0 = Off, 1 = Instant, 2 = Adaptive)]
    dims: vec4<u32>,
    // [manual_ev, key_target, virtual_dt_s, tau_s]
    params: vec4<f32>,
};

struct AutoExposureOutput {
    // [effective_ev, effective_ev_scale, metered_ev, total_pixels_f32]
    values: vec4<f32>,
    // [adaptive_ev_state, initialized_flag (0.0 or 1.0), 0.0, 0.0]
    state: vec4<f32>,
};

@group(0) @binding(0) var<uniform> ae: AutoExposureUniform;
@group(0) @binding(1) var hdr_resolved: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> hist: array<atomic<u32>, 256>;
@group(0) @binding(3) var<storage, read_write> out: AutoExposureOutput;

var<workgroup> local_hist: array<atomic<u32>, 256>;

fn ae_histogram_bin(luma: f32) -> u32 {
    if luma <= 0.0 {
        return 0u;
    }
    let log2_y = log2(luma);
    let t = clamp((log2_y - AE_LOG2_MIN) / (AE_LOG2_MAX - AE_LOG2_MIN), 0.0, 1.0);
    return min(u32(round(t * 255.0)), 255u);
}

fn ae_bin_log2(bin: u32) -> f32 {
    let t = f32(bin) / 255.0;
    return AE_LOG2_MIN + t * (AE_LOG2_MAX - AE_LOG2_MIN);
}

@compute @workgroup_size(64)
fn cs_luminance_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x < AE_BINS {
        atomicStore(&hist[gid.x], 0u);
    }
}

@compute @workgroup_size(64)
fn cs_luminance_histogram(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    for (var k = 0u; k < 4u; k = k + 1u) {
        atomicStore(&local_hist[lid * 4u + k], 0u);
    }
    workgroupBarrier();

    let w = max(ae.dims.x, 1u);
    let h = max(ae.dims.y, 1u);
    let total_px = w * h;
    let stride = max(nwg.x, 1u) * 64u;
    var idx = gid.x;
    while idx < total_px {
        let px = idx % w;
        let py = idx / w;
        let c = max(textureLoad(hdr_resolved, vec2<i32>(i32(px), i32(py)), 0).rgb, vec3<f32>(0.0));
        let y = dot(c, AE_LUMA);
        let b = ae_histogram_bin(y);
        atomicAdd(&local_hist[b], 1u);
        idx = idx + stride;
    }
    workgroupBarrier();

    for (var k = 0u; k < 4u; k = k + 1u) {
        let b = lid * 4u + k;
        let v = atomicLoad(&local_hist[b]);
        if v > 0u {
            atomicAdd(&hist[b], v);
        }
    }
}

@compute @workgroup_size(1)
fn cs_luminance_reduce() {
    var total_u = 0u;
    for (var b = 0u; b < AE_BINS; b = b + 1u) {
        total_u = total_u + atomicLoad(&hist[b]);
    }
    if total_u == 0u {
        let manual = clamp(ae.params.x, AE_EV_MIN, AE_EV_MAX);
        out.values = vec4<f32>(manual, exp2(manual), 0.0, 0.0);
        return;
    }
    let total = f32(total_u);
    var lo_count = 0.50 * total;
    var hi_count = 0.95 * total;
    if ae.dims.z == 1u {
        lo_count = 0.0;
        hi_count = total;
    }

    var cum = 0.0;
    var weight_sum = 0.0;
    var weighted_log2 = 0.0;
    for (var b = 0u; b < AE_BINS; b = b + 1u) {
        let count = f32(atomicLoad(&hist[b]));
        if count > 0.0 {
            let next = cum + count;
            let overlap = max(min(next, hi_count) - max(cum, lo_count), 0.0);
            if overlap > 0.0 {
                weight_sum = weight_sum + overlap;
                weighted_log2 = weighted_log2 + overlap * ae_bin_log2(b);
            }
            cum = next;
        }
    }

    var target_ev = 0.0;
    if weight_sum > 0.0 {
        let mean_log2 = weighted_log2 / weight_sum;
        let key_log2 = log2(max(ae.params.y, 1.0e-6));
        target_ev = clamp(key_log2 - mean_log2, AE_EV_MIN, AE_EV_MAX);
    }

    var auto_ev = 0.0;
    if ae.dims.w == 1u {
        auto_ev = target_ev;
        out.state = vec4<f32>(target_ev, 1.0, 0.0, 0.0);
    } else if ae.dims.w == 2u {
        if out.state.y < 0.5 {
            auto_ev = target_ev;
            out.state = vec4<f32>(target_ev, 1.0, 0.0, 0.0);
        } else {
            let alpha = 1.0 - exp(-ae.params.z / max(ae.params.w, 1.0e-5));
            let prev = out.state.x;
            auto_ev = clamp(prev + (target_ev - prev) * alpha, AE_EV_MIN, AE_EV_MAX);
            out.state = vec4<f32>(auto_ev, 1.0, 0.0, 0.0);
        }
    } else {
        out.state = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let effective_ev = clamp(auto_ev + ae.params.x, AE_EV_MIN, AE_EV_MAX);
    out.values = vec4<f32>(effective_ev, exp2(effective_ev), target_ev, total);
}
