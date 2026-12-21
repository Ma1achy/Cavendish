// Cavendish S8 / TASK-S8-03: core WebGPU fluid response dot-product & per-cell contribution pass.
//
// Group 0:
//   binding 0: FluidResponseUniform (cell_count, flags)
//   binding 1: weights (array<f32>, read-only storage)
//   binding 2: masses (array<f32>, read-only storage)
//   binding 3: contributions (array<f32>, read-write storage)
//   binding 4: partials (array<f32>, read-write storage, 1 entry per workgroup)

struct FluidResponseUniform {
    // [cell_count, num_workgroups, flags, 0]
    cfg: vec4<u32>,
    // [scale, 0, 0, 0]
    scale: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: FluidResponseUniform;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> masses: array<f32>;
@group(0) @binding(3) var<storage, read_write> contributions: array<f32>;
@group(0) @binding(4) var<storage, read_write> partials: array<f32>;

var<workgroup> scratch: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn cs_response_dot(
    @builtin(global_invocation_id) gid_vec: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>,
    @builtin(workgroup_id) wid_vec: vec3<u32>,
) {
    let gid = gid_vec.x;
    let lid = lid_vec.x;
    let wid = wid_vec.x;
    let count = params.cfg.x;
    let flags = params.cfg.z;
    let omit_bit = flags & 1u;
    let sign_bit = flags & 2u;
    let abs_bit = flags & 4u;
    let omit_geom = omit_bit != 0u;
    let wrong_sign = sign_bit != 0u;
    let abs_only = abs_bit != 0u;

    var contrib = 0.0;
    if gid < count {
        let base_w = select(weights[gid], 1.0, omit_geom);
        let eff_w = select(base_w, -base_w, wrong_sign);
        let raw_c = eff_w * masses[gid] * params.scale.x;
        contrib = select(raw_c, abs(raw_c), abs_only);
        contributions[gid] = contrib;
    }
    scratch[lid] = contrib;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if stride == 0u {
            break;
        }
        if lid < stride {
            scratch[lid] = scratch[lid] + scratch[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        partials[wid] = scratch[0];
    }
}
