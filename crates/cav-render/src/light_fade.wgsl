// Cavendish S21 (TASK-S21-13): short smooth blend window for intended interactive relight edits.
// Blends `prev_tex` into `curr_tex` by `fade.weights.x` in `[0, 1]` and writes `out_tex`,
// preserving `curr.a` (the current solid-cell mask). Unused when `complete = true` or once the
// fade settles, and never compiled or allocated in the data look (`0 B` VRAM).

struct FadeParams {
    // x: blend factor alpha in [0, 1]; y, z, w: unused padding.
    weights: vec4<f32>,
};

@group(0) @binding(0) var<uniform> fade: FadeParams;
@group(0) @binding(1) var prev_tex: texture_3d<f32>;
@group(0) @binding(2) var curr_tex: texture_3d<f32>;
@group(0) @binding(3) var out_tex: texture_storage_3d<rgba16float, write>;

const SIDE: u32 = 64u;
const DEPTH: u32 = 384u;

@compute @workgroup_size(4, 4, 4)
fn cs_fade(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= SIDE || gid.y >= SIDE || gid.z >= DEPTH {
        return;
    }
    let coord = vec3<i32>(i32(gid.x), i32(gid.y), i32(gid.z));
    let prev = textureLoad(prev_tex, coord, 0);
    let curr = textureLoad(curr_tex, coord, 0);
    let rgb = mix(prev.rgb, curr.rgb, fade.weights.x);
    textureStore(out_tex, coord, vec4<f32>(rgb, curr.a));
}
