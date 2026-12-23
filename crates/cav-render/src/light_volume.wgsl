// Cavendish S21 (TASK-S21-10): the light volume's compute pass. One thread a cell: the ambient cube
// (the irradiance on each of the six axis faces, linear RGB) of every emitting face of the world at
// the cell's centre, by the emitter tree's cut. The CPU twin is `cav_sim::world::light::flat`
// (`FlatLight::ambient_cube`, the same functions in f32, held to the reference by
// `flat_tests.rs`); read its module documentation for the layout of `nodes` and `faces`.
//
// A cell's value is a function of the world and the cell's index alone: no camera, no frame, no
// history (the one exception, `tests.y == 2`, is a planted fault for a control).
//
// Shadows (TASK-S21-11, `fill.shadow.x == 1`): a ray from the cell's centre to the air in front of
// each face the cut evaluates, through the level's window of occupancy bits (`occ`), by an integer
// march that is `cav_sim::world::light::shadow::BlockGrid::cast` transliterated; a node the cut
// would use whole is asked four rays a lobe and used, dropped or split by the answers
// (`FlatLight::cut`, the twin). A cell's value stays a function of the world and the cell alone.

// One fill: a box of cells of one level.
// One box of cells of the level.
struct FillBox {
    // xyz: the box's first cell (absolute index at the level).
    lo: vec4<i32>,
    // xyz: its size in cells; w: the first workgroup of the dispatch that is in it (a box has
    // ceil(cells / 64) of them, in order).
    size: vec4<u32>,
};

struct Fill {
    // x: the level, 0 to 2; y: how many boxes; z: the workgroups of the dispatch in all;
    // w: the level's voxel shift (`2u << shift` voxels per cell).
    head: vec4<u32>,
    // x: the finest cell's side, metres; y: the gate's epsilon.
    scene: vec4<f32>,
    // xyz: metres added to every cell's point (for the control of a volume not snapped to the world).
    shift: vec4<f32>,
    // x: the most nodes a cut may use before epsilon is doubled; y: a planted fault for the
    // controls (0 none, 1 wrong cosine, 2 dither, 3 typical-error fit, 4 camera-history cut,
    // 5 drop nodes past max_nodes); z: the frame.
    caps: vec4<u32>,
    // For each colour: x the first root's node index, y how many roots.
    roots: array<vec4<u32>, 3>,
    // x: 1 when shadows are cast; y: rays a lobe in the adaptive rule (4; 1 is a control);
    // z: 1 when `fast_partial_vis` is enabled (`AutoLightVolume` fast path); w: max ray length.
    shadow: vec4<u32>,
    // xyz: previous camera eye (metres from grid origin) when `w > 0.5` (`caps.y == 4u` control).
    history_eye: vec4<f32>,
    // The boxes of one level to fill, all in one dispatch (a dispatch of a box each costs a
    // dispatch's latency each, however few its cells).
    boxes: array<FillBox, 64>,
};

@group(0) @binding(0) var<uniform> fill: Fill;
// The nodes, 16 rows of four words each (`NODE_VECS`); floats are bits.
@group(0) @binding(1) var<storage, read> nodes: array<vec4<u32>>;
// The faces, two rows each: cell (i32) and lobe, then the radiance.
@group(0) @binding(2) var<storage, read> faces: array<vec4<u32>>;
// A bit for each cell of the level's 64³ (toroidal): set where the cell is solid.
@group(0) @binding(3) var<storage, read> solid: array<u32>;
@group(0) @binding(4) var out: texture_storage_3d<rgba16float, write>;
// The level's window of occupancy bits: 256 blocks a side, toroidal, one bit a block, x fastest
// (`shadow::BlockGrid::words`).
@group(0) @binding(5) var<storage, read> occ: array<u32>;
// What the rays cost, summed over a fill: rays, blocks visited, rays clipped at the range, cells.
@group(0) @binding(6) var<storage, read_write> stats: array<atomic<u32>, 4>;

const SIDE: i32 = 64;
const DIRECT: u32 = 4u;
const FAR_CELLS: f32 = 8.0;
const STACK: u32 = 128u;
const PI: f32 = 3.14159265358979;
// The most any channel may hold in an rgba16float (65504), kept clear of it.
const HALF_MAX: f32 = 60000.0;

const W_S2: u32 = 32u;
const W_TOTAL: u32 = 33u;
const W_FACE: u32 = 34u;
const W_LO: u32 = 36u;
const W_HI: u32 = 40u;
const W_COUNTS: u32 = 44u;
const W_SIDE: u32 = 51u;
const W_LEVEL: u32 = 52u;
const W_FLAGS: u32 = 53u;
const FLAG_UNLOADED_NODE: u32 = 1u;
const FLAG_MIXED_UNLOADED: u32 = 2u;

const NONE: u32 = 0xffffffffu;
const WINDOW_MASK: i32 = 255;
const MACRO_OFFSET_WORDS: u32 = 524288u;
const RANGE: i32 = 63;
const MAX_MARCH: u32 = 512u;
// The most nodes a cut may pop (a tree is finite, so this only guards a corrupt one: a test checks
// that no test scene comes near it).
const MAX_VISITS: u32 = 65536u;

var<private> acc: array<f32, 6>;
var<private> stack: array<u32, 128>;
// The cell being filled: its centre in half-voxels, its level, whether rays are cast, and how
// many rays a lobe.
var<private> cur_ph: vec3<i32>;
var<private> cur_level: u32;
var<private> shadows_on: bool;
var<private> strata: u32;
// This thread's ray counters, added to `stats` once at the end.
var<private> n_rays: u32;
var<private> n_steps: u32;
var<private> n_clipped: u32;
// Direct-mapped 16-entry packed shadow-ray cache (used only in `fast_partial_vis` mode so
// R/G/B trees sharing identical emitter faces march each shadow ray once instead of 3x).
// Entry bits: 0..9 = dx+512, 10..19 = dy+512, 20..29 = dz+512, 30 = valid (1), 31 = clear (1/0).
var<private> ray_cache: array<u32, 16>;

fn word(g: u32, w: u32) -> u32 {
    return nodes[g * 16u + w / 4u][w % 4u];
}

fn wordf(g: u32, w: u32) -> f32 {
    return bitcast<f32>(word(g, w));
}

fn vec3_at(g: u32, w: u32) -> vec3<f32> {
    return vec3<f32>(wordf(g, w), wordf(g, w + 1u), wordf(g, w + 2u));
}

// The receiver normal of face `i` (as `Lobe::FACES`: +x, −x, +y, −y, +z, −z); the planted fault
// of the controls turns +x by 30° towards +y.
fn receiver(i: u32) -> vec3<f32> {
    if fill.caps.y == 1u && i == 0u {
        return vec3<f32>(0.8660254, 0.5, 0.0);
    }
    return lobe_normal(i);
}

// The outward normal of lobe `i` (0 to 5); zero for the isotropic lobe.
fn lobe_normal(i: u32) -> vec3<f32> {
    var n = vec3<f32>(0.0);
    if i < 6u {
        n[i / 2u] = select(-1.0, 1.0, i % 2u == 0u);
    }
    return n;
}

// atan(x) for x >= 0: three halvings, then the series to t^9.
fn atan_portable(x: f32) -> f32 {
    let flip = x > 1.0;
    var t = select(x, 1.0 / x, flip);
    for (var k = 0; k < 3; k++) {
        t = t / (1.0 + sqrt(1.0 + t * t));
    }
    let z = -(t * t);
    let s = t * (1.0 + z * (1.0 / 3.0 + z * (1.0 / 5.0 + z * (1.0 / 7.0 + z * (1.0 / 9.0)))));
    let r = 8.0 * s;
    return select(r, 0.5 * PI - r, flip);
}

// atan2(y, x) for y >= 0, in [0, pi].
fn atan2_nonneg(y: f32, x: f32) -> f32 {
    if x > 0.0 {
        return atan_portable(y / x);
    }
    if x < 0.0 {
        return PI - atan_portable(y / -x);
    }
    return select(0.0, 0.5 * PI, y > 0.0);
}

fn lambert_point(p: vec3<f32>, n: vec3<f32>, x: vec3<f32>, nf: vec3<f32>, weight: f32) -> f32 {
    let u = p - x;
    let r2 = dot(u, u);
    let a = dot(nf, u);
    let b = -dot(n, u);
    if r2 == 0.0 || a <= 0.0 || b <= 0.0 {
        return 0.0;
    }
    return weight * a * b / (r2 * r2);
}

fn isotropic_point(p: vec3<f32>, n: vec3<f32>, x: vec3<f32>, weight: f32) -> f32 {
    let u = p - x;
    let r2 = dot(u, u);
    let b = -dot(n, u);
    if r2 == 0.0 || b <= 0.0 {
        return 0.0;
    }
    return 0.25 * weight * b / (r2 * sqrt(r2));
}

struct Quad {
    c: array<vec3<f32>, 4>,
};

// The corners of face `lobe` of the cube at `centre`, counter-clockwise seen from outside.
fn face_corners(centre: vec3<f32>, side: f32, lobe: u32) -> Quad {
    let axis = lobe / 2u;
    let positive = lobe % 2u == 0u;
    let b = (axis + 1u) % 3u;
    let c = (axis + 2u) % 3u;
    let hh = 0.5 * side;
    var at = centre;
    at[axis] = at[axis] + select(-hh, hh, positive);
    var q: Quad;
    // Counter-clockwise about +axis (b × c = +axis): (-,-), (+,-), (+,+), (-,+).
    var v = at;
    v[b] = at[b] - hh;
    v[c] = at[c] - hh;
    q.c[0] = v;
    v[b] = at[b] + hh;
    q.c[1] = v;
    v[c] = at[c] + hh;
    q.c[2] = v;
    v[b] = at[b] - hh;
    q.c[3] = v;
    if !positive {
        // The other way round: corners 1 and 3 swap.
        let t = q.c[1];
        q.c[1] = q.c[3];
        q.c[3] = t;
    }
    return q;
}

fn straddles(p: vec3<f32>, n: vec3<f32>, q: Quad) -> bool {
    var above = false;
    var below = false;
    for (var i = 0u; i < 4u; i++) {
        let h = dot(n, q.c[i] - p);
        above = above || h > 0.0;
        below = below || h < 0.0;
    }
    return above && below;
}

// Lambert's formula for the quad as the receiver (p, n) sees it above its horizon.
fn exact_rectangle(p: vec3<f32>, n: vec3<f32>, q: Quad) -> f32 {
    var poly: array<vec3<f32>, 8>;
    var len = 0u;
    for (var i = 0u; i < 4u; i++) {
        let a = q.c[i] - p;
        let b = q.c[(i + 1u) % 4u] - p;
        let da = dot(n, a);
        let db = dot(n, b);
        if da >= 0.0 {
            poly[len] = a;
            len = len + 1u;
        }
        if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
            let t = da / (da - db);
            poly[len] = a + t * (b - a);
            len = len + 1u;
        }
    }
    if len < 3u {
        return 0.0;
    }
    var sum = 0.0;
    for (var i = 0u; i < len; i++) {
        let a = poly[i];
        let b = poly[(i + 1u) % len];
        let la = sqrt(dot(a, a));
        let lb = sqrt(dot(b, b));
        if la == 0.0 || lb == 0.0 {
            continue;
        }
        let g = cross(a, b);
        let s = sqrt(dot(g, g));
        if s == 0.0 {
            continue;
        }
        let m = la * lb;
        let sn = s / m;
        let cs = dot(a, b) / m;
        sum = sum + atan2_nonneg(sn, cs) / sn * dot(n, g / m);
    }
    return -0.5 * sum;
}

// One face of the cube at `centre` (side `side`) at p, normal n, per unit radiance: exact below
// four sides, 2 x 2 points to eight, one point beyond, exact where the horizon cuts the face. `r2`
// is the squared distance from p to the cube's centre.
fn face_irradiance(p: vec3<f32>, n: vec3<f32>, centre: vec3<f32>, side: f32, lobe: u32, r2: f32) -> f32 {
    let nf = lobe_normal(lobe);
    let hh = 0.5 * side;
    let at = centre + hh * nf;
    if dot(nf, p - at) <= 0.0 {
        return 0.0;
    }
    let q = face_corners(centre, side, lobe);
    if r2 < 16.0 * side * side || straddles(p, n, q) {
        return exact_rectangle(p, n, q);
    }
    if r2 > 64.0 * side * side {
        return lambert_point(p, n, at, nf, side * side);
    }
    let axis = lobe / 2u;
    let b = (axis + 1u) % 3u;
    let c = (axis + 2u) % 3u;
    let step = 0.5 * side;
    var sum = 0.0;
    for (var i = 0u; i < 2u; i++) {
        for (var j = 0u; j < 2u; j++) {
            var x = at;
            x[b] = x[b] + (f32(i) + 0.5) * step - hh;
            x[c] = x[c] + (f32(j) + 0.5) * step - hh;
            sum = sum + lambert_point(p, n, x, nf, step * step);
        }
    }
    return sum;
}

// Whether block `idx` (any sign: the window is a toroid) of the level's window is set.
fn occ_get(idx: vec3<i32>) -> bool {
    let m = idx & vec3<i32>(WINDOW_MASK);
    let bit = u32(m.x + 256 * (m.y + 256 * m.z));
    return ((occ[bit / 32u] >> (bit % 32u)) & 1u) == 1u;
}

// Whether the 4³ macro-block containing `idx` has any solid block in the level's window.
fn macro_get(idx: vec3<i32>) -> bool {
    let mm = (idx & vec3<i32>(WINDOW_MASK)) >> vec3<u32>(2u);
    let bit = u32(mm.x + 64 * (mm.y + 64 * mm.z));
    return ((occ[MACRO_OFFSET_WORDS + bit / 32u] >> (bit % 32u)) & 1u) == 1u;
}

// Whether the way from `o` to `goal` (half-voxels) is clear of the level's blocks: Amanatides
// and Woo's march with the crossing times kept as fractions n / den of integers, so that ties
// are decided and the answer is the same bits on every target (`BlockGrid::cast`, line for
// line). A block is met when the ray is inside it for a positive length; the target's own block is
// not tested; a crossing farther than RANGE blocks ends the ray, clear and counted as clipped.
fn shadow_ray(o: vec3<i32>, goal: vec3<i32>, level: u32) -> bool {
    let s = level + 1u;
    let b = 1 << s;
    let range = RANGE * b;
    let d = goal - o;
    n_rays = n_rays + 1u;
    if any(abs(d) > vec3<i32>(i32(fill.shadow.w))) {
        n_clipped = n_clipped + 1u;
        return true;
    }
    let tb = goal >> vec3<u32>(s);
    var idx = vec3<i32>(0);
    var n = vec3<i32>(0);
    var den = vec3<i32>(1);
    var dir = vec3<i32>(0);
    for (var a = 0; a < 3; a++) {
        if d[a] > 0 {
            idx[a] = o[a] >> s;
            n[a] = (idx[a] + 1) * b - o[a];
            den[a] = d[a];
            dir[a] = 1;
        } else if d[a] < 0 {
            idx[a] = (o[a] - 1) >> s;
            n[a] = o[a] - idx[a] * b;
            den[a] = -d[a];
            dir[a] = -1;
        } else {
            idx[a] = o[a] >> s;
        }
    }
    for (var it = 0u; it < MAX_MARCH; it++) {
        n_steps = n_steps + 1u;
        if !macro_get(idx) {
            var nx = vec3<i32>(0);
            var e = 3;
            for (var a = 0; a < 3; a++) {
                if dir[a] != 0 {
                    let loc = idx[a] & 3;
                    let ms = select(loc + 1, 4 - loc, dir[a] > 0);
                    nx[a] = n[a] + (ms - 1) * b;
                    if e == 3 || nx[a] * den[e] < nx[e] * den[a] {
                        e = a;
                    }
                }
            }
            if e != 3 {
                let ne = nx[e];
                let de = den[e];
                if ne < de && ne <= range {
                    let b_de = b * de;
                    var k = vec3<i32>(0);
                    var ok_range = true;
                    for (var a = 0; a < 3; a++) {
                        if dir[a] != 0 {
                            let rhs = ne * den[a];
                            let lhs = n[a] * de;
                            if lhs <= rhs {
                                let steps_a = 1 + (rhs - lhs) / b_de;
                                k[a] = steps_a;
                                if n[a] + (steps_a - 1) * b > range {
                                    ok_range = false;
                                }
                            }
                        }
                    }
                    if ok_range {
                        idx = idx + dir * k;
                        n = n + k * b;
                        continue;
                    }
                }
            }
        }
        if any(idx != tb) && occ_get(idx) {
            return false;
        }
        // The next crossing: the least n / den of the axes that move.
        var f = 3;
        for (var a = 0; a < 3; a++) {
            if dir[a] != 0 && (f == 3 || n[a] * den[f] < n[f] * den[a]) {
                f = a;
            }
        }
        if f == 3 {
            return true;
        }
        let nf = n[f];
        let df = den[f];
        // t >= 1: the target is reached before another block is met.
        if nf >= df {
            return true;
        }
        if nf > range {
            n_clipped = n_clipped + 1u;
            return true;
        }
        // Every axis that crosses at this time steps (decided on the values before any moves).
        var tied = vec3<bool>(false);
        for (var a = 0; a < 3; a++) {
            tied[a] = dir[a] != 0 && n[a] * df == nf * den[a];
        }
        for (var a = 0; a < 3; a++) {
            if tied[a] {
                idx[a] = idx[a] + dir[a];
                n[a] = n[a] + b;
            }
        }
    }
    n_clipped = n_clipped + 1u;
    return true;
}

// Whether the cell sees face `face` of the list: a ray to the air in front of it (the cell itself
// for a volume cell).
fn clear_face(face: u32) -> bool {
    let a = faces[face * 2u];
    var front = vec3<i32>(bitcast<i32>(a.x), bitcast<i32>(a.y), bitcast<i32>(a.z));
    if a.w != 6u {
        front = front + vec3<i32>(lobe_normal(a.w));
    }
    if fill.shadow.z == 1u {
        let delta = front - (cur_ph >> vec3<u32>(1u));
        if all(delta >= vec3<i32>(-512)) && all(delta < vec3<i32>(512)) {
            let tag = (u32(delta.x + 512) | (u32(delta.y + 512) << 10u) | (u32(delta.z + 512) << 20u)) | 0x40000000u;
            let hx = bitcast<u32>(delta.x) * 73856093u;
            let hy = bitcast<u32>(delta.y) * 19349663u;
            let hz = bitcast<u32>(delta.z) * 83492791u;
            let slot = ((hx ^ hy) ^ hz) & 15u;
            let entry = ray_cache[slot];
            if (entry & 0x7fffffffu) == tag {
                return (entry >> 31u) != 0u;
            }
            let clear = shadow_ray(cur_ph, front * 2 + vec3<i32>(1), cur_level);
            ray_cache[slot] = tag | (u32(clear) << 31u);
            return clear;
        }
    }
    return shadow_ray(cur_ph, front * 2 + vec3<i32>(1), cur_level);
}

// The index (into `faces`) of the k-th face, in the cut's walk order, of lobe `lobe` below group
// `start`, or NONE: descends by the children's counts (`FlatLight::nth_face`).
fn nth_face(start: u32, lobe: u32, k0: u32) -> u32 {
    var g = start;
    var k = k0;
    let has_unloaded = (fill.caps.w & 1u) != 0u;
    for (var depth = 0u; depth < 64u; depth++) {
        let total = word(g, W_TOTAL);
        var is_leaf = total <= DIRECT;
        if has_unloaded && is_leaf {
            is_leaf = (word(g, W_FLAGS) & FLAG_MIXED_UNLOADED) == 0u;
        }
        if is_leaf {
            let f0 = word(g, W_FACE);
            var seen = 0u;
            for (var f = f0; f < f0 + total; f++) {
                if faces[f * 2u].w == lobe {
                    if seen == k {
                        return f;
                    }
                    seen = seen + 1u;
                }
            }
            return NONE;
        }
        let first = word(g, W_LO + 3u);
        let count = word(g, W_HI + 3u);
        var next = NONE;
        for (var c = 0u; c < count; c++) {
            let here = word(first + c, W_COUNTS + lobe);
            if k < here {
                next = first + c;
                break;
            }
            k = k - here;
        }
        if next == NONE {
            return NONE;
        }
        g = next;
    }
    return NONE;
}

// One face (or volume cell) of a leaf group at p, added to `acc` (when its ray is clear, if
// shadows are on).
fn add_leaf(face: u32, p: vec3<f32>, pitch: f32) {
    let a = faces[face * 2u];
    let radiance = bitcast<f32>(faces[face * 2u + 1u].x);
    let cell = vec3<i32>(bitcast<i32>(a.x), bitcast<i32>(a.y), bitcast<i32>(a.z));
    let lobe = a.w;
    let centre = (vec3<f32>(cell) + vec3<f32>(0.5)) * pitch;
    let nf = lobe_normal(lobe);
    if lobe != 6u {
        let at = centre + 0.5 * pitch * nf;
        if dot(nf, p - at) <= 0.0 {
            return;
        }
    }
    let u = p - centre;
    let r2 = dot(u, u);
    var e: array<f32, 6>;
    var any_light = false;
    for (var i = 0u; i < 6u; i++) {
        let n = receiver(i);
        if lobe == 6u {
            e[i] = isotropic_point(p, n, centre, 6.0 * pitch * pitch) * (radiance / 6.0);
        } else {
            e[i] = face_irradiance(p, n, centre, pitch, lobe, r2) * radiance;
        }
        any_light = any_light || e[i] != 0.0;
    }
    if !any_light || (shadows_on && !clear_face(face)) {
        return;
    }
    for (var i = 0u; i < 6u; i++) {
        acc[i] = acc[i] + e[i];
    }
}

// Whether group g may stand for its faces at p (ph: the same point in half-voxels).
fn usable(g: u32, p: vec3<f32>, ph: vec3<i32>, pitch: f32, eps: f32) -> bool {
    let x = vec3_at(g, 0u);
    let u = p - x;
    let d = sqrt(dot(u, u));
    let reach = wordf(g, 3u);
    if d - reach <= FAR_CELLS * pitch {
        return false;
    }
    for (var a = 0u; a < 3u; a++) {
        let lo = bitcast<i32>(word(g, W_LO + a));
        let hi = bitcast<i32>(word(g, W_HI + a));
        if lo < ph[a] && ph[a] < hi {
            return false;
        }
    }
    if fill.caps.y >= 3u {
        if fill.caps.y == 3u {
            let side = wordf(g, W_SIDE);
            return d > 0.0 && 0.1 * (side / d) * (side / d) <= eps;
        }
        if fill.caps.y == 4u && fill.history_eye.w > 0.5 {
            let hu = fill.history_eye.xyz - x;
            let hd = sqrt(dot(hu, hu));
            let gate_d = max(d, hd);
            let gap = gate_d - reach;
            let s2 = wordf(g, W_S2);
            return 3.0 * s2 * gate_d * gate_d <= eps * (gap * gap) * (gap * gap);
        }
    }
    let gap = d - reach;
    let s2 = wordf(g, W_S2);
    return 3.0 * s2 * d * d <= eps * (gap * gap) * (gap * gap);
}

// The node's analytic light at p (its lobes at their centroids), scaled by `vis`, added to `acc`.
fn add_node(g: u32, p: vec3<f32>, vis: f32) {
    for (var i = 0u; i < 6u; i++) {
        let n = receiver(i);
        var e = 0.0;
        for (var l = 0u; l < 6u; l++) {
            let w = wordf(g, 4u + 4u * l + 3u);
            if w != 0.0 {
                e = e + lambert_point(p, n, vec3_at(g, 4u + 4u * l), lobe_normal(l), w);
            }
        }
        let w6 = wordf(g, 4u + 4u * 6u + 3u);
        if w6 != 0.0 {
            e = e + isotropic_point(p, n, vec3_at(g, 4u + 4u * 6u), w6);
        }
        acc[i] = acc[i] + e * vis;
    }
}

// Evaluates a single root subtree `root` at `p` with the cut at `eps`, accumulating into `acc`.
// Returns the number of groups used. Pushing one root at a time prevents `stack` overflow even
// when a large world has more than `STACK` (128) top-level emitter roots.
fn cut_root(root: u32, p: vec3<f32>, ph: vec3<i32>, pitch: f32, eps: f32, cap_rem: u32) -> u32 {
    var used = 0u;
    var sp = 1u;
    stack[0] = root;
    let has_unloaded = (fill.caps.w & 1u) != 0u;
    let drop_cap = fill.caps.y == 5u;
    var cap_hit = false;
    for (var visit = 0u; visit < MAX_VISITS; visit++) {
        if sp == 0u || cap_hit {
            break;
        }
        sp = sp - 1u;
        let g = stack[sp];
        var pure_unloaded = false;
        var mixed_unloaded = false;
        if has_unloaded {
            let flags = word(g, W_FLAGS);
            pure_unloaded = (flags & FLAG_UNLOADED_NODE) != 0u;
            mixed_unloaded = (flags & FLAG_MIXED_UNLOADED) != 0u;
        }
        var first_child = 0u;
        var child_count = 0u;
        if !pure_unloaded {
            let total = word(g, W_TOTAL);
            if total == 0u {
                continue;
            }
            if !mixed_unloaded && total <= DIRECT {
                let f0 = word(g, W_FACE);
                for (var f = f0; f < f0 + total; f++) {
                    add_leaf(f, p, pitch);
                }
                continue;
            }
            first_child = word(g, W_LO + 3u);
            child_count = word(g, W_HI + 3u);
            if !usable(g, p, ph, pitch, eps) {
                for (var k = 0u; k < child_count; k++) {
                    if sp < STACK {
                        stack[sp] = first_child + k;
                        sp = sp + 1u;
                    }
                }
                continue;
            }
        }
        // The lobes that face the point, judged from the centroid (a bit a lobe; the isotropic
        // lobe, 6, always).
        let x = vec3_at(g, 0u);
        var mask = 64u;
        var facing = select(word(g, W_COUNTS + 6u), 0u, pure_unloaded);
        for (var l = 0u; l < 6u; l++) {
            if dot(lobe_normal(l), p - x) > 0.0 {
                mask = mask | (1u << l);
                if !pure_unloaded {
                    facing = facing + word(g, W_COUNTS + l);
                }
            }
        }
        if !pure_unloaded && !mixed_unloaded && facing == 0u {
            continue;
        }
        if pure_unloaded || mixed_unloaded {
            var has_facing_flux = wordf(g, 4u + 4u * 6u + 3u) > 0.0;
            for (var l = 0u; l < 6u; l++) {
                if ((mask >> l) & 1u) != 0u && wordf(g, 4u + 4u * l + 3u) > 0.0 {
                    has_facing_flux = true;
                    break;
                }
            }
            if !has_facing_flux {
                continue;
            }
        }
        var lit = 0u;
        var asked = 0u;
        if !shadows_on {
            lit = 1u;
            asked = 1u;
        } else if !pure_unloaded {
            if mixed_unloaded {
                var missing_loaded = facing <= DIRECT;
                if !missing_loaded {
                    for (var l = 0u; l < 7u; l++) {
                        if ((mask >> l) & 1u) != 0u && wordf(g, 4u + 4u * l + 3u) > 0.0 && word(g, W_COUNTS + l) == 0u {
                            missing_loaded = true;
                            break;
                        }
                    }
                }
                if missing_loaded {
                    for (var k = 0u; k < child_count; k++) {
                        if sp < STACK {
                            stack[sp] = first_child + k;
                            sp = sp + 1u;
                        }
                    }
                    continue;
                }
            }
            if facing <= DIRECT {
                // Few faces: each by its own ray.
                for (var l = 0u; l < 7u; l++) {
                    if ((mask >> l) & 1u) == 0u {
                        continue;
                    }
                    let n = word(g, W_COUNTS + l);
                    for (var k = 0u; k < n; k++) {
                        let f = nth_face(g, l, k);
                        if f != NONE {
                            add_leaf(f, p, pitch);
                        }
                    }
                }
                continue;
            }
        }
        if shadows_on {
            if !pure_unloaded && fill.shadow.z == 1u {
                for (var l = 0u; l < 7u; l++) {
                    let n = word(g, W_COUNTS + l);
                    if ((mask >> l) & 1u) == 0u || n == 0u {
                        continue;
                    }
                    let f = nth_face(g, l, (n - 1u) / 2u);
                    if f != NONE && clear_face(f) {
                        lit = lit + 1u;
                    }
                    asked = asked + 1u;
                    break;
                }
            } else {
                for (var l = 0u; l < 7u; l++) {
                    if ((mask >> l) & 1u) == 0u {
                        continue;
                    }
                    var n = 0u;
                    if pure_unloaded {
                        if wordf(g, 4u + 4u * l + 3u) <= 0.0 {
                            continue;
                        }
                    } else {
                        n = word(g, W_COUNTS + l);
                        if n == 0u {
                            continue;
                        }
                    }
                    let rays = select(strata, 1u, pure_unloaded);
                    for (var j = 0u; j < rays; j++) {
                        var ok = false;
                        var th = vec3<i32>(0);
                        if pure_unloaded {
                            let pos = vec3_at(g, 4u + 4u * l);
                            let goal = select(pos, pos + lobe_normal(l) * (0.5 * pitch), l != 6u);
                            th = vec3<i32>(round(goal / (0.5 * pitch)));
                            ok = true;
                        } else {
                            var k = (n - 1u) / 2u;
                            if strata > 1u {
                                k = j * (n - 1u) / (strata - 1u);
                            }
                            let f = nth_face(g, l, k);
                            if f != NONE {
                                let a = faces[f * 2u];
                                var front = vec3<i32>(bitcast<i32>(a.x), bitcast<i32>(a.y), bitcast<i32>(a.z));
                                if a.w != 6u {
                                    front = front + vec3<i32>(lobe_normal(a.w));
                                }
                                th = front * 2 + vec3<i32>(1);
                                ok = true;
                            }
                        }
                        if ok && shadow_ray(cur_ph, th, cur_level) {
                            lit = lit + 1u;
                        }
                        asked = asked + 1u;
                    }
                }
            }
        }
        if lit > 0u {
            if lit == asked || pure_unloaded || fill.shadow.z == 1u {
                used = used + 1u;
                add_node(g, p, select(f32(lit) / f32(asked), 1.0, lit == asked));
                if drop_cap && used >= cap_rem {
                    cap_hit = true;
                }
            } else {
                for (var k = 0u; k < child_count; k++) {
                    if sp < STACK {
                        stack[sp] = first_child + k;
                        sp = sp + 1u;
                    }
                }
            }
        }
    }
    return used;
}

// One colour's light at p with the cut at `eps`, into `acc`; returns the groups it used.
fn cut(colour: u32, p: vec3<f32>, ph: vec3<i32>, pitch: f32, eps: f32) -> u32 {
    for (var i = 0u; i < 6u; i++) {
        acc[i] = 0.0;
    }
    var used = 0u;
    let first = fill.roots[colour].x;
    let count = fill.roots[colour].y;
    for (var r = 0u; r < count; r++) {
        if fill.caps.y == 5u && used >= fill.caps.x {
            break;
        }
        let rem = select(0xffffffffu, fill.caps.x - used, fill.caps.y == 5u);
        used = used + cut_root(first + r, p, ph, pitch, eps, rem);
    }
    return used;
}

// A number in [0, 1) from v (PCG's output step), for the planted dither only.
fn hash_unit(v: u32) -> f32 {
    var x = v * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return f32(x >> 8u) / 16777216.0;
}

// Workgroups in a row of the dispatch (it is a grid of rows of this many).
const WG_ROW: u32 = 4096u;
const MAX_BOXES: u32 = 64u;

@compute @workgroup_size(64)
fn cs_fill(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let wg = wid.x + wid.y * WG_ROW;
    if wg >= fill.head.z {
        return;
    }
    // The box this workgroup is in: the last whose first workgroup is at most this one.
    var b = 0u;
    for (var i = 1u; i < MAX_BOXES && i < fill.head.y; i++) {
        if fill.boxes[i].size.w <= wg {
            b = i;
        }
    }
    let bx = fill.boxes[b];
    let local = (wg - bx.size.w) * 64u + lid;
    if local >= bx.size.x * bx.size.y * bx.size.z {
        return;
    }
    let gid = vec3<u32>(local % bx.size.x, (local / bx.size.x) % bx.size.y, local / (bx.size.x * bx.size.y));
    let level_shift = fill.head.w;
    let cell = bx.lo.xyz + vec3<i32>(gid);
    // The cell's side in voxels, and its centre in half-voxels: (2 i + 1) · side.
    let side = i32(2u << level_shift);
    let ph = (cell * 2 + vec3<i32>(1)) * side;
    let pitch = fill.scene.x;
    var p = vec3<f32>(ph) * (0.5 * pitch) + fill.shift.xyz;
    if fill.caps.y == 2u {
        // The planted per-frame dither: a different point each frame.
        let seed = fill.caps.z * 7919u + u32(cell.x) * 31u + u32(cell.y) * 131u + u32(cell.z) * 1031u;
        p = p + (vec3<f32>(hash_unit(seed), hash_unit(seed + 1u), hash_unit(seed + 2u)) - vec3<f32>(0.5)) * f32(side) * pitch;
    }
    cur_ph = ph;
    cur_level = level_shift;
    shadows_on = fill.shadow.x == 1u;
    strata = max(fill.shadow.y, 1u);
    let t = cell & vec3<i32>(SIDE - 1);
    let bit = u32(t.x + SIDE * (t.y + SIDE * t.z));
    let is_solid = (solid[bit / 32u] >> (bit % 32u)) & 1u;
    if fill.shadow.z == 1u && shadows_on && is_solid == 1u {
        for (var f = 0u; f < 6u; f++) {
            textureStore(out, vec3<i32>(t.x, t.y, i32(f) * SIDE + t.z), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        }
        return;
    }
    var rgb: array<vec3<f32>, 6>;
    for (var f = 0u; f < 6u; f++) {
        rgb[f] = vec3<f32>(0.0);
    }
    if fill.shadow.z == 1u {
        for (var i = 0u; i < 16u; i++) {
            ray_cache[i] = 0u;
        }
    }
    if fill.shadow.z == 1u && shadows_on && fill.roots[0].y == fill.roots[1].y && fill.roots[0].y == fill.roots[2].y {
        // Interleave R, G, B per emitter root so the 16-entry shadow-ray cache shares
        // visibility across all 3 colour channels (~3x fewer shadow rays on warm/RGB emitters),
        // and enforces `max_nodes` (`fill.caps.x`) with `eps *= 2.0` retries.
        let count = fill.roots[0].y;
        var eps = fill.scene.y;
        for (var t_iter = 0u; t_iter < 65u; t_iter++) {
            for (var f = 0u; f < 6u; f++) {
                rgb[f] = vec3<f32>(0.0);
            }
            var used = vec3<u32>(0u);
            for (var r = 0u; r < count; r++) {
                for (var c = 0u; c < 3u; c++) {
                    if fill.caps.y == 5u && used[c] >= fill.caps.x {
                        continue;
                    }
                    for (var f = 0u; f < 6u; f++) {
                        acc[f] = 0.0;
                    }
                    let rem = select(0xffffffffu, fill.caps.x - used[c], fill.caps.y == 5u);
                    used[c] = used[c] + cut_root(fill.roots[c].x + r, p, ph, pitch, eps, rem);
                    for (var f = 0u; f < 6u; f++) {
                        rgb[f][c] = min(rgb[f][c] + acc[f], HALF_MAX);
                    }
                }
            }
            let ok_r = used.x <= fill.caps.x || used.x <= count;
            let ok_g = used.y <= fill.caps.x || used.y <= count;
            let ok_b = used.z <= fill.caps.x || used.z <= count;
            if fill.caps.y == 5u || (ok_r && ok_g && ok_b) {
                break;
            }
            eps = eps * 2.0;
        }
    } else {
        for (var c = 0u; c < 3u; c++) {
            var eps = fill.scene.y;
            var used = 0u;
            for (var t_iter = 0u; t_iter < 65u; t_iter++) {
                used = cut(c, p, ph, pitch, eps);
                if fill.caps.y == 5u || used <= fill.caps.x || used <= fill.roots[c].y {
                    break;
                }
                eps = eps * 2.0;
            }
            for (var f = 0u; f < 6u; f++) {
                rgb[f][c] = min(acc[f], HALF_MAX);
            }
        }
    }
    if shadows_on {
        atomicAdd(&stats[0], n_rays);
        atomicAdd(&stats[1], n_steps);
        atomicAdd(&stats[2], n_clipped);
        atomicAdd(&stats[3], 1u);
    }
    for (var f = 0u; f < 6u; f++) {
        textureStore(out, vec3<i32>(t.x, t.y, i32(f) * SIDE + t.z), vec4<f32>(rgb[f], f32(is_solid)));
    }
}
