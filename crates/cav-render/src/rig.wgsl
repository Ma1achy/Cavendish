// Cavendish S6 / TASK-S6-32: single-draw unified instanced drawing of per-bone greedy-meshed
// voxel grids stored in the rig quad arena, with full beauty lighting parity (baked 4-corner
// voxel AO, LightVolume 3-lobe emissive irradiance, SunShadow, CloudsShadow, AerialPerspective,
// and Khronos PBR Neutral tone mapping). Every vertex position is relative to the view's target,
// in metres (`REBUILD §3.4`), with camera subtraction performed in `f64` on the CPU.
//
// Concatenated by `rig::render_source()` with `tone.wgsl`, `light_fetch.wgsl`, `aerial.wgsl`,
// `sun_shadow.wgsl`, and `clouds_shadow.wgsl`.

struct RigQuad {
    // Packed bone-local lattice coordinates:
    //   x: plane | (u0 << 16)
    //   y: u1 | (v0 << 16)
    //   z: v1 | (face << 16)
    //   w: bits 0..7 = visual-sway sidecar byte (`sway_kind | (weight_q << 3)`),
    //      bits 8..15 = 4-corner voxel AO byte (`ao_00 | (ao_10 << 2) | (ao_01 << 4) | (ao_11 << 6)`).
    coords: vec4<u32>,
    // Linear-space RGBA colour of this greedy quad.
    colour: vec4<f32>,
};

struct RigMesh {
    // Bone-local lattice origin in the bone's frame (xyz, metres) and cell pitch (w, metres).
    origin_pitch: vec4<f32>,
    // x: first quad index in `rig_quads`, y: quad count, z/w: reserved (0).
    quads: vec4<u32>,
};

struct RigInstance {
    // Bone origin relative to the camera's target (`world_bone_origin - camera.origin`, metres).
    pos: vec3<f32>,
    // Low 16 bits = `mesh_id`; bits 16..28 = quantised height above root; bits 29..31 = flags.
    mesh_and_flags: u32,
    // World orientation quaternion `[x, y, z, w]`.
    rot: vec4<f32>,
};

struct RigWind {
    view_proj: mat4x4<f32>,
    // Camera position relative to the target (xyz); w: 1 when surfaces are lit.
    eye_lit: vec4<f32>,
    wind0: vec4<f32>,
    wind1: vec4<f32>,
    wind2: vec4<f32>,
    rule0: vec4<f32>,
    rule1: vec4<f32>,
    daylight: array<vec4<f32>, 6>,
    forward_ortho: vec4<f32>,
    origin_mod: vec4<f32>,
    // [ao_strength, emitter_light (0 | 1), pre_exposure, 0.0]
    look: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> rig_quads: array<RigQuad>;
@group(0) @binding(1) var<storage, read> rig_meshes: array<RigMesh>;
@group(0) @binding(2) var<uniform> rig_wind: RigWind;
@group(0) @binding(3) var<storage, read> rig_instances: array<RigInstance>;
@group(0) @binding(4) var<storage, read> rig_quad_refs: array<vec2<u32>>;

const FLAG_SELECTED: u32 = 0x80000000u;
const FLAG_PAPER: u32 = 0x40000000u;
const FLAG_TEST_UNFLIPPED: u32 = 0x20000000u;
const ROOT_H_MASK: u32 = 0x1FFF0000u;
const ROOT_H_SHIFT: u32 = 16u;
const ROOT_H_MAX_M: f32 = 128.0;
const MESH_ID_MASK: u32 = 0x0000FFFFu;

struct RigOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) colour: vec4<f32>,
    @location(2) offset: vec3<f32>,
    @location(3) @interpolate(perspective, centroid) vertex_tint: vec3<f32>,
    @location(4) @interpolate(perspective, centroid) ao: f32,
    @location(5) rest_pos: vec3<f32>,
    @location(6) @interpolate(flat) cell_m: f32,
};

fn axis_normal(face: u32) -> vec3<f32> {
    let axis = face / 2u;
    let sign = select(-1.0, 1.0, (face & 1u) == 1u);
    var n = vec3<f32>(0.0);
    n[axis] = sign;
    return n;
}

fn rotate_quat(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn rig_smooth_wave(turns: f32) -> f32 {
    let tri = abs(fract(turns + 0.5) * 2.0 - 1.0);
    return (tri * tri * (3.0 - 2.0 * tri)) * 2.0 - 1.0;
}

fn rig_ao_flips(byte: u32) -> bool {
    let o = vec4<u32>(byte & 3u, (byte >> 2u) & 3u, (byte >> 4u) & 3u, (byte >> 6u) & 3u);
    return (o.x + o.w) < (o.y + o.z);
}

fn rig_ao_corner(byte: u32, c: vec2<u32>) -> f32 {
    return f32((byte >> (2u * (c.x + 2u * c.y))) & 3u);
}

// PCG output step matching `voxel_colour.wgsl::vc_pcg`.
fn rig_vc_pcg(v: u32) -> u32 {
    var x = v * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}

fn rig_vc_lattice_hash(c: vec3<u32>, seed: u32) -> f32 {
    let h = rig_vc_pcg(c.x ^ rig_vc_pcg(c.y ^ rig_vc_pcg(c.z ^ seed)));
    return f32(h >> 8u) / 16777216.0;
}

fn rig_vc_smooth_noise3(world_pos: vec3<f32>, cell_m: f32, period: u32, seed: u32) -> f32 {
    let q = world_pos / cell_m;
    let q_floor = floor(q);
    let f = clamp(q - q_floor, vec3<f32>(0.0), vec3<f32>(1.0));
    let u = f * f * (3.0 - 2.0 * f);
    let p_i = i32(period);
    let m = vec3<i32>(q_floor) % vec3<i32>(p_i);
    let i0 = vec3<u32>(select(m, m + vec3<i32>(p_i), m < vec3<i32>(0)));
    let i1 = (i0 + vec3<u32>(1u)) % vec3<u32>(period);

    let c000 = rig_vc_lattice_hash(vec3<u32>(i0.x, i0.y, i0.z), seed);
    let c100 = rig_vc_lattice_hash(vec3<u32>(i1.x, i0.y, i0.z), seed);
    let c010 = rig_vc_lattice_hash(vec3<u32>(i0.x, i1.y, i0.z), seed);
    let c110 = rig_vc_lattice_hash(vec3<u32>(i1.x, i1.y, i0.z), seed);
    let c001 = rig_vc_lattice_hash(vec3<u32>(i0.x, i0.y, i1.z), seed);
    let c101 = rig_vc_lattice_hash(vec3<u32>(i1.x, i0.y, i1.z), seed);
    let c011 = rig_vc_lattice_hash(vec3<u32>(i0.x, i1.y, i1.z), seed);
    let c111 = rig_vc_lattice_hash(vec3<u32>(i1.x, i1.y, i1.z), seed);

    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    let y0 = mix(x00, x10, u.y);
    let y1 = mix(x01, x11, u.y);
    return mix(y0, y1, u.z);
}

const RIG_VC_TAU_256: f32 = 0.024543693;

var<private> RIG_VC_LATTICE: array<vec4<f32>, 144> = array<vec4<f32>, 144>(
    vec4<f32>(0.744066715, 0.600047767, 0.5656721, 0.774628401),
    vec4<f32>(0.87202096, 0.541791975, 0.299554229, 0.362800658),
    vec4<f32>(0.568289697, 0.474710703, 0.120931983, 0.830046952),
    vec4<f32>(0.247513175, 0.610245705, 0.138059139, 0.305005491),
    vec4<f32>(0.030369103, 0.45574832, 0.921254218, 0.865549564),
    vec4<f32>(0.188649893, 0.0435670018, 0.0368038416, 0.899387121),
    vec4<f32>(0.225785017, 0.739247561, 0.229718864, 0.972473204),
    vec4<f32>(0.186792612, 0.638770819, 0.188847303, 0.0913837552),
    vec4<f32>(0.68985337, 0.856862605, 0.0476572514, 0.726329029),
    vec4<f32>(0.364225626, 0.98232317, 0.64350754, 0.113146722),
    vec4<f32>(0.751673043, 0.724554658, 0.445029318, 0.785160005),
    vec4<f32>(0.914794922, 0.16544044, 0.529508889, 0.25551331),
    vec4<f32>(0.889353395, 0.126154244, 0.886365414, 0.23010987),
    vec4<f32>(0.813271105, 0.375382304, 0.538683176, 0.272362709),
    vec4<f32>(0.644253194, 0.349659383, 0.362846613, 0.409073055),
    vec4<f32>(0.557640553, 0.442438126, 0.322477102, 0.895376444),
    vec4<f32>(0.784553587, 0.0836002827, 0.726809859, 0.712455034),
    vec4<f32>(0.392220736, 0.32607609, 0.759185731, 0.132534862),
    vec4<f32>(0.506426454, 0.694974124, 0.948324025, 0.655169606),
    vec4<f32>(0.059851706, 0.477284014, 0.738141119, 0.483988762),
    vec4<f32>(0.0472084284, 0.226625919, 0.067303896, 0.542694628),
    vec4<f32>(0.978161216, 0.457326472, 0.213235557, 0.178268075),
    vec4<f32>(0.392709434, 0.85613066, 0.22779572, 0.787578285),
    vec4<f32>(0.145150363, 0.895014524, 0.843040705, 0.683002651),
    vec4<f32>(0.986364067, 0.915984511, 0.729365468, 0.981099546),
    vec4<f32>(0.318007708, 0.428285241, 0.61048007, 0.0341861844),
    vec4<f32>(0.912163138, 0.144375563, 0.409606636, 0.644686401),
    vec4<f32>(0.0281698704, 0.247874975, 0.0370635986, 0.845509887),
    vec4<f32>(0.327221155, 0.505573332, 0.460561454, 0.372103095),
    vec4<f32>(0.350136042, 0.158364534, 0.77411586, 0.0391011834),
    vec4<f32>(0.907898664, 0.933929443, 0.535244167, 0.375158966),
    vec4<f32>(0.749384105, 0.158544421, 0.78746891, 0.306365192),
    vec4<f32>(0.164394796, 0.78920716, 0.78042537, 0.226164818),
    vec4<f32>(0.689752996, 0.270997465, 0.476282716, 0.12418741),
    vec4<f32>(0.507320583, 0.0269774795, 0.206589103, 0.990620136),
    vec4<f32>(0.997107327, 0.610176563, 0.247719109, 0.476040065),
    vec4<f32>(0.53777355, 0.862247169, 0.439612269, 0.15604955),
    vec4<f32>(0.238768518, 0.249523878, 0.152335465, 0.138007939),
    vec4<f32>(0.867050886, 0.423571229, 0.136295378, 0.448807895),
    vec4<f32>(0.292384565, 0.436671555, 0.658987463, 0.0665134788),
    vec4<f32>(0.774592757, 0.374363422, 0.63323915, 0.990485013),
    vec4<f32>(0.948084116, 0.831173956, 0.258459449, 0.847616136),
    vec4<f32>(0.876593709, 0.463284075, 0.128570378, 0.345204592),
    vec4<f32>(0.527848125, 0.504974604, 0.602243125, 0.175148129),
    vec4<f32>(0.929196179, 0.867228508, 0.786418796, 0.323423505),
    vec4<f32>(0.0669934154, 0.372602224, 0.74331522, 0.0230064392),
    vec4<f32>(0.514060378, 0.861431301, 0.955810189, 0.375569105),
    vec4<f32>(0.980875909, 0.398520231, 0.278842151, 0.859601974),
    vec4<f32>(0.312250614, 0.979776978, 0.750768661, 0.0799869299),
    vec4<f32>(0.975496411, 0.773272693, 0.58034724, 0.720055997),
    vec4<f32>(0.103658617, 0.617779911, 0.943054676, 0.527268112),
    vec4<f32>(0.676218987, 0.893574059, 0.252750874, 0.181127071),
    vec4<f32>(0.252447188, 0.515375435, 0.923891544, 0.671564043),
    vec4<f32>(0.259475291, 0.179169118, 0.989653766, 0.738737941),
    vec4<f32>(0.644518077, 0.497563183, 0.250738025, 0.569589615),
    vec4<f32>(0.509747863, 0.441437304, 0.220725, 0.705025733),
    vec4<f32>(0.400409937, 0.418368936, 0.951784253, 0.147845149),
    vec4<f32>(0.372874439, 0.79153347, 0.680906296, 0.897725642),
    vec4<f32>(0.000597655773, 0.0809935927, 0.0872250199, 0.440449655),
    vec4<f32>(0.626681924, 0.548920631, 0.203959525, 0.627321541),
    vec4<f32>(0.0639537573, 0.201252639, 0.0210057497, 0.397164524),
    vec4<f32>(0.707693875, 0.861641407, 0.427144527, 0.781549037),
    vec4<f32>(0.5529688, 0.924441636, 0.729777515, 0.0149974227),
    vec4<f32>(0.996726573, 0.241307557, 0.287704289, 0.0717278123),
    vec4<f32>(0.809309661, 0.56597054, 0.499248087, 0.318029344),
    vec4<f32>(0.254856944, 0.799501538, 0.0785029531, 0.00805938244),
    vec4<f32>(0.922792256, 0.556316018, 0.963684022, 0.474184275),
    vec4<f32>(0.0112488866, 0.84338212, 0.731969953, 0.206239164),
    vec4<f32>(0.38145119, 0.647374094, 0.371191919, 0.258120716),
    vec4<f32>(0.0903339982, 0.00816607475, 0.685539484, 0.993319511),
    vec4<f32>(0.281823874, 0.683746099, 0.469563842, 0.781779051),
    vec4<f32>(0.484321713, 0.797283769, 0.708748579, 0.658829212),
    vec4<f32>(0.920168161, 0.217567325, 0.705585241, 0.946962535),
    vec4<f32>(0.066804111, 0.603521049, 0.235914946, 0.209306479),
    vec4<f32>(0.714286804, 0.209102511, 0.185251415, 0.883887112),
    vec4<f32>(0.905823231, 0.13694495, 0.897151709, 0.252159119),
    vec4<f32>(0.492476881, 0.0927062035, 0.65051198, 0.0595798492),
    vec4<f32>(0.642976284, 0.0848783255, 0.512150228, 0.310321927),
    vec4<f32>(0.882335544, 0.484444916, 0.461470366, 0.187572658),
    vec4<f32>(0.209125996, 0.721936941, 0.088525176, 0.85024935),
    vec4<f32>(0.629808605, 0.413189828, 0.465108693, 0.808781266),
    vec4<f32>(0.17145431, 0.0608279705, 0.140481293, 0.0653730631),
    vec4<f32>(0.590828121, 0.686438382, 0.278626263, 0.883185089),
    vec4<f32>(0.818144023, 0.847128391, 0.279548049, 0.74487704),
    vec4<f32>(0.935286701, 0.445007622, 0.0389594436, 0.900492489),
    vec4<f32>(0.518396556, 0.169211745, 0.396257043, 0.645756245),
    vec4<f32>(0.843067586, 0.328527331, 0.186115205, 0.383932471),
    vec4<f32>(0.583471417, 0.55826515, 0.409414709, 0.214522302),
    vec4<f32>(0.81399858, 0.579057157, 0.300456166, 0.243473172),
    vec4<f32>(0.441264987, 0.938630164, 0.217202067, 0.744569242),
    vec4<f32>(0.184098423, 0.980156004, 0.200985134, 0.26533097),
    vec4<f32>(0.781684458, 0.0927679539, 0.598714352, 0.248549104),
    vec4<f32>(0.411063135, 0.0238903165, 0.572993815, 0.110351562),
    vec4<f32>(0.337385118, 0.590156555, 0.685696721, 0.559766054),
    vec4<f32>(0.735644758, 0.464128673, 0.787499964, 0.719291925),
    vec4<f32>(0.458078086, 0.349695921, 0.04121387, 0.15075177),
    vec4<f32>(0.372772515, 0.80580914, 0.515583634, 0.899163246),
    vec4<f32>(0.0722525716, 0.165142, 0.215654254, 0.823361158),
    vec4<f32>(0.542822719, 0.521340013, 0.533388138, 0.33630389),
    vec4<f32>(0.356524587, 0.715736628, 0.887862504, 0.366715848),
    vec4<f32>(0.841999888, 0.635244191, 0.643823445, 0.58120048),
    vec4<f32>(0.257550538, 0.364405692, 0.338115871, 0.612286448),
    vec4<f32>(0.671978235, 0.486252248, 0.0150011778, 0.0566893816),
    vec4<f32>(0.245042741, 0.0918355584, 0.96294111, 0.798108995),
    vec4<f32>(0.204895079, 0.96170789, 0.722338557, 0.806690693),
    vec4<f32>(0.782382965, 0.440221429, 0.657993257, 0.0465270281),
    vec4<f32>(0.640373349, 0.812734127, 0.336979389, 0.23453629),
    vec4<f32>(0.803504586, 0.481643319, 0.649266422, 0.837100446),
    vec4<f32>(0.796110868, 0.508256674, 0.608157933, 0.197491705),
    vec4<f32>(0.0114625692, 0.494022906, 0.554244995, 0.615391016),
    vec4<f32>(0.620061457, 0.793079078, 0.923186064, 0.702259719),
    vec4<f32>(0.411609709, 0.850724101, 0.975746989, 0.768755734),
    vec4<f32>(0.851780415, 0.620036125, 0.880325913, 0.984668374),
    vec4<f32>(0.146637917, 0.93803972, 0.421513081, 0.314898789),
    vec4<f32>(0.813717484, 0.0749484897, 0.071969986, 0.632527232),
    vec4<f32>(0.752501607, 0.13285315, 0.984606683, 0.09461236),
    vec4<f32>(0.146684885, 0.354493201, 0.385387778, 0.00775229931),
    vec4<f32>(0.511575639, 0.170720816, 0.949003637, 0.927748919),
    vec4<f32>(0.323882103, 0.201044619, 0.750288248, 0.371290088),
    vec4<f32>(0.854271531, 0.418138206, 0.660665929, 0.813702822),
    vec4<f32>(0.321802735, 0.110045016, 0.930520654, 0.348197877),
    vec4<f32>(0.84788543, 0.605433226, 0.972425997, 0.906018555),
    vec4<f32>(0.928186059, 0.897177875, 0.995479882, 0.871847212),
    vec4<f32>(0.48459059, 0.32668215, 0.66936332, 0.83989799),
    vec4<f32>(0.783121467, 0.160131216, 0.00884914398, 0.270062804),
    vec4<f32>(0.0609416366, 0.161807716, 0.184399486, 0.889393926),
    vec4<f32>(0.0707704425, 0.389501691, 0.409136117, 0.045389235),
    vec4<f32>(0.995352685, 0.201294899, 0.966867328, 0.552034557),
    vec4<f32>(0.477067292, 0.903606951, 0.444310904, 0.268002331),
    vec4<f32>(0.156329811, 0.780453384, 0.711143911, 0.0750732422),
    vec4<f32>(0.101509154, 0.248533726, 0.277147174, 0.993127167),
    vec4<f32>(0.935582995, 0.0379610658, 0.236699522, 0.257482052),
    vec4<f32>(0.816860437, 0.668014824, 0.594348133, 0.0224425197),
    vec4<f32>(0.818208575, 0.692979813, 0.808967113, 0.267359793),
    vec4<f32>(0.963295579, 0.646887898, 0.768818319, 0.826595843),
    vec4<f32>(0.694825232, 0.631461501, 0.539371192, 0.618524134),
    vec4<f32>(0.294656634, 0.338280857, 0.859155834, 0.0397818685),
    vec4<f32>(0.50471431, 0.0412703753, 0.467786133, 0.880786479),
    vec4<f32>(0.495099247, 0.809214115, 0.207019985, 0.22637105),
    vec4<f32>(0.489089549, 0.574547887, 0.496041358, 0.333734393),
    vec4<f32>(0.844248414, 0.172790527, 0.779152632, 0.535917044),
    vec4<f32>(0.425618529, 0.614652991, 0.300726354, 0.899210811),
    vec4<f32>(0.0630770326, 0.359433472, 0.194435179, 0.550669611),
    vec4<f32>(0.527098775, 0.683560431, 0.53583777, 0.108944893),
);

fn rig_vc_lattice_at(base_vec4: u32, stride: u32, x: u32, y: u32, z: u32) -> f32 {
    let idx = ((z * stride + y) * stride) + x;
    return RIG_VC_LATTICE[base_vec4 + (idx >> 2u)][idx & 3u];
}

fn rig_vc_smooth_noise3_table(world_pos: vec3<f32>, cell_m: f32, period: u32, base_vec4: u32) -> f32 {
    let q = world_pos / cell_m;
    let q_floor = floor(q);
    let f = clamp(q - q_floor, vec3<f32>(0.0), vec3<f32>(1.0));
    let u = f * f * (3.0 - 2.0 * f);
    let p_i = i32(period);
    let m = vec3<i32>(q_floor) % vec3<i32>(p_i);
    let i0 = vec3<u32>(select(m, m + vec3<i32>(p_i), m < vec3<i32>(0)));
    let i1 = (i0 + vec3<u32>(1u)) % vec3<u32>(period);

    let c000 = rig_vc_lattice_at(base_vec4, period, i0.x, i0.y, i0.z);
    let c100 = rig_vc_lattice_at(base_vec4, period, i1.x, i0.y, i0.z);
    let c010 = rig_vc_lattice_at(base_vec4, period, i0.x, i1.y, i0.z);
    let c110 = rig_vc_lattice_at(base_vec4, period, i1.x, i1.y, i0.z);
    let c001 = rig_vc_lattice_at(base_vec4, period, i0.x, i0.y, i1.z);
    let c101 = rig_vc_lattice_at(base_vec4, period, i1.x, i0.y, i1.z);
    let c011 = rig_vc_lattice_at(base_vec4, period, i0.x, i1.y, i1.z);
    let c111 = rig_vc_lattice_at(base_vec4, period, i1.x, i1.y, i1.z);

    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    let y0 = mix(x00, x10, u.y);
    let y1 = mix(x01, x11, u.y);
    return mix(y0, y1, u.z);
}

// Smooth Cube World-style per-vertex gradient matching `voxel_colour.wgsl::vc_gradient_tint` so
// articulated trees (`BodySpec::tree`) blend seamlessly with `Layer::Forest` and terrain, plus
// continuous canopy-depth / height shading (sunlit warm-green crown fading smoothly to deeper
// cool emerald/forest green on the undersides and lower interior).
fn rig_vc_gradient_tint(world_pos: vec3<f32>, normal_z: f32, crown_xi: f32, is_foliage: bool) -> vec3<f32> {
    let p_xy = world_pos.xy - 256.0 * floor(world_pos.xy / 256.0);
    let n_macro_a = rig_vc_smooth_noise3_table(world_pos, 32.0, 8u, 0u) * 2.0 - 1.0;
    let n_macro_b = rig_vc_smooth_noise3_table(world_pos, 64.0, 4u, 128u) * 2.0 - 1.0;
    let wave_a = sin((p_xy.x * 7.0 + p_xy.y * 5.0) * RIG_VC_TAU_256 + world_pos.z * 0.14 + 1.5 * n_macro_a);
    let wave_b = cos((-p_xy.x * 4.0 + p_xy.y * 7.0) * RIG_VC_TAU_256 + world_pos.z * 0.10 + 1.3 * n_macro_b);
    let warm_sweep = clamp(0.68 * wave_a + 0.50 * n_macro_a, -1.0, 1.0);
    let cool_emerald = clamp(0.62 * wave_b + 0.45 * n_macro_b, -1.0, 1.0);
    let elev = world_pos.z / (16.0 + abs(world_pos.z));
    let top_sun = max(normal_z, 0.0);
    let under_cool = max(-normal_z, 0.0);

    var tint = vec3<f32>(1.0)
        + warm_sweep * vec3<f32>(0.115, 0.075, -0.095)
        + cool_emerald * vec3<f32>(-0.055, 0.055, 0.045)
        + n_macro_a * vec3<f32>(0.015, 0.018, 0.010)
        + elev * vec3<f32>(0.075, 0.040, -0.035)
        + top_sun * vec3<f32>(0.055, 0.045, -0.025)
        + under_cool * vec3<f32>(-0.065, -0.025, 0.045)
        + crown_xi * vec3<f32>(0.085, 0.105, -0.030);
    if is_foliage {
        let sun_depth = clamp(crown_xi * 0.72 + (normal_z * 0.5 + 0.5) * 0.28, 0.0, 1.0);
        let canopy_ramp = mix(
            vec3<f32>(0.84, 0.93, 0.98),
            vec3<f32>(1.10, 1.12, 0.92),
            smoothstep(0.05, 0.95, sun_depth),
        );
        tint = tint * canopy_ramp;
    }
    return clamp(tint, vec3<f32>(0.76), vec3<f32>(1.24));
}

// Visual-only modal bend + 1 px faded leaf flutter (`TASK-S6-34`). Zero when disabled or rigid.
fn rig_sway_displace(pos_rel: vec3<f32>, sway_byte: u32, eye: vec3<f32>, root_z_rel: f32) -> vec3<f32> {
    let sb = sway_byte & 255u;
    if (rig_wind.wind0.x < 0.5) || (sb == 0u) {
        return vec3<f32>(0.0);
    }
    let mode = sb & 7u;
    let weight = f32((sb >> 3u) & 15u) / 15.0;
    if (mode == 0u) || (weight <= 0.0) {
        return vec3<f32>(0.0);
    }
    let r0 = rig_wind.rule0;
    let r1 = rig_wind.rule1;
    let t = rig_wind.wind0.y;
    let speed = rig_wind.wind0.z;
    let gust = rig_wind.wind0.w;
    let d_hat = rig_wind.wind1.xy;
    let p_w = pos_rel + vec3<f32>(rig_wind.wind1.z, rig_wind.wind1.w, rig_wind.wind2.x);
    let default_h = max(rig_wind.wind2.z, 1.0);
    let along = dot(p_w.xy, d_hat);
    let u_norm = clamp(speed / 12.0, 0.0, 2.0);
    let dist_m = length(pos_rel - eye);

    let h_scale = max(select(default_h, r0.w, r0.w > 0.0), 1.0);
    let xi = clamp((pos_rel.z - root_z_rel) / h_scale, 0.0, 1.0);
    let modal_shape = 1.5 * xi * xi - 0.5 * xi * xi * xi;
    let gust_env = 0.65 + 0.35 * sin(along * r1.x - t * r0.z * 6.28318530);
    let bend_xy = d_hat * (r0.y * modal_shape * weight * gust_env * (0.25 + 0.75 * u_norm) * gust);

    var flutter = vec3<f32>(0.0);
    let fade_dist = r1.w;
    if (fade_dist > 0.0) && (dist_m < fade_dist) && (r1.y > 0.0) {
        let fade = 1.0 - smoothstep(fade_dist * 0.65, fade_dist, dist_m);
        let px = dot(p_w, vec3<f32>(1.73, 0.91, 1.37));
        let py = dot(p_w, vec3<f32>(0.83, 1.97, 1.13));
        let pz = dot(p_w, vec3<f32>(1.41, 1.29, 2.11));
        let f_scale = r1.y * weight * fade * (0.25 + 0.75 * u_norm) * gust;
        flutter = vec3<f32>(
            rig_smooth_wave(t * r1.z + px * 0.25),
            rig_smooth_wave(t * (r1.z * 1.13) + py * 0.25),
            rig_smooth_wave(t * (r1.z * 0.89) + pz * 0.31),
        ) * f_scale;
    }
    return vec3<f32>(bend_xy.x, bend_xy.y, 0.0) + flutter;
}

@vertex
fn vs_rig(@builtin(vertex_index) vertex_index: u32, @builtin(instance_index) instance_index: u32) -> RigOut {
    let quad_idx = instance_index * 64u + (vertex_index / 4u);
    let total_quads = bitcast<u32>(rig_wind.look.w) & 0x007FFFFFu;
    if quad_idx >= total_quads {
        var out: RigOut;
        out.clip = vec4<f32>(2.0, 2.0, 0.5, 1.0);
        out.normal = vec3<f32>(0.0, 0.0, 1.0);
        out.colour = vec4<f32>(0.0);
        out.offset = vec3<f32>(0.0);
        out.vertex_tint = vec3<f32>(1.0);
        out.ao = 0.0;
        out.rest_pos = vec3<f32>(0.0);
        out.cell_m = 1.0;
        return out;
    }
    let q_ref = rig_quad_refs[quad_idx];
    let q = rig_quads[q_ref.x];
    let inst = rig_instances[q_ref.y];
    let mesh_id = inst.mesh_and_flags & MESH_ID_MASK;
    let mesh = rig_meshes[mesh_id];

    let plane = q.coords.x & 0xFFFFu;
    let u0 = q.coords.x >> 16u;
    let u1 = q.coords.y & 0xFFFFu;
    let v0 = q.coords.y >> 16u;
    let v1 = q.coords.z & 0xFFFFu;
    let face = (q.coords.z >> 16u) & 7u;

    let corners = array<vec2<u32>, 4>(
        vec2<u32>(0u, 0u), vec2<u32>(1u, 0u), vec2<u32>(1u, 1u), vec2<u32>(0u, 1u),
    );
    let ao_on = (rig_wind.look.x > 0.0)
        && (rig_wind.eye_lit.w >= 0.5)
        && ((inst.mesh_and_flags & FLAG_SELECTED) == 0u);
    let ao_bits = (q.coords.w >> 8u) & 255u;
    let ao_rot = select(0u, 1u, ao_on && rig_ao_flips(ao_bits));
    let raw_c = corners[((vertex_index & 3u) + ao_rot) & 3u];
    // Negative-axis faces (`face & 1 == 0`) swap (u, v) so all six cube faces wind CCW outward.
    let flip = ((face & 1u) == 0u) && ((inst.mesh_and_flags & FLAG_TEST_UNFLIPPED) == 0u);
    let c = select(raw_c, vec2<u32>(raw_c.y, raw_c.x), flip);

    let axis = face / 2u;
    var cell = vec3<u32>(0u);
    cell[axis] = plane;
    cell[(axis + 1u) % 3u] = select(u0, u1, c.x == 1u);
    cell[(axis + 2u) % 3u] = select(v0, v1, c.y == 1u);

    let local_p = mesh.origin_pitch.xyz + vec3<f32>(cell) * mesh.origin_pitch.w;
    let rest_rel = inst.pos + rotate_quat(inst.rot, local_p);
    let bone_h = f32((inst.mesh_and_flags & ROOT_H_MASK) >> ROOT_H_SHIFT) * (ROOT_H_MAX_M / 8191.0);
    let root_z_rel = inst.pos.z - bone_h;
    let world_rel = rest_rel + rig_sway_displace(rest_rel, q.coords.w, rig_wind.eye_lit.xyz, root_z_rel);
    let world_n = rotate_quat(inst.rot, axis_normal(face));

    var col = q.colour;
    if (inst.mesh_and_flags & FLAG_SELECTED) != 0u {
        let sel_dark = vec4<f32>(0.10224173, 0.45641103, 1.0, 1.0);
        let sel_paper = vec4<f32>(0.43415365, 0.06847817, 0.02518686, 1.0);
        col = select(sel_dark, sel_paper, (inst.mesh_and_flags & FLAG_PAPER) != 0u);
    }

    var vertex_tint = vec3<f32>(1.0);
    if (rig_wind.origin_mod.w >= 0.5)
        && (rig_wind.eye_lit.w >= 0.5)
        && ((inst.mesh_and_flags & FLAG_SELECTED) == 0u)
    {
        let world_pos = rest_rel + rig_wind.origin_mod.xyz;
        let is_foliage = (q.coords.w & 7u) == 1u;
        let crown_xi = select(0.0, clamp((rest_rel.z - root_z_rel) / 9.0, 0.0, 1.0), bone_h > 0.0);
        vertex_tint = rig_vc_gradient_tint(world_pos, world_n.z, crown_xi, is_foliage);
    }

    var out: RigOut;
    out.clip = rig_wind.view_proj * vec4<f32>(world_rel, 1.0);
    out.normal = world_n;
    out.colour = col;
    out.offset = world_rel;
    out.vertex_tint = vertex_tint;
    out.ao = select(0.0, rig_ao_corner(ao_bits, c), ao_on);
    out.rest_pos = rest_rel;
    out.cell_m = mesh.origin_pitch.w;
    return out;
}

fn rig_view_distance(pos: vec3<f32>) -> f32 {
    let to_eye = pos - rig_wind.eye_lit.xyz;
    let ortho = rig_wind.forward_ortho.w > 0.5;
    return max(select(length(to_eye), dot(to_eye, rig_wind.forward_ortho.xyz), ortho), 0.0);
}

fn rig_aerial_apply(colour: vec3<f32>, pos: vec3<f32>, frag_xy: vec2<f32>) -> vec3<f32> {
    if !aerial_is_on() {
        return colour;
    }
    let from_eye = pos - rig_wind.eye_lit.xyz;
    let ortho = rig_wind.forward_ortho.w > 0.5;
    let raw_dist = select(length(from_eye), dot(from_eye, rig_wind.forward_ortho.xyz), ortho);
    let distance = max(raw_dist, 0.0);
    var dir = rig_wind.forward_ortho.xyz;
    if !ortho && raw_dist > 1.0e-6 {
        dir = from_eye / raw_dist;
    }
    let dir_z = clamp(dir.z, -1.0, 1.0);
    var u = frag_xy.x * aerial.viewport.x;
    if aerial.extra.y >= 0.5 {
        u = 1.0 - u;
    }
    let v = frag_xy.y * aerial.viewport.y;
    let t_rgb = aerial_transmittance(dir_z, distance);
    let l_in = aerial_inscatter(u, v, distance);
    var out = colour * t_rgb + l_in;
    if height_fog_is_on() {
        let z0 = select(aerial.height_fog1.x, aerial.height_fog1.x + (from_eye.z - distance * dir_z), ortho);
        out = aerial_apply_height_fog(out, dir, z0, distance);
    }
    return out;
}

fn rig_daylight_finish_rgba(colour: vec3<f32>, pos: vec3<f32>) -> vec4<f32> {
    if rig_wind.daylight[0].z >= 0.5 {
        let capped = hdr_cap_rgb(max(colour, vec3<f32>(0.0)));
        if aerial_is_on() || rig_wind.daylight[0].y <= 0.0 {
            return vec4<f32>(capped, 0.0);
        }
        let fog = 1.0 - exp(-rig_wind.daylight[0].y * rig_view_distance(pos));
        return vec4<f32>(mix(neutral_tone(capped), rig_wind.daylight[5].xyz, fog), 1.0);
    }
    let toned = neutral_tone(colour);
    if aerial_is_on() {
        return vec4<f32>(toned, 1.0);
    }
    let fog = 1.0 - exp(-rig_wind.daylight[0].y * rig_view_distance(pos));
    return vec4<f32>(mix(toned, rig_wind.daylight[5].xyz, fog), 1.0);
}

// Outward normal-biased `LightVolume` 3-lobe fetch matching `world_render.wgsl::world_light_irradiance_3`.
fn rig_light_irradiance_3(
    raw_pos: vec3<f32>,
    normal: vec3<f32>,
    lobes: vec3<u32>,
    weights: vec3<f32>,
    cell_m: f32,
) -> vec3<f32> {
    let cell2 = light.frac[2].w;
    let lod_push = select(0.5 * cell_m, min(0.5 * cell_m, 0.5 * cell2), cell2 > 0.0);
    let pos = raw_pos + normal * lod_push;
    var edge_fade = 1.0;
    if cell2 > 0.0 {
        let p2 = pos + normal * (0.5 * cell2);
        let centre2 = light.lo[2].xyz + vec3<i32>(32);
        let rel2 = vec3<f32>(light.base[2].xyz - centre2) + light.frac[2].xyz + p2 / cell2;
        let q2 = max(abs(rel2.x), max(abs(rel2.y), abs(rel2.z)));
        let r2 = length(rel2);
        let box_fade = 1.0 - smoothstep(25.0, 30.0, q2);
        let rad_fade = 1.0 - smoothstep(28.0, 36.0, r2);
        edge_fade = box_fade * rad_fade;
    }
    if edge_fade <= 0.0 {
        return vec3<f32>(0.0);
    }
    return light_irradiance_3(pos, normal, lobes, weights) * edge_fade;
}

@fragment
fn fs_rig(in: RigOut) -> @location(0) vec4<f32> {
    if rig_wind.eye_lit.w < 0.5 {
        return in.colour;
    }
    let n = normalize(in.normal);
    let base_rgb = in.colour.rgb * in.vertex_tint;
    var sun_vis = 1.0;
    if sun_shadow_is_on() {
        sun_vis = sun_shadow_visibility_from_eye(in.rest_pos, n, in.cell_m, rig_wind.eye_lit.xyz);
    }
    if piece_shadow_is_on() {
        sun_vis = min(sun_vis, piece_shadow_visibility(in.rest_pos, n));
    }
    var cloud_vis = 1.0;
    if cloud_shadow_is_on() {
        cloud_vis = cloud_shadow_visibility(in.rest_pos);
        sun_vis = sun_vis * cloud_vis;
    }
    let ao_f = 1.0 - rig_wind.look.x * clamp(in.ao, 0.0, 3.0) / 3.0;
    var lit_rgb = vec3<f32>(0.0);
    if rig_wind.daylight[0].x >= 0.5 {
        let cos_sun = max(dot(n, rig_wind.daylight[1].xyz), 0.0) * sun_vis;
        let ambient = mix(rig_wind.daylight[4].xyz, rig_wind.daylight[3].xyz, 0.5 + 0.5 * n.z);
        lit_rgb = base_rgb * (rig_wind.daylight[2].xyz * cos_sun + ambient * ao_f);
    } else {
        // Same directional key + camera fill + ambient lighting as `shaders.wgsl::fs_mesh`.
        let key = max(dot(n, normalize(vec3<f32>(-0.45, -0.55, 0.70))), 0.0) * sun_vis;
        let to_eye = rig_wind.eye_lit.xyz - in.offset;
        let eye_len2 = dot(to_eye, to_eye);
        let fill = select(0.0, max(dot(n, to_eye * inverseSqrt(eye_len2)), 0.0), eye_len2 > 1.0e-12);
        lit_rgb = base_rgb * (0.32 * ao_f + 0.58 * key + 0.22 * fill * ao_f);
    }
    if (rig_wind.look.y >= 0.5) && (light.on.x >= 1u) {
        let lobes = vec3<u32>(
            select(1u, 0u, n.x >= 0.0),
            select(3u, 2u, n.y >= 0.0),
            select(5u, 4u, n.z >= 0.0),
        );
        let weights = n * n;
        let irr = rig_light_irradiance_3(in.rest_pos, n, lobes, weights, in.cell_m);
        let lamp_scale = select(1.0, cloud_vis, cloud_shadow_on_lamps());
        let pre_scale = select(1.0, rig_wind.look.z, rig_wind.look.z > 0.0);
        lit_rgb = lit_rgb + base_rgb * irr * (0.3183099 * lamp_scale * pre_scale);
    }
    if rig_wind.daylight[0].x >= 0.5 {
        let aerial_rgb = rig_aerial_apply(lit_rgb, in.offset, in.clip.xy);
        return rig_daylight_finish_rgba(aerial_rgb, in.offset);
    }
    return vec4<f32>(lit_rgb, in.colour.a);
}
