// TASK-S21-05: voxel colour, the beauty look's variation of a material's colour over the cells it
// fills (`docs/research/voxel-lighting.md` §7). Appended to `world_render.wgsl` by
// `world::render_source`; `voxel_colour.rs` is its Rust twin and the tests hold the two together.
//
// Everything here is computed at draw time from the fragment's cell, never stored: a lightness
// jitter by a hash of the cell's place (the brick's stable hash, which includes its level, and the
// cell's index in the brick), and a blend towards another palette entry by the cell's height and
// its face. It runs only where `w.colour.x` is 1 (the beauty look's `voxel_colour` layer); the data
// look never calls it, so its bytes are what they were before this file.

// Two rows a material (`materials::colour_rules`): [jitter, blend target + 1 (0 none), height from,
// height to], then [flags, 0, 0, 0] with bit 0 a height range and (flags >> 1) & 3 the faces
// (0 all, 1 not facing up, 2 facing up). All zero rows past the materials.
@group(0) @binding(6) var<uniform> colour_rules: array<vec4<f32>, 512>;

// PCG's output step over a word: the same on the CPU (`voxel_colour::pcg`).
fn vc_pcg(v: u32) -> u32 {
    var x = v * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}

// A number in [0, 1) from a cell's place: `brick` is the slot's stable hash (its key and level) and
// `cell` the cell's index in the brick, each 0..31. The same cell gives the same number whatever
// the camera, the mesh or the frame.
fn vc_cell_unit(brick: u32, cell: vec3<u32>) -> f32 {
    let index = cell.x + 32u * cell.y + 1024u * cell.z;
    let h = vc_pcg(brick ^ vc_pcg(index));
    return f32(h >> 8u) / 16777216.0;
}

// The colour of the cell a fragment is on, from the material's own `base`. `face` is the world's
// (0 -x, 1 +x, 2 -y, 3 +y, 4 -z, 5 +z), `slot_index` the quad's slot, `brick` its stable hash,
// `pos` the fragment's point in metres from the target.
fn voxel_colour(base: vec3<f32>, material: u32, face: u32, level: u32, slot_index: u32, brick: u32, pos: vec3<f32>) -> vec3<f32> {
    let r0 = colour_rules[2u * material];
    let r1 = colour_rules[2u * material + 1u];
    if r0.x == 0.0 && r0.y == 0.0 {
        return base;
    }
    let slot = slots[slot_index];
    let cell = slot.lo_cell.w;
    // The solid cell the face belongs to: half a cell back from the face.
    let inside = pos - axis_normal(face) * (0.5 * cell);
    let cell_f = clamp(floor((inside - slot.lo_cell.xyz) / cell), vec3<f32>(0.0), vec3<f32>(31.0));
    var colour = base;
    if r0.y > 0.5 {
        var t = 1.0;
        let flags = u32(r1.x);
        if (flags & 1u) != 0u {
            // The cell's centre, metres above the world's origin plane.
            let height = slot.lo_cell.z + (cell_f.z + 0.5) * cell + w.colour.y;
            t = smoothstep(r0.z, r0.w, height);
        }
        let faces = (flags >> 1u) & 3u;
        let up = face == 5u;
        if (faces == 1u && up) || (faces == 2u && !up) {
            t = 0.0;
        }
        colour = mix(base, palette[u32(r0.y) - 1u].rgb, t);
    }
    // The jitter's reach falls with the level: a coarse cell is a pixel or so across, and a
    // pattern of them would sparkle.
    let h = vc_cell_unit(brick, vec3<u32>(cell_f));
    return colour * (1.0 + r0.x * (h - 0.5) / (1.0 + f32(level)));
}

// Smooth Cube World-style per-vertex gradient helpers (`vs_quad` / `vs_chunk` -> `fs_quad`),
// evaluated strictly per-vertex in world space (zero fragment cost, 0 extra VRAM) and bilinearly
// interpolated by the GPU rasteriser across greedy-merged quads.

// Deterministic lattice hash in `[0, 1)` reusing `vc_pcg`.
fn vc_lattice_hash(c: vec3<u32>, seed: u32) -> f32 {
    let h = vc_pcg(c.x ^ vc_pcg(c.y ^ vc_pcg(c.z ^ seed)));
    return f32(h >> 8u) / 16777216.0;
}

// Periodic smooth 3D value noise with cubic Hermite interpolation (`C1` continuous across lattice
// faces). `cell_m * f32(period)` should divide `256.0 m` (`WIND_WRAP_M`) so wrapping `origin.xy`
// modulo `256.0` produces zero seams or camera-panning swim.
fn vc_smooth_noise3(world_pos: vec3<f32>, cell_m: f32, period: u32, seed: u32) -> f32 {
    let q = world_pos / cell_m;
    let q_floor = floor(q);
    let f = clamp(q - q_floor, vec3<f32>(0.0), vec3<f32>(1.0));
    let u = f * f * (3.0 - 2.0 * f);
    let p_i = i32(period);
    let m = vec3<i32>(q_floor) % vec3<i32>(p_i);
    let i0 = vec3<u32>(select(m, m + vec3<i32>(p_i), m < vec3<i32>(0)));
    let i1 = (i0 + vec3<u32>(1u)) % vec3<u32>(period);

    let c000 = vc_lattice_hash(vec3<u32>(i0.x, i0.y, i0.z), seed);
    let c100 = vc_lattice_hash(vec3<u32>(i1.x, i0.y, i0.z), seed);
    let c010 = vc_lattice_hash(vec3<u32>(i0.x, i1.y, i0.z), seed);
    let c110 = vc_lattice_hash(vec3<u32>(i1.x, i1.y, i0.z), seed);
    let c001 = vc_lattice_hash(vec3<u32>(i0.x, i0.y, i1.z), seed);
    let c101 = vc_lattice_hash(vec3<u32>(i1.x, i0.y, i1.z), seed);
    let c011 = vc_lattice_hash(vec3<u32>(i0.x, i1.y, i1.z), seed);
    let c111 = vc_lattice_hash(vec3<u32>(i1.x, i1.y, i1.z), seed);

    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    let y0 = mix(x00, x10, u.y);
    let y1 = mix(x01, x11, u.y);
    return mix(y0, y1, u.z);
}

const VC_TAU_256: f32 = 0.024543693;

// Precomputed 2.25 KiB lattice table (576 floats = 144 vec4<f32>) for the two fixed macro octaves
// in `vc_gradient_tint`: [0..128) = period-8 (seed 0x6B8B4567), [128..144) = period-4 (seed 0x327B23C6).
var<private> VC_LATTICE: array<vec4<f32>, 144> = array<vec4<f32>, 144>(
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

fn vc_lattice_at(base_vec4: u32, stride: u32, x: u32, y: u32, z: u32) -> f32 {
    let idx = ((z * stride + y) * stride) + x;
    return VC_LATTICE[base_vec4 + (idx >> 2u)][idx & 3u];
}

fn vc_smooth_noise3_table(world_pos: vec3<f32>, cell_m: f32, period: u32, base_vec4: u32) -> f32 {
    let q = world_pos / cell_m;
    let q_floor = floor(q);
    let f = clamp(q - q_floor, vec3<f32>(0.0), vec3<f32>(1.0));
    let u = f * f * (3.0 - 2.0 * f);
    let p_i = i32(period);
    let m = vec3<i32>(q_floor) % vec3<i32>(p_i);
    let i0 = vec3<u32>(select(m, m + vec3<i32>(p_i), m < vec3<i32>(0)));
    let i1 = (i0 + vec3<u32>(1u)) % vec3<u32>(period);

    let c000 = vc_lattice_at(base_vec4, period, i0.x, i0.y, i0.z);
    let c100 = vc_lattice_at(base_vec4, period, i1.x, i0.y, i0.z);
    let c010 = vc_lattice_at(base_vec4, period, i0.x, i1.y, i0.z);
    let c110 = vc_lattice_at(base_vec4, period, i1.x, i1.y, i0.z);
    let c001 = vc_lattice_at(base_vec4, period, i0.x, i0.y, i1.z);
    let c101 = vc_lattice_at(base_vec4, period, i1.x, i0.y, i1.z);
    let c011 = vc_lattice_at(base_vec4, period, i0.x, i1.y, i1.z);
    let c111 = vc_lattice_at(base_vec4, period, i1.x, i1.y, i1.z);

    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    let y0 = mix(x00, x10, u.y);
    let y1 = mix(x01, x11, u.y);
    return mix(y0, y1, u.z);
}

// Painterly Cube World-style linear-RGB vertex tint around `vec3(1.0)`, clamped to `[0.76, 1.24]`:
// combines broad `30-64 m` macro-scale warm-crest to cool-emerald/slate sweeps, smooth elevation
// warmth, top-vs-underside sunlight bounce, and optional tree-crown rise (zero short-range jitter).
fn vc_gradient_tint(world_pos: vec3<f32>, normal_z: f32, detail_weight: f32, crown_xi: f32) -> vec3<f32> {
    let p_xy = world_pos.xy - 256.0 * floor(world_pos.xy / 256.0);
    let n_macro_a = vc_smooth_noise3_table(world_pos, 32.0, 8u, 0u) * 2.0 - 1.0;
    let n_macro_b = vc_smooth_noise3_table(world_pos, 64.0, 4u, 128u) * 2.0 - 1.0;
    let wave_a = sin((p_xy.x * 7.0 + p_xy.y * 5.0) * VC_TAU_256 + world_pos.z * 0.14 + 1.5 * n_macro_a);
    let wave_b = cos((-p_xy.x * 4.0 + p_xy.y * 7.0) * VC_TAU_256 + world_pos.z * 0.10 + 1.3 * n_macro_b);
    let warm_sweep = clamp(0.68 * wave_a + 0.50 * n_macro_a, -1.0, 1.0);
    let cool_emerald = clamp(0.62 * wave_b + 0.45 * n_macro_b, -1.0, 1.0);
    let elev = world_pos.z / (16.0 + abs(world_pos.z));
    let top_sun = max(normal_z, 0.0);
    let under_cool = max(-normal_z, 0.0);

    let tint = vec3<f32>(1.0)
        + warm_sweep * vec3<f32>(0.115, 0.075, -0.095)
        + cool_emerald * vec3<f32>(-0.055, 0.055, 0.045)
        + (n_macro_a * detail_weight) * vec3<f32>(0.015, 0.018, 0.010)
        + elev * vec3<f32>(0.075, 0.040, -0.035)
        + top_sun * vec3<f32>(0.055, 0.045, -0.025)
        + under_cool * vec3<f32>(-0.065, -0.025, 0.045)
        + crown_xi * vec3<f32>(0.085, 0.105, -0.030);
    return clamp(tint, vec3<f32>(0.76), vec3<f32>(1.24));
}
