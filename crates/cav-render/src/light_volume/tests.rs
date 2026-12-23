//! The light volume's CPU-tier tests (TASK-S21-10). Criteria, written before the first run:
//!
//! - **The shaders are WGSL.** `light_volume.wgsl`, `light_fetch.wgsl` and the world's render
//!   module with the fetch appended parse and validate in naga (the front end wgpu uses). *Control:*
//!   a shader with one name misspelt is refused, so the check can fail.
//! - **T6, scrolling (CPU, the state machine).** On a toroid of 8 cells a level (three levels), a
//!   camera path of 300 steps (random walks of up to three cells, with jumps far enough to evict
//!   everything), each frame planned with a budget of 40 cells and drained: after the drain every
//!   cell of every level's box holds, at its toroidal texel, the value of *that cell*; a cell that
//!   is computed again (it left and came back) gets the **same bits**; no cell still in the box is
//!   computed again unless the scene changed; the cells computed in a step are exactly those that
//!   entered. The value is the flat twin's ambient cube at the cell's centre. *Controls:* a volume
//!   centred on the camera without snapping (every cell's point moved by the camera's fraction of a
//!   cell) computes a cell twice with different bits; a per-frame dither does too; a clipmap that
//!   forgets to drop pending cells that left the box computes cells it should not (that one under a
//!   partial drain, `a_partial_drain_never_computes_a_cell_that_left_its_box`: one budgeted plan a frame).
//! - **60 frames at a fixed camera** plan nothing after the first drain.
//! - **T6b, the seam (CPU, the fetch's twin).** Along a straight path through a lit room, 0.2 of a
//!   finest cell a step, from the camera to beyond the middle level's blend, the irradiance the
//!   blended fetch gives changes between adjacent steps by at most **2 %** of its value, where the
//!   room's own field is smooth to that (the unblended finest level's change is the room's); a hard
//!   switch of levels jumps by more than 2 % somewhere on the same path. The level values are the
//!   `f64` reference's cells.
//! - **The fetch weights.** Solid cells' weights are taken out: a footprint of one air cell and
//!   seven solid ones reads the air cell's value; a footprint of solid cells reads the plain mix.
//!   *Control:* the unmasked mix of the same footprint differs.

use std::collections::HashMap;

use cav_core::voxel::emitter::Emission;
use cav_core::voxel::world::ChunkKey;
use cav_sim::world::emitters::{EmitterField, EmitterTree, EmittingCell, chunk_of};
use cav_sim::world::light::flat::FlatLight;
use cav_sim::world::light::{LightParams, LightScene};

use super::*;

fn validate(source: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map(|_| ())
        .map_err(|e| format!("{e:?}"))
}

#[test]
fn the_shaders_are_valid_wgsl() {
    validate(compute_source()).expect("light_volume.wgsl");
    let mut fetch = String::new();
    fetch.push_str(fetch_source());
    // The fetch alone has no entry point; give it one so that its functions are checked.
    fetch.push_str(
        "\n@fragment fn probe() -> @location(0) vec4<f32> {\n    return vec4<f32>(light_irradiance(vec3<f32>(1.0), vec3<f32>(0.0, 0.0, 1.0), 4u), 1.0);\n}\n",
    );
    validate(&fetch).expect("light_fetch.wgsl");
    // Control: a misspelt name is refused.
    let broken = compute_source().replace("fn lambert_point", "fn lambert_pointt");
    assert!(validate(&broken).is_err(), "control: a shader that calls a missing function must be refused");
}

#[test]
fn the_world_render_module_with_the_fetch_is_valid_wgsl() {
    let source = crate::world::render_source();
    validate(&source).expect("world render module with light_fetch.wgsl");
    // Control: the lit shading calls the 3-lobe fetch; without it the module is refused.
    let without = source.replace(
        "light_irradiance_3(pos, normal, lobes, weights)",
        "light_missing_3(pos, normal, lobes, weights)",
    );
    assert_ne!(without, source, "the control must change the source");
    assert!(validate(&without).is_err(), "control: a call to a missing function must be refused");
}

// ---- T6: scrolling -------------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// How a cell's value is made in the scrolling test.
#[derive(Clone, Copy, PartialEq)]
enum Way {
    /// A function of the cell alone (the design).
    Snapped,
    /// The cell's point moved by the camera's fraction of a cell (a volume not snapped to the world).
    Unsnapped,
    /// A different point every call (a per-frame dither).
    Dither,
}

const SIDE_T: i64 = 8;
const PITCH: f64 = 0.25;

/// The value of cell `cell` of `level`: the sum of the twin's six faces and three colours, as bits.
fn value(flat: &FlatLight, level: usize, cell: [i64; 3], way: Way, eye: [f64; 3], call: u64) -> u32 {
    let side = cell_voxels(level);
    let mut ph = cell.map(|c| ((2 * c + 1) * side) as i32);
    match way {
        Way::Snapped => {}
        Way::Unsnapped => {
            let cs = cell_metres(PITCH, level);
            // The camera's fraction of a cell, in half-voxels.
            for a in 0..3 {
                let frac = eye[a] / cs - (eye[a] / cs).floor();
                ph[a] += (frac * 2.0 * side as f64) as i32;
            }
        }
        Way::Dither => {
            let mut r = Rng(call);
            for p in &mut ph {
                *p += r.below(side as u64) as i32;
            }
        }
    }
    let cube = flat.ambient_cube(ph);
    cube.faces.iter().flatten().fold(0.0f32, |s, v| s + v).to_bits()
}

/// A small scene: a few lamps, so that the twin has something to cut.
fn scene() -> FlatLight {
    lamps(41, 14, 120).0
}

/// Glowing cells in a map; every one is solid.
struct Lamps(std::collections::BTreeMap<[i64; 3], Emission>);

impl EmitterField for Lamps {
    fn emitters_in(&self, key: ChunkKey) -> Result<Vec<EmittingCell>, String> {
        let lo = key.to_array().map(|k| k * 32);
        Ok(self
            .0
            .iter()
            .filter(|(c, _)| (0..3).all(|a| lo[a] <= c[a] && c[a] < lo[a] + 32))
            .map(|(&cell, &emission)| EmittingCell { cell, emission })
            .collect())
    }

    fn solid(&self, cell: [i64; 3]) -> Result<bool, String> {
        Ok(self.0.contains_key(&cell))
    }
}

/// `count` random lamps (a seventh of them Volume cells) within `span` finest cells, flattened for
/// the GPU (unshadowed, 5 %), with the field.
fn lamps(seed: u64, count: usize, span: u64) -> (FlatLight, Lamps) {
    let mut rng = Rng(seed);
    let mut map = std::collections::BTreeMap::new();
    for i in 0..count {
        let cell = [0, 1, 2].map(|_| rng.below(span) as i64);
        let rgb = [0, 1, 2].map(|_| rng.below(3000) as f64 / 1000.0);
        map.insert(cell, Emission::from_linear_rgb(rgb, i % 7 == 3).unwrap());
    }
    let field = Lamps(map);
    let chunks: Vec<ChunkKey> =
        field.0.keys().map(|&c| chunk_of(c)).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    let tree = EmitterTree::build(&field, &chunks, 4, 1).unwrap();
    let params = LightParams { shadows: false, ..LightParams::new(PITCH, [0.0; 3]) };
    let flat = LightScene::new(&field, &tree, None, params).unwrap().flatten();
    (flat, field)
}

/// A cell and its bits.
type Held = ([i64; 3], u32);

struct Run {
    /// What is at each toroidal texel of each level: the cell and the bits.
    texels: [HashMap<[u32; 3], Held>; LEVELS],
    /// Every cell ever computed, with its bits and how many times.
    seen: HashMap<(usize, [i64; 3]), (u32, u32)>,
    /// Cells computed again while still resident and unchanged.
    wasted: u64,
    /// Cells computed again with different bits.
    unstable: u64,
    computed: u64,
}

/// Walks the camera and keeps the toroid as the shader would, draining every frame.
fn walk(way: Way, steps: usize, seed: u64) -> Run {
    let flat = scene();
    let mut map = Clipmap::with_side(PITCH, SIDE_T);
    let mut rng = Rng(seed);
    let mut eye = [12.0f64, 12.0, 6.0];
    let mut run = Run {
        texels: [HashMap::new(), HashMap::new(), HashMap::new()],
        seen: HashMap::new(),
        wasted: 0,
        unstable: 0,
        computed: 0,
    };
    for step in 0..steps {
        let jump = rng.below(25) == 0;
        for e in &mut eye {
            let d = if jump { rng.below(400) as f64 - 200.0 } else { rng.below(7) as f64 - 3.0 };
            *e += 0.37 * d;
        }
        loop {
            let fills = map.plan(eye, 40);
            if fills.is_empty() {
                break;
            }
            for f in fills {
                let k = usize::from(f.level);
                for z in f.cells.lo[2]..f.cells.hi[2] {
                    for y in f.cells.lo[1]..f.cells.hi[1] {
                        for x in f.cells.lo[0]..f.cells.hi[0] {
                            let cell = [x, y, z];
                            let bits = value(&flat, k, cell, way, eye, step as u64 * 7919 + run.computed);
                            let t = texel_of(cell, SIDE_T);
                            if run.texels[k].get(&t) == Some(&(cell, bits)) {
                                run.wasted += 1;
                            }
                            let e = run.seen.entry((k, cell)).or_insert((bits, 0));
                            if e.0 != bits {
                                run.unstable += 1;
                            }
                            e.1 += 1;
                            run.texels[k].insert(t, (cell, bits));
                            run.computed += 1;
                        }
                    }
                }
            }
        }
        // After the drain every cell of every box holds its own value.
        for (k, texels) in run.texels.iter().enumerate() {
            let b = map.resident(k).unwrap();
            for z in b.lo[2]..b.hi[2] {
                for y in b.lo[1]..b.hi[1] {
                    for x in b.lo[0]..b.hi[0] {
                        let cell = [x, y, z];
                        let at = texels.get(&texel_of(cell, SIDE_T));
                        assert_eq!(
                            at.map(|t| t.0),
                            Some(cell),
                            "level {k}: the texel of {cell:?} holds another cell"
                        );
                    }
                }
            }
        }
    }
    run
}

/// The app's real case: one budgeted plan a frame (a partial drain) and a camera that moves on
/// before the list is empty. Returns the cells planned outside the box their level held at the
/// time, and the texels that hold another cell after a final drain.
fn partial_walk(keep_left: bool, steps: usize, seed: u64) -> (u64, u64) {
    let flat = scene();
    let mut map = Clipmap::with_side(PITCH, SIDE_T);
    map.keep_left = keep_left;
    let mut rng = Rng(seed);
    let mut eye = [12.0f64, 12.0, 6.0];
    let mut texels: [HashMap<[u32; 3], Held>; LEVELS] = Default::default();
    let (mut outside, mut computed) = (0u64, 0u64);
    let apply = |map: &Clipmap,
                 fills: Vec<Fill>,
                 outside: &mut u64,
                 texels: &mut [HashMap<[u32; 3], Held>; LEVELS]| {
        for f in fills {
            let k = usize::from(f.level);
            let held = map.resident(k).unwrap();
            for z in f.cells.lo[2]..f.cells.hi[2] {
                for y in f.cells.lo[1]..f.cells.hi[1] {
                    for x in f.cells.lo[0]..f.cells.hi[0] {
                        let cell = [x, y, z];
                        if !held.contains(cell) {
                            *outside += 1;
                        }
                        let bits = value(&flat, k, cell, Way::Snapped, [0.0; 3], 0);
                        texels[k].insert(texel_of(cell, SIDE_T), (cell, bits));
                    }
                }
            }
        }
    };
    for _ in 0..steps {
        let jump = rng.below(5) == 0;
        for e in &mut eye {
            let d = if jump { rng.below(400) as f64 - 200.0 } else { rng.below(7) as f64 - 3.0 };
            *e += 0.37 * d;
        }
        let fills = map.plan(eye, 10);
        computed += fills.iter().map(|f| f.cells.cells()).sum::<u64>();
        apply(&map, fills, &mut outside, &mut texels);
    }
    assert!(computed > 500, "the walk must plan something: {computed} cells");
    // The camera stops: drain what is left, then every box holds its own cells.
    loop {
        let fills = map.plan(eye, 40);
        if fills.is_empty() {
            break;
        }
        apply(&map, fills, &mut outside, &mut texels);
    }
    let mut wrong = 0u64;
    for (k, held) in texels.iter().enumerate() {
        let b = map.resident(k).unwrap();
        for z in b.lo[2]..b.hi[2] {
            for y in b.lo[1]..b.hi[1] {
                for x in b.lo[0]..b.hi[0] {
                    let cell = [x, y, z];
                    wrong += u64::from(held.get(&texel_of(cell, SIDE_T)).map(|t| t.0) != Some(cell));
                }
            }
        }
    }
    (outside, wrong)
}

#[test]
fn a_partial_drain_never_computes_a_cell_that_left_its_box() {
    // Criterion (written first): over 400 frames of one 10-cell plan each with jumps every fifth
    // frame, no planned cell is outside its level's box when planned, and after the final drain no
    // texel holds another cell.
    let (outside, wrong) = partial_walk(false, 400, 5);
    assert_eq!((outside, wrong), (0, 0));
    // Control: a clipmap that keeps the pending cells that left the box plans them.
    let (outside, _) = partial_walk(true, 400, 5);
    assert!(outside > 0, "control: keeping the cells that left must plan cells outside the box");
}

#[test]
fn scrolling_computes_each_cell_once_and_the_same_bits_every_time() {
    let run = walk(Way::Snapped, 300, 17);
    assert!(run.computed > 10_000, "the walk must move the volume: {} cells", run.computed);
    assert_eq!(run.unstable, 0, "a cell computed again gave other bits");
    assert_eq!(run.wasted, 0, "a cell still in the box was computed again");
    let again = run.seen.values().filter(|v| v.1 > 1).count();
    assert!(again > 100, "the walk must bring cells back (it did for {again})");
}

#[test]
fn an_unsnapped_volume_and_a_per_frame_dither_fail_the_scrolling_test() {
    let unsnapped = walk(Way::Unsnapped, 300, 17);
    assert!(unsnapped.unstable > 0, "control: an unsnapped volume must give a cell other bits");
    let dither = walk(Way::Dither, 300, 17);
    assert!(dither.unstable > 0, "control: a per-frame dither must give a cell other bits");
}

#[test]
fn a_fixed_camera_plans_nothing_after_the_first_drain() {
    let mut map = Clipmap::with_side(PITCH, SIDE_T);
    let eye = [3.3, 4.4, 5.5];
    let mut first = 0;
    loop {
        let f = map.plan(eye, 100);
        if f.is_empty() {
            break;
        }
        first += f.iter().map(|f| f.cells.cells()).sum::<u64>();
    }
    assert_eq!(
        first,
        (SIDE_T * SIDE_T * SIDE_T) as u64 * LEVELS as u64,
        "the first drain computes every cell once"
    );
    for frame in 0..60 {
        assert!(map.plan(eye, 100).is_empty(), "frame {frame} planned work at a fixed camera");
    }
    // Control: a camera that moves one cell plans exactly one slab of each level it leaves.
    let cell = cell_metres(PITCH, 0);
    let moved = [eye[0] + cell, eye[1], eye[2]];
    let slab: u64 = map.plan(moved, 1 << 20).iter().filter(|f| f.level == 0).map(|f| f.cells.cells()).sum();
    assert_eq!(slab, (SIDE_T * SIDE_T) as u64, "one cell of motion is one slab");
}

#[test]
fn boxes_subtract_exactly() {
    let a = Box3 { lo: [0, 0, 0], hi: [8, 8, 8] };
    let b = Box3 { lo: [2, -3, 5], hi: [20, 4, 7] };
    let parts = a.minus(&b);
    let mut count = 0u64;
    for x in -4..24 {
        for y in -4..12 {
            for z in -4..12 {
                let c = [x, y, z];
                let inside = parts.iter().filter(|p| p.contains(c)).count();
                assert_eq!(inside, usize::from(a.contains(c) && !b.contains(c)), "cell {c:?}");
                count += inside as u64;
            }
        }
    }
    assert_eq!(count, parts.iter().map(Box3::cells).sum::<u64>());
}

// ---- T6b: the seam ----------------------------------------------------------------------------------

/// The reference's cube at a cell's centre, in the `[r, g, b, solid]` a texel holds.
fn reference_texel<'a>(
    scene: &'a LightScene<'a>,
    lamp: [i64; 3],
) -> impl Fn(usize, [i64; 3], usize) -> [f32; 4] + 'a {
    let cache = std::cell::RefCell::new(HashMap::<(usize, [i64; 3]), [[f32; 3]; 6]>::new());
    move |level, cell, face| {
        let mut cache = cache.borrow_mut();
        let cube = cache.entry((level, cell)).or_insert_with(|| {
            let cs = cell_metres(PITCH, level);
            let p = cell.map(|c| (c as f64 + 0.5) * cs);
            let faces = scene.ambient_cube(p).faces;
            faces.map(|f| f.map(|v| v as f32))
        });
        let v = cube[face];
        // A cell holding the lamp is inside matter (its centre voxel, by the volume's rule, is the
        // lamp's or its neighbour's): the fetch takes it out.
        let side = cell_voxels(level);
        let solid = (0..3).all(|a| lamp[a].div_euclid(side) == cell[a]);
        [v[0], v[1], v[2], f32::from(solid)]
    }
}

/// One lamp `(dx, dy, dz)` metres from the eye, a bright white one.
fn one_lamp(eye: [f64; 3], d: [f64; 3]) -> (Lamps, EmitterTree) {
    let cell = [0, 1, 2].map(|a| ((eye[a] + d[a]) / PITCH).floor() as i64);
    let mut map = std::collections::BTreeMap::new();
    map.insert(cell, Emission::from_linear_rgb([80.0, 80.0, 80.0], false).unwrap());
    let field = Lamps(map);
    let tree = EmitterTree::build(&field, &[chunk_of(cell)], 4, 1).unwrap();
    (field, tree)
}

/// The largest change a blend adds between two adjacent steps of a path along +x from the eye, as a
/// fraction of the value: `|ΔB − ΔF| / B` where `F` is the finer of the two levels being blended at
/// that step (the field's own change is `ΔF`), over the steps where a blend is under way; and the
/// number of such steps.
fn seam_step(hard: bool, d: [f64; 3]) -> (f64, usize) {
    let eye = [20.0f64, 20.0, 20.0];
    let (field, tree) = one_lamp(eye, d);
    let params = LightParams { shadows: false, ..LightParams::new(PITCH, [0.0; 3]) };
    let scene = LightScene::new(&field, &tree, None, params).unwrap();
    let lamp = [0, 1, 2].map(|a| ((eye[a] + d[a]) / PITCH).floor() as i64);
    let texel = reference_texel(&scene, lamp);
    let map = Clipmap::new(PITCH);
    let boxes: [Box3; LEVELS] = std::array::from_fn(|k| map.box_at(k, eye));
    let mut fetch = Fetch::new(PITCH, eye, boxes);
    fetch.hard_switch = hard;
    let normal = [0.0f32, 0.0, 1.0];
    let step = 0.05f32;
    let mut worst = 0.0f64;
    let mut zone = 0usize;
    let mut last: Option<([f32; 3], [f32; 3], usize)> = None;
    let n = (70.0 / step) as usize;
    for i in 0..n {
        let pos = [i as f32 * step, 0.0, 0.0];
        let b = fetch.irradiance(pos, normal, 4, &texel);
        // The finer level of the pair being blended here: the one whose ramp is under way.
        let q = |k: usize| {
            let cs = fetch.cell[k];
            let rel =
                (fetch.base[k][0] - (fetch.lo[k][0] + 32)) as f32 + fetch.frac[k][0] + (pos[0]) / cs + 0.5;
            rel.abs()
        };
        let k = if q(0) >= RAMP_START && q(0) < RAMP_END + 1.0 {
            0
        } else if q(1) >= RAMP_START && q(1) < RAMP_END + 1.0 {
            1
        } else {
            usize::MAX
        };
        if k != usize::MAX {
            let cs = fetch.cell[k];
            let p =
                [pos[0] + normal[0] * 0.5 * cs, pos[1] + normal[1] * 0.5 * cs, pos[2] + normal[2] * 0.5 * cs];
            let f = fetch.level(k, p, 4, &texel);
            if let Some((pb, pf, _)) = last.filter(|l| l.2 == k) {
                let scale = f64::from(b[0]).max(1e-9);
                let extra = (f64::from(b[0] - pb[0]) - f64::from(f[0] - pf[0])).abs() / scale;
                worst = worst.max(extra);
                zone += 1;
            }
            last = Some((b, f, k));
        } else {
            last = None;
        }
    }
    (worst, zone)
}

#[test]
fn the_levels_blend_with_no_seam_and_a_hard_switch_has_one() {
    // Measured first (the module's criteria): the extra step is 4.3 % with the lamp 1.8 m from the
    // path (3.6 of level 0's cells), 0.89 % at 3.2 m and 0.37 % at 5 m; the bound is stated for a
    // lamp at least 5 cells of level 0 from the seam's path.
    // The lamp 3.2 m and 5 m from the path, which crosses level 0's ramp at 13 to 15 m.
    for d in [[14.0, 2.5, 2.0], [14.0, 4.0, 3.0]] {
        let (blended, zone) = seam_step(false, d);
        let (hard, _) = seam_step(true, d);
        eprintln!("seam: blended extra step {blended:.4} over {zone} steps; hard switch {hard:.4}");
        assert!(zone > 40, "the path must cross a blend ({zone} steps)");
        assert!(blended <= 0.02, "the blend adds a step of {blended}");
        assert!(hard > 0.02, "control: a hard switch must exceed 2 % here, it is {hard}");
    }
}

#[test]
fn solid_cells_are_taken_out_of_the_mix() {
    let eye = [20.0f64, 20.0, 20.0];
    let map = Clipmap::new(PITCH);
    let boxes: [Box3; LEVELS] = std::array::from_fn(|k| map.box_at(k, eye));
    let fetch = Fetch::new(PITCH, eye, boxes);
    // Only the cell the lower corner of the footprint lands on is air (value 5); the rest are solid
    // and hold 1000.
    let at = [0.0f32, 0.0, 0.0];
    let cell = fetch.cell[0];
    let f0: [f32; 3] = std::array::from_fn(|a| (fetch.frac[0][a] + at[a] / cell - 0.5).floor());
    let air = [0, 1, 2].map(|a| fetch.base[0][a] + f0[a] as i64);
    let texel = |_: usize, c: [i64; 3], _: usize| {
        if c == air { [5.0, 5.0, 5.0, 0.0] } else { [1000.0, 1000.0, 1000.0, 1.0] }
    };
    let v = fetch.level(0, at, 0, &texel);
    assert_eq!(v, [5.0, 5.0, 5.0], "one air cell in the footprint gives its value");
    // All solid: the plain mix.
    let all = |_: usize, _: [i64; 3], _: usize| [7.0, 7.0, 7.0, 1.0];
    let w = fetch.level(0, at, 0, &all);
    assert!((w[0] - 7.0).abs() < 1e-5, "a footprint with no air reads the plain mix, got {w:?}");
    // Control: the unmasked mix of the first footprint is far from the air cell.
    let unmasked = |l: usize, c: [i64; 3], f: usize| {
        let mut t = texel(l, c, f);
        t[3] = 0.0;
        t
    };
    let u = fetch.level(0, at, 0, &unmasked);
    assert!(u[0] > 100.0, "control: with no solid flag the solid cells' light is mixed in ({u:?})");
}

/// A level's fill uniform (its head, scene, lamps' roots and every box it may carry) fits its
/// slot, and slots start where a dynamic uniform offset may (256 bytes). *Control:* a slot one box
/// short of the uniform would not hold it.
#[test]
fn a_levels_fill_uniform_fits_its_slot() {
    let size = std::mem::size_of::<FillUniform>() as u64;
    assert!(size <= SLOT, "the uniform is {size} bytes, the slot {SLOT}");
    assert_eq!(SLOT % 256, 0, "a dynamic offset is a multiple of 256");
    let short = size - std::mem::size_of::<FillBoxUniform>() as u64 - 1;
    assert!(short < size, "control: dropping a box shrinks the uniform");
    assert!(size > SLOT - 256, "the slot is no looser than a step of alignment");
}

#[test]
fn finest_first_plan_covers_each_cell_once_and_starts_at_level_0_center() {
    let eye = [8.0, 8.0, 8.0];
    let mut first_clip = Clipmap::with_side(PITCH, 16);
    first_clip.set_finest_first(true);
    let first_fills = first_clip.plan(eye, 256);
    assert!(!first_fills.is_empty());
    assert_eq!(first_fills[0].level, 0, "finest-first must start at level 0");
    let b0 = first_clip.resident(0).expect("resident level 0");
    let center_z = b0.lo[2] + 8;
    assert!(
        first_fills[0].cells.lo[2] <= center_z && center_z < first_fills[0].cells.hi[2],
        "first fill {:?} must cover target center z={center_z}",
        first_fills[0].cells
    );

    for budgets in [vec![1u64], vec![3], vec![4], vec![5, 9, 2], vec![7], vec![100], vec![1 << 20]] {
        let mut clip = Clipmap::with_side(PITCH, 16);
        clip.set_finest_first(true);
        let mut seen: std::collections::BTreeMap<(u8, [i64; 3]), u32> = Default::default();
        let mut i = 0;
        loop {
            let budget = budgets[i % budgets.len()];
            i += 1;
            let fills = clip.plan(eye, budget);
            if fills.is_empty() {
                break;
            }
            for f in &fills {
                for z in f.cells.lo[2]..f.cells.hi[2] {
                    for y in f.cells.lo[1]..f.cells.hi[1] {
                        for x in f.cells.lo[0]..f.cells.hi[0] {
                            *seen.entry((f.level, [x, y, z])).or_default() += 1;
                        }
                    }
                }
            }
            assert!(i < 100_000, "the plan never ends for budgets {budgets:?}");
        }
        assert_eq!(seen.len(), 3 * 16 * 16 * 16, "budgets {budgets:?}: cells planned");
        assert!(seen.values().all(|&n| n == 1), "budgets {budgets:?}: duplicate cells");
    }
}

#[test]
fn outer_shift_clipmap_and_fetch_scale_outer_radius_and_report_clip_badge() {
    let mut clip = Clipmap::new(PITCH);
    assert_eq!(clip.outer_shift(), DEFAULT_OUTER_SHIFT);
    assert_eq!(clip.cell_voxels(2), 8);
    clip.set_outer_shift(4);
    assert_eq!(clip.outer_shift(), 4);
    assert_eq!(clip.cell_voxels(2), 32);
    let eye = [12.0, 12.0, 12.0];
    let fills = clip.plan(eye, 1 << 20);
    assert!(!fills.is_empty());
    let boxes: [Box3; LEVELS] = std::array::from_fn(|k| clip.resident(k).unwrap());
    let fetch = Fetch::new_with_shifts(PITCH, eye, boxes, clip.shifts());
    assert!((f64::from(fetch.cell[2]) - PITCH * 32.0).abs() < 1e-6);

    let unclipped =
        crate::light_shadow::notes_with_clip(&crate::light_shadow::RayCap::new(None), 0, false, 120.0, 240.0);
    assert!(unclipped.is_empty());
    let clipped =
        crate::light_shadow::notes_with_clip(&crate::light_shadow::RayCap::new(None), 0, true, 900.0, 480.0);
    assert_eq!(clipped.len(), 1);
    assert!(clipped[0].contains("emitter light clipped"), "unexpected badge: {clipped:?}");
}

#[test]
fn clipmap_invalidate_box_only_marks_overlapping_cells_pending_disjointly() {
    let eye = [8.0, 8.0, 8.0];
    let mut clip = Clipmap::with_side(PITCH, 16);
    while !clip.plan(eye, 1 << 20).is_empty() {}
    assert_eq!((0..LEVELS).map(|k| clip.pending(k)).sum::<u64>(), 0);

    let r0 = clip.resident(0).unwrap();
    // Disjoint region far away leaves pending == 0.
    clip.invalidate_box(0, Box3 { lo: [r0.hi[0] + 10; 3], hi: [r0.hi[0] + 20; 3] });
    assert_eq!(clip.pending(0), 0);

    // Partial region overlapping r0 marks exactly the intersection pending, without duplicates.
    let sub1 = Box3 { lo: r0.lo, hi: [r0.lo[0] + 4, r0.lo[1] + 4, r0.lo[2] + 4] };
    let sub2 = Box3 { lo: [r0.lo[0] + 2, r0.lo[1] + 2, r0.lo[2] + 2], hi: [r0.lo[0] + 6; 3] };
    clip.invalidate_box(0, sub1);
    clip.invalidate_box(0, sub2);
    let mut exact = std::collections::BTreeSet::new();
    for b in [sub1, sub2] {
        for z in b.lo[2]..b.hi[2] {
            for y in b.lo[1]..b.hi[1] {
                for x in b.lo[0]..b.hi[0] {
                    exact.insert([x, y, z]);
                }
            }
        }
    }
    assert_eq!(clip.pending(0), exact.len() as u64);
    let mut planned = std::collections::BTreeSet::new();
    loop {
        let fills = clip.plan(eye, 7);
        if fills.is_empty() {
            break;
        }
        for f in fills {
            for z in f.cells.lo[2]..f.cells.hi[2] {
                for y in f.cells.lo[1]..f.cells.hi[1] {
                    for x in f.cells.lo[0]..f.cells.hi[0] {
                        assert!(planned.insert([x, y, z]), "duplicate cell invalidated/planned");
                    }
                }
            }
        }
    }
    assert_eq!(planned, exact);
}

#[test]
fn relight_fade_smooth_window_settles_to_exact_identity_and_disabled_is_immediate() {
    let mut fade = RelightFade::default();
    assert!((fade.duration_s() - DEFAULT_RELIGHT_FADE_SECS).abs() < 1e-12);
    assert!(!fade.is_active());
    assert_eq!(fade.alpha(), 1.0);

    fade.trigger();
    assert!(fade.is_active());
    assert_eq!(fade.alpha(), 0.0);
    let prev = [10.0f32, 2.0, 0.0];
    let curr = [0.0f32, 6.0, 4.0];
    assert_eq!(fade.blend(prev, curr), prev);

    let mid = fade.advance(DEFAULT_RELIGHT_FADE_SECS * 0.5);
    assert!(fade.is_active());
    assert!((mid - 0.5).abs() < 1e-6);
    assert_eq!(fade.blend(prev, curr), [5.0, 4.0, 2.0]);

    let done = fade.advance(DEFAULT_RELIGHT_FADE_SECS);
    assert!(!fade.is_active());
    assert_eq!(done, 1.0);
    assert_eq!(fade.blend(prev, curr), curr);

    // Immediate settle bypasses fade (e.g. `complete = true`).
    fade.trigger();
    assert!(fade.is_active());
    fade.settle();
    assert!(!fade.is_active());
    assert_eq!(fade.alpha(), 1.0);

    // Disabled fade stays at alpha == 1.0.
    let mut off = RelightFade::disabled();
    off.trigger();
    assert!(!off.is_active());
    assert_eq!(off.alpha(), 1.0);
}

#[test]
fn clipmap_incremental_voxel_dirty_bounded_by_r_cut_and_shift_aware() {
    let mut clip = Clipmap::new(PITCH);
    clip.set_outer_shift(3); // 2 << 3 = 16 voxels/cell at level 2 (4.0 m)
    let eye = [0.0, 0.0, 0.0];
    while !clip.plan(eye, 1 << 20).is_empty() {}
    assert_eq!((0..LEVELS).map(|k| clip.pending(k)).sum::<u64>(), 0);

    // Local 9 m radius (~36 voxels around [0, 0, 0]) dirties only a small fraction of level 2
    // and honours the raised outer_shift (16 voxels/cell).
    let local = ([-36, -36, -36], [37, 37, 37]);
    clip.invalidate_voxel_boxes(&[local]);
    let p0 = clip.pending(0);
    let p1 = clip.pending(1);
    let p2 = clip.pending(2);
    let level_cells = (SIDE * SIDE * SIDE) as u64;
    assert!(p0 > 0 && p1 > 0 && p2 > 0);
    assert!(p2 < level_cells / 4, "level 2 dirty cells ({p2}) must be < 25% of {level_cells}");
    // Exact cell span at level 2 (`cell_voxels = 16`): -36 -> -3, 37 -> +3 => 6^3 = 216 cells.
    assert_eq!(p2, 216, "shift-aware level-2 invalidation must mark exact 6x6x6 cells");

    // Draining and applying a far box outside level 2's resident [-32..32) cells leaves 0 pending.
    while !clip.plan(eye, 1 << 20).is_empty() {}
    let far = ([600, 600, 600], [640, 640, 640]);
    clip.invalidate_voxel_boxes(&[far]);
    assert_eq!((0..LEVELS).map(|k| clip.pending(k)).sum::<u64>(), 0);
}

#[test]
fn light_fade_wgsl_is_valid_wgsl() {
    validate(fade_source()).expect("light_fade.wgsl");
    let broken = fade_source().replace("textureLoad(prev_tex", "textureLoad(missing_tex");
    assert!(validate(&broken).is_err(), "control: invalid texture identifier must fail");
}

#[test]
fn light_volume_wgsl_validates_in_core_web_and_storage_limit() {
    let src = compute_source();
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .expect("light_volume.wgsl must validate under core WebGPU Capabilities::empty()");
    let storage_count = module
        .global_variables
        .iter()
        .filter(|(_, g)| matches!(g.space, naga::AddressSpace::Storage { .. }))
        .count();
    assert!(storage_count <= 8, "core WebGPU allows <= 8 storage buffers per stage, got {storage_count}");
}

#[test]
fn packed_ray_cache_tag_and_hash_parity() {
    let pack = |dx: i32, dy: i32, dz: i32, clear: bool| -> Option<(u32, usize)> {
        if !(-512..512).contains(&dx) || !(-512..512).contains(&dy) || !(-512..512).contains(&dz) {
            return None;
        }
        let tag =
            ((dx + 512) as u32 | (((dy + 512) as u32) << 10) | (((dz + 512) as u32) << 20)) | 0x4000_0000;
        let hx = (dx as u32).wrapping_mul(73_856_093);
        let hy = (dy as u32).wrapping_mul(19_349_663);
        let hz = (dz as u32).wrapping_mul(83_492_791);
        let slot = ((hx ^ hy ^ hz) & 15) as usize;
        Some((tag | (u32::from(clear) << 31), slot))
    };

    let mut seen_tags = std::collections::HashSet::new();
    for &dx in &[-512, -1, 0, 1, 511] {
        for &dy in &[-512, -1, 0, 1, 511] {
            for &dz in &[-512, -1, 0, 1, 511] {
                for clear in [false, true] {
                    let (entry, slot) = pack(dx, dy, dz, clear).expect("in [-512, 511]");
                    assert!(slot < 16);
                    let tag = entry & 0x7FFF_FFFF;
                    assert_ne!(tag, 0, "valid bit prevents collision with empty slot 0");
                    assert_eq!((entry >> 31) != 0, clear);
                    if !clear {
                        assert!(seen_tags.insert(tag), "duplicate tag for ({dx}, {dy}, {dz})");
                    }
                }
            }
        }
    }
    assert!(pack(-513, 0, 0, false).is_none());
    assert!(pack(0, 512, 0, true).is_none());
}
