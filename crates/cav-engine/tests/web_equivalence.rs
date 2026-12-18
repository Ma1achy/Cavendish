//! The engine's numbers in a browser build equal the native ones (`docs/slices/S17.md` §2).
//!
//! One function, [`numbers`], drives the engine as a client does (load a dev scene, settle, ask
//! for the signal, the reading under a playhead and a periodogram) and lists every number it
//! got back. `cargo xtask web` runs it twice:
//!
//! 1. natively, as the ignored test `web_equivalence_native_numbers`, which writes the numbers'
//!    bit patterns to the file `CAV_WEB_EQUIVALENCE` names;
//! 2. compiled for `wasm32-unknown-unknown` with that file built in, under wasm-bindgen's test
//!    runner in Node.js (`wasm_equals_native`), which works the numbers out again there and holds
//!    them to the native ones.
//!
//! The wasm run is the web build's engine: its forward stage runs from `poll` with no threads
//! (`forward/inline.rs`), its clock is `web_time`, its maths is the wasm target's. It is not the
//! browser's WebGPU, which computes nothing yet (S5 moves gravity to the GPU; that needs a
//! browser-driven test then).
//!
//! Natively, outside `cargo xtask web`, the ignored test is not run, so `quick` pays nothing.

use std::time::Duration;

use cav_engine::{ChannelName, Command, Engine, Query, Reply};
use cav_sim::{SceneSpec, dev};

/// How long the engine may take to settle a scene, natively or in Node.js.
const PATIENCE: Duration = Duration::from_secs(600);

/// The scenes compared: a point mass, a voxel sphere (the cube kernel) and an oscillator's comb
/// (the Lomb–Scargle or FFT periodogram), and a box in the world volume (its chunks, read through
/// the cube kernel; S4).
fn scenes() -> Vec<SceneSpec> {
    vec![dev::point(), dev::sphere(), dev::comb(), dev::world_box(), periodic_laws()]
}

/// Row C4's scene: one tower and a body on each periodic law of S29 (`Linear`, `Circular`,
/// `Modes`, a `Pendulum` and a `Sphere` motion, a turned voxel cube on `Spin`, and the motion trees'
/// `Path`, `Repeat` and eased `Warp`), all at
/// frequencies whose phases the portable sine places, so every label of it is held to the bit.
fn periodic_laws() -> SceneSpec {
    use cav_sim::{BodySpec, ModeSpec, Motion, Orientation, ShapeKind, ShapeSpec};
    let mut scene = dev::void();
    scene.name = "periodic-laws".into();
    scene.array.towers = vec![cav_sim::TowerSpec::at("tower 1", [0.0, 0.0, 0.0])];
    scene.duration = 12.0;
    let at = [2.0, 0.0, 1.0];
    let moving = |label: &str, motion| BodySpec::moving(label, 1.0, motion);
    scene.bodies = vec![
        moving(
            "linear",
            Motion::Linear { centre: at, amplitude: [0.2, 0.1, 0.3], frequency: 0.25, phase: 90.0 },
        ),
        moving(
            "circular",
            Motion::Circular {
                centre: at,
                u: [0.3, 0.0, 0.0],
                v: [0.0, 0.0, 0.3],
                frequency: 0.3,
                phase: 30.0,
            },
        ),
        moving(
            "modes",
            Motion::Modes {
                centre: at,
                amplitude: [0.2, 0.1, 0.3],
                modes: vec![
                    ModeSpec { frequency: 0.25, scale: 1.0, phase: 0.0 },
                    ModeSpec { frequency: 0.7, scale: 0.5, phase: 45.0 },
                ],
            },
        ),
        moving(
            "pendulum",
            Motion::Pendulum { pivot: [-2.0, 0.0, 3.0], length: 2.0, major: 0.4, minor: 0.2, azimuth: 20.0 },
        ),
        moving(
            "sphere",
            Motion::Sphere {
                centre: [0.0, 2.0, 1.0],
                radius: 0.5,
                tilt: 30.0,
                tilt_frequency: 0.2,
                spin_frequency: 0.1,
            },
        ),
    ];
    // The motion trees (TASK-S6-10): a path with rounded corners and a ramp (its arcs by the portable
    // sine and its corner angles by `√` and the portable arctangent), a repeat of keys, and an
    // eased warp of a pass (the easing a cubic polynomial), so that their labels are held to the
    // bit in the page too.
    let point = |x: f64, y: f64, z: f64| cav_sim::Point([x, y, z]);
    scene.bodies.extend([
        moving(
            "path",
            Motion::Path {
                points: vec![
                    point(1.0, 1.5, 1.0),
                    point(3.0, 1.5, 1.0),
                    point(3.0, 2.5, 1.5),
                    point(1.0, 2.5, 1.0),
                ],
                curve: cav_sim::CurveKind::Polyline,
                corners: 0.3,
                speed: 1.2,
                ramp: 0.5,
                start: 1.0,
            },
        ),
        moving(
            "repeat",
            Motion::Repeat {
                period: 4.0,
                motion: Box::new(Motion::Keys {
                    keys: vec![
                        cav_sim::Key { t: 0.0, at: [-2.0, 1.0, 1.0] },
                        cav_sim::Key { t: 1.0, at: [-2.3, 1.2, 1.1] },
                        cav_sim::Key { t: 3.0, at: [-1.8, 0.8, 1.2] },
                        cav_sim::Key { t: 4.0, at: [-2.0, 1.0, 1.0] },
                    ],
                    between: cav_sim::Between::Cubic,
                }),
            },
        ),
        moving(
            "eased",
            Motion::Warp {
                map: cav_sim::TimeMap::Eased { from: 2.0, until: 8.0, ease: cav_sim::Ease::Smoothstep },
                motion: Box::new(Motion::Pass {
                    from: [0.0, -2.0, 1.0],
                    to: [0.0, 2.0, 1.0],
                    start: 2.0,
                    speed: 0.8,
                }),
            },
        ),
    ]);
    let mut cube = BodySpec::shaped(
        "spinning",
        5.0,
        ShapeSpec::new(ShapeKind::Cuboid { size: [0.4, 0.2, 0.1] }, 0.05, 1),
        Motion::Static { position: [0.0, -2.0, 1.0] },
    );
    cube.orientation =
        Some(Orientation::Spin { axis: [0.0, 0.0, 1.0], frequency: 0.15, phase: 10.0, pivot: [0.0; 3] });
    scene.bodies.push(cube);
    scene
}

/// Every number the engine gives a client for each scene, labelled `scene/what`.
fn numbers() -> Vec<(String, Vec<f64>)> {
    let mut out = Vec::new();
    for scene in scenes() {
        let name = scene.name.clone();
        let mut engine = Engine::new();
        engine.apply(Command::load(scene)).expect("a dev scene loads");
        engine.apply(Command::Seek(cav_core::time::Time::from_seconds(1.0))).expect("a seek");
        assert!(engine.settle(PATIENCE), "{name}: not settled in {PATIENCE:?}");
        let (_, signal) = engine.signal();
        let signal = signal.expect("a settled scene has a signal");
        out.push((format!("{name}/signal.lower"), signal.lower.clone()));
        out.push((format!("{name}/signal.upper"), signal.upper.clone()));
        out.push((format!("{name}/signal.gradiometer"), signal.gradiometer.clone()));
        out.push((format!("{name}/signal.clock"), signal.clock.iter().map(|t| t.seconds()).collect()));
        let Ok(Reply::Reading(reading)) =
            engine.query(&Query::Reading(Some(cav_core::time::Time::from_seconds(1.0))))
        else {
            panic!("{name}: no reading")
        };
        let phases = reading.towers.iter().flat_map(|t| [t.lower, t.upper, t.gradiometer]).collect();
        out.push((format!("{name}/reading@1s"), phases));
        let asked = Query::Periodogram { tower: 1, channel: ChannelName::Gradiometer, compared: false };
        let Ok(Reply::Periodogram(periodogram)) = engine.query(&asked) else {
            panic!("{name}: no periodogram")
        };
        out.push((format!("{name}/periodogram.frequencies"), periodogram.frequencies));
        out.push((format!("{name}/periodogram.power"), periodogram.power));
    }
    out.extend(trig());
    out.extend(recipe());
    out.extend(saved_world());
    out
}

/// The portable trigonometry (`cav_core::trig`, C7 of `docs/slices/S29.md`): a digest of
/// `sin_cos_turns` at 10⁶ points over a turn and at whole turns up to 2⁵¹ plus a fraction (FNV-1a
/// over the bits, its two halves as exact numbers), and every thousandth pair itself, so a
/// difference says where. Held to the bit: it uses no maths library.
fn trig() -> Vec<(String, Vec<f64>)> {
    let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
    let mut sample = Vec::new();
    let large = [1e3, 1e9, 2f64.powi(40), 2f64.powi(51)].into_iter().flat_map(|n| [n + 0.1, -(n + 0.3)]);
    let points = (0..1_000_000).map(|i| f64::from(i) * 1e-6).chain(large);
    for (i, x) in points.enumerate() {
        let (s, c) = cav_core::trig::sin_cos_turns(x);
        for v in [s, c] {
            for byte in v.to_bits().to_le_bytes() {
                digest = (digest ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        if i % 1000 == 0 {
            sample.extend([s, c]);
        }
    }
    let halves = vec![(digest >> 32) as f64, (digest & 0xffff_ffff) as f64];
    vec![("trig/sin_cos_turns.digest".to_owned(), halves), ("trig/sin_cos_turns.sample".to_owned(), sample)]
}

/// The recipe's generated world (`cav_core::recipe`, row K4 of `docs/slices/S25.md`): the digest
/// of the reference recipe's expression at 4,096 points, and a digest of the chunks it makes (every
/// leaf's key, level, count and material, and each palette) over a region of 5 × 5 × 3 chunks on a
/// dyadic grid and on a 10 cm one. Held to the bit: the generator uses only integers and exactly
/// rounded operations and the portable sine, so the page makes the same chunks.
fn recipe() -> Vec<(String, Vec<f64>)> {
    use cav_core::Vec3;
    use cav_core::recipe::{Generator, reference_digest, reference_recipe};
    use cav_core::voxel::world::{ChunkKey, WorldGrid};
    let halves = |digest: u64| vec![(digest >> 32) as f64, (digest & 0xffff_ffff) as f64];
    let generator = Generator::new(&reference_recipe()).expect("the reference recipe is valid");
    let mut out = vec![("recipe/reference.digest".to_owned(), halves(reference_digest()))];
    for (name, pitch) in [("dyadic", 0.25), ("tenth", 0.1)] {
        let grid = WorldGrid { origin: Vec3::new(0.0, 0.0, 0.0), pitch, supersample: 2 };
        let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
        let mut held = 0.0;
        for z in -1..=1 {
            for y in -2..=2 {
                for x in -2..=2 {
                    let key = ChunkKey::new(x, y, z);
                    let Some(chunk) = generator.chunk(&grid, key).expect("a chunk") else { continue };
                    held += 1.0;
                    let mut feed = |v: u64| {
                        for byte in v.to_le_bytes() {
                            digest = (digest ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
                        }
                    };
                    for v in key.to_array() {
                        feed(v as u64);
                    }
                    for leaf in &chunk.tree.leaves {
                        feed(
                            u64::from(leaf.key) << 32
                                | u64::from(leaf.level) << 16
                                | u64::from(leaf.count) << 8
                                | u64::from(leaf.material),
                        );
                    }
                    for m in &chunk.palette {
                        feed(u64::from(*m));
                    }
                }
            }
        }
        assert!(held >= 20.0, "{name}: only {held} chunks hold matter");
        out.push((format!("recipe/{name}.chunks.digest"), halves(digest)));
        out.push((format!("recipe/{name}.chunks.held"), vec![held]));
    }
    out
}

/// Saved worlds as recipe + sparse edit delta (`cav_engine::world`, row K6 of `docs/slices/S25.md`):
/// canonical `"CAVW"` byte digest, content hash, and reloaded chunk digest on both targets.
fn saved_world() -> Vec<(String, Vec<f64>)> {
    use cav_core::recipe::{Expr, Layer, Recipe};
    use cav_core::voxel::world::ChunkKey;
    use cav_engine::world::{SavedWorld, decode_saved_world, encode_saved_world};
    use cav_sim::world::{BaseSpec, LodSpec, MaterialSpec, RecipeSpec, StreamSpec, WorldReadSpec, WorldSpec};

    let halves = |digest: u64| vec![(digest >> 32) as f64, (digest & 0xffff_ffff) as f64];
    let core = Recipe {
        seed: 0x0524_0007,
        layers: vec![Layer::HeightField {
            material: 0,
            lo: [-32.0, -32.0],
            hi: [32.0, 32.0],
            bottom: -4.0,
            height: Expr::Add(
                Box::new(Expr::Const(1.0)),
                Box::new(Expr::Value { spacing_log2: 2, amplitude: 1.25, salt: 7 }),
            ),
        }],
    };
    let spec = WorldSpec {
        pitch: 0.5,
        supersample: 2,
        origin: [0.0, 0.0, 0.0],
        materials: vec![
            MaterialSpec::plain("rock", 2650.0, "#8c8c91"),
            MaterialSpec::plain("brick", 2200.0, "#b45a4b"),
        ],
        pieces: Vec::new(),
        stream: StreamSpec::default(),
        read: WorldReadSpec::default(),
        lod: LodSpec::default(),
        base: BaseSpec::Patch,
        recipe: Some(RecipeSpec::from(&core)),
        hills_frame: [0.0; 2],
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let mut saved = SavedWorld::new(spec).expect("valid saved world");
    saved.fill_cells([2, 2, 0], [5, 5, 3], Some((8, 1))).expect("edit cells");
    saved.set_cell([-10, 8, -1], None).expect("carve cell");
    let bytes = encode_saved_world(&saved).expect("encode saved world");
    let reloaded = decode_saved_world(&bytes).expect("decode saved world");
    assert_eq!(reloaded.content_hash(), saved.content_hash());
    let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &bytes {
        digest = (digest ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    let world = reloaded.to_world();
    let sample_chunk = world.chunk(ChunkKey::new(0, 0, 0)).expect("chunk").expect("matter");
    let geomorph_bits: Vec<f64> = {
        use cav_core::voxel::coarse::mesh::{
            GPU_PACKED_WORDS, evaluate_packed_vertex, morph_factor_for_end_cells,
        };
        let eye = [-12.5f32, 7.25f32, 3.75f32];
        let scale = 1318.0f32;
        let mut vals = Vec::with_capacity(16);
        for step in [0u32, 300, 325, 350, 375, 400] {
            let dist = (step as f32 / 400.0f32) * 660.0f32;
            let pos = [eye[0] + 0.6f32 * dist, eye[1] - 0.48f32 * dist, eye[2] + 0.64f32 * dist];
            let m = morph_factor_for_end_cells(pos, eye, 0.4f32, scale, 1.25f32);
            vals.push(f64::from(m.to_bits()));
        }
        let words: [u32; GPU_PACKED_WORDS] = [
            0.25f32.to_bits(),
            (-0.125f32).to_bits(),
            14.5f32.to_bits(),
            0x8080_8080,
            0x10c8_c8c8, // anchor_hi bit 0 set
            (-0.375f32).to_bits(),
            0.5f32.to_bits(),
            15.25f32.to_bits(),
            0x02b4_b4b4, // face_mask +X
            170u32 | (85u32 << 8) | (1u32 << 16),
            1.25f32.to_bits(),
        ];
        let (p_eval, m_eval) = evaluate_packed_vertex(
            &words,
            [-6.4f32, -7.13, -3.41, 0.4],
            [6.4f32, 5.67, 9.39],
            [-220.0f32, 7.25, 3.75],
            scale,
            0,
            0,
            None,
            false,
        );
        for c in p_eval {
            vals.push(f64::from(c.to_bits()));
        }
        vals.push(f64::from(m_eval.to_bits()));
        vals
    };
    vec![
        ("saved_world/bytes.digest".to_owned(), halves(digest)),
        ("saved_world/content.hash".to_owned(), halves(reloaded.content_hash())),
        (
            "saved_world/chunk_0_0_0.leaves".to_owned(),
            vec![bytes.len() as f64, sample_chunk.tree.leaves.len() as f64],
        ),
        ("geomorph/morph_and_vertex_bits".to_owned(), geomorph_bits),
    ]
}

/// The numbers as text: one line `label index bits` a number, bits in hexadecimal.
fn as_text(numbers: &[(String, Vec<f64>)]) -> String {
    let mut text = String::new();
    for (label, values) in numbers {
        for (index, value) in values.iter().enumerate() {
            text.push_str(&format!("{label} {index} {:016x}\n", value.to_bits()));
        }
    }
    text
}

/// What a comparison found: how many numbers, how many to the bit, which labels differ, and how
/// far (relative to the largest magnitude under the label), split by whether the label's
/// arithmetic goes through the maths library ([`THROUGH_LIBM`]).
#[derive(Debug, Default, PartialEq)]
struct Found {
    numbers: usize,
    same_bits: usize,
    /// The largest difference under a label of [`THROUGH_LIBM`].
    worst: f64,
    worst_at: String,
    /// Each label with numbers that differ in their bits, and how many.
    differing: Vec<(String, usize)>,
    /// The first number that differs under a label *not* in [`THROUGH_LIBM`]: where the
    /// arithmetic is the same, one bit is a failure.
    changed_bit: Option<String>,
    faults: Vec<String>,
}

impl Found {
    /// Whether the comparison holds: no fault, no bit changed outside [`THROUGH_LIBM`], and the
    /// labels in it within [`TOLERANCE`].
    fn holds(&self) -> bool {
        self.faults.is_empty() && self.changed_bit.is_none() && self.worst <= TOLERANCE
    }
}

/// The labels whose numbers go through `sin`, `cos`, `exp` or `log`, and so may differ in their
/// last bits (wasm takes Rust's own maths library, native the platform's). Since TASK-S6-12 /
/// TASK-S29-04 (`docs/slices/S29.md` §3, row C8) every motion's phase is reduced in turns
/// (`cav_core::time::turns`) and placed by the portable sine (`cav_core::trig`, `+ − ×` only), so
/// `comb`'s signal channels and the reading under the playhead are held to the bit, as is every
/// label of the new scenes but one kind. **What is left:** a periodogram's power, whose FFT
/// takes its twiddles from `Complex::unit` (`cav_core::spectrum`), the platform's `f64::sin_cos`:
/// measured on Windows in TASK-S6-12's review, 500 of `comb`'s and 3 of `periodic-laws`' powers
/// differ (bins whose power is at the rounding level, e.g. `comb`'s bin 0: 1.13e-34 natively,
/// 1.23e-34 in wasm), so they are held to [`TOLERANCE`] of the largest power. (The task had taken the twiddles
/// to be portable; on Windows they are not.) A label is added here only with a line in the slice
/// notes saying which function it goes through.
const THROUGH_LIBM: [&str; 2] = ["comb/periodogram.power", "periodic-laws/periodogram.power"];

/// Holds `ours` to `theirs` (as [`as_text`] writes them).
fn compare(ours: &[(String, Vec<f64>)], theirs: &str) -> Found {
    let mut found = Found::default();
    let mut lines = theirs.lines();
    for (label, values) in ours {
        let scale = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let through_libm = THROUGH_LIBM.contains(&label.as_str());
        for (index, value) in values.iter().enumerate() {
            found.numbers += 1;
            let Some(line) = lines.next() else {
                found.faults.push(format!("{label} {index}: the native list has ended"));
                return found;
            };
            let mut parts = line.split(' ');
            let (Some(their_label), Some(their_index), Some(bits)) =
                (parts.next(), parts.next(), parts.next())
            else {
                found.faults.push(format!("`{line}` is not `label index bits`"));
                return found;
            };
            if their_label != label || their_index != index.to_string() {
                found
                    .faults
                    .push(format!("{label} {index}: the native list has {their_label} {their_index}"));
                return found;
            }
            let theirs = f64::from_bits(u64::from_str_radix(bits, 16).unwrap_or(u64::MAX));
            if theirs.to_bits() == value.to_bits() {
                found.same_bits += 1;
                continue;
            }
            match found.differing.last_mut() {
                Some((last, count)) if last == label => *count += 1,
                _ => found.differing.push((label.clone(), 1)),
            }
            if !through_libm {
                found.changed_bit.get_or_insert_with(|| format!("{label} {index}: {value:e} vs {theirs:e}"));
                continue;
            }
            let relative = if scale > 0.0 { (theirs - value).abs() / scale } else { f64::INFINITY };
            // A NaN on one side only is as far apart as numbers can be.
            let relative = if relative.is_nan() { f64::INFINITY } else { relative };
            if relative > found.worst {
                (found.worst, found.worst_at) =
                    (relative, format!("{label} {index}: {value:e} vs {theirs:e}"));
            }
        }
    }
    if lines.next().is_some() {
        found.faults.push("the native list has more numbers than this one".into());
    }
    found
}

/// The tolerance under a label of [`THROUGH_LIBM`]: a difference relative to the largest number
/// under the same label. wasm and x86-64 both round every operation as IEEE 754 says and neither
/// fuses a multiply and an add here, so elsewhere the arithmetic is the same and is held to the
/// bit; a last-bit difference out of `sin` may grow through a sum or an FFT. 1e-12 of the largest
/// phase is far below a microradian.
const TOLERANCE: f64 = 1e-12;

#[test]
fn the_comparison_finds_a_changed_bit() {
    // Control arm for the wasm test. A list compared with itself holds, every bit the same.
    let ours = vec![
        ("a/x".to_owned(), vec![1.0, -2.5, 3.25e-9]),
        ("comb/periodogram.power".to_owned(), vec![0.0, 7.0]),
    ];
    let same = compare(&ours, &as_text(&ours));
    assert_eq!((same.numbers, same.same_bits, same.worst, same.faults.len()), (5, 5, 0.0, 0));
    assert!(same.holds());
    // One number moved by its last bit: found, named, and the comparison FAILS, under any label
    // outside THROUGH_LIBM. `comb`'s signal was exempt until the oscillator went through the
    // portable sine: now a last bit under it fails too (the control the row C8 asks for: put one
    // oscillator back through `f64::cos` and its labels are on this list again).
    let ours = vec![
        ("a/x".to_owned(), vec![1.0, -2.5, 3.25e-9]),
        ("comb/signal.gradiometer".to_owned(), vec![0.0_f64, 7.0]),
    ];
    for (label, index) in [("a/x", 1), ("comb/signal.gradiometer", 1)] {
        let mut moved = ours.clone();
        let slot = moved.iter().position(|(l, _)| l == label).unwrap();
        let bits = moved[slot].1[index].to_bits();
        moved[slot].1[index] = f64::from_bits(bits + 1);
        let found = compare(&ours, &as_text(&moved));
        assert_eq!(found.same_bits, 4, "{label}");
        assert_eq!(found.differing, vec![(label.to_owned(), 1)]);
        assert!(
            found.changed_bit.as_deref().is_some_and(|at| at.starts_with(&format!("{label} {index}:"))),
            "{found:?}"
        );
        assert!(!found.holds(), "a last-bit change must fail under {label}: {found:?}");
    }
    // Only periodograms are exempt (their FFT's twiddles), and under them a last bit holds while
    // a difference of 1e-9 of the largest power does not.
    assert!(THROUGH_LIBM.iter().all(|l| l.ends_with("/periodogram.power")), "{THROUGH_LIBM:?}");
    let power = vec![("comb/periodogram.power".to_owned(), vec![1e-34_f64, 7.0])];
    let mut last_bit = power.clone();
    last_bit[0].1[0] = f64::from_bits(last_bit[0].1[0].to_bits() + 1);
    assert!(compare(&power, &as_text(&last_bit)).holds(), "a last bit under an exempt label holds");
    let mut far = power.clone();
    far[0].1[0] += 1e-9 * 7.0;
    assert!(!compare(&power, &as_text(&far)).holds(), "1e-9 of the peak under an exempt label fails");
    // A shorter list is a fault.
    let shorter = vec![ours[0].clone()];
    assert!(!compare(&ours, &as_text(&shorter)).holds());
}

/// Row C8's control, as the row words it: **an oscillator put back through `f64::cos` is a different
/// arithmetic from the portable one, so the bit-for-bit comparison would catch it.** The same
/// `Linear` law is read once through the engine (`Motion::position`: `turns` and the portable
/// sine) and once with its phase placed by the platform's `cos` (`TAU · f · t`, the form before
/// TASK-S6-12), tower and quadrature the same: some shot's phase differs in its bits, so under the
/// wasm run's last-bit-exact comparison an oscillator left on `f64::cos` is found and its labels
/// would have to go back on `THROUGH_LIBM`.
#[test]
fn an_oscillator_through_the_platform_cos_is_a_different_number() {
    use cav_core::Vec3;
    use cav_core::forward::{Instrument, Mass, Reader};
    use cav_core::time::Time;
    let motion = cav_sim::Motion::Linear {
        centre: [2.0, 0.0, 1.0],
        amplitude: [0.2, 0.1, 0.3],
        frequency: 0.3,
        phase: 25.0,
    };
    let reader = Reader::new(Instrument::aion10());
    let portable = Mass::point(1.0, |t: Time| Vec3::from_array(motion.position(t, 9.81)));
    let libm = Mass::point(1.0, |t: Time| {
        let c = (std::f64::consts::TAU * 0.3 * t.seconds() + 25.0_f64.to_radians()).cos();
        Vec3::new(2.0, 0.0, 1.0) + Vec3::new(0.2, 0.1, 0.3) * c
    });
    let differing = (0..200)
        .filter(|k| {
            let t = 1.46 + 0.37 * f64::from(*k);
            reader.phase(Vec3::ZERO, &portable, t).to_bits() != reader.phase(Vec3::ZERO, &libm, t).to_bits()
        })
        .count();
    assert!(
        differing > 10,
        "{differing} of 200 shots differ in their bits: the comparison can tell the two apart"
    );
}

/// Natively: writes the numbers for the wasm run. Ignored outside `cargo xtask web`.
#[test]
#[ignore = "run by `cargo xtask web`, which names the file to write in CAV_WEB_EQUIVALENCE"]
fn web_equivalence_native_numbers() {
    let path = std::env::var("CAV_WEB_EQUIVALENCE").expect("CAV_WEB_EQUIVALENCE names the file to write");
    let numbers = numbers();
    std::fs::write(&path, as_text(&numbers)).expect("the numbers are written");
    let count: usize = numbers.iter().map(|(_, values)| values.len()).sum();
    println!("web equivalence: {count} native numbers written to {path}");
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use wasm_bindgen_test::wasm_bindgen_test;

    use super::{compare, numbers};

    /// The native numbers, built in when `cargo xtask web` compiles this.
    const NATIVE: &str = include_str!(env!("CAV_WEB_EQUIVALENCE"));

    #[wasm_bindgen_test]
    fn wasm_equals_native() {
        let found = compare(&numbers(), NATIVE);
        // The line `cargo xtask web` records.
        wasm_bindgen_test::console_log!(
            "web equivalence: {} numbers, {} the same to the bit; outside THROUGH_LIBM: {}; under it, largest relative difference {:e}{}; differing: {:?}",
            found.numbers,
            found.same_bits,
            found
                .changed_bit
                .as_ref()
                .map_or_else(|| "every bit the same".to_owned(), |at| format!("a bit CHANGED at {at}")),
            found.worst,
            if found.worst_at.is_empty() { String::new() } else { format!(" at {}", found.worst_at) },
            found.differing
        );
        assert!(found.numbers > 1000, "too few numbers to say anything: {}", found.numbers);
        assert!(found.holds(), "{found:?}");
    }
}
