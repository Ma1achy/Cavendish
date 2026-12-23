//! Tests of the recipe (S25, TASK-S24-05, rows K4 and X7). Each states its criterion before the
//! number it is held to, and has a control arm that fails when the property is broken.

use super::*;
use crate::voxel::world::{HeightField, Terrain, height_field_cover};

fn boxed(e: Expr) -> Box<Expr> {
    Box::new(e)
}

/// A chain `Abs(Abs(…(Const)))` whose depth is `depth` (a leaf is depth 1).
fn chain(depth: usize) -> Expr {
    let mut e = Expr::Const(1.0);
    for _ in 1..depth {
        e = Expr::Abs(boxed(e));
    }
    e
}

fn hills() -> Expr {
    Expr::Add(
        boxed(Expr::Value { spacing_log2: 6, amplitude: 20.0, salt: 0 }),
        boxed(Expr::Mul(
            boxed(Expr::Const(0.5)),
            boxed(Expr::Abs(boxed(Expr::Value { spacing_log2: 3, amplitude: 4.0, salt: 1 }))),
        )),
    )
}

fn recipe() -> Recipe {
    Recipe {
        seed: 7,
        layers: vec![
            Layer::HeightField {
                material: 0,
                lo: [-64.0, -64.0],
                hi: [64.0, 64.0],
                bottom: -40.0,
                height: Expr::Add(boxed(Expr::Const(2.0)), boxed(hills())),
            },
            Layer::Slab { material: 1, lo: [10.0, 10.0, 0.0], hi: [14.0, 13.0, 3.0] },
        ],
    }
}

fn grid() -> WorldGrid {
    WorldGrid { origin: Vec3::new(0.0, 0.0, 0.0), pitch: 0.5, supersample: 2 }
}

/// A deterministic stream of numbers in `[−1, 1)` for sampling points: splitmix on a counter.
fn points(n: u64, extent: f64) -> impl Iterator<Item = (f64, f64)> {
    (0..n).map(move |i| {
        ((unit_from(11, 2 * i) * 2.0 - 1.0) * extent, (unit_from(11, 2 * i + 1) * 2.0 - 1.0) * extent)
    })
}

/// X7. Criterion, written first: a recipe of exactly `MAX_RECIPE_LAYERS` layers and an expression
/// of exactly `MAX_EXPRESSION_DEPTH` levels and `MAX_EXPRESSION_NODES` nodes are accepted, and one
/// more of each is refused with a message naming the bound. Control: the refusals are for the
/// bound, not for the shape: the accepted ones are the same shapes one short.
#[test]
fn a_recipe_is_bounded() {
    let layer = || Layer::Slab { material: 0, lo: [0.0; 3], hi: [1.0; 3] };
    let full = Recipe { seed: 0, layers: vec![layer(); MAX_RECIPE_LAYERS] };
    assert!(full.validate().is_ok(), "{MAX_RECIPE_LAYERS} layers are allowed");
    let over = Recipe { seed: 0, layers: vec![layer(); MAX_RECIPE_LAYERS + 1] };
    let message = over.validate().unwrap_err().0;
    assert!(message.contains(&MAX_RECIPE_LAYERS.to_string()), "{message}");

    assert!(chain(MAX_EXPRESSION_DEPTH).validate("e").is_ok(), "depth {MAX_EXPRESSION_DEPTH} is allowed");
    let message = chain(MAX_EXPRESSION_DEPTH + 1).validate("e").unwrap_err().0;
    assert!(message.contains(&MAX_EXPRESSION_DEPTH.to_string()), "{message}");

    // A balanced tree of 1023 nodes passes (depth 10); 1027 nodes do not.
    let tree = |levels: usize| {
        let mut e = Expr::Const(1.0);
        for _ in 1..levels {
            e = Expr::Add(boxed(e.clone()), boxed(e));
        }
        e
    };
    assert_eq!(tree(10).size().0, 1023);
    assert!(tree(10).validate("e").is_ok());
    let wide = Expr::Add(boxed(tree(10)), boxed(Expr::Add(boxed(Expr::Const(0.0)), boxed(Expr::Const(0.0)))));
    assert_eq!(wide.size().0, 1023 + 3 + 1);
    let message = wide.validate("e").unwrap_err().0;
    assert!(message.contains(&MAX_EXPRESSION_NODES.to_string()), "{message}");
    assert!(Expr::Const(f64::NAN).validate("e").is_err());
    assert!(
        Expr::Value { spacing_log2: MAX_SPACING_LOG2 + 1, amplitude: 1.0, salt: 0 }.validate("e").is_err()
    );
    assert!(Expr::Sines { wavelength: 0.0, salt: 0 }.validate("e").is_err());
}

/// B2. Criterion, written first: hostile expressions and layers (overflowing constants and
/// intermediate products, `0 × inf` / `inf − inf` NaN ranges, negative `Value` amplitude, tiny or
/// huge `Sines` wavelength, amplified cancellation step jumps, lattice/phase coordinates past
/// `2⁴⁴`, and chunk keys outside ±`MAX_KEY`) are all refused by `validate` / `Generator`, and
/// `Expr::range()` never produces an inverted interval even on unvalidated NaN inputs. Controls:
/// each shape with numbers inside the stated bounds is accepted.
#[test]
fn hostile_recipes_are_refused() {
    let wrap_height = |lo: [f64; 2], hi: [f64; 2], bottom: f64, height: Expr| Recipe {
        seed: 1,
        layers: vec![Layer::HeightField { material: 0, lo, hi, bottom, height }],
    };

    // 1. Constants and intermediate sub-expression ranges.
    assert!(Expr::Const(MAX_EXPRESSION_MAGNITUDE).validate("e").is_ok());
    assert!(Expr::Const(-MAX_EXPRESSION_MAGNITUDE).validate("e").is_ok());
    assert!(Expr::Const(MAX_EXPRESSION_MAGNITUDE * 1.01).validate("e").is_err());
    assert!(Expr::Const(1.0e200).validate("e").is_err());
    assert!(Expr::Const(f64::INFINITY).validate("e").is_err());

    // Leaves within ±1e8 whose intermediate product exceeds ±1e8 even though multiplied by 0 at root.
    let sneaky_mul = Expr::Mul(
        boxed(Expr::Const(0.0)),
        boxed(Expr::Mul(boxed(Expr::Const(1.0e6)), boxed(Expr::Const(1.0e6)))),
    );
    assert!(sneaky_mul.validate("e").is_err(), "intermediate 1e12 range must be refused");
    let ok_mul = Expr::Mul(
        boxed(Expr::Const(0.0)),
        boxed(Expr::Mul(boxed(Expr::Const(1.0e4)), boxed(Expr::Const(1.0e4)))),
    );
    assert!(ok_mul.validate("e").is_ok(), "intermediate 1e8 range is allowed");

    // Unvalidated NaN expressions propagate `(NaN, NaN)` rather than inverted `(+inf, -inf)`, and
    // `Recipe::validate` refuses them.
    let zero_times_inf = Expr::Mul(
        boxed(Expr::Const(0.0)),
        boxed(Expr::Mul(boxed(Expr::Const(1.0e200)), boxed(Expr::Const(1.0e200)))),
    );
    let (lo, hi) = zero_times_inf.range();
    assert!(lo.is_nan() && hi.is_nan(), "expected (NaN, NaN), got ({lo}, {hi})");
    assert!(wrap_height([-1.0, -1.0], [1.0, 1.0], -10.0, zero_times_inf).validate().is_err());

    let inf_minus_inf = Expr::Add(
        boxed(Expr::Mul(boxed(Expr::Const(1.0e200)), boxed(Expr::Const(1.0e200)))),
        boxed(Expr::Mul(boxed(Expr::Const(-1.0e200)), boxed(Expr::Const(1.0e200)))),
    );
    let (lo, hi) = inf_minus_inf.range();
    assert!(lo.is_nan() && hi.is_nan(), "expected (NaN, NaN), got ({lo}, {hi})");
    assert!(wrap_height([-1.0, -1.0], [1.0, 1.0], -10.0, inf_minus_inf).validate().is_err());

    // 2. Non-negative bounded `Value.amplitude`.
    assert!(Expr::Value { spacing_log2: 2, amplitude: 0.0, salt: 0 }.validate("e").is_ok());
    assert!(
        Expr::Value { spacing_log2: 2, amplitude: MAX_EXPRESSION_MAGNITUDE, salt: 0 }.validate("e").is_ok()
    );
    assert!(Expr::Value { spacing_log2: 2, amplitude: -1.0e-12, salt: 0 }.validate("e").is_err());
    assert!(Expr::Value { spacing_log2: 2, amplitude: -5.0, salt: 0 }.validate("e").is_err());
    assert!(
        Expr::Value { spacing_log2: 2, amplitude: MAX_EXPRESSION_MAGNITUDE * 2.0, salt: 0 }
            .validate("e")
            .is_err()
    );

    // 3. `Sines.wavelength` lower and upper bounds.
    assert!(Expr::Sines { wavelength: MIN_WAVELENGTH, salt: 0 }.validate("e").is_ok());
    assert!(Expr::Sines { wavelength: MAX_WAVELENGTH, salt: 0 }.validate("e").is_ok());
    assert!(Expr::Sines { wavelength: 1.0e-308, salt: 0 }.validate("e").is_err());
    assert!(Expr::Sines { wavelength: 0.5 * MIN_WAVELENGTH, salt: 0 }.validate("e").is_err());
    assert!(Expr::Sines { wavelength: -10.0, salt: 0 }.validate("e").is_err());
    assert!(Expr::Sines { wavelength: 2.0 * MAX_WAVELENGTH, salt: 0 }.validate("e").is_err());

    // 4. Catastrophic cancellation (`(1e16 + Value) - 1e16` and nested amplification where every
    //    sub-expression's range stays inside ±5e7 yet rounding amplifies to > 0.5 m).
    let huge_cancel = Expr::Add(
        boxed(Expr::Add(
            boxed(Expr::Const(1.0e16)),
            boxed(Expr::Value { spacing_log2: 6, amplitude: 1.1, salt: 0 }),
        )),
        boxed(Expr::Const(-1.0e16)),
    );
    assert!(huge_cancel.validate("e").is_err());

    let inner_cancel = Expr::Add(
        boxed(Expr::Add(
            boxed(Expr::Const(1.0)),
            boxed(Expr::Value { spacing_log2: 6, amplitude: 1.0e-16, salt: 0 }),
        )),
        boxed(Expr::Const(-1.0)),
    );
    let amplified = Expr::Mul(
        boxed(Expr::Const(5.0e7)),
        boxed(Expr::Mul(boxed(Expr::Const(5.0e7)), boxed(inner_cancel))),
    );
    assert!(amplified.validate("e").is_err(), "amplified rounding jump must be refused");

    // 5. Coordinate-to-spacing / wavelength precision over `lo..hi`.
    let fine_noise = Expr::Value { spacing_log2: MIN_SPACING_LOG2, amplitude: 1.0, salt: 0 };
    assert!(wrap_height([-100.0, -100.0], [100.0, 100.0], -10.0, fine_noise.clone()).validate().is_ok());
    assert!(
        wrap_height([1.0e14, 1.0e14], [1.0e14 + 10.0, 1.0e14 + 10.0], -10.0, fine_noise).validate().is_err(),
        "2^-16 m lattice at 1e14 m saturates lattice() and loses fraction"
    );
    let coarse_noise = Expr::Value { spacing_log2: 20, amplitude: 1.0, salt: 0 };
    assert!(
        wrap_height([1.0e14, 1.0e14], [1.0e14 + 10.0, 1.0e14 + 10.0], -10.0, coarse_noise).validate().is_ok()
    );

    let short_wave = Expr::Sines { wavelength: 1.0, salt: 0 };
    assert!(
        wrap_height([1.0e14, 1.0e14], [1.0e14 + 10.0, 1.0e14 + 10.0], -10.0, short_wave).validate().is_err(),
        "1 m wavelength at 1e14 m exceeds turn precision"
    );

    // 6. Chunk keys outside ±MAX_KEY are refused without overflow.
    let g = Generator::new(&recipe()).unwrap();
    let w = grid();
    assert!(g.chunk(&w, ChunkKey::new(MAX_KEY + 1, 0, 0)).is_err());
    assert!(g.chunk(&w, ChunkKey::new(i64::MIN, 0, 0)).is_err());
    assert!(g.shared_face(&w, ChunkKey::new(0, -MAX_KEY - 1, 0), 0).is_err());
    assert!(g.vertex_heights(0, &w, ChunkKey::new(i64::MAX, 0, 0)).is_none());
    assert!(g.chunk(&w, ChunkKey::new(MAX_KEY, -MAX_KEY, 0)).is_ok());
    assert!(g.vertex_heights(0, &w, ChunkKey::new(MAX_KEY, -MAX_KEY, 0)).is_some());
}

/// B1 & B2. Criterion, written first: `Generator::chunk` (top-down `cover` pruning + leaf merging)
/// equals `Generator::raster_chunk` (no `cover`, every finest cell classified sample by sample)
/// bit for bit across all chunks of `reference_recipe` (both on a dyadic grid, where it also
/// equals `voxel::world::raster_chunk`, and on an off-lattice 10 cm grid) and on an in-bounds
/// cancellation recipe `(5e7 + Value) − 5e7`. Control: a solid whose `cover` understates its slope
/// misclassifies a mixed block and disagrees with `raster_chunk`.
#[test]
fn generated_chunks_equal_the_raster_oracle() {
    let g = Generator::new(&reference_recipe()).unwrap();
    let dyadic_grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 2 };
    let off_grid = WorldGrid { origin: Vec3::new(3.7, -1.3, 0.05), pitch: 0.1, supersample: 2 };
    let empty = || (vec![0u8; CHUNK_CELLS], vec![0u8; CHUNK_CELLS]);

    let mut non_empty = 0usize;
    for (is_dyadic_case, w) in [(true, &dyadic_grid), (false, &off_grid)] {
        for z in -1..=1 {
            for y in -2..=2 {
                for x in -2..=2 {
                    let key = ChunkKey::new(x, y, z);
                    let chunk = g.chunk(w, key).unwrap();
                    non_empty += usize::from(chunk.is_some());
                    let got = chunk.as_ref().map_or_else(empty, Chunk::expand);
                    let expected = g.raster_chunk(w, key).unwrap();
                    assert_eq!(got, expected, "raster mismatch at {key:?} (dyadic={is_dyadic_case})");
                    if is_dyadic_case {
                        let legacy = crate::voxel::world::raster_chunk(&g.pieces(), w, key);
                        assert_eq!(got, legacy, "dyadic world::raster_chunk mismatch at {key:?}");
                    }
                }
            }
        }
    }
    assert!(non_empty >= 40, "only {non_empty} non-empty chunks tested");

    // In-bounds cancellation `(5e7 + Value) - 5e7`: `max_mag` keeps `height_field_cover` sound.
    let cancel_recipe = Recipe {
        seed: 42,
        layers: vec![Layer::HeightField {
            material: 3,
            lo: [-16.0, -16.0],
            hi: [16.0, 16.0],
            bottom: -10.0,
            height: Expr::Add(
                boxed(Expr::Add(
                    boxed(Expr::Const(5.0e7)),
                    boxed(Expr::Value { spacing_log2: 3, amplitude: 1.7, salt: 0 }),
                )),
                boxed(Expr::Const(-5.0e7)),
            ),
        }],
    };
    let cg = Generator::new(&cancel_recipe).unwrap();
    let mut cancel_matter = 0usize;
    for z in -1..=0 {
        for y in -2..2 {
            for x in -2..2 {
                let key = ChunkKey::new(x, y, z);
                let got = cg.chunk(&off_grid, key).unwrap().as_ref().map_or_else(empty, Chunk::expand);
                let expected = cg.raster_chunk(&off_grid, key).unwrap();
                cancel_matter += usize::from(expected.0.iter().any(|&c| c > 0));
                assert_eq!(got, expected, "cancellation cover unsound at {key:?}");
            }
        }
    }
    assert!(cancel_matter >= 8, "cancellation test hit {cancel_matter} occupied chunks");

    // Control: a solid whose `cover` claims `slope = 0` on a steep wave disagrees with `raster_chunk`.
    struct LyingWave;
    impl Solid for LyingWave {
        fn bounds(&self) -> Aabb {
            Aabb::new(Vec3::new(-10.0, -10.0, -10.0), Vec3::new(10.0, 10.0, 10.0))
        }
        fn contains(&self, p: Vec3) -> bool {
            p.x.abs() <= 8.0 && p.y.abs() <= 8.0 && p.z >= -8.0 && p.z <= 2.0 * sines(p.x, p.y, 1.5, 9)
        }
        fn cover(&self, b: &Aabb) -> Cover {
            height_field_cover(
                b,
                &HeightField {
                    lo: [-8.0, -8.0],
                    hi: [8.0, 8.0],
                    bottom: -8.0,
                    top: 2.0,
                    slope: 0.0,
                    amplitude: 0.0,
                    frame: [0.0; 2],
                },
                |x, y| 2.0 * sines(x, y, 1.5, 9),
            )
        }
    }
    let lying = [Piece { solid: &LyingWave, material: 0 }];
    let key = ChunkKey::new(0, 0, 0);
    let top_down = crate::voxel::world::voxelise_chunk(&lying, &dyadic_grid, key)
        .unwrap()
        .as_ref()
        .map_or_else(empty, Chunk::expand);
    let brute = crate::voxel::world::raster_chunk(&lying, &dyadic_grid, key);
    assert_ne!(top_down, brute, "lying slope=0 cover control went unseen");
}

/// Criterion, written first: the hash is the same for the same recipe and different for every
/// field that can change a chunk, one at a time: the seed, a material, a corner, a constant by one
/// ulp, a spacing, a salt, a layer's order. Control: a field the format does not hold (the same
/// recipe cloned) leaves the hash alone.
#[test]
fn the_hash_follows_every_field() {
    let base = recipe();
    assert_eq!(base.hash(), base.clone().hash());
    assert_eq!(base.to_bytes(), base.clone().to_bytes());
    let mut changed = Vec::new();
    let mut r = base.clone();
    r.seed += 1;
    changed.push(("seed", r));
    let mut r = base.clone();
    if let Layer::Slab { material, .. } = &mut r.layers[1] {
        *material = 2;
    }
    changed.push(("material", r));
    let mut r = base.clone();
    if let Layer::Slab { lo, .. } = &mut r.layers[1] {
        lo[0] = f64::from_bits(lo[0].to_bits() + 1);
    }
    changed.push(("one ulp", r));
    let mut r = base.clone();
    if let Layer::HeightField { height: Expr::Add(a, _), .. } = &mut r.layers[0] {
        **a = Expr::Const(2.0 + 1e-15);
    }
    changed.push(("constant", r));
    let mut r = base.clone();
    r.layers.swap(0, 1);
    changed.push(("order", r));
    let mut r = base.clone();
    if let Layer::HeightField { height, .. } = &mut r.layers[0] {
        *height = Expr::Add(boxed(Expr::Const(2.0)), boxed(Expr::Sines { wavelength: 30.0, salt: 0 }));
    }
    changed.push(("kind", r));
    for (what, r) in &changed {
        assert_ne!(r.hash(), base.hash(), "{what} does not change the hash");
    }
    let hashes: std::collections::HashSet<u64> = changed.iter().map(|(_, r)| r.hash()).collect();
    assert_eq!(hashes.len(), changed.len(), "two changes gave one hash");
}

/// Criterion, written first: over 2.5×10⁵ points each expression (including `Mul(f, g)` where both
/// factors vary, exercising both terms of Leibniz's rule) stays inside its stated `range`, and over
/// 2.5×10⁵ pairs of points with per-sample directions and step lengths from ~10⁻⁴ m to ~0.1 m
/// (finer than the 0.125 m lattice) its change is at most `slope × distance` (+ 1e-12 for
/// rounding). Control: the same pairs against a fifth of the bound are broken on every expression.
#[test]
fn an_expression_keeps_its_range_and_slope() {
    let exprs = [
        hills(),
        Expr::Sines { wavelength: 37.0, salt: 0 },
        Expr::Max(boxed(Expr::Value { spacing_log2: 2, amplitude: 3.0, salt: 5 }), boxed(Expr::Const(0.25))),
        Expr::Min(
            boxed(Expr::Abs(boxed(Expr::Sines { wavelength: 9.0, salt: 2 }))),
            boxed(Expr::Value { spacing_log2: -3, amplitude: 0.5, salt: 0 }),
        ),
        Expr::Mul(
            boxed(Expr::Value { spacing_log2: 2, amplitude: 3.0, salt: 1 }),
            boxed(Expr::Sines { wavelength: 19.0, salt: 4 }),
        ),
    ];
    for (n, e) in exprs.iter().enumerate() {
        let (lo, hi) = e.range();
        let slope = e.slope();
        let mut worst: f64 = 0.0;
        let mut broken_small = 0;
        for (i, (x, y)) in points(50_000, 300.0).enumerate() {
            let v = e.eval(x, y, 3);
            assert!(v >= lo - 1e-12 && v <= hi + 1e-12, "expr {n}: {v} outside [{lo}, {hi}]");
            let idx = (n as u64) * 100_000 + i as u64;
            let (mut ux, uy) = (unit_from(5, idx) - 0.5, unit_from(6, idx) - 0.5);
            if ux == 0.0 && uy == 0.0 {
                ux = 0.5;
            }
            // Step scales from 2^-4 (0.0625 m) down to 2^-13 (~1.2e-4 m), all below 0.125 m.
            let step_scale = exp2i(-4 - (i % 10) as i32);
            let norm = (ux * ux + uy * uy).sqrt();
            let (dx, dy) = (ux / norm * step_scale, uy / norm * step_scale);
            let w = e.eval(x + dx, y + dy, 3);
            let distance = (dx * dx + dy * dy).sqrt();
            let ratio = (w - v).abs() / distance;
            worst = worst.max(ratio / slope.max(1e-300));
            assert!(
                (w - v).abs() <= slope * distance + 1e-12,
                "expr {n}: change {} over {distance} m, slope {slope}",
                w - v
            );
            if (w - v).abs() > 0.2 * slope * distance + 1e-12 {
                broken_small += 1;
            }
        }
        assert!(
            broken_small > 0,
            "expr {n}: no pair is steeper than a fifth of its bound; the control sees nothing"
        );
        eprintln!("expr {n}: steepest measured / bound = {worst:.3}");
    }
}

/// Criterion, written first: a recipe holding one `Terrain`'s hills makes the same surface to the
/// bit (10⁴ points) and the same chunks (every chunk over its box, compared leaf by leaf) as the
/// `Terrain` solid, which is the recipe's `Expr::Sines`. Control: a terrain with another seed
/// differs in a chunk.
#[test]
fn a_terrain_is_a_recipe_layer() {
    let t = Terrain {
        lo: [-8.0, -8.0],
        hi: [8.0, 8.0],
        bottom: -1.55,
        level: -0.3,
        relief: 0.25,
        wavelength: 6.0,
        seed: 1,
        frame: [0.0; 2],
    };
    let r = Recipe::of_terrain(&t, 0);
    let g = Generator::new(&r).unwrap();
    for (x, y) in points(10_000, 9.0) {
        assert_eq!(g.solids()[0].height(x, y).unwrap().to_bits(), t.height(x, y).to_bits(), "({x}, {y})");
    }
    let grid = WorldGrid { origin: Vec3::new(0.0, 0.0, 0.0), pitch: 0.1, supersample: 2 };
    let other = Terrain { seed: 2, ..t };
    let mut differs = false;
    let mut chunks = 0;
    for z in -1..1 {
        for y in -3..3 {
            for x in -3..3 {
                let key = ChunkKey::new(x, y, z);
                let from_terrain =
                    crate::voxel::world::voxelise_chunk(&[Piece { solid: &t, material: 0 }], &grid, key)
                        .unwrap();
                assert_eq!(g.chunk(&grid, key).unwrap(), from_terrain, "chunk {key:?}");
                let from_other =
                    crate::voxel::world::voxelise_chunk(&[Piece { solid: &other, material: 0 }], &grid, key)
                        .unwrap();
                differs |= from_other != from_terrain;
                chunks += from_terrain.is_some() as usize;
            }
        }
    }
    assert!(chunks > 8, "{chunks} chunks hold matter");
    assert!(differs, "the control terrain makes the same chunks as the first");
}

/// The sine replaced: the hills with the portable sine against the platform's, as the old
/// `Terrain::height` computed them. Criterion, written first: within 1e-14 of the old formula
/// everywhere (each sine is within an ulp of the true one; the platform's is, too), which moves a
/// height by under 1e-14 relief. The worst difference is printed for the record (S25 §7).
#[test]
fn the_portable_sine_moves_the_hills_by_rounding_only() {
    let (wavelength, seed) = (60.0, 1);
    let old = |x: f64, y: f64| {
        let mut sum = 0.0;
        for (o, weight) in OCTAVES.iter().enumerate() {
            let k = std::f64::consts::TAU * f64::from(1u32 << o) / wavelength;
            let (px, py) = (unit_from(seed, 2 * o as u64), unit_from(seed, 2 * o as u64 + 1));
            sum += weight
                * (k * x + std::f64::consts::TAU * px).sin()
                * (k * y + std::f64::consts::TAU * py).sin();
        }
        sum
    };
    let mut worst: f64 = 0.0;
    for (x, y) in points(100_000, 100.0) {
        worst = worst.max((sines(x, y, wavelength, seed) - old(x, y)).abs());
    }
    eprintln!("worst |portable − platform| over 1e5 points of town's hills: {worst:e}");
    assert!(worst < 1e-14, "{worst:e}");
    // Control: a wrong phase convention is far outside it.
    let wrong = |x: f64, y: f64| sines(x + 0.01, y, wavelength, seed);
    assert!(points(1000, 100.0).any(|(x, y)| (wrong(x, y) - old(x, y)).abs() > 1e-6));
}

/// Criterion, written first: value noise lies in `[−1, 1]`, is continuous across lattice planes
/// (a step of 1e-9 changes it by at most `3.75 × √2 × 1e-9 × …`, the stated slope), has a mean
/// within 0.02 of zero over 10⁵ points, and two salts are different noises (their values
/// correlate under 0.05). Control: a noise whose lattice values are the same for every cell
/// (a constant hash) has no variance, the test's variance floor sees it.
#[test]
fn value_noise_is_bounded_continuous_and_keyed() {
    let seed = keyed(9, 0);
    let mut sum = 0.0;
    let (mut a, mut b, mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let n = 100_000;
    for (x, y) in points(n, 500.0) {
        let (u, v) = (x * 0.25, y * 0.25);
        let value = value_noise_2d(u, v, seed);
        assert!((-1.0..=1.0).contains(&value), "{value}");
        let step = value_noise_2d(u + 1e-9, v, seed);
        assert!((step - value).abs() <= 1e-9 * VALUE_SLOPE + 1e-15);
        sum += value;
        let other = value_noise_2d(u, v, keyed(9, 1));
        a += value;
        b += other;
        ab += value * other;
        aa += value * value;
        bb += other * other;
    }
    let count = n as f64;
    assert!((sum / count).abs() < 0.02, "mean {}", sum / count);
    let covariance = ab / count - a / count * b / count;
    let correlation =
        covariance / ((aa / count - (a / count).powi(2)) * (bb / count - (b / count).powi(2))).sqrt();
    assert!(correlation.abs() < 0.05, "two salts correlate: {correlation}");
    let variance = aa / count - (a / count).powi(2);
    assert!(variance > 0.05, "variance {variance}");
    assert_eq!(keyed(9, 0), 9);
    assert_ne!(keyed(9, 1), keyed(9, 2));
}

/// The portable arithmetic is pinned: [`reference_digest`] covers 4,096 evaluations of every
/// kind of node and the recipe's bytes, so a change of the arithmetic (and so of every chunk, on
/// every platform) fails here and says to bump `RECIPE_VERSION`. Pinned from the first run; the
/// web tier holds the page to the same number (`web_equivalence`). Control: one ulp in one input
/// moves the digest.
#[test]
fn the_expression_digest_is_pinned() {
    assert_eq!(reference_digest(), EXPRESSION_DIGEST, "recomputed {:#018x}", reference_digest());
    let mut recipe = reference_recipe();
    recipe.seed += 1;
    assert_ne!(recipe.hash(), reference_recipe().hash());
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    if let Layer::HeightField { height, .. } = &reference_recipe().layers[0] {
        for i in 0..4096u64 {
            let x = (unit_from(11, 2 * i) * 2.0 - 1.0) * 300.0;
            let y = (unit_from(11, 2 * i + 1) * 2.0 - 1.0) * 300.0;
            let v = height.eval(f64::from_bits(x.to_bits() + 1), y, 12345);
            for byte in v.to_bits().to_le_bytes() {
                h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    assert_ne!(h, EXPRESSION_DIGEST);
}

/// The digest `reference_digest` must give on every platform.
const EXPRESSION_DIGEST: u64 = 0x483c_7ff2_c7eb_498f;

/// K4's lint (B3). Criterion, written first: `recipe.rs`, the production slice of `voxel/world.rs`
/// (`voxelise_chunk`, `height_field_cover`, …), `voxel/mod.rs`, the density noise/hash slice and
/// `trig.rs` contain no call or function-item reference in [`BANNED_CALLS`] (27 names including
/// `mul_add`). Controls: every banned name is caught as `.name()`, `.name::<f64>()`, `f64::name(x)`
/// and `.map(f64::name)`; calls after `'"'`, escaped char literals, raw strings, nested block
/// comments and lifetimes are caught while text inside comments and string literals is ignored.
#[test]
fn generators_call_no_transcendentals() {
    let world_prod = production_part(include_str!("../voxel/world.rs"));
    assert!(world_prod.contains("pub fn voxelise_chunk") && world_prod.contains("pub fn height_field_cover"));
    for (file, source) in [
        ("recipe.rs", include_str!("../recipe.rs")),
        ("recipe/forest.rs", include_str!("forest.rs")),
        ("recipe/structures.rs", include_str!("structures.rs")),
        ("prefab.rs", include_str!("../prefab.rs")),
        ("voxel/world.rs (production)", world_prod),
        ("voxel/mod.rs", include_str!("../voxel/mod.rs")),
        ("density.rs (noise and hash part)", noise_part(include_str!("../density.rs"))),
        ("trig.rs", include_str!("../trig.rs")),
    ] {
        let found = banned_calls(source);
        assert!(found.is_empty(), "{file} calls a banned function: {found:?}");
    }
    assert!(BANNED_CALLS.contains(&"mul_add"));
    for name in BANNED_CALLS {
        let method = format!("fn f(x: f64) -> f64 {{\n    x.{name}()\n}}\n");
        assert_eq!(banned_calls(&method), vec![(2, name)], "method .{name}()");
        let turbofish = format!("fn f(x: f64) -> f64 {{\n    x.{name}::<f64>()\n}}\n");
        assert_eq!(banned_calls(&turbofish), vec![(2, name)], "turbofish .{name}::<f64>()");
        let path = format!("fn f(x: f64) -> f64 {{\n    f64::{name}(x)\n}}\n");
        assert_eq!(banned_calls(&path), vec![(2, name)], "path f64::{name}(x)");
        let fn_ptr = format!("fn f(v: &[f64]) {{\n    let _ = v.iter().copied().map(f64::{name});\n}}\n");
        assert_eq!(banned_calls(&fn_ptr), vec![(2, name)], "fn item f64::{name}");
    }
    // Char literal containing `"`, escaped char literals, raw strings, nested block comments, lifetimes.
    assert_eq!(banned_calls("let q = '\"'; let y = x.sin();\n"), vec![(1, "sin")]);
    assert_eq!(
        banned_calls("let a = '\\''; let b = '\\\\'; let y = x.mul_add(1.0, 2.0);\n"),
        vec![(1, "mul_add")]
    );
    assert_eq!(
        banned_calls("let s = r#\"not \"code\" x.cos()\"#;\nlet b = br#\"y.exp()\"#; let z = f64::sin;\n"),
        vec![(2, "sin")]
    );
    assert_eq!(
        banned_calls("/* outer /* inner x.cos() */ still comment y.exp() */ let z = x.hypot(1.0);\n"),
        vec![(1, "hypot")]
    );
    assert_eq!(
        banned_calls("fn g<'a>(s: &'a str, x: f64) -> f64 {\n    let _ = s;\n    x.powi(3)\n}\n"),
        vec![(3, "powi")]
    );
    let harmless = "// x.sin() in a comment\n/// y.exp(1.0) in a doc comment\nlet s = \"z.cos()\";\n/* a.ln()\n b.powf(2.0) */ let t = 1.0;\nfn sin(x: f64) -> f64 { x }\nlet u = sin_turns(0.5) + x.sqrt() + x.floor() + x.abs();\n";
    assert_eq!(banned_calls(harmless), vec![], "{harmless}");
    assert_eq!(banned_calls("let a = x.sin(); let b = y.exp();\nlet c = z.hypot(1.0);\n").len(), 3);
}

fn production_part(source: &'static str) -> &'static str {
    let end = source.find("\n#[cfg(test)]").expect("voxel/world.rs has #[cfg(test)]");
    &source[..end]
}

/// The part of `density.rs` that is the noise and the hashes: from `fn lattice` to `noise_digest_bytes`.
fn noise_part(source: &'static str) -> &'static str {
    let from = source.find("fn lattice(x: f64)").expect("density.rs has `lattice`");
    let to = source.find("pub fn noise_digest_bytes").expect("density.rs has `noise_digest_bytes`");
    &source[from..to]
}

/// Criterion, written first: [`is_dyadic`] is true for a power-of-two pitch with origins on the
/// `2⁻²⁰` lattice and false for 0.1 m (town's) and for an origin off the lattice.
#[test]
fn dyadic_grids_are_told_from_others() {
    let on =
        |pitch: f64, o: f64| is_dyadic(&WorldGrid { origin: Vec3::new(o, 0.0, 0.0), pitch, supersample: 2 });
    assert!(on(0.5, 0.0));
    assert!(on(0.125, 3.0));
    assert!(on(2f64.powi(-4), -1024.0));
    assert!(!on(0.1, 0.0));
    assert!(!on(0.5, 0.1));
    assert!(!on(0.75, 0.0));
    assert!(!on(f64::NAN, 0.0));
}

/// Criterion, written first: a chunk is the same on a repeat, and the recipe with a different
/// seed makes a different chunk. (The threads, platforms and faces are `cav-sim`'s and the web
/// tier's.) Control: the other seed's chunk differs.
#[test]
fn a_chunk_is_a_function_of_recipe_and_key() {
    let g = Generator::new(&recipe()).unwrap();
    let key = ChunkKey::new(0, 0, 0);
    let first = g.chunk(&grid(), key).unwrap().expect("matter");
    assert_eq!(g.chunk(&grid(), key).unwrap().unwrap(), first);
    let other = Generator::new(&Recipe { seed: 8, ..recipe() }).unwrap();
    assert_ne!(other.chunk(&grid(), key).unwrap().unwrap(), first);
    assert_ne!(other.recipe_hash(), g.recipe_hash());
}

/// `of_terrain` refuses a terrain with a frame (TASK-S24-03): the recipe's hills count from the
/// world's axes. Mutant that fails: the assertion removed (the call then returns other hills).
#[test]
#[should_panic(expected = "a terrain with a frame")]
fn of_terrain_refuses_a_frame() {
    let t = Terrain {
        lo: [-8.0, -8.0],
        hi: [8.0, 8.0],
        bottom: -1.55,
        level: -0.3,
        relief: 0.25,
        wavelength: 6.0,
        seed: 1,
        frame: [3.0, 0.0],
    };
    let _ = Recipe::of_terrain(&t, 0);
}

/// Criterion, written first: [`Recipe::from_bytes`] round-trips [`Recipe::to_bytes`] bit for bit
/// across [`reference_recipe`], and refuses wrong versions, oversized layer counts, deep or wide
/// expression trees, truncated prefixes and trailing bytes before reserving unbounded memory.
#[test]
fn recipe_bytes_round_trip_and_refuse_corrupt_headers() {
    let ref_recipe = reference_recipe();
    let bytes = ref_recipe.to_bytes();
    let decoded = Recipe::from_bytes(&bytes).unwrap();
    assert_eq!(decoded, ref_recipe);
    assert_eq!(decoded.to_bytes(), bytes);
    assert_eq!(decoded.hash(), ref_recipe.hash());

    // Wrong version:
    let mut bad_ver = bytes.clone();
    bad_ver[0..4].copy_from_slice(&(RECIPE_VERSION + 1).to_le_bytes());
    assert!(Recipe::from_bytes(&bad_ver).unwrap_err().0.contains("version"));

    // Oversized layer count (`u32::MAX` and `MAX_RECIPE_LAYERS + 1`):
    for bad_count in [MAX_RECIPE_LAYERS as u32 + 1, u32::MAX] {
        let mut bad = bytes.clone();
        bad[12..16].copy_from_slice(&bad_count.to_le_bytes());
        assert!(Recipe::from_bytes(&bad).is_err(), "count {bad_count}");
    }

    // Valid count (64) on a truncated body is refused before reserving 64 layers:
    let mut lying_short = Vec::new();
    lying_short.extend(RECIPE_VERSION.to_le_bytes());
    lying_short.extend(7u64.to_le_bytes());
    lying_short.extend((MAX_RECIPE_LAYERS as u32).to_le_bytes());
    assert!(Recipe::from_bytes(&lying_short).unwrap_err().0.contains("cut short"));

    // Every truncated prefix and a trailing byte are refused:
    for cut in 0..bytes.len() {
        assert!(Recipe::from_bytes(&bytes[..cut]).is_err(), "cut at {cut}");
    }
    let mut extra = bytes;
    extra.push(0);
    assert!(Recipe::from_bytes(&extra).unwrap_err().0.contains("trailing"));
}

// ---------------------------------------------------------------------------------------------
// Structures (TASK-S25-62): thin and overhanging pieces. Criteria, written before the numbers:
// each structure's matter lies inside its box and has the stated parts (matter where it must be,
// air where it must be: the bridge's gap, the arch's opening, the cave); a structure is a pure
// function of the recipe (same bits for the same seed, a different canopy for another); it
// survives the canonical bytes; and the generator's chunk equals the raster oracle's.

/// The matter of `kind` on a lattice of `step` metres over its box and a margin of 1 m round it.
fn lattice(kind: Structure, seed: u64, step: f64) -> (usize, usize) {
    let size = kind.size();
    let (mut inside, mut outside) = (0usize, 0usize);
    let n = |extent: f64| ((extent + 2.0) / step) as usize;
    for i in 0..n(size[0]) {
        for j in 0..n(size[1]) {
            for k in 0..n(size[2]) {
                let (x, y, z) = (i as f64 * step - 1.0, j as f64 * step - 1.0, k as f64 * step - 1.0);
                if kind.contains(x, y, z, seed) {
                    let within =
                        x >= 0.0 && x <= size[0] && y >= 0.0 && y <= size[1] && z >= 0.0 && z <= size[2];
                    if within {
                        inside += 1;
                    } else {
                        outside += 1;
                    }
                }
            }
        }
    }
    (inside, outside)
}

#[test]
fn a_structure_has_matter_and_none_outside_its_box() {
    for kind in ALL_STRUCTURES {
        let (inside, outside) = lattice(kind, 1, 0.05);
        assert!(inside > 100, "{}: only {inside} lattice points of matter", kind.name());
        assert_eq!(outside, 0, "{}: matter outside its box", kind.name());
        assert_eq!(Structure::from_tag(kind.tag()), Some(kind));
    }
    assert_eq!(Structure::from_tag(7), None);
    // Control: a box that is too small would leave matter outside it. The bridge in the pole's box.
    let mut leaked = 0;
    for i in 0..40 {
        for k in 0..130 {
            let (x, z) = (i as f64 * 0.05, k as f64 * 0.05 - 1.0);
            let pole_box = x <= Structure::Pole.size()[0] && z <= Structure::Pole.size()[2];
            if Structure::Bridge.contains(x, 1.0, z, 1) && !pole_box {
                leaked += 1;
            }
        }
    }
    assert!(leaked > 0, "the control cannot see matter outside a box");
}

#[test]
fn a_structure_has_the_parts_and_the_air_it_is_named_for() {
    use Structure::*;
    let at = |k: Structure, p: [f64; 3]| k.contains(p[0], p[1], p[2], 1);
    // Bridge: deck, piers, posts every metre, rail, and 18 x 8 x 3 m of air beneath.
    assert!(at(Bridge, [10.0, 4.0, 3.5]), "deck");
    assert!(at(Bridge, [0.5, 4.0, 1.5]) && at(Bridge, [19.5, 4.0, 1.5]), "piers");
    assert!(!at(Bridge, [10.0, 4.0, 1.5]) && !at(Bridge, [2.0, 0.05, 0.5]), "the gap is air");
    assert!(at(Bridge, [5.05, 0.05, 4.5]) && at(Bridge, [5.05, 7.95, 4.5]), "posts");
    assert!(!at(Bridge, [5.5, 0.05, 4.5]) && !at(Bridge, [5.05, 4.0, 4.5]), "between posts is air");
    assert!(at(Bridge, [5.5, 0.05, 4.95]) && at(Bridge, [5.5, 7.95, 4.95]), "rail");
    // Arch: a ring 0.8 m thick over a 6 m span, air in the opening and over the crown.
    assert!(at(Arch, [3.8, 1.0, 3.4]), "crown");
    assert!(at(Arch, [0.4, 1.0, 0.1]) && at(Arch, [7.2, 1.0, 0.1]), "feet");
    assert!(!at(Arch, [3.8, 1.0, 1.0]) && !at(Arch, [3.8, 1.0, 3.9]), "opening and over the crown");
    // Overhang: cliff, slab 3 m out, cave beneath.
    assert!(at(Overhang, [2.0, 3.0, 1.0]) && at(Overhang, [5.5, 3.0, 5.0]));
    assert!(!at(Overhang, [5.5, 3.0, 2.0]) && !at(Overhang, [5.5, 3.0, 7.0]), "cave and above the slab");
    // Tree: trunk, a branch off it, canopy over it, air between the trunk and the ground's far side.
    assert!(at(Tree, [5.0, 5.0, 3.0]) && !at(Tree, [6.0, 5.0, 3.0]));
    assert!(at(Tree, [5.0 + 0.984_808 * 1.5, 5.0 + 0.173_648 * 1.5, 6.0 + 0.9]), "branch 0 at 1.5 m out");
    // Wall, pole, wire.
    assert!(at(Wall, [5.0, 0.15, 1.5]) && !at(Wall, [5.0, 0.35, 1.5]));
    assert!(at(Pole, [0.05, 0.05, 5.9]) && !at(Pole, [0.15, 0.05, 3.0]));
    assert!(at(Wire, [2.5, 0.05, 0.05]) && !at(Wire, [2.5, 0.15, 0.05]));
}

#[test]
fn a_trees_canopy_is_keyed_by_the_seed() {
    let canopy = |seed: u64| {
        let mut bits = Vec::new();
        for i in 0..100 {
            for j in 0..100 {
                for k in 0..60 {
                    bits.push(Structure::Tree.contains(
                        1.0 + i as f64 * 0.08,
                        1.0 + j as f64 * 0.08,
                        7.0 + k as f64 * 0.08,
                        seed,
                    ));
                }
            }
        }
        bits
    };
    let (a, b, c) = (canopy(1), canopy(1), canopy(2));
    assert_eq!(a, b, "the same seed is the same canopy");
    assert_ne!(a, c, "another seed is another canopy");
    // The canopy is clumps: neither empty nor solid.
    let share = a.iter().filter(|m| **m).count() as f64 / a.len() as f64;
    assert!((0.03..0.40).contains(&share), "canopy share {share}");
}

fn structured() -> Recipe {
    Recipe {
        seed: 5,
        layers: vec![
            Layer::Structure { material: 1, kind: Structure::Tree, at: [3.2, 3.2, 0.0] },
            Layer::Structure { material: 2, kind: Structure::Wire, at: [0.0, 0.0, 4.0] },
            Layer::Slab { material: 0, lo: [-2.0, -2.0, -1.0], hi: [14.0, 14.0, 0.0] },
        ],
    }
}

#[test]
fn a_structure_layer_survives_the_canonical_bytes_and_hashes_by_kind_and_place() {
    let recipe = structured();
    assert_eq!(recipe.validate(), Ok(()));
    let bytes = recipe.to_bytes();
    assert_eq!(Recipe::from_bytes(&bytes).unwrap(), recipe);
    let mut other_kind = recipe.clone();
    other_kind.layers[0] = Layer::Structure { material: 1, kind: Structure::Arch, at: [3.2, 3.2, 0.0] };
    let mut other_place = recipe.clone();
    other_place.layers[0] = Layer::Structure { material: 1, kind: Structure::Tree, at: [3.3, 3.2, 0.0] };
    assert_ne!(recipe.hash(), other_kind.hash());
    assert_ne!(recipe.hash(), other_place.hash());
    // Refused: a cut-short layer, an unknown structure, a material past the world's.
    assert!(Recipe::from_bytes(&bytes[..bytes.len() - 3]).is_err());
    let mut bad_tag = bytes.clone();
    let tag_at = 4 + 8 + 4 + 2; // version, seed, count, then the first layer's tag and material
    assert_eq!(bad_tag[tag_at - 2], 2, "the first layer is a structure");
    bad_tag[tag_at] = 9;
    assert!(Recipe::from_bytes(&bad_tag).is_err());
    let mut bad_material = recipe;
    bad_material.layers[0] = Layer::Structure { material: 255, kind: Structure::Pole, at: [0.0; 3] };
    assert!(bad_material.validate().is_err());
    let mut not_finite = structured();
    not_finite.layers[0] = Layer::Structure { material: 1, kind: Structure::Pole, at: [f64::NAN, 0.0, 0.0] };
    assert!(not_finite.validate().is_err());
}

#[test]
fn structure_chunks_equal_the_raster_oracle() {
    let recipe = structured();
    let generator = Generator::new(&recipe).unwrap();
    let grid = WorldGrid { origin: Vec3::new(0.05, -0.05, 0.0), pitch: 0.1, supersample: 2 };
    let (mut chunks, mut matter) = (0, 0);
    for x in 0..4 {
        for y in 0..4 {
            for z in -1..3 {
                let key = ChunkKey::new(x, y, z);
                let fast = generator.chunk(&grid, key).unwrap();
                let (counts, materials) = generator.raster_chunk(&grid, key).unwrap();
                match fast {
                    Some(chunk) => {
                        chunks += 1;
                        let (c, m) = chunk.expand();
                        assert_eq!(
                            (c.as_slice(), m.as_slice()),
                            (counts.as_slice(), materials.as_slice()),
                            "{key:?}"
                        );
                        matter += c.iter().filter(|n| **n > 0).count();
                    }
                    None => assert!(
                        counts.iter().all(|n| *n == 0),
                        "{key:?}: the oracle has matter the chunk lacks"
                    ),
                }
            }
        }
    }
    assert!(chunks >= 10 && matter > 5_000, "{chunks} chunks, {matter} cells: the test saw too little");
    // Control: a generator without the tree has fewer cells of matter in the same chunks.
    let bare = Recipe { seed: 5, layers: vec![recipe.layers[2].clone()] };
    let bare_generator = Generator::new(&bare).unwrap();
    let mut bare_matter = 0;
    for x in 0..4 {
        for y in 0..4 {
            for z in -1..3 {
                if let Some(chunk) = bare_generator.chunk(&grid, ChunkKey::new(x, y, z)).unwrap() {
                    bare_matter += chunk.expand().0.iter().filter(|n| **n > 0).count();
                }
            }
        }
    }
    assert!(bare_matter < matter, "{bare_matter} against {matter}");
}

/// Criterion: the collision boxes of a structure hold all of its matter (no matter point outside
/// every box), keep the air that matters (the bridge's gap, the arch's opening, the cave: no box
/// reaches the lattice points there), and for the box-shaped structures are exactly the matter.
/// Control: the boxes of another structure do not hold the matter.
#[test]
fn a_structures_collision_boxes_hold_it_and_keep_its_gap() {
    use Structure::*;
    let in_boxes = |k: Structure, x: f64, y: f64, z: f64| {
        k.boxes()
            .iter()
            .any(|(lo, hi)| x >= lo[0] && x <= hi[0] && y >= lo[1] && y <= hi[1] && z >= lo[2] && z <= hi[2])
    };
    for kind in ALL_STRUCTURES {
        let size = kind.size();
        let step = 0.05;
        let (mut matter, mut missed, mut extra) = (0usize, 0usize, 0usize);
        for i in 0..=((size[0] / step) as usize) {
            for j in 0..=((size[1] / step) as usize) {
                for k in 0..=((size[2] / step) as usize) {
                    let (x, y, z) =
                        (i as f64 * step + 0.0123, j as f64 * step + 0.0123, k as f64 * step + 0.0123);
                    let m = kind.contains(x, y, z, 1);
                    let b = in_boxes(kind, x, y, z);
                    matter += usize::from(m);
                    missed += usize::from(m && !b);
                    extra += usize::from(b && !m);
                }
            }
        }
        assert!(matter > 0);
        assert_eq!(missed, 0, "{}: {missed} matter points outside the boxes", kind.name());
        if !matches!(kind, Tree | Arch) {
            assert_eq!(extra, 0, "{}: boxes hold {extra} points of air", kind.name());
        }
    }
    // The gaps stay open.
    assert!(!in_boxes(Bridge, 10.0, 4.0, 1.5) && !in_boxes(Overhang, 5.5, 3.0, 2.0));
    assert!(
        !in_boxes(Arch, 3.8, 1.0, 1.0) && !in_boxes(Arch, 2.5, 1.0, 1.5) && in_boxes(Arch, 3.8, 1.0, 3.5)
    );
    assert!(
        in_boxes(Tree, 5.0, 5.0, 3.0) && !in_boxes(Tree, 1.0, 1.0, 3.0),
        "the trunk is solid and the ground beside it is clear"
    );
    // Control: the pole's box does not hold the bridge's deck.
    assert!(!Pole.boxes().iter().any(|(lo, hi)| lo[0] <= 10.0 && 10.0 <= hi[0]));
}

#[test]
fn blending_expressions_keep_range_slope_bytes_and_raster_oracle() {
    let radial = Expr::Radial { cx: 1.5, cy: -2.0, rx: 14.0, ry: 10.0 };
    let gaussian = Expr::Gaussian { cx: -3.0, cy: 2.5, sx: 8.0, sy: 6.0 };
    let ramp = Expr::Ramp { x0: -12.0, y0: -6.0, x1: 12.0, y1: 6.0 };
    let smooth = Expr::Smoothstep { edge0: 0.2, edge1: 0.85, x: boxed(radial.clone()) };
    let clamped = Expr::Clamp { lo: -1.5, hi: 2.5, x: boxed(hills()) };
    let mixed = Expr::Mix {
        a: boxed(Expr::Const(1.0)),
        b: boxed(Expr::Add(
            boxed(Expr::Const(6.0)),
            boxed(Expr::Mul(boxed(Expr::Const(4.0)), boxed(gaussian.clone()))),
        )),
        t: boxed(Expr::Smoothstep { edge0: 0.1, edge1: 0.9, x: boxed(ramp.clone()) }),
    };

    for (n, e) in [&radial, &gaussian, &ramp, &smooth, &clamped, &mixed].into_iter().enumerate() {
        e.validate("blend").unwrap_or_else(|err| panic!("expr {n}: {err}"));
        let (lo, hi) = e.range();
        let slope = e.slope();
        for (i, (x, y)) in points(20_000, 30.0).enumerate() {
            let v = e.eval(x, y, 17);
            assert!(v >= lo - 1e-12 && v <= hi + 1e-12, "expr {n}: {v} outside [{lo}, {hi}]");
            let idx = (n as u64) * 50_000 + i as u64;
            let (mut ux, uy) = (unit_from(9, idx) - 0.5, unit_from(10, idx) - 0.5);
            if ux == 0.0 && uy == 0.0 {
                ux = 0.5;
            }
            let step_scale = exp2i(-5 - (i % 8) as i32);
            let norm = (ux * ux + uy * uy).sqrt();
            let (dx, dy) = (ux / norm * step_scale, uy / norm * step_scale);
            let w = e.eval(x + dx, y + dy, 17);
            let dist = (dx * dx + dy * dy).sqrt();
            assert!(
                (w - v).abs() <= slope * dist + 1e-12,
                "expr {n}: step diff {} over {dist} m exceeds slope {slope}",
                (w - v).abs()
            );
        }
    }

    // Invalid bounds are refused.
    assert!(Expr::Clamp { lo: 2.0, hi: 1.0, x: boxed(Expr::Const(0.0)) }.validate("e").is_err());
    assert!(Expr::Smoothstep { edge0: 1.0, edge1: 1.0, x: boxed(Expr::Const(0.0)) }.validate("e").is_err());
    assert!(Expr::Radial { cx: 0.0, cy: 0.0, rx: 0.0, ry: 5.0 }.validate("e").is_err());
    assert!(Expr::Gaussian { cx: 0.0, cy: 0.0, sx: 5.0, sy: -1.0 }.validate("e").is_err());
    assert!(Expr::Ramp { x0: 3.0, y0: 4.0, x1: 3.0, y1: 4.0 }.validate("e").is_err());

    // Canonical bytes round-trip and raster oracle equality.
    let blended_recipe = Recipe {
        seed: 77,
        layers: vec![Layer::HeightField {
            material: 0,
            lo: [-16.0, -16.0],
            hi: [16.0, 16.0],
            bottom: -4.0,
            height: Expr::Clamp { lo: -2.0, hi: 12.0, x: boxed(mixed) },
        }],
    };
    let bytes = blended_recipe.to_bytes();
    assert_eq!(Recipe::from_bytes(&bytes).unwrap(), blended_recipe);

    let g = Generator::new(&blended_recipe).unwrap();
    let w = WorldGrid { origin: Vec3::new(0.1, -0.2, 0.0), pitch: 0.5, supersample: 2 };
    let empty = || (vec![0u8; CHUNK_CELLS], vec![0u8; CHUNK_CELLS]);
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                let key = ChunkKey::new(x, y, z);
                let got = g.chunk(&w, key).unwrap().as_ref().map_or_else(empty, Chunk::expand);
                let expected = g.raster_chunk(&w, key).unwrap();
                assert_eq!(got, expected, "blended raster mismatch at {key:?}");
            }
        }
    }
}

#[test]
fn forest_layer_matches_raster_oracle_and_round_trips_bytes() {
    let forest_recipe = Recipe {
        seed: 2026,
        layers: vec![
            Layer::Forest {
                bark_material: 1,
                foliage_material: 2,
                foliage_shade_material: None,
                foliage_tip_material: None,
                lo: [-12.0, -12.0],
                hi: [12.0, 12.0],
                surface: Expr::Const(0.0),
                density_per_ha: 600.0,
                min_elevation: -5.0,
                max_elevation: 20.0,
                max_slope: 1.0,
                size_weights: [0.3, 0.5, 0.2],
                species: ALL_TREE_SPECIES
                    .into_iter()
                    .map(|species| ForestSpecies { species, size: None, weight: 1.0 })
                    .collect(),
                salt: 5,
            },
            Layer::Slab { material: 0, lo: [-16.0, -16.0, -2.0], hi: [16.0, 16.0, 0.0] },
        ],
    };
    forest_recipe.validate().unwrap();
    let bytes = forest_recipe.to_bytes();
    assert_eq!(Recipe::from_bytes(&bytes).unwrap(), forest_recipe);

    let g = Generator::new(&forest_recipe).unwrap();
    let w = WorldGrid { origin: Vec3::new(0.05, -0.05, 0.0), pitch: 0.25, supersample: 1 };
    let empty = || (vec![0u8; CHUNK_CELLS], vec![0u8; CHUNK_CELLS]);
    let (mut bark_cells, mut foliage_cells) = (0usize, 0usize);
    for z in 0..=1 {
        for x in -1..=0 {
            let key = ChunkKey::new(x, 0, z);
            let fast = g.chunk(&w, key).unwrap();
            let got = fast.as_ref().map_or_else(empty, Chunk::expand);
            let expected = g.raster_chunk(&w, key).unwrap();
            assert_eq!(got, expected, "forest raster mismatch at {key:?}");
            for (&c, &m) in got.0.iter().zip(&got.1) {
                if c > 0 {
                    if m == 1 {
                        bark_cells += 1;
                    } else if m == 2 {
                        foliage_cells += 1;
                    }
                }
            }
        }
    }
    assert!(bark_cells > 10 && foliage_cells > 50, "bark={bark_cells}, foliage={foliage_cells}");
}

#[test]
fn multi_noise_fbm_ridged_warp_spline_range_slope_roundtrip_and_raster_parity() {
    let fbm = Expr::Fbm { spacing_log2: 4, octaves: 4, gain: 0.5, amplitude: 6.0, salt: 11 };
    let ridged = Expr::Ridged { spacing_log2: 5, octaves: 4, gain: 0.55, amplitude: 12.0, salt: 22 };
    let warp = Expr::Warp {
        spacing_log2: 5,
        octaves: 3,
        displacement_m: 14.0,
        salt: 33,
        inner: boxed(ridged.clone()),
    };
    let spline = Expr::Spline {
        x: boxed(fbm.clone()),
        points: vec![(-12.0, -4.0), (-2.0, 0.5), (3.0, 14.0), (12.0, 42.0)],
    };
    let combined =
        Expr::Add(boxed(spline.clone()), boxed(Expr::Mul(boxed(Expr::Const(0.5)), boxed(warp.clone()))));

    for (idx, expr) in [&fbm, &ridged, &warp, &spline, &combined].into_iter().enumerate() {
        expr.validate("multi").unwrap_or_else(|e| panic!("expr {idx}: {e}"));
        let (lo, hi) = expr.range();
        let slope = expr.slope();
        assert!(lo.is_finite() && hi.is_finite() && lo <= hi && slope.is_finite());
        for (i, (x, y)) in points(5_000, 120.0).enumerate() {
            let v = expr.eval(x, y, 77);
            assert!(v >= lo - 1e-10 && v <= hi + 1e-10, "expr {idx}: {v} not in [{lo}, {hi}]");
            let step = exp2i(-5 - (i % 6) as i32);
            let w = expr.eval(x + step, y, 77);
            assert!(
                (w - v).abs() <= slope * step + 1e-10,
                "expr {idx}: step jump {} > {}",
                (w - v).abs(),
                slope * step
            );
        }
    }

    // Rigorous bounds checks: Ridged stays in [0, max_sum]; Warp check_coordinates adds displacement_m.
    let (r_lo, r_hi) = ridged.range();
    assert_eq!(r_lo, 0.0);
    assert!(r_hi > 12.0);
    assert!(
        Expr::Fbm { spacing_log2: 3, octaves: 0, gain: 0.5, amplitude: 1.0, salt: 0 }.validate("e").is_err()
    );
    assert!(
        Expr::Fbm { spacing_log2: 3, octaves: 9, gain: 0.5, amplitude: 1.0, salt: 0 }.validate("e").is_err()
    );
    assert!(
        Expr::Ridged { spacing_log2: 3, octaves: 3, gain: 0.95, amplitude: 1.0, salt: 0 }
            .validate("e")
            .is_err()
    );
    assert!(
        Expr::Spline { x: boxed(Expr::Const(0.0)), points: vec![(0.0, 1.0), (0.0, 2.0)] }
            .validate("e")
            .is_err()
    );
    assert!(Expr::Spline { x: boxed(Expr::Const(0.0)), points: vec![(0.0, 1.0)] }.validate("e").is_err());

    // Binary write/read round-trip + raster oracle parity.
    let r = Recipe {
        seed: 555,
        layers: vec![Layer::HeightField {
            material: 0,
            lo: [-24.0, -24.0],
            hi: [24.0, 24.0],
            bottom: -15.0,
            height: combined,
        }],
    };
    r.validate().unwrap();
    let bytes = r.to_bytes();
    assert_eq!(Recipe::from_bytes(&bytes).unwrap(), r);

    let g = Generator::new(&r).unwrap();
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.5, supersample: 1 };
    let empty = || (vec![0u8; CHUNK_CELLS], vec![0u8; CHUNK_CELLS]);
    for z in -1..=2 {
        let key = ChunkKey::new(0, 0, z);
        let got = g.chunk(&grid, key).unwrap().as_ref().map_or_else(empty, Chunk::expand);
        let expected = g.raster_chunk(&grid, key).unwrap();
        assert_eq!(got, expected, "multi-noise raster mismatch at {key:?}");
    }
}

#[test]
fn forest_foliage_connects_to_wood_with_zero_detached_dust() {
    use std::collections::VecDeque;

    let pitch = 0.35;
    for species in ALL_TREE_SPECIES {
        let r = Recipe {
            seed: 4242,
            layers: vec![Layer::Forest {
                bark_material: 1,
                foliage_material: 2,
                foliage_shade_material: Some(3),
                foliage_tip_material: Some(4),
                lo: [-1.0, -1.0],
                hi: [1.0, 1.0],
                surface: Expr::Const(0.0),
                density_per_ha: 2500.0,
                min_elevation: -5.0,
                max_elevation: 5.0,
                max_slope: 1.0,
                size_weights: [0.0, 1.0, 0.0],
                species: vec![ForestSpecies { species, size: Some(TreeSize::Medium), weight: 1.0 }],
                salt: 7,
            }],
        };
        let eval = match &r.layers[0] {
            Layer::Forest {
                lo,
                hi,
                surface,
                density_per_ha,
                min_elevation,
                max_elevation,
                max_slope,
                size_weights,
                species,
                salt,
                foliage_shade_material,
                foliage_tip_material,
                ..
            } => ForestEvaluator::new(
                *lo,
                *hi,
                surface.clone(),
                *density_per_ha,
                *min_elevation,
                *max_elevation,
                *max_slope,
                *size_weights,
                species.clone(),
                r.seed,
                keyed(r.seed, *salt),
                *foliage_shade_material,
                *foliage_tip_material,
            ),
            _ => unreachable!(),
        };
        let b = eval.bounds();
        let nx = (((b.hi.x - b.lo.x) / pitch).ceil() as usize + 2).min(96);
        let ny = (((b.hi.y - b.lo.y) / pitch).ceil() as usize + 2).min(96);
        let nz = (((b.hi.z - b.lo.z) / pitch).ceil() as usize + 2).min(128);
        let idx = |ix: usize, iy: usize, iz: usize| (iz * ny + iy) * nx + ix;
        let mut kind = vec![0u8; nx * ny * nz];
        let mut queue = VecDeque::new();
        let mut visited = vec![false; nx * ny * nz];
        let mut wood_count = 0usize;
        let mut foliage_count = 0usize;
        let mut shade_count = 0usize;
        let mut mid_count = 0usize;
        let mut tip_count = 0usize;

        for iz in 0..nz {
            let z = b.lo.z + (iz as f64 + 0.5) * pitch;
            for iy in 0..ny {
                let y = b.lo.y + (iy as f64 + 0.5) * pitch;
                for ix in 0..nx {
                    let x = b.lo.x + (ix as f64 + 0.5) * pitch;
                    let p = Vec3::new(x, y, z);
                    let id = idx(ix, iy, iz);
                    // Sub-sample 3x3x3 inside the 0.35 m cell for wood so slender branches/leaders
                    // (radius >= 0.08 m) that pass inside the cell register as connected wood.
                    let mut has_wood = eval.contains_wood(p);
                    if !has_wood {
                        let step = pitch / 3.0;
                        'sub: for sz in -1..=1 {
                            for sy in -1..=1 {
                                for sx in -1..=1 {
                                    let sp = Vec3::new(
                                        x + f64::from(sx) * step,
                                        y + f64::from(sy) * step,
                                        z + f64::from(sz) * step,
                                    );
                                    if eval.contains_wood(sp) {
                                        has_wood = true;
                                        break 'sub;
                                    }
                                }
                            }
                        }
                    }
                    if has_wood {
                        kind[id] = 1;
                        wood_count += 1;
                        visited[id] = true;
                        queue.push_back((ix, iy, iz));
                    } else if let Some(tone) = eval.foliage_tone_at(p) {
                        kind[id] = 2;
                        foliage_count += 1;
                        match tone {
                            forest::FoliageTone::Shade => shade_count += 1,
                            forest::FoliageTone::Mid => mid_count += 1,
                            forest::FoliageTone::Tip => tip_count += 1,
                        }
                    }
                }
            }
        }
        assert!(
            wood_count > 10 && foliage_count > 40 && shade_count > 0 && mid_count > 0 && tip_count > 0,
            "{species:?}: wood={wood_count}, foliage={foliage_count}, shade={shade_count}, mid={mid_count}, tip={tip_count}"
        );

        // 26-connected flood-fill from wood skeleton through foliage voxels.
        let mut reached_foliage = 0usize;
        while let Some((ix, iy, iz)) = queue.pop_front() {
            for dz in -1isize..=1 {
                let nz_i = iz as isize + dz;
                if nz_i < 0 || nz_i >= nz as isize {
                    continue;
                }
                for dy in -1isize..=1 {
                    let ny_i = iy as isize + dy;
                    if ny_i < 0 || ny_i >= ny as isize {
                        continue;
                    }
                    for dx in -1isize..=1 {
                        let nx_i = ix as isize + dx;
                        if nx_i < 0 || nx_i >= nx as isize {
                            continue;
                        }
                        let nid = idx(nx_i as usize, ny_i as usize, nz_i as usize);
                        if !visited[nid] && kind[nid] == 2 {
                            visited[nid] = true;
                            reached_foliage += 1;
                            queue.push_back((nx_i as usize, ny_i as usize, nz_i as usize));
                        }
                    }
                }
            }
        }
        assert_eq!(
            reached_foliage,
            foliage_count,
            "{species:?}: {} detached foliage voxels out of {foliage_count}!",
            foliage_count - reached_foliage
        );
    }
}

#[test]
fn prefab_core_primitives_cutouts_boathull_and_spatial_grid() {
    use crate::prefab::{
        CompiledPartKind, CompiledPrefab, CompiledPrefabPart, PrefabInstanceSolid, PrefabMaterialSolid,
        PrefabSpatialIndex, SwayKind,
    };

    let sail_sway = SwayKind::ClothSail { pin: [0.0, 0.0, 2.0], span_m: 3.0 };
    let parts = vec![
        CompiledPrefabPart::cuboid([-2.0, -2.0, 0.0], [2.0, 2.0, 2.0], 1, false, None),
        CompiledPrefabPart::cuboid([-1.0, -1.0, 0.5], [1.0, 2.5, 1.8], 1, true, None),
        CompiledPrefabPart::rotated_box(
            [0.0, 0.0, 2.5],
            [2.0, 0.2, 2.0],
            [0.0, 0.0, 45.0],
            2,
            false,
            Some(sail_sway),
        ),
        CompiledPrefabPart::cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 3.0], 0.2, 0.1, 3, false, None),
        CompiledPrefabPart::ellipsoid([0.0, 0.0, 3.2], [0.5, 0.5, 0.3], 4, false, None),
    ];
    let compiled = Arc::new(CompiledPrefab::new(parts));
    assert_eq!(compiled.eval_local(Vec3::new(0.0, 0.05, 1.0)), Some((3, 3)));
    assert_eq!(compiled.eval_local(Vec3::new(0.5, 0.5, 1.0)), None); // Carved by cutout
    assert_eq!(compiled.eval_local(Vec3::new(-1.5, -1.5, 1.0)), Some((1, 0)));

    // BoatHull test: pointed bow, hollow cockpit, trim & deck.
    let boat = Arc::new(CompiledPrefab::new(vec![CompiledPrefabPart::boat_hull(
        8.0, 2.6, 1.1, 0.35, 0.25, 1, 2, 3, false, None,
    )]));
    assert!(matches!(boat.parts[0].kind, CompiledPartKind::BoatHull { .. }));
    assert_eq!(boat.eval_local(Vec3::new(0.0, 0.0, 0.85)), None); // Hollow cockpit
    assert_eq!(boat.eval_local(Vec3::new(0.0, 0.0, 0.55)), Some((3, 0))); // Cockpit deck
    assert_eq!(boat.eval_local(Vec3::new(0.0, 0.0, 0.12)), Some((1, 0))); // Keel fin
    assert_eq!(boat.eval_local(Vec3::new(0.0, 3.85, 0.90)), Some((1, 0))); // Pointed bow

    // Instance yaw rotation + spatial index + seam voxelisation.
    let inst = Arc::new(PrefabInstanceSolid::new(Arc::clone(&boat), [0.0, 0.0, 0.0], 90.0, 1.0));
    // +90 deg CCW moves +Y bow to -X!
    assert_eq!(inst.material_at(Vec3::new(-3.85, 0.0, 0.90)), Some(1));
    assert_eq!(inst.material_at(Vec3::new(0.0, 3.85, 0.90)), None);

    let index = Arc::new(PrefabSpatialIndex::new(vec![inst]));
    let slices = PrefabMaterialSolid::slices(&index);
    let pieces: Vec<Piece<'_>> = slices.iter().map(|(s, m)| Piece { solid: s, material: *m }).collect();
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 1 };
    let left = Generator::voxelise_pieces(&pieces, &grid, ChunkKey::new(-1, 0, 0)).unwrap().unwrap();
    let right = Generator::voxelise_pieces(&pieces, &grid, ChunkKey::new(0, 0, 0)).unwrap().unwrap();
    assert!(!left.tree.leaves.is_empty() && !right.tree.leaves.is_empty());

    // Per-material AABB tightness: material 4 (tiny ellipsoid at z = 3.2) has bounds strictly
    // smaller than the full prefab bounds, so a box near z = 0..1 is Cover::Outside for mat 4.
    let small_parts_prefab = Arc::new(CompiledPrefab::new(vec![
        CompiledPrefabPart::cuboid([-10.0, -10.0, 0.0], [10.0, 10.0, 2.0], 1, false, None),
        CompiledPrefabPart::ellipsoid([8.0, 8.0, 12.0], [0.5, 0.5, 0.5], 4, false, None),
    ]));
    let big_inst = Arc::new(PrefabInstanceSolid::new(small_parts_prefab, [0.0, 0.0, 0.0], 0.0, 1.0));
    let big_index = Arc::new(PrefabSpatialIndex::new(vec![big_inst]));
    let big_slices = PrefabMaterialSolid::slices(&big_index);
    let mat4_solid = &big_slices.iter().find(|(_, m)| *m == 4).unwrap().0;
    assert_eq!(
        mat4_solid.cover(&Aabb::new(Vec3::new(-9.0, -9.0, 0.0), Vec3::new(0.0, 0.0, 2.0))),
        Cover::Outside
    );
    assert_eq!(
        mat4_solid.cover(&Aabb::new(Vec3::new(7.0, 7.0, 11.0), Vec3::new(9.0, 9.0, 13.0))),
        Cover::Mixed
    );

    // Exact coarse-LOD geometry tightening: a tall cone (`Cylinder` tapering r0=6 -> r1=0.2)
    // must report `Cover::Outside` in upper-corner boxes outside the cone, a 45 deg rotated
    // roof must report `Cover::Outside` in off-plane corners, and a box completely inside a
    // cutout must report `Cover::Outside`.
    let cone_and_roof = Arc::new(CompiledPrefab::new(vec![
        CompiledPrefabPart::cuboid([-4.0, -4.0, 0.0], [4.0, 4.0, 6.0], 1, false, None),
        CompiledPrefabPart::cuboid([-2.0, -2.0, 1.0], [2.0, 2.0, 5.0], 1, true, None),
        CompiledPrefabPart::cylinder([0.0, 0.0, 6.0], [0.0, 0.0, 20.0], 6.0, 0.2, 2, false, None),
        CompiledPrefabPart::rotated_box([10.0, 0.0, 4.0], [8.0, 4.0, 0.5], [0.0, 45.0, 0.0], 3, false, None),
    ]));
    let cr_inst = Arc::new(PrefabInstanceSolid::new(cone_and_roof, [0.0, 0.0, 0.0], 30.0, 1.0));
    let cr_idx = Arc::new(PrefabSpatialIndex::new(vec![cr_inst]));
    let cr_slices = PrefabMaterialSolid::slices(&cr_idx);
    let mat1 = &cr_slices.iter().find(|(_, m)| *m == 1).unwrap().0;
    let mat2 = &cr_slices.iter().find(|(_, m)| *m == 2).unwrap().0;
    let mat3 = &cr_slices.iter().find(|(_, m)| *m == 3).unwrap().0;
    assert_eq!(
        mat1.cover(&Aabb::new(Vec3::new(-0.8, -0.8, 2.0), Vec3::new(0.8, 0.8, 4.0))),
        Cover::Outside,
        "box wholly inside cuboid cutout must be Outside"
    );
    assert_eq!(
        mat2.cover(&Aabb::new(Vec3::new(3.5, 3.5, 17.0), Vec3::new(5.5, 5.5, 19.5))),
        Cover::Outside,
        "upper corner outside tapered cone radius must be Outside"
    );
    assert_eq!(
        mat2.cover(&Aabb::new(Vec3::new(-0.5, -0.5, 17.0), Vec3::new(0.5, 0.5, 19.5))),
        Cover::Mixed,
        "apex region inside tapered cone must remain Mixed"
    );
    assert_eq!(
        mat3.cover(&Aabb::new(Vec3::new(5.5, -1.0, 6.0), Vec3::new(7.0, 1.0, 7.5))),
        Cover::Outside,
        "off-plane corner of 45 deg RotatedBox roof must be Outside"
    );
}

#[test]
fn eval_box_encloses_eval_and_is_tight_on_warped_ridged() {
    let seed = 0x5EED_BEEFu64;
    let fbm = Expr::Fbm { spacing_log2: 5, octaves: 5, gain: 0.5, amplitude: 18.0, salt: 1 };
    let ridged = Expr::Ridged { spacing_log2: 6, octaves: 5, gain: 0.55, amplitude: 45.0, salt: 2 };
    let warped_ridged = Expr::Warp {
        spacing_log2: 6,
        octaves: 4,
        displacement_m: 24.0,
        salt: 3,
        inner: boxed(ridged.clone()),
    };
    let smooth = Expr::Smoothstep { edge0: 10.0, edge1: 60.0, x: boxed(warped_ridged.clone()) };
    let spline = Expr::Spline {
        x: boxed(fbm.clone()),
        points: vec![(-25.0, -5.0), (0.0, 12.0), (15.0, 48.0), (30.0, 95.0)],
    };
    let mixed = Expr::Mix {
        a: boxed(spline.clone()),
        b: boxed(Expr::Mul(boxed(Expr::Const(80.0)), boxed(smooth.clone()))),
        t: boxed(Expr::Radial { cx: 10.0, cy: -15.0, rx: 120.0, ry: 90.0 }),
    };
    let gauss_ramp = Expr::Add(
        boxed(Expr::Mul(
            boxed(Expr::Const(12.0)),
            boxed(Expr::Gaussian { cx: -20.0, cy: 30.0, sx: 18.0, sy: 25.0 }),
        )),
        boxed(Expr::Mul(
            boxed(Expr::Const(7.5)),
            boxed(Expr::Ramp { x0: -40.0, y0: -20.0, x1: 60.0, y1: 50.0 }),
        )),
    );
    let sines_expr = Expr::Sines { wavelength: 37.0, salt: 9 };

    let exprs = [
        ("fbm", &fbm),
        ("ridged", &ridged),
        ("warped_ridged", &warped_ridged),
        ("smooth", &smooth),
        ("spline", &spline),
        ("mixed", &mixed),
        ("gauss_ramp", &gauss_ramp),
        ("sines", &sines_expr),
    ];

    let boxes = [
        (-12.0, -0.8, -15.0, -3.8), // 11.2m chunk-scale box
        (24.0, 26.8, -42.0, -39.2), // 2.8m sub-tile box
        (-110.0, -20.4, 5.0, 94.6), // 89.6m coarse-brick box
        (0.0, 0.35, 0.0, 0.35),     // 0.35m voxel box
        (48.0, 48.0, -64.0, -64.0), // degenerate point box
    ];

    for (name, expr) in exprs {
        expr.validate(name).unwrap();
        let compiled = expr.compile();
        for &(x0, x1, y0, y1) in &boxes {
            let (lo, hi) = expr.eval_box(x0, x1, y0, y1, seed);
            let (c_lo, c_hi) = compiled.eval_box(x0, x1, y0, y1, seed);
            assert_eq!(
                (c_lo.to_bits(), c_hi.to_bits()),
                (lo.to_bits(), hi.to_bits()),
                "{name}: compiled eval_box parity"
            );
            assert!(lo.is_finite() && hi.is_finite() && lo <= hi, "{name}: bad box [{lo}, {hi}]");
            for iy in 0..=8 {
                let fy = f64::from(iy) / 8.0;
                let y = y0 + (y1 - y0) * fy;
                for ix in 0..=8 {
                    let fx = f64::from(ix) / 8.0;
                    let x = x0 + (x1 - x0) * fx;
                    let v = expr.eval(x, y, seed);
                    let cv = compiled.eval(x, y, seed);
                    assert_eq!(cv.to_bits(), v.to_bits(), "{name}: compiled eval parity at ({x}, {y})");
                    assert!(
                        v >= lo && v <= hi,
                        "{name} at ({x}, {y}) in [{x0}, {x1}]x[{y0}, {y1}]: eval={v} outside eval_box=[{lo}, {hi}]"
                    );
                }
            }
            for (px, py) in points(40, 0.5) {
                let x = x0 + (x1 - x0) * (px + 0.5).clamp(0.0, 1.0);
                let y = y0 + (y1 - y0) * (py + 0.5).clamp(0.0, 1.0);
                let v = expr.eval(x, y, seed);
                assert!(v >= lo && v <= hi, "{name} pseudo-random ({x}, {y}): {v} not in [{lo}, {hi}]");
            }
        }
    }

    // Tightness check: on an 11.2 m chunk, global slope * reach blows up by orders of magnitude,
    // whereas eval_box stays within a tight fraction of the global range!
    let (bx_lo, bx_hi) = mixed.eval_box(16.0, 27.2, 8.0, 19.2, seed);
    let spread = 0.5 * (bx_hi - bx_lo);
    let reach = 0.5 * (11.2_f64 * 11.2 + 11.2 * 11.2).sqrt();
    let global_spread = mixed.slope() * reach;
    assert!(
        spread * 10.0 < global_spread,
        "eval_box spread {spread} should be << global_slope*reach {global_spread}"
    );

    // LayerSolid::cover via eval_box + tile grid prunes high air to Outside and deep rock to Inside.
    let layer = Layer::HeightField {
        material: 0,
        lo: [-128.0, -128.0],
        hi: [128.0, 128.0],
        bottom: -50.0,
        height: mixed.clone(),
    };
    let solid = LayerSolid::new(layer, seed);
    let (_, g_hi) = mixed.range();
    assert_eq!(
        solid.cover(&Aabb::new(Vec3::new(16.0, 8.0, g_hi + 1.0), Vec3::new(27.2, 19.2, g_hi + 12.2))),
        Cover::Outside
    );
    assert_eq!(
        solid.cover(&Aabb::new(Vec3::new(16.0, 8.0, -45.0), Vec3::new(27.2, 19.2, -33.8))),
        Cover::Inside
    );

    // Forest TreeCache > 64m cover check: box outside planted trees returns Outside even for >64m.
    let forest_layer = Layer::Forest {
        bark_material: 1,
        foliage_material: 2,
        foliage_shade_material: None,
        foliage_tip_material: None,
        lo: [-20.0, -20.0],
        hi: [20.0, 20.0],
        surface: Expr::Const(0.0),
        density_per_ha: 500.0,
        min_elevation: -5.0,
        max_elevation: 5.0,
        max_slope: 1.0,
        size_weights: [0.0, 1.0, 0.0],
        species: vec![ForestSpecies { species: TreeSpecies::NorwaySpruce, size: None, weight: 1.0 }],
        salt: 12,
    };
    let forest_solid = LayerSolid::new(forest_layer, seed);
    assert_eq!(
        forest_solid.cover(&Aabb::new(Vec3::new(-100.0, -100.0, 35.0), Vec3::new(100.0, 100.0, 135.0))),
        Cover::Outside
    );
}

#[test]
fn prefab_cover_inside_eval_cache_and_cutout_parity() {
    use crate::prefab::{
        CompiledPrefab, CompiledPrefabPart, PrefabInstanceSolid, PrefabMaterialSolid, PrefabSpatialIndex,
    };
    use crate::voxel::world::{ChunkCells, brick_of_pieces};

    // Prefab A: solid wall cuboid + carved doorway cutout + 35-deg rotated roof + second material trim.
    let prefab_a = Arc::new(CompiledPrefab::new(vec![
        CompiledPrefabPart::cuboid([-4.0, -4.0, 0.0], [4.0, 4.0, 4.0], 1, false, None),
        CompiledPrefabPart::cuboid([-1.0, -4.5, 0.0], [1.0, -1.5, 2.5], 1, true, None),
        CompiledPrefabPart::cuboid([1.5, 1.5, 1.0], [3.5, 3.5, 3.0], 2, false, None),
        CompiledPrefabPart::rotated_box([0.0, 0.0, 6.0], [6.0, 6.0, 2.0], [0.0, 0.0, 35.0], 3, false, None),
    ]));
    // Prefab B: overlapping cuboid placed ahead in precedence order.
    let prefab_b = Arc::new(CompiledPrefab::new(vec![CompiledPrefabPart::cuboid(
        [-2.0, -2.0, 0.5],
        [2.0, 2.0, 3.5],
        4,
        false,
        None,
    )]));

    let inst_b = Arc::new(PrefabInstanceSolid::new(Arc::clone(&prefab_b), [3.0, 3.0, 0.0], 0.0, 1.0));
    let inst_a_aligned =
        Arc::new(PrefabInstanceSolid::new(Arc::clone(&prefab_a), [0.0, 0.0, 0.0], 90.0, 1.0));
    let inst_a_rotated =
        Arc::new(PrefabInstanceSolid::new(Arc::clone(&prefab_a), [20.0, 0.0, 0.0], 37.0, 1.25));

    let index = Arc::new(PrefabSpatialIndex::new(vec![
        Arc::clone(&inst_b),
        Arc::clone(&inst_a_aligned),
        Arc::clone(&inst_a_rotated),
    ]));

    let chunk_box = Aabb::new(Vec3::new(-6.0, -6.0, 0.0), Vec3::new(10.0, 10.0, 10.0));
    let local_slices = index.local_slices(&chunk_box);
    let mat1_local = &local_slices.iter().find(|(_, m)| *m == 1).unwrap().0;

    // 1. Exact Cover::Inside strictly inside solid part away from cutouts, other materials, and inst_b.
    assert_eq!(
        mat1_local.cover(&Aabb::new(Vec3::new(-3.0, -3.0, 0.5), Vec3::new(-1.5, -1.5, 2.0))),
        Cover::Inside
    );
    // 2. Cutout doorway must report Outside when wholly inside, Mixed across boundary.
    assert_eq!(
        mat1_local.cover(&Aabb::new(Vec3::new(2.0, -0.5, 0.5), Vec3::new(3.5, 0.5, 2.0))),
        Cover::Outside
    );
    assert_eq!(
        mat1_local.cover(&Aabb::new(Vec3::new(1.0, -0.5, 0.5), Vec3::new(2.5, 0.5, 2.0))),
        Cover::Mixed,
        "box straddling cutout boundary must report Cover::Mixed"
    );
    assert_eq!(
        mat1_local.cover(&Aabb::new(Vec3::new(-4.5, -3.0, 0.5), Vec3::new(-3.0, -1.5, 2.0))),
        Cover::Mixed,
        "box straddling outer cuboid edge must report Cover::Mixed"
    );
    // 3. Box overlapping inst_b (higher precedence material 4) must NOT claim Cover::Inside for mat 1.
    assert_eq!(
        mat1_local.cover(&Aabb::new(Vec3::new(1.5, 1.5, 1.0), Vec3::new(2.5, 2.5, 2.0))),
        Cover::Mixed
    );
    // 4. Rotated yaw=37 deg roof at (20, 0, 0), scale=1.25: box strictly inside roof core is Cover::Inside.
    let rot_box = Aabb::new(Vec3::new(14.0, -6.0, 0.0), Vec3::new(26.0, 6.0, 10.0));
    let rot_slices = index.local_slices(&rot_box);
    let mat3_rot = &rot_slices.iter().find(|(_, m)| *m == 3).unwrap().0;
    assert_eq!(
        mat3_rot.cover(&Aabb::new(Vec3::new(19.2, -0.8, 6.6), Vec3::new(20.8, 0.8, 8.2))),
        Cover::Inside
    );

    // 5. Point-eval TLS cache + Cover::Inside L0 chunk parity vs brute-force eval_at
    //    (covers both aligned chunk (0,0,0) and rotated yaw=37 deg instance chunk (1,0,0)).
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.5, supersample: 1 };
    for key in [ChunkKey::new(0, 0, 0), ChunkKey::new(1, 0, 0)] {
        let cbox = grid.chunk_box(key).grown(grid.pitch * 2.0);
        let slices = index.local_slices(&cbox);
        let pieces: Vec<Piece<'_>> = slices.iter().map(|(s, m)| Piece { solid: s, material: *m }).collect();
        let chunk = Generator::voxelise_pieces(&pieces, &grid, key).unwrap().expect("non-empty chunk");
        let got_mats = ChunkCells::of(&chunk).materials();

        let mut brute_mats = vec![0u8; crate::voxel::world::CHUNK_CELLS];
        for z in 0..crate::voxel::world::CHUNK_SIDE {
            for y in 0..crate::voxel::world::CHUNK_SIDE {
                for x in 0..crate::voxel::world::CHUNK_SIDE {
                    let p = Vec3::new(
                        sample_coordinate(grid.origin.x, grid.pitch, key.x * 32 + i64::from(x), 0, 1),
                        sample_coordinate(grid.origin.y, grid.pitch, key.y * 32 + i64::from(y), 0, 1),
                        sample_coordinate(grid.origin.z, grid.pitch, key.z * 32 + i64::from(z), 0, 1),
                    );
                    let mut hit_mat = None;
                    for inst in index.instances() {
                        let lp = inst.world_to_local(p);
                        if let Some((m, _)) = inst.compiled().eval_local(lp) {
                            assert_eq!(inst.eval_world(p).map(|(cm, _)| cm), Some(m));
                            assert_eq!(inst.eval_world(p).map(|(cm, _)| cm), Some(m));
                            hit_mat = Some(m);
                            break;
                        }
                        assert_eq!(inst.eval_world(p), None);
                    }
                    if let Some(m) = hit_mat {
                        brute_mats[crate::voxel::world::cell_index([x, y, z])] = m.saturating_add(1);
                    }
                }
            }
        }
        assert_eq!(
            got_mats, brute_mats,
            "L0 chunk {key:?} with Cover::Inside + TLS cache must match brute-force"
        );
    }

    // 6. Coarse L1 brick parity with PrefabMaterialSolid::slices.
    let global_slices = PrefabMaterialSolid::slices(&index);
    let global_pieces: Vec<Piece<'_>> =
        global_slices.iter().map(|(s, m)| Piece { solid: s, material: *m }).collect();
    let brick = brick_of_pieces(&global_pieces, &grid, 1, ChunkKey::new(0, 0, 0)).expect("L1 brick");
    assert_ne!(brick.mask, 0);
    assert!(!brick.cells.leaves.is_empty());

    // 7. Regression: BoatHull sharing hull_material=1 with an earlier Cuboid(mat=1) must NOT
    //    suppress interference checks from trim/deck materials (2 and 3).
    let boat_overlap = Arc::new(CompiledPrefab::new(vec![
        CompiledPrefabPart::cuboid([-4.0, -4.0, 0.0], [4.0, 4.0, 2.0], 1, false, None),
        CompiledPrefabPart::boat_hull(6.0, 2.0, 1.0, 0.2, 0.2, 1, 2, 3, false, None),
    ]));
    let boat_inst = Arc::new(PrefabInstanceSolid::new(boat_overlap, [0.0, 0.0, 0.0], 0.0, 1.0));
    assert_eq!(
        boat_inst.cover_material(&Aabb::new(Vec3::new(-0.5, -0.5, 0.3), Vec3::new(0.5, 0.5, 0.9)), 1),
        Cover::Mixed,
        "BoatHull with trim/deck materials 2 & 3 overlapping Cuboid(1) must block Cover::Inside for mat 1"
    );

    // 8. Regression: far-world placement (1e6 m, scale=0.01) near a cuboid/cutout edge boundary
    //    must account for world_mag ULP rounding in pad and never emit a false Cover::Inside.
    let far_prefab = Arc::new(CompiledPrefab::new(vec![
        CompiledPrefabPart::cuboid([-10.0, -10.0, 0.0], [10.0, 10.0, 10.0], 1, false, None),
        CompiledPrefabPart::cuboid([0.0, -10.0, 0.0], [10.0, 10.0, 10.0], 1, true, None),
    ]));
    let far_inst = Arc::new(PrefabInstanceSolid::new(far_prefab, [1_000_000.0, 0.0, 0.0], 45.0, 0.01));
    assert_eq!(
        far_inst.cover_material(
            &Aabb::new(Vec3::new(999_999.98, -0.02, 0.02), Vec3::new(1_000_000.02, 0.02, 0.06)),
            1
        ),
        Cover::Mixed,
        "boundary box across cutout at 1e6 m / scale=0.01 must stay Cover::Mixed"
    );
    assert_eq!(
        far_inst.cover_material(
            &Aabb::new(Vec3::new(999_999.92, -0.08, 0.04), Vec3::new(999_999.94, -0.06, 0.06)),
            1
        ),
        Cover::Mixed,
        "outer edge box at 1e6 m / scale=0.01 must stay Cover::Mixed"
    );
    assert_eq!(
        far_inst.cover_material(
            &Aabb::new(Vec3::new(999_999.94, -0.01, 0.04), Vec3::new(999_999.96, 0.01, 0.06)),
            1
        ),
        Cover::Inside,
        "interior box at 1e6 m / scale=0.01 away from cutout and outer edge is Cover::Inside"
    );
}

#[test]
fn supersample_one_classify_and_prefab_material_caches_match_oracle() {
    use crate::prefab::{CompiledPrefab, CompiledPrefabPart, PrefabInstanceSolid};
    use crate::voxel::shape::Sphere;

    let prefab = Arc::new(CompiledPrefab::new(vec![
        CompiledPrefabPart::cuboid([-4.0, -4.0, 0.0], [4.0, 4.0, 4.0], 2, false, None),
        CompiledPrefabPart::cuboid([-2.0, -2.0, 1.0], [2.0, 2.0, 5.0], 5, false, None),
        CompiledPrefabPart::cuboid([-1.0, -1.0, 2.0], [1.0, 1.0, 3.0], 0, true, None),
    ]));
    let inst = PrefabInstanceSolid::new(prefab, [10.0, 20.0, 0.0], 0.35, 1.0);

    // `eval_world_material` matches `eval_world().map(|(m, _)| m)` across interior, cutout, and exterior.
    for z in [0.5, 1.5, 2.5, 4.5, 6.0] {
        for y in [18.0, 20.0, 23.0] {
            for x in [8.0, 10.0, 13.0] {
                let p = Vec3::new(x, y, z);
                assert_eq!(inst.eval_world_material(p), inst.eval_world(p).map(|(m, _)| m));
                assert_eq!(inst.contains(p), inst.eval_world(p).is_some());
            }
        }
    }

    // `cover_material` repeated across materials on the same box hits the TLS geom cache identically.
    let box_a = Aabb::new(Vec3::new(9.5, 19.5, 1.2), Vec3::new(10.5, 20.5, 1.8));
    for m in [2u8, 5, 2, 5, 0] {
        let first = inst.cover_material(&box_a, m);
        let second = inst.cover_material(&box_a, m);
        assert_eq!(first, second);
    }

    // `classify_cell` and `classify_cell_cached` at `supersample == 1` match `supersample == 1` general rule.
    let s1 = Sphere { centre: Vec3::new(1.5, 1.5, 1.5), radius: 1.2 };
    let s2 = Sphere { centre: Vec3::new(2.0, 1.5, 1.5), radius: 1.2 };
    let pieces = [Piece { solid: &s1, material: 7 }, Piece { solid: &s2, material: 3 }];
    let mut col_caches = vec![ColCache::None, ColCache::None];
    let sample_at = |cell: [u32; 3], _sub: [u32; 3]| {
        Vec3::new(f64::from(cell[0]) + 0.5, f64::from(cell[1]) + 0.5, f64::from(cell[2]) + 0.5)
    };
    let mut w1 = 0u64;
    let mut w2 = 0u64;
    for z in 0..4 {
        for y in 0..4 {
            for x in 0..4 {
                let a = classify_cell(&pieces, 1, [x, y, z], &sample_at, &mut w1);
                let b = classify_cell_cached(
                    &pieces,
                    &mut col_caches,
                    &[0, 1],
                    1,
                    [x, y, z],
                    &sample_at,
                    &mut w2,
                );
                assert_eq!(a, b);
                let expected = if s1.contains(sample_at([x, y, z], [0; 3])) {
                    Some((1, 7))
                } else if s2.contains(sample_at([x, y, z], [0; 3])) {
                    Some((1, 3))
                } else {
                    None
                };
                assert_eq!(a, expected);
            }
        }
    }
    assert_eq!(w1, w2);
}
