//! Tests of the recipe (S25, TASK-S24-05, rows K4 and X7). Each states its criterion before the
//! number it is held to, and has a control arm that fails when the property is broken.

use super::*;
use crate::voxel::world::Terrain;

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

    // A balanced tree of 255 nodes passes (depth 8); 259 nodes do not.
    let tree = |levels: usize| {
        let mut e = Expr::Const(1.0);
        for _ in 1..levels {
            e = Expr::Add(boxed(e.clone()), boxed(e));
        }
        e
    };
    assert_eq!(tree(8).size().0, 255);
    assert!(tree(8).validate("e").is_ok());
    let wide = Expr::Add(boxed(tree(8)), boxed(Expr::Add(boxed(Expr::Const(0.0)), boxed(Expr::Const(0.0)))));
    assert_eq!(wide.size().0, 255 + 3 + 1);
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
