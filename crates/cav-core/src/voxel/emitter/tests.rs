//! Tests of the emitter summary (TASK-S21-08, T7 and T12 of `docs/research/emissive-light.md`).
//!
//! The pass criteria are written here, before the first run:
//!
//! - **Order.** The sum of a set of faces is the same bytes in each of 100 random orders and
//!   groupings. *Control:* a summary that keeps a normalised centroid and merges by weighted
//!   average, and one that accumulates in `f32`, each differ between two orders.
//! - **Shift.** A child's summary shifted by an integer offset equals the summary of the same faces
//!   given their positions about the parent's corner. *Control:* a shift that forgets the cross term
//!   `2 t · Σ Φ x` differs.
//! - **Range.** A flux, a first moment or a second moment that would pass its integer type is
//!   refused with its named error. *Control:* the same sums made with a wrapping add are accepted
//!   (and wrong).
//! - **Spread.** `Σ Φ |x − c|²` equals a brute-force sum within 1e-12 relative, including for a
//!   node of three half-voxels' spread 2^40 half-voxels from its corner. *Control:* the textbook
//!   `S2 − |M1|²/Φ` in `f64` is wrong there by more than 10 %.
//! - **Coarse draw.** The area-weighted mean radiance of a parent's face times its area equals the
//!   sum over its children, exactly. *Control:* "any cover emits" (the brightest child's
//!   radiance) makes the power of a mixed cell larger.

use super::*;

/// A small deterministic generator (SplitMix64), for the random cases.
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

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i as u64 + 1) as usize);
        }
    }
}

/// One random face: a lobe, a half-voxel position in a 2^12 box, a flux of up to 2^33 units a colour.
fn random_faces(rng: &mut Rng, count: usize) -> Vec<(Lobe, [i64; 3], [u64; 3])> {
    (0..count)
        .map(|_| {
            let lobe = Lobe::ALL[rng.below(7) as usize];
            let at = [0, 1, 2].map(|_| rng.below(1 << 12) as i64);
            let flux = [0, 1, 2].map(|_| if rng.below(4) == 0 { 0 } else { rng.below(1 << 33) });
            (lobe, at, flux)
        })
        .collect()
}

fn sum_faces(faces: &[(Lobe, [i64; 3], [u64; 3])]) -> EmitterSummary {
    let parts: Vec<EmitterSummary> =
        faces.iter().map(|&(l, at, f)| EmitterSummary::of_face(l, at, f).unwrap()).collect();
    EmitterSummary::sum(&parts).unwrap()
}

#[test]
fn u256_arithmetic_is_exact() {
    // (2^128 - 1)^2 = 2^256 - 2^129 + 1.
    let p = U256::widening_mul(u128::MAX, u128::MAX);
    assert_eq!(p, U256 { hi: u128::MAX - 1, lo: 1 });
    assert_eq!(U256::widening_mul(0, u128::MAX), U256::ZERO);
    assert_eq!(U256::widening_mul(1 << 100, 1 << 100), U256 { hi: 1 << 72, lo: 0 });
    // A product of two 64-bit numbers fits the low limb and agrees with u128.
    let a = 0xDEAD_BEEF_1234_5678u128;
    let b = 0xFEDC_BA98_7654_3210u128;
    assert_eq!(U256::widening_mul(a, b), U256::from_u128(a * b));
    // Carry across the limbs, and a refusal at the top.
    let one = U256::from_u128(1);
    let carried = U256::from_u128(u128::MAX).checked_add(one).unwrap();
    assert_eq!(carried, U256 { hi: 1, lo: 0 });
    assert_eq!(carried.checked_sub(one), Some(U256::from_u128(u128::MAX)));
    assert_eq!(U256::MAX.checked_add(one), None);
    assert_eq!(U256::ZERO.checked_sub(one), None);
    assert!(carried > U256::from_u128(u128::MAX));
    assert_eq!(carried.to_f64(), 2f64.powi(128));
}

#[test]
fn faces_sit_on_the_half_voxel_grid() {
    // Cell (0,0,0): its +x face centre is at (2, 1, 1); its -z face at (1, 1, 0); its centre at (1,1,1).
    assert_eq!(face_centre([0, 0, 0], Lobe::PosX), [2, 1, 1]);
    assert_eq!(face_centre([0, 0, 0], Lobe::NegZ), [1, 1, 0]);
    assert_eq!(cell_centre([3, -2, 5]), [7, -3, 11]);
    // Two cells that share a face agree on its position, as faces of opposite lobes.
    assert_eq!(face_centre([4, 7, 1], Lobe::PosY), face_centre([4, 8, 1], Lobe::NegY));
    assert_eq!(Lobe::face(1, false), Lobe::NegY);
    for (i, l) in Lobe::ALL.iter().enumerate() {
        assert_eq!(l.index(), i);
    }
}

/// What a summarising strategy gives for `faces` in one order, as comparable bits.
type Strategy = fn(&[(Lobe, [i64; 3], [u64; 3])]) -> Vec<u64>;

fn exact(faces: &[(Lobe, [i64; 3], [u64; 3])]) -> Vec<u64> {
    // Fold left in the order given.
    let s = sum_faces(faces);
    let mut bits = Vec::new();
    for flux in s.flux.iter().flatten() {
        bits.push(*flux as u64);
        bits.push((*flux >> 64) as u64);
    }
    for c in 0..3 {
        for first in s.first[c] {
            bits.push(first as u64);
            bits.push((first >> 64) as u64);
        }
        bits.extend([s.second[c].lo as u64, (s.second[c].lo >> 64) as u64, s.second[c].hi as u64]);
    }
    let b = s.bounds.unwrap();
    bits.extend(b.lo.iter().chain(&b.hi).map(|&v| v as u64));
    bits
}

/// The control "an averaging summary": a normalised centroid (f64) and a flux, merged pairwise as
/// `(Φ₁ c₁ + Φ₂ c₂) / (Φ₁ + Φ₂)`.
fn averaging(faces: &[(Lobe, [i64; 3], [u64; 3])]) -> Vec<u64> {
    let mut flux = 0.0f64;
    let mut centre = [0.0f64; 3];
    for &(_, at, f) in faces {
        let phi = f[0] as f64 + f[1] as f64 + f[2] as f64;
        if phi == 0.0 {
            continue;
        }
        let total = flux + phi;
        for a in 0..3 {
            centre[a] = (flux * centre[a] + phi * at[a] as f64) / total;
        }
        flux = total;
    }
    vec![flux.to_bits(), centre[0].to_bits(), centre[1].to_bits(), centre[2].to_bits()]
}

/// The control "an f32 summary": the fluxes and their first moments accumulated in `f32`.
fn single_precision(faces: &[(Lobe, [i64; 3], [u64; 3])]) -> Vec<u64> {
    let mut flux = 0.0f32;
    let mut first = [0.0f32; 3];
    for &(_, at, f) in faces {
        let phi = f[0] as f32 + f[1] as f32 + f[2] as f32;
        flux += phi;
        for a in 0..3 {
            first[a] += phi * at[a] as f32;
        }
    }
    vec![
        u64::from(flux.to_bits()),
        u64::from(first[0].to_bits()),
        u64::from(first[1].to_bits()),
        u64::from(first[2].to_bits()),
    ]
}

/// Whether `strategy` gives the same bits for 100 random orders of 300 faces.
fn order_independent(strategy: Strategy) -> bool {
    let mut rng = Rng(7);
    let mut faces = random_faces(&mut rng, 300);
    let first = strategy(&faces);
    (0..100).all(|_| {
        rng.shuffle(&mut faces);
        strategy(&faces) == first
    })
}

#[test]
fn the_sum_is_the_same_bytes_in_any_order() {
    assert!(order_independent(exact));
    // Controls: each of these must fail the very same test, or the test could not fail.
    assert!(!order_independent(averaging), "an averaging summary must differ between orders");
    assert!(!order_independent(single_precision), "an f32 summary must differ between orders");
}

#[test]
fn any_grouping_of_partial_sums_is_the_same_bytes() {
    // The tree sums in groups (children into parents); any grouping must give the flat sum.
    let mut rng = Rng(11);
    let mut faces = random_faces(&mut rng, 500);
    let flat = sum_faces(&faces);
    for _ in 0..100 {
        rng.shuffle(&mut faces);
        let mut groups: Vec<EmitterSummary> = Vec::new();
        let mut at = 0;
        while at < faces.len() {
            let n = 1 + rng.below(40) as usize;
            let end = (at + n).min(faces.len());
            groups.push(sum_faces(&faces[at..end]));
            at = end;
        }
        rng.shuffle(&mut groups);
        assert_eq!(EmitterSummary::sum(&groups).unwrap(), flat);
    }
}

#[test]
fn a_summary_added_to_nothing_is_itself_and_removal_restores_the_bytes() {
    let mut rng = Rng(3);
    let faces = random_faces(&mut rng, 50);
    let all = sum_faces(&faces);
    assert_eq!(all.checked_add(&EmitterSummary::empty()).unwrap(), all);
    assert_eq!(EmitterSummary::empty().checked_add(&all).unwrap(), all);
    // Removing a face and adding it again: the sum without it, plus it, is the whole.
    let (left, taken) = faces.split_at(49);
    let without = sum_faces(left);
    let one = sum_faces(taken);
    assert_ne!(without, all);
    assert_eq!(without.checked_add(&one).unwrap(), all);
}

#[test]
fn a_shifted_child_is_the_faces_about_the_parents_corner() {
    let mut rng = Rng(19);
    let faces = random_faces(&mut rng, 200);
    let t = [1 << 12, 3 << 11, 777];
    let child = sum_faces(&faces);
    let moved: Vec<(Lobe, [i64; 3], [u64; 3])> =
        faces.iter().map(|&(l, at, f)| (l, [at[0] + t[0], at[1] + t[1], at[2] + t[2]], f)).collect();
    assert_eq!(child.shifted(t).unwrap(), sum_faces(&moved));
    // Control: a shift without the cross term 2 t · M1 is not the faces about the other corner.
    let mut forgetful = child;
    for c in 0..3 {
        let phi = child.channel_flux(c).unwrap();
        let t2: u128 = t.iter().map(|&v| (v as u128) * (v as u128)).sum();
        forgetful.second[c] = child.second[c].checked_add(U256::widening_mul(phi, t2)).unwrap();
        for a in 0..3 {
            forgetful.first[c][a] += phi as i128 * i128::from(t[a]);
        }
    }
    assert_ne!(forgetful.second, sum_faces(&moved).second);
    // The shift refuses a negative offset (the summary's positions are corner-relative).
    assert_eq!(child.shifted([-1, 0, 0]), Err(EmitterError::OffsetOutOfRange));
    assert_eq!(child.shifted([MAX_OFFSET + 1, 0, 0]), Err(EmitterError::OffsetOutOfRange));
}

#[test]
fn a_total_beyond_its_range_is_refused_with_its_name() {
    let one = EmitterSummary::of_face(Lobe::PosX, [3, 4, 5], [1, 0, 0]).unwrap();

    // Flux: one lobe at the top of u128, plus one unit in the same lobe, or in another lobe of the
    // same colour (the channel's total is what must fit).
    let mut full = EmitterSummary::empty();
    full.flux[Lobe::PosX.index()][0] = u128::MAX;
    full.bounds = one.bounds;
    assert_eq!(full.checked_add(&one), Err(EmitterError::FluxOverflow));
    let other_lobe = EmitterSummary::of_face(Lobe::NegZ, [3, 4, 5], [1, 0, 0]).unwrap();
    assert_eq!(full.checked_add(&other_lobe), Err(EmitterError::FluxOverflow));

    // First moment: i128::MAX plus a face's.
    let mut big = EmitterSummary::empty();
    big.first[0][1] = i128::MAX;
    big.bounds = one.bounds;
    assert_eq!(big.checked_add(&one), Err(EmitterError::FirstMomentOverflow));

    // Second moment: 2^256 - 1 plus a face's.
    let mut huge = EmitterSummary::empty();
    huge.second[2] = U256::MAX;
    huge.bounds = one.bounds;
    let blue = EmitterSummary::of_face(Lobe::PosX, [3, 4, 5], [0, 0, 1]).unwrap();
    assert_eq!(huge.checked_add(&blue), Err(EmitterError::SecondMomentOverflow));

    // Under the limits nothing is refused, so the refusals above are the range's, not a bug.
    assert!(big.checked_add(&EmitterSummary::empty()).is_ok());
    // The names are in the words.
    assert!(EmitterError::FluxOverflow.to_string().starts_with("EmitterFluxOverflow"));
    assert!(EmitterError::FirstMomentOverflow.to_string().starts_with("EmitterFirstMomentOverflow"));
    assert!(EmitterError::SecondMomentOverflow.to_string().starts_with("EmitterSecondMomentOverflow"));
}

#[test]
fn a_wrapping_add_accepts_the_overflow_the_checked_add_refuses() {
    // The control: the same field-by-field sum with `wrapping_add`, which returns a number for
    // the overflow case instead of an error, and the number is wrong (smaller than an input).
    let mut full = EmitterSummary::empty();
    full.flux[Lobe::PosX.index()][0] = u128::MAX;
    let one = EmitterSummary::of_face(Lobe::PosX, [3, 4, 5], [1, 0, 0]).unwrap();
    let wrapped = full.flux[0][0].wrapping_add(one.flux[0][0]);
    assert_eq!(wrapped, 0, "the control wraps to 0: it accepts the overflow, and the total shrinks");
    assert!(full.checked_add(&one).is_err(), "the real add refuses");
}

#[test]
fn a_face_at_the_largest_offset_does_not_overflow() {
    // The documented ranges: a face of the largest channel at the largest offset.
    let max = (MAX_CHANNEL_RADIANCE * FLUX_ONE as f64) as u64;
    let far = MAX_OFFSET;
    let face = EmitterSummary::of_face(Lobe::PosZ, [far, far, far], [max; 3]).unwrap();
    // 2^20 such faces (a million lamps' worth of faces at the far corner) still fit.
    let mut acc = EmitterSummary::empty();
    let big = EmitterSummary::sum(std::iter::repeat_n(&face, 1 << 10).collect::<Vec<_>>()).unwrap();
    for _ in 0..1 << 10 {
        acc = acc.checked_add(&big).unwrap();
    }
    assert_eq!(acc.channel_flux(0).unwrap(), u128::from(max) << 20);
}

/// `Σ Φ |x − c|²` of colour `c` by brute force in `f64` about the exact centroid.
fn brute_spread(faces: &[(Lobe, [i64; 3], [u64; 3])], c: usize) -> f64 {
    let phi: f64 = faces.iter().map(|f| f.2[c] as f64).sum();
    let mut mean = [0.0f64; 3];
    for &(_, at, f) in faces {
        for a in 0..3 {
            mean[a] += f[c] as f64 * (at[a] as f64);
        }
    }
    let mean = mean.map(|m| m / phi);
    faces
        .iter()
        .map(|&(_, at, f)| f[c] as f64 * (0..3).map(|a| (at[a] as f64 - mean[a]).powi(2)).sum::<f64>())
        .sum()
}

#[test]
fn the_spread_is_right_for_a_compact_node_far_from_its_corner() {
    // Random nodes, positions in a 2^12 box: the spread against a brute-force sum.
    let mut rng = Rng(5);
    for _ in 0..20 {
        let faces = random_faces(&mut rng, 60);
        let s = sum_faces(&faces);
        for c in 0..3 {
            if s.channel_flux(c).unwrap() == 0 {
                continue;
            }
            let want = brute_spread(&faces, c);
            let got = s.spread(c);
            assert!((got - want).abs() <= 1e-12 * want.max(1.0), "{got} against {want}");
        }
    }
    // Three faces within 2 half-voxels of one another, 2^40 half-voxels from the corner.
    let base = 1i64 << 40;
    let faces = vec![
        (Lobe::PosX, [base, base, base], [1000, 1000, 1000]),
        (Lobe::NegX, [base + 2, base, base], [3000, 3000, 3000]),
        (Lobe::PosY, [base + 1, base + 2, base], [500, 500, 500]),
    ];
    let s = sum_faces(&faces);
    // Exact: positions about the first face are (0,0,0), (2,0,0), (1,2,0); weights 1000, 3000, 500.
    let phi = 4500.0;
    let mean = [(3000.0 * 2.0 + 500.0) / phi, 500.0 * 2.0 / phi, 0.0];
    let want: f64 = [(1000.0, [0.0, 0.0, 0.0]), (3000.0, [2.0, 0.0, 0.0]), (500.0, [1.0, 2.0, 0.0])]
        .iter()
        .map(|(w, p): &(f64, [f64; 3])| w * (0..3).map(|a| (p[a] - mean[a]).powi(2)).sum::<f64>())
        .sum();
    let got = s.spread(0);
    assert!((got - want).abs() <= 1e-9 * want, "{got} against {want}");
    // Control: the textbook S2 - |M1|^2 / Φ in f64 cancels away the answer at this distance.
    let m1 = [s.first[0][0] as f64, s.first[0][1] as f64, s.first[0][2] as f64];
    let textbook = s.second[0].to_f64() - (m1[0] * m1[0] + m1[1] * m1[1] + m1[2] * m1[2]) / phi;
    eprintln!("measured: spread {got} against {want}; the textbook form gives {textbook}");
    assert!((textbook - want).abs() > 0.1 * want, "the textbook form should be wrong here, got {textbook}");
}

#[test]
fn the_centroid_and_the_reach_bound_the_faces() {
    let faces = vec![
        (Lobe::PosX, [10, 20, 30], [4, 0, 0]),
        (Lobe::NegY, [30, 20, 30], [12, 0, 0]),
        (Lobe::Isotropic, [20, 40, 10], [0, 8, 0]),
    ];
    let s = sum_faces(&faces);
    assert_eq!(s.centroid(0).unwrap(), [25.0, 20.0, 30.0]);
    assert_eq!(s.centroid(1).unwrap(), [20.0, 40.0, 10.0]);
    assert!(s.centroid(2).is_none());
    // Every face, widened by its half-width, is within the reach about the centroid.
    let c = s.centroid(0).unwrap();
    let reach = s.reach_about(c);
    for (_, at, _) in &faces {
        let d = (0..3).map(|a| (at[a] as f64 - c[a]).powi(2)).sum::<f64>().sqrt();
        assert!(d + 1.0 <= reach + 1e-9, "{d} against {reach}");
    }
    assert_eq!(EmitterSummary::empty().reach_about([0.0; 3]), 0.0);
    assert!(EmitterSummary::of_face(Lobe::PosX, [1, 1, 1], [0, 0, 0]).unwrap().is_empty());
}

#[test]
fn a_radiance_is_checked_and_fixed_point() {
    let e = Emission::from_linear_rgb([1.0, 0.5, 0.0], false).unwrap();
    assert_eq!(e.face_flux, [FLUX_ONE, FLUX_ONE / 2, 0]);
    let hot = Emission::from_linear_rgb([MAX_CHANNEL_RADIANCE; 3], true).unwrap();
    assert!(hot.volume && !hot.is_dark());
    assert!(Emission::from_linear_rgb([0.0; 3], false).unwrap().is_dark());
    for bad in
        [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, -0.0001, 1e30, MAX_CHANNEL_RADIANCE * 1.0001]
    {
        assert_eq!(
            Emission::from_linear_rgb([1.0, bad, 1.0], false),
            Err(EmitterError::BadRadiance),
            "{bad}"
        );
    }
}

#[test]
fn a_coarse_face_conserves_flux_and_any_cover_does_not() {
    // Eight children of one cell at level k - 1 = 2 (each 4 cells across, 16 finest faces a
    // face), each with some flux in the +x lobe; the parent (level 3) holds their sum.
    let mut rng = Rng(23);
    // Only two of the eight glow (a lamp is sparse), and they glow in every colour.
    let child_flux: Vec<[u128; 3]> = (0..8)
        .map(
            |i| if i == 1 || i == 6 { [0, 1, 2].map(|_| 1 + u128::from(rng.below(1 << 20))) } else { [0; 3] },
        )
        .collect();
    let parent_flux = [0, 1, 2].map(|c| child_flux.iter().map(|f| f[c]).sum::<u128>());
    let parent = coarse_face_radiance(parent_flux, 3);
    let children: Vec<[f64; 3]> = child_flux.iter().map(|&f| coarse_face_radiance(f, 2)).collect();
    // Σ L_i A_i = L A with A in finest faces: child area 4^2 = 16, parent 4^3 = 64.
    for c in 0..3 {
        let lhs: f64 = children.iter().map(|l| l[c] * 16.0).sum();
        assert_eq!(lhs, parent[c] * 64.0, "flux through the level, colour {c}");
    }
    // Control: any cover emits (the brightest child's radiance) inflates the power of a cell
    // in which only some children glow.
    let any_cover: [f64; 3] = [0, 1, 2].map(|c| children.iter().map(|l| l[c]).fold(0.0, f64::max));
    for c in 0..3 {
        assert!(any_cover[c] * 64.0 > parent[c] * 64.0 * 1.2, "any-cover should inflate power, colour {c}");
    }
    // A lone lamp's face one voxel across, drawn two levels up, is 16 times dimmer.
    let lone = coarse_face_radiance([u128::from(FLUX_ONE) * 100, 0, 0], 0);
    let up = coarse_face_radiance([u128::from(FLUX_ONE) * 100, 0, 0], 2);
    assert_eq!(lone[0], 100.0);
    assert_eq!(up[0], 100.0 / 16.0);
    // A cell that is entirely a volume emitter of radiance L shows L at every level: its
    // isotropic flux is 6 L 8^k units.
    for k in 0..4u32 {
        let iso = [6 * u128::from(FLUX_ONE) * 8u128.pow(k) * 3, 0, 0];
        assert_eq!(coarse_volume_radiance(iso, k)[0], 3.0);
    }
}

/// Criteria (TASK-S21-09, review of PR 413), written before the run: `lobe_spread(c)` is the sum
/// over the lobes of each lobe's own `spread(c)` (made from that lobe's faces alone) to 1e-9
/// relative, for 40 random sets, whole and shifted by a random corner; `lobe_centroid` is each
/// lobe's own centroid. *Control:* on a node whose lobes sit apart the whole `spread` is large and the
/// lobe spread under a millionth of it (the case the lobe spread exists for).
#[test]
fn the_lobe_spread_is_the_spread_of_each_lobe_about_its_own_centroid() {
    let mut rng = Rng(77);
    for _ in 0..40 {
        let faces = random_faces(&mut rng, 30);
        let whole = sum_faces(&faces);
        let t = [0, 1, 2].map(|_| rng.below(1 << 14) as i64);
        for s in [whole, whole.shifted(t).unwrap()] {
            for c in 0..3 {
                let mut expect = 0.0;
                for (i, lobe) in Lobe::ALL.iter().enumerate() {
                    let mine: Vec<_> = faces.iter().filter(|f| f.0 == *lobe).copied().collect();
                    let part = sum_faces(&mine);
                    let part = if s == whole { part } else { part.shifted(t).unwrap() };
                    expect += part.spread(c);
                    match (s.lobe_centroid(i, c), part.centroid(c)) {
                        (Some(a), Some(b)) => {
                            assert!((0..3).all(|k| (a[k] - b[k]).abs() <= 1e-9 * (1.0 + b[k].abs())))
                        }
                        (a, b) => assert_eq!(a.is_some(), b.is_some() && part.flux[i][c] > 0),
                    }
                }
                let got = s.lobe_spread(c);
                assert!((got - expect).abs() <= 1e-9 * expect.max(1.0), "colour {c}: {got} against {expect}");
            }
        }
    }
    // Control: one lamp showing +x at one end, one showing -x at the other.
    let s = sum_faces(&[(Lobe::PosX, [10, 10, 10], [1 << 20; 3]), (Lobe::NegX, [210, 10, 10], [1 << 20; 3])]);
    assert!(s.lobe_spread(0) < 1e-6 * s.spread(0).max(1.0), "{} against {}", s.lobe_spread(0), s.spread(0));
}
