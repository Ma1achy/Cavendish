//! `TASK-S6-30`: `R1`, the closed-form modal wind-sway driver (`Gait::Sway`, `chain_modes`,
//! `docs/research/sway.md` §2.1–2.2), checking the pre-registered criteria `SWY-1 .. SWY-5` and
//! their paired failing controls in `docs/slices/S6/TASK-S6-30-report.md`.

use std::f64::consts::{PI, TAU};
use std::sync::Arc;

use cav_core::forward::{Instrument, PHASE_TOLERANCE, Reader, Sign, Source};
use cav_core::polyhedral::Faceted;
use cav_core::recipe::banned_calls;
use cav_core::time::{SPAN, Time, turns};
use cav_core::trig::sin_cos_turns;
use cav_core::wind::AnalyticWind;
use cav_core::{Pose, Vec3};
use cav_sim::exact::ExactBody;
use cav_sim::read;
use cav_sim::{
    BodySpec, BoneSpec, ChainBeamSpec, Gait, Motion, Representation, RigSpec, Rigged, SceneSpec, ShapeKind,
    ShapeSpec, Skin, SwayJointSpec, SwaySpec, SwayWindProfile, SwayWindSpec, TowerSpec, chain_modes,
    chain_modes_with, dev,
};

/// 64-bit FNV-1a digest over `u64` words (little-endian bytes), matching `wind::tests`.
fn fnv1a(words: impl IntoIterator<Item = u64>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for w in words {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Continuous Euler–Bernoulli clamped-free cantilever frequency `f_k` (`k = 0` fundamental,
/// `k = 1` second mode), in hertz (`docs/research/sway/articulated.py` `eb_cantilever`).
fn euler_bernoulli_cantilever_hz(length_m: f64, ei_n_m2: f64, rho_a_kg_per_m: f64, mode: usize) -> f64 {
    let lambda = [1.875_104_068_711_961, 4.694_091_132_974_174, 7.854_757_438_237_612][mode];
    (lambda * lambda) / (TAU * length_m * length_m) * (ei_n_m2 / rho_a_kg_per_m).sqrt()
}

fn cuboid_part(size: [f64; 3], pitch: f64, representation: Representation) -> ShapeSpec {
    ShapeSpec {
        kind: ShapeKind::Cuboid { size },
        pitch,
        supersample: 2,
        material: None,
        parts: Vec::new(),
        representation,
    }
}

/// Builds an `n`-piece vertical oak cantilever `RigSpec` (`L = 7 m`, `r = 0.2 m`, `E = 11 GPa`,
/// `ρ = 750 kg/m³`) under [`Gait::Sway`].
fn oak_cantilever_rig(n: usize, base_stiffness_factor: f64, wind: SwayWindSpec) -> RigSpec {
    let length = 7.0;
    let r = 0.20;
    let e = 11.0e9;
    let rho = 750.0;
    let ell = length / (n as f64);
    let seg_mass = rho * PI * r * r * ell;
    let side = (PI.sqrt()) * r;
    let part = cuboid_part([side, side, ell], 0.25, Representation::Pieces);
    let bones = (0..n)
        .map(|i| BoneSpec {
            name: format!("seg-{i}"),
            parent: (i > 0).then(|| format!("seg-{}", i - 1)),
            head: [0.0, 0.0, (i as f64) * ell],
            centre: [0.0, 0.0, (i as f64 + 0.5) * ell],
            part: part.clone(),
            mass: seg_mass,
        })
        .collect();
    RigSpec {
        bones,
        gait: Gait::Sway(Box::new(SwaySpec {
            wind,
            youngs_modulus: e,
            section_radius: r,
            damping_ratio: 0.05,
            drag_coefficient: 1.0,
            air_density: 1.225,
            base_stiffness_factor,
            max_modes: n,
            scale: 1.0,
            vogel_exponent: 0.0,
            include_mean_lean: true,
            anchor: [0.0, 0.0, 0.0],
            joints: Vec::new(),
            tolerance: None,
        })),
        skin: Skin::Bones,
    }
}

/// Builds a 6-piece branched broadleaf tree rig (4 trunk segments + 2 off-axis oblique branches
/// carrying crown mass and foliage drag, total mass `1 925 kg`, matching `sway.md` §2.1's scale).
fn branched_tree_rig(wind: SwayWindSpec, scale: f64) -> (RigSpec, Vec<[f64; 3]>) {
    // Dyadic cuboid extents (`2 * k * pitch` with `pitch = 0.125 m`) so every bone's body-frame
    // voxel tree partitions its prism without cut-cell multipole truncation while turning freely in 3-D.
    let pitch = 0.125;
    let sizes = [
        [0.50, 0.50, 1.50], // stem-0: z in [0.0, 1.5]
        [0.50, 0.50, 1.50], // stem-1: z in [1.5, 3.0]
        [0.25, 0.25, 1.50], // stem-2: z in [3.0, 4.5]
        [0.25, 0.25, 1.50], // stem-3: z in [4.5, 6.0]
        [1.50, 0.25, 0.25], // branch-east: extends +x from (0, 0, 4.5)
        [0.25, 1.50, 0.25], // branch-north: extends +y from (0, 0, 6.0)
    ];
    let bones = vec![
        BoneSpec {
            name: "stem-0".into(),
            parent: None,
            head: [0.0, 0.0, 0.0],
            centre: [0.0, 0.0, 0.75],
            part: cuboid_part(sizes[0], pitch, Representation::Pieces),
            mass: 520.0,
        },
        BoneSpec {
            name: "stem-1".into(),
            parent: Some("stem-0".into()),
            head: [0.0, 0.0, 1.50],
            centre: [0.0, 0.0, 2.25],
            part: cuboid_part(sizes[1], pitch, Representation::Pieces),
            mass: 420.0,
        },
        BoneSpec {
            name: "stem-2".into(),
            parent: Some("stem-1".into()),
            head: [0.0, 0.0, 3.00],
            centre: [0.0, 0.0, 3.75],
            part: cuboid_part(sizes[2], pitch, Representation::Pieces),
            mass: 310.0,
        },
        BoneSpec {
            name: "stem-3".into(),
            parent: Some("stem-2".into()),
            head: [0.0, 0.0, 4.50],
            centre: [0.0, 0.0, 5.25],
            part: cuboid_part(sizes[3], pitch, Representation::Pieces),
            mass: 220.0,
        },
        BoneSpec {
            name: "branch-east".into(),
            parent: Some("stem-2".into()),
            head: [0.0, 0.0, 4.50],
            centre: [0.75, 0.0, 4.85],
            part: cuboid_part(sizes[4], pitch, Representation::Pieces),
            mass: 235.0,
        },
        BoneSpec {
            name: "branch-north".into(),
            parent: Some("stem-3".into()),
            head: [0.0, 0.0, 6.00],
            centre: [0.0, 0.75, 6.35],
            part: cuboid_part(sizes[5], pitch, Representation::Pieces),
            mass: 220.0,
        },
    ];
    let rig = RigSpec {
        bones,
        gait: Gait::Sway(Box::new(SwaySpec {
            wind,
            youngs_modulus: 9.5e9,
            section_radius: 0.20,
            damping_ratio: 0.05,
            drag_coefficient: 1.15,
            air_density: 1.225,
            base_stiffness_factor: 2.0,
            max_modes: 6,
            scale,
            vogel_exponent: -0.3,
            include_mean_lean: true,
            anchor: [6.0, 0.5, 0.0],
            joints: vec![
                SwayJointSpec {
                    bone: "stem-1".into(),
                    length: Some(1.50),
                    radius: Some(0.18),
                    youngs_modulus: None,
                    drag_area: Some(1.2),
                    drag_centre: None,
                    inertia: None,
                    damping_ratio: None,
                },
                SwayJointSpec {
                    bone: "stem-2".into(),
                    length: Some(1.50),
                    radius: Some(0.15),
                    youngs_modulus: None,
                    drag_area: Some(2.4),
                    drag_centre: None,
                    inertia: None,
                    damping_ratio: None,
                },
                SwayJointSpec {
                    bone: "stem-3".into(),
                    length: Some(1.50),
                    radius: Some(0.12),
                    youngs_modulus: None,
                    drag_area: Some(4.5),
                    drag_centre: None,
                    inertia: None,
                    damping_ratio: None,
                },
                SwayJointSpec {
                    bone: "branch-east".into(),
                    length: Some(1.50),
                    radius: Some(0.09),
                    youngs_modulus: None,
                    drag_area: Some(6.0),
                    drag_centre: None,
                    inertia: None,
                    damping_ratio: None,
                },
                SwayJointSpec {
                    bone: "branch-north".into(),
                    length: Some(1.50),
                    radius: Some(0.09),
                    youngs_modulus: None,
                    drag_area: Some(6.0),
                    drag_centre: None,
                    inertia: None,
                    damping_ratio: None,
                },
            ],
            tolerance: None,
        })),
        skin: Skin::Bones,
    };
    (rig, sizes.to_vec())
}

fn make_tetrahedron(v: [Vec3; 4]) -> Faceted {
    let raw = [[0_u32, 1, 2, 3], [0, 3, 1, 2], [0, 2, 3, 1], [1, 3, 2, 0]];
    let mut tris = Vec::with_capacity(4);
    for [a, b, c, opp] in raw {
        let (va, vb, vc, vo) = (v[a as usize], v[b as usize], v[c as usize], v[opp as usize]);
        let n = (vb - va).cross(vc - va);
        if n.dot(va - vo) >= 0.0 {
            tris.push([a, b, c]);
        } else {
            tris.push([a, c, b]);
        }
    }
    Faceted::indexed(v.to_vec(), &tris).expect("valid non-degenerate Kuhn tetrahedron")
}

/// Splits an axis-aligned cuboid `[±sx/2, ±sy/2, ±sz/2]` around `origin` into the 6 Kuhn
/// tetrahedra (`docs/slices/S6.md` §2), each occupying exactly `1/6` of the cuboid's volume.
fn kuhn_tetrahedra_vertices(origin: Vec3, size: [f64; 3]) -> [[Vec3; 4]; 6] {
    let hx = 0.5 * size[0];
    let hy = 0.5 * size[1];
    let hz = 0.5 * size[2];
    let corner = |ix: usize, iy: usize, iz: usize| -> Vec3 {
        Vec3::new(
            origin.x + if ix == 0 { -hx } else { hx },
            origin.y + if iy == 0 { -hy } else { hy },
            origin.z + if iz == 0 { -hz } else { hz },
        )
    };
    let c000 = corner(0, 0, 0);
    let c111 = corner(1, 1, 1);
    [
        [c000, corner(1, 0, 0), corner(1, 1, 0), c111],
        [c000, corner(1, 0, 0), corner(1, 0, 1), c111],
        [c000, corner(0, 1, 0), corner(1, 1, 0), c111],
        [c000, corner(0, 1, 0), corner(0, 1, 1), c111],
        [c000, corner(0, 0, 1), corner(1, 0, 1), c111],
        [c000, corner(0, 0, 1), corner(0, 1, 1), c111],
    ]
}

fn scene_for_tree(rig: RigSpec, position: [f64; 3], duration: f64) -> SceneSpec {
    let mut scene = dev::void();
    scene.array.towers = vec![TowerSpec::at("tower 1", [0.0, 0.0, 0.0])];
    scene.array.instrument.cycle = 2.0;
    scene.duration = duration;
    let mut body = BodySpec::moving("oak", 0.0, Motion::Static { position });
    body.rig = Some(Box::new(rig));
    scene.bodies = vec![body];
    assert_eq!(scene.validate(), Ok(()));
    scene
}

// =================================================================================================
// SWY-1: Cantilever beam modal accuracy (`chain_modes` & `RigSpec` modal compilation) + controls.

#[test]
fn swy1_cantilever_chain_modes_and_rig_modal_compilation() {
    let (e, rho, r, length): (f64, f64, f64, f64) = (11.0e9, 750.0, 0.20, 7.0);
    let ei = e * PI * r.powi(4) / 4.0;
    let rho_a = rho * PI * r * r;
    let f1_eb = euler_bernoulli_cantilever_hz(length, ei, rho_a, 0);
    let f2_eb = euler_bernoulli_cantilever_hz(length, ei, rho_a, 1);

    let modes_6 = chain_modes(6, length, ei, rho_a).unwrap();
    let modes_8 = chain_modes(8, length, ei, rho_a).unwrap();
    let modes_16 = chain_modes(16, length, ei, rho_a).unwrap();
    let err_f1_8 = (modes_8[0].frequency_hz / f1_eb - 1.0) * 100.0;
    let err_f2_6 = (modes_6[1].frequency_hz / f2_eb - 1.0) * 100.0;
    let err_f1_16 = (modes_16[0].frequency_hz / f1_eb - 1.0) * 100.0;

    // B2: 500 kg crown tip mass at N = 8 against (1/2π) √(3 EI / (L³ (M_tip + 0.2357 ρA L))).
    let tip_mass = 500.0;
    let f1_crown_ref = (3.0 * ei / (length.powi(3) * (tip_mass + 0.2357 * rho_a * length))).sqrt() / TAU;
    let modes_crown_8 = chain_modes_with(&ChainBeamSpec {
        pieces: 8,
        length_m: length,
        ei_n_m2: ei,
        rho_a_kg_per_m: rho_a,
        tip_mass_kg: tip_mass,
        base_stiffness_factor: 2.0,
        gravity_m_per_s2: None,
    })
    .unwrap();
    let err_crown_8 = (modes_crown_8[0].frequency_hz / f1_crown_ref - 1.0) * 100.0;

    // B3: gravitational P-Δ softening lowers f1 slightly (~ -0.49 % at N = 16, 500 kg tip mass),
    // and an extreme buckling load is refused cleanly.
    let f1_no_g = chain_modes_with(&ChainBeamSpec {
        pieces: 16,
        length_m: length,
        ei_n_m2: ei,
        rho_a_kg_per_m: rho_a,
        tip_mass_kg: tip_mass,
        base_stiffness_factor: 2.0,
        gravity_m_per_s2: None,
    })
    .unwrap()[0]
        .frequency_hz;
    let f1_with_g = chain_modes_with(&ChainBeamSpec {
        pieces: 16,
        length_m: length,
        ei_n_m2: ei,
        rho_a_kg_per_m: rho_a,
        tip_mass_kg: tip_mass,
        base_stiffness_factor: 2.0,
        gravity_m_per_s2: Some(9.81),
    })
    .unwrap()[0]
        .frequency_hz;
    let p_delta_shift_pct = (f1_with_g / f1_no_g - 1.0) * 100.0;
    assert!(
        (-1.0..-0.1).contains(&p_delta_shift_pct),
        "P-Δ shift {p_delta_shift_pct:.3}% expected around -0.49%"
    );
    assert!(
        chain_modes_with(&ChainBeamSpec {
            pieces: 8,
            length_m: length,
            ei_n_m2: ei,
            rho_a_kg_per_m: rho_a,
            tip_mass_kg: 1.0e9,
            base_stiffness_factor: 2.0,
            gravity_m_per_s2: Some(9.81),
        })
        .is_err(),
        "buckled column must be refused"
    );

    // RigSpec N = 8 compiled under Gait::Sway reproduces chain_modes(8, ...) to <= 1e-12 relative
    // and satisfies M_rel-orthonormality |φ_r^T M_rel φ_s - δ_{rs}| <= 1e-12.
    let rig_8 = oak_cantilever_rig(8, 2.0, SwayWindSpec::default());
    let compiled_8 = rig_8.compiled().unwrap();
    let rig_modes = compiled_8.sway_modes().unwrap();
    let rig_cross_modes = compiled_8.sway_cross_modes().unwrap();
    assert_eq!(rig_modes.len(), 8);
    let mut worst_rig_vs_chain = 0.0_f64;
    for r in 0..8 {
        let rel_u = ((rig_modes[r].frequency_hz - modes_8[r].frequency_hz) / modes_8[r].frequency_hz).abs();
        let rel_v =
            ((rig_cross_modes[r].frequency_hz - modes_8[r].frequency_hz) / modes_8[r].frequency_hz).abs();
        worst_rig_vs_chain = worst_rig_vs_chain.max(rel_u).max(rel_v);
    }

    let ell = length / 8.0;
    let m_seg = rho_a * ell;
    let i_seg = m_seg * ell * ell / 12.0;
    let mut m_rel = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        for (j, row) in m_rel.iter_mut().enumerate().take(i + 1) {
            let aj = ((i - j) as f64 + 0.5) * ell;
            for (l, cell) in row.iter_mut().enumerate().take(i + 1) {
                let al = ((i - l) as f64 + 0.5) * ell;
                *cell += m_seg * aj * al + i_seg;
            }
        }
    }
    let mut worst_ortho = 0.0_f64;
    for r in 0..8 {
        for s in 0..8 {
            let mut dot = 0.0;
            for (j, row) in m_rel.iter().enumerate() {
                for (l, &m_jl) in row.iter().enumerate() {
                    dot += rig_modes[r].joint_angles[j] * m_jl * rig_modes[s].joint_angles[l];
                }
            }
            let want = if r == s { 1.0 } else { 0.0 };
            worst_ortho = worst_ortho.max((dot - want).abs());
        }
    }

    // Extreme-scale Frobenius-scaled Jacobi diagonalisation check (`F ~ 1e+160` where unscaled
    // `frob2` overflows to `+∞` and `F ~ 1e-160` where unscaled `frob2` underflows to `0`).
    let check_extreme_scale = |ei_ext: f64, rho_ext: f64, scale_sqrt: f64| {
        let len_ext = 8.0;
        let modes_ext = chain_modes(8, len_ext, ei_ext, rho_ext).unwrap();
        let beta1 = 1.875_104_068_711_961_f64;
        let f1_eb_ext = (beta1 * beta1 / (TAU * len_ext * len_ext)) * scale_sqrt;
        let err_ext = (modes_ext[0].frequency_hz / f1_eb_ext - 1.0) * 100.0;
        assert!(err_ext.abs() <= 1.0, "extreme-scale f1 error {err_ext:.4}% exceeds 1.0%");
        let ell_ext = 1.0_f64;
        let m_seg_ext = rho_ext * ell_ext;
        let i_seg_ext = m_seg_ext / 12.0;
        let mut m_ext = [[0.0_f64; 8]; 8];
        for i in 0..8 {
            for (j, row) in m_ext.iter_mut().enumerate().take(i + 1) {
                let aj = (i - j) as f64 + 0.5;
                for (l, cell) in row.iter_mut().enumerate().take(i + 1) {
                    let al = (i - l) as f64 + 0.5;
                    *cell += m_seg_ext * aj * al + i_seg_ext;
                }
            }
        }
        let mut worst_ext_ortho = 0.0_f64;
        for r in 0..8 {
            for s in 0..8 {
                let mut dot = 0.0;
                for (j, row) in m_ext.iter().enumerate() {
                    for (l, &m_jl) in row.iter().enumerate() {
                        dot += (modes_ext[r].joint_angles[j] * m_jl) * modes_ext[s].joint_angles[l];
                    }
                }
                let want = if r == s { 1.0 } else { 0.0 };
                worst_ext_ortho = worst_ext_ortho.max((dot - want).abs());
            }
        }
        assert!(worst_ext_ortho <= 1.0e-12, "extreme-scale M-ortho {worst_ext_ortho:e}");
    };
    check_extreme_scale(1.0e-140, 1.0e20, 1.0e-80);
    check_extreme_scale(1.0e140, 1.0e-20, 1.0e80);
    assert!(
        chain_modes(8, 8.0, 1.0e-300, 1.0e300).is_err(),
        "control: beyond-f64 flexibility overflow must return Err rather than NaN"
    );

    // Paired failing control (a): N = 1 piece misses Euler–Bernoulli f1 by >= 20 %.
    let f1_one = chain_modes(1, length, ei, rho_a).unwrap()[0].frequency_hz;
    let err_f1_1 = (f1_one / f1_eb - 1.0) * 100.0;

    // Paired failing control (b): uniform base spring (k_0 = EI / l, factor = 1.0) misses 1 % at N = 8
    // both in chain_modes_with and on RigSpec.
    let f1_uniform_8 = chain_modes_with(&ChainBeamSpec {
        pieces: 8,
        length_m: length,
        ei_n_m2: ei,
        rho_a_kg_per_m: rho_a,
        tip_mass_kg: 0.0,
        base_stiffness_factor: 1.0,
        gravity_m_per_s2: None,
    })
    .unwrap()[0]
        .frequency_hz;
    let err_uniform_8 = (f1_uniform_8 / f1_eb - 1.0) * 100.0;
    let rig_uniform_8 = oak_cantilever_rig(8, 1.0, SwayWindSpec::default()).compiled().unwrap();
    let err_rig_uniform_8 = (rig_uniform_8.sway_modes().unwrap()[0].frequency_hz / f1_eb - 1.0) * 100.0;

    println!(
        "SWY-1: EB f1={f1_eb:.5} Hz, f2={f2_eb:.5} Hz | N=8 f1={:.5} Hz ({err_f1_8:+.3}%), N=16 ({err_f1_16:+.3}%), \
         N=6 f2={:.5} Hz ({err_f2_6:+.2}%) | 500 kg crown N=8={:.5} Hz ({err_crown_8:+.3}%) | \
         RigSpec vs chain_modes rel={worst_rig_vs_chain:.3e}, M-ortho={worst_ortho:.3e} | \
         controls: N=1 err={err_f1_1:+.2}%, uniform base N=8 err={err_uniform_8:+.3}% (rig {err_rig_uniform_8:+.3}%)",
        modes_8[0].frequency_hz, modes_6[1].frequency_hz, modes_crown_8[0].frequency_hz,
    );

    assert!(err_f1_8.abs() <= 1.0, "N=8 f1 error {err_f1_8:.4}% exceeds 1.0%");
    assert!(err_f2_6.abs() <= 5.0, "N=6 f2 error {err_f2_6:.4}% exceeds 5.0%");
    assert!(err_crown_8.abs() <= 1.0, "N=8 crown f1 error {err_crown_8:.4}% exceeds 1.0%");
    assert!(worst_rig_vs_chain <= 1.0e-12, "RigSpec vs chain_modes {worst_rig_vs_chain:e}");
    assert!(worst_ortho <= 1.0e-12, "M-orthonormality residual {worst_ortho:e}");
    assert!(err_f1_1.abs() >= 20.0, "control (a): N=1 error {err_f1_1:.2}% must be >= 20%");
    assert!(
        err_uniform_8.abs() > 1.0,
        "control (b): uniform base spring at N=8 ({err_uniform_8:.3}%) must miss 1%"
    );
    assert!(err_rig_uniform_8.abs() > 1.0, "control (b) on RigSpec ({err_rig_uniform_8:.3}%) must miss 1%");
}

// =================================================================================================
// SWY-2: Exact per-piece gravity at 10 gust instants vs independent moved-tetrahedra & ExactBody.

type PlaceFn = Box<dyn Fn(Time) -> Vec3 + Sync>;

struct CompositeSource {
    parts: Vec<ExactBody<PlaceFn>>,
}

impl Source for CompositeSource {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        let mut sum = [0.0; 2];
        for p in &self.parts {
            let d = p.difference(tower, heights, lower, upper, time);
            sum[0] += d[0];
            sum[1] += d[1];
        }
        sum
    }
}

#[test]
fn swy2_swaying_tree_rig_gravity_matches_moved_tetrahedra_and_per_bone_closed_form_at_ten_gust_times() {
    let wind = SwayWindSpec {
        seed: 20_261_209,
        direction: [0.8, 0.6],
        ground_z: 0.0,
        reference_height: 10.0,
        u_star: 0.85,
        profile: SwayWindProfile::LogLaw { roughness_length: 0.10, displacement: 0.0 },
        gust_harmonics: 64,
        min_frequency: 0.02,
        max_frequency: 2.5,
        lateral_scale: 1.0,
        lateral_spread: 2.8,
    };
    let tree_pos = [6.0, 0.5, 0.0];
    let tree_origin = Vec3::from_array(tree_pos);
    let (rig, sizes) = branched_tree_rig(wind, 1.0);
    let scene = scene_for_tree(rig.clone(), tree_pos, 32.0);
    let instrument = Instrument::aion10();
    let phase_scale = instrument.phase_scale();
    let flight_duration = 2.0 * instrument.half_sequence;
    let tower = Vec3::ZERO;
    let heights = [0.0, instrument.ifo_separation];

    let ten_times: [f64; 10] = [2.1, 4.3, 6.7, 9.2, 11.8, 14.5, 17.3, 20.4, 24.1, 27.9];

    // Arm (a): Instantaneous `Rigged::difference` at 10 gust times vs 36 world-space moved Kuhn
    // tetrahedra evaluated directly via `cav_core::polyhedral::Faceted` (no voxel tree, no moments).
    let poses_arc = Arc::new(scene.poses());
    let rigged = Rigged::new(&rig, &scene.materials, &poses_arc, 0, (Time::MIN, Time::MAX), &[]).unwrap();
    let (lower_arm, upper_arm) = (0.18, 1.42);
    let mut worst_inst_tet_rad = 0.0_f64;

    for &sec in &ten_times {
        let tk = Time::from_seconds(sec);
        let got_diff = rigged.difference(tower, heights, lower_arm, upper_arm, tk);
        let bone_poses = rig.transforms(tk);

        let mut tet_diff = [0.0_f64; 2];
        for (i, bone) in rig.bones.iter().enumerate() {
            let vol = sizes[i][0] * sizes[i][1] * sizes[i][2];
            let density = bone.mass / vol;
            let rest_centre = Vec3::from_array(bone.centre);
            for tet_rest in kuhn_tetrahedra_vertices(rest_centre, sizes[i]) {
                let tet_world = tet_rest.map(|v| tree_origin + bone_poses[i].apply(v));
                let faceted = make_tetrahedron(tet_world);
                for (ifo, &h0) in heights.iter().enumerate() {
                    let p_lo = Vec3::new(tower.x, tower.y, tower.z + h0 + lower_arm);
                    let p_hi = Vec3::new(tower.x, tower.y, tower.z + h0 + upper_arm);
                    tet_diff[ifo] += faceted.potential(density, p_hi) - faceted.potential(density, p_lo);
                }
            }
        }
        // Convert difference * flight_duration * phase_scale to full-flight-equivalent radians.
        let scale_rad = phase_scale * flight_duration;
        let err_lo = ((got_diff[0] - tet_diff[0]) * scale_rad).abs();
        let err_hi = ((got_diff[1] - tet_diff[1]) * scale_rad).abs();
        let err_grad = (((got_diff[0] - got_diff[1]) - (tet_diff[0] - tet_diff[1])) * scale_rad).abs();
        worst_inst_tet_rad = worst_inst_tet_rad.max(err_lo).max(err_hi).max(err_grad);
    }

    // Arm (b): Full flight-integral `read::signal_at` across 10 gust shots (the tree sways
    // continuously during each 1.46 s flight!) vs 36 moving Kuhn-tetrahedron `ExactBody`s
    // read independently by `Reader::read_to`.
    let rig_signal = read::signal_at(&scene, ten_times.to_vec()).unwrap();
    assert!(rig_signal.settled, "rig signal must settle: {:?}", rig_signal.warnings);

    let compiled = Arc::new(rig.compiled().unwrap());
    let widest_gap = instrument.launch_velocity * instrument.half_sequence;
    let mut moving_tets = Vec::with_capacity(rig.bones.len() * 6);
    for (i, bone) in rig.bones.iter().enumerate() {
        let vol = sizes[i][0] * sizes[i][1] * sizes[i][2];
        let density = bone.mass / vol;
        // Tetrahedron vertices in bone i's local part frame (centred on bone.centre = 0 in part frame).
        for tet_local in kuhn_tetrahedra_vertices(Vec3::ZERO, sizes[i]) {
            let tet_solid = make_tetrahedron(tet_local);
            let comp_pos = Arc::clone(&compiled);
            let place: PlaceFn = Box::new(move |t| tree_origin + comp_pos.centre_at(i, t));
            let comp_rot = Arc::clone(&compiled);
            let exact = ExactBody::new(tet_solid, density, widest_gap, place)
                .turned(move |t| comp_rot.bone_pose(i, t).rotation);
            moving_tets.push(exact);
        }
    }
    let composite_tets = CompositeSource { parts: moving_tets };
    let reader = Reader::new(instrument);

    let mut worst_flight_rad = 0.0_f64;
    for (k, &sec) in ten_times.iter().enumerate() {
        let readout = Time::from_seconds(sec);
        let audited = reader.read_to(tower, &composite_tets, readout, PHASE_TOLERANCE);
        assert!(audited.settled, "reference shot {k} must settle");
        let want_lo = audited.reading.lower;
        let want_hi = audited.reading.upper;
        let want_grad = audited.reading.gradiometer(Sign::LowerMinusUpper);

        let got_lo = rig_signal.lower[k];
        let got_hi = rig_signal.upper[k];
        let got_grad = rig_signal.gradiometer[k];

        worst_flight_rad = worst_flight_rad
            .max((got_lo - want_lo).abs())
            .max((got_hi - want_hi).abs())
            .max((got_grad - want_grad).abs());
    }

    // Paired failing control (a): un-swayed rest tree (`Gait::Still`) misses by > 1e-3 rad.
    let mut rest_rig = rig.clone();
    rest_rig.gait = Gait::Still;
    let rest_scene = scene_for_tree(rest_rig, tree_pos, 32.0);
    let rest_signal = read::signal_at(&rest_scene, ten_times.to_vec()).unwrap();
    let mut control_rest_diff_rad = 0.0_f64;
    let mut gust_spread_rad = 0.0_f64;
    let (mut min_g, mut max_g) = (f64::INFINITY, f64::NEG_INFINITY);
    for k in 0..ten_times.len() {
        control_rest_diff_rad =
            control_rest_diff_rad.max((rig_signal.gradiometer[k] - rest_signal.gradiometer[k]).abs());
        min_g = min_g.min(rig_signal.gradiometer[k]);
        max_g = max_g.max(rig_signal.gradiometer[k]);
    }
    gust_spread_rad = gust_spread_rad.max(max_g - min_g);

    // Paired failing control (b): locking interior trunk & branch joints (`q_1 .. q_5 = 0`, single
    // rigid body turning only by root joint `q_0`) misses the articulated per-piece read by > 1e-5 rad.
    let mut rigid_root_parts = Vec::with_capacity(rig.bones.len());
    for (i, bone) in rig.bones.iter().enumerate() {
        let vol = sizes[i][0] * sizes[i][1] * sizes[i][2];
        let density = bone.mass / vol;
        let solid = bone.part.kind.faceted().unwrap();
        let rest_centre = Vec3::from_array(bone.centre);
        let comp_pos = Arc::clone(&compiled);
        let place: PlaceFn = Box::new(move |t| tree_origin + comp_pos.bone_pose(0, t).apply(rest_centre));
        let comp_rot = Arc::clone(&compiled);
        let exact = ExactBody::new(solid, density, widest_gap, place)
            .turned(move |t| comp_rot.bone_pose(0, t).rotation);
        rigid_root_parts.push(exact);
    }
    let rigid_root_source = CompositeSource { parts: rigid_root_parts };
    let mut control_rigid_root_rad = 0.0_f64;
    for (k, &sec) in ten_times.iter().enumerate() {
        let audited = reader.read_to(tower, &rigid_root_source, Time::from_seconds(sec), PHASE_TOLERANCE);
        let rigid_grad = audited.reading.gradiometer(Sign::LowerMinusUpper);
        control_rigid_root_rad = control_rigid_root_rad.max((rig_signal.gradiometer[k] - rigid_grad).abs());
    }

    println!(
        "SWY-2: 10 gust times | inst Rigged vs 36 world Kuhn tetrahedra worst={worst_inst_tet_rad:.3e} rad | \
         flight signal vs 36 moving Kuhn tetrahedra ExactBody worst={worst_flight_rad:.3e} rad | \
         gust shot-to-shot spread={:.3e} rad | controls: rest tree diff={control_rest_diff_rad:.3e} rad, \
         rigid-root-only diff={control_rigid_root_rad:.3e} rad",
        gust_spread_rad,
    );

    assert!(
        worst_inst_tet_rad <= 1.0e-10,
        "instantaneous Rigged vs moved Kuhn tetrahedra {worst_inst_tet_rad:e} rad > 1e-10 rad"
    );
    assert!(
        worst_flight_rad <= 1.0e-10,
        "full flight signal vs moving Kuhn tetrahedra {worst_flight_rad:e} rad > 1e-10 rad"
    );
    assert!(
        gust_spread_rad >= 1.0e-3,
        "gust modulation across the 10 times ({gust_spread_rad:e} rad) should exceed 1 mrad"
    );
    assert!(
        control_rest_diff_rad >= 1.0e-3,
        "control (a): rest tree differs by only {control_rest_diff_rad:e} rad (< 1e-3 rad)"
    );
    assert!(
        control_rigid_root_rad >= 1.0e-5,
        "control (b): rigid-root-only lean differs by only {control_rigid_root_rad:e} rad (< 1e-5 rad)"
    );
}

// =================================================================================================
// SWY-3: Zero-amplitude (`scale = 0`) and calm-wind (`u_* = 0`) exact rest-tree bit-identity.

#[test]
fn swy3_zero_amplitude_and_calm_wind_read_bit_identically_to_rest_tree() {
    let storm_wind = SwayWindSpec { u_star: 0.80, ..SwayWindSpec::default() };
    let calm_log_wind = SwayWindSpec { u_star: 0.0, ..SwayWindSpec::default() };
    let calm_pow_wind = SwayWindSpec {
        u_star: 0.0,
        profile: SwayWindProfile::PowerLaw { reference_speed: 0.0, exponent: 0.25, displacement: 0.0 },
        ..SwayWindSpec::default()
    };

    let (active_rig, _) = branched_tree_rig(storm_wind, 1.0);
    let (zero_scale_rig, _) = branched_tree_rig(storm_wind, 0.0);
    let (calm_log_rig, _) = branched_tree_rig(calm_log_wind, 1.0);
    let (calm_pow_rig, _) = branched_tree_rig(calm_pow_wind, 1.0);
    let mut still_rig = active_rig.clone();
    still_rig.gait = Gait::Still;

    for (label, rig) in
        [("scale=0", &zero_scale_rig), ("calm LogLaw", &calm_log_rig), ("calm PowerLaw", &calm_pow_rig)]
    {
        assert!(!rig.is_moving(), "{label} must report is_moving() == false");
        assert_eq!(rig.frequency(), 0.0, "{label} must report frequency() == 0.0");
        for step in 0..256 {
            let t = Time::from_seconds(-12.5 + 0.37 * f64::from(step));
            for pose in rig.transforms(t) {
                assert_eq!(
                    pose.position.to_array().map(f64::to_bits),
                    [0.0_f64.to_bits(); 3],
                    "{label} position must be exact +0.0 bits"
                );
                assert!(pose.rotation.is_identity(), "{label} rotation must be exact Quat::IDENTITY");
            }
        }
    }

    let pos = [6.0, 0.5, 0.0];
    let still_sig = read::signal(&scene_for_tree(still_rig, pos, 12.0)).unwrap();
    let bits_of = |v: &[f64]| -> Vec<u64> { v.iter().map(|x| x.to_bits()).collect() };

    for (label, rig) in
        [("scale=0", zero_scale_rig), ("calm LogLaw", calm_log_rig), ("calm PowerLaw", calm_pow_rig)]
    {
        let sig = read::signal(&scene_for_tree(rig, pos, 12.0)).unwrap();
        assert_eq!(bits_of(&sig.lower), bits_of(&still_sig.lower), "{label} lower IFO bits");
        assert_eq!(bits_of(&sig.upper), bits_of(&still_sig.upper), "{label} upper IFO bits");
        assert_eq!(bits_of(&sig.gradiometer), bits_of(&still_sig.gradiometer), "{label} gradiometer bits");
    }

    // Control: active sway (`scale = 1.0, u_* = 0.80`) moves bones and alters readings by > 1e-3 rad.
    assert!(active_rig.is_moving());
    assert!(active_rig.frequency() > 0.0);
    assert!(
        active_rig.transforms(Time::from_seconds(3.5)).iter().any(|p| !p.rotation.is_identity()),
        "control: active sway must rotate bones away from identity"
    );
    let active_sig = read::signal(&scene_for_tree(active_rig, pos, 12.0)).unwrap();
    let max_diff = active_sig
        .gradiometer
        .iter()
        .zip(&still_sig.gradiometer)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    println!(
        "SWY-3: zero-scale & calm bit-identical to Gait::Still; active storm control max diff={max_diff:.3e} rad"
    );
    assert!(max_diff >= 1.0e-3, "control: active sway diff {max_diff:e} rad must exceed 1e-3 rad");
}

// =================================================================================================
// SWY-4: Seekable scrub-order, year-33 Time spans, threads, SDOF H_r(ω), and Taylor advection.

fn pose_words(poses: &[Pose]) -> Vec<u64> {
    let mut out = Vec::with_capacity(poses.len() * 7);
    for p in poses {
        out.extend(p.position.to_array().map(f64::to_bits));
        out.extend([p.rotation.w, p.rotation.x, p.rotation.y, p.rotation.z].map(f64::to_bits));
    }
    out
}

#[test]
fn swy4_seekable_scrub_order_threads_time_spans_sdof_response_and_taylor_advection() {
    let wind = SwayWindSpec {
        seed: 4242,
        direction: [0.6, 0.8],
        u_star: 0.60,
        gust_harmonics: 64,
        ..SwayWindSpec::default()
    };
    let (rig, _) = branched_tree_rig(wind, 1.0);
    let compiled = rig.compiled().unwrap();

    // 128 instants spanning [-50.25 s, year 33 (span = 1_000)].
    let times: Vec<Time> = (0..128)
        .map(|k| match k % 4 {
            0 => Time::from_seconds(-50.25 + 1.375 * f64::from(k)),
            1 => Time::new(10, 0.125 * f64::from(k)),
            2 => Time::new(500, -200.0 + 3.5 * f64::from(k)),
            _ => Time::new(1_000, 3.25 + 0.75 * f64::from(k)),
        })
        .collect();

    // Forward evaluation + check RigSpec::transforms == CompiledRig::transforms == RigSpec::bone_pose.
    let forward: Vec<Vec<u64>> = times
        .iter()
        .enumerate()
        .map(|(idx, &t)| {
            let from_compiled = compiled.transforms(t);
            let words = pose_words(&from_compiled);
            if idx < 16 {
                let from_spec = rig.transforms(t);
                assert_eq!(pose_words(&from_spec), words, "RigSpec::transforms vs CompiledRig::transforms");
                let per_bone: Vec<Pose> = (0..rig.bones.len()).map(|i| rig.bone_pose(i, t)).collect();
                assert_eq!(pose_words(&per_bone), words, "RigSpec::bone_pose vs transforms");
            }
            words
        })
        .collect();
    let digest_forward = fnv1a(forward.iter().flat_map(|w| w.iter().copied()));

    // Reverse scrub order.
    let mut reverse = vec![Vec::new(); times.len()];
    for idx in (0..times.len()).rev() {
        reverse[idx] = pose_words(&compiled.transforms(times[idx]));
    }
    let digest_reverse = fnv1a(reverse.iter().flat_map(|w| w.iter().copied()));
    assert_eq!(digest_reverse, digest_forward, "reverse scrub must be bit-identical");

    // Fisher–Yates shuffled scrub order.
    let mut order: Vec<usize> = (0..times.len()).collect();
    let mut lcg = 0x9e37_79b9_7f4a_7c15_u64;
    for i in (1..order.len()).rev() {
        lcg = lcg.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let j = (lcg as usize) % (i + 1);
        order.swap(i, j);
    }
    let mut shuffled = vec![Vec::new(); times.len()];
    for &idx in &order {
        shuffled[idx] = pose_words(&compiled.transforms(times[idx]));
    }
    let digest_shuffled = fnv1a(shuffled.iter().flat_map(|w| w.iter().copied()));
    assert_eq!(digest_shuffled, digest_forward, "shuffled scrub must be bit-identical");

    // 4 worker threads.
    let mut threaded = vec![Vec::new(); times.len()];
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk_start in (0..times.len()).step_by(32) {
            let comp = &compiled;
            let slice = &times[chunk_start..chunk_start + 32];
            handles.push(
                s.spawn(move || slice.iter().map(|&t| pose_words(&comp.transforms(t))).collect::<Vec<_>>()),
            );
        }
        for (c, h) in handles.into_iter().enumerate() {
            for (offset, w) in h.join().unwrap().into_iter().enumerate() {
                threaded[c * 32 + offset] = w;
            }
        }
    });
    let digest_threaded = fnv1a(threaded.iter().flat_map(|w| w.iter().copied()));
    assert_eq!(digest_threaded, digest_forward, "4-thread evaluation must be bit-identical");

    // Equivalent Time splits give identical bits.
    let t_split_a = Time::new(1, -4.5);
    let t_split_b = Time::new(0, SPAN - 4.5);
    assert_eq!(pose_words(&compiled.transforms(t_split_a)), pose_words(&compiled.transforms(t_split_b)));

    // Analytical SDOF transfer-function check H_r(ω) = 1 / ((ω_r² - ω²) + i · 2 ζ_r ω_r ω)
    // and exact static mean-lean equilibrium check on a 4-piece vertical cantilever.
    let sdof_wind = SwayWindSpec {
        seed: 99,
        direction: [1.0, 0.0],
        ground_z: 0.0,
        reference_height: 10.0,
        u_star: 0.40,
        profile: SwayWindProfile::PowerLaw { reference_speed: 8.0, exponent: 0.0, displacement: 0.0 },
        gust_harmonics: 1,
        min_frequency: 3.5,
        max_frequency: 4.5, // brackets oak f1 ≈ 4.25 Hz at N = 4 (near resonance!)
        lateral_scale: 0.0,
        lateral_spread: 0.0,
    };
    let mut sdof_rig = oak_cantilever_rig(4, 2.0, sdof_wind);
    if let Gait::Sway(sw) = &mut sdof_rig.gait {
        sw.include_mean_lean = true;
    }
    let sdof_compiled = sdof_rig.compiled().unwrap();
    let modes = sdof_compiled.sway_modes().unwrap();
    let core_wind = AnalyticWind::new(sdof_wind.to_core_spec()).unwrap();
    let harm = &core_wind.u_harmonics()[0];
    let omega = TAU * harm.frequency_hz;
    let omega_1 = modes[0].omega_rad_per_s;
    let ell = 7.0 / 4.0;
    let r: f64 = 0.20;
    let u_mean = 8.0;
    let drag_d = 0.5 * 1.225 * (1.0 * 2.0 * r * ell);
    let k_joints = [2.0 * (11.0e9 * PI * r.powi(4) / 4.0) / ell, (11.0e9 * PI * r.powi(4) / 4.0) / ell];

    // Independent joint torque vectors for steady mean drag and unit harmonic u'.
    let mut tau_mean = [0.0_f64; 4];
    let mut tau_harm = [0.0_f64; 4];
    for i in 0..4 {
        let env_i = core_wind.gust_envelope_at_z((i as f64 + 0.5) * ell);
        let f_m = drag_d * u_mean * u_mean;
        let f_h = 2.0 * drag_d * u_mean * env_i * harm.amplitude_m_per_s;
        for j in 0..=i {
            let arm = ((i - j) as f64 + 0.5) * ell;
            tau_mean[j] += f_m * arm;
            tau_harm[j] += f_h * arm;
        }
    }

    let mut worst_sdof_rel = 0.0_f64;
    let mut control_no_damping_lag_rel = 0.0_f64;
    for step in 0..32 {
        let t = Time::from_seconds(0.03125 * f64::from(step));
        let phase = core_wind.harmonic_phase_turns(harm, Vec3::ZERO, t);
        let (sin_p, cos_p) = sin_cos_turns(phase);
        for (j, &tau_m_j) in tau_mean.iter().enumerate() {
            let k_j = if j == 0 { k_joints[0] } else { k_joints[1] };
            let q_static = tau_m_j / k_j;
            let mut q_dyn = 0.0;
            let mut q_no_lag = 0.0;
            for mode in modes {
                let wr = mode.omega_rad_per_s;
                let zr = 0.05 * (wr / omega_1);
                let p_r: f64 = (0..4).map(|l| mode.joint_angles[l] * tau_harm[l]).sum();
                let dr = wr * wr - omega * omega;
                let di = 2.0 * zr * wr * omega;
                let denom = dr * dr + di * di;
                q_dyn += mode.joint_angles[j] * p_r * ((dr / denom) * cos_p + (di / denom) * sin_p);
                q_no_lag += mode.joint_angles[j] * p_r * ((dr / denom) * cos_p);
            }
            let want_rad = q_static + q_dyn;
            let q = sdof_compiled.local_turn(j, t);
            // Recover signed angle about +y from Quat (w = cos(θ/2), y = sin(θ/2)).
            let got_rad = 2.0 * q.y.atan2(q.w);
            worst_sdof_rel = worst_sdof_rel.max(((got_rad - want_rad) / want_rad.abs().max(1.0e-9)).abs());
            control_no_damping_lag_rel = control_no_damping_lag_rel
                .max(((got_rad - (q_static + q_no_lag)) / q_dyn.abs().max(1.0e-12)).abs());
        }
    }

    // Downwind Taylor frozen-turbulence delay between two trees separated by Δx = 32 m at U_adv = 8 m/s (Δt = 4.0 s).
    let adv_wind = SwayWindSpec {
        seed: 777,
        direction: [1.0, 0.0],
        u_star: 0.55,
        profile: SwayWindProfile::PowerLaw { reference_speed: 8.0, exponent: 0.2, displacement: 0.0 },
        gust_harmonics: 32,
        lateral_spread: 0.0,
        ..SwayWindSpec::default()
    };
    let mut upwind_rig = oak_cantilever_rig(6, 2.0, adv_wind);
    let mut downwind_rig = upwind_rig.clone();
    if let Gait::Sway(sw) = &mut upwind_rig.gait {
        sw.anchor = [0.0, 0.0, 0.0];
    }
    if let Gait::Sway(sw) = &mut downwind_rig.gait {
        sw.anchor = [32.0, 0.0, 0.0];
    }
    let up_comp = upwind_rig.compiled().unwrap();
    let down_comp = downwind_rig.compiled().unwrap();
    for k in 0..32 {
        let t = Time::new(1_000, 10.0 + 0.5 * f64::from(k));
        assert_eq!(
            pose_words(&down_comp.transforms(t)),
            pose_words(&up_comp.transforms(t.add_exact(-4.0))),
            "downwind tree at t must match upwind tree at t - Δx/U_adv bit-for-bit on dyadic ray"
        );
    }

    // Controls: different seed, different damping, and naive f64 phase loss at year 33.
    let (other_seed_rig, _) = branched_tree_rig(SwayWindSpec { seed: wind.seed ^ 1, ..wind }, 1.0);
    let other_seed_comp = other_seed_rig.compiled().unwrap();
    let digest_other_seed = fnv1a(times.iter().flat_map(|&t| pose_words(&other_seed_comp.transforms(t))));
    assert_ne!(digest_other_seed, digest_forward, "control: seed ^ 1 must change digest");

    let mut other_damp_rig = rig.clone();
    if let Gait::Sway(sw) = &mut other_damp_rig.gait {
        sw.damping_ratio = 0.09;
    }
    let other_damp_comp = other_damp_rig.compiled().unwrap();
    let digest_other_damp = fnv1a(times.iter().flat_map(|&t| pose_words(&other_damp_comp.transforms(t))));
    assert_ne!(digest_other_damp, digest_forward, "control: changed damping_ratio must change digest");

    let f_test = 3.731_9; // inside the default 0.002 .. 4.0 Hz Kaimal gust band
    let mut phase_loss = 0.0_f64;
    for k in 0..16 {
        let t_year33 = Time::new(1_000, 0.137 * f64::from(k));
        let exact_turns = turns(f_test, t_year33);
        let naive_raw = f_test * t_year33.seconds();
        let naive_turns = naive_raw - naive_raw.round();
        let mut diff = (exact_turns - naive_turns).abs();
        if diff > 0.5 {
            diff = 1.0 - diff;
        }
        phase_loss = phase_loss.max(diff);
    }

    println!(
        "SWY-4: 128-instant pose digest=0x{digest_forward:016x} (100% bit-identical fwd/rev/shuf/4-threads & year-33 advection) | \
         SDOF H_r(ω) worst rel={worst_sdof_rel:.3e} | controls: no-lag miss={control_no_damping_lag_rel:.2e}, \
         year-33 naive phase loss={phase_loss:.3e} turns"
    );
    assert!(worst_sdof_rel <= 1.0e-12, "SDOF transfer function mismatch {worst_sdof_rel:e}");
    assert!(
        control_no_damping_lag_rel > 0.50,
        "control: dropping modal damping quadrature term must miss by > 50%, got {control_no_damping_lag_rel:e}"
    );
    assert!(
        phase_loss > 1.0e-7,
        "control: naive f64 phase loss at span=1000 ({phase_loss:e}) must exceed 1e-7"
    );
}

// =================================================================================================
// SWY-5: Portable source scan, Gait byte budget, JSON/RON round-trips, and invalid-spec refusals.

#[test]
fn swy5_portable_source_scan_byte_size_serde_round_trip_and_invalid_spec_refusals() {
    // 1. Source scan: zero platform transcendentals and zero `mul_add` in `rig/sway.rs`.
    let sway_src = include_str!("../src/rig/sway.rs");
    let hits = banned_calls(sway_src);
    assert!(
        hits.is_empty(),
        "rig/sway.rs must call zero platform transcendentals or mul_add, found: {hits:?}"
    );
    let control_hits =
        banned_calls("fn bad(x: f64, y: f64, z: f64) -> f64 { x.atan2(y) + z.sin() + x.mul_add(y, z) }");
    assert_eq!(control_hits.len(), 3, "control scanner must flag atan2, sin and mul_add: {control_hits:?}");

    // 2. Byte-size budget: `Gait::Sway(Box<SwaySpec>)` keeps `size_of::<Gait>() == 40` (niche-optimised,
    // identical to `Gait` before `Sway` was added, and strictly <= 48 B).
    let gait_bytes = std::mem::size_of::<Gait>();
    let sway_spec_bytes = std::mem::size_of::<SwaySpec>();
    assert_eq!(gait_bytes, 40, "Gait size must stay 40 bytes (0-byte overhead with Box niche)");
    assert!(sway_spec_bytes > 48, "control: unboxed SwaySpec ({sway_spec_bytes} B) exceeds 48 B");

    // 3. JSON and RON round-trips + backwards compatibility of Still/Walk scenes.
    let (rig, _) = branched_tree_rig(SwayWindSpec::default(), 1.0);
    let scene = scene_for_tree(rig, [8.0, -1.0, 0.0], 10.0);
    let json = scene.to_json();
    let from_json = SceneSpec::from_json(&json).unwrap();
    assert_eq!(from_json, scene, "JSON round-trip");
    let ron_text = scene.to_ron();
    let from_ron = SceneSpec::from_ron(&ron_text).unwrap();
    assert_eq!(from_ron, scene, "RON round-trip");

    let walker = cav_sim::starters::find("walker").unwrap().body.clone().unwrap();
    let walker_json = serde_json::to_string(&walker).unwrap();
    assert!(!walker_json.contains("Sway"), "existing Walk rigs keep their exact format without Sway");

    // `SwayWindProfile` carries `#[serde(deny_unknown_fields)]`: unknown or misspelled fields in
    // `LogLaw` or `PowerLaw` are refused on deserialisation instead of falling back to defaults.
    assert!(
        serde_json::from_str::<SwayWindProfile>(r#"{"LogLaw":{"roughness_length":0.2}}"#).is_ok(),
        "valid LogLaw JSON must deserialise"
    );
    assert!(
        serde_json::from_str::<SwayWindProfile>(r#"{"LogLaw":{"roughness_lenght":0.2}}"#).is_err(),
        "unknown field inside SwayWindProfile::LogLaw JSON must be refused"
    );
    assert!(
        serde_json::from_str::<SwayWindProfile>(
            r#"{"PowerLaw":{"reference_speed":8.0,"exponent":0.2,"exponnet":0.2}}"#
        )
        .is_err(),
        "unknown field inside SwayWindProfile::PowerLaw JSON must be refused"
    );
    assert!(
        ron::from_str::<SwayWindProfile>("LogLaw(roughness_lenght: 0.2)").is_err(),
        "unknown field inside SwayWindProfile::LogLaw RON must be refused"
    );

    // 4. Schema units check.
    let unitless = cav_sim::paths::fields_without_a_unit(&SceneSpec::schema());
    assert!(unitless.is_empty(), "every numeric field must carry an x-unit: {unitless:?}");

    // 5. Invalid-spec refusals naming the exact field path under `bodies[0].rig.gait.Sway`.
    let check_refused = |mutate: &dyn Fn(&mut SwaySpec), expected_needle: &str| {
        let mut bad_scene = scene.clone();
        if let Gait::Sway(sw) = &mut bad_scene.bodies[0].rig.as_mut().unwrap().gait {
            mutate(sw);
        }
        let err = bad_scene.validate().expect_err(expected_needle).to_string();
        assert!(
            err.contains("bodies[0].rig.gait.Sway") && err.contains(expected_needle),
            "expected `{expected_needle}` in error, got: {err}"
        );
    };

    check_refused(&|s| s.youngs_modulus = 0.0, "youngs_modulus");
    check_refused(&|s| s.youngs_modulus = 1.0e-30, "youngs_modulus");
    check_refused(&|s| s.youngs_modulus = f64::NAN, "youngs_modulus");
    check_refused(&|s| s.section_radius = -0.1, "section_radius");
    check_refused(&|s| s.section_radius = 1.0e-85, "section_radius");
    check_refused(&|s| s.damping_ratio = 0.0, "damping_ratio");
    check_refused(&|s| s.damping_ratio = 1.0e-12, "damping_ratio");
    check_refused(&|s| s.damping_ratio = 1.5, "damping_ratio");
    check_refused(&|s| s.drag_coefficient = -0.1, "drag_coefficient");
    check_refused(&|s| s.air_density = 0.0, "air_density");
    check_refused(&|s| s.air_density = 1.0e-12, "air_density");
    check_refused(&|s| s.base_stiffness_factor = 0.0, "base_stiffness_factor");
    check_refused(&|s| s.base_stiffness_factor = 1.0e-6, "base_stiffness_factor");
    check_refused(&|s| s.max_modes = 0, "max_modes");
    check_refused(&|s| s.max_modes = 65, "max_modes");
    check_refused(&|s| s.scale = -1.0, "scale");
    check_refused(&|s| s.vogel_exponent = -2.5, "vogel_exponent");
    check_refused(&|s| s.vogel_exponent = 1.0, "vogel_exponent");
    check_refused(&|s| s.anchor = [f64::INFINITY, 0.0, 0.0], "anchor");
    check_refused(&|s| s.joints[0].bone = "no-such-bone".into(), "no bone is named");
    check_refused(&|s| s.joints[1].bone = s.joints[0].bone.clone(), "listed twice");
    check_refused(&|s| s.joints[0].length = Some(0.0), "joints[0].length");
    check_refused(&|s| s.joints[0].length = Some(1.0e-8), "joints[0].length");
    check_refused(&|s| s.joints[0].radius = Some(-1.0), "joints[0].radius");
    check_refused(&|s| s.joints[0].radius = Some(1.0e-8), "joints[0].radius");
    check_refused(&|s| s.joints[0].youngs_modulus = Some(0.1), "joints[0].youngs_modulus");
    check_refused(&|s| s.joints[0].drag_area = Some(-0.5), "joints[0].drag_area");
    check_refused(&|s| s.joints[0].inertia = Some(0.0), "joints[0].inertia");
    check_refused(&|s| s.joints[0].inertia = Some(1.0e-20), "joints[0].inertia");
    check_refused(&|s| s.wind.direction = [0.0, 0.0], "wind.direction");
    check_refused(&|s| s.wind.u_star = -0.1, "wind.u_star");
    check_refused(&|s| s.wind.gust_harmonics = 0, "wind.gust_harmonics");
    check_refused(&|s| s.wind.max_frequency = s.wind.min_frequency, "wind.max_frequency");

    // Sub-bound bone dynamic mass (`< 1e-6 kg`) is refused naming `bones[0].mass`.
    let mut sub_mass_scene = scene.clone();
    sub_mass_scene.bodies[0].rig.as_mut().unwrap().bones[0].mass = 1.0e-12;
    let sub_mass_err = sub_mass_scene.validate().unwrap_err().to_string();
    assert!(sub_mass_err.contains("bones[0].mass"), "got: {sub_mass_err}");

    // Boundary-minimum valid physical inputs pass `SceneSpec::validate()` and produce finite unit poses.
    let mut min_valid_scene = scene.clone();
    if let Gait::Sway(sw) = &mut min_valid_scene.bodies[0].rig.as_mut().unwrap().gait {
        sw.youngs_modulus = 1.0;
        sw.section_radius = 1.0e-4;
        sw.damping_ratio = 1.0e-6;
        sw.air_density = 1.0e-6;
        sw.base_stiffness_factor = 1.0e-3;
        sw.joints.clear();
    }
    min_valid_scene.validate().expect("minimum physical bounds must validate cleanly");
    let min_poses = min_valid_scene.bodies[0].rig.as_ref().unwrap().transforms(Time::from_seconds(3.7));
    for p in &min_poses {
        assert!(
            p.position.x.is_finite()
                && p.position.y.is_finite()
                && p.position.z.is_finite()
                && p.rotation.w.is_finite()
                && p.rotation.x.is_finite()
                && p.rotation.y.is_finite()
                && p.rotation.z.is_finite(),
            "validated minimum-bound rig must emit strictly finite poses: {p:?}"
        );
    }

    // Zero derived bone length (`head == centre` without an explicit `joints` `.length`) is refused.
    let mut zero_len_scene = scene.clone();
    {
        let r = zero_len_scene.bodies[0].rig.as_mut().unwrap();
        r.bones[0].centre = r.bones[0].head;
    }
    let zero_err = zero_len_scene.validate().unwrap_err().to_string();
    assert!(zero_err.contains("zero or out-of-range beam length"), "got: {zero_err}");

    println!(
        "SWY-5: banned_calls=0 (control=3), size_of::<Gait>()={gait_bytes} B (unboxed SwaySpec={sway_spec_bytes} B), \
         JSON/RON round-trips & unknown-field refusals exact, 35 invalid specs refused naming paths"
    );
}
