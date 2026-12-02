//! The Rayleigh kernel's tests: rows Z1–Z3 of `docs/slices/S12.md` §3, each with its control arm,
//! and the criteria of §7.1 (written before any of this was measured).

use super::*;

use std::f64::consts::PI;

/// A medium in units ρ = c_S = 1.
fn unit(poisson: f64) -> HalfSpace {
    HalfSpace::new(1.0, poisson, 1.0).unwrap()
}

/// The traction `(σ_xz, σ_zz)` at the free surface in units ρ = c_S = A = 1, k = 1, for the field
/// `ξ_x = sign · (−A)(k e^{−q_P h} − ζ q_S e^{−q_S h}) sin θ` (sign +1 is the corrected field the
/// module has, −1 is Harms's Eq. 39 as printed). The derivatives are written here from the
/// exponentials; `derivatives_match_the_modules_field` holds them to the module's displacement.
fn surface_traction(poisson: f64, sign: f64) -> (f64, f64) {
    let medium = unit(poisson);
    let wave = Wave::new(&medium, 1.0, 1.0).unwrap();
    let (k, q_p, q_s, zeta) = (wave.wavenumber, wave.q_p, wave.q_s, wave.zeta);
    let mu = 1.0;
    let lambda = medium.compressional_speed().powi(2) - 2.0;
    // A = 1: X(h) = −(k e^{−q_P h} − ζ q_S e^{−q_S h}), Z(h) = q_P e^{−q_P h} − ζ k e^{−q_S h};
    // derivatives with respect to z = −h, at h = 0
    let x_z = sign * (-k * q_p + zeta * q_s * q_s);
    let x_0 = sign * -(k - zeta * q_s);
    let z_z = q_p * q_p - zeta * k * q_s;
    let z_0 = q_p - zeta * k;
    let sigma_xz = mu * (x_z - k * z_0);
    let sigma_zz = lambda * (k * x_0 + z_z) + 2.0 * mu * z_z;
    (sigma_xz, sigma_zz)
}

#[test]
fn rayleigh_traction_free() {
    // Criterion (§7.1, Z1): both tractions ≤ 1e-12 at ν = 0.1, 0.25, 0.33, 0.49.
    for nu in [0.1, 0.25, 0.33, 0.49] {
        let (sxz, szz) = surface_traction(nu, 1.0);
        assert!(sxz.abs() <= 1e-12, "σ_xz = {sxz:e} at ν = {nu}");
        assert!(szz.abs() <= 1e-12, "σ_zz = {szz:e} at ν = {nu}");
    }
    // Control: the sign as Harms prints it fails, at the size the research measured.
    let (sxz, szz) = surface_traction(0.25, -1.0);
    assert!(sxz.abs() >= 1.0, "printed σ_xz = {sxz}");
    assert!(szz.abs() >= 0.5, "printed σ_zz = {szz}");
    assert!((sxz.abs() - 1.241).abs() < 1e-3 && (szz.abs() - 0.845).abs() < 1e-2);
}

#[test]
fn derivatives_match_the_modules_field() {
    // The test's hand derivatives are of the module's displacement: a central difference in depth
    // of the module's fields at h = 0.3 equals the formulas of `surface_traction` evaluated there.
    let wave = Wave::new(&unit(0.33), 1.0, 1.0).unwrap();
    let a = wave.amplitude();
    let (k, q_p, q_s, zeta) = (wave.wavenumber, wave.q_p, wave.q_s, wave.zeta);
    let h = 0.3;
    let step = 1e-5;
    let dx_dz =
        -(wave.horizontal_displacement(h + step) - wave.horizontal_displacement(h - step)) / (2.0 * step);
    let dz_dz = -(wave.vertical_displacement(h + step) - wave.vertical_displacement(h - step)) / (2.0 * step);
    let hand_x = a * (-k * q_p * (-q_p * h).exp() + zeta * q_s * q_s * (-q_s * h).exp());
    let hand_z = a * (q_p * q_p * (-q_p * h).exp() - zeta * k * q_s * (-q_s * h).exp());
    assert!((dx_dz - hand_x).abs() <= 1e-6 * hand_x.abs(), "{dx_dz} against {hand_x}");
    assert!((dz_dz - hand_z).abs() <= 1e-6 * hand_z.abs(), "{dz_dz} against {hand_z}");
    // and the surface value is the amplitude asked for
    assert!((wave.vertical_displacement(0.0) - 1.0).abs() <= 1e-15);
    // the dilatation is ∂ξ_x/∂x + ∂ξ_z/∂z: X k + Z′ (coefficient of cos θ)
    let div = k * wave.horizontal_displacement(h) + dz_dz;
    assert!((div - wave.dilatation(h)).abs() <= 1e-6 * div.abs(), "{div} against {}", wave.dilatation(h));
}

#[test]
fn rayleigh_speed_and_gamma() {
    // Criterion (§7.1, Z2): c_R/c_S, then γ, then Junca, then β′, each with the tolerance of the row.
    let ratios = [
        (0.10, 0.8931),
        (0.20, 0.9110),
        (0.25, 0.9194),
        (0.30, 0.9274),
        (0.33, 0.9320),
        (0.40, 0.9422),
        (0.45, 0.9490),
        (0.49, 0.9541),
    ];
    for (nu, expected) in ratios {
        let got = speed_ratio(nu).unwrap();
        assert!((got - expected).abs() <= 1e-4, "c_R/c_S at ν = {nu}: {got} against {expected}");
    }
    // Hughes & Thorne's two quoted values, to 1e-3
    assert!((speed_ratio(0.16).unwrap() - 0.904).abs() <= 1e-3);
    assert!((speed_ratio(0.4999).unwrap() - 0.955).abs() <= 1e-3);
    // the secular cubic's residual at the returned root, and the secular equation as Vinh & Ogden
    // write it: (2 − x)² = 4√(1−x)√(1−κx)
    let mut previous = 0.0;
    for step in 0..=49 {
        let nu = f64::from(step) * 0.01;
        let ratio = speed_ratio(nu).unwrap();
        let (x, kappa) = (ratio * ratio, (1.0 - 2.0 * nu) / (2.0 * (1.0 - nu)));
        assert!(secular(x, kappa).abs() <= 1e-14, "cubic residual {:e} at ν = {nu}", secular(x, kappa));
        let direct = (2.0 - x).powi(2) - 4.0 * (1.0 - x).sqrt() * (1.0 - kappa * x).sqrt();
        assert!(direct.abs() <= 1e-14, "secular residual {direct:e} at ν = {nu}");
        assert!(ratio > previous, "c_R/c_S must rise with ν");
        previous = ratio;
    }
    // γ from Harms Eq. 99
    let gammas = [
        (0.10, 0.631),
        (0.20, 0.711),
        (0.25, 0.754),
        (0.30, 0.799),
        (0.33, 0.827),
        (0.40, 0.896),
        (0.49, 0.989),
    ];
    for (nu, expected) in gammas {
        let got = gamma(nu).unwrap();
        assert!((got - expected).abs() <= 5e-4, "γ at ν = {nu}: {got} against {expected}");
    }
    // Junca et al. Eq. 13: γ = (r − 1)/(r − √(1 − (c_R/α)²)), r = ((1 − (c_R/α)²)/(1 − (c_R/β)²))^¼,
    // written in the speeds, from the module's c_P, c_S and c_R
    for nu in [0.1, 0.25, 0.33, 0.49] {
        let medium = HalfSpace::new(2670.0, nu, 1600.0).unwrap();
        let junca = junca_gamma(&medium);
        let ours = gamma(nu).unwrap();
        assert!((junca - ours).abs() <= 1e-12 * ours, "ν = {nu}: Junca {junca}, ours {ours}");
    }
    assert!((junca_gamma(&HalfSpace::new(1.0, 0.25, 1.0).unwrap()) - 0.754171).abs() <= 1e-6);
    assert!((junca_gamma(&HalfSpace::new(1.0, 0.33, 1.0).unwrap()) - 0.827339).abs() <= 1e-6);
    assert!((gamma(0.25).unwrap() - 0.754171).abs() <= 1e-6);
    assert!((gamma(0.33).unwrap() - 0.827339).abs() <= 1e-6);

    // Control: γ = 0.7 at every ν misses the table at ν = 0.25 by 7 %, outside the 5e-4 band.
    assert!((0.7 - gamma(0.25).unwrap()).abs() / gamma(0.25).unwrap() > 0.07);
    assert!((0.7_f64 - 0.754).abs() > 5e-4);
}

/// Junca et al. 2019 Eq. 13, from the speeds.
fn junca_gamma(medium: &HalfSpace) -> f64 {
    let c_r = medium.rayleigh_speed();
    let x2 = (c_r / medium.compressional_speed()).powi(2);
    let y2 = (c_r / medium.shear_speed).powi(2);
    let r = ((1.0 - x2) / (1.0 - y2)).powf(0.25);
    (r - 1.0) / (r - (1.0 - x2).sqrt())
}

/// Composite Gauss–Legendre nodes and weights on `[a, b]`: `panels` panels of `order` points,
/// the nodes found here by Newton's method on `P_n` (a test-side quadrature, independent of the
/// closed forms under test).
fn gauss_legendre(a: f64, b: f64, panels: usize, order: usize) -> Vec<(f64, f64)> {
    let mut unit_nodes = Vec::new();
    for i in 0..order {
        let mut x = (PI * (i as f64 + 0.75) / (order as f64 + 0.5)).cos();
        let mut derivative = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for n in 2..=order {
                let nf = n as f64;
                let p2 = ((2.0 * nf - 1.0) * x * p1 - (nf - 1.0) * p0) / nf;
                p0 = p1;
                p1 = p2;
            }
            derivative = order as f64 * (x * p1 - p0) / (x * x - 1.0);
            let step = p1 / derivative;
            x -= step;
            if step.abs() < 1e-16 {
                break;
            }
        }
        unit_nodes.push((x, 2.0 / ((1.0 - x * x) * derivative * derivative)));
    }
    let width = (b - a) / panels as f64;
    let mut out = Vec::new();
    for p in 0..panels {
        let mid = a + (p as f64 + 0.5) * width;
        for &(x, w) in &unit_nodes {
            out.push((mid + 0.5 * width * x, 0.5 * width * w));
        }
    }
    out
}

/// `∫ f` over `[a, b]` by the composite rule.
fn integrate(a: f64, b: f64, f: impl Fn(f64) -> f64) -> f64 {
    gauss_legendre(a, b, 24, 20).iter().map(|&(x, w)| w * f(x)).sum()
}

/// The layered-sheet sum: the potential at depth `h` as the surface sheet `ρξ_z` plus the bulk
/// density `−ρ∇·ξ` (`dilatation` of the module), each layer of surface density σ making
/// `−2πGσ e^{−k|Δz|}/k` at distance `|Δz|`. `bulk` switches the bulk term off for the control.
fn layered_potential(wave: &Wave, depth: f64, bulk: bool) -> f64 {
    let k = wave.wavenumber;
    let sheet = wave.density * wave.vertical_amplitude * (-k * depth).exp();
    let tail = depth + 60.0 / wave.q_p.min(k);
    let density = |d: f64| -wave.density * wave.dilatation(d) * (-k * (d - depth).abs()).exp();
    let bulk_sum = if bulk { integrate(0.0, depth, density) + integrate(depth, tail, density) } else { 0.0 };
    -(2.0 * PI * BIG_G / k) * (sheet + bulk_sum)
}

fn medium_033() -> HalfSpace {
    HalfSpace::new(1800.0, 0.33, 250.0).unwrap()
}

#[test]
fn rayleigh_underground_and_the_surface_jump() {
    // Criterion (§7.1, Z3), at ν = 0.33, k = 1 rad/m, ξ_z = 1 nm.
    let wave = Wave::new(&medium_033(), 1.0, 1e-9).unwrap();
    let mut worst_bulk_miss = f64::INFINITY;
    for depth in [0.5, 1.0, 3.0] {
        let closed = wave.potential_below(depth);
        let layered = layered_potential(&wave, depth, true);
        assert!(
            (closed - layered).abs() <= 1e-12 * closed.abs(),
            "kh = {depth}: Eq. 97 {closed:e}, layers {layered:e}"
        );
        // Badurina et al. B.19 as printed, with its square root: V = −2πGρξ (c_H/qω) (1+s²)/(1−s²)
        // [(1 + √(q/s)) e^{−kh} − 2 e^{−qkh}], q = q_P/k, s = q_S/k
        let (q, s) = (wave.q_p / wave.wavenumber, wave.q_s / wave.wavenumber);
        let badurina = -2.0 * PI * BIG_G * wave.density * wave.vertical_amplitude / (q * wave.wavenumber)
            * (1.0 + s * s)
            / (1.0 - s * s)
            * ((1.0 + (q / s).sqrt()) * (-depth).exp() - 2.0 * (-q * depth).exp());
        assert!((closed - badurina).abs() <= 1e-12 * closed.abs(), "kh = {depth}: B.19 {badurina:e}");
        // Control: without the bulk term the sum misses by ≥ 10 %
        let sheet_only = layered_potential(&wave, depth, false);
        worst_bulk_miss = worst_bulk_miss.min((sheet_only - closed).abs() / closed.abs());
        // Junca Eqs. 12–14: a_x = −2πGρ γ ξ_z [e^{−hk} + b(e^{−hq_P} − e^{−hk})] sin θ
        let b = 2.0 / (1.0 - wave.zeta);
        let junca = -wave.gravity_factor()
            * wave.gamma()
            * wave.vertical_amplitude
            * ((-depth).exp() + b * ((-wave.q_p * depth).exp() - (-depth).exp()));
        let ours = wave.horizontal_acceleration_below(depth);
        assert!((junca - ours).abs() <= 1e-12 * ours.abs(), "kh = {depth}: Junca {junca:e}, ours {ours:e}");
    }
    assert!(worst_bulk_miss >= 0.10, "the bulk term matters: sheet-only misses by {worst_bulk_miss}");

    // Above the surface (Eq. 96, 100): the same layers seen from outside, each decaying as
    // e^{−kz} e^{−kd}; a_z = −2πG [ρξ_z + ∫ δρ e^{−kd} dd] e^{−kz}
    for height in [0.0, 0.5, 2.0] {
        let k = wave.wavenumber;
        let bulk =
            integrate(0.0, 60.0 / wave.q_p.min(k), |d| -wave.density * wave.dilatation(d) * (-k * d).exp());
        let layered_a =
            -2.0 * PI * BIG_G * (wave.density * wave.vertical_amplitude + bulk) * (-k * height).exp();
        let closed_a = wave.vertical_acceleration_above(height);
        assert!(
            (closed_a - layered_a).abs() <= 1e-12 * closed_a.abs(),
            "z = {height}: {closed_a:e}, layers {layered_a:e}"
        );
        // the potential above is a_z/k (V = C e^{−kz}, a_z = −∂V/∂z = kV)
        assert!((wave.potential_above(height) * wave.wavenumber - closed_a).abs() <= 1e-12 * closed_a.abs());
    }

    // The potential is continuous at the surface, and the vertical acceleration jumps by 4πGρξ_z
    let (above, below) = (wave.potential_above(0.0), wave.potential_below(0.0));
    assert!((above - below).abs() <= 1e-12 * below.abs(), "potential: {above:e} against {below:e}");
    for nu in [0.25, 0.33, 0.49] {
        let w = Wave::new(&HalfSpace::new(2670.0, nu, 1600.0).unwrap(), 0.37, 2.5e-7).unwrap();
        let jump = w.vertical_acceleration_below(0.0) - w.vertical_acceleration_above(0.0);
        let sheet = 4.0 * PI * BIG_G * w.density * w.vertical_amplitude;
        assert!((jump - sheet).abs() <= 1e-12 * sheet.abs(), "ν = {nu}: jump {jump:e}, 4πGρξ {sheet:e}");
        // Control: the mass sheet omitted leaves no jump at all (the bulk is continuous): the
        // jump is not the bulk's, so the sheet-free prediction 0 fails
        assert!(jump.abs() > 0.5 * sheet.abs());
        // the horizontal acceleration is continuous
        let (ax_above, ax_below) =
            (w.horizontal_acceleration_above(0.0), w.horizontal_acceleration_below(0.0));
        assert!((ax_above - ax_below).abs() <= 1e-12 * ax_below.abs());
    }

    // The gradient is the derivative of the acceleration, below and above (central difference,
    // ≤ 1e-6 relative at a step of 1e-4/k)
    let step = 1e-4 / wave.wavenumber;
    for depth in [0.5, 1.0, 3.0] {
        // z = −depth: ∂a_z/∂z = −∂a_z/∂h
        let numeric = -(wave.vertical_acceleration_below(depth + step)
            - wave.vertical_acceleration_below(depth - step))
            / (2.0 * step);
        let closed = wave.vertical_gradient_below(depth);
        assert!(
            (numeric - closed).abs() <= 1e-6 * closed.abs(),
            "Γ below at {depth}: {numeric:e} against {closed:e}"
        );
    }
    for height in [0.5, 2.0] {
        let numeric = (wave.vertical_acceleration_above(height + step)
            - wave.vertical_acceleration_above(height - step))
            / (2.0 * step);
        let closed = wave.vertical_gradient_above(height);
        assert!(
            (numeric - closed).abs() <= 1e-6 * closed.abs(),
            "Γ above at {height}: {numeric:e} against {closed:e}"
        );
    }
}

#[test]
fn badurina_with_its_root_lost_is_the_factor_one_and_a_half() {
    // Control (Z3): [K] §5.3 item 6 finds the "factor 1.5" of the first note as the root-lost
    // acceleration-level coefficient ratio −(1 + q/s)/(2q) over Harms's potential-level ratio
    // −(1 + ζ)/2: 1.508 at ν = 0.25 and 1.520 at 0.33, inside the row's 1.4–1.6. That mixes two
    // levels (the research says so: Badurina's B.21–B.22 carry the z-derivative), so the same-level
    // ratio, (1 + q/s)/(1 + √(q/s))·(… ) = 1.278 at ν = 0.25, is gated separately: the root lost
    // must miss Eq. 97 by ≥ 10 % at the acceleration level and by more at the potential level.
    for nu in [0.25, 0.33] {
        let wave = Wave::new(&unit(nu), 1.0, 1.0).unwrap();
        let (q, s) = (wave.q_p, wave.q_s);
        let mixed = ((1.0 + q / s) / (2.0 * q)) / ((1.0 + wave.zeta) / 2.0);
        assert!((1.4..=1.6).contains(&mixed), "ν = {nu}: the research's ratio is {mixed}");
        let same_level = (1.0 + q / s) / (1.0 + wave.zeta);
        assert!(same_level >= 1.1, "ν = {nu}: the same-level ratio is {same_level}");
        // the potential at kh = 0.5 with the root lost
        let bad =
            ((1.0 + q / s) * (-0.5_f64).exp() - 2.0 * (-q * 0.5).exp()) * (1.0 + s * s) / ((1.0 - s * s) * q);
        let good = ((1.0 + (q / s).sqrt()) * (-0.5_f64).exp() - 2.0 * (-q * 0.5).exp()) * (1.0 + s * s)
            / ((1.0 - s * s) * q);
        assert!((bad - good).abs() / good.abs() > 0.5);
        // and the correct form is the module's (up to the 2πGρξ factor and B.19's sign)
        let ours = wave.potential_below(0.5) / (2.0 * PI * BIG_G);
        assert!((ours + good).abs() <= 1e-12 * good.abs());
    }
}

#[test]
fn hughes_thorne_beta() {
    // Criterion (§7.1, Z2): Hughes & Thorne Eq. 1.24 for the half-space mode at ν = 0.33:
    // β′ = √(3/2)|ξ_V + ∫₀^∞ ℛ(z) e^{−kz} dz| / √(ξ_H² + ξ_V²), ℛ = −∇·ξ; 0.86 ± 0.01; the
    // subsurface term alone 0.17 ± 0.01; the anisotropy ratio √2|ξ_V/ξ_H| = 2.2 ± 0.02.
    let wave = Wave::new(&unit(0.33), 1.0, 1.0).unwrap();
    let k = wave.wavenumber;
    let xi_v = wave.vertical_displacement(0.0);
    let xi_h = wave.horizontal_displacement(0.0);
    let subsurface = integrate(0.0, 60.0 / wave.q_p, |d| -wave.dilatation(d) * (-k * d).exp());
    let norm = (xi_h * xi_h + xi_v * xi_v).sqrt();
    let beta = 1.5_f64.sqrt() * (xi_v + subsurface).abs() / norm;
    let beta_subsurface = 1.5_f64.sqrt() * subsurface.abs() / norm;
    let anisotropy = 2.0_f64.sqrt() * (xi_v / xi_h).abs();
    assert!((beta - 0.86).abs() <= 0.01, "β′ = {beta}");
    assert!((beta_subsurface - 0.17).abs() <= 0.01, "subsurface β′ = {beta_subsurface}");
    assert!((anisotropy - 2.2).abs() <= 0.02, "anisotropy = {anisotropy}");
    // the same β′ from γ (Eq. 99): √(3/2) γ |ξ_V| / norm
    let from_gamma = 1.5_f64.sqrt() * wave.gamma() * xi_v.abs() / norm;
    assert!((beta - from_gamma).abs() <= 1e-12, "{beta} against {from_gamma}");
    // Control: without the surface source the reduced transfer is the 0.17, not the 0.86
    assert!((beta_subsurface - beta).abs() > 0.5);
}

#[test]
fn a_zero_amplitude_is_a_zero_field_and_a_sign_is_a_half_cycle() {
    let zero = Wave::new(&medium_033(), 0.3, 0.0).unwrap();
    assert_eq!(zero.potential_below(1.0), 0.0);
    assert_eq!(zero.potential_above(1.0), 0.0);
    let plus = Wave::new(&medium_033(), 0.3, 1e-8).unwrap();
    let minus = Wave::new(&medium_033(), 0.3, -1e-8).unwrap();
    assert_eq!(plus.potential_below(1.0), -minus.potential_below(1.0));
    // linear in the amplitude to the bit when the factor is a power of two (control: a different
    // wavenumber changes the field)
    let double = Wave::new(&medium_033(), 0.3, 2e-8).unwrap();
    assert_eq!(double.potential_below(1.0), 2.0 * plus.potential_below(1.0));
    let other = Wave::new(&medium_033(), 0.31, 1e-8).unwrap();
    assert_ne!(other.potential_below(1.0), plus.potential_below(1.0));
}

#[test]
fn the_ranges_of_x5_are_refused_in_words() {
    let named =
        |density: f64, poisson: f64, speed: f64| HalfSpace::new(density, poisson, speed).unwrap_err().field;
    assert_eq!(named(2670.0, 0.5, 1600.0), "poisson");
    assert_eq!(named(2670.0, -0.01, 1600.0), "poisson");
    assert_eq!(named(2670.0, f64::NAN, 1600.0), "poisson");
    assert_eq!(named(0.0, 0.33, 1600.0), "density");
    assert_eq!(named(-1.0, 0.33, 1600.0), "density");
    assert_eq!(named(1.0e5 * 1.01, 0.33, 1600.0), "density");
    assert_eq!(named(f64::INFINITY, 0.33, 1600.0), "density");
    assert_eq!(named(2670.0, 0.33, 0.0), "shear_speed");
    assert_eq!(named(2670.0, 0.33, 1.0e4 * 1.01), "shear_speed");
    let message = HalfSpace::new(2670.0, 0.5, 1600.0).unwrap_err().to_string();
    assert!(message.contains("poisson") && message.contains("0.5"), "{message}");
    // the edges that are allowed
    assert!(HalfSpace::new(1.0e5, 0.0, 1.0e4).is_ok());
    assert!(HalfSpace::new(2670.0, 0.4999, 1600.0).is_ok());
    // the wave's own inputs
    let medium = medium_033();
    assert_eq!(Wave::new(&medium, 0.0, 1.0).unwrap_err().field, "wavenumber");
    assert_eq!(Wave::new(&medium, -1.0, 1.0).unwrap_err().field, "wavenumber");
    assert_eq!(Wave::new(&medium, f64::NAN, 1.0).unwrap_err().field, "wavenumber");
    assert_eq!(Wave::new(&medium, 1.0, f64::INFINITY).unwrap_err().field, "vertical_amplitude");
    let bad = HalfSpace { density: 2670.0, poisson: 0.7, shear_speed: 1600.0 };
    assert_eq!(Wave::new(&bad, 1.0, 1.0).unwrap_err().field, "poisson");
    assert_eq!(speed_ratio(0.5).unwrap_err().field, "poisson");
    assert_eq!(gamma(0.5).unwrap_err().field, "poisson");
}

#[test]
fn speeds_follow_the_medium() {
    // c_R scales with c_S, c_P = c_S √(2(1−ν)/(1−2ν)), and a Wave carries ω = k c_R
    let medium = HalfSpace::new(2670.0, 0.33, 1600.0).unwrap();
    assert!((medium.rayleigh_speed() - 1600.0 * speed_ratio(0.33).unwrap()).abs() <= 1e-12);
    assert!((medium.rayleigh_speed() - 1491.2).abs() < 0.5, "c_R = {}", medium.rayleigh_speed());
    assert!((medium.compressional_speed() / 1600.0 - 1.9853).abs() < 1e-3);
    let wave = Wave::new(&medium, 2.0 * PI / 1000.0, 1e-7).unwrap();
    assert!((wave.angular_frequency() - wave.wavenumber * medium.rayleigh_speed()).abs() <= 1e-15);
    // k_P² = (ω/c_P)² without the cancellation of k² − q_P²
    let direct = (wave.angular_frequency() / medium.compressional_speed()).powi(2);
    assert!((wave.k_p_squared - direct).abs() <= 1e-13 * direct);
    assert!((wave.k_p_squared - (wave.wavenumber.powi(2) - wave.q_p.powi(2))).abs() <= 1e-9 * direct);
}

#[test]
#[ignore = "measurement for the record, run with --ignored --nocapture"]
fn measure_for_the_record() {
    for nu in [0.1, 0.25, 0.33, 0.49] {
        let (a, b) = surface_traction(nu, 1.0);
        println!("traction nu={nu}: {a:e} {b:e}");
    }
    let (a, b) = surface_traction(0.25, -1.0);
    println!("printed nu=0.25: {a} {b}");
    let wave = Wave::new(&medium_033(), 1.0, 1e-9).unwrap();
    for d in [0.5, 1.0, 3.0] {
        let c = wave.potential_below(d);
        let l = layered_potential(&wave, d, true);
        let o = layered_potential(&wave, d, false);
        println!(
            "kh={d}: layered rel {:e}, sheet-only miss {:.3}",
            (c - l).abs() / c.abs(),
            (o - c).abs() / c.abs()
        );
    }
    let w = Wave::new(&HalfSpace::new(2670.0, 0.33, 1600.0).unwrap(), 0.37, 2.5e-7).unwrap();
    let jump = w.vertical_acceleration_below(0.0) - w.vertical_acceleration_above(0.0);
    let sheet = 4.0 * PI * BIG_G * w.density * w.vertical_amplitude;
    println!("jump rel {:e}", (jump - sheet).abs() / sheet);
    let k = Wave::new(&unit(0.33), 1.0, 1.0).unwrap();
    let xi_v = k.vertical_displacement(0.0);
    let xi_h = k.horizontal_displacement(0.0);
    let sub = integrate(0.0, 60.0 / k.q_p, |d| -k.dilatation(d) * (-d).exp());
    let n = (xi_h * xi_h + xi_v * xi_v).sqrt();
    println!(
        "beta {} sub {} aniso {}",
        1.5f64.sqrt() * (xi_v + sub).abs() / n,
        1.5f64.sqrt() * sub.abs() / n,
        2f64.sqrt() * (xi_v / xi_h).abs()
    );
    for nu in [0.25, 0.33] {
        let wv = Wave::new(&unit(nu), 1.0, 1.0).unwrap();
        let (q, s) = (wv.q_p, wv.q_s);
        println!(
            "nu {nu}: mixed {} same {}",
            ((1.0 + q / s) / (2.0 * q)) / ((1.0 + wv.zeta) / 2.0),
            (1.0 + q / s) / (1.0 + wv.zeta)
        );
        let bad =
            ((1.0 + q / s) * (-0.5_f64).exp() - 2.0 * (-q * 0.5).exp()) * (1.0 + s * s) / ((1.0 - s * s) * q);
        let good = ((1.0 + (q / s).sqrt()) * (-0.5_f64).exp() - 2.0 * (-q * 0.5).exp()) * (1.0 + s * s)
            / ((1.0 - s * s) * q);
        println!("  potential at kh=0.5 root-lost/right = {}", bad / good);
    }
    for nu in [0.0, 0.1, 0.25, 0.33, 0.49, 0.4999] {
        println!("nu {nu}: cR/cS {:.6} gamma {:.6}", speed_ratio(nu).unwrap(), gamma(nu).unwrap());
    }
    let wave = Wave::new(&HalfSpace::new(2670.0, 0.33, 1600.0).unwrap(), 0.01, 1e-7).unwrap();
    let t = std::time::Instant::now();
    let mut acc = 0.0;
    for i in 0..2_000_000 {
        acc += wave.potential_below(10.0 + 1e-9 * i as f64);
    }
    println!("potential_below: {:.1} ns/call ({acc:e})", t.elapsed().as_nanos() as f64 / 2e6);
    let t = std::time::Instant::now();
    for i in 0..20000 {
        acc += Wave::new(&HalfSpace::new(2670.0, 0.33, 1600.0).unwrap(), 0.01 + 1e-9 * i as f64, 1e-7)
            .unwrap()
            .q_p;
    }
    println!("Wave::new: {:.0} ns ({acc:e})", t.elapsed().as_nanos() as f64 / 2e4);
}
