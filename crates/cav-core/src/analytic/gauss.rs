//! Gauss–Legendre panels graded toward the nearest point of a singularity.
//!
//! The 1-D integrals of the bodies (a disc's rings over the radius, a revolved solid's ring kernels
//! along its profile) have one trouble: the integrand is analytic except near the point of the path
//! nearest the field point, where it has a complex singularity at distance `d` from the real
//! axis. Panels whose breakpoints are `t* ± d·2^k` each see that singularity about their own
//! length away, so an `n`-point Gauss rule converges on every panel at one geometric rate
//! (Trefethen 2008, *SIAM Review* 50, Theorem 4.5 eq. (4.14)): about `4.6^(−2n)` a panel, 1e-16 at
//! twelve points and 1e-8 at six. And **no panel is longer than a quarter of its piece**: the ring
//! kernel is also singular where `r₂ = 0` or `s = 0` at complex `t`, which the real foot does not
//! see; without the cap order 12 missed 1e-11 on a torus's axis and inside a spheroid
//! (`docs/research/s29-analytic-bodies.md` §3.6, §4.6).
//!
//! A point exactly on the body's surface (an arm in a sheet's plane, a point on a cylinder's wall)
//! has its foot at distance zero: the narrowest panel is `2⁻⁴⁰` of its piece, so the integral there
//! is held to about 1e-11 of its value, not 1e-16 (measured, `docs/slices/S29.md` §7).
//!
//! The nodes and weights are on `[0, 1]`, generated once at 50 digits by
//! the research note's `reference.py` (`gauss01`, a 50-digit `Decimal` Newton iteration) and written
//! here as the nearest `f64`, so nothing is computed at run time.

/// The narrowest panel next to the foot, as a fraction of its piece: `2⁻⁴⁰`, about 1e-12. Its
/// nodes then stay 1e-14 of a piece from the foot, far above the rounding of a coordinate.
const FLOOR: f64 = 9.094_947_017_729_282e-13;

/// The quadrature of a 1-D integral: its Gauss order and the longest panel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quadrature {
    /// Points a panel: 3, 6 or 12.
    pub order: usize,
    /// The longest panel as a fraction of its profile piece.
    pub cap: f64,
}

impl Quadrature {
    /// The rule the bodies are read with: order 12, panels at most a quarter of their piece.
    pub const STANDARD: Self = Self { order: 12, cap: 0.25 };

    /// Order 6 (the test's control arm: it misses by 1e-10 to 1e-13).
    pub const HALF_ORDER: Self = Self { order: 6, cap: 0.25 };
}

impl Default for Quadrature {
    fn default() -> Self {
        Self::STANDARD
    }
}

/// `(node, weight)` on `[0, 1]`, ascending, for an order the module has (3, 6 or 12).
///
/// # Panics
/// For any other order.
#[must_use]
pub fn nodes(order: usize) -> &'static [(f64, f64)] {
    match order {
        3 => &ORDER_3,
        6 => &ORDER_6,
        12 => &ORDER_12,
        _ => panic!("Gauss–Legendre order {order} is not tabulated (3, 6 or 12)"),
    }
}

/// The panels `(lo, hi)` of `[lo, hi]` graded geometrically toward `t_star`, whose nearest complex
/// singularity is `d` away (the same units), none longer than `cap · (hi − lo)`. Appended to `out`
/// after clearing it.
pub fn graded_panels(t_star: f64, d: f64, lo: f64, hi: f64, cap: f64, out: &mut Vec<(f64, f64)>) {
    out.clear();
    let span = hi - lo;
    let t_star = t_star.clamp(lo, hi);
    // Nearer than this the panels' nodes would round onto the foot itself (an arm exactly on the
    // body's surface): the integral is then held to about 1e-11 of its value, as the module's
    // documentation says.
    let d = d.max(FLOOR * span);
    let mut cuts: Vec<f64> = Vec::with_capacity(48);
    cuts.push(lo);
    cuts.push(hi);
    if lo < t_star && t_star < hi {
        cuts.push(t_star);
    }
    let mut step = d;
    while step < span {
        for c in [t_star - step, t_star + step] {
            if lo < c && c < hi {
                cuts.push(c);
            }
        }
        step *= 2.0;
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    for pair in cuts.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        // An integer count of equal parts, at least one.
        let mut n = 1_usize;
        while (b - a) / n as f64 > cap * span * (1.0 + 1e-12) {
            n += 1;
        }
        for i in 0..n {
            out.push((a + (b - a) * i as f64 / n as f64, a + (b - a) * (i + 1) as f64 / n as f64));
        }
    }
}

const ORDER_3: [(f64, f64); 3] = [
    (0.11270166537925831, 0.2777777777777778),
    (0.5, 0.4444444444444444),
    (0.8872983346207417, 0.2777777777777778),
];

const ORDER_6: [(f64, f64); 6] = [
    (0.03376524289842399, 0.08566224618958518),
    (0.16939530676686773, 0.1803807865240693),
    (0.38069040695840156, 0.23395696728634552),
    (0.6193095930415985, 0.23395696728634552),
    (0.8306046932331322, 0.1803807865240693),
    (0.966234757101576, 0.08566224618958518),
];

const ORDER_12: [(f64, f64); 12] = [
    (0.009219682876640375, 0.023587668193255914),
    (0.04794137181476257, 0.05346966299765921),
    (0.11504866290284765, 0.08003916427167311),
    (0.2063410228566913, 0.10158371336153296),
    (0.3160842505009099, 0.1167462682691774),
    (0.43738329574426554, 0.12457352290670139),
    (0.5626167042557345, 0.12457352290670139),
    (0.6839157494990901, 0.1167462682691774),
    (0.7936589771433087, 0.10158371336153296),
    (0.8849513370971523, 0.08003916427167311),
    (0.9520586281852375, 0.05346966299765921),
    (0.9907803171233597, 0.023587668193255914),
];
