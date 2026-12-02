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
//! The nodes and weights are on `[0, 1]`, generated once at 50 digits by
//! `scripts/analytic_fixtures.py` (the same `Decimal` Newton iteration as the research note's
//! `reference.py`) and written here to 22 digits, so nothing is computed at run time.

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
    let d = d.max(1e-15 * span);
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
    (1.1270166537925831148207e-1, 2.7777777777777777777778e-1),
    (5.0000000000000000000000e-1, 4.4444444444444444444444e-1),
    (8.8729833462074168851793e-1, 2.7777777777777777777778e-1),
];

const ORDER_6: [(f64, f64); 6] = [
    (3.3765242898423986093849e-2, 8.5662246189585172520148e-2),
    (1.6939530676686774316930e-1, 1.8038078652406930378492e-1),
    (3.8069040695840154568475e-1, 2.3395696728634552369494e-1),
    (6.1930959304159845431525e-1, 2.3395696728634552369494e-1),
    (8.3060469323313225683070e-1, 1.8038078652406930378492e-1),
    (9.6623475710157601390615e-1, 8.5662246189585172520148e-2),
];

const ORDER_12: [(f64, f64); 12] = [
    (9.2196828766403746547255e-3, 2.3587668193255913597308e-2),
    (4.7941371814762571660767e-2, 5.3469662997659215480127e-2),
    (1.1504866290284765648155e-1, 8.0039164271673113167326e-2),
    (2.0634102285669127635165e-1, 1.0158371336153296087453e-1),
    (3.1608425050090990312365e-1, 1.1674626826917740438042e-1),
    (4.3738329574426554226378e-1, 1.2457352290670139250028e-1),
    (5.6261670425573445773622e-1, 1.2457352290670139250028e-1),
    (6.8391574949909009687635e-1, 1.1674626826917740438042e-1),
    (7.9365897714330872364835e-1, 1.0158371336153296087453e-1),
    (8.8495133709715234351845e-1, 8.0039164271673113167326e-2),
    (9.5205862818523742833923e-1, 5.3469662997659215480127e-2),
    (9.9078031712335962534527e-1, 2.3587668193255913597308e-2),
];
