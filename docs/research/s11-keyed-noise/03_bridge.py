"""C1-C4 and C8 for the keyed bridge tree: conditional laws, random access, covariance, seams, cost."""
from __future__ import annotations

import math
import random
import sys
from decimal import Decimal, getcontext
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import OUTerm, WienerTerm, to_bits  # noqa: E402

getcontext().prec = 60
D = Decimal


# ---------------------------------------------------------------- C1 conditional laws
def c1() -> None:
    print("C1 bridge midpoint law against 3x3 Gaussian conditioning (60 digits), d = child spacing, tau = 1, sigma = 1")
    worst_mean = worst_var = 0.0
    for d in (2.0 ** -10, 2.0 ** -8, 2.0 ** -6, 0.01, 0.1, 0.5, 1.0, 4.0, 16.0, 32.0):
        # exact: rho = exp(-d); points a, m, b at -d, 0, +d
        rho = (-D(d)).exp()
        rho2 = rho * rho
        # Sigma_ab = [[1, rho2], [rho2, 1]], c = [rho, rho]
        det = 1 - rho2 * rho2
        w = rho * (1 - rho2) / det  # weight on each endpoint (symmetric)
        mean_coeff = w
        var = 1 - 2 * rho * w  # 1 - c^T Sigma^-1 c  with c = (rho, rho): = 1 - rho*w*2 ... (symmetric case)
        # production formulas, double precision from the sqrt chain: a = exp(-d) taken from the portable exp
        from common import exp_portable
        a = exp_portable(-d)
        mc = a / (1.0 + a * a)
        v = (1.0 - a * a) / (1.0 + a * a)
        em = abs(D(mc) / mean_coeff - 1)
        ev = abs(D(v) / var - 1)
        worst_mean, worst_var = max(worst_mean, float(em)), max(worst_var, float(ev))
        print(f"  d/tau {d:9.6f}: mean-coefficient rel. error {float(em):.2e}, variance rel. error {float(ev):.2e}")
    print(f"  worst: mean {worst_mean:.2e}, variance {worst_var:.2e}  (criterion 1e-12 over d/tau in [2^-10, 32]; the leaf is d/tau = 2^-10 at leaf_over_tau 1/512)")
    # the sqrt chain, term by term, against 60-digit exp
    o = OUTerm(1.0, 3.0, 1, 0, 0)
    worst = 0.0
    for j in range(o.J + 1):
        ex = (-D(o.D0) / D(3.0) / D(2) ** j).exp()
        worst = max(worst, float(abs(D(o.a[j]) / ex - 1)))
    print(f"  sqrt chain a_j = exp(-D0/(tau 2^j)), j = 0..{o.J}: worst relative error {worst:.2e}")


# ---------------------------------------------------------------- C2 random access
def c2() -> None:
    rng = random.Random(11)
    print("C2 random access: bit patterns of x(t) by five routes")
    for label, term_factory, t0 in (
        ("OU tau = 3 s, t ~ 12 s", lambda: OUTerm(1.0, 3.0, 5, 2, 1), 12.0),
        ("OU tau = 1e5 s, t ~ 9.15e8 s (29 years)", lambda: OUTerm(2.5, 1e5, 5, 3, 1), 9.15e8),
        ("Wiener q = 1e-3, t ~ 9.15e8 s", lambda: WienerTerm(1e-3, 5, 4, 1), 9.15e8),
    ):
        times = [t0 + 1.46 * k + rng.uniform(-0.1, 0.1) for k in range(300)]
        alone = [term_factory().value(t) for t in times]
        tm = term_factory()
        cache: dict = {}
        inc = [tm.value(t, cache) for t in times]
        dec = [tm.value(t, cache) for t in reversed(times)][::-1]
        order = list(range(len(times)))
        rng.shuffle(order)
        tm2 = term_factory()
        c2d: dict = {}
        shuf = [0.0] * len(times)
        for i in order:
            shuf[i] = tm2.value(times[i], c2d)
        # windows: 10 shots starting at index 137, and 300 shots; common times compared
        w10 = [term_factory().value(t) for t in times[137:147]]
        same = [to_bits(a) for a in alone]
        ok = all([[to_bits(v) for v in x] == same for x in (inc, dec, shuf)]) and [to_bits(v) for v in w10] == same[137:147]
        print(f"  {label:44s}: alone = increasing sweep = decreasing sweep = shuffled = 10-shot window: {ok}")
    # control: a sequential stream per call gives a different value for the same time in a different window
    r1, r2 = random.Random(5), random.Random(5)
    full = [r1.gauss(0, 1) for _ in range(101)]  # window starting at shot 0: shot 100 is the 101st draw
    late = [r2.gauss(0, 1) for _ in range(51)]  # window starting at shot 50, stream restarted: shot 100 is its 51st draw
    print("  control: a generator drawn sequentially per window gives shot 100 the same value from windows starting at 0 and at 50:", full[100] == late[50])


# ---------------------------------------------------------------- C3 covariance
TAU = 3.0


def cov_job(seed: int):
    term = OUTerm(1.0, TAU, seed, 0, 0)
    out = []
    lags = [TAU * f for f in (0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8)]
    D0 = term.D0
    anchors = [
        ("root boundary", 5 * D0),
        ("first-level boundary", 5 * D0 + D0 / 2),
        ("mid-level (D0/64)", 5 * D0 + 7 * D0 / 64),
        ("leaf boundary", 5 * D0 + 1234 * term.h),
        ("generic", 5 * D0 + 0.37 * D0 + 0.0123),
        ("far (t ~ 9.15e8 s)", 9.15e8 + 0.31),
    ]
    for _, tb in anchors:
        for lag in lags:
            x1 = term.value(tb - lag / 2)
            x2 = term.value(tb + lag / 2)
            out.append(x1 * x2)
    return out


def c3(nseeds: int = 4000) -> None:
    lags = (0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8)
    names = ["root boundary", "first-level boundary", "mid-level (D0/64)", "leaf boundary", "generic", "far (t ~ 9.15e8 s)"]
    with Pool(4) as p:
        rows = p.map(cov_job, range(1, nseeds + 1), chunksize=50)
    n = len(rows)
    term = OUTerm(1.0, TAU, 1, 0, 0)
    print(f"C3 covariance of x(t_b - lag/2), x(t_b + lag/2) for OU tau = {TAU} s, sigma^2 = 1: root spacing {term.D0} s, leaf {term.h:.5f} s, {n} seeds")
    print("   (z = (sample mean - e^{-lag/tau}) / SE; SE from the sample's own variance of the product)")
    worst = 0.0
    zs: list[float] = []
    for ai, name in enumerate(names):
        line = []
        for li, lag in enumerate(lags):
            col = [r[ai * len(lags) + li] for r in rows]
            m = sum(col) / n
            sd = math.sqrt(sum((v - m) ** 2 for v in col) / (n - 1))
            se = sd / math.sqrt(n)
            z = (m - math.exp(-lag)) / se  # lag is in units of tau here
            zs.append(z)
            worst = max(worst, abs(z))
            line.append(f"{z:+.1f}")
        print(f"   {name:22s} z by lag [{', '.join(line)}]")
    chi = sum(z * z for z in zs)
    print(f"   worst |z| = {worst:.2f} over {len(zs)} cells (criterion < 4); sum z^2 = {chi:.1f} for {len(zs)} dof (expected {len(zs)} +- {math.sqrt(2 * len(zs)):.1f})")
    # the approximation error, stated first
    eps_root = math.exp(-term.D0 / TAU)
    print(f"   approximation 1: root independence, correlation of adjacent roots {eps_root:.2e} (D0/tau = {term.D0 / TAU:.1f})")
    h = term.h
    print(f"   approximation 2: linear leaf interpolation, h/tau = {h / TAU:.5f}: variance deficit averaged over the leaf (1 - rho)/3 = {(1 - math.exp(-h / TAU)) / 3:.2e}, at its midpoint (1 - rho)/2 = {(1 - math.exp(-h / TAU)) / 2:.2e}")
    print(f"   SE at {n} seeds = about {1 / math.sqrt(n):.4f}; the deficit is {(1 - math.exp(-h / TAU)) / 3 / (1 / math.sqrt(n)):.3f} SE (criterion < 1/3)")


# ---------------------------------------------------------------- C3 control arms
def broken_value(term: OUTerm, t: float) -> float:
    """The same descent with the two roots of each interval keyed separately: a jump at every root boundary."""
    J = term.J
    N = math.floor(t / term.h)
    s = t / term.h - N
    n0 = N >> J
    left = term.sigma * term.g(0, 2 * n0)  # the interval's own left root
    right = term.sigma * term.g(0, 2 * n0 + 1)  # the interval's own right root (not the next interval's left root)
    for j in range(1, J + 1):
        p = N >> (J - j + 1)
        mid = term.c[j] * (left + right) + term.v[j] * term.g(j, p)
        if (N >> (J - j)) & 1:
            left = mid
        else:
            right = mid
    return (1.0 - s) * left + s * right


def control_job(seed: int):
    out = []
    ok = OUTerm(1.0, TAU, seed, 0, 0)
    wrong = OUTerm(1.0, 1.2 * TAU, seed, 0, 0)  # tau off by 20 %
    tb = 5 * ok.D0  # a root boundary
    for f in (0.1, 0.5, 1.0, 2.0):
        lag = TAU * f
        out.append(broken_value(ok, tb - lag / 2) * broken_value(ok, tb + lag / 2))
    for f in (0.1, 0.5, 1.0, 2.0):
        lag = TAU * f
        out.append(wrong.value(tb + 0.37 * ok.D0 - lag / 2) * wrong.value(tb + 0.37 * ok.D0 + lag / 2))
    return out


def c3_controls(nseeds: int = 4000) -> None:
    with Pool(4) as p:
        rows = p.map(control_job, range(1, nseeds + 1), chunksize=50)
    n = len(rows)
    print("C3 control arms (z against e^{-lag/tau}, tau = 3 s, lags 0.1, 0.5, 1, 2 tau): must fail")
    for label, off in (("roots keyed per interval (a jump at the root boundary), straddling it", 0), ("tree built with tau 20 % too long", 4)):
        zs = []
        for i, f in enumerate((0.1, 0.5, 1.0, 2.0)):
            col = [r[off + i] for r in rows]
            m = sum(col) / n
            se = math.sqrt(sum((v - m) ** 2 for v in col) / (n - 1)) / math.sqrt(n)
            zs.append((m - math.exp(-f)) / se)
        print(f"   {label}: z [{', '.join(f'{z:+.1f}' for z in zs)}] -> {'FAIL (as it must)' if max(abs(z) for z in zs) >= 4 else 'PASSES: control too weak'}")


# ---------------------------------------------------------------- C8 cost and leaf trade-off
def c8() -> None:
    rng = random.Random(3)
    print("C8 Gaussians drawn per shot, 1.46 s cycle with +-0.1 s symmetric jitter, 4000 shots in an increasing sweep with ancestor cache")
    print("   tau (s)   leaf/tau   levels J   leaf h (s)   draws/shot   variance deficit (1-rho)/3")
    for leaf in (1 / 64, 1 / 256, 1 / 512):
        for tau in (1.0, 3.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6):
            t = OUTerm(1.0, tau, 9, 0, 0, leaf_over_tau=leaf)
            cache: dict = {}
            t0 = 1e5 + rng.random()
            for k in range(4000):
                t.value(t0 + 1.46 * k + rng.uniform(-0.1, 0.1), cache)
            print(f"   {tau:8.0e}  1/{round(1 / leaf):<5d}   {t.J:5d}    {t.h:11.5f}   {t.draws / 4000:9.2f}   {(1 - math.exp(-t.h / tau)) / 3:.2e}")


# ---------------------------------------------------------------- C4 seams (tree arm)
def seam_job(seed: int):
    term = OUTerm(1.0, TAU, seed, 0, 0)
    D0 = term.D0
    delta = 0.2 * D0 / 16  # criterion: delta = 0.2 L / 16 with L = D0 (L = block length)
    out = []
    # boundaries of the root grid, and 12 phases away from any boundary (offsets in units of D0)
    tb = 7 * D0
    d_b = term.value(tb + delta) - term.value(tb - delta)
    away = []
    for k in range(12):
        t = 7 * D0 + (0.1 + 0.07 * k) * D0 + 0.01
        away.append(term.value(t + delta) - term.value(t - delta))
    return d_b * d_b, sum(a * a for a in away) / len(away)


def c4_tree(nseeds: int = 4000) -> None:
    with Pool(4) as p:
        rows = p.map(seam_job, range(1, nseeds + 1), chunksize=50)
    a = [r[0] for r in rows]
    b = [r[1] for r in rows]
    n = len(rows)
    ma, mb = sum(a) / n, sum(b) / n
    # SE of the ratio of means by the delta method
    va = sum((x - ma) ** 2 for x in a) / (n - 1)
    vb = sum((x - mb) ** 2 for x in b) / (n - 1)
    cab = sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (n - 1)
    ratio = ma / mb
    se = ratio * math.sqrt(max(va / ma ** 2 + vb / mb ** 2 - 2 * cab / (ma * mb), 0.0) / n)
    print(f"C4 tree arm: seam statistic (variance of x(t_b+d) - x(t_b-d) at a root boundary over the same away from boundaries, d = 0.0125 L): {ratio:.4f} +- {se:.4f}  (z = {(ratio - 1) / se:+.2f}; criterion |z| < 4)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "controls":
        c3_controls()
        sys.exit(0)
    c1()
    print()
    c2()
    print()
    c3()
    print()
    c3_controls()
    print()
    c8()
    print()
    c4_tree()
