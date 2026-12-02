"""C-N: portable ln/exp, the AS241 Gaussian from a keyed word, its accuracy and its distribution."""
from __future__ import annotations

import math
import random
import sys
from decimal import Decimal, getcontext
from pathlib import Path
from statistics import NormalDist

sys.path.insert(0, str(Path(__file__).parent))
from common import exp_portable, gauss, gauss_from_word, keyed, ln_portable, ppnd16  # noqa: E402

getcontext().prec = 90
D = Decimal
PI = D("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899")


def dec_ln(x: float) -> Decimal:
    return D(x).ln()


def ulps(approx: float, exact: Decimal) -> float:
    e = float(exact)
    spacing = math.ulp(e)
    return abs(D(approx) - exact) / D(spacing)


def dec_erfc_half(x: Decimal) -> Decimal:
    """erfc(x) for x >= 0 by the Taylor series of erf (prec 90 holds the cancellation for x < 6.5)."""
    term = x
    total = x
    n = 0
    x2 = x * x
    while True:
        n += 1
        term = -term * x2 / n
        add = term / (2 * n + 1)
        total += add
        if abs(add) < D(10) ** -85:
            break
    erf = 2 * total / PI.sqrt()
    return 1 - erf


SQRT2 = D(2).sqrt()


def dec_phi_lower_dec(z: Decimal) -> Decimal:
    return dec_erfc_half(-z / SQRT2) / 2


def dec_phi_lower(z: float) -> Decimal:
    """Phi(z) for z <= 0."""
    return dec_erfc_half(D(-z) / SQRT2) / 2


def main() -> None:
    rng = random.Random(7)
    print("N1 the sampler calls only: ppnd16 (+ - * / sqrt), ln_portable (bit casts, + - * /), keyed (integer ops)")
    # ln
    worst = 0.0
    for _ in range(2000):
        x = 2.0 ** rng.uniform(-53, 0)
        worst = max(worst, float(ulps(ln_portable(x), dec_ln(x))))
    print(f"N2 ln_portable over 2000 arguments in [2^-53, 1): worst error {worst:.2f} ulp (criterion <= 2)")
    worst = 0.0
    for _ in range(2000):
        x = -rng.uniform(0, 40)
        worst = max(worst, float(ulps(exp_portable(x), D(x).exp())))
    print(f"N2 exp_portable over 2000 arguments in [-40, 0]: worst error {worst:.2f} ulp (criterion <= 2)")

    # quantile round trip against a 90-digit Phi
    ps = [2.0 ** -53, 2.0 ** -52 * 1.5, 2.0 ** -40, 2.0 ** -30]
    ps += [2.0 ** rng.uniform(-53, -1) for _ in range(1500)]
    ps += [rng.random() * 0.5 for _ in range(1500)]
    ps += [((m + 0.5) / 4503599627370496.0) for m in (0, 1, 2, 4503599627370495 // 2, 4503599627370494)]
    worst = (0.0, 0.0)
    for p in ps:
        if p >= 0.5:
            continue
        z = ppnd16(p)
        err = float(abs(dec_phi_lower(z) / D(p) - 1))
        if err > worst[0]:
            worst = (err, p)
    print(f"N2 round trip |Phi(z(p))/p - 1| over {len(ps)} p in (0, 1/2): worst {worst[0]:.2e} at p = {worst[1]:.3e} (criterion <= 2e-15)")
    # A5: the relative error of z itself, against Newton refinement of the 90-digit Phi
    worst_z = (0.0, 0.0)
    for p in ps[:1200]:
        if p >= 0.5:
            continue
        z0 = ppnd16(p)
        zd = D(z0)
        for _ in range(3):
            phi = (-(zd * zd) / 2).exp() / (2 * PI).sqrt()
            zd = zd - (dec_phi_lower(float(zd)) if False else dec_phi_lower_dec(zd) - D(p)) / phi
        err = float(abs(D(z0) / zd - 1))
        if err > worst_z[0]:
            worst_z = (err, p)
    print(f"A5 relative error of z against Newton-refined 90-digit quantile over 1200 p: worst {worst_z[0]:.2e} at p = {worst_z[1]:.3e} (AS241 states about 1e-16)")
    nd = NormalDist()
    d = max(abs(ppnd16(p) - nd.inv_cdf(p)) / abs(nd.inv_cdf(p)) for p in [rng.random() for _ in range(20000)] if abs(p - 0.5) > 1e-9)
    print(f"   portable vs statistics.NormalDist.inv_cdf (libm log): worst relative difference {d:.2e}")
    zmin = gauss_from_word(0)
    zmax = gauss_from_word((1 << 64) - 1)
    print(f"   extreme keyed Gaussians: word 0 -> {zmin:.6f}, word 2^64-1 -> {zmax:.6f} (symmetric: {zmin == -zmax})")

    # distribution of 10^6 keyed Gaussians
    n = 10**6
    z = [gauss(2026, 16, 0, k) for k in range(n)]
    print(f"N3 distribution of {n} keyed Gaussians (seed 2026, stream 16, tower 0, shot 0..n-1):")
    report(z, "keyed AS241")
    # control: Irwin-Hall sum of 12 uniforms
    ih = [sum((keyed(5, 16, 0, 12 * k + j) >> 11) / 9007199254740992.0 for j in range(12)) - 6.0 for k in range(n // 4)]
    report(ih, "control: sum of 12 uniforms - 6")
    # control: 4096-quantile table
    table = [nd.inv_cdf((i + 0.5) / 4096) for i in range(4096)]
    tb = [table[keyed(6, 16, 0, k) >> 52] for k in range(n // 4)]
    report(tb, "control: table of 4096 quantiles")
    # A6: tail counts
    for label, zz, scale in (("keyed AS241", z, 1.0), ("control: table of 4096 quantiles (10^6)", [table[keyed(6, 16, 0, k) >> 52] for k in range(n)], 1.0)):
        c4 = sum(abs(v) > 4 for v in zz)
        c5 = sum(abs(v) > 5 for v in zz)
        e4, e5 = n * math.erfc(4 / math.sqrt(2)), n * math.erfc(5 / math.sqrt(2))
        print(f"A6 tail counts {label:42s}: |z|>4 {c4} (expected {e4:.1f}, z {(c4 - e4) / math.sqrt(e4):+.2f}); |z|>5 {c5} (expected {e5:.2f}, z {(c5 - e5) / math.sqrt(e5):+.2f})")


def report(z: list[float], label: str) -> None:
    n = len(z)
    mean = sum(z) / n
    var = sum((v - mean) ** 2 for v in z) / n
    sd = math.sqrt(var)
    skew = sum(((v - mean) / sd) ** 3 for v in z) / n
    kurt = sum(((v - mean) / sd) ** 4 for v in z) / n - 3.0
    zs = [mean * math.sqrt(n), (var - 1.0) * math.sqrt(n / 2.0), skew * math.sqrt(n / 6.0), kurt * math.sqrt(n / 24.0)]
    u = sorted(0.5 * math.erfc(-v / math.sqrt(2.0)) for v in z)  # check only: libm erfc
    u = [min(max(x, 1e-300), 1.0 - 1e-16) for x in u]
    a2 = -n - sum((2 * i + 1) * (math.log(u[i]) + math.log(1.0 - u[n - 1 - i])) for i in range(n)) / n
    zm = max(abs(v) for v in z)
    ok = all(abs(v) < 4 for v in zs) and a2 < 3.857 and zm <= 8.4
    print(f"  {label:34s} mean z {zs[0]:+5.2f}  var z {zs[1]:+5.2f}  skew z {zs[2]:+5.2f}  exkurt z {zs[3]:+6.2f}  AD {a2:7.2f}  max|z| {zm:5.2f}  {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
