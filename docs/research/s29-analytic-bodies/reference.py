"""50-digit references in `decimal`, each by a different reduction from the f64 kernel it checks.

    ring        U = (2/pi) int_0^{pi/2} dpsi / sqrt(r1^2 cos^2 + r2^2 sin^2) (DLMF 19.23.1) by graded
                Gauss-Legendre, not the AGM
    ellipsoid   Kellogg (1929) eq. (33) integrated directly after u = lam + K(1/w^2 - 1), not R_F/R_D
    rod         ln((r1 + r2 + L)/(r1 + r2 - L)) as written: at 50 digits the cancellation is harmless
    polygon     Werner & Scheeres eq. (8) at 50 digits (as paper-benchmarks' mp_reference), and a
                direct 2-D Gauss product rule over the fan triangles off the plane
    revolved    rings summed over the meridional cross-section (a 2-D rule of Decimal AGM rings):
                volume, not the divergence theorem's surface; on the axis, 1-D closed forms
Inputs are taken exactly from their f64 values (Decimal(float)). Standard library only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from decimal import Decimal, getcontext
from functools import lru_cache

getcontext().prec = 50
D = Decimal
EPS = D(10) ** -45


def dec(x: float) -> Decimal:
    return D(x)  # exact binary value


@lru_cache(maxsize=None)
def pi() -> Decimal:
    def atan_inv(n: int) -> Decimal:
        x, x2, total, k, term = D(1) / n, D(1) / (n * n), D(0), 0, D(1) / n
        sign = 1
        while abs(term) > EPS / 100:
            total += sign * term / (2 * k + 1)
            term *= x2
            k += 1
            sign = -sign
        return total
    return 16 * atan_inv(5) - 4 * atan_inv(239)


def cos_sin(x: Decimal) -> tuple[Decimal, Decimal]:
    """cos and sin by Taylor series after halving the argument and doubling back."""
    halvings = 0
    while abs(x) > D("0.01"):
        x /= 2
        halvings += 1
    c, s, term, k = D(1), D(0), D(1), 0
    # cos
    c_sum, t = D(0), D(1)
    k = 0
    while abs(t) > EPS / 1000:
        c_sum += t
        t *= -x * x / ((2 * k + 1) * (2 * k + 2))
        k += 1
    s_sum, t, k = D(0), x, 0
    while abs(t) > EPS / 1000:
        s_sum += t
        t *= -x * x / ((2 * k + 2) * (2 * k + 3))
        k += 1
    c, s = c_sum, s_sum
    for _ in range(halvings):
        c, s = c * c - s * s, 2 * s * c
    return c, s


def atan(x: Decimal) -> Decimal:
    """atan by halving the argument (atan x = 2 atan(x / (1 + sqrt(1 + x^2)))) then Taylor."""
    doublings = 0
    while abs(x) > D("0.01"):
        x = x / (1 + (1 + x * x).sqrt())
        doublings += 1
    total, t, k = D(0), x, 0
    while abs(t) > EPS / 1000:
        total += t / (2 * k + 1)
        t *= -x * x
        k += 1
    return total * (2 ** doublings)


def atan2(y: Decimal, x: Decimal) -> Decimal:
    if x > 0:
        return atan(y / x)
    if x < 0:
        return atan(y / x) + (pi() if y >= 0 else -pi())
    return pi() / 2 if y > 0 else -pi() / 2


@lru_cache(maxsize=None)
def gauss01(n: int) -> tuple[tuple[Decimal, Decimal], ...]:
    """n-point Gauss-Legendre on [0, 1] at 50 digits (Newton from the f64 nodes)."""
    out = []
    for i in range(1, n + 1):
        x = D(math.cos(math.pi * (i - 0.25) / (n + 0.5)))
        for _ in range(60):
            p0, p1 = D(1), x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < EPS:
                break
        p0, p1 = D(1), x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1)
        out.append(((1 - x) / 2, 1 / ((1 - x * x) * dp * dp)))
    return tuple(out)


def integrate(f: Callable[[Decimal], Decimal], lo: Decimal, hi: Decimal, n: int = 40,
              toward: Decimal | None = None, scale: Decimal | None = None) -> Decimal:
    """Gauss-Legendre on [lo, hi], panels graded toward `toward` at `scale` when given."""
    cuts = [lo, hi]
    if toward is not None and scale is not None and scale > 0:
        step = scale
        while step < hi - lo:
            for c in (toward - step, toward + step):
                if lo < c < hi:
                    cuts.append(c)
            step *= 2
        if lo < toward < hi:
            cuts.append(toward)
    cuts.sort()
    total = D(0)
    for a, b in zip(cuts[:-1], cuts[1:]):
        for t, w in gauss01(n):
            total += w * (b - a) * f(a + (b - a) * t)
    return total


def agm(x: Decimal, y: Decimal) -> Decimal:
    while abs(x - y) > EPS * x:
        x, y = (x + y) / 2, (x * y).sqrt()
    return (x + y) / 2


# --- ring ---------------------------------------------------------------------------------------

def ring_u(a: float, rho: float, z: float, n: int = 40) -> Decimal:
    """(2/pi) int_0^{pi/2} dpsi / sqrt(r1^2 cos^2 psi + r2^2 sin^2 psi), graded toward psi = 0."""
    a_, r_, z_ = dec(a), dec(rho), dec(z)
    q1 = (r_ - a_) ** 2 + z_ * z_
    q2 = (r_ + a_) ** 2 + z_ * z_

    def f(psi: Decimal) -> Decimal:
        c, s = cos_sin(psi)
        return 1 / (q1 * c * c + q2 * s * s).sqrt()

    width = (q1 / q2).sqrt()
    return 2 / pi() * integrate(f, D(0), pi() / 2, n, D(0), width)


def ring_u_agm(a: float, rho: float, z: float) -> Decimal:
    a_, r_, z_ = dec(a), dec(rho), dec(z)
    return 1 / agm(((r_ - a_) ** 2 + z_ * z_).sqrt(), ((r_ + a_) ** 2 + z_ * z_).sqrt())


# --- ellipsoid ----------------------------------------------------------------------------------

def ellipsoid(ax: Sequence[float], p: Sequence[float], n: int = 60) -> tuple[Decimal, list[Decimal]]:
    """U and g of the uniform ellipsoid from Kellogg's integrals, substituted u = lam + K(1/w^2 - 1)
    with K = a_min^2 + lam, which makes both integrands analytic on [0, 1]."""
    a = [dec(v) for v in ax]
    x = [dec(v) for v in p]
    if sum(x[i] * x[i] / (a[i] * a[i]) for i in range(3)) <= 1:
        lam = D(0)
    else:
        lo, hi = D(0), sum(v * v for v in x)
        for _ in range(400):  # bisection to 50 digits on a decreasing function
            mid = (lo + hi) / 2
            if sum(x[i] * x[i] / (a[i] * a[i] + mid) for i in range(3)) > 1:
                lo = mid
            else:
                hi = mid
            if hi - lo < EPS * (1 + hi):
                break
        lam = (lo + hi) / 2
    k = min(a) ** 2 + lam
    c = [a[i] * a[i] + lam - k for i in range(3)]

    def root(w: Decimal) -> Decimal:
        return ((c[0] * w * w + k) * (c[1] * w * w + k) * (c[2] * w * w + k)).sqrt()

    def fu(w: Decimal) -> Decimal:
        return 2 * k * (1 - sum(x[i] * x[i] * w * w / (c[i] * w * w + k) for i in range(3))) / root(w)

    pab = pi() * a[0] * a[1] * a[2]
    u = pab * integrate(fu, D(0), D(1), n)
    g = []
    for i in range(3):
        def fg(w: Decimal, i: int = i) -> Decimal:
            return 2 * k * w * w / ((c[i] * w * w + k) * root(w))
        g.append(-2 * pab * x[i] * integrate(fg, D(0), D(1), n))
    return u, g


# --- rod ----------------------------------------------------------------------------------------

def rod_u(a_end: Sequence[float], b_end: Sequence[float], p: Sequence[float]) -> Decimal:
    pa = [dec(p[i]) - dec(a_end[i]) for i in range(3)]
    pb = [dec(p[i]) - dec(b_end[i]) for i in range(3)]
    ab = [dec(b_end[i]) - dec(a_end[i]) for i in range(3)]
    r1 = sum(v * v for v in pa).sqrt()
    r2 = sum(v * v for v in pb).sqrt()
    length = sum(v * v for v in ab).sqrt()
    return ((r1 + r2 + length) / (r1 + r2 - length)).ln()


# --- polygon sheet ------------------------------------------------------------------------------

def polygon_u(verts: Sequence[Sequence[float]], p: Sequence[float]) -> Decimal:
    """Werner & Scheeres (1997) eq. (8) at 50 digits."""
    v = [[dec(c) for c in q] for q in verts]
    x = [dec(c) for c in p]
    m = len(v)

    def sub(a: list[Decimal], b: list[Decimal]) -> list[Decimal]:
        return [a[i] - b[i] for i in range(3)]

    def cross(a: list[Decimal], b: list[Decimal]) -> list[Decimal]:
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

    def dot(a: list[Decimal], b: list[Decimal]) -> Decimal:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    nr = [D(0)] * 3
    for i in range(m):
        c = cross(v[i], v[(i + 1) % m])
        nr = [nr[k] + c[k] for k in range(3)]
    nn = dot(nr, nr).sqrt()
    n = [c / nn for c in nr]
    u = D(0)
    for i in range(m):
        a, b = v[i], v[(i + 1) % m]
        e = sub(b, a)
        ne = cross(e, n)
        le = dot(ne, ne).sqrt()
        ne = [c / le for c in ne]
        ra, rb = sub(a, x), sub(b, x)
        r1, r2, ll = dot(ra, ra).sqrt(), dot(rb, rb).sqrt(), dot(e, e).sqrt()
        u += dot(ne, ra) * ((r1 + r2 + ll) / (r1 + r2 - ll)).ln()
    w = D(0)
    r0 = sub(v[0], x)
    for i in range(1, m - 1):
        r1, r2 = sub(v[i], x), sub(v[i + 1], x)
        l0, l1, l2 = (dot(r, r).sqrt() for r in (r0, r1, r2))
        num = dot(r0, cross(r1, r2))
        den = l0 * l1 * l2 + l0 * dot(r1, r2) + l1 * dot(r2, r0) + l2 * dot(r0, r1)
        w += 2 * atan2(num, den)
    return u - dot(n, sub(v[0], x)) * w


def polygon_u_quadrature(verts: Sequence[Sequence[float]], p: Sequence[float], n: int = 24) -> Decimal:
    """The sheet's U by a Gauss product rule over each fan triangle (collapsed square), off the plane."""
    v = [[dec(c) for c in q] for q in verts]
    x = [dec(c) for c in p]
    total = D(0)
    for i in range(1, len(v) - 1):
        a, b, c = v[0], v[i], v[i + 1]
        e1 = [b[k] - a[k] for k in range(3)]
        e2 = [c[k] - a[k] for k in range(3)]
        cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]]
        area2 = sum(q * q for q in cr).sqrt()
        for s, ws in gauss01(n):
            for t, wt in gauss01(n):
                # (s, t) on the square to (s, s t) on the triangle, Jacobian s
                y = [a[k] + s * e1[k] + s * t * (e2[k] - e1[k]) for k in range(3)]
                r = sum((y[k] - x[k]) ** 2 for k in range(3)).sqrt()
                total += ws * wt * s * area2 / r
    return total


# --- revolved solids by rings over the cross-section ---------------------------------------------

def _ring_at(s: Decimal, zp: Decimal, rho: Decimal, z: Decimal) -> Decimal:
    """2 pi s / M(r1, r2): the potential of the ring of radius s at zp, per unit area of section."""
    return 2 * pi() * s / agm(((s - rho) ** 2 + (zp - z) ** 2).sqrt(), ((s + rho) ** 2 + (zp - z) ** 2).sqrt())


def cylinder_u(a: float, z0: float, z1: float, rho: float, z: float, n: int = 40) -> Decimal:
    a_, lo, hi, r_, z_ = dec(a), dec(z0), dec(z1), dec(rho), dec(z)
    return integrate(lambda zp: integrate(lambda s: _ring_at(s, zp, r_, z_), D(0), a_, n), lo, hi, n)


def cone_u(a: float, z0: float, h: float, rho: float, z: float, n: int = 40) -> Decimal:
    a_, lo, h_, r_, z_ = dec(a), dec(z0), dec(h), dec(rho), dec(z)
    return integrate(lambda zp: integrate(lambda s: _ring_at(s, zp, r_, z_), D(0), a_ * (1 - (zp - lo) / h_), n),
                     lo, lo + h_, n)


def torus_u(big_r: float, b: float, rho: float, z: float, n: int = 40) -> Decimal:
    """Polar coordinates (q, th) about the tube's centre; th by Gauss on [0, 2 pi]."""
    br, b_, r_, z_ = dec(big_r), dec(b), dec(rho), dec(z)

    def inner(th: Decimal) -> Decimal:
        c, s = cos_sin(th)
        return integrate(lambda q: q * _ring_at(br + q * c, q * s, r_, z_), D(0), b_, n)

    return integrate(inner, D(0), 2 * pi(), n)


def cylinder_axis_u(a: float, z0: float, z1: float, z: float) -> Decimal:
    """On the axis: 2 pi int (sqrt(a^2 + t^2) - |t|) dt, t = z' - z, in closed form
    (Na et al. 2015 eq. (4); Kellogg 1929 Ex. 4 p. 60 for the disc)."""
    a_ = dec(a)

    def prim(t: Decimal) -> Decimal:
        root = (a_ * a_ + t * t).sqrt()
        return (t * root + a_ * a_ * ((t + root) / a_).ln()) / 2 - t * abs(t) / 2

    return 2 * pi() * (prim(dec(z1) - dec(z)) - prim(dec(z0) - dec(z)))


def cone_axis_u(a: float, z0: float, h: float, z: float, n: int = 60, graded: bool = False) -> Decimal:
    a_, lo, h_, z_ = dec(a), dec(z0), dec(h), dec(z)

    def f(zp: Decimal) -> Decimal:
        s = a_ * (1 - (zp - lo) / h_)
        t = zp - z_
        return (s * s + t * t).sqrt() - abs(t)

    if lo < z_ < lo + h_:
        return 2 * pi() * (integrate(f, lo, z_, n) + integrate(f, z_, lo + h_, n))
    if graded:  # a point just past the apex: grade toward the apex at its distance
        return 2 * pi() * integrate(f, lo, lo + h_, n, lo + h_, abs(z_ - lo - h_))
    return 2 * pi() * integrate(f, lo, lo + h_, n)


def torus_axis_u(big_r: float, b: float, z: float, n: int = 60) -> Decimal:
    """2 pi int_{-b}^{b} [sqrt(R+^2 + t^2) - sqrt(R-^2 + t^2)] dz', R+- = R +- sqrt(b^2 - z'^2),
    with z' = b sin(th) so the integrand is analytic."""
    br, b_, z_ = dec(big_r), dec(b), dec(z)

    def f(th: Decimal) -> Decimal:
        c, s = cos_sin(th)
        zp = b_ * s
        half = b_ * c
        t = zp - z_
        return (((br + half) ** 2 + t * t).sqrt() - ((br - half) ** 2 + t * t).sqrt()) * b_ * c

    return 2 * pi() * integrate(f, -pi() / 2, pi() / 2, n)
