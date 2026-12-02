"""The analytic bodies' kernels in f64 (and on Jets for derivatives): what TASK-S5-07 would build.

Convention (as `docs/research/paper-benchmarks/common.py`): G = 1, density 1 (kg/m^3, kg/m^2 or
kg/m as the body is a solid, sheet or rod; a ring has mass 1), U = integral dm / r (positive),
g = grad U (points at the mass), T = grad grad U. Body frame; metres.

    ellipsoid      Kellogg (1929) p. 194 eq. (33) and p. 194 eqs (34)-(36), in Carlson's R_F, R_D
    rod            Werner & Scheeres (1997) p. 321 eq. (7), as 2L R_C (Carlson 1995 eq. (71))
    ring           Gauss via Kellogg (1929) pp. 58-61 eq. (8): U = m / AGM(r1, r2); g by R_D
    polygon sheet  Werner & Scheeres (1997) p. 321 eq. (8): edge rods minus h times solid angle
    disc, annulus  rings summed over the radius (a 1-D integral of the ring kernel)
    revolved solid the divergence theorem (Werner & Scheeres 1997 p. 317 eq. (1)) over the surface
                   of revolution: the azimuth in closed form (R_F, R_D), a 1-D integral along the
                   profile by graded Gauss-Legendre panels
Standard library only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

from carlson import rc, rd, rf, rf0, val
from jets import Jet, jsqrt

Vec = tuple[float, float, float]
PI = math.pi


# ----------------------------------------------------------------------------------------------
# Gauss-Legendre nodes on [0, 1]
# ----------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def gauss01(n: int) -> tuple[tuple[float, float], ...]:
    """n-point Gauss-Legendre nodes and weights on [0, 1] (Newton on the three-term recurrence)."""
    out = []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-16:
                break
        p0, p1 = 1.0, x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1)
        w = 2 / ((1 - x * x) * dp * dp)
        out.append(((1 - x) / 2, w / 2))
    return tuple(sorted(out))


def graded_panels(t_star: float, d_t: float, lo: float = 0.0, hi: float = 1.0,
                  cap: float = 0.25) -> list[tuple[float, float]]:
    """Panels of [lo, hi] graded geometrically toward t_star, whose nearest complex singularity is
    d_t away (in the same units): breakpoints at t_star and t_star +- d_t 2^k. Each panel then sees
    its singularity at least about its own length away, so an n-point rule converges at a fixed
    geometric rate on every panel (Trefethen 2008, Thm 4.5 eq. (4.14)). No panel is longer than
    `cap` of the piece: the ring kernel is also singular where r2 = 0 or s = 0 at complex t, which
    the real foot does not see (measured: without the cap, order 12 misses 1e-11 on the torus's
    axis and inside a spheroid; with it, 1e-15)."""
    t_star = min(max(t_star, lo), hi)
    d_t = max(d_t, 1e-15 * (hi - lo))
    cuts = {lo, hi}
    if lo < t_star < hi:
        cuts.add(t_star)
    step = d_t
    while step < (hi - lo):
        for c in (t_star - step, t_star + step):
            if lo < c < hi:
                cuts.add(c)
        step *= 2
    c = sorted(cuts)
    out = []
    for a, b in zip(c[:-1], c[1:]):
        n = max(1, math.ceil((b - a) / (cap * (hi - lo)) - 1e-12))
        out += [(a + (b - a) * i / n, a + (b - a) * (i + 1) / n) for i in range(n)]
    return out


# ----------------------------------------------------------------------------------------------
# Ellipsoid (semi-axes a, b, c along x, y, z)
# ----------------------------------------------------------------------------------------------

def ellipsoid_lambda(ax: Sequence[float], p: Sequence[float]) -> float:
    """The largest root of sum x_i^2/(a_i^2 + lam) = 1 (Kellogg p. 193, below eq. (31)); 0 inside.
    Newton from the left end of the bracket [r^2 - a_max^2, r^2 - a_min^2]: f is convex and
    decreasing there, so the iterates rise monotonically to the root."""
    if sum(x * x / (a * a) for x, a in zip(p, ax)) <= 1.0:
        return 0.0
    r2 = sum(x * x for x in p)
    lam = max(0.0, r2 - max(ax) ** 2)
    for _ in range(200):
        f = sum(x * x / (a * a + lam) for x, a in zip(p, ax)) - 1.0
        df = -sum(x * x / (a * a + lam) ** 2 for x, a in zip(p, ax))
        step = -f / df
        new = lam + step
        if new <= lam:  # the monotone sequence has stopped rising: rounding level
            break
        lam = new
    return lam


def ellipsoid(ax: Sequence[float], p: Sequence[float], r: float = 1e-16,
              lam_term: bool = True) -> tuple[float, Vec, list[list[float]]]:
    """U, g, T of the uniform ellipsoid (density 1), Kellogg (1929) eqs (33)-(36) written with
    R_F and R_D (DLMF 19.16.1, 19.16.5): with A_i = a_i^2 + lam,
        int_lam^inf du/Delta = 2 R_F(A1, A2, A3),  int_lam^inf du/((a_i^2+u) Delta) = (2/3) R_D(A_j, A_k, A_i),
        U = pi abc [2 R_F - sum x_i^2 (2/3) R_D_i],  g_i = -2 pi abc x_i (2/3) R_D_i,
        T_ij = -2 pi abc [delta_ij (2/3) R_D_i - x_i lam_j / (A_i Delta)],  lam_j = (2 x_j/A_j) / sum x_k^2/A_k^2."""
    a, b, c = ax
    lam = ellipsoid_lambda(ax, p)
    big = [a * a + lam, b * b + lam, c * c + lam]
    f = 2.0 * rf(big[0], big[1], big[2], math.sqrt, r)
    di = [2.0 / 3.0 * rd(big[1], big[2], big[0], math.sqrt, r), 2.0 / 3.0 * rd(big[0], big[2], big[1], math.sqrt, r),
          2.0 / 3.0 * rd(big[0], big[1], big[2], math.sqrt, r)]
    k = PI * a * b * c
    u = k * (f - sum(p[i] * p[i] * di[i] for i in range(3)))
    g = tuple(-2.0 * k * p[i] * di[i] for i in range(3))
    t = [[-2.0 * k * di[i] if i == j else 0.0 for j in range(3)] for i in range(3)]
    if lam > 0.0 and lam_term:
        delta = math.sqrt(big[0] * big[1] * big[2])
        s2 = sum(p[i] * p[i] / (big[i] * big[i]) for i in range(3))
        dl = [2.0 * p[j] / big[j] / s2 for j in range(3)]
        for i in range(3):
            for j in range(3):
                t[i][j] += 2.0 * k * p[i] * dl[j] / (big[i] * delta)
    return u, g, t  # type: ignore[return-value]


# ----------------------------------------------------------------------------------------------
# Rod (segment A-B, line density 1)
# ----------------------------------------------------------------------------------------------

def _sub(a: Sequence[Any], b: Sequence[Any]) -> list[Any]:
    return [a[i] - b[i] for i in range(3)]


def _dot(a: Sequence[Any], b: Sequence[Any]) -> Any:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def rod_terms(a_end: Sequence[float], b_end: Sequence[float], p: Sequence[Any], sqrt: Callable[[Any], Any] = jsqrt):
    """(s = r1 + r2, L, s - L, r1, r2, e1, e2) without cancellation: s - L = (r1 - t1) + (r2 - t2),
    t1, t2 the signed projections of P - A and B - P on the rod, r - t = d^2/(r + t) when t >= 0."""
    axis = _sub(b_end, a_end)
    length = math.sqrt(_dot(axis, axis))
    u = [x / length for x in axis]
    pa, pb = _sub(p, a_end), _sub(p, b_end)
    r1, r2 = sqrt(_dot(pa, pa)), sqrt(_dot(pb, pb))
    t1, t2 = _dot(pa, u), -_dot(pb, u)
    cr = [pa[1] * u[2] - pa[2] * u[1], pa[2] * u[0] - pa[0] * u[2], pa[0] * u[1] - pa[1] * u[0]]
    d2 = _dot(cr, cr)

    def gap(r: Any, t: Any) -> Any:
        return d2 / (r + t) if val(t) >= 0 else r - t

    s_minus = gap(r1, t1) + gap(r2, t2)
    return r1 + r2, length, s_minus, r1, r2, [x / r1 for x in pa], [x / r2 for x in pb]


def rod(a_end: Sequence[float], b_end: Sequence[float], p: Sequence[float]) -> tuple[float, Vec, list[list[float]]]:
    """U = ln((s+L)/(s-L)) = 2L R_C(s^2, (s-L)(s+L)) (Werner & Scheeres 1997 eq. (7); Carlson 1995
    eq. (71)); g = -2L/D (e1 + e2), D = s^2 - L^2; T = 4Ls/D^2 w w^T - 2L/D sum (I - e e^T)/r."""
    s, length, s_minus, r1, r2, e1, e2 = rod_terms(a_end, b_end, p, math.sqrt)
    d = s_minus * (s + length)
    u = 2.0 * length * rc(s * s, d)
    w = [e1[i] + e2[i] for i in range(3)]
    g = tuple(-2.0 * length / d * w[i] for i in range(3))
    t = [[4.0 * length * s / (d * d) * w[i] * w[j]
          - 2.0 * length / d * (((1.0 if i == j else 0.0) - e1[i] * e1[j]) / r1
                                + ((1.0 if i == j else 0.0) - e2[i] * e2[j]) / r2)
          for j in range(3)] for i in range(3)]
    return u, g, t  # type: ignore[return-value]


def rod_naive(a_end: Sequence[float], b_end: Sequence[float], p: Sequence[float]) -> float:
    """The control: ln((r1 + r2 + L)/(r1 + r2 - L)) as written."""
    r1 = math.dist(p, a_end)
    r2 = math.dist(p, b_end)
    length = math.dist(a_end, b_end)
    if r1 + r2 - length <= 0.0:
        return math.inf  # the cancellation has taken every digit
    return math.log((r1 + r2 + length) / (r1 + r2 - length))


# ----------------------------------------------------------------------------------------------
# Ring (radius a in the plane z = 0, centred on the axis, mass 1)
# ----------------------------------------------------------------------------------------------

def ring_u(a: float, rho: float, z: float, short: int = 0) -> float:
    """U = 1 / M(r1, r2), r1 and r2 the least and greatest distances to the ring (Gauss; Kellogg
    1929 pp. 58-61 eq. (8); Carlson 1995 eq. (45) with U = (2/pi) R_F(0, r1^2, r2^2))."""
    r1 = math.sqrt((rho - a) ** 2 + z * z)
    r2 = math.sqrt((rho + a) ** 2 + z * z)
    x, y = r1, r2
    steps = []
    while abs(x - y) > 1e-15 * x:
        steps.append((x, y))
        x, y = (x + y) / 2, math.sqrt(x * y)
    if short:  # the control: stop `short` steps early
        x, y = steps[max(0, len(steps) - short)] if steps else (x, y)
    m = (x + y) / 2
    return 1.0 / m


def ring_g(a: float, rho: float, z: float) -> tuple[float, float]:
    """(g_rho, g_z) = -(2/(3 pi)) [D1 (rho - a) + D2 (rho + a), z (D1 + D2)], D1 = R_D(0, r2^2, r1^2),
    D2 = R_D(0, r1^2, r2^2): the chain rule on U = (2/pi) R_F(0, r1^2, r2^2) with dR_F/dz = -R_D/6
    (DLMF 19.18.1)."""
    q1 = (rho - a) ** 2 + z * z
    q2 = (rho + a) ** 2 + z * z
    d1, d2 = rd(0.0, q2, q1), rd(0.0, q1, q2)
    c = -2.0 / (3.0 * PI)
    return c * (d1 * (rho - a) + d2 * (rho + a)), c * z * (d1 + d2)


def ring_kernels(s: Any, dz: Any, rho: Any) -> tuple[Any, Any]:
    """J0 = int_0^2pi dphi / r = 4 R_F(0, r1^2, r2^2) and J1 = int_0^2pi cos(phi) dphi / r =
    (4/3)[r2^2 R_D(0, r1^2, r2^2) - r1^2 R_D(0, r2^2, r1^2)] for a ring of radius s at height
    offset dz seen from radius rho (DLMF 19.23.1, and Carlson 1995 eq. (57) made homogeneous)."""
    q1 = (s - rho) * (s - rho) + dz * dz
    q2 = (s + rho) * (s + rho) + dz * dz
    # the zero argument stays a plain 0.0: a Jet's sqrt at 0 has no derivative, and it needs none
    j0 = 4 * rf(0.0, q1, q2, jsqrt)
    j1 = 4 * (q2 * rd(0.0, q1, q2, jsqrt) - q1 * rd(0.0, q2, q1, jsqrt)) / 3
    return j0, j1


# ----------------------------------------------------------------------------------------------
# Polygon sheet (planar, surface density 1)
# ----------------------------------------------------------------------------------------------

def _cross(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def polygon_sheet(verts: Sequence[Sequence[float]], p: Sequence[float],
                  solid_angle: bool = True) -> tuple[float, Vec, list[list[float]]]:
    """U = sum_e (n_e . r_e) L_e - h w, g = w n - sum_e n_e L_e (Werner & Scheeres 1997 eqs (3)-(8)):
    n the unit normal (vertices anticlockwise about it), n_e the outward in-plane edge normals,
    r_e from P to a point of edge e, L_e the edge's rod potential, h = n.(V0 - P), w the signed
    solid angle (sign of h), by van Oosterom-Strackee per fan triangle (Werner & Scheeres eq. (27)).
    T = n grad(w)^T - sum n_e grad(L_e)^T, grad L_e the rod's g, grad w the loop's Biot-Savart sum."""
    m = len(verts)
    n_raw = [0.0, 0.0, 0.0]
    for i in range(m):
        c = _cross(verts[i], verts[(i + 1) % m])
        n_raw = [n_raw[k] + c[k] for k in range(3)]
    nn = math.sqrt(_dot(n_raw, n_raw))
    n = [x / nn for x in n_raw]
    h = _dot(n, _sub(verts[0], p))
    u = 0.0
    g = [0.0, 0.0, 0.0]
    t = [[0.0] * 3 for _ in range(3)]
    grad_w = [0.0, 0.0, 0.0]
    for i in range(m):
        a, b = verts[i], verts[(i + 1) % m]
        e = _sub(b, a)
        ne = _cross(e, n)
        le = math.sqrt(_dot(ne, ne))
        ne = [x / le for x in ne]
        lu, lg, _ = rod(a, b, p)
        u += _dot(ne, _sub(a, p)) * lu
        for k in range(3):
            g[k] -= ne[k] * lu
            for j in range(3):
                t[k][j] -= ne[k] * lg[j]
        ra, rb = _sub(a, p), _sub(b, p)
        la, lb = math.sqrt(_dot(ra, ra)), math.sqrt(_dot(rb, rb))
        cab = _cross(ra, rb)
        f = (la + lb) / (la * lb * (la * lb + _dot(ra, rb)))
        grad_w = [grad_w[k] + cab[k] * f for k in range(3)]
    w = 0.0
    r0 = _sub(verts[0], p)
    for i in range(1, m - 1):
        r1, r2 = _sub(verts[i], p), _sub(verts[i + 1], p)
        l0, l1, l2 = (math.sqrt(_dot(r, r)) for r in (r0, r1, r2))
        num = _dot(r0, _cross(r1, r2))
        den = l0 * l1 * l2 + l0 * _dot(r1, r2) + l1 * _dot(r2, r0) + l2 * _dot(r0, r1)
        w += 2.0 * math.atan2(num, den)
    if not solid_angle:  # the control: the face term left out
        w = 0.0
        grad_w = [0.0, 0.0, 0.0]
    u -= h * w
    for k in range(3):
        g[k] += w * n[k]
        for j in range(3):
            t[k][j] += n[k] * grad_w[j]
    return u, tuple(g), t  # type: ignore[return-value]


# ----------------------------------------------------------------------------------------------
# Disc and annulus sheets (surface density 1, plane z = 0) by rings
# ----------------------------------------------------------------------------------------------

def disc_sheet(inner: float, outer: float, x: Any, y: Any, z: Any, order: int = 12) -> Any:
    """U = int_inner^outer s J0(s) ds, J0 the ring kernel (a ring of radius s, density 1, carries
    mass 2 pi s ds and U_ring = J0 / (2 pi) per unit mass). Panels graded toward s = rho, whose
    complex singularity is |z| away. Works on Jets (x, y, z) for g and T."""
    rho = jsqrt(x * x + y * y)
    total = 0 * z
    span = outer - inner
    for lo, hi in graded_panels((val(rho) - inner) / span, abs(val(z)) / span):
        for t, w in gauss01(order):
            s = inner + span * (lo + (hi - lo) * t)
            j0, _ = ring_kernels(s, 0 * z - z, rho)
            total = total + j0 * (s * w * (hi - lo) * span)
    return total


# ----------------------------------------------------------------------------------------------
# Solids of revolution about z: the profile, anticlockwise in the (s, z) half-plane
# ----------------------------------------------------------------------------------------------

class Segment:
    """A straight piece of profile from (s0, z0) to (s1, z1)."""

    def __init__(self, p0: tuple[float, float], p1: tuple[float, float]):
        self.p0, self.p1 = p0, p1
        self.length = math.dist(p0, p1)

    def at(self, t: float) -> tuple[float, float, float, float]:
        """(s, z, ds/dt, dz/dt)."""
        (s0, z0), (s1, z1) = self.p0, self.p1
        return s0 + t * (s1 - s0), z0 + t * (z1 - z0), s1 - s0, z1 - z0

    def nearest(self, rho: float, z: float) -> tuple[float, float]:
        """(t of the foot, distance in t units)."""
        (s0, z0), (s1, z1) = self.p0, self.p1
        ds, dz = s1 - s0, z1 - z0
        t = ((rho - s0) * ds + (z - z0) * dz) / (ds * ds + dz * dz)
        tc = min(max(t, 0.0), 1.0)
        d = math.hypot(s0 + tc * ds - rho, z0 + tc * dz - z)
        return t, d / self.length


class Arc:
    """An elliptical arc (cs + A cos th, cz + B sin th), th from th0 to th1 (anticlockwise)."""

    def __init__(self, centre: tuple[float, float], radii: tuple[float, float], th0: float, th1: float):
        self.c, self.r, self.th0, self.th1 = centre, radii, th0, th1

    def at(self, t: float) -> tuple[float, float, float, float]:
        th = self.th0 + t * (self.th1 - self.th0)
        k = self.th1 - self.th0
        return (self.c[0] + self.r[0] * math.cos(th), self.c[1] + self.r[1] * math.sin(th),
                -self.r[0] * math.sin(th) * k, self.r[1] * math.cos(th) * k)

    def nearest(self, rho: float, z: float) -> tuple[float, float]:
        th = math.atan2((z - self.c[1]) / self.r[1], (rho - self.c[0]) / self.r[0])
        while th < self.th0:
            th += 2 * math.pi
        while th > self.th1 + 1e-12 and th - 2 * math.pi >= self.th0 - 1e-12:
            th -= 2 * math.pi
        t = (th - self.th0) / (self.th1 - self.th0)
        tc = min(max(t, 0.0), 1.0)
        s, zz, _, _ = self.at(tc)
        d = math.hypot(s - rho, zz - z)
        speed = min(self.r) * abs(self.th1 - self.th0)
        return t, d / speed


def revolve_u(profile: Sequence[Any], x: Any, y: Any, z: Any, order: int = 12) -> Any:
    """U = (1/2) oint n.(x' - x)/|x' - x| dS over the surface of revolution (Werner & Scheeres 1997
    eq. (1)); per profile point (s, z') with outward meridional normal (n_s, n_z) = (z_t, -s_t)/|c_t|
    and dS = s dphi dl:  (1/2) int s [(n_s s + n_z dz) J0 - n_s rho J1] dl,  dz = z' - z.
    Works on Jets for g and T."""
    rho = jsqrt(x * x + y * y)
    total = 0 * z
    for piece in profile:
        t_star, d_t = piece.nearest(val(rho), val(z))
        for lo, hi in graded_panels(t_star, d_t):
            for t, w in gauss01(order):
                s, zp, st, zt = piece.at(lo + (hi - lo) * t)
                if s <= 0.0:
                    continue  # the axis: dS = 0
                dz = zp - z
                j0, j1 = ring_kernels(s, dz, rho)
                # n dl = (zt, -st) dt
                f = s * ((zt * s - st * dz) * j0 - zt * rho * j1)
                total = total + f * (0.5 * w * (hi - lo))
    return total


def revolve_g(profile: Sequence[Any], x: float, y: float, z: float, order: int = 12) -> Vec:
    """g = -oint n / r dS: g_z = int s s_t J0 dt ... written out: g_rho = -int s z_t J1 dt,
    g_z = +int s s_t J0 dt (n_z dl = -s_t dt)."""
    rho = math.hypot(x, y)
    g_rho = g_z = 0.0
    for piece in profile:
        t_star, d_t = piece.nearest(rho, z)
        for lo, hi in graded_panels(t_star, d_t):
            for t, w in gauss01(order):
                s, zp, st, zt = piece.at(lo + (hi - lo) * t)
                if s <= 0.0:
                    continue
                j0, j1 = ring_kernels(s, zp - z, rho)
                g_rho -= s * zt * j1 * w * (hi - lo)
                g_z += s * st * j0 * w * (hi - lo)
    c = x / rho if rho > 0 else 1.0
    sn = y / rho if rho > 0 else 0.0
    return g_rho * c, g_rho * sn, g_z


def revolve_volume(profile: Sequence[Any], order: int = 12) -> float:
    """V = pi oint s^2 dz (Green's theorem in the meridional half-plane)."""
    v = 0.0
    for piece in profile:
        for t, w in gauss01(order):
            s, _, _, zt = piece.at(t)
            v += math.pi * s * s * zt * w
    return v


def revolve_moments(profile: Sequence[Any], order: int = 16) -> dict[str, float]:
    """Volume, centroid height and central moments (per unit density) from the profile alone, by
    Green's theorem in the half-plane: int z^k dV = pi oint s^2 z^k dz, int x^2 z^k dV =
    (pi/4) oint s^4 z^k dz. Raw sums about z = 0 first, then shifted to the centroid."""
    m = {k: 0.0 for k in ("v", "z", "zz", "zzz", "xx", "xxz")}
    for piece in profile:
        for t, w in gauss01(order):
            s, z, _, zt = piece.at(t)
            a, b = math.pi * s * s * zt * w, math.pi / 4 * s ** 4 * zt * w
            m["v"] += a
            m["z"] += a * z
            m["zz"] += a * z * z
            m["zzz"] += a * z ** 3
            m["xx"] += b
            m["xxz"] += b * z
    v = m["v"]
    c = m["z"] / v
    szz = m["zz"] - v * c * c
    return {"volume": v, "centroid_z": c, "S_xx": m["xx"], "S_zz": szz,
            "T_zzz": m["zzz"] - 3 * c * m["zz"] + 2 * v * c ** 3, "T_xxz": m["xxz"] - c * m["xx"]}


def cylinder_profile(a: float, z0: float, z1: float) -> list[Any]:
    return [Segment((0.0, z0), (a, z0)), Segment((a, z0), (a, z1)), Segment((a, z1), (0.0, z1))]


def cone_profile(a: float, z0: float, h: float) -> list[Any]:
    """Base radius a at z0, apex at z0 + h."""
    return [Segment((0.0, z0), (a, z0)), Segment((a, z0), (0.0, z0 + h))]


def torus_profile(big_r: float, b: float) -> list[Any]:
    # two half arcs so that each panel set sees one nearest point
    return [Arc((big_r, 0.0), (b, b), -math.pi, 0.0), Arc((big_r, 0.0), (b, b), 0.0, math.pi)]


def spheroid_profile(a: float, c: float) -> list[Any]:
    """Equatorial semi-axis a, polar c: the right half of the ellipse, from the south pole."""
    return [Arc((0.0, 0.0), (a, c), -math.pi / 2, 0.0), Arc((0.0, 0.0), (a, c), 0.0, math.pi / 2)]


def with_jets(fn: Callable[..., Any], p: Sequence[float], *args: Any, **kw: Any) -> tuple[float, Vec, list[list[float]]]:
    """Run a kernel on Jets at p: U, g and T."""
    x, y, z = (Jet.variable(p[i], i) for i in range(3))
    out = fn(*args, x, y, z, **kw)
    return out.v, tuple(out.g), out.h  # type: ignore[return-value]


__all__ = ["ellipsoid", "rod", "rod_naive", "ring_u", "ring_g", "ring_kernels", "polygon_sheet", "disc_sheet",
           "revolve_u", "revolve_g", "revolve_volume", "cylinder_profile", "cone_profile", "torus_profile",
           "spheroid_profile", "with_jets", "gauss01", "graded_panels", "rf0"]
