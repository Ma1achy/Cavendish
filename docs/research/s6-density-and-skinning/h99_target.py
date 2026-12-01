"""Holstein et al. 1999's target polyhedron, checked against the two papers that print values for it.

Run: ``python -I h99_target.py`` (standard library only; about 2 s). Output: ``h99_target.out.txt``.

The polyhedron is Holstein, Schürholz, Starr & Chakraborty 1999 (Geophysics 64(5), 1438-1446),
Appendix A, p. 1446. Holstein 2003 (Geophysics 68(1), 157-167), Appendix C, p. 167, uses it with a
linear density. This script checks, independently of any closed form:

1. Exact rational volume and centroid against Holstein 2003 eqs (C-2), (C-3); planarity of every
   facet; every directed edge used once each way (closed, consistently oriented surface).
2. Uniform density: the vertical field ratio g_z(P) / g_z(0) on the four tracks of Holstein 1999
   Table 2 (6 significant figures).
3. Linear density rho/rho_bar = A + (alpha B).(R/alpha), eq. (C-5): the dimensionless potential
   V/alpha^2 (G rho_bar = 1, lengths in units of alpha) at the 27 grid points of Holstein 2003
   Table 2 (about the origin) and Table 3 (about the centroid), 10 significant figures.

Method: surface quadrature on Duffy-mapped triangles (tensor Gauss-Legendre), from
  V0(P) = 1/2 sum_f h_f int_f 1/r dS,  grad V0 = -sum_f n_f int_f 1/r dS,
  int (R'-P)/r dV = sum_f n_f int_f r dS,
so V_lin(P) = (A + B.P) V0(P) + B . sum_f n_f int_f r dS. Every observation point is off the surface,
so the integrands are smooth and the rule converges geometrically; two refinements are printed.
"""

import math
from fractions import Fraction

# Appendix A of Holstein et al. 1999: vertices (x, y, z), z up, arbitrary length units.
VERTICES: list[tuple[int, int, int]] = [
    (10, 10, -12), (10, -10, -12), (-10, -10, -12), (-10, 10, -12), (-20, 30, -12),
    (30, 30, -12), (20, 20, -22), (20, -30, -22), (-20, -30, -22), (-20, 20, -22),
]
# Facets, 1-based vertex numbers, right-handed about the outward normal.
FACETS: list[tuple[int, ...]] = [
    (1, 6, 5, 4, 3, 2), (1, 2, 8, 7), (2, 3, 9, 8), (3, 4, 10, 9),
    (4, 5, 10), (5, 6, 7, 10), (1, 7, 6), (7, 8, 9, 10),
]
ALPHA = 24  # target length scale, "the approximate cube root of the target volume"
# Holstein 2003 eq. (C-5): rho/rho_bar = A + (alpha B).(R/alpha), doubling between R1 and R2.
DENSITY_A = -80 / 645
DENSITY_B = tuple(24 * 4 / 645 * b for b in (1, 2, -10))

Vec = tuple[float, float, float]


def sub(a: tuple[float, ...], b: tuple[float, ...]) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def cross(a: tuple[float, ...], b: tuple[float, ...]) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def check_geometry() -> None:
    """Exact checks in rationals: planarity, closure, volume and centroid."""
    v = [tuple(Fraction(c) for c in p) for p in VERTICES]
    six_vol = Fraction(0)
    moment = [Fraction(0)] * 3
    for f in FACETS:
        p = [v[i - 1] for i in f]
        n = cross(sub(p[1], p[0]), sub(p[2], p[0]))
        assert all(dot(n, sub(q, p[0])) == 0 for q in p[3:]), f"facet {f} is not planar"
        for k in range(1, len(p) - 1):
            d = dot(p[0], cross(p[k], p[k + 1]))
            six_vol += d
            for j in range(3):
                moment[j] += d * (p[0][j] + p[k][j] + p[k + 1][j])
    vol = six_vol / 6
    centroid = [m / (4 * six_vol) for m in moment]
    directed: dict[tuple[int, int], int] = {}
    for f in FACETS:
        for k in range(len(f)):
            e = (f[k], f[(k + 1) % len(f)])
            directed[e] = directed.get(e, 0) + 1
    unmatched = [e for e, c in directed.items() if c != 1 or (e[1], e[0]) not in directed]
    print(f"edges {len(directed) // 2}, unmatched or repeated directed edges: {unmatched}")
    print(f"V/alpha^3 = {vol / ALPHA**3}   Holstein 2003 (C-2): {Fraction(44000, 3) / ALPHA**3}")
    print(f"centroid/alpha = {[str(c / ALPHA) for c in centroid]}")
    print(f"  Holstein 2003 (C-3): {[str(Fraction(c, 88 * 24)) for c in (40, 250, -1541)]}")
    assert vol == Fraction(44000, 3)
    assert [c / ALPHA for c in centroid] == [Fraction(c, 88 * 24) for c in (40, 250, -1541)]


def gauss_legendre(n: int) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ws: list[float] = []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        dp = 1.0
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-16:
                break
        xs.append(x)
        ws.append(2 / ((1 - x * x) * dp * dp))
    return xs, ws


def triangle_rule(n: int) -> list[tuple[float, float, float, float]]:
    """Barycentric points and weights (sum 1/2, area of the unit triangle), Duffy-mapped."""
    xs, ws = gauss_legendre(n)
    out: list[tuple[float, float, float, float]] = []
    for xi, wi in zip(xs, ws):
        u = (xi + 1) / 2
        for xj, wj in zip(xs, ws):
            t = (xj + 1) / 2
            out.append((1 - u, u * (1 - t), u * t, wi * wj * u / 4))
    return out


Tri = tuple[Vec, Vec, Vec]


def split(tri: Tri, depth: int) -> list[Tri]:
    if depth == 0:
        return [tri]
    a, b, c = tri

    def mid(p: Vec, q: Vec) -> Vec:
        return ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2)

    ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
    out: list[Tri] = []
    for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)):
        out += split(t, depth - 1)
    return out


Face = tuple[Vec, float, list[tuple[Vec, float]]]


def build(n: int, depth: int) -> list[Face]:
    """Quadrature nodes per facet, in units of alpha."""
    rule = triangle_rule(n)
    faces: list[Face] = []
    for f in FACETS:
        p: list[Vec] = [tuple(c / ALPHA for c in VERTICES[i - 1]) for i in f]  # type: ignore[misc]
        nn = cross(sub(p[1], p[0]), sub(p[2], p[0]))
        length = math.sqrt(dot(nn, nn))
        nhat: Vec = (nn[0] / length, nn[1] / length, nn[2] / length)
        nodes: list[tuple[Vec, float]] = []
        for k in range(1, len(p) - 1):
            for a, b, c in split((p[0], p[k], p[k + 1]), depth):
                cr = cross(sub(b, a), sub(c, a))
                twice_area = math.sqrt(dot(cr, cr))
                for la, lb, lc, w in rule:
                    q: Vec = (la * a[0] + lb * b[0] + lc * c[0], la * a[1] + lb * b[1] + lc * c[1],
                              la * a[2] + lb * b[2] + lc * c[2])
                    nodes.append((q, w * twice_area))
        faces.append((nhat, dot(nhat, p[0]), nodes))
    return faces


def fields(faces: list[Face], p: Vec) -> tuple[float, Vec, Vec]:
    """Uniform potential V0, its gradient, and W = int (R'-P)/r dV, for unit density."""
    v0 = 0.0
    g = [0.0, 0.0, 0.0]
    w = [0.0, 0.0, 0.0]
    for nhat, h0, nodes in faces:
        h = h0 - dot(nhat, p)
        s_inv = math.fsum(wt / math.dist(q, p) for q, wt in nodes)
        s_r = math.fsum(wt * math.dist(q, p) for q, wt in nodes)
        v0 += 0.5 * h * s_inv
        for j in range(3):
            g[j] -= nhat[j] * s_inv
            w[j] += nhat[j] * s_r
    return v0, (g[0], g[1], g[2]), (w[0], w[1], w[2])


def linear_potential(faces: list[Face], p: Vec) -> float:
    v0, _, w = fields(faces, p)
    return (DENSITY_A + dot(DENSITY_B, p)) * v0 + dot(DENSITY_B, w)


# Holstein 1999 Table 2 (four of its 23 rows): nu -> g_z ratio at (d,d,0), (-d,d,0), (-d,-d,0), (d,-d,0).
H99_TABLE2 = {
    8.2: (0.143850e-1, 0.138744e-1, 0.127866e-1, 0.128775e-1),
    5.0: (0.951840e-3, 0.942820e-3, 0.911163e-3, 0.915638e-3),
    3.0: (0.999136e-5, 0.997505e-5, 0.989745e-5, 0.991144e-5),
    2.0: (0.343509e-7, 0.343429e-7, 0.343019e-7, 0.343097e-7),
}
# Holstein 2003 Table 2 (about the origin) and Table 3 (about the centroid): V/alpha^2 on a grid of
# step 0.001 alpha; key (sx, sy, sz) in {-1, 0, 1}. Read from the text layer; Table 2's last block
# prints "V0-+" where the grid needs "V+-+" (placed accordingly).
H03_T2 = {
    (-1, 1, 1): 1.0633719560, (-1, 0, 1): 1.0632234322, (-1, -1, 1): 1.0630744556,
    (-1, 1, 0): 1.0642461505, (-1, 0, 0): 1.0640973619, (-1, -1, 0): 1.0639481197,
    (-1, 1, -1): 1.0651215680, (-1, 0, -1): 1.0649725140, (-1, -1, -1): 1.0648230058,
    (0, 1, 1): 1.0634028475, (0, 0, 1): 1.0632543065, (0, -1, 1): 1.0631053127,
    (0, 1, 0): 1.0642771034, (0, 0, 0): 1.0641282976, (0, -1, 0): 1.0639790382,
    (0, 1, -1): 1.0651525825, (0, 0, -1): 1.0650035112, (0, -1, -1): 1.0648539858,
    (1, 1, 1): 1.0634329712, (1, 0, 1): 1.0632844133, (1, -1, 1): 1.0631354025,
    (1, 1, 0): 1.0643072871, (1, 0, 0): 1.0641584642, (1, -1, 0): 1.0640091879,
    (1, 1, -1): 1.0651828262, (1, 0, -1): 1.0650337379, (1, -1, -1): 1.0648841954,
}
H03_T3 = {
    (-1, 1, 1): 2.0038089840, (-1, 0, 1): 2.0035135186, (-1, -1, 1): 2.0032171010,
    (-1, 1, 0): 2.0039899751, (-1, 0, 0): 2.0036946304, (-1, -1, 0): 2.0033983335,
    (-1, 1, -1): 2.0041613557, (-1, 0, -1): 2.0038661344, (-1, -1, -1): 2.0035699607,
    (0, 1, 1): 2.0039004014, (0, 0, 1): 2.0036049075, (0, -1, 1): 2.0033084615,
    (0, 1, 0): 2.0040813928, (0, 0, 0): 2.0037860197, (0, -1, 0): 2.0034896944,
    (0, 1, -1): 2.0042527729, (0, 0, -1): 2.0039575231, (0, -1, -1): 2.0036613210,
    (1, 1, 1): 2.0039898125, (1, 0, 1): 2.0036942904, (1, -1, 1): 2.0033978162,
    (1, 1, 0): 2.0041708051, (1, 0, 0): 2.0038754038, (1, -1, 0): 2.0035790503,
    (1, 1, -1): 2.0043421853, (1, 0, -1): 2.0040469073, (1, -1, -1): 2.0037506771,
}
CENTROID: Vec = (40 / 2112, 250 / 2112, -1541 / 2112)


def main() -> None:
    check_geometry()
    for n, depth in ((12, 1), (16, 2)):
        faces = build(n, depth)
        print(f"\n-- quadrature: {n}x{n} Gauss-Legendre per triangle, {4**depth} sub-triangles each")
        g0 = fields(faces, (0.0, 0.0, 0.0))[1][2]
        eps = 2.0**-23  # Holstein 1999: single precision, gamma = (100 eps)^(1/nu), d = alpha/(gamma sqrt 2)
        worst = 0.0
        for nu, paper in H99_TABLE2.items():
            d = 1 / ((100 * eps) ** (1 / nu) * math.sqrt(2))
            ours = [fields(faces, (sx * d, sy * d, 0.0))[1][2] / g0 for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
            rel = [abs(o - q) / q for o, q in zip(ours, paper)]
            worst = max(worst, *rel)
            print(f"H99 T2 nu={nu}: " + "  ".join(f"{o:.6e}" for o in ours) + f"   max rel diff {max(rel):.1e}")
        print(f"H99 Table 2: worst relative difference {worst:.1e} (6 printed figures: half a unit in the"
              " last place is up to 5e-6 relative)")
        for name, table, centre in (("H03 Table 2", H03_T2, (0.0, 0.0, 0.0)), ("H03 Table 3", H03_T3, CENTROID)):
            diffs = [abs(linear_potential(faces, (centre[0] + 1e-3 * i, centre[1] + 1e-3 * j, centre[2] + 1e-3 * k)) - v)
                     for (i, j, k), v in table.items()]
            print(f"{name}: 27 potentials, max |ours - paper| = {max(diffs):.1e} (10 printed figures: 5e-11)")


if __name__ == "__main__":
    main()
