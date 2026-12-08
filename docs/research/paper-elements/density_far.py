"""Polynomial density on a tetrahedron: the closed form's far-field instability and a stable far field
(paper-elements, D1–D5; criteria.md).

Potential U(P) = ∫ ρ(x)/|x − P| dV (positive; the engine's V is −U), ρ(x) = c0 + b·x + ½ xᵀHx.

Closed form (P-centred split, the engine's own for linear density, after Holstein 2003): with r⃗ = x − P,
ρ = ρ_P + g·r⃗ + ½ r⃗ᵀH r⃗ (ρ_P = ρ(P), g = ∇ρ(P)),
    U = ρ_P I + g·W + ½ H:Q,   I = ∫ 1/r,  W = ∫ r⃗/r,  Q = ∫ r⃗r⃗ᵀ/r,
and by the divergence theorem on the faces f (outward normal n_f, h_f = n_f·r⃗ on the plane) and edges e:
    I = ½ Σ_f h_f F_f,  W = Σ_f n_f G_f,  Q_ij = Σ_f n_fj [h_f n_fi G_f + ⅓ Σ_e n_ei K_e] − δ_ij ¼ Σ_f h_f G_f,
    F_f = ∫_f 1/r = Σ_e (n_e·r⃗_a) L_e − |h_f| Ω_f,   G_f = ∫_f r = ⅓ [Σ_e (n_e·r⃗_a) J_e + h_f² F_f],
    L_e = ∫_e 1/r, J_e = ∫_e r, K_e = ∫_e r³   (edge integrals along the edge's line, r² = t² + r₀²).
(Identities: ∇·(r⃗/r) = 2/r, ∇r = r⃗/r, ∂_j(r_i r) = δ_ij r + r_i r_j/r, ∇·(r⃗ r) = 4r; in the plane
∇_ξ·(ξ r) = 3r − h²/r and ∇_ξ r³ = 3 r ξ.)

Stable far field: U ≈ Σ_{n≤L} R^{-(n+1)} ∫ ρ |d|ⁿ P_n(d̂·û) dV, d = x − c, û = (P − c)/R, the integral by an exact
positive-weight Gauss–Jacobi rule on the tetrahedron (degree of exactness ≥ L + deg ρ), |d|ⁿ P_n by its
three-term recurrence at each node.
"""
import json
import math
import os
import subprocess
import sys

import mpmath as mp
import numpy as np
from scipy.special import roots_jacobi

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = 2.0**-53

# ---- the body ----------------------------------------------------------------------------------

# a scalene tetrahedron off the origin (so the density's origin is not near it)
VERTS = [(0.30, -0.20, 0.50), (1.25, -0.05, 0.62), (0.45, 0.80, 0.55), (0.62, 0.15, 1.38)]
C0 = 1.0
B = (0.5, -0.3, 0.2)
H = ((0.4, 0.1, 0.0), (0.1, -0.2, 0.05), (0.0, 0.05, 0.3))
FACES = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]  # outward for positive orientation


def oriented(verts):
    v = [list(x) for x in verts]
    d = [[v[i][k] - v[0][k] for k in range(3)] for i in (1, 2, 3)]
    det = d[0][0] * (d[1][1] * d[2][2] - d[1][2] * d[2][1]) - d[0][1] * (d[1][0] * d[2][2] - d[1][2] * d[2][0]) + d[0][2] * (d[1][0] * d[2][1] - d[1][1] * d[2][0])
    if det < 0:
        v[1], v[2] = v[2], v[1]
    return v


VERTS = [tuple(x) for x in oriented(VERTS)]


def rho_of(x, c0=C0, b=B, h=H, zero=0.0):
    q = sum(h[i][j] * x[i] * x[j] for i in range(3) for j in range(3)) * 0.5
    return c0 + sum(b[i] * x[i] for i in range(3)) + q


# ---- closed form in generic arithmetic ------------------------------------------------------------


class Arith:
    """`M` supplies sqrt, atanh, log, atan2; numbers are float or mpf; zero/one the literals."""

    def __init__(self, kind):
        if kind == "float":
            self.sqrt, self.atanh, self.log, self.atan2 = math.sqrt, math.atanh, math.log, math.atan2
            self.num = float
        else:
            self.sqrt, self.atanh, self.log, self.atan2 = mp.sqrt, mp.atanh, mp.log, mp.atan2
            self.num = mp.mpf


def vsub(a, b):
    return [x - y for x, y in zip(a, b)]


def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vcross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def closed_form(A, verts, P, variant, order, c0=C0, b=B, h=H):
    """U at P. variant: 'textbook' (ln of t+r, r₀² = r² − t², triple-product Ω) or 'line' (artanh, cross-product
    r₀², positive-part J_e, h·2A numerator: the engine's choices). order: 1 (linear: H ignored) or 2."""
    n = A.num
    V = [[n(x) for x in v] for v in verts]
    P = [n(x) for x in P]
    c0, b = n(c0), [n(x) for x in b]
    h_mat = [[n(x) for x in row] for row in h]
    r = [vsub(v, P) for v in V]
    norm = lambda a: A.sqrt(vdot(a, a))
    rho_p = c0 + vdot(b, P) + (sum(h_mat[i][j] * P[i] * P[j] for i in range(3) for j in range(3)) * n(0.5) if order == 2 else n(0))
    grad = [b[i] + (sum(h_mat[i][j] * P[j] for j in range(3)) if order == 2 else n(0)) for i in range(3)]
    I = n(0)
    W = [n(0)] * 3
    Q = [[n(0)] * 3 for _ in range(3)]
    trace_term = n(0)
    for f in FACES:
        pa, pb, pc = (r[i] for i in f)
        nf = vcross(vsub(pb, pa), vsub(pc, pa))
        twice_area = norm(nf)
        nf = [x / twice_area for x in nf]
        hf = vdot(nf, pa)
        S = n(0)
        Jsum = n(0)
        Ksum = [n(0)] * 3
        corners = [pa, pb, pc]
        for k in range(3):
            ra, rb = corners[k], corners[(k + 1) % 3]
            e = vsub(rb, ra)
            ell = norm(e)
            ehat = [x / ell for x in e]
            ne = vcross(ehat, nf)  # outward in the plane for anticlockwise corners
            a, bb = norm(ra), norm(rb)
            ta, tb = vdot(ra, ehat), vdot(rb, ehat)
            if variant == "textbook":
                r0sq = vdot(ra, ra) - ta * ta
                Le = A.log((tb + bb) / (ta + a))
                Je = (tb * bb - ta * a + r0sq * Le) / 2
            else:
                cr = vcross(ra, ehat)
                r0sq = vdot(cr, cr)
                Le = 2 * A.atanh(ell / (a + bb))
                Je = ((ell / 2) * ((a + bb) + (ta + tb) ** 2 / (a + bb)) + r0sq * Le) / 2
            Ke = (tb * bb**3 - ta * a**3) / 4 + n(3) / 4 * r0sq * Je
            nr = vdot(ne, ra)
            S += nr * Le
            Jsum += nr * Je
            for i in range(3):
                Ksum[i] += ne[i] * Ke
        p0, p1, p2 = pa, pb, pc
        l0, l1, l2 = norm(p0), norm(p1), norm(p2)
        den = l0 * l1 * l2 + l0 * vdot(p1, p2) + l1 * vdot(p2, p0) + l2 * vdot(p0, p1)
        num = vdot(p0, vcross(p1, p2)) if variant == "textbook" else hf * twice_area
        omega = abs(2 * A.atan2(num, den))
        Ff = S - abs(hf) * omega
        Gf = (Jsum + hf * hf * Ff) / 3
        I += hf * Ff / 2
        for i in range(3):
            W[i] += nf[i] * Gf
        trace_term += hf * Gf
        for i in range(3):
            for j in range(3):
                Q[i][j] += nf[j] * (hf * nf[i] * Gf + Ksum[i] / 3)
    for i in range(3):
        Q[i][i] -= trace_term / 4
    U = rho_p * I + vdot(grad, W)
    if order == 2:
        U += sum(h_mat[i][j] * Q[i][j] for i in range(3) for j in range(3)) / 2
    return U


# ---- the stable far field -------------------------------------------------------------------------


def tet_rule(verts, npts):
    """Gauss–Jacobi conical product rule on the tetrahedron: exact to degree 2·npts − 1, positive weights."""
    v = [np.array(x) for x in verts]
    e = [v[1] - v[0], v[2] - v[0], v[3] - v[0]]
    vol6 = abs(np.dot(e[0], np.cross(e[1], e[2])))
    xs = {}
    for alpha in (0, 1, 2):
        x, w = roots_jacobi(npts, alpha, 0)  # weight (1 − x)^alpha on [−1, 1]
        xs[alpha] = ((x + 1) / 2, w / 2 ** (alpha + 1))  # to [0, 1]
    (ua, wa), (va, wv), (wa_, ww) = xs[2], xs[1], xs[0]
    pts, wts = [], []
    for i in range(npts):
        for j in range(npts):
            for k in range(npts):
                u, vv, w = ua[i], va[j], wa_[k]
                a = u
                b_ = vv * (1 - u)
                c = w * (1 - u) * (1 - vv)
                pts.append(v[0] + a * e[0] + b_ * e[1] + c * e[2])
                wts.append(wa[i] * wv[j] * ww[k] * vol6)
    return np.array(pts), np.array(wts)


_RULES = {}


def series_potential(verts, P, order, deg_rho, c0=C0, b=B, h=H, moment_digits=None):
    """Σ_{n≤order} of the multipole series about the vertex centroid, exact moments (float64)."""
    npts = (order + deg_rho) // 2 + 2
    key = (npts,)
    if key not in _RULES:
        _RULES[key] = tet_rule(verts, npts)
    pts, wts = _RULES[key]
    c = np.mean(np.array(verts), axis=0)
    R = np.array(P) - c
    Rn = np.linalg.norm(R)
    u = R / Rn
    d = pts - c
    du = d @ u
    d2 = np.einsum("ij,ij->i", d, d)
    rho = c0 + pts @ np.array(b) + (0.5 * np.einsum("ij,jk,ik->i", pts, np.array(h), pts) if deg_rho == 2 else 0)
    w = wts * rho
    total = 0.0
    p_prev, p_cur = np.ones_like(du), du
    for n in range(0, order + 1):
        if n == 0:
            pn = p_prev
        elif n == 1:
            pn = p_cur
        else:
            pn = ((2 * n - 1) * du * p_cur - (n - 1) * d2 * p_prev) / n
            p_prev, p_cur = p_cur, pn
        moment = np.sum(w * pn)
        if moment_digits is not None:  # the control: a moment rounded to few digits
            moment = float(f"{moment:.{moment_digits}e}")
        total += moment / Rn ** (n + 1)
    return total


# ---- the experiment -----------------------------------------------------------------------------------


def directions(k):
    out = []
    golden = math.pi * (3 - math.sqrt(5))
    for i in range(k):
        z = 1 - (i + 0.5) * 2 / k
        r = math.sqrt(1 - z * z)
        out.append((r * math.cos(golden * i), r * math.sin(golden * i), z))
    return out


def body_scale():
    c = np.mean(np.array(VERTS), axis=0)
    return c, max(np.linalg.norm(np.array(v) - c) for v in VERTS)


def sweep(ratios, ndir=12, ref_dps=140):
    c, s = body_scale()
    mp.mp.dps = ref_dps
    Af, Am = Arith("float"), Arith("mp")
    rows = []
    for ratio in ratios:
        for di, d in enumerate(directions(ndir)):
            P = tuple(float(c[k] + ratio * s * d[k]) for k in range(3))
            row = {"ratio": ratio, "dir": di}
            for order in (1, 2):
                ref = closed_form(Am, VERTS, P, "line", order)
                refv = float(ref)
                row[f"ref{order}"] = refv
                for variant in ("textbook", "line"):
                    try:
                        got = closed_form(Af, VERTS, P, variant, order)
                        row[f"{variant}{order}"] = float(abs((mp.mpf(got) - ref) / ref))
                    except (ValueError, ZeroDivisionError):
                        row[f"{variant}{order}"] = float("nan")
                for L in (3, 6, 10, 14):
                    got = series_potential(VERTS, P, L, order)
                    row[f"series{L}_{order}"] = float(abs((mp.mpf(got) - ref) / ref))
            rows.append(row)
    return rows


if __name__ == "__main__":
    ratios = [1.1, 1.3, 1.5] + [10 ** (k / 4) for k in range(1, 25)]  # 1.1 … 1e6
    rows = sweep(ratios)
    json.dump(rows, open(os.path.join(HERE, "data/density.json"), "w"), indent=1)
    print("rows", len(rows))
