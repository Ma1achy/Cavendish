"""40+ digit references for the rod and the polygon sheet (mpmath), `python3 -I`-safe: this file
imports only mpmath. Every function takes plain floats (read exactly: a float is a dyadic rational)
and returns mpf at the working precision.

Rod, unit line density, positive U: U = ln((s+L)/(s−L)), s = r₁+r₂ (Werner & Scheeres 1997 eq. 7).
Sheet, unit surface density: U = ∫ dS/r, by a *different* reduction from the engine's (eq. 8): the
polygon is fanned from the foot Q of the point, each fan triangle's integral over the angle is
cross(a,b) ∫₀¹ dt / (√(|x(t)|²+h²) + |h|), x(t) = a + t(b−a): smooth, no cancellation, no solid angle.
"""
import mpmath as mp

mp.mp.dps = 80


def vec(p):
    return [mp.mpf(x) for x in p]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def norm(a):
    return mp.sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    return [x / n for x in a]


# ---- rod -------------------------------------------------------------------------------------


def rod_U(a, b, p):
    a, b, p = vec(a), vec(b), vec(p)
    r1, r2, L = norm(sub(p, a)), norm(sub(p, b)), norm(sub(b, a))
    den = r1 + r2 - L
    if den == 0:
        return mp.inf
    return mp.log((r1 + r2 + L) / den)


def rod_g_T(a, b, p):
    """g = ∇U and the Hessian T of the rod at p, closed form at working precision; (None, None)
    on the rod. Checked against mp.diff of rod_U in `selftest()`."""
    a, b, p = vec(a), vec(b), vec(p)
    r1v, r2v = sub(p, a), sub(p, b)
    r1, r2, L = norm(r1v), norm(r2v), norm(sub(b, a))
    s = r1 + r2
    D = (s - L) * (s + L)
    if D == 0:
        return None, None
    e1 = [x / r1 for x in r1v]
    e2 = [x / r2 for x in r2v]
    w = [x + y for x, y in zip(e1, e2)]
    g = [-2 * L / D * x for x in w]
    T = [[0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            d = 1 if i == j else 0
            T[i][j] = 4 * L * s / D**2 * w[i] * w[j] - 2 * L / D * ((d - e1[i] * e1[j]) / r1 + (d - e2[i] * e2[j]) / r2)
    return g, T


# ---- sheet -----------------------------------------------------------------------------------


def _plane(verts):
    v = [vec(x) for x in verts]
    raw = [mp.mpf(0)] * 3
    for i in range(len(v)):
        c = cross(v[i], v[(i + 1) % len(v)])
        raw = [x + y for x, y in zip(raw, c)]
    return v, unit(raw)


def sheet_U(verts, p):
    """∫ dS/r over the polygon: the fan-from-the-foot reduction. Finite everywhere, on the sheet,
    its edges and its corners included."""
    v, n = _plane(verts)
    p = vec(p)
    h = dot(n, sub(v[0], p))
    q = [x + h * y for x, y in zip(p, n)]  # the foot: p + h n lies in the plane
    ex = unit(sub(v[0], q)) if norm(sub(v[0], q)) > 0 else unit(sub(v[1], v[0]))
    ey = cross(n, ex)
    pts = []
    for x in v:
        d = sub(x, q)
        pts.append((dot(d, ex), dot(d, ey)))
    total = mp.mpf(0)
    ah = abs(h)
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        cr = a[0] * b[1] - a[1] * b[0]
        if cr == 0:
            continue
        dx, dy = b[0] - a[0], b[1] - a[1]
        ell2 = dx * dx + dy * dy
        tstar = -(a[0] * dx + a[1] * dy) / ell2
        dist2 = (cr * cr) / ell2  # squared distance from the foot to the edge's line, plus h² below
        dd = mp.sqrt(dist2 + h * h) / mp.sqrt(ell2)
        cuts = {mp.mpf(0), mp.mpf(1)}
        if 0 < tstar < 1:
            cuts.add(tstar)
        for k in range(-8, 9):
            t = tstar + dd * mp.mpf(10) ** (k / 2)
            if 0 < t < 1:
                cuts.add(t)
            t = tstar - dd * mp.mpf(10) ** (k / 2)
            if 0 < t < 1:
                cuts.add(t)

        def f(t):
            x, y = a[0] + t * dx, a[1] + t * dy
            return 1 / (mp.sqrt(x * x + y * y + h * h) + ah)

        total += cr * mp.quad(f, sorted(cuts))
    return total


def sheet_g(verts, p, on_plane=0.0):
    """g = ∇_p U, closed form (Werner & Scheeres 1997 eq. 8's gradient) at working precision:
    `|Ω| sgn · n − Σ_e n_e L_e` with n the plane's normal; None on an edge line. At h = 0 the
    normal part is the mean of the two one-sided limits, 0, for |h| ≤ on_plane (the engine's rule:
    8 ε (|p| + size))."""
    v, n = _plane(verts)
    p = vec(p)
    m = len(v)
    h = dot(n, sub(v[0], p))
    g = [mp.mpf(0)] * 3
    for i in range(m):
        a, b = v[i], v[(i + 1) % m]
        e = sub(b, a)
        ell = norm(e)
        ne = unit(cross(e, n))
        ra, rb = sub(a, p), sub(b, p)
        s = norm(ra) + norm(rb)
        if s == ell:
            return None
        Le = 2 * mp.atanh(ell / s)
        g = [x - y * Le for x, y in zip(g, ne)]
    omega = mp.mpf(0)
    r0 = sub(v[0], p)
    for k in range(1, m - 1):
        ra, rb = sub(v[k], p), sub(v[k + 1], p)
        l0, la, lb = norm(r0), norm(ra), norm(rb)
        num = dot(r0, cross(ra, rb))
        den = l0 * la * lb + l0 * dot(ra, rb) + la * dot(rb, r0) + lb * dot(r0, ra)
        omega += 2 * mp.atan2(num, den)
    # omega is the signed solid angle of the polygon seen from p (positive when n points from p
    # toward the sheet's back, i.e. h > 0); the field points toward the sheet: −sgn(h)|Ω| n... fixed
    # against mp.diff in selftest().
    ah = abs(omega)
    sg = 0 if abs(h) <= on_plane else (1 if h > 0 else -1)
    g = [x + sg * ah * y for x, y in zip(g, n)]
    return g


def selftest():
    """The reductions agree: rod g and T against mp.diff of U; sheet g against mp.diff of the
    fan-from-the-foot U; the two sheet U's' (closed vs fan) not compared here (different code path:
    see density_far.py's D1 for the volume analogue)."""
    a, b = (0.1, 0.2, 0.3), (0.7, -0.4, 0.9)
    p = (0.31, 0.77, -0.45)
    g, T = rod_g_T(a, b, p)
    f = lambda x, y, z: rod_U(a, b, (x, y, z)) if False else _rod_U_mp(a, b, (x, y, z))
    gd = [mp.diff(f, [mp.mpf(q) for q in p], tuple(1 if k == i else 0 for k in range(3))) for i in range(3)]
    Td = [[mp.diff(f, [mp.mpf(q) for q in p], tuple((i == k) + (j == k) for k in range(3))) for j in range(3)] for i in range(3)]
    eg = max(abs(x - y) for x, y in zip(g, gd)) / norm(g)
    eT = max(abs(T[i][j] - Td[i][j]) for i in range(3) for j in range(3)) / max(abs(T[i][j]) for i in range(3) for j in range(3))
    out = {"rod_g": eg, "rod_T": eT}
    sq = [(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)]
    for q in [(0.2, 0.3, 0.7), (0.2, 0.3, -0.7), (1.4, 0.2, 0.3), (0.2, 0.1, 0.0)]:
        gs = sheet_g(sq, q)
        h = mp.mpf("1e-25")
        gd = []
        for i in range(3):
            qp = [mp.mpf(x) for x in q]
            qm = list(qp)
            qp[i] += h
            qm[i] -= h
            if q[2] == 0 and i == 2:
                gd.append(mp.mpf(0))
                continue
            gd.append((_sheet_U_mp(sq, qp) - _sheet_U_mp(sq, qm)) / (2 * h))
        out[f"sheet_g{q}"] = max(abs(x - y) for x, y in zip(gs, gd)) / norm(gs)
    return out


def _rod_U_mp(a, b, p):
    a, b = vec(a), vec(b)
    r1, r2, L = norm(sub(p, a)), norm(sub(p, b)), norm(sub(b, a))
    return mp.log((r1 + r2 + L) / (r1 + r2 - L))


def _sheet_U_mp(verts, p):
    # sheet_U takes floats; here p is already mpf, so reuse the body through vec (mpf passes).
    return sheet_U(verts, p)


if __name__ == "__main__":
    for k, v in selftest().items():
        print(k, mp.nstr(v, 5))
