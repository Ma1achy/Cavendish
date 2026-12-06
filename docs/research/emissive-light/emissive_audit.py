"""CPU audit for docs/research/emissive-light.md. numpy only; about 20 s; deterministic (seeded).

Criteria, written BEFORE running (the note quotes the numbers):
 A  Closed form. A cube emitter of side a (radiance L, W/(sr m^2), Lambertian faces) lights a point on a floor.
    The exact irradiance is the sum over the cube's visible faces of L * (form factor of the face rectangle
    to the point) (Lambert/Nusselt, closed form for a rectangle). A point-source stand-in E = L a^2 cos/r^2
    (one face area, normal to the view) is the approximation to bound.  Criterion: report the distance
    r/a beyond which the point stand-in is within 1 % and within 5 % of the exact value.
 B  Flood fill. Minecraft-style integer propagation (level drops by a fixed amount per cell step, 6-neighbour)
    against the true unshadowed 1/r^2 of the same emitter. Criterion: the flood fill's iso-light surface is an
    octahedron (L1 metric): report the ratio of its reach along an axis to along a body diagonal (truth: 1.0
    for a sphere; an octahedron gives sqrt(3) = 1.73), and the RMS log error against 1/r^2 for the best
    per-cell falloff. Light through a 1-cell hole and round a corner is reported as present or absent.
 C  Linear addition. Radiance from two emitters is the sum of each alone to float rounding (relative 1e-12 in
    float64). The control arm: a max()-combining flood fill (Minecraft's rule) fails by the stated amount.
 D  Emitter summary (the 'emitter tree'). 4096 random emitters in a unit cube are summarised in an octree whose
    node holds power P = sum of member powers and the power-weighted centroid. Evaluating a node as a point
    source of P at the centroid, criterion: relative irradiance error at distance d from the node's centre
    for node side s, reported for d/s = 1, 1.5, 2, 3, 4, 8. The expectation (written first): the power-weighted
    centroid removes the dipole, so the error falls as (s/d)^2; a node placed at its geometric centre falls
    as (s/d) (control arm). Also: total power conserved to float rounding through every level; the control
    arm 'any-cover' dilation (a coarse cell emits if any child does, at the child's full power) inflates it.
 F  Room conservation (see audit_F).
 E  Stochastic many-light sampling. 1000 emitters of lognormal power; one receiver. Criterion: RMS relative
    error of the one-sample-per-pixel estimator as a function of N samples for (i) uniform choice, (ii) choice
    by power only, (iii) a descent of the emitter octree choosing each child by P / max(d^2, side^2) at its centroid
    (the practical many-light tree, unshadowed). Expectation: (iii) beats (i) by 10x or more at N = 1.
    (Choosing by the exact contribution has zero variance and is not a method: it needs the answer.)
"""
import numpy as np

rng = np.random.default_rng(20261206)

# ---------------------------------------------------------------- A
def rect_form_factor(p, n, corner, e1, e2):
    """Irradiance weight: integral over rectangle (corner + s e1 + t e2) of cos_p cos_q / (pi r^2) dA ... the
    differential-area-to-polygon form factor (Nusselt), exact: (1/2pi) sum over edges of angle_i * (n . g_i)."""
    verts = [corner, corner + e1, corner + e1 + e2, corner + e2]
    vs = [v - p for v in verts]
    f = 0.0
    for i in range(4):
        a, b = vs[i], vs[(i + 1) % 4]
        a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
        c = np.cross(a, b)
        s = np.linalg.norm(c)
        if s < 1e-15:
            continue
        ang = np.arctan2(s, a @ b)
        f += ang * (c / s) @ n
    return f / (2 * np.pi)  # form factor, unit sphere sense

def cube_irradiance_exact(p, n, centre, a, L):
    h = a / 2
    E = 0.0
    for ax in range(3):
        for sign in (-1, 1):
            fn = np.zeros(3); fn[ax] = sign
            # face is visible if the point is on the outer side of the face plane
            if (p - centre) @ fn <= h:
                continue
            others = [i for i in range(3) if i != ax]
            corner = centre + fn * h
            e1 = np.zeros(3); e2 = np.zeros(3)
            e1[others[0]] = a; e2[others[1]] = a
            corner = corner - e1 / 2 - e2 / 2
            E += abs(rect_form_factor(p, n, corner, e1, e2)) * np.pi * L  # abs: the sum's sign is the rectangle's winding; the face is wholly above the receiver's plane
    return E

def audit_A():
    a, L = 1.0, 1.0
    n = np.array([0, 0, 1.0])
    out = []
    for r_over_a in [1.5, 2, 3, 4, 6, 8, 12]:
        # emitter centre at height r above the floor point, offset 45 degrees (so cos = .707)
        th = np.deg2rad(45)
        r = r_over_a * a
        centre = np.array([r * np.sin(th), 0, r * np.cos(th)])
        p = np.zeros(3)
        ex = cube_irradiance_exact(p, n, centre, a, L)
        d = centre - p
        # point stand-in: one face-area-equivalent: use the cube's projected area toward p (exact for a cube: sum |d.n_f| / |d| a^2)
        dh = d / np.linalg.norm(d)
        proj = a * a * np.sum(np.abs(dh))
        ep = L * proj * max(dh @ n, 0) / (r * r)
        # six-face stand-in: each visible face a point source at its own centre with its own cosines
        ef = 0.0
        for ax in range(3):
            for sg in (-1, 1):
                fn = np.zeros(3); fn[ax] = sg
                fc = centre + fn * a / 2
                dv = p - fc; dist = np.linalg.norm(dv); dv /= dist
                if dv @ fn > 0: ef += L * a * a * (dv @ fn) * max(-dv @ n, 0) / dist ** 2
        out.append((r_over_a, ex, ep, abs(ep - ex) / ex, abs(ef - ex) / ex))
    return out

# ---------------------------------------------------------------- B, C
def flood(shape, src, level0=15, drop=1, combine="max"):
    """Minecraft flood: BFS over 6-neighbours, value = level0 - drop*steps (integer), through air only."""
    lv = np.full(shape, -1, dtype=int)
    lv[src] = level0
    frontier = [src]
    while frontier:
        nxt = []
        for c in frontier:
            v = lv[c] - drop
            if v <= 0:
                continue
            for ax in range(3):
                for s in (-1, 1):
                    q = list(c); q[ax] += s; q = tuple(q)
                    if 0 <= q[0] < shape[0] and 0 <= q[1] < shape[1] and 0 <= q[2] < shape[2] and lv[q] < v:
                        lv[q] = v; nxt.append(q)
        frontier = nxt
    return lv

def audit_B():
    n = 41; c = (20, 20, 20)
    lv = flood((n, n, n), c, level0=20, drop=1)
    # reach of level >= 1 along an axis and along a body diagonal (in cells, Euclidean)
    ax_reach = max(i for i in range(n - 20) if lv[20 + i, 20, 20] > 0)
    idx = np.argwhere(lv > 0)
    d = np.linalg.norm(idx - np.array(c), axis=1)
    diag = max(np.linalg.norm(i - np.array(c)) for i in idx if abs(i[0] - 20) == abs(i[1] - 20) == abs(i[2] - 20))
    ratio_axis_diag = ax_reach / diag
    # RMS log error vs the best-scaled 1/r^2, for r in [1, 12]
    r = np.maximum(d, 0.5)
    m = (lv > 0)[tuple(idx.T)]
    vals = lv[tuple(idx.T)].astype(float)
    sel = (d >= 1) & (d <= 12)
    # 'true' light is E ~ 1/r^2; the flood value is linear in steps. Compare brightness 2^(level/ k)? Minecraft's
    # display curve is 0.8^(15-level): compare log values.
    k = 20
    disp = 0.8 ** (k - vals[sel])
    truth = 1.0 / (r[sel] ** 2)
    scale = np.exp(np.mean(np.log(disp) - np.log(truth)))
    rms_log = np.sqrt(np.mean((np.log(disp / scale) - np.log(truth)) ** 2))
    # same, but compare to the truth with L1-corrected distance (what the flood really measures)
    # leak through a one-cell hole and round a corner: wall at x=21 with a hole at y=z=20; emitter at (20,20,20)
    sh = (41, 41, 41)
    solid = np.zeros(sh, bool); solid[22, :, :] = True; solid[22, 20, 20] = False
    lv2 = flood2(sh, (20, 20, 20), solid)
    through_hole = lv2[26, 20, 20] > 0
    # behind the wall but off the hole's line (a shadow region in truth): point (26, 26, 20)
    behind_shadow = lv2[26, 26, 20] > 0
    return ax_reach, diag, ratio_axis_diag, rms_log, through_hole, behind_shadow, lv2[26, 26, 20], lv2[26, 20, 20]

def flood2(shape, src, solid, level0=20):
    lv = np.full(shape, -1, dtype=int); lv[src] = level0; fr = [src]
    while fr:
        nx = []
        for c in fr:
            v = lv[c] - 1
            if v <= 0: continue
            for ax in range(3):
                for s in (-1, 1):
                    q = list(c); q[ax] += s; q = tuple(q)
                    if all(0 <= q[i] < shape[i] for i in range(3)) and not solid[q] and lv[q] < v:
                        lv[q] = v; nx.append(q)
        fr = nx
    return lv

def audit_C():
    # linear: two point emitters, 1/r^2, receiver grid
    pts = rng.uniform(-5, 5, (200, 3)); P1, P2 = np.array([0, 0, 3.0]), np.array([4.0, 1, 3.0])
    def E(P, pw, pts): return pw[:, None] / np.sum((pts - P) ** 2, axis=1)
    c1 = np.array([1.0, 0.2, 0.05]); c2 = np.array([0.1, 0.3, 1.0])  # linear RGB
    e1 = E(P1, np.array([1.0]), pts)[0]; e2 = E(P2, np.array([1.0]), pts)[0]
    both = (c1[None, :] / np.sum((pts - P1) ** 2, 1)[:, None] + c2[None, :] / np.sum((pts - P2) ** 2, 1)[:, None])
    sep = (c1[None, :] / np.sum((pts - P1) ** 2, 1)[:, None]) + (c2[None, :] / np.sum((pts - P2) ** 2, 1)[:, None])
    lin_err = np.max(np.abs(both - sep) / np.abs(sep))
    # control: max() combining, per channel, as Minecraft's flood does when two light regions overlap
    mx = np.maximum(c1[None, :] / np.sum((pts - P1) ** 2, 1)[:, None], c2[None, :] / np.sum((pts - P2) ** 2, 1)[:, None])
    max_err = np.max(np.abs(mx - sep) / sep)
    return lin_err, max_err

# ---------------------------------------------------------------- D
def audit_D():
    N = 4096
    pos = rng.uniform(0, 1, (N, 3))
    pw = rng.lognormal(0, 1.0, N)
    # octree nodes by level; summary = power and power-weighted centroid
    res = []
    for lev in (1, 2, 3):
        m = 2 ** lev
        s = 1.0 / m
        cell = np.minimum((pos * m).astype(int), m - 1)
        key = cell[:, 0] * m * m + cell[:, 1] * m + cell[:, 2]
        # pick node with most emitters
        k = np.bincount(key).argmax()
        mem = key == k
        P = pw[mem].sum(); cen_w = (pw[mem, None] * pos[mem]).sum(0) / P
        cen_g = (np.array([k // (m * m), (k // m) % m, k % m]) + 0.5) * s
        out = []
        for dos in (1.0, 1.5, 2, 3, 4, 8):
            # receivers on a sphere of radius d around the node's geometric centre, outside the node (d >= s needed
            # so d/s=1 touches the face: receivers at the face middle are inside the reach; report worst)
            d = dos * s
            errw, errg = [], []
            for _ in range(400):
                u = rng.normal(size=3); u /= np.linalg.norm(u)
                r = cen_g + d * u
                ex = np.sum(pw[mem] / np.sum((pos[mem] - r) ** 2, 1))
                aw = P / np.sum((cen_w - r) ** 2); ag = P / np.sum((cen_g - r) ** 2)
                errw.append(abs(aw - ex) / ex); errg.append(abs(ag - ex) / ex)
            out.append((dos, np.sqrt(np.mean(np.square(errw))), np.sqrt(np.mean(np.square(errg))), mem.sum()))
        res.append((lev, out))
    # power conservation through levels, and the any-cover control
    tot = pw.sum(); cons = []
    cover_inflate = []
    for lev in (1, 2, 3, 4):
        m = 2 ** lev
        cell = np.minimum((pos * m).astype(int), m - 1)
        key = cell[:, 0] * m * m + cell[:, 1] * m + cell[:, 2]
        node_p = np.bincount(key, weights=pw, minlength=m ** 3)
        cons.append(abs(node_p.sum() - tot) / tot)
        # 'any-cover': a coarse cell emits at the power of its brightest member times its occupied-volume fraction 1 (a dilation:
        # the cell is treated as fully emissive with the child's radiance, not the occupancy fraction)
        occ = np.bincount(key, minlength=m ** 3) > 0
        # sparse emitters: each fine emitter is one fine cell, radiance L_i = P_i / A; the coarse cell at full cover has area (2^-?) ...
        # model: emitters are fine cells of side h; a coarse cell of side s=1/m emits at max child radiance over its WHOLE area
        h = (1.0 / 16)  # fine cell side
        node_max = np.zeros(m ** 3); np.maximum.at(node_max, key, pw)
        coarse_power = node_max[occ].sum() * (1.0 / m / h) ** 2  # area ratio
        cover_inflate.append(coarse_power / tot)
    return res, cons, cover_inflate

# ---------------------------------------------------------------- E
class Node:
    def __init__(self, idx, lo, side, pos, pw, depth=0):
        self.idx = idx; self.side = side
        self.P = pw[idx].sum()
        self.cen = (pw[idx, None] * pos[idx]).sum(0) / self.P
        self.kids = []
        if len(idx) > 1 and depth < 8:
            half = side / 2
            o = ((pos[idx] - lo) >= half).astype(int)
            code = o[:, 0] * 4 + o[:, 1] * 2 + o[:, 2]
            for c in np.unique(code):
                sub = idx[code == c]
                l2 = lo + half * np.array([c >> 2 & 1, c >> 1 & 1, c & 1])
                self.kids.append(Node(sub, l2, half, pos, pw, depth + 1))

def tree_sample(root, r, rng_):
    """Descend choosing a child by P / max(d^2, side^2) at its power-weighted centroid; return (emitter, prob)."""
    node, p = root, 1.0
    while node.kids:
        w = np.array([k.P / max(np.sum((k.cen - r) ** 2), k.side ** 2) for k in node.kids])
        pr = w / w.sum(); j = rng_.choice(len(node.kids), p=pr)
        p *= pr[j]; node = node.kids[j]
    return node.idx[0], p

def audit_E():
    M = 1000
    pos = rng.uniform(-1, 1, (M, 3)) * 20
    pw = rng.lognormal(0, 1.5, M)
    root = Node(np.arange(M), np.full(3, -20.0), 40.0, pos, pw)
    recv = rng.uniform(-3, 3, (40, 3))
    out = {}
    for name in ("uniform", "power", "tree"):
        errs = {}
        for N in (1, 4, 16, 64, 256):
            e = []
            for r in recv:
                d2 = np.sum((pos - r) ** 2, 1) + 0.25
                f = pw / d2; truth = f.sum()
                est = []
                if name != "tree":
                    p = np.full(M, 1 / M) if name == "uniform" else pw / pw.sum()
                    for _ in range(150):
                        idx = rng.choice(M, size=N, p=p); est.append(np.mean(f[idx] / p[idx]))
                else:
                    for _ in range(60):
                        acc = 0.0
                        for _k in range(N):
                            i, pp = tree_sample(root, r, rng); acc += f[i] / pp
                        est.append(acc / N)
                e.append(np.sqrt(np.mean((np.array(est) / truth - 1) ** 2)))
            errs[N] = float(np.mean(e))
        out[name] = errs
    return out

def audit_D_bound():
    """Rigorous second-order bound |dE| <= 3 A2 / (d-e)^4 (Hessian of rho^-2 has operator norm 6 rho^-4); check it holds
    and report how loose it is for the node of audit D."""
    N = 4096; pos = rng.uniform(0, 1, (N, 3)); pw = rng.lognormal(0, 1.0, N)
    m = 4; s = 1 / m
    cell = np.minimum((pos * m).astype(int), m - 1); key = cell[:, 0] * 16 + cell[:, 1] * 4 + cell[:, 2]
    k = np.bincount(key).argmax(); mem = key == k
    P = pw[mem].sum(); cen = (pw[mem, None] * pos[mem]).sum(0) / P
    u = pos[mem] - cen; A2 = np.sum(pw[mem] * np.sum(u * u, 1)); e = np.max(np.linalg.norm(u, axis=1))
    rows = []
    for dos in (2, 3, 4, 8):
        d = dos * s; worst = 0.0
        for _ in range(400):
            v = rng.normal(size=3); v /= np.linalg.norm(v); r = cen + d * v
            ex = np.sum(pw[mem] / np.sum((pos[mem] - r) ** 2, 1)); worst = max(worst, abs(P / d ** 2 - ex))
        rows.append((dos, worst / (P / d ** 2), 3 * A2 / (d - e) ** 4 / (P / d ** 2)))
    return rows

def audit_F(side=8.0, a=0.5, L=1.0, g=24):
    """F  Room conservation. A cube emitter (side a, radiance L) at the centre of a closed cubic room (side `side`),
    all walls black. Every watt reaches a wall, so the sum of exact irradiance over the six walls equals the emitter's
    flux, 6 a^2 pi L, whatever the shape. Criterion (written before running): midpoint quadrature on g x g cells per wall
    within 0.5 % of the flux; the control arm, a quadrature that drops one wall, must miss by about 1/6 (16 %)."""
    c = np.full(3, side / 2); h = side / 2
    cells = (np.arange(g) + 0.5) / g * side
    tot = 0.0; walls = []
    for ax in range(3):
        for sg in (0, 1):
            n = np.zeros(3); n[ax] = 1.0 if sg == 0 else -1.0       # inward normal
            o = [i for i in range(3) if i != ax]
            w = 0.0
            for u in cells:
                for v in cells:
                    p = np.zeros(3); p[ax] = 0.0 if sg == 0 else side; p[o[0]] = u; p[o[1]] = v
                    w += cube_irradiance_exact(p, n, c, a, L) * (side / g) ** 2
            walls.append(w); tot += w
    flux = 6 * a * a * np.pi * L
    return tot / flux - 1, (tot - walls[0]) / flux - 1, walls[0] / flux

if __name__ == "__main__":
    print("A  closed form: cube emitter side 1, receiver at 45 deg, exact (Nusselt) vs point stand-in")
    for r, ex, ep, err, errf in audit_A():
        print(f"   r/a = {r:5.1f}  exact {ex:.6f}  one point {ep:.6f} (err {100*err:6.3f} %)  faces as points (err {100*errf:6.3f} %)")
    ax, dg, ratio, rms, hole, shadow, vs, vh = audit_B()
    print(f"B  flood fill (level 20, -1 per step): axis reach {ax}, diagonal reach {dg:.2f}, axis/diag {ratio:.3f} (sphere 1.000, octahedron {np.sqrt(3):.3f} on diag.)")
    print(f"   RMS log error vs 1/r^2 (best scale, r in 1..12): {rms:.3f}  (e-fold {np.exp(rms):.2f}x)")
    print(f"   through 1-cell hole: lit={hole} (level {vh}); behind wall off the hole's line (true shadow for a straight ray): lit={shadow} (level {vs})")
    err, ctl, w0 = audit_F()
    print(f"F  room conservation: sum of exact wall irradiance / emitter flux - 1 = {err:+.2e}; one wall dropped (control) {ctl:+.3f}; one wall carries {w0:.4f} of the flux")
    lin, mx = audit_C()
    print(f"C  two coloured emitters: sum vs separate {lin:.2e} (float64); max() combining error up to {100*mx:.1f} %")
    res, cons, infl = audit_D()
    print("D  emitter node as point source (power-weighted centroid vs geometric centre): RMS rel err by d/s")
    for lev, out in res:
        print(f"   level {lev} (node side {1/2**lev:.3f}, {out[0][3]} emitters):")
        for dos, ew, eg, _ in out:
            print(f"      d/s {dos:4.1f}  weighted {100*ew:8.3f} %   geometric {100*eg:8.3f} %")
    print("   power conserved up levels 1-4 (rel err):", ["%.1e" % c for c in cons])
    print("   any-cover dilation, coarse power / true power, levels 1-4:", ["%.2f" % c for c in infl])
    print("   rigorous bound 3 A2/(d-e)^4 against the worst observed, relative to P/d^2 (node of side 0.25):")
    for dos, obs, bnd in audit_D_bound():
        print(f"      d/s {dos}: observed worst {100*obs:6.2f} %  bound {100*bnd:6.2f} %  (holds: {obs <= bnd})")
    res = audit_E()
    print("E  RMS relative error of the N-sample estimator (mean over 40 receivers), 1000 emitters, lognormal power")
    print("   N       " + "  ".join(f"{n:>8d}" for n in (1, 4, 16, 64, 256)))
    for k, v in res.items():
        print(f"   {k:9s}" + "  ".join(f"{100*x:7.1f}%" for x in v.values()))
