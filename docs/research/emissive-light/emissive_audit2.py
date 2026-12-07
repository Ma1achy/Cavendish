"""Second CPU audit for docs/research/emissive-light.md (review of 6 Dec 2026). numpy only; seeded; about 60 s.

Criteria, written BEFORE running:
 A2 Direction sweep of the evaluator the note proposes inside the node-cut distance. Exact: Nusselt sum. Stand-ins: the
    visible faces as 1, 2x2 and 3x3 point sources each. Emitter directions swept over the receiver's hemisphere where the
    cube lies wholly above the receiver's plane. Error reported two ways: relative to the exact value, and relative to the
    emitter's normal-incidence irradiance L*A_proj/r^2 at that distance (what the eye sees; grazing light is dark).
    Criterion: report, per r/a, the WORST error over directions; the switch distance from exact to the stand-in is the least
    r/a at which the worst error (second way) is below 1 % (the light's budget), not the value at one angle.
 G  Cut size of the gate rule on a sparse scene: 300 lamps in a 400 m x 400 m x 10 m town, 200 receivers, gate
    3 A2/(d-e)^4 / (P/d^2) <= eps for eps = 5 % and 1 % (rigorous); and the fit rule 0.1 (s/d)^2 <= eps. Report mean and max
    nodes in the cut. Also the worst case of the fit: two equal emitters at opposite corners of a node.
    Criterion: if the rigorous gate's mean cut exceeds 64 nodes at eps = 5 %, the note must not quote 12.
 H2 Two repairs for H, criteria written after seeing H: (i) K stratified rays (one per K equal segments of the bar, jittered
    by the cell hash); (ii) adaptive: K = 4 stratified rays, and if they disagree split the node into its two halves and
    repeat, down to single emitters. Report RMS penumbra error and the mean rays per penumbra cell. Pass: error below 5 %.
 H  Visibility error from one dithered shadow ray per (cell, node). A bar of 16 emitters (4 m long, 3 m above a floor); a
    half-plane occluder at 1.5 m height casts a penumbra over the floor. Each floor cell (0.5 m) gets V in {0,1} from one ray to
    a hash-chosen emitter of the node (K rays: K hash-chosen emitters). Report RMS error of the node's contribution against
    the exact visible fraction, over cells in the penumbra, for the raw cell value and after a trilinear (2 x 2 in this 2-D
    slice) average, for K = 1, 2, 4, 8. Criterion: the note may call the volume 'noise-free' only if the averaged error at the
    chosen K is below 5 % of the node's contribution in the penumbra.
"""
import numpy as np
import emissive_audit as m

rng = np.random.default_rng(20261207)


def grid_faces(centre, a, k):
    """k x k point sources per face of a cube; yields (point, normal, area)."""
    out = []
    for ax in range(3):
        for sg in (-1, 1):
            fn = np.zeros(3); fn[ax] = sg
            o = [i for i in range(3) if i != ax]
            for i in range(k):
                for j in range(k):
                    p = centre + fn * a / 2
                    p = p.copy(); p[o[0]] += ((i + 0.5) / k - 0.5) * a; p[o[1]] += ((j + 0.5) / k - 0.5) * a
                    out.append((p, fn, a * a / (k * k)))
    return out


def standin(p, n, centre, a, L, k):
    E = 0.0
    for q, fn, A in grid_faces(centre, a, k):
        dv = p - q; r = np.linalg.norm(dv); dv /= r
        ce = dv @ fn; cr = -dv @ n
        if ce > 0 and cr > 0:
            E += L * A * ce * cr / r ** 2
    return E


def audit_A2():
    a, L = 1.0, 1.0
    n = np.array([0, 0, 1.0]); p = np.zeros(3)
    res = []
    for r_over_a in (3, 4, 6, 8, 12, 16):
        r = r_over_a * a
        worst = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
        cmin = 0.9 * a / r + 0.05  # cube wholly above the plane
        cnt = 0
        while cnt < 300:
            u = rng.normal(size=3); u /= np.linalg.norm(u)
            if u[2] < cmin: continue
            cnt += 1
            centre = r * u
            ex = m.cube_irradiance_exact(p, n, centre, a, L)
            ref = L * a * a * np.sum(np.abs(u)) / r ** 2 * u[2]  # same stand-in's normal-incidence-ish scale: A_proj cos / r^2
            for k in (1, 2, 3):
                if k == 1:
                    # six faces, one point each
                    es = standin(p, n, centre, a, L, 1)
                else:
                    es = standin(p, n, centre, a, L, k)
                e_rel = abs(es - ex) / ex
                e_abs = abs(es - ex) / (L * a * a / r ** 2)   # fraction of the normal-incidence irradiance at this distance
                worst[k][0] = max(worst[k][0], e_rel); worst[k][1] = max(worst[k][1], e_abs)
        res.append((r_over_a, worst))
    return res


class Nd:
    def __init__(self, idx, lo, side, pos, pw, depth=0):
        self.idx = idx; self.side = side
        self.P = pw[idx].sum(); self.cen = (pw[idx, None] * pos[idx]).sum(0) / self.P
        u = pos[idx] - self.cen
        self.A2 = np.sum(pw[idx] * np.sum(u * u, 1)); self.e = np.max(np.linalg.norm(u, axis=1)) if len(idx) else 0.0
        self.kids = []
        if len(idx) > 1 and depth < 12:
            half = side / 2
            o = ((pos[idx] - lo) >= half).astype(int); code = o[:, 0] * 4 + o[:, 1] * 2 + o[:, 2]
            for c in np.unique(code):
                self.kids.append(Nd(idx[code == c], lo + half * np.array([c >> 2 & 1, c >> 1 & 1, c & 1]), half, pos, pw, depth + 1))


def cut_size(node, r, eps, rule):
    d = np.linalg.norm(node.cen - r)
    if not node.kids: return 1
    if d > node.e:
        if rule == "gate":
            ok = 3 * node.A2 / (d - node.e) ** 4 / (node.P / d ** 2) <= eps
        else:
            ok = 0.1 * (node.side / d) ** 2 <= eps
        if ok: return 1
    return sum(cut_size(k, r, eps, rule) for k in node.kids)


def audit_G():
    M = 300
    pos = np.column_stack([rng.uniform(0, 400, M), rng.uniform(0, 400, M), rng.uniform(0, 10, M)])
    pw = rng.lognormal(0, 1.0, M)
    root = Nd(np.arange(M), np.array([0.0, 0.0, 0.0]), 400.0, pos, pw)
    recv = np.column_stack([rng.uniform(0, 400, 200), rng.uniform(0, 400, 200), rng.uniform(0, 3, 200)])
    out = []
    for rule in ("gate", "fit"):
        for eps in (0.05, 0.01):
            sizes = [cut_size(root, r, eps, rule) for r in recv]
            out.append((rule, eps, float(np.mean(sizes)), int(np.max(sizes))))
    # worst case of the fit: two equal emitters at opposite corners of a node (side s = 1), receiver at distance d from the centre
    worst = []
    for dos in (3, 4, 8):
        e_max = 0
        corners = np.array([[0.5, 0.5, 0.5], [-0.5, -0.5, -0.5]])
        for _ in range(2000):
            v = rng.normal(size=3); v /= np.linalg.norm(v); r = dos * v
            ex = sum(1 / np.sum((c - r) ** 2) for c in corners)
            ap = 2 / np.sum(r ** 2)
            e_max = max(e_max, abs(ap - ex) / ex)
        worst.append((dos, e_max, e_max / (0.1 / dos ** 2)))
    return out, worst


def audit_H():
    n_em = 16; xs = np.linspace(-2, 2, n_em)  # emitters along x at height 3
    H = 3.0; occ_h = 1.5
    def vis(xr, ex, occ_edge):
        # ray from receiver (xr, 0, 0) to emitter (ex, 0, H); occluder: half-plane at height occ_h covering x > occ_edge
        t = occ_h / H; xc = xr + (ex - xr) * t
        return 0.0 if xc > occ_edge else 1.0
    cells = np.arange(-6, 6.01, 0.5)
    occ_edge = 0.0
    rows = []
    for K in (1, 2, 4, 8):
        errs_raw, errs_avg = [], []
        for trial in range(200):
            est = np.zeros(len(cells)); ex_ = np.zeros(len(cells))
            for i, xr in enumerate(cells):
                w = 1 / ((xs - xr) ** 2 + H ** 2)  # emitter contribution (1/r^2, normal incidence) per emitter
                v_all = np.array([vis(xr, e, occ_edge) for e in xs])
                exact = np.sum(w * v_all) / np.sum(w)
                picks = rng.choice(n_em, size=K, replace=False)
                est[i] = np.mean(v_all[picks]); ex_[i] = exact
            inpen = (ex_ > 0.02) & (ex_ < 0.98)
            avg = 0.5 * (est[:-1] + est[1:]); avg_ex = 0.5 * (ex_[:-1] + ex_[1:])
            inpen2 = (avg_ex > 0.02) & (avg_ex < 0.98)
            if inpen.any(): errs_raw.append(np.sqrt(np.mean((est[inpen] - ex_[inpen]) ** 2)))
            if inpen2.any(): errs_avg.append(np.sqrt(np.mean((avg[inpen2] - avg_ex[inpen2]) ** 2)))
        rows.append((K, float(np.mean(errs_raw)), float(np.mean(errs_avg))))
    return rows


def audit_H2():
    n_em = 16; xs = np.linspace(-2, 2, n_em); H = 3.0; occ_h = 1.5
    def v(xr, e):
        t = occ_h / H; return 0.0 if xr + (e - xr) * t > 0.0 else 1.0
    cells = np.arange(-6, 6.01, 0.5)
    def adaptive(xr, lo, hi, w, K):
        idx = np.arange(lo, hi)
        if len(idx) <= K:
            return float(np.sum([w[i] * v(xr, xs[i]) for i in idx])), len(idx)
        seg = np.array_split(idx, K); picks = [s_[rng.integers(len(s_))] for s_ in seg]
        vals = [v(xr, xs[i]) for i in picks]
        if len(set(vals)) == 1:
            return vals[0] * float(np.sum(w[lo:hi])), K
        mid = (lo + hi) // 2
        a, ra = adaptive(xr, lo, mid, w, K); b, rb = adaptive(xr, mid, hi, w, K)
        return a + b, K + ra + rb
    rows = []
    for name, K in (("stratified K=2", 2), ("stratified K=4", 4), ("stratified K=8", 8), ("adaptive K=4", 4)):
        errs, rays = [], []
        for trial in range(200):
            est = np.zeros(len(cells)); ex_ = np.zeros(len(cells)); nr = np.zeros(len(cells))
            for i, xr in enumerate(cells):
                w = 1 / ((xs - xr) ** 2 + H ** 2); tot = np.sum(w)
                ex_[i] = np.sum([w[j] * v(xr, xs[j]) for j in range(n_em)]) / tot
                if name.startswith("strat"):
                    seg = np.array_split(np.arange(n_em), K); picks = [s_[rng.integers(len(s_))] for s_ in seg]
                    est[i] = np.mean([v(xr, xs[j]) for j in picks]); nr[i] = K
                else:
                    val, r_ = adaptive(xr, 0, n_em, w, K); est[i] = val / tot; nr[i] = r_
            pen = (ex_ > 0.02) & (ex_ < 0.98)
            if pen.any():
                errs.append(np.sqrt(np.mean((est[pen] - ex_[pen]) ** 2))); rays.append(nr[pen].mean())
        rows.append((name, float(np.mean(errs)), float(np.mean(rays))))
    return rows


if __name__ == "__main__":
    print("A2 direction sweep (cube of side 1 wholly above the receiver plane; 300 random directions per r/a)")
    print("   worst error, as a fraction of the exact value  |  as a fraction of the normal-incidence irradiance at that distance")
    for r, w in audit_A2():
        print(f"   r/a {r:3d}:  1 pt/face {100*w[1][0]:6.2f} % | {100*w[1][1]:6.2f} %    2x2/face {100*w[2][0]:6.2f} % | {100*w[2][1]:6.2f} %    3x3/face {100*w[3][0]:6.2f} % | {100*w[3][1]:6.2f} %")
    out, worst = audit_G()
    print("G  cut size, 300 lamps in a 400 x 400 x 10 m town, 200 receivers (a leaf is always exact)")
    for rule, eps, mean, mx in out:
        print(f"   rule {rule:4s} eps {100*eps:4.1f} %: mean {mean:6.1f} nodes, max {mx}")
    for dos, e, ratio in worst:
        print(f"   two equal emitters at opposite corners, d/s = {dos}: worst error {100*e:6.2f} %  = {ratio:5.1f} x the fit 0.1 (s/d)^2")
    print("H  one dithered shadow ray per (cell, node): RMS error of V in the penumbra, 16 emitters, occluder edge at the bar's middle")
    for K, raw, avg in audit_H():
        print(f"   K = {K}: raw cell {100*raw:5.1f} % of the node's contribution, after a 2-cell average {100*avg:5.1f} %")
    print("H2 repairs (penumbra cells only): RMS error of the visible fraction, mean rays per cell")
    for name, e, r in audit_H2():
        print(f"   {name:15s} error {100*e:5.1f} %   rays {r:5.1f}")
