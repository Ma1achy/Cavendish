"""Rod and sheet against 40+ digit references, from the surface to 1e6 lengths (paper-elements, R and S).

    python3 -I sweep.py          # needs the release example: cargo build -p cav-core --release --example element_sweep

Points are built in mpmath and rounded once to f64; the reference is evaluated at the rounded point
(exactly), so the only difference between the engine and the reference is the engine's arithmetic.
Writes data/rod.json, data/sheet.json, data/tables-elements.md and figures/*.pdf.
"""
import json
import math
import os
import subprocess
import sys

import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refs  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "../../../target/release/examples/element_sweep")
EPS = 2.0**-53
DIST = [10.0**k for k in range(-12, 7)]
mp.mp.dps = 50
refs.mp.mp.dps = 50


def run(lines):
    out = subprocess.run([EXE], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout
    return [[float(x) for x in l.split()] for l in out.strip().split("\n")]


def f3(p):
    return [float(x) for x in p]


def mpv(p):
    return [mp.mpf(x) for x in p]


def rel(got, want):
    return abs(got - want) / abs(want) if want != 0 else abs(got)


def relvec(got, want):
    d = math.sqrt(sum((float(g) - float(w)) ** 2 for g, w in zip(got, want)))
    n = math.sqrt(sum(float(w) ** 2 for w in want))
    return d / n if n else d


def fro(T):
    return math.sqrt(sum(float(T[i][j]) ** 2 for i in range(3) for j in range(3)))


# ---- rod -------------------------------------------------------------------------------------

RODS = {"axis": ((-0.5, 0.0, 0.0), (0.5, 0.0, 0.0)), "generic": ((0.1, 0.2, 0.3), (0.7, -0.4, 0.9))}


def rod_points(a, b):
    A, B = mpv(a), mpv(b)
    ax = refs.sub(B, A)
    L = refs.norm(ax)
    u = [x / L for x in ax]
    # a unit vector perpendicular to the rod, not along an axis
    t = [mp.mpf("0.3"), mp.mpf("-0.8"), mp.mpf("0.5")]
    n = refs.unit([x - refs.dot(t, u) * y for x, y in zip(t, u)])
    # a generic direction
    gdir = refs.unit([mp.mpf("0.36"), mp.mpf("0.48"), mp.mpf("0.8")])
    mid = [(x + y) / 2 for x, y in zip(A, B)]
    pts = []
    for d in DIST:
        d = mp.mpf(d) * L
        pts.append(("broadside", d, [x + d * y for x, y in zip(mid, n)]))
        pts.append(("beyond_end", d, [x + d * y for x, y in zip(B, u)]))
        pts.append(("end_transverse", d, [x + d * y for x, y in zip(B, n)]))
        pts.append(("generic", d, [x + d * y for x, y in zip(mid, gdir)]))
    # on the line: inside the segment and at the end itself
    pts.append(("on_rod_centre", mp.mpf(0), mid))
    pts.append(("on_rod_quarter", mp.mpf(0), [x + y * L / 4 for x, y in zip(A, u)]))
    pts.append(("at_end", mp.mpf(0), B))
    return pts


def rod_study():
    rows = []
    for name, (a, b) in RODS.items():
        pts = rod_points(a, b)
        lines = []
        for fam, d, p in pts:
            lines.append("rod " + " ".join(repr(x) for x in list(a) + list(b) + f3(p)))
        res = run(lines)
        for (fam, d, p), r in zip(pts, res):
            pf = f3(p)
            U = refs.rod_U(a, b, pf)
            g, T = refs.rod_g_T(a, b, pf)
            A, B = mpv(a), mpv(b)
            P = mpv(pf)
            r1, r2 = refs.norm(refs.sub(P, A)), refs.norm(refs.sub(P, B))
            L = refs.norm(refs.sub(B, A))
            cr = refs.norm(refs.cross(refs.sub(P, A), refs.sub(B, A))) / L
            row = {"rod": name, "family": fam, "d_over_L": float(d / L), "r_over_L": float(min(r1, r2) / L),
                   "line_dist_over_L": float(cr / L), "rmax_over_L": float(max(r1, r2) / L)}
            if U == mp.inf:
                row.update(U_ref="inf", U_engine=r[0], U_naive=r[10])
            else:
                row["U_err"] = float(rel(mp.mpf(r[0]), U))
                row["U_naive_err"] = float(rel(mp.mpf(r[10]), U)) if math.isfinite(r[10]) else float("nan")
                row["U_engine"] = r[0]
                row["g_err"] = relvec(r[1:4], g)
                Tm = [[T[0][0], T[0][1], T[0][2]], [T[1][0], T[1][1], T[1][2]], [T[2][0], T[2][1], T[2][2]]]
                Te = [[r[4], r[7], r[8]], [r[7], r[5], r[9]], [r[8], r[9], r[6]]]
                dT = math.sqrt(sum(float(Te[i][j] - Tm[i][j]) ** 2 for i in range(3) for j in range(3)))
                row["T_err"] = dT / fro(Tm)
            rows.append(row)
    return rows


# ---- sheet -----------------------------------------------------------------------------------


def pentagon():
    n0 = refs.unit([mp.mpf(1), mp.mpf(2), mp.mpf(2)])
    ex = refs.unit(refs.cross([mp.mpf(0), mp.mpf(0), mp.mpf(1)], n0))
    ey = refs.cross(n0, ex)
    xy = [(0.0, 0.0), (1.0, 0.1), (1.3, 0.9), (0.5, 1.5), (-0.4, 0.8)]
    c = [mp.mpf("0.2"), mp.mpf("-0.3"), mp.mpf("0.1")]
    return [f3([c[k] + x * ex[k] + y * ey[k] for k in range(3)]) for x, y in xy]


SHEETS = {
    "square": [(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)],
    "pentagon": None,
}


def sheet_points(verts):
    V = [mpv(v) for v in verts]
    m = len(V)
    raw = [mp.mpf(0)] * 3
    for i in range(m):
        c = refs.cross(V[i], V[(i + 1) % m])
        raw = [x + y for x, y in zip(raw, c)]
    n = refs.unit(raw)
    cen = [sum(v[k] for v in V) / m for k in range(3)]
    diam = max(refs.norm(refs.sub(x, y)) for x in V for y in V)
    emid = [(V[0][k] + V[1][k]) / 2 for k in range(3)]
    e = refs.sub(V[1], V[0])
    ne = refs.unit(refs.cross(e, n))
    gdir = refs.unit([mp.mpf("0.36"), mp.mpf("0.48"), mp.mpf("0.8")])
    pts = []
    for d in DIST:
        d = mp.mpf(d) * diam
        pts.append(("above_centre", d, [x + d * y for x, y in zip(cen, n)]))
        pts.append(("above_edge", d, [x + d * y for x, y in zip(emid, n)]))
        pts.append(("above_vertex", d, [x + d * y for x, y in zip(V[0], n)]))
        pts.append(("in_plane_outside_edge", d, [x + d * y for x, y in zip(emid, ne)]))
        pts.append(("generic", d, [x + d * y for x, y in zip(cen, gdir)]))
    # on the sheet
    pts.append(("on_centre", mp.mpf(0), cen))
    pts.append(("on_near_edge_1e-9", mp.mpf(0), [x - mp.mpf("1e-9") * diam * y for x, y in zip(emid, ne)]))
    pts.append(("on_edge_midpoint", mp.mpf(0), emid))
    pts.append(("on_vertex", mp.mpf(0), V[0]))
    return pts, diam, cen


def control_U(verts, p):
    """The engine's face-and-edge form with the triple product r₀·(r₁×r₂) of vectors of length R
    as the solid angle's numerator (the paper's control, §polyhedron), in plain f64."""
    m = len(verts)
    sub = lambda a, b: [x - y for x, y in zip(a, b)]
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    cross = lambda a, b: [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    raw = [0.0] * 3
    for i in range(m):
        c = cross(verts[i], verts[(i + 1) % m])
        raw = [x + y for x, y in zip(raw, c)]
    nn = math.sqrt(dot(raw, raw))
    n = [x / nn for x in raw]
    h = -dot(sub(p, verts[0]), n)
    edges = 0.0
    for i in range(m):
        a, b = verts[i], verts[(i + 1) % m]
        e = sub(b, a)
        ell = math.sqrt(dot(e, e))
        ne = cross(e, n)
        l = math.sqrt(dot(ne, ne))
        ne = [x / l for x in ne]
        ra, rb = sub(a, p), sub(b, p)
        s = math.sqrt(dot(ra, ra)) + math.sqrt(dot(rb, rb))
        Le = 2.0 * math.atanh(ell / s)
        edges += Le * dot(ra, ne)
    r0 = sub(verts[0], p)
    om = 0.0
    for k in range(1, m - 1):
        ra, rb = sub(verts[k], p), sub(verts[k + 1], p)
        l0, la, lb = (math.sqrt(dot(x, x)) for x in (r0, ra, rb))
        num = dot(r0, cross(ra, rb))
        den = l0 * la * lb + l0 * dot(ra, rb) + la * dot(rb, r0) + lb * dot(r0, ra)
        om += 2.0 * math.atan2(num, den)
    return edges - abs(h) * abs(om) if h != 0 else edges


def control_omega(verts, p):
    """|ω| by the corner fan (apex at the first corner, h·2A numerator): the engine's form before the foot fan,
    in plain f64. Its arctangent denominator cancels beside a fan diagonal near the sheet."""
    sub = lambda a, b: [x - y for x, y in zip(a, b)]
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    cross = lambda a, b: [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    m = len(verts)
    raw = [0.0] * 3
    for i in range(m):
        c = cross(verts[i], verts[(i + 1) % m])
        raw = [x + y for x, y in zip(raw, c)]
    nn = math.sqrt(dot(raw, raw))
    n = [x / nn for x in raw]
    h = -dot(sub(p, verts[0]), n)
    r0 = sub(verts[0], p)
    l0 = math.sqrt(dot(r0, r0))
    om = 0.0
    for k in range(1, m - 1):
        ra, rb = sub(verts[k], p), sub(verts[k + 1], p)
        la, lb = math.sqrt(dot(ra, ra)), math.sqrt(dot(rb, rb))
        area2 = dot(n, cross(sub(verts[k], verts[0]), sub(verts[k + 1], verts[0])))
        om += 2.0 * math.atan2(h * area2, l0 * la * lb + l0 * dot(ra, rb) + la * dot(rb, r0) + lb * dot(r0, ra))
    return abs(om)


def sheet_study():
    rows = []
    for name, verts in SHEETS.items():
        verts = pentagon() if name == "pentagon" else verts
        pts, diam, cen = sheet_points(verts)
        lines = []
        for fam, d, p in pts:
            lines.append("sheet %d " % len(verts) + " ".join(repr(x) for x in sum((list(v) for v in verts), []) + f3(p)))
        res = run(lines)
        for (fam, d, p), r in zip(pts, res):
            pf = f3(p)
            U = refs.sheet_U(verts, pf)
            size = max(float(refs.norm(refs.sub(mpv(v), mpv(verts[0])))) for v in verts)
            g = refs.sheet_g(verts, pf, 8 * 2.0**-52 * (math.sqrt(sum(x * x for x in pf)) + size))
            R = refs.norm(refs.sub(mpv(pf), [mp.mpf(x) for x in [sum(v[k] for v in verts) / len(verts) for k in range(3)]]))
            row = {"sheet": name, "family": fam, "d_over_diam": float(d / diam), "R_over_diam": float(R / diam),
                   "U_err": float(rel(mp.mpf(r[0]), U)), "U_engine": r[0], "U_ref": float(U)}
            try:
                c = control_U(verts, pf)
                row["U_control_err"] = float(rel(mp.mpf(c), U))
            except (ZeroDivisionError, ValueError):
                row["U_control_err"] = float("nan")
            if g is not None:
                row["g_err"] = relvec(r[1:4], g)
                vm = [mpv(v) for v in verts]
                raw = [mp.mpf(0)] * 3
                for i in range(len(vm)):
                    raw = [a + b for a, b in zip(raw, refs.cross(vm[i], vm[(i + 1) % len(vm)]))]
                nref = refs.unit(raw)
                om_ref = abs(refs.dot(g, nref))
                if om_ref > 0.1:
                    row["omega_control_err"] = float(abs(mp.mpf(control_omega(verts, pf)) - om_ref) / om_ref)
            rows.append(row)
    return rows


# ---- output ----------------------------------------------------------------------------------


def worst(rows, key, **filt):
    v = [r[key] for r in rows if key in r and all(r.get(k) == x for k, x in filt.items()) and math.isfinite(r[key])]
    return max(v) if v else float("nan")


def main():
    rod = rod_study()
    sheet = sheet_study()
    json.dump(rod, open(os.path.join(HERE, "data/rod.json"), "w"), indent=1)
    json.dump(sheet, open(os.path.join(HERE, "data/sheet.json"), "w"), indent=1)
    with open(os.path.join(HERE, "data/tables-elements.md"), "w") as f:
        f.write("# Rod and sheet, measured (written by sweep.py)\n\nε = 2^-53 = %.3e. Errors relative.\n\n" % EPS)
        f.write("## Rod: worst error by family, over d = 1e-12 … 1e6 L\n\n| rod | family | U | g | T | textbook ln U |\n|---|---|---|---|---|---|\n")
        for rn in RODS:
            for fam in ["broadside", "beyond_end", "end_transverse", "generic"]:
                rs = [r for r in rod if r["rod"] == rn and r["family"] == fam]
                f.write("| %s | %s | %.2e | %.2e | %.2e | %.2e |\n" % (rn, fam, worst(rs, "U_err"), worst(rs, "g_err"), worst(rs, "T_err"), worst(rs, "U_naive_err")))
        f.write("\n## Rod: the limit cases\n\n")
        for r in rod:
            if r["family"].startswith("on_") or r["family"] == "at_end":
                f.write("- %s %s: reference %s; engine U = %r\n" % (r["rod"], r["family"], r.get("U_ref", "%.6e" % r.get("U_engine", 0)), r.get("U_engine")))
        f.write("\n## Sheet: worst error by family\n\n| sheet | family | U | U (control) | g |\n|---|---|---|---|---|\n")
        for sn in SHEETS:
            for fam in sorted({r["family"] for r in sheet}):
                rs = [r for r in sheet if r["sheet"] == sn and r["family"] == fam]
                f.write("| %s | %s | %.2e | %.2e | %.2e |\n" % (sn, fam, worst(rs, "U_err"), worst(rs, "U_control_err"), worst(rs, "g_err")))
    print(open(os.path.join(HERE, "data/tables-elements.md")).read())


if __name__ == "__main__":
    main()
