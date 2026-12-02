"""Every number in docs/research/s29-analytic-bodies.md: run `python bench.py` here (standard library
only; about ten minutes on one core). Writes results.json beside it and prints the tables.

Criteria, written before measuring (docs/research/s29-analytic-bodies.md section 1):
    C1  Carlson's own check values (1995 pp. 12-13): every real one within 4 ulp.
    C2  a closed form (ellipsoid, ring, rod) within 1e-14 relative of its 50-digit reference in U
        and g at every point tried, near (to 1e-9 of the surface), on the axis and to 1e6 sizes.
    C3  a 1-D integral (disc, revolved solids) within 1e-13 relative at order 12, near and far,
        and the same rule at half the order misses by at least 100 times as much somewhere.
    C4  Laplace outside and Poisson inside: |trace T + 4 pi [inside]| <= 1e-12 |T|.
    C5  the naive rod (the control) misses C2 far away.
    C6  rounding class: the error of U is flat (no growth with R/s) for the closed forms; for the
        divergence-theorem integrals it grows, measured as a power of R/s.
"""

from __future__ import annotations

import json
import math
import pathlib
import time
from decimal import Decimal

import carlson
import kernels as K
import reference as R
from jets import Jet

HERE = pathlib.Path(__file__).resolve().parent
OUT: dict[str, object] = {}


def rel(x: float, ref: Decimal) -> float:
    if not math.isfinite(x):
        return math.inf
    if ref == 0:
        return abs(x)
    return float(abs(Decimal(x) - ref) / abs(ref))


def relv(xs, refs) -> float:
    norm = max(abs(r) for r in refs)
    return float(max(abs(Decimal(x) - r) for x, r in zip(xs, refs)) / norm)


def show(title: str, rows: list[list[object]], head: list[str]) -> None:
    print(f"\n== {title}")
    print(" | ".join(head))
    for r in rows:
        print(" | ".join(f"{v:.2e}" if isinstance(v, float) else str(v) for v in r))


def ulps(x: float, ref: Decimal) -> float:
    return float(abs(Decimal(x) - ref) / Decimal(math.ulp(float(ref))))


# ------------------------------------------------------------------------------------------------
def c1_carlson() -> None:
    rows = []
    for name, args, ref in carlson.CHECKS:
        x = getattr(carlson, name)(*args)
        # 50 digits: the same algorithm at r = 1e-45 in Decimal (truncation, not rounding, then rules)
        dargs = [Decimal(a) for a in args]
        d50 = getattr(carlson, name)(*dargs, sqrt=lambda v: v.sqrt(), r=1e-45)
        rows.append([name, args, ref, repr(x), rel(x, Decimal(ref)), ulps(x, d50)])
    # independent 50-digit routes where they exist: R_F(x, y, 0) by the AGM, R_C by ln and pi
    indep = [["rf(1,2,0) vs pi/(2 M(1, sqrt 2))", ulps(carlson.rf(1.0, 2.0, 0.0), R.pi() / 2 / R.agm(Decimal(1), Decimal(2).sqrt()))],
             ["rc(9/4,2) vs ln 2", ulps(carlson.rc(2.25, 2.0), Decimal(2).ln())],
             ["rc(0,1/4) vs pi", ulps(carlson.rc(0.0, 0.25), R.pi())]]
    show("C1 Carlson's check values: relative to his 14 digits, and ulps against 50 digits",
         rows, ["fn", "args", "Carlson", "f64", "rel vs Carlson", "ulp vs 50 digits"])
    show("C1 against independent 50-digit routes", indep, ["check", "ulp"])
    # iteration counts for the complete case as the arguments part
    counts = []
    for y in (1.0, 1e-2, 1e-4, 1e-8, 1e-12, 1e-16):
        n = {"rf": 0, "rd": 0, "agm": 0}

        def counting(v, key):
            def s(x):
                n[key] += 1
                return math.sqrt(x)
            return s
        carlson.rf(0.0, y, 1.0, counting(None, "rf"))
        carlson.rd(0.0, y, 1.0, counting(None, "rd"))
        _, steps = carlson.agm(math.sqrt(y), 1.0)
        counts.append([y, n["rf"] // 3, n["rd"] // 3, steps,
                       rel(carlson.rf(0.0, y, 1.0), Decimal(R.pi()) / 2 / R.agm(Decimal(y).sqrt(), Decimal(1))),
                       rel(carlson.rf0(y, 1.0), Decimal(R.pi()) / 2 / R.agm(Decimal(y).sqrt(), Decimal(1)))])
    show("Complete case R_F(0, y, 1): duplication steps vs AGM steps, and errors",
         counts, ["y", "R_F dup steps", "R_D dup steps", "AGM steps", "R_F dup err", "R_F AGM err"])
    OUT["carlson"] = {"checks": rows, "independent": indep, "complete": counts}


# ------------------------------------------------------------------------------------------------
def ring_points() -> list[tuple[str, float, float]]:
    pts = [("generic", 1.5, 0.7), ("near axis", 1e-3, 0.5), ("in plane inside", 0.5, 0.0),
           ("in plane outside", 2.0, 0.0)]
    for d in (1e-3, 1e-6, 1e-9):
        pts.append((f"{d:g} from ring", 1 + d * 0.6, d * 0.8))
    for big in (1e1, 1e3, 1e5, 1e6):
        pts.append((f"far R={big:g}", 0.6 * big, 0.8 * big))
    return pts


def c2_ring() -> None:
    rows = []
    for label, rho, z in ring_points():
        u = K.ring_u(1.0, rho, z)
        ref = R.ring_u(1.0, rho, z, 40)
        ref2 = R.ring_u(1.0, rho, z, 60)
        agm_ref = R.ring_u_agm(1.0, rho, z)
        g = K.ring_g(1.0, rho, z)
        h = Decimal(10) ** -20 * max(Decimal(1), Decimal(rho).copy_abs())
        # central differences of the 50-digit AGM (itself checked against the quadrature here)
        def ua(r_: Decimal, z_: Decimal) -> Decimal:
            a_ = Decimal(1)
            return 1 / R.agm(((r_ - a_) ** 2 + z_ * z_).sqrt(), ((r_ + a_) ** 2 + z_ * z_).sqrt())
        r_, z_ = Decimal(rho), Decimal(z)
        g_ref = [(ua(r_ + h, z_) - ua(r_ - h, z_)) / (2 * h), (ua(r_, z_ + h) - ua(r_, z_ - h)) / (2 * h)]
        # T by jets through the ring kernel J0/(2 pi), Laplace residual
        x, y, zz = (Jet.variable(v, i) for i, v in enumerate((rho, 0.0, z)))
        from jets import jsqrt
        j0, _ = K.ring_kernels(1.0, 0 * zz - zz, jsqrt(x * x + y * y))
        tj = j0 / (2 * math.pi)
        tr = tj.h[0][0] + tj.h[1][1] + tj.h[2][2]
        tn = max(abs(v) for row in tj.h for v in row)
        rows.append([label, rel(u, ref), float(abs(ref - ref2) / ref), float(abs(agm_ref - ref) / ref),
                     relv(g, g_ref), relv(tj.g[::2], g_ref), abs(tr) / tn])
    show("C2 ring (a = 1, mass 1): U = 1/AGM(r1, r2) and g by R_D against 50 digits",
         rows, ["point", "U err", "ref conv", "AGM50 vs quad50", "g (R_D) err", "g (jets) err", "Laplace |trT|/|T|"])
    OUT["ring"] = rows


# ------------------------------------------------------------------------------------------------
def c2_ellipsoid() -> None:
    ax = (3.0, 2.0, 1.0)
    surf = (3.0 * 0.6, 2.0 * 0.0, 1.0 * 0.8)
    pts = [("interior", (0.5, 0.3, 0.2)), ("centre", (0.0, 0.0, 0.0)),
           ("surface -1e-9", tuple(v * (1 - 1e-9) for v in surf)),
           ("surface +1e-9", tuple(v * (1 + 1e-9) for v in surf)),
           ("on z axis outside", (0.0, 0.0, 1.5)), ("generic", (4.0, 1.0, 1.0))]
    for big in (1e1, 1e2, 1e3, 1e4, 1e5, 1e6):
        pts.append((f"far R={big:g}", (0.48 * big, 0.6 * big, 0.64 * big)))
    rows = []
    for label, p in pts:
        u, g, t = K.ellipsoid(ax, p)
        ur, gr = R.ellipsoid(ax, p, 60)
        ur2, _ = R.ellipsoid(ax, p, 90)
        inside = sum(p[i] ** 2 / ax[i] ** 2 for i in range(3)) <= 1
        tr = t[0][0] + t[1][1] + t[2][2] + (4 * math.pi if inside else 0.0)
        tn = max(abs(v) for row in t for v in row)
        rows.append([label, rel(u, ur), float(abs(ur - ur2) / ur), relv(g, gr) if any(gr) else max(map(abs, g)),
                     abs(tr) / tn])
    show("C2 ellipsoid (3, 2, 1): Carlson closed form against Kellogg's integral at 50 digits",
         rows, ["point", "U err", "ref conv", "g err", "Laplace/Poisson"])
    # the sphere limit
    srows = []
    for label, p, uref in [("inside r=0.5", (0.3, 0.0, 0.4), 2 * math.pi * (1 - 0.25 / 3)),
                           ("outside r=2", (1.2, 0.0, 1.6), 4 * math.pi / 3 / 2),
                           ("outside r=1e6", (6e5, 0.0, 8e5), 4 * math.pi / 3 / 1e6)]:
        u, g, _ = K.ellipsoid((1.0, 1.0, 1.0), p)
        srows.append([label, abs(u - uref) / uref])
    show("ellipsoid -> sphere (1, 1, 1): against the shell theorem", srows, ["point", "U err"])
    OUT["ellipsoid"] = {"rows": rows, "sphere": srows}


# ------------------------------------------------------------------------------------------------
def c2_rod() -> None:
    a, b = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    pts = [(f"broadside d={d:g}", (0.5, d, 0.0)) for d in (1e-2, 1e-5, 1e-8, 1e-10)]
    pts += [("beyond end 1e-6", (1.0 + 1e-6, 1e-9, 0.0)), ("near end", (1.0, 1e-7, 0.0))]
    pts += [(f"far R={big:g}", (0.6 * big, 0.8 * big, 0.0)) for big in (1e1, 1e3, 1e5, 1e6)]
    pts += [(f"far on axis R={big:g}", (big, 1e-3, 0.0)) for big in (1e3, 1e6)]
    rows = []
    for label, p in pts:
        u, g, t = K.rod(a, b, p)
        ur = R.rod_u(a, b, p)
        tr = t[0][0] + t[1][1] + t[2][2]
        tn = max(abs(v) for row in t for v in row)
        rows.append([label, rel(u, ur), rel(K.rod_naive(a, b, p), ur), abs(tr) / tn])
    show("C2/C5 rod (L = 1): 2L R_C form vs the naive ln (control), against 50 digits",
         rows, ["point", "U err (R_C)", "U err (naive)", "Laplace"])
    OUT["rod"] = rows


# ------------------------------------------------------------------------------------------------
def c2_polygon() -> None:
    square = [(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)]
    pent = [(math.cos(2 * math.pi * k / 5), math.sin(2 * math.pi * k / 5), 0.0) for k in range(5)]
    rows = []
    for name, poly in (("square", square), ("pentagon", pent)):
        pts = [("above", (0.2, 0.1, 0.3)), ("beside", (1.3, 0.4, 0.2)), ("near plane", (0.1, 0.2, 1e-7))]
        pts += [(f"far R={big:g}", (0.48 * big, 0.6 * big, 0.64 * big)) for big in (1e1, 1e2, 1e3, 1e4, 1e5, 1e6)]
        for label, p in pts:
            u, g, t = K.polygon_sheet(poly, p)
            ur = R.polygon_u(poly, p)
            q = rel(u, R.polygon_u_quadrature(poly, p, 48)) if label in ("above", "beside") else float("nan")
            tr = t[0][0] + t[1][1] + t[2][2]
            tn = max(abs(v) for row in t for v in row)
            rows.append([name, label, rel(u, ur), q, abs(tr) / tn])
    show("C2 polygon sheet: Werner & Scheeres eq. (8) in f64 against itself at 50 digits (and a 2-D rule)",
         rows, ["poly", "point", "U err", "U vs 2-D rule", "Laplace"])
    # g and the normal jump: g_n just above minus just below = -4 pi sigma... (2 pi each side)
    up = K.polygon_sheet(square, (0.1, 0.2, 1e-9))[1][2]
    dn = K.polygon_sheet(square, (0.1, 0.2, -1e-9))[1][2]
    jump = [["g_z(+0) - g_z(-0)", up - dn, "expected -4 pi", -4 * math.pi]]
    show("polygon sheet: the jump of g across the sheet", jump, ["what", "f64", "", "exact"])
    # g by finite differences of f64 U at a moderate step, as a sign and magnitude check
    p = (0.2, 0.1, 0.3)
    _, g, _ = K.polygon_sheet(square, p)
    fd = []
    for i in range(3):
        e = [0.0, 0.0, 0.0]
        e[i] = 1e-5
        up_ = R.polygon_u(square, [p[k] + e[k] for k in range(3)])
        dn_ = R.polygon_u(square, [p[k] - e[k] for k in range(3)])
        fd.append((up_ - dn_) / Decimal(2e-5))
    show("polygon sheet g against 50-digit central differences (step 1e-5: agreement to ~1e-10 expected)",
         [[relv(g, fd)]], ["g err"])
    OUT["polygon"] = {"rows": rows, "jump": up - dn, "g_fd": relv(g, fd)}


# ------------------------------------------------------------------------------------------------
def c3_disc() -> None:
    rows = []
    for z in (1.0, 1e-3, 1e-6, 1e3):
        u = K.disc_sheet(0.0, 1.0, 0.0, 0.0, z)
        uref = 2 * R.pi() * ((1 + Decimal(z) ** 2).sqrt() - Decimal(z))
        u6 = K.disc_sheet(0.0, 1.0, 0.0, 0.0, z, order=6)
        rows.append([f"axis z={z:g}", rel(u, uref), rel(u6, uref)])
    for label, rho, z in (("rim, z=1e-6", 0.999, 1e-6), ("outside, in plane", 1.5, 0.0), ("generic", 0.7, 0.4)):
        u = K.disc_sheet(0.0, 1.0, rho, 0.0, z)
        uref = R.integrate(lambda s: R._ring_at(s, Decimal(0), Decimal(rho), Decimal(z)), Decimal(0), Decimal(1), 40,
                           Decimal(rho), Decimal(abs(z)) if z else Decimal(10) ** -30)
        u6 = K.disc_sheet(0.0, 1.0, rho, 0.0, z, order=6)
        rows.append([label, rel(u, uref), rel(u6, uref)])
    show("C3 disc sheet by rings (order 12; order 6 is the control)", rows, ["point", "U err n=12", "U err n=6"])
    OUT["disc"] = rows


# ------------------------------------------------------------------------------------------------
def c3_revolved() -> None:
    out: dict[str, object] = {}
    # cylinder, Na et al. (2015) geometry: radius 1, length 1, top at z = 0; Table 1 at z = 1
    cyl = K.cylinder_profile(1.0, -1.0, 0.0)
    na = [0.620185, 0.539113, 0.399529, 0.299022, 0.234756, 0.192006, 0.161981, 0.139883, 0.122998,
          0.109700, 0.098969]
    rows = []
    for x, v in enumerate(na):
        u = K.revolve_u(cyl, float(x) if x else 1e-12, 0.0, 1.0) / math.pi
        rows.append([x, v, u, abs(u - v)])
    show("cylinder against Na et al. (2015) Table 1 (GM = R = L = 1, z = 1; 6 digits published)",
         rows, ["x", "Na", "ours", "|diff|"])
    out["na"] = rows
    vols = [["cylinder", K.revolve_volume(cyl), math.pi],
            ["cone", K.revolve_volume(K.cone_profile(1.0, 0.0, 2.0)), math.pi * 2 / 3],
            ["torus", K.revolve_volume(K.torus_profile(1.0, 0.4)), 2 * math.pi ** 2 * 0.16],
            ["spheroid", K.revolve_volume(K.spheroid_profile(2.0, 1.0)), 4 * math.pi * 4 / 3]]
    cm = K.revolve_moments(K.cone_profile(1.0, 0.0, 2.0))
    mc = math.pi * 2 / 3
    cone_exact = {"volume": mc, "centroid_z": 0.5, "S_xx": 3 * mc / 20, "S_zz": 3 * mc * 4 / 80,
                  "T_zzz": mc * 8 / 160, "T_xxz": -mc * 2 / 80}
    show("cone (a = 1, h = 2) moments from the profile against the closed forms of section 3.6",
         [[k, cm[k], cone_exact[k], abs(cm[k] - cone_exact[k]) / abs(cone_exact[k])] for k in cone_exact],
         ["moment", "profile", "closed", "rel"])
    out["cone_moments"] = cm
    show("volumes by pi oint s^2 dz", [[n, v, e, abs(v - e) / e] for n, v, e in vols], ["body", "f64", "exact", "rel"])
    out["volumes"] = vols

    def cases():
        c = K.cylinder_profile(1.0, -1.0, 0.0)
        yield "cylinder", c, ("axis z=1", 0.0, 1.0), R.cylinder_axis_u(1.0, -1.0, 0.0, 1.0)
        yield "cylinder", c, ("axis z=1e-6 (above top)", 0.0, 1e-6), R.cylinder_axis_u(1.0, -1.0, 0.0, 1e-6)
        yield "cylinder", c, ("axis inside z=-0.5", 0.0, -0.5), R.cylinder_axis_u(1.0, -1.0, 0.0, -0.5)
        yield "cylinder", c, ("axis z=1e3", 0.0, 1e3), R.cylinder_axis_u(1.0, -1.0, 0.0, 1e3)
        yield "cylinder", c, ("off axis (1.5, 0.5)", 1.5, 0.5), R.cylinder_u(1.0, -1.0, 0.0, 1.5, 0.5)
        yield "cylinder", c, ("off axis (0.5, 0.6)", 0.5, 0.6), R.cylinder_u(1.0, -1.0, 0.0, 0.5, 0.6)
        k = K.cone_profile(1.0, 0.0, 2.0)
        yield "cone", k, ("axis z=2.5", 0.0, 2.5), R.cone_axis_u(1.0, 0.0, 2.0, 2.5)
        yield "cone", k, ("axis apex+1e-6", 0.0, 2.0 + 1e-6), R.cone_axis_u(1.0, 0.0, 2.0, 2.0 + 1e-6, graded=True)
        yield "cone", k, ("axis inside z=1", 0.0, 1.0), R.cone_axis_u(1.0, 0.0, 2.0, 1.0)
        yield "cone", k, ("off axis (1.2, 1.0)", 1.2, 1.0), R.cone_u(1.0, 0.0, 2.0, 1.2, 1.0)
        t = K.torus_profile(1.0, 0.4)
        yield "torus", t, ("centre", 0.0, 0.0), R.torus_axis_u(1.0, 0.4, 0.0)
        yield "torus", t, ("axis z=0.5", 0.0, 0.5), R.torus_axis_u(1.0, 0.4, 0.5)
        yield "torus", t, ("off axis (2, 0.3)", 2.0, 0.3), R.torus_u(1.0, 0.4, 2.0, 0.3, 80)
        yield "torus", t, ("hole (0.3, 0.2)", 0.3, 0.2), R.torus_u(1.0, 0.4, 0.3, 0.2, 80)
        yield "torus", t, ("above tube (1, 0.6)", 1.0, 0.6), R.torus_u(1.0, 0.4, 1.0, 0.6, 80)

    conv = []
    for pt in ((2.0, 0.3), (0.3, 0.2), (1.0, 0.6)):
        r60, r80 = R.torus_u(1.0, 0.4, *pt, 60), R.torus_u(1.0, 0.4, *pt, 80)
        conv.append([f"torus area sum n=60 vs 80 at {pt}", float(abs(r60 - r80) / r80)])
    show("the 50-digit torus references' own convergence", conv, ["reference", "rel change"])
    out["ref_conv"] = conv
    rows = []
    for body, prof, (label, rho, z), ref in cases():
        # rho = 1e-12 stands for the axis (a Jet's sqrt has no derivative at 0)
        r_eval = rho if rho > 0 else 1e-12
        errs = [rel(K.revolve_u(prof, r_eval, 0.0, z, order=n), ref) for n in (3, 6, 12, 16)]
        rows.append([body, label] + errs)
    show("C3 revolved solids: U by the divergence theorem, 1-D in the profile, orders 3/6/12/16",
         rows, ["body", "point", "n=3", "n=6", "n=12", "n=16"])
    out["revolved"] = rows

    # spheroid by revolve against the Carlson ellipsoid (independent methods)
    srows = []
    for label, p in [("generic", (2.5, 0.0, 0.7)), ("inside", (1.0, 0.0, 0.3)),
                     ("surface +1e-6", (2.0 * 0.6 * (1 + 1e-6), 0.0, 0.8 * (1 + 1e-6))),
                     ("surface +1e-9", (2.0 * 0.6 * (1 + 1e-9), 0.0, 0.8 * (1 + 1e-9))),
                     ("surface -1e-9", (2.0 * 0.6 * (1 - 1e-9), 0.0, 0.8 * (1 - 1e-9))),
                     ("far R=1e3", (600.0, 0.0, 800.0))]:
        ue, ge, _ = K.ellipsoid((2.0, 2.0, 1.0), p)
        ur = K.revolve_u(K.spheroid_profile(2.0, 1.0), p[0], p[1], p[2], order=12)
        gr = K.revolve_g(K.spheroid_profile(2.0, 1.0), p[0], p[1], p[2], order=12)
        srows.append([label, abs(ur - ue) / abs(ue), max(abs(gr[i] - ge[i]) for i in range(3)) / max(map(abs, ge))])
    show("spheroid (2, 2, 1): revolve (order 12) against the Carlson ellipsoid", srows, ["point", "U diff", "g diff"])
    out["spheroid"] = srows

    # Laplace / Poisson and jets g against revolve_g
    lrows = []
    for body, prof, p, inside in [("cylinder", K.cylinder_profile(1.0, -1.0, 0.0), (1.5, 0.3, 0.5), False),
                                  ("cylinder", K.cylinder_profile(1.0, -1.0, 0.0), (0.3, 0.2, -0.5), True),
                                  ("torus", K.torus_profile(1.0, 0.4), (2.0, 0.5, 0.3), False),
                                  ("torus", K.torus_profile(1.0, 0.4), (1.0, 0.1, 0.1), True),
                                  ("cone", K.cone_profile(1.0, 0.0, 2.0), (1.2, 0.4, 1.0), False)]:
        u, g, t = K.with_jets(K.revolve_u, p, prof)
        gd = K.revolve_g(prof, *p)
        tr = t[0][0] + t[1][1] + t[2][2] + (4 * math.pi if inside else 0.0)
        tn = max(abs(v) for row in t for v in row)
        lrows.append([body, str(p), abs(tr) / tn, max(abs(g[i] - gd[i]) for i in range(3)) / max(map(abs, gd))])
    show("C4 revolved: Laplace/Poisson of T by jets, and jets' g against the direct g integral",
         lrows, ["body", "point", "|tr T + 4pi[in]|/|T|", "g jets vs direct"])
    out["laplace"] = lrows
    OUT["revolve"] = out


# ------------------------------------------------------------------------------------------------
def c6_rounding() -> None:
    """Error of U, and of the arm difference U(P + G z) - U(P) with G = 1 m, against distance."""
    rows = []
    gap = 1.0
    for big in (3.0, 1e1, 1e2, 1e3, 1e4, 1e5):
        d = (0.48, 0.6, 0.64)
        p = tuple(v * big for v in d)
        q = (p[0], p[1], p[2] + gap)
        # torus R=1, b=0.4 (size ~2.8): divergence theorem
        prof = K.torus_profile(1.0, 0.4)
        rho_p, rho_q = math.hypot(p[0], p[1]), math.hypot(q[0], q[1])
        tp, tq = K.revolve_u(prof, *p), K.revolve_u(prof, *q)
        rp, rq = R.torus_u(1.0, 0.4, rho_p, p[2], 40), R.torus_u(1.0, 0.4, rho_q, q[2], 40)
        # ellipsoid (3, 2, 1): closed form
        ep, eq = K.ellipsoid((3.0, 2.0, 1.0), p)[0], K.ellipsoid((3.0, 2.0, 1.0), q)[0]
        xp, xq = R.ellipsoid((3.0, 2.0, 1.0), p, 60)[0], R.ellipsoid((3.0, 2.0, 1.0), q, 60)[0]
        # polygon sheet (unit square): Werner & Scheeres
        sq = [(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)]
        sp, sq_ = K.polygon_sheet(sq, p)[0], K.polygon_sheet(sq, q)[0]
        yp, yq = R.polygon_u(sq, p), R.polygon_u(sq, q)
        rows.append([big, rel(tp, rp), rel(tq - tp, rq - rp), rel(ep, xp), rel(eq - ep, xq - xp),
                     rel(sp, yp), rel(sq_ - sp, yq - yp)])
    show("C6 rounding against distance R (body sizes ~1-3 m; arm gap G = 1 m)",
         rows, ["R", "torus U", "torus dU", "ellipsoid U", "ellipsoid dU", "sheet U", "sheet dU"])
    OUT["rounding"] = rows


# ------------------------------------------------------------------------------------------------
def timing() -> None:
    """Python time per call: only the ratios mean anything (Rust is ~50-100x faster)."""
    def per(fn, n=200):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - t0) / n * 1e6
    ref = per(lambda: 1.0 / math.sqrt(1.3 ** 2 + 0.7 ** 2 + 0.2 ** 2), 20000)
    rows = [
        ["point mass 1/r", ref],
        ["ring U (AGM)", per(lambda: K.ring_u(1.0, 1.5, 0.7), 5000)],
        ["ring g (2 R_D)", per(lambda: K.ring_g(1.0, 1.5, 0.7), 2000)],
        ["rod U, g, T", per(lambda: K.rod((0, 0, 0), (1, 0, 0), (0.3, 0.4, 0.2)), 2000)],
        ["ellipsoid U, g, T", per(lambda: K.ellipsoid((3.0, 2.0, 1.0), (4.0, 1.0, 1.0)), 2000)],
        ["square sheet U, g, T", per(lambda: K.polygon_sheet([(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)], (0.2, 0.1, 0.3)), 500)],
        ["torus U, far (R=10)", per(lambda: K.revolve_u(K.torus_profile(1.0, 0.4), 6.0, 0.0, 8.0), 20)],
        ["torus U, near (1e-3)", per(lambda: K.revolve_u(K.torus_profile(1.0, 0.4), 1.401, 0.0, 0.0), 20)],
        ["torus U, g, T by jets (R=10)", per(lambda: K.with_jets(K.revolve_u, (6.0, 0.0, 8.0), K.torus_profile(1.0, 0.4)), 3)],
    ]
    rows = [[n, us, us / ref] for n, us in rows]
    show("cost per call in CPython (us) and as multiples of a point mass", rows, ["kernel", "us", "x point mass"])
    OUT["timing"] = rows


def controls() -> None:
    """The control arms of section 5.3: each must fail its criterion."""
    rows = []
    for d in (1e-3, 1e-6, 1e-9):
        rho, z = 1 + 0.6 * d, 0.8 * d
        ref = R.ring_u(1.0, rho, z, 40)
        rows.append([f"ring AGM two steps short, {d:g} from ring", rel(K.ring_u(1.0, rho, z, short=2), ref)])
    for p in ((4.0, 1.0, 1.0), (0.5, 0.3, 0.2)):
        ur, _ = R.ellipsoid((3.0, 2.0, 1.0), p, 60)
        rows.append([f"ellipsoid R_F, R_D at r = 1e-6, {p}", rel(K.ellipsoid((3.0, 2.0, 1.0), p, r=1e-6)[0], ur)])
    t = K.ellipsoid((3.0, 2.0, 1.0), (4.0, 1.0, 1.0), lam_term=False)[2]
    rows.append(["ellipsoid T without the lambda term: |tr T|/|T|",
                 abs(t[0][0] + t[1][1] + t[2][2]) / max(abs(v) for row in t for v in row)])
    sq = [(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)]
    jump = (K.polygon_sheet(sq, (0.1, 0.2, 1e-9), solid_angle=False)[1][2]
            - K.polygon_sheet(sq, (0.1, 0.2, -1e-9), solid_angle=False)[1][2])
    rows.append(["sheet without h w: jump + 4 pi", abs(jump + 4 * math.pi)])
    show("controls: each should fail", rows, ["control", "error"])
    OUT["controls"] = rows


def nodes() -> None:
    """How many ring kernels a revolved read costs: panels x order, near and far."""
    rows = []
    for label, p in [("torus far R=10", (6.0, 8.0)), ("torus 0.1 off", (1.5, 0.0)), ("torus 1e-3 off", (1.401, 0.0)),
                     ("torus 1e-6 off", (1.400001, 0.0)), ("torus 1e-9 off", (1.400000001, 0.0))]:
        n = 0
        for piece in K.torus_profile(1.0, 0.4):
            t, d = piece.nearest(*p)
            n += len(K.graded_panels(t, d))
        rows.append([label, n, n * 12])
    show("revolved read: panels and ring kernels per point (order 12)", rows, ["point", "panels", "kernels"])
    OUT["nodes"] = rows


if __name__ == "__main__":
    t0 = time.time()
    for step in (c1_carlson, c2_ring, c2_ellipsoid, c2_rod, c2_polygon, c3_disc, c3_revolved, c6_rounding, controls, nodes, timing):
        step()
        print(f"[{step.__name__} done at {time.time() - t0:.0f} s]", flush=True)
    (HERE / "results.json").write_text(json.dumps(OUT, indent=1, default=str), encoding="utf-8")
