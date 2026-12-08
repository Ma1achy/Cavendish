"""Shared pieces of the `paper-codes` study: the bodies and points, the 40-digit references, and one
wrapper per code, all in the paper's convention.

Convention (the paper's, §3): density 1, no G, `U = ∫dV/r` (m², positive), `g = ∇U` (m, pointing at
the mass), in the body's frame (x, y, z) = (east, north, up); `g` is an (M, 3) array.

Codes wrapped here (licence, version and how each is run are recorded in `docs/research/paper-codes.md`):

    cavendish    Cavendish's `cav_core::polyhedral::Faceted`, through paper-benchmarks/kernel_bench
    esa          ESA polyhedral-gravity-model 3.4.1 (GPL-3.0, run as a tool)
    graply       GraPly (Ren et al.), built from source (GPL-3.0), run as a tool
    geoana       geoana 0.9.0 `gravity.Prism` (MIT), boxes only
    harmonica    Harmonica 0.7.0 / choclo 0.5.0 `prism_gravity` (BSD-3-Clause), boxes only
    fatiando     Fatiando a Terra 0.5 `polyprism` and `prism` (BSD-3-Clause), boxes only
    ws           the Werner & Scheeres 1997 closed form in numpy, with the two switches below
    point, mascon  the point-mass control

Nothing here is imported by Cavendish.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile

import mpmath as mp
import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
ORACLE = REPO / "oracle" / "fixtures" / "paper" / "polyhedral"
PAPER = REPO / "docs" / "papers" / "polyhedral-gravity" / "scripts"
sys.path.insert(0, str(PAPER))
import mp_reference as mpr  # noqa: E402  (40-digit Werner & Scheeres, the paper's reference)

mp.mp.dps = 40

BODIES = ("cube_aligned", "cube", "icosahedron", "plate", "plate_aligned", "sphere", "stellated")
FIVE = ("cube_aligned", "cube", "icosahedron", "plate", "sphere")  # esa_fixtures.json's five (and stellated)
CONVEX = ("cube_aligned", "cube", "icosahedron", "plate", "plate_aligned", "sphere")
BOXES = {"cube_aligned": (np.full(3, -0.4), np.full(3, 0.4)),
         "plate_aligned": (np.array([-0.5, -0.5, -0.025]), np.array([0.5, 0.5, 0.025]))}
DISTANCES = (1.0, 1.5, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
KERNEL_BENCH = pathlib.Path(os.environ.get(
    "KERNEL_BENCH", str(REPO / "docs" / "research" / "paper-benchmarks" / "kernel_bench" / "target"
                        / "release" / "kernel_bench")))


# ======================================== fixtures ========================================


def triangles(name: str) -> F64:
    """The body's outward triangles, (F, 3, 3), metres (the oracle crate's fixture, bit for bit)."""
    return np.load(ORACLE / name / "triangles.npy").reshape(-1, 3, 3)


def far_points() -> F64:
    """The oracle's 24 points: 3 directions x 8 distances (1 ... 1000 m from the origin), (24, 3)."""
    return np.load(ORACLE / "points.npy").reshape(-1, 3)


def oracle_reference(name: str) -> tuple[list[mp.mpf], list[list[mp.mpf]]]:
    """U and g at the 24 far points from the oracle's double-double (32 digits), for the C1 check."""
    d = ORACLE / name
    u = [mp.mpf(float(h)) + mp.mpf(float(lo)) for h, lo in
         zip(np.load(d / "ref_U_hi.npy"), np.load(d / "ref_U_lo.npy"))]
    gh, gl = np.load(d / "ref_g_hi.npy").reshape(-1, 3), np.load(d / "ref_g_lo.npy").reshape(-1, 3)
    g = [[mp.mpf(float(h)) + mp.mpf(float(lo)) for h, lo in zip(a, b)] for a, b in zip(gh, gl)]
    return u, g


def mp_field(tris: F64, p: F64) -> tuple[mp.mpf, list[mp.mpf]]:
    """U and g of `tris` at `p` at the current mpmath precision (the paper's `mp_reference.field`)."""
    mt = [[mpr.vec(v) for v in t] for t in tris.tolist()]
    return mpr.field(mt, mpr.vec([float(x) for x in p]))


# ---- an aligned box at a point on its surface: Nagy's corner sums (the paper's route) ----


def _corner_u(x: mp.mpf, y: mp.mpf, z: mp.mpf) -> mp.mpf:
    r = mp.sqrt(x * x + y * y + z * z)
    out = mp.mpf(0)
    for a, b, c in ((x, y, z), (y, z, x), (z, x, y)):
        if a != 0 and b != 0:
            out += a * b * mp.log(c + r)
        if c != 0:
            out -= c * c / 2 * mp.atan(a * b / (c * r))
    return out


def _corner_gz(x: mp.mpf, y: mp.mpf, z: mp.mpf) -> mp.mpf:
    r = mp.sqrt(x * x + y * y + z * z)
    out = mp.mpf(0)
    if x != 0:
        out -= x * mp.log(y + r)
    if y != 0:
        out -= y * mp.log(x + r)
    if z != 0:
        out += z * mp.atan(x * y / (z * r))
    return out


def mp_box(lo: F64, hi: F64, p: F64) -> tuple[mp.mpf, list[mp.mpf]]:
    """U and g = ∇U of the box `lo`..`hi` at `p` (anywhere, the surface included), by Nagy's corner
    sums at the current precision. g_k comes from the same sum with axis k rolled to z."""
    def corners(lo_: F64, hi_: F64, p_: F64) -> tuple[mp.mpf, mp.mpf]:
        u = mp.mpf(0)
        gz = mp.mpf(0)
        for i, x in enumerate((lo_[0], hi_[0])):
            for j, y in enumerate((lo_[1], hi_[1])):
                for k, z in enumerate((lo_[2], hi_[2])):
                    s = 1 if (i + j + k) % 2 == 1 else -1
                    xx, yy, zz = (mp.mpf(float(x)) - mp.mpf(float(p_[0])),
                                  mp.mpf(float(y)) - mp.mpf(float(p_[1])),
                                  mp.mpf(float(z)) - mp.mpf(float(p_[2])))
                    u += s * _corner_u(xx, yy, zz)
                    gz += s * _corner_gz(xx, yy, zz)
        return u, gz

    u, _ = corners(lo, hi, p)
    g = [corners(np.roll(lo, -(k + 1)), np.roll(hi, -(k + 1)), np.roll(p, -(k + 1)))[1] for k in range(3)]
    return u, g


def rel_err_g(g: F64, ref: list[mp.mpf]) -> float:
    """|g − g_ref| / |g_ref| (vector norm), in mpmath so the subtraction is not itself rounded."""
    num = mp.sqrt(sum((mp.mpf(float(g[i])) - ref[i]) ** 2 for i in range(3)))
    return float(num / mp.sqrt(sum(x * x for x in ref)))


# ======================================== the codes ========================================


def cavendish(tris: F64, pts: F64) -> tuple[F64, F64]:
    """Cavendish's `Faceted::field` at density 1: U (M,), g (M, 3), via `kernel_bench`."""
    with tempfile.TemporaryDirectory() as d:
        fx, out = pathlib.Path(d) / "f.txt", pathlib.Path(d) / "f.out"
        lines = [f"T {len(tris)}"] + [" ".join(repr(float(x)) for x in t.reshape(-1)) for t in tris]
        lines += [f"P {len(pts)}"] + [" ".join(repr(float(x)) for x in p) for p in pts]
        fx.write_text("\n".join(lines) + "\n", encoding = "utf-8")
        subprocess.run([str(KERNEL_BENCH), "field", str(fx), str(out)], check = True)
        a = np.loadtxt(out, ndmin = 2)
    return a[:, 0], a[:, 1:4]


def mesh(tris: F64) -> tuple[list[list[float]], list[list[int]]]:
    """Triangle soup → shared vertices and index triples."""
    verts: dict[tuple[float, float, float], int] = {}
    faces = []
    for t in tris:
        faces.append([verts.setdefault((float(p[0]), float(p[1]), float(p[2])), len(verts)) for p in t])
    return [list(k) for k in verts], faces


def esa(tris: F64, pts: F64) -> tuple[F64, F64]:
    """ESA's polyhedral-gravity at density 1, UNITLESS: U (M,), g (M, 3) (its g is ∇U)."""
    import polyhedral_gravity as pg

    verts, faces = mesh(tris)
    poly = pg.Polyhedron((verts, faces), 1.0, pg.NormalOrientation.OUTWARDS,
                         pg.PolyhedronIntegrity.VERIFY, pg.MetricUnit.UNITLESS)
    res = pg.evaluate(poly, pts.tolist(), parallel = False)
    return np.array([r[0] for r in res]), np.array([list(r[1]) for r in res])


def harmonica_boxes(boxes: F64, pts: F64) -> tuple[F64, F64]:
    """Harmonica's prism sum at density 1 over `boxes` (N, 6: w e s n bottom top): U, g.

    Harmonica returns G·∫ρ/r (J/kg) and accelerations in mGal with g_z downward; this divides
    out choclo's G and the mGal and flips g_z to the up component.
    """
    import harmonica as hm
    from choclo.constants import GRAVITATIONAL_CONST as GC

    coords = (pts[:, 0], pts[:, 1], pts[:, 2])
    dens = np.ones(len(boxes))
    kw = {"parallel": False, "disable_checks": True}
    u = hm.prism_gravity(coords, boxes, dens, field = "potential", **kw) / GC
    ge = hm.prism_gravity(coords, boxes, dens, field = "g_e", **kw) * 1e-5 / GC
    gn = hm.prism_gravity(coords, boxes, dens, field = "g_n", **kw) * 1e-5 / GC
    gz = -hm.prism_gravity(coords, boxes, dens, field = "g_z", **kw) * 1e-5 / GC
    return np.asarray(u), np.stack([ge, gn, gz], axis = 1)


def harmonica_point(mass_points: F64, masses: F64, pts: F64) -> F64:
    """Harmonica's `point_gravity` at unit G: g (M, 3) of point masses (the control's own check)."""
    import harmonica as hm
    from choclo.constants import GRAVITATIONAL_CONST as GC

    coords = (pts[:, 0], pts[:, 1], pts[:, 2])
    pm = (mass_points[:, 0], mass_points[:, 1], mass_points[:, 2])
    kw = {"parallel": False}
    ge = hm.point_gravity(coords, pm, masses, field = "g_e", **kw) * 1e-5 / GC
    gn = hm.point_gravity(coords, pm, masses, field = "g_n", **kw) * 1e-5 / GC
    gz = -hm.point_gravity(coords, pm, masses, field = "g_z", **kw) * 1e-5 / GC
    return np.stack([ge, gn, gz], axis = 1)


def geoana_prism(lo: F64, hi: F64, pts: F64) -> tuple[F64, F64]:
    """geoana 0.9.0 (SimPEG, MIT) `gravity.Prism` at density 1: U (M,), g (M, 3); G divided out.

    geoana returns the potential and field of a prism with scipy's G (6.6743e-11) in SI.
    """
    from geoana.gravity import Prism
    from scipy.constants import G

    p = Prism(lo, hi, 1.0)
    return np.asarray(p.gravitational_potential(pts)) / G, np.asarray(p.gravitational_field(pts)) / G


GRAPLY = pathlib.Path(os.environ.get("GRAPLY", "GraPly"))
GRAPLY_G = 6.673e-11  # parameter.h of GraPly (commit dec17c5): its output is G·1e8·ρ·I, I in km


def graply(tris: F64, pts: F64) -> F64:
    """GraPly (Ren et al. 2017, 2018): g (M, 3) of a convex polyhedron at density 1 (no G).

    GraPly works in km and kg/m³ and prints mGal; the body is given in km (x/1000), the density is 1
    kg/m³, and the output is brought back with I_m = 1000·out/(G·1e8·ρ). Its x, y, z are ours.
    """
    verts, faces = mesh(tris)
    with tempfile.TemporaryDirectory() as d:
        dd = pathlib.Path(d)
        lines = ["1", f"0 {len(verts)} {len(faces)}"]
        lines += [f"{i} " + " ".join(repr(x / 1000.0) for x in v) for i, v in enumerate(verts)]
        lines += [f"{i} 3 {f[0]} {f[1]} {f[2]}" for i, f in enumerate(faces)]
        lines += ["1.0", "0 0 0", "0 0 0 0 0 0", "0 0 0 0 0 0 0 0 0 0"]
        (dd / "model").write_text("\n".join(lines) + "\n", encoding = "utf-8")
        plines = [str(len(pts))] + [f"{i} " + " ".join(repr(float(x) / 1000.0) for x in p)
                                    for i, p in enumerate(pts)]
        (dd / "obs").write_text("\n".join(plines) + "\n", encoding = "utf-8")
        subprocess.run([str(GRAPLY), str(dd / "model"), str(dd / "obs"), str(dd / "out"), "g"],
                       check = True, capture_output = True)
        rows = [ln.split() for ln in (dd / "out").read_text().splitlines()
                if ln.strip() and not ln.lstrip().startswith(("x", "#"))]
    a = np.array([[float(x) for x in r[3:6]] for r in rows])
    return a * 1000.0 / (GRAPLY_G * 1e8)


FATIANDO_PY = os.environ.get("FATIANDO_PY", "python3.11")
FATIANDO_SRC = os.environ.get("FATIANDO_SRC", "")


def fatiando_boxes(lo: F64, hi: F64, pts: F64, kind: str = "polyprism") -> F64:
    """Fatiando a Terra 0.5 on one aligned box at density 1: g (M, 3) = ∇U for `prism`; for
    `polyprism` only g_z (M,), NaN at points not above the box's top (where that code is wrong).

    Run in its own interpreter (`fatiando_run.py`: the 2016 code needs Python 3.11 and NumPy 1.26).
    `kind` is `polyprism` (Plouff 1976, a square polygon extruded) or `prism` (Nagy 1966).
    """
    with tempfile.TemporaryDirectory() as d:
        dd = pathlib.Path(d)
        np.savez(dd / "in.npz", lo = lo, hi = hi, pts = pts)
        env = dict(os.environ, PYTHONPATH = FATIANDO_SRC, PYTHONWARNINGS = "ignore")
        subprocess.run([FATIANDO_PY, str(HERE / "fatiando_run.py"), str(dd / "in.npz"), str(dd / "o.npy"),
                        kind], check = True, env = env, capture_output = True)
        return np.load(dd / "o.npy")


# ----- the Werner & Scheeres 1997 closed form, with the two switches the paper's analysis names -----


def ws(tris: F64, pts: F64, edge: str = "artanh", numerator: str = "h2a") -> tuple[F64, F64]:
    """Werner & Scheeres' face form in float64 numpy: U (M,), g (M, 3), density 1, no G.

    Per triangle (outward, anticlockwise from outside), with r_i = v_i − p, h = n·r_0, ω the
    face's solid angle and L_e the edge logarithm,
        g = −Σ_f n_f (Σ_e (ν_e·r_e) L_e − h ω),       U = ½ Σ_f h (Σ_e (ν_e·r_e) L_e − h ω).
    The two switches are the ones the paper's §3.2 names:
      edge      'ratio'  L_e = ln((a+b+ℓ)/(a+b−ℓ))                      (W&S 1997 as published)
                'artanh' L_e = 2·artanh(ℓ/(a+b)) with ℓ formed directly   (Strakhov et al.; H&K 1996)
      numerator 'triple' N = r_0·(r_1×r_2)                               (van Oosterom–Strackee)
                'h2a'    N = h·2A_f, with 2A_f = |(v_1−v_0)×(v_2−v_0)|   (Werner 1994)
    ('artanh', 'h2a') is the form Cavendish evaluates, without its near-edge rule, which the
    far-field comparison does not need. All four combinations are exact in real arithmetic.
    """
    pts = np.asarray(pts, dtype = float)
    u = np.zeros(len(pts))
    g = np.zeros((len(pts), 3))
    for t in tris:
        nn = np.cross(t[1] - t[0], t[2] - t[0])
        a2 = float(np.linalg.norm(nn))
        n = nn / a2
        r = t[None, :, :] - pts[:, None, :]  # (M, 3 corners, 3)
        ln = np.linalg.norm(r, axis = 2)
        h = r[:, 0, :] @ n
        den = (ln[:, 0] * ln[:, 1] * ln[:, 2] + ln[:, 0] * np.einsum("mk,mk->m", r[:, 1], r[:, 2])
               + ln[:, 1] * np.einsum("mk,mk->m", r[:, 2], r[:, 0])
               + ln[:, 2] * np.einsum("mk,mk->m", r[:, 0], r[:, 1]))
        num = (np.einsum("mk,mk->m", r[:, 0], np.cross(r[:, 1], r[:, 2])) if numerator == "triple"
               else h * a2)
        omega = 2.0 * np.arctan2(num, den)
        s = np.zeros(len(pts))
        for i in range(3):
            j = (i + 1) % 3
            e = t[j] - t[i]
            el = float(np.linalg.norm(e))
            ne = np.cross(e, n) / el
            ab = ln[:, i] + ln[:, j]
            lg = np.log((ab + el) / (ab - el)) if edge == "ratio" else 2.0 * np.arctanh(el / ab)
            s += (r[:, i, :] @ ne) * lg
        br = s - h * omega
        u += 0.5 * h * br
        g -= br[:, None] * n[None, :]
    return u, g


# ----- the point-mass control -----


def point_mass(tris: F64, pts: F64) -> F64:
    """g (M, 3) of the whole mass at the body's centroid (a mass equal to its volume, density 1)."""
    v0 = tris[:, 0]
    vol = float(np.einsum("fk,fk->f", v0, np.cross(tris[:, 1], tris[:, 2])).sum() / 6.0)
    cen = (np.einsum("fk,fk->f", v0, np.cross(tris[:, 1], tris[:, 2]))[:, None]
           * (tris.sum(axis = 1)) / 24.0).sum(axis = 0) / vol
    d = cen[None, :] - pts
    return vol * d / np.linalg.norm(d, axis = 1)[:, None] ** 3


def inside(tris: F64, pts: F64) -> npt.NDArray[np.bool_]:
    """Winding number > ½ at each point (any closed mesh), by the solid angles' sum."""
    out = np.zeros(len(pts), dtype = bool)
    for s in range(0, len(pts), 2048):
        p = pts[s : s + 2048]
        a, b, c = (tris[:, i, None, :] - p[None] for i in range(3))
        la, lb, lc = (np.linalg.norm(x, axis = 2) for x in (a, b, c))
        num = np.einsum("nmk,nmk->nm", a, np.cross(b, c))
        den = (la * lb * lc + la * np.einsum("nmk,nmk->nm", b, c)
               + lb * np.einsum("nmk,nmk->nm", c, a) + lc * np.einsum("nmk,nmk->nm", a, b))
        out[s : s + 2048] = (2.0 * np.arctan2(num, den)).sum(axis = 0) / (4.0 * np.pi) > 0.5
    return out


def mascon(tris: F64, pts: F64, n: int, normalise: bool = False) -> tuple[F64, int]:
    """g (M, 3) of an n-per-longest-side lattice of point masses (a mascon), and its point count.

    The lattice tiles the body's bounding box with cells of the box's own aspect (so an axis-aligned
    box is tiled exactly); a cell whose centre is inside the mesh is a point of mass equal to its
    volume (with `normalise`, scaled to the mesh's exact volume). This is the standard mascon of Castalia and Eros studies, without any rounding in the
    sum to speak of: its error is the discretisation, which is what the control shows.
    """
    lo, hi = tris.reshape(-1, 3).min(axis = 0), tris.reshape(-1, 3).max(axis = 0)
    ext = hi - lo
    cnt = np.maximum(1, np.rint(n * ext / ext.max()).astype(int))
    cell = ext / cnt
    axes = [lo[k] + cell[k] * (np.arange(cnt[k]) + 0.5) for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing = "ij"), axis = -1).reshape(-1, 3)
    pm = grid[inside(tris, grid)]
    m = float(np.prod(cell))
    if normalise:  # scale the masses so that they sum to the mesh's exact volume
        v0 = tris[:, 0]
        m *= float(np.einsum("fk,fk->f", v0, np.cross(tris[:, 1], tris[:, 2])).sum() / 6.0) / (m * len(pm))
    g = np.zeros((len(pts), 3))
    for s in range(0, len(pm), 4096):
        d = pm[None, s : s + 4096, :] - pts[:, None, :]
        g += (d / np.linalg.norm(d, axis = 2)[:, :, None] ** 3).sum(axis = 1) * m
    return g, len(pm)


def to_json(x: object) -> object:
    """JSON-ready copy (numpy → lists)."""
    return json.loads(json.dumps(x, default = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
