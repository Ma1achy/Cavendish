"""Builds the benchmark suite `suite/suite.json`: the seven bodies, their points and 40-digit values.

    python make_suite.py          # about two minutes (mpmath)

Points per body: the oracle's 24 far points (3 directions x 8 distances, 1 ... 1000 m); five points
at 1e-2 ... 1e-10 m from the sharpest edge's midpoint, along the outward bisector; one point 1e-9 m
above the largest face's centre; and, for the two axis-aligned boxes, six points on and beside the
surface (face centre, a generic face point, an edge, a vertex, the face's plane outside, the edge's
line outside), whose reference is Nagy's corner sum at 40 digits, finite there.

References: the paper's Werner & Scheeres evaluation (`mp_reference.field`) at 40 digits on the f64
vertices (the same function and vertices as the oracle crate's fixtures). Two controls are run and
reported (criterion C1): the 24 far values equal the oracle's double-double to 1e-30, and every
extra value agrees between 40 and 60 digits to 1e-25.
"""

from __future__ import annotations

import json
import pathlib
import sys

import mpmath as mp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lib  # noqa: E402

DELTAS = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10)
OUT = lib.HERE / "suite" / "suite.json"


def sharpest_edge(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mesh edge whose two faces' normals differ most: its midpoint and outward bisector."""
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm /= np.linalg.norm(nrm, axis = 1)[:, None]
    seen: dict[tuple[tuple[float, ...], tuple[float, ...]], int] = {}
    best = (-1.0, np.zeros(3), np.zeros(3))
    for f, t in enumerate(tris):
        for i in range(3):
            a, b = tuple(t[i].tolist()), tuple(t[(i + 1) % 3].tolist())
            if (b, a) in seen:
                o = seen[(b, a)]
                ang = float(np.arccos(np.clip(nrm[f] @ nrm[o], -1.0, 1.0)))
                if ang > best[0] + 1e-12:
                    bis = nrm[f] + nrm[o]
                    best = (ang, 0.5 * (t[i] + t[(i + 1) % 3]), bis / np.linalg.norm(bis))
            seen[(a, b)] = f
    return best[1], best[2]


def surface_points(name: str) -> dict[str, list[float]]:
    lo, hi = lib.BOXES[name]
    if name == "cube_aligned":
        return {"surf-face-centre": [0.4, 0.0, 0.0], "surf-face-generic": [0.4, 0.13, -0.21],
                "surf-edge": [0.4, 0.4, 0.1], "surf-vertex": [0.4, 0.4, 0.4],
                "out-face-plane": [0.4, 0.9, 0.1], "out-edge-line": [0.4, 0.4, 0.9]}
    return {"surf-face-centre": [0.0, 0.0, 0.025], "surf-face-generic": [0.13, -0.21, 0.025],
            "surf-edge": [0.5, 0.1, 0.025], "surf-vertex": [0.5, 0.5, 0.025],
            "out-face-plane": [0.3, 0.9, 0.025], "out-edge-line": [0.5, 0.5, 0.4]}


def fmt(x: mp.mpf) -> str:
    return mp.nstr(x, 40, strip_zeros = False)


def main() -> None:
    far = lib.far_points()
    dist = np.repeat(lib.DISTANCES, 3)
    suite: dict[str, object] = {
        "convention": "density 1, no G; U = integral dV/r (m^2, positive); g = grad U (m, pointing at the mass); "
                      "frame x east, y north, z up; metres",
        "error": "|g - g_ref| / |g_ref| (vector norm); worst of the three directions per distance",
        "reference": "Werner and Scheeres 1997 face form at 40 significant digits on the f64 vertices "
                     "(docs/papers/polyhedral-gravity/scripts/mp_reference.py); on the surface of the two boxes, "
                     "Nagy's corner sum at 40 digits",
        "bodies": {}}
    worst_far, worst_extra = 0.0, 0.0
    for name in lib.BODIES:
        tris = lib.triangles(name)
        pts = [("far", f"far-R{dist[k]:g}-{k % 3}", far[k], float(dist[k])) for k in range(len(far))]
        m, d = sharpest_edge(tris)
        for delta in DELTAS:
            pts.append(("edge", f"edge-{delta:.0e}", m + delta * d, delta))
        area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis = 1)
        f = int(np.argmax(area))
        n = np.cross(tris[f, 1] - tris[f, 0], tris[f, 2] - tris[f, 0])
        n /= np.linalg.norm(n)
        pts.append(("face", "face-1e-09", tris[f].mean(axis = 0) + 1e-9 * n, 1e-9))
        box = name in lib.BOXES
        if box:
            for label, p in surface_points(name).items():
                pts.append(("surface", label, np.array(p), 0.0))
        rows = []
        o_u, o_g = lib.oracle_reference(name)
        for k, (kind, pid, p, scale) in enumerate(pts):
            on_surface = kind == "surface"
            if on_surface:
                lo, hi = lib.BOXES[name]
                mp.mp.dps = 40
                u, g = lib.mp_box(lo, hi, p)
                mp.mp.dps = 60
                u6, g6 = lib.mp_box(lo, hi, p)
            else:
                mp.mp.dps = 40
                u, g = lib.mp_field(tris, p)
                if kind != "far":
                    mp.mp.dps = 60
                    u6, g6 = lib.mp_field(tris, p)
            if kind == "far":
                gn = mp.sqrt(sum(x * x for x in o_g[k]))
                dev = max(abs(u / o_u[k] - 1), mp.sqrt(sum((g[i] - o_g[k][i]) ** 2 for i in range(3))) / gn)
                worst_far = max(worst_far, float(dev))
            else:
                gn = mp.sqrt(sum(x * x for x in g6))
                dev = max(abs(u / u6 - 1), mp.sqrt(sum((g[i] - g6[i]) ** 2 for i in range(3))) / gn)
                worst_extra = max(worst_extra, float(dev))
            mp.mp.dps = 40
            rows.append({"id": pid, "kind": kind, "scale": scale, "p": [float(x) for x in p],
                         "U": fmt(u), "g": [fmt(x) for x in g]})
        suite["bodies"][name] = {  # type: ignore[index]
            "triangles": [[float(x) for x in t.reshape(-1)] for t in tris],
            "axis_aligned_box": box, "convex": name in lib.CONVEX, "points": rows}
        print(f"{name:14s} {len(tris):5d} triangles, {len(rows)} points; "
              f"far vs oracle {worst_far:.1e}, extra 40 vs 60 digits {worst_extra:.1e}", flush = True)
    suite["checks"] = {"far_vs_oracle_double_double_max_relative": worst_far,
                       "extra_40_vs_60_digits_max_relative": worst_extra}
    OUT.write_text(json.dumps(suite, indent = 0), encoding = "utf-8")
    assert worst_far < 1e-30, f"far values differ from the oracle's by {worst_far:.1e}"
    assert worst_extra < 1e-25, f"extra values not converged: {worst_extra:.1e}"


if __name__ == "__main__":
    main()
