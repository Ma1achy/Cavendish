"""A worked example for the suite: the Werner & Scheeres 1997 closed form in numpy (float64), on every
body and point, written in the results format `check.py` reads.  Needs numpy only.

    python example_numpy.py results-numpy.json            # the form as published (log of a ratio)
    python example_numpy.py results-numpy.json --artanh   # the edge logarithm as 2 artanh(l/(a+b))
    python check.py results-numpy.json --tol-far 1e-6

Without a near-edge rule this form is not finite on an edge or at a vertex and loses digits near an
edge; the checker reports exactly that. It is here to show the format and to give the suite a
second, independent user of its own data, not as a recommended implementation.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def field(tris: np.ndarray, pts: np.ndarray, artanh: bool) -> tuple[np.ndarray, np.ndarray]:
    """U (M,) and g = grad U (M, 3) of the closed mesh `tris` (F, 3, 3), outward, density 1, no G."""
    u = np.zeros(len(pts))
    g = np.zeros((len(pts), 3))
    for t in tris:
        nn = np.cross(t[1] - t[0], t[2] - t[0])
        a2 = np.linalg.norm(nn)
        n = nn / a2
        r = t[None] - pts[:, None]  # corners relative to the point, (M, 3, 3)
        ln = np.linalg.norm(r, axis = 2)
        h = r[:, 0] @ n  # signed distance from the point to the face's plane
        den = (ln[:, 0] * ln[:, 1] * ln[:, 2] + ln[:, 0] * (r[:, 1] * r[:, 2]).sum(1)
               + ln[:, 1] * (r[:, 2] * r[:, 0]).sum(1) + ln[:, 2] * (r[:, 0] * r[:, 1]).sum(1))
        omega = 2.0 * np.arctan2(h * a2, den)  # solid angle, numerator h * 2A
        s = np.zeros(len(pts))
        for i in range(3):
            j = (i + 1) % 3
            e = t[j] - t[i]
            el = np.linalg.norm(e)
            ab = ln[:, i] + ln[:, j]
            lg = 2.0 * np.arctanh(el / ab) if artanh else np.log((ab + el) / (ab - el))
            s += (r[:, i] @ (np.cross(e, n) / el)) * lg
        br = s - h * omega
        u += 0.5 * h * br
        g -= br[:, None] * n
    return u, g


def main() -> None:
    out = pathlib.Path(sys.argv[1])
    artanh = "--artanh" in sys.argv
    suite = json.loads((HERE / "suite.json").read_text(encoding = "utf-8"))
    res: dict = {"code": "Werner-Scheeres 1997 in numpy" + (", artanh edge" if artanh else ""), "bodies": {}}
    for name, body in suite["bodies"].items():
        tris = np.array(body["triangles"]).reshape(-1, 3, 3)
        pts = np.array([p["p"] for p in body["points"]])
        with np.errstate(all = "ignore"):
            u, g = field(tris, pts, artanh)
        res["bodies"][name] = {p["id"]: {"U": float(u[k]) if np.isfinite(u[k]) else None, "g": [float(x) for x in g[k]]}
                               for k, p in enumerate(body["points"])}
    out.write_text(json.dumps(res), encoding = "utf-8")


if __name__ == "__main__":
    main()
