"""Runs Fatiando a Terra 0.5's `prism` / `polyprism` on one aligned box (its own Python 3.11 + NumPy 1.26
environment, because the 2016 code needs them; see `README.md` here for the build).

    python fatiando_run.py <in.npz> <out.npy> <polyprism|prism>

`in.npz` holds `lo`, `hi` (3,) and `pts` (M, 3) in (east, north, up) metres. Writes g = ∇U (M, 3) for
`prism`, and only g_z (M,) for `polyprism` (NaN where the point is not above the top face), 
density 1, no G, same axes. Fatiando's axes are x north, y east, z down, its output mGal at SI
density; the deprecated NumPy aliases the old code uses (`numpy.float` ...) are restored first and
nothing else is patched.
"""

import sys

import numpy as np

for alias, typ in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, alias):
        setattr(np, alias, typ)
from fatiando import constants  # noqa: E402
from fatiando.gravmag import polyprism, prism  # noqa: E402
from fatiando.mesher import PolygonalPrism, Prism  # noqa: E402

d = np.load(sys.argv[1])
lo, hi, pts = d["lo"], d["hi"], d["pts"]
kind = sys.argv[3]
props = {"density": 1.0}
scale = 1.0 / (1e5 * constants.G)  # mGal → m/s², then no G (density 1 kg/m³)


def up(lo_: np.ndarray, hi_: np.ndarray, p_: np.ndarray) -> np.ndarray:
    """∂U/∂(third axis) at the points, the box in axes (a, b, c) = (east, north, up) of its own frame."""
    n, e, dn = p_[:, 1].copy(), p_[:, 0].copy(), -p_[:, 2].copy()  # x north, y east, z down
    if kind == "prism":
        return -prism.gz(n, e, dn, [Prism(lo_[1], hi_[1], lo_[0], hi_[0], -hi_[2], -lo_[2], props)]) * scale
    corners = [[lo_[1], lo_[0]], [hi_[1], lo_[0]], [hi_[1], hi_[0]], [lo_[1], hi_[0]]]  # (north, east), the order that gives attraction (checked)
    return -polyprism.gz(n, e, dn, [PolygonalPrism(corners, -hi_[2], -lo_[2], props)]) * scale


if kind == "prism":
    np.save(sys.argv[2], np.stack([up(np.roll(lo, -(k + 1)), np.roll(hi, -(k + 1)), np.roll(pts, -(k + 1), axis = 1))
                                   for k in range(3)], axis = 1))
else:
    # polyprism (Plouff 1976, Cython) has only the vertical component g_z, and is right only for points
    # above the prism's top: measured at points beside and below it, it is wrong (see paper-codes.md).
    # So: g_up where the point is above the top face, NaN elsewhere.
    g = up(lo, hi, pts)
    g[pts[:, 2] <= hi[2]] = np.nan
    np.save(sys.argv[2], g)
