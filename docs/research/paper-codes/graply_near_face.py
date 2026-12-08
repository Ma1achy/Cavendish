"""GraPly and ESA at heights 1e-7 ... 1e-11 m above the centre of the largest triangle of three bodies,
against 40 digits: the scan behind the note's §3.3 (GraPly's isolated failure at 1e-9 m).

    GRAPLY=<binary> python graply_near_face.py        # seconds; result in graply_near_face.txt
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lib  # noqa: E402

HEIGHTS = (1e-7, 3e-8, 1e-8, 3e-9, 1e-9, 3e-10, 1e-10, 3e-11, 1e-11)
print("body, height (m): relative error of g, GraPly / ESA")
for name in ("plate", "cube", "cube_aligned"):
    t = lib.triangles(name)
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis = 1)
    f = int(np.argmax(area))
    n = np.cross(t[f, 1] - t[f, 0], t[f, 2] - t[f, 0])
    n /= np.linalg.norm(n)
    c = t[f].mean(axis = 0)
    for h in HEIGHTS:
        p = (c + h * n)[None]
        ref = lib.mp_field(t, p[0])[1]
        eg = lib.rel_err_g(lib.graply(t, p)[0], ref)
        ee = lib.rel_err_g(lib.esa(t, p)[1][0], ref)
        print(f"{name:13s} {h:7.0e}: {eg:9.1e} / {ee:9.1e}")
