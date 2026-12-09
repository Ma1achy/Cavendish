"""Control for the control: the mascon sum of `lib.mascon` against Harmonica's `point_gravity` on the same
lattice and masses (aligned cube, 8 per side, nine far points). Prints the largest relative difference.

    python check_mascon.py        # a second
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lib  # noqa: E402

t = lib.triangles("cube_aligned")
p = lib.far_points()[[0, 1, 2, 9, 10, 11, 15, 16, 17]]
lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
ext = hi - lo
cnt = np.maximum(1, np.rint(8 * ext / ext.max()).astype(int))
cell = ext / cnt
axes = [lo[k] + cell[k] * (np.arange(cnt[k]) + 0.5) for k in range(3)]
grid = np.stack(np.meshgrid(*axes, indexing = "ij"), -1).reshape(-1, 3)
g1 = lib.mascon(t, p, 8)[0]
g2 = lib.harmonica_point(grid, np.full(len(grid), float(np.prod(cell))), p)
d = float(np.max(np.linalg.norm(g1 - g2, axis = 1) / np.linalg.norm(g1, axis = 1)))
print(f"mascon (numpy) against Harmonica point_gravity: largest relative difference {d:.1e}")
assert d < 1e-12
# control arm: a mass moved by 1e-3 of a cell must be seen
g3 = lib.harmonica_point(grid + np.array([1e-3 * cell[0], 0, 0]), np.full(len(grid), float(np.prod(cell))), p)
d3 = float(np.max(np.linalg.norm(g1 - g3, axis = 1) / np.linalg.norm(g1, axis = 1)))
print(f"control arm: the lattice shifted by 1e-3 of a cell is seen at {d3:.1e}")
assert d3 > 1e-9
