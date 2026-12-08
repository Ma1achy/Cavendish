"""When a swing can be seen, and whether a swing field makes the LOD pop (criteria D1, D2).

    python3 -I visible.py > results/visible.out.txt

D1: projected displacement `κ A s / d` pixels with `../lod-transitions.md` §10.1's constants (s = 1713 px at 1080 rows,
35° vertical field of view; κ = 1.41 at the corner of a 16:9 pane, 1.0 at the centre).
D2: two levels of one tree (voxels of 0.1 m and coarse cells of 0.8 m, each sampling the field at its own point)
move together within `(1 + L)×` the rest difference, L the field's Lipschitz constant.
"""

from __future__ import annotations

import math

import numpy as np

RNG = np.random.default_rng(8122026)
S, KAPPA = 1713.0, 1.41


def d1() -> None:
    print("## D1 the distance beyond which a swing of amplitude A is under τ pixels (τ = 1, the owner's 6 Dec rule; 0.5 for a margin)")
    print(f"   {'A (m)':>8s}{'what':>34s}{'d for 1 px, corner':>20s}{'centre':>9s}{'d for 0.5 px, corner':>22s}")
    for a, what in ((0.50, "tree top in a storm"), (0.10, "tree top, moderate wind"), (0.03, "leaf cluster flutter"),
                    (0.01, "pole tip, grass blade tip"), (0.003, "a building's sway (3 mm)")):
        print(f"   {a:8.3f}{what:>34s}{KAPPA * a * S:20.0f}{a * S:9.0f}{KAPPA * a * S / 0.5:22.0f}")
    print("   a bend of a tree top by 10 cm is a pixel at 240 m; the world's far bricks begin near that distance (§10.4): trunk sway cannot be dropped at the far march, only the leaf flutter can")


def tree_points(n: int) -> np.ndarray:
    pts = []
    while len(pts) < n:
        q = RNG.uniform(-1, 1, 3)
        if q @ q <= 1.0:
            pts.append([3.2 * q[0], 3.2 * q[1], 9.5 + 2.6 * q[2]])
    return np.array(pts)


def modal(x: np.ndarray, top: float, h: float = 12.0) -> np.ndarray:
    xi = np.clip(x[:, 2] / h, 0, 1)
    u = np.zeros_like(x); u[:, 0] = top * (1.5 * xi**2 - 0.5 * xi**3)
    return u


def flutter(x: np.ndarray, amp: float, cell: float = 0.15) -> np.ndarray:
    """A per-leaf random phase and direction (hash of the leaf's lattice cell): a field with no smoothness."""
    ij = np.floor(x / cell).astype(np.int64)
    h = (ij[:, 0] * 73856093) ^ (ij[:, 1] * 19349663) ^ (ij[:, 2] * 83492791)
    a = ((h % 100003) / 100003.0) * 2 * math.pi
    u = np.zeros_like(x); u[:, 0] = amp * np.cos(a); u[:, 1] = amp * np.sin(a)
    return u


def d2() -> None:
    print("\n## D2 the swap between two levels under sway: |u(x_coarse) − u(x_fine)| against the rest difference |x_coarse − x_fine|")
    pts = tree_points(40000)
    cell = 0.8
    key = np.floor(pts / cell).astype(np.int64)
    uniq, inv = np.unique(key, axis = 0, return_inverse = True)
    inv = inv.ravel()
    # a coarse cell's representative point: the mean of its fine points
    cent = np.zeros((len(uniq), 3)); cnt = np.bincount(inv)
    for c in range(3):
        cent[:, c] = np.bincount(inv, weights = pts[:, c]) / cnt
    for name, field in (("first bending mode, 0.5 m at the top", lambda x: modal(x, 0.5)),
                        ("first bending mode, 0.05 m at the top", lambda x: modal(x, 0.05)),
                        ("per-leaf flutter, 0.03 m (control)", lambda x: flutter(x, 0.03))):
        du = np.linalg.norm(field(pts) - field(cent[inv]), axis = 1)
        dx = np.linalg.norm(pts - cent[inv], axis = 1)
        ratio = du.max() / dx.max()
        lip = np.max(du[dx > 0.05] / dx[dx > 0.05])
        print(f"   {name:<40s}: largest |Δu| {du.max():.4f} m for rest differences up to {dx.max():.3f} m;"
              f" pair Lipschitz ratio (max over pairs further than 5 cm apart) {lip:.3f}; swap error multiplier 1 + L = {1 + lip:.3f}"
              f" ({'inside the 25 % dead band' if lip < 0.25 else 'OUTSIDE it'})")


if __name__ == "__main__":
    d1()
    d2()
