"""Levels of detail for a swaying tree read at a tower: pieces, one rigid piece, one point.

    python3 -I far_merge.py > results/far_merge.out.txt

Criteria C1 and C2 of `CRITERIA.md`. The reference is the first-order read of the whole point set moved by the
first bending mode (`sway_lib.harmonic`); the merges replace the motion by what a coarser level keeps:

    L1  one rigid piece turning about the base (the lean): u = (A_cm / z_cm) z x̂;
    L2  one point at the centre of mass moving as the centre of mass does (mass and first moment only);
    L0' the same point not moving (a merge with a fixed centre): the control of C2.

The ledger of a merge is the rigorous first-order bound of what it drops, `Σ m |u_i − u_c| G_i + |u_c| Σ m ‖D_i − D_c‖_w`
(`‖·‖_w` the flight-weighted norm of the gradient difference), which needs no second moments, only the pieces.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sway_lib as L  # noqa: E402
from signal_sizes import tree  # noqa: E402

FLIGHT = L.flight
TOLS = (1e-6, 1e-10)


def gradient_norm_sum(src: np.ndarray, centre: np.ndarray, m: np.ndarray) -> float:
    """`scale · Σ_i m_i Σ_n w_n ‖D_{n,i} − D_{n,c}‖`: the part of the ledger from the gradient's change over the tree."""
    tau, w, z_lo, z_up = FLIGHT.nodes(L.AION10)
    di = L._gradients(src, L.ORIGIN, z_lo, z_up, L.AION10.separation)
    dc = L._gradients(centre[None, :], L.ORIGIN, z_lo, z_up, L.AION10.separation)[:, 0, :]
    diff = np.linalg.norm(di - dc[:, None, :], axis = 2)
    return float(L.AION10.scale * np.einsum("n,ni,i->", w, diff, m))


def case(d: float, top: float, f: float = 0.4):
    src, m, phi = tree(d)
    u = np.zeros_like(src); u[:, 0] = phi * top
    full = L.harmonic(src, m, u, f)
    mass = m.sum()
    cm = (m[:, None] * src).sum(0) / mass
    ucm = (m * u[:, 0]).sum() / mass
    z_cm = cm[2]
    u1 = np.zeros_like(src); u1[:, 0] = ucm * src[:, 2] / z_cm                  # L1: rigid lean about the base (z = 0)
    l1 = L.harmonic(src, m, u1, f)
    u2 = np.zeros_like(src); u2[:, 0] = ucm                                    # L2 as a rigid translation of the same masses
    l2_trans = L.harmonic(src, m, u2, f)
    l2 = L.harmonic(cm[None, :], np.array([mass]), np.array([[ucm, 0.0, 0.0]]), f)   # L2: one point at the CM
    G = L.bound_gain(src)
    ledger = float(np.sum(m * np.abs(u[:, 0] - ucm) * G)) + abs(ucm) * gradient_norm_sum(src, cm, m)
    return abs(full), abs(full - l1), abs(full - l2), abs(full - l2_trans), ledger, ucm


def main() -> None:
    print("## C1 the merges of one tree (stem 1 470 kg, branches 400, foliage 55; 0.4 Hz; first mode), error against the full first-order read")
    for top in (0.6, 0.24, 0.06):
        print(f"\n   top amplitude {top} m (5 %, 2 %, 0.5 % of 12 m): centre of mass moves {case(20.0, top)[5]:.4f} m")
        print(f"   {'d (m)':>7s}{'full µrad':>13s}{'L1 lean err':>13s}{'L2 point err':>13s}{'L2 ledger':>13s}{'ledger/err':>12s}{'fixed-centre err (=full)':>26s}")
        rows = []
        for d in (5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 200.0, 400.0, 800.0):
            full, e1, e2, e2t, led, _ = case(d, top)
            rows.append((d, full, e1, e2, led))
            print(f"   {d:7.0f}{full * 1e6:13.4g}{e1 * 1e6:13.4g}{e2 * 1e6:13.4g}{led * 1e6:13.4g}{led / max(e2, 1e-30):12.1f}{full * 1e6:26.4g}")
        for tol in TOLS:
            for name, col in (("L1 one rigid piece", 2), ("L2 one point", 3), ("no motion at all (fixed centre)", 1)):
                ok = [r[0] for r in rows if r[col] <= tol]
                far = min(ok) if ok and all(r[col] <= tol for r in rows if r[0] >= min(ok)) else None
                print(f"   error ≤ {tol:g} rad for {name:<34s}: from d = {far if far is not None else '> 800'} m")
        led_ok = all(r[4] >= r[3] for r in rows)
        ratio = max(r[4] / max(r[3], 1e-30) for r in rows)
        print(f"   ledger ≥ error at every distance: {led_ok}; largest ledger/error {ratio:.0f} (the criterion's ≤ 1000: {'met' if ratio <= 1000 else 'MISSED'})")
    print("\n   the same four numbers for the 0.4 Hz leaf flutter alone: not merged (it is incoherent, §A4 of signal_sizes); at 1 Hz and 5 m it is 35 µrad, at 10 m 2.7 µrad")


if __name__ == "__main__":
    main()
