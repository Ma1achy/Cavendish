"""An indicative calculation for Asenbaum et al. 2017 (arXiv:1610.03832, Fig. 3): NOT a reproduction.

    python3 asenbaum.py           # writes asenbaum.json

The paper gives: 7 lead bricks, 84 kg in all; Rb-87 Bragg interferometers with n = 20 photon momenta, T = 600 ms,
baseline L = 32 cm, launch height 8.45 m; the bricks "near the apex" about 25 cm from the atoms; the measured
change of gradiometer phase 1.0 rad (Fig. 3b: about 3.6 rad with the bricks, 2.6 without), no uncertainty
in the text. The bricks' size and position are NOT given: here they are standard 2 x 4 x 8 inch lead bricks
(5.08 x 10.16 x 20.32 cm, 11.34 g/cm^3: 7 of them weigh 84.7 kg, consistent with the 84 kg), laid side by side
(7 x 5.08 = 35.6 cm along the wall, 10.16 cm high, 20.32 cm deep) with the near face 25 cm from the axis, and the
vertical position read off the schematic (top 3 cm below the upper interferometer's lower arm at the apex): an
assumption, varied here over +-20 cm. The sign of the phase follows the engine's convention (Phi = phi_upper -
phi_lower with k up); the paper's convention is not stated.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import rosi_model as M

HERE = Path(__file__).resolve().parent
LEAD = 11_340.0
BRICK = (0.0508, 0.1016, 0.2032)  # m: thickness, height, depth
T, L, N, G = 0.600, 0.32, 20, 9.80


def bricks(top: float, near: float = 0.25, wall: float = 7) -> list[tuple[float, float, float, float, float, float]]:
    """Boxes (x0, x1, y0, y1, z0, z1) m: 7 bricks side by side along y, near face at x = near, top at z = top."""
    out = []
    for k in range(7):
        y0 = (k - 3.5) * BRICK[0]
        out.append((near, near + BRICK[2], y0, y0 + BRICK[0], top - BRICK[1], top))
    return out


def potential(boxes: list[tuple[float, float, float, float, float, float]], n: int = 14):
    """V/G of boxes of lead: the finite rod's potential integrated over each box's (x, y) section by Gauss-Legendre."""
    xg, wg = np.polynomial.legendre.leggauss(n)

    def pot(pts: M.F64, times: M.F64) -> M.F64:
        total = np.zeros(len(pts))
        for x0, x1, y0, y1, z0, z1 in boxes:
            xs = 0.5 * (x1 - x0) * xg + 0.5 * (x1 + x0)
            ys = 0.5 * (y1 - y0) * xg + 0.5 * (y1 + y0)
            ww = np.outer(wg, wg) * 0.25 * (x1 - x0) * (y1 - y0)
            dx = pts[:, 0:1, None] - xs[None, :, None]
            dy = pts[:, 1:2, None] - ys[None, None, :]
            s = np.hypot(dx, dy)
            a = (z0 - pts[:, 2])[:, None, None]
            b = (z1 - pts[:, 2])[:, None, None]
            rod = np.arcsinh(b / s) - np.arcsinh(a / s)
            total -= LEAD * (rod * ww[None]).sum(axis = (1, 2))
        return total
    return pot


def main() -> None:
    ins = M.F.Instrument(separation = L, half = T, launch = G * T, gravity = G, kicks = float(N),
                         wavelength = M.WAVELENGTH, floor = False, order = 10, panel = 0.05).symmetric()
    tau, w, zl, zu = M.F.nodes(ins)
    mid = np.argmin(abs(tau - T))
    # first-pulse height of the lower interferometer chosen so its arms' mid-height at T is z = 0
    lo = M.F.arms(ins)[0].rise(np.array([T]))[0]
    up = M.F.arms(ins)[1].rise(np.array([T]))[0]
    base = np.array([0.0, 0.0, -0.5 * (lo + up)])
    sep_arms = float(up - lo)
    upper_lower_arm = base[2] + L + lo
    print(f"arm separation at T {sep_arms * 100:.1f} cm (paper: 7.2 cm); launch u0 {ins.launch:.3f} m/s")
    rows = []
    for shift in np.arange(-0.20, 0.2001, 0.02):
        top = upper_lower_arm - 0.03 + shift
        phi = M.read(potential(bricks(top)), ins, base)
        rows.append({"shift_cm": round(float(shift) * 100, 1), "phase_rad": phi})
        print(f"slab top {top * 100:+7.1f} cm (schematic position {shift * 100:+5.1f} cm): phase {phi:+.4f} rad")
    best = [r for r in rows if abs(r["shift_cm"]) < 1e-9][0]["phase_rad"]
    out = {"arm_separation_at_T_cm": sep_arms * 100, "schematic_position_phase_rad": best, "paper_rad": 1.0,
           "scan": rows,
           "assumptions": "brick size, wall layout and vertical position are assumed (see module docstring)"}
    (HERE / "asenbaum.json").write_text(json.dumps(out, indent = 1))


if __name__ == "__main__":
    main()
