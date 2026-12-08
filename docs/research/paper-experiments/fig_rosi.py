"""The figure and table of the proposed section (docs/papers/polyhedral-gravity/sections/experiments*).

    python3 fig_rosi.py     # needs engine.json, crosscheck.json, reproduce.json (run the other scripts first)

Panel (a): the gravity gradient on the tube's axis from the cylinders (with Earth's, 3.11e-6 s^-2 as the paper
measured it), configurations C and F, and where the four arms of the two interferometers are (cf. the
paper's Fig. 1). Panel (b): the C - F error of the equal-area N-gonal prisms against the exact cylinder.
Panel (c): the model against the paper's value and what the text leaves unfixed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import rosi_model as M

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper-flight-phase"))
import style as S  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "papers" / "polyhedral-gravity" / "sections" / "experiments"
R = M.ROSI
EARTH_GRADIENT = 3.11e-6  # s^-2, measured by the paper's own interferometer (Methods)


def gradient(cfg: str, z: np.ndarray) -> np.ndarray:
    """Upward acceleration's vertical derivative on the axis from the cylinders, s^-2 (G = the paper's)."""
    pot = M.cylinder_potential(M.cylinders(cfg), R.radius, R.height, R.density)
    h = 2e-3
    pts = np.zeros((len(z), 3))
    out = []
    for dz in (-h, 0.0, +h):
        p = pts.copy()
        p[:, 2] = z + dz
        out.append(pot(p, np.zeros(len(z))))
    v_minus, v0, v_plus = out
    d2v = (v_plus - 2.0 * v0 + v_minus) / h**2  # d^2 (V/G) / dz^2
    return -R.g_paper * d2v  # a_z = -dV/dz, so da_z/dz = -V''


def main() -> None:
    S.apply()
    eng = json.loads((HERE / "engine.json").read_text(encoding = "utf-8"))["phase_rad"]
    rep = json.loads((HERE / "reproduce.json").read_text(encoding = "utf-8"))
    OUT.mkdir(parents = True, exist_ok = True)
    fig, (a, b, c) = plt.subplots(1, 3, figsize = (7.0, 2.5), gridspec_kw = {"width_ratios": [1.25, 1.0, 1.15]})
    # (a)
    z = np.linspace(-0.30, 0.66, 241)
    for cfg, col, at in (("C", S.BLUE, (41.0, 5.4)), ("F", S.VERMILION, (6.0, 5.8))):
        a.plot(z * 100, (gradient(cfg, z) + EARTH_GRADIENT) * 1e6, color = col)
        a.annotate(cfg, at, color = col, fontsize = 8, ha = "center", fontweight = "bold")
    ins = M.instrument()
    tau, w, zl, zu = M.F.nodes(ins)
    z0 = M.base_height()
    for k, (lo, hi) in enumerate(((z0 + zl, z0 + zu), (z0 + R.separation + zl, z0 + R.separation + zu))):
        top = max(lo.max(), hi.max()) * 100
        bot = min(lo.min(), hi.min()) * 100
        a.plot([bot, top], [-0.5, -0.5], color = S.INK, lw = 3.0, solid_capstyle = "butt")
        a.annotate("lower" if k == 0 else "upper", (0.5 * (bot + top), -0.5), textcoords = "offset points",
                   xytext = (0, 4), ha = "center", fontsize = 6.5)
    a.axhline(0, color = S.INK2, lw = 0.6)
    a.set_xlabel("height above the lower apogee (cm)")
    a.set_ylabel(r"$\partial a_z/\partial z$ on the axis ($10^{-6}$ s$^{-2}$)")
    a.set_ylim(-3.2, 6.6)
    a.set_title("(a) gradient the atoms see", fontsize = 8, loc = "left")
    # (b)
    ns = [8, 16, 32, 64, 128, 256]
    cyl = eng["cyl"]["C-F"]
    err = [abs(eng[f"poly{n}"]["C-F"] - cyl) for n in ns]
    b.loglog(ns, err, "o-", color = S.BLUE, label = "prisms")
    b.loglog(ns, [err[0] * (ns[0] / n) ** 4 for n in ns], "--", color = S.INK2, lw = 0.9, label = r"$N^{-4}$")
    b.axhline(63e-6, color = S.VERMILION, lw = 0.9)
    b.annotate("experiment: 63 µrad", (10, 63e-6), textcoords = "offset points", xytext = (0, 3),
               fontsize = 6.5, color = S.VERMILION)
    b.set_ylim(3e-11, 3e-4)
    b.set_xlabel("sides $N$ of the prism")
    b.set_ylabel(r"$|\Delta\Phi_{C-F}-\Delta\Phi_{\rm cyl}|$ (rad)")
    b.set_xticks(ns)
    b.set_xticklabels([str(n) for n in ns])
    b.minorticks_off()
    b.legend(loc = "lower left", handlelength = 1.2, fontsize = 6.5)
    b.set_title("(b) polyhedral cylinders", fontsize = 8, loc = "left")
    # (c)
    cloud = abs(rep["E3"]["cloud_average_C-F_rad"])
    tgt = R.target
    off = (cloud / tgt - 1.0) * 1e6
    bands = [("cylinder mass\n('about 516 kg')", 1.0 / 516.0 * 0.5 * 1e6), ("'97.0 %' share", 0.05 / 97.0 * 1e6),
             ("apogee height\n±1 mm", 977.0), ("experiment\n(150 ppm)", 150.0)]
    for i, (lab, half) in enumerate(bands):
        c.barh(i, 2 * half, left = -half, color = S.SKY, height = 0.55)
        c.text(half + 60, i, lab, va = "center", fontsize = 6.5)
    c.axvline(0, color = S.INK2, lw = 0.7)
    c.plot([off], [len(bands) - 0.35 + 0.7], marker = "v", color = S.VERMILION, ms = 6, clip_on = False)
    c.annotate("Cavendish", (off, len(bands) + 0.35), textcoords = "offset points", xytext = (0, 3), ha = "center",
               fontsize = 6.5, color = S.VERMILION)
    c.set_ylim(-0.6, len(bands) + 0.6)
    c.set_xlim(-2300, 4300)
    c.set_yticks([])
    c.set_xlabel("(model − paper) / paper (ppm)")
    c.grid(axis = "y", visible = False)
    c.set_title("(c) against the published value", fontsize = 8, loc = "left")
    fig.tight_layout()
    fig.savefig(OUT / "rosi.pdf")
    fig.savefig(HERE / "rosi.png", dpi = 200)
    print("figure written; Cavendish is", f"{off:+.0f}", "ppm from the target")


if __name__ == "__main__":
    main()
