"""Figure for sections/lean.tex: measured rounding error of the numerator by form, against the
bounds proved in Stability.lean (data: rounding_check.json, from rounding_check.py).

Okabe-Ito colours, line style as a second cue, as the paper's other figures.
Run:  python3 figure.py   (writes ../../papers/polyhedral-gravity/sections/figures/lean-rounding.pdf)
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE.parent.parent / "papers" / "polyhedral-gravity" / "sections" / "figures"
BLUE, VERMILION, INK = "#0072B2", "#D55E00", "#222222"


def main():
    mpl.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "savefig.bbox": "tight"})
    rows = json.loads((HERE / "rounding_check.json").read_text())
    x = [r["R_over_s"] for r in rows]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.loglog(x, [r["mean_err_triple_form"] for r in rows], "o-", color=VERMILION, lw=1.2,
              ms=3.5, label=r"triple product $\mathbf{r}_1\cdot(\mathbf{r}_2\times\mathbf{r}_3)$")
    ax.loglog(x, [r["mean_err_rule_form"] for r in rows], "s-", color=BLUE, lw=1.2, ms=3.5,
              label=r"numerator rule $\mathbf{r}_1\cdot(\mathbf{e}_2\times\mathbf{e}_3)$")
    ax.loglog(x, [r["mean_bound_triple_form"] for r in rows], "--", color=VERMILION, lw=0.8,
              label=r"proved bound $32\varepsilon R^3$")
    ax.loglog(x, [r["mean_bound_rule_form"] for r in rows], "--", color=BLUE, lw=0.8,
              label=r"proved bound $32\varepsilon Rs^2$")
    ax.set_xlabel(r"$R/s$ (distance over face size, $R=1$)")
    ax.set_ylabel("absolute error of $N$ (mean of 2000)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    ax.grid(alpha=0.2, lw=0.4)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "lean-rounding.pdf")


main()
