"""Tables, figures and the criteria check from `errors.json` (written by `run_codes.py`).

    python analyse.py        # a few seconds; needs numpy and matplotlib

Writes, for the paper's proposed section (`docs/papers/polyhedral-gravity/sections/`):
    codes-far.tex, codes-near.tex, codes-slopes.tex    the tables (LaTeX tabular fragments)
    codes-far.pdf, codes-ablation.pdf                  the figures
and `summary.txt` here: every number the note quotes, and the verdict on each criterion in
`criteria.md`. Errors are |g - g_ref|/|g_ref| against the 40-digit values, worst of three directions
per distance.
"""

from __future__ import annotations

import json
import math
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
SECTIONS = HERE.parents[1] / "papers" / "polyhedral-gravity" / "sections"
E = json.loads((HERE / "errors.json").read_text(encoding = "utf-8"))
SUITE = json.loads((HERE / "suite" / "suite.json").read_text(encoding = "utf-8"))
DIST = (1.0, 1.5, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
EPS = 2.0 ** -52
SECTIONS.mkdir(parents = True, exist_ok = True)
out_lines: list[str] = []


def say(s: str = "") -> None:
    print(s)
    out_lines.append(s)


# code id → (short name for headers, long name, colour, marker, linestyle)
STYLE = {
    "cavendish":          ("Cavendish", "Cavendish (this form)", "#0072B2", "o", "-"),
    "ws_ratio_triple":    ("W\\&S", "Werner \\& Scheeres as published (numpy)", "#6e6e6e", "s", "-"),
    "ws_artanh_triple":   ("artanh, triple", "W\\&S, artanh edge, triple product", "#9a9a9a", "^", "--"),
    "ws_ratio_h2a":       ("ratio, $h2A$", "W\\&S, log ratio, $h_f2A_f$", "#b8b8b8", "v", "--"),
    "ws_artanh_h2a":      ("artanh, $h2A$", "W\\&S, artanh edge, $h_f2A_f$ (numpy)", "#56B4E9", "D", "-"),
    "esa":                ("ESA", "ESA polyhedral-gravity 3.4.1", "#D55E00", "s", "-"),
    "graply":             ("GraPly", "GraPly (Ren et al.)", "#CC79A7", "P", "-"),
    "harmonica_prism":    ("Harmonica", "Harmonica 0.7.0 prism", "#009E73", "^", "-"),
    "geoana_prism":       ("geoana prism", "geoana 0.9.0 prism", "#44aa99", "<", "-"),
    "fatiando_prism":     ("Fatiando prism", "Fatiando 0.5 prism", "#E69F00", "v", "-"),
    "fatiando_polyprism": ("Fatiando polyprism ($g_z$)", "Fatiando 0.5 polyprism", "#8c564b", "X", "-"),
    "point_mass":         ("point mass", "point mass at the centroid", "#000000", "", ":"),
    "mascon_32_norm":     ("mascon $32^3$", "mascon, 32 per side, mass-normalised", "#000000", "", "--"),
}


def worst_by_R(code: str, body: str) -> dict[float, float]:
    d = E[code]["errors"].get(body, {}).get("far")
    if d is None:
        return {}
    out: dict[float, float] = {}
    for pid, v in d["by_id"].items():
        r = float(pid.split("-")[1][1:])
        out[r] = max(out.get(r, 0.0), v["g"])
    return out


def point_err(code: str, body: str, kind: str, pid: str) -> float | None:
    d = E[code]["errors"].get(body, {}).get(kind)
    if d is None or pid not in d["by_id"]:
        return None
    return d["by_id"][pid]["g"]


def sci(x: float | None) -> str:
    if x is None:
        return "---"
    if not math.isfinite(x):
        return "NaN"
    if x == 0.0:
        return "$0$"
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def slope(code: str, body: str, lo: float = 10.0) -> float | None:
    w = {r: v for r, v in worst_by_R(code, body).items() if r >= lo and v > 0 and math.isfinite(v)}
    if len(w) < 3:
        return None
    x, y = np.log10(list(w)), np.log10(list(w.values()))
    return float(np.polyfit(x, y, 1)[0])


# ---------------------------------------------------------------- tables
FAR_CODES = ["cavendish", "ws_ratio_triple", "esa", "graply", "harmonica_prism", "geoana_prism", "fatiando_prism",
             "fatiando_polyprism", "mascon_32_norm"]
BODIES = [("cube_aligned", "aligned cube (12)"), ("plate_aligned", "aligned plate (12)"),
          ("sphere", "icosphere (1\\,280)"), ("stellated", "stellated (60)")]


def far_table() -> str:
    head = " & ".join(["body (triangles)", "$R$ (m)"] + [STYLE[c][0] for c in FAR_CODES])
    rows = ["\\begin{tabular}{ll" + "r" * len(FAR_CODES) + "}", "\\toprule", head + " \\\\", "\\midrule"]
    for body, label in BODIES:
        for k, r in enumerate((1.5, 10.0, 100.0, 1000.0)):
            cells = [label if k == 0 else "", f"{r:g}"]
            for c in FAR_CODES:
                cells.append(sci(worst_by_R(c, body).get(r)))
            rows.append(" & ".join(cells) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows)


NEAR_ROWS = [("edge", f"edge-{d:.0e}", f"{d:g} m from an edge") for d in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10)] + [
    ("face", "face-1e-09", "$10^{-9}$ m above a face"),
    ("surface", "surf-face-centre", "face centre, on it"), ("surface", "surf-face-generic", "on a face"),
    ("surface", "surf-edge", "on an edge"), ("surface", "surf-vertex", "at a vertex"),
    ("surface", "out-face-plane", "in a face's plane, outside"), ("surface", "out-edge-line", "on an edge's line, outside")]
NEAR_CODES = ["cavendish", "ws_ratio_triple", "esa", "graply", "harmonica_prism", "geoana_prism", "fatiando_prism"]


def near_table(body: str = "cube_aligned") -> str:
    head = " & ".join(["point"] + [STYLE[c][0] for c in NEAR_CODES])
    rows = ["\\begin{tabular}{l" + "r" * len(NEAR_CODES) + "}", "\\toprule", head + " \\\\", "\\midrule"]
    for kind, pid, label in NEAR_ROWS:
        rows.append(" & ".join([label] + [sci(point_err(c, body, kind, pid)) for c in NEAR_CODES]) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows)


SLOPE_CODES = ["cavendish", "ws_ratio_triple", "ws_artanh_triple", "ws_ratio_h2a", "ws_artanh_h2a", "esa", "graply",
               "harmonica_prism", "geoana_prism", "fatiando_prism"]


def slope_table() -> str:
    cols = [("cube_aligned", "aligned cube"), ("plate_aligned", "aligned plate"), ("sphere", "icosphere"),
            ("stellated", "stellated")]
    rows = ["\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule",
            " & ".join(["code"] + [c[1] for c in cols]) + " \\\\", "\\midrule"]
    for c in SLOPE_CODES:
        cells = [STYLE[c][1]]
        for b, _ in cols:
            s = slope(c, b)
            cells.append("---" if s is None else f"{s:.1f}")
        rows.append(" & ".join(cells) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows)


# ---------------------------------------------------------------- figures
def style_axes(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which = "major", lw = 0.4, color = "#dddddd")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_far(ax: plt.Axes, body: str, codes: list[str], title: str) -> None:
    style_axes(ax)
    rr = np.array(DIST)
    ax.plot(rr, EPS * rr ** 2, color = "#bbbbbb", lw = 0.8, ls = (0, (1, 2)))
    ax.plot(rr, EPS * rr ** 3, color = "#bbbbbb", lw = 0.8, ls = (0, (4, 2)))
    if body == "cube_aligned":
        ax.text(300, EPS * 300 ** 2 * 0.35, "$\\varepsilon(R/s)^2$", fontsize = 6, color = "#888888", ha = "right")
        ax.text(60, EPS * 60 ** 3 * 2.2, "$\\varepsilon(R/s)^3$", fontsize = 6, color = "#888888", ha = "right")
    for c in codes:
        w = worst_by_R(c, body)
        if not w:
            continue
        x = np.array(sorted(w))
        y = np.maximum([w[r] for r in x], 1e-17)
        _, name, col, mk, ls = STYLE[c]
        ax.plot(x, y, color = col, marker = mk or None, ms = 3.5, lw = 1.2 if c != "cavendish" else 1.8,
                ls = ls, label = name.replace("\\&", "&").replace("$", "").replace("\\", ""))
    ax.set_title(title, fontsize = 8, loc = "left")
    ax.set_ylim(1e-17, 3)
    ax.set_xlabel("distance $R$ from the centre (m)", fontsize = 7)
    ax.tick_params(labelsize = 7)


def figure_far() -> None:
    codes = ["cavendish", "ws_ratio_triple", "esa", "graply", "harmonica_prism", "geoana_prism", "fatiando_prism",
             "fatiando_polyprism", "point_mass", "mascon_32_norm"]
    fig, axs = plt.subplots(2, 2, figsize = (7.2, 5.6), constrained_layout = True)
    plot_far(axs[0, 0], "cube_aligned", codes, "(a) aligned cube, 0.8 m, 12 triangles")
    plot_far(axs[0, 1], "plate_aligned", codes, "(b) aligned plate, 1 m $\\times$ 5 cm")
    plot_far(axs[1, 0], "sphere", codes, "(c) icosphere, 1280 triangles")
    ax = axs[1, 1]
    style_axes(ax)
    deltas = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10)
    for c in ["cavendish", "ws_ratio_triple", "esa", "graply", "harmonica_prism", "geoana_prism", "fatiando_prism"]:
        y = [point_err(c, "cube_aligned", "edge", f"edge-{d:.0e}") for d in deltas]
        y = [1.0 if (v is None or not math.isfinite(v)) else max(v, 1e-17) for v in y]
        _, name, col, mk, ls = STYLE[c]
        ax.plot(deltas, y, color = col, marker = mk or None, ms = 3.5, ls = ls, lw = 1.2 if c != "cavendish" else 1.8)
    ax.set_title("(d) aligned cube, distance $\\delta$ from an edge", fontsize = 8, loc = "left")
    ax.set_xlabel("$\\delta$ (m)", fontsize = 7)
    ax.set_ylim(1e-17, 3)
    ax.tick_params(labelsize = 7)
    for a in axs.ravel():
        a.set_ylabel("relative error of $\\mathbf{g}$", fontsize = 7)
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc = "outside lower center", ncol = 3, fontsize = 6.5, frameon = False)
    fig.savefig(SECTIONS / "codes-far.pdf")
    plt.close(fig)


def figure_ablation() -> None:
    fig, axs = plt.subplots(1, 2, figsize = (7.2, 2.9), constrained_layout = True)
    codes = ["ws_ratio_triple", "ws_artanh_triple", "ws_ratio_h2a", "ws_artanh_h2a", "cavendish"]
    for ax, body, title in ((axs[0], "cube_aligned", "(a) aligned cube"), (axs[1], "sphere", "(b) icosphere, 1280 triangles")):
        plot_far(ax, body, codes, title)
        ax.set_ylabel("relative error of $\\mathbf{g}$", fontsize = 7)
    labels = {"ws_ratio_triple": "ratio log, triple product", "ws_artanh_triple": "artanh log, triple product",
              "ws_ratio_h2a": "ratio log, $h_f2A_f$", "ws_artanh_h2a": "artanh log, $h_f2A_f$ (numpy)",
              "cavendish": "Cavendish (Rust, same form)"}
    h, _ = axs[0].get_legend_handles_labels()
    fig.legend(h, [labels[c] for c in codes], loc = "outside lower center", ncol = 3, fontsize = 6.5, frameon = False)
    fig.savefig(SECTIONS / "codes-ablation.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- criteria
def criteria() -> None:
    say("== criteria (criteria.md) ==")
    # C2
    for code in ("esa", "graply", "fatiando_prism", "fatiando_polyprism", "harmonica_prism", "geoana_prism", "cavendish"):
        worst = 0.0
        which = ""
        for body in SUITE["bodies"]:
            for r, v in worst_by_R(code, body).items():
                if r <= 3.0 and v > worst:
                    worst, which = v, f"{body} R={r:g}"
        say(f"C2 {code:20s} worst near (R<=3) {worst:.1e} at {which}: {'ok' if worst <= 1e-12 else 'FAIL'} (1e-12)")
    # C3
    say("C3 fitted slope of log10 error against log10 R over 10..1000 m")
    for code in SLOPE_CODES:
        say(f"   {code:20s} " + "  ".join(f"{b}={slope(code, b):.2f}" for b in SUITE["bodies"]
                                         if slope(code, b) is not None))
    # C4
    say("C4 ablation, error of g at R=100 and 1000 m (worst of three directions)")
    for code in ("ws_ratio_triple", "ws_artanh_triple", "ws_ratio_h2a", "ws_artanh_h2a", "cavendish"):
        say(f"   {code:20s} " + "  ".join(f"{b} {worst_by_R(code, b)[100.0]:.1e}/{worst_by_R(code, b)[1000.0]:.1e}"
                                         for b in ("cube_aligned", "sphere")))
    d = max(abs(worst_by_R("cavendish", b)[r] - worst_by_R("ws_artanh_h2a", b)[r])
            for b in SUITE["bodies"] for r in DIST if r <= 1.5)
    say(f"   Rust against numpy at R<=1.5: largest difference of the two errors {d:.1e}")
    # C5
    say("C5 controls: error at R=1.5 and R=100 m")
    for code in ("point_mass", "mascon_4", "mascon_8", "mascon_16", "mascon_32", "mascon_4_norm", "mascon_32_norm"):
        say(f"   {code:16s} " + "  ".join(f"{b} {worst_by_R(code, b)[1.5]:.0e}/{worst_by_R(code, b)[100.0]:.0e}"
                                          for b in SUITE["bodies"]))
    # C6
    say("C6 near edge and surface (bar 1e-9)")
    for code in ("cavendish", "ws_ratio_triple", "ws_artanh_h2a", "esa", "graply", "harmonica_prism", "geoana_prism", "fatiando_prism"):
        parts = []
        for kind in ("edge", "face", "surface"):
            vals = [E[code]["errors"][b][kind]["worst_g"] for b in SUITE["bodies"]
                    if b in E[code]["errors"] and kind in E[code]["errors"][b]]
            if vals:
                v = max(vals)
                parts.append(f"{kind} {v:.1e}{'' if v <= 1e-9 else ' FAIL'}")
        say(f"   {code:18s} " + "; ".join(parts))


def main() -> None:
    (SECTIONS / "codes-far.tex").write_text(far_table() + "\n", encoding = "utf-8")
    (SECTIONS / "codes-near.tex").write_text(near_table() + "\n", encoding = "utf-8")
    (SECTIONS / "codes-slopes.tex").write_text(slope_table() + "\n", encoding = "utf-8")
    figure_far()
    figure_ablation()
    criteria()
    (HERE / "summary.txt").write_text("\n".join(out_lines) + "\n", encoding = "utf-8")


if __name__ == "__main__":
    main()
