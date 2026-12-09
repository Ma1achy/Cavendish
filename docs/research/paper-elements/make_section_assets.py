"""Writes the section's tables (LaTeX) and copies its figures into docs/papers/polyhedral-gravity/sections/elements/.
Run after sweep.py, engine_linear.py, density_far.py, analyse_elements.py, analyse_density.py."""
import json
import math
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../../papers/polyhedral-gravity/sections/elements")
os.makedirs(OUT, exist_ok=True)
EPS = 2.0**-53
rod = json.load(open(os.path.join(HERE, "data/rod.json")))
sheet = json.load(open(os.path.join(HERE, "data/sheet.json")))
dens = json.load(open(os.path.join(HERE, "data/density.json")))
eng = json.load(open(os.path.join(HERE, "data/engine_linear.json")))


def tex(x):
    if x == 0 or not math.isfinite(x):
        return "--"
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def worst(rows, key, **flt):
    v = [r[key] for r in rows if key in r and math.isfinite(r[key]) and all(r.get(k) == x for k, x in flt.items())]
    return max(v) if v else float("nan")


axis = [r for r in rod if r["rod"] == "axis" and "U_err" in r]
gen = [r for r in rod if r["rod"] == "generic" and "U_err" in r]
ratio = lambda r, k: r[k] / (EPS * max(1.0, r["r_over_L"] / max(r["line_dist_over_L"], 1e-300)))
near_sheet = [r for r in sheet if (r["family"].startswith("on_") or r["d_over_diam"] <= 1) and not (r["family"] in ("above_edge", "above_vertex", "in_plane_outside_edge", "on_near_edge_1e-9", "on_edge_midpoint", "on_vertex") and r["d_over_diam"] < 1e-5) and r["family"] not in ("on_edge_midpoint", "on_vertex")]
far_sheet = [r for r in sheet if r["family"] == "generic" and r["R_over_diam"] == 1e6]
naive_near = [r for r in axis if r["family"] == "broadside" and abs(r["d_over_L"] - 1e-8) < 1e-12][0]["U_naive_err"]
naive_far = [r for r in axis if r["family"] == "generic" and r["d_over_L"] == 1e6][0]["U_naive_err"]

rows = [
    ("Rod, exact direction, $10^{-12}$--$10^{6}\\,L$", tex(worst(axis, "U_err")), tex(worst(axis, "g_err")), tex(worst(axis, "T_err")), f"{tex(naive_near)} at $10^{{-8}}L$; {tex(naive_far)} at $10^{{6}}L$"),
    ("Rod, rounded direction, error$/\\varepsilon r/d$", f"${max(ratio(r, 'U_err') for r in gen):.2f}$", f"${max(ratio(r, 'g_err') for r in gen):.2f}$", f"${max(ratio(r, 'T_err') for r in gen):.2f}$", "--"),
    ("Sheet, within one diameter and on it", tex(worst(near_sheet, "U_err")), tex(worst(near_sheet, "g_err")), "--", f"corner fan: {tex(max(r['omega_control_err'] for r in sheet if 'omega_control_err' in r and r['sheet'] == 'square' and r['family'] == 'above_centre'))}"),
    ("Sheet at $10^{6}$ diameters", tex(worst(far_sheet, "U_err")), tex(worst(far_sheet, "g_err")), "--", f"triple product: {tex(worst(far_sheet, 'U_control_err'))}"),
]
with open(os.path.join(OUT, "tab-rodsheet.tex"), "w") as f:
    f.write("\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{4.3cm}lll>{\\raggedright\\arraybackslash}p{4.6cm}@{}}\n\\toprule\n case & $U$ & $\\mathbf g$ & $T$ & control (textbook form)\\\\\n\\midrule\n")
    for r in rows:
        f.write(" & ".join(r) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

ratios = [10.0, 100.0, 1000.0, 1e4, 1e5, 1e6]
mx = lambda key, ra: max(r[key] for r in dens if abs(r["ratio"] - ra) / ra < 1e-9)
ex = lambda ra: max(r["engine_U_err"] for r in eng if abs(r["ratio"] - ra) / ra < 1e-9) if ra <= 1e4 else float("nan")
with open(os.path.join(OUT, "tab-density.tex"), "w") as f:
    f.write("\\begin{tabular}{@{}rllllll@{}}\n\\toprule\n & \\multicolumn{3}{c}{linear density} & \\multicolumn{3}{c}{quadratic density}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n $R/s$ & textbook & line class & engine & textbook & line class & series $L{=}10$\\\\\n\\midrule\n")
    for ra in ratios:
        f.write(f"$10^{{{int(round(math.log10(ra)))}}}$ & {tex(mx('textbook1', ra))} & {tex(mx('line1', ra))} & {tex(ex(ra))} & {tex(mx('textbook2', ra))} & {tex(mx('line2', ra))} & {tex(mx('series10_2', ra))}\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
for name in ("rod", "sheet", "density"):
    shutil.copy(os.path.join(HERE, f"figures/{name}.pdf"), os.path.join(OUT, f"elements-{name}.pdf"))
print("written to", os.path.abspath(OUT))
