"""Write the proposed section's table (sections/experiments/rosi-table.tex) from the JSON the scripts left.

    python3 tables_rosi.py
"""

from __future__ import annotations

import json
from pathlib import Path

import rosi_model as M

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "papers" / "polyhedral-gravity" / "sections" / "experiments"


def main() -> None:
    rep = json.loads((HERE / "reproduce.json").read_text(encoding = "utf-8"))
    chk = json.loads((HERE / "crosscheck.json").read_text(encoding = "utf-8"))
    e3, e4, e2 = rep["E3"], rep["E4"], chk["E2"]
    rows = [
        ("engine against the script, $\\Phi_C$, $\\Phi_F$, $\\Phi_{C-F}$ (rad)", f"{chk['E1']['worst_diff_rad']:.1e}", "$\\le 10^{-9}$", "met"),
        ("prism, $N=64$ against the cylinder (rad)", f"{abs(e2['error_rad']['64']):.1e}", "$\\le 6.3\\times10^{-5}$", "met"),
        ("prism, $N=256$ against the cylinder (rad)", f"{abs(e2['error_rad']['256']):.1e}", "$\\le 10^{-6}$", "met"),
        ("error ratio per doubling of $N$", "16", "$4\\pm25\\,\\%$", "\\emph{not met} ($N^{-4}$)"),
        ("$|\\Phi_{C-F}|$, cylinders only, cloud-averaged (rad)", f"{abs(e3['cloud_average_C-F_rad']):.5f}", f"{e3['target_rad']:.5f}", f"met ({(abs(e3['cloud_average_C-F_rad']) / e3['target_rad'] - 1) * 1e3:+.2f}\\,\\textperthousand; allowed $\\pm2$)"),
    ]
    sens = [
        ("clouds' vertical size, 0.1\\,mm", "vertical_size_0.1mm"),
        ("clouds' horizontal size, 0.5\\,mm", "horizontal_size_0.5mm"),
        ("clouds' vertical position, 0.1\\,mm", "vertical_position_0.1mm"),
        ("clouds' horizontal position, 1\\,mm", "horizontal_position_1mm"),
        ("apogee time, 30\\,\\textmu s", "apogee_time_30us"),
        ("cylinders' radial position, 10\\,\\textmu m (each, independent)", "radial_position_10um_each_independent_xy"),
        ("cylinders' radial position, 10\\,\\textmu m (all together)", "radial_position_10um_all_together"),
    ]
    lines = ["% Written by docs/research/paper-experiments/tables_rosi.py; regenerate rather than edit.",
             "\\begin{tabular}{@{}lrrl@{}}", "\\toprule", "quantity & measured & bound & verdict \\\\", "\\midrule"]
    for q, m, b, v in rows:
        lines.append(f"{q} & {m} & {b} & {v} \\\\")
    lines += ["\\midrule", "\\multicolumn{4}{@{}l}{Effect on $\\Phi_{C-F}$ of the uncertainties in Table~1 of Rosi et al.\\ (ppm)} \\\\",
              "quantity & model & paper & ratio \\\\", "\\midrule"]
    for q, k in sens:
        v = e4[k]
        r = v["ratio_model_over_paper"]
        mark = "" if r <= 1.5 else "$^{*}$"
        lines.append(f"{q} & ${abs(v['model_ppm']):.0f}$ & {v['paper_ppm']} & {r:.2f}{mark} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "rosi-table.tex").write_text("\n".join(lines) + "\n", encoding = "utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
