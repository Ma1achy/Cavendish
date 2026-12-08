"""E1 and E2: the script against `cav run` (engine.json from run_engine.py), and the prisms against the cylinder.

    python3 crosscheck.py            # writes crosscheck.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import rosi_model as M

HERE = Path(__file__).resolve().parent


def main() -> None:
    eng = json.loads((HERE / "engine.json").read_text(encoding = "utf-8"))
    ph = eng["phase_rad"]
    g = M.F.BIG_G  # the engine's G (CODATA 2018): both sides at the same G
    cases = {"cyl": {}, "cyl-pi7": {"pi_before": 0.007}, "cyl-out1mm": {"radial": 0.001}}
    out: dict[str, object] = {"engine_revision": eng["engine_revision"]}
    worst = 0.0
    base: dict[str, float] = {}
    rows = {}
    for name, kw in cases.items():
        c, f = M.read_cf(g_big = g, **kw)
        e = ph[name]
        d = max(abs(c - e["C"]), abs(f - e["F"]), abs((c - f) - e["C-F"]))
        worst = max(worst, d)
        rows[name] = {"python_C": c, "python_F": f, "python_C-F": c - f, "engine_C": e["C"], "engine_F": e["F"],
                      "engine_C-F": e["C-F"], "max_abs_diff_rad": d}
        base[name] = c - f
        print(f"E1 {name:11s} python C-F {c - f:+.12f}  engine {e['C-F']:+.12f}  max |diff| {d:.2e}")
    c2, f2 = M.read_cf(g_big = g, rule = M.DiscRule(36, 80))
    rows["cyl"]["python_C-F_finer_disc_rule"] = c2 - f2
    ctrl_pi = abs(base["cyl-pi7"] - base["cyl"])
    ctrl_out = abs(base["cyl-out1mm"] - base["cyl"])
    out["E1"] = {"rows": rows, "worst_diff_rad": worst, "tolerance_rad": 1e-9,
                 "control_pi_1ms_rad": ctrl_pi, "control_radial_1mm_rad": ctrl_out,
                 "pass": bool(worst <= 1e-9 and ctrl_pi >= 1e-7 and ctrl_out >= 1e-7),
                 "disc_rule_change_rad": abs((c2 - f2) - base["cyl"])}
    print(f"E1 worst {worst:.2e} rad (tolerance 1e-9); controls {ctrl_pi:.2e} (π 1 ms), {ctrl_out:.2e} (1 mm out); "
          f"finer disc rule moves the script by {abs((c2 - f2) - base['cyl']):.1e}")
    cyl = ph["cyl"]["C-F"]
    ns = [8, 16, 32, 64, 128, 256]
    errs = {n: ph[f"poly{n}"]["C-F"] - cyl for n in ns}
    ratios = [abs(errs[a] / errs[b]) for a, b in zip(ns[:-1], ns[1:])]
    heavy = ph["poly64-heavy"]["C-F"] - cyl

    def polar(n: int) -> float:
        t = 2 * math.pi / n
        return (2 * math.pi / (n * math.sin(t))) * (2 + math.cos(t)) / 3 - 1.0

    out["E2"] = {"error_rad": {str(n): errs[n] for n in ns}, "ratios_per_doubling": ratios,
                 "slope_criterion_as_written_ratio_4_pm_25pct": bool(all(3.0 <= r <= 5.0 for r in ratios[:3])),
                 "bound_N64_63urad": bool(abs(errs[64]) <= 63e-6), "bound_N256_1urad": bool(abs(errs[256]) <= 1e-6),
                 "control_heavy_N64_error_rad": heavy, "control_misses_63urad": bool(abs(heavy) > 63e-6),
                 "polar_moment_ratio_minus_1_equal_area": {str(n): polar(n) for n in ns}}
    for n in ns:
        print(f"E2 N={n:4d}  C-F error {errs[n]:+.3e} rad   polar-moment ratio - 1 = {polar(n):+.2e}")
    print("E2 ratios per doubling:", [f"{r:.1f}" for r in ratios], "| heavy control error", f"{heavy:+.2e}")
    (HERE / "crosscheck.json").write_text(json.dumps(out, indent = 1))


if __name__ == "__main__":
    main()
