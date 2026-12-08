"""Referee's check of Table 4's orders and the 1.5 m / 10 m ratios from data/cavendish/conv.json.

Criterion written first: every order printed in generated/rr-conv.tex equals the least-squares slope of
log(err) on log(h) over n = 8..64 (h = 1/n) from the raw errors to within 0.05, and the ratio range
quoted in section 4.3 ('50-10 000 times smaller at 10 m') contains every ratio of err(1.5 m)/err(10 m)
at n = 64. Control: a slope fitted on n = 32, 64 only must differ from the printed one by > 0.05 on
at least one row (so the check can tell fits apart).
"""
import json, pathlib, numpy as np
P = pathlib.Path(__file__).resolve().parents[2] / "papers" / "polyhedral-gravity"
d = json.load(open(P / "data" / "cavendish" / "conv.json"))
names = {"zero_one_raw": "0/1", "ss4": "sampled", "frac": "fill", "frac_cen": "fill+centroid", "frac_cen_q": "second moment"}
worst_dev, ctrl = 0, 0
ratios = {}
for body in ["cube_aligned", "cube", "icosahedron", "plate", "sphere"]:
    for dist in ("1.5", "10.0"):
        reps = d[body][dist]["real"]["reps"]
        for k, v in reps.items():
            n = np.array(v["n"], float); e = np.array(v["err"], float)
            s = -np.polyfit(np.log(1 / n), np.log(e), 1)[0] * -1  # slope of log e on log h
            s = np.polyfit(np.log(1 / n), np.log(e), 1)[0]
            worst_dev = max(worst_dev, abs(s - v["order"]))
            s2 = np.polyfit(np.log(1 / n[-2:]), np.log(e[-2:]), 1)[0]
            ctrl = max(ctrl, abs(s2 - v["order"]))
            ratios.setdefault((body, k), {})[dist] = e[-1]
print("worst |refit - stored order| = %.3f   control (last two pitches) differs by up to %.2f" % (worst_dev, ctrl))
rs = {k: v["1.5"] / v["10.0"] for k, v in ratios.items()}
print("1.5 m / 10 m ratio at n=64: min %.0f (%s)  max %.0f (%s)" % (min(rs.values()), min(rs, key=rs.get), max(rs.values()), max(rs, key=rs.get)))
for body in ["cube_aligned", "cube", "icosahedron", "plate", "sphere"]:
    print(body, {names[k[1]]: round(v) for k, v in rs.items() if k[0] == body})
# range of orders in the text
for k in names:
    for dist in ("1.5", "10.0"):
        o = [d[b][dist]["real"]["reps"][k]["order"] for b in ["cube_aligned", "cube", "icosahedron", "plate", "sphere"]]
        print(names[k], dist, "orders %.1f-%.1f" % (min(o), max(o)))
