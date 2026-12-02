"""Fig. 3 of Carlton & McCabe 2023: the continuous curves, the trajectory traces, the extremes and the checks D1-D3.

    python3 -I fig3_curves.py path/to/2308.10731.pdf        (writes fig3_curves.json, prints the checks)

Reads the same vector paths as `digitise_fig3.py` (grey = the phase curve, coloured lines in the lower panels =
the distance traces). The criteria D1-D3 are in CRITERIA.md.
"""
import json
import sys

import numpy as np
import pdfplumber

page = pdfplumber.open(sys.argv[1]).pages[5]
X0, X40 = 94.47, 218.43


def t_of(x):
    return (x - X0) / (X40 - X0) * 40.0


# panel calibrations: ((value, y_pt) at two ticks) from the tick lines; the car and rat D panels from their labels
PHASE = {"lift": ((0.75, 55.75), (-1.5, 86.96)), "stairs": ((3.0, 131.87), (-6.0, 160.67)),
         "foyer": ((0.2, 230.55), (0.0, 258.29)), "car": ((0.0, 299.77), (-0.1, 329.49))}
COL = {"lift": (0.133331, 0.533325, 0.199997), "stairs": (0.266663, 0.46666, 0.666656),
       "foyer": (0.933319, 0.46666, 0.199997), "car": (0.399994, 0.799988, 0.933319)}
TRACE = {("lift", "h"): (((30, 98.05), (0, 115.88)), 95, 100), ("stairs", "h"): (((10, 170.64), (0, 188.47)), 170, 172),
         ("stairs", "D"): (((20, 196.49), (0, 214.32)), 191, 193), ("foyer", "D"): (((25, 268.1), (5, 287.3)), 264, 266),
         ("car", "D"): (((300, 343.75), (0, 359.65)), 337, 339)}


def lin(cal, y):
    (va, ya), (vb, yb) = cal
    return va + (y - ya) * (vb - va) / (yb - ya)


def near(a, b):
    return all(abs(p - q) < 1e-3 for p, q in zip(a, b))


grey = sorted((c for c in page.curves if not c.get("fill") and c["stroking_color"] == (0.5, 0.5, 0.5)),
              key=lambda c: c["top"])
out = {"phase_curves": {}, "traces": {}, "markers": {}}
print("D1 calibration: tick spacing uniform to 0.05 pt")
for name, ticks in {"lift": [55.75, 66.15, 76.55, 86.96], "stairs": [131.87, 141.47, 151.07, 160.67],
                    "foyer": [230.55, 244.42, 258.29], "car": [299.77, 314.63, 329.49]}.items():
    d = np.diff(ticks)
    print(f"  {name}: spacings {np.round(d, 2)}, spread {d.max() - d.min():.3f} pt", "ok" if d.max() - d.min() < 0.05 else "FAIL")
for c, name in zip(grey[:4], PHASE):
    pts = [(t_of(x), lin(PHASE[name], y)) for x, y in c["pts"] if 0 <= t_of(x) <= 62.01]
    out["phase_curves"][name] = pts
    t, v = np.array(pts).T
    # vertex spacing in the units of the panel: the largest gap between adjacent vertices' values near the extreme
    for label, i in (("min", int(v.argmin())), ("max", int(v.argmax()))):
        lo, hi = max(i - 1, 0), min(i + 2, len(v))
        local = np.abs(np.diff(v[lo:hi])).max()
        pt_unit = abs(PHASE[name][0][0] - PHASE[name][1][0]) / abs(PHASE[name][0][1] - PHASE[name][1][1]) * 0.05
        err = max(local, pt_unit)
        print(f"  {name} {label}: {v[i]:+.5g} at t = {t[i]:.2f} s; reading error <= {err:.2g} "
              f"({100 * err / abs(v[i]):.2f} % of it)")
# D1 markers on the curve
for name, col in COL.items():
    t, v = np.array(out["phase_curves"][name]).T
    ys = [(c["top"] + c["bottom"]) / 2 for c in page.curves if c.get("fill") and 90 < c["x0"] < 300 and near(c["non_stroking_color"], col)
          and {"lift": (50, 92), "stairs": (126, 166), "foyer": (225, 264), "car": (295, 337)}[name][0] < (c["top"] + c["bottom"]) / 2
          < {"lift": (50, 92), "stairs": (126, 166), "foyer": (225, 264), "car": (295, 337)}[name][1]]
    xs = [(c["x0"] + c["x1"]) / 2 for c in page.curves if c.get("fill") and 90 < c["x0"] < 300 and near(c["non_stroking_color"], col)
          and {"lift": (50, 92), "stairs": (126, 166), "foyer": (225, 264), "car": (295, 337)}[name][0] < (c["top"] + c["bottom"]) / 2
          < {"lift": (50, 92), "stairs": (126, 166), "foyer": (225, 264), "car": (295, 337)}[name][1]]
    mt = np.array([t_of(x) for x in xs]); mv = np.array([lin(PHASE[name], y) for y in ys])
    order = np.argsort(mt); mt, mv = mt[order], mv[order]
    span = v.max() - v.min()
    gap = np.abs(mv - np.interp(mt, t, v)).max() / span
    out["markers"][name] = list(zip(mt.tolist(), mv.tolist()))
    print(f"  D1 {name}: markers vs curve, largest gap {100 * gap:.2f} % of the panel span", "ok" if gap < 0.005 else "FAIL")
    # control: y calibration shifted by one tick
    shifted = np.abs(mv - 0.3 * span - np.interp(mt, t, v)).max() / span
    print(f"     control (calibration shifted by 0.3 of the span): {100 * shifted:.0f} % ->", "fails D1 as it should" if shifted > 0.005 else "CONTROL DID NOT FAIL")
print("D3 traces")
for (name, which), (cal, lo, hi) in TRACE.items():
    cs = [c for c in page.curves if not c.get("fill") and near(c["stroking_color"], COL[name]) and lo - 1 < c["top"] < hi]
    c = cs[0]
    pts = np.array([(t_of(x), lin(cal, y)) for x, y in c["pts"] if -0.01 <= t_of(x) <= 62.01])
    out["traces"][f"{name}_{which}"] = pts.tolist()
    t, v = pts.T
    # leg slopes
    sl = np.gradient(v, t)
    print(f"  {name} {which}: values at t=0,20,30,40,62 s: " + ", ".join(f"{np.interp(q, t, v):.3f}" for q in (0, 20, 30, 40, 62)))
# the five rat phase curves and D traces
rats = {}
rat_cal = ((150e-6, 369.1 + 3.15), (50e-6, 391.6 + 3.15))
rat_d = ((10, 415.4 + 3.15), (5, 427.0 + 3.15))
for k, c in enumerate(grey[4:9]):
    rats[f"phase_{k}"] = [(t_of(x), lin(rat_cal, y)) for x, y in c["pts"] if 0 <= t_of(x) <= 62.01]
for k, c in enumerate([c for c in page.curves if not c.get("fill") and c["top"] > 410 and c["stroking_color"] != (0.5, 0.5, 0.5)]):
    rats[f"D_{k}"] = [(t_of(x), lin(rat_d, y)) for x, y in c["pts"] if 0 <= t_of(x) <= 62.01]
out["rats"] = rats
json.dump(out, open("fig3_curves.json", "w"))
for k, v in rats.items():
    a = np.array(v)[:, 1]
    print(f"  rat {k}: min {a.min():.4g} max {a.max():.4g} mean {a.mean():.4g}")
