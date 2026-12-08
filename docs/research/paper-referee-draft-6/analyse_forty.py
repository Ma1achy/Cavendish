"""Second half of the referee's 40-digit check: K2 (Nagy), K3, K4, K5 and the control arm. See check_forty.py."""
import json, pathlib, sys
import numpy as np, mpmath as mp
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from check_forty import FIX, mp_field, nagy_cube_U, f64_field, OUT

res = json.load(open(OUT / "forty_check.json"))
pts = np.load(FIX / "points.npy").reshape(-1, 3)
out = {}
# K3/K4: error by R (worst of the three directions, as the paper)
sizes = {"cube_aligned": None}
for b, rows in res.items():
    byR = {}
    for r in rows:
        byR.setdefault(round(r["R"]), []).append(r)
    tab = {R: (max(x["ours"] for x in v), max(x["triple"] for x in v)) for R, v in sorted(byR.items())}
    out[b] = tab
    print(b, {R: "%.1e / %.1e" % t for R, t in tab.items()})
ca = out["cube_aligned"]
print("aligned cube 10->100 growth: ours x%.0f, triple x%.0f" % (ca[100][0] / ca[10][0], ca[100][1] / ca[10][1]))
# per-decade slope on a range wider than the paper's (10 -> 1000)
print("aligned cube 100->1000: ours x%.0f, triple x%.0f" % (ca[1000][0] / ca[100][0], ca[1000][1] / ca[100][1]))
# K2: Nagy at 40 digits vs the face-edge form, cube_aligned
mp.mp.dps = 40
tris = np.load(FIX / "cube_aligned" / "triangles.npy").reshape(-1, 3, 3)
half = float(np.abs(tris).max()); print("cube half side", half)
worst = 0
for k in range(0, 24, 3):
    U, g = mp_field(tris, pts[k])
    Un = nagy_cube_U(half, pts[k])
    worst = max(worst, abs((U - Un) / Un))
print("K2 worst |U_faceedge - U_Nagy|/U =", mp.nstr(worst, 3))
# K5: dps 40 vs 60 at R/s = 1000 on the aligned cube and the 1280-face sphere (one point)
for b in ("cube_aligned", "sphere"):
    t = np.load(FIX / b / "triangles.npy").reshape(-1, 3, 3)
    k = int(np.argmax(np.linalg.norm(pts, axis=1)))
    mp.mp.dps = 40; U40, g40 = mp_field(t, pts[k])
    mp.mp.dps = 60; U60, g60 = mp_field(t, pts[k])
    print("K5", b, "R=%.0f" % np.linalg.norm(pts[k]), "dps40 vs dps60 g:", mp.nstr(max(abs((g40[i] - g60[i]) / g60[i]) for i in range(3)), 3))
# control: a wrong sign of one edge term must break agreement with the fixture
mp.mp.dps = 40
t = np.load(FIX / "cube_aligned" / "triangles.npy").reshape(-1, 3, 3)
U, g = mp_field(t, pts[10]); Ub, gb = mp_field(t, pts[10], sign_err=True)
print("control: wrong sign changes g by", mp.nstr(max(abs(g[i] - gb[i]) for i in range(3)) / mp.sqrt(sum(c*c for c in g)), 3))
json.dump({b: {str(R): v for R, v in t.items()} for b, t in out.items()}, open(OUT / "forty_summary.json", "w"), indent=1)
