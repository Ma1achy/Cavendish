"""Compare the referee's Linux rerun of Cavendish's two paper tests (rerun-linux/) with the committed data (made on the owner's PC).
Criteria, written before looking: (1) the exact signals of every body and tower agree to 1e-9 relative; (2) every fitted order of
Table 4 differs by < 0.1; (3) the near-body and 100-size 40-digit errors fall in the same class (within a factor 4) and the per-decade growth
of the aligned cube stays in 50-200. The platform's sin/cos is known to differ, so rounding-level numbers are not expected to match."""
import json, pathlib, numpy as np
H = pathlib.Path(__file__).parent
P = H.parents[1] / "papers" / "polyhedral-gravity" / "data" / "cavendish"
new, old = json.load(open(H / "rerun-linux" / "conv.json")), json.load(open(P / "conv.json"))
sig = max(abs(new[b][d]["real"]["signal"] / old[b][d]["real"]["signal"] - 1) for b in new for d in ("1.5", "10.0"))
dord = max(abs(new[b][d]["real"]["reps"][k]["order"] - old[b][d]["real"]["reps"][k]["order"]) for b in new for d in ("1.5", "10.0") for k in new[b][d]["real"]["reps"])
print("(1) worst relative difference of a signal: %.1e  [%s]" % (sig, "pass" if sig < 1e-9 else "FAIL"))
print("(2) worst difference of a fitted order: %.3f  [%s]" % (dord, "pass" if dord < 0.1 else "FAIL"))
nf, of = json.load(open(H / "rerun-linux" / "forty-digits.json"))["bodies"], json.load(open(P / "forty-digits.json"))["bodies"]
ok = True
for b in nf:
    R = np.array(nf[b]["R"]); f = lambda d, lo, hi: np.array(d[b]["g"])[(R >= lo) & (R <= hi)].max()
    for lab, lo, hi in (("R<=1.5", 0, 1.51), ("R=100", 99, 101)):
        a, c = f(nf, lo, hi), f(of, lo, hi); ok &= max(a / c, c / a) < 4
        print("(3) %-13s %-6s new %.2e committed %.2e ratio %.2f" % (b, lab, a, c, a / c))
    if b == "cube_aligned":
        g = f(nf, 99, 101) / f(nf, 9, 11); print("    cube_aligned growth 10 -> 100 on the rerun: x%.0f (committed x%.0f)" % (g, f(of, 99, 101) / f(of, 9, 11))); ok &= 50 < g < 200
print("(3) overall [%s]" % ("pass" if ok else "FAIL"))
