"""Judges data/density.json and data/engine_linear.json against D2–D5 (criteria.md); writes data/verdicts-density.md and
figures/density.pdf."""
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import density_far as D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = 2.0**-53
rows = json.load(open(os.path.join(HERE, "data/density.json")))
eng = json.load(open(os.path.join(HERE, "data/engine_linear.json")))
ratios = sorted({r["ratio"] for r in rows})
out = []


def worst(key, ratio):
    return max(r[key] for r in rows if r["ratio"] == ratio)


def fit(xs, ys):
    pts = [(math.log10(x), math.log10(y)) for x, y in zip(xs, ys) if y > 0]
    n = len(pts)
    mx, my = sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / sum((p[0] - mx) ** 2 for p in pts)


# D2
e2 = max(r["engine_vs_port"] for r in eng if r["ratio"] <= 5.7)
out.append(f"- **D2** engine `field_linear` vs the Python port of its formulas, R/s ≤ 5.6: worst {e2:.1e} (need ≤ 1e-12) → **{'PASS' if e2 <= 1e-12 else 'FAIL'}**")

# D3: kappa per direction
for name, key in (("textbook", "textbook"), ("line", "line")):
    for order, dn in ((1, "linear"), (2, "quadratic")):
        ks = []
        for di in range(12):
            sel = [r for r in rows if r["dir"] == di and 10 <= r["ratio"] <= 1e3 and 1e-13 < r[f"{key}{order}"] < 1]
            if len(sel) >= 3:
                ks.append(fit([r["ratio"] for r in sel], [r[f"{key}{order}"] for r in sel]))
        ks.sort()
        out.append(f"- **D3** {dn} density, {name} closed form (f64): κ = {ks[len(ks) // 2]:.2f} (median of {len(ks)} directions; range {ks[0]:.2f} … {ks[-1]:.2f}) → {'in [2, 6]' if 2 <= ks[0] and ks[-1] <= 6 else 'OUTSIDE [2, 6]'}")
ks = []
for di in range(12):
    sel = [r for r in eng if r["dir"] == di and 10 <= r["ratio"] <= 1e3 and 1e-13 < r["engine_U_err"] < 1]
    if len(sel) >= 3:
        ks.append(fit([r["ratio"] for r in sel], [r["engine_U_err"] for r in sel]))
ks.sort()
out.append(f"- **D3** the engine's linear kernel (Rust), U: κ = {ks[len(ks) // 2]:.2f} (median; range {ks[0]:.2f} … {ks[-1]:.2f}); g: see table")
for q, nm in (("engine_U_err", "U"), ("engine_g_err", "g")):
    cross = next((r["ratio"] for r in sorted(eng, key=lambda r: r["ratio"]) if r[q] > 1e-9), None)
    cross2 = next((r["ratio"] for r in sorted(eng, key=lambda r: r["ratio"]) if r[q] > 1e-10), None)
    out.append(f"  - engine {nm} first exceeds 1e-10 at R/s = {cross2:.3g} and 1e-9 at {cross:.3g} (s = largest centroid–corner distance; the engine's `size` = 2 s, so its `LINEAR_EXACT_WITHIN` = 20 is R/s = 40)")

# D4
for order, dn in ((1, "linear"), (2, "quadratic")):
    bad = []
    cmax = {}
    for L in (3, 6, 10, 14):
        key = f"series{L}_{order}"
        cm = 0.0
        for r in rows:
            if r["ratio"] < 2 - 1e-9 and False:
                continue
            allowed_floor = 8 * EPS
            trunc = (1.0 / r["ratio"]) ** (L + 1)
            if r[key] > allowed_floor:
                cm = max(cm, (r[key] - allowed_floor) / trunc)
            if r[key] > 10 * trunc + allowed_floor:
                bad.append((L, r["ratio"], r[key]))
        cmax[L] = cm
    out.append(f"- **D4** {dn}: series error ≤ C (s/R)^(L+1) + 8ε: fitted C(max) = " + ", ".join(f"L={L}: {c:.3g}" for L, c in cmax.items()) + f" (need ≤ 10) → **{'PASS' if not bad else 'FAIL'}**; worst floor beyond convergence: {max(r['series14_' + str(order)] for r in rows if r['ratio'] >= 10):.1e}")
# D4 control
c, s = D.body_scale()
import mpmath as mp  # noqa: E402

mp.mp.dps = 60
Am = D.Arith("mp")
ctl = []
for d in D.directions(4):
    P = tuple(float(c[k] + 1e3 * s * d[k]) for k in range(3))
    ref = D.closed_form(Am, D.VERTS, P, "line", 1)
    for digits in (None, 8):
        v = D.series_potential(D.VERTS, P, 10, 1, moment_digits=digits)
        ctl.append((digits, float(abs((mp.mpf(v) - ref) / ref))))
good = max(e for dg, e in ctl if dg is None)
badc = min(e for dg, e in ctl if dg == 8)
out.append(f"- **D4 control** (moments rounded to 8 digits, L = 10, R/s = 1e3): error {badc:.1e} (exact moments {good:.1e}); the bound 10 (s/R)^11 + 8ε = {10 * 1e-33 + 8 * EPS:.1e} is {'broken, as it must be' if badc > 1e-12 else 'NOT broken: the test cannot see a wrong moment'}")

# D5
for L, X in ((10, 10.0), (14, 5.6), (6, 31.6)):
    for order, dn, key_closed in ((1, "linear", "line1"), (2, "quadratic", "line2")):
        u = []
        for r in rows:
            u.append(r[key_closed] if r["ratio"] < X else r[f"series{L}_{order}"])
        w = max(u)
        out.append(f"- **D5** {dn}, line-class closed form below R/s = {X:g}, series L = {L} above: worst {w:.1e} over R/s 1.1 … 1e6 → **{'PASS' if w <= 1e-10 else 'FAIL'}**")
# gap
def first_below(key, target):
    for ra in ratios:
        if all(r[key] <= target for r in rows if r["ratio"] >= ra):
            return ra
    return None
def last_below(key, target):
    last = None
    for ra in ratios:
        if worst(key, ra) <= target:
            last = ra
        else:
            break
    return last
for order, dn in ((1, "linear"), (2, "quadratic")):
    for tgt in (1e-9, 1e-10):
        out.append(f"- **gap** {dn}, {tgt:g}: closed (line) holds to R/s = {last_below(f'line{order}', tgt)}, closed (textbook) to {last_below(f'textbook{order}', tgt)}; series L=3 from {first_below(f'series3_{order}', tgt)}, L=6 from {first_below(f'series6_{order}', tgt)}, L=10 from {first_below(f'series10_{order}', tgt)}, L=14 from {first_below(f'series14_{order}', tgt)}")
open(os.path.join(HERE, "data/verdicts-density.md"), "w").write("# Verdicts, polynomial density (written by analyse_density.py)\n\n" + "\n".join(out) + "\n")
print("\n".join(out))

# table for the paper
with open(os.path.join(HERE, "data/table-density.md"), "w") as f:
    f.write("| R/s | linear: textbook | linear: line | quadratic: textbook | quadratic: line | series L=3 | L=6 | L=10 | L=14 |\n|---|---|---|---|---|---|---|---|---|\n")
    for ra in ratios:
        f.write(f"| {ra:.3g} | {worst('textbook1', ra):.1e} | {worst('line1', ra):.1e} | {worst('textbook2', ra):.1e} | {worst('line2', ra):.1e} | {worst('series3_2', ra):.1e} | {worst('series6_2', ra):.1e} | {worst('series10_2', ra):.1e} | {worst('series14_2', ra):.1e} |\n")

INK, BLUE, ORANGE, GREEN, GREY, PURPLE = "#222222", "#0072B2", "#D55E00", "#009E73", "#888888", "#CC79A7"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for a, order, dn in zip(axs, (1, 2), ("linear density", "quadratic density")):
    a.loglog(ratios, [max(worst(f"textbook{order}", ra), 1e-17) for ra in ratios], "o--", color=ORANGE, ms=3, lw=0.8, label="closed form, textbook edges")
    a.loglog(ratios, [max(worst(f"line{order}", ra), 1e-17) for ra in ratios], "o-", color=BLUE, ms=3, lw=0.9, label="closed form, line class")
    for L, col in ((3, GREY), (6, PURPLE), (10, GREEN)):
        a.loglog(ratios, [max(worst(f"series{L}_{order}", ra), 1e-17) for ra in ratios], "s-", color=col, ms=2.5, lw=0.8, label=f"exact-moment series, L = {L}")
    a.axhline(1e-10, color=GREY, lw=0.8, ls=":")
    a.set_title(dn, fontsize=8)
    a.set_xlabel("R / s")
    a.set_ylim(1e-17, 1e2)
axs[0].set_ylabel("worst relative error of U (12 directions)")
axs[0].legend(frameon=False, fontsize=6, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures/density.pdf"))
_ = fig.savefig(os.path.join(os.environ.get("PNGDIR", HERE), "density.png"), dpi=130) if os.environ.get("PNGDIR") else None
