"""Judges data/rod.json and data/sheet.json by criteria R1–R4, S1–S3 (criteria.md), writes
data/verdicts-elements.md and figures/rod.pdf, figures/sheet.pdf. Run after sweep.py."""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = 2.0**-53
INK, BLUE, ORANGE, GREEN, GREY = "#222222", "#0072B2", "#D55E00", "#009E73", "#888888"

rod = json.load(open(os.path.join(HERE, "data/rod.json")))
sheet = json.load(open(os.path.join(HERE, "data/sheet.json")))
out = []


def fin(x):
    return x is not None and math.isfinite(x)


def slope(xs, ys):
    pts = [(math.log10(x), math.log10(y)) for x, y in zip(xs, ys) if y > 0 and fin(y)]
    n = len(pts)
    mx, my = sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / sum((p[0] - mx) ** 2 for p in pts)


# ---- R1, R2 ----------------------------------------------------------------------------------
for name, crit, law in [("axis", "R1", lambda r: 16 * EPS), ("generic", "R2", lambda r: 16 * EPS * max(1.0, r["r_over_L"] / max(r["line_dist_over_L"], 1e-300)))]:
    rows = [r for r in rod if r["rod"] == name and "U_err" in r]
    worst = {}
    fails = []
    for r in rows:
        a = law(r)
        for q in ("U_err", "g_err", "T_err"):
            ratio = r[q] / a
            worst[q] = max(worst.get(q, 0), ratio)
            if ratio > 1:
                fails.append((r["family"], r["d_over_L"], q, r[q], a))
    out.append(f"- **{crit}** ({name} rod, {len(rows)} points): worst error / allowed: U {worst['U_err']:.2f}, g {worst['g_err']:.2f}, T {worst['T_err']:.2f} → **{'PASS' if not fails else 'FAIL ' + str(len(fails))}**")
    for f in fails[:8]:
        out.append(f"  - miss: {f[0]} d={f[1]:g} {f[2]} {f[3]:.2e} > {f[4]:.2e}")

# ---- R3: the control must fail ----------------------------------------------------------------
ax = [r for r in rod if r["rod"] == "axis" and "U_naive_err" in r]
near = [r for r in ax if r["family"] == "broadside" and abs(r["d_over_L"] - 1e-8) < 1e-12][0]
far = [r for r in ax if r["family"] == "generic" and r["d_over_L"] == 1e6][0]
out.append(f"- **R3** (control, textbook ln): at d = 1e-8 L broadside {near['U_naive_err']:.1e} (need ≥ 1e-4), at 1e6 L {far['U_naive_err']:.1e} (need ≥ 1e-10) → **{'PASS' if near['U_naive_err'] >= 1e-4 and far['U_naive_err'] >= 1e-10 else 'FAIL'}**")

# ---- R4 ------------------------------------------------------------------------------------------
for r in rod:
    if r["family"].startswith("on_") or r["family"] == "at_end":
        out.append(f"- **R4** {r['rod']} {r['family']}: reference {r.get('U_ref', r.get('U_engine'))}, engine {r['U_engine']!r}")

# ---- S1 -------------------------------------------------------------------------------------------
bad = []
for r in sheet:
    near_ok = r["family"].startswith("on_") or r["d_over_diam"] <= 1.0 or (r["family"] == "generic" and r["R_over_diam"] <= 1.0)
    if not near_ok:
        continue
    for q in ("U_err", "g_err"):
        if q in r and r[q] > 200 * EPS and not (q == "g_err" and r["family"] in ("generic", "above_edge", "above_vertex", "in_plane_outside_edge") and r["d_over_diam"] < 1e-5):
            bad.append((r["sheet"], r["family"], r["d_over_diam"], q, r[q]))
out.append(f"- **S1** (within one diameter, and on the sheet; U and g within 200 ε = {200 * EPS:.1e}): {'PASS' if not bad else 'FAIL ' + str(len(bad))}")
for b in bad[:12]:
    out.append(f"  - miss: {b[0]} {b[1]} d={b[2]:g} {b[3]} {b[4]:.2e}")
# the near-edge g (log-singular) values, reported separately
nearg = [(r["sheet"], r["family"], r["d_over_diam"], r["g_err"]) for r in sheet if "g_err" in r and r["d_over_diam"] < 1e-5 and r["family"] in ("above_edge", "above_vertex", "in_plane_outside_edge")]
if nearg:
    w = max(nearg, key=lambda x: x[3])
    out.append(f"  - g within 1e-5 diameters of an edge or corner (excluded above; g is logarithmic there): worst {w[3]:.1e} ({w[0]} {w[1]} d={w[2]:g})")

# ---- S2 -------------------------------------------------------------------------------------------
for sn in ("square", "pentagon"):
    rows = [r for r in sheet if r["sheet"] == sn and r["family"] == "generic"]
    rows.sort(key=lambda r: r["R_over_diam"])
    viol = [r for r in rows if r["R_over_diam"] >= 1 and r["U_err"] > 100 * EPS * (r["R_over_diam"]) ** 2]
    far = [r for r in rows if 1e2 <= r["R_over_diam"] <= 1e5]
    sU = slope([r["R_over_diam"] for r in far], [r["U_err"] for r in far])
    sC = slope([r["R_over_diam"] for r in far], [r["U_control_err"] for r in far])
    sg = slope([r["R_over_diam"] for r in far], [r["g_err"] for r in far])
    out.append(f"- **S2** ({sn}, generic direction): bound 100 ε (R/s)² {'holds' if not viol else 'VIOLATED'} at all R/s ≥ 1; fitted slope 1e2…1e5: U {sU:.2f}, g {sg:.2f}, control U {sC:.2f}; error at 1e6: U {rows[-1]['U_err']:.1e}, g {rows[-1]['g_err']:.1e}, control {rows[-1]['U_control_err']:.1e}")
    c3 = [r for r in rows if r["R_over_diam"] == 1e3][0]
    c5 = [r for r in rows if r["R_over_diam"] == 1e5][0]
    out.append(f"  - **S3** control ({sn}): at 1e3 control/engine = {c3['U_control_err'] / max(c3['U_err'], 1e-300):.1f} (need ≥ 10), control at 1e5 = {c5['U_control_err']:.1e} (need > 1e-6)")

open(os.path.join(HERE, "data/verdicts-elements.md"), "w").write("# Verdicts against criteria.md (written by analyse_elements.py)\n\n" + "\n".join(out) + "\n")
print("\n".join(out))

# ---- figures ------------------------------------------------------------------------------------
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for a, name in zip(axs, ("axis", "generic")):
    for fam, mk in (("broadside", "o"), ("beyond_end", "s"), ("end_transverse", "^"), ("generic", "D")):
        rows = sorted([r for r in rod if r["rod"] == name and r["family"] == fam and "U_err" in r], key=lambda r: r["d_over_L"])
        xs = [r["d_over_L"] for r in rows]
        a.loglog(xs, [max(r["U_err"], 1e-17) for r in rows], mk + "-", color=BLUE, ms=3, lw=0.7, alpha=0.8, label="engine U" if fam == "broadside" else None)
        a.loglog(xs, [max(r["U_naive_err"], 1e-17) if fin(r["U_naive_err"]) else 1.0 for r in rows], mk + "--", color=ORANGE, ms=3, lw=0.7, alpha=0.8, label="textbook ln" if fam == "broadside" else None)
    a.axhline(16 * EPS, color=GREY, lw=0.8, ls=":")
    a.set_title(f"{name} rod" + (" (exact direction)" if name == "axis" else " (direction rounded)"), fontsize=8)
    a.set_xlabel("distance from the rod / L")
    a.set_ylim(1e-17, 1)
axs[0].set_ylabel("relative error of U")
axs[0].legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures/rod.pdf"))
_ = fig.savefig(os.path.join(os.environ.get("PNGDIR", HERE), "rod.png"), dpi=130) if os.environ.get("PNGDIR") else None
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
for sn, col in (("square", BLUE), ("pentagon", GREEN)):
    rows = sorted([r for r in sheet if r["sheet"] == sn and r["family"] == "generic"], key=lambda r: r["R_over_diam"])
    xs = [r["R_over_diam"] for r in rows]
    axs[0].loglog(xs, [max(r["U_err"], 1e-17) for r in rows], "o-", color=col, ms=3, lw=0.8, label=f"{sn} U")
    axs[0].loglog(xs, [max(r["g_err"], 1e-17) for r in rows if "g_err" in r], "s-", color=col, ms=3, lw=0.8, alpha=0.5, label=f"{sn} g")
    axs[0].loglog(xs, [max(r["U_control_err"], 1e-17) if fin(r["U_control_err"]) else 1 for r in rows], "^--", color=ORANGE, ms=3, lw=0.6, alpha=0.7, label="triple-product control" if sn == "square" else None)
xs = [10.0**k for k in range(-3, 7)]
axs[0].loglog(xs, [100 * EPS * x**2 for x in xs], ":", color=GREY, lw=1, label="100 ε (R/s)²")
axs[0].set_xlabel("R / s (centre to point over diameter)")
axs[0].set_ylabel("relative error")
axs[0].set_ylim(1e-17, 10)
axs[0].legend(frameon=False, fontsize=6, loc="upper left")
for fam, mk, ls in (("above_centre", "o", "-"), ("generic", "D", "-")):
    rows = sorted([r for r in sheet if r["sheet"] == "square" and r["family"] == fam and r["d_over_diam"] <= 1 and r["R_over_diam"] <= 1 and "omega_control_err" in r], key=lambda r: r["d_over_diam"] if fam != "generic" else r["R_over_diam"])
    xs = [r["d_over_diam"] if fam != "generic" else r["R_over_diam"] for r in rows]
    axs[1].loglog(xs, [max(r["g_err"], 1e-17) for r in rows], mk + ls, color=BLUE, ms=3, lw=0.8, label=f"engine, foot fan ({fam.replace('_', ' ')})")
    axs[1].loglog(xs, [max(r["omega_control_err"], 1e-17) for r in rows], mk + "--", color=ORANGE, ms=3, lw=0.8, label=f"corner fan ({fam.replace('_', ' ')})")
axs[1].legend(frameon=False, fontsize=6, loc="upper right")
axs[1].set_ylabel("relative error of the normal attraction")
axs[1].axhline(200 * EPS, color=GREY, lw=0.8, ls=":")
axs[1].set_xlabel("height above the 1 m square (on a fan diagonal) / s")
axs[1].set_ylim(1e-17, 10)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures/sheet.pdf"))
_ = fig.savefig(os.path.join(os.environ.get("PNGDIR", HERE), "sheet.png"), dpi=130) if os.environ.get("PNGDIR") else None
