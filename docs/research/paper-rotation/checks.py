"""Run criteria R1 to R8 of CRITERIA.md and write data/rotation.json, the figure and the LaTeX table.

    python3 checks.py            # about a minute (the 30-digit runs dominate)
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import brute  # noqa: E402
import rotation as rot  # noqa: E402
from rotation import Setup, Source, gradiometer, rotation_effect  # noqa: E402

PAPER = ROOT / "docs/papers/polyhedral-gravity"
OUT: dict = {}
SIGMA = 5e-5  # one shot's noise, rad (the paper's AION-10 goal)


def ok(flag: bool) -> str:
    return "PASS" if flag else "FAIL"


def r1() -> None:
    sys.path.insert(0, str(PAPER / "scripts"))
    import omitted  # the paper's own script, constants set to Cavendish's

    omitted.G, omitted.M_SR, omitted.HBAR, omitted.MH = rot.BIG_G, rot.M_ATOM, rot.HBAR, rot.MH
    omitted.VK = rot.V_KICK
    rows = {}

    def grid(n: int) -> None:
        omitted.NT = n
        omitted.t = np.linspace(0, 2 * rot.T_HALF, n)
        omitted.dt = omitted.t[1] - omitted.t[0]

    for name, src, m in (("budget cube", (2.0, 0, -1.0), 2700.0), ("benchmark cube", (1.5, 0, 0.0), 1382.4)):
        grid(400001)
        paper = omitted.gradiometer(np.array(src, float), m)[0]
        grid(1600001)
        finer = omitted.gradiometer(np.array(src, float), m)[0]
        mine = gradiometer(rot.no_rotation(Setup()), Source(m, src))["total"]
        down = gradiometer(dataclasses.replace(rot.no_rotation(Setup()), kick_sign=-1), Source(m, src))["total"]
        rows[name] = {"paper_script": paper, "paper_script_4x_finer": finer, "diff_4x_finer": mine - finer, "this": mine, "diff": mine - paper, "kicks_down": down}
    OUT["R1"] = rows
    for n, v in rows.items():
        print(f"R1 {n}: this {v['this']:.9f} paper-script {v['paper_script']:.9f} diff {v['diff']:.1e} (script on a 4x finer grid: {v['diff_4x_finer']:.1e}); kicks down {v['kicks_down']:.3f}"
              f" -> {ok(abs(v['diff']) < 1e-9 and abs(v['kicks_down'] - v['this']) >= 1)}")


def r2() -> None:
    a = 1e-6
    res = {}
    for label, acc in (("vertical", (0, 0, a)), ("horizontal", (a, 0, 0))):
        st = rot.no_rotation(Setup())
        one = rot.one_interferometer(st, Source(uniform=acc), 0.0)["total"]
        with_rot = rot.one_interferometer(Setup(), Source(uniform=acc), 0.0)["total"]
        res[label] = {"omega0": one, "earth": with_rot}
    expect = -rot.K_EFF * a * rot.T_HALF**2
    res["expected_vertical"] = expect
    OUT["R2"] = res
    rel = abs(res["vertical"]["omega0"] / expect - 1)
    print(f"R2 vertical: {res['vertical']['omega0']:.9e} vs -K a T^2 {expect:.9e} (rel {rel:.1e}); horizontal "
          f"{res['horizontal']['omega0']:.1e}; with the Earth's rotation: vertical {res['vertical']['earth']:.9e}, "
          f"horizontal {res['horizontal']['earth']:.3e} -> {ok(rel < 1e-9 and abs(res['horizontal']['omega0']) < 1e-12)}")


def r3() -> None:
    vx = 0.01
    base = Setup()
    out = {}
    for z0 in (0.0, rot.DELTA_R):
        p0 = brute.run(base, 0.0, (0, 0, -100), z0)
        p1 = brute.run(dataclasses.replace(base, transverse=(vx, 0.0)), 0.0, (0, 0, -100), z0)
        out[z0] = float(p1 - p0)
    om = base.omega
    expect = 2 * rot.K_EFF * float(np.cross(om, [vx, 0, 0])[2]) * rot.T_HALF**2
    ctrl = brute.run(base, 0.0, (0, 0, -100), 0.0) - brute.run(base, 0.0, (0, 0, -100), 0.0)
    OUT["R3"] = {"lower": out[0.0], "upper": out[rot.DELTA_R], "expected": expect, "control": float(ctrl)}
    rel = abs(out[0.0] / expect - 1)
    print(f"R3 transverse 1 cm/s: {out[0.0]:.6f} rad vs 2K(Omega x v)T^2 {expect:.6f} (rel {rel:.1e}); "
          f"lower - upper {out[0.0] - out[rot.DELTA_R]:.1e} -> {ok(rel < 1e-3 and abs(out[0.0] - out[rot.DELTA_R]) < 1e-9)}")


def r4() -> None:
    res = {}
    for laser in ("earth", "inertial"):
        st = Setup(laser=laser)
        m, at = 2700.0, (2.0, 0.0, -1.0)
        bf = brute.first_order_by_difference(st, m, at, 0.0)
        pt = rot.one_interferometer(st, Source(m, at), 0.0)
        no_b = bf - (pt["A"] + pt["C"])
        flipped = brute.first_order_by_difference(st, m, at, 0.0, laser_sign=-1.0)
        res[laser] = {"brute": bf, "formula": pt["total"], "diff": bf - pt["total"], "A": pt["A"], "B": pt["B"],
                      "C": pt["C"], "without_B": no_b, "laser_flipped": flipped}
        print(f"R4 {laser}: brute {bf:.12f} formula {pt['total']:.12f} diff {bf - pt['total']:.1e}; "
              f"without B off by {no_b:.1e}; laser flipped {flipped:.3f}")
    OUT["R4"] = res
    good = abs(res["earth"]["diff"]) < 1e-8 and abs(res["inertial"]["diff"]) < 1e-8
    ctrl = abs(res["earth"]["without_B"]) > 1e-3 and abs(res["earth"]["laser_flipped"] - res["earth"]["brute"]) > 1
    print(f"   -> {ok(good and ctrl)}")


def scenes() -> None:
    table = {}
    for name, (m, at) in rot.SCENES.items():
        row = {}
        for laser in ("earth", "inertial"):
            r = rotation_effect(Setup(laser=laser), Source(m, at))
            lo, hi = r["full"]["lower_ifo"], r["full"]["upper_ifo"]
            row[laser] = {k: r[k] for k in ("first_order", "arms_elsewhere", "separation_B", "mismatch_C", "total", "gap_mm")}
            row[laser]["per_ifo_total"] = [lo["total"], hi["total"]]
            row[laser]["per_ifo_B"] = [lo["B"], hi["B"]]
            row[laser]["per_ifo_A"] = [lo["A"], hi["A"]]
        # the phase of moving the body 1 mm along x or y, no rotation
        s0 = gradiometer(rot.no_rotation(Setup()), Source(m, at))["total"]
        dx = gradiometer(rot.no_rotation(Setup()), Source(m, (at[0] + 1e-3, at[1], at[2])))["total"] - s0
        dy = gradiometer(rot.no_rotation(Setup()), Source(m, (at[0], at[1] + 1e-3, at[2])))["total"] - s0
        row["per_mm"] = [dx, dy]
        table[name] = row
        print(f"{name}: 1st {s0:.4f}; earth-laser tot {row['earth']['total']:+.2e} (A' {row['earth']['arms_elsewhere']:+.2e}, "
              f"B {row['earth']['separation_B']:+.2e}); inertial tot {row['inertial']['total']:+.2e}; per mm {dx:+.2e} {dy:+.2e}")
    OUT["scenes"] = table


def r5_r8() -> None:
    s = Source(2700.0, (2.0, 0.0, -1.0))
    gaps = {l: rotation_effect(Setup(laser=l), s) for l in ("earth", "inertial")}
    OUT["R5"] = {"gap_earth_mm": gaps["earth"]["gap_mm"], "gap_inertial_mm": gaps["inertial"]["gap_mm"],
                 "B_earth": gaps["earth"]["separation_B"], "B_inertial": gaps["inertial"]["separation_B"]}
    ratio = gaps["inertial"]["gap_mm"] / gaps["earth"]["gap_mm"]
    bratio = abs(gaps["inertial"]["separation_B"] / gaps["earth"]["separation_B"])
    print(f"R5 gap {gaps['earth']['gap_mm']:.4f} mm -> {gaps['inertial']['gap_mm']:.2e} mm (ratio {ratio:.1e}); B ratio {bratio:.1e} "
          f"-> {ok(ratio <= 1e-3 and bratio <= 1e-3 and gaps['earth']['gap_mm'] > 0.3)}")
    refs = {}
    for ref in (0.0, rot.T_HALF, 2 * rot.T_HALF):
        refs[ref] = rotation_effect(Setup(laser="inertial", laser_ref=ref), s)["total"]
    OUT["laser_ref"] = {str(k): v for k, v in refs.items()}
    print("inertial laser, vertical at 0, T, 2T:", {k: f"{v:+.3e}" for k, v in refs.items()})
    # R8
    t_on = rotation_effect(Setup(tidal=True), s)["total"]
    t_nocf = rotation_effect(Setup(tidal=True, centrifugal_gradient=False), s)["total"]
    t_off = rotation_effect(Setup(), s)["total"]
    grad_alone = (gradiometer(Setup(rotation=0, tidal=True), s)["total"] - gradiometer(Setup(rotation=0), s)["total"])
    OUT["R8"] = {"centrifugal_gradient_effect": t_on - t_nocf, "rotation_with_tidal_minus_without": t_on - t_off,
                 "earth_gradient_alone": grad_alone}
    print(f"R8 centrifugal gradient changes the read by {t_on - t_nocf:.1e} rad; rotation x Earth-gradient cross term "
          f"{t_on - t_off - 0:.1e}... (the Earth gradient alone {grad_alone:.3e}, the paper's 4.55e-5) "
          f"-> {ok(abs(t_on - t_nocf) < 1e-7)}")
    # context: transverse launch velocity and the launch/floor
    base0 = gradiometer(rot.no_rotation(Setup()), s)["total"]
    tv = gradiometer(dataclasses.replace(rot.no_rotation(Setup()), transverse=(1e-3, 0)), s)["total"] - base0
    sym = rotation_effect(Setup(launch=9.81 * rot.T_HALF - 0.5 * rot.V_KICK), s)
    OUT["context"] = {"transverse_1mm_per_s": tv, "symmetric_launch_total": sym["total"],
                      "default_total": gaps["earth"]["total"]}
    print(f"context: 1 mm/s transverse launch velocity changes the read by {tv:+.3e}; symmetric launch total {sym['total']:+.4e} "
          f"(default {gaps['earth']['total']:+.4e})")


def sweeps() -> None:
    m = 2700.0
    lat = np.linspace(0, 90, 19)
    lat_rows = {"earth": [], "inertial": []}
    for la in lat:
        for laser in lat_rows:
            lat_rows[laser].append(rotation_effect(Setup(latitude=float(la), laser=laser), Source(m, (2.0, 0.0, -1.0)))["total"])
    az = np.linspace(0, 360, 37)
    az_rows = {"earth": [], "inertial": []}
    for a in az:
        at = (2.0 * np.cos(np.radians(a)), 2.0 * np.sin(np.radians(a)), -1.0)
        for laser in az_rows:
            az_rows[laser].append(rotation_effect(Setup(laser=laser), Source(m, at))["total"])
    dist = np.array([1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0])
    d_rows = {"earth": [], "inertial": [], "first": []}
    for d in dist:
        for laser in ("earth", "inertial"):
            r = rotation_effect(Setup(laser=laser), Source(m, (float(d), 0.0, -1.0)))
            d_rows[laser].append(r["total"])
            if laser == "earth":
                d_rows["first"].append(r["first_order"])
    OUT["sweeps"] = {"lat": lat.tolist(), "lat_rows": lat_rows, "az": az.tolist(), "az_rows": az_rows,
                     "dist": dist.tolist(), "dist_rows": d_rows}


def figure() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sw = OUT["sweeps"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    col = {"earth": "#c0392b", "inertial": "#1f6fb4"}
    lab = {"earth": "laser fixed to the Earth", "inertial": "laser fixed in inertial space"}
    for k in col:
        ax[0].plot(sw["lat"], np.abs(sw["lat_rows"][k]), color=col[k], label=lab[k])
        ax[1].plot(sw["az"], sw["az_rows"][k], color=col[k])
        ax[2].loglog(sw["dist"], np.abs(sw["dist_rows"][k]), color=col[k])
    ax[2].loglog(sw["dist"], np.abs(sw["dist_rows"]["first"]) * 1e-4, color="0.5", ls=":", label=r"$10^{-4}\times$ the signal")
    for a in ax:
        a.axhline(SIGMA, color="k", ls="--", lw=0.8)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("latitude (deg N)")
    ax[0].set_ylabel("rotation's change of the phase (rad)")
    ax[1].set_xlabel("bearing of the body from the tower (deg from east)")
    ax[2].set_xlabel("distance east of the tower (m)")
    ax[0].text(2, SIGMA * 1.15, "one shot's noise", fontsize=7)
    ax[0].legend(fontsize=7, loc="lower right")
    ax[2].legend(fontsize=7)
    ax[0].set_title("2.7 t cube, 2 m east, 1 m below", fontsize=8)
    ax[1].set_title("2 m from the axis, 1 m below", fontsize=8)
    ax[2].set_title("1 m below, east", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"rotation.{ext}", dpi=160)
    out = PAPER / "sections" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "rotation.pdf")


def table() -> None:
    sc = OUT["scenes"]
    names = {"cube 2.7 t, 2 m east, 1 m below": "2.7 t cube, 2 m east", "cube 2.7 t, 2 m north, 1 m below": "2.7 t cube, 2 m north",
             "cube 1.38 t, 1.5 m east, level": "1.4 t cube, 1.5 m east, level", "bunny 540 kg, 1.9 m east, 1 m below": "540 kg bunny, 1.9 m east",
             "cube 2.7 t, 5 m east, 1 m below": "2.7 t cube, 5 m east"}

    def f(x: float) -> str:
        if abs(x) < 1e-12:
            return "0"
        e = int(np.floor(np.log10(abs(x))))
        return f"${x / 10**e:+.1f}\\times10^{{{e}}}$".replace("+", "")

    lines = [r"\begin{tabular}{lrrrrr}\toprule",
             r"body & first order & arms elsewhere & separation & total (Earth-fixed laser) & total (inertial laser)\\\midrule"]
    for k, n in names.items():
        r = sc[k]
        lines.append(f"{n} & {r['earth']['first_order']:.2f} & {f(r['earth']['arms_elsewhere'])} & {f(r['earth']['separation_B'])} "
                     f"& {f(r['earth']['total'])} & {f(r['inertial']['total'])}\\\\")
    lines.append(r"\bottomrule\end{tabular}")
    (PAPER / "sections" / "rotation-table.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    for fn in (r1, r2, r3, r4, scenes, r5_r8, sweeps):
        fn()
    figure()
    table()
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "rotation.json").write_text(json.dumps(OUT, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
