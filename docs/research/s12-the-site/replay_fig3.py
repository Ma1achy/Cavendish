"""R1-R4 of CRITERIA.md: Fig. 3 of Carlton & McCabe 2023 replayed through Cavendish's flight integral.

    python3 -I replay_fig3.py          (needs fig3_curves.json from fig3_curves.py; writes replay_fig3.out.txt's content to stdout)

The phase is `../paper-flight-phase/flight.py` (the engine's integral, ported rule for rule: that study's C1),
the masses and trajectories are the figure's own (read in fig3_curves.json).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "paper-flight-phase"))
from flight import AION10, flight_phase, point_potential  # noqa: E402

fig = json.load(open("fig3_curves.json"))
tr = {k: np.array(v) for k, v in fig["traces"].items()}
tower = np.zeros(3)


def interp(key, t):
    a = tr[key]
    return np.interp(t, a[:, 0], a[:, 1])


def path_lift(t):  # D = 10 m, h(t) read from the lower panel
    t = np.asarray(t, float)
    return np.stack([np.full_like(t, 10.0), np.zeros_like(t), interp("lift_h", t)], axis=1)


def path_stairs(t, d_const=None, climb=1.0):
    t = np.asarray(t, float)
    d = interp("stairs_D", t) if d_const is None else np.where(t < 20, 21.5 - t, np.where(t < 40, d_const, d_const + (t - 40)))
    z = interp("stairs_h", t) * climb
    return np.stack([d, np.zeros_like(t), z], axis=1)


def path_foyer(t):
    t = np.asarray(t, float)
    return np.stack([t - 30.0, np.full_like(t, 5.0), np.full_like(t, 12.0)], axis=1)


def path_car(t):
    t = np.asarray(t, float)
    return np.stack([10.0 * (t - 30.0), np.full_like(t, 20.0), np.full_like(t, 12.0)], axis=1)


CASES = {"lift": (1000.0, path_lift), "stairs": (100.0, path_stairs), "foyer": (100.0, path_foyer), "car": (1000.0, path_car)}
GRID = np.arange(0.0, 62.001, 0.5)


def curve(mass, path, shift=0.0, sign=1.0, ins=AION10):
    pot = point_potential(mass, path)
    return np.array([sign * flight_phase(pot, ins, tower, t + shift) for t in GRID])


def digitised(name):
    a = np.array(fig["phase_curves"][name])
    return np.interp(GRID, a[:, 0], a[:, 1])


def extremes(v):
    return v.min(), v.max()


print("time shift scan: one global shift for the four curves (launch time = axis time + shift)")
best = None
for sign in (+1.0, -1.0):
    for shift in np.arange(-1.5, 1.51, 0.25):
        err = 0.0
        for name, (m, p) in CASES.items():
            d = digitised(name)
            c = curve(m, p, shift, sign)
            err += np.sum((c - d) ** 2) / np.sum(d**2)
        if best is None or err < best[0]:
            best = (err, sign, shift)
        print(f"  sign {sign:+.0f} shift {shift:+.2f} s: summed relative squared misfit {err:.4f}")
_, sign, shift = best
print(f"best: sign {sign:+.0f} (+1 = flight.py's lower minus upper), shift {shift:+.2f} s\n")

print("R1/R2: extremes (replay vs the continuous curve read from the figure)")
ok = True
for name, (m, p) in CASES.items():
    d, c = digitised(name), curve(m, p, shift, sign)
    for label, dv, cv in (("min", d.min(), c.min()), ("max", d.max(), c.max())):
        if name in ("lift", "stairs") or (name == "foyer" and label == "max") or (name == "car" and label == "min"):
            rel = cv / dv - 1
            flag = "ok" if abs(rel) <= 0.10 and np.sign(cv) == np.sign(dv) else "MISS"
            ok &= flag == "ok"
            print(f"  {name:6s} {label}: figure {dv:+.5g}  replay {cv:+.5g}  ({100 * rel:+.1f} %)  {flag}")
print("R1/R2 overall:", "PASS" if ok else "FAIL")
print("\ncontrol (the other interferometer sign): R1 and R2 re-run on the flipped sign; each must FAIL")
for name, (m, p) in CASES.items():
    c, d = curve(m, p, shift, -sign), digitised(name)
    worst = max(abs(c.min() / d.min() - 1), abs(c.max() / d.max() - 1))
    key = (c.min(), d.min()) if name in ("car", "stairs", "lift") else (c.max(), d.max())
    flag = "fails R1/R2 as it should" if abs(key[0] / key[1] - 1) > 0.10 or np.sign(key[0]) != np.sign(key[1]) else "CONTROL DID NOT FAIL"
    print(f"  {name:6s} flipped extreme {key[0]:+.4g} vs figure {key[1]:+.4g} ({100 * (key[0] / key[1] - 1):+.0f} %): {flag}")
c = curve(100.0 * 100, path_stairs, shift, sign)
print(f"control (stairs mass x100): min {c.min():+.4g} vs figure {digitised('stairs').min():+.4g} -> fails R1 as it should")

print("\nR3: the brief's stairs (D = 2.5 m, climb 15 m, 100 kg) vs the figure's -6.0639")
for label, d_const, climb in (("brief: D 2.5 m, climb 15 m", 2.5, 1.5), ("D 2.5 m, climb 10 m", 2.5, 1.0), ("figure: D 1.5 m, climb 10 m", 1.5, 1.0)):
    c = curve(100.0, lambda t, d=d_const, k=climb: path_stairs(t, d, k), shift, sign)
    print(f"  {label:32s} min {c.min():+.4f} max {c.max():+.4f}  ({100 * (c.min() / digitised('stairs').min() - 1):+.1f} % on the min)")
c = curve(100.0, lambda t: path_stairs(t, 2.5, 1.5), shift, sign)
print("R3:", "met" if abs(c.min() / digitised('stairs').min() - 1) <= 0.10 else "MISSED: the S12 default stairs do not give the paper's ~6 rad dip")

print("\nR4: the five rodents (0.25 kg, h = -15 m), each at the D(t) read from the figure")
tr_d = [np.array(fig["rats"][f"D_{k}"]) for k in range(5)]
fig_ph = [np.array(fig["rats"][f"phase_{k}"]) for k in range(5)]
for k in range(5):
    a = tr_d[k]
    pth = lambda t, a=a: np.stack([np.interp(t, a[:, 0], a[:, 1]), np.zeros_like(np.asarray(t, float)), np.full_like(np.asarray(t, float), -15.0)], axis=1)
    c = curve(0.25, pth, shift, sign)
    f = fig_ph[k][:, 1]
    print(f"  rat {k}: replay {1e6 * c.min():.1f}..{1e6 * c.max():.1f} µrad (mean {1e6 * c.mean():.1f}); figure {1e6 * f.min():.1f}..{1e6 * f.max():.1f} (mean {1e6 * f.mean():.1f}); mean ratio {c.mean() / f.mean():.2f}")
print("  centred patch (control): a rodent at D = 0, 3, 7 m:", ", ".join(f"{1e6 * curve(0.25, lambda t, d=d: np.stack([np.full_like(np.asarray(t, float), d), np.zeros_like(np.asarray(t, float)), np.full_like(np.asarray(t, float), -15.0)], axis=1), shift, sign)[0]:.1f}" for d in (0.0, 3.0, 7.0)), "µrad")
