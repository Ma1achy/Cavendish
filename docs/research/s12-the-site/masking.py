"""M1-M4 of CRITERIA.md: the collaboration's rolling-sigma mask on the paper's scene.

    python3 -I masking.py [nights]            (default 200 nights per cell; prints the tables)

Signals: Cavendish's flight integral (`../paper-flight-phase/flight.py`) at the geometry read from Fig. 3 (see
replay_fig3.py, replay_stairs_fit.py): unit-mass templates of the walkers and the car, the lift moved floor to
floor. Linear in mass, so a member is mass x template. Shots every 2 s.

The rule (Carlton & McCabe 2023, eqs. 14-15 and section IV A): rolling sigma over N = 101 shots (centred window,
N-1 in the denominator); threshold = mean + 5 std of the same statistic for an ASN-only run; a shot is masked when
its rolling sigma exceeds the threshold. The control rule masks only the shots whose own deviation from the window's
median exceeds 5 sigma (an outlier rule).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "paper-flight-phase"))
from flight import AION10, flight_phase, point_potential  # noqa: E402

N = 101
DT = 2.0
tower = np.zeros(3)
fig = json.load(open("fig3_curves.json"))
tr = {k: np.array(v) for k, v in fig["traces"].items()}


def present(pot, length):
    """The potential of a member that exists on [0, length] scene seconds and is absent outside."""
    def f(pts, times):
        v = pot(pts, times)
        return np.where((times >= 0.0) & (times <= length), v, 0.0)
    return f


def template(path, length, grid=0.25):
    pot = present(point_potential(1.0, path), length)
    taus = np.arange(-1.5, length + grid, grid)
    vals = np.array([flight_phase(pot, AION10, tower, float(t), breaks=(0.0, length)) for t in taus])
    return taus, vals


def walk_path(points_speeds):
    """A polyline x(t) from (x, y, z, speed-to-next) vertices, t from 0; returns (path function, duration)."""
    pts = [np.array(p[:3], float) for p in points_speeds]
    speeds = [p[3] for p in points_speeds[:-1]]
    t = [0.0]
    for a, b, v in zip(pts[:-1], pts[1:], speeds):
        t.append(t[-1] + float(np.linalg.norm(b - a)) / v)
    t = np.array(t)
    P = np.array(pts)
    def path(tt):
        tt = np.asarray(tt, float)
        return np.stack([np.interp(tt, t, P[:, i]) for i in range(3)], axis=1)
    return path, float(t[-1])


# --- the templates (per kg), geometry of Fig. 3 (stairs: the fit of replay_stairs_fit.py: D 1.6 m, +1.25 m) ----------
def build(foyer_len=55.0, road_len=600.0):
    stairs_path, stairs_len = walk_path([(21.6, 0, 1.25, 1.0), (1.6, 0, 1.25, 0.5), (1.6, 0, 11.25, 1.0), (23.6, 0, 11.25, 0)])
    # the climb leg moves 10 m at 0.5 m/s, but the leg's length is 10 m of z only: speed 0.5 -> 20 s
    foyer_path, foyer_t = walk_path([(-foyer_len / 2, 5, 12, 1.0), (foyer_len / 2, 5, 12, 0)])
    car_path, car_t = walk_path([(-road_len / 2, 20, 12, 10.0), (road_len / 2, 20, 12, 0)])
    return {"stairs": template(stairs_path, stairs_len), "foyer": template(foyer_path, foyer_t), "car": template(car_path, car_t)}


def lift_static_table():
    hs = np.arange(0.0, 30.01, 0.5)
    pot = lambda h: point_potential(1000.0, lambda t, h=h: np.tile([10.0, 0.0, h], (len(np.atleast_1d(t)), 1)))
    return hs, np.array([flight_phase(pot(h), AION10, tower, 0.0) for h in hs]) / 1000.0


LIFT_H, LIFT_PHI = lift_static_table()
FLOORS = np.arange(0.0, 30.01, 5.0)  # seven floors, evenly spaced (D: not given by the paper)


def lift_move_phase(h0, h1, t0, shots_t, mass):
    """Phase at the given launch times for the lift moving h0 -> h1 at 2.5 m/s from scene time t0."""
    dur = abs(h1 - h0) / 2.5
    sgn = np.sign(h1 - h0)
    def path(t):
        t = np.asarray(t, float)
        h = h0 + sgn * 2.5 * np.clip(t - t0, 0.0, dur)
        return np.stack([np.full_like(t, 10.0), np.zeros_like(t), h], axis=1)
    pot = point_potential(mass, path)
    return np.array([flight_phase(pot, AION10, tower, float(s), breaks=(t0, t0 + dur)) for s in shots_t])


def day_signal(rng, shots, rates, mass_ranges, tpls, lift_floor0=None):
    """The summed signal of one run of `shots` shots; rates = events in the run per population (Poisson means)."""
    t_end = shots * DT
    sig = np.zeros(shots)
    tk = np.arange(shots) * DT
    counts = {}
    for name in ("stairs", "foyer", "car"):
        n = rng.poisson(rates.get(name, 0.0))
        counts[name] = n
        taus, vals = tpls[name]
        lo, hi = mass_ranges[name]
        for _ in range(n):
            a = rng.uniform(0.0, t_end)
            m = rng.uniform(lo, hi)
            lo_i = max(int((a - 2.0) // DT), 0)
            hi_i = min(int((a + taus[-1] + 2.0) // DT) + 1, shots)
            sig[lo_i:hi_i] += m * np.interp(tk[lo_i:hi_i] - a, taus, vals, left=0.0, right=0.0)
    nl = rng.poisson(rates.get("lift", 0.0))
    counts["lift"] = nl
    if nl:
        times = np.sort(rng.uniform(0.0, t_end, nl))
        h = rng.choice(FLOORS)
        for t0 in times:
            h1 = rng.choice(FLOORS[FLOORS != h])
            m = rng.uniform(*mass_ranges["lift"])
            dur = abs(h1 - h) / 2.5
            i0 = int(np.ceil((t0 - 1.5) / DT)); i1 = int(np.ceil((t0 + dur) / DT))
            ks = np.arange(max(i0, 0), min(i1, shots))
            before = np.interp(h, LIFT_H, LIFT_PHI) * m
            after = np.interp(h1, LIFT_H, LIFT_PHI) * m
            # a step in the level: everything after the move sits at the new level; the move itself is the flight phase
            sig[ks] += lift_move_phase(h, h1, t0, ks * DT, m) - before
            sig[min(i1, shots):] += after - before
            h = h1
    return sig, counts


def rolling_sigma(x):
    c1 = np.concatenate([[0.0], np.cumsum(x)]); c2 = np.concatenate([[0.0], np.cumsum(x * x)])
    s1 = c1[N:] - c1[:-N]; s2 = c2[N:] - c2[:-N]
    return np.sqrt(np.maximum(s2 - s1 * s1 / N, 0.0) / (N - 1))  # one value per fully-populated window (centre shots 50..n-51)


def threshold(sigma, rng, k=5.0):
    ref = rolling_sigma(rng.normal(0.0, sigma, 400_000))
    return ref.mean() + k * ref.std()


def masked_fraction(x, thr):
    return float((rolling_sigma(x) > thr).mean())


def outlier_fraction(x, sigma):
    m = np.lib.stride_tricks.sliding_window_view(x, N)
    med = np.median(m, axis=1)
    centre = x[N // 2 : len(x) - N // 2]
    return float((np.abs(centre - med) > 5.0 * sigma).mean())


MASS = {"stairs": (50.0, 100.0), "foyer": (50.0, 100.0), "lift": (1000.0, 2000.0), "car": (1000.0, 5000.0)}


def run(label, shots, rates, sigma, nights, tpls, seed0=1, with_outlier=False):
    thr = threshold(sigma, np.random.default_rng(10_000))
    fr, fo = [], []
    for s in range(nights):
        rng = np.random.default_rng(seed0 + s)
        sig, _ = day_signal(rng, shots, rates, MASS, tpls)
        x = sig + rng.normal(0.0, sigma, shots)
        fr.append(masked_fraction(x, thr))
        if with_outlier:
            fo.append(outlier_fraction(x, sigma))
    fr = np.array(fr)
    out = f"{label:58s} window rule {100 * fr.mean():5.1f} % (sd {100 * fr.std():4.1f}, range {100 * fr.min():4.1f}-{100 * fr.max():5.1f})"
    if with_outlier:
        out += f"; outlier rule {100 * np.mean(fo):5.2f} %"
    print(out)
    return fr.mean()


if __name__ == "__main__":
    nights = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = np.random.default_rng(7)
    print("M1: noise only, one night (14,400 shots), threshold from a second seed")
    for sigma in (70.7e-6, 250e-6):
        thr = threshold(sigma, np.random.default_rng(10_000))
        f = np.mean([masked_fraction(np.random.default_rng(s).normal(0, sigma, 14_400), thr) for s in range(1, 51)])
        f0 = np.mean([masked_fraction(np.random.default_rng(s).normal(0, sigma, 14_400), threshold(sigma, np.random.default_rng(10_000), 0.0)) for s in range(1, 51)])
        print(f"  sigma {1e6 * sigma:5.1f} µrad: threshold {1e6 * thr:6.1f} µrad ({thr / sigma:.3f} sigma); masked {100 * f:.4f} % (criterion <= 0.1 %); control mean + 0 std: {100 * f0:.1f} % (criterion >= 10 %)")
    shots = 14_400
    A = {"lift": 8.0, "foyer": 10.0, "car": 10.0}
    B = {"lift": 8.0, "foyer": 80.0, "car": 80.0}
    for foyer_len, road_len in ((55.0, 600.0), (20.0, 200.0), (100.0, 600.0)):
        tpls = build(foyer_len, road_len)
        print(f"\nM2/M3: an 8 h night, anthropogenic only (stairs closed); foyer path {foyer_len:.0f} m, road {road_len:.0f} m; {nights} nights")
        for sigma in (70.7e-6, 250e-6):
            for name, rates in (("A: 10 foyer + 10 cars in the night, lift 1/h", A), ("B: 10 foyer + 10 cars an hour, lift 1/h", B)):
                run(f"  sigma {1e6 * sigma:5.1f} µrad, reading {name}", shots, rates, sigma, nights if name[0] == "A" else max(nights // 4, 20), tpls, with_outlier=(sigma < 100e-6))
    tpls = build(55.0, 600.0)
    print("\nM4: the paper's busy daytime window 09:00-14:00 (5 h, 9,000 shots): lift 20/h, 5/h, 20/h; foyer 100, 25, 100/h; cars 60/h; stairs 5/h")
    day = {"lift": 20 * 1 + 5 * 2.5 + 20 * 1.5, "foyer": 100 * 1 + 25 * 2.5 + 100 * 1.5, "car": 60 * 5.0, "stairs": 5 * 5.0}
    run("  sigma  70.7 µrad, the paper's day rates", 9_000, day, 70.7e-6, max(nights // 10, 10), tpls)
    print("\nthe brief's own 16 h daytime (28,800 shots) at its tables' day totals (S12.md 2.1: 80 + 215.5 + 1117.5 + 1040 events a day, 2,285 in 16 h)")
    d16 = {"stairs": 80.0, "lift": 150.0, "foyer": 1010.0, "car": 960.0}
    run("  sigma  70.7 µrad, whole-window rule", 28_800, d16, 70.7e-6, max(nights // 20, 5), tpls)
