"""Throwaway CPU audit for docs/research/lod-transitions.md (numpy only; no engine code).

Criteria written BEFORE measuring (a result outside them is reported, not tuned):
  A  Pixel size of a drawn cell at the clipmap's seam band: the claim "cells are 3 to 10 px, not under 1 px".
  B  Band-ordering: the Euclidean distance at which level k+1 first appears should not depend on the
     direction by more than 1.15x if the shells are spheres; the clipmap's cubes should give about 1.7x.
  C  Monotone approach: along a straight approach to a point, its drawn level never rises again
     (target 0 rises); measured for the snapped boxes alone and for a distance rule with hysteresis.
  D  Coarse ground: height error of three coarse-cell rules on the town's own relief (surrogate of
     recipe::sines, same octave weights, relief 0.25 m, wavelength 60 m): conservative ('any cover'),
     majority, occupancy-fraction. Bound proposed: |error| <= 0.05 cell for the fraction rule.
  E  Mass: drawn volume over true volume for the conservative rule on a slab and a thin-walled box.
Run:  python3 lod_audit.py     (about 10 s)
"""
import numpy as np

THETA = np.radians(35.0) / 1080.0          # cav_sim::clipmap::NOMINAL_PIXEL (FOV_Y 35 deg over 1080 rows)
N, SNAP = 16, 3.0                           # MAX_RING, SEAM_SNAP
W = max(0.1 * N, 0.125)
D0 = N - SNAP - W                           # seam_band(16) = (11.4, 1.6) finer bricks
PITCH = 0.1                                 # dev::town
rng = np.random.default_rng(7)


def part_a():
    print("== A  cell size on screen at the seam band (n=16, theta=%.3e rad/px)" % THETA)
    print("  finer cell at band start %.1f bricks (= %.0f cells): %.2f px; coarse cell %.2f px"
          % (D0, 32 * D0, 1 / (32 * D0 * THETA), 2 / (32 * D0 * THETA)))
    print("  coarse cell at band end   %.1f bricks: %.2f px; at its hole edge (16 finer bricks): %.2f px;"
          " at its own outer edge: %.2f px" % (D0 + W, 2 / (32 * (D0 + W) * THETA), 2 / (32 * 16 * THETA),
                                                1 / (32 * 16 * THETA)))
    f = 540 / np.tan(np.radians(17.5))
    print("  band's width on a flat ground seen from height H (level pair k -> k+1), rows of a 1080 px pane:")
    for k in range(4):
        side = 32 * PITCH * 2 ** k
        for H in (2.0, 20.0, 100.0):
            s0, s1 = D0 * side, (D0 + W) * side
            rows = f * H * (1 / s0 - 1 / s1)
            print("   pair %d->%d band %.1f..%.1f m (%.1f m wide)  H=%5.0f m: %6.1f rows"
                  % (k, k + 1, s0, s1, s1 - s0, H, rows))


def levels(cam, n=N, count=6):
    """cav_sim::world::clipmap::levels for a camera in level-0 brick units (floats)."""
    c = 2 * np.floor(np.floor(cam) / 2).astype(np.int64)
    out = []
    for lv in range(count):
        if lv > 0:
            c = 2 * np.floor_divide(c, 4)
        out.append((c - n, c + n))
    return out


def box_level(p_bricks, cam):
    """Smallest level whose snapped box holds point p (level-0 brick units, float)."""
    boxes = levels(cam)
    for lv, (lo, hi) in enumerate(boxes):
        k = np.floor(p_bricks / 2 ** lv)
        if np.all(k >= lo) and np.all(k < hi):
            return lv
    return len(boxes)


def part_b():
    print("== B  direction dependence of where level k+1 starts (boxes alone, then the seam band)")
    dirs = {"axis x": np.array([1, 0, 0.]), "diag xy": np.array([1, 1, 0.]) / 2 ** .5,
            "diag xyz": np.ones(3) / 3 ** .5}
    for lv in (1, 2, 3):
        res = {name: [] for name in dirs}
        for _ in range(300):
            cam = rng.uniform(-50, 50, 3) * 0 + rng.uniform(0, 64, 3)
            for name, d in dirs.items():
                lo_t = None
                for t in np.arange(1.0, 3000.0, 0.5):
                    if box_level(cam + d * t, cam) >= lv:
                        lo_t = t
                        break
                res[name].append(lo_t)
        line = "  level >= %d begins (level-0 bricks, Euclid):" % lv
        for name, v in res.items():
            v = np.array(v, float)
            line += "  %s %.0f..%.0f" % (name, v.min(), v.max())
        print(line)
    print("  seam band (Chebyshev, finer bricks): starts %.1f; Euclid on axis %.1f, on a diagonal %.1f"
          % (D0, D0, D0 * 3 ** .5))


def part_c():
    print("== C  re-coarsening on an approach to a point. Criteria first (review of PR 386, finding I2):")
    print("     C1 the distance rule WITH hysteresis (refine when d < D_k, coarsen when d >= D_k / 0.8, i.e. 25 % more distance) never")
    print("        coarsens on an approach whose backward excursion (d against its running minimum) stays under 25 %;")
    print("     C2 the raw distance rule (no hysteresis) does coarsen on the same approaches (control: it must fail C1);")
    print("     C3 the strict ratchet cannot coarsen on a retreat either, so it is the limit, not the design.")
    D = [11.4 * 2 ** k for k in range(4)]                  # D_k: the distance at which level k+1 begins (bricks)
    for sway in (0.0, 0.05, 0.15, 0.3):
        rises = {"snapped boxes (today)": 0, "raw distance": 0, "hysteresis 0.8": 0, "strict ratchet": 0}
        clean = clean_raw = clean_box = n_small = pts = 0
        for _ in range(150):
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            p = rng.uniform(0, 64, 3)
            phase = rng.uniform(0, 6.28, 3)
            lv, best = 0, None
            seq = {k: [] for k in rises}
            ds = []
            for s_ in np.arange(900.0, 1.0, -0.37):
                cam = p - d * s_ + sway * s_ * np.sin(0.05 * s_ + phase)       # sway proportional to the remaining distance, slow
                dist = float(np.linalg.norm(p - cam))
                ds.append(dist)
                want = sum(dist >= x for x in D)
                while lv < len(D) and dist >= D[lv] / 0.8:
                    lv += 1                                                    # coarsen only past the margin
                while lv > 0 and dist < D[lv - 1]:
                    lv -= 1                                                    # refine as soon as the error exceeds tau
                best = want if best is None else min(best, want)
                seq["snapped boxes (today)"].append(box_level(p, cam))
                seq["raw distance"].append(want)
                seq["hysteresis 0.8"].append(lv)
                seq["strict ratchet"].append(best)
            ds = np.array(ds)
            exc = float((ds / np.minimum.accumulate(ds)).max() - 1)
            pts += 1
            again = {k: any(b > a for a, b in zip(v, v[1:])) for k, v in seq.items()}
            for k in rises:
                rises[k] += again[k]
            if exc < 0.25:
                n_small += 1
                clean_box += not again["snapped boxes (today)"]
                clean += not again["hysteresis 0.8"]
                clean_raw += not again["raw distance"]
        print("  sway %.2f of d: " % sway + ", ".join("%s %d/%d" % (k, v, pts) for k, v in rises.items())
              + " points coarsen again; excursion < 25 %%: hysteresis clean on %d of %d, raw distance clean on %d, today's boxes clean on %d" % (clean, n_small, clean_raw, clean_box))


def part_c2():
    print("== C2  hover: the camera sways +-10 % of d across each switch distance for 400 steps (excursion 20 % < 25 %); level changes counted")
    D = [11.4 * 2 ** k for k in range(4)]
    for k, Dk in enumerate(D):
        raw = hyst = 0
        lv, prev_raw, prev_h = k, k, k
        for t in range(400):
            dist = Dk * (1 + 0.1 * np.sin(0.3 * t))
            want = sum(dist >= x for x in D)
            while lv < len(D) and dist >= D[lv] / 0.8:
                lv += 1
            while lv > 0 and dist < D[lv - 1]:
                lv -= 1
            raw += want != prev_raw
            hyst += lv != prev_h
            prev_raw, prev_h = want, lv
        print("  switch D_%d = %.1f bricks: raw distance rule %3d level changes, hysteresis 0.8 %d (criterion: 0 for hysteresis, > 0 for the control)" % (k + 1, Dk, raw, hyst))


def sines(x, y, lam, seed=3):
    r = np.random.default_rng(seed)
    out = 0.0
    for o, w in enumerate((1 / 1.75, .5 / 1.75, .25 / 1.75)):
        px, py = r.uniform(size=2)
        out = out + w * np.sin(2 * np.pi * (x * 2 ** o / lam + px)) * np.sin(2 * np.pi * (y * 2 ** o / lam + py))
    return out


def part_d():
    print("== D  coarse ground height error, town relief 0.25 m / 60 m, rule by rule (metres, and in cells)")
    relief, lam = 0.25, 60.0
    fine = 0.02
    xs = np.arange(0, 60, fine)
    X, Y = np.meshgrid(xs, xs)
    H = -0.3 + relief * sines(X, Y, lam)
    print("  true surface spans %.2f..%.2f m; steepest slope %.3f" %
          (H.min(), H.max(), np.hypot(*np.gradient(H, fine)).max()))
    for lv in range(4):
        c = PITCH * 2 ** lv
        m = int(round(c / fine))
        if m < 1:
            continue
        nb = H.shape[0] // m
        B = H[:nb * m, :nb * m].reshape(nb, m, nb, m)
        cmax, cmean = B.max(axis=(1, 3)), B.mean(axis=(1, 3))
        cons = np.ceil(cmax / c) * c                   # any cover: column top at the cell boundary above the max
        major = np.round(cmean / c) * c                # majority of the cell's volume
        frac = cmean                                   # occupancy fractions summed down the column
        true = np.repeat(np.repeat(cmean, m, 0), m, 1)
        row = []
        for name, h in (("conservative", cons), ("majority", major), ("fraction", frac)):
            e = np.repeat(np.repeat(h, m, 0), m, 1) - H[:nb * m, :nb * m]
            steps = (np.abs(np.diff(h, axis=1)) > 0.5 * c).mean() * (100 / c) if name != "fraction" else float("nan")
            row.append("%s mean %+.3f max %.3f m (%.2f cell) risers/100m %s"
                       % (name, e.mean(), np.abs(e).max(), np.abs(e).max() / c,
                          "none (a continuous height)" if name == "fraction" else "%.1f" % steps))
        print("  L%d cell %.1f m: " % (lv, c) + " | ".join(row))


def part_e():
    print("== E  drawn volume over true volume, conservative rule, random alignment")
    for s in (0.2, 0.4, 0.8, 1.6, 3.2):
        slab = (0.5 + s) / 0.5                       # the road's 0.5 m edge above ground
        road_w = (7.0 + s) / 7.0
        wall = (0.3 + s) / 0.3                       # a 0.3 m wall
        bld = (10 + s) * (9 + s) * (5 + s) / (10 * 9 * 5)
        print("  cell %.1f m: road width x%.2f, road edge height x%.2f, 0.3 m wall thickness x%.1f, 10x9x5 m box volume x%.2f"
              % (s, road_w, slab, wall, bld))


def part_f():
    print("== F  iso-0.5 surface of box-filtered occupancy fractions (surface nets on f), horizontal plane")
    a = np.linspace(0, 1, 100001)[1:-1]
    # column of full cells below, one cell with fraction a, empty above; true height j + a (j = 0, cell = 1)
    z = np.where(a < 0.5, -0.5 + 0.5 / (1 - a), 0.5 + 1 - 0.5 / a)   # crossing of f = 0.5 between cell centres
    e = z - a
    print("  worst height error %.4f cell at fraction %.3f; mean |e| %.4f cell (criterion <= 0.25)"
          % (np.abs(e).max(), a[np.abs(e).argmax()], np.abs(e).mean()))
    print("  the 'any cover' rule: error uniform in [0, 1) cell (mean 0.5); majority: uniform in [-0.5, 0.5]")


F_PX = 540 / np.tan(np.radians(17.5))       # focal length in pixels at 1080 rows, 35 deg
FACTOR = 1.0 / np.cos(np.arctan(np.hypot(np.tan(np.radians(17.5)) * 16 / 9, np.tan(np.radians(17.5))))) ** 2


def part_g():
    print("== G  the one-pixel rule (criteria first): the switch error E f / d <= 1 px holds when d is chosen from E, E including the swap error (note section 10.2); the distance band's")
    print("     error at its own switch is what we measure (bound: <= 1 px; the owner's target). f = %.0f px, off-axis factor %.2f (16:9 corner)" % (F_PX, FACTOR))
    for e, name in ((1.04, "any-cover (today), max error 1.04 cell"), (0.086, "iso-0.5 plane, 0.086 cell"), (0.25, "curved/slanted bound, 0.25 cell")):
        row = []
        for k in range(1, 5):
            c = PITCH * 2 ** k
            E = e * c
            d_switch = E * F_PX * FACTOR / 1.0
            band_d = D0 * 32 * PITCH * 2 ** (k - 1)           # where today's band starts for level k (finer brick side * 11.4)
            row.append("L%d: switch at %.0f m (band %.0f m, error there %.1f px)" % (k, d_switch, band_d, E * F_PX * FACTOR / band_d))
        print("  %-42s %s" % (name, " | ".join(row)))
    print("  appearance: L0 cubes have shading detail at the voxel scale (0.1 m): E_app = 0.1 m -> L0->L1 at %.0f m for 1 px, %.0f m for 2 px"
          % (0.1 * F_PX * FACTOR, 0.05 * F_PX * FACTOR))
    print("  a 0.3 m wall that the coarse level drops: E = 0.3 m -> kept fine to %.0f m" % (0.3 * F_PX * FACTOR))


def part_h():
    print("== H  what the one-pixel rule costs: surface bricks (32x32 cells a brick, ground only) per level inside a world radius R")
    print("     E_app is the appearance error of the first coarse level: a_app voxels. a_app = 1 is tau_app = 1 px (note section 10.2: one voxel,")
    print("     level 0 kept to 242 m); a_app = 0.5 is tau_app = 2 px; a_app = 0.1 is the FIRST DRAFT of this table (a mistake found in the review of PR 386:")
    print("     it priced the appearance at a tenth of a voxel, which the note did not recommend) and is kept as an arm only so the correction is visible.")
    caps = "caps: 8,192 bricks, 12.6 M vertices (cav-render world.rs)"
    for name, pitch, R in (("town 0.1 m, R 141 m", 0.1, 141.0), ("stress 1 km, 0.05 m, R 700 m", 0.05, 700.0)):
        for a_app in (1.0, 0.5, 0.1):
            for tau in (1.0, 2.0, 4.0):
                E_prev, tot_b, tot_v, out = 0.0, 0, 0, []
                for k in range(0, 12):
                    c = pitch * 2 ** k
                    E = max(0.1 * c, a_app * pitch if k == 1 else 0.0, E_prev)        # monotone; L1 carries the L0 cubes' appearance
                    r_out = min(R, E * F_PX * FACTOR / tau) if k > 0 else 0.0
                    c1 = pitch * 2 ** (k + 1)
                    E1 = max(0.1 * c1, a_app * pitch if k + 1 == 1 else 0.0, E)
                    r_hi = min(R, E1 * F_PX * FACTOR / tau)
                    area = np.pi * max(r_hi ** 2 - min(R, r_out) ** 2, 0.0)
                    bricks = int(np.ceil(area / (32 * c) ** 2))
                    tot_b += bricks
                    tot_v += bricks * 32 * 32
                    if bricks:
                        out.append("L%d %d" % (k, bricks))
                    E_prev = E
                    if r_hi >= R:
                        break
                print("  %-30s a_app %.1f tau %.0f px: %6d bricks %5.2f M vertices (%s) [%s]" % (name, a_app, tau, tot_b, tot_v / 1e6, ", ".join(out), caps))


if __name__ == "__main__":
    part_a(); part_b(); part_c(); part_c2(); part_d(); part_e(); part_f(); part_g(); part_h()
