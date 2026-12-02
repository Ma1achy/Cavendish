"""Indicative only (no pass mark): the paper's 16.3 % -> 45.7 % when five rodents are added (Fig. 6 and its text).

A rodent is present for a path of `path` seconds, then absent; arrivals Poisson at `rate` per hour so that
`rate x path / 3600` are present on average. While present it adds its Fig. 3 level (38 µrad at D ~ 10 m, h = -15 m,
the mean of the five digitised members; or ~100 µrad over a centred patch, replay_fig3.py's control). The anthropogenic
part is masking.py's reading A. Run after masking.py (imports it).
"""
import numpy as np

import masking as M

tpls = M.build(55.0, 600.0)
shots = 14_400
sigma = 70.7e-6
thr = M.threshold(sigma, np.random.default_rng(10_000))
A = {"lift": 8.0, "foyer": 10.0, "car": 10.0}
print("night, sigma 70.7 µrad, anthropogenic reading A (paper: 16.3 %) plus rodents (paper: 45.7 %)")
for level, path, rate, label in ((38e-6, 96.0, 187.5, "brief: 187.5 an hour x 96 s (5 present on average), level 38 µrad"),
                                 (100e-6, 96.0, 187.5, "same, centred patch level 100 µrad"),
                                 (38e-6, 30.0, 600.0, "5 present on average, but 30 s paths"),
                                 (38e-6, 1e9, 0.0, "control: five rodents always present (no steps)")):
    fr, fr0 = [], []
    for s in range(40):
        rng = np.random.default_rng(100 + s)
        sig, _ = M.day_signal(rng, shots, A, M.MASS, tpls)
        rod = np.zeros(shots)
        if path < 1e8:
            n = rng.poisson(rate * 8.0)
            for a in rng.uniform(-path, shots * 2.0, n):
                i0 = max(int(np.ceil(a / 2.0)), 0); i1 = min(int(np.ceil((a + path) / 2.0)), shots)
                if i1 > i0:
                    rod[i0:i1] += level
        else:
            rod += 5 * level
        x0 = sig + rng.normal(0, sigma, shots)
        x1 = x0 + rod
        fr0.append(M.masked_fraction(x0, thr)); fr.append(M.masked_fraction(x1, thr))
    print(f"  {label:70s}: with rodents {100 * np.mean(fr):5.1f} % (without {100 * np.mean(fr0):4.1f} %)")
