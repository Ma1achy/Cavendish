"""How many shots does one crossing mask (the window rule, N = 101, mean + 5 std)? One member alone in a 3,000-shot run,
sigma = 70.7 µrad, 30 repeats at random sub-shot arrival; also S12's M3 bound (no masked shot more than 120 shots from
the member's presence). Run after masking.py (imports it)."""
import numpy as np

import masking as M

tpls = M.build(55.0, 600.0)
sigma = 70.7e-6
thr = M.threshold(sigma, np.random.default_rng(10_000))
shots = 3000
print(f"threshold {1e6 * thr:.1f} µrad; one member per run, mean masked shots and the farthest masked shot from the member's presence (shots)")
for name, mass in (("foyer", 75.0), ("foyer", 100.0), ("car", 1000.0), ("car", 3000.0), ("stairs", 75.0)):
    taus, vals = tpls[name]
    counts, far = [], []
    for s in range(30):
        rng = np.random.default_rng(s)
        a = 3000.0 + rng.uniform(0.0, 2.0)  # scene seconds (mid-run), sub-shot offset random
        tk = np.arange(shots) * 2.0
        sig = mass * np.interp(tk - a, taus, vals, left=0.0, right=0.0)
        x = sig + rng.normal(0.0, sigma, shots)
        m = M.rolling_sigma(x) > thr
        idx = np.where(m)[0] + M.N // 2  # centre shot of each window
        counts.append(len(idx))
        first, last = int(a // 2), int((a + taus[-1]) // 2)
        far.append(max(first - idx.min(), idx.max() - last, 0) if len(idx) else 0)
    present = int(taus[-1] // 2) + 1
    print(f"  {name:6s} {mass:6.0f} kg: present {present:3d} shots; masked {np.mean(counts):6.1f} shots (range {min(counts)}-{max(counts)}); farthest masked shot {max(far)} shots from its presence")
x = np.random.default_rng(1).normal(0, sigma, shots)
print("control: no member:", int((M.rolling_sigma(x) > thr).sum()), "shots masked")
