"""Seeded simulations behind docs/research/profiler.md section 6.4 and 6.3 (numpy and scipy only).

Run: python3 docs/research/profiler/stats_sim.py > docs/research/profiler/stats_sim.out.txt
Every draw comes from numpy's default_rng with the seeds written here, so the output is reproducible.
"""

import numpy as np
from scipy import stats

THETA = 0.02  # the practical threshold on a span's change (log-ratio), 2 %
Q = 0.05  # the false discovery rate asked for


def bh(p, q=Q):
    """Benjamini-Hochberg: a boolean mask of the rejected hypotheses."""
    m = len(p)
    order = np.argsort(p)
    ok = p[order] <= q * (np.arange(1, m + 1) / m)
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
    mask = np.zeros(m, bool)
    mask[order[:k]] = True
    return mask


def flags_t(d):
    """The rule: paired t on each span's log ratios, BH over spans, and |estimate| >= THETA."""
    n, m = d.shape
    est = d.mean(0)
    se = d.std(0, ddof=1) / np.sqrt(n)
    p = 2 * stats.t.sf(np.abs(est / se), n - 1)
    return bh(p) & (np.abs(est) >= THETA)


def flags_signflip_exact(d):
    """The sign-flip (exact, on the mean) for comparison: the smallest p is 2/2^n."""
    n, m = d.shape
    signs = np.array(np.meshgrid(*[[1, -1]] * n)).reshape(n, -1).T if n <= 14 else None
    obs = np.abs(d.mean(0))
    p = np.array([(np.abs((signs @ d[:, j]) / n) >= obs[j] - 1e-15).mean() for j in range(m)])
    return bh(p) & (np.abs(d.mean(0)) >= THETA), p


def power(n, delta, sigma, m, reps, seed, true_others=0):
    """Share of runs in which the one span with a real change is flagged, with m-1 unchanged spans."""
    rng = np.random.default_rng(seed)
    hit = 0
    for _ in range(reps):
        mu = np.zeros(m)
        mu[0] = delta
        d = rng.normal(mu, sigma, (n, m))
        hit += flags_t(d)[0]
    return hit / reps


def false_flags(n, sigma, m, reps, seed, k_true=0, delta=0.05, common=0.0):
    """Runs with at least one false flag (FWER-like), and the mean false discovery proportion."""
    rng = np.random.default_rng(seed)
    any_false, fdp = 0, []
    for _ in range(reps):
        mu = np.zeros(m)
        mu[:k_true] = delta
        c = rng.normal(0, common, (n, 1))
        d = rng.normal(mu, sigma, (n, m)) + c
        f = flags_t(d)
        false = f[k_true:].sum()
        any_false += false > 0
        fdp.append(false / max(f.sum(), 1))
    return any_false / reps, float(np.mean(fdp))


def coverage(n, sigma, reps, seed, contaminate=0.0):
    """Coverage of the nominal 95 % intervals for the mean log ratio: t, percentile bootstrap of the median."""
    rng = np.random.default_rng(seed)
    cov_t, cov_b = 0, 0
    delta = 0.03
    for _ in range(reps):
        x = rng.normal(delta, sigma, n)
        if contaminate:
            bad = rng.random(n) < contaminate
            x = x + bad * rng.normal(0, 0.15, n)
        half = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
        cov_t += abs(x.mean() - delta) <= half
        b = np.median(rng.choice(x, (1000, n)), axis=1)
        cov_b += np.percentile(b, 2.5) <= delta <= np.percentile(b, 97.5)
    return cov_t / reps, cov_b / reps


def wilcoxon_power(n, delta, sigma, m, reps, seed, contaminate=0.0):
    rng = np.random.default_rng(seed)
    hit_w, hit_t = 0, 0
    for _ in range(reps):
        mu = np.zeros(m)
        mu[0] = delta
        d = rng.normal(mu, sigma, (n, m))
        if contaminate:
            bad = rng.random((n, m)) < contaminate
            d = d + bad * rng.normal(0, 0.15, (n, m))
        pw = np.array([stats.wilcoxon(d[:, j]).pvalue for j in range(m)])
        hit_w += (bh(pw) & (np.abs(np.median(d, 0)) >= THETA))[0]
        hit_t += flags_t(d)[0]
    return hit_w / reps, hit_t / reps


def main():
    print("== 1. The reviewer's case: n = 7, sign-flip + BH, delta +5 %, sigma 3 % ==")
    for m in (1, 5, 20, 100):
        rng = np.random.default_rng(1)
        hit = 0
        reps = 300
        for _ in range(reps):
            mu = np.zeros(m)
            mu[0] = 0.05
            d = rng.normal(mu, 0.03, (7, m))
            f, p = flags_signflip_exact(d)
            hit += f[0]
        print(f"   m={m:3d}: detection {hit / reps:.2f}   (smallest sign-flip p = {2 / 2 ** 7:.4f}; BH needs p <= {0.05 / m:.5f})")
    print("   paired t at n = 7, BH, same case:")
    for m in (1, 5, 20):
        print(f"   m={m:3d}: detection {power(7, 0.05, 0.03, m, 3000, 2):.3f}")

    print("\n== 2. Power of the chosen rule (paired t on log ratios, BH over m spans, |est| >= 2 %) ==")
    print("   one real +5 % span among m-1 unchanged, sigma 3 %: the worst case for BH")
    print("   n    m=1   m=5   m=20")
    for n in (7, 8, 10, 12, 14, 16):
        print(f"   {n:2d}  " + "  ".join(f"{power(n, 0.05, 0.03, m, 4000, 10 + n):.3f}" for m in (1, 5, 20)))
    print("   at sigma 6 %:")
    for n in (12, 16, 20):
        print(f"   {n:2d}  " + "  ".join(f"{power(n, 0.05, 0.06, m, 4000, 40 + n):.3f}" for m in (1, 5, 20)))
    print("   a +2.5 % change (the size filter's neighbourhood), sigma 3 %, m=20:")
    for n in (12, 20, 30):
        print(f"   {n:2d}  {power(n, 0.025, 0.03, 20, 4000, 70 + n):.3f}")

    print("\n== 3. False flags at delta = 0 and false discovery proportion, m = 20 ==")
    for n in (12, 16):
        for sigma in (0.01, 0.03, 0.06):
            any_f, fdp = false_flags(n, sigma, 20, 6000, 100 + n)
            print(f"   n={n} sigma={sigma:.2f}: runs with any false flag {any_f:.4f}   mean FDP {fdp:.4f}")
    print("   with 4 of 20 spans really +5 % (FDR check, expect mean FDP <= 0.05):")
    for n in (12,):
        any_f, fdp = false_flags(n, 0.03, 20, 6000, 120, k_true=4)
        print(f"   n={n}: runs with any false flag {any_f:.4f}   mean FDP {fdp:.4f}")
    print("   with a common run-to-run drift of sd 2 % shared by every span (a pair's machine speed):")
    any_f, fdp = false_flags(12, 0.03, 20, 6000, 130, common=0.02)
    print(f"   n=12: runs with any false flag {any_f:.4f}   mean FDP {fdp:.4f}")
    print("   (the common factor moves every span together, so one run can flag many: the canary's job, section 6.4)")

    print("\n== 4. Coverage of the nominal 95 % interval (mean log ratio), sigma 3 % ==")
    for n in (7, 12, 16):
        ct, cb = coverage(n, 0.03, 4000, 200 + n)
        print(f"   n={n:2d}: t-interval {ct:.3f}   percentile bootstrap of the median {cb:.3f}")
    ct, cb = coverage(12, 0.03, 4000, 250, contaminate=0.1)
    print(f"   n=12 with 10 % of pairs hit by a 15 % load spike: t-interval {ct:.3f}  bootstrap {cb:.3f}")

    print("\n== 5. Heavy tails: paired t against the signed-rank test (Wilcoxon), n = 12, +5 %, sigma 3 %, m = 20 ==")
    for c in (0.0, 0.1, 0.2):
        w, t = wilcoxon_power(12, 0.05, 0.03, 20, 1500, 300 + int(c * 100), contaminate=c)
        print(f"   {c * 100:3.0f} % of pairs hit by a 15 % spike: power t {t:.3f}  signed-rank {w:.3f}")


def mde(n, sigma, m, level=0.9):
    """Per-span minimum detectable effect (log ratio) at the given power, BH worst case (one real change among m)."""
    return (stats.t.ppf(1 - 0.05 / m / 2, n - 1) + stats.t.ppf(level, n - 1)) * sigma / np.sqrt(n)


def mde_check():
    print("\n== 6. The per-span MDE: power at delta = MDE should be about 0.90 ==")
    for n, sigma, m in ((12, 0.03, 20), (12, 0.06, 20), (16, 0.03, 20), (12, 0.015, 20)):
        d = mde(n, sigma, m)
        print(f"   n={n} sigma={sigma:.3f} m={m}: MDE {d * 100:.2f} %   measured power there {power(n, d, sigma, m, 4000, 500 + n):.3f}")


def slow_frames(x, k=None, floor_ms=0.25, floor_share=0.20, sigmas=3.0, frame_floor_ms=0.5):
    """Spans that explain the slowest frames. x: frames x spans, ms.

    1. The slow set is the slowest max(20, 1 %) frames by the sum (fewer than 200 frames: no report).
    2. The slow frames must be distinct: their excess over the rest is at least `sigmas` robust spreads of the
       rest (1.4826 * MAD of the frame times) and at least frame_floor_ms. Otherwise there is no entry: the slow
       frames are the ordinary tail of the jitter.
    3. An entry is a span whose extra ms in the slow frames is at least floor_ms and floor_share of the excess,
       and which is the largest contributor (over its own median) in at least 3 of the slow frames.
    """
    n, m = x.shape
    if n < 200:
        return np.array([], int), np.zeros(m), False
    k = k or max(20, int(np.ceil(0.01 * n)))
    f = x.sum(1)
    slow = np.argsort(f)[-k:]
    rest = np.setdiff1d(np.arange(n), slow)
    excess = f[slow].mean() - f[rest].mean()
    spread = 1.4826 * np.median(np.abs(f[rest] - np.median(f[rest])))
    extra = x[slow].mean(0) - x[rest].mean(0)
    if excess < max(frame_floor_ms, sigmas * spread):
        return np.array([], int), extra, False
    top = np.argmax(x[slow] - np.median(x, axis=0), axis=1)
    top_counts = np.bincount(top, minlength=m)
    keep = (extra >= floor_ms) & (extra >= floor_share * excess) & (top_counts >= 3)
    return np.nonzero(keep)[0], extra, True


def slow_frame_study():
    print("\n== 7. The slow-frame differential: entries per run, 600 frames, 40 spans, 15 % jitter ==")
    reps = 400
    means = np.linspace(0.1, 2.0, 40)

    def frames(rng, n=600):
        return means * rng.lognormal(0, 0.15, (n, 40))

    rng = np.random.default_rng(7)
    ent = [len(slow_frames(frames(rng))[0]) for _ in range(reps)]
    print(f"   flat workload: runs with any entry {np.mean(np.array(ent) > 0):.3f} (of {reps}); mean entries {np.mean(ent):.3f}")

    rng = np.random.default_rng(8)
    ent, wrong = [], []
    for _ in range(reps):
        x = frames(rng)
        cells = rng.choice(600 * 40, 20, replace=False)
        x.flat[cells] *= 4.0  # 20 isolated 4x hitches at random span-frames (the reviewer's case)
        e = slow_frames(x)[0]
        ent.append(len(e))
        wrong.append(len(set(e) - set(cells % 40)))  # an entry for a span that never hitched
    print(f"   20 isolated 4x hitches at random span-frames: runs with any entry {np.mean(np.array(ent) > 0):.3f}; mean entries {np.mean(ent):.3f}")
    print(f"      entries for a span that never hitched: {int(np.sum(wrong))} in {reps} runs (an entry here is a span that really hitched in 3 or more of the slowest frames)")

    rng = np.random.default_rng(9)
    hits, first = 0, 0
    for _ in range(reps):
        x = frames(rng)
        stall = rng.choice(600, 25, replace=False)
        x[stall, 17] += 6.0  # span 17 stalls for 6 ms in 25 frames
        e, extra, _ = slow_frames(x)
        hits += 17 in e
        first += len(e) > 0 and e[np.argmax(extra[e])] == 17
    print(f"   one span stalling 6 ms in 25 frames: found {hits / reps:.3f}; ranked first {first / reps:.3f}")


if __name__ == "__main__":
    main()
    mde_check()
    slow_frame_study()
