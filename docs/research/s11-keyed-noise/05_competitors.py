"""The competitors: FFT-synthesised blocks (independent and variance-preserving cross-fade), truncated
fractional differencing (Kasdin), random-frequency spectral sums. What each leaves at a join, in numbers."""
from __future__ import annotations

import math
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import fft, gauss, welch_psd  # noqa: E402

LB = 256  # block length of the FFT synthesis (samples)


def tk_block(seed: int, n: int, length: int = LB) -> list[float]:
    """One periodic 1/f block by Timmer-Koenig synthesis (random Gaussian Fourier coefficients), keyed by n."""
    half = length // 2
    spec = [0j] * length
    for k in range(1, half):
        amp = math.sqrt(length / k)  # S ~ 1/f, f = k/length
        spec[k] = complex(gauss(seed, 5, n, 2 * k), gauss(seed, 5, n, 2 * k + 1)) * amp / math.sqrt(2)
        spec[length - k] = spec[k].conjugate()
    spec[half] = complex(gauss(seed, 5, n, length) * math.sqrt(length / half), 0)
    x = fft([v.conjugate() for v in spec])  # inverse up to conjugation and scale; the signal is real
    return [v.real / math.sqrt(length) for v in x]


def independent(seed: int, i0: int, count: int) -> list[float]:
    out: list[float] = []
    n = i0 // LB
    while len(out) < count + (i0 % LB):
        out += tk_block(seed, n)
        n += 1
    return out[i0 % LB:i0 % LB + count]


def crossfade(seed: int, i0: int, count: int, hop: int = LB // 2) -> list[float]:
    """Variance-preserving cross-fade of 50 %-overlapping blocks: y = cos(theta) B_n + sin(theta) B_{n+1}."""
    out = []
    cache: dict[int, list[float]] = {}

    def blk(n: int) -> list[float]:
        if n not in cache:
            cache[n] = tk_block(seed, n)
        return cache[n]

    for t in range(i0, i0 + count):
        n, r = divmod(t, hop)
        theta = (math.pi / 2) * (r + 0.5) / hop
        # sample t lies in the second half of block n (position hop + r) and the first half of block n + 1 (position r)
        out.append(math.cos(theta) * blk(n)[hop + r] + math.sin(theta) * blk(n + 1)[r])
    return out


def seam_independent(seed: int):
    d = LB // 16
    t = 40 * LB
    across = independent(seed, t - d, 2 * d + 1)
    inc_b = (across[2 * d] - across[0]) ** 2
    ins = []
    for k in range(12):
        t2 = 40 * LB + 20 + 17 * k
        w = independent(seed, t2 - d, 2 * d + 1)
        ins.append((w[2 * d] - w[0]) ** 2)
    return inc_b, sum(ins) / len(ins)


def seam_crossfade(seed: int):
    hop = LB // 2
    d = hop // 16
    edge = 40 * hop  # a block boundary of the fade: weights 1 / 0
    centre = 40 * hop + hop // 2  # fade centre: weights equal
    a = crossfade(seed, edge - d, 2 * d + 1)
    b = crossfade(seed, centre - d, 2 * d + 1)
    return (b[2 * d] - b[0]) ** 2, (a[2 * d] - a[0]) ** 2  # centre / edge


def ratio_se(rows):
    a = [r[0] for r in rows]
    b = [r[1] for r in rows]
    n = len(rows)
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a) / (n - 1)
    vb = sum((x - mb) ** 2 for x in b) / (n - 1)
    cab = sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (n - 1)
    r = ma / mb
    se = r * math.sqrt(max(va / ma ** 2 + vb / mb ** 2 - 2 * cab / (ma * mb), 0) / n)
    return r, se


def blocks_psd(seed: int):
    """Welch PSD (segments 2048, 32 blocks' worth) of independent-block 1/f noise vs the 1/f it is meant to be."""
    x = independent(seed, 0, 2**15)
    return welch_psd(x, 1.0, 2048)[1]


def crossfade_psd(seed: int):
    return welch_psd(crossfade(seed, 0, 2**15), 1.0, 2048)[1]


def sweep_job(seed: int):
    """Increment variances at several delta for the independent blocks (boundary / inside) and the cross-fade (centre / edge)."""
    out = []
    for dd in (LB // 16, LB // 8, LB // 4, LB // 2):
        t = 40 * LB
        a = independent(seed, t - dd, 2 * dd + 1)
        ins = []
        for k in range(4):
            t2 = 40 * LB + 20 + 29 * k
            w = independent(seed, t2 - dd, 2 * dd + 1)
            ins.append((w[2 * dd] - w[0]) ** 2)
        out.append(((a[2 * dd] - a[0]) ** 2, sum(ins) / len(ins)))
    hop = LB // 2
    for dd in (hop // 16, hop // 8, hop // 4, hop // 2):
        edge, centre = 40 * hop, 40 * hop + hop // 2
        a = crossfade(seed, edge - dd, 2 * dd + 1)
        b = crossfade(seed, centre - dd, 2 * dd + 1)
        out.append(((b[2 * dd] - b[0]) ** 2, (a[2 * dd] - a[0]) ** 2))
    return out


def fir_table() -> None:
    print("Kasdin's fractional differencing as an FIR on keyed white noise: h_0 = 1, h_k = h_{k-1} (k - 1 + alpha/2)/k, truncated at W taps")
    print("  |H_W(f)|^2 / (2 sin(pi f))^(-alpha) at fractions of 1/W (alpha = 1; the ideal filter has infinite memory)")
    print("   W        f=1/(100W)   1/(10W)    1/W      10/W")
    for W in (16, 256, 4096):
        h = [1.0]
        for k in range(1, W):
            h.append(h[-1] * (k - 1 + 0.5) / k)
        row = []
        for frac in (1 / 100, 1 / 10, 1.0, 10.0):
            f = frac / W
            w = 2 * math.pi * f
            re = sum(hk * math.cos(w * k) for k, hk in enumerate(h))
            im = sum(hk * math.sin(w * k) for k, hk in enumerate(h))
            ideal = (2 * math.sin(w / 2)) ** -1.0
            row.append((re * re + im * im) / ideal)
        print(f"   {W:5d}    {row[0]:9.4f}   {row[1]:7.4f}   {row[2]:7.4f}  {row[3]:7.4f}")
    print("  variance of the truncated filter output per W (sum h_k^2), ideal infinite:", ", ".join(f"W={W}: {sum(((math.gamma(k + 0.5) / (math.gamma(0.5) * math.factorial(k))) if k < 150 else 1 / math.sqrt(math.pi * k)) ** 2 for k in range(W)):.3f}" for W in (16, 256, 4096)))


def lines_table() -> None:
    print("Random-frequency spectral sums: lines needed so that a Welch bin of width 1/L_seg holds >= 20 lines up to f_max, and the cost per sample")
    print("   f_max (Hz)   L_seg (s)    lines M     sin+cos per sample (M)   at 25 ns per portable sin_cos_turns call (an assumption, S29 will measure)")
    for fmax, lseg in ((0.2, 1e3), (0.2, 1e4), (0.2, 1e5), (1e-2, 1e5)):
        m = int(20 * fmax * lseg)
        print(f"   {fmax:8.3f}   {lseg:9.0e}   {m:9d}   {m:14d}               {m * 25e-9 * 1e6:10.1f} us/sample")
    print("   excess kurtosis of a sum of M equal-amplitude random-phase cosines: -3/(2M); with Gaussian amplitudes: 0 exactly but the spectrum is a line spectrum of M lines")


def main() -> None:
    with Pool(4) as pool:
        print("Competitor 1: independent TK blocks (L = 256), 1/f target, 1500 seeds")
        r, se = ratio_se(pool.map(seam_independent, range(1, 1501), chunksize=25))
        print(f"  seam statistic (increment variance across a block boundary / inside a block, delta = L/16): {r:.3f} +- {se:.3f}  z = {(r - 1) / se:+.1f}   (a correct process gives 1)")
        ps = pool.map(blocks_psd, range(1, 25))
        freqs = [k / 2048 for k in range(1025)]
        def avg(lo, hi):
            ks = [k for k in range(1, 1025) if lo <= freqs[k] < hi]
            return sum(sum(p[k] for k in ks) / len(ks) for p in ps) / len(ps), len(ks)
        ref_f = (0.05, 0.1)
        ref, _ = avg(*ref_f)
        ref_centre = (ref_f[0] * ref_f[1]) ** 0.5
        print("  Welch PSD (segments 2048 = 8 blocks, 24 seeds) relative to ideal 1/f, normalised at 0.05-0.1 cycles/sample:")
        for lo, hi in ((0.0005, 0.001), (0.001, 0.002), (0.002, 0.004), (0.004, 0.008), (0.008, 0.016), (0.016, 0.032)):
            v, nk = avg(lo, hi)
            centre = (lo * hi) ** 0.5
            print(f"     f in [{lo:.4f}, {hi:.4f}): measured/ideal = {(v / ref) * (centre / ref_centre):.3f}   (block rate 1/L = {1 / LB:.4f})")
        print()
        print("Competitor 2: variance-preserving cross-fade of 50 %-overlapping TK blocks (hop 128), 1500 seeds")
        r, se = ratio_se(pool.map(seam_crossfade, range(1, 1501), chunksize=25))
        print(f"  seam statistic (increment variance at a fade centre / at a fade edge, delta = hop/16): {r:.3f} +- {se:.3f}  z = {(r - 1) / se:+.1f}")
        dth = (math.pi / 2) * (2 * (128 // 16)) / 128
        print(f"  analytic: covariance at lag 2 delta is attenuated by cos(2 delta pi / (2 hop)) = {math.cos(dth):.4f} at the fade centre (the cross-fade identity cos(t1 - t2))")
        ps = pool.map(crossfade_psd, range(1, 25))
        ref, _ = avg(*ref_f)
        print("  the same Welch measurement on the cross-faded blocks (24 seeds):")
        for lo, hi in ((0.0005, 0.001), (0.001, 0.002), (0.002, 0.004), (0.004, 0.008), (0.008, 0.016), (0.016, 0.032)):
            v, nk = avg(lo, hi)
            centre = (lo * hi) ** 0.5
            print(f"     f in [{lo:.4f}, {hi:.4f}): measured/ideal = {(v / ref) * (centre / ref_centre):.3f}")
        print()
        print("  seam statistic at other delta (added after the first run, not pre-registered): 1500 seeds")
        rows = pool.map(sweep_job, range(1, 1501), chunksize=25)
        names = [f"independent blocks, boundary/inside, delta = L/{16 // 1}", "independent, delta = L/8", "independent, delta = L/4", "independent, delta = L/2",
                 "cross-fade, centre/edge, delta = hop/16", "cross-fade, delta = hop/8", "cross-fade, delta = hop/4", "cross-fade, delta = hop/2"]
        for i, nm in enumerate(names):
            r, se = ratio_se([row[i] for row in rows])
            print(f"     {nm:56s}: {r:.3f} +- {se:.3f}  (z = {(r - 1) / se:+.1f})")
    print()
    fir_table()
    print()
    lines_table()


if __name__ == "__main__":
    main()
