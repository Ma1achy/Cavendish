"""G1-G4 of CRITERIA.md: the statistics of the ground field of S12 section 2.3, on the model, before any Rust.

    python3 -I ground_stats.py [seeds]        (default 10; about a minute)

Field: N stratified-random waves in [0.02, 1] Hz, the i-th frequency uniform in the i-th of N equal strata,
amplitude a_i = sqrt(2 S(f_i) df) with S the placeholder (Gaussian in log2 f: peak 1e-7 m/sqrt(Hz) at 0.2 Hz, width
0.5 octave read as the standard deviation of the ASD), uniform phases; each wave weighted by the flight's
uniform-gradient transfer H(f) = sinc^2(pi f T), T = 0.73 s (paper-flight-phase, 'Transfer function'), sampled at the
shot times t_k = 2k s for one day. The direction and the propagation delay between towers do not enter a single
point's series. Stdlib + numpy + scipy.
"""
import sys

import numpy as np
from scipy import stats

F_LO, F_HI, PEAK, F0, WIDTH = 0.02, 1.0, 1e-7, 0.2, 0.5
T_HALF, DT, SHOTS = 0.73, 2.0, 43_200


def asd(f):
    return PEAK * np.exp(-0.5 * (np.log2(f / F0) / WIDTH) ** 2)


def transfer(f):
    return np.sinc(f * T_HALF) ** 2


def draw(n, seed, regular=False):
    rng = np.random.default_rng(seed)
    edges = np.linspace(F_LO, F_HI, n + 1)
    df = np.diff(edges)
    if regular:  # the control: one frequency per 1/3600 Hz on a grid
        f = np.arange(F_LO, F_HI, 1.0 / 3600.0)
        df = np.full_like(f, 1.0 / 3600.0)
    else:
        f = edges[:-1] + rng.uniform(0.0, 1.0, n) * df
    a = np.sqrt(2.0 * asd(f) ** 2 * df) * transfer(f)
    ph = rng.uniform(0.0, 2.0 * np.pi, len(f))
    return f, a, ph


def series(f, a, ph, chunk=256):
    t = np.arange(SHOTS) * DT
    x = np.zeros(SHOTS)
    for s in range(0, len(f), chunk):
        x += (a[s : s + chunk, None] * np.cos(2.0 * np.pi * f[s : s + chunk, None] * t[None, :] + ph[s : s + chunk, None])).sum(axis=0)
    return x


def fold(f):
    return np.abs(f - 0.5 * np.round(f / 0.5))  # aliased frequency at 2 s sampling, in [0, 0.25]


def model_band_variances(edges):
    """The model: integral of S H^2 over [0.02, 1] Hz, each frequency folded into [0, 0.25], summed per band."""
    ff = np.linspace(F_LO, F_HI, 2_000_001)
    mid = 0.5 * (ff[1:] + ff[:-1])
    dens = asd(mid) ** 2 * transfer(mid) ** 2 * np.diff(ff)  # variance density: S = ASD^2 (one-sided), times H^2
    folded = fold(mid)
    return np.array([dens[(folded >= lo) & (folded < hi)].sum() for lo, hi in zip(edges[:-1], edges[1:])]), dens.sum()


def band_variances(x, edges):
    n = len(x)
    w = np.hanning(n)
    spec = np.abs(np.fft.rfft((x - x.mean()) * w)) ** 2
    freqs = np.fft.rfftfreq(n, DT)
    scale = 2.0 / (n * np.sum(w * w))  # variance per unit |X|^2 for a one-sided estimate
    out = [spec[(freqs >= lo) & (freqs < hi)].sum() * scale for lo, hi in zip(edges[:-1], edges[1:])]
    nbins = [int(((freqs >= lo) & (freqs < hi)).sum()) for lo, hi in zip(edges[:-1], edges[1:])]
    return np.array(out), nbins


def acf(x, lags_s):
    n = len(x)
    xc = x - x.mean()
    m = 1 << (2 * n - 1).bit_length()
    sp = np.fft.rfft(xc, m)
    c = np.fft.irfft(sp * np.conj(sp), m)[:n]
    k = (np.asarray(lags_s) / DT).astype(int)
    biased = c[k] / c[0]
    unbiased = (c[k] / (n - k)) / (c[0] / n)
    return biased, unbiased


def model_rho(f, a, lags_s):
    w = a**2
    return np.array([np.sum(w * np.cos(2.0 * np.pi * f * tau)) / np.sum(w) for tau in lags_s])


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    edges = np.geomspace(0.02, 0.25, 7)
    model_var, total_var = model_band_variances(edges)
    print("bands (Hz):", np.round(edges, 4), "model variance per band (m^2):", np.array2string(model_var, precision=3))
    lags = np.arange(3600, 23 * 3600 + 1, 60)
    res = {"ratio": [], "var": [], "kurt": [], "ks": [], "bacf": [], "uacf": [], "mrho": [], "neff": []}
    for seed in range(1, seeds + 1):
        f, a, ph = draw(4096, seed)
        x = series(f, a, ph)
        meas, nb = band_variances(x, edges)
        res["ratio"].append(meas / model_var)
        res["var"].append(x.var() / total_var)
        res["kurt"].append(stats.kurtosis(x))
        res["ks"].append(stats.kstest((x - x.mean()) / x.std(), "norm").pvalue)
        b, u = acf(x, lags)
        res["bacf"].append(np.abs(b).max()); res["uacf"].append(np.abs(u).max())
        res["mrho"].append(np.abs(model_rho(f, a, lags)).max())
        res["neff"].append(np.sum(a**2) ** 2 / np.sum(a**4))
        print(f"seed {seed}: band ratios {np.round(res['ratio'][-1], 3)}, var/model {res['var'][-1]:.3f}, excess kurtosis {res['kurt'][-1]:+.3f}, KS p {res['ks'][-1]:.3f}, "
              f"max |rho| 1-23 h: sample (biased) {res['bacf'][-1]:.3f}, sample (unbiased) {res['uacf'][-1]:.3f}, model {res['mrho'][-1]:.3f}; N_eff {res['neff'][-1]:.0f}", flush=True)
    r = np.array(res["ratio"])
    print(f"bins per band: {nb}")
    print(f"G1 band ratios over seeds: min {r.min():.3f} max {r.max():.3f} (criterion 0.8-1.25):", "PASS" if r.min() >= 0.8 and r.max() <= 1.25 else "FAIL")
    v = np.array(res["var"]); print(f"G2 realised variance / folded integral: {v.min():.3f}..{v.max():.3f} (criterion within 10 %):", "PASS" if np.all(np.abs(v - 1) <= 0.10) else "FAIL")
    k = np.array(res["kurt"]); ks = np.array(res["ks"])
    print(f"G3 excess kurtosis {k.min():+.3f}..{k.max():+.3f} (criterion |.| <= 0.3); KS p > 0.01 in {int((ks > 0.01).sum())} of {seeds} (criterion >= 9 of 10):", "PASS" if np.all(np.abs(k) <= 0.3) and (ks > 0.01).sum() >= 0.9 * seeds else "FAIL")
    print(f"G4 max |rho| over lags 1-23 h, worst seed: sample biased {max(res['bacf']):.3f}, sample unbiased {max(res['uacf']):.3f}, model {max(res['mrho']):.3f} (criterion <= 0.1):",
          "PASS" if max(res["bacf"]) <= 0.1 and max(res["mrho"]) <= 0.1 else "FAIL (see which)")
    print("\ncontrols")
    f, a, ph = draw(4096, 1)
    x = series(f, a, ph)
    meas, _ = band_variances(x * 1.5 ** 0.5 * 1.0, edges)
    r15 = band_variances(x * 1.5, edges)[0] / model_var
    print(f"  G1 control, spectrum x 1.5 (amplitude x sqrt(1.5) -> variance x 1.5): ratios {np.round(r15, 2)} -> outside 0.8-1.25: {bool(np.any(r15 > 1.25))}")
    fr, ar, pr = draw(0, 1, regular=True)
    print(f"  G4 control, regular grid 1/3600 Hz ({len(fr)} waves): model rho(3600 s) = {model_rho(fr, ar, [3600.0])[0]:.3f} (criterion >= 0.5 to fail the property)")
    x1 = series(f[:1], np.array([1.0]), ph[:1])
    print(f"  G3 control, one wave: excess kurtosis {stats.kurtosis(x1):+.3f} (a sinusoid: -1.5)")
    print("\nN sweep of the model's worst |rho| over 1-23 h (10 seeds each), N_eff, and in how many seeds the criterion (<= 0.1) holds:")
    for n in (2048, 4096, 8192, 16384):
        w = []
        ne = []
        for seed in range(1, 11):
            f, a, ph = draw(n, seed)
            w.append(np.abs(model_rho(f, a, lags)).max()); ne.append(np.sum(a**2) ** 2 / np.sum(a**4))
        print(f"  N = {n:6d}: worst model |rho| {max(w):.3f} (median {np.median(w):.3f}); holds in {int(np.sum(np.array(w) <= 0.1))} of 10 seeds; N_eff {np.mean(ne):.0f}; 1/sqrt(2 N_eff) = {1 / np.sqrt(2 * np.mean(ne)):.3f}")
