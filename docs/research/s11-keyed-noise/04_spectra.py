"""C5, C6, C7: spectra of the keyed noise against closed-form models, ripple of the OU design, coherence."""
from __future__ import annotations

import math
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import OUTerm, WienerTerm, fft, gauss, hann, log_bins, welch_psd, welch_segments  # noqa: E402

SEG = 256
NSAMP = 2**15
DT = 1.0


# ------------------------------------------------------------ design of a power law from OU terms
def design(alpha: float, f_lo: float, f_hi: float, ppd: int, margin: float, amp: float = 1.0):
    """Terms (tau_i, sigma_i^2) whose continuous one-sided PSD approximates amp * f^-alpha on [f_lo, f_hi].

    tau log-spaced, sigma_i^2 = c tau_i^(alpha-1), c = amp (2 pi)^alpha sin(pi alpha / 2) ln(r) / (2 pi)
    (derived in the note, section 4.2). Valid for 0 < alpha < 2.
    """
    tmin = 1.0 / (2 * math.pi * f_hi) / 10 ** margin
    tmax = 10 ** margin / (2 * math.pi * f_lo)
    n = math.ceil(math.log10(tmax / tmin) * ppd) + 1
    r = (tmax / tmin) ** (1.0 / (n - 1))
    c = amp * (2 * math.pi) ** alpha * math.sin(math.pi * alpha / 2) * math.log(r) / (2 * math.pi)
    return [(tmin * r ** i, c * (tmin * r ** i) ** (alpha - 1)) for i in range(n)]


def psd_cont(terms, f: float) -> float:
    w = 2 * math.pi * f
    return sum(s2 * 4 * tau / (1 + (w * tau) ** 2) for tau, s2 in terms)


def psd_sampled(terms, f: float, T: float) -> float:
    """One-sided PSD of the terms sampled every T (AR(1) per term), x^2/Hz."""
    tot = 0.0
    for tau, s2 in terms:
        a = math.exp(-T / tau)
        tot += s2 * 2 * T * (1 - a * a) / (1 - 2 * a * math.cos(2 * math.pi * f * T) + a * a)
    return tot


def c6() -> None:
    print("C6 ripple of the OU design against amp f^-alpha on [1e-6, 0.2] Hz (max |dB| over 4000 log-spaced f)")
    print("   alpha  terms/decade  margin(decades)  terms   max |dB|   at band edges |dB|")
    fs = [1e-6 * (0.2 / 1e-6) ** (i / 3999) for i in range(4000)]
    for alpha in (1.0, 0.5, 1.5):
        for ppd in (1, 2, 3, 4, 6):
            for margin in (0.5, 1.0, 1.5):
                terms = design(alpha, 1e-6, 0.2, ppd, margin)
                db = [10 * math.log10(psd_cont(terms, f) / (f ** -alpha)) for f in fs]
                print(f"   {alpha:4.1f}   {ppd:6d}        {margin:5.1f}          {len(terms):4d}   {max(abs(v) for v in db):7.3f}   {abs(db[0]):.3f}, {abs(db[-1]):.3f}")
    # normalisation: the sampled closed form integrates to the sum of variances
    terms = design(1.0, 1e-4, 0.4, 2, 1.0)
    T = 1.0
    # log-spaced trapezoid (a midpoint rule on a linear grid misses the narrow low-frequency Lorentzians)
    n = 40000
    f0, f1 = 1e-9, 0.5 / T
    grid = [f0 * (f1 / f0) ** (i / n) for i in range(n + 1)]
    vals = [psd_sampled(terms, f, T) for f in grid]
    integ = sum(0.5 * (vals[i] + vals[i + 1]) * (grid[i + 1] - grid[i]) for i in range(n))
    print(f"   sampled PSD integrates (log trapezoid, 1e-9 Hz to Nyquist) to {integ:.6f} vs sum of variances {sum(s for _, s in terms):.6f}")
    print()
    print("C6 supplement (added after the first table; not pre-registered): interior ripple vs edge error, 4 terms/decade, band [1e-6, 0.2] Hz")
    print("   alpha  margin   interior max |dB| (one decade in from each edge)   edge max |dB|   terms")
    fs_in = [1e-5 * (0.02 / 1e-5) ** (i / 1999) for i in range(2000)]
    for alpha in (0.5, 1.0, 1.5):
        for margin in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
            terms = design(alpha, 1e-6, 0.2, 4, margin)
            inner = max(abs(10 * math.log10(psd_cont(terms, f) / (f ** -alpha))) for f in fs_in)
            edge = max(abs(10 * math.log10(psd_cont(terms, f) / (f ** -alpha))) for f in (1e-6, 0.2))
            print(f"   {alpha:4.1f}   {margin:5.1f}      {inner:8.4f}                                       {edge:8.4f}      {len(terms)}")


# ------------------------------------------------------------ one realisation per kind
def series(kind: str, seed: int, n: int = NSAMP) -> list[float]:
    if kind == "white":
        return [gauss(seed, 16, 0, k) for k in range(n)]
    if kind == "lorentzian":
        t = OUTerm(1.0, 20.0, seed, 0, 0)
        cache: dict = {}
        return [t.value(k * DT, cache) for k in range(n)]
    if kind == "walk":
        t = WienerTerm(0.01, seed, 0, 0)
        cache = {}
        return [t.value(1e5 + k * DT, cache) for k in range(n)]
    ppd = 2 if kind == "1/f ppd2" else 4
    terms = design(1.0, 1e-4, 0.4, ppd, 1.0)
    ts = [OUTerm(s2, tau, seed, i, 0) for i, (tau, s2) in enumerate(terms)]
    caches: list[dict] = [{} for _ in ts]
    t0 = 3e5
    return [sum(o.value(t0 + k * DT, c) for o, c in zip(ts, caches)) for k in range(n)]


def model(kind: str, f: float) -> float:
    if kind == "white":
        return 2 * DT
    if kind == "lorentzian":
        return psd_sampled([(20.0, 1.0)], f, DT)
    if kind == "walk":
        return 0.01 * DT * DT / (2 * math.sin(math.pi * f * DT) ** 2)
    ppd = 2 if kind == "1/f ppd2" else 4
    return psd_sampled(design(1.0, 1e-4, 0.4, ppd, 1.0), f, DT)


def realisation(args):
    kind, seed = args
    x = series(kind, seed)
    return welch_psd(x, DT, SEG)[1]


# ------------------------------------------------------------ measured estimator spread (white noise)
def white_rep(seed: int):
    return welch_psd([gauss(seed, 99, 0, k) for k in range(NSAMP)], DT, SEG)[1]


def bin_stats(freqs, bins, reps: list[list[float]]):
    """Mean over reps of the relative bin average, and its SD (the measured K_eff)."""
    out = []
    for b in bins:
        vals = []
        for p in reps:
            vals.append(sum(p[k] for k in b) / len(b) / (2 * DT))
        m = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
        out.append((m, sd))
    return out


def c5(pool: Pool) -> None:
    freqs = [k / (SEG * DT) for k in range(SEG // 2 + 1)]
    bins = log_bins(freqs, 4.0 / (SEG * DT), 0.5 / DT * 1.0001, 12)
    nseg = len(welch_segments([0.0] * NSAMP, SEG))
    w = hann(SEG)
    c1 = abs(sum(wi * wi * complex(math.cos(2 * math.pi * i / SEG), -math.sin(2 * math.pi * i / SEG)) for i, wi in enumerate(w))) / sum(wi * wi for wi in w)
    print(f"C5 Welch: {NSAMP} samples at {DT} s, segments {SEG}, Hann, 50 % overlap -> {nseg} segments; adjacent-bin periodogram correlation |C1|^2 = {c1 * c1:.3f}")
    reps = pool.map(white_rep, range(1000, 1060))
    st = bin_stats(freqs, bins, reps)
    print("   measured on 60 white realisations: relative SD of each log-bin average (the SE used below):")
    print("   bin  freq range (Hz)         n_freqs  mean (white level / 2dt)   SD")
    for i, ((m, sd), b) in enumerate(zip(st, bins)):
        print(f"   {i:3d}  {freqs[b[0]]:.4f}-{freqs[b[-1]]:.4f}   {len(b):5d}      {m:8.4f}               {sd:.4f}")
    sd_rel = [sd / m for m, sd in st]
    k_eff = [1.0 / (s * s) / len(b) for s, b in zip(sd_rel, bins)]
    print(f"   -> implied independent estimates per bin / n_freqs: {', '.join(f'{k:.2f}' for k in k_eff)} (single-bin K_eff = {nseg / (1 + 2 / 36):.0f} if adjacent-segment correlation is 1/6)")
    print()
    for kind in ("white", "lorentzian", "walk", "1/f ppd2", "1/f ppd4"):
        nseed = 24 if kind == "white" else 6
        ps = pool.map(realisation, [(kind, 500 + s) for s in range(nseed)])
        beyond2 = beyond3 = cells = 0
        first = None
        for si, p in enumerate(ps):
            zs = []
            for i, b in enumerate(bins):
                est = sum(p[k] for k in b) / len(b)
                mod = sum(model(kind, freqs[k]) for k in b) / len(b)
                z = (est / mod - 1) / sd_rel[i]
                zs.append(z)
                cells += 1
                beyond2 += abs(z) > 2
                beyond3 += abs(z) > 3
            if si == 0:
                first = zs
        print(f"   {kind:11s} seed 500: z by bin [{', '.join(f'{z:+.1f}' for z in first)}]  -> {'PASS' if all(abs(z) < 3 for z in first) else 'FAIL'}")
        print(f"   {'':11s} over {nseed} seeds: cells beyond 2 SE {beyond2}/{cells} = {beyond2 / cells:.3f} (expect 0.046), beyond 3 SE {beyond3}/{cells} = {beyond3 / cells:.4f} (expect 0.0027); realisations with any bin beyond 3 SE: {sum(any(abs((sum(p[k] for k in b) / len(b)) / (sum(model(kind, freqs[k]) for k in b) / len(b)) - 1) / sd_rel[i] > 3 for i, b in enumerate(bins)) for p in ps)}/{nseed}")
    # control: the model with exponent off by 0.2 on the 1/f series (the note's N3 control)
    ps = pool.map(realisation, [("1/f ppd4", 500)])
    p = ps[0]
    wrong = design(1.2, 1e-4, 0.4, 4, 1.0)
    zs = []
    for i, b in enumerate(bins):
        est = sum(p[k] for k in b) / len(b)
        # normalise the wrong model to agree at the geometric centre, as a user adjusting only the amplitude would
        scale = psd_sampled(design(1.0, 1e-4, 0.4, 4, 1.0), 0.02, DT) / psd_sampled(wrong, 0.02, DT)
        mod = scale * sum(psd_sampled(wrong, freqs[k], DT) for k in b) / len(b)
        zs.append((est / mod - 1) / sd_rel[i])
    print(f"   control: 1/f series against the exponent-1.2 model (amplitude matched at 0.02 Hz): z by bin [{', '.join(f'{z:+.1f}' for z in zs)}] -> {'FAIL (as it must)' if any(abs(z) >= 3 for z in zs) else 'PASSES: the control is too weak'}")


# ------------------------------------------------------------ C7 coherence
def pair_white(args):
    f, seed = args
    sh = [gauss(seed, 1, 0, k) for k in range(NSAMP)]
    a = [math.sqrt(1 - f) * gauss(seed, 2, 1, k) + math.sqrt(f) * s for k, s in enumerate(sh)]
    b = [math.sqrt(1 - f) * gauss(seed, 2, 2, k) + math.sqrt(f) * s for k, s in enumerate(sh)]
    return coherence(a, b)


def pair_tree(args):
    f, seed = args[0], args[1]
    stagger = args[2] if len(args) > 2 else 0.25
    own_a, own_b, grp = OUTerm(1.0, 20.0, seed, 0, 1), OUTerm(1.0, 20.0, seed, 0, 2), OUTerm(1.0, 20.0, seed, 0, 1000)
    ca, cb, cg = {}, {}, {}
    a, b = [], []
    for k in range(NSAMP):
        t = 2e5 + k * DT
        g = grp.value(t, cg)
        a.append(math.sqrt(1 - f) * own_a.value(t, ca) + math.sqrt(f) * g)
        b.append(math.sqrt(1 - f) * own_b.value(t + stagger * DT, cb) + math.sqrt(f) * grp.value(t + stagger * DT, cg))
    return coherence(a, b)


def coherence(a: list[float], b: list[float]) -> list[float]:
    sa, sb = welch_segments(a, SEG), welch_segments(b, SEG)
    out = []
    for k in range(SEG // 2 + 1):
        pab = sum(x[k] * y[k].conjugate() for x, y in zip(sa, sb))
        paa = sum(abs(x[k]) ** 2 for x in sa)
        pbb = sum(abs(y[k]) ** 2 for y in sb)
        out.append(abs(pab) / math.sqrt(paa * pbb))
    return out


def c7(pool: Pool) -> None:
    freqs = [k / (SEG * DT) for k in range(SEG // 2 + 1)]
    bins = log_bins(freqs, 4.0 / (SEG * DT), 0.5 / DT * 1.0001, 12)
    print("C7 coherence |gamma| per log bin (mean of |gamma_hat| over the bin's frequencies); null spread measured from 40 white-pair replicates")
    for f in (0.0, 0.3, 0.7):
        reps = pool.map(pair_white, [(f, 3000 + s) for s in range(40)])
        stat = []
        for b in bins:
            v = [sum(r[k] for k in b) / len(b) for r in reps]
            m = sum(v) / len(v)
            sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
            stat.append((m, sd))
        tree = pool.map(pair_tree, [(f, 40 + s) for s in range(4)])
        zs = []
        for r in tree[:1]:
            for (m, sd), b in zip(stat, bins):
                zs.append((sum(r[k] for k in b) / len(b) - m) / sd)
        allz = []
        for r in tree:
            for (m, sd), b in zip(stat, bins):
                allz.append((sum(r[k] for k in b) / len(b) - m) / sd)
        print(f"   f = {f}: white-pair replicates give mean |gamma_hat| per bin [{', '.join(f'{m:.3f}' for m, _ in stat)}] (the target |gamma| = {f}; the excess over it is the estimator's bias at K = 255)")
        print(f"          tree pair, staggered by a quarter cycle, 4 seeds: z by bin (seed 1) [{', '.join(f'{z:+.1f}' for z in zs)}], worst |z| over 4 seeds {max(abs(z) for z in allz):.2f} -> {'PASS' if max(abs(z) for z in allz) < 3 else 'FAIL'}")
    # control: towers with distinct group seeds but f = 0.7 claimed: coherence far below
    def ctl(seed):
        return None
    print("   control (f = 0 tower pair judged against the f = 0.7 replicate spread): ", end="")
    reps7 = pool.map(pair_white, [(0.7, 3000 + s) for s in range(40)])
    tree0 = pool.map(pair_tree, [(0.0, 40)])[0]
    zs = []
    for b in bins:
        v = [sum(r[k] for k in b) / len(b) for r in reps7]
        m = sum(v) / len(v)
        sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
        zs.append((sum(tree0[k] for k in b) / len(b) - m) / sd)
    print(f"worst |z| {max(abs(z) for z in zs):.1f} -> {'FAIL (as it must)' if max(abs(z) for z in zs) >= 3 else 'PASSES: control too weak'}")


def gamma_pred(f_share: float, freq: float, stagger: float, tau: float = 20.0, T: float = DT, nmax: int = 20000) -> float:
    """Predicted |gamma| of two copies of f_share * (OU tau) + own parts, sampled every T, second one delayed by stagger*T."""
    num = 0j
    den = 0.0
    for n in range(-nmax, nmax + 1):
        fn = freq + n / T
        s = 4 * tau / (1 + (2 * math.pi * fn * tau) ** 2)
        num += s * complex(math.cos(2 * math.pi * fn * stagger * T), -math.sin(2 * math.pi * fn * stagger * T))
        den += s
    return f_share * abs(num) / den


def c7b(pool: Pool) -> None:
    freqs = [k / (SEG * DT) for k in range(SEG // 2 + 1)]
    bins = log_bins(freqs, 4.0 / (SEG * DT), 0.5 / DT * 1.0001, 12)
    R = 24
    print("C7b coherence of tree pairs against the analytic aliased prediction (A11); 24 replicates per case")
    worst_all = 0.0
    for stagger in (0.0, 0.25):
        for f in (0.3, 0.7):
            reps = pool.map(pair_tree, [(f, 100 + s, stagger) for s in range(R)])
            zs = []
            for b in bins:
                v = [sum(r[k] for k in b) / len(b) for r in reps]
                m = sum(v) / R
                sd = math.sqrt(sum((x - m) ** 2 for x in v) / (R - 1))
                pred = sum(gamma_pred(f, freqs[k], stagger) for k in b) / len(b)
                zs.append((m - pred) / (sd / math.sqrt(R)))
            worst_all = max(worst_all, max(abs(z) for z in zs))
            print(f"   delay {stagger} cycle, f = {f}: z by bin [{', '.join(f'{z:+.1f}' for z in zs)}]  predicted |gamma| in the top bin {sum(gamma_pred(f, freqs[k], stagger) for k in bins[-1]) / len(bins[-1]):.3f}")
            if (stagger, f) == (0.25, 0.7):
                ctl = []
                for b in bins:
                    v = [sum(r[k] for k in b) / len(b) for r in reps]
                    m = sum(v) / R
                    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (R - 1))
                    pred = sum(gamma_pred(0.3, freqs[k], stagger) for k in b) / len(b)
                    ctl.append((m - pred) / (sd / math.sqrt(R)))
                print(f"   control: the f = 0.7 data against the f = 0.3 prediction: worst |z| {max(abs(z) for z in ctl):.1f} -> {'FAIL (as it must)' if max(abs(z) for z in ctl) >= 3.5 else 'PASSES: control too weak'}")
    print(f"   worst |z| over the 48 cells {worst_all:.2f} (criterion < 3.5) -> {'PASS' if worst_all < 3.5 else 'FAIL'}")


if __name__ == "__main__":
    import sys as _s
    c6()
    print()
    with Pool(4) as pool:
        if len(_s.argv) > 1 and _s.argv[1] == "c7b":
            c7b(pool)
            _s.exit(0)
        c5(pool)
        print()
        c7(pool)
        print()
        c7b(pool)
