"""Reference implementation for the keyed-noise note (standard library only).

Everything here uses only + - * / sqrt, integer arithmetic and `struct` bit casts on IEEE doubles, so
a Rust port that does the same operations in the same order gives the same bits (checked against
`lab.rs` by `07_cross_check.py`). `math.sqrt` is correctly rounded (IEEE 754), as Rust's `f64::sqrt`.
`math.log`, `math.exp`, `math.sin` and the like are never used inside the sampler; they appear only
in the *checks* of a result, and say so.
"""
from __future__ import annotations

import cmath
import math
import struct
from typing import Callable

M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15

# Stream constants proposed for cav-sim::noise (the existing ones are STREAM_JITTER = 1, STREAM_LOSS = 2).
STREAM_NOISE_WHITE = 16
STREAM_NOISE_TREE = 17


def mix(z: int) -> int:
    """SplitMix64's output function, Stafford's variant 13 (as `cadence::mix`)."""
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def keyed(seed: int, stream: int, tower: int, shot: int) -> int:
    """`cav_core::cadence::keyed`, word for word."""
    w = mix((seed + GOLDEN) & M64)
    w = mix(((w ^ stream) + GOLDEN) & M64)
    w = mix(((w ^ tower) + GOLDEN) & M64)
    return mix(((w ^ shot) + GOLDEN) & M64)


# ---------------------------------------------------------------------------------------------
# Portable ln and exp: + - * / and bit casts only.
# ---------------------------------------------------------------------------------------------
def to_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def from_bits(b: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", b))[0]


# ln 2 split so that k * LN2_HI is exact for |k| < 2^11 (the low 32 bits of LN2_HI are zero).
LN2_HI = from_bits(0x3FE62E42FEE00000)
LN2_LO = from_bits(0x3DEA39EF35793C76)
INV_LN2 = from_bits(0x3FF71547652B82FE)
SQRT2 = from_bits(0x3FF6A09E667F3BCD)


def ln_portable(x: float) -> float:
    """Natural logarithm of a positive normal double, by atanh series on the mantissa.

    x = m 2^e with m in [sqrt(1/2), sqrt(2)); ln m = 2 atanh s, s = (m - 1)/(m + 1), |s| <= 0.1716,
    the series cut after s^25 (truncation below 1e-20). Not for subnormals, zero, negatives or NaN.
    """
    b = to_bits(x)
    e = ((b >> 52) & 0x7FF) - 1023
    m = from_bits((b & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000)
    if m > SQRT2:
        m *= 0.5
        e += 1
    s = (m - 1.0) / (m + 1.0)
    s2 = s * s
    p = 1.0 / 25.0
    for k in (23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3):
        p = p * s2 + 1.0 / k
    p = p * s2 + 1.0
    return float(e) * LN2_HI + (2.0 * s * p + float(e) * LN2_LO)


def exp_portable(x: float) -> float:
    """exp(x) for -700 <= x <= 0, by range reduction (k ln 2) and a degree-15 Taylor sum."""
    k = math.floor(x * INV_LN2 + 0.5)  # floor of a double is exact
    r = (x - k * LN2_HI) - k * LN2_LO
    p = 0.0
    fact = [1.0]
    for n in range(1, 16):
        fact.append(fact[-1] * n)
    for n in range(15, -1, -1):
        p = p * r + 1.0 / fact[n]
    return p * from_bits(((k + 1023) & 0x7FF) << 52)


# ---------------------------------------------------------------------------------------------
# Gaussian from one keyed word: Wichura's AS241 PPND16 on a 52-bit uniform.
# ---------------------------------------------------------------------------------------------
_A = (3.3871328727963666080, 1.3314166789178437745e2, 1.9715909503065514427e3, 1.3731693765509461125e4,
      4.5921953931549871457e4, 6.7265770927008700853e4, 3.3430575583588128105e4, 2.5090809287301226727e3)
_B = (1.0, 4.2313330701600911252e1, 6.8718700749205790830e2, 5.3941960214247511077e3, 2.1213794301586595867e4,
      3.9307895800092710610e4, 2.8729085735721942674e4, 5.2264952788528545610e3)
_C = (1.42343711074968357734, 4.63033784615654529590, 5.76949722146069140550, 3.64784832476320460504,
      1.27045825245236838258, 2.41780725177450611770e-1, 2.27238449892691845833e-2, 7.74545014278341407640e-4)
_D = (1.0, 2.05319162663775882187, 1.67638483018380384940, 6.89767334985100004550e-1, 1.48103976427480074590e-1,
      1.51986665636164571966e-2, 5.47593808499534494600e-4, 1.05075007164441684324e-9)
_E = (6.65790464350110377720, 5.46378491116411436990, 1.78482653991729133580, 2.96560571828504891230e-1,
      2.65321895265761230930e-2, 1.24266094738807843860e-3, 2.71155556874348757815e-5, 2.01033439929228813265e-7)
_F = (1.0, 5.99832206555887937690e-1, 1.36929880922735805310e-1, 1.48753612908506148525e-2,
      7.86869131145613259100e-4, 1.84631831751005468180e-5, 1.42151175831644588870e-7, 2.04426310338993978564e-15)


def _poly(c: tuple[float, ...], r: float) -> float:
    p = c[7]
    for i in (6, 5, 4, 3, 2, 1, 0):
        p = p * r + c[i]
    return p


def ppnd16(p: float, ln: Callable[[float], float] = ln_portable) -> float:
    """AS241 PPND16: the standard-normal quantile of p in (0, 1), accurate to about 1e-16 relative."""
    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        return q * _poly(_A, r) / _poly(_B, r)
    r = p if q < 0.0 else 1.0 - p
    r = math.sqrt(-ln(r))
    if r <= 5.0:
        r -= 1.6
        z = _poly(_C, r) / _poly(_D, r)
    else:
        r -= 5.0
        z = _poly(_E, r) / _poly(_F, r)
    return -z if q < 0.0 else z


def gauss_from_word(w: int) -> float:
    """The keyed Gaussian: top 52 bits m -> p = (m + 1/2) / 2^52 (exact in a double, never 0 or 1)."""
    return ppnd16(((w >> 12) + 0.5) / 4503599627370496.0)


def gauss(seed: int, stream: int, tower: int, shot: int) -> float:
    return gauss_from_word(keyed(seed, stream, tower, shot))


# ---------------------------------------------------------------------------------------------
# The keyed bridge tree: one Ornstein-Uhlenbeck term (or a Wiener process) evaluated at any time.
# ---------------------------------------------------------------------------------------------
def zigzag(n: int) -> int:
    return (n << 1) if n >= 0 else ((-n << 1) - 1)


def node_key(level: int, index: int) -> int:
    return (level << 56) | zigzag(index)


class OUTerm:
    """x(t) with covariance sigma^2 exp(-|dt|/tau), as a piecewise-linear function on a dyadic grid.

    Root grid spacing D0 = 2^R with D0 / tau in [16, 32) (adjacent roots are then independent to
    e^-16 = 1.1e-7 in correlation); leaf spacing h = D0 / 2^levels with `levels` fixed per term
    (the default gives h = tau / 512 or finer). Every node is a keyed Gaussian:
    key = keyed(seed, STREAM_NOISE_TREE + term, tower_or_group, node_key(level, parent index)).
    """

    def __init__(self, sigma2: float, tau: float, seed: int, term: int, who: int, leaf_over_tau: float = 1 / 512):
        self.sigma = math.sqrt(sigma2)
        self.tau = tau
        self.seed, self.stream, self.who = seed, STREAM_NOISE_TREE + (term << 8), who
        r = 0
        while 2.0 ** r < 16.0 * tau:
            r += 1
        while r > -40 and 2.0 ** (r - 1) >= 16.0 * tau:
            r -= 1
        self.R = r
        self.D0 = 2.0 ** r
        j = 0
        while self.D0 / 2.0 ** j > tau * leaf_over_tau:
            j += 1
        self.J = j
        self.h = self.D0 / 2.0 ** j
        # a_j = exp(-d_j / tau), d_j = D0 / 2^j: one portable exp at the top, then square roots down.
        a = [exp_portable(-self.D0 / tau)]
        for _ in range(self.J):
            a.append(math.sqrt(a[-1]))
        self.a = a
        self.c = [0.0] + [a[j] / (1.0 + a[j] * a[j]) for j in range(1, self.J + 1)]
        self.v = [0.0] + [self.sigma * math.sqrt((1.0 - a[j] * a[j]) / (1.0 + a[j] * a[j])) for j in range(1, self.J + 1)]
        self.draws = 0  # Gaussians drawn (for cost accounting)

    def g(self, level: int, index: int) -> float:
        self.draws += 1
        return gauss(self.seed, self.stream, self.who, node_key(level, index))

    def root(self, n: int, cache: dict | None = None) -> float:
        if cache is not None and (0, n) in cache:
            return cache[(0, n)]
        v = self.sigma * self.g(0, n)
        if cache is not None:
            cache[(0, n)] = v
        return v

    def value(self, t: float, cache: dict | None = None) -> float:
        J = self.J
        N = math.floor(t / self.h)  # exact: division by a power of two
        s = t / self.h - N  # exact
        n0 = N >> J
        left, right = self.root(n0, cache), self.root(n0 + 1, cache)
        for j in range(1, J + 1):
            p = N >> (J - j + 1)
            if cache is not None and (j, p) in cache:
                mid = cache[(j, p)]
            else:
                mid = self.c[j] * (left + right) + self.v[j] * self.g(j, p)
                if cache is not None:
                    cache[(j, p)] = mid
            if (N >> (J - j)) & 1:
                left = mid
            else:
                right = mid
        return (1.0 - s) * left + s * right


class WienerTerm:
    """W(t), W(0) = 0, variance q |t| (one-sided PSD 2q / (2 pi f)^2), two-sided, |t| < D0."""

    def __init__(self, q: float, seed: int, term: int, who: int, D0: float = 2.0 ** 40, h: float = 2.0 ** -10):
        self.q, self.D0, self.h = q, D0, h
        self.seed, self.stream, self.who = seed, STREAM_NOISE_TREE + (term << 8), who
        self.J = round(math.log2(D0 / h))
        self.v = [0.0] + [math.sqrt(q * (D0 / 2.0 ** j) / 2.0) for j in range(1, self.J + 1)]
        self.draws = 0

    def g(self, level: int, index: int) -> float:
        self.draws += 1
        return gauss(self.seed, self.stream, self.who, node_key(level, index))

    def value(self, t: float, cache: dict | None = None) -> float:
        J = self.J
        side = 1 if t >= 0 else -1
        a = abs(t)
        assert a < self.D0
        # on t >= 0 the interval is [0, D0]; for t < 0 the mirror image with its own root
        far = math.sqrt(self.q * self.D0) * self.g(0, 0 if side > 0 else -1)
        left, right = 0.0, far
        N = math.floor(a / self.h)
        s = a / self.h - N
        for j in range(1, J + 1):
            p = N >> (J - j + 1)
            idx = p if side > 0 else -p - 1
            key = (j, idx)
            if cache is not None and key in cache:
                mid = cache[key]
            else:
                mid = 0.5 * (left + right) + self.v[j] * self.g(j, idx)
                if cache is not None:
                    cache[key] = mid
            if (N >> (J - j)) & 1:
                left = mid
            else:
                right = mid
        return (1.0 - s) * left + s * right


# ---------------------------------------------------------------------------------------------
# Spectra: a plain radix-2 FFT, Welch's estimator, log bins.
# ---------------------------------------------------------------------------------------------
def fft(x: list[complex]) -> list[complex]:
    n = len(x)
    assert n & (n - 1) == 0
    a = list(x)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    m = 2
    while m <= n:
        w = [cmath.exp(-2j * math.pi * k / m) for k in range(m // 2)]
        for s in range(0, n, m):
            for k in range(m // 2):
                u = a[s + k]
                t = w[k] * a[s + k + m // 2]
                a[s + k] = u + t
                a[s + k + m // 2] = u - t
        m <<= 1
    return a


def hann(n: int) -> list[float]:
    return [0.5 - 0.5 * math.cos(2.0 * math.pi * (i + 0.5) / n) for i in range(n)]  # periodic-ish, centred


def welch_segments(x: list[float], seg: int, overlap: float = 0.5) -> list[list[complex]]:
    """Hann-windowed, mean-removed FFTs of the segments of x (the first seg/2+1 bins kept)."""
    step = int(seg * (1.0 - overlap))
    w = hann(seg)
    out = []
    for s in range(0, len(x) - seg + 1, step):
        chunk = x[s:s + seg]
        mean = sum(chunk) / seg
        f = fft([complex((v - mean) * wi) for v, wi in zip(chunk, w)])
        out.append(f[:seg // 2 + 1])
    return out


def welch_psd(x: list[float], dt: float, seg: int) -> tuple[list[float], list[float], int]:
    """One-sided PSD (units^2/Hz) at bins k/(seg dt), k = 0..seg/2, and the segment count."""
    segs = welch_segments(x, seg)
    w = hann(seg)
    u = sum(wi * wi for wi in w)
    p = [0.0] * (seg // 2 + 1)
    for f in segs:
        for k, v in enumerate(f):
            p[k] += (v.real * v.real + v.imag * v.imag)
    scale = 2.0 * dt / (u * len(segs))
    p = [v * scale for v in p]
    p[0] /= 2.0
    p[-1] /= 2.0
    freqs = [k / (seg * dt) for k in range(seg // 2 + 1)]
    return freqs, p, len(segs)


def log_bins(freqs: list[float], lo: float, hi: float, nbins: int) -> list[list[int]]:
    edges = [lo * (hi / lo) ** (i / nbins) for i in range(nbins + 1)]
    bins: list[list[int]] = [[] for _ in range(nbins)]
    for k, f in enumerate(freqs):
        if f < lo or f >= hi:
            continue
        for i in range(nbins):
            if edges[i] <= f < edges[i + 1]:
                bins[i].append(k)
                break
    return bins


def pearson(a: list[float], b: list[float]) -> float:
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    saa = sum((x - ma) ** 2 for x in a)
    sbb = sum((y - mb) ** 2 for y in b)
    return sab / math.sqrt(saa * sbb)
