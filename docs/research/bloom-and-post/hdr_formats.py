"""CPU audit of the HDR target, the tone-curve move, MSAA resolve and exposure for docs/research/bloom-and-post.md.
numpy only; seconds; deterministic (seeded).

Criteria, written BEFORE running:
 Q  Format round trip.  Linear colours (an 8-bit sRGB albedo times a light multiplier 0.02 .. 1.5, plus the sun-lit and
    glow range up to 8) are quantised to rgba16float, then to rg11b10ufloat (round to nearest, and truncation as the
    other bound), then run through the Khronos PBR Neutral curve and encoded to 8-bit sRGB.  Criterion: rgba16float
    changes at most 1 code in 1 % of the colours and no colour by 2 codes; rg11b10ufloat is reported as measured
    (no criterion: this is what decides the format).  Control: a 8-bit unorm (linear, no sRGB) intermediate must fail
    (it bands the darks).
 R  Resolve.  An edge pixel of an emitter (radiance E in 1..1000 on a background of 0.2) with k of 4 samples covered.
    Today's picture is the tone curve per sample, then the hardware resolve (average of the decoded values).  Criterion:
    resolving the HDR samples by a plain average then tone-mapping differs from today by at most 2 sRGB codes for E <= 1
    (the curve is near linear there) and is reported for E > 1; the Karis-weighted resolve (1/(1+luma)) is reported too.
 X  Exposure.  A mean-log luminance meter with and without percentile rejection, for a lamp that fills 0.0001 %,
    1 % and 10 % of the frame: the EV shift.  Criterion (no flicker from a sub-pixel emitter): below 0.001 EV at 0.0001 %.
"""

import math

import numpy as np

rng = np.random.default_rng(7)


def srgb_decode(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb_encode_u8(l):
    l = np.clip(l, 0, 1)
    e = np.where(l <= 0.0031308, 12.92 * l, 1.055 * np.power(l, 1 / 2.4) - 0.055)
    return np.floor(e * 255 + 0.5).astype(np.int32)


def neutral(c):
    """Khronos PBR Neutral, from the pbrNeutral.glsl of github.com/KhronosGroup/ToneMapping (read this session)."""
    c = np.array(c, dtype=np.float64)
    start = 0.8 - 0.04
    d = 1.0 - start
    x = c.min(axis=-1, keepdims=True)
    off = np.where(x < 0.08, x - 6.25 * x * x, 0.04)
    c = c - off
    peak = c.max(axis=-1, keepdims=True)
    new_peak = 1.0 - d * d / (peak + d - start)
    scaled = c * (new_peak / np.maximum(peak, 1e-30))
    g = 1.0 - 1.0 / (0.15 * (peak - new_peak) + 1.0)
    mixed = scaled * (1 - g) + new_peak * g
    return np.where(peak < start, c, mixed)


def q_float(x, mbits, rounding="nearest"):
    """Unsigned small float with 5 exponent bits (bias 15) and `mbits` mantissa bits; denormals; saturating."""
    x = np.maximum(x, 0.0)
    e = np.floor(np.log2(np.maximum(x, 2.0**-30)))
    e = np.maximum(e, -14)
    step = 2.0 ** (e - mbits)
    q = x / step
    q = np.round(q) if rounding == "nearest" else np.floor(q)
    out = q * step
    vmax = (2 - 2.0**-mbits) * 2.0**15
    return np.minimum(out, vmax)


def q_f16(x):
    return np.asarray(x, dtype=np.float64).astype(np.float16).astype(np.float64)


def q_rg11b10(x, rounding="nearest"):
    out = np.empty_like(x)
    out[..., 0] = q_float(x[..., 0], 6, rounding)
    out[..., 1] = q_float(x[..., 1], 6, rounding)
    out[..., 2] = q_float(x[..., 2], 5, rounding)
    return out


def test_format():
    n = 400_000
    alb = rng.integers(0, 256, size=(n, 3)) / 255.0
    lin = srgb_decode(alb)
    mult = np.exp(rng.uniform(np.log(0.02), np.log(1.5), size=(n, 1)))
    hdr_hi = np.exp(rng.uniform(np.log(1.0), np.log(8.0), size=(n, 1)))
    hi = rng.random((n, 1)) < 0.2
    c = lin * np.where(hi, hdr_hi, mult)
    ref = srgb_encode_u8(neutral(c))
    rows = [
        ("rgba16float", q_f16(c)),
        ("rg11b10ufloat (nearest)", q_rg11b10(c, "nearest")),
        ("rg11b10ufloat (truncate)", q_rg11b10(c, "trunc")),
        ("CONTROL rgba8unorm linear", np.round(np.clip(c, 0, 1) * 255) / 255),
    ]
    print("== Q format round trip, %d colours" % n)
    for name, qc in rows:
        got = srgb_encode_u8(neutral(qc))
        d = np.abs(got - ref).max(axis=1)
        print(
            f"  {name:28s} differs by >=1 code: {100*(d>=1).mean():6.2f} %   >=2 codes: {100*(d>=2).mean():6.3f} %   max {d.max()}"
        )
    # darks only (the sky and shaded faces), where the packed format is weakest
    dark = lin * rng.uniform(0.005, 0.05, size=(n, 1))
    ref_d = srgb_encode_u8(neutral(dark))
    for name, qc in (("rgba16float", q_f16(dark)), ("rg11b10ufloat (nearest)", q_rg11b10(dark))):
        d = np.abs(srgb_encode_u8(neutral(qc)) - ref_d).max(axis=1)
        print(f"  darks, {name:22s} >=1 code: {100*(d>=1).mean():6.2f} %   >=2: {100*(d>=2).mean():6.3f} %   max {d.max()}")
    # the blue channel of rg11b10 has 5 mantissa bits: its worst relative step
    print(f"  worst relative step: f16 {2.0**-11:.2e}, rg/11 {2.0**-7:.2e}, b/10 {2.0**-6:.2e}")


def luma(c):
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def test_resolve():
    print("== R resolve of an edge pixel (background 0.2 grey, emitter white of radiance E, k of 4 samples covered)")
    bg = np.array([0.2, 0.2, 0.2])
    print("   E      k   today(codes)  avg-then-tone   karis-then-tone   (difference in sRGB codes vs today, green channel)")
    worst = {1: 0, 10: 0, 100: 0, 1000: 0}
    for E in (1, 10, 100, 1000):
        for k in (1, 2, 3):
            samples = np.array([bg * E / 0.2 if i < k else bg for i in range(4)])
            samples = np.array([np.array([E, E, E]) if i < k else bg for i in range(4)])
            # today: tone each sample, the sRGB target decodes, averages in linear, encodes
            t = neutral(samples)
            today = srgb_encode_u8(t.mean(axis=0))
            avg = srgb_encode_u8(neutral(samples.mean(axis=0)))
            w = 1.0 / (1.0 + luma(samples))
            kar = srgb_encode_u8(neutral((samples * w[:, None]).sum(axis=0) / w.sum()))
            worst[E] = max(worst[E], abs(int(avg[1]) - int(today[1])))
            print(f"  {E:5d}  {k}   {int(today[1]):4d}          {int(avg[1]):4d} ({int(avg[1])-int(today[1]):+4d})      {int(kar[1]):4d} ({int(kar[1])-int(today[1]):+4d})")
    print("  worst |avg - today| by E:", worst)


def test_exposure():
    print("== X exposure meters: EV shift when a lamp of radiance 2000 enters a frame of mean 0.2 (1080p, 2.07 M pixels)")
    n = 1920 * 1080
    base = 0.2
    for frac in (1e-6, 1e-4, 1e-2, 1e-1):
        lamp = 2000.0
        k = frac * n
        # mean-log (geometric mean), no rejection
        ev_geo = frac * (math.log2(lamp) - math.log2(base))
        # percentile window 50..95 % on the sorted log luminance: the lamp is rejected while it holds < 5 % of pixels
        ev_win = 0.0 if frac < 0.05 else (frac - 0.05) / 0.45 * (math.log2(lamp) - math.log2(base))
        # arithmetic mean
        ev_mean = math.log2((base * (1 - frac) + lamp * frac) / base)
        print(f"  lamp covers {100*frac:9.5f} % ({k:10.1f} px):  geometric mean {ev_geo:8.5f} EV   50-95 % window {ev_win:8.5f} EV   arithmetic mean {ev_mean:8.5f} EV")


def test_memory():
    print("== memory of the pane targets (MiB), single pane")
    sizes = {"1280x720": (1280, 720), "1920x1080": (1920, 1080), "2560x1440": (2560, 1440), "3840x2160": (3840, 2160)}
    mib = 1 << 20
    print("   size        today(sRGB8 4x MSAA + resolve)   HDR f16 4x + resolve   HDR rg11b10 4x + resolve   + bloom chain (f16, 6 levels)   + resolved f16 1x")
    for name, (w, h) in sizes.items():
        px = w * h
        today = px * 4 * 4 + px * 4  # msaa colour 4 B x4 + resolved 4 B
        f16 = px * 8 * 4 + px * 8
        pk = px * 4 * 4 + px * 4
        chain = sum(px / 4**k * 8 for k in range(1, 7))
        print(
            f"   {name:10s}  {today/mib:8.1f}                        {f16/mib:8.1f}              {pk/mib:8.1f}                {chain/mib:8.1f}                  {px*8/mib:8.1f}"
        )
    print("   (the depth: Depth32Float(Stencil8) x4 and the R32F resolved depth are unchanged and not listed)")


if __name__ == "__main__":
    test_format()
    test_resolve()
    test_exposure()
    test_memory()
