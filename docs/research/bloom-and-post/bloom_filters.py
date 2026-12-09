"""CPU audit of bloom filters for docs/research/bloom-and-post.md. numpy only; about 3 min; deterministic.

Criteria, written BEFORE running (the note quotes the numbers; the control arm is the filter that should fail):
 E  Energy.  A bloom layer must redistribute light: for an emitter far from the border, sum(bloom) / sum(input)
    is 1 within 1e-9 for a normalised chain (weights summing to 1, tent and 13-tap weights summing to 1).
    Control: the additive chain of the LearnOpenGL article (every level added with weight 1) has gain = number of
    levels; it must fail.
 S  Swim (shift variance).  An impulse moved by whole pixels dx = 0..63 should give the same bloom shifted by dx.
    swim = max over dx of  sum|B(dx) - shift(B(0), dx)| / sum|B(0)|.  Criterion: <= 5 % for a filter to be called
    'stable under camera motion'; a Gaussian by FFT (shift invariant) is the control that must give 0.
 F  Flicker.  A square emitter of flux 40 (radiance x area; sides 0.2, 1 and 2.5 px) is panned along a diagonal for 2 px;
    it is rasterised by (a) one sample a pixel, (b) 4x MSAA (rotated grid), (c) exact box coverage (the footprint-filtered
    ideal).  For probe pixels at 3, 6, 12 and 24 px from the emitter, flicker = max |value - smooth trend| / mean, the
    trend being a degree-5 polynomial in the pan position (a halo that MOVES with the emitter is not flicker; the first
    run of this script measured max - min and counted the motion: that run is superseded, see the note).  Criterion for 'no visible flicker': <= 5 % at radius >= 6 px
    when the input is (c) or (b) after the filter; one sample a pixel is expected to fail for every filter (the
    control: the rasteriser, not the filter, then loses the emitter).
 T  Threshold.  The same pan with a hard threshold of 1 on the radiance before the filter.  Criterion: the total
    bloom energy is invariant to the sub-pixel position (<= 1e-9) without a threshold (linear) and varies with it.
 P  PSF.  Non-negative per-level weights a_k (sum 1) of the dual-filter pyramid are fitted by non-negative least
    squares to a target radial energy profile E(<r); criterion: the realised radius holding 50 % and 90 % of the energy
    is within 15 % of the target's (written before; a Gaussian sigma = 6 px and a power law r0 = 3 px truncated at 64 px).
"""

import sys

import numpy as np

N = 256  # image side in pixels, a power of two
LEVELS = 6


# ----------------------------------------------------------------------------- texture sampling
def bilinear(img, u, v):
    """Sample a single-channel image at texel-edge coordinates (u, v): texel i has its centre at i + 0.5. Clamp to edge."""
    h, w = img.shape
    x = u - 0.5
    y = v - 0.5
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx = x - x0
    fy = y - y0

    def at(yy, xx):
        return img[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)]

    return (
        at(y0, x0) * (1 - fx) * (1 - fy)
        + at(y0, x0 + 1) * fx * (1 - fy)
        + at(y0 + 1, x0) * (1 - fx) * fy
        + at(y0 + 1, x0 + 1) * fx * fy
    )


def grid(h, w, scale):
    """Centres of the destination pixels in source texel-edge coordinates, `scale` source texels per destination texel."""
    ys, xs = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
    return xs * scale, ys * scale


# ----------------------------------------------------------------------------- the filters
def down_box(img):
    """One bilinear tap on the 2x2 block: the naive downsample."""
    h, w = img.shape
    u, v = grid(h // 2, w // 2, 2.0)
    return bilinear(img, u, v)


def down_cod13(img, karis=False):
    """Jimenez's 13 taps as written in the LearnOpenGL article: weights 0.125 centre, 0.03125 corners, 0.0625 edges, 0.125 inner.
    Each tap is a bilinear fetch at a texel edge, so it averages 2x2 texels. With `karis`, the five 2x2-tap groups
    (centre 0.5, four corner groups 0.125) are weighted by 1 / (1 + luma) and renormalised."""
    h, w = img.shape
    u, v = grid(h // 2, w // 2, 2.0)

    def t(dx, dy):
        return bilinear(img, u + dx, v + dy)

    a, b, c = t(-2, -2), t(0, -2), t(2, -2)
    d, e, f = t(-2, 0), t(0, 0), t(2, 0)
    g, hh, i = t(-2, 2), t(0, 2), t(2, 2)
    j, k, l, m = t(-1, -1), t(1, -1), t(-1, 1), t(1, 1)
    if not karis:
        return e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + hh) * 0.0625 + (j + k + l + m) * 0.125
    groups = [(j + k + l + m) / 4, (a + b + d + e) / 4, (b + c + e + f) / 4, (d + e + g + hh) / 4, (e + f + hh + i) / 4]
    base = [0.5, 0.125, 0.125, 0.125, 0.125]
    wts = [bw / (1.0 + gr) for bw, gr in zip(base, groups)]
    return sum(wi * gr for wi, gr in zip(wts, groups)) / sum(wts)


def up_tent(img, radius=1.0):
    """3x3 tent (1 2 1 / 2 4 2 / 1 2 1)/16 at `radius` source texels, bilinear, to twice the size."""
    h, w = img.shape
    u, v = grid(h * 2, w * 2, 0.5)
    r = radius
    s = lambda dx, dy: bilinear(img, u + dx * r, v + dy * r)  # noqa: E731
    return (
        s(0, 0) * 4
        + (s(-1, 0) + s(1, 0) + s(0, -1) + s(0, 1)) * 2
        + (s(-1, -1) + s(1, -1) + s(-1, 1) + s(1, 1))
    ) / 16.0


def dual_kawase_down(img):
    """Bjorge's dual Kawase downsample (from memory of the ARM talk, [S]): centre x4 and four diagonal bilinear taps, /8."""
    h, w = img.shape
    u, v = grid(h // 2, w // 2, 2.0)
    c = bilinear(img, u, v) * 4
    d = sum(bilinear(img, u + dx, v + dy) for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)))
    return (c + d) / 8.0


def dual_kawase_up(img):
    """Dual Kawase upsample: eight taps, four on the axes at 2 texels (weight 1) and four diagonals at 1 texel (weight 2), /12."""
    h, w = img.shape
    u, v = grid(h * 2, w * 2, 0.5)
    ax = sum(bilinear(img, u + dx, v + dy) for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)))
    dg = sum(bilinear(img, u + dx * 0.5, v + dy * 0.5) for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)))
    return (ax + 2 * dg) / 12.0


def kawase_blur(img, offsets=(0, 1, 2, 2, 3)):
    """Kawase's iterated four-tap blur at full resolution, [S] from memory: each pass averages four bilinear taps at (+-(k + 0.5), +-(k + 0.5))."""
    h, w = img.shape
    u, v = grid(h, w, 1.0)
    out = img
    for k in offsets:
        o = k + 0.5
        out = sum(bilinear(out, u + dx * o, v + dy * o) for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1))) / 4.0
    return out


def pyramid(img, mode, weights=None, levels=LEVELS):
    """A bloom layer at full resolution from an HDR image.  Modes: box, cod, cod_karis, dualk (dual Kawase).
    `weights` are the per-level weights a_k of the mean-preserving chain U_k = a_k M_k + up(U_{k+1}); None means weight 1
    on every level (the article's additive chain), which is not normalised."""
    down = {
        "box": down_box,
        "cod": down_cod13,
        "cod_karis": None,
        "dualk": dual_kawase_down,
    }[mode]
    up = dual_kawase_up if mode == "dualk" else up_tent
    mips = []
    cur = img
    for k in range(levels):
        if mode == "cod_karis":
            cur = down_cod13(cur, karis=(k == 0))
        else:
            cur = down(cur)
        mips.append(cur)
    a = np.ones(levels) if weights is None else np.asarray(weights)
    acc = a[-1] * mips[-1]
    for k in range(levels - 2, -1, -1):
        acc = a[k] * mips[k] + up(acc)
    return up(acc)  # mips[0] is half resolution


def binomial5(img):
    """A separable (1 4 6 4 1)/16 blur at full resolution, with wrap-around (a prefilter before decimation)."""
    k = np.array([1, 4, 6, 4, 1]) / 16.0
    out = sum(k[i] * np.roll(img, i - 2, axis=0) for i in range(5))
    return sum(k[i] * np.roll(out, i - 2, axis=1) for i in range(5))


def pyramid_up(img, radius, levels=LEVELS):
    """The cod chain with a wider tent on the way up."""
    mips = []
    cur = img
    for _ in range(levels):
        cur = down_cod13(cur)
        mips.append(cur)
    acc = mips[-1] / levels
    for k in range(levels - 2, -1, -1):
        acc = mips[k] / levels + up_tent(acc, radius)
    return up_tent(acc, radius)


def gaussian_fft(img, sigma):
    """A Gaussian by FFT with wrap-around (shift invariant to the bit up to rounding): the control and the reference."""
    n = img.shape[0]
    f = np.fft.fftfreq(n)
    fx, fy = np.meshgrid(f, f)
    kern = np.exp(-2 * np.pi**2 * sigma**2 * (fx**2 + fy**2))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * kern))


# ----------------------------------------------------------------------------- the emitter and its rasterisers
def emitter_image(cx, cy, side, radiance, how):
    """A square emitter centred at (cx, cy) pixels (pixel i spans [i, i+1)), as seen by one of three rasterisers."""
    img = np.zeros((N, N))
    if how == "splat":
        # a bilinear splat of the emitter's flux (radiance x side^2) at its centre: exact flux, smooth in position
        flux = radiance * side * side
        px, py = cx - 0.5, cy - 0.5
        ix, iy = int(np.floor(px)), int(np.floor(py))
        fx, fy = px - ix, py - iy
        img[iy, ix] = flux * (1 - fx) * (1 - fy)
        img[iy, ix + 1] = flux * fx * (1 - fy)
        img[iy + 1, ix] = flux * (1 - fx) * fy
        img[iy + 1, ix + 1] = flux * fx * fy
        return img
    x0, x1 = cx - side / 2, cx + side / 2
    y0, y1 = cy - side / 2, cy + side / 2
    ix0, ix1 = int(np.floor(x0)) - 1, int(np.floor(x1)) + 2
    iy0, iy1 = int(np.floor(y0)) - 1, int(np.floor(y1)) + 2
    msaa = [(-2 / 16, -6 / 16), (6 / 16, -2 / 16), (-6 / 16, 2 / 16), (2 / 16, 6 / 16)]
    for iy in range(iy0, iy1):
        for ix in range(ix0, ix1):
            if how == "exact":
                ox = max(0.0, min(x1, ix + 1) - max(x0, ix))
                oy = max(0.0, min(y1, iy + 1) - max(y0, iy))
                img[iy, ix] = radiance * ox * oy
            elif how == "point":
                px, py = ix + 0.5, iy + 0.5
                img[iy, ix] = radiance if (x0 <= px < x1 and y0 <= py < y1) else 0.0
            elif how == "msaa4":
                hits = sum(1 for sx, sy in msaa if x0 <= ix + 0.5 + sx < x1 and y0 <= iy + 0.5 + sy < y1)
                img[iy, ix] = radiance * hits / 4.0
    return img


def threshold(img, t):
    return np.maximum(img - t, 0.0)


# ----------------------------------------------------------------------------- measurements
def energy(out, inp, label):
    r = out.sum() / inp.sum()
    print(f"  {label:34s} sum(bloom)/sum(input) = {r:.9f}")
    return r


def swim(fn, name):
    img = np.zeros((N, N))
    img[128, 100] = 1.0
    base = fn(img)
    worst = 0.0
    for dx in range(0, 64):
        im = np.zeros((N, N))
        im[128, 100 + dx] = 1.0
        b = fn(im)
        ref = np.roll(base, dx, axis=1)
        worst = max(worst, np.abs(b - ref).sum() / np.abs(base).sum())
    print(f"  {name:34s} swim (integer shifts 0..63) = {100 * worst:7.3f} %")
    return worst


def flicker(fn, how, side=0.2, flux=40.0, thr=None, label=""):
    """Pan 2 px along a diagonal in 1/64 px steps; return per-radius flicker and the p-p of total bloom energy."""
    n = 64
    radiance = flux / side**2
    c0 = 128.3
    outs = []
    tot = []
    for s in range(n):
        t = 2.0 * s / n
        im = emitter_image(c0 + t, c0 + 0.6 * t + 0.123, side, radiance, how)
        if thr is not None:
            im = threshold(im, thr)
        b = fn(im)
        outs.append(b)
        tot.append(b.sum())
    outs = np.array(outs)
    res = {}
    for r in (3, 6, 12, 24):
        px = (int(c0 + 1.0 + 0.3) + r, int(c0 + 0.6 + 0.123))  # a fixed probe pixel r px to the right of the pan's middle
        vals = outs[:, px[1], px[0]]
        mean = vals.mean()
        ts = np.linspace(0, 2, n, endpoint=False)
        trend = np.polyval(np.polyfit(ts, vals, 5), ts)
        res[r] = np.abs(vals - trend).max() / mean if mean > 0 else float("inf")
    tot = np.array(tot)
    ep = (tot.max() - tot.min()) / tot.mean() if tot.mean() > 0 else float("inf")
    print(
        f"  {label:30s} side={side:3.1f} {how:6s} thr={thr}  flicker r=3/6/12/24: "
        + " / ".join(f"{100 * res[r]:8.2f}%" for r in (3, 6, 12, 24))
        + f"   total-energy p-p {100 * ep:8.3f}%"
    )
    return res, ep


def radial_profile_psf(fn, level_weights=None):
    """Impulse response at the image centre, as the energy fraction inside radius r for r = 1..64."""
    img = np.zeros((N, N))
    img[128, 128] = 1.0
    b = fn(img)
    ys, xs = np.mgrid[0:N, 0:N]
    rr = np.hypot(xs - 128, ys - 128)
    return b, rr


def nnls(a, b, iters=2000):
    """Lawson-Hanson non-negative least squares, small and dense."""
    m, n = a.shape
    x = np.zeros(n)
    p = np.zeros(n, bool)
    w = a.T @ (b - a @ x)
    for _ in range(iters):
        if not (~p).any() or w[~p].max() <= 1e-12:
            break
        j = np.where(~p)[0][np.argmax(w[~p])]
        p[j] = True
        while True:
            s = np.zeros(n)
            s[p] = np.linalg.lstsq(a[:, p], b, rcond=None)[0]
            if (s[p] > 0).all():
                x = s
                break
            neg = p & (s <= 0)
            alpha = np.min(x[neg] / (x[neg] - s[neg] + 1e-300))
            x = x + alpha * (s - x)
            p &= x > 1e-12
        w = a.T @ (b - a @ x)
    return x


def radius_at(frac_profile, rs, f):
    return float(np.interp(f, frac_profile, rs))


def main():
    global N
    N = 1024
    print("== E energy (emitter 1 px, 6 levels, image 1024^2, emitter at the centre)")
    img = np.zeros((N, N))
    img[512, 512] = 1.0
    for mode in ("box", "cod", "cod_karis", "dualk"):
        energy(pyramid(img, mode, weights=np.ones(LEVELS) / LEVELS), img, f"{mode}, level weights 1/6")
    energy(pyramid(img, "cod", weights=None), img, "CONTROL cod, additive weights 1")
    energy(gaussian_fft(img, 6.0), img, "gaussian sigma 6 (FFT)")
    k = kawase_blur(img)
    energy(k, img, "kawase 5 passes")
    # emitter near the border: clamp-to-edge replicates, so energy is gained there
    near = np.zeros((N, N))
    near[512, 3] = 1.0
    energy(pyramid(near, "cod", weights=np.ones(LEVELS) / LEVELS), near, "cod, emitter 3 px from the border")
    big = np.zeros((N, N))
    big[512, 512] = 40.0  # a flux-40 single pixel, the exact-coverage input of a 1 px emitter
    energy(pyramid(big, "cod_karis", weights=np.ones(LEVELS) / LEVELS), big, "cod+Karis, one pixel of 40 (control)")
    energy(pyramid(big, "cod", weights=np.ones(LEVELS) / LEVELS), big, "cod, one pixel of 40")
    N = 256

    print("== S swim")
    uni = np.ones(LEVELS) / LEVELS
    swim(lambda im: pyramid(im, "box", uni), "box 2x2 + tent")
    swim(lambda im: pyramid(im, "cod", uni), "cod 13-tap + tent")
    swim(lambda im: pyramid(im, "cod_karis", uni), "cod 13-tap, Karis first level")
    swim(lambda im: pyramid(im, "dualk", uni), "dual Kawase")
    swim(lambda im: pyramid(binomial5(im), "cod", uni), "binomial-5 prefilter + cod")
    swim(lambda im: pyramid(binomial5(im), "dualk", uni), "binomial-5 prefilter + dual Kawase")
    swim(lambda im: pyramid_up(im, 1.5), "cod, tent radius 1.5")
    swim(lambda im: pyramid_up(im, 2.0), "cod, tent radius 2.0")
    swim(lambda im: kawase_blur(im), "kawase 5 passes (full res)")
    swim(lambda im: gaussian_fft(im, 6.0), "CONTROL gaussian FFT")

    print("== F flicker (pan 2 px diagonal, side 0.2 px, radiance 1000, 128 steps)")
    filters = [
        ("cod 13-tap, 1/6 each", lambda im: pyramid(im, "cod", uni)),
        ("cod 13-tap + Karis, 1/6 each", lambda im: pyramid(im, "cod_karis", uni)),
        ("box 2x2 + tent", lambda im: pyramid(im, "box", uni)),
        ("dual Kawase", lambda im: pyramid(im, "dualk", uni)),
        ("gaussian sigma 6", lambda im: gaussian_fft(im, 6.0)),
    ]
    for name, fn in filters:
        for side in (0.2, 1.0, 2.5):
            for how in ("exact", "msaa4", "point"):
                flicker(fn, how, side=side, label=name)
    print("== T threshold (hard, 1.0) on the same pan, cod 13-tap")
    for side in (1.0, 2.5):
        for how in ("exact", "msaa4"):
            flicker(lambda im: pyramid(im, "cod", uni), how, side=side, thr=None, label="cod, no threshold")
            flicker(lambda im: pyramid(im, "cod", uni), how, side=side, thr=1.0, label="cod, threshold 1")

    print("== P point spread function: fit per-level weights")
    rs = np.arange(1, 65)
    # impulse response of each level alone (weights e_k), at phase 0, as cumulative energy inside r
    cols = []
    for kk in range(LEVELS):
        wv = np.zeros(LEVELS)
        wv[kk] = 1.0
        b, rr = radial_profile_psf(lambda im: pyramid(im, "cod", wv))
        cols.append([b[rr <= r].sum() for r in rs])
    A = np.array(cols).T  # (radii, levels)
    for name, target in (
        ("gaussian sigma 6", 1 - np.exp(-(rs**2) / (2 * 36.0))),
        ("power law r0 = 3, cut 64", None),
    ):
        if target is None:
            raw = 1 - 1 / np.sqrt(1 + (rs / 3.0) ** 2)
            target = raw / raw[-1]
        wfit = nnls(A, target)
        wfit_n = wfit / wfit.sum() if wfit.sum() > 0 else wfit
        got = A @ wfit
        for f in (0.5, 0.9):
            rt = radius_at(target, rs, f)
            rg = radius_at(got / got[-1], rs, f)
            print(
                f"  {name:26s} R{int(f*100)}: target {rt:6.2f} px, fitted pyramid {rg:6.2f} px, error {100*abs(rg-rt)/rt:5.1f} %"
            )
        print(f"  {name:26s} weights (levels 1..6, sum {wfit.sum():.3f}): " + " ".join(f"{x:.3f}" for x in wfit))
        # the realised bloom must then conserve energy when the weights sum to 1
        if wfit.sum() > 0:
            energy(pyramid(img, "cod", weights=wfit_n), img, f"{name}: fitted, normalised")
        # control: the uniform weights miss the radius
        got_u = A @ uni
        ru = radius_at(got_u / got_u[-1], rs, 0.9)
        print(f"  {name:26s} CONTROL uniform weights R90 = {ru:6.2f} px (target {radius_at(target, rs, 0.9):6.2f})")


if __name__ == "__main__":
    sys.exit(main())
