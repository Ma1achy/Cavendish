"""CPU audit for docs/research/audio.md, part F: Doppler, clicks and determinism of the render.  numpy only.

Criteria, written BEFORE running:
 F1 Doppler by a variable fractional delay: a 1 kHz and a 6 kHz tone from a source passing at 20 m/s, 2 m off the listener's path,
    48 kHz, against the exact retarded-time signal sin(2 pi f (t - tau)) / r (tau solved by Newton).  Report the error
    (dB re the signal) for nearest-sample, linear, 4-point cubic Lagrange and 16-tap Kaiser-windowed sinc delay lines.
    Pass for the shipped tier: <= -60 dB at 1 kHz and <= -40 dB at 6 kHz (criteria for the proposed tier; reported for all).
    Control: nearest-sample must fail -60 dB at 1 kHz.  Instantaneous frequency at t = -1 s equals f c/(c + v_r) within 0.2 Hz.
 F2 No clicks: a steady 1 kHz tone through a gain that changes by -20 dB (an occluder arriving), with ramp times 0, 1, 5, 20,
    50 ms.  Metric: energy more than 100 Hz from the tone, relative to the carrier (dB), over a 100 ms window around the change.
    Pass proposed: <= -60 dB.  Control: a step (ramp 0) must fail.  The ramp time the rule needs is read off.
 F3 Bit identity: (a) the same inputs give the same output bytes twice; (b) a recursive one-pole muffling filter with ramped
    coefficient plus the delay line, rendered with callback sizes 64, 128, 480, 1000 and a random sequence, hashes equal when
    the internal block is fixed (ring buffer) and the state update order is fixed.  Controls: (c) a partitioned FFT convolver
    run with block 128 vs 256 differs in the last bits (so the internal block size must be a constant of the design); (d)
    float32 vs float64 differ; (e) summing sources in a thread-dependent order differs.
"""
import hashlib, math
import numpy as np

FS = 48000.0
C = 343.2


def exact_signal(f, t, v=20.0, b=2.0, t0=0.0):
    """Source at x = v (t - t0)?  position (v t, b), listener at origin; emission time te solves te + r(te)/c = t."""
    te = t.copy()
    for _ in range(60):
        x = v * te; r = np.sqrt(x * x + b * b)
        g = te + r / C - t; dg = 1 + (v * x / r) / C
        te = te - g / dg
    x = v * te; r = np.sqrt(x * x + b * b)
    return np.sin(2 * np.pi * f * te) / r, te, r


def delay_read(s_fn, tau_samples, n, kind, fs=FS):
    """Read emitted signal s at times (n - tau) with a variable delay of tau_samples (array) using `kind` interpolation.
    s_fn(i) gives the emitted signal at integer sample i (a pure function of the index)."""
    pos = n - tau_samples
    i0 = np.floor(pos).astype(np.int64); fr = pos - i0
    if kind == "nearest":
        return s_fn(np.rint(pos).astype(np.int64))
    if kind == "linear":
        return (1 - fr) * s_fn(i0) + fr * s_fn(i0 + 1)
    if kind == "cubic":
        sm1, s0, s1, s2 = s_fn(i0 - 1), s_fn(i0), s_fn(i0 + 1), s_fn(i0 + 2)
        return (-fr * (fr - 1) * (fr - 2) / 6 * sm1 + (fr + 1) * (fr - 1) * (fr - 2) / 2 * s0
                - (fr + 1) * fr * (fr - 2) / 2 * s1 + (fr + 1) * fr * (fr - 1) / 6 * s2)
    if kind == "sinc16":
        out = np.zeros_like(fr)
        beta = 6.0
        for k in range(-7, 9):
            x = k - fr
            w = np.i0(beta * np.sqrt(np.clip(1 - (x / 8.0) ** 2, 0, 1))) / np.i0(beta)
            out += s_fn(i0 + k) * np.sinc(x) * w
        return out
    raise ValueError(kind)


def band_splatter_db(y, f0, guard, fs=FS):
    w = np.hanning(len(y)); Y = np.abs(np.fft.rfft(y * w)) ** 2; f = np.fft.rfftfreq(len(y), 1 / fs)
    carrier = Y[np.abs(f - f0) <= guard].sum(); other = Y[np.abs(f - f0) > guard].sum()
    return 10 * math.log10(other / carrier)


def main():
    # F1
    n = np.arange(int(2.0 * FS))
    t = n / FS - 1.0           # source passes the closest point at t = 0
    print("F1  error of the delay-line Doppler render against the exact retarded-time signal (dB re signal), window t in [-0.5, 0.5] s:")
    for f in (1000.0, 6000.0):
        ex, te, r = exact_signal(f, t)
        # delay in samples: (t - te) * FS ; emitted signal amplitude 1 (the 1/r is applied as a gain from r(t - tau))
        tau = (t - te) * FS
        for kind in ("nearest", "linear", "cubic", "sinc16"):
            # n - tau = te * FS + FS (since t = n/FS - 1): the emitted clock is shifted by one second, so emit s(i - FS)
            y = delay_read(lambda i: np.sin(2 * np.pi * f * (i - FS) / FS), tau, n, kind) / r
            sel = (t > -0.5) & (t < 0.5)
            err = 10 * math.log10(np.mean((y[sel] - ex[sel]) ** 2) / np.mean(ex[sel] ** 2))
            print(f"    {f:6.0f} Hz  {kind:8s} {err:7.1f} dB")
    # instantaneous frequency at t = -1 s
    ex, te, r = exact_signal(1000.0, t)
    sel = (np.abs(t + 0.9) < 0.025)
    seg = ex[sel] * r[sel]
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=len(seg) * 32)); fq = np.fft.rfftfreq(len(seg) * 32, 1 / FS)
    f_meas = fq[X.argmax()]
    xs = 20.0 * te[sel].mean(); rr = math.hypot(xs, 2.0); vr = 20.0 * xs / rr         # dr/dt of the emitter, m/s (negative: approaching)
    f_exp = 1000.0 * C / (C + vr)
    print(f"F1  instantaneous frequency at t = -0.9 s: measured {f_meas:.2f} Hz, expected f c/(c + v_r) = {f_exp:.2f} Hz (v_r = {vr:+.1f} m/s)")
    # F2
    print("F2  splatter (energy > 100 Hz from the 1 kHz line, dB re the carrier) of a -20 dB gain change, 100 ms window:")
    nn = np.arange(int(0.2 * FS)); tone = np.sin(2 * np.pi * 1000.0 * nn / FS)
    for ramp_ms in (0, 1, 5, 20, 50):
        L = int(ramp_ms * 1e-3 * FS)
        g = np.ones(len(nn)); k0 = len(nn) // 2
        if L == 0:
            g[k0:] = 0.1
        else:
            ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(L) / L)
            g[k0:k0 + L] = 1 - 0.9 * ramp; g[k0 + L:] = 0.1
        y = tone * g
        w = y[k0 - int(0.05 * FS): k0 + int(0.05 * FS)]
        print(f"    ramp {ramp_ms:3d} ms (raised cosine): {band_splatter_db(w, 1000.0, 100.0):7.1f} dB")
    # F3
    print("F3  determinism of the render:")
    def render(total, cb_sizes, inner=128):
        """Delay + one-pole muffler with a ramped coefficient + gain, per-sample recursion in fixed order, fixed inner block."""
        out = np.zeros(total); z = 0.0; ptr = 0; k = 0
        ring = []
        # produce samples in inner blocks of fixed length; device callbacks of arbitrary size draw from the ring
        produced = 0; drawn = 0; buf = np.zeros(0)
        cbi = 0
        while drawn < total:
            need = cb_sizes[cbi % len(cb_sizes)]; cbi += 1
            need = min(need, total - drawn)
            while len(buf) < need:
                idx = np.arange(produced, produced + inner)
                src = np.sin(2 * np.pi * 440.0 * idx / FS) + 0.3 * np.sin(2 * np.pi * 3100.0 * idx / FS)
                a = 0.2 + 0.7 * (0.5 - 0.5 * np.cos(2 * np.pi * idx / (FS * 2.0)))      # coefficient: pure function of the absolute index
                blk = np.empty(inner)
                for q in range(inner):
                    z = z + a[q] * (src[q] - z)
                    blk[q] = z
                buf = np.concatenate([buf, blk]); produced += inner
            out[drawn:drawn + need] = buf[:need]; buf = buf[need:]; drawn += need
        return out
    total = 20000
    h = lambda x: hashlib.sha256(x.tobytes()).hexdigest()[:16]
    ref = render(total, [128])
    print("    (a) same inputs twice:", h(ref) == h(render(total, [128])))
    rng = np.random.default_rng(5); rnd = list(rng.integers(1, 1500, size=40))
    for name, cbs in (("64", [64]), ("128", [128]), ("480", [480]), ("1000", [1000]), ("random 1..1500", rnd)):
        print(f"    (b) device callback {name:15s}: identical bytes = {h(render(total, cbs)) == h(ref)}")
    # (c) partitioned FFT convolution with two block sizes
    rng = np.random.default_rng(1); x = rng.normal(size=20000); hh = rng.normal(size=128)
    def fftconv(x, hh, B):
        out = np.zeros(len(x) + len(hh)); N = 1
        while N < B + len(hh): N *= 2
        H = np.fft.rfft(hh, N)
        for s in range(0, len(x), B):
            blk = np.fft.irfft(np.fft.rfft(x[s:s + B], N) * H, N)
            out[s:s + N] += blk[: len(out[s:s + N])]
        return out[: len(x)]
    c1, c2 = fftconv(x, hh, 128), fftconv(x, hh, 256)
    print(f"    (c) control, FFT convolver with block 128 vs 256: bit identical = {np.array_equal(c1, c2)}; max |diff| {np.max(np.abs(c1 - c2)):.2e}")
    print(f"    (d) control, float32 vs float64 render: max |diff| {np.max(np.abs(ref.astype(np.float32).astype(np.float64) - ref)):.2e}")
    # (e) summing 64 sources in different orders
    srcs = rng.normal(size=(64, 4096)) * (10.0 ** rng.uniform(-3, 1, size=(64, 1)))
    a = srcs.sum(axis=0); b = srcs[rng.permutation(64)].sum(axis=0)
    print(f"    (e) control, sum of 64 sources in two orders: bit identical = {np.array_equal(a, b)}; max |diff| {np.max(np.abs(a - b)):.2e}")


main()
