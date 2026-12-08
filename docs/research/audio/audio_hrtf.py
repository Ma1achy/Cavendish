"""CPU audit for docs/research/audio.md, part E: HRTF rendering, ITD and ILD, and the cost of ambisonics.
numpy only.  Usage:  python3 -I audio_hrtf.py <dir of the extracted KEMAR compact.zip>
(data: MIT Media Lab KEMAR, Gardner and Martin 1994, https://sound.media.mit.edu/resources/KEMAR/compact.zip, 'provided
without any usage restrictions; cite the authors', not committed here).

The compact set: 128-sample HRIRs at 44.1 kHz, elevations -40..90 in 10 degree steps, azimuth 0..180 at 5 degree steps
(positive azimuth to the listener's right); the left half-space is the same data with the ears swapped (the dummy head
is symmetric by construction: the set stores one side only).

Criteria, written BEFORE running:
 E1 ITD, elevation 0, from the HRIRs (band-limited to 1.5 kHz, 16x upsampled cross-correlation): follows Woodworth's
    (a/c)(theta + sin theta) with a fitted a within 40 microseconds RMS, and a in 8 to 10 cm (a head's radius).
 E2 ILD: at 90 degrees the 4 kHz octave band is louder at the near ear by 8 dB or more, the 500 Hz octave by 2 to 8 dB; sign
    and monotonic growth with azimuth to 90 degrees at 4 kHz.
 E3 Rendering a noise burst by convolution with the pair reproduces the dataset's ITD and ILD: the ITD measured from the
    OUTPUT agrees with the HRIR's within 1/16 sample, the ILD within 0.1 dB.  Controls (must fail E3): ears swapped (sign
    wrong); constant-power panning (ILD from a law, ITD 0: ITD error = the dataset's ITD, up to 600+ microseconds).
 E4 Blending two HRIRs sample-by-sample (the cheap way to interpolate or crossfade) when the directions are Delta apart:
    ITD error at the midpoint for Delta = 5, 15, 30, 60 degrees against the true ITD from the data (reported; pass
    criterion proposed from it: blend only when Delta <= 15 degrees, or time-align first).
 E5 Ambisonics as the intermediate: fit the HRIR set (held-out: every elevation-0 direction at 10 degree multiples) by real
    spherical harmonics of order 1, 2, 3, 5, 7 (ridge-regularised; elevations below -40 are not measured, so they are
    free, which is the usual caveat) and read the ITD and the 4 kHz ILD of the reconstructed HRIR at the held-out
    directions.  Pass criterion proposed from the numbers: the order at which the ITD RMS error is within 30 microseconds
    of the data (about one half the 'just noticeable' 10-20 microseconds ... is NOT claimed; reported).
"""
import math, os, sys, wave
import numpy as np

FS = 44100.0


def load(root):
    data = {}
    for ed in sorted(os.listdir(root)):
        if not ed.startswith("elev"):
            continue
        el = int(ed[4:])
        for fn in sorted(os.listdir(os.path.join(root, ed))):
            az = int(fn.split("e")[-1][:3])
            with wave.open(os.path.join(root, ed, fn)) as w:
                n = w.getnframes()
                x = np.frombuffer(w.readframes(n), dtype="<i2").astype(float).reshape(-1, 2) / 32768.0
            data[(el, az)] = x.T.copy()          # [left, right]
    return data


def full_set(d):
    """Mirror azimuth 0..180 to 180..360 by swapping the ears; return dict[(el, az in 0..355 step 5)] = (2, 128)."""
    out = {}
    for (el, az), h in d.items():
        out[(el, az)] = h
        if 0 < az < 180:
            out[(el, 360 - az)] = h[::-1].copy()
    return out


def lowpass(x, fc, n=255):
    t = np.arange(n) - (n - 1) / 2
    h = np.sinc(2 * fc / FS * t) * np.hamming(n) * 2 * fc / FS
    return np.convolve(x, h / h.sum(), mode="same")


def itd_us(h, fc=1500.0, up=16):
    """Interaural time difference (right ear arrival - left ear arrival), microseconds, positive = right ear later... see sign note."""
    L, R = lowpass(h[0], fc), lowpass(h[1], fc)
    n = len(L); N = n * up
    def ups(x):
        X = np.fft.rfft(x, n=n); Y = np.zeros(N // 2 + 1, complex); Y[: len(X)] = X
        return np.fft.irfft(Y, n=N) * up
    l, r = ups(L), ups(R)
    # cross-correlation via FFT
    M = 2 * N
    cc = np.fft.irfft(np.fft.rfft(l, n=M) * np.conj(np.fft.rfft(r, n=M)), n=M)
    cc = np.concatenate([cc[-N:], cc[:N]])
    lag = np.argmax(cc) - N               # samples (upsampled): positive = left delayed relative to right
    return lag / (up * FS) * 1e6          # positive: the LEFT ear is later (source on the right)


def band_db(x, f0):
    X = np.abs(np.fft.rfft(x, 1024)) ** 2
    f = np.fft.rfftfreq(1024, 1 / FS)
    sel = (f >= f0 / math.sqrt(2)) & (f < f0 * math.sqrt(2))
    return 10 * math.log10(X[sel].sum() + 1e-30)


def ild_db(h, f0):
    """near-ear minus far-ear level in the octave band, positive when the RIGHT ear is louder."""
    return band_db(h[1], f0) - band_db(h[0], f0)


def sh_matrix(az_deg, el_deg, order):
    th = np.radians(90 - np.asarray(el_deg, float)); ph = np.radians(np.asarray(az_deg, float))
    x = np.cos(th); s = np.sin(th)
    cols = []
    # associated Legendre P_l^m(x) (no Condon-Shortley phase) by the standard recursions
    P = {}
    P[(0, 0)] = np.ones_like(x)
    for m in range(1, order + 1):
        P[(m, m)] = (2 * m - 1) * s * P[(m - 1, m - 1)]
    for m in range(0, order):
        P[(m + 1, m)] = (2 * m + 1) * x * P[(m, m)]
    for m in range(0, order + 1):
        for l in range(m + 2, order + 1):
            P[(l, m)] = ((2 * l - 1) * x * P[(l - 1, m)] - (l + m - 1) * P[(l - 2, m)]) / (l - m)
    for l in range(order + 1):
        for m in range(-l, l + 1):
            mm = abs(m)
            nrm = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - mm) / math.factorial(l + mm))
            tr = np.cos(mm * ph) if m >= 0 else np.sin(mm * ph)
            cols.append(nrm * P[(l, mm)] * tr * (1 if m == 0 else math.sqrt(2)))
    return np.stack(cols, axis=1)


def main(root):
    d = full_set(load(root))
    print(f"loaded {len(d)} directions (after mirroring), HRIR length {d[(0, 0)].shape[1]}, fs {FS:.0f}")
    # sign convention check: azimuth 90 (right): the right ear must be louder and EARLIER (left later => positive itd_us)
    h90 = d[(0, 90)]
    print(f"sign check at az 90: ILD(4 kHz) {ild_db(h90, 4000):+.1f} dB (right louder > 0), ITD {itd_us(h90):+.0f} us (left later > 0)")
    az = np.array([a for a in range(0, 181, 5)])
    itd = np.array([itd_us(d[(0, a)]) for a in az])
    th = np.radians(az)
    base = th + np.sin(th)
    # fit a/c: itd = k (theta + sin theta), k = a/c in seconds
    th_use = az <= 90
    k = np.sum(itd[th_use] * base[th_use]) / np.sum(base[th_use] ** 2) / 1e6
    a_fit = k * 343.2
    # Woodworth is for az <= 90; beyond 90 it is the mirror (pi - theta): use the same by reflection
    az_eff = np.where(az <= 90, az, 180 - az); te = np.radians(az_eff)
    model = k * (te + np.sin(te)) * 1e6
    rms = math.sqrt(np.mean((itd - model) ** 2))
    print(f"E1  Woodworth fit: a = {a_fit * 100:.2f} cm, max ITD data {itd.max():.0f} us at az {az[itd.argmax()]}, RMS residual {rms:.1f} us (criterion 40 us, a in 8-10 cm)")
    print("    az  ITD data  model   | " + "  ".join(f"{a:3d}:{x:5.0f}" for a, x in zip(az[::6], itd[::6])))
    print("E2  ILD (dB, near-ear louder) at elevation 0:")
    for f0 in (500, 1000, 2000, 4000, 8000):
        print(f"    {f0:5d} Hz: " + " ".join(f"{a}:{ild_db(d[(0, a)], f0):+5.1f}" for a in (0, 30, 60, 90, 120)))
    il4 = [ild_db(d[(0, a)], 4000) for a in range(0, 95, 5)]
    print(f"    4 kHz monotone growth to 90: {all(np.diff(il4) > -0.5)} (allowing 0.5 dB ripple)")
    # E3
    rng = np.random.default_rng(3)
    noise = rng.normal(size=8192)
    for a in (30, 60, 90):
        h = d[(0, a)]
        y = np.stack([np.convolve(noise, h[0])[: len(noise)], np.convolve(noise, h[1])[: len(noise)]])
        # ITD from the output through the same estimator after band-limiting: cross-correlation of the whole burst
        def itd_sig(sig):
            L, R = lowpass(sig[0], 1500.0), lowpass(sig[1], 1500.0)
            n = len(L); up = 16; N = n * up
            def ups(x):
                X = np.fft.rfft(x); Y = np.zeros(N // 2 + 1, complex); Y[: len(X)] = X
                return np.fft.irfft(Y, n=N) * up
            l, r = ups(L), ups(R); M = 2 * N
            cc = np.fft.irfft(np.fft.rfft(l, n=M) * np.conj(np.fft.rfft(r, n=M)), n=M)
            cc = np.concatenate([cc[-2000:], cc[:2000]])
            return (np.argmax(cc) - 2000) / (up * FS) * 1e6
        itd_ref = itd_us(h); itd_out = itd_sig(y)
        ild_ref = ild_db(h, 4000)
        # ILD from the output: ratio of 4 kHz octave band powers via the spectra of the output channels
        def band_out(x, f0):
            X = np.abs(np.fft.rfft(x)) ** 2; f = np.fft.rfftfreq(len(x), 1 / FS)
            sel = (f >= f0 / math.sqrt(2)) & (f < f0 * math.sqrt(2)); return 10 * math.log10(X[sel].sum())
        ild_out = band_out(y[1], 4000) - band_out(y[0], 4000)
        ild_noise = band_out(noise, 4000) - band_out(noise, 4000)
        # ILD of the noise itself cancels (same noise both ears); the output ILD equals the HRIR's only up to the noise's own band fluctuation
        # control: constant-power pan (sin law), no delay
        pan = math.radians(a)
        gl = math.cos(math.pi / 4 * (1 + math.sin(pan))); gr = math.sin(math.pi / 4 * (1 + math.sin(pan)))
        yp = np.stack([gl * noise, gr * noise])
        print(f"E3  az {a}: ITD data {itd_ref:6.1f} us, from output {itd_out:6.1f} us (diff {itd_out - itd_ref:+.1f}); ILD(4k) data {ild_ref:+.2f} dB, output {ild_out:+.2f} dB; "
              f"control swapped ears ITD {-itd_out:+.0f} us; control pan law: ITD {itd_sig(yp):+.0f} us (error {itd_sig(yp) - itd_ref:+.0f} us)")
    # E4 blending
    print("E4  ITD error of a sample-wise blend of the HRIRs at +-Delta/2 around az 60 (true = measured at 60):")
    for a1, a2 in ((55, 65), (45, 75), (30, 90), (0, 120)):
        mid = 0.5 * (d[(0, a1)] + d[(0, a2)])
        e = itd_us(mid) - itd_us(d[(0, 60)])
        ripple = band_db(mid[1], 4000) - band_db(d[(0, 60)][1], 4000)
        print(f"    directions {a1:3d} and {a2:3d} (Delta {a2 - a1:3d} deg): blend ITD {itd_us(mid):6.1f} us, measured at 60 {itd_us(d[(0, 60)]):6.1f} us, error {e:+6.1f} us; "
              f"mean of the two ITDs {0.5 * (itd_us(d[(0, a1)]) + itd_us(d[(0, a2)])):6.1f}; 4 kHz level of the blend minus the measured one {ripple:+5.2f} dB")
    # E5 ambisonics
    keys = sorted(d)
    held = [k for k in keys if k[0] == 0 and k[1] % 10 == 0]
    train = [k for k in keys if k not in held]
    Az = np.array([k[1] for k in train], float); El = np.array([k[0] for k in train], float)
    Y = np.stack([d[k].reshape(-1) for k in train])          # (ndir, 2*128)
    Az_h = np.array([k[1] for k in held], float); El_h = np.array([k[0] for k in held], float)
    print("E5  spherical-harmonic (ambisonic) HRIR reconstruction at held-out azimuths (el 0, 10-degree multiples), ridge 1e-3:")
    for order in (1, 2, 3, 5, 7):
        B = sh_matrix(Az, El, order)
        lam = 1e-3
        coef = np.linalg.solve(B.T @ B + lam * np.eye(B.shape[1]), B.T @ Y)
        rec = sh_matrix(Az_h, El_h, order) @ coef
        errs, ilderr = [], []
        for k, r in zip(held, rec):
            h = r.reshape(2, -1)
            errs.append(itd_us(h) - itd_us(d[k]))
            ilderr.append(ild_db(h, 4000) - ild_db(d[k], 4000))
        # relative HRIR error (energy)
        rel = np.sqrt(np.mean([np.sum((r.reshape(-1) - d[k].reshape(-1)) ** 2) / np.sum(d[k].reshape(-1) ** 2) for k, r in zip(held, rec)]))
        print(f"    order {order}: {B.shape[1]:3d} channels  ITD error RMS {math.sqrt(np.mean(np.square(errs))):7.1f} us  max {np.max(np.abs(errs)):7.1f}  ILD(4k) error RMS {math.sqrt(np.mean(np.square(ilderr))):5.2f} dB  relative HRIR error {rel:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
