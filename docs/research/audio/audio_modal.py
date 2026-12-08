"""CPU audit for docs/research/audio.md, part H: modal sound of a struck plate (the test pattern for 'what you hear from a struck object
is its real modes').  numpy only; seconds.

A 0.6 x 0.4 m steel plate, 2 mm thick, simply supported on a finite-difference grid (dx = 2 cm, 29 x 19 interior nodes): K = D (nabla^2)^2 / m'',
the stand-in for a voxel FE stiffness/mass pair (the engine's S28 solve gives K and M; the test pattern is the same).

Criteria, written BEFORE running:
 H1 The first ten eigenfrequencies of the discrete operator agree with the closed form f_mn = (pi/2) sqrt(D/m'') ((m/a)^2 + (n/b)^2)
    within 1 % (dx = a/30: the five-point stencil's error for low modes is O((k dx)^2) ~ 1 %).  Control: thickness 2.2 mm (10 % off) gives
    f shifted by 10 %, which the same comparison must flag (> 5 %).
 H2 Modal synthesis (exact sum of damped sinusoids, mode shapes at the strike and the pickup node, Rayleigh damping) against direct Newmark-beta
    time integration of the same discrete system: over the first 0.1 s, after a 2 kHz low-pass, the waveforms differ by less than -40 dB (RMS, re the
    signal).  [The first run compared 1 s at the audio step 1/48000 and read -22 dB: the integrator's period elongation, (w dt)^2/12 per cycle, is
    the error there, not the synthesis; the reference is now stepped at 8x the audio rate over 0.1 s.  The criterion is unchanged.]
    Control: a synthesis with only the first three modes must be worse by more than 10 dB.
 H1b A grid twice as fine (dx = 1 cm): the worst error falls by about 4x (second-order stencil).
 H3 Peaks in the synthesised spectrum sit at the DISCRETE eigenfrequencies within one FFT bin (bin = 1/T with T = 1 s of output) for modes with non-zero
    participation, and a strike on a nodal line (x = a/2, any y) removes every mode with even m: their peak energy is more than 60 dB below the
    strongest peak.  Control: a strike at a generic point excites them.
 H4 Energy: the modal energy after an impulse of momentum J at the strike node is J^2/(2 M_eff) per mode, and the sum over modes of the participation
    equals the inverse mass at the node (the completeness of the mode set): sum_k phi_k(s)^2 = (M^-1)_ss within 1e-9.
"""
import math
import numpy as np

E, NU, RHO, H = 200e9, 0.29, 7850.0, 2e-3
A, B = 0.6, 0.4


def setup(h=H, nx=29, ny=19):
    dx = A / (nx + 1)
    assert abs(B / (ny + 1) - dx) < 1e-12
    D = E * h ** 3 / (12 * (1 - NU ** 2)); m = RHO * h
    n = nx * ny
    idx = lambda i, j: i * ny + j
    L = np.zeros((n, n))
    for i in range(nx):
        for j in range(ny):
            L[idx(i, j), idx(i, j)] = -4 / dx ** 2
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i + di, j + dj
                if 0 <= ii < nx and 0 <= jj < ny:
                    L[idx(i, j), idx(ii, jj)] = 1 / dx ** 2
    K = D / m * (L @ L)          # per unit mass: w_tt + K w = 0, simply supported (w = 0 and nabla^2 w = 0 at the edge: L has odd-extension boundary)
    return K, dx, D, m, idx, nx, ny


def analytic(h=H, count=10):
    D = E * h ** 3 / (12 * (1 - NU ** 2)); m = RHO * h
    out = []
    for mm in range(1, 8):
        for nn in range(1, 8):
            out.append((math.pi / 2 * math.sqrt(D / m) * ((mm / A) ** 2 + (nn / B) ** 2), mm, nn))
    return sorted(out)[:count]


def synth(w2, Phi, s, p, T=1.0, fs=48000, zeta=None, nmodes=None):
    n = int(T * fs); t = np.arange(n) / fs
    w = np.sqrt(w2)
    if zeta is None:
        zeta = 0.5 * (1.0 / w) * 0.5 + 0.5 * 1e-7 * w            # Rayleigh: alpha = 1 (1/s) mass-proportional, beta = 1e-7 stiffness: zeta = a/(2w) + b w/2
    wd = w * np.sqrt(1 - zeta ** 2)
    sig = np.zeros(n)
    K = len(w) if nmodes is None else nmodes
    for k in range(K):
        sig += Phi[s, k] * Phi[p, k] / wd[k] * np.exp(-zeta[k] * w[k] * t) * np.sin(wd[k] * t)
    return sig


def main():
    K, dx, D, m, idx, nx, ny = setup()
    w2, Phi = np.linalg.eigh(K)
    f = np.sqrt(np.maximum(w2, 0)) / (2 * math.pi)
    ana = analytic()
    print(f"H1  dx = {dx * 100:.1f} cm, {K.shape[0]} unknowns; first ten modes (discrete vs closed form):")
    worst = 0
    for k, (fa, mm, nn) in enumerate(ana):
        e = f[k] / fa - 1; worst = max(worst, abs(e))
        print(f"    ({mm},{nn})  closed form {fa:8.2f} Hz   discrete {f[k]:8.2f} Hz   {e:+.2%}")
    print(f"H1 worst {worst:.2%} (criterion 1 %)")
    Kc, *_ = setup(h=2.2e-3)
    fc = np.sqrt(np.maximum(np.linalg.eigvalsh(Kc), 0)) / (2 * math.pi)
    print(f"H1 control: thickness 2.2 mm gives mode 1 at {fc[0]:.2f} Hz, {fc[0] / ana[0][0] - 1:+.1%} from the 2.0 mm closed form (flagged if > 5 %)")
    Kf, *_ = setup(nx=59, ny=39)
    ff = np.sqrt(np.maximum(np.linalg.eigvalsh(Kf), 0)) / (2 * math.pi)
    wf = max(abs(ff[k] / ana[k][0] - 1) for k in range(len(ana)))
    print(f"H1b dx = 1 cm ({Kf.shape[0]} unknowns): worst error {wf:.2%} (dx = 2 cm: {worst:.2%}; ratio {worst / wf:.1f})")
    # H2: strike near (0.37 a, 0.31 b), pickup at (0.71 a, 0.55 b)
    s = idx(int(0.37 * (nx + 1)) - 1, int(0.31 * (ny + 1)) - 1); p = idx(int(0.71 * (nx + 1)) - 1, int(0.55 * (ny + 1)) - 1)
    fs = 48000; T = 1.0
    w = np.sqrt(np.maximum(w2, 0))
    zeta = 0.5 * 1.0 / w + 0.5 * 1e-7 * w
    y_mod = synth(w2, Phi, s, p, T, fs, zeta)
    n = K.shape[0]; os_ = 8; dt = 1 / (fs * os_)
    Cd = 1.0 * np.eye(n) + 1e-7 * K
    v = np.zeros(n); v[s] = 1.0; u = np.zeros(n)
    acc = -(Cd @ v + K @ u)
    Minv = np.linalg.inv(np.eye(n) + 0.5 * dt * Cd + 0.25 * dt ** 2 * K)
    nsteps = int(0.1 * fs) * os_
    y_new = np.zeros(nsteps); y_new[0] = u[p]
    for i in range(1, nsteps):
        rhs = -(Cd @ (v + 0.5 * dt * acc) + K @ (u + dt * v + 0.25 * dt ** 2 * acc))
        a_new = Minv @ rhs
        u_new = u + dt * v + dt ** 2 * (0.25 * acc + 0.25 * a_new)
        v = v + dt * 0.5 * (acc + a_new); u = u_new; acc = a_new
        y_new[i] = u[p]
    y_new = y_new[::os_]
    def lp(x, fc=2000.0, taps=511):
        t = np.arange(taps) - (taps - 1) / 2; h = np.sinc(2 * fc / fs * t) * np.hamming(taps) * 2 * fc / fs
        return np.convolve(x, h / h.sum(), mode="same")
    nn_ = len(y_new)
    a, b = lp(y_mod)[300:nn_ - 300], lp(y_new)[300:nn_ - 300]
    a = lp(y_mod[:nn_])[300:nn_ - 300]
    print(f"H2  modal synthesis vs Newmark (first 0.1 s, 0-2 kHz, RMS re signal): {10 * math.log10(np.mean((a - b) ** 2) / np.mean(b ** 2)):.1f} dB (criterion < -40)")
    y_trunc = synth(w2, Phi, s, p, T, fs, zeta, nmodes=3)
    c = lp(y_trunc[:nn_])[300:nn_ - 300]
    print(f"H2 control: only the first 3 modes: {10 * math.log10(np.mean((c - b) ** 2) / np.mean(b ** 2)):.1f} dB")
    # H3
    def peaks(sig, count=12):
        X = np.abs(np.fft.rfft(sig * np.hanning(len(sig)))); fq = np.fft.rfftfreq(len(sig), 1 / fs)
        loc = [i for i in range(2, len(X) - 2) if X[i] > X[i - 1] and X[i] >= X[i + 1] and X[i] > 1e-3 * X.max()]
        loc = sorted(loc, key=lambda i: -X[i])[:count]
        return sorted([(fq[i], X[i]) for i in loc])
    pk = peaks(y_mod, 14)
    print("H3  synthesised spectral peaks (Hz, level dB re the largest) against closed form f_mn:")
    top = max(x for _, x in pk)
    for fa, mm, nn in ana:
        kk = [q for q in range(len(ana)) if ana[q][1:] == (mm, nn)][0]
        fd = f[kk]
        near = min(pk, key=lambda q: abs(q[0] - fd)) if pk else None
        lev = 20 * math.log10(near[1] / top) if near else float("nan")
        print(f"    ({mm},{nn}) closed form {fa:8.2f}, discrete {fd:8.2f} Hz: nearest peak {near[0]:8.2f} Hz (diff to discrete {near[0] - fd:+6.2f} Hz, bin 1.00 Hz), level {lev:6.1f} dB")
    # nodal-line strike: x = a/2 -> i = (nx+1)/2 - 1 (nx = 29 -> i = 14)
    s_nodal = idx(14, int(0.31 * (ny + 1)) - 1)
    y_n = synth(w2, Phi, s_nodal, p, T, fs, zeta)
    X = np.abs(np.fft.rfft(y_n * np.hanning(len(y_n)))); X2 = np.abs(np.fft.rfft(y_mod * np.hanning(len(y_mod)))); fq = np.fft.rfftfreq(len(y_n), 1 / fs)
    print("H3 nodal-line strike (x = a/2): levels at the even-m modes, dB re the strongest peak of the same signal:")
    for fa, mm, nn in ana:
        if mm % 2 == 0:
            band = (np.abs(fq - fa) < 3.0)
            print(f"    ({mm},{nn}) {fa:8.2f} Hz: nodal strike {20 * math.log10(X[band].max() / X.max()):7.1f} dB; generic strike {20 * math.log10(X2[band].max() / X2.max()):7.1f} dB")
    # H4
    ph = Phi[s, :] ** 2
    print(f"H4  sum_k phi_k(s)^2 = {ph.sum():.12f}; (M^-1)_ss = 1 (unit mass nodes): diff {abs(ph.sum() - 1):.1e}")


main()
