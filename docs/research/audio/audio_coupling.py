"""CPU audit for docs/research/audio.md, part G: what a sound source does to the towers.  numpy only.

Instrument constants from the repository: k_eff T^2 Delta_r = 2.40e10 rad per s^-2 (24 rad per eotvos),
T = 0.73 s, Delta_r = 5 m (docs/research/gradiometer-environment.md section 3 and paper-flight-phase.md); one shot's
noise at the goal 5e-5 rad (same note).  The response to a gradient oscillating at f is weighted by sinc^2(pi f T).

Criteria, written BEFORE running:
 G1 delta rho = p / c^2 for an adiabatic perturbation of an ideal gas: the finite-difference derivative of the isentrope
    rho(p) = rho0 (p/p0)^(1/gamma) at 1 Pa equals 1/c^2 to 1e-6 relative; and 1 Pa corresponds to 2.07 mK at constant pressure
    (the fluids note's number) within 1 %.  Control: the isothermal law (Newton's c) is a factor gamma = 1.4 off in delta rho, i.e. 40 % (the first draft of this line said 18 %, a slip: the ratio is gamma).
 G2 Newtonian noise of a point source (monopole) in free field.  The pressure p = (A/r) cos(omega t - k r) makes a spherically symmetric
    density perturbation, so the shell theorem gives the acceleration at distance d EXACTLY: g = G M(<d)/d^2, M(<d) = (4 pi / c^2) integral_0^d p r^2 dr,
    and the gradient along the line to the source 2 G M/d^3 (transverse -G M/d^3; field gradient of a point mass).  Criterion: a second, independent integration
    (centred on the receiver, 2-D quadrature over r' and polar angle) agrees with the shell result to 2 % at d = 3 lambda and d = lambda/4.
    Control: the same code with delta rho = p/c^2 replaced by a constant-sign p (a DC offset) fails the oscillation test: the shell mass grows as d^3.
 G2b (added after the review of PR 422, which found that the first draft's gradient 2 G M / d^3 left out the local density term).  The receiver sits INSIDE the
    density field, so the gradient of g_r(d) = -G M(<d)/d^2 is  T_rr = dg_r/dd = 2 G M/d^3 - 4 pi G rho(d)  (radial, along the line to the source)
    and T_tt = -G M/d^3 (transverse); T_rr + 2 T_tt = -4 pi G rho (Poisson).  Criterion: a central finite difference of the shell-theorem g(d) at fixed phase equals the
    analytic T_rr to 1e-5 of its amplitude, and the trace identity holds to 1e-12.  Control: the first draft's 2 G M/d^3 alone must FAIL this (relative error reported).
 G3 The numbers for the sources the owner named, at the stated distance, converted to phase with the instrument's constants and sinc^2 weight.
    The columns use the RADIAL gradient T_rr (the tower pair's baseline along the line to the source) and the transverse T_tt (perpendicular); the instrument's
    own component depends on the geometry, so both are shown and the larger is the bound.  A tower pair differences two accelerations 5 m apart, which is the
    gradient times 5 m only while k * 5 m << 1: where it is not (audible tones) the phase is bounded by 2 |g| k_eff T^2, also shown.
    No pass/fail; the criterion on the final phase is the proposed test: 'source with physics on' minus 'off' equals this value within 5 %.
 G4 Energy bookkeeping: the intensity of a monopole of acoustic power W integrated over a sphere gives W (pins rms vs peak, the 4 pi, rho c).
 G5 A speaker on a thick floor: an infinite-plate point mobility Y = 1/(8 sqrt(B m'')) and a first bound of the gradient from the surface-density
    dipole layer of the flexural wave (reported as an order of magnitude [D]; the FE solve of S28 replaces it).
"""
import math
import numpy as np

G = 6.674e-11
C, RHO0, P0, GAMMA = 343.2, 1.204, 101325.0, 1.4
T_FLIGHT = 0.73
KEFF_T2_DR = 2.40e10          # rad per s^-2
SHOT = 5e-5                   # rad per shot


def sinc2(f):
    """The response sinc^2(pi f T) is exactly zero at every multiple of 1/T = 1.37 Hz, and a tone at 1000 Hz is at 730 x 1/T: a null.
    A real source is never that exact, so numbers use the envelope min(1, 1/(pi f T)^2) (the largest the weight can be above 1/T)."""
    x = math.pi * f * T_FLIGHT
    return 1.0 if x < 1.0 else min(1.0, 1.0 / (x * x)) if x > math.pi else (math.sin(x) / x) ** 2


def shell_mass_amplitude(A, f, d, n=200001):
    """Amplitude of M(<d, t) = (4 pi / c^2) integral_0^d (A/r) cos(omega t - k r) r^2 dr  =  (4 pi A / c^2) integral r cos(wt - kr) dr.
    Returns (cos, sin) coefficients of cos(omega t) and sin(omega t); amplitude = hypot."""
    k = 2 * math.pi * f / C
    r = np.linspace(0, d, n)
    ic = np.trapezoid(r * np.cos(k * r), r)       # coefficient of cos(wt)  (cos(wt - kr) = cos wt cos kr + sin wt sin kr)
    is_ = np.trapezoid(r * np.sin(k * r), r)
    f0 = 4 * math.pi * A / C ** 2
    return f0 * ic, f0 * is_


def receiver_centred(A, f, d, nr=3000, nth=3000, rmax_lam=60.0, t_phase=0.0):
    """a_z = G integral delta_rho(s) cos(theta) / r'^2 dV about the receiver (source on +z at distance d); returns the acceleration toward the source at phase t_phase.
    Gaussian taper at rmax to kill the truncation ringing."""
    k = 2 * math.pi * f / C; lam = C / f
    rmax = rmax_lam * lam
    r = (np.arange(nr) + 0.5) * (rmax / nr)
    mu = (np.arange(nth) + 0.5) / nth * 2 - 1           # cos theta from -1 to 1
    R, MU = np.meshgrid(r, mu, indexing="ij")
    s = np.sqrt(d * d + R * R - 2 * d * R * MU)
    s = np.maximum(s, 1e-6 * lam)
    drho = (A / s) * np.cos(t_phase - k * s) / C ** 2
    taper = np.exp(-(R / (0.6 * rmax)) ** 8)
    integrand = drho * MU * taper                       # (dV / r'^2) = 2 pi dmu dr'; cos(theta) = mu toward the source
    return G * 2 * math.pi * np.sum(integrand) * (rmax / nr) * (2 / nth)


def main():
    # G1
    p1 = 1.0; h = 1e-3
    rho = lambda p: 1.204 * ((P0 + p) / P0) ** (1 / GAMMA)
    d_iso = (rho(h) - rho(-h)) / (2 * h)
    c_is = math.sqrt(GAMMA * P0 / RHO0)
    print(f"G1  d rho/d p (isentrope, numerical) = {d_iso:.6e}; 1/c^2 with c = sqrt(gamma p0/rho0) = {c_is:.2f} m/s: {1 / c_is ** 2:.6e}; rel diff {d_iso * c_is ** 2 - 1:+.2e}  (the 343.2 used elsewhere is 331.3 sqrt(1 + 20/273.15), not this c: {343.2 / c_is - 1:+.1e})")
    print(f"G1  1 Pa = {p1 / C ** 2:.3e} kg/m^3 = {p1 / C ** 2 / RHO0:.3e} of rho0 = {p1 / C ** 2 / RHO0 * 293.15 * 1e3:.2f} mK at constant pressure (drho/rho = -dT/T)")
    print(f"G1  control, isothermal law: d rho/d p = 1/(p0/rho0) -> ratio to the right value {(RHO0 / P0) * C ** 2:.3f} (+{((RHO0 / P0) * C ** 2 - 1) * 100:.0f} %)")
    # G2: comparison
    print("G2  shell theorem vs receiver-centred quadrature, acceleration toward the source (m/s^2 per unit A = 1 Pa m):")
    for f, dl in ((200.0, 3.0), (200.0, 0.25), (50.0, 1.0)):
        lam = C / f; d = dl * lam; A = 1.0
        for tp in (0.0, math.pi / 2, 2.0):
            # M(t) = ic cos(wt) + is sin(wt) at phase wt = tp
            ic, is_ = shell_mass_amplitude(A, f, d)
            M = ic * math.cos(tp) + is_ * math.sin(tp)
            g_shell = G * M / d ** 2
            g_num = receiver_centred(A, f, d, t_phase=tp)
            print(f"    f {f:5.0f} Hz, d = {dl:4.2f} lambda, phase {tp:4.2f}: shell {g_shell:+.4e}   receiver-centred {g_num:+.4e}   diff / amplitude {(g_num - g_shell) / (G * math.hypot(ic, is_) / d ** 2):+.3%}")
    # control: constant-sign pressure (DC offset): M grows as d^3
    d1, d2 = 10.0, 20.0
    M1 = 4 * math.pi / 3 * d1 ** 3 / C ** 2; M2 = 4 * math.pi / 3 * d2 ** 3 / C ** 2
    print(f"G2 control: a DC pressure offset has shell mass ratio {M2 / M1:.1f} between d = 20 and 10 m (d^3 growth, 8); the wave's shell mass saturates (bounded by 4 pi A/(c^2 k^2)(1+kd) ...)")
    # G2b: the gradient including the local density term
    print("G2b gradient of the shell-theorem field: finite difference of g(d) against T_rr = 2GM/d^3 - 4 pi G rho(d); control = the first draft's 2GM/d^3 alone:")
    for f, d in ((1000.0, 3.0), (50.0, 3.0), (1.0, 100.0), (0.1, 100.0)):
        A = 1.0 * math.sqrt(2) * d
        k = 2 * math.pi * f / C
        for tp in (0.3, 1.7):
            h = 1e-4 * d
            gm = lambda dd: G * (lambda ic, is_: ic * math.cos(tp) + is_ * math.sin(tp))(*shell_mass_amplitude(A, f, dd)) / dd ** 2
            fd = -(gm(d + h) - gm(d - h)) / (2 * h)               # g_r = -G M/d^2 (inward), so dg_r/dd = -d(GM/d^2)/dd
            ic, is_ = shell_mass_amplitude(A, f, d)
            M = ic * math.cos(tp) + is_ * math.sin(tp)
            rho = A / (d * C ** 2) * (math.cos(k * d) * math.cos(tp) + math.sin(k * d) * math.sin(tp))
            Trr = 2 * G * M / d ** 3 - 4 * math.pi * G * rho
            Ttt = -G * M / d ** 3
            amp = math.hypot(2 * G * ic / d ** 3 - 4 * math.pi * G * A / (d * C ** 2) * math.cos(k * d), 2 * G * is_ / d ** 3 - 4 * math.pi * G * A / (d * C ** 2) * math.sin(k * d))   # amplitude of T_rr itself
            print(f"    f {f:7.1f} Hz d {d:5.0f} m phase {tp}: FD {fd:+.4e}  analytic T_rr {Trr:+.4e}  rel err {abs(fd - Trr) / amp:.1e}   trace residual {abs(Trr + 2 * Ttt + 4 * math.pi * G * rho) / amp:.1e}   control (2GM/d^3 only) rel err {abs(fd - 2 * G * M / d ** 3) / amp:.2f}")
    # G3: the owner's sources
    print("G3  gradient and phase at a tower, per source (spherical wave, shell theorem, local density term included, then x 2.4e10 rad/s^-2 and the sinc^2(pi f T) weight):")
    print("    source                                         f Hz  d m   p_rms Pa   Gam_rr s^-2   Gam_tt s^-2  Gam(first draft)  phase rad (unweighted, max of rr/tt)  bounded by 2|g|  weight    phase rad   / shot noise")
    cases = [
        ("94 dB tone at 1 kHz, 3 m away", 1000.0, 3.0, 1.0),
        ("94 dB tone at 50 Hz, 3 m away", 50.0, 3.0, 1.0),
        ("120 dB speaker (20 Pa) at 1 kHz, 1 m", 1000.0, 1.0, 20.0),
        ("120 dB subwoofer (20 Pa) at 40 Hz, 1 m", 40.0, 1.0, 20.0),
        ("lorry, L_W 110 dB (0.1 W), 63 Hz, 10 m", 63.0, 10.0, math.sqrt(RHO0 * C * 0.1 / (4 * math.pi * 10.0 ** 2))),
        ("aircraft overhead, L_W 140 dB (100 W), 100 Hz, 300 m", 100.0, 300.0, math.sqrt(RHO0 * C * 100.0 / (4 * math.pi * 300.0 ** 2))),
        ("infrasound 1 Pa at 1 Hz (rms), 100 m", 1.0, 100.0, 1.0),
        ("infrasound 1 Pa at 0.1 Hz, 100 m", 0.1, 100.0, 1.0),
    ]
    for name, f, d, prms in cases:
        A = prms * math.sqrt(2) * d                          # peak pressure amplitude times distance
        ic, is_ = shell_mass_amplitude(A, f, d)
        Mamp = math.hypot(ic, is_)
        k = 2 * math.pi * f / C
        rc, rs = A / (d * C ** 2) * math.cos(k * d), A / (d * C ** 2) * math.sin(k * d)   # rho(d, t) = rc cos wt + rs sin wt
        Gam_old = 2 * G * Mamp / d ** 3                        # the first draft: leaves out the local term
        Gam = math.hypot(2 * G * ic / d ** 3 - 4 * math.pi * G * rc, 2 * G * is_ / d ** 3 - 4 * math.pi * G * rs)   # radial amplitude
        Gtt = G * Mamp / d ** 3                                # transverse amplitude
        gmax = max(Gam, Gtt)
        ph = gmax * KEFF_T2_DR
        bound = 2 * G * Mamp / d ** 2 * KEFF_T2_DR / 5.0       # 2 |g| k_eff T^2 with Delta_r = 5 m
        ph_used = min(ph, bound)
        w = sinc2(f)
        print(f"    {name:52s} {f:6.1f} {d:5.0f} {prms:9.3f}   {Gam:10.2e}   {Gtt:10.2e}   {Gam_old:10.2e}   {ph:12.2e}   {bound:10.2e}   {w:9.2e}   {ph_used * w:10.2e}   {ph_used * w / SHOT:9.1e}")
    # plane-wave reference (environment note row 19): 3.6e-15 s^-2 per Pa
    print(f"    reference: environment note row 19, a reflected plane wave: 3.6e-15 s^-2 per Pa = {3.6e-15 * KEFF_T2_DR:.1e} rad per Pa (unweighted)")
    # G4
    W = 0.1
    r = 7.0; p_rms = math.sqrt(RHO0 * C * W / (4 * math.pi * r * r))
    I = p_rms ** 2 / (RHO0 * C)
    print(f"G4  monopole W = {W} W: p_rms at 7 m = {p_rms:.4f} Pa, sphere integral of intensity = {I * 4 * math.pi * r * r:.6f} W (exact {W}); L_p = {20 * math.log10(p_rms / 2e-5):.1f} dB, L_W = {10 * math.log10(W / 1e-12):.1f} dB; "
          f"control peak instead of rms: {p_rms * math.sqrt(2) ** 2 / p_rms:.0f}x energy")
    # G5
    rho_c, E, nu, h = 2400.0, 30e9, 0.2, 0.2
    m = rho_c * h; B = E * h ** 3 / (12 * (1 - nu ** 2))
    Y = 1 / (8 * math.sqrt(B * m))
    print(f"G5  0.2 m concrete floor: m'' {m:.0f} kg/m2, B {B:.3e} N m, point mobility {Y:.2e} (m/s)/N; flexural speed at f: c_b = sqrt(omega)(B/m'')^(1/4)")
    for f, F in ((40.0, 100.0), (10.0, 100.0), (5.0, 100.0)):
        om = 2 * math.pi * f; cb = math.sqrt(om) * (B / m) ** 0.25; lamb = cb / f
        v = Y * F; u = v / om
        ell = lamb / (2 * math.pi)
        sigma = rho_c * u                                  # surface mass density of one displaced face
        # dipole layer of two opposite sheets h apart, field decays on the scale ell; gradient ~ 2 pi G sigma (h / ell) / ell
        Gam = 2 * math.pi * G * sigma * min(1.0, h / ell) / ell
        ph = Gam * KEFF_T2_DR
        print(f"    F = {F:5.0f} N at {f:4.0f} Hz: v {v:.2e} m/s, u {u:.2e} m, lambda_b {lamb:5.1f} m, Gamma ~ {Gam:.1e} s^-2, phase {ph:.1e} rad, sinc^2 {sinc2(f):.2e}, weighted {ph * sinc2(f):.1e} rad ({ph * sinc2(f) / SHOT:.1e} of one shot's noise)")
    # G5b: one source power -> volume velocity -> cone excursion -> reaction force on the floor -> floor velocity
    print("G5b one acoustic power, two consumers (a monopole-like subwoofer, ka << 1; W = rho w^2 Q^2 / (4 pi c) with Q the RMS volume velocity):")
    for W, f, Sd, mc in ((1.0, 40.0, 0.05, 0.1), (0.01, 40.0, 0.05, 0.1), (1.0, 100.0, 0.05, 0.1)):
        om = 2 * math.pi * f
        Qrms = math.sqrt(4 * math.pi * C * W / RHO0) / om
        Qa = Qrms * math.sqrt(2)                                  # amplitude
        x = Qa / (om * Sd)                                       # cone excursion amplitude
        F = mc * om * om * x                                    # reaction force amplitude on the cabinet (moving mass mc)
        prms1 = math.sqrt(RHO0 * C * W / (4 * math.pi))
        Lp = 20 * math.log10(prms1 / 2e-5)
        v = Y * F
        Pm = 0.5 * F * F * Y
        print(f"    W = {W:5.2f} W at {f:4.0f} Hz: L_p(1 m) {Lp:5.1f} dB, cone excursion {x * 1e3:5.1f} mm, floor force {F:6.1f} N, floor velocity {v:.1e} m/s, power into the floor {Pm * 1e3:.2f} mW ({Pm / W:.1e} of W)")
    print("    (the bound has no 'near-source' multiplier and uses the dipole thickness h / ell; at 5 Hz the flexural wavelength is larger than the hall, so the whole slab moves: use S28.)")


main()
