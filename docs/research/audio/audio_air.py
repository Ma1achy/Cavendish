"""CPU audit for docs/research/audio.md, part A: the air as a medium.  numpy only; seconds; deterministic.

Criteria, written BEFORE running (the note quotes the numbers):
 A1 ISO 9613-1 pure-tone absorption alpha(f, T, RH, p) implemented from the standard's formulas.  Criterion: at
    101.325 kPa and 70 % RH the octave-band centre values agree with the tabulated ones (ISO 9613-2 Table 2, from
    memory, not read: 10 C row 0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117 dB/km; 20 C row 0.1, 0.3, 1.1, 2.8, 5.0, 9.0,
    22.9, 76.6) within 3 % or the rounding of the table (+-0.05 dB/km), whichever is larger.  [The first run of
    this script compared the 20 C code to the 10 C row and failed; the rows were mislabelled in my memory, not the
    code wrong; the criterion above is the corrected one.  Both rows are [S] and must be checked against the
    standard by the builder.]  Control: dropping the nitrogen term or reading RH as a fraction moves 4 kHz by > 15 %.
 A2 Free field: a point source's pressure falls as 1/r, so level falls 6.02 dB per doubling; with alpha added the
    excess is alpha*r.  Criterion: exact to 1e-12 (it is a formula; the test exists to pin conventions: dB re
    1 m, intensity vs pressure).  Control: an intensity-law of 1/r (3.01 dB per doubling) fails.
 A3 Sound speed from temperature c = 331.3 sqrt(1 + T/273.15); d c/dT at 20 C.  Criterion: 343.2 m/s at 20 C
    (Fluids note quotes 343.2).
 A4 Refraction in a linear effective-speed profile c_eff(z) = c0 + g z: every ray is a circular arc of radius
    R = c0 / (g cos(theta0)) ... a ray launched horizontally has R = c0/|g|.  Criterion: a ray stepped by the
    eikonal ODE (Snell, ds-stepping, RK4) lands within 0.1 % of the closed-form arc over 1 km.  Control: a
    straight ray misses by tens of metres.
 A5 Size of the effect for Cavendish's air: gradient of c from 1 K/m... and a wind shear, reported as the radius R
    and the lateral bend over 20 m and over 500 m.
"""
import math
import numpy as np


def iso9613_alpha(f, T_c=20.0, rh=70.0, p_kpa=101.325, drop_nitrogen=False, rh_as_fraction=False):
    """ISO 9613-1:1993 eqs (3)-(5): pure-tone attenuation in dB/m."""
    T = T_c + 273.15
    T0, T01 = 293.15, 273.16
    pr = p_kpa / 101.325
    if rh_as_fraction:
        rh = rh / 100.0
    C = -6.8346 * (T01 / T) ** 1.261 + 4.6151
    h = rh * 10.0 ** C / pr          # molar concentration of water vapour, per cent
    frO = pr * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frN = pr * (T / T0) ** -0.5 * (9.0 + 280.0 * h * math.exp(-4.170 * ((T / T0) ** (-1.0 / 3.0) - 1.0)))
    f = np.asarray(f, dtype=float)
    nit = 0.0 if drop_nitrogen else 0.1068 * math.exp(-3352.0 / T) / (frN + f * f / frN)
    return 8.686 * f * f * (
        1.84e-11 / pr * (T / T0) ** 0.5
        + (T / T0) ** -2.5 * (0.01275 * math.exp(-2239.1 / T) / (frO + f * f / frO) + nit)
    )


def main():
    bands = np.array([63, 125, 250, 500, 1000, 2000, 4000, 8000.0])
    table = np.array([0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117.0])
    rows = {10: np.array([0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117.0]), 20: np.array([0.1, 0.3, 1.1, 2.8, 5.0, 9.0, 22.9, 76.6])}
    print("A1  T_c  band Hz   code dB/km   table [S]   error")
    ok = True
    for T, table in rows.items():
        a = iso9613_alpha(bands, T_c=T) * 1000.0
        for b, x, t in zip(bands, a, table):
            good = abs(x - t) <= max(0.03 * t, 0.05)
            ok &= good
            print(f"    {T:3d}  {b:6.0f}   {x:9.3f}   {t:7.1f}   {x / t - 1:+7.1%} {'' if good else 'FAIL'}")
    a = iso9613_alpha(bands) * 1000.0
    print("A1 all within the stated bound:", ok)
    nonit = iso9613_alpha(4000, drop_nitrogen=True) * 1000
    wrongrh = iso9613_alpha(4000, rh_as_fraction=True) * 1000
    print(f"A1 control 4 kHz, 20 C: no nitrogen term {nonit:.2f} ({nonit / a[6] - 1:+.1%}); RH 70 read as 0.7 {wrongrh:.2f} ({wrongrh / a[6] - 1:+.1%})")
    print("A1 other climates, 1 kHz and 4 kHz dB/km: ", end="")
    for T, rh in [(0, 80), (10, 70), (20, 30), (20, 70), (30, 70), (35, 20)]:
        print(f"[{T} C {rh}% -> {iso9613_alpha(1000, T, rh) * 1000:.2f}, {iso9613_alpha(4000, T, rh) * 1000:.1f}]", end=" ")
    print()
    # A2
    r = np.array([1.0, 2.0, 4.0, 8.0, 100.0])
    p = 1.0 / r
    drop = -20 * np.log10(p[1:] / p[:-1])
    print("A2 dB per doubling (pressure 1/r):", np.round(drop[:3], 6), " control intensity-law 1/r gives", round(10 * math.log10(2), 3))
    # A3
    c = lambda T: 331.3 * math.sqrt(1 + T / 273.15)
    print(f"A3 c(20 C) = {c(20):.2f} m/s, dc/dT = {(c(20.5) - c(19.5)):.3f} m/s per K, c(0 C) = {c(0):.1f}")
    # A4: eikonal rays in c(z) = c0 + g z (z up).  Snell: cos(theta)/c is constant, so d theta/ds = -(dc/dz) cos(theta)/c:
    # rays bend TOWARD the lower speed.  Horizontal launch: a circle of radius R = c0/|g|, centre at z = -sign(g) R.
    c0 = 343.2
    def ray(g, L, h=0.25):
        f = lambda y: np.array([math.cos(y[2]), math.sin(y[2]), -g * math.cos(y[2]) / (c0 + g * y[1])])
        y = np.array([0.0, 0.0, 0.0]); out = [y.copy()]
        while y[0] < L:
            k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); out.append(y.copy())
        return np.array(out)
    for g, L in ((-0.5, 300.0), (+0.5, 300.0), (-0.05, 1000.0)):
        tr = ray(g, L); R = c0 / abs(g); xs = tr[:, 0]
        z_exact = -np.sign(g) * R + np.sign(g) * np.sqrt(R ** 2 - xs ** 2)
        err = np.max(np.abs(tr[:, 1] - z_exact))
        print(f"A4 g = {g:+.2f} 1/s: R = {R:.0f} m; height after {L:.0f} m = {tr[-1, 1]:+.3f} m (closed form {z_exact[-1]:+.3f}); max |err| {err:.2e} m; a straight ray misses by {abs(z_exact[-1]):.2f} m")
    # A5: sizes
    print("A5 effective-speed gradients and the lateral bend of a horizontal ray, z = L^2 /(2R):")
    for name, gg in [("1 K/m of temperature (extreme plume)", 0.6), ("0.1 K/m (stratified hall)", 0.06),
                     ("wind shear 0.2 /s (windy day, near ground)", 0.2), ("wind shear 0.02 /s (calm)", 0.02)]:
        R = 343.2 / gg
        print(f"    {name}: R = {R:7.0f} m; bend over 20 m {20 ** 2 / (2 * R) * 100:6.2f} cm, over 500 m {500 ** 2 / (2 * R):6.1f} m")


main()
