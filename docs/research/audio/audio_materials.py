"""CPU audit for docs/research/audio.md, part C: what the material library's data gives acoustically.  numpy only.

Criteria, written BEFORE running:
 C1 Normal-incidence transmission loss of a limp (mass-only) leaf, TL = 10 lg[1 + (pi f m / (rho0 c))^2], m = rho h
    (derived from the plane-wave transmission coefficient tau = 1/(1 + (omega m / (2 rho0 c))^2)).  Criterion: the
    code reproduces the textbook rule of thumb TL ~ 20 lg(f m) - 42.4 dB within 0.3 dB for pi f m >> rho0 c.
    Control: the same wall treated as a thin hard boundary with the half-space impedance mismatch alone
    (TL = -10 lg[4 Z1 Z2 / (Z1 + Z2)^2], Z = rho c_L) gives a loss that is wrong by more than 20 dB at 500 Hz for 0.2 m concrete.
 C2 Coincidence (critical) frequency f_c = c^2/(2 pi) sqrt(m / B), B = E h^3 / (12 (1 - nu^2)) from the spec's own
    young, poisson, density and a thickness.  Criterion: 6 mm glass lies in 1.8 to 2.3 kHz and 200 mm concrete in
    60 to 120 Hz (both consistent with the usual textbook values, [S]).  This shows which spec fields feed it.
 C3 Absorption cannot follow from density and modulus: the half-space (normal-incidence) absorption
    alpha = 4 Z1 Z2/(Z1 + Z2)^2 of concrete, brick, glass, oak, steel against the measured table (Parker via
    Wikipedia; concrete .01-.02, brick .03-.05).  Criterion (stated as a bound): the derived value is below the
    measured one by more than a factor 10 for every hard solid, so the library needs a surface absorption field.
 C4 Compare the Steam Audio presets (400 Hz, 2.5 kHz, 15 kHz bands) with the spec-derived mass-law loss for
    the same materials, as a sanity table (reported, not a pass/fail: presets are data of unstated provenance).
"""
import math
import numpy as np

RHO0, C0 = 1.204, 343.2
Z0 = RHO0 * C0

# name: (density kg/m3, young Pa, poisson, longitudinal speed m/s from sqrt(E (1-nu)/(rho (1+nu)(1-2nu))), thickness m)
LIB = {
    "concrete 200 mm": (2400.0, 30e9, 0.20, 0.20),
    "brick 110 mm": (1920.0, 15e9, 0.15, 0.11),          # E and nu not in the library (None): assumed here, 15 GPa / 0.15 typical [G]
    "glass 6 mm": (2500.0, 70e9, 0.22, 0.006),
    "oak 25 mm": (750.0, 11e9, 0.35, 0.025),            # nu not in the library: assumed 0.35 [G]
    "steel 3 mm": (7850.0, 200e9, 0.29, 0.003),
}


def cL(rho, E, nu):
    return math.sqrt(E * (1 - nu) / (rho * (1 + nu) * (1 - 2 * nu)))


def tl_mass(f, m):
    return 10 * np.log10(1 + (math.pi * np.asarray(f, float) * m / Z0) ** 2)


def f_crit(rho, E, nu, h):
    m = rho * h
    B = E * h ** 3 / (12 * (1 - nu ** 2))
    return C0 ** 2 / (2 * math.pi) * math.sqrt(m / B)


def main():
    bands = np.array([125, 250, 500, 1000, 2000, 4000.0])
    print("C1  TL (dB) of a limp leaf, normal incidence, per octave band", bands.astype(int))
    for k, (rho, E, nu, h) in LIB.items():
        m = rho * h
        print(f"    {k:16s} m'' = {m:7.1f} kg/m2   ", np.round(tl_mass(bands, m), 1), f"  rule 20lg(f m)-42.4 at 1 kHz: {20 * math.log10(1000 * m) - 42.4:.1f}")
    m = 480.0
    worst = max(abs(tl_mass(f, m) - (20 * math.log10(f * m) - 42.4)) for f in (500, 1000, 2000, 4000))
    print(f"C1 check: concrete, max |formula - rule of thumb| over 0.5..4 kHz = {worst:.2f} dB (criterion 0.3)")
    rho, E, nu, h = LIB["concrete 200 mm"]
    c = cL(rho, E, nu)
    Z = rho * c
    tl_half = -10 * math.log10(4 * Z0 * Z / (Z0 + Z) ** 2)
    print(f"C1 control: half-space impedance mismatch alone, concrete: c_L {c:.0f} m/s, Z {Z:.2e}, TL {tl_half:.1f} dB, against {tl_mass(500, 480.0):.1f} dB (mass law, 500 Hz): off by {abs(tl_mass(500, 480.0) - tl_half):.1f} dB")
    print("C2  critical frequencies from the spec's own fields:")
    for k, (rho, E, nu, h) in LIB.items():
        print(f"    {k:16s} f_c = {f_crit(rho, E, nu, h):9.0f} Hz")
    print("C3  derived half-space absorption alpha = 4 Z1 Z2/(Z1+Z2)^2:")
    measured = {"concrete 200 mm": (0.01, 0.02), "brick 110 mm": (0.03, 0.05), "oak 25 mm": (0.07, 0.15)}
    for k, (rho, E, nu, h) in LIB.items():
        Z = rho * cL(rho, E, nu)
        a = 4 * Z0 * Z / (Z0 + Z) ** 2
        mm = measured.get(k)
        print(f"    {k:16s} derived {a:.2e}   measured (Parker, 125 Hz-2 kHz) {mm if mm else 'n/a'}   ratio measured/derived {'%.0f-%.0f' % (mm[0] / a, mm[1] / a) if mm else ''}")
    print("C4  Steam Audio presets (transmission as printed, bands 400 Hz / 2.5 kHz / 15 kHz), against 10 lg and 20 lg of the fraction, and the mass-law loss here at the three centres:")
    preset = {"concrete": (0.015, 0.002, 0.001, "concrete 200 mm"), "brick": (0.015, 0.015, 0.015, "brick 110 mm"),
              "glass": (0.060, 0.044, 0.011, "glass 6 mm"), "wood": (0.070, 0.014, 0.005, "oak 25 mm"), "metal": (0.200, 0.025, 0.010, "steel 3 mm")}
    for k, (a, b, c_, lib) in preset.items():
        m = LIB[lib][0] * LIB[lib][3]
        print(f"    {k:9s} fractions {a:.3f} {b:.3f} {c_:.3f} -> as intensity {[round(-10 * math.log10(x), 1) for x in (a, b, c_)]} dB; mass law ({lib}) {np.round(tl_mass([400, 2500, 15000], m), 1)} dB")


main()
