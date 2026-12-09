"""M4: the photometric ladder in the look's unit (1.0 = white diffuse surface lit by the sun at normal incidence)."""
import math
import warnings
import numpy as np
warnings.simplefilter("ignore")

AU, R_SUN = 1.495978707e11, 6.957e8
E_SUN = 1.0e5  # lux on the ground, high sun, clear: Hillaire 2016 quotes 100 000 to 120 000 (Wikipedia, not opened)
unit = E_SUN / math.pi  # cd/m2 of white = 1.0
print(f"unit white: {unit:.3e} cd/m2 at E_sun={E_SUN:.0e} lux")


def omega(diameter_deg):
    r = math.radians(diameter_deg) / 2
    return 2 * math.pi * (1 - math.cos(r))


# --- the sun disc, two routes -------------------------------------------------
om_A_lo, om_A_hi = omega(0.527), omega(0.545)           # Hillaire 2016 section 4.1 (31.6' to 32.7')
om_B_peri = omega(2 * math.degrees(R_SUN / (0.9833 * AU)))  # IAU radius over perihelion distance
om_B_aph = omega(2 * math.degrees(R_SUN / (1.0167 * AU)))
print(f"sun solid angle  A (Hillaire diameters) {om_A_lo:.3e}..{om_A_hi:.3e} sr ; B (IAU radius / orbit) {om_B_aph:.3e}..{om_B_peri:.3e} sr")
for tag, om in [("A mean", (om_A_lo + om_A_hi) / 2), ("B mean", (om_B_peri + om_B_aph) / 2)]:
    print(f"  {tag}: uniform-disc radiance = pi/omega = {math.pi / om:.3e} unit-whites; {E_SUN / om:.3e} cd/m2")
a, b = (om_A_lo + om_A_hi) / 2, (om_B_peri + om_B_aph) / 2
print("  routes agree within", round(abs(a / b - 1) * 100, 2), "%")
# limb darkening (Neckel 1996 as printed in Hillaire 2016 Appendix B, G channel): centre/mean radiance
mu = np.sqrt(1 - np.linspace(0, 1, 200001) ** 2)
a_g = 0.503
f = 1 - (1 - mu ** a_g)
r = np.linspace(0, 1, 200001)
mean = (f * r).sum() / r.sum()
print(f"  limb-darkening law as printed: centre / disc-mean = {1 / mean:.3f}, edge / mean = {f[-1] / mean:.3f}")
print(f"  centre radiance = {math.pi / a / mean:.3e} unit-whites (the number a pixel at the disc centre must hold)")
ctrl = omega(0.527 * 1.1)
print("  control: a 10 % larger diameter moves pi/omega by", round((math.pi / ctrl) / (math.pi / a) * 100 - 100, 1), "%")

# --- the moon ------------------------------------------------------------------
E_MOON, L_MOON, OM_MOON = 0.26, 3658.0, 7.11e-5  # Hillaire 2016 section 4.2
print(f"\nmoon: E/omega = {E_MOON / OM_MOON:.0f} cd/m2 (quoted {L_MOON:.0f}); disc = {L_MOON / unit:.4f} unit-whites; moonlit white = {E_MOON / E_SUN:.2e} unit-whites = {math.log2(E_MOON / E_SUN):.1f} EV")
alb = 0.12
route_B = alb * (1361 * 93.7) / math.pi / unit
print(f"  route B (geometric albedo 0.12, extra-terrestrial 1361 W/m2 at 93.7 lm/W, Lambert): {route_B:.4f} -> differs {abs(route_B / (L_MOON / unit) - 1) * 100:.0f} %  [albedo and opposition surge dominate]")

# --- the night sky -------------------------------------------------------------
print("\nnight, moonless: ~1e-3 lux total [recalled from photometry texts, not opened]:",
      f"{1e-3 / E_SUN:.1e} unit-whites = {math.log2(1e-3 / E_SUN):.1f} EV")
print("  Hillaire 2016 section 4.3 prints E_stars = 3e-2 W/m2; Jensen 2001 (his source) prints 3e-8 W/m2 for integrated starlight: a six-order disagreement, Jensen's number used")

# --- what rgba16float holds ----------------------------------------------------
f16 = np.float16
print("\nrgba16float: max", float(np.finfo(f16).max), "smallest normal", float(np.finfo(f16).smallest_normal), "smallest subnormal", 2.0 ** -24)
for tag, v in [("sun disc centre", 5.4e4), ("sun disc x 2 (EV +1)", 1.08e5), ("full-moon disc", L_MOON / unit), ("moonlit white", E_MOON / E_SUN),
               ("moonless sky", 1e-3 / E_SUN)]:
    h = float(f16(v))
    print(f"  {tag:22s} {v:.3e} -> {h:.3e}  relative error {abs(h / v - 1) * 100:6.2f} %" if h else f"  {tag:22s} {v:.3e} -> 0 (underflow)")
print("  EV span, sun disc centre to moonless sky:", round(math.log2(5.4e4 / (1e-3 / E_SUN)), 1), "stops; rgba16float normal range spans", round(math.log2(65504 / 6.1035e-5), 1), "stops")
sp = 2.0 ** -24
v = E_MOON / E_SUN
print(f"  moonlit white: subnormal spacing {sp:.2e} is {sp / v * 100:.1f} % of the value ({math.log2(v / sp):.1f} bits); after +18.6 EV of gain the steps are {sp / v * 100:.1f} % apart")
print("  moonless sky 1e-8 is below the smallest subnormal 6e-8: the whole night sky is 0 in rgba16float unless light is pre-exposed")
