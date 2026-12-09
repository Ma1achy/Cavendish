"""Shared constants for the atmosphere measurements (see CRITERIA.md)."""
import math

# Default site: the Beecroft Building, Oxford (reference/milestones/M17-site-and-baseline.md names the
# building; the repository holds no coordinates, so these are [from memory, to confirm with George]).
# Cross-check inside the repo: docs/research/gradiometer-environment.md section 2.3 has
# Omega cos(phi) = 4.5e-5 rad/s, i.e. phi = 51.89 degrees; the building is at about 51.76 N, 1.26 W.
LAT_DEG = 51.76
LON_DEG = -1.26
HEIGHT_M = 60.0  # about; only astropy needs it, refraction is off

# Hillaire 2020 (CGF 39(4)) Table 1, per metre at sea level, RGB = (680, 550, 440) nm
RAYLEIGH_S = (5.802e-6, 13.558e-6, 33.1e-6)
MIE_S = 3.996e-6
MIE_A = 4.40e-6
OZONE_A = (0.650e-6, 1.881e-6, 0.085e-6)
H_R = 8000.0
H_M = 1200.0
R_GROUND = 6360e3
R_TOP = 6460e3  # Hillaire; Bruneton 2008 used 6420 km


def wrap_deg(x: float) -> float:
    return (x + 180.0) % 360.0 - 180.0
