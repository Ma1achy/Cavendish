"""A small RGB spherical atmosphere (Hillaire 2020 Table 1 coefficients); numpy, no dependencies beyond that."""
import numpy as np
from common import *

SIG_R = np.array(RAYLEIGH_S)
SIG_M_S = np.array([MIE_S] * 3)
SIG_M_E = np.array([MIE_S + MIE_A] * 3)
SIG_O = np.array(OZONE_A)


def densities(h):
    h = np.asarray(h)
    return np.exp(-h / H_R), np.exp(-h / H_M), np.maximum(0.0, 1.0 - np.abs(h - 25e3) / 15e3)


def extinction(h, ozone=True, mie_scale=1.0, ray_scale=1.0):
    dr, dm, do = densities(h)
    e = ray_scale * dr[..., None] * SIG_R + mie_scale * dm[..., None] * SIG_M_E
    if ozone:
        e = e + do[..., None] * SIG_O
    return e


def scatter_coef(h, mie_scale=1.0, ray_scale=1.0):
    dr, dm, _ = densities(h)
    return ray_scale * dr[..., None] * SIG_R, mie_scale * dm[..., None] * SIG_M_S


def ray_sphere_far(p, d, radius):
    """Distance along d to the far side of the sphere of this radius about the origin (p inside) or nan."""
    b = (p * d).sum(-1)
    c = (p * p).sum(-1) - radius ** 2
    disc = b * b - c
    return np.where(disc >= 0, -b + np.sqrt(np.maximum(disc, 0)), np.nan)


def ray_sphere_near(p, d, radius):
    b = (p * d).sum(-1)
    c = (p * p).sum(-1) - radius ** 2
    disc = b * b - c
    t = -b - np.sqrt(np.maximum(disc, 0))
    return np.where((disc >= 0) & (t > 0), t, np.inf)


def optical_depth(p, d, length, n=48, **kw):
    """Integral of extinction along p + t d for t in [0, length], quadratic step spacing; returns (...,3)."""
    u = (np.arange(n) + 0.5) / n
    t = length[..., None] * u ** 2  # (...,n)
    w = length[..., None] * (2 * u / n)  # dt
    pts = p[..., None, :] + t[..., None] * d[..., None, :]
    h = np.linalg.norm(pts, axis=-1) - R_GROUND
    e = extinction(h, **kw)
    return (e * w[..., None]).sum(-2)


def transmittance_to_sun(p, sun, n=32, **kw):
    """exp(-tau) from p to the top of the atmosphere along the sun direction, 0 when the planet blocks it."""
    d = np.broadcast_to(sun, p.shape)
    length = ray_sphere_far(p, d, R_TOP)
    blocked = np.isfinite(ray_sphere_near(p, d, R_GROUND - 1.0))
    tau = optical_depth(p, d, length, n=n, **kw)
    return np.where(blocked[..., None], 0.0, np.exp(-tau))


def phase_rayleigh(mu):
    return 3.0 * (1.0 + mu * mu) / (16.0 * np.pi)


def phase_cs(mu, g=0.8):
    return 3.0 / (8.0 * np.pi) * ((1 - g * g) * (1 + mu * mu)) / ((2 + g * g) * (1 + g * g - 2 * g * mu) ** 1.5)


def sun_dir(elev_deg):
    e = np.radians(elev_deg)
    return np.array([0.0, np.cos(e), np.sin(e)])  # z up, sun toward +y
