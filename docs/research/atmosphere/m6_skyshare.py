"""M6: horizontal sky irradiance over direct normal irradiance, single scattering and Hillaire (2020) isotropic multiple scattering."""
import sys
import numpy as np
from atmo import *

ALT_GRID = 100e3 * (np.arange(16) / 15.0) ** 2


def fib_sphere(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    ph = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(ph), r * np.sin(ph), z], -1)


def march(p, d, length, sun, n, **kw):
    """Points, step lengths, transmittance from p to each point, and the sun's transmittance there."""
    u = (np.arange(n) + 0.5) / n
    t = length[..., None] * u ** 2
    dt = length[..., None] * (2 * u / n)
    pts = p[..., None, :] + t[..., None] * d[..., None, :]
    h = np.linalg.norm(pts, axis=-1) - R_GROUND
    ext = extinction(h, **kw)
    cum = np.cumsum(ext * dt[..., None], axis=-2) - 0.5 * ext * dt[..., None]
    return pts, h, dt, np.exp(-cum), transmittance_to_sun(pts, sun, n=16, **kw)


def psi_ms(sun, albedo, n_dir=64, n_step=24, **kw):
    """Hillaire's multiple-scattering transfer function at each altitude of ALT_GRID, per channel (sr^-1)."""
    dirs = fib_sphere(n_dir)
    out = np.zeros((len(ALT_GRID), 3))
    for j, h0 in enumerate(ALT_GRID):
        x = np.array([0.0, 0.0, R_GROUND + h0 + 1.0])
        p = np.broadcast_to(x, dirs.shape)
        far = ray_sphere_far(p, dirs, R_TOP)
        gnd = ray_sphere_near(p, dirs, R_GROUND)
        length = np.where(np.isfinite(gnd), gnd, far)
        pts, h, dt, T, Ts = march(p, dirs, length, sun, n_step, **kw)
        sr, sm = scatter_coef(h, mie_scale=kw.get("mie_scale", 1.0), ray_scale=kw.get("ray_scale", 1.0))
        sigma_s = sr + sm
        L0 = (sigma_s * Ts * T * dt[..., None]).sum(-2) / (4 * np.pi)
        Lf = (sigma_s * T * dt[..., None]).sum(-2)
        hit = np.isfinite(gnd)
        if hit.any():  # light reflected by the ground, seen through the air between
            end = p[hit] + gnd[hit][:, None] * dirs[hit]
            Tg = np.exp(-optical_depth(p[hit], dirs[hit], gnd[hit], n=24, **kw))
            Ls = transmittance_to_sun(end, sun, n=16, **kw) * max(sun @ (end[0] / np.linalg.norm(end[0])), 0.0) * albedo / np.pi
            L0[hit] += Tg * Ls
        L2 = L0.mean(0)
        fms = Lf.mean(0)
        out[j] = L2 / (1 - fms)
    return out


def sky_irradiance(elev, albedo, n_mu=48, n_ph=40, n_step=48, ms=True, **kw):
    sun = sun_dir(elev)
    ps = psi_ms(sun, albedo, **kw) if ms else None
    u = (np.arange(n_mu) + 0.5) / n_mu
    mu = u ** 2
    wmu = 2 * u / n_mu
    ph = (np.arange(n_ph) + 0.5) / n_ph * np.pi
    wph = np.pi / n_ph * 2  # symmetric half plane
    M, PH = np.meshgrid(mu, ph, indexing="ij")
    st = np.sqrt(1 - M ** 2)
    d = np.stack([st * np.sin(PH), st * np.cos(PH), M], -1).reshape(-1, 3)  # sun toward +y
    p = np.broadcast_to(np.array([0.0, 0.0, R_GROUND + 1.0]), d.shape)
    length = ray_sphere_far(p, d, R_TOP)
    pts, h, dt, T, Ts = march(p, d, length, sun, n_step, **kw)
    sr, sm = scatter_coef(h, mie_scale=kw.get("mie_scale", 1.0), ray_scale=kw.get("ray_scale", 1.0))
    cosg = (d @ sun)[:, None]
    single = ((sr * phase_rayleigh(cosg)[..., None] + sm * phase_cs(cosg)[..., None]) * Ts * T * dt[..., None]).sum(-2)
    multi = np.zeros_like(single)
    if ms:
        psi = np.stack([np.interp(h, ALT_GRID, ps[:, c]) for c in range(3)], -1)
        multi = ((sr + sm) * psi * T * dt[..., None]).sum(-2)
    w = (wmu[:, None] * np.ones((1, n_ph)) * wph).reshape(-1) * M.reshape(-1)  # cos(theta) dOmega
    Es = (single * w[:, None]).sum(0)
    Em = (multi * w[:, None]).sum(0)
    D = transmittance_to_sun(np.array([[0.0, 0.0, R_GROUND + 1.0]]), sun, n=300, **kw)[0]
    return Es, Em, D


if __name__ == "__main__":
    print("elev albedo | sky/direct-normal  single (R,G,B) | multi adds % (R,G,B) | sky share of global horizontal (G)")
    res = {}
    for elev in (60, 30, 10):
        for alb in (0.3, 0.0):
            Es, Em, D = sky_irradiance(elev, alb)
            res[(elev, alb)] = (Es, Em, D)
            glob = (Es + Em)[1] + D[1] * np.sin(np.radians(elev))
            print(f"{elev:4d} {alb:5.1f} | {np.array2string(Es / D, precision=4):26s} | {np.array2string(Em / Es * 100, precision=1):22s} | {(Es + Em)[1] / glob:.3f}")
    Es, Em, D = res[(60, 0.3)]
    r = (Es + Em) / D
    print("\ncriterion: sky/direct-normal at 60 deg in 0.05..0.25 (G):", 0.05 <= r[1] <= 0.25, round(r[1], 4), "| MS adds 5..40 % in blue at 60 deg:", 5 <= Em[2] / Es[2] * 100 <= 40, round(Em[2] / Es[2] * 100, 1))
    Es0, _, D0 = sky_irradiance(60, 0.3, ms=False, ray_scale=0.0, mie_scale=0.0)
    print("control (scattering off): sky/direct =", np.round(Es0 / D0, 6))
    Es10, Em10, D10 = sky_irradiance(60, 0.3, ray_scale=10.0)
    print("control (Rayleigh x10): sky/direct (G) =", round(((Es10 + Em10) / D10)[1], 3), "(> 0.25 expected)")
    Esb, Emb, Db = sky_irradiance(60, 0.3, n_mu=96, n_ph=80, n_step=96)
    print("convergence (2x directions and steps): G changes", round(abs(((Esb + Emb) / Db)[1] / r[1] - 1) * 100, 2), "%")
    print("\nhaze: Mie x5 (about V = 20 km class), 60 deg, albedo 0.3:", np.round(sum(sky_irradiance(60, 0.3, mie_scale=5.0)[:2]) / sky_irradiance(60, 0.3, mie_scale=5.0)[2], 4))
