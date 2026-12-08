"""Referee's order-of-magnitude estimate of an effect section 5.3 does not list: the finite size and velocity
spread of the atom cloud. The read of eq. (1) is for one atom on the unperturbed arms; a cloud of rms size s_x and
rms transverse velocity s_v averages the phase over the launch position and velocity, which to second order
adds 1/2 (s_x^2 d2/dx0^2 + s_v^2 d2/dv^2) Delta Phi. Point mass of 1382 kg (the 0.8 m aluminium-density-free
benchmark cube at 2700 kg/m^3) 1.5 m from the lower launch point, level with it, first-order model of the paper.

Criterion written first: report the size in rad and in units of the per-shot noise 5e-5 rad; the estimate is
useful only if it is within a factor of ~3 of one number for s_x = 1 mm, s_v = 1 mm/s versus 10 mm/s; no claim is
made about a real cloud (temperature, size and the vertical directions are not those of any published design).
Control: a uniform field (no curvature) must give exactly zero (the second differences of a linear V vanish).
"""
import numpy as np
G = 6.674e-11; M = 0.8**3 * 2700
hbar = 1.054571817e-34; amu = 1.66053906660e-27
m = 86.908877 * amu; lam = 698e-9; n = 1000; T = 0.73; g = 9.80665; u0 = 3.86
k = 2 * np.pi / lam; vk = n * hbar * k / m; DR = 5.0
N = 4001
t = np.linspace(0, 2 * T, N); tau = np.clip(t - T, 0, None)
zu = np.where(t <= T, (u0 + vk) * t - 0.5 * g * t**2, ((u0 + vk) * T - 0.5 * g * T**2) + (u0 - g * T) * tau - 0.5 * g * tau**2)
zl = np.where(t <= T, u0 * t - 0.5 * g * t**2, (u0 * T - 0.5 * g * T**2) + (u0 - g * T + vk) * tau - 0.5 * g * tau**2)
w = np.ones(N); w[0] = w[-1] = 0.5; w *= t[1] - t[0]
mh = m / hbar

def phase(x0, vx, y0=0.0, vy=0.0, d=1.5, field="point"):
    """Delta Phi for a launch offset (x0, y0) and horizontal velocities (vx, vy) of the cloud's atom; the source at (d, 0, 0)."""
    X = d - (x0 + vx * t); Y = -(y0 + vy * t)
    def V(z):
        if field == "uniform":
            return -9.0e-7 * z
        return -G * M / np.sqrt(X**2 + Y**2 + z**2)
    f = lambda zk: mh * np.sum(w * (V(zu + zk) - V(zl + zk)))
    return f(0.0) - f(DR)

def d2(fun, h):
    return (fun(h) - 2 * fun(0.0) + fun(-h)) / h**2

for field in ("uniform", "point"):
    P0 = phase(0, 0, field=field)
    # position: radial (x) and tangential (y); velocity: radial and tangential
    dxx = d2(lambda h: phase(h, 0, field=field), 1e-2)
    dyy = d2(lambda h: phase(0, 0, y0=h, field=field), 1e-2)
    dvv = d2(lambda h: phase(0, h, field=field), 1e-2)
    dvyvy = d2(lambda h: phase(0, 0, vy=h, field=field), 1e-2)
    print("%s: Delta Phi = %+.4f rad; d2/dx0^2 = %+.3e, d2/dy0^2 = %+.3e rad/m^2; d2/dvx^2 = %+.3e, d2/dvy^2 = %+.3e rad/(m/s)^2" % (field, P0, dxx, dyy, dvv, dvyvy))
    for sx, sv in ((1e-3, 1e-3), (1e-3, 1e-2), (1e-4, 1e-3)):
        shift = 0.5 * ((sx**2) * (dxx + dyy) + sv**2 * (dvv + dvyvy))
        print("    s_x = %.1e m, s_v = %.1e m/s : mean over the cloud shifts the phase by %+.2e rad  (%.2g x the 5e-5 rad shot noise)" % (sx, sv, shift, abs(shift) / 5e-5))
