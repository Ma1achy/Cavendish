"""Criterion R4: the full semi-classical phase of one interferometer in 30-digit arithmetic, with the
source at strength +eps and -eps, to be set beside the first-order formula of `rotation.py`.

No expansion in the source is used here: the arms are integrated with the source in, the action is
integrated along them (L/m = v^2/2 + v.(Omega x r) - g z - V_s), the laser phase is added at each
pulse (+K.r absorbing, -K.r emitting) and the separation phase p_mean.(r_u - r_l)/hbar at the output
port. [Phi(+eps) - Phi(-eps)]/2 removes the second order in the source.

`rotation.py` and this file share the setup (`Setup`), not any formula.
"""
from __future__ import annotations

import mpmath as mp

import rotation as rot

mp.mp.dps = 34


def run(setup: rot.Setup, mass: float, at: tuple[float, float, float], z0: float, laser_sign: float = 1.0) -> mp.mpf:
    """Phi_C of the interferometer launched from z0, in radians (a huge number: ~1e10)."""
    om = [mp.mpf(float(x)) for x in setup.omega]
    gam = [[mp.mpf(float(x)) for x in row] for row in setup.gamma]
    g = mp.mpf(rot.GRAVITY)
    gm = mp.mpf(rot.BIG_G) * mp.mpf(mass)
    src = [mp.mpf(float(x)) for x in at]
    mh = mp.mpf(rot.MH)
    half = mp.mpf(setup.half)

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

    def rhs(_t, y):
        r, v = y[0:3], y[3:6]
        d = [r[i] - src[i] for i in range(3)]
        dist = mp.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
        acc_s = [-gm * d[i] / dist**3 for i in range(3)]
        cor = cross(om, v)
        a = [-2 * cor[i] + acc_s[i] + sum(gam[i][j] * r[j] for j in range(3)) for i in range(3)]
        a[2] -= g
        vs = -gm / dist
        orr = cross(om, r)
        lag = (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) / 2 + sum(v[i] * orr[i] for i in range(3)) - g * r[2] \
            + sum(r[i] * gam[i][j] * r[j] for i in range(3) for j in range(3)) / 2 - vs
        return [v[0], v[1], v[2], a[0], a[1], a[2], lag]

    def kvec(t):
        return [mp.mpf(float(x)) for x in setup.kvec(t)]

    def fly(y0, t0, t1):
        f = mp.odefun(rhs, t0, y0)
        return f(t1)

    def momentum(y):  # p/hbar
        r, v = y[0:3], y[3:6]
        orr = cross(om, r)
        return [mh * (v[i] + orr[i]) for i in range(3)]

    k0, kt, k2 = kvec(0.0), kvec(float(half)), kvec(float(2 * half))
    v0 = [mp.mpf(setup.transverse[0]), mp.mpf(setup.transverse[1]), mp.mpf(setup.launch)]
    ends = {}
    laser = {}
    for name, first_kick, second_sign in (("l", None, +1), ("u", k0, -1)):
        v = list(v0)
        if first_kick is not None:
            v = [v[i] + first_kick[i] / mh for i in range(3)]
        y0 = [mp.mpf(0), mp.mpf(0), mp.mpf(z0)] + v + [mp.mpf(0)]
        yt = fly(y0, mp.mpf(0), half)
        s1 = yt[6]
        r_t = yt[0:3]
        yt = list(yt)
        for i in range(3):
            yt[3 + i] += second_sign * kt[i] / mh
        yt[6] = mp.mpf(0)
        y2 = fly(yt, half, 2 * half)
        ends[name] = (y2, s1 + y2[6])
        if name == "l":
            laser[name] = sum(kt[i] * r_t[i] for i in range(3)) - sum(k2[i] * y2[i] for i in range(3))
        else:
            laser[name] = sum(k0[i] * 0 for i in range(3))  # r(0) = (0, 0, z0): K.r(0) below
            laser[name] = sum(k0[i] * [0, 0, z0][i] for i in range(3)) - sum(kt[i] * r_t[i] for i in range(3))
    yl, sl = ends["l"]
    yu, su = ends["u"]
    action = mh * (sl - su)
    p_l = momentum(yl)
    p_l = [p_l[i] - k2[i] for i in range(3)]
    p_u = momentum(yu)
    pbar = [(p_l[i] + p_u[i]) / 2 for i in range(3)]
    sep = sum(pbar[i] * (yu[i] - yl[i]) for i in range(3))
    return action + laser_sign * (laser["l"] - laser["u"]) + sep


def first_order_by_difference(setup: rot.Setup, mass: float, at, z0: float, scale: float = 1.0, laser_sign=1.0) -> float:
    """[Phi(+scale*mass) - Phi(-scale*mass)] / 2 for the source, radians."""
    plus = run(setup, scale * mass, at, z0, laser_sign)
    minus = run(setup, -scale * mass, at, z0, laser_sign)
    return float((plus - minus) / 2)
