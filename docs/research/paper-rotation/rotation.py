"""The Earth's rotation in the read of AION-10: the first-order phase of a source on the rotating
Earth, term by term. Research note `docs/research/paper-rotation.md`; criteria `CRITERIA.md`.

Frame: the local rotating frame, x east, y north, z up, the origin at the tower's base. One
interferometer is the Mach-Zehnder of Cavendish's `forward.rs` (pulses at 0, T, 2T; the lower arm
unkicked first, the upper arm kicked at 0; n photon momenta a kick). Atoms obey, per unit mass,

    r'' = -g z^ + Gamma r - 2 Omega x r' + eps a_s(r),

Gamma the sum of the Earth's tidal tensor and the centrifugal gradient; the centrifugal field at the
tower's base is inside g. Canonical momentum p = m (r' + Omega x r). The phase of one
interferometer, in the paper's sign (Phi_C = Phi_lower_arm - Phi_upper_arm + p_mean . (r_u - r_l)/hbar,
the laser phase +K.r at an absorbing pulse and -K.r at an emitting one):

    d Phi_C / d eps = A + B + C, with
    A = (m/hbar) int [V_s(r_u) - V_s(r_l)] dt                 the paper's eq. 5 on the arms where
                                                              they are (Coriolis-deflected)
    B = (p1_mean . (r_u - r_l)(2T)) / hbar                    the separation phase: the source's
                                                              kick to the mean momentum times the
                                                              gap the rotation leaves at 2T
    C = (p_l' - p_u)(2T) . (r1_l + r1_u) / (2 hbar)           momentum mismatch at the output port,
                                                              times the source's displacement

(derived in the note, section 3; the laser terms cancel the action's end terms at the pulses,
because the kick is the momentum the laser gives). Everything is first order in the source and
exact in the rotation.

Units: metres, seconds, radians; masses in kilograms; the source is a point mass.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import expm

# Cavendish's constants (crates/cav-core/src/constants.rs)
BIG_G = 6.674_30e-11
HBAR = 6.626_070_15e-34 / (2 * np.pi)
AMU = 1.660_539_068_92e-27
M_ATOM = 86.908_877_5 * AMU
WAVELENGTH = 698e-9
KICKS = 1000.0
GRAVITY = 9.81
EARTH_RADIUS = 6.371e6
OMEGA_EARTH = 7.292_115_9e-5  # rad/s, sidereal
OXFORD = 51.76  # deg N, the paper's latitude

MH = M_ATOM / HBAR  # s/m^2
K_EFF = KICKS * 2 * np.pi / WAVELENGTH  # 1/m
V_KICK = K_EFF / MH  # m/s
T_HALF = 0.73
U0 = 3.86
DELTA_R = 5.0
ZHAT = np.array([0.0, 0.0, 1.0])


def cross_matrix(w: np.ndarray) -> np.ndarray:
    """The matrix [w]x with [w]x v = w x v."""
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], dtype=float)


def rotate(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues: v turned by `angle` (radians, right-handed) about the unit vector `axis`."""
    c, s = np.cos(angle), np.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * (axis @ v) * (1 - c)


@dataclass(frozen=True)
class Setup:
    """The instrument, the Earth and the sequence.

    `rotation` is the scale of Omega (1 = the Earth's, 0 = none); `latitude` is in degrees.
    `laser` is "earth" (the laser fixed to the Earth, vertical) or "inertial" (the laser's axis held
    fixed in inertial space, vertical at the time `laser_ref` after launch).
    `tidal` switches the Earth's gradient and the centrifugal gradient on.
    """

    latitude: float = OXFORD
    rotation: float = 1.0
    laser: str = "earth"
    laser_ref: float = T_HALF
    tidal: bool = False
    centrifugal_gradient: bool = True
    half: float = T_HALF
    launch: float = U0
    separation: float = DELTA_R
    transverse: tuple[float, float] = (0.0, 0.0)  # launch velocity east, north (m/s), both arms
    kick_sign: float = 1.0  # +1 up (the instrument); -1 reverses the kicks (a control)

    @property
    def omega(self) -> np.ndarray:
        lat = np.radians(self.latitude)
        return self.rotation * OMEGA_EARTH * np.array([0.0, np.cos(lat), np.sin(lat)])

    @property
    def gamma(self) -> np.ndarray:
        if not self.tidal:
            return np.zeros((3, 3))
        g = GRAVITY / EARTH_RADIUS * np.diag([-1.0, -1.0, 2.0])
        if self.centrifugal_gradient:
            om = self.omega
            w2 = om @ om
            if w2 > 0:
                u = om / np.sqrt(w2)
                g = g + w2 * (np.eye(3) - np.outer(u, u))
        return g

    def kvec(self, t: float) -> np.ndarray:
        """The laser's effective wave vector at the pulse at flight time t, 1/m."""
        k = self.kick_sign * K_EFF
        w = np.linalg.norm(self.omega)
        if self.laser == "earth" or w == 0:
            return k * ZHAT
        # a vector fixed in inertial space turns at -Omega in the rotating frame
        return k * rotate(ZHAT, self.omega / w, -w * (t - self.laser_ref))

    def generator(self) -> np.ndarray:
        """The 7x7 matrix M of y' = M y for y = (r, v, 1)."""
        m = np.zeros((7, 7))
        m[0:3, 3:6] = np.eye(3)
        m[3:6, 0:3] = self.gamma
        m[3:6, 3:6] = -2 * cross_matrix(self.omega)
        m[5, 6] = -GRAVITY
        return m


@dataclass
class Arm:
    """One arm of one interferometer: segments [0, T] and [T, 2T]."""

    start: np.ndarray  # y(0+) after any kick at 0, (r, v, 1)
    kick_t: np.ndarray  # velocity change at T, m/s (vector)
    y_t: np.ndarray = field(default=None)  # y(T+) after the kick

    def y_at(self, setup: Setup, m: np.ndarray, t: float) -> np.ndarray:
        if t <= setup.half:
            return expm(m * t) @ self.start
        return expm(m * (t - setup.half)) @ self.y_t


def make_arms(setup: Setup, z0: float, m: np.ndarray) -> tuple[Arm, Arm]:
    """(lower, upper) arm of the interferometer launched from height z0."""
    t = setup.half
    k0, kt = setup.kvec(0.0), setup.kvec(t)
    v0 = np.array([setup.transverse[0], setup.transverse[1], setup.launch])
    out = []
    for first_kick, kick_at_t in ((np.zeros(3), kt / MH), (k0 / MH, -kt / MH)):
        y0 = np.concatenate([[0.0, 0.0, z0], v0 + first_kick, [1.0]])
        arm = Arm(y0, kick_at_t)
        yt = expm(m * t) @ y0
        yt[3:6] += kick_at_t
        arm.y_t = yt
        out.append(arm)
    return out[0], out[1]


def point_potential(r: np.ndarray, mass: float, at: np.ndarray) -> np.ndarray:
    """V_s (J/kg) of a point mass at `at` at the points r (n, 3)."""
    return -BIG_G * mass / np.linalg.norm(r - at, axis=-1)


def point_accel(r: np.ndarray, mass: float, at: np.ndarray) -> np.ndarray:
    """a_s (m/s^2) of a point mass at `at` at the points r (n, 3)."""
    d = r - at
    return -BIG_G * mass * d / np.linalg.norm(d, axis=-1)[:, None] ** 3


@dataclass(frozen=True)
class Source:
    """A point mass (or, with `uniform`, a uniform acceleration, for the controls)."""

    mass: float = 0.0
    at: tuple[float, float, float] = (0.0, 0.0, 0.0)
    uniform: tuple[float, float, float] | None = None

    def potential(self, r: np.ndarray) -> np.ndarray:
        if self.uniform is not None:
            return -(r @ np.array(self.uniform))
        return point_potential(r, self.mass, np.array(self.at))

    def accel(self, r: np.ndarray) -> np.ndarray:
        if self.uniform is not None:
            return np.tile(np.array(self.uniform), (len(r), 1))
        return point_accel(r, self.mass, np.array(self.at))


def panels(a: float, b: float, count: int, order: int):
    """Composite Gauss-Legendre nodes and weights on [a, b]."""
    x, w = leggauss(order)
    edges = np.linspace(a, b, count + 1)
    nodes, weights = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        nodes.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo))
        weights.append(0.5 * (hi - lo) * w)
    return np.concatenate(nodes), np.concatenate(weights)


def one_interferometer(setup: Setup, source: Source, z0: float, count: int = 12, order: int = 10) -> dict:
    """The terms A, B, C (radians) of one interferometer launched from height z0, for a source of
    the stated strength (first order in it), and the arms' end gap."""
    m = setup.generator()
    t = setup.half
    lower, upper = make_arms(setup, z0, m)
    a_mat = m[:6, :6]
    out: dict = {}
    int_v = {}
    y1 = {}
    for name, arm in (("l", lower), ("u", upper)):
        # integral of V_s along the arm, and the response (r1, v1) at 2T by variation of constants
        total_v = 0.0
        resp = np.zeros(6)
        for seg, (a, b) in enumerate(((0.0, t), (t, 2 * t))):
            if seg == 1:
                resp = expm(a_mat * t) @ resp
            nodes, weights = panels(a, b, count, order)
            r = np.empty((len(nodes), 3))
            for i, s in enumerate(nodes):
                r[i] = arm.y_at(setup, m, s)[:3]
            total_v += float(weights @ source.potential(r))
            acc = source.accel(r)
            for i, s in enumerate(nodes):
                forcing = np.concatenate([np.zeros(3), acc[i]])
                resp += weights[i] * (expm(a_mat * (b - s)) @ forcing)
        int_v[name] = total_v
        y1[name] = resp
    y_end = {n: a.y_at(setup, m, 2 * t) for n, a in (("l", lower), ("u", upper))}
    om = setup.omega
    k_end = setup.kvec(2 * t)
    p_l = MH * (y_end["l"][3:6] + np.cross(om, y_end["l"][:3])) - k_end  # p/hbar after the emission
    p_u = MH * (y_end["u"][3:6] + np.cross(om, y_end["u"][:3]))
    gap = y_end["u"][:3] - y_end["l"][:3]
    p1 = {n: MH * (y1[n][3:6] + np.cross(om, y1[n][:3])) for n in ("l", "u")}
    p1_mean = 0.5 * (p1["l"] + p1["u"])
    out["A"] = MH * (int_v["u"] - int_v["l"])
    out["B"] = float(p1_mean @ gap)
    out["C"] = float(0.5 * (p_l - p_u) @ (y1["l"][:3] + y1["u"][:3]))
    out["total"] = out["A"] + out["B"] + out["C"]
    out["gap"] = gap
    out["momentum_mismatch"] = p_l - p_u
    return out


def gradiometer(setup: Setup, source: Source, **kw) -> dict:
    """Lower-minus-upper interferometer, term by term, plus each interferometer's."""
    lo = one_interferometer(setup, source, 0.0, **kw)
    hi = one_interferometer(setup, source, setup.separation, **kw)
    res = {"lower_ifo": lo, "upper_ifo": hi}
    for k in ("A", "B", "C", "total"):
        res[k] = lo[k] - hi[k]
    res["gap"] = lo["gap"]
    return res


def no_rotation(setup: Setup) -> Setup:
    return dataclasses.replace(setup, rotation=0.0, tidal=False, laser="earth")


def rotation_effect(setup: Setup, source: Source, **kw) -> dict:
    """The change the rotation makes to the gradiometer's phase: the full first-order phase on the
    rotating Earth minus the paper's eq. 5 on the vertical arms, term by term."""
    base = gradiometer(no_rotation(setup), source, **kw)
    full = gradiometer(setup, source, **kw)
    return {
        "first_order": base["total"],
        "arms_elsewhere": full["A"] - base["A"],
        "separation_B": full["B"],
        "mismatch_C": full["C"],
        "total": full["total"] - base["total"],
        "gap_mm": float(np.linalg.norm(full["gap"]) * 1e3),
        "gap_vec": full["gap"],
        "full": full,
        "base": base,
    }


SCENES = {
    "cube 2.7 t, 2 m east, 1 m below": (2700.0, (2.0, 0.0, -1.0)),
    "cube 2.7 t, 2 m north, 1 m below": (2700.0, (0.0, 2.0, -1.0)),
    "cube 2.7 t, 2 m west, 1 m below": (2700.0, (-2.0, 0.0, -1.0)),
    "cube 1.38 t, 1.5 m east, level": (0.512 * 2700.0, (1.5, 0.0, 0.0)),
    "bunny 540 kg, 1.9 m east, 1 m below": (540.0, (1.9, 0.0, -1.0)),
    "cube 2.7 t, 5 m east, 1 m below": (2700.0, (5.0, 0.0, -1.0)),
}
