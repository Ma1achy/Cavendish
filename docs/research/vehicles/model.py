"""A vehicle as a sum of parts, and the gradiometer's reading of it (quasi-static, in radians).

Used by `docs/research/vehicles.md`. Needs numpy only. Frames and units: metres, kilograms, seconds,
radians. Vehicle frame: x forward, y left, z up, origin on the road under the FRONT axle's centre
line, on the car's mid-line; the rear axle is at x = -wheelbase.

A part is a uniform cuboid (`Box`) or a uniform wheel, a solid cylinder about a y-axis line (`Wheel`).
Each is sampled by points of equal mass (a box by the 2-point Gauss rule on each axis, so its mass, centre and
second moments are exact; a wheel by equal-area rings), and `exact_properties` uses the parts' own tensors.

`reading` is the QUASI-STATIC estimate  dphi = k_eff T^2 (g_z(upper IFO) - g_z(lower IFO))  (87Sr, 698 nm, n = 1000 kicks,
T = 0.73 s, IFO separation 5 m; for a point mass it is Carlton and McCabe's Eq. 13). It is NOT the engine's read: the arms separate
by metres during the 1.46 s flight, so in the near field the two differ by tens of per cent (the note's section 5 shows the ratio).
It is kept only for that comparison; every size in the note comes from the engine (`engine.py`, `engine_probe.rs`, `engine_sizes.py`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 6.674_30e-11
G0 = 9.806_65
K_EFF = 1000 * 2 * math.pi / 698.0e-9
T_HALF = 0.73
IFO_SEP = 5.0
C_PHASE = K_EFF * T_HALF**2  # rad per (m/s^2) of g_z difference between the interferometers


@dataclass(frozen=True)
class Box:
    """A uniform cuboid: mass kg, centre (x, y, z) m, full sizes (lx, ly, lz) m."""

    name: str
    mass: float
    centre: tuple[float, float, float]
    size: tuple[float, float, float]
    group: str = "body"  # 'sprung' parts roll and pitch with the body; 'unsprung' follow the road

    def own_tensor(self) -> np.ndarray:
        """Exact inertia tensor about the part's own centre, axes as the vehicle's."""
        lx, ly, lz = self.size
        return self.mass / 12.0 * np.diag([ly**2 + lz**2, lx**2 + lz**2, lx**2 + ly**2])

    def sample(self, n: int = 2) -> tuple[np.ndarray, np.ndarray]:
        """`n` points per axis (n = 2: the 2-point Gauss rule, 8 points, exact in mass, centre, second and third moments; n = 4: each
        axis split in two, 64 points)."""
        k = max(1, n // 2)
        sub = (np.arange(k) + 0.5) / k - 0.5
        u = (sub[:, None] + np.array([-0.5, 0.5])[None, :] / math.sqrt(3.0) / k).ravel()
        gx, gy, gz = np.meshgrid(u, u, u, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1) * np.array(self.size)
        pts = pts + np.array(self.centre)
        return pts, np.full(len(pts), self.mass / len(pts))


@dataclass(frozen=True)
class Wheel:
    """A uniform solid wheel: mass kg, centre m, radius m, width m (axle along y)."""

    name: str
    mass: float
    centre: tuple[float, float, float]
    radius: float
    width: float
    group: str = "unsprung"

    def own_tensor(self) -> np.ndarray:
        """Exact inertia tensor about the wheel's centre: spin axis y."""
        r, w, m = self.radius, self.width, self.mass
        side = m * (3 * r**2 + w**2) / 12.0
        return np.diag([side, 0.5 * m * r**2, side])

    def sample(self, n: int = 2, spin: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Three equal-area rings, 12 angles and 2 Gauss points across the width (times n/2 each for n > 2); `spin` turns the points about y."""
        k = max(1, n // 2)
        nr, na = 3 * k, 12 * k
        r = self.radius * np.sqrt((np.arange(nr) + 0.5) / nr)  # equal-area annuli
        a = (np.arange(na) + 0.5) / na * 2 * math.pi + spin
        y = np.array([-0.5, 0.5]) * self.width / math.sqrt(3.0) if k == 1 else ((np.arange(2 * k) + 0.5) / (2 * k) - 0.5) * self.width
        rr, aa, yy = np.meshgrid(r, a, y, indexing="ij")
        pts = np.stack([rr * np.cos(aa), yy, rr * np.sin(aa)], axis=-1).reshape(-1, 3)
        pts = pts + np.array(self.centre)
        return pts, np.full(len(pts), self.mass / len(pts))


def assemble(parts: list, n: int = 2) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """All sample points, masses and each point's group, from a list of parts."""
    p, m, grp = [], [], []
    for part in parts:
        q, w = part.sample(n)
        p.append(q)
        m.append(w)
        grp += [part.group] * len(w)
    return np.concatenate(p), np.concatenate(m), grp


def properties(p: np.ndarray, m: np.ndarray) -> dict:
    """Mass, centre and the inertia tensor about the centre, kg m^2, in the frame of `p`."""
    mass = m.sum()
    c = (p * m[:, None]).sum(axis=0) / mass
    d = p - c
    r2 = (d**2).sum(axis=1)
    tensor = (m[:, None, None] * (r2[:, None, None] * np.eye(3) - d[:, :, None] * d[:, None, :])).sum(axis=0)
    return {"mass": mass, "centre": c, "tensor": tensor, "ixx": tensor[0, 0], "iyy": tensor[1, 1], "izz": tensor[2, 2]}


def exact_properties(parts: list) -> dict:
    """Mass, centre and inertia about the centre from the parts' own exact tensors and the parallel-axis rule."""
    mass = sum(q.mass for q in parts)
    c = sum(q.mass * np.array(q.centre) for q in parts) / mass
    tensor = np.zeros((3, 3))
    for q in parts:
        d = np.array(q.centre) - c
        tensor += q.own_tensor() + q.mass * (d @ d * np.eye(3) - np.outer(d, d))
    return {"mass": mass, "centre": c, "tensor": tensor, "ixx": tensor[0, 0], "iyy": tensor[1, 1], "izz": tensor[2, 2]}


def rotate_z(p: np.ndarray, heading: float) -> np.ndarray:
    c, s = math.cos(heading), math.sin(heading)
    return p @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def tilt(p: np.ndarray, axis: str, angle: float, pivot: np.ndarray) -> np.ndarray:
    """Turn points about a horizontal axis through `pivot`: 'roll' about x, 'pitch' about y (nose down +)."""
    c, s = math.cos(angle), math.sin(angle)
    d = p - pivot
    if axis == "roll":  # about x: y -> y c - z s, z -> y s + z c
        r = np.array([[1, 0, 0], [0, c, s], [0, -s, c]], dtype=float)
    else:  # about y, nose down: x forward goes to lower z
        r = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)
    return d @ r + pivot


def reading(p: np.ndarray, m: np.ndarray, tower: tuple[float, float] = (0.0, 0.0), ifo_mid: float = 12.0) -> float:
    """Quasi-static phase in rad: k_eff T^2 (g_z at the upper IFO minus g_z at the lower IFO).

    Points `p` are in the world frame with z up from the road; the tower is at (x, y) and its two
    interferometers are at ifo_mid +- IFO_SEP / 2 above the road.
    """
    out = 0.0
    for z in (ifo_mid + IFO_SEP / 2, ifo_mid - IFO_SEP / 2):
        d = p - np.array([tower[0], tower[1], z])
        r3 = (d**2).sum(axis=1) ** 1.5
        gz = (G * m * d[:, 2] / r3).sum()  # towards the mass: +z when the mass is above
        out += gz if z > ifo_mid else -gz
    return C_PHASE * out


def place(p: np.ndarray, x: float, y: float, heading: float = 0.0, about: np.ndarray | None = None) -> np.ndarray:
    """Heading about the vertical through `about` (default the origin), then shift to (x, y)."""
    about = np.zeros(3) if about is None else about
    q = rotate_z(p - about, heading) + about
    return q + np.array([x, y, 0.0])


def point(mass: float, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return at[None, :], np.array([mass])
