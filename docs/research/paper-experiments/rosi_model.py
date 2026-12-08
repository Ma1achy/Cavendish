"""The source masses, atoms and timing of Rosi et al. (Nature 510, 518, 2014; arXiv:1412.7954), as numbers.

Every number says where it comes from: "paper" is the main text or Methods of arXiv:1412.7954,
"Table 1" its uncertainty budget, "assumed" a value the paper does not give (and the note says how much
the answer moves with it, `sensitivity.py`). Frame: metres, z up, the lower atomic cloud's apogee at
z = 0, the vacuum tube's axis at x = y = 0.

    from rosi_model import ROSI, cylinders, read_cf

The read is the flight integral of `paper-flight-phase/flight.py` (Cavendish's forward model, rule for
rule) with the experiment's own interferometer: Rb-87, k_eff = 2 * 2π / 780.241 nm, T = 160 ms, two clouds
`separation` apart launched to the same velocity at the first pulse (they differ in launch time, not in
the pulse sequence), no floor.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper-flight-phase"))
import flight as F  # noqa: E402  (Cavendish's flight integral, validated against `cav run` to 2e-15 rad)

F64 = npt.NDArray[np.float64]

# Rb-87 atomic mass 86.909180520(15) u (Steck, "Rubidium 87 D Line Data", rev. 2.3.4, 2025, physical properties) times
# u = 1.66053906660e-27 kg (CODATA 2018, the set Steck's revision uses).
RB87_MASS = 86.909_180_520 * 1.660_539_066_60e-27
# The Raman lasers sit near the D2 line: Steck, D2 optical properties (vacuum wavelength 780.241209686(13) nm). The paper does not
# state the wavelength (assumed); a 1e-5 relative change moves the answer by less than 1e-5.
WAVELENGTH = 780.241_209_686e-9
F.SR87_MASS = RB87_MASS  # flight.py takes the atom's mass from this module constant


@dataclass(frozen = True)
class Rosi:
    """The experiment (see the module docstring for sources).

    Attributes:
        radius       (float): m, cylinder radius: diameter 99.90 mm (paper).
        height       (float): m, cylinder height 150.11 mm (paper).
        total_mass   (float): kg, "about 516 kg" for 24 cylinders (paper; no closer figure is given).
        n_cylinders  (int):   24, twelve on each of two platforms (paper).
        offsets_c    (tuple): m, the lower and upper platforms' centres above the lower apogee, C: +40, +261 mm (paper).
        offsets_f    (tuple): m, the same, F: -74, +377 mm (paper).
        separation   (float): m, the clouds' vertical separation, 328 mm (paper).
        half         (float): s, T = 160 ms (paper, Methods).
        pi_before    (float): s, the π pulse this long before the apogees, 6 ms (paper: "about 6 ms").
        gravity      (float): m/s^2, assumed 9.80 (Florence; the paper gives none).
        measured     (float): rad, the C - F differential phase 0.547870(63) (paper).
        measured_err (float): rad, its uncertainty.
        g_paper      (float): G of the paper, m^3 kg^-1 s^-2: 6.67191(99)e-11.
        g_codata     (float): CODATA 2018, 6.67430(15)e-11 (Tiesinga et al., RMP 93, 025010 (2021), table XXXI).
        cylinders_share (float): 0.970, the share of the phase made by the cylinders (paper).
        corrections  (float): 137e-6, the sum of the corrections applied to the paper's G (Table 1: air +60,
            density inhomogeneity +91, ellipse fit -13), relative.
        sigma_z, sigma_vz, sigma_h, sigma_vh (float): m, m/s, the clouds' rms sizes (paper, Methods: "spatial
            deviation ~3 mm"; "vertical velocity deviation ~3 mm/s and horizontal ~6 mm/s" after selection; the
            sizes at the interferometer are taken as these, assumed).
    """

    radius: float = 0.049_95
    height: float = 0.150_11
    total_mass: float = 516.0
    n_cylinders: int = 24
    offsets_c: tuple[float, float] = (0.040, 0.261)
    offsets_f: tuple[float, float] = (-0.074, 0.377)
    separation: float = 0.328
    half: float = 0.160
    pi_before: float = 0.006
    gravity: float = 9.80
    measured: float = 0.547_870
    measured_err: float = 63e-6
    g_paper: float = 6.671_91e-11
    g_codata: float = 6.674_30e-11
    cylinders_share: float = 0.970
    corrections: float = 137e-6
    sigma_z: float = 3e-3
    sigma_vz: float = 3e-3
    sigma_h: float = 3e-3
    sigma_vh: float = 6e-3

    @property
    def cylinder_mass(self) -> float:
        """kg: the total over the cylinders (21.5 kg)."""
        return self.total_mass / self.n_cylinders

    @property
    def volume(self) -> float:
        """m^3 of one cylinder."""
        return math.pi * self.radius**2 * self.height

    @property
    def density(self) -> float:
        """kg/m^3: 21.5 kg / the paper's volume = 18,270 (INERMET IT180 is sold as about 18,000, Lamporesi 2008: 'tungsten alloy')."""
        return self.cylinder_mass / self.volume

    @property
    def target(self) -> float:
        """rad: the cylinders-only ideal-model phase the paper implies at its own G (criterion E3)."""
        return self.cylinders_share * self.measured * (1.0 + self.corrections)


ROSI = Rosi()


def instrument(r: Rosi = ROSI, pi_before: float | None = None, gravity: float | None = None) -> F.Instrument:
    """The interferometer: the first pulse at t = 0 with the unkicked arm rising at g (T + t_a)."""
    ta = r.pi_before if pi_before is None else pi_before
    g = r.gravity if gravity is None else gravity
    return F.Instrument(separation = r.separation, half = r.half, launch = g * (r.half + ta), gravity = g,
                        kicks = 2.0, wavelength = WAVELENGTH, floor = False, order = 10, panel = 0.05)


def base_height(r: Rosi = ROSI, pi_before: float | None = None, gravity: float | None = None) -> float:
    """m: height of the lower cloud at the first pulse relative to its apogee (z = 0)."""
    ta = r.pi_before if pi_before is None else pi_before
    g = r.gravity if gravity is None else gravity
    return -0.5 * g * (r.half + ta) ** 2


def cylinders(config: str, r: Rosi = ROSI, radial: float = 0.0, lift: float = 0.0) -> F64:
    """[24, 3] m: the cylinders' centres in configuration `config` ("C" or "F").

    Two platforms of 12: six on a circle of radius 2R and six on one of radius 2 sqrt(3) R in the gaps
    (hexagonal close packing about the tube; the cylinders touch their neighbours). `radial` moves every
    centre outwards, `lift` moves every centre up (both m).
    """
    lo, up = r.offsets_c if config == "C" else r.offsets_f
    out = []
    for z in (lo, up):
        for k in range(6):
            for ring, phase in ((2.0, 0.0), (2.0 * math.sqrt(3.0), 30.0)):
                a = math.radians(phase + 60.0 * k)
                rad = ring * r.radius + radial
                out.append((rad * math.cos(a), rad * math.sin(a), z + lift))
    return np.array(out)


class DiscRule:
    """Polar Gauss-Legendre (radius, weight r) x trapezoid (angle) rule on the unit disc; exact for
    smooth integrands, so it integrates the finite rod's potential over a cylinder's section."""

    def __init__(self, n_r: int = 20, n_a: int = 40) -> None:
        x, w = np.polynomial.legendre.leggauss(n_r)
        rr = 0.5 * (x + 1.0)
        a = 2.0 * np.pi * np.arange(n_a) / n_a
        self.r = np.repeat(rr, n_a)
        self.cos = np.tile(np.cos(a), n_r)
        self.sin = np.tile(np.sin(a), n_r)
        self.w = np.repeat(0.5 * w * rr, n_a) * (2.0 * np.pi / n_a)  # sums to the disc's area / R^2 = π


def cylinder_potential(centres: F64, radius: float, height: float, rho: float,
                       rule: DiscRule | None = None) -> F.Potential:
    """V/G (kg/m, negative) of uniform upright cylinders: the section's integral of the finite rod's potential
    asinh((z2 - z)/s) - asinh((z1 - z)/s) (closed form), s the horizontal distance to the rod."""
    rule = rule or DiscRule()

    def potential(pts: F64, times: F64) -> F64:
        total = np.zeros(len(pts))
        for c in centres:
            dx = pts[:, 0:1] - (c[0] + radius * rule.r * rule.cos)[None, :]
            dy = pts[:, 1:2] - (c[1] + radius * rule.r * rule.sin)[None, :]
            s = np.hypot(dx, dy)
            z1 = (c[2] - 0.5 * height) - pts[:, 2:3]
            z2 = (c[2] + 0.5 * height) - pts[:, 2:3]
            rod = np.arcsinh(z2 / s) - np.arcsinh(z1 / s)
            total -= rho * radius**2 * (rod * rule.w[None, :]).sum(axis = 1)
        return total
    return potential


def read(potential: F.Potential, ins: F.Instrument, base: F64, drift: tuple[float, float] = (0.0, 0.0),
         dv: float = 0.0) -> float:
    """Phase (rad, G = `F.BIG_G`) of one atom on the unperturbed arms: launched from `base` [3] m (the
    lower cloud's position at the first pulse), with extra horizontal velocity `drift` and extra vertical
    launch velocity `dv` (m/s). Static source."""
    tau, w, z_lo, z_up = F.nodes(replace(ins, launch = ins.launch + dv))
    n = len(tau)
    heights = np.concatenate([z_up, z_lo, ins.separation + z_up, ins.separation + z_lo])
    pts = np.repeat(np.asarray(base, dtype = float)[None, :], 4 * n, axis = 0)
    pts[:, 2] += heights
    t4 = np.tile(tau, 4)
    pts[:, 0] += drift[0] * t4
    pts[:, 1] += drift[1] * t4
    v = potential(pts, t4).reshape(4, n)
    return ins.scale * float(np.sum(w * ((v[0] - v[1]) - (v[2] - v[3]))))


def cloud_mean(potential: F.Potential, ins: F.Instrument, base: F64, sig: tuple[float, float, float, float],
               point: float | None = None) -> float:
    """The phase averaged over a Gaussian cloud: 3-point Gauss-Hermite along each of the six coordinates in
    turn (exact for the 2nd-order Taylor terms and, being 3-point, to the 5th order of each one alone; cross
    terms of the independent coordinates are 4th order). `sig` = (σ_z, σ_vz, σ_horizontal, σ_vh) in m, m/s."""
    sz, svz, sh, svh = sig
    p0 = read(potential, ins, base) if point is None else point
    h = math.sqrt(3.0)
    extra = 0.0
    for d in (sz,):
        for s in (+1, -1):
            extra += (read(potential, ins, base + [0, 0, s * h * d]) - p0) / 6.0
    for s in (+1, -1):
        extra += (read(potential, ins, base, dv = s * h * svz) - p0) / 6.0
    for axis in (0, 1):
        for s in (+1, -1):
            off = np.zeros(3)
            off[axis] = s * h * sh
            extra += (read(potential, ins, base + off) - p0) / 6.0
            drift = [0.0, 0.0]
            drift[axis] = s * h * svh
            extra += (read(potential, ins, base, drift = (drift[0], drift[1])) - p0) / 6.0
    return p0 + extra


def read_cf(r: Rosi = ROSI, g_big: float | None = None, cloud: bool = False, radial: float = 0.0, lift: float = 0.0,
            pi_before: float | None = None, gravity: float | None = None, rho: float | None = None,
            atoms_lift: float = 0.0, atoms_x: float = 0.0, sig: tuple[float, float, float, float] | None = None,
            rule: DiscRule | None = None) -> tuple[float, float]:
    """(Φ_C, Φ_F) rad of the cylinders alone at G = `g_big` (default the paper's): ideal, point atoms
    (`cloud` False) or the Gaussian cloud average (True)."""
    ins = instrument(r, pi_before, gravity)
    base = np.array([atoms_x, 0.0, base_height(r, pi_before, gravity) + atoms_lift])
    s = sig or (r.sigma_z, r.sigma_vz, r.sigma_h, r.sigma_vh)
    scale = (g_big if g_big is not None else r.g_paper) / F.BIG_G
    out = []
    for cfg in ("C", "F"):
        pot = cylinder_potential(cylinders(cfg, r, radial, lift), r.radius, r.height,
                                 r.density if rho is None else rho, rule)
        out.append(scale * (cloud_mean(pot, ins, base, s) if cloud else read(pot, ins, base)))
    return out[0], out[1]
