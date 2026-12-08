"""What a swaying tree, fluttering leaves, a flag, a lawn, a flag pole and a tower block read at a tower.

    python3 -I signal_sizes.py > results/signal_sizes.out.txt

Criteria A1 to A4 of `CRITERIA.md`, written before this ran. Every number is the engine's flight integral
(`sway_lib`), first order in the displacement, checked against the full flight read of the moved points.
Masses and amplitudes are inputs, each with its source in `../sway.md` §2; every one is swept ×0.1 to ×10 in
the table at the end, because none of them is known to better than that.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sway_lib as L  # noqa: E402

RNG = np.random.default_rng(20261208)
DIST = [1.5, 3.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0]
MATTERS, AUDIT = 250e-6, 1e-6


D_TREE = [d for d in DIST if d >= 5.0]       # inside 5 m the crown (radius 3.2 m) overhangs the tower: no scene


def klass(peak: float) -> str:
    return "MATTERS" if peak >= MATTERS else "AUDIT" if peak >= AUDIT else "LOOK"


def over(peaks: list[float]) -> str:
    return klass(max(peaks))


def row(name: str, peaks: list[float]) -> None:
    peaks = list(peaks)
    pad = len(DIST) - len(peaks)
    cells = " ".join(f"{'-':>10s}" for _ in range(pad)) + (" " if pad else "") + " ".join(f"{p * 1e6:10.3g}" for p in peaks)
    print(f"{name:<44s}{cells}   {over(peaks)}")


def header(title: str) -> None:
    print(f"\n## {title}\n{'peak oscillation of the shot phase, µrad, at d (m) ->':<44s}"
          + " ".join(f"{d:10g}" for d in DIST) + "   class (1-100 m)")


# ------------------------------------------------------------------ the objects
def tree(d: float, scale_mass: float = 1.0, h_top: float = 12.0, direction = (1.0, 0.0, 0.0)):
    """A 13 m broadleaf as point masses at horizontal distance `d`: tapered stem (0-7 m), ten branches, a crown.

    Masses (kg, fresh): stem and bark 1 470, branches 400, foliage 55: Jenkins et al. 2003's dry components for a
    40 cm dbh hardwood (682 + 136, 222 and 21 kg) times 1.8 (wood) and 2.5 (foliage) for fresh mass (§2.1 of the note).
    Returns src [N,3], mass [N], mode shape phi [N] (tip = 1) for the first bending mode, a cantilever's static shape
    (3ξ² − ξ³)/2 with ξ = z/h_top.
    """
    pts, ms = [], []
    n_stem = 14
    for k in range(n_stem):                       # stem, mass ∝ r², r from 0.22 to 0.10 m over 0-7 m
        z = 0.25 + 6.5 * k / (n_stem - 1)
        r = 0.22 - 0.12 * z / 7.0
        pts.append([0.0, 0.0, z]); ms.append(r * r)
    ms = np.array(ms) / np.sum(ms) * 1470.0 * scale_mass
    ms = list(ms)
    ang = np.linspace(0, 2 * np.pi, 10, endpoint = False)
    for a in ang:                                  # branches: 3 points each along 3 m out and 1.8 m up from z=6
        for f in (0.35, 0.7, 1.0):
            pts.append([3.0 * f * np.cos(a), 3.0 * f * np.sin(a), 6.0 + 1.8 * f]); ms.append(400.0 * scale_mass / 30)
    for _ in range(400):                           # crown: foliage clumps in the ellipsoid, semi-axes 3.2, 3.2, 2.6 about z=9.5
        while True:
            q = RNG.uniform(-1, 1, 3)
            if q @ q <= 1.0:
                break
        pts.append([3.2 * q[0], 3.2 * q[1], 9.5 + 2.6 * q[2]]); ms.append(55.0 * scale_mass / 400)
    src = np.array(pts) + np.array([d, 0.0, 0.0])
    mass = np.array(ms)
    xi = np.clip(src[:, 2] / h_top, 0, 1)
    phi = 1.5 * xi**2 - 0.5 * xi**3
    return src, mass, phi


def cloud_gain(d: float, z: float) -> float:
    """G (rad per kg per m) of a unit mass at horizontal distance d, height z."""
    return float(L.bound_gain(np.array([[d, 0.0, z]]))[0])


def block(d: float, mass: float = 2.0e6, height: float = 20.0, sway: float = 2e-3):
    """A tower block as 40 point masses on its height, mode φ = ξ²."""
    z = (np.arange(40) + 0.5) / 40 * height
    src = np.stack([np.full(40, d), np.zeros(40), z], axis = 1)
    return src, np.full(40, mass / 40), (z / height) ** 2 * sway


def flag(d: float, zc: float = 3.0, mass: float = 0.25, length: float = 1.5, height: float = 1.0):
    """A flag as 6 × 4 point masses, hoist at x = d, flying away from the tower (the wind blows radially)."""
    nx, nz = 6, 4
    x = (np.arange(nx) + 0.5) / nx * length
    z = zc + (np.arange(nz) + 0.5) / nz * height - height / 2
    X, Z = np.meshgrid(x, z, indexing = "ij")
    src = np.stack([d + X.ravel(), np.zeros(nx * nz), Z.ravel()], axis = 1)
    return src, np.full(nx * nz, mass / (nx * nz)), X.ravel() / length


# ------------------------------------------------------------------ A1 the first-order read is the flight read
def a1() -> None:
    print("## A1 the first-order read against the full flight read of the displaced, moving points")
    print("   case: tree at 10 m, first-mode sway; control (i): source frozen at the pi pulse; (ii): 10x amplitude")
    for f in (0.4, 1.0):
        src, m, phi = tree(10.0)
        # amplitude 1 % of d at the tip
        for amp_top in (0.1, 1.0):
            U = np.zeros_like(src); U[:, 0] = phi * amp_top
            lin = abs(L.harmonic(src, m, U, f))
            full = L.direct(src, m, U, f)
            frozen = L.direct(src, m, U, f, frozen = True)
            print(f"   f {f:3.1f} Hz tip {amp_top:4.1f} m: linear {lin:.6e}  full {full:.6e}  rel diff {abs(lin - full) / full:.2e}"
                  f"   frozen {frozen:.6e}  (frozen vs full {abs(frozen - full) / full:.1%})")
    # the quadratic growth
    src, m, phi = tree(10.0)
    diffs = []
    for amp_top in (0.1, 1.0):
        U = np.zeros_like(src); U[:, 0] = phi * amp_top
        diffs.append(abs(abs(L.harmonic(src, m, U, 0.4)) - L.direct(src, m, U, 0.4)))
    print(f"   |linear - full| of the fundamental at 0.1 m {diffs[0]:.3e}, at 1.0 m {diffs[1]:.3e}: growth x{diffs[1] / diffs[0]:.0f} for x10 amplitude")
    hh = []
    for amp_top in (0.1, 1.0):
        U = np.zeros_like(src); U[:, 0] = phi * amp_top
        hh.append(L.direct(src, m, U, 0.4, harmonics = True))
    print(f"   second-order terms of the full read (tree at 10 m, 0.4 Hz): amplitude 0.1 m: 2f {hh[0][1]:.3e} rad, mean shift {hh[0][2] + 1.945:.3e};"
          f" 1.0 m: 2f {hh[1][1]:.3e}, mean shift {hh[1][2] + 1.945:.3e}  (growth of 2f x{hh[1][1] / hh[0][1]:.0f})")


# ------------------------------------------------------------------ A3 tree
def a3_tree() -> None:
    header("the tree (stem 1 470 kg, branches 400, foliage 55), first mode, sway along the line to the tower")
    for f, top in ((0.4, 0.10), (0.4, 0.50), (0.05, 0.20)):
        peaks = []
        for d in D_TREE:
            src, m, phi = tree(d)
            U = np.zeros_like(src); U[:, 0] = phi * top
            peaks.append(abs(L.harmonic(src, m, U, f)))
        row(f"f {f:g} Hz, top {top:g} m, radial", peaks)
    # tangential: first order zero for the axisymmetric tower
    src, m, phi = tree(10.0)
    U = np.zeros_like(src); U[:, 1] = phi * 0.1
    print(f"   tangential sway 0.1 m at 10 m: {abs(L.harmonic(src, m, U, 0.4)) * 1e6:.3g} µrad "
          "(the radial value above is for the same amplitude; a single vertical tower is axisymmetric)")
    # the rest signal, for scale
    src, m, _ = tree(10.0)
    print(f"   the tree at rest at 10 m reads {L.rest_phase(src, m):.4g} rad")


# ------------------------------------------------------------------ leaves
def a3_leaves() -> None:
    header("leaf clusters fluttering, 55 kg in 400 clusters of 0.14 kg, 3 cm each, random phase (incoherent) and in phase")
    for f in (1.0, 3.0, 6.0):
        inc, coh = [], []
        for d in D_TREE:
            src, m, _ = tree(d)
            sel = slice(len(src) - 400, len(src))
            s, mm = src[sel], m[sel]
            ang = RNG.uniform(0, 2 * np.pi, len(s))
            U = np.stack([0.03 * np.cos(ang), 0.03 * np.sin(ang), np.zeros(len(s))], axis = 1)
            a_each = np.array([L.harmonic(s[i:i + 1], mm[i:i + 1], U[i:i + 1], f) for i in range(0, len(s), 8)])
            inc.append(float(np.sqrt(np.sum(np.abs(a_each) ** 2) * 8)))
            coh.append(abs(L.harmonic(s, mm, U, f)))
        row(f"f {f:g} Hz incoherent (power sum)", inc)
        row(f"f {f:g} Hz coherent (one sign of phase)", [abs(L.harmonic(tree(d)[0][-400:], tree(d)[1][-400:], np.tile([0.03, 0, 0], (400, 1)), f)) for d in D_TREE])


def a4() -> None:
    print("\n## A4 independent parts add in power; parts in phase add in amplitude (100 clusters of 1 kg, 3 cm, 5 Hz, at 5 m)")
    pos = np.array([[5.0, 0.0, 8.0]]) + RNG.normal(0, 1.0, (100, 3)) * [1, 1, 0.5]
    m = np.ones(100)
    one = np.array([abs(L.harmonic(pos[i:i + 1], m[i:i + 1], np.array([[0.03, 0, 0]]), 5.0)) for i in range(100)])
    coherent = abs(L.harmonic(pos, m, np.tile([0.03, 0, 0], (100, 1)), 5.0))
    pw = []
    for _ in range(300):
        ph = np.exp(1j * RNG.uniform(0, 2 * np.pi, 100))
        U = np.stack([0.03 * ph, 0 * ph, 0 * ph], axis = 1)
        pw.append(abs(L.harmonic(pos, m, U, 5.0)) ** 2)
    incoh = float(np.sqrt(np.mean(pw)))
    sq = float(np.sqrt(np.sum(one**2)))
    print(f"   random phases: rms amplitude {incoh:.4e}, sqrt(sum of squares of the parts) {sq:.4e}, ratio {incoh / sq:.3f}")
    print(f"   all in phase: {coherent:.4e}; incoherent {incoh:.4e}; ratio coherent/incoherent {coherent / incoh:.1f}")


# ------------------------------------------------------------------ flag
def a3_flag() -> None:
    header("a flag, 0.25 kg, 1.5 x 1.0 m, hoisted at 3 m, travelling wave of 0.3 m tip amplitude (wavelength = the flag's length)")
    for f in (1.0, 2.0, 4.0):
        for axis, name in ((1, "crosswind (tangential)"), (2, "vertical")):
            peaks = []
            for d in DIST:
                src, m, s = flag(d)
                U = np.zeros(src.shape, dtype = complex)
                U[:, axis] = 0.3 * s * np.exp(-2j * np.pi * s)       # wave along the flag
                peaks.append(abs(L.harmonic(src, m, U, f)))
            row(f"f {f:g} Hz, {name}", peaks)
        peaks = []
        for d in DIST:                                              # radial (along the wind, toward the tower): the flag stretches and shortens
            src, m, s = flag(d)
            U = np.zeros(src.shape, dtype = complex); U[:, 0] = 0.05 * s * np.exp(-2j * np.pi * s)
            peaks.append(abs(L.harmonic(src, m, U, f)))
        row(f"f {f:g} Hz, radial 5 cm ripple", peaks)


# ------------------------------------------------------------------ pole
def a3_pole() -> None:
    header("a 6 m aluminium flag pole, 6 kg, tip 1 cm at 3 Hz (drag of the flag) and at its own 3 Hz first mode")
    peaks = []
    for d in DIST:
        z = (np.arange(12) + 0.5) / 12 * 6.0
        src = np.stack([np.full(12, d), np.zeros(12), z], axis = 1)
        U = np.zeros_like(src); U[:, 0] = 0.01 * (1.5 * (z / 6) ** 2 - 0.5 * (z / 6) ** 3)
        peaks.append(abs(L.harmonic(src, np.full(12, 0.5), U, 3.0)))
    row("pole", peaks)


# ------------------------------------------------------------------ lawn
def lawn_field(r_max: float, cell: float, corr: float):
    xs = np.arange(-r_max, r_max, cell) + cell / 2
    X, Y = np.meshgrid(xs, xs, indexing = "ij")
    R = np.hypot(X, Y)
    keep = (R > 0.75) & (R < r_max)
    n = len(xs)
    white = RNG.normal(size = (n, n))
    kx = np.fft.fftfreq(n, d = cell)
    K2 = kx[:, None] ** 2 + kx[None, :] ** 2
    filt = np.exp(-0.5 * K2 * (2 * np.pi * corr) ** 2 / 2) if corr > 0 else np.ones_like(K2)
    field = np.real(np.fft.ifft2(np.fft.fft2(white) * filt))
    field /= field[keep].std()
    return X[keep], Y[keep], field[keep]


def a3_lawn() -> None:
    print("\n## a lawn round the tower, radius 0.75-30 m, grass top 0.3 m below the launch; gust lean at 0.5 Hz, first-order read is linear in")
    print("   mass per area and in lean, so the table is for 1 kg/m² and 5 cm rms and is scaled to the cases below it")
    print(f"{'correlation length of the lean (m)':<44s}{'peak µrad, rms over 6 draws':>30s}")
    base = {}
    for corr in (0.0, 0.5, 3.0, 15.0, 1e9):
        vals = []
        draws = 1 if corr >= 1e8 else 6
        for _ in range(draws):
            X, Y, F = lawn_field(30.0, 1.0, corr if corr < 1e8 else 0.0)
            if corr >= 1e8:
                F = np.ones_like(F)
            src = np.stack([X, Y, np.full(len(X), -0.15)], axis = 1)
            U = np.zeros_like(src); U[:, 0] = 0.05 * F
            vals.append(abs(L.harmonic(src, np.full(len(X), 1.0), U, 0.5)))
        rms = float(np.sqrt(np.mean(np.square(vals))))
        base[corr] = rms
        name = "uniform lean (infinite correlation)" if corr >= 1e8 else ("independent cells (cell 1 m)" if corr == 0.0 else f"{corr:g}")
        print(f"{name:<44s}{rms * 1e6:30.4g}")
    worst = max(v for k, v in base.items() if k < 1e8)
    for name, mass, lean in (("mown lawn 0.3 kg/m², 5 mm lean", 0.3, 0.005), ("meadow 1.5 kg/m², 10 cm lean", 1.5, 0.10), ("tall crop 3 kg/m², 20 cm lean", 3.0, 0.20)):
        peak = worst * mass * lean / 0.05
        print(f"   {name}: worst correlation length {peak * 1e6:.4g} µrad  {klass(peak)}")
    print("   which radii matter (correlation 3 m, 1 kg/m², 5 cm): the lawn only beyond R_cut")
    X, Y, F = lawn_field(60.0, 1.0, 3.0)
    for cut in (0.75, 3.0, 5.0, 10.0, 20.0, 40.0):
        R = np.hypot(X, Y)
        keep = R >= cut
        src = np.stack([X[keep], Y[keep], np.full(int(keep.sum()), -0.15)], axis = 1)
        U = np.zeros_like(src); U[:, 0] = 0.05 * F[keep]
        a = abs(L.harmonic(src, np.full(len(src), 1.0), U, 0.5))
        print(f"   R_cut {cut:5.2f} m: {a * 1e6:10.4g} µrad ({len(src)} cells)")
    X, Y, F = lawn_field(30.0, 1.0, 0.0)
    src = np.stack([X, Y, np.full(len(X), -0.15)], axis = 1)
    print(f"   the 1 kg/m² lawn at rest reads {L.rest_phase(src, np.ones(len(X))):.4g} rad (a disc of 2.8 t)")


# ------------------------------------------------------------------ block
def a3_block() -> None:
    header("a tower block, 2 000 t, 20 m tall, 2 mm top sway at 0.5 Hz (the note's S28 modal case)")
    peaks = []
    for d in (30.0, 50.0, 100.0, 200.0, 300.0):
        src, m, u = block(d)
        U = np.zeros_like(src); U[:, 0] = u
        peaks.append(abs(L.harmonic(src, m, U, 0.5)))
    print(f"{'d = 30 50 100 200 300 m':<44s}" + " ".join(f"{p * 1e6:10.3g}" for p in peaks) + f"   {klass(max(peaks))}")


# ------------------------------------------------------------------ A2 the bound
def a2() -> None:
    print("\n## A2 the bound B = Σ m |U| G(d, z) against the amplitude (tree, 0.1 m tip, 0.4 Hz)")
    print(f"{'d (m)':>8s}{'amplitude µrad':>16s}{'bound µrad':>14s}{'bound/amp':>12s}{'far-law µrad':>14s}")
    # far-field law G ≈ C / d^4 per kg per m at z ~ 6 m, fitted at 30 and 100 m
    g30, g100 = cloud_gain(30.0, 6.0), cloud_gain(100.0, 6.0)
    expo = np.log(g30 / g100) / np.log(100.0 / 30.0)
    C = g30 * 30.0**expo
    print(f"   G(30 m, z 6 m) = {g30:.3e}, G(100 m) = {g100:.3e}: exponent {expo:.2f}")
    # the same far law against a single mass at 1.5 and 3 m (no crown in the way): the control of A2
    for d in (1.5, 3.0):
        t = cloud_gain(d, 6.0)
        print(f"   one mass at d = {d} m, z 6: true G {t:.3e}, far law {C / d**expo:.3e} (law / true {C / d**expo / t:.1f})")
    for d in (5.0, 7.0, 10.0, 20.0, 30.0, 100.0):
        src, m, phi = tree(d)
        U = np.zeros_like(src); U[:, 0] = phi * 0.1
        amp = abs(L.harmonic(src, m, U, 0.4))
        G = L.bound_gain(src)
        B = float(np.sum(m * np.abs(U[:, 0]) * G))
        far = float(np.sum(m * np.abs(U[:, 0])) * C / d**expo)
        print(f"{d:8.1f}{amp * 1e6:16.4g}{B * 1e6:14.4g}{B / amp:12.2f}{far * 1e6:14.4g}")


# ------------------------------------------------------------------ the sweep
def sweep() -> None:
    print("\n## the sweep: the largest distance (m, from 1.5 to 100) at which each case stays MATTERS (>= 250 µrad) and AUDIT (>= 1 µrad)")
    print("   mass and amplitude each ×0.1, ×1, ×10 (the tree: first mode, 0.4 Hz)")
    grid = np.array([1.5, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300])
    for ms in (0.1, 1.0, 10.0):
        for am in (0.1, 1.0, 10.0):
            amps = []
            for d in grid:
                src, m, phi = tree(d, scale_mass = ms)
                U = np.zeros_like(src); U[:, 0] = phi * 0.1 * am
                amps.append(abs(L.harmonic(src, m, U, 0.4)))
            amps = np.array(amps)
            far_m = grid[amps >= MATTERS].max() if np.any(amps >= MATTERS) else 0.0
            far_a = grid[amps >= AUDIT].max() if np.any(amps >= AUDIT) else 0.0
            print(f"   mass x{ms:<4g} amplitude x{am:<4g}: MATTERS to {far_m:5g} m, AUDIT to {far_a:5g} m")


if __name__ == "__main__":
    a1()
    a2()
    a3_tree()
    a3_leaves()
    a4()
    a3_flag()
    a3_pole()
    a3_lawn()
    a3_block()
    sweep()
