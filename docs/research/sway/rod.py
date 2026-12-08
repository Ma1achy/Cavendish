"""One line element for yarn, string, rope, cable, rod and beam: stretch EA, bend EI, weight ρA g, planar.

    python3 -I rod.py > results/rod.out.txt

Criteria E1 to E4 and G1 to G7 of `CRITERIA.md`. A chain of N segments with nodes x_j; energy
`Σ ½ EA (|e|/ℓ₀ − 1)² ℓ₀ + Σ ½ EI φ_j² / ℓ̄_j + Σ m_j g y_j` (φ the turning angle at a node, ℓ̄ the mean of the two
segment lengths: a discrete elastic rod's bend term, Bergou et al. 2008 §4.1.1, planar so no twist). Statics by
Newton's method on the energy; modes by the Hessian at the equilibrium (so a tension's stiffening and gravity's
softening are in it); time stepping linear (Newmark, trapezoidal). No position-based solver is used (see the note's §8, patents).
The exact rod potential is `U = −λ ln((r₁+r₂+ℓ)/(r₁+r₂−ℓ))` per unit G (Werner & Scheeres 1997 eq. 7;
`crates/cav-core/src/analytic/rod.rs`).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sway_lib as L  # noqa: E402

G = 9.81


class Rod:
    def __init__(self, n: int, length: float, ea: float, ei: float, mu: float, fixed: dict[int, tuple[float, float]]):
        self.n, self.l0, self.ea, self.ei = n, length / n, ea, ei
        self.mu = mu
        self.m = np.full(n + 1, mu * self.l0); self.m[0] *= 0.5; self.m[-1] *= 0.5
        self.fixed = fixed                       # node -> (x, y) held
        self.free = np.array([2 * j + c for j in range(n + 1) for c in (0, 1) if not (j in fixed)])

    def energy_grad(self, x: np.ndarray, gravity: bool = True):
        p = x.reshape(-1, 2)
        e_seg = p[1:] - p[:-1]
        ln = np.linalg.norm(e_seg, axis = 1)
        eps = ln / self.l0 - 1.0
        g = np.zeros_like(p)
        energy = 0.5 * self.ea * np.sum(eps**2) * self.l0
        f = (self.ea * eps / ln)[:, None] * e_seg                         # dE/d(e) · … : EA ε (e/|e|)
        g[1:] += f; g[:-1] -= f
        if self.n > 1 and self.ei > 0:
            a, b = e_seg[:-1], e_seg[1:]
            cr = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
            dt = np.einsum("ij,ij->i", a, b)
            phi = np.arctan2(cr, dt)
            lb = 0.5 * (ln[:-1] + ln[1:])
            energy += 0.5 * self.ei * np.sum(phi**2 / lb)
            # gradient by the chain rule through a, b and lb
            den = (cr**2 + dt**2)[:, None]
            dphi_da = (dt[:, None] * np.stack([b[:, 1], -b[:, 0]], 1) - cr[:, None] * b) / den
            dphi_db = (dt[:, None] * np.stack([-a[:, 1], a[:, 0]], 1) - cr[:, None] * a) / den
            c1 = (self.ei * phi / lb)[:, None]
            ga, gb = c1 * dphi_da, c1 * dphi_db
            dl = (-0.5 * self.ei * phi**2 / lb**2)[:, None]
            ga = ga + dl * 0.5 * a / ln[:-1, None]
            gb = gb + dl * 0.5 * b / ln[1:, None]
            # a = p[j] − p[j−1], b = p[j+1] − p[j]  for the node j = 1..n−1
            g[1:-1] += ga - gb
            g[:-2] -= ga
            g[2:] += gb
        if gravity:
            energy += G * np.sum(self.m * p[:, 1])
            g[:, 1] += G * self.m
        return energy, g.ravel()

    def hessian(self, x: np.ndarray, gravity: bool = True) -> np.ndarray:
        n2 = len(x); H = np.zeros((n2, n2)); h = 1e-6 * max(1.0, self.l0)
        for i in range(n2):
            xp = x.copy(); xp[i] += h
            xm = x.copy(); xm[i] -= h
            H[:, i] = (self.energy_grad(xp, gravity)[1] - self.energy_grad(xm, gravity)[1]) / (2 * h)
        return 0.5 * (H + H.T)

    def solve(self, x0: np.ndarray, gravity: bool = True, load: np.ndarray | None = None, iters: int = 80) -> np.ndarray:
        x = x0.copy()
        for j, (a, b) in self.fixed.items():
            x[2 * j], x[2 * j + 1] = a, b
        fr = self.free
        for _ in range(iters):
            _, g = self.energy_grad(x, gravity)
            if load is not None:
                g = g - load
            gf = g[fr]
            if np.linalg.norm(gf) < 1e-9 * max(1.0, np.abs(g).max()):
                break
            H = self.hessian(x, gravity)[np.ix_(fr, fr)]
            step = np.linalg.solve(H + 1e-12 * np.eye(len(fr)), -gf)
            t = 1.0
            e0 = self.energy_grad(x, gravity)[0] - (load @ x if load is not None else 0)
            for _ in range(30):
                xn = x.copy(); xn[fr] += t * step
                en = self.energy_grad(xn, gravity)[0] - (load @ xn if load is not None else 0)
                if en <= e0 + 1e-14 * abs(e0):
                    break
                t *= 0.5
            x = xn
        return x

    def modes(self, x: np.ndarray, gravity: bool = False):
        fr = self.free
        K = self.hessian(x, gravity)[np.ix_(fr, fr)]
        m = np.repeat(self.m, 2)[fr]
        A = K / np.sqrt(m)[:, None] / np.sqrt(m)[None, :]
        w2 = np.linalg.eigvalsh(A)
        return np.sqrt(np.clip(w2, 0, None)) / (2 * math.pi)


def clamped(n: int, free: float, ea: float, ei: float, mu: float):
    """A cantilever with `free` metres beyond the clamp: the clamp holds nodes 0 and 1, so the rod is a segment and a half longer."""
    ell = free / (n - 0.5)     # the clamp plane is the middle of the fixed first segment, so each bend cell is centred on its node
    return Rod(n, ell * n, ea, ei, mu, {0: (0.0, 0.0), 1: (ell, 0.0)}), ell * n


def straight(n, length, pre = 0.0):
    x = np.zeros((n + 1, 2)); x[:, 0] = np.linspace(0, length * (1 + pre), n + 1)
    return x.ravel()


def section(kind: str, d: float, t: float = 0.0):
    if kind == "solid":
        return math.pi * d * d / 4, math.pi * d**4 / 64
    if kind == "tube":
        di = d - 2 * t
        return math.pi * (d * d - di * di) / 4, math.pi * (d**4 - di**4) / 64
    raise ValueError(kind)


def g1_g2_g3() -> None:
    print("## G1 a cantilever under a tip load: steel bar 20 mm, 1 m, P = 5 N")
    E, rho = 200e9, 7850.0
    A, I = section("solid", 0.02)
    P, Lc = 5.0, 1.0
    exact = P * Lc**3 / (3 * E * I)
    print(f"   closed form P L³/(3 E I) = {exact * 1e3:.6f} mm   (EA {E * A:.3e} N, EI {E * I:.3e} N m²)")
    for n in (3, 5, 9, 17, 33, 65):
        r, tot = clamped(n, Lc, E * A, E * I, rho * A)
        load = np.zeros(2 * (n + 1)); load[-1] = -P
        x = r.solve(straight(n, tot), gravity = False, load = load)
        defl = -x[-1]
        print(f"   N {n:3d}: tip deflection {defl * 1e3:.6f} mm ({(defl / exact - 1) * 100:+.3f} %)")
    r, tot = clamped(16, Lc, E * A, 0.5 * E * I, rho * A)
    load = np.zeros(34); load[-1] = -P
    x = r.solve(straight(16, tot), gravity = False, load = load)
    print(f"   control: bend stiffness halved: deflection {-x[-1] * 1e3:.6f} mm ({(-x[-1] / exact - 1) * 100:+.1f} %)")

    print("\n## G2 a simply supported steel bar, 20 mm, 2 m: first bending frequency")
    Ls = 2.0
    f1 = (math.pi / (2 * Ls**2)) * math.sqrt(E * I / (rho * A))
    for n in (8, 16, 32):
        r = Rod(n, Ls, E * A, E * I, rho * A, {0: (0.0, 0.0), n: (Ls, 0.0)})
        f = r.modes(straight(n, Ls), gravity = False)
        f = f[f > 1.0]
        r2 = Rod(n, Ls, E * A, 2 * E * I, rho * A, {0: (0.0, 0.0), n: (Ls, 0.0)})
        f2 = r2.modes(straight(n, Ls), gravity = False); f2 = f2[f2 > 1.0]
        print(f"   N {n:3d}: f1 {f[0]:.4f} Hz against {f1:.4f} Hz ({(f[0] / f1 - 1) * 100:+.3f} %); doubling E: ratio {f2[0] / f[0]:.4f} (√2 = 1.4142)")

    print("\n## G3 a taut string: T = 100 N, μ = 5 g/m (a guitar-like string), 0.65 m; then with bending stiffness")
    Lt, mu, T = 0.65, 0.005, 100.0
    dia = 0.001
    At, It = section("solid", dia)
    for ei_label, ei in (("EI = 0", 0.0), ("steel 1 mm EI", 200e9 * It)):
        n = 64
        ea = 200e9 * At
        pre = T / ea
        r = Rod(n, Lt, ea, ei, mu, {0: (0.0, 0.0), n: (Lt * (1 + pre), 0.0)})
        x = straight(n, Lt, pre)
        f = r.modes(x, gravity = False)
        f = f[f > 20.0]
        c = math.sqrt(T / mu)
        B = math.pi**2 * ei / (T * Lt**2)
        print(f"   {ei_label}: f1 {f[0]:.3f} Hz against c/2L {c / (2 * Lt):.3f} ({(f[0] / (c / (2 * Lt)) - 1) * 100:+.3f} %), "
              f"f2/f1 {f[1] / f[0]:.4f}, f3/f1 {f[2] / f[0]:.4f}; stiff-string law with B = {B:.2e}: {2 * math.sqrt(1 + 4 * B):.4f}, {3 * math.sqrt(1 + 9 * B):.4f}")
    n = 64
    r = Rod(n, Lt, 200e9 * At, 0.0, mu, {0: (0.0, 0.0), n: (Lt * (1 + 50.0 / (200e9 * At)), 0.0)})
    f = r.modes(straight(n, Lt, 50.0 / (200e9 * At)), gravity = False); f = f[f > 20.0]
    print(f"   control: tension halved (50 N): f1 {f[0]:.3f} Hz, ratio to 100 N: {f[0] / (math.sqrt(100 / mu) / (2 * Lt)) :.4f} (expected 1/√2 = 0.7071)")


def catenary_params(span: float, sag: float) -> tuple[float, float]:
    """a with a (cosh(S/2a) − 1) = sag, and the cable's length 2 a sinh(S/2a)."""
    lo, hi = span / 1000.0, span * 100.0
    for _ in range(200):
        a = math.sqrt(lo * hi)
        s = a * (math.cosh(span / (2 * a)) - 1)
        if s > sag:
            lo = a
        else:
            hi = a
    return a, 2 * a * math.sinh(span / (2 * a))


def cat_nodes(span: float, sag: float, n: int):
    a, length = catenary_params(span, sag)
    # nodes at equal arc length along y = a cosh(x/a) − a·cosh(S/2a), hung from (0,0) to (S,0)
    s = np.linspace(-length / 2, length / 2, n + 1)
    x = a * np.arcsinh(s / a)
    y = a * np.sqrt(1 + (s / a) ** 2) - a * math.cosh(span / (2 * a))
    return np.stack([x + span / 2, y], 1), a, length


def g4_e1() -> None:
    print("\n## E1, G4 a cable hung between two supports at one height (self weight 1 kg/m, steel-like EA = 1e8 N); span 100 m")
    for ratio in (0.1, 0.25):
        span = 100.0; sag = ratio * span
        pts, a, length = cat_nodes(span, sag, 64)
        w = 1.0 * G
        H_exact = w * a
        parab_H = w * span**2 / (8 * sag)
        print(f"   sag/span {ratio}: catenary a = {a:.3f} m (H = w a = {H_exact:.1f} N), length {length:.3f} m; the parabola's H for the same sag {parab_H:.1f} N ({(parab_H / H_exact - 1) * 100:+.2f} %)")
        for n in (2, 4, 8, 16, 32, 64):
            ea = 1e8
            r = Rod(n, length, ea, 0.0, 1.0, {0: (0.0, 0.0), n: (span, 0.0)})
            x0 = np.zeros((n + 1, 2)); x0[:, 0] = np.linspace(0, span, n + 1); x0[:, 1] = -sag * 4 * (np.linspace(0, 1, n + 1) * (1 - np.linspace(0, 1, n + 1)))
            x = r.solve(x0.ravel(), gravity = True).reshape(-1, 2)
            # shape error: max vertical distance of each node from the true catenary through the end points, over sag
            yc = a * np.cosh((x[:, 0] - span / 2) / a) - a * math.cosh(span / (2 * a))
            shape = np.max(np.abs(x[:, 1] - yc)) / sag
            mid_y = np.interp(span / 2, x[:, 0], x[:, 1])
            seg = x[1:] - x[:-1]
            t_seg = ea * (np.linalg.norm(seg, axis = 1) / r.l0 - 1.0)
            Hs = t_seg * np.abs(seg[:, 0]) / np.linalg.norm(seg, axis = 1)
            print(f"      N {n:3d}: sag at the middle {-mid_y:7.3f} m ({(-mid_y / sag - 1) * 100:+7.3f} %), shape error {shape * 100:.3f} % of sag,"
                  f" horizontal tension {Hs.mean():8.2f} N ({(Hs.mean() / H_exact - 1) * 100:+.3f} %), spread along the span {(Hs.max() - Hs.min()) / Hs.mean() * 100:.4f} %")


def g5() -> None:
    print("\n## G5 materials: the same element, 10 mm round, 1 m cantilever, 1 N tip load, self weight off: steel, oak (library), nylon solid, yarn-like")
    rows = (("steel", 200e9, 7850.0), ("oak (library, along grain)", 11e9, 750.0), ("nylon 6,6 solid rod", 2.7e9, 1140.0), ("cotton yarn, solid-circle equivalent", 5e9, 1500.0))
    A, I = section("solid", 0.01)
    ref = None
    for name, E, rho in rows:
        exact = 1.0 * 1.0 / (3 * E * I)
        r, tot = clamped(17, 1.0, E * A, E * I, rho * A)
        load = np.zeros(36); load[-1] = -1.0
        x = r.solve(straight(17, tot), gravity = False, load = load)
        ref = ref or -x[-1]
        print(f"   {name:<40s}: deflection {-x[-1] * 1e3:10.4f} mm (closed form {exact * 1e3:10.4f}); ratio to steel {-x[-1] / ref:8.2f}")


def e2() -> None:
    print("\n## E2 stretch under its own weight: a vertical rope of EA = 2e5 N (a 12 mm steel-wire-like rope), 1 kg/m, 10 m hung from its top")
    E_A, mu, Lr, n = 2e5, 1.0, 10.0, 32
    r = Rod(n, Lr, E_A, 0.0, mu, {0: (0.0, 0.0)})
    x0 = np.zeros((n + 1, 2)); x0[:, 1] = -np.linspace(0, Lr, n + 1)
    x = r.solve(x0.ravel(), gravity = True).reshape(-1, 2)
    ext = -x[-1, 1] - Lr
    # lumped weight: the bottom half-segment's weight is on the last node; the exact continuum value is μ g L²/(2EA)
    exact = mu * G * Lr**2 / (2 * E_A)
    print(f"   extension {ext * 1e3:.4f} mm against μ g L²/(2 EA) = {exact * 1e3:.4f} mm ({(ext / exact - 1) * 100:+.2f} %)")


def rod_phase(a: np.ndarray, b: np.ndarray, lam: np.ndarray, tower = L.ORIGIN):
    """Potential (per unit G) of rods a→b of line density lam at points: returns a callable for flight."""
    ell = np.linalg.norm(b - a, axis = 1)

    def pot(pts: np.ndarray, times: np.ndarray) -> np.ndarray:
        r1 = np.linalg.norm(pts[:, None, :] - a[None, :, :], axis = 2)
        r2 = np.linalg.norm(pts[:, None, :] - b[None, :, :], axis = 2)
        s = r1 + r2
        return -(lam[None, :] * np.log((s + ell[None, :]) / (s - ell[None, :]))).sum(axis = 1)

    return pot


def point_pot(src: np.ndarray, m: np.ndarray):
    def pot(pts, times):
        r = np.linalg.norm(pts[:, None, :] - src[None, :, :], axis = 2)
        return -(m[None, :] / r).sum(axis = 1)
    return pot


def e3() -> None:
    print("\n## E3 a rope's gravity as exact rods: a 12 m span, sag 1.2 m, 1 kg/m, hung 4 m above the tower base, in a plane through the tower axis offset d")
    span, sag, w = 12.0, 1.2, 1.0
    for d in (3.0, 10.0, 30.0):
        def pts_cat(n):
            pts, a, length = cat_nodes(span, sag, n)
            return pts, length
        def to3(p):
            return np.stack([np.full(len(p), d) + (p[:, 0] - span / 2) * 0.0, p[:, 0] - span / 2, 4.0 + p[:, 1] + sag], 1)
        # the rope runs along y at x = d, height 4 + (sag below the supports)
        ref_n = 4000
        pts, length = pts_cat(ref_n)
        mid = to3((pts[:-1] + pts[1:]) / 2)
        mm = np.full(len(mid), w * length / ref_n)
        ref = L.flight.flight_phase(point_pot(mid, mm), L.AION10, L.ORIGIN, 0.0)
        print(f"   d = {d:4.0f} m: continuous (4000 point masses on the catenary) reads {ref:.9f} rad")
        first6 = first10 = None
        for n in (2, 4, 8, 16, 32, 64, 128):
            pts, length = pts_cat(n)
            p3 = to3(pts)
            lam = np.full(n, w * length / n / np.linalg.norm(np.diff(p3, axis = 0), axis = 1).mean())
            ell = np.linalg.norm(np.diff(p3, axis = 0), axis = 1)
            lam = np.full(n, w * length / n) / ell
            phase = L.flight.flight_phase(rod_phase(p3[:-1], p3[1:], lam), L.AION10, L.ORIGIN, 0.0)
            err = abs(phase - ref)
            if first6 is None and err <= 1e-6:
                first6 = n
            if first10 is None and err <= 1e-10:
                first10 = n
            print(f"      N {n:4d} rods: {phase:.9f} rad, difference {err:.3e}")
        print(f"      smallest sampled N with the difference under 1 µrad: {first6}; under 1e-10 rad: {first10}")
    # rods as the same mass as points on the same chords: the rod's own cancellation-free form, a sanity check at 1 m
    p3 = np.array([[1.0, -1.0, 3.0], [1.0, 1.0, 3.0]])
    lam = np.array([1.0])
    ph_rod = L.flight.flight_phase(rod_phase(p3[:-1], p3[1:], lam / 2.0), L.AION10, L.ORIGIN, 0.0)
    t = (np.arange(20000) + 0.5) / 20000
    pm = p3[0][None, :] + t[:, None] * (p3[1] - p3[0])[None, :]
    ph_pts = L.flight.flight_phase(point_pot(pm, np.full(20000, 1.0 / 20000.0)), L.AION10, L.ORIGIN, 0.0)
    print(f"   one rod of 2 m, 1 kg, 1 m from the axis: exact rod {ph_rod:.12f} rad; 20 000 points {ph_pts:.12f} rad; difference {abs(ph_rod - ph_pts):.2e}")


def g6() -> None:
    print("\n## G6 the rigid bound: a steel beam, 3 m, 60 kg, flexed by its own weight (cantilever) and by a person's 700 N; read rigid against read flexed")
    for name, E, rho, dia in (("steel bar 50 mm (mass 46 kg)", 200e9, 7850.0, 0.05), ("steel tube 100 mm × 4 mm", 200e9, 7850.0, 0.1)):
        A, I = section("solid", dia) if "bar" in name else section("tube", dia, 0.004)
        mass = rho * A * 3.0
        w = rho * A * G
        d_self = w * 3.0**4 / (8 * E * I)
        d_load = 700 * 3.0**3 / (3 * E * I)
        print(f"   {name}: mass {mass:.0f} kg, tip deflection under its weight {d_self * 1e3:.3f} mm, under 700 N {d_load * 1e3:.2f} mm;"
              f" the starting bound δ_rigid = min(1 mm, L/500 = 6 mm) = 1 mm: {'rigid' if max(d_self, d_load) < 1e-3 else 'flexible'}")
        for d in (3.0, 10.0, 30.0):
            n = 30
            z = (np.arange(n) + 0.5) / n * 3.0
            src = np.stack([np.full(n, d), np.zeros(n), z + 0.0], 1)
            defl = np.zeros((n, 3)); defl[:, 0] = -d_self * 0 + 1e-3 * (1.5 * (z / 3) ** 2 - 0.5 * (z / 3) ** 3)   # a 1 mm tip deflection, the bound itself
            m = np.full(n, mass / n)
            moved = L.rest_phase(src + defl, m) - L.rest_phase(src, m)
            Gn = L.bound_gain(src)
            bound = float(np.sum(m * np.abs(defl[:, 0]) * Gn))
            print(f"      d {d:4.0f} m: reading it rigid when it is flexed by 1 mm at the tip changes the read by {abs(moved) * 1e6:9.4g} µrad (the bound {bound * 1e6:9.4g} µrad)"
                  f"  {'≥ 1 µrad: the 1 mm default is NOT safe here' if abs(moved) >= 1e-6 else 'under 1 µrad'}")
    print("   the safe rule is the first-order bound itself: rigid when Σ m |u| G(d) ≤ the population tolerance, i.e. δ_rigid = tol / (m G): for 46 kg at 3 m it is the number printed above divided by the bound")


def g7() -> None:
    print("\n## G7 the stiffness range and the step: a planar cantilever of N segments, linear dynamics at h = 1/60 s")
    for name, E, rho, dia, Lc, n in (("steel bar 20 mm, 1 m, 16 segments", 200e9, 7850.0, 0.02, 1.0, 16), ("yarn: 1 mm, E = 3 GPa, 1 m, 200 segments", 3e9, 1100.0, 0.001, 1.0, 200)):
        A, I = section("solid", dia)
        r = Rod(n, Lc, E * A, E * I, rho * A, {0: (0.0, 0.0), 1: (Lc / n, 0.0)})
        x0 = straight(n, Lc)
        K = r.hessian(x0, False)[np.ix_(r.free, r.free)]
        m = np.repeat(r.m, 2)[r.free]
        A_ = K / np.sqrt(m)[:, None] / np.sqrt(m)[None, :]
        w2 = np.linalg.eigvalsh(A_)
        w = np.sqrt(np.clip(w2, 0, None))
        h = 1 / 60
        ex = "unstable (ω_max h > 2)" if w.max() * h > 2 else "stable"
        wl = w[w > 1e-6]
        # the lowest *bending* mode: the first with a mostly transverse shape
        print(f"   {name}: ω_max = {w.max():.4g} rad/s, ω_max h = {w.max() * h:.3g} → explicit {ex}; lowest nonzero mode {wl[0] / (2 * math.pi):.4g} Hz;"
              f" stiffness ratio ω_max²/ω_min² = {(w.max() / wl[0]) ** 2:.3g}")
        # Newmark trapezoidal on the lowest mode alone (exact per mode): frequency error of the step
        wh = wl[0] * h
        print(f"      trapezoidal step: frequency error of the lowest mode {(2 / h * math.atan(wh / 2) / wl[0] - 1) * 100:+.4f} %; of the mode at ω_max h = {w.max() * h:.3g}: {(2 / h * math.atan(w.max() * h / 2) / w.max() - 1) * 100:+.1f} % (its period is far shorter than the step: only its damping matters)")


def main() -> None:
    g1_g2_g3()
    g4_e1()
    g5()
    e2()
    e3()
    g6()
    g7()


if __name__ == "__main__":
    main()
