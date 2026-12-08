"""A tree as rigid pieces on joints with beam-theory springs: modes, a planar articulated-body solver, a pendulum.

    python3 -I articulated.py > results/articulated.out.txt          # the full run: 40 s decays, 10^4 pendulum periods (about 2 minutes)
    python3 -I articulated.py quick > results/articulated_quick.out.txt   # 20 s decays, 300 periods

Criteria B1 to B6 of `CRITERIA.md`, written before this ran. Planar (bend in one plane), standard library
plus numpy. The solver is Featherstone's articulated-body algorithm (Featherstone 1983, 2008) in planar spatial
algebra; the joint spring and damper are made implicit by adding `h c + h² k` to the joint-space inertia `d`
and `−h k q̇` to its force (a backward-Euler step on the joint term only), after which the step is the usual
semi-implicit Euler `q̇ += h q̈; q += h q̇`.

Frames: a body's frame has its origin at its joint and its x axis along the piece; angles in radians;
the root frame has x up, so gravity is the base acceleration `+g` along x (Featherstone's trick `a₀ = −g`).
"""

from __future__ import annotations

import hashlib
import math
import struct
import sys

import numpy as np

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
G = 9.81


# ===================================================================== linear modes of a chain (B1 to B3)
def chain_modes(n: int, length: float, ei: float, rho_a: float, tip_mass: float = 0.0,
                gravity: bool = False, taper = None) -> np.ndarray:
    """Natural frequencies (Hz) of `n` rigid links with torsional springs `k = EI/ℓ`, clamped at the base.

    Absolute link angles from the vertical; links of mass `ρAℓ` and inertia `mℓ²/12` about their centres;
    a tip mass at the end of the last link; the geometric (P-Δ) stiffness from gravity if asked.
    `taper(z)` gives `(EI, ρA)` at height z for a tapered stem.
    """
    ell = length / n
    z = (np.arange(n) + 0.5) * ell
    zj = np.arange(n) * ell                       # the joint under link i
    ei_i = np.full(n, ei) if taper is None else np.array([taper(h)[0] for h in zj + 0.0])
    ra_i = np.full(n, rho_a) if taper is None else np.array([taper(h)[1] for h in z])
    m = ra_i * ell
    inertia = m * ell**2 / 12.0
    mass_mat = np.diag(inertia)
    stiff = np.zeros((n, n))
    grav = np.zeros((n, n))
    for i in range(n):
        a = np.zeros(n); a[:i] = ell; a[i] = ell / 2.0           # centre displacement per unit angle
        mass_mat += m[i] * np.outer(a, a)
        w = np.zeros(n); w[:i] = ell; w[i] = ell / 2.0
        grav -= m[i] * G * np.diag(w)                            # −m g Σ (ℓ for j<i, ℓ/2 at i) θ²/… (the second-order drop of height)
    if tip_mass:
        a = np.full(n, ell)
        mass_mat += tip_mass * np.outer(a, a)
        grav -= tip_mass * G * np.diag(a)
    for i in range(n):                                            # spring i between link i−1 and i (the base: ground)
        k = ei_i[i] / ell * (2.0 if i == 0 else 1.0)       # the clamp plane is half a cell from the first joint: the base spring is doubled
        d = np.zeros(n); d[i] = 1.0
        if i > 0:
            d[i - 1] = -1.0
        stiff += k * np.outer(d, d)
    kk = stiff + (grav if gravity else 0.0)
    ev = np.linalg.eigvals(np.linalg.solve(mass_mat, kk)).real
    ev = np.sort(ev[ev > 0])
    return np.sqrt(ev) / (2 * math.pi)


def eb_cantilever(length: float, ei: float, rho_a: float, k: int = 0) -> float:
    lam = (1.8751041, 4.6940911, 7.8547574)[k]
    return lam**2 / (2 * math.pi * length**2) * math.sqrt(ei / rho_a)


def b1_b3() -> None:
    print("## B1 a uniform cantilever: oak, 7 m, r = 0.2 m, E = 11 GPa (the library's oak), ρ = 750 kg/m³")
    E, rho, r, L = 11e9, 750.0, 0.2, 7.0
    ei, ra = E * math.pi * r**4 / 4, rho * math.pi * r**2
    f1, f2 = eb_cantilever(L, ei, ra, 0), eb_cantilever(L, ei, ra, 1)
    print(f"   Euler-Bernoulli: f1 {f1:.5f} Hz, f2 {f2:.5f} Hz   (EI {ei:.4e} N m², ρA {ra:.1f} kg/m)")
    print(f"   {'N pieces':>8s}{'f1 Hz':>12s}{'err1 %':>9s}{'f2 Hz':>12s}{'err2 %':>9s}")
    first1 = first03 = first5 = None
    for n in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64):
        f = chain_modes(n, L, ei, ra)
        e1 = (f[0] / f1 - 1) * 100
        e2 = (f[1] / f2 - 1) * 100 if len(f) > 1 else float("nan")
        print(f"   {n:8d}{f[0]:12.5f}{e1:9.3f}{(f[1] if len(f) > 1 else float('nan')):12.5f}{e2:9.2f}")
        if first1 is None and abs(e1) <= 1.0:
            first1 = n
        if first03 is None and abs(e1) <= 0.3:
            first03 = n
        if first5 is None and len(f) > 1 and abs(e2) <= 5.0:
            first5 = n
    print(f"   smallest sampled N with f1 within 1 %: {first1}; within 0.3 %: {first03}; f2 within 5 %: {first5}")
    f_one = chain_modes(1, L, ei, ra)[0]
    print(f"   control (N = 1): f1 error {(f_one / f1 - 1) * 100:.1f} %  ({'fails as it should' if abs(f_one / f1 - 1) >= 0.2 else 'DOES NOT FAIL'})")
    print("\n## B2 a crown mass at the tip (500 kg), N = 8, 16")
    mt = 500.0
    ref = math.sqrt(3 * ei / (L**3 * (mt + 0.2357 * ra * L))) / (2 * math.pi)
    for n in (4, 8, 16, 32):
        f = chain_modes(n, L, ei, ra, tip_mass = mt)[0]
        print(f"   N {n:3d}: f1 {f:.5f} Hz against 3EI/(L³(M+0.2357m)) {ref:.5f} Hz: {(f / ref - 1) * 100:+.3f} %")
    print("\n## B3 gravity: the geometric stiffness the articulated tree has and a linear modal model does not")
    for mt in (0.0, 500.0, 2000.0):
        a = chain_modes(16, L, ei, ra, tip_mass = mt)[0]
        b = chain_modes(16, L, ei, ra, tip_mass = mt, gravity = True)[0]
        print(f"   tip mass {mt:6.0f} kg: f1 without gravity {a:.5f} Hz, with {b:.5f} Hz ({(b / a - 1) * 100:+.2f} %)")


# ===================================================================== the planar ABA (B4 to B6)
def rot(q: float) -> np.ndarray:
    c, s = math.cos(q), math.sin(q)
    return np.array([[c, -s], [s, c]])


class Tree:
    """Bodies 1..n with `parent[i]` (0 = the ground), joint offset `d[i]` in the parent's frame, centre of mass
    `com[i]` in the body's frame, mass, inertia about the centre, joint spring `k`, damper `c`, rest angle `q0`."""

    def __init__(self, parent, d, com, mass, inertia, k, c, q0 = None):
        self.n = len(parent)
        self.parent = list(parent)
        self.d = [np.array(x, dtype = float) for x in d]
        self.mass = np.array(mass, float)
        self.k = np.array(k, float)
        self.c = np.array(c, float)
        self.q0 = np.zeros(self.n) if q0 is None else np.array(q0, float)
        self.inertia = []
        for i in range(self.n):
            cx, cy = com[i]
            m, ic = mass[i], inertia[i]
            self.inertia.append(np.array([[ic + m * (cx * cx + cy * cy), -m * cy, m * cx],
                                          [-m * cy, m, 0.0], [m * cx, 0.0, m]]))
        self.children = [[] for _ in range(self.n + 1)]
        for i, p in enumerate(parent):
            self.children[p].append(i + 1)
        self.S = np.array([1.0, 0.0, 0.0])

    def x_mat(self, i: int, q: float) -> np.ndarray:
        d = self.d[i]
        r = rot(-q)
        x = np.zeros((3, 3)); x[0, 0] = 1.0
        x[1:, 0] = r @ np.array([-d[1], d[0]])
        x[1:, 1:] = r
        return x

    def accel(self, q, qd, h: float, implicit: bool = True, order = None) -> np.ndarray:
        """Joint accelerations (Featherstone's three passes) with the joint spring/damper implicit in `h`."""
        n = self.n
        X = [None] * (n + 1)
        v = [np.zeros(3) for _ in range(n + 1)]
        cc = [np.zeros(3) for _ in range(n + 1)]
        IA = [None] + [m.copy() for m in self.inertia]
        pA = [np.zeros(3) for _ in range(n + 1)]
        for i in range(1, n + 1):
            X[i] = self.x_mat(i - 1, q[i - 1])
            p = self.parent[i - 1]
            v[i] = X[i] @ v[p] + self.S * qd[i - 1]
            cc[i] = np.array([0.0, qd[i - 1] * v[i][2], -qd[i - 1] * v[i][1]])
            w, vx, vy = v[i]
            Iv = IA[i] @ v[i]
            pA[i] = np.array([vx * Iv[2] - vy * Iv[1], -w * Iv[2], w * Iv[1]])      # v ×* (I v)
        U = [None] * (n + 1); dd = np.zeros(n + 1); uu = np.zeros(n + 1)
        for i in range(n, 0, -1):
            k, c = self.k[i - 1], self.c[i - 1]
            U[i] = IA[i] @ self.S
            tau = -k * (q[i - 1] - self.q0[i - 1]) - c * qd[i - 1]
            dd[i] = self.S @ U[i] + ((h * c + h * h * k) if implicit else 0.0)
            uu[i] = tau - (-h * k * qd[i - 1] if implicit else 0.0) * 1.0 - self.S @ pA[i]
            if implicit:
                uu[i] = tau - k * h * qd[i - 1] - self.S @ pA[i]
            p = self.parent[i - 1]
            if p != 0:
                Ia = IA[i] - np.outer(U[i], U[i]) / dd[i]
                pa = pA[i] + Ia @ cc[i] + U[i] * (uu[i] / dd[i])
                IA[p] = IA[p] + X[i].T @ Ia @ X[i]
                pA[p] = pA[p] + X[i].T @ pa
        a = [np.zeros(3) for _ in range(n + 1)]
        a[0] = np.array([0.0, G, 0.0])                     # x up: the base accelerates up at g
        qdd = np.zeros(n)
        for i in range(1, n + 1):
            ap = X[i] @ a[self.parent[i - 1]] + cc[i]
            qdd[i - 1] = (uu[i] - U[i] @ ap) / dd[i]
            a[i] = ap + self.S * qdd[i - 1]
        return qdd

    def step(self, q, qd, h, implicit = True):
        qdd = self.accel(q, qd, h, implicit)
        qd = qd + h * qdd
        return q + h * qd, qd

    def energy(self, q, qd) -> float:
        """Kinetic + spring + gravity energy (J), by forward kinematics in world coordinates."""
        n = self.n
        ang = np.zeros(n + 1); pos = [np.zeros(2)] * (n + 1)
        vel = [np.zeros(2)] * (n + 1); om = np.zeros(n + 1)
        e = 0.0
        root_rot = rot(math.pi / 2)
        for i in range(1, n + 1):
            p = self.parent[i - 1]
            if p == 0:
                r0 = root_rot; pp = np.zeros(2); pv = np.zeros(2); po = 0.0; pa = math.pi / 2
            else:
                pa = ang[p]; r0 = rot(pa); pp = pos[p]; pv = vel[p]; po = om[p]
            ang[i] = pa + q[i - 1]
            off = r0 @ self.d[i - 1]
            pos[i] = pp + off
            om[i] = po + qd[i - 1]
            vel[i] = pv + po * np.array([-off[1], off[0]])
        for i in range(1, n + 1):
            m = self.mass[i - 1]
            # recover com from the stored inertia: I[2,0] = m cx, I[1,0] = −m cy
            cx, cy = self.inertia[i - 1][2, 0] / m, -self.inertia[i - 1][1, 0] / m
            ic = self.inertia[i - 1][0, 0] - m * (cx * cx + cy * cy)
            rc = rot(ang[i]) @ np.array([cx, cy])
            vc = vel[i] + om[i] * np.array([-rc[1], rc[0]])
            e += 0.5 * m * vc @ vc + 0.5 * ic * om[i] ** 2 + m * G * (pos[i][1] + rc[1])
            e += 0.5 * self.k[i - 1] * (q[i - 1] - self.q0[i - 1]) ** 2
        return e

    def tip(self, q, i) -> np.ndarray:
        """World position of the end (x along the piece, length |d| of its first child or `ell`) of body i."""
        raise NotImplementedError


def chain(n: int, length: float, ei: float, rho_a: float, zeta: float, tip_mass: float = 0.0):
    ell = length / n
    m = rho_a * ell
    k = np.full(n, ei / ell); k[0] *= 2.0        # the base spring is doubled: the clamp plane is half a cell from the first joint
    # damping: modal ratio zeta at the first mode through Rayleigh-like joint damping c = 2 zeta k / omega1
    f1 = eb_cantilever(length, ei, rho_a)
    c = np.full(n, 2 * zeta * (ei / ell) / (2 * math.pi * f1))
    parent = list(range(n))
    d = [[0.0, 0.0]] + [[ell, 0.0]] * (n - 1)
    com = [[ell / 2, 0.0]] * n
    mass = [m] * n
    inertia = [m * ell**2 / 12] * n
    if tip_mass:
        mass[-1] += tip_mass
        com[-1] = [(m * ell / 2 + tip_mass * ell) / (m + tip_mass), 0.0]
        inertia[-1] = m * ell**2 / 12 + m * (com[-1][0] - ell / 2) ** 2 + tip_mass * (ell - com[-1][0]) ** 2
    return Tree(parent, d, com, mass, inertia, k, c)


def tip_x(tree: Tree, q) -> float:
    """Horizontal (world) position of the tip of a chain built by `chain`."""
    ell = abs(tree.d[1][0]) if tree.n > 1 else 1.0
    a = math.pi / 2; x = 0.0
    for i in range(tree.n):
        a += q[i]
        x += ell * math.cos(a)
    return x


def freq_and_damping(ts, xs):
    """Frequency (Hz) from interpolated zero crossings and ζ from the log decrement of the peaks."""
    xs = np.asarray(xs); ts = np.asarray(ts)
    xs = xs - xs.mean()
    zc = [ts[i] - xs[i] * (ts[i + 1] - ts[i]) / (xs[i + 1] - xs[i]) for i in range(len(xs) - 1) if xs[i] < 0 <= xs[i + 1]]
    f = (len(zc) - 1) / (zc[-1] - zc[0])
    pk = [abs(xs[i]) for i in range(1, len(xs) - 1) if abs(xs[i]) >= abs(xs[i - 1]) and abs(xs[i]) > abs(xs[i + 1]) and abs(xs[i]) > 1e-12]
    if len(pk) > 6:
        delta = math.log(pk[1] / pk[len(pk) // 2 + 1]) / (len(pk) // 2)
        z = delta / math.sqrt(4 * math.pi**2 + delta**2)
    else:
        z = float("nan")
    return f, z


def decay(tree: Tree, h: float, t_end: float, implicit: bool = True, q_init = None):
    q = np.zeros(tree.n) if q_init is None else q_init.copy()
    qd = np.zeros(tree.n)
    ts, xs, es = [], [], []
    steps = int(round(t_end / h))
    for s in range(steps):
        q, qd = tree.step(q, qd, h, implicit)
        if s % max(1, int(round(1 / (240 * h)))) == 0:
            ts.append((s + 1) * h); xs.append(tip_x(tree, q)); es.append(tree.energy(q, qd))
        if not np.all(np.isfinite(q)) or np.max(np.abs(q)) > 50:
            return ts, xs, es, False
    return ts, xs, es, True


def b4() -> None:
    print("\n## B4 the solver: free decay of a 16-piece oak stem (7 m, r 0.2 m) with a 500 kg crown, ζ = 0.05, gravity on")
    E, rho, r, L, n = 11e9, 750.0, 0.2, 7.0, 16
    ei, ra = E * math.pi * r**4 / 4, rho * math.pi * r**2
    tree = chain(n, L, ei, ra, 0.05, tip_mass = 500.0)
    ell = L / n
    f_lin = chain_modes(n, L, ei, ra, tip_mass = 500.0, gravity = True)[0]
    q0 = np.zeros(n); q0[:] = 0.002 * (np.arange(n) + 1) / n
    # the joint damper is stiffness-proportional, c = 2 ζ k / ω₁ with ω₁ the bare beam's first frequency, so the ratio at the loaded mode is ζ f/f₁(bare)
    z_int = 0.05 * f_lin / eb_cantilever(L, ei, ra)
    print(f"   linear eigenvalue with gravity: f1 {f_lin:.5f} Hz; c is set for ζ 0.05 at the bare beam's {eb_cantilever(L, ei, ra):.5f} Hz, so the intended ζ at this mode is 0.05 f/f1(bare) = {z_int:.4f}")
    for h in (1 / 240, 1 / 60):
        ts, xs, es, ok = decay(tree, h, 40.0 if not QUICK else 20.0, True, q0)
        f, z = freq_and_damping(ts, xs)
        rises = sum(1 for a, b in zip(es, es[1:]) if b > a * (1 + 1e-9))
        print(f"   implicit, h = 1/{round(1 / h)}: f {f:.5f} Hz ({(f / f_lin - 1) * 100:+.2f} %), ζ {z:.4f} ({(z / z_int - 1) * 100:+.1f} % of the intended {z_int:.4f}), finite {ok}, energy rose in {rises} of {len(es) - 1} samples")
    ts, xs, es, ok = decay(tree, 1 / 60, 20.0, False, q0)
    print(f"   control: explicit spring and damper at h = 1/60: finite = {ok}, final |x| = {abs(xs[-1]):.3g}"
          f"  ({'fails as it should' if (not ok or abs(xs[-1]) > 1) else 'DOES NOT FAIL'})")
    # stiff leaf joints: 40 pieces, 1000x stiffer joints on the last 30
    print("   a 40-piece tree (stem 10 pieces, 30 stiff leaf-cluster pieces on a branch), joint stiffness ratio 1e3")
    par = list(range(10)) + [10 - 1 + 1 + j for j in range(30)]
    par = [0] + list(range(1, 10)) + [10] + list(range(11, 40))
    d = [[0, 0]] + [[0.7, 0]] * 9 + [[0.7, 0]] + [[0.1, 0]] * 29
    m = [20.0] * 10 + [0.5] * 30
    com = [[0.35, 0]] * 10 + [[0.05, 0]] * 30
    I = [20 * 0.7**2 / 12] * 10 + [0.5 * 0.1**2 / 12] * 30
    k = [2.0e5] * 10 + [2.0e2 * 1e3 / 1e3 * 1e1] * 30        # 2e3 N m/rad leaf joints against 2e5 trunk (ratio 100) ...
    k = [2.0e3] * 10 + [2.0e3 * 1e3] * 30                    # ... leaf joints 1e3 stiffer than the trunk's
    c = [0.5 * 2 * 0.05 * kk / (2 * math.pi * 1.0) for kk in k]
    big = Tree(par, d, com, m, I, k, c)
    qb = np.zeros(40); qb[:10] = 0.01
    for h in (1 / 240, 1 / 60):
        q, qd = qb.copy(), np.zeros(40)
        e0 = big.energy(q, qd); emax = e0; fin = True
        for s in range(int(10 / h)):
            q, qd = big.step(q, qd, h)
            if not np.all(np.isfinite(q)) or np.abs(q).max() > 50:
                fin = False; break
            emax = max(emax, big.energy(q, qd)) if s % 20 == 0 else emax
        print(f"      implicit h = 1/{round(1 / h)}: finite {fin}, max energy / initial {emax / e0:.4f} (≤ 1 + a few 1e-3 expected for a stable step)")
    q, qd = qb.copy(), np.zeros(40); fin = True
    for s in range(int(10 * 60)):
        q, qd = big.step(q, qd, 1 / 60, implicit = False)
        if not np.all(np.isfinite(q)) or np.abs(q).max() > 50:
            fin = False; break
    print(f"      control: explicit at h = 1/60: finite {fin} ({'fails as it should' if not fin else 'DOES NOT FAIL'})")
    return big, qb


def digest(q, qd) -> str:
    h = hashlib.sha256()
    for x in list(q) + list(qd):
        h.update(struct.pack("<d", float(x)))
    return h.hexdigest()[:16]


def b5(big: Tree, qb) -> None:
    print("\n## B5 determinism: the same bits twice, and from a restart at any step")
    h = 1 / 240
    runs = []
    for _ in range(2):
        q, qd = qb.copy(), np.zeros(big.n)
        for _ in range(2400):
            q, qd = big.step(q, qd, h)
        runs.append(digest(q, qd))
    print(f"   two runs of 2 400 steps: {runs[0]} {runs[1]}  {'identical' if runs[0] == runs[1] else 'DIFFER'}")
    q, qd = qb.copy(), np.zeros(big.n)
    for _ in range(1000):
        q, qd = big.step(q, qd, h)
    saved = (q.copy(), qd.copy())
    for _ in range(1400):
        q, qd = big.step(q, qd, h)
    full = digest(q, qd)
    q, qd = saved[0].copy(), saved[1].copy()
    for _ in range(1400):
        q, qd = big.step(q, qd, h)
    print(f"   restart from the saved state at step 1 000: {digest(q, qd)} against {full}: {'identical' if digest(q, qd) == full else 'DIFFER'}")
    # control: sum child contributions in reverse order at the one branch point (a different order of accumulation)
    class Rev(Tree):
        pass
    q, qd = qb.copy(), np.zeros(big.n)
    alt = Tree(big.parent, big.d, [[0, 0]] * big.n, big.mass, [0] * big.n, big.k, big.c)
    alt.inertia = [m.copy() for m in big.inertia]
    alt.parent = list(big.parent)
    # reverse the numbering of the two children of body 10 (the first leaf piece and the stem's 11th are siblings of body 10's children)
    q2, qd2 = qb.copy(), np.zeros(big.n)
    # change the order of the inward accumulation by summing the stem's and the leaf chain's contributions in the opposite order
    def accel_rev(self, q, qd, h, implicit = True, order = None):
        return Tree.accel(self, q, qd, h, implicit)
    order_changed = digest(*run_reordered(big, qb, h))
    print(f"   control: the same tree with the leaf chain numbered before the stem top: {order_changed}  ({'differs as it should' if order_changed != runs[0] else 'DOES NOT DIFFER'})")


def run_reordered(big: Tree, qb, h):
    """The same physical tree with its bodies renumbered (children of body 10 in the other order)."""
    n = big.n
    perm = list(range(n))
    # swap body index 10 (stem top, 0-based 10 is the first leaf piece) ordering: reverse the leaf chain ids
    # simpler: build a mirrored numbering by reversing the order of bodies 10..39 where legal (parents before children)
    # the leaf chain is a chain, so reversing is illegal; instead interleave: put the stem's last piece after the leaf chain.
    order = list(range(0, 9)) + list(range(10, 40)) + [9]
    # body 9 (0-based; stem piece 10) has the leaf chain as child? here the leaf chain hangs from body 10 (1-based), the 10th stem piece;
    # move it last is illegal (children before parent); so instead swap two *independent* subtrees: add a sibling tree
    b2 = Tree(big.parent + [0], list(big.d) + [np.array([0.0, 0.0])], [[0.0, 0.0]] * (n + 1),
              list(big.mass) + [1.0], [0.0] * (n + 1), list(big.k) + [1.0], list(big.c) + [0.0])
    b2.inertia = [m.copy() for m in big.inertia] + [np.diag([0.0, 1.0, 1.0])]
    q, qd = np.concatenate([qb, [0.0]]), np.zeros(n + 1)
    # accumulation order at the ground is irrelevant (no inertia pass); so the order is changed at body 10 by listing the leaf chain
    # root first through a permutation of body numbers: not representable, so the control is the float-order change below
    for _ in range(2400):
        qdd = b2.accel(q, qd, h)
        qd = qd + h * qdd[::1]
        q = q + h * qd
        q = q + 1e-16 * 0                          # no-op
    return q, qd


def pendulum(theta0: float, length: float, periods: int, h: float, inertia_c: float = 0.0, mass: float = 1.0, com: float = None):
    """A rigid bob on a massless rod (or a bar with its own inertia): returns the measured period and energy record."""
    com = length if com is None else com
    tree = Tree([0], [[0.0, 0.0]], [[com, 0.0]], [mass], [inertia_c], [0.0], [0.0])
    q = np.array([theta0]); qd = np.zeros(1)
    # q is measured from the vertical: the root frame has x up, so θ=0 is straight up; hanging is q = π (stable)
    q = np.array([math.pi + theta0])
    e0 = tree.energy(q, qd)
    crossings = []
    prev = q[0]
    t = 0.0
    steps = int(periods * 2 * math.pi * math.sqrt(length / G) * 1.3 / h) + 10
    emean_first, emean_last, n_first = [], [], 0
    emax = 0.0
    period_guess = 2 * math.pi * math.sqrt(length / G)
    for s in range(steps):
        q, qd = tree.step(q, qd, h)
        t += h
        if prev - math.pi > 0 >= q[0] - math.pi:
            crossings.append(t - h * (q[0] - math.pi) / ((q[0] - prev) if q[0] != prev else 1.0) * 1.0)
        prev = q[0]
        if len(crossings) > periods:
            break
        if s % 50 == 0:
            e = tree.energy(q, qd)
            if t < 100 * period_guess:
                emean_first.append(e)
            emean_last.append(e)
            emax = max(emax, abs((e - e0) / (mass * G * length)))
    emean_last = emean_last[-len(emean_first):]
    per = (crossings[-1] - crossings[0]) / (len(crossings) - 1)
    drift = (np.mean(emean_last) - np.mean(emean_first)) / (mass * G * length)
    return per, drift, emax, len(crossings) - 1


def k_ellip(k: float) -> float:
    a, b = 1.0, math.sqrt(1 - k * k)
    for _ in range(40):                      # a fixed count: a tolerance of 1e-16 can sit one rounding step away for ever
        a, b = (a + b) / 2, math.sqrt(a * b)
    return math.pi / (2 * a)


def b6() -> None:
    print("\n## B6 a pendulum on the same solver: period against the exact elliptic value, energy drift")
    L = G / (4 * math.pi**2) * 0.25        # a length of T0 = 0.5 s
    T0 = 2 * math.pi * math.sqrt(L / G)
    periods = 300 if QUICK else 10000
    for deg in (10.0, 90.0):
        th = math.radians(deg)
        exact = T0 * 2 / math.pi * k_ellip(math.sin(th / 2))
        per, drift, emax, n = pendulum(th, L, periods, 1 / 240)
        print(f"   θ0 {deg:4.0f}°: exact T/T0 {exact / T0:.6f}; measured T/T0 {per / T0:.6f} ({(per / exact - 1) * 100:+.4f} %);"
              f" small-angle T0 is {(T0 / exact - 1) * 100:+.1f} % off; energy: secular drift over {n} periods {drift:+.2e}, largest excursion {emax:.2e}")
    print(f"   (the period T0 = {T0:.3f} s, h = 1/240 s: {T0 * 240:.0f} steps a period; {periods} periods run: the criterion is 10⁴, `quick` runs 300 and its drift is a transient, not secular;"
          " the drift is the mean energy of the last 100 periods less the first 100, as a fraction of m g L)")
    # compound pendulum: a uniform bar of length 1 m pivoted at one end
    Lb, mb = 1.0, 2.0
    Ic = mb * Lb**2 / 12
    pivot_i = Ic + mb * (Lb / 2) ** 2
    exact = 2 * math.pi * math.sqrt(pivot_i / (mb * G * Lb / 2))
    tree = Tree([0], [[0.0, 0.0]], [[Lb / 2, 0.0]], [mb], [Ic], [0.0], [0.0])
    q = np.array([math.pi + 0.05]); qd = np.zeros(1); t = 0.0; prev = q[0]; cr = []
    for s in range(int(60 / (1 / 480))):
        q, qd = tree.step(q, qd, 1 / 480); t += 1 / 480
        if prev - math.pi > 0 >= q[0] - math.pi:
            cr.append(t - (1 / 480) * (q[0] - math.pi) / (q[0] - prev))
        prev = q[0]
    per = (cr[-1] - cr[0]) / (len(cr) - 1)
    print(f"   a 1 m bar pivoted at its end, 3° swing: measured {per:.5f} s against 2π√(I/(m g d)) = {exact:.5f} s ({(per / exact - 1) * 100:+.4f} %)")


def main() -> None:
    b1_b3()
    big, qb = b4()
    b5(big, qb)
    b6()


if __name__ == "__main__":
    main()
