"""CPU audit for docs/research/audio.md, part B: a voxel room's traced decay against Sabine and Eyring.
numpy only; about 2 minutes; deterministic (seeded).

What is traced: energy particles ("rays") leave an omnidirectional source, fly through a voxel grid by an exact
Amanatides-Woo DDA (the same hierarchy-free walk as the engine's `voxel/ray.rs`, single level), and at each solid
face lose the fraction `alpha` of their energy and leave specularly (probability 1 - s) or by Lambert's cosine
law (probability s, s the scattering coefficient).  Air absorption removes exp(-m d) of the energy over a path d.
Two readings: (i) the energy still flying at time t, summed over all particles (equals the room's energy, so its
slope is the room's decay, no receiver needed) and (ii) a spherical receiver of radius 0.5 m, whose energy
histogram (time of each segment's passage, weighted by the energy and the path inside the sphere) is
Schroeder-integrated and fitted over -5 to -25 dB (T20 x 3), the way a room measurement is read.

Criteria, written BEFORE running:
 B1 Diffuse (s = 1) empty room, alpha in {0.05, 0.10, 0.20, 0.30, 0.50}: the traced T60 from reading (i) is within
    5 % of Eyring (and for alpha <= 0.10 of Sabine too).  Reading (ii) within 10 % of reading (i).
    Control arms (must fail): at alpha = 0.5 Sabine is more than 25 % off the traced value (so the test can tell
    the two formulas apart); a tracer that subtracts alpha as an amplitude (energy factor (1 - alpha)^2)
    is more than 25 % off at alpha 0.2.
 B2 Air absorption: with ISO 9613-1 m at 4 kHz, 20 C, 70 % the traced 1/T60 rises by 13.8 m (per dB/ (10 lg e)) ... i.e.
    traced 1/T60 = Eyring 1/T60 + c m / ... : criterion: traced T60 within 5 % of the Eyring formula with the 4 m V term.
 B3 Specular-only (s = 0) in the same empty box: how far from Eyring (reported; the diffuse assumption's cost).
 B4 Voxel discretisation: the same room as voxels of 0.5 m, 0.25 m, 0.125 m (walls one voxel thick; the air volume
    changes by the wall's thickness only through placement): T60 within 5 % at every pitch (a 0.5 m pitch loses
    nothing in a box).  With a 'furniture' block the Sabine/Eyring surface is S_total: traced within 8 % of Eyring.
Everything is exact arithmetic of the formulas; the only error is the random sample (N rays, seed fixed).
"""
import math, time
import numpy as np

C = 343.2
CHORDS = []   # wall-to-wall chord lengths of the sixth to eighth flights (the first hits are weighted by solid angle, not area: mean 5.43 m at flight 2, 5.16 at flight 4, against 4V/S = 5.11) (a renewal sample), filled by trace()


def build_room(size, pitch, thickness=1, obstacle=None):
    """Voxel grid with a one-voxel-thick shell of solid around an air box of `size` metres.  Returns (solid, origin)."""
    n = [int(round(s / pitch)) + 2 * thickness for s in size]
    solid = np.zeros(n, dtype=bool)
    solid[:thickness] = solid[-thickness:] = True
    solid[:, :thickness] = solid[:, -thickness:] = True
    solid[:, :, :thickness] = solid[:, :, -thickness:] = True
    if obstacle is not None:
        lo, hi = obstacle
        solid[tuple(slice(thickness + int(round(a / pitch)), thickness + int(round(b / pitch))) for a, b in zip(lo, hi))] = True
    return solid


def surface_and_volume(solid, pitch):
    """Air volume and the area of air-solid faces (what Sabine's S means) from the voxel grid itself."""
    air = ~solid
    V = air.sum() * pitch ** 3
    S = 0
    for ax in range(3):
        a = np.swapaxes(air, 0, ax)
        S += (a[1:] != a[:-1]).sum()
    return V, S * pitch ** 2


def trace(solid, pitch, alpha, s, N, T_end, m_air=0.0, seed=1, src=None, rec=None, rec_r=0.5, dt_bin=0.005, quality_energy_floor=1e-9):
    rng = np.random.default_rng(seed)
    shape = np.array(solid.shape)
    nb = int(T_end / dt_bin)
    hist_total = np.zeros(nb)           # energy flying, per time bin (sum over particles of energy * time spent)
    hist_rec = np.zeros(nb)             # receiver: energy * path length inside the sphere (per bin)
    pos = np.tile(np.array(src, float), (N, 1))
    v = rng.normal(size=(N, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
    E = np.full(N, 1.0 / N)
    t = np.zeros(N)
    alive = np.ones(N, bool)
    steps = 0
    while alive.any():
        idx = np.nonzero(alive)[0]
        p, d, e, tt = pos[idx], v[idx], E[idx], t[idx]
        # DDA to the first solid voxel face (voxel coordinates in pitch units)
        q = p / pitch
        cell = np.floor(q).astype(np.int64)
        with np.errstate(divide="ignore"):
            inv = 1.0 / d
        stepv = np.where(d > 0, 1, -1)
        nxt = np.where(d > 0, cell + 1, cell)
        tmax = (nxt - q) * inv
        tdelta = np.abs(inv)
        tcur = np.zeros(len(idx))
        hit = np.zeros(len(idx), bool); normal_axis = np.zeros(len(idx), int)
        act = np.ones(len(idx), bool)
        while act.any():
            ai = np.nonzero(act)[0]
            ax = np.argmin(tmax[ai], axis=1)
            tcur[ai] = tmax[ai, ax]
            cell[ai, ax] += stepv[ai, ax]
            tmax[ai, ax] += tdelta[ai, ax]
            c = cell[ai]
            inside = np.all((c >= 0) & (c < shape), axis=1)
            sol = np.zeros(len(ai), bool)
            sol[inside] = solid[c[inside, 0], c[inside, 1], c[inside, 2]]
            sol |= ~inside
            hit[ai[sol]] = True; normal_axis[ai[sol]] = ax[sol]
            act[ai[sol]] = False
        if 6 <= steps + 1 <= 8: CHORDS.append(tcur * pitch)
        dist = tcur * pitch              # distance flown to the face (tcur is in voxel units of the unit-direction param)
        # receiver: energy x path inside the sphere along the segment p -> p + d dist
        if rec is not None:
            rc = np.array(rec) - p
            tc = np.clip(np.einsum("ij,ij->i", rc, d), 0, dist)
            dmin2 = np.sum((rc - tc[:, None] * d) ** 2, axis=1)
            half = np.sqrt(np.maximum(rec_r ** 2 - dmin2, 0.0))
            tin = np.clip(tc - half, 0, dist); tout = np.clip(tc + half, 0, dist)
            chord = tout - tin
            tm = tt + (tin + tout) / 2 / C
            ok = (chord > 0) & (tm < T_end)
            np.add.at(hist_rec, (tm[ok] / dt_bin).astype(int), (e * np.exp(-m_air * (tin + tout) / 2) * chord)[ok])
        # total energy: add the energy-time integral over the segment, distributed over the bins it spans
        t0 = tt; t1 = tt + dist / C
        e0 = e; e1 = e * np.exp(-m_air * dist)
        b0 = np.minimum((t0 / dt_bin).astype(int), nb - 1); b1 = np.minimum((t1 / dt_bin).astype(int), nb - 1)
        # accumulate as mid-point samples of the segment, 4 samples a segment is enough for bins of 5 ms vs ~15 ms segments
        for k in range(4):
            f = (k + 0.5) / 4
            tk = t0 + f * (t1 - t0); ek = e0 * (e1 / e0) ** f
            bk = (tk / dt_bin).astype(int); okk = bk < nb
            np.add.at(hist_total, bk[okk], (ek * (t1 - t0) / 4 / dt_bin)[okk])
        # advance to the face
        pos_new = p + d * dist[:, None]
        t_new = t1
        e_new = e1 * (1.0 - alpha)
        # normal and reflection
        axn = normal_axis
        nrm = np.zeros_like(d); nrm[np.arange(len(idx)), axn] = -stepv[np.arange(len(idx)), axn]   # points into the room
        spec = d.copy(); spec[np.arange(len(idx)), axn] *= -1
        # Lambert direction about the normal
        u1, u2 = rng.random(len(idx)), rng.random(len(idx))
        r = np.sqrt(u1); ph = 2 * np.pi * u2
        a_ax = (axn + 1) % 3; b_ax = (axn + 2) % 3
        lam = np.zeros_like(d)
        lam[np.arange(len(idx)), a_ax] = r * np.cos(ph); lam[np.arange(len(idx)), b_ax] = r * np.sin(ph)
        lam += nrm * np.sqrt(1 - u1)[:, None]
        use_lam = rng.random(len(idx)) < s
        d_new = np.where(use_lam[:, None], lam, spec)
        # step back into air by a hair so the next DDA starts in an air cell
        pos_new = pos_new + nrm * 1e-9 * pitch + 1e-12
        pos[idx], v[idx], E[idx], t[idx] = pos_new, d_new, e_new, t_new
        alive[idx] = (t_new < T_end) & (e_new > quality_energy_floor / N)
        steps += 1
    return hist_total, hist_rec, dt_bin


def t60_from_curve(level_db, dt, lo, hi):
    """Fit a line to level_db between `lo` and `hi` dB below the start and return the time for 60 dB."""
    L = level_db - level_db[0]
    sel = (L <= lo) & (L >= hi)
    t = np.arange(len(L)) * dt
    k = np.polyfit(t[sel], L[sel], 1)[0]
    return -60.0 / k


def sabine(V, S, a, m=0.0): return 0.161 * V / (S * a + 4 * m * V)
def eyring(V, S, a, m=0.0): return 0.161 * V / (-S * math.log(1 - a) + 4 * m * V)


def run_case(size, pitch, alpha, s, N, m_air=0.0, obstacle=None, seed=1, label=""):
    solid = build_room(size, pitch, obstacle=obstacle)
    V, S = surface_and_volume(solid, pitch)
    o = pitch
    src = (o + size[0] * 0.3 + 0.013, o + size[1] * 0.4 + 0.007, o + size[2] * 0.5 + 0.011)
    rec = (o + size[0] * 0.65, o + size[1] * 0.6, o + size[2] * 0.4)
    Tend = 3.0
    ht, hr, dt = trace(solid, pitch, alpha, s, N, Tend, m_air=m_air, seed=seed, src=src, rec=rec)
    # (i) total energy decay: smooth by 10 bins, start from the first bin after the direct burst
    lt = 10 * np.log10(np.maximum(np.convolve(ht, np.ones(5) / 5, mode="same"), 1e-30))
    i0 = int(0.02 / dt)
    t_total = t60_from_curve(lt[i0:], dt, -3.0, -30.0)
    # (ii) receiver: Schroeder backward integral
    sch = np.cumsum(hr[::-1])[::-1]
    ls = 10 * np.log10(np.maximum(sch, 1e-30))
    t_rec = t60_from_curve(ls, dt, -5.0, -25.0) if sch.max() > 0 else float("nan")
    return V, S, t_total, t_rec


def main():
    t0 = time.time()
    size = (10.0, 8.0, 6.0)
    N = 20000
    print(f"B1  room {size} m, pitch 0.25 m, N = {N}, diffuse walls (s = 1)")
    print("    alpha     V m3    S m2   T60 traced(i)  receiver(ii)   Sabine   Eyring   (i)/Eyring  (i)/Sabine")
    res = {}
    for a in (0.05, 0.10, 0.20, 0.30, 0.50):
        V, S, tt, tr = run_case(size, 0.25, a, 1.0, N)
        res[a] = (V, S, tt, tr)
        print(f"    {a:5.2f}  {V:7.1f}  {S:6.1f}  {tt:11.3f}  {tr:12.3f}  {sabine(V, S, a):8.3f} {eyring(V, S, a):8.3f}   {tt / eyring(V, S, a):8.3f}   {tt / sabine(V, S, a):8.3f}")
    V, S, tt, tr = res[0.5]
    # B1b: why the traced value sits above Eyring: the free path between wall hits is not a constant.  For a renewal
    # process with chord times tau and loss factor (1 - alpha) per hit, the energy decays as exp(gamma t) with
    # E[(1 - alpha) exp(-gamma tau)] = 1 (Eyring takes tau = mean).  Solved with the traced chord sample.
    ch = np.concatenate(CHORDS) / C
    print(f"B1b chord sample: {len(ch)} chords, mean {ch.mean() * C:.3f} m (4V/S = {4 * 480 / 376:.3f} m), std/mean {ch.std() / ch.mean():.3f}")
    for a in (0.05, 0.10, 0.20, 0.30, 0.50):
        lo, hi = 0.0, 200.0
        for _ in range(100):
            g = (lo + hi) / 2           # decay rate in 1/s, energy ~ exp(-g t)
            if (1 - a) * np.mean(np.exp(g * ch)) > 1: hi = g
            else: lo = g
        T_ren = 60.0 / (10 * math.log10(math.e) * g)
        print(f"    alpha {a:.2f}: renewal-equation T60 {T_ren:.3f}  traced(i) {res[a][2]:.3f}  ratio {res[a][2] / T_ren:.3f}")
    # control 1 at 0.5 and 0.7
    V, S, tt7, _ = run_case(size, 0.25, 0.70, 1.0, N)
    print(f"B1 control 1b: at alpha 0.7 Sabine {sabine(V, S, 0.7):.3f} vs traced {tt7:.3f}: {sabine(V, S, 0.7) / tt7 - 1:+.1%}; Eyring {eyring(V, S, 0.7):.3f}: {eyring(V, S, 0.7) / tt7 - 1:+.1%}")
    print(f"B1 control 1: at alpha 0.5 Sabine is {sabine(V, S, 0.5) / tt - 1:+.1%} from the traced value (must exceed 25 %)")
    # control 2: amplitude-style loss (energy factor (1 - alpha)^2) at alpha 0.2 == energy alpha' = 1 - (1 - 0.2)^2 = 0.36
    V, S, tt2, _ = run_case(size, 0.25, 1 - 0.8 ** 2, 1.0, N)
    print(f"B1 control 2: amplitude-style loss at alpha 0.2 gives T60 {tt2:.3f} against Eyring {eyring(V, S, 0.2):.3f}: {tt2 / eyring(V, S, 0.2) - 1:+.1%} (must exceed 25 % in magnitude)")
    # B2 air absorption at 4 kHz, 20 C 70 %: alpha dB/m -> energy m in 1/m = alpha_dB/(10 log10 e)
    m4k = 0.023086 / (10 * math.log10(math.e))       # ISO 9613-1, 4 kHz, 20 C, 70 %: 23.086 dB/km (audio_air.py)
    V, S, tt, tr = run_case(size, 0.25, 0.10, 1.0, N, m_air=m4k)
    print(f"B2  m = {m4k:.5f} 1/m (energy) at 4 kHz: traced T60 {tt:.3f}; Eyring with 4mV {eyring(V, S, 0.10, m4k):.3f}; without {eyring(V, S, 0.10):.3f}; ratio traced/with {tt / eyring(V, S, 0.10, m4k):.3f}")
    # B3 specular only
    V, S, tt, tr = run_case(size, 0.25, 0.20, 0.0, N)
    print(f"B3  specular-only (s = 0), alpha 0.2: T60 {tt:.3f} vs Eyring {eyring(V, S, 0.2):.3f}: {tt / eyring(V, S, 0.2) - 1:+.1%}; receiver {tr:.3f}")
    V, S, tt, tr = run_case(size, 0.25, 0.20, 0.1, N)
    print(f"B3b s = 0.1, alpha 0.2: T60 {tt:.3f} vs Eyring {eyring(V, S, 0.2):.3f}: {tt / eyring(V, S, 0.2) - 1:+.1%}")
    # B4 pitch and obstacle
    for pitch in (0.5, 0.25, 0.125):
        V, S, tt, tr = run_case(size, pitch, 0.20, 1.0, 10000)
        print(f"B4  pitch {pitch:5.3f}: V {V:.1f} S {S:.1f} T60 {tt:.3f} Eyring {eyring(V, S, 0.2):.3f} ratio {tt / eyring(V, S, 0.2):.3f}")
    obst = ((3.0, 2.0, 0.0), (5.0, 4.0, 2.0))
    V, S, tt, tr = run_case(size, 0.25, 0.20, 1.0, 10000, obstacle=obst)
    print(f"B4  with a 2 x 2 x 2 m block: V {V:.1f} S {S:.1f} T60 {tt:.3f} Eyring {eyring(V, S, 0.2):.3f} ratio {tt / eyring(V, S, 0.2):.3f}")
    print(f"elapsed {time.time() - t0:.0f} s")


main()
