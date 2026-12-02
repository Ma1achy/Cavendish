"""How big is each vehicle effect at a tower, in radians? Run: python -I vehicle_sizes.py > vehicle_sizes.out.txt

Needs numpy and scipy. Criteria (written before measuring, the note's section 1):
  MATTERS  an effect that reaches >= 250 urad (S6's per-shot noise) at some range D in 1..100 m.
  AUDIT    reaches >= 1e-6 rad (S6's default population tolerance) but stays under 250 urad.
  LOOK     stays under 1e-6 rad at every D from 1 m.
Tower at the origin, interferometers 5 m apart centred 12 m above the road (Carlton and McCabe's h); the vehicle
at lateral distance D on a road along x. 'Broadside' is heading 0 (long axis along the road), 'end-on' is
heading 90 degrees. The reading is `model.reading` (quasi-static; see model.py for what that leaves out).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import classes as C
import model as M

IFO_MID = 12.0
DS = [1, 2, 3, 5, 10, 20, 30, 50, 100]
NOISE = 250e-6
TOL = 1e-6


def world(parts, D, heading=0.0, n=3, mutate=None, ifo=IFO_MID):
    """Reading of the vehicle with its centre at (0, D), after `mutate(points, masses, groups, centre)`."""
    p, m, g = M.assemble(parts, n)
    c = (p * m[:, None]).sum(axis=0) / m.sum()
    if mutate is not None:
        p = mutate(p, m, np.array(g), c)
    q = p - np.array([c[0], c[1], 0.0])
    q = M.rotate_z(q, heading) + np.array([0.0, D, 0.0])
    return M.reading(q, m, ifo_mid=ifo)


def point_reading(parts, D, ifo=IFO_MID):
    pr = M.exact_properties(parts)
    pt, mt = M.point(pr["mass"], np.array([0.0, D, pr["centre"][2]]))
    return M.reading(pt, mt, ifo_mid=ifo)


def line(name, vals, note=""):
    cells = "  ".join(f"{v:9.2e}" for v in vals)
    print(f"{name:<46s} {cells}  {note}")


def header(title):
    print(f"\n== {title}")
    print(f"{'D (m) ->':<46s} " + "  ".join(f"{d:9d}" for d in DS))


def reach(vals):
    """The classification of an effect from its |size| over DS."""
    top = max(abs(v) for v in vals)
    return "MATTERS" if top >= NOISE else ("AUDIT" if top >= TOL else "LOOK")


def far_limit(vals, thr):
    """Largest D in DS where |effect| >= thr (0 if none)."""
    ok = [d for d, v in zip(DS, vals) if abs(v) >= thr]
    return max(ok) if ok else 0


def report(name, vals, note=""):
    line(name, vals, f"[{reach(vals)}; >=1e-6 to D={far_limit(vals, TOL)}, >=250u to D={far_limit(vals, NOISE)}] {note}")


def main():
    print(f"C_PHASE k_eff T^2 = {M.C_PHASE:.4e} rad per m/s^2; IFO separation {M.IFO_SEP} m; IFO mid {IFO_MID} m")
    cars = {}
    for s in (C.HATCH, C.SALOON, C.SUV, C.EV_HATCH):
        k, parts = C.fit(s)
        cars[s.name] = parts
    classes = dict(cars)
    classes["van (empty)"] = C.van()
    classes["bus (empty)"] = C.bus()
    classes["bus (60 passengers)"] = C.bus(60)
    classes["rigid lorry (laden 18 t)"] = C.rigid_lorry()
    classes["artic lorry (44 t)"] = C.artic_lorry()
    classes["motorbike + rider"] = C.motorbike()
    classes["bicycle + rider"] = C.bicycle()

    header("0. The signal itself: |reading| of the full layout, broadside, rad")
    for name, parts in classes.items():
        line(name[:46], [abs(world(parts, D)) for D in DS], f"mass {M.exact_properties(parts)['mass']:.0f} kg")

    header("1. Shape against a point mass at the centre of mass: |layout - point|, worst of broadside and end-on, rad")
    for name, parts in classes.items():
        vals = []
        for D in DS:
            pt = point_reading(parts, D)
            vals.append(max(abs(world(parts, D, h) - pt) for h in (0.0, math.pi / 2)))
        report(name[:46], vals)

    header("2. A box of the same mass and outer size, centred on the true centre of mass, against the layout, rad")
    for name in ("hatchback (VW Golf VIII 1.5 TSI)", "SUV (Toyota RAV4 2.0 FWD)", "rigid lorry (laden 18 t)", "artic lorry (44 t)", "bus (60 passengers)"):
        parts = classes[name]
        p, m, _ = M.assemble(parts, 3)
        lo, hi = p.min(axis=0), p.max(axis=0)
        pr = M.exact_properties(parts)
        size = hi - lo
        box = [M.Box("box", pr["mass"], tuple(pr["centre"]), tuple(size))]
        vals = [max(abs(world(parts, D, h) - world(box, D, h)) for h in (0.0, math.pi / 2)) for D in DS]
        report(name[:46], vals)

    header("3. The centre of mass wrong by 5 cm and by 20 cm (vertical, lateral, along): worst, rad")
    for name in ("hatchback (VW Golf VIII 1.5 TSI)", "rigid lorry (laden 18 t)"):
        parts = classes[name]
        for dxy in (0.05, 0.20):
            vals = []
            for D in DS:
                base = world(parts, D, 0.0)
                w = 0.0
                for ax in range(3):
                    def mv(p, m, g, c, ax=ax, d=dxy):
                        q = p.copy()
                        q[:, ax] += d
                        return q
                    w = max(w, abs(world(parts, D, 0.0, mutate=mv) - base))
                vals.append(w)
            report(f"{name[:30]} shifted {dxy * 100:.0f} cm", vals)

    header("4. Layout against the published inertia: the hatchback's shell stretched 10 % about its centre (centre held), rad")
    s = C.HATCH
    k, parts0 = C.fit(s)
    k2 = (k[0], k[1], k[2] * 1.10)
    parts1 = C.build(s, *k2)
    c0 = M.exact_properties(parts0)["centre"]
    c1 = M.exact_properties(parts1)["centre"]
    p0 = M.exact_properties(parts0)
    p1 = M.exact_properties(parts1)
    print(f"  Iyy {p0['iyy']:.0f} -> {p1['iyy']:.0f} kg m^2 ({(p1['iyy'] / p0['iyy'] - 1) * 100:+.1f} %); centre moves {np.linalg.norm(c1 - c0) * 100:.1f} cm")
    vals = [max(abs(world(parts0, D, h) - world(parts1, D, h)) for h in (0.0, math.pi / 2)) for D in DS]
    report("hatchback, +10 % shell length", vals, "(includes the centre's small move)")

    header("5. Wheel spin")
    # (a) an axisymmetric wheel spun about its axis leaves the density unchanged: exactly zero by construction.
    # (b) an imbalance: 60 g at r = 0.31 m (car) and 400 g at r = 0.5 m (lorry), one wheel, a whole turn.
    for label, parts, dm, rr, wheel_name in (
        ("car wheel, 60 g imbalance", classes["hatchback (VW Golf VIII 1.5 TSI)"], 0.060, 0.31, "wheel 0"),
        ("lorry wheel, 400 g imbalance", classes["rigid lorry (laden 18 t)"], 0.400, 0.50, "lorry wheel 0L0"),
    ):
        vals = []
        for D in DS:
            wp = [q for q in parts if q.name == wheel_name][0]
            lo = []
            for ang in np.linspace(0, 2 * math.pi, 24, endpoint=False):
                pt = np.array(wp.centre) + rr * np.array([math.cos(ang), 0.0, math.sin(ang)])
                p, m, _ = M.assemble(parts, 3)
                c = (p * m[:, None]).sum(axis=0) / m.sum()
                q = np.vstack([p - np.array([c[0], c[1], 0.0]), (pt - np.array([c[0], c[1], 0.0]))[None]])
                mm = np.concatenate([m, [dm]])
                lo.append(M.reading(M.rotate_z(q, 0.0) + np.array([0.0, D, 0.0]), mm, ifo_mid=IFO_MID))
            vals.append(max(lo) - min(lo))
        report(label + ", peak-to-peak", vals)
    # (c) the lattice: a voxelised wheel (cell masses from sub-sampled coverage, total mass kept). The read turns the body's own
    # tree exactly (S6), so the lattice turns WITH the wheel: the cells stay put in the body frame and their centres are rotated.
    for pitch in (0.05, 0.0125):
        r, w, mass = 0.31, 0.20, 21.0
        n = int(math.ceil(r / pitch)) + 1
        edges = np.arange(-n, n) * pitch + pitch / 2
        sub = 3
        off = ((np.arange(sub) + 0.5) / sub - 0.5) * pitch
        cx, cy, cz = np.meshgrid(edges, np.arange(-2, 2) * pitch + pitch / 2, edges, indexing="ij")
        cells = np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=1)
        inside = np.zeros(len(cells))
        for ox in off:
            for oy in off:
                for oz in off:
                    q = cells + np.array([ox, oy, oz])
                    inside += (q[:, 0] ** 2 + q[:, 2] ** 2 <= r * r) & (np.abs(q[:, 1]) <= w / 2)
        inside /= sub**3
        keep = inside > 0
        mm = mass * inside[keep] / inside[keep].sum()
        res = []
        for D in (3, 10):
            vs = []
            for ang in np.linspace(0, math.pi / 2, 24, endpoint=False):
                ca, sa = math.cos(ang), math.sin(ang)
                pts = cells[keep].copy()
                x, z = pts[:, 0].copy(), pts[:, 2].copy()
                pts[:, 0], pts[:, 2] = ca * x - sa * z, sa * x + ca * z
                pts = pts + np.array([0.0, D, r])
                vs.append(M.reading(pts, mm, ifo_mid=IFO_MID))
            res.append(max(vs) - min(vs))
        print(f"  voxel wheel, pitch {pitch * 100:.2f} cm, turned a quarter turn: peak-to-peak {res[0]:.2e} rad at D=3, {res[1]:.2e} at D=10 (spurious)")
    print("  axisymmetric wheel, analytic cylinder: 0 by construction (density is unchanged by the turn)")
    # gravitomagnetic: g_gm ~ G J / (c^2 r^3) * v for J = 4 wheels * I * omega
    c2 = 299_792_458.0**2
    J = 4 * 1.0 * 30.0
    for r in (2.0, 10.0):
        a = M.G * J / (c2 * r**3) * 4.0
        print(f"  gravitomagnetic acceleration, J = {J:.0f} kg m^2/s, r = {r:.0f} m, atom speed 4 m/s: {a:.1e} m/s^2 -> phase {a * M.C_PHASE:.1e} rad (order of magnitude)")

    header("6. Pitch and roll: the sprung parts turned about the roll/pitch axis, rad (|tilted - level|)")
    cases = [
        ("hatchback, roll 1.5 deg (0.4 g)", "hatchback (VW Golf VIII 1.5 TSI)", "roll", math.radians(1.5), 0.10),
        ("hatchback, pitch 1.0 deg (0.5 g braking)", "hatchback (VW Golf VIII 1.5 TSI)", "pitch", math.radians(1.0), 0.0),
        ("SUV, roll 3 deg", "SUV (Toyota RAV4 2.0 FWD)", "roll", math.radians(3.0), 0.15),
        ("bus (60 pass.), roll 2 deg", "bus (60 passengers)", "roll", math.radians(2.0), 0.4),
        ("rigid lorry (laden), roll 4 deg", "rigid lorry (laden 18 t)", "roll", math.radians(4.0), 0.5),
        ("artic lorry, roll 3 deg", "artic lorry (44 t)", "roll", math.radians(3.0), 0.6),
        ("motorbike + rider, lean 30 deg", "motorbike + rider", "roll", math.radians(30.0), 0.0),
    ]
    for label, key, axis, ang, zp in cases:
        parts = classes[key]
        def tiltf(p, m, g, c, axis=axis, ang=ang, zp=zp):
            q = p.copy()
            sel = g == "sprung"
            piv = np.array([c[0], 0.0, zp])
            q[sel] = M.tilt(p[sel], axis, ang, piv)
            return q
        vals = []
        for D in DS:
            # the tilt is toward the tower for the worst sign; take the larger of both signs
            d = []
            for sg in (1, -1):
                def tf(p, m, g, c, sg=sg):
                    q = p.copy()
                    sel = g == "sprung"
                    q[sel] = M.tilt(p[sel], axis, sg * ang, np.array([c[0], 0.0, zp]))
                    return q
                d.append(abs(world(parts, D, 0.0, mutate=tf) - world(parts, D, 0.0)))
            vals.append(max(d))
        report(label, vals)

    header("7. Sprung bounce, 1 cm amplitude at 1.2 Hz (instantaneous peak, no averaging over the 1.46 s flight), rad")
    for name in ("hatchback (VW Golf VIII 1.5 TSI)", "rigid lorry (laden 18 t)"):
        parts = classes[name]
        def up(p, m, g, c):
            q = p.copy()
            q[g == "sprung", 2] += 0.01
            return q
        vals = [abs(world(parts, D, 0.0, mutate=up) - world(parts, D, 0.0)) for D in DS]
        report(name[:30] + " bounce 1 cm", vals)

    header("8. Fuel and occupants")
    parts = classes["hatchback (VW Golf VIII 1.5 TSI)"]
    for label, dx_ in (("fuel 33 kg moved 5 cm along (slosh/ fill level)", 0.05),):
        def sl(p, m, g, c):
            return p
        # the fuel is one named box: rebuild parts with it shifted
        shifted = [
            (M.Box(q.name, q.mass, (q.centre[0] + dx_, q.centre[1], q.centre[2]), q.size, q.group) if q.name == "fuel" else q)
            for q in parts
        ]
        vals = [abs(world(shifted, D, 0.0) - world(parts, D, 0.0)) for D in DS]
        report(label, vals)
    # tanker: 20 t of liquid moved 10 cm
    lor = classes["rigid lorry (laden 18 t)"]
    shifted = [(M.Box(q.name, q.mass, (q.centre[0] + 0.10, q.centre[1], q.centre[2]), q.size, q.group) if q.name == "payload" else q) for q in lor]
    vals = [abs(world(shifted, D, 0.0) - world(lor, D, 0.0)) for D in DS]
    report("rigid lorry: 10.65 t of liquid payload moved 10 cm", vals, "(a part-filled tanker; the factor is 10.65 t x 10 cm)")
    for label, extra in (("one more 75 kg passenger on the rear seat", 75.0), ("adult mass 68 vs 75 kg (7 kg driver)", 7.0)):
        occ = list(parts) + [M.Box("extra", extra, (-0.42 * 2.636 - 0.85, 0.35, 0.8), (0.4, 0.4, 0.6), "sprung")]
        vals = [abs(world(occ, D, 0.0) - world(parts, D, 0.0)) for D in DS]
        report(label, vals)
    drv = [(M.Box(q.name, q.mass, (q.centre[0], q.centre[1] + 0.05, q.centre[2]), q.size, q.group) if q.name.startswith("driver trunk") else q) for q in parts]
    vals = [abs(world(drv, D, 0.0) - world(parts, D, 0.0)) for D in DS]
    report("driver's trunk (33 kg) leans 5 cm sideways", vals)

    header("9. The path: the passing car's centre of mass, hatchback 1,240 kg")
    mass = 1240.0
    def pr(D, x, zc=0.55):
        pt, mt = M.point(mass, np.array([x, D, zc]))
        return M.reading(pt, mt, ifo_mid=IFO_MID)
    vals = [abs(pr(D + 1.0, 0.0) - pr(D, 0.0)) for D in DS]
    report("lane position wrong by 1 m", vals)
    vals = [abs(pr(D, 1.0) - pr(D, 0.0)) for D in DS]
    report("along-road position wrong by 1 m, at closest approach", vals)
    # braking to a stop 15 m before closest approach versus holding 13 m/s: the same car 2 s earlier
    for D in (10, 20):
        t = np.linspace(-6, 6, 241)
        x_const = 13.0 * t
        a = 3.0
        ts = 13.0 / a
        x_stop = -5.0
        x_at_ts = x_stop - 0.5 * a * ts * ts
        xb = np.where(t < -ts, x_at_ts + 13.0 * (t + ts), np.where(t < 0, x_stop - 0.5 * a * t * t, x_stop))
        r_const = np.array([pr(D, x) for x in x_const])
        r_brake = np.array([pr(D, x) for x in xb])
        print(f"  D={D:3d} m: constant 13 m/s vs braking to rest at x = -5 m at 3 m/s^2: largest difference {np.abs(r_const - r_brake).max():.2e} rad (peak reading {np.abs(r_const).max():.2e})")


if __name__ == "__main__":
    main()
