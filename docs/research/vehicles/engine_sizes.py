"""How big is each vehicle effect at a tower, in radians, read by the real engine?

Run (about 3 minutes; builds and runs a throwaway test in cav-core):   python -I engine_sizes.py > engine_sizes.out.txt
Re-analyse the committed engine results (about 2 s):                    python -I engine_sizes.py --from-results

Criteria, written before measuring (the note's section 1):
  MATTERS  an effect that reaches >= 250 urad (S6's per-shot noise) at some range D in 1..100 m.
  AUDIT    reaches >= 1e-6 rad (S6's default population tolerance) but stays under 250 urad.
  LOOK     stays under 1e-6 rad at every D from 1 m.
Road frame: vehicle at lateral distance D from the tower, road along x; the tower base is 9.5 m above the road (so the
interferometers, 5 m apart, are centred 12 m above it). 'Broadside' is heading 0, 'end-on' is heading 90 degrees.
Every number is the engine's `Reader::read` gradiometer channel (arms integrated through their flight), through
`engine_probe.rs`, not the quasi-static `model.reading` (which the note's section 5 shows is wrong in the near field).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import classes as C
import engine as EN
import model as M

DS = [1, 2, 3, 5, 10, 20, 30, 50, 100]
NOISE = 250e-6
TOL = 1e-6
HEADINGS = (0.0, math.pi / 2)
KEYS = {
    "hatchback (VW Golf VIII 1.5 TSI)": "hatch", "saloon (Toyota Camry XV70 2.5)": "saloon", "SUV (Toyota RAV4 2.0 FWD)": "suv",
    "battery-electric hatchback (VW ID.3 Pro 62 kWh)": "ev", "van (empty)": "van", "bus (empty)": "bus0", "bus (60 passengers)": "bus60",
    "rigid lorry (laden 18 t)": "rigid", "artic lorry (44 t)": "artic", "motorbike + rider": "moto", "bicycle + rider": "bike",
}
HATCH_K, RIGID_K = "hatchback (VW Golf VIII 1.5 TSI)", "rigid lorry (laden 18 t)"


def cloud(parts, D, heading=0.0, mutate=None, dz=0.0):
    """Sample points of a vehicle with its centre of mass at (0, D), after `mutate(points, masses, groups, centre)`."""
    p, m, g = M.assemble(parts)
    c = (p * m[:, None]).sum(axis=0) / m.sum()
    if mutate is not None:
        p = mutate(p, m, np.array(g), c)
    q = M.rotate_z(p - np.array([c[0], c[1], 0.0]), heading) + np.array([0.0, D, dz])
    return q, m


def point(parts, D, dx=0.0, dy=0.0, dz=0.0):
    pr = M.exact_properties(parts)
    return np.array([[dx, D + dy, pr["centre"][2] + dz]]), np.array([pr["mass"]])


def line(name, vals, note=""):
    print(f"{name:<48s} " + "  ".join(f"{v:9.2e}" for v in vals) + f"  {note}")


def header(title):
    print(f"\n== {title}")
    print(f"{'D (m) ->':<48s} " + "  ".join(f"{d:9d}" for d in DS))


def reach(vals):
    top = max(abs(v) for v in vals)
    return "MATTERS" if top >= NOISE else ("AUDIT" if top >= TOL else "LOOK")


def far(vals, thr):
    ok = [d for d, v in zip(DS, vals) if abs(v) >= thr]
    return max(ok) if ok else 0


def report(name, vals, note=""):
    line(name, vals, f"[{reach(vals)}; >=1e-6 to D={far(vals, TOL)}, >=250u to D={far(vals, NOISE)}] {note}")
    return vals


def classes():
    cars = {s.name: C.fit(s)[1] for s in (C.HATCH, C.SALOON, C.SUV, C.EV_HATCH)}
    cars.update({"van (empty)": C.van(), "bus (empty)": C.bus(), "bus (60 passengers)": C.bus(60), RIGID_K: C.rigid_lorry(),
                 "artic lorry (44 t)": C.artic_lorry(), "motorbike + rider": C.motorbike(), "bicycle + rider": C.bicycle()})
    return cars


def extent(parts):
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for q in parts:
        c = np.array(q.centre)
        h = np.array(q.size) / 2 if isinstance(q, M.Box) else np.array([q.radius, q.width / 2, q.radius])
        lo, hi = np.minimum(lo, c - h), np.maximum(hi, c + h)
    return hi - lo


def tilt_mutate(axis, ang, pivot_z):
    def f(p, m, g, c):
        q = p.copy()
        sel = g == "sprung"
        q[sel] = M.tilt(p[sel], axis, ang, np.array([c[0], 0.0, pivot_z]))
        return q
    return f


def oscillation(parts, D, axis, amp, pivot_z, hz):
    """Per-point motion strings: the sprung parts rock about `axis` (first order in the angle `amp`, rad) at `hz`."""
    p, m = cloud(parts, D)
    _, _, g = M.assemble(parts)
    c = (M.assemble(parts)[0] * m[:, None]).sum(axis=0) / m.sum()
    rel = M.assemble(parts)[0] - np.array([c[0], 0.0, pivot_z])
    motion = []
    for r, grp in zip(rel, g):
        if grp != "sprung":
            motion.append("s")
            continue
        d = np.array([0.0, -r[2], r[1]]) if axis == "roll" else np.array([r[2], 0.0, -r[0]])
        a = np.linalg.norm(d) * amp
        motion.append("s" if a < 1e-12 else f"o {d[0] / np.linalg.norm(d):.6f} {d[1] / np.linalg.norm(d):.6f} {d[2] / np.linalg.norm(d):.6f} {a:.8f} {hz} 0.0")
    return p, m, motion


def analyse(eng: EN.Engine):
    cls = classes()
    print(f"C_PHASE k_eff T^2 = {M.C_PHASE:.4e} rad per m/s^2; IFO separation {M.IFO_SEP} m; the engine's own read, arms integrated")
    sig = {}
    header("0. The signal itself: |engine reading| of the full layout, broadside, rad")
    for name, parts in cls.items():
        k = KEYS[name]
        sig[name] = [eng.read(f"sig_{k}_D{D}", *cloud(parts, D))[0] for D in DS]
        line(name[:48], [abs(v) for v in sig[name]], f"mass {M.exact_properties(parts)['mass']:.0f} kg")

    header("1. Shape against a point mass at the centre of mass: |layout - point|, worst of broadside and end-on, rad")
    ratios = {}
    for name, parts in cls.items():
        k = KEYS[name]
        vals, rat = [], []
        for D in DS:
            pt = eng.read(f"pt_{k}_D{D}", *point(parts, D))[0]
            b = eng.read(f"sig_{k}_D{D}", *cloud(parts, D))[0]
            e = eng.read(f"sig90_{k}_D{D}", *cloud(parts, D, math.pi / 2))[0]
            vals.append(max(abs(b - pt), abs(e - pt)))
            rat.append(max(abs(b - pt), abs(e - pt)) / abs(pt))
        report(name[:48], vals)
        ratios[name] = rat
    print("  as a fraction of the point mass's own reading:")
    for name, rat in ratios.items():
        line("  " + name[:46], rat)

    header("2. A box of the same mass and outer size centred on the true centre of mass, against the layout, rad")
    for name in (HATCH_K, "SUV (Toyota RAV4 2.0 FWD)", RIGID_K, "artic lorry (44 t)", "bus (60 passengers)"):
        parts, k = cls[name], KEYS[name]
        pr = M.exact_properties(parts)
        box = [M.Box("box", pr["mass"], tuple(pr["centre"]), tuple(extent(parts)))]
        vals = []
        for D in DS:
            d = []
            for i, h in enumerate(HEADINGS):
                lay = eng.read(f"sig{'' if i == 0 else '90'}_{k}_D{D}", *cloud(parts, D, h))[0]
                d.append(abs(lay - eng.read(f"box_{k}_h{i}_D{D}", *cloud(box, D, h))[0]))
            vals.append(max(d))
        report(name[:48], vals)

    header("3. The centre of mass wrong by 5 cm and by 20 cm in one axis (a rigid shift, so a point mass shifts the same): worst axis, rad")
    for name in (HATCH_K, RIGID_K):
        parts, k = cls[name], KEYS[name]
        for s in (0.05, 0.20):
            vals = []
            for D in DS:
                base = eng.read(f"pt_{k}_D{D}", *point(parts, D))[0]
                w = 0.0
                for ax in range(3):
                    sh = [0.0, 0.0, 0.0]
                    sh[ax] = s
                    w = max(w, abs(eng.read(f"cg_{k}_{ax}_{int(s * 100)}_D{D}", *point(parts, D, *sh))[0] - base))
                vals.append(w)
            report(f"{name[:30]} shifted {s * 100:.0f} cm", vals)

    header("4. The hatchback's shell stretched 10 % about its centre, the centre of mass held (so only the shape and inertia change), rad")
    s = C.HATCH
    kn, parts0 = C.fit(s)
    parts1 = C.build(s, kn[0], kn[1], kn[2] * 1.10)
    p0, p1 = M.exact_properties(parts0), M.exact_properties(parts1)
    print(f"  Iyy {p0['iyy']:.0f} -> {p1['iyy']:.0f} kg m^2 ({(p1['iyy'] / p0['iyy'] - 1) * 100:+.1f} %); centre moves {np.linalg.norm(p1['centre'] - p0['centre']) * 100:.1f} cm before holding it")
    hold = p0["centre"][2] - p1["centre"][2]
    vals = []
    for D in DS:
        d = []
        for i, h in enumerate(HEADINGS):
            a = eng.read(f"stretch0_h{i}_D{D}", *cloud(parts0, D, h))[0]
            b = eng.read(f"stretch1_h{i}_D{D}", *cloud(parts1, D, h, dz=hold))[0]
            d.append(abs(a - b))
        vals.append(max(d))
    report("hatchback, +10 % shell length, centre held", vals)

    header("5. Wheel spin, through the flight (a point of the wheel's own mass on a circle; peak-to-peak over 24 phases), rad")
    for label, parts, key, dm, rr, v in (
        ("car wheel, 60 g imbalance, 13 m/s", cls[HATCH_K], "car", 0.060, 0.316, 13.0),
        ("car wheel, 60 g imbalance, 1 m/s", cls[HATCH_K], "car1", 0.060, 0.316, 1.0),
        ("lorry wheel, 400 g imbalance, 25 m/s", cls[RIGID_K], "lorry", 0.400, 0.50, 25.0),
        ("lorry wheel, 400 g imbalance, 1 m/s", cls[RIGID_K], "lorry1", 0.400, 0.50, 1.0),
    ):
        vals = []
        for D in DS:
            wheel = [q for q in parts if isinstance(q, M.Wheel)][0]
            pr = M.exact_properties(parts)
            c = np.array(wheel.centre) - np.array([pr["centre"][0], pr["centre"][1], 0.0]) + np.array([0.0, D, 0.0])
            pts, ms = c[None, :], np.array([dm])
            r = eng.read(f"spin_{key}_D{D}", pts, ms, phases=24, motion=[f"c {rr} {v / (2 * math.pi * rr):.6f} 0.0"])
            vals.append(r.max() - r.min())
        report(label, vals)
    print("  (the same imbalance quasi-statically, the wheel stopped at 24 angles: the upper bound the flight average reduces)")
    for label, parts, key, dm, rr in (("car 60 g", cls[HATCH_K], "car", 0.060, 0.316), ("lorry 400 g", cls[RIGID_K], "lorry", 0.400, 0.50)):
        vals = []
        for D in DS:
            wheel = [q for q in parts if isinstance(q, M.Wheel)][0]
            pr = M.exact_properties(parts)
            c = np.array(wheel.centre) - np.array([pr["centre"][0], pr["centre"][1], 0.0]) + np.array([0.0, D, 0.0])
            r = eng.read(f"spinstop_{key}_D{D}", c[None, :], np.array([dm]), phases=24, motion=[f"c {rr} 0.0 0.0"])
            vals.append(r.max() - r.min())
        report(label + ", stopped wheel, 24 angles", vals)

    print("\n  Voxelised wheel (cells of the wheel's own mass on a lattice that turns with the wheel; engine, 24 angles over a full turn)")
    print("  pitch (cm)  sub  cells   peak-to-peak at D=3 m   at D=10 m   (rad, spurious)")
    voxel = {}
    for pitch in (0.40, 0.20, 0.10, 0.05, 0.025):
        for sub in (1, 3):
            r_, w_, mass = 0.31, 0.20, 21.0
            n = int(math.ceil(r_ / pitch)) + 1
            ed = np.arange(-n, n) * pitch + pitch / 2
            ny = max(2, int(math.ceil(w_ / pitch)) + 1)
            cx, cy, cz = np.meshgrid(ed, (np.arange(ny) - (ny - 1) / 2) * pitch, ed, indexing="ij")
            cells = np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=1)
            off = ((np.arange(sub) + 0.5) / sub - 0.5) * pitch
            inside = np.zeros(len(cells))
            for ox in off:
                for oy in off:
                    for oz in off:
                        q = cells + np.array([ox, oy, oz])
                        inside += (q[:, 0] ** 2 + q[:, 2] ** 2 <= r_ * r_) & (np.abs(q[:, 1]) <= w_ / 2)
            inside /= sub**3
            keep = inside > 0
            mm = mass * inside[keep] / inside[keep].sum()
            pts = cells[keep]
            rho = np.hypot(pts[:, 0], pts[:, 2])
            phi = np.arctan2(pts[:, 2], pts[:, 0])
            res = []
            for D in (3, 10):
                centre = np.array([0.0, D, r_])
                p = np.tile(centre, (len(pts), 1))
                p[:, 1] += pts[:, 1]
                motion = [f"c {rho[i]:.6f} 0.0 {phi[i]:.6f}" for i in range(len(pts))]
                v = eng.read(f"voxel_{int(pitch * 1000)}_{sub}_D{D}", p, mm, phases=24, motion=motion)
                res.append(v.max() - v.min())
            voxel[(pitch, sub)] = res
            print(f"  {pitch * 100:8.2f}  {sub:3d}  {keep.sum():6d}   {res[0]:.2e}              {res[1]:.2e}")
    for sub in (1, 3):
        print(f"  sub {sub}: artefact at D = 3 m by pitch 40, 20, 10, 5, 2.5 cm: " + ", ".join(f"{voxel[(p, sub)][0]:.1e}" for p in (0.40, 0.20, 0.10, 0.05, 0.025)))
    print("  axisymmetric wheel, analytic cylinder: exactly zero by construction (a turn leaves the density unchanged)")
    c2 = 299_792_458.0**2
    for r in (2.0, 10.0):
        J = 4 * 1.0 * 30.0
        a = M.G * J / (c2 * r**3) * 4.0
        print(f"  gravitomagnetic acceleration, J = {J:.0f} kg m^2/s, r = {r:.0f} m, atom speed 4 m/s: {a:.1e} m/s^2 -> phase {a * M.C_PHASE:.1e} rad (order of magnitude)")

    header("6. Roll and pitch held through the flight (sprung parts turned about the pivot height shown), rad |tilted - level|")
    cases = [
        ("hatchback, roll 1.5 deg (0.4 g), pivot 0.10 m", HATCH_K, "roll", math.radians(1.5), 0.10),
        ("hatchback, pitch 1.0 deg (0.5 g braking), pivot 0 m", HATCH_K, "pitch", math.radians(1.0), 0.0),
        ("SUV, roll 3 deg, pivot 0.15 m", "SUV (Toyota RAV4 2.0 FWD)", "roll", math.radians(3.0), 0.15),
        ("bus (60 pass.), roll 2 deg, pivot 0.4 m", "bus (60 passengers)", "roll", math.radians(2.0), 0.4),
        ("rigid lorry (laden), roll 4 deg, pivot 0.5 m", RIGID_K, "roll", math.radians(4.0), 0.5),
        ("artic lorry, roll 3 deg, pivot 0.6 m", "artic lorry (44 t)", "roll", math.radians(3.0), 0.6),
        ("motorbike + rider, lean 30 deg, pivot 0 m", "motorbike + rider", "roll", math.radians(30.0), 0.0),
    ]
    for label, name, axis, ang, zp in cases:
        parts, k = cls[name], KEYS[name]
        vals = []
        for D in DS:
            level = eng.read(f"sig_{k}_D{D}", *cloud(parts, D))[0]
            vals.append(max(abs(eng.read(f"tilt_{k}_{axis}_{'p' if sg > 0 else 'n'}_D{D}", *cloud(parts, D, mutate=tilt_mutate(axis, sg * ang, zp)))[0] - level) for sg in (1, -1)))
        report(label, vals)
    print("  pivot-height sensitivity of the held roll (the same angle, the pivot moved by +-0.1 m):")
    for label, name, ang, zp in (("hatchback roll 1.5 deg", HATCH_K, math.radians(1.5), 0.10), ("rigid lorry roll 4 deg", RIGID_K, math.radians(4.0), 0.5)):
        parts, k = cls[name], KEYS[name]
        for dz in (-0.1, 0.1):
            vals = []
            for D in DS:
                level = eng.read(f"sig_{k}_D{D}", *cloud(parts, D))[0]
                vals.append(abs(eng.read(f"tiltpiv_{k}_{int(dz * 10)}_D{D}", *cloud(parts, D, mutate=tilt_mutate("roll", ang, zp + dz)))[0] - level))
            line(f"{label}, pivot {zp + dz:.2f} m", vals)
    print("  the same roll as an oscillation (first order in the angle, 8 phases, peak departure from level):")
    for label, name, ang, zp, hz in (("hatchback roll 1.5 deg at 1.2 Hz", HATCH_K, math.radians(1.5), 0.10, 1.2), ("rigid lorry roll 4 deg at 0.8 Hz", RIGID_K, math.radians(4.0), 0.5, 0.8)):
        parts, k = cls[name], KEYS[name]
        vals = []
        for D in DS:
            p, m, motion = oscillation(parts, D, "roll", ang, zp, hz)
            r = eng.read(f"rollosc_{k}_D{D}", p, m, phases=8, motion=motion)
            level = eng.read(f"sig_{k}_D{D}", *cloud(parts, D))[0]
            vals.append(np.abs(r - level).max())
        report(label, vals)

    header("7. Sprung bounce of 1 cm: held, and as a 1.2 Hz oscillation through the flight (8 phases), rad")
    for name in (HATCH_K, RIGID_K):
        parts, k = cls[name], KEYS[name]
        def up(p, m, g, c):
            q = p.copy()
            q[g == "sprung", 2] += 0.01
            return q
        vals = [abs(eng.read(f"bounce_{k}_D{D}", *cloud(parts, D, mutate=up))[0] - eng.read(f"sig_{k}_D{D}", *cloud(parts, D))[0]) for D in DS]
        report(name[:30] + " held 1 cm", vals)
        vals = []
        for D in DS:
            p, m = cloud(parts, D)
            _, _, g = M.assemble(parts)
            motion = ["o 0 0 1 0.01 1.2 0.0" if gr == "sprung" else "s" for gr in g]
            r = eng.read(f"bounceosc_{k}_D{D}", p, m, phases=8, motion=motion)
            vals.append(np.abs(r - eng.read(f"sig_{k}_D{D}", *cloud(parts, D))[0]).max())
        report(name[:30] + " 1 cm at 1.2 Hz", vals)

    header("8. Fuel, occupants")
    parts = cls[HATCH_K]
    base = [eng.read(f"sig_hatch_D{D}", *cloud(parts, D))[0] for D in DS]
    shifted = [(M.Box(q.name, q.mass, (q.centre[0] + 0.05, q.centre[1], q.centre[2]), q.size, q.group) if q.name == "fuel" else q) for q in parts]
    report("fuel 33 kg moved 5 cm along (slosh, fill level)", [abs(eng.read(f"fuel_D{D}", *cloud(shifted, D))[0] - b) for D, b in zip(DS, base)])
    lor = cls[RIGID_K]
    sh = [(M.Box(q.name, q.mass, (q.centre[0] + 0.10, q.centre[1], q.centre[2]), q.size, q.group) if q.name == "payload" else q) for q in lor]
    report("rigid lorry: 10.65 t of liquid payload moved 10 cm", [abs(eng.read(f"tanker_D{D}", *cloud(sh, D))[0] - eng.read(f"sig_rigid_D{D}", *cloud(lor, D))[0]) for D in DS], "(a part-filled tanker)")
    for label, key, extra in (("one more 75 kg passenger on the rear seat", "pax", 75.0), ("adult mass 68 vs 75 kg (7 kg driver)", "adult", 7.0)):
        occ = list(parts) + [M.Box("extra", extra, (-0.42 * 2.636 - 0.85, 0.35, 0.8), (0.4, 0.4, 0.6), "sprung")]
        report(label, [abs(eng.read(f"{key}_D{D}", *cloud(occ, D))[0] - b) for D, b in zip(DS, base)])
    drv = [(M.Box(q.name, q.mass, (q.centre[0], q.centre[1] + 0.05, q.centre[2]), q.size, q.group) if q.name.startswith("driver trunk") else q) for q in parts]
    report("driver's trunk (33 kg) leans 5 cm sideways", [abs(eng.read(f"lean_D{D}", *cloud(drv, D))[0] - b) for D, b in zip(DS, base)])

    header("9. The path (a 1,240 kg point at 0.55 m; passes at 13 m/s, peak over the flight)")
    z0 = 0.55
    pt = lambda D, x=0.0: (np.array([[x, D, z0]]), np.array([1240.0]))  # noqa: E731
    static = [eng.read(f"path_static_D{D}", *pt(D))[0] for D in DS]
    line("static point at closest approach |reading|", [abs(v) for v in static])
    qs = [M.reading(*pt(D), ifo_mid=12.0) for D in DS]
    line("  the quasi-static estimate of the same point", [abs(v) for v in qs])
    line("  engine / quasi-static (signed: <0 means opposite signs)", [a / b for a, b in zip(static, qs)])
    pk = [eng.pass_(f"pass_D{D}", 1240.0, float(D), z0, 13.0, -5.0, 3.0) for D in DS]
    line("moving 13 m/s: peak |reading| over the pass", [p[0] for p in pk])
    line("braking to rest at x=-5 m at 3 m/s^2: max difference", [p[1] for p in pk], f"[{reach([p[1] for p in pk])}]")
    report("lane position wrong by 1 m (static)", [abs(eng.read(f"lane_D{D}", *pt(D + 1.0))[0] - s) for D, s in zip(DS, static)])
    report("along-road position wrong by 1 m, at closest approach", [abs(eng.read(f"along_D{D}", *pt(D, 1.0))[0] - s) for D, s in zip(DS, static)])


    header("10. Sampling: the same effects with 64 points per box (n = 4) against the 8-point rule used above, relative change")
    for name in (HATCH_K, RIGID_K):
        parts, k = cls[name], KEYS[name]
        sig8, sig64, sh8, sh64 = [], [], [], []
        for D in DS:
            p8, m8 = cloud(parts, D)
            q64, m64, _ = (lambda a, b, c: (a, b, c))(*(lambda pm: (pm[0], pm[1], None))(_cloud64(parts, D)))
            s8 = eng.read(f"sig_{k}_D{D}", p8, m8)[0]
            s64 = eng.read(f"sig64_{k}_D{D}", q64, m64)[0]
            pt1 = eng.read(f"pt_{k}_D{D}", *point(parts, D))[0]
            sig8.append(s8)
            sig64.append(s64)
            sh8.append(s8 - pt1)
            sh64.append(s64 - pt1)
        line(name[:30] + " signal, 64 vs 8 pts", [abs(b / a - 1) for a, b in zip(sig8, sig64)])
        line(name[:30] + " shape effect, 64 vs 8 pts", [abs(b / a - 1) for a, b in zip(sh8, sh64)])


def _cloud64(parts, D):
    p, m, _ = M.assemble(parts, 4)
    c = (p * m[:, None]).sum(axis=0) / m.sum()
    return p - np.array([c[0], c[1], 0.0]) + np.array([0.0, D, 0.0]), m


def main():
    use = "--from-results" in sys.argv
    eng = EN.Engine(use)
    if not use:
        with open("/dev/null", "w") as null:
            old, sys.stdout = sys.stdout, null
            try:
                analyse(eng)
            finally:
                sys.stdout = old
        print(f"{len(eng.todo)} scenarios; running the engine ...", file=sys.stderr)
        eng.run()
    analyse(eng)


if __name__ == "__main__":
    main()
