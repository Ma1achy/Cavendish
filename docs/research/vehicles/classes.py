"""Vehicle classes as sums of parts, with the sources of every number (see docs/research/vehicles.md).

Frame: x forward, y left, z up, origin on the road under the FRONT axle centre line, on the mid-line.
Units: m, kg. A 'spec' holds the published numbers; `build` lays the parts out; `fit` moves three
shell knobs so the published axle split, centre height and pitch inertia come out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import least_squares

import model as M
import nhtsa as N

PETROL_KG_PER_L = 0.74  # density of petrol, kg/L (0.72-0.77; memory, not verified)

# Argonne GREET 2020 (Kelly & Winjobi), mid-size car, share of the 3,054 lb dry components (read).
SHARE = {
    "biw": 0.224, "engine": 0.083, "trans": 0.063, "wheels": 0.074, "susp_f": 0.053, "susp_r": 0.048,
    "brakes": 0.039, "driveshaft": 0.025, "steering": 0.016, "fuel_sys": 0.012, "exhaust": 0.021,
    "seats_f": 0.030, "seats_r": 0.017, "glass": 0.016, "doors": 0.081,
}
SHARE["rest"] = 1.0 - sum(SHARE.values())  # interior trim, instrument panel, electrics, HVAC, bumpers


@dataclass(frozen=True)
class CarSpec:
    name: str
    kerb: float  # kg, with a 75 kg driver, fluids, 90 % fuel (the makers' EU definition)
    wb: float
    track: float
    length: float
    width: float
    height: float
    front_oh: float  # front overhang, m (estimated where not published)
    tyre_r: float
    tank_l: float = 50.0
    battery_kg: float = 0.0  # a battery-electric car: pack mass, under the floor between the axles
    motor_kg: float = 0.0
    motor_at_rear: bool = False
    # published targets, for the fit
    front_frac: float = 0.60
    h_cg: float = 0.55
    ky_over_wb: float = 0.47  # pitch radius of gyration over wheelbase
    sources: str = ""


def occupant(mass: float, hip: tuple[float, float, float], name: str = "driver") -> list:
    """A seated adult from de Leva 1996 segment fractions (male, secondary): head, trunk, thighs, shanks, arms.

    `hip` is the hip joint (x, y, z). Trunk stands 0.50 m, thighs run 0.43 m forward, shanks drop 0.43 m.
    """
    f = {"head": 0.0694, "trunk": 0.4346, "thigh": 2 * 0.1416, "shank": 2 * 0.0433, "foot": 2 * 0.0137, "arm": 2 * (0.0271 + 0.0162 + 0.0061)}
    x, y, z = hip
    return [
        M.Box(f"{name} head", mass * f["head"], (x, y, z + 0.50 + 0.12), (0.18, 0.15, 0.23), "sprung"),
        M.Box(f"{name} trunk", mass * f["trunk"], (x, y, z + 0.25), (0.25, 0.40, 0.50), "sprung"),
        M.Box(f"{name} thighs", mass * f["thigh"], (x + 0.22, y, z), (0.43, 0.36, 0.15), "sprung"),
        M.Box(f"{name} shanks", mass * f["shank"], (x + 0.43, y, z - 0.22), (0.12, 0.30, 0.43), "sprung"),
        M.Box(f"{name} feet", mass * f["foot"], (x + 0.55, y, z - 0.40), (0.26, 0.30, 0.10), "sprung"),
        M.Box(f"{name} arms", mass * f["arm"], (x + 0.30, y, z + 0.30), (0.45, 0.50, 0.15), "sprung"),
    ]


def build(s: CarSpec, dx: float = 0.0, zs: float = 1.0, ls: float = 1.0, fuel: float = 0.9, driver: float = 75.0) -> list:
    """Lay a car's parts out. dx, zs, ls are the fit knobs: shell shift (m), shell height scale, shell length scale."""
    bev = s.battery_kg > 0
    fuel_kg = 0.0 if bev else fuel * s.tank_l * PETROL_KG_PER_L
    fluids = 12.0 if bev else 22.0
    battery_motor = s.battery_kg + s.motor_kg
    dry = s.kerb - driver - fuel_kg - fluids - battery_motor  # the Argonne components, less the powertrain we place by hand
    if bev:
        dry = dry / (1 - SHARE["engine"] - SHARE["trans"] - SHARE["exhaust"] - SHARE["fuel_sys"])  # no engine, gearbox, exhaust, tank
        dry_scale = dry
    else:
        dry_scale = dry
    sh = {k: v * dry_scale for k, v in SHARE.items()}
    wb, tr, W, H, L = s.wb, s.track, s.width, s.height, s.length
    x_mid = -wb / 2 + (s.front_oh - (L - wb - s.front_oh)) / 2  # mid-point of the body, m
    lo, hi = -wb - (L - wb - s.front_oh), s.front_oh  # rear and front ends of the body
    xb = lambda a: x_mid + dx + (a - x_mid) * ls  # shell x: shift and scale  # noqa: E731
    gc = 0.15  # ground clearance of the floor, m
    belt = 0.62 * H
    parts: list = []
    wm = sh["wheels"] / 4
    for i, (x, y) in enumerate([(0, tr / 2), (0, -tr / 2), (-wb, tr / 2), (-wb, -tr / 2)]):
        parts.append(M.Wheel(f"wheel {i}", wm, (x, y, s.tyre_r), s.tyre_r, 0.20, "unsprung"))
    # shell: body-in-white, doors, glass, rest. Heights scaled by zs about the ground.
    zc = lambda z: z * zs  # noqa: E731
    parts += [
        M.Box("floor and lower body", 0.60 * sh["biw"] + 0.5 * sh["rest"], (xb((lo + hi) / 2), 0, zc((gc + belt) / 2)), ((hi - lo) * ls, W * 0.96, zc(belt - gc)), "sprung"),
        M.Box("roof and pillars", 0.40 * sh["biw"], (xb(x_mid - 0.1), 0, zc((belt + H) / 2)), (0.55 * L * ls, W * 0.85, zc(H - belt)), "sprung"),
        M.Box("glass", sh["glass"], (xb(x_mid - 0.1), 0, zc((belt + H) / 2)), (0.5 * L * ls, W * 0.9, zc(H - belt) * 0.95), "sprung"),
        M.Box("doors left", sh["doors"] / 2, (xb(-wb * 0.45), W / 2 - 0.08, zc(0.62 * (belt + gc) / 1.0)), (0.6 * wb * ls, 0.12, zc(belt - gc) * 0.9), "sprung"),
        M.Box("doors right", sh["doors"] / 2, (xb(-wb * 0.45), -W / 2 + 0.08, zc(0.62 * (belt + gc) / 1.0)), (0.6 * wb * ls, 0.12, zc(belt - gc) * 0.9), "sprung"),
        M.Box("bumpers, dash, trim", 0.5 * sh["rest"], (xb(hi - 0.45), 0, zc(0.55)), (0.9 * ls, W * 0.9, zc(0.5)), "sprung"),
        M.Box("front seats", sh["seats_f"], (-0.42 * wb, 0, 0.55), (0.55, 1.35, 0.35), "sprung"),
        M.Box("rear seat", sh["seats_r"], (-0.42 * wb - 0.85, 0, 0.55), (0.5, 1.35, 0.35), "sprung"),
        M.Box("front suspension, brakes, steering", sh["susp_f"] + 0.5 * sh["brakes"] + sh["steering"], (0.0, 0, 0.30), (0.5, tr * 0.9, 0.25), "unsprung"),
        M.Box("rear suspension, brakes", sh["susp_r"] + 0.5 * sh["brakes"], (-wb, 0, 0.30), (0.5, tr * 0.9, 0.25), "unsprung"),
        M.Box("driveshafts", sh["driveshaft"], (-wb / 2, 0, 0.28), (wb * 0.8, 0.3, 0.20), "sprung"),
        M.Box("fluids", fluids, (-0.1, 0, 0.45), (0.7, 0.5, 0.5), "sprung"),
    ]
    if not bev:
        parts += [
            M.Box("engine", sh["engine"], (-0.12, 0, 0.55), (0.65, 0.70, 0.60), "sprung"),
            M.Box("gearbox", sh["trans"], (-0.12, 0.45, 0.45), (0.40, 0.35, 0.40), "sprung"),
            M.Box("exhaust", sh["exhaust"], (-wb * 0.65, 0, 0.22), (wb * 1.0, 0.2, 0.15), "sprung"),
            M.Box("fuel tank (empty)", sh["fuel_sys"], (-wb + 0.55, 0, 0.30), (0.7, 0.75, 0.22), "sprung"),
            M.Box("fuel", fuel_kg, (-wb + 0.55, 0, 0.30), (0.7, 0.75, 0.22), "sprung"),
        ]
    else:
        pack_len, pack_w = wb - 0.5, tr - 0.35
        parts += [
            M.Box("battery pack", s.battery_kg, (-wb / 2, 0, 0.30), (pack_len, pack_w, 0.14), "sprung"),
            M.Box("motor and inverter", s.motor_kg, (-wb if s.motor_at_rear else 0.0, 0, 0.38), (0.5, 0.5, 0.4), "sprung"),
        ]
    parts += occupant(driver, (-0.42 * wb, -0.35, 0.45))
    return parts


def targets_gap(s: CarSpec, parts: list) -> np.ndarray:
    p = M.exact_properties(parts)
    a = -p["centre"][0]  # front axle to centre, m
    return np.array([
        (1 - a / s.wb) - s.front_frac,
        (p["centre"][2] - s.h_cg) / s.h_cg,
        (np.sqrt(p["iyy"] / p["mass"]) / s.wb - s.ky_over_wb) / s.ky_over_wb,
    ])


def fit(s: CarSpec) -> tuple[tuple[float, float, float], list]:
    f = lambda k: targets_gap(s, build(s, *k))  # noqa: E731
    r = least_squares(f, x0=[0.0, 1.0, 1.0], bounds=([-0.6, 0.6, 0.6], [0.6, 1.5, 1.5]))
    return tuple(r.x), build(s, *r.x)


def _spec(name, group, kerb, wb, track, length, width, height, front_oh, tyre_r, tank_l=50.0, **kw):
    """A car whose front-fraction and height targets are the NHTSA class means (`nhtsa.targets`: the CLASS, not the model) and whose pitch
    target is the 16-row regression's `sqrt(c_yy)` (what test V1 names as the regressed target)."""
    t = N.targets(group)
    return CarSpec(name, kerb, wb, track, length, width, height, front_oh, tyre_r, tank_l, front_frac=kw.pop("front_frac", t["front"]),
                   h_cg=kw.pop("h_cg", t["h_roof"] * height), ky_over_wb=kw.pop("ky_over_wb", N.pitch_target()), **kw)


HATCH = _spec("hatchback (VW Golf VIII 1.5 TSI)", "compact", 1240, 2.636, 1.549, 4.284, 1.789, 1.456, 0.84, 0.316, 50)
SALOON = _spec("saloon (Toyota Camry XV70 2.5)", "car", 1517, 2.825, 1.585, 4.880, 1.840, 1.445, 0.95, 0.33, 60)
SUV = _spec("SUV (Toyota RAV4 2.0 FWD)", "suv", 1585, 2.690, 1.600, 4.600, 1.855, 1.690, 0.90, 0.35, 55)
# The battery-electric car: NO measured target exists (no EV inertia or CG height found), so front fraction and height are ASSUMED.
EV_HATCH = _spec("battery-electric hatchback (VW ID.3 Pro 62 kWh)", "car", 1737, 2.770, 1.542, 4.261, 1.809, 1.568, 0.84, 0.33, 0,
                 battery_kg=400.0, motor_kg=90.0, motor_at_rear=True, front_frac=0.48, h_cg=0.52)
# The held-out car: the NCAC 2010 Yaris. Its dimensions below are from memory of the model (assumed, not read), its mass is the NCAC test mass;
# NONE of its measured numbers (front fraction 0.597, h 0.558 m, inertia 1498 / 1647 / 388) is a target: the targets are the compact-class means.
YARIS = _spec("Toyota Yaris 2010 (NCAC, held out)", "compact", 1078, 2.54, 1.47, 3.89, 1.695, 1.50, 0.80, 0.29, 42)
YARIS_MEASURED = {"mass": 1078.0, "front": 0.597, "h": 0.558, "iyy": 1498.0, "izz": 1647.0, "ixx": 388.0}


# ---------------------------------------------------------------------------------------------
# Classes laid out by hand from published masses (no fit: too few published targets).
# Every number marked "assumed" has no source read; the note lists them.
# ---------------------------------------------------------------------------------------------


def _wheels(prefix: str, xs: list[float], track: float, mass: float, r: float, width: float, dual: bool = False) -> list:
    out = []
    for i, x in enumerate(xs):
        for side in (1, -1):
            ys = [side * track / 2] if not dual else [side * (track / 2 + 0.15), side * (track / 2 - 0.15)]
            for j, y in enumerate(ys):
                out.append(M.Wheel(f"{prefix} wheel {i}{'L' if side > 0 else 'R'}{j}", mass, (x, y, r), r, width, "unsprung"))
    return out


def van(payload: float = 0.0) -> list:
    """Ford Transit L2H2 (3.5 t GVW). Kerb 2,118 kg minimum (Vanaways sheet, secondary); load box 3.083 x 1.784 x 1.886 m,
    wheelbase 3.30 m (Vans Direct, read); engine 2.0 diesel ~170 kg, gearbox 60 kg, tank 70 L: all assumed."""
    wb = 3.30
    p = [
        M.Box("cab and front body", 430, (0.1, 0, 1.2), (2.0, 1.95, 1.7), "sprung"),
        M.Box("load box shell", 440, (-wb / 2 - 0.45, 0, 1.45), (3.1, 1.95, 1.9), "sprung"),
        M.Box("floor and chassis rails", 280, (-wb / 2 - 0.2, 0, 0.55), (4.6, 1.5, 0.2), "sprung"),
        M.Box("engine", 170, (0.4, 0, 0.7), (0.7, 0.7, 0.7), "sprung"),
        M.Box("gearbox", 60, (-0.15, 0, 0.55), (0.6, 0.4, 0.4), "sprung"),
        M.Box("axles, suspension, brakes", 280, (0.0, 0, 0.4), (0.6, 1.7, 0.4), "unsprung"),
        M.Box("rear axle", 140, (-wb, 0, 0.4), (0.6, 1.7, 0.4), "unsprung"),
        M.Box("fuel (full)", 52, (-1.9, 0, 0.35), (0.8, 0.5, 0.25), "sprung"),
        M.Box("fluids, battery, exhaust, seats", 180, (-0.9, 0, 0.8), (1.6, 1.4, 0.5), "sprung"),
        *occupant(75, (-0.5, -0.35, 0.6)),
    ] + _wheels("van", [0.0, -wb], 1.7, 24.0, 0.34, 0.225)
    if payload:
        p.append(M.Box("payload", payload, (-wb / 2 - 0.45, 0, 0.65 + 0.35), (3.0, 1.7, 0.7), "sprung"))
    return p


def bus(passengers: int = 0) -> list:
    """Volvo 7900 Electric 12 m: 12.11 x 2.55 x 3.30 m, wheelbase 6.00 m, unladen 13,167 kg (198 kWh), GVW 19,500 kg
    (Volvo data sheet, read). Packs 609 kg each (read), two here, on the roof and at the rear (assumed positions)."""
    wb = 6.0
    p = [
        M.Box("body shell and floor", 4300, (-wb / 2 - 0.2, 0, 1.55), (12.0, 2.5, 3.0), "sprung"),
        M.Box("chassis, axles and suspension (front)", 1300, (0.0, 0, 0.45), (0.8, 2.2, 0.5), "unsprung"),
        M.Box("rear portal axle, motor, brakes", 2000, (-wb, 0, 0.5), (1.0, 2.2, 0.6), "unsprung"),
        M.Box("battery packs (roof)", 2 * 609 * 0.5, (-wb / 2 - 0.5, 0, 3.1), (4.0, 1.9, 0.35), "sprung"),
        M.Box("battery packs (rear bay)", 2 * 609 * 0.5, (-wb - 1.3, 0, 1.0), (1.6, 2.0, 1.2), "sprung"),
        M.Box("seats, doors, glass, fit-out", 2900, (-wb / 2 - 0.2, 0, 1.6), (11.0, 2.3, 1.4), "sprung"),
        M.Box("other (HVAC, electrics, fluids)", 1300, (-wb / 2, 0, 2.0), (6.0, 2.0, 0.8), "sprung"),
        M.Box("driver", 75, (0.8, -0.35, 1.2), (0.5, 0.45, 1.0), "sprung"),
    ] + _wheels("bus", [0.0, -wb], 2.1, 150 / 2.0 * 0.5, 0.52, 0.30)
    if passengers:
        p.append(M.Box(f"{passengers} passengers", passengers * 68.0, (-wb / 2 - 0.2, 0, 1.2 + 0.5), (10.0, 2.2, 1.0), "sprung"))
    return p


def rigid_lorry(payload: float = 10_650.0) -> list:
    """DAF LF 280 18 t 4x2, box body. Chassis-cab unladen 5,577 kg: front 3,551, rear 2,026; wheelbase 6.25 m; rear overhang
    2.88 m; tank 430 L (read, DAF Australia sheet). Box body 1,700 kg, engine 550 kg: assumed."""
    wb, oh = 6.25, 2.88
    body_len = 7.4
    p = [
        M.Box("cab", 800, (0.7, 0, 1.9), (2.2, 2.3, 1.9), "sprung"),
        M.Box("engine 6.7 L", 550, (0.1, 0, 0.9), (1.1, 0.8, 0.9), "sprung"),
        M.Box("gearbox", 250, (-0.9, 0, 0.8), (0.9, 0.5, 0.6), "sprung"),
        M.Box("frame rails and crossmembers", 950, (-wb / 2 - 0.4, 0, 0.9), (wb + oh + 1.0, 0.9, 0.27), "sprung"),
        M.Box("front axle and suspension", 560, (0, 0, 0.5), (0.5, 2.0, 0.4), "unsprung"),
        M.Box("rear axle and diff", 700, (-wb, 0, 0.5), (0.6, 2.0, 0.4), "unsprung"),
        M.Box("fuel tank, 20 % full (saddle)", 0.2 * 430 * 0.84 + 55, (-2.5, 1.0, 0.85), (1.6, 0.5, 0.6), "sprung"),
        M.Box("box body", 2500, (-wb / 2 - 1.0, 0, 1.1 + 1.25), (body_len, 2.45, 2.5), "sprung"),
        M.Box("misc (ancillaries, battery, exhaust)", 250, (-1.5, 0, 0.8), (1.5, 1.0, 0.5), "sprung"),
        M.Box("driver", 75, (0.7, -0.4, 1.9), (0.5, 0.45, 1.0), "sprung"),
    ] + _wheels("lorry", [0.0], 2.05, 90.0, 0.50, 0.30) + _wheels("lorry", [-wb], 1.85, 90.0, 0.50, 0.30, dual=True)
    if payload:
        p.append(M.Box("payload", payload, (-wb / 2 - 1.0, 0, 1.1 + 0.9), (7.2, 2.3, 1.8), "sprung"))
    return p


def artic_lorry(payload: float = 28_500.0) -> list:
    """Tractor 6x2 (7,500 kg, assumed) with a 13.6 m tri-axle curtainsider (tare 7,000 kg, derived from secondary listings),
    44 t gross. Tractor wheelbase 3.8 m, cab over the front axle (front overhang 1.2 m, assumed), fifth wheel 0.3 m ahead of the drive
    axle (assumed); kingpin to the middle trailer axle 9.5 m (assumed: the Directive 96/53/EC limit is 12 m to the trailer's REAR, read).
    Payload CG at 2.05 m (UMTRI-99-19: 80 in nominal, read). This layout is NOT a legal one: `artic_ring` shows it breaks the
    Directive's 12.5 m / 5.3 m swept ring (the note, section 4.1), so no test may assume it satisfies it."""
    wb = 3.8
    kp = -wb + 0.3  # kingpin x, ahead of the drive axle by 0.3 m
    p = [
        M.Box("cab", 1100, (0.05, 0, 2.0), (2.3, 2.45, 2.0), "sprung"),
        M.Box("engine 12.8 L and gearbox", 1500, (0.1, 0, 0.9), (1.9, 0.9, 1.0), "sprung"),
        M.Box("frame, tanks, fifth wheel, misc", 2000, (-wb / 2, 0, 0.95), (wb + 1.0, 1.0, 0.8), "sprung"),
        M.Box("front axle", 700, (0, 0, 0.5), (0.5, 2.0, 0.4), "unsprung"),
        M.Box("drive axle, diff", 900, (-wb, 0, 0.5), (0.6, 2.0, 0.4), "unsprung"),
        M.Box("tag axle", 400, (-wb - 1.3, 0, 0.5), (0.5, 2.0, 0.4), "unsprung"),
        M.Box("driver", 75, (0.6, -0.4, 1.9), (0.5, 0.45, 1.0), "sprung"),
    ] + _wheels("tractor", [0.0], 2.05, 90.0, 0.50, 0.3) + _wheels("tractor", [-wb], 1.85, 90.0, 0.50, 0.3, dual=True) + _wheels("tractor tag", [-wb - 1.3], 2.0, 90.0, 0.50, 0.3)
    trailer_front = kp - 0.9
    tlen = 13.6
    tcentre = trailer_front - tlen / 2
    axle_xs = [kp - 9.5 - d for d in (-1.31, 0.0, 1.31)]
    p += [
        M.Box("trailer floor and chassis", 3000, (tcentre, 0, 1.15), (tlen, 2.4, 0.25), "sprung"),
        M.Box("trailer curtains and roof", 2400, (tcentre, 0, 2.9), (tlen, 2.5, 2.6), "sprung"),
        M.Box("trailer axles", 1600, (kp - 9.5, 0, 0.5), (4.0, 2.0, 0.4), "unsprung"),
        M.Box("payload", payload, (tcentre, 0, 1.28 + 0.77), (13.3, 2.3, 1.55), "sprung"),
    ] + _wheels("trailer", axle_xs, 1.85, 90.0, 0.50, 0.3, dual=True)
    return p


def motorbike(rider: float = 75.0) -> list:
    """Yamaha MT-07 (EU 2025 factsheet, read): wet 183 kg, wheelbase 1.395 m, seat 0.805 m, tank 14 L, 120/70 ZR17 and 180/55 ZR17.
    Wheel masses 11.9 and 14.7 kg (Suzuki GSX-R1000, Sharp et al. 2004, read). Engine 60 kg etc.: assumed."""
    wb = 1.395
    p = [
        M.Wheel("front wheel", 11.9, (0, 0, 0.30), 0.30, 0.12, "unsprung"),
        M.Wheel("rear wheel", 14.7, (-wb, 0, 0.31), 0.31, 0.18, "unsprung"),
        M.Box("engine and gearbox", 62, (-0.62, 0, 0.42), (0.5, 0.4, 0.45), "sprung"),
        M.Box("frame, swingarm, forks, bars", 38, (-0.7, 0, 0.58), (1.2, 0.3, 0.55), "sprung"),
        M.Box("fuel (full, 14 L)", 14 * 0.74, (-0.62, 0, 0.78), (0.4, 0.25, 0.20), "sprung"),
        M.Box("tank shell, seat, bodywork, exhaust, lights", 46, (-0.8, 0, 0.62), (1.4, 0.35, 0.45), "sprung"),
    ]
    return p + occupant(rider, (-0.80, 0.0, 0.88), "rider")


def bicycle() -> list:
    """Meijaard et al. 2007 benchmark bicycle (read): wheelbase 1.02 m, wheel radii 0.3 and 0.35 m, wheel masses 2 and 3 kg,
    fork+bars 4 kg at (0.9, 0.7) m and rear frame+rider 85 kg at (0.3, 0.9) m from the rear contact point; here the rider is
    laid out from de Leva fractions (72 kg) on a 13 kg frame."""
    wb = 1.02
    p = [
        M.Wheel("front wheel", 3.0, (0, 0, 0.35), 0.35, 0.03, "unsprung"),
        M.Wheel("rear wheel", 2.0, (-wb, 0, 0.30), 0.30, 0.03, "unsprung"),
        M.Box("fork and handlebar", 4.0, (-0.12, 0, 0.70), (0.2, 0.55, 0.5), "sprung"),
        M.Box("frame, saddle, chain, mudguards", 9.0, (-0.55, 0, 0.55), (0.9, 0.06, 0.45), "sprung"),
    ]
    return p + occupant(72.0, (-0.75, 0.0, 0.95), "rider")


def artic_ring(r1: float, front_overhang: float = 1.2, wb: float = 3.8, a: float = 0.3, width: float = 2.55,
               l2: tuple[float, ...] = (8.19, 9.5, 10.81)) -> dict:
    """Steady turn of the articulated layout with the tractor's rear-axle centre on a circle of radius `r1` (m), in the note's section 4.1.

    Returns the outer radius (front outer corner), R_front, R_kp, R2 of every trailer axle and the inner radius (R2 of the REAR trailer
    axle less half the body width). Refuses (ValueError) when R_kp < L2: the steady-state formula has no real solution there (the trailer
    would have to swing outside the circle: it jackknifes).
    """
    r_kp = math.hypot(r1, a)
    if r_kp < max(l2):
        raise ValueError(f"R_kp = {r_kp:.2f} m is less than the longest kingpin-to-axle distance {max(l2):.2f} m: no steady turn")
    r2 = [math.sqrt(r_kp**2 - d**2) for d in l2]
    return {"outer": math.hypot(r1 + width / 2, wb + front_overhang), "r_front": math.hypot(r1, wb), "r_kp": r_kp, "r2": r2, "inner": min(r2) - width / 2}
