"""The paper's flight-phase figure through Cavendish (TASK-S5-29): every number from `cav run`.

    python scripts/flight_run.py check     # F0, F1: the mechanism and the walker (data/cavendish/flight-check.json)
    python scripts/flight_run.py map       # panel (a): the point-mass pass map (flight-map.json)
    python scripts/flight_run.py spot      # panel (b): Spot walking past in three poses (flight-spot.json)
    python scripts/flight_run.py torus     # panel (c): the moving torus's (c) and (d) (flight-torus.json)

Criteria: docs/slices/S5/TASK-S5-29-flight-criteria.md. The method, shared by all four:

* *flight* is `cav run` of a moving source. A pass is sampled in time by towers at one place whose
  `timing.offset` differ (a tower shoots every 2 s): a sample spacing `dt = 2/n` needs `n` towers.
* *frozen* is `cav run` of a static source, the geometry of each sample's pi pulse: the tower is moved
  to where the source is relative to it at launch + T, so the engine computes both reads.
* *leading* (k_eff T^2 dg_z at the launch points) is not an engine read: the figure's dotted curves
  stay the research's (docs/research/paper-flight-phase/*.json).

Frames: metres, x east, y north, z up; seconds; phases in radians (the gradiometer).
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import numpy as np

import cavrun as C

HERE = pathlib.Path(__file__).resolve().parent
PAPER = HERE.parent
OUT = PAPER / "data" / "cavendish"
FLIGHT = PAPER.parents[1] / "research" / "paper-flight-phase"
STUDY = PAPER.parents[1] / "research" / "exact-skin-and-partial-fill" / "shapes"
T = C.HALF
CYCLE = 2.0
RHO = 2700.0


def write(name: str, data: object) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def spacing(dt: float) -> tuple[int, float]:
    """The sample spacing a run can make: `n` towers a cycle apart in `CYCLE / n` steps, so
    `dt` rounded down to `2/n`; a spacing over a cycle is every shot (n = 1)."""
    n = max(1, math.ceil(CYCLE / dt))
    return n, CYCLE / n


def sampled_pass(first: tuple[float, float, float], last: tuple[float, float, float], speed: float) -> str:
    """The motion of a source that is at `first` at the first sample's pi pulse (T) and at `last` at the
    last one's, moving at `speed` throughout each shot's whole flight: it sets off at 0, a half-sequence
    T before the first pi pulse, from `first` less T of travel, and stops T of travel beyond `last`
    (a shot's arms are in the field from launch to readout, pi +- T). Sample `j`'s pi pulse is `j dt` later."""
    a, b = np.array(first), np.array(last)
    u = (b - a) / np.linalg.norm(b - a)
    return C.pass_motion(tuple(a - u * speed * T), tuple(b + u * speed * T), 0.0, speed)  # type: ignore[arg-type]


def moving_samples(name: str, source: str, n: int, samples: int, shift: float = 0.0, reuse: bool = False) -> np.ndarray:
    """The flight phase of `samples` shots whose pi pulses are `dt = 2/n` apart, from `n` towers at the
    origin with offsets `k dt + shift` (a tower shoots every 2 s). `source` is the body, whose pass (`sampled_pass`)
    sets off at 0, so that sample `j`'s pi pulse (launch `j dt`, plus T) finds it `v j dt` along."""
    dt = CYCLE / n
    duration = (samples - 1) * dt + 2.0 * T + 0.5
    shots = C.run(name, duration, [((0.0, 0.0, 0.0), k * dt + shift) for k in range(n)], [source], reuse)
    return np.array([shots.phase[j // n, j % n] for j in range(samples)])


def frozen_samples(name: str, source: str, positions: np.ndarray, reuse: bool = False) -> np.ndarray:
    """The static read of `source` (at the origin of its scene) seen by towers placed so that it is at
    `positions[j]` relative to tower j: one shot each. Returns phases `[len(positions)]`."""
    towers = [((-float(p[0]), -float(p[1]), -float(p[2])), 0.0) for p in positions]
    chunk = 900  # a scene holds at most 1000 towers
    parts = [C.run(f"{name}-{k}" if len(towers) > chunk else name, 2.0 * T + 0.5, towers[k * chunk:(k + 1) * chunk],
                   [source], reuse).phase[0] for k in range(-(-len(towers) // chunk))]
    return np.concatenate(parts)


# ------------------------------------------------------------------ F0, F1: the mechanism and the walker

def check() -> None:
    cc = json.loads((FLIGHT / "crosscheck.json").read_text(encoding="utf-8"))["walk"]
    mass, frm, to, start, speed = 80.0, (2.0, -8.0, 1.0), (2.0, 8.0, 1.0), 0.5, 1.4
    body = C.point("lift", mass, C.pass_motion(frm, to, start, speed))
    offsets = [0.4 * k for k in range(5)]
    shots = C.run("walk", 12.0, [((0.0, 0.0, 0.0), o) for o in offsets], [body])
    readouts = shots.launch + 2.0 * T
    order = np.argsort(readouts.ravel())
    phase = shots.phase.ravel()[order]
    recorded = np.array(cc["cav_rad"])
    f1 = float(np.abs(phase - recorded).max())
    # Frozen: the source where it is at each pi pulse (readout - T), as static scenes.
    pi = (readouts.ravel()[order]) - T
    y = np.clip(frm[1] + speed * (pi - start), frm[1], to[1])
    positions = np.stack([np.full_like(y, frm[0]), y, np.full_like(y, frm[2])], axis=1)
    frozen = frozen_samples("walk-frozen", C.point("lift", mass, C.static_motion((0.0, 0.0, 0.0))), positions)
    control_f1 = float(np.abs(frozen - phase).max())
    # F0: one tower per run against the five-tower scene, and the control with the offsets wrong by 0.1 s.
    single = []
    for k, o in enumerate(offsets):
        s = C.run(f"walk-t{k}", 12.0, [((0.0, 0.0, 0.0), o)], [body])
        single.append(s.phase[:, 0])
    f0 = max(float(np.abs(single[k] - shots.phase[:, k]).max()) for k in range(5)) / float(np.abs(phase).max())
    wrong = C.run("walk-wrong", 12.0, [((0.0, 0.0, 0.0), o + 0.1) for o in offsets], [body])
    control_f0 = float(np.abs(wrong.phase - shots.phase).max()) / float(np.abs(phase).max())
    out = {"F1_max_abs_diff_rad": f1, "F1_control_frozen_vs_flight_rad": control_f1,
           "F0_relative_diff": f0, "F0_control_wrong_offsets_relative": control_f0,
           "F1_pass": bool(f1 <= 1e-10 and control_f1 >= 1e-3), "F0_pass": bool(f0 <= 1e-12 and control_f0 >= 1e-3),
           "readouts_s": readouts.ravel()[order].tolist(), "flight_rad": phase.tolist(), "frozen_rad": frozen.tolist(),
           "recorded_cav_rad": recorded.tolist()}
    write("flight-check.json", out)
    print({k: v for k, v in out.items() if not k.endswith("_s") and not k.endswith("rad")})


# ------------------------------------------------------------------ panel (a), the point-mass pass map

SPEEDS = np.geomspace(0.1, 30.0, 16)
DISTANCES = np.array([1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0])


def one_pass(d: float, z: float, v: float, tag: str = "map", speed_error: float = 1.0) -> tuple[float, float]:
    """A point mass passing along y at speed `v`, closest approach `d` horizontally and `z` up: the largest
    |flight - frozen| over the largest |frozen| of the pass, and the same at the peak of |frozen|.
    The research's span (six times max(d, 2) either side) and spacing (span/120), as the engine can
    sample it (`spacing`). `speed_error` mis-sets the moving read's speed (the control arm)."""
    reach = 6.0 * max(d, 2.0)
    n, dt = spacing(reach / v / 120.0)
    samples = int(math.floor(2.0 * reach / (v * dt))) + 1
    along = -reach + v * dt * np.arange(samples)
    body = C.point("m", 1000.0, sampled_pass((d, -reach, z), (d, reach, z), v * speed_error))
    fl = moving_samples(f"{tag}-d{d:g}-z{z:g}-v{v:.3f}", body, n, samples)
    fr = frozen_samples(f"{tag}-fz-d{d:g}-z{z:g}-v{v:.3f}", C.point("m", 1000.0, C.static_motion((0.0, 0.0, 0.0))),
                        np.stack([np.full(samples, d), along, np.full(samples, z)], axis=1))
    peak = int(np.argmax(np.abs(fr)))
    scale = float(np.abs(fr).max())
    return float(np.abs(fl - fr).max() / scale), float((fl[peak] - fr[peak]) / fr[peak])


def crossing(speeds: np.ndarray, err: np.ndarray, level: float) -> float | None:
    """The speed at which `err` first rises through `level` (log-log interpolation), or None."""
    for k in range(len(speeds) - 1):
        if err[k] < level <= err[k + 1]:
            f = (math.log(level) - math.log(err[k])) / (math.log(err[k + 1]) - math.log(err[k]))
            return float(math.exp(math.log(speeds[k]) + f * (math.log(speeds[k + 1]) - math.log(speeds[k]))))
    return None


def pass_map() -> None:
    t0 = time.perf_counter()
    out: dict[str, object] = {"speeds_m_s": SPEEDS.tolist(), "distances_m": DISTANCES.tolist(), "z": {},
                              "source": "cav run: point-mass passes, flight (moving) against frozen (static scenes)"}
    for z in (0.0, 5.0):
        temporal = np.zeros((len(DISTANCES), len(SPEEDS)))
        at_peak = np.zeros_like(temporal)
        for i, d in enumerate(DISTANCES):
            for j, v in enumerate(SPEEDS):
                temporal[i, j], at_peak[i, j] = one_pass(float(d), z, float(v))
            print(f"z={z:g} d={d:g}: {np.array2string(temporal[i], precision=2)} ({time.perf_counter() - t0:.0f} s)",
                  flush=True)
        out["z"][f"{z:g}"] = {"temporal_max_over_peak": temporal.tolist(), "temporal_at_peak": at_peak.tolist()}
    # F2: against the research's map.json, cell by cell where it exceeds 1e-3, and the speeds at which
    # the 1 % and 10 % contours cross each distance; and the control arm, a speed mis-set by 20 %.
    research = json.loads((FLIGHT / "map.json").read_text(encoding="utf-8"))
    assert np.allclose(research["speeds_m_s"], SPEEDS) and np.allclose(research["distances_m"], DISTANCES)
    control = np.array([[one_pass(float(d), 0.0, float(v), "control", 1.2)[0] for v in SPEEDS] for d in DISTANCES])
    check_map: dict[str, object] = {}
    for z in ("0", "5"):
        ours = np.array(out["z"][z]["temporal_max_over_peak"])  # type: ignore[index]
        theirs = np.array(research["z"][z]["temporal_max_over_peak"])
        keep = theirs > 1e-3
        ratio = ours[keep] / theirs[keep]
        cross: dict[str, list[dict[str, object]]] = {}
        worst = 1.0
        for level in (0.01, 0.1):
            rows = []
            for i, d in enumerate(DISTANCES):
                a, b = crossing(SPEEDS, ours[i], level), crossing(SPEEDS, theirs[i], level)
                rows.append({"d": float(d), "cavendish": a, "research": b})
                if a is not None and b is not None:
                    worst = max(worst, a / b, b / a)
            cross[f"{level:g}"] = rows
        check_map[z] = {"cells_compared": int(keep.sum()), "ratio_min": float(ratio.min()),
                        "ratio_max": float(ratio.max()), "crossing_worst_ratio": worst, "crossings": cross}
    keep = np.array(research["z"]["0"]["temporal_max_over_peak"]) > 1e-3
    cratio = control[keep] / np.array(research["z"]["0"]["temporal_max_over_peak"])[keep]
    check_map["control_speed_x1.2"] = {"ratio_min": float(cratio.min()), "ratio_max": float(cratio.max())}
    ok = all(max(c["ratio_max"], 1.0 / c["ratio_min"]) <= 1.2 and c["crossing_worst_ratio"] <= 1.2
             for k, c in check_map.items() if k in ("0", "5"))  # type: ignore[attr-defined]
    ctrl_fails = bool(max(cratio.max(), 1.0 / cratio.min()) > 1.2)
    check_map["F2_pass"] = bool(ok and ctrl_fails)
    out["F2"] = check_map
    print(f"{time.perf_counter() - t0:.0f} s")  # not in the JSON: the data are reproducible bytes (F6)
    write("flight-map.json", out)
    print({k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != "crossings"})
           for k, v in check_map.items()})


# ------------------------------------------------------------------ meshes (downloaded, never committed)

def study():  # type: ignore[no-untyped-def]
    """The shapes study's library (its meshes are downloaded, pinned by SHA-256, into its git-ignored .cache/)."""
    sys.path.insert(0, str(STUDY))
    import shapes_lib  # noqa: PLC0415

    return shapes_lib


def prepared(name: str) -> tuple[np.ndarray, np.ndarray, float, dict[str, str]]:
    """A study mesh with its centre of mass at the origin: (vertices, triangles, mass in kg at 2700 kg/m^3,
    and the SHA-256 of the prepared vertices (float64 little-endian) and triangles (int64))."""
    import hashlib  # noqa: PLC0415

    lib = study()
    mesh = lib.mesh_by_name(name)
    vol, cen, _, _ = lib.body_moments(mesh.tris)
    verts = np.ascontiguousarray(mesh.verts - cen[None, :], dtype="<f8")
    faces = np.ascontiguousarray(mesh.faces, dtype="<i8")
    sha = {"vertices_sha256": hashlib.sha256(verts.tobytes()).hexdigest(),
           "triangles_sha256": hashlib.sha256(faces.tobytes()).hexdigest()}
    return verts, faces, RHO * float(vol), sha


# ------------------------------------------------------------------ panel (b), Spot walking past

SPOT_SPEED, SPOT_OFFSET = 1.4, 2.0
POSE_TAGS = {"upright": "up", "turned 90° about z": "turned", "on its side (90° about x)": "side"}


def spot() -> None:
    t0 = time.perf_counter()
    lib = study()
    verts, faces, mass, sha = prepared("spot")
    times = np.round(np.arange(-6.0, 6.0 + 1e-9, 0.1), 10)  # the pi pulse's time from closest approach
    n, dt = spacing(0.1)
    assert abs(dt - 0.1) < 1e-12
    samples = len(times)
    reach = SPOT_SPEED * 6.0
    along = SPOT_SPEED * times
    out: dict[str, object] = {"t": times.tolist(), "mass_kg": mass, "triangles": len(faces), "speed_m_s": SPOT_SPEED,
                              "offset_m": SPOT_OFFSET, "poses": {}, "mesh": sha,
                              "source": "cav run: Spot as an Exact body (the closed form), flight against frozen"}
    rotations = {"upright": np.eye(3), "turned 90° about z": lib.rot_about(np.array([0, 0, 1.0]), 90.0),
                 "on its side (90° about x)": lib.rot_about(np.array([1.0, 0, 0]), 90.0)}
    track = ((SPOT_OFFSET, -reach, 0.0), (SPOT_OFFSET, reach, 0.0))
    positions = np.stack([np.full(samples, SPOT_OFFSET), along, np.zeros(samples)], axis=1)
    for pose, rot in rotations.items():
        v = verts @ rot.T
        tag = POSE_TAGS[pose]
        move = C.solid("spot", mass, sampled_pass(*track, SPOT_SPEED), v, faces, "Exact")
        fl = moving_samples(f"spot-{tag}-flight", move, n, samples)
        rest = C.solid("spot", mass, C.static_motion((0.0, 0.0, 0.0)), v, faces, "Exact")
        fr = frozen_samples(f"spot-{tag}-frozen", rest, positions)
        out["poses"][pose] = {"flight": fl.tolist(), "frozen": fr.tolist()}  # type: ignore[index]
        print(f"spot {pose}: peak flight {np.abs(fl).max():.4f} frozen {np.abs(fr).max():.4f} "
              f"({time.perf_counter() - t0:.0f} s)", flush=True)
    move = C.point("point", mass, sampled_pass(*track, SPOT_SPEED))
    fl = moving_samples("spot-point-flight", move, n, samples)
    fr = frozen_samples("spot-point-frozen", C.point("point", mass, C.static_motion((0.0, 0.0, 0.0))), positions)
    out["poses"]["point mass"] = {"flight": fl.tolist(), "frozen": fr.tolist()}  # type: ignore[index]
    # F3 against the research's walkpast-spot.json.
    research = json.loads((FLIGHT / "walkpast-spot.json").read_text(encoding="utf-8"))
    f3 = {}
    for pose in [*rotations, "point mass"]:
        ours = np.array(out["poses"][pose]["flight"])  # type: ignore[index]
        theirs = np.array(research["poses"][pose]["flight"])
        lead = np.array(research["poses"][pose]["leading"])
        f3[pose] = {"peak_cavendish": float(np.abs(ours).max()), "peak_research": float(np.abs(theirs).max()),
                    "peak_relative_diff": float(abs(np.abs(ours).max() - np.abs(theirs).max()) / np.abs(theirs).max()),
                    "max_abs_diff_rad": float(np.abs(ours - theirs).max()),
                    "control_leading_peak_relative_diff":
                        float(abs(np.abs(lead).max() - np.abs(ours).max()) / np.abs(ours).max())}
    out["F3"] = f3
    print(f"{time.perf_counter() - t0:.0f} s")  # not in the JSON: the data are reproducible bytes (F6)
    write("flight-spot.json", out)
    print(json.dumps(f3, indent=1))


# ------------------------------------------------------------------ panel (c), the moving torus

TORUS_SPEED, TORUS_Y, TORUS_H = 1.0, 2.9, 0.1


def torus() -> None:
    t0 = time.perf_counter()
    lib = study()
    mesh = lib.torus_mesh()
    vol, cen, _, _ = lib.body_moments(mesh.tris)
    mass = RHO * float(vol)
    verts = np.ascontiguousarray(mesh.verts - cen[None, :])
    xs = np.round(np.arange(-4.0, 4.0 + 1e-9, 0.25), 10)
    n, dt = spacing(0.25 / TORUS_SPEED)
    samples = len(xs)
    track = ((xs[0], TORUS_Y, 0.0), (xs[-1], TORUS_Y, 0.0))
    positions = np.stack([xs, np.full(samples, TORUS_Y), np.zeros(samples)], axis=1)
    reads: dict[str, dict[str, np.ndarray]] = {}
    for rep in ("Exact", "Centroid", "Second", "Sampled", "Fill"):
        move = C.solid("torus", mass, sampled_pass(*track, TORUS_SPEED), verts, mesh.faces, rep, TORUS_H)
        rest = C.solid("torus", mass, C.static_motion((0.0, 0.0, 0.0)), verts, mesh.faces, rep, TORUS_H)
        reads[rep] = {"flight": moving_samples(f"torus-{rep}-flight", move, n, samples),
                      "frozen": frozen_samples(f"torus-{rep}-frozen", rest, positions)}
        print(f"torus {rep}: {time.perf_counter() - t0:.0f} s", flush=True)
    out: dict[str, object] = {"x": xs.tolist(), "speed_m_s": TORUS_SPEED, "h": TORUS_H, "mass_kg": mass,
                              "triangles": len(mesh.faces), "centre_y_m": TORUS_Y,
                              "signal": {k: v.tolist() for k, v in reads["Exact"].items()},
                              "source": "cav run: the torus read Centroid (c) and Second (d) against Exact"}
    for key, rep in (("c", "Centroid"), ("d", "Second"), ("sampled", "Sampled"), ("fill", "Fill")):
        out[key] = {r: (reads[rep][r] - reads["Exact"][r]).tolist() for r in ("flight", "frozen")}
    research = json.loads((FLIGHT / "torus-body.json").read_text(encoding="utf-8"))
    big = lambda a: float(np.abs(np.array(a)).max())  # noqa: E731
    c_f, d_f = np.abs(np.array(out["c"]["flight"])), np.abs(np.array(out["d"]["flight"]))  # type: ignore[index]
    mask = c_f > 1e-9
    f4 = {"c_max": float(c_f.max()), "d_max": float(d_f.max()),
          "research_c_max": big(research["c"]["flight"]), "research_d_max": big(research["d"]["flight"]),
          "ordering_d_below_c_where_c_above_1e-9": bool(np.all(d_f[mask] < c_f[mask])),
          "signal_peak": big(out["signal"]["flight"]),  # type: ignore[index]
          "research_signal_peak": big(research["signal"]["flight"]),
          "control_sampled_max": big(out["sampled"]["flight"])}  # type: ignore[index]
    f4["c_ratio_to_research"] = f4["c_max"] / f4["research_c_max"]
    f4["d_ratio_to_research"] = f4["d_max"] / f4["research_d_max"]
    f4["pass"] = bool(f4["ordering_d_below_c_where_c_above_1e-9"] and 1 / 3 <= f4["c_ratio_to_research"] <= 3
                      and 1 / 3 <= f4["d_ratio_to_research"] <= 3 and f4["control_sampled_max"] > f4["c_max"])
    out["F4"] = f4
    print(f"{time.perf_counter() - t0:.0f} s")  # not in the JSON: the data are reproducible bytes (F6)
    write("flight-torus.json", out)
    print(json.dumps(f4, indent=1))


def verdict(ran: list[str]) -> list[str]:
    """The criteria F0 to F4 of docs/slices/S5/TASK-S5-29-flight-criteria.md that the data just written
    fail (each with its control arm already inside the flag): empty is a pass. `main` exits non-zero on
    a failure, so a regression stops `make.py flight` instead of waiting in a JSON."""
    failed: list[str] = []
    read = lambda name: json.loads((OUT / name).read_text(encoding="utf-8"))  # noqa: E731
    if "check" in ran:
        c = read("flight-check.json")
        failed += [k for k in ("F0_pass", "F1_pass") if not c[k]]
    if "map" in ran and not read("flight-map.json")["F2"].get("F2_pass", False):
        failed.append("F2_pass")
    if "spot" in ran:
        for pose, f3 in read("flight-spot.json")["F3"].items():
            # F3: the peak within 1e-6 relative of the research's; control: the leading read differs by > 10 %.
            if pose != "point mass" and not (f3["peak_relative_diff"] <= 1e-6
                                             and f3["control_leading_peak_relative_diff"] > 0.1):
                failed.append(f"F3 {pose}")
    if "torus" in ran and not read("flight-torus.json")["F4"].get("pass", False):
        failed.append("F4")
    return failed


def selftest() -> None:
    """The control arm of `verdict`: the committed data pass, and each criterion fails when its
    record is made to (a flag turned off, Spot's peak moved by 1e-3, the torus' ordering broken)."""
    global OUT
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    real = OUT
    every = ["check", "map", "spot", "torus"]
    try:
        assert verdict(every) == [], verdict(every)
        broken = {"flight-check.json": lambda d: d.update(F0_pass=False),
                  "flight-map.json": lambda d: d["F2"].update(F2_pass=False),
                  "flight-spot.json": lambda d: d["F3"]["upright"].update(peak_relative_diff=1e-3),
                  "flight-torus.json": lambda d: d["F4"].update(**{"pass": False})}
        for name, spoil in broken.items():
            with tempfile.TemporaryDirectory() as tmp:
                for f in real.glob("flight-*.json"):
                    shutil.copy(f, tmp)
                path = pathlib.Path(tmp) / name
                data = json.loads(path.read_text(encoding="utf-8"))
                spoil(data)
                path.write_text(json.dumps(data), encoding="utf-8")
                OUT = pathlib.Path(tmp)
                assert verdict(every), f"{name}: the spoiled record still passes"
    finally:
        OUT = real
    print("flight verdict: the data pass, and each of the four records fails when spoiled")


def main() -> None:
    if sys.argv[1:] == ["selftest"]:
        selftest()
        return
    steps = {"check": check, "map": pass_map, "spot": spot, "torus": torus}
    ran = sys.argv[1:] or list(steps)
    for name in ran:
        steps[name]()
    failed = verdict(ran)
    if failed:
        raise SystemExit("flight criteria failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
