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


def moving_samples(name: str, source: str, n: int, samples: int, shift: float = 0.0, reuse: bool = False) -> np.ndarray:
    """The flight phase of `samples` shots whose pi pulses are `dt = 2/n` apart, from `n` towers at the
    origin with offsets `k dt + shift` (a tower shoots every 2 s). `source` is the body, whose pass
    must start at `T` so that sample `j`'s pi pulse (launch `j dt`, plus T) finds it `v j dt` along."""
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
    body = C.point("m", 1000.0, C.pass_motion((d, -reach, z), (d, reach, z), T, v * speed_error))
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
    out["seconds"] = time.perf_counter() - t0
    write("flight-map.json", out)
    print({k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != "crossings"})
           for k, v in check_map.items()})


def main() -> None:
    steps = {"check": check, "map": pass_map}
    for name in sys.argv[1:] or list(steps):
        steps[name]()


if __name__ == "__main__":
    main()
