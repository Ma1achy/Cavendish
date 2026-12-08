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


def moving_samples(name: str, frm: np.ndarray, to: np.ndarray, speed: float, samples: int, n: int,
                   bodies: list[str], at: tuple[float, float, float] = (0.0, 0.0, 0.0), reuse: bool = False,
                   shift: float = 0.0, start: float = T) -> np.ndarray:
    """The flight phase at `samples` shots whose pi pulses are `dt = 2/n` apart, the source passing from
    `frm` at `start` (so that sample `j`'s pi pulse finds it `v j dt` along the track). `bodies` is the
    source with its `Pass(...)` motion already in it. Returns phases `[samples]`."""
    dt = CYCLE / n
    last = (samples - 1) * dt
    duration = last + 2.0 * T + 0.5
    towers = [(at, k * dt + shift) for k in range(n)]
    shots = C.run(name, duration, towers, bodies, reuse)
    phase = np.full(samples, np.nan)
    for j in range(samples):
        k, shot = j % n, j // n
        # launch of tower k's shot is (k dt + shift) + 2 shot; the sample is launched at j dt + shift.
        phase[j] = shots.phase[shot, k]
    return phase


def frozen_samples(name: str, source_at: tuple[float, float, float], positions: np.ndarray, mass: float | None = None,
                   body: str | None = None, reuse: bool = False) -> np.ndarray:
    """The static read of a source at `source_at` seen by towers at `-positions` (so that the source is at
    `positions[j]` relative to tower j). Returns phases `[len(positions)]`."""
    towers = [((-float(p[0]) + source_at[0], -float(p[1]) + source_at[1], -float(p[2]) + source_at[2]), 0.0)
              for p in positions]
    shots = C.run(name, 2.0 * T + 0.5, towers, [body], reuse)
    return shots.phase[0]
