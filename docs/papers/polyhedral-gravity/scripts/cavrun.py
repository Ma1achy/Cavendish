"""Write a scene, run `cav run` on it, and read the gradiometer phases back (TASK-S5-29, flight figure).

    import cavrun
    shots = cavrun.run("walk", duration=12.0, towers=[((0, 0, 0), 0.0)], bodies=[cavrun.point(...)])

Frames: metres, x east, y north, z up; seconds. A scene is written to `target/paper-flight/<name>.ron`
(never committed) and its bundle to `target/paper-flight/<name>/`. `cav` is `target/release/cav`
(`cargo build --release -p cav`), or the one on the PATH.

One tower is one launch point; its `timing.offset` shifts every shot of it, so many towers at one place
with different offsets sample a moving source at many times in one run. A shot launched at `s` has its
pi pulse at `s + T` and is read out at `s + 2T` (T = 0.73 s); `Shots.launch` is the launch time.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
WORK = REPO / "target" / "paper-flight"
HALF = 0.73  # s, AION-10's T
F64 = npt.NDArray[np.float64]

HEAD = """(
    version: 1,
    name: "{name}",
    description: "{name}: a scene of the polyhedral-gravity paper's flight-phase figure (TASK-S5-29).",
    duration: {duration!r},
    array: (
        instrument: (
            tower_height: 10.1,
            ifo_separation: 5.0,
            half_sequence: 0.73,
            launch_velocity: 3.86,
            cycle: 2.0,
            atom_mass: 1.4431558652473234e-25,
            gravity: 9.81,
            kicks: 1000,
            launch_floor: true,
            sign: LowerMinusUpper,
        ),
        towers: [
{towers}
        ],
        schedule: (
            jitter: None,
            alternate: None,
            gaps: None,
            window: None,
            loss: 0.0,
            seed: 0,
        ),
    ),
    room: None,
    floor: None,
    bodies: [
{bodies}
    ],
)
"""


def cav_binary() -> str:
    """The release `cav` of this checkout, else the one on the PATH."""
    for candidate in (REPO / "target" / "release" / "cav", pathlib.Path("/home/user/Cavendish/target/release/cav")):
        if candidate.exists():
            return str(candidate)
    found = shutil.which("cav")
    if found is None:
        raise FileNotFoundError("no cav: run `cargo build --release -p cav`")
    return found


def tower(label: str, position: tuple[float, float, float], offset: float) -> str:
    x, y, z = position
    return (f'            (label: "{label}", position: ({x!r}, {y!r}, {z!r}), '
            f"timing: (offset: {offset!r}), instrument: None),")


def pass_motion(frm: tuple[float, float, float], to: tuple[float, float, float], start: float, speed: float) -> str:
    return f"Pass(from: {tuple(float(c) for c in frm)!r}, to: {tuple(float(c) for c in to)!r}, start: {start!r}, speed: {speed!r})"


def static_motion(at: tuple[float, float, float]) -> str:
    return f"Static(position: {tuple(float(c) for c in at)!r})"


def point(label: str, mass: float, motion: str) -> str:
    return (f'        (label: "{label}", mass: {mass!r}, radius: 0.0, shape: None, motion: {motion}, '
            f"appears: None, vanishes: None),")


def solid(label: str, mass: float, motion: str, vertices: F64, triangles: npt.NDArray[np.int64],
          representation: str, pitch: float = 0.1) -> str:
    """A closed triangle mesh held in the scene (at most 10 000 triangles), its origin the body's
    position (a held `Triangles` is not re-centred), read as `representation` ("Exact", "Centroid", ...)."""
    v = ",".join(f"({a!r},{b!r},{c!r})" for a, b, c in vertices.tolist())
    t = ",".join(f"({a},{b},{c})" for a, b, c in triangles.tolist())
    return (f'        (label: "{label}", mass: {mass!r}, radius: 0.0, shape: Some((kind: Triangles(vertices: [{v}], '
            f"triangles: [{t}]), pitch: {pitch!r}, supersample: 4, material: None, parts: [], "
            f"representation: {representation})), motion: {motion}, appears: None, vanishes: None),")


@dataclass(frozen=True)
class Shots:
    """What a run read: `launch[s, k]` (s) and `phase[s, k]` (rad, the gradiometer) of shot `s` of tower `k`
    (NaN where a tower has no such shot)."""

    launch: F64
    phase: F64


def run(name: str, duration: float, towers: list[tuple[tuple[float, float, float], float]], bodies: list[str],
        reuse: bool = False) -> Shots:
    """Write the scene, run it, and return every tower's shots."""
    WORK.mkdir(parents=True, exist_ok=True)
    scene = WORK / f"{name}.ron"
    out = WORK / name
    text = HEAD.format(name=name, duration=duration,
                       towers="\n".join(tower(f"t{k}", p, o) for k, (p, o) in enumerate(towers)),
                       bodies="\n".join(bodies))
    scene.write_text(text, encoding="utf-8")
    if not (reuse and out.exists()):
        shutil.rmtree(out, ignore_errors=True)
        res = subprocess.run([cav_binary(), "run", str(scene), "--out", str(out)], capture_output=True, text=True,
                             check=False, cwd=REPO)
        if res.returncode != 0:
            raise RuntimeError(f"cav run {scene} failed:\n{res.stdout}\n{res.stderr}")
    return read(out, len(towers))


def read(bundle: pathlib.Path, towers: int) -> Shots:
    """The bundle's `detector_time.npy` and `signal.npy`, both `[shot, tower]` (readout times, rad), as
    launch times and phases; a shot a tower does not have is NaN."""
    t = np.load(bundle / "detector_time.npy")
    s = np.load(bundle / "signal.npy")
    if t.shape[1] != towers or s.shape != t.shape:
        raise ValueError(f"bundle {bundle}: shapes {t.shape}, {s.shape} for {towers} towers")
    return Shots(launch=t - 2.0 * HALF, phase=s)
