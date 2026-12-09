"""Scene files for `cav run` of the layered read (criterion W7 in CRITERIA.md).

Usage: python3 -I scenes.py <out_dir> <meshes_dir>

Writes `<out_dir>/<body>-<representation>.ron` for the icosahedron (a Platonic solid, edge 0.6 m, as
the paper's S5 C3 geometry) and for Spot and the CAD bracket (meshes of at most 10,000 triangles,
written as `<out_dir>/<name>.obj` from the exported `<meshes_dir>/<name>/triangles.npy`), each read
as Second, Pieces and Exact, three towers 1.5 m from the body in the benchmark's three directions,
the body at the origin, level with the towers' base. The meshes are not committed.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

DIRECTIONS = [(1.0, 0.2), (-0.4, 1.0), (0.3, -0.5)]
DENSITY = 2700.0
INSTRUMENT = """        instrument: (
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
        ),"""


def tower(distance: float, k: int) -> tuple[float, float]:
    x, y = DIRECTIONS[k]
    n = math.hypot(x, y)
    return (distance * x / n, distance * y / n)


def scene(name: str, kind: str, mass: float, pitch: float, representation: str, distance: float) -> str:
    towers = "\n".join(
        f"""            (label: "tower {k + 1}", position: ({tower(distance, k)[0]!r}, {tower(distance, k)[1]!r}, 0.0), timing: (offset: 0.0), instrument: None),"""
        for k in range(3)
    )
    return f"""(
    version: 1,
    name: "{name}",
    description: "worldread W7: {name}",
    duration: 4.0,
    array: (
{INSTRUMENT}
        towers: [
{towers}
        ],
        schedule: (jitter: None, alternate: None, gaps: None, window: None, loss: 0.0, seed: 0),
    ),
    room: None,
    floor: None,
    bodies: [
        (
            label: "body",
            mass: {mass!r},
            radius: 0.0,
            shape: Some((
                kind: {kind},
                pitch: {pitch!r},
                supersample: 4,
                material: None,
                parts: [],
                representation: {representation},
            )),
            motion: Static(position: (0.0, 0.0, 0.0)),
            appears: None,
            vanishes: None,
        ),
    ],
)
"""


def obj_volume(tris: np.ndarray) -> float:
    return float(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6.0)


def main() -> None:
    out, meshes = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    edge = 0.6
    volume = (5.0 * (3.0 + math.sqrt(5.0)) / 12.0) * edge**3
    cases = [("icosahedron", f"Platonic(solid: Icosahedron, edge: {edge})", DENSITY * volume, 1.0 / 16.0)]
    for shape, pitch in [("spot", 1.0 / 32.0), ("bracket", 1.0 / 32.0)]:
        tris = np.load(meshes / shape / "triangles.npy").reshape(-1, 3, 3)
        unique, inverse = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
        faces = inverse.reshape(-1, 3)
        with (out / f"{shape}.obj").open("w") as f:
            for v in unique:
                f.write(f"v {float(v[0])!r} {float(v[1])!r} {float(v[2])!r}\n")
            for a, b, c in faces:
                f.write(f"f {a + 1} {b + 1} {c + 1}\n")
        mass = DENSITY * obj_volume(tris)
        cases.append((shape, f'Mesh(file: "{(out / (shape + ".obj")).as_posix()}", scale: 1.0, hash: None)', mass, pitch))
    for name, kind, mass, pitch in cases:
        for representation in ["Second", "Pieces", "Exact"]:
            path = out / f"{name}-{representation.lower()}.ron"
            path.write_text(scene(f"{name}-{representation.lower()}", kind, mass, pitch, representation, 1.5))
            manifest.append({"body": name, "representation": representation, "scene": path.name, "pitch": pitch, "mass": mass})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(manifest)} scenes in {out}")


if __name__ == "__main__":
    main()
