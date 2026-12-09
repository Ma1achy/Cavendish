"""The ten shapes' meshes for the paper, downloaded and prepared in the session, never committed.

    python scripts/shapes_meshes.py prepare           # download, prepare, write target/paper-meshes/<name>.obj
    python scripts/shapes_meshes.py prepare --record  # the same, and (re)write data/shapes/meshes.json
    python scripts/shapes_meshes.py originals         # the full-resolution dragon, Armadillo and Buddha
    python scripts/shapes_meshes.py towers            # data/shapes/towers.txt: where each tower stands
    python scripts/shapes_meshes.py check             # the manifest against the files: every checksum

Why a manifest. Seven of the ten meshes are other people's (Stanford, Keenan Crane, Thingiverse by
way of Thingi10K, Alec Jacobson's collection of test models); their licences allow research use or
nothing is stated, so no mesh and nothing derived from one but numbers and pictures is committed
(the size is the other reason: the Buddha alone is a million triangles). `data/shapes/meshes.json`
records, for each shape, where the download comes from, its licence as read on the source's page,
the SHA-256 of the download (pinned in the study's `shapes_lib.SOURCES`: a rerun refuses a download
that differs), and the SHA-256 of the prepared mesh this script writes. The prepared mesh is the one
the shapes study measures: stood up, centred on its bounding box, its largest extent 1 m, repaired
and (the dragon, Armadillo and Buddha) decimated by `shapes_lib`, written as `.obj` with 17
significant digits so that the same libraries on the same download give the same bytes. A rerun with
other library versions can differ in the last digits of a decimated mesh; `check` then says which
file and by how much, and the sweeps are not trusted until the manifest is regenerated and the
change is read (never to make a number pass).

The prepared files live in `target/paper-meshes/` (git ignores `target/` at any depth);
`CAV_PAPER_MESHES` names another directory for the oracle tests that read them.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
import time
from importlib import metadata
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
STUDY = REPO / "docs" / "research" / "exact-skin-and-partial-fill" / "shapes"
MANIFEST = HERE / "data" / "shapes" / "meshes.json"
OUT = pathlib.Path(os.environ.get("CAV_PAPER_MESHES", REPO / "target" / "paper-meshes"))
SHAPES = ("sphere", "torus", "teapot", "suzanne", "bunny", "spot", "dragon", "armadillo", "buddha", "bracket")
DECIMATED = ("dragon", "armadillo", "buddha")

# Licences, as read on each source's page (docs/research/exact-skin-and-partial-fill/shapes/
# shapes_lib.py has the same words with the dates).
LICENCE = {
    "sphere": "generated here (an icosphere of 5120 triangles): no source, no licence",
    "torus": "generated here (64 x 32 quads, R = 1 m, r = 0.4 m): no source, no licence",
    "teapot": "Utah teapot (Martin Newell 1975, the funet.fi teaset) by way of alecjacobson/common-3d-test-models; "
              "that repository states no licence for it",
    "suzanne": "Suzanne (the Blender Foundation's test mesh) by way of alecjacobson/common-3d-test-models; that "
               "repository states no licence for it",
    "bunny": "Stanford 3D Scanning Repository: research use with credit to the Stanford Computer Graphics "
             "Laboratory, not commercial; 'anything you want' for the bunny and the Armadillo",
    "spot": "CC0 1.0 Universal (Keenan Crane, CMU 3D model repository)",
    "dragon": "Stanford 3D Scanning Repository: research use with credit to the Stanford Computer Graphics "
              "Laboratory, not commercial",
    "armadillo": "Stanford 3D Scanning Repository (Venkat Krishnamurthy): research use with credit; 'anything "
                 "you want' for the Armadillo",
    "buddha": "Stanford 3D Scanning Repository: research use with credit to the Stanford Computer Graphics "
              "Laboratory, not commercial",
    "bracket": "Public Domain (Thingi10K metadata of file 44950, Thingiverse thing 13727 'mk7 ball bearing "
               "extruder drive' by jag)",
}


def sha256(path: pathlib.Path) -> str:
    """The SHA-256 of a file's bytes, hex."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_obj(path: pathlib.Path, verts: np.ndarray, faces: np.ndarray) -> None:
    """A Wavefront .obj, vertices with 17 significant digits (exact for a double), triangles 1-based."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("# prepared for docs/papers/polyhedral-gravity (scripts/shapes_meshes.py); metres, z up\n")
        f.writelines(f"v {x:.17g} {y:.17g} {z:.17g}\n" for x, y, z in verts)
        f.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces)


def study():  # noqa: ANN201 (the study's own module; not typed there either)
    sys.path.insert(0, str(STUDY))
    import shapes_lib  # pyright: ignore[reportMissingImports]

    return shapes_lib


def versions() -> dict[str, str]:
    """The libraries whose output decides the prepared bytes."""
    out = {"python": sys.version.split()[0]}
    for name in ("numpy", "scipy", "trimesh", "scikit-image", "fast-simplification", "manifold3d"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def prepare(record: bool) -> None:
    lib = study()
    manifest: dict[str, Any] = (json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists()
                                else {"shapes": {}})
    OUT.mkdir(parents=True, exist_ok=True)
    for name in SHAPES:
        started = time.time()
        mesh = lib.mesh_by_name(name)
        path = OUT / f"{name}.obj"
        write_obj(path, np.asarray(mesh.verts), np.asarray(mesh.faces))
        entry = manifest["shapes"].setdefault(name, {})
        got = sha256(path)
        if name in lib.SOURCES:
            url, source_sha = lib.SOURCES[name]
            entry.update({"source_url": url, "source_sha256": source_sha})
        else:
            entry.update({"source_url": None, "source_sha256": None})
        entry["licence"] = LICENCE[name]
        entry["prepared"] = {"file": f"{name}.obj", "triangles": int(len(mesh.faces)),
                             "vertices": int(len(mesh.verts)), "sha256": got, "what": mesh.source}
        if record:
            entry["prepared"]["sha256"] = got
        elif entry.get("prepared", {}).get("sha256") != got:
            print(f"{name}: prepared mesh differs from the manifest ({got})", file=sys.stderr)
        print(f"{name}: {len(mesh.faces)} triangles, {got[:16]}, {time.time() - started:.0f} s", flush=True)
    if record:
        manifest["tools"] = versions()
        manifest["frame"] = ("stood up (+z), centred on the middle of its bounding box, largest extent 1 m, "
                             "metres; the study's frame (shapes_lib._raw)")
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def originals(record: bool) -> None:
    """The three scans before decimation, in the same frame, for the decimation table."""
    lib = study()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name in DECIMATED:
        verts, faces, _, _ = lib._raw(name, lib.FAMOUS[name].up, original=True)
        path = OUT / f"{name}-original.obj"
        write_obj(path, verts, faces)
        got = sha256(path)
        entry = manifest["shapes"][name]
        if record:
            entry["original"] = {"file": path.name, "triangles": int(len(faces)), "sha256": got}
        elif entry.get("original", {}).get("sha256") != got:
            print(f"{name}: original differs from the manifest ({got})", file=sys.stderr)
        print(f"{name}: original {len(faces)} triangles, {got[:16]}", flush=True)
    if record:
        MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


TOWER_DISTANCES = (1.5, 5.0, 20.0)


def towers() -> None:
    """The towers of the sweeps: the lower launch point at each distance from the mesh's surface,
    along (1, 0.2, -0.3) from the middle of its box (the study's `shapes_lib.tower`, which the
    research sweep read through; the upper point is 5 m above it, as the instrument's). One line a
    tower in `data/shapes/towers.txt`: shape, distance (m), x, y, z (m, the mesh's frame). A
    geometry of the mesh only; the oracle test `shapes` reads it."""
    lib = study()
    lines = ["# shape distance_from_surface_m x_m y_m z_m: the lower launch point of each sweep tower",
             "# (scripts/shapes_meshes.py towers; the mesh's frame: box centred on the origin, z up)"]
    for name in SHAPES:
        lowers = lib.tower(lib.mesh_by_name(name), np.array(TOWER_DISTANCES))[: len(TOWER_DISTANCES)]
        lines += [f"{name} {d:g} " + " ".join(f"{x:.17g}" for x in p) for d, p in zip(TOWER_DISTANCES, lowers)]
    # The crossover table's 18 log-spaced distances (0.5 to 1000 m), on the nine shapes the study runs
    # it on (Suzanne is not among them); lines "regime <shape> <distance> x y z".
    grid = np.geomspace(0.5, 1000.0, 18)
    for name in SHAPES:
        if name == "suzanne":
            continue
        lowers = lib.tower(lib.mesh_by_name(name), grid)[: len(grid)]
        lines += [f"regime {name} {d:.17g} " + " ".join(f"{x:.17g}" for x in p) for d, p in zip(grid, lowers)]
    (HERE / "data" / "shapes" / "towers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def check() -> int:
    """Every prepared file against the manifest: the number that differ (0 is a pass)."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    bad = 0
    for name, entry in manifest["shapes"].items():
        for key in ("prepared", "original"):
            if key not in entry:
                continue
            path = OUT / entry[key]["file"]
            got = sha256(path) if path.exists() else "missing"
            ok = got == entry[key]["sha256"]
            bad += not ok
            print(f"{name} {key}: {'ok' if ok else 'DIFFERS'} {got[:16]}")
    return bad


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] not in ("prepare", "originals", "towers", "check"):
        raise SystemExit(__doc__)
    record = "--record" in args
    if args[0] == "prepare":
        prepare(record)
    elif args[0] == "originals":
        originals(record)
    elif args[0] == "towers":
        towers()
    else:
        raise SystemExit(1 if check() else 0)


if __name__ == "__main__":
    main()
