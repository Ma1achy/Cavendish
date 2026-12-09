"""Download the ten shapes' meshes, repaired as the shapes study repairs them, and write each as
`<out>/<name>/triangles.npy` (flat float64, nine numbers a triangle, metres, the study's frame:
largest extent 1 m, centred, wound outwards).

Usage: python3 -I export_meshes.py <out_dir> <cache_dir> [name ...]

The meshes are downloaded from their pinned sources and checked against the pinned SHA-256 hashes
of `shapes_lib.SOURCES`; nothing is committed (paper Appendix "Mesh sources and repair"). Run it
with an out_dir and cache_dir outside the repository.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1] / "exact-skin-and-partial-fill" / "shapes"
NAMES = ["sphere", "torus", "teapot", "suzanne", "bunny", "spot", "bracket", "dragon", "armadillo", "buddha"]


def main() -> None:
    out, cache = Path(sys.argv[1]), Path(sys.argv[2])
    names = sys.argv[3:] or NAMES
    sys.path.insert(0, str(STUDY))
    import shapes_lib as sl

    cache.mkdir(parents=True, exist_ok=True)
    sl.CACHE = cache
    for name in names:
        mesh = sl.mesh_by_name(name)
        tris = np.ascontiguousarray(mesh.tris, dtype=np.float64)
        (out / name).mkdir(parents=True, exist_ok=True)
        np.save(out / name / "triangles.npy", tris.reshape(-1))
        lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
        print(f"{name}: {len(tris)} triangles, extent {np.round(hi - lo, 4).tolist()}", flush=True)


if __name__ == "__main__":
    main()
