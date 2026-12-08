"""Run every scene in `scenes/` with `cav run` and write `engine.json`: the experiment's phase (rad) of each.

    cargo build --release -p cav
    python3 run_engine.py [path/to/cav] [work dir]

The scene's phase is multiplied by m_Rb / m' (see `make_scenes.py`) to give the experiment's.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import make_scenes as S
import rosi_model as M

HERE = Path(__file__).resolve().parent


def main() -> None:
    cav = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[2] / "target" / "release" / "cav"
    work = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp(prefix = "rosi-"))
    back = M.RB87_MASS / S.mass_for_engine()
    names = sorted({p.stem.split("-", 2)[2] for p in (HERE / "scenes").glob("rosi-*.ron")})
    out: dict[str, dict[str, float]] = {}
    wall: dict[str, float] = {}
    for name in names:
        row: dict[str, float] = {}
        for cfg in ("C", "F"):
            scene = HERE / "scenes" / f"rosi-{cfg}-{name}.ron"
            dest = work / f"{cfg}-{name}"
            t0 = time.perf_counter()
            subprocess.run([str(cav), "run", str(scene), "--out", str(dest)], check = True, capture_output = True)
            wall[f"{cfg}-{name}"] = time.perf_counter() - t0
            sig = np.load(dest / "signal.npy").ravel()
            assert sig.size == 1 and np.isfinite(sig[0]), (scene, sig)
            row[cfg] = float(sig[0]) * back
            row["quad_err_" + cfg] = float(np.load(dest / "error_estimate.npy").ravel()[0]) * back
        row["C-F"] = row["C"] - row["F"]
        out[name] = row
        print(f"{name:14s} C {row['C']:+.12f}  F {row['F']:+.12f}  C-F {row['C-F']:+.12f}")
    rev = json.loads((work / f"C-{names[0]}" / "manifest.json").read_text(encoding = "utf-8"))["numerics"]["engine"]["revision"]
    (HERE / "engine.json").write_text(json.dumps({"engine_revision": rev, "phase_rad": out, "wall_seconds_per_cav_run_this_box": wall}, indent = 1))


if __name__ == "__main__":
    main()
