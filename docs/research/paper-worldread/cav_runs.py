"""Run `cav run` on the scenes of `scenes.py` and write what each reads (criterion W7).

Usage: python3 -I cav_runs.py <cav_binary> <scenes_dir> <out_json>

For every scene in `<scenes_dir>/manifest.json` runs `cav run <scene> --out <bundle>` (from
`<scenes_dir>`), reads each tower's targets-channel phase (`channel.npy`, first channel, rad; the
first shot: the bodies are static, so every shot is the same) and the run's own quadrature estimate
(`error_estimate.npy`), and the wall time of the run. Writes one record a scene.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def main() -> None:
    cav, scenes, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
    manifest = json.loads((scenes / "manifest.json").read_text())
    records = []
    for entry in manifest:
        bundle = scenes / f"bundle-{entry['scene'].removesuffix('.ron')}"
        started = time.perf_counter()
        done = subprocess.run(
            [cav, "run", str(scenes / entry["scene"]), "--out", str(bundle)],
            cwd=scenes, capture_output=True, text=True, check=False,
        )
        seconds = time.perf_counter() - started
        if done.returncode != 0:
            raise SystemExit(f"{entry['scene']}: {done.stderr or done.stdout}")
        manifest_json = json.loads((bundle / "manifest.json").read_text())
        if not manifest_json.get("settled", False):
            raise SystemExit(f"{entry['scene']}: the run did not settle: {done.stdout.strip()}")
        channel = np.load(bundle / "channel.npy")
        valid = np.load(bundle / "valid.npy")
        first = [float(channel[0, k, 0]) for k in range(channel.shape[1]) if valid[0, k]]
        estimate = [float(x) for x in np.load(bundle / "error_estimate.npy")]
        records.append({**entry, "phase": first, "estimate": estimate, "seconds": seconds, "stdout": done.stdout.strip()})
        print(entry["scene"], first, f"{seconds:.1f} s", flush=True)
    out.write_text(json.dumps(records, indent=1))


if __name__ == "__main__":
    main()
