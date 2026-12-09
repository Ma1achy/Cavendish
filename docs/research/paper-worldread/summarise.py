"""Read the harness's JSON lines and print the tables of the note (paper-worldread.md).

Usage: python3 -I summarise.py <data_dir> <stem> [section ...]
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def load(data: Path, stem: str) -> list[dict]:
    rows = []
    for path in sorted(data.glob(f"{stem}-*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                for k, v in list(row.items()):
                    if v == "inf":
                        row[k] = math.inf
                rows.append(row)
    return rows


def rms_worst(rows: list[dict]) -> float:
    """RMS over placements of the worst direction's |error| (the paper's measure)."""
    by_p: dict[int, float] = defaultdict(float)
    for r in rows:
        by_p[r["p"]] = max(by_p[r["p"]], abs(r["err"]))
    return math.sqrt(sum(v * v for v in by_p.values()) / len(by_p))


if __name__ == "__main__":
    data, stem = Path(sys.argv[1]), sys.argv[2]
    rows = load(data, stem)
    print(len(rows), "records")
    for r in rows[:3]:
        print(r)
