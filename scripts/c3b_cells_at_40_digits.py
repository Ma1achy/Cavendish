"""C3b's far cells at 40 digits: the referee of the per-cell check beyond 10 cell diagonals.

I2 of the S5 review (`docs/slices/S5.md` §7.22). The ignored test
`c3b_s_far_cells_written_for_the_40_digit_reference` (cav-core) writes, for every far cell of
C3b's two geometries, the arm point pair where its ledger term is largest and the one where its
`f64` check is worst beyond 10 diagonals, with the piece's `f64` triangles and arm points (one JSON
object a line). This evaluates each piece's difference `(V(upper) − V(lower))/G` there at 40
digits with the paper's `mp_reference.field`, unchanged, prints how the `f64` closed form fares
against it, and writes the fixture the quick tier checks the moments reads against:

    C3B_CELLS=cells.jsonl cargo test -p cav-core --lib --release -- --ignored c3b_s_far_cells
    python scripts/c3b_cells_at_40_digits.py cells.jsonl oracle/fixtures/c3b/far_cells.txt

A fixture line: geometry, cell, then as hexadecimal f64 bits the launch height, the two arm
rises, the piece's hash (FNV-1a over its centre, signs and vertices), and the 40-digit value as a
double-double (hi, lo).
"""

from __future__ import annotations

import json
import pathlib
import struct
import sys
from typing import TypedDict

import mpmath as mp

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "papers" / "polyhedral-gravity" / "scripts"))
import mp_reference  # noqa: E402  # pyright: ignore[reportMissingTypeStubs]

mp.mp.dps = 40


class Part(TypedDict):
    sign:      float
    triangles: list[list[list[float]]]


class Point(TypedDict):
    bits:   list[int]
    lower:  list[float]
    upper:  list[float]
    closed: int
    shape:  int


class Cell(TypedDict):
    geometry: str
    cell:     int
    density:  float
    parts:    list[Part]
    points:   list[Point]


def _float(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def _hex(x: float) -> str:
    return f"{struct.unpack('<Q', struct.pack('<d', x))[0]:016x}"


def difference(cell: Cell, point: Point) -> mp.mpf:
    """The piece's ``(V(upper) − V(lower))/G``, kg/m, at 40 digits.

    ``mp_reference.field`` gives ``U = ∫dV/r``; the kernel's potential over G is ``−ρU`` for each
    signed part.

    Args:
        cell  (Cell):  The piece: its density and signed parts, the cell's frame.
        point (Point): The two arm points, metres, the cell's frame.
    Returns:
        mp.mpf: The difference.
    """
    total = mp.mpf(0)
    for part in cell["parts"]:
        tris = [[mp_reference.vec(c) for c in t] for t in part["triangles"]]
        upper, _ = mp_reference.field(tris, mp_reference.vec(point["upper"]))
        lower, _ = mp_reference.field(tris, mp_reference.vec(point["lower"]))
        total += -mp.mpf(part["sign"]) * mp.mpf(cell["density"]) * (upper - lower)
    return total


def main() -> None:
    cells: list[Cell] = [
        json.loads(line)
        for line in pathlib.Path(sys.argv[1]).read_text(encoding = "utf-8").splitlines()
        if line
    ]
    lines = [
        "# C3b's far cells at 40 digits (docs/slices/S5.md 7.22, I2), by "
        "scripts/c3b_cells_at_40_digits.py:",
        "# geometry cell height lower upper (f64 bits) shape (the piece's FNV-1a) reference_hi "
        "reference_lo, in hex.",
    ]
    worst: dict[str, float] = {}
    for cell in cells:
        for point in cell["points"]:
            exact = difference(cell, point)
            hi = float(exact)
            lo = float(exact - mp.mpf(hi))
            closed = _float(point["closed"])
            off = float(abs(mp.mpf(closed) - exact) / abs(exact)) if exact != 0 else 0.0
            worst[cell["geometry"]] = max(worst.get(cell["geometry"], 0.0), off)
            height, lower, upper = (_hex(_float(b)) for b in point["bits"])
            lines.append(
                f"{cell['geometry']} {cell['cell']} {height} {lower} {upper} "
                f"{point['shape']:016x} {_hex(hi)} {_hex(lo)}"
            )
    for name, off in worst.items():
        print(f"{name}: the f64 closed form within {off:.2e} of the 40-digit difference, the worst")
    pathlib.Path(sys.argv[2]).parent.mkdir(parents = True, exist_ok = True)
    pathlib.Path(sys.argv[2]).write_text("\n".join(lines) + "\n", encoding = "utf-8")
    print(f"{len(lines) - 2} points written to {sys.argv[2]}")


if __name__ == "__main__":
    main()
