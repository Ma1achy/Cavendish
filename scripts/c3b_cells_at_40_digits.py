"""C3b's far cells at 40 digits: is it the piece's closed form or the moments read that is off?

I2 of the S5 review (`docs/slices/S5.md` §7.22). The ignored test
`c3b_s_far_cells_written_for_the_40_digit_reference` (cav-core) writes the worst far-cell points of
C3b's per-cell check beyond 10 cell diagonals, with each piece's `f64` triangles and arm points.
This evaluates each piece's difference `(V(upper) − V(lower))/G` there at 40 digits with the
paper's `mp_reference.field`, unchanged, and sets the `f64` closed form and the moments read
against it:

    closed form  − 40 digits   against the closed form's rounding allowance (P8's law)
    moments read − 40 digits   against the ledger's term (the orders left out)

    C3B_CELLS=c3b_cells.json cargo test -p cav-core --lib -- --ignored c3b_s_far_cells --nocapture
    python scripts/c3b_cells_at_40_digits.py c3b_cells.json
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import TypedDict

import mpmath as mp

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "papers" / "polyhedral-gravity" / "scripts"))
import mp_reference  # noqa: E402  # pyright: ignore[reportMissingTypeStubs]

mp.mp.dps = 40


class Part(TypedDict):
    sign:       float
    potentials: list[float]
    triangles:  list[list[list[float]]]


class Point(TypedDict):
    cell:       int
    ratio:      float
    at:         float
    points:     list[list[float]]
    piece:      float
    by_moments: float
    term:       float
    rounding:   float
    parts:      list[Part]


def potential(part: Part, density: float, point: list[float]) -> mp.mpf:
    """``V/G`` of one signed part at ``point`` (the cell's frame), kg/m, at 40 digits.

    ``mp_reference.field`` gives ``U = ∫dV/r``; the kernel's potential is ``−ρU`` (checked against
    the ``f64`` potentials written beside each part).

    Args:
        part    (Part):        The part's sign and triangles.
        density (float):       kg/m³.
        point   (list[float]): Metres, the cell's frame.
    Returns:
        mp.mpf: The potential over G.
    """
    tris = [[mp_reference.vec(c) for c in t] for t in part["triangles"]]
    u, _ = mp_reference.field(tris, mp_reference.vec(point))
    return -mp.mpf(part["sign"]) * mp.mpf(density) * u


def main() -> None:
    data = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding = "utf-8"))
    density = float(data["density"])
    for name, points in data["geometries"].items():
        print(f"{name}: cell, at (m), ratio as checked; closed form/allowance; moments/term (40 digits)")
        worst_moments = 0.0
        for p in points:
            exact = mp.mpf(0)
            sign_check = 0.0
            for part in p["parts"]:
                lower, upper = (potential(part, density, q) for q in p["points"])
                exact += upper - lower
                for got, want in zip(part["potentials"], (lower, upper)):
                    sign_check = max(sign_check, float(abs(got - want) / abs(want)))
            closed = float(abs(mp.mpf(p["piece"]) - exact))
            moments = float(abs(mp.mpf(p["by_moments"]) - exact))
            worst_moments = max(worst_moments, moments / p["term"])
            print(
                f"  {p['cell']:5d} {p['at']:.3f} {p['ratio']:.3f}; closed form off {closed:.2e} kg/m "
                f"= {closed / p['rounding']:.3f} of its allowance; moments off {moments:.2e} kg/m "
                f"= {moments / p['term']:.3f} of the term; potentials agree to {sign_check:.1e}"
            )
        print(f"  worst moments read over its term: {worst_moments:.3f}")


if __name__ == "__main__":
    main()
