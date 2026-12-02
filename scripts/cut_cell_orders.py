#!/usr/bin/env python3
# pyright: strict
"""Draw S5's demo item 6: how each cut-cell representation converges, from Cavendish's own reads.

    docs/papers/polyhedral-gravity/data/cavendish/conv.json  ──>  cut-cell-orders.svg

The data are the oracle's benchmark (`oracle/tests/benchmark.rs`, `make.py conv`): the paper's five
bodies voxelised at 8 to 64 cells across, read through AION-10's flight 1.5 m from the surface,
against the polyhedral closed form; the gradiometer's error, RMS over four lattice placements. One
panel a body, error against cells across on log axes, one line a representation with its fitted
order in the legend. Nothing is computed here but the drawing.

    python scripts/cut_cell_orders.py --out docs/slices/S5/cut-cell-orders.svg

Needs Python 3.10 only. The inks are the README's (scripts/validation_plots.py), light theme.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "papers" / "polyhedral-gravity" / "data" / "cavendish" / "conv.json"

INK    = "#1d1b19"
PENCIL = "#4f4a42"
OCHRE  = "#b5822e"
FONTS  = (
    "'Helvetica Neue',Helvetica,Arial,'Liberation Sans',Arimo,'Nimbus Sans','DejaVu Sans',sans-serif"
)

# The representations as the benchmark names them, in the engine's words, with each line's dashes.
REPRESENTATIONS: list[tuple[str, str, str]] = [
    ("zero_one_raw", "0/1",      "2 3"),
    ("ss4",          "Sampled",  "6 3"),
    ("frac",         "Fill",     ""),
    ("frac_cen",     "Centroid", "1 3"),
    ("frac_cen_q",   "Second",   "8 3 1 3"),
]
BODIES: list[tuple[str, str]] = [
    ("cube_aligned", "aligned cube"),
    ("cube",         "turned cube"),
    ("icosahedron",  "icosahedron"),
    ("plate",        "turned plate"),
    ("sphere",       "icosphere"),
]

PANEL_W = 300
PANEL_H = 260
MARGIN  = 56
LEGEND  = 150


# ======================================== THE DATA ========================================


@dataclass(frozen = True)
class Line:
    """One representation's convergence on one body.

    Attributes:
        label  (str):                       The representation's name.
        dashes (str):                       Its SVG dash pattern ("" for solid).
        points (list[tuple[float, float]]): ``(cells across, gradiometer error in rad)``.
        order  (float):                     The fitted order the benchmark records.
    """

    label:  str
    dashes: str
    points: list[tuple[float, float]]
    order:  float


def lines(data: dict[str, object], body: str) -> list[Line]:
    """The lines of `body` at 1.5 m from the benchmark's data.

    Args:
        data (dict[str, object]): conv.json, parsed.
        body (str):               The body's key.
    Returns:
        list[Line]: One a representation, in REPRESENTATIONS' order.
    """
    reps = cast(
        dict[str, dict[str, object]],
        cast(
            dict[str, object],
            cast(dict[str, object], cast(dict[str, object], data[body])["1.5"])["real"],
        )["reps"],
    )
    out: list[Line] = []
    for key, label, dashes in REPRESENTATIONS:
        rep = reps[key]
        n = cast(list[float], rep["n"])
        err = cast(list[float], rep["err"])
        out.append(
            Line(
                label,
                dashes,
                [(float(a), float(b)) for a, b in zip(n, err)],
                float(cast(float, rep["order"])),
            )
        )
    return out


# ====================================== THE DRAWING =======================================


def panel(x0: float, y0: float, title: str, body: list[Line], lo: int, hi: int) -> list[str]:
    """One body's panel at `(x0, y0)`: log axes from 8 to 64 cells and 10^lo to 10^hi rad."""
    out: list[str] = []
    def px(n: float) -> float:
        return x0 + (math.log2(n) - 3.0) / 3.0 * PANEL_W
    def py(e: float) -> float:
        return y0 + (hi - math.log10(max(e, 10.0 ** lo))) / (hi - lo) * PANEL_H
    out.append(
        f'<rect x="{x0}" y="{y0}" width="{PANEL_W}" height="{PANEL_H}" fill="none" '
        f'stroke="{PENCIL}" stroke-width="0.6"/>'
    )
    for d in range(lo, hi + 1):
        y = py(10.0 ** d)
        out.append(
            f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + PANEL_W}" y2="{y:.1f}" stroke="{PENCIL}" '
            f'stroke-width="0.25"/>'
        )
        out.append(f'<text x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end">1e{d}</text>')
    for n in (8, 16, 32, 64):
        x = px(n)
        out.append(f'<text x="{x:.1f}" y="{y0 + PANEL_H + 16}" text-anchor="middle">{n}</text>')
    out.append(
        f'<text x="{x0 + PANEL_W / 2}" y="{y0 - 8}" text-anchor="middle" '
        f'font-weight="bold">{escape(title)}</text>'
    )
    for line in body:
        path = " ".join(
            f"{'M' if i == 0 else 'L'}{px(n):.1f},{py(e):.1f}" for i, (n, e) in enumerate(line.points)
        )
        dash = f' stroke-dasharray="{line.dashes}"' if line.dashes else ""
        colour = OCHRE if line.label == "Second" else INK
        out.append(
            f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="1.4"{dash}/>'
        )
        n, e = line.points[-1]
        out.append(
            f'<text x="{px(n) + 4:.1f}" y="{py(e) + 4:.1f}" font-size="10">{line.order:.1f}</text>'
        )
    return out


def draw(data: dict[str, object]) -> str:
    """The whole figure as SVG text: the five panels in a row of three and a row of two, and the
    legend."""
    every = [e for body, _ in BODIES for line in lines(data, body) for _, e in line.points]
    lo, hi = math.floor(math.log10(min(every))), math.ceil(math.log10(max(every)))
    width = MARGIN + 3 * (PANEL_W + MARGIN)
    height = 2 * (PANEL_H + MARGIN) + 60
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="{FONTS}" font-size="11" fill="{INK}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{MARGIN}" y="22" font-size="13" font-weight="bold">Gradiometer error (rad) '
        'against cells across, 1.5 m from the surface, RMS over four placements; the fitted order at '
        'each line\'s end</text>',
    ]
    for i, (body, title) in enumerate(BODIES):
        x0 = MARGIN + (i % 3) * (PANEL_W + MARGIN)
        y0 = 50 + (i // 3) * (PANEL_H + MARGIN)
        out += panel(x0, y0, title, lines(data, body), lo, hi)
    lx, ly = MARGIN + 2 * (PANEL_W + MARGIN) + 20, 50 + PANEL_H + MARGIN + 20
    for k, (_, label, dashes) in enumerate(REPRESENTATIONS):
        y = ly + 22 * k
        dash = f' stroke-dasharray="{dashes}"' if dashes else ""
        colour = OCHRE if label == "Second" else INK
        out.append(
            f'<line x1="{lx}" y1="{y}" x2="{lx + 40}" y2="{y}" stroke="{colour}" '
            f'stroke-width="1.4"{dash}/>'
        )
        out.append(f'<text x="{lx + 48}" y="{y + 4}">{label}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description = "S5's demo item 6: the cut-cell representations' convergence."
    )
    parser.add_argument("--data", type = Path, default = DATA)
    parser.add_argument("--out", type = Path, required = True)
    args = parser.parse_args()
    data = cast(
        dict[str, object], json.loads(cast(Path, args.data).read_text(encoding = "utf-8"))
    )
    cast(Path, args.out).write_text(draw(data), encoding = "utf-8")


if __name__ == "__main__":
    main()
