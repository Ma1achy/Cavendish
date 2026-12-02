"""The two pictures of TASK-S25-27 (docs/slices/S25.md 7.21) from the flicker test's frames.

Run the flicker test with `CAV_FLICKER_OUT` naming a folder, then this script on that folder:

    CAV_FLICKER_OUT=<dir> cargo xtask test gpu_the_seams_dither_does_not_crawl
    python docs/slices/S25/dither/pictures.py <dir>

It writes, next to this script, `before-after-flicker-points.png` (the frame-0 picture tinted by
level, the flickering points magenta: the levels counted to the box's edge above, as built below)
and `before-after-frame-strip.png` (the right half of frames 2 to 6, before above and after below).
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent
FRAMES = range(2, 7)
GAP = 4


def stacked(top: Image.Image, bottom: Image.Image, labels: tuple[str, str]) -> Image.Image:
    """`top` above `bottom`, a gap between, each labelled in its corner."""
    width = max(top.width, bottom.width)
    out = Image.new("RGB", (width, top.height + GAP + bottom.height), "white")
    out.paste(top, (0, 0))
    out.paste(bottom, (0, top.height + GAP))
    draw = ImageDraw.Draw(out)
    for y, label in ((0, labels[0]), (top.height + GAP, labels[1])):
        draw.rectangle((0, y, 8 + 6 * len(label), y + 14), fill = "black")
        draw.text((4, y + 2), label, fill = "white")
    return out


def strip(folder: Path, arm: str) -> Image.Image:
    """The right half of frames 2 to 6 of `arm`, side by side, each numbered."""
    frames = [Image.open(folder / f"slide-{arm}-{k:02}.png").convert("RGB") for k in FRAMES]
    half = [f.crop((f.width // 2, 0, f.width, f.height)) for f in frames]
    out = Image.new("RGB", (sum(h.width for h in half) + GAP * (len(half) - 1), half[0].height), "white")
    x = 0
    draw = ImageDraw.Draw(out)
    for k, h in zip(FRAMES, half, strict = True):
        out.paste(h, (x, 0))
        draw.text((x + 4, h.height - 14), f"frame {k}", fill = "white")
        x += h.width + GAP
    return out


def main(folder: Path) -> None:
    """Writes both pictures from the frames in `folder`."""
    before = Image.open(folder / "flicker-world-dither-before.png").convert("RGB")
    after = Image.open(folder / "flicker-world-dither.png").convert("RGB")
    points = stacked(before, after, ("before: levels to the box's edge", "after"))
    points.save(HERE / "before-after-flicker-points.png")
    frames = stacked(
        strip(folder, "world-dither-before"), strip(folder, "world-dither"), ("before", "after")
    )
    frames.save(HERE / "before-after-frame-strip.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
