"""The NHTSA inertia rows of `nhtsa_rows.csv` and everything the note derives from them (through-origin fits, class targets).

Run `python -I nhtsa.py` to print the fits and the class targets. Every other script takes its targets from here.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(kind: str | None = None) -> list[dict]:
    """All rows (or only 'base' / 'loaded'), numeric fields as floats."""
    with open(HERE / "nhtsa_rows.csv") as f:
        out = list(csv.DictReader(r for r in f if not r.startswith("#")))
    for r in out:
        for k in ("mass", "L", "T", "roof", "a", "h", "Iyy", "Ixx", "Izz"):
            r[k] = float(r[k])
    return [r for r in out if kind is None or r["kind"] == kind]


def through_origin(sel: list[dict], axis: str) -> tuple[float, float]:
    """Least-squares coefficient c of I = c M s^2 (s = L for Iyy, Izz; T for Ixx) and the rms relative residual."""
    col, s = {"yy": ("Iyy", "L"), "zz": ("Izz", "L"), "xx": ("Ixx", "T")}[axis]
    x = [r["mass"] * r[s] ** 2 for r in sel]
    y = [r[col] for r in sel]
    c = sum(a * b for a, b in zip(x, y)) / sum(a * a for a in x)
    rms = math.sqrt(sum((c * a / b - 1) ** 2 for a, b in zip(x, y)) / len(x))
    return c, rms


def targets(group: str) -> dict:
    """Class means of the NHTSA rows (base rows only): front fraction, h / roof, ky / L, kz / L, kx / T, and n.

    'compact': the six compact cars; 'car': compact and sedans without the two old-IPMD rows; 'suv': the seven SUVs.
    """
    base = rows("base")
    sel = {
        "compact": [r for r in base if r["class"] == "compact"],
        "car": [r for r in base if r["class"] in ("compact", "sedan") and not r["flag"]],
        "suv": [r for r in base if r["class"] == "suv"],
    }[group]
    mean = lambda f: sum(f(r) for r in sel) / len(sel)  # noqa: E731
    return {
        "front": mean(lambda r: 1 - r["a"] / r["L"]), "h_roof": mean(lambda r: r["h"] / r["roof"]),
        "ky_l": mean(lambda r: math.sqrt(r["Iyy"] / r["mass"]) / r["L"]), "kz_l": mean(lambda r: math.sqrt(r["Izz"] / r["mass"]) / r["L"]),
        "kx_t": mean(lambda r: math.sqrt(r["Ixx"] / r["mass"]) / r["T"]), "n": len(sel),
    }


def pitch_target() -> float:
    """The pitch radius of gyration over wheelbase of the 16-row through-origin regression, sqrt(c_yy): V1's 'regressed target'."""
    return math.sqrt(through_origin(rows("base"), "yy")[0])


def main() -> None:
    allr, base = rows(), rows("base")
    print(f"{len(base)} base rows and {len(allr) - len(base)} loaded rows")
    for label, sel in (("all 20 rows", allr), ("16 base rows", base), ("14 base rows without the two old-IPMD ones", [r for r in base if not r["flag"]])):
        print(label + ": " + ", ".join(f"I{ax} = {c:.4f} M {'T' if ax == 'xx' else 'L'}^2 (rms {rms * 100:.1f} %)" for ax in ("yy", "zz", "xx") for c, rms in [through_origin(sel, ax)]))
    print(f"pitch target sqrt(c_yy) = {pitch_target():.3f} (the compact-class mean is {targets('compact')['ky_l']:.3f}, the SUV mean {targets('suv')['ky_l']:.3f})")
    for g in ("compact", "car", "suv"):
        t = targets(g)
        print(f"{g:8s} n={t['n']}  front {t['front']:.3f}  h/roof {t['h_roof']:.3f}  ky/L {t['ky_l']:.3f}  kz/L {t['kz_l']:.3f}  kx/T {t['kx_t']:.3f}")


if __name__ == "__main__":
    main()
