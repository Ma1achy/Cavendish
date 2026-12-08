"""A post-hoc diagnostic (not a prediction): how the model's C - F phase and its sensitivities to the atoms'
vertical position, the π-pulse time and the clouds' sizes depend on the one number the paper leaves open, the
vertical reference of the atoms ("with respect to the apogee of the lower cloud", "about 6 ms before").

    python3 reference_scan.py        # writes reference_scan.json

`lift` raises both clouds by that much (m) relative to the paper's stated offsets; the paper's own values
(Table 1) are 5 ppm per 0.1 mm of vertical position, 6 ppm per 30 µs of apogee time, 56 ppm per 0.1 mm of
vertical size, 24 ppm per 0.5 mm of horizontal size, 37 ppm per mm of horizontal position.
"""

from __future__ import annotations

import json
from pathlib import Path

import rosi_model as M

HERE = Path(__file__).resolve().parent
R = M.ROSI


def cf(**kw: object) -> float:
    c, f = M.read_cf(cloud = True, **kw)  # type: ignore[arg-type]
    return c - f


def main() -> None:
    rows = []
    s = (R.sigma_z, R.sigma_vz, R.sigma_h, R.sigma_vh)
    print("lift mm | C-F rad | rel. to target | vert.pos 0.1mm | apogee 30us | vert.size 0.1mm | horiz.size 0.5mm | horiz.pos 1mm  (ppm)")
    for lift_mm in (-2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10):
        lift = lift_mm * 1e-3
        b = cf(atoms_lift = lift)
        row = {
            "lift_mm": lift_mm, "C-F_rad": b, "ratio_to_target": abs(b) / R.target,
            "vertical_position_0.1mm_ppm": (cf(atoms_lift = lift + 1e-4) / b - 1) * 1e6,
            "apogee_time_30us_ppm": (cf(atoms_lift = lift, pi_before = R.pi_before + 30e-6) / b - 1) * 1e6,
            "vertical_size_0.1mm_ppm": (cf(atoms_lift = lift, sig = (s[0] + 1e-4, *s[1:])) / b - 1) * 1e6,
            "horizontal_size_0.5mm_ppm": (cf(atoms_lift = lift, sig = (s[0], s[1], s[2] + 5e-4, s[3])) / b - 1) * 1e6,
            "horizontal_position_1mm_ppm": (cf(atoms_lift = lift, atoms_x = 1e-3) / b - 1) * 1e6,
        }
        rows.append(row)
        print(f"{lift_mm:5d} | {b:+.6f} | {row['ratio_to_target']:.5f} | {row['vertical_position_0.1mm_ppm']:+8.1f} | "
              f"{row['apogee_time_30us_ppm']:+8.1f} | {row['vertical_size_0.1mm_ppm']:+8.1f} | "
              f"{row['horizontal_size_0.5mm_ppm']:+8.1f} | {row['horizontal_position_1mm_ppm']:+8.1f}")
    (HERE / "reference_scan.json").write_text(json.dumps(rows, indent = 1))


if __name__ == "__main__":
    main()
