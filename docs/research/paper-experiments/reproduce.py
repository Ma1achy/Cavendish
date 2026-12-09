"""E3-E6: the reproduction of Rosi et al. 2014's C - F phase and the paper's own sensitivities.

    python3 reproduce.py             # writes reproduce.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import rosi_model as M

HERE = Path(__file__).resolve().parent
R = M.ROSI


def cf(**kw: object) -> float:
    c, f = M.read_cf(**kw)  # type: ignore[arg-type]
    return c - f


def ppm(a: float, b: float) -> float:
    """Relative change from b to a, parts per million."""
    return (a / b - 1.0) * 1e6


def main() -> None:
    out: dict[str, object] = {}
    point = cf()
    cloud = cf(cloud = True)
    sign = "negative" if point < 0 else "positive"
    out["E3"] = {
        "G_paper": R.g_paper, "target_rad": R.target,
        "point_atoms_C-F_rad": point, "cloud_average_C-F_rad": cloud, "sign_in_engine_convention": sign,
        "ratio_point_over_target": abs(point) / R.target, "ratio_cloud_over_target": abs(cloud) / R.target,
        "tolerance_relative": 2e-3,
        "pass_cloud": bool(abs(abs(cloud) / R.target - 1.0) <= 2e-3),
        "cloud_correction_ppm": ppm(cloud, point),
        # what the miss implies about G, if all of it were the cylinders' mass and G
        "G_implied_m3kg-1s-2": R.g_paper * R.target / abs(cloud),
        "G_codata_over_G_paper_ppm": ppm(R.g_codata, R.g_paper),
        "at_codata_G_C-F_rad": cf(g_big = R.g_codata, cloud = True),
        "phase_total_if_cylinders_are_97pct_at_codata": cf(g_big = R.g_codata, cloud = True) / R.cylinders_share,
        "mass_sensitivity_rel_per_kg_total": 1.0 / R.total_mass,
    }
    print(f"E3 point {point:+.6f}  cloud {cloud:+.6f}  target {R.target:.6f}  ratio {abs(cloud) / R.target:.5f}  "
          f"({ppm(cloud, point):+.0f} ppm from the cloud average)")
    # E4: the paper's Table 1
    t: dict[str, object] = {}
    base_c = cf(cloud = True)
    sizes = (R.sigma_z, R.sigma_vz, R.sigma_h, R.sigma_vh)
    t["vertical_size_0.1mm"] = {"model_ppm": ppm(cf(cloud = True, sig = (R.sigma_z + 1e-4, *sizes[1:])), base_c), "paper_ppm": 56}
    t["horizontal_size_0.5mm"] = {"model_ppm": ppm(cf(cloud = True, sig = (sizes[0], sizes[1], R.sigma_h + 5e-4, sizes[3])), base_c), "paper_ppm": 24}
    t["vertical_position_0.1mm"] = {"model_ppm": ppm(cf(cloud = True, atoms_lift = 1e-4), base_c), "paper_ppm": 5}
    t["horizontal_position_1mm"] = {"model_ppm": ppm(cf(cloud = True, atoms_x = 1e-3), base_c), "paper_ppm": 37}
    t["apogee_time_30us"] = {"model_ppm": ppm(cf(cloud = True, pi_before = R.pi_before + 30e-6), base_c), "paper_ppm": 6}
    # cylinders' radial position, 10 µm: all together, and each independently (root sum of squares over the 48 coordinates)
    t["radial_position_10um_all_together"] = {"model_ppm": ppm(cf(cloud = True, radial = 1e-5), base_c), "paper_ppm": 38}
    ins = M.instrument()
    base = np.array([0.0, 0.0, M.base_height()])
    rss = 0.0
    for cfg in ("C", "F"):
        cyl0 = M.cylinders(cfg)
        sgn = 1.0 if cfg == "C" else -1.0
        for i in range(len(cyl0)):
            for ax in (0, 1):
                v = []
                for s in (+1, -1):
                    cc = cyl0.copy()
                    cc[i, ax] += s * 1e-5
                    v.append(M.read(M.cylinder_potential(cc, R.radius, R.height, R.density), ins, base))
                rss += ((v[0] - v[1]) / 2.0 * (R.g_paper / M.F.BIG_G)) ** 2
    t["radial_position_10um_each_independent_xy"] = {"model_ppm": float(np.sqrt(rss)) / abs(point) * 1e6, "paper_ppm": 38}
    for k, v in t.items():
        v["ratio_model_over_paper"] = abs(v["model_ppm"]) / v["paper_ppm"]  # type: ignore[index]
        print(f"E4 {k:45s} model {v['model_ppm']:+9.2f} ppm   paper {v['paper_ppm']:>3d}   ratio {v['ratio_model_over_paper']:.2f}")  # type: ignore[index]
    out["E4"] = t
    # E5: air
    out["E5"] = {"rho_W": R.density, "air_ppm_for_1.1": -1.1 / R.density * 1e6, "air_ppm_for_1.2": -1.2 / R.density * 1e6,
                 "paper_correction_to_G_ppm": 60.0, "paper_uncertainty_ppm": 6.0,
                 "air_density_that_gives_60ppm": 60e-6 * R.density}
    print(f"E5 air: {-1.2 / R.density * 1e6:+.1f} ppm at 1.2 kg/m^3; 60 ppm needs rho_air = {60e-6 * R.density:.3f} kg/m^3")
    # E6: the timing
    e6 = {}
    for ms in (-6, -5, 0, 5, 6):
        e6[str(ms)] = cf(cloud = True, pi_before = -ms * 1e-3)  # positive ms = after the apogee
    out["E6_pi_pulse_ms_after_apogee"] = e6
    out["E6_derivative_rad_per_ms"] = (e6["-5"] - e6["-6"]) / 1.0
    for k, v in e6.items():
        print(f"E6 π pulse {int(k):+d} ms from apogee: C-F {v:+.6f}  ({ppm(v, base_c):+.0f} ppm from -6 ms)")
    # other assumptions
    other = {}
    other["gravity_9.79"] = ppm(cf(cloud = True, gravity = 9.79), base_c)
    other["gravity_9.81"] = ppm(cf(cloud = True, gravity = 9.81), base_c)
    other["density_+1e-3"] = ppm(cf(cloud = True, rho = R.density * 1.001), base_c)
    other["atoms_lift_1mm"] = ppm(cf(cloud = True, atoms_lift = 1e-3), base_c)
    other["atoms_lift_1cm"] = ppm(cf(cloud = True, atoms_lift = 1e-2), base_c)
    other["cylinders_lift_1mm"] = ppm(cf(cloud = True, lift = 1e-3), base_c)
    other["sigma_z_x2"] = ppm(cf(cloud = True, sig = (2 * R.sigma_z, *sizes[1:])), base_c)
    other["sigma_all_x0"] = ppm(point, base_c)
    out["other_assumptions_ppm"] = other
    for k, v in other.items():
        print(f"   {k:22s} {v:+10.1f} ppm")
    (HERE / "reproduce.json").write_text(json.dumps(out, indent = 1))


if __name__ == "__main__":
    main()
