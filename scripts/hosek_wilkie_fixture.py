#!/usr/bin/env python3
"""Generate the offline Hosek-Wilkie v1.4a daytime sky radiance fixture (TASK-S21-28, T-ATM1).

    ArHosekSkyModelData_Spectral.h (v1.4a, BSD-3)
        -->  crates/cav-core/tests/fixtures/sky/hosek_wilkie_200.csv

Evaluates the published analytical spectral sky-dome model of Lukas Hosek and Alexander Wilkie
("An Analytic Model for Full Spectral Sky-Dome Radiance", ACM TOG 31(4):95, 2012, C release 1.4a,
3-clause BSD licence) at wavelengths (680, 550, 440) nm in physical units of mW / (m^2 sr nm)
across 200 deterministic daytime states (5 solar elevations x 2 visibilities x 2 ground albedos x
10 sky-dome directions).

The committed CSV is an independent validation oracle for `cav_core::atmosphere` (daytime sanity
floor within Bruneton 2017 Table 3's RMSE spread) and is never regenerated to make a test pass.

Usage:
    python scripts/hosek_wilkie_fixture.py --hosek-header path/to/ArHosekSkyModelData_Spectral.h
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Sequence


# ======================================= CONSTANTS ========================================

OUT_CSV: Path = (
    Path(__file__).resolve().parent.parent
    / "crates"
    / "cav-core"
    / "tests"
    / "fixtures"
    / "sky"
    / "hosek_wilkie_200.csv"
)

WAVELENGTHS_NM: tuple[float, ...] = (680.0, 550.0, 440.0)
BAND_CENTRES_NM: tuple[int, ...] = tuple(320 + 40 * i for i in range(11))

RAYLEIGH_550_PER_M: float = 13.558e-6
RAYLEIGH_SCALE_H_M: float = 8000.0
MIE_SCALE_H_M: float = 1200.0
KOSCHMIEDER_K: float = 3.912
HILLAIRE_VISIBILITY_M: float = 3.912 / (13.558e-6 + 3.996e-6 + 4.40e-6)

SOLAR_ELEVATIONS_DEG: tuple[float, ...] = (15.0, 30.0, 45.0, 60.0, 75.0)
VISIBILITIES_M: tuple[float, ...] = (HILLAIRE_VISIBILITY_M, 50_000.0)
ALBEDOS: tuple[float, ...] = (0.0, 0.3)
SKY_DIRECTIONS_DEG: tuple[tuple[float, float], ...] = (
    (5.0, 180.0),
    (20.0, 90.0),
    (20.0, 180.0),
    (35.0, 60.0),
    (35.0, 120.0),
    (35.0, 180.0),
    (55.0, 45.0),
    (55.0, 90.0),
    (55.0, 180.0),
    (75.0, 135.0),
)

BSD3_HEADER: str = """\
# Hosek-Wilkie v1.4a spectral sky-dome oracle fixture (200 daytime samples, mW / (m^2 sr nm)).
# Generated offline by `scripts/hosek_wilkie_fixture.py` from `ArHosekSkyModelData_Spectral.h`
# (Lukas Hosek and Alexander Wilkie, "An Analytic Model for Full Spectral Sky-Dome Radiance",
# ACM TOG 31(4):95, 2012, version 1.4a, 22 Feb 2013; http://cgg.mff.cuni.cz/projects/SkylightModelling/).
#
# This source is published under the following 3-clause BSD license.
#
# Copyright (c) 2012 - 2013, Lukas Hosek and Alexander Wilkie
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
#     * Redistributions of source code must retain the above copyright
#       notice, this list of conditions and the following disclaimer.
#     * Redistributions in binary form must reproduce the above copyright
#       notice, this list of conditions and the following disclaimer in the
#       documentation and/or other materials provided with the distribution.
#     * None of the names of the contributors may be used to endorse or promote
#       products derived from this software without specific prior written
#       permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
# DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
# (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
# ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""


# ====================================== HOSEK-WILKIE ======================================

def parse_spectral_tables(header_path: Path) -> tuple[list[list[float]], list[list[float]]]:
    """
    Read the 11 spectral shape and radiance coefficient tables from ``ArHosekSkyModelData_Spectral.h``.

    Args:
        header_path (Path): Path to ``ArHosekSkyModelData_Spectral.h``.
    Returns:
        tuple[list[list[float]], list[list[float]]]: ``(datasets, datasets_rad)`` for 320..720 nm.
    """
    text = header_path.read_text(encoding = "utf-8", errors = "ignore")
    arrays: dict[str, list[float]] = {}
    for match in re.finditer(r"double\s+(\w+)\s*\[\s*\]\s*=\s*\{([^}]*)\}", text, re.S):
        name = match.group(1)
        body = re.sub(r"//[^\n]*", "", match.group(2))
        arrays[name] = [float(token) for token in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", body)]
    datasets = [arrays[f"dataset{wl}"] for wl in BAND_CENTRES_NM]
    datasets_rad = [arrays[f"datasetRad{wl}"] for wl in BAND_CENTRES_NM]
    return datasets, datasets_rad


def _bernstein_5(t: float) -> tuple[float, float, float, float, float, float]:
    """Degree-5 Bernstein basis polynomials at ``t`` in ``[0, 1]``."""
    u = 1.0 - t
    return (
        u ** 5,
        5.0 * (u ** 4) * t,
        10.0 * (u ** 3) * (t ** 2),
        10.0 * (u ** 2) * (t ** 3),
        5.0 * u * (t ** 4),
        t ** 5,
    )


def _cook_config(
    dataset:         Sequence[float],
    turbidity:       float,
    albedo:          float,
    solar_elevation: float,
) -> list[float]:
    """Port of ``ArHosekSkyModel_CookConfiguration`` (9 Perez-Hosek shape coefficients)."""
    int_t = int(turbidity)
    rem_t = turbidity - float(int_t)
    s = (solar_elevation / (math.pi / 2.0)) ** (1.0 / 3.0)
    b = _bernstein_5(s)

    def eval_block(offset: int) -> list[float]:
        return [sum(b[k] * dataset[offset + i + 9 * k] for k in range(6)) for i in range(9)]

    low0 = eval_block(9 * 6 * (int_t - 1))
    low1 = eval_block(9 * 6 * 10 + 9 * 6 * (int_t - 1))
    out = [
        (1.0 - albedo) * (1.0 - rem_t) * low0[i] + albedo * (1.0 - rem_t) * low1[i]
        for i in range(9)
    ]
    if int_t == 10:
        return out
    hi0 = eval_block(9 * 6 * int_t)
    hi1 = eval_block(9 * 6 * 10 + 9 * 6 * int_t)
    for i in range(9):
        out[i] += (1.0 - albedo) * rem_t * hi0[i] + albedo * rem_t * hi1[i]
    return out


def _cook_radiance(
    dataset_rad:     Sequence[float],
    turbidity:       float,
    albedo:          float,
    solar_elevation: float,
) -> float:
    """Port of ``ArHosekSkyModel_CookRadianceConfiguration`` (band radiance scale, W/(m^2 sr nm))."""
    int_t = int(turbidity)
    rem_t = turbidity - float(int_t)
    s = (solar_elevation / (math.pi / 2.0)) ** (1.0 / 3.0)
    b = _bernstein_5(s)

    def eval_vec(offset: int) -> float:
        return sum(b[k] * dataset_rad[offset + k] for k in range(6))

    res = (
        (1.0 - albedo) * (1.0 - rem_t) * eval_vec(6 * (int_t - 1))
        + albedo * (1.0 - rem_t) * eval_vec(6 * 10 + 6 * (int_t - 1))
    )
    if int_t == 10:
        return res
    res += (
        (1.0 - albedo) * rem_t * eval_vec(6 * int_t)
        + albedo * rem_t * eval_vec(6 * 10 + 6 * int_t)
    )
    return res


def _radiance_internal(config: Sequence[float], theta: float, gamma: float) -> float:
    """Port of ``ArHosekSkyModel_GetRadianceInternal``."""
    exp_m = math.exp(config[4] * gamma)
    cos_g = math.cos(gamma)
    ray_m = cos_g * cos_g
    denom = (1.0 + config[8] * config[8] - 2.0 * config[8] * cos_g) ** 1.5
    mie_m = (1.0 + cos_g * cos_g) / denom
    zenith = math.sqrt(max(0.0, math.cos(theta)))
    horizon = 1.0 + config[0] * math.exp(config[1] / (math.cos(theta) + 0.01))
    scatter = config[2] + config[3] * exp_m + config[5] * ray_m + config[6] * mie_m + config[7] * zenith
    return horizon * scatter


def spectral_radiance_mw(
    datasets:        Sequence[Sequence[float]],
    datasets_rad:    Sequence[Sequence[float]],
    solar_elev_rad:  float,
    turbidity:       float,
    albedo:          float,
    theta_rad:       float,
    gamma_rad:       float,
    wavelength_nm:   float,
) -> float:
    """
    Evaluate ``arhosekskymodel_radiance`` converted to mW / (m^2 sr nm).

    Args:
        datasets       (Sequence[Sequence[float]]): Shape tables per waveband.
        datasets_rad   (Sequence[Sequence[float]]): Radiance tables per waveband.
        solar_elev_rad (float):                     Sun elevation in radians.
        turbidity      (float):                     Linke turbidity in ``[1, 10]``.
        albedo         (float):                     Ground albedo in ``[0, 1]``.
        theta_rad      (float):                     View zenith angle in radians.
        gamma_rad      (float):                     View-to-sun angle in radians.
        wavelength_nm  (float):                     Wavelength in ``[320, 720]`` nm.
    Returns:
        float: Sky spectral radiance in mW / (m^2 sr nm).
    """
    band = (wavelength_nm - 320.0) / 40.0
    low = int(band)
    if low < 0 or low >= 11:
        return 0.0
    frac = band - float(low)
    cfg0 = _cook_config(datasets[low], turbidity, albedo, solar_elev_rad)
    rad0 = _cook_radiance(datasets_rad[low], turbidity, albedo, solar_elev_rad)
    val0 = _radiance_internal(cfg0, theta_rad, gamma_rad) * rad0
    if frac < 1.0e-6 or low + 1 >= 11:
        return val0 * 1000.0
    cfg1 = _cook_config(datasets[low + 1], turbidity, albedo, solar_elev_rad)
    rad1 = _cook_radiance(datasets_rad[low + 1], turbidity, albedo, solar_elev_rad)
    val1 = _radiance_internal(cfg1, theta_rad, gamma_rad) * rad1
    return ((1.0 - frac) * val0 + frac * val1) * 1000.0


def linke_turbidity_of_visibility(visibility_m: float) -> float:
    """Linke turbidity ``1 + tau_Mie(550) / tau_Rayleigh(550)`` for Koschmieder visibility ``V``."""
    mie_ext = max(0.0, KOSCHMIEDER_K / visibility_m - RAYLEIGH_550_PER_M)
    tau_r = RAYLEIGH_550_PER_M * RAYLEIGH_SCALE_H_M
    tau_m = mie_ext * MIE_SCALE_H_M
    return min(10.0, max(1.0, 1.0 + tau_m / tau_r))


# ========================================== MAIN ==========================================

def write_fixture(header_path: Path, out_path: Path) -> int:
    """
    Generate the 200-row Hosek-Wilkie CSV fixture.

    Args:
        header_path (Path): Path to ``ArHosekSkyModelData_Spectral.h``.
        out_path    (Path): Output CSV path.
    Returns:
        int: Number of sample rows written (200).
    """
    datasets, datasets_rad = parse_spectral_tables(header_path)
    lines: list[str] = [
        BSD3_HEADER.rstrip("\n"),
        "sun_elev_deg,visibility_m,turbidity,albedo,"
        "view_theta_deg,view_az_deg,r_680_mw,g_550_mw,b_440_mw",
    ]
    count = 0
    for sun_elev_deg in SOLAR_ELEVATIONS_DEG:
        sun_elev = math.radians(sun_elev_deg)
        sun_vec = (0.0, math.cos(sun_elev), math.sin(sun_elev))
        for visibility_m in VISIBILITIES_M:
            turbidity = linke_turbidity_of_visibility(visibility_m)
            for albedo in ALBEDOS:
                for theta_deg, az_deg in SKY_DIRECTIONS_DEG:
                    theta = math.radians(theta_deg)
                    az = math.radians(az_deg)
                    view_vec = (
                        math.sin(theta) * math.sin(az),
                        math.sin(theta) * math.cos(az),
                        math.cos(theta),
                    )
                    dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(sun_vec, view_vec))))
                    gamma = math.acos(dot)
                    rgb = [
                        spectral_radiance_mw(
                            datasets       = datasets,
                            datasets_rad   = datasets_rad,
                            solar_elev_rad = sun_elev,
                            turbidity      = turbidity,
                            albedo         = albedo,
                            theta_rad      = theta,
                            gamma_rad      = gamma,
                            wavelength_nm  = wl,
                        )
                        for wl in WAVELENGTHS_NM
                    ]
                    lines.append(
                        f"{sun_elev_deg:.1f},{visibility_m:.4f},{turbidity:.6f},{albedo:.2f},"
                        f"{theta_deg:.1f},{az_deg:.1f},{rgb[0]:.4f},{rgb[1]:.4f},{rgb[2]:.4f}"
                    )
                    count += 1
    out_path.parent.mkdir(parents = True, exist_ok = True)
    out_path.write_text("\n".join(lines) + "\n", encoding = "utf-8")
    return count


def main(argv: Sequence[str]) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description = "Write hosek_wilkie_200.csv from Hosek-Wilkie 1.4a.")
    parser.add_argument(
        "--hosek-header",
        type     = Path,
        required = True,
        help     = "Path to ArHosekSkyModelData_Spectral.h (v1.4a).",
    )
    parser.add_argument(
        "--out",
        type    = Path,
        default = OUT_CSV,
        help    = "Destination CSV fixture path.",
    )
    args = parser.parse_args(list(argv))
    written = write_fixture(header_path = args.hosek_header, out_path = args.out)
    print(f"wrote {written} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
