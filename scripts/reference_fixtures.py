#!/usr/bin/env python3
# pyright: strict
"""Run George's reference scripts with no window and save their arrays as fixtures.

    <clone>/1D_oscillator        ──>  <out>/1d_oscillator/      phase series, periodogram, arm tables
    <clone>/100m_oscillators     ──>  <out>/100m_oscillators/   phase series (GGN only), arm tables
    <clone>/fig2_10m             ──>  <out>/fig2_10m/           panels b, c, d; ULDM; noise; periodograms
    <clone>/fig2_uldm_folding    ──>  <out>/fig2_uldm_folding/  the same, on the 100 m instrument
    <clone>/fig2_folding_map.py  ──>  <out>/fig2_folding_map/   the fold_frequency triangle wave
    <clone>/cuboid               ──>  <out>/cuboid/             the shaky wall: potential table,
                                                                phase series, doubled grid
    <clone>/cylinder             ──>  <out>/cylinder/           cylinder against point mass, the
                                                                sweeps of parts 1 and 2
    <clone>/scaffold             ──>  <out>/scaffold/           48 members, one mode: potential
                                                                table, phase, doubled grid
    <clone>/scaffold_multimode   ──>  <out>/scaffold_multimode/ the same, eight modes
    <clone>/fig2_final.py        ──>  <out>/fig2_final/         a circle tilted about D, 0 to 360°:
                                                                f0 and 2f0 peaks, clean
    <clone>/fig2_circle_summary.py, fig2_directions_1d.py, fig2_multi_directional.py
                                 ──>  <out>/<the same name>/    the circle across D, the line, the
                                                                circles and the spherical pendulum

The S3 cases take minutes to an hour each: ``--only cuboid,cylinder`` runs some of them alone.

The scripts (github.com/Thranduil02/atom-interferometry) have no command line and their lengths are
module constants, so each script's source is executed with those constants replaced, every match of
them, with ``__name__`` set to ``"ref"`` so that ``__main__`` blocks do not run, with ``plt.show`` and
``Figure.savefig`` turned into no-ops, with what the script prints thrown away, and after
``np.random.seed(0)``. Nothing of the scripts' text is in this file or in what it writes.

Every phase series of the S1 cases is saved twice (the S6 sweeps keep only the published one):

    published   the script exactly as published: each arm table holds the arm at (j + 1)·dt and is
                paired with the source at j·dt.
    same_time   the same pipeline with only that one-step offset corrected: each arm table is the
                arm at j·dt (the launch height prepended, the last entry dropped). The trapezoid,
                the window, the clamp at the launch height and the constants are as published.

The clone is untrusted input: run this from outside it, with ``-I``, from a throwaway environment that
has numpy and matplotlib and nothing else.

Usage:
    python -I scripts/reference_fixtures.py <clone-dir> <out-dir> \
        [--only cuboid,cylinder,scaffold,scaffold_multimode,fig2_final,...]

Needs Python 3.10, numpy 2 and matplotlib.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import matplotlib

matplotlib.use("Agg")  # no window, whatever the script asks for

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

Array     = NDArray[np.float64]
Namespace = dict[str, object]

UPSTREAM  = "https://github.com/Thranduil02/atom-interferometry"
COMMIT    = "d7d360ad92837bec929b85091b2bdd9af81d285c"
SEED      = 0
MAX_SHOTS = 20_000   # no run here needs more; a script about to make more is stopped before it starts
ARMS      = ("lower1", "upper1", "lower2", "upper2")
PANELS    = ("b", "c", "d")


# ==================================== RUNNING A SCRIPT ====================================


@dataclass(frozen = True)
class Case:
    """One script and how it is run.

    Attributes:
        script    (str):            The script's file name in the clone.
        directory (str):            The fixture directory's name.
        overrides (dict[str, str]): Module constants to replace, as Python source.
        cycle     (float):          The script's cycle time, seconds: with ``T_total`` it gives the
                                    shots.
    """

    script:    str
    directory: str
    overrides: dict[str, str]
    cycle:     float


def _silence() -> None:
    """Makes ``plt.show`` and ``Figure.savefig`` do nothing: the scripts save to a Desktop path."""
    setattr(plt, "show", lambda *a, **k: None)  # pyright: ignore[reportUnknownLambdaType]
    setattr(
        matplotlib.figure.Figure,
        "savefig",
        lambda self, *a, **k: None,  # pyright: ignore[reportUnknownLambdaType]
    )


def _substituted(source: str, overrides: Mapping[str, str]) -> str:
    """The script's source with every assignment to each overridden constant replaced.

    Every match is replaced, not the first: one script has a docstring line that begins like its
    ``T_total`` assignment, and replacing only that would leave the real constant at a year of
    shots. An override that matches nothing is an error.

    Args:
        source    (str):               The script's text.
        overrides (Mapping[str, str]): Constant names and their new values, as Python source.

    Returns:
        str: The text to execute.
    """
    for name, value in overrides.items():
        pattern   = re.compile(rf"^(\s*){re.escape(name)}(\s*)=(?!=)[^\n;]*", re.M)
        source, n = pattern.subn(
            lambda m, name = name, value = value: f"{m.group(1)}{name}{m.group(2)}= {value} ", source
        )
        if n < 1:
            raise SystemExit(f"override `{name}` matched nothing: the script has changed")
    return source


def _load(clone: Path, case: Case) -> Namespace:
    """Executes a script with its constants replaced and returns its module namespace.

    The number of shots the overrides imply is checked before anything runs, and again afterwards
    against what the script made of them.

    Args:
        clone (Path): The directory of the clone.
        case  (Case): Which script, and with what constants.

    Returns:
        Namespace: The script's globals after it ran.
    """
    total = float(case.overrides["T_total"])
    shots = int(total / case.cycle)
    if not 0 < shots <= MAX_SHOTS:
        raise SystemExit(f"{case.script}: {shots} shots is outside 1 to {MAX_SHOTS}")
    path   = clone / case.script
    source = _substituted(path.read_text(encoding = "utf-8"), case.overrides)
    np.random.seed(SEED)  # the scripts draw noise from the legacy global stream
    namespace: Namespace = {"__name__": "ref"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(source, str(path), "exec"), namespace)  # noqa: S102 - the point of this harness
    plt.close("all")
    if (
        float(cast(float, namespace["T_total"])) != total
        or int(cast(int, namespace["N_cycles"])) != shots
    ):
        raise SystemExit(f"{case.script}: the overrides did not take: T_total = {namespace['T_total']}")
    return namespace


def _array(value: object) -> Array:
    """A copy of ``value`` as contiguous float64."""
    return np.array(np.asarray(value, dtype = np.float64), order = "C", copy = True)


def _number(namespace: Namespace, name: str) -> float:
    return float(cast(float, namespace[name]))


def _constants(namespace: Namespace, names: tuple[str, ...]) -> dict[str, float]:
    """The named module constants as plain floats, for ``meta.json``."""
    return {name: _number(namespace, name) for name in names}


def _plain(value: Mapping[str, object]) -> dict[str, object]:
    """An oscillator dictionary with only what JSON can hold (numbers, strings, booleans)."""
    return {k: v for k, v in value.items() if isinstance(v, (int, float, str, bool))}


def _same_time(table: Array, launch: float) -> Array:
    """An arm table moved back one step: the arm at j·dt where the script's holds it at (j + 1)·dt."""
    return np.concatenate([[launch], table[:-1]])


# ===================================== WRITING A CASE =====================================


def _write(out: Path, case: Case, arrays: Mapping[str, Array], meta: dict[str, object]) -> None:
    """Writes one case's arrays as float64 ``.npy`` files and its ``meta.json``.

    Args:
        out    (Path):                The fixtures' root.
        case   (Case):                The case.
        arrays (Mapping[str, Array]): File stem to array.
        meta   (dict[str, object]):   What else to record; the common fields are added here.
    """
    directory = out / case.directory
    directory.mkdir(parents = True, exist_ok = True)
    for stale in directory.glob("*.npy"):
        stale.unlink()
    for name, array in arrays.items():
        np.save(
            directory / f"{name}.npy",
            np.ascontiguousarray(array, dtype = np.float64),
            allow_pickle = False,
        )
    record: dict[str, object] = {
        "script":     case.script,
        "upstream":   UPSTREAM,
        "commit":     COMMIT,
        "overrides":  case.overrides,
        "seed":       SEED,
        "numpy":      np.__version__,
        "matplotlib": str(getattr(matplotlib, "__version__")),
        "python":     sys.version.split()[0],
        **meta,
        "arrays":     {name: list(array.shape) for name, array in arrays.items()},
    }
    (directory / "meta.json").write_text(json.dumps(record, indent = 2) + "\n", encoding = "utf-8")
    size = sum(f.stat().st_size for f in directory.iterdir())
    print(f"{case.directory:<20} {len(arrays):>3} arrays  {size / 1024:8.1f} kB")


def _offset(published: Array, same_time: Array) -> dict[str, float]:
    """The size of a series and of the one-step offset in it, for ``meta.json`` and the provenance."""
    peak = float(np.max(np.abs(published)))
    return {
        "peak_abs_phase": peak,
        "max_offset_over_peak": float(np.max(np.abs(published - same_time))) / peak,
    }


# ======================================= THE CASES ========================================

_INSTRUMENT = ("m_atom", "hbar", "G", "g", "n", "T", "dt")


def one_d_oscillator(clone: Path, out: Path) -> None:
    """``1D_oscillator``: AION-10, a 1 kg vertical oscillator; 1000 shots.

    The script is module-level code with no function for the phase, so the same-time series is
    recomputed here from the script's own ``potential_difference``, constants and cycle arm tables.
    A control proves the recomputation: with the unshifted tables it must give back the script's
    own series.
    """
    case = Case("1D_oscillator", "1d_oscillator", {"T_total": "2000"}, 2.0)
    ns   = _load(clone, case)
    potential_difference = cast(
        Callable[[Array, Array, float, Array, float], Array], ns["potential_difference"]
    )
    dt, cycles = _number(ns, "dt"), int(cast(int, ns["N_cycles"]))
    window     = int(cast(int, ns["L"]))
    length     = int(cast(int, ns["N_tot"]))
    height     = _array(ns["h_t"])
    index      = np.asarray(ns["sub_idx"], dtype = np.int64)
    scale      = _number(ns, "m_atom") / _number(ns, "hbar")
    distance, mass = _number(ns, "D_0"), _number(ns, "M")
    tables     = {arm: _array(ns[f"{arm}_cycle"]) for arm in ARMS}

    def series(arms: Mapping[str, Array]) -> Array:
        """The script's sliding trapezoid over 2T, subsampled once a cycle, for these arm tables."""
        tiled = {arm: np.tile(table, cycles)[:length] for arm, table in arms.items()}
        integrals: list[Array] = []
        for ifo in ("1", "2"):
            difference = potential_difference(
                tiled[f"lower{ifo}"], tiled[f"upper{ifo}"], distance, height, mass
            )
            running    = np.concatenate(
                ([0.0], np.cumsum(0.5 * (difference[1:] + difference[:-1]) * dt))
            )
            integrals.append(running[window:] - running[:-window])
        return (scale * integrals[0] - scale * integrals[1])[index]

    published = _array(ns["subsample_phase_diff"])
    control   = float(np.max(np.abs(series(tables) - published)) / np.max(np.abs(published)))
    if control > 1e-15:
        raise SystemExit(
            f"1D_oscillator: the recomputation differs from the script by {control:.3e} of the peak"
        )
    launches  = {"lower1": 0.0, "upper1": 0.0, "lower2": 5.0, "upper2": 5.0}
    same_time = series({arm: _same_time(table, launches[arm]) for arm, table in tables.items()})
    arrays: dict[str, Array] = {
        "t":               _array(ns["subsample_times"]),
        "phase_published": published,
        "phase_same_time": same_time,
        "f":               _array(ns["f_k_filtered"]),
        "S_published":     _array(ns["S_phasediff_filtered"]),
        **tables,
    }
    _write(out, case, arrays, {
        "instrument":  {**_constants(ns, _INSTRUMENT), "u0": _number(ns, "u_initial"),
                        "v_kick": _number(ns, "velocity_boost"), "cycle": _number(ns, "cycle_time"),
                        "ifo_heights": [0.0, 5.0]},
        "oscillator":  {"M": mass, "D": distance, "h0": _number(ns, "h_0"), "amp": _number(ns, "A"),
                        "f": _number(ns, "f")},
        "window_samples": window,
        "recomputation_control_relative": control,
        "periodogram": "the script's own DFT: no mean subtraction, DC kept, bins up to and including "
                       "Nyquist",
        **_offset(published, same_time),
    })


def hundred_metre_oscillators(clone: Path, out: Path) -> None:
    """``100m_oscillators``: AICE, oscillator A alone (``phases_multi``: no ULDM, no noise); 4000 shots.
    """
    case = Case("100m_oscillators", "100m_oscillators", {"T_total": "2e4"}, 5.0)
    ns   = _load(clone, case)
    compute   = cast(Callable[[object], Array], ns["compute_phases"])
    published = _array(ns["phases_multi"])
    tables    = {arm: _array(ns[arm]) for arm in ARMS}
    same_time = _with_same_time_arms(ns, lambda: _array(compute(ns["active_oscillators"])))
    active    = cast(list[dict[str, object]], ns["active_oscillators"])
    _write(
        out,
        case,
        {
            "t": _array(ns["t_meas"]),
            "phase_published": published,
            "phase_same_time": same_time,
            **tables,
        },
        {
            "instrument":  {**_constants(ns, (*_INSTRUMENT, "u0", "v_kick", "T_cyc", "delta_r")),
                            "ifo_heights": [0.0, _number(ns, "delta_r")]},
            "oscillators": [_plain(o) for o in active],
            **_offset(published, same_time),
        },
    )


def _with_same_time_arms(ns: Namespace, compute: Callable[[], Array]) -> Array:
    """Runs ``compute`` with the namespace's four arm tables moved back one step, then restores them."""
    kept     = {arm: ns[arm] for arm in ARMS}
    launches = {
        "lower1": 0.0, "upper1": 0.0, "lower2": _number(ns, "delta_r"), "upper2": _number(ns, "delta_r")
    }
    try:
        for arm in ARMS:
            ns[arm] = _same_time(_array(kept[arm]), launches[arm])
        with contextlib.redirect_stdout(io.StringIO()):
            return compute()
    finally:
        ns.update(kept)


def figure_two(clone: Path, out: Path, case: Case) -> None:
    """A ``fig2_*`` script: panels b and c (vertical oscillators) and d (a circle), ULDM, noise,
    periodograms."""
    ns          = _load(clone, case)
    compute     = cast(Callable[..., Array], ns["compute_phases"])
    periodogram = cast(Callable[[Array], tuple[Array, Array]], ns["periodogram"])
    uldm_phase  = cast(Callable[[Array, float, float], Array], ns["uldm_phase_vec"])
    times       = _array(ns["t_meas"])
    shots       = int(cast(int, ns["N_cycles"]))
    arrays: dict[str, Array] = {"t": times}
    oscillators: dict[str, dict[str, object]] = {}
    sizes:       dict[str, dict[str, float]]  = {}
    raw: dict[str, Array] = {}
    for panel in PANELS:
        oscillator = cast(dict[str, object], ns[f"osc_{panel}"])

        def run(oscillator: dict[str, object] = oscillator, circular: bool = panel == "d") -> Array:
            return _array(compute(oscillator, circular = circular))

        with contextlib.redirect_stdout(io.StringIO()):
            raw[panel] = run()
        same_time = _with_same_time_arms(ns, run)
        arrays[f"raw_{panel}_published"] = raw[panel]
        arrays[f"raw_{panel}_same_time"] = same_time
        oscillators[panel] = {**_plain(oscillator), "circular": panel == "d"}
        sizes[panel]       = _offset(raw[panel], same_time)
    uldm = _array(uldm_phase(times, _number(ns, "f_phi"), _number(ns, "m_phi")))
    arrays["uldm"] = uldm
    # The script draws one noise series per panel, in the order a, b, c, d, from one seeded stream.
    np.random.seed(SEED)
    sigma = _number(ns, "shot_noise_asd") / float(np.sqrt(_number(ns, "T_cyc")))
    noise = {panel: _array(np.random.normal(0.0, sigma, shots)) for panel in ("a", *PANELS)}
    for panel, series in noise.items():
        arrays[f"noise_{panel}"] = series
    plotted = {
        "a": uldm + noise["a"],
        "b": raw["b"] + noise["b"],
        "c": raw["c"] + uldm + noise["c"],
        "d": raw["d"] + uldm + noise["d"],
    }
    for panel in PANELS:
        frequencies, clean = periodogram(raw[panel])
        arrays["f"] = _array(frequencies)
        arrays[f"S_clean_{panel}"] = _array(clean)
    for panel, series in plotted.items():
        arrays[f"S_noisy_{panel}"] = _array(periodogram(series)[1])
    for arm in ARMS:
        arrays[arm] = _array(ns[arm])
    frequencies = arrays["f"]
    fundamental = float(cast(float, oscillators["b"]["f"]))
    comb: dict[str, float] = {}
    for k in range(1, 5):  # panel b's comb, µrad/√Hz at the bin nearest each harmonic
        nearest = int(np.argmin(np.abs(frequencies - k * fundamental)))
        comb[f"{k}f0"] = float(np.sqrt(arrays["S_clean_b"][nearest])) * 1e6
    _write(out, case, arrays, {
        "instrument":  {**_constants(ns, (*_INSTRUMENT, "u0", "v_kick", "T_cyc", "delta_r", "f_N")),
                        "ifo_heights": [0.0, _number(ns, "delta_r")]},
        "oscillators": oscillators,
        "uldm":        _constants(ns, ("f_phi", "m_phi", "shot_noise_asd")),
        "panels":      sizes,
        "comb_b_urad_per_rthz": comb,
        "periodogram": "the script's own: (T_cyc/N)·|rfft(y − mean)|², DC dropped",
    })


def folding_map(clone: Path, out: Path) -> None:
    """``fig2_folding_map.py``: its ``fold_frequency`` on a grid from 0 to five times Nyquist."""
    case = Case("fig2_folding_map.py", "fig2_folding_map", {"T_total": "1e3"}, 5.0)
    ns   = _load(clone, case)
    fold = cast(Callable[[float, float], float], ns["fold_frequency"])
    nyquist = _number(ns, "f_N")
    true    = np.linspace(0.0, 5.0 * nyquist, 2001)
    seen    = np.array([fold(float(f), nyquist) for f in true], dtype = np.float64)
    _write(out, case, {"f_true": true, "f_obs": seen}, {"f_N": nyquist})


# ================================== EXTENDED BODIES (S3) ==================================
#
# ``cuboid``, ``cylinder``, ``scaffold`` and ``scaffold_multimode`` (VALIDATION §2.3). Their
# lengths are ``N`` cycles of 2 s (or ``T_total``), and their tables of the potential are module
# constants too, so a second run with the tables' grids doubled measures the scripts' own table
# error: the change in their phase series.


def _statement_end(source: str, start: int) -> int:
    """Where the statement whose right-hand side begins at ``start`` ends: the first newline or
    ``;`` outside brackets, so that an assignment over several lines is replaced whole."""
    depth = 0
    for at in range(start, len(source)):
        char = source[at]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char in "\n;" and depth <= 0:
            return at
    return len(source)


def _replaced(source: str, overrides: Mapping[str, str]) -> str:
    """The script's source with every assignment to each overridden name replaced whole, however
    many lines it takes. An override that matches nothing is an error."""
    for name, value in overrides.items():
        pattern = re.compile(rf"^(\s*){re.escape(name)}(\s*)=(?!=)", re.M)
        pieces: list[str] = []
        at, found = 0, 0
        for match in pattern.finditer(source):
            if match.start() < at:
                continue
            end = _statement_end(source, match.end())
            pieces += [source[at:match.start()], f"{match.group(1)}{name}{match.group(2)}= {value} "]
            at, found = end, found + 1
        if found < 1:
            raise SystemExit(f"override `{name}` matched nothing: the script has changed")
        source = "".join(pieces) + source[at:]
    return source


def _run(
    clone:     Path,
    script:    str,
    overrides: Mapping[str, str],
    shots:     Callable[[Namespace], int],
    expected:  int,
) -> tuple[Namespace, float]:
    """Executes ``script`` with ``overrides`` as ``_load`` does, after checking the shots the
    overrides imply against the cap, and checks the namespace agrees afterwards. Returns the
    namespace and the seconds it took."""
    if not 0 < expected <= MAX_SHOTS:
        raise SystemExit(f"{script}: {expected} shots is outside 1 to {MAX_SHOTS}")
    path   = clone / script
    source = _replaced(path.read_text(encoding = "utf-8"), overrides)
    np.random.seed(SEED)
    namespace: Namespace = {"__name__": "ref"}
    started = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(source, str(path), "exec"), namespace)  # noqa: S102 - the point of this harness
    took = time.perf_counter() - started
    plt.close("all")
    if shots(namespace) != expected:
        raise SystemExit(
            f"{script}: the overrides did not take: {shots(namespace)} shots, not {expected}"
        )
    return namespace, took


def _shots_of(namespace: Namespace) -> int:
    """How many readouts the script made: its ``subsample_times``."""
    return len(_array(namespace["subsample_times"]))


_SCRIPT_CONSTANTS = ("G", "u_initial", "m_atom", "hbar", "wavelength", "T", "g")


def _base(namespace: Namespace, names: tuple[str, ...]) -> dict[str, float]:
    """Named module constants, as floats, that exist in the namespace."""
    return {name: _number(namespace, name) for name in names if name in namespace}


def _members(namespace: Namespace) -> dict[str, Array]:
    """A scaffold's members as columns: centre (dx, dy, dz), mass, radius, length and axis
    (0 = x, 1 = y, 2 = z), each ``[48]``."""
    members = cast(list[dict[str, object]], namespace["members"])
    axis    = {"x": 0.0, "y": 1.0, "z": 2.0}
    return {
        "member_centre": np.array(
            [[float(cast(float, m[k])) for k in ("dx", "dy", "dz")] for m in members]
        ),
        "member_mass":   np.array([float(cast(float, m["M"])) for m in members]),
        "member_radius": np.array([float(cast(float, m["R"])) for m in members]),
        "member_length": np.array([float(cast(float, m["H"])) for m in members]),
        "member_axis":   np.array([axis[str(m["axis"])] for m in members]),
    }


def cuboid(clone: Path, out: Path) -> None:
    """``cuboid``: the shaky wall. Its potential table, its phase series at 20 cycles, and the
    same series with both of its table's grids doubled."""
    case = Case("cuboid", "cuboid", {"N": "20"}, 2.0)
    ns, took = _run(clone, case.script, case.overrides, _shots_of, 20)
    doubled, took2 = _run(
        clone, case.script, {"N": "20", "n_zgrid": "100", "n_x0grid": "100"}, _shots_of, 20
    )
    series, series2 = _array(ns["phase_difference"]), _array(doubled["phase_difference"])
    arrays = {
        "V_grid": _array(ns["V_grid"]), "x0_grid": _array(ns["x0_grid"]), "z_grid": _array(ns["z_grid"]),
        "subsample_times": _array(ns["subsample_times"]), "phase": series, "phase_doubled": series2,
    }
    peak = float(np.max(np.abs(series - series.mean())))
    _write(out, case, arrays, {
        "constants": _base(ns, (*_SCRIPT_CONSTANTS, "n", "dt", "N", "M_cub", "a_cub", "b_cub", "c_cub",
                                "y_0", "z_0", "x_0_centre", "x_0_amp", "f_osc", "n_zgrid", "n_x0grid")),
        "doubled_overrides": {"n_zgrid": 100, "n_x0grid": 100},
        "readout": "shot k is integrated over [t_k - 1, t_k - 1 + 2T], t_k = subsample_times[k] "
                   "(the script's own window)",
        "peak_ac_phase": peak,
        "table_change_over_peak_ac": float(np.max(np.abs(series2 - series))) / peak,
        "seconds": {"run": took, "doubled": took2},
    })


def cylinder(clone: Path, out: Path) -> None:
    """``cylinder``: parts 1 and 2 on subsets of their sweeps, and the cylinder's potential at a
    few points for a check of the potential itself."""
    overrides = {
        "R_sweep": "np.array([0.05, 0.2, 0.5, 1.0, 1.5, 2.5])",
        "H_sweep": "np.array([0.05, 0.5, 2.0, 5, 10.0, 25])",
        "H_vals":  "np.logspace(np.log10(0.05), np.log10(30), 25)[::3]",
        "h0_vals": "[0.0, 1.0, 2.5, 5.0]",
    }
    case = Case("cylinder", "cylinder", overrides, 2.0)
    ns, took = _run(clone, case.script, overrides, _shots_of, 50)
    potential = cast(Callable[..., float], ns["cylinder_potential"])
    # (x, y, z) of the point, then the cylinder: centre (x0, y0, z0), M, R, H.
    points = np.array([
        [0.0, 0.0, z, 3.0, 0.0, h0, 100.0, 0.5, height]
        for z in (0.0, 1.0, 2.5, 5.0, 10.0) for (h0, height) in ((1.0, 1.0), (2.5, 10.0))
    ])
    values = np.array([potential(*row) for row in points])
    h0s    = cast(list[float], ns["h0_vals"])
    results = cast(dict[float, Array], ns["results"])
    refs    = cast(dict[float, float], ns["pm_refs"])
    arrays = {
        "R_sweep": _array(ns["R_sweep"]), "max_R": _array(ns["max_R"]),
        "H_sweep": _array(ns["H_sweep"]), "max_H": _array(ns["max_H"]),
        "pm_max": np.array([_number(ns, "pm_max")]),
        "H_vals": _array(ns["H_vals"]), "h0_vals": _array(h0s),
        "results": np.array([results[h0] for h0 in h0s]), "pm_refs": np.array([refs[h0] for h0 in h0s]),
        "potential_points": points, "potential": values,
    }
    _write(out, case, arrays, {
        "constants": _base(ns, (*_SCRIPT_CONSTANTS, "n_kicks", "dt", "N", "M_total", "x_0_centre",
                                "x_0_amp", "f_osc", "y_0", "z_0_cyl", "H_fixed", "R_fixed", "n_zgrid",
                                "n_x0grid", "M_cyl", "R_cyl", "x_0_cen", "x_0_amp2", "f_osc2", "w_0",
                                "n_x0grid2", "n_zgrid2")),
        "part1": "max_R[i]: largest AC |ΔΦ| of the cylinder (H = H_fixed) at R_sweep[i], centre height "
                 "z_0_cyl; max_H likewise with R = R_fixed; pm_max the point mass",
        "part2": "results[i, j]: largest AC |ΔΦ| of the cylinder (R = R_cyl) at h0_vals[i], H_vals[j]; "
                 "pm_refs[i] the point mass at h0_vals[i]",
        "potential_points": "columns x, y, z, x0, y0, z0, M, R, H: the script's cylinder_potential at "
                            "each row",
        "seconds": {"run": took},
    })


def _scaffold(
    clone:   Path,
    out:     Path,
    case:    Case,
    shots:   int,
    doubled: dict[str, str],
    modes:   bool,
) -> None:
    """A scaffold script: its potential table, its phase series, and the series again with the
    table's grids doubled."""
    ns, took = _run(clone, case.script, case.overrides, _shots_of, shots)
    ns2, took2 = _run(clone, case.script, {**case.overrides, **doubled}, _shots_of, shots)
    series, series2 = _array(ns["pd_ac"]), _array(ns2["pd_ac"])
    arrays = {
        "V_grid": _array(ns["V_grid"]), "alpha_grid": _array(ns["alpha_grid"]),
        "z_grid": _array(ns["z_grid"]),
        "subsample_times": _array(ns["subsample_times"]),
        "phase": _array(ns["phase_diff_raw" if modes else "phase_diff"]), "phase_ac": series,
        "phase_ac_doubled": series2, "amplitudes": _array(ns["amplitudes"]), **_members(ns),
    }
    meta: dict[str, object] = {
        "constants": _base(ns, (*_SCRIPT_CONSTANTS, "n_kicks", "dt", "N", "T_total", "T_cycle",
                                "rho_steel", "R_edge", "L_cube", "N_cubes", "A_bottom", "A_top",
                                "n_zgrid", "n_alpha", "f_osc")),
        "doubled_overrides": doubled,
        "peak_ac_phase": float(np.max(np.abs(series))),
        "table_change_over_peak_ac": (
            float(np.max(np.abs(series2 - series))) / float(np.max(np.abs(series)))
        ),
        "seconds": {"run": took, "doubled": took2},
    }
    if modes:
        meta["modes"] = [_plain(m) for m in cast(list[dict[str, object]], ns["modes"])]
        meta["note_for_george"] = (
            "A_top is 1e-4 m while the script's comment says 1 mm; the fixture keeps 1e-4"
        )
    _write(out, case, arrays, meta)


def scaffold(clone: Path, out: Path) -> None:
    """``scaffold``: one mode at 22.4 Hz, 50 cycles."""
    _scaffold(
        clone,
        out,
        Case("scaffold", "scaffold", {"N": "50"}, 2.0),
        50,
        {"n_zgrid": "60", "n_alpha": "24"},
        False,
    )


def scaffold_multimode(clone: Path, out: Path) -> None:
    """``scaffold_multimode``: eight modes sharing one profile, 200 s (100 shots)."""
    _scaffold(clone, out, Case("scaffold_multimode", "scaffold_multimode", {"T_total": "200"}, 2.0), 100,
              {"n_zgrid": "60", "n_alpha": "24"}, True)


BODIES: dict[str, Callable[[Path, Path], None]] = {
    "cuboid":             cuboid,
    "cylinder":           cylinder,
    "scaffold":           scaffold,
    "scaffold_multimode": scaffold_multimode,
}
"""The S3 cases, by name: each can be run on its own (``--only``), since together they take hours."""



# ================================ MOTION GEOMETRY (S6, G1) ================================
#
# ``fig2_final.py``, ``fig2_circle_summary.py``, ``fig2_directions_1d.py`` and
# ``fig2_multi_directional.py`` (``docs/slices/S6.md`` §3 G1). Their sweeps are in ``__main__``
# blocks, which do not run here, so the harness runs each sweep itself with the script's own
# ``compute_phases``, ``periodogram``, ``fold_frequency`` and ``peak_at`` (``peak_near`` for the
# pendulum). Every series is clean: no ULDM tone and no noise, so a ratio is the geometry's alone
# (the scripts plot it with both added). Only the published series is kept (the arm one step ahead
# of the source, as the scripts run): the ratios are a parity check of the geometry, and the
# one-step offset is covered by the S1 cases.

_AICE = (*_INSTRUMENT, "u0", "v_kick", "T_cyc", "delta_r", "f_N")


def _sweep_tables(
    ns: Namespace, series: Array, fundamental: float, harmonics: int, split: float = 0.0
) -> tuple[Array, Array]:
    """The script's periodogram of each row of ``series`` and the peaks at the folded harmonics.

    Args:
        ns          (Namespace): The script's namespace.
        series      (Array):     ``[angles, shots]`` phase series, rad.
        fundamental (float):     f0, Hz.
        harmonics   (int):       How many harmonics, from f0 up.
        split       (float):     ``peak_near``'s half-width per harmonic number, Hz; 0 for ``peak_at``.

    Returns:
        tuple[Array, Array]: ``[angles, harmonics]`` peak heights in µrad/√Hz, as the scripts read
        them, and the ``[harmonics]`` bin frequencies of the last row, Hz.
    """
    periodogram = cast(Callable[[Array], tuple[Array, Array]], ns["periodogram"])
    fold        = cast(Callable[[float, float], float], ns["fold_frequency"])
    peak_at     = cast(Callable[[Array, Array, float], tuple[float, float]], ns["peak_at"])
    nyquist     = _number(ns, "f_N")
    peaks: list[list[float]] = []
    bins:  list[float]       = []
    for row in series:
        frequencies, power = periodogram(row)
        urad = np.sqrt(power) * 1e6
        line: list[float] = []
        bins = []
        for k in range(1, harmonics + 1):
            target = fold(k * fundamental, nyquist)
            if split > 0.0:
                near = cast(Callable[[Array, Array, float, float], tuple[float, float]], ns["peak_near"])
                at, peak = near(frequencies, urad, target, 3 * k * split)
            else:
                at, peak = peak_at(frequencies, urad, target)
            line.append(float(peak))
            bins.append(float(at))
        peaks.append(line)
    return np.array(peaks, dtype = np.float64), np.array(bins, dtype = np.float64)


def _sweep(
    clone: Path, out: Path, case: Case, angles: Array,
    source: Callable[[Namespace, float], dict[str, object]],
) -> None:
    """One script's sweep of the source's direction: the clean series at each angle and its
    folded f0 and 2f0 peaks."""
    ns      = _load(clone, case)
    compute = cast(Callable[[dict[str, object]], Array], ns["compute_phases"])
    f0      = _number(ns, "F_CIRC")
    with contextlib.redirect_stdout(io.StringIO()):
        series      = np.array([_array(compute(source(ns, float(angle)))) for angle in angles])
        peaks, bins = _sweep_tables(ns, series, f0, 2)
    arrays = {
        "t": _array(ns["t_meas"]), "angle_deg": angles, "phase_published": series,
        "peaks_urad": peaks, "ratio": peaks[:, 1] / peaks[:, 0],
    }
    _write(out, case, arrays, {
        "instrument": {**_constants(ns, _AICE), "ifo_heights": [0.0, _number(ns, "delta_r")]},
        "source":     _plain(cast(dict[str, object], ns["src_common"])),
        "f0":         f0,
        "bins_hz":    [float(b) for b in bins],
        "series":     "phase_published[i]: the script's compute_phases at angle_deg[i] (arm one step "
                      "ahead, as published), no ULDM, no noise",
        "peaks":      "peaks_urad[i, k-1]: sqrt of the script's periodogram at the bin nearest "
                      "fold_frequency(k·f0), times 1e6; ratio = 2f0 over f0",
    })


def _circle(ns: Namespace, angle: float) -> dict[str, object]:
    """The script's ``traj_inclined_circle`` tilted by ``angle`` degrees, at F_CIRC."""
    common = cast(dict[str, object], ns["src_common"])
    return dict(
        name = f"theta{angle:g}", f = _number(ns, "F_CIRC"), traj = ns["traj_inclined_circle"],
        incline_deg = angle, **common,
    )


def _line(ns: Namespace, angle: float) -> dict[str, object]:
    """``fig2_directions_1d.py``'s line oscillator ``angle`` degrees from vertical, at F_CIRC."""
    common = cast(dict[str, object], ns["src_common"])
    return dict(
        name = f"beta{angle:g}", f = _number(ns, "F_CIRC"), traj = ns["traj_linear_angle"],
        beta_deg = angle, **common,
    )


def fig2_final(clone: Path, out: Path) -> None:
    """``fig2_final.py`` panel (d): the circle tilted about D, every 5° from 0 to 360; 1000 shots."""
    case = Case("fig2_final.py", "fig2_final", {"T_total": "5e3"}, 5.0)
    _sweep(clone, out, case, np.arange(0.0, 360.0 + 1e-9, 5.0), _circle)


def fig2_circle_summary(clone: Path, out: Path) -> None:
    """``fig2_circle_summary.py`` panel (d): its circle (tilted across D) at nine angles; 2000 shots."""
    case   = Case("fig2_circle_summary.py", "fig2_circle_summary", {"T_total": "1e4"}, 5.0)
    angles = _array(cast(list[float], _load(clone, case)["THETA_DEG"]))
    _sweep(clone, out, case, angles, _circle)


def fig2_directions_1d(clone: Path, out: Path) -> None:
    """``fig2_directions_1d.py`` panel (d): a line oscillator at nine directions; 2000 shots."""
    case   = Case("fig2_directions_1d.py", "fig2_directions_1d", {"T_total": "1e4"}, 5.0)
    angles = _array(cast(list[float], _load(clone, case)["BETA_DEG"]))
    _sweep(clone, out, case, angles, _line)


def fig2_multi_directional(clone: Path, out: Path) -> None:
    """``fig2_multi_directional.py`` panels b to f: a vertical line, a horizontal, a vertical and a
    45° circle (tilted about the axis across D, not about D), and the precessing spherical
    pendulum; clean series and each panel's five folded harmonics as its ``harmonic_table`` reads
    them; 2000 shots."""
    case       = Case("fig2_multi_directional.py", "fig2_multi_directional", {"T_total": "1e4"}, 5.0)
    ns         = _load(clone, case)
    compute    = cast(Callable[[dict[str, object]], Array], ns["compute_phases"])
    g, length  = _number(ns, "g"), _number(ns, "L_PEND")
    a, b       = _number(ns, "A_PEND"), _number(ns, "B_PEND")
    precession = 0.375 * float(np.sqrt(g / length)) * a * b / length**2 / (2 * np.pi)
    arrays: dict[str, Array]            = {"t": _array(ns["t_meas"])}
    panels: dict[str, dict[str, object]] = {}
    for panel in ("b", "c", "d", "e", "f"):
        source = cast(dict[str, object], ns[f"src_{panel}"])
        f0     = float(cast(float, source["f"]))
        with contextlib.redirect_stdout(io.StringIO()):
            series      = _array(compute(source))
            peaks, bins = _sweep_tables(ns, series[None, :], f0, 5, precession if panel == "f" else 0.0)
        arrays[f"phase_{panel}_published"] = series
        arrays[f"peaks_{panel}_urad"]      = peaks[0]
        panels[panel] = {
            **_plain(source), "traj": str(getattr(source["traj"], "__name__")),
            "bins_hz": [float(x) for x in bins],
        }
    _write(out, case, arrays, {
        "instrument": {**_constants(ns, _AICE), "ifo_heights": [0.0, _number(ns, "delta_r")]},
        "panels":     panels,
        "pendulum":   {"L": length, "A": a, "B": b, "precession_hz": precession},
        "peaks":      "peaks_<p>_urad[k-1]: as the script's harmonic_table reads it (peak_near, "
                      "±3·k·precession for the pendulum), clean",
    })


SWEEPS: dict[str, Callable[[Path, Path], None]] = {
    "fig2_final":             fig2_final,
    "fig2_circle_summary":    fig2_circle_summary,
    "fig2_directions_1d":     fig2_directions_1d,
    "fig2_multi_directional": fig2_multi_directional,
}
"""The S6 cases (G1), by name: each can be run on its own (``--only``)."""


# ========================================== MAIN ==========================================


def main(arguments: list[str]) -> int:
    """Runs every case. ``arguments`` is the clone's directory and the fixtures' directory."""
    only: list[str] = []
    if len(arguments) == 4 and arguments[2] == "--only":
        only = arguments[3].split(",")
        if not all(name in BODIES or name in SWEEPS for name in only):
            raise SystemExit(f"--only takes some of {', '.join([*BODIES, *SWEEPS])}")
    elif len(arguments) != 2:
        print(__doc__)
        return 2
    clone, out = Path(arguments[0]).resolve(), Path(arguments[1]).resolve()
    if (
        clone in Path(__file__).resolve().parents
        or clone in Path.cwd().resolve().parents
        or clone == Path.cwd().resolve()
    ):
        raise SystemExit("run this from outside the clone, and keep the harness outside it")
    _silence()
    if only:
        for name in only:
            {**BODIES, **SWEEPS}[name](clone, out)
        return 0
    one_d_oscillator(clone, out)
    hundred_metre_oscillators(clone, out)
    figure_two(clone, out, Case("fig2_10m", "fig2_10m", {"T_total": "2e4"}, 2.0))
    figure_two(clone, out, Case("fig2_uldm_folding", "fig2_uldm_folding", {"T_total": "2e4"}, 5.0))
    folding_map(clone, out)
    for case in (*BODIES.values(), *SWEEPS.values()):
        case(clone, out)
    total = sum(
        f.stat().st_size for f in out.rglob("*") if f.is_file() and f.suffix in {".npy", ".json"}
    )
    print(f"{'total':<20} {total / 1e6:.2f} MB in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
