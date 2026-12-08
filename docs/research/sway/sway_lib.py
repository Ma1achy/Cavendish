"""The first-order gradiometer read of moving mass, on the engine's own flight integral.

    from sway_lib import AION10, harmonic, direct, bound_gain

`../paper-flight-phase/flight.py` is `crates/cav-core/src/forward.rs` rule for rule (its CRITERIA C1).
The read is linear in the source's potential, so for sources `i` of mass `m_i` displaced by
`Re[U_i e^{iωt}]` about rest positions `s_i`, to first order in `|U|/d` the shot launched at `t0` reads

    Φ(t0) = Φ_rest + Re[ e^{iω t0} · Σ_i m_i Σ_n w_n e^{iω τ_n} D_{n,i} · U_i ] · (G m_A/ħ),

with `τ_n, w_n` the flight nodes (seconds into the shot, quadrature weights) and `D_{n,i}` the gradient of
`Σ_p ±(−1/|a_p − s|)` over the four arm points `p` of node `n` (upper arm of the lower interferometer +,
its lower arm −, upper arm of the upper interferometer −, its lower arm +) with respect to the source
position `s`. The source moves *during* the shot (the `e^{iωτ}` factor), which is the whole of the
instrument's low-pass: nothing here is `sinc²` by assumption.

Frames: metres; the tower's base is the origin and `z` is up; masses in kg; phases in rad.
"""

from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import numpy.typing as npt

_PATH = pathlib.Path(__file__).resolve().parent.parent / "paper-flight-phase" / "flight.py"
_SPEC = importlib.util.spec_from_file_location("flight", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
flight = importlib.util.module_from_spec(_SPEC)
import sys

sys.modules["flight"] = flight
_SPEC.loader.exec_module(flight)

F64 = npt.NDArray[np.float64]
AION10 = flight.AION10

ORIGIN = np.zeros(3)


def _gradients(src: F64, tower: F64, z_lo: F64, z_up: F64, sep: float) -> F64:
    """`D[n, i, :]`: gradient wrt source `i` of the four-point combination at node `n` (per unit G·mass)."""
    out = np.zeros((len(z_lo), len(src), 3))
    for sign, heights in ((+1.0, z_up), (-1.0, z_lo), (-1.0, sep + z_up), (+1.0, sep + z_lo)):
        a = np.broadcast_to(tower, (len(heights), 3)).copy()
        a[:, 2] += heights
        d = a[:, None, :] - src[None, :, :]                    # [n, i, 3]
        r3 = np.linalg.norm(d, axis = 2) ** 3
        out += sign * (-d / r3[:, :, None])
    return out


def harmonic(src: F64, mass: F64, amp: F64, freq: float, tower: F64 = ORIGIN, ins = AION10,
             chunk: int = 800) -> complex:
    """Complex amplitude (rad) of the shot phase's oscillation for sources moving harmonically.

    Args:
        src   (F64):   [N, 3] rest positions, m.
        mass  (F64):   [N] kg.
        amp   (F64):   [N, 3] complex or real displacement amplitudes `U_i`, m (a common `e^{iωt}`).
        freq  (float): Hz.
    Returns:
        complex: `|result|` is the peak oscillation of the shot phase against the launch time.
    """
    tau, w, z_lo, z_up = flight.nodes(ins)
    ph = w * np.exp(2j * np.pi * freq * tau)
    total = 0j
    for a in range(0, len(src), chunk):
        s = src[a:a + chunk]
        d = _gradients(s, tower, z_lo, z_up, ins.separation)   # [n, i, 3]
        proj = np.einsum("nic,ic->ni", d, np.asarray(amp[a:a + chunk], dtype = complex))
        total += complex(np.einsum("n,ni,i->", ph, proj, mass[a:a + chunk]))
    return total * ins.scale


def bound_gain(src: F64, tower: F64 = ORIGIN, ins = AION10, chunk: int = 800) -> F64:
    """`G_i` (rad per kg per metre): `scale · Σ_n w_n |D_{n,i}|`, so `|Φ amplitude| ≤ Σ m_i |U_i| G_i`."""
    tau, w, z_lo, z_up = flight.nodes(ins)
    out = np.zeros(len(src))
    for a in range(0, len(src), chunk):
        d = _gradients(src[a:a + chunk], tower, z_lo, z_up, ins.separation)
        out[a:a + chunk] = np.einsum("n,ni->i", w, np.linalg.norm(d, axis = 2))
    return out * ins.scale


def make_potential(src: F64, mass: F64, amp: F64, freq: float):
    """V/G of point masses at `src + Re[amp e^{iωt}]` (each point at its own scene time)."""
    amp = np.asarray(amp, dtype = complex)

    def potential(pts: F64, times: F64) -> F64:
        phase = np.exp(2j * np.pi * freq * times)              # [P]
        pos = src[None, :, :] + np.real(amp[None, :, :] * phase[:, None, None])
        r = np.linalg.norm(pts[:, None, :] - pos, axis = 2)
        return -(mass[None, :] / r).sum(axis = 1)

    return potential


def direct(src: F64, mass: F64, amp: F64, freq: float, tower: F64 = ORIGIN, ins = AION10,
           frozen: bool = False, samples: int = 8, harmonics: bool = False):
    """Peak oscillation (rad) of the *full* flight read of the displaced, moving points.

    Shots are launched at `samples` times over one period; the oscillation is half the max−min after
    removing the mean (so the second-order mean shift does not count).
    """
    pot = make_potential(src, mass, amp, freq)
    vals = []
    for k in range(samples):
        t0 = k / (samples * freq)
        if frozen:
            vals.append(flight.frozen_phase(pot, ins, tower, t0))
        else:
            vals.append(flight.flight_phase(pot, ins, tower, t0))
    v = np.array(vals)
    # first harmonic of the samples
    k = np.arange(samples)
    h = np.abs(np.sum((v - v.mean()) * np.exp(-2j * np.pi * k / samples))) * 2 / samples
    if harmonics:
        h2 = np.abs(np.sum((v - v.mean()) * np.exp(-4j * np.pi * k / samples))) * 2 / samples
        return float(h), float(h2), float(v.mean())
    return float(h)


def rest_phase(src: F64, mass: F64, tower: F64 = ORIGIN, ins = AION10) -> float:
    """The read (rad) of the points at rest."""
    pot = make_potential(src, mass, np.zeros_like(src), 1.0)
    return float(flight.flight_phase(pot, ins, tower, 0.0))
