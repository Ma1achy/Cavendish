"""
Writes ``oracle/fixtures/free_top/*.npy``: the exact attitude of a torque-free asymmetric top.

TASK-S29-05 (``docs/slices/S29.md`` row L4). The references are B10's ``ExactRotor``
(``docs/research/rigid-bodies/b10_exact_rotor.py``, van Zon and Schofield 2007, section 4.2: Jacobi
elliptic functions and a theta series, using SciPy's ``ellipj``, ``ellipkinc`` and ``ellipk``); the
class is read from that file, up to its line ``# ---- B2's integrators``, so nothing of it is copied.

Each case is a ``(81, 13)`` array, one row every quarter second over 20 s::

    t   R00 R01 R02 R10 R11 R12 R20 R21 R22   wx wy wz

``R`` is the body-to-world attitude (the transpose of the paper's ``A``) in row-major order and
``w`` the body-frame angular velocity, rad/s. Row 0 is the initial state exactly as the test sets it
(``R`` the identity, ``w = L / I`` as ``float64`` division), not the exact form's value there.

    python3 scripts/free_top_fixture.py

Needs numpy and scipy. The cases (inertia 1, 2, 3 kg m^2): B2's, with body momentum (0.05, 2, 0.04), and
two towards the separatrix, (a, 2, a) with the a that puts ``2E`` a relative ``delta`` of 1e-4 and 1e-6
above ``L^2 / I2`` (B10 (d): the exact form is good to 5e-11 rad of a converged splitting for
``delta >= 1e-6``, and worse below it, so no case goes there).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

ROOT = Path(__file__).resolve().parent.parent
B10 = ROOT / "docs" / "research" / "rigid-bodies" / "b10_exact_rotor.py"
OUT = ROOT / "oracle" / "fixtures" / "free_top"
INERTIA = np.array([1.0, 2.0, 3.0])
DURATION = 20.0
SAMPLES = 81

Array = npt.NDArray[np.float64]


def exact_rotor_class() -> type:
    """The ``ExactRotor`` class of B10, executed from its file up to the integrators."""
    source = B10.read_text().split("# ---- B2's integrators")[0]
    namespace: dict[str, object] = {"__name__": "b10"}
    exec(compile(source, str(B10), "exec"), namespace)
    return namespace["ExactRotor"]  # type: ignore[return-value]


def case(rotor: type, momentum: Array) -> Array:
    """The case's rows: the exact attitude and body angular velocity every quarter second."""
    omega0 = momentum / INERTIA
    exact = rotor(1.0, 2.0, 3.0, omega0, np.eye(3))  # type: ignore[call-arg]
    rows = np.zeros((SAMPLES, 13))
    for k in range(SAMPLES):
        t = DURATION * k / (SAMPLES - 1)
        omega, attitude = exact.at(t)  # type: ignore[attr-defined]
        rows[k, 0] = t
        rows[k, 1:10] = attitude.T.reshape(9)
        rows[k, 10:13] = omega
    rows[0, 1:10] = np.eye(3).reshape(9)
    rows[0, 10:13] = omega0
    return rows


def towards_the_separatrix(delta: float) -> Array:
    """The body momentum ``(a, 2, a)`` whose ``2E`` is ``delta`` (relative) above ``L^2 / I2``."""
    a = np.sqrt(3.0 * delta * 2.0)
    return np.array([a, 2.0, a])


def main() -> None:
    """Writes the three cases."""
    OUT.mkdir(parents = True, exist_ok = True)
    rotor = exact_rotor_class()
    cases = {
        "b2": np.array([0.05, 2.0, 0.04]),
        "delta_1e-4": towards_the_separatrix(1e-4),
        "delta_1e-6": towards_the_separatrix(1e-6),
    }
    for name, momentum in cases.items():
        np.save(OUT / f"{name}.npy", case(rotor, momentum))
        print(f"{name}: body momentum {momentum.tolist()}")


if __name__ == "__main__":
    main()
