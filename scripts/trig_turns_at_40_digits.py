"""The portable trigonometry's polynomials and its 40-digit reference (TASK-S29-04, C7).

`cav_core::trig` evaluates ``sin(2πx)`` and ``cos(2πx)`` for ``x`` in turns: it removes whole turns
and quarter turns exactly, leaving ``r`` in quarter turns with ``|r| ≤ 1/2``, and evaluates

    sin(πr/2) = r (S0 + z (S1 + z S2 + … + z⁵ S6)),       z = r²,
    cos(πr/2) = 1 + C1 z + z² (C2 + z C3 + … + z⁵ C7),

with ``S0 = π/2``, ``C1 = −π²/8`` and ``S1`` carried as two doubles each. This script

1. fits ``S1 … S6`` and ``C2 … C7`` (Chebyshev fits of the remainders on ``z`` in ``[0, 1/4]``, at 60
   digits), rounds them to doubles and prints them as the Rust constants;
2. prints, in units in the last place of the result, how far each polynomial is from the function
   with its coefficients rounded, and with its last coefficient dropped (the control of C7: one
   degree less must miss by at least 4 ulp);
3. writes the fixture the quick tier holds `sin_cos_turns` to: points over a turn, the hard cases
   next to every eighth of a turn, the tiny and the huge, each with ``sin(2πx)`` and ``cos(2πx)`` at
   40 digits as double-doubles, and prints the file's SHA-256 (the test checks it).

    python scripts/trig_turns_at_40_digits.py oracle/fixtures/trig/sin_cos_turns.txt

A fixture line: ``x sin_hi sin_lo cos_hi cos_lo``, each the hexadecimal bits of an f64. The
reference is mpmath's ``sinpi`` and ``cospi`` of ``2x``, which reduce the argument exactly.
"""

from __future__ import annotations

import hashlib
import math
import pathlib
import struct
import sys
from collections.abc import Callable

import mpmath as mp

mp.mp.dps = 60

DEGREE_SIN = 6  # S1 … S6
DEGREE_COS = 6  # C2 … C7


def _hex(x: float) -> str:
    return f"{struct.unpack('<Q', struct.pack('<d', x))[0]:016x}"


def _split(v: mp.mpf) -> tuple[float, float]:
    hi = float(v)
    return hi, float(v - mp.mpf(hi))


def _ulp(v: mp.mpf) -> mp.mpf:
    """The unit in the last place of the double nearest ``v`` (its binade's spacing)."""
    a = abs(float(v))
    if a == 0.0:
        return mp.mpf(2) ** -1074
    return mp.mpf(math.ulp(a))


def _fit(f: Callable[[mp.mpf], mp.mpf], count: int) -> list[mp.mpf]:
    """``count`` coefficients, lowest degree first, of a Chebyshev fit of ``f`` on ``[0, 1/4]``.

    Rounding them to doubles is most of the polynomials' error (the first tail coefficient's
    rounding alone is about 0.1 ulp of the sine at r = 1/2), so the sine's first one is carried
    as two doubles. Refitting the later coefficients to absorb the rounding does not work: a
    low-degree error cannot be cancelled near z = 0.
    """
    coefficients, _ = mp.chebyfit(f, [mp.mpf(0), mp.mpf(1) / 4], count, error = True)
    return list(reversed(coefficients))


def _sin_remainder(z: mp.mpf) -> mp.mpf:
    s = mp.sqrt(z)
    return (mp.sin(mp.pi * s / 2) / s - mp.pi / 2) / z


def _cos_remainder(z: mp.mpf) -> mp.mpf:
    return (mp.cos(mp.pi * mp.sqrt(z) / 2) - 1 + mp.pi**2 / 8 * z) / z**2


def _worst(coefficients: list[mp.mpf], sine: bool) -> float:
    """The largest error, in ulp of the result, of the polynomial with these tail coefficients."""
    worst = mp.mpf(0)
    rs = [mp.mpf(k) / 4000 for k in range(1, 2001)] + [mp.mpf(2) ** -e for e in range(2, 40)]
    for r in rs:
        z = r * r
        tail = mp.mpf(0)
        for c in reversed(coefficients):
            tail = tail * z + c
        if sine:
            value, exact = r * (mp.pi / 2 + z * tail), mp.sin(mp.pi * r / 2)
        else:
            value, exact = 1 - mp.pi**2 / 8 * z + z * z * tail, mp.cos(mp.pi * r / 2)
        worst = max(worst, abs(value - exact) / _ulp(exact))
    return float(worst)


def _points() -> list[float]:
    points: list[float] = [i / 2048 for i in range(2048)]
    points += [((i + 1) * 0.6180339887498949) % 1.0 for i in range(4096)]
    for k in range(-8, 9):
        if k == 0:
            continue
        for direction in (-math.inf, math.inf):
            x = k / 8
            for _ in range(16):
                x = math.nextafter(x, direction)
                points.append(x)
        for e in range(20, 54, 3):
            points += [k / 8 - 2.0**-e, k / 8 + 2.0**-e]
    for e in [*range(1, 1075, 7), 1022, 1073, 1074]:
        points += [2.0**-e, -(2.0**-e), 3 * 2.0**-e if e < 1073 else 2.0**-e]
    for n in [
        2.0**20, 1e6, 1e9, 2.0**40, 1e12, 2.0**47, 2.0**49, 2.0**50, 2.0**51, 2.0**52 - 1, 2.0**52,
        1e17, 1e300,
    ]:
        for f in [0.1, 0.123456789, 0.25, 0.375, 1 / 3, 0.875]:
            points += [n + f, -(n + f)]
    return points


def main() -> None:
    sin_fit = _fit(_sin_remainder, DEGREE_SIN)
    cos_fit = _fit(_cos_remainder, DEGREE_COS)
    s0, c1, s1 = _split(mp.pi / 2), _split(-(mp.pi**2) / 8), _split(sin_fit[0])
    # As the Rust evaluates them: the sine's first coefficient as two doubles, the rest one each.
    sin_tail = [mp.mpf(s1[0]) + mp.mpf(s1[1])] + [mp.mpf(float(c)) for c in sin_fit[1:]]
    cos_tail = [mp.mpf(float(c)) for c in cos_fit]
    print(f"const S0: (f64, f64) = ({s0[0]!r}, {s0[1]!r});")
    print(f"const C1: (f64, f64) = ({c1[0]!r}, {c1[1]!r});")
    print(f"const S1_LOW: f64 = {s1[1]!r};")
    sin_list = ", ".join(repr(float(c)) for c in sin_fit)
    print("const SIN: [f64; {}] = [{}];".format(len(sin_fit), sin_list))
    cos_list = ", ".join(repr(float(c)) for c in cos_fit)
    print("const COS: [f64; {}] = [{}];".format(len(cos_fit), cos_list))
    print(f"sin polynomial: {_worst(sin_tail, True):.3e} ulp; "
          f"one degree less: {_worst(sin_tail[:-1], True):.3e} ulp")
    print(f"cos polynomial: {_worst(cos_tail, False):.3e} ulp; "
          f"one degree less: {_worst(cos_tail[:-1], False):.3e} ulp")

    mp.mp.dps = 40
    lines = [
        "# sin(2 pi x) and cos(2 pi x) at 40 digits (mpmath sinpi, cospi of 2x), "
        "by scripts/trig_turns_at_40_digits.py:",
        "# x sin_hi sin_lo cos_hi cos_lo, each the hexadecimal bits of an f64.",
    ]
    for x in _points():
        twice = 2 * mp.mpf(x)
        sin_hi, sin_lo = _split(mp.sinpi(twice))
        cos_hi, cos_lo = _split(mp.cospi(twice))
        lines.append(f"{_hex(x)} {_hex(sin_hi)} {_hex(sin_lo)} {_hex(cos_hi)} {_hex(cos_lo)}")
    out = pathlib.Path(sys.argv[1])
    out.parent.mkdir(parents = True, exist_ok = True)
    data = ("\n".join(lines) + "\n").encode("utf-8")
    out.write_bytes(data)
    print(f"{len(lines) - 2} points written to {out}; SHA-256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
