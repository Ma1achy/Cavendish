"""Carlson's symmetric elliptic integrals by duplication, and the AGM for the complete case.

Carlson, "Numerical computation of real or complex elliptic integrals", Numer. Algorithms 10
(1995) 13-26, arXiv:math/9409227 (page numbers below are the arXiv preprint's):
    R_F  eqs (9)-(14), pp. 5-6       R_C  eqs (16)-(20), p. 7
    R_D  eqs (35)-(41), p. 10        R_F(x, y, 0) by the AGM, eqs (43)-(45), p. 11

Real, non-negative arguments only (all Cavendish needs). Every routine uses + - * / and sqrt
only, and is written once for any number type that supports them: `float`, `decimal.Decimal`
(the 40-digit references) and `jets.Jet` (automatic derivatives). The caller passes `sqrt` and
the relative tolerance `r`. Comparisons use `val()`, so a Jet follows its value's branch.

Standard library only. Convention: nothing here knows about gravity.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from decimal import Decimal
from typing import Any

Num = Any  # float, Decimal or Jet: anything with + - * / and the caller's sqrt


def val(x: Num) -> Any:
    """The plain value of a number, for comparisons and stopping rules: a Decimal stays a
    Decimal (a float would stop a 40-digit iteration at 16 digits), a Jet gives its value."""
    v = getattr(x, "v", x)
    return v if isinstance(v, Decimal) else float(v)


def const(c: float, like: Any) -> Any:
    """A float constant in the type of `like`'s value (Decimal or float)."""
    return Decimal(repr(c)) if isinstance(like, Decimal) else c


def rf(x: Num, y: Num, z: Num, sqrt: Callable[[Num], Num] = math.sqrt, r: float = 1e-16) -> Num:
    """R_F(x, y, z), Carlson (1995) eqs (9)-(14); at most one argument zero."""
    a0 = (x + y + z) / 3
    q = const((3 * r) ** (-1 / 6), val(a0)) * max(abs(val(a0) - val(x)), abs(val(a0) - val(y)), abs(val(a0) - val(z)))
    a, xm, ym, zm = a0, x, y, z
    pw = 1  # 4^n, an exact integer
    while q / pw >= abs(val(a)):
        sx, sy, sz = sqrt(xm), sqrt(ym), sqrt(zm)
        lam = sx * sy + sx * sz + sy * sz
        a = (a + lam) / 4
        xm, ym, zm = (xm + lam) / 4, (ym + lam) / 4, (zm + lam) / 4
        pw *= 4
    big_x = (a0 - x) / (pw * a)
    big_y = (a0 - y) / (pw * a)
    big_z = -(big_x + big_y)
    e2 = big_x * big_y - big_z * big_z
    e3 = big_x * big_y * big_z
    series = 1 - e2 / 10 + e3 / 14 + e2 * e2 / 24 - 3 * e2 * e3 / 44
    return series / sqrt(a)


def rd(x: Num, y: Num, z: Num, sqrt: Callable[[Num], Num] = math.sqrt, r: float = 1e-16) -> Num:
    """R_D(x, y, z), Carlson (1995) eqs (35)-(41); z > 0, at most one of x, y zero."""
    a0 = (x + y + 3 * z) / 5
    q = const((r / 4) ** (-1 / 6), val(a0)) * max(abs(val(a0) - val(x)), abs(val(a0) - val(y)), abs(val(a0) - val(z)))
    a, xm, ym, zm = a0, x, y, z
    pw = 1
    total = 0 * x  # the running sum of eq. (41), in the caller's number type
    while q / pw >= abs(val(a)):
        sx, sy, sz = sqrt(xm), sqrt(ym), sqrt(zm)
        lam = sx * sy + sx * sz + sy * sz
        total = total + 1 / (pw * sz * (zm + lam))
        a = (a + lam) / 4
        xm, ym, zm = (xm + lam) / 4, (ym + lam) / 4, (zm + lam) / 4
        pw *= 4
    big_x = (a0 - x) / (pw * a)
    big_y = (a0 - y) / (pw * a)
    big_z = -(big_x + big_y) / 3
    xy, z2 = big_x * big_y, big_z * big_z
    e2 = xy - 6 * z2
    e3 = (3 * xy - 8 * z2) * big_z
    e4 = 3 * (xy - z2) * z2
    e5 = xy * z2 * big_z
    series = 1 - 3 * e2 / 14 + e3 / 6 + 9 * e2 * e2 / 88 - 3 * e4 / 22 - 9 * e2 * e3 / 52 + 3 * e5 / 26
    return series / (pw * a * sqrt(a)) + 3 * total


def rc(x: Num, y: Num, sqrt: Callable[[Num], Num] = math.sqrt, r: float = 1e-16) -> Num:
    """R_C(x, y), Carlson (1995) eqs (16)-(20); y > 0, x >= 0."""
    a0 = (x + 2 * y) / 3
    q = const((3 * r) ** (-1 / 8), val(a0)) * abs(val(a0) - val(x))
    a, xm, ym = a0, x, y
    pw = 1
    while q / pw >= abs(val(a)):
        lam = 2 * sqrt(xm) * sqrt(ym) + ym
        a = (a + lam) / 4
        xm, ym = (xm + lam) / 4, (ym + lam) / 4
        pw *= 4
    s = (y - a0) / (pw * a)
    s2 = s * s
    series = 1 + 3 * s2 / 10 + s2 * s / 7 + 3 * s2 * s2 / 8 + 9 * s2 * s2 * s / 22 \
        + 159 * s2 * s2 * s2 / 208 + 9 * s2 * s2 * s2 * s / 8
    return series / sqrt(a)


def agm(x: Num, y: Num, sqrt: Callable[[Num], Num] = math.sqrt, r: float = 1e-16) -> tuple[Num, int]:
    """The arithmetic-geometric mean of x, y > 0 and the number of steps, Carlson (1995) eqs
    (43)-(44): stop when |x_n - y_n| < 2.7 sqrt(r) x_n, then (x_n + y_n)/2 is good to r."""
    steps = 0
    while abs(val(x) - val(y)) >= const(2.7 * math.sqrt(r), val(x)) * abs(val(x)):
        x, y = (x + y) / 2, sqrt(x * y)
        steps += 1
    return (x + y) / 2, steps


def rf0(y: Num, z: Num, sqrt: Callable[[Num], Num] = math.sqrt, r: float = 1e-16, pi: Num = math.pi) -> Num:
    """The complete R_F(0, y, z) = pi / (2 M(sqrt y, sqrt z)), Carlson (1995) eq. (45)."""
    m, _ = agm(sqrt(y), sqrt(z), sqrt, r)
    return pi / (2 * m)


# Carlson (1995) section 3, pp. 12-13: the real check values.
CHECKS: list[tuple[str, tuple[float, ...], str]] = [
    ("rf", (1.0, 2.0, 0.0), "1.3110287771461"),
    ("rf", (0.5, 1.0, 0.0), "1.8540746773014"),
    ("rf", (2.0, 3.0, 4.0), "0.58408284167715"),
    ("rc", (0.0, 0.25), "3.1415926535898"),
    ("rc", (2.25, 2.0), "0.69314718055995"),
    ("rd", (0.0, 2.0, 1.0), "1.7972103521034"),
    ("rd", (2.0, 3.0, 4.0), "0.16510527294261"),
]
