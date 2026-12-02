"""Second-order forward-mode derivatives ("jets") in three variables: value, gradient, Hessian.

A kernel written with + - * / and sqrt (Carlson's duplication, the AGM, Gauss-Legendre sums)
run on Jets gives U, g = grad U and T = grad grad U of the very function it computes, with no
new formula per body. Rules: (fg)'' = f''g + f'g'^T + g'f'^T + fg''; sqrt by the chain rule with
s' = f'/(2s), s'' = f''/(2s) - f'f'^T/(4 s^3). Standard library only.
"""

from __future__ import annotations

import math
from typing import Any


class Jet:
    """v + g.dx + dx.h.dx/2 to second order; g a 3-list, h a 3x3 list (symmetric)."""

    __slots__ = ("v", "g", "h")

    def __init__(self, v: float, g: list[float] | None = None, h: list[list[float]] | None = None):
        self.v = v
        self.g = g if g is not None else [0.0, 0.0, 0.0]
        self.h = h if h is not None else [[0.0] * 3 for _ in range(3)]

    @staticmethod
    def variable(v: float, i: int) -> "Jet":
        g = [0.0, 0.0, 0.0]
        g[i] = 1.0
        return Jet(v, g)

    def _lift(self, o: Any) -> "Jet":
        return o if isinstance(o, Jet) else Jet(float(o))

    def __add__(self, o: Any) -> "Jet":
        o = self._lift(o)
        return Jet(self.v + o.v, [a + b for a, b in zip(self.g, o.g)],
                   [[self.h[i][j] + o.h[i][j] for j in range(3)] for i in range(3)])

    __radd__ = __add__

    def __neg__(self) -> "Jet":
        return Jet(-self.v, [-a for a in self.g], [[-self.h[i][j] for j in range(3)] for i in range(3)])

    def __sub__(self, o: Any) -> "Jet":
        return self + (-self._lift(o))

    def __rsub__(self, o: Any) -> "Jet":
        return self._lift(o) - self

    def __mul__(self, o: Any) -> "Jet":
        if not isinstance(o, Jet):
            c = float(o)
            return Jet(self.v * c, [a * c for a in self.g], [[self.h[i][j] * c for j in range(3)] for i in range(3)])
        f, g = self, o
        return Jet(f.v * g.v, [f.g[i] * g.v + f.v * g.g[i] for i in range(3)],
                   [[f.h[i][j] * g.v + f.g[i] * g.g[j] + g.g[i] * f.g[j] + f.v * g.h[i][j] for j in range(3)]
                    for i in range(3)])

    __rmul__ = __mul__

    def recip(self) -> "Jet":
        # 1/f: first -f'/f^2, second -f''/f^2 + 2 f'f'^T/f^3
        v = self.v
        i1, i2, i3 = 1.0 / v, 1.0 / (v * v), 2.0 / (v * v * v)
        return Jet(i1, [-a * i2 for a in self.g],
                   [[-self.h[i][j] * i2 + self.g[i] * self.g[j] * i3 for j in range(3)] for i in range(3)])

    def __truediv__(self, o: Any) -> "Jet":
        if not isinstance(o, Jet):
            return self * (1.0 / float(o))
        return self * o.recip()

    def __rtruediv__(self, o: Any) -> "Jet":
        return self.recip() * float(o)

    def __float__(self) -> float:
        return self.v


def jsqrt(f: Any) -> Any:
    """sqrt on floats or Jets."""
    if not isinstance(f, Jet):
        return math.sqrt(f)
    s = math.sqrt(f.v)
    a, b = 0.5 / s, 0.25 / (s * s * s)
    return Jet(s, [x * a for x in f.g], [[f.h[i][j] * a - f.g[i] * f.g[j] * b for j in range(3)] for i in range(3)])


def point(x: float, y: float, z: float) -> tuple[Jet, Jet, Jet]:
    """The three coordinates of a field point as independent variables."""
    return Jet.variable(x, 0), Jet.variable(y, 1), Jet.variable(z, 2)
