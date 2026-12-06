"""50-digit reference for `forward_kinematics_by_hand` (TASK-S6-02, PR 379 review I3).

Prints, for the test's chain (three bones, step_frequency 1.5) at times k/64 + 1/64, the error of
`RigSpec::transforms` against exact arithmetic when given the engine's own values on stdin as
`time bone x y z gx gy gz` lines (printed by the test with `--nocapture` when it is run with
CAV_FK_DUMP=1). With no input it prints the exact images only. A record, left as written.
"""

from __future__ import annotations

import sys
from mpmath import mp, mpf, sin, cos, pi, matrix

mp.dps = 50
HEADS = [[0, 0, 0], [0, 0, 1], [mpf("0.5"), 0, mpf("1.8")]]
SWINGS = [([0, 1, 0], 30, 0, 1), ([1, 0, 0], 50, 40, 2), ([0, 0, 1], 70, -20, 1)]
F = mpf("1.5")


def rot(a, ang):
    s, c = sin(ang), cos(ang)
    k = 1 - c
    return matrix([
        [c + a[0] * a[0] * k, a[0] * a[1] * k - a[2] * s, a[0] * a[2] * k + a[1] * s],
        [a[1] * a[0] * k + a[2] * s, c + a[1] * a[1] * k, a[1] * a[2] * k - a[0] * s],
        [a[2] * a[0] * k - a[1] * s, a[2] * a[1] * k + a[0] * s, c + a[2] * a[2] * k],
    ])


def image(bone, t, x):
    p = matrix([mpf(v) for v in x])
    for k in range(bone, -1, -1):
        axis, amp, phase, harmonic = SWINGS[k]
        ang = amp * pi / 180 * sin(2 * pi * (harmonic * F / 2) * t + phase * pi / 180)
        h = matrix([mpf(v) for v in HEADS[k]])
        p = rot(axis, ang) * (p - h) + h
    return p


for line in sys.stdin:
    t, bone, *rest = line.split()
    x, got = [mpf(v) for v in rest[:3]], [mpf(v) for v in rest[3:6]]
    exact = image(int(bone), mpf(t), x)
    print(t, bone, [float(abs(exact[i] - got[i])) for i in range(3)])
