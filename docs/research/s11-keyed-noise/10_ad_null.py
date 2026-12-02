"""Check the Anderson-Darling 1 % point used in N3 (3.857, fully specified distribution) by simulation."""
from __future__ import annotations

import math
import random

rng = random.Random(1)
n, reps = 4000, 3000
vals = []
for _ in range(reps):
    u = sorted(rng.random() for _ in range(n))
    a2 = -n - sum((2 * i + 1) * (math.log(u[i]) + math.log(1.0 - u[n - 1 - i])) for i in range(n)) / n
    vals.append(a2)
vals.sort()
print(f"A^2 null (n = {n}, {reps} replicates): 90 % {vals[int(0.90 * reps)]:.3f}, 95 % {vals[int(0.95 * reps)]:.3f}, 99 % {vals[int(0.99 * reps)]:.3f}, 99.9 % {vals[int(0.999 * reps)]:.3f} (table: 1.933, 2.492, 3.857, about 6.0)")
