"""Which of the two numerically careful choices matters for the far-field class? 2x2 factorial on the aligned cube.
Criterion written first: at 100 body sizes, replacing only the numerator (area -> triple product) raises the error by
>= 30x; replacing only the edge logarithm (log1p -> ratio form) raises it by <= 3x (the paper credits the numerator
with the epsilon (R/s)^3 -> epsilon (R/s)^2 change and the log form with keeping edge terms edge-sized)."""
import numpy as np, mpmath as mp, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from check_forty import FIX, mp_field, f64_field
mp.mp.dps = 40
pts = np.load(FIX / "points.npy").reshape(-1, 3)
tris = np.load(FIX / "cube_aligned" / "triangles.npy").reshape(-1, 3, 3)
R = np.linalg.norm(pts, axis=1)
res = {}
for Rt in (10, 100, 1000):
    ks = [k for k in range(24) if abs(R[k] - Rt) < 0.01 * Rt]
    for num in ("area", "triple"):
        for edge in ("log1p", "ratio"):
            worst = 0
            for k in ks:
                U, g = mp_field(tris, pts[k]); gn = mp.sqrt(sum(c * c for c in g))
                f = f64_field(tris, pts[k], num, edge)[1]
                worst = max(worst, float(mp.sqrt(sum((mp.mpf(float(f[i])) - g[i]) ** 2 for i in range(3))) / gn))
            res[(Rt, num, edge)] = worst
for Rt in (10, 100, 1000):
    print("R/s ~ %d (R = %d m): " % (Rt, Rt) + "  ".join("%s+%s %.1e" % (n, e, res[(Rt, n, e)]) for n in ("area", "triple") for e in ("log1p", "ratio")))
b = res[(100, "area", "log1p")]
print("factor at 100: numerator only x%.0f ; edge log only x%.1f ; both x%.0f" % (res[(100, "triple", "log1p")] / b, res[(100, "area", "ratio")] / b, res[(100, "triple", "ratio")] / b))
