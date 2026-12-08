"""Where Fatiando a Terra 0.5's `polyprism.gz` is right: the same 0.8 m cube as a `Prism` and as a square
`PolygonalPrism`, g_z in mGal at density 1 kg/m³ at points above, beside and below it.

    FATIANDO_SRC=<checkout> python3.11 fatiando_polyprism_domain.py     # in the Fatiando environment

Axes are Fatiando's (x north, y east, z down; the cube spans -0.4 ... 0.4). Printed: the point, `prism`,
`polyprism`. Result of the run in `fatiando_polyprism_domain.txt`.
"""

import numpy as np

for a, t in (("float", float), ("int", int), ("bool", bool)):
    setattr(np, a, t)
from fatiando.gravmag import polyprism, prism  # noqa: E402
from fatiando.mesher import PolygonalPrism, Prism  # noqa: E402

pr = Prism(-.4, .4, -.4, .4, -.4, .4, {"density": 1.0})
pp = PolygonalPrism([[-.4, -.4], [.4, -.4], [.4, .4], [-.4, .4]], -.4, .4, {"density": 1.0})
print("point (x, y, z down)    prism gz     polyprism gz      polyprism / prism")
for label, pt in (("above the top", [2.0, 1.0, -1.5]), ("above the top", [1.0, 0.3, -0.6]),
                  ("inside the slab", [1.0, 0.3, 0.1]), ("inside the slab", [1.0, 0.3, 0.0]),
                  ("below the bottom", [1.0, 0.3, 0.5]), ("below the bottom", [0.3, 0.2, 1.0])):
    x, y, z = (np.array([v]) for v in pt)
    a, b = prism.gz(x, y, z, [pr])[0], polyprism.gz(x, y, z, [pp])[0]
    print(f"{label:17s} {pt}  {a: .6e}  {b: .6e}  {b / a if abs(a) > 1e-15 else float('nan'): .3g}")
