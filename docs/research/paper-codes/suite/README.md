# A small benchmark for polyhedral-gravity codes

Seven closed triangle meshes, the points to evaluate them at, and the gravitational field of each at
**40 significant digits**, so that any code, in any language, can be scored on how many digits it
keeps: far from the body (to 1000 body sizes), a hair from an edge and a face, and on the surface.
It is the data behind the paper draft's comparison (`docs/papers/polyhedral-gravity/`), made to be
used by others. **It has not been published anywhere**; whether, where and under what licence it
goes out is the owner's decision.

| file | what |
|---|---|
| `suite.json` | the bodies (triangles, metres), the points, the 40-digit values |
| `check.py` | scores a results file against it (standard library only) |
| `example_numpy.py` | a complete worked example: the Werner & Scheeres closed form in numpy |
| `../make_suite.py` | how `suite.json` was made (needs mpmath; two minutes) |

## The bodies

All outward-facing, anticlockwise triangles of a closed surface, about 1 m across, density 1.

| name | triangles | what |
|---|---|---|
| `cube_aligned` | 12 | 0.8 m cube, faces on the axes (Harmonica, Fatiando, geoana can run it) |
| `cube` | 12 | the same cube turned |
| `icosahedron` | 20 | regular, 1 m |
| `plate` | 12 | 1 m x 1 m x 5 cm, turned (the hard case: its field is about 20 times a cube's smaller for the same face terms) |
| `plate_aligned` | 12 | the same plate with faces on the axes |
| `sphere` | 1280 | an icosphere (convex) |
| `stellated` | 60 | non-convex: an icosahedron with a pyramid on every face (convex-only codes cannot run it) |

All but `plate_aligned` are the paper's ESA fixtures (`docs/papers/polyhedral-gravity/data/esa_fixtures.json`);
`oracle/fixtures/paper/polyhedral/` holds the same triangles, bit for bit, for the Rust oracle tier.

## The points

Per body, `kind` says which group:

- `far` (24): three directions at distances 1, 1.5, 3, 10, 30, 100, 300, 1000 m from the origin.
  The first 18 are the points ESA's tool was run at in the paper.
- `edge` (5): 1e-2, 1e-4, 1e-6, 1e-8, 1e-10 m from the midpoint of the body's sharpest edge, along the
  outward bisector of the two faces.
- `face` (1): 1e-9 m above the centre of the largest triangle.
- `surface` (6, the two aligned boxes only): face centre, a generic face point, an edge, a vertex (all
  on the surface), and a point in a face's plane and one on an edge's line, outside.

Points are stored as float64 and the references are for exactly those float64 values.

## The convention and the values

Density 1, no G, `U = ∫ dV/r` (m², positive), `g = ∇U` (m, pointing at the mass), frame x east, y north,
z up. `U` and `g` are decimal strings of 40 digits.

The reference is the Werner & Scheeres (1997) face form evaluated with mpmath at 40 digits on the same
float64 vertices (`docs/papers/polyhedral-gravity/scripts/mp_reference.py`, the function the paper's
oracle tier uses). On the surface of the two aligned boxes, where that form meets terms of the
kind 0 × ∞, it is Nagy's corner sum at 40 digits, which is finite there.

Two controls were run when it was made, and are in `suite.json` under `checks`:

- the 24 far values per body equal the Rust oracle crate's fixtures (stored as double-doubles, 32 digits)
  to better than 1e-30 (`5.3e-33`);
- the edge, face and surface values, recomputed at 60 digits, agree with the 40-digit ones to better
  than 1e-25 (`2.7e-32`).

## Scoring a code

```text
python check.py results.json                 # worst error per body and group; exit 1 if a tolerance fails
python check.py results.json --tol-far 1e-12 --tol-near 1e-9 --tol-surface 1e-9
python check.py results.json --json errors.json   # every point's error
python check.py --self-test                  # the checker's own control arm
```

`results.json` is `{"code": "name version", "bodies": {body: {point_id: {"U": ..., "g": [gx, gy, gz]}}}}`
(see `example_numpy.py`). Leave out the bodies and points the code cannot do; they are reported as
"not run", never as passed. A code that has only the vertical component gives `{"gz": value}`.

The error of a point is `|g − g_ref| / |g_ref|` (vector norm), computed with Python's `decimal` from the
values as given, so the subtraction itself is exact. A NaN or an infinity is an error of infinity.
The default bars are 1e-12 far, 1e-9 near an edge or a face and on the surface; they are arguments, not
part of the benchmark.

`--self-test` runs the control arm: the reference rounded to float64 must pass, and a copy with one
digit changed at 1e-6, one with a NaN and one with a component missing must each fail. The exit
status is 0 only if all four behave.

## What the suite does not do

It scores g, and U where given, of a **homogeneous** closed polyhedron at points in space. It has no
gradient tensor, no varying density and no timing. The 24 far points are on three directions only, so
a body with a high symmetry (the icosphere, the regular icosahedron) has vanishing low multipoles and
a code that treats it as a point mass looks perfect there: that is a property of the body, which is why
the other bodies are in the suite.

## Provenance and licence

The triangles are generated (cubes, plates, icosahedron, icosphere, stellated icosahedron); no third-party
mesh is in the suite. The repository's licence applies until the owner decides otherwise.
