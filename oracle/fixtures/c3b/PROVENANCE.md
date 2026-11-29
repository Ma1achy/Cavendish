# C3b's far cells at 40 digits

`far_cells.txt` is the referee of C3b's per-cell check where the `f64` closed form cannot be one
(`docs/slices/S5.md` §7.22, I2). Each line is a far cut cell of C3b's icosahedron or torus mesh
(`crates/cav-core/src/voxel/cut/tests.rs`, `c3`) at one arm point pair, with its piece's
`(V(upper) − V(lower))/G` at 40 digits as a double-double.

There are two points per cell, 3,872 in all: the arm point pair where the cell's ledger term is
largest, and the one where its `f64` check is worst beyond 10 cell diagonals.

Made on 28 Nov 2026 (TASK-S5-31) by:

```
C3B_CELLS=cells.jsonl cargo test -p cav-core --lib --release -- --ignored c3b_s_far_cells
python scripts/c3b_cells_at_40_digits.py cells.jsonl oracle/fixtures/c3b/far_cells.txt
```

The 40-digit values come from `docs/papers/polyhedral-gravity/scripts/mp_reference.py`'s
`field`, unchanged, run on the pieces' `f64` triangles and the `f64` arm points.

Each line also carries its piece's hash: FNV-1a over the piece's centre, its parts' signs and its
vertices' bits. The quick case `cut.far_cells_within_their_terms_at_40_digits` fails on a changed
clipper rather than passing on a stale reference.

Remake it only when the pieces change for a reason that is recorded, and say so in the slice
notes. Never remake it to make the case pass.
