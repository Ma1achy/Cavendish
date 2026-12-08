# Tables of paper-worldread.md (written by analyse.py from data/*.jsonl)

## The paper's five bodies

### Budget geometry: tower 1.5 m from the centre, h = 1/64 m (RMS over four placements, rad)

| body | Centroid | Second | Pieces 3 cells, no octupole | Pieces 3 cells, octupole | every cell exact | gain from the octupole |
|---|---|---|---|---|---|---|
| cube_aligned | 4.9e-6 | 2.5e-10 | 2.5e-10 | 2.5e-10 | 3.6e-12 | 1.00 |
| cube | 1.1e-6 | 2.0e-8 | 2.0e-8 | 2.5e-10 | 3.9e-13 | 79.56 |

### W2: the octupole beyond a reach of 3 cells, h = 1/64 m (error without / with, rad)

| body | 1.5 m | gain | 10 m | gain |
|---|---|---|---|---|
| cube_aligned | 2.5e-10 / 2.5e-10 | 1.0 | 4.7e-14 / 4.7e-14 | 1.0 |
| cube | 2.0e-8 / 2.5e-10 | 79.6 | 3.2e-12 / 5.4e-13 | 6.0 |

Bodies where the octupole lowers the error: 1 of 2 at 1.5 m, 1 of 2 at 10 m; the largest ratio with / without: 1.00.


### W3: the least reach, in cells, whose error is at most 1e-8 rad (without / with the octupole beyond it)

`inf` is every cell exact, `none` that even that is above 1e-8. Clearance: how far the arms pass from the surface.

| body | h | 1.5 m | 0.03 m | 0.1 m | 0.3 m | 1 m |
|---|---|---|---|---|---|---|
| cube_aligned | 1/16 | inf / inf | 24 / 24 | 24 / 24 | inf / inf | inf / inf |
| cube_aligned | 1/32 | 0 / 0 | inf / inf | inf / inf | inf / inf | 0 / 0 |
| cube_aligned | 1/64 | 0 / 0 | 24 / 24 | 24 / 24 | 0 / 0 | 0 / 0 |
| cube | 1/16 | inf / inf | inf / 24 | inf / 24 | inf / inf | inf / inf |
| cube | 1/32 | inf / 0 | inf / inf | inf / inf | inf / inf | inf / 0 |
| cube | 1/64 | inf / 0 | inf / 24 | inf / 24 | inf / 0 | inf / 0 |

### The near family: error against how far the arms pass from the surface (RMS worst, rad)

| body | h | clearance (m) | Second | Pieces 0 cells + octupole | 3 cells, no octupole | 3 cells + octupole | 12 cells + octupole | every cell |
|---|---|---|---|---|---|---|---|---|
| cube_aligned | 1/64 | 0.03 | 3.0e-8 | 3.0e-8 | 3.0e-8 | 3.0e-8 | 4.5e-8 | 1.1e-12 |
| cube_aligned | 1/64 | 0.1 | 2.1e-8 | 2.1e-8 | 2.1e-8 | 2.1e-8 | 3.6e-8 | 1.6e-12 |
| cube_aligned | 1/64 | 0.3 | 3.8e-9 | 3.8e-9 | 3.8e-9 | 3.8e-9 | 3.8e-9 | 1.9e-12 |
| cube_aligned | 1/64 | 1.0 | 2.1e-10 | 2.1e-10 | 2.1e-10 | 2.1e-10 | 2.1e-10 | 3.5e-12 |
| cube | 1/64 | 0.03 | 1.3e-6 | 6.9e-8 | 1.3e-6 | 6.8e-8 | 1.1e-8 | 6.2e-13 |
| cube | 1/64 | 0.1 | 4.9e-7 | 1.4e-8 | 4.9e-7 | 1.4e-8 | 1.8e-8 | 3.8e-13 |
| cube | 1/64 | 0.3 | 2.2e-7 | 3.0e-9 | 2.2e-7 | 3.0e-9 | 3.0e-9 | 3.7e-13 |
| cube | 1/64 | 1.0 | 1.5e-8 | 2.2e-10 | 1.5e-8 | 2.2e-10 | 2.2e-10 | 3.3e-13 |

### W4: the ledger against the error, every Pieces and root read with a finite bound

- reads with a finite, non-zero bound: 7054; error above bound + 2e-12 rad: **0**
- every cell exact (bound identically 0; 576 reads): the worst error is the closed form's rounding, 1.3e-11 rad, 1.8e-10 of the signal
- where the error is above 1e-10 rad (5076 reads): bound / error min 73.8, median 1357.9, 90th percentile 31087, max 2423294; 2208 of 5076 within 1000
- Pieces, octupole off: bound / error median 3911.8, max 2162396 (1972 reads)
- Pieces, octupole on: bound / error median 915.7, max 347090 (1808 reads)

### W6: the layered read L(tau): worst error over bodies, pitches, placements and towers, against tau

| tau (rad) | reads | worst error | above tau + 2e-12 | root | Pieces (reach 0/3/6/12/24/every) |
|---|---|---|---|---|---|
| 0.0001 | 576 | 3.0e-7 | 0 | 72 | 374/0/0/26/104/0 |
| 1e-06 | 576 | 4.4e-9 | 0 | 0 | 272/0/0/0/41/263 |
| 1e-08 | 576 | 6.3e-11 | 0 | 0 | 180/0/0/0/0/396 |
| 1e-10 | 576 | 8.2e-12 | 0 | 0 | 98/0/0/0/0/478 |

### Cost: one tower's read (both interferometers, Gauss order 6 on panels of 0.4 s), one thread, microseconds, least of three

| body | h | tower | whole mesh | ExactBody | Second | Pieces 3 + oct | Pieces 3, no oct | every cell | root | L(1e-6) | L(1e-8) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cube_aligned | 1/64 | 1.5 m | 76 | 77 | 40072 | - | - | - | 4 | 175047 | 2276834 |
| cube_aligned | 1/64 | 0.3 m clear | 81 | 82 | 44625 | - | - | - | 4 | 1944047 | 2212812 |
| cube_aligned | 1/64 | 10 m | 65 | 67 | 29172 | - | - | - | 6 | 114791 | 119586 |
| cube | 1/64 | 1.5 m | 60 | 61 | 51740 | - | - | - | 7 | 193604 | 4884056 |
| cube | 1/64 | 0.3 m clear | 76 | 77 | 67695 | - | - | - | 6 | 4704118 | 4614149 |
| cube | 1/64 | 10 m | 65 | 66 | 48632 | - | - | - | 4 | 303548 | 187079 |

### W7: `cav run` against the harness (errors against the same scene read Exact, rad; three towers 1.5 m away)

| body | representation | cav run: error per tower | harness: error per tower | ratio |
|---|---|---|---|---|
| icosahedron | Second | 3.2e-6, 6.0e-7, 1.6e-6 | 3.2e-6, 6.1e-7, 1.6e-6 | 1.00, 0.99, 1.00 |
| icosahedron | Pieces | 1.9e-7, 4.2e-8, 1.0e-7 | 1.9e-7, 4.2e-8, 1.0e-7 | 1.00, 1.00, 1.00 |
| spot | Second | 2.8e-8, 2.0e-8, 3.1e-8 | 2.8e-8, 2.0e-8, 3.1e-8 | 1.00, 1.01, 1.00 |
| spot | Pieces | 3.8e-9, 2.8e-10, 3.0e-9 | 3.8e-9, 2.7e-10, 3.0e-9 | 1.00, 1.03, 1.00 |
| bracket | Second | 1.4e-8, 2.0e-8, 1.5e-8 | 1.4e-8, 2.0e-8, 1.5e-8 | 1.00, 1.00, 1.00 |
| bracket | Pieces | 2.2e-9, 3.5e-10, 1.1e-10 | 2.2e-9, 3.6e-10, 9.5e-11 | 1.00, 0.95, 1.11 |
