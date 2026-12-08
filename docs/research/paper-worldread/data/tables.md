# Tables of paper-worldread.md (written by analyse.py from data/*.jsonl)

## The paper's five bodies

### Budget geometry: tower 1.5 m from the centre, h = 1/64 m (RMS over four placements, rad)

| body | Centroid | Second | Pieces 3 cells, no octupole | Pieces 3 cells, octupole | every cell exact | gain from the octupole |
|---|---|---|---|---|---|---|
| cube_aligned | 4.9e-6 | 2.5e-10 | 2.5e-10 | 2.5e-10 | 3.6e-12 | 1.00 |
| cube | 1.1e-6 | 2.0e-8 | 2.0e-8 | 2.5e-10 | 3.9e-13 | 79.56 |
| icosahedron | 1.9e-7 | 1.6e-8 | 1.6e-8 | 2.8e-10 | 4.3e-13 | 58.88 |
| plate | 5.1e-6 | 3.2e-9 | 3.2e-9 | 3.1e-10 | 4.8e-13 | 10.26 |
| sphere | 3.5e-8 | 1.4e-8 | 1.4e-8 | 2.5e-10 | 5.6e-13 | 57.95 |

### W2: the octupole beyond a reach of 3 cells, h = 1/64 m (error without / with, rad)

| body | 1.5 m | gain | 10 m | gain |
|---|---|---|---|---|
| cube_aligned | 2.5e-10 / 2.5e-10 | 1.0 | 4.7e-14 / 4.7e-14 | 1.0 |
| cube | 2.0e-8 / 2.5e-10 | 79.6 | 3.2e-12 / 5.4e-13 | 6.0 |
| icosahedron | 1.6e-8 / 2.8e-10 | 58.9 | 1.6e-12 / 1.1e-13 | 14.7 |
| plate | 3.2e-9 / 3.1e-10 | 10.3 | 3.0e-13 / 2.2e-13 | 1.4 |
| sphere | 1.4e-8 / 2.5e-10 | 58.0 | 1.6e-12 / 2.6e-13 | 6.3 |

Bodies where the octupole lowers the error: 4 of 5 at 1.5 m, 4 of 5 at 10 m; the largest ratio with / without: 1.00.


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
| icosahedron | 1/16 | inf / inf | inf / 24 | inf / 24 | inf / inf | inf / inf |
| icosahedron | 1/32 | inf / 0 | inf / inf | inf / inf | inf / inf | inf / 0 |
| icosahedron | 1/64 | inf / 0 | inf / 12 | inf / 12 | inf / 0 | inf / 0 |
| plate | 1/16 | inf / inf | inf / 24 | inf / 24 | inf / inf | inf / inf |
| plate | 1/32 | inf / 0 | inf / inf | inf / inf | inf / inf | inf / 0 |
| plate | 1/64 | 0 / 0 | inf / 12 | inf / 12 | inf / 0 | 0 / 0 |
| sphere | 1/16 | inf / inf | inf / 24 | inf / 24 | inf / inf | inf / inf |
| sphere | 1/32 | inf / 0 | inf / 24 | inf / inf | inf / inf | inf / 0 |
| sphere | 1/64 | inf / 0 | inf / 24 | inf / 0 | inf / 0 | inf / 0 |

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
| icosahedron | 1/64 | 0.03 | 4.8e-7 | 4.0e-8 | 1.4e-6 | 3.3e-8 | 5.3e-9 | 3.1e-13 |
| icosahedron | 1/64 | 0.1 | 4.1e-7 | 1.7e-8 | 4.1e-7 | 1.7e-8 | 8.1e-9 | 4.4e-13 |
| icosahedron | 1/64 | 0.3 | 9.3e-8 | 2.3e-9 | 9.3e-8 | 2.3e-9 | 2.3e-9 | 3.9e-13 |
| icosahedron | 1/64 | 1.0 | 1.4e-8 | 2.3e-10 | 1.4e-8 | 2.3e-10 | 2.3e-10 | 2.3e-13 |
| plate | 1/64 | 0.03 | 2.2e-6 | 3.7e-7 | 2.9e-6 | 3.4e-7 | 7.6e-9 | 4.7e-13 |
| plate | 1/64 | 0.1 | 4.6e-7 | 5.3e-8 | 4.6e-7 | 5.3e-8 | 7.8e-9 | 2.3e-13 |
| plate | 1/64 | 0.3 | 4.3e-8 | 4.1e-9 | 4.3e-8 | 4.1e-9 | 4.1e-9 | 3.0e-13 |
| plate | 1/64 | 1.0 | 2.5e-9 | 2.4e-10 | 2.5e-9 | 2.4e-10 | 2.4e-10 | 2.9e-13 |
| sphere | 1/64 | 0.03 | 2.7e-5 | 4.6e-7 | 6.8e-7 | 1.9e-7 | 1.2e-8 | 3.5e-13 |
| sphere | 1/64 | 0.1 | 5.4e-7 | 9.4e-9 | 5.4e-7 | 9.4e-9 | 7.9e-9 | 4.4e-13 |
| sphere | 1/64 | 0.3 | 1.9e-7 | 3.1e-9 | 1.9e-7 | 3.1e-9 | 3.1e-9 | 3.5e-13 |
| sphere | 1/64 | 1.0 | 1.4e-8 | 2.5e-10 | 1.4e-8 | 2.5e-10 | 2.5e-10 | 4.3e-13 |

### W4: the ledger against the error, every Pieces and root read with a finite bound

- reads with a finite, non-zero bound: 18128; error above bound + 2e-12 rad: **0**
- every cell exact (bound identically 0; 1440 reads): the worst error is the closed form's rounding, 1.3e-11 rad, 2.5e-10 of the signal
- where the error is above 1e-10 rad (13051 reads): bound / error min 26.5, median 1560.5, 90th percentile 44570, max 4070445364; 5326 of 13051 within 1000
- Pieces, octupole off: bound / error median 2127.5, max 2935232 (5100 reads)
- Pieces, octupole on: bound / error median 816.5, max 379457 (4531 reads)

### W6: the layered read L(tau): worst error over bodies, pitches, placements and towers, against tau

| tau (rad) | reads | worst error | above tau + 2e-12 | root | Pieces (reach 0/3/6/12/24/every) |
|---|---|---|---|---|---|
| 0.0001 | 1440 | 1.5e-6 | 0 | 216 | 902/0/20/48/254/0 |
| 1e-06 | 1440 | 4.4e-9 | 0 | 108 | 568/0/0/0/111/653 |
| 1e-08 | 1440 | 6.3e-11 | 0 | 0 | 468/0/0/0/0/972 |
| 1e-10 | 1440 | 8.2e-12 | 0 | 0 | 242/0/0/0/0/1198 |

### Cost: one tower's read (both interferometers, Gauss order 6 on panels of 0.4 s), one thread, microseconds, least of three

| body | h | tower | whole mesh | ExactBody | Second | Pieces 3 + oct | Pieces 3, no oct | every cell | root | L(1e-6) | L(1e-8) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cube_aligned | 1/64 | 1.5 m | 76 | 77 | 40072 | - | - | - | 4 | 175047 | 2276834 |
| cube_aligned | 1/64 | 0.3 m clear | 81 | 82 | 44625 | - | - | - | 4 | 1944047 | 2212812 |
| cube_aligned | 1/64 | 10 m | 65 | 67 | 29172 | - | - | - | 6 | 114791 | 119586 |
| cube | 1/64 | 1.5 m | 60 | 61 | 51740 | - | - | - | 7 | 193604 | 4884056 |
| cube | 1/64 | 0.3 m clear | 76 | 77 | 67695 | - | - | - | 6 | 4704118 | 4614149 |
| cube | 1/64 | 10 m | 65 | 66 | 48632 | - | - | - | 4 | 303548 | 187079 |
| icosahedron | 1/64 | 1.5 m | 156 | 154 | 82867 | - | - | - | 7 | 180930 | 4037361 |
| icosahedron | 1/64 | 0.3 m clear | 118 | 118 | 59600 | - | - | - | 4 | 4344868 | 3848397 |
| icosahedron | 1/64 | 10 m | 149 | 155 | 43873 | - | - | - | 4 | 158706 | 158149 |
| plate | 1/64 | 1.5 m | 65 | 67 | 31403 | - | - | - | 4 | 94208 | 2520684 |
| plate | 1/64 | 0.3 m clear | 66 | 67 | 26709 | - | - | - | 6 | 2425936 | 2870091 |
| plate | 1/64 | 10 m | 63 | 64 | 22076 | - | - | - | 4 | 92938 | 89929 |
| sphere | 1/64 | 1.5 m | 8703 | 8546 | 72797 | - | - | - | 4 | 138502 | 8351555 |
| sphere | 1/64 | 0.3 m clear | 7130 | 7023 | 60847 | - | - | - | 7 | 8144851 | 8444163 |
| sphere | 1/64 | 10 m | 6599 | 6249 | 36792 | - | - | - | 4 | 143152 | 191281 |

### W5: the root read: the least clearance (m) beyond which the error stays at most tau, by order

Clearance is the arms' distance from the body's surface; grid 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 50, 70, 100 m, three directions, the worst of them. `>100` means not reached.

| body | max third / second moment | tau 1e-4: 0 / 2 / 3 | tau 1e-6: 0 / 2 / 3 | tau 1e-8: 0 / 2 / 3 |
|---|---|---|---|---|
| cube | 1.8e-15 / 7.4e+01 | 5 / 5 / 5 | 15 / 15 / 15 | 30 / 30 / 30 |
| cube_aligned | 2.9e-16 / 7.4e+01 | 6 / 6 / 6 | 12 / 12 / 12 | 25 / 25 / 25 |
| icosahedron | 2.2e-15 / 7.7e+01 | 2 / 2 / 2 | 5 / 5 / 5 | 10 / 10 / 10 |
| plate | 3.2e-16 / 1.1e+01 | 15 / 3 / 3 | 50 / 12 / 12 | 100 / 20 / 20 |
| sphere | 2.6e-14 / 7.0e+01 | 1 / 1 / 1 | 1.5 / 1.5 / 1.5 | 3 / 3 / 3 |
| armadillo | 2.0e+00 / 9.9e+00 | 12 / 6 / 4 | 50 / 20 / 10 | 100 / 50 / 20 |
| bracket | 1.7e+00 / 1.3e+01 | 10 / 8 / 4 | 50 / 12 / 10 | >100 / 50 / 20 |
| buddha | 3.7e-01 / 8.1e+00 | 10 / 3 / 3 | 50 / 15 / 8 | 100 / 30 / 15 |
| bunny | 1.8e+00 / 2.8e+01 | 20 / 8 / 4 | 50 / 15 / 10 | >100 / 50 / 25 |
| dragon | 4.4e-01 / 7.6e+00 | 10 / 5 / 3 | 50 / 15 / 8 | 100 / 50 / 20 |
| spot | 1.5e+00 / 2.2e+01 | 20 / 8 / 4 | 50 / 20 / 12 | >100 / 50 / 20 |
| study_sphere | 1.5e-12 / 2.3e+03 | 1 / 1 / 1 | 4 / 4 / 4 | 8 / 8 / 8 |
| suzanne | 3.8e-01 / 6.4e+00 | 12 / 5 / 3 | 30 / 15 / 8 | 70 / 30 / 20 |
| teapot | 5.3e-02 / 6.1e+00 | 8 / 3 / 2 | 30 / 10 / 6 | 100 / 25 / 12 |
| torus | 2.8e-12 / 4.7e+03 | 50 / 15 / 15 | >100 / 30 / 30 | >100 / 70 / 70 |

Bound against error beyond twice the reach: 2265 reads, 0 with the error above bound + 2e-12 rad. Control (the bound started two orders late, monopole read): below the error in 295 reads.

### W7: `cav run` against the harness (errors against the same scene read Exact, rad; three towers 1.5 m away)

| body | representation | cav run: error per tower | harness: error per tower | ratio |
|---|---|---|---|---|
| icosahedron | Second | 3.2e-6, 6.0e-7, 1.6e-6 | 3.2e-6, 6.1e-7, 1.6e-6 | 1.00, 0.99, 1.00 |
| icosahedron | Pieces | 1.9e-7, 4.2e-8, 1.0e-7 | 1.9e-7, 4.2e-8, 1.0e-7 | 1.00, 1.00, 1.00 |
| spot | Second | 2.8e-8, 2.0e-8, 3.1e-8 | 2.8e-8, 2.0e-8, 3.1e-8 | 1.00, 1.01, 1.00 |
| spot | Pieces | 3.8e-9, 2.8e-10, 3.0e-9 | 3.8e-9, 2.7e-10, 3.0e-9 | 1.00, 1.03, 1.00 |
| bracket | Second | 1.4e-8, 2.0e-8, 1.5e-8 | 1.4e-8, 2.0e-8, 1.5e-8 | 1.00, 1.00, 1.00 |
| bracket | Pieces | 2.2e-9, 3.5e-10, 1.1e-10 | 2.2e-9, 3.6e-10, 9.5e-11 | 1.00, 0.95, 1.11 |
