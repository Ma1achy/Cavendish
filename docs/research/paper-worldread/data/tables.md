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
- as CRITERIA.md W4 wrote it (error above 1e-12 rad, 15119 reads): bound / error median 1619; within 1000 for 6106 (40 %)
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
| cube_aligned | 1/64 | 1.5 m | 72 | 73 | 38712 | 72675 | 83644 | 1652411 | 7 | 136968 | 2246972 |
| cube_aligned | 1/64 | 0.3 m clear | 110 | 110 | 57436 | 129766 | 61164 | 2334701 | 9 | 2675373 | 2205320 |
| cube_aligned | 1/64 | 10 m | 66 | 67 | 35261 | 73620 | 40699 | 1739197 | 4 | 187355 | 116593 |
| cube | 1/64 | 1.5 m | 97 | 104 | 99948 | 195603 | 79021 | 4133812 | 4 | 167162 | 4624633 |
| cube | 1/64 | 0.3 m clear | 79 | 77 | 61646 | 122579 | 75549 | 3679116 | 5 | 4218939 | 3944406 |
| cube | 1/64 | 10 m | 65 | 66 | 50725 | 102486 | 51289 | 3982780 | 4 | 161191 | 172004 |
| icosahedron | 1/64 | 1.5 m | 118 | 111 | 51210 | 96282 | 63551 | 3539580 | 4 | 181106 | 4301955 |
| icosahedron | 1/64 | 0.3 m clear | 117 | 124 | 59616 | 105525 | 66333 | 3360350 | 6 | 3999140 | 3583914 |
| icosahedron | 1/64 | 10 m | 152 | 153 | 42622 | 86257 | 51192 | 3315644 | 4 | 157844 | 159049 |
| plate | 1/64 | 1.5 m | 82 | 82 | 43514 | 54784 | 32349 | 2541005 | 6 | 100111 | 2344087 |
| plate | 1/64 | 0.3 m clear | 66 | 68 | 26944 | 59687 | 26812 | 2108890 | 4 | 2505063 | 2457329 |
| plate | 1/64 | 10 m | 88 | 87 | 28576 | 51625 | 28225 | 2548006 | 6 | 174464 | 111767 |
| sphere | 1/64 | 1.5 m | 7351 | 7985 | 88323 | 98856 | 63255 | 8471897 | 4 | 302416 | 9309054 |
| sphere | 1/64 | 0.3 m clear | 7078 | 7105 | 62751 | 115924 | 64690 | 8623770 | 8 | 8272387 | 8970810 |
| sphere | 1/64 | 10 m | 9722 | 10253 | 47012 | 112668 | 49772 | 8424588 | 7 | 249461 | 201581 |

## The ten shapes

Pitches: 32 and 64 cells across the largest extent; two lattice placements, two directions; towers beside the body (clearance 0.03, 0.1, 0.3, 1 m from its surface along the direction) and 5, 10, 30 m from the origin.

### Where the engine builds the exact pieces

`declined` counts the lattices (of two pitches times two placements) whose pieces would pass `MAX_PIECE_TRIANGLES` = 4,000,000, so only Second, Centroid and the root read exist there.

| body | triangles | cut cells at the finest pitch | declined |
|---|---|---|---|
| study_sphere | 5120 | 19271 | 0 of 4 |
| torus | 4096 | 11821 | 0 of 4 |
| teapot | 6646 | 7237 | 0 of 4 |
| suzanne | 1136 | 9484 | 0 of 4 |
| bunny | 69664 | 14152 | 4 of 4 |
| spot | 5856 | 11302 | 0 of 4 |
| bracket | 5280 | 9415 | 0 of 4 |
| dragon | 49138 | 10341 | 4 of 4 |
| armadillo | 59996 | 9964 | 4 of 4 |
| buddha | 47974 | 7765 | 4 of 4 |


### The near family: error against how far the arms pass from the surface (RMS worst, rad)

| body | h | clearance (m) | Second | Pieces 0 cells + octupole | 3 cells, no octupole | 3 cells + octupole | 12 cells + octupole | every cell |
|---|---|---|---|---|---|---|---|---|
| study_sphere | 1/32 | 0.03 | 8.2e-4 | 1.8e-5 | 1.9e-5 | 3.5e-6 | 8.0e-8 | 2.0e-12 |
| study_sphere | 1/32 | 0.1 | 3.6e-6 | 3.3e-7 | 3.6e-6 | 3.3e-7 | 8.8e-8 | 1.5e-12 |
| study_sphere | 1/32 | 0.3 | 2.7e-6 | 7.1e-8 | 2.7e-6 | 7.1e-8 | 4.2e-8 | 1.1e-12 |
| study_sphere | 1/32 | 1.0 | 6.8e-7 | 1.2e-8 | 6.8e-7 | 1.2e-8 | 1.2e-8 | 1.1e-12 |
| torus | 1/23 | 0.03 | 1.1e-3 | 1.8e-5 | 1.8e-5 | 2.8e-6 | 2.6e-7 | 4.6e-12 |
| torus | 1/23 | 0.1 | 1.2e-4 | 2.5e-6 | 1.9e-5 | 1.4e-6 | 3.6e-7 | 4.5e-12 |
| torus | 1/23 | 0.3 | 5.8e-6 | 1.9e-7 | 5.8e-6 | 1.9e-7 | 3.5e-7 | 5.2e-12 |
| torus | 1/23 | 1.0 | 9.3e-7 | 4.1e-8 | 9.3e-7 | 4.1e-8 | 4.1e-8 | 6.2e-12 |
| teapot | 1/64 | 0.03 | 6.5e-8 | 9.2e-9 | 6.5e-8 | 9.2e-9 | 5.4e-9 | 2.1e-13 |
| teapot | 1/64 | 0.1 | 5.6e-8 | 3.7e-9 | 5.6e-8 | 3.7e-9 | 6.9e-9 | 1.9e-13 |
| teapot | 1/64 | 0.3 | 3.4e-8 | 9.0e-10 | 3.4e-8 | 9.0e-10 | 9.0e-10 | 4.7e-14 |
| teapot | 1/64 | 1.0 | 1.6e-9 | 7.2e-11 | 1.6e-9 | 7.2e-11 | 7.2e-11 | 2.4e-13 |
| suzanne | 1/64 | 0.03 | 3.7e-6 | 3.4e-7 | 3.7e-6 | 3.4e-7 | 7.3e-9 | 1.2e-13 |
| suzanne | 1/64 | 0.1 | 1.3e-7 | 1.8e-8 | 1.3e-7 | 1.8e-8 | 1.1e-8 | 1.5e-13 |
| suzanne | 1/64 | 0.3 | 2.3e-8 | 1.2e-9 | 2.3e-8 | 1.2e-9 | 1.2e-9 | 2.8e-13 |
| suzanne | 1/64 | 1.0 | 4.1e-9 | 1.6e-10 | 4.1e-9 | 1.6e-10 | 1.6e-10 | 3.0e-13 |
| bunny | 1/64 | 0.03 | 1.9e-6 | n/a | n/a | n/a | n/a | n/a |
| bunny | 1/64 | 0.1 | 3.4e-7 | n/a | n/a | n/a | n/a | n/a |
| bunny | 1/64 | 0.3 | 5.7e-8 | n/a | n/a | n/a | n/a | n/a |
| bunny | 1/64 | 1.0 | 4.2e-9 | n/a | n/a | n/a | n/a | n/a |
| spot | 1/64 | 0.03 | 1.8e-6 | 8.9e-8 | 1.9e-6 | 1.1e-7 | 2.3e-8 | 1.3e-13 |
| spot | 1/64 | 0.1 | 6.2e-7 | 3.2e-8 | 6.2e-7 | 3.2e-8 | 1.5e-8 | 3.0e-13 |
| spot | 1/64 | 0.3 | 9.1e-8 | 3.3e-9 | 9.1e-8 | 3.3e-9 | 3.3e-9 | 1.8e-13 |
| spot | 1/64 | 1.0 | 2.9e-9 | 2.0e-10 | 2.9e-9 | 2.0e-10 | 2.0e-10 | 3.0e-13 |
| bracket | 1/64 | 0.03 | 1.0e-7 | 1.5e-8 | 1.0e-7 | 1.5e-8 | 7.7e-9 | 9.1e-14 |
| bracket | 1/64 | 0.1 | 4.2e-8 | 4.3e-9 | 4.2e-8 | 4.3e-9 | 4.3e-9 | 1.9e-13 |
| bracket | 1/64 | 0.3 | 1.8e-8 | 9.1e-10 | 1.8e-8 | 9.1e-10 | 9.1e-10 | 4.9e-13 |
| bracket | 1/64 | 1.0 | 1.3e-9 | 8.4e-11 | 1.3e-9 | 8.4e-11 | 8.4e-11 | 5.1e-13 |
| dragon | 1/64 | 0.03 | 2.2e-6 | n/a | n/a | n/a | n/a | n/a |
| dragon | 1/64 | 0.1 | 8.8e-8 | n/a | n/a | n/a | n/a | n/a |
| dragon | 1/64 | 0.3 | 2.1e-8 | n/a | n/a | n/a | n/a | n/a |
| dragon | 1/64 | 1.0 | 1.9e-9 | n/a | n/a | n/a | n/a | n/a |
| armadillo | 1/64 | 0.03 | 3.3e-7 | n/a | n/a | n/a | n/a | n/a |
| armadillo | 1/64 | 0.1 | 2.7e-7 | n/a | n/a | n/a | n/a | n/a |
| armadillo | 1/64 | 0.3 | 4.4e-8 | n/a | n/a | n/a | n/a | n/a |
| armadillo | 1/64 | 1.0 | 2.9e-9 | n/a | n/a | n/a | n/a | n/a |
| buddha | 1/64 | 0.03 | 5.8e-7 | n/a | n/a | n/a | n/a | n/a |
| buddha | 1/64 | 0.1 | 1.5e-7 | n/a | n/a | n/a | n/a | n/a |
| buddha | 1/64 | 0.3 | 8.8e-9 | n/a | n/a | n/a | n/a | n/a |
| buddha | 1/64 | 1.0 | 8.4e-10 | n/a | n/a | n/a | n/a | n/a |

### W4: the ledger against the error, every Pieces and root read with a finite bound

- reads with a finite, non-zero bound: 4610; error above bound + 2e-12 rad: **10**
- every cell exact (bound identically 0; 336 reads): the worst error is the closed form's rounding, 3.7e-11 rad, 6.1e-10 of the signal
- where the error is above 1e-10 rad (3375 reads): bound / error min 18.4, median 1143.8, 90th percentile 9874, max 1090955775; 1586 of 3375 within 1000
- as CRITERIA.md W4 wrote it (error above 1e-12 rad, 3876 reads): bound / error median 1192; within 1000 for 1796 (46 %)
- Pieces, octupole off: bound / error median 2192.5, max 203133 (1174 reads)
- Pieces, octupole on: bound / error median 969.5, max 663251 (989 reads)

### W6: the layered read L(tau): worst error over bodies, pitches, placements and towers, against tau

| tau (rad) | reads | worst error | above tau + 2e-12 | root | Pieces (reach 0/3/6/12/24/every) |
|---|---|---|---|---|---|
| 0.0001 | 392 | 4.8e-7 | 0 | 112 | 191/0/3/27/59/0 |
| 1e-06 | 360 | 6.1e-9 | 0 | 56 | 133/0/0/0/1/170 |
| 1e-08 | 336 | 3.2e-11 | 0 | 0 | 120/0/0/0/0/216 |
| 1e-10 | 336 | 3.7e-11 | 0 | 0 | 72/0/0/0/0/264 |

### Far family: error against the distance from the origin, finest pitch (RMS worst, rad)

| body | d (m) | Second | 3 cells, no octupole | 3 cells + octupole | root octupole |
|---|---|---|---|---|---|
| study_sphere | 5 | 1.1e-8 | 1.1e-8 | 2.0e-10 | 2.0e-7 |
| study_sphere | 10 | 2.0e-10 | 2.0e-10 | 3.3e-12 | 1.8e-9 |
| study_sphere | 30 | 6.9e-13 | 6.9e-13 | 4.7e-13 | 3.7e-13 |
| torus | 5 | 3.4e-8 | 3.4e-8 | 1.5e-9 | 5.6e-2 |
| torus | 10 | 5.4e-10 | 5.4e-10 | 2.4e-11 | 1.3e-3 |
| torus | 30 | 6.7e-13 | 6.7e-13 | 1.0e-12 | 1.1e-6 |
| teapot | 5 | 1.6e-11 | 1.6e-11 | 2.9e-13 | 3.5e-6 |
| teapot | 10 | 7.8e-13 | 7.8e-13 | 1.8e-14 | 4.7e-8 |
| teapot | 30 | 1.7e-13 | 1.7e-13 | 1.7e-13 | 7.6e-11 |
| suzanne | 5 | 1.8e-11 | 1.8e-11 | 7.8e-13 | 7.9e-6 |
| suzanne | 10 | 2.9e-13 | 2.9e-13 | 1.4e-13 | 1.5e-7 |
| suzanne | 30 | 2.4e-13 | 2.4e-13 | 2.4e-13 | 2.0e-10 |
| bunny | 5 | 2.7e-11 | n/a | n/a | 2.7e-5 |
| bunny | 10 | 1.3e-12 | n/a | n/a | 1.3e-6 |
| bunny | 30 | 6.7e-13 | n/a | n/a | 7.5e-10 |
| spot | 5 | 2.2e-11 | 2.2e-11 | 6.5e-13 | 4.7e-5 |
| spot | 10 | 8.2e-13 | 8.2e-13 | 9.0e-14 | 1.4e-6 |
| spot | 30 | 2.4e-13 | 2.4e-13 | 2.4e-13 | 4.7e-10 |
| bracket | 5 | 3.8e-12 | 3.8e-12 | 7.1e-13 | 3.0e-5 |
| bracket | 10 | 2.1e-13 | 2.1e-13 | 4.4e-13 | 8.4e-7 |
| bracket | 30 | 2.1e-12 | 2.1e-12 | 2.1e-12 | 5.1e-10 |
| dragon | 5 | 8.7e-12 | n/a | n/a | 4.7e-6 |
| dragon | 10 | 6.6e-13 | n/a | n/a | 1.3e-7 |
| dragon | 30 | 5.3e-13 | n/a | n/a | 1.4e-10 |
| armadillo | 5 | 1.3e-11 | n/a | n/a | 1.8e-5 |
| armadillo | 10 | 2.7e-13 | n/a | n/a | 4.8e-7 |
| armadillo | 30 | 2.5e-13 | n/a | n/a | 2.3e-10 |
| buddha | 5 | 8.1e-12 | n/a | n/a | 1.2e-5 |
| buddha | 10 | 1.6e-13 | n/a | n/a | 2.3e-7 |
| buddha | 30 | 4.2e-13 | n/a | n/a | 2.9e-10 |

### Cost: one tower's read (both interferometers, Gauss order 6 on panels of 0.4 s), one thread, microseconds, least of three

| body | h | tower | whole mesh | ExactBody | Second | Pieces 3 + oct | Pieces 3, no oct | every cell | root | L(1e-6) | L(1e-8) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| study_sphere | 1/32 | 0.3 m clear | 28639 | 28177 | 57986 | 105994 | 111944 | 14659481 | 5 | 15170694 | 14943174 |
| study_sphere | 1/32 | 10 m | 48412 | 48240 | 84801 | 108546 | 55978 | 16146789 | 16 | 218321 | 172499 |
| torus | 1/23 | 0.3 m clear | 21571 | 22502 | 37244 | 60904 | 40734 | 7536024 | 4 | 8473634 | 8916381 |
| torus | 1/23 | 10 m | 22855 | 23285 | 29199 | 58988 | 31012 | 8007083 | 7 | 93682 | 94755 |
| teapot | 1/64 | 0.3 m clear | 50588 | 46398 | 23008 | 42476 | 19984 | 9476414 | 4 | 58459 | 9425627 |
| teapot | 1/64 | 10 m | 53689 | 54116 | 18594 | 30249 | 25732 | 9399453 | 6 | 86653 | 79804 |
| suzanne | 1/64 | 0.3 m clear | 7569 | 6700 | 23399 | 44886 | 40630 | 6053162 | 5 | 5714310 | 6027620 |
| suzanne | 1/64 | 10 m | 8969 | 9030 | 23874 | 55389 | 20080 | 5694041 | 4 | 72671 | 70150 |
| bunny | 1/64 | 0.3 m clear | 460247 | 453141 | 34236 | - | - | - | 3 | - | - |
| bunny | 1/64 | 10 m | 487347 | 550771 | 37831 | - | - | - | 5 | - | - |
| spot | 1/64 | 0.3 m clear | 40066 | 35696 | 31692 | 60787 | 40020 | 13052178 | 4 | 13638721 | 12690527 |
| spot | 1/64 | 10 m | 35104 | 35455 | 20738 | 49759 | 26667 | 12051385 | 4 | 85796 | 83096 |
| bracket | 1/64 | 0.3 m clear | 32564 | 34258 | 24834 | 44999 | 37082 | 15612504 | 5 | 77517 | 15781207 |
| bracket | 1/64 | 10 m | 34474 | 32283 | 17657 | 38262 | 19303 | 15113940 | 4 | 70292 | 72683 |
| dragon | 1/64 | 0.3 m clear | 353493 | 348357 | 22383 | - | - | - | 4 | - | - |
| dragon | 1/64 | 10 m | 448343 | 411030 | 16557 | - | - | - | 4 | - | - |
| armadillo | 1/64 | 0.3 m clear | 447581 | 504583 | 27460 | - | - | - | 5 | - | - |
| armadillo | 1/64 | 10 m | 449051 | 431833 | 18509 | - | - | - | 4 | - | - |
| buddha | 1/64 | 0.3 m clear | 370007 | 388492 | 25780 | - | - | - | 5 | - | - |
| buddha | 1/64 | 10 m | 381051 | 339272 | 11805 | - | - | - | 4 | - | - |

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
