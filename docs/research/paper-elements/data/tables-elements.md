# Rod and sheet, measured (written by sweep.py)

ε = 2^-53 = 1.110e-16. Errors relative.

## Rod: worst error by family, over d = 1e-12 … 1e6 L

| rod | family | U | g | T | textbook ln U |
|---|---|---|---|---|---|
| axis | broadside | 4.42e-16 | 1.61e-16 | 3.86e-16 | 2.84e-03 |
| axis | beyond_end | 2.35e-16 | 2.33e-16 | 2.37e-16 | 4.02e-06 |
| axis | end_transverse | 2.22e-16 | 5.05e-16 | 5.88e-16 | 3.14e-06 |
| axis | generic | 3.14e-16 | 4.55e-16 | 7.07e-16 | 1.57e-04 |
| generic | broadside | 8.40e-08 | 1.57e-04 | 3.15e-04 | 1.79e-03 |
| generic | beyond_end | 2.69e-16 | 4.33e-16 | 6.00e-16 | 1.13e-06 |
| generic | end_transverse | 3.70e-16 | 4.45e-16 | 7.89e-16 | 8.77e-06 |
| generic | generic | 1.49e-06 | 1.01e-04 | 2.08e-04 | 4.63e-04 |

## Rod: the limit cases

- axis on_rod_centre: reference inf; engine U = 4.872321846511514e+19
- axis on_rod_quarter: reference inf; engine U = 4.872321846511514e+19
- axis at_end: reference inf; engine U = nan
- generic on_rod_centre: reference 7.368409e+01; engine U = 73.68409357311484
- generic on_rod_quarter: reference 7.534232e+01; engine U = 75.3423216497184
- generic at_end: reference inf; engine U = nan

## Sheet: worst error by family

| sheet | family | U | U (control) | g |
|---|---|---|---|---|
| square | above_centre | 3.52e-16 | 2.91e-16 | 3.74e-16 |
| square | above_edge | 2.89e-16 | 3.79e-16 | 1.29e-10 |
| square | above_vertex | 2.12e-16 | 2.88e-16 | 4.17e-10 |
| square | generic | 6.94e-11 | 7.81e-06 | 3.13e-10 |
| square | in_plane_outside_edge | 9.99e-11 | 6.15e-10 | 1.39e-10 |
| square | on_centre | 1.00e-16 | 1.00e-16 | 0.00e+00 |
| square | on_edge_midpoint | 2.19e-18 | nan | nan |
| square | on_near_edge_1e-9 | 1.01e-17 | nan | 0.00e+00 |
| square | on_vertex | 1.00e-16 | nan | nan |
| pentagon | above_centre | 1.41e-10 | 2.99e-06 | 3.87e-10 |
| pentagon | above_edge | 1.01e-10 | 1.99e-05 | 3.81e-08 |
| pentagon | above_vertex | 2.55e-10 | 4.38e-05 | 3.12e-10 |
| pentagon | generic | 8.92e-11 | 2.51e-05 | 2.66e-10 |
| pentagon | in_plane_outside_edge | 2.45e-10 | 8.23e-10 | 1.13e-07 |
| pentagon | on_centre | 2.57e-18 | 1.94e-16 | 8.45e-15 |
| pentagon | on_edge_midpoint | 4.99e-16 | nan | 1.01e+00 |
| pentagon | on_near_edge_1e-9 | 4.80e-16 | nan | 7.67e-10 |
| pentagon | on_vertex | 1.88e-16 | nan | nan |
