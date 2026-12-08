"""Measured check of proofs/polyhedral-gravity/PolyhedralGravity/Stability.lean (triple_error,
numerator_error_ratio) in IEEE double precision.

The Lean theorems bound |fl(a.(b x c)) - a.(b x c)| by 32 eps alpha beta gamma under the standard
rounding model (inputs exact, no under/overflow), eps = 2^-53, for eps <= 1/100, with the operations
in the order of `tripleFl`: cross components (b_i c_j - b_j c_i), then the dot product summed left to
right.  This script evaluates exactly that order in double precision on random faces, with every
coordinate a multiple of 2^-40 (so that r2 = r1 + e2 is exact and the two forms compute the same
exact number), against the exact value (Fraction), and reports, per ratio R/s:

* max measured error / proven bound, for the triple-product form (R, R, R) and the numerator-rule
  form (R, s, s); the pass criterion, written before running: every ratio is <= 1;
* the ratio of the two forms' mean errors against (R/s)^2 (the rewrite's predicted gain);
* control arms, which must FAIL: (i) the proven bound with the constant 32 replaced by 0.01 is
  violated; (ii) the numerator-rule bound (R s^2) is violated by the triple-product form once R/s
  is large (the forms are not interchangeable in their error).

Run:  python3 rounding_check.py   (about 20 s).  Output: rounding_check.json.
"""

import json
import random
from fractions import Fraction
from pathlib import Path

EPS = 2.0 ** -53
GRID = 2.0 ** -40


def fl_triple(a, b, c):
    """a . (b x c) evaluated left to right, as `tripleFl` in Lean."""
    w0 = b[1] * c[2] - b[2] * c[1]
    w1 = b[2] * c[0] - b[0] * c[2]
    w2 = b[0] * c[1] - b[1] * c[0]
    return (a[0] * w0 + a[1] * w1) + a[2] * w2


def exact_triple(a, b, c):
    """Exact a . (b x c) of float vectors, in rational arithmetic."""
    a, b, c = ([Fraction(x) for x in v] for v in (a, b, c))
    w0 = b[1] * c[2] - b[2] * c[1]
    w1 = b[2] * c[0] - b[0] * c[2]
    w2 = b[0] * c[1] - b[1] * c[0]
    return a[0] * w0 + a[1] * w1 + a[2] * w2


def quantise(x):
    return round(x / GRID) * GRID


def trial(rng, big_r, s):
    """One face: r1 with components up to big_r, edge vectors with components up to s."""
    r1 = [quantise(rng.uniform(-big_r, big_r)) for _ in range(3)]
    e2 = [quantise(rng.uniform(-s, s)) for _ in range(3)]
    e3 = [quantise(rng.uniform(-s, s)) for _ in range(3)]
    r2 = [x + y for x, y in zip(r1, e2)]
    r3 = [x + y for x, y in zip(r1, e3)]
    exact = exact_triple(r1, r2, r3)
    exact_b = exact_triple(r1, e2, e3)
    assert exact == exact_b  # triple_eq_edges, in exact arithmetic on these inputs
    err_a = abs(Fraction(fl_triple(r1, r2, r3)) - exact)
    err_b = abs(Fraction(fl_triple(r1, e2, e3)) - exact)
    comp_r = max(abs(x) for v in (r1, r2, r3) for x in v)
    comp_s = max(abs(x) for v in (e2, e3) for x in v)
    return float(err_a), float(err_b), comp_r, comp_s


def main():
    rng = random.Random(20261208)
    rows = []
    for ratio in (1.0, 1e1, 1e2, 1e3, 1e4, 1e5):
        s = 1.0 / ratio
        big_r = 1.0
        worst_a = worst_b = worst_a_vs_b = 0.0
        sum_a = sum_b = sum_ba = sum_bb = 0.0
        n = 2000
        bad_control = 0
        for _ in range(n):
            err_a, err_b, cr, cs = trial(rng, big_r, s)
            bound_a = 32 * EPS * cr ** 3
            bound_b = 32 * EPS * cr * cs ** 2
            worst_a = max(worst_a, err_a / bound_a)
            worst_b = max(worst_b, err_b / bound_b)
            worst_a_vs_b = max(worst_a_vs_b, err_a / bound_b)
            sum_a += err_a
            sum_ba += bound_a
            sum_bb += bound_b
            sum_b += err_b
            if err_b > 0.01 * EPS * cr * cs ** 2:
                bad_control += 1
        rows.append({
            "R_over_s": ratio,
            "max_err_over_bound_triple_form": worst_a,
            "max_err_over_bound_rule_form": worst_b,
            "control_triple_form_err_over_rule_bound": worst_a_vs_b,
            "control_const_0.01_violated_fraction": bad_control / n,
            "mean_err_triple_form": sum_a / n,
            "mean_err_rule_form": sum_b / n,
            "mean_bound_triple_form": sum_ba / n,
            "mean_bound_rule_form": sum_bb / n,
            "mean_err_ratio_triple_over_rule": sum_a / sum_b if sum_b else None,
            "predicted_gain_(R/s)^2": ratio ** 2,
        })
    Path(__file__).with_name("rounding_check.json").write_text(json.dumps(rows, indent=1))
    for row in rows:
        print(row)
    assert all(r["max_err_over_bound_triple_form"] <= 1 for r in rows)
    assert all(r["max_err_over_bound_rule_form"] <= 1 for r in rows)
    assert rows[-1]["control_triple_form_err_over_rule_bound"] > 1
    assert rows[-1]["control_const_0.01_violated_fraction"] > 0


main()
