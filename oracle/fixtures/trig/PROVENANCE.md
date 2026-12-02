# sin and cos of turns at 40 digits

`sin_cos_turns.txt` is the referee of the portable trigonometry, `cav_core::trig` (C7 of
`docs/slices/S29.md`, TASK-S29-04). Each line is a point `x`, in turns, with `sin(2πx)` and
`cos(2πx)` at 40 digits as double-doubles, all as the hexadecimal bits of `f64`s.

The points: the 2,048 points `i/2048` of a turn, 4,096 golden-ratio steps over a turn, the 16
doubles either side of every eighth of a turn from −1 to 1 and `k/8 ± 2⁻ᵉ` for `e` = 20, 23, … 53,
the powers of two (and three times them) from 2⁻¹ down to the smallest subnormal, and whole turns
from 2²⁰ to 10³⁰⁰ plus a fraction, both signs.

Made by:

```
python scripts/trig_turns_at_40_digits.py oracle/fixtures/trig/sin_cos_turns.txt
```

The values are mpmath's `sinpi` and `cospi` of `2x`, which reduce the argument exactly, at 40
digits. The same script fits the polynomials `cav_core::trig` uses and prints them.

The quick test `sin_cos_turns_is_within_an_ulp` checks the file's SHA-256 before it reads it.
Remake it only for a reason that is recorded, and say so in the slice notes. Never remake it to
make the case pass.
