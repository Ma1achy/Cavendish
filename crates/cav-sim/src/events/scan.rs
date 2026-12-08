//! Finding when a condition is first met (TASK-S6-14): **conservative advancement**, then
//! bisection on [`Time`].
//!
//! A condition is a function `h(t)` whose being below zero means the condition holds: the signed
//! distance of a body to a region, the distance between two bodies less the meeting distance.
//! Given a bound `v` on how fast `h` can change (`|ḣ| ≤ v`, the speed of the bodies, since a signed
//! distance is 1-Lipschitz), the scan stands at `t` and steps `|h(t)| / v`: **no crossing can be
//! nearer**, so none is stepped over. A step is never shorter than [`TOLERANCE`], so an excursion
//! under 2⁻³⁰ s (0.93 ns) can be missed, and nothing else can. When `h` has changed sign the
//! bracket is bisected to [`TOLERANCE`], and the **right end**, the first instant found on the
//! condition's side, is the answer. It uses + − × ÷ only, so it is the same bits everywhere.
//!
//! **Grazing.** A body that slides along a surface, or hovers within a nanometre of it, would take
//! a floor-sized step for ever (a 2 s slide is 2·10⁹ steps). After [`BACK_OFF`] floor-sized steps
//! in a row the floor doubles, to at most [`FLOOR_MAX`] (2⁻¹² s), and it resets at the next step
//! that is longer than the floor. So an excursion is seen if it lasts 2⁻³⁰ s, or 2⁻¹² s (0.24 ms)
//! when the body has been hugging the surface within `v · 2⁻³⁰` metres for a while: such a body
//! is grazing, not crossing.

use cav_core::time::Time;

use super::TOLERANCE;

/// How many floor-sized steps in a row before the floor doubles.
pub const BACK_OFF: u32 = 64;
/// The most the floor of a step grows to while a body grazes, seconds (2⁻¹²).
pub const FLOOR_MAX: f64 = 1.0 / 4096.0;

/// A bound on a path's speed, valid up to an instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bound {
    /// Metres per second.
    pub speed: f64,
    /// The latest instant it holds to; the scan asks again from there.
    pub until: Time,
}

/// What a scan did, for the profiler and the tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    /// Evaluations of `h`.
    pub evaluations: u64,
    /// Shots read for `Reading` conditions (counting a shot read again after a firing).
    pub readings: u64,
}

/// The first instant in `(from, to]` at which the condition's state is `want` (`h < 0` is true),
/// given that it is the other at `from`; `None` if there is none. `bound(t, limit)` is a speed
/// bound from `t` valid to an instant at most `limit`.
///
/// # Errors
/// What `bound` says (a body with no speed bound).
pub fn first_crossing(
    h: &dyn Fn(Time) -> f64,
    bound: &dyn Fn(Time, Time) -> Result<Bound, String>,
    from: Time,
    to: Time,
    want: bool,
    work: &mut Work,
) -> Result<Option<Time>, String> {
    let state = |t: Time, work: &mut Work| {
        work.evaluations += 1;
        let v = h(t);
        (v < 0.0, v)
    };
    let mut t = from;
    let (_, mut value) = state(t, work);
    while t < to {
        let Bound { speed, until } = bound(t, to)?;
        let until = if until > to { to } else { until };
        if until <= t {
            return Err("a speed bound ended before it began".into());
        }
        if speed <= 0.0 {
            // Nothing moves here: the state does not change before `until`.
            t = until;
            value = state(t, work).1;
            continue;
        }
        let (mut floor, mut run) = (TOLERANCE, 0u32);
        while t < until {
            // The distance to the boundary on this side of it, and the time that takes at most.
            let raw = value.abs() / speed;
            let step = if raw > floor {
                (floor, run) = (TOLERANCE, 0);
                raw
            } else {
                run += 1;
                if run >= BACK_OFF {
                    (floor, run) = ((floor * 2.0).min(FLOOR_MAX), 0);
                }
                floor
            };
            let next = if until.since(t) <= step { until } else { t + step };
            let (now, v) = state(next, work);
            if now == want {
                return Ok(Some(bisect(h, t, next, want, work)));
            }
            t = next;
            value = v;
        }
    }
    Ok(None)
}

/// Bisects `(lo, hi]` — the state at `lo` is not `want`, at `hi` it is — to [`TOLERANCE`] and
/// returns the right end.
fn bisect(h: &dyn Fn(Time) -> f64, mut lo: Time, mut hi: Time, want: bool, work: &mut Work) -> Time {
    while hi.since(lo) > TOLERANCE {
        let mid = lo.midpoint(hi);
        if mid <= lo || mid >= hi {
            break;
        }
        work.evaluations += 1;
        if (h(mid) < 0.0) == want {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}
