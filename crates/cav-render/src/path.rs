//! A body's drawn path (S20): the curve its motion traces, cut into straight pieces by its
//! geometry, not by the clock.
//!
//! Until S20 a path was 96 pieces across the whole timeline, so a quick circle got a handful of
//! pieces a turn and was drawn as a square (or a star). Now:
//!
//! - the path is drawn only while the body exists (from `appears` to `vanishes`, inside the
//!   timeline), over at most [`PATH_SPAN`] seconds;
//! - a motion that repeats ([`Motion::period`]) is drawn over one period: its whole closed curve,
//!   however many times the timeline goes round it;
//! - it is cut where the motion has a kink ([`Motion::breaks`]), and each smooth stretch starts
//!   as four pieces to each period of the motion's quickest part ([`Motion::fastest`]);
//! - each piece is halved until it is flat: its chord's sag (how far the path's point at the
//!   middle of the piece's time, and at its quarters, is from the chord) is at most
//!   [`SAG_FRACTION`] of the radius of the circle through the chord's ends and that point, or
//!   [`SAG_FLOOR`] metres if that is more.
//!
//! **Bound.** The drawn polyline is within 1 % of the path's local radius of curvature (as
//! estimated from each chord), or 1 cm, of the true path; every vertex is on the path
//! (`position(t)` for a time `t` that is kept with it). **Unless** the path would need more
//! pieces than it is allowed ([`allowance`]: [`PATH_PIECES`] a body, [`SCENE_PATH_PIECES`] a
//! scene) or more than [`MAX_DEPTH`] halvings: then it is drawn as finely as that allows, evenly,
//! and flagged ([`Path::capped`]), which [`crate::decimation`] reports. It is never silently
//! coarse.

use cav_core::Vec3;
use cav_sim::{BodySpec, Cycle, Motion, Poses, SceneSpec};

/// The most straight pieces one body's path is drawn in.
pub const PATH_PIECES: usize = 4096;

/// The most straight pieces the paths of a whole scene are drawn in: shared evenly between the
/// bodies that have paths (a thousand bodies get 131 each).
pub const SCENE_PATH_PIECES: usize = 131_072;

/// The longest stretch of the timeline a path that does not repeat is drawn over, seconds.
pub const PATH_SPAN: f64 = 1.0e4;

/// The largest sag of a chord, as a fraction of the path's local radius of curvature.
pub const SAG_FRACTION: f64 = 0.01;

/// The sag that is always allowed, metres: a path is not cut finer than a centimetre matters.
pub const SAG_FLOOR: f64 = 0.01;

/// How many pieces each period of the motion's quickest part starts as, before any is halved.
pub const SEEDS_PER_PERIOD: f64 = 4.0;

/// The most times a starting piece is halved.
pub const MAX_DEPTH: u32 = 8;

/// A point of a drawn path: when the body is there, seconds on the scene's clock, and where,
/// metres in the world's frame (x east, y north, z up). It is `position(t)` exactly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knot {
    /// The time, seconds.
    pub t: f64,
    /// The body's position then, metres.
    pub at: Vec3,
}

/// A body's path as it is drawn: one polyline, its knots in order of time.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Path {
    /// The knots. Each neighbouring pair is one straight piece; fewer than two is no path.
    pub knots: Vec<Knot>,
    /// Whether the path met its cap of pieces (or of halvings) before every piece was flat: it
    /// is then coarser than the bound in this module's notes.
    pub capped: bool,
}

impl Path {
    /// How many straight pieces it has.
    #[must_use]
    pub fn pieces(&self) -> usize {
        self.knots.len().saturating_sub(1)
    }
}

/// Whether body `n` of `scene` has a path to draw: its motion goes somewhere (it repeats, or it
/// has a pass's start and stop, or it is a tree that is not at rest). A body at rest has none.
/// Builds the scene's [`Poses`]; [`has_path_with`] takes them.
#[must_use]
pub fn has_path(scene: &SceneSpec, n: usize) -> bool {
    has_path_with(scene, &Poses::of(scene, n), n)
}

/// [`has_path`] with the scene's poses given (made once for every body).
#[must_use]
pub fn has_path_with(scene: &SceneSpec, poses: &Poses, n: usize) -> bool {
    let body = &scene.bodies[n];
    if body.motion.as_live().is_some() || resolved_orbit_rate(poses, n, body).is_some() {
        return true;
    }
    if body.motion.is_plain() && !is_in_a_frame(poses, n) {
        let (from, to) = Poses::window(scene.duration);
        poses.frequency(n).is_some() || !poses.breaks(n, from, to).is_empty()
    } else {
        // A tree: it goes somewhere unless it stays where it is.
        poses.cycle(n) != Cycle::Still
    }
}

/// Whether body `n` is in another body's frame (so that its path is not its motion's alone).
fn is_in_a_frame(poses: &Poses, n: usize) -> bool {
    poses.frames_of(n) > 0
}

fn orientation_orbit_rate(orientation: Option<&cav_sim::Orientation>) -> Option<f64> {
    match orientation {
        Some(cav_sim::Orientation::Spin { frequency, pivot, .. })
            if *frequency > 0.0 && *pivot != [0.0; 3] =>
        {
            Some(*frequency)
        }
        Some(o @ cav_sim::Orientation::WindSpin { pivot, .. }) if *pivot != [0.0; 3] => {
            o.frequency().filter(|&f| f > 0.0)
        }
        _ => None,
    }
}

/// How often a body's centre goes round the pivot it turns about, hertz: `Some` for a body on a
/// `Spin` (or explicit-`wind_speed` `WindSpin`) with a pivot (an offset rotor, whose centre moves
/// though its motion may not), else `None`. Its path is the centre's, not the motion's alone
/// (TASK-S6-09).
#[must_use]
pub fn orbit_rate(body: &BodySpec) -> Option<f64> {
    orientation_orbit_rate(body.orientation.as_ref())
}

fn resolved_orbit_rate(poses: &Poses, n: usize, body: &BodySpec) -> Option<f64> {
    orientation_orbit_rate(poses.orientation(n).or(body.orientation.as_ref()))
}

/// How many pieces each body's path may have in `scene`: [`PATH_PIECES`], or an even share of
/// [`SCENE_PATH_PIECES`] when the scene has so many paths that that is less.
#[must_use]
pub fn allowance(scene: &SceneSpec) -> usize {
    allowance_with(scene, &Poses::new(scene))
}

/// [`allowance`] with the scene's poses given (made once for every body).
#[must_use]
pub fn allowance_with(scene: &SceneSpec, poses: &Poses) -> usize {
    let paths = (0..scene.bodies.len()).filter(|&n| has_path_with(scene, poses, n)).count().max(1);
    PATH_PIECES.min(SCENE_PATH_PIECES / paths)
}

/// The stretch of time a body's path is drawn over, `(from, to)` seconds: its lifetime within
/// the timeline of `duration` seconds, at most [`PATH_SPAN`] long, and one period of a motion
/// that repeats in less. `None` when the body is never there within the timeline.
#[must_use]
pub fn span(scene: &SceneSpec, poses: &Poses, n: usize) -> Option<(f64, f64)> {
    let (body, duration) = (&scene.bodies[n], scene.duration);
    let (appears, vanishes) = body.exists();
    // Drawn over a stretch of at most PATH_SPAN: plain seconds resolve it to 1e-7 s even at 1e9 s.
    let (appears, vanishes) = (appears.seconds(), vanishes.seconds());
    let from = appears.max(0.0);
    let mut to = vanishes.min(duration).min(from + PATH_SPAN);
    // A body going round a pivot repeats as its motion does; one at rest does so as its turn
    // does; a moving one about a pivot has no one period to say (it is drawn over its life).
    let period = match (resolved_orbit_rate(poses, n, body), &body.motion) {
        (Some(rate), Motion::Static { .. }) => Some(1.0 / rate),
        (Some(_), _) => None,
        (None, _) => poses.period(n),
    };
    if let Some(period) = period
        && period < to - from
    {
        to = from + period;
    }
    (to > from).then_some((from, to))
}

/// A motion's kinks as plain seconds: a path is cut over a short stretch, which `f64` seconds
/// resolve.
fn seconds(times: &[cav_core::time::Time]) -> Vec<f64> {
    times.iter().map(|b| b.seconds()).collect()
}

/// How far `p` is from the segment `a`–`b`, metres.
fn off_chord(a: Vec3, b: Vec3, p: Vec3) -> f64 {
    let chord = b - a;
    let length_squared = chord.dot(chord);
    if length_squared <= 0.0 {
        return (p - a).length();
    }
    let along = ((p - a).dot(chord) / length_squared).clamp(0.0, 1.0);
    (p - (a + chord * along)).length()
}

/// Whether the piece `a`–`b` is flat enough given `p`, a point of the path between them: `p`'s
/// distance from the chord is within [`SAG_FLOOR`], or within [`SAG_FRACTION`] of the radius of
/// the circle that has this chord and this sag.
#[must_use]
pub fn flat(a: Vec3, b: Vec3, p: Vec3) -> bool {
    let sag = off_chord(a, b, p);
    if sag <= SAG_FLOOR {
        return true;
    }
    let chord = (b - a).length();
    let radius = (0.25 * chord * chord + sag * sag) / (2.0 * sag);
    sag <= SAG_FRACTION * radius
}

/// One piece while the path is being cut: its ends, the path's points at the middle and the
/// quarters of its time once they have been looked at, and whether it has been found flat.
#[derive(Clone, Copy)]
struct Piece {
    a: Knot,
    b: Knot,
    middle: Option<Knot>,
    quarters: Option<[Knot; 2]>,
    flat: bool,
}

/// The path of `motion` from `from` to `to` seconds (a stretch such as [`span`] gives), in at
/// most `allowance` pieces. `gravity` is the site's, metres per second squared. See this
/// module's notes for the rule and its bound.
#[must_use]
pub fn path_of(motion: &Motion, gravity: f64, span: (f64, f64), allowance: usize) -> Path {
    let placed = motion.placed(gravity);
    let place = |t: f64| Vec3::from_array(placed(t));
    path_through(
        &place,
        &seconds(&motion.breaks_within(span.0, span.1)),
        motion.fastest(gravity),
        span,
        allowance,
    )
}

/// The path of a point that is at `place(t)` at `t` seconds, from `from` to `to` (`span`), in at
/// most `allowance` pieces: [`path_of`] for any position, given where its kinks are (`breaks`,
/// seconds) and how quick its quickest part is (`fastest`, hertz). The body's own path, with a
/// pivot, is one of these.
#[must_use]
pub fn path_through(
    place: &dyn Fn(f64) -> Vec3,
    breaks: &[f64],
    fastest: f64,
    (from, to): (f64, f64),
    allowance: usize,
) -> Path {
    let allowance = allowance.max(1);
    let knot = |t: f64| Knot { t, at: place(t) };
    if to <= from || !from.is_finite() || !to.is_finite() {
        return Path::default();
    }
    // The smooth stretches: cut at the motion's kinks.
    let mut cuts = vec![from];
    cuts.extend(breaks.iter().copied().filter(|t| *t > from && *t < to));
    cuts.push(to);
    // Four pieces to each period of the quickest part, to begin with.
    let rate = fastest.max(0.0) * SEEDS_PER_PERIOD;
    let seeds: Vec<f64> = cuts.windows(2).map(|w| ((w[1] - w[0]) * rate).ceil().max(1.0)).collect();
    let wanted: f64 = seeds.iter().sum();
    let mut capped = false;
    let mut pieces: Vec<Piece> = Vec::new();
    for (stretch, &seeds) in cuts.windows(2).zip(&seeds) {
        // Too many to begin with: an even share of what is allowed. (They are then looked at
        // as any piece is: a path that is flat at that, a tiny one, is whole; any other is
        // flagged, since nothing is left to halve it with.)
        let count = if wanted > allowance as f64 {
            let share = (stretch[1] - stretch[0]) / (to - from);
            ((allowance as f64 * share).floor() as usize).max(1)
        } else {
            seeds as usize
        };
        let at = |k: usize| stretch[0] + (stretch[1] - stretch[0]) * (k as f64 / count as f64);
        let mut a = knot(stretch[0]);
        for k in 1..=count {
            // The stretch's own end exactly, not a product that rounds beside it.
            let b = knot(if k == count { stretch[1] } else { at(k) });
            pieces.push(Piece { a, b, middle: None, quarters: None, flat: false });
            a = b;
        }
    }
    // Halve what is not flat, a level at a time, so that a path that meets its cap is evenly
    // fine along its length.
    for depth in 0..=MAX_DEPTH {
        let mut bent = 0;
        for piece in pieces.iter_mut().filter(|p| !p.flat) {
            let (from, to) = (piece.a.t, piece.b.t);
            let middle = *piece.middle.get_or_insert_with(|| knot(0.5 * (from + to)));
            let quarters = *piece
                .quarters
                .get_or_insert_with(|| [knot(0.5 * (from + middle.t)), knot(0.5 * (middle.t + to))]);
            piece.flat =
                [middle, quarters[0], quarters[1]].iter().all(|p| flat(piece.a.at, piece.b.at, p.at));
            bent += usize::from(!piece.flat);
        }
        if bent == 0 {
            break;
        }
        if depth == MAX_DEPTH || pieces.len() + bent > allowance {
            capped = true;
            break;
        }
        let mut halved = Vec::with_capacity(pieces.len() + bent);
        for piece in pieces {
            match (piece.flat, piece.middle, piece.quarters) {
                (false, Some(middle), Some([first, second])) => {
                    let half =
                        |a, b, middle| Piece { a, b, middle: Some(middle), quarters: None, flat: false };
                    halved.push(half(piece.a, middle, first));
                    halved.push(half(middle, piece.b, second));
                }
                _ => halved.push(piece),
            }
        }
        pieces = halved;
    }
    // A stretch on which the body does not move (a pass before it sets off) is no line.
    let mut knots: Vec<Knot> = Vec::with_capacity(pieces.len() + 1);
    for piece in &pieces {
        if piece.a.at == piece.b.at && piece.flat {
            continue;
        }
        if knots.last().map(|k| k.t) != Some(piece.a.t) {
            // (A gap can only be a stretch at rest, so the path is still one polyline.)
            knots.push(piece.a);
        }
        knots.push(piece.b);
    }
    Path { knots, capped }
}

/// The path of body `n` of `scene`, in at most `allowance` pieces ([`allowance`]). Empty for a
/// body with no path, or one that is never there. Builds the scene's [`Poses`]; [`path_with`]
/// takes them.
#[must_use]
pub fn path(scene: &SceneSpec, n: usize, allowance: usize) -> Path {
    path_with(scene, &Poses::of(scene, n), n, allowance)
}

/// [`path`] with the scene's poses given (made once for every body).
#[must_use]
pub fn path_with(scene: &SceneSpec, poses: &Poses, n: usize, allowance: usize) -> Path {
    if !has_path_with(scene, poses, n) {
        return Path::default();
    }
    match span(scene, poses, n) {
        Some(stretch) => path_of_body(scene, poses, n, stretch, allowance),
        None => Path::default(),
    }
}

/// The path of body `n`'s centre over `span`: where its pose puts it (a stepped live body through
/// the single track `poses` holds, run once), through its motion's kinks and those of every frame
/// it is in, at the quickest part of its motion and of its turn about a pivot.
fn path_of_body(scene: &SceneSpec, poses: &Poses, n: usize, span: (f64, f64), allowance: usize) -> Path {
    if let Some(live) = scene.bodies[n].motion.as_live().filter(|l| l.is_stepped())
        && !scene.bodies[n].mass_in(scene).is_ok_and(|m| m.is_finite() && m > 0.0)
    {
        let place = |_: f64| Vec3::from_array(live.state.position);
        return path_through(&place, &seconds(&poses.breaks(n, span.0, span.1)), 0.0, span, allowance);
    }
    let place = |t: f64| poses.position(n, t);
    let rate = resolved_orbit_rate(poses, n, &scene.bodies[n]).unwrap_or(0.0);
    let fastest = poses.fastest(n).max(rate);
    path_through(&place, &seconds(&poses.breaks(n, span.0, span.1)), fastest, span, allowance)
}

/// The labels of the bodies whose paths meet their cap in `scene` and are drawn coarser than
/// this module's bound. Cheap for an ordinary scene: a path whose starting pieces, halved
/// [`MAX_DEPTH`] times, still fit its allowance cannot meet it, and is not cut to find out.
#[must_use]
pub fn capped(scene: &SceneSpec) -> Vec<String> {
    allowance_and_capped(scene).1
}

/// Computes `(allowance, capped_labels)` in a single [`Poses::new`] pass over `scene`.
#[must_use]
pub fn allowance_and_capped(scene: &SceneSpec) -> (usize, Vec<String>) {
    let poses = Poses::new(scene);
    let allowance = allowance_with(scene, &poses);
    let mut labels = Vec::new();
    for (n, body) in scene.bodies.iter().enumerate().filter(|(n, _)| has_path_with(scene, &poses, *n)) {
        let Some((from, to)) = span(scene, &poses, n) else { continue };
        let stretches = 1.0 + poses.breaks(n, from, to).len() as f64;
        let fastest = poses.fastest(n).max(resolved_orbit_rate(&poses, n, body).unwrap_or(0.0));
        let seeds = (to - from) * fastest.max(0.0) * SEEDS_PER_PERIOD + stretches;
        if seeds * f64::from(1_u32 << MAX_DEPTH) <= allowance as f64 {
            continue;
        }
        if path_of_body(scene, &poses, n, (from, to), allowance).capped {
            labels.push(body.label.clone());
        }
    }
    (allowance, labels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    const G: f64 = 9.81;

    fn pts(points: &[[f64; 3]]) -> Vec<cav_sim::Point> {
        points.iter().map(|p| cav_sim::Point(*p)).collect()
    }

    fn circle(radius: f64, frequency: f64) -> Motion {
        Motion::Circular {
            centre: [1.0, -2.0, 3.0],
            u: [radius, 0.0, 0.0],
            v: [0.0, radius, 0.0],
            frequency,
            phase: 0.0,
        }
    }

    /// The largest distance of the true path from the chords of `path`, metres, by looking at
    /// 64 points of each piece.
    fn worst_sag(motion: &Motion, path: &Path) -> f64 {
        let mut worst: f64 = 0.0;
        for pair in path.knots.windows(2) {
            for k in 1..64 {
                let t = pair[0].t + (pair[1].t - pair[0].t) * f64::from(k) / 64.0;
                let p = Vec3::from_array(motion.position(t, G));
                worst = worst.max(off_chord(pair[0].at, pair[1].at, p));
            }
        }
        worst
    }

    #[test]
    fn every_kind_of_motion_is_drawn_within_the_bound_or_flagged() {
        // Each kind, quick enough that the old rule (96 pieces a timeline) was far off: the
        // path stays within the bound of this module's notes, measured at 64 points a piece
        // against the true path, or it says it met its cap.
        let motions = [
            Motion::Linear { centre: [0.0; 3], amplitude: [0.0, 0.0, 1.5], frequency: 7.0, phase: 30.0 },
            circle(0.4, 13.0),
            Motion::Pendulum { pivot: [0.0, 0.0, 4.0], length: 2.0, major: 0.8, minor: 0.3, azimuth: 20.0 },
            Motion::Sphere {
                centre: [0.0, 0.0, 3.0],
                radius: 1.5,
                tilt: 60.0,
                tilt_frequency: 0.7,
                spin_frequency: 0.11,
            },
            Motion::Modes {
                centre: [0.0; 3],
                amplitude: [0.6, 0.2, 0.0],
                modes: vec![
                    cav_sim::ModeSpec { frequency: 2.3, scale: 1.0, phase: 0.0 },
                    cav_sim::ModeSpec { frequency: 12.7, scale: 0.5, phase: 90.0 },
                ],
            },
            Motion::Pass { from: [-8.0, 3.0, 1.0], to: [8.0, 3.0, 1.0], start: 2.0, speed: 2.0 },
        ];
        // TASK-S6-10 (M6): every new primitive and combinator, in the same loop. Appended, so that
        // the indices used below stay.
        let swing = circle(1.5, 0.25);
        let square = [[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [8.0, 6.0, 0.0], [0.0, 6.0, 0.0]];
        let trees = vec![
            Motion::Path {
                points: pts(&square),
                curve: cav_sim::CurveKind::Polyline,
                corners: 1.5,
                speed: 3.0,
                ramp: 0.5,
                start: 1.0,
            },
            Motion::Path {
                points: pts(&square),
                curve: cav_sim::CurveKind::Polyline,
                corners: 0.0,
                speed: 3.0,
                ramp: 0.0,
                start: 1.0,
            },
            Motion::Path {
                points: pts(&[
                    [0.0, 0.0, 0.0],
                    [3.0, 2.0, 0.0],
                    [6.0, -1.0, 1.0],
                    [9.0, 3.0, 2.0],
                    [12.0, 0.0, 0.0],
                ]),
                curve: cav_sim::CurveKind::CatmullRom,
                corners: 0.0,
                speed: 2.0,
                ramp: 0.0,
                start: 0.5,
            },
            Motion::Path {
                points: pts(&[
                    [0.0, 0.0, 0.0],
                    [4.0, 0.0, 0.0],
                    [6.0, 4.0, 0.0],
                    [8.0, 4.0, 1.0],
                    [10.0, 4.0, 3.0],
                    [14.0, 2.0, 3.0],
                    [15.0, 0.0, 2.0],
                ]),
                curve: cav_sim::CurveKind::Bezier,
                corners: 0.0,
                speed: 2.0,
                ramp: 0.0,
                start: 0.0,
            },
            Motion::Waypoints {
                stops: vec![
                    cav_sim::Stop { at: [0.0; 3], dwell: 1.0 },
                    cav_sim::Stop { at: [6.0, 0.0, 0.0], dwell: 0.0 },
                    cav_sim::Stop { at: [6.0, 5.0, 0.0], dwell: 2.0 },
                    cav_sim::Stop { at: [0.0, 5.0, 0.0], dwell: 0.0 },
                ],
                speed: 1.5,
                corners: 1.0,
                start: 0.0,
            },
            Motion::Keys {
                keys: vec![
                    cav_sim::Key { t: 1.0, at: [0.0; 3] },
                    cav_sim::Key { t: 4.0, at: [4.0, 3.0, 0.0] },
                    cav_sim::Key { t: 9.0, at: [8.0, -2.0, 1.0] },
                ],
                between: cav_sim::Between::Cubic,
            },
            Motion::Keys {
                keys: vec![
                    cav_sim::Key { t: 1.0, at: [0.0; 3] },
                    cav_sim::Key { t: 4.0, at: [4.0, 3.0, 0.0] },
                    cav_sim::Key { t: 9.0, at: [8.0, -2.0, 1.0] },
                ],
                between: cav_sim::Between::Linear,
            },
            Motion::Sum(vec![
                Motion::Static { position: [2.0, 0.0, 0.0] },
                swing.clone(),
                Motion::Linear { centre: [0.0; 3], amplitude: [0.0, 0.0, 0.3], frequency: 1.5, phase: 0.0 },
            ]),
            Motion::Sequence(vec![
                cav_sim::Piece {
                    until: 4.0,
                    motion: Motion::Pass { from: [0.0; 3], to: [6.0, 0.0, 0.0], start: 1.0, speed: 2.0 },
                },
                cav_sim::Piece {
                    until: 9.0,
                    motion: Motion::Pass {
                        from: [6.0, 0.0, 0.0],
                        to: [6.0, 8.0, 0.0],
                        start: 5.0,
                        speed: 2.0,
                    },
                },
            ]),
            Motion::Repeat { period: 4.0, motion: Box::new(swing.clone()) },
            Motion::Warp {
                map: cav_sim::TimeMap::Eased { from: 2.0, until: 8.0, ease: cav_sim::Ease::Smoothstep },
                motion: Box::new(Motion::Pass {
                    from: [0.0; 3],
                    to: [6.0, 0.0, 0.0],
                    start: 3.0,
                    speed: 1.0,
                }),
            },
            Motion::Warp {
                map: cav_sim::TimeMap::Rate { rate: 3.0, offset: 0.0 },
                motion: Box::new(swing.clone()),
            },
            Motion::Reverse {
                about: 6.0,
                motion: Box::new(Motion::Pass {
                    from: [0.0; 3],
                    to: [6.0, 0.0, 0.0],
                    start: 2.0,
                    speed: 1.0,
                }),
            },
            Motion::Mirror { point: [0.0; 3], normal: [1.0, 1.0, 0.0], motion: Box::new(swing.clone()) },
            Motion::Scale { about: [0.0; 3], factor: -2.0, motion: Box::new(swing) },
        ];
        let motions: Vec<Motion> = motions.into_iter().chain(trees).collect();
        for motion in &motions {
            let path = path_of(motion, G, (0.0, 12.0), PATH_PIECES);
            assert!(
                path.pieces() >= 1 && path.pieces() <= PATH_PIECES,
                "{}: {}",
                motion.kind(),
                path.pieces()
            );
            assert!(!path.capped, "{}: {} pieces", motion.kind(), path.pieces());
            for knot in &path.knots {
                assert_eq!(knot.at, Vec3::from_array(motion.position(knot.t, G)), "a vertex off the path");
            }
            // The extent of the path, for a scale: no chord strays by more than 2 % of it (the
            // local radius is no larger than that for these curves) or a centimetre and a half.
            let extent = path
                .knots
                .iter()
                .flat_map(|a| path.knots.iter().map(move |b| (a.at - b.at).length()))
                .fold(0.0, f64::max);
            let sag = worst_sag(motion, &path);
            assert!(
                sag <= (0.02 * extent).max(1.5 * SAG_FLOOR),
                "{}: sag {sag} m of {extent} m",
                motion.kind()
            );
        }
        // The pass is one line: from where it sets off to where it stops, and nothing while it waits.
        let pass = path_of(&motions[5], G, (0.0, 12.0), PATH_PIECES);
        assert_eq!(pass.knots.iter().map(|k| k.t).collect::<Vec<_>>(), [2.0, 10.0]);
        // Control: a path that needs more pieces than it may have says so, and stays within them.
        let quick = path_of(&motions[4], G, (0.0, 12.0), 64);
        assert!(quick.capped && quick.pieces() <= 64, "{} pieces", quick.pieces());
        assert!(worst_sag(&motions[4], &quick) > 0.05, "control: capped, it is coarse");
        // A body in a frame is drawn through it, kinks of the frame's motion included: a train that
        // sets off at 2 s and stops at 12 s (kinks there), and a walker whose own pass runs 5 to 8.
        let mut scene = cav_sim::dev::void();
        scene.duration = 14.0;
        scene.bodies = vec![
            cav_sim::BodySpec::moving(
                "train",
                1.0,
                Motion::Pass { from: [0.0; 3], to: [100.0, 0.0, 0.0], start: 2.0, speed: 10.0 },
            ),
            cav_sim::BodySpec::moving(
                "walker",
                1.0,
                Motion::In {
                    frame: "train".into(),
                    motion: Box::new(Motion::Pass {
                        from: [0.0; 3],
                        to: [0.0, 3.0, 0.0],
                        start: 5.0,
                        speed: 1.0,
                    }),
                },
            ),
        ];
        assert_eq!(scene.validate(), Ok(()));
        assert!(has_path(&scene, 1));
        let drawn = path(&scene, 1, PATH_PIECES);
        assert!(!drawn.capped);
        let poses = scene.poses();
        for knot in &drawn.knots {
            assert_eq!(knot.at, poses.position(1, knot.t), "a vertex off the path");
        }
        for kink in [2.0, 5.0, 8.0, 12.0] {
            assert!(drawn.knots.iter().any(|k| k.t == kink), "no vertex at the kink at {kink} s");
        }
        // Control: a vertex at the kink is what cuts it. The sharp-cornered polyline in 8 pieces is
        // exact with its kinks listed, and coarse (flagged) with them left out.
        let sharp = &motions[motions.len() - 14];
        assert!(matches!(sharp, Motion::Path { corners, .. } if *corners == 0.0), "{}", sharp.kind());
        let placed = sharp.placed(G);
        let place = |t: f64| Vec3::from_array(placed(t));
        let listed =
            path_through(&place, &seconds(&sharp.breaks_within(0.0, 12.0)), sharp.fastest(G), (0.0, 12.0), 8);
        assert!(!listed.capped && worst_sag(sharp, &listed) <= SAG_FLOOR, "{} pieces", listed.pieces());
        let unlisted = path_through(&place, &[], 0.0, (0.0, 12.0), 8);
        assert!(
            worst_sag(sharp, &unlisted) > 5.0 * SAG_FLOOR,
            "control: the corner is cut: {} m",
            worst_sag(sharp, &unlisted)
        );
        // Control: a repeat that states half its period is refused, and drawn over its stated period it
        // is a half circle and the jump back across it (the diameter): not the circle it repeats.
        let ring = circle(1.5, 0.25);
        let liar = Motion::Repeat { period: 2.0, motion: Box::new(ring.clone()) };
        let honest = Motion::Repeat { period: 4.0, motion: Box::new(ring.clone()) };
        scene.bodies = vec![cav_sim::BodySpec::moving("liar", 1.0, liar.clone())];
        let why = scene.validate().unwrap_err().to_string();
        assert!(why.contains("seam"), "{why}");
        let length = |m: &Motion| {
            let p = path_of(m, G, (0.0, m.period(G).unwrap()), PATH_PIECES);
            p.knots.windows(2).map(|w| (w[1].at - w[0].at).length()).sum::<f64>()
        };
        // (Chords fall short of the arc by up to a centimetre of sag a piece: a few per cent.)
        assert!(
            (length(&honest) - TAU * 1.5).abs() < 0.2
                && (length(&liar) - (0.5 * TAU + 2.0) * 1.5).abs() < 0.2
        );
        // And a circle is closed: it ends where it began.
        let ring = path_of(&circle(0.4, 13.0), G, (0.0, 1.0 / 13.0), PATH_PIECES);
        assert!((ring.knots[0].at - ring.knots[ring.pieces()].at).length() < 1e-12);
        // (Sixteen chords: at this radius the centimetre is the larger allowance.)
        let round: f64 = ring.knots.windows(2).map(|w| (w[1].at - w[0].at).length()).sum();
        assert!(round < TAU * 0.4 && TAU * 0.4 - round < 0.02, "{round} m round");
    }

    /// TASK-S6-13: a stepped live body is drawn through one track, run once. Criterion (written
    /// before it was measured): the path of a body on a spring over 2,000 s at the default step
    /// (512,000 steps) is made in under 5 s, every knot is where the body's track puts it, and
    /// the path has more pieces than the one it would have as a straight flight (a spring
    /// bends it). Control: a fresh integration from the spawn for each knot (what drawing piece by
    /// piece without the track would cost; the first form of this control, `Motion::position`, was
    /// kept fast by the solo memo, so its premise was wrong and it is now the fresh track) costs at
    /// least ten times more a knot than the path did.
    #[test]
    fn a_stepped_live_body_is_drawn_through_its_track() {
        use cav_sim::live::{Law, Live, LiveState, Spring, SpringEnd};
        let live = Live {
            at: cav_core::time::Time::from_seconds(1.0),
            state: LiveState { velocity: [0.3, 0.0, 0.0], ..LiveState::at_rest([1.0, 0.0, 2.0]) },
            law: Law {
                gravity: false,
                springs: vec![Spring {
                    to: SpringEnd::Point { position: [0.0, 0.0, 2.0] },
                    stiffness: 2.0,
                    rest: 0.0,
                    damping: 0.01,
                }],
                ..Law::default()
            },
            step: 1.0 / 256.0,
        };
        let body = BodySpec::moving("spring", 1.0, Motion::Live(live.clone()));
        let mut scene = cav_sim::dev::void();
        scene.duration = 2000.0;
        scene.array.instrument.gravity = G;
        scene.bodies = vec![body];
        let start = std::time::Instant::now();
        let drawn = path(&scene, 0, 4096);
        let took = start.elapsed().as_secs_f64();
        assert!(took < 5.0, "the path took {took} s");
        assert!(drawn.pieces() > 8, "{} pieces", drawn.pieces());
        let tracks = cav_sim::live::Tracks::solo(&live, G, 1.0).unwrap();
        for knot in drawn.knots.iter().step_by(7) {
            let at = tracks.sample(0, cav_core::time::Time::from_seconds(knot.t)).unwrap().position;
            assert_eq!(
                at.to_array().map(f64::to_bits),
                knot.at.to_array().map(f64::to_bits),
                "t = {}",
                knot.t
            );
        }
        // Control: a fresh integration from the spawn for each of 20 knots at the end.
        let late: Vec<f64> = drawn.knots.iter().rev().take(20).map(|k| k.t).collect();
        let start = std::time::Instant::now();
        for t in &late {
            let fresh = cav_sim::live::Tracks::solo(&live, G, 1.0).unwrap();
            let _ = fresh.sample(0, cav_core::time::Time::from_seconds(*t));
        }
        let slow = start.elapsed().as_secs_f64() / late.len() as f64;
        let fast = took / drawn.knots.len() as f64;
        assert!(slow >= 10.0 * fast, "a fresh track a knot {slow:e} s against the path's {fast:e} s a knot");
        eprintln!("live path: {took:.3} s for {} knots; a fresh track a knot {slow:.3} s", drawn.knots.len());
    }

    #[test]
    fn a_material_weighed_live_body_draws_its_path_with_its_material_mass() {
        use cav_sim::live::{Law, Live, LiveState, Spring, SpringEnd};
        use cav_sim::shape::{ShapeKind, ShapeSpec};
        let rho = cav_sim::materials::find(&[], "steel").unwrap().density;
        let mut shape = ShapeSpec::new(ShapeKind::Cuboid { size: [0.4; 3] }, 0.1, 2);
        shape.material = Some("steel".into());
        let m_steel = shape.tree(0.0, &[]).unwrap().body().mass;
        assert!((m_steel - rho * 0.4 * 0.4 * 0.4).abs() <= 1e-12 * m_steel);
        let live = Live {
            at: cav_core::time::Time::ZERO,
            state: LiveState { velocity: [0.4, 0.0, 0.0], ..LiveState::at_rest([1.0, 0.0, 2.0]) },
            law: Law {
                gravity: false,
                springs: vec![Spring {
                    to: SpringEnd::Point { position: [0.0, 0.0, 2.0] },
                    stiffness: m_steel * 4.0,
                    rest: 0.0,
                    damping: 0.0,
                }],
                ..Law::default()
            },
            step: 1.0 / 64.0,
        };
        let scene_for = |body: BodySpec| {
            let mut s = cav_sim::dev::void();
            s.duration = 10.0;
            s.array.instrument.gravity = G;
            s.bodies = vec![body];
            s
        };
        let twin = BodySpec::moving("twin", m_steel, Motion::Live(live.clone()));
        let expected = path(&scene_for(twin), 0, 4096);
        assert!(expected.pieces() > 8);
        for placeholder in [0.0, 1.0] {
            let steel = BodySpec::shaped("steel", placeholder, shape.clone(), Motion::Live(live.clone()));
            let got = path(&scene_for(steel), 0, 4096);
            assert_eq!(got, expected, "placeholder {placeholder} draws as m_steel");
        }
        // Control: drawing with the placeholder mass 1.0 gives a different path.
        let wrong = BodySpec::moving("wrong", 1.0, Motion::Live(live));
        assert_ne!(path(&scene_for(wrong), 0, 4096), expected);
    }

    #[test]
    fn offset_wind_spin_rotor_draws_circular_orbit_when_scene_wind_is_present() {
        use cav_sim::Orientation;
        use cav_sim::rig::sway::{SwayWindProfile, SwayWindSpec};

        let mut s = cav_sim::dev::void();
        s.duration = 20.0;
        let mut rotor = BodySpec::moving("wind-rotor", 1.0, Motion::Static { position: [0.0, 0.0, 10.0] });
        rotor.orientation = Some(Orientation::WindSpin {
            axis: [1.0, 0.0, 0.0],
            radius: 4.0,
            tip_speed_ratio: 5.0,
            wind_speed: None,
            phase: 0.0,
            pivot: [0.0, 0.5, 0.0],
        });
        s.bodies = vec![rotor];

        // With calm/absent scene wind, an offset WindSpin rotor stays at rest (no orbit path).
        assert!(!has_path(&s, 0));

        // With 8 m/s wind, Posess resolves wind_speed = 8 m/s -> nonzero orbit rate and closed circle path.
        s.wind = Some(SwayWindSpec {
            direction: [1.0, 0.0],
            u_star: 0.0,
            profile: SwayWindProfile::PowerLaw { reference_speed: 8.0, exponent: 0.0, displacement: 0.0 },
            ..SwayWindSpec::default()
        });
        assert!(has_path(&s, 0));
        let p = path(&s, 0, 4096);
        assert!(p.pieces() > 8, "expected curved circular orbit, got {} pieces", p.pieces());
    }
}
