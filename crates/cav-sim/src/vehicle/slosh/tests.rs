//! TASK-S6-27's L3: a tanker's slosh against the live body that integrates it
//! (`docs/research/vehicles.md` §4.5 and §7).
//!
//! Pass criteria, written before any number was measured:
//! * **L3** `tanker_slosh_period`: for a cylindrical tank (radius 1.2 m, 10 t of water) at four
//!   depths (h/R = 0.25, 0.5, 1, 2), the period of the live body released 5 cm from the tank's
//!   centre (upward zero crossings of its x, averaged over six periods, sampled every 1/16 s with
//!   linear interpolation) is within **3 %** of the note's pendulum, `2π √(l/g)` with `l = (R/1.84)
//!   coth(1.84 h/R)`. Controls: a spring 10 % too stiff (ω off by 4.9 %) is outside 3 % at every
//!   depth; a tank whose liquid is fixed to it (no slosh body, no spring) has no period at all (the
//!   measurement returns `None`, which fails).
//! * **The formulas themselves** against hand limits that do not use the module's `tanh`: a deep
//!   tank has `l → R/1.84` and the sloshing mass `→ m_F R/(2.2 h)`; a shallow tank has
//!   `l → R²/(1.84² h)`; a rectangular tank deep has `ω² → π g/L` and shallow `ω² → π² g h / L²`
//!   (the shallow-water wave of wavelength 2L), each within 1e-3 relative at depth ratios of 6 and
//!   0.01. The sloshing and the rigid mass sum to the liquid's to 1e-15.

use super::*;
use crate::vehicle::attitude::STANDARD_GRAVITY as G;

/// The period of `live`'s x about `anchor_x`, seconds: the mean spacing of the upward zero
/// crossings over `horizon` seconds, or `None` if it crosses fewer than three times.
fn measured_period(live: &Live, mass: f64, anchor_x: f64, horizon: f64) -> Option<f64> {
    let dt = 1.0 / 16.0;
    let mut previous = live.solo(Time::ZERO, 0.0, mass).position.x - anchor_x;
    let mut crossings = Vec::new();
    let mut k = 1;
    while f64::from(k) * dt <= horizon {
        let t = f64::from(k) * dt;
        let x = live.solo(Time::from_seconds(t), 0.0, mass).position.x - anchor_x;
        if previous < 0.0 && x >= 0.0 {
            // Linear interpolation of the crossing.
            crossings.push(t - dt * x / (x - previous));
        }
        previous = x;
        k += 1;
    }
    if crossings.len() < 3 {
        return None;
    }
    Some((crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64)
}

#[test]
fn tanker_slosh_period() {
    let (radius, water) = (1.2, 10_000.0);
    for ratio in [0.25, 0.5, 1.0, 2.0] {
        let slosh = Slosh::cylindrical(radius, ratio * radius, water, G).expect("a tank");
        let period = slosh.period();
        let horizon = 6.0 * period;
        let anchor = [3.0, 0.0, 2.0];
        let live = slosh.live(Time::ZERO, anchor, 0.05);
        // Start from the displacement, upward-crossing counted after the first quarter period.
        let measured = measured_period(&live, slosh.mass, anchor[0], horizon).expect("it oscillates");
        let miss = (measured - period).abs() / period;
        assert!(
            miss <= 0.03,
            "h/R = {ratio}: the live body's period {measured} s against the pendulum's {period} s ({miss})"
        );
        // Control 1: a spring 10 % too stiff has a period outside 3 %.
        let mut stiff = live.clone();
        stiff.law.springs[0].stiffness *= 1.10;
        let stiff_period = measured_period(&stiff, slosh.mass, anchor[0], horizon).expect("it oscillates");
        assert!(
            (stiff_period - period).abs() / period > 0.03,
            "h/R = {ratio}: control: a 10 % stiffer spring ({stiff_period} s) must be seen against {period} s"
        );
        // Control 2: a liquid fixed to the tank does not oscillate: no spring, no period.
        let mut fixed = live.clone();
        fixed.law.springs.clear();
        assert_eq!(measured_period(&fixed, slosh.mass, anchor[0], horizon), None, "no slosh body, no period");
        // The two masses are the liquid's.
        assert!(
            (slosh.mass + slosh.rigid - water).abs() <= 1e-15 * water,
            "h/R = {ratio}: the masses add up"
        );
        // The spring is what the pendulum says: k = m g / l.
        assert!((slosh.stiffness() - slosh.mass * G / slosh.length).abs() <= 1e-9 * slosh.stiffness());
    }
}

#[test]
fn the_pendulum_has_the_notes_limits() {
    let r = 1.0;
    // Deep: l = R / 1.84, m = m_F R / (2.2 h).
    let deep = Slosh::cylindrical(r, 6.0 * r, 1000.0, G).expect("tank");
    assert!((deep.length - r / 1.84).abs() <= 1e-3 * deep.length, "deep length {}", deep.length);
    let want = 1000.0 * r / (2.2 * 6.0 * r);
    assert!((deep.mass - want).abs() <= 1e-3 * want, "deep mass {} against {want}", deep.mass);
    // Shallow: coth(x) → 1/x, l = R² / (1.84² h).
    let shallow = Slosh::cylindrical(r, 0.01 * r, 1000.0, G).expect("tank");
    let want = r * r / (1.84 * 1.84 * 0.01 * r);
    assert!((shallow.length - want).abs() <= 1e-3 * want, "shallow length {} against {want}", shallow.length);
    // A rectangular tank: deep ω² = π g / L, shallow ω² = π² g h / L².
    let l = 2.0;
    let pi = std::f64::consts::PI;
    let deep = rectangular_omega(l, 6.0 * l, G).expect("tank");
    assert!((deep * deep - pi * G / l).abs() <= 1e-3 * (pi * G / l));
    let shallow = rectangular_omega(l, 0.01 * l, G).expect("tank");
    let want = pi * pi * G * 0.01 * l / (l * l);
    assert!((shallow * shallow - want).abs() <= 1e-3 * want);
}

#[test]
fn a_tank_that_is_not_one_is_refused() {
    for (r, h, m, g) in
        [(0.0, 1.0, 1.0, G), (1.0, -1.0, 1.0, G), (1.0, 1.0, f64::NAN, G), (1.0, 1.0, 1.0, 0.0)]
    {
        assert!(Slosh::cylindrical(r, h, m, g).is_err(), "{r} {h} {m} {g}");
    }
    assert!(rectangular_omega(0.0, 1.0, G).is_err());
}
