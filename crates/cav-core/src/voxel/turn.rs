//! Mass moments turned (TASK-S6-09; `docs/slices/S6.md` §2, `docs/research/rigid-bodies.md` §5).
//!
//! A body that is turned by `R` has the moments of its body-frame tree turned as tensors: the
//! centre of mass as a vector, the second moments as `R S Rᵀ`, the third as the rank-3 form
//! `T'_abc = Σ R_ai R_bj R_ck T_ijk`. The mass is not touched, so it is the same bits. This is
//! what a far summary of a turned body needs, once per pose, with no re-voxelising.
//!
//! Frames: the input is in the body's frame, the output in the frame the body is turned into (the
//! world's axes, about the body's origin); metres, kilograms.

use crate::maths::Quat;

use super::summary::{FIFTH, FOURTH, Summary, fifth_slot, fourth_slot};
use super::tree::{Moments, THIRD, second_index, third_index};

/// The second moments `S` (order xx, yy, zz, xy, xz, yz) turned: `R S Rᵀ`.
#[must_use]
pub fn turn_second(second: &[f64; 6], turn: Quat) -> [f64; 6] {
    let r = turn.to_matrix();
    let mut out = [0.0; 6];
    for (slot, (a, b)) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
        let mut sum = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                sum += r[a][i] * r[b][j] * second[second_index(i, j)];
            }
        }
        out[slot] = sum;
    }
    out
}

/// The third moments `T` (order xxx, yyy, zzz, xxy, xxz, xyy, yyz, xzz, yzz, xyz) turned:
/// `T'_abc = Σ R_ai R_bj R_ck T_ijk`.
#[must_use]
pub fn turn_third(third: &[f64; 10], turn: Quat) -> [f64; 10] {
    let r = turn.to_matrix();
    let mut out = [0.0; 10];
    for (slot, (a, b, c)) in THIRD.into_iter().enumerate() {
        let mut sum = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    sum += r[a][i] * r[b][j] * r[c][k] * third[third_index(i, j, k)];
                }
            }
        }
        out[slot] = sum;
    }
    out
}

/// The fourth moments (in [`FOURTH`]'s order) turned: `H'_abcd = Σ R_ai R_bj R_ck R_dl H_ijkl`.
#[must_use]
pub fn turn_fourth(fourth: &[f64; 15], turn: Quat) -> [f64; 15] {
    let r = turn.to_matrix();
    let full = |i: usize, j: usize, k: usize, l: usize| fourth[fourth_slot(i, j, k, l)];
    let mut out = [0.0; 15];
    for (slot, (a, b, c, d)) in FOURTH.into_iter().enumerate() {
        let mut sum = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    for l in 0..3 {
                        sum += r[a][i] * r[b][j] * r[c][k] * r[d][l] * full(i, j, k, l);
                    }
                }
            }
        }
        out[slot] = sum;
    }
    out
}

/// The fifth moments (in [`FIFTH`]'s order) turned: `F'_abcde = Σ R_ai R_bj R_ck R_dl R_em F_ijklm`.
#[must_use]
pub fn turn_fifth(fifth: &[f64; 21], turn: Quat) -> [f64; 21] {
    let r = turn.to_matrix();
    let mut out = [0.0; 21];
    for (slot, x) in FIFTH.into_iter().enumerate() {
        let mut sum = 0.0;
        // Every ordered `[i, j, k, l, m]`, counted through `3^5`.
        for n in 0..243 {
            let y = [n / 81, n / 27 % 3, n / 9 % 3, n / 3 % 3, n % 3];
            let weight = r[x[0]][y[0]] * r[x[1]][y[1]] * r[x[2]][y[2]] * r[x[3]][y[3]] * r[x[4]][y[4]];
            sum += weight * fifth[fifth_slot(y)];
        }
        out[slot] = sum;
    }
    out
}

impl Moments {
    /// These moments of a body turned by `turn` about its origin: the centre of mass rotated, the
    /// second and third moments turned as tensors, the mass the same bits. A turn of
    /// [`Quat::IDENTITY`] returns them unchanged.
    #[must_use]
    pub fn turned(&self, turn: Quat) -> Self {
        if turn.is_identity() {
            return *self;
        }
        Self {
            mass: self.mass,
            centre: turn.rotate(self.centre),
            second: turn_second(&self.second, turn),
            third: turn_third(&self.third, turn),
        }
    }
}

impl Summary {
    /// This summary of a body turned by `turn` about its origin: the expansion centre rotated, the
    /// raw first to fifth moments turned as tensors; the mass, the absolute moments and
    /// the reach (distances from the centre, which a turn does not change) the same.
    #[must_use]
    pub fn turned(&self, turn: Quat) -> Self {
        if turn.is_identity() {
            return *self;
        }
        let first = turn.rotate(crate::Vec3::from_array(self.first)).to_array();
        Self {
            centre: turn.rotate(self.centre),
            first,
            second: turn_second(&self.second, turn),
            third: turn_third(&self.third, turn),
            fourth: turn_fourth(&self.fourth, turn),
            fifth: turn_fifth(&self.fifth, turn),
            ..*self
        }
    }
}
