//! What the cut flights share: which pixels of a picture of a cut-down world look at the world and
//! which look past its edge (TASK-S25-63).
//!
//! A cut-down world ends at its square's edge, so a flight that frames the edge sees background there
//! that is not a hole. The rule is per pixel, from the camera's rays, never from the picture's shape:
//! a pixel is *over the world* when the rays through all four of its corners go down and meet the
//! plane of the world's lowest ground surface inside the world's rectangle. Such a ray is below the
//! surface where it meets that plane (the ground is at or above it) and began above it (the camera
//! is), so it crossed the ground inside the rectangle, and background there is a hole. Any other
//! pixel is the world's outer edge or sky and is no hole.

#![allow(dead_code)]

use cav_render::Camera;
use cav_sim::world::PieceKind;
use cav_sim::{SceneSpec, ViewSpec};

/// The world's ground: a rectangle and the height of its lowest surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ground {
    /// South-west corner, `[x, y]` metres, the world's frame.
    pub lo: [f64; 2],
    /// North-east corner, `[x, y]` metres.
    pub hi: [f64; 2],
    /// Height of the lowest the surface gets, metres up (`level − relief`).
    pub z: f64,
}

impl Ground {
    /// The first terrain piece of `spec`'s world, or `None` if it has none.
    pub fn of(spec: &SceneSpec) -> Option<Self> {
        spec.world.as_ref()?.pieces.iter().find_map(|p| match p.kind {
            PieceKind::Terrain { lo, hi, level, relief, .. } => Some(Self { lo, hi, z: level - relief }),
            PieceKind::Box { .. } => None,
        })
    }

    fn holds(&self, at: [f64; 2]) -> bool {
        (0..2).all(|k| (self.lo[k]..=self.hi[k]).contains(&at[k]))
    }
}

/// Where a picture's corner points' rays go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reach {
    /// The ray does not go down to the ground plane.
    Skyward,
    /// It meets the plane outside the world's rectangle.
    Past,
    /// It meets the plane inside the rectangle.
    Over,
}

/// The reach of the ray through each of the `(width + 1) × (height + 1)` pixel corners of a picture
/// of `size` (row by row from the top-left corner), the camera made once.
fn corner_reaches(view: &ViewSpec, size: [u32; 2], ground: &Ground) -> Vec<Reach> {
    let [w, h] = size;
    let aspect = f64::from(w) / f64::from(h);
    let camera = Camera::new(view, aspect);
    let slope = camera.half_height / view.distance;
    let eye = camera.origin + camera.eye;
    (0..=h)
        .flat_map(|y| (0..=w).map(move |x| (x, y)))
        .map(|(x, y)| {
            let (nx, ny) = (2.0 * f64::from(x) / f64::from(w) - 1.0, 1.0 - 2.0 * f64::from(y) / f64::from(h));
            let dir = camera.forward + camera.right * (nx * slope * aspect) + camera.up * (ny * slope);
            if dir.z >= 0.0 || eye.z <= ground.z {
                return Reach::Skyward;
            }
            let t = (ground.z - eye.z) / dir.z;
            if ground.holds([eye.x + t * dir.x, eye.y + t * dir.y]) { Reach::Over } else { Reach::Past }
        })
        .collect()
}

/// The reaches of pixel `(x, y)`'s four corners.
fn pixel_corners(reaches: &[Reach], w: u32, x: u32, y: u32) -> [Reach; 4] {
    let at = |cx: u32, cy: u32| reaches[(cy * (w + 1) + cx) as usize];
    [at(x, y), at(x + 1, y), at(x, y + 1), at(x + 1, y + 1)]
}

/// For each pixel of a picture of `size` whether it is over the world (see the module's rule).
pub fn over_the_world(view: &ViewSpec, size: [u32; 2], ground: &Ground) -> Vec<bool> {
    let [w, h] = size;
    let reaches = corner_reaches(view, size, ground);
    (0..w * h).map(|i| pixel_corners(&reaches, w, i % w, i / w).iter().all(|r| *r == Reach::Over)).collect()
}

/// The holes of `mask` that are over the world.
pub fn holes_over_the_world(mask: &[bool], view: &ViewSpec, size: [u32; 2], ground: &Ground) -> Vec<bool> {
    let over = over_the_world(view, size, ground);
    mask.iter().zip(&over).map(|(m, o)| *m && *o).collect()
}

/// Why the hole rule dropped the masked pixels that are not over the world: `(pixels whose rays
/// do not all go down to the ground plane, pixels whose rays go down but not all inside the
/// rectangle)`.
pub fn dropped_by(mask: &[bool], view: &ViewSpec, size: [u32; 2], ground: &Ground) -> (usize, usize) {
    let w = size[0];
    let reaches = corner_reaches(view, size, ground);
    let (mut skyward, mut past) = (0, 0);
    for (i, _) in mask.iter().enumerate().filter(|(_, m)| **m) {
        let corners = pixel_corners(&reaches, w, i as u32 % w, i as u32 / w);
        if corners.contains(&Reach::Skyward) {
            skyward += 1;
        } else if corners.contains(&Reach::Past) {
            past += 1;
        }
    }
    (skyward, past)
}

/// Where the ray through picture point `(px, py)` (pixels from the top-left corner of a picture of
/// `size`) meets the plane `z = ground.z`, `[x, y]` metres, or `None` if it does not go down to it.
/// One ray at a time: for a few rays only (a picture's pixels go through [`over_the_world`]).
pub fn ground_hit(view: &ViewSpec, size: [u32; 2], ground: &Ground, px: f64, py: f64) -> Option<[f64; 2]> {
    let aspect = f64::from(size[0]) / f64::from(size[1]);
    let camera = Camera::new(view, aspect);
    let slope = camera.half_height / view.distance;
    let (nx, ny) = (2.0 * px / f64::from(size[0]) - 1.0, 1.0 - 2.0 * py / f64::from(size[1]));
    let dir = camera.forward + camera.right * (nx * slope * aspect) + camera.up * (ny * slope);
    let eye = camera.origin + camera.eye;
    if dir.z >= 0.0 || eye.z <= ground.z {
        return None;
    }
    let t = (ground.z - eye.z) / dir.z;
    Some([eye.x + t * dir.x, eye.y + t * dir.y])
}
