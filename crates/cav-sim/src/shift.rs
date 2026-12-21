//! A scene moved as a whole: every position of it shifted by one offset (S25, TASK-S24-03).
//!
//! The same scene a long way from the origin is how the engine's far-from-the-origin behaviour is
//! checked (`precision-far`, K2 of `docs/slices/S25.md`): the towers, the bodies' paths, the room
//! and the world's origin and pieces move together, and the world's hills keep their shape (the
//! terrain's `frame` is the world's origin, so its sines are of an offset). Nothing else about the
//! scene changes.

use crate::{SceneSpec, world::PieceKind};

impl SceneSpec {
    /// This scene with every position shifted by `by` (`[x, y, z]` metres, the world's frame):
    /// the towers, the bodies' motions, the room's corner, the world's origin and its pieces
    /// (a box's centre, a terrain's corners).
    ///
    /// A shift is exact when the numbers shifted are dyadic and the sums stay within 53 bits (a
    /// whole number of metres such as 2²⁴ moves a scene on a power-of-two pitch without rounding).
    /// Fields that cannot move are refused: a layered planet's base is centred on the origin, and
    /// a floor or a plane base only has a height, so a vertical shift moves them and a horizontal
    /// one leaves them where they are (they extend to the horizon). A `Live` or tabulated body
    /// moves as [`crate::Motion::shifted`] moves it.
    ///
    /// # Errors
    /// A scene with a layered planet base and a horizontal shift.
    pub fn shifted(&self, by: [f64; 3]) -> Result<Self, String> {
        let mut out = self.clone();
        for tower in &mut out.array.towers {
            for k in 0..3 {
                tower.position[k] += by[k];
            }
        }
        for body in &mut out.bodies {
            body.motion = body.motion.shifted(by);
        }
        for emitter in &mut out.emitters {
            if let crate::EmitterPlacement::World { position } = &mut emitter.placement {
                for k in 0..3 {
                    position[k] += by[k];
                }
            }
        }
        if let Some(room) = &mut out.room {
            for k in 0..3 {
                room.origin[k] += by[k];
            }
        }
        if let Some(floor) = &mut out.floor {
            floor.height += by[2];
        }
        if let Some(wind) = &mut out.wind {
            wind.ground_z += by[2];
        }
        if let Some(world) = &mut out.world {
            for k in 0..3 {
                world.origin[k] += by[k];
            }
            // The hills move with the world, so that the same world has the same hills.
            world.hills_frame[0] += by[0];
            world.hills_frame[1] += by[1];
            for piece in &mut world.pieces {
                match &mut piece.kind {
                    PieceKind::Box { centre, .. } => {
                        for k in 0..3 {
                            centre[k] += by[k];
                        }
                    }
                    PieceKind::Terrain { lo, hi, bottom, level, .. } => {
                        for k in 0..2 {
                            lo[k] += by[k];
                            hi[k] += by[k];
                        }
                        *bottom += by[2];
                        *level += by[2];
                    }
                }
            }
            match &mut world.base {
                crate::world::BaseSpec::Patch => {}
                crate::world::BaseSpec::Plane { surface, .. } => *surface += by[2],
                crate::world::BaseSpec::Sphere { .. } if by[0] != 0.0 || by[1] != 0.0 || by[2] != 0.0 => {
                    return Err("a layered planet is centred on the origin and cannot be shifted".into());
                }
                crate::world::BaseSpec::Sphere { .. } => {}
            }
        }
        Ok(out)
    }
}
