"""TASK-S25-27 candidate (d): the seams' fade measured from a centre eased toward each finer
ring's snapped middle. Applies to the main checkout."""


def ed(p, pairs):
    s = open(p, encoding='utf-8').read()
    for o, n in pairs:
        assert s.count(o) == 1, (p, o[:70], s.count(o))
        s = s.replace(o, n)
    open(p, 'w', encoding='utf-8', newline='\n').write(s)


ed('crates/cav-render/src/world.rs', [
    ("    pub seams_on_the_snapped_edge: bool,\n",
     """    pub seams_on_the_snapped_edge: bool,
    /// Where the seams' fade is measured from (TASK-S25-27, the owner's ruling of 2 Dec 2026): 0,
    /// the camera's continuous place (S5 to TASK-S25-26); 1, each finer ring's snapped middle,
    /// jumping when the ring snaps (option (a) of `docs/slices/S25.md` §7.18); k > 1, a centre
    /// eased toward that middle by 1/k of what is left each frame, held within
    /// `SEAM_EASE_REACH` finer bricks of it across (option (d)). Its height is the camera's.
    /// The default is [`SEAM_EASE_FRAMES`].
    pub seam_ease_frames: u32,
    /// The eased fade centres by level k from 1 (the world's frame, metres): see
    /// [`WorldGpu::seam_ease_frames`].
    eased: [Option<cav_core::Vec3>; 12],
"""),
    ("                seams_on_the_snapped_edge: self.seams_on_the_snapped_edge,\n",
     "                seams_on_the_snapped_edge: self.seams_on_the_snapped_edge,\n                seam_ease_frames: self.seam_ease_frames,\n"),
    ("""        let centre_at = lod_centre(view);
""", """        let centre_at = lod_centre(view);
        // The seams' fade centre of each level k (TASK-S25-27): measured across from the camera's
        // continuous place, or from a centre eased toward the finer ring's snapped middle.
        let mut fade_centres = [centre_at; 12];
        if blend && self.seam_ease_frames > 0 {
            for k in 1..12usize {
                let Some(finer) = levels.get(k - 1) else {
                    self.eased[k] = None;
                    continue;
                };
                let side = grid.brick_side(finer.level);
                let mid = |a: usize| 0.5 * (finer.lo[a] + finer.hi[a]) as f64 * side;
                let target = grid.origin + cav_core::Vec3::new(mid(0), mid(1), mid(2));
                let now = match self.eased[k] {
                    Some(e) if !self.retired_held => {
                        let reach = cav_sim::world::clipmap::SEAM_EASE_REACH * side;
                        let step = |e: f64, t: f64| {
                            (e + (t - e) / f64::from(self.seam_ease_frames)).clamp(t - reach, t + reach)
                        };
                        cav_core::Vec3::new(step(e.x, target.x), step(e.y, target.y), target.z)
                    }
                    Some(e) => e,
                    None => target,
                };
                self.eased[k] = Some(now);
                fade_centres[k] = cav_core::Vec3::new(now.x, now.y, centre_at.z);
            }
        }
"""),
    ("                        && l.reaches_band(&grid, key, centre_at, frame.ring))",
     "                        && l.reaches_band(&grid, key, fade_centres[usize::from(level).min(11)], frame.ring))"),
    ("""        let mode = match (blend, self.seams_on_the_snapped_edge) {
            (false, _) => 0.0,
            (true, false) => 1.0,
            (true, true) => 2.0,
        };""", """        let mode = match (blend, self.seams_on_the_snapped_edge, self.seam_ease_frames > 0) {
            (false, _, _) => 0.0,
            (true, true, _) => 2.0,
            (true, false, false) => 1.0,
            (true, false, true) => 3.0,
        };
        let mut eased = [[0f32; 4]; 12];
        for (k, e) in eased.iter_mut().enumerate() {
            let at = fade_centres[k] - origin;
            *e = [at.x as f32, at.y as f32, at.z as f32, 0.0];
        }"""),
    ("""    /// x: how many chunk draws this frame (the quad buffer's draw list).
    draws: [u32; 4],
}""", """    /// x: how many chunk draws this frame (the quad buffer's draw list).
    draws: [u32; 4],
    /// For each level k from 1, the seams' fade centre in mode 3 relative to the target (xyz,
    /// metres; `WorldGpu::seam_ease_frames`).
    eased: [[f32; 4]; 12],
}"""),
    ("""    /// seams' mode (0 cut, 1 dithered, 2 the control's band on the snapped edge).""",
     """    /// seams' mode (0 cut, 1 dithered, 2 the control's band on the snapped edge, 3 dithered from
    /// the eased centres, `eased`)."""),
])

ed('crates/cav-render/src/world_render.wgsl', [
    ("""    draws: vec4<u32>,
};""", """    draws: vec4<u32>,
    // For level k from 1: the seams' fade centre in mode 3 (`WorldGpu::seam_ease_frames`, xyz).
    eased: array<vec4<f32>, 12>,
};"""),
    ("""        if w.seams.w > 1.5 {
            centre = w.rings[min(level, 11u)].xyz;
            start = w.band.z - w.band.y;
        }""", """        if w.seams.w > 2.5 {
            centre = w.eased[min(level, 11u)].xyz;
        } else if w.seams.w > 1.5 {
            centre = w.rings[min(level, 11u)].xyz;
            start = w.band.z - w.band.y;
        }"""),
])

ed('crates/cav-sim/src/world/clipmap.rs', [
    ("pub const SEAM_SNAP: f64 = 3.0;\n", """pub const SEAM_SNAP: f64 = 3.0;

/// How far an eased seam centre may lag its finer ring's snapped middle, in the finer level's
/// bricks on each axis across (TASK-S25-27): within [`SEAM_SNAP`], so that the band stays inside
/// the finer level's snapped box (the camera's own place is within two bricks of it).
pub const SEAM_EASE_REACH: f64 = 2.0;
"""),
])
print('ok')
