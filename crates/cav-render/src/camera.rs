//! From a [`ViewSpec`] to matrices, and the layout of panes in a figure.
//!
//! The camera works in a local frame whose origin is the view's target (REBUILD §3.4): the matrix
//! it hands the GPU takes offsets from that origin, never world positions, so a scene 10 km from
//! the world origin is drawn with the same `f32` numbers as one at it.

use cav_core::{Mat4, Vec3};
use cav_sim::{FOV_Y_DEGREES, FRAMING_ASPECT, Projection, SceneSpec, ViewSpec};

/// Altitude-to-near-plane ratio used when an adapter lacks `DEPTH32FLOAT_STENCIL8` and falls back
/// to 24-bit fixed-point `Depth24PlusStencil8` (`docs/research/world-lod-and-town.md` §4.1): keeps
/// `near / z >= 1e-4 >> 2^-24` at the planetary horizon so distant terrain never underflows fixed
/// `unorm24` depth to `0` (sky).
pub const DEPTH24_ALTITUDE_NEAR_SCALE: f64 = 1.0e-4;

/// Cancellation-free radial altitude of `eye_world` (metres, world frame) above a sphere of
/// `radius` metres centred at `(0, 0, −radius)` (`BaseSpec::Sphere`, whose north pole touches the
/// world origin; clamped to `>= 0`).
#[must_use]
pub fn planet_altitude(radius: f64, eye_world: Vec3) -> f64 {
    if radius <= 0.0 {
        return 0.0;
    }
    let r_xy2 = eye_world.x * eye_world.x + eye_world.y * eye_world.y;
    let z = eye_world.z;
    let denom = (r_xy2 + (z + radius) * (z + radius)).sqrt() + radius;
    if denom <= 0.0 {
        return 0.0;
    }
    ((r_xy2 + z * (2.0 * radius + z)) / denom).max(0.0)
}

/// Camera altitude (metres, `>= 0`) above the world's planetary sphere or infinite plane base for
/// `Depth24PlusStencil8` adaptive-`near` scaling (`0.0` on finite `Patch` or baseless scenes so
/// local-frame invariance far from the world origin is preserved).
#[must_use]
pub fn scene_camera_altitude(scene: &SceneSpec, eye_world: Vec3) -> f64 {
    match scene.world.as_ref().map(|w| &w.base) {
        Some(cav_sim::world::BaseSpec::Sphere { radius, .. }) => planet_altitude(*radius, eye_world),
        Some(cav_sim::world::BaseSpec::Plane { surface, .. }) => (eye_world.z - surface).max(0.0),
        _ => 0.0,
    }
}

/// Near-plane distance (metres) on 24-bit fixed-point `Depth24PlusStencil8` targets given the
/// standard `base_near` and camera `altitude` above the planet/plane surface.
#[must_use]
pub fn adaptive_near_depth24(base_near: f64, altitude: f64) -> f64 {
    base_near.max(altitude * DEPTH24_ALTITUDE_NEAR_SCALE)
}

/// A camera for one view at one aspect ratio.
#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    /// The local frame's origin in the world: the view's target, metres, in the world's frame
    /// (x east, y north, z up). The local frame has the world's axes and this origin.
    pub origin: Vec3,
    /// From the target to the camera, metres, in the local frame (so the camera's world position
    /// is `origin + eye`).
    pub eye: Vec3,
    /// Unit vector the camera looks along, in the world's axes.
    pub forward: Vec3,
    /// Unit vector to the right of the picture, in the world's axes.
    pub right: Vec3,
    /// Unit vector up the picture, in the world's axes.
    pub up: Vec3,
    /// Local offsets (metres from `origin`) → wgpu's Reversed-Z `[0, 1]` clip space (`1` at
    /// `near`, `0` at infinity / `far`). Not for world positions: take `origin` off first, in
    /// `f64`.
    pub view_proj: Mat4,
    /// Distance from the camera to the near plane, metres (`-far` for the orthographic slab).
    pub near: f64,
    /// Slab reach, metres (`max(5000, 100 · distance)`): the orthographic slab half-depth and the
    /// ground grid's fade bound (`perspective` has an infinite far plane at depth `0`).
    pub far: f64,
    /// Half the height of the picture at the target's depth, metres.
    pub half_height: f64,
}

impl Camera {
    /// The camera of `view` for a picture `aspect` times as wide as it is high, on a 32-bit float
    /// depth target.
    #[must_use]
    pub fn new(view: &ViewSpec, aspect: f64) -> Self {
        Self::with_depth24_altitude(view, aspect, None)
    }

    /// The camera of `view` for `scene`: identical to [`Self::new`] when `float_depth` is true
    /// (`Depth32Float` / `Depth32FloatStencil8`), and scaling `near` with planetary/plane camera
    /// altitude when `float_depth` is false (`Depth24PlusStencil8` fallback; `TASK-S25-47`,
    /// `WL-R1`).
    #[must_use]
    pub fn for_scene(view: &ViewSpec, aspect: f64, scene: &SceneSpec, float_depth: bool) -> Self {
        let altitude = (!float_depth).then(|| {
            let to_eye = Vec3::from_array(view.basis().0);
            let eye_world = Vec3::from_array(view.target) + to_eye * view.distance;
            scene_camera_altitude(scene, eye_world)
        });
        Self::with_depth24_altitude(view, aspect, altitude)
    }

    /// [`Self::new`] with optional `Depth24PlusStencil8` planetary/plane `altitude` (metres).
    #[must_use]
    pub fn with_depth24_altitude(view: &ViewSpec, aspect: f64, altitude: Option<f64>) -> Self {
        // The basis comes from the angles, not from a look-at with a fixed "up", so that the views
        // from straight above and below are well defined: yaw then says which way is up.
        let (to_eye, right, up) = view.basis();
        let (to_eye, right, up) = (Vec3::from_array(to_eye), Vec3::from_array(right), Vec3::from_array(up));
        let forward = -to_eye;
        let eye = to_eye * view.distance;
        let view_matrix = Mat4 {
            m: [
                [right.x, up.x, to_eye.x, 0.0],
                [right.y, up.y, to_eye.y, 0.0],
                [right.z, up.z, to_eye.z, 0.0],
                [-right.dot(eye), -up.dot(eye), -to_eye.dot(eye), 1.0],
            ],
        };
        let far = (view.distance * 100.0).max(5000.0);
        // The field of view is FOV_Y_DEGREES high in a picture at least FRAMING_ASPECT wide. In a
        // narrower one (two panes side by side, say) it grows taller instead of the sides being
        // cut off, so what a view frames is in the picture whatever the picture's shape.
        let slope = (0.5 * FOV_Y_DEGREES).to_radians().tan() * (FRAMING_ASPECT / aspect).max(1.0);
        let half_height = view.distance * slope;
        let (near, projection) = match view.projection {
            Projection::Perspective => {
                let base_near = (view.distance * 0.01).max(0.02);
                let near = altitude.map_or(base_near, |h| adaptive_near_depth24(base_near, h));
                (near, Mat4::perspective(2.0 * slope.atan(), aspect, near, far))
            }
            // The same apparent size at the target as the perspective camera, so switching
            // projection does not jump. The slab reaches behind the camera too: nothing in an
            // orthographic drawing should vanish because the camera stands inside it.
            Projection::Orthographic => (-far, Mat4::orthographic(half_height, aspect, -far, far)),
        };
        Self {
            origin: Vec3::from_array(view.target),
            eye,
            forward,
            right,
            up,
            view_proj: projection * view_matrix,
            near,
            far,
            half_height,
        }
    }

    /// Where a world point (metres, the world's frame) lands in a picture of `size` pixels
    /// (`[width, height]`): `[x, y]` in pixels from the top-left corner, x to the right and y
    /// down, or `None` when the point is behind the camera. A point off the picture's edge gives
    /// a pixel outside `size`.
    #[must_use]
    pub fn pixel(&self, world: Vec3, size: [u32; 2]) -> Option<[f64; 2]> {
        let ndc = self.view_proj.project(world - self.origin)?;
        Some([(0.5 + 0.5 * ndc.x) * f64::from(size[0]), (0.5 - 0.5 * ndc.y) * f64::from(size[1])])
    }
}

/// A rectangle of whole pixels inside a figure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PaneRect {
    /// Its left edge, pixels from the figure's left edge.
    pub x: u32,
    /// Its top edge, pixels down from the figure's top edge.
    pub y: u32,
    /// Its width, pixels.
    pub width: u32,
    /// Its height, pixels.
    pub height: u32,
}

/// How a figure of `size` pixels (`[width, height]`) is split into `panes` panes (1, 2 or 4), with `gap` pixels between
/// neighbours: two side by side, four as a 2 × 2 grid in reading order.
///
/// # Panics
/// When `panes` is not 1, 2 or 4.
#[must_use]
pub fn pane_rects(panes: usize, size: [u32; 2], gap: u32) -> Vec<PaneRect> {
    let [width, height] = size;
    // An extent cut into two parts with the gap between them: `(first, where the second starts,
    // second)`. An extent smaller than the gap gives two empty parts that still lie inside it.
    let split = |extent: u32| {
        let gap = gap.min(extent);
        let first = (extent - gap) / 2;
        (first, first + gap, extent - gap - first)
    };
    match panes {
        1 => vec![PaneRect { x: 0, y: 0, width, height }],
        2 => {
            let (left, x1, right) = split(width);
            vec![PaneRect { x: 0, y: 0, width: left, height }, PaneRect { x: x1, y: 0, width: right, height }]
        }
        4 => {
            let (left, x1, right) = split(width);
            let (top, y1, bottom) = split(height);
            vec![
                PaneRect { x: 0, y: 0, width: left, height: top },
                PaneRect { x: x1, y: 0, width: right, height: top },
                PaneRect { x: 0, y: y1, width: left, height: bottom },
                PaneRect { x: x1, y: y1, width: right, height: bottom },
            ]
        }
        other => panic!("a figure has 1, 2 or 4 panes, not {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_sim::{DrawStyle, NamedView, SceneSpec};

    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).length() <= 1e-12
    }

    #[test]
    fn named_views_look_along_their_axes() {
        let scene = SceneSpec::room();
        // (view, the way the camera looks, what is to the right of the picture, what is up it)
        let rows = [
            (NamedView::Top, -Vec3::Z, Vec3::X, Vec3::Y),
            (NamedView::Bottom, Vec3::Z, -Vec3::X, Vec3::Y),
            (NamedView::North, -Vec3::Y, -Vec3::X, Vec3::Z),
            (NamedView::South, Vec3::Y, Vec3::X, Vec3::Z),
            (NamedView::East, -Vec3::X, Vec3::Y, Vec3::Z),
            (NamedView::West, Vec3::X, -Vec3::Y, Vec3::Z),
        ];
        for projection in [Projection::Perspective, Projection::Orthographic] {
            for (named, forward, right, up) in rows {
                let view = ViewSpec::framing(&scene, named, projection, DrawStyle::Shaded);
                let camera = Camera::new(&view, 1.5);
                assert!(close(camera.forward, forward), "{named:?} looks along {:?}", camera.forward);
                assert!(close(camera.right, right), "{named:?} has {:?} on the right", camera.right);
                assert!(close(camera.up, up), "{named:?} has {:?} up", camera.up);
                // The picture agrees with the basis: the target is at the centre, and a step along
                // `right` and `up` moves right and up on screen (y grows downwards in pixels).
                let size = [900, 600];
                let centre = camera.pixel(camera.origin, size).unwrap();
                assert!((centre[0] - 450.0).abs() < 1e-9 && (centre[1] - 300.0).abs() < 1e-9);
                let stepped = camera.pixel(camera.origin + right + up, size).unwrap();
                assert!(stepped[0] > centre[0] + 1.0 && stepped[1] < centre[1] - 1.0, "{named:?}");
            }
        }
        // The isometric view sees three faces equally: its direction has equal parts along each axis.
        let iso = Camera::new(&ViewSpec::home(&scene), 1.0);
        let third = 1.0 / 3f64.sqrt();
        assert!(close(iso.forward, Vec3::new(-third, third, -third)), "{:?}", iso.forward);
        // Control: the rows are not interchangeable. East's basis is wrong for North.
        let north = Camera::new(
            &ViewSpec::framing(&scene, NamedView::North, Projection::Perspective, DrawStyle::Shaded),
            1.0,
        );
        assert!(!close(north.forward, -Vec3::X));
    }

    #[test]
    fn the_basis_is_orthonormal_at_any_angle() {
        let mut view = ViewSpec::home(&SceneSpec::room());
        for (yaw, pitch) in [(0.0, 0.0), (37.0, 12.5), (-170.0, -89.0), (90.0, 90.0), (123.0, -90.0)] {
            (view.yaw, view.pitch) = (yaw, pitch);
            let c = Camera::new(&view, 1.0);
            for v in [c.forward, c.right, c.up] {
                assert!((v.length() - 1.0).abs() < 1e-12);
            }
            assert!(c.forward.dot(c.right).abs() < 1e-12 && c.forward.dot(c.up).abs() < 1e-12);
            // Right-handed: right × up points back at the camera.
            assert!(close(c.right.cross(c.up), -c.forward));
            assert!((c.eye.length() - view.distance).abs() < 1e-9);
        }
    }

    #[test]
    fn switching_projection_keeps_the_size_at_the_target() {
        let scene = SceneSpec::room();
        let persp = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Flat);
        let ortho = ViewSpec { projection: Projection::Orthographic, ..persp.clone() };
        let size = [800, 600];
        let (p, o) = (Camera::new(&persp, 4.0 / 3.0), Camera::new(&ortho, 4.0 / 3.0));
        // A point in the plane of the target, 3 m to the right and 2 m up, lands on the same pixel.
        let at_target = p.origin + p.right * 3.0 + p.up * 2.0;
        let (a, b) = (p.pixel(at_target, size).unwrap(), o.pixel(at_target, size).unwrap());
        assert!((a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9, "{a:?} vs {b:?}");
        // Control: a point nearer the camera differs, as perspective must.
        let nearer = at_target - p.forward * 4.0;
        let (a, b) = (p.pixel(nearer, size).unwrap(), o.pixel(nearer, size).unwrap());
        assert!(a[0] - b[0] > 5.0, "perspective enlarges what is nearer: {a:?} vs {b:?}");
    }

    #[test]
    fn a_framed_scene_is_in_the_picture_whatever_its_shape() {
        let scene = SceneSpec::room();
        let (lo, hi) = scene.bounds();
        let corners: Vec<Vec3> = (0..8u32)
            .map(|c| {
                let pick = |axis: usize| if c & (1 << axis) == 0 { lo[axis] } else { hi[axis] };
                Vec3::new(pick(0), pick(1), pick(2))
            })
            .collect();
        // How far outside the picture the worst corner falls, in pixels (0 when all are inside).
        let overshoot = |view: &ViewSpec, size: [u32; 2]| {
            let camera = Camera::new(view, f64::from(size[0]) / f64::from(size[1]));
            corners
                .iter()
                .map(|&corner| {
                    let [x, y] = camera.pixel(corner, size).expect("in front of the camera");
                    let (w, h) = (f64::from(size[0]), f64::from(size[1]));
                    (-x).max(x - w).max(-y).max(y - h).max(0.0)
                })
                .fold(0.0, f64::max)
        };
        // Wide, square, and as narrow as one of two panes side by side or a phone held upright.
        for size in [[1600, 600], [800, 600], [600, 600], [450, 700], [300, 900]] {
            for named in NamedView::ALL {
                for projection in [Projection::Perspective, Projection::Orthographic] {
                    let view = ViewSpec::framing(&scene, named, projection, DrawStyle::Shaded);
                    let out = overshoot(&view, size);
                    assert!(
                        out == 0.0,
                        "{named:?} {projection:?} at {size:?}: a corner is {out:.1} px outside"
                    );
                }
            }
        }
        // Control: the check sees a scene that does not fit. From half the framed distance the
        // plan view cuts the room off.
        let plan = ViewSpec::framing(&scene, NamedView::Top, Projection::Orthographic, DrawStyle::Shaded);
        let close = ViewSpec { distance: 0.5 * plan.distance, ..plan };
        assert!(overshoot(&close, [450, 700]) > 20.0);
    }

    #[test]
    fn pane_layouts_tile_the_figure() {
        for size in [[1440, 900], [1023, 701], [3, 3], [640, 1]] {
            for gap in [0, 1, 2] {
                for panes in [1, 2, 4] {
                    let rects = pane_rects(panes, size, gap);
                    assert_eq!(rects.len(), panes);
                    // Every pixel of the figure is in at most one pane; with no gap, in exactly one.
                    let mut cover = vec![0u8; (size[0] * size[1]) as usize];
                    for r in &rects {
                        assert!(r.x + r.width <= size[0] && r.y + r.height <= size[1], "{r:?} in {size:?}");
                        for y in r.y..r.y + r.height {
                            for x in r.x..r.x + r.width {
                                cover[(y * size[0] + x) as usize] += 1;
                            }
                        }
                    }
                    assert!(cover.iter().all(|&c| c <= 1), "panes overlap: {panes} in {size:?}, gap {gap}");
                    let uncovered = cover.iter().filter(|&&c| c == 0).count() as u32;
                    if gap == 0 {
                        assert_eq!(uncovered, 0, "{panes} panes leave a hole in {size:?}");
                    } else if size[0] > 2 * gap && size[1] > 2 * gap {
                        // Only the gaps are uncovered: one column for two panes, a cross for four.
                        let expected = match panes {
                            1 => 0,
                            2 => gap * size[1],
                            _ => gap * size[1] + gap * size[0] - gap * gap,
                        };
                        assert_eq!(uncovered, expected, "{panes} panes in {size:?}, gap {gap}");
                    }
                }
            }
        }
        // Reading order: the second of four panes is top right.
        let four = pane_rects(4, [100, 80], 0);
        assert_eq!(four[1], PaneRect { x: 50, y: 0, width: 50, height: 40 });
        assert_eq!(four[2], PaneRect { x: 0, y: 40, width: 50, height: 40 });
    }

    #[test]
    fn pane_rects_are_the_mosaic_s_for_one_two_and_four() {
        // S20 (M1): the figure is laid out by `cav_sim::mosaic`; `A`, `AB` and `AB;CD` are these
        // rectangles to the pixel, so every picture taken of 1, 2 or 4 panes is as it was.
        // Control: another mosaic of two (one above the other) is not `pane_rects(2)`.
        use cav_sim::mosaic::Mosaic;
        let mut compared = 0;
        for size in [[1440, 900], [1023, 701], [3, 3], [640, 1], [1, 1], [101, 77]] {
            for gap in [0, 1, 2, 5] {
                for panes in [1, 2, 4] {
                    let mosaic = Mosaic::panes(panes).unwrap();
                    let ours: Vec<[u32; 4]> =
                        pane_rects(panes, size, gap).iter().map(|r| [r.x, r.y, r.width, r.height]).collect();
                    assert_eq!(mosaic.rects(size, gap), ours, "{panes} panes in {size:?}, gap {gap}");
                    compared += 1;
                }
            }
        }
        assert_eq!(compared, 72);
        let stacked = Mosaic::parse("A;B").unwrap().rects([1440, 900], 2);
        let beside: Vec<[u32; 4]> =
            pane_rects(2, [1440, 900], 2).iter().map(|r| [r.x, r.y, r.width, r.height]).collect();
        assert_ne!(stacked, beside);
    }

    #[test]
    #[should_panic(expected = "1, 2 or 4 panes")]
    fn three_panes_is_not_a_layout() {
        let _ = pane_rects(3, [100, 100], 0);
    }

    #[test]
    fn wl_r1_depth24_adaptive_near_prevents_planetary_sky_underflow() {
        // WL-R1 (`docs/research/world-lod-and-town.md` §4.1 item 4, §6):
        // Where `DEPTH32FLOAT_STENCIL8` is unavailable and WebGPU falls back to 24-bit fixed-point
        // `Depth24PlusStencil8` (`unorm24`, uniform step `2^-24`), `Camera::for_scene(..., false)`
        // scales `near = max(base_near, altitude * 1e-4)` on planetary/plane worlds so the horizon
        // never underflows `unorm24` to `0` (sky), even in first-person flight (`distance = 1.0 m`,
        // `base_near = 0.02 m`).
        // Control: fixed `near = 0.02 m` underflows `floor(2^24 * near / z)` past `335.5 km` and
        // `round((2^24 - 1) * near / z)` past `671.1 km` (turning planetary horizons to sky `0`).
        let earth_radius = 6_371_000.0;
        let mut planet = cav_sim::dev::planet();
        if let Some(cav_sim::world::BaseSpec::Sphere { radius, layers }) =
            planet.world.as_mut().map(|w| &mut w.base)
        {
            *radius = earth_radius;
            layers[0].thickness = 1_000.0;
        }
        let u24_max = f64::from((1u32 << 24) - 1);
        let quantise_round = |ndc_z: f64| (ndc_z.clamp(0.0, 1.0) * u24_max).round() as u32;
        let quantise_floor = |ndc_z: f64| (ndc_z.clamp(0.0, 1.0) * f64::from(1u32 << 24)).floor() as u32;

        // Cancellation-free `planet_altitude` holds to sub-nanometre accuracy at the pole and equator.
        assert!((planet_altitude(earth_radius, Vec3::new(0.0, 0.0, 0.05)) - 0.05).abs() < 1e-12);
        assert!(
            (planet_altitude(earth_radius, Vec3::new(earth_radius + 12.5, 0.0, -earth_radius)) - 12.5).abs()
                < 1e-9
        );

        let base_view =
            ViewSpec::framing(&planet, NamedView::North, Projection::Perspective, DrawStyle::Shaded);
        for altitude in
            [0.5, 10.0, 200.0, 1_000.0, 20_000.0, 200_000.0, 1_000_000.0, 6_371_000.0, 10_000_000.0]
        {
            // First-person session shape: eye at `(0, 0, altitude)`, `distance = 1.0 m` (`base_near = 0.02 m`).
            let mut view = base_view.clone();
            view.yaw = 90.0;
            view.pitch = 0.0;
            view.distance = 1.0;
            let to_eye = Vec3::from_array(view.basis().0);
            let eye_world = Vec3::new(0.0, 0.0, altitude);
            view.target = (eye_world - to_eye * view.distance).to_array();

            let cam_d24 = Camera::for_scene(&view, 16.0 / 9.0, &planet, false);
            let cam_f32 = Camera::for_scene(&view, 16.0 / 9.0, &planet, true);
            assert_eq!(cam_f32, Camera::new(&view, 16.0 / 9.0), "float depth keeps Camera::new untouched");

            let d_horizon = (2.0 * earth_radius * altitude + altitude * altitude).sqrt();
            let horizon_pt = eye_world + cam_d24.forward * d_horizon;
            let ndc_d24 = cam_d24.view_proj.project(horizon_pt - cam_d24.origin).expect("ahead").z;
            assert!(
                quantise_floor(ndc_d24) >= 6 && quantise_round(ndc_d24) >= 6,
                "altitude={altitude} m, horizon={d_horizon} m: d24 ndc_z={ndc_d24:e} underflowed u24"
            );
        }

        // Non-planetary `Patch` scenes far from the origin keep `altitude == 0` (`K2` invariance).
        let mut patch = SceneSpec::room();
        let mut far_view = ViewSpec::home(&patch);
        far_view.target = [990_000.0, -700_000.0, 990_000.0];
        far_view.distance = 1.0;
        patch.world = None;
        assert_eq!(Camera::for_scene(&far_view, 1.5, &patch, false).near, 0.02);

        // Control: fixed `near = 0.02 m` underflows 24-bit depth past `335.5 km` (`floor`) and
        // `671.1 km` (`round`), collapsing distant planetary horizons to `0` (sky).
        assert_eq!(quantise_floor(0.02 / 350_000.0), 0);
        assert_eq!(quantise_round(0.02 / 1_000_000.0), 0);
        let d_horizon_1000km = (2.0 * earth_radius * 1_000_000.0 + 1.0e12_f64).sqrt();
        assert_eq!(quantise_round(0.02 / d_horizon_1000km), 0);
    }
}
