//! Analytic colliders (TASK-S7-01): the contact between a sphere, a cuboid and a half-space, as
//! closed forms. They are the oracle the voxel contact of TASK-S7-02 is tested against and the
//! production path for `Collider::Analytic` bodies (`docs/slices/S7.md` §2, "Contact generation",
//! item 5).
//!
//! [`collide`] gives a [`Manifold`] for a pair: a unit normal pointing **from the first body to
//! the second**, the pair's `gap` (the signed distance between the shapes along their separating
//! axis: positive apart, negative overlapping) and up to four [`ContactPoint`]s. A point carries
//! the two surface points it joins, its separation along the normal, and a feature `id` that is
//! the same from one call to the next while the same features touch, so impulses can be warm
//! started by lookup (`docs/research/rigid-bodies.md` §2).
//!
//! Sphere against sphere, plane or cuboid is one point. A cuboid against the plane is each corner
//! at or below the range. A cuboid against a cuboid is the separating-axis test over the 15 axes
//! (the reference face's clip of the incident face, or the closest points of two edges), reduced
//! to the four points that keep the polygon's area. No hash map, no `sin`, `cos` or `mul_add`.

use cav_core::{Quat, Vec3};

use super::body::{RigidBody, Shape};

/// The most points a pair presents.
pub const MAX_POINTS: usize = 4;

/// One point of contact between two bodies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactPoint {
    /// The point on the first body's surface nearest the second, metres, world frame.
    pub pa: Vec3,
    /// The point on the second body's surface nearest the first, metres, world frame.
    pub pb: Vec3,
    /// The separation along the manifold's normal: `n · (pb − pa)`; negative when overlapping.
    pub sep: f64,
    /// Which pair of features this is (a corner, a clipped vertex, an edge pair): the same while
    /// the same features touch.
    pub id: u32,
}

/// What a pair of colliders presents to the solver.
#[derive(Clone, Debug, PartialEq)]
pub struct Manifold {
    /// Unit normal from the first body to the second, world frame.
    pub normal: Vec3,
    /// The pair's gap along the separating axis, metres: the least over the points, or the
    /// separating-axis distance when that is smaller (a lower bound of the shapes' distance when
    /// apart; exact for a sphere against anything and a cuboid against the plane).
    pub gap: f64,
    /// The points within the range, at most [`MAX_POINTS`].
    pub points: Vec<ContactPoint>,
}

impl Manifold {
    fn flipped(mut self) -> Self {
        self.normal = -self.normal;
        for p in &mut self.points {
            std::mem::swap(&mut p.pa, &mut p.pb);
        }
        self
    }
}

/// The contact of `a` with `b` if their gap is at most `range` metres, else `None`. The normal
/// points from `a` to `b`; two planes never touch.
#[must_use]
pub fn collide(a: &RigidBody, b: &RigidBody, range: f64) -> Option<Manifold> {
    if a.shape.rank() > b.shape.rank() {
        return ordered(b, a, range).map(Manifold::flipped);
    }
    ordered(a, b, range)
}

fn ordered(a: &RigidBody, b: &RigidBody, range: f64) -> Option<Manifold> {
    match (a.shape, b.shape) {
        (Shape::Sphere { radius: ra }, Shape::Sphere { radius: rb }) => {
            sphere_sphere(a.x, ra, b.x, rb, range)
        }
        (Shape::Sphere { radius }, Shape::Cuboid { half }) => {
            sphere_cuboid(a.x, radius, b.x, b.q, half, range)
        }
        (Shape::Cuboid { half: ha }, Shape::Cuboid { half: hb }) => {
            cuboid_cuboid(a.x, a.q, ha, b.x, b.q, hb, range)
        }
        (Shape::Sphere { radius }, Shape::Plane { normal, offset }) => {
            sphere_plane(a.x, radius, normal, offset, range)
        }
        (Shape::Cuboid { half }, Shape::Plane { normal, offset }) => {
            cuboid_plane(a.x, a.q, half, normal, offset, range)
        }
        _ => None,
    }
}

fn sphere_sphere(xa: Vec3, ra: f64, xb: Vec3, rb: f64, range: f64) -> Option<Manifold> {
    let d = xb - xa;
    let len = d.length();
    let sep = len - ra - rb;
    if sep > range {
        return None;
    }
    let n = if len > 0.0 { d * (1.0 / len) } else { Vec3::Z };
    Some(one_point(n, xa + n * ra, xb - n * rb, sep, 0))
}

fn sphere_plane(xs: Vec3, r: f64, n_out: Vec3, offset: f64, range: f64) -> Option<Manifold> {
    // The sphere's lowest point against the plane: separation of the centre minus the radius.
    let sep = n_out.dot(xs) - offset - r;
    if sep > range {
        return None;
    }
    let pa = xs - n_out * r;
    let pb = pa - n_out * (n_out.dot(pa) - offset);
    Some(one_point(-n_out, pa, pb, sep, 0))
}

fn sphere_cuboid(xs: Vec3, r: f64, xc: Vec3, qc: Quat, half: [f64; 3], range: f64) -> Option<Manifold> {
    let c = qc.rotate_inverse(xs - xc);
    let h = Vec3::new(half[0], half[1], half[2]);
    let p = Vec3::new(c.x.clamp(-h.x, h.x), c.y.clamp(-h.y, h.y), c.z.clamp(-h.z, h.z));
    let d = c - p;
    let len = d.length();
    let (n_box_to_sphere, surface, sep) = if len > 0.0 {
        (qc.rotate(d * (1.0 / len)), p, len - r)
    } else {
        // The centre is inside: leave by the nearest face.
        let room = [h.x - c.x.abs(), h.y - c.y.abs(), h.z - c.z.abs()];
        let k = if room[0] <= room[1] && room[0] <= room[2] {
            0
        } else if room[1] <= room[2] {
            1
        } else {
            2
        };
        let mut axis = [0.0; 3];
        axis[k] = if [c.x, c.y, c.z][k] >= 0.0 { 1.0 } else { -1.0 };
        let mut s = [c.x, c.y, c.z];
        s[k] = axis[k] * [h.x, h.y, h.z][k];
        (qc.rotate(Vec3::from_array(axis)), Vec3::from_array(s), -room[k] - r)
    };
    if sep > range {
        return None;
    }
    let pb = xc + qc.rotate(surface);
    let pa = xs - n_box_to_sphere * r;
    Some(one_point(-n_box_to_sphere, pa, pb, sep, 0))
}

fn cuboid_plane(
    xc: Vec3,
    qc: Quat,
    half: [f64; 3],
    n_out: Vec3,
    offset: f64,
    range: f64,
) -> Option<Manifold> {
    let axes = [qc.rotate(Vec3::X), qc.rotate(Vec3::Y), qc.rotate(Vec3::Z)];
    let mut points = Vec::with_capacity(4);
    let mut gap = f64::INFINITY;
    for id in 0..8_u32 {
        let s = [bit_sign(id, 0), bit_sign(id, 1), bit_sign(id, 2)];
        let corner =
            xc + axes[0] * (s[0] * half[0]) + axes[1] * (s[1] * half[1]) + axes[2] * (s[2] * half[2]);
        let sep = n_out.dot(corner) - offset;
        gap = gap.min(sep);
        if sep <= range {
            points.push(ContactPoint { pa: corner, pb: corner - n_out * sep, sep, id });
        }
    }
    if gap > range {
        return None;
    }
    let points = reduce(points, -n_out);
    Some(Manifold { normal: -n_out, gap, points })
}

fn bit_sign(id: u32, bit: u32) -> f64 {
    if (id >> bit) & 1 == 1 { 1.0 } else { -1.0 }
}

fn one_point(normal: Vec3, pa: Vec3, pb: Vec3, sep: f64, id: u32) -> Manifold {
    Manifold { normal, gap: sep, points: vec![ContactPoint { pa, pb, sep, id }] }
}

/// A vertex of the incident face while it is clipped.
#[derive(Clone, Copy)]
struct Vertex {
    p: Vec3,
    id: u32,
}

/// The separating-axis choice: which axis, how far apart along it.
#[derive(Clone, Copy)]
enum Axis {
    /// A face of the first (`0`) or second (`1`) box, by index.
    Face(usize, usize),
    /// The edge of the first box along axis `i` against the edge of the second along axis `j`.
    Edge(usize, usize),
}

fn cuboid_cuboid(
    xa: Vec3,
    qa: Quat,
    ha: [f64; 3],
    xb: Vec3,
    qb: Quat,
    hb: [f64; 3],
    range: f64,
) -> Option<Manifold> {
    let aa = [qa.rotate(Vec3::X), qa.rotate(Vec3::Y), qa.rotate(Vec3::Z)];
    let ab = [qb.rotate(Vec3::X), qb.rotate(Vec3::Y), qb.rotate(Vec3::Z)];
    let d = xb - xa;
    let reach = |axes: &[Vec3; 3], h: &[f64; 3], dir: Vec3| {
        h[0] * axes[0].dot(dir).abs() + h[1] * axes[1].dot(dir).abs() + h[2] * axes[2].dot(dir).abs()
    };
    let separation = |axis: Vec3| d.dot(axis).abs() - reach(&aa, &ha, axis) - reach(&ab, &hb, axis);

    let mut best_face = (f64::NEG_INFINITY, Axis::Face(0, 0));
    for (i, axis) in aa.iter().enumerate() {
        let s = separation(*axis);
        if s > best_face.0 {
            best_face = (s, Axis::Face(0, i));
        }
    }
    for (j, axis) in ab.iter().enumerate() {
        let s = separation(*axis);
        if s > best_face.0 {
            best_face = (s, Axis::Face(1, j));
        }
    }
    if best_face.0 > range {
        return None;
    }
    let mut best_edge = (f64::NEG_INFINITY, Axis::Edge(0, 0), Vec3::Z);
    for (i, ai) in aa.iter().enumerate() {
        for (j, bj) in ab.iter().enumerate() {
            let c = ai.cross(*bj);
            let len = c.length();
            if len < 1.0e-6 {
                continue;
            }
            let axis = c * (1.0 / len);
            let s = separation(axis);
            if s > best_edge.0 {
                best_edge = (s, Axis::Edge(i, j), axis);
            }
        }
    }
    if best_edge.0 > range {
        return None;
    }
    // Prefer a face unless an edge pair separates by clearly more.
    let min_half = ha.iter().chain(hb.iter()).fold(f64::INFINITY, |m, &x| m.min(x));
    let tol = 1.0e-3 * min_half + 1.0e-9;
    if best_edge.0 > best_face.0 + tol {
        let (s, Axis::Edge(i, j), axis) = best_edge else { return None };
        let n = if d.dot(axis) >= 0.0 { axis } else { -axis };
        // The edge of each box that is furthest along (for the first) and against (for the
        // second) the normal: its centre, then the closest points of the two lines.
        let mut pa = xa;
        let mut pb = xb;
        for k in 0..3 {
            if k != i {
                pa = pa + aa[k] * (sign(aa[k].dot(n)) * ha[k]);
            }
            if k != j {
                pb = pb + ab[k] * (-sign(ab[k].dot(n)) * hb[k]);
            }
        }
        let (u, w) = (aa[i], ab[j]);
        let r = pa - pb;
        let (b, c, f) = (u.dot(w), u.dot(r), w.dot(r));
        let denom = 1.0 - b * b;
        let (mut s_u, mut t_w) =
            if denom > 1.0e-12 { ((b * f - c) / denom, (f - b * c) / denom) } else { (0.0, f) };
        s_u = s_u.clamp(-ha[i], ha[i]);
        t_w = t_w.clamp(-hb[j], hb[j]);
        let ca = pa + u * s_u;
        let cb = pb + w * t_w;
        let id = 0x2_0000 | (i * 3 + j) as u32;
        return Some(Manifold {
            normal: n,
            gap: s,
            points: vec![ContactPoint { pa: ca, pb: cb, sep: n.dot(cb - ca), id }],
        });
    }
    let (s, Axis::Face(owner, k)) = best_face else { return None };
    // The reference box owns the face; the incident box is the other.
    let (xr, hr, ar, xi, hi, ai) =
        if owner == 0 { (xa, ha, aa, xb, hb, ab) } else { (xb, hb, ab, xa, ha, aa) };
    let to_incident = xi - xr;
    let n_ref = if to_incident.dot(ar[k]) >= 0.0 { ar[k] } else { -ar[k] };
    let c_ref = xr + n_ref * hr[k];
    // The incident face is the one whose outward normal is most against `n_ref`.
    let mut m = 0;
    let mut most = 0.0;
    for (idx, axis) in ai.iter().enumerate() {
        let dot = axis.dot(n_ref).abs();
        if dot > most {
            most = dot;
            m = idx;
        }
    }
    let face_sign = -sign(ai[m].dot(n_ref));
    let c_inc = xi + ai[m] * (face_sign * hi[m]);
    let (p, q) = ((m + 1) % 3, (m + 2) % 3);
    let mut poly: Vec<Vertex> = Vec::with_capacity(8);
    for (sp, sq) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let id = ((m as u32) << 3)
            | (u32::from(face_sign > 0.0) << 2)
            | (u32::from(sp > 0.0) << 1)
            | u32::from(sq > 0.0);
        poly.push(Vertex { p: c_inc + ai[p] * (sp * hi[p]) + ai[q] * (sq * hi[q]), id });
    }
    // Clip against the four side planes of the reference face.
    let (u, v) = ((k + 1) % 3, (k + 2) % 3);
    let planes = [(ar[u], hr[u]), (-ar[u], hr[u]), (ar[v], hr[v]), (-ar[v], hr[v])];
    for (pi, (dir, extent)) in planes.iter().enumerate() {
        poly = clip(&poly, c_ref, *dir, *extent, pi as u32);
        if poly.is_empty() {
            break;
        }
    }
    let ref_bits = ((owner as u32) << 12) | ((k as u32) << 8);
    let mut points = Vec::with_capacity(8);
    for vert in &poly {
        let sep = n_ref.dot(vert.p - c_ref);
        if sep <= range {
            let on_ref = vert.p - n_ref * sep;
            let (pa, pb) = if owner == 0 { (on_ref, vert.p) } else { (vert.p, on_ref) };
            points.push(ContactPoint { pa, pb, sep, id: 0x1_0000 | ref_bits | (vert.id & 0xFF) });
        }
    }
    if points.is_empty() {
        // The clip left nothing within range (a face just touching an edge): the incident face's
        // centre projected on the reference face stands for it.
        let sep = n_ref.dot(c_inc - c_ref);
        let on_ref = c_inc - n_ref * sep;
        let (pa, pb) = if owner == 0 { (on_ref, c_inc) } else { (c_inc, on_ref) };
        points.push(ContactPoint { pa, pb, sep, id: 0x1_0000 | ref_bits | 0xFF });
    }
    let normal = if owner == 0 { n_ref } else { -n_ref };
    let points = reduce(points, normal);
    Some(Manifold { normal, gap: s, points })
}

fn sign(x: f64) -> f64 {
    if x >= 0.0 { 1.0 } else { -1.0 }
}

/// Sutherland–Hodgman against the plane `dir · (p − c) ≤ extent`.
fn clip(poly: &[Vertex], c: Vec3, dir: Vec3, extent: f64, plane: u32) -> Vec<Vertex> {
    let dist = |v: &Vertex| dir.dot(v.p - c) - extent;
    let mut out = Vec::with_capacity(poly.len() + 2);
    for (i, cur) in poly.iter().enumerate() {
        let next = &poly[(i + 1) % poly.len()];
        let (dc, dn) = (dist(cur), dist(next));
        if dc <= 0.0 {
            if dn <= 0.0 {
                out.push(*next);
            } else {
                out.push(cut(cur, next, dc, dn, plane));
            }
        } else if dn <= 0.0 {
            out.push(cut(cur, next, dc, dn, plane));
            out.push(*next);
        }
    }
    out
}

fn cut(a: &Vertex, b: &Vertex, da: f64, db: f64, plane: u32) -> Vertex {
    let t = da / (da - db);
    Vertex { p: a.p + (b.p - a.p) * t, id: (a.id.wrapping_mul(5).wrapping_add(plane + 1)) & 0xFF }
}

/// At most [`MAX_POINTS`] points that keep the support polygon: the deepest, the one furthest
/// from it, then those that add most area on each side of their line (`normal` is the contact's).
fn reduce(mut pts: Vec<ContactPoint>, normal: Vec3) -> Vec<ContactPoint> {
    if pts.len() <= MAX_POINTS {
        return pts;
    }
    let mut chosen = Vec::with_capacity(MAX_POINTS);
    let deepest = (0..pts.len()).fold(0, |best, i| if pts[i].sep < pts[best].sep { i } else { best });
    chosen.push(pts.swap_remove(deepest));
    let p0 = chosen[0].pa;
    let far = (0..pts.len()).fold(0, |best, i| {
        let (a, b) = ((pts[i].pa - p0).length(), (pts[best].pa - p0).length());
        if a > b { i } else { best }
    });
    chosen.push(pts.swap_remove(far));
    let p1 = chosen[1].pa;
    // The signed area each remaining point makes with the segment p0 p1, about the normal.
    let area = |p: &ContactPoint| (p1 - p0).cross(p.pa - p0).dot(normal);
    for want_positive in [true, false] {
        let mut best: Option<usize> = None;
        for (i, p) in pts.iter().enumerate() {
            let a = area(p);
            let better = best.is_none_or(|b| {
                let ab = area(&pts[b]);
                if want_positive { a > ab } else { a < ab }
            });
            if better {
                best = Some(i);
            }
        }
        if let Some(b) = best {
            chosen.push(pts.swap_remove(b));
        }
    }
    chosen.sort_by_key(|p| p.id);
    chosen
}
