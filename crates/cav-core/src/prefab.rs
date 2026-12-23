//! Modular 3-D voxel prefabs and spatially indexed instancing (`cav-core::prefab`).
//!
//! All coordinates in a compiled prefab are in the prefab's local frame: origin `(0, 0, 0)` at
//! the ground plinth centre, facing `+Y` North, `+X` East, `+Z` Up, metres.
//!
//! Determinism & portability: zero platform transcendentals and zero `mul_add` (`banned_calls`
//! clean). Yaw and Euler rotations use [`crate::trig::sin_cos_turns`] and IEEE-754 arithmetic
//! (`+ - * / sqrt floor ceil abs min max clamp`) so native and wasm32 produce identical bits.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::Vec3;
use crate::trig::sin_cos_turns;
use crate::voxel::world::{MAX_MATERIALS, Solid};
use crate::voxel::{Aabb, Cover};

/// Maximum parts allowed in one compiled prefab.
pub const MAX_PREFAB_PARTS: usize = 512;

/// Side length of one 2-D spatial index tile for prefab instances, metres.
pub const PREFAB_TILE_SIZE_M: f64 = 16.0;

/// Maximum number of tiles probed directly before falling back to scanning the instance list.
const MAX_DIRECT_TILE_PROBES: i64 = 64;

fn aabb_contains(b: &Aabb, p: Vec3) -> bool {
    p.x >= b.lo.x && p.x <= b.hi.x && p.y >= b.lo.y && p.y <= b.hi.y && p.z >= b.lo.z && p.z <= b.hi.z
}

/// Sway weight specification attached to a prefab part for PR B2 wind-sway packing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SwayKind {
    /// Cloth sail pinned at `pin` with full billow at `span_m` distance.
    ClothSail {
        /// Anchor pin point in prefab-local coordinates, metres.
        pin: [f64; 3],
        /// Distance from `pin` at which sway weight reaches `1.0`, metres.
        span_m: f64,
    },
    /// Catenary rope or cable anchored at both `p0` and `p1`.
    RopeCable {
        /// First anchor point in prefab-local coordinates, metres.
        p0: [f64; 3],
        /// Second anchor point in prefab-local coordinates, metres.
        p1: [f64; 3],
    },
    /// Hanging rope or pendant anchored at `top_z` hanging down `length_m`.
    RopeHanging {
        /// Top anchor elevation in prefab-local coordinates, metres.
        top_z: f64,
        /// Hanging length below `top_z`, metres.
        length_m: f64,
        /// When `true`, clamps the bottom bob section to uniform rigid sway.
        rigid_bob: bool,
    },
    /// Cantilever grass / reed blade rooted at `base_z` of height `height_m`.
    Grass {
        /// Root elevation in prefab-local coordinates, metres.
        base_z: f64,
        /// Blade height above `base_z`, metres.
        height_m: f64,
    },
}

impl SwayKind {
    /// Dimensionless sway weight in `[0.0, 1.0]` at prefab-local point `local_p`.
    #[must_use]
    pub fn weight(&self, local_p: Vec3) -> f32 {
        match *self {
            Self::ClothSail { pin, span_m } => {
                if span_m <= 1.0e-9 {
                    return 0.0;
                }
                let dx = local_p.x - pin[0];
                let dy = local_p.y - pin[1];
                let dz = local_p.z - pin[2];
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                (d / span_m).clamp(0.0, 1.0) as f32
            }
            Self::RopeCable { p0, p1 } => {
                let ab = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let len2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
                if len2 <= 1.0e-12 {
                    return 0.0;
                }
                let ap = [local_p.x - p0[0], local_p.y - p0[1], local_p.z - p0[2]];
                let t = ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / len2).clamp(0.0, 1.0);
                (4.0 * t * (1.0 - t)).clamp(0.0, 1.0) as f32
            }
            Self::RopeHanging { top_z, length_m, rigid_bob } => {
                if length_m <= 1.0e-9 {
                    return 0.0;
                }
                let t = ((top_z - local_p.z) / length_m).clamp(0.0, 1.0);
                let w = if rigid_bob && t > 0.85 { 0.85 } else { t };
                w as f32
            }
            Self::Grass { base_z, height_m } => {
                if height_m <= 1.0e-9 {
                    return 0.0;
                }
                let t = ((local_p.z - base_z) / height_m).clamp(0.0, 1.0);
                (t * t) as f32
            }
        }
    }
}

/// Compiled geometric primitive of one prefab part in prefab-local space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CompiledPartKind {
    /// Axis-aligned box `[min, max]`.
    Cuboid {
        /// Minimum corner, metres.
        min: [f64; 3],
        /// Maximum corner, metres.
        max: [f64; 3],
        /// Resolved world material index.
        material: u8,
    },
    /// Oriented box with precomputed orthonormal columns from Euler XYZ angles.
    RotatedBox {
        /// Box centre, metres.
        centre: [f64; 3],
        /// Half-extents along local axes, metres.
        half: [f64; 3],
        /// Local unit X, Y, Z basis vectors in prefab-local frame.
        rot_cols: [[f64; 3]; 3],
        /// Resolved world material index.
        material: u8,
    },
    /// Flat-capped tapered cylinder (frustum) from `p0` (radius `r0`) to `p1` (radius `r1`).
    Cylinder {
        /// Start cap centre, metres.
        p0: [f64; 3],
        /// Vector `p1 - p0`, metres.
        ab: [f64; 3],
        /// Squared length of `ab`.
        len2: f64,
        /// Reciprocal of `len2`.
        inv_len2: f64,
        /// Radius at `p0`, metres.
        r0: f64,
        /// Radius at `p1`, metres.
        r1: f64,
        /// Resolved world material index.
        material: u8,
    },
    /// Axis-aligned ellipsoid.
    Ellipsoid {
        /// Ellipsoid centre, metres.
        centre: [f64; 3],
        /// Reciprocal semi-axes `[1/rx, 1/ry, 1/rz]`, 1/m.
        inv_radii: [f64; 3],
        /// Semi-axes `[rx, ry, rz]`, metres.
        radii: [f64; 3],
        /// Resolved world material index.
        material: u8,
    },
    /// Analytic lofted chine/sheer boat hull facing `+Y` bow with hollow cockpit, keel & gunwales.
    BoatHull {
        /// Half-length along `Y`, metres.
        half_len: f64,
        /// Half-beam along `X`, metres.
        half_beam: f64,
        /// Midships hull depth above keel, metres.
        depth_m: f64,
        /// Sheerline rise toward bow/stern, metres.
        sheer_m: f64,
        /// Keel depth below chine bottom, metres.
        keel_m: f64,
        /// Material index for outer hull planking.
        hull_material: u8,
        /// Material index for gunwales and trim.
        trim_material: u8,
        /// Material index for decks and cockpit floorboards.
        deck_material: u8,
    },
}

/// One compiled part inside a [`CompiledPrefab`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompiledPrefabPart {
    /// Compiled shape and resolved material(s).
    pub kind: CompiledPartKind,
    /// When `true`, carves out solid parts evaluated earlier in the prefab.
    pub cutout: bool,
    /// Optional sway weight field for dynamic vegetation, sails, and ropes.
    pub sway: Option<SwayKind>,
    local_bounds: Aabb,
}

impl CompiledPrefabPart {
    /// Builds a compiled cuboid part.
    #[must_use]
    pub fn cuboid(min: [f64; 3], max: [f64; 3], material: u8, cutout: bool, sway: Option<SwayKind>) -> Self {
        let local_bounds = Aabb::new(Vec3::from_array(min), Vec3::from_array(max));
        Self { kind: CompiledPartKind::Cuboid { min, max, material }, cutout, sway, local_bounds }
    }

    /// Builds a compiled oriented box from `centre`, full `size`, and Euler XYZ `rot_deg`.
    #[must_use]
    pub fn rotated_box(
        centre: [f64; 3],
        size: [f64; 3],
        rot_deg: [f64; 3],
        material: u8,
        cutout: bool,
        sway: Option<SwayKind>,
    ) -> Self {
        let (sx, cx) = sin_cos_turns(rot_deg[0] / 360.0);
        let (sy, cy) = sin_cos_turns(rot_deg[1] / 360.0);
        let (sz, cz) = sin_cos_turns(rot_deg[2] / 360.0);
        let rot_cols = [
            [cz * cy, sz * cy, -sy],
            [cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx],
            [cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx],
        ];
        let half = [0.5 * size[0], 0.5 * size[1], 0.5 * size[2]];
        let mut ext = [0.0; 3];
        for axis in 0..3 {
            ext[axis] = rot_cols[0][axis].abs() * half[0]
                + rot_cols[1][axis].abs() * half[1]
                + rot_cols[2][axis].abs() * half[2];
        }
        let c = Vec3::from_array(centre);
        let e = Vec3::from_array(ext);
        let local_bounds = Aabb::new(c - e, c + e);
        Self {
            kind: CompiledPartKind::RotatedBox { centre, half, rot_cols, material },
            cutout,
            sway,
            local_bounds,
        }
    }

    /// Builds a compiled flat-capped tapered cylinder between `p0` and `p1`.
    #[must_use]
    pub fn cylinder(
        p0: [f64; 3],
        p1: [f64; 3],
        r0: f64,
        r1: f64,
        material: u8,
        cutout: bool,
        sway: Option<SwayKind>,
    ) -> Self {
        let ab = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let len2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        let inv_len2 = if len2 > 1.0e-18 { 1.0 / len2 } else { 0.0 };
        let r_max = r0.max(r1);
        let lo = Vec3::new(p0[0].min(p1[0]) - r_max, p0[1].min(p1[1]) - r_max, p0[2].min(p1[2]) - r_max);
        let hi = Vec3::new(p0[0].max(p1[0]) + r_max, p0[1].max(p1[1]) + r_max, p0[2].max(p1[2]) + r_max);
        Self {
            kind: CompiledPartKind::Cylinder { p0, ab, len2, inv_len2, r0, r1, material },
            cutout,
            sway,
            local_bounds: Aabb::new(lo, hi),
        }
    }

    /// Builds a compiled ellipsoid part.
    #[must_use]
    pub fn ellipsoid(
        centre: [f64; 3],
        radii: [f64; 3],
        material: u8,
        cutout: bool,
        sway: Option<SwayKind>,
    ) -> Self {
        let inv_radii = [1.0 / radii[0], 1.0 / radii[1], 1.0 / radii[2]];
        let c = Vec3::from_array(centre);
        let r = Vec3::from_array(radii);
        Self {
            kind: CompiledPartKind::Ellipsoid { centre, inv_radii, radii, material },
            cutout,
            sway,
            local_bounds: Aabb::new(c - r, c + r),
        }
    }

    /// Builds a compiled analytic lofted [`CompiledPartKind::BoatHull`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn boat_hull(
        length_m: f64,
        beam_m: f64,
        depth_m: f64,
        sheer_m: f64,
        keel_m: f64,
        hull_material: u8,
        trim_material: u8,
        deck_material: u8,
        cutout: bool,
        sway: Option<SwayKind>,
    ) -> Self {
        let half_len = 0.5 * length_m;
        let half_beam = 0.5 * beam_m;
        let trim_pad = 0.06;
        let local_bounds = Aabb::new(
            Vec3::new(-(half_beam + trim_pad), -half_len, 0.0),
            Vec3::new(half_beam + trim_pad, half_len, keel_m + depth_m + sheer_m + trim_pad),
        );
        Self {
            kind: CompiledPartKind::BoatHull {
                half_len,
                half_beam,
                depth_m,
                sheer_m,
                keel_m,
                hull_material,
                trim_material,
                deck_material,
            },
            cutout,
            sway,
            local_bounds,
        }
    }

    /// Local bounding box of this part.
    #[must_use]
    pub const fn bounds(&self) -> &Aabb {
        &self.local_bounds
    }

    /// Returns the resolved material index if `local_p` lies inside this part.
    #[must_use]
    pub fn contains(&self, local_p: Vec3) -> Option<u8> {
        let p = local_p.to_array();
        match self.kind {
            CompiledPartKind::Cuboid { min, max, material } => {
                if p[0] >= min[0]
                    && p[0] <= max[0]
                    && p[1] >= min[1]
                    && p[1] <= max[1]
                    && p[2] >= min[2]
                    && p[2] <= max[2]
                {
                    Some(material)
                } else {
                    None
                }
            }
            CompiledPartKind::RotatedBox { centre, half, rot_cols, material } => {
                let q = [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
                let lx = rot_cols[0][0] * q[0] + rot_cols[0][1] * q[1] + rot_cols[0][2] * q[2];
                let ly = rot_cols[1][0] * q[0] + rot_cols[1][1] * q[1] + rot_cols[1][2] * q[2];
                let lz = rot_cols[2][0] * q[0] + rot_cols[2][1] * q[1] + rot_cols[2][2] * q[2];
                if lx.abs() <= half[0] && ly.abs() <= half[1] && lz.abs() <= half[2] {
                    Some(material)
                } else {
                    None
                }
            }
            CompiledPartKind::Cylinder { p0, ab, len2, inv_len2, r0, r1, material } => {
                let ap = [p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]];
                if inv_len2 == 0.0 {
                    let r = r0.max(r1);
                    return (ap[0] * ap[0] + ap[1] * ap[1] + ap[2] * ap[2] <= r * r).then_some(material);
                }
                let t = (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) * inv_len2;
                if !(0.0..=1.0).contains(&t) {
                    return None;
                }
                let ap2 = ap[0] * ap[0] + ap[1] * ap[1] + ap[2] * ap[2];
                let d2 = (ap2 - t * t * len2).max(0.0);
                let r = r0 + t * (r1 - r0);
                (d2 <= r * r).then_some(material)
            }
            CompiledPartKind::Ellipsoid { centre, inv_radii, material, .. } => {
                let dx = (p[0] - centre[0]) * inv_radii[0];
                let dy = (p[1] - centre[1]) * inv_radii[1];
                let dz = (p[2] - centre[2]) * inv_radii[2];
                (dx * dx + dy * dy + dz * dz <= 1.0).then_some(material)
            }
            CompiledPartKind::BoatHull {
                half_len,
                half_beam,
                depth_m,
                sheer_m,
                keel_m,
                hull_material,
                trim_material,
                deck_material,
            } => boat_hull_material(
                p,
                half_len,
                half_beam,
                depth_m,
                sheer_m,
                keel_m,
                hull_material,
                trim_material,
                deck_material,
            ),
        }
    }

    /// Returns the sway weight in `[0.0, 1.0]` at `local_p` if this part carries sway metadata.
    #[must_use]
    pub fn sway_weight(&self, local_p: Vec3) -> Option<f32> {
        self.sway.map(|s| s.weight(local_p))
    }

    fn uses_material(&self, m: u8) -> bool {
        match self.kind {
            CompiledPartKind::Cuboid { material, .. }
            | CompiledPartKind::RotatedBox { material, .. }
            | CompiledPartKind::Cylinder { material, .. }
            | CompiledPartKind::Ellipsoid { material, .. } => material == m,
            CompiledPartKind::BoatHull { hull_material, trim_material, deck_material, .. } => {
                hull_material == m || trim_material == m || deck_material == m
            }
        }
    }

    fn only_material(&self, m: u8) -> bool {
        match self.kind {
            CompiledPartKind::Cuboid { material, .. }
            | CompiledPartKind::RotatedBox { material, .. }
            | CompiledPartKind::Cylinder { material, .. }
            | CompiledPartKind::Ellipsoid { material, .. } => material == m,
            CompiledPartKind::BoatHull { hull_material, trim_material, deck_material, .. } => {
                hull_material == m && trim_material == m && deck_material == m
            }
        }
    }

    fn accumulate_material_bounds(&self, boxes: &mut [Option<Aabb>; MAX_MATERIALS]) {
        if self.cutout {
            return;
        }
        let mut add = |m: u8| {
            let slot = &mut boxes[usize::from(m)];
            *slot = Some(match *slot {
                None => self.local_bounds,
                Some(prev) => prev.union(&self.local_bounds),
            });
        };
        match self.kind {
            CompiledPartKind::Cuboid { material, .. }
            | CompiledPartKind::RotatedBox { material, .. }
            | CompiledPartKind::Cylinder { material, .. }
            | CompiledPartKind::Ellipsoid { material, .. } => add(material),
            CompiledPartKind::BoatHull { hull_material, trim_material, deck_material, .. } => {
                add(hull_material);
                add(trim_material);
                add(deck_material);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn boat_hull_material(
    p: [f64; 3],
    half_len: f64,
    half_beam: f64,
    depth_m: f64,
    sheer_m: f64,
    keel_m: f64,
    hull_material: u8,
    trim_material: u8,
    deck_material: u8,
) -> Option<u8> {
    let u = p[1] / half_len;
    if !(-1.0..=1.0).contains(&u) {
        return None;
    }
    let ax = p[0].abs();
    let z = p[2];
    if z < 0.0 {
        return None;
    }

    // Half-beam planform: pointed bow at u = +1, tapered transom stern at u = -1.
    let planform = if u >= 0.0 {
        ((1.0 - u) * (1.0 + 0.6 * u)).max(0.0).sqrt()
    } else {
        let s = -u;
        (1.0 - 0.62 * s * s).max(0.0)
    };
    let half_b = half_beam * planform;

    // Sheerline & rocker curve.
    let z_bottom = keel_m + 0.28 * depth_m * u * u;
    let sheer_curve = 0.65 * u * u + 0.35 * u.max(0.0);
    let z_sheer = keel_m + depth_m + sheer_m * sheer_curve;
    if z > z_sheer + 0.06 {
        return None;
    }

    // Keel fin along centreline below hull bottom.
    if z < z_bottom {
        let keel_half_t = (0.06 * half_beam).max(0.08);
        if ax <= keel_half_t && (-0.90..=0.92).contains(&u) {
            return Some(hull_material);
        }
        return None;
    }

    let h_span = (z_sheer - z_bottom).max(1.0e-3);
    let v = ((z - z_bottom) / h_span).clamp(0.0, 1.0);
    // Flared V-bottom / chine cross-section.
    let half_w = half_b * (0.28 + 0.72 * v.sqrt());
    let t_wall = (0.18 * half_beam).clamp(0.14, 0.32);

    // Gunwale / rubbing-strake trim along the sheer rim.
    if z >= z_sheer - 0.16 && ax >= (half_w - t_wall * 1.05).max(0.0) && ax <= half_w + 0.05 {
        return Some(trim_material);
    }

    if ax > half_w || z > z_sheer {
        return None;
    }

    let z_deck = z_bottom + 0.38 * h_span;
    let in_cockpit_u = u > -0.68 && u < 0.55;

    // Foredeck & stern deck planks.
    if !in_cockpit_u && z >= z_sheer - t_wall {
        return Some(deck_material);
    }

    // Hollow cockpit above floorboards (`z > z_deck`) inside inner hull wall.
    let inner_w = (half_w - t_wall).max(0.0);
    if in_cockpit_u && ax < inner_w {
        if z > z_deck {
            return None;
        }
        if z >= z_deck - 0.14 {
            return Some(deck_material);
        }
    }

    Some(hull_material)
}

/// A compiled multi-part prefab in its local ground-plinth frame.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledPrefab {
    /// Parts in evaluation order (`cutout` carves out parts before it).
    pub parts: Vec<CompiledPrefabPart>,
    part_bounds: Vec<Aabb>,
    local_bounds: Aabb,
    materials: Vec<u8>,
    material_local_bounds: Vec<(u8, Aabb)>,
    material_slots: [u16; MAX_MATERIALS],
    material_parts: Vec<Vec<usize>>,
    occluders_after: Vec<Vec<usize>>,
    max_solid_box_min_dim: f64,
}

impl CompiledPrefab {
    /// Compiles `parts` into a bounding-volume-accelerated local prefab.
    #[must_use]
    pub fn new(parts: Vec<CompiledPrefabPart>) -> Self {
        let part_bounds: Vec<Aabb> = parts.iter().map(|p| *p.bounds()).collect();
        let local_bounds = parts
            .iter()
            .filter(|p| !p.cutout)
            .map(|p| *p.bounds())
            .reduce(|a, b| a.union(&b))
            .unwrap_or_else(|| Aabb::new(Vec3::ZERO, Vec3::ZERO));
        let mut mat_boxes: [Option<Aabb>; MAX_MATERIALS] = [None; MAX_MATERIALS];
        for part in &parts {
            part.accumulate_material_bounds(&mut mat_boxes);
        }
        let mut materials = Vec::new();
        let mut material_local_bounds = Vec::new();
        let mut material_slots = [u16::MAX; MAX_MATERIALS];
        for (m, boxed) in mat_boxes.into_iter().enumerate() {
            if let Some(b) = boxed {
                let slot = materials.len() as u16;
                let m_u8 = m as u8;
                material_slots[m] = slot;
                materials.push(m_u8);
                material_local_bounds.push((m_u8, b));
            }
        }
        let mut material_parts = vec![Vec::new(); materials.len()];
        for (idx, part) in parts.iter().enumerate() {
            if part.cutout {
                continue;
            }
            match part.kind {
                CompiledPartKind::Cuboid { material, .. }
                | CompiledPartKind::RotatedBox { material, .. }
                | CompiledPartKind::Cylinder { material, .. }
                | CompiledPartKind::Ellipsoid { material, .. } => {
                    let slot = material_slots[usize::from(material)];
                    if slot != u16::MAX {
                        material_parts[usize::from(slot)].push(idx);
                    }
                }
                CompiledPartKind::BoatHull { hull_material, trim_material, deck_material, .. } => {
                    for (k, m) in [hull_material, trim_material, deck_material].into_iter().enumerate() {
                        if (k == 1 && m == hull_material)
                            || (k == 2 && (m == hull_material || m == trim_material))
                        {
                            continue;
                        }
                        let slot = material_slots[usize::from(m)];
                        if slot != u16::MAX {
                            material_parts[usize::from(slot)].push(idx);
                        }
                    }
                }
            }
        }
        let mut occluders_after = vec![Vec::new(); parts.len()];
        for (i, part) in parts.iter().enumerate() {
            if part.cutout {
                continue;
            }
            let single_mat = match part.kind {
                CompiledPartKind::Cuboid { material, .. }
                | CompiledPartKind::RotatedBox { material, .. }
                | CompiledPartKind::Cylinder { material, .. }
                | CompiledPartKind::Ellipsoid { material, .. } => Some(material),
                CompiledPartKind::BoatHull { .. } => None,
            };
            let b_i = &part_bounds[i];
            let list = &mut occluders_after[i];
            for (j, later) in parts.iter().enumerate().skip(i + 1) {
                if !part_bounds[j].overlaps(b_i) {
                    continue;
                }
                let can_interfere = match single_mat {
                    Some(m_i) => later.cutout || !later.only_material(m_i),
                    None => true,
                };
                if can_interfere {
                    list.push(j);
                }
            }
        }
        let mut max_solid_box_min_dim = 0.0_f64;
        for part in &parts {
            if part.cutout {
                continue;
            }
            let min_dim = match part.kind {
                CompiledPartKind::Cuboid { min, max, .. } => {
                    (max[0] - min[0]).min(max[1] - min[1]).min(max[2] - min[2])
                }
                CompiledPartKind::RotatedBox { half, .. } => 2.0 * half[0].min(half[1]).min(half[2]),
                _ => 0.0,
            };
            max_solid_box_min_dim = max_solid_box_min_dim.max(min_dim);
        }
        Self {
            parts,
            part_bounds,
            local_bounds,
            materials,
            material_local_bounds,
            material_slots,
            material_parts,
            occluders_after,
            max_solid_box_min_dim,
        }
    }

    #[inline]
    fn parts_for_material(&self, material: u8) -> &[usize] {
        let slot = self.material_slots[usize::from(material)];
        if slot == u16::MAX { &[] } else { &self.material_parts[usize::from(slot)] }
    }

    /// Conservative local AABB of all solid parts.
    #[must_use]
    pub const fn local_bounds(&self) -> Aabb {
        self.local_bounds
    }

    /// Distinct resolved solid world material indices referenced by this prefab.
    #[must_use]
    pub fn materials(&self) -> &[u8] {
        &self.materials
    }

    /// Conservative per-material local AABBs, sorted by material index.
    #[must_use]
    pub fn material_local_bounds(&self) -> &[(u8, Aabb)] {
        &self.material_local_bounds
    }

    /// Evaluates `local_p`, returning the winning `(world_material, part_index)` after applying
    /// sequential `cutout` carvings.
    #[must_use]
    pub fn eval_local(&self, local_p: Vec3) -> Option<(u8, usize)> {
        if !aabb_contains(&self.local_bounds, local_p) {
            return None;
        }
        for idx in (0..self.part_bounds.len()).rev() {
            if !aabb_contains(&self.part_bounds[idx], local_p) {
                continue;
            }
            let part = &self.parts[idx];
            if let Some(mat) = part.contains(local_p) {
                return if part.cutout { None } else { Some((mat, idx)) };
            }
        }
        None
    }
}

static NEXT_PREFAB_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

fn transform_aabb(lb: &Aabb, pos: Vec3, sin_yaw: f64, cos_yaw: f64, scale: f64) -> Aabb {
    let lc = lb.centre();
    let lh = lb.size() * 0.5;
    let wc = Vec3::new(
        pos.x + (cos_yaw * lc.x - sin_yaw * lc.y) * scale,
        pos.y + (sin_yaw * lc.x + cos_yaw * lc.y) * scale,
        pos.z + lc.z * scale,
    );
    let wh = Vec3::new(
        (cos_yaw.abs() * lh.x + sin_yaw.abs() * lh.y) * scale,
        (sin_yaw.abs() * lh.x + cos_yaw.abs() * lh.y) * scale,
        lh.z * scale,
    );
    Aabb::new(wc - wh, wc + wh)
}

#[derive(Clone, Copy)]
struct LocalBoxGeom {
    lc: Vec3,
    hs: [f64; 3],
    u0: [f64; 3],
    u1: [f64; 3],
    local_box: Aabb,
    corners: [Vec3; 8],
    pad: f64,
    might_be_inside: bool,
}

#[derive(Clone, Copy)]
struct CoverGeomSlot {
    id: u64,
    box_bits: [u64; 6],
    geom: LocalBoxGeom,
}

/// Placed prefab instance compiled into world space, implementing [`Solid`].
#[derive(Clone, Debug)]
pub struct PrefabInstanceSolid {
    id: u64,
    prefab: Arc<CompiledPrefab>,
    position: Vec3,
    sin_yaw: f64,
    cos_yaw: f64,
    scale: f64,
    inv_scale: f64,
    world_bounds: Aabb,
    material_bounds: Vec<(u8, Aabb)>,
}

impl PartialEq for PrefabInstanceSolid {
    fn eq(&self, other: &Self) -> bool {
        self.prefab == other.prefab
            && self.position == other.position
            && self.sin_yaw == other.sin_yaw
            && self.cos_yaw == other.cos_yaw
            && self.scale == other.scale
            && self.inv_scale == other.inv_scale
            && self.world_bounds == other.world_bounds
            && self.material_bounds == other.material_bounds
    }
}

fn aabb_contains_aabb(outer: &Aabb, inner: &Aabb) -> bool {
    outer.lo.x <= inner.lo.x
        && outer.hi.x >= inner.hi.x
        && outer.lo.y <= inner.lo.y
        && outer.hi.y >= inner.hi.y
        && outer.lo.z <= inner.lo.z
        && outer.hi.z >= inner.hi.z
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dist2_point_to_obb(p: [f64; 3], lc: Vec3, hs: [f64; 3], u0: [f64; 3], u1: [f64; 3]) -> f64 {
    let d = [p[0] - lc.x, p[1] - lc.y, p[2] - lc.z];
    let px = d[0] * u0[0] + d[1] * u0[1];
    let py = d[0] * u1[0] + d[1] * u1[1];
    let qx = (px.abs() - hs[0]).max(0.0);
    let qy = (py.abs() - hs[1]).max(0.0);
    let qz = (d[2].abs() - hs[2]).max(0.0);
    qx * qx + qy * qy + qz * qz
}

fn obb_overlaps_rotated_box(
    lc: Vec3,
    hs: [f64; 3],
    a_axes: [[f64; 3]; 3],
    centre: [f64; 3],
    half: [f64; 3],
    b_axes: [[f64; 3]; 3],
) -> bool {
    let t = [centre[0] - lc.x, centre[1] - lc.y, centre[2] - lc.z];
    let mut r_mat = [[0.0; 3]; 3];
    let mut abs_r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let v = dot3(a_axes[i], b_axes[j]);
            r_mat[i][j] = v;
            abs_r[i][j] = v.abs() + 1.0e-12;
        }
    }
    let ta = [dot3(t, a_axes[0]), dot3(t, a_axes[1]), dot3(t, a_axes[2])];
    for i in 0..3 {
        let ra = hs[i];
        let rb = half[0] * abs_r[i][0] + half[1] * abs_r[i][1] + half[2] * abs_r[i][2];
        if ta[i].abs() > ra + rb {
            return false;
        }
    }
    for j in 0..3 {
        let ra = hs[0] * abs_r[0][j] + hs[1] * abs_r[1][j] + hs[2] * abs_r[2][j];
        let rb = half[j];
        if dot3(t, b_axes[j]).abs() > ra + rb {
            return false;
        }
    }
    for j in 0..3 {
        let j1 = (j + 1) % 3;
        let j2 = (j + 2) % 3;
        let ra0 = hs[1] * abs_r[2][j] + hs[2] * abs_r[1][j];
        let rb0 = half[j1] * abs_r[0][j2] + half[j2] * abs_r[0][j1];
        if (ta[2] * r_mat[1][j] - ta[1] * r_mat[2][j]).abs() > ra0 + rb0 {
            return false;
        }
        let ra1 = hs[0] * abs_r[2][j] + hs[2] * abs_r[0][j];
        let rb1 = half[j1] * abs_r[1][j2] + half[j2] * abs_r[1][j1];
        if (ta[0] * r_mat[2][j] - ta[2] * r_mat[0][j]).abs() > ra1 + rb1 {
            return false;
        }
        let ra2 = hs[0] * abs_r[1][j] + hs[1] * abs_r[0][j];
        let rb2 = half[j1] * abs_r[2][j2] + half[j2] * abs_r[2][j1];
        if (ta[1] * r_mat[0][j] - ta[0] * r_mat[1][j]).abs() > ra2 + rb2 {
            return false;
        }
    }
    true
}

fn obb_overlaps_part(
    lc: Vec3,
    hs: [f64; 3],
    u0: [f64; 3],
    u1: [f64; 3],
    local_box: &Aabb,
    part: &CompiledPrefabPart,
) -> bool {
    if !part.bounds().overlaps(local_box) {
        return false;
    }
    match part.kind {
        CompiledPartKind::Cuboid { min, max, .. } => {
            let cc = [0.5 * (min[0] + max[0]) - lc.x, 0.5 * (min[1] + max[1]) - lc.y];
            let ch = [0.5 * (max[0] - min[0]), 0.5 * (max[1] - min[1])];
            let d0 = (cc[0] * u0[0] + cc[1] * u0[1]).abs();
            let d1 = (cc[0] * u1[0] + cc[1] * u1[1]).abs();
            d0 <= hs[0] + ch[0] * u0[0].abs() + ch[1] * u0[1].abs()
                && d1 <= hs[1] + ch[0] * u1[0].abs() + ch[1] * u1[1].abs()
        }
        CompiledPartKind::RotatedBox { centre, half, rot_cols, .. } => {
            obb_overlaps_rotated_box(lc, hs, [u0, u1, [0.0, 0.0, 1.0]], centre, half, rot_cols)
        }
        CompiledPartKind::Cylinder { p0, ab, len2, inv_len2, r0, r1, .. } => {
            if inv_len2 == 0.0 {
                let r = r0.max(r1);
                return dist2_point_to_obb(p0, lc, hs, u0, u1) <= r * r;
            }
            if ab[0] == 0.0 && ab[1] == 0.0 {
                let z0 = p0[2];
                let z1 = z0 + ab[2];
                let za = z0.min(z1).max(local_box.lo.z);
                let zb = z0.max(z1).min(local_box.hi.z);
                if za > zb {
                    return false;
                }
                let ta = ((za - z0) / ab[2]).clamp(0.0, 1.0);
                let tb = ((zb - z0) / ab[2]).clamp(0.0, 1.0);
                let r_max = (r0 + ta * (r1 - r0)).max(r0 + tb * (r1 - r0));
                let dx = p0[0] - lc.x;
                let dy = p0[1] - lc.y;
                let px = dx * u0[0] + dy * u0[1];
                let py = dx * u1[0] + dy * u1[1];
                let qx = (px.abs() - hs[0]).max(0.0);
                let qy = (py.abs() - hs[1]).max(0.0);
                return qx * qx + qy * qy <= r_max * r_max;
            }
            let d_c = (lc.x - p0[0]) * ab[0] + (lc.y - p0[1]) * ab[1] + (lc.z - p0[2]) * ab[2];
            let d_ext = hs[0] * (u0[0] * ab[0] + u0[1] * ab[1]).abs()
                + hs[1] * (u1[0] * ab[0] + u1[1] * ab[1]).abs()
                + hs[2] * ab[2].abs();
            let mut a = ((d_c - d_ext) * inv_len2).clamp(0.0, 1.0);
            let mut b = ((d_c + d_ext) * inv_len2).clamp(0.0, 1.0);
            if a > b {
                return false;
            }
            let r_max = (r0 + a * (r1 - r0)).max(r0 + b * (r1 - r0));
            let eval = |t: f64| {
                let q = [p0[0] + t * ab[0], p0[1] + t * ab[1], p0[2] + t * ab[2]];
                dist2_point_to_obb(q, lc, hs, u0, u1)
            };
            const PHI: f64 = 0.618_033_988_749_894_9;
            let mut x1 = b - PHI * (b - a);
            let mut x2 = a + PHI * (b - a);
            let mut f1 = eval(x1);
            let mut f2 = eval(x2);
            for _ in 0..16 {
                if f1 <= f2 {
                    b = x2;
                    x2 = x1;
                    f2 = f1;
                    x1 = b - PHI * (b - a);
                    f1 = eval(x1);
                } else {
                    a = x1;
                    x1 = x2;
                    f1 = f2;
                    x2 = a + PHI * (b - a);
                    f2 = eval(x2);
                }
            }
            let mid = 0.5 * (a + b);
            let d_min = eval(mid).min(f1).min(f2).sqrt();
            let slack = 0.5 * (b - a) * len2.sqrt();
            d_min <= r_max + slack
        }
        CompiledPartKind::Ellipsoid { centre, inv_radii, .. } => {
            let dx = ((centre[0] - local_box.hi.x).max(local_box.lo.x - centre[0])).max(0.0) * inv_radii[0];
            let dy = ((centre[1] - local_box.hi.y).max(local_box.lo.y - centre[1])).max(0.0) * inv_radii[1];
            let dz = ((centre[2] - local_box.hi.z).max(local_box.lo.z - centre[2])).max(0.0) * inv_radii[2];
            dx * dx + dy * dy + dz * dz <= 1.0
        }
        CompiledPartKind::BoatHull { .. } => true,
    }
}

fn part_strictly_contains_obb(
    part: &CompiledPrefabPart,
    local_box: &Aabb,
    corners: &[Vec3; 8],
    pad: f64,
) -> bool {
    match part.kind {
        CompiledPartKind::Cuboid { min, max, .. } => {
            min[0] + pad <= local_box.lo.x
                && local_box.hi.x <= max[0] - pad
                && min[1] + pad <= local_box.lo.y
                && local_box.hi.y <= max[1] - pad
                && min[2] + pad <= local_box.lo.z
                && local_box.hi.z <= max[2] - pad
        }
        CompiledPartKind::RotatedBox { centre, half, rot_cols, .. } => {
            let hx = half[0] - pad;
            let hy = half[1] - pad;
            let hz = half[2] - pad;
            if hx <= 0.0 || hy <= 0.0 || hz <= 0.0 {
                return false;
            }
            corners.iter().all(|&pt| {
                let q = [pt.x - centre[0], pt.y - centre[1], pt.z - centre[2]];
                let lx = rot_cols[0][0] * q[0] + rot_cols[0][1] * q[1] + rot_cols[0][2] * q[2];
                let ly = rot_cols[1][0] * q[0] + rot_cols[1][1] * q[1] + rot_cols[1][2] * q[2];
                let lz = rot_cols[2][0] * q[0] + rot_cols[2][1] * q[1] + rot_cols[2][2] * q[2];
                lx.abs() <= hx && ly.abs() <= hy && lz.abs() <= hz
            })
        }
        CompiledPartKind::Cylinder { .. }
        | CompiledPartKind::Ellipsoid { .. }
        | CompiledPartKind::BoatHull { .. } => false,
    }
}

impl PrefabInstanceSolid {
    /// Compiles an instance placed at `position`, rotated by `yaw_deg` around `+Z` (counter-clockwise
    /// from `+Y` North), and uniformly scaled by `scale`.
    #[must_use]
    pub fn new(prefab: Arc<CompiledPrefab>, position: [f64; 3], yaw_deg: f64, scale: f64) -> Self {
        let (sin_yaw, cos_yaw) = sin_cos_turns(yaw_deg / 360.0);
        let pos = Vec3::from_array(position);
        let world_bounds = transform_aabb(&prefab.local_bounds(), pos, sin_yaw, cos_yaw, scale);
        let material_bounds = prefab
            .material_local_bounds()
            .iter()
            .map(|&(m, lb)| (m, transform_aabb(&lb, pos, sin_yaw, cos_yaw, scale)))
            .collect();
        let inv_scale = 1.0 / scale;
        let id = NEXT_PREFAB_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        Self { id, prefab, position: pos, sin_yaw, cos_yaw, scale, inv_scale, world_bounds, material_bounds }
    }

    /// Underlying shared [`CompiledPrefab`].
    #[must_use]
    pub const fn compiled(&self) -> &Arc<CompiledPrefab> {
        &self.prefab
    }

    /// Transforms a world point `p` into this instance's local prefab frame.
    #[must_use]
    pub fn world_to_local(&self, p: Vec3) -> Vec3 {
        let dx = p.x - self.position.x;
        let dy = p.y - self.position.y;
        let dz = p.z - self.position.z;
        Vec3::new(
            (self.cos_yaw * dx + self.sin_yaw * dy) * self.inv_scale,
            (-self.sin_yaw * dx + self.cos_yaw * dy) * self.inv_scale,
            dz * self.inv_scale,
        )
    }

    /// Evaluates `(world_material, sway_weight)` at world point `p`.
    #[must_use]
    pub fn eval_world(&self, p: Vec3) -> Option<(u8, Option<f32>)> {
        if !aabb_contains(&self.world_bounds, p) {
            return None;
        }
        type EvalCacheSlot = Cell<(u64, [u64; 3], Option<(u8, Option<f32>)>)>;
        thread_local! {
            static EVAL_CACHE: [EvalCacheSlot; 8] =
                const { [const { Cell::new((0, [0; 3], None)) }; 8] };
        }
        let bits = [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
        let slot = (self.id as usize) & 7;
        if let Some(hit) = EVAL_CACHE.with(|c| {
            let (id, kbits, val) = c[slot].get();
            (id == self.id && kbits == bits).then_some(val)
        }) {
            return hit;
        }
        let lp = self.world_to_local(p);
        let res = self.prefab.eval_local(lp).map(|(mat, idx)| (mat, self.prefab.parts[idx].sway_weight(lp)));
        EVAL_CACHE.with(|c| c[slot].set((self.id, bits, res)));
        res
    }

    /// Evaluates only the winning world material at world point `p`, skipping `sway_weight`
    /// computation (used by static chunk/brick voxelisation and `Solid::contains`).
    #[must_use]
    pub fn eval_world_material(&self, p: Vec3) -> Option<u8> {
        if !aabb_contains(&self.world_bounds, p) {
            return None;
        }
        type EvalMatCacheSlot = Cell<(u64, [u64; 3], Option<u8>)>;
        thread_local! {
            static EVAL_MAT_CACHE: [EvalMatCacheSlot; 8] =
                const { [const { Cell::new((0, [0; 3], None)) }; 8] };
        }
        let bits = [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
        let slot = (self.id as usize) & 7;
        if let Some(hit) = EVAL_MAT_CACHE.with(|c| {
            let (id, kbits, val) = c[slot].get();
            (id == self.id && kbits == bits).then_some(val)
        }) {
            return hit;
        }
        let lp = self.world_to_local(p);
        let res = self.prefab.eval_local(lp).map(|(mat, _)| mat);
        EVAL_MAT_CACHE.with(|c| c[slot].set((self.id, bits, res)));
        res
    }

    /// Resolved world material index at world point `p`, if occupied.
    #[must_use]
    pub fn material_at(&self, p: Vec3) -> Option<u8> {
        self.eval_world_material(p)
    }

    /// Sway weight in `[0.0, 1.0]` at world point `p`, if `p` falls inside a swaying part.
    #[must_use]
    pub fn sway_weight_at(&self, p: Vec3) -> Option<f32> {
        self.eval_world(p).and_then(|(_, w)| w)
    }

    /// Distinct solid material indices used by this instance.
    #[must_use]
    pub fn materials(&self) -> &[u8] {
        self.prefab.materials()
    }

    /// Tight world-space AABB for `material` inside this instance, if used.
    #[must_use]
    pub fn material_bounds(&self, material: u8) -> Option<Aabb> {
        self.material_bounds.iter().find(|&&(m, _)| m == material).map(|&(_, b)| b)
    }

    /// Tight world-space AABBs per material inside this instance.
    #[must_use]
    pub fn all_material_bounds(&self) -> &[(u8, Aabb)] {
        &self.material_bounds
    }

    fn local_box_geom(&self, b: &Aabb) -> LocalBoxGeom {
        let box_bits = [
            b.lo.x.to_bits(),
            b.lo.y.to_bits(),
            b.lo.z.to_bits(),
            b.hi.x.to_bits(),
            b.hi.y.to_bits(),
            b.hi.z.to_bits(),
        ];
        let slot = (self.id as usize).wrapping_add((box_bits[0] ^ box_bits[1] ^ box_bits[5]) as usize) & 15;
        thread_local! {
            static COVER_GEOM_CACHE: std::cell::RefCell<[Option<CoverGeomSlot>; 16]> =
                const { std::cell::RefCell::new([const { None }; 16]) };
        }
        if let Some(hit) = COVER_GEOM_CACHE
            .with(|c| c.borrow()[slot].filter(|e| e.id == self.id && e.box_bits == box_bits).map(|e| e.geom))
        {
            return hit;
        }
        let c = b.centre() - self.position;
        let h = b.size() * 0.5;
        let lc = Vec3::new(
            (self.cos_yaw * c.x + self.sin_yaw * c.y) * self.inv_scale,
            (-self.sin_yaw * c.x + self.cos_yaw * c.y) * self.inv_scale,
            c.z * self.inv_scale,
        );
        let world_mag = b.lo.length().max(b.hi.length()).max(self.position.length());
        let pad = 1.0e-11 * (lc.length() + h.length() * self.inv_scale + 1.0)
            + 16.0 * f64::EPSILON * world_mag * self.inv_scale;
        let hs = [h.x * self.inv_scale + pad, h.y * self.inv_scale + pad, h.z * self.inv_scale + pad];
        let u0 = [self.cos_yaw, -self.sin_yaw, 0.0];
        let u1 = [self.sin_yaw, self.cos_yaw, 0.0];
        let lh = Vec3::new(
            self.cos_yaw.abs() * h.x * self.inv_scale
                + self.sin_yaw.abs() * h.y * self.inv_scale
                + (self.cos_yaw.abs() + self.sin_yaw.abs()) * pad,
            self.sin_yaw.abs() * h.x * self.inv_scale
                + self.cos_yaw.abs() * h.y * self.inv_scale
                + (self.cos_yaw.abs() + self.sin_yaw.abs()) * pad,
            h.z * self.inv_scale + pad,
        );
        let local_box = Aabb::new(lc - lh, lc + lh);
        let ux = Vec3::from_array(u0) * hs[0];
        let uy = Vec3::from_array(u1) * hs[1];
        let uz = Vec3::new(0.0, 0.0, hs[2]);
        let corners = [
            lc - ux - uy - uz,
            lc + ux - uy - uz,
            lc - ux + uy - uz,
            lc + ux + uy - uz,
            lc - ux - uy + uz,
            lc + ux - uy + uz,
            lc - ux + uy + uz,
            lc + ux + uy + uz,
        ];
        let world_contains_b = aabb_contains_aabb(&self.world_bounds, b);
        let b_size = b.size();
        let min_b_local = b_size.x.min(b_size.y).min(b_size.z) * self.inv_scale;
        let might_be_inside = world_contains_b && min_b_local <= self.prefab.max_solid_box_min_dim;
        let geom = LocalBoxGeom { lc, hs, u0, u1, local_box, corners, pad, might_be_inside };
        COVER_GEOM_CACHE.with(|c| {
            c.borrow_mut()[slot] = Some(CoverGeomSlot { id: self.id, box_bits, geom });
        });
        geom
    }

    /// Conservative spatial cover of world box `b` for `material` inside this instance alone.
    ///
    /// Returns [`Cover::Inside`] only when every point in `b` provably evaluates to `material`
    /// without later cutouts or different-material parts intersecting `b`.
    #[must_use]
    pub fn cover_material(&self, b: &Aabb, material: u8) -> Cover {
        if !self.material_bounds(material).is_some_and(|mb| mb.overlaps(b)) {
            return Cover::Outside;
        }
        let part_indices = self.prefab.parts_for_material(material);
        if part_indices.is_empty() {
            return Cover::Outside;
        }
        let LocalBoxGeom { lc, hs, u0, u1, local_box, corners, pad, might_be_inside } =
            self.local_box_geom(b);
        let parts = &self.prefab.parts;
        let mut any_mixed = false;
        for &idx in part_indices {
            let part = &parts[idx];
            if !obb_overlaps_part(lc, hs, u0, u1, &local_box, part) {
                continue;
            }
            let can_be_inside =
                might_be_inside && part_strictly_contains_obb(part, &local_box, &corners, pad);
            let mut occluded = false;
            let mut any_later_interference = false;
            for &j in &self.prefab.occluders_after[idx] {
                let later = &parts[j];
                if !(later.cutout || !later.only_material(material)) {
                    continue;
                }
                if (later.cutout || !later.uses_material(material))
                    && !matches!(later.kind, CompiledPartKind::BoatHull { .. })
                    && aabb_contains_aabb(later.bounds(), &local_box)
                    && corners.iter().all(|&pt| later.contains(pt).is_some())
                {
                    occluded = true;
                    break;
                }
                if can_be_inside
                    && !any_later_interference
                    && obb_overlaps_part(lc, hs, u0, u1, &local_box, later)
                {
                    any_later_interference = true;
                }
            }
            if occluded {
                continue;
            }
            if can_be_inside && !any_later_interference {
                return Cover::Inside;
            }
            if !might_be_inside {
                return Cover::Mixed;
            }
            any_mixed = true;
        }
        if any_mixed { Cover::Mixed } else { Cover::Outside }
    }

    /// Whether any non-cutout part of `material` intersects `b` without being wholly occluded or
    /// carved away by a later part in the prefab.
    #[must_use]
    pub fn overlaps_material(&self, b: &Aabb, material: u8) -> bool {
        self.cover_material(b, material) != Cover::Outside
    }

    /// Uniform placement scale.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

impl Solid for PrefabInstanceSolid {
    fn bounds(&self) -> Aabb {
        self.world_bounds
    }

    fn contains(&self, p: Vec3) -> bool {
        self.eval_world_material(p).is_some()
    }

    fn cover(&self, b: &Aabb) -> Cover {
        if self.world_bounds.overlaps(b) { Cover::Mixed } else { Cover::Outside }
    }
}

fn tile_coord(x: f64, tile_size: f64) -> i32 {
    let t = (x / tile_size).floor();
    if t >= f64::from(i32::MAX) {
        i32::MAX
    } else if t <= f64::from(i32::MIN) {
        i32::MIN
    } else {
        t as i32
    }
}

#[derive(Clone, Debug, PartialEq)]
enum TileStorage {
    Dense { ox: i32, oy: i32, nx: usize, ny: usize, ranges: Vec<(u32, u32)>, pool: Vec<usize> },
    Sparse(BTreeMap<(i32, i32), Vec<usize>>),
}

impl TileStorage {
    fn get(&self, tx: i32, ty: i32) -> &[usize] {
        match self {
            Self::Dense { ox, oy, nx, ny, ranges, pool } => {
                let dx = i64::from(tx) - i64::from(*ox);
                let dy = i64::from(ty) - i64::from(*oy);
                if dx < 0 || dy < 0 || dx >= *nx as i64 || dy >= *ny as i64 {
                    return &[];
                }
                let (start, len) = ranges[dy as usize * *nx + dx as usize];
                &pool[start as usize..(start + len) as usize]
            }
            Self::Sparse(map) => map.get(&(tx, ty)).map_or(&[], Vec::as_slice),
        }
    }
}

/// 2-D spatial tile index over all [`PrefabInstanceSolid`]s in a world.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefabSpatialIndex {
    instances: Vec<Arc<PrefabInstanceSolid>>,
    tile_size: f64,
    tiles: TileStorage,
    material_bounds: Vec<(u8, Aabb)>,
    extent: Option<Aabb>,
}

const MAX_DENSE_TILES: i64 = 65_536;

impl PrefabSpatialIndex {
    /// Indexes `instances` into a `PREFAB_TILE_SIZE_M` 2-D tile grid.
    #[must_use]
    pub fn new(instances: Vec<Arc<PrefabInstanceSolid>>) -> Self {
        let tile_size = PREFAB_TILE_SIZE_M;
        let mut tiles_map: BTreeMap<(i32, i32), Vec<usize>> = BTreeMap::new();
        let mut mat_boxes: [Option<Aabb>; MAX_MATERIALS] = [None; MAX_MATERIALS];
        let mut extent: Option<Aabb> = None;

        for (idx, inst) in instances.iter().enumerate() {
            let b = inst.bounds();
            extent = Some(match extent {
                None => b,
                Some(e) => e.union(&b),
            });
            for &(m, mb) in inst.all_material_bounds() {
                let slot = &mut mat_boxes[usize::from(m)];
                *slot = Some(match *slot {
                    None => mb,
                    Some(prev) => prev.union(&mb),
                });
            }
            let tx0 = tile_coord(b.lo.x, tile_size);
            let tx1 = tile_coord(b.hi.x, tile_size);
            let ty0 = tile_coord(b.lo.y, tile_size);
            let ty1 = tile_coord(b.hi.y, tile_size);
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    tiles_map.entry((tx, ty)).or_default().push(idx);
                }
            }
        }
        let mut material_bounds = Vec::new();
        for (m, boxed) in mat_boxes.into_iter().enumerate() {
            if let Some(b) = boxed {
                material_bounds.push((m as u8, b));
            }
        }
        let tiles = if let Some(ext) = extent {
            let ox = tile_coord(ext.lo.x, tile_size);
            let tx1 = tile_coord(ext.hi.x, tile_size);
            let oy = tile_coord(ext.lo.y, tile_size);
            let ty1 = tile_coord(ext.hi.y, tile_size);
            let nx_i = (i64::from(tx1) - i64::from(ox) + 1).max(0);
            let ny_i = (i64::from(ty1) - i64::from(oy) + 1).max(0);
            if nx_i > 0 && ny_i > 0 && nx_i.saturating_mul(ny_i) <= MAX_DENSE_TILES {
                let (nx, ny) = (nx_i as usize, ny_i as usize);
                let mut ranges = vec![(0u32, 0u32); nx * ny];
                let total: usize = tiles_map.values().map(Vec::len).sum();
                let mut pool = Vec::with_capacity(total);
                for ((tx, ty), list) in tiles_map {
                    let dx = (i64::from(tx) - i64::from(ox)) as usize;
                    let dy = (i64::from(ty) - i64::from(oy)) as usize;
                    let start = pool.len() as u32;
                    let len = list.len() as u32;
                    pool.extend_from_slice(&list);
                    ranges[dy * nx + dx] = (start, len);
                }
                TileStorage::Dense { ox, oy, nx, ny, ranges, pool }
            } else {
                TileStorage::Sparse(tiles_map)
            }
        } else {
            TileStorage::Sparse(tiles_map)
        };
        Self { instances, tile_size, tiles, material_bounds, extent }
    }

    /// Whether there are zero prefab instances.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    /// Union bounding box of all prefab instances, or `None` when empty.
    #[must_use]
    pub const fn extent(&self) -> Option<Aabb> {
        self.extent
    }

    /// All indexed prefab instances in precedence order.
    #[must_use]
    pub fn instances(&self) -> &[Arc<PrefabInstanceSolid>] {
        &self.instances
    }

    /// Distinct `(material, bounds)` pairs across all indexed prefab instances.
    #[must_use]
    pub fn material_bounds(&self) -> &[(u8, Aabb)] {
        &self.material_bounds
    }

    /// Evaluates the highest-precedence instance at world point `p`, returning
    /// `(world_material, sway_weight)`.
    #[must_use]
    pub fn eval_at(&self, p: Vec3) -> Option<(u8, Option<f32>)> {
        let tx = tile_coord(p.x, self.tile_size);
        let ty = tile_coord(p.y, self.tile_size);
        let list = self.tiles.get(tx, ty);
        for &idx in list {
            if let Some(hit) = self.instances[idx].eval_world(p) {
                return Some(hit);
            }
        }
        None
    }

    /// Evaluates only the winning world material at world point `p`, skipping `sway_weight`.
    #[must_use]
    pub fn material_at(&self, p: Vec3) -> Option<u8> {
        let tx = tile_coord(p.x, self.tile_size);
        let ty = tile_coord(p.y, self.tile_size);
        let list = self.tiles.get(tx, ty);
        for &idx in list {
            if let Some(mat) = self.instances[idx].eval_world_material(p) {
                return Some(mat);
            }
        }
        None
    }

    /// Whether any instance (optionally restricted to using `material`) overlaps `boxed`.
    #[must_use]
    pub fn any_overlapping(&self, boxed: &Aabb, material: Option<u8>) -> bool {
        let Some(ext) = self.extent else { return false };
        if !ext.overlaps(boxed) {
            return false;
        }
        let query = if let Some(m) = material {
            let Some(&(_, mb)) = self.material_bounds.iter().find(|&&(mat, _)| mat == m) else {
                return false;
            };
            if !mb.overlaps(boxed) {
                return false;
            }
            Aabb::new(
                Vec3::new(
                    boxed.lo.x.max(ext.lo.x).max(mb.lo.x),
                    boxed.lo.y.max(ext.lo.y).max(mb.lo.y),
                    boxed.lo.z.max(ext.lo.z).max(mb.lo.z),
                ),
                Vec3::new(
                    boxed.hi.x.min(ext.hi.x).min(mb.hi.x),
                    boxed.hi.y.min(ext.hi.y).min(mb.hi.y),
                    boxed.hi.z.min(ext.hi.z).min(mb.hi.z),
                ),
            )
        } else {
            Aabb::new(
                Vec3::new(boxed.lo.x.max(ext.lo.x), boxed.lo.y.max(ext.lo.y), boxed.lo.z.max(ext.lo.z)),
                Vec3::new(boxed.hi.x.min(ext.hi.x), boxed.hi.y.min(ext.hi.y), boxed.hi.z.min(ext.hi.z)),
            )
        };
        let tx0 = tile_coord(query.lo.x, self.tile_size);
        let tx1 = tile_coord(query.hi.x, self.tile_size);
        let ty0 = tile_coord(query.lo.y, self.tile_size);
        let ty1 = tile_coord(query.hi.y, self.tile_size);
        if tx0 > tx1 || ty0 > ty1 {
            return false;
        }
        let nx = i64::from(tx1) - i64::from(tx0) + 1;
        let ny = i64::from(ty1) - i64::from(ty0) + 1;
        let matches_inst = |inst: &PrefabInstanceSolid| match material {
            None => inst.bounds().overlaps(boxed),
            Some(m) => inst.overlaps_material(boxed, m),
        };
        if nx.saturating_mul(ny) <= MAX_DIRECT_TILE_PROBES {
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    let list = self.tiles.get(tx, ty);
                    if !list.is_empty() && list.iter().any(|&idx| matches_inst(&self.instances[idx])) {
                        return true;
                    }
                }
            }
            false
        } else {
            self.instances.iter().any(|inst| matches_inst(inst))
        }
    }

    /// Conservative spatial cover of `boxed` for `material` across all indexed instances.
    #[must_use]
    pub fn cover_material(&self, boxed: &Aabb, material: u8) -> Cover {
        let Some(ext) = self.extent else { return Cover::Outside };
        if !ext.overlaps(boxed) {
            return Cover::Outside;
        }
        let Some(&(_, mb)) = self.material_bounds.iter().find(|&&(mat, _)| mat == material) else {
            return Cover::Outside;
        };
        if !mb.overlaps(boxed) {
            return Cover::Outside;
        }
        let query = Aabb::new(
            Vec3::new(
                boxed.lo.x.max(ext.lo.x).max(mb.lo.x),
                boxed.lo.y.max(ext.lo.y).max(mb.lo.y),
                boxed.lo.z.max(ext.lo.z).max(mb.lo.z),
            ),
            Vec3::new(
                boxed.hi.x.min(ext.hi.x).min(mb.hi.x),
                boxed.hi.y.min(ext.hi.y).min(mb.hi.y),
                boxed.hi.z.min(ext.hi.z).min(mb.hi.z),
            ),
        );
        let tx0 = tile_coord(query.lo.x, self.tile_size);
        let tx1 = tile_coord(query.hi.x, self.tile_size);
        let ty0 = tile_coord(query.lo.y, self.tile_size);
        let ty1 = tile_coord(query.hi.y, self.tile_size);
        if tx0 > tx1 || ty0 > ty1 {
            return Cover::Outside;
        }
        let nx = i64::from(tx1) - i64::from(tx0) + 1;
        let ny = i64::from(ty1) - i64::from(ty0) + 1;
        let check_inst = |idx: usize| -> Cover {
            match self.instances[idx].cover_material(boxed, material) {
                Cover::Outside => Cover::Outside,
                Cover::Mixed => Cover::Mixed,
                Cover::Inside => {
                    let shadowed = self.instances[..idx].iter().any(|prev| prev.bounds().overlaps(boxed));
                    if shadowed { Cover::Mixed } else { Cover::Inside }
                }
            }
        };
        if nx.saturating_mul(ny) <= MAX_DIRECT_TILE_PROBES {
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    let list = self.tiles.get(tx, ty);
                    for &idx in list {
                        let c = check_inst(idx);
                        if c != Cover::Outside {
                            return c;
                        }
                    }
                }
            }
            Cover::Outside
        } else {
            for idx in 0..self.instances.len() {
                let c = check_inst(idx);
                if c != Cover::Outside {
                    return c;
                }
            }
            Cover::Outside
        }
    }

    /// Builds per-material disjoint [`Solid`] slices restricted to instances overlapping `boxed`.
    /// Every point `p` and sub-box `b` inside `boxed` evaluates identically to the global index,
    /// without scanning distant instances or unrelated world materials.
    #[must_use]
    pub fn local_slices(&self, boxed: &Aabb) -> Vec<(PrefabLocalMaterialSolid, u8)> {
        let Some(ext) = self.extent else { return Vec::new() };
        if !ext.overlaps(boxed) {
            return Vec::new();
        }
        let query = Aabb::new(
            Vec3::new(boxed.lo.x.max(ext.lo.x), boxed.lo.y.max(ext.lo.y), boxed.lo.z.max(ext.lo.z)),
            Vec3::new(boxed.hi.x.min(ext.hi.x), boxed.hi.y.min(ext.hi.y), boxed.hi.z.min(ext.hi.z)),
        );
        let tx0 = tile_coord(query.lo.x, self.tile_size);
        let tx1 = tile_coord(query.hi.x, self.tile_size);
        let ty0 = tile_coord(query.lo.y, self.tile_size);
        let ty1 = tile_coord(query.hi.y, self.tile_size);
        if tx0 > tx1 || ty0 > ty1 {
            return Vec::new();
        }
        let nx = i64::from(tx1) - i64::from(tx0) + 1;
        let ny = i64::from(ty1) - i64::from(ty0) + 1;
        let mut local_instances: Vec<Arc<PrefabInstanceSolid>> = Vec::new();
        if nx == 1 && ny == 1 {
            let list = self.tiles.get(tx0, ty0);
            if list.is_empty() {
                return Vec::new();
            }
            for &idx in list {
                let inst = &self.instances[idx];
                if inst.bounds().overlaps(boxed) {
                    local_instances.push(Arc::clone(inst));
                }
            }
        } else if nx.saturating_mul(ny) <= MAX_DIRECT_TILE_PROBES {
            let mut candidate_ids: Vec<usize> = Vec::new();
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    candidate_ids.extend_from_slice(self.tiles.get(tx, ty));
                }
            }
            if candidate_ids.is_empty() {
                return Vec::new();
            }
            candidate_ids.sort_unstable();
            candidate_ids.dedup();
            for idx in candidate_ids {
                let inst = &self.instances[idx];
                if inst.bounds().overlaps(boxed) {
                    local_instances.push(Arc::clone(inst));
                }
            }
        } else {
            for inst in &self.instances {
                if inst.bounds().overlaps(boxed) {
                    local_instances.push(Arc::clone(inst));
                }
            }
        }
        if local_instances.is_empty() {
            return Vec::new();
        }
        let mut mat_boxes: [Option<Aabb>; MAX_MATERIALS] = [None; MAX_MATERIALS];
        for inst in &local_instances {
            for &(m, mb) in inst.all_material_bounds() {
                if mb.overlaps(boxed) {
                    let slot = &mut mat_boxes[usize::from(m)];
                    *slot = Some(match *slot {
                        None => mb,
                        Some(prev) => prev.union(&mb),
                    });
                }
            }
        }
        let shared: Arc<[Arc<PrefabInstanceSolid>]> = Arc::from(local_instances);
        let mut out = Vec::new();
        for (m, b_opt) in mat_boxes.into_iter().enumerate() {
            if let Some(bounds) = b_opt {
                let material = m as u8;
                out.push((
                    PrefabLocalMaterialSolid { instances: Arc::clone(&shared), material, bounds },
                    material,
                ));
            }
        }
        out
    }
}

/// Chunk- or brick-local [`Solid`] slice restricting [`PrefabSpatialIndex`] to only instances
/// overlapping that region in precedence order.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefabLocalMaterialSolid {
    instances: Arc<[Arc<PrefabInstanceSolid>]>,
    material: u8,
    bounds: Aabb,
}

impl Solid for PrefabLocalMaterialSolid {
    fn bounds(&self) -> Aabb {
        self.bounds
    }

    fn contains(&self, p: Vec3) -> bool {
        if !aabb_contains(&self.bounds, p) {
            return false;
        }
        for inst in self.instances.iter() {
            if let Some(m) = inst.eval_world_material(p) {
                return m == self.material;
            }
        }
        false
    }

    fn cover(&self, b: &Aabb) -> Cover {
        if !self.bounds.overlaps(b) {
            return Cover::Outside;
        }
        for (i, inst) in self.instances.iter().enumerate() {
            match inst.cover_material(b, self.material) {
                Cover::Outside => {}
                Cover::Mixed => return Cover::Mixed,
                Cover::Inside => {
                    let shadowed = self.instances[..i].iter().any(|prev| prev.bounds().overlaps(b));
                    return if shadowed { Cover::Mixed } else { Cover::Inside };
                }
            }
        }
        Cover::Outside
    }
}

/// [`Solid`] slice of [`PrefabSpatialIndex`] for a single world `material`.
///
/// Slices for distinct materials are mutually disjoint because [`PrefabSpatialIndex::eval_at`]
/// returns at most one winning material at any world point.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefabMaterialSolid {
    index: Arc<PrefabSpatialIndex>,
    material: u8,
    bounds: Aabb,
}

impl PrefabMaterialSolid {
    /// Builds per-material disjoint [`Solid`] wrappers for every material in `index`.
    #[must_use]
    pub fn slices(index: &Arc<PrefabSpatialIndex>) -> Vec<(Self, u8)> {
        index
            .material_bounds()
            .iter()
            .map(|&(material, bounds)| (Self { index: Arc::clone(index), material, bounds }, material))
            .collect()
    }

    /// The world material index this slice represents.
    #[must_use]
    pub const fn material(&self) -> u8 {
        self.material
    }
}

impl Solid for PrefabMaterialSolid {
    fn bounds(&self) -> Aabb {
        self.bounds
    }

    fn contains(&self, p: Vec3) -> bool {
        aabb_contains(&self.bounds, p) && self.index.material_at(p) == Some(self.material)
    }

    fn cover(&self, b: &Aabb) -> Cover {
        if self.bounds.overlaps(b) { self.index.cover_material(b, self.material) } else { Cover::Outside }
    }
}
