//! Thin and overhanging structures as recipe pieces (S25, `TASK-S25-62`;
//! `docs/research/lod-transitions.md` §11.4).
//!
//! A [`Structure`] is a solid that the world's coarse levels must not lose: a bridge with its
//! gap and railing, a tree, an arch, an overhang over a cave, a thin wall, a pole and a wire.
//! Each is a fixed shape in its own frame (its south-west-bottom corner at the origin, x east,
//! y north, z up, metres), placed in a world by [`crate::recipe::Layer::Structure`] at a corner
//! `at`. They are full 3D: nothing here is a height field, and every one has matter over air.
//!
//! The rules of `docs/extending/a-world-recipe.md` hold: only `+ − × ÷`, comparisons, `floor`
//! and integer hashes, never a platform transcendental, so a chunk of a structure is the same
//! bits on every platform. Distances are compared squared.

use crate::density::hash3;

/// The kinds of structure, each a fixed shape; see [`Structure::size`] for its extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Structure {
    /// A bridge: a 20 × 8 × 1 m deck on two 1 m piers with 3 m clearance beneath, 0.1 m railing
    /// posts every metre along both long edges and a 0.1 m top rail. The gap under the deck is
    /// 18 × 8 × 3 m of air.
    Bridge,
    /// A tree: a 0.4 m radius trunk 7 m tall, ten 0.1 m radius branches rising from 6 m, and a
    /// canopy of 0.6 m clumps (balls of 0.3 m radius on a 0.6 m lattice, 55 % of them present)
    /// inside an ellipsoid of semi-axes 3.2, 3.2, 2.6 m centred 9.5 m up.
    Tree,
    /// An arch standing on the ground: a half ring 0.8 m thick (inner radius 3 m: a 6 m span),
    /// 2 m deep, over an opening of 6 m span and 3 m crown height.
    Arch,
    /// An overhang: a 4 m thick cliff 9 m tall and a slab 3 m out from it, 1.5 m thick, its
    /// underside 4.5 m above the ground, over a 4.5 m cave.
    Overhang,
    /// A thin wall: 10 m long, 0.3 m thick, 3 m tall.
    Wall,
    /// A pole: 0.1 m square, 6 m tall.
    Pole,
    /// A wire (a bar): 5 m long, 0.1 m square, in the air.
    Wire,
}

/// Which anatomical region of [`Structure::Tree`] owns a filled point `(x, y, z)`, in the same
/// trunk → branch → canopy precedence order as [`Structure::contains`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TreePart {
    /// The `0.4 m`-radius vertical trunk (`0 ≤ z ≤ 7 m`).
    Trunk,
    /// One of the ten `0.1 m`-radius primary branch capsules rising from `z = 6 m` (outside the trunk).
    Branch,
    /// One of the `0.3 m`-radius canopy clumps on the `0.6 m` crown lattice (outside trunk and branches).
    Canopy,
}

/// Every kind, in the order the `thin3d` scene lays them out.
pub const ALL_STRUCTURES: [Structure; 7] = [
    Structure::Bridge,
    Structure::Tree,
    Structure::Arch,
    Structure::Overhang,
    Structure::Wall,
    Structure::Pole,
    Structure::Wire,
];

/// The ten branches' horizontal directions (unit vectors, `cos` and `sin` of 10° + 36°·k to six
/// places, written out so no transcendental is called).
const BRANCH_DIRECTIONS: [(f64, f64); 10] = [
    (0.984_808, 0.173_648),
    (0.694_658, 0.719_340),
    (0.139_173, 0.990_268),
    (-0.469_472, 0.882_948),
    (-0.898_794, 0.438_371),
    (-0.984_808, -0.173_648),
    (-0.694_658, -0.719_340),
    (-0.139_173, -0.990_268),
    (0.469_472, -0.882_948),
    (0.898_794, -0.438_371),
];

/// The canopy's clump lattice spacing, metres.
const CLUMP: f64 = 0.6;
/// A canopy clump's radius, metres.
const CLUMP_RADIUS: f64 = 0.3;
/// The share of canopy lattice cells that hold a clump, percent.
const CLUMP_PERCENT: u64 = 55;
/// Keys the canopy's clumps with the recipe's seed.
const CLUMP_SALT: u64 = 0x7265_6573_6f6e_6163;

fn within(v: f64, lo: f64, hi: f64) -> bool {
    v >= lo && v <= hi
}

impl Structure {
    /// The extent of its bounding box, `[x, y, z]` metres: the shape lies within `at` to
    /// `at + size`.
    #[must_use]
    pub const fn size(self) -> [f64; 3] {
        match self {
            Self::Bridge => [20.0, 8.0, 5.0],
            Self::Tree => [10.0, 10.0, 13.0],
            Self::Arch => [7.6, 2.0, 3.8],
            Self::Overhang => [7.0, 6.0, 9.0],
            Self::Wall => [10.0, 0.3, 3.0],
            Self::Pole => [0.1, 0.1, 6.0],
            Self::Wire => [5.0, 0.1, 0.1],
        }
    }

    /// Its name, as a scene or a report calls it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bridge => "bridge",
            Self::Tree => "tree",
            Self::Arch => "arch",
            Self::Overhang => "overhang",
            Self::Wall => "wall",
            Self::Pole => "pole",
            Self::Wire => "wire",
        }
    }

    /// The kind's one-byte tag in a recipe's canonical bytes.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Bridge => 0,
            Self::Tree => 1,
            Self::Arch => 2,
            Self::Overhang => 3,
            Self::Wall => 4,
            Self::Pole => 5,
            Self::Wire => 6,
        }
    }

    /// The kind with tag `tag`, or `None`.
    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        Some(match tag {
            0 => Self::Bridge,
            1 => Self::Tree,
            2 => Self::Arch,
            3 => Self::Overhang,
            4 => Self::Wall,
            5 => Self::Pole,
            6 => Self::Wire,
            _ => return None,
        })
    }

    /// Whether the point `(x, y, z)`, metres from the structure's corner, is matter. `seed` is the
    /// recipe's seed: it keys only the tree's canopy clumps.
    #[must_use]
    pub fn contains(self, x: f64, y: f64, z: f64, seed: u64) -> bool {
        match self {
            Self::Bridge => Self::bridge(x, y, z),
            Self::Tree => Self::tree(x, y, z, seed),
            Self::Arch => {
                let (dx, dz) = (x - 3.8, z);
                let r2 = dx * dx + dz * dz;
                z >= 0.0 && within(y, 0.0, 2.0) && (9.0..=14.44).contains(&r2)
            }
            Self::Overhang => {
                within(y, 0.0, 6.0)
                    && ((within(x, 0.0, 4.0) && within(z, 0.0, 9.0))
                        || (within(x, 4.0, 7.0) && within(z, 4.5, 6.0)))
            }
            Self::Wall => within(x, 0.0, 10.0) && within(y, 0.0, 0.3) && within(z, 0.0, 3.0),
            Self::Pole => within(x, 0.0, 0.1) && within(y, 0.0, 0.1) && within(z, 0.0, 6.0),
            Self::Wire => within(x, 0.0, 5.0) && within(y, 0.0, 0.1) && within(z, 0.0, 0.1),
        }
    }

    /// Boxes that together hold the structure, `(lo, hi)` in its own frame, metres: for collision
    /// (the walk camera's occupancy), not for the matter. They are exact for the parts that are
    /// boxes (the bridge's deck, piers, posts and rail, the overhang, the wall, the pole, the
    /// wire); the arch's ring is a staircase of 0.2 m columns that holds it (a little thicker, the
    /// opening kept); the tree is its trunk's box, its branches' and canopy's boxes as one: the
    /// clearance under the crown is kept.
    #[must_use]
    pub fn boxes(self) -> Vec<([f64; 3], [f64; 3])> {
        match self {
            Self::Bridge => {
                let mut out = vec![
                    ([0.0, 0.0, 3.0], [20.0, 8.0, 4.0]),
                    ([0.0, 0.0, 0.0], [1.0, 8.0, 3.0]),
                    ([19.0, 0.0, 0.0], [20.0, 8.0, 3.0]),
                    ([0.0, 0.0, 4.9], [20.0, 0.1, 5.0]),
                    ([0.0, 7.9, 4.9], [20.0, 8.0, 5.0]),
                ];
                for k in 0..20 {
                    let x = f64::from(k);
                    out.push(([x, 0.0, 4.0], [x + 0.1, 0.1, 5.0]));
                    out.push(([x, 7.9, 4.0], [x + 0.1, 8.0, 5.0]));
                }
                out
            }
            Self::Tree => vec![
                ([4.6, 4.6, 0.0], [5.4, 5.4, 7.0]),
                ([1.5, 1.5, 6.0], [8.5, 8.5, 12.4]), // branches and canopy
            ],
            Self::Arch => (0..38)
                .map(|c| {
                    let (x0, x1) = (f64::from(c) * 0.2, f64::from(c) * 0.2 + 0.2);
                    // The distances from the axis (x = 3.8) of the column's nearest and farthest edges.
                    let (d0, d1) = (x0 - 3.8, x1 - 3.8);
                    let near = if d0 <= 0.0 && d1 >= 0.0 { 0.0 } else { d0.abs().min(d1.abs()) };
                    let far = d0.abs().max(d1.abs());
                    let hi = (14.44 - near * near).max(0.0).sqrt().min(3.8);
                    let lo = if far < 3.0 { (9.0 - far * far).sqrt() } else { 0.0 };
                    ([x0, 0.0, lo], [x1, 2.0, hi])
                })
                .collect(),
            Self::Overhang => vec![([0.0, 0.0, 0.0], [4.0, 6.0, 9.0]), ([4.0, 0.0, 4.5], [7.0, 6.0, 6.0])],
            Self::Wall => vec![([0.0, 0.0, 0.0], [10.0, 0.3, 3.0])],
            Self::Pole => vec![([0.0, 0.0, 0.0], [0.1, 0.1, 6.0])],
            Self::Wire => vec![([0.0, 0.0, 0.0], [5.0, 0.1, 0.1])],
        }
    }

    fn bridge(x: f64, y: f64, z: f64) -> bool {
        if !within(x, 0.0, 20.0) || !within(y, 0.0, 8.0) {
            return false;
        }
        if within(z, 3.0, 4.0) {
            return true; // the deck
        }
        if within(z, 0.0, 3.0) {
            return within(x, 0.0, 1.0) || within(x, 19.0, 20.0); // the piers
        }
        let on_edge = within(y, 0.0, 0.1) || within(y, 7.9, 8.0);
        if !on_edge || !within(z, 4.0, 5.0) {
            return false;
        }
        let rail = within(z, 4.9, 5.0);
        let post = x < 20.0 && x - x.floor() <= 0.1;
        rail || post
    }

    /// Classifies a point `(x, y, z)` in [`Self::Tree`]'s local frame into its owning [`TreePart`]
    /// (`Trunk`, `Branch`, or `Canopy`), or `None` when the point is air. [`Self::contains`] for
    /// [`Self::Tree`] is `Self::tree_part(x, y, z, seed).is_some()`.
    #[must_use]
    pub fn tree_part(x: f64, y: f64, z: f64, seed: u64) -> Option<TreePart> {
        let (dx, dy) = (x - 5.0, y - 5.0);
        if within(z, 0.0, 7.0) && dx * dx + dy * dy <= 0.16 {
            return Some(TreePart::Trunk);
        }
        // Branches: capsules of 0.1 m radius from (5, 5, 6) to 3 m out and 1.8 m up.
        if within(z, 5.9, 8.0) {
            for (cx, cy) in BRANCH_DIRECTIONS {
                let (ex, ey, ez) = (3.0 * cx, 3.0 * cy, 1.8);
                let (px, py, pz) = (dx, dy, z - 6.0);
                let along = ((px * ex + py * ey + pz * ez) / (ex * ex + ey * ey + ez * ez)).clamp(0.0, 1.0);
                let (qx, qy, qz) = (px - along * ex, py - along * ey, pz - along * ez);
                if qx * qx + qy * qy + qz * qz <= 0.01 {
                    return Some(TreePart::Branch);
                }
            }
        }
        // The canopy: balls on a 0.6 m lattice, present by a hash, their centre inside the ellipsoid.
        if within(z, 6.6, 12.4) && within(dx, -3.5, 3.5) && within(dy, -3.5, 3.5) {
            let (i, j, k) = ((x / CLUMP).floor(), (y / CLUMP).floor(), (z / CLUMP).floor());
            let centre = |n: f64| (n + 0.5) * CLUMP;
            let (cx, cy, cz) = (centre(i), centre(j), centre(k));
            let (ex, ey, ez) = ((cx - 5.0) / 3.2, (cy - 5.0) / 3.2, (cz - 9.5) / 2.6);
            if ex * ex + ey * ey + ez * ez <= 1.0
                && hash3(i as i64, j as i64, k as i64, seed ^ CLUMP_SALT) % 100 < CLUMP_PERCENT
            {
                let (qx, qy, qz) = (x - cx, y - cy, z - cz);
                if qx * qx + qy * qy + qz * qz <= CLUMP_RADIUS * CLUMP_RADIUS {
                    return Some(TreePart::Canopy);
                }
            }
        }
        None
    }

    fn tree(x: f64, y: f64, z: f64, seed: u64) -> bool {
        Self::tree_part(x, y, z, seed).is_some()
    }
}
