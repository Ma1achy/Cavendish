//! The world volume of a scene: static matter (terrain, buildings, slabs) as pieces of one world,
//! voxelised into chunks ([`cav_core::voxel::world`]) and read by the instrument like a body.
//!
//! **What a world is** ([`WorldSpec`]): a pitch (the finest cell), its materials (density and
//! colour), and its pieces, each a solid of one material, in order of precedence where they
//! overlap. Chunks of 32³ cells are made from the pieces when they are wanted (by the read here,
//! by the engine's streaming for the picture) and are never part of the spec.
//!
//! **How it is read** ([`read_world`], source `World`; `docs/slices/S5.md` §2). The world is
//! static, so each tower's reading is made once and holds for every shot. The whole world is
//! read: its chunks merged upward into one octree of summaries ([`octree`]), and each tower's
//! walk ([`walk`]) picks the cut
//! it reads by phase error on one global ledger: the node whose bound is largest is opened first,
//! until the bounds of the nodes it accepts sum to `read.tolerance` radians. An accepted node is
//! read through its expansion to the octupole about its centre; an opened chunk is opened into
//! its own tree's blocks ([`inner`]), each a node like any other, and what is left of it is read
//! leaf by leaf, each leaf a uniform cube with the exact kernel; every chunk within `read.radius` (the bubble)
//! of the atoms' path is opened. The bound (S4's, `docs/slices/S4.md` §2): the remainder after the
//! octupole has a gradient at most `Σ_{l≥4} (l+1) A_l / R^{l+2}` ([`Summary::bound`]); the accepted
//! nodes' bounds are read through the flight ([`walk::LedgerSource`]) and the ledger so made is
//! added to the read's error estimate, so the error the read reports covers the approximation. A
//! walk stopped by its caps says so and by how much its ledger is over (it is not settled); a
//! world past the octree's caps is not read, and says why.
//!
//! **What is kept between reads** ([`store`], S25). A read through a [`store::WorldStore`]
//! ([`read_world_in`]) takes from it, and keeps in it, the octree, every chunk's tree and each
//! tower's read, by a hash of what each depends on (capped in bytes): a second read of an
//! unchanged world (the playhead's reading after the signal, a second run, a seek) is made from
//! them, the same bits. The octree's pass makes each chunk's tree as it voxelises it, so that a
//! read voxelises each chunk once. After an edit, a tower's read is patched from its read before
//! ([`patch_tower`], TASK-S25-25): the change alone is read, within the ledger. The store is the
//! caller's (the engine's): this crate keeps nothing between calls.
//!
//! Frames and units: the world's frame (x east, y north, z up), metres, kilograms, kg/m³, radians.

use cav_core::time::Time;
use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, PoisonError};

use cav_core::Vec3;
use cav_core::forward::{Audited, PHASE_TOLERANCE, Reader, Source};
use cav_core::recipe::{Generator, Layer as CoreLayer};
use cav_core::voxel::kernel::MAX_KERNEL_WORK;
use cav_core::voxel::shape::Cuboid;
#[cfg(doc)]
use cav_core::voxel::summary::Summary;
use cav_core::voxel::world::{
    BRICK_SIDE, Brick, Chunk, ChunkCells, ChunkKey, MAX_KEY, MAX_MATERIALS, Piece, Solid, Terrain, WorldGrid,
    brick_of_pieces, sub_index, voxelise_chunk,
};
use cav_core::voxel::{Aabb, Cover, MAX_SUPERSAMPLE, morton};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::spec::{SpecError, limits};
pub use base::{BaseSpec, LayerSpec};
use octree::Octree;
pub use prefab::{MAX_INSTANCES, PrefabPart, PrefabSpec, PrefabSwaySpec, WorldInstanceSpec};
pub use recipe::{
    ExprSpec, ForestSpeciesSpec, LayerSpec as RecipeLayerSpec, RecipeSpec, StructureSpec, TreeSize,
    TreeSpecies,
};
pub use saved::{
    DecodeControl, EncodeControl, MAX_DELTA_CHUNKS, MAX_WORLD_FILE_BYTES, MAX_WORLD_SPEC_BYTES, SavedWorld,
    WORLD_FILE_MAGIC, WORLD_FILE_VERSION,
};

/// The most pieces a world may have.
pub const MAX_PIECES: usize = 256;
/// The widest bubble (`world.read.radius`), metres. A bubble that opens more than the read's work
/// allows stops the walk, which says so ([`walk`]).
pub const MAX_READ_RADIUS: f64 = 1.0e4;
/// The finest pitch a world may have, metres: a chunk is then 3.2 cm, and a world a kilometre
/// across is 3×10⁷ chunks along a side, inside the keys' range.
pub const MIN_PITCH: f64 = 1.0e-3;
/// Maximum non-empty world chunks voxelised into an acoustic [`cav_core::voxel::ray::Occupancy`]
/// snapshot (`TASK-S31-05`, `docs/slices/S2.md` §3.1).
pub const MAX_ACOUSTIC_CHUNKS: usize = 4_096;
/// Maximum candidate chunk keys scanned while discovering occupied acoustic chunks
/// (`TASK-S31-05`, `docs/slices/S2.md` §3.1).
pub const MAX_ACOUSTIC_CANDIDATE_CHUNKS: u128 = 65_536;

/// A scene's world: static matter in one volume.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorldSpec {
    /// The side of a finest cell, metres; a chunk is 32 of them.
    #[schemars(range(min = 1.0e-3, max = 1.0e2))]
    #[schemars(extend("x-unit" = "m"))]
    pub pitch: f64,
    /// Sample points along each side of a finest cell, 1 to 6: how finely a cell a surface cuts
    /// is weighed. The default is 2. The read's error estimate does not include this
    /// voxelisation error (the matter as cells against the pieces as solids): it covers the
    /// quadrature and the moments' bound for the matter as voxelised, as for a voxel body.
    #[serde(default = "default_supersample")]
    #[schemars(range(min = 1, max = 6))]
    #[schemars(extend("x-unit" = "1"))]
    pub supersample: u8,
    /// The corner of chunk `[0, 0, 0]`, `[x, y, z]` metres: where the chunk lattice starts.
    #[serde(default)]
    #[schemars(extend("x-unit" = "m"))]
    pub origin: [f64; 3],
    /// Where the terrain pieces' hills are counted from, `[x, y]` metres, the world's frame: a
    /// terrain's hills are those of `(x − hills_frame.x, y − hills_frame.y)`. Zero (the default,
    /// not written) is the hills of the world's own axes, as before S25: every older scene and
    /// file reads and hashes as it did. [`crate::SceneSpec::shifted`] moves it with the world, so
    /// that the same world far away has the same hills (TASK-S24-03).
    #[serde(default, skip_serializing_if = "is_zero_frame")]
    #[schemars(extend("x-unit" = "m"))]
    pub hills_frame: [f64; 2],
    /// The materials, 1 to 255; a piece names one by its index.
    pub materials: Vec<MaterialSpec>,
    /// The pieces, 0 to 256, in order of precedence: where two overlap, the earlier holds the
    /// matter. A finest cell two materials share takes the one with more of its sample points
    /// (an error of at most one cell layer at an interface).
    #[serde(default)]
    pub pieces: Vec<PieceSpec>,
    /// How much of the world is kept resident for the picture.
    #[serde(default)]
    pub stream: StreamSpec,
    /// How the instrument reads the world.
    #[serde(default)]
    pub read: WorldReadSpec,
    /// How the picture coarsens with distance.
    #[serde(default)]
    pub lod: LodSpec,
    /// What lies under the pieces: nothing (`Patch`, the default, not written to a file), an
    /// infinite plane or a layered planet, read in closed form with the pieces as departures
    /// from it ([`base`]).
    #[serde(default, skip_serializing_if = "BaseSpec::is_patch")]
    pub base: BaseSpec,
    /// A generated world as data: a seed and layers ([`recipe`]), made into chunks on global
    /// integer cell coordinates ([`Generator`]), after `pieces` in precedence. `None` (the
    /// default, not written to a file) for a world of `pieces` alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<RecipeSpec>,
    /// Named reusable modular prefabs local to this world, keyed by prefab id.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub prefabs: BTreeMap<String, PrefabSpec>,
    /// Placed modular prefab instances (0 to [`MAX_INSTANCES`]), in precedence order after
    /// `pieces` and ahead of `recipe`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub instances: Vec<WorldInstanceSpec>,
}

/// Whether a hills frame is the default (so that a file that does not say it is unchanged).
fn is_zero_frame(f: &[f64; 2]) -> bool {
    *f == [0.0; 2]
}

const fn default_supersample() -> u8 {
    2
}

/// One material of a world: the scenes' one kind of material ([`crate::materials`]), indexed by
/// the world's pieces.
pub use crate::materials::MaterialSpec;

/// One piece of a world.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PieceSpec {
    /// Its name. At most 200 characters.
    pub label: String,
    /// Its material: an index into `world.materials`.
    pub material: usize,
    /// What solid it is.
    pub kind: PieceKind,
}

impl PieceSpec {
    /// A box holding the whole piece, metres, the world's frame.
    #[must_use]
    pub fn bounds(&self) -> Aabb {
        match &self.kind {
            PieceKind::Box { centre, size } => {
                let (c, h) = (Vec3::from_array(*centre), Vec3::from_array(*size) * 0.5);
                Aabb::new(c - h, c + h)
            }
            PieceKind::Terrain { lo, hi, bottom, level, relief, .. } => {
                Aabb::new(Vec3::new(lo[0], lo[1], *bottom), Vec3::new(hi[0], hi[1], *level + relief.abs()))
            }
        }
    }
}

/// The solids a piece can be.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum PieceKind {
    /// A box with its faces along the axes: a slab, a building, a road.
    Box {
        /// Its centre, `[x, y, z]` metres.
        #[schemars(extend("x-unit" = "m"))]
        centre: [f64; 3],
        /// Its size along x, y and z, metres; each positive.
        #[schemars(extend("x-unit" = "m"))]
        size: [f64; 3],
    },
    /// Rolling terrain over a rectangle: from `bottom` up to a surface `level` ± `relief`, hills
    /// of three octaves from `wavelength` down, their phases from `seed`.
    Terrain {
        /// The south-west corner, `[x, y]` metres.
        #[schemars(extend("x-unit" = "m"))]
        lo: [f64; 2],
        /// The north-east corner, `[x, y]` metres.
        #[schemars(extend("x-unit" = "m"))]
        hi: [f64; 2],
        /// The underside, metres, up.
        #[schemars(extend("x-unit" = "m"))]
        bottom: f64,
        /// The mean surface, metres, up.
        #[schemars(extend("x-unit" = "m"))]
        level: f64,
        /// How far the surface rises and falls about `level`, metres (0 for flat).
        #[schemars(extend("x-unit" = "m"))]
        relief: f64,
        /// The longest wavelength of the hills, metres.
        #[schemars(extend("x-unit" = "m"))]
        wavelength: f64,
        /// The hills' seed.
        seed: u32,
    },
}

/// What the engine keeps of the world for the picture.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StreamSpec {
    /// Every chunk within this distance of a tower's atoms' path stays resident whatever the
    /// camera does: the instrument always has its neighbourhood. Metres, 0 to 1e3; default 8.
    #[schemars(range(min = 0.0, max = 1.0e3))]
    #[schemars(extend("x-unit" = "m"))]
    pub tower_radius: f64,
}

impl Default for StreamSpec {
    fn default() -> Self {
        Self { tower_radius: 8.0 }
    }
}

/// How the instrument reads the world.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorldReadSpec {
    /// The bubble: every chunk within this distance of a tower's atoms' path is read leaf by leaf,
    /// whatever its bound. The whole world is read either way; farther matter goes by the walk.
    /// Metres, 0 to 1e4; default 0 (only what the path passes through or touches).
    #[schemars(range(min = 0.0, max = 1.0e4))]
    #[schemars(extend("x-unit" = "m"))]
    pub radius: f64,
    /// The world's error budget, radians: the walk accepts nodes through their expansion until
    /// the bounds on what they leave out (the ledger) sum to this, and the quadrature is audited
    /// to it when it is looser than the phase tolerance. Default 1e-10 (the phase tolerance);
    /// larger is a cheaper read, as far off as said.
    #[schemars(range(min = 0.0, max = 1.0))]
    #[schemars(extend("x-unit" = "rad"))]
    pub tolerance: f64,
    /// How each tower's cut is chosen: `Ledger` (the default) opens nodes by their bounds until
    /// those it accepts sum to the tolerance; `Rings` accepts by distance alone, at radii measured
    /// for 1e-2, 1e-4 and 1e-6 rad (the table for the largest of those at most the tolerance), a
    /// cheaper cut whose ledger is reported the same way. Rings below 1e-6 rad are refused.
    #[serde(default, skip_serializing_if = "WalkKind::is_ledger")]
    pub walk: WalkKind,
}

/// How a world read chooses each tower's cut (`world.read.walk`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum WalkKind {
    /// The ledger walk ([`walk::walk_into`]).
    #[default]
    Ledger,
    /// The rings at the measured radii ([`rings::rings_into`], [`rings::RINGS`]).
    Rings,
}

impl WalkKind {
    /// Whether it is the default, `Ledger` (so that a file that does not say it is unchanged).
    #[must_use]
    pub fn is_ledger(&self) -> bool {
        *self == Self::Ledger
    }
}

impl Default for WorldReadSpec {
    fn default() -> Self {
        Self { radius: 0.0, tolerance: PHASE_TOLERANCE, walk: WalkKind::Ledger }
    }
}

/// Default angular-size LOD threshold for the Euclidean cut (`τ = 1 px`, `lod-transitions.md` §10.1).
pub const DEFAULT_CUT_ERROR_PX: f64 = 1.0;

/// Default maximum appearance threshold `τ_app` during first-order budget degrade (`1 -> 2 px`,
/// `lod-transitions.md` §10.7).
pub const DEFAULT_CUT_APP_MAX_PX: f64 = 2.0;

/// How the picture coarsens with distance (the clipmap's rings and the cut's angular threshold).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LodSpec {
    /// The largest a cell may look at the inner edge of its ring, pixels, 0.5 to 64; default 4.
    /// Smaller is finer and costs more bricks.
    #[schemars(range(min = 0.5, max = 64.0))]
    #[schemars(extend("x-unit" = "px"))]
    pub error_px: f64,
    /// Optional angular-size threshold override `τ` for the Euclidean cut, pixels, 0.5 to 64. When
    /// omitted and [`Self::error_px`] is at the legacy clipmap default (`4.0`), [`Self::cut_tau_px`]
    /// returns [`DEFAULT_CUT_ERROR_PX`] (`1.0 px`). Set explicitly (e.g. `Some(4.0)`) for the
    /// `4 px` control.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.5, max = 64.0))]
    #[schemars(extend("x-unit" = "px"))]
    pub cut_error_px: Option<f64>,
}

impl LodSpec {
    /// Angular-size threshold `τ` (pixels) used by the Euclidean cut (`lod-transitions.md` §10.1):
    /// `1.0 px` by default on legacy (`error_px == 4.0`) scenes, honouring explicit
    /// [`Self::cut_error_px`] or non-default [`Self::error_px`] overrides.
    #[must_use]
    pub fn cut_tau_px(&self) -> f64 {
        if let Some(cut) = self.cut_error_px {
            cut
        } else if (self.error_px - 4.0).abs() > 1e-9 {
            self.error_px
        } else {
            DEFAULT_CUT_ERROR_PX
        }
    }
}

impl Default for LodSpec {
    fn default() -> Self {
        Self { error_px: 4.0, cut_error_px: None }
    }
}

impl WorldSpec {
    /// Checks the world's numbers and counts, naming the first that is wrong by its path.
    ///
    /// # Errors
    /// When a number is out of its range or a count past its cap (`docs/slices/S4.md` §3.1, W1).
    pub fn validate(&self) -> Result<(), SpecError> {
        let fail = |why: String| Err(SpecError(why));
        if !(self.pitch.is_finite() && (MIN_PITCH..=100.0).contains(&self.pitch)) {
            return fail(format!("world.pitch: {} m must be from {MIN_PITCH} to 100", self.pitch));
        }
        if !(1..=MAX_SUPERSAMPLE).contains(&self.supersample) {
            return fail(format!(
                "world.supersample: {} must be from 1 to {MAX_SUPERSAMPLE}",
                self.supersample
            ));
        }
        crate::spec::finite("world.origin", &self.origin)?;
        if self.materials.is_empty() || self.materials.len() > MAX_MATERIALS {
            return fail(format!(
                "world.materials: {} materials; a world has 1 to {MAX_MATERIALS}",
                self.materials.len()
            ));
        }
        for (n, m) in self.materials.iter().enumerate() {
            m.validate(&format!("world.materials[{n}]"))?;
            if m.field.is_some() {
                return fail(format!(
                    "world.materials[{n}].field: a world's materials cannot carry a density field yet (bodies can)"
                ));
            }
        }
        crate::materials::check_blend_targets(&self.materials, "world.materials")?;
        if self.pieces.len() > MAX_PIECES {
            return fail(format!("world.pieces: {} pieces is more than {MAX_PIECES}", self.pieces.len()));
        }
        for (n, p) in self.pieces.iter().enumerate() {
            let at = format!("world.pieces[{n}]");
            crate::spec::short(&format!("{at}.label"), &p.label, limits::LABEL)?;
            if p.material >= self.materials.len() {
                return fail(format!(
                    "{at}.material: {} is not one of the world's {} materials",
                    p.material,
                    self.materials.len()
                ));
            }
            match &p.kind {
                PieceKind::Box { centre, size } => {
                    crate::spec::finite(&format!("{at}.kind.Box.centre"), centre)?;
                    for (axis, s) in size.iter().enumerate() {
                        crate::spec::positive(
                            &format!("{at}.kind.Box.size[{axis}]"),
                            *s,
                            2.0 * limits::POSITION,
                        )?;
                    }
                }
                PieceKind::Terrain { lo, hi, bottom, level, relief, wavelength, .. } => {
                    let k = format!("{at}.kind.Terrain");
                    crate::spec::finite(&format!("{k}.lo"), lo)?;
                    crate::spec::finite(&format!("{k}.hi"), hi)?;
                    crate::spec::finite(&format!("{k}.bottom"), &[*bottom, *level])?;
                    if !(lo[0] < hi[0] && lo[1] < hi[1]) {
                        return fail(format!("{k}: lo {lo:?} must be south-west of hi {hi:?}"));
                    }
                    crate::spec::within(&format!("{k}.relief"), *relief, (0.0, 1.0e4))?;
                    crate::spec::positive(&format!("{k}.wavelength"), *wavelength, 2.0 * limits::POSITION)?;
                    if *bottom >= *level - *relief {
                        return fail(format!(
                            "{k}.bottom: {bottom} m must be below the lowest surface, {} m",
                            level - relief
                        ));
                    }
                }
            }
        }
        crate::spec::within("world.stream.tower_radius", self.stream.tower_radius, (0.0, 1.0e3))?;
        crate::spec::within("world.read.radius", self.read.radius, (0.0, MAX_READ_RADIUS))?;
        crate::spec::within("world.read.tolerance", self.read.tolerance, (0.0, 1.0))?;
        crate::spec::within("world.lod.error_px", self.lod.error_px, (0.5, 64.0))?;
        if let Some(cut) = self.lod.cut_error_px {
            crate::spec::within("world.lod.cut_error_px", cut, (0.5, 64.0))?;
        }
        if let Some(recipe) = &self.recipe {
            recipe.validate_in_world(self.materials.len())?;
        }
        prefab::validate_world_prefabs(&self.prefabs, &self.instances, &self.materials)?;
        if !self.base.is_patch() {
            let world = World::new(self);
            let mut boxes: Vec<(String, Aabb)> = self
                .pieces
                .iter()
                .zip(&world.solids)
                .enumerate()
                .map(|(n, (p, (s, _)))| (format!("world.pieces[{n}] (`{}`)", p.label), s.bounds()))
                .collect();
            for (n, (s, _)) in world.prefab_solids.iter().enumerate() {
                boxes.push((format!("world.instances.material[{n}]"), s.bounds()));
            }
            if let Some(generator) = &world.generator {
                for (n, solid) in generator.solids().iter().enumerate() {
                    boxes.push((format!("world.recipe.layers[{n}]"), solid.bounds()));
                }
            }
            self.base.validate(&boxes)?;
        }
        Ok(())
    }

    /// The world's grid.
    #[must_use]
    pub fn grid(&self) -> WorldGrid {
        WorldGrid { origin: Vec3::from_array(self.origin), pitch: self.pitch, supersample: self.supersample }
    }
}

struct FnvWriter(u64);

impl std::io::Write for FnvWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        for &b in buf {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl WorldSpec {
    /// A hash of everything that decides the world's chunks (pitch, sampling, origin, materials'
    /// order and the pieces), FNV-1a over their JSON: what a region file is keyed by. Not of the
    /// colours, the streaming, the read or the level of detail, which change no chunk.
    #[must_use]
    pub fn hash(&self) -> u64 {
        let mut w = FnvWriter(0xcbf2_9ce4_8422_2325u64);
        let densities: Vec<u64> = self.materials.iter().map(|m| m.density.to_bits()).collect();
        // A zero frame hashes as it did before `hills_frame` existed; a moved one is another world.
        let frame = (self.hills_frame != [0.0; 2]).then_some(self.hills_frame);
        let (p, k, o, d, pcs) = (self.pitch, self.supersample, self.origin, densities, &self.pieces);
        // Flat tuples, so that a world without a frame or prefabs hashes as main's (and S5's) did.
        let res = if self.prefabs.is_empty() && self.instances.is_empty() {
            match (&self.recipe, frame) {
                (None, None) => serde_json::to_writer(&mut w, &(p, k, o, d, pcs)),
                (Some(r), None) => serde_json::to_writer(&mut w, &(p, k, o, d, pcs, r.recipe().to_bytes())),
                (None, Some(f)) => serde_json::to_writer(&mut w, &(p, k, o, d, pcs, f)),
                (Some(r), Some(f)) => {
                    serde_json::to_writer(&mut w, &(p, k, o, d, pcs, r.recipe().to_bytes(), f))
                }
            }
        } else {
            let mat_labels: Vec<&str> = self.materials.iter().map(|m| m.label.as_str()).collect();
            let mut resolved_prefabs: BTreeMap<&str, Option<PrefabSpec>> = BTreeMap::new();
            for inst in &self.instances {
                resolved_prefabs
                    .entry(inst.prefab.as_str())
                    .or_insert_with(|| prefab::load_prefab(&inst.prefab, &self.prefabs).ok());
            }
            let resolved_prefabs: BTreeMap<&str, PrefabSpec> =
                resolved_prefabs.into_iter().filter_map(|(k, v)| v.map(|s| (k, s))).collect();
            let recipe_bytes = self.recipe.as_ref().map(|r| r.recipe().to_bytes());
            serde_json::to_writer(
                &mut w,
                &(
                    p,
                    k,
                    o,
                    d,
                    mat_labels,
                    pcs,
                    recipe_bytes,
                    frame,
                    &self.prefabs,
                    resolved_prefabs,
                    &self.instances,
                ),
            )
        };
        if res.is_ok() { w.0 } else { 0xcbf2_9ce4_8422_2325u64 }
    }

    /// Full-specification hash including visual appearance and base fields (`base`, `materials`:
    /// `colour`, `glow`, `colour_rules`, `blend`, `sway`) that [`Self::hash`] intentionally omits
    /// for disk chunk-cache stability. Allocates zero heap memory.
    #[must_use]
    pub fn full_spec_hash(&self) -> u64 {
        let mut w = FnvWriter(self.hash() ^ 0x9e37_79b9_7f4a_7c15);
        let _ = serde_json::to_writer(&mut w, &(&self.base, &self.materials));
        w.0
    }
}

/// `#rrggbb` as `[r, g, b]`, or `None` when it is not one.
#[must_use]
pub fn parse_colour(text: &str) -> Option<[u8; 3]> {
    let hex = text.strip_prefix('#')?;
    if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let at = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).ok();
    Some([at(0)?, at(2)?, at(4)?])
}

/// A world made ready to voxelise: its solids, optional recipe generator, sparse chunk overrides,
/// densities and grid.
pub struct World {
    /// The world's grid.
    pub grid: WorldGrid,
    /// Each material's density, kg/m³, by index.
    pub densities: Vec<f64>,
    /// Each material's colour, sRGB.
    pub colours: Vec<[u8; 3]>,
    /// Each material's glow by index (`[r, g, b, kind]`, [`crate::materials::glow_palette`]):
    /// empty when no material glows. Only the beauty look reads it.
    pub glow: Vec<[f32; 4]>,
    /// Each material's colour rule, two rows a material ([`crate::materials::colour_rules`]):
    /// empty when none has one. Only the beauty look reads it.
    pub colour_rules: Vec<[f32; 4]>,
    /// The base under the pieces, `None` for a patch ([`base`]).
    pub base: Option<base::Base>,
    solids: Vec<(Box<dyn Solid>, u8)>,
    prefab_index: Option<Arc<cav_core::prefab::PrefabSpatialIndex>>,
    prefab_solids: Vec<(cav_core::prefab::PrefabMaterialSolid, u8)>,
    generator: Option<Generator>,
    /// Sparse chunk overrides applied on top of generated chunks (from [`SavedWorld`], `K6`).
    overrides: Arc<BTreeMap<ChunkKey, Option<ChunkCells>>>,
    /// Every chunk [`Self::read_leaves`] has made, in the order made, when counting
    /// ([`Self::counting`]); `None` otherwise.
    made: Option<Mutex<Vec<ChunkKey>>>,
    /// How many brick boxes [`Self::reaches`] has tested when counting ([`Self::counting`]);
    /// `None` otherwise.
    reaches_counted: Option<AtomicUsize>,
    /// How far bricks are made ([`coarse::CoarseMode`]).
    coarse: coarse::CoarseMode,
}

impl World {
    /// The world of `spec` (which [`WorldSpec::validate`] has passed).
    #[must_use]
    pub fn new(spec: &WorldSpec) -> Self {
        let solids = spec
            .pieces
            .iter()
            .map(|p| {
                let solid: Box<dyn Solid> = match &p.kind {
                    PieceKind::Box { centre, size } => Box::new(Cuboid {
                        centre: Vec3::from_array(*centre),
                        half: Vec3::from_array(*size) * 0.5,
                    }),
                    PieceKind::Terrain { lo, hi, bottom, level, relief, wavelength, seed } => {
                        Box::new(Terrain {
                            lo: *lo,
                            hi: *hi,
                            bottom: *bottom,
                            level: *level,
                            relief: *relief,
                            wavelength: *wavelength,
                            seed: u64::from(*seed),
                            // The hills count from the spec's `hills_frame` (zero unless the scene was shifted).
                            frame: spec.hills_frame,
                        })
                    }
                };
                (solid, p.material.min(MAX_MATERIALS - 1) as u8)
            })
            .collect();
        let generator = spec.recipe.as_ref().and_then(|r| r.generator().ok());
        let recipe_layers = spec.recipe.as_ref().map(|r| r.recipe().layers);
        let base_plane_z = match spec.base {
            BaseSpec::Plane { surface, .. } => Some(surface),
            _ => None,
        };
        let prefab_index =
            prefab::build_world_prefab_index(&spec.prefabs, &spec.instances, &spec.materials, |x, y| {
                if let (Some(gen_ref), Some(layers)) = (&generator, &recipe_layers) {
                    for (layer, solid) in layers.iter().zip(gen_ref.solids()) {
                        if let CoreLayer::HeightField { lo, hi, .. } = layer
                            && x >= lo[0]
                            && x <= hi[0]
                            && y >= lo[1]
                            && y <= hi[1]
                            && let Some(h) = solid.height(x, y)
                        {
                            return Some(h);
                        }
                    }
                }
                for p in &spec.pieces {
                    if let PieceKind::Terrain { lo, hi, bottom, level, relief, wavelength, seed } = &p.kind
                        && x >= lo[0]
                        && x <= hi[0]
                        && y >= lo[1]
                        && y <= hi[1]
                    {
                        let t = Terrain {
                            lo: *lo,
                            hi: *hi,
                            bottom: *bottom,
                            level: *level,
                            relief: *relief,
                            wavelength: *wavelength,
                            seed: u64::from(*seed),
                            frame: spec.hills_frame,
                        };
                        return Some(t.height(x, y));
                    }
                }
                base_plane_z
            });
        let prefab_solids =
            prefab_index.as_ref().map_or_else(Vec::new, cav_core::prefab::PrefabMaterialSolid::slices);
        Self {
            grid: spec.grid(),
            densities: spec.materials.iter().map(|m| m.density).collect(),
            colours: spec.materials.iter().map(|m| parse_colour(&m.colour).unwrap_or([128; 3])).collect(),
            glow: crate::materials::glow_palette(&spec.materials),
            colour_rules: crate::materials::colour_rules(&spec.materials),
            base: base::Base::of(&spec.base),
            solids,
            prefab_index,
            prefab_solids,
            generator,
            overrides: Arc::new(BTreeMap::new()),
            made: None,
            reaches_counted: None,
            coarse: coarse::CoarseMode::default(),
        }
    }

    /// Attaches sparse chunk overrides (`Some(cells)` for a modified chunk, `None` for a chunk
    /// cleared to air) applied on top of this world's recipe and pieces (`K6`).
    #[must_use]
    pub fn with_overrides(mut self, overrides: BTreeMap<ChunkKey, Option<ChunkCells>>) -> Self {
        self.overrides = Arc::new(overrides);
        self
    }

    /// Sparse chunk overrides attached to this world (empty for an unedited world).
    #[must_use]
    pub fn overrides(&self) -> &BTreeMap<ChunkKey, Option<ChunkCells>> {
        &self.overrides
    }

    /// The recipe generator when the world has a recipe.
    #[must_use]
    pub const fn generator(&self) -> Option<&Generator> {
        self.generator.as_ref()
    }

    /// Spatial index of compiled prefab instances when the world places prefabs.
    #[must_use]
    pub fn prefab_index(&self) -> Option<&cav_core::prefab::PrefabSpatialIndex> {
        self.prefab_index.as_deref()
    }

    /// Returns the prefab sway weight in `[0.0, 1.0]` at world position `(x, y, z)`, if inside
    /// a swaying prefab part (for PR B2 wind-sway packing).
    #[must_use]
    pub fn sway_weight_at(&self, x: f64, y: f64, z: f64) -> Option<f32> {
        self.prefab_index.as_ref()?.eval_at(Vec3::new(x, y, z)).and_then(|(_, w)| w)
    }

    /// The same world, counting every chunk [`Self::read_leaves`] makes ([`Self::made`]) and every
    /// brick box [`Self::reaches`] tests ([`Self::reaches_calls`]): for one read, whose chunks
    /// bound the count; not for a world kept for long (the streaming's).
    #[must_use]
    pub fn counting(mut self) -> Self {
        self.made = Some(Mutex::new(Vec::new()));
        self.reaches_counted = Some(AtomicUsize::new(0));
        self
    }

    /// Every chunk [`Self::read_leaves`] has made since [`Self::counting`], in the order made,
    /// once a making (a key made twice is there twice); empty when not counting.
    #[must_use]
    pub fn made(&self) -> Vec<ChunkKey> {
        self.made.as_ref().map_or_else(Vec::new, |m| m.lock().unwrap_or_else(PoisonError::into_inner).clone())
    }

    /// Resident heap bytes owned by this compiled `World` (`densities`, `colours`, and boxed solids).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        let made_bytes = self.made.as_ref().map_or(0, |m| {
            m.lock().unwrap_or_else(PoisonError::into_inner).capacity() * size_of::<ChunkKey>()
        });
        self.densities.capacity() * size_of::<f64>()
            + self.colours.capacity() * size_of::<[u8; 3]>()
            + self.glow.capacity() * size_of::<[f32; 4]>()
            + self.colour_rules.capacity() * size_of::<[f32; 4]>()
            + self.solids.capacity() * size_of::<(Box<dyn Solid>, u8)>()
            + self.solids.len() * 64
            + made_bytes
    }

    /// How many brick boxes [`Self::reaches`] has tested since [`Self::counting`]; 0 when not
    /// counting.
    #[must_use]
    pub fn reaches_calls(&self) -> usize {
        self.reaches_counted.as_ref().map_or(0, |c| c.load(AtomicOrdering::Relaxed))
    }

    /// Chunk `key`'s matter as the instrument reads it: its leaves (Morton key of the first
    /// finest cell, level) and each as a uniform cube, in Morton order; `None` when it holds no
    /// matter. On a patch, the pieces' leaves ([`Chunk::cubes`], every leaf, bit for bit). On a
    /// base, the departures: the pieces' leaves and their overlap with the base at minus its
    /// density, added cell by cell ([`base::merge`]; signed masses, none zero).
    ///
    /// # Errors
    /// When voxelising the pieces or their overlap passes its caps.
    pub fn read_leaves(&self, key: ChunkKey) -> Result<Option<ReadLeaves>, String> {
        cav_prof::count!(work, "world.chunks_made", 1);
        if let Some(made) = &self.made {
            made.lock().unwrap_or_else(PoisonError::into_inner).push(key);
        }
        let chunk_opt = self.chunk(key)?;
        let Some(base) = &self.base else {
            let Some(chunk) = chunk_opt else { return Ok(None) };
            let cubes = chunk.cubes(&self.grid, &self.densities);
            let leaves = chunk.tree.leaves.iter().map(|l| (l.key, l.level)).collect();
            return Ok(Some(ReadLeaves { key, leaves, cubes }));
        };
        if self.overrides.contains_key(&key) {
            let Some(chunk) = chunk_opt else { return Ok(None) };
            // Intersect the overridden chunk's occupied cells with `base.solid()` on the chunk's grid.
            let base_only = [Piece { solid: &base.solid(), material: 0 }];
            let base_chunk = if self.generator.is_some() {
                Generator::voxelise_pieces(&base_only, &self.grid, key).map_err(|e| e.0)?
            } else {
                voxelise_chunk(&base_only, &self.grid, key).map_err(|e| e.0)?
            };
            let under = intersect_chunk_with_base(&self.grid, &chunk, base_chunk.as_ref())?;
            let merged = base::merge(&self.grid, &chunk, under.as_ref(), &self.densities, base.density());
            if merged.is_empty() {
                return Ok(None);
            }
            let (leaves, cubes) = merged.into_iter().map(|(k, level, cube)| ((k, level), cube)).unzip();
            return Ok(Some(ReadLeaves { key, leaves, cubes }));
        }
        let Some(chunk) = chunk_opt else { return Ok(None) };
        let mut all_solids: Vec<&dyn Solid> = self.solids.iter().map(|(s, _)| s.as_ref()).collect();
        all_solids.extend(self.prefab_solids.iter().map(|(s, _)| s as &dyn Solid));
        if let Some(generator) = &self.generator {
            all_solids.extend(generator.solids().iter().map(|s| s as &dyn Solid));
        }
        let overlap = base::Overlap { pieces: all_solids, base: base.solid() };
        let piece = [Piece { solid: &overlap, material: 0 }];
        let under = if self.generator.is_some() {
            Generator::voxelise_pieces(&piece, &self.grid, key).map_err(|e| e.0)?
        } else {
            voxelise_chunk(&piece, &self.grid, key).map_err(|e| e.0)?
        };
        let merged = base::merge(&self.grid, &chunk, under.as_ref(), &self.densities, base.density());
        if merged.is_empty() {
            return Ok(None);
        }
        let (leaves, cubes) = merged.into_iter().map(|(k, level, cube)| ((k, level), cube)).unzip();
        Ok(Some(ReadLeaves { key, leaves, cubes }))
    }

    /// The explicit `WorldSpec::pieces`, in order, for the voxeliser.
    #[must_use]
    pub fn pieces(&self) -> Vec<Piece<'_>> {
        self.solids
            .iter()
            .map(|(solid, material)| Piece { solid: solid.as_ref(), material: *material })
            .collect()
    }

    /// Explicit `pieces` followed by compiled prefab instances (ahead of `recipe` layers).
    fn foreground_pieces(&self) -> Vec<Piece<'_>> {
        let mut out = self.pieces();
        out.extend(self.prefab_solids.iter().map(|(s, m)| Piece { solid: s, material: *m }));
        out
    }

    /// All pieces in precedence order: explicit `pieces`, compiled prefab `instances`, then any
    /// `recipe` layers.
    #[must_use]
    pub fn all_pieces(&self) -> Vec<Piece<'_>> {
        let mut out = self.foreground_pieces();
        if let Some(generator) = &self.generator {
            out.extend(generator.pieces());
        }
        out
    }

    /// The piece a finest cell's matter is taken from (TASK-S25-13, TASK-S25-33: what a pick on
    /// the world names): its index in the spec's `pieces` — the piece holding the most sample
    /// points of the cell (ties to the earlier piece, as the voxeliser takes it), or, for a
    /// boundary cell met through conservative `cover` alone, the first whose `cover` of the cell's
    /// sample box is not `Outside`; `None` when no piece reaches the cell. `cell` is finest-cell
    /// indices from the grid's origin ([`cav_core::voxel::ray::Hit::cell`]).
    #[must_use]
    pub fn piece_at(&self, cell: [i64; 3]) -> Option<usize> {
        let side = i64::from(cav_core::voxel::world::BRICK_SIDE);
        let key = ChunkKey::new(cell[0].div_euclid(side), cell[1].div_euclid(side), cell[2].div_euclid(side));
        let in_chunk = cell.map(|v| v.rem_euclid(side) as u32);
        let tree_grid = self.grid.chunk_grid(key);
        let boxed = tree_grid.sample_box(in_chunk, 1);
        let active: Vec<usize> = self
            .solids
            .iter()
            .enumerate()
            .filter(|(_, (s, _))| {
                s.bounds().overlaps(&boxed) && s.cover(&boxed) != cav_core::voxel::shape::Cover::Outside
            })
            .map(|(i, _)| i)
            .collect();
        if active.len() <= 1 {
            return active.first().copied();
        }
        let k = u32::from(tree_grid.supersample.max(1));
        let mut counts = vec![0u16; active.len()];
        for c in 0..k {
            for b in 0..k {
                for a in 0..k {
                    let point = tree_grid.sample(in_chunk, [a, b, c]);
                    if let Some(pos) = active.iter().position(|&i| self.solids[i].0.contains(point)) {
                        counts[pos] += 1;
                    }
                }
            }
        }
        let best = (0..counts.len()).fold(0, |best, j| if counts[j] > counts[best] { j } else { best });
        Some(active[best])
    }

    /// Casts `origin + t·direction`, `0 ≤ t ≤ max_t`, through the world (TASK-S25-33): resident
    /// chunks reported by `chunk_lookup` (and any sparse overrides held on `self`) take exact
    /// precedence, while [`cav_core::voxel::ray::ChunkLookup::Missing`] chunks fall back to the
    /// pieces' and recipe layers' conservative `cover` on the grid's sample boxes.
    #[must_use]
    pub fn cast<'a>(
        &'a self,
        extra_bounds: Option<(ChunkKey, ChunkKey)>,
        mut chunk_lookup: impl FnMut(ChunkKey) -> cav_core::voxel::ray::ChunkLookup<'a>,
        origin: Vec3,
        direction: Vec3,
        max_t: f64,
    ) -> cav_core::voxel::ray::Cast {
        use cav_core::voxel::ray::ChunkLookup;
        let all = self.all_pieces();
        let override_bounds = self.overrides.iter().filter_map(|(&k, v)| v.as_ref().map(|_| k)).fold(
            None,
            |acc: Option<(ChunkKey, ChunkKey)>, k| match acc {
                None => Some((k, k)),
                Some((lo, hi)) => Some((
                    ChunkKey::new(lo.x.min(k.x), lo.y.min(k.y), lo.z.min(k.z)),
                    ChunkKey::new(hi.x.max(k.x), hi.y.max(k.y), hi.z.max(k.z)),
                )),
            },
        );
        let merged_bounds = match (extra_bounds, override_bounds) {
            (Some((alo, ahi)), Some((blo, bhi))) => Some((
                ChunkKey::new(alo.x.min(blo.x), alo.y.min(blo.y), alo.z.min(blo.z)),
                ChunkKey::new(ahi.x.max(bhi.x), ahi.y.max(bhi.y), ahi.z.max(bhi.z)),
            )),
            (a, b) => a.or(b),
        };
        let has_overrides = !self.overrides.is_empty();
        cav_core::voxel::ray::cast_world(
            &self.grid,
            &all,
            merged_bounds,
            |key| match chunk_lookup(key) {
                ChunkLookup::Missing if has_overrides => match self.overrides.get(&key) {
                    Some(Some(cells)) => ChunkLookup::Occupied(cells),
                    Some(None) => ChunkLookup::Empty,
                    None => ChunkLookup::Missing,
                },
                other => other,
            },
            origin,
            direction,
            max_t,
        )
    }

    /// The world's grid.
    #[must_use]
    pub fn grid(&self) -> &WorldGrid {
        &self.grid
    }

    /// Chunk `key` generated purely from the world's `pieces` and `recipe`, ignoring any sparse
    /// overrides: `None` when it holds nothing.
    ///
    /// # Errors
    /// When voxelising or generating passes its caps ([`cav_core::voxel::world::MAX_CHUNK_WORK`]).
    pub fn generated_chunk(&self, key: ChunkKey) -> Result<Option<Chunk>, String> {
        let query = self.grid.chunk_box(key).grown(self.grid.pitch * 2.0);
        let local_prefabs =
            self.prefab_index.as_ref().map(|idx| idx.local_slices(&query)).unwrap_or_default();
        let mut fg = Vec::with_capacity(local_prefabs.len() + 4);
        for (solid, material) in &self.solids {
            if solid.bounds().overlaps(&query) {
                fg.push(Piece { solid: solid.as_ref(), material: *material });
            }
        }
        fg.extend(local_prefabs.iter().map(|(s, m)| Piece { solid: s, material: *m }));
        if let Some(generator) = &self.generator {
            generator.chunk_with_pieces(&fg, &self.grid, key).map_err(|e| e.0)
        } else {
            voxelise_chunk(&fg, &self.grid, key).map_err(|e| e.0)
        }
    }

    /// Chunk `key`, taking any sparse override first and otherwise generating from the world's
    /// `pieces` and `recipe`: `None` when it holds nothing.
    ///
    /// # Errors
    /// When voxelising or rebuilding it passes its caps.
    pub fn chunk(&self, key: ChunkKey) -> Result<Option<Chunk>, String> {
        if let Some(entry) = self.overrides.get(&key) {
            return match entry {
                Some(cells) => cells.to_chunk(&self.grid).map(Some).map_err(|e| e.0),
                None => Ok(None),
            };
        }
        self.generated_chunk(key)
    }

    /// Brick `key` of level `level` (1 and up) of the far field, from the pieces, recipe layers,
    /// and any sparse chunk overrides: by default the old any-cover rule
    /// ([`coarse::CoarseMode::AnyCover`]), or the half-fraction cells of the coarse matter when
    /// the world is set to [`coarse::CoarseMode::Fraction`] (`TASK-S25-56`; a chunk that cannot be
    /// made falls back to any-cover for that brick, never a hole).
    #[must_use]
    pub fn brick(&self, level: u8, key: ChunkKey) -> Option<Brick> {
        if level == 0 {
            return self.chunk(key).ok().flatten().map(|c| Brick::of_chunk(&c));
        }
        if level > 31 {
            return None;
        }
        if self.coarse == coarse::CoarseMode::Fraction {
            // A fresh cache per call: a shared one would hold every brick's 400 KB for good (a
            // memory bound is the cache's design, `plan/IDEAS.md`).
            let cache = &mut cav_core::voxel::coarse::CoarseCache::new();
            if let Ok(made) = self.coarse_brick(level, key, cache) {
                return made.and_then(|c| c.to_brick());
            }
        }
        let all_pieces = self.all_pieces();
        if self.overrides.is_empty() {
            return brick_of_pieces(&all_pieces, &self.grid, level, key);
        }
        brick_with_overrides(&all_pieces, &self.grid, &self.overrides, level, key)
    }

    pub(crate) fn record_reach(&self) {
        if let Some(count) = &self.reaches_counted {
            count.fetch_add(1, AtomicOrdering::Relaxed);
        }
    }

    /// Whether any piece, recipe layer, or non-empty override chunk may have matter in `boxed`:
    /// conservative (`true` may be wrong, `false` never is). What streaming and octree chunk
    /// discovery ask before queuing a chunk or brick, so empty air is never made.
    #[must_use]
    pub fn reaches(&self, boxed: &Aabb) -> bool {
        self.record_reach();
        if self
            .solids
            .iter()
            .any(|(s, _)| s.bounds().overlaps(boxed) && s.cover(boxed) != cav_core::voxel::Cover::Outside)
        {
            return true;
        }
        if let Some(prefab_index) = &self.prefab_index
            && prefab_index.any_overlapping(boxed, None)
        {
            return true;
        }
        if let Some(generator) = &self.generator
            && generator
                .solids()
                .iter()
                .any(|s| s.bounds().overlaps(boxed) && s.cover(boxed) != cav_core::voxel::Cover::Outside)
        {
            return true;
        }
        if !self.overrides.is_empty() {
            let (lo, hi) = self.grid.bricks_of(0, boxed);
            for (&key, entry) in self.overrides.range(ChunkKey::new(lo.x, i64::MIN, i64::MIN)..) {
                if key.x > hi.x {
                    break;
                }
                if entry.is_some()
                    && key.y >= lo.y
                    && key.y <= hi.y
                    && key.z >= lo.z
                    && key.z <= hi.z
                    && self.grid.chunk_box(key).overlaps(boxed)
                {
                    return true;
                }
            }
        }
        false
    }

    /// The box holding every piece, recipe layer, and non-empty override chunk, or `None` for a
    /// world with none.
    #[must_use]
    pub fn extent(&self) -> Option<Aabb> {
        let piece_boxes = self.solids.iter().map(|(s, _)| s.bounds());
        let prefab_boxes = self.prefab_index.iter().filter_map(|idx| idx.extent());
        let recipe_boxes = self.generator.iter().flat_map(|g| g.solids().iter().map(Solid::bounds));
        let override_boxes =
            self.overrides.iter().filter_map(|(&k, entry)| entry.as_ref().map(|_| self.grid.chunk_box(k)));
        piece_boxes.chain(prefab_boxes).chain(recipe_boxes).chain(override_boxes).reduce(|a, b| a.union(&b))
    }

    /// Voxelises static chunks overlapping `focus` (or [`Self::extent`] when `None`) into a
    /// hierarchical ray [`cav_core::voxel::ray::Occupancy`] and per-chunk [`ChunkCells`] material
    /// palette map (`TASK-S31-05`).
    ///
    /// Returns an empty occupancy and map when the world holds no matter inside `focus`.
    ///
    /// # Errors
    /// Returns a descriptive error if the bounded candidate scan or non-empty chunk count exceeds
    /// [`MAX_ACOUSTIC_CANDIDATE_CHUNKS`] or `max_chunks`, or if chunk voxelisation fails.
    pub fn voxelise_for_occupancy(
        &self,
        focus: Option<&Aabb>,
        max_chunks: usize,
    ) -> Result<(cav_core::voxel::ray::Occupancy, BTreeMap<ChunkKey, Arc<ChunkCells>>), String> {
        let Some(extent) = self.extent() else {
            return Ok((
                cav_core::voxel::ray::Occupancy::new(self.grid, std::iter::empty()),
                BTreeMap::new(),
            ));
        };
        let region = match focus {
            Some(f) => {
                let lo = Vec3::new(extent.lo.x.max(f.lo.x), extent.lo.y.max(f.lo.y), extent.lo.z.max(f.lo.z));
                let hi = Vec3::new(extent.hi.x.min(f.hi.x), extent.hi.y.min(f.hi.y), extent.hi.z.min(f.hi.z));
                if lo.x > hi.x || lo.y > hi.y || lo.z > hi.z {
                    return Ok((
                        cav_core::voxel::ray::Occupancy::new(self.grid, std::iter::empty()),
                        BTreeMap::new(),
                    ));
                }
                Aabb::new(lo, hi)
            }
            None => extent,
        };
        let (k_lo, k_hi) = self.grid.bricks_of(0, &region);
        let span = |lo: i64, hi: i64| -> u128 {
            if hi < lo { 0 } else { (i128::from(hi) - i128::from(lo) + 1) as u128 }
        };
        let candidates =
            span(k_lo.x, k_hi.x).saturating_mul(span(k_lo.y, k_hi.y)).saturating_mul(span(k_lo.z, k_hi.z));
        if candidates > MAX_ACOUSTIC_CANDIDATE_CHUNKS {
            return Err(format!(
                "acoustic world voxelisation spans {candidates} candidate chunks (limit {MAX_ACOUSTIC_CANDIDATE_CHUNKS})"
            ));
        }

        let mut bricks = Vec::new();
        let mut cells = BTreeMap::new();
        for kz in k_lo.z..=k_hi.z {
            for ky in k_lo.y..=k_hi.y {
                for kx in k_lo.x..=k_hi.x {
                    let key = ChunkKey::new(kx, ky, kz);
                    if !self.reaches(&self.grid.chunk_box(key)) {
                        continue;
                    }
                    let Some(chunk) = self.chunk(key)? else {
                        continue;
                    };
                    if bricks.len() >= max_chunks {
                        return Err(format!("acoustic world exceeds {max_chunks} non-empty chunks"));
                    }
                    bricks.push(Brick::of_chunk(&chunk));
                    cells.insert(key, Arc::new(ChunkCells::of(&chunk)));
                }
            }
        }
        Ok((cav_core::voxel::ray::Occupancy::new(self.grid, bricks), cells))
    }

    /// About how many finest cells the world's matter fills: each piece's and recipe layer's
    /// volume over `pitch³`, overlaps counted twice (a height field's volume taken at the middle
    /// of its expression range). For saying how big a world is, never for a mass.
    #[must_use]
    pub fn cells(&self, spec: &WorldSpec) -> f64 {
        let piece_vol: f64 = spec
            .pieces
            .iter()
            .map(|p| match &p.kind {
                PieceKind::Box { size, .. } => size[0] * size[1] * size[2],
                PieceKind::Terrain { lo, hi, bottom, level, .. } => {
                    (hi[0] - lo[0]) * (hi[1] - lo[1]) * (level - bottom).max(0.0)
                }
            })
            .sum();
        let recipe_vol: f64 = spec
            .recipe
            .as_ref()
            .map(|r| {
                r.recipe()
                    .layers
                    .iter()
                    .map(|l| match l {
                        CoreLayer::Slab { lo, hi, .. } => {
                            (hi[0] - lo[0]).max(0.0) * (hi[1] - lo[1]).max(0.0) * (hi[2] - lo[2]).max(0.0)
                        }
                        // Its bounding box: an upper bound on a thin shape's cells.
                        CoreLayer::Structure { kind, .. } => kind.size().iter().product::<f64>(),
                        CoreLayer::HeightField { lo, hi, bottom, height, .. } => {
                            let (r_lo, r_hi) = height.range();
                            let mean_h = 0.5 * (r_lo + r_hi);
                            (hi[0] - lo[0]).max(0.0) * (hi[1] - lo[1]).max(0.0) * (mean_h - bottom).max(0.0)
                        }
                        CoreLayer::Forest { lo, hi, density_per_ha, .. } => {
                            let ha = ((hi[0] - lo[0]).max(0.0) * (hi[1] - lo[1]).max(0.0)) / 10_000.0;
                            ha * density_per_ha * 10.0
                        }
                    })
                    .sum()
            })
            .unwrap_or(0.0);
        let prefab_vol: f64 = self
            .prefab_index
            .as_ref()
            .map(|idx| {
                idx.instances()
                    .iter()
                    .map(|inst| {
                        let sz = inst.bounds().size();
                        sz.x * sz.y * sz.z
                    })
                    .sum()
            })
            .unwrap_or(0.0);
        (piece_vol + prefab_vol + recipe_vol) / spec.pitch.powi(3)
    }

    /// Candidate chunk keys that overlap any emissive material across explicit `pieces`, compiled
    /// prefab `instances`, `recipe` layers, and sparse `overrides`.
    #[must_use]
    pub fn emitter_chunks(&self) -> Vec<ChunkKey> {
        let emissions = emitters::emission_palette(&self.glow);
        if emissions.iter().all(Option::is_none) {
            return Vec::new();
        }
        let is_emissive = |mat: u8| emissions.get(usize::from(mat)).is_some_and(Option::is_some);
        let mut keys = Vec::new();
        let mut push_box = |boxed: Aabb, filter: &dyn Fn(&Aabb) -> bool| {
            let (lo, hi) = self.grid.bricks_of(0, &boxed);
            for kz in lo.z..=hi.z {
                for ky in lo.y..=hi.y {
                    for kx in lo.x..=hi.x {
                        let key = ChunkKey::new(kx, ky, kz);
                        if filter(&self.grid.chunk_box(key)) {
                            keys.push(key);
                        }
                    }
                }
            }
        };
        for (solid, mat) in &self.solids {
            if is_emissive(*mat) {
                push_box(solid.bounds(), &|chunk_box| solid.cover(chunk_box) != Cover::Outside);
            }
        }
        if let Some(index) = &self.prefab_index {
            for inst in index.instances() {
                for &(mat, bounds) in inst.all_material_bounds() {
                    if is_emissive(mat) {
                        push_box(bounds, &|chunk_box| inst.overlaps_material(chunk_box, mat));
                    }
                }
            }
        }
        if let Some(generator) = &self.generator {
            for piece in generator.pieces() {
                if is_emissive(piece.material) {
                    push_box(piece.solid.bounds(), &|chunk_box| {
                        piece.solid.cover(chunk_box) != Cover::Outside
                    });
                }
            }
        }
        for (&key, entry) in self.overrides.iter() {
            if let Some(cells) = entry
                && cells.palette.iter().any(|&mat| is_emissive(mat))
            {
                keys.push(key);
            }
        }
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    /// Collects all exposed/volume emissive voxels from explicit `pieces`, compiled prefab
    /// `instances` (`PrefabInstanceSolid`), `recipe` layers, and `overrides` into an
    /// [`emitters::EmitterTree`].
    ///
    /// Returns an empty [`emitters::EmitterTree`] when no material glows or no emissive chunk
    /// holds exposed light.
    ///
    /// # Errors
    /// Propagates chunk voxelisation, chunk-cap, or integer flux-overflow [`emitters::EmitterTreeError`].
    pub fn emitters(&self) -> Result<emitters::EmitterTree, emitters::EmitterTreeError> {
        let field = emitters::WorldEmitters::from_world(self);
        self.build_emitter_tree(&field)
    }

    /// Collects [`emitters::EmitterTree`] and flattens [`light::LightScene`] in one pass, sharing
    /// a single [`emitters::WorldEmitters`] cache (optionally pre-seeded with resident chunks) so
    /// emissive chunks are never voxelised twice.
    ///
    /// Returns `Ok(None)` when no material glows or no emissive chunk holds exposed light.
    ///
    /// # Errors
    /// Propagates chunk voxelisation, chunk-cap, flux-overflow, or light-scene errors.
    pub fn build_flat_light(
        &self,
        params: light::LightParams,
        resident: Option<&BTreeMap<ChunkKey, Arc<ChunkCells>>>,
    ) -> Result<Option<light::flat::FlatLight>, String> {
        Ok(self.build_flat_light_and_tree(params, resident)?.map(|(_, flat)| flat))
    }

    /// Collects both [`emitters::EmitterTree`] and flattened [`light::flat::FlatLight`] in one
    /// pass (optionally pre-seeded with resident chunks), enabling incremental relighting
    /// (`TASK-S21-13`).
    ///
    /// Returns `Ok(None)` when no material glows or no emissive chunk holds exposed light.
    ///
    /// # Errors
    /// Propagates chunk voxelisation, chunk-cap, flux-overflow, or light-scene errors.
    pub fn build_flat_light_and_tree(
        &self,
        params: light::LightParams,
        resident: Option<&BTreeMap<ChunkKey, Arc<ChunkCells>>>,
    ) -> Result<Option<(emitters::EmitterTree, light::flat::FlatLight)>, String> {
        let field = match resident {
            Some(map) => emitters::WorldEmitters::from_world_with_resident(self, map),
            None => emitters::WorldEmitters::from_world(self),
        };
        let tree = self.build_emitter_tree(&field).map_err(|e| e.to_string())?;
        if tree.is_empty() {
            return Ok(None);
        }
        let flat = {
            let scene = light::LightScene::new(&field, &tree, None, params)?;
            scene.flatten()
        };
        Ok(Some((tree, flat)))
    }

    fn build_emitter_tree(
        &self,
        field: &emitters::WorldEmitters<'_>,
    ) -> Result<emitters::EmitterTree, emitters::EmitterTreeError> {
        let chunks = self.emitter_chunks();
        if chunks.is_empty() {
            return Ok(emitters::EmitterTree::default());
        }
        let mut level_keys = chunks.clone();
        let mut top = 0u8;
        while level_keys.len() > octree::MAX_ROOTS && top < octree::MAX_LEVEL {
            level_keys = level_keys.into_iter().map(|k| k.parent()).collect();
            level_keys.sort_unstable();
            level_keys.dedup();
            top += 1;
        }
        emitters::EmitterTree::build(field, &chunks, top, crate::read::threads())
    }
}

fn intersect_chunk_with_base(
    grid: &WorldGrid,
    chunk: &Chunk,
    base_chunk: Option<&Chunk>,
) -> Result<Option<Chunk>, String> {
    let Some(base_chunk) = base_chunk else { return Ok(None) };
    let (c_counts, _) =
        cav_core::voxel::delta::expand_morton(chunk.key, grid.supersample, Some(&ChunkCells::of(chunk)))
            .map_err(|e| e.0)?;
    let (b_counts, _) = cav_core::voxel::delta::expand_morton(
        base_chunk.key,
        grid.supersample,
        Some(&ChunkCells::of(base_chunk)),
    )
    .map_err(|e| e.0)?;
    let mut inter_counts = Box::new([0u8; cav_core::voxel::world::CHUNK_CELLS]);
    let inter_mats = Box::new([0u8; cav_core::voxel::world::CHUNK_CELLS]);
    for m in 0..cav_core::voxel::world::CHUNK_CELLS {
        if c_counts[m] > 0 && b_counts[m] > 0 {
            inter_counts[m] = c_counts[m].min(b_counts[m]);
        }
    }
    let Some(cells) =
        cav_core::voxel::delta::canonical_cells(chunk.key, grid.supersample, &inter_counts, &inter_mats)
            .map_err(|e| e.0)?
    else {
        return Ok(None);
    };
    cells.to_chunk(grid).map(Some).map_err(|e| e.0)
}

fn brick_with_overrides(
    pieces: &[Piece<'_>],
    grid: &WorldGrid,
    overrides: &BTreeMap<ChunkKey, Option<ChunkCells>>,
    level: u8,
    brick_key: ChunkKey,
) -> Option<Brick> {
    let scale = 1i128 << level;
    let lo = [brick_key.x, brick_key.y, brick_key.z].map(|c| i128::from(c) * scale);
    let hi = lo.map(|v| v + scale - 1);
    let min_k = i128::from(-MAX_KEY);
    let max_k = i128::from(MAX_KEY);
    if (0..3).any(|a| hi[a] < min_k || lo[a] > max_k) {
        return brick_of_pieces(pieces, grid, level, brick_key);
    }
    let q_lo = lo.map(|v| v.max(min_k) as i64);
    let q_hi = hi.map(|v| v.min(max_k) as i64);
    let mut overlapping: Vec<(ChunkKey, Option<&ChunkCells>)> = Vec::new();
    for (&ck, entry) in overrides.range(ChunkKey::new(q_lo[0], i64::MIN, i64::MIN)..) {
        if ck.x > q_hi[0] {
            break;
        }
        if ck.y >= q_lo[1] && ck.y <= q_hi[1] && ck.z >= q_lo[2] && ck.z <= q_hi[2] {
            overlapping.push((ck, entry.as_ref()));
        }
    }
    if overlapping.is_empty() {
        return brick_of_pieces(pieces, grid, level, brick_key);
    }

    let boxed = grid.brick_box(level, brick_key);
    let near: Vec<Piece<'_>> = pieces.iter().copied().filter(|p| p.solid.bounds().overlaps(&boxed)).collect();
    let cell = boxed.size().x / f64::from(BRICK_SIDE);
    let chunk_side = grid.chunk_side();
    let mut brick = Brick::empty(level, brick_key);
    let mut tally = vec![[0u32; MAX_MATERIALS + 1]; 64];
    let ctx = BrickOverrideCtx {
        near: &near,
        overlapping: &overlapping,
        brick_key,
        level,
        lo_m: boxed.lo,
        cell_m: cell,
        chunk_side,
    };
    fill_brick_with_overrides(&ctx, [0; 3], BRICK_SIDE, &mut brick, &mut tally);
    if brick.mask == 0 {
        return None;
    }
    for (s, counts) in tally.iter().enumerate() {
        if brick.mask >> s & 1 == 1 {
            let best = (0..counts.len()).fold(0, |b, m| if counts[m] > counts[b] { m } else { b });
            brick.materials[s] = best as u8;
        }
    }
    Some(brick)
}

struct BrickOverrideCtx<'a, 'p> {
    near: &'a [Piece<'p>],
    overlapping: &'a [(ChunkKey, Option<&'a ChunkCells>)],
    brick_key: ChunkKey,
    level: u8,
    lo_m: Vec3,
    cell_m: f64,
    chunk_side: f64,
}

fn overrides_in_range<'a>(
    overlapping: &'a [(ChunkKey, Option<&'a ChunkCells>)],
    c_lo: [i128; 3],
    c_hi: [i128; 3],
) -> bool {
    let min_k = i128::from(-MAX_KEY);
    let max_k = i128::from(MAX_KEY);
    if (0..3).any(|a| c_hi[a] < min_k || c_lo[a] > max_k) {
        return false;
    }
    let x_lo = c_lo[0].max(min_k) as i64;
    let x_hi = c_hi[0].min(max_k) as i64;
    let y_lo = c_lo[1].max(min_k) as i64;
    let y_hi = c_hi[1].min(max_k) as i64;
    let z_lo = c_lo[2].max(min_k) as i64;
    let z_hi = c_hi[2].min(max_k) as i64;
    let start = overlapping.partition_point(|(k, _)| k.x < x_lo);
    for &(ck, _) in &overlapping[start..] {
        if ck.x > x_hi {
            break;
        }
        if ck.y >= y_lo && ck.y <= y_hi && ck.z >= z_lo && ck.z <= z_hi {
            return true;
        }
    }
    false
}

fn find_override<'a>(
    overlapping: &'a [(ChunkKey, Option<&'a ChunkCells>)],
    ck: ChunkKey,
) -> Option<Option<&'a ChunkCells>> {
    overlapping.binary_search_by_key(&ck, |(k, _)| *k).ok().map(|i| overlapping[i].1)
}

fn fill_brick_with_overrides(
    ctx: &BrickOverrideCtx<'_, '_>,
    corner: [u32; 3],
    side: u32,
    brick: &mut Brick,
    tally: &mut [[u32; MAX_MATERIALS + 1]],
) {
    let shift = u32::from(ctx.level);
    let f_lo = [0, 1, 2]
        .map(|a| (i128::from(ctx.brick_key.to_array()[a]) << (shift + 5)) + (i128::from(corner[a]) << shift));
    let f_hi = f_lo.map(|v| v + (i128::from(side) << shift) - 1);
    let c_lo = f_lo.map(|v| v >> 5);
    let c_hi = f_hi.map(|v| v >> 5);

    if !overrides_in_range(ctx.overlapping, c_lo, c_hi) {
        fill_pieces_block(ctx.near, ctx.lo_m, ctx.cell_m, corner, side, brick, tally);
        return;
    }

    if side > 1 {
        let half = side / 2;
        for octant in 0..8u32 {
            let child = [0, 1, 2].map(|a| corner[a] + if octant >> a & 1 == 1 { half } else { 0 });
            fill_brick_with_overrides(ctx, child, half, brick, tally);
        }
        return;
    }

    // `side == 1`: a single brick cell `corner` touched by at least one override.
    if ctx.level <= 5 {
        let ck = ChunkKey::new(c_lo[0] as i64, c_lo[1] as i64, c_lo[2] as i64);
        let Some(Some(cells)) = find_override(ctx.overlapping, ck) else {
            return;
        };
        let l_lo = f_lo.map(|v| (v & 31) as u32);
        let l_span = 1u32 << shift;
        let l_hi = l_lo.map(|v| v + l_span);
        let mut cell_counts = [0u32; MAX_MATERIALS + 1];
        let mut any = false;
        for leaf in &cells.leaves {
            let [lx, ly, lz] = morton::decode(leaf.key);
            let s = 1u32 << leaf.level;
            let ox = (lx + s).min(l_hi[0]).saturating_sub(lx.max(l_lo[0]));
            let oy = (ly + s).min(l_hi[1]).saturating_sub(ly.max(l_lo[1]));
            let oz = (lz + s).min(l_hi[2]).saturating_sub(lz.max(l_lo[2]));
            let vol = ox * oy * oz;
            if vol > 0 {
                any = true;
                let mat = cells.palette[usize::from(leaf.material)];
                cell_counts[usize::from(mat)] += vol;
            }
        }
        if any {
            let best =
                (0..cell_counts.len()).fold(0, |b, m| if cell_counts[m] > cell_counts[b] { m } else { b });
            brick.set(corner);
            tally[sub_index(corner)][best] += 1;
        }
    } else {
        let cell_lo = ctx.lo_m
            + Vec3::new(f64::from(corner[0]), f64::from(corner[1]), f64::from(corner[2])) * ctx.cell_m;
        if let Some(mat) =
            coarse_cell_material(ctx.near, ctx.chunk_side, cell_lo, ctx.overlapping, c_lo, ctx.level - 5)
        {
            brick.set(corner);
            tally[sub_index(corner)][usize::from(mat)] += 1;
        }
    }
}

fn coarse_cell_material(
    near: &[Piece<'_>],
    chunk_side: f64,
    cell_lo: Vec3,
    overlapping: &[(ChunkKey, Option<&ChunkCells>)],
    c_lo: [i128; 3],
    span_shift: u8,
) -> Option<u8> {
    let span = 1i128 << span_shift;
    let c_hi = c_lo.map(|v| v + span - 1);
    if !overrides_in_range(overlapping, c_lo, c_hi) {
        let side_m = chunk_side * (span as f64);
        let block = Aabb::new(cell_lo, cell_lo + Vec3::new(side_m, side_m, side_m));
        return near.iter().find(|p| p.solid.cover(&block) != Cover::Outside).map(|p| p.material);
    }
    if span_shift == 0 {
        let ck = ChunkKey::new(c_lo[0] as i64, c_lo[1] as i64, c_lo[2] as i64);
        let cells = find_override(overlapping, ck).flatten()?;
        if cells.leaves.is_empty() {
            return None;
        }
        let mut counts = [0u32; MAX_MATERIALS + 1];
        for leaf in &cells.leaves {
            let vol = (1u32 << leaf.level).pow(3);
            let mat = cells.palette[usize::from(leaf.material)];
            counts[usize::from(mat)] += vol;
        }
        let best = (0..counts.len()).fold(0, |b, m| if counts[m] > counts[b] { m } else { b });
        return Some(best as u8);
    }
    let half_shift = span_shift - 1;
    let half_span = 1i128 << half_shift;
    let half_m = chunk_side * (half_span as f64);
    let mut counts = [0u32; MAX_MATERIALS + 1];
    let mut any = false;
    for octant in 0..8u32 {
        let sub_c_lo = [0, 1, 2].map(|a| c_lo[a] + if octant >> a & 1 == 1 { half_span } else { 0 });
        let sub_m_lo = Vec3::from_array(
            [0, 1, 2].map(|a| cell_lo.to_array()[a] + if octant >> a & 1 == 1 { half_m } else { 0.0 }),
        );
        if let Some(m) = coarse_cell_material(near, chunk_side, sub_m_lo, overlapping, sub_c_lo, half_shift) {
            any = true;
            counts[usize::from(m)] += 1;
        }
    }
    any.then(|| (0..counts.len()).fold(0, |b, m| if counts[m] > counts[b] { m } else { b }) as u8)
}

fn fill_pieces_block(
    pieces: &[Piece<'_>],
    lo: Vec3,
    cell: f64,
    corner: [u32; 3],
    side: u32,
    brick: &mut Brick,
    tally: &mut [[u32; MAX_MATERIALS + 1]],
) {
    let at = lo + Vec3::new(f64::from(corner[0]), f64::from(corner[1]), f64::from(corner[2])) * cell;
    let s = f64::from(side) * cell;
    let block = Aabb::new(at, at + Vec3::new(s, s, s));
    let mut active: Vec<Piece<'_>> = Vec::with_capacity(pieces.len());
    let mut whole = None;
    for piece in pieces {
        match piece.solid.cover(&block) {
            Cover::Outside => {}
            Cover::Inside if active.is_empty() => {
                whole = Some(piece.material);
                break;
            }
            _ => active.push(*piece),
        }
    }
    let material = match (whole, active.first()) {
        (Some(m), _) => m,
        (None, Some(first)) if side == 1 => first.material,
        (None, Some(_)) => {
            let half = side / 2;
            for octant in 0..8u32 {
                let c = [0, 1, 2].map(|a| corner[a] + if octant >> a & 1 == 1 { half } else { 0 });
                fill_pieces_block(&active, lo, cell, c, half, brick, tally);
            }
            return;
        }
        (None, None) => return,
    };
    for z in corner[2]..corner[2] + side {
        for y in corner[1]..corner[1] + side {
            for x in corner[0]..corner[0] + side {
                brick.set([x, y, z]);
                tally[sub_index([x, y, z])][usize::from(material)] += 1;
            }
        }
    }
}

/// The least distance from `p` to the vertical segment from `base` up `height` metres.
pub(crate) fn to_segment(p: Vec3, base: Vec3, height: f64) -> f64 {
    let dz = if p.z < base.z {
        base.z - p.z
    } else if p.z > base.z + height {
        p.z - base.z - height
    } else {
        0.0
    };
    (p.x - base.x).hypot(p.y - base.y).hypot(dz)
}

/// The least distance from the box `b` to the vertical segment from `base` up `height` metres.
pub(crate) fn box_to_segment(b: &Aabb, base: Vec3, height: f64) -> f64 {
    let gap = |v: f64, lo: f64, hi: f64| (lo - v).max(v - hi).max(0.0);
    let dx = gap(base.x, b.lo.x, b.hi.x);
    let dy = gap(base.y, b.lo.y, b.hi.y);
    let dz = (b.lo.z - (base.z + height)).max(base.z - b.hi.z).max(0.0);
    dx.hypot(dy).hypot(dz)
}

/// A leaf as a uniform cube: `(centre, m, the world's frame; mass, kg, signed on a base; side, m)`.
pub type Cube = (Vec3, f64, f64);

/// One chunk's matter as the instrument reads it ([`World::read_leaves`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ReadLeaves {
    /// The chunk.
    pub key: ChunkKey,
    /// Each leaf's Morton key (of its first finest cell, in the chunk's own cells) and level, in
    /// Morton order.
    pub leaves: Vec<(u32, u8)>,
    /// Each leaf as a uniform cube, in the same order.
    pub cubes: Vec<Cube>,
}

/// The world as one tower reads it: the opened chunks leaf by leaf, and the far field of its cut.
pub struct WorldSource {
    /// The opened chunks' leaves.
    pub cubes: Vec<Cube>,
    /// The accepted nodes: near ones directly, the rest through the tower's local expansion
    /// ([`local::Local`]).
    pub far: local::Local,
    /// Each leaf's series order from the read's budget ([`budgeted_orders`], TASK-S25-07), in the
    /// order of `cubes`, [`EXACT_ORDER`] for a leaf the kernel takes its own way; empty for every
    /// leaf the kernel's own way (to the rounding of one `f64`).
    pub orders: Vec<u8>,
    /// Lazily prepared regime-partitioned SoA blocks for fast paired interferometer evaluation.
    prepared: std::sync::OnceLock<PreparedLeaves>,
}

impl WorldSource {
    /// Constructs a [`WorldSource`] with lazy SoA regime-partitioned leaf preparation.
    #[must_use]
    pub fn new(cubes: Vec<Cube>, far: local::Local, orders: Vec<u8>) -> Self {
        Self { cubes, far, orders, prepared: std::sync::OnceLock::new() }
    }
}

/// Contiguous range inside a [`LeafBlock`]'s [`SoaCubes`] sharing one regime.
enum LeafRun {
    /// Leaves `[start..end)` all evaluated at series order `order` (even in `0..=MAX_ORDER`).
    Series { start: usize, end: usize, order: u8 },
    /// Leaves `[start..end)` evaluated by the kernel's own adaptive rule (`EXACT_ORDER`).
    Exact { start: usize, end: usize },
}

/// One [`LEAF_BLOCK`] of leaves in original index order stored in [`SoaCubes`] and segmented into
/// contiguous regime [`LeafRun`]s.
struct LeafBlock {
    total_cubes: usize,
    soa: cav_core::voxel::kernel::SoaCubes,
    runs: Vec<LeafRun>,
}

/// All [`LEAF_BLOCK`]s of a [`WorldSource`] prepared once for 4-wide paired evaluation.
struct PreparedLeaves {
    blocks: Vec<LeafBlock>,
}

impl PreparedLeaves {
    #[inline]
    fn normalize_order(ord: u8) -> Option<u8> {
        if ord == EXACT_ORDER {
            None
        } else if ord < 4 {
            Some(0)
        } else {
            let clamped = usize::from(ord).min(cav_core::voxel::kernel::MAX_ORDER);
            Some(((clamped & !1) as u8).max(4))
        }
    }

    fn build(cubes: &[Cube], orders: &[u8]) -> Self {
        use cav_core::voxel::kernel::SoaCubes;
        let mut blocks = Vec::with_capacity(cubes.len().div_ceil(LEAF_BLOCK));
        for (b_idx, chunk) in cubes.chunks(LEAF_BLOCK).enumerate() {
            let mut soa = SoaCubes::with_capacity(chunk.len());
            for &(centre, mass, side) in chunk {
                soa.push(centre, mass, side);
            }
            let ord_slice = orders.get(b_idx * LEAF_BLOCK..).unwrap_or(&[]);
            let ord_slice = &ord_slice[..ord_slice.len().min(chunk.len())];
            let mut runs = Vec::new();
            if ord_slice.is_empty() {
                if !chunk.is_empty() {
                    runs.push(LeafRun::Exact { start: 0, end: chunk.len() });
                }
            } else {
                let mut start = 0usize;
                let mut cur = Self::normalize_order(ord_slice[0]);
                for i in 1..chunk.len() {
                    let next = ord_slice.get(i).copied().and_then(Self::normalize_order);
                    if next != cur {
                        match cur {
                            Some(order) => runs.push(LeafRun::Series { start, end: i, order }),
                            None => runs.push(LeafRun::Exact { start, end: i }),
                        }
                        start = i;
                        cur = next;
                    }
                }
                match cur {
                    Some(order) => runs.push(LeafRun::Series { start, end: chunk.len(), order }),
                    None => runs.push(LeafRun::Exact { start, end: chunk.len() }),
                }
            }
            blocks.push(LeafBlock { total_cubes: chunk.len(), soa, runs });
        }
        Self { blocks }
    }
}

/// The order a leaf is read at when the kernel chooses its own ([`cube_difference`]: the series
/// to rounding, the halves, or the prism).
pub const EXACT_ORDER: u8 = u8::MAX;

/// The share of what the walk's ledger and the local expansion's audit leave of the read's
/// tolerance that the leaves' series may spend (TASK-S25-07): their truncation bound, added to
/// both interferometers' ledgers, is at most this of it (so the two together at most twice).
pub const SERIES_SHARE: f64 = 0.25;

/// Each leaf's series order from the read's budget (TASK-S25-07, `docs/slices/S25.md` §7.19) and
/// the bound on what the orders leave out, radians, for each interferometer.
///
/// A leaf at least `R` metres from the atoms' path (the vertical segment from `aim.base` up
/// `aim.height`, which holds every arm point) whose series converges there takes the lowest order
/// whose bound ([`cav_core::voxel::kernel::series_bound`]) is at most `ε` of its monopole, so that
/// at every arm point the series leaves out at most `ε|M|/R` and between the two arm points
/// `2ε|M|/R`; through the flight that is at most `aim.per × 2ε Σ|M|/R` radians on each
/// interferometer (the quadrature's weights are positive). `ε` is chosen so that this is
/// `budget`, and never below the kernel's own [`cav_core::voxel::kernel::SERIES_EPSILON`]; the
/// bound returned is the orders' own (each leaf's bound at its order, not `ε`), at most `budget`.
/// A leaf whose series does not converge at `ε` (one within reach of the path) keeps
/// [`EXACT_ORDER`]: the kernel's own way, its error the kernel's rounding as before.
#[must_use]
pub fn budgeted_orders(cubes: &[Cube], aim: &walk::Aim, budget: f64) -> (Vec<u8>, f64) {
    use cav_core::voxel::kernel::{SERIES_EPSILON, order_within, series_bound};
    let reach = |side: f64| side * 3f64.sqrt() / 2.0;
    let near: Vec<f64> = cubes.iter().map(|&(c, _, _)| to_segment(c, aim.base, aim.height)).collect();
    let weight: f64 = cubes
        .iter()
        .zip(&near)
        .filter(|((_, _, side), r)| **r > reach(*side))
        .map(|((_, mass, _), r)| 2.0 * mass.abs() / r)
        .sum();
    let positive = |v: f64| v > 0.0 && v.is_finite();
    if !positive(budget) || !positive(weight) || !positive(aim.per) {
        return (Vec::new(), 0.0);
    }
    let epsilon = (budget / (aim.per * weight)).max(SERIES_EPSILON);
    let mut bound = 0.0;
    let orders = cubes
        .iter()
        .zip(&near)
        .map(|(&(_, mass, side), &r)| {
            if r <= reach(side) {
                return EXACT_ORDER;
            }
            match order_within(side, r, epsilon) {
                Some(order) => {
                    bound += 2.0 * mass.abs() * series_bound(order, side, r) / r;
                    order as u8
                }
                None => EXACT_ORDER,
            }
        })
        .collect();
    (orders, aim.per * bound)
}

/// The share of what the walk's ledger and the local expansion's audit leave of the read's
/// tolerance that the near leaves' budgeted split may spend (TASK-S25-06): its truncation bound,
/// added to both interferometers' ledgers, is at most this of it. With [`SERIES_SHARE`] the two
/// spend at most `2 × (SERIES_SHARE + SPLIT_SHARE)` of what was left, which is all of it.
pub const SPLIT_SHARE: f64 = 0.25;

/// The most times a near leaf is halved by [`split_near`] (TASK-S25-06): a leaf that is not read
/// by series alone within this many halvings is left to the kernel's own way whole. One: the
/// kernel reads a leaf within three sides of a point by its closed form in about 1 µs, and the
/// 36 to 64 pieces of a second halving cost more than that; one halving's 8 pieces cost 0.5 to
/// 0.8 µs (`near_leaves_measured`, `docs/slices/S25.md` §7.24).
pub const MAX_BUDGET_SPLIT: u32 = 1;

/// The most rounds [`split_near`] takes to find its `ε`: each round that overshoots the budget
/// tries a smaller one; past this many the near leaves are left to the kernel's own way.
const MAX_SPLIT_ROUNDS: usize = 16;

/// The near leaves of a read split as its budget allows ([`split_near`]).
#[derive(Clone, Debug, PartialEq)]
pub struct NearSplit {
    /// The leaves as they are read: each far leaf as it was, each near one as the pieces it was
    /// split into (exact: eight uniform halves of a uniform cube are the cube), in the order of
    /// the leaves they came from, a split leaf's pieces in octant order.
    pub cubes: Vec<Cube>,
    /// Each of `cubes`' series order ([`EXACT_ORDER`]: the kernel's own way), as
    /// [`WorldSource::orders`].
    pub orders: Vec<u8>,
    /// The bound on what the split's series leave out, radians, on each interferometer: at most
    /// the budget given.
    pub bound: f64,
    /// How many near leaves were split.
    pub split: usize,
    /// How many pieces, near leaves whole or their pieces, are left to the kernel's own way.
    pub exact: usize,
    /// The `ε` (a fraction of each piece's monopole) the pieces' orders were chosen by; 0 when
    /// nothing was split.
    pub epsilon: f64,
}

/// The near leaves' error-bounded split, stopped where the read's budget allows (TASK-S25-06,
/// `docs/slices/S25.md` §7.24). A leaf whose series does not converge within the read's budget
/// at the atoms' path ([`EXACT_ORDER`] in `orders`, from [`budgeted_orders`]) was read by the
/// kernel's own split, which halves it at every point of the flight until each half's series
/// converges to the rounding of one `f64` (the near leaves' 17 to 68 µs a call). Here it is
/// halved once for the whole flight, against the atoms' path (the vertical segment from
/// `aim.base` up `aim.height`, which holds every arm point), each piece taking the lowest series
/// order whose bound ([`cav_core::voxel::kernel::series_bound`]) is at most `ε` of its monopole at
/// its distance from the path, as [`budgeted_orders`] does for whole leaves. A piece within reach
/// of the path, or still not converging after [`MAX_BUDGET_SPLIT`] halvings, is left to the
/// kernel's own way.
///
/// The bound (the pieces' own, `2|m| series_bound(L)/R` summed, through the flight by `per`, as
/// [`budgeted_orders`]'s) is at most `budget`: `ε` is found by trying the budget over the near
/// leaves' monopoles and halving (by the overshoot) until the bound fits, never below the
/// kernel's own [`cav_core::voxel::kernel::SERIES_EPSILON`]; failing that nothing is split.
/// `max_depth` is [`MAX_BUDGET_SPLIT`] for a read, other depths only to measure.
#[must_use]
pub fn split_near(cubes: &[Cube], orders: &[u8], aim: &walk::Aim, budget: f64, max_depth: u32) -> NearSplit {
    use cav_core::voxel::kernel::SERIES_EPSILON;
    let reach = |side: f64| side * 3f64.sqrt() / 2.0;
    let near = |i: usize| orders.get(i).is_none_or(|&o| o == EXACT_ORDER);
    let unsplit = || NearSplit {
        cubes: cubes.to_vec(),
        orders: if orders.is_empty() { Vec::new() } else { orders.to_vec() },
        bound: 0.0,
        split: 0,
        exact: (0..cubes.len()).filter(|&i| near(i)).count(),
        epsilon: 0.0,
    };
    let positive = |v: f64| v > 0.0 && v.is_finite();
    // The near leaves' monopoles at the path: the first try at `ε`.
    let weight: f64 = (0..cubes.len())
        .filter(|&i| near(i))
        .map(|i| {
            let (c, mass, side) = cubes[i];
            let r = to_segment(c, aim.base, aim.height);
            if r > reach(side) { 2.0 * mass.abs() / r } else { 0.0 }
        })
        .sum();
    if !positive(budget) || !positive(weight) || !positive(aim.per) {
        return unsplit();
    }
    let mut epsilon = (budget / (aim.per * weight)).max(SERIES_EPSILON);
    for _ in 0..MAX_SPLIT_ROUNDS {
        let mut bound = 0.0;
        for i in (0..cubes.len()).filter(|&i| near(i)) {
            near_pieces(cubes[i], epsilon, aim, max_depth, &mut |_, _, b| bound += b);
        }
        let bound = aim.per * bound;
        if bound <= budget {
            let mut out = NearSplit {
                cubes: Vec::with_capacity(cubes.len()),
                orders: Vec::with_capacity(cubes.len()),
                bound,
                split: 0,
                exact: 0,
                epsilon,
            };
            for (i, &cube) in cubes.iter().enumerate() {
                if !near(i) {
                    out.cubes.push(cube);
                    out.orders.push(orders[i]);
                    continue;
                }
                let before = out.cubes.len();
                near_pieces(cube, epsilon, aim, max_depth, &mut |piece, order, _| {
                    out.cubes.push(piece);
                    out.orders.push(order);
                    if order == EXACT_ORDER {
                        out.exact += 1;
                    }
                });
                if out.cubes.len() > before + 1 {
                    out.split += 1;
                }
            }
            return out;
        }
        if epsilon <= SERIES_EPSILON {
            break;
        }
        epsilon = (0.5 * epsilon * budget / bound).max(SERIES_EPSILON);
    }
    unsplit()
}

/// One near leaf's plan ([`split_near`]): each piece it is read as, in octant order, to `visit`
/// with its series order ([`EXACT_ORDER`] for the kernel's own way) and the bound on what that
/// order leaves out of `(V(upper) − V(lower))/G` at any two points of the atoms' path, kg/m
/// (`2|m| series_bound(L, s, R)/R`, `R` the piece's distance from the path; 0 for the kernel's
/// own way). A piece clear of the path (farther than its circumradius) whose series converges at
/// `epsilon` there takes it; otherwise it is halved, but only when every one of its pieces, at
/// most `max_depth` halvings down, then takes a series: a split that leaves any piece to the
/// kernel's own way is not made, and the leaf is read the kernel's own way whole (a piece by the
/// path costs the kernel as much as the leaf did, so such a split is slower: measured in §7.24).
pub fn near_pieces(
    cube: Cube,
    epsilon: f64,
    aim: &walk::Aim,
    max_depth: u32,
    visit: &mut dyn FnMut(Cube, u8, f64),
) {
    use cav_core::voxel::kernel::{order_within, series_bound};
    let order = |(c, _, side): Cube| {
        let r = to_segment(c, aim.base, aim.height);
        if r > side * 3f64.sqrt() / 2.0 { order_within(side, r, epsilon).map(|o| (o, r)) } else { None }
    };
    let halves = |(c, mass, side): Cube| {
        let q = 0.25 * side;
        std::array::from_fn::<Cube, 8, _>(|i| {
            let o = Vec3::new(
                if i & 1 == 0 { -q } else { q },
                if i & 2 == 0 { -q } else { q },
                if i & 4 == 0 { -q } else { q },
            );
            (c + o, 0.125 * mass, 0.5 * side)
        })
    };
    // Whether `cube` is read by series alone within `depth` more halvings.
    fn by_series(
        cube: Cube,
        depth: u32,
        order: &dyn Fn(Cube) -> Option<(usize, f64)>,
        halves: &dyn Fn(Cube) -> [Cube; 8],
    ) -> bool {
        order(cube).is_some()
            || (depth > 0 && halves(cube).into_iter().all(|h| by_series(h, depth - 1, order, halves)))
    }
    // `cube` read by series (`by_series` said it can be): its pieces to `visit`.
    fn go(
        cube: Cube,
        order: &dyn Fn(Cube) -> Option<(usize, f64)>,
        halves: &dyn Fn(Cube) -> [Cube; 8],
        visit: &mut dyn FnMut(Cube, u8, f64),
    ) {
        match order(cube) {
            Some((l, r)) => visit(cube, l as u8, 2.0 * cube.1.abs() * series_bound(l, cube.2, r) / r),
            None => halves(cube).into_iter().for_each(|h| go(h, order, halves, visit)),
        }
    }
    if by_series(cube, max_depth, &order, &halves) {
        go(cube, &order, &halves, visit);
    } else {
        visit(cube, EXACT_ORDER, 0.0);
    }
}

/// Leaves a [`WorldSource`] sums on one thread: past this, its leaves are summed in blocks of
/// this many on [`crate::read::threads`] threads and the blocks' sums added in order, so the bits
/// do not depend on the number of threads.
pub const LEAF_BLOCK: usize = 1 << 12;

/// `(V(upper) − V(lower))/G` of `cubes` at the line through `tower`, kg/m, in order, each at its
/// order of `orders` (the same length, or empty: every one the kernel's own way).
#[cfg(test)]
fn leaves_at(cubes: &[Cube], orders: &[u8], tower: Vec3, height: f64, lower: f64, upper: f64) -> f64 {
    use cav_core::voxel::kernel::{KernelCounts, cube_difference_counted, series_terms_for_order};
    let mut kc = KernelCounts::default();
    let mut sum = 0.0;
    for (i, &(centre, mass, side)) in cubes.iter().enumerate() {
        let at = centre - tower;
        let (below, above) = (height + lower - at.z, height + upper - at.z);
        sum += match orders.get(i) {
            Some(&order) if order != EXACT_ORDER => {
                let ord = usize::from(order);
                kc.series += 1;
                kc.series_terms += series_terms_for_order(ord);
                cav_core::voxel::kernel::series_difference(
                    mass,
                    side,
                    [-at.x, -at.y],
                    below,
                    above,
                    lower - upper,
                    ord,
                )
            }
            _ => {
                let (v, c) = cube_difference_counted(mass, side, [-at.x, -at.y], below, above, lower - upper);
                kc.add_assign(c);
                v
            }
        };
    }
    if !cubes.is_empty() {
        cav_prof::count!(work, "read.kernel_calls", cubes.len() as u64);
        cav_prof::count!(work, "read.kernel_series", kc.series);
        cav_prof::count!(work, "read.kernel_split", kc.split);
        cav_prof::count!(work, "read.kernel_prism", kc.prism);
        cav_prof::count!(work, "read.series_terms", kc.series_terms);
    }
    #[cfg(feature = "prof-poison")]
    let sum = cav_prof::poison(sum);
    #[cfg(all(test, not(feature = "prof-poison")))]
    let sum = if SumFault::asked() == SumFault::ProfPoison
        && cav_prof::state() != cav_prof::State::Off
        && sum.is_finite()
    {
        sum.next_up()
    } else {
        sum
    };
    sum
}

/// A test's fault in how the leaves' blocks are added (TASK-S25-28), asked for with
/// [`crate::pool::with_fault`] (so a test running beside it is not touched).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum SumFault {
    /// As built: each block's sum kept apart and the sums added in block order.
    None = 0,
    /// The blocks dealt to the workers in turn (block `i` to worker `i mod workers`), each
    /// worker's added in order, and the workers' sums added: the same bits for one thread count,
    /// other bits for another (the control of `the_leaves_sum_the_same_on_any_thread_count`).
    ByWorker,
    /// The last block's sum left out whenever more than one thread reads: the control of
    /// `the_read_is_the_same_on_any_thread_count`, a fault the read's bits must show.
    LastLost,
    /// Adds 1 ulp (`next_up`) to each leaf-block sum and tower ledger when `PROF_STATE != Off`:
    /// the in-process control arm of `PR-P1` (`TASK-S25-35`, `docs/research/profiler.md` §2.6).
    ProfPoison,
}

#[cfg(test)]
impl SumFault {
    /// The fault asked for on this thread ([`crate::pool::fault`]).
    fn asked() -> Self {
        [Self::None, Self::ByWorker, Self::LastLost, Self::ProfPoison]
            .into_iter()
            .find(|f| *f as u8 == crate::pool::fault())
            .unwrap_or(Self::None)
    }
}

/// Paired interferometer evaluation of one [`LeafBlock`] across both `heights`, preserving
/// exact bit-identical summation order, deterministic `work.*` kernel counters, and profiler
/// poison hooks.
fn eval_leaf_block_paired(
    block: &LeafBlock,
    tower: Vec3,
    heights: [f64; 2],
    lower: f64,
    upper: f64,
) -> [f64; 2] {
    use cav_core::voxel::kernel::{KernelCounts, series_terms_for_order};
    let mut kc = KernelCounts::default();
    let mut sums = [0.0; 2];
    let soa = &block.soa;
    for run in &block.runs {
        match *run {
            LeafRun::Series { start, end, order } => {
                let ord = usize::from(order);
                let n = (end - start) as u64;
                kc.series += 2 * n;
                kc.series_terms += 2 * n * series_terms_for_order(ord);
                soa.sum_series_range_paired_into(start..end, &mut sums, tower, heights, lower, upper, ord);
            }
            LeafRun::Exact { start, end } => {
                soa.sum_adaptive_range_paired_into::<true, true>(
                    start..end,
                    &mut sums,
                    &mut kc,
                    tower,
                    heights,
                    lower,
                    upper,
                );
            }
        }
    }
    if block.total_cubes > 0 {
        cav_prof::count!(work, "read.kernel_calls", 2 * block.total_cubes as u64);
        cav_prof::count!(work, "read.kernel_series", kc.series);
        cav_prof::count!(work, "read.kernel_split", kc.split);
        cav_prof::count!(work, "read.kernel_prism", kc.prism);
        cav_prof::count!(work, "read.series_terms", kc.series_terms);
    }
    #[cfg(any(feature = "prof-poison", test))]
    for s in &mut sums {
        #[cfg(feature = "prof-poison")]
        {
            *s = cav_prof::poison(*s);
        }
        #[cfg(all(test, not(feature = "prof-poison")))]
        if SumFault::asked() == SumFault::ProfPoison
            && cav_prof::state() != cav_prof::State::Off
            && s.is_finite()
        {
            *s = s.next_up();
        }
    }
    sums
}

impl Source for WorldSource {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, _time: Time) -> [f64; 2] {
        let prepared = self.prepared.get_or_init(|| PreparedLeaves::build(&self.cubes, &self.orders));
        let blocks = &prepared.blocks;
        let leaves = if blocks.is_empty() {
            [0.0; 2]
        } else if blocks.len() == 1 {
            let b = &blocks[0];
            if b.total_cubes >= 256 {
                cav_prof::span!(L2, "read.leaf_block", b.total_cubes as u32);
                eval_leaf_block_paired(b, tower, heights, lower, upper)
            } else {
                eval_leaf_block_paired(b, tower, heights, lower, upper)
            }
        } else {
            let next = AtomicUsize::new(0);
            let sums: Vec<Mutex<[f64; 2]>> = blocks.iter().map(|_| Mutex::new([0.0; 2])).collect();
            let work = || {
                loop {
                    let at = next.fetch_add(1, AtomicOrdering::Relaxed);
                    let Some(block) = blocks.get(at) else { break };
                    let sum = if block.total_cubes >= 256 {
                        cav_prof::span!(L2, "read.leaf_block", block.total_cubes as u32);
                        eval_leaf_block_paired(block, tower, heights, lower, upper)
                    } else {
                        eval_leaf_block_paired(block, tower, heights, lower, upper)
                    };
                    *sums[at].lock().unwrap_or_else(PoisonError::into_inner) = sum;
                }
            };
            let workers = crate::read::threads().clamp(1, blocks.len());
            // Each block runs the queue's loop; a block that starts late finds it empty.
            crate::pool::run(workers, workers, &|_| work());
            let sums: Vec<[f64; 2]> =
                sums.into_iter().map(|s| s.into_inner().unwrap_or_else(PoisonError::into_inner)).collect();
            #[cfg(test)]
            match SumFault::asked() {
                SumFault::None | SumFault::ProfPoison => {}
                SumFault::ByWorker => {
                    let s0: f64 = (0..workers)
                        .map(|w| sums.iter().skip(w).step_by(workers).map(|s| s[0]).sum::<f64>())
                        .sum();
                    let s1: f64 = (0..workers)
                        .map(|w| sums.iter().skip(w).step_by(workers).map(|s| s[1]).sum::<f64>())
                        .sum();
                    let far = self.far.at_paired(tower, heights, lower, upper);
                    return [s0 + far[0], s1 + far[1]];
                }
                SumFault::LastLost if workers > 1 => {
                    let k0: f64 = sums[..sums.len() - 1].iter().map(|s| s[0]).sum();
                    let k1: f64 = sums[..sums.len() - 1].iter().map(|s| s[1]).sum();
                    let far = self.far.at_paired(tower, heights, lower, upper);
                    return [k0 + far[0], k1 + far[1]];
                }
                SumFault::LastLost => {}
            }
            let mut total = [0.0; 2];
            for s in sums {
                total[0] += s[0];
                total[1] += s[1];
            }
            total
        };
        let far = self.far.at_paired(tower, heights, lower, upper);
        [leaves[0] + far[0], leaves[1] + far[1]]
    }
}

/// Evaluates [`walk::LedgerSource`] across `nodes` for both interferometers in a single pass,
/// tiling across `nodes` blocks on [`crate::read::threads`] threads with closed-form geometric
/// tails and 4-wide `[f64; 4]` SIMD while preserving deterministic block-order reduction.
fn ledger_read(
    reader: &Reader,
    tower: Vec3,
    nodes: &[cav_core::voxel::summary::Summary],
    rule: walk::Rule,
    readout: f64,
) -> cav_core::forward::Reading {
    use cav_core::forward::Reading;
    use cav_core::voxel::summary::{ABSOLUTE_ORDERS, Summary};
    if nodes.is_empty() {
        return Reading { lower: 0.0, upper: 0.0 };
    }
    if matches!(rule, walk::Rule::Broken) {
        return reader.read(tower, &walk::LedgerSource { nodes, rule }, readout);
    }
    let heights = [0.0, reader.instrument().ifo_separation];
    let mut segs: Vec<(f64, f64, f64, f64)> = Vec::new();
    reader.visit(0, &[], &mut |node| {
        let min_rise = node.lower.min(node.upper);
        let z0_lo = tower.z + heights[0] + min_rise;
        let z0_hi = tower.z + heights[1] + min_rise;
        let z1 = (node.upper - node.lower).abs();
        segs.push((node.weight, z0_lo, z0_hi, z1));
    });
    if segs.is_empty() {
        return Reading { lower: 0.0, upper: 0.0 };
    }
    let cap_by_value = matches!(rule, walk::Rule::Multipole);
    let eval_one_seg = |n: &Summary, horiz_sq: f64, z0: f64, z1: f64| -> f64 {
        let dz = (z0 - n.centre.z).max(n.centre.z - z0 - z1).max(0.0);
        let dist = (horiz_sq + dz * dz).sqrt();
        if cap_by_value { n.bound(dist, z1) } else { rule.bound(n, dist, z1) }
    };
    let eval_block = |block: &[Summary]| -> [f64; 2] {
        let mut acc = [0.0; 2];
        let chunks = block.len() / 4;
        let rem = chunks * 4;
        for c in 0..chunks {
            let b = c * 4;
            let ns = [&block[b], &block[b + 1], &block[b + 2], &block[b + 3]];
            let first = if cap_by_value { ns[0].kept + 1 } else { 4 };
            let uniform = (!cap_by_value
                || (ns[1].kept == ns[0].kept && ns[2].kept == ns[0].kept && ns[3].kept == ns[0].kept))
                && !ns[0].is_empty()
                && !ns[1].is_empty()
                && !ns[2].is_empty()
                && !ns[3].is_empty()
                && (first == 6 || first == 4);
            if !uniform {
                for n in ns {
                    let dx = n.centre.x - tower.x;
                    let dy = n.centre.y - tower.y;
                    let horiz_sq = dx * dx + dy * dy;
                    for &(w, z0_lo, z0_hi, z1) in &segs {
                        acc[0] += w * eval_one_seg(n, horiz_sq, z0_lo, z1);
                        acc[1] += w * eval_one_seg(n, horiz_sq, z0_hi, z1);
                    }
                }
                continue;
            }
            let dx = [
                ns[0].centre.x - tower.x,
                ns[1].centre.x - tower.x,
                ns[2].centre.x - tower.x,
                ns[3].centre.x - tower.x,
            ];
            let dy = [
                ns[0].centre.y - tower.y,
                ns[1].centre.y - tower.y,
                ns[2].centre.y - tower.y,
                ns[3].centre.y - tower.y,
            ];
            let horiz_sq = [
                dx[0] * dx[0] + dy[0] * dy[0],
                dx[1] * dx[1] + dy[1] * dy[1],
                dx[2] * dx[2] + dy[2] * dy[2],
                dx[3] * dx[3] + dy[3] * dy[3],
            ];
            let cz = [ns[0].centre.z, ns[1].centre.z, ns[2].centre.z, ns[3].centre.z];
            let reach = [ns[0].reach, ns[1].reach, ns[2].reach, ns[3].reach];
            let a16 = [
                ns[0].absolute[ABSOLUTE_ORDERS - 1],
                ns[1].absolute[ABSOLUTE_ORDERS - 1],
                ns[2].absolute[ABSOLUTE_ORDERS - 1],
                ns[3].absolute[ABSOLUTE_ORDERS - 1],
            ];
            let mut lane0 = [0.0; 4];
            let mut lane1 = [0.0; 4];
            for &(w, z0_lo, z0_hi, z1) in &segs {
                for (lane, z0) in [(&mut lane0, z0_lo), (&mut lane1, z0_hi)] {
                    let dz = [
                        (z0 - cz[0]).max(cz[0] - z0 - z1).max(0.0),
                        (z0 - cz[1]).max(cz[1] - z0 - z1).max(0.0),
                        (z0 - cz[2]).max(cz[2] - z0 - z1).max(0.0),
                        (z0 - cz[3]).max(cz[3] - z0 - z1).max(0.0),
                    ];
                    let dist = [
                        (horiz_sq[0] + dz[0] * dz[0]).sqrt(),
                        (horiz_sq[1] + dz[1] * dz[1]).sqrt(),
                        (horiz_sq[2] + dz[2] * dz[2]).sqrt(),
                        (horiz_sq[3] + dz[3] * dz[3]).sqrt(),
                    ];
                    let bad_lane = |d: f64, r: f64| {
                        d.partial_cmp(&r) != Some(std::cmp::Ordering::Greater)
                            || (r * (1.0 / d)).partial_cmp(&0.9) != Some(std::cmp::Ordering::Less)
                    };
                    if z1 == 0.0
                        || bad_lane(dist[0], reach[0])
                        || bad_lane(dist[1], reach[1])
                        || bad_lane(dist[2], reach[2])
                        || bad_lane(dist[3], reach[3])
                    {
                        for k in 0..4 {
                            lane[k] += w * if cap_by_value {
                                ns[k].bound(dist[k], z1)
                            } else {
                                rule.bound(ns[k], dist[k], z1)
                            };
                        }
                        continue;
                    }
                    let inv_d = [1.0 / dist[0], 1.0 / dist[1], 1.0 / dist[2], 1.0 / dist[3]];
                    let q =
                        [reach[0] * inv_d[0], reach[1] * inv_d[1], reach[2] * inv_d[2], reach[3] * inv_d[3]];
                    let inv_d2 =
                        [inv_d[0] * inv_d[0], inv_d[1] * inv_d[1], inv_d[2] * inv_d[2], inv_d[3] * inv_d[3]];
                    let inv_d4 = [
                        inv_d2[0] * inv_d2[0],
                        inv_d2[1] * inv_d2[1],
                        inv_d2[2] * inv_d2[2],
                        inv_d2[3] * inv_d2[3],
                    ];
                    let mut scale = if first == 6 {
                        [
                            inv_d4[0] * inv_d4[0],
                            inv_d4[1] * inv_d4[1],
                            inv_d4[2] * inv_d4[2],
                            inv_d4[3] * inv_d4[3],
                        ]
                    } else {
                        [
                            inv_d4[0] * inv_d2[0],
                            inv_d4[1] * inv_d2[1],
                            inv_d4[2] * inv_d2[2],
                            inv_d4[3] * inv_d2[3],
                        ]
                    };
                    let inv_z1 = 2.0 / z1;
                    let value = [dist[0] * inv_z1, dist[1] * inv_z1, dist[2] * inv_z1, dist[3] * inv_z1];
                    let mut sum = [0.0; 4];
                    for l in first..ABSOLUTE_ORDERS {
                        let lp1 = (l + 1) as f64;
                        let f = if cap_by_value {
                            [lp1.min(value[0]), lp1.min(value[1]), lp1.min(value[2]), lp1.min(value[3])]
                        } else {
                            [lp1; 4]
                        };
                        sum[0] += f[0] * ns[0].absolute[l] * scale[0];
                        sum[1] += f[1] * ns[1].absolute[l] * scale[1];
                        sum[2] += f[2] * ns[2].absolute[l] * scale[2];
                        sum[3] += f[3] * ns[3].absolute[l] * scale[3];
                        scale[0] *= inv_d[0];
                        scale[1] *= inv_d[1];
                        scale[2] *= inv_d[2];
                        scale[3] *= inv_d[3];
                    }
                    let inv_d18 = [
                        inv_d4[0] * inv_d4[0] * inv_d4[0] * inv_d4[0] * inv_d2[0],
                        inv_d4[1] * inv_d4[1] * inv_d4[1] * inv_d4[1] * inv_d2[1],
                        inv_d4[2] * inv_d4[2] * inv_d4[2] * inv_d4[2] * inv_d2[2],
                        inv_d4[3] * inv_d4[3] * inv_d4[3] * inv_d4[3] * inv_d2[3],
                    ];
                    for k in 0..4 {
                        let last = a16[k] * inv_d18[k];
                        let qk = q[k];
                        let inv_omq = 1.0 / (1.0 - qk);
                        let tail = if !cap_by_value {
                            qk * inv_omq * (17.0 + inv_omq)
                        } else if value[k] <= 18.0 {
                            value[k] * qk * inv_omq
                        } else {
                            let mut tf = qk * inv_omq * (17.0 + inv_omq);
                            let k_cap = (value[k] - 17.0).floor();
                            if k_cap < 100.0 || (qk >= 0.5 && k_cap < 4000.0) {
                                let qm1 = qk.powi(k_cap as i32 + 1);
                                tf -= qm1 * inv_omq * ((18.0 + k_cap - value[k]) + qk * inv_omq);
                            }
                            tf
                        };
                        sum[k] += last * tail;
                        lane[k] += w * z1 * sum[k];
                    }
                }
            }
            acc[0] += (lane0[0] + lane0[1]) + (lane0[2] + lane0[3]);
            acc[1] += (lane1[0] + lane1[1]) + (lane1[2] + lane1[3]);
        }
        for n in &block[rem..] {
            let dx = n.centre.x - tower.x;
            let dy = n.centre.y - tower.y;
            let horiz_sq = dx * dx + dy * dy;
            for &(w, z0_lo, z0_hi, z1) in &segs {
                acc[0] += w * eval_one_seg(n, horiz_sq, z0_lo, z1);
                acc[1] += w * eval_one_seg(n, horiz_sq, z0_hi, z1);
            }
        }
        acc
    };
    const LEDGER_BLOCK: usize = 512;
    let workers = crate::read::threads();
    let total = if nodes.len() <= LEDGER_BLOCK {
        eval_block(nodes)
    } else if workers <= 1 {
        let mut out = [0.0; 2];
        for block in nodes.chunks(LEDGER_BLOCK) {
            let s = eval_block(block);
            out[0] += s[0];
            out[1] += s[1];
        }
        out
    } else {
        let blocks: Vec<&[Summary]> = nodes.chunks(LEDGER_BLOCK).collect();
        let next = AtomicUsize::new(0);
        let sums: Vec<Mutex<[f64; 2]>> = blocks.iter().map(|_| Mutex::new([0.0; 2])).collect();
        let work = || {
            loop {
                let at = next.fetch_add(1, AtomicOrdering::Relaxed);
                let Some(block) = blocks.get(at) else { break };
                let s = eval_block(block);
                *sums[at].lock().unwrap_or_else(PoisonError::into_inner) = s;
            }
        };
        let workers = workers.clamp(1, blocks.len());
        crate::pool::run(workers, workers, &|_| work());
        let mut out = [0.0; 2];
        for m in sums {
            let s = m.into_inner().unwrap_or_else(PoisonError::into_inner);
            out[0] += s[0];
            out[1] += s[1];
        }
        out
    };
    let scale = reader.instrument().phase_scale();
    Reading { lower: scale * total[0], upper: scale * total[1] }
}

/// A source that reads `1 kg/m` at every instant: what turns kg/m into radians for a reader.
struct Unit;

impl Source for Unit {
    fn difference(&self, _: Vec3, _: [f64; 2], _: f64, _: f64, _: Time) -> [f64; 2] {
        [1.0; 2]
    }
}

/// Radians the flight of `reader` at `base` makes of 1 kg/m held at every instant, the two
/// interferometers' added: the walk's [`walk::Aim::per`].
#[must_use]
pub fn radians_per_kg_m(reader: &Reader, base: Vec3, readout: f64) -> f64 {
    let per = reader.read(base, &Unit, readout);
    per.lower.abs() + per.upper.abs()
}

/// The chunks `keys` (sorted, each once) made from the pieces, each as its leaves and its own
/// tree's blocks ([`inner::ChunkTree`]), on [`crate::read::threads`] threads, in key order.
/// `Ok(None)` when cancelled.
///
/// # Errors
/// When a chunk cannot be voxelised: the first such by key, whatever the threads.
pub fn open(
    world: &World,
    keys: &[ChunkKey],
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<Option<Vec<inner::ChunkTree>>, String> {
    if keys.is_empty() {
        return Ok(Some(Vec::new()));
    }
    cav_prof::span!(L1, "read.chunk_open", keys.len() as u32);
    type Made = (usize, Result<inner::ChunkTree, String>);
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let was_cancelled = AtomicBool::new(false);
    let found: Mutex<Vec<Made>> = Mutex::new(Vec::with_capacity(keys.len()));
    let work = || {
        let mut mine: Vec<Made> = Vec::new();
        while !stop.load(AtomicOrdering::Relaxed) {
            let first = next.fetch_add(1, AtomicOrdering::Relaxed);
            if first >= keys.len() {
                break;
            }
            cav_prof::span!(L2, "chunk.voxelise");
            let mut cur = Some(first);
            for _ in 0..16 {
                let at = match cur.take() {
                    Some(a) => a,
                    None => {
                        if stop.load(AtomicOrdering::Relaxed) {
                            break;
                        }
                        let a = next.fetch_add(1, AtomicOrdering::Relaxed);
                        if a >= keys.len() {
                            break;
                        }
                        a
                    }
                };
                if cancelled() {
                    was_cancelled.store(true, AtomicOrdering::Relaxed);
                    stop.store(true, AtomicOrdering::Relaxed);
                    break;
                }
                let key = keys[at];
                let made = world.read_leaves(key).map(|read| {
                    read.map_or_else(
                        || inner::ChunkTree::empty(key),
                        |read| inner::ChunkTree::of_leaves(&world.grid, read, inner::Tightness::default()),
                    )
                });
                if made.is_err() {
                    stop.store(true, AtomicOrdering::Relaxed);
                }
                mine.push((at, made));
            }
        }
        found.lock().unwrap_or_else(PoisonError::into_inner).extend(mine);
    };
    let workers = crate::read::threads().clamp(1, keys.len().max(1));
    // Each block runs the queue's loop; a block that starts late finds it empty.
    crate::pool::run(workers, workers, &|_| work());
    if was_cancelled.load(AtomicOrdering::Relaxed) {
        return Ok(None);
    }
    let mut found = found.into_inner().unwrap_or_else(PoisonError::into_inner);
    found.sort_by_key(|(at, _)| *at);
    let mut out = Vec::with_capacity(found.len());
    for (at, made) in found {
        out.push(made.map_err(|why| format!("chunk {:?}: {why}", keys[at].to_array()))?);
    }
    Ok(Some(out))
}

/// What reading the world at one tower found.
#[derive(Clone, Debug)]
pub struct TowerRead {
    /// The reading, with the quadrature's audit: the departures' and, on a base, the base's added
    /// (estimates added, settled when both are).
    pub audited: Audited,
    /// The pieces' part alone (on a patch, the same as `audited`): what the walk, its ledger and
    /// the local expansion are of. On a base the pieces are departures from it, signed.
    pub departures: Audited,
    /// The base's closed form read alone ([`base::Base::source`], audited to the phase
    /// tolerance), or `None` on a patch.
    pub base: Option<Audited>,
    /// The base's gradiometer read on its own, differenced node by node without cancellation
    /// ([`base::Differenced`], audited to the phase tolerance): its `reading.lower` is the
    /// gradiometer, lower minus upper, radians, and its `reading.upper` is zero. `None` on a
    /// patch.
    pub base_gradiometer: Option<Audited>,
    /// The gradiometer, lower minus upper, radians: on a patch `audited`'s two phases
    /// differenced; on a base the departures' differenced plus `base_gradiometer`'s, so that a
    /// planet's 10¹⁰ rad interferometers do not take its digits (`docs/slices/S5.md` §7.22, I1).
    /// It can then differ from `audited.reading.lower − audited.reading.upper` by the rounding of
    /// those two phases (some ulps of each, 1e-4 rad at the largest planet).
    pub gradiometer: f64,
    /// The ledger for each interferometer, radians: the accepted nodes' bounds read through the
    /// flight ([`walk::LedgerSource`]); 0 when the cut accepted nothing.
    pub ledger: [f64; 2],
    /// The tower's cut.
    pub cut: walk::Cut,
    /// What the local expansion of its far field found: its degree, its nodes, its audit
    /// (radians, added to the read's estimate beside the ledger).
    pub local: local::LocalAudit,
    /// The bound on what the leaves' budgeted series orders leave out, radians, on each
    /// interferometer ([`budgeted_orders`], TASK-S25-07): already in `ledger`, both entries.
    pub series: f64,
    /// The bound on what the near leaves' budgeted split leaves out, radians, on each
    /// interferometer ([`split_near`], TASK-S25-06): already in `ledger`, both entries.
    pub split: f64,
    /// How many chunks' changes have been patched into this read since it was made by a walk
    /// (TASK-S25-25, [`patch_tower`]); 0 for a read made afresh. A patched read's `cut`,
    /// `ledger` and `local` are those of the read it was patched from.
    pub patched: usize,
}

impl TowerRead {
    /// The bytes it holds, its cut's lists included: what the world store counts it as.
    #[must_use]
    pub fn bytes(&self) -> usize {
        let cut = &self.cut;
        size_of::<Self>()
            + cut.accepted.capacity() * size_of::<octree::NodeKey>()
            + cut.inner.capacity() * size_of::<inner::InnerKey>()
            + (cut.opened.capacity() + cut.whole.capacity()) * size_of::<ChunkKey>()
            + cut.runs.capacity() * size_of::<(ChunkKey, std::ops::Range<u32>)>()
            + (cut.per_level.capacity() + cut.bounds.capacity()) * size_of::<f64>()
            + cut.stopped.as_ref().map_or(0, String::capacity)
    }
}

/// The most work one flight node of `reader` may do for one point pair, from the read's share of
/// the kernel's work (`share` cube evaluations, [`work_share`]): each node evaluates every leaf
/// and every accepted node (four leaves' worth) at two points for each of two interferometers.
#[must_use]
pub fn max_work(reader: &Reader, share: u64) -> u64 {
    share.checked_div(4 * reader.instrument().node_count(&[])).unwrap_or(u64::MAX)
}

/// The leaves `cut` reads one by one, from `trees` (as [`read_tower`] takes them), in the order
/// the read sums them: the chunks opened whole, then the runs.
///
/// # Errors
/// When a chunk the cut opened is not among `trees`.
pub(crate) fn cut_cubes<T: Borrow<inner::ChunkTree>>(
    trees: &[T],
    cut: &walk::Cut,
) -> Result<Vec<Cube>, String> {
    let mut cubes = Vec::with_capacity(usize::try_from(cut.leaves).unwrap_or(0));
    let tree = |key: &ChunkKey| {
        walk::find_tree(trees, key)
            .map(|at| walk::tree_at(trees, at))
            .map_err(|_| format!("chunk {:?} was opened but not made", key.to_array()))
    };
    for key in &cut.whole {
        cubes.extend_from_slice(&tree(key)?.cubes);
    }
    for (key, run) in &cut.runs {
        cubes.extend_from_slice(&tree(key)?.cubes[run.start as usize..run.end as usize]);
    }
    Ok(cubes)
}

/// Reads the world at the tower `aim` describes (its base, height and flight's scale), with
/// `reader`, at `readout`: the leaves `cut` reads one by one (from `trees`, which hold at least
/// its opened chunks', sorted by key, directly or shared) with the exact kernel, and its accepted nodes by `aim.rule`, the
/// far ones through the tower's local expansion ([`local::Local::gather`], its audit within
/// [`local::LOCAL_SHARE`] of `tolerance`); the quadrature audited to the larger of the phase
/// tolerance and `tolerance` (radians, the world's), within `share` cube evaluations in all.
///
/// # Errors
/// When even the first rule of the read would pass `share`, with the numbers; or a chunk the cut
/// opened is not in `opened`.
#[allow(clippy::too_many_arguments)]
pub fn read_tower<T: Borrow<inner::ChunkTree>>(
    octree: &Octree,
    trees: &[T],
    reader: &Reader,
    aim: &walk::Aim,
    readout: f64,
    tolerance: f64,
    cut: walk::Cut,
    share: u64,
) -> Result<TowerRead, String> {
    cav_prof::span!(L1, "read.tower", cut.leaves as u32);
    #[allow(unused_mut)]
    let (source, mut ledger, series, split) = {
        cav_prof::span!(L1, "read.setup", cut.leaves as u32);
        let cubes = cut_cubes(trees, &cut)?;
        let rule = aim.rule;
        let nodes = walk::far_field(octree, trees, &cut, rule).nodes;
        let along = local::Along {
            base: aim.base,
            height: aim.height,
            per: aim.per,
            share: local::LOCAL_SHARE * tolerance,
            most: local::MAX_LOCAL_DEGREE,
            forced: None,
        };
        let mut source = WorldSource::new(cubes, local::Local::gather(nodes, rule, &along), Vec::new());
        // The ledger: the accepted nodes' bounds read through the flight, the near and the far ones
        // (each reading is of positive bounds through positive weights, so the two add).
        let mut ledger = [0.0; 2];
        for nodes in [&source.far.near.nodes, &source.far.far.nodes] {
            if !nodes.is_empty() {
                let b = ledger_read(reader, aim.base, nodes, rule, readout);
                ledger[0] += b.lower.abs();
                ledger[1] += b.upper.abs();
            }
        }
        // The leaves' series orders from what the walk and the local expansion leave of the
        // tolerance (TASK-S25-07); their bound goes in both interferometers' ledgers.
        let left = tolerance - ledger[0] - ledger[1] - source.far.found.audit;
        let (orders, series) = budgeted_orders(&source.cubes, aim, SERIES_SHARE * left.max(0.0));
        // The near leaves split once for the flight as far as the budget allows (TASK-S25-06); the
        // split's bound in both ledgers too.
        let near = split_near(&source.cubes, &orders, aim, SPLIT_SHARE * left.max(0.0), MAX_BUDGET_SPLIT);
        let split = near.bound;
        source.cubes = near.cubes;
        source.orders = near.orders;
        ledger[0] += series + split;
        ledger[1] += series + split;
        (source, ledger, series, split)
    };
    #[cfg(feature = "prof-poison")]
    {
        ledger[0] = cav_prof::poison(ledger[0]);
        ledger[1] = cav_prof::poison(ledger[1]);
    }
    #[cfg(all(test, not(feature = "prof-poison")))]
    if SumFault::asked() == SumFault::ProfPoison && cav_prof::state() != cav_prof::State::Off {
        if ledger[0].is_finite() {
            ledger[0] = ledger[0].next_up();
        }
        if ledger[1].is_finite() {
            ledger[1] = ledger[1].next_up();
        }
    }
    // Each flight node evaluates every cube, and the far field (an accepted node read directly
    // counted as four cubes, the series by its terms), at two points for each of two
    // interferometers.
    let per_node = 4 * (source.cubes.len() as u64 + source.far.work());
    let first = reader.instrument().node_count(&[]);
    if per_node > 0 && first * per_node > share {
        return Err(format!(
            "{} cubes and {} nodes by their moments × {first} flight nodes is more than the {share} evaluations \
             one read of the world may make; use a smaller world.read.radius, a coarser pitch or a larger \
             world.read.tolerance",
            source.cubes.len(),
            source.far.near.nodes.len() + source.far.far.nodes.len()
        ));
    }
    let max_nodes = share.checked_div(per_node).unwrap_or(u64::MAX);
    // The quadrature is audited to the world's own budget when it is looser than the phase
    // tolerance: a scene that asks for its world within 1e-3 rad does not pay for 1e-10.
    let audited = {
        cav_prof::span!(L1, "read.quadrature", source.cubes.len() as u32);
        reader.read_to_within(aim.base, &source, readout, PHASE_TOLERANCE.max(tolerance), max_nodes)
    };
    cav_prof::count!(work, "read.leaves_read", cut.leaves);
    let gradiometer = audited.reading.lower - audited.reading.upper;
    Ok(TowerRead {
        audited,
        departures: audited,
        base: None,
        base_gradiometer: None,
        gradiometer,
        ledger,
        cut,
        local: source.far.found,
        series,
        split,
        patched: 0,
    })
}

/// The change an edit made, chunk by chunk (TASK-S25-25): each changed chunk's centre (metres,
/// the world's frame) and its leaves after the edit with its leaves before negated, a leaf the
/// edit left as it was dropped from both (what they read cancels: most of a moved building's
/// interior). What [`patch_tower`] reads.
pub type EditChange = Vec<(Vec3, Vec<Cube>)>;

/// The change of an edit ([`EditChange`]) over its `changed` chunks. `after` are the trees of the
/// world after (sorted by key, as [`read_world_in`] holds them); a chunk not among them is
/// voxelised from `after_world`; `before` is the world before the edit. Each chunk's cubes are
/// sorted by their bits, so the patched read does not depend on the order the trees were made in.
///
/// # Errors
/// When a chunk cannot be voxelised.
pub fn edit_cubes<T: Borrow<inner::ChunkTree>>(
    changed: &[ChunkKey],
    after: &[T],
    after_world: &World,
    before: &World,
) -> Result<EditChange, String> {
    let bits =
        |c: &Cube| (c.0.x.to_bits(), c.0.y.to_bits(), c.0.z.to_bits(), c.2.to_bits(), c.1.abs().to_bits());
    let mut out = Vec::with_capacity(changed.len());
    for &chunk in changed {
        let mut cubes = Vec::new();
        match walk::find_tree(after, &chunk) {
            Ok(at) => cubes.extend_from_slice(&walk::tree_at(after, at).cubes),
            Err(_) => {
                if let Some(read) = after_world.read_leaves(chunk)? {
                    cubes.extend(read.cubes);
                }
            }
        }
        if let Some(read) = before.read_leaves(chunk)? {
            cubes.extend(read.cubes.into_iter().map(|(centre, mass, side)| (centre, -mass, side)));
        }
        cubes.sort_by(|a, b| bits(a).cmp(&bits(b)).then(a.1.total_cmp(&b.1)));
        let mut kept: Vec<Cube> = Vec::with_capacity(cubes.len());
        let mut i = 0;
        while i < cubes.len() {
            if i + 1 < cubes.len() && bits(&cubes[i]) == bits(&cubes[i + 1]) && cubes[i].1 == -cubes[i + 1].1
            {
                i += 2;
            } else {
                kept.push(cubes[i]);
                i += 1;
            }
        }
        if !kept.is_empty() {
            out.push((after_world.grid.chunk_box(chunk).centre(), kept));
        }
    }
    Ok(out)
}

/// The share of what a kept read leaves of its tolerance that a patch may spend on reading
/// changed chunks by their expansion rather than leaf by leaf ([`patch_tower`]).
pub const PATCH_SHARE: f64 = 0.5;

/// A tower's read after an edit, patched from its read before (TASK-S25-25, the owner's ruling
/// of 1 Dec 2026 on E2b): `kept`, the read of the world before, plus the edit's change
/// (`change`, [`edit_cubes`]: the changed chunks after, less the same chunks before) read through
/// the same reader, its quadrature audited to the same tolerance. Each changed chunk is read by
/// its octupole expansion where the expansion's bound ([`walk::Rule::bound`], at the chunk's least
/// distance from the atoms' path, over the tower's height) through the flight (`aim.per`) is at
/// most its even share of [`PATCH_SHARE`] of what the kept read leaves of `tolerance` (its ledgers
/// and local audit taken off); else leaf by leaf with the exact kernel.
///
/// It is not the bits of a fresh read (the cut, the quadrature and the order of the sums
/// differ), but within the same kind of bound: the kept read's error is within its ledger and
/// estimate, the change's within its own estimate and the bounds of the chunks read by their
/// expansion (read through the flight, [`walk::LedgerSource`], and added to the ledger), and
/// these add (`a_patched_read_is_a_fresh_read_within_their_ledgers`). Its `cut` and `local` are
/// the kept read's.
///
/// # Errors
/// When the change's quadrature would pass `share` cube evaluations.
#[allow(clippy::too_many_arguments)]
pub fn patch_tower(
    kept: &TowerRead,
    change: &[(Vec3, Vec<Cube>)],
    changed: usize,
    reader: &Reader,
    aim: &walk::Aim,
    readout: f64,
    tolerance: f64,
    share: u64,
) -> Result<TowerRead, String> {
    let along = local::Along {
        base: aim.base,
        height: aim.height,
        per: aim.per,
        share: local::LOCAL_SHARE * tolerance,
        most: local::MAX_LOCAL_DEGREE,
        forced: None,
    };
    let left = tolerance - kept.ledger[0] - kept.ledger[1] - kept.local.audit;
    let each = if change.is_empty() { 0.0 } else { (PATCH_SHARE * left).max(0.0) / change.len() as f64 };
    let mut cubes = Vec::new();
    let mut nodes = Vec::new();
    for (centre, leaves) in change {
        let summary = cav_core::voxel::summary::Summary::of_cubes(*centre, leaves.iter().copied());
        let bound = aim.rule.bound(&summary, to_segment(*centre, aim.base, aim.height), aim.height);
        if leaves.len() > 4 && bound * aim.per <= each {
            nodes.push(summary);
        } else {
            cubes.extend_from_slice(leaves);
        }
    }
    let source = WorldSource::new(cubes, local::Local::gather(nodes, aim.rule, &along), Vec::new());
    let per_node = 4 * (source.cubes.len() as u64 + source.far.work());
    let first = reader.instrument().node_count(&[]);
    if per_node > 0 && first * per_node > share {
        return Err(format!(
            "an edit's {} changed cubes × {first} flight nodes is more than the {share} evaluations one read \
             of the world may make",
            source.cubes.len()
        ));
    }
    let max_nodes = share.checked_div(per_node).unwrap_or(u64::MAX);
    let read_change =
        reader.read_to_within(aim.base, &source, readout, PHASE_TOLERANCE.max(tolerance), max_nodes);
    let mut read = kept.clone();
    for nodes in [&source.far.near.nodes, &source.far.far.nodes] {
        if !nodes.is_empty() {
            let b = ledger_read(reader, aim.base, nodes, aim.rule, readout);
            read.ledger[0] += b.lower.abs();
            read.ledger[1] += b.upper.abs();
        }
    }
    read.audited = add(kept.audited, read_change);
    read.departures = add(kept.departures, read_change);
    read.gradiometer = kept.gradiometer + (read_change.reading.lower - read_change.reading.upper);
    read.patched = kept.patched + changed;
    Ok(read)
}

/// Reads an explicit [`World`] (such as one reloaded from a [`SavedWorld`] carrying sparse edit
/// overrides) at every tower of `spec`, using the same octree, walk and budgeted read arithmetic as
/// [`read_world`]. `Ok(None)` when cancelled.
///
/// # Errors
/// As [`read_world`].
pub fn read_world_of(
    world: &World,
    spec: &crate::SceneSpec,
    readers: &crate::read::Readers,
    readouts: &[f64],
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<Option<WorldRead>, String> {
    let Some(world_spec) = &spec.world else { return Ok(Some(WorldRead::default())) };
    let Some((octree, mut trees)) = build_octree_with_trees(world, cancelled)? else { return Ok(None) };
    let share = work_share(spec);
    let mut cuts = Vec::with_capacity(spec.array.towers.len());
    let mut aims = Vec::with_capacity(spec.array.towers.len());
    for (at, &readout) in readouts.iter().enumerate().take(spec.array.towers.len()) {
        if cancelled() {
            return Ok(None);
        }
        let reader = readers.of(at);
        let aim = aim_of(spec, world_spec, reader, at, readout, share);
        let cut = match world_spec.read.walk {
            WalkKind::Ledger => walk::walk_into_any(&octree, &aim, world, &mut trees, cancelled)?,
            WalkKind::Rings => {
                let tolerance = world_spec.read.tolerance;
                let radii = rings::row(tolerance).ok_or_else(|| {
                    format!(
                        "world.read.walk Rings has radii for 1e-2, 1e-4 and 1e-6 rad only, not for {tolerance:.0e} \
                         (docs/slices/S5.md §7.11); use Ledger or a larger world.read.tolerance"
                    )
                })?;
                rings::rings_into(&octree, &aim, world, &mut trees, radii, cancelled)?
            }
        };
        let Some(cut) = cut else { return Ok(None) };
        cuts.push(Mutex::new(Some(cut)));
        aims.push(aim);
    }
    let read_one = |at: usize| -> Result<Option<TowerRead>, String> {
        if cancelled() {
            return Ok(None);
        }
        let aim = &aims[at];
        let cut = cuts[at].lock().unwrap_or_else(PoisonError::into_inner).take().expect("one cut per tower");
        let mut read = read_tower(
            &octree,
            &trees,
            readers.of(at),
            aim,
            readouts[at],
            world_spec.read.tolerance,
            cut,
            share,
        )?;
        if let Some(base) = &world.base {
            let source = base.source();
            let own = readers.of(at).read_to(aim.base, &source, readouts[at], PHASE_TOLERANCE);
            let differenced =
                readers.of(at).read_to(aim.base, &base::Differenced(&source), readouts[at], PHASE_TOLERANCE);
            read.audited = add(read.departures, own);
            read.audited.estimate = match (read.audited.estimate, differenced.estimate) {
                (Some(a), Some(b)) => Some(a.max(read.departures.estimate.unwrap_or(0.0) + b)),
                (a, b) => a.or(b),
            };
            read.audited.settled &= differenced.settled;
            read.audited.nodes += differenced.nodes;
            read.gradiometer =
                (read.departures.reading.lower - read.departures.reading.upper) + differenced.reading.lower;
            read.base = Some(own);
            read.base_gradiometer = Some(differenced);
        }
        Ok(Some(read))
    };
    let reads = crate::pool::map(crate::read::threads(), aims.len(), &read_one);
    let mut out = Vec::with_capacity(reads.len());
    for read in reads {
        let Some(read) = read? else { return Ok(None) };
        out.push(read);
    }
    let view = lod_view::ReadView {
        grid: Some(*octree.grid()),
        nodes: (0..octree.levels()).flat_map(|l| octree.level(l)).map(|id| octree.node(id).key).collect(),
        towers: out.iter().map(|t| lod_view::TowerCut::of(&t.cut)).collect(),
    };
    Ok(Some(WorldRead { towers: out, view, made: world.made() }))
}

#[allow(clippy::type_complexity)]
fn build_octree_with_trees(
    world: &World,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<Option<(Octree, Vec<Arc<inner::ChunkTree>>)>, String> {
    let grid = world.grid;
    let made: Mutex<Vec<Arc<inner::ChunkTree>>> = Mutex::new(Vec::new());
    let summary_of = |chunk: ChunkKey| -> Result<(cav_core::voxel::summary::Summary, u64), String> {
        let centre = grid.chunk_box(chunk).centre();
        let Some(read) = world.read_leaves(chunk)? else {
            return Ok((cav_core::voxel::summary::Summary::of_cubes(centre, std::iter::empty()), 0));
        };
        let tree = Arc::new(inner::ChunkTree::of_leaves(&grid, read, inner::Tightness::default()));
        let summary = cav_core::voxel::summary::Summary::of_cubes(centre, tree.cubes.iter().copied());
        let leaves = tree.cubes.len() as u64;
        made.lock().unwrap_or_else(PoisonError::into_inner).push(tree);
        Ok((summary, leaves))
    };
    let Some(octree) = Octree::build_with(crate::read::threads(), world, cancelled, &summary_of)? else {
        return Ok(None);
    };
    let mut trees = made.into_inner().unwrap_or_else(PoisonError::into_inner);
    trees.sort_unstable_by_key(|t| t.key);
    Ok(Some((octree, trees)))
}

/// The whole world read at every tower of `spec`, through a store of its own that is dropped with
/// the call ([`read_world_in`]): each chunk voxelised once, nothing kept.
///
/// # Errors
/// As [`read_world_in`].
pub fn read_world(
    spec: &crate::SceneSpec,
    readers: &crate::read::Readers,
    readouts: &[f64],
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<Option<WorldRead>, String> {
    read_world_in(&store::WorldStore::new(store::MAX_WORLD_STORE_BYTES), spec, readers, readouts, cancelled)
}

/// The whole world read at every tower of `spec`: the octree ([`Octree::build`]; with `store`
/// keeping, made with every chunk's tree in the same pass), each tower's walk into the trees of
/// the chunks it opens ([`walk::walk_into`]; a chunk any tower opened is made once), then each
/// tower read ([`read_tower`]) at `readouts[n]`, with what the views draw of it. Whatever `store`
/// holds of this world (the octree, chunks' trees, towers' reads, by the hashes of
/// [`store::WorldKeys`]) is taken from it, not made, and what is made is kept there: the same bits
/// either way. A static world's read does not depend on the readout, so `readouts` are in no key
/// (`a_world_read_does_not_depend_on_the_readout`). Two calls for the same world at once: the
/// second waits for the first, then takes what it kept. `Ok(None)` when cancelled.
///
/// # Errors
/// When the octree is refused (its caps), a chunk cannot be voxelised, or a tower's read would
/// pass the kernel's share, with why.
pub fn read_world_in(
    store: &store::WorldStore,
    spec: &crate::SceneSpec,
    readers: &crate::read::Readers,
    readouts: &[f64],
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<Option<WorldRead>, String> {
    let Some(world_spec) = &spec.world else { return Ok(Some(WorldRead::default())) };
    cav_prof::span!(L1, "read.world", spec.array.towers.len() as u32);
    let world = World::new(world_spec).counting();
    let keys = store::WorldKeys::of(world_spec);
    // A second read of this world waits here for the first, then takes what it kept.
    let _claim = store.claim(keys.octree());
    if cancelled() {
        return Ok(None);
    }
    let Some((octree, mut trees)) = store.octree_of(&world, &keys, cancelled)? else { return Ok(None) };
    let share = work_share(spec);
    // After an edit of a world this store read before, each tower's read is patched from its read
    // before (TASK-S25-25) where that is held: the change read alone, not the whole world.
    let edited = store.edited_from(&keys, &octree);
    let mut change: Option<EditChange> = None;
    let mut cuts = Vec::with_capacity(spec.array.towers.len());
    let mut aims = Vec::with_capacity(spec.array.towers.len());
    let mut kept = Vec::with_capacity(spec.array.towers.len());
    // Each tower's read before the edit, where its read is patched from it (on the pool below).
    let mut patches: Vec<Option<Arc<TowerRead>>> = Vec::with_capacity(spec.array.towers.len());
    for (at, &readout) in readouts.iter().enumerate().take(spec.array.towers.len()) {
        if cancelled() {
            return Ok(None);
        }
        let reader = readers.of(at);
        let aim = aim_of(spec, world_spec, reader, at, readout, share);
        let key = keys.tower(&aim, reader, &world_spec.read, share);
        if let Some(read) = store.tower(key) {
            kept.push((key, Some(read)));
            cuts.push(None);
            aims.push(aim);
            patches.push(None);
            continue;
        }
        if let Some((before, changed)) = &edited
            && let Some(read_before) = store.tower(before.tower(&aim, reader, &world_spec.read, share))
        {
            if change.is_none() {
                change = Some(edit_cubes(changed, &trees, &world, &World::new(before.spec()))?);
            }
            kept.push((key, None));
            cuts.push(None);
            aims.push(aim);
            patches.push(Some(read_before));
            continue;
        }
        patches.push(None);
        let cut = match world_spec.read.walk {
            WalkKind::Ledger => walk::walk_into_any(&octree, &aim, &world, &mut trees, cancelled)?,
            WalkKind::Rings => {
                let tolerance = world_spec.read.tolerance;
                let radii = rings::row(tolerance).ok_or_else(|| {
                    format!(
                        "world.read.walk Rings has radii for 1e-2, 1e-4 and 1e-6 rad only, not for {tolerance:.0e} \
                         (docs/slices/S5.md §7.11); use Ledger or a larger world.read.tolerance"
                    )
                })?;
                rings::rings_into(&octree, &aim, &world, &mut trees, radii, cancelled)?
            }
        };
        let Some(cut) = cut else { return Ok(None) };
        kept.push((key, None));
        cuts.push(Some(cut));
        aims.push(aim);
    }
    // The trees the walks made (chunks the store had dropped, or every opened chunk when it
    // keeps nothing) are offered to it for the next read.
    store.keep_trees(&keys, &world.grid, &trees);
    // The towers read side by side on the pool (TASK-S25-08), each read's own steps nested in
    // it; the reads come back in tower order, the first error by tower, whatever the threads.
    let cuts: Vec<Mutex<Option<walk::Cut>>> = cuts.into_iter().map(Mutex::new).collect();
    let read_one = |at: usize| -> Result<Option<TowerRead>, String> {
        if cancelled() {
            return Ok(None);
        }
        let (aim, (key, held)) = (&aims[at], &kept[at]);
        let key = *key;
        let Some(cut) = cuts[at].lock().unwrap_or_else(PoisonError::into_inner).take() else {
            if let (Some(before), Some(cubes), Some((_, changed))) = (&patches[at], &change, &edited) {
                cav_prof::span!(L1, "read.patch", at as u32);
                let read = patch_tower(
                    before,
                    cubes,
                    changed.len(),
                    readers.of(at),
                    aim,
                    readouts[at],
                    world_spec.read.tolerance,
                    share,
                )?;
                store.keep_tower(key, Arc::new(read.clone()));
                return Ok(Some(read));
            }
            return Ok(Some(
                held.as_ref().map(|read| (**read).clone()).expect("a kept read where no cut was made"),
            ));
        };
        let mut read = read_tower(
            &octree,
            &trees,
            readers.of(at),
            aim,
            readouts[at],
            world_spec.read.tolerance,
            cut,
            share,
        )?;
        if let Some(base) = &world.base {
            cav_prof::span!(L1, "read.base", at as u32);
            // The base in closed form, read on its own and added: the departures' walk, ledger and
            // expansion are not of it, and its phase (a planet's, 10⁴ rad and more) would take the
            // departures' digits if it were summed into the same quadrature.
            let source = base.source();
            let own = readers.of(at).read_to(aim.base, &source, readouts[at], PHASE_TOLERANCE);
            // Its gradiometer differenced node by node: the two phases' difference keeps their
            // rounding, two shots' noise at the largest planet (§7.22, I1).
            let differenced =
                readers.of(at).read_to(aim.base, &base::Differenced(&source), readouts[at], PHASE_TOLERANCE);
            read.audited = add(read.departures, own);
            // Its estimate covers the differenced gradiometer's as well as the two phases'.
            read.audited.estimate = match (read.audited.estimate, differenced.estimate) {
                (Some(a), Some(b)) => Some(a.max(read.departures.estimate.unwrap_or(0.0) + b)),
                (a, b) => a.or(b),
            };
            read.audited.settled &= differenced.settled;
            read.audited.nodes += differenced.nodes;
            read.gradiometer =
                (read.departures.reading.lower - read.departures.reading.upper) + differenced.reading.lower;
            read.base = Some(own);
            read.base_gradiometer = Some(differenced);
        }
        store.keep_tower(key, Arc::new(read.clone()));
        Ok(Some(read))
    };
    let reads = crate::pool::map(crate::read::threads(), aims.len(), &read_one);
    let mut out = Vec::with_capacity(reads.len());
    for read in reads {
        let Some(read) = read? else { return Ok(None) };
        out.push(read);
    }
    let view = lod_view::ReadView {
        grid: Some(*octree.grid()),
        nodes: (0..octree.levels()).flat_map(|l| octree.level(l)).map(|id| octree.node(id).key).collect(),
        towers: out.iter().map(|t| lod_view::TowerCut::of(&t.cut)).collect(),
    };
    Ok(Some(WorldRead { towers: out, view, made: world.made() }))
}

/// Tower `at`'s aim in a read of `spec`'s world (`world_spec`) by `reader` at `readout`, with
/// `share` of the kernel's work ([`work_share`]): its base and height, its flight's radians per
/// kg/m, the walk's share of the tolerance, the bubble and the caps.
pub(crate) fn aim_of(
    spec: &crate::SceneSpec,
    world_spec: &WorldSpec,
    reader: &Reader,
    at: usize,
    readout: f64,
    share: u64,
) -> walk::Aim {
    let base = Vec3::from_array(spec.array.towers[at].position);
    walk::Aim {
        base,
        height: spec.array.instrument_of(at).tower_height,
        per: radians_per_kg_m(reader, base, readout),
        // The walk's ledger takes what the local expansion's audit leaves of the tolerance.
        tolerance: (1.0 - local::LOCAL_SHARE) * world_spec.read.tolerance,
        bubble: world_spec.read.radius,
        max_work: max_work(reader, share),
        max_nodes: walk::MAX_CUT_NODES,
        // The rings' radii were measured with S5's octupole rule (TASK-S25-16).
        rule: match world_spec.read.walk {
            WalkKind::Ledger => walk::Rule::Multipole,
            WalkKind::Rings => walk::Rule::Octupole,
        },
    }
}

/// What reading the world found ([`read_world`]): each tower's read, and what the views draw of
/// it (the octree's nodes and the cuts, [`lod_view::ReadView`]).
#[derive(Default)]
pub struct WorldRead {
    /// Each tower's, in the towers' order.
    pub towers: Vec<TowerRead>,
    /// The octree's nodes and each tower's cut, for drawing.
    pub view: lod_view::ReadView,
    /// Every chunk this read voxelised, once a making, in the order made (a chunk made twice is
    /// there twice): for counting what a read cost (`each_chunk_is_voxelised_once_a_read`), not
    /// for reading.
    pub made: Vec<ChunkKey>,
}

/// Two audited reads of one shot added: readings and estimates added, settled when both are.
fn add(a: Audited, b: Audited) -> Audited {
    Audited {
        reading: a.reading + b.reading,
        estimate: match (a.estimate, b.estimate) {
            (None, None) => None,
            (x, y) => Some(x.unwrap_or(0.0) + y.unwrap_or(0.0)),
        },
        halvings: a.halvings.max(b.halvings),
        settled: a.settled && b.settled,
        nodes: a.nodes + b.nodes,
    }
}

/// The share of [`MAX_KERNEL_WORK`] the world's read may use: the world counts as one voxel body
/// in [`crate::read::kernel_share`].
#[must_use]
pub fn work_share(spec: &crate::SceneSpec) -> u64 {
    crate::read::kernel_share(spec).min(MAX_KERNEL_WORK)
}

pub mod base;
pub mod clipmap;
pub mod coarse;
pub mod cut;
pub mod emitters;
pub mod handover;
pub mod inner;
pub mod light;
pub mod live_cut;
pub mod local;
pub mod lod_audit;
pub mod lod_view;
pub mod octree;
pub mod prefab;
pub mod recipe;
pub mod rings;
pub mod saved;
pub mod store;
pub mod structures;
pub mod swap_log;
pub mod walk;

#[cfg(test)]
pub(crate) mod tests;
