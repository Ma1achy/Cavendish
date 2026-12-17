//! What the physical camera collides with in a scene (`docs/slices/S20.md` §2, "The walker"):
//! the scene's matter, for [`crate::walk`]: the world's voxels as the shared ray query's
//! occupancy ([`cav_core::voxel::ray::Occupancy`], which the walker sweeps its box through:
//! TASK-S25-31), everything else as solid boxes. Made anew each frame from the engine by
//! borrowing; it **reads the scene and never writes it** (the camera has no mass and is in no
//! scene, journal edit or reading).
//!
//! Metres in the world's frame (x east, y north, z up) throughout.
//!
//! What is solid, and how exactly:
//! - **The world's voxels** (`SceneSpec::world`), from its pieces and its grid, analytically, as
//!   cells of a brick of the ray query's occupancy ([`Matter::voxels`]): only the cells in the
//!   region asked for are made, nothing is voxelised, streamed or waited for, so the walk is the
//!   same whatever is resident or drawn coarsely far away. A box piece is the block of finest
//!   cells with a sample point in it (its faces on the world's lattice, as it is voxelised and
//!   drawn); terrain is a column a cell (at most [`MAX_COLUMNS`] columns, wider when a region is
//!   many cells across), up to the last cell whose lowest sample is under the surface at the
//!   column's middle (the voxeliser asks every sample of the column: the two can differ by one
//!   cell where the surface crosses a cell boundary inside the column). When a very fine world
//!   pitch (down to `MIN_PITCH = 1` mm) would make a piece fill past [`MAX_COVER_CELLS`] finest
//!   cells in one region, that piece is answered in [`Matter::solids`] instead as its exact
//!   finest-lattice box or columns (`voxel = pitch`), so the frame's work stays bounded. Every
//!   piece is solid whatever its material's density (a zero-density `"air"` carving is solid here,
//!   not a void), and [`cav_sim::world::WorldSpec::base`] (`Plane`, `Sphere`) is not in the walk's
//!   matter.
//! - **Voxel bodies**: the leaves of the engine's tree ([`cav_engine::Engine::body_tree`]) in
//!   the body's frame, moved to `body.position` at the playhead without turning (`pose.rotation`
//!   is ignored: a turned non-spherical body collides unrotated). A leaf is solid whatever its
//!   fill. A body moves; the camera is not pushed by it: one that moves onto the camera lifts it
//!   out upward ([`crate::walk::Walker::lift`]).
//! - **Point masses with a radius**: the sphere, as columns about a sixth of its radius across.
//!   A point (radius 0) is nothing.
//! - **The floor** ([`cav_sim::FloorSpec`]): solid below its height (a slab: for its thickness).
//! - **The room** ([`cav_sim::RoomSpec`]): its floor, walls and ceiling as shells [`SHELL`]
//!   thick, outside the room's own volume, **for a camera inside it only**. The room is drawn as
//!   an outline the eye sees through, so it keeps a camera in the hall and never keeps one out
//!   (S20's review, finding 1): a camera whose box is not wholly inside the room's volume when
//!   the occupancy is made passes its walls and ceiling as if they were not there (and so falls
//!   through the roof onto the floor inside, or walks in through a wall); once wholly inside,
//!   it cannot leave with noclip off.
//! - **The net**: below everything, solid under [`Matter::net`], so that off the edge
//!   of the world, or in a scene with no ground at all, the camera never falls for ever.
//!
//! A new kind of matter adds itself here: `docs/extending/something-the-camera-collides-with.md`.

use std::collections::HashMap;

use cav_core::voxel::VoxTree;
use cav_core::voxel::ray;
use cav_core::voxel::tree::Child;
use cav_core::voxel::world::{BRICK_SIDE, Brick, ChunkKey, MAX_KEY, Terrain};
use cav_engine::Engine;
use cav_sim::world::{PieceKind, WorldSpec};
use cav_sim::{FloorKind, SceneSpec};

use crate::walk::{Aabb, Occupancy, Solid};

/// The cells of the world's bricks being made for one question: a brick a chunk, only the
/// cells asked for set.
struct Cells {
    bricks: HashMap<ChunkKey, Brick>,
}

/// How thick the room's floor, walls and ceiling are for the camera, metres.
pub const SHELL: f64 = 0.1;

/// How far down matter "all the way down" goes, metres.
const DEEP: f64 = 1.0e7;

/// The most columns of terrain made for one question; a region of more cells is answered with
/// columns several cells across.
const MAX_COLUMNS: f64 = 4096.0;

/// The most finest cells of the world `Matter::cover` fills across one region (`64³`, at most ~64
/// bricks); any piece whose cells in the region would push the count past this is answered in
/// `Matter::solids` as its exact finest-lattice box or [`MAX_COLUMNS`] terrain columns instead.
const MAX_COVER_CELLS: u64 = 64 * 64 * 64;

/// The furthest finest-cell index a [`ChunkKey`] within ±[`MAX_KEY`] can hold: clamping region
/// and piece bounds to ±`MAX_CELL` keeps every cell index exact in `f64` and safe from `i64`
/// overflow even far from the origin.
const MAX_CELL: f64 = (MAX_KEY * (BRICK_SIDE as i64)) as f64;

/// One body as the camera meets it now.
struct Body<'a> {
    /// Where it is at the playhead, metres.
    at: [f64; 3],
    /// Its voxels, for a body with a shape.
    tree: Option<&'a VoxTree>,
    /// Its radius, metres, for a sphere.
    radius: f64,
}

/// The scene's matter at the playhead, for the walker.
pub struct Matter<'a> {
    spec: &'a SceneSpec,
    bodies: Vec<Body<'a>>,
    net: f64,
    /// Whether the room's shells are solid: the camera was wholly inside the room.
    room: bool,
}

/// The block of finest cells along one axis that have a sample point within `lo..=hi`, as
/// `(first, one past the last)` indices from `origin` clamped to ±[`MAX_CELL`]: cells of `pitch`,
/// `k` samples a cell. `None` when no cell has.
fn cell_span(lo: f64, hi: f64, origin: f64, pitch: f64, k: f64) -> Option<(i64, i64)> {
    // Cell c's samples are origin + pitch·(c + (s + ½)/k), s from 0 to k − 1.
    let first = ((lo - origin) / pitch - 1.0 + 0.5 / k).ceil().max(-MAX_CELL);
    let last = ((hi - origin) / pitch - 0.5 / k).floor().min(MAX_CELL - 1.0);
    (last >= first).then_some((first as i64, last as i64 + 1))
}

fn clamp_cell(v: f64) -> i64 {
    v.clamp(-MAX_CELL, MAX_CELL) as i64
}

fn cell_count(lo: [i64; 3], hi: [i64; 3]) -> u64 {
    if (0..3).any(|a| lo[a] >= hi[a]) {
        return 0;
    }
    ((hi[0] - lo[0]) as u64).saturating_mul((hi[1] - lo[1]) as u64).saturating_mul((hi[2] - lo[2]) as u64)
}

/// [`cell_span`] as the two faces, metres.
fn cells_within(lo: f64, hi: f64, origin: f64, pitch: f64, k: f64) -> Option<(f64, f64)> {
    let (first, end) = cell_span(lo, hi, origin, pitch, k)?;
    Some((origin + first as f64 * pitch, origin + end as f64 * pitch))
}

impl Cells {
    /// Marks the cells `lo..hi` (finest indices, `hi` exclusive) occupied.
    fn fill(&mut self, lo: [i64; 3], hi: [i64; 3]) {
        let side = i64::from(BRICK_SIDE);
        for z in lo[2]..hi[2] {
            for y in lo[1]..hi[1] {
                // A row of cells along x, a chunk at a time.
                let mut x = lo[0];
                while x < hi[0] {
                    let key = ChunkKey::new(x.div_euclid(side), y.div_euclid(side), z.div_euclid(side));
                    let end = ((x.div_euclid(side) + 1) * side).min(hi[0]);
                    let brick = self.bricks.entry(key).or_insert_with(|| Brick::empty(0, key));
                    let (cy, cz) = (y.rem_euclid(side) as u32, z.rem_euclid(side) as u32);
                    for x in x..end {
                        brick.set([x.rem_euclid(side) as u32, cy, cz]);
                    }
                    x = end;
                }
            }
        }
    }
}

impl<'a> Matter<'a> {
    /// The matter of `engine`'s scene at its playhead, as the camera whose box is `camera`
    /// (metres, the world's frame) meets it. `ground` is the scene's ground level, metres
    /// (`Shell::ground`): the net is there, or at the world's underside if that is lower.
    /// `camera` decides only whether the room holds it ([`Self::in_room`]); nothing else depends on
    /// where the camera is. Make the occupancy anew when the camera has moved (the window does,
    /// each frame): one made for a camera outside the room never stops it at the room's walls.
    #[must_use]
    pub fn new(engine: &'a Engine, ground: f64, camera: &Aabb) -> Self {
        let spec = engine.spec();
        let (time, poses) = (engine.time(), spec.poses());
        let bodies = spec
            .bodies
            .iter()
            .enumerate()
            .filter(|(_, body)| {
                let (from, until) = body.exists();
                time >= from && time < until
            })
            .filter_map(|(n, body)| {
                let tree = engine.body_tree(n).map(|tree| &**tree);
                (tree.is_some() || body.radius > 0.0).then(|| Body {
                    at: poses.position(n, time).to_array(),
                    tree,
                    radius: if body.shape.is_some() { 0.0 } else { body.radius },
                })
            })
            .collect();
        let piece_underside =
            spec.world.as_ref().into_iter().flat_map(|w| &w.pieces).map(|p| match &p.kind {
                PieceKind::Box { centre, size } => centre[2] - 0.5 * size[2],
                PieceKind::Terrain { bottom, .. } => *bottom,
            });
        let recipe_underside = spec
            .world
            .as_ref()
            .and_then(|w| w.recipe.as_ref())
            .into_iter()
            .flat_map(|r| r.recipe().layers)
            .map(|l| match l {
                cav_core::recipe::Layer::Slab { lo, .. } => lo[2],
                cav_core::recipe::Layer::HeightField { bottom, .. } => bottom,
                cav_core::recipe::Layer::Structure { at, .. } => at[2],
                cav_core::recipe::Layer::Forest { surface, .. } => surface.range().0,
            });
        let net = piece_underside.chain(recipe_underside).fold(ground, f64::min);
        let room = spec.room.as_ref().is_some_and(|room| {
            let hi = [0, 1, 2].map(|a| room.origin[a] + room.size[a]);
            let eps = crate::walk::EPS;
            (0..3).all(|a| camera.min[a] >= room.origin[a] - eps && camera.max[a] <= hi[a] + eps)
        });
        Self { spec, bodies, net, room }
    }

    /// Whether the room's walls, floor and ceiling are solid for this occupancy: the scene has a
    /// room and the camera's box was wholly inside its volume (to [`crate::walk::EPS`]).
    #[must_use]
    pub const fn in_room(&self) -> bool {
        self.room
    }

    /// The height under which everything is solid, metres: what holds the camera up where the
    /// scene has nothing below it.
    #[must_use]
    pub const fn net(&self) -> f64 {
        self.net
    }

    /// The world's voxels that may be in `region`, as the ray query's occupancy: every cell of
    /// the world's pieces within the region (and a cell round it), from the spec alone, up to
    /// [`MAX_COVER_CELLS`] finest cells (pieces past the cap are answered as boxes by
    /// [`Self::world_region`]). `None` when the scene has no world or none of its cell-covered
    /// pieces is there.
    fn cover(world: &WorldSpec, region: &Aabb) -> Option<ray::Occupancy> {
        Self::world_region(world, region, None)
    }

    /// Splits `world`'s pieces in `region` deterministically between the ray query's cells (up to
    /// [`MAX_COVER_CELLS`] finest cells across the region) and exact finest-lattice [`Solid`]s
    /// (for any piece whose cells in `region` would push the total past [`MAX_COVER_CELLS`]).
    /// When `solids_out` is `Some`, only the over-cap boxes are appended; when `None`, only the
    /// within-cap cells are filled and returned.
    fn world_region(
        world: &WorldSpec,
        region: &Aabb,
        mut solids_out: Option<&mut Vec<Solid>>,
    ) -> Option<ray::Occupancy> {
        if (world.pieces.is_empty() && world.recipe.as_ref().is_none_or(|r| r.layers.is_empty()))
            || !(0..3).all(|a| region.min[a] <= region.max[a])
        {
            return None;
        }
        let (pitch, k, o) = (world.pitch, f64::from(world.supersample.max(1)), world.origin);
        // The region's cells, a cell more all round (exclusive at the top).
        let from: [i64; 3] =
            std::array::from_fn(|a| clamp_cell(((region.min[a] - o[a]) / pitch).floor() - 1.0));
        let to: [i64; 3] =
            std::array::from_fn(|a| clamp_cell(((region.max[a] - o[a]) / pitch).floor() + 2.0));
        let item_count = world.pieces.len() + world.recipe.as_ref().map_or(0, |r| r.layers.len());
        if solids_out.is_some() && cell_count(from, to).saturating_mul(item_count as u64) <= MAX_COVER_CELLS {
            // Every piece in this region is guaranteed to fit inside `MAX_COVER_CELLS`: none goes
            // to `solids`.
            return None;
        }
        let mut used = 0u64;
        let mut cells = Cells { bricks: HashMap::new() };
        let add_box = |lo_m: [f64; 3],
                       hi_m: [f64; 3],
                       used: &mut u64,
                       cells: &mut Cells,
                       solids_out: &mut Option<&mut Vec<Solid>>| {
            let side = |a: usize| cell_span(lo_m[a], hi_m[a], o[a], pitch, k);
            if let (Some(x), Some(y), Some(z)) = (side(0), side(1), side(2)) {
                let spans = [x, y, z];
                let lo = [0, 1, 2].map(|a| spans[a].0.max(from[a]));
                let hi = [0, 1, 2].map(|a| spans[a].1.min(to[a]));
                let count = cell_count(lo, hi);
                if count == 0 {
                    return;
                }
                if used.saturating_add(count) <= MAX_COVER_CELLS {
                    *used += count;
                    if solids_out.is_none() {
                        cells.fill(lo, hi);
                    }
                } else if let Some(out) = solids_out.as_deref_mut() {
                    out.push(Solid {
                        bounds: Aabb {
                            min: [0, 1, 2].map(|a| o[a] + spans[a].0 as f64 * pitch),
                            max: [0, 1, 2].map(|a| o[a] + spans[a].1 as f64 * pitch),
                        },
                        voxel: pitch,
                    });
                }
            }
        };
        for piece in &world.pieces {
            match &piece.kind {
                PieceKind::Box { centre, size } => {
                    let lo_m = [0, 1, 2].map(|a| centre[a] - 0.5 * size[a]);
                    let hi_m = [0, 1, 2].map(|a| centre[a] + 0.5 * size[a]);
                    add_box(lo_m, hi_m, &mut used, &mut cells, &mut solids_out);
                }
                PieceKind::Terrain { lo, hi, bottom, level, relief, wavelength, seed } => {
                    let terrain = Terrain {
                        lo: *lo,
                        hi: *hi,
                        bottom: *bottom,
                        level: *level,
                        relief: *relief,
                        wavelength: *wavelength,
                        seed: u64::from(*seed),
                        frame: world.hills_frame,
                    };
                    Self::height_field(
                        (*lo, *hi, *bottom, *level + relief.abs()),
                        &|x, y| terrain.height(x, y),
                        region,
                        (from, to),
                        (o, pitch, k),
                        &mut used,
                        &mut cells,
                        solids_out.as_deref_mut(),
                    );
                }
            }
        }
        if let Some(recipe_spec) = &world.recipe {
            let recipe = recipe_spec.recipe();
            for layer in &recipe.layers {
                match layer {
                    cav_core::recipe::Layer::Slab { lo, hi, .. } => {
                        add_box(*lo, *hi, &mut used, &mut cells, &mut solids_out);
                    }
                    cav_core::recipe::Layer::Structure { kind, at, .. } => {
                        // The structure's boxes (a bridge's gap, an arch's opening stay open).
                        for (lo, hi) in kind.boxes() {
                            let place = |v: [f64; 3]| [0, 1, 2].map(|a| at[a] + v[a]);
                            add_box(place(lo), place(hi), &mut used, &mut cells, &mut solids_out);
                        }
                    }
                    cav_core::recipe::Layer::HeightField { lo, hi, bottom, height, .. } => {
                        let (_, r_hi) = height.range();
                        Self::height_field(
                            (*lo, *hi, *bottom, r_hi),
                            &|x, y| height.eval(x, y, recipe.seed),
                            region,
                            (from, to),
                            (o, pitch, k),
                            &mut used,
                            &mut cells,
                            solids_out.as_deref_mut(),
                        );
                    }
                    cav_core::recipe::Layer::Forest { .. } => {
                        for (lo, hi) in layer.forest_trunk_boxes(region.min, region.max, recipe.seed) {
                            add_box(lo, hi, &mut used, &mut cells, &mut solids_out);
                        }
                    }
                }
            }
        }
        (!cells.bricks.is_empty()).then(|| ray::Occupancy::new(world.grid(), cells.bricks.into_values()))
    }

    /// A height field's columns under `region`: one a cell (or a square of cells, where the region
    /// holds more than [`MAX_COLUMNS`] of them), from the floor to the surface, within `span`
    /// (cell indices, exclusive at the top). Filled as cells when within [`MAX_COVER_CELLS`], or
    /// pushed as [`Solid`] columns on the finest lattice when past it.
    #[allow(clippy::too_many_arguments)]
    fn height_field(
        (field_lo, field_hi, bottom, top_bound): ([f64; 2], [f64; 2], f64, f64),
        height_at: &dyn Fn(f64, f64) -> f64,
        region: &Aabb,
        (from, to): ([i64; 3], [i64; 3]),
        (o, pitch, k): ([f64; 3], f64, f64),
        used: &mut u64,
        cells: &mut Cells,
        solids_out: Option<&mut Vec<Solid>>,
    ) {
        if region.min[2] > top_bound + pitch || region.max[2] < bottom - pitch {
            return;
        }
        let cell = |a: usize, x: f64| ((x - o[a]) / pitch).floor();
        // The cells of the region that have a sample within the height field's rectangle.
        let range = |a: usize| {
            let (first, last) = cells_within(field_lo[a], field_hi[a], o[a], pitch, k)?;
            let from = cell(a, region.min[a]).max(cell(a, first + 0.5 * pitch)).max(-MAX_CELL);
            let to = cell(a, region.max[a]).min(cell(a, last - 0.5 * pitch)).min(MAX_CELL - 1.0);
            (to >= from).then_some((from, to))
        };
        let (Some((i0, i1)), Some((j0, j1))) = (range(0), range(1)) else { return };
        // The lowest cell with a sample at or above the bottom.
        let floor_cell = clamp_cell(((bottom - o[2]) / pitch - 1.0 + 0.5 / k).ceil());
        let stride = (((i1 - i0 + 1.0) * (j1 - j0 + 1.0)) / MAX_COLUMNS).sqrt().ceil().max(1.0);
        let (x_cap, y_cap) = (clamp_cell(i1 + 1.0), clamp_cell(j1 + 1.0));
        struct ColumnSpan {
            lo: [i64; 3],
            hi: [i64; 3],
            col_lo: [i64; 3],
            col_hi: [i64; 3],
        }
        let mut columns = Vec::new();
        let mut total = 0u64;
        let mut i = i0;
        while i <= i1 {
            let mut j = j0;
            while j <= j1 {
                let (x, y) = (o[0] + i * pitch, o[1] + j * pitch);
                let across = stride * pitch;
                let surface = height_at(x + 0.5 * across, y + 0.5 * across);
                // The last cell whose lowest sample is under the surface.
                let top = clamp_cell(((surface - o[2]) / pitch - 0.5 / k).floor() + 1.0);
                if top > floor_cell {
                    let (ci, cj) = (clamp_cell(i), clamp_cell(j));
                    let (ci_hi, cj_hi) =
                        (clamp_cell(i + stride).min(x_cap), clamp_cell(j + stride).min(y_cap));
                    // Only the cells of the region's height are made: nothing asks below it.
                    let lo = [ci.max(from[0]), cj.max(from[1]), floor_cell.max(from[2])];
                    let hi = [ci_hi.min(to[0]), cj_hi.min(to[1]), top.min(to[2])];
                    total = total.saturating_add(cell_count(lo, hi));
                    columns.push(ColumnSpan {
                        lo,
                        hi,
                        col_lo: [ci, cj, floor_cell],
                        col_hi: [ci_hi, cj_hi, top],
                    });
                }
                j += stride;
            }
            i += stride;
        }
        if total == 0 {
            return;
        }
        if used.saturating_add(total) <= MAX_COVER_CELLS {
            *used += total;
            if solids_out.is_none() {
                for c in columns {
                    cells.fill(c.lo, c.hi);
                }
            }
        } else if let Some(out) = solids_out {
            for c in columns {
                if (0..3).all(|a| c.col_lo[a] < c.col_hi[a]) {
                    out.push(Solid {
                        bounds: Aabb {
                            min: [0, 1, 2].map(|a| o[a] + c.col_lo[a] as f64 * pitch),
                            max: [0, 1, 2].map(|a| o[a] + c.col_hi[a] as f64 * pitch),
                        },
                        voxel: pitch,
                    });
                }
            }
        }
    }

    /// The leaves of `tree` (a body at `at`) that touch `region`.
    fn tree(tree: &VoxTree, at: [f64; 3], region: &Aabb, out: &mut Vec<Solid>) {
        let local = region.moved([-at[0], -at[1], -at[2]]).grown([crate::walk::EPS; 3]);
        let block = |key: u32, level: u8| {
            let (c, half) = (tree.block_centre(key, level), 0.5 * tree.side(level));
            Aabb { min: [c.x - half, c.y - half, c.z - half], max: [c.x + half, c.y + half, c.z + half] }
        };
        let mut push = |n: usize| {
            let leaf = tree.leaves[n];
            let bounds = block(leaf.key, leaf.level);
            if bounds.overlaps(&local) {
                out.push(Solid { bounds: bounds.moved(at), voxel: tree.grid.pitch });
            }
        };
        if tree.nodes.is_empty() {
            (0..tree.leaves.len()).for_each(push);
            return;
        }
        let mut open = vec![0];
        while let Some(n) = open.pop() {
            let node = tree.nodes[n];
            if !block(node.key, node.level).overlaps(&local) {
                continue;
            }
            for child in tree.children_of(n) {
                match child {
                    Child::Leaf(leaf) => push(leaf),
                    Child::Node(node) => open.push(node),
                }
            }
        }
    }

    /// A sphere of `radius` at `at`, as square columns under `region`.
    fn sphere(at: [f64; 3], radius: f64, region: &Aabb, out: &mut Vec<Solid>) {
        let across = (radius / 6.0).max(0.02);
        let from = |a: usize| ((region.min[a].max(at[a] - radius) - at[a]) / across).floor();
        let to = |a: usize| ((region.max[a].min(at[a] + radius) - at[a]) / across).ceil();
        let mut i = from(0);
        while i < to(0) {
            let mut j = from(1);
            while j < to(1) {
                // The column's middle, from the sphere's centre.
                let (x, y) = ((i + 0.5) * across, (j + 0.5) * across);
                let reach = radius * radius - x * x - y * y;
                if reach > 0.0 {
                    let half = reach.sqrt();
                    out.push(Solid {
                        bounds: Aabb {
                            min: [at[0] + i * across, at[1] + j * across, at[2] - half],
                            max: [at[0] + (i + 1.0) * across, at[1] + (j + 1.0) * across, at[2] + half],
                        },
                        voxel: 0.0,
                    });
                }
                j += 1.0;
            }
            i += 1.0;
        }
    }
}

impl Occupancy for Matter<'_> {
    fn solids(&self, region: &Aabb, out: &mut Vec<Solid>) {
        // A slab across the whole region, between two heights.
        let slab = |bottom: f64, top: f64| Solid {
            bounds: Aabb {
                min: [region.min[0] - 1.0, region.min[1] - 1.0, bottom],
                max: [region.max[0] + 1.0, region.max[1] + 1.0, top],
            },
            voxel: 0.0,
        };
        if region.min[2] < self.net {
            out.push(slab(self.net - DEEP, self.net));
        }
        if let Some(floor) = &self.spec.floor
            && region.min[2] < floor.height
        {
            let bottom = match floor.kind {
                FloorKind::HalfSpace => floor.height - DEEP,
                FloorKind::Slab { thickness } => floor.height - thickness,
            };
            out.push(slab(bottom, floor.height));
        }
        if let Some(room) = self.spec.room.as_ref().filter(|_| self.room) {
            let (lo, hi) = (room.origin, [0, 1, 2].map(|a| room.origin[a] + room.size[a]));
            let outer = Aabb { min: lo, max: hi }.grown([SHELL; 3]);
            if outer.grown([crate::walk::EPS; 3]).overlaps(region) {
                // Each face's shell: the outer box cut down to the slab outside that face.
                for axis in 0..3 {
                    let (mut below, mut above) = (outer, outer);
                    below.max[axis] = lo[axis];
                    above.min[axis] = hi[axis];
                    out.push(Solid { bounds: below, voxel: 0.0 });
                    out.push(Solid { bounds: above, voxel: 0.0 });
                }
            }
        }
        for body in &self.bodies {
            if let Some(tree) = body.tree {
                Self::tree(tree, body.at, region, out);
            } else if body.radius > 0.0 {
                Self::sphere(body.at, body.radius, region, out);
            }
        }
        if let Some(world) = &self.spec.world {
            Self::world_region(world, region, Some(out));
        }
    }

    fn voxels(&self, region: &Aabb) -> Option<ray::Occupancy> {
        Self::cover(self.spec.world.as_ref()?, region)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_world_box_is_the_cells_the_voxeliser_fills() {
        // The camera meets a box piece where its voxels are: the cells with a sample point in
        // it. On the lattice that is the box itself; off it, the cells its samples reach.
        // Control: the voxeliser's own chunk of `world-box` is occupied in exactly those cells
        // along a line through the box.
        let scene = cav_sim::load("world-box").unwrap();
        let world = scene.world.as_ref().unwrap();
        let everywhere = Aabb { min: [-100.0; 3], max: [100.0; 3] };
        let occupancy = Matter::cover(world, &everywhere).expect("the box is in the region");
        let cells = occupancy.cells();
        let grid = *occupancy.grid();
        let corner = |cell: [i64; 3]| [0, 1, 2].map(|a| ray::plane(&grid, a, cell[a]));
        let (lo, hi) = (cells[0], *cells.last().unwrap());
        let b = Aabb { min: corner(lo), max: corner([hi[0] + 1, hi[1] + 1, hi[2] + 1]) };
        assert_eq!(cells.len(), 16 * 16 * 8, "every cell of the block, and no more");
        assert_eq!((b.min, b.max), ([6.0, 5.0, 0.25], [10.0, 9.0, 2.25]), "on the lattice: the box");
        assert!((grid.pitch - 0.25).abs() < 1e-15);
        // A region the box is not in: nothing (control: the box is where it is, not everywhere).
        assert!(Matter::cover(world, &Aabb { min: [-20.0; 3], max: [-10.0; 3] }).is_none());
        // And a region that holds a corner of it holds only the cells in the region (and a cell
        // more all round), not the box's whole block.
        let corner_only = Matter::cover(world, &Aabb { min: [5.0, 4.0, 0.0], max: [6.5, 5.5, 0.5] }).unwrap();
        assert!(corner_only.cells().len() < cells.len() / 4, "{}", corner_only.cells().len());
        // Along x through the box's middle, cell by cell, against the voxeliser.
        let made = cav_sim::world::World::new(world);
        let grid = made.grid;
        let inside = |x: f64| b.min[0] <= x && x < b.max[0];
        let mut agreed = 0;
        let mut chunks = std::collections::BTreeMap::new();
        for n in 0..64 {
            let x = (f64::from(n) + 0.5) * world.pitch;
            let point = [x, 7.1, 1.1];
            let key = cav_core::voxel::world::ChunkKey::new(
                (point[0] / grid.chunk_side()).floor() as i64,
                (point[1] / grid.chunk_side()).floor() as i64,
                (point[2] / grid.chunk_side()).floor() as i64,
            );
            let cell = [0, 1, 2].map(|a| {
                let start = key.to_f64()[a] * grid.chunk_side();
                ((point[a] - start) / world.pitch).floor() as u32
            });
            let chunk = chunks.entry(key.to_array()).or_insert_with(|| made.chunk(key).unwrap());
            let filled = chunk.as_ref().is_some_and(|chunk| chunk.occupied(cell));
            assert_eq!(filled, inside(x), "the cell at x = {x}");
            agreed += usize::from(filled);
        }
        assert_eq!(agreed, 16, "the box is 16 cells along x");
        // Off the lattice, with two samples a cell: a face at 0.30 m is past the first sample of
        // the cell from 0.25 (at 0.3125) but short of its second (0.4375), which is inside:
        // the cell counts, from 0.25.
        assert_eq!(cells_within(0.30, 1.0, 0.0, 0.25, 2.0), Some((0.25, 1.0)));
        assert_eq!(cells_within(0.45, 1.0, 0.0, 0.25, 2.0), Some((0.5, 1.0)), "no sample of it inside");
        assert_eq!(cells_within(0.30, 0.31, 0.0, 0.25, 2.0), None, "between two samples: no cell");
    }

    #[test]
    fn the_net_is_under_everything() {
        // In `town` the net is at the terrain's underside, below the ground's surface, and the
        // terrain's columns stand on the lattice with their tops a cell apart at most between
        // neighbours (the slope is gentle). In `point` (a room, no world) it is the room's floor.
        let mut engine = Engine::new();
        engine.run_line("load town").unwrap();
        let scene = Matter::new(&engine, 0.0, &Aabb { min: [0.0; 3], max: [0.0; 3] });
        assert!((scene.net() + 1.55).abs() < 1e-12, "{}", scene.net());
        let region = Aabb { min: [10.0, 10.0, -1.0], max: [10.6, 10.6, 0.8] };
        let occupancy = scene.voxels(&region).expect("the ground is under the box");
        let grid = *occupancy.grid();
        // The top cell of each column the region has, as the height of its top face.
        let mut tops: HashMap<[i64; 2], i64> = HashMap::new();
        for cell in occupancy.cells() {
            let (x, y) = (ray::plane(&grid, 0, cell[0]), ray::plane(&grid, 1, cell[1]));
            if x + 0.1 > region.min[0] && x < region.max[0] && y + 0.1 > region.min[1] && y < region.max[1] {
                let top = tops.entry([cell[0], cell[1]]).or_insert(cell[2]);
                *top = (*top).max(cell[2]);
            }
        }
        assert!((36..=64).contains(&tops.len()), "{} columns under a 0.6 m box", tops.len());
        let tops: Vec<f64> = tops.values().map(|k| ray::plane(&grid, 2, k + 1)).collect();
        let (low, high) =
            tops.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), t| (l.min(*t), h.max(*t)));
        assert!(high - low <= 0.1 + 1e-9 && high < 0.0 && low > -0.6, "{low} {high}");
        for top in tops {
            assert!(((top / 0.1).round() * 0.1 - top).abs() < 1e-9, "a top on the lattice: {top}");
        }
        let mut engine = Engine::new();
        engine.run_line("load point").unwrap();
        assert!(Matter::new(&engine, 0.0, &Aabb { min: [0.0; 3], max: [0.0; 3] }).net().abs() < 1e-15);
    }

    #[test]
    fn the_room_holds_a_camera_inside_and_never_keeps_one_out() {
        // S20's review, finding 1. Criterion: in `point` (a room 10 × 10 × 3 m from (−5, −5, 0)),
        // a camera wholly inside the room meets the room's six shells; one outside it, or one
        // straddling a wall or the ceiling, meets none of them. Control: the same region asked
        // of the two occupancies differs only by the shells.
        let mut engine = Engine::new();
        engine.run_line("load point").unwrap();
        let person = |x: f64, z: f64| Aabb { min: [x - 0.3, -0.3, z], max: [x + 0.3, 0.3, z + 1.8] };
        let everywhere = Aabb { min: [-20.0; 3], max: [20.0; 3] };
        let shells = |camera: &Aabb| {
            let world = Matter::new(&engine, 0.0, camera);
            let mut out = Vec::new();
            world.solids(&everywhere, &mut out);
            (world.in_room(), out.len())
        };
        // `point` has no world and no body with a size: the net is the one solid; the room adds six.
        assert_eq!(shells(&person(0.0, 0.0)), (true, 7), "inside, standing on the floor");
        assert_eq!(shells(&person(4.7, 1.2)), (true, 7), "inside, touching the east wall and the ceiling");
        assert_eq!(shells(&person(8.0, 0.0)), (false, 1), "outside, east of it");
        assert_eq!(shells(&person(0.0, 3.1)), (false, 1), "above the ceiling");
        assert_eq!(shells(&person(5.0, 0.0)), (false, 1), "straddling the east wall");
        assert_eq!(shells(&person(0.0, 2.0)), (false, 1), "straddling the ceiling");
    }

    /// What `Matter` is without the world's voxels: the boxes only (the control's fault).
    struct NoVoxels<'a>(&'a Matter<'a>);

    impl Occupancy for NoVoxels<'_> {
        fn solids(&self, region: &Aabb, out: &mut Vec<Solid>) {
            self.0.solids(region, out);
        }
    }

    /// The scripted walks of `tests/fixtures/s20_walk_trace.txt`, one line for every twentieth
    /// frame of each: scene, frame, feet (x, y, z), on the ground, the voxel stood on.
    fn trace(engines: &HashMap<&str, Engine>, voxels: bool) -> String {
        use crate::walk::{Env, Walker, Wish};
        let s = crate::camera::Settings::from_data().walk;
        // Scene, eye, wish along (x, y), flying, seconds, jumping: through the town's terrain and
        // buildings, a box of the world on the lattice, and a room.
        /// Scene, eye, wish along, flying, seconds, jumping.
        type Walk = (&'static str, [f64; 3], [f64; 2], bool, f64, bool);
        let cases: [Walk; 10] = [
            ("town", [-20.0, -47.5, 2.0], [4.3, 0.2], false, 12.0, false),
            ("town", [-20.0, -47.5, 2.0], [4.3, 1.5], false, 12.0, true),
            ("town", [10.0, 10.0, 6.0], [3.0, 2.0], false, 10.0, false),
            ("town", [10.0, 10.0, 6.0], [-3.0, 5.0], true, 10.0, false),
            ("town", [-60.0, -47.5, 14.0], [30.0, 1.0], true, 6.0, false),
            ("town", [0.0, 0.0, 3.0], [4.0, 4.0], false, 30.0, true),
            ("world-box", [3.0, 7.0, 3.0], [4.3, 0.0], false, 8.0, false),
            ("world-box", [3.0, 7.1, 1.0], [4.3, 0.0], false, 8.0, true),
            ("point", [0.0, 0.0, 1.7], [4.3, 1.0], false, 8.0, false),
            ("point", [0.0, 0.0, 1.7], [4.3, 1.0], true, 8.0, false),
        ];
        let mut out = String::new();
        for (scene, eye, along, flying, seconds, jump) in cases {
            let engine = &engines[scene];
            let mut w = Walker { flying, ..Walker::at_eye(eye, &s) };
            let env = Env { gravity: 9.81, easing: 0.08 };
            for n in 0..(seconds * 60.0) as usize {
                let wish = Wish {
                    along,
                    jump: jump && n % 45 == 0,
                    sneak: n % 200 > 150,
                    up: if flying { 1.0 } else { 0.0 },
                };
                let m = Matter::new(engine, 0.0, &w.bounds(&s));
                if voxels {
                    w.step(1.0 / 60.0, &wish, &m, &s, env);
                } else {
                    w.step(1.0 / 60.0, &wish, &NoVoxels(&m), &s, env);
                }
                if n % 20 == 0 {
                    let [x, y, z] = w.feet;
                    out +=
                        &format!("{scene} {n} {x:.10} {y:.10} {z:.10} {} {:.10}\n", w.on_ground, w.stood_on);
                }
            }
        }
        out
    }

    /// How far apart two traces are: the greatest difference of a coordinate, metres; infinite
    /// where a flag or a line differs.
    fn apart(a: &str, b: &str) -> f64 {
        let (a, b): (Vec<&str>, Vec<&str>) = (a.lines().collect(), b.lines().collect());
        if a.len() != b.len() {
            return f64::INFINITY;
        }
        let mut worst = 0.0_f64;
        for (p, q) in a.iter().zip(&b) {
            let (p, q): (Vec<&str>, Vec<&str>) = (p.split(' ').collect(), q.split(' ').collect());
            if p[..2] != q[..2] || p[5] != q[5] {
                return f64::INFINITY;
            }
            for k in [2, 3, 4, 6] {
                worst = worst.max((p[k].parse::<f64>().unwrap() - q[k].parse::<f64>().unwrap()).abs());
            }
        }
        worst
    }

    #[test]
    fn the_walk_is_what_s20_s_was_on_its_scripted_tasks() {
        // TASK-S25-31, E8b's second clause. Criterion (written before measuring): ten scripted
        // walks (over the town's ground, along and into its buildings, flying, jumping, sneaking;
        // a box of the world; a room) end every twentieth frame where S20's walker, against its
        // own `SceneOccupancy` (the commit before this task), had them: feet within 1e-9 m, the
        // same on_ground and the same voxel stood on. The fixture is that run's output, made
        // from S20's code, not from this one. Control: the same walks with the world's voxels
        // taken away (the boxes only) are not that trace.
        let engines: HashMap<&str, Engine> = ["town", "world-box", "point"]
            .into_iter()
            .map(|scene| {
                let mut engine = Engine::new();
                engine.run_line(&format!("load {scene}")).unwrap();
                (scene, engine)
            })
            .collect();
        let want = include_str!("../tests/fixtures/s20_walk_trace.txt");
        let got = trace(&engines, true);
        let gap = apart(want, &got);
        println!("the walks differ from S20's by {gap:.1e} m over {} samples", want.lines().count());
        assert!(gap < 1e-9, "the walks differ from S20's by {gap} m");
        let without = apart(want, &trace(&engines, false));
        assert!(without > 0.1, "control: without the voxels the walks differ by only {without}");
    }

    #[test]
    fn millimetre_pitch_worlds_and_far_coordinates_stay_bounded() {
        // Blocking 1 (`occupancy.rs`): at `MIN_PITCH = 1` mm, a walker-sized region spans > 10⁹
        // finest cells, so `Matter` caps filled cells at `MAX_COVER_CELLS` and hands larger box
        // and terrain pieces to `solids` on the exact finest lattice (`voxel = 0.001` m), while
        // keeping small pieces on `voxels`; coordinates past `i64::MAX * pitch` never overflow.
        use crate::walk::{Env, Walker, Wish};
        use cav_sim::world::{MIN_PITCH, PieceSpec};
        let mut scene = cav_sim::load("world-box").unwrap();
        scene.room = None;
        scene.floor = None;
        let world = scene.world.as_mut().unwrap();
        world.pitch = MIN_PITCH;
        world.origin = [0.0; 3];
        world.pieces = vec![
            PieceSpec {
                label: "slab".into(),
                material: 0,
                kind: PieceKind::Box { centre: [0.0, 0.0, -0.99], size: [10.0, 10.0, 2.0] },
            },
            PieceSpec {
                label: "step-1mm".into(),
                material: 0,
                kind: PieceKind::Box { centre: [1.0, 0.0, 0.0105], size: [0.4, 0.6, 0.001] },
            },
            PieceSpec {
                label: "wall-3mm".into(),
                material: 0,
                kind: PieceKind::Box { centre: [2.5, 0.0, 0.0115], size: [0.5, 1.0, 0.003] },
            },
            PieceSpec {
                label: "hill".into(),
                material: 0,
                kind: PieceKind::Terrain {
                    lo: [-10.0, 5.0],
                    hi: [10.0, 25.0],
                    bottom: -1.0,
                    level: 0.2,
                    relief: 0.05,
                    wavelength: 8.0,
                    seed: 3,
                },
            },
        ];
        let s = crate::camera::Settings::from_data().walk;
        let env = Env { gravity: 9.81, easing: 0.08 };
        // Build `Matter` directly on `&scene` so no background `Forward` octree job is spawned
        // across a 4×10¹⁰-cell 1 mm world during `quick`.
        let matter = Matter { spec: &scene, bodies: Vec::new(), net: -1.99, room: false };

        let region = Aabb { min: [-0.5, -0.5, -0.5], max: [3.0, 10.0, 2.5] };
        let mut boxes = Vec::new();
        matter.solids(&region, &mut boxes);
        // Net + slab + wall-3mm + terrain columns (`<= MAX_COLUMNS`) go to `solids`; the 0.4 × 0.6
        // × 0.001 m step (`240,000 <= MAX_COVER_CELLS` cells) stays in `voxels`.
        assert!(boxes.len() <= 4_200, "bounded boxes: {}", boxes.len());
        let occ = matter.voxels(&region).expect("the 1 mm step fits in MAX_COVER_CELLS");
        assert_eq!(occ.cells().len() as u64, 400 * 600);

        // Landing on the 1 mm slab (`top = 0.01` m), climbing the 1 mm step (`0.011` m), and
        // stopping at the 3 mm (3-voxel) step (`x = 2.25` m: control proving `voxel = 0.001` m was
        // not coarsened to centimetres).
        let mut w = Walker { feet: [0.0, 0.0, 0.05], flying: false, ..Walker::default() };
        for _ in 0..60 {
            w.step(1.0 / 60.0, &Wish::default(), &matter, &s, env);
        }
        assert!(w.on_ground && (w.feet[2] - 0.01).abs() < 1e-9 && w.stood_on == MIN_PITCH, "{w:?}");
        let east = Wish { along: [2.0, 0.0], ..Wish::default() };
        for _ in 0..120 {
            w.step(1.0 / 60.0, &east, &matter, &s, env);
        }
        assert!((w.feet[2] - 0.01).abs() < 1e-9, "walked onto and off the 1 mm step: {w:?}");
        assert!((2.25 - w.bounds(&s).max[0]).abs() < 1e-3, "stopped by the 3 mm (3-voxel) ledge: {w:?}");

        // Far `noclip` coordinates (`10¹⁸` m at 1 mm pitch) clamp cleanly without `i64` overflow.
        let far = Aabb { min: [1.0e18; 3], max: [1.0e18 + 2.0; 3] };
        let mut far_boxes = Vec::new();
        matter.solids(&far, &mut far_boxes);
        assert!(matter.voxels(&far).is_none());
    }

    #[test]
    fn recipe_world_underside_lowers_walk_net_below_zero() {
        use crate::walk::{Env, Walker, Wish};
        use cav_core::recipe::{Expr, Layer, Recipe};
        use cav_sim::world::{
            BaseSpec, LodSpec, MaterialSpec, RecipeSpec, StreamSpec, WorldReadSpec, WorldSpec,
        };

        // A recipe valley whose floor sits at `z = -4.0` m with underside `bottom = -8.0` m, and no
        // explicit `pieces`, `floor`, or `room`: `Matter::new` must lower `self.net` to `-8.0` m so
        // the walker can descend below `z = 0.0` m onto the `-4.0` m valley floor!
        let mut scene = cav_sim::load("world-box").unwrap();
        scene.room = None;
        scene.floor = None;
        let recipe = Recipe {
            seed: 99,
            layers: vec![Layer::HeightField {
                material: 0,
                lo: [-16.0, -16.0],
                hi: [16.0, 16.0],
                bottom: -8.0,
                height: Expr::Const(-4.0),
            }],
        };
        scene.world = Some(WorldSpec {
            pitch: 0.5,
            supersample: 2,
            origin: [0.0; 3],
            materials: vec![MaterialSpec::plain("stone", 2600.0, "#808080")],
            pieces: Vec::new(),
            stream: StreamSpec::default(),
            read: WorldReadSpec::default(),
            lod: LodSpec::default(),
            base: BaseSpec::Patch,
            recipe: Some(RecipeSpec::from(&recipe)),
            hills_frame: [0.0; 2],
            prefabs: Default::default(),
            instances: Vec::new(),
        });
        let mut engine = Engine::new();
        engine.apply(cav_engine::Command::load(scene)).unwrap();

        let s = crate::camera::Settings::from_data().walk;
        let env = Env { gravity: 9.81, easing: 0.08 };
        let mut w = Walker { feet: [0.0, 0.0, 1.0], flying: false, ..Walker::default() };
        let matter = Matter::new(&engine, 0.0, &w.bounds(&s));
        assert_eq!(matter.net(), -8.0, "recipe underside lowers safety net from 0.0 to -8.0 m");

        for _ in 0..180 {
            w.step(1.0 / 60.0, &Wish::default(), &matter, &s, env);
        }
        assert!(
            w.on_ground && (w.feet[2] - -4.0).abs() < 1e-6,
            "walker descended below z = 0 onto the z = -4.0 m recipe valley floor: {w:?}"
        );
    }

    /// `TASK-S25-62`: a recipe structure is solid where it has matter and open where it has a gap.
    /// A walker dropped on a recipe bridge lands on the deck (4 m); one dropped under it stands
    /// on the ground (0 m), not on the deck's underside or in the bridge's box. Control: with the
    /// bridge a solid block of its box, the walker under it starts inside matter and does not
    /// stand at the ground.
    #[test]
    fn a_recipe_bridge_is_walked_over_and_under() {
        use crate::walk::{Env, Walker, Wish};
        use cav_core::recipe::{Layer, Recipe, Structure};
        use cav_sim::world::{
            BaseSpec, LodSpec, MaterialSpec, RecipeSpec, StreamSpec, WorldReadSpec, WorldSpec,
        };

        let stand = |layers: Vec<Layer>, from: [f64; 3]| {
            let mut scene = cav_sim::load("world-box").unwrap();
            scene.room = None;
            scene.floor = None;
            scene.world = Some(WorldSpec {
                pitch: 0.1,
                supersample: 2,
                origin: [0.0; 3],
                hills_frame: [0.0; 2],
                materials: vec![MaterialSpec::plain("concrete", 2400.0, "#b2b0a8")],
                pieces: Vec::new(),
                stream: StreamSpec::default(),
                read: WorldReadSpec::default(),
                lod: LodSpec::default(),
                base: BaseSpec::Patch,
                recipe: Some(RecipeSpec::from(&Recipe { seed: 1, layers })),
                prefabs: Default::default(),
                instances: Vec::new(),
            });
            let mut engine = Engine::new();
            engine.apply(cav_engine::Command::load(scene)).unwrap();
            let s = crate::camera::Settings::from_data().walk;
            let env = Env { gravity: 9.81, easing: 0.08 };
            let mut w = Walker { feet: from, flying: false, ..Walker::default() };
            let matter = Matter::new(&engine, 0.0, &w.bounds(&s));
            for _ in 0..240 {
                w.step(1.0 / 60.0, &Wish::default(), &matter, &s, env);
            }
            w
        };
        let ground = Layer::Slab { material: 0, lo: [-4.0, -4.0, -1.0], hi: [26.0, 14.0, 0.0] };
        let bridge = Layer::Structure { material: 0, kind: Structure::Bridge, at: [0.0, 0.0, 0.0] };
        let layers = vec![bridge, ground.clone()];
        let over = stand(layers.clone(), [10.0, 4.0, 6.0]);
        assert!(over.on_ground && (over.feet[2] - 4.0).abs() < 0.11, "on the deck: {over:?}");
        let under = stand(layers, [10.0, 4.0, 1.0]);
        assert!(under.on_ground && under.feet[2].abs() < 0.11, "under the deck, on the ground: {under:?}");
        let solid = Layer::Slab { material: 0, lo: [0.0, 0.0, 0.0], hi: [20.0, 8.0, 5.0] };
        let blocked = stand(vec![solid, ground], [10.0, 4.0, 1.0]);
        assert!(
            blocked.feet[2] > 1.0 || !blocked.on_ground,
            "the control's solid block is not the open gap: {blocked:?}"
        );
    }
}
