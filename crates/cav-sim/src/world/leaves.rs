//! The leaves a tower reads one by one, held as arrays by regime (TASK-S25-09,
//! `docs/slices/S25.md` §7.27).
//!
//! A read evaluates every leaf at two points for each of two interferometers at every node of its
//! flight: hundreds of passes over the same leaves. So the leaves are laid out once, when the
//! read starts, the way those passes want them: in blocks of [`super::LEAF_BLOCK`] (the unit of
//! work of the read's threads), and within a block sorted by regime into
//! - **series groups**, one per order the read's budget chose (0, 4, …, 16), each a structure of
//!   arrays (centre `x`, `y`, `z` in metres in the world's frame, mass kg, side m), read by
//!   [`cav_core::voxel::kernel::series_difference_to`] at that order known when compiled, so the
//!   loop has no call, no branch on the order and no table, and vectorises;
//! - **near leaves**, those the kernel takes its own way ([`super::EXACT_ORDER`]: its split to
//!   rounding or its closed-form prism, chosen at each point), read one by one as before.
//!
//! **The bits.** Each leaf's value is the same arithmetic as reading it alone, and a block's
//! values are added in the leaves' own order (the cut's), from `0.0`, exactly as one loop over
//! the leaves did: a group's values are written to the leaves' slots and the slots summed in
//! order. So the read is the same bits as before the layout, on any thread count
//! (`the_leaves_by_regime_are_the_leaves_one_by_one`, its control the same values summed in
//! regime order, which differs).
//!
//! What it must not be used for: a set of leaves that changes. It is made once for a read and
//! read only.

use cav_core::Vec3;
use cav_core::voxel::kernel::{cube_difference, series_difference, series_difference_to};

use super::{Cube, EXACT_ORDER, LEAF_BLOCK};

/// The leaves of one block that take one series order, as arrays, and where each sits in the
/// block (its slot, in the cut's order).
#[derive(Clone, Debug, Default)]
struct Group {
    /// The series order every leaf here is read at.
    order: u8,
    /// Each leaf's place in its block.
    slot: Vec<u16>,
    /// Centres, metres, the world's frame.
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    /// Masses, kg (signed: an edit's change holds negative ones).
    mass: Vec<f64>,
    /// Sides, metres.
    side: Vec<f64>,
}

/// One block of at most [`LEAF_BLOCK`] leaves, by regime.
#[derive(Clone, Debug, Default)]
struct Block {
    /// How many leaves the block holds.
    len: usize,
    /// The series groups, by ascending order.
    groups: Vec<Group>,
    /// The leaves the kernel takes its own way, with their slots.
    near: Vec<(u16, Cube)>,
}

/// The leaves of a read by regime ([module docs](self)), in blocks of [`LEAF_BLOCK`].
#[derive(Clone, Debug, Default)]
pub struct Leaves {
    blocks: Vec<Block>,
    len: usize,
}

/// How many leaves a read takes in each regime: what `cav bench tower` reports.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Regimes {
    /// `(order, leaves)` for each series order taken, ascending.
    pub series: Vec<(u8, usize)>,
    /// Leaves the kernel takes its own way (its split or its prism).
    pub near: usize,
}

impl Leaves {
    /// `cubes` (centre m in the world's frame, mass kg, side m), each read at its order of
    /// `orders` (the same length, or empty: every one the kernel's own way, [`EXACT_ORDER`]).
    #[must_use]
    pub fn new(cubes: &[Cube], orders: &[u8]) -> Self {
        let blocks = cubes
            .chunks(LEAF_BLOCK)
            .enumerate()
            .map(|(b, block)| {
                let mut groups: Vec<Group> = Vec::new();
                let mut near = Vec::new();
                for (slot, &(centre, mass, side)) in block.iter().enumerate() {
                    let slot = u16::try_from(slot).expect("a block's slots fit 16 bits");
                    let order =
                        orders.get(b * LEAF_BLOCK + usize::from(slot)).copied().unwrap_or(EXACT_ORDER);
                    if order == EXACT_ORDER {
                        near.push((slot, (centre, mass, side)));
                        continue;
                    }
                    let at = match groups.binary_search_by_key(&order, |g| g.order) {
                        Ok(at) => at,
                        Err(at) => {
                            groups.insert(at, Group { order, ..Group::default() });
                            at
                        }
                    };
                    let g = &mut groups[at];
                    g.slot.push(slot);
                    g.x.push(centre.x);
                    g.y.push(centre.y);
                    g.z.push(centre.z);
                    g.mass.push(mass);
                    g.side.push(side);
                }
                Block { len: block.len(), groups, near }
            })
            .collect();
        Self { blocks, len: cubes.len() }
    }

    /// How many leaves.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// How many blocks of [`LEAF_BLOCK`] (the last may be shorter).
    #[must_use]
    pub fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// How many leaves take each regime.
    #[must_use]
    pub fn regimes(&self) -> Regimes {
        let mut series: Vec<(u8, usize)> = Vec::new();
        let mut near = 0;
        for block in &self.blocks {
            near += block.near.len();
            for g in &block.groups {
                match series.binary_search_by_key(&g.order, |s| s.0) {
                    Ok(at) => series[at].1 += g.slot.len(),
                    Err(at) => series.insert(at, (g.order, g.slot.len())),
                }
            }
        }
        Regimes { series, near }
    }

    /// The leaves as they were given: each cube and its order, in order. For tests and tools.
    #[must_use]
    pub fn cubes(&self) -> Vec<(Cube, u8)> {
        let mut out = Vec::with_capacity(self.len);
        for block in &self.blocks {
            let mut slots: Vec<(Cube, u8)> = vec![((Vec3::ZERO, 0.0, 0.0), EXACT_ORDER); block.len];
            for g in &block.groups {
                for (k, &s) in g.slot.iter().enumerate() {
                    slots[usize::from(s)] =
                        ((Vec3::new(g.x[k], g.y[k], g.z[k]), g.mass[k], g.side[k]), g.order);
                }
            }
            for &(s, cube) in &block.near {
                slots[usize::from(s)] = (cube, EXACT_ORDER);
            }
            out.extend(slots);
        }
        out
    }

    /// `(V(upper) − V(lower))/G` of block `block`'s leaves at the line through `tower` (m, the
    /// world's frame), kg/m: the arm points `height + lower` and `height + upper` metres above
    /// it. Each leaf read at its order, the values added in the leaves' own order from `0.0`.
    ///
    /// # Panics
    /// When `block` is not below [`Self::blocks`].
    #[must_use]
    pub fn block_sum(&self, block: usize, tower: Vec3, height: f64, lower: f64, upper: f64) -> f64 {
        let values = self.block_values(block, tower, height, lower, upper);
        let mut sum = 0.0;
        for v in values {
            sum += v;
        }
        sum
    }

    /// Each leaf's value in block `block`, in the leaves' order.
    fn block_values(&self, block: usize, tower: Vec3, height: f64, lower: f64, upper: f64) -> Vec<f64> {
        let block = &self.blocks[block];
        let mut values = vec![0.0; block.len];
        let mut scratch = Vec::new();
        for g in &block.groups {
            scratch.clear();
            scratch.resize(g.slot.len(), 0.0);
            group_values(g, tower, height, lower, upper, &mut scratch);
            for (&s, &v) in g.slot.iter().zip(&scratch) {
                values[usize::from(s)] = v;
            }
        }
        for &(s, (centre, mass, side)) in &block.near {
            let at = centre - tower;
            let (below, above) = (height + lower - at.z, height + upper - at.z);
            values[usize::from(s)] = cube_difference(mass, side, [-at.x, -at.y], below, above, lower - upper);
        }
        values
    }

    /// [`Self::block_sum`] with the values added group by group (each group's in its order, the
    /// near leaves last) instead of in the leaves' order: a test's control, which the bits must
    /// show.
    #[cfg(test)]
    pub(crate) fn block_sum_by_regime(
        &self,
        block: usize,
        tower: Vec3,
        height: f64,
        lower: f64,
        upper: f64,
    ) -> f64 {
        let values = self.block_values(block, tower, height, lower, upper);
        let b = &self.blocks[block];
        let mut sum = 0.0;
        for g in &b.groups {
            for &s in &g.slot {
                sum += values[usize::from(s)];
            }
        }
        for &(s, _) in &b.near {
            sum += values[usize::from(s)];
        }
        sum
    }
}

/// One group's values into `out` (its length), at the order known when compiled.
fn group_values(g: &Group, tower: Vec3, height: f64, lower: f64, upper: f64, out: &mut [f64]) {
    match g.order {
        0 => series_values::<0>(g, tower, height, lower, upper, out),
        4 => series_values::<4>(g, tower, height, lower, upper, out),
        6 => series_values::<6>(g, tower, height, lower, upper, out),
        8 => series_values::<8>(g, tower, height, lower, upper, out),
        10 => series_values::<10>(g, tower, height, lower, upper, out),
        12 => series_values::<12>(g, tower, height, lower, upper, out),
        14 => series_values::<14>(g, tower, height, lower, upper, out),
        16 => series_values::<16>(g, tower, height, lower, upper, out),
        // An order the budget never gives (it gives 0 and the even ones from 4): the series at
        // run time, the same arithmetic.
        order => {
            for (k, o) in out.iter_mut().enumerate() {
                let at = Vec3::new(g.x[k], g.y[k], g.z[k]) - tower;
                let (below, above) = (height + lower - at.z, height + upper - at.z);
                *o = series_difference(
                    g.mass[k],
                    g.side[k],
                    [-at.x, -at.y],
                    below,
                    above,
                    lower - upper,
                    usize::from(order),
                );
            }
        }
    }
}

/// The series group's loop at order `ORDER`: written over the arrays, with nothing in it that
/// stops the compiler vectorising it (the same arithmetic as one leaf at a time).
fn series_values<const ORDER: usize>(
    g: &Group,
    tower: Vec3,
    height: f64,
    lower: f64,
    upper: f64,
    out: &mut [f64],
) {
    let n = out.len();
    let (x, y, z, mass, side) = (&g.x[..n], &g.y[..n], &g.z[..n], &g.mass[..n], &g.side[..n]);
    let gap = lower - upper;
    for k in 0..n {
        let (ax, ay, az) = (x[k] - tower.x, y[k] - tower.y, z[k] - tower.z);
        let (below, above) = (height + lower - az, height + upper - az);
        out[k] = series_difference_to::<ORDER>(mass[k], side[k], [-ax, -ay], below, above, gap);
    }
}
