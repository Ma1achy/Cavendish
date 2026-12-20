//! The shadow rays of the light volume's compute pass, and their CPU twin (TASK-S21-11).
//!
//! **What a ray asks.** From a volume cell's centre to the **air cell in front of an emitting face**
//! (the cell itself for a `Volume` cell): is the way between them clear of matter? The reference
//! asks it of the world's occupancy ([`cav_core::voxel::ray::Occupancy::cast`]); the shader cannot
//! walk that structure, so it asks it of a [`BlockGrid`]: a window of occupancy bits the host
//! keeps beside the clipmap level.
//!
//! **The grid.** A level's blocks are `2^level` voxels a side (1, 2, 4: half the level's cell, so
//! that a cell is 2 blocks a side), a bit each, set where *any* voxel of the block is solid (a
//! conservative mark: a block never lets light through that a voxel in it stops). The window is
//! [`WINDOW`] blocks a side, **toroidal** (block `b` at bit `b mod WINDOW` on each axis, so that a
//! block's bit is where it is whatever the camera did), and it holds the level's clipmap box (128
//! blocks) with [`RANGE`] + 1 blocks to spare each side, which is as far as a ray may go.
//!
//! **The march is integer.** Every cell centre, every face's front cell and every block plane is a
//! whole number of **half-voxels** from the grid's origin, so the traverse is Amanatides and Woo's
//! with the crossing *times* kept as fractions `n / d` of integers: `t_a = n_a / |d_a|`, `n_a` the
//! distance along axis `a` to its next plane and `d` the ray's vector. Two times compare by
//! cross-multiplying. There is no rounding, so a tie (a ray through an edge or a corner of the
//! lattice, which the symmetrical scenes of the tests make on purpose) is *decided*, the same on
//! every target, and the rule is the reference's: **a block is met when the ray is inside it for a
//! positive length**; axes that tie step together; a ray that only grazes an edge meets nothing.
//! The shader is this function transliterated; `i32` arithmetic wraps never (products stay below
//! `2^31`: the vector is held under `2^20` half-voxels an axis, or the ray is clipped).
//!
//! **What ends a ray.**
//! - the target (`t = 1`): clear. The block the target is in is *not* tested: at a level of
//!   blocks wider than a voxel it holds the lamp itself.
//! - a set block before it: blocked.
//! - the **range**: a crossing more than [`RANGE`] blocks (`RANGE · B` half-voxels) from the start
//!   along some axis would enter a block the window need not hold. The ray ends there, **clear**
//!   (the part beyond is not asked), and says it was clipped, for the badge: this keeps a cell's
//!   value a function of the world and the cell alone (the window's extent is the camera's, a
//!   rule that depended on it would not be).
//!
//! The coarser levels' blocks are any-cover marks, so a thin wall is thicker there and a cell's
//! light at levels 1 and 2 is the reference's from a world with its voxels grown to blocks:
//! the shadows err on the dark side, never the lit.
//!
//! Frames and units: half-voxels from the grid's origin (x east, y north, z up) for points;
//! blocks (integer indices of the level) for cells; the level's block is `2^level` voxels.

/// Blocks a side of a level's toroidal window (a power of two: the address is a mask).
pub const WINDOW: i32 = 256;

/// The most blocks a ray may travel from its start along any axis.
pub const RANGE: i32 = 63;

/// Words in a window's bits: `WINDOW³ / 32`.
pub const WINDOW_WORDS: usize = (WINDOW as usize).pow(3) / 32;

/// The longest ray vector, half-voxels along an axis, the integer march accepts (2²⁰: 262 km of
/// 0.25 m voxels). A longer one is clipped: the products of the march stay under `2^31`.
pub const LONGEST: i32 = 1 << 20;

/// What a ray found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ray {
    /// A set block lay between the start and the target.
    pub blocked: bool,
    /// The ray ended at the range (or was too long), not at the target or a block.
    pub clipped: bool,
    /// Blocks it visited.
    pub steps: u32,
}

/// A level's window of occupancy bits: see the [module documentation](self).
#[derive(Clone, Debug, Eq)]
pub struct BlockGrid {
    level: u32,
    words: Vec<u32>,
    /// Bitmask over `z in 0..256` (`dirty_z[z >> 6] & (1 << (z & 63))`) tracking which Z-slices
    /// had any `u32` word modified since the last [`Self::clear_dirty_z`].
    dirty_z: [u64; 4],
    /// The planted fault of the controls: 0 none; 1 a march that steps one axis of a tie at a
    /// time (and so meets the block that only touches the ray at an edge).
    fault: u32,
}

impl PartialEq for BlockGrid {
    fn eq(&self, other: &Self) -> bool {
        self.level == other.level && self.words == other.words && self.fault == other.fault
    }
}

impl BlockGrid {
    /// An empty window for blocks of `2^level` voxels.
    #[must_use]
    pub fn new(level: u32) -> Self {
        Self { level, words: vec![0; WINDOW_WORDS], dirty_z: [0; 4], fault: 0 }
    }

    /// Bitmask over `z in 0..256` of Z-slices modified since the last [`Self::clear_dirty_z`].
    #[must_use]
    pub const fn dirty_z(&self) -> [u64; 4] {
        self.dirty_z
    }

    /// Marks all `256` Z-slices dirty (e.g. after a full grid reset).
    pub fn mark_all_z_dirty(&mut self) {
        self.dirty_z = [u64::MAX; 4];
    }

    /// Clears the dirty Z-slice bitmask after uploading changes to the GPU.
    pub fn clear_dirty_z(&mut self) {
        self.dirty_z = [0; 4];
    }

    /// Plants the fault of a control arm (see the field's documentation).
    pub fn set_fault(&mut self, fault: u32) {
        self.fault = fault;
    }

    /// The level: the block is `2^level` voxels.
    #[must_use]
    pub fn level(&self) -> u32 {
        self.level
    }

    /// The block's side in half-voxels: `2^(level + 1)`.
    #[must_use]
    pub fn block_half(&self) -> i32 {
        2 << self.level
    }

    /// The window's words as the shader reads them: bit `x + 256 (y + 256 z)` of block
    /// `(x, y, z)` mod 256.
    #[must_use]
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// The bit's position of a block (indices of any sign, taken modulo the window).
    #[must_use]
    pub fn bit_of(block: [i32; 3]) -> usize {
        let m = WINDOW - 1;
        ((block[0] & m) + WINDOW * ((block[1] & m) + WINDOW * (block[2] & m))) as usize
    }

    /// Sets or clears a block.
    #[inline]
    pub fn set(&mut self, block: [i64; 3], solid: bool) {
        let mask_i64 = i64::from(WINDOW - 1);
        let x = (block[0] & mask_i64) as usize;
        let y = (block[1] & mask_i64) as usize;
        let z = (block[2] & mask_i64) as usize;
        let bit = x + (WINDOW as usize) * (y + (WINDOW as usize) * z);
        let idx = bit / 32;
        let m = 1u32 << (bit % 32);
        let old = self.words[idx];
        let new = if solid { old | m } else { old & !m };
        if new != old {
            self.words[idx] = new;
            self.dirty_z[z >> 6] |= 1u64 << (z & 63);
        }
    }

    /// Marks multiple blocks solid inside the single `u32` word containing `[base_x, y, z]`
    /// (`(base_x & 31)` must be `0`, or caller must pre-shift `word_mask` cleanly within that word).
    #[inline]
    pub fn set_word_mask(&mut self, base_x: i64, y: i64, z: i64, word_mask: u32) {
        if word_mask == 0 {
            return;
        }
        let mask_i64 = i64::from(WINDOW - 1);
        let x = (base_x & mask_i64) as usize;
        let y = (y & mask_i64) as usize;
        let z = (z & mask_i64) as usize;
        let idx = (x >> 5) + (WINDOW as usize / 32) * (y + (WINDOW as usize) * z);
        let old = self.words[idx];
        let new = old | word_mask;
        if new != old {
            self.words[idx] = new;
            self.dirty_z[z >> 6] |= 1u64 << (z & 63);
        }
    }

    /// Whether a block is set.
    #[must_use]
    pub fn get(&self, block: [i32; 3]) -> bool {
        let bit = Self::bit_of(block);
        (self.words[bit / 32] >> (bit % 32)) & 1 == 1
    }

    /// Clears the blocks of `lo..hi` (indices, `hi` exclusive).
    pub fn clear_box(&mut self, lo: [i64; 3], hi: [i64; 3]) {
        self.fill_box::<false>(lo, hi);
    }

    /// Marks every block of `lo..hi` (indices, `hi` exclusive) solid.
    pub fn set_box(&mut self, lo: [i64; 3], hi: [i64; 3]) {
        self.fill_box::<true>(lo, hi);
    }

    fn fill_box<const SOLID: bool>(&mut self, lo: [i64; 3], hi: [i64; 3]) {
        if (0..3).any(|a| hi[a] <= lo[a]) {
            return;
        }
        let w_i64 = i64::from(WINDOW);
        let mask_i64 = w_i64 - 1;
        let len_x = (hi[0] - lo[0]).min(w_i64) as usize;
        let len_y = (hi[1] - lo[1]).min(w_i64);
        let len_z = (hi[2] - lo[2]).min(w_i64);
        let x0 = (lo[0] & mask_i64) as usize;
        let mut x_spans = [(0usize, 0usize); 2];
        let span_count = if x0 + len_x <= WINDOW as usize {
            x_spans[0] = (x0, x0 + len_x);
            1
        } else {
            x_spans[0] = (x0, WINDOW as usize);
            x_spans[1] = (0, x0 + len_x - WINDOW as usize);
            2
        };
        let mut ops = [(0usize, 0u32); 16];
        let mut n_ops = 0usize;
        for &(a, b) in &x_spans[..span_count] {
            if a >= b {
                continue;
            }
            let w0 = a / 32;
            let w1 = (b - 1) / 32;
            for w in w0..=w1 {
                let sb = if w == w0 { a % 32 } else { 0 };
                let eb = if w == w1 { (b - 1) % 32 } else { 31 };
                let m = (!0u32 >> (31 - (eb - sb))) << sb;
                ops[n_ops] = (w, if SOLID { m } else { !m });
                n_ops += 1;
            }
        }
        if n_ops == 0 {
            return;
        }
        let words_per_row = WINDOW as usize / 32;
        let y0 = (lo[1] & mask_i64) as usize;
        let len_y_us = len_y as usize;
        let y_contiguous = y0 + len_y_us <= WINDOW as usize;
        if n_ops == 1 {
            let (w, m) = ops[0];
            for dz in 0..len_z {
                let z = ((lo[2] + dz) & mask_i64) as usize;
                let z_base = (z * (WINDOW as usize)) * words_per_row + w;
                let mut z_changed = false;
                if y_contiguous {
                    for y in y0..y0 + len_y_us {
                        let idx = z_base + y * words_per_row;
                        let old = self.words[idx];
                        let new = if SOLID { old | m } else { old & m };
                        if new != old {
                            self.words[idx] = new;
                            z_changed = true;
                        }
                    }
                } else {
                    for dy in 0..len_y {
                        let y = ((lo[1] + dy) & mask_i64) as usize;
                        let idx = z_base + y * words_per_row;
                        let old = self.words[idx];
                        let new = if SOLID { old | m } else { old & m };
                        if new != old {
                            self.words[idx] = new;
                            z_changed = true;
                        }
                    }
                }
                if z_changed {
                    self.dirty_z[z >> 6] |= 1u64 << (z & 63);
                }
            }
            return;
        }
        let ops_slice = &ops[..n_ops];
        for dz in 0..len_z {
            let z = ((lo[2] + dz) & mask_i64) as usize;
            let z_base = (z * (WINDOW as usize)) * words_per_row;
            let mut z_changed = false;
            if y_contiguous {
                for y in y0..y0 + len_y_us {
                    let row_base = z_base + y * words_per_row;
                    for &(w, m) in ops_slice {
                        let idx = row_base + w;
                        let old = self.words[idx];
                        let new = if SOLID { old | m } else { old & m };
                        if new != old {
                            self.words[idx] = new;
                            z_changed = true;
                        }
                    }
                }
            } else {
                for dy in 0..len_y {
                    let y = ((lo[1] + dy) & mask_i64) as usize;
                    let row_base = z_base + y * words_per_row;
                    for &(w, m) in ops_slice {
                        let idx = row_base + w;
                        let old = self.words[idx];
                        let new = if SOLID { old | m } else { old & m };
                        if new != old {
                            self.words[idx] = new;
                            z_changed = true;
                        }
                    }
                }
            }
            if z_changed {
                self.dirty_z[z >> 6] |= 1u64 << (z & 63);
            }
        }
    }

    /// Marks the block of a solid voxel `v` (a voxel index from the grid's origin).
    pub fn mark_voxel(&mut self, v: [i64; 3]) {
        self.set(v.map(|c| c >> self.level), true);
    }

    /// The ray from `o` to `target`, both in half-voxels from the grid's origin; `skip_target`
    /// leaves the target's own block untested (always true in the shader: see the module
    /// documentation).
    #[must_use]
    pub fn cast(&self, o: [i32; 3], target: [i32; 3]) -> Ray {
        let s = self.level + 1;
        let b = 1i32 << s;
        let range = RANGE * b;
        // Scale down the max ray length for shift levels > 2 so `(range + b) * den` never
        // overflows `i32` while remaining far beyond `RANGE * b`.
        let longest = LONGEST >> self.level.saturating_sub(2).min(6);
        let d = [0, 1, 2].map(|a| target[a] - o[a]);
        if d.iter().any(|v| v.abs() > longest) {
            return Ray { blocked: false, clipped: true, steps: 0 };
        }
        let tb = target.map(|v| v >> s);
        // The block the ray is in just after its start, the distance to its next plane on each
        // axis, and the speed along it (`den`); a standing axis never crosses.
        let mut idx = [0i32; 3];
        let mut n = [0i32; 3];
        let mut den = [0i32; 3];
        let mut dir = [0i32; 3];
        for a in 0..3 {
            if d[a] > 0 {
                idx[a] = o[a] >> s;
                n[a] = (idx[a] + 1) * b - o[a];
                den[a] = d[a];
                dir[a] = 1;
            } else if d[a] < 0 {
                idx[a] = (o[a] - 1) >> s;
                n[a] = o[a] - idx[a] * b;
                den[a] = -d[a];
                dir[a] = -1;
            } else {
                idx[a] = o[a] >> s;
            }
        }
        let mut steps = 0u32;
        loop {
            steps += 1;
            if idx != tb && self.get(idx) {
                return Ray { blocked: true, clipped: false, steps };
            }
            // The next crossing: the least n/den of the moving axes.
            let mut first: Option<usize> = None;
            for a in 0..3 {
                if dir[a] != 0 && first.is_none_or(|f| n[a] * den[f] < n[f] * den[a]) {
                    first = Some(a);
                }
            }
            let Some(f) = first else {
                return Ray { blocked: false, clipped: false, steps };
            };
            // t >= 1: the target is reached before another block is met.
            if n[f] >= den[f] {
                return Ray { blocked: false, clipped: false, steps };
            }
            if n[f] > range {
                return Ray { blocked: false, clipped: true, steps };
            }
            if self.fault == 1 {
                // The planted fault: only the first axis of a tie steps, then the next loop
                // steps the others: the block between them (an edge's touch) is visited.
                idx[f] += dir[f];
                n[f] += b;
                continue;
            }
            // Every axis that crosses at this time steps (decided before any is moved).
            let tied: [bool; 3] = [0, 1, 2].map(|a| dir[a] != 0 && n[a] * den[f] == n[f] * den[a]);
            for a in 0..3 {
                if tied[a] {
                    idx[a] += dir[a];
                    n[a] += b;
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "shadow_tests.rs"]
mod tests;
