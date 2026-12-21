//! Incremental two-queue BFS RGB flood-fill light volume (`TASK-S21-14`, `T15`,
//! `docs/research/emissive-light.md` §§3.2, 6, 8).
//!
//! Each RGB channel propagates independently in exact integer light levels (`0..=max_level`,
//! default `15`, dropping by `drop_per_step = 1` per 6-connected air cell step). Edits that add,
//! remove, or recolour emitters, or place or remove solid occluders, run a two-queue BFS
//! (removal queue first, then add queue) whose integer grid equals a fresh from-scratch BFS
//! rebuild bit for bit.

use std::collections::VecDeque;

/// Default maximum flood-fill level per channel (4-bit Minecraft-style range `0..=15`).
pub const DEFAULT_MAX_LEVEL: u8 = 15;

/// One cell edit applied to [`FloodFillVolume::apply_edits`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FloodEdit {
    /// Local grid coordinates `[x, y, z]` within `0..size`.
    pub cell: [usize; 3],
    /// Whether the cell is solid (opaque to external flood propagation).
    pub solid: bool,
    /// Intrinsic per-channel emission level (`0..=max_level`; `0` = not emitting).
    pub emit: [u8; 3],
}

/// Statistics comparing a [`FloodFillVolume`] against a physical [`super::LightScene`] reference
/// (`T15`, `docs/research/emissive-light.md` §8).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloodErrorStats {
    /// Ratio of axis reach to body-diagonal Euclidean reach on an unobstructed point emitter.
    pub octahedral_reach_ratio: f64,
    /// Share of flood-lit air cells (`level > 0`) where the reference irradiance is `< E_MIN`.
    pub lit_below_e_min_share: f64,
    /// Mean `|log2(E_flood / E_ref)|` over air cells lit by both (`level > 0` and `E_ref >= E_MIN`).
    pub mean_log2_error: f64,
    /// Count of flood-lit air cells evaluated.
    pub flood_lit_cells: usize,
    /// Count of mutually lit air cells (`level > 0` and `E_ref >= E_MIN`).
    pub mutually_lit_cells: usize,
}

/// Deterministic integer multiplication `base^exp` without platform `libm` (`T14`).
#[must_use]
pub fn det_pow_f64(base: f64, exp: u8) -> f64 {
    let mut acc = 1.0f64;
    let mut b = base;
    let mut e = exp;
    while e > 0 {
        if (e & 1) != 0 {
            acc *= b;
        }
        e >>= 1;
        if e > 0 {
            b *= b;
        }
    }
    acc
}

/// Converts a discrete flood-fill level (`0..=max_level`) to relative irradiance using the
/// documented `0.8^(max_level - level)` display curve (`0.0` when `level == 0`).
#[must_use]
pub fn level_irradiance(level: u8, max_level: u8, peak: f64) -> f64 {
    if level == 0 || peak <= 0.0 {
        return 0.0;
    }
    let steps = max_level.saturating_sub(level.min(max_level));
    peak * det_pow_f64(0.8, steps)
}

/// 3D incremental two-queue BFS RGB flood-fill volume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FloodFillVolume {
    size: [usize; 3],
    max_level: u8,
    drop_per_step: u8,
    solid: Vec<bool>,
    emit: Vec<[u8; 3]>,
    levels: Vec<[u8; 3]>,
    /// Paired failing control (`T15`): skips the removal BFS queue so removing a lamp leaves
    /// ghost light behind.
    pub add_only_control: bool,
}

impl FloodFillVolume {
    /// Allocates an empty flood-fill volume of dimensions `size` (`[nx, ny, nz]`) with
    /// `max_level` (`>= 1`) and `drop_per_step` (`>= 1`).
    ///
    /// # Panics
    /// When any dimension is `0`, `max_level == 0`, or `drop_per_step == 0`.
    #[must_use]
    pub fn new(size: [usize; 3], max_level: u8, drop_per_step: u8) -> Self {
        let count =
            size[0].checked_mul(size[1]).and_then(|v| v.checked_mul(size[2])).expect("grid size fits");
        assert!(count > 0, "flood-fill grid must be non-empty");
        assert!(max_level > 0, "max_level must be positive");
        assert!(drop_per_step > 0, "drop_per_step must be positive");
        Self {
            size,
            max_level,
            drop_per_step,
            solid: vec![false; count],
            emit: vec![[0; 3]; count],
            levels: vec![[0; 3]; count],
            add_only_control: false,
        }
    }

    /// Standard `15`-level, `1`-drop-per-step flood-fill volume.
    #[must_use]
    pub fn standard(size: [usize; 3]) -> Self {
        Self::new(size, DEFAULT_MAX_LEVEL, 1)
    }

    /// Grid dimensions `[nx, ny, nz]`.
    #[must_use]
    pub const fn size(&self) -> [usize; 3] {
        self.size
    }

    /// Maximum integer level (`15` by default).
    #[must_use]
    pub const fn max_level(&self) -> u8 {
        self.max_level
    }

    /// Attenuation per 6-connected cell step (`1` by default).
    #[must_use]
    pub const fn drop_per_step(&self) -> u8 {
        self.drop_per_step
    }

    #[inline]
    fn idx(&self, cell: [usize; 3]) -> usize {
        debug_assert!(cell[0] < self.size[0] && cell[1] < self.size[1] && cell[2] < self.size[2]);
        cell[0] + self.size[0] * (cell[1] + self.size[1] * cell[2])
    }

    /// Linear cell slice of propagated RGB levels (`[r, g, b]` in `0..=max_level`).
    #[must_use]
    pub fn levels(&self) -> &[[u8; 3]] {
        &self.levels
    }

    /// Linear cell slice of solid occluder flags.
    #[must_use]
    pub fn solid_cells(&self) -> &[bool] {
        &self.solid
    }

    /// Propagated RGB integer level at `cell`.
    #[must_use]
    pub fn level_at(&self, cell: [usize; 3]) -> [u8; 3] {
        self.levels[self.idx(cell)]
    }

    /// Solid flag at `cell`.
    #[must_use]
    pub fn is_solid(&self, cell: [usize; 3]) -> bool {
        self.solid[self.idx(cell)]
    }

    /// Intrinsic emission levels at `cell`.
    #[must_use]
    pub fn emit_at(&self, cell: [usize; 3]) -> [u8; 3] {
        self.emit[self.idx(cell)]
    }

    /// Linear irradiance at `cell` using `0.8^(max_level - level) * peak` per channel.
    #[must_use]
    pub fn irradiance_at(&self, cell: [usize; 3], peak: [f64; 3]) -> [f64; 3] {
        let lvl = self.level_at(cell);
        [0, 1, 2].map(|c| level_irradiance(lvl[c], self.max_level, peak[c]))
    }

    /// Packs the grid into `[r, g, b, solid]` texels (`x` fastest, then `y`, then `z`) for
    /// single-level 3D `Rgba16Float` GPU upload.
    #[must_use]
    pub fn pack_rgba(&self, peak: [f32; 3]) -> Vec<[f32; 4]> {
        self.levels
            .iter()
            .zip(self.solid.iter())
            .map(|(lvl, &solid)| {
                [
                    level_irradiance(lvl[0], self.max_level, f64::from(peak[0])) as f32,
                    level_irradiance(lvl[1], self.max_level, f64::from(peak[1])) as f32,
                    level_irradiance(lvl[2], self.max_level, f64::from(peak[2])) as f32,
                    if solid { 1.0 } else { 0.0 },
                ]
            })
            .collect()
    }

    /// Rebuilds a fresh [`FloodFillVolume`] from scratch using only `self`'s current `solid` and
    /// `emit` arrays (the bit-identity oracle for [`Self::apply_edits`]).
    #[must_use]
    pub fn rebuild_from_scratch(&self) -> Self {
        let mut fresh = Self::new(self.size, self.max_level, self.drop_per_step);
        fresh.solid.copy_from_slice(&self.solid);
        fresh.emit.copy_from_slice(&self.emit);
        for c in 0..3 {
            let mut add_q = VecDeque::new();
            for idx in 0..fresh.emit.len() {
                let e = fresh.emit[idx][c].min(fresh.max_level);
                fresh.emit[idx][c] = e;
                if e > 0 {
                    fresh.levels[idx][c] = e;
                    add_q.push_back(idx);
                }
            }
            fresh.run_add_queue(c, &mut add_q);
        }
        fresh
    }

    /// Applies a single cell edit incrementally via the two-queue BFS.
    pub fn set_cell(&mut self, cell: [usize; 3], solid: bool, emit: [u8; 3]) {
        self.apply_edits(&[FloodEdit { cell, solid, emit }]);
    }

    /// Applies a batch of edits incrementally via the two-queue (remove then add) BFS.
    ///
    /// When [`Self::add_only_control`] is `false` (production), the resulting grid equals
    /// [`Self::rebuild_from_scratch`] bit for bit. When `true` (paired failing control), the
    /// removal queue is skipped, leaving ghost light after lamps are removed or covered.
    pub fn apply_edits(&mut self, edits: &[FloodEdit]) {
        if edits.is_empty() {
            return;
        }
        let mut touched: Vec<(usize, [u8; 3], bool)> = Vec::with_capacity(edits.len());
        for &edit in edits {
            let idx = self.idx(edit.cell);
            let old_lvl = self.levels[idx];
            let was_solid = self.solid[idx];
            let clamped_emit = edit.emit.map(|v| v.min(self.max_level));
            self.solid[idx] = edit.solid;
            self.emit[idx] = clamped_emit;
            if let Some(entry) = touched.iter_mut().find(|(i, _, _)| *i == idx) {
                let _ = entry;
            } else {
                touched.push((idx, old_lvl, was_solid));
            }
        }

        for c in 0..3 {
            let mut remove_q: VecDeque<(usize, u8)> = VecDeque::new();
            let mut add_q: VecDeque<usize> = VecDeque::new();
            for &(idx, old_lvl, was_solid) in &touched {
                let now_solid = self.solid[idx];
                let base = self.emit[idx][c];
                let old = old_lvl[c];

                if self.add_only_control {
                    // Paired failing control (`T15`): never runs removal BFS, only seeds increases
                    // (and zeroes the edited cell itself if solid/darkened).
                    if now_solid || base != old {
                        self.levels[idx][c] = base;
                    }
                    if self.levels[idx][c] > self.drop_per_step {
                        add_q.push_back(idx);
                    }
                    if was_solid && !now_solid {
                        for nb in neighbours_of(self.size, idx).into_iter().flatten() {
                            if self.levels[nb][c] > self.drop_per_step {
                                add_q.push_back(nb);
                            }
                        }
                    }
                    continue;
                }

                if now_solid {
                    // Solid cells hold only their own intrinsic emission `base` (never external
                    // light). If `old > base` (or if it used to transmit external light), remove.
                    self.levels[idx][c] = base;
                    if old > base || !was_solid && old > 0 {
                        remove_q.push_back((idx, old));
                    }
                    if base > self.drop_per_step {
                        add_q.push_back(idx);
                    }
                } else {
                    if old > base {
                        // Air cell had light higher than its new intrinsic base (e.g., lamp
                        // removed or dimmed): clear and let surviving neighbours re-flood it.
                        self.levels[idx][c] = base;
                        remove_q.push_back((idx, old));
                    } else if base > old {
                        self.levels[idx][c] = base;
                    }
                    if base > self.drop_per_step {
                        add_q.push_back(idx);
                    }
                    if was_solid {
                        // Occluder removed: existing lit neighbours may now flood into this cell.
                        for nb in neighbours_of(self.size, idx).into_iter().flatten() {
                            if self.levels[nb][c] > self.drop_per_step {
                                add_q.push_back(nb);
                            }
                        }
                    }
                }
            }

            if !self.add_only_control {
                self.run_remove_queue(c, &mut remove_q, &mut add_q);
            }
            self.run_add_queue(c, &mut add_q);
        }
    }

    fn run_remove_queue(
        &mut self,
        c: usize,
        remove_q: &mut VecDeque<(usize, u8)>,
        add_q: &mut VecDeque<usize>,
    ) {
        let drop = self.drop_per_step;
        let size = self.size;
        while let Some((u, old_val)) = remove_q.pop_front() {
            let threshold = old_val.saturating_sub(drop);
            for nb in neighbours_of(size, u).into_iter().flatten() {
                let nb_val = self.levels[nb][c];
                if nb_val == 0 {
                    continue;
                }
                if nb_val <= threshold {
                    let nb_emit = self.emit[nb][c];
                    if !self.solid[nb] && nb_emit < nb_val {
                        self.levels[nb][c] = nb_emit;
                        remove_q.push_back((nb, nb_val));
                        if nb_emit > drop {
                            add_q.push_back(nb);
                        }
                    } else if nb_val > drop {
                        // Self-sustaining emitter (or solid emitter): re-floods cleared space.
                        add_q.push_back(nb);
                    }
                } else if nb_val > drop {
                    // Strictly brighter than anything `u` could have supplied: surviving source.
                    add_q.push_back(nb);
                }
            }
        }
    }

    fn run_add_queue(&mut self, c: usize, add_q: &mut VecDeque<usize>) {
        let drop = self.drop_per_step;
        let size = self.size;
        while let Some(u) = add_q.pop_front() {
            let u_val = self.levels[u][c];
            if u_val <= drop {
                continue;
            }
            let cand = u_val - drop;
            for nb in neighbours_of(size, u).into_iter().flatten() {
                if !self.solid[nb] && self.levels[nb][c] < cand {
                    self.levels[nb][c] = cand;
                    add_q.push_back(nb);
                }
            }
        }
    }
}

#[inline]
fn neighbours_of(size: [usize; 3], idx: usize) -> [Option<usize>; 6] {
    let [nx, ny, nz] = size;
    let x = idx % nx;
    let y = (idx / nx) % ny;
    let z = idx / (nx * ny);
    let stride_y = nx;
    let stride_z = nx * ny;
    [
        (x > 0).then(|| idx - 1),
        (x + 1 < nx).then(|| idx + 1),
        (y > 0).then(|| idx - stride_y),
        (y + 1 < ny).then(|| idx + stride_y),
        (z > 0).then(|| idx - stride_z),
        (z + 1 < nz).then(|| idx + stride_z),
    ]
}

/// Computes the unobstructed octahedral reach ratio (`axis_reach / diagonal_reach`) for a single
/// point emitter at the centre of a cubic grid (`side = 2 * max_level + 1`) with `max_level` and
/// `drop_per_step`.
#[must_use]
pub fn octahedral_reach_ratio(max_level: u8, drop_per_step: u8) -> f64 {
    let half = usize::from(max_level) + 1;
    let side = 2 * half + 1;
    let mut vol = FloodFillVolume::new([side, side, side], max_level, drop_per_step);
    vol.set_cell([half, half, half], true, [max_level, 0, 0]);
    let mut ax_reach = 0usize;
    let mut diag_steps = 0usize;
    for d in 1..=half {
        if vol.level_at([half + d, half, half])[0] > 0 {
            ax_reach = d;
        }
        if vol.level_at([half + d, half + d, half + d])[0] > 0 {
            diag_steps = d;
        }
    }
    if diag_steps == 0 {
        return 0.0;
    }
    let diag_euclid = (diag_steps as f64) * 3.0f64.sqrt();
    (ax_reach as f64) / diag_euclid
}

/// Computes the three `T15` flood-fill error statistics against the physical [`super::LightScene`]
/// reference on a given volume and reference ambient-cube evaluator (`E_MIN = 2^-10 * pi`).
///
/// `ref_irradiance(cell)` returns the reference scalar irradiance `[r, g, b]` (e.g. max over the 6
/// ambient-cube faces) at `cell`'s centre, and `peak` is the flood-fill peak irradiance per
/// channel at `max_level`.
#[must_use]
pub fn evaluate_error_stats(
    vol: &FloodFillVolume,
    peak: [f64; 3],
    octahedral_max_level: u8,
    mut ref_irradiance: impl FnMut([usize; 3]) -> [f64; 3],
) -> FloodErrorStats {
    let [nx, ny, nz] = vol.size();
    let e_min = cav_core::voxel::light::E_MIN;
    let mut flood_lit_cells = 0usize;
    let mut lit_below_e_min = 0usize;
    let mut mutually_lit_cells = 0usize;
    let mut sum_abs_log2 = 0.0f64;

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let cell = [x, y, z];
                if vol.is_solid(cell) {
                    continue;
                }
                let lvl = vol.level_at(cell);
                let flood_e = vol.irradiance_at(cell, peak);
                let flood_lum = flood_e[0].max(flood_e[1]).max(flood_e[2]);
                if lvl.iter().all(|&l| l == 0) || flood_lum <= 0.0 {
                    continue;
                }
                flood_lit_cells += 1;
                let r_e = ref_irradiance(cell);
                let ref_lum = r_e[0].max(r_e[1]).max(r_e[2]);
                if ref_lum < e_min {
                    lit_below_e_min += 1;
                } else {
                    mutually_lit_cells += 1;
                    sum_abs_log2 += (flood_lum / ref_lum).log2().abs();
                }
            }
        }
    }

    let lit_below_e_min_share =
        if flood_lit_cells > 0 { lit_below_e_min as f64 / flood_lit_cells as f64 } else { 0.0 };
    let mean_log2_error = if mutually_lit_cells > 0 { sum_abs_log2 / mutually_lit_cells as f64 } else { 0.0 };

    FloodErrorStats {
        octahedral_reach_ratio: octahedral_reach_ratio(octahedral_max_level, vol.drop_per_step()),
        lit_below_e_min_share,
        mean_log2_error,
        flood_lit_cells,
        mutually_lit_cells,
    }
}
