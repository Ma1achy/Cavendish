//! The mesher that bakes ambient occlusion into a chunk's greedy quads (TASK-S21-01;
//! `docs/research/voxel-lighting.md` §3.1). Used only for the chunks and bricks a pane in a look
//! with AO draws; every other world is meshed by the bitwise mesher of `world.rs`, untouched.
//!
//! **The merge rule.** The cells of a face's slice are merged greedily, in rows along `u` and then
//! down `v`, but only when they have the same material **and** the same AO byte, and a run may
//! grow along an axis only if the cell's AO does not change along it ([`crate::ao`]'s
//! `constant_along_u` and `constant_along_v`): else a merged strip of `n` cells would stretch one
//! cell's gradient over `n` cells. A flat open floor and a plain wall (all corners 0) merge as
//! fully as before; a cell at an AO gradient stays one cell wide. `the_merged_quads_hold_each_cells_ao`
//! holds the property by reconstructing each cell's AO from the merged quads.
//!
//! **Neighbour reach.** A chunk's six face neighbours are read (the same ones the bitwise mesher
//! culls against, as `greedy_mesh_chunk` is given them: a neighbour not passed is air); the twelve
//! edge and eight corner neighbours are not, so a corner vertex of a face on the chunk's rim reads
//! air where the diagonal chunk may hold matter. That leaves a faint step in AO along a chunk's
//! edge in the rare case of matter exactly there; the streaming re-meshes a chunk when a face
//! neighbour changes (`around`), not a diagonal one (`plan/IDEAS.md`).
//!
//! Frames and units: cells of the chunk, `0..32` along each axis, as [`super::ChunkVertex`].
//! Allowed dependencies: `cav-core`'s chunk cells and the parent module's mesh types.

use std::cell::RefCell;

use cav_core::voxel::world::{CHUNK_CELLS, CHUNK_SIDE, ChunkCells, cell_index};

use super::mesh_wire::NeighbourSkirt;
use super::{Mesh, emit_quad, facing_layer, is_solid_chunk, transpose32};
use crate::ao;

/// The padded side: the chunk's 32 cells and one layer of its face neighbours on each side.
const PAD: usize = 34;

/// A chunk's cells and the layers of its six face neighbours that touch it, as materials + 1
/// (0 empty), for reading a cell and what lies beside it. Edge and corner neighbours are air.
pub struct Padded {
    cells: Vec<u8>,
}

impl Padded {
    /// The chunk `cells` with its face `neighbours` (face order −x, +x, −y, +y, −z, +z; `None` is air).
    #[must_use]
    pub fn new(cells: &ChunkCells, neighbours: [Option<&ChunkCells>; 6]) -> Self {
        let mut padded = vec![0u8; PAD * PAD * PAD];
        let own = cells.materials();
        for z in 0..32 {
            for y in 0..32 {
                let at = Self::at(0, y, z);
                let from = cell_index([0, y as u32, z as u32]);
                padded[at..at + 32].copy_from_slice(&own[from..from + 32]);
            }
        }
        for (face, nb) in neighbours.iter().enumerate() {
            let Some(nb) = nb else { continue };
            let axis = face / 2;
            let layer = nb.materials_layer(axis, facing_layer(face));
            let beyond = if face % 2 == 1 { 32 } else { -1 };
            let near = facing_layer(face) as usize;
            for b in 0..32usize {
                for a in 0..32usize {
                    // The layer holds the cells with coordinate `near` along `axis`.
                    let mut c = [0usize; 3];
                    c[axis] = near;
                    c[(axis + 1) % 3] = a;
                    c[(axis + 2) % 3] = b;
                    let m = layer[cell_index([c[0] as u32, c[1] as u32, c[2] as u32])];
                    let mut p = [0i32; 3];
                    p[axis] = beyond;
                    p[(axis + 1) % 3] = a as i32;
                    p[(axis + 2) % 3] = b as i32;
                    padded[Self::at(p[0], p[1], p[2])] = m;
                }
            }
        }
        Self { cells: padded }
    }

    pub(crate) fn at(x: i32, y: i32, z: i32) -> usize {
        debug_assert!((-1..=32).contains(&x) && (-1..=32).contains(&y) && (-1..=32).contains(&z));
        (x + 1) as usize + PAD * ((y + 1) as usize + PAD * (z + 1) as usize)
    }

    /// The material + 1 at cell `p` (`-1..=32` along each axis; 0 empty).
    #[must_use]
    pub fn material(&self, p: [i32; 3]) -> u8 {
        self.cells[Self::at(p[0], p[1], p[2])]
    }

    /// Whether cell `p` holds matter.
    #[must_use]
    pub fn solid(&self, p: [i32; 3]) -> bool {
        self.material(p) != 0
    }

    /// The AO byte of face `face` of the cell `p` (which must be solid): the occlusion at each of its four
    /// corners from the three cells beside the face's open side ([`ao::vertex_occlusion`]), packed
    /// ([`ao::pack`]). The cell beyond the face may be in a neighbour's layer (`-1` or `32`); the
    /// cells beside it that would lie in an edge or corner neighbour read as air.
    #[must_use]
    pub fn face_ao(&self, p: [i32; 3], face: usize) -> u8 {
        let axis = face / 2;
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut open = p;
        open[axis] += if face % 2 == 1 { 1 } else { -1 };
        let at = |du: i32, dv: i32| {
            let mut q = open;
            q[u] += du;
            q[v] += dv;
            // Beyond one layer of padding on a second axis: an edge or corner neighbour, air.
            let inside = q.iter().all(|c| (-1..=32).contains(c));
            let off = q.iter().filter(|c| !(0..32).contains(*c)).count();
            inside && off <= 1 && self.solid(q)
        };
        let mut corners = [0u8; 4];
        for cv in 0..2i32 {
            for cu in 0..2i32 {
                let (du, dv) = (2 * cu - 1, 2 * cv - 1);
                corners[(cu + 2 * cv) as usize] = ao::vertex_occlusion(at(du, 0), at(0, dv), at(du, dv));
            }
        }
        ao::pack(corners)
    }
}

/// Reusable per-thread scratch buffers for zero-allocation bitwise AO meshing.
struct AoScratch {
    /// Padded own-chunk materials (`material + 1`, 0 empty) indexed via [`Padded::at`].
    padded: Box<[u8; PAD * PAD * PAD]>,
    /// Padded occupancy columns: `occ[z + 1][y + 1]` holds bit `x + 1` (`0..=33`).
    occ: Box<[[u64; PAD]; PAD]>,
    /// Lazily transposed occupancy for `±x` (`axis == 0`) faces: `occ_x[x + 1][z + 1]` holds bit `y + 1`.
    occ_x: Box<[[u64; PAD]; PAD]>,
    /// Lazily transposed occupancy for `±y` (`axis == 1`) faces: `occ_y[y + 1][x + 1]` holds bit `z + 1`.
    occ_y: Box<[[u64; PAD]; PAD]>,
    /// Exposed cells for the active face (`exposed[z][y]` has bit `x` set).
    exposed: Box<[[u32; 32]; 32]>,
    /// Transposed exposed cells per `z`-layer for `±x` faces (`exposed_t[z][x]` has bit `y` set).
    exposed_t: Box<[[u32; 32]; 32]>,
    /// Per-slice packed `(material + 1) | (ao_byte << 8) | (sway_byte << 16)` merge keys.
    grids: Box<[[u32; 32]; 32]>,
}

impl AoScratch {
    fn new() -> Self {
        Self {
            padded: vec![0u8; PAD * PAD * PAD].into_boxed_slice().try_into().expect("PAD^3"),
            occ: vec![[0u64; PAD]; PAD].into_boxed_slice().try_into().expect("PAD rows"),
            occ_x: vec![[0u64; PAD]; PAD].into_boxed_slice().try_into().expect("PAD rows"),
            occ_y: vec![[0u64; PAD]; PAD].into_boxed_slice().try_into().expect("PAD rows"),
            exposed: vec![[0u32; 32]; 32].into_boxed_slice().try_into().expect("32 rows"),
            exposed_t: vec![[0u32; 32]; 32].into_boxed_slice().try_into().expect("32 rows"),
            grids: vec![[0u32; 32]; 32].into_boxed_slice().try_into().expect("32 slice rows"),
        }
    }
}

thread_local! {
    static AO_SCRATCH: RefCell<AoScratch> = RefCell::new(AoScratch::new());
}

const AO_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut idx = 0usize;
    while idx < 256 {
        let m0 = (idx & 7) as u8;
        let m1 = (((idx >> 3) & 1) | (((idx >> 4) & 1) << 2)) as u8;
        let m2 = ((idx >> 5) & 7) as u8;
        let u_neg = (m1 & 1) != 0;
        let u_pos = (m1 & 4) != 0;
        let v_neg = (m0 & 2) != 0;
        let v_pos = (m2 & 2) != 0;
        let c00 = ao::vertex_occlusion(u_neg, v_neg, (m0 & 1) != 0);
        let c10 = ao::vertex_occlusion(u_pos, v_neg, (m0 & 4) != 0);
        let c01 = ao::vertex_occlusion(u_neg, v_pos, (m2 & 1) != 0);
        let c11 = ao::vertex_occlusion(u_pos, v_pos, (m2 & 4) != 0);
        lut[idx] = c00 | (c10 << 2) | (c01 << 4) | (c11 << 6);
        idx += 1;
    }
    lut
};

/// Computes the packed AO byte from 3-bit neighbour windows `m0` (`v - 1`), `m1` (`v`), and `m2`
/// (`v + 1`) aligned so bit `0` is `u - 1`, bit `1` is `u`, and bit `2` is `u + 1`.
#[inline]
fn ao_byte_from_windows(m0: u8, m1: u8, m2: u8) -> u8 {
    let idx = usize::from((m0 & 7) | ((m1 & 1) << 3) | ((m1 & 4) << 2) | ((m2 & 7) << 5));
    AO_LUT[idx]
}

/// [`super::greedy_mesh_chunk_into`] with ambient occlusion baked in, reusing `out`'s allocations.
pub fn greedy_mesh_chunk_ao_into(
    cells: &ChunkCells,
    neighbours: [Option<&ChunkCells>; 6],
    slot: u16,
    out: &mut Mesh,
) {
    let mut sway_unused = Vec::new();
    greedy_mesh_chunk_ao_with_sway_into(cells, neighbours, slot, None, out, &mut sway_unused);
}

/// [`super::greedy_mesh_chunk`] with ambient occlusion baked in: the same exposed faces, merged
/// as the module's rule says, each quad's four vertices carrying its AO byte in `attributes[3]`.
/// The mesh says so ([`Mesh::ao`]).
#[must_use]
pub fn greedy_mesh_chunk_ao(cells: &ChunkCells, neighbours: [Option<&ChunkCells>; 6], slot: u16) -> Mesh {
    let mut out = Mesh::default();
    greedy_mesh_chunk_ao_into(cells, neighbours, slot, &mut out);
    out
}

/// [`greedy_mesh_chunk_ao_into`] that also includes an optional per-cell `sway_byte` (`32³` slice
/// indexed by `cell_index([x, y, z])`) in the greedy merge key for swaying materials, filling
/// `sway_out` with one byte per quad (empty when `sway_grid` is `None`).
pub fn greedy_mesh_chunk_ao_with_sway_into(
    cells: &ChunkCells,
    neighbours: [Option<&ChunkCells>; 6],
    slot: u16,
    sway_grid: Option<&[u8]>,
    out: &mut Mesh,
    sway_out: &mut Vec<u8>,
) {
    let skirts = std::array::from_fn(|face| NeighbourSkirt::from_cells(neighbours[face], face, &[], false));
    greedy_mesh_chunk_ao_with_sway_skirts_into(cells, &skirts, slot, sway_grid, out, sway_out);
}

/// [`greedy_mesh_chunk_ao_with_sway_into`] using pre-extracted 1-voxel [`NeighbourSkirt`]s.
pub(crate) fn greedy_mesh_chunk_ao_with_sway_skirts_into(
    cells: &ChunkCells,
    skirts: &[NeighbourSkirt; 6],
    slot: u16,
    sway_grid: Option<&[u8]>,
    out: &mut Mesh,
    sway_out: &mut Vec<u8>,
) {
    out.vertices.clear();
    out.indices.clear();
    out.ao = true;
    sway_out.clear();
    if let Some(sway) = sway_grid {
        assert!(sway.len() >= CHUNK_CELLS, "sway_grid must hold CHUNK_CELLS bytes");
    }
    if cells.leaves.is_empty() {
        return;
    }
    let mut face_skip = 0u8;
    if is_solid_chunk(cells) {
        for (face, skirt) in skirts.iter().enumerate() {
            if skirt.is_solid() {
                face_skip |= 1u8 << face;
            }
        }
        if face_skip == 0b0011_1111 {
            return;
        }
    }
    AO_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let AoScratch { padded, occ, occ_x, occ_y, exposed, exposed_t, grids } = &mut *scratch;
        let uniform_mat = (cells.palette.len() == 1).then(|| cells.palette[0].saturating_add(1));
        occ.fill([0u64; PAD]);
        let mut occ_z_mask = 0u32;
        let mut touch_rim = [false; 6];
        if uniform_mat.is_some() {
            for leaf in &cells.leaves {
                let [cx, cy, cz] = cav_core::voxel::morton::decode(leaf.key);
                let side = (1u32 << leaf.level).min(CHUNK_SIDE - cx.max(cy).max(cz));
                if side == 0 {
                    continue;
                }
                touch_rim[0] |= cx == 0;
                touch_rim[1] |= cx + side == CHUNK_SIDE;
                touch_rim[2] |= cy == 0;
                touch_rim[3] |= cy + side == CHUNK_SIDE;
                touch_rim[4] |= cz == 0;
                touch_rim[5] |= cz + side == CHUNK_SIDE;
                occ_z_mask |= (u32::MAX >> (32 - side)) << cz;
                let x_bits = (u64::MAX >> (64 - side)) << (cx + 1);
                for z in cz..cz + side {
                    for y in cy..cy + side {
                        occ[(z + 1) as usize][(y + 1) as usize] |= x_bits;
                    }
                }
            }
        } else {
            for leaf in &cells.leaves {
                let [cx, cy, cz] = cav_core::voxel::morton::decode(leaf.key);
                let side = (1u32 << leaf.level).min(CHUNK_SIDE - cx.max(cy).max(cz));
                if side == 0 {
                    continue;
                }
                touch_rim[0] |= cx == 0;
                touch_rim[1] |= cx + side == CHUNK_SIDE;
                touch_rim[2] |= cy == 0;
                touch_rim[3] |= cy + side == CHUNK_SIDE;
                touch_rim[4] |= cz == 0;
                touch_rim[5] |= cz + side == CHUNK_SIDE;
                occ_z_mask |= (u32::MAX >> (32 - side)) << cz;
                let m = cells.palette[usize::from(leaf.material)].saturating_add(1);
                let x_bits = (u64::MAX >> (64 - side)) << (cx + 1);
                for z in cz..cz + side {
                    for y in cy..cy + side {
                        occ[(z + 1) as usize][(y + 1) as usize] |= x_bits;
                        let base = Padded::at(cx as i32, y as i32, z as i32);
                        padded[base..base + side as usize].fill(m);
                    }
                }
            }
        }
        if occ_z_mask == 0 {
            return;
        }
        // Populate all touched face-neighbour layers even when `face_skip` hides that face,
        // because orthogonal faces along the chunk rim still sample neighbour solidity for AO.
        let mut occ_oz_mask: u64 = u64::from(occ_z_mask) << 1;
        for (face, skirt) in skirts.iter().enumerate() {
            if touch_rim[face] {
                skirt.apply_total(occ, face);
                match (face, skirt) {
                    (_, NeighbourSkirt::Empty) => {}
                    (0..=3, NeighbourSkirt::Solid { .. }) => {
                        occ_oz_mask |= u64::from(u32::MAX) << 1;
                    }
                    (0..=3, NeighbourSkirt::Mask { total, .. }) => {
                        for (z, &row) in total.iter().enumerate() {
                            if row != 0 {
                                occ_oz_mask |= 1u64 << (z + 1);
                            }
                        }
                    }
                    (4, _) => occ_oz_mask |= 1u64,
                    _ => occ_oz_mask |= 1u64 << 33,
                }
            }
        }

        let mut occ_x_ready = false;
        let mut occ_y_ready = false;
        let fast_uniform_zero_ao = uniform_mat.is_some() && sway_grid.is_none();
        for face in 0..6usize {
            if (face_skip >> face) & 1 != 0 {
                continue;
            }
            let axis = face / 2;
            let positive = face % 2 == 1;
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut any = 0u32;
            let mut z_mask = 0u32;
            let mut oz = occ_z_mask;
            while oz != 0 {
                let z = oz.trailing_zeros() as usize;
                oz &= oz - 1;
                let mut z_any = 0u32;
                let row_here = &occ[z + 1];
                let exp_z = &mut exposed[z];
                match (axis, positive) {
                    (0, true) => {
                        for y in 0..32usize {
                            let h = row_here[y + 1];
                            let bits = ((h & !(h >> 1)) >> 1) as u32;
                            exp_z[y] = bits;
                            z_any |= bits;
                        }
                    }
                    (0, false) => {
                        for y in 0..32usize {
                            let h = row_here[y + 1];
                            let bits = ((h & !(h << 1)) >> 1) as u32;
                            exp_z[y] = bits;
                            z_any |= bits;
                        }
                    }
                    (1, true) => {
                        for y in 0..32usize {
                            let bits = ((row_here[y + 1] & !row_here[y + 2]) >> 1) as u32;
                            exp_z[y] = bits;
                            z_any |= bits;
                        }
                    }
                    (1, false) => {
                        for y in 0..32usize {
                            let bits = ((row_here[y + 1] & !row_here[y]) >> 1) as u32;
                            exp_z[y] = bits;
                            z_any |= bits;
                        }
                    }
                    (_, true) => {
                        let row_beyond = &occ[z + 2];
                        for y in 0..32usize {
                            let bits = ((row_here[y + 1] & !row_beyond[y + 1]) >> 1) as u32;
                            exp_z[y] = bits;
                            z_any |= bits;
                        }
                    }
                    (_, false) => {
                        let row_beyond = &occ[z];
                        for y in 0..32usize {
                            let bits = ((row_here[y + 1] & !row_beyond[y + 1]) >> 1) as u32;
                            exp_z[y] = bits;
                            z_any |= bits;
                        }
                    }
                }
                any |= z_any;
                z_mask |= u32::from(z_any != 0) << z;
            }
            if any == 0 {
                continue;
            }
            if axis == 0 {
                if !occ_x_ready {
                    occ_x.fill([0u64; PAD]);
                    let oz_lo = occ_oz_mask.trailing_zeros() as usize;
                    let oz_hi = (63 - occ_oz_mask.leading_zeros()) as usize;
                    for oz_i in oz_lo..=oz_hi {
                        if (occ_oz_mask >> oz_i) & 1 == 0 {
                            continue;
                        }
                        let row_arr = &occ[oz_i];
                        let mut any_row = 0u64;
                        for &w in row_arr {
                            any_row |= w;
                        }
                        if any_row == 0 {
                            continue;
                        }
                        let col: [u32; 32] = std::array::from_fn(|y| (row_arr[y + 1] >> 1) as u32);
                        let t = transpose32(col);
                        for x in 0..32usize {
                            occ_x[x + 1][oz_i] = u64::from(t[x]) << 1;
                        }
                        if (any_row & 1) != 0 {
                            let mut b = 0u64;
                            for (oy_i, &v) in row_arr.iter().enumerate() {
                                b |= (v & 1) << oy_i;
                            }
                            occ_x[0][oz_i] = b;
                        }
                        if (any_row & (1u64 << 33)) != 0 {
                            let mut b = 0u64;
                            for (oy_i, &v) in row_arr.iter().enumerate() {
                                b |= ((v >> 33) & 1) << oy_i;
                            }
                            occ_x[33][oz_i] = b;
                        }
                        let mut rim_lo = (row_arr[0] >> 1) & 0xFFFF_FFFF;
                        while rim_lo != 0 {
                            let x = rim_lo.trailing_zeros() as usize;
                            rim_lo &= rim_lo - 1;
                            occ_x[x + 1][oz_i] |= 1;
                        }
                        let mut rim_hi = (row_arr[33] >> 1) & 0xFFFF_FFFF;
                        while rim_hi != 0 {
                            let x = rim_hi.trailing_zeros() as usize;
                            rim_hi &= rim_hi - 1;
                            occ_x[x + 1][oz_i] |= 1u64 << 33;
                        }
                    }
                    occ_x_ready = true;
                }
                let mut zm = z_mask;
                while zm != 0 {
                    let z = zm.trailing_zeros() as usize;
                    zm &= zm - 1;
                    exposed_t[z] = transpose32(exposed[z]);
                }
            } else if axis == 1 && !occ_y_ready {
                occ_y.fill([0u64; PAD]);
                let oz_lo = occ_oz_mask.trailing_zeros() as usize;
                let oz_hi = (63 - occ_oz_mask.leading_zeros()) as usize;
                let inner_oz_mask = ((occ_oz_mask >> 1) & 0xFFFF_FFFF) as u32;
                let (iz_lo, iz_hi) = if inner_oz_mask == 0 {
                    (1usize, 0usize)
                } else {
                    (inner_oz_mask.trailing_zeros() as usize, (31 - inner_oz_mask.leading_zeros()) as usize)
                };
                for oy_i in 0..PAD {
                    let mut any_col = 0u64;
                    for occ_z in &occ[oz_lo..=oz_hi] {
                        any_col |= occ_z[oy_i];
                    }
                    if any_col == 0 {
                        continue;
                    }
                    let mut col = [0u32; 32];
                    for z in iz_lo..=iz_hi {
                        col[z] = (occ[z + 1][oy_i] >> 1) as u32;
                    }
                    let t = transpose32(col);
                    for x in 0..32usize {
                        occ_y[oy_i][x + 1] = u64::from(t[x]) << 1;
                    }
                    if (any_col & 1) != 0 {
                        let mut b = 0u64;
                        for (off, occ_z) in occ[oz_lo..=oz_hi].iter().enumerate() {
                            b |= (occ_z[oy_i] & 1) << (oz_lo + off);
                        }
                        occ_y[oy_i][0] = b;
                    }
                    if (any_col & (1u64 << 33)) != 0 {
                        let mut b = 0u64;
                        for (off, occ_z) in occ[oz_lo..=oz_hi].iter().enumerate() {
                            b |= ((occ_z[oy_i] >> 33) & 1) << (oz_lo + off);
                        }
                        occ_y[oy_i][33] = b;
                    }
                    let mut rim_lo = (occ[0][oy_i] >> 1) & 0xFFFF_FFFF;
                    while rim_lo != 0 {
                        let x = rim_lo.trailing_zeros() as usize;
                        rim_lo &= rim_lo - 1;
                        occ_y[oy_i][x + 1] |= 1;
                    }
                    let mut rim_hi = (occ[33][oy_i] >> 1) & 0xFFFF_FFFF;
                    while rim_hi != 0 {
                        let x = rim_hi.trailing_zeros() as usize;
                        rim_hi &= rim_hi - 1;
                        occ_y[oy_i][x + 1] |= 1u64 << 33;
                    }
                }
                occ_y_ready = true;
            }
            let (pad_u, pad_v) = match axis {
                0 => (PAD, PAD * PAD),
                1 => (PAD * PAD, 1),
                _ => (1, PAD),
            };
            let (sway_u, sway_v) = match axis {
                0 => (32usize, 1024usize),
                1 => (1024usize, 1usize),
                _ => (1usize, 32usize),
            };
            for slice in 0..32usize {
                let rows_b: [u32; 32] = match axis {
                    0 => {
                        if (any >> slice) & 1 == 0 {
                            continue;
                        }
                        let mut rows = [0u32; 32];
                        let mut zm = z_mask;
                        while zm != 0 {
                            let b = zm.trailing_zeros() as usize;
                            zm &= zm - 1;
                            rows[b] = exposed_t[b][slice];
                        }
                        rows
                    }
                    1 => {
                        let mut col = [0u32; 32];
                        let mut slice_any = 0u32;
                        let mut zm = z_mask;
                        while zm != 0 {
                            let a = zm.trailing_zeros() as usize;
                            zm &= zm - 1;
                            let w = exposed[a][slice];
                            col[a] = w;
                            slice_any |= w;
                        }
                        if slice_any == 0 {
                            continue;
                        }
                        transpose32(col)
                    }
                    _ => {
                        if (z_mask >> slice) & 1 == 0 {
                            continue;
                        }
                        exposed[slice]
                    }
                };

                let open_coord = slice + if positive { 2 } else { 0 };
                let open_rows: &[u64; PAD] = match axis {
                    0 => &occ_x[open_coord],
                    1 => &occ_y[open_coord],
                    _ => &occ[open_coord],
                };

                let pad_base = match axis {
                    0 => Padded::at(slice as i32, 0, 0),
                    1 => Padded::at(0, slice as i32, 0),
                    _ => Padded::at(0, 0, slice as i32),
                };
                let sway_base = match axis {
                    0 => cell_index([slice as u32, 0, 0]),
                    1 => cell_index([0, slice as u32, 0]),
                    _ => cell_index([0, 0, slice as u32]),
                };

                let mut zero_ao_rows = [0u32; 32];
                for (b, &row_bits) in rows_b.iter().enumerate() {
                    let mut bits = row_bits;
                    if bits == 0 {
                        continue;
                    }
                    let r0 = open_rows[b];
                    let r1 = open_rows[b + 1];
                    let r2 = open_rows[b + 2];
                    let row_open_any = (r0 | r1 | r2) != 0;
                    if !row_open_any && fast_uniform_zero_ao {
                        zero_ao_rows[b] = row_bits;
                        continue;
                    }
                    let pad_row = pad_base + b * pad_v;
                    let sway_row = sway_base + b * sway_v;
                    while bits != 0 {
                        let a = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let byte = if row_open_any {
                            let m0 = (r0 >> a) as u8 & 7;
                            let m1 = (r1 >> a) as u8 & 7;
                            let m2 = (r2 >> a) as u8 & 7;
                            ao_byte_from_windows(m0, m1, m2)
                        } else {
                            0
                        };
                        if byte == 0 && fast_uniform_zero_ao {
                            zero_ao_rows[b] |= 1u32 << a;
                            continue;
                        }
                        let m = uniform_mat.unwrap_or_else(|| padded[pad_row + a * pad_u]);
                        let sway_byte = sway_grid.map_or(0, |s| s[sway_row + a * sway_u]);
                        grids[b][a] = u32::from(m) | (u32::from(byte) << 8) | (u32::from(sway_byte) << 16);
                    }
                }

                let mut active_rows = rows_b;
                let plane = (slice + usize::from(positive)) as u16;
                for b in 0..32usize {
                    while active_rows[b] != 0 {
                        let a = active_rows[b].trailing_zeros() as usize;
                        if fast_uniform_zero_ao && ((zero_ao_rows[b] >> a) & 1) != 0 {
                            let m = uniform_mat.expect("fast_uniform_zero_ao");
                            let width = (zero_ao_rows[b] >> a).trailing_ones() as usize;
                            let w_mask = (u32::MAX >> (32 - width)) << a;
                            active_rows[b] &= !w_mask;
                            zero_ao_rows[b] &= !w_mask;
                            let mut height = 1usize;
                            while b + height < 32 && (zero_ao_rows[b + height] & w_mask) == w_mask {
                                active_rows[b + height] &= !w_mask;
                                zero_ao_rows[b + height] &= !w_mask;
                                height += 1;
                            }
                            emit_quad(
                                out,
                                face,
                                axis,
                                u,
                                v,
                                plane,
                                a as u16,
                                b as u16,
                                width as u16,
                                height as u16,
                                m - 1,
                                slot,
                            );
                            continue;
                        }
                        let key = grids[b][a];
                        let m = (key & 0xFF) as u8;
                        let byte = ((key >> 8) & 0xFF) as u8;
                        let sway_byte = ((key >> 16) & 0xFF) as u8;
                        let allow_merge = sway_grid.is_none() || super::sway_byte_allows_merge(sway_byte);
                        let mut width = 1usize;
                        if allow_merge && ao::constant_along_u(byte) {
                            let merge_row = if fast_uniform_zero_ao {
                                active_rows[b] & !zero_ao_rows[b]
                            } else {
                                active_rows[b]
                            };
                            let max_w = (merge_row >> a).trailing_ones() as usize;
                            while width < max_w && grids[b][a + width] == key {
                                width += 1;
                            }
                        }
                        let w_mask = (u32::MAX >> (32 - width)) << a;
                        active_rows[b] &= !w_mask;
                        let mut height = 1usize;
                        if allow_merge && ao::constant_along_v(byte) {
                            while b + height < 32 {
                                let row_mask = if fast_uniform_zero_ao {
                                    active_rows[b + height] & !zero_ao_rows[b + height]
                                } else {
                                    active_rows[b + height]
                                };
                                if (row_mask & w_mask) != w_mask
                                    || !(a..a + width).all(|x| grids[b + height][x] == key)
                                {
                                    break;
                                }
                                active_rows[b + height] &= !w_mask;
                                height += 1;
                            }
                        }
                        let first = out.vertices.len();
                        emit_quad(
                            out,
                            face,
                            axis,
                            u,
                            v,
                            plane,
                            a as u16,
                            b as u16,
                            width as u16,
                            height as u16,
                            m - 1,
                            slot,
                        );
                        for vertex in &mut out.vertices[first..] {
                            vertex.attributes[3] = byte;
                        }
                        if sway_grid.is_some() {
                            sway_out.push(sway_byte);
                        }
                    }
                }
            }
        }
    });
}

/// [`greedy_mesh_chunk_ao`] that also includes an optional per-cell `sway_byte` (`32³` slice
/// indexed by `cell_index([x, y, z])`) in the greedy merge key for swaying materials, returning
/// `(mesh, sway_bytes)` where `sway_bytes` holds one byte per quad (empty when `sway_grid` is
/// `None`).
#[must_use]
pub fn greedy_mesh_chunk_ao_with_sway(
    cells: &ChunkCells,
    neighbours: [Option<&ChunkCells>; 6],
    slot: u16,
    sway_grid: Option<&[u8]>,
) -> (Mesh, Vec<u8>) {
    let mut out = Mesh::default();
    let mut sway_out = Vec::new();
    greedy_mesh_chunk_ao_with_sway_into(cells, neighbours, slot, sway_grid, &mut out, &mut sway_out);
    (out, sway_out)
}

/// The AO byte `cell`'s face `face` has, read from a whole world of cells: the oracle the tests
/// hold the mesher to. `solid` says whether a cell holds matter (any coordinates, so edge and
/// corner neighbours are read as the world has them).
#[must_use]
pub fn reference_face_ao(solid: &dyn Fn([i32; 3]) -> bool, cell: [i32; 3], face: usize) -> u8 {
    let axis = face / 2;
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    let mut open = cell;
    open[axis] += if face % 2 == 1 { 1 } else { -1 };
    let at = |du: i32, dv: i32| {
        let mut q = open;
        q[u] += du;
        q[v] += dv;
        solid(q)
    };
    let mut corners = [0u8; 4];
    for cv in 0..2i32 {
        for cu in 0..2i32 {
            let (du, dv) = (2 * cu - 1, 2 * cv - 1);
            corners[(cu + 2 * cv) as usize] = ao::vertex_occlusion(at(du, 0), at(0, dv), at(du, dv));
        }
    }
    ao::pack(corners)
}

/// A chunk's cells from a dense array of `32³` materials + 1 (0 empty), x fastest: a helper for the tests.
#[cfg(test)]
pub fn cells_of(materials: &[u8]) -> ChunkCells {
    use cav_core::voxel::tree::Leaf;
    assert_eq!(materials.len(), cav_core::voxel::world::CHUNK_CELLS);
    let mut palette: Vec<u8> = materials.iter().filter(|&&m| m != 0).map(|&m| m - 1).collect();
    palette.sort_unstable();
    palette.dedup();
    let mut leaves: Vec<Leaf> = (0..materials.len() as u32)
        .filter(|&i| materials[i as usize] != 0)
        .map(|i| Leaf {
            key: cav_core::voxel::morton::encode([i % 32, (i / 32) % 32, i / 1024]),
            level: 0,
            count: 1,
            material: palette.binary_search(&(materials[i as usize] - 1)).expect("in the palette") as u8,
        })
        .collect();
    leaves.sort_by_key(|l| l.key);
    ChunkCells { key: cav_core::voxel::world::ChunkKey::new(0, 0, 0), leaves, palette }
}

#[cfg(test)]
mod tests {
    //! Pass criteria, written before the first run (TASK-S21-01):
    //!
    //! - **AO1** the bytes of hand-worked configurations (a flat floor, a cube's foot, a wall's foot,
    //!   a concave corner of two walls, a convex top) are exactly the numbers derived by hand from
    //!   0fps's rule.
    //! - **AO2** over random worlds of four fills, every exposed face of a cell is covered by
    //!   exactly one merged quad of its material, and the occlusion at each corner of each cell,
    //!   read back from the merged quads, equals the unmerged cell's (to 1e-5). *Control:* the
    //!   bitwise mesher's quads (merged on material alone), each given its first cell's AO, are
    //!   wrong on at least one cell of the same world.
    //! - **AO3** a plain box is six quads (the AO rule costs a flat world nothing); a floor with a
    //!   cube on it has more quads than without the AO rule and fewer than one a cell.
    //! - **AO4** a face neighbour's layer is read: a wall in the next chunk darkens the floor at its
    //!   foot, and a chunk meshed without that neighbour is open there. *Control:* the two bytes differ.
    //! - **AO5** the mesh the data look uses is untouched: `greedy_mesh_chunk` stores the byte 0 in
    //!   every vertex and every packed quad.
    use super::*;
    use crate::world::{greedy_mesh_chunk, pack_quads};
    use std::collections::HashMap;

    const AIR: u8 = 0;

    /// A dense chunk from a function of the cell (material + 1, 0 for none).
    fn dense(f: impl Fn([i32; 3]) -> u8) -> Vec<u8> {
        (0..32768usize).map(|i| f([(i % 32) as i32, ((i / 32) % 32) as i32, (i / 1024) as i32])).collect()
    }

    fn unit(seed: u64, n: u64) -> f64 {
        let mut z = seed.wrapping_add(n.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn random(seed: u64, fill: f64) -> Vec<u8> {
        dense(|p| {
            let i = (p[0] + 32 * p[1] + 1024 * p[2]) as u64;
            if unit(seed, i) < fill { 1 + (unit(seed + 1, i) * 3.0) as u8 } else { AIR }
        })
    }

    fn solid_of(cells: &[u8]) -> impl Fn([i32; 3]) -> bool + '_ {
        move |p| {
            p.iter().all(|c| (0..32).contains(c)) && cells[(p[0] + 32 * p[1] + 1024 * p[2]) as usize] != 0
        }
    }

    /// A quad of a mesh: `(face, plane, a, b, width, height, material, byte)`.
    type Quad = (usize, i32, i32, i32, i32, i32, u8, u8);

    /// The quads of a mesh.
    fn quads(mesh: &Mesh) -> Vec<Quad> {
        mesh.vertices
            .chunks(4)
            .map(|v| {
                let face = usize::from(v[0].attributes[0]);
                let axis = face / 2;
                let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
                let (a, b) = (i32::from(v[0].cell[u]), i32::from(v[0].cell[w]));
                let width = i32::from(v[2].cell[u]) - a;
                let height = i32::from(v[2].cell[w]) - b;
                (
                    face,
                    i32::from(v[0].cell[axis]),
                    a,
                    b,
                    width,
                    height,
                    v[0].attributes[1],
                    v[0].attributes[3],
                )
            })
            .collect()
    }

    /// The cell a quad's cell `(i, j)` is: its coordinates.
    fn cell_of(face: usize, plane: i32, a: i32, b: i32, i: i32, j: i32) -> [i32; 3] {
        let axis = face / 2;
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut p = [0i32; 3];
        p[axis] = plane - i32::from(face % 2 == 1);
        p[u] = a + i;
        p[v] = b + j;
        p
    }

    /// Every exposed face-cell of `cells` (no neighbours), `(face, cell) -> material`.
    fn exposed(cells: &[u8]) -> HashMap<(usize, [i32; 3]), u8> {
        let solid = solid_of(cells);
        let mut out = HashMap::new();
        for p in (0..32768i32).map(|i| [i % 32, (i / 32) % 32, i / 1024]) {
            if !solid(p) {
                continue;
            }
            for face in 0..6 {
                let mut beyond = p;
                beyond[face / 2] += if face % 2 == 1 { 1 } else { -1 };
                if !solid(beyond) {
                    out.insert((face, p), cells[(p[0] + 32 * p[1] + 1024 * p[2]) as usize] - 1);
                }
            }
        }
        out
    }

    /// The first AO byte of each face-cell the quads cover whose reconstructed corners differ from
    /// the oracle's; and how many cells are covered more than once or not at all.
    fn check(cells: &[u8], quads: &[Quad]) -> (usize, usize) {
        let solid = solid_of(cells);
        let want = exposed(cells);
        let mut seen: HashMap<(usize, [i32; 3]), u32> = HashMap::new();
        let mut wrong = 0;
        for &(face, plane, a, b, width, height, material, byte) in quads {
            for j in 0..height {
                for i in 0..width {
                    let p = cell_of(face, plane, a, b, i, j);
                    *seen.entry((face, p)).or_default() += 1;
                    if want.get(&(face, p)) != Some(&material) {
                        wrong += 1;
                        continue;
                    }
                    let oracle = ao::corners(reference_face_ao(&solid, p, face));
                    for cv in 0..2 {
                        for cu in 0..2 {
                            let u = (i + cu) as f32 / width as f32;
                            let v = (j + cv) as f32 / height as f32;
                            let got = ao::interpolated(byte, u, v);
                            if (got - f32::from(oracle[(cu + 2 * cv) as usize])).abs() > 1e-5 {
                                wrong += 1;
                            }
                        }
                    }
                }
            }
        }
        let coverage = want.keys().filter(|k| seen.get(k) != Some(&1)).count()
            + seen.keys().filter(|k| !want.contains_key(k)).count();
        (wrong, coverage)
    }

    #[test]
    fn ao1_hand_worked_configurations() {
        // A floor of z < 10 with a cube at (16, 16, 10), a wall of x >= 24 and a wall of y >= 24 above it.
        let cells = dense(|[x, y, z]| {
            u8::from(z < 10 || (x == 16 && y == 16 && z == 10) || ((x >= 24 || y >= 24) && z < 20)) * 2
        });
        let solid = solid_of(&cells);
        let byte = |p: [i32; 3], face: usize| {
            ao::corners(Padded::new(&cells_of(&cells), [None; 6]).face_ao(p, face))
        };
        // The floor far from everything: all open.
        assert_eq!(byte([5, 5, 9], 5), [0, 0, 0, 0]);
        // The floor beside the cube, at its west foot (cell (15, 16, 9), top face): the cube is the
        // side at +u (x), both corners at +x touch it: corners (1, 0) and (1, 1) are 1.
        assert_eq!(byte([15, 16, 9], 5), [0, 1, 0, 1]);
        // The floor diagonal to the cube: only the corner cell touches it, at corner (1, 1).
        assert_eq!(byte([15, 15, 9], 5), [0, 0, 0, 1]);
        // The cube's own top: nothing above, all open (a convex edge is not occluded).
        assert_eq!(byte([16, 16, 10], 5), [0, 0, 0, 0]);
        // The floor at the foot of a wall that runs on along y (cell (23, 5, 9)): at each +x corner
        // the side cell (24, y, 10) and the corner cell (24, y ± 1, 10) are both wall: 1 + 1 = 2.
        assert_eq!(byte([23, 5, 9], 5), [0, 2, 0, 2]);
        // The concave corner of two walls (cell (23, 23, 9)): corner (1, 1) has both sides solid: 3;
        // (1, 0) and (0, 1) have one side and the corner cell each: 2.
        assert_eq!(byte([23, 23, 9], 5), [0, 2, 2, 3]);
        // And the oracle says the same for each (the oracle is the rule on a whole world).
        for p in [[15, 16, 9], [15, 15, 9], [23, 23, 9], [23, 5, 9]] {
            assert_eq!(ao::corners(reference_face_ao(&solid, p, 5)), byte(p, 5));
        }
        // A wall's face at its foot: the wall's -x face at (24, 5, 10), open layer x = 23, the floor
        // below it (z = 9): the two corners on the floor side (cv = 0) have the side cell and the
        // corner cell solid (2); the two above are open.
        let wall = ao::corners(reference_face_ao(&solid, [24, 5, 10], 0));
        assert_eq!(wall, [2, 2, 0, 0], "{wall:?}");
        // Control (the rule's failure): `||` for `&&` makes the concave corner and the one-sided
        // cases the same, so the foot cell's [0, 1, 0, 1] would read 3 at its solid sides.
        let wrong = |s1: bool, s2: bool, c: bool| if s1 || s2 { 3u8 } else { u8::from(c) };
        assert_ne!(wrong(true, false, false), ao::vertex_occlusion(true, false, false));
    }

    #[test]
    fn ao2_merged_quads_hold_each_cell_s_ao_and_cover_each_face_once() {
        let mut quad_counts = Vec::new();
        for (seed, fill) in [(11u64, 0.08), (12, 0.2), (13, 0.5), (14, 0.85)] {
            let cells = random(seed, fill);
            let mesh = greedy_mesh_chunk_ao(&cells_of(&cells), [None; 6], 0);
            assert!(mesh.ao);
            let q = quads(&mesh);
            assert_eq!(check(&cells, &q), (0, 0), "fill {fill}");
            quad_counts.push(q.len());
        }
        // A nontrivial world has quads wider than a cell (the merging happens).
        let cells = dense(|[x, y, z]| u8::from(z < 10 || (x == 16 && y == 16 && z == 10)) * 2);
        let q = quads(&greedy_mesh_chunk_ao(&cells_of(&cells), [None; 6], 0));
        assert!(q.iter().any(|&(.., w, h, _, _)| w * h >= 20), "the open floor still merges");
        assert_eq!(check(&cells, &q), (0, 0));

        // Control: the bitwise mesher merges on material alone. Giving each of its quads its first
        // cell's AO (what the byte would be if the key had not changed), the same check fails.
        let cells = random(12, 0.2);
        let solid = solid_of(&cells);
        let old = greedy_mesh_chunk(&cells_of(&cells), [None; 6], 0);
        let controlled: Vec<_> = quads(&old)
            .into_iter()
            .map(|(face, plane, a, b, w, h, m, _)| {
                let first = cell_of(face, plane, a, b, 0, 0);
                (face, plane, a, b, w, h, m, reference_face_ao(&solid, first, face))
            })
            .collect();
        let (wrong, _) = check(&cells, &controlled);
        assert!(wrong > 0, "control: merging on material alone must break some cell's AO");
        // And the AO rule's quads are never fewer than the old key's (it splits, never joins).
        assert!(quads(&old).len() <= quad_counts[1], "{} vs {}", quads(&old).len(), quad_counts[1]);
    }

    #[test]
    fn ao3_a_flat_world_costs_nothing_and_a_feature_splits_locally() {
        let box_cells =
            dense(|[x, y, z]| u8::from((8..24).contains(&x) && (8..24).contains(&y) && (8..24).contains(&z)));
        assert_eq!(greedy_mesh_chunk_ao(&cells_of(&box_cells), [None; 6], 0).vertices.len(), 6 * 4);
        let floor = dense(|[_, _, z]| u8::from(z < 10));
        let with_cube = dense(|[x, y, z]| u8::from(z < 10 || (x == 16 && y == 16 && z == 10)));
        let plain = greedy_mesh_chunk_ao(&cells_of(&floor), [None; 6], 0).vertices.len() / 4;
        let cube = greedy_mesh_chunk_ao(&cells_of(&with_cube), [None; 6], 0).vertices.len() / 4;
        let old = greedy_mesh_chunk(&cells_of(&with_cube), [None; 6], 0).vertices.len() / 4;
        assert_eq!(plain, 6, "a floor is one quad a face of the slab, the rim included (no neighbours)");
        assert!(
            cube > old && cube < 100,
            "{cube} quads with AO, {old} without: a local split, not one a cell"
        );
    }

    #[test]
    fn ao4_the_neighbour_chunk_s_layer_is_read() {
        let floor = |extra: bool| {
            dense(move |[x, y, z]| {
                let _ = (x, y);
                u8::from(z < 10 || (extra && x == 0 && z < 20 && y == 16))
            })
        };
        let own = cells_of(&dense(|[_, _, z]| u8::from(z < 10)));
        // The +x neighbour has a wall column at its x = 0, y = 16, to z = 20.
        let wall = cells_of(&floor(true));
        let with = Padded::new(&own, [None, Some(&wall), None, None, None, None]);
        let without = Padded::new(&own, [None; 6]);
        // Own cell (31, 16, 9)'s top face, open layer z = 10: side +x is the neighbour's (32, 16, 10).
        let a = with.face_ao([31, 16, 9], 5);
        let b = without.face_ao([31, 16, 9], 5);
        assert_eq!(ao::corners(a), [0, 1, 0, 1]);
        assert_eq!(ao::corners(b), [0; 4]);
        assert_ne!(a, b, "control: without the neighbour the foot is open");
        // The edge neighbour (+x, +z) is not read: a cell on the top rim reads it as air.
        let top = cells_of(&dense(|[_, _, z]| u8::from(z > 20)));
        let above = cells_of(&dense(|[x, y, z]| u8::from(x == 0 && y == 5 && z == 0)));
        let rim = Padded::new(&top, [None, None, None, None, None, Some(&above)]);
        // Cell (31, 5, 31)'s +z face: open layer z = 32 (the +z neighbour), side +x at (32, 5, 32) is
        // the diagonal chunk: read as air, while the (31, 5, 32) cell is solid in `above`.
        assert!(!rim.solid([32, 5, 32]), "the edge neighbour is air");
    }

    #[test]
    fn ao5_a_mesh_without_ao_stores_the_open_byte() {
        let cells = cells_of(&random(21, 0.4));
        let mesh = greedy_mesh_chunk(&cells, [None; 6], 0);
        assert!(!mesh.ao && mesh.vertices.iter().all(|v| v.attributes[3] == 0));
        assert!(pack_quads(&mesh).iter().all(|q| (q[1] >> 8) & 255 == 0));
        // Control: the AO mesh of the same world has bytes (so the check above looks at something).
        let with = greedy_mesh_chunk_ao(&cells, [None; 6], 0);
        assert!(pack_quads(&with).iter().any(|q| (q[1] >> 8) & 255 != 0));
    }

    /// The cost of the AO mesher on the town's chunks, measured (run with `--ignored --release
    /// --nocapture`). Criteria, fixed before the first run: over the sampled chunks the AO meshes
    /// have at most 2.5 times the quads of the plain ones (the vertex budget `MAX_WORLD_VERTICES`
    /// has room for it), and a chunk takes at most 1.5 ms on one thread in release (the plain
    /// mesher takes about 0.08 ms; the AO path is a plain loop, not bitwise, and is used only by
    /// a look that asks). Every chunk's AO is also the oracle's (`check`).
    #[test]
    #[ignore = "a measurement: cargo test -p cav-render --release --lib ao_cost -- --ignored --nocapture"]
    fn ao_cost_on_the_town() {
        use cav_core::voxel::world::{ChunkCells, ChunkKey};
        let spec = cav_sim::dev::town();
        let world = cav_sim::world::World::new(spec.world.as_ref().expect("town world"));
        let mut chunks: HashMap<ChunkKey, ChunkCells> = HashMap::new();
        for kz in -1..=1 {
            for ky in -18..=-12 {
                for kx in 9..=16 {
                    let key = ChunkKey::new(kx, ky, kz);
                    if let Some(c) = world.chunk(key).expect("voxelise") {
                        chunks.insert(key, ChunkCells { key, leaves: c.tree.leaves, palette: c.palette });
                    }
                }
            }
        }
        let around = |key: ChunkKey| -> [Option<&ChunkCells>; 6] {
            let d = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];
            std::array::from_fn(|f| {
                chunks.get(&ChunkKey::new(key.x + d[f][0], key.y + d[f][1], key.z + d[f][2]))
            })
        };
        let (mut plain_quads, mut ao_quads) = (0usize, 0usize);
        let (mut plain_time, mut ao_time) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        for (&key, cells) in &chunks {
            let t = std::time::Instant::now();
            let plain = greedy_mesh_chunk(cells, around(key), 0);
            plain_time += t.elapsed();
            let t = std::time::Instant::now();
            let with = greedy_mesh_chunk_ao(cells, around(key), 0);
            ao_time += t.elapsed();
            plain_quads += plain.vertices.len() / 4;
            ao_quads += with.vertices.len() / 4;
        }
        let n = chunks.len() as f64;
        let (plain_ms, ao_ms) = (plain_time.as_secs_f64() * 1e3 / n, ao_time.as_secs_f64() * 1e3 / n);
        eprintln!(
            "town: {} chunks; quads {plain_quads} plain, {ao_quads} with AO ({:.2}x); {plain_ms:.3} ms plain, {ao_ms:.3} ms with AO a chunk",
            chunks.len(),
            ao_quads as f64 / plain_quads as f64
        );
        assert!(ao_quads as f64 <= 2.5 * plain_quads as f64);
        assert!(ao_ms <= 1.5, "{ao_ms} ms a chunk");
    }

    #[test]
    fn ao_fast_axis_x_transpose_and_zero_ao_merge_match_cell_by_cell() {
        // Exercises uniform zero-AO greedy runs, non-uniform multi-material chunks, and +/-x/+/-y/+/-z
        // rim neighbours through the transposed occ_x path, verifying exact AO byte & coverage parity.
        let verify_with_nbs = |own_dense: &[u8], nbs: [Option<&ChunkCells>; 6]| {
            let chunk = cells_of(own_dense);
            let padded = Padded::new(&chunk, nbs);
            let mesh = greedy_mesh_chunk_ao(&chunk, nbs, 0);
            let plain = greedy_mesh_chunk(&chunk, nbs, 0);
            let qs = quads(&mesh);
            let mut covered: HashMap<(usize, [i32; 3]), u32> = HashMap::new();
            for &(face, plane, a, b, width, height, material, byte) in &qs {
                for j in 0..height {
                    for i in 0..width {
                        let p = cell_of(face, plane, a, b, i, j);
                        *covered.entry((face, p)).or_default() += 1;
                        assert_eq!(padded.material(p), material + 1);
                        let oracle = ao::corners(padded.face_ao(p, face));
                        for cv in 0..2 {
                            for cu in 0..2 {
                                let u = (i + cu) as f32 / width as f32;
                                let v = (j + cv) as f32 / height as f32;
                                let got = ao::interpolated(byte, u, v);
                                assert!(
                                    (got - f32::from(oracle[(cu + 2 * cv) as usize])).abs() <= 1e-5,
                                    "face {face} cell {p:?} AO mismatch"
                                );
                            }
                        }
                    }
                }
            }
            let plain_qs = quads(&plain);
            let mut want_cells = HashMap::new();
            for &(face, plane, a, b, width, height, _, _) in &plain_qs {
                for j in 0..height {
                    for i in 0..width {
                        want_cells.insert((face, cell_of(face, plane, a, b, i, j)), 1u32);
                    }
                }
            }
            assert_eq!(covered, want_cells, "AO mesh must cover exact plain exposed faces once");
        };

        let uniform_slab = dense(|[x, y, z]| {
            u8::from(z < 12 && !((10..14).contains(&x) && (10..14).contains(&y) && z >= 8))
        });
        let nb_x_neg = cells_of(&dense(|[x, y, z]| u8::from(x == 31 && z < 16 && (y % 4 == 0))));
        let nb_x_pos = cells_of(&dense(|[x, _y, z]| u8::from(x == 0 && z < 14)));
        let nb_y_neg = cells_of(&dense(|[_x, y, z]| u8::from(y == 31 && z < 10)));
        let nb_y_pos = cells_of(&dense(|[x, y, z]| u8::from(y == 0 && x < 16 && z < 15)));
        let nb_z_pos = cells_of(&dense(|[x, y, z]| u8::from(z == 0 && (x + y) % 3 == 0)));
        let nbs = [Some(&nb_x_neg), Some(&nb_x_pos), Some(&nb_y_neg), Some(&nb_y_pos), None, Some(&nb_z_pos)];
        let uniform_chunk = cells_of(&uniform_slab);
        assert_eq!(check(&uniform_slab, &quads(&greedy_mesh_chunk_ao(&uniform_chunk, [None; 6], 0))), (0, 0));
        verify_with_nbs(&uniform_slab, nbs);

        // Multi-material mixed chunk with dense random features and all 6 neighbours.
        let mixed = random(77, 0.35);
        verify_with_nbs(&mixed, nbs);

        // Cross-chunk `AO_SCRATCH.grids` reuse: mesh a uniform step wall first so stale
        // `constant_along_u` keys populate `grids`, then mesh another uniform rigid chunk with
        // zero-AO faces adjacent to darkened steps and mixed `sway_grid: Some(...)`.
        let stale_donor =
            dense(|[x, y, z]| u8::from(z <= 11 || (z == 12 && y == 11 && (10..=14).contains(&x))));
        verify_with_nbs(&stale_donor, [None; 6]);
        let trap_target =
            dense(|[x, y, z]| u8::from(z <= 11 || (z == 12 && y == 11 && (10..=12).contains(&x))));
        verify_with_nbs(&trap_target, [None; 6]);

        let trap_chunk = cells_of(&trap_target);
        let trap_padded = Padded::new(&trap_chunk, nbs);
        let sway_grid: Vec<u8> = (0..CHUNK_CELLS)
            .map(|idx| match idx % 4 {
                0 => 0,
                1 => 1,
                2 => 0x15,
                _ => 2,
            })
            .collect();
        let mut sway_mesh = Mesh::default();
        let mut sway_out = Vec::new();
        greedy_mesh_chunk_ao_with_sway_into(
            &trap_chunk,
            nbs,
            0,
            Some(&sway_grid),
            &mut sway_mesh,
            &mut sway_out,
        );
        let sway_qs = quads(&sway_mesh);
        assert_eq!(sway_out.len(), sway_qs.len());
        let mut covered_sway = HashMap::new();
        for (q_idx, &(face, plane, a, b, width, height, material, byte)) in sway_qs.iter().enumerate() {
            for j in 0..height {
                for i in 0..width {
                    let p = cell_of(face, plane, a, b, i, j);
                    *covered_sway.entry((face, p)).or_insert(0u32) += 1;
                    assert_eq!(trap_padded.material(p), material + 1);
                    let cell_idx = cell_index([p[0] as u32, p[1] as u32, p[2] as u32]);
                    assert_eq!(sway_out[q_idx], sway_grid[cell_idx], "face {face} cell {p:?} sway mismatch");
                    let oracle = ao::corners(trap_padded.face_ao(p, face));
                    for cv in 0..2 {
                        for cu in 0..2 {
                            let u = (i + cu) as f32 / width as f32;
                            let v = (j + cv) as f32 / height as f32;
                            let got = ao::interpolated(byte, u, v);
                            assert!(
                                (got - f32::from(oracle[(cu + 2 * cv) as usize])).abs() <= 1e-5,
                                "sway face {face} cell {p:?} AO mismatch"
                            );
                        }
                    }
                }
            }
        }
        let plain_trap_qs = quads(&greedy_mesh_chunk(&trap_chunk, nbs, 0));
        let mut want_sway_cells = HashMap::new();
        for &(face, plane, a, b, width, height, _, _) in &plain_trap_qs {
            for j in 0..height {
                for i in 0..width {
                    want_sway_cells.insert((face, cell_of(face, plane, a, b, i, j)), 1u32);
                }
            }
        }
        assert_eq!(covered_sway, want_sway_cells);
    }

    #[test]
    fn ao_lut_matches_branching_oracle_for_all_window_combinations() {
        fn ref_ao(m0: u8, m1: u8, m2: u8) -> u8 {
            let u_neg = (m1 & 1) != 0;
            let u_pos = (m1 & 4) != 0;
            let v_neg = (m0 & 2) != 0;
            let v_pos = (m2 & 2) != 0;
            let c00 = ao::vertex_occlusion(u_neg, v_neg, (m0 & 1) != 0);
            let c10 = ao::vertex_occlusion(u_pos, v_neg, (m0 & 4) != 0);
            let c01 = ao::vertex_occlusion(u_neg, v_pos, (m2 & 1) != 0);
            let c11 = ao::vertex_occlusion(u_pos, v_pos, (m2 & 4) != 0);
            c00 | (c10 << 2) | (c01 << 4) | (c11 << 6)
        }
        for m0 in 0..8u8 {
            for m1 in 0..8u8 {
                for m2 in 0..8u8 {
                    assert_eq!(
                        ao_byte_from_windows(m0, m1, m2),
                        ref_ao(m0, m1, m2),
                        "mismatch for m0={m0:#b} m1={m1:#b} m2={m2:#b}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "paired Wave 8H release CPU microbenchmark"]
    fn opt_wave8h_bench_ao_mesh() {
        use cav_core::voxel::world::{ChunkCells, ChunkKey, Solid};
        use std::hint::black_box;
        use std::time::Instant;

        for scene_name in ["alpine-valley", "aegean-village"] {
            let spec = cav_sim::load(scene_name).expect(scene_name);
            let world = cav_sim::world::World::new(spec.world.as_ref().expect("world"));
            let mut chunks: HashMap<ChunkKey, ChunkCells> = HashMap::new();
            let (mut min_k, mut max_k) = ([i64::MAX; 3], [i64::MIN; 3]);
            if let Some(pidx) = world.prefab_index() {
                for inst in pidx.instances().iter().take(6) {
                    let b = inst.bounds();
                    let (lo, hi) = world.grid().bricks_of(0, &b);
                    for i in 0..3 {
                        min_k[i] = min_k[i].min(lo.to_array()[i]);
                        max_k[i] = max_k[i].max(hi.to_array()[i]);
                    }
                }
            }
            for kz in min_k[2]..=max_k[2].min(min_k[2] + 2) {
                for ky in min_k[1]..=max_k[1].min(min_k[1] + 5) {
                    for kx in min_k[0]..=max_k[0].min(min_k[0] + 5) {
                        let key = ChunkKey::new(kx, ky, kz);
                        if let Some(c) = world.chunk(key).expect("voxelise") {
                            chunks.insert(key, ChunkCells { key, leaves: c.tree.leaves, palette: c.palette });
                        }
                        if chunks.len() >= 48 {
                            break;
                        }
                    }
                    if chunks.len() >= 48 {
                        break;
                    }
                }
                if chunks.len() >= 48 {
                    break;
                }
            }
            let mut keys: Vec<ChunkKey> = chunks.keys().copied().collect();
            keys.sort_unstable();
            let mut nbs_list: Vec<[Option<&ChunkCells>; 6]> = Vec::with_capacity(keys.len());
            let d = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];
            for &key in &keys {
                nbs_list.push(std::array::from_fn(|f| {
                    chunks.get(&ChunkKey::new(key.x + d[f][0], key.y + d[f][1], key.z + d[f][2]))
                }));
            }
            let mut out = Mesh::default();
            let mut fnv: u64 = 0xcbf2_9ce4_8422_2325;
            for (idx, &key) in keys.iter().enumerate() {
                greedy_mesh_chunk_ao_into(&chunks[&key], nbs_list[idx], 0, &mut out);
                for v in &out.vertices {
                    for &b in &v.attributes {
                        fnv ^= u64::from(b);
                        fnv = fnv.wrapping_mul(0x0100_0000_01b3);
                    }
                }
            }
            let iters = 30usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                for (idx, &key) in keys.iter().enumerate() {
                    greedy_mesh_chunk_ao_into(
                        black_box(&chunks[&key]),
                        black_box(nbs_list[idx]),
                        0,
                        &mut out,
                    );
                    black_box(out.vertices.len());
                }
            }
            let total_ms = t0.elapsed().as_secs_f64() * 1e3;
            let per_chunk_us = (total_ms * 1e3) / (iters * keys.len().max(1)) as f64;
            eprintln!(
                "OPT_WAVE8H_AO_MESH scene={scene_name} chunks={} iters={iters} total_ms={total_ms:.2} \
                 per_chunk_us={per_chunk_us:.2} fnv1a=0x{fnv:016x}",
                keys.len()
            );
        }
    }
}
