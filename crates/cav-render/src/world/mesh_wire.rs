//! Lossless binary wire codec and compact 1-voxel boundary skirts for off-thread browser
//! chunk and coarse-brick meshing (`crates/cav-render/src/world/mesher_web.rs`).
//!
//! Zero `target_arch` cfgs: native unit tests exercise the exact wire format, bounds checks,
//! and bit-identity against direct native meshing.

use std::cell::RefCell;
use std::rc::Rc;

use cav_core::voxel::morton;
use cav_core::voxel::tree::Leaf;
use cav_core::voxel::world::{CHUNK_CELLS, CHUNK_SIDE, ChunkCells, ChunkKey, MAX_MATERIALS};

use super::{
    SwayKind, facing_layer, is_solid_chunk, mesh_chunk_for_world_with_skirts, pack_quads_with_sway,
    palette_has_sway,
};

const KIND_MESH_CHUNK: u8 = 1;
const MESH_OK: u8 = 1;
const MESH_REFUSED: u8 = 2;

const SKIRT_EMPTY: u8 = 0;
const SKIRT_SOLID_RIGID: u8 = 1;
const SKIRT_MASK: u8 = 2;
const SKIRT_MASK_WITH_RIGID: u8 = 3;
const SKIRT_SOLID_SWAY: u8 = 4;

/// Hard upper bound on quads in a single `32³` chunk (`6` faces per cell).
pub const MAX_CHUNK_QUADS: usize = CHUNK_CELLS * 6;
/// Hard upper bound on a single wire request (`4 MiB`).
const MAX_WIRE_BYTES: usize = 4 * 1024 * 1024;

/// Compact 1-voxel boundary layer of a face neighbour chunk (`0..6`, `-x/+x/-y/+y/-z/+z`).
///
/// Replaces sending six full `ChunkCells` (up to tens of KiB each) with `1` byte for empty or
/// solid-rigid neighbours and `129`/`257` bytes for mixed boundary layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
pub enum NeighbourSkirt {
    /// Neighbour is absent or has zero occupied cells on the facing `32×32` layer.
    Empty,
    /// Neighbour's facing `32×32` layer is completely occupied and every cell is rigid.
    Solid {
        /// Whether every occupied cell on the facing layer has `SwayKind::None`.
        rigid: bool,
    },
    /// Bitmask of occupied cells on the facing `32×32` layer (`[u32; 32]`).
    ///
    /// - For `±x` (`axis == 0`): `total[z]` has bit `y` set.
    /// - For `±y` (`axis == 1`): `total[z]` has bit `x` set.
    /// - For `±z` (`axis == 2`): `total[y]` has bit `x` set.
    Mask {
        /// All occupied cells on the facing layer.
        total: [u32; 32],
        /// Rigid (`SwayKind::None`) occupied cells when different from `total`.
        rigid: Option<[u32; 32]>,
    },
}

impl NeighbourSkirt {
    /// Extracts the facing `32×32` boundary skirt from an optional neighbour chunk.
    #[must_use]
    pub fn from_cells(
        nb: Option<&ChunkCells>,
        face: usize,
        sway_kinds: &[SwayKind],
        need_rigid: bool,
    ) -> Self {
        let Some(nb) = nb else {
            return Self::Empty;
        };
        if nb.leaves.is_empty() {
            return Self::Empty;
        }
        if is_solid_chunk(nb) {
            let rigid = if !need_rigid {
                true
            } else {
                let mat = nb.palette.first().copied().unwrap_or(0);
                sway_kinds.get(usize::from(mat)).copied().unwrap_or(SwayKind::None) == SwayKind::None
            };
            return Self::Solid { rigid };
        }
        let axis = face / 2;
        let layer = facing_layer(face);
        let track_rigid = need_rigid && palette_has_sway(&nb.palette, sway_kinds);
        let mut total = [0u32; 32];
        let mut rigid = [0u32; 32];
        for leaf in &nb.leaves {
            let lo = morton::decode(leaf.key);
            let side = (1u32 << leaf.level).min(CHUNK_SIDE - lo[0].max(lo[1]).max(lo[2]));
            if side == 0 || layer < lo[axis] || layer >= lo[axis] + side {
                continue;
            }
            let is_rigid = if !track_rigid {
                true
            } else {
                let mat = nb.palette.get(usize::from(leaf.material)).copied().unwrap_or(0);
                sway_kinds.get(usize::from(mat)).copied().unwrap_or(SwayKind::None) == SwayKind::None
            };
            match axis {
                0 => {
                    let span_y = side.min(CHUNK_SIDE - lo[1]);
                    let y_bits = (u32::MAX >> (32 - span_y)) << lo[1];
                    let z_end = (lo[2] + side).min(CHUNK_SIDE);
                    for z in lo[2]..z_end {
                        total[z as usize] |= y_bits;
                        if is_rigid {
                            rigid[z as usize] |= y_bits;
                        }
                    }
                }
                1 => {
                    let span_x = side.min(CHUNK_SIDE - lo[0]);
                    let x_bits = (u32::MAX >> (32 - span_x)) << lo[0];
                    let z_end = (lo[2] + side).min(CHUNK_SIDE);
                    for z in lo[2]..z_end {
                        total[z as usize] |= x_bits;
                        if is_rigid {
                            rigid[z as usize] |= x_bits;
                        }
                    }
                }
                _ => {
                    let span_x = side.min(CHUNK_SIDE - lo[0]);
                    let x_bits = (u32::MAX >> (32 - span_x)) << lo[0];
                    let y_end = (lo[1] + side).min(CHUNK_SIDE);
                    for y in lo[1]..y_end {
                        total[y as usize] |= x_bits;
                        if is_rigid {
                            rigid[y as usize] |= x_bits;
                        }
                    }
                }
            }
        }
        if total == [0u32; 32] {
            return Self::Empty;
        }
        let all_solid = total == [u32::MAX; 32];
        if all_solid && (!track_rigid || rigid == [u32::MAX; 32]) {
            return Self::Solid { rigid: true };
        }
        if all_solid && track_rigid && rigid == [0u32; 32] {
            return Self::Solid { rigid: false };
        }
        Self::Mask { total, rigid: (track_rigid && rigid != total).then_some(rigid) }
    }

    /// Returns `true` when every cell of the facing `32×32` layer is occupied.
    #[must_use]
    pub const fn is_solid(&self) -> bool {
        matches!(self, Self::Solid { .. })
    }

    /// Applies total occupancy of `self` onto the padded `34×34` chunk occupancy array.
    pub(crate) fn apply_total(&self, occ: &mut [[u64; 34]; 34], face: usize) {
        match self {
            Self::Empty => {}
            Self::Solid { .. } => Self::apply_rows(occ, face, &[u32::MAX; 32]),
            Self::Mask { total, .. } => Self::apply_rows(occ, face, total),
        }
    }

    /// Applies rigid (`SwayKind::None`) occupancy of `self` onto `rigid_occ`.
    pub(crate) fn apply_rigid(&self, rigid_occ: &mut [[u64; 34]; 34], face: usize) {
        match self {
            Self::Empty | Self::Solid { rigid: false } => {}
            Self::Solid { rigid: true } => Self::apply_rows(rigid_occ, face, &[u32::MAX; 32]),
            Self::Mask { total, rigid } => Self::apply_rows(rigid_occ, face, rigid.as_ref().unwrap_or(total)),
        }
    }

    /// Returns the total occupancy bitmask rows (`[u32; 32]`) for this skirt.
    pub(crate) const fn total_rows(&self) -> [u32; 32] {
        match self {
            Self::Empty => [0u32; 32],
            Self::Solid { .. } => [u32::MAX; 32],
            Self::Mask { total, .. } => *total,
        }
    }

    fn apply_rows(occ: &mut [[u64; 34]; 34], face: usize, rows: &[u32; 32]) {
        match face {
            0 => {
                for (z, &row) in rows.iter().enumerate() {
                    let mut b = row;
                    while b != 0 {
                        let y = b.trailing_zeros() as usize;
                        b &= b - 1;
                        occ[z + 1][y + 1] |= 1u64;
                    }
                }
            }
            1 => {
                for (z, &row) in rows.iter().enumerate() {
                    let mut b = row;
                    while b != 0 {
                        let y = b.trailing_zeros() as usize;
                        b &= b - 1;
                        occ[z + 1][y + 1] |= 1u64 << 33;
                    }
                }
            }
            2 => {
                for (z, &row) in rows.iter().enumerate() {
                    occ[z + 1][0] |= u64::from(row) << 1;
                }
            }
            3 => {
                for (z, &row) in rows.iter().enumerate() {
                    occ[z + 1][33] |= u64::from(row) << 1;
                }
            }
            4 => {
                for (y, &row) in rows.iter().enumerate() {
                    occ[0][y + 1] |= u64::from(row) << 1;
                }
            }
            _ => {
                for (y, &row) in rows.iter().enumerate() {
                    occ[33][y + 1] |= u64::from(row) << 1;
                }
            }
        }
    }
}

/// Decoded packed mesh returned by a meshing worker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedChunkMesh {
    /// Packed `QuadArena` `[word0, word1]` quads (carrying material, AO byte, sway byte, glow scale).
    pub quads: Vec<[u32; 2]>,
    /// Whether ambient occlusion was baked into the quads.
    pub ao: bool,
}

/// Cross-thread remote interface for off-thread chunk and coarse-brick greedy/AO meshing in
/// browser builds (`cav-app/src/platform/web.rs`).
pub trait Remote {
    /// Queues a mesh request on the worker pool and returns its ticket. Never waits.
    fn send(&self, request: Vec<u8>) -> u64;
    /// Pumps the worker pool once before draining ready tickets.
    fn flush(&self) {}
    /// Polls `ticket` non-blockingly, consuming its reply once available.
    fn take(&self, ticket: u64) -> Option<Vec<u8>>;
    /// Consumes an already-pumped reply for `ticket` without driving another pool pump.
    fn take_ready(&self, ticket: u64) -> Option<Vec<u8>> {
        self.take(ticket)
    }
    /// Cancels an in-flight or queued ticket when the chunk is superseded or dropped.
    fn cancel(&self, _ticket: u64) {}
    /// Number of parallel worker slots backing this remote.
    fn workers(&self) -> usize {
        2
    }
}

thread_local! {
    static REMOTE: RefCell<Option<Rc<dyn Remote>>> = const { RefCell::new(None) };
    static WORKER_SCRATCH: RefCell<(super::Mesh, Vec<u8>)> = RefCell::new((super::Mesh::default(), Vec::new()));
}

/// Installs the browser remote runner for off-thread voxel chunk/brick meshing.
pub fn install(remote: Rc<dyn Remote>) {
    REMOTE.with_borrow_mut(|slot| *slot = Some(remote));
}

/// Returns the currently installed mesh remote runner, if any.
#[must_use]
pub fn remote() -> Option<Rc<dyn Remote>> {
    REMOTE.with_borrow(Clone::clone)
}

#[cfg(test)]
pub(crate) fn clear_remote() {
    REMOTE.with_borrow_mut(|slot| *slot = None);
}

/// Encodes a chunk or coarse-brick meshing request with compact 1-voxel boundary skirts.
#[must_use]
pub fn encode_request(
    cells: &ChunkCells,
    skirts: &[NeighbourSkirt; 6],
    ao: bool,
    use_cell_ref: bool,
    sway_kinds: &[SwayKind],
) -> Vec<u8> {
    let est = 64 + cells.palette.len() + cells.leaves.len() * 7 + sway_kinds.len() + 6 * 130;
    let mut w = Writer(Vec::with_capacity(est));
    w.byte(KIND_MESH_CHUNK);
    w.byte(u8::from(ao));
    w.byte(u8::from(use_cell_ref));
    let sway_len = sway_kinds.len().min(MAX_MATERIALS);
    w.u16(sway_len as u16);
    for &sk in &sway_kinds[..sway_len] {
        w.byte(sk.as_u8());
    }
    w.cells(cells);
    for skirt in skirts {
        w.skirt(skirt);
    }
    w.0
}

/// Runs a meshing request on a worker and returns packed quads (`8` bytes/quad) or a refusal.
#[must_use]
pub fn serve(request: &[u8]) -> Vec<u8> {
    match decode_and_serve(request) {
        Ok(packed) => encode_ok(&packed),
        Err(why) => encode_refused(&why),
    }
}

fn decode_and_serve(request: &[u8]) -> Result<PackedChunkMesh, String> {
    if request.len() > MAX_WIRE_BYTES {
        return Err(format!("mesh wire request exceeds {MAX_WIRE_BYTES} bytes"));
    }
    let mut r = Reader { bytes: request, at: 0 };
    let kind = r.byte()?;
    if kind != KIND_MESH_CHUNK {
        return Err(format!("unexpected mesh wire request kind {kind}"));
    }
    let ao = match r.byte()? {
        0 => false,
        1 => true,
        other => return Err(format!("invalid ao flag {other}")),
    };
    let use_cell_ref = match r.byte()? {
        0 => false,
        1 => true,
        other => return Err(format!("invalid use_cell_ref flag {other}")),
    };
    let sway_len = usize::from(r.u16()?);
    if sway_len > MAX_MATERIALS {
        return Err(format!("sway_kinds length {sway_len} exceeds {MAX_MATERIALS}"));
    }
    let mut sway_kinds = Vec::with_capacity(sway_len);
    for &b in r.take(sway_len)? {
        let kind = match b {
            0 => SwayKind::None,
            1 => SwayKind::Foliage,
            2 => SwayKind::Grass,
            3 => SwayKind::ClothSail,
            4 => SwayKind::RopeCable,
            5 => SwayKind::RopeHanging,
            other => return Err(format!("invalid sway kind {other}")),
        };
        sway_kinds.push(kind);
    }
    let cells = r.cells()?;
    let mut skirts = [NeighbourSkirt::Empty; 6];
    for skirt in &mut skirts {
        *skirt = r.skirt()?;
    }
    if r.at != request.len() {
        return Err("mesh wire request has trailing bytes".to_owned());
    }
    let (quads, out_ao) = WORKER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let (mesh, sway_bytes) = &mut *scratch;
        mesh_chunk_for_world_with_skirts(&cells, &skirts, ao, use_cell_ref, &sway_kinds, mesh, sway_bytes);
        (pack_quads_with_sway(mesh, sway_bytes), mesh.ao)
    });
    Ok(PackedChunkMesh { quads, ao: out_ao })
}

fn encode_ok(packed: &PackedChunkMesh) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(7 + packed.quads.len() * 8));
    w.byte(KIND_MESH_CHUNK);
    w.byte(MESH_OK);
    w.byte(u8::from(packed.ao));
    w.u32(u32::try_from(packed.quads.len()).unwrap_or(u32::MAX));
    for &[w0, w1] in &packed.quads {
        w.u32(w0);
        w.u32(w1);
    }
    w.0
}

fn encode_refused(why: &str) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(6 + why.len()));
    w.byte(KIND_MESH_CHUNK);
    w.byte(MESH_REFUSED);
    w.str_bytes(why.as_bytes());
    w.0
}

/// Decodes a worker reply returned by [`serve`].
///
/// # Errors
/// Returns `Err` if `bytes` is truncated, malformed, exceeds bounds, contains invalid packed quad
/// coordinates, or has trailing bytes.
pub fn decode_answer(bytes: &[u8]) -> Result<Result<PackedChunkMesh, String>, String> {
    if bytes.len() > MAX_WIRE_BYTES {
        return Err(format!("mesh wire answer exceeds {MAX_WIRE_BYTES} bytes"));
    }
    let mut r = Reader { bytes, at: 0 };
    let kind = r.byte()?;
    if kind != KIND_MESH_CHUNK {
        return Err(format!("unexpected mesh wire answer kind {kind}"));
    }
    let out = match r.byte()? {
        MESH_OK => {
            let ao = match r.byte()? {
                0 => false,
                1 => true,
                other => return Err(format!("invalid answer ao flag {other}")),
            };
            let quad_count = r.u32()? as usize;
            if quad_count > MAX_CHUNK_QUADS {
                return Err(format!("quad count {quad_count} exceeds {MAX_CHUNK_QUADS}"));
            }
            let need = quad_count.checked_mul(8).ok_or_else(|| "quad byte length overflow".to_owned())?;
            if bytes.len().saturating_sub(r.at) != need {
                return Err("mesh wire quad payload length mismatch".to_owned());
            }
            let mut quads = Vec::with_capacity(quad_count);
            for _ in 0..quad_count {
                let w0 = r.u32()?;
                let w1 = r.u32()?;
                validate_packed_quad(w0)?;
                quads.push([w0, w1]);
            }
            Ok(PackedChunkMesh { quads, ao })
        }
        MESH_REFUSED => Err(r.utf8()?),
        other => return Err(format!("unexpected mesh wire status {other}")),
    };
    if r.at != bytes.len() {
        return Err("mesh wire answer has trailing bytes".to_owned());
    }
    Ok(out)
}

#[inline]
fn validate_packed_quad(w0: u32) -> Result<(), String> {
    let plane = w0 & 63;
    let a = (w0 >> 6) & 31;
    let b = (w0 >> 11) & 31;
    let width = ((w0 >> 16) & 31) + 1;
    let height = ((w0 >> 21) & 31) + 1;
    let face = (w0 >> 26) & 7;
    if plane > 32 || a + width > 32 || b + height > 32 || face >= 6 {
        return Err(format!("invalid packed quad word0 {w0:#x}"));
    }
    Ok(())
}

struct Writer(Vec<u8>);

impl Writer {
    fn byte(&mut self, v: u8) {
        self.0.push(v);
    }

    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn i64(&mut self, v: i64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn key(&mut self, key: ChunkKey) {
        for c in key.to_array() {
            self.i64(c);
        }
    }

    fn str_bytes(&mut self, bytes: &[u8]) {
        self.u32(u32::try_from(bytes.len()).unwrap_or(u32::MAX));
        self.0.extend_from_slice(bytes);
    }

    fn cells(&mut self, cells: &ChunkCells) {
        self.key(cells.key);
        self.u16(u16::try_from(cells.palette.len()).unwrap_or(u16::MAX));
        self.0.extend_from_slice(&cells.palette);
        self.u32(u32::try_from(cells.leaves.len()).unwrap_or(u32::MAX));
        for leaf in &cells.leaves {
            self.u32(leaf.key);
            self.byte(leaf.level);
            self.byte(leaf.count);
            self.byte(leaf.material);
        }
    }

    fn skirt(&mut self, skirt: &NeighbourSkirt) {
        match skirt {
            NeighbourSkirt::Empty => self.byte(SKIRT_EMPTY),
            NeighbourSkirt::Solid { rigid: true } => self.byte(SKIRT_SOLID_RIGID),
            NeighbourSkirt::Solid { rigid: false } => self.byte(SKIRT_SOLID_SWAY),
            NeighbourSkirt::Mask { total, rigid: None } => {
                self.byte(SKIRT_MASK);
                for &row in total {
                    self.u32(row);
                }
            }
            NeighbourSkirt::Mask { total, rigid: Some(rigid) } => {
                self.byte(SKIRT_MASK_WITH_RIGID);
                for &row in total {
                    self.u32(row);
                }
                for &row in rigid {
                    self.u32(row);
                }
            }
        }
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).ok_or_else(|| "mesh wire overflow".to_owned())?;
        let slice = self.bytes.get(self.at..end).ok_or_else(|| "mesh wire truncated".to_owned())?;
        self.at = end;
        Ok(slice)
    }

    fn byte(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().expect("2 bytes")))
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }

    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }

    fn key(&mut self) -> Result<ChunkKey, String> {
        Ok(ChunkKey::new(self.i64()?, self.i64()?, self.i64()?))
    }

    fn utf8(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes).map(str::to_owned).map_err(|_| "invalid UTF-8 on mesh wire".to_owned())
    }

    fn cells(&mut self) -> Result<ChunkCells, String> {
        let key = self.key()?;
        let pal_len = usize::from(self.u16()?);
        if pal_len > MAX_MATERIALS {
            return Err(format!("palette length {pal_len} exceeds {MAX_MATERIALS}"));
        }
        let palette = self.take(pal_len)?.to_vec();
        if let Some(&bad) = palette.iter().find(|&&m| usize::from(m) >= MAX_MATERIALS) {
            return Err(format!("chunk palette material {bad} >= {MAX_MATERIALS}"));
        }
        let leaf_count = self.u32()? as usize;
        if leaf_count > CHUNK_CELLS {
            return Err(format!("leaf count {leaf_count} exceeds {CHUNK_CELLS}"));
        }
        let need = leaf_count.checked_mul(7).ok_or_else(|| "leaf byte length overflow".to_owned())?;
        if self.bytes.len().saturating_sub(self.at) < need {
            return Err("chunk leaves truncated".to_owned());
        }
        let mut leaves = Vec::with_capacity(leaf_count);
        for _ in 0..leaf_count {
            let lkey = self.u32()?;
            let level = self.byte()?;
            let count = self.byte()?;
            let material = self.byte()?;
            if level > 5 {
                return Err(format!("chunk leaf level {level} exceeds 5"));
            }
            let [cx, cy, cz] = morton::decode(lkey);
            let side = 1u32 << level;
            if cx >= CHUNK_SIDE
                || cy >= CHUNK_SIDE
                || cz >= CHUNK_SIDE
                || cx + side > CHUNK_SIDE
                || cy + side > CHUNK_SIDE
                || cz + side > CHUNK_SIDE
            {
                return Err(format!(
                    "chunk leaf [{cx}, {cy}, {cz}] level {level} exceeds chunk side {CHUNK_SIDE}"
                ));
            }
            if usize::from(material) >= pal_len {
                return Err(format!("chunk leaf material {material} out of palette {pal_len}"));
            }
            leaves.push(Leaf { key: lkey, level, count, material });
        }
        Ok(ChunkCells { key, leaves, palette })
    }

    fn rows(&mut self) -> Result<[u32; 32], String> {
        if self.bytes.len().saturating_sub(self.at) < 128 {
            return Err("skirt mask truncated".to_owned());
        }
        let mut out = [0u32; 32];
        for slot in &mut out {
            *slot = self.u32()?;
        }
        Ok(out)
    }

    fn skirt(&mut self) -> Result<NeighbourSkirt, String> {
        match self.byte()? {
            SKIRT_EMPTY => Ok(NeighbourSkirt::Empty),
            SKIRT_SOLID_RIGID => Ok(NeighbourSkirt::Solid { rigid: true }),
            SKIRT_SOLID_SWAY => Ok(NeighbourSkirt::Solid { rigid: false }),
            SKIRT_MASK => Ok(NeighbourSkirt::Mask { total: self.rows()?, rigid: None }),
            SKIRT_MASK_WITH_RIGID => {
                let total = self.rows()?;
                let rigid = self.rows()?;
                if total.iter().zip(rigid.iter()).any(|(&t, &r)| (r & !t) != 0) {
                    return Err("skirt rigid mask sets non-occupied bits".to_owned());
                }
                Ok(NeighbourSkirt::Mask { total, rigid: Some(rigid) })
            }
            other => Err(format!("invalid neighbour skirt tag {other}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::{AROUND, mesh_chunk_for_world, pack_quads_with_sway, sway_kinds_from_rules};

    #[test]
    fn mesh_wire_codec_and_skirts_are_bit_identical_and_reject_hostile_bytes() {
        let mut stone = cav_sim::MaterialSpec::plain("stone", 2400.0, "#888888");
        stone.glow = None;
        let mut foliage = cav_sim::MaterialSpec::plain("foliage", 600.0, "#44aa44");
        foliage.sway = Some(cav_sim::materials::SwayRuleSpec::oak_foliage());
        let mut lamp = cav_sim::MaterialSpec::plain("lamp", 1800.0, "#ffb84d");
        lamp.glow = Some(cav_sim::GlowSpec {
            colour: "#ffb84d".into(),
            radiance: 18.0,
            mode: cav_sim::GlowMode::Surface,
        });

        let world_spec = cav_sim::world::WorldSpec {
            pitch: 0.5,
            supersample: 1,
            origin: [0.0; 3],
            hills_frame: [0.0; 2],
            materials: vec![stone, foliage, lamp],
            pieces: vec![
                cav_sim::world::PieceSpec {
                    label: "ground".into(),
                    material: 0,
                    kind: cav_sim::world::PieceKind::Terrain {
                        lo: [-32.0, -32.0],
                        hi: [32.0, 32.0],
                        bottom: -4.0,
                        level: 0.5,
                        relief: 1.5,
                        wavelength: 10.0,
                        seed: 13,
                    },
                },
                cav_sim::world::PieceSpec {
                    label: "foliage".into(),
                    material: 1,
                    kind: cav_sim::world::PieceKind::Box { centre: [0.0, 0.0, 2.0], size: [8.0, 8.0, 4.0] },
                },
                cav_sim::world::PieceSpec {
                    label: "lamp".into(),
                    material: 2,
                    kind: cav_sim::world::PieceKind::Box { centre: [2.0, 2.0, 1.5], size: [1.5, 1.5, 1.5] },
                },
            ],
            stream: Default::default(),
            read: Default::default(),
            lod: Default::default(),
            base: Default::default(),
            recipe: None,
            prefabs: Default::default(),
            instances: Vec::new(),
        };
        let sim_world = cav_sim::world::World::new(&world_spec);
        let sway_kinds = sway_kinds_from_rules(&cav_sim::materials::sway_rules(&world_spec.materials));
        let key = ChunkKey::new(0, 0, 0);
        let cells = ChunkCells::of(&sim_world.chunk(key).unwrap().expect("center chunk"));

        let nbs: [Option<ChunkCells>; 6] = std::array::from_fn(|face| {
            let d = AROUND[face];
            let nb_key =
                ChunkKey::new(key.x + i64::from(d[0]), key.y + i64::from(d[1]), key.z + i64::from(d[2]));
            sim_world.chunk(nb_key).unwrap().map(|c| ChunkCells::of(&c))
        });
        let nb_refs: [Option<&ChunkCells>; 6] = nbs.each_ref().map(|o| o.as_ref());

        for (ao, use_cell_ref) in [(true, false), (false, false), (false, true)] {
            let (direct_mesh, direct_sway) =
                mesh_chunk_for_world(&cells, nb_refs, ao, use_cell_ref, &sway_kinds);
            let direct_packed = pack_quads_with_sway(&direct_mesh, &direct_sway);

            let need_rigid = !use_cell_ref && palette_has_sway(&cells.palette, &sway_kinds);
            let skirts = std::array::from_fn(|face| {
                NeighbourSkirt::from_cells(nb_refs[face], face, &sway_kinds, need_rigid)
            });
            let req = encode_request(&cells, &skirts, ao, use_cell_ref, &sway_kinds);
            let ans = serve(&req);
            let decoded = decode_answer(&ans).unwrap().unwrap();
            assert_eq!(decoded.ao, direct_mesh.ao, "ao={ao} use_cell_ref={use_cell_ref}");
            assert_eq!(decoded.quads, direct_packed, "packed quads bit-identity mismatch");
        }

        // Verify compact skirts shrink neighbour wire overhead vs full ChunkCells.
        let full_nb_bytes: usize =
            nbs.iter().flatten().map(|c| 30 + c.palette.len() + c.leaves.len() * 7).sum();
        let mut skirt_only = Writer(Vec::new());
        for (face, &nb) in nb_refs.iter().enumerate() {
            skirt_only.skirt(&NeighbourSkirt::from_cells(nb, face, &sway_kinds, true));
        }
        assert!(
            skirt_only.0.len() <= 6 * 257 && skirt_only.0.len() * 4 < full_nb_bytes,
            "skirt bytes={} vs full={}",
            skirt_only.0.len(),
            full_nb_bytes
        );

        // Hostile / malformed input rejection without panic or oversized allocation.
        assert!(decode_answer(&[]).is_err());
        assert!(decode_answer(&[KIND_MESH_CHUNK, MESH_OK, 0]).is_err());
        assert!(decode_answer(&[KIND_MESH_CHUNK, MESH_OK, 2, 0, 0, 0, 0]).is_err());
        let mut huge_quads = vec![KIND_MESH_CHUNK, MESH_OK, 1];
        huge_quads.extend_from_slice(&(MAX_CHUNK_QUADS as u32 + 1).to_le_bytes());
        assert!(decode_answer(&huge_quads).is_err());

        // Invalid packed quad word0 (`face = 6`) must be rejected.
        let bad_w0 = 6u32 << 26;
        let mut bad_quad = vec![KIND_MESH_CHUNK, MESH_OK, 1];
        bad_quad.extend_from_slice(&1u32.to_le_bytes());
        bad_quad.extend_from_slice(&bad_w0.to_le_bytes());
        bad_quad.extend_from_slice(&0u32.to_le_bytes());
        assert!(decode_answer(&bad_quad).is_err());

        // Trailing bytes and bad flags in request return MESH_REFUSED cleanly.
        let skirts = [NeighbourSkirt::Empty; 6];
        let mut bad_req = encode_request(&cells, &skirts, true, false, &sway_kinds);
        bad_req.push(0xAA);
        assert!(decode_answer(&serve(&bad_req)).unwrap().is_err());
        let mut bad_ao = encode_request(&cells, &skirts, true, false, &sway_kinds);
        bad_ao[1] = 7;
        assert!(decode_answer(&serve(&bad_ao)).unwrap().is_err());

        // Out-of-bounds Morton leaf coordinates, invalid palette id, and rigid bits outside total
        // occupancy must all be rejected cleanly without panic.
        let oob_cells = ChunkCells {
            key: ChunkKey::new(0, 0, 0),
            leaves: vec![Leaf { key: morton::encode([32, 0, 0]), level: 0, count: 1, material: 0 }],
            palette: vec![0],
        };
        assert!(
            decode_answer(&serve(&encode_request(&oob_cells, &skirts, true, false, &sway_kinds)))
                .unwrap()
                .is_err()
        );

        let straddle_cells = ChunkCells {
            key: ChunkKey::new(0, 0, 0),
            leaves: vec![Leaf { key: morton::encode([31, 0, 0]), level: 1, count: 1, material: 0 }],
            palette: vec![0],
        };
        assert!(
            decode_answer(&serve(&encode_request(&straddle_cells, &skirts, true, false, &sway_kinds)))
                .unwrap()
                .is_err()
        );

        let bad_pal_cells = ChunkCells {
            key: ChunkKey::new(0, 0, 0),
            leaves: vec![Leaf { key: 0, level: 0, count: 1, material: 0 }],
            palette: vec![MAX_MATERIALS as u8],
        };
        assert!(
            decode_answer(&serve(&encode_request(&bad_pal_cells, &skirts, true, false, &sway_kinds)))
                .unwrap()
                .is_err()
        );

        let solid_sway_skirt = NeighbourSkirt::Solid { rigid: false };
        let mut sw = Writer(Vec::new());
        sw.skirt(&solid_sway_skirt);
        assert_eq!(sw.0, [SKIRT_SOLID_SWAY]);
        assert_eq!(Reader { bytes: &sw.0, at: 0 }.skirt().unwrap(), solid_sway_skirt);

        let mut bad_rigid_skirt = Writer(Vec::new());
        bad_rigid_skirt.skirt(&NeighbourSkirt::Mask { total: [0; 32], rigid: Some([1; 32]) });
        assert!(Reader { bytes: &bad_rigid_skirt.0, at: 0 }.skirt().is_err());
    }
}
