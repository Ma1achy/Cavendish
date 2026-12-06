//! Per-cell canonical edit deltas for a world's chunks (S25, TASK-S24-07, row K6).
//!
//! When only a handful of finest cells in a `32³` chunk have been dug, placed or repainted relative
//! to what the world's [`crate::recipe::Recipe`] generates, storing the whole chunk — even packed
//! ([`super::packed`]) or deflated (`cav-engine::sealed`) — pays for the terrain's untouched
//! surface. This module encodes **only** the Morton cells whose `(count, world_material)` differs
//! from the generated chunk's, under version byte [`CELL_DELTA_VERSION`] (`3`), using the same
//! three-mode column machinery as [`super::packed`]:
//!
//! ```text
//! delta:  version u8 (3) · key 3×zigzag varint · supersample u8 · palette_len u8 · palette ·
//!         edit_count varint · gaps · states · [materials] · [partials]
//! ```
//!
//! - `gaps`: `m_0`, then `m_i - m_{i-1} - 1` (`0 ..= 32 767`), so Morton keys `m_i` are strictly
//!   increasing inside `0 .. 32 768` by construction.
//! - `states`: `0` for an edited cell cleared to air (`count = 0`), `1` for a full cell
//!   (`count = k³`), `2` for a partly filled cell (`1 <= count < k³`, allowed only when `k >= 2`).
//! - `materials`: for each cell with `state != 0`, its index in `palette` (`0 .. palette_len`).
//! - `partials`: for each cell with `state == 2`, `count - 1` (`0 ..= k³ - 2`).
//!
//! **Canonicality.** Both [`canonical_cells`] (merging aligned `2×2×2` octants of identical
//! `(count, world_material)` bottom-up in Morton order and sorting `palette`) and
//! [`encode_cell_delta`] depend solely on the net `32³` finest-cell state. Applying edits in any
//! order, overwriting a cell twice, or editing a cell and reverting it back to what the recipe
//! makes yields the exact same canonical `Option<ChunkCells>` and bytes (`Ok(None)` when zero cells
//! differ from `base`).
//!
//! **Checked before reserving.** Every count (`edit_count <= CHUNK_CELLS`, `palette_len`, column
//! slice lengths and run counts) is checked against its cap and against the bytes present before
//! reserving memory, and [`decode_cell_delta`] refuses any record that lists an unchanged cell or
//! an unused palette entry.
//!
//! Units and frames: cell indices are integers in the chunk's Morton order (`0 .. 32 768`); chunk
//! keys are [`ChunkKey`] coordinates on [`super::world::WorldGrid`].

use super::packed::{CELL_DELTA_VERSION, Cursor, MAX_PACKED_BYTES, put_column, put_varint, unzigzag, zigzag};
use super::tree::Leaf;
use super::world::{CHUNK_CELLS, CHUNK_DEPTH, ChunkCells, ChunkKey, MAX_MATERIALS};
use super::{MAX_SUPERSAMPLE, VoxelError, morton};

const STATE_AIR: u32 = 0;
const STATE_FULL: u32 = 1;
const STATE_PARTIAL: u32 = 2;

/// Morton-indexed `(counts, world_materials)` arrays of one `32³` chunk (`32 768` finest cells).
pub type ExpandedChunk = (Box<[u8; CHUNK_CELLS]>, Box<[u8; CHUNK_CELLS]>);

/// Expands `cells` (`None` for an empty chunk) into Morton-indexed `(counts, world_materials)`
/// arrays of length [`CHUNK_CELLS`] (`32 768`), checking leaf alignment, ordering, counts and
/// palette bounds. Empty cells (`count == 0`) always carry `material == 0`.
///
/// # Errors
/// When `supersample` is outside `1 ..= MAX_SUPERSAMPLE` or `cells` violates chunk invariants.
pub fn expand_morton(
    key: ChunkKey,
    supersample: u8,
    cells: Option<&ChunkCells>,
) -> Result<ExpandedChunk, VoxelError> {
    let bad = |what: String| VoxelError(format!("chunk {:?}: {what}", key.to_array()));
    if !(1..=MAX_SUPERSAMPLE).contains(&supersample) {
        return Err(bad(format!("supersample {supersample} is not from 1 to {MAX_SUPERSAMPLE}")));
    }
    let mut counts = Box::new([0u8; CHUNK_CELLS]);
    let mut materials = Box::new([0u8; CHUNK_CELLS]);
    let Some(cells) = cells else {
        return Ok((counts, materials));
    };
    if cells.key != key {
        return Err(bad(format!(
            "ChunkCells carries key {:?}, expected {:?}",
            cells.key.to_array(),
            key.to_array()
        )));
    }
    if cells.palette.len() > MAX_MATERIALS
        || cells.palette.windows(2).any(|w| w[0] >= w[1])
        || cells.palette.iter().any(|&m| usize::from(m) >= MAX_MATERIALS)
    {
        return Err(bad("the palette is not ascending world materials".into()));
    }
    if cells.leaves.is_empty() != cells.palette.is_empty() {
        return Err(bad("a palette with no leaves, or leaves with no palette".into()));
    }
    let full = u32::from(supersample).pow(3);
    let mut end = 0u64;
    for leaf in &cells.leaves {
        let span = u64::from(morton::span(leaf.level.min(CHUNK_DEPTH)));
        let at = u64::from(leaf.key);
        if leaf.level > CHUNK_DEPTH || !at.is_multiple_of(span) || at < end || at + span > CHUNK_CELLS as u64
        {
            return Err(bad(format!(
                "a leaf at {at}, level {}, is out of order, unaligned or outside",
                leaf.level
            )));
        }
        if leaf.count == 0 || u32::from(leaf.count) > full {
            return Err(bad(format!("a count of {} is not from 1 to {full}", leaf.count)));
        }
        let Some(&world_mat) = cells.palette.get(usize::from(leaf.material)) else {
            return Err(bad(format!(
                "a leaf names palette entry {} of {}",
                leaf.material,
                cells.palette.len()
            )));
        };
        let (lo, hi) = (at as usize, (at + span) as usize);
        counts[lo..hi].fill(leaf.count);
        materials[lo..hi].fill(world_mat);
        end = at + span;
    }
    Ok((counts, materials))
}

/// Builds the unique canonical [`ChunkCells`] (`None` when every cell has `count == 0`) from
/// Morton-indexed `counts` and `world_materials`: eight sibling octants of identical non-zero
/// `(count, world_material)` merge bottom-up into one parent leaf up to [`CHUNK_DEPTH`], and the
/// palette holds the ascending world materials present.
///
/// # Errors
/// When `supersample` is outside `1 ..= MAX_SUPERSAMPLE`, a non-zero count passes `supersample³`,
/// or a non-empty cell's world material is at or above [`MAX_MATERIALS`].
pub fn canonical_cells(
    key: ChunkKey,
    supersample: u8,
    counts: &[u8; CHUNK_CELLS],
    world_materials: &[u8; CHUNK_CELLS],
) -> Result<Option<ChunkCells>, VoxelError> {
    let bad = |what: String| VoxelError(format!("chunk {:?}: {what}", key.to_array()));
    if !(1..=MAX_SUPERSAMPLE).contains(&supersample) {
        return Err(bad(format!("supersample {supersample} is not from 1 to {MAX_SUPERSAMPLE}")));
    }
    let full = u32::from(supersample).pow(3);
    let mut leaves: Vec<Leaf> = Vec::new();
    for m in 0..CHUNK_CELLS {
        let count = counts[m];
        if count == 0 {
            continue;
        }
        if u32::from(count) > full {
            return Err(bad(format!("cell {m} count {count} exceeds {full}")));
        }
        let mat = world_materials[m];
        if usize::from(mat) >= MAX_MATERIALS {
            return Err(bad(format!("cell {m} material {mat} is past {MAX_MATERIALS}")));
        }
        leaves.push(Leaf { key: m as u32, level: 0, count, material: mat });
        while leaves.len() >= 8 {
            let start = leaves.len() - 8;
            let first = leaves[start];
            let next_level = first.level + 1;
            let parent_span = morton::span(next_level);
            if next_level <= CHUNK_DEPTH
                && first.key.is_multiple_of(parent_span)
                && leaves[start..].iter().enumerate().all(|(octant, l)| {
                    l.level == first.level
                        && l.count == first.count
                        && l.material == first.material
                        && l.key == first.key + octant as u32 * morton::span(first.level)
                })
            {
                leaves.truncate(start);
                leaves.push(Leaf {
                    key: first.key,
                    level: next_level,
                    count: first.count,
                    material: first.material,
                });
            } else {
                break;
            }
        }
    }
    if leaves.is_empty() {
        return Ok(None);
    }
    let mut palette: Vec<u8> = leaves.iter().map(|l| l.material).collect();
    palette.sort_unstable();
    palette.dedup();
    for leaf in &mut leaves {
        leaf.material = palette.binary_search(&leaf.material).unwrap_or(0) as u8;
    }
    Ok(Some(ChunkCells { key, leaves, palette }))
}

/// Re-canonicalises `cells` (expanding and merging bottom-up so unmerged sibling leaves or unused
/// palette entries collapse to the one canonical [`ChunkCells`] representation).
///
/// # Errors
/// As [`expand_morton`].
pub fn canonicalise(
    key: ChunkKey,
    supersample: u8,
    cells: Option<&ChunkCells>,
) -> Result<Option<ChunkCells>, VoxelError> {
    let (counts, materials) = expand_morton(key, supersample, cells)?;
    canonical_cells(key, supersample, &counts, &materials)
}

/// Encodes the per-cell sparse delta from `base` (what the recipe generated for `key`) to `edited`.
/// Returns `Ok(None)` when `edited` has the exact same `32³` cells as `base`.
///
/// # Errors
/// When `supersample` is out of range or `base` / `edited` fails [`expand_morton`].
pub fn encode_cell_delta(
    key: ChunkKey,
    supersample: u8,
    base: Option<&ChunkCells>,
    edited: Option<&ChunkCells>,
) -> Result<Option<Vec<u8>>, VoxelError> {
    let (base_counts, base_mats) = expand_morton(key, supersample, base)?;
    let (edit_counts, edit_mats) = expand_morton(key, supersample, edited)?;
    let full = u32::from(supersample).pow(3) as u8;

    let mut changed: Vec<u32> = Vec::new();
    for m in 0..CHUNK_CELLS {
        if edit_counts[m] != base_counts[m] || (edit_counts[m] > 0 && edit_mats[m] != base_mats[m]) {
            changed.push(m as u32);
        }
    }
    if changed.is_empty() {
        return Ok(None);
    }

    let mut palette: Vec<u8> = changed
        .iter()
        .filter_map(|&m| {
            let idx = m as usize;
            (edit_counts[idx] > 0).then_some(edit_mats[idx])
        })
        .collect();
    palette.sort_unstable();
    palette.dedup();

    let mut gaps = Vec::with_capacity(changed.len());
    let mut states = Vec::with_capacity(changed.len());
    let mut materials = Vec::new();
    let mut partials = Vec::new();

    let mut next_morton = 0u32;
    for &m in &changed {
        gaps.push(m - next_morton);
        next_morton = m + 1;
        let idx = m as usize;
        let c = edit_counts[idx];
        if c == 0 {
            states.push(STATE_AIR);
        } else {
            let pal_idx = palette.binary_search(&edit_mats[idx]).unwrap_or(0) as u32;
            materials.push(pal_idx);
            if c == full {
                states.push(STATE_FULL);
            } else {
                states.push(STATE_PARTIAL);
                partials.push(u32::from(c - 1));
            }
        }
    }

    let max_state = if full >= 2 { STATE_PARTIAL } else { STATE_FULL };
    let mut out = Vec::with_capacity(32 + palette.len() + changed.len() * 2);
    out.push(CELL_DELTA_VERSION);
    for c in key.to_array() {
        put_varint(&mut out, zigzag(c));
    }
    out.push(supersample);
    out.push(palette.len() as u8);
    out.extend(&palette);
    put_varint(&mut out, changed.len() as u64);
    put_column(&mut out, &gaps, CHUNK_CELLS as u32 - 1);
    put_column(&mut out, &states, max_state);
    put_column(&mut out, &materials, (palette.len() as u32).saturating_sub(1));
    put_column(&mut out, &partials, u32::from(full).saturating_sub(2));
    Ok(Some(out))
}

/// Applies a per-cell sparse delta record (`bytes`, starting with [`CELL_DELTA_VERSION`]) to `base`
/// on chunk `key` at `supersample`, returning the resulting canonical [`ChunkCells`] (`None` if the
/// edit cleared the chunk to empty air).
///
/// Every count, column length, Morton index and canonical invariant is checked before reserving
/// output memory.
///
/// # Errors
/// When the version, key, supersample, palette, counts, column bounds or trailing bytes are invalid,
/// or when a listed cell does not actually differ from `base` (refusing non-canonical deltas).
pub fn decode_cell_delta(
    bytes: &[u8],
    supersample: u8,
    key: ChunkKey,
    base: Option<&ChunkCells>,
) -> Result<Option<ChunkCells>, VoxelError> {
    let bad = |what: &str| VoxelError(format!("chunk {:?} delta: {what}", key.to_array()));
    if bytes.len() > MAX_PACKED_BYTES {
        return Err(bad(&format!("{} bytes exceeds the delta record cap {MAX_PACKED_BYTES}", bytes.len())));
    }
    if !(1..=MAX_SUPERSAMPLE).contains(&supersample) {
        return Err(bad(&format!("supersample {supersample} is not from 1 to {MAX_SUPERSAMPLE}")));
    }
    let full = u32::from(supersample).pow(3);
    let max_state = if full >= 2 { STATE_PARTIAL } else { STATE_FULL };

    let mut cur = Cursor { bytes };
    let (palette, gaps, states, materials, partials) = (|| -> Result<_, String> {
        let version = cur.byte()?;
        if version != CELL_DELTA_VERSION {
            return Err(format!("delta version {version} is not {CELL_DELTA_VERSION}"));
        }
        let mut ints = [0i64; 3];
        for c in &mut ints {
            *c = unzigzag(cur.varint(10)?);
        }
        if ints != key.to_array() {
            return Err(format!("the record is of chunk {ints:?}"));
        }
        let k = cur.byte()?;
        if k != supersample {
            return Err(format!("sampled {k} times a side, not the world's {supersample}"));
        }
        let palette_len = usize::from(cur.byte()?);
        let palette = cur.take(palette_len)?.to_vec();
        if palette.windows(2).any(|w| w[0] >= w[1])
            || palette.iter().any(|&m| usize::from(m) >= MAX_MATERIALS)
        {
            return Err("the palette is not ascending world materials".into());
        }
        let count = cur.varint32()? as usize;
        if count == 0 || count > CHUNK_CELLS {
            return Err(format!("edit count {count} must be from 1 to {CHUNK_CELLS}"));
        }
        let gaps = cur.column(count, CHUNK_CELLS as u32 - 1, "gaps")?;
        let states = cur.column(count, max_state, "states")?;
        let n_solid = states.iter().filter(|&&s| s != STATE_AIR).count();
        let n_partial = states.iter().filter(|&&s| s == STATE_PARTIAL).count();
        if n_solid == 0 && !palette.is_empty() {
            return Err("a palette with no non-empty edited cells".into());
        }
        if n_solid > 0 && palette.is_empty() {
            return Err("non-empty edited cells with an empty palette".into());
        }
        let materials = cur.column(n_solid, palette_len.saturating_sub(1) as u32, "materials")?;
        let partials = cur.column(n_partial, full.saturating_sub(2), "partials")?;
        if !cur.bytes.is_empty() {
            return Err(format!("{} byte(s) left after the last column", cur.bytes.len()));
        }
        Ok((palette, gaps, states, materials, partials))
    })()
    .map_err(|why| bad(&why))?;

    let (mut counts, mut world_mats) = expand_morton(key, supersample, base)?;
    let mut used_palette = vec![false; palette.len()];
    let mut mat_iter = materials.iter();
    let mut part_iter = partials.iter();
    let mut next_morton = 0u64;

    for i in 0..gaps.len() {
        let m = next_morton + u64::from(gaps[i]);
        if m >= CHUNK_CELLS as u64 {
            return Err(bad(&format!("edited cell Morton index {m} lies outside 0..{CHUNK_CELLS}")));
        }
        next_morton = m + 1;
        let idx = m as usize;
        let (new_count, new_mat) = match states[i] {
            STATE_AIR => (0u8, 0u8),
            STATE_FULL => {
                let pal_i = *mat_iter.next().unwrap_or(&0) as usize;
                used_palette[pal_i] = true;
                (full as u8, palette[pal_i])
            }
            _ => {
                let pal_i = *mat_iter.next().unwrap_or(&0) as usize;
                used_palette[pal_i] = true;
                let c = (*part_iter.next().unwrap_or(&0) + 1) as u8;
                (c, palette[pal_i])
            }
        };
        if counts[idx] == new_count && (new_count == 0 || world_mats[idx] == new_mat) {
            return Err(bad(&format!("cell {m} equals the base chunk (non-canonical no-op edit)")));
        }
        counts[idx] = new_count;
        world_mats[idx] = new_mat;
    }

    if used_palette.iter().any(|&used| !used) {
        return Err(bad("the palette lists an unused material (non-canonical)"));
    }

    canonical_cells(key, supersample, &counts, &world_mats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vec3;
    use crate::recipe::Generator;
    use crate::voxel::world::WorldGrid;

    #[test]
    fn canonical_cells_and_per_cell_deltas_round_trip_and_elide_reverts() {
        use crate::recipe::{Expr, Layer, Recipe};
        let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 2 };
        let recipe = Recipe {
            seed: 0x1234,
            layers: vec![Layer::HeightField {
                material: 1,
                lo: [-32.0, -32.0],
                hi: [32.0, 32.0],
                bottom: -4.0,
                height: Expr::Add(
                    Box::new(Expr::Const(4.0)),
                    Box::new(Expr::Value { spacing_log2: 1, amplitude: 1.5, salt: 3 }),
                ),
            }],
        };
        let generator = Generator::new(&recipe).unwrap();
        let key = ChunkKey::new(0, 0, 0);
        let base_chunk = generator.chunk(&grid, key).unwrap().expect("surface chunk has matter");
        let base_cells = ChunkCells::of(&base_chunk);

        // Expanding and re-canonicalising reproduces `Generator::chunk`'s leaves and palette to the bit,
        // and `ChunkCells::to_chunk` rebuilds the exact `Chunk` (including VoxTree moments).
        let (mut counts, mut mats) = expand_morton(key, grid.supersample, Some(&base_cells)).unwrap();
        assert_eq!(
            canonical_cells(key, grid.supersample, &counts, &mats).unwrap().as_ref(),
            Some(&base_cells)
        );
        assert_eq!(base_cells.to_chunk(&grid).unwrap(), base_chunk);

        // Unedited (`base == edited`) produces `None` (zero delta bytes).
        assert_eq!(
            encode_cell_delta(key, grid.supersample, Some(&base_cells), Some(&base_cells)).unwrap(),
            None
        );

        // Edit 5 cells: dig 2 solid cells to air, place 2 full cells in air, make 1 partial cell.
        let solid_m = (0..CHUNK_CELLS).filter(|&m| counts[m] > 0).take(2).collect::<Vec<_>>();
        let air_m = (0..CHUNK_CELLS).filter(|&m| counts[m] == 0).take(2).collect::<Vec<_>>();
        let orig_solid_0 = (counts[solid_m[0]], mats[solid_m[0]]);
        counts[solid_m[0]] = 0;
        mats[solid_m[0]] = 0;
        counts[solid_m[1]] = 3; // partial fill (k = 2 => full = 8)
        mats[solid_m[1]] = 4;
        counts[air_m[0]] = 8;
        mats[air_m[0]] = 2;
        counts[air_m[1]] = 8;
        mats[air_m[1]] = 4;

        let edited = canonical_cells(key, grid.supersample, &counts, &mats).unwrap().unwrap();
        let delta_bytes =
            encode_cell_delta(key, grid.supersample, Some(&base_cells), Some(&edited)).unwrap().unwrap();
        let full_packed = crate::voxel::packed::encode_cells(key, grid.supersample, Some(&edited)).unwrap();
        assert_eq!(delta_bytes[0], CELL_DELTA_VERSION);
        assert!(
            delta_bytes.len() < 40 && delta_bytes.len() * 4 < full_packed.len(),
            "5-cell delta {} B vs full packed {} B",
            delta_bytes.len(),
            full_packed.len()
        );
        let decoded =
            decode_cell_delta(&delta_bytes, grid.supersample, key, Some(&base_cells)).unwrap().unwrap();
        assert_eq!(decoded, edited);

        // Revert all 5 cells in reverse order: canonical_cells equals `base_cells` and delta is `None`.
        counts[air_m[1]] = 0;
        mats[air_m[1]] = 0;
        counts[air_m[0]] = 0;
        mats[air_m[0]] = 0;
        let (_, base_m_ref) = expand_morton(key, grid.supersample, Some(&base_cells)).unwrap();
        let (base_c_ref, _) = expand_morton(key, grid.supersample, Some(&base_cells)).unwrap();
        counts[solid_m[1]] = base_c_ref[solid_m[1]];
        mats[solid_m[1]] = base_m_ref[solid_m[1]];
        counts[solid_m[0]] = orig_solid_0.0;
        mats[solid_m[0]] = orig_solid_0.1;
        let reverted = canonical_cells(key, grid.supersample, &counts, &mats).unwrap().unwrap();
        assert_eq!(reverted, base_cells);
        assert_eq!(
            encode_cell_delta(key, grid.supersample, Some(&base_cells), Some(&reverted)).unwrap(),
            None
        );

        // Corruptions refused: wrong key, wrong supersample, truncated prefix, trailing byte, and
        // applying the delta against an already-edited base (making a cell a no-op).
        assert!(decode_cell_delta(&delta_bytes, 3, key, Some(&base_cells)).is_err());
        assert!(
            decode_cell_delta(&delta_bytes, grid.supersample, ChunkKey::new(1, 0, 0), Some(&base_cells))
                .is_err()
        );
        for cut in 0..delta_bytes.len() {
            assert!(
                decode_cell_delta(&delta_bytes[..cut], grid.supersample, key, Some(&base_cells)).is_err(),
                "cut at {cut}"
            );
        }
        let mut extra = delta_bytes.clone();
        extra.push(0);
        assert!(decode_cell_delta(&extra, grid.supersample, key, Some(&base_cells)).is_err());
        assert!(
            decode_cell_delta(&delta_bytes, grid.supersample, key, Some(&edited))
                .unwrap_err()
                .0
                .contains("non-canonical"),
            "applying delta to already-edited chunk must detect no-op cell"
        );

        // `ChunkCells::to_chunk` enforces level bounds, Morton alignment, ascending non-overlapping
        // order, and `1..=k³` sample counts.
        assert!(edited.to_chunk(&grid).is_ok());
        let bad_unaligned = ChunkCells {
            key,
            palette: vec![0],
            leaves: vec![Leaf { key: 1, level: 1, count: 8, material: 0 }],
        };
        assert!(bad_unaligned.to_chunk(&grid).unwrap_err().0.contains("not aligned"));
        let bad_overlap = ChunkCells {
            key,
            palette: vec![0],
            leaves: vec![
                Leaf { key: 0, level: 1, count: 8, material: 0 },
                Leaf { key: 4, level: 0, count: 8, material: 0 },
            ],
        };
        assert!(bad_overlap.to_chunk(&grid).unwrap_err().0.contains("strictly ascending"));
        let bad_order = ChunkCells {
            key,
            palette: vec![0],
            leaves: vec![
                Leaf { key: 2, level: 0, count: 8, material: 0 },
                Leaf { key: 1, level: 0, count: 8, material: 0 },
            ],
        };
        assert!(bad_order.to_chunk(&grid).unwrap_err().0.contains("strictly ascending"));
        let bad_count = ChunkCells {
            key,
            palette: vec![0],
            leaves: vec![Leaf { key: 0, level: 1, count: 9, material: 0 }],
        };
        assert!(bad_count.to_chunk(&grid).unwrap_err().0.contains("1..=full"));
    }
}
