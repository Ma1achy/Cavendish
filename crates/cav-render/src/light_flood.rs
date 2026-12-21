//! CPU incremental two-queue RGB flood-fill light volume uploaded to the GPU (`TASK-S21-14`,
//! `T15`, `docs/research/emissive-light.md` §§3.2, 6).
//!
//! This is the cheap web and phone rung (`EmissiveQuality::FloodFill`): zero compute pipelines,
//! zero shadow-occupancy buffers, and a single `64³` `Rgba16Float` 3D texture (`2.0 MiB`)
//! bound at `@group(1)` (`light.on.x == 2u` in `light_fetch.wgsl`).

use std::collections::BTreeMap;
use std::sync::Arc;

use cav_core::photometry::chain::f16_to_bits;
use cav_core::voxel::morton::encode;
use cav_core::voxel::world::{CHUNK_SIDE, ChunkCells, ChunkKey};
use cav_gpu::Gpu;
use cav_sim::world::light::flood::{DEFAULT_MAX_LEVEL, FloodEdit, FloodFillVolume, level_irradiance};

use crate::light_volume::{Box3, Fetch, FetchUniform, LightVolume, SIDE, fetch_layout};
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer, TrackedTexture};

/// Side of the single-level flood-fill 3D texture (`64³` cells = `2.0 MiB` `Rgba16Float`).
pub const FLOOD_SIDE: usize = SIDE as usize;
/// Finest voxels per flood-fill cell (`2` voxels, matching `LightVolume` level 0).
pub const FLOOD_CELL_VOXELS: i64 = 2;
/// `light.on.x` mode tag for `light_fetch.wgsl` indicating the single-level flood-fill texture.
pub const FLOOD_FETCH_MODE: u32 = 2;
/// Exact VRAM bytes allocated for the `64³` `Rgba16Float` texture (`2.0 MiB`).
pub const FLOOD_TEXTURE_BYTES: u64 = (FLOOD_SIDE * FLOOD_SIDE * FLOOD_SIDE * 8) as u64;

/// GPU resources and incremental CPU state for [`cav_sim::look::EmissiveQuality::FloodFill`].
pub struct FloodLightVolume {
    pitch: f64,
    texture: TrackedTexture,
    _dummy_textures: [TrackedTexture; 2],
    fetch_uniform: TrackedBuffer,
    fetch_group: wgpu::BindGroup,
    flood: FloodFillVolume,
    resident: Option<Box3>,
    peak: [f32; 3],
    texels_f16: Vec<u16>,
    /// Optional control arm (`T15`): disables removal queue when `true` so lamp removal leaves
    /// ghost light on the GPU.
    pub add_only_control: bool,
}

impl FloodLightVolume {
    /// Allocates a `64³` `Rgba16Float` flood-fill volume (`2.0 MiB`) for voxel pitch `pitch`.
    #[must_use]
    pub fn new(gpu: &Gpu, pitch: f64) -> Self {
        let side = FLOOD_SIDE as u32;
        let texture = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some("light flood"),
                size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: side },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
        );
        let view0 = texture.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let dummy = |k| {
            tracked::texture(
                gpu,
                K::Other,
                &wgpu::TextureDescriptor {
                    label: Some(&format!("light flood dummy {k}")),
                    size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )
        };
        let d1 = dummy(1);
        let d2 = dummy(2);
        let view1 = d1.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let view2 = d2.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let fetch_zero: FetchUniform = bytemuck::Zeroable::zeroed();
        let fetch_uniform = tracked::buffer_init(
            gpu,
            K::Globals,
            "light flood fetch",
            bytemuck::bytes_of(&fetch_zero),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let layout = fetch_layout(&gpu.device);
        let fetch_group = LightVolume::fetch_group_of(gpu, &layout, &fetch_uniform, &[view0, view1, view2]);
        let count = FLOOD_SIDE * FLOOD_SIDE * FLOOD_SIDE;
        Self {
            pitch,
            texture,
            _dummy_textures: [d1, d2],
            fetch_uniform,
            fetch_group,
            flood: FloodFillVolume::standard([FLOOD_SIDE; 3]),
            resident: None,
            peak: [1.0; 3],
            texels_f16: vec![0u16; count * 4],
            add_only_control: false,
        }
    }

    /// Bind group matching `WorldPipelines::light_layout()` (`@group(1)`).
    #[must_use]
    pub fn fetch_group(&self) -> &wgpu::BindGroup {
        &self.fetch_group
    }

    /// Underlying CPU incremental two-queue flood-fill volume.
    #[must_use]
    pub fn volume(&self) -> &FloodFillVolume {
        &self.flood
    }

    /// Total GPU VRAM allocated by this flood-fill volume (`~2.0 MiB`, `0 B` shadow/clipmap).
    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        FLOOD_TEXTURE_BYTES + 16 + size_of::<FetchUniform>() as u64
    }

    /// Resident cell box in `FLOOD_CELL_VOXELS`-sized cells.
    #[must_use]
    pub const fn resident(&self) -> Option<Box3> {
        self.resident
    }

    /// Updates from resident `chunks` and `glow` palette (`[r, g, b, kind]`), keeping the `64³`
    /// box centred on `target` (metres from grid origin) and applying incremental two-queue edits
    /// when `changed_voxels` is `Some` and the box has not scrolled.
    pub fn update_from_chunks(
        &mut self,
        gpu: &Gpu,
        target: [f64; 3],
        chunks: &BTreeMap<ChunkKey, Arc<ChunkCells>>,
        glow: &[[f32; 4]],
        changed_voxels: Option<&[([i64; 3], [i64; 3])]>,
    ) {
        let cell_m = self.pitch * FLOOD_CELL_VOXELS as f64;
        let lo = target.map(|e| (e / cell_m).floor() as i64 - (FLOOD_SIDE as i64) / 2);
        let want = Box3 { lo, hi: lo.map(|v| v + FLOOD_SIDE as i64) };
        let peak = peak_from_glow(glow);
        self.flood.add_only_control = self.add_only_control;

        let same_box = self.resident == Some(want);
        let same_peak = self.peak == peak;
        let mut dirty = !same_box || !same_peak;

        if same_box && same_peak {
            if let Some(boxes) = changed_voxels {
                if !boxes.is_empty() {
                    let mut edits = Vec::new();
                    for &(vlo, vhi) in boxes {
                        let clo = vlo.map(|v| v.div_euclid(FLOOD_CELL_VOXELS));
                        let chi = vhi.map(|v| (v - 1).div_euclid(FLOOD_CELL_VOXELS) + 1);
                        let region = Box3 { lo: clo, hi: chi };
                        if let Some(hit) = region.intersect(&want) {
                            for cz in hit.lo[2]..hit.hi[2] {
                                for cy in hit.lo[1]..hit.hi[1] {
                                    for cx in hit.lo[0]..hit.hi[0] {
                                        let (solid, emit) =
                                            sample_flood_cell(chunks, glow, peak, [cx, cy, cz]);
                                        let local = [
                                            (cx - want.lo[0]) as usize,
                                            (cy - want.lo[1]) as usize,
                                            (cz - want.lo[2]) as usize,
                                        ];
                                        edits.push(FloodEdit { cell: local, solid, emit });
                                    }
                                }
                            }
                        }
                    }
                    if !edits.is_empty() {
                        self.flood.apply_edits(&edits);
                        dirty = true;
                    }
                }
            } else {
                // Unknown diff: fall back to full box rescan.
                self.rescan_box(chunks, glow, peak, want);
                dirty = true;
            }
        } else {
            self.rescan_box(chunks, glow, peak, want);
        }

        if dirty {
            self.peak = peak;
            self.resident = Some(want);
            self.upload_texture(gpu, want.lo);
        }
        self.upload_fetch(gpu, target, want);
    }

    /// Uploads an explicit [`FloodFillVolume`] (`64³`) anchored at cell corner `lo` (for tests).
    pub fn set_from_volume(
        &mut self,
        gpu: &Gpu,
        flood: &FloodFillVolume,
        lo: [i64; 3],
        target: [f64; 3],
        peak: [f32; 3],
    ) {
        assert_eq!(flood.size(), [FLOOD_SIDE; 3], "GPU flood volume expects 64^3 cells");
        self.flood = flood.clone();
        self.peak = peak;
        let want = Box3 { lo, hi: lo.map(|v| v + FLOOD_SIDE as i64) };
        self.resident = Some(want);
        self.upload_texture(gpu, lo);
        self.upload_fetch(gpu, target, want);
    }

    fn rescan_box(
        &mut self,
        chunks: &BTreeMap<ChunkKey, Arc<ChunkCells>>,
        glow: &[[f32; 4]],
        peak: [f32; 3],
        want: Box3,
    ) {
        let mut next = FloodFillVolume::standard([FLOOD_SIDE; 3]);
        next.add_only_control = self.add_only_control;
        let mut edits = Vec::new();
        for lz in 0..FLOOD_SIDE {
            for ly in 0..FLOOD_SIDE {
                for lx in 0..FLOOD_SIDE {
                    let wc = [want.lo[0] + lx as i64, want.lo[1] + ly as i64, want.lo[2] + lz as i64];
                    let (solid, emit) = sample_flood_cell(chunks, glow, peak, wc);
                    if solid || emit != [0, 0, 0] {
                        edits.push(FloodEdit { cell: [lx, ly, lz], solid, emit });
                    }
                }
            }
        }
        next.apply_edits(&edits);
        self.flood = next;
    }

    fn upload_texture(&mut self, gpu: &Gpu, lo: [i64; 3]) {
        let side = FLOOD_SIDE;
        let mask = side - 1;
        let levels = self.flood.levels();
        let solid = self.flood.solid_cells();
        let max_lvl = self.flood.max_level();
        for lz in 0..side {
            let tz = ((lo[2] + lz as i64) as usize) & mask;
            for ly in 0..side {
                let ty = ((lo[1] + ly as i64) as usize) & mask;
                for lx in 0..side {
                    let tx = ((lo[0] + lx as i64) as usize) & mask;
                    let src = lx + side * (ly + side * lz);
                    let dst = (tx + side * (ty + side * tz)) * 4;
                    let lvl = levels[src];
                    for c in 0..3 {
                        let e = level_irradiance(lvl[c], max_lvl, f64::from(self.peak[c])) as f32;
                        self.texels_f16[dst + c] = f16_to_bits(e);
                    }
                    self.texels_f16[dst + 3] = f16_to_bits(if solid[src] { 1.0 } else { 0.0 });
                }
            }
        }
        let s = side as u32;
        gpu.queue.write_texture(
            self.texture.raw().as_image_copy(),
            bytemuck::cast_slice(&self.texels_f16),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(s * 8), rows_per_image: Some(s) },
            wgpu::Extent3d { width: s, height: s, depth_or_array_layers: s },
        );
    }

    fn upload_fetch(&self, gpu: &Gpu, target: [f64; 3], box0: Box3) {
        let empty = Box3 { lo: [0; 3], hi: [0; 3] };
        let fetch = Fetch::new_with_shifts(self.pitch, target, [box0, empty, empty], [0, 1, 2]);
        let mut uniform = FetchUniform::from(&fetch);
        uniform.on = [FLOOD_FETCH_MODE, 0, 0, 0];
        // Clear unused levels 1 and 2 cell sizes so `world_light_irradiance` skips level-2 clip fade.
        uniform.frac[1][3] = 0.0;
        uniform.frac[2][3] = 0.0;
        tracked::write_buffer(gpu, &self.fetch_uniform, 0, bytemuck::bytes_of(&uniform));
    }

    /// Reads back the `64³` `Rgba16Float` texture bytes (`2.0 MiB`; tests only).
    ///
    /// # Errors
    /// When the device is lost or the readback buffer fails to map.
    pub fn read_texture(&self, gpu: &Gpu) -> Result<Vec<u8>, String> {
        let s = FLOOD_SIDE as u32;
        let row = s * 8;
        let buffer = tracked::buffer(
            gpu,
            K::Readback,
            "light flood read-back",
            FLOOD_TEXTURE_BYTES,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            self.texture.raw().as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(s),
                },
            },
            self.texture.raw().size(),
        );
        gpu.queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        gpu.wait_idle()?;
        receiver
            .recv()
            .map_err(|e| format!("flood read-back never completed: {e}"))?
            .map_err(|e| format!("mapping flood read-back: {e}"))?;
        let data = slice.get_mapped_range().map_err(|e| format!("reading flood buffer: {e}"))?;
        Ok(data.to_vec())
    }
}

fn peak_from_glow(glow: &[[f32; 4]]) -> [f32; 3] {
    let mut peak = [0.0f32; 3];
    for g in glow {
        if g[3] >= 0.5 {
            for c in 0..3 {
                peak[c] = peak[c].max(g[c]);
            }
        }
    }
    // `world_render.wgsl` divides `light_irradiance(...)` by `PI` (`rho * E / PI`); an emitting
    // diffuse hemisphere at radiance `L` injects `E = PI * L` at level `max_level`.
    peak.map(|p| if p > 0.0 { p * std::f32::consts::PI } else { 1.0 })
}

fn quantize_level(rad: f32, peak: f32) -> u8 {
    if rad <= 0.0 || peak <= 0.0 {
        return 0;
    }
    let ratio = (rad / peak).clamp(1.0e-5, 1.0);
    // Exact inverse of `0.8^(15 - lvl)`: `15 - round(ln(ratio) / ln(0.8))`.
    let steps = (ratio.ln() / 0.8f32.ln()).round().clamp(0.0, f32::from(DEFAULT_MAX_LEVEL - 1)) as u8;
    DEFAULT_MAX_LEVEL.saturating_sub(steps).max(1)
}

fn voxel_material(chunks: &BTreeMap<ChunkKey, Arc<ChunkCells>>, v: [i64; 3]) -> Option<u8> {
    let side = i64::from(CHUNK_SIDE);
    let ck = ChunkKey::new(v[0].div_euclid(side), v[1].div_euclid(side), v[2].div_euclid(side));
    let chunk = chunks.get(&ck)?;
    let lx = v[0].rem_euclid(side) as u32;
    let ly = v[1].rem_euclid(side) as u32;
    let lz = v[2].rem_euclid(side) as u32;
    let key = encode([lx, ly, lz]);
    let at = chunk.leaves.partition_point(|leaf| leaf.end() <= u64::from(key));
    let leaf = chunk.leaves.get(at)?;
    if leaf.key <= key { Some(chunk.palette[usize::from(leaf.material)]) } else { None }
}

fn sample_flood_cell(
    chunks: &BTreeMap<ChunkKey, Arc<ChunkCells>>,
    glow: &[[f32; 4]],
    peak: [f32; 3],
    cell: [i64; 3],
) -> (bool, [u8; 3]) {
    let base = cell.map(|c| c * FLOOD_CELL_VOXELS);
    let mut solid_count = 0u8;
    let mut emit = [0u8; 3];
    for dz in 0..FLOOD_CELL_VOXELS {
        for dy in 0..FLOOD_CELL_VOXELS {
            for dx in 0..FLOOD_CELL_VOXELS {
                if let Some(mat) = voxel_material(chunks, [base[0] + dx, base[1] + dy, base[2] + dz]) {
                    solid_count += 1;
                    if let Some(g) = glow.get(usize::from(mat))
                        && g[3] >= 0.5
                    {
                        for c in 0..3 {
                            emit[c] = emit[c].max(quantize_level(g[c], peak[c]));
                        }
                    }
                }
            }
        }
    }
    let is_emitting = emit.iter().any(|&v| v > 0);
    let is_solid =
        is_emitting || solid_count == (FLOOD_CELL_VOXELS * FLOOD_CELL_VOXELS * FLOOD_CELL_VOXELS) as u8;
    (is_solid, emit)
}
