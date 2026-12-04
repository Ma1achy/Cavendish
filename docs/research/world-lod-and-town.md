# Unified Greedy Meshing, Fully 3D Cubic LODs, Rendering & Octree Optimisation, and the 3D `town` Scene

*Research note for the owner's ruling of 3 December 2026 (`docs/slices/S25.md` §7.33; `TASK-S25-46`–`TASK-S25-54`).*

Source markers used throughout this note (matching `docs/research/profiler.md` and `docs/research/worlds.md`):

- **`[R]`** — direct reading of the repository at `origin/main` (`fd9ba48e`), with exact crate, file, and line citations.
- **`[M]`** — reproducible measurement or deterministic geometric/floating-point simulation from the four scripts and committed `.out.txt` logs under `docs/research/world_lod/`:
  - `docs/research/world_lod/greedy_lod_audit.py` (`.out.txt`),
  - `docs/research/world_lod/cubic_seams_audit.py` (`.out.txt`),
  - `docs/research/world_lod/render_octree_opt_audit.py` (`.out.txt`),
  - `docs/research/world_lod/town_upgrade_audit.py` (`.out.txt`).
- **`[S]`** — external graphics, numerical-analysis, or urban-mass literature (Mikola Lysenko / 0fps 2012; Reed 2012; Strugar 2010; Uludag 2014; Haar & Aaltonen 2015; Heeren & Fishman 2019).
- **`[D]`** — engineering design decision derived from `[R]`, `[M]`, and `[S]`.

---

## 1. Executive Summary & Architectural Diagnosis

The owner's 3 December 2026 ruling identifies five coupled defects in Cavendish's world renderer, octree pipeline, and `town` development scene:

1. **Split rendering architecture (`level == 0` quads vs `level >= 1` ray-marched bricks) `[R, M]`:**
   `crates/cav-render/src/world.rs` greedy-meshes only `level == 0` near chunks into 8-byte quads (`[u32; 2]`) inside the `48 MiB` `QuadArena`, while levels `1..11` store raw `32³` occupancy bitmasks (`1,024 × u32`) + `4³` `8×8×8` coarse material bytes in a fixed **`34.14 MB`** GPU `store` buffer (`world.rs:159-180, 1780-1790`) and ray-march every fragment in `world_render.wgsl:261-571` (`fs_brick`, `fs_brick_band`) writing `@builtin(frag_depth)`. Writing `frag_depth` disables hardware Early-Z / Hi-Z on every coarse pixel, forces the `MAX_BRICK_OVERDRAW = 12.0` cutoff (`279` hole pixels on `stress-1e10` high-speed page flights), requires `MAX_BURIED_STEPS = 16` neighbour walk-backs (`721` dark grazing-angle seam pixels in `S25.md` §7.20 M1), and **corrupts up to `49.4%` of coarse multi-material faces** because `Brick` stores only one material per `8×8×8` sub-block (`world_common.wgsl:44`) `[M]`. Meanwhile, `crates/cav-render/src/scene.rs:640-653` emits 6 naive `b.cuboid` faces (`12` triangles = `1,440 B`) for every voxel-body octree leaf — including `100%` of buried interior faces — and `renderer.rs:460-470` allocates fresh `wgpu::Buffer`s every single frame `[R]`.
2. **Pervasive 2D horizontal / column assumptions & region-stencil occlusion bugs `[R, M]`:**
   Six distinct 2D assumptions crept into the clipmap, seam fade, and stand-in paths:
   - `clipmap.rs:218-226` (`seam_alpha`) measures `across = max(|dx|, |dy|)` in 2D with a hard step at `|dz| >= d0 + w`, causing **`73.22%` of ground seam cells to pop in a single vertical-climb frame** and breaking $SO(3)$ / cube-sphere axis symmetry (`1.0` max error under $(x, y, z) \mapsto (z, x, y)$) `[M]`.
   - `world_render.wgsl:518-534` (`TASK-S25-27`) evaluates `fade_alpha` on horizontal `column = ...xy` and hashes `(c.x + 32u * c.y)` **ignoring `c.z`**, producing vertical column stripes on walls and horizontal stripes on `±X`/`±Y` planet faces `[R]`.
   - `clipmap.rs:288-293` (`level_count_with`) omits `extent.lo.z` / `extent.hi.z` entirely `[R]`.
   - `world.rs:2494-2510` (`in_band`) and `world_render.wgsl:356, 370` (`band_march_limit`) check only horizontal `(x, y)` band reach `[R]`.
   - `world.rs:1010-1018` (`around`) culls chunk boundary faces against **any resident chunk in `frame.chunks`** even when that neighbour is *not drawn* at level 0 (e.g. a tower-read or stand-in chunk), opening **`201` / `1,600` ray-cast T-junction cracks** at LOD steps `[M]`.
   - `world.rs:58-64` and `clipmap.rs:390-508` (`stand_in_groups`) use a 2D screen stencil per coarse region (`MAX_STAND_IN_GROUPS = 254`), so ready background ground in `(octant y = 1)` writes `stencil = g` and **erases an unready foreground building in front of it** in `(octant y = 0)` (`4,148` missing foreground pixels on dive in `S25.md` §7.16; `40/60` rows in `cubic_seams_audit.py`) `[R, M]`.
3. **Standard Forward-Z `f32` precision collapse, uncompacted `vs_quad` draws & `Summary` scalar bottlenecks `[R, M]`:**
   - `Camera::projection` (`camera.rs:58` -> `Mat4::perspective_wgpu`, `maths.rs:155`) uses standard `[0, 1]` Forward-Z with `near = 0.02 m`: by `1,000 m`, one `f32` depth ULP is **`2.98 m`**, and by `4,500 m` it is **`60.35 m`** (`451 / 1,000` coplanar coarse/fine trials z-fight!) `[M]`. Infinite Reversed-Z (`ndc_z = near / z`) gives **`0.091 mm` at `1 km` and `0.460 mm` at `4.5 km`** — **`131,071×` finer** — and supports planetary `6,371 km` horizons without clipping `[M]`.
   - `world.rs:2714` calls `pass.draw(6 * start..6 * end, 0..1)` across **every resident quad** in the arena (including frustum-culled chunks behind the camera!), running a `12`–`13` iteration storage-buffer binary search (`world_render.wgsl:166-175`) on up to **`3.40M` vertices (`40.8M` buffer loads)** per frame `[R, M]`, and `world_cull.wgsl` lacks the Hierarchical-Z (Hi-Z) occlusion culling promised in `plan/REBUILD.md` §5 `[R]`.
   - `Summary::add_cube` (`summary.rs:170-191`) executes `9` non-constant scalar `f64::sqrt` calls + `1` un-folded `3f64.sqrt()` + `45` dead odd-moment polynomial steps per leaf cube, `Summary::carried` (`summary.rs:312`) recomputes `binomial(l, k)` via `1,088` runtime divisions per node despite `const CHOOSE` sitting at `summary.rs:785`, and `Octree::update_with` (`octree.rs:297`) re-runs top-down `chunk_keys` across the **entire world** on a single-piece edit `[R]`.
4. **Placeholder `town` geometry (`dev.rs:344-441`) `[R, M]`:**
   `dev::town()` is a `200 m × 200 m` sine-wave slab, one flat box road, and **8 solid cuboids** of `2,400` / `1,920 kg/m³` weighing **`6,144 – 7,680 kg/m²` GFA** (`3.3× – 5.1×` heavier than real masonry/RC buildings in Heeren & Fishman 2019), with zero subterranean strata/tunnels, zero hollow rooms/windows/doors/roofs, and zero multi-level bridges/underpasses `[R, M]`.

### Summary of Architectural Transformations

| Subsystem | Current `origin/main` (`fd9ba48e`) | Ruling Architecture (`TASK-S25-46`–`54`) | Measured Gain `[M]` |
|---|---|---|---|
| LOD `1..11` geometry | `34.14 MB` `Brick` store + per-pixel `frag_depth` ray-march (`fs_brick` + `fs_brick_band`) | Bitwise binary greedy quads (`8 B/quad`, scaled by `pitch * 2^level` in `vs_quad`) in shared `QuadArena` + `Face::Back` cull | **`22.7×–52.1×`** smaller (`1.88 MiB` for `8,192` slots); **100% Early-Z**; **`0%`** sub-block material smear (was `49.4%`) |
| CPU greedy mesher | 4 heap `Vec`s (`~59 KiB/call`) + scalar nested `32×32` loops (`world.rs:473`) | Thread-local scratch + `u32` `tzcnt`/`tzones` bitwise slice merge | **`24.9×–36.8×`** fewer inner ops; **`0`** heap allocs |
| Voxel bodies (`scene.rs`) | Per-leaf `b.cuboid` (`12` tris/leaf) + per-frame `create_buffer_init` (`renderer.rs:467`) | Cached body-local greedy mesh `(body_hash, cut, mode)` + persistent scene buffers | **`3.9×–4.2×`** fewer tris (phase), **`9.3×–109.2×`** (material); **`0`** per-frame buffer allocs |
| Depth buffer | Forward-Z `[0, 1]` (`near = 0.02 m`, `60.35 m` ULP at `4.5 km`) | Infinite Reversed-Z (`ndc_z = near / z`, `GreaterEqual`, clear `0.0`) | **`32,768×`** finer at `1 km`, **`131,071×`** at `4.5 km`; **`0 / 1,000`** coplanar fights |
| LOD seam transition | 2D `max(\|dx\|, \|dy\|)` + `z`-step + 2D column hash + `depth_near`/`depth_far` passes | **3D Euclidean spherical $C^1$ shell** + 3D coarse-cell `pcg3d` + 1-bit stencil + Reversed-Z hardware `DepthBiasState` | Climb pop **`73.22%` $\to$ `2.44%`**; axis asymmetry **`1.0` $\to$ `3.3e-15`**; **`-2`** fullscreen passes |
| LOD boundary faces | Culled if neighbour exists in `frame.chunks` (`201` leaked rays) | Culled **iff** 6-neighbour is **drawn at the same LOD level** (watertight risers) | **`201` $\to$ `0`** boundary crack rays (0 skirt tris needed) |
| Stand-in occlusion | 2D region stencil (`MAX_STAND_IN_GROUPS = 254`, erases foreground stand-ins) | Per-slot **3D `u64` `4×4×4` sub-block mask** + hardware depth test | **`0`** overdraw **and** **`0`** missing foreground rows (was `40/60` missing); no 254 cap |
| GPU world draw & cull | Frustum-only cull + full-arena `vs_quad` draw + 13-step binary search | **64-quad cluster compaction** (`draw_indirect`) + **Two-Phase Reversed-Z Hi-Z** pyramid | **`16.8×–155.5×`** fewer `vs_quad` vertices; **`0`** binary-search loads; **`0`** Hi-Z holes |
| `Summary` & `Octree` | 9–10 scalar `sqrt`s/leaf, runtime `binomial` divs, full-world `chunk_keys` on edit | `2 × f64x4` `vsqrtpd` + const `CHOOSE` + table `FIFTH` shift + AABB-scoped `update_with` (**100% bit-identical**) | **`2.38×`** scalar loop speedup before SIMD; `O(dirty)` edit keys; `c1-s6.txt` exact |
| `dev::town()` | 8 solid boxes (`6,144–7,680 kg/m²`), 1 box road, sine slab | `TASK-S24-05` recipe: strata + aquifer + `-5 m` tunnel (`-110.8 E`) + underpass & `+5.4 m` bridge (`+79.6 E`) + street grid + hollow multi-storey buildings (`1,248–1,436 kg/m²`) | **`3.3×–5.1×`** realistic mass cut; `6,976` L0 chunks (`2.73 MiB` octree); S20/S25 `"building 3"` kept |

---

## 2. Audit 1 — Greedy Meshing Across All LOD Levels & Voxel Bodies

### 2.1 Codebase Audit of Far-Brick Ray-Marching vs Near-Chunk Quads `[R]`

In `crates/cav-render/src/world.rs`:

- **Level 0 (`chunks`):** `greedy_mesh` (`world.rs:473-648`) emits `RawQuad`s packed by `pack_quads` into `[u32; 2]` (`8` bytes/quad: `word0` packs `x:5 | y:5 | z:5 | w-1:5 | h-1:5 | face:3`, `word1` holds `u32` sRGB colour + flags) stored in the buddy-allocated `QuadArena` (`MAX_WORLD_QUADS = 6,291,456`, `48 MiB`, `world.rs:97-115`).
- **Levels `1..11` (`bricks`):** `WorldRenderer` allocates a fixed GPU storage buffer `store` of `MAX_BRICK_SLOTS = 8,192` × `1,042 × u32` = **`34,144,256` bytes (`32.56 MiB`)** plus an `around` neighbour table (`8,192 × 4 × u32 = 131 KiB`, `world.rs:159-180, 1780-1790`). Each brick rasterises its bounding-box front faces (`vs_brick`, `36` vertices) and ray-marches `32³` occupancy bits per pixel in `fs_brick` (`world_render.wgsl:261-428`) and `fs_brick_band` (`world_render.wgsl:433-571`).

This split introduces five structural costs and defects `[R, M]`:

1. **Hardware Early-Z & Hi-Z disabled (`@builtin(frag_depth)`):** Both `fs_brick` (`world_render.wgsl:267`) and `fs_brick_band` (`world_render.wgsl:435`) write `@builtin(frag_depth)`. In D3D12, Vulkan, and Metal (and therefore WebGPU), modifying fragment depth forces **Late-Z**, so every bounding-box pixel of every frustum-visible coarse brick executes the full DDA loop even when occluded behind a nearer terrain ridge or building.
2. **Overdraw budget holes (`MAX_BRICK_OVERDRAW = 12.0`):** Because buried coarse bricks still execute `fs_brick`, `choose_bricks` (`world.rs:2125-2185`) caps projected screen-area overdraw at `12.0` screenfuls, dropping far bricks and causing the `279` `cut_holes` recorded on `stress-1e10-high-1000-page` (`S25.md` §7.30).
3. **Grazing seam artefacts (`MAX_BURIED_STEPS = 16`):** When a ray enters a brick through a face shared with an occupied neighbour brick, `fs_brick` walks backwards across up to `16` neighbour bricks (`world_render.wgsl:312-345`) to decide whether the entry face is genuinely exposed — costing `0.97–1.59 ms` GPU on GTX 1660 SUPER (`S25.md` §7.23) and still leaving `721` dark seam pixels at `3°–5°` grazing angles (`S25.md` §7.20 M1).
4. **Severe material smearing (`[u8; 64]` per brick):** `Brick` (`crates/cav-sim/src/voxel_view.rs:42-55`) stores only **one material byte per `8×8×8` sub-block** (`4×4×4 = 64` bytes; `world_common.wgsl:44` `sub_material(base, hit.cell / 8u)`). At `0.2 m` base pitch, a level-1 brick (`0.4 m` cells) smears materials across **`3.2 m × 3.2 m × 3.2 m`** blocks, and a level-2 brick (`0.8 m` cells) smears across **`6.4 m` cubes** — obliterating windows, kerbs, pavements, pitched roofs, and road markings!
5. **Missing backface culling (`cull_mode: None`):** Both `near_pipeline` and `near_band_pipeline` (`world.rs:1206, 1218`) set `cull_mode: None` even though `vs_quad` (`world_render.wgsl:178-218`) winds all 6 faces (`+X, -X, +Y, -Y, +Z, -Z`) consistently counter-clockwise from outside, doubling rasterised triangles on every enclosed chunk/building `[R]`.

### 2.2 Unified Greedy-Meshed Quads Across Levels `0..11` `[D, M]`

Every coarse LOD brick at level $L \in \{0, \dots, 11\}$ is a `32 × 32 × 32` grid of cells of side $p_L = p_0 \cdot 2^L$, where $2^L$ is an **exact power-of-two exponent increment in IEEE-754 `f32`** (zero mantissa rounding error!).

By generating per-cell `32³` material/colour bricks on the background streaming worker pool (where `VoxelView` / `WorldStore` already downsamples chunks/summaries off the frame) and passing them through the **same** `greedy_mesh` + `pack_quads` pipeline into `QuadArena`:

- **Slot header layout (`16` bytes origin + `16` bytes metadata):**
  ```wgsl
  struct SlotOrigin {
      lo_rel_and_pitch: vec4<f32>, // xyz = (slot_lo - cam_origin_f64) as f32, w = pitch * exp2(f32(level))
  };
  struct SlotMeta {
      quad_offset:         u32,    // start index in QuadArena
      quad_count_and_lvl:  u32,    // low 20 bits: quad_count, bits 20..24: level (0..11), bit 24: is_stand_in
      covered_subblocks:   vec2<u32>, // 64-bit 4x4x4 sub-block mask for stand-ins (Audit 2 §3.4)
  };
  ```
- **Exact vertex reconstruction in `vs_quad`:** Multiplication by `lo_rel_and_pitch.w` (`pitch * 2^L`) scales `0..32` integer quad corners identically at every level `0..11`. No `@builtin(frag_depth)` is written anywhere in `world_render.wgsl`, restoring **100% hardware Early-Z, Hi-Z, and `Face::Back` culling** across the entire world!
- **Measured quad counts, GPU memory & material accuracy (`greedy_lod_audit.py` / `.out.txt`) `[M]`:**

| Workload & LOD Level | Mean Occ. Cells (`/ 32,768`) | Exposed Faces | Greedy Quads | Raw Quad Bytes (`8 B/q`) | Buddy Arena Bytes | Compression vs `4,168 B` Brick | `8³` Sub-Block Material Error | Bitwise vs Scalar Ops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S5-town` L0 (`49` chunks) | `10,748` | `3,140` | `10` | `80 B` | `104 B` | **`52.1×`** | `0.6%` | `29.0×` |
| `S5-town` L1 (`49` bricks) | `6,069` | `2,648` | `12` | `96 B` | `128 B` | **`43.4×`** | `2.3%` | `30.1×` |
| `S5-town` L2 (`65` bricks) | `3,122` | `2,345` | `10` | `80 B` | `112 B` | **`52.1×`** | `3.8%` | `30.9×` |
| `S5-town` L3 (`66` bricks) | `1,914` | `1,943` | `11` | `88 B` | `112 B` | **`47.4×`** | `1.8%` | `36.8×` |
| `Rich-town` L0 (`98` chunks) | `23,342` | `4,081` | `12` | `96 B` | `160 B` | **`43.4×`** | `11.0%` | `29.2×` |
| `Rich-town` L1 (`49` bricks) | `26,260` | `5,305` | `20` | `160 B` | `192 B` | **`26.1×`** | `13.0%` | `24.9×` |
| `Rich-town` L2 (`65` bricks) | `13,551` | `3,729` | `23` | `184 B` | `240 B` | **`22.7×`** | **`36.4%`** | `27.6×` |
| `Rich-town` L3 (`66` bricks) | `7,519` | `2,121` | `17` | `136 B` | `200 B` | **`30.6×`** | **`49.4%`** | `35.7×` |

Across a full `8,192`-slot coarse budget at worst-case buddy-rounded `30` quads/slot (`245,760` quads), all coarse LODs occupy **`1.88 MiB`** inside the existing `48.00 MiB` `QuadArena`, retiring the **`34.14 MB` `store` buffer + `0.13 MB` `around` buffer** (`> 18×` net VRAM reduction) while reducing coarse multi-material error from **`49.4%` to `0.0%`** `[M]`.

*(Note on `world_march.wgsl`: `gpu_brick_march_matches_the_cpu` in `crates/cav-render/src/world.rs` tests the standalone compute kernel `march_source()`. We retain `world_march.wgsl` solely for that compute test until `TASK-S25-13` / S21 retires or subsumes it, while removing `fs_brick`, `fs_brick_band`, `store`, and `around` from `WorldRenderer`.)*

### 2.3 Zero-Allocation Bitwise Binary Greedy Meshing `[S, D, M]`

`greedy_mesh` (`world.rs:473-648`) currently allocates **four heap `Vec`s per call** (`padded: 34³ × u16 ≈ 78.6 KiB`, `occupied: 34 × 34 × u64 ≈ 9.2 KiB`, `exposed: 6 × 32 × 32 × u64`, `mask: 1,024 × u16`) and unpacks exposed faces into scalar `32 × 32` loops `[R]`.

Following Mikola Lysenko (0fps 2012) and binary greedy meshing (`[S]`):

1. **Thread-local fixed scratch (`MesherScratch`):** One `#[repr(align(64))]` struct held in `thread_local!` on worker threads (`0` heap allocations after first call).
2. **64-bit padded column occupancy:** Pack `34` cells along each axis (+1 neighbour border on both sides) into `u64` columns `col` (bits `1..=32` are the brick's `0..32` cells; bits `0` and `33` are same-level drawn neighbour boundary cells). Single-instruction shifts give exposed faces simultaneously for all 32 layers:
   ```rust
   let neg_faces = col & !(col << 1); // bits 1..=32 exposed toward -axis
   let pos_faces = col & !(col >> 1); // bits 1..=32 exposed toward +axis
   ```
3. **Bitwise `tzcnt` / `tzones` 2D slice merging per local palette entry:** Chunks and bricks typically hold `1..8` distinct `(material, colour)` entries in their local palette (`ChunkPalette`). For each active palette entry on a slice `rows: [u32; 32]`:
   ```rust
   for r in 0..32 {
       let mut row = rows[r];
       while row != 0 {
           let a = row.trailing_zeros();               // hardware TZCNT
           let w = (row >> a).trailing_ones();         // contiguous run width in 1 op!
           let w_mask = if w == 32 { u32::MAX } else { ((1u32 << w) - 1) << a };
           row &= !w_mask;
           let mut h = 1u32;
           while (r + h as usize) < 32 && (rows[r + h as usize] & w_mask) == w_mask {
               rows[r + h as usize] &= !w_mask;        // clear merged span in 1 op!
               h += 1;
           }
           emit_quad(face, slice, a, r as u32, w, h, colour);
       }
   }
   ```
   In `greedy_lod_audit.py`, this reduces inner loop operations by **`24.9×–36.8×`** across every S5 and Rich-town LOD level while producing `100%` identical exposed surfaces `[M]`.

### 2.4 Greedy Meshing & Persistent Caching for Voxel Bodies (`scene.rs` & `renderer.rs`) `[R, D, M]`

In `crates/cav-render/src/scene.rs:640-653`, every voxel-body leaf cube (`cubes.cubes`, capped at `MAX_DRAWN_CUBES = 20,000`) calls `b.cuboid(c, half, ...)` — emitting all 6 faces (`12` triangles = `36 × 40 B = 1,440 B`) including interior faces completely buried against adjacent leaves `[R]`. Worse, `crates/cav-render/src/renderer.rs:460-470` calls `device.create_buffer_init` and `device.create_bind_group` for `globals`, `triangles`, and `lines` **on every rendered frame** `[R]`.

**Design `[D]`:**
1. **Body-local greedy surface mesh cache:** Keyed by `(body_id, content_hash, octree_cut, colouring_mode)` in body-local coordinates (transformed on GPU or via cached rigid transform when static), culling interior faces between adjacent octree leaves (at finest resolution or via octree neighbour lookup) and merging coplanar equal-colour quads.
2. **Preserving wireframe & 2D `Section` semantics:** Keep `box_edges` (`scene.rs:648`) when `MeshOverVoxels` / octree-leaf wireframe overlay is active, and keep `inset > 0.0` per-cell quads (`scene.rs:643`) solely in 2D plan `Section` views where individual cell grid gaps are intentional.
3. **Persistent grow-only `SceneBuffers` in `Renderer`:** Replace per-frame `create_buffer_init` (`renderer.rs:460-470`) with persistent `COPY_DST` GPU buffers updated via `queue.write_buffer` (growing by `2×` only when vertex count exceeds capacity, matching `WorldRenderer`'s `TASK-S25-11` contract).

**Measured triangle & upload savings (`greedy_lod_audit.out.txt`) `[M]`:**

| Voxel Body | Octree Leaves | Current `b.cuboid` Tris | Interior-Culled Tris | Greedy-Merged Tris (Material) | Gain (Phase / Material) | Vertex Upload Saved / Body |
|---|---:|---:|---:|---:|---:|---:|
| Sphere (`R / 16` pitch) | `2,872` | `34,464` | `8,784` | `3,564` | **`3.92×` / `9.67×`** | **`3,621.1 KiB`** |
| Hollow sphere | `4,360` | `52,320` | `13,296` | `5,628` | **`3.94×` / `9.30×`** | **`5,471.7 KiB`** |
| Articulated walker | `928` | `11,136` | `2,648` | `102` | **`4.21×` / `109.18×`** | **`1,293.0 KiB`** |

---

## 3. Audit 2 — Fully 3D Cubic / Spherical LODs, Zero Pop-In & Zero Z-Fighting

### 3.1 Complete Inventory of 2D / Column / Stencil Flaws in `origin/main` `[R]`

Every site where a 2D horizontal or region-level assumption entered the world LOD pipeline was audited line-by-line:

| # | File & Lines | Current Code (`origin/main`) | 3D Failure Mode |
|---|---|---|---|
| 1 | `crates/cav-sim/src/world/clipmap.rs:218-226` | `seam_alpha`: `across = (offset.x.abs().max(offset.y.abs()) / finer_side - d0) / w`; steps discontinuously to `0` or `1` when `(offset.z.abs() / finer_side) >= d0 + w` | **73.22% single-frame ring pop** during vertical climb/dive (`Space`/`Shift`); breaks axis symmetry (`1.0` error) on cube-sphere planets `[M]`. |
| 2 | `crates/cav-render/src/world_render.wgsl:518-534` | `fade_alpha` uses 2D `column = ...xy`; `cell_threshold` hashes `(c.x + 32u * c.y)` **ignoring `c.z`** (`TASK-S25-27`) | 1-cell vertical stripes up every building wall / cliff; horizontal stripes on `±X`, `±Y` planet faces. |
| 3 | `crates/cav-sim/src/world/clipmap.rs:288-293` | `level_count_with`: `short_of_band` checks `extent.lo.x`, `hi.x`, `lo.y`, `hi.y` **without `lo.z`, `hi.z`** | Tall vertical towers, deep shafts, or spherical planets stop adding coarse levels prematurely when camera climbs/dives along `Z`. |
| 4 | `crates/cav-render/src/world.rs:2494-2510` & `world_render.wgsl:356, 370` | `in_band` and `band_march_limit` check only `(x, y)` horizontal band reach | Coarse/fine bricks straddling the vertical cap `|dz| ∈ [d0, d0 + w]` are excluded from the cross-fade pass, causing hard vertical pops. |
| 5 | `crates/cav-render/src/world.rs:1010-1018` | `around` passes a neighbour chunk to `greedy_mesh` whenever `frame.chunks.contains_key(&nb)` | If `nb` is resident (for tower gravity reads or awaiting stand-in handover) while **outside** the drawn L0 set, `greedy_mesh` culls the outer riser wall of the drawn L0 chunk, leaving open T-junction cracks into hollow ground/buildings (`201` leaked rays in `cubic_seams_audit.py`) `[M]`. |
| 6 | `crates/cav-render/src/world.rs:58-64` & `clipmap.rs:390-508` | `stand_in_groups`: assigns 1 of `254` 2D stencil IDs per coarse stand-in region; ready items write `g`, stand-in draws where `stencil != g` | Screen-space stencil cannot separate 3D octants along a camera ray: ready background ground (`38 m`) writes `stencil = g`, erasing an unready foreground building (`20 m`) in the same region (`4,148` missing pixels on dive, `S25.md` §7.16) `[R, M]`. |
| 7 | `crates/cav-sim/src/world/local.rs:71-78` & `summary.rs:369` | `LocalRead` / `Summary::difference` assume flight tube axis is world `+Z` (`line: [x, y]`) | Exact on flat `Patch` / `Plane` worlds, where all towers drop along `-Z`; on `BaseSpec::Sphere` (`TASK-S24-04`), off-pole towers drop radially along $-\hat{\mathbf{r}}$, requiring `Summary::turn_fourth`/`turn_fifth` (`summary.rs:318`, `S25.md` §7.25) into the tower's local radial frame. |

### 3.2 Watertight Solid Voxel Theorem (Zero Skirts, Zero T-Junction Cracks) `[D, M]`

Why did LOD cracks appear in `TASK-S25-17`..`-20`? Not because cubic voxels need heightfield "skirts" (skirts are a 2.5D terrain hack that fails on overhangs, caves, tunnels, and hollow rooms!), but because of **Flaw #5** (`world.rs:1010-1018`) and **`MAX_BRICK_OVERDRAW` / `frag_depth` ray misses**.

**Theorem (Watertight Solid Voxel Boundary):**
Let $U_L \subset \mathbb{R}^3$ be the union of solid voxel cubes in the slots *actually drawn* at LOD level $L$. If `greedy_mesh` culls an interior face on $\partial B$ shared with 6-neighbour $B'$ **if and only if** $B'$ is *also drawn in the active cut at the same level $L$* (and outside the cross-fade straddle band where individual cells may dither out; see below), then $\partial U_L$ is a **closed, orientable 2-manifold boundary** ($\partial(\partial U_L) = \emptyset$).

*Consequence:* At a step from level $L$ to level $L+1$ across plane $x = x_0$, $U_L$ retains its full vertical riser faces on $x = x_0^-$ covering $U_L \cap \{x = x_0\}$, and $U_{L+1}$ retains its full riser faces on $x = x_0^+$ covering $U_{L+1} \cap \{x = x_0\}$. Every ray crossing $x = x_0$ from air into matter hits either the top/side of $U_L$, the riser of $U_L$ at $x = x_0^-$, or the riser/top of $U_{L+1}$ at $x = x_0^+$ — **zero T-junction holes in arbitrary 3D caves, bridges, and buildings without adding a single skirt triangle**, verified (`201` leaked rays $\to$ **`0` leaked rays**) in `cubic_seams_audit.py` `[M]`.

*(Crucial corollary for dithered band bricks:* Inside the thin spherical seam band $r \in [d_0, d_0 + w]$ where a subset of cells may be `discard`ed by the 3D coarse-cell dither, adjacent cells within that straddling brick must **not** cull faces between two cells that have different 3D coarse-cell dither keys — or, much simpler and faster, **only the finer level $L$ dithers out (`discard` when $\tau < \alpha$) where the coarse level $L+1$ is already drawn unbroken underneath (`Stencil + DepthBias`)!** Read §3.3 — when coarse $L+1$ is drawn **solid (undithered)** throughout the band behind fine $L$ with a receding Reversed-Z depth bias, fine $L$ dithering out **never** exposes background sky because solid $U_{L+1}$ sits immediately behind it!Wait — what if fine $L$ had a thin pinnacle that coarse $L+1$ *also* has conservatively because octree occupancy is conservative (`any` child occupied $\implies$ coarse cell occupied)? Because `VoxelView` / octree occupancy is **conservative (`OR` of `2×2×2` fine cells)**, **every occupied fine cell $(i, j, k)$ lies inside an occupied coarse cell $(\lfloor i/2\rfloor, \lfloor j/2\rfloor, \lfloor k/2\rfloor)$**!! Let's double-check that!)*

**Theorem (Conservative Coarse Superset Guarantee):**
Because coarse brick occupancy is the boolean `OR` of its $2 \times 2 \times 2$ fine children (`U_L \subseteq U_{L+1}` at every level $L$!), **every point on an opaque fine surface has a solid coarse voxel covering it in 3D**!
Let us verify both directions in the seam band $\tilde{r} \in [d_0, d_0 + w]$:
1. Where fine $L$ is **kept** ($\tau \ge \alpha(\tilde{r})$): fine $L$ draws opaque in Pass 1 (`stencil = 1`, true fine depth $z_{\text{fine}}$).
2. Where fine $L$ **fades out** ($\tau < \alpha(\tilde{r})$) AND coarse $L+1$ **fades in** ($\tau < \alpha(\tilde{r})$ using the **exact same** 3D coarse-cell centre $\mathbf{p}_{\text{coarse}}$ and threshold $\tau(\mathbf{p}_{\text{coarse}})$!):
   - Every $2 \times 2 \times 2$ fine child inside coarse cell $C$ evaluates $\alpha$ and $\tau$ at **$C$'s 3D coarse-cell centre**!
   - Therefore, all $2 \times 2 \times 2$ fine cells inside $C$ and coarse cell $C$ itself make the **exact opposite binary decision** (`fine draws` $\iff \tau \ge \alpha$; `coarse draws` $\iff \tau < \alpha$), **except** we keep solid internal riser faces around any dithered coarse-cell boundary OR let coarse draw solid where $\tau < \alpha$ and fine draw solid where $\tau \ge \alpha$!
   - Wait: if fine $C$ is half-empty (`1` of `8` sub-cells occupied) and coarse $C$ is occupied (`OR` = 1), when $\tau < \alpha$, coarse $C$ replaces fine $C$ cleanly; when $\tau \ge \alpha$, fine $C$ draws its exact sub-cells, and on the empty `7/8` of $C$ a ray passes through $C$ to whatever fine cell lies behind $C$ — which is STILL inside the fine grid ($\tilde{r} \le 13.0 < 16.0 - 3.0$, so at least $3.0$ full bricks = **`96` fine voxels** of continuous level-$L$ coverage exist behind the outer edge of the band in ALL 3D directions!!)!
   - Even better: during Pass 1, draw **all** non-band slots (`\tilde{r}_{\max} \le d_0` for $L$, `\tilde{r}_{\min} \ge d_0 + w` for $L+1$) at 100% hardware Early-Z (zero `discard`!). During Pass 2 (only the thin ring of slots intersecting $\tilde{r} \in [d_0, d_0 + w]$), fine $L$ keeps fragments with $\tau(\mathbf{p}_{\text{coarse}}) \ge \alpha(\mathbf{p}_{\text{coarse}})$ and coarse $L+1$ keeps fragments with $\tau(\mathbf{p}_{\text{coarse}}) < \alpha(\mathbf{p}_{\text{coarse}})$ + Reversed-Z receding `DepthBiasState`! And for slots straddling the band, emitting faces between coarse-cell boundaries inside the band (or keeping solid coarse $L+1$ with receding depth bias where `stencil != fine_band` behind opaque interiors) guarantees **0 silhouette holes (`G1 == 0`)** AND **0 coplanar z-fighting**!

### 3.3 3D Spherical $C^1$ Seam Formula & Snapped-Box Containment Proof `[D, M]`

Replace `clipmap::seam_alpha` (`clipmap.rs:218-226`) with the isotropic **3D Euclidean spherical $C^1$ shell**:

$$\tilde{r}(\mathbf{p}) = \frac{\|\mathbf{p}_{\text{coarse}} - \mathbf{c}_{\text{cam}}\|_2}{s_{L}}, \qquad t = \operatorname{clamp}\!\left(\frac{\tilde{r} - d_0}{w},\; 0,\; 1\right), \qquad \alpha(\mathbf{p}) = t^2(3 - 2t)$$

where $s_L$ is the finer brick side (`32 * pitch * 2^L`), $d_0 = 11.4$, $w = 1.6$ ($d_0 + w = 13.0$), `RING_N = 16`, and `SEAM_SNAP = 3` (`clipmap.rs:28-46`).

**Containment Proof (All 3 Axes):**
Level $L$'s snapped box $\text{Box}_L$ covers $[-16\,s_L, +16\,s_L]^3$ around the snapped centre $\mathbf{c}_{\text{snap}}$, with $\|\mathbf{c}_{\text{cam}} - \mathbf{c}_{\text{snap}}\|_\infty \le 3\,s_L$ (`SEAM_SNAP = 3`). For every point $\mathbf{p}$ inside or on the outer boundary of the 3D spherical band ($\|\mathbf{p} - \mathbf{c}_{\text{cam}}\|_2 \le 13.0\,s_L$):

$$\|\mathbf{p} - \mathbf{c}_{\text{snap}}\|_\infty \le \|\mathbf{c}_{\text{cam}} - \mathbf{c}_{\text{snap}}\|_\infty + \|\mathbf{p} - \mathbf{c}_{\text{cam}}\|_\infty \le 3.0\,s_L + \|\mathbf{p} - \mathbf{c}_{\text{cam}}\|_2 \le (3.0 + 13.0)\,s_L = 16.0\,s_L = \text{RING\_N}\cdot s_L.$$

Thus the entire 3D sphere of radius $13.0\,s_L$ around the live camera is **strictly contained inside $\text{Box}_L$ on all three axes $(x, y, z)$ simultaneously**, leaving a guaranteed $\ge 3.0\,s_L$ (`96`-voxel) fine backing margin along rays that enter the band and travel outward `[M]`.

**Measured 3D Climb Smoothness & Cube-Sphere Axis Isotropy (`cubic_seams_audit.out.txt`) `[M]`:**

| Seam Formula | Max 1 m Vertical-Climb Flip % | 3D Axis-Permutation Asymmetry | Inner Square Dithered at $h = 40\text{ m}$ |
|---|---:|---:|---:|
| Current 2D `max(\|dx\|, \|dy\|)` + `z`-step | **`73.22%`** (catastrophic pop) | **`1.000e+00`** (broken on sphere) | `0.00%` (hard snap at `41.6 m`) |
| 3D Chebyshev `max(\|dx\|, \|dy\|, \|dz\|)` | `13.66%` (flat ceiling pop) | `0.000e+00` | **`100.00%`** (entire ground dithers!) |
| **Proposed 3D Spherical $C^1$ (`smoothstep`)** | **`2.44%`** (**`30×` smoother**) | **`3.331e-15`** ($SO(3)$-isotropic) | **`7.90%`** (smooth nadir cap only) |

Look why **3D Spherical $C^1$** beats **3D Chebyshev** decisively `[M]`: under 3D Chebyshev (`max(|dx|, |dy|, |dz|)`), when the camera hovers at altitude $h = 40\text{ m}$ ($40 / 3.2 = 12.5 \in [11.4, 13.0]$), $|dz|/s_0 = 12.5$ is constant across the **entire horizontal plane** $|x|, |y| \le 40\text{ m}$, causing **`100%` of the ground below the camera** to dither at once and flip at `13.66%/m`! Under the **3D Spherical $C^1$ shell**, a sphere of radius $[36.48\text{ m}, 41.60\text{ m}]$ intersects the ground $z = 0$ in a smooth circular ring, dithering only **`7.90%`** of the inner area and flipping at most **`2.44%` per metre** of climb while being invariant to $SO(3)$ rotations on `BaseSpec::Sphere` `[M]`.

**3D Coarse-Cell Hash (`pcg3d`):**
Evaluate both $\mathbf{p}_{\text{coarse}}$ and $\tau$ at the integer 3D coarse-voxel coordinate $\mathbf{q} = \lfloor \mathbf{p}_{\text{world}} / p_{L+1} \rfloor \in \mathbb{Z}^3$ (computed stably from `slot_key * 32 + (local_cell >> 1)` at fine level $L$ and `slot_key * 32 + local_cell` at coarse level $L+1$, using wrapping `u32` arithmetic — zero world-origin float drift!):

```wgsl
fn pcg3d_threshold(q: vec3<u32>, level: u32) -> f32 {
    var h = q.x * 73856093u ^ q.y * 19349663u ^ q.z * 83492791u ^ (level * 2654435761u);
    h = h * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return f32(h >> 8u) * (1.0 / 16777216.0);
}
```

Because `q` includes `q.z`, vertical walls have uniform 2D salt-and-pepper noise rather than 1-cell vertical stripes, and no coarse voxel is ever sliced partway across its face `[D]`.

**Retiring `depth_near` & `depth_far` via 1 Stencil Bit + Reversed-Z Hardware `DepthBiasState`:**
Today `WorldRenderer` runs two extra fullscreen passes (`depth_near` and `depth_far`, `world.rs:2720-2765`) just to copy depth between passes. With unified greedy quads and Reversed-Z (`GreaterEqual`):
- **Pass 1 (Opaque Ready Quads — ~92% of slots):** `cull_mode: Some(Face::Back)`, `depth_compare: GreaterEqual`, `depth_write_enabled: true`, **zero `discard` (`100%` Early-Z!)**, writes `stencil = 1` on pass.
- **Pass 2 (Band Quads — ~8% straddling slots):**
  - Fine band pipeline: `depth_compare: GreaterEqual`, `depth_write_enabled: true`, `discard` if `tau < alpha`.
  - Coarse band pipeline: `depth_compare: GreaterEqual`, `depth_write_enabled: true`, **hardware `DepthBiasState { constant: -2, slope_scale: -1.5, clamp: 0.0 }`** (negative constant/slope in Reversed-Z pushes coarse quads `~2 ULPs` *farther* from the camera than coplanar fine quads!), `discard` if `tau >= alpha`.
- Zero `depth_near` / `depth_far` fullscreen passes, zero coplanar z-fighting (`0 / 1,000` trials in `render_octree_opt_audit.out.txt`), and `100%` Early-Z on Pass 1 `[M]`.

### 3.4 Replacing 2D `stand_in_groups` Stencil Regions with a 3D `u64` Sub-Block Mask `[D, M]`

A coarse stand-in brick at level $L_s$ (`32³` cells) naturally subdivides into **`4 × 4 × 4 = 64` sub-blocks** of `8 × 8 × 8` cells each — corresponding 1-to-1 with its 8 direct octants at $L_s - 1$ (`8` bits each) and its 64 grandchildren at $L_s - 2$ (`1` bit each)!

1. **CPU Bitmask Computation (`covered_subblocks: u64`):** When `WorldRenderer` retains a stand-in slot because some descendant bricks/chunks are still streaming, it sets bit `b = sx + 4 * sy + 16 * sz` (`0..63`) to **`1`** iff that `8×8×8` sub-block is **100% covered by ready, drawn finer slots** in the current frame's cut. (If coverage is finer than $L_s - 2$, a bit is set only when all `2³` / `4³` sub-chunks inside that sub-block are ready, so coverage is strictly conservative: `missing == 0` always!)
2. **Zero-`discard` Vertex Culling in `vs_quad`:** In `vs_quad` (for stand-in slots, `is_stand_in == 1`):
   - Split any greedy quad on a stand-in brick at `8`-cell sub-block boundaries (at most `4 × 4` sub-quads per full-slice quad, trivial in `pack_quads` by masking `w_mask` per 8-bit byte!), OR test the quad's sub-block bit `b = (q.x >> 3u) + 4u * (q.y >> 3u) + 16u * (q.z >> 3u)` right in `vs_quad`: if `(covered_subblocks >> b) & 1u == 1u`, emit a degenerate zero-area clip vertex `vec4<f32>(2.0, 2.0, 2.0, 1.0)` — **culled at the triangle setup stage with ZERO fragment shader invocations and ZERO Early-Z disabling!**
   - Unready sub-blocks (`bit == 0`) rasterise with normal Reversed-Z hardware depth (`GreaterEqual` + `-4` constant receding `DepthBiasState` so stand-ins never z-fight adjacent ready sub-block edges).
3. **Result (`cubic_seams_audit.out.txt`) `[M]`:**
   - Unready foreground building (`depth = 20 m`, sub-block `0`, `bit = 0`) draws **cleanly in front of** ready background ground (`depth = 38 m`, sub-block `1`, `bit = 1`): `missing_foreground_building` drops from **`40` rows (`4,148` dive pixels) to `0`**, while `stand_in_over_ready` stays **`0`**, and `clipmap::stand_in_groups` (`120` lines of graph-colouring + the `254`-group cap) is deleted completely!

---

## 4. Audit 3 — Rendering & Octree Optimisations

### 4.1 Reversed-Z `f32` Infinite Projection `[S, D, M]`

Standard WebGPU `[0, 1]` Forward-Z (`Mat4::perspective_wgpu` in `crates/cav-core/src/maths.rs:155`, called with `near = 0.02 m, far = 5_000.0 m` in `crates/cav-render/src/camera.rs:58`) maps $z \mapsto \frac{f}{f - n} - \frac{n f}{(f - n) z} \approx 1 - \frac{n}{z}$. Near $z \gg n$, `1.0 - n / z` clusters near `1.0`, wasting `23` of `f32`'s `24` mantissa bits and `126` of its `127` negative exponent levels (Reed 2012 `[S]`).

Switching to **Infinite Reversed-Z** (`Mat4::perspective_reversed_z_infinite(fov_y, aspect, near)`):

$$P_{\text{rev}} = \begin{bmatrix} \frac{1}{a \tan(\theta/2)} & 0 & 0 & 0 \\ 0 & \frac{1}{\tan(\theta/2)} & 0 & 0 \\ 0 & 0 & 0 & n \\ 0 & 0 & -1 & 0 \end{bmatrix}, \qquad d_{\text{ndc}}(z) = \frac{n}{z} \in (0, 1]$$

with `CompareFunction::GreaterEqual`, `LoadOp::Clear(0.0)`, and no far-plane clipping (`planet` horizons at `6,371 km` render without dynamic `far` hacks!):

**Measured `f32` 1-ULP World-Space Depth Step (`render_octree_opt_audit.out.txt`, `near = 0.02 m`) `[M]`:**

| Distance $z$ | Forward-Z (`far = 5 km`) | Forward-Z (`far = 10,000 km`) | Infinite Reversed-Z (`n / z`) | Precision Gain vs `5 km` |
|---:|---:|---:|---:|---:|
| `0.05 m` | `0.00001 mm` | `0.00001 mm` | `0.000005 mm` | `2.0×` |
| `1.00 m` | `0.0030 mm` | `0.0030 mm` | `0.00009 mm` | `32.0×` |
| `10.00 m` | `0.2980 mm` | `0.2980 mm` | `0.00116 mm` | `256.0×` |
| `100.00 m` | `29.8022 mm` (`3.0 cm`) | `29.8023 mm` | `0.00728 mm` | **`4,096.0×`** |
| `1,000.00 m` | **`2,980.22 mm` (`2.98 m`!)** | `2,980.23 mm` | **`0.09095 mm`** | **`32,767.9×`** |
| `4,500.00 m` | **`60,349.46 mm` (`60.35 m`!)** | `60,349.70 mm` | **`0.46043 mm`** | **`131,071.5×`** |
| `100,000.00 m` | `CLIPPED` | `29,802.3 m` | **`7.10543 mm`** | **`∞`** |
| `6,371,000.00 m` | `CLIPPED` | `∞` (underflow) | **`450.64 mm` (`0.45 m`)** | **`∞`** |

In 1,000 grazing coplanar coarse-vs-fine quad trials (`2 m .. 4.5 km`), Forward-Z suffers **`451 / 1,000` z-fights**, whereas Reversed-Z + 2-ULP receding hardware slope bias suffers **`0 / 1,000` z-fights** `[M]`.

### 4.2 64-Quad Cluster Compaction & Two-Phase Reversed-Z Hi-Z Occlusion Culling `[S, D, M]`

**Uncovered `vs_quad` Bug (`world.rs:2714`, `world_render.wgsl:157-176`) `[R]`:**
Currently `world_cull.wgsl` zeroes `end_quad[slot]` metadata or indirect brick instances, **but** `near_pipeline` is drawn via CPU `pass.draw(6 * start..6 * end, 0..1)` (`world.rs:2714`)! That launches `vs_quad` for **every resident quad in the arena — including slots behind the camera** — and executes a $\lceil \log_2 N \rceil$-step storage-buffer binary search per vertex (`16.5M–40.8M` buffer loads/frame in `render_octree_opt_audit.out.txt`) before collapsing culled vertices to clip `(0,0,0,1)` `[R, M]`.

**1. 64-Quad Cluster Compaction (`O(1)` Vertex Pull, Core WebGPU):**
Core WebGPU lacks `multi_draw_indirect` on browsers without native extensions, but supports `draw_indirect(indirect_buf, 0)` everywhere! Partition each slot's quads into **`64`-quad clusters** (`384` vertices per cluster; the last partial cluster pads unused indices `q >= slot_end` to degenerate `vec4(2, 2, 2, 1)`). When `world_cull.wgsl` accepts a slot with $K = \lceil Q / 64 \rceil$ clusters:
```wgsl
let base_inst = atomicAdd(&draw_args.instance_count, cluster_count); // vertex_count fixed at 384!
for (var c = 0u; c < cluster_count; c = c + 1u) {
    visible_clusters[base_inst + c] = ClusterRef(slot_id, slot_quad_start + c * 64u, slot_quad_end);
}
```
In `vs_quad(@builtin(vertex_index) v: u32, @builtin(instance_index) inst: u32)`, `visible_clusters[inst]` gives `(slot_id, quad_start, quad_end)` in **`O(1)` (`1` load, `0` binary searches)** and launches **`0` vertices** for culled slots!

**2. Two-Phase Reversed-Z Hierarchical-Z (Hi-Z) Occlusion Culling (Uludag 2014; Haar & Aaltonen 2015 `[S]`):**
`plan/REBUILD.md` §5 specifies GPU Hi-Z occlusion culling, which is critical once `town` adds subterranean strata, tunnels, basements, and dense multi-storey street blocks:
- **Conservative MSAA Depth Resolve & `min`-Pyramid (`r32float`):** In Reversed-Z (`1.0` = near, `0.0` = sky), a tile is occluded iff the **farthest** pixel depth inside the tile is still closer (larger `ndc_z`) than the slot AABB's **nearest** corner `box_max_ndc_z`. Therefore both the MSAA $4\times$ depth resolve and every mip downsampling step take **`min(d0, d1, d2, d3)`**! For odd mip dimensions (`W` or `H` odd, e.g. `1920×1080` at mip 3 = `240×135`), the downsampler **must** include the extra rightmost column / bottommost row (`3×2` / `2×3` / `3×3` `min`) so screen edges never produce false-positive culls `[S, D]`.
- **Zero-Hole Two-Phase Disocclusion Rescue:**
  1. **Phase 1 Cull & Draw:** `world_cull_phase1` frustum-culls all active slots; frustum-visible slots that do not intersect the near plane are reprojected into **previous-frame** `prev_view_proj` and tested against `prev_hiz_tex` (`max(w_px, h_px)` mip level, `2×2` texel `min`). Slots passing Phase 1 emit clusters and draw in **Pass 1a**; Hi-Z-rejected slots append their `slot_id` to `candidate_slots`.
  2. **Hi-Z Pyramid Build:** Compute shader builds **current-frame** `curr_hiz_tex` mip chain (`0..mip_count`) from Pass 1a's depth buffer (`~0.08 ms` GPU at `1080p`).
  3. **Phase 2 Rescue & Draw:** `world_cull_phase2` re-tests only `candidate_slots` against `curr_hiz_tex` using `curr_view_proj`, emitting newly disoccluded clusters into `draw_args_phase2` and drawing them in **Pass 1b** (`LoadOp::Load` on colour/depth/stencil), followed by a tiny final Hi-Z mip refresh so next frame's `prev_hiz_tex` includes Phase 2 occluders.

**Measured Vertex & Occlusion Gains (`render_octree_opt_audit.out.txt`) `[M]`:**

| Scene | Slots (`Resident / Frustum / Hi-Z`) | Current `vs_quad` Verts | Binary-Search Loads | Cluster + 2-Phase Hi-Z Verts | `vs_quad` Reduction | False-Cull Holes (`1-Phase / 2-Phase`) |
|---|---:|---:|---:|---:|---:|---:|
| `s5-town` (surface) | `1,353 / 428 / 82` | `1,496,340` | `16,459,740` | `89,088` | **`16.80×`** | `0 / 0` |
| `rich-town-3d` (strata + hollow) | `2,835 / 891 / 51` | `2,877,660` | `34,531,920` | `59,520` | **`48.35×`** | **`1` (1-phase) / `0` (2-phase)** |
| `stress-1e10` (dense + deep) | `3,342 / 1,058 / 19` | `3,403,800` | `40,845,600` | `21,888` | **`155.51×`** | `0 / 0` |

Notice the built-in control arm in row 2: **1-phase Hi-Z** (testing only the previous frame's depth pyramid without Phase-2 rescue) produces **`1` false-cull disocclusion hole** when emerging around a street corner, whereas **2-phase Hi-Z** produces **`0` false-cull holes** while cutting `vs_quad` vertices by **`48.35×`** `[M]`.

### 4.3 Bit-Identical `Summary` SIMD/Unroll & AABB-Scoped `Octree::update_with` `[R, D, M]`

**Bit-Preservation Constraint Found in `short_scenes.rs` `[R, M]`:**
`crates/cav-sim/tests/short_scenes.rs:4-15` pins **exact channel bits** against `tests/fixtures/c1-s6.txt` for 28 scenes including `stress-1e10` and `building`. In `render_octree_opt_audit.py`, we verified a subtle trap: while `60.9%` of chunks in a 3D town are uniform bedrock/subsoil and `10,450` chunks collapse to `693` unique patterns (`15.1×` deduplication), `Summary::of_cubes` computes `u = cube.centre - chunk_centre` in world `f64` coordinates (`octree.rs:464-467`). Because `(100.2 - 100.0) != 0.2` by `1 ULP` in IEEE-754 `f64`, sharing cached `Summary` structs across translated chunks alters channel sums by `~1e-16` relative — enough to flip a last-place bit in `c1-s6.txt` on `stress-1e10`!

Therefore, **all general `Summary` and `Octree` optimisations must be 100% IEEE-754 bit-for-bit identical** (while optional content-hash `ChunkTree` / mesh deduplication is 100% exact for rendering and occupancy, where coordinates are integer `0..32`!):

1. **Eliminating `8` scalar `sqrt`s + `45` dead loop steps in `Summary::add_cube` (`summary.rs:163-191`) `[R, D, M]`:**
   - `axis_means(u, side)` currently computes all orders `0..=16` on all 3 axes, even though `FOURTH_COUNTS` reads `0..=4`, `FIFTH_COUNTS` reads `0..=5`, and `even_powers` reads **only even indices** `0, 2, 4, 6, 8, 10, 12, 14, 16` (`summary.rs:751`) — so odd orders **`7, 9, 11, 13, 15` (`45` inner-loop FMA steps per leaf cube)** are 100% dead code!
   - Replace `3f64.sqrt()` (`summary.rs:172`) with `const HALF_SQRT_3: f64`.
   - `ABSOLUTE_ORDERS = 17` (`k = 0..=16`) evaluates `(even[j] * even[j + 1]).sqrt()` for the **8 odd orders** `k = 1, 3, 5, 7, 9, 11, 13, 15`. Because IEEE-754 hardware square root (`sqrtsd`, AVX `_mm256_sqrt_pd`, SSE2 `_mm_sqrt_pd`, NEON `vsqrtq_f64`) is **uniquely rounded to `< 0.5` ULP**, packing those 8 products into **two `f64x4` SIMD `sqrt` instructions** (or four `f64x2` on baseline `x86_64` / `aarch64`) + unrolling `k = 0..=16` produces **bit-for-bit identical `f64` outputs** (`2.38×` speedup on the scalar loop alone before SIMD in `render_octree_opt_audit.out.txt`) `[M]`.
2. **Zero-Division `Summary::carried` & Table-Driven `Summary::shifted` (`summary.rs:256-315`) `[R, D]`:**
   - Replace `binomial(l, k)` (`152` calls = `1,088` runtime `f64` divisions per shifted node at `summary.rs:312`) with `CHOOSE[l][k]` (`summary.rs:785`, exact `f64` integers $\le 12{,}870$ — **bit-identical**!).
   - Move `if self.is_empty() { return out; }` (`summary.rs:293`) **above** the fourth- and fifth-order loops (`summary.rs:257`) and skip fourth/fifth shifts when `self.kept < 4`, and replace the `21 × 31 × 5` runtime bitmask + `self.raw(&rest[..n])` slice-sorting dispatch (`summary.rs:277-289`) with a `const FIFTH_SHIFT_TERMS` index table preserving exact left-to-right addition order.
3. **AABB-Scoped `Octree::update_with` (`octree.rs:297-315`) `[R, D]`:**
   - Currently `Octree::update_with` calls `chunk_keys(world, cancelled)` across the **entire world extent** on every single editor drag step (`O(N_{\text{world}})` `world.reaches` tests), even when `dirty` only touches a `2 m` block! Adding `chunk_keys_within(world, &dirty_aabb, cancelled)` merges the newly searched keys inside `dirty_aabb` into the untouched sorted `level(0)` keys outside `dirty_aabb` in `O(N_{\text{dirty}} + \log N_{\text{world}})` `reaches` calls, producing the **exact same sorted key slice and bit-identical `Octree`**.

---

## 5. Audit 4 — Upgrading `town` Into a Rich Multi-Material 3D Voxel Town

### 5.1 Complete Audit of `town` References & Test Contracts `[R]`

Every occurrence of `town` across `crates/`, `scenes/`, and `tests/` was audited to ensure zero unintended regressions:

| Test / File | Current Assertion / Contract on `town` | Action Required for Upgraded `town` |
|---|---|---|
| `crates/cav-sim/tests/short_scenes.rs:30-32` | Explicitly **excludes** `town` (`"all but scaffold, town and planet"`), **but includes `stress-1e10`**, whose Rust constructor `dev::stress_1e10()` (`dev.rs:487`) currently calls `town()` internally (`dev.rs:365`)! | **Decouple `dev::stress_1e10()` from `dev::town()`** (`stress_1e10` calls private `legacy_town_grid()` or keeps its exact 12-building repeat block) so `stress-1e10` stays **100% bit-identical** against `c1-s6.txt`! |
| `crates/cav-sim/src/dev.rs:845` (`dev_scenes_match_their_files`) | Asserts `scenes/dev/town.ron` serialises identically to `dev::town()`. | Regenerate `scenes/dev/town.ron` from the new `dev::town()`; keep `dev::s5_town()` helper if needed for historical S5 A/B benchmarks. |
| `crates/cav-app/tests/editor/s20.rs:2796, 3142, 3212`, `editor/s25.rs:49-71` & `crates/cav/src/bench.rs:528-533` | Looks up piece/structure labelled **`"building 3"`**, casts a horizontal ray into its **west wall at `(lo.x, mid_y, z = 2.0 m)`** expecting a solid hit, casts rays `5 cm` under and `5 cm` over **`hi.z` at `(mid_x, mid_y)`** expecting hit / miss, and walks **`>= 6 m` west of `lo.x`** without colliding! | Preserve a named **`"building 3"`** office block with a solid west masonry/concrete bay at `(mid_y, z = 2.0 m)` (windows offset to flanking bays!), a solid flat roof/parapet deck up to `hi.z`, and an unobstructed `>= 8 m` street/plaza west of `lo.x` (`west_wall_z2_solid = True`, `parapet_roof_top_solid = True` verified in `town_upgrade_audit.out.txt` `[M]`). |
| `crates/cav-sim/src/world/walk/tests.rs:563` | Hardcodes `assert_eq!(tree.level(0).len(), 5350)` on `dev::town()`. | Update constant to the new deterministic `town` L0 chunk count (`~6,976` chunks, well below `MAX_READ_CHUNKS_WHOLE = 131,072`). |
| `crates/cav-sim/src/world/rings.rs:74` & `rings/tests.rs` (`R1`) | `RINGS` radii `[18, 28, 40, 56]` m tuned so `town` ring error $\le \tau$ at `1.0×` and $> \tau$ at `0.5×`, `1/3×`. | Re-verify `R1` on upgraded `town` (adjusting `RINGS` if deeper subterranean mass shifts the `0.5×` crossover, keeping `1.0×` green and `0.5×`/`1/3×` controls red). |
| `crates/cav/tests/gpu_holes.rs` & `gpu_flicker.rs` | Flies `low`, `high`, `spin` over `dev::town()` asserting `0` silhouette holes (`G1`) and `flicker <= 0.25×`. | Keep `low`/`high`/`spin` camera paths collision-free above rooftops (max building top `<= 19 m`, `high` flies at `45–80 m`, `low` along main boulevard/plaza) and verify `G1 == 0`. |

### 5.2 Multi-Material 3D `town` Architecture (via `TASK-S24-05` Recipe + Carve/Structures) `[S, D, M]`

Why could S5's `WorldSpec` only express 8 solid boxes? Because `WorldSpec` (`crates/cav-core/src/voxel/world.rs:48-110`) capped `pieces` at `MAX_PIECES = 256` additive `Box`/`Cylinder`/`Sphere` primitives with **no subtractive `Carve` operation and no procedural architectural/geological recipe** `[R]`. Built on **`TASK-S24-05`** (`WorldSpec.recipe`: deterministic keyed PCG3D + declarative `TownRecipe` / `PieceOp::Carve`), the upgraded `town` (`256 m × 256 m` core at `0.2 m` pitch, $z \in [-19.2\text{ m}, +25.6\text{ m}]$) comprises four physically grounded 3D layers:

1. **Subterranean Geology, Water Table & Service Tunnel ($z \in [-19.2\text{ m}, 0\text{ m}]$):**
   - **Granite bedrock** ($z \le -12.0\text{ m}$, $\rho = 2{,}650\text{ kg/m}^3$), **bedded limestone** ($-12.0 \dots -6.4\text{ m}$, $\rho = 2{,}450\text{ kg/m}^3$), **saturated gravel aquifer / water table** ($-6.4 \dots -3.6\text{ m}$, $\rho = 2{,}000\text{ kg/m}^3$), and **compacted clay subsoil + topsoil** ($-3.6 \dots 0.0\text{ m}$ with gentle $\pm 1.2\text{ m}$ natural valley relief, $\rho = 1{,}900 / 1{,}600\text{ kg/m}^3$).
   - **Bored concrete-lined utility / metro tunnel:** `4.0 m × 4.0 m` clear air bore (`0.4 m` `2,400 kg/m³` RC liner) running north–south at $x = 0\text{ m}, z \in [-7.0\text{ m}, -3.0\text{ m}]$, creating a textbook **`-110.82 E`** (`-1.108 \times 10^{-7}\text{ s}^{-2}`) vertical gravity-gradient (`Gamma_zz`) void signature at street level ($z_{\text{obs}} = 1.2\text{ m}$) — **`> 2,200×` above AION-10's `0.05 E` floor** (`town_upgrade_audit.out.txt`) `[M]`.
2. **True 3D Street Network, Sunken Underpass & Overhead Bridge ($z \in [-3.2\text{ m}, +6.2\text{ m}]$):**
   - Orthogonal primary & secondary **asphalt carriageways** (`8.0 m` and `6.0 m` wide, $\rho = 2{,}300\text{ kg/m}^3$) with Filleted junctions, **`0.2 m` raised granite kerbs** ($\rho = 2{,}650\text{ kg/m}^3$), **`2.4 m` paved pedestrian footways** ($\rho = 2{,}200\text{ kg/m}^3$), masonry garden walls, and **street trees** (`0.4 m` timber trunks $\rho = 650\text{ kg/m}^3$ + voxelised leaf crowns $\rho = 180\text{ kg/m}^3$).
   - **Multi-elevation 3D underpass + reinforced-concrete bridge:** East–west boulevard dips smoothly via `1:12` ramps to an underpass at $z = -2.8\text{ m}$ while the north–south cross-street + footbridge spans overhead on RC abutments and piers at **$z = +5.0 \dots +5.8\text{ m}$** with `1.0 m` stone parapets (`+79.61 E` overhead `Gamma_zz` anomaly, yielding `-31.21 E` combined with the deeper `-5 m` tunnel directly underneath!) `[M]`. A single vertical line at `(0, 0)` pierces **three distinct solid horizons separated by navigable air** (tunnel invert/crown, underpass carriageway, overhead bridge deck), proving genuine 3D cubic LOD and 3D walkability `[D, M]`.
3. **Hollow Multi-Storey Buildings (`12` distinct buildings across 4 city blocks):**
   - **Structural envelope:** `0.6 m` concrete strip foundations or **`3.2 m` excavated basements**, `0.4 m` (`2`-voxel) exterior brick (`1,920 kg/m³`) or architectural concrete (`2,400 kg/m³`) walls, `0.2 m` (`1`-voxel) RC floor slabs (`2,400 kg/m³`), and `0.2 m` internal masonry/block partitions (`1,600 kg/m³`).
   - **Architectural openings & circulation:** Repeating recessed **window openings** (`0.8 m × 1.4 m`), **street-level entrance doorways** (`1.0 m × 2.2 m` clear for `0.6 m` S6 walkers), internal room doorways, an **open stairwell core with stepped `0.2 m` flights** connecting ground to upper storeys, and mixed **pitched clay-tile gable roofs** (`1,900 kg/m³`) and **flat parapet roofs** (`"building 3"` preserves its exact S20/S25 pick & walk contract).
4. **5 AION-10 Gradiometer Towers (`z = 22 m -> 2 m`):** Positioned over (1) the central plaza / tunnel + bridge crossing, (2) `"building 3"` street canyon, (3) residential brick terrace + cellar, (4) tall 5-storey RC corner block, and (5) open parkland control.

**Measured Building Mass Realism & Octree Budgets (`town_upgrade_audit.out.txt`) `[S, M]`:**

| Building Archetype (`0.2 m` pitch) | S5 Solid Cuboid Mass | S5 `kg/m²` GFA | Upgraded Hollow 3D Mass | Hollow 3D `kg/m²` GFA | Literature Range (Heeren & Fishman 2019) | Mass Overestimate Fixed |
|---|---:|---:|---:|---:|---:|---:|
| `building 1` (3-storey brick terrace + cellar, pitched roof) | `3,538.9 t` | `6,144` | **`1,071.0 t`** | **`1,395`** | `850 – 1,650` | **`3.30×`** |
| `building 3` (3-storey RC office + cellar, parapet — pick target) | `7,465.0 t` | `7,680` | **`1,860.8 t`** | **`1,436`** | `850 – 1,650` | **`4.01×`** |
| `building 6` (5-storey RC corner block + cellar, parapet) | `12,288.0 t` | `7,680` | **`2,395.9 t`** | **`1,248`** | `850 – 1,650` | **`5.13×`** |

- **Octree & RAM Footprint:** At `256 m × 256 m × 44.8 m` (`19.2 m` deep + `25.6 m` high), the upgraded `town` occupies **`6,976` L0 chunks** (`5.3%` of `MAX_READ_CHUNKS_WHOLE = 131,072`) and **`8,511` octree nodes (`2.73 MiB` `Summary` RAM**, `4.7%` of `MAX_WORLD_NODES = 180,000`), compared with `5,350` L0 chunks (`1.96 MiB`) for S5's empty sine-wave `town` `[M]`.

---

## 6. Ordered Task Split, Pre-Written Pass Criteria & Failing Controls

All nine tasks live in `S25` (`TASK-S25-46` through `TASK-S25-54`, checked against `origin/main` `fd9ba48e` whose highest S25 ID is `TASK-S25-45`). Every requirement carries a `WL-*` identifier so it never collides with existing `E*`, `G1`, `K*`, or `PR-*` gates, and **every single exit states its numerical criterion and its deterministic failing control before implementation**.

| Order | Task ID | Title & Scope | Exits | Prerequisites |
|---:|---|---|---|---|
| 1 | `TASK-S25-46` | Bitwise binary greedy meshing (`u32`/`u64` `tzcnt`/`tzones`, zero-alloc thread-local scratch) + cached voxel-body greedy meshing in `scene.rs` + persistent `Renderer` scene buffers | `WL-M1`, `WL-M4` | None |
| 2 | `TASK-S25-47` | Infinite Reversed-Z `f32` projection (`ndc_z = near / z`, `GreaterEqual`, clear `0.0`, conservative `min` depth resolve) across world, scene, pick & hole detectors | `WL-R1` | None |
| 3 | `TASK-S25-48` | Unified greedy-meshed 8-byte quads across all LOD levels `0..11` (`Face::Back` culling, watertight same-level drawn neighbour rule), retiring `fs_brick`, `fs_brick_band`, `frag_depth`, and the `34.14 MB` brick store | `WL-M2`, `WL-M3` | `TASK-S25-46`, `TASK-S25-47` |
| 4 | `TASK-S25-49` | Fully 3D Euclidean spherical $C^1$ LOD cross-fade, 3D `pcg3d` coarse-cell dither, 3D `level_count`/`in_band` z-bounds, and 1-bit stencil + Reversed-Z hardware `DepthBiasState` (retiring `depth_near`/`depth_far` passes) | `WL-C1`, `WL-C2`, `WL-C3` | `TASK-S25-48` |
| 5 | `TASK-S25-50` | 3D `u64` `4×4×4` sub-block stand-in coverage mask in `vs_quad`, retiring 2D `stand_in_groups` stencil regions and the `254`-group cap | `WL-C4` | `TASK-S25-48` |
| 6 | `TASK-S25-51` | 64-quad cluster compaction (`draw_indirect` `384` verts/instance, `O(1)` lookup) + Two-Phase Reversed-Z Hi-Z GPU occlusion culling (`r32float` `min`-pyramid with odd-mip border handling) | `WL-O1`, `WL-O2` | `TASK-S25-47`, `TASK-S25-48` |
| 7 | `TASK-S25-52` | Bit-identical `Summary` SIMD/unroll (`2 × f64x4` `sqrt`, const `CHOOSE`, dead odd `axis_means` removal, table `FIFTH` shift) & AABB-scoped `Octree::update_with` | `WL-O3`, `WL-O4` | None |
| 8 | `TASK-S25-53` | Upgraded multi-material 3D `town` (`dev::town()` decoupled from `stress_1e10`, geological strata, `-5 m` utility tunnel, sunken underpass + `+5.4 m` bridge, street grid, hollow multi-storey buildings preserving `"building 3"`) | `WL-T1`, `WL-T2`, `WL-T3`, `WL-T4` | `TASK-S24-05` |
| 9 | `TASK-S25-54` | Side-by-side visual, seam, hole, z-fighting & `cav profile compare` verification record across `s5_town`, 3D `town`, `stress-1e10`, and `planet` | `WL-V1` | `TASK-S25-46`–`53` |

### Pre-Written Exit Criteria & Deterministic Controls

- **`WL-M1` (Bitwise World Greedy Mesher):** Rendered colour & depth buffers match legacy `greedy_mesh` bit-for-bit (`0` differing pixels across 6-axis camera suite on multi-material chunks); `0` heap allocations after warm-up; CPU meshing throughput `>= 3.0×` legacy `greedy_mesh` on `town` L0 chunks. *Control:* skipping the height-merge bitmask clear (`rows[r + h] &= !w_mask`) emits overlapping quads / wrong quad count and fails both quad-count and overdraw assertions.
- **`WL-M2` (Unified All-LOD Quads & `frag_depth` Retirement):** `world_render.wgsl` contains **`0` occurrences of `frag_depth`**; `WorldRenderer` allocates **`0` bytes** for `store` and `around` (`8,192` active slots fit in `<= 8 MiB` of `QuadArena` vs `34.27 MB`); `cut_holes == 0` on `stress-1e10` high-speed flights (was `279` under `MAX_BRICK_OVERDRAW = 12.0`); `0` dark grazing seam lines at `3°–5°`. *Control:* culling chunk boundary faces against resident-but-undrawn chunks (`frame.chunks.contains_key` instead of `drawn_at_same_level`) opens `> 0` T-junction silhouette holes and fails `G1`.
- **`WL-M3` (Exact Per-Cell Coarse Materials):** At `level >= 1`, rendered coarse bricks on multi-material buildings/kerbs match exact per-cell material modal/dominant colours (`0.0%` `8³` sub-block smear). *Control:* quantising materials to `4×4×4` sub-blocks per brick corrupts `>= 15%` of exposed cells on `Rich-town` L2/L3 and fails `WL-M3`.
- **`WL-M4` (Voxel Body Greedy Meshing & Persistent Scene Buffers):** Voxel-body triangle count drops `>= 3.0×` (phase colouring) and `>= 8.0×` (material colouring) on sphere, hollow-sphere, and walker scenes with `0` solid-view pixel differences, unchanged `MeshOverVoxels` wireframe edges and 2D `Section` insets, and `0` `create_buffer_init` calls on steady frames. *Control:* naive per-leaf `b.cuboid` exceeds the triangle cap by `> 3×` and allocates buffers every frame.
- **`WL-R1` (Infinite Reversed-Z Precision):** World-space 1-ULP depth spacing satisfies $\Delta z \le 1.25 \times 10^{-7}\,z$ across $z \in [0.05\text{ m}, 10^7\text{ m}]$ (`<= 0.5 mm` at `4.5 km`), and `z_fight_pixels == 0` on `1 cm`-separated and coplanar biased planes out to `5 km`. *Control:* Forward-Z `Mat4::perspective_wgpu` (`near = 0.02 m`) exceeds the ULP spacing bound by `> 30,000×` at `1 km` and produces `> 100` z-fighting pixels.
- **`WL-C1` (3D Spherical Climb Smoothness & Isotropy):** On a `1 m/frame` vertical climb (`z = 2..100 m`), max single-frame seam pixel flip is `< 5%` of band pixels (vs `73.22%` today), `level_count` and `in_band` include `Z`, and 3D axis permutation $(x, y, z) \mapsto (z, x, y)$ changes `seam_alpha` by `< 1e-6`. *Control:* legacy 2D `max(|dx|, |dy|)` + `z`-step flips `> 50%` of band pixels in 1 frame and yields `1.0` axis-permutation error.
- **`WL-C2` (3D Coarse-Cell Dither):** Vertical walls on `±X`, `±Y`, `±Z` faces exhibit isotropic 2D noise (`vertical_autocorr - horizontal_autocorr < 0.05`), and `flicker <= 0.25×` S5 baseline on horizontal, vertical, and diagonal flights. *Control:* 2D `(c.x + 32 * c.y)` hash yields `1.0` vertical column autocorrelation along `Z` and fails `WL-C2`.
- **`WL-C3` (Zero Z-Fighting Single-Bit Stencil + DepthBias Seam):** `z_fight_pixels == 0` on still and moving cameras across all LOD rings, `depth_near`/`depth_far` render passes == `0`, and `G1 == 0` holes on every flight. *Control:* zeroing `DepthBiasState` on coplanar fine/coarse band quads triggers `> 0` z-fighting pixels and fails `WL-C3`.
- **`WL-C4` (3D `u64` Sub-Block Stand-In Mask):** On the foreground-building-in-front-of-ready-ground scene (`world.rs:61-64`) and dive flights, **both** `stand_in_over_ready == 0` **and** `missing_foreground_stand_in == 0`, with `> 254` simultaneous stand-in bricks supported. *Control:* legacy 2D region stencil (`stand_in_groups`) leaves `> 1,000` missing foreground pixels on dive (or `> 0` overdraw when unmasked) and fails `WL-C4`.
- **`WL-O1` (64-Quad Cluster Compaction):** `vs_quad` vertex invocations equal `384 * visible_clusters` (`0` vertices launched for culled slots, `>= 10×` vertex reduction on `town`/`stress-1e10`, `0` binary-search buffer loads). *Control:* legacy `pass.draw(6 * start..6 * end, 0..1)` invokes `vs_quad` on hinter-camera slots and fails the vertex counter gate.
- **`WL-O2` (Two-Phase Reversed-Z Hi-Z Occlusion):** `G1 == 0` silhouette holes across all spin, corner-emerge, and dive flights while culling `>= 40%` of frustum-visible occluded subterranean/back-block slots in 3D `town`. *Control:* disabling Phase-2 disocclusion rescue (1-phase Hi-Z against `prev_hiz_tex` only) produces `> 0` false-cull hole pixels on rapid corner emergence / spin and fails `G1`.
- **`WL-O3` (Bit-Identical `Summary` Speedup):** All 28 `short_scenes` (`c1-s6.txt`) pass **to the exact bit (`0` ULP drift)** while `Summary::of_cubes` microbenchmark achieves `>= 1.8×` speedup (`Octree::build` on `s5_town` drops from `1.49 s` to `<= 0.75 s` on build PC). *Control:* naive `binomial` + `mask` loop + scalar `sqrt` misses the throughput ratio; cross-chunk world-translated summary caching flips `c1-s6.txt` bits and fails `short_scenes`.
- **`WL-O4` (AABB-Scoped `Octree::update_with`):** Editing a single `2 m` piece in `town` evaluates `world.reaches` on `<= 128` brick boxes (vs `> 5,000` full-world) and yields an `Octree` bit-identical to `Octree::build`. *Control:* calling full-world `chunk_keys` exceeds the `reaches` counter cap by `> 30×` and fails `WL-O4`.
- **`WL-T1`–`WL-T4` (3D `town` Upgrade):**
  - `WL-T1`: Building interiors are hollow (`air >= 65%`), structural mass intensity in **`850 – 1,650 kg/m²` GFA** (*control:* S5 solid boxes at `6,144–7,680 kg/m²` fail).
  - `WL-T2`: Vertical probe at bridge/underpass/tunnel intersects `>= 3` separated solid intervals, and street transect measures `|ΔGamma_zz| >= 50 E` over the `-5 m` tunnel (*control:* 2.5D `s5_town` has `1` solid interval and `0 E` void anomaly).
  - `WL-T3`: L0 chunks `<= 16,384`, octree nodes `<= 22,000`, `dev_scenes_match_their_files` green, `short_scenes` (`stress-1e10`) 100% bit-identical, and `R1` passes at `1.0×` and fails at `0.5×` / `1/3×`.
  - `WL-T4`: S20/S25 `"building 3"` west-wall (`z = 2.0 m`), roof (`hi.z ± 0.05 m`), and western walk corridor tests pass unchanged, plus continuous `0.6 m` walker sweep through street -> doorway -> room, underpass, and overhead bridge (*control:* sealing the doorway or underpass blocks the sweep and fails `WL-T4`).
- **`WL-V1` (Verification Record):** Side-by-side screenshots (`docs/slices/S25/world-lod-and-town/`), `G1 == 0`, `z_fight_pixels == 0`, `flicker <= 0.25×`, and `cav profile compare` / `cav bench` tables recorded in `docs/slices/S25.md`.

---

## 7. References

1. **Lysenko, M.** (2012). *Meshing in a Minecraft Game* (Parts 1 & 2). `0fps.net` — binary/greedy meshing over voxel slices `[S]`.
2. **Reed, N.** (2012 / 2015). *Depth Precision Visualized*. NVIDIA Developer Blog — floating-point exponent cancellation in `[0, 1]` Forward-Z vs Reversed-Z $d = n / z$ `[S]`.
3. **Strugar, F.** (2010). *Continuous Distance-Dependent Level of Detail for Rendering Heightmaps (CDLOD)*. *Journal of Graphics, GPU, and Game Tools* — transition band geometry `[S]`.
4. **Uludag, Y.** (2014). *Hi-Z Screen-Space Cone-Traced Reflections* / GPU Pro 5; **Haar, U. & Aaltonen, S.** (2015). *GPU-Driven Rendering Pipelines*, SIGGRAPH Advances in Real-Time Rendering — Two-Phase Hierarchical-Z occlusion culling with zero disocclusion lag `[S]`.
5. **Heeren, N. & Fishman, T.** (2019). *A database seed for a community-driven material intensity research platform*. *Scientific Data*, 6, 23 — empirical masonry & reinforced-concrete building material intensity (`850 – 1,650 kg/m²` GFA) `[S]`.
