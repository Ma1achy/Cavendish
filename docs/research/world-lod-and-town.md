# Unified Greedy Meshing, Fully 3D Cubic LODs, Rendering & Octree Optimisation, and the 3D `town` Scene

*Research note for the owner's ruling of 3 December 2026 (`docs/slices/S25.md` §7.34; `TASK-S25-46`–`TASK-S25-54`).*

Source markers used throughout this note (matching `docs/research/profiler.md` and `docs/research/worlds.md`):

- **`[R]`** — direct reading of the repository (`origin/main` `23685e8e`), with exact crate, file, symbol, and line citations.
- **`[M]`** — reproducible measurement or deterministic geometric/floating-point simulation from the four scripts and committed `.out.txt` logs under `docs/research/world_lod/`:
  - `docs/research/world_lod/greedy_lod_audit.py` (`.out.txt`),
  - `docs/research/world_lod/cubic_seams_audit.py` (`.out.txt`),
  - `docs/research/world_lod/render_octree_opt_audit.py` (`.out.txt`),
  - `docs/research/world_lod/town_upgrade_audit.py` (`.out.txt`).
- **`[S]`** — external graphics, numerical-analysis, or urban-mass literature (Lysenko / 0fps 2012; Reed 2012; Strugar 2010; Uludag 2014; Haar & Aaltonen 2015; Heeren & Fishman 2019).
- **`[D]`** — engineering design decision derived from `[R]`, `[M]`, and `[S]`.

---

## 1. Executive Summary & Architectural Diagnosis

The owner's 3 December 2026 ruling identifies five coupled defects in Cavendish's world renderer, octree pipeline, and `town` development scene:

1. **Split rendering architecture (`level == 0` quads vs `level >= 1` ray-marched bricks) `[R, M]`:**
   `WorldGpu` (`crates/cav-render/src/world.rs:1326`) greedy-meshes only `level == 0` near chunks into 8-byte quads (`[u32; 2]`, `pack_quads` at `world.rs:303-304`) inside the `48 MiB` `QuadArena`, while levels `1..11` store raw `32³` occupancy bitmasks (`1,024 × u32`) + `4³` `8×8×8` sub-block material bytes (`Brick` in `crates/cav-core/src/voxel/world.rs:598-610`) in a fixed **`34.14 MB`** GPU `store` buffer (`world.rs:159-180, 1780-1790`) and ray-march every fragment in `world_render.wgsl:261-571` (`fs_brick`, `fs_brick_band`) writing `@builtin(frag_depth)`. Writing `frag_depth` disables hardware Early-Z / Hi-Z on every coarse pixel, forces the `MAX_BRICK_OVERDRAW = 12.0` cutoff in `choose_bricks` (`world.rs:229-237`, called at `2409`; `279` `cut_holes` on `stress-1e10-high-1000-page`), requires `MAX_BURIED_STEPS = 16` neighbour walk-backs (`world_render.wgsl:436-489`; `721` dark grazing-angle seam pixels in `S25.md` §7.20 M1), and **corrupts up to `49.4%` of coarse multi-material faces** because `Brick` stores only one material per `8×8×8` sub-block (`world_common.wgsl:44`) `[M]`. Furthermore, `WorldPipelines`'s `chunk` and `quads` pipelines (`world.rs:1206, 1218`) disable backface culling (`cull_mode: None`) because negative-axis faces (`face = 0, 2, 4`) are currently wound clockwise from outside (`world.rs:626-642`, `world_render.wgsl:185-193`) `[R]`. Meanwhile, `crates/cav-render/src/scene.rs:640-653` emits 6 naive `b.cuboid` faces (`12` triangles = `1,440 B`) for every voxel-body octree leaf — including `100%` of buried interior faces — and `renderer.rs:460-470` allocates fresh `wgpu::Buffer`s every single frame `[R]`.
2. **Pervasive 2D horizontal / column assumptions & region-stencil occlusion bugs `[R, M]`:**
   Six distinct 2D or boundary assumptions crept into the clipmap, seam fade, and stand-in paths:
   - `clipmap.rs:218-226` (`seam_alpha`) measures `across = max(|dx|, |dy|)` in 2D with a hard step at `|dz| >= d0 + w`, causing **`73.22%` of ground seam cells to pop in a single vertical-climb frame** and breaking $SO(3)$ / cube-sphere axis symmetry (`1.0` max error under $(x, y, z) \mapsto (z, x, y)$) `[M]`.
   - `world_render.wgsl:518-534` (`TASK-S25-27`) evaluates `fade_alpha` on horizontal `column = ...xy` and hashes `(c.x + 32u * c.y)` **ignoring `c.z`**, producing vertical column stripes on walls and horizontal stripes on `±X`/`±Y` planet faces `[R]`.
   - `clipmap.rs:288-293` (`level_count_with`) omits `extent.lo.z` / `extent.hi.z` entirely `[R]`.
   - `world.rs:2494-2510` (`in_band`) and `world_render.wgsl:356, 370` (`band_march_limit`) check only horizontal `(x, y)` band reach `[R]`.
   - `world.rs:1010-1018` (`around`) culls chunk boundary faces against **any resident chunk in `frame.chunks`** even when that neighbour is *not drawn* at level 0, opening **`201` / `1,600` ray-cast T-junction cracks** at LOD steps `[M]`.
   - `world.rs:58-64` and `clipmap.rs:390-508` (`stand_in_groups`) assign one 2D screen stencil value per whole coarse stand-in brick (`MAX_STAND_IN_GROUPS = 254`), so ready background ground in `(octant y = 1)` writes `stencil = g` and **erases an unready foreground building in front of it** in `(octant y = 0)` (`4,148` `in_front_own` pixels on dive in `S25.md` §7.16; `40/60` rows in `cubic_seams_audit.py`), whereas `TASK-S25-20`'s earlier unsealed `u64` sub-block drop (`world.rs:50-53`, `S25.md` §7.12) leaked `333–481` grazing dive `G1` holes across internal `8`-cell planes `[R, M]`.
3. **Standard Forward-Z `f32` precision collapse, uncompacted `vs_quad` draws & `Summary` scalar bottlenecks `[R, M]`:**
   - `Camera::new` (`crates/cav-render/src/camera.rs:58-61`) calls `Mat4::perspective` (`crates/cav-core/src/maths.rs:154`) using standard `[0, 1]` Forward-Z with `near = 0.02 m`: by `1,000 m`, one `f32` depth ULP is **`2.98 m`**, and by `4,500 m` it is **`60.35 m`** (`451 / 1,000` coplanar coarse/fine trials z-fight!) `[M]`. Infinite Reversed-Z (`ndc_z = near / z`) on `Depth32Float`/`Depth32FloatStencil8` gives **`0.091 mm` at `1 km` and `0.460 mm` at `4.5 km`** — **`131,071×` finer** — and supports `6,371 km` planetary horizons without far-plane clipping `[M]`.
   - `world.rs:2714` calls `pass.draw(6 * start..6 * end, 0..1)` across **every resident quad** in the arena (including frustum-culled chunks behind the camera!), running a `12`–`13` iteration storage-buffer binary search (`world_render.wgsl:166-175`) on up to **`3.40M` vertices (`40.8M` buffer loads)** per frame `[R, M]`, and `world_cull.wgsl` lacks the Hierarchical-Z (Hi-Z) occlusion culling promised in `plan/REBUILD.md` §5 `[R]`.
   - `Summary::add_cube` (`summary.rs:170-191`) executes `9` non-constant scalar `f64::sqrt` calls + `1` runtime `3f64.sqrt()`, `axis_means` (`summary.rs:718-723`) runs `90` (`30 × 3`) zero-weight FMA steps on odd orders `7..=15` (`MEAN_TERMS` at `summary.rs:736`), `Summary::carried` (`summary.rs:312`) recomputes `binomial(l, k)` via `1,088` runtime divisions per node despite `const CHOOSE` sitting at `summary.rs:785`, and `Octree::update_with` (`octree.rs:220-256`, `chunk_keys` at `229`) re-searches the **entire world** on a single-piece edit `[R]`.
4. **Placeholder `town` geometry (`crates/cav-sim/src/dev.rs:744-795`) `[R, M]`:**
   `dev::town()` modifies `stress_1e10()` (`dev.rs:745`, setting `world.pitch = 0.1` at `747`) into a `200 m × 200 m` sine-wave slab, one flat box road, and **8 solid cuboids** of `2,400` / `1,920 kg/m³` weighing **`6,144 – 7,680 kg/m²` GFA** (`3.3× – 5.3×` heavier than real masonry/RC buildings in Heeren & Fishman 2019), with zero subterranean strata/tunnels, zero hollow rooms/windows/doors/roofs, and zero multi-level bridges/underpasses `[R, M]`.

### Summary of Architectural Transformations

| Subsystem | Current `origin/main` (`3d626767`) | Ruling Architecture (`TASK-S25-46`–`54`) | Measured Gain `[M]` |
|---|---|---|---|
| LOD `1..11` geometry | `34.14 MB` `Brick` store + per-pixel `frag_depth` ray-march (`fs_brick` + `fs_brick_band`) | Bitwise binary greedy quads (`8 B/quad`, scaled by `pitch * 2^level` in `vs_quad`) in shared `QuadArena` + CCW fix + `Face::Back` cull | **`22.7×–52.1×`** smaller (`1.88 MiB` unsplit / `18.69 MiB` with 8-cell risers vs `34.27 MB`); **100% Early-Z**; **`0%`** sub-block smear (was `49.4%`) |
| CPU greedy mesher | 4 heap `Vec`s (`~57.4 KiB/call`) + scalar nested `32×32` loops (`world.rs:473`) | Thread-local scratch + `u32` `tzcnt`/`tzones` bitwise slice merge | **`24.9×–36.8×`** fewer inner ops; **`0`** warm heap allocs |
| Voxel bodies (`scene.rs`) | Per-leaf `b.cuboid` (`12` tris/leaf) + per-frame `create_buffer_init` (`renderer.rs:467`) | Cached body-local greedy mesh `(body_hash, cut, mode)` + persistent scene buffers | **`3.9×–4.2×`** fewer tris (phase), **`9.3×–109.2×`** (material); **`0`** steady buffer allocs |
| Depth buffer | Forward-Z `[0, 1]` (`near = 0.02 m`, `60.35 m` ULP at `4.5 km`) | Infinite Reversed-Z (`ndc_z = near / z`, `GreaterEqual`, clear `0.0`, ortho + `vs_line` + frustum adapted) | **`32,768×`** finer at `1 km`, **`131,071×`** at `4.5 km` (`Depth32Float`); **`0 / 1,000`** coplanar fights |
| LOD seam transition | 2D `max(\|dx\|, \|dy\|)` + `z`-step + 2D column hash + `depth_near`/`depth_far` passes | Unbroken Pass-1 Fine $L$ (`stencil = 1`) + Pass-2 **3D Spherical $C^1$** Coarse $L+1$ dither (`Stencil == 1` + forward `DepthBiasState`) | Climb pop **`73.22%` $\to$ `2.44%`**; L-corner & sky holes **`0`**; **`-2`** fullscreen passes |
| LOD boundary faces | Culled if neighbour exists in `frame.chunks` (`201` leaked rays) | Culled **iff** 6-neighbour is **drawn at the same LOD level** (watertight risers) | **`201` $\to$ `0`** boundary crack rays (`0` skirt tris needed) |
| Stand-in occlusion | Whole-brick 2D region stencil (`missing = 40` rows) or §7.12 unsealed `u64` drop (`101` dive holes) | `8`-cell split + **conditional `8`-cell risers** + `(plane-(face&1))>>3` + `stand_in_groups` on tight `bit==0` sub-blocks | **`0`** dive holes (`G1 == 0`), **`0`** overlap (`over == 0`), **`0`** missing fg rows |
| GPU world draw & cull | Frustum-only cull + full-arena `vs_quad` draw + 13-step binary search | **64-quad cluster compaction** (`draw_indirect`) + **Two-Phase Reversed-Z Hi-Z** (`textureLoad` `min`-pyramid) | **`16.8×–155.5×`** fewer `vs_quad` vertices; **`0`** binary-search loads; **`0`** Hi-Z holes |
| `Summary` & `Octree` | 9–10 scalar `sqrt`s/leaf, `90` zero FMAs, runtime `binomial` divs, full `chunk_keys` on edit | `2 × f64x4` `vsqrtpd` + exact op order + const `CHOOSE` + table `FIFTH` shift + old∪new AABB `update_with` (**`0`-ULP bit-identical**) | **`2.14×`** Python loop speedup (`0.0` ULP delta); `O(dirty)` edit keys; `c1-s6.txt` exact |
| `dev::town()` | 8 solid boxes (`6,144–7,680 kg/m²`), 1 box road, sine slab (`5,350` chunks, `3.87 MiB`) | `TASK-S24-05` recipe (`0.1 m` pitch): strata + aquifer + `-5 m` tunnel (`-110.8 E`) + underpass & `+5.4 m` bridge (`+79.6 E`) + hollow buildings (`1,217–1,512 kg/m²`) | **`3.3×–5.3×`** realistic mass cut; `34,104` L0 chunks (`26.35 MiB` at `664 B/node`); all 4 `"building 3"` tests kept |

---

## 2. Audit 1 — Greedy Meshing Across All LOD Levels & Voxel Bodies

### 2.1 Codebase Audit of Far-Brick Ray-Marching vs Near-Chunk Quads `[R]`

In `crates/cav-render/src/world.rs`:

- **Level 0 (`chunks`):** `greedy_mesh` (`world.rs:473-648`) emits `RawQuad`s packed by `pack_quads` (`world.rs:303-304`) into `[u32; 2]` (`8` bytes/quad: `word0` packs `plane:6 | a:5 | b:5 | (w-1):5 | (h-1):5 | face:3` where `plane ∈ 0..=32` requires 6 bits; `word1` packs `material:8 | slot:16`) stored in the buddy-allocated `QuadArena` (`MAX_WORLD_QUADS = 6,291,456`, `48 MiB`, `world.rs:97-115`).
- **Levels `1..11` (`bricks`):** `WorldGpu` (`world.rs:1326`) allocates a fixed GPU storage buffer `store` of `MAX_BRICK_SLOTS = 8,192` × `1,042 × u32` = **`34,144,256` bytes (`32.56 MiB`)** plus an `around` neighbour table (`8,192 × 4 × u32 = 131 KiB`, `world.rs:159-180, 1780-1790`). Each brick rasterises its bounding-box front faces (`vs_brick`, `36` vertices) and ray-marches `32³` occupancy bits per pixel in `fs_brick` (`world_render.wgsl:261-428`) and `fs_brick_band` (`world_render.wgsl:491-571`).

This split introduces five structural costs and defects `[R, M]`:

1. **Hardware Early-Z & Hi-Z disabled (`@builtin(frag_depth)`):** Both `fs_brick` (`world_render.wgsl:267`) and `fs_brick_band` (`world_render.wgsl:493`) write `@builtin(frag_depth)`. In D3D12, Vulkan, and Metal (and therefore WebGPU), modifying fragment depth forces **Late-Z**, so every bounding-box pixel of every frustum-visible coarse brick executes the DDA loop even when occluded behind nearer geometry.
2. **Overdraw budget holes (`MAX_BRICK_OVERDRAW = 12.0`):** Because buried coarse bricks still execute `fs_brick`, `choose_bricks` (`world.rs:229-237`, called at `2409`) caps projected screen-area overdraw at `12.0` screenfuls, dropping far bricks and causing the `279` `cut_holes` recorded on `stress-1e10-high-1000-page` (`S25.md` §7.30).
3. **Grazing seam artefacts (`MAX_BURIED_STEPS = 16`):** When a ray enters a brick through a face shared with an occupied neighbour brick, `brick_fragment` walks backwards across up to `16` neighbour cells (`world_render.wgsl:436-489`) to find the exposed face — costing `0.97–1.59 ms` GPU on GTX 1660 SUPER (`S25.md` §7.23) and still leaving `721` dark seam pixels at `3°–5°` grazing angles (`S25.md` §7.20 M1).
4. **Severe material smearing (`[u8; 64]` per `Brick`):** `Brick` (`crates/cav-core/src/voxel/world.rs:598-610`) stores only **one material byte per `8×8×8` sub-block** (`4×4×4 = 64` bytes; `world_common.wgsl:44` `sub_material(base, hit.cell / 8u)`). At `0.1 m` / `0.2 m` pitch, coarse bricks smear materials across `1.6 m`–`6.4 m` blocks, obliterating windows, kerbs, pavements, and roofs (`49.4%` face error on `Rich-town` L3 `[M]`).
5. **Opposite face winding on `-X / -Y / -Z` preventing backface culling (`cull_mode: None`):** `WorldPipelines`'s `chunk` and `quads` pipelines (`world.rs:1206, 1218`) set `cull_mode: None` because `greedy_mesh` (`world.rs:626-642`), `unpack_quad` (`world.rs:319-329`), `vs_chunk` (`world_render.wgsl:140-154`), and `vs_quad` (`world_render.wgsl:185-193`) set `u = (axis + 1) % 3, v = (axis + 2) % 3` and emit `(0,0), (1,0), (1,1), (0,0), (1,1), (0,1)` regardless of `face & 1`. Since `(axis, u, v)` is an even cyclic permutation of `(0, 1, 2)`, $(\mathbf{p}_1 - \mathbf{p}_0) \times (\mathbf{p}_2 - \mathbf{p}_0) = +w h\,\hat{\mathbf{e}}_{\text{axis}}$ on all 6 faces: positive faces (`face = 1, 3, 5`: `+X, +Y, +Z`) wind **CCW** from outside, whereas negative faces (`face = 0, 2, 4`: `-X, -Y, -Z`, outward normal $-\hat{\mathbf{e}}_{\text{axis}}$) wind **CW** from outside `[R]`! Flipping corner winding when `(face & 1u) == 0u` (`(0,0), (0,1), (1,1), (0,0), (1,1), (1,0)`) across `greedy_mesh`, `unpack_quad`, `vs_chunk`, and `vs_quad` makes all 6 faces CCW from outside and unlocks `cull_mode: Some(wgpu::Face::Back)` (`~50%` world triangle setup reduction).

### 2.2 Unified Greedy-Meshed Quads Across Levels `0..11` `[D, M]`

Every coarse LOD brick at level $L \in \{0, \dots, 11\}$ is a `32 × 32 × 32` grid of cells of side $p_L = p_0 \cdot 2^L$, where $2^L$ is an **exact power-of-two exponent increment in IEEE-754 `f32`**. Generating per-cell `32³` material bricks on the background streaming worker pool and meshing them into `QuadArena` unifies all levels `0..11` into `WorldPipelines`'s quad rasterisers:

- **Slot header & quad word layout:**
  - `origins[slot] = vec4<f32>(lo_rel.xyz, pitch * exp2(f32(level)))` (`16` B).
  - `slot_meta[slot]`: `quad_offset: u32`, `quad_count_and_level: u32` (passing `level ∈ 0..11` to `fs_chunk` so `world_render.wgsl:210` evaluates `band(in.level)` instead of hardcoded `band(0u)`, preserving `overlay bands`, `overlay level`, and `gpu_flicker.rs`'s chromaticity level detector!), and `covered_subblocks: vec2<u32>` (`64`-bit stand-in mask; §3.4).
  - `word1` (`u32`): `material:8 | flags_and_adj_sub:8 | reserved:16` (once 64-quad cluster compaction in `TASK-S25-51` passes `slot_id` per cluster instance, `slot:16` in `word1` is freed too, or kept in bits `16..31` during `-48`..`-50` while bits `8..15` carry the 1-bit `is_internal_riser` flag + 6-bit `adj_sub` index for §3.4!).
- **Measured quad counts, GPU memory & material accuracy (`greedy_lod_audit.out.txt`) `[M]`:**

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

Across `8,192` slots, unsplit coarse quads occupy **`1.88 MiB`** (`30` buddy quads/slot) — and even with §3.4's `8`-cell sub-block quad splitting + pre-packed conditional internal `8`-cell risers on every single coarse slot (`299` buddy quads/slot), they occupy **`18.69 MiB`** inside the existing `48.00 MiB` `QuadArena`, retiring the **`34.14 MB` `store` + `0.13 MB` `around` buffers** and reducing coarse material smearing from **`49.4%` to `0.0%`** `[M]`. (`world_march.wgsl` is kept standalone for `gpu_brick_march_matches_the_cpu` until `TASK-S25-13` supersedes it.)

### 2.3 Zero-Allocation Bitwise Binary Greedy Meshing `[S, D, M]`

`greedy_mesh` (`world.rs:473-648`) currently allocates **four heap `Vec`s per call** (`padded: Vec<u8>` = `39,304 B`, `occupied: Vec<u64>` = `9,248 B`, `mask: Vec<u8>` = `1,024 B`, `exposed: Vec<u64>` = `9,248 B` — **`57.4 KiB/call`**) and unpacks exposed faces into scalar `32 × 32` loops `[R]`.

Using a `thread_local!` `MesherScratch` (`0` warm heap allocations), 64-bit padded occupancy columns (`neg_faces = col & !(col << 1)`, `pos_faces = col & !(col >> 1)`), and `u32::trailing_zeros()` (`TZCNT`) + `(row >> a).trailing_ones()` bitwise slice merging per local palette entry cuts inner loop operations by **`24.9×–36.8×`** across all S5 and Rich-town LOD levels (`greedy_lod_audit.out.txt`) `[S, M]`. For `level >= 1` coarse bricks, masking `row` per byte (`0xFFu32 << (8 * sb)`) splits quads cleanly on `8`-cell sub-block boundaries at zero extra branch cost (required for §3.4's `vs_quad` stand-in sub-block culling).

### 2.4 Greedy Meshing & Persistent Caching for Voxel Bodies (`scene.rs` & `renderer.rs`) `[R, D, M]`

In `crates/cav-render/src/scene.rs:640-653`, every voxel-body leaf cube (`cubes.cubes`, capped at `MAX_DRAWN_CUBES = 20,000`) calls `b.cuboid(c, half, ...)` — emitting all 6 faces (`12` triangles = `1,440 B`) including buried interior faces `[R]`. In addition, `crates/cav-render/src/renderer.rs:460-470` calls `device.create_buffer_init` and `device.create_bind_group` for `globals`, `triangles`, and `lines` **every frame** `[R]`.

**Design `[D]`:**
1. **Body-local greedy surface mesh cache:** Keyed by `(body_id, content_hash, octree_cut, colouring_mode)` in body-local space, culling interior faces between adjacent octree leaves and greedy-merging coplanar equal-colour quads (`3.92×–4.21×` triangle cut under phase colouring, **`9.30×–109.18×`** under material colouring, saving `1.29–5.47 MiB` of vertex data per body in `greedy_lod_audit.out.txt` `[M]`).
2. **Preserving wireframe & 2D `Section` semantics:** Keep `box_edges` (`scene.rs:648`) when `MeshOverVoxels` wireframe is active, and keep `inset` per-cell quads (`scene.rs:705` on `cubes.cells`) in 2D plan `Section` views.
3. **Persistent grow-only `SceneBuffers` in `Renderer`:** Replace per-frame `create_buffer_init` (`renderer.rs:460-470`) with persistent `COPY_DST` buffers updated via `queue.write_buffer`.

---

## 3. Audit 2 — Fully 3D Cubic / Spherical LODs, Zero Pop-In & Zero Z-Fighting

### 3.1 Complete Inventory of 2D / Column / Stencil Flaws in `origin/main` `[R]`

| # | File & Lines | Current Code (`origin/main`) | 3D Failure Mode |
|---|---|---|---|
| 1 | `crates/cav-sim/src/world/clipmap.rs:218-226` | `seam_alpha`: `across = (offset.x.abs().max(offset.y.abs()) / finer_side - d0) / w`; steps discontinuously to `0` or `1` when `(offset.z.abs() / finer_side) >= d0 + w` | **`73.22%` single-frame ring pop** during vertical climb/dive (`Space`/`Shift`); breaks axis symmetry (`1.0` error) on cube-sphere planets `[M]`. |
| 2 | `crates/cav-render/src/world_render.wgsl:518-534` | `fade_alpha` uses 2D `column = ...xy`; `cell_threshold` hashes `(c.x + 32u * c.y)` **ignoring `c.z`** (`TASK-S25-27`) | 1-cell vertical stripes up every building wall / cliff; horizontal stripes on `±X`, `±Y` planet faces. |
| 3 | `crates/cav-sim/src/world/clipmap.rs:288-293` | `level_count_with`: `short_of_band` checks `extent.lo.x`, `hi.x`, `lo.y`, `hi.y` **without `lo.z`, `hi.z`** | Tall vertical towers, deep shafts, or spherical planets stop adding coarse levels prematurely along `Z`. |
| 4 | `crates/cav-render/src/world.rs:2494-2510` & `world_render.wgsl:356, 370` | `in_band` and `band_march_limit` check only `(x, y)` horizontal band reach | Coarse/fine bricks straddling the vertical cap `|dz| ∈ [d0, d0 + w]` skip the cross-fade pass, causing hard vertical pops. |
| 5 | `crates/cav-render/src/world.rs:1010-1018` | `around` passes a neighbour chunk to `greedy_mesh` whenever `frame.chunks.contains_key(&nb)` | If `nb` is resident (for tower reads or awaiting handover) while **outside** the drawn L0 set, `greedy_mesh` culls the outer riser of the drawn L0 chunk, opening **`201` / `1,600` T-junction crack rays** (`cubic_seams_audit.out.txt`) `[M]`. |
| 6 | `crates/cav-render/src/world.rs:58-64` & `clipmap.rs:390-508` | `stand_in_groups`: assigns 1 of `254` 2D stencil IDs per whole coarse stand-in brick | Ready background ground (`38 m`) writes `stencil = g`, erasing an unready foreground building (`20 m`) in the same coarse brick (`4,148` pixels on dive, `S25.md` §7.16) `[R, M]`. |
| 7 | `crates/cav-sim/src/world/local.rs:71-78` & `summary.rs:369` | `LocalRead` / `Summary::difference` assume flight tube axis is world `+Z` (`line: [x, y]`) | Exact on flat `Patch` / `Plane` worlds; on `BaseSpec::Sphere` (`TASK-S24-04`), off-pole towers drop radially along $-\hat{\mathbf{r}}$, requiring `turn_fourth` / `turn_fifth` (`crates/cav-core/src/voxel/turn.rs:55, 77`) into the tower's local radial frame. |

### 3.2 Watertight Solid Voxel Boundary Theorem `[D, M]`

Let $U_L \subset \mathbb{R}^3$ be the union of solid voxel cubes in the slots *actually drawn* at LOD level $L$. If `greedy_mesh` culls an interior face on $\partial B$ shared with 6-neighbour $B'$ **if and only if** $B'$ is *also drawn in the active cut at the same level $L$*, then $\partial U_L$ is a **closed, orientable 2-manifold boundary** ($\partial(\partial U_L) = \emptyset$). At any step from level $L$ to level $L+1$, both $U_L$ and $U_{L+1}$ retain their full vertical/horizontal boundary risers on the step plane, closing **100% of T-junction cracks (`201` leaked rays $\to$ `0` in `cubic_seams_audit.out.txt`)** across arbitrary 3D caves, tunnels, bridges, and hollow buildings without heightfield skirts `[M]`.

### 3.3 Watertight Two-Pass 3D Spherical $C^1$ Seam Overlay (Why Complementary `discard` Fails & How Stencil + Forward DepthBias Solves It) `[D, M]`

**Why complementary `discard` breaks `G1` on greedy-meshed shells (`cubic_seams_audit.out.txt` §2C) `[M]`:**
Greedy-meshed bricks are *hollow surface shells* whose interior faces between adjacent solid cells are culled. Consider a solid L-corner in the seam band where coarse cell $C_1 = [0,1]^3$ is half-filled in Fine $L$ ($x \in [0.5, 1.0]$ solid, $x \in [0, 0.5)$ street air) while $C_2 = [0,1]\times[1,2]\times[0,1]$ behind it is 100% solid in both Fine $L$ and Coarse $L+1$. Coarse $L+1$ sees both $C_1$ and $C_2$ occupied and culls its internal face at $y = 1$. If Fine $L$ and Coarse $L+1$ use complementary `discard` ($\tau < \alpha$ vs $\tau \ge \alpha$), then whenever $\tau(C_1) \ge \alpha$ and $\tau(C_2) < \alpha$ (`2,475 / 10,000` trials at $\alpha = 0.5$ `[M]`), a ray at $x = 0.25$ sees Coarse $L+1$ `discard` its $y = 0$ front face on $C_1$, sees Fine $L$ `discard` its $y = 1$ front wall on $C_2$, finds no Coarse $L+1$ face at $y = 1$, and has the $y = 2$ back wall culled by `Face::Back` — **punching a hole straight through a solid building into sky (`G1 > 0`)**! Furthermore, dithering Coarse $L+1$ without a stencil guard where its conservative `+1`-cell surplus overhangs sky notches the silhouette (`5,015 / 10,000` trials `[M]`, matching `S25.md` §7.21's `gpu_the_band_is_drawn_only_over_what_is_drawn` failure).

**The Watertight Two-Pass 3D Spherical Seam Design `[D, M]`:**

1. **Isotropic 3D Spherical $C^1$ Fade & `SEAM_SNAP` Containment Proof:**
   $$\tilde{r}(\mathbf{p}) = \frac{\|\mathbf{p}_{\text{coarse}} - \mathbf{c}_{\text{cam}}\|_2}{s_L}, \qquad t = \operatorname{clamp}\!\left(\frac{\tilde{r} - d_0}{w},\; 0,\; 1\right), \qquad \alpha(\mathbf{p}) = t^2(3 - 2t)$$
   with $d_0 = 11.4, w = 1.6$ ($d_0 + w = 13.0$), `RING_N = 16`, `SEAM_SNAP = 3`. Because $\|\mathbf{c}_{\text{cam}} - \mathbf{c}_{\text{snap}}\|_\infty \le 3\,s_L$, every point with $\|\mathbf{p} - \mathbf{c}_{\text{cam}}\|_2 \le 13.0\,s_L$ satisfies $\|\mathbf{p} - \mathbf{c}_{\text{snap}}\|_\infty \le (3.0 + 13.0)\,s_L = 16.0\,s_L = \text{RING\_N}\cdot s_L$ on **all three axes $(x, y, z)$** (`max |coord| = 15.873 <= 16.0` in `cubic_seams_audit.out.txt` `[M]`). Both `clipmap::level_count_with` (`clipmap.rs:288-293`) and `in_band` (`world.rs:2494-2510`) are updated to include `z`.
2. **Pass 1 — Unbroken Fine $L$ + Non-Band Coarse $L+1$ (`0` `discard`, 100% Early-Z):**
   - Draw Fine $L$ **completely unbroken (`0` `discard`)** out to $\tilde{r} \le d_0 + w$ (plus Coarse $L+1$ beyond the band), with `cull_mode: Some(Face::Back)`, Reversed-Z `depth_compare: GreaterEqual`, `depth_write_enabled: true`, and writing **`stencil_Aspect = 1`** (`STAND_IN_SEAM_BIT = 0x80` or `ref = 1` once stand-in groups are scoped separately).
   - Because Fine $L$ never calls `discard`, **every opaque surface in the world is 100% sealed in Pass 1 (`0` L-corner holes, `G1 == 0`)** at full hardware Early-Z speed!
3. **Pass 2 — Coarse $L+1$ Band Overlay (`StencilCompare::Equal` + Forward Reversed-Z `DepthBiasState`):**
   - Draw **only** Coarse $L+1$'s band-straddling quads ($\tilde{r} \in [d_0, d_0 + w]$) using 3D coarse-cell `pcg3d(q_coarse, level + 1)`:
     - If $\tau(\mathbf{q}_{\text{coarse}}) \ge \alpha(\mathbf{p}_{\text{coarse}})$, `discard` — leaving Pass 1's unbroken Fine $L$ pixel untouched!
     - **`StencilCompare::Equal` (`mask = SEAM_BIT`, `pass_op: Keep`)**: rejects every pixel where Pass 1 left sky (`stencil == 0`), guaranteeing **`0` sky-overhang silhouette notches** (`gpu_the_band_is_drawn_only_over_what_is_drawn` holds without `depth_near` or `depth_far` fullscreen passes!).
     - **Forward Reversed-Z `DepthBiasState { constant: 2, slope_scale: 1.5, clamp: 1e-4 }`**: because conservative occupancy satisfies $U_L \subseteq U_{L+1}$, every front-facing ray hits $U_{L+1}$ at $z_{L+1} \le z_L$. Where $z_{L+1} < z_L$, Coarse $L+1$ naturally has larger Reversed-Z `ndc_z`; where $z_{L+1} == z_L$ (coplanar flat ground or wall), positive bias `+2` ULPs in Reversed-Z nudges Coarse $L+1$ slightly closer so it cleanly overwrites Fine $L$ with **`0` z-fighting**, while `clamp: 1e-4` prevents it from bleeding through genuinely nearer foreground buildings/bridges!
     - At $\tilde{r} = d_0$, $\alpha = 0$ (`100%` Fine $L$); at $\tilde{r} = d_0 + w$, $\alpha = 1$ (`100%` Coarse $L+1$ across every `stencil == 1` world pixel), satisfying **`SE1` (`gpu_ring_seams_are_hidden` $\le 0.5\times$)** smoothly across all 3D directions `[M]`.

**Measured 3D Seam Smoothness & Watertightness (`cubic_seams_audit.out.txt`) `[M]`:**

| Seam Design | Max 1 m Climb Flip % | Axis Asymmetry | $h=40\text{ m}$ Inner Dither % | L-Corner Holes (`/10k`) | Sky Notches (`/10k`) |
|---|---:|---:|---:|---:|---:|
| Current 2D `max(\|dx\|, \|dy\|)` + `z`-step | `73.22%` | `1.000e+00` | `0.00%` | — | — |
| 3D Chebyshev `max(\|dx\|, \|dy\|, \|dz\|)` | `13.66%` | `0.000e+00` | `100.00%` | — | — |
| Complementary `discard` (no stencil) | `2.44%` | `3.331e-15` | `7.90%` | `2,475` (FAIL) | `5,015` (FAIL) |
| **Pass-1 Unbroken Fine + Pass-2 `Stencil==1` 3D Spherical $C^1$** | **`2.44%`** | **`3.331e-15`** | **`7.90%`** | **`0`** | **`0`** |

### 3.4 Sealed 3D `u64` Sub-Block Stand-Ins (Solving Both `S25.md` §7.12 Failures & §7.16 Foreground Erasure) `[R, D, M]`

`TASK-S25-20` (`world.rs:50-53`, `docs/slices/S25.md:803-815` §7.12) previously tested a naive 64-bit `4×4×4` sub-block stand-in drop on ray-marched bricks and encountered two failure modes:
1. **`333–481` grazing dive `G1` holes:** When a coarse brick is greedy-meshed whole as a ready brick before later becoming a retired stand-in (`world.rs:2268`), internal faces across the `8`-cell sub-block planes (`x, y, z ∈ {8, 16, 24}`) are culled. Dropping ready sub-block $S_0$ (`bit = 1`, fine height `10`) next to unready sub-block $S_1$ (`bit = 0`, conservative coarse height `11`) leaves $S_1$'s `x = 8` side open (`101` leaked rays in `cubic_seams_audit.out.txt` §2D `[M]`).
2. **`36,282` diagonal overlap pixels (`over`):** Unready sub-block $S_1$'s `+1`-cell coarser ground projected diagonally in front of adjacent ready sub-block $S_0$'s finer ground, and within a partially-ready `8³` sub-block (`L >= 3`) coarse geometry overlapped ready L0 chunks inside $S_1$.

**The Complete Sealed 3D Sub-Block Architecture (`TASK-S25-50`) `[D, M]`:**

1. **8-Cell Sub-Block Quad Splitting on All Coarse Bricks (`level >= 1`):** Because any ready coarse brick can become a retired stand-in on a subsequent frame (`world.rs:2268`), the bitwise mesher splits `level >= 1` quads along `8`-cell boundaries (`0, 8, 16, 24`) so every coarse quad belongs to a **single** `(sx, sy, sz) ∈ {0..3}³` sub-block (L0 chunks never stand in for finer levels and remain unsplit).
2. **Exact Owning-Cell Sub-Block Index (`0..=63`, Zero Shift UB):** In `pack_quads` (`world.rs:303`), positive faces (`(face & 1u) == 1u`) store `plane = slice + 1 ∈ 1..=32` (`32 >> 3 == 4`, which would produce bit `79 >= 64`!). The solid cell owning the quad along `axis = face / 2u` is **`cell_axis = plane - (face & 1u) ∈ 0..=31`**, giving:
   ```wgsl
   let pos = face & 1u;
   var own_cell = vec3<u32>(0u);
   own_cell[axis] = plane - pos;
   own_cell[(axis + 1u) % 3u] = a;
   own_cell[(axis + 2u) % 3u] = b;
   let own_sub = (own_cell.x >> 3u) + 4u * (own_cell.y >> 3u) + 16u * (own_cell.z >> 3u); // strictly 0..63!
   ```
   Verified across all `6 × 32 × 32 × 32` coordinates in `cubic_seams_audit.out.txt`: `fixed_max_bit == 63` (vs `79` without `- pos`) `[M]`.
3. **Conditional Internal `8`-Cell Sub-Block Risers (`0` Ready Overdraw, `0` §7.12 Dive Holes):**
   On internal `8`-cell planes `slice ∈ {7, 8, 15, 16, 23, 24}` where both `here` (in `own_sub`) and `beyond` (in `adj_sub`) are solid, the bitwise mesher emits conditional `8×8` riser quads with `is_internal_riser = 1` and `adj_sub: 6-bit` packed into `word1[8..15]`:
   - When the brick draws as **ready** (`covered_subblocks == 0`): `is_internal_riser == 1` evaluates `bit(own_sub) == 0 && bit(adj_sub) == 0` $\implies$ `vs_quad` collapses the quad to degenerate clip `(2, 2, 2, 1)` (**`0` fragment cost when ready!**).
   - When the brick draws as a **stand-in**: exterior quads keep `bit(own_sub) == 0`; internal risers keep **`bit(own_sub) == 0 && bit(adj_sub) == 1`** — dynamically sealing every exposed wall between kept $S_1$ and dropped $S_0$ (`101` grazing dive holes $\to$ **`0` holes** in `cubic_seams_audit.out.txt` `[M]`)!
4. **Tightening `stand_in_groups` to Active (`bit == 0`) Sub-Block AABBs (`over == 0` AND Foreground Kept):**
   Instead of discarding §7.16's region stencil on partially-ready sub-blocks, compute `clipmap::stand_in_groups` (`stencil` bits `0..6`, `0..126` groups, reserving bit `7` = `0x80` for §3.3's `SEAM_BIT`!) over the **tight bounding boxes of unready (`bit == 0`) `8³` sub-blocks** rather than the whole `32³` coarse brick:
   - Ready chunks in completed sibling sub-blocks (`bit == 1`, e.g. background ground at `38 m` in `y = 1`) **do not overlap** the unready foreground sub-block's box (`bit == 0`, building at `20 m` in `y = 0`, since touching boxes do not overlap, `S25.md:963`), so background ground gets `group = 0` and **never erases the foreground building** (`missing_fg_building`: `40` rows $\to$ **`0` rows** `[M]`)!
   - Meanwhile, any ready fine chunk *inside* a partially-ready `8³` sub-block (`bit == 0` at $L \ge 3$) still shares that sub-block's stencil group, holding `gpu_no_stand_in_over_what_is_ready`'s **`over == 0` and `missing == 0` criteria 100% unchanged**!

---

## 4. Audit 3 — Rendering & Octree Optimisations

### 4.1 Infinite Reversed-Z `f32` Projection & Full Pipeline Adaptation `[R, S, D, M]`

`Camera::new` (`crates/cav-render/src/camera.rs:58-61`) currently calls `Mat4::perspective` (`crates/cav-core/src/maths.rs:154`) with standard `[0, 1]` Forward-Z (`near = 0.02 m, far = 5_000 m`), where `1.0 - near / z` suffers catastrophic float32 mantissa cancellation (`2.98 m` per ULP at `1 km`, **`60.35 m` per ULP at `4.5 km`**, `451 / 1,000` coplanar fights in `render_octree_opt_audit.out.txt` `[M]`).

Switching to **Infinite Reversed-Z** (`ndc_z = near / z`, `CompareFunction::GreaterEqual`, `LoadOp::Clear(0.0)`) on `Depth32Float` / `Depth32FloatStencil8` yields **`0.091 mm` at `1 km` (`32,768×` finer)**, **`0.460 mm` at `4.5 km` (`131,071×` finer)**, and **`0.45 m` at `6,371 km` planetary horizon** (`0 / 1,000` biased coplanar fights `[M]`). Four coupled subsystems in `cav-core` / `cav-render` **must** be updated in lockstep (`TASK-S25-47`):

1. **Thick-line near-plane clipping in `crates/cav-render/src/shaders.wgsl:70-79` (`vs_line`):**
   Currently `vs_line` clips against `a.z < 0.0`. Under Infinite Reversed-Z, $z_{\text{clip}} = +n > 0$ is constant for *every* vertex (even behind the camera where $w_{\text{clip}} = -z_{\text{eye}} \le 0$!), so `a.z < 0.0` is never true and `a.xy / a.w` divides by negative/zero `w`! Under Reversed-Z, the near plane $-z_{\text{eye}} \ge n$ is $z_{\text{clip}} \le w_{\text{clip}}$, i.e. **`da = a.w - a.z >= 0.0`**: reject when `da < 0.0 && db < 0.0`, and clip against $w - z = 0$ with `t = da / (da - db)`.
2. **Reversed-Z `Mat4::orthographic` (`crates/cav-core/src/maths.rs:171`, `camera.rs:66`):**
   Flip orthographic depth mapping from `near -> 0, far -> 1` to **`near -> 1, far -> 0`** (`m[2][2] = 1.0 / (far - near)` negated to `1.0 / (near - far)` and `m[3][2] = far / (far - near)`) so orthographic plan/elevation/section views and `gpu_the_seams_dither_does_not_crawl` match `GreaterEqual` + clear `0.0`.
3. **Degenerate infinite-far plane guard in `frustum_planes` (`crates/cav-render/src/world.rs:768-780`):**
   Under $P_{\text{rev}} \cdot V$, row `r2` is `[0, 0, 0, n]` (`0·x + n >= 0`, the infinite far plane) while `add(r3, r2, -1.0)` becomes the near plane. Normalising `r2` by `.max(1e-300)` produces `n / 1e-300 ≈ 2e298`, which overflows to **`f32::INFINITY`** when cast to `f32` at `world.rs:2198` (violating `world_common.wgsl:67`). Fix: when `norm_sq < 1e-20`, output `[0.0, 0.0, 0.0, 1.0]` (`0·x + 1 >= 0`, finite and trivially satisfied).
4. **Core WebGPU `Depth24PlusStencil8` browser fallback (`crates/cav-render/src/renderer.rs:23-29`, `crates/cav-gpu/src/lib.rs:28`):**
   Native adapters and browsers supporting `DEPTH32FLOAT_STENCIL8` (`cav_gpu::wanted_features`) use `Depth32FloatStencil8`, where `WL-R1`'s $\Delta z \le 1.25 \times 10^{-7}\,z$ holds across all scales. Where an adapter lacks `DEPTH32FLOAT_STENCIL8` and falls back to fixed-point `unorm24` (`Depth24PlusStencil8`, uniform $2^{-24}$ step across `[0, 1]`), $n / z$ has no floating-point exponent gain near `0.0` and underflows to `0.0` (sky) once $z > 2^{24} n \approx 335\text{ km}$. Therefore `WL-R1`'s float precision bound is scoped to `Depth32Float` / `Depth32FloatStencil8`, and when `depth_format == Depth24PlusStencil8`, `Camera` scales `near = max(0.02, camera_altitude * 1e-4)` on planetary scenes so $n / z \ge 10^{-4} \gg 2^{-24}$ never underflows to sky.

### 4.2 64-Quad Cluster Compaction & Two-Phase Reversed-Z Hi-Z Occlusion Culling `[R, S, D, M]`

1. **64-Quad Cluster Compaction (`world.rs:2714`, `world_cull.wgsl`):**
   Replacing `pass.draw(6 * start..6 * end, 0..1)` (which runs `vs_quad` + a 13-step binary search on **all resident quads** including culled hinter-camera chunks) with `world_cull.wgsl` `atomicAdd(&draw_args.instance_count, cluster_count)` (`vertex_count = 384`, `64` quads/instance) + `O(1)` `visible_clusters[instance_index]` lookup launches **`0` vertices** for culled slots and **`0` binary-search buffer loads** (`16.80×–155.51×` fewer `vs_quad` vertices in `render_octree_opt_audit.out.txt` `[M]`).
2. **Two-Phase Reversed-Z Hi-Z Pyramid (`r32float` Unfilterable `textureLoad` + Cold/Near/Off-Screen Bypass):**
   - **Core WebGPU `r32float` binding rule:** Core WebGPU (without optional `float32-filterable`) forbids `filtering` samplers on `r32float`. All Hi-Z mip views bind as `TextureSampleType::Float { filterable: false }` and compute `min` via integer **`textureLoad`** (`2×2` footprint in `world_cull`, `2×2` / `3×2` / `2×3` / `3×3` odd-border-inclusive `min` during mip generation).
   - **Phase-1 Safety Bypass (`SPIN` / `DIVE_TURN` / Cold Start):** Phase 1 tests frustum-visible slots against `prev_hiz_tex` via `prev_view_proj`, **except** a slot bypasses Phase-1 Hi-Z rejection (is marked Phase-1 visible immediately) whenever:
     1. `prev_hiz_valid == false` (frame 0, viewport resize, scene load, or camera cut), **or**
     2. Any of the slot AABB's 8 corners in `prev_view_proj` has **`clip_prev.w <= near`** (behind or straddling the previous camera's near plane during `360°/s` `SPIN` or `DIVE_TURN`), **or**
     3. The projected `prev_view_proj` AABB extends outside `[0, 1]^2` UV (disoccluded at screen borders during camera pan/turn).
   - **Phase-2 Disocclusion Rescue:** After Pass 1a draws Phase-1 visible clusters and builds `curr_hiz_tex` from Pass 1a's resolved `min`-depth, Phase 2 re-tests Phase-1 Hi-Z-rejected candidates against `curr_hiz_tex` (`curr_view_proj`) and draws newly disoccluded clusters in Pass 1b before refreshing `curr_hiz_tex` for next frame — guaranteeing **`0` false-cull disocclusion holes** (vs `1` hole in the 1-phase control in `render_octree_opt_audit.out.txt` `[M]`).

### 4.3 `0`-ULP Bit-Identical `Summary` SIMD/Unroll & Old∪New AABB `Octree::update_with` `[R, D, M]`

Because `crates/cav-sim/tests/short_scenes.rs:4-15` pins exact channel bits against `c1-s6.txt` on 28 scenes including `stress-1e10` and `building`, every `Summary` and `Octree` optimisation must preserve **exact `0`-ULP IEEE-754 bit identity**:

1. **Preserving Exact IEEE-754 Association Order in `Summary::add_cube` (`summary.rs:170-191`) `[R, M]`:**
   - **Floating-point reassociation trap (`M1`):** Reassociating `5.0 * d2 * h2 / 6.0` into `d2 * (5.0 * h2 / 6.0)` or sequential `power *= far` into tree powers `w * f_k` introduces `1`-ULP (`1.66e-16`) rounding drift! Keeping exact left-to-right `5.0 * d2 * h2 / 6.0` and sequential `power *= far` while pre-folding `const SQRT_3: f64` and evaluating the 8 odd Cauchy–Schwarz square roots (`k = 1, 3, 5, 7, 9, 11, 13, 15`) via IEEE-754 `< 0.5`-ULP-exact SIMD `sqrt` (`_mm256_sqrt_pd` / `_mm_sqrt_pd` on `x86_64`, `vsqrtq_f64` on `aarch64`, `#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]` `f64x2_sqrt` on SIMD wasm, and scalar `f64::sqrt` fallback otherwise) achieves **`bit_delta == 0.0` (`0` ULPs)** and a **`2.14×` Python scalar-loop speedup** before SIMD (`render_octree_opt_audit.out.txt` `[M]`).
   - **Skipping `90` zero-weight FMAs in `axis_means` (`summary.rs:718-723`):** `MEAN_TERMS` (`summary.rs:736`) already zeroes weights for odd `n > 5` (`n = 7, 9, 11, 13, 15`), yet the loop `for j in (0..17).step_by(2) { for n in j..17 { ... } }` still executes **`30` `(n, j)` pairs × `3` axes = `90` zero-weight FMA iterations** per leaf cube (`0.0 + 0.0 * power == 0.0`, so skipping odd `n > 5` is `0`-ULP exact).
2. **Zero-Division `Summary::carried` & Table-Driven `Summary::shifted` (`summary.rs:256-315`) `[R, D]`:**
   - Replace `binomial(l, k)` (`152` calls = `1,088` runtime `f64` divisions per node at `summary.rs:312`) with `CHOOSE[l][k]` (`summary.rs:785`, exact `f64` integers $\le 12{,}870$).
   - Hoist `if self.is_empty() { return out; }` (`summary.rs:293`) above the fourth/fifth loops and replace the `21 × 31 × 5` bitmask + `self.raw(&rest[..n])` dispatch (`summary.rs:277-289`) with a `const` index table in identical mask order `1..32`.
3. **Old ∪ New AABB-Scoped `Octree::update_with` (`crates/cav-sim/src/world/octree.rs:220-256`) `[R, D]`:**
   - Currently `Octree::update_with` calls full-world `chunk_keys(world, cancelled)` at `octree.rs:229`. Scoping `chunk_keys_within` to the **union of pre-edit (old) and post-edit (new) AABBs** of all added, moved, resized, or deleted pieces (falling back to full `chunk_keys` if `world.base` or `world.grid` changed) ensures shrunk/moved/deleted pieces drop stale keys (`Remade.gone`) identically to full `chunk_keys` while cutting `world.reaches` evaluations on local edits from `O(N_{\text{world}})` to `O(N_{\text{dirty}})`.

---

## 5. Audit 4 — Upgrading `town` Into a Rich Multi-Material 3D Voxel Town

### 5.1 Complete Audit of `town` References & Test Contracts `[R]`

| Test / File | Exact Current Code / Invariant on `town` | How `TASK-S25-53` Honours It |
|---|---|---|
| `crates/cav-sim/src/dev.rs:744-795` & `tests/short_scenes.rs:30-32` | **`dev::town()` calls `stress_1e10()` (`dev.rs:745`)** and overrides `world.pitch = 0.1` (`747`) and `tolerance = 1e-2` (`751`). `short_scenes.rs` excludes `town` (`3.4 s`) **but includes `stress-1e10`** (`c1-s6.txt`). | Leave `dev::stress_1e10()` **100% untouched** (`0` bit changes on `c1-s6.txt`) and rewrite `dev::town()` independently at **`world.pitch = 0.1` (`10 cm` voxels)** (`dev::s5_town()` retained if needed for historical S5 A/B benchmarks). |
| `crates/cav-sim/src/dev.rs:958` (`the_s1_scene_files_are_their_builders`) | Asserts `scenes/dev/town.ron` matches `dev::town()` (`S4_SCENES` at `dev.rs:798`). | Regenerate `scenes/dev/town.ron` from `dev::town()`. |
| `crates/cav/src/bench.rs:604-621` & `crates/cav-app/tests/editor/s25.rs:49-71` | `the_read_bench_s_edit_moves_the_named_box_two_metres` (`bench.rs:604`) looks up `"building 3"` in `world.pieces` and matches **`PieceKind::Box { centre, .. }` (`_ => unreachable!("a box")`)**; `s25.rs:49-71` casts rays `5 cm` below and `5 cm` above `hi[2]` at `(mid_x, mid_y)`. | Keep `"building 3"`'s outer envelope as an explicit **`PieceKind::Box` entry in `world.pieces`** (with solid parapet/roof slab at `(mid_x, mid_y, hi[2])`), while interior room/window carving applies around its preserved structural zones! |
| `crates/cav-app/tests/editor/s20.rs:2796-2820` (`slow_walk_through_town_hits_a_wall_and_noclip_passes`) | Starts `6 m` west of `"building 3"` (`face - 6.0`), asserts ground `z_top ∈ (-0.6, 0.0)` on an **exact `0.1 m` (`10 cm`) voxel boundary** (`s20.rs:2802`), walks to `face`, slides south to `y < mid_y - 2.0`, flies `noclip` east to **`x > face + 2.0 m` (`z ≈ 2.0 m`)**, asserts **`in_matter(&rig) == true`**, turns `noclip` off, and asserts walker lifts to **`hi[2]`**! | Keep `world.pitch = 0.1` (`10 cm`), place terrain/plaza west of `"building 3"` at `z_top ∈ [-0.4, -0.1] m`, keep `"building 3"`'s west wall solid around `mid_y`, and include a **`1.8 m × 1.8 m` solid masonry lift/service pier** at `x ∈ [face + 2.0, face + 3.8], y ∈ [mid_y - 3.4, mid_y - 1.6]` rising continuously to `hi[2]` (`sw_noclip_core_to_roof = True`, while the rest of `"building 3"` is `84.0%` hollow rooms at `1,512 kg/m²` GFA `[M]`)! |
| `crates/cav-app/tests/editor/s20.rs:3212-3235` (`slow_a_walker_step_in_town_is_timed`) | Starts walking at **`[lo[0] - 20.0, mid_y, 2.0]`** (`20 m` west of `"building 3"`) and asserts unobstructed ground travel all the way to `lo[0]`. | Keep a **`>= 22 m` unobstructed paved civic plaza / boulevard** west of `"building 3"` (`[lo[0] - 22.0, lo[0]] × [lo[1], hi[1]]`) free of kerbs/steps taller than `10 cm`, walls, or trees. |
| `crates/cav-app/src/occupancy.rs:573, 705-728` (`TASK-S25-31`) | `the_walk_is_what_s20_s_was_on_its_scripted_tasks` replays `tests/fixtures/s20_walk_trace.txt` (recorded at `d825c9e` on S5's `town`), and `Matter::world_region` currently treats all world pieces as solid (`S25.md` §7.33). | Point `occupancy.rs`'s historical `d825c9e` fixture test (`573, 713`) at `dev::s5_town()` (never regenerating `s20_walk_trace.txt`), and update `Matter::world_region` to clear `WorldSpec.recipe` / `PieceOp::Carve` air openings so `0.6 m` walkers enter doorways, rooms, and the underpass! |
| `crates/cav-sim/src/world/walk/tests.rs:563` & `rings.rs:74-96` | `walk/tests.rs:563` asserts `tree.level(0).len() == 5350`; `RINGS` (`rings.rs:74-96`) stores dimensionless `sides` (`17.8..`) tuned for `R1` (`1.0×` $\le \tau$, `0.5×` & `1/3×` $> \tau$). | Update `walk/tests.rs:563` to the new deterministic L0 chunk count (`~34,104` at `0.1 m` pitch) and re-verify `RINGS` dimensionless `sides` so `R1` holds at `1.0×` and fails its `0.5×`/`1/3×` controls. |

### 5.2 Multi-Material 3D `town` Architecture (`0.1 m` Pitch on `TASK-S24-05`'s Recipe) `[S, D, M]`

`WorldSpec` (`crates/cav-sim/src/world.rs:59, 70`) currently caps `pieces` at `MAX_PIECES = 256` additive `Box`/`Terrain` shapes. Built on **`TASK-S24-05`** (`WorldSpec.recipe` + subtractive room/tunnel carving), the upgraded `town` (`224 m × 224 m` at **`0.1 m` (`10 cm`) pitch**, $z \in [-16.0\text{ m}, +22.4\text{ m}]$) models four realistic 3D layers:

1. **Subterranean Geology, Aquifer & Bored Tunnel ($z \in [-16.0\text{ m}, 0\text{ m}]$):** Granite bedrock ($\rho = 2{,}650\text{ kg/m}^3$), bedded limestone ($2{,}450\text{ kg/m}^3$), gravel water-table aquifer ($2{,}000\text{ kg/m}^3$), clay subsoil ($1{,}900\text{ kg/m}^3$), and a **`4.0 m × 4.0 m` RC-lined utility/metro tunnel** at $z \in [-7.0, -3.0]\text{ m}$ producing a **`-110.82 E`** street-level `Gamma_zz` void signature (`town_upgrade_audit.out.txt` `[M]`).
2. **True 3D Street Grid, Sunken Underpass & `+5.4 m` Bridge:** Asphalt carriageways (`2,300 kg/m³`), `10 cm` granite kerbs (`2,650 kg/m³`), paved footways (`2,200 kg/m³`), garden walls, street trees, a **`>= 22 m` clear western plaza** before `"building 3"`, and an east–west **sunken underpass ($z = -2.8\text{ m}$) crossed overhead by a north–south RC bridge ($z = +5.0 \dots +5.8\text{ m}$, `+79.61 E`)** — giving **3 distinct solid vertical intervals separated by air** at `(0, 0)` `[M]`.
3. **12 Hollow Multi-Storey Buildings (`0.1 m` Voxel Detail):** Concrete foundations & cellars, `0.4 m` (`4`-voxel) brick/RC exterior walls, `0.2 m` (`2`-voxel) floor slabs & partitions, `10 cm` window sills/reveals, street doorways, stepped stairwells, pitched clay-tile & flat parapet roofs, and `"building 3"`'s `PieceKind::Box` envelope + `1.8 m × 1.8 m` SW masonry lift pier.

**Measured Mass Realism & `664 B/node` Octree Budgets (`town_upgrade_audit.out.txt`) `[S, M]`:**

| Building (`0.1 m` pitch) | S5 Solid (t) | S5 `kg/m²` | Hollow 3D (t) | 3D `kg/m²` GFA | Interior Air % | Mass Cut |
|---|---:|---:|---:|---:|---:|---:|
| `building 1` (brick terrace + cellar, pitched roof) | `3,538.9` | `6,144` | **`1,072.1`** | **`1,396`** | `82.8%` | **`3.30×`** |
| `building 3` (`PieceKind::Box` office + SW pier, parapet) | `7,465.0` | `7,680` | **`1,959.7`** | **`1,512`** | `84.0%` | **`3.81×`** |
| `building 6` (5-storey RC corner block + cellar) | `12,288.0` | `7,680` | **`2,336.4`** | **`1,217`** | `85.2%` | **`5.26×`** |

- **Octree & RAM Footprint (`Summary = 624 B`, `Octree::NODE_BYTES = 664 B` since `TASK-S25-16`):** S5 `town` (`5,350` L0 chunks, `6,115` nodes) uses **`3.87 MiB`**; upgraded `224 m × 224 m × 16 m` `town` at **`0.1 m` pitch** uses **`34,104` L0 chunks** (`26.0%` of `MAX_READ_CHUNKS_WHOLE = 131,072`) and **`41,607` octree nodes (`26.35 MiB`**, `23.1%` of `MAX_WORLD_NODES = 180,000`) `[M]`.

---

## 6. Ordered Task Split, Intermediate `main` Green Sequencing & Exit Controls

Because each task merges to `main` in its own PR (`docs/slices/S25.md` §8), **intermediate `main` green sequencing across `TASK-S25-48`..`-50` is mandatory (`M4`)**:
- In **`TASK-S25-48`**, when `fs_brick` and `fs_brick_band` are retired in favour of unified all-level quads, `-48` **ports the existing 2D column band dither (`quads_band` + `depth_near`) and keeps `quads_stand_in`'s existing `stand_in_groups` region stencil** on the unified quad pipelines (`band(in.level)` in `fs_chunk`). Thus `SE1` (`gpu_ring_seams_are_hidden`), `gpu_the_seams_dither_does_not_crawl`, `gpu_the_band_is_drawn_only_over_what_is_drawn`, and `gpu_no_stand_in_over_what_is_ready` stay **100% green on `main`** when `-48` lands!
- **`TASK-S25-49`** then replaces the 2D fade + `depth_near`/`depth_far` with the 3D spherical $C^1$ shell, 3D `pcg3d` coarse-cell dither, unbroken Pass-1 Fine $L$ (`SEAM_BIT`), and Pass-2 `StencilCompare::Equal` + forward Reversed-Z `DepthBiasState`.
- **`TASK-S25-50`** then upgrades stand-ins from whole-brick `stand_in_groups` to `8`-cell sub-block splitting, `(plane - (face & 1u)) >> 3u`, conditional `8`-cell risers, and `stand_in_groups` tightened to `bit == 0` sub-blocks.

| Order | Task ID | Title & Scope | Exits | Prerequisites |
|---:|---|---|---|---|
| 1 | `TASK-S25-46` | Bitwise binary greedy meshing (`world.rs`, `-axis` CCW winding fix ready) + cached voxel-body greedy meshing (`scene.rs`, keeping `MeshOverVoxels` edges & `scene.rs:705` `Section` insets) + persistent `Renderer` scene buffers | `WL-M1`, `WL-M4` | None |
| 2 | `TASK-S25-47` | Infinite Reversed-Z `f32` projection (`ndc_z = near / z`, `GreaterEqual`, clear `0.0`, `vs_line` `a.w - a.z < 0`, Reversed-Z `Mat4::orthographic`, finite `frustum_planes` far guard, `Depth24PlusStencil8` adaptive-`near` fallback) | `WL-R1` | None |
| 3 | `TASK-S25-48` | Unified 8-byte greedy quads across all LOD levels `0..11` (`-axis` CCW flip + `Face::Back` culling, `band(in.level)`, watertight same-level-drawn neighbour rule, keeping 2D `quads_band` & `stand_in_groups` green on `main`), retiring `fs_brick`, `fs_brick_band`, `frag_depth`, and the `34.14 MB` brick store | `WL-M2`, `WL-M3` | `TASK-S25-46`, `TASK-S25-47` |
| 4 | `TASK-S25-49` | Fully 3D Euclidean spherical $C^1$ LOD transitions, 3D `pcg3d` coarse-cell dither, 3D `level_count_with`/`in_band` z-bounds, and Pass-1 unbroken Fine $L$ + Pass-2 `StencilCompare::Equal` + forward Reversed-Z `DepthBiasState` (retiring `depth_near`/`depth_far`) | `WL-C1`, `WL-C2`, `WL-C3` | `TASK-S25-48` |
| 5 | `TASK-S25-50` | Sealed 3D `u64` `4×4×4` sub-block stand-ins: `8`-cell coarse quad splitting, `(plane - (face & 1u)) >> 3u`, conditional `8`-cell boundary risers (`bit(own)==0 && bit(adj)==1`), and `stand_in_groups` tightened to `bit == 0` sub-blocks | `WL-C4` | `TASK-S25-48` |
| 6 | `TASK-S25-51` | 64-quad cluster compaction (`draw_indirect` `384` verts/instance, `O(1)` lookup) + Two-Phase Reversed-Z Hi-Z GPU occlusion culling (`r32float` `filterable: false` `textureLoad` `min`-pyramid + cold/behind-near/off-screen Phase-1 bypass) | `WL-O1`, `WL-O2` | `TASK-S25-47`, `TASK-S25-48` |
| 7 | `TASK-S25-52` | `0`-ULP bit-identical `Summary` SIMD/unroll (exact IEEE op order, `const SQRT_3`, skip `90` zero-weight `axis_means` FMAs, `2 × f64x4` / `simd128` `sqrt`, `const CHOOSE`, table `FIFTH` shift) & old∪new AABB `Octree::update_with` | `WL-O3`, `WL-O4` | None |
| 8 | `TASK-S25-53` | Upgraded `0.1 m`-pitch multi-material 3D `town` (`dev::town()` independent of `stress_1e10`, strata, `-5 m` tunnel, underpass + `+5.4 m` bridge, `>= 20 m` plaza, hollow multi-storey buildings + `PieceKind::Box` `"building 3"` with SW noclip core) | `WL-T1`, `WL-T2`, `WL-T3`, `WL-T4` | `TASK-S24-05` |
| 9 | `TASK-S25-54` | Side-by-side GPU screenshots, hole/flicker/z-fight checks & `cav profile compare` (`12` alternated pairs) verification record across `s5_town`, 3D `town`, `stress-1e10`, and `planet` | `WL-V1` | `TASK-S25-40`, `TASK-S25-46`–`53` |

### Pre-Written Exit Criteria & Deterministic Controls

- **`WL-M1` (Bitwise World Greedy Mesher):** Rendered colour & depth match legacy `greedy_mesh` (`0` differing pixels across 6-axis views); `0` warm heap allocations; `>= 3.0×` meshing throughput on `town` L0 chunks. *Control:* skipping `rows[r + h] &= !w_mask` emits duplicate quads and fails quad-count/overdraw checks.
- **`WL-M2` (Unified All-LOD Quads, CCW Winding & `frag_depth` Retirement):** `0` `frag_depth` in `world_render.wgsl`; `cull_mode == Some(Face::Back)` on all world quad pipelines (`-axis` CCW flipped); `0` bytes in `store`/`around` (`8,192` slots fit in `<= 20 MiB` of `QuadArena` vs `34.27 MB`); `cut_holes == 0` on `stress-1e10`; `0` dark grazing lines at `3°–5°`; `SE1`, `gpu_the_seams_dither_does_not_crawl`, `gpu_the_band_is_drawn_only_over_what_is_drawn`, and `gpu_no_stand_in_over_what_is_ready` green on `main`. *Controls:* leaving `-axis` CW with `Face::Back` culls `-X/-Y/-Z` walls and fails `G1`; culling boundary faces against resident-but-undrawn chunks leaks T-junction holes and fails `G1`.
- **`WL-M3` (Exact Per-Cell Coarse Materials):** `0.0%` `8³` sub-block material smearing at `level >= 1` vs CPU per-cell reference. *Control:* `4×4×4` sub-block material table smears `>= 15%` of `Rich-town` L2/L3 faces and fails.
- **`WL-M4` (Voxel Body Greedy Meshing & Persistent Scene Buffers):** Body triangles drop `>= 3.0×` (phase) and `>= 8.0×` (material) with `0` solid-view pixel differences, unchanged `MeshOverVoxels` edges & `scene.rs:705` `Section` insets, and `0` steady-frame `create_buffer_init` calls. *Control:* naive `b.cuboid` per leaf fails both triangle and allocation gates.
- **`WL-R1` (Infinite Reversed-Z Across Perspective, Ortho, Lines & Frustum):** On `Depth32Float`/`Depth32FloatStencil8`, 1-ULP world depth step $\Delta z \le 1.25 \times 10^{-7}\,z$ across $0.05\text{ m} \dots 10^7\text{ m}$ and `z_fight_pixels == 0` to `5 km`; `vs_line` clips behind-camera endpoints cleanly via `a.w - a.z < 0`; Reversed-Z `Mat4::orthographic` preserves ortho occlusion; `frustum_planes` emits finite `f32` planes; `Depth24PlusStencil8` adaptive `near` prevents planetary sky underflow. *Controls:* Forward-Z `Mat4::perspective` (`near = 0.02 m`) misses the `1 km` ULP bound by `> 30,000×` and z-fights; `a.z < 0.0` in `vs_line` divides by `w <= 0` on behind-camera segments; un-reversed `orthographic` inverts ortho depth; unguarded `r2 / 1e-300` overflows to `f32::INFINITY`.
- **`WL-C1` (3D Spherical Climb Smoothness, Isotropy & `SE1`):** `1 m/frame` vertical climb max single-frame flip `< 5%` of band pixels (vs `73.22%` today), `level_count_with` & `in_band` include `Z`, 3D axis-permutation error `< 1e-6`, and **`SE1` (`gpu_ring_seams_are_hidden`) $\le 0.5\times$**. *Control:* 2D `max(|dx|, |dy|)` + `z`-step flips `> 50%` of band pixels in 1 frame and has `1.0` axis asymmetry.
- **`WL-C2` (3D Coarse-Cell Dither):** Isotropic 2D noise on `±X`, `±Y`, `±Z` walls (`|v_autocorr - h_autocorr| < 0.05`) and `flicker <= 0.25×` S5 baseline on horizontal, vertical, and diagonal flights. *Control:* 2D `(c.x + 32 * c.y)` hash yields `1.0` vertical column autocorrelation along `Z` and fails.
- **`WL-C3` (Watertight Unbroken Pass 1 + `Stencil==1` Forward-Biased Pass 2):** `G1 == 0` holes (including solid L-corners and sky silhouettes, `gpu_the_band_is_drawn_only_over_what_is_drawn` == `0`), `z_fight_pixels == 0`, and `depth_near`/`depth_far` passes == `0`. *Controls:* complementary `discard` punches L-corner holes (`G1 > 0`); omitting `StencilCompare::Equal` notches sky silhouettes; zeroing forward `DepthBiasState` reintroduces coplanar z-fighting.
- **`WL-C4` (Sealed 3D `u64` Sub-Block Stand-Ins):** `G1 == 0` across all fast terrain dives (`0` §7.12 sub-block riser holes), `gpu_no_stand_in_over_what_is_ready` passes unchanged (`over == 0` and `missing == 0`), **and** `missing_foreground_stand_in == 0` on the foreground-building-before-ready-ground scene (`world.rs:61-64`), with max bit index `<= 63`. *Controls:* omitting conditional `8`-cell risers leaks grazing dive holes (`G1 > 0`, as in §7.12); whole-brick `stand_in_groups` erases the foreground building (`missing_fg_building > 0`); `plane >> 3u` without `- (face & 1u)` produces bit index `>= 64`.
- **`WL-O1` (64-Quad Cluster Compaction):** `vs_quad` vertices equal `384 * visible_clusters` (`>= 10×` cut on `town`/`stress-1e10`, `0` binary-search loads). *Control:* full-arena `pass.draw(6 * start..6 * end, 0..1)` launches hinter-camera vertices and fails.
- **`WL-O2` (Two-Phase Reversed-Z Hi-Z Occlusion):** `G1 == 0` across all `low`/`high`/`spin`/corner-emerge flights (`r32float` `filterable: false` + `textureLoad`, cold/behind-near/off-screen Phase-1 bypass) while culling `>= 40%` of frustum-visible occluded subterranean/back-block slots on 3D `town`. *Control:* 1-phase Hi-Z without Phase-2 disocclusion rescue (or without behind-near bypass on `spin`) produces `> 0` false-cull holes and fails `G1`.
- **`WL-O3` (`0`-ULP Bit-Identical `Summary` Speedup):** All 28 `short_scenes` (`c1-s6.txt`) pass with **`0`-ULP bit identity** while `Summary::of_cubes` achieves `>= 1.8×` speedup. *Controls:* reassociating `5.0 * d2 * h2 / 6.0` or caching world-translated `Summary` structs flips `c1-s6.txt` bits; un-optimised scalar `binomial`/`mask` loop misses throughput.
- **`WL-O4` (Old ∪ New AABB-Scoped `Octree::update_with`):** Moving, shrinking, adding, or deleting a `2 m` piece in `town` evaluates `world.reaches` on `<= 256` brick boxes (vs `> 5,000` full-world) and yields an `Octree` bit-identical to `Octree::build`. *Controls:* searching post-edit AABB alone leaves stale keys on move/delete and fails bit-identity against `Octree::build`; calling full `chunk_keys` exceeds the `reaches` counter cap by `> 20×`.
- **`WL-T1`–`WL-T4` (`0.1 m` 3D `town` Upgrade):**
  - `WL-T1`: Building interiors are hollow (`air >= 65%`), structural mass intensity in **`850 – 1,650 kg/m²` GFA** (*control:* S5 solid cuboids at `6,144–7,680 kg/m²` fail).
  - `WL-T2`: Vertical column at `(0, 0)` pierces `>= 3` air-separated solid intervals (tunnel, underpass, `+5.4 m` bridge) and street transect records `|ΔGamma_zz| >= 50 E` over the `-5 m` tunnel (*control:* 2.5D `s5_town` has `<= 1` solid interval and `0 E` tunnel void anomaly, failing both checks).
  - `WL-T3`: L0 chunks `<= 45,000` (`<< 131,072`), octree nodes `<= 55,000` (`<< 180,000`), `the_s1_scene_files_are_their_builders` green, `short_scenes` (`stress-1e10`) `0`-bit unchanged, and `R1` passes at `1.0×` and fails at `0.5×` & `1/3×`.
  - `WL-T4`: All four existing `"building 3"` tests (`bench.rs:604-621` `PieceKind::Box` edit, `s25.rs:49-71` roof pick, `s20.rs:2796-2820` `10 cm` voxel step + west wall + `noclip` lift to `hi[2]`, and `s20.rs:3212-3235` `20 m` western walk) pass **100% unchanged**, plus continuous `0.6 m` walker navigation through street -> doorway -> room, underpass, and bridge (*control:* sealing the doorway/underpass or removing the SW lift pier fails `WL-T4`).
- **`WL-V1` (Verification Record):** Side-by-side screenshots (`docs/slices/S25/world-lod-and-town/`), `cav profile compare` (`12` alternated pairs per `TASK-S25-40`), and every `WL-*` pass + its paired failing control arm (`G1`, `SE1`, `gpu_no_stand_in_over_what_is_ready`, `WL-M1..T4`) verified and recorded in `docs/slices/S25.md` (*control:* omitting any paired control run or regressing `G1`/`SE1`/`flicker` fails the record gate).

---

## 7. References

1. **Lysenko, M.** (2012). *Meshing in a Minecraft Game* (Parts 1 & 2). `0fps.net` `[S]`.
2. **Reed, N.** (2012 / 2015). *Depth Precision Visualized*. NVIDIA Developer Blog `[S]`.
3. **Strugar, F.** (2010). *Continuous Distance-Dependent Level of Detail for Rendering Heightmaps (CDLOD)*. *JCGT* `[S]`.
4. **Uludag, Y.** (2014). *GPU Pro 5*; **Haar, U. & Aaltonen, S.** (2015). *GPU-Driven Rendering Pipelines*, SIGGRAPH `[S]`.
5. **Heeren, N. & Fishman, T.** (2019). *A database seed for a community-driven material intensity research platform*. *Scientific Data*, 6, 23 `[S]`.
