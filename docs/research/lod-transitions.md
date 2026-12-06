# LOD transitions done once and smooth: levels, coarse matter, seams and the handover

*Research note for the owner's report of 5 Dec 2026 (a screenshot of the `town` scene tinted by level: 0 yellow, 1 blue, 2 green, 3 orange).
Continues `docs/research/world-lod-and-town.md` (3 Dec) and `docs/slices/S25.md` §7.35. Tasks `TASK-S25-55`–`61`, `docs/slices/S25.md` §7.45.*

Markers: **[R]** read in this repository (`origin/main` `839a6f0`), file:line given. **[M]** measured by
[`lod-transitions/lod_audit.py`](lod-transitions/lod_audit.py) (log: `lod_audit.out.txt`; CPU, numpy, 25 s; the criteria are written at its head before
the numbers). **[S]** outside literature: **cited from the papers' known content and from search results this session; I did not re-read each paper
in full, so a builder confirms the detail it leans on (named in §4)**. **[D]** derived here. **[G]** a guess about the owner's picture that
needs one GPU capture to settle (§8): I cannot see the screenshot.

---

## 0. Summary

1. **The five complaints have two roots and one amplifier.**
   - *Root 1, what a coarse cell is.* A level-k cell is **occupied if any piece reaches it** (`cover != Outside`, `cav-core/src/voxel/world.rs:782-830`),
     its material that of the first piece to reach it, one material a 8³ sub-block (`world_common.wgsl:44`), and it is drawn as a flat-shaded cube
     (`world_render.wgsl:558`, `shade` at `:122`). So a coarse surface sits **up to one cell above the true one (mean +0.5 cell, max 1.04)** [M], is a
     staircase, has a different height at every level, and buildings, road plates and walls swell by up to a cell on every side. That is **(b), (d), (e)**
     and half of **(a)** (two levels' surfaces 0.1 to 0.3 m apart, dithered together, are noise).
   - *Root 2, what a level is.* Levels are **cubes of bricks around a snapped centre** (`clipmap.rs:243-260`), the seam band is measured as a **Chebyshev
     distance** (`:218-226`, `world_render.wgsl:521`), so level k+1 begins at 14–16 bricks from the camera along an axis and 24–28 along a body diagonal
     (**1.75×**) [M]; and the band is **1.6 finer bricks wide** (5.1 m at level 0, 10 m at level 1, 20 m at level 2) with a **per-column random threshold**
     (`:533`). That is **(a)** (the width and the noise) and the cube half of **(c)**.
   - *Amplifier, the handover.* What is drawn is not a cut that only ever refines: a finer brick not yet ready is replaced by a held coarser one
     (`stand_ins`, `clipmap.rs:325`; `world.rs:3003`), bricks that hold something unready or have nothing finer under them are drawn whole and undithered
     (`world.rs:3172-3200`), and the farthest bricks are dropped when the frame's march budget is spent (`world.rs:3127`, `MAX_BRICK_OVERDRAW`). So an area
     changes level when the streaming happens to finish, in either direction: the pops, the orange slabs close in **[G]**, and the seams at the far edge **[G]**.
2. **At the seam a coarse cell is 8.5 to 9.7 px wide, a fine one 4.9 px** (`n = 16`, 35° over 1080 rows) [M]. The engine's own rule
   (`clipmap.rs:13-15`, `error_px = 4`) wants ≤ 4 px but `MAX_RING = 16` caps it at **6.9 px** at a hole's edge. Cubes drawn with a one-cell error at 7–10 px
   per cell are visible by construction. No dither can hide that; the surface must be **smooth and unbiased** (error ≤ 0.09 cell [M], not 1.04), and
   levels must **morph**, not dither.
3. **Recommendation.** (i) Store at every coarse cell an **occupancy fraction** (mass-conserving by construction), a mass-majority material and a
   unit normal, built bottom-up exactly as the octree's `Summary` is. (ii) Draw coarse levels as **smooth surface meshes** (surface nets on the
   fraction field, QEF-placed where the fine data has sharp features) from the same arena as the chunk quads. (iii) Select by **Euclidean screen-space
   error** (spherical shells, 2:1 balanced octree cut, **ratchet with hysteresis**: a node refines once and does not coarsen while the camera comes
   closer). (iv) Make the transition a **geomorph** (CDLOD): each fine vertex moves to its parent cell's vertex as a function of its own position's distance,
   so the swap of level happens when both are the same surface and **nothing is dithered, no band pass, no stencil, no `discard`**. (v) Keep the
   drawn set a **partition** that only refines atomically (a parent is replaced when all eight children are ready), which retires the stand-in machinery.
4. **Of the open tasks** (`-49`–`-54`): `-49` (3D Euclid + two-pass stencil dither) **fixes none of (a)–(f)** and its proof assumes the dilation that causes
   (b), (d), (e): **replace**. `-48` (cubic greedy quads): keep its arena, culling, winding, `frag_depth` and budget parts, **change the geometry source** (smooth
   meshes, not cubes). `-50` (sealed sub-block stand-ins): **replace** by the one-way handover. `-51`, `-52`, `-53`: keep. `-54`: keep, depends on the new tasks.
   Seven new tasks `-55`–`-61` (§7).

---

## 1. What is drawn today [R]

| Piece | Where | What it does |
|---|---|---|
| Levels | `cav-sim/src/world/clipmap.rs:243-260` `levels` | Level k = cube of 2n bricks, `c_0 = 2⌊cam/2⌋`, `c_k = 2⌊c_{k-1}/4⌋`, minus the finer box (`Level::contains`, `:60`). Nested exactly; the camera is up to `SEAM_SNAP = 3` bricks from a box's middle. |
| How many | `clipmap.rs:35-41` `ring`; `:31` `MAX_RING = 16`; `cav-sim/src/world.rs:276` `error_px = 4` | `n = ⌈1/(16 θ ε)⌉` clamped to 2..16: for every `ε ≤ 6.9 px` it is 16. |
| Seam band | `clipmap.rs:190-196` `seam_band`; `:218-226` `seam_alpha`; `world_render.wgsl:501-549` | Band `d0 = n − 3 − w = 11.4`, `w = 0.1n = 1.6` finer bricks, α by `max(|dx|,|dy|)` (z ignored, then a step at `d.z ≥ d0+w`, `:522`); keep a coarse sample where `hash(brick, cell.xy) < α`. |
| Passes | `world.rs:3127`, `:3172-3200`, `:1950-1953`, `:3468-3482` | ready pass (finer, whole), band pass (dithered coarse where stencil ≠ 0), `depth_near`/`depth_far` full-pane passes, stand-ins last. |
| Coarse matter | `cav-core/.../world.rs:763` `brick_of_pieces`, `:782` `fill`, `:808`; `cav-sim/src/world.rs:1051` `coarse_cell_material` | A cell is occupied when some piece's `cover` is not `Outside` (documented "conservative … may add some at a surface"); material: first piece that reaches it, then the commonest per 8³ sub-block (`:739`). |
| Shading | `world_render.wgsl:122-128`, `:558` | Axis-aligned face normal, `0.38 + 0.62·max(n·l, 0)`. A riser (±x, ±y face) is dark, a tread bright. |
| Gravity read | `cav-sim/src/world/octree.rs`, `summary.rs:52` | Exact mass and moments to order 5 per node, built bottom-up (`merged = unmerged`). The draw never reads them. |

---

## 2. Diagnosis of (a) to (f), and what the open tasks do about each

| | Cause (file:line) | Measured / argued | Open task | Would it fix it? |
|---|---|---|---|---|
| **(a)** wide noisy dither band | Band `w = 0.1n` finer bricks (`clipmap.rs:192`) = **5.1 m, 10.2 m, 20.5 m, 41 m** at levels 0→1…3→4 [M]; a *fixed random threshold per coarse column* (`world_render.wgsl:533`); two surfaces that differ by +0.05…+0.3 m (conservative bias, below) and by shading so the gap is visible; coarse cell 8.5–9.7 px so each "pepper" is 9 px. The band is 12 rows high at eye height 2 m, **116 rows at 20 m, 578 rows at 100 m** (level 0→1) [M]. | A spatial dither of two *different* surfaces is noise whatever its threshold; the number of columns that flip is spread across the whole band, so a camera in motion flips ≈1,700 columns every frame (S25 §7.21). | `-49` (3D Euclid metric, 3D hash, two passes) | **No.** It changes the metric and the hash (kills vertical stripes) but keeps a spatial dither of two unequal surfaces over the same width. |
| **(b)** dark terrace lines in L1/L2 | Binary occupancy + "any cover" = column top at the cell boundary **above** the true surface: bias +0.10 m (L1), +0.25 m (L2), +0.30 m (L3), max 1.04 cell; the town's whole relief is 0.36 m, **less than one L3 cell (0.8 m)** so L3 ground is a flat plate 0.3 m high, and a riser appears wherever the surface crosses a cell boundary: 5.5 (L1) and 2.6 (L2) per 100 m [M]. Risers are ±x/±y faces: shaded to 0.38–0.5, treads to 1.0. | Contours of the relief at multiples of the cell; the same ground at each level has a different height, so each band has a step (the dark line). | `-48` (cubic greedy quads) | **No.** Cubes stay cubes; it only merges them and fixes materials. Greedy quads on a staircase are a staircase. |
| **(c)** L3 slabs nearer than L2 elsewhere | **Three candidates [G]**, in order of my belief: (1) *stand-ins*: where level 2 is not ready (queue, `MAX_BRICK_SLOTS`, the far-field budget), the finest **held** ancestor is drawn whole, and it may be level 3 if that is all that was ever held there (`clipmap.rs:325-350`, `world.rs:3003`, `:3172`); (2) cube shells: the camera is up to 3 bricks off its box's middle, so a box's face is 13 to 19 bricks away and **along a diagonal 1.75× farther than along an axis** [M]: a corner of level 3 reaches in along the axes; (3) `whole_set` (`world.rs:3172-3200`) draws undithered every brick that holds something unready or has nothing finer under it. | (2) is measured; (1) and (3) need a capture (§8) because they depend on streaming order. | `-49` for (2) only in the vertical axis; `-50` tightens the stand-in stencil | **No** for (1), (3): `-50` keeps stand-ins, it only seals them. **Partly** for (2). |
| **(d)** far buildings are big solid boxes | A building 10×9×5 m at cell 0.8 m is drawn **×1.36 in volume** (×1.8 at 1.6 m, ×2.9 at 3.2 m) [M] and every edge moves to the cell grid, differently at each level; interiors vanish (hollow walls of 0.3 m become cells ≥ 3.7× too thick); a box *is* a box, but its size and corners pop at every level. | Conservative `cover` is a dilation, `world.rs:808`. | `-48` WL-M3 (material smear) | **Partly**: colours, not shape. |
| **(e)** road plates blocky, changing shape | The road is a 0.85 m slab, top at −0.05 m, on ground −0.3 ± 0.25 m (`dev.rs:692`, `:765`): its edge above the ground is 0–0.5 m, **×1.4, ×1.8, ×2.6 taller at L1, L2, L3** and 7 m wide ×1.03…1.11 [M]; edges at multiples of the cell, a different set per level. | As (d). | `-48`, `-53` (new town) | **No**; `-53` rebuilds the scene, not the representation. |
| **(f)** thin coloured seams along the far edges | **[G], two candidates.** (1) The coarse level's surplus past the finer level's edge: a coarse cell past the world's boundary is occupied by one piece's corner; with the band pass it is "drawn only past the band's end" (S25 §7.21) so a thin strip of the next level's tint shows beyond the world's real edge. (2) `choose_bricks` drops **the farthest visible bricks first** when 12 screenfuls are spent (`world.rs:3127`; `-48` says 279 cut holes on `stress-1e10`): the far edge is what is cut. (3) T-junction cracks at level steps (`world-lod-and-town.md` §3.1 row 5: 201/1,600 rays). | Tint-by-level would show (1) in the next level's colour, (2) as background through, (3) as sky-coloured pin lines at level steps. | `-48` (watertight faces; drops the budget) | **Yes for (2) and (3), no for (1).** |

Also found while reading, not asked: the vertical rule `if alpha < 1 && d.z ≥ start + band.y { alpha = (finer box holds) ? 0 : 1 }` (`world_render.wgsl:522-525`) is a step: a camera rising through a ring's height changes that ring's ground at once (the code's own doc, `clipmap.rs:210-216`); `-49` removes it but into another dither.

---

## 3. Measurements [M] (`lod-transitions/lod_audit.out.txt`)

Criteria were written first (head of the script). Results:

- **A. Cell size on screen.** Finer cell at the band start 4.85 px, **coarse 9.69 px**; coarse at the band's end 8.50; at the hole edge 6.91; at its outer edge 3.45 px. Criterion "3 to 10 px, not under 1": **met, which is the problem**.
- **B. Direction.** Where level ≥ 1/2/3 begins, in level-0 bricks: axis 14–16 / 28–32 / 56–64; xy diagonal 20–23 / 40–46 / 80–90; xyz diagonal 24–28 / 48–56 / 98–108. Ratio diagonal/axis **1.75**. Criterion ≤ 1.15 for spheres: **boxes fail** (control arm of the proposed test).
- **C. Re-coarsening on a straight approach with ±1.5 brick sway** (150 points): snapped boxes alone **53 %** of points rise again; a raw distance rule 30 %; a ratcheted distance rule **0 %**. Criterion 0: only the ratchet meets it. (The band's α is a function of the continuous camera and does not re-coarsen on a straight approach; the rises here are the *box* selection and, with a sway, any rule without memory.)
- **D. Coarse ground on the town's relief** (surrogate of `recipe::sines`, same weights, 0.25 m, λ 60 m): *conservative* mean **+0.05, +0.10, +0.25, +0.30 m** at L0…L3 (max 1.04 cell); *majority* unbiased on average (−0.04…+0.2 m at L2, L3) but max 0.52 cell and thin things vanish; *fraction* (sum of occupancy down the column) mean 0, max **0.02 cell**.
- **E. Drawn volume over true volume, conservative:** road edge height ×1.4/×1.8/×2.6/×4.2 (cell 0.2/0.4/0.8/1.6 m); 0.3 m wall ×1.7/×2.3/×3.7/×6.3; a 10×9×5 m box ×1.08/×1.17/×1.36/×1.80.
- **F. Iso-0.5 surface of box-filtered fractions** (surface nets on f) on a horizontal plane: worst error **0.086 cell** (at fraction 0.71), mean 0.057, against 0.5 mean for "any cover". Bound proposed: ≤ 0.25 cell on slanted and curved surfaces too (§6, `LT-3`).

Caveat: D uses a surrogate heightfield and a column model, not the engine's chunks; the conclusions (bias sign and size, steps per 100 m, relief < one L3 cell) do not depend on the phases. A builder should repeat D on the real town (`LT-3`).

---

## 4. Survey: what is known

| Method | What it gives | What it costs / limits | For Cavendish |
|---|---|---|---|
| **CDLOD** (Strugar, *Continuous Distance-Dependent Level of Detail for Rendering Heightmaps*, JGGT 14(4), 2009 [S]) | A quadtree of nodes selected by the **3D distance** from the eye to the node's box (spheres, not squares); a per-vertex **morph** `m = clamp((d − a_k)/(b_k − a_k))` with ranges **overlapping so that a node is fully morphed to its parent's grid before it is replaced**; same function in every neighbour so seams close without stitching. | Heightfields: the parent grid is a subsample of the child's. | The right selection and transition. The generalisation to 3D needs the parent vertex of a fine vertex to exist (§5.3). |
| **Geometry clipmaps** (Losasso & Hoppe, SIGGRAPH 2004 [S]; GPU: Asirvatham & Hoppe, GPU Gems 2 ch. 2, 2005 [S]) | Nested toroidal grids around the viewer, **transition by a blend region in the vertex shader (a z-morph over the outer ~10 % of a level)**, no pop, cheap updates. | Same cube-shell shape and ring size trade-off as Cavendish's: the paper keeps the clip region ~n = 255 vertices and the transition region 1/10 n. | Cavendish is already this; the lesson is that the blend is a **vertex morph over a region**, not a dither of two surfaces, and that the camera's snap must not be visible. |
| **ROAM** (Duchaineau et al., 1997 [S]), **Lindstrom & Pascucci**, *Terrain simplification simplified* (2002 [S]), **Hoppe**, view-dependent progressive meshes (1997 [S]) | Refinement as a **monotone, nested error test** (a node's error bound ≥ its children's), the active cut is a front that moves one split/merge at a time; Hoppe 1997 and Luebke & Erikson 1997 [S] add **hysteresis**. | Needs a dependency (balance) rule to stay crack-free. | The selection rule (§5.1). |
| **Nanite** (Karis, SIGGRAPH Advances 2021 [S], slides read in snippet only) | Cluster DAG; per-group **error made monotone (parent ≥ child)**, the cut is a single screen-space-error threshold, **group boundaries locked** so any cut is crack-free with no morph and no stitching; error < ~1 px hides the swap. | Needs sub-pixel error and a very large budget; pre-process per mesh. | The principle (monotone error, boundaries locked) not the scale. With 7–10 px cells a swap is **not** invisible: Cavendish needs a morph. |
| **Transvoxel** (Lengyel, *Voxel-Based Terrain for Real-Time Virtual Simulations*, 2010; transvoxel.org [S]) | Marching cubes per block; **transition cells** on the faces shared with a finer neighbour so there are no cracks, local data only; works on edited voxel data. | Per-face case tables; a block's face status is part of its mesh (changing a neighbour's level re-extracts); the transition is a pop, with no morph. | A valid crack-free fallback; the cost is re-meshing when a neighbour changes and the pop. |
| **Dual contouring and octree DC** (Ju, Losasso, Schaefer & Warren, SIGGRAPH 2002 [S]; Schaefer & Warren 2004 [S]) | A vertex per cell **placed by minimising a QEF** of the Hermite data, so **sharp features survive** (box corners); on an octree, a coarse cell's QEF is the **sum of its children's** and collapse is bounded by the residual; no cracks with the usual restricted-octree rule. | Non-manifold cases need care (Manifold DC, Schaefer et al. 2007 [S]); topology can be lost on thin features. | Best fit for a world of boxes and terrain; and **QEFs add exactly as Cavendish's moments do**. |
| **Surface nets** (Gibson 1998 [S]; Lysenko, 0fps 2012 [S]) | Dual of marching cubes, vertex at the mean of the cell's edge crossings; smooth on terrain, simple, a vertex per cell → a clean parent/child map. | Rounds corners (≈ 0.09 cell on planes [M]). | The default surface; DC placement only where the QEF residual says the cell has a feature. |
| **SVO / ESVO** (Laine & Karras, *Efficient Sparse Voxel Octrees*, I3D 2010 [S]), **HSVDAG** (Kämpe, Sintorn & Assarsson 2013 [S]), **GigaVoxels** (Crassin et al. 2009 [S]) | Ray-cast sparse voxel trees; ESVO stores **contours** (a plane per voxel: normal and two offsets) precisely so voxels do not look blocky, and a **beam optimisation**; DAGs share equal subtrees. Crassin's voxel cone tracing **filters** opacity and normal distributions up the mip. | Binary occupancy stays binary; no LOD blending beyond mip filtering; ray-march cost per pixel and no early-Z (this repo's `frag_depth`, S25 §7.35). | The *fraction + normal per cell* idea (a contour); not the ray-march. |
| **Alpha-to-coverage, stochastic and hashed** (Enderton et al., I3D 2010; Wyman & McGuire, *Hashed Alpha Testing*, I3D 2017 [S]; the 2024 filtering-after-shading paper cites both) | Cross-fade of two draws by a random threshold that is **fixed to the object**, resolved by multisampling or TAA to a smooth blend. | At one sample per pixel and no TAA the result is exactly salt-and-pepper; it needs a resolve. Cavendish draws the detectors at 1 sample (S25 §7.20 M8) and has no temporal filter. | Rejected as the primary transition. Admissible as the crossfade of *whole* appearing features once a TAA exists (IDEAS). |
| **Time-based cross-fade, hysteresis, LOD groups** (Unity/Unreal practice [S]; Luebke et al., *LOD for 3D Graphics*, 2002, §§ on transitions [S]) | A fixed fade time started when a node's level changes, **once**, with a hysteresis margin so a node does not re-trigger. | Two draws for the fade time; needs per-node state; independent of distance, so a fast camera sees it late. | Use only for what cannot morph (a feature present in the fine cell, absent from the parent). |

**How coarse levels should store matter (the engine's rule: the read and the draw share one cut, mass is conserved).**

| Rule | Mass | Shape | Thin features | Mergeable bottom-up |
|---|---|---|---|---|
| Any-cover (today) | **+36 % on a building at 0.8 m** [M] | cube, ≤ 1 cell high | kept, swollen | yes (OR) |
| Majority | ±; unbiased on average, thin features lost | cube, ≤ 0.5 cell | lost | no exact merge (majority of majorities) |
| **Occupancy fraction f (mean)** | **exact: Σ f ρ V = the node's `Summary.mass`** [D] | smooth, needs a surface rule (≤ 0.09 cell [M]) | kept as partial cells | **yes (mean)** |
| Signed distance | not mass | smooth, needs redistancing across levels | kept | not exact |
| Mass-weighted normal (the first moment gives the centroid) | the centroid agrees with `Summary.first` | defines a plane per cell | kept | yes (moments add) |
| Quadric (QEF) per cell | not mass; shape-optimal | **sharp features, the minimiser of the children's summed errors** | collapsed, not popped | **yes (sums)** |

The pair to keep is **fraction (mass) + quadric (shape)**: both are sums over children, as the octree's moments are, so a coarse cell is the exact
merge of its eight children (the engine's "merged = unmerged" rule, `worlds.md` §3). Where the shape and mass disagree (a thin sheet's QEF puts the plane
through it, its fraction is 0.1), the fraction decides *opacity of the surface fragment* only if a TAA exists; otherwise it decides where the plane sits
(volume-preserving offset: the cell holds the fraction f below the plane). Draw geometry never feeds the read: the read stays exact from the octree.

---

## 5. Design for Cavendish

### 5.1 Selection: Euclidean screen-space error, a balanced cut, a ratchet

- **Metric.** A node `N` (level k, `cell_k = 2^k·pitch`) carries `E(N)` = the largest distance from its mesh to the finest data in its subtree, measured when it is
  built (metres), **made monotone**: `E(N) = max(own error, E(children))`. It is refined while `E(N) / (θ · dist(eye, N's box)) > τ` with `θ = 5.66·10⁻⁴ rad/px`,
  `dist` Euclidean to the *nearest point of the box*. `τ = 1.5 px` (a number to tune, measured in `-55`).
  With a surface error of ≤ 0.25 cell instead of 1.04 [M, F], today's ring (`n = 16`: 6.9 px per cell at a hole's edge) becomes **1.7 px**: about what `τ` asks.
  A larger `n` (≈ 24) buys the margin; its cost is ≈ 2.25× the bricks a level (surface-only, so by area): to be measured (`-58`).
- **Shells are spheres.** The cut is an octree cut, not a cube per level: `level(p)` is a function of the Euclidean distance to the eye up to **one level**. This is the
  *band-ordering guarantee*: `ℓ(|p|) − 1 ≤ level(p) ≤ ℓ(|p|)` for all `p`, with `ℓ(d) = ⌈log2(d/d_0)⌉⁺`. Level k+1 is never nearer than level k along any ray, up
  to that one level (the balance rule, next).
- **Balance.** A neighbouring leaf differs by at most one level (restricted octree). Refine a node if a face neighbour wants to be two finer. It makes seams local (§5.4)
  and is what makes the ordering bound one level and not more.
- **Ratchet and hysteresis.** Keep per node the finest level it has been asked for; coarsen only when the demand has been coarser by a **margin of 12 % in distance** (and for at
  least N frames) or the node is far outside the view. Over a monotone approach a node refines **once and never coarsens** [M: 0 % rises against 53 % for the cubes].
  A budget never coarsens a near node: it cuts the **farthest** ones, last-in first-out.
- **Streaming wants the same cut.** `cav-engine/src/world.rs:335` calls `ring(error_px)`; the engine and the renderer both ask the same function
  (`clipmap.rs:15-19` already says so). The clipmap boxes remain the *residency* shape (what to keep warm); the cut is the *draw* shape.

### 5.2 How coarse cells represent surfaces

Per coarse cell: `f` (u8 occupancy fraction, built as the mean of the children, so `Σ f·V·ρ_material` equals the node's mass to rounding; test against `Summary.mass`), the
mass-majority material (u8), an octahedral normal (2×u8) from the gradient of `f` over the 3³ neighbourhood or from the sum of the children's Hermite normals, and where
the QEF residual is large the quadric (10 × f32, sparse). **Surface = surface nets on `f` (iso 0.5), vertex pulled to the QEF minimum when the cell has a feature**
(box corners and edges). Planes are placed to ≤ 0.086 cell [M, F]; the bound to test is 0.25 cell on curved terrain and 0.5 cell on a box corner with the QEF off. Thin things survive
as partial cells at their fraction; when a feature is thinner than half a cell its surface collapses (no sheet) rather than swells, which is the **intended** error: shape
shrinks by ≤ ½ cell, mass is kept in `f` and the read, and the draw error is stated in the node's `E`.

### 5.3 Transition: geomorph, not dither

Each coarse-capable vertex stores its **parent cell's vertex** (`v_p`, the vertex the same rule gives for the cell one level up, or the QEF sum of the eight children: *vertex clustering*, Rossignac & Borrel 1993 [S]).
The vertex shader moves `p = mix(v, v_p, m)` with `m = smoothstep((d − a_k)/(b_k − a_k))`, `d` the vertex's own Euclidean distance, `[a_k, b_k]` the morph range of level k. Also
morph the normal and the colour (the cell's material colour to its parent's mass-majority colour). Rules, from CDLOD [S]:

1. `m = 1` on the outer edge of level k's range, where level k+1 is whole: **the two meshes are the same surface there**, so the swap of level changes no pixel (a seam is not a *thing drawn*, it is
   the vertex positions agreeing).
2. `m` is a function of the vertex's position and the camera only: every level that shares a vertex computes the same number: **no cracks** (G1), no pass, no stencil, no `discard`, no depth bias.
3. The ranges of consecutive levels **overlap** by the morph width so a node is fully morphed before it is replaced; width ≈ 25 % of the level's range, ≈ 2–4 coarse cells: screen-space ≈ 20–30 px, **smooth, not a noise band**.
4. **Thin features** (present in a fine cell and absent from its parent) collapse onto the parent vertex: their triangles go to zero area, as in vertex clustering; no popping sheet. Where a
   feature must stay (a lone pillar the owner cares about) a **time-based fade of that cell, once**, starts at the swap; it is an exception, not the mechanism.
5. **Camera sway** moves `m` smoothly (continuous in position); only the *swap* is guarded by the ratchet.

Dither in time/space is retired: the world fragment shader has no `discard`, the band pass, `depth_near`/`depth_far`, `fs_brick_band`, `band_march_limit`, the stencil groups of §7.16
and the `MAX_BURIED_STEPS` walk all go with the ray-march (`-48`'s goal), saving the passes `S25 §7.23` measured at 0.5–0.6 ms of bricks' GPU time on this GTX 1660 SUPER.

### 5.4 Seams: watertight, no cracks, no slivers

Across a 2:1 level step the finer face's boundary vertices are **forced to `m = 1`** (they are the coarse face's vertices), and the coarse face is the collapse of the fine one; each shared edge
is then shared by exactly two triangles (a closed manifold) at every `m`. A sliver is a triangle of area below ε collapsed onto a vertex: drop it at build time. Where the representation
cannot guarantee it (a non-manifold cell) a **skirt** one cell long hides it (cost: a few thousand triangles). Transvoxel [S] is the fallback if the build finds a case it cannot collapse.

### 5.5 One-way handover (retires the stand-ins)

The drawn set is a **partition** of space by octree nodes (never two overlapping). It changes only by **atomic refine** (a node is replaced by its eight children when all eight are
resident, meshed and uploaded, and the 2:1 rule holds) or **atomic coarsen** (eight children by their parent when the hysteresis says so). While children are not ready the parent keeps drawing *as it did*,
morphing already toward its coarser self (`m` clamps at what the fine nodes would have). So there is no stand-in over ready items, no stencil region, no `whole_set`, no
"nothing finer under it": the budget decides what is *refined*, never what is *drawn*. Each swap is logged `(node, frame)` for the flicker count.

### 5.6 Cost

On the GTX 1660 SUPER (the owner's PC, ~5 TFLOP/s fp32, 6 GB) versus a larger card (e.g. 3–4× the throughput):

- **Today.** The coarse levels are a per-pixel DDA through 32³ bits: 0.97–1.59 ms of the bricks' pass at p50 on this card (S25 §7.21, §7.23), no early-Z because of `frag_depth`, a second march for the band;
  the 34 MB brick store.
- **Proposed.** One vertex per surface cell: at 8–10 px per cell a 1080p pane sees ≈ `2.07·10⁶ / 7² ≈ 4·10⁴` visible coarse vertices per surface layer; resident bricks hold ≈ 770–1,700 surface bricks a level × ~1,000 vertices
  (when the surface crosses the brick) ≈ 0.8–1.7 M vertices a level, of which the frustum and `-51`'s Hi-Z keep ≈ 20–30 %. Each vertex does a distance, a `mix` and a matrix multiply; **≈ 0.2–0.5 ms** [D, an estimate, not
  measured: the vertex stage on a 1660 SUPER does about 1 G vertices/s]; memory ≈ 16 B vertex + 12 B index per cell ≈ 25–50 MB for 5 levels (comparable to the 34 MB it retires).
  Early-Z works. A faster card scales it down; the vertex path is not fill-bound, so it is more even across GPUs than a per-pixel DDA.
- **Build.** On the worker pool, off the frame, like the meshes today: surface nets are O(surface cells), ≈ 0.2 ms a 32³ brick [D]; the fraction pyramid is one more pass over the children (as `Octree` builds `Summary`).

---

## 6. Pass criteria with control arms (written before building; `docs/slices/S25.md` §7.45 repeats them)

| ID | Criterion | Control arm that must fail |
|---|---|---|
| **LT-1 once** | On 1,000 random straight approaches with a sway of ±1.5 bricks, along every approach **no node's drawn level rises again** and a point changes level at most `(levels crossed)` times; the swap log has ≤ 1 swap a node per approach. | The current snapped boxes (**53 %** rise [M]), the raw distance rule (30 %). |
| **LT-2 order** | For random cameras and rays, `ℓ(|p|) − 1 ≤ level(p) ≤ ℓ(|p|)`; the distance where level ≥ k begins varies ≤ **1.15×** across 1,000 directions. | Cubes (**1.75×** [M]); a build with the balance rule off (2-level jumps). |
| **LT-3 error** | Height error of a coarse surface against the finest data on town relief, a 10 m-relief hill and a box: **max ≤ 0.25 cell, mean |bias| ≤ 0.05 cell** at levels 1–4. | Any-cover (+0.5 cell mean, 1.04 max [M]); majority (max 0.52). |
| **LT-4 no terraces** | The angle between a coarse face's normal and the true terrain's normal ≤ 10° over the town's ground; no face with normal angle ≥ 60° from vertical where the true slope is < 5°. | Cubic quads (every riser is 90°). |
| **LT-5 mass** | For every coarse node `|Σ f ρ V − Summary.mass| ≤ 1e-12·mass`; drawn volume / true volume for a 10×9×5 m box at every level ≤ **1.05**. | Any-cover (×1.36 at 0.8 m [M]). |
| **LT-6 watertight** | For every level step and `m ∈ {0, 0.25, 0.5, 0.75, 1}`: **zero boundary edges** and zero T-junctions (CPU, on the meshes); G1: 0 hole pixels over every flight; a sliver (area < 1e-4 cell²) count 0. | Morph forced to 0 on the face (cracks); no balance; skirts off. |
| **LT-7 flicker** | The flicker detector (S25 §7.21) counts per-pixel *level changes* in a 600-frame climb, dive and sweep: **≤ 1 per node per approach, and 0 re-coarsenings**; the existing `gpu_the_seams_dither_does_not_crawl` ≤ 0.25× the screen's. | The current build; the ratchet off (sway re-triggers). |
| **LT-8 no dither** | The world shaders contain no `discard` and no band pass; the stencil is not read by the world's level logic. | A planted `discard`. |
| **LT-9 cost** | GPU p50 of the world passes ≤ 1.0× today on the GTX 1660 SUPER (`cav profile compare`, 12 alternated pairs, `-40`); resident bytes ≤ 60 MB. | A planted extra pass (the profiler flags it). |

---

## 7. Task split (new ids continue S25 at `-55`)

| Task | What | Keeps/changes |
|---|---|---|
| `-48` unified quads | **Keep** the arena, the winding fix, `Face::Back`, `band(in.level)`, retiring `frag_depth`, `MAX_BRICK_OVERDRAW`, `MAX_BURIED_STEPS`, the 34 MB store; **change** the coarse geometry from cubic greedy quads to the smooth meshes of `-57`; WL-M3 (material smear) is met by `-56`'s mass-majority per cell. | change |
| `-49` 3D spherical dither | **Replace** by `-58`, `-59`. Its 3D/Euclid metric and `level_count_with`/`in_band` z-bounds move into `-58`; its two-pass stencil dither is not built. | replace |
| `-50` sealed sub-block stand-ins | **Replace** by `-60`. | replace |
| `-51` cluster compaction + Hi-Z | **Keep**; depends on `-57` instead of `-48`'s cube quads. | keep |
| `-52` Summary SIMD + octree update | **Keep** (independent). `-56` reuses its Summary merge. | keep |
| `-53` 3D town | **Keep**, and add to it a **10 m-relief hill, a 30° slope and a 0.3 m thin wall** (the old relief of 0.36 m is below one L3 cell and tests nothing at coarse levels). | change (small) |
| `-54` verification record | **Keep**; depends on `-55`–`-61`; its `WL-C1`–`C4` rows are superseded by `LT-1`–`LT-9`. | change |
| **`-55`** | **Measure first**: a CPU cut simulator and a GPU swap log (`(node, frame, from, to)` per frame, tint-by-level images, flicker per node) that give the **before** numbers for `LT-1`, `LT-2`, `LT-7` on the town and `stress-1e10`; settle (c) and (f) from the §8 captures. Exit: numbers recorded, every criterion's control arm fails on today's build. | new |
| **`-56`** | **Coarse matter**: occupancy fraction + mass-majority material + octahedral normal (+ sparse quadric) per coarse cell, built bottom-up from children and from pieces; `brick_of_pieces`'s any-cover retired for coarse levels; `LT-3`, `LT-5` (and a switch so the existing ray-march can draw `f ≥ 0.5` with the stored normal for a first picture). | new |
| **`-57`** | **Smooth coarse surfaces**: surface nets + QEF on `f`, in the quad arena's neighbour (a vertex arena), with parent-vertex links; `LT-4`; the `-48` retirements. | new |
| **`-58`** | **Selection**: the Euclidean screen-space-error cut, monotone `E`, balance, the ratchet and hysteresis; `clipmap::levels`/`seam_band`/`seam_alpha`/`level_count_with` replaced; the engine's streaming wants it; `LT-1`, `LT-2`. | new |
| **`-59`** | **Geomorph and seams**: morph ranges, `m` in the vertex shader, boundary vertices at `m = 1`, skirts, sliver removal; the band pass, `depth_near/far`, `fs_brick_band` retired; `LT-6`, `LT-8`. | new |
| **`-60`** | **One-way handover**: the drawn set as a partition, atomic refine/coarsen, the budget cuts the farthest, the swap log; stand-ins, stencil regions and `whole_set` retired; `LT-7`. | new |
| **`-61`** | **The record**: side-by-side pictures (the §8 set), `LT-1`–`LT-9` with their controls, `cav profile compare` on the 1660 SUPER, ARCHITECTURE and `docs/extending/` recipes, the validation report against the last tag. | new |

Order: `-55` → `-56` → (`-57`, `-58` in parallel) → `-59` → `-60` → `-61`; `-51` after `-57`. `-56` can ship alone first, drawn by the existing march, as the cheapest visible improvement of (b), (d), (e).

---

## 8. What the coordinator should capture on the owner's PC (I have no GPU)

1. **(c)** The same camera as the screenshot with `WorldGpu::stand_ins_hidden = true` (a hole where a stand-in was) and, separately, `tint_by_item` plus `WorldGpu::items`: are the orange slabs stand-ins, whole-drawn ancestors, or the cube shell? Dump `drawn` (level, key, distance) sorted by distance for that frame and report the nearest level-3 entry's distance and whether it is in `standing`.
2. **(f)** Read `WorldGpu::notes` for "far field cut" (`world.rs:3127`); one capture of the far edge tinted by level at 4× zoom, and one with `MAX_BRICK_OVERDRAW` raised to 48 (a local edit, not committed) to see if the seam moves.
3. **(a), (b)** Two pictures of the same view, tinted and not, from eye height 2 m, 20 m, 100 m above the town at the level-0/1 band: confirm the band's row heights (12 / 116 / 578 rows predicted [M]) and that the dark lines lie where the surface crosses a multiple of the cell (draw `overlay level` + a 0.2 m contour).
4. **Measurements:** `gpu_the_seams_dither_does_not_crawl`, `gpu_ring_seams_are_hidden`, G1 and the E7 bricks' p50 on `main` for the **before** column of `-55` and `-61`; the number of columns that change level at one frame of a steady slide (S25 §7.21 reports 2,379 as the most).
5. **Pitch check:** the screenshot's tint, `error_px`, window height; the table in §3 uses 35° over 1080 rows and `n = 16`.

---

## 9. Decisions made here, for a second look

- Replace `-49` and `-50` rather than build them first: `-49`'s proof needs a coarse level that is a superset of the fine one (`world-lod-and-town.md` §3.3), which is exactly the dilation that makes (b), (d), (e).
- Draw coarse levels as meshes, not the ray-march: this follows `-48`'s own direction (unify onto the arena) and the 7–10 px cell argument (a smooth normal alone would still leave a stair-stepped silhouette at 9 px).
- Fraction + quadric, not signed distance: both add over children as the octree's moments do; a signed distance needs re-distancing between levels.
- Criteria numbers (`τ = 1.5 px`, 12 % hysteresis, `n ≈ 24`, 0.25 cell) are starting values to be set by `-55`'s measurements, not findings.

## Sources

- Strugar, F., *Continuous Distance-Dependent Level of Detail for Rendering Heightmaps*, J. Graphics, GPU, and Game Tools 14(4), 2009; code and paper at <https://github.com/CarsF/CDLOD>.
- Losasso, F. & Hoppe, H., *Geometry Clipmaps: Terrain Rendering Using Nested Regular Grids*, SIGGRAPH 2004; Asirvatham, A. & Hoppe, H., *Terrain Rendering Using GPU-Based Geometry Clipmaps*, GPU Gems 2 ch. 2, 2005.
- Duchaineau, M. et al., *ROAM*, IEEE Visualization 1997; Lindstrom, P. & Pascucci, V., *Terrain simplification simplified*, IEEE TVCG 2002; Hoppe, H., *View-dependent refinement of progressive meshes*, SIGGRAPH 1997; Luebke, D. et al., *Level of Detail for 3D Graphics*, 2002.
- Karis, B., *A Deep Dive into Nanite Virtualized Geometry*, SIGGRAPH Advances 2021, <https://advances.realtimerendering.com/s2021/Karis_Nanite_SIGGRAPH_Advances_2021_final.pdf> (the monotone-error and locked-boundary details are from secondary descriptions found by search, to be confirmed in the slides).
- Lengyel, E., *Voxel-Based Terrain for Real-Time Virtual Simulations*, PhD thesis, UC Davis 2010; the Transvoxel Algorithm, <https://transvoxel.org>.
- Ju, T., Losasso, F., Schaefer, S. & Warren, J., *Dual Contouring of Hermite Data*, SIGGRAPH 2002; Schaefer, S. & Warren, J., *Dual marching cubes*, IEEE Visualization 2004; Schaefer, S., Ju, T. & Warren, J., *Manifold dual contouring*, IEEE TVCG 2007; Gibson, S., *Constrained elastic surface nets*, MERL TR 1998; Lysenko, M., *Smooth voxel terrain*, 0fps.net 2012; Rossignac, J. & Borrel, P., *Multi-resolution 3D approximations for rendering complex scenes*, 1993; Garland, M. & Heckbert, P., *Surface simplification using quadric error metrics*, SIGGRAPH 1997.
- Laine, S. & Karras, T., *Efficient Sparse Voxel Octrees*, I3D 2010; Kämpe, V., Sintorn, E. & Assarsson, U., *High resolution sparse voxel DAGs*, SIGGRAPH 2013; Crassin, C. et al., *GigaVoxels*, I3D 2009 and *Interactive indirect illumination using voxel cone tracing*, 2011.
- Enderton, E. et al., *Stochastic transparency*, I3D 2010; Wyman, C. & McGuire, M., *Hashed alpha testing*, I3D 2017.
- In this repository: `docs/research/world-lod-and-town.md`, `docs/slices/S25.md` §7.8, §7.12–7.16, §7.20–7.23, §7.35, `docs/research/worlds.md` §3, `crates/cav-sim/src/world/clipmap.rs`, `crates/cav-render/src/world_render.wgsl`, `world_common.wgsl`, `world.rs`, `crates/cav-core/src/voxel/world.rs`.
