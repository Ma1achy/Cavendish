# Voxels that emit light: material data, coloured light from many emitters, level of detail, budget and a task split

6. **TASK-S21-08, built (CPU; 7 Dec 2026).** The emitter summary and its tree are in `crates/cav-core/src/voxel/emitter.rs` and `crates/cav-sim/src/world/emitters.rs`; the report is [`emissive-light/TASK-S21-08-report.md`](emissive-light/TASK-S21-08-report.md). What the build settled, where this note left it open: (a) **one moment set per colour channel**, not one for all (a red lamp's centroid is not a blue lamp's, and the gate must hold in each colour; the lobes of a colour share it); (b) **the reach is the integer box of the face centres**, widened by one half-voxel at use (`reach_about`), not a float distance from the centroid, so it is order-independent bit for bit; (c) positions are **half-voxels from the node's corner and non-negative**, so a child shifts into its parent by a non-negative integer and the second moment is unsigned; (d) a `Volume` cell's isotropic flux is **six times a face's** (a cell that glows from within is as powerful as one whose six faces all show); (e) a channel may be up to **1.5·10⁵** (a pure-blue hue at radiance 10⁴ is 13.85 times that), which moves the ranges of §4.1 by under four bits and not out of `u128`/`i128`/256 bits; (f) the spread `A₂` is made exactly in integers about the integer nearest the centroid, then corrected, because the textbook `S₂ − |M₁|²/Φ` in `f64` loses it (wrong by over 10 % for a compact node 2⁴⁰ half-voxels from its corner, measured by the control); (g) the drawn glow of a coarse cell is the lobe's flux over `2^16 · 4^k` (an exact power-of-two division), and the any-cover control inflates a node's power by a factor of 4.00 at worst in the test scene (324 node-lobe pairs). `EmitterTree` is held beside the octree, not in a scene spec, so the scene snapshots and `slow_the_undo_history_is_bounded_by_bytes` do not see it.
7. **TASK-S21-09, built (CPU; 8 Dec 2026).** The leaf evaluator, the cut and the shadow rays are in `crates/cav-core/src/voxel/light.rs` and `crates/cav-sim/src/world/light.rs`; the report is [`docs/slices/S21/TASK-S21-09-report.md`](../slices/S21/TASK-S21-09-report.md). What the build settled, where this note left it open or was wrong: (a) a face the receiver's horizon cuts is evaluated **exactly at any distance**: the rule of §3.1 as written (one point beyond 8a) is 2.2 % of normal incidence at 8.01a and 1.3 % at 12a on those cubes, which the audit excluded and the builder's test must include; (b) **each colour is cut on its own** (own centroid, spread, reach and counts: `EmitterSummary::channel_bounds`), so colours add linearly in the cut as in the sum; (c) a group is used only beyond 8 cells from its nearest part (where the leaf rule is one point a face, the model the gate bounds) and only when no axis plane through the point cuts its faces (the kink of `max(n·ω, 0)` is not in the gate's second-order bound; measured 7.9 times the error without the rule, at twice the groups); (d) the gate's guarantee is against the normal-incidence irradiance of the flux, not the sum (a grazing sum is tiny): the two-corner test holds both, the fit rule failing the sum's (20 % at 3 s; the audit's 22 %); (e) the adaptive rays are **four a lobe that faces the point, both ends of its run included**: the note's four stratified rays measured 10.5 % RMS in the half-plane penumbra, evenly spaced over the concatenated lobes 8.0 %, per lobe with ends 0.05 %, and one ray a lobe 16.8 % (the 40 % was a hash-chosen ray over another bar); (f) the gate is rigorous only when every lobe of a node sits at the node's centroid or is placed at its own: with seven lobes at one centroid there is a first-order term the second-order bound does not hold (6.5 % at ε = 5 % for lamps that show only +x beside lamps that show only −x), so the summary carries each lobe's first moment, each lobe is a point at its own centroid and `A₂` is the spread of each lobe about its own (`EmitterSummary::lobe_spread`); (g) §8 T3(c)'s 73 % for six Lambert lobes against a Volume cell is `√3` against 1 (the same brightness on an axis); at the same flux the lobes are 33 % too dim on an axis and 15 % too bright on a diagonal.
8. **TASK-S21-11, built (GPU shadows; 8 Dec 2026).** The march, its twin and the windows are in `crates/cav-sim/src/world/light/shadow.rs`, `flat.rs` and `crates/cav-render/src/light_shadow.rs`; the report is [`docs/slices/S21/TASK-S21-11-report.md`](../slices/S21/TASK-S21-11-report.md). What the build settled: (a) the **march is integer**: every point is a whole number of half-voxels, so crossing times are fractions of integers and ties are decided (equal to the shared ray query at 20 000 of 20 000 rays); (b) a level's occupancy is **blocks of `2^level` voxels, any-cover**, in a toroidal window of 256³ bits (2 MiB), the level's box with 64 blocks to spare; (c) a ray is **truncated at 63 blocks**, clear beyond, counted and badged, which is what keeps a cell's value a function of the world; (d) §3.3's cap is **a rule of the plan, not of the shader**: the shader counts rays, the host plans `cap / (rays a cell lately cost)` cells, so a cell is always at full quality and the bytes do not depend on the cap; (e) the note's 40 % for one ray is 16.8 % a lobe and 38.5 % for one hashed ray for the node on the S21-09 bar.
*Research note, 6 December 2026, for the owner's question of the same day: can voxels emit light, so that the world has coloured
lighting? Belongs to slice S21 (the look). Continues `docs/research/voxel-lighting.md` (25 Nov: AO, sun, sky, colour, looks) and
`docs/research/lod-transitions.md` (the level-of-detail rulings). No engine code was written and no GPU was available.*

Markers: **[R]** read in this repository (file given). **[M]** measured by [`emissive-light/emissive_audit.py`](emissive-light/emissive_audit.py)
and [`emissive_audit2.py`](emissive-light/emissive_audit2.py) (logs `*.out.txt`; CPU, numpy, 90 s and 3 s, seeded; the criteria are written at its head before the numbers). **[W]** checked on the
web this session (search results only, not the papers). **[S]** literature cited from its known content; **I did not re-read each paper in full**,
so a builder confirms the detail it leans on. **[D]** derived here. **[G]** a guess or an estimate that a slice must measure. Every
millisecond figure for the 1660 SUPER or the web is **[G]**.

---

## 0. Summary

1. **Yes, and cheaply, because emitters are sparse and the world already has the structures that make it exact.** The recommended light is
   a *deterministic* field, not a noisy one: a camera-centred, world-snapped clipmap of **ambient-cube irradiance** (the six axis faces, which
   are the only normals a voxel world has), filled by a compute pass that, for each cell, **sums the contribution of an emitter-tree cut** and
   tests each node with shadow rays through the coarse occupancy volume that S21's sun shadows already need (TASK-S21-03). Surfaces (near meshes and
   the far march) read it with a trilinear fetch. A cell's value depends only on the world (emitters, occluders), never on the camera, a frame number or a history,
   so **it does not flicker in time**: a camera move changes only which cells are resident. *Deterministic is not the same as smooth*: in a penumbra one ray per node
   leaves a fixed spatial speckle (40 % RMS of the node's share at K = 1, [M]); the design splits a node whose four rays disagree (2.6 %, section 3.3).
2. **Material side.** One optional `glow` per material (linear radiance relative to a stated reference white, a sRGB-chosen hue, surface or
   volume), an optional per-cell scale byte where it varies, and the data look ignores all of it: it is the identity on colour maps because
   glow is only ever *added* in the beauty look's shader path (section 2).
3. **The emitter tree is the mass tree's twin.** A node holds *integer fixed-point flux in six face directions plus an isotropic channel (linear RGB), the integer first and second moments of
   flux about the node's corner, and the reach*: all additive integers, so a merge is exact and independent of order and thread count (section 4.1). With the flux-weighted centroid the node's
   *typical* error falls as `0.1 (s/d)²` (0.96 % at `d = 3 s`), against `∝ s/d` for a geometric centre [M]; but the *worst* case (two equal emitters at opposite corners) is
   **about 21 times the fit** [M, new], so the fit is a typical value, never a bound. The cut therefore uses the **rigorous** gate `3 A₂/(d − e)⁴ ≤ ε·Φ/d²`, which is 8 to 40 times
   loose against typical emitters. On a sparse 300-lamp town that costs a cut of **124 nodes on average at ε = 5 % and 196 at ε = 1 %** (fit rule: 39 and 106) [M]; the "12 nodes" of the first draft was a guess and is withdrawn.
4. **Level of detail costs nothing extra if lighting uses its own cut.** The cut for a cell is chosen by the gate from the cell's *own fixed* distance to each node (world-snapped cells, so a pure function of the world: no camera history, no ratchet).
   Coarse nodes of the *world* octree are always resident, so a far or unloaded lamp still lights its neighbours; a node splitting changes the **unshadowed** field at a cell by at most the gate's ε (visibility is a separate criterion, section 3.3).
   The drawn glow of a coarse cell is the *area-weighted mean radiance* of its surface, so flux is conserved exactly through every level (the control, "any cover emits", inflates power 1.4 to 1.7 in the toy [M]).
5. **Flood-fill light (Minecraft's) is kept only as the cheap tier.** Against one emitter's true `1/r²` its lit region is a lattice octahedron (the lattice reach along an axis is 1.83 times the reach along a body diagonal in Euclidean cells; the continuum value is √3),
   it lights points a straight ray cannot see (level 8 behind a wall off a one-cell hole), and `max` combining of two colours is wrong by up to 50 % where they overlap [M]. How far its brightness is from `1/r²` depends on the display curve chosen,
   so no single "error" is claimed. It is incremental, exact in integers and runs on the CPU in the browser, so it is the web and phone rung, labelled an approximation.
6. **Methods not recommended first**, with reasons in section 3: light propagation volumes, voxel cone tracing, DDGI, ReSTIR, radiance cascades (excellent in 2D; in 3D every cascade costs as much as the last unless probes are sparse and surface-aware [W]).
7. **Budget [G].** Light volume: 64³ cells × 6 faces × 8 bytes (`rgba16float`) = **12.0 MiB a level, 36 MiB for three**, read in the fragment stage through three sampled textures and no storage buffer.
   The cut is 40 to 200 nodes a cell on a sparse 300-lamp town [M], so the initial fill of three levels is an estimated **1 to 10 s once, progressive** (coarsest level first); afterwards a camera step updates one slab (4 096 cells, 1.6 % of a level) and edits dirty bricks, well under 1 ms a frame at walking speed.
   Every figure is an estimate; the first slice measures.
8. **Ten tasks, TASK-S21-07 to 16** (section 9), each with a pass criterion and a control arm that fails when the property is broken. The voxel GI the plan names in §5 is not yet a task, so S21-15 adds it and S21-16 (emitters in the GI) is blocked on it.

## 1. What exists [R]

| Piece | Where | What it means for light |
|---|---|---|
| Material | `crates/cav-sim/src/materials.rs` `MaterialSpec`: `label`, `density`, `colour` (sRGB `#rrggbb`), optional elastic and thermal fields, `deny_unknown_fields`, JSON schema with `x-unit`; library `scenes/materials.ron` | A new optional field is a schema change and a library change; thermal `emissivity` is **not** in the spec yet (S13's heat note plans it) and is *infrared*: the visible field must not share its name. I call the visible one `glow`. |
| Mesh vertex | `ChunkVertex { cell, attributes: [face, material, 0, 0] }` (`voxel-lighting.md` §2 [R]); AO takes one spare byte | One byte is left for a per-cell glow scale. Greedy merging must then also key on it. |
| Far march | `world_common.wgsl` `march`, `cell_set`; bricks 32³ bits (`BRICK_SIDE = 32`, `SUB_SIDE = 8`, `world.rs`) | A hit knows its cell, face and material: glow is a palette lookup there. |
| Shared ray query | `crates/cav-core/src/voxel/ray.rs`: hierarchical DDA, exact per-crossing planes, `MAX_RAY_STEPS = 2²²` | The CPU reference for a shadow ray; its GPU twin is what S21-03 builds over the coarse occupancy volume. |
| Mass tree | `voxel/summary.rs`: raw moments about the node's geometric centre, absolute moments `A_k`, reach `e`, additive, bounds | The model for the emitter summary and its error bound. |
| Lighting today | one directional term; S21 plans AO, sun, sky, tone curve, sun shadows, looks as data (`REBUILD.md` §9 S21; `tasks.yaml` S21-01 to 06). Voxel GI by tracing the coarse volume with a budget toggle is named only in §5's survey row (`REBUILD.md:253`) and has **no task and no S21 row text** | Emission is planned nowhere; the GI is not yet a task, so S21-15 adds it and S21-16 (emitters in the GI) depends on it. |
| LOD | `docs/research/lod-transitions.md` (merged to `main`, 6 Dec; PR 386): coarse cells store an occupancy **fraction**, a normal, a mass-majority material, built bottom-up; selection by screen-space error with a ratchet; one invisible change per node | The emission of a coarse cell must be stored the same way (a sum). The note is now on `main` (PR 386); this note uses from it only the fraction-based coarse cell and the +36 % mass figure, and its tasks (`TASK-S25-55` to `61`) may change. |

---

## 2. The material side

### 2.1 What is stored

```
glow: Some((                       // absent = does not emit; the default
    colour: "#ffb060",             // sRGB hue the author picks; used only for its chromaticity (see below)
    radiance: 40.0,                // linear, relative to the look's reference white; see "units"
    mode: Surface,                 // Surface (opaque matter emits from its exposed faces) or Volume (a flame, plasma: each cell emits in all directions)
))
```

**Units.** `radiance` is the *radiance leaving a face along its normal*, in **linear scene-referred units where 1.0 is a perfect white diffuse
surface lit by the look's sun at normal incidence** (so the same unit as the sun-lit albedo the shader already produces, `voxel-lighting.md` §4).
It is dimensionless and relative on purpose: the engine has no absolute exposure, and an absolute `cd/m²` would need one. Colour in, `linear_rgb = radiance × normalise(srgb_to_linear(colour))` with the normalisation so that
the *luminance* of `colour` is 1: **hue and brightness are separate numbers**, so an author brightens without shifting colour. A Lambertian face of area `A` with radiance
`L` has flux `Φ = π L A` and, at a distance `r` along its normal, irradiance `E ≈ L A / r²` [D]. A receiver of albedo `ρ` then has outgoing radiance `ρ E / π`. Starting values (design guesses [G], to be tuned by eye in the slice): a screen 0.3 to 1, a lamp or window 30 to 200, lava 20 to 60,
a night-time indoor scene wants the sun at 0.02 to 0.1 of that white. Because values exceed 1 the shading must tone-map **after** adding glow (the slice's neutral curve, TASK-S21-02); until a bloom pass exists
no HDR target is needed, because the tone curve runs in the same fragment shader.

**Where it varies.** (i) Per cell, a **glow scale byte** (0 to 255 mapping to 0 to 1 of the material's radiance, or a log curve if the slice finds banding), in the near mesh's last spare vertex byte and in a body's per-voxel sidecar; greedy merging adds it to the merge key
(`voxel-lighting.md` §3.1's rule: merge only on equal values, and on no change along the merge axis). (ii) A **cell-hash jitter** like S21-05's colour jitter is a *look* rule and applies to albedo only: emission must not
flicker with a hash that changes with level, and light is computed from the stored scale, not the drawn one. (iii) **Temperature** (S13) is the physical way glow varies: a hot body should glow by its Planck radiance. It needs the heat field and a temperature-to-colour table, so it goes in `plan/IDEAS.md`; the `glow` record must leave room for it (a `source: Fixed | Temperature` field later), not implement it.

**Hue and RGB.** Coloured light times coloured albedo is multiplied channel by channel in linear RGB. That is not the spectral product (metamerism): the difference is small for desaturated light and visible for saturated light on saturated surfaces
([Meng et al. 2015, tristimulus rendering [S]]). The look is stylised voxels, not a spectral renderer: accept it and say so in the docs and the data look's badge; do not spend a slice on spectra.

### 2.2 Beauty look versus data look

The data look is a statement about pixels: a field's colour map reaches the screen unchanged (`voxel-lighting.md` §8). So:

- **Data look:** glow is **not read**. The palette uploads `glow` in a separate buffer the data-look shader never binds; an emissive material shows its ordinary `colour`. A property of the draw, therefore testable bit for bit (section 8, T1, T2).
- **Beauty look:** `look.glow` has three values, `Off` (as data), `Glow` (the emitting faces show `albedo-or-emission`; no light on neighbours) and `Lit` (the light volume of section 7). Glow adds `L_e` to the surface's outgoing radiance, before the tone curve; the lit term adds `ρ E / π`.
- **Mixed.** A colour map on an emissive material in the beauty look: the colour map replaces *albedo*; glow stays the material's. The badge `lighting shifts colours` (S21-06) appears whenever `Lit` is on and a colour map is shown, as for the other beauty layers.

---

## 3. Methods for coloured light from many voxel emitters

### 3.1 The first fact to settle: a voxel emitter is not a point [M]

A cube emitter of side `a` (Lambertian faces, radiance `L`) lights a receiver plane. Exact value: the sum over the visible faces of `L π F`, with `F` the polygon's form factor (Lambert's formula, the Nusselt analogue; [Schröder & Hanrahan 1993 [S]]),
checked by flux conservation (T3). The stand-ins are the visible faces as point sources (one, 2×2 or 3×3 per face), each with its own cosines. **The first draft of this note
tested one angle (45°), where the one-point error happens to change sign, and quoted "1.3 % at 3a"; the review caught it.** `emissive_audit2.py` sweeps 300 directions over the receiver's hemisphere (cube wholly above the plane) and reports the **worst** error:

| r / a | 1 point per face: worst, of exact \| of normal-incidence E | 2×2 per face | 3×3 per face |
|---|---|---|---|
| 3 | 6.2 % \| 6.9 % | 1.4 % \| 1.6 % | 0.63 % \| 0.70 % |
| 4 | 3.9 % \| 3.3 % | 0.93 % \| 0.79 % | 0.41 % \| 0.35 % |
| 6 | 1.8 % \| 1.3 % | 0.44 % \| 0.31 % | 0.20 % \| 0.14 % |
| 8 | 1.0 % \| 0.64 % | 0.25 % \| 0.16 % | 0.11 % \| 0.07 % |
| 12 | 0.41 % \| 0.26 % | 0.10 % | 0.05 % |

(The second number divides by the irradiance the emitter would give at normal incidence at that distance: a grazing receiver is dark, so its relative error matters less. The single-point-at-the-centre stand-in is wrong to first order in `a/r`: 10 % at 3a, 5 % at 6a, 2.7 % at 12a, at 45°.)

**Rule that follows** (replacing "six faces inside about 3a"): a *leaf* emitter is evaluated **exactly (Nusselt rectangles) inside 4a**, as **2×2 points per face from 4a to 8a** (worst 0.8 %) and as **one point per face beyond 8a** (worst 0.64 % of normal-incidence irradiance, 1.0 % of the exact value at the same distance; the budget is stated against the normal-incidence measure because grazing light is dark); a *node* is
evaluated with its six face-flux lobes at its flux-weighted centroid, only when the gate of section 4.2 passes. The evaluator's own error therefore stays at or below the 1 % budget before the tree adds its share; the tree's share is separate and bounded by the gate.
Grazing arrangements where the cube straddles the receiver's horizon are clipped (the polygon is cut at the plane), which the closed form also does; the audit excludes them and the builder's test includes them against Monte Carlo.

### 3.2 The methods

| Method | What it gives | Known artefacts and costs | For Cavendish |
|---|---|---|---|
| **Flood fill, Minecraft style** (integer light level per cell, one step of loss per cell in taxicab distance, opaque cells stop it, water costs 3 [W]); RGB by one flood per channel or a packed 3×4 bits | Cheap, incremental (add and remove queues), CPU-only, exact integers, no flicker. Lamp range is a few cells (15 levels). | Octahedral shape (a lattice reach 1.83 times longer on an axis than on a body diagonal at level 20; at Minecraft's own level 15 the axis reach is 14 cells against 8.1 Euclidean cells on a diagonal, the continuum ratio being √3 [M]); a decay linear in steps, not `1/r²` (its distance from `1/r²` depends on the display curve chosen, so no single error figure is quoted); leaks round corners and through a one-cell hole (level 8 at 6 cells off the hole's line [M]); `max` combining of overlapping colours (wrong by up to 50 % [M]), so lamps do not add; light behind thin walls. | **The cheap rung** (web, phones), and a source of fake bounce. Not the reference. |
| **Light propagation volumes** (Kaplanyan & Dachsbacher 2010 [S]) | Diffuse GI from reflective shadow maps injected into a 3D grid of SH, propagated a few steps. | Needs RSMs (a shadow-map style pass the engine has not got and does not want, `voxel-lighting.md` §5.1), one bounce, light leaking, low angular resolution (L1 SH). | Not for emitters. Its idea, a grid of directional radiance propagated, is the flood fill in SH form. |
| **Voxel cone tracing** (Crassin et al. 2011 [S]) | A mip-mapped voxel volume of radiance and opacity, cones traced for diffuse and specular. | Needs per-voxel normal and radiance, filtered anisotropically; cones leak and over-darken; 4 to 8 cones per pixel; memory-heavy. The engine's coarse volume is **binary or fraction**, not radiance. | Rejected for emitters: a tree cut is exact where cones are filtered. Useful later for glossy, which is out of scope. |
| **DDGI** (Majercik et al. 2019 [S]) | Probes on a grid, rays traced from each (hardware or software), irradiance and depth stored in octahedral maps, hysteresis blending, probe visibility against leaks. | Needs ray tracing per probe per frame, a depth test per sample, probes in solid cells relocated; noise averaged by temporal hysteresis, which **lags** when lights move or are edited. | The right *shape* as the light volume (a field around the camera, read by a fetch), but with exact tree-cut sums instead of rays it has no noise and no lag; DDGI is the GI upgrade. |
| **ReSTIR DI** (Bitterli et al. 2020 [S]) | Real-time direct lighting from millions of emissive triangles: per-pixel candidate lights, reservoir resampling in space and time, one shadow ray. | Needs a denoiser, motion vectors, history buffers; designed for ray-tracing hardware; shadow rays dominate. | Not now: the deterministic volume avoids per-pixel estimation. A light tree is a known way to supply candidates to resampling (Moreau et al. 2019 pair a light hierarchy with reservoirs [S, not re-read]), so a per-pixel top-K tier (rung 4) is where it would go. |
| **Stochastic many-light sampling with a tree** (Lightcuts, Walter et al. 2005 [S]; adaptive tree splitting, Conty Estevez & Kulla 2018 [S]; also Moreau et al. 2019 [S]) | A light tree of power, bounds and orientation cones; per shading point choose a cut or sample by descent with the importance of each child. | One sample per pixel is noisy: in my test (1000 emitters, lognormal power) the RMS error is **78 % at N = 1, 41 % at 4, 20 % at 16, 5.1 % at 256**, against 293 % uniform and 153 % by power alone [M]; the predicted ten-fold gain over uniform sampling **was not met** (3.8×; stated before running, see the script's header). Needs temporal accumulation and a denoiser. | The *tree* is exactly right; sampling it per pixel is the quality tier, not the default. A **deterministic cut per volume cell** removes the noise (the volume's cells are few and fixed). |
| **Radiance cascades** (Sannikov; Osborne & Sannikov, arXiv 2408.14425 [W]) | A hierarchy of probe grids with doubling spacing and branching angular resolution so that one level's penumbra condition is met by the next; merged top-down; exact in 2D. | In 3D the cost per cascade is set by the branching factor `K` against `2^d`: with `K = 4` in 3D every cascade costs the same, so the lowest ones dominate and most probes are wasted in empty space; sparse surface-aware probes are the proposed fix (Split RC, arXiv 2607.20384 [W], abstract only). | A real candidate for the GI rung (S21-15), because emitters then cost nothing extra. Not the first emitter implementation. |

### 3.3 Shadowed or unshadowed

Unshadowed emitter light is nearly free and wrong in the way that matters: a lamp in one room lights the next room through the wall. The flood fill is "shadowed" by path length through air only. The
light volume gets **shadow rays per (cell, node)** through the same coarse occupancy as the sun shadows, with a per-frame cap and a badge as for S21-03.

**What a ray ends on.** An emitter face is part of solid matter, so a ray to "a point in the node" would start inside matter. The target of a ray is the **air cell in front of an emitting face** (the face's centre offset half a voxel along its normal); the ray stops when it reaches that cell, and a face whose front cell is solid
(a block placed against a lamp) is not an emitter at all (section 4.1).

**What one ray per node costs in accuracy [M, `emissive_audit2.py` H and H2].** A node of 16 emitters in a bar, a half-plane occluder through its middle, 0.5 m cells, penumbra cells only, error as a fraction of the node's contribution:

| scheme | rays per penumbra cell | RMS error |
|---|---|---|
| one hash-chosen ray (K = 1) | 1 | **40 %** raw, 28 % after a two-cell trilinear average |
| K = 4 hash-chosen | 4 | 19 % raw, 14 % averaged |
| K = 8 hash-chosen | 8 | 12 % raw, 8.4 % averaged |
| K = 8 stratified | 8 | 5.9 % |
| **adaptive: four stratified rays, split the node into its halves if they disagree, recurse to single emitters** | **15.5** | **2.6 %** |

So the first draft's "noise-free" was wrong for penumbrae: a single ray gives a *fixed* speckle (same every frame, hence no flicker, but visible as noise on the floor next to a pillar's shadow). The recommended rule is the last row: **a node whose four stratified rays disagree is split and
each half retested** (cells fully lit or fully shadowed cost four rays, penumbra cells about sixteen). A large emissive area (a lava lake) is handled the same way, down to single faces. The cap on rays per frame, not the accuracy, is what throttles this, and the badge says when penumbra quality was lowered.

### 3.4 Temporal accumulation and denoising

For the recommended volume there is nothing to denoise. For rung 4 (per-pixel top-K emitters for sharp contact shadows next to a lamp) use what `voxel-lighting.md` already cites for the sun and AO: blue-noise rays advanced by the golden ratio, reprojection, spatial blur [Gustafsson 2018 [S, read in the earlier note]]. Rung 4 is the only place a history buffer is needed.

---

## 4. Level of detail

**Rule: the light is a function of the world, the cut is a function of the world and the cell's own fixed position, and the drawn level changes neither.**

### 4.1 Storing emission in nodes

An emitting *face* is a face of an emissive solid cell whose neighbour across the face is air (or a non-solid, non-emitting cell). Covering it with a block removes it from the emitter set; the edit therefore dirties the emitter summaries of the **six neighbours** of every changed cell, not only the changed cell.
A face contributes `Φ = π L A` (A = voxel face area) to the lobe of its normal. A cell with `Volume` mode contributes to a seventh, **isotropic** channel instead (so a flame is not 1.73 times too bright on a body diagonal, which six Lambert lobes would give for the sum `Σ max(d̂·ω, 0) = |ω|₁`).
A node holds: the seven RGB fluxes, the **first and second moments of flux** about the node's corner, and the reach.

**Exactness (answers the review's "bit for bit versus 1 ulp").** Flux is stored as **unsigned integer fixed point** (`u128`, one unit = 2⁻¹⁶ of a radiance-1 voxel face's flux), positions are integer half-voxel coordinates relative to the node's corner (faces sit at half-integers of the cell grid), the first moment `Σ Φ·x` is an `i128` and the second `Σ Φ·x²` a 256-bit integer (two `u128` limbs, software add). **Ranges (checked, answering the review's overflow finding):** `radiance` is validated to at most 10⁴ (≈ 2¹³·³), so a face is at most 2²⁹·³ units; a world of 2⁴⁰ emitting faces (10¹²; the world has about 10⁹ surface faces) gives a flux sum of at most 2⁶⁹·³; the root's side is at most 2⁴¹ half-voxels, so `ΣΦx` is at most 2¹¹⁰·³ (fits `i128`), `ΣΦx²` at most 2¹⁵² and the numerator of `A₂` (below) at most 2²²¹ (fits 256 bits). **Every addition is checked**: a total that would overflow is refused with a named error (`EmitterFluxOverflow`), never wrapped (T12's control).
Integer addition is associative and commutative, so **merged equals unmerged bit for bit, in any order and on any thread count**, and no float rounding enters the summary. A parent's moments are taken about the parent's corner, so a child's are **shifted by an integer offset `t`** (exact: `ΣΦ(x+t) = ΣΦx + tΣΦ`, `ΣΦ(x+t)² = ΣΦx² + 2tΣΦx + t²ΣΦ`, all integer), unlike `Summary::shifted`'s rounding; the evaluator converts to floats at the point of use, once, by the same arithmetic on CPU and GPU.
The flux-weighted centroid is `Σ Φ x / Σ Φ`, the second moment `A₂ = Σ Φ |x − c|²` is `Σ Φ x² − |Σ Φ x|²/Σ Φ`, both from the integer sums. Colour channels are summed independently.

### 4.2 Choosing the cut

For a receiver at distance `d` from a node (centroid `c`, reach `e`, flux `Φ`, second moment `A₂`) use the node when `d > e` and the **rigorous gate** `3 A₂ / (d − e)⁴ ≤ ε · Φ / d²` holds, else descend; a leaf is evaluated by the rule of section 3.1.
Derivation [D]: the dipole about the flux-weighted centroid vanishes, the Hessian of `ρ⁻²` has operator norm `6 ρ⁻⁴`, so the second-order remainder is at most `½ · 6 · A₂ / (d − e)⁴`; with the Lambertian cosines the Hessian norm is at most 5.92 over 4 000 random draws (the review's check), so the same bound holds.
The audit confirms the gate holds in every case tried and is 8 to 40 times loose for typical emitters. **Its price (measured, sparse town, 300 lamps in 400 × 400 × 10 m, 200 receivers): a mean cut of 124 nodes at ε = 5 % (max 162) and 196 at ε = 1 % (max 225); the typical-error fit `0.1 (s/d)²` would give 39 and 106.**
The fit is *not* a bound: two equal emitters at opposite corners of a node err by 22 % at `d = 3 s`, 13 % at `4 s`, 3.5 % at `8 s`, **21 to 22 times the fit** [M]. Default `ε = 5 %` rigorous (typical delivered error then about 0.3 %); the slice measures the delivered error distribution on a real town and may tighten ε if the cut allows.
Emitters beyond `r_cut` (section 5) are dropped, which limits the cut further. **Cap (reconciled with the measured cut).** The measured maximum is 225 nodes (ε = 1 %), so the per-cell cap is **256 nodes**, above it. If a cell's cut would exceed 256 the cell's ε is **raised** (a looser gate) until it fits, never by dropping nodes (dropping would break the gate's bound), the cell's ε is recorded, and the badge says how many cells ran above the target. T8 includes a scene with more nodes than the cap, with the cap off as the control for the cost and the reported ε as the check on the bound.

### 4.3 No pops, and why there is no ratchet

The first draft added a "ratchet with hysteresis" borrowed from the LOD note's geometry rule. **It is withdrawn for light.** Cells are world-snapped, so the distance from a cell to a node is a constant of the world; the gate is then a pure function of (cell, node), the cut of a cell never changes while the world does not, and
a camera move changes only *which cells are resident*, never a cell's value. A history-dependent cut would contradict the bit-identical-scroll test (T6) and relight-equals-rebuild (T10), which a pure function satisfies.
A node does split or merge when the **world** changes (an edit, a chunk arriving); that change is bounded by the gate's ε for the unshadowed sum, and the shadow part is bounded by section 3.3's criterion. The mutable thing is the world, which is the intended change.
(The LOD note's ratchet governs *geometry*, whose selection depends on the camera; the light does not.)

### 4.4 Far emitters, coarse draws, rulings

- **Far and unloaded emitters.** The world octree's coarse nodes are resident for the whole world and carry the summaries, so a lamp in an unloaded chunk is its node's flux at the node's centroid. When the chunk arrives the field changes by at most the gate's ε for the unshadowed term, plus the (intended) shadows of the new geometry; shadow rays see its coarse cells first.
- **Drawing a coarse emitter.** A coarse cell's drawn glow is `Σ L_i A_i / A` over its emitting surface (area-weighted mean radiance; zero if none), so a lamp one voxel across, drawn at the next level as a bigger dimmer face, has the **same flux and the same average pixel colour**: the prefilter a sub-pixel bright dot needs, which keeps a 0.1-pixel lamp at 200 m from flickering.
  The control (any-cover: a covered cell emits at its brightest child's radiance) inflates power 1.4 to 1.7 in my toy [M] (the building mass at the same rule is +36 % in the LOD note's own measurement [lod-transitions, M]).
- **Rulings.** The owner's rulings (an LOD change happens once and invisibly) concern the *drawn* level, which emission does not touch. Light changes only with the world, by the bounds above. This note's LOD facts used from `docs/research/lod-transitions.md` are limited to the fraction-based coarse cell and the "+36 %" figure; that note is now on `main` (PR 386), and nothing here depends on its tasks.

## 5. Streaming and editing

- **Streaming.** Emitter summaries are sidecars in the world octree's nodes, saved and streamed with them (the S25 compressed chunk format gains the integer flux and moments). A chunk's arrival adds its emitters and shadows, which dirties **volume bricks (8³ cells) within the cut-off radius** of its emitters and of its geometry as occluder.
- **Cut-off radius.** `E_min` is the irradiance below which the display step cannot show the light: **`E_min = 2⁻¹⁰ · π`**, i.e. 2⁻¹⁰ of the irradiance of a white diffuse surface in the unit radiance of section 2 (a sun-lit white has `E = π`). A face of area `A` and radiance `L` reaches `r_cut = sqrt(L A / E_min)`: **45 m** for `L = 100`, `A = 0.0625 m²` and **9 m** for `L = 4` [D] (the first draft used `E_min = 2⁻¹⁰` and so overstated both by √π).
- **Edits.** Placing, removing or recolouring an emitting voxel, or **covering or uncovering an emitting face** (which changes a neighbour's summary, section 4.1), updates summaries along the path to the root (O(depth), as `Octree::update_with` does for mass, `octree.rs:228` [R]) and dirties bricks within `r_cut` of the emitter. Placing an *occluder* dirties the bricks within `r_cut`
  of any emitter whose cut includes a node within `r_cut` of the edit (conservative; the slice measures how conservative).
- **Relight equals rebuild.** The incremental path equals a fresh build bit for bit (T10); the control skips the dirty step.
- **The intended change** (a lamp placed) fades in over ≈ 150 ms (a per-brick blend); that is not a level change.
- **Scrolling.** The camera moving updates a *slab* per cell step (64² = 4 096 of 262 144 cells, 1.6 % of a level) by toroidal addressing; the cell's value is recomputed from the world as it enters **and is bit-identical to what any other camera position computes for that cell** (T6), because the cut is a pure function (section 4.3). The level blend of section 5 is applied **at fetch time** (two levels sampled and mixed in the shader), never stored in a texture, or a cell's stored value would depend on the camera.
- **Reach and seams.** Three levels at 2, 4 and 8 voxels per cell (0.4 to 0.5 m at the town's pitch) cover about 26, 51 and 102 m across (radii 13, 26, 51 m): **beyond the outer level a surface gets no emitter light**; `r_cut` of a bright emitter can exceed that (45 m for `L = 100`), and a very bright area (a lava lake) more.
  Rule: the outer level's pitch is raised until its radius reaches the largest `r_cut` present, up to a cap, and a badge says `emitter light clipped` past the cap. **Seams:** the coarser level's values are blended in over the outer eighth of each finer level (the sun cascades' rule); the step across a seam must be at most 2 % (T6b).
  The shadow rays start from the camera-centred coarse occupancy of S21-03, whose own extent bounds how far a shadow ray can see: a ray leaving it is treated as unshadowed and the badge says so.

## 6. WebGPU and the 1660 SUPER

**WebGPU limits that bite** [W for the defaults, S for the rest]:

| Limit | Default | Consequence |
|---|---|---|
| `maxStorageBuffersPerShaderStage` | 8 | The light pass binds: emitter tree, occupancy volume (if a buffer), palette glow, dirty list. ≤ 8 even with the existing far-march bindings **only if the fragment stage reads the light by texture**: it does (three sampled textures, no storage buffer). |
| `maxStorageTexturesPerShaderStage` | 4 | One write target per level in the compute pass: ≤ 3. |
| `maxTextureDimension3D` | 2048 | 64³ × 6 faces stacked along one axis is 64 × 64 × 384: fine. |
| Sampled textures per stage | 16 | Six faces × three levels as separate textures would be 18: **stack the six faces in one 3D texture per level** and clamp the fetch to the face's slab by hand (half a texel in from each face's ends). |
| Storage-texture formats | write-only `rgba16float` is in the core list; **read-write storage textures are limited to `r32float`/`r32uint`/`r32sint`** (from the spec as I know it; the builder confirms) | Ping-pong two textures for the temporal blend and the fade; no in-place read-modify-write of an `rgba16float`. |
| Filtering | `rgba16float` is filterable in core; `r32float` filtering needs `float32-filterable` | Use `rgba16float`; the earlier note reached the same choice for the sky. |
| Compute | 256 invocations a workgroup, 16 KiB shared by default | A cell per invocation in 4×4×4 groups; per-cell cut of up to 256 nodes in a loop (the cap of section 4.2; the measured mean is 124). |

**Memory.** 64³ × 6 × 8 B = 12.0 MiB (12.6 MB) a level, 36 MiB for three; the emitter tree is a sidecar per emitter-bearing node (seven RGB fluxes as `u128` = 336 B, the integer moments about 130 B, reach: ≈ 500 B on the CPU; the GPU copy converts to `f32`, ≈ 100 B) and `0` for a world without emitters. The pass is not compiled in when `look.glow = Off`.

**Cost [G, unmeasured; the cut sizes are measured, section 4.2].** Initial fill of one level: 262 144 cells × a cut of 40 to 200 nodes (124 mean at ε = 5 %) × 4 rays (about 16 in a penumbra) × about 10 hierarchical steps ≈ 10⁹ steps; three levels ≈ 3 × 10⁹ steps, which on a 5 TFLOP/s, 336 GB/s card (the published figures [S]) is **1 to 10 s once**, so the fill is **progressive** (coarsest level first, the near level refining over the following frames, each frame capped).
Steady state: walking at 4 m/s over 0.5 m cells is 8 slab updates a second, each 4 096 cells × 124 × 4 × 10 ≈ 2 × 10⁷ steps, which averages well under 1 ms a frame; an edit dirties bricks. The pass is independent of screen resolution. The slice measures this first and caps it per frame with a badge, as S21-03 caps shadows (`voxel-lighting.md` §9).

### The quality ladder (a `LookSpec` field, `look.glow`)

| Rung | What it does | Cost [G] | Where |
|---|---|---|---|
| 0 Off | glow ignored; **bit-identical to today** | 0 | the data look; the default off for the figure look |
| 1 Glow | emitting faces show `L_e`; nothing else changes | ~0 (a palette lookup) | every device |
| 2 Flood | an RGB flood-fill volume (CPU, incremental) lights neighbours, unshadowed beyond the path | CPU µs per edit; 1 texture upload | web, phones, weak GPUs |
| 3 Volume (**default**) | the light volume of section 7 | ≤ 0.5 ms steady | the 1660 SUPER, desktop WebGPU |
| 4 Sharp | rung 3 + per-pixel shadowed top-K emitters (K = 2 to 4) with temporal accumulation | 1 to 3 ms | faster GPUs; measured later |
| 5 Bounce | emission as a source in the S21 voxel GI | GI's budget | after S21-16, on a faster GPU |

The renderer picks the highest rung inside the per-frame cap and says so in the badge, never silently.

---

## 7. Recommended design

```
 emitters (voxel faces with glow)                        occupancy (S21-03 coarse volume)
        │ bottom-up sum                                          │
        ▼                                                        │
 emitter tree = sidecar on the world octree                      │
   node: 7 × RGB flux (six faces + isotropic), integer moments, reach                │
        │ cut by the rigorous gate, a pure function of (cell, node)    │
        ▼                                                        ▼
 light volume pass (compute, per level, dirty bricks and the scrolled slab only)
   for each cell, for each cut node: E_face(n) += Σ_d Φ_d max(d̂_d·ω,0) max(n·ω,0) V(cell,node) / (π r²), for the six n
        ▼
 3 levels × 64³ × 6 faces, rgba16float, world-snapped, solid cells filled by dilation
        ▼
 shade(): out = albedo ⊙ E_face(n)/π [trilinear, normal-offset by half a cell] + L_e [glow] → tone curve
   (the data look never reaches this code)
```

Decisions (the first four are the ones worth a second look; the review changed 2, 4 and the cut rule):

1. **Surface emission is Lambertian; per-face flux in six directions.** The voxel world's normals are the six axes, so the summary needs no cone.
2. **Light is a deterministic volume, not a per-pixel estimate.** Flicker-free (a pure function of the world), edit-friendly, the same code on CPU and GPU; penumbra speckle is bounded by the adaptive ray rule (section 3.3), not zero.
3. **Hue and brightness are separate; radiance is relative to the reference white.** No exposure model yet.
4. **GI later takes emission from the same palette, and emitters are excluded from the first GI hit so nothing is counted twice** (section 8 T9).
5. The **volume cell is 2 voxels at the first level** (0.4 to 0.5 m for the town), then 4 and 8: cells are bigger than the glow's own faces, so the first fetch is smooth; a normal offset and a solid-cell dilation stop the dark edge that a bilinear fetch next to a wall gets; a thin (one-cell) wall leaks a little because the cell straddles it: the leak is bounded by the *shadow ray's* test per cell (the cell centre in air sees the lamp through no wall) and the leak test (T5) sets the cell size by measurement.

### Builders' records

6. **TASK-S21-07 (glow as material data).** Built as designed in §2 with these choices (full record: [`emissive-light/TASK-S21-07-report.md`](emissive-light/TASK-S21-07-report.md)): `glow.radiance` is validated finite, above 0 and at most 1e4 and `glow.colour` a non-black `#rrggbb`, by path; the glow palette is `[r, g, b, kind]` a material (kind 1 surface, 2 volume), empty when nothing glows, uploaded to a buffer of its own that no shader binds, so the colour palette is a function of the colours alone; the per-cell scale is `ChunkVertex.attributes[2]` and bits 24 to 31 of a packed quad's word 1, made by a merge-key remap around the unchanged S25-46 mesher (quantised by dropping low bits when a chunk has more than 255 (material, scale) pairs); a body's scales are a sparse `GlowSidecar`; the saved-world file keeps glow in material mask bit 6. The world's own mesh path still uses the unscaled mesher until the light reads the byte (S21-08/09), so a world with glow draws as before.

---

## 8. Tests: criteria first, with control arms

Criteria are written here before any builder measures; numbers marked (audit) come from `emissive_audit.py` and `emissive_audit2.py` and set a tolerance with margin. A tolerance moves only with a line in the slice notes. The controls are *constructed* versions of the same code with the property broken; each must fail the test, or the test is not accepted.

| # | Property | Pass criterion | Control arm (must fail) |
|---|---|---|---|
| T1 | **Data look unchanged bit for bit** | with `glow` materials in the scene, `look = data` renders the same bytes as the same scene with the `glow` fields removed, and as `main` before S21-07; golden images, GPU tier | the beauty look with `Glow` on must differ at the emitting pixels |
| T2 | **Colour map exact under emitters** | field-coloured pixels equal the colour map in a scene with emitters, in the data look | beauty look with `Lit` on shifts them and shows the badge |
| T3 | **A single emitter lights a known room** | cube emitter (`a` = 0.5 m, `L` = 1) at the centre of a closed 8 m room with black walls. (a) The leaf evaluator (exact below 4a, 2×2 per face to 8a, one point per face beyond) against the Nusselt sum over 300 directions per r/a ∈ {3, 4, 6, 8, 12}, **including grazing cubes against Monte Carlo**: worst error ≤ 1 % of the normal-incidence irradiance (audit: 0.8 % at 4a with 2×2, 0.64 % at 8a with 1 point). (b) Sum of irradiance × area over the six walls equals the flux `6π L a²` within 0.5 % (audit: +5.8e-4). (c) A `Volume`-mode emitter: irradiance on a sphere of 200 receiver directions at 4 m agrees within 1 % | (a) the one-point-per-face rule everywhere fails at 3a (audit 6.2 %) and the one-point-at-the-centre rule fails at 6a (4.9 % at 45°); (b) a quadrature dropping one wall misses by 16.6 % (audit); (c) a `Volume` emitter evaluated with six Lambert lobes is up to 73 % too bright on a body diagonal |
| T4 | **Colours add linearly** (the implementation, not the arithmetic) | run the whole light pass three times on the same world: emitter A alone, B alone, both. Every volume cell of "both" equals the sum of the other two to 1e-12 relative (CPU, `f64`) and to 2⁻¹⁰ relative on the GPU, on every face | the accumulation switched to a per-channel `max` (audit: wrong by up to 49.8 %) |
| T5 | **Shadows are where they should be; a wall does not leak; a penumbra is smooth enough** | a 1×1 voxel pillar between a lamp and a floor: the shadow's centre and width within one volume cell of the geometric shadow. Behind a one-voxel wall the irradiance is below 2 % of the unobstructed value 2 voxels either side. In a half-plane penumbra the RMS error of the visible fraction is ≤ 5 % of the node's contribution (audit, adaptive four-ray rule: 2.6 %) | the unshadowed volume fails the wall test; a single ray per node fails the penumbra test (audit: 40 %); the flood fill fails the wall test by design (level 8 behind the wall) |
| T6 | **No flicker when the camera moves** | for a fixed world and 200 camera positions along a path, every volume cell's value (by world coordinates) is **bit-identical** to the value from any other camera position that has it resident; 60 frames at a fixed camera give identical bytes | a volume centred on the camera without world snapping; a per-frame random dither of the shadow ray: both must fail |
| T6b | **Level seams** | the blend is applied at fetch time; across it the irradiance step is at most 2 % along a straight path through a lit room (the slice measures first and states the value) | the levels without the blend (a hard switch) must exceed it |
| T7 | **Flux conserved through levels** | the flux sums of every node level equal the leaf sum **exactly** (integers); a drawn coarse cell's `Σ L A` equals its children's | the any-cover rule (audit toy: ×1.4 to 1.7) |
| T8 | **A node splitting changes the unshadowed field by at most the gate, and the cut is a pure function** | for 1 000 receivers the unshadowed irradiance with the cut at ε = 5 % is within 5 % of the sum over all leaves **evaluated with the same leaf evaluator** (so this is the tree's share only; the leaf evaluator's share, ≤ 1 % of normal-incidence irradiance by T3, adds, total ≤ 6 % worst case; typical delivered error ≈ 0.3 %) **in the worst case**, tested on random scenes **and on two equal emitters at opposite corners of a node** (audit: 22 % at 3 s with the fit rule); a cell's cut and value are the same bytes whatever camera path led to it; a scene with more nodes than the 256 cap keeps every cell's reported ε within its stated bound | cutting by the fit `0.1 (s/d)²` instead of the gate must fail the two-corner case (audit: 21 to 22 times the fit); dropping nodes beyond the cap instead of raising ε must fail the bound in the over-cap scene |
| T9 | **Energy through the bounce, nothing twice** | in a closed room of albedo ρ the power absorbed by the walls (irradiance × area × (1 − ρ), summed through the GI's bounce) equals the emitter's flux within 10 % (S21-15's tolerance) | the GI hit returning `L_e` **and** the direct tree light: the absorbed power is high by the direct share |
| T10 | **Relight equals rebuild** | after 100 random edits (emitters, occluders, recolours, **covering and uncovering an emitting face**) the volume equals a fresh build bit for bit | the same sequence with the dirty step skipped; and a build that ignores the six neighbours of a changed cell |
| T11 | **Budget and the cap** | in a scene built to exceed the cap (2 000 lamps), the light pass's GPU time stays under its per-frame cap and the badge appears; in the web page the same | the same scene with the cap switched off must exceed the time (so the test can fail) |
| T12 | **The emitter summary is exactly additive and rate-correct** | the summary of two sets equals the integer sum of their summaries, bit for bit, for 100 random permutations and on 1, 2 and 6 threads; removing a leaf and re-adding it restores the bytes; a total beyond the range is refused with `EmitterFluxOverflow`. Node error against `d/s`: the flux-weighted centroid falls as `(s/d)²` (audit slope) | (i) a summary that stores a normalised centroid and merges by averaging, or accumulates in `f32`, fails bit equality across orders; (ii) a geometric-centre summary fails the rate (audit: `s/d`); (iii) a wrapping add must fail the overflow case |
| T13 | **GPU equals CPU** | every volume cell within 2⁻¹⁰ of the CPU `f64` reference, relative, plus 1e-4 of the scene's peak irradiance absolute (`rgba16float` has an 11-bit significand) | a wrong cosine on one face lobe (> 5 % in the audit's geometry) must fail |
| T14 | **The CPU light is deterministic everywhere** | bit-identical on 1, 2 and 6 threads and in the web page; the reference uses only `+ − × ÷` and `sqrt` (no `sin`, `cos`, `exp`, `pow`), which are correctly rounded on every target | a parallel float reduction in racing order must fail on some thread count |
| T15 | **The flood-fill rung is exact in itself and its error is recorded** | its incremental result after 100 random edits equals its from-scratch result bit for bit (two-queue add and remove); its statistics against the reference (octahedral reach ratio, share of cells lit that the reference leaves below `E_min`, mean log₂ error over lit cells) are computed by the test on a fixed scene; S21-14's first run records them in `docs/validation/` and the test then holds them within 5 % | an add-only queue (no removal) leaves ghost light after a lamp is removed; a flood fill with a different loss per step (2 instead of 1) must fail the recorded statistics |

---

## 9. Task split (new ids, S21 numbering continues; added to `plan/tasks.yaml`)

`tasks.yaml` has no dependency field, so each title ends with `After S21-xx`.

| Id | Task | After | Tests | Where it runs |
|---|---|---|---|---|
| TASK-S21-07 | Glow as material data: `MaterialSpec.glow`, schema and library, per-cell scale byte (near mesh + body sidecar), palette upload, data-look identity | S21-06 | T1, T2 | CPU for schema and mesh; GPU golden for T1/T2 |
| TASK-S21-08 | Emitter summaries on the octree: integer flux and moments, bottom-up, edits update the path and the six neighbours; coarse draw glow = area-weighted mean | S5's octree; S21-07 | T7, T12 | CPU |
| TASK-S21-09 | Emitter light on the CPU, the reference: the leaf evaluator (exact, 2×2, one point), the rigorous-gate cut, adaptive shadow rays through `Occupancy::cast`, the `Volume` channel | S21-08 | T3, T4, T5 (CPU), T8, T14 | CPU |
| TASK-S21-10 | Light volume on the GPU: clipmap of ambient cubes, compute pass, sampling in near and far shaders, scrolling bit-stable, level blend | S21-09, S21-03 | T6, T6b, T13 | GPU tier |
| TASK-S21-11 | Emitter shadows and leaks on the GPU: caps, badge, one-cell wall, pillar shadow, penumbra rule | S21-10 | T5 (GPU), T11 | GPU tier |
| TASK-S21-12 | Emitter level of detail: the gate-cut on the GPU, coarse nodes resident for unloaded chunks, far emitter clip rule | S21-09, S25's LOD work | T7, T8 | CPU, GPU tier |
| TASK-S21-13 | Incremental relight: dirty bricks, fade, streaming arrival | S21-10, S21-12 | T10 | CPU, GPU tier |
| TASK-S21-14 | The quality ladder and the flood-fill rung (CPU, two-queue), looks as data fields, caps | S21-10 | T11, T15 | CPU, GPU tier, web |
| TASK-S21-15 | Voxel GI by tracing the coarse volume with a budget toggle (the plan's §5 survey line, never made a task): the method chosen by a short measured comparison of probe tracing and radiance cascades | S21-03 | its own, written before measuring: in a closed 8 m room with a partition wall, AO and one bounce at 24 × 24 points a wall within 10 % RMS and 20 % per point of a 10⁶-ray CPU reference; control a GI that ignores occlusion (must exceed twice the tolerance) | GPU tier |
| TASK-S21-16 | Emitters in the voxel GI: emission returned on a GI hit, direct emitter light excluded from that first hit | S21-10, S21-15 | T9 | GPU tier |

Order: 07 → 08 → 09 (all CPU, can run without a GPU) → 10 → 11 → 12 → 13 → 14; 15 may run in parallel after S21-03; 16 last. Tasks 07 to 09 give a testable **CPU light** with closed-form oracles before any shader is written.

**Ideas not done now (`plan/IDEAS.md`):** incandescence from the S13 temperature field; bloom with an HDR target; volumetric glow (fog scattering around a lamp, a froxel volume); spectral rendering; emissive transparent materials (glass lamps) with refraction; light shafts; a coloured sun by time of day sharing the same units; the irradiance field as a data colour map.

---

## 10. What I could not verify, and what the owner may want to decide

- **No GPU, no timings.** Every millisecond and MiB-per-pixel figure is [G]. The 1660 SUPER's published peak numbers are from memory.
- **The literature in section 3.2** is cited from its known content, except where [W] (search results only). Not read in full this session: Kaplanyan & Dachsbacher, Crassin et al., Majercik et al., Bitterli et al., Walter et al., Conty Estevez & Kulla, Moreau et al., Meng et al., Schröder & Hanrahan, Osborne & Sannikov. A builder reads the pages it leans on (the ambient-cube fetch with normal offset, the leak handling of DDGI, the tree's importance function).
- **WebGPU's read-write storage format list** and the sampled-texture limit are from the spec as I know it; the web search returned the defaults for the other limits but nothing on formats. Confirm in the spec before S21-10.
- **The lod-transitions note** was on branch `claude/lod-transitions-fmnnwu` when read (6 Dec 2026) and is now on `main` (PR 386). After the review this note takes only two facts from it (fraction-based coarse cell, +36 % mass) and no longer borrows its ratchet or its 53 % figure.
- **Calls worth a second look (the owner's):** (a) the *name* `glow` rather than `emission` (the thermal `emissivity` is a different quantity); (b) relative units with no exposure; (c) `ε = 5 %` rigorous (typical delivered error about 0.3 %) for the light cut; (d) rung 3 as the default on the 1660 SUPER; (e) not building a light-propagation or cone-tracing pass; (f) a flood-fill rung that is openly approximate. None needs the owner before S21-07 starts; none touches money, publishing or the owner's machines.
- **Question for the owner, not blocking:** is a *coloured sun* (time of day) wanted in the same slice? It uses the same units and the sun term already planned; it is not in these tasks.

## Sources

- In this repository: `plan/REBUILD.md` §5.2 lines on lighting and §9 S21; `plan/tasks.yaml` S21-01 to 06; `docs/research/voxel-lighting.md` (§§2, 3.1, 5.2, 8, 9); `docs/research/lod-transitions.md` (merged to `main`, PR 386; was branch `claude/lod-transitions-fmnnwu`); `docs/research/world-lod-and-town.md`; `crates/cav-sim/src/materials.rs`; `scenes/materials.ron`; `crates/cav-core/src/voxel/{summary,ray}.rs`, `voxel/world.rs`.
- [Minecraft Wiki, Light-emitting blocks](https://minecraft.wiki/w/Light-emitting_blocks) [W]; [the Falco light-engine notes](https://github.com/OneLiteFeatherNET/Falco/wiki/Light-Engine) [W, secondhand: water costs 3; not the vanilla source].
- Osborne and Sannikov, [Radiance Cascades, arXiv 2408.14425](https://arxiv.org/pdf/2408.14425) [W]; [Split Radiance Cascades, arXiv 2607.20384](https://arxiv.org/pdf/2607.20384) [W, abstract-level]; [Holographic Radiance Cascades, arXiv 2505.02041](https://arxiv.org/pdf/2505.02041) [W].
- [MDN, GPUSupportedLimits](https://developer.mozilla.org/en-US/docs/Web/API/GPUSupportedLimits); [W3C WebGPU, limits](https://www.w3.org/TR/webgpu/#limits).
- [S] Kaplanyan and Dachsbacher, "Cascaded Light Propagation Volumes for Real-Time Indirect Illumination", I3D 2010. Crassin, Neyret, Sainz, Green and Eisemann, "Interactive Indirect Illumination Using Voxel Cone Tracing", Pacific Graphics 2011. Majercik, Guertin, Nowrouzezahrai and McGuire, "Dynamic Diffuse Global Illumination with Ray-Traced Irradiance Fields", JCGT 8(2), 2019. Bitterli, Wyman, Pharr, Shirley, Lefohn and Jarosz, "Spatiotemporal reservoir resampling for real-time ray tracing with dynamic direct lighting", ACM TOG 39(4), 2020. Walter, Fernandez, Arbree, Bala, Donikian and Greenberg, "Lightcuts", SIGGRAPH 2005. Conty Estevez and Kulla, "Importance Sampling of Many Lights with Adaptive Tree Splitting", PACMCGIT 1(2), 2018. Moreau, Pharr and Clarberg, "Dynamic Many-Light Sampling for Real-Time Ray Tracing", HPG 2019. Meng, Simon, Hanika and Dachsbacher, "Physically Meaningful Rendering using Tristimulus Colours", CGF 34(4), 2015. Schröder and Hanrahan, "On the Form Factor between Two Polygons", SIGGRAPH 1993.
- The earlier note's sources for Teardown's volume shadows and noise (Gustafsson 2018; Wittens; Montoya), which this note reuses and does not repeat.
