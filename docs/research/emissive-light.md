# Voxels that emit light: material data, coloured light from many emitters, level of detail, budget and a task split

*Research note, 6 December 2026, for the owner's question of the same day: can voxels emit light, so that the world has coloured
lighting? Belongs to slice S21 (the look). Continues `docs/research/voxel-lighting.md` (25 Nov: AO, sun, sky, colour, looks) and
`docs/research/lod-transitions.md` (the level-of-detail rulings). No engine code was written and no GPU was available.*

Markers: **[R]** read in this repository (file given). **[M]** measured by [`emissive-light/emissive_audit.py`](emissive-light/emissive_audit.py)
(log `emissive_audit.out.txt`; CPU, numpy, 75 s, seeded; the criteria are written at its head before the numbers). **[W]** checked on the
web this session (search results only, not the papers). **[S]** literature cited from its known content; **I did not re-read each paper in full**,
so a builder confirms the detail it leans on. **[D]** derived here. **[G]** a guess or an estimate that a slice must measure. Every
millisecond figure for the 1660 SUPER or the web is **[G]**.

---

## 0. Summary

1. **Yes, and cheaply, because emitters are sparse and the world already has the structures that make it exact.** The recommended light is
   a *deterministic* field, not a noisy one: a camera-centred, world-snapped clipmap of **ambient-cube irradiance** (the six axis faces, which
   are the only normals a voxel world has), filled by a compute pass that, for each cell, **sums the contribution of an emitter-tree cut** and
   tests each with a shadow ray through the coarse occupancy volume that S21's sun shadows already need (TASK-S21-03). Surfaces (near meshes and
   the far march) read it with a trilinear fetch. Because the value of a cell depends only on the world, never on the camera or a frame number,
   **it cannot flicker, and what a camera move changes is only which cells are resident**.
2. **Material side.** One optional `glow` per material (linear radiance relative to a stated reference white, a sRGB-chosen hue, surface or
   volume), an optional per-cell scale byte where it varies, and the data look ignores all of it: it is the identity on colour maps because
   glow is only ever *added* in the beauty look's shader path (section 2).
3. **The emitter tree is the mass tree's twin.** A node holds *flux in the six face directions (linear RGB), the flux-weighted centroid,
   the second absolute moment and the reach*: all additive, so it is built bottom-up and merges exactly like `Summary` (`crates/cav-core/src/voxel/summary.rs`
   [R]). Measured: with the flux-weighted centroid the node's error falls as `(s/d)²`, `≈ 0.1 (s/d)²` of the node's irradiance (0.96 % at
   `d = 3 s`, 0.13 % at `8 s`), against `∝ s/d` for a node placed at its geometric centre (1.6 % to 3.3 % at `d = 8 s` and `4 s`) [M]. A **rigorous** bound,
   `|ΔE| ≤ 3 A₂/(d − e)⁴`, holds in every case tried and is 8 to 40 times loose [M, D]: it is a gate, the 0.1 fit is the typical value.
4. **Level of detail costs nothing extra if lighting uses its own cut.** Light is computed from the emitter tree's cut chosen by the error
   bound (1 % by default, a Weber-sized step), with the ratchet the LOD note already rules for geometry; coarse nodes of the *world* octree are always resident,
   so a far or unloaded lamp still lights its neighbours; a node splitting changes the field by at most the bound. The drawn glow of a coarse cell is the
   *area-weighted mean radiance* of its surface, so flux is conserved to rounding through every level (power conserved to 1.4e-16 over levels 1 to 4 [M];
   the "any cell that is covered emits" rule, the one the matter uses today and which swells a building's mass by 36 % [lod note, M], inflates power by 1.4 to 1.7× in the control [M]).
5. **Flood-fill light (Minecraft's) is kept only as the cheap tier.** Measured against the true `1/r²` of one emitter: its reach is 1.83× longer along an axis than along a body
   diagonal (an octahedron), its brightness is off by an e-fold factor of 1.45 (RMS in log, over r = 1 to 12), it lights points a straight ray cannot see
   (level 8 behind a wall off a one-cell hole) and combining two colours by `max` is wrong by up to 50 % where they overlap [M]. It is incremental, exact
   in integers and runs on the CPU in the browser, so it is the web/phone rung, labelled as an approximation, not the reference.
6. **Methods not recommended first**, with reasons in section 3: light propagation volumes (one bounce, coarse, leaks), voxel cone tracing (a filtered
   volume of directions and opacity the engine does not keep, aliasing on 6 normals), DDGI (probe visibility, a ray-traced irradiance field is the same idea as 1 but
   with noise), ReSTIR (it solves a problem the tree cut already solves, with a denoiser on a card with no ray cores), radiance cascades (excellent in 2D;
   in 3D every cascade costs as much as the last unless probes are made sparse and surface-aware [W], so it is the GI experiment of a later slice, not the emitter light).
7. **Budget [G].** Light volume: 64³ cells × 6 faces × 8 bytes (`rgba16float`) = 12.6 MiB a level, 38 MiB for three levels, read in the fragment stage through three sampled
   textures and no storage buffer, a compute pass that is amortised to a slab of a level per camera step (about 1.6 % of a level)
   plus dirty bricks on edits. A full rebuild of a level I put at 10 to 40 ms on the 1660 SUPER; the steady state at under 0.5 ms. The slice measures first.
8. **Nine tasks, TASK-S21-07 to 15** (section 9), each with a pass criterion and a control arm.

---

## 1. What exists [R]

| Piece | Where | What it means for light |
|---|---|---|
| Material | `crates/cav-sim/src/materials.rs` `MaterialSpec`: `label`, `density`, `colour` (sRGB `#rrggbb`), optional elastic and thermal fields, `deny_unknown_fields`, JSON schema with `x-unit`; library `scenes/materials.ron` | A new optional field is a schema change and a library change; thermal `emissivity` is **not** in the spec yet (S13's heat note plans it) and is *infrared*: the visible field must not share its name. I call the visible one `glow`. |
| Mesh vertex | `ChunkVertex { cell, attributes: [face, material, 0, 0] }` (`voxel-lighting.md` §2 [R]); AO takes one spare byte | One byte is left for a per-cell glow scale. Greedy merging must then also key on it. |
| Far march | `world_common.wgsl` `march`, `cell_set`; bricks 32³ bits (`BRICK_SIDE = 32`, `SUB_SIDE = 8`, `world.rs`) | A hit knows its cell, face and material: glow is a palette lookup there. |
| Shared ray query | `crates/cav-core/src/voxel/ray.rs`: hierarchical DDA, exact per-crossing planes, `MAX_RAY_STEPS = 2²²` | The CPU reference for a shadow ray; its GPU twin is what S21-03 builds over the coarse occupancy volume. |
| Mass tree | `voxel/summary.rs`: raw moments about the node's geometric centre, absolute moments `A_k`, reach `e`, additive, bounds | The model for the emitter summary and its error bound. |
| Lighting today | one directional term; S21 plans AO, sun, sky, tone curve, sun shadows, GI by tracing the coarse volume, looks as data (`REBUILD.md` §9 S21; `tasks.yaml` S21-01 to 06) | Emission is not planned anywhere. |
| LOD | `docs/research/lod-transitions.md` (branch `claude/lod-transitions-fmnnwu`, 6 Dec): coarse cells store an occupancy **fraction**, a normal, a mass-majority material, built bottom-up; selection by screen-space error with a ratchet; one invisible change per node | The emission of a coarse cell must be stored the same way (a sum), and the lighting cut must obey the same "changes once, invisibly" rule. I read the note on the pushed branch; its tasks (`TASK-S25-55` to `61`) may change. |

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

A cube emitter of side `a` (Lambertian faces, radiance `L`) lights a floor point at 45° (receiver at distance `r` from the cube's centre). Exact value: the sum over the visible faces of `L π F`, with `F` the polygon's form factor (Lambert's formula, the Nusselt analogue; [Schröder & Hanrahan 1993 [S]]),
checked by flux conservation (section 8 T3).

| r / a | one point at the centre | the visible faces as six point sources, each with its own cosines |
|---|---|---|
| 1.5 | 10.5 % | 11.7 % |
| 2 | 10.1 % | 4.8 % |
| 3 | 8.2 % | **1.3 %** |
| 4 | 6.7 % | 0.54 % |
| 6 | 4.9 % | 0.15 % |
| 12 | 2.7 % | 0.018 % |

The one-point stand-in is wrong to first order in `a/r` (the near faces are closer than the centre: 1 % would need `r > 30 a`), the faces-as-points stand-in only to second order. Two consequences:
the emitter summary keeps **flux per face direction** (six values) and the evaluator applies each direction's cosine toward the receiver; and **a leaf emitter is evaluated exactly or as six faces** inside about `3 a`, never as one point.
(The rectangle-to-point formula is 12 lines and is also the CPU reference.)

### 3.2 The methods

| Method | What it gives | Known artefacts and costs | For Cavendish |
|---|---|---|---|
| **Flood fill, Minecraft style** (integer light level per cell, one step of loss per cell in taxicab distance, opaque cells stop it, water costs 3 [W]); RGB by one flood per channel or a packed 3×4 bits | Cheap, incremental (add and remove queues), CPU-only, exact integers, no flicker. Lamp range is a few cells (15 levels). | Octahedral shape (reach 1.83× longer on an axis than on a diagonal, [M]); linear decay, not `1/r²` (log-error 0.37, a factor 1.45 [M]); leaks round corners and through a one-cell hole (level 8 at 6 cells off the hole's line [M]); `max` combining of overlapping colours (wrong by up to 50 % [M]), so lamps do not add; light behind thin walls. | **The cheap rung** (web, phones), and a source of fake bounce. Not the reference. |
| **Light propagation volumes** (Kaplanyan & Dachsbacher 2010 [S]) | Diffuse GI from reflective shadow maps injected into a 3D grid of SH, propagated a few steps. | Needs RSMs (a shadow-map style pass the engine has not got and does not want, `voxel-lighting.md` §5.1), one bounce, light leaking, low angular resolution (L1 SH). | Not for emitters. Its idea, a grid of directional radiance propagated, is the flood fill in SH form. |
| **Voxel cone tracing** (Crassin et al. 2011 [S]) | A mip-mapped voxel volume of radiance and opacity, cones traced for diffuse and specular. | Needs per-voxel normal and radiance, filtered anisotropically; cones leak and over-darken; 4 to 8 cones per pixel; memory-heavy. The engine's coarse volume is **binary or fraction**, not radiance. | Rejected for emitters: a tree cut is exact where cones are filtered. Useful later for glossy, which is out of scope. |
| **DDGI** (Majercik et al. 2019 [S]) | Probes on a grid, rays traced from each (hardware or software), irradiance and depth stored in octahedral maps, hysteresis blending, probe visibility against leaks. | Needs ray tracing per probe per frame, a depth test per sample, probes in solid cells relocated; noise averaged by temporal hysteresis, which **lags** when lights move or are edited. | The right *shape* as the light volume (a field around the camera, read by a fetch), but with exact tree-cut sums instead of rays it has no noise and no lag; DDGI is the GI upgrade. |
| **ReSTIR DI** (Bitterli et al. 2020 [S]) | Real-time direct lighting from millions of emissive triangles: per-pixel candidate lights, reservoir resampling in space and time, one shadow ray. | Needs a denoiser, motion vectors, history buffers; designed for ray-tracing hardware; shadow rays dominate. | Not now. Our emitters are voxel faces under a tree: the tree gives the importance function ReSTIR has to learn. A per-pixel top-K tier (rung 4) is where it would go. |
| **Stochastic many-light sampling with a tree** (Lightcuts, Walter et al. 2005 [S]; adaptive tree splitting, Conty Estevez & Kulla 2018 [S]; also Moreau et al. 2019 [S]) | A light tree of power, bounds and orientation cones; per shading point choose a cut or sample by descent with the importance of each child. | One sample per pixel is noisy: in my test (1000 emitters, lognormal power) the RMS error is **78 % at N = 1, 41 % at 4, 20 % at 16, 5.1 % at 256**, against 293 % uniform and 153 % by power alone [M]; the predicted ten-fold gain over uniform sampling **was not met** (3.8×; stated before running, see the script's header). Needs temporal accumulation and a denoiser. | The *tree* is exactly right; sampling it per pixel is the quality tier, not the default. A **deterministic cut per volume cell** removes the noise (the volume's cells are few and fixed). |
| **Radiance cascades** (Sannikov; Osborne & Sannikov, arXiv 2408.14425 [W]) | A hierarchy of probe grids with doubling spacing and branching angular resolution so that one level's penumbra condition is met by the next; merged top-down; exact in 2D. | In 3D the cost per cascade is set by the branching factor `K` against `2^d`: with `K = 4` in 3D every cascade costs the same, so the lowest ones dominate and most probes are wasted in empty space; sparse surface-aware probes are the proposed fix (Split RC, arXiv 2607.20384 [W], abstract only). | A real candidate for the GI rung (S21-15), because emitters then cost nothing extra. Not the first emitter implementation. |

### 3.3 Shadowed or unshadowed

Unshadowed emitter light is nearly free and wrong in the way that matters: a lamp in one room lights the next room through the wall. The flood fill is "shadowed" by path length through air only. The
light volume gets **one shadow ray per (cell, cut node)**, to a point in the node chosen by a per-cell hash (a fixed, not temporal, dither: stable), through the same coarse occupancy as the sun shadows; a per-frame cap and a badge as for S21-03. Soft shadows from an emitter's size come free in the averaging over cut nodes and cells; a
large emissive area (a lava lake) gets several points by splitting the node one level more (a rule of the cut: nodes whose reach is above a fraction of `d` are split anyway).

### 3.4 Temporal accumulation and denoising

For the recommended volume there is nothing to denoise. For rung 4 (per-pixel top-K emitters for sharp contact shadows next to a lamp) use what `voxel-lighting.md` already cites for the sun and AO: blue-noise rays advanced by the golden ratio, reprojection, spatial blur [Gustafsson 2018 [S, read in the earlier note]]. Rung 4 is the only place a history buffer is needed.

---

## 4. Level of detail

**Rule: the light is a function of the world, the cut is a function of an error bound, and the drawn level changes neither.** In detail:

1. **Storing emission in coarse nodes.** A leaf emitter face contributes `Φ_d = π L A` to the direction `d` of its normal; a node's summary is the **sum** of its children's (six RGB flux values, the flux-weighted centroid as a *flux-weighted* sum of centroids, `A₂ = Σ Φ |u|²` shifted exactly as `Summary::shifted` does for `A_k`, reach). Merged equals unmerged to rounding; **flux is conserved up every level** (1.4e-16 relative, levels 1 to 4 [M]). The cell **fraction** of the LOD note is not used for light: fraction measures matter, flux is a separate additive quantity.
2. **Selecting the cut.** For a receiver region (a volume cell, or a pixel in rung 4) at distance `d` from a node of side `s`, use the node when `0.1 (s/d)² ≤ ε` (the measured typical error [M]) and the rigorous `3 A₂ /(d − e)⁴ / (Φ/d²) ≤ ε_hard` (a gate; ε_hard = 5 ε) holds, else descend. `ε = 1 %` by default: below the luminance step the eye resolves in a sudden change (about 1 to 2 % Weber fraction [S, general psychophysics]; the slice chooses by eye on a flat lit wall). That gives `d ≥ 3.1 s` by the fit. A leaf is exact (six faces), inside `3 a`.
3. **No pops.** A node switching between itself and its children changes the field at that cell by at most `ε` by construction (the error is the difference); the **ratchet** (the node splits once, and is not merged again while the camera comes closer; 12 % hysteresis in distance, as the LOD note proposes for geometry) makes the change happen once. Because the volume's cell values depend on the world and on the *cell's* distance to the node, **not on the camera's**, the switch happens when the *cell* scrolls, not when the camera moves a millimetre: no flicker from a camera at rest, and in motion only one cell column changes at a time.
4. **Far emitters.** The world octree's coarse nodes are resident for the whole world; emitter summaries live in the same nodes. A lamp in an unloaded chunk is therefore a coarse node's flux at its centroid until the chunk streams in: the field changes when it arrives by at most `ε` for the nodes that split (the same bound) plus, where the loaded geometry now shadows it, the (intended) shadow; the shadow rays through the coarse occupancy see the chunk's coarse cells before its fine ones.
5. **Drawing a coarse emitter.** The drawn glow of a coarse cell is `Σ L_i A_i / A` over its emitting surface cells (area-weighted mean radiance; zero if none emit), so a lamp one voxel across, drawn at the next level as a bigger dimmer face, has the **same flux and the same average pixel colour** as the fine one: that is the prefilter an anti-aliased sub-pixel bright dot needs, and the reason a 0.1-pixel lamp at 200 m does not flicker as the camera moves. The control (any-cover: a covered cell emits at the full radiance of its brightest child) inflates power by 1.4 to 1.7 in my toy test [M] and by far more for a lamp: a test arm.
6. **Consistency with the owner's rulings** ("a level changes once and invisibly", lod note §10): the light's cut is selected by the **same error rule** at its own threshold, with the ratchet; the *drawn* level's selection is untouched by emission; the only pairing is that both read the same world octree.

---

## 5. Streaming and editing

- **Streaming.** Emitter summaries are sidecars in the world octree's nodes, saved and streamed with them (the S25 compressed chunk format gains a flux field). A chunk's arrival adds its leaves' emitters and shadows, which dirties **volume bricks (8³ cells) within the cut-off radius** of its emitters and of its geometry (as occluder).
- **Edits.** Placing, removing or recolouring an emitting voxel changes summaries along the path to the root (O(depth), `Octree::update_with` already does the same for mass [lod note]); it dirties bricks within `r_cut` of the emitter, where `r_cut = sqrt(Φ_max / (π E_min))` with `E_min` the irradiance below which the display step cannot show it (starting value `2⁻¹⁰` of the reference white's: a face of `L = 100` and `A = 0.0625 m²` reaches 80 m; a face of `L = 4` reaches 16 m [D]). Placing an *occluder* dirties the bricks in its shadow cone of nearby emitters: conservatively, bricks within `r_cut` of any emitter whose cut includes a node within `r_cut` of the edit; the slice measures how conservative that is.
- **Relight equals rebuild.** The incremental path must equal a fresh build bit for bit (the same rule as S25's octree: `merged = unmerged`); the control arm is the same edit with the dirty step skipped, which leaves the old shadow.
- **The intended change** (a lamp placed) fades in over ≈ 150 ms (a per-brick blend factor); that is *not* a level change and is not subject to the one-invisible-change rule.
- **Scrolling** (the camera moving) updates a *slab* per cell step, 64² = 4096 of 262 144 cells = 1.6 % of a level, by toroidal addressing: the cell's value is recomputed from the world as it enters, **and is bit-identical to what any other camera position would compute for that cell** (T6).

---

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
| Compute | 256 invocations a workgroup, 16 KiB shared by default | A cell per invocation in 4×4×4 groups; per-cell cut of ≤ 32 nodes in a loop. |

**Memory.** 64³ × 6 × 8 B = 12.6 MiB a level, three levels 37.7 MiB; the emitter tree is a sidecar of a few bytes per emitter-bearing node (six RGB flux values as `f16` = 36 B, centroid, `A₂`, reach ≈ 64 B) and `0` for a world without emitters. The pass is not compiled in when `look.glow = Off`.

**Cost [G, unmeasured].** `262 144` cells × a cut of about 12 nodes × a shadow ray capped at 64 coarse steps = at most `2·10⁸` steps for a full level, ≈ 10 to 40 ms on the 1660 SUPER (5 TFLOP/s, 336 GB/s [S, the card's published figures]; I take the memory-latency-bound end); amortised by slab and dirty bricks, steady state under 0.5 ms at 720p, and the pass is independent of resolution. The slice measures this first and caps it per frame with a badge, as S21-03 caps shadows (`voxel-lighting.md` §9).

### The quality ladder (a `LookSpec` field, `look.glow`)

| Rung | What it does | Cost [G] | Where |
|---|---|---|---|
| 0 Off | glow ignored; **bit-identical to today** | 0 | the data look; the default off for the figure look |
| 1 Glow | emitting faces show `L_e`; nothing else changes | ~0 (a palette lookup) | every device |
| 2 Flood | an RGB flood-fill volume (CPU, incremental) lights neighbours, unshadowed beyond the path | CPU µs per edit; 1 texture upload | web, phones, weak GPUs |
| 3 Volume (**default**) | the light volume of section 7 | ≤ 0.5 ms steady | the 1660 SUPER, desktop WebGPU |
| 4 Sharp | rung 3 + per-pixel shadowed top-K emitters (K = 2 to 4) with temporal accumulation | 1 to 3 ms | faster GPUs; measured later |
| 5 Bounce | emission as a source in the S21 voxel GI | GI's budget | after S21-15, on a faster GPU |

The renderer picks the highest rung inside the per-frame cap and says so in the badge, never silently.

---

## 7. Recommended design

```
 emitters (voxel faces with glow)                        occupancy (S21-03 coarse volume)
        │ bottom-up sum                                          │
        ▼                                                        │
 emitter tree = sidecar on the world octree                      │
   node: Φ_{±x,±y,±z} (RGB), centroid, A₂, reach                 │
        │ cut by error bound ε with ratchet (CPU or GPU list)    │
        ▼                                                        ▼
 light volume pass (compute, per level, dirty bricks and the scrolled slab only)
   for each cell, for each cut node: E_face(n) += Σ_d Φ_d max(d̂_d·ω,0) max(n·ω,0) V(cell,node) / (π r²), for the six n
        ▼
 3 levels × 64³ × 6 faces, rgba16float, world-snapped, solid cells filled by dilation
        ▼
 shade(): out = albedo ⊙ E_face(n)/π [trilinear, normal-offset by half a cell] + L_e [glow] → tone curve
   (the data look never reaches this code)
```

Decisions (the first four are the ones worth a second look):

1. **Surface emission is Lambertian; per-face flux in six directions.** The voxel world's normals are the six axes, so the summary needs no cone.
2. **Light is a deterministic volume, not a per-pixel estimate.** Noise-free, flicker-free, edit-friendly, and the same code on CPU and GPU.
3. **Hue and brightness are separate; radiance is relative to the reference white.** No exposure model yet.
4. **GI later takes emission from the same palette, and emitters are excluded from the first GI hit so nothing is counted twice** (section 8 T9).
5. The **volume cell is 2 voxels at the first level** (0.4 to 0.5 m for the town), then 4 and 8: cells are bigger than the glow's own faces, so the first fetch is smooth; a normal offset and a solid-cell dilation stop the dark edge that a bilinear fetch next to a wall gets; a thin (one-cell) wall leaks a little because the cell straddles it: the leak is bounded by the *shadow ray's* test per cell (the cell centre in air sees the lamp through no wall) and the leak test (T5) sets the cell size by measurement.

---

## 8. Tests: criteria first, with control arms

Criteria are written here before any builder measures; numbers marked (audit) are from section 3's script and set a tolerance with margin. A tolerance moves only with a line in the slice notes.

| # | Property | Pass criterion | Control arm (must fail) |
|---|---|---|---|
| T1 | **Data look unchanged bit for bit** | with `glow` materials in the scene, `look = data` renders the same bytes as the same scene with the `glow` fields removed, and as `main` before S21-07; golden images, GPU tier | the beauty look with `Glow` on must differ at the emitting pixels |
| T2 | **Colour map exact under emitters** | field-coloured pixels equal the colour map, in a scene whose cells include emitters, in the data look | beauty look with `Lit` on shifts them and shows the badge |
| T3 | **A single emitter lights a known room** | cube emitter (`a` = 0.5 m, `L` = 1) at the centre of a closed 8 m cubic room with black walls: (a) irradiance at 24 × 24 wall points within 1.5 % of the exact Nusselt sum for `r/a ≥ 3` (audit: faces-as-points 1.3 % at 3, 0.15 % at 6); (b) the sum of irradiance × area over the six walls equals the flux `6π L a²` within 0.5 % (audit: +5.8e-4) | the one-point stand-in must fail (8 % at 3, 5 % at 6); a quadrature dropping one wall misses by 16.6 % (audit: −0.166) |
| T4 | **Colours add linearly** | two emitters of different colour: the light of both equals the sum of each alone to 1e-6 relative in `f32` on every face of every cell (CPU reference: 1e-12 in `f64`) | `max` combining (audit: up to 49.8 % at the overlap) |
| T5 | **An occluder casts the expected shadow, and a wall does not leak** | a pillar of 1 × 1 voxel between a lamp and a floor: the shadow's centre and width within one volume cell of the geometric shadow; behind a 1-voxel wall the irradiance is below 2 % of the unobstructed value 2 voxels either side | the unshadowed volume: the leak test must fail with the wall (lit), the flood fill fails it by design (level 8 behind a wall off a hole [M]) |
| T6 | **No flicker when the camera moves** | for a fixed world, for 200 camera positions along a path, each volume cell's value (by world coordinates) is **bit-identical** before and after being scrolled out and in; the rendered frame's pixels of a static surface change only by the camera's own motion (no frame-to-frame variance at fixed camera, run 60 frames) | a volume centred on the camera without world snapping; a per-frame random dither of the shadow ray: both must fail |
| T7 | **Light conserved through LOD** | the sum of flux over a level's nodes equals the sum of leaf flux to 1e-12 relative (audit: 1.4e-16) at every level of a built tree, and the drawn coarse cell's `Σ L A` equals its children's; irradiance at a receiver with the cut at ε = 1 % within 1.5 ε of the all-leaves sum over 1000 receivers | any-cover emission (power ×1.4 to 1.7 in the audit toy; the slice measures it on a building) |
| T8 | **A node splitting does not pop** | the change of any volume cell's value when a node of the cut is replaced by its children is at most ε × the cell's total; a camera path across a cut boundary changes no cell by more than ε in one frame; one split per node (the ratchet) on an approaching path (the LOD note's "ratchet 0 % re-coarsening" criterion) | a rule without memory, which re-merges (53 % of points in the LOD note's sway test) |
| T9 | **Energy through the bounce, nothing twice** | in a closed room of albedo ρ, the power absorbed by the walls (irradiance × area × (1 − ρ) summed through the GI's bounce) equals the emitter's flux within 5 %; | the GI hit returning `L_e` **and** the direct tree light: the room's absorbed power is high by the direct share |
| T10 | **Relight equals rebuild** | after any sequence of 100 random edits (emitters, occluders, recolours), the volume equals a fresh build bit for bit | the same sequence with the dirty step skipped |
| T11 | **Budget** | the light pass's GPU time and the shadow ray count per frame are under their caps on this card and in the web page; the badge appears when a cap is reached | none (a measurement) |
| T12 | **The emitter summary is additive** | `merged = unmerged`: the summary of two sets equals the sum of their summaries about the same centre to 1 ulp; removing a leaf and re-adding it restores the bytes | a summary using a geometric rather than a flux-weighted centroid fails the `(s/d)²` rate (audit: `s/d`) |

---

## 9. Task split (new ids, S21 numbering continues; added to `plan/tasks.yaml`)

| Id | Task | Depends on | Tests | Where it runs |
|---|---|---|---|---|
| TASK-S21-07 | Glow as material data: `MaterialSpec.glow`, schema and library, per-cell scale byte (near mesh + body sidecar), palette upload, data-look identity | S21-06 | T1, T2 | CPU for schema and mesh; GPU golden for T1/T2 |
| TASK-S21-08 | Emitter summaries on the octree, bottom-up, edits update the path; coarse draw glow = area-weighted mean | S5's octree; S21-07 | T7 (flux), T12 | CPU |
| TASK-S21-09 | Emitter light on the CPU: tree cut with the error bound, exact cube/face evaluator, shadowed by `Occupancy::cast`; the reference for everything below | S21-08 | T3, T4, T5 (CPU), the rigorous bound | CPU |
| TASK-S21-10 | Light volume on the GPU: clipmap of ambient cubes, compute pass, sampling in near and far shaders, scrolling bit-stable | S21-09, S21-03 | T6, T3 (GPU against CPU) | GPU tier |
| TASK-S21-11 | Emitter shadows and leaks: caps, badge, one-cell wall, pillar shadow, penumbra | S21-10 | T5 (GPU), T11 | GPU tier |
| TASK-S21-12 | Emitter LOD: the cut by the error bound with the ratchet, coarse nodes resident for unloaded chunks | S21-09, S25's LOD work | T7, T8 | CPU, GPU tier |
| TASK-S21-13 | Incremental relight: dirty bricks, fade, streaming arrival | S21-10, S21-12 | T10 | CPU, GPU tier |
| TASK-S21-14 | The quality ladder and the flood-fill rung (CPU), looks as data fields, caps | S21-10 | T11, the flood fill's recorded error | CPU, GPU tier, web |
| TASK-S21-15 | Emitters in the voxel GI (radiance cascades or probe tracing, whichever the S21 GI task picks); no double count | S21-10 and the GI task | T9 | GPU tier |

Order: 07 → 08 → 09 (all CPU, can run here without a GPU) → 10 → 11 → 12 → 13 → 14 → 15. Slices 07 to 09 give a testable **CPU light** with closed-form oracles
before any shader is written, which is the order the plan wants (research, reference, then the fast path).

**Ideas not done now (`plan/IDEAS.md`):** incandescence from the S13 temperature field; bloom with an HDR target; volumetric glow (fog scattering around a lamp, a froxel volume); spectral rendering; emissive transparent materials (glass lamps) with refraction; light shafts; a coloured sun by time of day sharing the same units; coloured-light *data* views (the field of irradiance as a colour map, which is a data look by definition).

---

## 10. What I could not verify, and what the owner may want to decide

- **No GPU, no timings.** Every millisecond and MiB-per-pixel figure is [G]. The 1660 SUPER's published peak numbers are from memory.
- **The literature in section 3.2** is cited from its known content, except where [W] (search results only). Not read in full this session: Kaplanyan & Dachsbacher, Crassin et al., Majercik et al., Bitterli et al., Walter et al., Conty Estevez & Kulla, Moreau et al., Meng et al., Schröder & Hanrahan, Osborne & Sannikov. A builder reads the pages it leans on (the ambient-cube fetch with normal offset, the leak handling of DDGI, the tree's importance function).
- **WebGPU's read-write storage format list** and the sampled-texture limit are from the spec as I know it; the web search returned the defaults for the other limits but nothing on formats. Confirm in the spec before S21-10.
- **The lod-transitions note** is on its own branch and may change; this note depends only on its rulings (a cut that ratchets, a coarse cell built by sums), not on its tasks.
- **Calls worth a second look (the owner's):** (a) the *name* `glow` rather than `emission` (the thermal `emissivity` is a different quantity); (b) relative units with no exposure; (c) `ε = 1 %` for the light cut; (d) rung 3 as the default on the 1660 SUPER; (e) not building a light-propagation or cone-tracing pass; (f) a flood-fill rung that is openly approximate. None needs the owner before S21-07 starts; none touches money, publishing or the owner's machines.
- **Question for the owner, not blocking:** is a *coloured sun* (time of day) wanted in the same slice? It uses the same units and the sun term already planned; it is not in these tasks.

## Sources

- In this repository: `plan/REBUILD.md` §5.2 lines on lighting and §9 S21; `plan/tasks.yaml` S21-01 to 06; `docs/research/voxel-lighting.md` (§§2, 3.1, 5.2, 8, 9); `docs/research/lod-transitions.md` (branch `claude/lod-transitions-fmnnwu`); `docs/research/world-lod-and-town.md`; `crates/cav-sim/src/materials.rs`; `scenes/materials.ron`; `crates/cav-core/src/voxel/{summary,ray}.rs`, `voxel/world.rs`.
- [Minecraft Wiki, Light-emitting blocks](https://minecraft.wiki/w/Light-emitting_blocks) [W]; [the Falco light-engine notes](https://github.com/OneLiteFeatherNET/Falco/wiki/Light-Engine) [W, secondhand: water costs 3; not the vanilla source].
- Osborne and Sannikov, [Radiance Cascades, arXiv 2408.14425](https://arxiv.org/pdf/2408.14425) [W]; [Split Radiance Cascades, arXiv 2607.20384](https://arxiv.org/pdf/2607.20384) [W, abstract-level]; [Holographic Radiance Cascades, arXiv 2505.02041](https://arxiv.org/pdf/2505.02041) [W].
- [MDN, GPUSupportedLimits](https://developer.mozilla.org/en-US/docs/Web/API/GPUSupportedLimits); [W3C WebGPU, limits](https://www.w3.org/TR/webgpu/#limits).
- [S] Kaplanyan and Dachsbacher, "Cascaded Light Propagation Volumes for Real-Time Indirect Illumination", I3D 2010. Crassin, Neyret, Sainz, Green and Eisemann, "Interactive Indirect Illumination Using Voxel Cone Tracing", Pacific Graphics 2011. Majercik, Guertin, Nowrouzezahrai and McGuire, "Dynamic Diffuse Global Illumination with Ray-Traced Irradiance Fields", JCGT 8(2), 2019. Bitterli, Wyman, Pharr, Shirley, Lefohn and Jarosz, "Spatiotemporal reservoir resampling for real-time ray tracing with dynamic direct lighting", ACM TOG 39(4), 2020. Walter, Fernandez, Arbree, Bala, Donikian and Greenberg, "Lightcuts", SIGGRAPH 2005. Conty Estevez and Kulla, "Importance Sampling of Many Lights with Adaptive Tree Splitting", PACMCGIT 1(2), 2018. Moreau, Pharr and Clarberg, "Dynamic Many-Light Sampling for Real-Time Ray Tracing", HPG 2019. Meng, Simon, Hanika and Dachsbacher, "Physically Meaningful Rendering using Tristimulus Colours", CGF 34(4), 2015. Schröder and Hanrahan, "On the Form Factor between Two Polygons", SIGGRAPH 1993.
- The earlier note's sources for Teardown's volume shadows and noise (Gustafsson 2018; Wittens; Montoya), which this note reuses and does not repeat.
