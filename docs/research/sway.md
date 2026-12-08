# Swaying and moving voxels: trees, flags, ropes, cloth and pendulums that carry mass

Research note, 8 Dec 2026, for the owner's request of 8 Dec 2026: support voxels that move and sway (leaves, flags and
similar), later widened by the owner to trees as articulated bodies, pendulums, ropes and cables, cloth, and one line
element for the whole stiffness range. It builds on S6's rigs (`crates/cav-sim/src/rig.rs`), S7's solver, S28's modal
read and S29's keyed time, and it uses the LOD rules of [`lod-transitions.md`](lod-transitions.md) §10 and the light
rules of [`emissive-light.md`](emissive-light.md). No engine code was written. Scripts, pass criteria (written before
anything was measured) and results: [`sway/`](sway/) (`CRITERIA.md`, `sway_lib.py`, `signal_sizes.py`,
`far_merge.py`, `visible.py`, `articulated.py`, `rod.py`, `cost.rs`, `results/`). Python with numpy only, and one
Rust file; every number below is in a `results/*.out.txt` file. The `research/audio` note was not in the repository
when this was written, so the "perceptual side may be faked, sources physically act" split is applied from the owner's
description alone (§3).

How facts are marked. **[M]** measured by a script in `sway/` on this container's CPU. **[R]** a source named in §12, whose "checked" column says how far I could check it (several are recalled and not re-opened this session). **[S]** secondary or recalled, to be
checked by the builder before it matters. **[D]** derived by arithmetic from the above. **[A]** assumed, a modelling
choice. §11 lists everything not verified and every criterion missed.

## Summary

- **Two consumers, one line.** A swaying object matters to the instrument when its first-order bound
  `B = Σ m_i |U_i| G_i` (mass, displacement, the tower's gain at that place) reaches the population tolerance (1 µrad
  for S6; the flight phase noise is 50 to 250 µrad). **[M]** A tree (1 470 kg stem, 400 kg branches, 55 kg foliage) swaying
  0.1 m at its top at 0.4 Hz reads 40.7 mrad at 5 m, 7.4 mrad at 10 m, 685 µrad at 20 m, 147 µrad at 30 m and 1.3 µrad at
  100 m: it **matters** (≥ 250 µrad) out to 20 to 70 m depending on mass and amplitude, and is audible in an audit out to 100 to
  300 m. Its leaf flutter (55 kg in 400 clusters, 3 cm) is **audit-only** (35 µrad at 5 m, 1 Hz, incoherent). A flag (0.25 kg) is
  audit-only at ≤ 5 m at 1 Hz and ≤ 1.5 m at 2 Hz and invisible to the read beyond; a lawn matters only near the tower and when the lean is
  correlated over metres (a meadow does, a mown lawn does not); a 2 000 t block with 2 mm sway matters to ~50 m.
- **Lead design: a tree is an articulated rig**, as walkers are. Pieces are rigid, each on its own voxel grid and frame, joined
  by joints whose stiffness comes from beam theory (`k = EI/ℓ`, base joint `2EI/ℓ`) and whose damping is a ratio. Mass moves
  for real, gravity is exact per piece. About **8 pieces per bending mode** give the cantilever's first frequency within 1 %
  **[M]**; a real tree is a few tens to ~200 pieces (§2.3). Leaf clusters are not pieces beyond a near radius: their mass rides on
  the branch piece and their flutter is drawn only.
- **Three rungs on existing primitives, no new solver for the first.** **R1** a `Gait::Sway`-style driver beside `Gait::Walk`:
  each joint is a closed-form sum of modes driven by a keyed gust (steady-state response), exact gravity, bit-identical replay,
  no solver. **R2** dynamic joints (a spring-damper joint in an articulated-body solver at a fixed 1/240 s step, driven by wind
  and contact; contact goes through S7). **R3** air-solver coupling (wind from, and drag back on, S14's air).
- **Visual-only sway is the cheap rung for far or unimportant foliage**: a vertex bend field that is a function of rest position
  and time. It is free to leave pixels unchanged when switched off. The line between it and the physical rung is the bound `B`
  against the tolerance, with a ledger line for what the visual rung leaves unread; for a single tree that is ≈ 20 to 70 m
  (§1, §3).
- **One line element** (stretch EA, bend EI, twist GJ from the material and section) covers yarn to steel beam: ropes,
  cables, strings, rods are one thing with material numbers. Not voxelised; drawn as a line or thin cylinder; mass is a chain of
  **exact rods** (`rod.rs`, Werner and Scheeres eq. 7), which equals 10⁴ point masses to 9e-12 rad **[M]**. A member whose
  deflection is under the first-order bound is **rigid**; the 1 mm default I first wrote is unsafe (a 46 kg bar flexed 1 mm
  at 3 m changes the read by 59 µrad **[M]**), so the bound is `tol/(m·G)` per member.
- **Cloth** is not voxelised either: a particle mesh with distance and bending constraints, mass as exact polygon sheets
  (`rod.rs`, eq. 8), merged with a bound at distance. A flag's drawn and mass motion are the same particles.
- **Place it in S6, S7, S14, S21, S25; no new slice** (§9). 18 tasks with pass criteria and control arms are in
  `plan/tasks.yaml` (`TASK-S6-30` to `-36`, `TASK-S7-16` to `-23`, `TASK-S14-14`, `TASK-S21-17`, `TASK-S25-65`).
- **Missed or not measured here**: ten of the written criteria missed or were changed by a finding (list in §11 and the
  scoreboard at the end of `sway/CRITERIA.md`); the dynamic rope and the flag flutter regime are **not measured**; Teardown's
  cable method is **not verified**; two patents (PBD, compliant PBD) are an owner question (§10).

## 1. What the instrument reads of something that sways (the line between the two consumers)

**The read.** A tower's phase is the engine's flight integral (`paper-flight-phase/flight.py`: T = 0.73 s, 2T = 1.46 s,
Δr = 5 m, 1 000 kicks, 698 nm, 2 s cadence), `φ = (m_A/ħ)∫[V(upper arm) − V(lower arm)] dt`, doubly differenced across the two
interferometers, first order in the source (Storey and Cohen-Tannoudji [R]). It is linear in the potential, so for a source
displaced by `u(t) = U e^{iωt}` the signal is `Σ m ∇Φ · U` with the within-shot motion giving the low-pass. **[M]** The first-order
harmonic read equals the full flight read of the displaced, moving points to 9e-6 (0.1 m top amplitude) and 9e-4 (1.0 m) of the signal; the
control with the source frozen at the π pulse is 27.7 % and 476 % off (`signal_sizes.py` A1). The difference to the full read grows
×993 for ×10 amplitude, cubic not quadratic as I predicted (recorded as a missed prediction).

**Bound.** `B = Σ m_i|U_i| G_i`, `G_i = scale·Σ_n w_n |D_{n,i}|` (kick weights `w_n`, gradient `D`), is rigorous at first order and is
1.34 to 3.22× the true amplitude of the tree's first mode at 5 to 100 m **[M]**; it falls as d⁻⁴ (exponent 3.98) in the far field and the
far-field law over-predicts near the tower by ×4.1 at 3 m and ×15 at 1.5 m (so it must not be used inside ~10 m).

**What matters.** Classes from `vehicles.md`: MATTERS ≥ 250 µrad, AUDIT ≥ 1 µrad (S6's population tolerance), LOOK < 1 µrad.

| Case [M] (`signal_sizes.py`) | 5 m | 10 m | 20 m | 30 m | 50 m | 100 m | class |
|---|---|---|---|---|---|---|---|
| tree, 0.1 m top, 0.4 Hz, µrad | 40 700 | 7 430 | 685 | 147 | 19.9 | 1.27 | MATTERS |
| tree, 0.5 m top (storm) | 205 000 | 37 100 | 3 430 | 734 | 99 | 6.3 | MATTERS |
| leaf flutter 3 cm, 1 Hz, incoherent | 35.2 | 2.65 | 0.16 | 0.04 | 0.005 | 0.0003 | AUDIT |
| leaf flutter 3 cm, 1 Hz, all in phase | 50 | 55.6 | 4.95 | 1.05 | 0.135 | 0.008 | AUDIT |
| flag 0.25 kg, 1 Hz, vertical flap | 2.06 | 0.26 | 0.016 | 0.003 | 0.0002 | 8e-6 | AUDIT at ≤ 5 m (1 Hz); at 2 Hz only ≤ 1.5 m (4.5 µrad there, 0.33 at 3 m) |
| flag pole 6 kg, 1 cm tip, 3 Hz | 0.11 | 0.023 | 0.003 | 0.0008 | 0.0001 | 7e-6 | AUDIT at ≤ 3 m (1.45 µrad there) |
| tower block 2 000 t, 2 mm, 0.5 Hz | – | – | – | 1 900 (30 m) | 456 | 37 | MATTERS to ~50 m |

Notes: the sweep (mass and amplitude each ×0.1, ×1, ×10) puts the tree's MATTERS distance at 5 m to 70 m and the AUDIT distance at 30 m to
300 m. Crosswind motion of a single vertical tower reads ~0 (axisymmetry; 0.375 µrad for 0.1 m at 10 m): only radial and vertical
motion count, which a wind driver must respect when it picks what to promote. A lawn **[M]**: a 1 kg/m², 5 cm rms lean at a 3 m correlation
length reads 4.5 mrad, almost all of it inside a few metres; a uniform lean of the whole lawn reads 1.8e-12 (axisymmetric
cancellation); a mown lawn (0.3 kg/m², 5 mm) is 136 µrad (AUDIT), a meadow (1.5 kg/m², 10 cm) is 13.6 mrad and tall crop (3 kg/m², 20 cm) 54 mrad
(MATTERS). Independent parts add in power (ratio to √Σ 0.996), parts in phase add in amplitude (4.2× at 100 clusters, my written
criterion was ≥ 5×: missed, spread positions flip gradient signs).

**The promotion rule** (to implement, §9): an object's sway is *physical* when its bound `B(d)` at any tower the world may have
exceeds the tolerance, and *visual* otherwise. The visual rung keeps a ledger line, `Σ m|U|G`, so what it leaves unread is
known and bounded (S6's existing "population tolerance" mechanism).

## 2. The lead design: a tree is an articulated rig

### 2.1 The pieces and the joints

Reuse `RigSpec`/`BoneSpec`/`RigSpec::transforms` and `Rigged` (a `TreeBody` per bone, same-bits mass, `MAX_BONES` 64 today; the
population walkers use it). A tree is: trunk pieces (a stem cut into `n` segments), branch pieces (each a few segments, children
of a stem node) and, in the near field only, leaf clusters. Each piece is a body in its own voxel grid and frame, so its mass is
exact and the engine's moments, skins and far read apply unchanged. Joint `i` between a piece and its parent is a rotation joint
(1 axis planar, 2 axes for a real tree) with

- stiffness `k_i = E I_i / ℓ_i` (torsional spring of the pseudo-rigid-body model of a cantilever; Howell [S]), where `E` is the wood's
  modulus along the grain and `I = π r⁴/4` (solid circle; taper: `r` at the joint). **The base joint is `2 E I/ℓ`** **[M]**: the clamp
  plane is half a cell from the first joint. Uniform springs converge as 1/N (−1.5 % at N = 64, never within 1 % in the sampled N) while
  the doubled base spring converges as 1/N² (N = 8: −0.71 %; N = 16: −0.18 %) (`articulated.py` B1);
- damping `c_i = 2 ζ k_i/ω₁` (stiffness-proportional, so higher modes are damped more); damping ratios for trees are a few
  per cent (Sellier, Brunet and Fourcaud; James, Haritos and Ades [R: §12]);
- gravity's geometric (P-Δ) stiffening comes free in reduced coordinates: it lowers the first frequency by 0.15 to 1.5 % for crowns of 0 to
  2 000 kg **[M]** (a linear modal model must add it by hand).

Checks **[M]** (`articulated.py`, oak stem 7 m, r 0.2 m, E 11 GPa, ρ 750): first frequency 4.374 Hz (Euler-Bernoulli, `λ₁ = 1.8751`), second 27.409 Hz; N = 1
piece is 30 % low (the control); with a 500 kg crown at the tip the chain gives 2.150 Hz at N = 8 against `√(3EI/(L³(M+0.2357m)))/(2π)` = 2.161 Hz (−0.54 %). Published tree sway
frequencies are of this order (a mature tree's first mode is 0.1 to 1 Hz; James et al. [R] and Sellier et al. [R] give measured values per species): the chain reproduces the theory it is
built from; calibration to field data is the first task of the generator (`TASK-S6-31`).

### 2.2 The three rungs

| Rung | What | Solver | Gravity | Replay | Contact |
|---|---|---|---|---|---|
| **R1** | Closed-form sum of modes per joint, driven by a keyed gust (steady-state response to a sum of sinusoids, so any time is a function evaluation) | none | exact per piece | bit-identical, seekable | no |
| **R2** | Dynamic joints: spring-damper joints in a reduced-coordinate articulated-body solver (Featherstone's ABA), implicit joint term, fixed step 1/240 s | new (~150 lines) in S7 | exact | bit-identical (fixed step and order) | through S7 impulses |
| **R3** | R2 with wind from S14's air solver (per-piece drag) and the pieces' drag back on the air | R2 plus a sink term | exact | bit-identical given the air | yes |

**R1** is the first rung and costs only a driver: a `Gait::Sway`-style variant beside `Gait::Walk` (closed-form sinusoids with
portable trig, `cav_core::trig`), per joint `q_i(t) = Σ_m a_{im} Re[H_m(ω) e^{iωt}]` with the mode shapes from the same beam
model (`chain_modes` in `articulated.py`) and `H_m` the single-degree-of-freedom response; the gust is the keyed seekable sum of
sinusoids of §5. Exact gravity follows because `Rigged` already carries the same-bits mass per bone through `RigSpec::transforms`.
**R2** is new machinery but small: the joint's spring and damper are made implicit by adding `h c + h² k` to the joint-space
inertia `d_i` and `−h k q̇` to the joint force in the ABA's second pass (a backward-Euler step on the joint term only). I did
not find this exact form in the literature (MuJoCo's `implicitfast` integrator is analogous [S]); I derived and tested it.
**[M]** Free decay of the 16-piece stem with a 500 kg crown at 1/240 s (the damper is stiffness-proportional, so the intended ratio at the loaded mode is 0.05·f/f₁(bare) = 0.0245, not 0.05): f +0.40 % over 40 s and +0.51 % over the 20 s `quick` run; ζ −13.9 % (40 s) and +7.1 % (`quick`) of the intended, so the log-decrement estimate is good to ~±15 % and **the 10 % damping criterion is not met in the full run**; energy never rose in 9 599 samples; a 40-piece
tree with joint stiffnesses ×10³ apart is stable at 1/240 and 1/60; the explicit joint control diverges at 1/60. **At 1/60 s the implicit
step is stable but wrong** (f −1.19 %, ζ 0.0552 against 0.0245, +125 %: backward Euler adds damping), so R2 runs at 1/240 s (substeps or
its own fixed clock). The bit digests of two runs and of a restart from step 1 000 are identical **[M]**.

### 2.3 How many pieces, and what they cost

- A stem needs ~8 pieces per bending mode for 1 % in f₁; branches 2 to 4 each; **leaf clusters are not pieces** beyond the near field
  (§1: audit-only), their mass is folded into the branch piece they hang from and their flutter is drawn only.
  A mature tree is then ~30 to 100 physical pieces; 200 is the budget used below [A].
- **Cost [M]** (`cost.rs`, planar ABA with the implicit joint, one core of a 2.3 GHz Xeon of this container, not the build PC): 57 to 81 ns a piece a step
  for chains, 44 to 62 ns for branched trees; a 200-piece tree costs 15 µs a step (chain) or 10 µs (branched). A spatial (3-D) solver has 6-vectors
  and 6×6 matrices, so I **estimate** 4 to 8× (`[D]`, not measured): 60 to 120 µs a step for 200 pieces, which brackets the 100 µs criterion (F1).
  At 240 steps a second that is 1.4 to 2.9 % of a core per tree, so a town cannot run every tree at R2.
- **A town of trees**: only trees within the tower's MATTERS distance run R2 (≤ ~10 on a 4-core build at this cost [D]); all others run R1 (a
  pure function of time: ~20 ns a joint [A], no state, any time reachable) or visual-only. Promotion between rungs must be invisible
  (§4.5): R1 and R2 start from the same pose, and R2 hands back to R1 by a blend of the joint angles over a few periods.
- **Far read** by LOD merge of the pieces up the hierarchy, using TASK-S6-29's root moments (§4.5).

### 2.4 Stability and determinism

Fixed step, fixed piece order (parents before children, siblings by index), no thread-order dependence, no `exp`/`sin` of libm
(portable trig only); the digests above show the same bits twice and across a restart. A control that *renumbers* the tree
was not built (the one I wrote adds a body: it shows the digest is sensitive, not that order matters); the task builds it
(`TASK-S7-16`). Energy: **semi-implicit Euler is not good enough for a pendulum run for hours**: over the full 10⁴ periods the mean energy
of the last 100 periods is below the first 100 by 2.4e-6 of m g L at 10° and 9.6e-5 at 90°, against a written criterion of ≤ 1e-6: **missed** (2.4× and 96×). The drift is not
linear in the number of periods (−4.0e-6 and −5.6e-5 at 3 000 periods; a 300-period `quick` run gives +7.9e-7 and −1.9e-4, a transient, which an earlier draft of this note wrongly extrapolated), so quote only the 10⁴ run. Periods are right (10°:
−0.011 %; 90°: 0.0000 % of the exact elliptic value; a compound bar +0.015 %). A symplectic or variational step is a task (`TASK-S7-17`).

### 2.5 Drawn motion equals mass motion

Because each piece is a body whose voxels are drawn in its own frame, the drawn pose is the pose the mass is read at: one
`transforms()` call feeds both. Visual polish (a bend field within a piece, leaf flutter) is added **in the shader only**, is
bounded (a few cm) and is audited by the same ledger line as a visual-only rung (§3). The test (`TASK-S21-17`) compares the drawn
silhouette's centroid and the read's centre of mass of a swaying rig.

## 3. The visual-only rung and where the line falls

Sources: GPU Gems 3 ch. 16 (Sousa, Crysis: trunk bend, branch and leaf detail bending by vertex colour channels [R]); SpeedTree
(proprietary; not recommended, §10); Ghost of Tsushima's wind (hierarchical sways with a per-instance phase [S]); pivot-painter
style per-element pivots (Unreal [S]). The same structure as the engine's: a hierarchy (base lean, branch bend, leaf flutter).

For Cavendish: a **sidecar** of per-voxel (or per-piece) pivot and weight (`u8` weights and an index) next to the voxel data, a
vertex-shader displacement `x' = x + Σ_k w_k(x) · bend_k(t)` with `bend_k` a pure function of the **rest position** and time,
and the same displacement in the far march's ray-brick intersection **or** a bounded drop criterion. **[M]** `visible.py` D1: a swing of 0.5 m (a tree top in
a storm) is under 1 px beyond 1 208 m (856 m at the screen centre), 0.1 m beyond 242 m, 3 cm (leaf flutter) beyond 72 m, 1 cm beyond 24 m,
3 mm beyond 7 m (constants from `lod-transitions.md` §10: `s` = 1713 px, κ = 1.41, τ = 1 px). So trunk sway cannot be dropped at the far
march (the far bricks begin near 240 m), only leaf flutter can. **Where the line falls**: visual-only for anything the bound puts under the
tolerance **and** whose motion is a bend of a rigid body already in the scene (far trees; the whole of every tree in a scene with no tower
within ~100 m; leaf flutter everywhere); physical (R1 or R2) for what matters (§1). **Perceptual side may be faked, sources physically
act on the world** (the audio split): the visual rung is perceptual, R1/R2 are the source.

## 4. How moving voxels sit in a sparse voxel world

No re-voxelising and no re-meshing per frame: voxel data and meshes are built once at rest, in the piece's own frame; a frame is a
transform (translation, rotation) per piece, a few floats, uploaded as instance data. The existing body-local greedy-mesh cache in
`scene.rs` and the quad arena already do this for walkers and vehicles.

1. **Frames and sidecar.** Per-piece frames (R1/R2) cost nothing in the voxel store. The visual rung adds a per-voxel pivot/weight
   sidecar (≤ 2 bytes a voxel [A]) built with the mesh.
2. **Vertex shader and far march.** The shader applies the piece frame then (optionally) the bend field. The far march
   (`world_render.wgsl`) tests rest-position bricks; a piece moving by ≤ half a brick can be marched in its own frame, and a larger
   one needs its bounds inflated by the amplitude: the amplitude of a sway is cm to 0.5 m against a brick of metres, so inflate by
   `A` (`TASK-S6-34`).
3. **Collision.** At rest geometry for the physics world (as the owner's population bodies do); a piece's own frame for R2. Visual sway
   never changes collision.
4. **Shadows, AO and the light volume.** Use the **rest geometry** for the light volume, AO and sun shadows (the light volume is a world-snapped
   pure function of the world; a sway that changes it breaks `emissive-light.md`'s no-flicker rule). Unreal's virtual shadow maps
   invalidate cached pages for any world-position-offset material every frame [S, recalled], which is the cost argument for the same choice. Drawn sway moves a leaf by ≤ 0.5 m against
   shadow and AO that stay at rest: bounded, and the error is the sway amplitude over the shadow's penumbra width (a task measures it).
5. **Picking** at rest geometry (visual) or the piece's frame (R1/R2).
6. **LOD, changes once and invisibly.** `lod-transitions.md` §10 swaps levels at `ε = κE s/d ≤ τ` with a 25 % dead band. **[M]** `visible.py`
   D2: a sway field that is a pure function of rest position and time multiplies the swap error by `1 + L` (L the Lipschitz constant of the
   displacement): 1.062 for a first-mode bend of 0.5 m at the top, 1.006 at 0.05 m (inside the dead band), but **2.14 for per-leaf random-phase
   flutter** (the control, outside it). So: bend fields are smooth and pure; per-leaf flutter fades out by the 1 px rule (3 cm at 72 m) before
   any swap that could reveal it, and is never an LOD level's property.
   **Sway LOD ladder for mass** **[M]** (`far_merge.py`, one tree, 0.4 Hz first mode): merging all pieces to **one rigid piece turning about the base (L1, lean)**
   is within 1e-6 rad from 50 m (top amplitude 0.6 m), 30 m (0.24 m and 0.06 m) and within 1e-10 from 100 to 200 m; to **one point at the
   centre of mass (L2)** from 100 m (0.6 m), 50 m, 50 m and 1e-10 from 200 to 400 m; a **fixed-centre** merge (the control: ignore the
   motion) is wrong until 100 to 200 m and beyond for 1e-10. The first-moment ledger (`Σ m|u_i − u_c| G_i + |u_c|·scale·Σ…`) is always ≥ the true
   error (pass) but up to 5·10⁶ times it at long range (my criterion was ≤ 1000×: missed): the second-moment ledger is a task (`TASK-S6-36`).
   Pieces merge up the hierarchy as the camera/tower distance grows, the merged pieces' masses and centres are exact sums, as TASK-S6-29 does for vehicles.

## 5. Drivers

- **Wind field.** `WindField { fn velocity(x, t) -> Vec3 }`, analytic now, S14's air solver later (R3). Analytic: mean profile (log or power law
  with the canopy roughness) plus gusts as a **seekable sum of sinusoids with keyed phases** drawn from a spectrum (Kaimal: `n S_u/u*² = 105 f /
  (1 + 33 f)^{5/3}` [R via Simiu et al. 2019]); `cav_core::cadence::keyed` (SplitMix64) gives the phases and amplitudes by key, so any time is a function evaluation (no state: scrubbing, replay and
  parallel evaluation give the same bits). Spatial coherence between trees: a phase delay `k·x` on each sinusoid (frozen turbulence, Taylor [S]).
- **Drag on a piece**: `F = ½ ρ_air C_d A_ref |u − v|(u − v)`; for foliage the canopy drag `S = −a C_d V |u|u` per volume [R: Finnigan 2000 [S]];
  a tree's drag falls less than ∝ `U²` because the crown reconfigures (Vogel exponent ≈ −0.2 to −1.2 [S]); a per-species exponent is a data field.
- **Contact and impulses.** A ball, a vehicle or a person striking a piece applies an impulse to the piece's joint through S7's contact solver (R2 only; R1 ignores it).
- **Keyed randomness.** Every phase, amplitude and per-tree offset is a function of `(world seed, object id, stream)`; there is no mutable RNG state.

## 6. One line element: yarn, string, rope, cable, rod, beam

**The model.** A chain of segments with nodes `x_j`, energy `E = Σ ½ EA ε² ℓ₀ + Σ ½ EI φ²/ℓ̄ (+ Σ ½ GJ τ²/ℓ̄) + Σ m g y` (stretch `ε`, bend turning angle `φ`,
mean segment length `ℓ̄`), that is a discrete elastic rod (Bergou et al. 2008 [R]); Spillmann and Teschner's CoRdE [R], Kugelstadt and
Schömer's position and orientation Cosserat rods [R] and Deul et al.'s direct solver for stiff rods [R] are the alternatives. The material is a number set: `E`, `ν`
(for `G = E/2(1+ν)`), density `ρ`, a section (solid circle `A = πd²/4`, `I = πd⁴/64`; hollow tube; I-beam; **stranded wire rope uses an effective modulus**, ≈ 10 to 30 % of the
steel's [S, not verified, the builder checks the rope's data sheet]) and a damping ratio. The palette already has `young/poisson` (`scenes/materials.ron`).

**Measured on one planar implementation (`rod.py`, energy minimisation and Hessian modes; no position-based solver)**:

| Test | Result [M] |
|---|---|
| G1 cantilever tip deflection `PL³/(3EI)` | N = 9: −0.35 %, N = 17: −0.09 %, N = 65: −0.006 % (the clamp plane at the middle of the first segment); control (EI halved): +99.8 % |
| G2 simply supported first mode | N = 16: −0.32 %, N = 32: −0.08 %; doubling E gives ×1.4142 |
| G3 taut string, T = 100 N, 5 g/m, 0.65 m | f₁ −0.04 % of `√(T/μ)/(2L)`; f₂/f₁ 1.9994; with a steel 1 mm bending stiffness 2.0062 against the stiff-string law 2.0092 (`B = π²EI/(TL²)` = 2.3e-3); halved tension 0.7069 (1/√2 = 0.7071) |
| G4/E1 suspension cable (1 kg/m, span 100 m) | sag within +0.8 % at N = 8, +0.04 % at N = 64 for sag/span 1/10 and 1/4; horizontal tension constant to 0.0000 % along the span; the parabola's H is −1.3 % (1/10) and −6.9 % (1/4) from the catenary's `w a` |
| E2 hanging stretch | +0.00 % of `μ g L²/(2EA)` |
| G5 materials | at 1 % deflection the deflection ratios are exactly the modulus ratios (oak 18.18, nylon 74.07, yarn 40.00 of steel); at 0.24 m deflection on 1 m nylon departs 6 % from the linear form (geometric nonlinearity) |
| E3 rope as exact rods | one 2 m rod 9e-12 rad from 20 000 points; difference to the catenary ∝ 1/N²: under 1 µrad at N = 32 (10 m), N = 2 (30 m); at 3 m N = 128 is still 1.1 µrad |
| G6 rigid bound | `δ = 1 mm` is unsafe (59 µrad at 3 m for 46 kg); use `δ_rigid = tol/(m·G(d))` |
| G7 stiffness range | explicit relaxation unstable from `ω_max h` = 2.7e3 (steel bar) and 1.1e4 (yarn); trapezoidal frequency error at 1/60: steel's 15 Hz mode −15 %, yarn −0.0055 %: steel members need ≤ 1/270 s or the rigid fallback |

So the same element covers the range; **where a stiff or direct solver or a rigid fallback is needed**: any member whose lowest frequency is above ~5 Hz at 1/60 s,
or whose deflection is under the bound, is treated as one rigid piece (cheap, exact). A steel beam is a rigid body; a wire rope is a stiff chain solved implicitly; a yarn is a loose chain.

**Pendulum, rope, cable, crane hook, swinging sign.** A pendulum is a voxel bob on a joint (R2) or on a rope. The ABA solver reproduces
the exact elliptic-integral period (10°: −0.011 %, 90°: 0.0000 %) and the compound pendulum `2π√(I/(mgd))` (+0.015 %); energy drift is the open problem (§2.4).
A rope attaches to voxel bodies at both ends by the end nodes being the bodies' attachment points (constraint rows in S7); tension is `EA ε` per segment (read for
free). Drawing: a polyline as a thin cylinder or a ribbon, instanced; not voxelised. **Mass:** `N` exact rods (`rod.rs`) with `λ` per rod; **LOD** merges
adjacent rods into one rod through the endpoints (error ∝ 1/N² above, bounded by the second-order term) and at distance into a rod chord and a point, with the same ledger as §4.6. Teardown's cables: I have **not verified** how Tuxedo Labs simulates and draws them and I do not rely on it.

**Rope dynamics methods** (not measured): position-based dynamics (Müller et al. 2007 [R]) and XPBD (Macklin, Müller and Chentanez 2016 [R]) are fast and stable but are
patented (§10) and PBD's stiffness depends on iterations and step; Jakobsen's Verlet [R] is the same family; a reduced-coordinate chain (the ABA of §2 with one DOF per
joint) is exact for inextensible ropes, costs O(n) and is free of the patents; a stretchy rope needs the line element's stretch term implicit (Newmark or backward Euler, the trapezoid
result above). **Recommendation: the line element's dynamics by the implicit step on the discrete elastic rod energy** (Bergou), with the ABA chain as the inextensible fast path.

## 7. Cloth: flags, tarps, banners, washing, curtains, sails, windsocks

Not voxelised. A particle mesh (shell or quad grid) with distance constraints (or stretch energy) and bending constraints (hinge
energy across edges: Bridson, Marino and Fedkiw 2003 [R]; Baraff and Witkin 1998 implicit cloth [R]), drawn as a thin double-sided surface. Mass is the
**exact polygon sheets** of `rod.rs` (Werner and Scheeres eq. 8); a sheet read as polygon sheets equals the same sheet as point masses (verified for rods **[M]**, the same
identity for sheets is the task's control `TASK-S7-23`), merged at distance with the bound of §6. Wind: per triangle drag and lift on the relative velocity
(Wejchert and Haumann 1991 [S, not verified]): `F = ½ρ A |v_rel| [C_d v_rel + C_l (n × (v_rel × n)))]`; the air solver later gives `v_rel` and receives the cloth's drag (top rung).
A flag's flapping frequency scales as `St = f L/U ≈ 0.4 to 0.6` near onset (Shelley and Zhang 2011 [R], Argentina and Mahadevan 2005 [R]; the dimensionless mass ratio
`ρ_s h/(ρ_f L)` sets the regime): the task checks the engine's cloth against that within a stated error (not measured here). A flag pole is a tree rig of one or two pieces plus the cloth. **Signal [M]**: a 0.25 kg flag is AUDIT at ≤ 5 m for 1 to 2 Hz only, so
the physical cloth is an R2-grade feature for the tower's near field and the visual rung everywhere else; the owner's "drawn equals mass motion" holds because both are the same particles.

## 8. Costs and the quality ladder

| Rung | What runs | GTX 1660 SUPER (native) | WebGPU |
|---|---|---|---|
| 0 off | rest geometry | 0 | 0 |
| 1 visual | vertex bend + flutter; piece frames from R1 | a few instanced draw calls; bend in the vertex shader (cheap; the existing mesh paths) [A] | same shader; bind-group sidecar |
| 2 physical (selected) | R1 for all near trees; R2 for those within the MATTERS distance | CPU 60 to 120 µs a tree a step [D] at 240 Hz: ≤ ~10 trees on a core | same CPU in wasm threads; single thread ≈ 3 trees [A] |
| 3 coupled | R3 with the air solver | air cost (S14) plus 1 sink per piece | web air solver limits apply |

The GPU cost is the instanced draw, not the solver: R1 and R2 run on the CPU in `f64`/`f32`; the shader only receives a transform per piece (a few floats). Numbers
for the GPU draw are assumptions; the GPU task (`TASK-S21-17`) measures the draw on the 1660 SUPER and in the browser.

## 9. Recommendation and the task split

**No new slice.** Add to the existing slices, reusing `rig.rs`, `motion_tree.rs`, S7's solver and contact, the keyed noise and the vehicles' articulated lorry:

- **S6 (things that move)**: R1 (`Gait::Sway`), the tree-rig generator and per-part materials, the rig draw for many rigs, the wind field, the visual-only rung, the promotion rule, the far merge.
- **S7 (things that fall and stack)**: R2 (the ABA solver with implicit joints, contacts into joints), the symplectic step, the line element, ropes, cables, cloth and their exact mass.
- **S14 (wider world, weather)**: the air-solver coupling (R3).
- **S21 (the look)**: draw of lines and cloth, rest-geometry shadows and AO, drawn = mass test.
- **S25 (LOD)**: the no-pop fixtures for sway.
- **S28 is not changed** (modal *read* of elastic solids is a different thing from a tree's driven sway; a tree as a voxel FE body is the alternative R2 and costs more).

Order: R1 and the wind field first (no solver, an exact-gravity tree), then the visual rung, then R2, then line element and ropes, then cloth, then R3.

**What is missing** (the owner's three questions): (a) *how rigs are drawn* today: per-bone voxel grids through the body-local mesh cache; a **many-rig instanced draw** and a sway
sidecar are new (`TASK-S6-32`, `-34`); (b) *a generator of tree rigs* from a library structure or parameters: `recipe/structures.rs`'s library tree is a single-material thin-structure test, not mass-correct
(trunk, branches and canopy are one material), so the generator and per-part densities (foliage as a density function) are new (`TASK-S6-31`); (c) *many rigs at once*:
`MAX_BONES` is 64 and a rig is a population item; a town of trees needs rigs shared per species (the transforms are per instance) (`TASK-S6-32`). S7 has **no joints** (its solver is soft-step contact),
so R2 is new machinery.

## 10. Licences and patents

- **Own code** for ABA, the line element and the wind (recommended: ~150 and ~300 lines). No dependency is recommended.
- If a library is wanted: Rapier (Apache-2.0), Pinocchio (BSD-2-Clause), RBDL (zlib), Bullet (zlib), PositionBasedDynamics by Bender et al. (MIT) **[S: from memory of each repository's licence file; check before adopting]**.
  SpeedTree is proprietary and not recommended. GPU Gems 3's chapter is text, the code is the engine's own.
- **Patents (an owner question, not legal advice, not read in full)**: US 7,616,204 B2 (position-based dynamics; Ageia, now NVIDIA; expires about 2027) and US 11,270,041 B2
  (compliant PBD, close to XPBD; NVIDIA; about 2040) [S]. The lead design (reduced-coordinate ABA, implicit energy-based rods) avoids both; **a position-based or XPBD rope or cloth should wait for the owner's ruling.**
- The repository's own licence is unstated, so recommending anything under a copyleft licence is excluded for now.

## 11. What was missed, not measured, not verified

Missed or changed by a finding (full list in the scoreboard at the end of `sway/CRITERIA.md`): A1's growth law (cubic, not quadratic), A2's control direction, A4's ratio (4.2), B1/G1 (first versions
converged as 1/N: clamp half a cell), B4 at 1/60 s (f −1.19 %, ζ +125 %) and its ζ at 1/240 s in the full run (−13.9 %, not within 10 %), B6's energy drift (2.4e-6 at 10° and 9.6e-5 at 90° over 10⁴ periods), C1's ledger ratio (≤ 10⁷× not ≤ 1000×), G6's 1 mm bound (unsafe), G7's steel
at 1/60 s. **Not measured:** E4 (a rope swing), E5 (cloth flutter), XPBD step-independence, a spatial (3-D) ABA's cost (estimated), GPU and WebGPU costs (assumed), any field comparison of tree
frequencies beyond the beam theory, Teardown's cable method, `GJ` twist (planar only), the colliding of a sway with the light volume (argued, not measured).
**Not verified:** wire-rope moduli and breaking strengths, material tables beyond `materials.ron`, the clamped-string form, Hart's Lipschitz wording, Wejchert-Haumann's formula, Vogel exponents.

## 12. Sources and what was checked

| Source | Used for | Checked |
|---|---|---|
| Featherstone, *The calculation of robot dynamics using articulated-body inertias*, Int. J. Robotics Res. 2(1):13–30, 1983; *Rigid Body Dynamics Algorithms*, Springer 2008 | ABA | named, not re-fetched |
| Sousa, *Vegetation procedural animation and shading in Crysis*, GPU Gems 3 ch. 16, 2007 | visual sway | named from memory; not re-opened |
| Bergou, Wardetzky, Robinson, Audoly, Grinspun, *Discrete elastic rods*, ACM TOG 27(3):63, 2008 | line element | named from memory; not re-opened |
| Spillmann and Teschner, *CoRdE: Cosserat rod elements*, SCA 2007; Kugelstadt and Schömer, SCA 2016; Deul, Kugelstadt, Weiler, Bender, *Direct position-based solver for stiff rods*, CGF 2018 | rod alternatives | named from memory; not re-opened |
| Müller, Heidelberger, Hennix, Ratcliff, *Position based dynamics*, J. Vis. Commun. Image Represent. 18(2), 2007; Macklin, Müller, Chentanez, *XPBD*, MIG 2016; Jakobsen, *Advanced character physics*, GDC 2001 | rope/cloth methods | named from memory; not re-opened |
| Werner and Scheeres, *Exterior gravitation of a polyhedron derived and compared with harmonic and mascon gravitation representations of asteroid 4769 Castalia*, Celest. Mech. Dyn. Astron. 65:313–344, 1997 | exact rod and sheet potentials | as in `rod.rs` |
| Storey and Cohen-Tannoudji, J. Phys. II France 4:1999, 1994 | first-order read | cited as in the paper note |
| Sellier, Brunet, Fourcaud, *A numerical model of tree aerodynamic response to a turbulent airflow*, DOI 10.1093/forestry/cpn024, Forestry 81(3):279–297, 2008 (venue and title corrected on review against Crossref) | tree frequencies and damping | title, venue and pages checked on Crossref by the reviewer |
| James, Haritos, Ades, *Mechanical stability of trees under dynamic loads*, Am. J. Bot. 93(10), 2006 (1522–1530, DOI 10.3732/ajb.93.10.1522) | tree damping | checked on Crossref by the reviewer |
| Chave et al. 2014 (tropical allometry) | rejected: tropical, wrong biome | read |
| Jenkins, Chojnacky, Heath, Birdsey, *National-scale biomass estimators for United States tree species*, Forest Science 49(1):12–35, 2003 (title and venue from memory, not re-opened) | the 1 470/400/55 kg split is a modelling input derived from it, not a checked number | recalled |
| Kaimal et al., Q. J. R. Meteorol. Soc. 98:563, 1972, via Simiu et al. 2019 | gust spectrum | secondary |
| Shelley and Zhang, Annu. Rev. Fluid Mech. 43:449, 2011; Argentina and Mahadevan, PNAS 102(6):1829, 2005 | flag scaling | named; the Strouhal range is recalled |
| Lima and Arun, *An accurate formula for the period of a simple pendulum oscillating beyond the small-angle regime*, Am. J. Phys. 74(10):892–895, 2006 | pendulum check | checked on Crossref by the reviewer; the AGM value is what the script uses |
| Bridson, Marino, Fedkiw 2003; Baraff and Witkin 1998; Wejchert and Haumann 1991; Finnigan 2000; Howell; Taylor; Vogel | cloth, canopy, PRB | recalled, **not verified** |

Subagent research reports supplied the allometry, citation corrections, wood properties and the rope/cloth literature; every number used in a pass criterion was measured here, not taken from a report.

## 13. For the owner

1. **Patents (PBD US 7,616,204 B2, compliant PBD US 11,270,041 B2):** may Cavendish use position-based rope and cloth? The lead design avoids them.
2. **Licence of the repository** is unstated: I assumed no copyleft dependency.
3. **S7 has no joints**: R2 is new machinery in S7 (≈ 150 lines); say if you would rather it sit in S6.
4. **Dynamic joints run at 1/240 s** (an implicit step at 1/60 s is stable but changes frequency by ~1 % and doubles the damping): fine for 10 trees on one core, not a town.
5. **Foliage as a density function** and per-part materials for trees are a data decision for S6's library.
