# TASK-S21-09: emitter light on the CPU, the reference: report

Branch `task/TASK-S21-09` (PR 413); 8 December 2026; CPU only (no GPU was used or needed). Design:
`docs/research/emissive-light.md` §3.1, §3.3, §4.2 and §8 (T3, T4, T5, T8, T14).

`docs/slices/S21.md` does not exist on `main` (S21-07 and S21-08 recorded their work under
`docs/research/emissive-light/`), so there is no section 7 to append to: this report, the note's §7 item 7
and the S21 row of `plan/REBUILD.md` carry the record. Say if the brief file is meant to be created.

## What was built

- `crates/cav-core/src/voxel/light.rs`: the **leaf evaluator** and the gate, pure maths. The irradiance (per
  unit radiance) at a point on a surface of a given normal from a cube's Lambertian faces: exact (Lambert's
  formula on the rectangle, cut at the receiver's horizon) below 4 sides, 2 x 2 points to 8, one point beyond,
  and exact at any distance when the horizon cuts the face; a `Volume` cell is an isotropic point of the six
  faces' flux (intensity `Phi / 4 pi`); a node's seven lobes at its centroid; `gate_passes` (the rigorous gate),
  `fit_passes` (the control). Only `+ - * / sqrt`: the angle of an edge is `atan_portable` (three halvings and
  a Taylor series), so the same bits natively and in the page.
- `crates/cav-sim/src/world/light.rs`: `LightScene` (`new`, `irradiance`, `ambient_cube`, `ambient_cubes` on the
  pool, `brute_force`, `normal_incidence`), `LightParams` (epsilon 5 %, cap 256 nodes, `CutRule`, shadows on/off,
  rays a lobe), `AmbientCube`, `Stats`. The cut and the adaptive shadow rays as in the module documentation; the
  shadows go through `Occupancy::cast`, the shared ray query.
- `cav-core/src/voxel/emitter.rs`: `EmitterSummary.channel_bounds` (the box of the faces of each colour) and
  `reach_about_channel`: additive to S21-08 (13 emitter tests and 9 tree tests still pass, the tree equals a
  fresh build). It makes each colour's cut independent of the others' lamps.
- Docs: `docs/ARCHITECTURE.md` (a row), `docs/extending/a-material.md` (a section), `docs/profile/spans.md`
  (spans `light.scene`, `light.cubes`; counters `light.rays`, `light.cells`), the note's §7 item 7 and the S21
  row of `plan/REBUILD.md`, `plan/IDEAS.md`.
- Nothing is in a scene spec (the scene is built beside the tree), so a scene without emitters costs nothing;
  `slow_the_undo_history_is_bounded_by_bytes` (`cav-memtest`, 1000 bodies and 1000 towers) passes.

## Criteria (written in the test files' headers before the first run) and results

| Criterion | Result | Control arm (fails the same test) |
|---|---|---|
| T3a: worst leaf error <= 1 % of normal-incidence irradiance `a^2/r^2`, 300 directions x 8 normals at r/a in {3, 4, 6, 8, 8.01, 12}; reference: 16 x 16 quadrature a face where the cube is wholly above the receiver's plane, stratified Monte Carlo (10^4 a face) where it straddles (about 1300 of 2400 cases per distance) | pass: 0.03 %, **0.81 %**, 0.31 %, 0.26 %, 0.66 %, 0.27 % | one point per face at 3a: **7.2 %**; the one point at the centre at 6a: **12.1 %** |
| T3b: a closed 8 m room, walls' E x area summed = the lamp's flux `6 pi a^2` within 0.5 % | pass at two levels: the evaluator alone (100 x 100 per wall; leaf rule, node lobes, Volume cell) and the world (32 x 32 a wall of 0.25 m cells, shadow rays through the walls, the full cut): **1.0006** | a wall dropped is short by 16.6 % (each of the six) |
| T3c: a Volume cell on a sphere of 200 directions (+6 axes, +8 diagonals) within 1 % of a uniformly glowing cube | pass | six Lambert lobes of the same flux differ by 33 % on an axis and 15 % on a diagonal (the note's 73 % is `sqrt 3` against 1, the same brightness on an axis, not the same flux) |
| T4: two coloured lamps equal the sum of runs of each (the dark lamp stays as a solid block): 1e-12 relative at 200 points with occluders | pass: shared colours leaf by leaf **3e-16**; pure red and pure blue in one chunk with the cut at 5 % **0**; shared colours in two chunks with the cut **3e-16**; shared colours in one chunk with the cut at 5 %: within 5 % of the normal-incidence irradiance (the merged group is not two groups) | per-channel `max` is off the sum by more than 10 % |
| T5: pillar shadow centre and width within 2 cells (one volume cell) of the geometric shadow | pass: dark cells 3 to 8 (centre 6.0, width 6) against [3.0, 8.7] (5.9, 5.7) | — |
| T5: behind a one-voxel wall, 25 points two voxels away get under 2 % of the unobstructed value | pass: **0** (every ray blocked) | the unshadowed light is the unobstructed value |
| T5: penumbra of a half-plane over a bar of 16 lamps: RMS of the shadowed light against one ray for every face <= 5 % of the unshadowed light | pass: **0.05 %** (48 penumbra points, groups used at 19 or more) | one ray a lobe: **16.8 %** (the note's 40 % was a hash-chosen ray over another bar) |
| T8: the cut at 5 % within 5 % of the normal-incidence irradiance of the sum of every face by the same leaf evaluator, 1000 points x 6 normals, 80 lamps | pass: worst **0.045 %**; as a fraction of the sum itself (where the sum is at least 5 % of normal incidence): median 3e-4, p99 2.5e-3, max 3.8e-3; groups at all 1000 points (160 a point) | — |
| T8: two equal lamps at opposite corners of a chunk, 3 s, 4 s, 8 s, 100 directions: that bound and <= 5 % of the sum where the sum is at least a fifth of the normal-incidence value | pass: gate 0.6 % of normal incidence, **3.0 %** of the sum (it descends at 3 s and 4 s, uses the node at 8 s) | the fit rule `0.1 (s/d)^2` at the same epsilon: **20.2 %** of the sum at 3 s (11 % at 4 s; the note's audit: 22 % and 13 %) |
| T8: the cap raises epsilon, never drops a node, and the error is within the epsilon it reports | pass (cap 6 nodes a colour; 200 points) | the cap off keeps epsilon and uses more nodes |
| T14: ambient cubes of 300 points the same bits on 1, 2 and 6 threads and one at a time | pass | a sum by thread-partitioned partials differs between thread counts |
| The scene's leaves are the tree's summaries (every chunk, colour, lobe, moment, box) | pass | a recoloured lamp differs |
| Review of PR 413, IMPORTANT 1: lamps whose lobes sit in different places (four showing only +x at one end of a chunk, four showing only −x at the other), 200 points 20 to 300 cells out, six normals: cut within 5 % of normal incidence at epsilon 5 % and within 1 % at epsilon 1 % | pass: **0.062 %** and **0.027 %** (3078 and 2862 groups) | each lobe at the group's one centroid (the first build): **6.5 %** at epsilon 5 % (the reviewer measured 7.6 % on theirs) |
| Review, MINOR 1: one lamp seen from 4.5 to 7.5 cells at epsilon 0.02 %: the cut equals the leaf sum within epsilon | pass | `FAR_OVER_SIDE = 0` (run by hand): fails |
| Review, MINOR 3: the Monte Carlo reference of the straddling cases at 4a (the greatest leaf error): the 10^4-point value against a 9 x 10^4-point one, 184 cases | pass: differ by **0.002 %** of normal incidence at most (the standard error is far under the 0.81 % it checks) | 25 points a face: 0.71 % |
| The plane rule (below) | pass: worst error **0.13 %** with it, **1.0 %** without (7.9 times), for points in the plane of 60 lamps spread over a chunk | — |

Not claimed: no speed (no profiler measurement; the work is reported as rays, groups and faces in `Stats` and
as the counters `light.rays` and `light.cells`). The test run is 2 s in the debug profile.

## Calls made (worth a second look)

1. **A horizon-cut face is exact at any distance.** The note's rule (one point beyond 8a) measured 2.2 % of
   normal incidence at 8.01a and 1.3 % at 12a on cubes the receiver's horizon cuts (1.3 % at 4a with 2 x 2):
   a point is above the horizon or not, and the half face above is all the light at grazing incidence. The
   note said the builder's test would include these against Monte Carlo; with the rule as written it fails;
   with this change it passes (table). **The GPU evaluator needs the same rule** (an `atan` in the shader,
   only where a face straddles).
2. **Each colour is cut on its own** (own centroid, spread, reach, counts, shadow targets): needed for T4 to
   hold to 1e-12 for emitters that share a colour channel, and the note said colour channels are summed
   independently. The price is three cuts a point.
3. **The plane rule**: a group is used only when no axis plane through the point, and no plane of a
   requested normal, cuts its faces (their cells, half a voxel either side of their centres). The gate's
   second-order bound does not cover the kink of `max(n.w, 0)`, and the leaf evaluator is exact for a face
   the horizon cuts; without the rule a group at the point's own height errs at first order in `s/d` (1.0 %
   against 0.13 % here, and 1.8 % against 0.19 % at epsilon 20 %). It costs 2.0 times the groups on that test
   (27 666 against 13 770): a cheaper split at the plane is in `plan/IDEAS.md`. The measured error is far
   below 5 %, so a reviewer may prefer to drop it; `CutRule::GateOnly` is the switch. **For S21-10's budget:**
   the rule roughly doubles the groups a point uses where a cluster is cut by one of the point's planes
   (here 2.0 times, and nothing where no plane cuts), so the per-point group count to budget is the
   `max_nodes` cap (256 a colour by default), not the unplaned average; the cap raises epsilon, reported.
4. **A group is also used only beyond 8 cells from its nearest part** (`FAR_OVER_SIDE`): the gate bounds a
   node against its faces as points, which is the leaf rule only beyond 8a. Both guards make the delivered
   error about 100 times below the 5 % bound on the random scene (worst 0.045 %; see call 9 for the scene
   it did not cover). The 8-cell guard has its own test (one lamp at 4.5 to 7.5 cells, epsilon 0.02 %).
5. **The error is measured against the normal-incidence irradiance of the flux** (`Sum Phi/(pi d^2)`), which is
   what the gate bounds (a receiver at a graze sees a tiny sum, and a ratio of it says nothing). The note's
   wording is "5 % of the sum": the two-corner test holds both, the sum's only where it is at least a fifth of
   the normal-incidence value; the fit-rule control fails the stricter one (20 %), not the other (4.1 %).
6. **The adaptive rule, as measured.** Four rays a group at the middle of four equal strata measured 10.5 % RMS
   on the penumbra test; evenly spaced including both ends of the concatenation of lobes, 8.0 % (the lit
   faces are at the start of each lobe's run, not of the concatenation); **four rays a facing lobe, both ends
   included: 0.05 %**. A shadow edge crosses a run once, so a monotone shadow cannot hide from both ends. The
   price is up to four rays for each lobe that faces the point (not four a node); a pillar (an island inside a
   run) can still be missed: the pillar test does not exercise it, `IDEAS.md` has it.
7. **A group of at most four faces is evaluated face by face** (a ray each), and so is a facing set of at most
   four; a ray goes to the air cell in front of a face, to the cell itself for a `Volume` cell (blocked unless
   the cell first met is it); faces pointing away from the point are not asked.
8. A `Volume` cell's flux is six times a face's (S21-08's call); its intensity is `Phi/(4 pi)`.
9. `EmitterSummary` gained `channel_bounds` (144 bytes a node) and `lobe_first` (the first moment of each
   lobe in each colour, 1008 bytes a node), the only changes to S21-08's types. `lobe_first` is the review's
   fix (below): with it each lobe of a group is placed at its own centroid and the gate's `A2` is the spread
   of each lobe about its own centroid (`EmitterSummary::lobe_spread`, the parallel-axis theorem: never more
   than the whole spread), so lobes in different places (a lamp showing only +x beside one showing only -x)
   are a case the gate covers. The first build placed every lobe at the group's one centroid, which leaves a
   first-order term the gate's second-order bound does not hold (6.5 % at epsilon 5 % on the corridor test);
   the "about 100 times below 5 %" of call 4 was true of scenes where every lobe shared a centroid. The
   gate is the same formula and still bounds the error against the faces as points, because every lobe's
   centroid is inside the group's box, so every lobe is at least `d - e` away.
10. Not done (by the brief's split): the GPU, incremental relight, the per-frame ray cap and badge, far-emitter
    clip radius `r_cut` (a source farther than `E_min` allows is still summed), saving the sidecar.

## Checks run

`cargo test -p cav-core --lib voxel::light` (8), `voxel::emitter` (14); `cargo test -p cav-sim --lib
world::light` (13), `world::emitters` (9); `cargo clippy -p cav-core -p cav-sim --all-targets -- -D warnings`
and `cargo fmt` clean; `the_recipes_name_things_that_exist` passes; `slow_the_undo_history_is_bounded_by_bytes`
passes.

## For the coordinator on the owner's PC

No gpu-tier test and no picture is needed: this task is CPU only and nothing reads it yet. For S21-10, which
holds the GPU to this reference: the cell values to compare are `LightScene::ambient_cube` (linear RGB, six
faces, `Lobe::FACES` order), with shadows on and the default parameters; the tolerance there (2^-10 relative)
is S21-10's own.
