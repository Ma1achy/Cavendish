# S5 review: the world as one LOD octree and the gravity read that walks it

This is a fresh review of the S5 record as merged in #285 (`9b7b6ca`), held against
`s20-the-workspace`, the brief and record (`docs/slices/S5.md`), `plan/REBUILD.md` and CLAUDE.md's
quality bar. The owner's rulings (W3, A2, P8, C3, B3, L1) are taken as given. What is judged here
is whether the code and tests stayed honest to them.

## Verdict

The physics is sound and carefully recorded. I found no unsound error bound. Every requirement
has a test, and most have a control that can fail. The validation report is complete: all 116 of
S20's cases are present, with unchanged tolerances and unchanged `against` texts, and 30 cases are
new.

Four things should be fixed before the tag:

- one precision hole that the B3 ruling now hides at Earth scale (I1);
- the per-cell C3b change, which still needs its supporting measurement (I2);
- a C3b ledger that nothing holds to be non-vacuous (I3);
- the LOD level legend, which breaks §6's "legends generated from what is drawn" (I4).

The badge truncation (I5) and two broken recipe steps (I6) are cheap and should go in with them.

## Tests run (this review, own worktree and target, below normal priority, 6 jobs)

- `cargo xtask quick`: fmt and clippy clean. 800 tests ran and 800 passed, at the floor. nextest
  took 20.7 s; the 417 s total is a cold build in a fresh target.
- `cargo xtask gpu`: 46 tests ran and 46 passed, at the floor, in 31 s.
- The library-hash re-anchoring, re-run independently:
  - Method: on `2d8add9` I put a copy of the test's FNV-1a over every library scene's RON and JSON
    in `cav-sim/tests/`.
  - With that commit's own scene files it gives `0xd80e19eca98d7fc8`, the control.
  - With S5's `world-box`, `town` and `stress-1e10` files it gives `0x40081bb9107044c6`.
  - Both values are exactly those in `spec.rs:1318` and §7.3.
- Not re-run: `slow`, `oracle` and `validate`. Instead, I compared the report's JSON with
  `s20-the-workspace`'s.

## Important: fix before the tag

**I1. B3: at the largest planet allowed, the gradiometer's rounding is about one shot's noise,
and nothing reports it.**
- Files: `crates/cav-sim/src/world/base.rs:44,118` (`MAX_PLANET_RADIUS` is 1e7 m, so an
  Earth-sized planet is valid) and `crates/cav-sim/src/world.rs:843-849`.
- How the error arises. The base is read on its own, and the gradiometer is formed as lower
  minus upper of two interferometer phases. §7.18 measured that difference's rounding at
  7.5e-8 rad on a 10 km planet, whose interferometers read 5.5e7 rad each, and judged it at
  1.5e-3 of a shot's noise.
- Scaling to Earth. A uniform planet's `g` grows as `R`. At R = 6.4e6 m each interferometer
  reads about 3.5e10 rad, and the same 1.35e-15 relative rounding gives about 5e-5 rad, which is
  one shot's phase noise.
- What the criterion allows. As restated, B3 allows 1e-12 of 3.5e10 rad, that is 3.5e-2 rad.
- Nothing reports it. No estimate carries this error: the base's read is audited for
  quadrature only, and the badge's "within" covers only the departures.
- §3.4 rule. This is the IFO-minus-IFO cancellation that §3.4 says to form differentially.
- Failure scenario: a user sets `world.base: Sphere { radius: 6.371e6, … }`. The status bar says
  the read is within the ledger, while every shot carries about 5e-5 rad of rounding that no
  number mentions.
- Fix:
  - Measure at `MAX_PLANET_RADIUS` first, with the criterion written before.
  - Then either form the base's gradiometer differentially (a point mass's two interferometers
    differenced per flight node without cancellation, as §3.4 says), or carry the rounding
    (`~4 ulp` of the larger phase) into the read's estimate and the badge.
  - The ruling itself stands; this is about the implementation keeping it honest at the scale
    it admits.

**I2. C3b's second change, the per-cell check cut to within 10 cell diagonals, rests on a story
that was never measured.**
- File: `crates/cav-core/src/voxel/cut/tests.rs:691,752-756`.
- The first change was justified. The old allowance, `100ε(R/s)²·R/gap` of the difference,
  assumed the difference is about `V·gap/R`, and a piece level with the point breaks that. The
  new allowance, P8's law on the two potentials, is the right scale.
- The second change is not yet justified. With that law, cell 1063 at 4.29 m was over by 1.204.
  The record attributes the excess to the piece's closed form rounding: "a sliver beyond the
  aspect ratios P8's constant was fixed on". It then removes every cell beyond 1.08 m from the
  per-cell check.
- No measurement shows that the closed form, and not the moments read or the bound, is what is
  off. CLAUDE.md asks for "a measurement, not a story".
- The two readings cannot both hold:
  - If the attribution is right, it also says `c = 2000` does not hold for slivers. The 10-diagonal
    region still relies on that law for its allowance, so the check there is unproven too.
  - If the attribution is wrong, the change hid a per-cell bound failure.
- What is lost: beyond 1.08 m no far cell's term is checked against its error. That covers almost
  every arm point of the upper interferometer (5 m up). The body check covers only the sum of
  the terms.
- Fix:
  - Evaluate cell 1063's piece at that arm pair in extended precision. The paper's
    `mp_reference.field` is to hand, or double-double will do.
  - Compare it with both the closed form and the moments read.
  - Record the result in §7.20. If the closed form is the one off, say that P8's `c` does not
    cover cut-cell slivers.

**I3. C3b has no control that fails when the ledger is vacuous.**
- File: `crates/cav-core/src/voxel/cut/tests.rs:795-798,829-838`.
- What the control does. It asserts `left_out > 1`, the worst cell's error over its rounding
  allowance alone. That depends on the errors and the allowance, not on the ledger.
- What is only recorded. The body's ledger with that cell left out is printed, never asserted.
- Mutation that passes. Replace `moments_bound` (`kernel.rs:550`) by `f64::INFINITY`, or by
  `1e6 ×` itself, and every C3b ratio falls to about 0 and the test passes.
- Contrast with the walk. W3 guards the walk's ledger at ≤ 1000 × error. The new public
  `TreeBody::ledger` has no such guard, though the record says it runs about 160 to 180 times the
  error.
- Fix: add a W3-like non-vacuity criterion, ledger ≤ 1000 × error, per interferometer phase,
  written before measuring, as part of C3b's case or a sibling case. Alternatively, assert that
  the body's ledger with one cell left out fails at that cell's worst arm point.

**I4. The LOD level views' legends do not cover what is drawn (§6: "legends generated from what
is drawn").**
- `lod-tower-1.png`:
  - The legend lists one level, "−1".
  - The picture shows the yellow level-0 tint (the opened chunks, S4's band palette, which has no
    key) and outlines that, in this view, are only level −1.
  - Cause: `cap_levels` (`crates/cav-sim/src/world/lod_view.rs:312-335`) dropped levels −2 … −4,
    because 11,696 + 11,048 blocks exceed `MAX_OVERLAY_NODES` (20,000).
  - The note saying so (`lod_view.rs:328`) appears nowhere in the picture.
- `lod-camera.png`: the level tint has no legend at all.
- What the reader sees: two palettes on one figure, one of them unkeyed, and a cap that is not
  said.
- Fix:
  - Key the tinted levels: `lod_legend` (`crates/cav-plot/src/voxels.rs:565`) should take the
    tint's levels as well as `LodFrame::levels`, or the tint and the outlines should share one
    palette.
  - Show `LodFrame::notes` in the pane.
  - Regenerate the two pictures.

**I5. The world badge is cut short at 1920 px.**
- Files: `ledger.png`, and `crates/cav-app/src/panels.rs:363` for where the badge is added.
- The brief's §4 asks for `ledger.png` at 1920 × 1080 "so that it is not cut short". It still
  reads "world within 2e-3 rad (ledger a…". The full text is only in the left-hand message.
- W8 asks that the badge "says them truly". A truncated badge drops the node count.
- Fix: shorten the badge (for example "world ≤ 2e-3 rad · 38,229 nodes", with the long form on
  hover), or let the status bar give it its width. Then regenerate the picture.

**I6. Two recipe steps do not work.** Each is a few lines, and §2.10 makes them the slice's job.
- `docs/extending/a-voxel-body.md:101-102`:
  - The struct literal `ShapeSpec { kind, pitch, supersample }` does not compile, because S5 added
    `representation` and there is no `Default`. Use `ShapeSpec::new(kind, pitch, supersample)`
    (`crates/cav-sim/src/shape.rs:654`).
  - The step says to add to `S3_SCENES`, but S5's scene is in `S5_SCENES` (`dev.rs:933`).
- `docs/extending/a-shape.md:25-35` says `clip` returns `Some(self)` and to "give it a `work`".
  - `Clip` (`crates/cav-core/src/voxel/cut/mod.rs:234`) has only `prepare(&Grid)`.
  - `work`, `clip` and `convex` are on the crate-private `Stateless` (`mod.rs:274`) or on
    `CellClip`.
  - A newcomer would write methods that do not exist. Name `prepare`, `Stateless`, `Borrowed` and
    the `stateless_clip!` macro (`cut/analytic.rs:272`).
  - The same recipe omits two checks that a new kind passes silently:
    - the `Pieces` deny-list for curved shapes in `ShapeSpec::validate` (`shape.rs:695-702`);
    - `ShapeKind::is_polyhedral` and `faceted` (`shape.rs:486,504`) for a new polyhedral kind.
      Without them, `Exact` compiles and refuses at run time.

## Minor (fix when passing)

1. **P8, c = 2000 is loose for compact bodies.**
   - The compact bodies need 7 to 44 and the six measure 6.7 to 16.3, so a 50× rounding
     regression on a compact body passes both P8 and the calibration test.
   - ESA's ε(R/s)³ class beats the law on the aligned cube by 0.7 %. P8′'s slope is the real class
     discriminator.
   - Suggest a second, regression-only gate on the compact bodies at their own measured constant,
     named as such (§7.19 already puts per-aspect laws in IDEAS).
2. **R1's control passes by 6.5 % at one read only** (`slow_the_rings_miss_their_tolerance_at_half_the_radii`).
   Any tightening of the walk could make it pass silently. Consider radii at a third as a second
   arm.
3. **`held_out_w3` is `#[ignore]`d** (`crates/cav-sim/src/world/walk/tests.rs:479`).
   - The held-out evidence is honest: §7.3.1 was committed in 8c977e1 at 12:11, and the reads ran
     in c7528dc at 12:24.
   - But the test guards nothing after that one run. Put it in the slow tier, which takes 76 s in
     release, or say in §7.3.1 that it is a one-off.
4. **The seams pictures show no seam.**
   - `seams-off.png` and `seams-on.png` differ only by dither on the building's far edge, which is
     an artefact the cross-fade introduces.
   - SE1 measures the effect, but the demo does not show it. Redo item 5 with `overlay level` on
     and a camera at SE1's height (14 m, 20° down).
5. **The speckled level tint in `lod-camera.png` is a design edge, not noise.**
   - `world_render.wgsl:189-190` measures `d` as the largest axis distance, z included. A camera
     whose height above the ground falls inside a ring's band, in that ring's bricks, puts all of
     that ring's ground in the band, so the whole ring dithers.
   - Measure `d` horizontally for the band, or clamp the band where `|dz|` dominates. Add the
     default town camera height to the seam geometry test.
6. **`world.slab_equals_the_prism` moved twice, and the record calls it once.**
   - §7.4 recorded 3.440e-11. The report has 3.4135e-11, and §7.21 says "as §7.4 recorded".
   - Something after TASK-S5-24 moved it again (likely `LEAF_BLOCK` 2^16 → 2^12 changing the sum
     order). Say what, in one line.
7. **The progress grid has no local guard.**
   - The quoting fix is right: no unquoted `: ` title remains, `status: open` is gone, and the
     workflow is green since #280.
   - But nothing local parses `plan/tasks.yaml` or tests `progress_banner.states`, so seven bad
     titles broke the grid on every push unnoticed.
   - Add a quick check: a Python test with PyYAML in the Python tier, or an xtask lint for
     unquoted `: ` in titles.
   - `.github/workflows/progress.yml` cites `plan/check_plan.py`, which does not exist.
8. **C2's lattice offsets were chosen twice after failing runs** (§7.6). The record says so, and
   the numbers did not move. Note in §3 that the placement protocol was fixed after measuring.
9. **Documentation drift (ARCHITECTURE).**
   - `docs/ARCHITECTURE.md:18`: the `cav-sim` row omits `exact`, `body_draw` and `world::*`.
   - `docs/ARCHITECTURE.md:345`: `SceneView::lod` is in `cav-sim/src/view.rs:245`, not
     `cav-engine/src/lod.rs`.
10. **Documentation drift (crate headers).** The headers of `cav-core/src/lib.rs:6-7,13-15` and
    `cav-sim/src/lib.rs:4-13` still describe S3/S4 only.
11. **Documentation drift (inner.rs).** `world/inner.rs:28-31` argues for eight leaves while
    `MIN_INNER_LEAVES` is 2, and it quotes 328 B against octree.rs's 360 B.
12. **Documentation drift (orders).** The orders quoted in `shape.rs:80-81` ("1, 2, 3 and 5"),
    in a-voxel-body.md's table and in §7.6/§7.17 disagree; quote one set.
13. **Documentation drift (a-voxel-body).**
    - a-voxel-body.md:91 calls `TreeBody::ledger()` "a `Source`". It returns
      `Option<PiecesLedger>`, `None` for `Second`.
    - a-voxel-body.md:76 says Exact bodies "are drawn as voxels", which is true only in
      `draw voxels`.
14. **Refusal text.** `shape.rs:690` has about 18 literal spaces in a refusal ("one material
    and                  no parts"): a lost `\` continuation.
15. **Units.**
    - `rings::measured`'s `tolerance` (`rings.rs:121`) has no unit.
    - `base::ball_excess` (`base.rs:275`) states neither its unit (m²) nor the frame of `p`.

## What was checked and holds

- **Polyhedral kernel (P1–P8).**
  - The forms are W&S's with [X]'s rounding rules.
  - Every row has a control, except P4. P4 is a continuity check and needs none.
  - P8 is implemented as ruled: `c` was fixed on the calibration fixture before the six bodies
    were measured, the calibration is kept as a test, and the ESA control is in its own test.
- **Octree (O1–O3).**
  - Raw moments are additive and binomially shifted.
  - Carried `A_l` is the minimum of the triangle-inequality sum and `A_0 e^l`.
  - O2's "direct" is the leaves' true moments (even orders exact, odd orders by Cauchy–Schwarz).
    That is the right reference.
- **Walk (W1–W8).**
  - `Summary::bound` (`summary.rs:313-355`) sums `(l+1)A_l/R^{l+2}` to l = 16 and then a tail on
    `A_16 e^{l−16}`, infinite at `e ≥ R`. `Q_MAX` forces such nodes open. It is sound.
  - W3 as ruled is implemented as written: the larger interferometer's ledger over the larger
    interferometer's error, with the gradiometer out, and the pointwise ratios still printed.
  - The held-out check was written first (git order checked) and passed.
- **Library-hash re-anchoring.**
  - The test hashes only the scenes that existed at the anchor (`ADDED_SINCE_THE_ANCHOR` excludes
    the four new ones).
  - Since the tag, only `world-box`, `town` and `stress-1e10` changed among the old scenes.
  - The comment states the old-code-with-new-files procedure and its control.
  - Re-run here independently: both values reproduce (see "Tests run").
- **A2.**
  - A gradiometer whose interferometers sit symmetrically about the centroid cannot see a term
    odd in height. The tetrahedron's `xyz` octupole is such a term, so −(l+4) is the physics, not
    a fit.
  - The 30° control holds the octupole to −6, and the squashed-cube control is kept.
- **C3a.** It is sound, with two controls: `Second` alone, and one piece moved by 1 µm.
- **`moments_bound`** (`kernel.rs:550`): both forms are right.
  - The point form is `Σ(M/R)q^l = (M/R)q^L/(1−q)`.
  - The segment form is `Σ(l+1)q^l = q^L[(L+1)/(1−q) + q/(1−q)²]`.
  - The reach (centroid to cell centre, plus the half-diagonal) contains the piece.
- **L1 at 1e-6** is recorded as missed (4.8×), and TASK-S25-16 carries it.
- **Validation report:** 146 of 146.
  - Old vs new `report.json`: no case missing, and no tolerance, unit or `against` text changed.
  - Two values moved, both accounted for: the cube kernel's switch, TASK-S5-24.
- **Dependencies:** no workspace `Cargo.toml` changed since the tag. Every new public item is
  documented (`missing_docs` is warned and clippy runs with `-D warnings`), and nearly all state
  units and frames.
