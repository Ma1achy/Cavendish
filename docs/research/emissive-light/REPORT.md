# Report: emissive voxels and coloured light (research session, 6 Dec 2026)

Branch `research/emissive-light`. Files: `docs/research/emissive-light.md` (the note), `docs/research/emissive-light/emissive_audit.py` and `.out.txt`
(CPU audit), TASK-S21-07 to 16 in `plan/tasks.yaml`, a section in `plan/PROGRESS.md`, a line in `plan/IDEAS.md`.

**Answer:** yes. Recommended: `glow` material field (relative linear radiance; data look never reads it); emitter summaries on the octree that add like
the mass moments; a deterministic world-snapped ambient-cube light volume filled from an error-bounded tree cut with shadow rays; flood fill only as the cheap web rung;
emission joins the S21 GI later (no double count).

**Measured on the CPU (no GPU here):** a cube emitter is not a point (one point wrong 8 % at r = 3a; faces as points 1.3 %); node error 0.1 (s/d)^2 with a
flux-weighted centroid, rigorous bound holds but is 8 to 40x loose; flux conserved to 1e-16 up levels; room flux closes to 6e-4; flood fill is an octahedron (1.83) and leaks;
per-pixel sampling is 78 % RMS at one sample (my predicted ten-fold gain over uniform was **missed**: 3.8x). The cost and memory figures for the 1660 SUPER and the web are estimates.

**GPU tier and pictures the coordinator must run on the owner's PC:** none exist yet (no engine code). When S21-07 to 15 are built: golden images for T1/T2 (data look
bit-identical with glow materials present), T6 (no flicker, 60 frames at rest and a camera path), T3 GPU against CPU, T5 (pillar shadow, thin-wall leak), T11 (light pass GPU time, `cav bench`),
and one picture each of the rungs 1 to 3 in a lamp-lit room.

**For the owner (not blocking):** the name `glow`; relative units; epsilon 1 %; rung 3 as default; a coloured sun in the same slice or not.
`cargo xtask quick` could not pass in this box, for reasons outside this change: clippy fails compiling `winit` (the system libraries could not be installed: apt exit 100), and pyright reports 4 errors in the existing `python/tests/test_figures.py` (numpy stubs). This PR changes no Rust or Python in the repository.

**After the review (6 Dec 2026):** corrected the leaf evaluator from a one-angle result to a worst-case sweep, the cut rule and its cost (gate, 124 nodes mean), penumbra rays (adaptive), the ratchet (withdrawn), the control arms (T1 to T15), the missing GI task (S21-15), integer-exact summaries, units. Second audit: `emissive_audit2.py`.
