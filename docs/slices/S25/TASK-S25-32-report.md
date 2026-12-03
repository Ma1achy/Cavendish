# TASK-S25-32 report: bodies picked through the shared ray query

Branch `task/TASK-S25-32`. Full record: `docs/slices/S25.md` §7.31.

**Done**
- `cav-core::voxel::ray::body`: `Occupancy::of_tree` (a body's leaves as occupancy on the tree's own
  grid), `Occupancy::cast_posed` (the ray taken into the body's frame by its pose: translation and,
  with an orientation, the turn back), `leaf_of` (the leaf that holds a cell).
- `cav-app::tools`: `pick` uses `body_hit` (each body's cached occupancy, cast through its pose) in
  place of the slab test over every leaf; `body_hit` and `world_occupancy` are public for the tests.
  A turned body is now picked where it is drawn (the old pick ignored the orientation).
- Tests, each with a control arm: body rays against a brute force of every cell (3 poses × 12,000
  rays, bits equal); occupancy equals leaf cells; the pick against the old slab test on three
  two-material bodies (one turned, one spinning, two clock times; worst |Δt| 1.6e-14 m) and after a
  tree is replaced; `town`'s 1,291 resident chunks, 12,000 rays and 10,000 sweeps against brute
  force (bits equal); body in front of and behind the world's face.
- `docs/ARCHITECTURE.md` row for the ray query updated. No `docs/extending/` recipe touches the pick.

**Said plainly**: against the old slab test the distance agrees to 1.6e-14 m, not bit for bit (its
box edges are computed differently); the bit-for-bit claim is held against the brute force of the
query's own cell formula.

**Pre-existing, not mine**: `cav-app` `a_held_nudge_is_one_undo_and_esc_cancels_it` and
`a_held_session_while_playing_is_one_undo` fail on `origin/main` too; `cav-core` `the_linear_kernel_s_far_slope`
and two `validation_c3b_…` fail here (code untouched; likely the platform's sin/cos); `cargo xtask
quick` stops at pyright on `python/tests/test_figures.py` (this box's numpy stubs).

**For the coordinator**: no gpu-tier test or picture (nothing drawn changed). Please run
`cargo test -p cav-app --test editor` and `cargo test -p cav-core voxel::ray` on the owner's PC,
and `cargo xtask quick` there. `cav-app` needs a winit platform feature to build on Linux
(a local, uncommitted override was used here).
