# TASK-S21-12: Emitter Level of Detail (`T7`, `T8`) — Pre-registration & Report

> **Strict Pre-registration Notice:** Section 1 below was committed alone in its own commit **before** any Rust, WGSL, test, or metadata file of `TASK-S21-12` was created or modified, and MUST NEVER be altered afterwards. Any measurements, findings, or implementation notes belong solely in Section 2+.

Branch `task/TASK-S21-12`. Brief: `plan/tasks.yaml` (`TASK-S21-12`); `docs/research/emissive-light.md` (§§4.1–4.4, §5, §8 `T7`, `T8`); `docs/research/emissive-light/REPORT.md`.

---

## 1. Pre-registered pass criteria (committed before any engine or shader code)

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| `EL-1` (`T7`) | Exact flux conservation through levels & drawn coarse glow | In `EmitterTree`, integer fixed-point flux (`u128`, `2⁻¹⁶` units) is conserved bit-for-bit across all levels `0..=top` (`level_flux(l) == level_flux(0)`), and every parent node's area-weighted mean `coarse_glow(node, lobe)` power equals the exact sum of its children's power. In `FlatLight`, every parent node's lobe face counts (`W_COUNTS[0..7]`) equal the exact integer `u32` sum of its children's counts, and every parent node's flux weights (`weights[0..7]`, `Φ_l / π`) equal the sum of its children's weights within `f32` precision (`<= 1e-5` relative). On GPU (`light_volume.wgsl`), replacing a usable node by its children changes the unshadowed irradiance by at most the gate (`<= 5 %` of normal-incidence irradiance). | **`any-cover` control:** assigning the brightest child's radiance to a parent node/cell inflates coarse flux by `> 1.4×` (`>= 40 %` excess), breaks exact flux conservation across levels, and causes a `> 5 %` pop (`>= 40 %`) on the GPU when comparing a coarse node against its children. |
| `EL-2` (`T8`) | Rigorous GPU gate cut (`<= 5 %` worst case, opposite-corner emitters, `256`-node cap) | `usable()` in `light_volume.wgsl` and `FlatLight` evaluates the rigorous gate `3 A₂ / (d − e)⁴ <= ε Φ / d²`, `d − e > 8 · pitch`, and exact integer half-voxel axis-plane straddling (`lo < ph[a] && ph[a] < hi`). On GPU: **(a)** on a multi-lamp scene (`80` lamps, `1/8` `Volume`, `pitch = 0.25 m`, `ε = 5 %`), sampled cells across all `3` clipmap levels agree within `<= 5 %` of normal-incidence irradiance against the all-leaves evaluator (plus `2⁻¹⁰` `f16` margin); **(b)** on two equal emitters at opposite corners of a node (`[1, 1, 1]` and `[30, 30, 30]`, `s = 32 · pitch`), GPU irradiance at `3 s`, `4 s`, and `8 s` stays within `<= 5 %` of both normal-incidence irradiance and the leaf sum (where sum `>= 0.2 · normal_incidence`), descending to leaves at `3 s` and `4 s`; **(c)** on an over-cap scene (`> max_nodes` active nodes), doubling `ε` keeps every GPU cell within its reported `ε` of the all-leaves sum without dropping nodes. | **Control A (typical-error fit `0.1 (s/d)² <= ε`):** accepts the opposite-corner coarse node at `3 s` and `4 s` on the GPU, failing by **`~20 %` (`~21×` the fit value, `>> 5 %`)**. **Control B (node-dropping cap):** dropping nodes past `max_nodes` instead of raising `ε` fails the reported-`ε` bound on the over-cap GPU scene. |
| `EL-3` (`T8`) | Path independence on the GPU (pure function of `(cell, node)`, zero history) | The GPU cut and cell irradiance depend strictly on `(cell, node)` and the world (zero camera coordinates, zero previous-frame eye/cut history, zero frame counter). Driving two distinct camera paths arriving at the same final eye/cell (Path A: approaching from far outside; Path B: approaching from nearby / opposite direction) produces **bit-identical** GPU texture bytes at every resident cell across all `3` clipmap levels (`0` differing texels). | **Camera-history cut control:** enabling a history-dependent ratchet cut (biasing the gate from previous camera position along the path) produces differing GPU bytes at the same resident cell between Path A and Path B. |
| `EL-4` | Coarse world nodes resident (far & unloaded emitters) + far-emitter clip rule & badge | **Coarse world nodes resident:** `LightScene`, `FlatLight`, and `light_volume.wgsl` light the scene from resident coarse `EmitterTree` nodes (`level >= 1`, `child_count == 0, face_count == 0`) when `L0` chunks are unloaded (both unshadowed and shadowed via coarse `ShadowOccupancy` / lobe-centroid rays); loading the `L0` chunks shifts the unshadowed field at cells passing the gate by at most **`ε` (`<= 5 %`)** without pop-out or cutoff. **Far-emitter clip rule & badge:** `E_MIN = 2⁻¹⁰ · π`, `cut_off_radius = sqrt(flux_over_pi / E_MIN)`. `LightVolume` raises the outer level's cell pitch (`outer_shift` from `2` up to `MAX_OUTER_SHIFT`) until the outer clipmap radius reaches `max_r_cut` so bright far emitters light surfaces past the default level-2 radius. When `max_r_cut` exceeds the capped outer radius, `LightVolume::notes()` emits `"emitter light clipped: ..."`, wired via `WorldGpu::light_notes` -> `Renderer::world_counts().1` -> `cav-app` warnings/badges, while `LookSpec::data()` and non-`Shaded` styles emit `0` light notes and allocate `0 B` VRAM. | **Control A (no coarse fallback):** omitting unloaded coarse nodes (`child_count == 0, face_count == 0`) leaves the scene dark (`0` irradiance) while `L0` chunks are unloaded (`100 %` error). **Control B (no outer-pitch raise / capped):** keeping `outer_shift` fixed at `2` clips a bright emitter beyond the default level-2 radius (`0` irradiance at `r > default_radius`) and triggers the `"emitter light clipped"` badge. |
| `EL-5` | WGSL / WebGPU hygiene, `wasm32`, `cav-prof`, and workspace build | `light_volume.wgsl` and `world_render.wgsl` pass `naga` validation, respect core WebGPU limits (`<= 8` storage buffers per stage, bounded loops), `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo check --target wasm32-unknown-unknown -p cav-app`, and non-GPU unit tests (`cav-sim`, `cav-render --lib`, `cav-engine`, `cav-app`, `xtask`) pass with zero `unsafe` and zero uncatalogued `cav_prof::span!` macros. | — |

---

## 2. Implementation summary & non-GPU verification results

### 2.1 Architecture & changes implemented

- **`crates/cav-core/src/voxel/light.rs` (`E_MIN`, `cut_off_radius`):**
  - Added `E_MIN = π / 1024.0` (`2⁻¹⁰ · π`) and `cut_off_radius(flux_over_pi) = sqrt(flux_over_pi / E_MIN)` (returning `0.0` for non-positive or non-finite inputs), matching `docs/research/emissive-light.md` §5 (`45.14 m` for `L = 100`, `A = 0.0625 m²`; `9.03 m` for `L = 4`).
- **`crates/cav-sim/src/world/emitters.rs` & `crates/cav-sim/src/world/light.rs` (`LightScene::new_with_loaded`):**
  - Added `EmitterTree::coarse_glow_any_cover` as the paired `T7` failing control (brightest child radiance applied across the coarse parent node instead of area-weighted mean).
  - Added `LightScene::new_with_loaded(field, tree, occupancy, params, is_loaded)` recording unloaded chunk/subtree flags per colour channel (`unloaded: BTreeMap<NodeKey, [bool; 3]>`) so unloaded `L0` chunks evaluate via resident coarse `EmitterTree` summaries without calling `field.emitters_in` on unloaded chunks, casting lobe-centroid visibility rays (`clear_point`) through coarse `Occupancy` when shadowed, while mixed loaded/unloaded ancestors split to their children cleanly.
- **`crates/cav-sim/src/world/light/flat.rs` (`FlatLight` layout & controls):**
  - Used spare node words `W_SIDE = 51` (`info.side as f32`), `W_LEVEL = 52` (`node.level`), and `W_FLAGS = 53` (`FLAG_UNLOADED_NODE = 1`, `FLAG_MIXED_UNLOADED = 2`), leaving pure unloaded summary nodes with `W_TOTAL = 0` and `W_COUNTS = 0` and gating `nth_face` on `(flags & FLAG_MIXED_UNLOADED) == 0 && total <= DIRECT` so `FLAG_MIXED_UNLOADED` interior nodes descend cleanly.
  - Added `FlatLight::max_cut_off_radius`, `FlatLight::with_any_cover_coarse_nodes` (`T7` control), `FlatLight::without_unloaded_coarse_nodes` (`EL-4` control), and `FlatLight::ambient_cube_with_history`, implementing planted control arms `fault = 3` (typical-error fit `0.1 (s/d)² <= ε`), `fault = 4` (camera-history ratchet cut), and `fault = 5` (drop nodes over `max_nodes` without raising `ε`).
  - Merged `origin/main` (`ea9a5983`, `Opt Wave 4`), combining parallel `ChunkSolidCache` `L0` builds and `LightVolume::invalidate_box` / `ShadowWindows::full_dirty` / `RayCap` improvements with `LightScene::new_with_loaded` and `clear_point` target-cell exemption (`lobe == 6`), plus matching `missing_loaded` guards across `LightScene::eval`, `FlatLight::cut`, and `light_volume.wgsl`.
- **`crates/cav-sim/src/world/light/shadow.rs` & `crates/cav-render/src/light_shadow.rs`:**
  - Scaled `longest = LONGEST >> self.level.saturating_sub(2).min(6)` in `BlockGrid::cast` to prevent `i32` overflow in Amanatides–Woo crossing numerators when `outer_shift > 2`.
  - Updated `ShadowWindows::sync` to shift voxel queries by `self.grids[level].level()` instead of hardcoded `level as u32`.
  - Added `notes_with_clip(cap, pending, far_clipped, max_r_cut, outer_radius)` emitting `"emitter light clipped: brightest emitter reaches {max_r_cut:.1} m past the {outer_radius:.1} m outer volume"`.
- **`crates/cav-render/src/light_volume.rs` & `crates/cav-render/src/light_volume.wgsl`:**
  - Added `DEFAULT_OUTER_SHIFT = 2` and `MAX_OUTER_SHIFT = 5`, clamping `LightVolume::set_max_outer_shift` and asserting `Clipmap::set_outer_shift` within `2..=MAX_OUTER_SHIFT`. `Clipmap` stores per-level `shifts: [u32; LEVELS]`, passed to `cs_fill` in `FillUniform::head[3]` and to `Fetch::new_with_shifts`. `LightVolume::set_scene` selects the smallest `shift in 2..=max_outer_shift` covering `flat.max_cut_off_radius()` against `RAMP_END * pitch * (2 << shift)`, updates `Clipmap` and `ShadowWindows::set_levels`, and records `clipped_far`.
  - Precomputed the ray-length clip (`LONGEST >> (shifts[level].saturating_sub(2)).min(6)`) into `FillUniform::shadow[3]`, guarded `has_unloaded` via `FillUniform::caps[3]`, merged `FLAG_UNLOADED_NODE` handling cleanly into `cut_root` with a single `add_node` call site, and collapsed duplicate `cut()` calls in `cs_fill` into a single bounded `t_iter < 65u` loop to keep compute register pressure and Level-0 4-cell frame latency lean.
  - Transliterated `usable`, `clear_point`, unloaded/mixed coarse node traversal, and control arms `fault = 3, 4, 5` one-for-one in `light_volume.wgsl` (`Fill::history_eye` occupies 16 bytes; `size_of::<FillUniform>() = 2192 <= 2304`), preserving strict `(cell, node)` path independence under normal execution (`fault = 0`).
- **`crates/cav-render/src/world.rs` & `crates/cav-render/src/renderer.rs`:**
  - Passed `active.volume.cell_voxels(level)` into `light_cell_is_solid_in_occupancy_with_step`.
  - Stored `WorldGpu::light_notes` from `LightVolume::notes()` (cleared on `clear_auto_light_pending`, `set_light(None)`, `reset_for_world`, and early empty returns so `LookSpec::data()` / unlit looks emit `0` notes and allocate `0 B`), and appended `world.light_notes` in `Renderer::world_counts()`.

### 2.2 Non-GPU verification results

All non-GPU verification ran via `cargo-s25.ps1` after the final code edit and passed (`xtask/floors.txt` updated to `quick 2338`, `gpu 239` after merging `origin/main`):

| Check | Scope | Result |
|---|---|---|
| Formatting | `cargo fmt --all -- --check` | **Passed** |
| Workspace lints | `cargo clippy --workspace --all-targets -- -D warnings` (compiles `gpu_light.rs`, `gpu_light_shadow.rs`, `gpu_haze.rs` too) | **Passed** (`0` warnings) |
| Web target | `cargo check --target wasm32-unknown-unknown -p cav-app` | **Passed** |
| Lib unit tests | `cargo nextest run -p cav-core -p cav-sim -p cav-render -p cav-engine -p cav-app --lib -E 'not test(gpu_) and not test(slow_)'` | **1378 passed**, `102` skipped |
| Tooling tests | `cargo nextest run -p xtask` | **73 passed**, `0` skipped |

New non-GPU quick tests added (`+8` -> `xtask/floors.txt` `quick 2338`):
- `cav_sim::world::light::tests::t7_flux_conservation_and_any_cover_fails_conservation`
- `cav_sim::world::light::tests::t8_coarse_unloaded_emitters_light_scene_and_transition_within_gate`
- `cav_sim::world::light::tests::cut_off_radius_follows_e_min_for_display_step`
- `cav_sim::world::light::flat_tests::flat_t7_unloaded_coarse_nodes_match_reference_and_any_cover_fails`
- `cav_sim::world::light::flat_tests::flat_t8_opposite_corners_fit_history_and_drop_cap_controls`
- `cav_render::light_volume::tests::outer_shift_clipmap_and_fetch_scale_outer_radius_and_report_clip_badge`
- `cav_render::light_shadow::tests::shadow_windows_sync_honours_raised_outer_shift`
- `cav_render::world::tests::data_look_and_cleared_light_emit_no_light_notes`

### 2.3 GPU verification results (GTX 1660 SUPER)

Executed `cargo nextest run -p cav-render --test gpu_light --test gpu_light_shadow --test gpu_haze -j 1` via `cargo-s25.ps1` after the final code/shader edit: **20/20 passed (`0` failed, `0` skipped, `127.360 s`)**:

- **`gpu_haze` (`4/4` passed):**
  - `gpu_t_haze1a_marched_plus_analytic_core_matches_closed_form_and_volume_only_control_fails` (`1.044s`)
  - `gpu_t_haze1b_pillar_shadow_shaft_visible_in_haze_at_expected_place` (`1.029s`)
  - `gpu_t_haze1c_sixty_fixed_frames_identical_and_per_frame_dither_fails` (`1.378s`)
  - `gpu_t_haze1d_and_1e_data_look_unchanged_zero_bytes_haze_caps_and_ledger` (`2.742s`)
- **`gpu_light` (`8/8` passed, including `+4` new `EL-1`..`EL-4` tests -> `xtask/floors.txt` `gpu 239`):**
  - `gpu_coarse_unloaded_emitters_and_far_clip_rule_with_badge` (`1.078s`)
  - `gpu_scrolling_gives_a_cell_the_same_bytes_whichever_way_it_came` (`6.443s`)
  - `gpu_sixty_frames_at_a_fixed_camera_are_identical` (`2.726s`)
  - `gpu_t7_flux_conserved_through_levels_and_any_cover_fails` (`0.615s`)
  - `gpu_t8_path_independence_matches_and_history_cut_differs` (`0.719s`)
  - `gpu_t8_rigorous_gate_opposite_corners_cap_and_fit_control` (`1.149s`)
  - `gpu_the_fetch_is_its_rust_twin` (`1.218s`)
  - `gpu_the_volume_is_the_cpu_reference_within_two_to_the_minus_ten` (`6.214s`)
- **`gpu_light_shadow` (`8/8` passed):**
  - `every_cell_of_the_capped_scene_costs_alike_and_a_dearer_scene_does_not` (`1.745s`)
  - `gpu_a_cap_never_changes_what_a_cell_holds` (`35.789s`)
  - `gpu_a_one_voxel_wall_does_not_leak` (`1.585s`)
  - `gpu_a_pillars_shadow_is_where_the_geometry_puts_it` (`1.415s`)
  - `gpu_the_capped_scene_stays_under_its_time_cap_with_the_badge_shown` (`5.080s`)
  - `gpu_the_penumbra_rule_holds_and_one_ray_a_lobe_does_not` (`45.725s`)
  - `gpu_the_shadowed_volume_is_the_cpu_twin_and_its_rays_are_counted` (`8.463s`)
  - `the_test_scenes_cost_a_cell_little_and_the_old_crowd_did_not` (`1.201s`)
