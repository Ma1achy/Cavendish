# Adding a material, or a body of several

**Example to read:** `scenes/materials.ron` (the library), and the case
`materials.two_material_body_is_the_sum_of_its_parts` in `crates/cav-sim/tests/voxel_bodies.rs`.

A material is a `MaterialSpec` (`crates/cav-sim/src/materials.rs`): a label, a density in kg/m³,
a colour `#rrggbb`, and where it has them its Young's modulus (Pa), Poisson's ratio, thermal
conductivity (W/(m K)), specific heat (J/(kg K)), linear expansion (1/K), structural sway/rod
critical-damping ratio (`damping`, dimensionless `ζ` in `[1e-6, 1]`, `MaterialSpec::sway_damping_ratio`,
TASK-S6-31), and acoustic surface fields (`absorption` across the eight audible octave bands
`EAR_BAND_CENTRES_HZ` from 63 Hz to 8 kHz, diffuse `scattering`, internal structural damping
`loss_factor` and optional flanking ceiling `max_tl` in dB), with where the numbers come from. Only the
density (and `field`) is read by the forward model today; the elastic and sway-damping numbers serve
tree rigs (`TreeRigSpec`, `SwayJointSpec`, S6), rigid dynamics (S7) and single-leaf acoustic
transmission and coincidence (`MaterialSpec::transmission_loss_db`,
`MaterialSpec::coincidence_frequency_hz`, S31), and the thermal ones wait for heat (S13). The world
volume (S4) uses the same kind of material, by index.

**Friction and restitution (S7).** A material may say how its surface rubs and bounces: `friction`
(dimensionless, 0 to 5) and `restitution` (0 dead to 1 elastic). A contact takes them from **the leaf's
material at the contact**, so a body of two materials rubs differently on each face, and a world
volume's cells carry their materials' numbers. A pair's friction is `√(μ_a μ_b)` and its restitution
the larger of the two (`dynamics::pair_friction`, `pair_restitution`); a surface that names none has
μ = 0.5 and e = 0. A body's `contact.friction` / `contact.restitution` and the floor's own
(`floor.friction`, `floor.restitution`) replace the material's for that body or the floor. Both are
written only when set, so the library and every older scene keep their bytes; `scenes/materials.ron`
names none yet (a number there wants a source, as every entry's does), so a library material rubs as
the default until it is given one. They are in the dynamics stage's key for the materials a contact
body is made of, and nowhere else.

## A material for every scene: the library

Add an entry to `scenes/materials.ron`, in the file's units, with a `source` (a handbook and what
the value is typical of: "near 20 °C", "dry", "a range in nature"). The library is compiled in,
so the page has it too. `the_library_is_valid` holds every entry to its ranges and the labels to
being unique; the inspector's material drop-down lists the library in the file's order.

## A material for one scene

A scene's own `materials` list is looked in before the library (`materials::find`), so a scene can
add a material or change a library one for itself:

```ron
materials: [(label: "lead", density: 11000.0, colour: "#5b6572")],
```

## A material that shines: `glow` (TASK-S21-07)

A material may carry `glow: Some((colour: "#ff6a20", radiance: 40.0, mode: Surface))`
(`GlowSpec`). `colour` is a hue (sRGB `#rrggbb`, not black; only its chromaticity is used) and
`radiance` the light leaving a face along its normal, **linear and relative to the look's reference
white** (1 is a perfect white diffuse surface in full sun), above 0 and at most 1e4: hue and
brightness are two numbers, so brightening never shifts the hue (`GlowSpec::linear_rgb` is
`radiance ×` the hue scaled to a luminance of 1). `mode` is `Surface` (exposed faces emit) or
`Volume` (each cell emits in all directions). A NaN, a non-positive or huge radiance or a black
hue is refused by `MaterialSpec::validate` with the path (`materials[2].glow.radiance`).
`lava` in the library is an example.

Where it goes: `world.glow` / `WorldFrame.glow` (`materials::glow_palette`: `[r, g, b, kind]` a
material, **empty when nothing glows**), uploaded by `cav-render` to a buffer of its own beside
the colour palette and bound to no shader yet; the saved-world file keeps it (material mask bit 6,
so a world with none has the bytes it always had). Per cell, a **scale byte** (0 to 255 for 0 to 1
of the material's radiance): in the near mesh's third vertex byte (`greedy_mesh_scaled_into`;
quads merge only on equal material and scale; word 1 of a packed quad, bits 24 to 31) and in a
body's sparse `GlowSidecar` (`Extras::glow`, `Cube::glow`). The **data look never reads any of
it**: its draw cannot see the buffer, and a field's colour map reaches the screen unchanged.
Nothing is lit by it yet; the light is S21-08 onwards (`docs/research/emissive-light.md`).

## A material whose colour varies: `colour_rule` (TASK-S21-05)

A material may carry `colour_rule: Some((jitter: 0.12, blend: Some((to: "rock", height: Some((2.0, 6.0)), faces: Steep))))`
(`ColourRuleSpec`), read by the **beauty look only** (its `voxel_colour` layer; the data look shows
the plain colour, byte for byte, with the rule present or not). Both parts are optional:

- `jitter`, 0 to 1: each cell's colour is scaled, in linear light, by `1 + jitter × (h − ½)` for a
  hash `h` of the cell's place, so the hue is kept; coarser levels get `1 / (1 + level)` of it, so
  distant ground does not sparkle.
- `blend`: towards the colour of `to`, a **label of another material of the same list** (a scene's
  `materials`, or the world's), by `height` (`(from, to)` metres above the origin plane with
  `from < to`, read at the cell's centre; omit it for any height) and `faces` (`All`, `Steep`: the
  faces that do not face up, `Flat`: those that do). It needs a height or a face set. The slope of a
  voxel surface is its face's; a measured slope is in `plan/IDEAS.md`.

Nothing is stored per cell: the shader computes it from the cell's index and its brick's stable
hash (`voxel_colour.wgsl`, twin `voxel_colour.rs`). Where it goes: `World::colour_rules` /
`WorldFrame::colour_rules` (`materials::colour_rules`, **empty when no material has one**), a
uniform bound only in the beauty look, and the saved-world file (material mask bit 7). To add a
field to the rule: the struct and its `validate` in `materials.rs`, its row in `colour_rules`, the
twin and the shader together (`the_shader_still_says_the_twins_arithmetic` fails until the text matches), and a case in
`gpu_voxel_colour.rs`. Voxel bodies are not varied yet.

## A body of a material, and of several

A voxel body's `shape.material` names one; the body then weighs its density times its volume as
voxelised (`n × (h/k)³`, `n` its sample points inside), and its `mass` field is not used (the
inspector shows the mass the material gives; what any body weighs is `BodySpec::mass_in`, which the
bundle's `source_mass` writes). A body with parts has a material of its own: set it first. With no material the body is uniform and weighs
its `mass`, as before S19.

`shape.parts` are laid in order after the shape: `Add` puts matter of the part's material where
the part is, `Paint` turns the matter already there to it, `Erase` takes matter away. A part is a
`Solid` (any shape a body can be, centred on its `at`) or a `Stroke` (balls along a path, as the
Paint tool lays them). The voxeliser is `cav_core::voxel::layers::voxelise_layers`: each sample
point's material by the layers in order; a finest cell more than one material shares keeps the
sum of their masses (`VoxTree::mixed`; the exact-skin note's "moments add"), its leaf's
`material` the one with most points, for colour.

```
set bodies[1].shape.material steel
add bodies[1].shape.parts {"mode":"Add","material":"copper","at":[0.4,0,0],"kind":{"Solid":{"shape":{"Cuboid":{"size":[0.4,0.4,0.4]}}}}}
colour material
```

## What holds it

- `materials.shared_cells_are_within_their_dipole_bound` (validation): a body whose interface lies
  halfway through a layer of cells, against the two closed-form prisms, within the shared cells'
  dipole bound |Δρ|·v·h/8 (S19's review). `source_mass_is_what_each_body_weighs` (bundle): ρ·V.

- `a_shared_cell_keeps_both_masses` and `the_walk_equals_the_raster` (`cav-core`, layers): a
  cell's mass, and the tree against the point-by-point raster, bit for bit.
- `mass_is_kept_to_the_bit_through_material_edits` (`cav-app`, editor): every edit undone gives
  the same bits back.
- The validation case above: a body of two materials reads as the sum of its parts.
- `colour_by_material_uses_each_material_s_colour` (`cav-sim`, voxel view).

## A material that glows (the emitter tree, TASK-S21-08)

A material's `glow` (TASK-S21-07; `docs/research/emissive-light.md` §2) reaches the world's light
through the emitter tree, the octree's sidecar of integer fluxes. Nothing in the tree reads a spec:
it reads an `EmitterField`, and `WorldEmitters` is the field of a world's chunks.

1. Turn the material's glow into an `Emission` with `Emission::from_linear_rgb` (linear RGB, hue and
   brightness already multiplied; it refuses NaN, a negative, or more than 1.5·10⁵ with
   `EmitterError::BadRadiance`), one entry a world material index, `None` for a material that does not
   glow.
2. Give `WorldEmitters::new` the world and that list; `EmitterTree::for_octree` makes the tree over the
   octree's chunks, `EmitterTree::update` follows an edit (pass every changed cell: its six neighbours
   are dirtied for you, because covering a lamp's face changes the face's summary, not the lamp's).
3. A per-cell glow scale (S21-07's byte) is applied before step 1, to the cell's `face_flux`, in an
   `EmittingCell` of your own `EmitterField`.

**Holds it:** `every_node_is_the_sum_of_the_faces_in_its_box`,
`the_tree_is_the_same_bytes_in_any_order_and_on_any_thread_count`,
`flux_is_conserved_through_every_level`, `the_tree_after_100_edits_is_a_fresh_build`,
`covering_a_lamp_across_a_chunk_border_needs_the_neighbours` and
`a_total_beyond_its_range_is_refused_and_a_wrapping_sum_is_not` (`cav-sim`, `world/emitters`);
`the_sum_is_the_same_bytes_in_any_order` and `a_total_beyond_its_range_is_refused_with_its_name`
(`cav-core`, `voxel/emitter`).

## Reading the light of an emitter (the CPU light, TASK-S21-09)

What a glowing material does to the points around it is computed by `LightScene`
(`cav-sim/src/world/light.rs`), the CPU reference the GPU light volume is held to; the maths of one
face and of the cut's gate is in `cav-core/src/voxel/light.rs`.

1. Build the emitter tree as above (`EmitterTree::for_octree`, or `build` over the chunks that
   glow), and an `Occupancy` of the world's solid cells on the same grid (`Brick::of_chunk` or
   `Brick::of_cells` of each chunk; a glowing cell is solid) if the light is to be shadowed.
2. `LightScene::new(&field, &tree, Some(&occupancy), LightParams::new(pitch, origin))`: the
   `field` must be the one the tree was made from (the scene is checked against it in
   `the_scenes_leaves_are_the_trees_summaries`); pass `None` for no shadows.
3. `scene.ambient_cube(point)` (six normals, linear RGB, `Lobe::FACES` order), `scene.irradiance(point,
   normal)` for one, `scene.ambient_cubes(&points, threads)` for many (the same bits on any thread
   count). A point on a surface must be given a little in front of it (rays start at the point).
   `Stats` says how many rays, groups and faces it took and the ε the cap raised it to.
4. To check the cut or the rays against what they stand for, `brute_force(point, normal, shadowed)` is
   every face one by one by the same leaf evaluator, and `normal_incidence(point)` is the scale the
   cut's error is measured against.

**Holds it** (`cav-sim`, `world/light`): `the_cut_is_within_the_gate_of_every_face`,
`two_equal_lamps_at_opposite_corners_stay_within_the_gate_and_the_fit_rule_does_not`,
`a_group_at_the_points_own_height_needs_the_plane_rule`,
`a_cap_raises_epsilon_and_the_bound_holds_at_the_epsilon_it_reports`,
`a_closed_rooms_walls_sum_to_the_lamps_flux`, `colours_add_in_the_implementation`,
`a_pillars_shadow_is_where_the_geometry_puts_it`, `a_one_voxel_wall_does_not_leak`,
`adaptive_rays_hold_the_penumbra_and_one_ray_a_group_does_not`,
`the_light_is_the_same_bits_on_any_thread_count`; (`cav-core`, `voxel/light`):
`the_leaf_rule_is_within_one_per_cent_of_the_normal_incidence_irradiance`,
`one_point_per_face_fails_at_three_sides_and_one_point_at_the_centre_at_six`,
`a_closed_rooms_walls_sum_to_the_cubes_flux`, `a_volume_cell_is_isotropic_and_six_lambert_lobes_are_not`,
`the_portable_arctangent_matches_the_platforms`, `the_gate_is_the_notes_formula`.

## Lighting the world with it (the light volume, TASK-S21-10)

The GPU light is a clipmap the world's shaders sample; a material's glow reaches it with no change of yours
beyond the glow itself.

1. `LightScene::flatten()` (`cav-sim/src/world/light/flat.rs`) turns the emitter tree into the words the shader
   reads; `LightVolume::set_scene` uploads them and `LightVolume::update(gpu, encoder, eye, budget, solid)` plans the cells that
   entered the box (a call a frame, budgeted) and `fill` records the compute pass.
2. `set_fetch` gives the world's shaders where the target is and which box each level holds; `WorldGpu::set_light`
   (`LightVolume::fetch_group`) is group 1 of the world's pipelines. With no light the dummy group has `on = 0`.
3. A new colour channel, lobe or leaf rule goes in **three** places that must agree: `light/flat.rs` (the twin), the
   f64 reference `cav-sim/src/world/light.rs` and `light_volume.wgsl`.

**Holds it:** `flat_tests.rs` (`the_twin_is_within_two_to_the_minus_ten_of_the_reference`, wrong-cosine control),
`light_volume/tests.rs` (scrolling, unsnapped and dither controls, 60 fixed frames, seam step, shaders valid in
naga) and, on a GPU, `cav-render/tests/gpu_light.rs`.

## Shadows in the light volume (TASK-S21-11)

The volume is shadowed once it is given the world's solid voxels; a material needs nothing for it.

1. `LightVolume::set_shadows(Some(source))`, `source(lo, hi)` listing the solid voxels in the half-open voxel box
   `lo..hi` (a sparse world's occupancy: it costs what it holds). `None` switches the shadows off (the light passes
   through everything). The windows follow the clipmap by themselves; an edit that changes the world needs
   `set_shadows` again until the incremental relight (S21-13).
2. `set_ray_cap(Some(rays))` caps the shadow rays of a frame's fill; call `LightVolume::submitted()` after each
   submit (it asks for the counts) and show `LightVolume::notes()` as badges. A cap only delays cells.
3. A change to the march or the rule goes in **three** places that must agree: `light/shadow.rs` (`BlockGrid::cast`),
   `light/flat.rs` (`cut`, `add_leaf`, `nth_face`) and `light_volume.wgsl` (`shadow_ray`, `nth_face`, `cut`).

**Holds it:** `shadow_tests.rs` (the march is the shared ray query at every ray, tie control), `flat_shadow_tests.rs`
(the twin is the reference, pillar, wall, penumbra with one-ray controls), `light_shadow_tests.rs` (the cap and its badge,
the window follows the world) and, on a GPU, `cav-render/tests/gpu_light_shadow.rs` (set `CAV_LIGHT_PICTURES=<dir>`
for pictures of the volume lit and unlit).

## A material that muffles and reflects sound (TASK-S31-01)

Every entry in `scenes/materials.ron` carries optional acoustic fields (`docs/research/audio.md` §2.2):

- `absorption`: eight energy absorption coefficients in `[0, 1]` at `EAR_BAND_CENTRES_HZ`
  (`63, 125, 250, 500, 1 000, 2 000, 4 000, 8 000 Hz`), because surface porosity and roughness make
  measured absorption 50 to 330 times larger than the half-space impedance mismatch alone;
- `scattering`: fraction of reflected energy scattered non-specularly, in `[0, 1]`;
- `loss_factor`: internal structural damping `η` in `[1e-9, 1]` (`MIN_LOSS_FACTOR` to
  `MAX_LOSS_FACTOR`), setting the coincidence dip and `9 dB/octave` rise in Sharp's
  transmission-loss model above `f_c / 2` and modal impact decay;
- `max_tl`: optional flanking ceiling in dB (`[1e-6, 200]`, `MIN_MAX_TL_DB` to `MAX_TL_LIMIT_DB`),
  defaulting to `DEFAULT_MAX_TL_DB` (`60 dB`) so thick walls respect real-building flanking and an
  opened doorway still raises the level by at least `30 dB`.

Single-leaf plate physics lives in `crates/cav-core/src/acoustics.rs` (`ElasticSlab`,
`limp_mass_law_tl_db()`, `AcousticMaterialError`, portable `+ - * / sqrt` and `cav_core::portable`
only), called from `MaterialSpec::coincidence_frequency_hz`, `MaterialSpec::bending_stiffness_nm`,
`MaterialSpec::transmission_loss_db` and `MaterialSpec::band_transmission_loss_db`, and wrapped for
DSP band gains by `AcousticMaterial` in `crates/cav-audio/src/material.rs`. A material without
`young` (`water`, `dry soil`, `lava`) or without `poisson` (`oak` across the grain) is refused with
`AcousticMaterialError::MissingYoungModulus` or `AcousticMaterialError::MissingPoissonRatio` rather
than guessed; `brick` in `scenes/materials.ron` has its `young` (`15 GPa`) and `poisson` (`0.15`)
filled from `CH` Table 5.1. None of the acoustic fields enters `WorldKeys` or the gravity read.

**Holds it** (`crates/cav-sim/tests/acoustic_materials.rs` and `crates/cav-audio/src/tests.rs`):
`sa3_band_level_below_half_coincidence_matches_mass_law_and_impedance_control_fails`,
`sa3_coincidence_frequency_and_sharp_damping_dip_hold_and_controls_fail`,
`sa3_flanking_cap_and_open_door_contrast_hold_and_uncapped_or_low_cap_controls_fail`,
`missing_elastic_constants_and_bad_acoustic_specs_are_refused_by_name`,
`library_entries_surface_absorption_schema_and_gravity_invariance_hold`, and
`sa3_acoustic_material_transmission_gains_and_controls_hold`.

## Per-part tree materials and `damping` (TASK-S6-31)

Living broadleaf tree rigs (`crates/cav-sim/src/rig/tree.rs`, `docs/research/sway.md` §§2.1, 9) look
up per-part density `ρ`, longitudinal Young's modulus `E` (`young`) and first-mode whole-structure sway
critical-damping ratio `ζ` (`damping`, read through `MaterialSpec::sway_damping_ratio` and preserved in
`SavedWorld` `.cavw` extras) in a scene's `materials` list first and `scenes/materials.ron` second
(`"green oak"`, `"oak bark"`, `"oak branch"` and porous `"oak foliage"`, alongside dry `"oak"`). Unlike
`loss_factor` (`η`, intrinsic internal material bending loss for S31 acoustics), `damping` is the modal
sway critical-damping ratio `ζ` including aerodynamic crown drag and root-plate dissipation (falling back
to `0.5 * loss_factor` only when `damping` is absent). Near-field crown clusters within
`DEFAULT_NEAR_RADIUS_M` derive a scene-local graded foliage material carrying a zero-mean
radial-plus-vertical `DensityFieldSpec::Polynomial`, whereas far-field clusters fold into their parent
branch-tip bone's mass, centre of mass, rotational inertia and drag area.

**Holds it** (`crates/cav-sim/tests/tree_rig.rs`):
`trg1_allometric_mass_split_across_explicit_graded_and_folded_foliage_and_library_control`,
`trg2_materials_ron_per_part_properties_and_oak_f1_against_published_and_beam_values`,
`trg3a_turned_graded_foliage_read_and_wind_controls`,
`trg3b_near_vs_folded_far_field_at_35m_and_drop_control`,
`trg3b_near_vs_folded_far_field_at_60m`,
`trg3c_pose_scrub_and_thread_bit_identity`,
`trg4_max_bones_refusal_in_words_and_parameter_validation`, and
`trg5_portable_source_scan_schema_units_deny_unknown_fields_and_serde_round_trips`.
