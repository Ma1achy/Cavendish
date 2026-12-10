# Changing the atmosphere medium or its lookup tables

**Example to read:** `cav_core::atmosphere` (`crates/cav-core/src/atmosphere.rs`,
`crates/cav-core/src/atmosphere/reference.rs`, `crates/cav-core/src/atmosphere/tests.rs`),
`cav_sim::atmosphere` (`crates/cav-sim/src/atmosphere.rs`), `cav_render::atmosphere`
(`crates/cav-render/src/atmosphere.rs`, `crates/cav-render/src/atmosphere.wgsl`,
`crates/cav-render/tests/gpu_atmosphere.rs`), and `cav_render::aerial`
(`crates/cav-render/src/aerial.rs`, `crates/cav-render/src/aerial.wgsl`,
`crates/cav-render/tests/gpu_aerial.rs`). The daytime sanity fixture is
`crates/cav-core/tests/fixtures/sky/hosek_wilkie_200.csv`, generated offline by
`scripts/hosek_wilkie_fixture.py`. The design is `docs/research/atmosphere.md` §1.2–1.4, §4 and §10;
the records are `docs/slices/S21/TASK-S21-28-report.md` and `docs/slices/S21/TASK-S21-29-report.md`.

**One medium across clear air, haze and fog.** Clear air, haze, mist and weather share one spherical
participating medium (`Atmosphere`, authored as `AtmosphereSpec`): Rayleigh molecules, Mie aerosols
derived from Koschmieder meteorological visibility at 550 nm (`mie_from_visibility_m()`, with the
artist `fog_density` multiplier folded in via `Atmosphere::with_fog_density`), and a stratospheric
ozone tent over a Lambertian ground, sampled across exponentially spaced `1 m … 32 km` froxel depth
slices (`AERIAL_MIN_DISTANCE_M`, `AerialPerspectiveLut::slice_distance_m`). Do not add a separate
distance-blend fog colour beside it.

## The rules

1. **Units and spectral channels.** Lengths and radii are SI metres, scattering and absorption
   coefficients are `m⁻¹` at `(680, 550, 440)` nm (`R, G, B`), and the lookup tables store radiance
   per unit extraterrestrial solar irradiance (`L / E_sun`, `sr⁻¹`). Multiply by `π` for the beauty
   look's unit-whites (`1.0 = E_sun / π`) or by `ASTM_SOLAR_IRRADIANCE_MW_PER_M2_NM` for physical
   spectral radiance (`mW / (m² sr nm)`).
2. **Cancellation-free `f32` shell geometry.** At `R_g = 6.36×10⁶ m`, naive `r² − R_g²` loses 14
   mantissa bits near the ground in `f32`. Write radial differences in altitude-offset form
   `h (2 R_g + h)` in both `crates/cav-core/src/atmosphere.rs` and
   `crates/cav-render/src/atmosphere.wgsl`.
3. **CPU twin and core WebGPU parity.** `AtmosphereLuts::build` is the `f32` twin of
   `AtmosphereGpu::rebuild`. All four `rgba32float` textures (`TOTAL_LUT_BYTES`) are allocated once in
   `AtmosphereGpu::new` through `cav_render::tracked` (`GpuMemoryKind`) and read in WGSL via
   `textureLoad` bilinear blends so optional `float32-filterable` is never required and GPU texels
   stay within `1e-3` of the CPU twin (`gpu_all_four_atmosphere_luts_match_cpu_f32_twin_within_1e_minus_3_and_fault_fails`,
   `gpu_atmosphere_lut_rebuild_cost_and_memory_ledger`).
4. **White-furnace conservation and order-by-order truth.** Any change to multiple scattering or the
   medium profile must conserve energy within 1 % in `white_furnace_radiance()`
   (`a4_white_furnace_conserves_energy_within_one_percent`, keeping the `air → ground → air` upward
   re-scatter term in `f_ms`), stay within `1e-3` of `transmittance_reference_4096()`
   (`a1_transmittance_lut_matches_4096_step_reference_and_m5_properties`), agree within 10 % with the
   40-order spherical solver `BrunetonOrders`
   (`a3_multiple_scattering_factor_matches_bruneton_40_orders_within_ten_percent`), and hold the
   Hosek–Wilkie daytime floor (`a5_noon_and_daytime_sky_within_bruneton_table3_spread_of_hosek_wilkie_fixture`).

## Adding an absorber, aerosol layer or preset

1. Add the validated field or preset (`AtmosphereSpec::hillaire_default`, `AtmosphereSpec::clear_50km`)
   in `crates/cav-sim/src/atmosphere.rs` with `SpecError` path checks in `AtmosphereSpec::to_atmosphere`.
2. Lower it into `Atmosphere` (`crates/cav-core/src/atmosphere.rs`), `AtmosphereUniform`
   (`crates/cav-render/src/atmosphere.rs`) and `crates/cav-render/src/atmosphere.wgsl`, keeping every
   WGSL `for` loop constant-bounded (`crates/cav-render/tests/wgsl_grammar.rs`) and registered in
   `xtask/src/web.rs`.
3. Write the pass criterion and paired failing control before measuring (for example
   `a1_control_flat_slab_air_mass_is_eighty_percent_off_at_two_degrees_and_no_ozone_shifts_gb`), then
   run `cargo test -p cav-core --lib atmosphere`, `cargo test -p cav-sim --lib atmosphere`, and
   `cargo test -p cav-render --lib atmosphere`.
