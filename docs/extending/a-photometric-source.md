# Adding a light whose strength is physical, or changing the exposure

**Example to read:** `cav_core::photometry` (`crates/cav-core/src/photometry.rs`): `Photometry`, `SkyLight`,
`PreExposure::of`, `disc_emission`; the tests that hold it are `photometry/tests.rs` (criteria and controls in
`docs/slices/S21/TASK-S21-27-report.md` §1) and, on the GPU, `crates/cav-render/tests/gpu_exposure.rs`. The
design is `docs/research/atmosphere.md` §2 and §8.

**The unit.** In the beauty look `1.0` is the radiance of a perfect white diffuse surface lit by
`Photometry::unit_white_lux` (default 1×10⁵ lx, the sun at normal incidence). A white lit by `E` lux has radiance
`E/π` cd/m². Write a new light in lux (`from_lux`) or cd/m² (`from_cd_m2`), never in an unlabelled "intensity";
the schema's description says `1.0 ≡ E_sun/π`.

**The light carries the exposure.** The sun, sky, Moon and glow colours are multiplied by `PreExposure::apply`
**on the CPU before they are written to a uniform**, so a night is stored in `rgba16float` with 11 bits and a
day is unchanged (`e_p = 0` for a sun of 30° or more). The pre-exposure is a function of the sky state and the
`Photometry`, never of the pixels (a metered exposure moves the sky when a lamp enters the frame: the control of
test E1/G2).

## Steps

1. **Does it set the level of the light?** A source that is, at some state of the sky, the brightest thing on a
   horizontal surface (a planet, an aurora) adds its illuminance to `SkyLight::illuminance_lux` and its inputs
   to `SkyLight`. Keep the sum continuous: no `if` at a horizon (test E3's control is a hard switch that jumps
   10 stops). Add a state to `e2` to `e5` and a row to the report's criteria before measuring.
2. **Multiply its colour by `PreExposure::apply`** where its uniform is filled. A colour made on the GPU calls
   `expo_pre` (WGSL, `exposure.wgsl`) with the `ExposureUniform`.
3. **Can it exceed the format?** After pre-exposure a sun disc or a lamp can pass 6×10⁴. Hold the framebuffer
   value with `cap_rgb` (WGSL `expo_cap`: hue kept) and give the bloom the uncapped flux
   (`disc_emission`, then `splat_footprint` for the square of texels it is spread over). A capped raster alone
   loses 47 % of a sun at +1 stop (test C2).
4. **The final pass** (`crates/cav-render/src/hdr.rs`, `hdr.wgsl`, `crates/cav-render/tests/gpu_hdr.rs`) and **the
   bloom pyramid** (`crates/cav-render/src/bloom.rs`, `bloom.wgsl`, `crates/cav-render/tests/gpu_bloom.rs`): when
   `HdrPost::bloom_strength` is above zero, `BloomPipelines` downsamples the `1x Rgba16Float` plain linear resolve
   through `4..=7` ceil-halved `Rgba16Float` levels (13-tap Jimenez filter, zero outside the pane, no threshold and no
   Karis suppression) and tent-upsamples with non-negative `BloomPsf` weights (`resolve_psf_weights`, fitted by
   `solve_nnls` and cached by `(psf, pane_height, levels)`, summing to `1.0`), then `hdr.wgsl` reads an
   `ExposureUniform` inside `HdrFinalUniform` (`ExposureUniform::new` refuses an exposure value outside
   `EXPOSURE_EV_RANGE` by name), mixes `mix(scene_rgb, bloom_rgb, k)` in linear light, and calls `expo_final` per MSAA
   sample before the shared `neutral_tone` curve (`crates/cav-render/src/tone.wgsl`).
5. **Night tone** is `NightTone::BlueShift`; it reads the scene luminance through the pre-exposure
   (`scene_luminance_cd_m2`), so a scene is the same at any pre-exposure. The data look never turns it on.
6. **The data look is untouched.** `PreExposure::IDENTITY`, `scale_for_ev(0.0)` and `NightTone::Off` are the
   identity bit for bit (test D1); a data pane never builds an `ExposureUniform`.

## Tests to write

A criterion in the report before the code; a CPU test with a control arm that breaks the property; if a shader
changes, a naga validation (`exposure/tests.rs`), a constants-equal test, and a `gpu_` test whose control arm
fails on any conforming GPU (assert a property of the read-back the broken variant cannot have, not an exact
subnormal value, which cards differ on). Run `cargo test -p cav-core --lib photometry` and
`cargo test -p cav-render`.
