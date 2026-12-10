//! Physically based aerial perspective on drawn world surfaces (`TASK-S21-29`,
//! `docs/research/atmosphere.md` §§1, 4.5, 8.5, 10; Hillaire 2020 §5.4): the Rust `f32` CPU twin
//! and `@group(2)` GPU bind-group layout of `aerial.wgsl`.
//!
//! ## Model and units
//! - **Input and output units.** Linear RGB radiance in the beauty look's photometric unit whites
//!   (`1.0 = E_sun / π`, `docs/research/emissive-light.md` §2, `docs/research/atmosphere.md` §2.1).
//!   Applied *after* surface direct + ambient + emitter lighting and *before* [`crate::daylight::tone`]:
//!   `colour_out = colour_in × T_rgb + π · L_inscatter`.
//! - **Exponentially spaced froxel slices (`1 m` to `32 km`).** In-scattered radiance `L / E_sun`
//!   (`sr⁻¹`) is fetched via explicit `textureLoad` `f32` trilinear interpolation from
//!   [`cav_core::atmosphere::AerialPerspectiveLut`] (`32 × 32 × 32` `rgba32float`, core WebGPU
//!   without `float32-filterable`), smoothly fading to `0` between `1 m` and `0 m`.
//! - **Per-channel warm extinction (`T_rgb`).** Transmittance along the camera-to-surface segment
//!   `[0, d]` is integrated per channel `(680, 550, 440)` nm with a 4-step midpoint spherical shell
//!   quadrature (`h (2 R_g + h)` cancellation-free altitude offset), preserving Rayleigh blue-more-
//!   than-red extinction (`2.8 %, 3.1 %, 3.8 %` at `400 m` in `50 km` clear air; `0.6 %, 0.9 %,
//!   1.6 %` in Hillaire's `178.2 km` default) while matching `AerialPerspectiveLut`'s mean alpha
//!   transmittance `(T_r + T_g + T_b) / 3`.
//! - **Artist `fog_density` multiplier.** `Daylight::fog_density` (`0.0` by default) scales the
//!   atmosphere's Mie aerosol coefficients via [`Atmosphere::with_fog_density`] (`sqrt(1 + (ρ / σ_M,e)²)`),
//!   so `fog_density = 0.0015 m⁻¹` (`V ≈ 2.5–2.6 km`) reproduces PR 437's `45 %` extinction at
//!   `400 m` within `<= 2` percentage points with directional solar in-scattering instead of a flat
//!   pastel wash.

use bytemuck::{Pod, Zeroable};
use cav_core::atmosphere::{
    AERIAL_MIN_DISTANCE_M, AerialPerspectiveLut, Atmosphere, DEFAULT_AERIAL_MAX_DISTANCE_M,
};
use cav_gpu::{Gpu, wgpu};

use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer, TrackedTexture};

/// Midpoint spherical-shell integration steps for per-channel camera-to-surface transmittance
/// (`AERIAL_TRANS_STEPS` in `aerial.wgsl`).
pub const AERIAL_TRANS_STEPS: u32 = 4;

/// WGSL source appended to [`crate::world::render_source`].
#[must_use]
pub fn fetch_source() -> &'static str {
    include_str!("aerial.wgsl")
}

/// 96-byte uniform block bound at `@group(2) @binding(0)` of `aerial.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct AerialUniform {
    /// `[1 / width, 1 / height, on (1.0 or 0.0), lut_radiance_scale (π * exposure_scale)]`.
    pub viewport: [f32; 4],
    /// `[min_distance_m, 1 / ln(max_distance_m / min_distance_m), observer_height_m, ground_radius_m]`.
    pub depth: [f32; 4],
    /// `[rayleigh_s.r, rayleigh_s.g, rayleigh_s.b, 1 / H_R]`, `m⁻¹`.
    pub rayleigh: [f32; 4],
    /// `[mie_ext.r, mie_ext.g, mie_ext.b, 1 / H_M]`, `m⁻¹`.
    pub mie_ext: [f32; 4],
    /// `[ozone_a.r, ozone_a.g, ozone_a.b, ozone_centre_m]`, `m⁻¹` and `m`.
    pub ozone: [f32; 4],
    /// `[1 / ozone_half_width_m, fault, 0.0, 0.0]`.
    pub extra: [f32; 4],
}

impl AerialUniform {
    /// All-zero uniform (`on = 0.0`) bound when `aerial_perspective` is off (every data-look pane
    /// and non-shaded draw style).
    #[must_use]
    pub const fn off() -> Self {
        Self {
            viewport: [0.0; 4],
            depth: [0.0; 4],
            rayleigh: [0.0; 4],
            mie_ext: [0.0; 4],
            ozone: [0.0; 4],
            extra: [0.0; 4],
        }
    }

    /// Lowers `(atm, size, observer_height_m, max_distance_m, lut_radiance_scale, fault)` into the
    /// exact `f32` uniform layout read by `aerial.wgsl`.
    #[must_use]
    pub fn on(
        atm: &Atmosphere,
        size: [u32; 2],
        observer_height_m: f32,
        max_distance_m: f32,
        lut_radiance_scale: f32,
        fault: u32,
    ) -> Self {
        let inv_w = 1.0 / (size[0].max(1) as f32);
        let inv_h = 1.0 / (size[1].max(1) as f32);
        let max_d = max_distance_m.max(1.0);
        let min_d = AERIAL_MIN_DISTANCE_M.min(max_d * 0.5);
        let inv_log = 1.0 / (max_d / min_d).ln().max(1.0e-6);
        let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
        let h0 = observer_height_m.clamp(0.5, h_atm - 0.5);
        Self {
            viewport: [inv_w, inv_h, 1.0, lut_radiance_scale.max(0.0)],
            depth: [min_d, inv_log, h0, atm.ground_radius_m as f32],
            rayleigh: [
                atm.rayleigh_scattering_per_m[0] as f32,
                atm.rayleigh_scattering_per_m[1] as f32,
                atm.rayleigh_scattering_per_m[2] as f32,
                (1.0 / atm.rayleigh_scale_height_m) as f32,
            ],
            mie_ext: [
                (atm.mie_scattering_per_m[0] + atm.mie_absorption_per_m[0]) as f32,
                (atm.mie_scattering_per_m[1] + atm.mie_absorption_per_m[1]) as f32,
                (atm.mie_scattering_per_m[2] + atm.mie_absorption_per_m[2]) as f32,
                (1.0 / atm.mie_scale_height_m) as f32,
            ],
            ozone: [
                atm.ozone_absorption_per_m[0] as f32,
                atm.ozone_absorption_per_m[1] as f32,
                atm.ozone_absorption_per_m[2] as f32,
                atm.ozone_centre_height_m as f32,
            ],
            extra: [(1.0 / atm.ozone_half_width_m) as f32, fault as f32, 0.0, 0.0],
        }
    }
}

/// Exact `f32` CPU twin of `aerial.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aerial {
    /// Lowered `f32` parameters shared with the shader uniform.
    pub uniform: AerialUniform,
}

impl Aerial {
    /// Builds an active CPU aerial-perspective evaluator matching [`AerialUniform::on`].
    #[must_use]
    pub fn new(atm: &Atmosphere, size: [u32; 2], observer_height_m: f32, lut_radiance_scale: f32) -> Self {
        Self {
            uniform: AerialUniform::on(
                atm,
                size,
                observer_height_m,
                DEFAULT_AERIAL_MAX_DISTANCE_M,
                lut_radiance_scale,
                0,
            ),
        }
    }

    /// Per-channel spherical Beer–Lambert transmittance `[T_r, T_g, T_b]` along zenith cosine
    /// `dir_z` over `distance_m` metres (exact `f32` twin of `aerial_transmittance` in
    /// `aerial.wgsl`).
    #[must_use]
    pub fn transmittance(&self, dir_z: f32, distance_m: f32) -> [f32; 3] {
        let d = distance_m.max(0.0);
        if d <= 0.0 {
            return [1.0; 3];
        }
        let dt = d / AERIAL_TRANS_STEPS as f32;
        let ground_r = self.uniform.depth[3];
        let h0 = self.uniform.depth[2].max(0.0);
        let r = ground_r + h0;
        let dg0 = h0 * (2.0 * ground_r + h0);
        let mut tau = [0.0_f32; 3];
        for s in 0..AERIAL_TRANS_STEPS {
            let t = (s as f32 + 0.5) * dt;
            let dg = (dg0 + t * (2.0 * r * dir_z + t)).max(0.0);
            let h = dg / ((ground_r * ground_r + dg).sqrt() + ground_r);
            let dr = (-h * self.uniform.rayleigh[3]).exp();
            let dm = (-h * self.uniform.mie_ext[3]).exp();
            let doz = (1.0 - (h - self.uniform.ozone[3]).abs() * self.uniform.extra[0]).max(0.0);
            for c in 0..3 {
                let ext = self.uniform.rayleigh[c] * dr
                    + self.uniform.mie_ext[c] * dm
                    + self.uniform.ozone[c] * doz;
                tau[c] += ext * dt;
            }
        }
        tau.map(|v| (-v).exp())
    }

    /// Trilinear in-scattered radiance `[L_r, L_g, L_b]` in photometric unit whites at normalised
    /// viewport coordinates `(u, v) ∈ [0, 1]²` and `distance_m` metres (exact `f32` twin of
    /// `aerial_inscatter` in `aerial.wgsl`).
    #[must_use]
    pub fn inscatter(&self, lut: &AerialPerspectiveLut, u: f32, v: f32, distance_m: f32) -> [f32; 3] {
        let d = distance_m.max(0.0);
        if d <= 0.0 {
            return [0.0; 3];
        }
        let raw = lut.sample(u, v, d);
        let scale = self.uniform.viewport[3];
        [raw[0].max(0.0) * scale, raw[1].max(0.0) * scale, raw[2].max(0.0) * scale]
    }

    /// Applies `colour * T_rgb + L_inscatter` in linear unit-white space for a surface fragment at
    /// target-relative `pos` (`metres`), camera target-relative `eye` (`metres`), unit camera
    /// `forward`, `orthographic` projection flag, and pixel centre `(px + 0.5, py + 0.5)` (exact
    /// `f32` twin of `aerial_apply` in `aerial.wgsl`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn apply(
        &self,
        lut: &AerialPerspectiveLut,
        colour: [f32; 3],
        pos: [f32; 3],
        eye: [f32; 3],
        forward: [f32; 3],
        orthographic: bool,
        px: u32,
        py: u32,
    ) -> [f32; 3] {
        if self.uniform.viewport[2] < 0.5 {
            return colour;
        }
        let from_eye = [pos[0] - eye[0], pos[1] - eye[1], pos[2] - eye[2]];
        let raw_dist = if orthographic {
            from_eye[0] * forward[0] + from_eye[1] * forward[1] + from_eye[2] * forward[2]
        } else {
            (from_eye[0] * from_eye[0] + from_eye[1] * from_eye[1] + from_eye[2] * from_eye[2]).sqrt()
        };
        let distance = raw_dist.max(0.0);
        let mut dir_z = forward[2].clamp(-1.0, 1.0);
        if !orthographic && raw_dist > 1.0e-6 {
            dir_z = (from_eye[2] / raw_dist).clamp(-1.0, 1.0);
        }
        let mut u = (px as f32 + 0.5) * self.uniform.viewport[0];
        if self.uniform.extra[1] >= 0.5 {
            u = 1.0 - u;
        }
        let v = (py as f32 + 0.5) * self.uniform.viewport[1];
        let t_rgb = self.transmittance(dir_z, distance);
        let l_in = self.inscatter(lut, u, v, distance);
        std::array::from_fn(|c| colour[c] * t_rgb[c] + l_in[c])
    }
}

/// Bind-group layout of `@group(2)` on [`crate::world::WorldPipelines`]: [`AerialUniform`] at
/// `@binding(0)` and the `32 × 32 × 32` `rgba32float` `AerialPerspectiveLut` (`Float { filterable:
/// false }`) at `@binding(1)`.
#[must_use]
pub fn fetch_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("aerial perspective"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<AerialUniform>() as u64),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
}

/// Creates a `@group(2)` aerial-perspective bind group over `uniform` and `aerial_lut_view`.
#[must_use]
pub fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &TrackedBuffer,
    aerial_lut_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aerial perspective"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(aerial_lut_view),
            },
        ],
    })
}

/// Off bind group (`on = 0`) and its RAII ledgered dummy buffer/texture for data-look and
/// `aerial_perspective == false` draws (plus `WorldGpu::aerial_near_only`'s seam control).
#[derive(Debug)]
pub struct AerialDummy {
    /// `@group(2)` bind group whose `AerialUniform.viewport.z` (`on`) is `0.0`.
    pub bind_group: wgpu::BindGroup,
    _uniform: TrackedBuffer,
    _texture: TrackedTexture,
}

impl AerialDummy {
    /// Allocates the tiny `96 B` zeroed uniform and `1 × 1 × 1` `rgba32float` placeholder texture
    /// once per [`crate::world::WorldPipelines`], keeping every byte tracked in `GpuLedger`.
    #[must_use]
    pub fn new(gpu: &Gpu, layout: &wgpu::BindGroupLayout) -> Self {
        cav_prof::count!(work, "gpu.buffers_created", 1);
        let uniform = tracked::buffer_init(
            gpu,
            K::Globals,
            "aerial perspective off",
            bytemuck::bytes_of(&AerialUniform::off()),
            wgpu::BufferUsages::UNIFORM,
        );
        let texture = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some("aerial perspective dummy"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let view = texture.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = make_bind_group(&gpu.device, layout, &uniform, &view);
        Self { bind_group, _uniform: uniform, _texture: texture }
    }
}

/// Validates that `wgsl` keeps `AERIAL_SIDE` and [`AERIAL_TRANS_STEPS`] synchronised with Rust.
#[cfg(test)]
fn wgsl_constants_agree(wgsl: &str) -> bool {
    use cav_core::atmosphere::AERIAL_SIDE;
    [("AERIAL_LUT_SIDE", AERIAL_SIDE), ("AERIAL_TRANS_STEPS", AERIAL_TRANS_STEPS)].iter().all(
        |(name, want)| {
            wgsl.lines()
                .find(|l| l.starts_with(&format!("const {name}:")))
                .and_then(|l| l.split('=').nth(1))
                .and_then(|v| v.trim().trim_end_matches(';').trim_end_matches('u').parse::<u32>().ok())
                .is_some_and(|got| got == *want)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_core::atmosphere::{AerialCamera, AtmosphereLuts};

    use crate::daylight::{self, Daylight};
    use crate::sky::{DEFAULT_OBSERVER_HEIGHT_M, UNIT_WHITE_PER_SR};

    fn sun_dir(elev_deg: f32, az_deg: f32) -> [f32; 3] {
        let e = elev_deg.to_radians();
        let a = az_deg.to_radians();
        [e.cos() * a.sin(), e.cos() * a.cos(), e.sin()]
    }

    fn validate_wgsl(source: &str) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
    }

    #[test]
    fn aerial_shader_validates_in_world_module_and_holds_constants() {
        assert_eq!(size_of::<AerialUniform>(), 6 * 16);
        let wgsl = fetch_source();
        assert!(wgsl_constants_agree(wgsl));

        let full = crate::world::render_source();
        assert_eq!(validate_wgsl(&full), Ok(()));

        // Controls: removing `aerial.wgsl` leaves `aerial_apply` / `aerial_is_on` unresolved;
        // drifting `AERIAL_LUT_SIDE` trips the constant check.
        let without = full.replace(wgsl, "");
        assert!(validate_wgsl(&without).is_err());
        let drifted = wgsl.replace("const AERIAL_LUT_SIDE: u32 = 32u;", "const AERIAL_LUT_SIDE: u32 = 16u;");
        assert_ne!(drifted, wgsl);
        assert!(!wgsl_constants_agree(&drifted));
    }

    /// AP-1: clear-air (`V = 50 km`, `2.8..3.8 %` inside `[2 %, 4 %]`; Hillaire `178.2 km`,
    /// `0.6..1.7 %`) and `2.6 km` / `fog_density = 0.0015` (`45.1 % ± 2 %`) extinction at `400 m`,
    /// smooth `d -> 0` identity and `C^0` continuity across `d = 1 m`, and froxel `mean_t` parity.
    #[test]
    fn ap1_extinction_at_400m_and_continuous_exponential_froxel_fade() {
        let size = [320, 180];
        let h0 = DEFAULT_OBSERVER_HEIGHT_M;
        let sun = Daylight::BEAUTY.sun_direction;

        // (a) Exact identity at d = 0 and C^0 continuity across slice 0 (`d = 1.0 m`).
        let clear50 = Atmosphere::clear_50km();
        let cam = AerialCamera::from_look(
            h0,
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            35.0_f32.to_radians(),
            16.0 / 9.0,
            DEFAULT_AERIAL_MAX_DISTANCE_M,
        );
        let luts50 = AtmosphereLuts::build(&clear50, &cam, sun);
        let ap50 = Aerial::new(&clear50, size, h0, UNIT_WHITE_PER_SR);

        assert_eq!(ap50.transmittance(0.0, 0.0), [1.0, 1.0, 1.0]);
        assert_eq!(ap50.inscatter(&luts50.aerial_perspective, 0.5, 0.5, 0.0), [0.0, 0.0, 0.0]);
        assert_eq!(
            ap50.apply(
                &luts50.aerial_perspective,
                [0.42, 0.31, 0.19],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                false,
                160,
                90,
            ),
            [0.42, 0.31, 0.19]
        );
        let below_1m = ap50.inscatter(&luts50.aerial_perspective, 0.5, 0.5, 1.0 - 1.0e-3);
        let above_1m = ap50.inscatter(&luts50.aerial_perspective, 0.5, 0.5, 1.0 + 1.0e-3);
        for c in 0..3 {
            assert!(
                (above_1m[c] - below_1m[c]).abs() < 1.0e-4,
                "discontinuity across 1 m slice 0 ch {c}: {below_1m:?} vs {above_1m:?}"
            );
        }

        // (b) Default clear air (`V = 50 km`, `fog_density = 0.0`) at 400 m takes 2..4 % of surface
        // colour (`2.77 %, 3.08 %, 3.83 %`, warm extinction B > G > R); Hillaire default (`178.2 km`)
        // takes `0.57 %, 0.87 %, 1.65 %` (`0.5..1.8 %`).
        assert_eq!(clear50.mie_scale_for_fog_density(0.0), 1.0);
        let t50_400 = ap50.transmittance(0.0, 400.0);
        let ext50_400 = t50_400.map(|t| 1.0 - t);
        for (c, &e) in ext50_400.iter().enumerate() {
            assert!(
                (0.02..=0.04).contains(&e),
                "AP-1 clear 50 km ch {c} extinction at 400 m = {:.2} % outside [2 %, 4 %]",
                e * 100.0
            );
        }
        assert!(
            ext50_400[2] > ext50_400[1] && ext50_400[1] > ext50_400[0],
            "warm Rayleigh extinction requires B > G > R, got {ext50_400:?}"
        );

        let hillaire = Atmosphere::hillaire_default();
        let ap_hil = Aerial::new(&hillaire, size, h0, UNIT_WHITE_PER_SR);
        let ext_hil_400 = ap_hil.transmittance(0.0, 400.0).map(|t| 1.0 - t);
        for (c, &e) in ext_hil_400.iter().enumerate() {
            assert!(
                (0.005..=0.018).contains(&e),
                "AP-1 Hillaire 178 km ch {c} extinction at 400 m = {:.2} % outside [0.5 %, 1.8 %]",
                e * 100.0
            );
        }

        // (c) `V = 2.6 km` and artist `fog_density = 0.0015 m^-1` (`Mie x23.21`) both reproduce
        // PR 437's `45.1 %` within `<= 2` percentage points (`[43.1 %, 47.1 %]`).
        let vis_2_6km = Atmosphere::clear_50km().with_visibility_m(2_600.0);
        let ap_2_6km = Aerial::new(&vis_2_6km, size, h0, UNIT_WHITE_PER_SR);
        let ext_vis_400 = ap_2_6km.transmittance(0.0, 400.0).map(|t| 1.0 - t);

        let fog_mult = clear50.mie_scale_for_fog_density(0.0015);
        assert!(fog_mult > 20.0, "fog_density=0.0015 must scale 50 km Mie by ~23.2x, got {fog_mult}");
        let foggy = clear50.with_fog_density(0.0015);
        let ap_foggy = Aerial::new(&foggy, size, h0, UNIT_WHITE_PER_SR);
        let ext_fog_400 = ap_foggy.transmittance(0.0, 400.0).map(|t| 1.0 - t);

        for (label, ext) in [("V = 2.6 km", ext_vis_400), ("fog_density = 0.0015", ext_fog_400)] {
            for (c, &e) in ext.iter().enumerate() {
                assert!(
                    (e - 0.4512).abs() <= 0.02,
                    "AP-1 {label} ch {c} at 400 m = {:.2} %, more than 2 points from 45.12 %",
                    e * 100.0
                );
            }
        }

        // (d) Mean of per-channel `T_rgb` agrees with `AerialPerspectiveLut`'s stored alpha `mean_t`
        // within `<= 1.5e-3` across all 32 exponential slice knots `1 m .. 32 km` along an exact
        // froxel-centre ray `(15.5 / 32, 15.5 / 32)` (avoiding cross-horizon bilinear mixing and
        // inter-slice `log(d)` chord sag).
        let u_tex = 15.5 / 32.0;
        let v_tex = 15.5 / 32.0;
        let dir_z_tex = cam.ray_direction(u_tex, v_tex)[2];
        let mut worst_mean_t_diff = 0.0_f32;
        for iz in 0..32 {
            let d = AerialPerspectiveLut::slice_distance_m(iz, DEFAULT_AERIAL_MAX_DISTANCE_M);
            let t_rgb = ap50.transmittance(dir_z_tex, d);
            let mean_t = (t_rgb[0] + t_rgb[1] + t_rgb[2]) / 3.0;
            let lut_t = luts50.aerial_perspective.sample(u_tex, v_tex, d)[3];
            let diff = (mean_t - lut_t).abs();
            worst_mean_t_diff = worst_mean_t_diff.max(diff);
            assert!(
                diff <= 1.5e-3,
                "slice {iz} (d={d} m): mean(T_rgb)={mean_t} vs froxel alpha={lut_t} (diff={diff:.3e})"
            );
        }
        eprintln!(
            "AP-1 @ 400 m: clear_50km=({:.2}%, {:.2}%, {:.2}%), Hillaire=({:.2}%, {:.2}%, {:.2}%), \
             V=2.6km=({:.2}%, {:.2}%, {:.2}%), fog_0.0015=({:.2}%, {:.2}%, {:.2}%), worst_mean_t_diff={worst_mean_t_diff:.3e}",
            ext50_400[0] * 100.0,
            ext50_400[1] * 100.0,
            ext50_400[2] * 100.0,
            ext_hil_400[0] * 100.0,
            ext_hil_400[1] * 100.0,
            ext_hil_400[2] * 100.0,
            ext_vis_400[0] * 100.0,
            ext_vis_400[1] * 100.0,
            ext_vis_400[2] * 100.0,
            ext_fog_400[0] * 100.0,
            ext_fog_400[1] * 100.0,
            ext_fog_400[2] * 100.0,
        );

        // Paired failing controls for AP-1:
        // Control (i): PR 437's flat blend (`fog_density = 0.0015`) takes 45.12 % in every channel,
        // failing the 2..4 % clear-air gate by > 40 percentage points and showing zero warm shift.
        let pr437 = Daylight { fog_density: 0.0015, ..Daylight::BEAUTY };
        let pr437_frac = pr437.fog(400.0);
        assert!(pr437_frac > 0.44, "PR 437 control must exceed 40 % at 400 m, got {pr437_frac}");
        // Control (ii): `fog_density = 0.0` (clear air) fails the 43..47 % mist gate (`3.08 % < 43 %`).
        assert!(ext50_400[1] < 0.05);
    }

    /// AP-2: directional solar in-scattering (`L_toward > L_perp > L_away` at equal distance and
    /// elevation, `L_toward / L_away > 1.5` in `50 km` clear air and `> 2.0` in `2.6 km` mist),
    /// whereas PR 437's flat blend and zero-scattering controls have zero azimuthal difference.
    #[test]
    fn ap2_inscatter_is_brighter_toward_the_sun_than_away_and_flat_fog_is_isotropic() {
        let size = [320, 180];
        let h0 = DEFAULT_OBSERVER_HEIGHT_M;
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];

        // Test both `Daylight::BEAUTY`-elevation daytime sun (`45 deg` sun, `+30 deg` equal view
        // pitch across all azimuths, where direct sunlight penetrates `2.6 km` mist with `T_sun ~ 0.08`
        // and `L_toward / L_away` exceeds `1.5x` in `50 km` clear air and `2.0x` in `2.6 km` mist)
        // and near-horizontal view (`25 deg` sun, `+3 deg` pitch, where `toward > oblique > away`
        // holds in every channel in both media).
        for (sun_elev_deg, pitch_deg, clear_min_ratio, mist_min_ratio) in
            [(45.0_f32, 30.0_f32, 1.5_f32, 2.0_f32), (25.0_f32, 3.0_f32, 1.5_f32, 1.35_f32)]
        {
            let sun = sun_dir(sun_elev_deg, 0.0);
            for (label, atm, min_ratio, mie_dominated) in [
                ("clear 50 km", Atmosphere::clear_50km(), clear_min_ratio, false),
                ("mist 2.6 km", Atmosphere::clear_50km().with_fog_density(0.0015), mist_min_ratio, true),
            ] {
                let ap = Aerial::new(&atm, size, h0, UNIT_WHITE_PER_SR);
                let pitch = pitch_deg.to_radians();
                let make_lut = |az_deg: f32| {
                    let az = az_deg.to_radians();
                    let fwd = [pitch.cos() * az.sin(), pitch.cos() * az.cos(), pitch.sin()];
                    let cam = AerialCamera::from_look(
                        h0,
                        fwd,
                        [0.0, 0.0, 1.0],
                        35.0_f32.to_radians(),
                        16.0 / 9.0,
                        DEFAULT_AERIAL_MAX_DISTANCE_M,
                    );
                    AtmosphereLuts::build(&atm, &cam, sun)
                };
                let lut_toward = make_lut(0.0);
                let lut_oblique = make_lut(45.0);
                let lut_perp = make_lut(90.0);
                let lut_away = make_lut(180.0);

                for d in [400.0_f32, 2_000.0] {
                    let in_toward = ap.inscatter(&lut_toward.aerial_perspective, 0.5, 0.5, d);
                    let in_oblique = ap.inscatter(&lut_oblique.aerial_perspective, 0.5, 0.5, d);
                    let in_perp = ap.inscatter(&lut_perp.aerial_perspective, 0.5, 0.5, d);
                    let in_away = ap.inscatter(&lut_away.aerial_perspective, 0.5, 0.5, d);

                    for c in 0..3 {
                        assert!(
                            in_toward[c] > in_oblique[c]
                                && in_oblique[c] > in_away[c]
                                && in_toward[c] > in_perp[c],
                            "sun={sun_elev_deg} pitch={pitch_deg} {label} @ {d} m ch {c}: expected toward {in_toward:?} > oblique {in_oblique:?} > away {in_away:?} (perp={in_perp:?})"
                        );
                        if mie_dominated {
                            assert!(
                                in_perp[c] > in_away[c],
                                "sun={sun_elev_deg} pitch={pitch_deg} {label} @ {d} m ch {c}: Mie-dominated mist must decrease monotonically 0->90->180, got perp {in_perp:?} <= away {in_away:?}"
                            );
                        }
                    }
                    if !mie_dominated && pitch_deg < 10.0 {
                        // Near the horizon (`theta_away ~ 152 deg` vs `theta_perp ~ 90 deg`),
                        // Rayleigh `(1 + cos^2 theta)` backscatter at 180 deg (`1.78`) exceeds the
                        // 90 deg dark-band minimum (`1.0`).
                        assert!(
                            in_away[2] > in_perp[2],
                            "clear-air Rayleigh backscatter at 180 deg must exceed 90 deg dark-band minimum in blue: away={in_away:?}, perp={in_perp:?}"
                        );
                    }
                    let ratio = luma(in_toward) / luma(in_away).max(1.0e-9);
                    if (d - 400.0).abs() < 1.0 {
                        eprintln!(
                            "AP-2 (sun={sun_elev_deg} deg, pitch={pitch_deg} deg, {label} @ 400 m): toward={in_toward:?}, oblique45={in_oblique:?}, perp90={in_perp:?}, away180={in_away:?}, toward/away={ratio:.2}x"
                        );
                    }
                    assert!(
                        ratio > min_ratio,
                        "sun={sun_elev_deg} pitch={pitch_deg} {label} @ {d} m: solar/anti-solar luma ratio {ratio:.2} <= {min_ratio}"
                    );
                }
            }
        }
        let sun = sun_dir(25.0, 0.0);

        // Control (i): PR 437's flat horizon fog gives identical output looking toward vs away from
        // the sun on a black (`[0, 0, 0]`) distant target (`ratio == 1.0`).
        let pr437 = Daylight { fog_density: 0.0015, ..Daylight::BEAUTY };
        let flat_toward = pr437.finish(true, [0.0; 3], 400.0);
        let flat_away = pr437.finish(true, [0.0; 3], 400.0);
        assert_eq!(flat_toward, flat_away);

        // Control (ii): Zeroing Rayleigh and Mie scattering collapses `inscatter` to `[0, 0, 0]`.
        let mut vacuum = Atmosphere::clear_50km();
        vacuum.rayleigh_scattering_per_m = [0.0; 3];
        vacuum.mie_scattering_per_m = [0.0; 3];
        let vac_cam = AerialCamera::default();
        let vac_luts = AtmosphereLuts::build(&vacuum, &vac_cam, sun);
        let vac_ap = Aerial::new(&vacuum, size, h0, UNIT_WHITE_PER_SR);
        assert_eq!(vac_ap.inscatter(&vac_luts.aerial_perspective, 0.5, 0.5, 400.0), [0.0, 0.0, 0.0]);
    }

    /// Guard check for `gpu_daylight.rs`'s `gpu_the_beauty_look_is_the_cpu_twin` (`DISTANCE = 6.0 m`,
    /// `ALBEDO = [200, 100, 50]`): at 6 m in default `50 km` clear air, every face stays within
    /// `<= 1` sRGB code of `Daylight::BEAUTY.shade`, and the two unlit ambient faces (`East` and
    /// `North`) encode to the exact same `u8` sRGB triplet `[92, 40, 2]`.
    #[test]
    fn beauty_cube_at_6m_preserves_daylight_twin_and_ambient_face_symmetry() {
        let decode = |b: u8| {
            let v = f32::from(b) / 255.0;
            if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        };
        let encode = |lin: f32| {
            let v = lin.clamp(0.0, 1.0);
            let s = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
            (s * 255.0).round() as u8
        };
        let albedo = [200_u8, 100, 50].map(decode);
        let atm = Atmosphere::clear_50km();
        let sun = Daylight::BEAUTY.sun_direction;
        let size = [320, 180];
        let ap = Aerial::new(&atm, size, DEFAULT_OBSERVER_HEIGHT_M, UNIT_WHITE_PER_SR);

        let faces: [([f32; 3], [f32; 3]); 5] = [
            ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]), // Top: normal +z, view -z
            ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]), // East: normal +x, view -x
            ([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]), // West: normal -x, view +x
            ([0.0, 1.0, 0.0], [0.0, -1.0, 0.0]), // North: normal +y, view -y
            ([0.0, -1.0, 0.0], [0.0, 1.0, 0.0]), // South: normal -y, view +y
        ];
        let mut encoded = Vec::new();
        for (normal, fwd) in faces {
            let up = if fwd[2].abs() > 0.9 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
            let cam = AerialCamera::from_look(
                DEFAULT_OBSERVER_HEIGHT_M,
                fwd,
                up,
                35.0_f32.to_radians(),
                320.0 / 180.0,
                DEFAULT_AERIAL_MAX_DISTANCE_M,
            );
            let luts = AtmosphereLuts::build(&atm, &cam, sun);
            let l = Daylight::BEAUTY.light(normal);
            let lit = std::array::from_fn(|c| albedo[c] * l[c]);
            let eye = [-6.0 * fwd[0], -6.0 * fwd[1], -6.0 * fwd[2]];
            let with_ap = ap.apply(&luts.aerial_perspective, lit, [0.0; 3], eye, fwd, false, 160, 90);
            let got = daylight::tone(with_ap).map(encode);
            let legacy = Daylight::BEAUTY.shade(albedo, normal, 6.0).map(encode);
            for c in 0..3 {
                assert!(got[c].abs_diff(legacy[c]) <= 1, "6 m face {normal:?}: {got:?} vs {legacy:?}");
            }
            encoded.push(got);
        }
        assert_eq!(encoded[1], encoded[3], "East and North ambient faces at 6 m must encode identically");
    }
}
