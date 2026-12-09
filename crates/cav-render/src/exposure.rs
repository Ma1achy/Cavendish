//! The photometric exposure on the GPU side: the uniform the final pass reads and the WGSL include
//! that holds the cap, the night tone and the exposure step (TASK-S21-27).
//!
//! The arithmetic is [`cav_core::photometry`]'s; this module is its two hand-offs to a shader. The
//! pre-exposure itself is not here: the CPU multiplies the sun, sky, Moon and glow colours by
//! [`cav_core::photometry::PreExposure::apply`] before they are written to their uniforms, so no
//! light shader changes. What a shader needs is [`EXPOSURE_WGSL`] (appended to the final pass and to
//! any fragment shader that writes a bright emitter: `expo_cap`) and an [`ExposureUniform`].
//!
//! Nothing here is bound by the world's shaders yet: S21-17's final pass and S21-02's lights meet it
//! (`docs/extending/a-photometric-source.md`). The data look never builds one, and a pane that does
//! not use the HDR route does not need it.

use cav_core::photometry::{ExposureError, NightTone, Photometry, PreExposure, scale_for_ev, validate_ev};

/// The WGSL source of the exposure functions (`expo_pre`, `expo_cap`, `expo_night_weight`,
/// `expo_night_tone`, `expo_final`) and the `ExposureUniform` struct. Every name begins `expo_` or
/// `EXPO_` (and the struct is `ExposureUniform`), so it appends to any module.
pub const EXPOSURE_WGSL: &str = include_str!("exposure.wgsl");

/// What the final pass reads: four `f32`, 16 bytes, in the order of the WGSL struct.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ExposureUniform {
    /// The pre-exposure `P = 2^e_p` the lights were multiplied by (1.0 for none).
    pub pre: f32,
    /// The final pass's `2^EV`, from a validated exposure value (1.0 for EV 0).
    pub ev: f32,
    /// The cd/m² of a stored value of 1.0: the unit white's cd/m² over `P`.
    pub cd_per_stored: f32,
    /// 1.0 when the night tone is on, else 0.0.
    pub night: f32,
}

impl ExposureUniform {
    /// No pre-exposure, EV 0, no night tone: what the final pass reads for the day look, and what a
    /// pane that is not exposed reads (every field its identity).
    pub const IDENTITY: Self = Self {
        pre: 1.0,
        ev: 1.0,
        cd_per_stored: (Photometry::DEFAULT.unit_white_lux / std::f64::consts::PI) as f32,
        night: 0.0,
    };

    /// The uniform for a pre-exposure, an exposure value in stops and a night tone.
    ///
    /// # Errors
    /// The named [`ExposureError`] when `ev` is NaN, infinite or outside
    /// [`cav_core::photometry::EXPOSURE_EV_RANGE`].
    pub fn new(
        pre: PreExposure,
        ev: f32,
        photometry: Photometry,
        night: NightTone,
    ) -> Result<Self, ExposureError> {
        let ev = validate_ev(ev)?;
        let p = pre.scale();
        Ok(Self {
            pre: p,
            ev: scale_for_ev(ev),
            cd_per_stored: (photometry.unit_white_cd_m2() / f64::from(p)) as f32,
            night: if night == NightTone::BlueShift { 1.0 } else { 0.0 },
        })
    }
}

#[cfg(test)]
mod tests;
