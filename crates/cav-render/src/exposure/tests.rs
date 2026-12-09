//! The WGSL include and its uniform (criterion W1 and the identity of D1 of
//! `docs/slices/S21/TASK-S21-27-report.md` §1). The arithmetic's own tests are `cav_core::photometry`'s;
//! the gpu tier (`tests/gpu_exposure.rs`) holds the shader to its twin.

use super::*;
use cav_core::photometry::{FRAMEBUFFER_CAP, LUMA, MESOPIC_CD_M2, NIGHT_TINT, SCOTOPIC_CD_M2, SkyLight};

fn validate(source: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map(|_| ())
        .map_err(|e| format!("{e:?}"))
}

/// The numbers of the line `const NAME ... = ...;` in `source`, in order.
fn wgsl_const(source: &str, name: &str) -> Vec<f32> {
    let line = source
        .lines()
        .find(|l| l.trim_start().starts_with(&format!("const {name}:")))
        .unwrap_or_else(|| panic!("no const {name}"));
    let value = line.split_once('=').unwrap().1.trim().trim_end_matches(';');
    let inner = value.strip_prefix("vec3<f32>(").map_or(value, |v| v.trim_end_matches(')'));
    inner.split(',').map(|n| n.trim().parse().unwrap()).collect()
}

/// Whether every constant of the WGSL is the Rust one.
fn constants_agree(source: &str) -> bool {
    wgsl_const(source, "EXPO_CAP") == [FRAMEBUFFER_CAP]
        && wgsl_const(source, "EXPO_SCOTOPIC") == [SCOTOPIC_CD_M2]
        && wgsl_const(source, "EXPO_MESOPIC") == [MESOPIC_CD_M2]
        && wgsl_const(source, "EXPO_TINT") == NIGHT_TINT
        && wgsl_const(source, "EXPO_LUMA") == LUMA
}

/// W1. The module validates alone and with its functions used; its constants are the Rust ones; an
/// edited constant is caught; a module with a type error is refused (so the validation can fail).
#[test]
fn the_exposure_wgsl_validates_and_holds_the_constants() {
    validate(EXPOSURE_WGSL).expect("the include alone");
    let stub = format!(
        "{EXPOSURE_WGSL}\n@group(0) @binding(0) var<uniform> e: ExposureUniform;\n\
         @fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {{\n\
         let c = expo_cap(expo_pre(p.xyz, e));\n\
         return vec4<f32>(expo_final(c, e) + expo_night_tone(c, p.w, e.night) * expo_night_weight(p.w), 1.0);\n}}\n"
    );
    validate(&stub).expect("every function used");
    assert!(constants_agree(EXPOSURE_WGSL));
    // Controls.
    assert!(!constants_agree(&EXPOSURE_WGSL.replace("60000.0", "65000.0")), "an edited cap must be caught");
    assert!(!constants_agree(&EXPOSURE_WGSL.replace("1.34254", "1.35254")), "an edited tint must be caught");
    let broken = format!("{EXPOSURE_WGSL}\nfn bad() -> f32 {{ return vec3<f32>(1.0); }}\n");
    assert!(validate(&broken).is_err(), "the validator must be able to fail");
}

/// W1. The uniform is four `f32`, 16 bytes, in the WGSL struct's order.
#[test]
fn the_uniform_is_sixteen_bytes_in_the_shaders_order() {
    assert_eq!(size_of::<ExposureUniform>(), 16);
    let pre = PreExposure::of(SkyLight::FULL_MOON_NIGHT, Photometry::DEFAULT);
    let u = ExposureUniform::new(pre, 2.0, Photometry::DEFAULT, NightTone::BlueShift).unwrap();
    let words: [f32; 4] = bytemuck::cast(u);
    assert_eq!(
        words,
        [pre.scale(), 4.0, (Photometry::DEFAULT.unit_white_cd_m2() / f64::from(pre.scale())) as f32, 1.0]
    );
    // The field order is the struct's in the WGSL text.
    let at = |name: &str| EXPOSURE_WGSL.find(&format!("    {name}: f32,")).unwrap();
    assert!(at("pre") < at("ev") && at("ev") < at("cd_per_stored") && at("cd_per_stored") < at("night"));
}

/// The uniform refuses what `validate_ev` refuses, and the identity is the identity (D1).
#[test]
fn the_uniform_refuses_a_bad_exposure_and_the_identity_is_one() {
    let (pre, p) = (PreExposure::IDENTITY, Photometry::DEFAULT);
    for ev in [f32::NAN, f32::INFINITY, 1.0e30, -24.5, 24.5] {
        assert!(ExposureUniform::new(pre, ev, p, NightTone::Off).is_err(), "{ev}");
    }
    let id = ExposureUniform::new(pre, 0.0, p, NightTone::Off).unwrap();
    assert_eq!(id, ExposureUniform::IDENTITY);
    assert_eq!(
        (id.pre.to_bits(), id.ev.to_bits(), id.night.to_bits()),
        (1.0f32.to_bits(), 1.0f32.to_bits(), 0)
    );
    // A night of 25 stops of pre-exposure is a valid uniform: the pre-exposure is not the EV.
    let dark = PreExposure::of(SkyLight::MOONLESS_NIGHT, p);
    assert!(dark.ev > 24.0 && ExposureUniform::new(dark, 0.0, p, NightTone::Off).is_ok());
}
