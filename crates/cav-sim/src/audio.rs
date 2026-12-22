//! Scene-serialisable user acoustic emitters ([`SoundEmitterSpec`]) and CC0 recorded-sample
//! manifest specs ([`SampleManifestSpec`], [`SampleEntrySpec`]) with JSON Schema `x-unit` metadata
//! on every numeric field (`TASK-S31-10`, `docs/research/audio.md` §§4.1, 8).
//!
//! Only plain structs and externally tagged enums are used so RON, JSON, MCP, and `cav paths`
//! round-trip cleanly. Validation enforces every schema bound and names the offending field path.

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::spec::{BodySpec, SpecError, finite, limits, positive, short, within};

/// Maximum number of user-placed [`SoundEmitterSpec`] entries in a [`crate::SceneSpec`].
pub const MAX_SCENE_EMITTERS: usize = 256;

/// Maximum acoustic power permitted for one emitter or octave band, watts (`1 MW`).
pub const MAX_EMITTER_POWER_W: f64 = 1.0e6;

/// Maximum frequency permitted for a tonal user emitter, hertz (`20 kHz`).
pub const MAX_EMITTER_FREQUENCY_HZ: f64 = 20_000.0;

/// Maximum engine speed permitted for an engine user emitter, rpm (`30 000 rpm`).
pub const MAX_EMITTER_RPM: f64 = 30_000.0;

/// Maximum vehicle or wind speed permitted for a tyre/wind user emitter, `m/s` (`200 m/s`).
pub const MAX_EMITTER_SPEED_M_S: f64 = 200.0;

/// Maximum wind friction velocity `u_*` permitted for a wind emitter, `m/s` (`100 m/s`).
pub const MAX_EMITTER_U_STAR_M_S: f64 = 100.0;

/// Maximum safe JSON/RON seed value (`2^53`), matching [`crate::ScheduleSpec::seed`].
pub const MAX_EMITTER_SEED: u64 = 9_007_199_254_740_992;

/// Maximum sample index magnitude for [`SoundEmitterKind::Sample`], samples.
pub const MAX_EMITTER_SAMPLE_INDEX: i64 = 1_000_000_000_000;

/// Maximum number of entries permitted in [`SampleManifestSpec`].
pub const MAX_MANIFEST_ENTRIES: usize = 1_024;

/// Maximum sample-table frame count permitted in [`SampleEntrySpec`].
pub const MAX_MANIFEST_FRAME_COUNT: usize = 2_400_000;

/// Maximum device sample rate permitted in [`SampleEntrySpec`], hertz.
pub const MAX_MANIFEST_SAMPLE_RATE_HZ: u32 = 384_000;

/// Maximum ray segments carried by one [`AudioOverlayFrame`].
pub const MAX_AUDIO_OVERLAY_RAYS: usize = 2_048;

/// Maximum reverberation probes carried by one [`AudioOverlayFrame`].
pub const MAX_AUDIO_OVERLAY_PROBES: usize = 4_096;

/// Classification of an acoustic ray segment drawn by `overlay.audio_rays` (`TASK-S31-11`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioRayKind {
    /// Unobstructed direct path from source to listener.
    DirectClear,
    /// Occluded / partially blocked direct path from source to listener.
    DirectOccluded,
    /// Nearest-edge Fresnel diffraction path (`source -> edge` or `edge -> listener`).
    Diffraction,
    /// Specular early-reflection image-source path (`source -> wall` or `wall -> listener`).
    EchoReflection,
    /// Listener-centred 256-ray echo fan hit (`listener -> wall`).
    EchoFanHit,
}

/// Source marker rendered by the acoustic debug overlays (`TASK-S31-11`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioSourceMarker {
    /// World-space source position, metres.
    pub position: [f64; 3],
    /// Whether audibility culling silenced this source.
    pub culled: bool,
    /// Whether the direct path is occluded.
    pub occluded: bool,
    /// Radiated audible acoustic power, watts.
    pub power_watts: f64,
}

/// One ray segment rendered by `overlay.audio_rays` (`TASK-S31-11`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioRayOverlay {
    /// World-space start point, metres.
    pub start: [f64; 3],
    /// World-space end point, metres.
    pub end: [f64; 3],
    /// Acoustic ray classification.
    pub kind: AudioRayKind,
}

/// One reverberation probe rendered by `overlay.audio_probes` (`TASK-S31-11`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioProbeOverlay {
    /// World-space probe centre, metres.
    pub position: [f64; 3],
    /// Probe grid spacing, metres.
    pub cell_size_m: f64,
    /// Mid-band (`500 Hz` / `1 kHz` mean) reverberation decay time `T60`, seconds.
    pub t60_mid_s: f64,
    /// Whether the probe centre lies inside solid matter.
    pub in_solid: bool,
}

/// Plain-data listener, source, ray, and probe diagnostic overlay snapshot passed into
/// `cav-render` (`TASK-S31-11`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudioOverlayFrame {
    /// Whether the listener position/axes are populated.
    pub has_listener: bool,
    /// Listener world-space position, metres.
    pub listener_pos: [f64; 3],
    /// Listener unit forward gaze vector (`+Y` in listener local frame).
    pub listener_forward: [f64; 3],
    /// Listener unit right-ear vector (`+X` in listener local frame).
    pub listener_right: [f64; 3],
    /// Source markers (`<= MAX_SCENE_EMITTERS`).
    pub sources: Vec<AudioSourceMarker>,
    /// Acoustic ray segments (`<= MAX_AUDIO_OVERLAY_RAYS`).
    pub rays: Vec<AudioRayOverlay>,
    /// World-snapped reverberation probes (`<= MAX_AUDIO_OVERLAY_PROBES`).
    pub probes: Vec<AudioProbeOverlay>,
}

/// Where a [`SoundEmitterSpec`] is anchored in the scene (`docs/research/audio.md` §4.1).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum EmitterPlacement {
    /// Fixed at a world-frame coordinate `[x, y, z]` (`x` east, `y` north, `z` up), metres.
    World {
        /// World-frame position `[x, y, z]`, metres.
        #[schemars(extend("x-unit" = "m"))]
        position: [f64; 3],
    },
    /// Attached to the scene body whose `label` equals `body`.
    Body {
        /// Label of the target [`BodySpec`] in `SceneSpec::bodies`.
        #[schemars(length(min = 1, max = 200))]
        body: String,
    },
}

impl Default for EmitterPlacement {
    fn default() -> Self {
        Self::World { position: [0.0, 0.0, 1.0] }
    }
}

/// Angular radiation pattern of a [`SoundEmitterSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum EmitterDirectivity {
    /// Omnidirectional point source.
    #[default]
    Monopole,
    /// Weighted dipole `(1 - weight) + weight * (axis · dir)` (`weight in [0, 1]`).
    Dipole {
        /// Dipole blend weight, dimensionless (`0` monopole .. `1` figure-of-eight).
        #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
        weight: f64,
        /// Forward radiation axis in world/body coordinates (dimensionless).
        #[schemars(extend("x-unit" = "1"))]
        axis: [f64; 3],
    },
    /// Unidirectional cardioid `0.5 * (1 + axis · dir)`.
    Cardioid {
        /// Forward radiation axis in world/body coordinates (dimensionless).
        #[schemars(extend("x-unit" = "1"))]
        axis: [f64; 3],
    },
}

/// Near-boundary pressure law of a [`SoundEmitterSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum EmitterGainLaw {
    /// Free field (`p_rms = sqrt(rho_0 c W / 4 pi r^2)`).
    #[default]
    FreeField,
    /// Rigid ground plane (`+6.0206 dB` pressure doubling).
    GroundPlane,
}

/// ASHRAE fan & vent aerodynamic family for [`SoundEmitterKind::Fan`] (`SA-14`,
/// `docs/research/audio.md` §5.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum FanTypeSpec {
    /// Backward-curved centrifugal fan (`BFI = 3 dB`).
    #[default]
    CentrifugalBackward,
    /// Forward-curved centrifugal fan (`BFI = 2 dB`).
    CentrifugalForward,
    /// Vane-axial duct fan (`BFI = 6 dB`).
    VaneAxial,
    /// Tube-axial duct fan (`BFI = 7 dB`).
    TubeAxial,
    /// Open propeller fan or passive vent grille (`BFI = 5 dB`).
    PropellerVent,
}

/// Physical generator family of a user-placed [`SoundEmitterSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum SoundEmitterKind {
    /// Pure sinusoidal tone at `frequency_hz`.
    Tone {
        /// Tone frequency, hertz (`> 0`, at most `20 000`).
        #[schemars(range(max = 20_000.0), extend("exclusiveMinimum" = 0.0, "x-unit" = "Hz"))]
        frequency_hz: f64,
        /// Initial phase at sample `0`, turns.
        #[serde(default)]
        #[schemars(range(min = -1.0e6, max = 1.0e6), extend("x-unit" = "turn"))]
        phase_turns: f64,
    },
    /// Eight-octave-band shaped broadband noise (`63 Hz … 8 kHz`).
    BandNoise {
        /// Deterministic keyed seed (`0 ..= 2^53`).
        #[serde(default)]
        #[schemars(range(max = 9_007_199_254_740_992u64), extend("x-unit" = "1"))]
        seed: u64,
    },
    /// Vehicle engine harmonic firing-order bank (`f_fire = rpm/60 * cylinders/2` for four-stroke).
    Engine {
        /// Crankshaft speed, revolutions per minute (`0 ..= 30 000`).
        #[schemars(range(min = 0.0, max = 30_000.0), extend("x-unit" = "rpm"))]
        rpm: f64,
        /// Cylinder count (`1 ..= 16`).
        #[schemars(range(min = 1, max = 16), extend("x-unit" = "1"))]
        cylinders: u8,
        /// Four-stroke (`true`) or two-stroke (`false`).
        #[serde(default = "yes")]
        four_stroke: bool,
        /// Normalised engine throttle/torque load (`0 ..= 1`).
        #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
        load: f64,
        /// Whether this powertrain is electric.
        #[serde(default)]
        is_electric: bool,
        /// Initial phase at sample `0`, turns.
        #[serde(default)]
        #[schemars(range(min = -1.0e6, max = 1.0e6), extend("x-unit" = "turn"))]
        phase_turns: f64,
    },
    /// Broadband tyre-rolling and cornering-scrub source (`35 lg v` CNOSSOS / Sandberg–Ejsmont).
    Tyre {
        /// Longitudinal road speed, `m/s` (`0 ..= 200`).
        #[schemars(range(min = 0.0, max = 200.0), extend("x-unit" = "m/s"))]
        speed_m_s: f64,
        /// Lateral / twin-tyre scrub speed `|psi_dot * d|`, `m/s` (`0 ..= 200`).
        #[serde(default)]
        #[schemars(range(min = 0.0, max = 200.0), extend("x-unit" = "m/s"))]
        scrub_speed_m_s: f64,
        /// Active wheel count (`1 ..= 32`).
        #[schemars(range(min = 1, max = 32), extend("x-unit" = "1"))]
        wheel_count: u8,
        /// Road surface macrotexture multiplier (`0.1 ..= 10.0`).
        #[serde(default = "one_f64")]
        #[schemars(range(min = 0.1, max = 10.0), extend("x-unit" = "1"))]
        road_texture: f64,
        /// Deterministic keyed seed (`0 ..= 2^53`).
        #[serde(default)]
        #[schemars(range(max = 9_007_199_254_740_992u64), extend("x-unit" = "1"))]
        seed: u64,
    },
    /// Turbulent boundary-layer wind noise source.
    Wind {
        /// Local mean wind speed `|U|`, `m/s` (`0 ..= 200`).
        #[schemars(range(min = 0.0, max = 200.0), extend("x-unit" = "m/s"))]
        mean_speed_m_s: f64,
        /// Friction velocity `u_*`, `m/s` (`0 ..= 100`).
        #[schemars(range(min = 0.0, max = 100.0), extend("x-unit" = "m/s"))]
        u_star_m_s: f64,
        /// Deterministic keyed seed (`0 ..= 2^53`).
        #[serde(default)]
        #[schemars(range(max = 9_007_199_254_740_992u64), extend("x-unit" = "1"))]
        seed: u64,
    },
    /// Recorded CC0 sample hook naming an entry `id` in a validated [`SampleManifestSpec`].
    Sample {
        /// Identifier of the CC0 sample entry in the manifest.
        #[schemars(length(min = 1, max = 128))]
        id: String,
        /// Audio sample index at which playback starts, samples.
        #[serde(default)]
        #[schemars(range(min = -1_000_000_000_000i64, max = 1_000_000_000_000i64), extend("x-unit" = "1"))]
        start_sample: i64,
        /// Whether playback loops modulo the sample length.
        #[serde(default)]
        looping: bool,
    },
    /// Aeolian vortex-shedding dipole tone from a cylinder, wire, or strut in crossflow
    /// (`f = St * U_perp / d`, `SA-14`).
    Aeolian {
        /// Outer diameter `d`, metres (`1e-4 ..= 100.0`).
        #[schemars(range(min = 1.0e-4, max = 100.0), extend("x-unit" = "m"))]
        diameter_m: f64,
        /// Exposed span length `L`, metres (`0 ..= 10 000`).
        #[schemars(range(min = 0.0, max = 1.0e4), extend("x-unit" = "m"))]
        span_m: f64,
        /// Local resolved flow velocity `[u_x, u_y, u_z]`, `m/s`.
        #[schemars(extend("x-unit" = "m/s"))]
        flow_velocity_m_s: [f64; 3],
        /// Cylinder span axis `[e_x, e_y, e_z]`, dimensionless.
        #[serde(default = "z_axis_f64")]
        #[schemars(extend("x-unit" = "1"))]
        axis: [f64; 3],
        /// Dimensionless Strouhal number `St` (`0.05 ..= 0.50`).
        #[serde(default = "default_strouhal")]
        #[schemars(range(min = 0.05, max = 0.50), extend("x-unit" = "1"))]
        strouhal: f64,
        /// RMS fluctuating lift coefficient `C_{L,rms}` (`0.01 ..= 2.0`).
        #[serde(default = "default_cl_rms")]
        #[schemars(range(min = 0.01, max = 2.0), extend("x-unit" = "1"))]
        lift_rms_coeff: f64,
    },
    /// Broadband foliage / canopy wind-flutter noise (`W ~ rho_0 A_leaf U^3`, `SA-14`).
    Foliage {
        /// Local wind speed `|U|`, `m/s` (`0 ..= 200`).
        #[schemars(range(min = 0.0, max = 200.0), extend("x-unit" = "m/s"))]
        wind_speed_m_s: f64,
        /// Effective foliage / leaf area `A_leaf`, `m^2` (`0 ..= 1e6`).
        #[schemars(range(min = 0.0, max = 1.0e6), extend("x-unit" = "m^2"))]
        leaf_area_m2: f64,
        /// Deterministic keyed seed (`0 ..= 2^53`).
        #[serde(default)]
        #[schemars(range(max = 9_007_199_254_740_992u64), extend("x-unit" = "1"))]
        seed: u64,
    },
    /// Broadband bluff-body wake / surface-dipole noise (`W ~ rho_0 U^6 A / c_0^3`, `SA-14`).
    BluffBody {
        /// Local resolved flow speed `|U|`, `m/s` (`0 ..= 200`).
        #[schemars(range(min = 0.0, max = 200.0), extend("x-unit" = "m/s"))]
        flow_speed_m_s: f64,
        /// Characteristic obstacle width `D`, metres (`1e-3 ..= 100.0`).
        #[schemars(range(min = 1.0e-3, max = 100.0), extend("x-unit" = "m"))]
        characteristic_width_m: f64,
        /// Frontal projected area `A`, `m^2` (`0 ..= 1e5`).
        #[schemars(range(min = 0.0, max = 1.0e5), extend("x-unit" = "m^2"))]
        frontal_area_m2: f64,
        /// Peak wake Strouhal number `St` (`0.05 ..= 0.50`).
        #[serde(default = "default_strouhal")]
        #[schemars(range(min = 0.05, max = 0.50), extend("x-unit" = "1"))]
        strouhal: f64,
        /// Deterministic keyed seed (`0 ..= 2^53`).
        #[serde(default)]
        #[schemars(range(max = 9_007_199_254_740_992u64), extend("x-unit" = "1"))]
        seed: u64,
    },
    /// Fan or vent using ASHRAE specific sound power + BPF harmonic tone (`SA-14`).
    Fan {
        /// ASHRAE fan / vent aerodynamic family.
        #[serde(default)]
        fan_type: FanTypeSpec,
        /// Volumetric air flow rate `Q`, `m^3/s` (`0 ..= 1e5`).
        #[schemars(range(min = 0.0, max = 1.0e5), extend("x-unit" = "m^3/s"))]
        flow_rate_m3_s: f64,
        /// Static / total pressure rise `dP`, `Pa` (`0 ..= 1e6`).
        #[schemars(range(min = 0.0, max = 1.0e6), extend("x-unit" = "Pa"))]
        pressure_rise_pa: f64,
        /// Rotational speed `N`, rpm (`0 ..= 60 000`).
        #[schemars(range(min = 0.0, max = 60_000.0), extend("x-unit" = "rpm"))]
        rpm: f64,
        /// Impeller blade count `B` (`0 ..= 64`).
        #[schemars(range(min = 0, max = 64), extend("x-unit" = "1"))]
        blades: u8,
        /// Whether this is a passive grille/vent rather than a rotating impeller.
        #[serde(default)]
        is_passive_vent: bool,
        /// Calibration offset `Delta K_W`, `dB` (`-60 ..= 60`).
        #[serde(default)]
        #[schemars(range(min = -60.0, max = 60.0), extend("x-unit" = "dB"))]
        specific_power_offset_db: f64,
        /// Deterministic keyed seed (`0 ..= 2^53`).
        #[serde(default)]
        #[schemars(range(max = 9_007_199_254_740_992u64), extend("x-unit" = "1"))]
        seed: u64,
    },
    /// Proudman subgrid isotropic turbulence noise (`P_A = alpha_eps * rho_0 * eps * M_t^5`, `SA-14`).
    Proudman {
        /// RMS turbulent velocity fluctuation `u'`, `m/s` (`0 ..= 200`).
        #[schemars(range(min = 0.0, max = 200.0), extend("x-unit" = "m/s"))]
        turbulent_velocity_m_s: f64,
        /// Integral / subgrid length scale `L`, metres (`1e-5 ..= 1e4`).
        #[schemars(range(min = 1.0e-5, max = 1.0e4), extend("x-unit" = "m"))]
        length_scale_m: f64,
        /// Turbulent fluid volume `V`, `m^3` (`0 ..= 1e12`).
        #[schemars(range(min = 0.0, max = 1.0e12), extend("x-unit" = "m^3"))]
        volume_m3: f64,
        /// Proudman constant `alpha_eps` (`0 ..= 100`, default `0.1`).
        #[serde(default = "default_alpha_epsilon")]
        #[schemars(range(min = 0.0, max = 100.0), extend("x-unit" = "1"))]
        alpha_epsilon: f64,
        /// Deterministic keyed seed (`0 ..= 2^53`).
        #[serde(default)]
        #[schemars(range(max = 9_007_199_254_740_992u64), extend("x-unit" = "1"))]
        seed: u64,
    },
}

const fn z_axis_f64() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

const fn default_strouhal() -> f64 {
    0.20
}

const fn default_cl_rms() -> f64 {
    0.40
}

const fn default_alpha_epsilon() -> f64 {
    0.1
}

const fn yes() -> bool {
    true
}

const fn one_f64() -> f64 {
    1.0
}

const fn is_false(v: &bool) -> bool {
    !*v
}

/// Returns the infrasound octave-band index `0 .. INFRA_BANDS` (`0.125 Hz … 32 Hz`) containing
/// `frequency_hz`, using the geometric band midpoints (`* sqrt(2)`).
#[must_use]
pub fn infra_band_for_hz(frequency_hz: f64) -> usize {
    for (idx, &centre) in cav_core::acoustics::INFRA_BAND_CENTRES_HZ.iter().enumerate() {
        if idx + 1 == cav_core::acoustics::INFRA_BANDS || frequency_hz < centre * std::f64::consts::SQRT_2 {
            return idx;
        }
    }
    cav_core::acoustics::INFRA_BANDS - 1
}

/// User-placed acoustic emitter in a [`crate::SceneSpec`] (`docs/research/audio.md` §§4.1, 4.3, 4.4, 8).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SoundEmitterSpec {
    /// Unique emitter name (`1 ..= 200` characters).
    #[schemars(length(min = 1, max = 200))]
    pub label: String,
    /// Where the emitter is placed (fixed world coordinate or attached to a named body).
    pub placement: EmitterPlacement,
    /// Physical generator parameters.
    pub kind: SoundEmitterKind,
    /// Nominal total or reference radiated acoustic power, watts (`0 ..= 1e6`).
    #[schemars(range(min = 0.0, max = 1.0e6), extend("x-unit" = "W"))]
    pub power_w: f64,
    /// Optional explicit 8-octave-band (`63 Hz … 8 kHz`) power spectrum, watts (`0 ..= 1e6` per band).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "W"))]
    pub band_power_w: Option<[f64; 8]>,
    /// Optional explicit 9-octave-band (`0.125 Hz … 32 Hz`) infrasound power spectrum, watts
    /// (`0 ..= 1e6` per band; drives both the audio source and physical gravity coupling when
    /// `physical_coupling` is true).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "W"))]
    pub infra_power_w: Option<[f64; cav_core::acoustics::INFRA_BANDS]>,
    /// Whether this emitter's infrasound field couples gravitationally into the tower forward
    /// read as a signed `delta_rho = p / c^2` source (`TASK-S31-15`, defaults to `false`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub physical_coupling: bool,
    /// Angular directivity pattern.
    #[serde(default)]
    pub directivity: EmitterDirectivity,
    /// Free-field or rigid ground-plane pressure law.
    #[serde(default)]
    pub gain_law: EmitterGainLaw,
}

impl SoundEmitterSpec {
    /// Effective 9-band (`0.125 Hz … 32 Hz`) infrasound acoustic power in watts (`[f64; 9]`),
    /// sharing [`Self::power_w`] when [`Self::kind`] is a sub-`50 Hz` [`SoundEmitterKind::Tone`]
    /// without explicit [`Self::infra_power_w`] or [`Self::band_power_w`].
    #[must_use]
    pub fn effective_infra_power_w(&self) -> [f64; cav_core::acoustics::INFRA_BANDS] {
        if let Some(infra) = self.infra_power_w {
            return infra;
        }
        let mut bands = [0.0; cav_core::acoustics::INFRA_BANDS];
        if self.band_power_w.is_none()
            && let SoundEmitterKind::Tone { frequency_hz, .. } = self.kind
            && frequency_hz > 0.0
            && frequency_hz <= cav_core::acoustics::PHYSICAL_COUPLING_CUTOFF_HZ
            && self.power_w > 0.0
        {
            bands[infra_band_for_hz(frequency_hz)] = self.power_w;
        }
        bands
    }

    /// Whether acoustic gravitational coupling is both enabled (`physical_coupling == true`) and
    /// carries positive sub-`50 Hz` infrasound power.
    #[must_use]
    pub fn has_active_physical_coupling(&self) -> bool {
        self.physical_coupling && self.effective_infra_power_w().iter().any(|&w| w > 0.0 && w.is_finite())
    }

    /// Constructs the physical [`cav_core::acoustics::MonopoleWave`]s for this emitter anchored at
    /// `position` under `medium` and `norm`, sharing the emitter's power and radiation law.
    #[must_use]
    pub fn physical_monopole_waves(
        &self,
        position: cav_core::Vec3,
        medium: cav_core::acoustics::AcousticMediumState,
        norm: cav_core::acoustics::PressureNorm,
    ) -> Vec<cav_core::acoustics::MonopoleWave> {
        let mut out = Vec::new();
        if !self.physical_coupling {
            return out;
        }
        let infra = self.effective_infra_power_w();
        let ground_plane = self.gain_law == EmitterGainLaw::GroundPlane;
        for (band, &watts) in infra.iter().enumerate() {
            if !(watts > 0.0 && watts.is_finite()) {
                continue;
            }
            let (freq, phase_turns) = match self.kind {
                SoundEmitterKind::Tone { frequency_hz, phase_turns }
                    if frequency_hz > 0.0
                        && frequency_hz <= cav_core::acoustics::PHYSICAL_COUPLING_CUTOFF_HZ
                        && infra_band_for_hz(frequency_hz) == band =>
                {
                    (frequency_hz, phase_turns)
                }
                _ => (cav_core::acoustics::INFRA_BAND_CENTRES_HZ[band], 0.0),
            };
            out.push(cav_core::acoustics::MonopoleWave::new(position, watts, freq).with_options(
                medium,
                norm,
                ground_plane,
                phase_turns,
            ));
        }
        out
    }

    /// Validates this emitter at `path` against its schema ranges and `bodies`.
    ///
    /// # Errors
    /// Returns [`SpecError`] naming the exact offending field path.
    pub fn validate(&self, path: &str, bodies: &[BodySpec]) -> Result<(), SpecError> {
        if self.label.trim().is_empty() {
            return Err(SpecError(format!("{path}.label: must not be empty")));
        }
        short(&format!("{path}.label"), &self.label, limits::LABEL)?;
        match &self.placement {
            EmitterPlacement::World { position } => {
                finite(&format!("{path}.placement.World.position"), position)?;
            }
            EmitterPlacement::Body { body } => {
                if body.trim().is_empty() {
                    return Err(SpecError(format!("{path}.placement.Body.body: must not be empty")));
                }
                if !bodies.iter().any(|b| b.label == *body) {
                    return Err(SpecError(format!(
                        "{path}.placement.Body.body: `{body}` does not name a body in the scene"
                    )));
                }
            }
        }
        within(&format!("{path}.power_w"), self.power_w, (0.0, MAX_EMITTER_POWER_W))?;
        if let Some(bands) = self.band_power_w {
            for (b, &w) in bands.iter().enumerate() {
                within(&format!("{path}.band_power_w[{b}]"), w, (0.0, MAX_EMITTER_POWER_W))?;
            }
        }
        if let Some(infra) = self.infra_power_w {
            for (b, &w) in infra.iter().enumerate() {
                within(&format!("{path}.infra_power_w[{b}]"), w, (0.0, MAX_EMITTER_POWER_W))?;
            }
        }
        match self.directivity {
            EmitterDirectivity::Monopole => {}
            EmitterDirectivity::Dipole { weight, axis } => {
                within(&format!("{path}.directivity.Dipole.weight"), weight, (0.0, 1.0))?;
                finite(&format!("{path}.directivity.Dipole.axis"), &axis)?;
            }
            EmitterDirectivity::Cardioid { axis } => {
                finite(&format!("{path}.directivity.Cardioid.axis"), &axis)?;
            }
        }
        match &self.kind {
            SoundEmitterKind::Tone { frequency_hz, phase_turns } => {
                positive(&format!("{path}.kind.Tone.frequency_hz"), *frequency_hz, MAX_EMITTER_FREQUENCY_HZ)?;
                within(&format!("{path}.kind.Tone.phase_turns"), *phase_turns, (-1.0e6, 1.0e6))?;
            }
            SoundEmitterKind::BandNoise { seed } => {
                if *seed > MAX_EMITTER_SEED {
                    return Err(SpecError(format!(
                        "{path}.kind.BandNoise.seed: {seed} exceeds {MAX_EMITTER_SEED}"
                    )));
                }
            }
            SoundEmitterKind::Engine { rpm, cylinders, load, phase_turns, .. } => {
                within(&format!("{path}.kind.Engine.rpm"), *rpm, (0.0, MAX_EMITTER_RPM))?;
                if *cylinders == 0 || *cylinders > 16 {
                    return Err(SpecError(format!(
                        "{path}.kind.Engine.cylinders: {cylinders} must be between 1 and 16"
                    )));
                }
                within(&format!("{path}.kind.Engine.load"), *load, (0.0, 1.0))?;
                within(&format!("{path}.kind.Engine.phase_turns"), *phase_turns, (-1.0e6, 1.0e6))?;
            }
            SoundEmitterKind::Tyre { speed_m_s, scrub_speed_m_s, wheel_count, road_texture, seed } => {
                within(&format!("{path}.kind.Tyre.speed_m_s"), *speed_m_s, (0.0, MAX_EMITTER_SPEED_M_S))?;
                within(
                    &format!("{path}.kind.Tyre.scrub_speed_m_s"),
                    *scrub_speed_m_s,
                    (0.0, MAX_EMITTER_SPEED_M_S),
                )?;
                if *wheel_count == 0 || *wheel_count > 32 {
                    return Err(SpecError(format!(
                        "{path}.kind.Tyre.wheel_count: {wheel_count} must be between 1 and 32"
                    )));
                }
                within(&format!("{path}.kind.Tyre.road_texture"), *road_texture, (0.1, 10.0))?;
                if *seed > MAX_EMITTER_SEED {
                    return Err(SpecError(format!(
                        "{path}.kind.Tyre.seed: {seed} exceeds {MAX_EMITTER_SEED}"
                    )));
                }
            }
            SoundEmitterKind::Wind { mean_speed_m_s, u_star_m_s, seed } => {
                within(
                    &format!("{path}.kind.Wind.mean_speed_m_s"),
                    *mean_speed_m_s,
                    (0.0, MAX_EMITTER_SPEED_M_S),
                )?;
                within(&format!("{path}.kind.Wind.u_star_m_s"), *u_star_m_s, (0.0, MAX_EMITTER_U_STAR_M_S))?;
                if *seed > MAX_EMITTER_SEED {
                    return Err(SpecError(format!(
                        "{path}.kind.Wind.seed: {seed} exceeds {MAX_EMITTER_SEED}"
                    )));
                }
            }
            SoundEmitterKind::Sample { id, start_sample, .. } => {
                if id.trim().is_empty() || id.len() > 128 {
                    return Err(SpecError(format!("{path}.kind.Sample.id: must be 1..=128 characters")));
                }
                if *start_sample < -MAX_EMITTER_SAMPLE_INDEX || *start_sample > MAX_EMITTER_SAMPLE_INDEX {
                    return Err(SpecError(format!(
                        "{path}.kind.Sample.start_sample: {start_sample} must be within ±{MAX_EMITTER_SAMPLE_INDEX}"
                    )));
                }
            }
            SoundEmitterKind::Aeolian {
                diameter_m,
                span_m,
                flow_velocity_m_s,
                axis,
                strouhal,
                lift_rms_coeff,
            } => {
                within(&format!("{path}.kind.Aeolian.diameter_m"), *diameter_m, (1.0e-4, 100.0))?;
                within(&format!("{path}.kind.Aeolian.span_m"), *span_m, (0.0, 1.0e4))?;
                finite(&format!("{path}.kind.Aeolian.flow_velocity_m_s"), flow_velocity_m_s)?;
                let speed = (flow_velocity_m_s[0] * flow_velocity_m_s[0]
                    + flow_velocity_m_s[1] * flow_velocity_m_s[1]
                    + flow_velocity_m_s[2] * flow_velocity_m_s[2])
                    .sqrt();
                if speed > MAX_EMITTER_SPEED_M_S {
                    return Err(SpecError(format!(
                        "{path}.kind.Aeolian.flow_velocity_m_s: speed {speed} exceeds {MAX_EMITTER_SPEED_M_S}"
                    )));
                }
                finite(&format!("{path}.kind.Aeolian.axis"), axis)?;
                if axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2] <= 1.0e-24 {
                    return Err(SpecError(format!("{path}.kind.Aeolian.axis: must be non-zero")));
                }
                within(&format!("{path}.kind.Aeolian.strouhal"), *strouhal, (0.05, 0.50))?;
                within(&format!("{path}.kind.Aeolian.lift_rms_coeff"), *lift_rms_coeff, (0.01, 2.0))?;
            }
            SoundEmitterKind::Foliage { wind_speed_m_s, leaf_area_m2, seed } => {
                within(
                    &format!("{path}.kind.Foliage.wind_speed_m_s"),
                    *wind_speed_m_s,
                    (0.0, MAX_EMITTER_SPEED_M_S),
                )?;
                within(&format!("{path}.kind.Foliage.leaf_area_m2"), *leaf_area_m2, (0.0, 1.0e6))?;
                if *seed > MAX_EMITTER_SEED {
                    return Err(SpecError(format!(
                        "{path}.kind.Foliage.seed: {seed} exceeds {MAX_EMITTER_SEED}"
                    )));
                }
            }
            SoundEmitterKind::BluffBody {
                flow_speed_m_s,
                characteristic_width_m,
                frontal_area_m2,
                strouhal,
                seed,
            } => {
                within(
                    &format!("{path}.kind.BluffBody.flow_speed_m_s"),
                    *flow_speed_m_s,
                    (0.0, MAX_EMITTER_SPEED_M_S),
                )?;
                within(
                    &format!("{path}.kind.BluffBody.characteristic_width_m"),
                    *characteristic_width_m,
                    (1.0e-3, 100.0),
                )?;
                within(&format!("{path}.kind.BluffBody.frontal_area_m2"), *frontal_area_m2, (0.0, 1.0e5))?;
                within(&format!("{path}.kind.BluffBody.strouhal"), *strouhal, (0.05, 0.50))?;
                if *seed > MAX_EMITTER_SEED {
                    return Err(SpecError(format!(
                        "{path}.kind.BluffBody.seed: {seed} exceeds {MAX_EMITTER_SEED}"
                    )));
                }
            }
            SoundEmitterKind::Fan {
                flow_rate_m3_s,
                pressure_rise_pa,
                rpm,
                blades,
                specific_power_offset_db,
                seed,
                ..
            } => {
                within(&format!("{path}.kind.Fan.flow_rate_m3_s"), *flow_rate_m3_s, (0.0, 1.0e5))?;
                within(&format!("{path}.kind.Fan.pressure_rise_pa"), *pressure_rise_pa, (0.0, 1.0e6))?;
                within(&format!("{path}.kind.Fan.rpm"), *rpm, (0.0, 60_000.0))?;
                if *blades > 64 {
                    return Err(SpecError(format!("{path}.kind.Fan.blades: {blades} must be at most 64")));
                }
                within(
                    &format!("{path}.kind.Fan.specific_power_offset_db"),
                    *specific_power_offset_db,
                    (-60.0, 60.0),
                )?;
                if *seed > MAX_EMITTER_SEED {
                    return Err(SpecError(format!(
                        "{path}.kind.Fan.seed: {seed} exceeds {MAX_EMITTER_SEED}"
                    )));
                }
            }
            SoundEmitterKind::Proudman {
                turbulent_velocity_m_s,
                length_scale_m,
                volume_m3,
                alpha_epsilon,
                seed,
            } => {
                within(
                    &format!("{path}.kind.Proudman.turbulent_velocity_m_s"),
                    *turbulent_velocity_m_s,
                    (0.0, MAX_EMITTER_SPEED_M_S),
                )?;
                within(&format!("{path}.kind.Proudman.length_scale_m"), *length_scale_m, (1.0e-5, 1.0e4))?;
                within(&format!("{path}.kind.Proudman.volume_m3"), *volume_m3, (0.0, 1.0e12))?;
                within(&format!("{path}.kind.Proudman.alpha_epsilon"), *alpha_epsilon, (0.0, 100.0))?;
                if *seed > MAX_EMITTER_SEED {
                    return Err(SpecError(format!(
                        "{path}.kind.Proudman.seed: {seed} exceeds {MAX_EMITTER_SEED}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Validates all `emitters` in a [`crate::SceneSpec`].
///
/// # Errors
/// Returns [`SpecError`] if emitter count exceeds [`MAX_SCENE_EMITTERS`], labels collide, or any
/// emitter fails validation.
pub(crate) fn validate_scene_emitters(
    emitters: &[SoundEmitterSpec],
    bodies: &[BodySpec],
) -> Result<(), SpecError> {
    if emitters.len() > MAX_SCENE_EMITTERS {
        return Err(SpecError(format!(
            "emitters: {} emitters is more than {MAX_SCENE_EMITTERS}",
            emitters.len()
        )));
    }
    let mut seen = BTreeSet::new();
    for (idx, emitter) in emitters.iter().enumerate() {
        let path = format!("emitters[{idx}]");
        emitter.validate(&path, bodies)?;
        if !seen.insert(emitter.label.as_str()) {
            return Err(SpecError(format!("{path}.label: `{}` is used twice", emitter.label)));
        }
    }
    Ok(())
}

/// RON/JSON serialisable CC0 sample manifest entry (`docs/research/audio.md` §8) with `x-unit`
/// metadata on every numeric field.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SampleEntrySpec {
    /// Unique sample identifier (`1..=128` ASCII `[A-Za-z0-9_./-]`).
    #[schemars(length(min = 1, max = 128))]
    pub id: String,
    /// Relative path to the sample asset (no `..` segments or leading `/`).
    #[schemars(length(min = 1, max = 256))]
    pub path: String,
    /// Attribution / provenance string (author, archive URL, or collection note).
    #[schemars(length(min = 1, max = 256))]
    pub source: String,
    /// Per-file licence string (must be `"CC0"` / `"CC0-1.0"`).
    #[schemars(length(min = 1, max = 64))]
    pub licence: String,
    /// Lowercase 64-character SHA-256 hex digest.
    #[schemars(length(min = 64, max = 64))]
    pub sha256: String,
    /// Sample rate, hertz (`1 ..= 384 000`).
    #[schemars(range(min = 1, max = 384_000), extend("x-unit" = "Hz"))]
    pub sample_rate_hz: u32,
    /// Channel count (`1` mono or `2` stereo).
    #[schemars(range(min = 1, max = 2), extend("x-unit" = "1"))]
    pub channels: u16,
    /// Frame count (`1 ..= 2 400 000`).
    #[schemars(range(min = 1, max = 2_400_000), extend("x-unit" = "1"))]
    pub frame_count: usize,
    /// Nominal 8-octave-band (`63 Hz … 8 kHz`) acoustic power spectrum, watts.
    #[schemars(extend("x-unit" = "W"))]
    pub nominal_ear_power_w: [f64; 8],
}

/// RON/JSON serialisable CC0 sample manifest (`docs/research/audio.md` §8).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SampleManifestSpec {
    /// Manifest format version (`1`).
    #[schemars(range(min = 1, max = 1), extend("x-unit" = "1"))]
    pub version: u32,
    /// Sample records (each carrying its own `licence` and `source`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 1024))]
    pub entries: Vec<SampleEntrySpec>,
}

impl SampleManifestSpec {
    /// Empty manifest (`version: 1`, zero entries).
    #[must_use]
    pub const fn empty() -> Self {
        Self { version: 1, entries: Vec::new() }
    }

    /// Parses a manifest from RON text.
    ///
    /// # Errors
    /// Returns a descriptive error string on RON syntax or schema violation.
    pub fn from_ron(text: &str) -> Result<Self, String> {
        let spec: Self = ron::from_str(text).map_err(|e| format!("sample manifest RON error: {e}"))?;
        spec.validate()?;
        Ok(spec)
    }

    /// Serialises this manifest to pretty RON.
    ///
    /// # Errors
    /// Returns an error if RON serialisation fails.
    pub fn to_ron(&self) -> Result<String, String> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default()).map_err(|e| e.to_string())
    }

    /// JSON Schema of [`SampleManifestSpec`].
    #[must_use]
    pub fn schema() -> serde_json::Value {
        serde_json::to_value(schemars::schema_for!(Self)).expect("SampleManifestSpec schema is valid JSON")
    }

    /// Validates version, per-file `CC0` licence, unique `id`s, safe relative paths, 64-hex SHA-256,
    /// and audio bounds.
    ///
    /// # Errors
    /// Returns a descriptive error naming the offending entry/field.
    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1 {
            return Err(format!("version: {} is not supported (expected 1)", self.version));
        }
        if self.entries.len() > MAX_MANIFEST_ENTRIES {
            return Err(format!(
                "entries: {} entries exceeds cap {MAX_MANIFEST_ENTRIES}",
                self.entries.len()
            ));
        }
        let mut seen = BTreeSet::new();
        for (i, e) in self.entries.iter().enumerate() {
            let at = format!("entries[{i}]");
            let id_ok = !e.id.is_empty()
                && e.id.len() <= 128
                && e.id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/'))
                && !e.id.contains("..");
            if !id_ok {
                return Err(format!("{at}.id: `{}` is invalid", e.id));
            }
            if !seen.insert(e.id.as_str()) {
                return Err(format!("{at}.id: duplicate id `{}`", e.id));
            }
            let path_ok = !e.path.is_empty()
                && e.path.len() <= 256
                && !e.path.starts_with('/')
                && !e.path.starts_with('\\')
                && !e.path.contains(':')
                && !e.path.split(['/', '\\']).any(|seg| seg.is_empty() || seg == "." || seg == "..");
            if !path_ok {
                return Err(format!("{at}.path: `{}` is invalid or disallowed", e.path));
            }
            if e.source.trim().is_empty() || e.source.len() > 256 {
                return Err(format!("{at}.source: must be 1..=256 non-blank characters"));
            }
            let lic = e.licence.trim().to_ascii_lowercase();
            if !matches!(lic.as_str(), "cc0" | "cc0-1.0" | "cc0 1.0" | "cc0-1.0 universal") {
                return Err(format!("{at}.licence: `{}` refused (only CC0 / CC0-1.0 permitted)", e.licence));
            }
            if e.sha256.len() != 64 || !e.sha256.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                return Err(format!("{at}.sha256: `{}` must be 64 lowercase hex characters", e.sha256));
            }
            if e.sample_rate_hz == 0 || e.sample_rate_hz > MAX_MANIFEST_SAMPLE_RATE_HZ {
                return Err(format!(
                    "{at}.sample_rate_hz: {} must be in 1..={MAX_MANIFEST_SAMPLE_RATE_HZ}",
                    e.sample_rate_hz
                ));
            }
            if !matches!(e.channels, 1 | 2) {
                return Err(format!("{at}.channels: {} must be 1 or 2", e.channels));
            }
            if e.frame_count == 0 || e.frame_count > MAX_MANIFEST_FRAME_COUNT {
                return Err(format!(
                    "{at}.frame_count: {} must be in 1..={MAX_MANIFEST_FRAME_COUNT}",
                    e.frame_count
                ));
            }
            for (b, &w) in e.nominal_ear_power_w.iter().enumerate() {
                if !(w.is_finite() && (0.0..=MAX_EMITTER_POWER_W).contains(&w)) {
                    return Err(format!(
                        "{at}.nominal_ear_power_w[{b}]: {w} must be finite in 0..={MAX_EMITTER_POWER_W}"
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SceneSpec;

    /// Walks a JSON Schema value recursively and returns every numeric property path missing `"x-unit"`.
    fn find_numeric_props_missing_x_unit(
        val: &serde_json::Value,
        defs: &serde_json::Map<String, serde_json::Value>,
        path: &str,
        inherited_unit: bool,
        out: &mut Vec<String>,
    ) {
        let Some(obj) = val.as_object() else {
            return;
        };
        let has_unit = inherited_unit || obj.get("x-unit").and_then(serde_json::Value::as_str).is_some();
        if let Some(r) = obj.get("$ref").and_then(serde_json::Value::as_str)
            && let Some(name) = r.strip_prefix("#/$defs/")
            && let Some(target) = defs.get(name)
        {
            find_numeric_props_missing_x_unit(target, defs, path, has_unit, out);
            return;
        }
        let is_numeric = obj.get("type").is_some_and(|t| match t {
            serde_json::Value::String(s) => s == "number" || s == "integer",
            serde_json::Value::Array(a) => a.iter().any(|v| v == "number" || v == "integer"),
            _ => false,
        });
        if is_numeric && !has_unit && !path.is_empty() {
            out.push(path.to_owned());
        }
        if let Some(props) = obj.get("properties").and_then(serde_json::Value::as_object) {
            for (k, v) in props {
                let child = if path.is_empty() { k.clone() } else { format!("{path}.{k}") };
                find_numeric_props_missing_x_unit(v, defs, &child, false, out);
            }
        }
        if let Some(items) = obj.get("items") {
            let child = format!("{path}[]");
            find_numeric_props_missing_x_unit(items, defs, &child, has_unit, out);
        }
        for comb in ["oneOf", "anyOf", "allOf"] {
            if let Some(arr) = obj.get(comb).and_then(serde_json::Value::as_array) {
                for (i, item) in arr.iter().enumerate() {
                    let child = format!("{path}.{comb}[{i}]");
                    find_numeric_props_missing_x_unit(item, defs, &child, has_unit, out);
                }
            }
        }
    }

    #[test]
    fn sound_emitter_and_manifest_schemas_have_x_unit_on_every_numeric_field() {
        for (name, root) in [
            ("SoundEmitterSpec", serde_json::to_value(schemars::schema_for!(SoundEmitterSpec)).unwrap()),
            ("SampleManifestSpec", SampleManifestSpec::schema()),
        ] {
            let defs = root.get("$defs").and_then(serde_json::Value::as_object).cloned().unwrap_or_default();
            let mut missing = Vec::new();
            find_numeric_props_missing_x_unit(&root, &defs, "", false, &mut missing);
            assert!(missing.is_empty(), "{name} numeric fields missing x-unit: {missing:#?}");
        }

        // Control arm: stripping `x-unit` from `power_w` is caught by the schema scanner.
        let mut doctored = serde_json::to_value(schemars::schema_for!(SoundEmitterSpec)).unwrap();
        doctored["properties"]["power_w"].as_object_mut().unwrap().remove("x-unit");
        let defs = doctored.get("$defs").and_then(serde_json::Value::as_object).cloned().unwrap_or_default();
        let mut missing = Vec::new();
        find_numeric_props_missing_x_unit(&doctored, &defs, "", false, &mut missing);
        assert_eq!(missing, vec!["power_w".to_owned()]);
    }

    #[test]
    fn sound_emitter_and_sample_manifest_ron_round_trip_and_refuse_invalid() {
        let mut scene = SceneSpec::room();
        scene.bodies.push(crate::BodySpec::point("car", 1200.0, [0.0, 2.0, 0.5]));
        scene.emitters = vec![
            SoundEmitterSpec {
                label: "siren".into(),
                placement: EmitterPlacement::World { position: [1.0, 2.0, 3.0] },
                kind: SoundEmitterKind::Tone { frequency_hz: 660.0, phase_turns: 0.0 },
                power_w: 0.02,
                band_power_w: None,
                infra_power_w: Some([0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0]),
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
            SoundEmitterSpec {
                label: "car-engine".into(),
                placement: EmitterPlacement::Body { body: "car".into() },
                kind: SoundEmitterKind::Engine {
                    rpm: 2200.0,
                    cylinders: 4,
                    four_stroke: true,
                    load: 0.6,
                    is_electric: false,
                    phase_turns: 0.0,
                },
                power_w: 0.08,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Cardioid { axis: [1.0, 0.0, 0.0] },
                gain_law: EmitterGainLaw::GroundPlane,
            },
        ];
        assert_eq!(scene.validate(), Ok(()));
        let ron_text = scene.to_ron();
        assert_eq!(SceneSpec::from_ron(&ron_text).unwrap(), scene);

        // Refuses unknown body, duplicate label, and negative power.
        let mut bad_body = scene.clone();
        bad_body.emitters[1].placement = EmitterPlacement::Body { body: "missing".into() };
        assert!(bad_body.validate().unwrap_err().0.contains("emitters[1].placement.Body.body"));

        let mut dup_label = scene.clone();
        dup_label.emitters[1].label = "siren".into();
        assert!(dup_label.validate().unwrap_err().0.contains("emitters[1].label"));

        let mut neg_power = scene;
        neg_power.emitters[0].power_w = -0.1;
        assert!(neg_power.validate().unwrap_err().0.contains("emitters[0].power_w"));

        // SampleManifestSpec RON round-trip & non-CC0 refusal.
        let manifest = SampleManifestSpec {
            version: 1,
            entries: vec![SampleEntrySpec {
                id: "horn".into(),
                path: "samples/horn.wav".into(),
                source: "Freesound CC0 #99".into(),
                licence: "CC0-1.0".into(),
                sha256: "a".repeat(64),
                sample_rate_hz: 48_000,
                channels: 1,
                frame_count: 16_384,
                nominal_ear_power_w: [0.005; 8],
            }],
        };
        let m_ron = manifest.to_ron().unwrap();
        assert_eq!(SampleManifestSpec::from_ron(&m_ron).unwrap(), manifest);

        let mut bad_lic = manifest;
        bad_lic.entries[0].licence = "Sonniss GDC".into();
        assert!(bad_lic.validate().unwrap_err().contains("entries[0].licence"));
    }

    #[test]
    fn infra_power_w_and_physical_coupling_toggle_validate_and_round_trip() {
        let mut scene = SceneSpec::room();
        scene.emitters = vec![SoundEmitterSpec {
            label: "infra".into(),
            placement: EmitterPlacement::World { position: [0.0, 0.0, 1.0] },
            kind: SoundEmitterKind::Tone { frequency_hz: 1.0, phase_turns: 0.0 },
            power_w: 0.5,
            band_power_w: None,
            infra_power_w: None,
            physical_coupling: true,
            directivity: EmitterDirectivity::Monopole,
            gain_law: EmitterGainLaw::FreeField,
        }];
        assert_eq!(scene.validate(), Ok(()));
        assert!(scene.emitters[0].has_active_physical_coupling());
        assert!((scene.emitters[0].effective_infra_power_w()[3] - 0.5).abs() < 1.0e-15);

        let ron = scene.to_ron();
        assert_eq!(SceneSpec::from_ron(&ron).unwrap(), scene);

        // Refuses negative or out-of-range infra_power_w[b].
        let mut bad_infra = scene;
        bad_infra.emitters[0].infra_power_w = Some([-0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(bad_infra.validate().unwrap_err().0.contains("emitters[0].infra_power_w[0]"));
    }

    #[test]
    fn aeroacoustic_emitters_ron_round_trip_and_validate() {
        let mut scene = SceneSpec::room();
        scene.emitters = vec![
            SoundEmitterSpec {
                label: "wire".into(),
                placement: EmitterPlacement::World { position: [1.0, 0.0, 2.0] },
                kind: SoundEmitterKind::Aeolian {
                    diameter_m: 0.004,
                    span_m: 1.5,
                    flow_velocity_m_s: [8.0, 0.0, 0.0],
                    axis: [0.0, 0.0, 1.0],
                    strouhal: 0.20,
                    lift_rms_coeff: 0.40,
                },
                power_w: 0.0,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
            SoundEmitterSpec {
                label: "foliage".into(),
                placement: EmitterPlacement::World { position: [2.0, 1.0, 3.0] },
                kind: SoundEmitterKind::Foliage { wind_speed_m_s: 7.0, leaf_area_m2: 15.0, seed: 3 },
                power_w: 0.0,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
            SoundEmitterSpec {
                label: "bluff".into(),
                placement: EmitterPlacement::World { position: [-1.0, 2.0, 1.0] },
                kind: SoundEmitterKind::BluffBody {
                    flow_speed_m_s: 12.0,
                    characteristic_width_m: 0.25,
                    frontal_area_m2: 0.5,
                    strouhal: 0.20,
                    seed: 4,
                },
                power_w: 0.0,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
            SoundEmitterSpec {
                label: "duct-fan".into(),
                placement: EmitterPlacement::World { position: [0.0, 3.0, 2.5] },
                kind: SoundEmitterKind::Fan {
                    fan_type: FanTypeSpec::VaneAxial,
                    flow_rate_m3_s: 1.2,
                    pressure_rise_pa: 300.0,
                    rpm: 1_800.0,
                    blades: 7,
                    is_passive_vent: false,
                    specific_power_offset_db: 0.0,
                    seed: 5,
                },
                power_w: 0.0,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
            SoundEmitterSpec {
                label: "turb".into(),
                placement: EmitterPlacement::World { position: [3.0, 2.0, 2.0] },
                kind: SoundEmitterKind::Proudman {
                    turbulent_velocity_m_s: 1.2,
                    length_scale_m: 0.5,
                    volume_m3: 800.0,
                    alpha_epsilon: 0.1,
                    seed: 6,
                },
                power_w: 0.0,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
        ];
        assert_eq!(scene.validate(), Ok(()));
        let ron = scene.to_ron();
        assert_eq!(SceneSpec::from_ron(&ron).unwrap(), scene);

        let mut bad_diam = scene.clone();
        if let SoundEmitterKind::Aeolian { diameter_m, .. } = &mut bad_diam.emitters[0].kind {
            *diameter_m = 0.0;
        }
        assert!(bad_diam.validate().unwrap_err().0.contains("diameter_m"));

        let mut bad_fan = scene;
        if let SoundEmitterKind::Fan { flow_rate_m3_s, .. } = &mut bad_fan.emitters[3].kind {
            *flow_rate_m3_s = -1.0;
        }
        assert!(bad_fan.validate().unwrap_err().0.contains("flow_rate_m3_s"));
    }
}
