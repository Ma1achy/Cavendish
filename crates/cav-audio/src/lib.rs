//! Deterministic spatial-audio core: physical sound sources, ISO 9613-1 atmospheric medium, `R1`
//! direct-sound propagation (retarded-time Doppler, Woodworth-ITD + head-shadow shelf),
//! control-tick clock, fractional delay lines, click-free parameter ramps, complementary one-pole
//! and 8th-order Butterworth shelf banks, the fixed 128-sample callback ring and the bit-exact
//! offline/live renderer (`docs/research/audio.md` §§2.1, 2.6, 3.4, 4.1, 6.1, 9.1).
//!
//! Conventions throughout this crate:
//! - SI units: positions in metres in the world's right-handed frame (`x` east, `y` north, `z` up),
//!   speeds in `m/s`, acoustic power in watts (`W`), acoustic pressure in pascals (`Pa`, RMS unless
//!   stated), frequencies in hertz (`Hz`), times in seconds (`s`) or integer audio sample indices
//!   at [`SAMPLE_RATE_HZ`] (`48 000 Hz`).
//! - **Bit-exact arithmetic rule** (`docs/research/audio.md` §6.1 rule 5): every sample-rate and
//!   control-rate calculation on the audio path uses only `+`, `-`, `*`, `/` and `sqrt` of `f64`,
//!   integer operations, [`cav_core::trig`] (angles in turns), [`cav_core::portable`] and
//!   [`cav_core::cadence::keyed`]. Neither `mul_add` nor any platform `libm` transcendental (`sin`,
//!   `cos`, `asin`, `atan2`, `exp`, `ln`, `log10`, `powf`) appears in non-test source, so native
//!   and WebAssembly builds produce identical bits.
//!
//! ## What this crate is for
//! Turning plain per-tick world snapshots (`TickSnapshot`: listener pose, per-source parameters,
//! sample-stamped events and interpolated motion poses) and physical [`SoundSource`] definitions
//! into a deterministic stereo audio stream:
//! - [`air`]: [`AirMedium`], temperature-dependent sound speed and ISO 9613-1:1993 pure-tone and
//!   octave-band atmospheric absorption (`SA-1`);
//! - [`panning`]: portable bit-exact [`portable_asin`], listener camera frame basis, Woodworth
//!   interaural time difference (`a = 0.1024 m`) and [`HeadShadowShelf`] calibrated against the MIT
//!   KEMAR compact horizontal ILD dataset;
//! - [`direct`]: `R1` [`DirectModel`] solving exact retarded emission time
//!   `t_e + |p_s(t_e) - p_l(t)| / c = t`, `1 / r` distance attenuation, directivity and sub-tick
//!   Doppler + Woodworth-ITD Hermite knots (`SA-1`, `SA-6`, `SA-8`);
//! - [`hrtf`]: compact `48 000 Hz` `.cavhrtf` (`CAVH` v1) loader ([`HrtfSet`]), open licence
//!   enforcement (`SADIE II` Apache-2.0 default, `MIT Media Lab KEMAR` fallback; `CIPIC`, `HUTUBS`
//!   and `SteamAudio` refused), Kistler & Wightman time-aligned minimum-phase HRIR interpolation
//!   and direct time-domain [`HrirConvolver`] (`SA-5`, `SA-6`, `SA-7`);
//! - [`ambisonics`]: real spherical-harmonic (ACN/N3D, `+ - * / sqrt` polynomial basis)
//!   ridge-regularised [`AmbisonicDecoder`] and block-rate diffuse [`AmbisonicBus`] (`Order 1..3`,
//!   `SA-5b`);
//! - [`material`]: validated [`AcousticMaterial`] descriptors, single-leaf mass-law and Sharp
//!   coincidence-damped transmission loss, critical frequency and flanking caps (`SA-3`);
//! - [`clock`]: the `1 024`-sample [`ControlTick`] (`21.333 ms` at `48 kHz`) on its own sample
//!   clock, decoupled from the engine's `Time` and `0.05 s` solver step, with keyframe [`PoseTrack`]
//!   interpolation between engine steps;
//! - [`source`]: [`SoundSource`] with an 8-band audible power spectrum (`63 Hz … 8 kHz`, watts)
//!   and a 9-band infrasound power spectrum (`0.125 Hz … 32 Hz`, watts), free-field and
//!   ground-plane RMS pressure laws, directivity and pure sample-indexed generators;
//! - [`source_tree`]: world-snapped acoustic [`SourceTree`] with integer fixed-point octree
//!   summaries (`POWER_ONE = 2^40`, `CELL_POS_UNITS = 4 096`, `u128`/`i128`/`U256`), rigorous
//!   `10°` + second-order cut (`SA-12`), and fixed-point integer audibility culling;
//! - [`ramp`]: raised-cosine parameter [`Ramp`]s of at least `30 ms` (`1 440` samples at `48 kHz`,
//!   `SA-6` `<= -60 dB` spectral splatter);
//! - [`delay`]: circular-buffer fractional [`DelayLine`]s with 4-point cubic Lagrange and 16-tap
//!   Kaiser-windowed sinc interpolation (`SA-8`);
//! - [`reverb`]: world-snapped `ProbeField` (`4 096 × 24`, fixed-point `u64` histograms,
//!   trilinear mix) and 8-line Jot/Walsh–Hadamard [`FdnReverb`] (`SA-2`, `SA-9`, `SA-10`);
//! - [`echo`]: deterministic `256`-ray Fibonacci sphere fan, first-hit distance histogram and
//!   planar reflector clustering, image-source delay taps (`2d / c`, `(1 - alpha)^(1/2) / (2d)`),
//!   per-tap HRIR, and flagged `R4` diffracted early-reflection paths (`SA-11`);
//!   [`OnePoleBands`] filter banks and calibrated 8th-order Butterworth [`OctaveShelfBank`]s;
//! - [`ring`]: the fixed `128`-sample internal block and [`BlockRing`] callback adapter with exact
//!   integer software latency [`SOFTWARE_LATENCY_SAMPLES`] (`128` samples, `SA-7`);
//! - [`sonification`]: optional non-physical reading audification by time compression `s`
//!   ([`Audifier`]), discrete event earcons ([`EarconSynth`], [`EarconKind`]), and dedicated
//!   isolated [`SonificationBus`] with explicit `"sonification"` badge (`SA-19`);
//! - [`render`]: [`AudioRenderer`], multi-threaded per-voice rendering summed in deterministic
//!   [`SourceId`] order, in-memory IEEE-754 `f64` and 24-bit RIFF/WAVE encoders, late-tick logging
//!   and the [`verify_byte_identity`] harness (`SA-7`).
//!
//! ## What it may depend on
//! Only `cav-core` (`cav-validate` in `[dev-dependencies]` only). It must never depend on an audio
//! device or file I/O crate (`cpal`, `std::fs`), on `cav-engine`, or on any GPU or window crate
//! (`wgpu`, `egui`, `winit`, `eframe`): `cav-app` owns the live output device and web AudioWorklet
//! glue, and `cav` owns command-line WAV file writing, handing plain per-tick data into this crate.

#![warn(missing_docs)]

pub mod aero;
pub mod air;
pub mod ambisonics;
pub mod bands;
pub mod builders;
pub mod clock;
pub mod delay;
pub mod direct;
pub mod echo;
pub mod hrtf;
pub mod manifest;
pub mod material;
pub mod medium;
pub mod occlusion;
pub mod panning;
pub mod quality;
pub mod ramp;
pub mod render;
pub mod reverb;
pub mod ring;
pub mod sonification;
pub mod source;
pub mod source_tree;
pub mod wire;

#[cfg(not(target_arch = "wasm32"))]
#[path = "parallel/native.rs"]
pub(crate) mod parallel;
#[cfg(target_arch = "wasm32")]
#[path = "parallel/web.rs"]
pub(crate) mod parallel;

use std::fmt;

pub use aero::{
    ASHRAE_IP_TO_SI_OFFSET_DB, AeolianControl, AeolianSpec, AeroFlowControl, BluffBodyFlowSpec,
    DEFAULT_AEOLIAN_CL_RMS, DEFAULT_AEOLIAN_CORRELATION_DIAMETERS, DEFAULT_AEOLIAN_STROUHAL,
    DEFAULT_BLUFF_BODY_COEFF, DEFAULT_FOLIAGE_EFFICIENCY, DEFAULT_PROUDMAN_ALPHA_EPSILON,
    DEFAULT_SMAGORINSKY_CS, FanControl, FanNoiseSpec, FanType, FoliageWindSpec, ProudmanControl,
    ProudmanSpec, proudman_closed_form_power_density_w_m3,
};
pub use air::{
    AirMedium, DEFAULT_AIR_TEMPERATURE_C, DEFAULT_RELATIVE_HUMIDITY_PCT, MAX_AIR_PRESSURE_KPA,
    MAX_AIR_TEMPERATURE_C, MIN_AIR_PRESSURE_KPA, MIN_AIR_TEMPERATURE_C, REFERENCE_DISTANCE_M,
    STANDARD_PRESSURE_KPA, sound_speed_from_temperature_c,
};
pub use ambisonics::{
    AmbisonicBus, AmbisonicDecoder, AmbisonicOrder, DEFAULT_SH_RIDGE_LAMBDA, MAX_AMBISONIC_CHANNELS,
    MAX_AMBISONIC_ORDER, default_ambisonic_decoders, sh_basis_n3d, sn3d_to_n3d_factor,
};
pub use bands::{BandFilterKind, EarBands, FourBands, OctaveShelfBank, OnePole, OnePoleBands};
pub use builders::{
    ClothFlutterSpec, ContactImpactSpec, DEFAULT_CLOTH_REF_POWER_W, DEFAULT_TYRE_REF_POWER_W,
    DEFAULT_TYRE_REF_SPEED_M_S, DEFAULT_TYRE_SPEED_EXPONENT, DEFAULT_WATER_REF_POWER_W,
    DEFAULT_WIND_REF_POWER_W, FootstepSpec, FootstepSurface, FootstepTransientSpec, IMPACT_WINDOW_SAMPLES,
    MAX_TRANSIENT_VOICES, TransientMixer, VehicleEngineSpec, VehicleTyreSpec, WaterLapSpec, WindNoiseSpec,
    synthesise_footstep_transient,
};
pub use clock::{ControlTick, PoseKeyframe, PoseTrack, SampleClock};
pub use delay::{DelayKind, DelayLine};
pub use direct::{
    DirectConfig, DirectModel, DistanceGainLaw, RetardedSolution, solve_retarded_time,
    solve_retarded_time_from_poses,
};
pub use echo::{
    DEFAULT_ECHO_HIST_BIN_M, DEFAULT_ECHO_MAX_DIST_M, DEFAULT_ECHO_TAPS, ECHO_FAN_RAYS, EchoFanConfig,
    EchoFanResult, EchoTapCandidate, MAX_ECHO_FAN_RAYS, MAX_ECHO_HIST_BINS, MAX_ECHO_TAPS,
    MAX_REFLECTOR_CANDIDATES, ReflectorPlane, fibonacci_sphere_direction, trace_echo_fan,
    trace_echo_taps_for_source,
};
pub use hrtf::{
    CAVHRTF_HEADER_BYTES, CAVHRTF_MAGIC, CAVHRTF_VERSION, DEFAULT_HRTF_BYTES, DEFAULT_HRTF_CITATION,
    DEFAULT_HRTF_LICENCE_TEXT, FLAG_SYMMETRIC_MIRROR, HrirConvolver, HrirPair, HrtfDirectionEntry,
    HrtfInterpolation, HrtfLicence, HrtfSet, HrtfStorage, MAX_HRIR_ABS_TAP, MAX_HRIR_TAPS,
    MAX_HRTF_DIRECTIONS, MAX_HRTF_FILE_BYTES, MAX_HRTF_META_BYTES, MIN_HRIR_TAPS, default_hrtf_set,
    encode_cavhrtf_bytes, estimate_hrir_pair_ild_db, estimate_hrir_pair_itd_us, listener_local_direction,
    spherical_direction,
};
pub use manifest::{
    CC0_CANONICAL_LICENCE, MAX_SAMPLE_ID_LEN, MAX_SAMPLE_MANIFEST_ENTRIES, MAX_SAMPLE_PATH_LEN,
    MAX_SAMPLE_SOURCE_LEN, SampleLicence, SampleManifest, SampleManifestEntry, SampleManifestError,
    SampleRegistry,
};
pub use material::{
    AIR_IMPEDANCE_RAYL, AcousticMaterial, AcousticMaterialError, DEFAULT_ABSORPTION, DEFAULT_LOSS_FACTOR,
    DEFAULT_MAX_TL_DB, DEFAULT_SCATTERING, ElasticSlab, MAX_TL_LIMIT_DB, db_to_amplitude_gain,
    db_to_power_gain, limp_mass_law_tl_db,
};
pub use medium::{
    AcousticMediumField, AnalyticMediumProfile, CurvedEigenray, CurvedRayConfig, CurvedRayControl,
    CurvedRayState, CurvedRayStopReason, CurvedRayTrace, DEFAULT_CLIPMAP_CELL_SIZE_M,
    DEFAULT_CURVED_GRADIENT_THRESHOLD_S, DEFAULT_CURVED_STEP_M, DEFAULT_MIN_CURVED_DISTANCE_M,
    EigenrayOutcome, MAX_CLIPMAP_AXIS_CELLS, MAX_CLIPMAP_CELLS, MAX_CURVED_RAY_STEPS, MediumClipmap,
    MediumClipmapConfig, MediumCouplingConfig, MediumSample, PackedMediumClipmapF16, closed_form_linear_arc,
    f16_bits_to_f32, f32_to_f16_bits, solve_curved_eigenray, solve_curved_eigenray_outcome,
    sound_speed_and_derivative_from_temperature_c, theoretical_shadow_zone_distance_m, trace_curved_ray,
    trace_curved_ray_to_plane, trace_shadow_zone_distance_m,
};
pub use occlusion::{
    AcousticWorld, BodyOccluder, DEFAULT_OCCLUSION_RING_RADIUS_M, DiffractionPath, MAX_COARSE_NORMAL_BRICKS,
    MAX_CORNER_ASTAR_EXPANSIONS, MAX_CORNER_GRAPH_NODES, MAX_DYNAMIC_BODY_OCCLUDERS, MAX_EDGE_SPAN_CELLS,
    MAX_FACE_WALK_CELLS, MAX_SLAB_MARCH_CELLS, MAX_WORLD_MATERIALS, OCCLUSION_RAYS, OcclusionResult,
    OcclusionStats, QualityRung, band_fresnel_diffraction_gains, fresnel_diffraction_f,
    fresnel_knife_edge_gain, fresnel_knife_edge_loss_db, fresnel_number, fresnel_parameter,
    fresnel_parameter_sqrt_n_control, trace_occlusion_and_diffraction,
};
pub use panning::{
    AudioOutputMode, CENTRE_EAR_GAIN, HEAD_SHADOW_HIGH_CUTOFF_HZ, HEAD_SHADOW_LOW_CUTOFF_HZ, HeadShadowShelf,
    KEMAR_ILD_AZIMUTHS_DEG, KEMAR_ILD_DB, KEMAR_ILD_FREQS_HZ, KEMAR_ITD_AZIMUTHS_DEG, KEMAR_ITD_US,
    SpatialMode, WOODWORTH_HEAD_RADIUS_M, head_shadow_ear_gains, head_shadow_ild_db,
    head_shadow_itd_bias_seconds, lateral_coordinate, listener_basis, listener_pose_from_camera_basis,
    portable_asin, woodworth_itd_seconds,
};
pub use quality::{
    AUDIO_CONTROL_TICK_PERIOD_MS, AUDIO_QUANTUM_BUDGET_MS, AudioCapEval, AudioCapReason, AudioCaps,
    AudioDebugProbe, AudioDebugRay, AudioDebugRayKind, AudioDebugSnapshot, AudioDebugSource,
    AudioObservation, AudioQuality, AudioRungBudget, MAX_AUDIO_OVERLAY_PROBES, MAX_AUDIO_OVERLAY_RAYS,
    evaluate_audio_budget,
};
pub use ramp::Ramp;
pub use render::{
    AudioEvent, AudioRenderer, BinauralParams, BinauralSpatialiser, ByteIdentityReport, DiffractionParams,
    EchoTapParams, LateTickEvent, MAX_LATE_TICK_EVENTS, RenderConfig, RenderedAudio, SourceParams,
    TickSnapshot, verify_byte_identity, verify_byte_identity_with_hrtf,
};
pub use reverb::{
    BounceLaw, DEFAULT_PROBE_SPACING_M, FDN_AMBISONIC_DIRECTIONS, FDN_DELAY_SAMPLES, FDN_LINES, FdnConfig,
    FdnReverb, MAX_FDN_DELAY_SAMPLES, MAX_PROBE_BOUNCES, MAX_PROBE_GRID_PROBES, MAX_PROBE_HIST_BINS,
    MAX_PROBE_RAYS, MAX_PROBE_T60_S, PROBE_DT_BIN_S, PROBE_FIXED_SCALE, PROBE_HIST_BINS, PROBE_MAX_BOUNCES,
    PROBE_MAX_TIME_S, PROBE_RAYS, ProbeData, ProbeField, ProbeFieldConfig, ProbeTraceConfig, ReverbParams,
    RoomDecayReport, fdn_ambisonic_direction, probe_cell_seed, schroeder_t20_x3, solve_renewal_t60_s,
    trace_probe, trace_room_decay, trace_surface_reflection_bundle,
};
pub use ring::{BlockRing, StereoFrame};
pub use sonification::{
    AudificationConfig, AudificationInterpolation, Audifier, DEFAULT_AUDIFICATION_COMPRESSION,
    DEFAULT_READING_SAMPLE_RATE_HZ, EarconEnvelopeMode, EarconEvent, EarconKind, EarconSynth,
    MAX_AUDIFICATION_COMPRESSION, MAX_AUDIFICATION_READINGS, MAX_EARCON_EVENTS, MIN_EARCON_ATTACK_MS,
    MIN_EARCON_RELEASE_MS, SonificationBus, SonificationControl, SonificationSettings,
    UNIFORM_TONE_CONTROL_HZ, equal_power_pan_gains, render_sonification_with_chunk_sizes,
    stereo_frames_fnv1a,
};
pub use source::{
    AcousticMediumState, BAND_NOISE_TABLE_LEN, Directivity, EAR_BAND_CENTRES_HZ, EAR_BAND_MAX_HZ,
    EAR_BAND_MIN_HZ, EAR_BANDS, GainLaw, Generator, GradientComponent, GradientLaw, INFRA_BAND_CENTRES_HZ,
    INFRA_BANDS, MonopoleGradient, MonopoleWave, PHYSICAL_COUPLING_CUTOFF_HZ, PowerNormControl, PressureNorm,
    SoundSource, SoundSpeedLaw, SourceAttachment, SourceId, TonePartial, measure_octave_band_powers,
};
pub use source_tree::{
    AudibilityConfig, AudibilityItemInput, AudibilityReport, BandCutResult, CELL_POS_BITS, CELL_POS_UNITS,
    CHUNK_POS_UNITS, DEFAULT_ABS_THRESHOLD_DB_SPL, DEFAULT_CUT_EPSILON, DEFAULT_CUT_MAX_ANGULAR_DEG,
    DEFAULT_CUT_MAX_NODES, DEFAULT_MASKING_SHIFT_BITS, FloatAveragedSummaryControl, MAX_BAND_POWER_WATTS,
    MAX_CUT_NODES, MAX_MASKING_SHIFT_BITS, MAX_SOURCE_TREE_CHUNKS, MAX_SOURCE_TREE_KEY,
    MAX_SOURCE_TREE_LEVEL, MAX_SOURCE_TREE_NODES, MAX_SOURCE_TREE_SOURCES, POWER_ONE, POWER_UNIT_BITS,
    SourceCutConfig, SourceCutItem, SourceCutResult, SourceCutRule, SourceEntry, SourceLeaf, SourceNodeKey,
    SourceSummary, SourceTree, SourceTreeError, chunk_of_pos_units, corner_pos_units, cull_audibility,
    fit_audio_gate_passes, intensity_to_db_spl, power_to_fixed_flux, rigorous_audio_gate_passes,
    unshadowed_intensity,
};
pub use wire::{
    AUDIO_STATUS_BYTES, AUDIO_WIRE_MAGIC, AUDIO_WIRE_VERSION, AudioWireMessage, AudioWireStatus,
    MAX_WIRE_BYTES, MAX_WIRE_EVENTS, MAX_WIRE_PARTIALS, WorkletAudioEngine, decode_message, decode_status,
    encode_message, encode_status, is_web_supported_rung, worklet_render_config,
};

/// Default engine audio sample rate, hertz (`48 000 Hz`).
pub const SAMPLE_RATE_HZ: u32 = 48_000;

/// Default engine audio sample rate as `f64`, hertz (`48 000.0 Hz`).
pub const SAMPLE_RATE: f64 = 48_000.0;

/// Fixed internal DSP block length, frames (`128` samples = `2.667 ms` at `48 kHz`, matching the
/// Web Audio `AudioWorklet` render quantum; `docs/research/audio.md` §3.4, §6.1).
pub const BLOCK_LEN: usize = 128;

/// Fixed software latency introduced by the [`BlockRing`] callback bridge, frames (`128` samples):
/// a unit impulse at input sample `n` with zero propagation delay appears at output sample
/// `n + SOFTWARE_LATENCY_SAMPLES` for every host callback size (`SA-7`).
pub const SOFTWARE_LATENCY_SAMPLES: usize = BLOCK_LEN;

/// Fixed control-plane update period on the audio sample clock, samples (`1 024` samples =
/// `21.333 ms` at `48 kHz`, i.e. `8` internal [`BLOCK_LEN`] blocks; `docs/research/audio.md` §9.1).
pub const CONTROL_TICK_SAMPLES: u64 = 1_024;

/// Number of [`BLOCK_LEN`] DSP blocks per [`CONTROL_TICK_SAMPLES`] control tick (`8`).
pub const BLOCKS_PER_TICK: usize = (CONTROL_TICK_SAMPLES as usize) / BLOCK_LEN;

/// Minimum click-free parameter ramp duration at [`SAMPLE_RATE_HZ`], samples (`30 ms` = `1 440`
/// samples; `docs/research/audio.md` §2.8, `SA-6`).
pub const MIN_RAMP_SAMPLES: usize = 1_440;

/// Default parameter ramp duration at [`SAMPLE_RATE_HZ`], samples (`50 ms` = `2 400` samples).
pub const DEFAULT_RAMP_SAMPLES: usize = 2_400;

/// Standard dry-air mass density at `20 °C` and `101.325 kPa`, `kg/m³`
/// (`docs/research/audio/audio_coupling.py`).
pub const AIR_DENSITY_KG_M3: f64 = 1.204;

/// Standard dry-air speed of sound at `20 °C`, `m/s` (`docs/research/audio/audio_signal.py`).
pub const SOUND_SPEED_M_S: f64 = 343.2;

/// Near-field distance clamp for point-source `1 / r` pressure evaluation, metres (`0.25 m`;
/// `docs/research/audio.md` §2.1).
pub const MIN_DISTANCE_M: f64 = 0.25;

/// Maximum simultaneous sound sources accepted by an [`AudioRenderer`] (`docs/slices/S2.md` §3.1).
pub const MAX_SOURCES: usize = 256;

/// Maximum delay-line capacity per voice, samples (`96 000` samples = `2.0 s` at `48 kHz`, over
/// `680 m` of propagation path; `docs/slices/S2.md` §3.1).
pub const MAX_DELAY_SAMPLES: usize = 96_000;

/// Maximum offline render length in one call, stereo frames (`14 400 000` frames = `5 min` at
/// `48 kHz`; `docs/slices/S2.md` §3.1).
pub const MAX_OFFLINE_FRAMES: usize = 14_400_000;

/// Maximum length of an in-memory [`Generator::Sample`] table, samples (`2 400 000` samples =
/// `50 s` at `48 kHz`; `docs/slices/S2.md` §3.1).
pub const MAX_SAMPLE_TABLE_LEN: usize = 2_400_000;

/// Errors returned when validating a [`SoundSource`], [`Ramp`], [`DelayLine`] or render request
/// against its physical and memory bounds before allocating.
#[derive(Clone, Debug, PartialEq)]
pub enum AudioError {
    /// A sample rate of zero was supplied.
    InvalidSampleRate {
        /// The rejected sample rate, hertz.
        sample_rate_hz: u32,
    },
    /// A parameter ramp shorter than `30 ms` was requested on the production path (`SA-6`).
    RampTooShort {
        /// Requested ramp length, samples.
        requested_samples: usize,
        /// Minimum permitted ramp length at the active sample rate, samples.
        min_samples: usize,
    },
    /// More than [`MAX_SOURCES`] sources were supplied.
    TooManySources {
        /// Supplied source count.
        count: usize,
        /// Hard cap ([`MAX_SOURCES`]).
        max: usize,
    },
    /// A delay line longer than [`MAX_DELAY_SAMPLES`] was requested.
    DelayTooLong {
        /// Requested maximum delay, samples.
        requested_samples: usize,
        /// Hard cap ([`MAX_DELAY_SAMPLES`]).
        max_samples: usize,
    },
    /// An offline render longer than [`MAX_OFFLINE_FRAMES`] was requested.
    TooManyFrames {
        /// Requested frame count.
        requested_frames: usize,
        /// Hard cap ([`MAX_OFFLINE_FRAMES`]).
        max_frames: usize,
    },
    /// A [`Generator::Sample`] waveform exceeded [`MAX_SAMPLE_TABLE_LEN`].
    SampleTableTooLong {
        /// Supplied sample count.
        len: usize,
        /// Hard cap ([`MAX_SAMPLE_TABLE_LEN`]).
        max_len: usize,
    },
    /// A band power in watts was negative or non-finite.
    InvalidBandPower {
        /// Band index within the audible or infrasound array.
        band: usize,
        /// Rejected value, watts.
        watts: f64,
    },
    /// A callback size sequence contained zero or was empty.
    InvalidCallbackSizes,
    /// An [`AirMedium`] or [`DirectConfig`] physical parameter was non-finite or out of domain.
    InvalidAirMedium {
        /// Parameter name (`"temperature_c"`, `"relative_humidity_pct"`, `"pressure_kpa"`, etc.).
        field: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// An HRTF dataset carried a flagged, non-open, or unverified licence tag (`CIPIC`, `HUTUBS`,
    /// `SteamAudio` default HRTF, or `Unverified`; `docs/research/audio.md` §8).
    FlaggedHrtfLicence {
        /// Rejected licence tag name.
        tag: String,
    },
    /// A `.cavhrtf` dataset or ambisonic configuration violated structural, sample-rate, or
    /// numerical bounds.
    InvalidHrtfDataset {
        /// Diagnostic description of the fault.
        reason: &'static str,
    },
    /// A sonification configuration, reading series, or earcon parameter was non-finite or out of
    /// bounds (`TASK-S31-12`).
    InvalidSonification {
        /// Parameter name.
        field: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// More than [`MAX_EARCON_EVENTS`] discrete earcons were queued simultaneously (`TASK-S31-12`).
    TooManyEarconEvents {
        /// Requested queue size.
        count: usize,
        /// Hard cap ([`MAX_EARCON_EVENTS`]).
        max: usize,
    },
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSampleRate { sample_rate_hz } => {
                write!(f, "sample rate must be positive, got {sample_rate_hz} Hz")
            }
            Self::RampTooShort { requested_samples, min_samples } => write!(
                f,
                "parameter ramp of {requested_samples} samples is below the 30 ms click-free minimum \
                 ({min_samples} samples)"
            ),
            Self::TooManySources { count, max } => {
                write!(f, "scene has {count} sound sources, exceeding the cap of {max}")
            }
            Self::DelayTooLong { requested_samples, max_samples } => write!(
                f,
                "delay line of {requested_samples} samples exceeds the cap of {max_samples} samples"
            ),
            Self::TooManyFrames { requested_frames, max_frames } => write!(
                f,
                "offline render of {requested_frames} frames exceeds the cap of {max_frames} frames"
            ),
            Self::SampleTableTooLong { len, max_len } => {
                write!(f, "sample generator of {len} samples exceeds the cap of {max_len} samples")
            }
            Self::InvalidBandPower { band, watts } => {
                write!(f, "band {band} acoustic power must be finite and non-negative, got {watts} W")
            }
            Self::InvalidCallbackSizes => {
                write!(f, "callback size list must be non-empty and every size at least 1 frame")
            }
            Self::InvalidAirMedium { field, value } => {
                write!(f, "air/direct parameter `{field}` is out of physical domain: {value}")
            }
            Self::FlaggedHrtfLicence { tag } => write!(
                f,
                "HRTF dataset licence `{tag}` is flagged or unverified; allowed open datasets are \
                 SADIE II (Apache-2.0) and MIT Media Lab KEMAR (citation)"
            ),
            Self::InvalidHrtfDataset { reason } => {
                write!(f, "invalid HRTF or ambisonic dataset: {reason}")
            }
            Self::InvalidSonification { field, value } => {
                write!(f, "sonification parameter `{field}` is invalid or out of domain: {value}")
            }
            Self::TooManyEarconEvents { count, max } => {
                write!(f, "queued {count} earcon events, exceeding the cap of {max}")
            }
        }
    }
}

impl std::error::Error for AudioError {}

/// Minimum click-free ramp length (`30 ms`, rounded up) at `sample_rate_hz`, in samples.
#[must_use]
pub const fn min_ramp_samples_for_rate(sample_rate_hz: u32) -> usize {
    (30 * (sample_rate_hz as u64)).div_ceil(1_000) as usize
}

/// Exact floor of a finite `f64` within `i64` range using only integer cast and comparison.
#[inline]
pub(crate) fn portable_floor_i64(x: f64) -> i64 {
    let mut i = x as i64;
    if (i as f64) > x {
        i -= 1;
    }
    i
}

/// Nearest integer of a finite `f64` (ties to even, matching NumPy's `np.rint` and IEEE-754
/// round-to-nearest-even) using only `+`, `-` and integer parity.
#[inline]
pub(crate) fn portable_rint_i64(x: f64) -> i64 {
    let lo = portable_floor_i64(x);
    let frac = x - (lo as f64);
    if frac < 0.5 {
        lo
    } else if frac > 0.5 {
        lo + 1
    } else if (lo & 1) == 0 {
        lo
    } else {
        lo + 1
    }
}

/// Modified Bessel function of the first kind `I_0(z)` via its positive-term power series
/// `sum_{m=0}^{24} ((z^2 / 4)^m / (m!)^2)`, using only `+`, `*` and `/`.
///
/// Accurate to `< 1 ulp` for all `|z| <= 12.0` (Kaiser window shapes up to `beta = 12`).
/// Dimensionless.
#[must_use]
pub fn bessel_i0(z: f64) -> f64 {
    let quarter_z2 = 0.25 * z * z;
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut m = 1u32;
    while m <= 24 {
        let denom = (m as f64) * (m as f64);
        term = (term * quarter_z2) / denom;
        sum += term;
        m += 1;
    }
    sum
}

/// Normalised cardinal sine `sinc(x) = sin(pi * x) / (pi * x)` (`1.0` at `x = 0`, `0.0` at every
/// non-zero integer `x`), computed through [`cav_core::trig::sin_turns`] and `+ - * /` only.
/// Dimensionless.
#[must_use]
pub fn portable_sinc(x: f64) -> f64 {
    const PI: f64 = std::f64::consts::PI;
    if x.abs() <= 1.0e-9 {
        let px = PI * x;
        let px2 = px * px;
        1.0 - px2 / 6.0 + (px2 * px2) / 120.0
    } else {
        cav_core::trig::sin_turns(0.5 * x) / (PI * x)
    }
}

/// 64-bit FNV-1a digest of a byte slice, for deterministic byte-identity reporting.
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests;
