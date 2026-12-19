//! Audio quality ladder, per-rung caps, budget evaluation, badges, and debug overlay extraction
//! (`TASK-S31-11`, `docs/research/audio.md` §9.2).
//!
//! All arithmetic uses only `+`, `-`, `*`, `/`, `sqrt`, integer comparisons, and `format!`, with zero
//! `mul_add` and zero platform `libm` calls so native and WebAssembly targets remain bit-identical.

use cav_core::maths::Vec3;

use crate::{AudioOutputMode, QualityRung};

/// Maximum ray segments emitted into one diagnostic audio overlay snapshot (`docs/slices/S2.md`
/// §3.1).
pub const MAX_AUDIO_OVERLAY_RAYS: usize = 2_048;

/// Maximum reverberation probes emitted into one diagnostic audio overlay snapshot
/// (`docs/slices/S2.md` §3.1).
pub const MAX_AUDIO_OVERLAY_PROBES: usize = 4_096;

/// Web Audio `128`-sample render quantum deadline at `48 000 Hz`, milliseconds (`128 / 48 000 s` =
/// `2.6667 ms`; `docs/research/audio.md` §3.4, §9.2).
pub const AUDIO_QUANTUM_BUDGET_MS: f64 = (crate::BLOCK_LEN as f64 * 1_000.0) / crate::SAMPLE_RATE;

/// Control-plane `1 024`-sample tick period at `48 000 Hz`, milliseconds (`21.3333 ms`;
/// `docs/research/audio.md` §9.1).
pub const AUDIO_CONTROL_TICK_PERIOD_MS: f64 =
    (crate::CONTROL_TICK_SAMPLES as f64 * 1_000.0) / crate::SAMPLE_RATE;

/// User-facing audio quality ladder (`docs/research/audio.md` §9.2): maps 1-to-1 to
/// [`QualityRung`] (`R0`–`R4`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AudioQuality {
    /// `R0`: audio disabled; no hardware output stream opened and zero DSP work performed.
    #[default]
    Off,
    /// `R1`: `1 / r` distance attenuation, ISO 9613-1 air absorption, retarded-time Doppler, and
    /// Woodworth-ITD or equal-power panning with zero occlusion.
    Panning,
    /// `R2`: `Panning` plus 9-ray voxel occlusion, per-band material transmission (`max_tl`), and
    /// nearest-edge Fresnel diffraction.
    Occlusion,
    /// `R3`: `Occlusion` plus world-snapped probe-field reverberation, 8-line FDN reverb, 256-ray
    /// echo fan, nearest-8 HRTF paths, and order-1 diffuse ambisonic bus.
    Reverb,
    /// `R4`: `Reverb` plus per-source diffracted early reflections, time-aligned HRIR interpolation,
    /// and order-2 diffuse ambisonic bus (native only; capped to `Reverb` on web).
    Full,
}

impl AudioQuality {
    /// Every quality rung in ascending order (`Off`, `Panning`, `Occlusion`, `Reverb`, `Full`).
    pub const ALL: [Self; 5] = [Self::Off, Self::Panning, Self::Occlusion, Self::Reverb, Self::Full];

    /// Canonical lowercase name used in console commands, menus, and badges.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Panning => "panning",
            Self::Occlusion => "occlusion",
            Self::Reverb => "reverb",
            Self::Full => "full",
        }
    }

    /// Short rung code (`"R0"` … `"R4"`).
    #[must_use]
    pub const fn rung_code(self) -> &'static str {
        match self {
            Self::Off => "R0",
            Self::Panning => "R1",
            Self::Occlusion => "R2",
            Self::Reverb => "R3",
            Self::Full => "R4",
        }
    }

    /// Numeric rung rank (`0` … `4`).
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Panning => 1,
            Self::Occlusion => 2,
            Self::Reverb => 3,
            Self::Full => 4,
        }
    }

    /// Corresponding [`QualityRung`] (`R0` … `R4`).
    #[must_use]
    pub const fn rung(self) -> QualityRung {
        match self {
            Self::Off => QualityRung::R0,
            Self::Panning => QualityRung::R1,
            Self::Occlusion => QualityRung::R2,
            Self::Reverb => QualityRung::R3,
            Self::Full => QualityRung::R4,
        }
    }

    /// Converts a [`QualityRung`] into its [`AudioQuality`] label.
    #[must_use]
    pub const fn from_rung(rung: QualityRung) -> Self {
        match rung {
            QualityRung::R0 => Self::Off,
            QualityRung::R1 => Self::Panning,
            QualityRung::R2 => Self::Occlusion,
            QualityRung::R3 => Self::Reverb,
            QualityRung::R4 => Self::Full,
        }
    }

    /// Steps one rung down the ladder (`Full -> Reverb -> Occlusion -> Panning -> Off`).
    #[must_use]
    pub const fn step_down(self) -> Self {
        match self {
            Self::Full => Self::Reverb,
            Self::Reverb => Self::Occlusion,
            Self::Occlusion => Self::Panning,
            Self::Panning | Self::Off => Self::Off,
        }
    }

    /// Returns the lower of `self` and `other`.
    #[must_use]
    pub const fn min_rung(self, other: Self) -> Self {
        if self.rank() <= other.rank() { self } else { other }
    }

    /// Parses a rung name or code (`"off"`/`"r0"`, `"panning"`/`"r1"`/`"on"`, `"occlusion"`/`"r2"`,
    /// `"reverb"`/`"r3"`, `"full"`/`"r4"`), case-insensitively.
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        let w = word.trim();
        if w.eq_ignore_ascii_case("off") || w.eq_ignore_ascii_case("r0") {
            Some(Self::Off)
        } else if w.eq_ignore_ascii_case("panning")
            || w.eq_ignore_ascii_case("r1")
            || w.eq_ignore_ascii_case("on")
        {
            Some(Self::Panning)
        } else if w.eq_ignore_ascii_case("occlusion") || w.eq_ignore_ascii_case("r2") {
            Some(Self::Occlusion)
        } else if w.eq_ignore_ascii_case("reverb") || w.eq_ignore_ascii_case("r3") {
            Some(Self::Reverb)
        } else if w.eq_ignore_ascii_case("full") || w.eq_ignore_ascii_case("r4") {
            Some(Self::Full)
        } else {
            None
        }
    }

    /// Concise per-rung badge for `(self, output_mode)` without cap/budget suffixes.
    #[must_use]
    pub fn badge(self, output_mode: AudioOutputMode) -> String {
        match self {
            Self::Off => "audio: off (R0)".to_owned(),
            _ => format!("audio: {} ({}, {})", self.name(), self.rung_code(), output_mode.name()),
        }
    }
}

impl From<AudioQuality> for QualityRung {
    fn from(q: AudioQuality) -> Self {
        q.rung()
    }
}

impl From<QualityRung> for AudioQuality {
    fn from(r: QualityRung) -> Self {
        Self::from_rung(r)
    }
}

/// Per-rung resource and timing budget for one rung of the audio quality ladder
/// (`docs/research/audio.md` §9.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioRungBudget {
    /// Target rung.
    pub quality: AudioQuality,
    /// Maximum simultaneous active sources permitted at this rung.
    pub max_sources: usize,
    /// Maximum convolved HRIR paths permitted per tick (`0` for `R0`–`R2`).
    pub max_hrtf_paths: usize,
    /// Maximum resident reverberation probes permitted (`0` for `R0`–`R2`).
    pub max_probes: usize,
    /// Control-plane `1 024`-sample snapshot budget, milliseconds.
    pub tick_budget_ms: f64,
    /// Audio-plane `128`-sample DSP quantum budget, milliseconds (`0.0` for `Off`, `2.667 ms` active).
    pub quantum_budget_ms: f64,
    /// GPU time budget for this rung, milliseconds (`0.0` for `R0`–`R4`).
    pub gpu_budget_ms: f64,
    /// Whether this rung may run in a browser `AudioWorklet` (`true` for `R0`–`R3`, `false` for `R4`).
    pub web_supported: bool,
}

/// Platform caps and per-rung budgets for desktop and web (`docs/research/audio.md` §9.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioCaps {
    /// Platform label (`"desktop"`, `"web"`, or `"uncapped"`).
    pub platform_name: &'static str,
    /// Highest quality rung allowed on this platform (`Full` on desktop, `Reverb` on web).
    pub max_rung: AudioQuality,
    /// Per-rung budgets indexed by `AudioQuality::rank()` (`0 ..= 4`).
    pub rungs: [AudioRungBudget; 5],
}

impl Default for AudioCaps {
    fn default() -> Self {
        Self::desktop()
    }
}

impl AudioCaps {
    /// Desktop / GTX 1660 SUPER caps (`R0`–`R4`, `0.0 ms` GPU cost, `64/32/64/256` sources,
    /// `8`–`32` HRTF paths, `5 000` probes).
    #[must_use]
    pub const fn desktop() -> Self {
        Self {
            platform_name: "desktop",
            max_rung: AudioQuality::Full,
            rungs: [
                AudioRungBudget {
                    quality: AudioQuality::Off,
                    max_sources: 0,
                    max_hrtf_paths: 0,
                    max_probes: 0,
                    tick_budget_ms: 0.0,
                    quantum_budget_ms: 0.0,
                    gpu_budget_ms: 0.0,
                    web_supported: true,
                },
                AudioRungBudget {
                    quality: AudioQuality::Panning,
                    max_sources: 64,
                    max_hrtf_paths: 0,
                    max_probes: 0,
                    tick_budget_ms: 1.0,
                    quantum_budget_ms: AUDIO_QUANTUM_BUDGET_MS,
                    gpu_budget_ms: 0.0,
                    web_supported: true,
                },
                AudioRungBudget {
                    quality: AudioQuality::Occlusion,
                    max_sources: 32,
                    max_hrtf_paths: 0,
                    max_probes: 0,
                    tick_budget_ms: 4.0,
                    quantum_budget_ms: AUDIO_QUANTUM_BUDGET_MS,
                    gpu_budget_ms: 0.0,
                    web_supported: true,
                },
                AudioRungBudget {
                    quality: AudioQuality::Reverb,
                    max_sources: 64,
                    max_hrtf_paths: 8,
                    max_probes: 5_000,
                    tick_budget_ms: 10.0,
                    quantum_budget_ms: AUDIO_QUANTUM_BUDGET_MS,
                    gpu_budget_ms: 0.0,
                    web_supported: true,
                },
                AudioRungBudget {
                    quality: AudioQuality::Full,
                    max_sources: crate::MAX_SOURCES,
                    max_hrtf_paths: 32,
                    max_probes: 5_000,
                    tick_budget_ms: AUDIO_CONTROL_TICK_PERIOD_MS,
                    quantum_budget_ms: AUDIO_QUANTUM_BUDGET_MS,
                    gpu_budget_ms: 0.0,
                    web_supported: false,
                },
            ],
        }
    }

    /// Browser (`wasm32` `AudioWorklet`) caps per `docs/research/audio.md` §9.2: `Full` (`R4`) is
    /// native-only (stepped down to `Reverb` / `R3`), `Occlusion` and `Reverb` are capped to `16`
    /// sources, `4` convolved HRIR paths, and `50` probes.
    #[must_use]
    pub const fn web() -> Self {
        Self {
            platform_name: "web",
            max_rung: AudioQuality::Reverb,
            rungs: [
                AudioRungBudget {
                    quality: AudioQuality::Off,
                    max_sources: 0,
                    max_hrtf_paths: 0,
                    max_probes: 0,
                    tick_budget_ms: 0.0,
                    quantum_budget_ms: 0.0,
                    gpu_budget_ms: 0.0,
                    web_supported: true,
                },
                AudioRungBudget {
                    quality: AudioQuality::Panning,
                    max_sources: 64,
                    max_hrtf_paths: 0,
                    max_probes: 0,
                    tick_budget_ms: 1.0,
                    quantum_budget_ms: AUDIO_QUANTUM_BUDGET_MS,
                    gpu_budget_ms: 0.0,
                    web_supported: true,
                },
                AudioRungBudget {
                    quality: AudioQuality::Occlusion,
                    max_sources: 16,
                    max_hrtf_paths: 0,
                    max_probes: 0,
                    tick_budget_ms: 4.0,
                    quantum_budget_ms: AUDIO_QUANTUM_BUDGET_MS,
                    gpu_budget_ms: 0.0,
                    web_supported: true,
                },
                AudioRungBudget {
                    quality: AudioQuality::Reverb,
                    max_sources: 16,
                    max_hrtf_paths: 4,
                    max_probes: 50,
                    tick_budget_ms: 10.0,
                    quantum_budget_ms: AUDIO_QUANTUM_BUDGET_MS,
                    gpu_budget_ms: 0.0,
                    web_supported: true,
                },
                AudioRungBudget {
                    quality: AudioQuality::Full,
                    max_sources: 16,
                    max_hrtf_paths: 4,
                    max_probes: 50,
                    tick_budget_ms: 10.0,
                    quantum_budget_ms: AUDIO_QUANTUM_BUDGET_MS,
                    gpu_budget_ms: 0.0,
                    web_supported: false,
                },
            ],
        }
    }

    /// Uncapped diagnostic configuration (infinite timing budgets and `MAX_SOURCES` cap).
    #[must_use]
    pub const fn uncapped() -> Self {
        let mut out = Self::desktop();
        out.platform_name = "uncapped";
        let mut i = 0;
        while i < 5 {
            out.rungs[i].max_sources = crate::MAX_SOURCES;
            out.rungs[i].max_hrtf_paths = crate::MAX_SOURCES;
            out.rungs[i].max_probes = crate::MAX_PROBE_GRID_PROBES;
            out.rungs[i].tick_budget_ms = 1.0e9;
            out.rungs[i].quantum_budget_ms = 1.0e9;
            out.rungs[i].gpu_budget_ms = 1.0e9;
            i += 1;
        }
        out
    }

    /// Returns the [`AudioRungBudget`] for `quality`.
    #[must_use]
    pub const fn for_rung(&self, quality: AudioQuality) -> AudioRungBudget {
        self.rungs[quality.rank() as usize]
    }
}

/// Measured runtime resource and timing snapshot evaluated against [`AudioCaps`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AudioObservation {
    /// Total scene sources before per-rung capping.
    pub source_count: usize,
    /// Requested convolved HRIR paths before per-rung capping.
    pub hrtf_path_count: usize,
    /// Requested / resident reverberation probes.
    pub probe_count: usize,
    /// Measured CPU time per `1 024`-sample control tick, milliseconds.
    pub tick_ms: f64,
    /// Measured CPU time per `128`-sample DSP render quantum, milliseconds.
    pub quantum_ms: f64,
    /// Measured GPU time spent on audio (`0.0 ms` on `R0`–`R4`), milliseconds.
    pub gpu_ms: f64,
    /// Count of late control ticks missed by the audio callback thread (`> 0` is over budget).
    pub late_ticks: u64,
}

/// Reason an audio rung was capped or flagged over budget (`TASK-S31-11`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AudioCapReason {
    /// `Full` (`R4`) requested on a platform capped at `Reverb` (`R3`, i.e. browser worklet).
    WebUnsupported,
    /// Scene source count exceeded the rung's `max_sources` cap.
    SourceCount {
        /// Scene source count requested.
        requested: usize,
        /// Per-rung source cap applied.
        cap: usize,
    },
    /// HRIR path count exceeded the rung's `max_hrtf_paths` cap.
    HrtfPaths {
        /// Requested HRIR paths.
        requested: usize,
        /// Per-rung HRTF path cap applied.
        cap: usize,
    },
    /// Probe count exceeded the rung's `max_probes` cap.
    ProbeCount {
        /// Requested probes.
        requested: usize,
        /// Per-rung probe cap applied.
        cap: usize,
    },
    /// Control-tick CPU time exceeded `tick_budget_ms`.
    TickBudget {
        /// Measured control-tick CPU time, milliseconds.
        measured_ms: f64,
        /// Rung control-tick budget, milliseconds.
        budget_ms: f64,
    },
    /// Audio-plane `128`-sample DSP quantum time exceeded `quantum_budget_ms`.
    QuantumBudget {
        /// Measured quantum CPU time, milliseconds.
        measured_ms: f64,
        /// Quantum budget (`2.667 ms` at `48 kHz`), milliseconds.
        budget_ms: f64,
    },
    /// Audio callback detected late control ticks (`late_ticks > 0`).
    LateTicks {
        /// Number of late ticks observed.
        count: u64,
    },
    /// Audio spent non-zero GPU time on a CPU-only rung (`R0`–`R4` require `0.0 ms`).
    GpuBudget {
        /// Measured GPU time, milliseconds.
        measured_ms: f64,
        /// GPU budget, milliseconds.
        budget_ms: f64,
    },
}

impl AudioCapReason {
    /// Whether this reason represents a timing/late-tick/GPU budget overrun (as opposed to a
    /// static platform or count cap).
    #[must_use]
    pub const fn is_over_budget(self) -> bool {
        matches!(
            self,
            Self::TickBudget { .. }
                | Self::QuantumBudget { .. }
                | Self::LateTicks { .. }
                | Self::GpuBudget { .. }
        )
    }

    /// Formats the badge phrase for this cap or overrun reason.
    #[must_use]
    pub fn badge_phrase(self) -> String {
        match self {
            Self::WebUnsupported => "capped (web R4 -> R3)".to_owned(),
            Self::SourceCount { requested, cap } => format!("capped (sources {requested} -> {cap})"),
            Self::HrtfPaths { requested, cap } => format!("capped (hrtf paths {requested} -> {cap})"),
            Self::ProbeCount { requested, cap } => format!("capped (probes {requested} -> {cap})"),
            Self::TickBudget { measured_ms, budget_ms } => {
                format!("over budget (tick {measured_ms:.2} ms > {budget_ms:.2} ms)")
            }
            Self::QuantumBudget { measured_ms, budget_ms } => {
                format!("over budget (quantum {measured_ms:.2} ms > {budget_ms:.2} ms)")
            }
            Self::LateTicks { count } => format!("over budget (late ticks {count})"),
            Self::GpuBudget { measured_ms, budget_ms } => {
                format!("over budget (gpu {measured_ms:.2} ms > {budget_ms:.2} ms)")
            }
        }
    }
}

/// Complete evaluation of a requested [`AudioQuality`] against [`AudioCaps`] and
/// [`AudioObservation`].
#[derive(Clone, Debug, PartialEq)]
pub struct AudioCapEval {
    /// Rung requested by the user/configuration.
    pub requested: AudioQuality,
    /// Effective rung after platform ceiling clamping (e.g. `Full -> Reverb` on web).
    pub effective: AudioQuality,
    /// Output mode (`Headphones` or `Speakers`).
    pub output_mode: AudioOutputMode,
    /// Active source cap enforced for `effective`.
    pub effective_max_sources: usize,
    /// Active HRTF path cap enforced for `effective`.
    pub effective_max_hrtf_paths: usize,
    /// Active probe cap enforced for `effective`.
    pub effective_max_probes: usize,
    /// Ordered list of cap / over-budget reasons (`empty` when clean).
    pub reasons: Vec<AudioCapReason>,
    /// `true` if any static platform or count cap triggered.
    pub capped: bool,
    /// `true` if any timing, late-tick, or GPU budget was exceeded.
    pub over_budget: bool,
    /// Full human-readable per-rung badge (`"audio: <rung> (<code/mode>)[; capped/over budget...]"`).
    pub badge: String,
    /// Header/status warning badge (`None` when `Off` and clean, `Some(badge)` when active or
    /// capped/over budget).
    pub header_badge: Option<String>,
}

/// Evaluates `requested` and `obs` against `caps`, returning effective caps, overrun flags, and
/// deterministic per-rung badges (`TASK-S31-11`, `docs/research/audio.md` §9.2).
#[must_use]
pub fn evaluate_audio_budget(
    requested: AudioQuality,
    output_mode: AudioOutputMode,
    caps: &AudioCaps,
    obs: &AudioObservation,
) -> AudioCapEval {
    let mut reasons = Vec::new();
    let effective = requested.min_rung(caps.max_rung);
    if effective != requested {
        reasons.push(AudioCapReason::WebUnsupported);
    }

    let budget = caps.for_rung(effective);
    if effective != AudioQuality::Off {
        if obs.source_count > budget.max_sources {
            reasons
                .push(AudioCapReason::SourceCount { requested: obs.source_count, cap: budget.max_sources });
        }
        if matches!(effective, AudioQuality::Reverb | AudioQuality::Full)
            && output_mode == AudioOutputMode::Headphones
            && obs.hrtf_path_count > budget.max_hrtf_paths
        {
            reasons.push(AudioCapReason::HrtfPaths {
                requested: obs.hrtf_path_count,
                cap: budget.max_hrtf_paths,
            });
        }
        if matches!(effective, AudioQuality::Reverb | AudioQuality::Full)
            && obs.probe_count > budget.max_probes
        {
            reasons.push(AudioCapReason::ProbeCount { requested: obs.probe_count, cap: budget.max_probes });
        }
    }

    if obs.tick_ms.is_finite() && obs.tick_ms > budget.tick_budget_ms {
        reasons
            .push(AudioCapReason::TickBudget { measured_ms: obs.tick_ms, budget_ms: budget.tick_budget_ms });
    }
    if obs.quantum_ms.is_finite() && obs.quantum_ms > budget.quantum_budget_ms {
        reasons.push(AudioCapReason::QuantumBudget {
            measured_ms: obs.quantum_ms,
            budget_ms: budget.quantum_budget_ms,
        });
    }
    if obs.late_ticks > 0 {
        reasons.push(AudioCapReason::LateTicks { count: obs.late_ticks });
    }
    if obs.gpu_ms.is_finite() && obs.gpu_ms > budget.gpu_budget_ms {
        reasons.push(AudioCapReason::GpuBudget { measured_ms: obs.gpu_ms, budget_ms: budget.gpu_budget_ms });
    }

    let capped = reasons.iter().any(|r| !r.is_over_budget());
    let over_budget = reasons.iter().any(|r| r.is_over_budget());
    let base = effective.badge(output_mode);
    let badge = if reasons.is_empty() {
        base
    } else {
        let phrases: Vec<String> = reasons.iter().map(|r| r.badge_phrase()).collect();
        format!("{base}; {}", phrases.join("; "))
    };
    let header_badge =
        if requested == AudioQuality::Off && effective == AudioQuality::Off && reasons.is_empty() {
            None
        } else {
            Some(badge.clone())
        };

    AudioCapEval {
        requested,
        effective,
        output_mode,
        effective_max_sources: budget.max_sources,
        effective_max_hrtf_paths: budget.max_hrtf_paths,
        effective_max_probes: budget.max_probes,
        reasons,
        capped,
        over_budget,
        badge,
        header_badge,
    }
}

/// Classification of one ray segment in [`AudioDebugSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioDebugRayKind {
    /// Unobstructed direct path from source to listener.
    DirectClear,
    /// Blocked / partially occluded direct path from source to listener.
    DirectOccluded,
    /// Nearest-edge Fresnel diffraction leg (`source -> edge` or `edge -> listener`).
    Diffraction,
    /// Specular early-reflection image-source leg (`source -> reflector` or `reflector -> listener`).
    EchoReflection,
    /// Listener-centred 256-ray Fibonacci echo fan hit (`listener -> hit`).
    EchoFanHit,
}

/// One source marker extracted for diagnostic audio overlays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioDebugSource {
    /// Source identifier.
    pub id: u64,
    /// World-space source position, metres.
    pub position: Vec3,
    /// Whether fixed-point audibility culling silenced this source.
    pub culled: bool,
    /// Whether one or more of the 9 occlusion rays was blocked.
    pub occluded: bool,
    /// Radiated audible acoustic power, watts.
    pub power_watts: f64,
}

/// One ray segment extracted for diagnostic audio overlays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioDebugRay {
    /// World-space segment start, metres.
    pub start: Vec3,
    /// World-space segment end, metres.
    pub end: Vec3,
    /// Ray classification.
    pub kind: AudioDebugRayKind,
}

/// One reverberation probe cell extracted for diagnostic audio overlays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioDebugProbe {
    /// World-space probe centre, metres.
    pub position: Vec3,
    /// Probe grid spacing, metres.
    pub cell_size_m: f64,
    /// Mid-band (`500 Hz` / `1 kHz` mean) fitted reverberation time `T60`, seconds.
    pub t60_mid_s: f64,
    /// Whether the probe centre lies inside solid matter.
    pub in_solid: bool,
}

/// Listener, source, ray, and probe diagnostic data extracted from [`crate::DirectModel`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudioDebugSnapshot {
    /// Listener world-space position, metres.
    pub listener_pos: Vec3,
    /// Listener unit forward gaze vector (`+Y` in listener local frame).
    pub listener_forward: Vec3,
    /// Listener unit right-ear vector (`+X` in listener local frame).
    pub listener_right: Vec3,
    /// Source markers (`<= MAX_SOURCES`).
    pub sources: Vec<AudioDebugSource>,
    /// Acoustic ray segments (`<= MAX_AUDIO_OVERLAY_RAYS`).
    pub rays: Vec<AudioDebugRay>,
    /// World-snapped reverberation probes (`<= MAX_AUDIO_OVERLAY_PROBES`).
    pub probes: Vec<AudioDebugProbe>,
}
