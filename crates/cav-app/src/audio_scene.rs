//! Target-neutral bridge between a [`cav_sim::SceneSpec`] / [`cav_sim::ViewSpec`] and
//! [`cav_audio`]'s `R1`–`R2` direct/occluded/diffracted snapshots, plus pure interleaved
//! sample-buffer formatters for hardware audio callbacks (`TASK-S31-03`, `TASK-S31-05`,
//! `docs/research/audio.md` §§2.1–2.3, 2.6, 3.4, 9.1–9.2).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};

use crate::env_audio::{
    ENV_CLUSTER_REANCHOR_M, EnvClusterMeta, EnvEmitterKind, EnvSceneContext, MAX_ENV_SOURCES,
    RoofOcclusionCache, modulate_env_params,
};
use cav_audio::{
    AcousticMaterial, AcousticWorld, AeolianSpec, Audifier, AudioCapEval, AudioCaps, AudioDebugRayKind,
    AudioDebugSnapshot, AudioObservation, AudioOutputMode, AudioQuality, AudioRenderer, AudioWireMessage,
    AudioWireStatus, BluffBodyFlowSpec, BodyOccluder, CONTROL_TICK_SAMPLES, ControlTick, DEFAULT_ECHO_TAPS,
    DEFAULT_TYRE_SPEED_EXPONENT, DirectConfig, DirectModel, Directivity, EAR_BANDS, EarconKind, FanNoiseSpec,
    FanType, FoliageWindSpec, FootstepTransientSpec, GainLaw, Generator, INFRA_BANDS,
    MAX_DYNAMIC_BODY_OCCLUDERS, MAX_SOURCES, ProudmanSpec, QualityRung, RenderConfig, SampleClock,
    SampleRegistry, SonificationBus, SonificationSettings, SoundSource, SourceAttachment, SourceId,
    StereoFrame, TickSnapshot, TonePartial, TransientMixer, VehicleEngineSpec, VehicleTyreSpec,
    WindNoiseSpec, decode_status, encode_message, evaluate_audio_budget, listener_pose_from_camera_basis,
    material::MAX_SLAB_DENSITY_KG_M3,
};
use cav_core::maths::{Pose, Vec3};
use cav_core::time::Time;
use cav_core::voxel::Aabb;
use cav_sim::{
    AudioOverlayFrame, AudioProbeOverlay, AudioRayKind, AudioRayOverlay, AudioSourceMarker,
    EmitterDirectivity, EmitterGainLaw, EmitterPlacement, FanTypeSpec, Poses, SceneSpec, SoundEmitterKind,
    SoundEmitterSpec, ViewSpec,
};

/// Current run-time status of [`crate::audio::AudioHost`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum AudioHostState {
    /// `R0`: audio output disabled; no hardware device opened and zero DSP work performed.
    #[default]
    Off,
    /// `R1` or `R2`: live hardware output stream active at `sample_rate_hz`, `channels` and `rung`.
    Active {
        /// Active device sample rate, hertz.
        sample_rate_hz: u32,
        /// Active device channel count (`1` = mono, `2` = stereo, `> 2` = front-left/right).
        channels: u16,
        /// Active audio propagation quality rung (`R1` or `R2`).
        rung: QualityRung,
    },
    /// No audio output stream could be opened (for example a headless machine with no sound card,
    /// or the browser build prior to `TASK-S31-09`'s `AudioWorklet` host); the application runs
    /// silently without panicking.
    Unavailable {
        /// Human-readable reason reported by the host platform.
        reason: String,
    },
}

impl AudioHostState {
    /// Concise status line reported by the console's `audio` command.
    #[must_use]
    pub fn summary(&self) -> String {
        match self {
            Self::Off => "audio: off (R0)".to_owned(),
            Self::Active { sample_rate_hz, channels, rung } => {
                let tag = match rung {
                    QualityRung::R4 => "R4",
                    QualityRung::R3 => "R3",
                    QualityRung::R2 => "R2",
                    QualityRung::R0 | QualityRung::R1 => "R1",
                };
                format!("audio: {tag} active ({sample_rate_hz} Hz, {channels} ch)")
            }
            Self::Unavailable { reason } => format!("audio: unavailable ({reason})"),
        }
    }
}

/// Number of `1 024`-sample control ticks (`~85 ms` at `48 kHz`) kept queued ahead of the live
/// playback sample cursor so normal `60 Hz` UI frames never under-run a tick boundary.
pub const LOOKAHEAD_TICKS: u64 = 4;

/// Capacity of the pre-allocated renderer-reclaim ring returning retired [`AudioRenderer`]
/// allocations from the real-time callback thread to the UI thread without deallocating on the
/// audio thread.
const RECLAIM_RING_CAP: usize = 16;

/// Lock-free control-plane message sent from the UI thread to the real-time audio callback worker.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum AudioControlMessage {
    /// Installs a pre-allocated, pre-rolled [`AudioRenderer`] constructed on the UI thread for
    /// `epoch`, returning the retired renderer over the reclaim ring so the real-time callback
    /// neither runs `AudioRenderer::try_new` nor drops multi-megabyte delay buffers.
    InstallRenderer {
        /// Monotonic scene-voice epoch (`1, 2, …`).
        epoch: u64,
        /// Ready-to-pull renderer built on the UI thread.
        renderer: Box<AudioRenderer>,
    },
    /// Queues one `1 024`-sample [`TickSnapshot`] for `epoch` ahead of the playback cursor.
    Snapshot {
        /// Scene-voice epoch this snapshot belongs to (stale epochs are discarded).
        epoch: u64,
        /// Control-tick snapshot.
        snapshot: TickSnapshot,
    },
    /// Adjusts linear master output gain (`>= 0.0`).
    SetMasterGain(f64),
    /// Updates non-physical sonification settings on the dedicated [`SonificationBus`].
    SetSonification(SonificationSettings),
    /// Triggers one discrete [`EarconKind`] immediately at the worker's live cursor.
    TriggerEarconNow {
        /// Earcon cue category.
        kind: EarconKind,
        /// Linear peak gain in `[0.0, 1.0]`.
        gain: f64,
        /// Equal-power stereo pan in `[-1.0, 1.0]`.
        pan: f64,
    },
    /// Installs or clears a prepared [`Audifier`] on the dedicated [`SonificationBus`].
    SetAudifier(Option<Box<Audifier>>),
    /// Triggers one physical interactive footstep or landing transient on the audio callback thread.
    TriggerFootstep(FootstepTransientSpec),
}

/// Lock-free atomic progress counters written solely by [`AudioCallbackWorker`] and read by
/// [`LiveAudioFeed`] on the UI thread.
#[derive(Debug, Default)]
pub struct SharedAudioCursor {
    active_epoch: AtomicU64,
    next_block_sample: AtomicU64,
    played_samples: AtomicU64,
    late_ticks: AtomicU64,
}

/// Shared control-plane scene/snapshot planner driving both native [`LiveAudioFeed`], web
/// [`WireAudioFeed`], and headless overlay diagnostics without duplicating `AcousticWorld`,
/// `ProbeField`, or cap/budget logic.
pub(crate) struct SceneAudioController {
    clock: SampleClock,
    model: DirectModel,
    caps: AudioCaps,
    requested_quality: AudioQuality,
    output_mode: AudioOutputMode,
    epoch: u64,
    synced_spec_rev: Option<u64>,
    needs_model_sync: bool,
    base_sources: Vec<SoundSource>,
    glow_sources: Vec<SoundSource>,
    explicit_world_positions: Vec<Vec3>,
    env_base_id: u64,
    sources: Vec<SoundSource>,
    raw_source_count: usize,
    poses: Option<Poses>,
    next_tick_to_send: u64,
    renderer_max_echo_taps: usize,
    renderer_output_mode: AudioOutputMode,
    last_tick_ms: f64,
    last_probe_count: usize,
    last_hrtf_paths: usize,
    budget_override: Option<AudioObservation>,
    last_eval: AudioCapEval,
    env_metas: Vec<EnvClusterMeta>,
    env_ctx: Option<EnvSceneContext>,
    env_world: Option<Arc<cav_sim::world::World>>,
    global_acoustic_world: Option<Arc<AcousticWorld>>,
    coarse_acoustic_world: Option<Arc<AcousticWorld>>,
    roof_cache: RoofOcclusionCache,
    env_anchor_pos: Option<Vec3>,
}

impl SceneAudioController {
    pub(crate) fn new(
        clock: SampleClock,
        mut model: DirectModel,
        caps: AudioCaps,
        requested_quality: AudioQuality,
        output_mode: AudioOutputMode,
        renderer_max_echo_taps: usize,
    ) -> Self {
        let init_eval =
            evaluate_audio_budget(requested_quality, output_mode, &caps, &AudioObservation::default());
        model.set_rung_and_output_mode(init_eval.effective.rung(), output_mode);
        Self {
            clock,
            model,
            caps,
            requested_quality,
            output_mode,
            epoch: 0,
            synced_spec_rev: None,
            needs_model_sync: true,
            base_sources: Vec::new(),
            glow_sources: Vec::new(),
            explicit_world_positions: Vec::new(),
            env_base_id: 0,
            sources: Vec::new(),
            raw_source_count: 0,
            poses: None,
            next_tick_to_send: 0,
            renderer_max_echo_taps,
            renderer_output_mode: output_mode,
            last_tick_ms: 0.0,
            last_probe_count: 0,
            last_hrtf_paths: 0,
            budget_override: None,
            last_eval: init_eval,
            env_metas: Vec::new(),
            env_ctx: None,
            env_world: None,
            global_acoustic_world: None,
            coarse_acoustic_world: None,
            roof_cache: RoofOcclusionCache::default(),
            env_anchor_pos: None,
        }
    }

    pub(crate) const fn epoch(&self) -> u64 {
        self.epoch
    }

    pub(crate) const fn rung(&self) -> QualityRung {
        self.last_eval.effective.rung()
    }

    pub(crate) const fn output_mode(&self) -> AudioOutputMode {
        self.output_mode
    }

    pub(crate) const fn cap_eval(&self) -> &AudioCapEval {
        &self.last_eval
    }

    pub(crate) fn refresh_eval(&mut self, late_ticks: u64) {
        let obs = self.budget_override.unwrap_or(AudioObservation {
            source_count: self.raw_source_count,
            hrtf_path_count: self.last_hrtf_paths,
            probe_count: self.last_probe_count,
            tick_ms: self.last_tick_ms,
            quantum_ms: 0.0,
            gpu_ms: 0.0,
            late_ticks,
        });
        self.last_eval = evaluate_audio_budget(self.requested_quality, self.output_mode, &self.caps, &obs);
    }

    pub(crate) fn set_budget_override(&mut self, obs: Option<AudioObservation>) {
        self.budget_override = obs;
        self.refresh_eval(0);
    }

    pub(crate) fn set_rung(&mut self, rung: QualityRung) {
        let quality = AudioQuality::from_rung(rung);
        if self.requested_quality == quality {
            return;
        }
        self.requested_quality = quality;
        self.refresh_eval(0);
        let eff_rung = self.last_eval.effective.rung();
        self.model.set_rung_and_output_mode(eff_rung, self.output_mode);
        if !matches!(eff_rung, QualityRung::R2 | QualityRung::R3 | QualityRung::R4) {
            self.model.set_world(None);
            self.model.set_probe_field(None);
            self.last_probe_count = 0;
        } else if !matches!(eff_rung, QualityRung::R3 | QualityRung::R4) {
            self.model.set_probe_field(None);
            self.last_probe_count = 0;
        }
        self.needs_model_sync = true;
    }

    pub(crate) fn set_output_mode(&mut self, mode: AudioOutputMode) {
        if self.output_mode == mode {
            return;
        }
        self.output_mode = mode;
        self.refresh_eval(0);
        self.model.set_rung_and_output_mode(self.last_eval.effective.rung(), mode);
        self.needs_model_sync = true;
    }

    /// Refreshes scene sources/world when `spec_rev` or listener anchor changed, returning
    /// `Some((epoch, rcfg))` only when the audio-plane renderer must be rebuilt for a changed
    /// `SoundSource` set, output mode change, or larger echo-tap pool.
    pub(crate) fn sync_generation(
        &mut self,
        spec: &SceneSpec,
        spec_rev: u64,
        view: &ViewSpec,
    ) -> Option<(u64, RenderConfig)> {
        let listener = listener_pose_of_view(view);
        let listener_reanchored =
            self.env_anchor_pos.is_some_and(|p| (listener.position - p).length() > ENV_CLUSTER_REANCHOR_M);
        if self.synced_spec_rev == Some(spec_rev) && !self.needs_model_sync && !listener_reanchored {
            return None;
        }
        if self.synced_spec_rev != Some(spec_rev) || self.env_ctx.is_none() {
            let Ok(resolved) = spec.resolved() else {
                return None;
            };
            let Ok(poses) = Poses::try_new(&resolved) else {
                return None;
            };
            self.env_world = resolved.world.as_ref().map(|w| Arc::new(cav_sim::world::World::new(w)));
            let (base_sources, glow_sources, explicit_world_positions, covered_bodies, env_base_id) =
                build_static_scene_sources(&resolved);
            self.base_sources = base_sources;
            self.glow_sources = glow_sources;
            self.explicit_world_positions = explicit_world_positions;
            self.env_base_id = env_base_id;
            self.env_ctx =
                Some(EnvSceneContext::build(&resolved, self.env_world.as_deref(), &poses, &covered_bodies));
            self.poses = Some(poses);
            self.roof_cache.clear();
            self.global_acoustic_world = None;
            self.coarse_acoustic_world = None;
            self.needs_model_sync = true;
            self.synced_spec_rev = Some(spec_rev);
        }
        let env_ctx = self.env_ctx.as_ref()?;
        let (env_sources, env_metas) = env_ctx.select_environmental_plan(
            self.env_world.as_deref(),
            listener.position,
            self.env_base_id,
            &self.explicit_world_positions,
        );
        let mut sources = assemble_scene_sources(&self.base_sources, &self.glow_sources, env_sources);
        self.env_anchor_pos = Some(listener.position);
        self.raw_source_count = sources.len();
        let eff_quality = self.last_eval.effective;
        let budget = self.caps.for_rung(eff_quality);
        let eff_rung = eff_quality.rung();

        if eff_quality == AudioQuality::Off {
            sources.clear();
            self.env_metas.clear();
        } else {
            if sources.len() > budget.max_sources {
                sources.truncate(budget.max_sources);
            }
            self.env_metas =
                env_metas.into_iter().filter(|m| sources.iter().any(|s| s.id() == m.id)).collect();
        }

        if matches!(eff_rung, QualityRung::R2 | QualityRung::R3 | QualityRung::R4) {
            if self.needs_model_sync || listener_reanchored || self.model.world().is_none() {
                if self.global_acoustic_world.is_none()
                    && self.needs_model_sync
                    && let Ok(gw) = scene_acoustic_world_with_env_world(spec, self.env_world.as_deref(), None)
                {
                    self.global_acoustic_world = Some(gw);
                }
                let world = if let Some(gw) = &self.global_acoustic_world {
                    if matches!(eff_rung, QualityRung::R3 | QualityRung::R4) {
                        let coarse = self
                            .coarse_acoustic_world
                            .get_or_insert_with(|| Arc::new((**gw).clone().with_built_coarse_normals()));
                        Some(Arc::clone(coarse))
                    } else {
                        Some(Arc::clone(gw))
                    }
                } else if let Some(poses) = self.poses.as_ref() {
                    scene_acoustic_world_with_fallback_cached(
                        spec,
                        self.env_world.as_deref(),
                        listener.position,
                        poses,
                    )
                    .map(|w| {
                        if matches!(eff_rung, QualityRung::R3 | QualityRung::R4) {
                            Arc::new((*w).clone().with_built_coarse_normals())
                        } else {
                            w
                        }
                    })
                } else {
                    None
                };
                self.model.set_world(world);
                if matches!(eff_rung, QualityRung::R3 | QualityRung::R4) {
                    let _ = self.model.build_probe_field(&Aabb::new(listener.position, listener.position), 1);
                    self.last_probe_count = self.model.probe_field().map_or(0, |pf| pf.probes().len());
                } else {
                    self.model.set_probe_field(None);
                    self.last_probe_count = 0;
                }
            }
        } else {
            self.model.set_world(None);
            self.model.set_probe_field(None);
            self.last_probe_count = 0;
        }
        self.needs_model_sync = false;

        let mut rcfg_base = self.model.config().render_config();
        if matches!(eff_rung, QualityRung::R3 | QualityRung::R4) {
            if self.output_mode == AudioOutputMode::Headphones {
                let n = sources.len().max(1);
                let echo_taps_cap = (budget.max_hrtf_paths / n).saturating_sub(1).min(DEFAULT_ECHO_TAPS);
                rcfg_base.max_echo_taps = rcfg_base.max_echo_taps.min(echo_taps_cap);
                // Minimum 1 direct HRIR path per source; echo taps already fit within budget.max_hrtf_paths
                // when sources.len() <= budget.max_hrtf_paths.
                self.last_hrtf_paths = if sources.len() > budget.max_hrtf_paths {
                    sources.len()
                } else {
                    sources.len().saturating_mul(1 + rcfg_base.max_echo_taps)
                };
            } else {
                rcfg_base.max_echo_taps = rcfg_base.max_echo_taps.min(DEFAULT_ECHO_TAPS);
                self.last_hrtf_paths = 0;
            }
        } else {
            self.last_hrtf_paths = 0;
        }

        let rebuild = if self.epoch == 0
            || sources != self.sources
            || rcfg_base.max_echo_taps > self.renderer_max_echo_taps
            || self.output_mode != self.renderer_output_mode
        {
            let mut rcfg = rcfg_base;
            rcfg.track_late_ticks = true;
            self.epoch += 1;
            self.sources = sources;
            self.next_tick_to_send = 0;
            self.renderer_max_echo_taps = rcfg.max_echo_taps;
            self.renderer_output_mode = self.output_mode;
            Some((self.epoch, rcfg))
        } else {
            None
        };
        self.refresh_eval(0);
        rebuild
    }

    /// Generates all due lookahead [`TickSnapshot`]s ahead of `cursor`.
    pub(crate) fn collect_pending_snapshots(
        &mut self,
        cursor: AudioWireStatus,
        playhead: Time,
        playing: bool,
        speed: f64,
        view: &ViewSpec,
    ) -> Vec<TickSnapshot> {
        let Some(poses) = self.poses.as_ref() else {
            return Vec::new();
        };
        let (played, min_unrendered_tick) = if cursor.active_epoch == self.epoch {
            (cursor.played_samples, cursor.next_block_sample.div_ceil(CONTROL_TICK_SAMPLES))
        } else {
            (0, 0)
        };
        if self.next_tick_to_send < min_unrendered_tick {
            self.next_tick_to_send = min_unrendered_tick;
        }
        let current_tick = played / CONTROL_TICK_SAMPLES;
        let target_tick = current_tick.max(min_unrendered_tick).saturating_add(LOOKAHEAD_TICKS);
        let listener = listener_pose_of_view(view);
        let rate = if playing { speed } else { 0.0 };
        let played_s = self.clock.sample_seconds(played);
        let sample_zero_anchor = playhead.plus(Time::from_seconds(-played_s * rate));

        let mut out = Vec::new();
        let t0 = web_time::Instant::now();
        while self.next_tick_to_send <= target_tick {
            let tick = ControlTick(self.next_tick_to_send);
            out.push(build_scene_tick_snapshot_with_env_ctx(
                &self.model,
                &self.clock,
                tick,
                &self.sources,
                poses,
                (sample_zero_anchor, rate),
                listener,
                self.env_ctx.as_ref(),
                self.env_world.as_deref(),
                &mut self.roof_cache,
                &self.env_metas,
            ));
            self.next_tick_to_send += 1;
        }
        if !out.is_empty() {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            self.last_tick_ms = elapsed_ms / (out.len() as f64);
        }
        self.refresh_eval(cursor.late_ticks);
        out
    }

    pub(crate) fn build_overlay_frame(
        &self,
        playhead: Time,
        view: &ViewSpec,
        include_rays: bool,
        include_probes: bool,
    ) -> AudioOverlayFrame {
        let Some(poses) = self.poses.as_ref() else {
            return AudioOverlayFrame::default();
        };
        let listener = listener_pose_of_view(view);
        let snap = self.model.build_debug_overlay(
            &self.sources,
            listener,
            |src| resolve_overlay_source_pose(src, listener, poses, playhead, &self.env_metas),
            |id| {
                let idx = id as usize;
                if idx < poses.len() { poses.pose(idx, playhead) } else { Pose::at(Vec3::ZERO) }
            },
            include_rays,
            include_probes,
        );
        overlay_frame_of_snapshot(&snap)
    }
}

fn overlay_frame_of_snapshot(snap: &AudioDebugSnapshot) -> AudioOverlayFrame {
    AudioOverlayFrame {
        has_listener: true,
        listener_pos: snap.listener_pos.to_array(),
        listener_forward: snap.listener_forward.to_array(),
        listener_right: snap.listener_right.to_array(),
        sources: snap
            .sources
            .iter()
            .map(|s| AudioSourceMarker {
                position: s.position.to_array(),
                culled: s.culled,
                occluded: s.occluded,
                power_watts: s.power_watts,
            })
            .collect(),
        rays: snap
            .rays
            .iter()
            .map(|r| AudioRayOverlay {
                start: r.start.to_array(),
                end: r.end.to_array(),
                kind: match r.kind {
                    AudioDebugRayKind::DirectClear => AudioRayKind::DirectClear,
                    AudioDebugRayKind::DirectOccluded => AudioRayKind::DirectOccluded,
                    AudioDebugRayKind::Diffraction => AudioRayKind::Diffraction,
                    AudioDebugRayKind::EchoReflection => AudioRayKind::EchoReflection,
                    AudioDebugRayKind::EchoFanHit => AudioRayKind::EchoFanHit,
                },
            })
            .collect(),
        probes: snap
            .probes
            .iter()
            .map(|p| AudioProbeOverlay {
                position: p.position.to_array(),
                cell_size_m: p.cell_size_m,
                t60_mid_s: p.t60_mid_s,
                in_solid: p.in_solid,
            })
            .collect(),
    }
}

/// Builds a deterministic [`AudioOverlayFrame`] for `spec` at `(playhead, view, rung)` for
/// previewing listener/source rays and probes even when live audio output is off or unavailable.
#[must_use]
pub fn build_scene_audio_overlay(
    spec: &SceneSpec,
    playhead: Time,
    view: &ViewSpec,
    rung: QualityRung,
    include_rays: bool,
    include_probes: bool,
) -> AudioOverlayFrame {
    if !include_rays && !include_probes {
        return AudioOverlayFrame::default();
    }
    let effective_rung = if rung == QualityRung::R0 {
        if include_probes { QualityRung::R3 } else { QualityRung::R2 }
    } else {
        rung
    };
    let mut dcfg = live_direct_config(cav_audio::SAMPLE_RATE_HZ);
    dcfg.rung = effective_rung;
    let Ok(mut model) = DirectModel::try_new(dcfg) else {
        return AudioOverlayFrame::default();
    };
    let listener = listener_pose_of_view(view);
    let Ok((sources, poses, env_metas)) = scene_sources_poses_and_env(spec, None, listener.position) else {
        return AudioOverlayFrame::default();
    };
    if matches!(effective_rung, QualityRung::R2 | QualityRung::R3 | QualityRung::R4) {
        let world = scene_acoustic_world_with_fallback(spec, listener.position, &poses).map(|w| {
            if matches!(effective_rung, QualityRung::R3 | QualityRung::R4) {
                Arc::new((*w).clone().with_built_coarse_normals())
            } else {
                w
            }
        });
        model.set_world(world);
        if include_probes || matches!(effective_rung, QualityRung::R3 | QualityRung::R4) {
            let _ = model.build_probe_field(&Aabb::new(listener.position, listener.position), 1);
        }
    }
    let snap = model.build_debug_overlay(
        &sources,
        listener,
        |src| resolve_overlay_source_pose(src, listener, &poses, playhead, &env_metas),
        |id| {
            let idx = id as usize;
            if idx < poses.len() { poses.pose(idx, playhead) } else { Pose::at(Vec3::ZERO) }
        },
        include_rays,
        include_probes,
    );
    overlay_frame_of_snapshot(&snap)
}

/// UI-thread feed controller paired with an [`AudioCallbackWorker`].
pub struct LiveAudioFeed {
    tx: Sender<AudioControlMessage>,
    reclaim_rx: Receiver<Box<AudioRenderer>>,
    reclaim_audifier_rx: Receiver<Box<Audifier>>,
    cursor: Arc<SharedAudioCursor>,
    ctrl: SceneAudioController,
    reclaimed_renderers: u64,
}

impl LiveAudioFeed {
    /// Current scene-voice epoch (`0` before the first scene is installed, increments only when
    /// `SoundSource`s change).
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.ctrl.epoch()
    }

    /// Total retired [`AudioRenderer`] instances reclaimed and dropped on the UI thread.
    #[must_use]
    pub const fn reclaimed_renderers(&self) -> u64 {
        self.reclaimed_renderers
    }

    /// Active propagation quality rung (`R1`, `R2`, `R3` or `R4`).
    #[must_use]
    pub const fn rung(&self) -> QualityRung {
        self.ctrl.rung()
    }

    /// Switches the active propagation quality rung (`R1`, `R2`, `R3` or `R4`), triggering an
    /// [`AcousticWorld`] refresh on the next [`Self::sync_frame`] when moving to `R2`–`R4`.
    pub fn set_rung(&mut self, rung: QualityRung) {
        self.ctrl.set_rung(rung);
    }

    /// Active playback output mode (`Headphones` or `Speakers`).
    #[must_use]
    pub const fn output_mode(&self) -> AudioOutputMode {
        self.ctrl.output_mode()
    }

    /// Switches playback output mode (`Headphones` or `Speakers`).
    pub fn set_output_mode(&mut self, mode: AudioOutputMode) {
        self.ctrl.set_output_mode(mode);
    }

    /// Latest per-rung cap and budget evaluation.
    #[must_use]
    pub const fn cap_eval(&self) -> &AudioCapEval {
        self.ctrl.cap_eval()
    }

    /// Overrides the measured observation for over-budget badge testing (`None` restores live
    /// measurements).
    pub fn set_budget_override(&mut self, obs: Option<AudioObservation>) {
        self.ctrl.set_budget_override(obs);
    }

    /// Builds a diagnostic [`AudioOverlayFrame`] from this feed's active [`DirectModel`] and
    /// [`ProbeField`].
    #[must_use]
    pub fn build_overlay_frame(
        &self,
        playhead: Time,
        view: &ViewSpec,
        include_rays: bool,
        include_probes: bool,
    ) -> AudioOverlayFrame {
        self.ctrl.build_overlay_frame(playhead, view, include_rays, include_probes)
    }

    /// Stereo frames pulled by the active epoch on the callback thread (`0` before first pull).
    #[must_use]
    pub fn played_samples(&self) -> u64 {
        if self.cursor.active_epoch.load(Ordering::Acquire) == self.ctrl.epoch() {
            self.cursor.played_samples.load(Ordering::Relaxed)
        } else {
            0
        }
    }

    /// Total late control ticks encountered by the active epoch on the callback thread.
    #[must_use]
    pub fn late_tick_count(&self) -> u64 {
        if self.cursor.active_epoch.load(Ordering::Acquire) == self.ctrl.epoch() {
            self.cursor.late_ticks.load(Ordering::Relaxed)
        } else {
            0
        }
    }

    /// Drains any retired [`AudioRenderer`] and [`Audifier`] allocations returned by the audio
    /// callback so memory is freed on the UI thread.
    pub fn drain_reclaimed(&mut self) {
        while let Ok(retired) = self.reclaim_rx.try_recv() {
            drop(retired);
            self.reclaimed_renderers += 1;
        }
        while let Ok(retired_aud) = self.reclaim_audifier_rx.try_recv() {
            drop(retired_aud);
        }
    }

    /// Updates sonification settings on the dedicated worker [`SonificationBus`].
    pub fn set_sonification(&mut self, settings: SonificationSettings) {
        let _ = self.tx.send(AudioControlMessage::SetSonification(settings));
    }

    /// Triggers one discrete [`EarconKind`] immediately at the worker's live sample cursor.
    pub fn trigger_earcon_now(&mut self, kind: EarconKind, gain: f64, pan: f64) {
        let _ = self.tx.send(AudioControlMessage::TriggerEarconNow { kind, gain, pan });
    }

    /// Installs or clears a prepared [`Audifier`] on the dedicated worker [`SonificationBus`].
    pub fn set_audifier(&mut self, audifier: Option<Audifier>) {
        let _ = self.tx.send(AudioControlMessage::SetAudifier(audifier.map(Box::new)));
    }

    /// Triggers one physical interactive footstep or landing transient on the audio callback thread.
    pub fn trigger_footstep(&mut self, spec: FootstepTransientSpec) {
        let _ = self.tx.send(AudioControlMessage::TriggerFootstep(spec));
    }

    /// Synchronises `spec` (`generation`) and `view` at `(playhead, playing, speed)`, rebuilding
    /// [`AudioRenderer`] on the UI thread **only** when `sources` actually changed (so pose-only
    /// body drags track smoothly through `R1` without resetting phase or delay lines) and queuing
    /// upcoming `1 024`-sample [`TickSnapshot`]s ahead of the worker's next unrendered tick.
    pub fn sync_frame(
        &mut self,
        spec: &SceneSpec,
        generation: u64,
        playhead: Time,
        playing: bool,
        speed: f64,
        view: &ViewSpec,
    ) {
        self.drain_reclaimed();

        if let Some((epoch, rcfg)) = self.ctrl.sync_generation(spec, generation, view) {
            let diffuse_order = self.ctrl.output_mode().diffuse_order_for(self.ctrl.rung());
            if let Ok(renderer) = AudioRenderer::try_with_hrtf_and_ambisonics(
                self.ctrl.sources.clone(),
                rcfg,
                None,
                diffuse_order,
            ) {
                let _ = self
                    .tx
                    .send(AudioControlMessage::InstallRenderer { epoch, renderer: Box::new(renderer) });
            }
        }

        let status = AudioWireStatus {
            active_epoch: self.cursor.active_epoch.load(Ordering::Acquire),
            played_samples: self.cursor.played_samples.load(Ordering::Relaxed),
            next_block_sample: self.cursor.next_block_sample.load(Ordering::Relaxed),
            late_ticks: self.late_tick_count(),
        };
        let epoch = self.ctrl.epoch();
        for snapshot in self.ctrl.collect_pending_snapshots(status, playhead, playing, speed, view) {
            if self.tx.send(AudioControlMessage::Snapshot { epoch, snapshot }).is_err() {
                break;
            }
        }
    }
}

/// Target-neutral `postMessage` wire control feed paired with an isolated
/// [`cav_audio::WorkletAudioEngine`] audio plane (`TASK-S31-09`, no `SharedArrayBuffer`).
pub struct WireAudioFeed {
    ctrl: SceneAudioController,
    cursor: AudioWireStatus,
    pending_sonify_wire: Vec<Vec<u8>>,
}

impl WireAudioFeed {
    /// Constructs a [`WireAudioFeed`] for `sample_rate_hz` (`8 000 ..= 384 000 Hz`) and `rung`.
    ///
    /// # Errors
    /// Returns a descriptive error if `sample_rate_hz` is out of range or `rung` is unsupported.
    pub fn try_new(sample_rate_hz: u32, rung: QualityRung) -> Result<Self, String> {
        if !(8_000..=384_000).contains(&sample_rate_hz) {
            return Err(format!(
                "unsupported audio device sample rate {sample_rate_hz} Hz (expected 8000..=384000 Hz)"
            ));
        }
        let mut dcfg = live_direct_config(sample_rate_hz);
        dcfg.rung = rung;
        let model = DirectModel::try_new(dcfg).map_err(|e| e.to_string())?;
        let clock = SampleClock::try_new(sample_rate_hz, Time::ZERO).map_err(|e| e.to_string())?;
        let init_rcfg = dcfg.render_config();
        Ok(Self {
            ctrl: SceneAudioController::new(
                clock,
                model,
                AudioCaps::web(),
                AudioQuality::from_rung(rung),
                AudioOutputMode::Headphones,
                init_rcfg.max_echo_taps,
            ),
            cursor: AudioWireStatus::default(),
            pending_sonify_wire: Vec::new(),
        })
    }

    /// Current scene-voice epoch (`0` before the first scene is installed).
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.ctrl.epoch()
    }

    /// Active propagation quality rung (`R1`–`R3`).
    #[must_use]
    pub const fn rung(&self) -> QualityRung {
        self.ctrl.rung()
    }

    /// Switches the active propagation quality rung (`R1`–`R3`).
    pub fn set_rung(&mut self, rung: QualityRung) {
        self.ctrl.set_rung(rung);
    }

    /// Active playback output mode (`Headphones` or `Speakers`).
    #[must_use]
    pub const fn output_mode(&self) -> AudioOutputMode {
        self.ctrl.output_mode()
    }

    /// Switches playback output mode (`Headphones` or `Speakers`).
    pub fn set_output_mode(&mut self, mode: AudioOutputMode) {
        self.ctrl.set_output_mode(mode);
    }

    /// Latest per-rung cap and budget evaluation.
    #[must_use]
    pub const fn cap_eval(&self) -> &AudioCapEval {
        self.ctrl.cap_eval()
    }

    /// Overrides the measured observation for over-budget badge testing.
    pub fn set_budget_override(&mut self, obs: Option<AudioObservation>) {
        self.ctrl.set_budget_override(obs);
    }

    /// Builds a diagnostic [`AudioOverlayFrame`] from this feed's active [`DirectModel`] and
    /// [`ProbeField`].
    #[must_use]
    pub fn build_overlay_frame(
        &self,
        playhead: Time,
        view: &ViewSpec,
        include_rays: bool,
        include_probes: bool,
    ) -> AudioOverlayFrame {
        self.ctrl.build_overlay_frame(playhead, view, include_rays, include_probes)
    }

    /// Stereo frames rendered by the active epoch on the worklet audio plane.
    #[must_use]
    pub const fn played_samples(&self) -> u64 {
        if self.cursor.active_epoch == self.ctrl.epoch() { self.cursor.played_samples } else { 0 }
    }

    /// Total late control ticks encountered by the active epoch on the worklet audio plane.
    #[must_use]
    pub const fn late_tick_count(&self) -> u64 {
        if self.cursor.active_epoch == self.ctrl.epoch() { self.cursor.late_ticks } else { 0 }
    }

    /// Updates the control plane's view of the worklet audio cursor from a decoded status frame.
    pub const fn apply_status(&mut self, status: AudioWireStatus) {
        self.cursor = status;
    }

    /// Decodes and applies one [`AudioWireStatus`] frame received over `MessagePort`.
    ///
    /// # Errors
    /// Returns a descriptive error if `bytes` is not a valid [`AudioWireStatus`] payload.
    pub fn apply_status_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let status = decode_status(bytes).map_err(|e| e.to_string())?;
        self.apply_status(status);
        Ok(())
    }

    /// Queues a [`AudioWireMessage::SetSonification`] message for the worklet audio plane.
    pub fn set_sonification(&mut self, settings: SonificationSettings) {
        if let Ok(bytes) = encode_message(&AudioWireMessage::SetSonification(settings)) {
            self.pending_sonify_wire.push(bytes);
        }
    }

    /// Queues a [`AudioWireMessage::TriggerEarconNow`] message for the worklet audio plane.
    pub fn trigger_earcon_now(&mut self, kind: EarconKind, gain: f64, pan: f64) {
        if let Ok(bytes) = encode_message(&AudioWireMessage::TriggerEarconNow { kind, gain, pan }) {
            self.pending_sonify_wire.push(bytes);
        }
    }

    /// Queues a [`AudioWireMessage::SetAudifier`] message for the worklet audio plane.
    pub fn set_audifier(&mut self, audifier: Option<Audifier>) {
        if let Ok(bytes) = encode_message(&AudioWireMessage::SetAudifier(audifier.map(Box::new))) {
            self.pending_sonify_wire.push(bytes);
        }
    }

    /// Queues a [`AudioWireMessage::TriggerFootstep`] message for the worklet audio plane.
    pub fn trigger_footstep(&mut self, spec: FootstepTransientSpec) {
        if let Ok(bytes) = encode_message(&AudioWireMessage::TriggerFootstep(spec)) {
            self.pending_sonify_wire.push(bytes);
        }
    }

    /// Encodes all wire messages (`InstallScene` if sources changed, queued sonification messages,
    /// plus due lookahead `Snapshot`s) ready to be transferred to the `AudioWorklet` via `postMessage`.
    pub fn collect_frame_messages(
        &mut self,
        spec: &SceneSpec,
        generation: u64,
        playhead: Time,
        playing: bool,
        speed: f64,
        view: &ViewSpec,
    ) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        out.append(&mut self.pending_sonify_wire);
        if let Some((epoch, mut rcfg)) = self.ctrl.sync_generation(spec, generation, view) {
            rcfg.threads = 1;
            let diffuse_order = self.ctrl.output_mode().diffuse_order_for(self.ctrl.rung());
            if let Ok(bytes) = encode_message(&AudioWireMessage::InstallScene {
                epoch,
                config: rcfg,
                diffuse_order,
                sources: self.ctrl.sources.clone(),
            }) {
                out.push(bytes);
            }
        }
        let epoch = self.ctrl.epoch();
        for snapshot in self.ctrl.collect_pending_snapshots(self.cursor, playhead, playing, speed, view) {
            if let Ok(bytes) =
                encode_message(&AudioWireMessage::Snapshot { epoch, snapshot: Box::new(snapshot) })
            {
                out.push(bytes);
            }
        }
        out
    }
}

/// Real-time callback worker owning the active [`AudioRenderer`] exclusively with zero mutexes and
/// zero steady-state allocations.
pub struct AudioCallbackWorker {
    rx: Receiver<AudioControlMessage>,
    reclaim_tx: SyncSender<Box<AudioRenderer>>,
    reclaim_audifier_tx: SyncSender<Box<Audifier>>,
    renderer: Box<AudioRenderer>,
    sonify_bus: SonificationBus,
    transient_mixer: TransientMixer,
    epoch: u64,
    master_gain: f64,
    world_scratch: Vec<StereoFrame>,
    sonify_scratch: Vec<StereoFrame>,
    scratch: Vec<StereoFrame>,
    played_samples_local: u64,
    cursor: Arc<SharedAudioCursor>,
    channels: usize,
}

impl AudioCallbackWorker {
    /// Device channel count (`>= 1`).
    #[must_use]
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// Active scene-voice epoch installed on the worker.
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Number of future [`TickSnapshot`]s currently queued in the worker's [`AudioRenderer`].
    #[must_use]
    pub fn snapshots_pending(&self) -> usize {
        self.renderer.snapshots_pending()
    }

    /// Number of queued/active earcons currently held on the worker's [`SonificationBus`].
    #[must_use]
    pub fn sonification_earcon_count(&self) -> usize {
        self.sonify_bus.earcons().event_count()
    }

    /// Pulls `frame_count` stereo frames from [`AudioRenderer`] after draining any non-blocking
    /// [`AudioControlMessage`]s.
    pub fn pull_frames(&mut self, frame_count: usize) -> (&[StereoFrame], f64) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                AudioControlMessage::InstallRenderer { epoch, renderer } => {
                    let retired = std::mem::replace(&mut self.renderer, renderer);
                    let _ = self.reclaim_tx.try_send(retired);
                    self.epoch = epoch;
                    self.played_samples_local = 0;
                    self.cursor.played_samples.store(0, Ordering::Relaxed);
                    self.cursor.next_block_sample.store(self.renderer.next_block_sample(), Ordering::Relaxed);
                    self.cursor.late_ticks.store(self.renderer.late_tick_count(), Ordering::Relaxed);
                    self.cursor.active_epoch.store(epoch, Ordering::Release);
                }
                AudioControlMessage::Snapshot { epoch, snapshot } => {
                    if epoch == self.epoch {
                        self.renderer.submit_snapshot(snapshot);
                    }
                }
                AudioControlMessage::SetMasterGain(g) => {
                    if g.is_finite() && g >= 0.0 {
                        self.master_gain = g;
                    }
                }
                AudioControlMessage::SetSonification(settings) => {
                    let _ = self.sonify_bus.apply_settings(settings);
                }
                AudioControlMessage::TriggerEarconNow { kind, gain, pan } => {
                    let _ = self.sonify_bus.trigger_earcon_now(kind, gain, pan);
                }
                AudioControlMessage::SetAudifier(audifier) => {
                    if let Some(retired_aud) = self.sonify_bus.replace_audifier(audifier.map(|b| *b)) {
                        let _ = self.reclaim_audifier_tx.try_send(Box::new(retired_aud));
                    }
                }
                AudioControlMessage::TriggerFootstep(spec) => {
                    self.transient_mixer.trigger(&spec);
                }
            }
        }
        if frame_count > self.scratch.len() {
            self.scratch.resize(frame_count, StereoFrame::ZERO);
            self.world_scratch.resize(frame_count, StereoFrame::ZERO);
            self.sonify_scratch.resize(frame_count, StereoFrame::ZERO);
        }
        let world_buf = &mut self.world_scratch[..frame_count];
        self.renderer.render_callback(world_buf);
        self.transient_mixer.render_add(world_buf);
        let out_buf = &mut self.scratch[..frame_count];
        if self.sonify_bus.is_active() {
            let sonify_buf = &mut self.sonify_scratch[..frame_count];
            self.sonify_bus.render_callback(sonify_buf);
            self.sonify_bus.prune_completed_earcons();
            SonificationBus::mix_with_world_for_dac(world_buf, sonify_buf, out_buf);
        } else {
            out_buf.copy_from_slice(world_buf);
        }
        self.played_samples_local = self.played_samples_local.saturating_add(frame_count as u64);
        self.cursor.played_samples.store(self.played_samples_local, Ordering::Relaxed);
        self.cursor.next_block_sample.store(self.renderer.next_block_sample(), Ordering::Relaxed);
        self.cursor.late_ticks.store(self.renderer.late_tick_count(), Ordering::Relaxed);
        self.cursor.active_epoch.store(self.epoch, Ordering::Release);
        (out_buf, self.master_gain)
    }
}

/// Constructs a linked `(LiveAudioFeed, AudioCallbackWorker)` pair for `sample_rate_hz` and
/// `channels` at [`QualityRung::R1`].
///
/// # Errors
/// Returns a descriptive error if `sample_rate_hz` or `channels` is invalid.
pub fn new_live_audio_pair(
    sample_rate_hz: u32,
    channels: u16,
) -> Result<(LiveAudioFeed, AudioCallbackWorker), String> {
    new_live_audio_pair_with_rung(sample_rate_hz, channels, QualityRung::R1)
}

/// Constructs a linked `(LiveAudioFeed, AudioCallbackWorker)` pair for `sample_rate_hz`,
/// `channels` and `rung` (`R1` or `R2`).
///
/// # Errors
/// Returns a descriptive error if `sample_rate_hz` or `channels` is invalid.
pub fn new_live_audio_pair_with_rung(
    sample_rate_hz: u32,
    channels: u16,
    rung: QualityRung,
) -> Result<(LiveAudioFeed, AudioCallbackWorker), String> {
    new_live_audio_pair_with_mode(sample_rate_hz, channels, rung, AudioOutputMode::Headphones)
}

/// Constructs a linked `(LiveAudioFeed, AudioCallbackWorker)` pair for `sample_rate_hz`,
/// `channels`, `rung`, and `output_mode` (`Headphones` or `Speakers`).
///
/// # Errors
/// Returns a descriptive error if `sample_rate_hz` or `channels` is invalid.
pub fn new_live_audio_pair_with_mode(
    sample_rate_hz: u32,
    channels: u16,
    rung: QualityRung,
    output_mode: AudioOutputMode,
) -> Result<(LiveAudioFeed, AudioCallbackWorker), String> {
    if channels == 0 {
        return Err("audio output device reported 0 channels".to_owned());
    }
    if !(8_000..=384_000).contains(&sample_rate_hz) {
        return Err(format!(
            "unsupported audio device sample rate {sample_rate_hz} Hz (expected 8000..=384000 Hz)"
        ));
    }
    let mut dcfg = live_direct_config(sample_rate_hz);
    dcfg.rung = rung;
    dcfg.spatial_mode = output_mode.spatial_mode_for(rung, sample_rate_hz);
    let model = DirectModel::try_new(dcfg).map_err(|e| e.to_string())?;
    let clock = SampleClock::try_new(sample_rate_hz, Time::ZERO).map_err(|e| e.to_string())?;
    let mut init_rcfg = dcfg.render_config();
    init_rcfg.track_late_ticks = true;
    init_rcfg.pre_roll_sources = false;
    let renderer = Box::new(AudioRenderer::try_new(Vec::new(), init_rcfg).map_err(|e| e.to_string())?);

    let (tx, rx) = mpsc::channel::<AudioControlMessage>();
    let (reclaim_tx, reclaim_rx) = mpsc::sync_channel::<Box<AudioRenderer>>(RECLAIM_RING_CAP);
    let (reclaim_audifier_tx, reclaim_audifier_rx) = mpsc::sync_channel::<Box<Audifier>>(RECLAIM_RING_CAP);
    let cursor = Arc::new(SharedAudioCursor::default());

    let feed = LiveAudioFeed {
        tx,
        reclaim_rx,
        reclaim_audifier_rx,
        cursor: Arc::clone(&cursor),
        ctrl: SceneAudioController::new(
            clock,
            model,
            AudioCaps::desktop(),
            AudioQuality::from_rung(rung),
            output_mode,
            init_rcfg.max_echo_taps,
        ),
        reclaimed_renderers: 0,
    };
    let sonify_bus = SonificationBus::try_new_preallocated(sample_rate_hz).map_err(|e| e.to_string())?;
    let transient_mixer = TransientMixer::try_new(sample_rate_hz).map_err(|e| e.to_string())?;
    let worker = AudioCallbackWorker {
        rx,
        reclaim_tx,
        reclaim_audifier_tx,
        renderer,
        sonify_bus,
        transient_mixer,
        epoch: 0,
        master_gain: 1.0,
        world_scratch: vec![StereoFrame::ZERO; 4_096],
        sonify_scratch: vec![StereoFrame::ZERO; 4_096],
        scratch: vec![StereoFrame::ZERO; 4_096],
        played_samples_local: 0,
        cursor,
        channels: usize::from(channels),
    };
    Ok((feed, worker))
}

/// Listener world-frame [`Pose`] (`x` east, `y` north, `z` up, metres; `+X` right ear, `+Y`
/// forward gaze, `+Z` up) extracted from a viewport's [`ViewSpec`].
#[must_use]
pub fn listener_pose_of_view(view: &ViewSpec) -> Pose {
    let (to_eye, right, up) = view.basis();
    let eye = [
        view.target[0] + view.distance * to_eye[0],
        view.target[1] + view.distance * to_eye[1],
        view.target[2] + view.distance * to_eye[2],
    ];
    listener_pose_from_camera_basis(eye, to_eye, right, up)
}

/// Compiles `spec` into deterministic `R1` [`SoundSource`]s (non-tree dynamic bodies, explicit
/// scene emitters, automatic environmental soundscape sources, and glowing world pieces, capped at
/// [`MAX_SOURCES`]) and the scene's exact body [`Poses`].
///
/// # Errors
/// Returns a descriptive error if `spec.resolved()` or `Poses::try_new` refuses an invalid scene.
pub fn scene_sources_and_poses(spec: &SceneSpec) -> Result<(Vec<SoundSource>, Poses), String> {
    let listener_pos = listener_pose_of_view(&ViewSpec::home(spec)).position;
    let (sources, poses, _) = scene_sources_poses_and_env(spec, None, listener_pos)?;
    Ok((sources, poses))
}

/// Compiles `spec` into scene [`SoundSource`]s plus bounded, listener-anchored environmental
/// soundscape metadata ([`EnvClusterMeta`]).
///
/// # Errors
/// Returns a descriptive error if `spec.resolved()` or `Poses::try_new` refuses an invalid scene.
pub fn scene_sources_poses_and_env(
    spec: &SceneSpec,
    world: Option<&cav_sim::world::World>,
    listener_pos: Vec3,
) -> Result<(Vec<SoundSource>, Poses, Vec<EnvClusterMeta>), String> {
    let resolved = spec.resolved()?;
    let poses = Poses::try_new(&resolved)?;
    let (base_sources, glow_sources, explicit_world_positions, covered_bodies, env_base_id) =
        build_static_scene_sources(&resolved);
    let env_ctx = EnvSceneContext::build(&resolved, world, &poses, &covered_bodies);
    let (env_sources, mut env_metas) =
        env_ctx.select_environmental_plan(world, listener_pos, env_base_id, &explicit_world_positions);
    let sources = assemble_scene_sources(&base_sources, &glow_sources, env_sources);
    env_metas.retain(|m| sources.iter().any(|s| s.id() == m.id));

    Ok((sources, poses, env_metas))
}

fn resolve_overlay_source_pose(
    src: &SoundSource,
    listener: Pose,
    poses: &Poses,
    playhead: Time,
    env_metas: &[EnvClusterMeta],
) -> Pose {
    if let Some(meta) = env_metas.iter().find(|m| m.id == src.id()) {
        match meta.kind {
            EnvEmitterKind::Wind | EnvEmitterKind::Rain => {
                return Pose::at(listener.position + meta.anchor_pos);
            }
            EnvEmitterKind::MovingAero => {
                if let Some(b_idx) = meta.body_idx
                    && b_idx < poses.len()
                {
                    return poses.pose(b_idx, playhead);
                }
            }
            _ => {}
        }
    }
    match src.attachment() {
        SourceAttachment::World(p) => p,
        SourceAttachment::Body(id) | SourceAttachment::Emitter(id) => {
            let idx = id as usize;
            if idx < poses.len() { poses.pose(idx, playhead) } else { Pose::at(Vec3::ZERO) }
        }
    }
}

fn build_static_scene_sources(
    resolved: &SceneSpec,
) -> (Vec<SoundSource>, Vec<SoundSource>, Vec<Vec3>, std::collections::BTreeSet<usize>, u64) {
    let mut base_sources = Vec::new();
    let mut glow_sources = Vec::new();

    let mut covered_bodies = std::collections::BTreeSet::new();
    let mut explicit_world_positions = Vec::new();
    for emitter in &resolved.emitters {
        match &emitter.placement {
            EmitterPlacement::Body { body } => {
                if let Some(b_idx) = resolved.bodies.iter().position(|b| b.label == *body) {
                    covered_bodies.insert(b_idx);
                }
            }
            EmitterPlacement::World { position } => {
                explicit_world_positions.push(Vec3::from_array(*position));
            }
        }
    }

    for (idx, body) in resolved.bodies.iter().enumerate() {
        if base_sources.len() >= MAX_SOURCES {
            break;
        }
        if covered_bodies.contains(&idx)
            || body.tree.is_some()
            || (resolved.world.is_some()
                && resolved.emitters.is_empty()
                && !matches!(body.motion, cav_sim::Motion::Static { .. }))
        {
            continue;
        }
        // Bounded acoustic power in [1.0e-3, 4.0e-2] W so 1 .. 200 m propagation sits cleanly
        // inside 24-bit / f32 dynamic range without full-scale clipping.
        let mass_kg = if body.mass.is_finite() && body.mass > 0.0 { body.mass } else { 1.0 };
        let total_watts = (1.0e-3 * (1.0 + mass_kg.sqrt())).min(0.04);
        let f0 = 220.0 + 55.0 * ((idx % 8) as f64);
        let partials = vec![
            TonePartial { frequency_hz: f0, phase_turns: 0.0, weight: 0.40 },
            TonePartial { frequency_hz: 2.0 * f0, phase_turns: 0.125, weight: 0.30 },
            TonePartial { frequency_hz: 4.0 * f0, phase_turns: 0.25, weight: 0.18 },
            TonePartial { frequency_hz: 10.0 * f0, phase_turns: 0.375, weight: 0.12 },
        ];
        let mut ear_bands = [0.0; EAR_BANDS];
        for p in &partials {
            let b = SoundSource::octave_band_for_hz(p.frequency_hz);
            ear_bands[b] += total_watts * p.weight;
        }
        if let Ok(src) = SoundSource::try_new(
            SourceId(idx as u64),
            SourceAttachment::Body(idx as u64),
            ear_bands,
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::MultiTone { partials },
        ) {
            base_sources.push(src);
        }
    }

    let emitter_base_id = (resolved.bodies.len() as u64)
        .saturating_add(resolved.world.as_ref().map_or(0, |w| w.pieces.len() as u64));
    for (e_idx, emitter) in resolved.emitters.iter().enumerate() {
        if base_sources.len() >= MAX_SOURCES {
            break;
        }
        let src_id = SourceId(emitter_base_id.saturating_add(e_idx as u64));
        if let Ok(src) = compile_emitter_source(src_id, emitter, &resolved.bodies, None) {
            base_sources.push(src);
        }
    }

    let env_base_id = emitter_base_id.saturating_add(resolved.emitters.len() as u64);

    if let Some(world) = &resolved.world {
        let base_id = resolved.bodies.len() as u64;
        for (p_idx, piece) in world.pieces.iter().enumerate() {
            if base_sources.len() + glow_sources.len() >= MAX_SOURCES {
                break;
            }
            if !world.materials.get(piece.material).is_some_and(|m| m.glow.is_some()) {
                continue;
            }
            let centre = match &piece.kind {
                cav_sim::world::PieceKind::Box { centre, .. } => Vec3::new(centre[0], centre[1], centre[2]),
                cav_sim::world::PieceKind::Terrain { .. } => continue,
            };
            if explicit_world_positions.iter().any(|&p| (p - centre).length() <= 1.0) {
                continue;
            }
            let f0 = 330.0 + 40.0 * ((p_idx % 6) as f64);
            if let Ok(src) = SoundSource::tone(
                SourceId(base_id + (p_idx as u64)),
                SourceAttachment::World(Pose::at(centre)),
                f0,
                0.005,
            ) {
                glow_sources.push(src);
            }
        }
    }

    (base_sources, glow_sources, explicit_world_positions, covered_bodies, env_base_id)
}

fn assemble_scene_sources(
    base_sources: &[SoundSource],
    glow_sources: &[SoundSource],
    env_sources: Vec<SoundSource>,
) -> Vec<SoundSource> {
    let mut sources =
        Vec::with_capacity((base_sources.len() + glow_sources.len() + env_sources.len()).min(MAX_SOURCES));
    sources.extend(base_sources.iter().take(MAX_SOURCES).cloned());
    let glow_cap = MAX_SOURCES.saturating_sub(env_sources.len().min(MAX_ENV_SOURCES));
    for g in glow_sources {
        if sources.len() >= glow_cap {
            break;
        }
        sources.push(g.clone());
    }
    for src in env_sources {
        if sources.len() >= MAX_SOURCES {
            break;
        }
        sources.push(src);
    }
    sources
}

/// Compiles a scene [`SoundEmitterSpec`] into a physical [`SoundSource`].
///
/// # Errors
/// Returns a descriptive error string if the emitter references an unknown body or invalid audio
/// parameters.
pub fn compile_emitter_source(
    id: SourceId,
    emitter: &SoundEmitterSpec,
    bodies: &[cav_sim::BodySpec],
    registry: Option<&SampleRegistry>,
) -> Result<SoundSource, String> {
    let attachment = match &emitter.placement {
        EmitterPlacement::World { position } => {
            SourceAttachment::World(Pose::at(Vec3::from_array(*position)))
        }
        EmitterPlacement::Body { body } => {
            let b_idx = bodies
                .iter()
                .position(|b| b.label == *body)
                .ok_or_else(|| format!("emitter `{}`: unknown body `{body}`", emitter.label))?;
            SourceAttachment::Body(b_idx as u64)
        }
    };
    let directivity = match emitter.directivity {
        EmitterDirectivity::Monopole => Directivity::Monopole,
        EmitterDirectivity::Dipole { weight, axis } => {
            Directivity::Dipole { weight, axis: Vec3::from_array(axis) }
        }
        EmitterDirectivity::Cardioid { axis } => Directivity::Cardioid { axis: Vec3::from_array(axis) },
    };
    let gain_law = match emitter.gain_law {
        EmitterGainLaw::FreeField => GainLaw::FreeField,
        EmitterGainLaw::GroundPlane => GainLaw::GroundPlane,
    };

    let src = match &emitter.kind {
        SoundEmitterKind::Tone { frequency_hz, phase_turns } => {
            let ear_bands = if let Some(explicit) = emitter.band_power_w {
                explicit
            } else if *frequency_hz < cav_audio::EAR_BAND_MIN_HZ && emitter.infra_power_w.is_none() {
                [0.0; EAR_BANDS]
            } else {
                let mut bands = [0.0; EAR_BANDS];
                bands[SoundSource::octave_band_for_hz(*frequency_hz)] = emitter.power_w;
                bands
            };
            SoundSource::try_new(
                id,
                attachment,
                ear_bands,
                emitter.effective_infra_power_w(),
                directivity,
                gain_law,
                Generator::Tone { frequency_hz: *frequency_hz, phase_turns: *phase_turns },
            )
            .map_err(|e| e.to_string())?
        }
        SoundEmitterKind::BandNoise { seed } => {
            let ear_bands = emitter.band_power_w.unwrap_or([emitter.power_w / (EAR_BANDS as f64); EAR_BANDS]);
            SoundSource::try_new(
                id,
                attachment,
                ear_bands,
                emitter.effective_infra_power_w(),
                directivity,
                gain_law,
                Generator::BandNoise { seed: *seed },
            )
            .map_err(|e| e.to_string())?
        }
        SoundEmitterKind::Engine { rpm, cylinders, four_stroke, load, is_electric, phase_turns } => {
            let src = SoundSource::from_vehicle_engine(
                id,
                attachment,
                &VehicleEngineSpec {
                    rpm: *rpm,
                    cylinders: *cylinders,
                    four_stroke: *four_stroke,
                    load: *load,
                    rated_acoustic_power_w: emitter.power_w,
                    is_electric: *is_electric,
                    phase_turns: *phase_turns,
                },
            )
            .map_err(|e| e.to_string())?
            .with_radiation(directivity, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())?
            } else {
                src
            }
        }
        SoundEmitterKind::Tyre { speed_m_s, scrub_speed_m_s, wheel_count, road_texture, seed } => {
            let src = SoundSource::from_vehicle_tyres(
                id,
                attachment,
                &VehicleTyreSpec {
                    speed_m_s: *speed_m_s,
                    scrub_speed_m_s: *scrub_speed_m_s,
                    wheel_count: *wheel_count,
                    reference_power_w: emitter.power_w,
                    road_texture: *road_texture,
                    speed_exponent: DEFAULT_TYRE_SPEED_EXPONENT,
                    seed: *seed,
                },
            )
            .map_err(|e| e.to_string())?
            .with_radiation(directivity, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())?
            } else {
                src
            }
        }
        SoundEmitterKind::Wind { mean_speed_m_s, u_star_m_s, seed } => {
            let src = SoundSource::from_wind_speed(
                id,
                attachment,
                &WindNoiseSpec {
                    mean_speed_m_s: *mean_speed_m_s,
                    u_star_m_s: *u_star_m_s,
                    reference_power_at_10m_s_w: emitter.power_w,
                    seed: *seed,
                },
            )
            .map_err(|e| e.to_string())?
            .with_radiation(directivity, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())?
            } else {
                src
            }
        }
        SoundEmitterKind::Sample { id: sample_id, start_sample, looping } => {
            if let Some(reg) = registry {
                let src = reg
                    .build_sound_source(
                        sample_id,
                        id,
                        attachment,
                        emitter.band_power_w,
                        directivity,
                        gain_law,
                        *start_sample,
                        *looping,
                    )
                    .map_err(|e| e.to_string())?;
                if let Some(explicit) = emitter.infra_power_w {
                    src.with_infra_power_watts(explicit).map_err(|e| e.to_string())?
                } else {
                    src
                }
            } else {
                SoundSource::try_new(
                    id,
                    attachment,
                    [0.0; EAR_BANDS],
                    emitter.effective_infra_power_w(),
                    directivity,
                    gain_law,
                    Generator::Silence,
                )
                .map_err(|e| e.to_string())?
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
            let src = SoundSource::from_aeolian(
                id,
                attachment,
                &AeolianSpec {
                    diameter_m: *diameter_m,
                    span_m: *span_m,
                    flow_velocity_m_s: Vec3::from_array(*flow_velocity_m_s),
                    axis: Vec3::from_array(*axis),
                    strouhal: *strouhal,
                    lift_rms_coeff: *lift_rms_coeff,
                    ..AeolianSpec::default()
                },
            )
            .map_err(|e| e.to_string())?;
            let eff_dir = if emitter.directivity == EmitterDirectivity::Monopole {
                src.directivity()
            } else {
                directivity
            };
            let src = src.with_radiation(eff_dir, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())?
            } else {
                src
            }
        }
        SoundEmitterKind::Foliage { wind_speed_m_s, leaf_area_m2, seed } => {
            let src = SoundSource::from_foliage_wind(
                id,
                attachment,
                &FoliageWindSpec {
                    wind_speed_m_s: *wind_speed_m_s,
                    leaf_area_m2: *leaf_area_m2,
                    seed: *seed,
                    ..FoliageWindSpec::default()
                },
            )
            .map_err(|e| e.to_string())?
            .with_radiation(directivity, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())?
            } else {
                src
            }
        }
        SoundEmitterKind::BluffBody {
            flow_speed_m_s,
            characteristic_width_m,
            frontal_area_m2,
            strouhal,
            seed,
        } => {
            let src = SoundSource::from_bluff_body_flow(
                id,
                attachment,
                &BluffBodyFlowSpec {
                    flow_speed_m_s: *flow_speed_m_s,
                    characteristic_width_m: *characteristic_width_m,
                    frontal_area_m2: *frontal_area_m2,
                    strouhal: *strouhal,
                    seed: *seed,
                    ..BluffBodyFlowSpec::default()
                },
            )
            .map_err(|e| e.to_string())?
            .with_radiation(directivity, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())?
            } else {
                src
            }
        }
        SoundEmitterKind::Fan {
            fan_type,
            flow_rate_m3_s,
            pressure_rise_pa,
            rpm,
            blades,
            is_passive_vent,
            specific_power_offset_db,
            seed,
        } => {
            let ft = match fan_type {
                FanTypeSpec::CentrifugalBackward => FanType::CentrifugalBackward,
                FanTypeSpec::CentrifugalForward => FanType::CentrifugalForward,
                FanTypeSpec::VaneAxial => FanType::VaneAxial,
                FanTypeSpec::TubeAxial => FanType::TubeAxial,
                FanTypeSpec::PropellerVent => FanType::PropellerVent,
            };
            let src = SoundSource::from_fan_vent(
                id,
                attachment,
                &FanNoiseSpec {
                    fan_type: ft,
                    flow_rate_m3_s: *flow_rate_m3_s,
                    pressure_rise_pa: *pressure_rise_pa,
                    rpm: *rpm,
                    blades: *blades,
                    is_passive_vent: *is_passive_vent,
                    specific_power_offset_db: *specific_power_offset_db,
                    seed: *seed,
                    ..FanNoiseSpec::default()
                },
            )
            .map_err(|e| e.to_string())?
            .with_radiation(directivity, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())?
            } else {
                src
            }
        }
        SoundEmitterKind::Proudman {
            turbulent_velocity_m_s,
            length_scale_m,
            volume_m3,
            alpha_epsilon,
            seed,
        } => {
            let src = SoundSource::from_proudman_turbulence(
                id,
                attachment,
                &ProudmanSpec {
                    turbulent_velocity_m_s: *turbulent_velocity_m_s,
                    length_scale_m: *length_scale_m,
                    volume_m3: *volume_m3,
                    alpha_epsilon: *alpha_epsilon,
                    seed: *seed,
                    ..ProudmanSpec::default()
                },
            )
            .map_err(|e| e.to_string())?
            .with_radiation(directivity, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())?
            } else {
                src
            }
        }
    };
    Ok(src)
}

/// Converts a [`cav_sim::materials::MaterialSpec`] into a validated [`AcousticMaterial`].
#[must_use]
pub fn acoustic_material_of_spec(mat: &cav_sim::materials::MaterialSpec) -> AcousticMaterial {
    AcousticMaterial::try_new(
        mat.density.clamp(0.0, MAX_SLAB_DENSITY_KG_M3),
        mat.young,
        mat.poisson,
        mat.effective_absorption(),
        mat.effective_scattering(),
        mat.effective_loss_factor(),
        mat.effective_max_tl_db(),
    )
    .unwrap_or_else(|_| AcousticWorld::default_concrete_material())
}

/// Builds an [`AcousticWorld`] from `spec`'s static voxel world (overlapping `focus`, or the
/// world's entire extent when `None`) and any voxelisable dynamic rigid bodies (`TASK-S31-05`).
///
/// # Errors
/// Returns a descriptive error if `spec.resolved()` or static world voxelisation fails.
pub fn scene_acoustic_world(spec: &SceneSpec, focus: Option<&Aabb>) -> Result<Arc<AcousticWorld>, String> {
    scene_acoustic_world_with_env_world(spec, None, focus)
}

fn scene_acoustic_world_with_env_world(
    spec: &SceneSpec,
    cached_world: Option<&cav_sim::world::World>,
    focus: Option<&Aabb>,
) -> Result<Arc<AcousticWorld>, String> {
    let resolved = spec.resolved()?;
    let mut acoustic = if let Some(world_spec) = &resolved.world {
        let owned;
        let world = match cached_world {
            Some(w) => w,
            None => {
                owned = cav_sim::world::World::new(world_spec);
                &owned
            }
        };
        let (occ, chunks) = world.voxelise_for_occupancy(focus, cav_sim::world::MAX_ACOUSTIC_CHUNKS)?;
        let mats: Vec<AcousticMaterial> =
            world_spec.materials.iter().map(acoustic_material_of_spec).collect();
        AcousticWorld::try_from_static(
            Some(Arc::new(occ)),
            mats,
            chunks,
            AcousticWorld::default_concrete_material(),
        )
        .map_err(|e| e.to_string())?
    } else {
        AcousticWorld::empty()
    };

    let mut body_occluders = Vec::new();
    for (idx, body) in resolved.bodies.iter().enumerate() {
        if body_occluders.len() >= MAX_DYNAMIC_BODY_OCCLUDERS {
            break;
        }
        let Some(shape) = &body.shape else {
            continue;
        };
        let Ok(tree) = shape.tree(body.mass, &resolved.materials) else {
            continue;
        };
        let mat = shape
            .palette()
            .first()
            .and_then(|label| cav_sim::materials::find(&resolved.materials, label))
            .map_or_else(AcousticWorld::default_concrete_material, acoustic_material_of_spec);
        let occ = Arc::new(cav_core::voxel::ray::Occupancy::of_tree(&tree));
        body_occluders.push(BodyOccluder::new(idx as u64, occ, mat));
    }
    if !body_occluders.is_empty() {
        acoustic = acoustic.with_bodies(body_occluders);
    }
    Ok(Arc::new(acoustic))
}

fn scene_acoustic_world_with_fallback(
    spec: &SceneSpec,
    listener_pos: Vec3,
    poses: &Poses,
) -> Option<Arc<AcousticWorld>> {
    scene_acoustic_world_with_fallback_cached(spec, None, listener_pos, poses)
}

fn scene_acoustic_world_with_fallback_cached(
    spec: &SceneSpec,
    cached_world: Option<&cav_sim::world::World>,
    listener_pos: Vec3,
    poses: &Poses,
) -> Option<Arc<AcousticWorld>> {
    if let Ok(world) = scene_acoustic_world_with_env_world(spec, cached_world, None) {
        return Some(world);
    }
    let mut lo = listener_pos;
    let mut hi = listener_pos;
    for i in 0..poses.len() {
        let p = poses.pose(i, Time::ZERO).position;
        lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
        hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
    }
    let pad = Vec3::new(32.0, 32.0, 32.0);
    let focus = Aabb::new(lo - pad, hi + pad);
    scene_acoustic_world_with_env_world(spec, cached_world, Some(&focus)).ok()
}

/// Builds one `R1` or `R2` [`TickSnapshot`] for `tick` on `clock`, evaluating moving body poses
/// and dynamic occluders along the scene timeline `anchor_time + time_rate * t_audio`.
#[must_use]
pub fn build_scene_tick_snapshot(
    model: &DirectModel,
    clock: &SampleClock,
    tick: ControlTick,
    sources: &[SoundSource],
    poses: &Poses,
    (anchor_time, time_rate): (Time, f64),
    listener_pose: Pose,
) -> TickSnapshot {
    build_scene_tick_snapshot_with_env(
        model,
        clock,
        tick,
        sources,
        poses,
        (anchor_time, time_rate),
        listener_pose,
        None,
        None,
        &[],
    )
}

/// Builds one `R1` or `R2` [`TickSnapshot`] including listener-tracking environmental wind/rain
/// poses and real-time gust / roof-occlusion / moving-body modulation.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_scene_tick_snapshot_with_env(
    model: &DirectModel,
    clock: &SampleClock,
    tick: ControlTick,
    sources: &[SoundSource],
    poses: &Poses,
    (anchor_time, time_rate): (Time, f64),
    listener_pose: Pose,
    spec: Option<&SceneSpec>,
    world: Option<&cav_sim::world::World>,
    env_metas: &[EnvClusterMeta],
) -> TickSnapshot {
    let mut snap = build_scene_tick_snapshot_base(
        model,
        clock,
        tick,
        sources,
        poses,
        (anchor_time, time_rate),
        listener_pose,
        env_metas,
    );
    if let Some(spec) = spec
        && !env_metas.is_empty()
    {
        let tick_start_s = clock.sample_seconds(tick.0 * CONTROL_TICK_SAMPLES);
        let scene_t = anchor_time.plus(Time::from_seconds(tick_start_s * time_rate));
        modulate_env_params(
            spec,
            world,
            Some(poses),
            env_metas,
            scene_t,
            listener_pose.position,
            &mut snap.sources,
        );
    }
    snap
}

#[allow(clippy::too_many_arguments)]
fn build_scene_tick_snapshot_with_env_ctx(
    model: &DirectModel,
    clock: &SampleClock,
    tick: ControlTick,
    sources: &[SoundSource],
    poses: &Poses,
    (anchor_time, time_rate): (Time, f64),
    listener_pose: Pose,
    env_ctx: Option<&EnvSceneContext>,
    world: Option<&cav_sim::world::World>,
    roof_cache: &mut RoofOcclusionCache,
    env_metas: &[EnvClusterMeta],
) -> TickSnapshot {
    let mut snap = build_scene_tick_snapshot_base(
        model,
        clock,
        tick,
        sources,
        poses,
        (anchor_time, time_rate),
        listener_pose,
        env_metas,
    );
    if let Some(ctx) = env_ctx
        && !env_metas.is_empty()
    {
        let tick_start_s = clock.sample_seconds(tick.0 * CONTROL_TICK_SAMPLES);
        let scene_t = anchor_time.plus(Time::from_seconds(tick_start_s * time_rate));
        ctx.modulate_env_params_cached(
            world,
            roof_cache,
            Some(poses),
            env_metas,
            (scene_t, listener_pose.position),
            &mut snap.sources,
        );
    }
    snap
}

#[allow(clippy::too_many_arguments)]
fn build_scene_tick_snapshot_base(
    model: &DirectModel,
    clock: &SampleClock,
    tick: ControlTick,
    sources: &[SoundSource],
    poses: &Poses,
    (anchor_time, time_rate): (Time, f64),
    listener_pose: Pose,
    env_metas: &[EnvClusterMeta],
) -> TickSnapshot {
    let body_pose = |id: u64, t_audio: f64| -> Pose {
        let idx = id as usize;
        if idx < poses.len() {
            let scene_t = anchor_time.plus(Time::from_seconds(t_audio * time_rate));
            poses.pose(idx, scene_t)
        } else {
            Pose::at(Vec3::ZERO)
        }
    };
    let (snap, _) = model.build_tick_snapshot_with_bodies(
        clock,
        tick,
        sources,
        |_| listener_pose,
        |src, t_audio| {
            if let Some(meta) = env_metas.iter().find(|m| m.id == src.id()) {
                match meta.kind {
                    EnvEmitterKind::Wind | EnvEmitterKind::Rain => {
                        return Pose::at(listener_pose.position + meta.anchor_pos);
                    }
                    EnvEmitterKind::MovingAero => {
                        if let Some(b_idx) = meta.body_idx {
                            return body_pose(b_idx as u64, t_audio);
                        }
                    }
                    _ => {}
                }
            }
            match src.attachment() {
                SourceAttachment::World(p) => p,
                SourceAttachment::Body(id) | SourceAttachment::Emitter(id) => body_pose(id, t_audio),
            }
        },
        body_pose,
    );
    snap
}

/// Default [`DirectConfig`] adapted to a live device's `sample_rate_hz` (`8 000 ..= 384 000 Hz`).
#[must_use]
pub fn live_direct_config(sample_rate_hz: u32) -> DirectConfig {
    let sr = sample_rate_hz.clamp(8_000, 384_000);
    // Up to 1.0 s of propagation delay, capped at MAX_DELAY_SAMPLES (96 000).
    let max_delay_samples = (sr as usize).min(cav_audio::MAX_DELAY_SAMPLES);
    DirectConfig { sample_rate_hz: sr, max_delay_samples, ..DirectConfig::default() }
}

#[inline]
fn sanitise_sample(x: f64, master_gain: f64) -> f64 {
    let g = if master_gain.is_finite() && master_gain >= 0.0 { master_gain } else { 0.0 };
    let scaled = x * g;
    if scaled.is_finite() { scaled.clamp(-1.0, 1.0) } else { 0.0 }
}

/// Formats rendered [`StereoFrame`]s into an interleaved `f32` hardware device buffer (`1`, `2` or
/// `>= 3` channels), clamping non-finite or out-of-range samples to `[-1.0, 1.0]`.
pub fn write_frames_f32(frames: &[StereoFrame], channels: usize, master_gain: f64, out: &mut [f32]) {
    if channels == 0 {
        out.fill(0.0);
        return;
    }
    for (frame_idx, chunk) in out.chunks_exact_mut(channels).enumerate() {
        let f = frames.get(frame_idx).copied().unwrap_or(StereoFrame::ZERO);
        let l = sanitise_sample(f.left, master_gain) as f32;
        let r = sanitise_sample(f.right, master_gain) as f32;
        if channels == 1 {
            chunk[0] = 0.5 * (l + r);
        } else {
            chunk[0] = l;
            chunk[1] = r;
            for extra in &mut chunk[2..] {
                *extra = 0.0;
            }
        }
    }
}

/// Formats rendered [`StereoFrame`]s into an interleaved `f64` hardware device buffer.
pub fn write_frames_f64(frames: &[StereoFrame], channels: usize, master_gain: f64, out: &mut [f64]) {
    if channels == 0 {
        out.fill(0.0);
        return;
    }
    for (frame_idx, chunk) in out.chunks_exact_mut(channels).enumerate() {
        let f = frames.get(frame_idx).copied().unwrap_or(StereoFrame::ZERO);
        let l = sanitise_sample(f.left, master_gain);
        let r = sanitise_sample(f.right, master_gain);
        if channels == 1 {
            chunk[0] = 0.5 * (l + r);
        } else {
            chunk[0] = l;
            chunk[1] = r;
            for extra in &mut chunk[2..] {
                *extra = 0.0;
            }
        }
    }
}

/// Formats rendered [`StereoFrame`]s into an interleaved signed 16-bit PCM (`i16`) device buffer.
pub fn write_frames_i16(frames: &[StereoFrame], channels: usize, master_gain: f64, out: &mut [i16]) {
    if channels == 0 {
        out.fill(0);
        return;
    }
    let quant = |s: f64| -> i16 { (s * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16 };
    for (frame_idx, chunk) in out.chunks_exact_mut(channels).enumerate() {
        let f = frames.get(frame_idx).copied().unwrap_or(StereoFrame::ZERO);
        let l = sanitise_sample(f.left, master_gain);
        let r = sanitise_sample(f.right, master_gain);
        if channels == 1 {
            chunk[0] = quant(0.5 * (l + r));
        } else {
            chunk[0] = quant(l);
            chunk[1] = quant(r);
            for extra in &mut chunk[2..] {
                *extra = 0;
            }
        }
    }
}

/// Formats rendered [`StereoFrame`]s into an interleaved unsigned 16-bit PCM (`u16`, midpoint
/// `32 768`) device buffer.
pub fn write_frames_u16(frames: &[StereoFrame], channels: usize, master_gain: f64, out: &mut [u16]) {
    if channels == 0 {
        out.fill(32_768);
        return;
    }
    let quant = |s: f64| -> u16 { ((s * 32_767.0) + 32_768.0).round().clamp(0.0, 65_535.0) as u16 };
    for (frame_idx, chunk) in out.chunks_exact_mut(channels).enumerate() {
        let f = frames.get(frame_idx).copied().unwrap_or(StereoFrame::ZERO);
        let l = sanitise_sample(f.left, master_gain);
        let r = sanitise_sample(f.right, master_gain);
        if channels == 1 {
            chunk[0] = quant(0.5 * (l + r));
        } else {
            chunk[0] = quant(l);
            chunk[1] = quant(r);
            for extra in &mut chunk[2..] {
                *extra = 32_768;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_bridge_and_device_buffer_formatters_clamp_and_render_deterministically() {
        let pass = cav_sim::dev::pass();
        let view = ViewSpec::home(&pass);
        let listener = listener_pose_of_view(&view);
        assert!(listener.position.length() > 1.0);

        let (sources, poses) = scene_sources_and_poses(&pass).unwrap();
        assert_eq!(sources.len(), 1);
        let dcfg = live_direct_config(48_000);
        let model = DirectModel::try_new(dcfg).unwrap();
        let clock = SampleClock::default_48k();
        let snap0 = build_scene_tick_snapshot(
            &model,
            &clock,
            ControlTick(0),
            &sources,
            &poses,
            (Time::ZERO, 1.0),
            listener,
        );
        let snap0_again = build_scene_tick_snapshot(
            &model,
            &clock,
            ControlTick(0),
            &sources,
            &poses,
            (Time::ZERO, 1.0),
            listener,
        );
        assert_eq!(snap0, snap0_again, "scene R1 snapshot must be deterministic");

        // Control: advancing scene time on moving `pass` changes the retarded distance and delay.
        let snap_later = build_scene_tick_snapshot(
            &model,
            &clock,
            ControlTick(0),
            &sources,
            &poses,
            (Time::from_seconds(3.0), 1.0),
            listener,
        );
        assert_ne!(snap0.sources[0].delay_samples, snap_later.sources[0].delay_samples);

        // Device buffer formatters: mono downmix, stereo, 6-channel surround, and NaN/clipping safety.
        let frames = [
            StereoFrame::new(0.5, -0.25),
            StereoFrame::new(2.5, -3.0),
            StereoFrame::new(f64::NAN, f64::INFINITY),
        ];
        let mut f32_stereo = [0.0f32; 6];
        write_frames_f32(&frames, 2, 1.0, &mut f32_stereo);
        assert_eq!(f32_stereo, [0.5, -0.25, 1.0, -1.0, 0.0, 0.0]);

        let mut f32_mono = [0.0f32; 3];
        write_frames_f32(&frames, 1, 1.0, &mut f32_mono);
        assert!((f32_mono[0] - 0.125).abs() < 1.0e-6);
        assert_eq!(f32_mono[1], 0.0);
        assert_eq!(f32_mono[2], 0.0);

        let mut i16_surround = [1i16; 12];
        write_frames_i16(&frames[..2], 6, 1.0, &mut i16_surround);
        assert_eq!(i16_surround[0], 16_384);
        assert_eq!(i16_surround[1], -8_192);
        assert_eq!(&i16_surround[2..6], &[0, 0, 0, 0]);
        assert_eq!(i16_surround[6], 32_767);
        assert_eq!(i16_surround[7], -32_767);

        let mut u16_buf = [0u16; 4];
        write_frames_u16(&frames[1..3], 2, 1.0, &mut u16_buf);
        assert_eq!(u16_buf, [65_535, 1, 32_768, 32_768]);

        // Control arm: raw unchecked f64 -> f32 cast without sanitise_sample leaks NaN and > 1.0.
        let raw_unchecked = [frames[1].left as f32, frames[2].left as f32];
        assert!(raw_unchecked[0] > 1.0 && raw_unchecked[1].is_nan());

        // Live feed / callback worker protocol (`I1`):
        // (1) Initial scene sync installs epoch 1 built on the UI thread and feeds ticks cleanly;
        // (2) Pose-only scene edits (`generation` bumped after moving a body, `sources` unchanged)
        //     keep `epoch == 1` and do NOT rebuild or reset `AudioRenderer`;
        // (3) Adding a second body (`sources` changed) builds epoch 2 on the UI thread, swaps on
        //     the worker, and returns the retired `AudioRenderer` to the UI thread;
        // (4) After a UI hitch exceeding `LOOKAHEAD_TICKS`, `sync_frame` jumps past already-rendered
        //     ticks so zero expired snapshots accumulate (`snapshots_pending() == 0`).
        let (mut feed, mut worker) = new_live_audio_pair(48_000, 2).unwrap();
        feed.sync_frame(&pass, 1, Time::ZERO, false, 1.0, &view);
        assert_eq!(feed.epoch(), 1);
        let (pulled, _) = worker.pull_frames(512);
        assert_eq!(pulled.len(), 512);
        assert_eq!(worker.epoch(), 1);
        assert_eq!(feed.played_samples(), 512);
        assert_eq!(feed.late_tick_count(), 0);
        feed.drain_reclaimed();
        assert_eq!(feed.reclaimed_renderers(), 1, "initial empty renderer reclaimed on UI thread");

        // Pose-only body move: `sources` unchanged -> zero renderer reset (`epoch` stays 1).
        let mut moved_pass = pass.clone();
        moved_pass.bodies[0].motion = cav_sim::Motion::Static { position: [4.0, 2.0, 1.0] };
        feed.sync_frame(&moved_pass, 2, Time::ZERO, false, 1.0, &view);
        assert_eq!(feed.epoch(), 1, "pose-only edit must not rebuild AudioRenderer");
        let _ = worker.pull_frames(512);
        feed.drain_reclaimed();
        assert_eq!(feed.reclaimed_renderers(), 1);
        assert_eq!(feed.played_samples(), 1_024);

        // Structural edit (second body added -> `sources` changed) -> epoch 2 installed & old
        // renderer reclaimed on UI thread.
        let mut two_bodies = moved_pass.clone();
        two_bodies.bodies.push(moved_pass.bodies[0].clone());
        two_bodies.bodies[1].label = "second".to_owned();
        feed.sync_frame(&two_bodies, 3, Time::ZERO, false, 1.0, &view);
        assert_eq!(feed.epoch(), 2);
        let _ = worker.pull_frames(256);
        assert_eq!(worker.epoch(), 2);
        assert_eq!(feed.played_samples(), 256);
        feed.drain_reclaimed();
        assert_eq!(feed.reclaimed_renderers(), 2);

        // Simulate a long UI hitch (12 ticks = 12 288 frames pulled with no UI `sync_frame`), then
        // resume `sync_frame` and consume queued lookahead ticks -> 0 leaked expired snapshots.
        for _ in 0..12 {
            let _ = worker.pull_frames(1_024);
        }
        assert!(feed.late_tick_count() >= 7);
        feed.sync_frame(&two_bodies, 3, Time::from_seconds(0.3), true, 1.0, &view);
        for _ in 0..6 {
            let _ = worker.pull_frames(1_024);
        }
        assert_eq!(worker.snapshots_pending(), 0);

        // Shell `audio` command: starts in R0 off, gracefully starts (`Active` or `Unavailable` on
        // headless runners without panicking), toggles R2, stops back to R0, and refuses unknown
        // modes without touching the engine journal.
        let mut shell = crate::Shell::new();
        assert_eq!(shell.run("audio").unwrap(), "audio: off (R0)");
        let started = shell.run("audio on").unwrap();
        assert!(
            started.starts_with("audio: R1 active") || started.starts_with("audio: unavailable"),
            "{started}"
        );
        let started_r2 = shell.run("audio r2").unwrap();
        assert!(
            started_r2.starts_with("audio: R2 active") || started_r2.starts_with("audio: unavailable"),
            "{started_r2}"
        );
        let started_r3 = shell.run("audio r3").unwrap();
        assert!(
            started_r3.starts_with("audio: R3 active") || started_r3.starts_with("audio: unavailable"),
            "{started_r3}"
        );
        let started_r4 = shell.run("audio r4").unwrap();
        assert!(
            started_r4.starts_with("audio: R4 active") || started_r4.starts_with("audio: unavailable"),
            "{started_r4}"
        );
        assert_eq!(shell.run("audio off").unwrap(), "audio: off (R0)");
        assert!(shell.run("audio bogus").unwrap_err().contains("audio <"));
        assert!(shell.engine.journal().is_empty());

        // R2 live feed with a static voxel wall in SceneSpec builds AcousticWorld and attenuates
        // occluded rays relative to R1.
        let mut walled = cav_sim::dev::pass();
        let view_walled = ViewSpec::home(&walled);
        let cam_pos = listener_pose_of_view(&view_walled).position;
        let body_pos = poses.pose(0, Time::ZERO).position;
        let mid =
            [0.5 * (cam_pos.x + body_pos.x), 0.5 * (cam_pos.y + body_pos.y), 0.5 * (cam_pos.z + body_pos.z)];
        let concrete_mat = cav_sim::materials::find(&walled.materials, "concrete").cloned().unwrap();
        walled.world = Some(cav_sim::world::WorldSpec {
            pitch: 0.25,
            supersample: 1,
            origin: [0.0; 3],
            hills_frame: [0.0; 2],
            materials: vec![concrete_mat],
            pieces: vec![cav_sim::world::PieceSpec {
                label: "barrier".to_owned(),
                material: 0,
                kind: cav_sim::world::PieceKind::Box { centre: mid, size: [6.0, 6.0, 6.0] },
            }],
            stream: cav_sim::world::StreamSpec::default(),
            read: cav_sim::world::WorldReadSpec::default(),
            lod: cav_sim::world::LodSpec::default(),
            base: cav_sim::world::BaseSpec::default(),
            recipe: None,
            prefabs: Default::default(),
            instances: Vec::new(),
        });
        let aworld = scene_acoustic_world(&walled, None).unwrap();
        assert!(aworld.static_occupancy().is_some());
        let (mut r2_feed, mut r2_worker) = new_live_audio_pair_with_rung(48_000, 2, QualityRung::R2).unwrap();
        r2_feed.sync_frame(&walled, 1, Time::ZERO, false, 1.0, &view_walled);
        assert_eq!(r2_feed.rung(), QualityRung::R2);
        let (pulled_r2, _) = r2_worker.pull_frames(512);
        assert_eq!(pulled_r2.len(), 512);
    }

    #[test]
    fn wire_audio_feed_matches_native_live_feed_and_uses_no_shared_memory() {
        let pass = cav_sim::dev::pass();
        let view = ViewSpec::home(&pass);

        // Compare LiveAudioFeed + AudioCallbackWorker (128-frame pulls) against
        // WireAudioFeed -> WorkletAudioEngine (128-frame quanta over encoded binary wire messages).
        let (mut native_feed, mut native_worker) = new_live_audio_pair(48_000, 2).unwrap();
        let mut wire_feed = WireAudioFeed::try_new(48_000, QualityRung::R1).unwrap();
        let mut worklet = cav_audio::WorkletAudioEngine::try_new(48_000).unwrap();

        native_feed.sync_frame(&pass, 1, Time::ZERO, true, 1.0, &view);
        for bytes in wire_feed.collect_frame_messages(&pass, 1, Time::ZERO, true, 1.0, &view) {
            worklet.apply_wire_bytes(&bytes).unwrap();
        }
        assert_eq!(wire_feed.epoch(), 1);
        assert_eq!(worklet.active_epoch(), 1);

        let mut native_bytes = Vec::new();
        let mut worklet_bytes = Vec::new();
        for _ in 0..8 {
            let (nf, _) = native_worker.pull_frames(cav_audio::BLOCK_LEN);
            let (wf, _) = worklet.pull_frames(cav_audio::BLOCK_LEN);
            for f in nf {
                native_bytes.extend_from_slice(&f.left.to_le_bytes());
                native_bytes.extend_from_slice(&f.right.to_le_bytes());
            }
            for f in wf {
                worklet_bytes.extend_from_slice(&f.left.to_le_bytes());
                worklet_bytes.extend_from_slice(&f.right.to_le_bytes());
            }
        }
        assert_eq!(native_bytes, worklet_bytes, "WireAudioFeed + WorkletAudioEngine must equal native");

        // Status bytes update WireAudioFeed cursor cleanly.
        let status_bytes = cav_audio::encode_status(worklet.status());
        wire_feed.apply_status_bytes(&status_bytes).unwrap();
        assert_eq!(wire_feed.played_samples(), 8 * (cav_audio::BLOCK_LEN as u64));
        assert_eq!(wire_feed.late_tick_count(), 0);

        // Web audio source scan: zero SharedArrayBuffer and zero Atomics in non-comment code.
        let app_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let strip_line_comments = |src: &str| -> String {
            src.lines().map(|l| l.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n")
        };
        for rel in ["src/audio/web.rs", "web/audio-worklet.js", "web/audio-worklet-env.js"] {
            let raw = std::fs::read_to_string(app_root.join(rel)).unwrap();
            let code = strip_line_comments(&raw);
            assert!(!code.contains("SharedArrayBuffer"), "{rel} must not use SharedArrayBuffer");
            assert!(!code.contains("Atomics"), "{rel} must not use Atomics");
        }
        // Control arm: a synthetic snippet with SharedArrayBuffer is caught by the same check.
        let forbidden_snippet = concat!("new Shared", "ArrayBuffer(1024)");
        assert!(strip_line_comments(forbidden_snippet).contains("SharedArrayBuffer"));
    }

    #[test]
    fn scene_emitters_and_sim_physics_compile_to_physical_sound_sources() {
        let mut spec = SceneSpec::room();
        spec.bodies.push(cav_sim::BodySpec::moving(
            "mover",
            50.0,
            cav_sim::Motion::Pass { from: [2.0, 0.0, 1.0], to: [10.0, 0.0, 1.0], start: 0.0, speed: 4.0 },
        ));
        spec.emitters = vec![
            SoundEmitterSpec {
                label: "beacon".into(),
                placement: EmitterPlacement::World { position: [-2.0, 1.0, 1.2] },
                kind: SoundEmitterKind::Tone { frequency_hz: 520.0, phase_turns: 0.0 },
                power_w: 0.01,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
            SoundEmitterSpec {
                label: "mover-engine".into(),
                placement: EmitterPlacement::Body { body: "mover".into() },
                kind: SoundEmitterKind::Engine {
                    rpm: 2_100.0,
                    cylinders: 4,
                    four_stroke: true,
                    load: 0.6,
                    is_electric: false,
                    phase_turns: 0.0,
                },
                power_w: 0.04,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
            SoundEmitterSpec {
                label: "wind".into(),
                placement: EmitterPlacement::World { position: [0.0, 0.0, 2.0] },
                kind: SoundEmitterKind::Wind { mean_speed_m_s: 9.0, u_star_m_s: 0.5, seed: 19 },
                power_w: 2.0e-4,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
        ];
        assert_eq!(spec.validate(), Ok(()));
        let (sources, poses) = scene_sources_and_poses(&spec).unwrap();
        // `mover` is covered by `mover-engine`, so only the 3 user emitters compile (no duplicate body tone).
        assert_eq!(sources.len(), 3);
        assert_eq!(sources[1].attachment(), SourceAttachment::Body(0));

        // Verify S7 Impact -> ContactImpactSpec, S6 Gait::Walk -> FootstepSpec, S6 Vehicle -> Tyre/Engine.
        let mut dyn_world = cav_sim::dynamics::World::new(cav_sim::dynamics::Params::from_tier(
            cav_sim::Tier::default(),
            [0.0, 0.0, -9.81],
        ));
        let floor = dyn_world.add(cav_sim::dynamics::RigidBody::plane(Vec3::Z, 0.0));
        let mut ball = cav_sim::dynamics::RigidBody::sphere(2.0, 0.2, Vec3::new(0.0, 0.0, 0.4));
        ball.restitution = 0.5;
        let ball_id = dyn_world.add(ball);
        for _ in 0..128 {
            dyn_world.step_frame();
        }
        let imp = dyn_world
            .impacts()
            .iter()
            .find(|i| (i.a == floor && i.b == ball_id) || (i.a == ball_id && i.b == floor))
            .unwrap();
        let impact_src = SoundSource::from_contact_impact(
            SourceId(99),
            SourceAttachment::World(Pose::at(Vec3::ZERO)),
            &cav_audio::ContactImpactSpec {
                impulse_ns: imp.impulse,
                approach_speed_m_s: imp.speed_in,
                separation_speed_m_s: imp.speed_out,
                effective_mass_kg: 2.0,
                ..cav_audio::ContactImpactSpec::default()
            },
        )
        .unwrap();
        assert!(impact_src.total_ear_power_watts() > 0.0);

        let clock = SampleClock::default_48k();
        let model = DirectModel::try_new(live_direct_config(48_000)).unwrap();
        let snap = build_scene_tick_snapshot(
            &model,
            &clock,
            ControlTick(0),
            &sources,
            &poses,
            (Time::ZERO, 1.0),
            Pose::at(Vec3::new(0.0, 5.0, 1.6)),
        );
        assert_eq!(snap.sources.len(), 3);
    }

    #[test]
    fn emitter_builders_preserve_synthesized_infrasound_and_audible_cutoff() {
        let mut spec = cav_sim::dev::pass();
        spec.emitters = vec![
            SoundEmitterSpec {
                label: "low-rpm-engine".into(),
                placement: EmitterPlacement::World { position: [0.0, 0.0, 1.0] },
                kind: SoundEmitterKind::Engine {
                    rpm: 900.0,
                    cylinders: 4,
                    four_stroke: true,
                    load: 0.8,
                    is_electric: false,
                    phase_turns: 0.0,
                },
                power_w: 1.0,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
            SoundEmitterSpec {
                label: "wind-infra".into(),
                placement: EmitterPlacement::World { position: [0.0, 0.0, 2.0] },
                kind: SoundEmitterKind::Wind { mean_speed_m_s: 9.0, u_star_m_s: 0.5, seed: 7 },
                power_w: 0.5,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
            SoundEmitterSpec {
                label: "tone-47hz".into(),
                placement: EmitterPlacement::World { position: [0.0, 0.0, 3.0] },
                kind: SoundEmitterKind::Tone { frequency_hz: 47.0, phase_turns: 0.0 },
                power_w: 0.25,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
        ];
        assert_eq!(spec.validate(), Ok(()));
        let (sources, _) = scene_sources_and_poses(&spec).unwrap();
        let engine_src = &sources[sources.len() - 3];
        let wind_src = &sources[sources.len() - 2];
        let tone_src = &sources[sources.len() - 1];
        assert!(
            engine_src.total_infra_power_watts() > 0.0,
            "Engine with infra_power_w: None must preserve synthesized infrasound power"
        );
        assert!(
            wind_src.total_infra_power_watts() > 0.0,
            "Wind with infra_power_w: None must preserve synthesized infrasound power"
        );
        assert!(
            (tone_src.ear_power_watts()[0] - 0.25).abs() < 1.0e-12,
            "47 Hz Tone sits in 63 Hz audible band and must not be muted"
        );
    }

    #[test]
    fn s31_12_live_worker_earcon_after_playback_prunes_and_transports_audifier() {
        use cav_audio::{AudificationConfig, Audifier, EarconKind, SonificationSettings};

        let (mut feed, mut worker) = new_live_audio_pair(48_000, 2).unwrap();
        let settings = SonificationSettings {
            enabled: true,
            audification_enabled: true,
            earcons_enabled: true,
            compression: 1_000.0,
            gain: 0.8,
            pan: 0.0,
        };
        feed.set_sonification(settings);

        // Pull > 20 000 silent frames first so worker cursor advances well past sample 0.
        for _ in 0..20 {
            let (frames, _) = worker.pull_frames(1_024);
            assert!(frames.iter().all(|f| f.left == 0.0 && f.right == 0.0));
        }

        // Triggering a live earcon AFTER > 20 000 samples must anchor at worker cursor, emit non-zero
        // audio immediately, and prune completed events once playback passes its duration.
        feed.trigger_earcon_now(EarconKind::ShotTick, 0.8, 0.0);
        let (active_frames, _) = worker.pull_frames(1_024);
        assert!(
            active_frames.iter().any(|f| f.left.abs() > 1.0e-6 || f.right.abs() > 1.0e-6),
            "live earcon triggered after 20 480 samples must render non-zero audio"
        );
        for _ in 0..4 {
            let _ = worker.pull_frames(1_024);
        }
        assert_eq!(
            worker.sonification_earcon_count(),
            0,
            "completed earcons must be pruned on live AudioCallbackWorker"
        );

        // Installing an Audifier over LiveAudioFeed renders audified output and reclaims old buffers.
        let readings: Vec<f64> =
            (0..600).map(|k| 2.0 + cav_core::trig::sin_turns(0.2 * (k as f64) / 0.5)).collect();
        let aud = Audifier::try_new(
            &readings,
            AudificationConfig {
                reading_sample_rate_hz: 0.5,
                compression: 1_000.0,
                ..AudificationConfig::default()
            },
        )
        .unwrap();
        feed.set_audifier(Some(aud));
        let (aud_frames, _) = worker.pull_frames(2_048);
        assert!(aud_frames.iter().any(|f| f.left.abs() > 1.0e-4));

        // Replacing and clearing audifier reclaims retired buffer on UI thread.
        feed.set_audifier(None);
        let _ = worker.pull_frames(256);
        feed.drain_reclaimed();

        // Also verify WorkletAudioEngine + WireAudioFeed transport for Audifier & live earcons.
        let mut wire_feed = WireAudioFeed::try_new(48_000, QualityRung::R1).unwrap();
        let mut worklet = cav_audio::WorkletAudioEngine::try_new(48_000).unwrap();
        let pass = cav_sim::dev::pass();
        let view = ViewSpec::home(&pass);
        wire_feed.set_sonification(settings);
        let aud2 = Audifier::try_new(
            &readings,
            AudificationConfig {
                reading_sample_rate_hz: 0.5,
                compression: 1_000.0,
                ..AudificationConfig::default()
            },
        )
        .unwrap();
        wire_feed.set_audifier(Some(aud2));
        for bytes in wire_feed.collect_frame_messages(&pass, 1, Time::ZERO, false, 1.0, &view) {
            worklet.apply_wire_bytes(&bytes).unwrap();
        }
        assert!(worklet.sonification_bus().audifier().is_some());
        for _ in 0..165 {
            let _ = worklet.pull_frames(128);
        }
        wire_feed.trigger_earcon_now(EarconKind::ReadingUpdate, 0.8, 0.0);
        for bytes in wire_feed.collect_frame_messages(&pass, 1, Time::ZERO, false, 1.0, &view) {
            worklet.apply_wire_bytes(&bytes).unwrap();
        }
        let (w_frames, _) = worklet.pull_frames(1_024);
        assert!(w_frames.iter().any(|f| f.left.abs() > 1.0e-4));
    }

    #[test]
    fn acoustics_courtyard_renders_non_zero_audio_at_r1_and_r3() {
        let spec = cav_sim::load("acoustics-courtyard").expect("acoustics-courtyard loads");
        spec.validate().expect("acoustics-courtyard validates");
        assert!(
            spec.emitters.len() >= 7,
            "acoustics-courtyard must define physical emitters, got {}",
            spec.emitters.len()
        );
        let (sources, _) = scene_sources_and_poses(&spec).expect("scene sources build");
        assert!(
            sources.len() >= spec.emitters.len() && sources.len() <= 8,
            "expected {}..=8 deduplicated sources, got {}",
            spec.emitters.len(),
            sources.len()
        );
        let mut seen_bodies = std::collections::BTreeSet::new();
        let mut seen_world: Vec<Vec3> = Vec::new();
        for src in &sources {
            match src.attachment() {
                SourceAttachment::Body(id) => {
                    assert!(seen_bodies.insert(id), "duplicate audio source attached to Body({id})");
                }
                SourceAttachment::World(pose) => {
                    assert!(
                        !seen_world.iter().any(|&p| (p - pose.position).length() <= 1.0),
                        "duplicate world audio source near {:?}",
                        pose.position
                    );
                    seen_world.push(pose.position);
                }
                SourceAttachment::Emitter(_) => {}
            }
        }

        let view = ViewSpec::home(&spec);
        for rung in [QualityRung::R1, QualityRung::R3] {
            let (mut feed, mut worker) = new_live_audio_pair_with_rung(48_000, 2, rung).unwrap();
            feed.sync_frame(&spec, 1, Time::ZERO, true, 1.0, &view);
            assert_eq!(feed.rung(), rung);

            let mut max_abs = 0.0f64;
            let mut total_frames = 0usize;
            for step in 0..10 {
                let t = Time::from_seconds(f64::from(step) * (1_024.0 / 48_000.0));
                feed.sync_frame(&spec, 1, t, true, 1.0, &view);
                let (frames, _) = worker.pull_frames(1_024);
                for f in frames {
                    assert!(
                        f.left.is_finite() && f.right.is_finite(),
                        "{rung:?}: non-finite sample ({}, {})",
                        f.left,
                        f.right
                    );
                    max_abs = max_abs.max(f.left.abs()).max(f.right.abs());
                }
                total_frames += frames.len();
            }
            assert_eq!(total_frames, 10_240);
            assert!(
                max_abs > 1.0e-5,
                "{rung:?}: acoustics-courtyard produced silent audio (max_abs={max_abs})"
            );

            // Also verify the Web Audio wire-feed path produces finite, non-zero stereo output.
            let mut wire_feed = WireAudioFeed::try_new(48_000, rung).unwrap();
            let mut worklet = cav_audio::WorkletAudioEngine::try_new(48_000).unwrap();
            let mut wire_max_abs = 0.0f64;
            for step in 0..10 {
                let t = Time::from_seconds(f64::from(step) * (1_024.0 / 48_000.0));
                for bytes in wire_feed.collect_frame_messages(&spec, 1, t, true, 1.0, &view) {
                    worklet.apply_wire_bytes(&bytes).unwrap();
                }
                let (w_frames, _) = worklet.pull_frames(1_024);
                for f in w_frames {
                    assert!(f.left.is_finite() && f.right.is_finite());
                    wire_max_abs = wire_max_abs.max(f.left.abs()).max(f.right.abs());
                }
                let status_bytes = cav_audio::encode_status(worklet.status());
                wire_feed.apply_status_bytes(&status_bytes).unwrap();
            }
            assert!(
                wire_max_abs > 1.0e-5,
                "{rung:?}: acoustics-courtyard wire path produced silent audio (max_abs={wire_max_abs})"
            );
        }
    }

    #[test]
    fn aeroacoustic_scene_emitters_compile_and_zero_flow_silence() {
        let mut spec = cav_sim::dev::pass();
        spec.emitters = vec![
            SoundEmitterSpec {
                label: "aeolian-wire".into(),
                placement: EmitterPlacement::World { position: [1.0, 0.0, 2.0] },
                kind: SoundEmitterKind::Aeolian {
                    diameter_m: 0.005,
                    span_m: 1.0,
                    flow_velocity_m_s: [10.0, 0.0, 0.0],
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
                label: "fan-duct".into(),
                placement: EmitterPlacement::World { position: [0.0, 2.0, 2.0] },
                kind: SoundEmitterKind::Fan {
                    fan_type: FanTypeSpec::VaneAxial,
                    flow_rate_m3_s: 1.0,
                    pressure_rise_pa: 250.0,
                    rpm: 1_800.0,
                    blades: 7,
                    is_passive_vent: false,
                    specific_power_offset_db: 0.0,
                    seed: 1,
                },
                power_w: 0.0,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
            SoundEmitterSpec {
                label: "proudman-plume".into(),
                placement: EmitterPlacement::World { position: [2.0, 2.0, 2.0] },
                kind: SoundEmitterKind::Proudman {
                    turbulent_velocity_m_s: 1.0,
                    length_scale_m: 0.5,
                    volume_m3: 1_000.0,
                    alpha_epsilon: 0.1,
                    seed: 2,
                },
                power_w: 0.0,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: EmitterDirectivity::Monopole,
                gain_law: EmitterGainLaw::FreeField,
            },
            SoundEmitterSpec {
                label: "aeolian-still".into(),
                placement: EmitterPlacement::World { position: [1.0, 0.0, 2.0] },
                kind: SoundEmitterKind::Aeolian {
                    diameter_m: 0.005,
                    span_m: 1.0,
                    flow_velocity_m_s: [0.0, 0.0, 0.0],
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
        ];
        assert_eq!(spec.validate(), Ok(()));
        let (sources, _) = scene_sources_and_poses(&spec).unwrap();
        let aeol = sources.last().unwrap();
        assert_eq!(aeol.total_ear_power_watts(), 0.0);
        assert_eq!(*aeol.generator(), Generator::Silence);

        // Active aeolian keeps physical lift dipole (along ±Y for +X flow and +Z axis).
        let active_aeol =
            compile_emitter_source(SourceId(10), &spec.emitters[0], &spec.bodies, None).unwrap();
        assert!(active_aeol.total_ear_power_watts() > 0.0);
        assert!(matches!(active_aeol.directivity(), Directivity::Dipole { .. }));

        let active_fan = compile_emitter_source(SourceId(11), &spec.emitters[1], &spec.bodies, None).unwrap();
        assert!(active_fan.total_ear_power_watts() > 0.0);
        assert!(matches!(active_fan.generator(), Generator::TonePlusBandNoise { .. }));

        let active_proud =
            compile_emitter_source(SourceId(12), &spec.emitters[2], &spec.bodies, None).unwrap();
        assert!(active_proud.total_ear_power_watts() > 0.0);
    }

    #[test]
    fn environmental_soundscape_room_silence_and_showcase_physics_audio() {
        // 1. Quiet laboratory `room` with zero wind, zero rain, stationary bodies -> exact silence.
        let room = SceneSpec::room();
        let room_view = ViewSpec::home(&room);
        let (mut r_feed, mut r_worker) = new_live_audio_pair(48_000, 2).unwrap();
        r_feed.sync_frame(&room, 1, Time::ZERO, true, 1.0, &room_view);
        let (r_frames, _) = r_worker.pull_frames(4_096);
        assert!(
            r_frames.iter().all(|f| f.left == 0.0 && f.right == 0.0),
            "room with calm/dry defaults must render exact 0.0 silence"
        );

        // 2. Showcase scenes produce bounded (<= MAX_ENV_SOURCES), physically realistic non-zero soundscapes.
        for name in ["alpine-valley", "sway-garden", "lighting-plaza"] {
            let spec = cav_sim::load(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            let view = ViewSpec::home(&spec);
            let (_, _, env_metas) =
                scene_sources_poses_and_env(&spec, None, listener_pose_of_view(&view).position).unwrap();
            assert!(
                env_metas.len() <= MAX_ENV_SOURCES,
                "{name} env sources {} exceed MAX_ENV_SOURCES ({MAX_ENV_SOURCES})",
                env_metas.len()
            );
            let (mut feed, mut worker) = new_live_audio_pair(48_000, 2).unwrap();
            let mut max_abs = 0.0_f64;
            for step in 0..8 {
                let t = Time::from_seconds(f64::from(step) * (1_024.0 / 48_000.0));
                feed.sync_frame(&spec, 1, t, true, 1.0, &view);
                let (frames, _) = worker.pull_frames(1_024);
                for f in frames {
                    assert!(f.left.is_finite() && f.right.is_finite());
                    max_abs = max_abs.max(f.left.abs()).max(f.right.abs());
                }
            }
            assert!(max_abs > 1.0e-5, "{name} soundscape must render audible stereo energy (max={max_abs})");
        }

        // 3. Rain `1.5 mm/h` in `lighting-plaza`: indoor roof shelter attenuates HF octave gains!
        let mut plaza = cav_sim::load("lighting-plaza").unwrap();
        let (out_sources, out_poses, out_metas) =
            scene_sources_poses_and_env(&plaza, None, Vec3::new(0.0, 0.0, 1.6)).unwrap();
        let rain_meta = out_metas.iter().find(|m| m.kind == EnvEmitterKind::Rain).expect("plaza rain");
        let dcfg = live_direct_config(48_000);
        let model = DirectModel::try_new(dcfg).unwrap();
        let clock = SampleClock::default_48k();
        let snap_outdoor = build_scene_tick_snapshot_with_env(
            &model,
            &clock,
            ControlTick(0),
            &out_sources,
            &out_poses,
            (Time::ZERO, 1.0),
            Pose::at(Vec3::new(0.0, 0.0, 1.6)),
            Some(&plaza),
            None,
            &out_metas,
        );
        // Add an overhead roof slab above `(0, 0, 1.6)` to verify indoor rain HF attenuation.
        if let Some(w) = plaza.world.as_mut() {
            w.pieces.push(cav_sim::world::PieceSpec {
                label: "shelter-roof".into(),
                material: 0,
                kind: cav_sim::world::PieceKind::Box { centre: [0.0, 0.0, 4.0], size: [8.0, 8.0, 0.3] },
            });
        }
        let snap_indoor = build_scene_tick_snapshot_with_env(
            &model,
            &clock,
            ControlTick(0),
            &out_sources,
            &out_poses,
            (Time::ZERO, 1.0),
            Pose::at(Vec3::new(0.0, 0.0, 1.6)),
            Some(&plaza),
            None,
            &out_metas,
        );
        let p_out = snap_outdoor.sources.iter().find(|s| s.id == rain_meta.id).unwrap();
        let p_in = snap_indoor.sources.iter().find(|s| s.id == rain_meta.id).unwrap();
        assert!(
            p_in.band_gains[7] < p_out.band_gains[7] * 0.1 && p_in.band_gains[0] > p_in.band_gains[7],
            "indoor roof must strongly attenuate 8 kHz rain HF band_gains: out={:?}, in={:?}",
            p_out.band_gains,
            p_in.band_gains
        );

        // 4. Setting wind=0 & rain=0 on `sway-garden` (and removing pool water) returns to calm silence.
        let mut calm_garden = cav_sim::load("sway-garden").unwrap();
        calm_garden.wind = None;
        if let Some(w) = calm_garden.look.weather.as_mut() {
            w.wind = None;
            w.precipitation_mm_h = 0.0;
        }
        for b in &mut calm_garden.bodies {
            if let Some(t) = b.tree.as_mut() {
                t.wind = None;
            }
        }
        if let Some(w) = calm_garden.world.as_mut() {
            w.pieces.retain(|p| !w.materials[p.material].label.to_ascii_lowercase().contains("water"));
            w.materials.iter_mut().for_each(|m| m.glow = None);
        }
        calm_garden.bodies.retain(|b| b.tree.is_some());
        let (calm_src, _, _) = scene_sources_poses_and_env(&calm_garden, None, Vec3::ZERO).unwrap();
        assert!(calm_src.is_empty(), "zero wind/rain/water sway-garden must produce 0 sources");
    }

    #[test]
    fn footstep_trigger_matches_bit_exact_between_native_and_worklet_wire_plane() {
        let room = SceneSpec::room();
        let view = ViewSpec::home(&room);
        let (mut native_feed, mut native_worker) = new_live_audio_pair(48_000, 2).unwrap();
        let mut wire_feed = WireAudioFeed::try_new(48_000, QualityRung::R1).unwrap();
        let mut worklet = cav_audio::WorkletAudioEngine::try_new(48_000).unwrap();

        native_feed.sync_frame(&room, 1, Time::ZERO, false, 1.0, &view);
        for bytes in wire_feed.collect_frame_messages(&room, 1, Time::ZERO, false, 1.0, &view) {
            worklet.apply_wire_bytes(&bytes).unwrap();
        }

        let step = FootstepTransientSpec {
            surface: cav_audio::FootstepSurface::Stone,
            impact_speed_mps: 4.3,
            wetness: 0.4,
            is_landing: false,
            is_left: true,
            step_index: 3,
            pan: -0.35,
            gain: 1.0,
        };
        native_feed.trigger_footstep(step);
        wire_feed.trigger_footstep(step);
        for bytes in wire_feed.collect_frame_messages(&room, 1, Time::ZERO, false, 1.0, &view) {
            worklet.apply_wire_bytes(&bytes).unwrap();
        }

        let mut max_abs = 0.0_f64;
        for _ in 0..8 {
            let (nf, _) = native_worker.pull_frames(cav_audio::BLOCK_LEN);
            let (wf, _) = worklet.pull_frames(cav_audio::BLOCK_LEN);
            assert_eq!(nf.len(), wf.len());
            for (a, b) in nf.iter().zip(wf.iter()) {
                assert_eq!(a.left.to_bits(), b.left.to_bits(), "native vs worklet left bit mismatch");
                assert_eq!(a.right.to_bits(), b.right.to_bits(), "native vs worklet right bit mismatch");
                max_abs = max_abs.max(a.left.abs()).max(a.right.abs());
            }
        }
        assert!(max_abs > 1.0e-3, "triggered footstep must render non-zero waveform (max={max_abs})");
    }

    #[test]
    fn moving_kinematic_body_aerodynamic_whoosh_scales_with_speed_and_is_silent_when_static() {
        let mut moving = cav_sim::load("lighting-plaza").unwrap();
        // Replace weather wind/rain so we isolate moving-body aerodynamic whoosh alone.
        if let Some(w) = moving.look.weather.as_mut() {
            w.wind = None;
            w.precipitation_mm_h = 0.0;
        }
        moving.wind = None;
        if let Some(w) = moving.world.as_mut() {
            w.materials.iter_mut().for_each(|m| m.glow = None);
        }
        let mut mover = cav_sim::BodySpec::moving(
            "blade_arm",
            10.0,
            cav_sim::Motion::Pass { from: [-10.0, 0.0, 2.0], to: [10.0, 0.0, 2.0], start: 0.0, speed: 12.0 },
        );
        mover.radius = 0.8;
        moving.bodies.push(mover);

        let (m_src, m_poses, m_meta) =
            scene_sources_poses_and_env(&moving, None, Vec3::new(0.0, 3.0, 2.0)).unwrap();
        assert!(m_meta.iter().any(|m| m.kind == EnvEmitterKind::MovingAero));
        let model = DirectModel::try_new(live_direct_config(48_000)).unwrap();
        let clock = SampleClock::default_48k();
        let snap_moving = build_scene_tick_snapshot_with_env(
            &model,
            &clock,
            ControlTick(0),
            &m_src,
            &m_poses,
            (Time::from_seconds(0.8), 1.0),
            Pose::at(Vec3::new(0.0, 3.0, 2.0)),
            Some(&moving),
            None,
            &m_meta,
        );
        let aero_id = m_meta.iter().find(|m| m.kind == EnvEmitterKind::MovingAero).unwrap().id;
        let moving_power = m_src.iter().find(|s| s.id() == aero_id).unwrap().total_ear_power_watts();
        let moving_gain = snap_moving.sources.iter().find(|s| s.id == aero_id).unwrap().gain;
        assert!(
            moving_gain > 0.0 && moving_power > 0.0,
            "moving body must produce non-zero aerodynamic output"
        );

        // After the Pass completes (at t=5.0 s), body velocity is 0 -> live gain drops to 0.0.
        let snap_after = build_scene_tick_snapshot_with_env(
            &model,
            &clock,
            ControlTick(0),
            &m_src,
            &m_poses,
            (Time::from_seconds(5.0), 1.0),
            Pose::at(Vec3::new(0.0, 3.0, 2.0)),
            Some(&moving),
            None,
            &m_meta,
        );
        let stopped_gain = snap_after.sources.iter().find(|s| s.id == aero_id).unwrap().gain;
        assert_eq!(stopped_gain, 0.0, "stopped kinematic body must silence dynamic MovingAero gain");

        // Higher body speed must strictly increase MovingAero radiated aerodynamic power.
        let mut faster = moving.clone();
        faster.bodies[0].motion =
            cav_sim::Motion::Pass { from: [-10.0, 0.0, 2.0], to: [10.0, 0.0, 2.0], start: 0.0, speed: 24.0 };
        let (f_src, f_poses, f_meta) =
            scene_sources_poses_and_env(&faster, None, Vec3::new(0.0, 3.0, 2.0)).unwrap();
        let f_aero_id = f_meta.iter().find(|m| m.kind == EnvEmitterKind::MovingAero).unwrap().id;
        let faster_power = f_src.iter().find(|s| s.id() == f_aero_id).unwrap().total_ear_power_watts();
        let snap_faster = build_scene_tick_snapshot_with_env(
            &model,
            &clock,
            ControlTick(0),
            &f_src,
            &f_poses,
            (Time::from_seconds(0.4), 1.0),
            Pose::at(Vec3::new(0.0, 3.0, 2.0)),
            Some(&faster),
            None,
            &f_meta,
        );
        let faster_gain = snap_faster.sources.iter().find(|s| s.id == f_aero_id).unwrap().gain;
        let moving_eff = moving_power * moving_gain * moving_gain;
        let faster_eff = faster_power * faster_gain * faster_gain;
        assert!(
            faster_eff > moving_eff * 2.0,
            "higher speed 24 m/s effective power ({faster_eff}) must exceed 12 m/s ({moving_eff})"
        );

        // Overlay resolves MovingAero pose cleanly to body's moving position at playhead (not ORIGIN).
        let overlay = build_scene_audio_overlay(
            &moving,
            Time::from_seconds(0.8),
            &ViewSpec::home(&moving),
            QualityRung::R1,
            true,
            false,
        );
        let expected_body_x = -10.0 + 0.8 * 12.0;
        assert!(
            overlay.sources.iter().any(|m| (m.position[0] - expected_body_x).abs() < 1e-3),
            "overlay must resolve MovingAero emitter pose to body position ({expected_body_x}), got {:?}",
            overlay.sources
        );

        // Control: making the body static eliminates aerodynamic whoosh completely.
        let mut stationary = moving.clone();
        stationary.bodies[0].motion = cav_sim::Motion::Static { position: [0.0, 0.0, 2.0] };
        let (_, _, s_meta) =
            scene_sources_poses_and_env(&stationary, None, Vec3::new(0.0, 3.0, 2.0)).unwrap();
        assert!(!s_meta.iter().any(|m| m.kind == EnvEmitterKind::MovingAero));
    }
}
