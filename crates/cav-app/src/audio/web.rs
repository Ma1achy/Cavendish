//! Web Audio `AudioWorklet` host (`TASK-S31-09`, `docs/research/audio.md` §§3.4, 6.1).
//!
//! Browser side of `cav-app`'s `audio` platform seam (`audio/native.rs` is the `cpal` side).
//! Splits audio execution across two isolated Wasm instances without `SharedArrayBuffer`:
//! - **Control plane** (this page's main Wasm instance): [`WireAudioFeed`] computes
//!   `SoundSource`s and tick-keyed `1 024`-sample `TickSnapshot`s on `ControlTick`, encodes them into
//!   little-endian binary [`cav_audio::AudioWireMessage`] buffers, and transfers them over
//!   `AudioWorkletNode.port.postMessage` (`[buf.buffer]`).
//! - **Audio plane** (`crates/cav-app/web/audio-worklet.js` inside `AudioWorkletGlobalScope`):
//!   instantiates its own isolated `WebAssembly.Module` passed via `processorOptions.module`,
//!   decodes wire frames inside [`cav_audio::WorkletAudioEngine`], renders `128`-frame quanta into
//!   planar `Float32Array` outputs, and posts tick-rate [`cav_audio::AudioWireStatus`] reports back
//!   over `MessagePort`.
//!
//! `R0`–`R3` run on the web; `R4` is explicitly refused as native-only.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use cav_audio::{
    AUDIO_STATUS_BYTES, Audifier, AudioCapEval, AudioCaps, AudioObservation, AudioOutputMode, AudioQuality,
    EarconEvent, EarconKind, QualityRung, SonificationBus, SonificationSettings, WorkletAudioEngine,
    encode_status, evaluate_audio_budget, is_web_supported_rung,
};
use cav_core::time::Time;
use cav_sim::{AudioOverlayFrame, SceneSpec, ViewSpec};
use eframe::wasm_bindgen::JsCast;
use eframe::wasm_bindgen::JsValue;
use eframe::wasm_bindgen::prelude::Closure;
use eframe::web_sys;

use crate::audio_scene::{AudioHostState, WireAudioFeed, build_scene_audio_overlay};

/// AudioWorkletProcessor registered by `crates/cav-app/web/audio-worklet.js`.
const WORKLET_PROCESSOR_NAME: &str = "cavendish-audio-worklet";

/// Maximum encoded wire messages buffered while `audioWorklet.addModule()` is initialising.
const MAX_PENDING_WIRE_MESSAGES: usize = 64;

struct WorkletInstance {
    engine: WorkletAudioEngine,
    left: Vec<f32>,
    right: Vec<f32>,
}

thread_local! {
    static WORKLET_INSTANCES: RefCell<Vec<Option<WorkletInstance>>> = const { RefCell::new(Vec::new()) };
}

/// Detects `AudioWorkletGlobalScope` and installs the Wasm audio-plane hooks on
/// `globalThis.__cavendishAudioWorklet`, returning `true` so `platform::start` skips page/worker
/// startup inside the audio worklet thread.
pub fn serve_if_worklet() -> bool {
    let global = js_sys::global();
    let is_worklet = js_sys::Reflect::has(&global, &"registerProcessor".into()).unwrap_or(false)
        && web_sys::window().is_none()
        && !global.is_instance_of::<web_sys::DedicatedWorkerGlobalScope>();
    if !is_worklet {
        return false;
    }

    let hooks = js_sys::Object::new();

    let create_fn = Closure::<dyn FnMut(f64) -> Result<u32, JsValue>>::new(|sample_rate_hz: f64| {
        let sr = if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
            (sample_rate_hz.round() as u32).clamp(8_000, 384_000)
        } else {
            cav_audio::SAMPLE_RATE_HZ
        };
        let engine = WorkletAudioEngine::try_new(sr).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let instance = WorkletInstance {
            engine,
            left: vec![0.0; cav_audio::BLOCK_LEN],
            right: vec![0.0; cav_audio::BLOCK_LEN],
        };
        let handle = WORKLET_INSTANCES.with_borrow_mut(|slots| {
            if let Some((idx, slot)) = slots.iter_mut().enumerate().find(|(_, s)| s.is_none()) {
                *slot = Some(instance);
                idx as u32
            } else {
                let idx = slots.len() as u32;
                slots.push(Some(instance));
                idx
            }
        });
        Ok(handle)
    });
    let _ = js_sys::Reflect::set(&hooks, &"create".into(), create_fn.as_ref());
    create_fn.forget();

    let on_message_fn =
        Closure::<dyn FnMut(u32, JsValue) -> Result<(), JsValue>>::new(|handle: u32, payload: JsValue| {
            let bytes = js_sys::Uint8Array::new(&payload).to_vec();
            WORKLET_INSTANCES.with_borrow_mut(|slots| {
                let Some(Some(inst)) = slots.get_mut(handle as usize) else {
                    return Ok(());
                };
                inst.engine.apply_wire_bytes(&bytes).map_err(|e| JsValue::from_str(&e.to_string()))
            })
        });
    let _ = js_sys::Reflect::set(&hooks, &"onMessage".into(), on_message_fn.as_ref());
    on_message_fn.forget();

    let process_fn = Closure::<dyn FnMut(u32, JsValue, JsValue) -> JsValue>::new(
        |handle: u32, left_js: JsValue, right_js: JsValue| {
            let Ok(left_arr) = left_js.dyn_into::<js_sys::Float32Array>() else {
                return JsValue::NULL;
            };
            let right_arr = if right_js.is_null() || right_js.is_undefined() {
                None
            } else {
                right_js.dyn_into::<js_sys::Float32Array>().ok()
            };
            WORKLET_INSTANCES.with_borrow_mut(|slots| {
                let Some(Some(inst)) = slots.get_mut(handle as usize) else {
                    return JsValue::NULL;
                };
                let frames = left_arr.length() as usize;
                if frames == 0 {
                    return JsValue::NULL;
                }
                if inst.left.len() < frames {
                    inst.left.resize(frames, 0.0);
                }
                let status = match right_arr.as_ref() {
                    Some(r_arr) => {
                        let n = frames.min(r_arr.length() as usize);
                        if inst.right.len() < n {
                            inst.right.resize(n, 0.0);
                        }
                        let st =
                            inst.engine.process_planar_f32(&mut inst.left[..n], Some(&mut inst.right[..n]));
                        left_arr.subarray(0, n as u32).copy_from(&inst.left[..n]);
                        r_arr.subarray(0, n as u32).copy_from(&inst.right[..n]);
                        st
                    }
                    None => {
                        let st = inst.engine.process_planar_f32(&mut inst.left[..frames], None);
                        left_arr.copy_from(&inst.left[..frames]);
                        st
                    }
                };
                status
                    .map(|s| js_sys::Uint8Array::from(encode_status(s).as_slice()).into())
                    .unwrap_or(JsValue::NULL)
            })
        },
    );
    let _ = js_sys::Reflect::set(&hooks, &"process".into(), process_fn.as_ref());
    process_fn.forget();

    let destroy_fn = Closure::<dyn FnMut(u32)>::new(|handle: u32| {
        WORKLET_INSTANCES.with_borrow_mut(|slots| {
            if let Some(slot) = slots.get_mut(handle as usize) {
                *slot = None;
            }
        });
    });
    let _ = js_sys::Reflect::set(&hooks, &"destroy".into(), destroy_fn.as_ref());
    destroy_fn.forget();

    let _ = js_sys::Reflect::set(&global, &"__cavendishAudioWorklet".into(), &hooks);
    true
}

struct WorkletLink {
    active: bool,
    feed: WireAudioFeed,
    node: Option<web_sys::AudioWorkletNode>,
    ready: bool,
    pending: VecDeque<Vec<u8>>,
    fault: Option<String>,
}

impl WorkletLink {
    fn queue_or_send(&mut self, bytes: Vec<u8>) {
        if self.ready
            && let Some(node) = self.node.as_ref()
            && post_wire_bytes(node, &bytes).is_ok()
        {
            return;
        }
        if self.pending.len() >= MAX_PENDING_WIRE_MESSAGES {
            self.pending.pop_front();
        }
        self.pending.push_back(bytes);
    }

    fn flush_pending(&mut self) {
        if !self.ready {
            return;
        }
        let Some(node) = self.node.as_ref() else {
            return;
        };
        while let Some(bytes) = self.pending.pop_front() {
            if let Err(err) = post_wire_bytes(node, &bytes) {
                self.fault = Some(err);
                break;
            }
        }
    }
}

struct WebWorkletSession {
    ctx: web_sys::AudioContext,
    link: Rc<RefCell<WorkletLink>>,
}

/// Live audio output controller owned by [`crate::Shell`] (`wasm32` `AudioWorklet` seam).
pub struct AudioHost {
    state: AudioHostState,
    session: Option<WebWorkletSession>,
    requested_quality: AudioQuality,
    output_mode: AudioOutputMode,
    caps: AudioCaps,
    eval: AudioCapEval,
    budget_override: Option<AudioObservation>,
    sonification: SonificationSettings,
    sonification_bus: SonificationBus,
}

impl Default for AudioHost {
    fn default() -> Self {
        let caps = AudioCaps::web();
        let eval = evaluate_audio_budget(
            AudioQuality::Off,
            AudioOutputMode::Headphones,
            &caps,
            &AudioObservation::default(),
        );
        Self {
            state: AudioHostState::Off,
            session: None,
            requested_quality: AudioQuality::Off,
            output_mode: AudioOutputMode::Headphones,
            caps,
            eval,
            budget_override: None,
            sonification: SonificationSettings::default(),
            sonification_bus: SonificationBus::default(),
        }
    }
}

impl AudioHost {
    /// Whether this platform host supports `R4` full traced propagation (`false` on web: `R0`–`R3`).
    pub const SUPPORTS_R4: bool = false;

    /// Creates an audio host in `R0` ([`AudioHostState::Off`]), opening no `AudioContext`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Current host state (`Off`, `Active`, or `Unavailable`).
    #[must_use]
    pub const fn state(&self) -> &AudioHostState {
        &self.state
    }

    /// Effective quality rung (`Off`–`Reverb`; `Full` steps down to `Reverb` on web).
    #[must_use]
    pub const fn quality(&self) -> AudioQuality {
        self.eval.effective
    }

    /// Quality rung requested by the user/configuration prior to platform capping.
    #[must_use]
    pub const fn requested_quality(&self) -> AudioQuality {
        self.requested_quality
    }

    /// Active playback output mode (`Headphones` or `Speakers`).
    #[must_use]
    pub const fn output_mode(&self) -> AudioOutputMode {
        self.output_mode
    }

    /// Latest per-rung cap and budget evaluation.
    #[must_use]
    pub const fn cap_eval(&self) -> &AudioCapEval {
        &self.eval
    }

    /// Optional header/status badge text (`None` when `Off` and clean).
    #[must_use]
    pub fn header_badge(&self) -> Option<String> {
        self.eval.header_badge.clone()
    }

    /// Full per-rung badge string, including `Off`.
    #[must_use]
    pub fn status_badge(&self) -> String {
        self.eval.badge.clone()
    }

    /// Current non-physical sonification settings (held beside world audio).
    #[must_use]
    pub const fn sonification_settings(&self) -> &SonificationSettings {
        &self.sonification
    }

    /// Whether the dedicated non-physical sonification bus is active.
    #[must_use]
    pub const fn is_sonification_active(&self) -> bool {
        self.sonification.enabled
    }

    /// Explicit `"sonification ..."` badge when active (`None` when disabled), truthful to
    /// attached readings.
    #[must_use]
    pub fn sonification_badge(&self) -> Option<String> {
        self.sonification_bus.status_badge()
    }

    /// Compact status-bar painted badge (`<= 32` chars) preserving `×s` and `"not phys"`.
    #[must_use]
    pub fn sonification_compact_badge(&self) -> Option<String> {
        self.sonification_bus.compact_badge()
    }

    /// Borrowed reference to the dedicated non-physical [`SonificationBus`].
    #[must_use]
    pub const fn sonification_bus(&self) -> &SonificationBus {
        &self.sonification_bus
    }

    /// Mutable reference to the dedicated non-physical [`SonificationBus`].
    pub fn sonification_bus_mut(&mut self) -> &mut SonificationBus {
        &mut self.sonification_bus
    }

    /// Enables or disables the dedicated sonification bus without altering world audio or scene
    /// state.
    pub fn set_sonification_enabled(&mut self, enabled: bool) {
        self.sonification.enabled = enabled;
        self.sonification_bus.set_enabled(enabled);
        if let Some(session) = self.session.as_mut() {
            session.link.borrow_mut().feed.set_sonification(self.sonification);
        }
    }

    /// Applies validated [`SonificationSettings`] to the dedicated sonification bus.
    ///
    /// # Errors
    /// Returns a descriptive error string if any field is out of domain.
    pub fn set_sonification_settings(&mut self, settings: SonificationSettings) -> Result<(), String> {
        self.sonification_bus.apply_settings(settings).map_err(|e| e.to_string())?;
        self.sonification = settings;
        if let Some(session) = self.session.as_mut() {
            session.link.borrow_mut().feed.set_sonification(self.sonification);
        }
        Ok(())
    }

    /// Attaches or clears an [`Audifier`] reading buffer on the dedicated sonification bus.
    pub fn set_audifier(&mut self, audifier: Option<Audifier>) {
        self.sonification_bus.set_audifier(audifier.clone());
        self.sonification = self.sonification_bus.settings();
        if let Some(session) = self.session.as_mut() {
            session.link.borrow_mut().feed.set_audifier(audifier);
        }
    }

    /// Triggers one discrete non-physical [`EarconKind`] cue on the dedicated sonification bus.
    ///
    /// # Errors
    /// Propagates capacity or validation errors from [`SonificationBus::trigger_earcon`].
    pub fn trigger_earcon(&mut self, kind: EarconKind) -> Result<(), String> {
        if let Some(session) = self.session.as_mut() {
            session.link.borrow_mut().feed.trigger_earcon_now(kind, 0.7, 0.0);
        } else {
            let offset = self.sonification_bus.next_block_sample();
            let ev = EarconEvent::new(kind, offset);
            self.sonification_bus.trigger_earcon(ev).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Triggers one physical interactive footstep or landing transient on the `AudioWorklet` stream
    /// (zero-cost no-op when audio is off or unavailable).
    pub fn trigger_footstep(&mut self, spec: cav_audio::FootstepTransientSpec) {
        if let Some(session) = self.session.as_mut() {
            session.link.borrow_mut().feed.trigger_footstep(spec);
        }
    }

    /// Switches playback output mode (`Headphones` or `Speakers`).
    pub fn set_output_mode(&mut self, mode: AudioOutputMode) {
        self.output_mode = mode;
        if let Some(session) = self.session.as_mut() {
            let mut link = session.link.borrow_mut();
            link.feed.set_output_mode(mode);
            self.eval = link.feed.cap_eval().clone();
        } else {
            self.refresh_eval();
        }
    }

    /// Overrides the measured resource/timing observation for deterministic over-budget badge
    /// testing (`None` restores live telemetry).
    pub fn set_budget_override(&mut self, obs: Option<AudioObservation>) {
        self.budget_override = obs;
        if let Some(session) = self.session.as_mut() {
            let mut link = session.link.borrow_mut();
            link.feed.set_budget_override(obs);
            self.eval = link.feed.cap_eval().clone();
        } else {
            self.refresh_eval();
        }
    }

    fn refresh_eval(&mut self) {
        let obs = self.budget_override.unwrap_or_default();
        self.eval = evaluate_audio_budget(self.requested_quality, self.output_mode, &self.caps, &obs);
    }

    /// Whether an `AudioWorklet` output session is currently active (`R1`–`R3`).
    #[must_use]
    pub const fn is_active(&self) -> bool {
        matches!(self.state, AudioHostState::Active { .. })
    }

    /// Total stereo frames rendered by the active audio epoch on the worklet (`0` when inactive).
    #[must_use]
    pub fn played_samples(&self) -> u64 {
        self.session.as_ref().map_or(0, |s| s.link.borrow().feed.played_samples())
    }

    /// Count of late control ticks reported by the active audio epoch (`0` when on time or off).
    #[must_use]
    pub fn late_tick_count(&self) -> u64 {
        self.session.as_ref().map_or(0, |s| s.link.borrow().feed.late_tick_count())
    }

    /// Opens the Web Audio `AudioWorklet` output stream at `R1` ([`AudioHostState::Active`]), or
    /// records [`AudioHostState::Unavailable`] if the browser lacks `AudioWorklet` support.
    pub fn start(&mut self) -> &AudioHostState {
        self.start_rung(QualityRung::R1)
    }

    /// Switches quality by [`AudioQuality`] rung.
    pub fn start_quality(&mut self, quality: AudioQuality) -> &AudioHostState {
        self.start_rung(quality.rung())
    }

    /// Opens (or switches) the Web Audio `AudioWorklet` output stream at `rung` (`R1`–`R3`),
    /// transitions to `R0` when `rung == QualityRung::R0`, and refuses `R4` as native-only.
    pub fn start_rung(&mut self, rung: QualityRung) -> &AudioHostState {
        if rung == QualityRung::R0 {
            self.stop();
            return &self.state;
        }
        self.requested_quality = AudioQuality::from_rung(rung);
        self.refresh_eval();

        if !is_web_supported_rung(rung) {
            self.stop_session_only();
            self.state = AudioHostState::Unavailable {
                reason: "R4 full traced propagation is native-only (R0..R3 on web)".to_owned(),
            };
            return &self.state;
        }
        let eff_rung = self.eval.effective.rung();
        if let Some(session) = self.session.as_mut() {
            {
                let mut link = session.link.borrow_mut();
                link.feed.set_rung(eff_rung);
                link.feed.set_output_mode(self.output_mode);
                link.feed.set_budget_override(self.budget_override);
                self.eval = link.feed.cap_eval().clone();
            }
            if let AudioHostState::Active { rung: active_rung, .. } = &mut self.state {
                *active_rung = eff_rung;
            }
            if session.ctx.state() == web_sys::AudioContextState::Suspended {
                let _ = session.ctx.resume();
            }
            return &self.state;
        }
        match open_worklet_session(eff_rung, self.output_mode, self.budget_override) {
            Ok((session, sample_rate_hz, channels)) => {
                {
                    let mut link = session.link.borrow_mut();
                    link.feed.set_sonification(self.sonification);
                    link.feed.set_audifier(self.sonification_bus.audifier().cloned());
                    self.eval = link.feed.cap_eval().clone();
                }
                self.session = Some(session);
                self.state = AudioHostState::Active { sample_rate_hz, channels, rung: eff_rung };
            }
            Err(reason) => {
                self.session = None;
                self.state = AudioHostState::Unavailable { reason };
            }
        }
        &self.state
    }

    fn stop_session_only(&mut self) {
        if let Some(session) = self.session.take() {
            let mut link = session.link.borrow_mut();
            link.active = false;
            link.pending.clear();
            if let Some(node) = link.node.take() {
                if let Ok(port) = node.port() {
                    let _ = port.post_message(&JsValue::from_str("close"));
                }
                let _ = node.disconnect();
            }
            let _ = session.ctx.close();
        }
    }

    /// Stops any running `AudioWorklet` stream, closes its `AudioContext`, and returns to `R0`
    /// ([`AudioHostState::Off`]).
    pub fn stop(&mut self) {
        self.stop_session_only();
        self.state = AudioHostState::Off;
        self.requested_quality = AudioQuality::Off;
        self.budget_override = None;
        self.refresh_eval();
    }

    /// Feeds upcoming `1 024`-sample `TickSnapshot`s encoded as binary wire buffers to the
    /// `AudioWorklet` over `MessagePort.postMessage`.
    pub fn sync_frame(
        &mut self,
        spec: &SceneSpec,
        generation: u64,
        playhead: Time,
        playing: bool,
        speed: f64,
        view: &ViewSpec,
    ) {
        let fault = self.session.as_ref().and_then(|s| s.link.borrow().fault.clone());
        if let Some(reason) = fault {
            self.stop_session_only();
            self.state = AudioHostState::Unavailable { reason };
            return;
        }
        let Some(session) = self.session.as_mut() else {
            return;
        };
        if session.ctx.state() == web_sys::AudioContextState::Suspended {
            let _ = session.ctx.resume();
        }
        let mut link = session.link.borrow_mut();
        let messages = link.feed.collect_frame_messages(spec, generation, playhead, playing, speed, view);
        for bytes in messages {
            link.queue_or_send(bytes);
        }
        self.eval = link.feed.cap_eval().clone();
    }

    /// Builds a diagnostic listener/source/ray/probe overlay frame for `spec` at `(playhead, view)`.
    #[must_use]
    pub fn build_overlay_frame(
        &self,
        spec: &SceneSpec,
        playhead: Time,
        view: &ViewSpec,
        include_rays: bool,
        include_probes: bool,
    ) -> AudioOverlayFrame {
        if !include_rays && !include_probes {
            return AudioOverlayFrame::default();
        }
        if let Some(session) = self.session.as_ref() {
            let live_overlay =
                session.link.borrow().feed.build_overlay_frame(playhead, view, include_rays, include_probes);
            if live_overlay.has_listener {
                return live_overlay;
            }
        }
        build_scene_audio_overlay(
            spec,
            playhead,
            view,
            self.eval.effective.rung(),
            include_rays,
            include_probes,
        )
    }
}

fn open_worklet_session(
    rung: QualityRung,
    output_mode: AudioOutputMode,
    budget_override: Option<AudioObservation>,
) -> Result<(WebWorkletSession, u32, u16), String> {
    let window = web_sys::window().ok_or_else(|| "browser window unavailable".to_owned())?;
    let has_worklet = js_sys::Reflect::has(&window, &"AudioWorklet".into()).unwrap_or(false);
    if !has_worklet {
        return Err("browser does not expose AudioWorklet".to_owned());
    }
    let wasm_module =
        js_sys::Reflect::get(&js_sys::global(), &"cavendishWasm".into()).unwrap_or(JsValue::UNDEFINED);
    if wasm_module.is_undefined() || wasm_module.is_null() {
        return Err("precompiled cavendishWasm module unavailable for AudioWorklet".to_owned());
    }

    let opts = web_sys::AudioContextOptions::new();
    opts.set_sample_rate(cav_audio::SAMPLE_RATE_HZ as f32);
    let ctx = web_sys::AudioContext::new_with_context_options(&opts)
        .or_else(|_| web_sys::AudioContext::new())
        .map_err(|e| format!("AudioContext creation failed: {e:?}"))?;
    let worklet = ctx.audio_worklet().map_err(|e| format!("AudioContext.audioWorklet unavailable: {e:?}"))?;

    let sample_rate_hz = (ctx.sample_rate().round() as u32).clamp(8_000, 384_000);
    let destination = ctx.destination();
    let channels = destination.max_channel_count().clamp(1, 2) as u16;
    destination.set_channel_count(u32::from(channels));

    let mut feed = WireAudioFeed::try_new(sample_rate_hz, rung)?;
    feed.set_output_mode(output_mode);
    feed.set_budget_override(budget_override);
    let link = Rc::new(RefCell::new(WorkletLink {
        active: true,
        feed,
        node: None,
        ready: false,
        pending: VecDeque::new(),
        fault: None,
    }));

    let module_url = audio_worklet_url();
    let link_async = Rc::clone(&link);
    let ctx_async = ctx.clone();
    wasm_bindgen_futures::spawn_local(async move {
        let setup: Result<(), String> = async {
            let add_promise = worklet
                .add_module(&module_url)
                .map_err(|e| format!("audioWorklet.addModule({module_url}) failed: {e:?}"))?;
            wasm_bindgen_futures::JsFuture::from(add_promise)
                .await
                .map_err(|e| format!("loading {module_url} failed: {e:?}"))?;

            if !link_async.borrow().active {
                return Ok(());
            }

            let node_opts = web_sys::AudioWorkletNodeOptions::new();
            node_opts.set_number_of_inputs(0);
            node_opts.set_number_of_outputs(1);
            let ch_array = js_sys::Array::of1(&JsValue::from_f64(f64::from(channels)));
            node_opts.set_output_channel_count(&ch_array);

            let proc_opts = js_sys::Object::new();
            let _ = js_sys::Reflect::set(&proc_opts, &"module".into(), &wasm_module);
            let _ = js_sys::Reflect::set(
                &proc_opts,
                &"sampleRate".into(),
                &JsValue::from_f64(f64::from(sample_rate_hz)),
            );
            let _ =
                js_sys::Reflect::set(&proc_opts, &"channels".into(), &JsValue::from_f64(f64::from(channels)));
            node_opts.set_processor_options(Some(&proc_opts));

            let node =
                web_sys::AudioWorkletNode::new_with_options(&ctx_async, WORKLET_PROCESSOR_NAME, &node_opts)
                    .map_err(|e| format!("AudioWorkletNode construction failed: {e:?}"))?;

            let port = node.port().map_err(|e| format!("AudioWorkletNode.port unavailable: {e:?}"))?;
            let link_msg = Rc::clone(&link_async);
            let on_message =
                Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |event: web_sys::MessageEvent| {
                    handle_worklet_reply(&link_msg, &event.data());
                });
            port.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
            on_message.forget();

            node.connect_with_audio_node(&ctx_async.destination())
                .map_err(|e| format!("connecting AudioWorkletNode failed: {e:?}"))?;

            let mut link_mut = link_async.borrow_mut();
            if !link_mut.active {
                let _ = port.post_message(&JsValue::from_str("close"));
                let _ = node.disconnect();
                return Ok(());
            }
            link_mut.node = Some(node);
            let _ = ctx_async.resume();
            Ok(())
        }
        .await;

        if let Err(err) = setup {
            log::error!("cav-app: {err}");
            link_async.borrow_mut().fault = Some(err);
            let _ = ctx_async.close();
        }
    });

    Ok((WebWorkletSession { ctx, link }, sample_rate_hz, channels))
}

fn handle_worklet_reply(link_rc: &Rc<RefCell<WorkletLink>>, data: &JsValue) {
    if data.is_instance_of::<js_sys::Uint8Array>() || data.is_instance_of::<js_sys::ArrayBuffer>() {
        let bytes = js_sys::Uint8Array::new(data).to_vec();
        if bytes.len() == AUDIO_STATUS_BYTES {
            let _ = link_rc.borrow_mut().feed.apply_status_bytes(&bytes);
        }
        return;
    }
    if js_sys::Reflect::get(data, &"ready".into()).is_ok_and(|v| v.is_truthy()) {
        let mut link = link_rc.borrow_mut();
        link.ready = true;
        link.flush_pending();
        return;
    }
    if let Some(err) = js_sys::Reflect::get(data, &"error".into()).ok().and_then(|v| v.as_string()) {
        log::error!("cav-app: AudioWorklet error: {err}");
        link_rc.borrow_mut().fault = Some(err);
    }
}

fn post_wire_bytes(node: &web_sys::AudioWorkletNode, bytes: &[u8]) -> Result<(), String> {
    let port = node.port().map_err(|e| format!("AudioWorkletNode.port failed: {e:?}"))?;
    let u8_arr = js_sys::Uint8Array::from(bytes);
    let transfer = js_sys::Array::of1(&u8_arr.buffer());
    port.post_message_with_transferable(&u8_arr, &transfer)
        .map_err(|e| format!("AudioWorklet postMessage failed: {e:?}"))
}

fn audio_worklet_url() -> String {
    let revision = web_sys::window()
        .and_then(|w| w.document())
        .and_then(|d| d.query_selector("meta[name=\"revision\"]").ok().flatten())
        .and_then(|m| m.get_attribute("content"));
    match revision.as_deref().map(str::trim) {
        Some(rev) if !rev.is_empty() && !rev.contains("{{") => {
            let encoded: String = js_sys::encode_uri_component(rev).into();
            format!("./audio-worklet.js?v={encoded}")
        }
        _ => "./audio-worklet.js".to_owned(),
    }
}
