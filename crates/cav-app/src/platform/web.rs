//! The application in a browser page: the platform seam of `cav-app` on `wasm32-unknown-unknown`
//! (`platform/native.rs` is the native side; `bin/cav-web.rs` calls [`start`]).
//!
//! The page (`crates/cav-app/web/index.html`) has a canvas `#cavendish` and a `#message` element,
//! and loads this module only when the browser has a WebGPU adapter. Here: eframe's web runner on
//! that canvas, the engine's device taken from eframe's (a page cannot make its own without
//! waiting), the address's `#exec=` commands, and the files the engine "writes" handed to the
//! browser as downloads. What a page cannot do at all (threads, files by path, folders, pixels
//! read back) is refused where it is asked for, by the crates that would do it
//! (`cav_engine::files`, `cav_engine::forward`, `cav_gpu`).
//!
//! A panic after start-up would abort the module (`panic = "abort"`) and leave the last frame on
//! the canvas, still-looking; the panic hook puts the message on the page instead.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::Arc;

use eframe::wasm_bindgen::JsCast;
use eframe::wasm_bindgen::prelude::Closure;
use eframe::web_sys;
use web_time::{Duration, Instant};

use crate::address::{download_name, exec_commands};
use crate::app::App;
use crate::{GpuPanes, Shell, theme};

/// Whether Ctrl (Cmd on a Mac) held sprints in a first-person session: not in a page. Ctrl+W and
/// Cmd+W close the browser's tab, and no page can stop them, pointer lock or not (S20's review,
/// finding 3); the double tap of W sprints instead.
pub const CTRL_SPRINTS: bool = false;

/// Whether HDR post-processing defaults to `off` on this platform (`true` in a browser page,
/// `docs/research/bloom-and-post.md` §4.2, `TASK-S21-22`).
pub const DEFAULT_POST_OFF: bool = true;

/// The id of the canvas the page gives the application.
pub const CANVAS_ID: &str = "cavendish";

/// The id of the button that holds the downloads an address's commands made.
const HELD_ID: &str = "held-downloads";

/// How long an address's command that needs the whole signal (a figure of the signal or the
/// periodogram) waits for it before it is run anyway (and refused, with the reason, if the
/// signal is still not whole).
const EXEC_WAIT: Duration = Duration::from_secs(120);

/// The address's commands not yet run, and when the one at the front began to wait.
struct Exec {
    commands: VecDeque<String>,
    waiting_since: Option<Instant>,
}

thread_local! {
    static EXEC: RefCell<Exec> = const { RefCell::new(Exec { commands: VecDeque::new(), waiting_since: None }) };
    /// Files an address's commands made, held until the person clicks for them.
    static HELD: RefCell<Vec<cav_engine::files::Download>> = const { RefCell::new(Vec::new()) };
    /// Files dropped on the page whose bytes the browser has given, waiting for the next frame.
    static DROPPED: RefCell<Vec<(String, Option<Vec<u8>>)>> = const { RefCell::new(Vec::new()) };
}

/// The files dropped on the page whose bytes have been read, each as its name and its bytes. A
/// browser reads a dropped file only asynchronously: a file dropped this frame is asked for here
/// and handed over a frame or two later.
#[must_use]
pub fn dropped(ctx: &egui::Context) -> Vec<(String, Option<Vec<u8>>)> {
    let files =
        ctx.input(|i| if i.raw.dropped_files.is_empty() { Vec::new() } else { i.raw.dropped_files.clone() });
    for file in files {
        let ctx = ctx.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let name = file.path().to_string_lossy().into_owned();
            // The size first, from the browser's handle (S19's review, minor 5): a file larger
            // than the engine keeps is refused before its bytes are read into the page.
            if let Some(size) = file.web_file().map(|f| f.size())
                && size > cav_engine::MAX_DROPPED_BYTES as f64
            {
                let why = format!(
                    "{name}: {} MiB is more than the {} MiB a dropped file may be",
                    (size / f64::from(1u32 << 20)).round(),
                    cav_engine::MAX_DROPPED_BYTES >> 20
                );
                log::warn!("{why}");
                note(&why);
                return;
            }
            match file.bytes_async().await {
                Ok(bytes) => DROPPED.with(|d| d.borrow_mut().push((name, Some(bytes)))),
                Err(why) => log::warn!("{name} could not be read: {why}"),
            }
            ctx.request_repaint();
        });
    }
    DROPPED.with(|d| std::mem::take(&mut *d.borrow_mut()))
}

/// The page's pointer lock, for the first-person camera.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Lock {
    /// Not asked for.
    Idle,
    /// Asked for; the browser has not yet said it holds.
    Asked,
    /// The canvas holds the pointer.
    Held,
    /// The browser took it back (its Esc), with the application still wanting it.
    Lost,
}

thread_local! {
    static LOCK: std::cell::Cell<Lock> = const { std::cell::Cell::new(Lock::Idle) };
    /// The mouse's motion since the last frame read it, counts right and down.
    static MOTION: std::cell::Cell<[f64; 2]> = const { std::cell::Cell::new([0.0; 2]) };
    /// Whether the page's `mousemove` is listened to (once, for the page's life).
    static LISTENING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Captures and hides the pointer for the first-person camera (`on`), or gives it back: the
/// page's pointer lock on the canvas. A browser grants it only after a press or a key (which is
/// what starts a flight) and takes it back itself on Esc ([`capture_lost`]).
pub fn capture(_ctx: &egui::Context, on: bool) {
    let Some(document) = web_sys::window().and_then(|w| w.document()) else { return };
    if !on {
        LOCK.set(Lock::Idle);
        document.exit_pointer_lock();
        return;
    }
    if !LISTENING.replace(true) {
        let moved = Closure::<dyn FnMut(web_sys::MouseEvent)>::new(|event: web_sys::MouseEvent| {
            if LOCK.get() != Lock::Idle {
                let [x, y] = MOTION.get();
                MOTION.set([x + f64::from(event.movement_x()), y + f64::from(event.movement_y())]);
            }
        });
        if document.add_event_listener_with_callback("mousemove", moved.as_ref().unchecked_ref()).is_ok() {
            // The listener lives as long as the page.
            moved.forget();
        }
    }
    MOTION.set([0.0; 2]);
    LOCK.set(Lock::Asked);
    if let Some(canvas) = document.get_element_by_id(CANVAS_ID) {
        canvas.request_pointer_lock();
    }
}

/// The mouse's raw motion since the last frame, counts to the right and down: the page's
/// `movementX` and `movementY`, which go on while the pointer is locked. `None` while no lock is
/// asked for (the pointer's own motion then stands in).
#[must_use]
pub fn motion(_ctx: &egui::Context) -> Option<[f64; 2]> {
    let held = web_sys::window().and_then(|w| w.document()).and_then(|d| d.pointer_lock_element()).is_some();
    match (LOCK.get(), held) {
        (Lock::Asked, true) => LOCK.set(Lock::Held),
        (Lock::Held, false) => LOCK.set(Lock::Lost),
        _ => {}
    }
    (LOCK.get() != Lock::Idle).then(|| MOTION.replace([0.0; 2]))
}

/// Whether the browser took a captured pointer back by itself (Esc in a page releases the
/// lock before the page hears the key): the flight ends with it.
#[must_use]
pub fn capture_lost() -> bool {
    LOCK.get() == Lock::Lost
}

/// Starts the application on the page's canvas. Returns at once; the application runs from the
/// browser's frames. If it cannot start, the reason replaces the canvas on the page.
pub fn start() {
    eframe::WebLogger::init(log::LevelFilter::Info).ok();
    if crate::audio::serve_if_worklet() || serve_if_worker() {
        return;
    }
    match Remote::start() {
        Ok(remote) => {
            REMOTE.with(|slot| *slot.borrow_mut() = Some(remote.clone()));
            let remote = std::rc::Rc::new(remote);
            cav_engine::forward::wire::install(std::rc::Rc::clone(&remote) as _);
            cav_engine::world::wire::install(std::rc::Rc::clone(&remote) as _);
            cav_render::world::auto_light_wire::install(std::rc::Rc::clone(&remote) as _);
            cav_render::world::mesh_wire::install(remote);
        }
        // Without workers the jobs run on the page's thread, a source a frame: slow, not wrong.
        Err(why) => log::warn!("the forward stage's workers did not start ({why}); its jobs run on the page"),
    }
    wasm_bindgen_futures::spawn_local(async {
        if let Err(why) = run().await {
            log::error!("Cavendish could not start: {why}");
            say(&format!("Cavendish could not start in this browser: {why}"));
        }
    });
}

thread_local! {
    /// Whether the scene has work not saved ([`Shell::unsaved`]), as of the last frame.
    static UNSAVED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Live handle to the page's Web Worker pool, for profiler telemetry.
    static REMOTE: RefCell<Option<Remote>> = const { RefCell::new(None) };
}

/// Asks the browser to warn before the page is left (closed, reloaded, navigated away from)
/// while the scene has work not saved (S20's review, finding 3): the browser's own "leave site?"
/// question, whose words a page cannot set. With nothing unsaved the page goes without a word.
fn guard_leaving() {
    let Some(window) = web_sys::window() else { return };
    let leaving = Closure::<dyn FnMut(web_sys::Event)>::new(|event: web_sys::Event| {
        if UNSAVED.get() {
            // `preventDefault` is the standard's way; `returnValue` set is what older browsers
            // look for.
            event.prevent_default();
            let _ = js_sys::Reflect::set(&event, &"returnValue".into(), &"".into());
        }
    });
    if window.add_event_listener_with_callback("beforeunload", leaving.as_ref().unchecked_ref()).is_ok() {
        // The listener lives as long as the page.
        leaving.forget();
    }
}

/// Puts a panic's message on the page (the canvas would otherwise freeze on its last frame), then
/// does what the hook before it did (eframe's: the browser's console).
fn install_panic_hook() {
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        say(&format!(
            "Cavendish stopped: {info}. Reload the page to start again; the browser's console has the details."
        ));
        before(info);
    }));
}

/// eframe's options with the device asked for the features the renderer uses where the adapter
/// has them ([`cav_gpu::wanted_features`]: the depth with a stencil the world's stand-ins are
/// tested against, TASK-S25-21), on top of eframe's own device settings.
fn web_options() -> eframe::WebOptions {
    let mut options = eframe::WebOptions::default();
    if let egui_wgpu::WgpuSetup::CreateNew(setup) = &mut options.wgpu_options.wgpu_setup {
        let base = std::sync::Arc::clone(&setup.device_descriptor);
        setup.device_descriptor = std::sync::Arc::new(move |adapter| {
            let mut descriptor = base(adapter);
            // Per-pass GPU timing (TASK-S25-38) wherever the browser offers `timestamp-query`
            // (no timestamps inside passes or encoders on the web; Chrome quantises to 100 µs).
            descriptor.required_features |= cav_gpu::wanted_features(adapter)
                | (adapter.features() & cav_gpu::wgpu::Features::TIMESTAMP_QUERY);
            descriptor
        });
    }
    options
}

async fn run() -> Result<(), String> {
    let document = web_sys::window().and_then(|w| w.document()).ok_or("no document")?;
    let canvas = document
        .get_element_by_id(CANVAS_ID)
        .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok())
        .ok_or_else(|| format!("the page has no canvas `#{CANVAS_ID}`"))?;
    let runner = eframe::WebRunner::new();
    install_panic_hook();
    guard_leaving();
    runner
        .start(
            canvas,
            web_options(),
            Box::new(|creation| {
                theme::apply(&creation.egui_ctx);
                let state =
                    creation.wgpu_render_state.as_ref().ok_or("eframe did not start its WebGPU renderer")?;
                let gpu = cav_gpu::Gpu::from_parts(
                    state.instance.clone(),
                    state.adapter.clone(),
                    state.device.clone(),
                    state.queue.clone(),
                );
                let mut shell = Shell::new();
                shell.adapter = Some(gpu.adapter_report().to_string());
                exec_from_address();
                let panes = GpuPanes::new(gpu, Arc::clone(&state.renderer));
                Ok(Box::new(App::new(shell, panes, false)))
            }),
        )
        .await
        .map_err(|e| format!("{e:?}"))?;
    Ok(())
}

/// The page's address may carry console commands, as the native `--exec` does:
/// `…/Cavendish/#exec=load comb; panes 2` (spaces may be written `%20`), within the caps of
/// [`crate::address`]. They are queued here and run from the first frame on ([`run_exec`]); a
/// refused one is in the console's log, and the rest still run.
fn exec_from_address() {
    let Some(hash) = web_sys::window().and_then(|w| w.location().hash().ok()) else { return };
    match exec_commands(&hash) {
        Ok(Some(commands)) => EXEC.with_borrow_mut(|exec| exec.commands = commands.into()),
        Ok(None) => {}
        Err(why) => log::warn!("#exec: {why}"),
    }
}

/// Runs the address's commands that are ready, in order, and says whether any ran. A figure of
/// the signal or the periodogram waits (at most [`EXEC_WAIT`]) for the signal to be whole, as a
/// person would before asking for one; everything after it waits behind it.
fn run_exec(shell: &mut Shell) -> bool {
    let mut ran = false;
    loop {
        let Some(line) = EXEC.with_borrow(|exec| exec.commands.front().cloned()) else { return ran };
        if needs_whole_signal(shell, &line) && shell.engine.signal().0 == cav_engine::SignalState::Stale {
            let since = EXEC.with_borrow_mut(|exec| *exec.waiting_since.get_or_insert_with(Instant::now));
            if since.elapsed() < EXEC_WAIT {
                return ran;
            }
        }
        EXEC.with_borrow_mut(|exec| {
            exec.commands.pop_front();
            exec.waiting_since = None;
        });
        let started = Instant::now();
        match shell.run(&line) {
            Ok(_) => log::info!("#exec: `{line}` in {:.0} ms", started.elapsed().as_secs_f64() * 1e3),
            Err(why) => log::warn!("#exec: `{line}` was refused: {why}"),
        }
        ran = true;
    }
}

/// Whether `line` is a figure that is written only from a whole signal.
fn needs_whole_signal(shell: &Shell, line: &str) -> bool {
    matches!(
        shell.engine.parse(line),
        Ok(cav_engine::Request::Do(cav_engine::Command::Export { what: cav_engine::ExportKind::Figure(figure), .. }))
            if figure.needs_signal()
    )
}

/// Puts `text` on the page in place of the canvas.
fn say(text: &str) {
    let Some(document) = web_sys::window().and_then(|w| w.document()) else { return };
    if let Some(canvas) = document.get_element_by_id(CANVAS_ID) {
        canvas.remove();
    }
    if let Some(message) = document.get_element_by_id("message") {
        message.set_text_content(Some(text));
    } else if let Some(body) = document.body() {
        // The loading message has gone after the first frame: a new one.
        if let Ok(message) = document.create_element("div") {
            message.set_id("message");
            message.set_text_content(Some(text));
            let _ = body.append_child(&message);
        }
    }
}

/// Puts `text` on the page above the canvas, which keeps running: for a fault the application
/// survives (a forward worker that failed).
fn note(text: &str) {
    let Some(document) = web_sys::window().and_then(|w| w.document()) else { return };
    let note = document.get_element_by_id("note").or_else(|| {
        let note = document.create_element("div").ok()?;
        note.set_id("note");
        let _ = note.set_attribute("role", "alert");
        let _ = document.body()?.prepend_with_node_1(&note);
        Some(note)
    });
    if let Some(note) = note {
        note.set_text_content(Some(text));
    }
}

/// What the page needs after each frame the application has drawn: the page's own message
/// ("Loading Cavendish…") goes after the first, the address's commands that are ready run, and
/// the files the frame "wrote" are downloaded, or held behind a button if a link's commands
/// made them.
pub fn after_frame(shell: &mut Shell, ctx: &egui::Context) {
    thread_local! {
        static DRAWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if !DRAWN.replace(true)
        && let Some(message) =
            web_sys::window().and_then(|w| w.document()).and_then(|d| d.get_element_by_id("message"))
    {
        message.remove();
    }
    UNSAVED.set(shell.unsaved());
    say_when_whole(shell);
    let from_address = run_exec(shell);
    // A command run here, after the frame was drawn, may have changed what the next one shows
    // (a load), and one left waiting must be looked at again: another frame, whatever egui
    // thought it needed.
    if from_address || EXEC.with_borrow(|exec| !exec.commands.is_empty()) {
        ctx.request_repaint();
    }
    let downloads = cav_engine::files::take_downloads();
    if downloads.is_empty() {
        return;
    }
    if from_address {
        HELD.with_borrow_mut(|held| held.extend(downloads));
        show_held();
    } else {
        for download in &downloads {
            offer(download);
        }
    }
}

/// Says in the browser's console how long a signal took to be whole, from the frame it went
/// stale to the frame it was whole: what a person waits, measured where they wait.
fn say_when_whole(shell: &Shell) {
    thread_local! {
        static STALE_SINCE: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
    }
    let state = shell.engine.signal().0;
    match (state, STALE_SINCE.get()) {
        (cav_engine::SignalState::Stale, None) => STALE_SINCE.set(Some(Instant::now())),
        (cav_engine::SignalState::Stale, Some(_)) => {}
        (_, Some(since)) => {
            STALE_SINCE.set(None);
            if state == cav_engine::SignalState::Refined {
                log::info!(
                    "the signal of `{}` was whole {:.0} ms after it went stale",
                    shell.engine.spec().name,
                    since.elapsed().as_secs_f64() * 1e3
                );
            }
        }
        (_, None) => {}
    }
}

/// Shows (or updates) the button that downloads what a link's commands made: a page may not put
/// files in a visitor's downloads unless they click for them.
fn show_held() {
    let Some(document) = web_sys::window().and_then(|w| w.document()) else { return };
    let names: Vec<String> = HELD.with_borrow(|held| held.iter().map(|d| d.name.clone()).collect());
    let button = match document.get_element_by_id(HELD_ID) {
        Some(button) => button,
        None => {
            let Ok(button) = document.create_element("button") else { return };
            button.set_id(HELD_ID);
            let _ = button.set_attribute(
                "style",
                "position:absolute;top:36px;left:50%;transform:translateX(-50%);z-index:10;padding:6px 14px;\
                 font:14px system-ui,sans-serif;background:#2b3a55;color:#e8ecf4;border:1px solid #8ab4f8;\
                 border-radius:4px;cursor:pointer",
            );
            let clicked = Closure::<dyn FnMut()>::new(|| {
                for download in HELD.with_borrow_mut(std::mem::take) {
                    offer(&download);
                }
                if let Some(button) =
                    web_sys::window().and_then(|w| w.document()).and_then(|d| d.get_element_by_id(HELD_ID))
                {
                    button.remove();
                }
            });
            if let Some(element) = button.dyn_ref::<web_sys::HtmlElement>() {
                element.set_onclick(Some(clicked.as_ref().unchecked_ref()));
            }
            // The button lives as long as the page: so does its handler.
            clicked.forget();
            if let Some(body) = document.body() {
                let _ = body.append_child(&button);
            }
            button
        }
    };
    let files = if names.len() == 1 { "file" } else { "files" };
    button.set_text_content(Some(&format!(
        "Download {} {files} this link made: {}",
        names.len(),
        names.join(", ")
    )));
}

/// Hands one file to the browser as a download, under its [`download_name`]. A file of a kind a
/// page does not hand out, or one the browser will not take, is said in the browser's console;
/// it is not kept.
fn offer(download: &cav_engine::files::Download) {
    let Some(name) = download_name(&download.name) else {
        log::error!(
            "{}: not downloaded: a page hands out only .{} files",
            download.name,
            crate::address::DOWNLOAD_EXTENSIONS.join(", .")
        );
        return;
    };
    if let Err(why) = hand_over(&name, &download.bytes) {
        log::error!("{name}: the browser did not take the download: {why:?}");
    }
}

fn hand_over(name: &str, bytes: &[u8]) -> Result<(), eframe::wasm_bindgen::JsValue> {
    hand_over_typed(name, bytes, "application/octet-stream")
}

fn hand_over_typed(name: &str, bytes: &[u8], mime_type: &str) -> Result<(), eframe::wasm_bindgen::JsValue> {
    let document = web_sys::window().and_then(|w| w.document()).ok_or("no document")?;
    let bytes = js_sys::Uint8Array::from(bytes);
    let parts = js_sys::Array::of1(&bytes);
    let options = web_sys::BlobPropertyBag::new();
    options.set_type(mime_type);
    let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(&parts, &options)?;
    let url = web_sys::Url::create_object_url_with_blob(&blob)?;
    let link: web_sys::HtmlAnchorElement = document.create_element("a")?.dyn_into()?;
    link.set_href(&url);
    link.set_download(name);
    link.click();
    // The browser reads the file after this returns: its address is let go a minute later, not
    // now (let go at once, a second or third file of one click can arrive as an error page).
    let later = Closure::once_into_js(move || {
        let _ = web_sys::Url::revoke_object_url(&url);
    });
    web_sys::window()
        .ok_or("no window")?
        .set_timeout_with_callback_and_timeout_and_arguments_0(later.unchecked_ref(), 60_000)?;
    Ok(())
}

/// Current browser device pixel ratio (`window.devicePixelRatio`), falling back to `ctx.pixels_per_point()`.
#[must_use]
pub fn device_pixel_ratio(ctx: &egui::Context) -> f32 {
    web_sys::window()
        .map(|w| w.device_pixel_ratio() as f32)
        .filter(|dpr| dpr.is_finite() && *dpr > 0.0)
        .unwrap_or_else(|| ctx.pixels_per_point())
}

/// Current UTC ISO-8601 timestamp from `Date.prototype.toISOString()`.
#[must_use]
pub fn timestamp_iso() -> String {
    js_sys::Date::new_0().to_iso_string().as_string().unwrap_or_default()
}

/// Static browser environment metadata for profiler/benchmark JSON reports (queried once).
#[must_use]
pub fn environment_info(ctx: &egui::Context) -> crate::profiler_bench::PlatformInfo {
    let navigator = js_sys::Reflect::get(&js_sys::global(), &"navigator".into()).ok();
    let user_agent = navigator
        .as_ref()
        .and_then(|nav| js_sys::Reflect::get(nav, &"userAgent".into()).ok())
        .and_then(|v| v.as_string())
        .filter(|s| !s.is_empty());
    let hardware_concurrency = navigator
        .as_ref()
        .and_then(|nav| js_sys::Reflect::get(nav, &"hardwareConcurrency".into()).ok())
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && *v >= 1.0)
        .map(|v| v as usize);
    crate::profiler_bench::PlatformInfo {
        target: "wasm32".to_owned(),
        user_agent,
        hardware_concurrency,
        device_pixel_ratio: device_pixel_ratio(ctx),
        timestamp_iso: String::new(),
    }
}

/// Live Web Worker pool counters from the browser worker lane (`None` if workers did not start).
#[must_use]
pub fn worker_pool_stats() -> Option<crate::lane::LaneStats> {
    REMOTE.with(|slot| slot.borrow().as_ref().map(|remote| remote.0.borrow().lane.stats()))
}

fn copy_via_textarea(text: &str) -> Result<(), String> {
    let Some(document) = web_sys::window().and_then(|w| w.document()) else {
        return Err("no browser document for clipboard copy".to_owned());
    };
    let el = document.create_element("textarea").map_err(|e| format!("{e:?}"))?;
    let _ = js_sys::Reflect::set(&el, &"value".into(), &text.into());
    let _ = el.set_attribute("readonly", "");
    let _ = el.set_attribute("style", "position:fixed;left:-9999px;top:-9999px;opacity:0;");
    let body = document.body().ok_or_else(|| "no document body".to_owned())?;
    body.append_child(&el).map_err(|e| format!("{e:?}"))?;
    if let Ok(sel) = js_sys::Reflect::get(&el, &"select".into())
        && let Ok(func) = sel.dyn_into::<js_sys::Function>()
    {
        let _ = func.call0(&el);
    }
    let copied = js_sys::Reflect::get(&document, &"execCommand".into())
        .ok()
        .and_then(|f| f.dyn_into::<js_sys::Function>().ok())
        .and_then(|func| func.call1(&document, &"copy".into()).ok())
        .is_some_and(|v| v.as_bool().unwrap_or(false));
    el.remove();
    if copied { Ok(()) } else { Err("clipboard copy was rejected by the browser".to_owned()) }
}

/// Copies `text` to the browser clipboard (`navigator.clipboard.writeText` with `<textarea>`
/// `execCommand("copy")` rejection/unavailable fallback, and egui clipboard as last resort).
///
/// # Errors
/// Returns an error if the synchronous clipboard path fails in the browser.
pub fn copy_text_to_clipboard(ctx: &egui::Context, text: &str) -> Result<(), String> {
    if let Ok(nav) = js_sys::Reflect::get(&js_sys::global(), &"navigator".into())
        && let Ok(clip) = js_sys::Reflect::get(&nav, &"clipboard".into())
        && !clip.is_undefined()
        && !clip.is_null()
        && let Ok(write_fn) = js_sys::Reflect::get(&clip, &"writeText".into())
        && let Ok(func) = write_fn.dyn_into::<js_sys::Function>()
        && let Ok(ret) = func.call1(&clip, &text.into())
        && let Ok(promise) = ret.dyn_into::<js_sys::Promise>()
    {
        let text_owned = text.to_owned();
        let ctx_clone = ctx.clone();
        wasm_bindgen_futures::spawn_local(async move {
            if wasm_bindgen_futures::JsFuture::from(promise).await.is_err()
                && copy_via_textarea(&text_owned).is_err()
            {
                ctx_clone.copy_text(text_owned);
            }
        });
        return Ok(());
    }
    match copy_via_textarea(text) {
        Ok(()) => Ok(()),
        Err(why) => {
            ctx.copy_text(text.to_owned());
            Err(why)
        }
    }
}

/// Triggers a browser file download (`Blob` + `<a download>`) for `filename` with `json` content.
///
/// # Errors
/// Returns an error if the browser refused the Blob download.
pub fn download_json_file(filename: &str, json: &str) -> Result<String, String> {
    let safe_name = crate::address::download_name(filename)
        .filter(|n| n.ends_with(".json"))
        .unwrap_or_else(|| "cavendish-benchmark.json".to_owned());
    hand_over_typed(&safe_name, json.as_bytes(), "application/json").map_err(|e| format!("{e:?}"))?;
    Ok(format!("Downloaded {safe_name}"))
}

/// The forward stage's Web Workers (`web/worker.js`, each running this same module): the
/// [`cav_engine::forward::wire::Remote`] the page installs, so that a voxel body's seconds of
/// work never run on the page's thread. What happens when is [`crate::lane::Lane`]'s (its rules
/// and tests are there): a failed worker is said with its panic's message and started again a
/// bounded number of times, and the page runs waiting jobs itself, one a frame, while no worker
/// is ready (S17's second review, item 2; S4's review, I11). Here each of its actions becomes a
/// call on a `Worker`.
struct PageWorkers {
    lane: crate::lane::Lane,
    workers: Vec<Option<web_sys::Worker>>,
}

/// The page's clock, milliseconds.
fn now_ms() -> f64 {
    web_sys::window().and_then(|w| w.performance()).map_or(0.0, |p| p.now())
}

/// The address of `web/worker.js`, carrying the page's stamped revision (`?v=…`) when `index.html`
/// has one so that a redeployment within the CDN's cache window never pairs a cached worker script
/// with a newer module.
fn worker_url() -> String {
    if let Some(url) = js_sys::Reflect::get(&js_sys::global(), &"cavendishWorkerUrl".into())
        .ok()
        .and_then(|v| v.as_string())
        .filter(|u| !u.is_empty() && !u.contains("{{"))
    {
        return url;
    }
    let revision = web_sys::window()
        .and_then(|w| w.document())
        .and_then(|d| d.query_selector("meta[name=\"revision\"]").ok().flatten())
        .and_then(|m| m.get_attribute("content"));
    match revision.as_deref().map(str::trim) {
        Some(rev) if !rev.is_empty() && !rev.contains("{{") => {
            let encoded: String = js_sys::encode_uri_component(rev).into();
            format!("./worker.js?v={encoded}")
        }
        _ => "./worker.js".to_owned(),
    }
}

/// Number of Dedicated Web Workers to spawn (`navigator.hardwareConcurrency.clamp(2, 6)`).
fn worker_count() -> usize {
    let conc = js_sys::Reflect::get(&js_sys::global(), &"navigator".into())
        .ok()
        .and_then(|nav| js_sys::Reflect::get(&nav, &"hardwareConcurrency".into()).ok())
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && *v >= 1.0)
        .map_or(crate::lane::WORKERS, |v| v as usize);
    conc.clamp(2, 6)
}

/// The handle the workers' message handlers and the engine both hold.
#[derive(Clone)]
struct Remote(std::rc::Rc<RefCell<PageWorkers>>);

impl Remote {
    /// Starts the workers, handing each the module the page compiled (`globalThis.cavendishWasm`,
    /// set by `start.js`) so that it is not fetched and compiled again.
    fn start() -> Result<Self, String> {
        let count = worker_count();
        let (lane, first) = crate::lane::Lane::with_workers(count);
        let remote = Self(std::rc::Rc::new(RefCell::new(PageWorkers { lane, workers: vec![None; count] })));
        // The first workers must start, or there is no lane: the page then runs the jobs itself.
        for action in first {
            if let crate::lane::Action::Spawn(index) = action {
                match remote.spawn(index) {
                    Ok(worker) => remote.0.borrow_mut().workers[index] = Some(worker),
                    Err(why) => {
                        for existing in remote.0.borrow_mut().workers.iter_mut() {
                            if let Some(worker) = existing.take() {
                                worker.terminate();
                            }
                        }
                        return Err(why);
                    }
                }
            }
        }
        Ok(remote)
    }

    /// Does what the lane asks, in order. Never called with the pool borrowed.
    fn apply(&self, actions: Vec<crate::lane::Action>) {
        use crate::lane::{Action, JobKind};
        for action in actions {
            match action {
                Action::Spawn(index) => match self.spawn(index) {
                    Ok(worker) => self.0.borrow_mut().workers[index] = Some(worker),
                    Err(why) => {
                        log::error!("the forward stage's worker {index} could not be started again: {why}");
                        let more = self.0.borrow_mut().lane.failed(index, &why, now_ms());
                        self.apply(more);
                    }
                },
                Action::Terminate(index) => {
                    if let Some(worker) = self.0.borrow_mut().workers[index].take() {
                        worker.terminate();
                    }
                }
                Action::Post { slot, ticket, kind, request, assets, world_hash } => {
                    let message = js_sys::Object::new();
                    let sent = match kind {
                        JobKind::Forward => {
                            // The held meshes this worker has not been sent yet go first, once each
                            // (S19's review, I4): the page's store has their bytes (the lane names only
                            // the ones the page holds).
                            let held: Vec<(String, String, std::sync::Arc<[u8]>)> = assets
                                .into_iter()
                                .filter_map(|hash| {
                                    cav_sim::assets::bytes(&hash).map(|(name, bytes)| (hash, name, bytes))
                                })
                                .collect();
                            if held.is_empty() {
                                request.clone()
                            } else {
                                cav_engine::forward::wire::with_assets(&request, &held)
                            }
                        }
                        JobKind::World => {
                            if let Some(hash) = world_hash
                                && let Some(spec_json) = cav_engine::world::wire::world_bytes(hash)
                            {
                                cav_engine::world::wire::with_world(&request, hash, &spec_json)
                            } else {
                                request.clone()
                            }
                        }
                        JobKind::Mesh => request.clone(),
                    };
                    let bytes = js_sys::Uint8Array::from(sent.as_slice());
                    let kind_tag = match kind {
                        JobKind::Forward => "forward",
                        JobKind::World => "world",
                        JobKind::Mesh => "mesh",
                    };
                    let _ = js_sys::Reflect::set(&message, &"ticket".into(), &(ticket as f64).into());
                    let _ = js_sys::Reflect::set(&message, &"kind".into(), &kind_tag.into());
                    let _ = js_sys::Reflect::set(&message, &"request".into(), &bytes);
                    let transfer = js_sys::Array::of1(&bytes.buffer());
                    let posted = self.0.borrow().workers[slot]
                        .as_ref()
                        .map(|w| w.post_message_with_transfer(&message, &transfer));
                    if !matches!(posted, Some(Ok(()))) {
                        log::error!("a job could not be handed to the forward stage's worker {slot}");
                        let more =
                            self.0.borrow_mut().lane.not_posted_kind(slot, ticket, kind, request, now_ms());
                        self.apply(more);
                    }
                }
                Action::RunHere { ticket, kind, request } => {
                    let answer = match kind {
                        JobKind::Forward => cav_engine::forward::wire::serve(&request),
                        JobKind::World => cav_engine::world::wire::serve(&request),
                        JobKind::Mesh => cav_render::world::mesh_wire::serve(&request),
                    };
                    self.0.borrow_mut().lane.ran_here(ticket, answer, now_ms());
                }
                Action::Say(text) => {
                    log::error!("{text}");
                    note(&text);
                }
            }
        }
    }

    /// A new worker for slot `index`, sent the module; it says `ready` when it runs.
    fn spawn(&self, index: usize) -> Result<web_sys::Worker, String> {
        let module = js_sys::Reflect::get(&js_sys::global(), &"cavendishWasm".into()).unwrap_or_default();
        let options = web_sys::WorkerOptions::new();
        options.set_type(web_sys::WorkerType::Module);
        let worker =
            web_sys::Worker::new_with_options(&worker_url(), &options).map_err(|e| format!("{e:?}"))?;
        // Two closures a worker, kept for its life: bounded, as the lane starts a slot again at
        // most `MAX_RESPAWNS` times.
        let handle = self.clone();
        let on_message =
            Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |event: web_sys::MessageEvent| {
                handle.arrived(index, &event.data());
            });
        worker.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
        on_message.forget();
        let handle = self.clone();
        let on_error = Closure::<dyn FnMut(web_sys::Event)>::new(move |event: web_sys::Event| {
            let message = js_sys::Reflect::get(&event, &"message".into())
                .ok()
                .and_then(|m| m.as_string())
                .unwrap_or_else(|| "no message".to_owned());
            let actions = handle.0.borrow_mut().lane.failed(index, &message, now_ms());
            handle.apply(actions);
        });
        worker.set_onerror(Some(on_error.as_ref().unchecked_ref()));
        on_error.forget();
        let start = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&start, &"module".into(), &module);
        worker.post_message(&start).map_err(|e| format!("{e:?}"))?;
        Ok(worker)
    }

    /// A worker's message: `{ready}` once it runs, `{panic}` just before it traps, and
    /// `{ticket, answer}` for each job.
    fn arrived(&self, index: usize, data: &eframe::wasm_bindgen::JsValue) {
        let field = |name: &str| js_sys::Reflect::get(data, &name.into()).unwrap_or_default();
        {
            let mut pool = self.0.borrow_mut();
            if field("ready").is_truthy() {
                pool.lane.ready(index);
            } else if let Some(message) = field("panic").as_string() {
                pool.lane.panicked(index, message);
            } else if let Some(ticket) = field("ticket").as_f64() {
                let answer = js_sys::Uint8Array::new(&field("answer")).to_vec();
                pool.lane.answered(index, ticket as u64, answer);
            }
        }
        self.pump();
    }

    /// Asks the lane what to do now, and does it.
    fn pump(&self) {
        // The lane records a mesh as sent to a worker only when the page holds it to send
        // (S19's second review, J1), and records a world only when `world::wire` holds it.
        let held = |hash: &str| cav_sim::assets::held(hash).is_some();
        let has_world = cav_engine::world::wire::has_world;
        let actions = self.0.borrow_mut().lane.pump(now_ms(), &held, &has_world);
        self.apply(actions);
    }
}

impl cav_engine::forward::wire::Remote for Remote {
    fn send(&self, request: Vec<u8>) -> u64 {
        let ticket = self.0.borrow_mut().lane.send_kind(crate::lane::JobKind::Forward, request, now_ms());
        self.pump();
        ticket
    }

    fn take(&self, ticket: u64) -> Option<Vec<u8>> {
        // Asked every frame: workers started again, and the page's own run of a job, start here.
        self.pump();
        self.0.borrow_mut().lane.take(ticket)
    }
}

impl cav_engine::world::wire::Remote for Remote {
    fn send(&self, request: Vec<u8>) -> u64 {
        let affinity = cav_engine::world::wire::request_affinity(&request);
        let ticket = self.0.borrow_mut().lane.send_kind_with_affinity(
            crate::lane::JobKind::World,
            request,
            now_ms(),
            affinity,
        );
        self.pump();
        ticket
    }

    fn flush(&self) {
        self.pump();
    }

    fn take(&self, ticket: u64) -> Option<Vec<u8>> {
        self.pump();
        self.0.borrow_mut().lane.take(ticket)
    }

    fn take_ready(&self, ticket: u64) -> Option<Vec<u8>> {
        self.0.borrow_mut().lane.take(ticket)
    }

    fn cancel(&self, ticket: u64) {
        self.0.borrow_mut().lane.cancel(ticket);
    }

    fn workers(&self) -> usize {
        self.0.borrow().lane.workers()
    }
}

impl cav_render::world::auto_light_wire::Remote for Remote {
    fn send(
        &self,
        _world_hash: u64,
        world_spec: &cav_sim::world::WorldSpec,
        params: cav_sim::world::light::LightParams,
        resident: &std::collections::BTreeMap<
            cav_core::voxel::world::ChunkKey,
            std::sync::Arc<cav_core::voxel::world::ChunkCells>,
        >,
    ) -> u64 {
        let wire_key = cav_engine::world::wire::spec_cache_key(world_spec);
        cav_engine::world::wire::hold_world(wire_key, world_spec);
        let request = cav_engine::world::wire::light_request(wire_key, params, resident);
        let ticket = self.0.borrow_mut().lane.send_kind(crate::lane::JobKind::World, request, now_ms());
        self.pump();
        ticket
    }

    fn take(&self, ticket: u64) -> Option<cav_render::world::auto_light_wire::BuildOutput> {
        self.pump();
        let bytes = self.0.borrow_mut().lane.take(ticket)?;
        if bytes.is_empty() {
            return Some(Err("auto-light worker returned no data".to_owned()));
        }
        Some(cav_engine::world::wire::decode_light_answer(&bytes).unwrap_or_else(Err))
    }

    fn cancel(&self, ticket: u64) {
        self.0.borrow_mut().lane.cancel(ticket);
    }
}

impl cav_render::world::mesh_wire::Remote for Remote {
    fn send(&self, request: Vec<u8>) -> u64 {
        let ticket = self.0.borrow_mut().lane.send_kind(crate::lane::JobKind::Mesh, request, now_ms());
        self.pump();
        ticket
    }

    fn flush(&self) {
        self.pump();
    }

    fn take(&self, ticket: u64) -> Option<Vec<u8>> {
        self.pump();
        self.0.borrow_mut().lane.take(ticket)
    }

    fn take_ready(&self, ticket: u64) -> Option<Vec<u8>> {
        self.0.borrow_mut().lane.take(ticket)
    }

    fn cancel(&self, ticket: u64) {
        self.0.borrow_mut().lane.cancel(ticket);
    }

    fn workers(&self) -> usize {
        self.0.borrow().lane.workers()
    }
}

/// In a stage's Web Worker (`web/worker.js` started the module): answers each job with
/// [`cav_engine::forward::wire::serve`], [`cav_engine::world::wire::serve`], or
/// [`cav_render::world::mesh_wire::serve`], after saying it is ready. True when this is such a
/// worker, which then starts nothing else.
fn serve_if_worker() -> bool {
    let Ok(scope) = js_sys::global().dyn_into::<web_sys::DedicatedWorkerGlobalScope>() else { return false };
    let replies = scope.clone();
    let on_message = Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |event: web_sys::MessageEvent| {
        let data = event.data();
        let field = |name: &str| js_sys::Reflect::get(&data, &name.into()).unwrap_or_default();
        let request = js_sys::Uint8Array::new(&field("request")).to_vec();
        let served = match field("kind").as_string().as_deref() {
            Some("world") => cav_engine::world::wire::serve(&request),
            Some("mesh") => cav_render::world::mesh_wire::serve(&request),
            _ => cav_engine::forward::wire::serve(&request),
        };
        let answer = js_sys::Uint8Array::from(served.as_slice());
        let message = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&message, &"ticket".into(), &field("ticket"));
        let _ = js_sys::Reflect::set(&message, &"answer".into(), &answer);
        let transfer = js_sys::Array::of1(&answer.buffer());
        if let Err(why) = replies.post_message_with_transfer(&message, &transfer) {
            log::error!("the forward stage's worker could not answer: {why:?}");
        }
    });
    scope.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
    on_message.forget();
    // A panic in a job traps the module (`panic = "abort"`), and the page would see only
    // "unreachable": the message is posted first, so that the page can say what went wrong.
    let panics = scope.clone();
    std::panic::set_hook(Box::new(move |info| {
        let message = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&message, &"panic".into(), &info.to_string().into());
        let _ = panics.post_message(&message);
        log::error!("the forward stage's worker panicked: {info}");
    }));
    let ready = js_sys::Object::new();
    let _ = js_sys::Reflect::set(&ready, &"ready".into(), &true.into());
    let _ = scope.post_message(&ready);
    true
}
