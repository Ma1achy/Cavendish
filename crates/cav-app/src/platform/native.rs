//! The application around its frames on a native process: the platform seam of `cav-app`
//! (`platform/web.rs` is the page's). Natively there is nothing to do around a frame (files are
//! on disc when they are written), and the browser build's entry only says where it is built.

use crate::Shell;

/// Whether Ctrl (Cmd on a Mac) held sprints in a first-person session: natively yes (the window
/// owns its keys); in a browser no (`platform/web.rs`: Ctrl+W closes the tab).
pub const CTRL_SPRINTS: bool = true;

/// Whether HDR post-processing defaults to `off` on this platform (`false` natively on desktop;
/// `true` in a browser page, `TASK-S21-22`).
pub const DEFAULT_POST_OFF: bool = false;

/// Natively: says that `cav-web` is the browser build and how to build it, and ends the process
/// unsuccessfully.
pub fn start() {
    eprintln!("cav-web is the browser build: `cargo xtask web build` builds it into target/web/dist");
    std::process::exit(1);
}

/// Natively nothing: what a page needs after each frame.
pub const fn after_frame(_shell: &mut Shell, _ctx: &egui::Context) {}

/// Captures and hides the pointer for the first-person camera (`on`), or gives it back. The
/// window is asked to lock the pointer where it is; where it cannot (`Locked` is not on every
/// platform) the request before it, to confine the pointer to the window, stands. Raw motion
/// ([`motion`]) arrives either way.
pub fn capture(ctx: &egui::Context, on: bool) {
    use egui::{CursorGrab, ViewportCommand};
    if on {
        ctx.send_viewport_cmd(ViewportCommand::CursorGrab(CursorGrab::Confined));
        ctx.send_viewport_cmd(ViewportCommand::CursorGrab(CursorGrab::Locked));
        ctx.send_viewport_cmd(ViewportCommand::CursorVisible(false));
    } else {
        ctx.send_viewport_cmd(ViewportCommand::CursorGrab(CursorGrab::None));
        ctx.send_viewport_cmd(ViewportCommand::CursorVisible(true));
    }
}

/// The mouse's raw motion this frame, counts to the right and down, as the device reports it
/// (not the pointer's, which stops at the window's edge and does not move while captured).
/// `None` until the window has reported any: the pointer's own motion then stands in.
#[must_use]
pub fn motion(ctx: &egui::Context) -> Option<[f64; 2]> {
    ctx.input(|i| i.pointer.motion()).map(|m| [f64::from(m.x), f64::from(m.y)])
}

/// Whether the platform took a captured pointer back by itself: natively never (a window that
/// loses its focus ends the flight by that).
#[must_use]
pub const fn capture_lost() -> bool {
    false
}

/// The files dropped on the window this frame, each as its name and (in a page) its bytes:
/// natively each is its path, and its bytes are read where it is imported.
#[must_use]
pub fn dropped(ctx: &egui::Context) -> Vec<(String, Option<Vec<u8>>)> {
    ctx.input(|i| {
        i.raw.dropped_files.iter().map(|f| (f.path().to_string_lossy().into_owned(), None)).collect()
    })
}

/// Current pixel-to-point scaling reported by egui.
#[must_use]
pub fn device_pixel_ratio(ctx: &egui::Context) -> f32 {
    ctx.pixels_per_point()
}

/// Current UTC ISO-8601 timestamp from the system clock.
#[must_use]
pub fn timestamp_iso() -> String {
    utc_iso_now()
}

/// Static runtime environment metadata for profiler/benchmark JSON reports (queried once).
#[must_use]
pub fn environment_info(ctx: &egui::Context) -> crate::profiler_bench::PlatformInfo {
    crate::profiler_bench::PlatformInfo {
        target: format!("native-{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        user_agent: None,
        hardware_concurrency: std::thread::available_parallelism().ok().map(std::num::NonZeroUsize::get),
        device_pixel_ratio: device_pixel_ratio(ctx),
        timestamp_iso: String::new(),
    }
}

/// Browser Web Worker pool stats (`None` natively, where OS thread pools are used).
#[must_use]
pub const fn worker_pool_stats() -> Option<crate::lane::LaneStats> {
    None
}

/// Copies `text` to the system clipboard via egui's viewport clipboard integration.
///
/// # Errors
/// Returns an error if the clipboard cannot be updated.
pub fn copy_text_to_clipboard(ctx: &egui::Context, text: &str) -> Result<(), String> {
    ctx.copy_text(text.to_owned());
    Ok(())
}

/// Writes a benchmark JSON report to `exports/<filename>` natively and returns the saved path message.
///
/// # Errors
/// Returns an error if the `exports` directory cannot be created or the file cannot be written.
pub fn download_json_file(filename: &str, json: &str) -> Result<String, String> {
    let safe_name = crate::address::download_name(filename)
        .filter(|n| n.ends_with(".json"))
        .unwrap_or_else(|| "cavendish-benchmark.json".to_owned());
    let dir = std::path::Path::new("exports");
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join(&safe_name);
    std::fs::write(&path, json).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(format!("Saved {}", path.display()))
}

fn utc_iso_now() -> String {
    let secs =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    // Civil-from-days algorithm (Howard Hinnant), UTC epoch 1970-01-01.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let y = y + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}
