//! `cargo xtask web`: the application as a web page (`docs/slices/S17.md`).
//!
//! `cargo xtask web build` builds `target/web/dist/` (what GitHub Pages serves): the `cav-web`
//! binary for `wasm32-unknown-unknown` in the `web` profile, wasm-bindgen's glue, wasm-opt, and
//! the page with its revision stamped. The Pages workflow runs exactly this.
//!
//! `cargo xtask web` is the tier: the web code's lints (native clippy does not compile it: every
//! target of `cav-app` for wasm32, and the equivalence test), every WGSL module compiled by the
//! browser's own shader compiler (`scripts/wgsl_tint.mjs`: Tint is stricter than naga), the build,
//! and the engine's numbers in wasm held to the native ones (`web_equivalence`).
//!
//! The tools are pinned: wasm-bindgen must be the version `Cargo.lock` has (the glue and the crate
//! must agree), wasm-opt is binaryen's `version_133`. Neither is installed by this command.

use std::path::Path;

use crate::{cargo, step};

/// Where the page is written.
pub const DIST: &str = "target/web/dist";
/// The binaryen release wasm-opt must come from.
const BINARYEN: &str = "version_133";
/// The wasm features rustc 1.100 turns on for this target by default, which every browser with
/// WebGPU has; wasm-opt is told so, and keeps to them.
const FEATURES: [&str; 6] = [
    "--enable-bulk-memory",
    "--enable-sign-ext",
    "--enable-reference-types",
    "--enable-multivalue",
    "--enable-mutable-globals",
    "--enable-nontrapping-float-to-int",
];
const TARGET: &str = "wasm32-unknown-unknown";

/// The tier: lints, the build, the equivalence of the numbers.
pub fn tier(root: &Path) -> Result<(), String> {
    step(
        "clippy (wasm32)",
        cargo(
            root,
            &[
                "clippy",
                "--target",
                TARGET,
                "-p",
                "cav-app",
                "--no-default-features",
                "--lib",
                "--bins",
                "--quiet",
                "--",
                "-D",
                "warnings",
            ],
        ),
    )?;
    wgsl_in_chrome(root)?;
    build(root)?;
    equivalence(root)
}

/// The renderer's WGSL modules as the page makes them: a module of several files is the files
/// joined by a newline (`cav-render/src/world.rs`, `render_source` and `march_source`).
const WGSL_MODULES: [(&str, &[&str]); 33] = [
    ("shaders", &["shaders.wgsl"]),
    (
        "rig",
        &[
            "rig.wgsl",
            "tone.wgsl",
            "light_fetch.wgsl",
            "aerial.wgsl",
            "sun_shadow.wgsl",
            "clouds_shadow.wgsl",
        ],
    ),
    ("depth_resolve", &["depth_resolve.wgsl"]),
    ("world_hiz", &["world_hiz.wgsl"]),
    (
        "world_render",
        &[
            "world_render.wgsl",
            "ao.wgsl",
            "tone.wgsl",
            "daylight.wgsl",
            "light_fetch.wgsl",
            "voxel_colour.wgsl",
            "aerial.wgsl",
            "sun_shadow.wgsl",
            "clouds_shadow.wgsl",
            "emitter_world.wgsl",
            "sway.wgsl",
        ],
    ),
    ("world_march", &["world_march.wgsl", "world_common.wgsl"]),
    ("world_cull", &["world_cull.wgsl"]),
    ("light_volume", &["light_volume.wgsl"]),
    ("light_fade", &["light_fade.wgsl"]),
    ("exposure", &["exposure.wgsl"]),
    ("auto_exposure", &["auto_exposure.wgsl"]),
    ("atmosphere", &["atmosphere.wgsl"]),
    ("sky", &["tone.wgsl", "clouds_c1.wgsl", "sky_milky_way.wgsl", "sky.wgsl"]),
    (
        "sky_disc_splat",
        &["tone.wgsl", "clouds_c1.wgsl", "sky_milky_way.wgsl", "sky.wgsl", "sky_disc_splat.wgsl"],
    ),
    ("sky_stars", &["tone.wgsl", "clouds_c1.wgsl", "sky_milky_way.wgsl", "sky.wgsl", "sky_stars.wgsl"]),
    ("clouds_march", &["tone.wgsl", "aerial.wgsl", "clouds_common.wgsl", "clouds_march.wgsl"]),
    ("clouds_shadow_map", &["clouds_common.wgsl", "clouds_shadow_map.wgsl"]),
    ("clouds_composite", &["tone.wgsl", "clouds_composite.wgsl"]),
    ("clouds_dome_march", &["tone.wgsl", "clouds_common.wgsl", "clouds_dome_march.wgsl"]),
    ("clouds_dome_composite", &["tone.wgsl", "aerial.wgsl", "clouds_dome_composite.wgsl"]),
    ("clouds_reproject", &["tone.wgsl", "aerial.wgsl", "clouds_common.wgsl", "clouds_reproject.wgsl"]),
    ("clouds_noise", &["clouds_noise.wgsl"]),
    ("bloom", &["bloom.wgsl"]),
    ("hdr", &["tone.wgsl", "exposure.wgsl", "hdr.wgsl"]),
    ("emitter_splat", &["tone.wgsl", "exposure.wgsl", "emitter_splat.wgsl"]),
    ("haze", &["tone.wgsl", "light_fetch.wgsl", "haze.wgsl"]),
    ("haze_composite", &["haze_composite.wgsl"]),
    ("rain", &["rain.wgsl"]),
    ("fluid", &["fluid.wgsl"]),
    ("fluid_response", &["fluid_response.wgsl"]),
    ("fluid_vis", &["fluid_vis.wgsl"]),
    ("topk", &["topk.wgsl"]),
    ("topk_composite", &["topk_composite.wgsl"]),
];

/// Every WGSL module compiled in headless Chrome (Tint), with a planted module as its control
/// (S25's second interim review, I1). Every `.wgsl` file of the renderer must be in a module.
fn wgsl_in_chrome(root: &Path) -> Result<(), String> {
    let dir = root.join("crates/cav-render/src");
    let listed: Vec<&str> = WGSL_MODULES.iter().flat_map(|(_, files)| files.iter().copied()).collect();
    for entry in std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".wgsl") && !listed.contains(&name.as_str()) {
            return Err(format!("{name} is in no module of `WGSL_MODULES` (xtask/src/web.rs): add it"));
        }
    }
    let chrome = chrome()?;
    let mut command = crate::gentle("node");
    command.current_dir(&dir).arg(root.join("scripts/wgsl_tint.mjs")).arg(chrome);
    for (name, files) in WGSL_MODULES {
        command.arg(format!("{name}={}", files.join("+")));
    }
    step("WGSL compiled by Chrome (Tint)", command)
}

/// Builds `target/web/dist`.
pub fn build(root: &Path) -> Result<(), String> {
    let bindgen = wasm_bindgen_version(root)?;
    check_tool(
        "wasm-bindgen",
        &["--version"],
        &format!("wasm-bindgen {bindgen}"),
        &format!(
            "cargo install wasm-bindgen-cli --version {bindgen} --locked (or the release's prebuilt binary)"
        ),
    )?;
    check_tool(
        "wasm-opt",
        &["--version"],
        &format!("({BINARYEN})"),
        &format!("binaryen {BINARYEN} from https://github.com/WebAssembly/binaryen/releases/tag/{BINARYEN}"),
    )?;
    step(
        "build (wasm32, profile web)",
        cargo(
            root,
            &[
                "build",
                "--profile",
                "web",
                "--target",
                TARGET,
                "-p",
                "cav-app",
                "--no-default-features",
                "--bin",
                "cav-web",
            ],
        ),
    )?;
    let dist = root.join(DIST);
    if dist.exists() {
        std::fs::remove_dir_all(&dist).map_err(|e| format!("{}: not emptied: {e}", dist.display()))?;
    }
    // Where cargo put it: `CARGO_TARGET_DIR` when set (a relative one is the workspace's), else `target/`.
    let target_dir =
        std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| root.join("target"), |d| root.join(d));
    let built = target_dir.join(TARGET).join("web").join("cav-web.wasm");
    let mut bindgen = crate::gentle("wasm-bindgen");
    bindgen.current_dir(root).args(["--target", "web", "--no-typescript", "--out-dir", DIST, "--out-name"]);
    bindgen.arg("cavendish").arg(&built);
    step("wasm-bindgen", bindgen)?;
    let module = dist.join("cavendish_bg.wasm");
    let before = size(&module)?;
    let mut opt = crate::gentle("wasm-opt");
    opt.args(["-O2", "-o"]).arg(&module).arg(&module).args(FEATURES);
    step("wasm-opt -O2", opt)?;
    let after = size(&module)?;
    let rev = revision(root);
    stage_web_files(root, &root.join("crates/cav-app/web"), &dist, &rev, after)?;
    eprintln!(
        "xtask: web: {DIST}: cav-web.wasm {} bytes from cargo, {before} after wasm-bindgen, {after} after wasm-opt; \
         cavendish.js {} bytes",
        size(&built)?,
        size(&dist.join("cavendish.js"))?
    );
    Ok(())
}

/// The engine's numbers in wasm, under wasm-bindgen's runner in Node.js, against the native ones.
fn equivalence(root: &Path) -> Result<(), String> {
    let numbers = root.join("target/web/equivalence-native.txt");
    let numbers = numbers.to_string_lossy().replace('\\', "/");
    let mut native =
        cargo(root, &["test", "-p", "cav-engine", "--test", "web_equivalence", "--", "--ignored"]);
    native.env("CAV_WEB_EQUIVALENCE", &numbers);
    step("equivalence: native numbers", native)?;
    // The voxel job through the wire (8 to 9 s, so not in `quick`: S17's second review, item 1).
    let wire = cargo(
        root,
        &[
            "test",
            "-p",
            "cav-engine",
            "--lib",
            "--",
            "--ignored",
            "a_voxel_job_through_the_wire_is_the_same_bits",
        ],
    );
    step("equivalence: a voxel job through the wire", wire)?;
    // The wasm test's own lints (it builds the native numbers in, so it is linted after them).
    let mut lint = cargo(
        root,
        &[
            "clippy",
            "--target",
            TARGET,
            "-p",
            "cav-engine",
            "--test",
            "web_equivalence",
            "--quiet",
            "--",
            "-D",
            "warnings",
        ],
    );
    lint.env("CAV_WEB_EQUIVALENCE", &numbers);
    step("clippy (wasm32, the equivalence test)", lint)?;
    check_tool("wasm-bindgen-test-runner", &["--version"], "", "it comes with wasm-bindgen-cli")?;
    // In the `web` profile: the optimisation, LTO and overflow checks the page is built with.
    let mut wasm = cargo(
        root,
        &[
            "test",
            "--profile",
            "web",
            "--target",
            TARGET,
            "-p",
            "cav-engine",
            "--test",
            "web_equivalence",
            "--",
            "--nocapture",
        ],
    );
    wasm.env("CAV_WEB_EQUIVALENCE", &numbers)
        .env("CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER", "wasm-bindgen-test-runner");
    step("equivalence: wasm against native (Node.js)", wasm)?;
    audio_equivalence(root)
}

/// Offline audio bytes (`SA-7` & `SA-20`) in wasm under wasm-bindgen's runner in Node.js, held to
/// the native bytes bit for bit (`0` differing bytes).
fn audio_equivalence(root: &Path) -> Result<(), String> {
    let bytes_path = root.join("target/web/audio-equivalence-native.bin");
    let bytes_path = bytes_path.to_string_lossy().replace('\\', "/");
    let mut native =
        cargo(root, &["test", "-p", "cav-audio", "--test", "web_equivalence", "--", "--ignored"]);
    native.env("CAV_AUDIO_WEB_EQUIVALENCE", &bytes_path);
    step("audio equivalence: native bytes", native)?;

    let mut lint = cargo(
        root,
        &[
            "clippy",
            "--target",
            TARGET,
            "-p",
            "cav-audio",
            "--test",
            "web_equivalence",
            "--quiet",
            "--",
            "-D",
            "warnings",
        ],
    );
    lint.env("CAV_AUDIO_WEB_EQUIVALENCE", &bytes_path);
    step("clippy (wasm32, audio equivalence test)", lint)?;

    let mut wasm = cargo(
        root,
        &[
            "test",
            "--profile",
            "web",
            "--target",
            TARGET,
            "-p",
            "cav-audio",
            "--test",
            "web_equivalence",
            "--",
            "--nocapture",
        ],
    );
    wasm.env("CAV_AUDIO_WEB_EQUIVALENCE", &bytes_path)
        .env("CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER", "wasm-bindgen-test-runner");
    step("audio equivalence: wasm against native (SA-7 & SA-20, Node.js)", wasm)
}

/// The wasm-bindgen version `Cargo.lock` holds.
fn wasm_bindgen_version(root: &Path) -> Result<String, String> {
    let lock = std::fs::read_to_string(root.join("Cargo.lock")).map_err(|e| format!("Cargo.lock: {e}"))?;
    lock_version(&lock, "wasm-bindgen").ok_or_else(|| "Cargo.lock has no wasm-bindgen".into())
}

/// The version of package `name` in a lock file's text.
fn lock_version(lock: &str, name: &str) -> Option<String> {
    let mut lines = lock.lines();
    while let Some(line) = lines.next() {
        if line == format!("name = \"{name}\"") {
            let version = lines.next()?.strip_prefix("version = \"")?.strip_suffix('"')?;
            return Some(version.to_owned());
        }
    }
    None
}

/// Runs `tool` with `args` and fails, saying how to get it, unless its output contains `wanted`.
fn check_tool(tool: &str, args: &[&str], wanted: &str, install: &str) -> Result<(), String> {
    let output =
        crate::gentle(tool).args(args).output().map_err(|e| format!("{tool}: not found ({e}); {install}"))?;
    let said = String::from_utf8_lossy(&output.stdout);
    if said.contains(wanted) {
        Ok(())
    } else {
        Err(format!("{tool} says `{}`; this build needs `{wanted}`: {install}", said.trim()))
    }
}

fn size(path: &Path) -> Result<u64, String> {
    std::fs::metadata(path).map(|m| m.len()).map_err(|e| format!("{}: {e}", path.display()))
}

/// Text files under `crates/cav-app/web` into which `{{revision}}` (and in `index.html`,
/// `{{wasm_bytes}}`) is stamped so every asset address carries `?v=…` across CDN redeployments and
/// the progress bar knows the uncompressed `.wasm` size even under `Content-Encoding: gzip`.
const STAMPED_FILES: [&str; 4] = ["index.html", "start.js", "worker.js", "audio-worklet.js"];

/// Static assets under `crates/cav-app/web` copied unchanged into `target/web/dist`.
const STATIC_FILES: [&str; 8] = [
    "audio-worklet-env.js",
    "favicon.svg",
    "favicon.ico",
    "apple-touch-icon.png",
    "icon-192.png",
    "icon-512.png",
    "site.webmanifest",
    "social-preview.jpg",
];

/// Dark and light animated Cavendish icons copied from `docs/readme/icon/anim-colour/` into
/// `target/web/dist/` for the loading screen's `<picture>`.
const LOGO_GIFS: [(&str, &str); 2] = [
    ("docs/readme/icon/anim-colour/cavendish-icon-anim-dark-256.gif", "logo-anim-dark.gif"),
    ("docs/readme/icon/anim-colour/cavendish-icon-anim-light-256.gif", "logo-anim-light.gif"),
];

/// Stages the page's files from `web_dir` and `root` into `dist`, stamping `{{revision}}` with
/// `rev` and `{{wasm_bytes}}` with `wasm_bytes`, and refusing any file that lacks its placeholders
/// or retains an unreplaced `{{`.
fn stage_web_files(
    root: &Path,
    web_dir: &Path,
    dist: &Path,
    rev: &str,
    wasm_bytes: u64,
) -> Result<(), String> {
    if rev.is_empty() || !rev.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')) {
        return Err(format!("web revision `{rev}` is not a plain URL-safe token"));
    }
    if wasm_bytes == 0 {
        return Err("wasm_bytes must be non-zero".into());
    }
    let wasm_bytes = wasm_bytes.to_string();
    for file in STAMPED_FILES {
        let source = std::fs::read_to_string(web_dir.join(file))
            .map_err(|e| format!("{}/{file}: {e}", web_dir.display()))?;
        if !source.contains("{{revision}}") {
            return Err(format!("{file} has no `{{{{revision}}}}` placeholder to stamp"));
        }
        if file == "index.html" && !source.contains("{{wasm_bytes}}") {
            return Err("index.html has no `{{wasm_bytes}}` placeholder to stamp".into());
        }
        let stamped = source.replace("{{revision}}", rev).replace("{{wasm_bytes}}", &wasm_bytes);
        if stamped.contains("{{") {
            return Err(format!("{file} still holds an unreplaced template marker after stamping"));
        }
        std::fs::write(dist.join(file), stamped).map_err(|e| format!("{}/{file}: {e}", dist.display()))?;
    }
    for file in STATIC_FILES {
        std::fs::copy(web_dir.join(file), dist.join(file))
            .map_err(|e| format!("{}/{file}: {e}", web_dir.display()))?;
    }
    for (source, dest) in LOGO_GIFS {
        std::fs::copy(root.join(source), dist.join(dest)).map_err(|e| format!("{source}: {e}"))?;
    }
    Ok(())
}

/// The commit the page is built from, as git names it (`GITHUB_SHA` in the workflow is the same).
fn revision(root: &Path) -> String {
    crate::gentle("git")
        .current_dir(root)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map_or_else(
            || "unknown".to_owned(),
            |output| String::from_utf8_lossy(&output.stdout).trim().to_owned(),
        )
}

/// A static server for `target/web/dist` on `127.0.0.1`, in this process: the files under that
/// folder (`index.html`, the glue, the module with `application/wasm`), nothing else. It stops
/// when the returned [`Server`] is dropped. For the demo and `cargo xtask web serve`; not for the
/// internet.
///
/// What keeps it to its folder and keeps it answering:
/// - a request's path is a plain relative path of letters, digits, `.`, `-` and `_` between
///   slashes ([`resolve`]): absolute paths, drive letters, backslashes, `..` and `.`, empty parts
///   and every encoded form (`%`) are refused, and the file found must still be under the
///   folder once both are made canonical (a link out of it is refused too);
/// - each connection has a thread of its own, at most [`MAX_CONNECTIONS`] at once (one more is
///   closed at once), and a read or a write that stalls for [`IO_TIMEOUT`] ends its connection:
///   an idle socket (a browser's speculative preconnect) holds one thread for that long, never
///   the server.
pub struct Server {
    /// The port it listens on.
    pub port: u16,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// The most connections served at once.
pub const MAX_CONNECTIONS: usize = 16;
/// How long a connection may wait for the client's next bytes, or the client for its answer.
pub const IO_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
/// The longest request head read: a line longer than this ends the connection.
const MAX_HEAD: u64 = 16 << 10;

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Serves `dir` on `127.0.0.1:port` (0: any free port).
pub fn serve(dir: &Path, port: u16) -> Result<Server, String> {
    serve_for(dir, port, IO_TIMEOUT)
}

/// [`serve`] with a stated timeout for a connection's reads and writes.
fn serve_for(dir: &Path, port: u16, timeout: std::time::Duration) -> Result<Server, String> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let dir = dir.canonicalize().map_err(|e| format!("{}: {e}", dir.display()))?;
    let listener = std::net::TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("serving: {e}"))?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let stopped = std::sync::Arc::clone(&stop);
    let dir = std::sync::Arc::new(dir);
    let open = std::sync::Arc::new(AtomicUsize::new(0));
    let thread = std::thread::spawn(move || {
        while !stopped.load(Ordering::Relaxed) {
            let Ok((stream, _)) = listener.accept() else {
                std::thread::sleep(std::time::Duration::from_millis(10));
                continue;
            };
            if open.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
                open.fetch_sub(1, Ordering::SeqCst);
                drop(stream);
                continue;
            }
            let (dir, done) = (std::sync::Arc::clone(&dir), std::sync::Arc::clone(&open));
            let spawned = std::thread::Builder::new().name("xtask-serve".into()).spawn(move || {
                answer(&stream, &dir, timeout);
                done.fetch_sub(1, Ordering::SeqCst);
            });
            if spawned.is_err() {
                open.fetch_sub(1, Ordering::SeqCst);
            }
        }
    });
    Ok(Server { port, stop, thread: Some(thread) })
}

/// Answers one connection: one request, then closed.
fn answer(stream: &std::net::TcpStream, dir: &Path, timeout: std::time::Duration) {
    use std::io::{BufRead, BufReader, Read, Write};
    if stream.set_nonblocking(false).is_err()
        || stream.set_read_timeout(Some(timeout)).is_err()
        || stream.set_write_timeout(Some(timeout)).is_err()
    {
        return;
    }
    let mut reader = BufReader::new(stream.take(MAX_HEAD));
    let mut request = String::new();
    if reader.read_line(&mut request).is_err() {
        return;
    }
    // The rest of the head is read and ignored.
    let mut line = String::new();
    while reader.read_line(&mut line).is_ok_and(|n| n > 2) {
        line.clear();
    }
    let target = request.split(' ').nth(1).unwrap_or("");
    let mut stream = stream;
    match resolve(dir, target).and_then(|(file, name)| Some((std::fs::read(file).ok()?, name))) {
        Some((bytes, name)) => {
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\n\
                 Connection: close\r\n\r\n",
                content_type(&name),
                bytes.len()
            );
            let _ = stream.write_all(&bytes);
        }
        None => {
            let _ =
                write!(stream, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        }
    }
}

/// The file under `dir` (canonical) a request's target names, with its path as asked; `None`
/// for anything that is not a plain relative path to a file under `dir`. `/` is `index.html`;
/// a query (`?…`) is ignored.
fn resolve(dir: &Path, target: &str) -> Option<(std::path::PathBuf, String)> {
    let path = target.split('?').next()?;
    let path = path.strip_prefix('/')?;
    let path = if path.is_empty() { "index.html" } else { path };
    let plain = |part: &str| {
        !part.is_empty()
            && part != "."
            && part != ".."
            && part.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    };
    if !path.split('/').all(plain) {
        return None;
    }
    let file = dir.join(path).canonicalize().ok()?;
    (file.starts_with(dir) && file.is_file()).then(|| (file, path.to_owned()))
}

/// The media type a file of the page is served as.
fn content_type(path: &str) -> &'static str {
    match path.rsplit('.').next() {
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "text/javascript",
        Some("wasm") => "application/wasm",
        Some("gif") => "image/gif",
        Some("png") => "image/png",
        Some("svg") => "image/svg+xml",
        Some("ico") => "image/x-icon",
        Some("jpg") => "image/jpeg",
        Some("webmanifest") => "application/manifest+json",
        _ => "application/octet-stream",
    }
}

/// `cargo xtask web serve [--exit-after <seconds>]`: serves the built page on port 8000 until
/// the process is stopped, or for `exit_after` and then stops by itself. Scripts and agents
/// always give a time: on Windows, stopping `cargo` does not stop the `xtask.exe` it started.
pub fn serve_forever(root: &Path, exit_after: Option<std::time::Duration>) -> Result<(), String> {
    let dist = root.join(DIST);
    if !dist.join("index.html").is_file() {
        return Err(format!("{DIST} has no page: `cargo xtask web build` first"));
    }
    let server = serve(&dist, 8000)?;
    match exit_after {
        Some(time) => {
            eprintln!(
                "xtask: serving {DIST} at http://127.0.0.1:{}/ for {} s (Ctrl-C stops it sooner)",
                server.port,
                time.as_secs()
            );
            std::thread::sleep(time);
            drop(server);
            eprintln!("xtask: stopped serving after {} s", time.as_secs());
            Ok(())
        }
        None => {
            eprintln!("xtask: serving {DIST} at http://127.0.0.1:{}/ (Ctrl-C stops it)", server.port);
            loop {
                std::thread::park();
            }
        }
    }
}

/// The seconds of `--exit-after <seconds>`: a whole number from 1 to a day.
pub fn exit_after(seconds: &str) -> Result<std::time::Duration, String> {
    match seconds.parse::<u64>() {
        Ok(s) if (1..=86_400).contains(&s) => Ok(std::time::Duration::from_secs(s)),
        _ => Err(format!("--exit-after wants whole seconds from 1 to 86400, not `{seconds}`")),
    }
}

/// A browser with WebGPU to take pictures with, headless: `CAV_CHROME` if set, else Chrome or Edge
/// where they are usually installed.
pub fn chrome() -> Result<std::path::PathBuf, String> {
    if let Ok(path) = std::env::var("CAV_CHROME") {
        return Ok(path.into());
    }
    let candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "/usr/bin/google-chrome",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ];
    candidates
        .iter()
        .map(std::path::PathBuf::from)
        .find(|path| path.is_file())
        .ok_or_else(|| "no Chrome or Edge found: set CAV_CHROME to one".into())
}

#[cfg(test)]
mod serving {
    use super::*;

    #[test]
    fn the_server_gives_the_module_its_type_and_nothing_outside() {
        use std::io::{Read, Write};
        let dir = std::env::temp_dir().join(format!("cav-xtask-serve-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("index.html"), "<p>hi</p>").unwrap();
        std::fs::write(dir.join("m.wasm"), [0, 97, 115, 109]).unwrap();
        std::fs::write(dir.join("a.gif"), b"GIF89a").unwrap();
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("sub").join("inner.js"), "x").unwrap();
        let server = serve(&dir, 0).unwrap();
        let get = |path: &str| {
            let mut stream = std::net::TcpStream::connect(("127.0.0.1", server.port)).unwrap();
            write!(stream, "GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
            let mut said = String::new();
            stream.read_to_string(&mut said).unwrap();
            said
        };
        let page = get("/");
        assert!(
            page.starts_with("HTTP/1.1 200") && page.contains("text/html") && page.ends_with("<p>hi</p>")
        );
        assert!(get("/m.wasm").contains("Content-Type: application/wasm"));
        assert!(get("/a.gif").contains("Content-Type: image/gif"));
        assert!(get("/sub/inner.js?v=1").starts_with("HTTP/1.1 200"), "a file in a folder, a query ignored");
        // Control arms: a missing file and every way out of the folder are not served. The
        // file outside is real and readable, so a 404 is the server refusing, not a miss.
        assert!(get("/nothing.js").starts_with("HTTP/1.1 404"));
        let outside = dir.parent().unwrap().join(format!("cav-xtask-outside-{}.txt", std::process::id()));
        std::fs::write(&outside, "secret").unwrap();
        let name = outside.file_name().unwrap().to_string_lossy().into_owned();
        let absolute = outside.to_string_lossy().replace('\\', "/");
        let escapes = [
            format!("/../{name}"),
            format!("/sub/../../{name}"),
            format!("/{absolute}"), // `/C:/…/x`: a drive letter
            format!("//{}", absolute.trim_start_matches('/')), // `//C:/…` or `//tmp/…`
            format!("/..\\{name}"), // a backslash
            format!("/sub\\..\\..\\{name}"),
            format!("/%2e%2e/{name}"),   // encoded dots
            format!("/..%2f{name}"),     // an encoded slash
            format!("/%2E%2E%5C{name}"), // encoded backslash
            "/./index.html".to_owned(),  // a `.` part
            "/sub//inner.js".to_owned(), // an empty part
        ];
        for escape in &escapes {
            let said = get(escape);
            assert!(said.starts_with("HTTP/1.1 404"), "{escape} was served: {said}");
            assert!(!said.contains("secret"), "{escape}");
        }
        // The resolver alone, with the checks the server makes: a plain path inside resolves.
        let canonical = dir.canonicalize().unwrap();
        assert!(resolve(&canonical, "/sub/inner.js").is_some());
        assert!(resolve(&canonical, &format!("/{absolute}")).is_none());
        std::fs::remove_file(&outside).unwrap();
        drop(server);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_idle_connection_does_not_stop_the_server() {
        use std::io::{Read, Write};
        let dir = std::env::temp_dir().join(format!("cav-xtask-idle-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("index.html"), "<p>hi</p>").unwrap();
        // A short timeout, so that the control below can wait it out.
        let timeout = std::time::Duration::from_millis(400);
        let server = serve_for(&dir, 0, timeout).unwrap();
        let get = || {
            let mut stream = std::net::TcpStream::connect(("127.0.0.1", server.port)).unwrap();
            stream.set_read_timeout(Some(std::time::Duration::from_secs(3))).unwrap();
            write!(stream, "GET / HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
            let mut said = String::new();
            let _ = stream.read_to_string(&mut said);
            said
        };
        // Speculative preconnects: sockets opened and never written to, more than one.
        let idle: Vec<_> =
            (0..3).map(|_| std::net::TcpStream::connect(("127.0.0.1", server.port)).unwrap()).collect();
        std::thread::sleep(std::time::Duration::from_millis(100));
        let started = std::time::Instant::now();
        let page = get();
        assert!(page.starts_with("HTTP/1.1 200"), "a request behind idle sockets: {page:?}");
        assert!(started.elapsed() < timeout, "it waited for an idle socket's timeout");
        // Control: the cap is real. With every slot held by an idle socket a request is closed
        // unanswered; once the idle ones time out (still open on this side) it answers again.
        let more: Vec<_> = (0..MAX_CONNECTIONS)
            .map(|_| std::net::TcpStream::connect(("127.0.0.1", server.port)).unwrap())
            .collect();
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert_eq!(get(), "", "a connection past the cap is closed at once");
        std::thread::sleep(timeout * 2);
        assert!(get().starts_with("HTTP/1.1 200"), "the idle sockets timed out");
        drop((idle, more));
        drop(server);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Where a `cfg` on the target's architecture may appear (`docs/extending/the-web-build.md`):
/// only on a module's declaration, choosing a platform seam's module, so that everything else
/// is one path for both. Answers each place in `text` (one file's) that breaks the rule, as
/// `line: text`.
#[cfg(test)]
fn stray_cfgs(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut stray = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let code = line.split("//").next().unwrap_or_default();
        if !code.contains("target_arch") {
            continue;
        }
        let next = lines.get(index + 1).map_or("", |next| next.trim_start());
        let declares = code.trim_start().starts_with("#[cfg(")
            && (next.starts_with("#[path") || next.starts_with("mod ") || next.starts_with("pub mod "));
        if !declares {
            stray.push(format!("{}: {}", index + 1, line.trim()));
        }
    }
    stray
}

#[cfg(test)]
mod seams {
    use super::stray_cfgs;

    /// Every `.rs` file under `dir`.
    fn sources(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                sources(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }

    #[test]
    fn only_the_seams_name_the_target() {
        // Every crate's own code (`src/`): a `cfg(target_arch …)` only where a seam chooses its
        // module. (Tests may name the target: the web equivalence is a wasm test.)
        let mut files = Vec::new();
        for krate in std::fs::read_dir(crate::root().join("crates")).unwrap() {
            let src = krate.unwrap().path().join("src");
            if src.is_dir() {
                sources(&src, &mut files);
            }
        }
        assert!(files.len() > 50, "the crates' sources were not found");
        let stray: Vec<String> = files
            .iter()
            .flat_map(|file| {
                let text = std::fs::read_to_string(file).unwrap();
                stray_cfgs(&text).into_iter().map(move |at| format!("{}:{at}", file.display()))
            })
            .collect();
        assert!(
            stray.is_empty(),
            "cfg(target_arch) outside a seam's module declaration:\n{}",
            stray.join("\n")
        );
        // Control arms: a cfg on a statement, on a function, a cfg_attr and a cfg! are found; a
        // seam's declaration (with or without #[path]) and a comment are not.
        let seam = "#[cfg(not(target_arch = \"wasm32\"))]\n#[path = \"x/native.rs\"]\nmod platform;\n\
                    #[cfg(target_arch = \"wasm32\")]\npub mod web;\n// target_arch is chosen above\n";
        assert!(stray_cfgs(seam).is_empty());
        for wrong in [
            "fn f() {\n    #[cfg(target_arch = \"wasm32\")]\n    crate::web::after_frame();\n}\n",
            "#[cfg(target_arch = \"wasm32\")]\nfn only_on_the_web() {}\n",
            "#![cfg_attr(target_arch = \"wasm32\", allow(clippy::x))]\n",
            "let web = cfg!(target_arch = \"wasm32\");\n",
        ] {
            assert_eq!(stray_cfgs(wrong).len(), 1, "{wrong}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lock_names_wasm_bindgens_version() {
        let lock = "[[package]]\nname = \"wasm-bindgen-futures\"\nversion = \"0.4.80\"\n\n\
                    [[package]]\nname = \"wasm-bindgen\"\nversion = \"0.2.130\"\n";
        assert_eq!(lock_version(lock, "wasm-bindgen").as_deref(), Some("0.2.130"));
        // Control: a name that is only a prefix of another is not found in it.
        assert_eq!(lock_version(lock, "wasm"), None);
        // The real lock has one, and the version the workflow and the tier pin.
        let real = std::fs::read_to_string(crate::root().join("Cargo.lock")).unwrap();
        assert!(lock_version(&real, "wasm-bindgen").is_some());
    }

    #[test]
    fn start_js_falls_back_from_streaming_and_retries_transient_loads() {
        let root = crate::root();
        let output = crate::gentle("node")
            .current_dir(&root)
            .arg(root.join("scripts/web_start_test.mjs"))
            .output()
            .expect("node runs scripts/web_start_test.mjs");
        assert!(
            output.status.success(),
            "scripts/web_start_test.mjs failed ({}):\n{}{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn audio_worklet_js_runs_wire_protocol_without_shared_array_buffer() {
        let root = crate::root();
        let output = crate::gentle("node")
            .current_dir(&root)
            .arg(root.join("scripts/web_audio_worklet_test.mjs"))
            .output()
            .expect("node runs scripts/web_audio_worklet_test.mjs");
        assert!(
            output.status.success(),
            "scripts/web_audio_worklet_test.mjs failed ({}):\n{}{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn web_build_stamps_the_revision_across_the_page_and_its_scripts() {
        let root = crate::root();
        let web_dir = root.join("crates/cav-app/web");
        let dist = std::env::temp_dir().join(format!("cav-xtask-stamp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dist);
        std::fs::create_dir_all(&dist).unwrap();
        let rev = "6f90c272deadbeef";
        let wasm_bytes = 10_305_032u64;
        stage_web_files(&root, &web_dir, &dist, rev, wasm_bytes).unwrap();

        let index = std::fs::read_to_string(dist.join("index.html")).unwrap();
        let start_js = std::fs::read_to_string(dist.join("start.js")).unwrap();
        let worker_js = std::fs::read_to_string(dist.join("worker.js")).unwrap();
        let worklet_js = std::fs::read_to_string(dist.join("audio-worklet.js")).unwrap();
        assert!(index.contains(&format!("<meta name=\"revision\" content=\"{rev}\">")));
        assert!(index.contains(&format!("<meta name=\"wasm-bytes\" content=\"{wasm_bytes}\">")));
        assert!(index.contains(&format!("srcset=\"logo-anim-light.gif?v={rev}\"")));
        assert!(index.contains(&format!("src=\"logo-anim-dark.gif?v={rev}\"")));
        assert!(index.contains(&format!("src=\"start.js?v={rev}\"")));
        assert!(start_js.contains(&format!("\"?v={rev}\"")));
        assert!(worker_js.contains(&format!("\"./cavendish.js?v={rev}\"")));
        assert!(worklet_js.contains(&format!("\"./audio-worklet-env.js?v={rev}\"")));
        assert!(worklet_js.contains(&format!("\"./cavendish.js?v={rev}\"")));
        for (name, text) in [
            ("index.html", &index),
            ("start.js", &start_js),
            ("worker.js", &worker_js),
            ("audio-worklet.js", &worklet_js),
        ] {
            assert!(!text.contains("{{"), "{name} kept an unreplaced placeholder");
        }
        // CSP invariants: same-origin scripts + wasm compilation only, explicit worker/connect/img
        // directives, and never `'unsafe-eval'` or inline script.
        for wanted in [
            "default-src 'self'",
            "script-src 'self' 'wasm-unsafe-eval'",
            "worker-src 'self'",
            "connect-src 'self'",
            "img-src 'self' data: blob:",
            "style-src 'self' 'unsafe-inline'",
        ] {
            assert!(index.contains(wanted), "index.html CSP lacks `{wanted}`");
        }
        assert!(!index.contains("script-src 'self' 'unsafe-inline'"));
        assert!(!index.contains(" 'unsafe-eval'"));
        for file in STATIC_FILES {
            assert!(dist.join(file).is_file(), "{file} was not staged");
        }
        for (_, dest) in LOGO_GIFS {
            let bytes = std::fs::read(dist.join(dest)).expect("animated logo GIF staged");
            assert!(bytes.starts_with(b"GIF89a"), "{dest} is not a GIF89a image");
        }

        // The stamped `dist/start.js` itself passes the full Node loader test suite too.
        let output = crate::gentle("node")
            .current_dir(&root)
            .arg(root.join("scripts/web_start_test.mjs"))
            .arg(dist.join("start.js"))
            .output()
            .expect("node runs scripts/web_start_test.mjs on stamped start.js");
        assert!(
            output.status.success(),
            "stamped start.js failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );

        // Control arms: missing `{{revision}}`, missing `{{wasm_bytes}}`, stray `{{other}}`, zero
        // wasm size and an unsafe revision all fail.
        let broken = dist.join("broken");
        std::fs::create_dir_all(&broken).unwrap();
        for file in STAMPED_FILES.into_iter().chain(STATIC_FILES) {
            std::fs::copy(web_dir.join(file), broken.join(file)).unwrap();
        }
        std::fs::write(broken.join("worker.js"), "import init from \"./cavendish.js\";\n").unwrap();
        let err = stage_web_files(&root, &broken, &dist, rev, wasm_bytes).unwrap_err();
        assert!(err.contains("worker.js") && err.contains("{{revision}}"), "{err}");

        std::fs::copy(web_dir.join("worker.js"), broken.join("worker.js")).unwrap();
        let without_size =
            std::fs::read_to_string(web_dir.join("index.html")).unwrap().replace("{{wasm_bytes}}", "123");
        std::fs::write(broken.join("index.html"), without_size).unwrap();
        let err = stage_web_files(&root, &broken, &dist, rev, wasm_bytes).unwrap_err();
        assert!(err.contains("index.html") && err.contains("{{wasm_bytes}}"), "{err}");

        std::fs::copy(web_dir.join("index.html"), broken.join("index.html")).unwrap();
        std::fs::write(
            broken.join("worker.js"),
            "import init from \"./cavendish.js?v={{revision}}&x={{other}}\";\n",
        )
        .unwrap();
        let err = stage_web_files(&root, &broken, &dist, rev, wasm_bytes).unwrap_err();
        assert!(err.contains("worker.js") && err.contains("unreplaced"), "{err}");

        assert!(stage_web_files(&root, &web_dir, &dist, "bad rev!", wasm_bytes).is_err());
        assert!(stage_web_files(&root, &web_dir, &dist, rev, 0).is_err());

        let _ = std::fs::remove_dir_all(&dist);
    }
}
