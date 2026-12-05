// Starts Cavendish in the page (index.html). WebGPU only (docs/research/web-build-and-pages.md §2):
// a browser without it, or with it but no graphics adapter, is told so plainly, with the browsers
// that work, before the WebAssembly module is fetched at all. Otherwise the module is streamed with
// the page's stamped revision (`?v=…`), reporting live download progress against `<meta
// name="wasm-bytes">` (so gzipped `Content-Length` on GitHub Pages never pushes progress past
// 100%), compiled with `WebAssembly.compile` (avoiding Safari/WebKit's `compileStreaming` failures
// on compressed multi-MB streams), kept for the forward stage's workers (`globalThis.cavendishWasm`,
// read by `src/platform/web.rs`), and started.

const STAMPED_SUFFIX = "?v={{revision}}";
const WASM_ATTEMPTS = 3;
const JS_ATTEMPTS = 2;
const BACKOFF_MS = 300;
const BYTES_PER_MB = 1_000_000;

const WORKING =
  "Open this page in a current Chrome or Edge (Windows, macOS, ChromeOS, Android), Safari 26 or later, " +
  "or Firefox 141 or later on Windows. On Linux, Chrome may need WebGPU switched on in " +
  "<code>chrome://flags</code>. The native application is in the " +
  "<a href=\"https://github.com/Ma1achy/Cavendish\">repository</a>.";

function isStamped(value) {
  return Boolean(value) && !value.includes("{") && !value.includes("}");
}

// Reads `?v=<rev>` from `<meta name="revision">`, falling back to the revision stamped into this
// file, or `""` when neither has been stamped.
export function revisionSuffix(doc = globalThis.document, stamped = STAMPED_SUFFIX) {
  const rev = doc?.querySelector?.('meta[name="revision"]')?.content?.trim() || "";
  if (isStamped(rev)) {
    return `?v=${encodeURIComponent(rev)}`;
  }
  if (isStamped(stamped) && stamped !== "?v=") {
    return stamped;
  }
  return "";
}

// Expected uncompressed `.wasm` byte count: stamped `<meta name="wasm-bytes">` first, falling back
// to `Content-Length` only when no `Content-Encoding` compression is on the wire (GitHub Pages
// serves `Content-Encoding: gzip`, whose `Content-Length` is ~3.9 MB for a ~10.3 MB module).
export function expectedWasmBytes(doc = globalThis.document, response = null) {
  const rawMeta = doc?.querySelector?.('meta[name="wasm-bytes"]')?.content?.trim() || "";
  if (isStamped(rawMeta)) {
    const parsed = Number(rawMeta);
    if (Number.isFinite(parsed) && parsed > 0) {
      return Math.floor(parsed);
    }
  }
  const encoding = response?.headers?.get?.("content-encoding")?.trim()?.toLowerCase() || "";
  if (!encoding || encoding === "identity") {
    const headerLen = Number(response?.headers?.get?.("content-length") || "");
    if (Number.isFinite(headerLen) && headerLen > 0) {
      return Math.floor(headerLen);
    }
  }
  return 0;
}

function formatMb(bytes) {
  return (bytes / BYTES_PER_MB).toFixed(1);
}

// Creates a monotonic `0% -> 100%` progress updater driving `#loading-bar`, `#loading-fill`,
// `#loading-percent` and `#loading-status` inside `#message`.
export function createProgressReporter(doc = globalThis.document, onProgress = null) {
  let highestPercent = 0;
  return (rawPercent, statusText) => {
    const bounded = Math.max(0, Math.min(100, Math.round(rawPercent)));
    highestPercent = Math.max(highestPercent, bounded);
    const bar = doc?.getElementById?.("loading-bar");
    const fill = doc?.getElementById?.("loading-fill");
    const percent = doc?.getElementById?.("loading-percent");
    const status = doc?.getElementById?.("loading-status");
    bar?.setAttribute?.("aria-valuenow", String(highestPercent));
    if (fill?.style) {
      fill.style.width = `${highestPercent}%`;
    }
    if (percent) {
      percent.textContent = `${highestPercent}%`;
    }
    if (status && typeof statusText === "string") {
      status.textContent = statusText;
    }
    onProgress?.({ percent: highestPercent, status: statusText });
  };
}

function waitMs(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function describeError(error) {
  if (error instanceof Error) {
    return error.name && error.name !== "Error" && !error.message.startsWith(error.name)
      ? `${error.name}: ${error.message}`
      : error.message;
  }
  return String(error);
}

export class StageError extends Error {
  constructor(stage, asset, attempts, cause) {
    const detail = describeError(cause);
    const where = asset
      ? `${stage} (${asset}${attempts > 1 ? `, after ${attempts} attempts` : ""})`
      : stage;
    const hint = asset
      ? "Check the network connection or content blockers and reload the page."
      : "Reload the page to try again; the browser's console has the details.";
    super(`Cavendish could not start while ${where}: ${detail}. ${hint}`, { cause });
    this.name = "StageError";
    this.stage = stage;
    this.asset = asset;
    this.attempts = attempts;
  }
}

async function fetchOk(fetchImpl, url, cache) {
  const response = await fetchImpl(url, { cache });
  if (!response.ok) {
    const status = response.statusText ? `${response.status} ${response.statusText}` : `${response.status}`;
    throw new Error(`HTTP ${status} for ${url}`);
  }
  return response;
}

async function readWasmBytes(response, totalBytes, onBytes) {
  if (!response.body || typeof response.body.getReader !== "function") {
    const buffer = await response.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    onBytes(bytes.byteLength, totalBytes || bytes.byteLength);
    return bytes;
  }
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (value && value.byteLength > 0) {
        chunks.push(value);
        received += value.byteLength;
        onBytes(received, totalBytes);
      }
    }
  } catch (error) {
    try {
      await reader.cancel();
    } catch {
      // The stream has already faulted.
    }
    throw error;
  }
  if (chunks.length === 1) {
    return chunks[0];
  }
  const assembled = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    assembled.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return assembled;
}

// Downloads `./cavendish_bg.wasm${suffix}` chunk-by-chunk with live byte progress and compiles it
// via `WebAssembly.compile` (retrying up to `WASM_ATTEMPTS` times on transient CDN/stream resets).
export async function loadWasm(suffix, env = {}) {
  const doc = env.document ?? globalThis.document;
  const fetchImpl = env.fetch ?? globalThis.fetch.bind(globalThis);
  const wasmApi = env.wasm ?? globalThis.WebAssembly;
  const sleep = env.sleep ?? waitMs;
  const attempts = env.wasmAttempts ?? WASM_ATTEMPTS;
  const report = env.report ?? (() => {});
  const wasmUrl = `./cavendish_bg.wasm${suffix}`;
  let lastError;

  for (let attempt = 0; attempt < attempts; attempt += 1) {
    if (attempt > 0) {
      report(5, `Retrying WebAssembly download (attempt ${attempt + 1} of ${attempts})…`);
      await sleep(BACKOFF_MS * attempt);
    } else {
      report(5, "Loading WebAssembly module…");
    }
    const cache = attempt > 0 ? "reload" : "default";
    try {
      const response = await fetchOk(fetchImpl, wasmUrl, cache);
      const total = expectedWasmBytes(doc, response);
      const bytes = await readWasmBytes(response, total, (received, expected) => {
        if (expected > 0) {
          const shownTotal = Math.max(received, expected);
          const pct = 5 + 77 * Math.min(1, received / shownTotal);
          report(pct, `Loading WebAssembly module (${formatMb(received)} / ${formatMb(shownTotal)} MB)…`);
        } else {
          const pct = 5 + 75 * (1 - Math.exp(-received / 8_000_000));
          report(pct, `Loading WebAssembly module (${formatMb(received)} MB)…`);
        }
      });
      report(82, "Compiling WebAssembly module…");
      return await wasmApi.compile(bytes);
    } catch (error) {
      lastError = error;
    }
  }
  throw new StageError("fetching cavendish_bg.wasm", wasmUrl, attempts, lastError);
}

// Dynamically imports `./cavendish.js${suffix}`, retrying once with a fresh query string if the
// first module fetch fails transiently so the browser's module map does not replay a cached
// network rejection.
export async function loadGlue(suffix, env = {}) {
  const importImpl = env.importModule ?? ((specifier) => import(specifier));
  const sleep = env.sleep ?? waitMs;
  const attempts = env.jsAttempts ?? JS_ATTEMPTS;
  const jsUrl = `./cavendish.js${suffix}`;
  let lastError;

  for (let attempt = 0; attempt < attempts; attempt += 1) {
    if (attempt > 0) {
      await sleep(BACKOFF_MS * attempt);
    }
    const sep = jsUrl.includes("?") ? "&" : "?";
    const specifier = attempt === 0 ? jsUrl : `${jsUrl}${sep}retry=${attempt}`;
    try {
      return await importImpl(specifier);
    } catch (error) {
      lastError = error;
    }
  }
  throw new StageError("loading cavendish.js", jsUrl, attempts, lastError);
}

export async function start(env = {}) {
  const doc = env.document ?? globalThis.document;
  const nav = env.navigator ?? globalThis.navigator;
  const globalObj = env.globalObject ?? globalThis;
  const report = env.report ?? createProgressReporter(doc, env.onProgress ?? null);
  const message = doc?.getElementById?.("message");
  const refuse = (said) => {
    doc?.getElementById?.("cavendish")?.remove();
    if (message) {
      message.innerHTML = `<p>${said} ${WORKING}</p>`;
    }
  };

  report(0, "Checking WebGPU adapter…");
  if (!nav || !("gpu" in nav) || !nav.gpu) {
    refuse("<strong>This browser does not offer WebGPU</strong>, which Cavendish draws and computes with.");
    return false;
  }
  let adapter = null;
  try {
    adapter = await nav.gpu.requestAdapter();
  } catch (error) {
    console.warn("WebGPU's adapter request failed:", error);
  }
  if (!adapter) {
    refuse("<strong>This browser offers WebGPU but found no graphics adapter for it</strong>, and Cavendish " +
      "draws and computes with WebGPU: it may be switched off in the browser's settings, or the graphics " +
      "driver blocked.");
    return false;
  }

  const suffix = revisionSuffix(doc, env.stampedSuffix ?? STAMPED_SUFFIX);
  const envWithReport = { ...env, document: doc, report };
  const wasm = await loadWasm(suffix, envWithReport);
  globalObj.cavendishWasm = wasm;
  globalObj.cavendishWorkerUrl = `./worker.js${suffix}`;
  report(92, "Loading browser runtime…");
  const module = await loadGlue(suffix, envWithReport);
  report(97, "Starting Cavendish…");
  try {
    await module.default({ module_or_path: wasm });
  } catch (error) {
    throw new StageError("starting Cavendish", null, 1, error);
  }
  report(100, "Starting Cavendish…");
  return true;
}

function showFatalError(doc, text) {
  doc?.getElementById?.("cavendish")?.remove();
  const message = doc?.getElementById?.("message");
  if (!message) {
    return;
  }
  if (typeof doc?.createElement === "function" && typeof message.replaceChildren === "function") {
    const paragraph = doc.createElement("p");
    paragraph.textContent = text;
    message.replaceChildren(paragraph);
  } else {
    message.textContent = text;
  }
}

export function boot(env = {}) {
  const doc = env.document ?? globalThis.document;
  return start(env).catch((error) => {
    console.error(error);
    const text = error instanceof StageError ? error.message : "Cavendish could not start: " + error;
    showFatalError(doc, text);
    return false;
  });
}

if (typeof document !== "undefined" && !globalThis.__CAVENDISH_NO_AUTOSTART__) {
  boot();
}
