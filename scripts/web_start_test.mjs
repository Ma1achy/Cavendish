// Holds `crates/cav-app/web/start.js` to its browser-loading contract in Node.js (no GPU or
// headless browser needed, so `cargo xtask quick` runs it on every commit):
//
//   1. Multi-chunk streaming download updates `#loading-bar`, `#loading-fill`, `#loading-percent`
//      and `#loading-status` monotonically from `0%` to `100%` using `<meta name="wasm-bytes">`,
//      never shooting past `100%` when `Content-Encoding: gzip` gives a smaller `Content-Length`,
//      and compiles via `WebAssembly.compile` even when `WebAssembly.compileStreaming` rejects
//      with `TypeError("Load failed")` (Safari/WebKit).
//   2. Transient `fetch` and dynamic `import()` failures retry with cache-busting and recover,
//      reporting the retry attempt under the loading bar; exhausted retries, HTTP errors and init
//      failures replace `#message` with a clean `<p>` naming the stage, asset, error and reload
//      hint (leaving no frozen progress bar behind).
//   3. Revision suffixes and byte counts ignore unreplaced `{{…}}` placeholders cleanly.

import assert from "node:assert/strict";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

globalThis.__CAVENDISH_NO_AUTOSTART__ = true;

const scriptPath = resolve(process.argv[2] ?? "crates/cav-app/web/start.js");
const {
  StageError,
  boot,
  createProgressReporter,
  expectedWasmBytes,
  loadGlue,
  loadWasm,
  revisionSuffix,
  start,
} = await import(pathToFileURL(scriptPath).href);

// Valid 8-byte empty WebAssembly binary (`\0asm` version 1).
const MINIMAL_WASM = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
assert.equal(WebAssembly.validate(MINIMAL_WASM), true, "fixture must be valid WebAssembly");

// Valid WebAssembly binary padded with a custom section (`id = 0`) so multi-MB chunked streaming
// compiles as a real `WebAssembly.Module` without needing fake `WebAssembly.compile` stubs.
function makePaddedWasm(payloadBytes) {
  const name = new Uint8Array([4, 0x70, 0x61, 0x64, 0x30]); // length-prefixed "pad0"
  let sectionLen = name.byteLength + payloadBytes;
  const leb = [];
  do {
    let byte = sectionLen & 0x7f;
    sectionLen >>>= 7;
    if (sectionLen !== 0) byte |= 0x80;
    leb.push(byte);
  } while (sectionLen !== 0);
  const out = new Uint8Array(8 + 1 + leb.length + name.byteLength + payloadBytes);
  out.set(MINIMAL_WASM, 0);
  out[8] = 0x00; // custom section id
  out.set(leb, 9);
  out.set(name, 9 + leb.length);
  return out;
}

const STREAMED_WASM = makePaddedWasm(1_500_000);
assert.equal(WebAssembly.validate(STREAMED_WASM), true, "padded fixture must be valid WebAssembly");

function makeDom({ revision = "deadbeef", wasmBytes = String(MINIMAL_WASM.byteLength) } = {}) {
  const attrs = new Map([["aria-valuenow", "0"]]);
  const elements = new Map([
    ["cavendish", { removed: false, remove() { this.removed = true; } }],
    [
      "loading-bar",
      {
        setAttribute(k, v) { attrs.set(k, v); },
        getAttribute(k) { return attrs.get(k); },
      },
    ],
    ["loading-fill", { style: { width: "0%" } }],
    ["loading-percent", { textContent: "0%" }],
    ["loading-status", { textContent: "Checking WebGPU adapter…" }],
    [
      "message",
      {
        textContent: "Checking WebGPU adapter…",
        innerHTML: "<div class=\"loader\">…</div>",
        children: ["loader"],
        replaceChildren(...nodes) {
          this.children = nodes;
          this.textContent = nodes.map((n) => n.textContent ?? "").join("");
          this.innerHTML = nodes.map((n) => `<${n.tag}>${n.textContent}</${n.tag}>`).join("");
        },
      },
    ],
  ]);
  return {
    elements,
    document: {
      querySelector(selector) {
        if (selector === 'meta[name="revision"]') {
          return revision === null ? null : { content: revision };
        }
        if (selector === 'meta[name="wasm-bytes"]') {
          return wasmBytes === null ? null : { content: wasmBytes };
        }
        return null;
      },
      getElementById(id) {
        return elements.get(id) ?? null;
      },
      createElement(tag) {
        return { tag, textContent: "" };
      },
    },
  };
}

function wasmResponse(bytes = MINIMAL_WASM, status = 200, statusText = "OK", headers = {}) {
  return new Response(bytes, {
    status,
    statusText,
    headers: { "content-type": "application/wasm", ...headers },
  });
}

function chunkedWasmResponse(bytes, parts, headers = {}) {
  const step = Math.ceil(bytes.byteLength / parts);
  let index = 0;
  const stream = new ReadableStream({
    pull(controller) {
      if (index >= bytes.byteLength) {
        controller.close();
        return;
      }
      const next = Math.min(bytes.byteLength, index + step);
      controller.enqueue(bytes.subarray(index, next));
      index = next;
    },
  });
  return new Response(stream, {
    status: 200,
    statusText: "OK",
    headers: { "content-type": "application/wasm", ...headers },
  });
}

async function withSilencedConsoleError(fn) {
  const original = console.error;
  const logged = [];
  console.error = (...args) => logged.push(args);
  try {
    return { result: await fn(), logged };
  } finally {
    console.error = original;
  }
}

// 1a. Multi-chunk gzipped stream + Safari/WebKit poisoned `compileStreaming`:
// `Content-Encoding: gzip` has a smaller `Content-Length` (500 KB) than the uncompressed 1.5 MB
// `.wasm`, yet `<meta name="wasm-bytes">` keeps progress strictly monotonic in `0%..=100%`!
{
  const fetches = [];
  const updates = [];
  const { document, elements } = makeDom({
    revision: "rev123",
    wasmBytes: String(STREAMED_WASM.byteLength),
  });
  const globalObject = {};
  let receivedWasm = null;
  const importedSpecifiers = [];
  const safariWasm = {
    async compileStreaming() {
      throw new TypeError("Load failed");
    },
    compile: (bytes) => WebAssembly.compile(bytes),
  };
  const gzipHeaders = {
    "content-encoding": "gzip",
    "content-length": "500000",
  };
  const fetchMock = async (url, options) => {
    fetches.push({ url, cache: options?.cache });
    return chunkedWasmResponse(STREAMED_WASM, 4, gzipHeaders);
  };

  // Control arm 1: raw `compileStreaming(fetch(...))` rejects with `TypeError: Load failed`.
  await assert.rejects(
    async () => safariWasm.compileStreaming(await fetchMock("./cavendish_bg.wasm?v=rev123", { cache: "default" })),
    { name: "TypeError", message: "Load failed" }
  );
  // Control arm 2: naive `received / Content-Length` under gzip shoots past 100% (300% here).
  assert.ok(STREAMED_WASM.byteLength / Number(gzipHeaders["content-length"]) > 2.5);
  fetches.length = 0;

  const ok = await start({
    document,
    navigator: { gpu: { requestAdapter: async () => ({}) } },
    globalObject,
    fetch: fetchMock,
    wasm: safariWasm,
    sleep: async () => {},
    onProgress: (entry) => updates.push(entry),
    importModule: async (specifier) => {
      importedSpecifiers.push(specifier);
      return {
        default: async ({ module_or_path }) => {
          receivedWasm = module_or_path;
        },
      };
    },
  });
  assert.equal(ok, true);
  assert.deepEqual(fetches, [{ url: "./cavendish_bg.wasm?v=rev123", cache: "default" }]);
  assert.deepEqual(importedSpecifiers, ["./cavendish.js?v=rev123"]);
  assert.equal(globalObject.cavendishWorkerUrl, "./worker.js?v=rev123");
  assert.ok(receivedWasm instanceof WebAssembly.Module);
  assert.equal(globalObject.cavendishWasm, receivedWasm);

  // Monotonic `0% -> 100%` and every stage status shown in order.
  assert.equal(updates[0].percent, 0);
  assert.equal(updates[0].status, "Checking WebGPU adapter…");
  assert.equal(updates.at(-1).percent, 100);
  for (let i = 1; i < updates.length; i += 1) {
    assert.ok(
      updates[i].percent >= updates[i - 1].percent,
      `non-monotonic progress: ${updates[i - 1].percent}% -> ${updates[i].percent}%`
    );
    assert.ok(updates[i].percent <= 100, `progress exceeded 100%: ${updates[i].percent}%`);
  }
  const statuses = updates.map((u) => u.status);
  assert.ok(statuses.some((s) => /^Loading WebAssembly module \(0\.4 \/ 1\.5 MB\)…$/.test(s)));
  assert.ok(statuses.some((s) => /^Loading WebAssembly module \(1\.5 \/ 1\.5 MB\)…$/.test(s)));
  assert.ok(statuses.includes("Compiling WebAssembly module…"));
  assert.ok(statuses.includes("Loading browser runtime…"));
  assert.ok(statuses.includes("Starting Cavendish…"));
  assert.equal(elements.get("loading-bar").getAttribute("aria-valuenow"), "100");
  assert.equal(elements.get("loading-fill").style.width, "100%");
  assert.equal(elements.get("loading-percent").textContent, "100%");
}

// 1b. Unknown total size (`wasm-bytes` unstamped + `Content-Encoding: gzip`) & non-stream fallback:
// shows downloaded MB without a bogus denominator, and corrupt bytes still fail `WebAssembly.compile`.
{
  const updates = [];
  const unstampedDom = makeDom({ revision: "abc", wasmBytes: "{{wasm_bytes}}" });
  const gzipResp = chunkedWasmResponse(STREAMED_WASM, 2, {
    "content-encoding": "gzip",
    "content-length": "400000",
  });
  assert.equal(expectedWasmBytes(unstampedDom.document, gzipResp), 0);
  assert.equal(
    expectedWasmBytes(
      unstampedDom.document,
      wasmResponse(MINIMAL_WASM, 200, "OK", { "content-length": "8" })
    ),
    8
  );

  const report = createProgressReporter(unstampedDom.document, (u) => updates.push(u));
  const compiled = await loadWasm("?v=abc", {
    document: unstampedDom.document,
    fetch: async () => gzipResp,
    wasm: WebAssembly,
    sleep: async () => {},
    report,
  });
  assert.ok(compiled instanceof WebAssembly.Module);
  assert.ok(updates.some((u) => /^Loading WebAssembly module \(1\.5 MB\)…$/.test(u.status)));
  assert.ok(updates.every((u) => u.percent <= 82));

  // Fallback when `response.body` is absent (`arrayBuffer()` path).
  const noStreamCompiled = await loadWasm("?v=abc", {
    document: unstampedDom.document,
    fetch: async () => ({
      ok: true,
      body: null,
      headers: new Headers({ "content-length": String(MINIMAL_WASM.byteLength) }),
      arrayBuffer: async () => MINIMAL_WASM.buffer.slice(0),
    }),
    wasm: WebAssembly,
    sleep: async () => {},
  });
  assert.ok(noStreamCompiled instanceof WebAssembly.Module);

  // Control arm: corrupt bytes fail `WebAssembly.compile` rather than passing.
  await assert.rejects(
    () =>
      loadWasm("?v=abc", {
        document: unstampedDom.document,
        fetch: async () => wasmResponse(new Uint8Array([0, 1, 2, 3])),
        wasm: WebAssembly,
        sleep: async () => {},
      }),
    (err) => err instanceof StageError && /CompileError/.test(err.message)
  );
}

// 2a. Mid-stream `TypeError("Load failed")` after partial progress retries monotonically and
// shows `"Retrying WebAssembly download (attempt 2 of 3)…"` under the loading bar.
{
  let calls = 0;
  const caches = [];
  const sleeps = [];
  const updates = [];
  const dom = makeDom({ revision: "deadbeef", wasmBytes: String(STREAMED_WASM.byteLength) });
  const report = createProgressReporter(dom.document, (u) => updates.push(u));

  const flakyStreamFetch = async (_url, options) => {
    calls += 1;
    caches.push(options?.cache);
    if (calls === 1) {
      let sentFirst = false;
      const broken = new ReadableStream({
        pull(controller) {
          if (!sentFirst) {
            sentFirst = true;
            controller.enqueue(STREAMED_WASM.subarray(0, 750_000));
            return;
          }
          controller.error(new TypeError("Load failed"));
        },
      });
      return new Response(broken, { status: 200, headers: { "content-type": "application/wasm" } });
    }
    if (calls === 2) {
      throw new TypeError("Load failed");
    }
    return chunkedWasmResponse(STREAMED_WASM, 2);
  };

  // Control arm: without retries (`wasmAttempts: 1`), the transient failure aborts start-up.
  await assert.rejects(
    () =>
      loadWasm("?v=deadbeef", {
        document: dom.document,
        fetch: async () => {
          throw new TypeError("Load failed");
        },
        wasm: WebAssembly,
        wasmAttempts: 1,
        sleep: async () => {},
      }),
    StageError
  );

  const compiled = await loadWasm("?v=deadbeef", {
    document: dom.document,
    fetch: flakyStreamFetch,
    wasm: WebAssembly,
    sleep: async (ms) => sleeps.push(ms),
    report,
  });
  assert.ok(compiled instanceof WebAssembly.Module);
  assert.deepEqual(caches, ["default", "reload", "reload"]);
  assert.deepEqual(sleeps, [300, 600]);
  assert.ok(updates.some((u) => u.status === "Retrying WebAssembly download (attempt 2 of 3)…"));
  assert.ok(updates.some((u) => u.status === "Retrying WebAssembly download (attempt 3 of 3)…"));
  for (let i = 1; i < updates.length; i += 1) {
    assert.ok(updates[i].percent >= updates[i - 1].percent, "progress never jumps backwards on retry");
  }
}

// 2b & 2c. Exhausted `.wasm` retries and non-OK HTTP responses replace `#message` cleanly (removing
// the progress bar) and name the stage + asset + error + reload hint.
{
  const { document, elements } = makeDom({ revision: "deadbeef" });
  const { result, logged } = await withSilencedConsoleError(() =>
    boot({
      document,
      navigator: { gpu: { requestAdapter: async () => ({}) } },
      fetch: async () => {
        throw new TypeError("Load failed");
      },
      wasm: WebAssembly,
      sleep: async () => {},
    })
  );
  assert.equal(result, false);
  assert.equal(logged.length, 1);
  assert.equal(elements.get("cavendish").removed, true);
  assert.equal(elements.get("message").children.length, 1);
  assert.equal(elements.get("message").children[0].tag, "p");
  const said = elements.get("message").textContent;
  assert.match(said, /fetching cavendish_bg\.wasm/);
  assert.match(said, /\.\/cavendish_bg\.wasm\?v=deadbeef/);
  assert.match(said, /after 3 attempts/);
  assert.match(said, /TypeError: Load failed/);
  assert.match(said, /reload the page/i);

  const httpDom = makeDom({ revision: "deadbeef" });
  await withSilencedConsoleError(() =>
    boot({
      document: httpDom.document,
      navigator: { gpu: { requestAdapter: async () => ({}) } },
      fetch: async () => wasmResponse(new Uint8Array(), 404, "Not Found"),
      wasm: WebAssembly,
      sleep: async () => {},
    })
  );
  const httpSaid = httpDom.elements.get("message").textContent;
  assert.match(httpSaid, /fetching cavendish_bg\.wasm/);
  assert.match(httpSaid, /HTTP 404 Not Found for \.\/cavendish_bg\.wasm\?v=deadbeef/);
  assert.match(httpSaid, /reload the page/i);
}

// 2d & 2e. Dynamic `import()` retry busts the module-map URL; exhausted glue and init errors name their stages.
{
  const poisoned = new Set();
  const seen = [];
  const moduleMapImport = async (specifier) => {
    seen.push(specifier);
    if (poisoned.has(specifier)) {
      throw new TypeError("Load failed (cached module-map failure)");
    }
    if (seen.length === 1) {
      poisoned.add(specifier);
      throw new TypeError("Load failed");
    }
    return { default: async () => {} };
  };

  // Control arm: re-importing a poisoned specifier without `&retry=1` fails in a module map.
  const glue = await loadGlue("?v=deadbeef", { importModule: moduleMapImport, sleep: async () => {} });
  assert.equal(typeof glue.default, "function");
  assert.deepEqual(seen, ["./cavendish.js?v=deadbeef", "./cavendish.js?v=deadbeef&retry=1"]);
  await assert.rejects(() => moduleMapImport("./cavendish.js?v=deadbeef"), /cached module-map failure/);

  const glueFailDom = makeDom({ revision: "deadbeef" });
  await withSilencedConsoleError(() =>
    boot({
      document: glueFailDom.document,
      navigator: { gpu: { requestAdapter: async () => ({}) } },
      fetch: async () => wasmResponse(),
      wasm: WebAssembly,
      sleep: async () => {},
      importModule: async () => {
        throw new TypeError("Load failed");
      },
    })
  );
  const glueSaid = glueFailDom.elements.get("message").textContent;
  assert.match(glueSaid, /loading cavendish\.js/);
  assert.match(glueSaid, /\.\/cavendish\.js\?v=deadbeef/);
  assert.match(glueSaid, /after 2 attempts/);
  assert.match(glueSaid, /TypeError: Load failed/);
  assert.match(glueSaid, /reload the page/i);

  const initFailDom = makeDom({ revision: "deadbeef" });
  await withSilencedConsoleError(() =>
    boot({
      document: initFailDom.document,
      navigator: { gpu: { requestAdapter: async () => ({}) } },
      fetch: async () => wasmResponse(),
      wasm: WebAssembly,
      sleep: async () => {},
      importModule: async () => ({
        default: async () => {
          throw new Error("adapter lost");
        },
      }),
    })
  );
  const initSaid = initFailDom.elements.get("message").textContent;
  assert.match(initSaid, /starting Cavendish/);
  assert.match(initSaid, /adapter lost/);
  assert.match(initSaid, /Reload the page/);
}

// 3. Revision suffixes and WebGPU pre-checks.
{
  assert.equal(revisionSuffix(makeDom({ revision: "6f90c272" }).document, "?v={{revision}}"), "?v=6f90c272");
  assert.equal(revisionSuffix(makeDom({ revision: "{{revision}}" }).document, "?v={{revision}}"), "");
  assert.equal(revisionSuffix(makeDom({ revision: null }).document, "?v=6f90c272"), "?v=6f90c272");
  assert.equal(revisionSuffix(makeDom({ revision: "" }).document, "?v={{revision}}"), "");

  let fetched = 0;
  const noGpuDom = makeDom({ revision: "6f90c272" });
  const started = await boot({
    document: noGpuDom.document,
    navigator: {},
    fetch: async () => {
      fetched += 1;
      return wasmResponse();
    },
  });
  assert.equal(started, false);
  assert.equal(fetched, 0);
  assert.match(noGpuDom.elements.get("message").innerHTML, /does not offer WebGPU/);
}
