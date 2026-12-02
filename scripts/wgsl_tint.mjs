// Compiles every shipped WGSL module with the browser's own shader compiler (Tint, in Chrome and
// Edge), headless, and fails on any error or warning it reports. naga, which compiles the shaders
// natively and in every gpu test, accepts things the WGSL specification does not (S25's second
// interim review, I1: `a ^ b * c`); the page is compiled by Tint, so the page's modules are
// checked by Tint. Run by `cargo xtask web` and by hand:
//
//   node scripts/wgsl_tint.mjs <chrome.exe> <name>=<file>[+<file>...] ...
//
// A module given as `a.wgsl+b.wgsl` is the files joined by a newline, as the renderer joins them.
// Before the modules, a planted module (`a ^ b * c`) is compiled as the control: if Tint does not
// refuse it, nothing was checked and the run fails.
//
// Chrome is started with a throw-away profile, talked to over the DevTools protocol (Node's own
// WebSocket), and closed here; a tiny server on 127.0.0.1 gives the page a secure context (WebGPU
// is offered only there). Exit status 1 on any message, a refused control, or no adapter.

import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [chrome, ...specs] = process.argv.slice(2);
if (!chrome || specs.length === 0) {
  console.error("usage: node wgsl_tint.mjs <chrome> <name>=<file>[+<file>...] ...");
  process.exit(2);
}
const modules = specs.map((spec) => {
  const [name, files] = spec.split("=");
  return { name, code: files.split("+").map((file) => readFileSync(file, "utf8")).join("\n") };
});
const control = {
  name: "control (planted a ^ b * c)",
  code: "fn f(a: u32, b: u32, c: u32) -> u32 { return a ^ b * c; }\n",
};

const server = createServer((_, answer) => {
  answer.writeHead(200, { "content-type": "text/html" });
  answer.end("<!doctype html><title>wgsl</title>");
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));
const page = `http://127.0.0.1:${server.address().port}/`;

const profile = mkdtempSync(join(tmpdir(), "cav-wgsl-chrome-"));
const browser = spawn(chrome, [
  "--headless=new",
  "--enable-unsafe-webgpu",
  "--no-first-run",
  "--no-default-browser-check",
  "--disable-component-update",
  "--disable-background-networking",
  "--disable-features=OptimizationGuideModelDownloading,OptimizationHintsFetching,OptimizationTargetPrediction,OptimizationHints",
  "--remote-debugging-port=0",
  `--user-data-dir=${profile}`,
  "about:blank",
], { stdio: ["ignore", "ignore", "pipe"] });
const finish = (code) => {
  server.close();
  browser.kill();
  browser.once("exit", () => {
    try { rmSync(profile, { recursive: true, force: true, maxRetries: 20, retryDelay: 250 }); } catch { /* a locked file: left */ }
    process.exit(code);
  });
};
const deadline = setTimeout(() => { console.error("timed out"); finish(1); }, 90_000);

const endpoint = await new Promise((done, fail) => {
  let text = "";
  browser.stderr.on("data", (chunk) => {
    text += chunk;
    const found = text.match(/DevTools listening on (ws:\/\/\S+)/);
    if (found) done(found[1]);
  });
  browser.once("exit", () => fail(new Error("chrome exited before it listened")));
});
const socket = new WebSocket(endpoint);
await new Promise((done) => socket.addEventListener("open", done, { once: true }));
let next = 0;
const waiting = new Map();
socket.addEventListener("message", (event) => {
  const message = JSON.parse(event.data);
  if (message.id !== undefined && waiting.has(message.id)) {
    waiting.get(message.id)(message);
    waiting.delete(message.id);
  }
});
const send = (method, params = {}, sessionId) => new Promise((done) => {
  const id = ++next;
  waiting.set(id, done);
  socket.send(JSON.stringify({ id, method, params, sessionId }));
});

const { result: { targetId } } = await send("Target.createTarget", { url: page });
const { result: { sessionId } } = await send("Target.attachToTarget", { targetId, flatten: true });
await send("Runtime.enable", {}, sessionId);
// The page's address is loaded when the target is made; wait for it before asking for WebGPU.
for (let i = 0; i < 100; i += 1) {
  const ready = await send("Runtime.evaluate", { expression: "location.href", returnByValue: true }, sessionId);
  if (ready.result?.result?.value === page) break;
  await new Promise((done) => setTimeout(done, 50));
}
const expression = `(async () => {
  if (!navigator.gpu) return { error: "this browser offers no WebGPU" };
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return { error: "no WebGPU adapter" };
  const device = await adapter.requestDevice();
  const out = [];
  for (const { name, code } of ${JSON.stringify([control, ...modules])}) {
    const info = await device.createShaderModule({ code }).getCompilationInfo();
    out.push({ name, messages: info.messages.map((m) => ({ type: m.type, line: m.lineNum, text: m.message })) });
  }
  return { out };
})()`;
const said = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, sessionId);
clearTimeout(deadline);
const value = said.result?.result?.value;
if (!value || value.error) {
  console.error(`wgsl_tint: ${value?.error ?? JSON.stringify(said.result ?? said.error)}`);
  finish(1);
} else {
  let failed = false;
  for (const { name, messages } of value.out) {
    const isControl = name === control.name;
    const errors = messages.filter((m) => m.type === "error");
    if (isControl) {
      console.log(`wgsl_tint: ${name}: ${errors.length > 0 ? `refused (${errors[0].text})` : "ACCEPTED: nothing is checked"}`);
      failed ||= errors.length === 0;
    } else {
      console.log(`wgsl_tint: ${name}: ${messages.length === 0 ? "compiles, no messages" : `${messages.length} message(s)`}`);
      for (const m of messages) console.log(`  ${m.type} at line ${m.line}: ${m.text}`);
      failed ||= messages.length > 0;
    }
  }
  finish(failed ? 1 : 0);
}
