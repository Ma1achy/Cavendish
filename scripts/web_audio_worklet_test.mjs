// Holds `crates/cav-app/web/audio-worklet.js` and `audio-worklet-env.js` to their AudioWorklet
// contract in Node.js (runs in `cargo xtask quick` without a browser):
//
//   1. `audio-worklet-env.js` supplies UTF-8 `TextDecoder` / `TextEncoder` (`encode` and
//      `encodeInto`) when absent (as in `AudioWorkletGlobalScope`).
//   2. `audio-worklet.js` registers `"cavendish-audio-worklet"`, queues pre-ready `Uint8Array` wire
//      messages, instantiates via `processorOptions.module`, flushes queued wire frames in order,
//      passes planar `Float32Array` left/right buffers to `__cavendishAudioWorklet.process`, and
//      posts status `Uint8Array` frames back via `port.postMessage` (zero `SharedArrayBuffer`).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import vm from "node:vm";

const envPath = resolve(process.argv[2] ?? "crates/cav-app/web/audio-worklet-env.js");
const workletPath = resolve(process.argv[3] ?? "crates/cav-app/web/audio-worklet.js");

const envSource = readFileSync(envPath, "utf8");
const workletSource = readFileSync(workletPath, "utf8");

const stripComments = (src) => src.replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, "");
assert.equal(stripComments(workletSource).includes("SharedArrayBuffer"), false, "worklet must not use SharedArrayBuffer");
assert.equal(stripComments(workletSource).includes("Atomics"), false, "worklet must not use Atomics");
assert.equal(stripComments(envSource).includes("SharedArrayBuffer"), false, "polyfill must not use SharedArrayBuffer");
assert.equal(stripComments("new SharedArrayBuffer(1024)").includes("SharedArrayBuffer"), true, "control arm must catch SharedArrayBuffer");

// 1. Evaluate `audio-worklet-env.js` in a fresh sandbox lacking TextDecoder / TextEncoder.
const sandbox = { String, Uint8Array, Math, Number, Error, Array };
sandbox.globalThis = sandbox;
vm.runInNewContext(envSource, sandbox);

assert.equal(typeof sandbox.TextDecoder, "function");
assert.equal(typeof sandbox.TextEncoder, "function");

const dec = new sandbox.TextDecoder();
const enc = new sandbox.TextEncoder();
const sampleText = "Cavendish R1–R3 🎧";
const encoded = enc.encode(sampleText);
assert.equal(dec.decode(encoded), sampleText);
const intoBuf = new Uint8Array(64);
const intoRes = enc.encodeInto(sampleText, intoBuf);
assert.equal(dec.decode(intoBuf.subarray(0, intoRes.written)), sampleText);

// Control arm: corrupting a byte changes decoded output.
const badBytes = new Uint8Array(encoded);
badBytes[0] ^= 0x01;
assert.notEqual(dec.decode(badBytes), sampleText);

// 2. Transform `audio-worklet.js` ESM imports/exports into a mock AudioWorkletGlobalScope context.
const registered = new Map();
const calls = { inits: [], creates: [], messages: [], processes: [], destroys: [] };
const mockStatusBytes = new Uint8Array([0x43, 0x41, 0x56, 0x41, 1, 5, 0, 0]);

const strippedWorklet = workletSource
  .replace(/^\s*import\s+["'][^"']+["'];\s*$/gm, "")
  .replace(/^\s*import\s+init\s+from\s+["'][^"']+["'];\s*$/gm, "")
  .replace(/^\s*export\s+\{[^}]*\};\s*$/gm, "");

class MockAudioWorkletProcessor {
  constructor() {
    this.port = {
      onmessage: null,
      posted: [],
      postMessage(msg, transfer) {
        this.posted.push({ msg, transfer });
      },
    };
  }
}

const workletSandbox = {
  AudioWorkletProcessor: MockAudioWorkletProcessor,
  registerProcessor(name, ctor) {
    registered.set(name, ctor);
  },
  sampleRate: 48000,
  Uint8Array,
  ArrayBuffer,
  Number,
  Math,
  Error,
  String,
  Promise,
  async init({ module_or_path }) {
    calls.inits.push(module_or_path);
    workletSandbox.__cavendishAudioWorklet = {
      create(sr) {
        calls.creates.push(sr);
        return 7;
      },
      onMessage(handle, bytes) {
        calls.messages.push({ handle, bytes: Array.from(bytes) });
      },
      process(handle, left, right) {
        calls.processes.push({ handle, len: left.length, hasRight: Boolean(right) });
        left.fill(0.25);
        if (right) right.fill(-0.25);
        return new Uint8Array(mockStatusBytes);
      },
      destroy(handle) {
        calls.destroys.push(handle);
      },
    };
  },
};
workletSandbox.globalThis = workletSandbox;
vm.runInNewContext(strippedWorklet, workletSandbox);

const ProcessorCtor = registered.get("cavendish-audio-worklet");
assert.ok(ProcessorCtor, "cavendish-audio-worklet must be registered");

const fakeModule = { tag: "MockWasmModule" };
const proc = new ProcessorCtor({ processorOptions: { module: fakeModule, sampleRate: 48000 } });

// Queue a wire frame before async Wasm init resolves, and exercise process() pre-ready silence.
const preLeft = new Float32Array(128).fill(9.0);
const preRight = new Float32Array(128).fill(-9.0);
assert.equal(proc.process([], [[preLeft, preRight]]), true);
assert.equal(preLeft[0], 0);
assert.equal(preRight[0], 0);

const earlyMsg = new Uint8Array([1, 2, 3, 4]);
proc.port.onmessage({ data: earlyMsg });

// Let microtasks complete so ensureWasm resolves and flushes queued messages.
await new Promise((r) => setTimeout(r, 0));

assert.equal(calls.inits[0], fakeModule);
assert.equal(calls.creates.length, 1);
assert.equal(calls.creates[0], 48000);
assert.equal(calls.messages.length, 1);
assert.equal(calls.messages[0].handle, 7);
assert.equal(JSON.stringify(calls.messages[0].bytes), "[1,2,3,4]");
assert.equal(proc.port.posted[0].msg.ready, true);

// Deliver a post-ready snapshot and render a 128-frame stereo quantum.
const tickMsg = new Uint8Array([9, 8, 7]);
proc.port.onmessage({ data: tickMsg.buffer });
assert.equal(calls.messages.length, 2);

const outLeft = new Float32Array(128);
const outRight = new Float32Array(128);
assert.equal(proc.process([], [[outLeft, outRight]]), true);
assert.equal(outLeft[0], 0.25);
assert.equal(outRight[0], -0.25);
assert.equal(proc.port.posted.length, 2);
assert.equal(proc.port.posted[1].transfer.length, 1);

// Close message destroys the Wasm instance and stops process() returning false.
proc.port.onmessage({ data: "close" });
assert.deepEqual(calls.destroys, [7]);
assert.equal(proc.process([], [[outLeft, outRight]]), false);
