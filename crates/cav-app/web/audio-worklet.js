// AudioWorkletProcessor running Cavendish's isolated audio-plane Wasm instance
// (`crates/cav-app/src/audio/web.rs`, `docs/research/audio.md` §§3.4, 6.1).
//
// Communicates solely via tick-keyed `postMessage` binary wire frames on `this.port` (no
// SharedArrayBuffer, no Atomics, no crossOriginIsolated requirement).

import "./audio-worklet-env.js?v={{revision}}";
import init from "./cavendish.js?v={{revision}}";

const PROCESSOR_NAME = "cavendish-audio-worklet";

let wasmInitPromise = null;

function ensureWasm(module) {
  if (!wasmInitPromise) {
    wasmInitPromise = init({ module_or_path: module }).then(() => {
      const hooks = globalThis.__cavendishAudioWorklet;
      if (!hooks || typeof hooks.create !== "function") {
        throw new Error("cavendish AudioWorklet Wasm hooks were not registered");
      }
      return hooks;
    });
  }
  return wasmInitPromise;
}

class CavendishAudioWorkletProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options?.processorOptions ?? {};
    const sampleRateHz = Number.isFinite(opts.sampleRate) && opts.sampleRate > 0
      ? Math.round(opts.sampleRate)
      : Math.round(globalThis.sampleRate || 48000);
    this._hooks = null;
    this._handle = null;
    this._alive = true;
    this._pendingMessages = [];

    this.port.onmessage = (event) => {
      const data = event?.data;
      if (!data) {
        return;
      }
      if (data === "close") {
        this._alive = false;
        if (this._hooks && this._handle !== null) {
          this._hooks.destroy(this._handle);
          this._handle = null;
        }
        return;
      }
      const bytes = data instanceof Uint8Array
        ? data
        : (data instanceof ArrayBuffer ? new Uint8Array(data) : null);
      if (!bytes) {
        return;
      }
      if (this._hooks && this._handle !== null) {
        try {
          this._hooks.onMessage(this._handle, bytes);
        } catch (error) {
          this.port.postMessage({ error: String(error) });
        }
      } else if (this._pendingMessages.length < 64) {
        this._pendingMessages.push(bytes);
      }
    };

    ensureWasm(opts.module)
      .then((hooks) => {
        if (!this._alive) {
          return;
        }
        this._hooks = hooks;
        this._handle = hooks.create(sampleRateHz);
        for (const bytes of this._pendingMessages) {
          hooks.onMessage(this._handle, bytes);
        }
        this._pendingMessages.length = 0;
        this.port.postMessage({ ready: true });
      })
      .catch((error) => {
        this._pendingMessages.length = 0;
        this.port.postMessage({ error: String(error) });
      });
  }

  process(_inputs, outputs) {
    if (!this._alive) {
      return false;
    }
    const output = outputs?.[0];
    if (!output || output.length === 0) {
      return true;
    }
    const left = output[0];
    const right = output.length > 1 ? output[1] : null;
    if (!this._hooks || this._handle === null) {
      left.fill(0);
      if (right) {
        right.fill(0);
      }
      return true;
    }
    const statusBytes = this._hooks.process(this._handle, left, right);
    if (statusBytes && statusBytes.byteLength > 0) {
      this.port.postMessage(statusBytes, [statusBytes.buffer]);
    }
    return true;
  }
}

if (typeof registerProcessor === "function") {
  registerProcessor(PROCESSOR_NAME, CavendishAudioWorkletProcessor);
}
export { CavendishAudioWorkletProcessor, PROCESSOR_NAME };
