// Minimal UTF-8 TextDecoder / TextEncoder polyfill for AudioWorkletGlobalScope, where browsers do
// not expose the WHATWG Encoding globals required by wasm-bindgen's generated JS glue. Loaded via
// static ES module import before ./cavendish.js so top-level glue bindings succeed without eval or
// dynamic import().

if (typeof globalThis.TextDecoder === "undefined") {
  globalThis.TextDecoder = class TextDecoder {
    decode(bytes) {
      if (!bytes || bytes.byteLength === 0) {
        return "";
      }
      const view = bytes instanceof Uint8Array
        ? bytes
        : new Uint8Array(bytes.buffer, bytes.byteOffset || 0, bytes.byteLength);
      let out = "";
      let i = 0;
      while (i < view.length) {
        const b0 = view[i];
        if (b0 < 0x80) {
          out += String.fromCharCode(b0);
          i += 1;
        } else if (b0 < 0xe0) {
          const cp = ((b0 & 0x1f) << 6) | (view[i + 1] & 0x3f);
          out += String.fromCharCode(cp);
          i += 2;
        } else if (b0 < 0xf0) {
          const cp = ((b0 & 0x0f) << 12) | ((view[i + 1] & 0x3f) << 6) | (view[i + 2] & 0x3f);
          out += String.fromCharCode(cp);
          i += 3;
        } else {
          const cp =
            (((b0 & 0x07) << 18) |
              ((view[i + 1] & 0x3f) << 12) |
              ((view[i + 2] & 0x3f) << 6) |
              (view[i + 3] & 0x3f)) -
            0x10000;
          out += String.fromCharCode(0xd800 + (cp >> 10), 0xdc00 + (cp & 0x3ff));
          i += 4;
        }
      }
      return out;
    }
  };
}

if (typeof globalThis.TextEncoder === "undefined") {
  globalThis.TextEncoder = class TextEncoder {
    encode(str) {
      const bytes = [];
      for (let i = 0; i < str.length; i += 1) {
        let cp = str.charCodeAt(i);
        if (cp >= 0xd800 && cp <= 0xdbff && i + 1 < str.length) {
          const lo = str.charCodeAt(i + 1);
          if (lo >= 0xdc00 && lo <= 0xdfff) {
            cp = 0x10000 + (((cp - 0xd800) << 10) | (lo - 0xdc00));
            i += 1;
          }
        }
        if (cp < 0x80) {
          bytes.push(cp);
        } else if (cp < 0x800) {
          bytes.push(0xc0 | (cp >> 6), 0x80 | (cp & 0x3f));
        } else if (cp < 0x10000) {
          bytes.push(0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
        } else {
          bytes.push(
            0xf0 | (cp >> 18),
            0x80 | ((cp >> 12) & 0x3f),
            0x80 | ((cp >> 6) & 0x3f),
            0x80 | (cp & 0x3f)
          );
        }
      }
      return new Uint8Array(bytes);
    }

    encodeInto(str, dst) {
      const encoded = this.encode(str);
      const written = Math.min(encoded.length, dst.length);
      dst.set(encoded.subarray(0, written));
      return { read: str.length, written };
    }
  };
}
