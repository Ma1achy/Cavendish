// A Web Worker of Cavendish's multi-core worker pool (crates/cav-app/src/platform/web.rs):
// runs the same WebAssembly module as the page so forward gravity, world chunk/brick streaming,
// greedy/AO/sway meshing, and auto-light emitter-tree builds never block the browser UI thread. The page sends the module
// it compiled first; the module's own start then answers every job with zero-copy ArrayBuffers.
import init from "./cavendish.js?v={{revision}}";

self.addEventListener("message", (event) => {
  init({ module_or_path: event.data.module ?? undefined }).catch((error) => {
    console.error("the forward stage's worker could not start:", error);
    throw error;
  });
}, { once: true });
