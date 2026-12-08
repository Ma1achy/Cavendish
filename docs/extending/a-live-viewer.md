# Watching a run live in Tracy, and streaming a new kind of thing to it

**Example to read:** `crates/cav-prof/src/live.rs` (the whole of it: the switch, the hooks the
facade calls, `gpu_frame`) and `send_to_live_view` in `crates/cav-render/src/gpu_time.rs`.

The facade (`cav-prof`) can mirror what it records to a live viewer on the dev PC: Tracy, which is
free and open source. It is for a person, never needed by an agent (the agent reads the summary:
`docs/research/profiler.md` §6). Only free tools are used; no paid profiler is built for.

| The facade records | The viewer shows |
|---|---|
| a `span!` | a zone, named by the span, with the call site's file and line |
| a `count!` | a plot, the work done in the frame (the delta of the running total) |
| a `gauge!` | a plot, the latest value |
| `begin_frame` and `end_frame` | the frame marks |
| a GPU scope of the renderer's timer | a zone on a GPU timeline |
| every allocation | the memory view |
| `register_thread` | the thread's name |

Nothing outside `cav-prof` names the viewer: the engine calls the same macros as ever.

## Watching a run

1. Download the Tracy **0.15.x** viewer (the client library is `tracy-client-sys` 0.31's Tracy 0.15.0
   and a viewer of another minor version will refuse to connect). Free; needs nothing installed.
2. Build with the feature: `cargo build --release -p cav --features tracy` (or `-p cav-app`). It
   needs a C++ compiler; without the feature the crate graph does not contain the client at all
   (`cargo tree -p cav` shows no `tracy-client`; a test holds that).
3. Run with the switch on: `CAV_TRACY=1 target/release/cav bench flythrough ...`, then press
   Connect in the viewer (address `127.0.0.1`: the client listens on the local machine only, port
   8086). `CAV_TRACY=1` also makes the facade record spans if nothing else did; recording changes no
   engine number (`docs/research/profiler.md` §2.6). In code, `cav_prof::live::set_enabled(true)`
   does the same for the stream alone; `cav profile run --tracy` is to call it once `TASK-S25-37`'s
   command is on `main` (it is not yet, so `CAV_TRACY=1` is the switch today).
4. With no viewer connected a span costs the facade's own cost and one branch (the client is built
   `ondemand`: nothing is queued until a viewer connects, so a run nobody watches fills no memory).

## Streaming a new kind of thing

Think first whether it needs one: a new span, counter or gauge is streamed already, with no change
to this module (add it with the macros; the catalogue test holds it).

A new kind (a new sort of event the viewer has a view for) goes in four steps:

1. In `live.rs` add a function that is a no-op unless `enabled()` and, under `feature = "tracy"`,
   calls the client in the `backend` module. Nothing outside `live.rs` may name the client crate:
   the other crates see only vendor-free types (`GpuScope`, `Allocator`).
2. Call it from the facade's hook (`enter_span`, `exit_span`, `end_frame`) or from the one place
   the data is made (the GPU timer for GPU scopes), after the facade has taken its own times, so the
   viewer's cost is outside the intervals the summary reports.
3. Keep the pure part (the ordering of events, the delta of a counter: `plan_gpu_zones`,
   `counter_delta`) outside the `backend` module, so a test checks it on every machine with no viewer.
4. Test it with a control arm: `crates/cav-prof/tests/live_zones.rs` shows the pattern (the stream off
   is the control for the stream on), and `crates/cav-prof/tests/live_cost.rs` holds the cost (a
   span with no viewer at most 150 ns; the planted 2 µs spin is the control that fails it).

## Tests that hold it

- `crates/cav-prof/tests/graph.rs`: the feature off, no client in the crate graph of `cav-prof`,
  `cav`, `cav-app` or the workspace; the feature on, the graph shows it.
- `crates/cav-prof/tests/live_cost.rs`: the cost with no viewer.
- `crates/cav-prof/tests/live_zones.rs`: zones open and close with their spans, the stream changes
  nothing the facade records, GPU scopes are sent nested.
- On the build PC by hand (no CI can run a viewer): connect the viewer to a flythrough and look at
  the zones, the plots, the GPU timeline and the memory view (`TASK-S25-44`, `PR-T3`).
