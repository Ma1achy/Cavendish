# Profiling a run and reading the answer

**Example to read:** `crates/cav/src/profile/run.rs` (what a script does) and
`crates/cav/src/profile/summary.rs` (how a capture becomes the summary). The span catalogue is
`docs/profile/spans.md`; the method is `docs/research/profiler.md`.

`cav profile run` plays one script under the profiler and writes a folder: a Perfetto trace, a
machine summary (`summary.json`, schema `cav-profile/1`), a 40-line `summary.txt` and, for the
flythrough, `frames.csv`. The last line printed is a one-line verdict. It needs the `prof` feature
(on by default natively).

## Running

```
cav profile run town --script flythrough --drain --frames 600 --out target/profile/town
cav profile run town --script read --tower 3 --tolerance 1e-6
cav profile run world-box --script bake
cav profile run world-box --script exec:session.cav
cav profile show target/profile/town/summary.json              # the text again
cav profile show target/profile/town/summary.json --span read.tower   # one span in full
cav profile schema                              # prints the JSON Schema
```

Scripts: `flythrough` (with `--drain` the streaming is synchronous, so the work counters repeat),
`read`, `bake`, `exec`. `--threads n` re-runs the binary with the thread count set (the workspace
forbids `unsafe`, so the environment is the only way in). `--budget-ms` (the frame script only) and `--budget-s` (any script) turn a time into a failing exit code. `--size` is 1 to 8192 a side and `--max-frame-ms` is finite and above 0; a flight that a slow frame stops is marked `STOPPED-EARLY=n/asked` in the verdict and `frames.stopped_early` in the summary.

## Reading the result

1. **Exit code.** `0` means it ran, never "fast enough". `2` means an enforced budget was
   exceeded (for frames: more than 1 % of frames over). `1` is an error and writes no summary (a failed script leaves what it recorded in `trace.partial.json`).
2. **The verdict line.** `PROFILE ok|over-budget scene=… script=… frames=…/wall=… top=name:N%self rc=N`.
3. **Work against state counters.** `work.*` counters repeat run to run on a drained script; a
   `state` counter (a steal, an asynchronous draw) does not. `COUNTER_RULES` in
   `crates/cav-prof/src/scripts.rs` says which is which per script. A work counter that moved is
   a change in what was done, not noise.
4. **Hot spots** (`summary.json` `hotspots`, the top of `summary.txt`): (a) self time at least
   3 % of instrumented self time; (b) many calls (10,000 or more); (c) serial: a fork span with
   at least 5 % of wall and fewer than half the threads busy; (d) the slow-frame differential,
   which needs 200 frames, takes the slowest `max(20, n/100)`, and is reported only if they are
   distinct (excess of at least `max(0.5 ms, 3 sigma)`, sigma from the MAD).
5. **Host load.** The sampler and canary say whether something else was using the machine. Do not
   quote a time from a run whose load note says it was busy: run again.

## Rules for a speed claim

Quote the profile, not a stopwatch: the span's `wall_ns` and `work_ns` for a stated thread
count, before and after, on a quiet host. A wall time under CPU starvation is not a measurement.
`cav profile compare` and `diff` come with TASK-S25-40.

## Changing it

- A new field of the summary: add it to `crates/cav/src/profile/model.rs`, regenerate
  `docs/profile/schema-1.json` with `cav profile schema > docs/profile/schema-1.json`, and add a
  sample check in `crates/cav/src/profile/tests.rs`. The schema test compares the two.
- A new script: a variant in `run.rs`, its counter rules in `COUNTER_RULES`, a test in
  `crates/cav/tests/profile.rs`.
- A new hot-spot rule: `analysis.rs`, with a planted case and a control that fails without it
  (`p10_*` in `tests.rs`).
