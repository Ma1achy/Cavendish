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
forbids `unsafe`, so the environment is the only way in). `--budget-ms` (the frame script only) and `--budget-s` (any script) turn a time into a failing exit code. `--size` is 1 to 8192 a side and `--max-frame-ms` is finite and above 0; a flight that a slow frame stops is marked `STOPPED-EARLY=n/asked` in the verdict and the summary's `stopped_early` field.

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
To say that a change is faster or slower, use `cav profile compare` (next section), not two runs
and a subtraction.

## Comparing two builds (`compare`, `diff`, `calibrate`)

**Example to read:** `crates/cav/src/profile/compare.rs` (the rule, in one function, `test_spans`)
and `crates/cav/src/profile/compare_tests.rs` (what it is held to). The method and its numbers are
`docs/research/profiler.md` §6.4.

```
cav profile calibrate --pairs 10 -- town --script read --tower 1 --tolerance 1e-3   # once per machine
cav profile compare --a target/prof/bin-a/cav --b target/release/cav --pairs 12 \
                    -- town --script read --tower 1 --tolerance 1e-3
cav profile compare --a <cav> --b <cav> --env-b CAV_PROF_PLANT=read.walk:+50% -- <run>   # a planted slowdown
cav profile diff target/prof/compare/a target/prof/compare/b                             # the same rule, files already made
```

- **The rule.** A pair is the same run on A and on B, alternated (A,B then B,A, ...). Per span the
  pair's number is `ln(B/A)` of its self time per frame. A paired *t* on these, Benjamini–Hochberg
  at 5 % over the 20 hottest spans (each at least 1 % of the run), and a **2 % floor** (`--threshold`):
  a span is flagged only if both hold. The interval is the 95 % *t*-interval. Each span has its own
  **minimum detectable effect**; a span not flagged is `unchanged` only if its MDE is within
  `--resolution` (5 %), else `unresolved`, and that is said. Work counters (`work.*`) are compared
  exactly, with no noise to argue with.
- **Exit codes.** `0` nothing to stop for (an improvement is not a failure); `2` a span flagged
  slower or a `work.*` counter that rose; `4` inconclusive (fewer than 8 usable pairs, or nothing
  flagged while one of the three hottest spans is `unresolved`); `3` only under `--fail-on any`
  (an improvement or a fall in work); `1` an error. `--fail-on work` is the loaded machine's mode:
  only a counter rise fails, timings are shown, and it never exits 4.
- **What to do with 4.** More pairs (`--pairs 16`; `compare` itself adds four at a time up to
  `--max-pairs 20` while the three hottest spans' MDE is above `--resolution`), a quieter machine,
  or trust the work counters. The verdict line prints `n=used/run m=spans mde=` and the load of A
  and B and the canary's change, so a 5 % slower canary on B explains a 5 % slowdown.
- **A span only one build ran** is not a ratio: it is listed `appeared` (B only) or `vanished` (A only)
  when it is at least 1 % of that build's run. The verdict reads it **only through the whole run**: the
  paired log ratio of all instrumented self time per frame is tested alone (one test, the same 5 % and
  2 % floor, printed as `all spans`). An appeared span is a regression only if that total rose past the
  floor, a vanished one an improvement only if it fell. A rename or an extracted span moves time
  between names and leaves the total alone, so it is `unchanged` (or whatever the other spans say),
  never exit 2; a total too noisy to resolve gives `inconclusive` (exit 4).
- **Calibration.** `calibrate` runs a build against itself and stores `target/prof/noise.json`: each
  span's spread, the load's median, the canary's mean and spread. `compare` reads it (`--noise` to
  name another) to say what the pairs will resolve before it starts and to **drop a pair** whose
  load was beyond twice the median (and ten points above it) or whose canary was more than 3
  deviations (never under 1 % of the mean) from the calibration's (`--no-calibration` ignores it, for a
  test that must not depend on a file in `target/`). `diff` reads a calibration only when told to.
- **Where the runs go.** `--out` (default `target/prof/compare`) gets `compare.json`
  (`cav-compare/1`) and each run's `summary.json` under `a/NN` and `b/NN`; traces are deleted
  unless `--keep-traces`. `compare` clears `a` and `b` under `--out` first. A side of `diff` is a
  `summary.json`, a run's directory or a directory of runs in pair order; one run a side is one
  pair, which can only speak of counters.
- **A planted slowdown.** `CAV_PROF_PLANT=span.name:+50%` makes a named span busy-wait for that
  fraction of its own duration, children included, so plant a leaf span to get that fraction of its self time (`cav_prof::set_plant`; recorded as `plant` in the summary's
  params). Use it to see that a comparison finds a known change, and `+0%` for the control.
- **The size floor and false flags.** The default floor flags nothing by chance in 4 to 5.5 % of
  comparisons over 20 spans (the Benjamini–Hochberg level), so a script that asserts "nothing
  changed" uses `--threshold 10%` and the exact counters, as the real tests do.

## Changing it

- A new field of the summary: add it to `crates/cav/src/profile/model.rs`, regenerate
  `docs/profile/schema-1.json` with `cav profile schema > docs/profile/schema-1.json`, and add a
  sample check in `crates/cav/src/profile/tests.rs`. The schema test compares the two.
- A new script: a variant in `run.rs`, its counter rules in `COUNTER_RULES`, a test in
  `crates/cav/tests/profile.rs`.
- The rule's constants (`Rule` in `compare.rs`): a change is a change to `PR-S1` too, with the
  synthetic test's numbers recorded in the slice notes. A new verdict word needs its exit code in
  `profiler.md` §6.1 and a test with a control.
- A new hot-spot rule: `analysis.rs`, with a planted case and a control that fails without it
  (`p10_*` in `tests.rs`).
