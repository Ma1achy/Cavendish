# Contributing

How to build Cavendish, how it is tested, and how work is done on it. `docs/ARCHITECTURE.md` says
how the code is put together; `docs/extending/` has a recipe for each kind of thing you may want
to add. The plan is `plan/REBUILD.md`; where the work stands is `plan/PROGRESS.md`.

## Build

You need Rust (the version in `rust-toolchain.toml`), `cargo-nextest`, a GPU that wgpu can use
(Vulkan or DX12) for the `gpu` tier and the window, and, for the oracle tier only, Python 3 with
numpy, matplotlib and pyright.

```
cargo run -p cav-app                      # the window
cargo run -p cav -- help                  # the command line: doctor, render, scenes, schema, get, set, ls, run, replay, figure, exec, mcp, licences
cargo run -p cav -- exec "load comb; periodogram 1"
```

Everything runs locally: no check runs on a server and nothing gates a merge but the tiers below,
run by whoever merges. (Two workflows run after a push to `main` and gate nothing:
`progress.yml` draws the README's progress picture, `pages.yml` builds the web page and publishes
it to https://ma1achy.github.io/Cavendish/.)

### The web page

The application as a web page needs, besides the above: the wasm target, wasm-bindgen's command
line at the version in `Cargo.lock` (0.2.130 today; `cargo xtask web` checks it), binaryen's
`wasm-opt` from release `version_133`, and Node.js for the equivalence test. Once:

```
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked   # or the release's prebuilt binary
# wasm-opt: binaryen-version_133-<platform>.tar.gz from github.com/WebAssembly/binaryen/releases, on PATH
```

Then:

```
cargo xtask web build      # target/web/dist: index.html, cavendish.js, cavendish_bg.wasm (about 2 min, LTO)
cargo xtask web serve      # http://127.0.0.1:8000/ until Ctrl-C
cargo xtask web serve --exit-after 600   # the same, stopping by itself after ten minutes
cargo xtask web            # the tier: clippy for wasm32, the build, wasm numbers held to native
cargo xtask demo S17       # the page in headless Chrome with WebGPU, screenshots to docs/slices/S17/
```

Scripts and agents always give `--exit-after`: on Windows, stopping `cargo` (or Ctrl-C in a
terminal that does not pass it on) can leave `xtask.exe` serving. The server answers only files
under `target/web/dist`, on `127.0.0.1`. Open the page in Chrome or Edge (WebGPU). `#exec=load comb; panes 2` at the end of the address
runs console commands first. What a page cannot do, and where that is handled, is in
`docs/ARCHITECTURE.md` ("The web build and its platform seams") and `docs/extending/the-web-build.md`.

## The tiers

| Command | What it runs | When |
|---|---|---|
| `cargo xtask quick` | `fmt --check`, `clippy -D warnings`, every test whose name has neither `gpu_` nor `slow_` in it | before every commit; under 30 s warm. `cargo xtask hooks` installs it as a pre-push hook |
| `cargo xtask gpu` | the tests named `gpu_…`: they need the local adapter | before a slice is done, and after touching the renderer or a plot's painter |
| `cargo xtask slow` | the tests named `slow_…`: CPU tests of seconds each that `quick` has no time for | with `oracle`, which runs them; alone after touching what one of them guards (the world read, streaming, figures, memory bounds) |
| `cargo xtask oracle` | the `oracle/` crate (v1 at `v1-final`, George's scripts), documentation examples, the workspace's slow tests, the Python package's types and tests | before a slice is done, and after touching the forward model or a spectrum |
| `cargo xtask validate [--report] [--against <tag>]` | every validation case, tabulated against its tolerance | at the end of a slice: `--report --against <the last slice's tag>` |
| `cargo xtask web` | clippy for wasm32, the web build, the engine's numbers in wasm (Node.js) held to native | before merging a change to the engine, the read, a platform seam or the app's entry; before a slice is done |
| `cargo xtask demo <slice>` | the slice's demo, headless, with its screenshots | at the end of a slice |

Each tier has a floor on how many tests it runs (`xtask/floors.txt`): fewer is a failure. Floors
only go up; raise one in the commit that adds tests. The one exception is a test that moves from
`quick` to `slow` by taking `slow_` into its name: `quick`'s floor falls by one and `slow`'s rises
by one in the same commit, and the slice notes name the test and say why.

The first build after a commit compiles `cav-engine` and everything that depends on it again
(about eight seconds more than a warm `quick`): the engine carries the revision it was built
from, fixed by its build script, and a new commit is a new revision. The same happens after
`git add` and anything else that rewrites git's index. Edits outside `cav-core`, `cav-sim`,
`cav-engine` and `scenes/` do not run the script.

A test's name decides its tier: put `gpu_` in the name of a test that needs the adapter, and
`slow_` in the name of a CPU test that takes more than a second or two and guards nothing a
commit needs at once (a validation case is `validation_slow_…`; `cargo xtask validate` runs it
all the same). Where the property has a cheap arm, keep that arm in `quick` and move only the
expensive one. `quick` must stay under 30 s warm on an idle machine: when it does not, move
tests, never the budget.

## Rules for tests

These are the ones that have each been paid for (the slice notes say where).

1. **A test that guards a property has a control arm**: in the same test, the thing done wrong,
   and the assertion seen to fail for it. A test that cannot fail is not a test.
2. **Write the pass criterion before measuring**, in the slice brief, with where the number comes
   from. If the measurement misses it, the tolerance does not move: find out why, and write down
   what you found. (S1's lesson: a bound loosened to fit was the wrong fix; the right criterion
   was a limit.)
3. **Never weaken an oracle or regenerate a fixture to pass.** A file format gaining a field is a
   reason to rewrite files; a number that changed is not.
4. **A suspicious number gets a measurement, not a story.**
5. **No clocks in assertions.** A busy machine is not a failing test. Hold workers at their gate
   (`Engine::hold_workers`) to say what did and did not run.
6. **Memory is measured**, with the counting allocator in `cav-memtest`, not inferred from time.

## Validation cases

A validation case compares the engine with something known and records the number. It is declared
beside the test of the thing it checks:

```rust
cav_validate::case! {
    test: validation_offset_shifts_one_tower_only,
    name: "timing.offset_shifts_one_tower",
    subsystem: "timing",
    slice: "S2",
    reference: Exact,                 // or ClosedForm, V1Oracle, Script, Paper, Recording
    against: "what exactly it is compared with, in a sentence",
    unit: Relative,                   // or Radians, Metres, Pixels, Count
    tolerance: 1e-12,
    measure: { /* … */ cav_validate::Measured::Error(worst) },
}
```

`cargo xtask validate --report` writes `docs/validation/` (the table, the JSON, the plots). The
rules, held by the command itself: **a case is never dropped**, and **a tolerance changes only
with a line in `docs/validation/acknowledged.txt`** and the same reason in the slice notes.
Recipe: `docs/extending/a-validation-case.md`.

## How work is done

- Work is in slices (`plan/REBUILD.md` §9). Each slice has a brief in `docs/slices/` written
  first: what is new, each requirement traced to a named test with its tolerance, the demo.
- One branch per task, `task/<TASK-id>` (ids are in `plan/tasks.yaml`; add, split or rename, never
  reuse an id). A pull request per task, merged with a merge commit (never squashed, rebased or
  force-pushed) once `cargo xtask quick` is green.
- Small commits. Main always builds and runs.
- A fresh reviewer reads the whole slice at the end; what it finds is fixed in further tasks; the
  slice is tagged when nothing important remains.
- British English. Simplicity over cleverness. A dependency must earn its place, and say how in
  the commit that adds it. `unsafe` is forbidden outside `cav-memtest`.

## Processes

This PC is the owner's, and one agent's leftover process once ran for six hours. So:

- Builds and tests run below normal priority with two cores to spare: every process `cargo xtask`
  starts is made below normal (`gentle` in `xtask/src/main.rs`; what it starts inherits it), and
  cargo and nextest get at most the logical cores less two jobs (`CAV_JOBS` overrides), fewer when
  the memory budget holds fewer (below). Running
  cargo yourself from PowerShell, start it the same way:
  `$p = Start-Process cargo -ArgumentList 'build' -NoNewWindow -PassThru; $p.PriorityClass = 'BelowNormal'; $p.WaitForExit()`.

- Memory (the build PC froze on 6 December 2026, running two tiers at once). `cargo xtask` takes a
  lock in the temporary directory, so a second tier on the same PC waits for the first and says so.
  It reads the free physical memory when it starts and gives cargo and nextest only as many jobs as
  a 12 GB budget holds (`CAV_MEM_GB` changes the budget; it never exceeds what is free less 3 GB),
  and prints what it chose. A test that is heavy says so in `.config/nextest.toml` with
  `threads-required`, so that the tests running at once stay within the budget: when you add one that
  peaks over 340 MB, measure it and add a line (the rule is stated there and in
  `docs/slices/S25.md` section 7, "Memory-safe tiers"). Do not run cargo test or nextest yourself
  beside a tier.

- The GPU is the owner's desktop's too: a submission of more than about 50 ms stops Windows'
  compositor. The renderer bounds the far field's work a frame (`MAX_BRICK_OVERDRAW`); pictures
  are taken of `town`, not of the full `stress-1e10`, which is only measured in short runs that stop
  at a slow frame (`cav bench flythrough --max-frame-ms 250`), started below normal priority.
- Start a server, a browser or a background script in the same command that stops it, holding its
  handle, or give it a lifetime (`cargo xtask web serve --exit-after 600`). Never leave one running
  for a later tool call to stop: the handle is gone by then, and stopping by id is refused.
- Run `cargo xtask strays` before finishing. It lists what looks like an agent's leftover by command
  line (`python -`, `python -m http.server`, `xtask web serve`, the app built in `target`, headless
  Chrome or Edge on a temp profile, node running the wasm tests or the screenshot script, `wasm-opt`,
  `cargo-nextest`) and fails when one is over 30 minutes old or 600 CPU seconds.
  `cargo xtask strays --stop` stops those, and only those (the owner's ruling of 24 Nov 2026).
  `cargo xtask strays --self-test` checks the script with processes it starts and stops itself.
- The project's Claude Code hooks (`.claude/settings.json`) run the same report after every subagent
  and at the end of every turn, and tell the session what they find.

## Documentation

Every public item of a library crate is documented (`#![warn(missing_docs)]`, which `quick`'s
clippy makes an error): say the unit of every number, the frame of every position, and what the
item must not be used for. Each crate's `lib.rs` opens with what the crate is for and what it may
depend on. When you add a kind of thing, add or update its recipe in `docs/extending/`, written
by following it once and naming one existing example.

## Asking

Physics questions about the real instrument go in `plan/PROGRESS.md` under "For George", with the
default in use until answered. Anything about money, publishing, licences, deleting history or
decisions that cannot be undone goes to the owner first, in the same file.
