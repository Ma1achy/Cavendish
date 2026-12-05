# Architecture

How Cavendish is put together, for someone who has not seen it before: the crates and what each
may depend on, the path a command takes to a pixel and to a bundle, and where each kind of thing
lives. The plan is `plan/REBUILD.md`; this file says what exists. A test holds the dependency
table below to the code (`xtask`: `the_crates_depend_as_the_plan_says`), and each slice keeps the
rest true.

Conventions used everywhere: SI units; the world's frame is x east, y north, z up, in metres;
times are instants on the scene's clock, a `cav_core::time::Time` (whole spans of 2²⁰ s and an offset, so that a run of decades keeps every instant to 1.2e-10 s; below one span it is the same `f64` of seconds as ever); phases are radians; interferometer 1 is the lower one and
the gradiometer reads lower minus upper unless a scene says otherwise. British English.

## The crates

| Crate | What it is for | May depend on (workspace) | Must not |
|---|---|---|---|
| `cav-core` | Pure numbers: vectors, constants with their sources, the forward model (flight, arms, the propagation integral, the audited read), spectra (FFT, Lomb–Scargle, NUFFT), cadence closed forms, `.npy`, the sine and cosine of turns the same bits on every platform (`trig`); the voxel tree, shapes and `cover`, the voxeliser and its raster oracle, cut cells and their clippers, the cube kernel; the lattice moments (exact integer sums) and a rigid body's mass properties; the polyhedral closed forms (uniform and linear density) and a mesh's exact moments; the Rayleigh wave of a half-space and its gravity potential, acceleration and gradient (`rayleigh`); a world as a recipe of layers and expressions as data, made into chunks that are the same bits on every thread count and platform (`recipe`, S25: integer hashes, exactly rounded operations only and the portable sine, positions from integer cell indices); the analytic bodies (ellipsoid, ring, rod, sheet, disc, cylinder, cone, torus, any revolved profile) by closed forms and exact 1-D integrals of Carlson's `R_F`, `R_D`, `R_C` (`+ − × ÷ √` only) with second-order jets for `g` and `T`; density fields, their noise and hashes, and each leaf's exact moments under one, read by the graded leaf; the world volume's chunks, bricks and region-file bytes | nothing | know what a scene, an engine or a file format for scenes is; allocate with the length of a flight |
| `cav-prof` | The profiler's instrumentation facade, per-script counter rules and structural verifiers (S25, TASK-S25-35, -36; `docs/research/profiler.md`, `docs/profile/spans.md`): `span!`, `count!`, `gauge!`, `tag!`, cross-thread `context`/`adopt`, per-thread 32-byte event buffers, the 512-frame ring, 1,900-bucket (~1 % log width) percentile histograms, `scripts::COUNTER_RULES` (`work` vs `state` per script), `check` (named-span attribution, per-thread LIFO clock and nesting, grain rule), the compile-time `prof` feature (on natively by default, off in the web page unless `--features prof`) and the atomic run-time `PROF_STATE` (`Off`, `Counters`, `Spans`, `Detail`), plus the `prof-poison` test control | nothing (`web-time` outside, optional behind `prof`) | use `unsafe`; touch or return any engine number (except under the test-only `prof-poison` feature) |
| `cav-sim` | Scenes as data: the spec and its schema, paths, motions, presets, the dev scenes and the library, the schedule, the read of a scene (contributions, signals), bundles; shapes of bodies, their representations and `Exact` bodies (`exact`), how a body is drawn (`body_draw`) and what a view draws of voxel bodies; the world (`world::*`: its pieces, base, octree, walk, chunk trees, rings, local expansion, clipmap and LOD views); the read's one pool of threads (`pool`, on `rayon`, natively only) | `cav-core`, `cav-prof` | hold state between calls other than the session's assets and the pool's workers (made once, kept for the process, holding nothing between steps); draw; start a thread anywhere but `pool` |
| `cav-data` | Datasets: the field reference (every column with its table, dtype, shape, unit and role: `REFERENCE`), leak-proof choice of inputs and targets (`select`, `LeakingField`, `UnknownField`), and the three texts generated from it (`docs/datasets/fields.md`, `python/cavendish/_fields.pyi`, MCP `fields`); later the dataset spec, windows, splits, shards, manifests, the run cache and `verify` (`docs/slices/S11.md`) | `cav-core`, `cav-sim` (neither used yet) | depend on the engine, the renderer or the window |
| `cav-gpu` | The wgpu device and reading a texture back; on wasm it is handed the browser's device (`Gpu::from_parts`), not asked to make one | `cav-core`, `cav-prof` | know about scenes |
| `cav-infer` | Inference and the non-learned baselines (`docs/slices/S11.md`): the noise covariance `Sigma` (white, diagonal, dense Cholesky) and its whitener; the parametrised `f64` forward model (`likelihood::Model`: `StraightTrack`, `Oscillator`), central-difference Jacobian with exact mass column, the Fisher matrix and Cramér–Rao bound by one-sided Jacobi SVD on unit-norm columns, and Vallisneri's \|log r\| check; baseline (a) (truth-independent matched-filter bank with mass profiled out, damped bounded Gauss–Newton, per-tower χ²); the CRB study and Markdown table (`report`) | `cav-core`, `cav-prof`, `cav-sim`, `cav-data` (`cav-data` not used yet) | depend on the engine, the renderer, the plots, the window or the GPU (`f32` phases ruin finite differences) |
| `cav-engine` | The one API: commands, queries, replies; the journal, undo, the event log; the forward workers and what they keep (the contributions, and the process's world store); the world's streaming; sealed chunks (`sealed`: a packed chunk deflated) | `cav-core`, `cav-prof`, `cav-sim` | draw, or depend on anything that does; block a command on a computation |
| `cav-render` | The 3-D picture of a scene: infinite Reversed-Z camera (`ndc_z = near / z`, Reversed-Z orthographic, `Depth24PlusStencil8` planetary adaptive-`near` fallback), geometry (cached body-local greedy voxel meshes, `a.w - a.z` near-clipped thick lines, curves, gizmos), the wgpu renderer (`GreaterEqual`, clear `0.0`, conservative `min` MSAA depth resolve into `R32Float`, persistent grow-only `SceneBuffers`), world meshing and finite-plane GPU culling, PNG | `cav-core`, `cav-prof`, `cav-sim`, `cav-gpu` | depend on the engine (it draws a `SceneView`, which the engine makes) |
| `cav-plot` | Plots as display lists (signal, periodogram, cadence, flight), painted by egui, written as SVG and PDF, drawn to PNG with no window; figure presets, data and provenance; the paper drawing (a plan or a section of the scene) | `cav-core`, `cav-prof`, `cav-sim`, `cav-engine`, `cav-gpu`, `cav-render` | open a window; depend on `cav-app`, eframe or winit |
| `cav-app` | The window: panels, editors, timeline, panes; the editor (the keyboard model, actions, tools, layouts and windows, as data in `ui/*.ron`); the same application drawn headless for screenshots and tests; and as a web page (`cav-web`, wasm32) | all of the above | hold scene state of its own: it sends commands and reads replies |
| `cav` | The command line and the MCP server | all but `cav-app` | link the window (eframe, winit) when built on its own |
| `cav-validate` | Declaring validation cases (`case!`) and judging them | nothing | depend on anything: every crate's tests use it |
| `cav-memtest` | A counting allocator and the tests that hold memory to a bound | dev-dependencies only | be linked by anything but its own tests (it is the one crate with `unsafe`) |
| `xtask` | The local tiers: `quick`, `gpu`, `oracle`, `web`, `demo`, `validate`, `hooks` | nothing | gain a dependency: it must never add to the build |
| `oracle/` | A workspace of its own: v1 at tag `v1-final`, George's scripts and the polyhedral-gravity paper's 40-digit reference as fixtures, holding the engine to them (P8's rounding law, its constant fixed on a calibration set of other bodies: `fixtures/paper/polyhedral_calibration/`); the paper's benchmark bodies (`tests/benchmark.rs`); Carlton and McCabe's Eq. 13 for a stationary mass (`tests/carlton.rs`, case `oracle.carlton_eq13_far_field`; with the atoms' derived height 4.67 m the closed form holds to 1e-4 at 400 m) | `cav-core`, `cav-sim`, `cav-validate` | be compiled by `quick` |

Dev-dependencies are apart from this table: any crate's tests may use `cav-validate`.

"Does not link the window" is held by a test for `cav`, `cav-plot`, `cav-engine` and `cav-sim`
(`xtask`: `slow_nothing_that_runs_without_a_window_links_one`), and it means **built on its own**
(`cargo build -p cav`, `cargo install`): cargo then gives `egui-wgpu` only the features `cav` asks
for. In a build of the whole workspace cargo unifies features, so `egui-wgpu` is compiled once with
the window's feature, which `cav-app` asks for, and that copy is the one `cav` links; no code of
`cav` reaches it. A binary to hand to someone else is built with `-p cav`.

## From a command to a pixel, and to a bundle

```
a key, a drag, an editor ─┐
a console line ───────────┤                       ┌─ Query ──► Reply ──► panels, console text, MCP
cav exec / set / run ─────┼─► Command ─► Engine ──┤
an MCP tool ──────────────┤     │          │      └─ Engine::frame(pane) ─► SceneView ─► cav-render ─► pixels
a journal being replayed ─┘     │          │                              └► cav-plot (plot panes)
                                │          ├─ journal (every applied command; `journal save`, `cav replay`)
                         prepare: paths    ├─ history (the inverse edit of each edit, by bytes)
                         + validate        ├─ log (what was done, what was refused and why)
                                           └─ Forward ─► workers ─► contributions ─► Signal ─► Export ─► bundle, figure
```

1. **Everything is a command.** `cav_engine::Command` (`command.rs`) is plain data: `Load`, `Set`,
   `Insert`, `Remove`, `Undo`, `Redo`, `Seek`, `Select`, `View`, `Run`, `Compare`, `Export`. A
   button, a console line (`console.rs` parses text into the same commands and prints them back),
   `cav set` and MCP's `scene_set` all end in `Engine::apply`. There is no second way in.
2. **Apply.** `Engine::prepare` works out what the command will do without changing anything: for
   an edit, `cav_sim::paths` makes the edited scene and `SceneSpec::validate` accepts or refuses
   it, and the step that undoes it is recorded. A refusal changes nothing but the log. Then
   `perform` swaps the scene in, the command goes in the journal, and the forward stage is told.
3. **Nothing waits.** `Forward` (`forward.rs`) hands work to two workers through one-item slots: a
   newer request replaces one not begun; work for a scene that has changed is dropped part-way.
   Each source's contribution is kept by a hash of what it depends on, so moving one body
   recomputes that body. Until the new signal is whole the old one stays, marked stale. The
   application calls `Engine::poll` every frame; text clients call `Engine::ask`, which waits a
   stated time and says `refined`, `stale` or `computing`.
4. **The read.** `cav_sim::read` turns a scene into `Shots` and reads each source's contribution
   with `cav_core::forward::Reader::read_to`, which halves its panels until two rules agree and
   reports their difference as its error estimate. The signal is the contributions summed in the
   scene's order: the same bits however it was arrived at, on any number of threads.
   **Each tower flies its own instrument** (S3): `ArraySpec::instrument_of(n)` is the array's
   instrument with the tower's override (`array.towers[n].instrument`) in place; towers with
   the same instrument share one `Reader` (`read::Readers`, keyed by every field's bits). So each
   tower has its own shots, at its own cycle and 2T from the array's schedule, and `Shots`,
   `Signal` and `Contribution` hold them **ragged, tower after tower** (CSR: values flat, a tower's
   at `starts[d]..starts[d + 1]`). Go through the accessors (`count`, `times`, `readout`,
   `taken`, `channel`), never `tower × shots` arithmetic. **A shot's time is a `Time`**
   (`Shots::clock`, `readout`, `launch`: exact to 1.2e-10 s at any instant of any run), and a
   shot's number is the run's own (`Shots::first`, `global`): jitter, loss and noise are keyed by
   it, so **a long run is read in windows** (`Shots::window(spec, [from, to])`: the shots
   launched in it, the same bits as the whole run's, `cav run --from --to`, `Engine::set_window`),
   never whole past `MAX_SHOTS`. Where the shots come from is `cav_sim::timing::TowerClock`
   (below). Bodies move in the array's gravity whatever a tower's own. A scene may have no towers: it reads nothing, and every plot, pane,
   bundle and command says so rather than failing.
5. **To a pixel.** `Engine::frame(pane)` is the one description of what a pane shows. A scene pane
   goes to `cav_render::Renderer`; a plot pane to `cav_plot`, which builds a display list and
   paints it. The window (`cav-app`), `cav render` and MCP's `render_view` all ask the same frame.
6. **To a file.** `Command::Export` writes a scene, a journal, a bundle (`cav_sim::bundle`: the
   `(T_max, D)` arrays padded where a tower has fewer shots, with `mask` and `n_shots`, beside the
   `_flat` arrays and `tower_offsets` that hold every tower's shots as the engine does; the
   manifest lists each distinct instrument once and which each tower flies; version 5 adds each
   readout's `time_span` (`i64`) and `time_offset`, and `first_shot` says which shots of the run a
   window holds) or a
   figure (`cav-plot`, through an exporter the client installs, since the engine does not draw).
   Bundles and figures are written only from a refined signal. Replaying a journal never writes
   where the journal says: exports go into the replayer's own directory, or nowhere.

## The web build and its platform seams (S17)

The application also runs as a web page (`https://ma1achy.github.io/Cavendish/`): `cav-app`'s
binary `cav-web`, compiled for `wasm32-unknown-unknown` with WebGPU, built by `cargo xtask web
build` into `target/web/dist` and published by `.github/workflows/pages.yml` on every push to
`main` (`docs/slices/S17.md`). Everything above holds there; what differs is gathered in **one
module per seam**, chosen with `#[cfg(target_arch = "wasm32")]` where the module is declared, and
nowhere else in the code (`xtask`'s `only_the_seams_name_the_target` holds every crate's `src/` to
that):

| Seam | Native | Web |
|---|---|---|
| The device: `cav-gpu` `native.rs` / `web.rs` | made by `Gpu::new`; errors caught in scopes; pixels read back | eframe's, through `Gpu::from_parts`; a page cannot wait, so errors go to the browser's console and read-back is refused |
| Where the forward work runs: `cav-engine` `forward/threads.rs` / `forward/inline.rs` | two threads | two Web Workers running the same module: `poll` hands each job over as bytes (`forward/wire.rs`, bit-exact) and takes the answers, never computing; with no workers (Node.js) `poll` serves the same bytes itself for `POLL_BUDGET` (8 ms) a frame. Same slots, epochs, store and summing order, so the same signal; the world store (S25) is the process's natively (both threads), each Web Worker's own in a page (128 MiB) |
| The world's chunk cache and off-frame region saver: `cav-engine` `world/cache_native.rs` / `world/cache_web.rs` | version-3 compressed region files (`sealed` chunks) written behind the frame (`cav-cache-save` for `set_world_cache`, `cav-world-save` for `RegionSaver` + `manifest.cavr`), atomic `.partial` + `rename`, unchanged regions not rewritten; S5's format-1 and TASK-S24-02's format-2 files converted on first use | none: chunks are made again when wanted again; `WorldSave` (`world/save.rs`) is pure memory on both targets and path saves/loads report that a page has no file system |
| The world's makers: `cav-engine` `world/maker_native.rs` / `world/maker_web.rs` (S25) | threads that make chunks and bricks and read and write the cache off the frame (`Streaming::set_background`, the engine's) | none: the streaming makes them in the frame's steps |
| The read's pool of threads: `cav-sim` `pool/workers_native.rs` / `pool/workers_web.rs` (S25) | `rayon`'s pool, made once with `read::threads()` workers (at least 8), or the cores less two once a window draws (`pool::share_with_window`); a step and the steps nested in it run on at most the outer step's threads | none: every step runs on its caller, in block order, so the same bits |
| The meshing threads: `cav-render` `world/mesher_native.rs` / `world/mesher_web.rs` (S25) | threads that mesh chunks off the frame (`Renderer::set_background_meshing`, the window's) | none: meshed in the frame, a few a frame |
| Files: `cav-engine` `files/native.rs` / `files/web.rs` | written and read where named (`files::capture` is the test double: writes kept as a page keeps them) | kept as downloads, which the app hands to the browser after each frame (a link's behind a click); reads by path and folders (bundles) refused |
| The figure exporter's pixels: `cav-plot` `figure/studio.rs` / `studio_web.rs` | its own device | none: PNG and the renderer's view refused, vector figures made |
| Around each frame: `cav-app` `platform/native.rs` / `platform/web.rs` (`bin/cav-web.rs` calls `platform::start`) | nothing | eframe's `WebRunner` on the page's canvas, `#exec=` in the address (`address.rs`: capped, names made safe), downloads, the Web Workers, a panic's message on the page |
| The window: `cav-app` `window/native.rs` / `window/web.rs` (`main.rs` calls `window::main`) | eframe's native window, `--exec`, `--screenshot`, `--measure` (S20's budgets, printed with no window and no GPU) | none: says so |

What stays the same without a seam: `web_time::Instant` is std's `Instant` natively and
`performance.now()` in a page, so shipped code reads the clock through it (std's panics on wasm);
`cav_sim::read::threads()` is 1 on the web (no environment, no parallelism), which takes the read's
one-thread path (`cav_sim::pool` then runs every step on its caller and makes no thread). The engine's numbers in wasm are held to native by `cargo xtask web`
(`cav-engine/tests/web_equivalence.rs`): every number the same bits, except a listed few labels
whose arithmetic goes through `sin`, `exp` and the like from another maths library
(`THROUGH_LIBM`), held within 1e-12. Code that writes a file the
person asked for goes through `cav_engine::files`; code that must not run in a page (threads,
`std::fs` by path, blocking on the GPU) belongs behind one of these seams, never behind a scattered
`cfg`.

## The editor: data, the keyboard, one path (S18)

The window's *what and where* is data, loaded and checked like scenes: `cav-app/ui/actions.ron`
(the seven big scopes in Tab order, the menus, every action with its console line, keys, scope and
when it can run), `ui/tools.ron` (the tool palette: the tools, and where a tool's flyout takes
its variants from), `ui/layouts.ron` (the layouts), `ui/camera.ron` (the first-person camera's
settings), and `scenes/starters.ron` (what Add adds, in `cav-sim` so the CLI and MCP add the same). Code holds the
mechanisms: the router, the widgets, the gizmo's geometry.

Each frame the panels draw and *register* every control in a `FocusTree` (`keyboard.rs`):
`Shell::register(scope, id, name, kind, rect)`. The next frame's keys are routed over that tree by
`Keyboard::route`, in the fixed priority of `docs/design/keyboard.md` (a text field, an open
drop-down, global keys, the scope shortcuts from the innermost scope out, then Tab, Enter, Esc and
the arrows), into `Effect`s: an action runs its console line at once; a click, an adjustment or a
start of typing waits for its widget, which takes it as it is drawn (`take_click`, `take_adjust`).
The keyboard's state is UI only: never journalled, never undone. The inspector names fields from
the schema (`paths::Entry::label`: a `title` where one is given, else the name in words) and the
history list says each step in words (`dialogs::step_words`); the console's paths and lines stay
one hover away.

**The mosaic (S20).** The figure is a mosaic of up to twelve viewports
(`docs/design/workspace.md` §1). Where they are is a `cav_sim::mosaic::Mosaic` the engine holds:
view state, set by `ViewCommand::Mosaic` (journalled and replayed, never an edit, never undone;
`panes 1|2|4` are shorthands for `A`, `AB`, `AB;CD`). A viewport is known by its label: its
number is its label's rank in the alphabet among those present, and its camera and content go
with the label through every split, close and swap. The window lays the figure out from
`Mosaic::rects`, and keeps for itself only what is not the session's: a splitter's drag while it
lasts (one command when it ends), whether the active viewport is maximised (`Shell::maximised`),
and which float over the window and where (`Shell::floating`: a frame inside the window, not a
window of the system's; a floating viewport's place in the mosaic stays, empty, with a dock
button). The keyboard walks the viewports as stops of one scope, `viewport/mosaic`, in the
labels' order, so neither a swap nor a pop-out changes Tab's or the arrows' order.

**The viewport header, the gizmo and the status bar (S20).** Each viewport has one compact row
along its top (`cav-app/src/header.rs`, `docs/design/workspace.md` §2): the view type first
(`PaneContent::ALL`), then a scene's camera menu, shading group and overlays popover or a plot's
"show all", and at the right a warning dot, maximise, pop out and close. It is made from data
(`header::CONTROLS`; the menus' rows are actions of `ui/actions.ron`) and every control runs a
console line addressed to its own viewport (`show periodogram @3`). A header dragged onto
another viewport swaps the two (the engine's `swap`), a double click on it maximises, and a
floating viewport's header is the bar it is dragged by. `viewport type|camera|overlays [N]`
opens that menu of a header as a click does (`Shell::header_menu`, for scripts and pictures).
The picture is drawn under it: `Layout::panes` is the viewport, `Layout::canvases`
the canvas, and pointer arithmetic is the canvas's. A scene's canvas has a navigation gizmo in
its top right corner (`cav-app/src/navgizmo.rs`): the view's own axes, an end clicked to look
from it (the named views), a drag to orbit by the view's own `Orbit` command, and zoom, pan and
projection buttons under it; it took the place of the Home button. No status is drawn in a
header: the status bar (`footer` in `cav-app/src/panels.rs`) says, in a fixed order, the
selection, the instrument (and the one compared with), the signal's state in the engine's words
(`estimate_text`), the forward stage, the counts of warnings and errors and the frame's time;
what each part says is in `Layout::status_bar`. The keyboard reaches the active viewport's
header as the scope `viewport/header`, its stops `CONTROLS` in that order whatever is shown.

**The tool palette, its flyouts and the options row (S20).** The tools of `ui/tools.ron` are a
palette that floats inside the canvas of one scene viewport, its host (`tool_palette::host`: the
active viewport if it shows the scene, else the first that does; none if none does, when the
tools' keys still take a tool): `cav-app/src/tool_palette.rs`, `docs/design/workspace.md` §3. It
is drawn over the picture in the viewport's own layer, so it changes no canvas's size and a
window or a floating viewport covers it as it covers the picture. Where it stands is one of
eight anchors of the canvas (`Anchor`), kept for each layout name in the window's state
(`Shell::tool_anchors`; a drag of its grip, or `tool-palette right`; never journalled);
`tool_palette::plan` is the layout as a pure function (one lane, two in a short canvas, clear of
the navigation gizmo). A tool with `variants` in the file has a flyout (a hold of 0.4 s, a
right-click, or its own keyboard stop) whose rows run `tool <id> <variant>`: Place's are the
starters. The tool's settings are one row under the host's header, shown only while the tool has
any (`Behaviour::has_options`) or a transform session is under way (`tool_palette::options_row`;
its rectangle is `Layout::options`, which `Layout::panel("options")` also gives): it takes its
height from that viewport's canvas, and with Select or Probe in hand it is not there. The
keyboard's `toolbar` scope is the tools in the file's order, a tool's variants as a drop-down
after it, and the snap switch last, disabled while not shown (`tool_palette::register`).

**The first-person camera (S20).** Flying and walking are a first-person game's camera, in
three layers. The look and the keys' wish are `cav-app/src/camera.rs`: `FirstPerson` is an eye
(metres, world frame), a yaw and a pitch (degrees) and a velocity (m/s), made from a viewport's
`ViewSpec` each frame and written back as one `ViewCommand::Camera`; a look is raw pointer
counts times a sensitivity, the pitch held within ±89°, never any roll; W A S D go along the
heading laid flat, Space and Shift along z; a velocity eases toward the wanted one with a time
constant, integrated in closed form for the frame's time (`camera::ease`), so 30 and 144 frames
a second agree. The body is `cav-app/src/walk.rs`: `Walker`, a player-sized box (0.6 × 0.6 ×
1.8 m, the eye 1.62 m up) with gravity, a jump, a step up over one voxel, sliding along walls,
sneaking, and flying with the same box; it moves one axis at a time by swept tests against a
`walk::Occupancy` (the matter in a region: solid boxes, and the world's voxels as the shared ray
query's occupancy, which it sweeps its leading face through with `ray::Occupancy::sweep` and
subdivides if `MAX_SWEEP_CELLS` is reached, asking `ray::Occupancy::highest_overlapping` for what
it is inside: TASK-S25-31), so it ends touching what stopped it and nothing is skipped at any
speed. It is pure: it knows nothing of the engine. What is solid in a scene is
`cav-app/src/occupancy.rs`: `Matter` (S20's `SceneOccupancy`, retired), made each frame by
borrowing the engine — the world's pieces on the world's lattice as cells of a brick of
`cav-core::voxel::ray::Occupancy` up to `MAX_COVER_CELLS` finest cells per region, and exact
finest-lattice boxes in `solids` past it at millimetre pitches (analytic, only the region asked
for: nothing is streamed or generated, so the walk is the same whatever is resident; every piece is
solid whatever its density, so zero-density `"air"` carvings are solid, and `WorldSpec::base` is
omitted), the voxel bodies' leaves (`Engine::body_tree`) at `body.position` at the playhead
(boxes in unrotated axes: `pose.rotation` is ignored, and bodies are off the world's lattice),
spheres, the floor, the room's shells (solid only to a camera wholly inside the room, which is
drawn as an outline: it keeps the camera in, never out), and a net under everything. **It reads
the scene and never writes it**: the
camera has no mass and is in no scene, journal edit, undo step or reading. The settings are
data (`ui/camera.ron`, `camera::Settings`; `camera-set` changes one for the session).

The window's side is `cav-app/src/first_person.rs`. A session is entered by holding the right
button over a scene viewport (`Shell::mouse_fly`) or by `fly` (Shift+F) or `walk` (Shift+G),
also in the header's camera menu (`keyboard::Session::Fly`), and left by the release, Esc,
Enter, the word again or the window losing its focus; a double tap of Space switches flying and
walking; `noclip` (N, `Shell::noclip`, off by default, marked in the canvas) lets the camera
through matter and implies flying. While it is on, `Shell::keys` hands every press to
`Shell::fly_keys` and none to the router (only the actions of `first_person::WHILE_FLYING`
keep their keys); `Shell::fly_frame` reads the held keys, the raw motion and the wheel (the
speed in use, walking or flying, `Shell::session_speed`, shown in the canvas for a moment; Ctrl
sprints only where `platform::CTRL_SPRINTS`, not in a page) and `Shell::fly_step` moves the box and issues
the frame's one camera command; `Shell::fly_capture` asks the platform seam for the pointer and
gives it back (`platform::capture`: `CursorGrab` and `CursorVisible` natively, pointer lock in
a page, where `platform::motion` is the page's `movementX/Y`); a session lays a sheet over the
window so that a click acts on nothing under the unseen pointer. The view's near plane is a
hundredth of its distance to the target, so a session holds the target a metre before the eye
(`first_person::EYE_DISTANCE`) from its first move and puts the orbit's distance back at its
end: a wall the box touches (0.3 m from the eye) is never cut away. `eye` and `walk-for` are
the scripts' way in (the demo's pictures). A camera command a frame costs the journal one entry
a run (`Command::overwrites`), as an orbit drag does; while the scene plays, each frame's seek
comes between and the journal holds both, as it does for an orbit drag during play.

**The top bar and the transport (S20).** The top bar is one row (`menu_bar` in
`cav-app/src/panels.rs`, `docs/design/workspace.md` §4): the menus, the layouts as tabs (the
built-in ones of `ui/layouts.ron`, then the session's own: `+` runs `layout save`, which keeps
the mosaic and what each viewport shows as a new `LayoutData` in `Shell::session_layouts`,
window state, gone with the window), the command search, and at the right the scene's name with
its unsaved mark; the keyboard's breadcrumb stands before the name while navigation is on. What
it paints is in `Layout::top_bar`. The time is the transport's: the timeline's head row
(`cav-app/src/transport.rs`, the design's §5) has start, step back, play/pause, step forward and
end as icon buttons, each an action of `ui/actions.ron` (`seek start`, `step -1`, `play`,
`step 1`, `seek end`; their keys work in the `timeline` scope; `needs` says when each is
disabled and why), the speed (a drop-down whose rows are the actions of the menu `Scene/Speed`;
`Shell::speed` multiplies the frame's step in `Shell::advance`), what playing does at the end
(`transport::AtEnd`, `end loop|stop|run-on`, the rows of the menu `Scene/At the end`), and
`t [time] / [duration] s` and `shot [n] / count` as fields: a time or a shot's number typed
seeks there, and a duration typed is the `Set` of `duration` the Scene card's editor issues
(`editors::command_for`: one edit, one undo, refused by the engine as the card's is). At the end
of the timeline `Shell::advance` loops to 0, or stops with the playhead at exactly the duration,
or runs on (`Shell::run_on_past`): the duration grows by whole blocks of its length when the run
first reached the end, each extension a `Set` that continues the one before (the engine folds a
run of sets of one path into one step of undo whatever seeks come between), up to
`cav_sim::spec::limits::DURATION`, where playing stops and the log says so. Each extension is an
edit, so the signal is stale until the forward worker has computed it for the longer timeline. A
step lands on a readout of the engine's own shots (`Engine::shots`; `transport::place` finds the
neighbours by bisection and makes no time of its own), those of the selected tower, else the
first's; with Shift it moves one mean cadence cycle; a held button repeats on the keyboard's
clock. `seek start` and `seek end` are the engine's
console's (read against the scene, journalled as the seek to that time); `step` and `speed` are
the window's, as `end` is. The keyboard's `timeline` scope is `transport::CONTROLS` in that
order, then the scrubber. What was drawn is in `Layout::transport`.

Every edit, from a viewport, a panel, a key or the command palette, ends in one `Command`
through `Engine::apply`: the Move tool's gizmo, the transform session and the inspector's field
all issue the same `Set` of a body's anchor; a run of them (a drag, a held key, a typed distance)
is one undo whatever comes between its steps (seeks while the scene plays, camera moves: the
engine keeps the run's path until another edit, Home included: the engine's private `run`), and
a run that ends where it began leaves no step (`History::continued`). A transform session holds
every key that is not a global; a global ends it cancelled first, and anything that takes the
keyboard out of it (a click in a window, a drag in the view) ends it with its move kept. Camera
moves and changes of the mosaic are `ViewCommand`s, journalled and never undone, but for `Home`,
whose `Edit::View` step undo takes back. The engine keeps the scene as last opened or saved
(`Engine::baseline`) for a field's reset and the window's unsaved mark.

## Where each kind of thing lives

| Thing | Where | Recipe |
|---|---|---|
| A physical constant, with its source | `cav-core/src/constants.rs` | — |
| The forward model: arms, quadrature, the audited read, the `Source` trait | `cav-core/src/forward.rs` | [a source](extending/a-source.md) |
| Periodograms, the NUFFT | `cav-core/src/spectrum.rs` | — |
| Positions far from the origin (TASK-S24-03, K2): every position is an `f64` and every GPU number an offset formed in `f64` on the CPU, rounded to `f32` after. `WorldGrid::brick_lo_from(level, key, from)` is `(origin − from) + key · side`: exact on a dyadic pitch (a world moved by 2²⁴ m reads and draws the same bits), one rounding (≤ 2⁻⁵³ of the distance: 1.1 nm at 10⁷ m) otherwise. `Terrain::frame` (the world's origin) makes the hills a function of an offset. `SceneSpec::shifted(by)` moves a whole scene; `dev::precision_far_planet` is `precision-far` at 10⁷ m. The camera's `view_proj` is local already (`Camera::origin` is the target); the GPU has no absolute position anywhere | `cav-core/src/voxel/world.rs`; `cav-sim/src/shift.rs`, `dev.rs`; `cav-render/src/world.rs`; `crates/cav-sim/tests/far_town.rs`, `crates/cav-render/tests/gpu_far.rs` | [a world piece](extending/a-world-piece.md) |
| Cadence closed forms, keyed random numbers | `cav-core/src/cadence.rs` | — |
| The sine and cosine of an angle in turns, the same bits natively and in wasm (exact reduction by quarter turns, fixed polynomials, `+ − ×` only; within 1 ulp); for every periodic motion, not for radians or the kernels' `atan2` and `ln` | `cav-core/src/trig.rs` (`sin_cos_turns`, `sin_turns`, `cos_turns`) | — |
| Time without limit (TASK-S6-12, S29): `Time { span: i64, offset: f64 }`, `span · 2²⁰ s + offset`, normalised to `|offset| < 2²⁰ s`, with `+ f64`, `since`, `plus`, `minus`, `midpoint`, `rem(period)`, exact `cmp`, and `from_periods(k, period)` / `periods_before` for a regular schedule's exact grid and count. **A periodic law's phase is `turns(f, t)`, never `f · t`**: the span's part exactly in `i128`, the offset's by Dekker's two-product, within 2⁻⁵⁰ turns at any `t`; then `cav_core::trig`. `Time::add_exact` (and only it) keeps the rounding of a sum in `low` (≤ 2⁻³³ s a call), read by `turns`, `rem` and `since_exact`: the reader uses it for a flight node's time (`readout − 2T`, `+ τ`), so a node's phase at `t` and at `t` plus whole periods is the same bits. Every public operator (`+`, `plus`, the playhead, serde, the wire) returns `low = 0`, so equal times have equal phases and `low` cannot accumulate. `Source::difference` and `breaks`, `Reader::read*`, `Motion::position`, `Orientation::rotation`, `BodySpec::pose`, `Poses`, `Engine::time`, `Command::Seek`, `Query::Reading`, `SceneView::time` and the wire's reading request all take or return a `Time`; those that are called from many places take `impl Into<Time>` (seconds as an `f64` still works). A `Time` is a bare number in JSON below a span and `{span, offset}` after (`cav-sim/src/time_serde.rs`). Shot lists are `Time` since TASK-S29-03 (`Shots::clock`, `Signal::clock`); spec fields (`duration`, `appears`, `Pass.start`) and the plots' and the app's axes stay `f64` seconds (`limits::DURATION` is 1e12 s; the transport's run-on stops at `limits::RUN_ON`, 1e6 s) | `cav-core/src/time.rs`; `cav-sim/src/motion.rs`, `orientation.rs`, `pose.rs`, `time_serde.rs`; `cav-engine/src/engine.rs`, `command.rs`, `forward/wire.rs` | [a body or a motion](extending/a-body-or-a-motion.md) |
| A field of a scene (its type, unit, range, doc string) | `cav-sim/src/spec.rs`, `motion.rs` | [a body or a motion](extending/a-body-or-a-motion.md) |
| Getting, setting and listing fields by path | `cav-sim/src/paths.rs` | — |
| A body's pose (TASK-S6-09): its position and how it is turned (`Quat`, `Pose`), both closed forms in time. `BodySpec.orientation` (`Fixed`, `Spin` with an optional pivot, `Precession` with nutation, `FreeTop`: the torque-free symmetric top) is none for a body that does not turn, and then nothing about the body changes, to the bit (not written to a scene file; `BodySpec::pose` is `Pose::at(motion.position)`). **Every place that puts a body in a scene asks `Poses`** (`SceneSpec::poses()`, compiled once; `SceneSpec::body_position` for one ask; `BodySpec::pose` is the body alone, with an `In` frame at the origin): the read, the bundle (`source_position`, `source_orientation`), the probe, the views, the drawing, the camera, the inspector. A pivot is the body-frame point the body turns about: the motion says where it is, the centre goes round it | `cav-core/src/maths.rs` (`Quat`, `Pose`); `cav-sim/src/orientation.rs`, `pose.rs`, `spec.rs` (`BodySpec::pose`) | [a body or a motion](extending/a-body-or-a-motion.md) |
| Motion trees (TASK-S6-10): a `Motion` is a tree whose leaves are the closed forms and the new primitives (`Path`: a polyline with rounded corners, Catmull–Rom or Bézier curve walked by arc length with a speed and a ramp; `Waypoints` with dwells; `Keys`), and whose nodes are combinators (`Sum`, `Sequence` over windows, `Repeat`, `Warp` of the clock, `Reverse`, `Mirror`, `Scale`, `In` another body's frame). Compiled once into a `Node` (path tables built, frames turned into body indices) by `Poses`, which refuses a missing frame, a circle of frames and a join that jumps (a sequence's pieces and a repeat's seam must meet to 1e-9 m), each in words naming the body. **Kinks, period and quickest part are derived through the tree** (`Node::breaks_into`, `cycle`, `fastest`; a repeat lists a kink in every copy, a warp maps its child's, a frame adds its body's): the read cuts its quadrature at `Poses::breaks`, the drawn path and the period use the same, so an unlisted kink is a failing test (M2). Bounded: depth 16, 256 nodes, 4096 points, 100 000 kinks a body. A path's length carries its error bound (`Motion::path_length`) | `cav-sim/src/motion_tree.rs`, `curve.rs`, `motion.rs`, `pose.rs`; `cav-render/src/path.rs` | [a body or a motion](extending/a-body-or-a-motion.md) |
| Live motion (TASK-S6-13, S29): `Motion::Live(live::Live)`, a body thrown at an instant (`at`, a `Time`) with a position, velocity, orientation and spin, moved by a **law as data** (`Law`: gravity, `Drag`, `Spring`s to a point or to another live body, `Force`s and torques as `TimeFunction`s: a constant, keyframes or a periodic law) at a fixed power-of-two `step` (2⁻¹⁶ to 2⁻² s). **Gravity alone is a closed-form flight segment** (`live::flight`, `x₀ + v₀τ + ½gτ²`, one rounding, ledger line 0); any other law is classical RK4 (`integrate::Group`: the bodies a spring joins are one system in body order), a turning body under an inertia or a torque is the Strang splitting of the free rigid body with Cayley rotations and torque half kicks (`integrate::Rotor`, second order; TASK-S29-05 composes it to fourth), a body with neither is a constant spin in closed form. `+ − × ÷ √` only and no `mul_add` (a source check holds it), so the bits are the same on any thread count and machine. **A scene's tracks are made once by `Poses::new`** (`live::Tracks`: recorded `(x, v, a)` and `(q, q̇, q̈)` at each step's end, extended on demand under a lock, so what a thread asks decides how far it has been run and never what it holds); the pose between steps is a quintic Hermite (C²). The track is also run at half the step: the **ledger** carries its integration error (step doubling's difference × 2, plus a rounding floor linear in the steps) and its interpolation error (the quintic's distance from the cubic at the step's middle), turned into radians by the point-mass bound `m δx (1/r_l² + 1/r_u²)` read through the flight as a source (`live::LiveBound`, `read::live_ledger`, added to the shot's estimate). `BodySpec::pose` of a live body alone integrates from the spawn (a spring to another body is left out); every scene-level consumer asks `Poses`. A live body has no `orientation` (refused in words); a stepped body's track is held whole (at most `live::MAX_TRACK_STEPS`, refused in words by `SceneSpec::validate`). `Motion::velocity` (the exact derivative of every kind) and `live::impulse` (a pre-baked body becomes live with `Δv = J/m`, `ΔL = r × J`). **Spawn** is one `Insert` of `live::spawn`'s spec: the console's `spawn <starter> at x y z [v …] [spin …]`, `cav spawn`, MCP's `command` and the panel's Place tool. Live bodies pass through others and the floor (S7 adds contact) | `cav-sim/src/live.rs`, `live/integrate.rs`, `live/track.rs`; `motion.rs` (`Motion::Live`, `velocity`), `pose.rs` (`Poses::tracks`), `read.rs` (`live_ledger`); `cav-engine/src/console.rs` (`spawn`); `cav/src/main.rs` (`cav spawn`), `bench.rs` (`cav bench live`) | [a body or a motion](extending/a-body-or-a-motion.md) |
| The read of a turned body: the arm points and the arm line taken into the body's frame (`Rᵀ(p − x)`, `Rᵀẑ`) and every leaf read by the kernels along any line (`cube_difference_along`, `quadrupole_difference_along`, `octupole_difference_along`, `moments_bound_along`, `Faceted::difference_along`); far summaries turned as tensors (`Moments::turned`, `Summary::turned`). A body with no turn, or whose turn is exactly the identity at the time asked, takes the vertical code, so it reads as it did | `cav-core/src/voxel/kernel.rs` (`TreeBody::turned`), `turn.rs`, `polyhedral.rs`; `cav-sim/src/exact.rs` (`ExactBody::turned`), `read.rs` (`voxel_body`); the leaf view of a turned body in `voxel_view.rs` (`leaf_phases_of`) | [a body or a motion](extending/a-body-or-a-motion.md) |
| How a scene is read into a signal | `cav-sim/src/read.rs` | [a source](extending/a-source.md) |
| The read's one pool of threads (S25): every parallel step of a read (a body's shots, the chunks opened, the octree's summaries, the leaves of a flight node, the local expansion's samples, the towers read side by side) runs as numbered blocks on one persistent pool (`rayon`, used nowhere else), each result kept apart and combined in block order, so the bits do not depend on the threads; `pool::on_threads` sets the count for a test; no thread is made in `cav-sim`'s read outside it (a source check) | `cav-sim/src/pool.rs` | — |
| What a schedule is predicted to do | `cav-sim/src/schedule.rs` | — |
| A tower's shot clock (TASK-S29-03): `TowerClock::new(&schedule, cycle, duration)`, lazy and `Sync`. `launch(k)` is the schedule's **exact value rounded once** to a `Time`: the grid `k · cycle` (or the two cycles in turn) as `k · m · 2ᵉ` in `i128` **ticks of 2⁻⁶⁴ s**, plus the jitter's draw, summed exactly. A **walk's** running sum is an exact `i128` of ticks (each increment is an `f64` of at least a shot, 2⁻⁹ s, so a whole number of ticks), with a **checkpoint every 2¹⁶ shots** made the first time a later shot is asked for (`MAX_WALK_SHOTS` 2³¹ bounds how far it will sum). `count()` (shots whose place is before the end), `range(from, to)` (those launched in a window), `launches(range)` (sequential, one seek), `planned_at` / `taken_at` (gaps, the daily window, loss, all by the run's shot number). **Never loop `launch(k)` over a walk: use `launches`** (each `launch` seeks) | `cav-sim/src/timing.rs`; `cav-sim/src/read.rs` (`Shots::window`, `build`) | [a source](extending/a-source.md), [a plot](extending/a-plot.md) |
| An instrument preset | `cav-sim/src/presets.rs` | — |
| A dev scene | `cav-sim/src/dev.rs` and `scenes/dev/*.ron` | [a dev scene](extending/a-dev-scene.md) |
| The bundle's arrays and manifest (version 4: `source_orientation.npy`, each body's turn at each time as `w, x, y, z`; version 5, S29: `time_span.npy`, `time_offset.npy` and `first_shot`, a time as whole 2²⁰ s spans and an offset; version 6, S11: `channel.npy` `(T_max, D, 4)`, the gradiometer's channels, and the manifest's `channels`) | `cav-sim/src/bundle.rs` | — |
| The signal's channels and what is injected (TASK-S11-11): the observed ΔΦ **is** `((targets + ambient) + uldm) + noise` (`channels::add4`, the one place that forms it, called by `Signal::add_in`, `inject` and `add_noise`), each channel a per-shot array of the `Signal` (`targets`, `ambient`, `uldm`, `noise`). A body says `channel: Target` (default) or `Ambient` (`BodySpec::channel`, not written when default; the floor and the world are always `Target`, so a scene with no ambient body keeps its old bits); the scene's `injections` (`Injection::Tone { amplitude, frequency, phase, towers }`, not written when empty) make `uldm` at each taken shot's readout `Time` through `time::turns` and `trig::sin_turns`: exact at any time, no harmonics, on ΔΦ only. **Every writer of a signal sums through `Signal::add_for`/`add_in` (the engine's `assemble` too, with the channels it keeps beside its keys) and then `inject`/`inject_all`**; none adds into `gradiometer` itself. The noise model (TASK-S11-08) puts its draws on `noise` with `add_noise` | `cav-sim/src/channels.rs`, `Signal` and `channel_of` in `cav-sim/src/read.rs`, `assemble` in `cav-engine/src/forward.rs` | [a source](extending/a-source.md) |
| What a body weighs (its materials' or its `mass`: one rule for the bundle and the inspector; `get bodies[n].mass` answers the field) | `cav-sim/src/spec.rs` (`BodySpec::mass_in`, `mass_with`) | — |
| The Probe's reading of a point (the field of every body and a slab floor, the finest cell, its share of each tower's phase, what is not counted; a turned body's field and cell taken in its frame via `BodySpec::pose`) | `cav-sim/src/probe.rs`; `probe x y z` in `cav-engine/src/console.rs`, `Engine::probe`; the right panel's Probe tab in `cav-app/src/outliner.rs` (`probe`), the point's mark in `panels.rs` (`probe_mark`) | — |
| The scene tree's folders (`SceneSpec.folders`, a body's and a tower's `folder`): scene data for people, saved with the scene, written only when used (a scene without them serialises to the bytes it did); **the read ignores them** (nothing in `read.rs` looks at them, and the engine's contribution keys leave them out, so filing a body recomputes nothing). Only the Array and the Bodies take folders; at most 256, nested 8 deep. The edits are functions from a scene to a scene (`SceneSpec::folder_edit`) | `cav-sim/src/folders.rs`; `Command::Folder` and `folder new/move/rename/remove/duplicate` in `cav-engine` (one undo each: `history::Edit::Folders`, `Edit::Batch`); the rows, drag and drop, eye and lock in `cav-app/src/outliner.rs` | [a command](extending/a-command.md) |
| A body's drawn path: cut by its curvature, not by the clock (a chord's sag at most 1 % of the local radius of curvature, or 1 cm), only while the body exists, a repeating motion over one period, at most 4096 pieces a body and 131 072 a scene; a path that meets its cap is reported by `cav_render::decimation`, never silently coarse; the path of a body on a `Spin` with a pivot is its centre's (`path::orbit_rate`, `path_through`); a body that turns carries its axes on its path and where it stands, and its voxels, surface and pieces are drawn turned about its position (`Builder::turn` in `scene.rs`) | `cav-render/src/path.rs`; `Poses::period`, `fastest`, `breaks` (`Motion::period`, `fastest`, `breaks_within` for a motion alone) in `cav-sim/src/pose.rs` and `motion.rs`; drawn by `cav-render/src/scene.rs` | [a motion](extending/a-body-or-a-motion.md) |
| A command, a query, a reply | `cav-engine/src/command.rs`; applied in `engine.rs`; its words in `console.rs` | [a command](extending/a-command.md) |
| The workers, the cache of contributions | `cav-engine/src/forward.rs` | — |
| The world store (S25): the octree, each chunk's tree and each tower's read kept by a hash of what each depends on (`WorldKeys`: the grid, base and pieces; the pieces reaching a chunk; the tower's aim, instrument and read settings, not the readout), held to `MAX_WORLD_STORE_BYTES` (512 MiB natively, 128 MiB a Web Worker; trees dropped first, then octrees and reads, least recently used first); the octree's pass makes each chunk's tree (`Octree::build_with`), so a read voxelises each chunk once; an edited world's octree is made from the one held of the world before it on the same grid and base (`Octree::update_with`: the chunks whose tree key changed made again, their ancestors summed again, the rest kept; the same bits as a fresh build), and each tower's read patched from its read before (`edited_from`, `patch_tower`, TASK-S25-25: the changed chunks after less before, near ones leaf by leaf and far ones by their expansion within half of what the kept read leaves of its tolerance, their bounds added to the ledger; within the ledgers of a fresh read, not its bits; past `MAX_PATCH_CHUNKS` or on another grid or base, read afresh); a second read of a world waits for the first (`claim`) and takes what it kept; the playhead's reading of a static world is composed from the signal's kept reads (`reading_in`). `cav-sim` holds no store: the engine's is `forward::world_store`, shared by both workers and by `wire::serve` | `cav-sim/src/world/store.rs` (`WorldStore`, `WorldKeys`, `tower_keys`), `read_world_in` in `cav-sim/src/world.rs`, `contribution_in` and `reading_in` in `cav-sim/src/read.rs`; `world_store` in `cav-engine/src/forward.rs` | — |
| Undo and the journal's budget | `cav-engine/src/history.rs`, `journal.rs` | — |
| A plot or a figure | `cav-plot` | [a plot](extending/a-plot.md) |
| What colours voxel bodies, their cubes and overlays in a view | `cav-sim/src/voxel_view.rs`; trees kept by `cav-engine/src/voxels.rs` | [a plot](extending/a-plot.md) |
| The colour maps of fields (sequential, diverging) | `cav-render/src/colour.rs` | — |
| A legend of a field or of the tree overlay's depths; a view of voxel bodies as a vector figure | `cav-plot/src/voxels.rs` (`legend`, `tree_legend`); pasted into `cav render` pictures by `cav/src/session.rs` | [a plot](extending/a-plot.md) |
| The scene as a technical drawing on paper (`figure paper`: a plan or a section, ink on cream at a scale 1:N, outlines of the world from coarse bricks, hatching, scale bar, north arrow, dimensions, title block; at most `MAX_PAPER_BRICKS` bricks, `MAX_PAPER_ITEMS` items, `MAX_PAPER_POINTS` points) | `cav-plot/src/paper.rs`; `PaperView` in `cav-engine/src/command.rs`; written by `paper` in `cav-plot/src/figure.rs` | [a plot](extending/a-plot.md) |
| Redrawing a figure from its data, in Python | `python/cavendish_figures` (matplotlib style sheets, `load`, `redraw`) | [a plot](extending/a-plot.md) |
| A panel, an editor (the inspector's sections, resets, lists), the timeline's lanes | `cav-app/src/panels.rs`, `editors.rs`, `timeline.rs` | [the window](extending/a-tool-or-panel.md) |
| The top bar (menus, layout tabs, search, the scene's name) and the transport (the timeline's buttons, what playing does at the end, speed, time, duration and shot; `docs/design/workspace.md` §4, §5) | `menu_bar` in `cav-app/src/panels.rs`; `cav-app/src/transport.rs` (`CONTROLS`, `place`, `step`, `AtEnd`), `Shell::advance` and `Shell::run_on_past` in `shell.rs`, its actions in `cav-app/ui/actions.ron` | [the window](extending/a-tool-or-panel.md) |
| The tool palette (its place, its flyouts) and a tool's options row (`docs/design/workspace.md` §3) | `cav-app/ui/tools.ron`, `cav-app/src/tools.rs` (`Variants`, `Behaviour::has_options`), `cav-app/src/tool_palette.rs` | [the window](extending/a-tool-or-panel.md) |
| A viewport's header and its controls; the navigation gizmo; the status bar (`docs/design/workspace.md` §2) | `cav-app/src/header.rs`, `cav-app/src/navgizmo.rs`, `footer` in `cav-app/src/panels.rs` | [a view type's header controls](extending/a-view-or-a-layout.md) |
| The scene tree (groups, folders, icons, eye and lock, status dots, and under `Surroundings` the `world` row with its foldable `Target::WorldPiece` rows), the Readings tab and the Probe tab; the inspector's header, cards and Info card (`docs/design/panels.md`); the panels' sizes (`cav-app/src/theme.rs`, `docs/design/workspace.md` §0) | `cav-app/src/outliner.rs`, `cav-app/src/inspector.rs` | [the window](extending/a-tool-or-panel.md) |
| An action: a menu item, a key, a palette entry; the big scopes' order | `cav-app/ui/actions.ron`, read by `cav-app/src/actions.rs`; drawn by `menus.rs`, `palette.rs`, `sheet.rs` | [the window](extending/a-tool-or-panel.md) |
| The keyboard model: scopes, modes, the ring, the router, held keys | `cav-app/src/keyboard.rs` (pure logic, tested as a state machine); the frame registers into it from `panels.rs` and `editors.rs` | [the window](extending/a-tool-or-panel.md) |
| A tool (Select, Move, Place, Probe), the gizmo, the transform session | `cav-app/ui/tools.ron`, `cav-app/src/tools.rs`; its pointer handling in `panels.rs` `canvas` | [the window](extending/a-tool-or-panel.md) |
| A layout of the window | `cav-app/ui/layouts.ron`, `cav-app/src/layouts.rs` | [the window](extending/a-tool-or-panel.md) |
| The mosaic of viewports: the grid of labels and its weights, split, close, swap, resize (pure data and functions) | `cav-sim/src/mosaic.rs` (`Mosaic`); held by the engine (`Engine::mosaic`, `ViewCommand::Mosaic`, views carried with their labels in `engine.rs` `set_mosaic`); `mosaic`, `split`, `close`, `swap` in `console.rs` | [a view or a layout](extending/a-view-or-a-layout.md) |
| A viewport as drawn: its picture or plot, its pointer, its right-click menu; the splitters; a floating viewport and its empty place | `cav-app/src/panels.rs` (`viewport`, `canvas`, `splitters`, `floating_viewport`, `figure`); the window's own state in `shell.rs` (`Shell::floating`, `Shell::maximised`; `viewport <close\|swap\|pop-out\|dock\|type\|camera\|overlays> [N]` in `Shell::viewport_command`) | [a view or a layout](extending/a-view-or-a-layout.md) |
| The camera's arithmetic: frame, zoom toward the pointer, the first-person camera (look, eased movement) and its settings | `cav-app/src/camera.rs`, `cav-app/ui/camera.ron`; `ViewCommand::Camera` in `cav-engine/src/command.rs` | — |
| A first-person session in the window (fly, walk, noclip): its keys, its frame, the pointer's capture, the marks in the canvas | `cav-app/src/first_person.rs`; the platform's half in `cav-app/src/platform/{native,web}.rs` (`capture`, `motion`, `capture_lost`) | — |
| The physical camera's box: gravity, jump, step-up, sliding, swept collision (pure); the world's voxels swept through the shared ray query | `cav-app/src/walk.rs` (`Walker`, `Occupancy`, `Near`) | — |
| What the camera collides with in a scene (read only): the world's voxels as the ray query's occupancy (up to `MAX_COVER_CELLS`, exact lattice boxes past it), the rest as boxes | `cav-app/src/occupancy.rs` (`Matter`, `Matter::world_region`) | [something the camera collides with](extending/something-the-camera-collides-with.md) |
| The editor's windows: history, new-scene wizard, Open, Save | `cav-app/src/dialogs.rs` | [the window](extending/a-tool-or-panel.md) |
| What Add adds (starters) | `scenes/starters.ron`, `cav-sim/src/starters.rs` (`add <name> [at x y z]`, `duplicate <path>`) | [the window](extending/a-tool-or-panel.md) |
| A CLI subcommand, an MCP tool | `cav/src/main.rs`, `mcp.rs` | [a command](extending/a-command.md) |
| A dataset column and its role; what a model may be shown | `cav-data/src/fields.rs` (`REFERENCE`, `select`); generated `docs/datasets/fields.md`, `python/cavendish/_fields.pyi`, MCP `fields` | [a dataset field](extending/a-dataset-field.md) |
| The likelihood toolkit, noise whitening, baseline (a) and the CRB table (`cav bench crb`) | `cav-infer/src/likelihood.rs` (`Model`, `Family`, `fisher_of`), `sigma.rs` (`Sigma`), `linalg.rs` (`cholesky`, `svd`), `baseline.rs` (`Bank`, `WhitenedBank`, `refine`, `fit`), `report.rs` (`Study`, `markdown`); CLI bench in `cav/src/bench.rs` (`crb`) | [a baseline](extending/a-baseline.md) |
| A validation case | beside the test of what it checks, with `cav_validate::case!` | [a validation case](extending/a-validation-case.md) |
| A shape a body can be made of; `cover`; meshes | `cav-core/src/voxel/shape.rs`, `mesh.rs` | [a shape](extending/a-shape.md) |
| The voxel tree, its moments and cuts; the voxeliser and the raster oracle; `VoxTree::build_with_unit` (a part of a body takes its parent's `unit` bit for bit) | `cav-core/src/voxel/tree.rs`, `voxeliser.rs` | — |
| A rigid body's mass properties (S7): `LatticeMoments`, exact `i128` sums of a sampled tree's count and first, second and third moments per material (order- and thread-free), mass `N × unit`, centre and inertia from them, the principal frame by a fixed-order Jacobi (`Principal`); a tree with cut or shared cells takes `VoxTree::body()`'s `f64` moments (`MassSource`) | `cav-core/src/voxel/lattice.rs` | [a voxel body](extending/a-voxel-body.md) |
| Cut cells: each boundary cell clipped exactly (convex solids by half-spaces, meshes by the signed vertical-prism decomposition, curved solids by their analytic surface), the tree's sorted `cuts`, `voxelise_cut`; how a cut cell is read (`Fill`, `Centroid`, `Second`: `TreeBody::read_as`; `Pieces`, the exact piece near an arm: `piece_solids`, `TreeBody::with_pieces`, and its ledger, the bound on what the far cut cells' moments leave out: `TreeBody::ledger`, `moments_bound`); a body's `representation` | `cav-core/src/voxel/cut/` (`Clip`, `Representation`), `kernel.rs`; `cav-sim/src/shape.rs` (`Representation`) | [a shape](extending/a-shape.md) |
| The potential of a uniform cube (series, octants, prism; near an arm the prism's difference only where its rounding is bounded, else octants: S5 §7.4); a voxel body as a source | `cav-core/src/voxel/kernel.rs` | — |
| The gravity of a uniform polyhedron in closed form (Werner & Scheeres' face form, [X] §1.1's rounding rules: potential, attraction, `Σω`, the arms' difference) and a closed mesh's exact moments; `EXACT_WITHIN` | `cav-core/src/polyhedral.rs` (`Faceted`) | — |
| The fundamental Rayleigh wave of a homogeneous half-space and its gravity in closed form (TASK-S12-06): the Rayleigh speed by bisection of the secular cubic, Harms's `γ`, the traction-free displacement (Harms Eq. 39 with the sign corrected) and its dilatation, and the potential, vertical acceleration, vertical gradient and horizontal acceleration below (Eq. 97) and above (Eq. 96, 100) the surface; plain `f64`, `+ − × ÷ √` and `exp`; the field of many waves is `cav_sim::ground`'s (S12-02) | `cav-core/src/rayleigh.rs` (`HalfSpace`, `Wave`, `speed_ratio`, `gamma`) | [a source](extending/a-source.md) |
| The gravity of a polyhedron of linear density `ρ₀ + g·x` in closed form (Holstein 2003 on the uniform kernel's own edge and face terms: potential, attraction, gradient tensor; the uniform tensor at `g = 0`), its exact mass and centre of mass; `LINEAR_EXACT_WITHIN` (20 sizes) | `cav-core/src/polyhedral/linear.rs` (`LinearDensity`, `Faceted::linear_field`) | — |
| A body made of voxels (`BodySpec.shape`) | `cav-sim/src/shape.rs`; read in `read.rs` (`voxel_body`) | [a voxel body](extending/a-voxel-body.md) |
| A body read exactly, no voxels (`shape.representation: Exact`): the closed form near, the exact moments and their rigorous bound far; any `cav_core::analytic::Analytic` (a `Faceted` solid, or an analytic body); the switch from each body's `Rounding` law and the octupole's bound | `cav-sim/src/exact.rs` (`ExactBody::analytic`); chosen in `read.rs` (`voxel_body`); the kinds in `cav-sim/src/shape.rs` (`ShapeKind::analytic`) | [a voxel body](extending/a-voxel-body.md), [a source](extending/a-source.md) |
| The analytic bodies: special functions (`R_F`, `R_D`, `R_C`, the AGM), jets (`Real`, `Jet<N>`), graded Gauss panels, the ellipsoid, ring, rod, sheet, disc and revolved solids with their moments, rounding class and 50-digit oracles (TASK-S5-07; method: `docs/research/s29-analytic-bodies.md`) | `cav-core/src/analytic.rs`, `cav-core/src/analytic/` | [a source](extending/a-source.md) |
| The voxel shapes that draw the analytic bodies (`Cone`, `Torus`, `Annulus` by `Section`); a thin body (`Ring`, `Rod`, `Sheet`, `Disc`) is drawn one pitch thick | `cav-core/src/voxel/revolved.rs`; `ShapeKind::solid_drawn` | [a shape](extending/a-shape.md) |
| Solids from a 2-D profile: `Profile` (outline and holes; polygon, circle, rounded rectangle, flattened Catmull–Rom; its moments by Green), `Extruded`, `Lathe` (revolve, whole or a wedge), `Swept` (parallel-transport frames, mitres), their closed forms and refusals in words; the scene's `ProfileSpec` and `ShapeKind::{Extrude, Revolve, Sweep}` (TASK-S6-06) | `cav-core/src/voxel/profiled.rs`, `profiled/`; `cav-sim/src/profile.rs`, `cav-sim/src/shape.rs` | [a shape](extending/a-shape.md) |
| A material (density, colour, elastic and thermal properties); the library; a scene's own | `scenes/materials.ron`, `cav-sim/src/materials.rs` | [a material](extending/a-material.md) |
| Density as a function of position (S6, TASK-S6-07): a material's `field` (polynomial, improved Perlin or value noise, an integer hash, piecewise, a sampled texture, sums and products), integrated once into each leaf's exact moments to third order (split at the field's planes, Gauss–Legendre of the right order; the adaptive `n` against `n + 2` rule with its estimate in the ledger for a field of no structure); a graded leaf read as its best linear density exactly (the cube kernel, and the zero-mean part by Holstein's closed form within 5 sides of an arm point, beyond by the cheapest of its dipole and octupole, a 4³ or a 5³ Gauss–Legendre point set that keeps what it leaves out within the cube kernel's own rounding; no halving) and the rest (the residual's second and third moments) as a quadrupole and an octupole beyond two half-diagonals, what is left out bounded and added to the read's estimate (`GradedLedger`, as `ExactBound` is); a field with curvature graded on the finest cells only (no merged leaves: `VoxTree::unmerged`), a linear one keeping its merged leaves; a graded cut cell by its best linear density near; a turned graded voxel body refused in words; an `Exact` body of a linear field by TASK-S6-16 near and its graded moments far; the floor's `gradient` as the slab of the same column mass; the bundle's `density` line; colour by density | `cav-core/src/density.rs` (`DensityField`, `Field`, `grade`, `box_moments`, `convex_moments`, `noise_digest`), `cav-core/src/voxel/graded.rs` (`GradedCube`, `best_linear`), `cav-core/src/voxel/kernel.rs` (`GradedLedger`), `VoxTree::graded`, `VoxTree::unmerged`, `cav-sim/src/materials.rs` (`DensityFieldSpec`), `ShapeSpec::tree_within`, `cav-sim/src/exact.rs` (`ExactBody::linear`), `FloorSpec::gradient` | [a density function](extending/a-density-function.md) |
| Importing a mesh file as a body (OBJ, STL; held in the scene as `Triangles` up to 10,000 triangles, larger ones kept by the session by the hash of their bytes as `Mesh { hash }`, sent to a page's workers once); files dropped on the window | `cav-sim/src/import.rs`, `cav-sim/src/assets.rs`, `cav-engine/src/forward/wire.rs` (`with_assets`), `cav-app/src/lane.rs` (`holds`); `import` in `cav-engine/src/console.rs`, `Engine::keep_dropped`; the window in `cav-app/src/dialogs.rs` (`ImportForm`); a page's dropped bytes through `platform::dropped` | [a shape](extending/a-shape.md) |
| A body of several materials: parts added, painted and erased in order; a cell two materials share | `cav-core/src/voxel/layers.rs` (`voxelise_layers`), `VoxTree::mixed`; the parts in `cav-sim/src/shape.rs` (`PartSpec`) | [a material](extending/a-material.md) |
| Colour by field, overlays (leaves, a cut, the whole tree by depth), section planes (`Cutting`: a 2-D section square-on, a cut-away otherwise), the cubes and cells a view draws (full-tree bodies greedily meshed on the exact Morton lattice in body-local space, interior faces culled and coplanar equal-colour faces merged, cached in LRU `BODY_MESH_CACHE` within `MAX_BODY_MESH_CACHE_ENTRIES` = 64 and `MAX_BODY_MESH_CACHE_BYTES` = 16 MiB so rigid motion and camera orbits never re-mesh leaves, while `Section` keeps `SECTION_GAP` cut-plane insets and `MeshOverVoxels`/`Wireframe` keep per-leaf box edges; uploaded each frame into persistent grow-only `SceneBuffers` via `queue.write_buffer`: TASK-S25-46) | `cav-sim/src/voxel_view.rs` (`BodyCubes`, `Cube::key`); drawn in `cav-render/src/scene.rs` (`drawables_with`, `BODY_MESH_CACHE`) and `renderer.rs` (`SceneBuffers`) with `colour.rs`; trees kept by `cav-engine/src/voxels.rs` | — |
| A body's draw mode (`draw voxels\|fill\|mesh\|mesh-over-voxels\|pieces`, `ViewSpec::body_draw`): its voxels, shaded by their exact fill (a body read `Sampled` clipped for the picture, its read unchanged), its own triangles (a curved solid tessellated: `surface`), the triangles inside the voxels' outlines, or each cut cell as its clipped piece (`CellClip::surface`, `piece_surfaces` in `cav-core/src/voxel/cut/`); `overlay centroids`; `MAX_DRAWN_TRIANGLES` a view | `cav-sim/src/body_draw.rs` (`BodyDraw`, `Surface`, `surface`); the frame in `voxel_view.rs` (`voxel_frame_drawn`, `Look`, `Extras`); surfaces, pieces and clipped trees kept by `cav-engine/src/voxels.rs`; drawn in `cav-render/src/scene.rs` | [a shape](extending/a-shape.md) |
| The world volume: chunks of 32³ cells with palettes, the far field's bricks, terrain, keyed by 64-bit `ChunkKey`s (three `i64` within ±`MAX_KEY` = 2⁴⁷, S25); region files (bytes, format 3 holding compressed records, `MAX_RECORD_BYTES`, `Region::from_slots`, `chunk_of_slot`, `region_hash`, `Manifest` capped by `MAX_MANIFEST_REGIONS`; S5's format 1 and TASK-S24-02's format 2 converted by `convert_v1` and `convert_v2`); a chunk as packed columns (`packed`, version 1: gaps, levels, materials, full flags and the partial counts, each as a constant, bit-packed or run-length, every count checked before it is reserved, S25) and sealed with deflate (`cav-engine/src/sealed.rs`, version 2, `miniz_oxide`: `encode_chunk`/`decode_chunk` and `encode_cells`/`decode_cells`, written into format-3 region files by TASK-S25-14) | `cav-core/src/voxel/world.rs`, `region.rs`, `packed.rs`; `cav-engine/src/sealed.rs` | [a world piece](extending/a-world-piece.md) |
| Surface addressing for a planet (S25): a 64-bit `TileKey` (face, level, i, j) beside the `ChunkKey`, S2's quadratic tiling in exact integers (a chunk is under the tile holding its centre; `Surface::chunks_under`, `tile_of_chunk`, `neighbour` across the cube's face edges, `corner`/`corner_direction` bit-equal on a shared edge); the plane is its one face (`Surface::Plane`, key = chunk + 2²⁷); not yet used by the store, the streaming or the cache (TASK-S24-11 wires it) | `cav-core/src/voxel/surface.rs` | [a world piece](extending/a-world-piece.md#addressing-a-surface-by-tiles) |
| A scene's world: its spec, its pieces made solids, its read: the whole world, through the octree and each tower's walk, the opened chunks leaf by leaf, each leaf at its series order from the read's budget (`budgeted_orders`, `SERIES_SHARE`, S25: the orders' bound in the ledger), a near leaf halved once for the flight where its halves' series then fit the budget (`split_near`, `SPLIT_SHARE`, S25: its bound in the ledger too), the ledger added to the estimate (`read_world`, `read_world_in` through the world store, `read_tower`, `open`); `world.read.radius` is the bubble, read leaf by leaf; a world past the octree's caps is not read (`truncated` 0) | `cav-sim/src/world.rs`; source `SourceId::World` and its `WorldLedger` in `read.rs`; the badge `world_text` in `cav-engine/src/engine.rs` | [a world piece](extending/a-world-piece.md) |
| A node's summary of its matter (raw moments to the fifth about its own centre, signed and additive; absolute moments `A_0 … A_16`, the even ones exact for a cube, the odd ones batched in `[f64; 4]` SIMD `sqrt` chunks with `const SQRT_3` and zero-weight odd `axis_means` skipped, `0`-ULP bit-identical, TASK-S25-52; reach), moved (`const CHOOSE`, `FIFTH_SHIFT_TERMS`) and summed by the upward rule; its expansion to order 5 (`kept`: the octupole for an analytic body's) and the bound on the rest, the smaller of its gradient's and its value's form order by order (S25) | `cav-core/src/voxel/summary.rs` (`Summary`) | — |
| The world as one octree (S5): chunks with matter found top-down (`chunk_keys`, `chunk_keys_within`), summarised in parallel, merged upward to at most eight roots, each node with its leaf count; after an edit (`update_with`, `WorldKeys::dirty_regions`, S25, TASK-S25-52) only the pre-edit ∪ post-edit AABBs of changed pieces are searched and compared, falling back to a full search on global grid/base/material changes; keys `NodeKey (level, ChunkKey)` as S4's bricks; `MAX_READ_CHUNKS_WHOLE`, `MAX_WORLD_NODES` | `cav-sim/src/world/octree.rs` (`Octree`, `chunk_cubes`, `chunk_keys_within`, `Remade`) | — |
| The shared voxel ray query (S25, TASK-S25-13, -31, -32, -33): a world's or body's occupancy as level-0 bricks (32³ bits, the 4³ sub-block mask), wholly full blocks of `2^u` chunks (`full`) and the bricks of `2^l` chunks above; `cast` and `cast_world` (a hierarchical Amanatides & Woo DDA, crossings made from their planes, the same first hit bit for bit as a brute force; `cast_world` consults `ChunkLookup::{Occupied, Empty, Missing}` with one single-chunk cursor so resident chunks and chunks voxelised empty govern where held by `Streaming::chunk_lookup`, while non-resident chunks fall back to the pieces' conservative `cover` on `Grid::sample_box` without waiting) and `sweep` (a box's first contact); `MAX_RAY_STEPS`, `MAX_SWEEP_CELLS`; used by the app's pick (`Shell::canvas_pick`, `tools::pick`, `tools::world_hit`: `World::cast` and `World::piece_at` naming the piece and selecting `Target::WorldPiece(n)` — with its own outliner row, `select piece N`, inspector cards, `frame`, `duplicate`, `remove`, `rename` and 12-edge `scene.rs` highlight — and every visible, present voxel body via `Occupancy::of_tree` — sub-chunk leaves a `u32` row word at a time, leaves of `level ≥ 5` as single `full` blocks — `cast_posed`, `leaf_of` within `0..SIDE`, and `Voxels` keeping occupancies by `Weak<VoxTree>` within `OCCUPANCY_CACHE_BYTES`) and by the walk camera (`sweep` of its leading face for its move, `highest_overlapping` for what it is inside; the cells made from the spec for the region of the move, `Matter::world_region`). Never for the gravity read | `cav-core/src/voxel/ray.rs` and `ray/body.rs` (`Occupancy`, `ChunkLookup`, `Hit`, `plane`, `first_contact`, `cast_world`, `overlapping`, `highest_overlapping`, `of_tree`, `cast_posed`, `leaf_of`); `Brick::of_cells`; `World::cast` and `World::piece_at` in `cav-sim/src/world.rs`; `Streaming::chunk_lookup`, `Voxels::occupancy` and `Engine::body_occupancy` in `cav-engine`; `pick`, `body_hit`, `world_hit`, `world_occupancy` in `cav-app/src/tools.rs`, `Shell::canvas_pick` in `shell.rs` | — |
| The walk (S5): per tower, the Sum MAC on one global ledger (a priority queue on each node's bound, ties by key; `Q_MAX`; the bubble opened), capped by `MAX_CUT_NODES` and the read's work, a stopped walk not settled; the far field of a cut (`far_field`) and its ledger read through the flight (`LedgerSource`) | `cav-sim/src/world/walk.rs` (`walk`, `Cut`, `Aim`, `Far`) | — |
| A chunk opened into its own tree (S5, TASK-S5-27): its blocks of 2 to 16 cells with two leaves or more as nodes, each summarised from its leaves; the walk queues them like the octree's nodes (`walk_with`), `walk_into` makes the trees of the chunks a walk opens (shared by the towers of one read) and walks again until none is read whole; the cut's accepted blocks and runs of leaves | `cav-sim/src/world/inner.rs` (`ChunkTree`, `InnerKey`, `Part`); `walk_with`, `walk_into` in `world/walk.rs` | — |
| A world recipe (S25, TASK-S24-05, rows K4 and X7): a seed and layers (a box, or a height field whose surface is an expression of integer-hash value noise, hills by the portable sine, `+ × min max abs`), at most 64 layers, depth 16 and 256 nodes, versioned and hashed; a chunk is a pure function of `(recipe, grid, key)` made by `Generator::chunk`, the same bytes on 1, 2 and 6 threads and in the page; the vertices neighbours share are the same bits (`vertex_coordinate`); `Terrain` is its first layer, with the portable sine; the file form `RecipeSpec` (JSON, schema) in `cav-sim`; the source check `banned_calls` refuses a platform transcendental in a generator | `cav-core/src/recipe.rs` (`Recipe`, `Layer`, `Expr`, `Generator`, `banned_calls`, `reference_digest`), `cav-core/src/voxel/world.rs` (`Terrain`, `height_field_cover`), `cav-sim/src/world/recipe.rs` (`RecipeSpec`) | [a world recipe](extending/a-world-recipe.md) |
| The world's base (S5, TASK-S5-13): `world.base: Patch | Plane | Sphere`; a plane is S1's slab and a planet its layers as one point mass, read in closed form beside the departures (`TowerRead::base`, `departures`), the planet's gradiometer differenced node by node (`Planet::gradiometer_difference`, `Differenced`, `TowerRead::gradiometer`); a chunk's read matter is its pieces' leaves and their overlap with the base at minus its density, merged cell by cell into signed leaves (`World::read_leaves`, `base::merge`); towers on or above the surface, pieces of a planet above its top layer; drawn as the ground (plane) or a curved grid (planet) | `cav-sim/src/world/base.rs` (`BaseSpec`, `Base`, `Overlap`, `merge`, `Planet`); the drawing in `cav-render/src/scene.rs` (`planet_grid`) | [a world piece](extending/a-world-piece.md) |
| The rings tier (S5, TASK-S5-14): `world.read.walk: Rings` accepts by distance alone at radii measured from the ledger walk (`measured`, the stored `RINGS` for 1e-2, 1e-4, 1e-6 rad, a read taking the row of the largest tolerance at most its own), its ledger reported as the ledger walk's; `cut_error` (a cut against the leaf-exact read of what it accepts); `cav bench lod-radii --scene <s>` | `cav-sim/src/world/rings.rs`; the bench in `cav/src/bench.rs` | — |
| The local expansion (S5): a tower's accepted nodes split near (read directly) and far (a Chebyshev series in height on the tower's span, degree doubled from 16 to `MAX_LOCAL_DEGREE`, audited at the points between its samples within `LOCAL_SHARE` of the tolerance, the audit in the estimate); made once per world read; the engine's cache of contributions keeps what it made (keeping the series across reads is `plan/IDEAS.md`'s) | `cav-sim/src/world/local.rs` (`Local`, `Series`, `LocalAudit`) | — |
| What the views draw of the world's read (S5): the octree's nodes and each tower's cut with each accepted node's bound (`ReadView`, `TowerCut`, carried by the world's `Contribution::view` and the page's wire, kept by the forward store: `Forward::world_view`); the world overlays (`overlay octree\|level\|tower\|ledger`: `WorldOverlay`, `LodFrame`, `lod_frame`, at most `MAX_OVERLAY_NODES`, whole levels dropped finest first); LOD views and the towers' common refinement (`lod-view camera\|tower N\|towers …`: `LodView`, `union`, `union_inner`, `MAX_DRAW_LIST`; drawn by `WorldGpu::prepare_list`, streamed by `Streaming::refresh_with`) | `cav-sim/src/world/lod_view.rs`; each pane's frame made in `cav-engine/src/lod.rs` and handed to the renderer as `SceneView::lod` (`cav-sim/src/view.rs`); drawn by `cav_render::scene::with_lod`; its legend `cav_plot::voxels::lod_legend`, which keys the level tint (`cav_render::world::BANDS`, the levels the pane drew: `PaneSurface::world_levels`) and the outlines and shows the frame's notes | — |
| The clipmap (which bricks a camera draws at which level), the seams' cross-fade (`seams dither\|off`: `seam_band`, `seam_alpha`, measured across with a step up and down, `Level::blends`, `reaches_band`; the dither in `world_render.wgsl`'s `fs_brick`), the handover between levels (`stand_ins`: what was drawn stays until what replaces it is ready, only the finest held brick over each region, S25) and what a renderer is handed of the world (`WorldFrame`, with the streaming's queue as `waiting`) | `cav-sim/src/world/clipmap.rs` | — |
| Streaming the world around the cameras and towers; the region-file cache and off-frame region saving (S25, TASK-S25-14): `WorldSave` holds an edited world's chunks by region (`MAX_WORLD_SAVE_BYTES`) with per-region dirty tracking (`edit_chunk`, `edit_cells`, `update_from_spec`), `RegionSaver` (`cav-world-save`) and `Cache` (`cav-cache-save`, `Engine::flush_world_cache`) coalesce updates by region under `MAX_SAVE_QUEUE_BYTES` (64 MiB), deflate slots off the frame, write `.cavr` and `manifest.cavr` atomically via `.partial` + `sync_all` + `rename`, and skip any region whose canonical `region_hash` matches what is on disk; what stands in kept while what it stands in for waits (S25); natively the chunks and bricks made on threads of their own, the frame only handing out and taking in (`set_background`, S25) | `cav-engine/src/world.rs`, `world/save.rs`, `world/cache_native.rs` (a seam: `cache_web.rs` keeps none), `world/maker_native.rs` (a seam: `maker_web.rs` makes none) | — |
| Drawing the world: bitwise binary greedy meshes (`greedy_mesh`, `greedy_mesh_into`, `greedy_mesh_chunk_into`: `u64` occupancy face culling, SWAR byte-lane packing, 5-step `transpose32` and `trailing_zeros`/`trailing_ones` slice merging on reusable thread-local `MesherScratch` with zero warm heap allocations, bit-identical to `greedy_mesh_by_cells`: TASK-S25-46) and GPU culling near, ray-marched bricks far; the kernels' CPU twins; GPU copies of what the streaming let go kept, retired, as stand-ins; a resident brick never drawn here uploaded to stand in, and every stand-in drawn whole, not dithered by the seams' band (no holes while moving, S25: held by `gpu_no_holes_while_flying_*` in `cav/tests/gpu_holes.rs`, a depth-hole detector over scripted flights); natively in a window the chunk meshes made on threads of their own (`set_background`, S25); every chunk's quads in one buffer, 8 bytes a quad (`pack_quads`, `QuadArena`), pulled by `vs_quad` in one draw, a culled chunk's corners collapsed; the frame's buffers and bind groups made once (`Persistent`), the per-chunk draw kept only as the test's reference (`per_chunk_draw`, S25); each brick slot's six neighbours' slots in a table (binding 7, `around`), so a march that meets a face its neighbour buries follows the ray back through the neighbours, at most `MAX_BURIED_STEPS` cells (no lines at the bricks' edges, S25); what is ready drawn first, each run writing its stand-in region in the stencil (`clipmap::stand_in_groups`; the pane's depth with a stencil: `renderer::depth_format`), the stand-ins after it only where the stencil is not their own region, so a stand-in never draws over a finer item of its region that is ready and is drawn in front of any other (S25: `gpu_no_stand_in_over_what_is_ready`); the seams' band drawn in a pass of its own after everything ready, only where the stencil says something ready drew (`brick_band`, `READY_STENCIL`; S25: `gpu_the_band_is_drawn_only_over_what_is_drawn`) | `cav-render/src/world.rs`, `world_*.wgsl`, `world/mesher_native.rs` (a seam: `mesher_web.rs` meshes none) | — |
| A bound on memory | `cav-memtest/tests/` | — |
| Profiling instrumentation and its catalogue (S25, TASK-S25-35, -36): spans (`span!`), deterministic and state counters (`count!`), gauges (`gauge!`), run-level tags (`tag!`), cross-thread parentage (`context`, `adopt` across `pool`, `forward`, `maker_native` and `mesher_native`), per-thread 32-byte buffers, the 512-frame ring, 1,900-bucket (~1 % log width) percentile histograms, per-script `work`/`state` counter classification (`scripts::COUNTER_RULES` across `read`, `bake`, `flythrough --drain`, `flythrough` and `exec`), structural verifiers (`check`: ≥ 90 % named-span attribution on `frame` and `read.tower`, per-thread LIFO clock and nesting, ≥ 20 µs `L0`/`L1` and ≥ 5 µs `L2` grain rule), zero-dependency `cube_difference_counted` (`KernelCounts` in `cav-core` emitted at `cav-sim`'s leaf block boundary, never a span in the inner kernel loop), `Streaming` counters routed into `cav-prof`, `cav bench flythrough --drain`, the compile-time `prof` feature and run-time `PROF_STATE`, the `prof-poison` test hook, and the canonical catalogue held bidirectionally to every workspace call site (`PR-P4`) | `cav-prof/src/{lib,histogram,ring,overhead,scripts,check}.rs`, `cav-core/src/voxel/kernel.rs` (`KernelCounts`), `cav/src/prof_tests.rs`, `docs/profile/spans.md` | — |
| Something that differs in a browser page (threads, files, the device, waiting) | one module per seam, listed under "The web build and its platform seams" | [the web build](extending/the-web-build.md) |
| The web page itself, its build and its deployment | `crates/cav-app/web/` (`index.html`, `start.js`, `worker.js`), `cav-app/src/platform/web.rs`, `xtask/src/web.rs`, `.github/workflows/pages.yml` | [the web build](extending/the-web-build.md) |
| The page's worker lane: which Web Worker holds which job, when a failed one is started again, when the page runs a job itself (never one a worker failed on) | `cav-app/src/lane.rs` (a state machine with native tests; `platform/web.rs` turns its actions into `Worker` calls) | — |
| A slice's pictures, session and timings (`cargo xtask demo S20` writes `docs/slices/S20/`: release builds, no window, each run within a wall-clock limit); the workspace's budgets of `docs/slices/S20.md` §6 (`cav-app --measure`) | `xtask/src/demo.rs` (a function a slice: `s20`); `measure` in `cav-app/src/window/native.rs` | — |
| Leftover processes: an agent's `cargo xtask` records itself (id, start, heartbeat) under `target/strays/`; `strays --stop` stops only what such a run started | `xtask/src/strays.rs`, `scripts/strays.ps1`, `scripts/strays.test.ps1` | — |

## Rules that hold everywhere

- **One error budget, in radians.** Every read reports how far its last two rules disagreed; a
  signal carries the largest, per tower; a read that did not settle says so and is never shown as
  "within".
- **Everything sized by a spec, a view or a command has a bound**, counted before anything is
  reserved, and a test with the counting allocator (`docs/slices/S2.md` §3.1). A new allocation
  or loop whose size comes from such a value gets a row in that table and a test.
- **Determinism.** Bundles and figures are byte-identical from the same commands with the same
  binary on the same platform. What keeps it so: no sum across threads; no iteration of a
  `HashMap` into a number or a file; random numbers keyed by `(seed, stream, tower, shot)`, never
  drawn from a stream; no wall-clock time in any file; nothing asked of the machine when a file
  is written. The revision and the dirty flag a manifest and a figure's `.json` carry are the
  build's: `cav-engine`'s build script asks git once, when the engine is compiled, and they are
  compiled in (`unknown` when built outside a repository). So the same binary writes the same
  bytes whatever has happened to the source tree since and wherever it is run. `dirty` is about
  the engine's sources (`cav-core`, `cav-sim`, `cav-engine`, the built-in scenes, the
  workspace's manifest, lock file and toolchain); the cost is that the engine and what depends
  on it are compiled again after every commit (`docs/slices/S2.md` §7.12).
- **A test that guards a property has a control arm** that fails when the property is broken; a
  tolerance is written before it is measured and is never moved to pass (`CONTRIBUTING.md`).
