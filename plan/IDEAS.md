# Ideas backlog

## From TASK-S29-06 (events on readings, towers and the record)
- **An asynchronous resolver.** A scene with a `Reading` rule is resolved by reading shots (up to each firing, a block at a time) on the thread that applies a command. The engine skips it when a command changes nothing in the scene (`Rules::input`), but an edit of such a scene still reads the shots up to its firings again. A worker that resolves off the command thread, with the last resolution kept (marked stale) until the new one arrives, as the forward stage does for sources, would keep a long scene's editing smooth. A resolution that reuses the shots before the edit's first changed instant (the read of a shot before it is the same bits) would make it incremental.
- A `Schedule` action that changes a tower's **cycle** (its instrument's, not the schedule's): needs a clock whose cycle changes at an instant, and the flight (2T) of the tower is the instrument's; today a piece cannot.
- `Reading` conditions on the **noise** or **ambient** channel alone, and on a reading *between* a tower and its pair (a difference of two towers): one more `ReadingChannel` each; the check is the same.
- A `Record` action that also drops the unrecorded shots from a dataset's windows (S11's `cav-data` reads `recorded.npy` today only if a consumer asks).
- A launch-ordered check of **jitter that crosses a piece's end** (a grid-jittered shot of one piece late past the next piece's first launch): `PiecedClock` assumes launches rise from piece to piece, which any jitter under a cycle keeps.
## From TASK-S21-10 (the light volume on the GPU)
- Shadows in the fill, once S21-03's occupancy volume is merged: the shader's cut already splits the way the reference does, the rays go through the coarse occupancy.
- The seam step near a lamp (4.3 % at 1.8 m from the path): a wider ramp or a smaller first-level cell next to emitters.
- Positions relative to the clipmap box rather than the grid origin, to hold 2^-10 beyond a few kilometres.
- A cell-granular budget (bytes of fill a frame) shown in the profiler, once S21-11 puts the volume in the app.
- **Portable trig for body attitude** (TASK-S6-26): `Attitude::tilt_matrix`, `tilt_quat` and the lean law use the platform's `sin`, `cos` and `atan`, and `Lane::grade` uses `atan2` and `hypot`; move them to `cav_core::trig` with TASK-S29-04 ("every pose through it") so a vehicle's attitude is the same digest natively and in wasm.
## From TASK-S6-02 (walkers)
- **A walker's voxels in the voxel view**: the viewport draws a walker as a box a bone; `voxel_view` (colouring by leaf field, the sections, the tree overlay) has no walker, so a walker's leaves cannot be coloured, cut or counted. `RigSpec::trees` is where to start, with each bone's tree placed by its pose, one `BodyCubes` a bone.
- **Gait from a speed** (S6-20's camera body): `step_frequency` and `stride` tied to the path's speed by the human relation (step length ≈ 0.41 × height × cadence-dependent), the feet planted by TASK-S25-13's ray query; today `Gait::speed` only reports `stride × step_frequency`.
- **The gait in the schedule's predicted window**: `RigSpec::frequency` is the walker's fastest swing, but the predicted spectral window and the periodogram's comb do not read it yet (a body's `Orientation::frequency` is not read there either).
- **Bones that share one tree**: the two arms and the two legs of the starter are separate trees of equal bytes; a mirrored instance of one tree would halve the voxelising and the memory (the read still sums every leaf).
- **A swing about the bone's own axis, in the bone's frame**: swing axes are in the body's frame at rest, which is simplest to write for a figure facing +x; a rotated rest pose would want axes in each bone's own frame.
- **`overlay.cache` coloured by residency.** The row shows the kept octree's nodes by level
  (`WorldOverlay::Octree`). Resident, missing and queued chunks coloured differently needs the
  streaming's resident set handed to the overlay's boxes (`cav-sim::world::lod_view` has no
  residency; `cav-engine::world::Streaming` does).
- **A light counters read in `cav-prof`.** `debug dump` and `profile_counters` call
  `cav_prof::snapshot()`, which also clones the span records and the frame ring; a
  `counters_snapshot()` that returns only counters and gauges would make a query between frames
  cost next to nothing.
- **Menu entries for the views.** The debug views are actions in `actions.ron` with the panel of
  TASK-S25-42 (a View > Debug submenu, each a `debug show <id> on|off` line).
- **A `gpu_stats` argument on `profile_start`** with TASK-S25-38's pipeline statistics.
- **`profile_diff` through `cav profile compare`'s rule** once TASK-S25-40 lands: today a diff is
  one run each, exact for work counters and with no interval for times.
## From TASK-S7-09 (the spec and the surfaces)
- **Friction and restitution for the library's materials**: `scenes/materials.ron` names none, so every library material rubs as μ = 0.5, e = 0. Handbook numbers for steel, aluminium, wood, rubber, concrete and the rest (each with its `source`, as the density has) would make a stack of two materials behave like the real pair; the pair rule `√(μ_a μ_b)` is a model, and a table of measured pairs (steel on steel, wood on wood) would sit beside it.
- **A world material's friction in the world editor**: the world volume's cells carry their materials' numbers already, but the world's material list has no panel (it is `set world.materials[i].friction`).
- **`push` as a rule at the playhead**: when the rules of S6-14 and S29-06 land (`At` with an `Impulse` action), `dynamics::push` should write one rule, not the body. It would then show on the lane, be edited in place, and a seek back would not re-throw.
- **A Dynamics card that says what a tier costs**: the tier's frame, `h` and the ledger line of its read against the reference tier, beside the choice, once the solver and its ledger line exist.
- **The dynamics key by swept bounds**: the key holds the whole world spec until the broad phase can say which world matter a contact body's swept bounds touch (S7-02); a pile on the far side of a town need not re-run when a building is moved.
- **A collider drawn in the inspector**: the Contact card says the part (dynamic, kinematic, static collider); a thumbnail of the collision surface against the mass surface (they are within half a cell, S7 §2) would show what `Voxel` against `Analytic` means.
## From TASK-S25-41 (debug views and counters on every interface)
Improvements found while building that were not done in their slice. One line each: the idea, why it
would help, the slice it belongs to. The builder adds; the owner prunes.

## From S0
- **Tab walks scopes, with a focus ring and a breadcrumb** (the mock-up's keyboard model): the whole app usable without a pointer. S2, with the property editors.
- **Redraw only the pane whose view changed.** Panes are keyed on the engine's generation, so any command redraws all of them; a key per pane (its view, the scene, the selection) would make a four-pane orbit cost one pane. S3, when scenes get heavy.
- **Copy and paste in the console** (eframe's `clipboard` feature, which brings `arboard`), and copy of a value or a path from the properties. S2.
- **Tab completion and a command palette (Ctrl+K)** from `COMMANDS` and the schema's paths. S2.
- **Ubuntu Mono** in place of Hack, once the owner agrees to a font file and its licence in the repo.
- **A view cube, a north arrow and a scale bar** on the figure's header strip; the paper style's are S4.
- **Frame the selection (F)** and orbit about it. S1, when there is a body to select.
- **Tower tags on the figure with the live reading**, as the mock-up has. S1.
- **`cav app`** to start the window from the CLI, and `cav-app <scene.ron>`. S2.
- **Docking and saved layouts** (`egui_dock` or `egui_tiles`) with the three presets of M13 §9.2. When panels multiply.
- **MCP resources** (the scene spec, the library index, the last bundle) and structured tool output (`rmcp::Json`). S2.
- **Run the GPU tier on both backends** (`WGPU_BACKEND=dx12` as well as Vulkan) and compare pictures byte for byte. S5, with the kernels' parity tests.
- **A screenshot test in the real window**, started minimised with a virtual display or an offscreen surface, to close "nobody has looked at the window".
- **Per-tower lanes that can be dragged** to set an offset. S2 (M13-R14).
- **A draw-style legend generated from what is drawn** (tower colours, selection). S3, with colour by field.

## From S1
- **rustfft in place of the in-house FFT** once series reach millions of shots: measured 3 to 5 times faster on powers of two and 30 times on other lengths (`docs/slices/S1.md` §7.1). S11.
- **A float-float NUFFT periodogram on wgpu.** The research note measured single precision wrong by 4% of the peak at 1e5 shots; float-float phases would fix that. S5, only if the CPU path is too slow for the cadence designer.
- **A span on `Query::Signal`** and decimation for plots of very long series. S2.
- **The audit's estimate as a per-tower `error_estimate` in bundles** (REBUILD §3.3): the forward stage already has it per source. S2.
- **Adaptive panels instead of global halving** in the audited read: a close pass needs fine panels only near closest approach. S5.
- **An off-axis finite floor** (elliptic integrals or the prism kernel), so that the edge-term convergence is a scene and not a single tower on a disc's axis. S3.
- **`SignalReply` values as `Option<f64>`**, so that a half-space's infinite single-interferometer channels survive JSON. S2.
- **The source's own time resolution in the script-parity cases**: `fig2_10m` b, c, d sit at 82% to 92% of their tolerance; a convergence case like the 100 m one would say whose error that is.

## From the owner's brainstorm (22 Nov 2026), not yet in a slice
- **What is underground**: tunnels, caves, sewers, water mains with flow, tube trains; and the inverse problem, finding a void from the array. After S3 (voxel bodies) and S11 (baselines).
- **A building that lives**: lifts, tanks filling, air handling, occupancy by hour, a car park, a crowd leaving a stadium. S6 and S12.
- **Wind on things**: researched on 8 Dec 2026 in `docs/research/sway.md` and split into TASK-S6-30 to -36, S7-16 to -23, S14-14, S21-17, S25-65. Not taken now, kept here: turbines (a rotor is a spinning rig; blade-passing in the read), a thunderstorm (gusts as an S14 field; fronts), buildings swaying by S28's modal read (the tower-block case reads to ~50 m), a lawn or meadow as a density field with a correlated lean (matters only near the tower), snow load and ice on branches (mass that changes the frequency), leaf fall and fruit (mass leaving a piece), a tree breaking (S30), knots and self-contact for ropes, a voxel-FE tree (S28) as the dearer alternative to R2, GPU ABA for thousands of trees, Cosserat rods with twist in 3D beyond the planar test, a second-moment ledger for every merge, wire-rope data (effective modulus, minimum breaking load) as a table, a plucked string feeding the audio work, sails and kites (cloth with lift), a symplectic variational step for all joints.
- **The slow Earth**: seasons, sea level, a landslide, magma under a volcano. After S14.
- **Live feeds**: open flight, ship, train-timetable and road-traffic data driving the scene around a site. After S6 and S14's replay.
- **A simulated year** as the long test set for Gradar and the cadence studies. S11 and S14.
- **Nulls for show**: the space station, Jupiter, a passing asteroid read zero, convincingly; useful for outreach. S14's `distant_nulls`.
- **Phase change, humidity, combustion** in the thermal model. After S13.

## From S2
- **Tab walks scopes, tab completion and a command palette (Ctrl+K)** over `COMMANDS` and the schema's paths (`cav_sim::paths::ls` gives the children to complete). Carried from S0; not done in S2. S3.
- **Copy and paste in the console, copy a value or a path from an editor** (eframe's clipboard feature). Carried from S0. S3.
- **MCP resources** (the scene spec, the library index, the last bundle) and structured tool output. Carried from S0. S11, with datasets.
- **Docking and saved layouts.** Carried from S0; the panels are still fixed. When panels multiply (S3's legends and debug overlays).
- **Addressing list items by label** (`bodies[label=tank].mass`) so that an agent's paths survive a removal; today indices are positions and the tools say so. S3.
- **`reset <path>`** to a field's default, and a mark on a field edited since the last run (M13 §9.4). S3.
- **`cav verify <bundle>`**: regenerate a bundle from its manifest's scene and compare bytes; `cli_run_writes_a_bundle_twice_the_same` does it by hand. S11 (M16-R5).
- **A cryptographic hash in the manifest** for each array (the digest of state is FNV-1a, fine for a test, not for a dataset). S11.
- **Per-tower instruments and per-tower jitter** (M15-R2): every tower shares one instrument and one schedule; only the offset is its own. S15.
- **The expected window for combined features** (jitter with gaps, loss with alternation): each is predicted as if alone and the realisation drawn beside it; the note's composition rule (loss multiplies the lines by 1 − p and adds a floor) could be shown. S11, with the sampling studies.
- **The periodic-source table** of the research note (§4.3): one simulated period of an oscillator serves any cadence without the forward model. Not built: the read in parallel made a 10,000-shot series 0.6 s. S11, if the cadence studies need millions of shots.
- **A pure-Rust `libm` for the forward model**, so that bundles are identical across Windows, Linux and macOS (the note, §5.8): a decision for the owner; it would change every golden once.
- **Vector export of the 3-D view**: a figure of a scene pane is a PNG, or an SVG/PDF holding that picture. S4's paper style.
- **A scene's memory at 1000 bodies × 1000 towers × long labels**: a `set` takes tens of milliseconds there (each edit is a trip of the whole spec through JSON); splice the smallest enclosing item instead (the note, §3.2). When a real scene is that large.
- **Figures of the comparison** (`compare aice`): a figure draws the scene's own instrument only; the panes draw both. A `compared` word on the `figure` line, and both on one page. S4.
- **Kerning in a figure's text**: outlines are placed by each glyph's own advance, so a PNG (egui's shaping) and the SVG/PDF of one figure can differ by a fraction of a point in a label's width. Read the fonts' `kern`/GPOS pairs, or lay figures' PNG text out from the same outlines. When a figure's labels are tight.
- **The Python helper's flight diagram** draws each shot as a bar: the arms' arcs are the forward model's. Export the arcs as data, or wait for the Python bindings. S11.
- **pytest for `python/`**: the tests are plain asserts with a runner of their own, because pytest is not installed on the build PC; they run under pytest unchanged. Install it when the Python side grows (S11).
- **One figure, several formats**: `fig.svg`, `fig.pdf` and `fig.png` share `fig.csv` and `fig.json`, and the `.json` names the format written last. A `formats` list in one command would say all three.
- **Say when the arms do not fit the tower.** `Instrument::reach()` is the height the highest arm gets to; `validate` checks only that Δr is less than the tower. A warning in the properties panel (not a refusal: AICE's own preset reaches 108.9 m in its 100 m) would have caught the 10 m tower. S3, with mixed towers.
- **`preset aice <n>`** on the console: today a larger kick number is `set array.instrument.kicks <n>` then `launch symmetric`, or `presets::aice_with_kicks` from code. S3.
- **`Arm::rise` at exactly 2T** returns 0 for an arm that landed before the kick and is still in the air at 2T (seen with a launch of 0.5 m/s and n = 3000: it is 11.8 m up). No preset does that and no Gauss node sits at 2T, but Simpson's and the trapezoid's last node does. Found while testing `Arm::apex`; left alone because it would change a number. S3.
- **The whole instrument on screen at 900 px**: with the kick number the properties panel's instrument block is one row longer than a 1440 × 900 window shows without scrolling (`launch_floor` and `sign` are below the fold). Collapse the schedule block by default, or two columns. S3.

- ~~The Python redraw's palette (`python/cavendish_figures/style.py` and its style sheet) is a copy of `PAPER_SERIES`; nothing holds the two together but the redraw taking colours from the record. A test that reads the Rust constant would (S2 review 28).~~ *Done in S3:* a Python test reads the Rust constants (`python/tests/test_figures.py`).

## From S3 (voxel bodies)
- **The scalar trick as the engine's fast path for Motion::Modes**: one `V(α)` per flight node and tower (Chebyshev in α), then every shot is a polynomial evaluation instead of every leaf again. The oracle's table method is that, test-side; the engine reads George's scaffold leaf by leaf, minutes for 22 Hz modes. With S5's modal synthesis (VALIDATION §4).
- **Voxelise on a worker**: the engine makes a body's tree on the thread that applies the command (milliseconds for the dev scenes, up to the voxeliser's work cap for any scene). The forward workers already build their own; the view's could arrive stale-not-blocked like the signal.
- **Draw only exposed faces** of voxel bodies (greedy faces per tree): today every drawn leaf is twelve triangles, capped at 20,000 cubes a view. S4's meshing.
- **Cache the per-leaf phase field** by body position and tower: colour phase reads every leaf again at every seek. Static bodies could keep it.
- **Turning bodies**: a body's tree is in the world's axes; an orientation (a quaternion in the spec) is S6/S7's, with the rigid socket of `reference/design/voxel.md` §7.
- **Mesh import beyond OBJ and STL** (glTF, PLY), and meshes held in the scene file rather than a path relative to where the program runs.
- **A crossing warning for voxel bodies**: a body made of voxels that passes through the atoms' path is finite (cube kernel) but not said; points and spheres are.
- **Quickhull for polyhedra**: the hull is found by trying every triple (cap 100 vertices).
- **`quick` under 10 s again**: its tests take 99 s of CPU on 12 cores, spread flat. Options: share one built scene or tree per test binary (many tests voxelise or load the same few scenes); move the counting-allocator tests' largest cases to the oracle tier and keep a small case in `quick`; a nextest profile that starts the slowest binaries first. S3.
- **Sections in the vector figure and a dragged plane**: `cav-plot`'s vector view draws a section's cubes but not its cells; the app moves the plane with a slider, not by dragging it in the pane. An oblique plane (any normal) needs the cells as polygons. From TASK-S3-20.
- **Leaf cubes in a section clipped exactly at the plane in perspective**: today a cut-away clips whole blocks to the plane; the tree overlay's boxes are clipped the same way, so a node's outline shows where the plane cut it, not where its block ends. From TASK-S3-20.
- **The shell in the oracle's convergence table** (`oracle/tests/bodies.rs` `solids()`): added to `cav-core`'s voxel tests only, so the oracle tier's numbers did not move under the S3 review. From TASK-S3-20.
- **Lint the oracle crate in `quick`** only when its files changed (a clippy fault reached main in #102). S3.
- **The validation report's margin for a band**: a case whose measured value must sit inside a band (`voxel.cube_to_point_order`) shows 99% where it is where it should be; report the distance to the nearer edge instead. S3.
- **The demo's missing pictures**: a sphere, cylinder and mesh beside the solids; the scaffold's periodogram over a long run read once and kept; the cylinder sweep as a `paper-column` figure. S3.

- **A mesh's file relative to its scene file** (S3's review, minor 13): today a `Mesh` body's
  `file` is resolved against the working directory. Resolving it against the scene file's
  directory needs the loaded scene to remember where it came from (a field the spec does not
  serialise), kept through save, `cav run`, replay and MCP.

- **The oracle under five minutes** (S3's second review): the two scaffold series cases are 256 s of
  the tier's 434 s, all in 6.0e9 leaf evaluations a case. Ways down, each a change to what the case
  measures: a far-field cut of the members' trees with its error audited against the case's 1e-3
  allowance, or fewer Chebyshev points in α with case (b) re-measured; or a slow oracle sub-tier.

## From S17 (in the browser)
- **A resumable contribution** on the web (not needed now the jobs run in Web Workers; kept for a page without workers): `read::contribution` cut at its 64-shot pieces with the tree kept between calls, so that one source never holds a frame (the voxel sphere's is about 5 s in Chrome on the build PC, one frame). Needs the spec and tree owned by the job, not borrowed. Next web task.
- **The engine in a Web Worker**: done for the forward stage's jobs (S17's review fixes, `forward/wire.rs`).
- **Cancelling a worker's job** on the web: a job for a scene that has since changed runs to its end. Terminating and restarting the worker when the epoch moves past its job (the module is compiled once, so a restart is an instantiation) would free it for the current scene during a drag of a voxel body.
- **The page's first frame after start-up** is 150–190 ms in every scene (room included): egui's first layout and WebGPU's pipelines. Warm them before the loading message goes, or spread them over frames.
- **The voxel view's trees on the page's thread**: an edit of a voxel body's mass rebuilds its tree on the page (30–40 ms for the dev scenes); a larger body would want it in the worker too.
- **wasm SIMD** (`-C target-feature=+simd128`, every WebGPU browser has it) for the cube kernel, measured against the scalar build.
- **Open and save files in the page**: a scene by `<input type=file>` or a drop on the canvas (`SceneSpec::from_ron`, the engine's inline load), a bundle as a `.zip` download.
- **`?scene=` and a "copy link" button** that writes the current view as `#exec=`, so a link shows exactly what was on screen.
- **PNG figures on the web** by an asynchronous read-back (`map_async` and a later frame), then the PNG written as a download.
- **A smoke test in the Pages workflow**: headless Chrome on the runner (with SwiftShader's WebGPU) loading the built page and failing on a console panic before deploying.
- **The paper drawing's materials**: in plan the road is the ground's height and is not drawn; outlines where the top cell's material changes (from a chunk's palette at the finer levels) would draw it, and each material could take its own hatch in a section (the usual concrete, brick and earth patterns).
- **A section's vertical exaggeration** (stated in the title block, `section y 64 exaggerated 10`): a kilometre of ground 25 m deep is a strip a few millimetres high at any honest scale.
- **A paper drawing cropped to a box** (`figure paper plan within <x0,y0,x1,y1>`), so a part of a big world is drawn at a scale that shows its buildings, and a section's cut line drawn on the plan.

## From S4 (big scenes)
- **Hierarchical-Z occlusion** for the near field (a depth pyramid from the last frame, a second cull pass): only frustum culling is on the GPU now.
- **Early depth for the ray-marched bricks**: the march writes `frag_depth`, which turns off early depth rejection, so the far field costs every brick's box in pixels (the flythrough's 99th percentile was 42–59 ms with the far field cut, and is 59–64 ms since the budget counts only visible bricks, S4's review I6; the draw's time correlates only 0.13–0.17 with the marched pixels the budget estimates, so the first measurement to make is the draw with the bricks off). Draw bricks near to far into a depth pre-pass of their boxes, or march in one full-screen pass over a brick table, or use conservative depth where the platform has it.
- **Streaming on worker threads that outlive a poll** natively (now: scoped threads within each step's 6 ms), and the world's chunks in the page's Web Workers.
- **The read through the chunk pyramid**: a coarse-to-fine walk over level-k bricks with mass moments (S5's bounded walk), so a whole 10¹⁰-cell world is read within its error budget, not a radius around each tower.
- **A tighter moment bound**: after TASK-S4-12 (each order's `Σ m s^l`, the fourth exact, the factor `l+1`) the bound on the octupole's remainder is 44–457 times the error. The hexadecapole in the expansion (fourth central moments, 15 numbers a chunk), with the bound from l = 5, would bring it within ten near and let the octupole left out break it at q = 0.1, R7's first control (`docs/slices/S4.md` §7.6); the arms' line rather than its nearest point would gain a little more.
- **DAG compression of static chunks** (the note §4.1) for the region files and the far field, measured against streaming bandwidth.
- **Smooth-surface draw style** for terrain (dual contouring of the chunk cells), visual only.

## From S4's review (minors left, `docs/slices/S4-review.md`)
- **A legend for `overlay bands`** (minor 11): `world-lod.png` has two flat colours and no key; the bands' legend should be made from what is drawn (level, cell size, metres from the camera), as the voxel view's is, in the pane's corner.
- **The world box beside its voxel body in one picture, and the far field in the near picture** (minor 12): the demo's `world-box.png` shows the world box alone, `world-near.png` no far rings; a scene with both (a voxel body beside the box) and a higher view of `town` would show what §4 promised.
- **Meshes freed when a chunk leaves level 0** (minor 14): a chunk that stays resident (a tower's, say) keeps its mesh on the GPU after the camera moves away; free meshes not drawn for some frames, under a cap on held but undrawn vertices.
- **The entry face with the eye inside a brick** (minor 15): the march starts at the eye, but its first cell's face comes from the negative `tmin`; shade the first cell by the ray's dominant axis instead (visual only, one cell).
- **`WorldGpu` per pane** (minor 16): one is shared by every pane, so its notes, `incomplete` and `marched` describe the last pane prepared, and two panes of different cameras evict each other's meshes. A copy per pane (sharing the brick store) would make the badges per pane.
- **Concurrent writers of one region file**: two processes caching the same region at once are not coordinated (a record a reader cannot decode is passed over); a lock file or one writer per cache folder would make it safe.
- **The seam at the tower bases** (S4's second review, minor 14): in `world-east-ortho.png` dark notches stand where the conservative coarse bricks rise above the fine meshes; bricks made from the finer chunks where they are resident (not from `cover`) would close it.
- **Prefetch along the camera's motion** (TASK-S4-27 left it): queue what the clipmap will want a second ahead, after what it wants now. Measure first: the queue is nearest first and stand-ins hide what is late; prefetch is thrown away when the camera turns.
- **The stress-1e10 flythrough's 99th percentile after TASK-S4-27**, with the far field off and on (the town trace's tail was the meshing, now 4–5 ms): on a machine where stress-1e10 may run.
- **Re-meshing on a neighbour's arrival only when the frame has time**: since TASK-S4-27 a chunk meshed in a later batch is meshed again more often (6 250 → 6 700 meshes over the town loop); an arrival only buries faces (the picture is the same), so it could wait for a frame with time over.
- **Coarse bricks that overreach** (measured in TASK-S4-26): a brick's cell is filled when a piece overlaps it at all (`fill` at side 1), a chunk's when its centre is inside, so a coarse brick can hold a slab one coarse cell thick where the chunks below it hold nothing. In `town` the level-1 brick (−9, 5, 0) holds 288 cells (one 20 cm layer beyond building 8's face at y = 32 m) over eight empty chunks; flying the test's loop, 14 drawn items go this way, rightly, when the finer level takes over. Sampling the brick's leaf cells at their centres (as the chunks are) would make the levels agree; it changes the far field's look and its tower-base seam (the line above), so measure both.
- **The cache's short files** (S4's second review, minor 9): a crash between `create_new` and the header leaves a short region file that every later session passes over; write the header to a temporary file and link it into place, or replace a short file over a minute old, and say "delete it to cache again". `load` re-opens passed-over regions, and the old `<hash>/` folders are orphaned.
- **The bytes cap's batch** (S4's second review, minor 10): a batch is made before `fits` is checked (about 400 KB a thread), the memtest's fixed 2 MiB margin does not scale with threads, and once full each refresh remakes one batch to throw it away; the cap keeps what came first, not what is nearest.
- **The axis rays' GPU arm** (S4's second review, minor 7): it checks only that the CPU and GPU agree; assert that each axis ray meets its row's first occupied cell, as the CPU test does.
- **The page's pictures after the review** (S4's second review, minor 12): `web-town.png` and `web-world-box.png` predate the badges and the world row; retake them with `cargo xtask demo S4` (its own server) when a local server is allowed.
- **A chunk meshed against a neighbour that is not drawn** (S4's third review, minor 6): at a mesh cap, a chunk re-meshed because a neighbour arrived buries its face toward that neighbour even when the neighbour itself did not fit and is not drawn, so the chunk is see-through on that side. Mesh against the chunks that are drawn, or keep the old mesh while the burying neighbour is undrawn.

## From S18
- **The read near a tower's atom path is slow**: a voxel body moved onto a tower's axis (a sphere dragged 2 m east of the default place lands on tower 2) made one reading take over two minutes in a debug build. Say so in the badge while it refines, and let S5's bounded walk cap it. S5.
- **Camera bookmarks in the scene** (`views`, `view save|goto`, `,` and `.`): every full `SceneSpec` builder gains a field. S19 (TASK-S19-05).
- **The Move tool's square moves in the view's plane without snapping**; snap it to the step in the plane. S19.
- **A Pass motion moves only its start** under the gizmo (the anchor); moving both ends needs a grouped edit. S19 (TASK-S19-07).
- **Reorder in lists and in the scene tree** (Ctrl+↑/↓) as one grouped edit. S19 (TASK-S19-07).
- **The palette learns**: recently used results first, and the ranking weights measured on what people type. S19.
- **Browser keys**: Ctrl+N, Ctrl+K, Ctrl+S, Ctrl+D, Ctrl+1–3 and F3 are the browser's own on the web; the page must `preventDefault` those it can and the sheet show the others' alternatives. The web check of S19.
- **A user keymap file** merged over `ui/actions.ron`'s keys, refused with the line and the reason when it clashes. S19.
- **The context menu in the view** (right-click a body): the tree's, for the body under the pointer. Since S18's review the right button flies (held) and the middle button pans, so the menu would be a right *click* without a drag. S19.

## From S18's first review (left, with why)

- **Home after an undo drops the redo stack** (review minor 2). It follows the owner's rule that Home is an undoable step (`docs/slices/S18.md` §7.3.6): undo a delete, press Home to look, and the delete cannot be redone. A separate one-level camera undo (the view's own, not the scene's) would keep both. For the owner's second look; not changed.
- **Browser-reserved keys on the sheet** (minor 14): the page cannot take Ctrl+N, Ctrl+1–3, Ctrl+Shift+P; the `?` sheet could mark them "not in the page" until S19's web check gives them alternatives. With the browser-keys item above, S19.
- **The history's console lines** are made only for the hovered row since the review (minor 8); `Engine::steps` still writes every inserted value whole for the console's `history`. If a scene of large meshes makes that slow, cache each step's line by its place in the history. Measure first.
- **A wizard scene undone** keeps the `*` of the scene it replaced until the next save or load (`Shell::untitled` is the window's, not the history's). Harmless; tie it to the history step if it confuses anyone.
- **Keyboard for the right-click menu** (Shift+F10, the Menu key): `context` opens the selection's row menu from the console; a key for it, with the menu walkable by the arrows, belongs with S19's keymap work.
- **The inspector's name column** is 92 points: "Half sequence T" fits, longer titles are cut with the full name on hover. A panel wider than its default could give the names the extra room. S19, with docking.

## From S18's third review (left, with why)

- **The wizard's tiles share icons** (minor 8): Cube and Box one, the four polyhedra a triangle,
  Oscillating mass, Pendulum and Walker one. Each starter could draw its own small picture from
  its shape (a projected outline, as the Place ghost does). Not done: a picture a tile is polish
  the wizard does not need to be used.

## From S19 (left, with why)

- **Progressive refinement** (preview while a drag goes on, the chosen tier on idle): the detail
  tiers' main use. With the tiers (TASK-S19-06), in S22.
- **Mixed cells hold mass, not moments**: a cell two materials share keeps the sum of their masses
  at its centre (`VoxTree::mixed`); S5's exact piece moments (TASK-S5-09) fill the same table with
  centroids and second moments. The table is where that revision goes.
- **The Paint tool's stroke as one undo** needs a `Set` inside an item just inserted to continue
  the `Insert`'s step (the engine's run keeps an item path as it keeps a field's). Designed in the
  S19 brief (§2), not built: TASK-S19-20.
- **Lead and steel look alike** in the material library's colours (two greys); a palette chosen
  for telling materials apart (and colour-blind-safe) would read better than "looks like the metal".
  (Done after S19's review: every two at least 15 apart in L*a*b*; colour-blind safety below.)
- **The label column follows the inspector's first width**, not the width it is dragged to (egui
  widens a panel to its content, and a column that followed it pushed it wider every frame): with
  docking (S22), take the dock area's own width, which egui_dock does not grow to content. (Since
  S19's review the panel no longer grows to its content, so the column could follow it now.)
- **A material's elastic and thermal numbers are read by nothing yet**: rigid dynamics (S7) and
  heat (S13) will; until then the inspector could fold them under "Advanced".
- **The Probe reads the world** (after S19's review it names it as not counted): S5's world
  octree gives its field at a point cheaply (moments far, leaves near), and its finest cell.
- **A body's identity apart from its label** (S19's review, minor 7): the eye and the lock follow a
  rename and a new scene clears them, but they are still keyed by name; an engine-assigned id kept
  through inserts, removals and reorders would let a lock survive a delete-and-undo too.
- **Colour-blind-safe library colours**: every two are now at least 15 apart in CIE76 L*a*b*;
  CIEDE2000 and a deuteranopia simulation would hold them to what more people see.
- **A large mesh in a saved scene**: today a later session needs the file read or dropped again;
  a scene folder with an `assets/` beside the RON (the bytes by hash) would make it whole.
- **The probe makes a left-out tree on every click** (S19's second review, minor 15): a body the
  view's byte budget left out is voxelised on the frame's thread each time `Engine::probe` is
  asked, with no byte limit. Keep the tree made for the scene (the engine's cache, a second
  budget), or name the body as not counted past a size.
- **A page's worker keeps each mesh file's bytes** (minor 16): `assets::hold` keeps the bytes for
  sending, but only the page ever sends; a worker needs the parsed mesh alone (up to 256 MiB a
  worker saved in wasm32). A `hold` that drops the bytes, used by `wire::serve`.
- **Locks across the undo of a load** (minor 17): locks are cleared when the engine's count of
  loads changes, and undoing a load brings the old scene back without changing it, so a lock set
  in the new scene passes to the old one's body of the same name. Count the undo of a load too,
  or key locks by the engine-assigned id above.
- **`cav_sim::assets` belongs to the engine** (the second review's note on crate boundaries): it is
  process-wide state in a crate whose rule is to hold none. When S5 or S20 next touches it, move
  the store to `cav-engine` and pass a lookup into `ShapeKind::solid`.
- **A fast arm in `quick` for each slow test** (TASK-S19-26): the 45 tests named `slow_` run only
  with the oracle tier. Where one guards a property a small scene would also show (the probe's
  field on a coarse ball, the wire's world job on one chunk), a cheap twin in `quick` would catch
  a break at the commit and not at the slice's end.

## From S20 (the workspace)

- **Closing a viewport into several neighbours** (TASK-S20-03): `Mosaic::close` lets one
  neighbour that shares a whole edge grow into the closed place, and refuses when none does (`A`
  in `AAB;CDB`, whose lower edge is C's and D's together). Letting the neighbours that tile one
  edge between them each grow would close anything; so would Blender's "join areas" by a drag.
- **Which neighbour grows** (TASK-S20-03): the left one first, then above, right, below, so a
  split down of a viewport with a neighbour to its left closes into that neighbour and not back
  into what was split. Remembering the split's parent in the window (not in the mosaic) would
  make close the exact inverse of split.
- **Home's undo step names a pane by number** (TASK-S20-03): `Edit::View { pane }` was made when
  panes never changed number. After a close or a typed mosaic renumbers the viewports, undoing
  a Home made before it puts the camera back in whichever viewport now has that number. Key the
  step by label.
- **The splitters' crossings; a test of the header's drag** (TASK-S20-03, TASK-S20-04): the
  2 px square where a column's gap crosses a row's is no handle: a four-way handle there would
  resize both at once. And the swap by dragging a viewport's header onto another is built
  (TASK-S20-04) but no test drives it by events; `swap <a> <b>` and "Swap with the next" are
  tested.
- **The flyout by one gesture; the chosen variant on the button** (TASK-S20-05): Photoshop
  takes a variant by press, slide and let go; here the hold opens the flyout and a second click
  chooses. And the Place button could draw the chosen starter's own icon (a cube, a sphere), so
  the palette says what a click will add without the options row.
- **The palette across viewports** (TASK-S20-05): it is dragged within its host's canvas only;
  dragging it into another scene viewport could make that one the host (today: click there).
  Its anchor is kept for each layout name, not for each viewport, and not saved with the
  workspace (nor is any window state yet).
- **A keyboard-opened flyout stays open after a click elsewhere** (TASK-S20-05): as the
  header's keyboard menus do (`Keyboard::popup` is closed by keys only). A pointer press should
  close any keyboard drop-down.
- **Eased orbit and pan from the keyboard** (TASK-S20-10): the task's title asks for "orbit and
  pan given the same per-frame smoothing". Not done: the keyboard's orbit, pan and zoom are the
  spec's discrete steps (1°, 2 % of the distance, with DAS/ARR repeat), each landing exactly, and
  the tests of the keyboard model read the view the frame after a press; mouse orbit is direct
  manipulation and stays 1:1. A glide could be added as an animation toward the stepped view
  (the command issued at once, the drawn camera easing to it with `camera::ease`), which keeps
  every step exact.
- **A page reserves Ctrl+W** (TASK-S20-10, for TASK-S19-11): in a browser, sprinting forward
  with Ctrl held is Ctrl+W, which closes the tab before the page hears it. There the double tap
  of W is the sprint; the keyboard lock API (full screen only) or another sprint key on the web
  would settle it.
- **A flight during play journals every frame** (TASK-S20-10): consecutive camera commands are
  one journal entry, but a seek between them (playing) breaks the run, as it does for an orbit
  drag during play. The journal's byte budget bounds it; coalescing "seek, camera, seek,
  camera" pairwise would shrink it.
- **Mend a mesh on import instead of refusing it** (shapes study §3.2–3.3, 27 Nov 2026): the
  importer refuses the Stanford bunny (open base), scans past 500,000 triangles or 32 MiB, and
  decimations that fold through themselves. The study's repair (weld, drop non-manifold edges,
  ear-clip holes, cut out and re-close self-crossings) and a decimation to a stated Hausdorff bound
  would let `import` take them, reporting what it changed.
- **The walker's terrain is the column's middle** (TASK-S20-11): the camera meets terrain as a
  column a cell, its top from the surface at the column's middle; the voxeliser asks every
  sample of the column, so with two or more samples a cell the two can differ by one cell where
  the surface crosses a cell boundary inside a column (a 10 cm lip in `town` at worst, which a
  step climbs). Asking the corner samples too would make them agree exactly.
- **A door in the room** (TASK-S20-11; since TASK-S20-15 the room keeps a camera in but never
  out, so the way in is open): one inside still cannot walk out. A `RoomSpec` has no door; one
  could be a view-side convenience (a gap the camera passes) or scene data.
- **Riding and being pushed** (TASK-S20-11): the camera is not carried by a body it stands on
  nor pushed by one that moves into it (it is lifted out upward). A platform that carries its
  rider needs the body's velocity at the playhead in `Matter` (S20's `SceneOccupancy`).
- **The mode's mark in the canvas** (TASK-S20-11): only `noclip` and the speed are marked; a
  small "walk" or "fly" beside them would say which the double tap left you in.
- **First-person settings are the session's** (TASK-S20-11): `camera-set` is not saved; a user
  settings file (with the keymap, TASK-S20-02) would keep sensitivity and speeds.
- **Reverse-Z depth** (S20's review, minor 8): the first-person near plane of 2 cm with a far
  plane of 5000 m on forward-Z `Depth32Float` (`cav-render/src/camera.rs`, `renderer.rs`) gives
  about 3 to 7 cm of depth resolution at 100 to 150 m, which may be the speckle at `town`'s
  horizon in `S20/fly.png`. Reverse-Z (depth cleared to 0, compare `Greater`, the projection's
  near and far swapped) spreads float precision evenly in distance and would remove it; measure
  the speckle before and after.

## From S5

- **A cancellation-free closed-form difference** (TASK-S5-08): `Faceted::difference` subtracts
  two potentials, losing `R/gap` of their digits (1e-9 only to about 30 sizes for a gap of one
  size, `docs/slices/S5.md` §7.1). Each edge's `L(p₁) − L(p₂)` could be formed as one `log1p` of
  a ratio and each face's `ω` difference as one `atan2`, so that the closed form's difference
  holds as far as its potential does; measure against the moments' read before adopting.
- **Absolute moments carried exactly at even orders** (TASK-S5-11; measured moot in TASK-S5-27, §7.9:
  once the walk goes below the chunk, no node above the chunks is accepted on the town at 1e-4 or
  1e-6 rad, and a chunk's `A_4` is already exact; exact `A_6 … A_16` for the blocks read 2 to 7 %
  fewer leaves, under the 20 % asked): a node's `A_4` is exact for a
  chunk but carried upward by the triangle inequality, so on `town` it is a median 2.6 to 6.2 times
  the leaves' true `Σ|m|s⁴` above the chunks (worst 21 at level 4), and `A_16` up to 1.9×10⁴
  (`docs/slices/S5.md` §7.2). Carrying the `|m|`-weighted raw moments to the fourth order (35
  numbers: `Σ|m|`, `Σ|m|u`, `Σ|m|u⊗u`, … each shifts exactly by the binomial rules) would make
  `A_2` and `A_4` exact at every level, and odd orders could take Cauchy–Schwarz,
  `A_l ≤ √(A_{l−1}A_{l+1})`. The walk accepts a node at a distance that goes as the bound's
  `1/7`th power, so a 3× tighter `A_4` is about 15 % nearer: measure the walk's nodes with and
  without before paying 280 bytes a node. A chunk's own `A_6 … A_16` could likewise be exact
  (`cube_even_powers`, about 500 flops a leaf).
- **The engine keeps the world's octree and each tower's world reading** (TASK-S5-12): `cav-sim`
  keeps nothing between calls, so every world contribution, and every reading under the playhead
  (`read::reading` reads every source again), builds the octree anew (the town's: 0.8 s on 8
  threads) and walks and reads each tower again, though the world is static. The engine already
  keeps contributions apart; it could keep the world's `Octree` and the world contribution by the
  world's hash and compose a playhead reading from the kept one (any shot of a static world reads
  the same), so that scrubbing a town costs what it did in S4. Needs `read::reading` to take the
  kept world part. Since TASK-S5-22 each tower's local expansion (`world::local::Series`, keyed by
  the world's hash, the tower's line and span and the tolerance) is worth keeping too: a change of
  the instrument's flight alone needs only the near part and the series read again.
- **Levels below the chunk for opened chunks** (TASK-S5-12): on `town` the walk accepts a 3.2 m chunk
  only from about 90 m at 1e-2 rad (the bound is 100 to 900 times the error), so the cut is mostly
  opened chunks read leaf by leaf: 31 s a tower, and past 1e-3 the audited read exceeds the kernel's
  share and does not settle (`docs/slices/S5.md` §7.3). Opening a chunk into its own voxel tree's
  nodes, each with a summary, would let the walk go on below level 0 instead of reading every leaf;
  so would a tighter bound (the exact `A_4` above) or reading the towers in parallel. **Done in
  TASK-S5-27** (§7.9): the blocks below the chunk. What is left of the idea: reading the towers in
  parallel, and a cheaper near kernel for the leaves next to the arm, which are now the read's cost.
- **`cube_shift`'s closed form near a cube, error-bounded as the arms' difference is** (TASK-S5-24):
  a body's small motions are read as `V(d − shift) − V(d)`, and near a cube that is two closed-form
  potentials subtracted, which loses `ε·(the terms' size)/|change|`. Split the cube as
  `cube_difference` now does when that is above `DIFFERENCE_EPSILON` of the change's scale; measure
  on the scaffold (micrometre shifts) before adopting.
- **The analytic clipper's inner integral in closed form** (TASK-S5-09): a sphere's cut cell costs
  about 46 µs (24 × 24 cosine-mapped Gauss–Legendre nodes a piece, about 2,300 chords a cell),
  against 0.6 µs for its 64 samples. On each y piece the chord's limits are constants or
  `±√(A − y²)`, so `∫ y^q (z-moments) dy` is a sum of `∫ y^q (A − y²)^{k/2} dy`, `k ≤ 4`, in closed
  form (arcsines for odd `k`): one quadrature instead of two, about 24× fewer chords. Watch the
  cancellation of the arcsine terms near a tangency; hold it to C1 and to the 48-point rule.
- **`Second` near an arm** (TASK-S5-10, `docs/slices/S5.md` §7.7): its fallback, the `Centroid`
  cube within three cells, reads 1.5e-4 relative on C3's geometry where the bare quadrupole reads
  6.3e-6, and a fallback only within the convergence radius read 2.4e-4. The nearest cells' errors
  have both signs. A near read that is the piece's shape (PLIC + residual of
  `docs/research/surface-representation.md`, or `Pieces`) is the principled fix; measure it on C3's
  geometry against both.
- **Third moments read near the arm** (TASK-S5-09): the cut cells keep their pieces' third
  moments (they make the node moments exact), but `Second` reads only to the quadrupole. A `Third`
  rung (point + quadrupole + octupole, 12–21 ns) is 20–60× better again at 0.5 m on four of the
  five shapes of `docs/research/surface-representation.md` §1.1; so is PLIC + residual, which the
  same note measures best of all near the body.
- **Free-size boxes with the l ≤ 6 box series** (`docs/research/surface-representation.md` §4,
  noted by TASK-S5-09): the cube kernel already takes its series to order 16 where it converges, so
  octree blocks gain nothing; a body's interior as free rectangular boxes read by an l ≤ 6 box
  series (43 to 80 flops, checked to 40 digits there) is 4 to 33 times cheaper than octree blocks
  at 20 m and loses near the body. Worth it only with a walk that keeps the far advantage.
- **LOD radii by [O] §5's level-by-level protocol** (TASK-S5-14): the stored radii are the ledger
  walk's nearest acceptances, at which the rings err by 1 to 4 % of τ on town. The protocol of
  `docs/research/s5-world-octree.md` §5 (each level alone by its moments beyond ρ, leaf-exact
  nearer, the error worst over positions, with a safety factor) would give the smallest radii that
  hold τ, and a cheaper rings tier; about 80 whole-town leaf-exact reads, minutes in release. The
  errors are linear in the nodes, so one read per node per position, summed from the far end
  inwards, gives every ρ at once.
- **The world's base in the window** (TASK-S5-13): `world.base` is a scene-file field; the
  inspector shows and edits the pieces, not the base. A row for it (Patch, Plane, Sphere and their
  numbers) in the world's inspector, with the refusals' words as its tooltips.
- **A plane drawn with its ditches cut out** (TASK-S5-13): the plane is the infinite ground, 4 mm
  under its surface; a ditch of air is drawn as its own top face over it. A ground shader that
  skips the pixels over pieces of no density would show the ditch as a hole.
- **A planet drawn filled and lit** (TASK-S5-13): it is a curved grid of lines only.
- **A layered piece of a planet** (TASK-S5-13): a piece of a planet may not reach below its top
  layer, since the overlap is taken at one density; one overlap voxelisation per layer it reaches
  (each layer a ball less the next) would lift that, at a voxelisation per layer.
- **Compensated flight sums for a gradiometer under a large uniform field** (TASK-S5-30; for S23's
  precision-globe work): a planet's
  interferometers read 5.5e7 rad and their difference 5.5e4 rad, so the gradiometer keeps only
  about 1e-12 of itself; summing each interferometer's integrand in double-double, or integrating
  the difference of the two directly, would give the gradiometer its own digits.
- **A section that cuts a drawn surface** (TASK-S5-16): `draw mesh` with a section plane cuts the
  voxels' cells as before but draws the whole surface; clipping its triangles by the plane (and
  capping the cut) would make the mesh modes agree with the section.
- **Mesh over voxels with order-independent transparency** (TASK-S5-16): the voxels are drawn as
  outlines round the solid surface; weighted blended OIT would let both be solid and see-through.
- **Seams: a time fade for late bricks and mass-weighted drawn bits** (TASK-S5-21,
  `docs/research/s5-world-octree.md` §7b items 3 and 4): the dithered cross-fade covers ring snaps;
  a brick the streaming delivers after the camera passed its band still pops, and the coarse level's
  superset halo stays.
- **The far field's budget and the seams' layers** (TASK-S5-21): the cross-fade marches the hole's
  outer layers, which can take a frame to the march's cap where the cut rings did not; an early-depth
  pass for bricks (already in this file from S4) would cut what a hidden hole brick costs.
- **A leading read in the engine, for comparison only** (TASK-S5-18): the paper's Figure "against
  pitch" draws the research scripts' leading read dotted beside Cavendish's flight read, as
  Cavendish has none; a `Reading::leading` from each source's `g_z` at the two launch points would
  let the figure come wholly from Cavendish (never to be used as the signal).
- **The 40-digit reference in the oracle as a Rust test of its own** (TASK-S5-18): the fixture holds
  the mpmath values; a double-double evaluation of the face form in the oracle crate would let new
  bodies be added without Python.
- **P8's floor, if wanted** (TASK-S5-18): the closed form's far-field error is `eps (R/s)^2`
  (1.6e-10 on the turned plate at 100 m); the face terms formed and summed in double-double would
  take it down by about 16 digits at some ten times the cost, for a `Faceted::field_exact` used by
  references only.
- **A rounding law per aspect ratio** (TASK-S5-28): P8's constant `c = 2000` is set by the thin
  bodies of the calibration set (a 20:1 rod 1928, a 100:1 plate 1049); compact bodies need 7 to 44.
  A `c` that grows with a body's aspect ratio (fixed on a fresh calibration set, not the six)
  would make the law some 40 times tighter for compact bodies.
- **A tighter `Pieces` ledger, and `cav run` reporting it** (TASK-S5-26): `TreeBody::ledger` takes
  each far cut cell's `A_l` as `M e^l` with `e` the cell's far corner, and is about 160 times the
  read's error (C3b). The pieces' own absolute moments (from their solids, as `cube_even_powers`
  does for a cube) would tighten it; the audited read could then report it beside the quadrature's
  estimate, and choose the reach per interferometer from a tolerance.
- **P8's compact-body arm** (S5's review, minor 1; TASK-S5-31 left it): a second, regression-only
  gate on compact bodies at their own constant (the calibration set's compact bodies need 7 to 44
  of `ε(R/s)²`, the six measure 6.7 to 16.3). Honest only on bodies not used to set it and not yet
  measured: a fresh fixture of compact bodies (`scripts/calibration_fixtures.py` with another seed,
  `mp_reference.field` at 40 digits), `c_compact` fixed from the present calibration set's compact
  bodies (44, rounded up) and written down before the fresh ones are read. The six cannot be the
  held-out set: their values are on record.
- **The vertex reach for the `Pieces` ledger** (TASK-S5-31, measured, not merged): each far cell's
  reach from its piece's own vertices (`max |v − centroid|` over its parts) in place of the
  centroid's distance from the cell's centre plus the half-diagonal: sound (distance from a point is
  convex, so its largest over a polyhedron is at a vertex) and 2.3 times tighter on the icosahedron
  (C3b's lower interferometer 1,798 → 773 times its error; body/ledger 8.2e-3 → 1.6e-2, the far cells
  within 10 diagonals 0.62 of their terms), 1.6 times on the torus (28,606 → 17,643). On the I3 PR
  for the owner's ruling (`docs/slices/S5.md` §7.22).
- **A vertical fade for the seams** (TASK-S5-31): the band is now measured across, with a step at
  its end up and down (past it the coarser level gives way inside the finer box), so a camera rising
  through a ring's band, or past its box's snapped bottom, sees that ring's ground change level at once (it dithered whole before: the speckle). A fade in time (over a few frames of the
  camera's vertical motion) would hide the step without the speckle.
- **Grey ground in the dithered band** (found at TASK-S5-31's retake of `seams-on.png`, SE1's
  camera with `overlay level`): patches of the band show grey, neither level's tint, where the
  seams cut shows level 0; the same with the shader before TASK-S5-31. Likely the finer level's
  chunks not drawn there in dither mode and the coarser level dithered away over nothing. SE1
  measures the frame difference over snaps, not coverage: a coverage test of the band (every pixel
  drawn by one level or the other) would have caught it.
- **A packed Morton `u64` beside `ChunkKey`** (TASK-S24-02): the key stayed three `i64` so every
  sum made in key order keeps its order and bits; TASK-S25-09 (Morton nodes) can derive a
  bias-shifted 3×21-bit Morton code per level as its sort key without changing the stored key.
- **Retire S5's format-1 region files** (TASK-S24-02): converted on first use and left in place;
  a `cav cache prune` could delete `v1-x*` folders once nothing reads them.
- **One world read for both of a page's Web Workers** (TASK-S25-03): each worker keeps its own
  world store, so a page reads a world once per worker that is handed a job for it; routing a
  world's jobs to the worker that read it (the lane knows the request), or sending the kept
  towers' reads over the wire, would make it once.
- **Smaller chunk trees** (TASK-S25-03): `town`'s 5,350 trees are about 580 MB (108 kB a chunk,
  mostly the blocks' `Summary`s), over the 512 MiB store; keeping each chunk's leaves and making
  the blocks' summaries when a walk first opens the chunk, or holding the blocks' moments in
  fewer orders, would let a whole town's trees stay and an edit's octree re-sum them all.
- **A cheap read after an edit** (TASK-S25-04): every tower's read is made again after an edit
  (the cut covers the edited chunks, and the adaptive quadrature is not a sum of parts that could
  be patched bit for bit), so E2b's re-read is the five reads; a read at fixed flight nodes kept
  per chunk could be patched (old chunk out, new in) at the cost of new bits, or the towers read
  side by side (TASK-S25-08) shortens it as it shortens a fresh read.
- **Compare only the chunks a changed piece reaches** (TASK-S25-04): done in TASK-S25-52
  (`WorldKeys::dirty_regions` + `chunk_keys_within` in `Octree::update_with` and `edited_from`:
  only the pre-edit ∪ post-edit AABBs of changed pieces are searched and compared).
- **Skirts at level changes, if a crack is ever found** (TASK-S25-17): the depth-hole detector
  found no crack between a level's meshes and the next level's bricks on any scripted flight, so
  no skirts were built; if a world with cliffs at a ring's edge shows one, skirts on the near
  meshes' boundary faces are the cheapest of `docs/research/voxel-engines.md`'s options.
- **The detector's blind spot** (TASK-S25-17): a hole on the silhouette's own edge (open to the
  sky) is not counted, and the scripted paths keep the sky out of the frame so that every
  background pixel inside is one; a depth read-back (the far plane, not the colour) would let a
  path look at the horizon too.
- **Stand-ins that draw only what is missing** (TASK-S25-17): done by TASK-S25-21 with the
  stencil (the ready items mark their samples, the stand-ins draw only on unmarked ones). Left:
  a stand-in in front of a farther ready item is not drawn there either, so the item behind
  shows through for the frames the region waits. A stencil value a stand-in (the ready items
  inside it writing their stand-in's number, each stand-in tested for its own) would keep it in
  front; it costs a draw a stand-in and the ready items grouped by the stand-in they lie in.
  Done by TASK-S25-23 by region (stand-ins joined where they or a ready item overlap). Left:
  inside one region a stand-in in front of a ready item of the region is still left out;
  telling those apart needs the levels' surfaces to agree, or a depth test of the ready item's
  own coarse twin.
- **The far corner at speed** (TASK-S25-17): flying `stress-1e10` at 160 m s⁻¹ at a page's rate,
  one frame in 240 shows a sliver of background (98 to 388 pixels) at the frame's farthest corner,
  open to its edge (not a G1 hole): the far field's budget (`MAX_BRICK_OVERDRAW`) leaving its
  farthest bricks out while coarse stand-ins near the eye spend it. A budget that counts a stand-in
  by the pixels it adds over what is already drawn, or a coarser brick in place of the cut ones,
  would close it.
- **Compact the drawn chunks on the GPU** (TASK-S25-11): the one draw covers every listed chunk's
  quads, a culled chunk's corners collapsed in the vertex stage (about half the vertex
  invocations wasted on a turned camera); a deterministic scan (not atomics, so the order and the
  picture stay the same) over the cull's flags would draw only the visible chunks' quads.
- **The quad arena without rounding** (TASK-S25-11): blocks are powers of two (up to 2× the
  quads), so the buffer is twice the vertex cap's quads (48 MiB). Since TASK-S25-18 it splits and
  merges (a buddy allocator); a compaction, or blocks not rounded to powers, would halve it (the
  page's memory).
- **The frame's rest** (TASK-S25-11): after the one-buffer draw the frame's CPU is the far bricks'
  sort by distance, the scene's drawables rebuilt every frame (`drawables_hiding`, towers and
  lines) and wgpu's submit; caching the drawables while the scene is unchanged is next.
- **Wider store keys** (the S25 interim review's nits): the world store's keys are 64-bit FNV-1a;
  a collision would serve a stale octree or read silently. The odds are negligible at the sizes
  here (thousands of entries), but a 128-bit key would make it a non-question.
- **`claim` and cancellation** (the S25 interim review's nits): a second read of a world waits for
  the first without asking its own `cancelled`, so a job for a newer world can wait out the older
  read's current tower (about 2 s natively).
- **D'Urso 2014 as a second linear-density oracle** (TASK-S6-07): the linear polyhedron is checked
  against Holstein's printed tables, quadrature and its own identities; D'Urso's distribution-theory
  form (Eq. 28, 43-47) is an independent closed form for the same quantity, and [D] §1.2 names it.
- **The linear kernel's far field past 20 sizes** (TASK-S6-07): its error grows as `ε(R/s)³`
  (`docs/slices/S6/TASK-S6-16.md` §4), and expanding the density about the body's centroid
  instead of `p` might take back the split's extra order for the potential. Unmeasured ([D] §1.2's last bullet).
- **Compensated cross product for the rod and a sheet's edges** (TASK-S5-07): `(P−A) × û` by Dekker's
  two-product (`+ − ×` only) would keep the oriented rod's digits to 1e-10 of its line (now `ε|r|/d`).
- **A direction-aware hand-over** (TASK-S5-07): the arm difference's relative rounding is
  `ε R/(G cos θ)` for a body at angle θ from the vertical, `ε R²/G²` level with the arms; `Faceted`'s
  switch and the analytic bodies' could use `cos θ`, with S5's measured laws re-fitted.
- **Partial revolve and extruded curves by 1-D integrals** (the note's §3.7), **a hollow `Shell` and
  a body minus another as a difference of two analytic bodies**, **linear density in an ellipsoid**
  (the homoeoid structure, Kellogg §VII.6) and **a rigorous per-panel bound for the revolve rule**
  so the ledger can carry the quadrature's share.
- **A dev scene of the analytic bodies beside their voxel versions** for the S29 demo
  (`analytic.png`): the nine kinds of `cav-sim/tests/analytic_bodies.rs::kinds`.


- **A million bodies (S7's `million-bodies` scene, moved out by `docs/slices/S7.md` §6).** Loose
  particles, granular matter (MPM or cellular) or ballistic bodies, with no exact rest, on the
  GPU, read through a population-style source with its own ledger. It needs its own research note
  first ([`docs/research/rigid-bodies.md`](../docs/research/rigid-bodies.md) §5, §10) and a GPU
  that is not correctness-only.
- **Joints and ragdolls** (S7's "not in"): hinge, ball and fixed joints between rigid bodies, with
  the exact island solve extended to them; S6's walkers stay kinematic until then.
- **A grab tool** for live bodies: a spring from the picked body to the pointer ray (S29's spring
  law with a moving anchor), after S22's tools.
- **Rolling resistance and contact patches** for wheels, and continuous collision for thin fast
  bodies beyond S7's time of impact and speculative contacts.
- **XPBD as the second solver** on the stack scenes ([R] §1.2 "C"), as a comparison that S7 did
  not build.


## From TASK-S6-09 (the pose)

- **Normalise an axis on drag** in the panel (or edit it as two angles): today one component of an
  orientation's axis cannot be changed alone, because the axis must be a unit vector (P9). The spec
  keeps the rule, so the file never holds a vector that is not a direction.
- **Turn the voxel view's overlays and sections with a turned body**: section planes, the tree and
  level overlays and the Probe's click-to-leaf pick are in the world's axes today. A section of a
  turned body wants the plane taken into the body's frame; the pick wants the ray taken in.
- **The cost of a turned body**: measure ns per leaf of the `_along` kernels against the vertical
  ones, and whether a turned body's far leaves should be read through turned moments (`Summary::turned`)
  once per node rather than leaf by leaf.
- **Turned `Pieces`** (a curved voxel body turning): covered by the kernels' tests only; a scene-level
  test of a turning torus against its exact closed form wants a polyhedral reference for a turned solid.


## From S29
- **A portable `atan2` and `ln`** (TASK-S29-04, `docs/slices/S29.md` §6): the kernels' (polyhedral,
  cube, cut cells) stay the platform's while `THROUGH_LIBM` shows them agreeing on the page's
  scenes. If that check ever fails, they go the way of `cav_core::trig`: an exact reduction (the
  exponent off for `ln`, octants and `y/x` with one division for `atan2`), a fixed polynomial with
  `+ − ×` only, a 40-digit fixture. `trig` takes turns, not radians, for the same reason.
- **Radians through `trig`** (TASK-S29-04): only if a caller cannot carry its phase in turns; it
  would need Payne–Hanek or a three-part Cody–Waite reduction by `π/2`, which turns never do.

## From the S11 brief
- **Learned heads beyond the first model** (`docs/slices/S11.md` §6): count and multi-body set prediction, the learned denoiser (with the injected-target check), the transient detector against the rolling σ, ULDM sensitivity, and learned fingerprinting. They are Gradar's, on S11's benchmark sets. After S12.
- **A JAX iterator** beside the torch adapter ([ML] §3). When someone asks for it.
- **The `fields` table** (voxel and air snapshots at a chosen level of detail) for models that see the world. S8, with air.
- **The real-data path**: the `shots` table read from the instrument's files, so a model trained on Cavendish runs unchanged on real data. When AION data exists.
- **Template-bank metrics** for straight tracks (Owen's construction on φ(θ), `docs/research/gradar-inference.md` §10): the bank's size per family at a 0.97 match.
- **Tower layout by experimental design**: maximise det F for the stairwell's populations (`gradar-inference.md` §10). For George, after S12.
- **Datasets from the GPU read** (S23), with `verify`'s "within the ledger" verdict in place of bit for bit.

## From S12's brief (2 Dec 2026)
- **Body waves and local sources in the ground**: P and SV plane waves, and a pump or the lift's own vibration as a radiated field, which dominate near a source at depth (Beker et al., `docs/research/elastic-solids.md` §5.1). The Rayleigh-only ledger names the omission. S14 or later.
- **Layered ground and topography** in the kinematic field (Hughes & Thorne's multilayer β′; `docs/research/elastic-solids.md` §10 Q9), and the stairwell's cavity beyond the (ka)² bound by the voxel sum in a cut-out shaft (`rayleigh_shaft_cavity`). When a site model exists.
- **Machinery lines at 30–100 Hz aliased into 0–0.25 Hz**: the flight's sinc² suppresses them, and the factor is worth a number for the site. S12's record, or S15's systematics.
- **A lift that ramps and goes down, a counterweight as the default, weekday and weekend rate profiles, a stairs-closed regime**: the site table's defaults, once George answers.
- **A portable `exp`** for the ground's amplitudes, if the page's `THROUGH_LIBM` check names it (S12 §6).
- **The ground by an FIR filter on keyed white noise** (a cheaper single-site series, no plane-wave structure across a baseline). If a long single-tower series is ever the bottleneck.
- **Wind-advected temperature and rain on the roof** as noise channels (`docs/research/gradiometer-environment.md` §5): S11-08's noise as data, and S10.

## From TASK-S6-10 (motion trees, 2 Dec 2026)
- **A compiled `Poses` held by the engine**, not rebuilt at each ask. `Poses::of(scene, n)` builds one body's poses and its reachable frames' for single-body asks (`read::mass`, `voxel_body`, `body_position`, `voxel_view`), while `SceneSpec::poses()` compiles every body's tree; holding one compiled `Poses` in the forward store beside the world's keys would avoid rebuilding across asks on an unchanged scene.
- **Slerp-style rotation through `Sequence`.** A sequence joins positions (checked to 1 nm); the turn of a frame (`In` at a sequence's root) is not checked or blended at a joint. Worth a `Quat` continuity check once a rotating frame is common (S6-02's walkers turn their bones, not their frames).
- **A speed profile per leg of a walk**, not one ramp for a `Path` and constant speed with instant stops for `Waypoints`: a person accelerates out of a dwell. A per-stop `ramp` would do it; the closed form is the `Timing::Profile` formula applied per leg.
- **Arc-length tables from the Chebyshev series of the speed**, instead of 32 steps of 8-point Gauss–Legendre per cubic: the same bound with a sixth of the table, if a path of 4096 points is ever the cost of compiling.
- **Drag a point of a path in the viewport**: `anchor` moves the first point (and with it a whole `Path`, `Waypoints` or `Keys`); the other points are edited by number. Handles on each point of the drawn path, as the tower gizmo has, would make a route something one draws.
- **`In` under a `Sum`, `Mirror`, `Scale`, `Warp`, `Repeat` or `Reverse`** is refused in words (the first three would act on the frame's position too, and the last three would read the frame at the mapped clock). A frame-aware `Sum` (add local motions in one frame) is `In { Sum }`; a mirrored or warped motion on a train is `In { Mirror }` or `In { Warp }`.
- **The seams' band pass cheaper (TASK-S25-29)**: decide before marching, from the ray's segment in the brick (its distances across from the camera at both ends, less a margin for a hit followed back from a buried face), whether any sample can be in the band (the ready pass) or outside it (the band's pass), and skip the march when not; or hand the band's pass the ready pass's hit (its entry and cell, in a small per-sample buffer) instead of marching again; or mark the band's bricks' in-band pixels in the ready pass and march the second time only there.

- **The rings' radii for the fifth order** (TASK-S25-16, `docs/slices/S25.md` §7.25): the rings tier
  still reads S5's octupole, because its `RINGS` radii were measured with it. Re-measured with the
  summaries' fourth and fifth orders and exact even absolute moments, the radii would shrink. The control at half the radii then needs its
  second arm checked again.

- **A leaf's summary cheaper** (TASK-S25-16, `docs/slices/S25.md` §7.25.1): `add_cube` is about 5.5×
  `main`'s since it makes the fifth moments and every even absolute moment exactly. The exact even
  moments could stop where the bound's terms stop mattering (past `A_10`, say, the far corner's),
  or be made once per leaf about its chunk's centre and carried to the blocks (looser), measured
  against W3.

## From TASK-S6-07's review fixes (2 Dec 2026)
- **A tighter residual bound for a curved graded leaf.** `GradedLedger` takes the residual's
  absolute mass as at most `2m + (Σ|g|) s V/4`, loose by about 6 orders near a smooth curved body
  (1e-2 rad against 1e-8 measured). `Field::range` (M3) bounds `|ρ − ρ_lin|` over a leaf's cell, so
  its abs mass is at most `V × (range of the residual)`: use it where the field gives one.
- **Graded leaves in the turned read** (`GradedCube::difference_along`, and the pieces' linear form
  along the line): a turned voxel body with a density field is refused in words until then.
- **Merged leaves for a curved field where they are safe**: far from every tower a merged leaf of a
  curved field loses 1e-12 or less (the bound says where); the finest cells cost the leaf count.
- **D3b against `Faceted::field_linear`** on a finite graded prism, as a second reference.

- **Portable FFT twiddles (from TASK-S6-12's review).** `cav_core::spectrum`'s `Complex::unit` takes the
  platform's `f64::sin_cos`, so a periodogram's power differs between native and the page in the last bits
  (C8's two `THROUGH_LIBM` labels). Twiddles as `trig::sin_cos_turns(k / n)` would be portable and at
  least as accurate; it moves every spectrum's bits, so it wants its own task and fixture review.

## From TASK-S6-06 (shapes from profiles)
- **Triangulate a profile with holes** (ear clipping with bridged holes): it gives `draw mesh` for `Extrude`, `Revolve` and `Sweep`, and an extruded polygon as a `Faceted` solid, so `Pieces`, the cut-cell skins and `Exact` for it (`docs/slices/S29.md` §7, TASK-S6-06 items 3 and 4).
- **A twisting sweep** (`twist`, a total turn of the profile along the path): each segment is then a screw, not a prism; the closed forms would be integrals over the turn. Needs its own oracle (a twisted square bar).
- **A sweep along an S6 `Path`** (TASK-S6-10): `SweepPath` takes points and a curve today; when `Path` is in `main`, sweep its flattened points with the speed profile ignored.
- **A bin over a sweep's segments and a polygon's edges**: `Swept::contains` and `Profile::rect` are linear in them (at most 512 segments, 4,096 corners). A grid of boxes would make a long pipe or a fine outline read in constant time per sample.
- **Rounded bends in a sweep** (a bend radius instead of a mitre, a true pipe): the mitre's outside is a sharp edge.
- **Build a walk's checkpoints in parallel** (TASK-S29-03): the walk's sum is exact integer addition, which is associative, so each 2¹⁶-shot block's increments can be summed on its own thread and the blocks joined by a prefix sum: the same bits, and T5's 5.3 s for thirty years (one core) divided by the cores. Bounded by `MAX_WALK_SHOTS` today.
- **The spectral window and the cadence plots on `Time`** (TASK-S29-03): `schedule::window` and `cav_core::cadence::window` take `f64` seconds (the readouts are turned to seconds at the call), exact to 6e-8 s at thirty years; a phase in turns by `time::turns` would hold the alias lines of a decades-long window.
- **Spec fields and the plots' axes as `Time`** (TASK-S29-03): `duration`, `appears`, `Pass.start`, the timeline's and the plots' axes stay `f64` seconds (`1e12` at most): a time a person types is a round number, but a window's ends at year 29 are held to 6e-8 s by it.

## From TASK-S11-11 (channels and the ULDM tone)
- **A `channel` on the floor and the world, and on S6's populations.** Only bodies declare a channel today
  (populations do not exist in `main` yet: they take `channel`, default `Ambient`, when they land; the
  recipe `docs/extending/a-source.md` step 6a says how). The floor and the world are always `Target` so
  that a scene with no ambient body keeps its old bits; a static building as `Ambient` is a one-line arm
  in `read::channel_of` and a field on `WorldSpec`, at the price of the rounding order of mixed scenes.
- **A tone on the two interferometers, not ΔΦ alone.** A ULDM field differs between the lower and the
  upper interferometer; `Injection::Tone` is the gradiometer's ΔΦ only, so `lower − upper` is no longer
  `gradiometer` in a scene with a tone (as already with a world on a base). A per-interferometer form
  (`lower`/`upper` amplitudes and phases) is the extension if Gradar needs the single-interferometer view.
- **More injections** (a chirp, a transient glitch, a steady offset) are further `Injection` variants in
  `channels.rs` with their own `uldm`-style channel or a fifth one; the stored `(T_max, D, 4)` axis is
  fixed by bundle version 6.

## From TASK-S25-31 (the walk camera on the ray query's sweep)
- **Keep the walk's cover across frames**: `Matter::cover` makes the cells of the move's region each
  step (one terrain height a column). The walker moves centimetres a frame: a cover made for a region
  a metre bigger and reused while the next regions lie inside it would cost a tenth, with the spec
  compared by value to know when it changed.
- **Prune a sweep before the exact test**: `Occupancy::sweep` runs `first_contact` on every occupied
  cell under the leading face's swept bounds (a cell more all round); a test of the cell's planes
  against the box's perpendicular range first would drop the margin cells at a few comparisons each.
- **Only the terrain's surface shell as cells**: `Matter::terrain` fills columns down to the bottom of
  the region; a shell of a metre would fill fewer cells, though `highest_overlapping` and the
  leading-face sweep already skip deeper cells unless the camera is below the shell.
- **Resident chunks for the walk where they are resident** (the plan's §2 wording): the walk uses the
  cover alone, as S20's did. It differs from the drawn cells by one cell at supersample ≥ 2 on terrain;
  the cover would follow the drawing at a price in determinism (the walk would change as streaming fills).
- **Collide with `WorldSpec::base` (`Plane`, `Sphere`) and zero-density carvings**: `Matter` leaves
  `world.base` out and treats every piece as solid whatever its density, so in `plane` the ground slab
  is passed through and the `"air"` ditch is solid. Supporting the base where no zero-density piece
  carves it out would match what is drawn and read.
- **Turn voxel-body collision with `pose.rotation`**: `Matter` places `VoxTree` leaves at
  `body.position` in unrotated axes; sweeping the walker in the body's oriented frame (once
  TASK-S25-32 puts bodies on `ray::Occupancy`) would collide with turned bodies where they are drawn.

## From TASK-S6-13 (live motion)
- **Windowed tracks with checkpoints** (the brief's design): a track held whole to 2²⁰ steps (176 MB a body) refuses a long stepped run in words. A track that keeps the steps still to be read and a checkpoint (the full state, exact) every 2¹² steps, so a seek back restores and integrates forward to the same bits, would run an hour or a day of a stepped body in bounded memory (and is what `AtEnd::Forever` needs).
- **Inertia from the body's tree**: `Law.inertia` is a field today; S3's tree has the body's mass, centre and inertia tensor. A live body that is a voxel body would take its principal moments and axes from it (the principal frame is then not the body's frame: a rotation of the tensor).
- **A time function that is an expression** (`sin(2πt) · exp(−t/3)`): S25 has no expression language to reuse (a density field is a closed list of kinds); a small, portable evaluator (+ − × ÷ √ and the portable trig) would serve forces, torques and S13's thermal laws.
- **Forces and springs at offset points** (a torque from a force; a spring from a body-frame point): `Spring.to` and `Force` act at the centre; an offset point makes a torque `r × F` and needs the rotation inside the translation's stages.
- **A spring that pulls both bodies** (`Spring.to: Body`) as one entry: today the pair lists it twice, once on each body.
- **Scene-level poses for drawing**: `BodySpec::pose` of a stepped live body integrates it alone (kept by a per-thread memo); the renderer, the camera and the inspector would hold the engine's `Poses` (one `Tracks` per scene edit), so a spring between two live bodies draws as it reads.
- **The spin of a live body read back from its track** (`Sample.spin`): an impulse on a live body that turns under an inertia is refused for want of it.
- **The panel's throw gesture** (drag from the ground to set `velocity`, a ghost parabola while dragging): `Shell::throw_at` is the call; the gesture needs the window.
- **A counting wrapper over `wgpu::Queue` and `Device`** (TASK-S25-38): PR-G3 checks `gpu.passes` and `gpu.dispatches` against the timing ring's own scopes, but `gpu.draw_calls` and `gpu.bytes_uploaded` are counted at the call sites and checked only equal across runs; a thin wrapper type in `cav-gpu` that every `write_buffer`, `create_buffer` and pass goes through would count them independently.
- **GPU gauges for the panel** (TASK-S25-38): `Renderer::gpu_timing()` holds per-scope milliseconds; publishing them as `gauge!`s needs names known at compile time, or a gauge-by-handle in `cav-prof`.
- **Merge the noise terms faster than the cycle into one white term** (TASK-S11-08, note §4.3, §9.3): terms with τ ≤ T/8 are only an aliasing floor; merging them into one white term of the same sampled variance (error ≤ 7×10⁻⁴) removes about a sixth of a 1/f law's 6.6 µs a shot. Not done: it changes the keyed layout of a spec's terms; measure first.
- **A ziggurat Gaussian for the batch path** (TASK-S11-08, note §3): the Gaussian is the dominant cost inside a tree node (13 ns of 20); batch-time noise at 10⁵ windows/s (T2) is out of reach for a 1/f law (about 1.1×10³ windows/s a thread) and needs a pool of pre-drawn windows reused with keyed offsets, or this.
- **The likelihood's Σ from `NoiseSpec`** (TASK-S11-08, note §4.6): `Psd::ou_terms()` is the one term list; a Σ of `Σ τσ²e^(−|Δt|/τ)` plus white (dense to ~10³ shots, Kalman innovations beyond), with the shared fraction between group members, joins B6 end to end. The sampled covariance of the generator lags Σ by about 0.65 h/T per term (≤ 10⁻³).
- **A leaf correction for the noise tree** (note §9.4): a cubic interpolation at the leaf would remove the 0.65 h/T bias without a smaller leaf (and so fewer levels a shot).
- **Front axle fraction from geometry, not a class mean** (TASK-S6-22): the six compact NHTSA rows scatter by 4.3 cm of centre position (sd 0.017), above V1's 2 cm, so a class-mean target cannot meet a measured car's centre. A regression of front fraction on wheelbase, overhang and engine position over the 16 rows (with a leave-one-out check) may do better.
- **Read the NCAC Silverado and Yaris decks** (TASK-S6-22): the cloud box could not fetch them; the vehicle column, centre x, wheelbase and outline would let the Silverado be laid out and held out. Candidate for a pickup class.
- **A fourth-order rotation ledger** (from TASK-S29-05): `error_parts`' rotation line is step doubling's difference × 2, the second-order margin; with the Yoshida rotor the difference × 16/15 (plus the interpolation gap) would do and the line would be tighter, so the ledger's `live` part shrinks. Needs L3 re-run with the rotation arms, and the unresolved-step control in `live_review.rs` re-read.
- **Friction and restitution in the saved world's material table** (from TASK-S7-09's merge with S24-07): `world::saved`'s material record has no slot for them (its mask uses bits 0 to 5), so a saved world reads its materials back with the defaults. Two more mask bits and two `opt_f64`s would carry them; it is a format change, so it wants its own version and the owner's word.
- **`duration` and the dynamics key** (review of TASK-S7-09): the key leaves out `duration` because the tracks are of the run's past. If TASK-S7-12's solver simulates only up to `duration`, lengthening it must re-run; that task decides, and either puts `duration` in the key or makes the run's end independent of it.
- **A stored track is not trusted by its key** (review of TASK-S7-09): `DynKey` is FNV-1a over 64 bits, adequate against accidental collisions only. If a track is ever read back from a file on the strength of its key, use a cryptographic hash there.
- **Spring energy for the soft step** (TASK-S7-01): the soft contact gives its compression back as a push-out velocity, which lifts a settled 20-box pile by up to 7e-6 of its energy per frame (KE + PE rises with nothing to pay for it). Account the contact spring's energy (or a settling pass that projects out the residual penetration without velocity) so that the brief's 1e-9 frame-to-frame gate can be met; `pile_energy_rise_between_frames` is the ignored test that measures it.
- **Block solver for tall stacks** (TASK-S7-01): one Gauss–Seidel sweep with warm start needed relax sweeps to convergence and still rocks a 20-box stack with 4 cm offsets; a 2×2 block solve of a face's points would damp the corner rocking.
- **Hair rule for sub-pixel line features** (from `docs/research/lod-transitions.md` §11.3): a wire, rail or pole thinner than a pixel is drawn at a minimum width of 1 px so it does not shimmer or vanish; connected line-like components flagged at build.

- Bloom and post effects, not taken now (8 Dec 2026, `docs/research/bloom-and-post.md`): **an energy-conserving highlight-only bloom** `out = L - E + P * E` with `E = max(L - T, 0)` (4 to 5 % halo flicker for a 1 px emitter) for an artist's "only highlights glow" look; **FFT convolution bloom** for arbitrary kernels (streaks, an aperture star; about 20 ms and 260 MiB at 1080p, a reference tier only; needs Spencer et al.'s measured constants, which were not read); **jitter accumulation** for stills (N frames at a fixed Halton sequence, no history, deterministic) instead of TAA; **depth of field** for screenshots; **vignette** as a beauty-look field, default 0; **a Spencer-style measured PSF** as the default once the FFT tier exists; **a binomial prefilter as the default** if the standard tier's 5.6 % swim is seen; **bloom on a lamp just off screen** (a guard band of the HDR target a few per cent wider than the pane) if zero-outside looks wrong; **rg11b10ufloat for the bloom chain only** (the chain is 5 MiB at 1080p, not worth it); **a coloured sun by time of day through the same final pass**.
- Emissive light (6 Dec 2026, `docs/research/emissive-light.md` §9): incandescence from the S13 temperature field; bloom with an HDR target; volumetric glow around lamps (a froxel volume); emissive transparent materials; a coloured sun by time of day sharing the glow units; the irradiance field as a data colour map.
- Profiler (S25-37): a Windows `GetProcessTimes`/`GetSystemTimes` reader for CPU time and load in the unsafe-allowed crate of S25-39 (today `typeperf` and `/proc` only); `cav profile flame` and `compare` (S25-40).
- **Coarse matter, TASK-S25-56 follow-ups.** (a) Share one `CoarseCache` between levels and with streaming's level-0 chunks, so a level-k brick costs its own 8 children and not the chunks again (exact bricks cost 40–250 ms against 0.1–1 ms for any-cover on a 40 m world, debug build). (b) A halo of one cell from the neighbouring bricks for the normals and quadrics on a brick's faces (one-sided there, up to 61° off at 0.2 m cells). (c) Quantise the stored fraction to a byte and the mass to a shared density per cell to cut the 12 bytes a cell. (d) Give the stored normal to the shader for the `Fraction` first picture (needs a buffer; no GPU here). (e) A thickness measure that is exact for even thicknesses (ball centred between two voxels).
- **A bounded shared `CoarseCache` for `World::brick`** (review of PR 393): a fresh cache per call rebuilds a level's children each time; a shared one holds about 400 KB a brick, so it needs an LRU bound by bytes (the memory ledger) before it is kept.

- Build the room, bodies, paths and overlays in the view's local frame as the towers now are (TASK-S24-03): their `absolute + offset` sums round at 1.9 nm at 2^24 m and can move a vertex one `f32` ulp; the town has none, so `gpu_far` does not see them. A CPU test like `the_towers_are_the_same_bits_far_from_the_origin` per part.
- **Re-fit a car's library layout inside the outline** (TASK-S6-23): the drawn cars' pitch and yaw inertia are 16 to 25 % under the published regression because the S6-22 fitted shells overshoot the outline. Solve the knobs again with every part held inside the box (shell trims, `zs` and `ls` at most 1, mass moved to the ends, a roof rail and sills carried at the edges) and see how close the regression can get; or add mass-carrying parts the real car has (bumper beams, crash boxes, spare wheel). Until then the far read of a car (TASK-S6-29) uses the checker's layout.
- **Mudguards and the published two-wheeler lengths** (TASK-S6-23): the motorbike (2.085 m published, 2.005 m here) and bicycle lengths are the wheelbase plus the two radii; a front mudguard and tail part would carry the real overhang.
- **An incremental front-wheel arc** (TASK-S6-24): `Rig::at` integrates a steered wheel's arc from the lane's start on every call (cost proportional to `s`, 8-point rules on 2 m stretches); a live vehicle wants the integral carried forward (add the new stretch each step) and kept in the vehicle's state.
- **A steering lock and a minimum turning circle per class** (TASK-S6-24): the rig refuses only a wheel on the turning centre; a real car locks at about 35° to 40° (Chrono's MAN truck 39°, `docs/research/vehicles.md` §4.1). A class limit would make the kinematics refuse a corner the car cannot make.
- **Tandem and tridem scrub** (TASK-S6-24): a fixed axle `d` behind the reference scrubs sideways at `ψ̇ d`; the rig's spin ignores it (rolling speed is unaffected) but the tyre-wear and sound a scene may want are this number.
- **Split a group at the plane instead of descending** (TASK-S21-09): the plane rule (no axis plane through the point may cut a group's faces) doubles the groups on the test that measures it (27 666 against 13 770); clipping a group to each side of the plane (a centroid and a spread for each half, from the integer moments of the faces on either side) would keep one source a side.
- **A tree inside the chunk for the light** (TASK-S21-09): a chunk with thousands of faces near a point is split in halves of a lobe's Morton run down to four faces, summing each slice's summary from its faces (O(n log n) a point); an 8³-block level of sums under the chunk would make a slice O(1), and is what the GPU's per-cell cut needs anyway (S21-12).
- **Shadow rays for an island** (TASK-S21-09): a run sampled at both ends and between cannot hide a half-plane's edge, but a pillar's shadow inside a run can be missed by all four rays; an adaptive probe at the run's middle after a unanimous four would catch it for four more rays, to be measured against the cap.
- **Per-colour reach in the GPU summary** (TASK-S21-09): `EmitterSummary::channel_bounds` is 144 bytes a node on the CPU; the GPU's summary may keep one box and give up the exact colour independence of the cut (bounded by the gate).

- **Sharper box edges at coarse levels** (TASK-S25-57): the smooth surface chamfers edges and corners at levels ≥ 2 (a level-3 box loses up to 4.6 % of its volume) because the Sobel normals blur at edge cells; a QEF over the crossings of the edge's own cells (feature normals from the quadric) would keep the corner. The parent link already carries a feature flag.
- **Mesh a brick's missing neighbour as a skirt** (TASK-S25-57): a brick whose neighbour is not made is open at that face; a skirt of the neighbour's own parent cells would close it without waiting.

- **Count the skips of the real comparison tests** (TASK-S25-40 review, MINOR 2): `slow_compare_*` print `SKIPPED` at exit 4 and pass; the tier should count skips and flag a run where every real test skipped (research §6.4, PR-S3).

## From TASK-S6-14 (events)
- Rotated boxes as event regions (an oriented box has an exact signed distance too); today a `Box` is axis-aligned in the world's frame.
- Speed bounds for a body moving `In` another frame (the frame's speed plus the body's), so `In` motions need no refusal.
- A rule that re-arms could watch its own `after` delay for a leave and re-enter, instead of re-arming from the action instant.

## From TASK-S21-01 (baked ambient occlusion)

- **Edge and corner neighbours for AO.** The AO mesher reads the six face neighbours; the twelve edge and eight corner
  chunks read as air, so a face on a chunk's rim next to matter in the diagonal chunk is a little too light, and the
  streaming does not re-mesh on a diagonal neighbour's change. Reading them needs the 26-neighbourhood in the mesh jobs
  and in `around`.
- **AO on the emitter light.** `shade_ao` scales the ambient only; the light volume's term is added unoccluded. A lamp in
  a concave corner should be occluded by the same corner: multiply `light_irradiance`'s term by the interpolated factor
  (a one-line change, with a picture to look at).
- **AO strength as data.** `STRENGTH` (0.6) is a constant; `LookSpec` could carry it (a float layer, 0 off), and the
  curve could be the multi-bounce fit of the note (§3.3, `G(A, rho)`) instead of linear in the occlusion.
- **An AO mesh only where it differs.** A chunk whose faces are all open (a floor, a box) has the same quads as the
  bitwise mesher's; the AO mesher could be skipped for chunks with no feature, and the bitwise mesher's speed kept.
- **Voxel bodies.** Bodies drawn as trees are not greedy-meshed and have no AO.

## From TASK-S25-63 (the cut drawn)
- The coarse builds run on the engine thread (at least one a step): move them to the background threads of `Streaming::set_background`, or measure and keep.
- A cheap proxy for `E` (from the parent's error and the child's size) so the cut can refine without building every node it visits.
- Build nearest first: the provisional leaves are built in the cut's order, not by their distance to the eye.
- `CoarseMode::Fraction` for the drawn bricks (`LT-10`): the cut's `E` is the fraction field's while the renderer still draws any-cover.
- The seams' dither on the cut path (`-59` retires the band).

## From TASK-S21-11 (shadows on the GPU)
- An empty-brick skip in the shadow march (a coarse bit a brick of 8³ blocks, the fine DDA fast-forwarded across empty ones by integer division of the crossing fractions): the march visits every block of its path, at most 190; unmeasured, no card here.
- Upload a window by slabs (the entering z-planes) instead of whole (2 MiB a move); the world is already asked only for the entering blocks.
- Rays past the 63-block range continue in the next coarser level's window instead of ending clear (the lamp 40 m away behind a wall at the receiver's far side is not shadowed today).
- The cap's estimate per region of the box (the cost of a cell varies with where the lamps are), instead of the largest of the last four frames' means.
- Wire the volume into the application (S21-14): the world's occupancy as the `VoxelSource`, `LightVolume::notes()` as the badges, a `LookSpec` field for the cap; a `cav render` line for the pictures.
## From TASK-S6-28 (the vehicle-effects ledger)
- E1 holds the held rows only. The oscillation rows (roll at 1.2 Hz, bounce at 1.2 Hz; note §5 rows 6 and 7) need a moving source and wait for S29's live motion: then a `Cloud` whose points move by the sprung parts' attitude through the flight.
- The fuel (33 kg moved 5 cm), tanker (10.65 t moved 10 cm) and trunk-lean rows could be E1 rows too, from the loading model's own fuel box and payload (S6-27), once the note's probe is re-run on the Rust layouts.
- The path rows (row 9: lane position, along-road position, a pass at 13 m/s, braking) are a point mass in the note; with S6-25's `Drive` they could be read for a laid-out vehicle moving along its lane.
- Re-run `engine_sizes.py` on the Rust layouts (export them from `classes::spec` as the Python classes) and replace the note's table by one made on the layouts the engine now carries; E1 would then hold the engine to itself to 1e-3, not to the note's 10 %. The hatchback, saloon and electric hatchback shape rows read 5 % below the note's, probably the sill knob.
- E1 on the part library's layouts (`library::draw`) once its cars carry the published inertia (S6-23 left them 6 to 25 % light).
- The paper's cost table (TASK-S5-29) is a model, because the profiler's `read.*` spans time the world's walk and a body in a scene does not go through it. A span around `TreeBody`'s read (at least 5 us a call) with a `count!` of leaves visited would let the table be measured; it would need `COUNTER_RULES` and `docs/profile/spans.md` entries and the `prof_tests` scanned-counter count.
- Record which of `piece_solids`' refusals (the 4,000,000-triangle cap or a non-closed piece) stops the bunny, dragon, Armadillo and Buddha from 32 across (accepted to 16) and the CAD part at 128 (the paper's sweep says "not run"; the test does not say which). The (e) question of the first sweep is answered: (e) with every cell exact is at rounding, the engine's 3-cell `Pieces` falls at order ~4.8 (S5.md §7.23).
- Raise `Faceted::new`'s 500,000-triangle limit (or add a bounded-memory path) so the full dragon and Buddha scans can be read for the decimation table.
- A leading read in Cavendish would put the dotted curves back in the sweep figure.
- The far read of a vehicle (TASK-S6-29) stops at the octupole. A `Summary` of points already carries the fourth and fifth moments; letting `plan` go to order 5 would put the far read at 1e-8 rad closer than the 140 to 300 m where the cars now change from order 2 to 3, and the lorries nearer than 1 km. Not measured. Also: a size-aware ledger for the tolerance a population shares among its members (S6-01).
- F1's third-moment control does not fire for the electric hatchback (its octupole is below the order-4 ledger); a tighter bound on the first omitted order (A_4 from the exact fourth moments instead of the absolute moments) would shrink every far ledger and could make the control fire.

## From TASK-S21-05 (voxel colour)
- A real slope: the rule's `Steep`/`Flat` is the face's (a top is flat, a wall steep), so a gentle hill shows its stair-step walls as rock. A slope from the surface (the coarse level's normal, or the height difference of neighbouring columns, evaluated at the cell) would make rock show only where the ground is steep. Needs a per-cell normal at draw time.
- Voxel bodies are not varied: their pipeline (`shaders.wgsl`) has no cell index in the fragment. A per-body seed in the sidecar and the same hash on the body's own cell index would give them the same look.
- The jitter's fade with level (`1 / (1 + level)`) is a guess, to be judged by eye on the town at 100 m and 400 m; a screen-space rule (fade as the cell nears a pixel) would be exact.
- A hue jitter (a few degrees) beside the lightness, and a per-cell jitter of the blend's height (a ragged snow line), both fields of `ColourRuleSpec`.
- The library's materials (`scenes/materials.ron`) carry no rules; a `grass`/`rock`/`snow` set with a height ramp for the planet world.
- The look (TASK-S21-06): a "shape" layer of mild ambient occlusion that stays in the data look as an opt-in (voxel-lighting §8; the owner's call, default none); a legend for the world's own materials so the badge counts them (with S21-05's voxel colour); `lighting` in the layout files so a layout names its look; a look per detail tier (preview, standard, reference) once S21-02 has fog and a tone curve.

- **A per-cell ray budget in the light volume's shader (S21-11).** A cell's rays are walked one after another by one
  thread, so a cell in a dense emitter field (2 000 lamps: 2 million march steps, 18 000 rays) takes seconds and a
  driver loses the device, whatever the plan does with the sum over cells (`MAX_SUBMISSION_WORK`). A budget of rays
  a cell (say 2 000), after which the rest of the cut is taken at node level unshadowed, bounds the longest thread;
  it changes a cell's value in dense fields (twin and shader alike) so it wants the owner's say. The cut could also
  be spread over several threads of a workgroup (one node's lobes a thread) with the same values.

## From the sound research (docs/research/audio.md, 8 Dec 2026)
- Fill the reverb probe field on the GPU with integer atomics (exact, order-free) once the CPU cost is measured in S31-06.
- Adaptive rectangular decomposition (ARD) for the low-frequency wave rung, 10 to 100 times cheaper than FDTD in the literature.
- Crosstalk cancellation for loudspeakers and VBAP for 5.1 (only headphones and stereo panning are planned).
- Humidity as a field in the air solver, for absorption that follows the weather.
- Steam Audio built natively as a comparison oracle (never shipped).
- An in-scene microphone or pressure sensor object that records what a point hears or feels.
- Time-aligned HRIR interpolation measured against dense datasets (the sample-wise blend loses 3 to 9 dB at 4 kHz beyond 30 degrees).
- A Biot-Tolstoy-Medwin check of the 3 dB gap between Maekawa and the Fresnel knife edge.
- The `web-audio-api` crate as an alternative to a hand-written worklet host.
- Outdoor ambient beds (birds, distant traffic) from CC0 recordings, placed by biome.

## From the sky and atmosphere research (docs/research/atmosphere.md, 9 Dec 2026)
- City skyglow from the emitter tree's total flux, so Oxford's night is not a dark-country night.
- Polarisation of the blue sky as an optical-filter look; refraction flattening the setting sun; Moon libration; lunar eclipse; planets and bright comets as emitters; aurora.
- Light shafts by marching the occupancy volume (S21-03) once the LUT atmosphere is in.
- Prague 2021 (Wilkie et al.) tables as an offline reference sky; Haber 2005 or Elek 2010 as twilight comparisons.
- HDR display output (a wider tone range would change the exposure design).
- A 3D weather volume for local showers; lightning as an emitter in S21-08's tree.
- Exposure (S21-27): a camera-style `ExposureSpec` (aperture, shutter, ISO) as an alternative authoring of the final EV; the pre-exposure's illuminance law replaced by the atmosphere LUT's own (S21-28, -31) and the Moon's by ROLO; a scotopic weighting that uses the rod response (Kirk and O'Brien 2011) in place of the fixed tint; hysteresis-free automatic pre-exposure from the sky state for the web build.
