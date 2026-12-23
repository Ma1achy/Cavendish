//! The text form of the engine API: what the console, `cav exec` and the MCP `command` tool speak.
//!
//! A line is parsed into the same [`Command`] or [`Query`] a button would issue, so text is not a
//! second path into the engine, only another way to write the first. [`describe`] is the inverse:
//! the line that would issue a given command, which is also what the log shows.

use cav_core::time::Time;
use cav_sim::mosaic::Mosaic;
use cav_sim::{DrawStyle, LIBRARY, NamedView, Projection, SceneSpec, Target};

use crate::command::{ChannelName, Command, ExportKind, Query, Reply, Stage, ViewCommand};
use crate::debug::{DebugRequest, Level as ProfileLevel, ProfileRequest};
use crate::engine::Engine;
use crate::log::{Level, LogFilter, Subsystem};
use cav_sim::PaneContent;

/// What a console line asks for.
#[derive(Clone, Debug, PartialEq)]
pub enum Request {
    /// Change the engine's state.
    Do(Command),
    /// Read the engine's state.
    Ask(Query),
    /// Explain the commands, or one of them.
    Help(Option<String>),
    /// List the scene library.
    Scenes,
    /// Start the journal again from the session as it stands ([`Engine::restart_journal`]).
    Restart,
    /// What the Probe tool reads at a point, metres, the world's frame ([`Engine::probe`]).
    Probe([f64; 3]),
    /// The rules of the scene and when each fired ([`Engine::firings`]).
    Events,
    /// A debug view or counter set (`debug …`, [`crate::debug`]); a view switched on or off is a
    /// [`Request::Do`] of a view command, so what is left here only reads.
    Debug(crate::debug::DebugRequest),
    /// A profiler command (`profile …`): it changes the profiler, never the scene, and is not
    /// journalled.
    Profile(crate::debug::ProfileRequest),
}

/// One console command, for `help`, completion and the menus.
#[derive(Clone, Copy, Debug)]
pub struct CommandDoc {
    /// The first word.
    pub name: &'static str,
    /// How it is written.
    pub usage: &'static str,
    /// What it does.
    pub about: &'static str,
    /// A line that parses on a fresh engine.
    pub example: &'static str,
}

/// Where `add <starter>` puts a starter when no place is said: beside the default array, a metre
/// up (metres, the world's frame: x east, y north, z up). The editor says a place: where the
/// camera looks, or where the pointer is.
pub const DEFAULT_PLACE: [f64; 3] = [2.0, 2.0, 1.0];

/// Every console command. View commands act on the active pane unless the line ends in `@N`.
pub const COMMANDS: &[CommandDoc] = &[
    CommandDoc {
        name: "help",
        usage: "help [command]",
        about: "list the commands, or explain one",
        example: "help view",
    },
    CommandDoc { name: "scenes", usage: "scenes", about: "list the scene library", example: "scenes" },
    CommandDoc {
        name: "load",
        usage: "load <scene|file.ron>",
        about: "replace the scene with a library scene or a file; quote a path with spaces (an edit: undo takes it back)",
        example: "load void",
    },
    CommandDoc {
        name: "set",
        usage: "set <path> <value>",
        about: "set a value of the scene by its path, as JSON: a number, true, [x, y, z] (an edit; a drag is a run of these)",
        example: "set duration 20",
    },
    CommandDoc {
        name: "add",
        usage: "add <starter> [at <x> <y> <z>] | add <list> <value> | add <list> <index> <value>",
        about: "add a starter by name (point-mass, sphere, cube, cylinder, tower, … : `cav_sim::starters`) at a place, metres, or beside the array; or put an item into a list of the scene (bodies, array.towers), as JSON: at the end, or before item <index> (an edit)",
        example: "add array.towers {\"label\": \"tower 6\", \"position\": [6, 0, 0]}",
    },
    CommandDoc {
        name: "spawn",
        usage: "spawn <starter> at <x> <y> <z> [v <vx> <vy> <vz>] [spin <wx> <wy> <wz>] [contact [analytic]]",
        about: "throw a body now: a starter by name (as `add`) put at a place, metres, with a velocity, m/s, and a spin, rad/s (world axes), from the playhead on, falling under the site's gravity at the default step (an edit: one undo; `set` its `motion.Live.law` for drag, springs and forces); with `contact` it also collides (by its voxels, or as the exact solid with `analytic`: a sphere or a cuboid)",
        example: "spawn sphere at 2 0 3 v 0 0 4",
    },
    CommandDoc {
        name: "events",
        usage: "events",
        about: "the scene's rules (`events` in the scene: when condition, do actions) and when each fired: the instant its actions applied and the crossing its condition was found at, within a nanosecond (a question: changes nothing; edit a rule with `set events[0].when …`, one undo)",
        example: "events",
    },
    CommandDoc {
        name: "push",
        usage: "push <body label> <jx> <jy> <jz>",
        about: "give a body an impulse now, newton seconds in the world's axes (x east, y north, z up), through its centre: from the playhead on it moves as thrown (an edit: one undo)",
        example: "push sphere 0 0 1",
    },
    CommandDoc {
        name: "dynamics",
        usage: "dynamics tier <preview|standard|reference> | dynamics tier custom <frame_log2> <substeps>",
        about: "how finely bodies with `contact` are stepped: a frame of 2^-8 s with 1, 4 or 16 substeps, or your own, a frame of 2^-n s with a power of two of substeps (an edit of `dynamics.tier`: one undo)",
        example: "dynamics tier reference",
    },
    CommandDoc {
        name: "hide",
        usage: "hide <body label>",
        about: "stop drawing a body in every pane (the scene tree's eye); the towers still read it (a view's: not an edit)",
        example: "hide mass",
    },
    CommandDoc {
        name: "unhide",
        usage: "unhide <body label>",
        about: "draw a hidden body again",
        example: "unhide mass",
    },
    CommandDoc {
        name: "probe",
        usage: "probe <x> <y> <z>",
        about: "the Probe tool's reading at a point, metres: the gravity there of the bodies and a slab floor (naming what is not counted), the finest voxel cell under it (its body, material, mass) and that cell's share of each tower's phase now, and the distance to each tower (a question: changes nothing)",
        example: "probe 2 2 1",
    },
    CommandDoc {
        name: "import",
        usage: "import <file> [fit <metres> | scale <factor>] [material <label>] [pitch <metres>] [at <x> <y> <z>]",
        about: "add a body made from an OBJ or STL mesh: a file dropped on the window, or (natively) a path; fitted so its widest side is that long, or scaled from the file's units; of a material (steel unless named), voxelised at the pitch (its widest side over 32 unless named), the middle of its box placed (an edit)",
        example: "import bracket.stl fit 0.5 material aluminium at 2 2 1",
    },
    CommandDoc {
        name: "duplicate",
        usage: "duplicate <bodies[i]|array.towers[i]|world.pieces[i]>",
        about: "add a copy of a body (half a metre east) or a tower (a metre east), with a label of its own (an edit)",
        example: "duplicate array.towers[0]",
    },
    CommandDoc {
        name: "remove",
        usage: "remove <path[index]>",
        about: "take an item out of a list of the scene; the items after it move down (an edit)",
        example: "remove array.towers[4]",
    },
    CommandDoc {
        name: "folder",
        usage: "folder new <name> [in <array|bodies|folder>] | folder move <body N|tower N|folder>… <folder|none> | folder rename <old> <new> | folder remove <name> | folder duplicate <name>",
        about: "the scene tree's folders, saved with the scene; the towers read the same with or without them. new: an empty folder in the Bodies, or in the Array, or inside another folder (at most 256, nested 8 deep); move: bodies, towers (numbered as on screen) or whole folders into a folder, or `none` for out of every folder; rename: its members follow; remove: the folder only, what it holds moves up to the folder it was in, nothing is deleted; duplicate: a copy of the folder, of the folders in it and of their bodies (half a metre east) or towers (a metre east). Quote a name with spaces (each an edit: one undo)",
        example: "folder new rig in bodies",
    },
    CommandDoc {
        name: "save",
        usage: "save <file.ron>",
        about: "write the scene to a file that `load` reads back; quote a path with spaces",
        example: "save saved-scene.ron",
    },
    CommandDoc {
        name: "export",
        usage: "export bundle <directory>",
        about: "write the bundle: .npy arrays as v1's StateBundle, each tower's readout times, the numerics, the per-tower error estimate and a manifest; only from a refined signal",
        example: "export bundle a-bundle",
    },
    CommandDoc {
        name: "figure",
        usage: "figure <signal|periodogram|cadence|flight|view|paper> [plan|section <x|y> <m>] [tower <N>] [gradiometer|lower|upper] [from <a> to <b>] [as <paper-column|paper-full|slide|poster|screen>] [size <W>x<H>] [dpi <N>] [untitled] to <file.svg|.pdf|.png> [@N]",
        about: "write a figure: a plot or a pane's view as SVG, PDF or PNG in a preset's style and size (size in mm, dpi for a PNG; untitled: no title, the axes take the room), with its data (.csv or .npy) and a .json of axes, units and provenance beside it; `paper` is a technical drawing of the scene, a plan or a vertical section at x or y = m metres",
        example: "figure periodogram tower 2 as paper-column to fig.pdf",
    },
    CommandDoc {
        name: "mass",
        usage: "mass <kg> at <x> <y> <z>",
        about: "add a point mass at rest (an edit)",
        example: "mass 10 at 3 0 1",
    },
    CommandDoc {
        name: "preset",
        usage: "preset <aion10|aice|file.ron>",
        about: "set the instrument to a preset (AICE's launch is derived, not kept), or to one of your own from a file of an instrument (an edit)",
        example: "preset aice",
    },
    CommandDoc {
        name: "launch",
        usage: "launch symmetric",
        about: "set the launch velocity to the one that brings the atoms back to where they started at 2T, g·T − v_kick/2, from the instrument's gravity, T, atom and kick number as they are now (an edit)",
        example: "launch symmetric",
    },
    CommandDoc {
        name: "compare",
        usage: "compare <aion10|aice|file.ron|off>",
        about: "read the same scene on another instrument as well: the plots draw both, and `signal … compared` answers for it",
        example: "compare aice",
    },
    CommandDoc {
        name: "run",
        usage: "run",
        about: "compute the signal again from nothing, dropping what was kept",
        example: "run",
    },
    CommandDoc {
        name: "signal",
        usage: "signal [tower] [gradiometer|lower|upper] [<from> <to>] [compared]",
        about: "a tower's signal, one line a shot: readout time, seconds, and phase, radians; all of the timeline, or the shots read out from one time to another",
        example: "signal 2 lower",
    },
    CommandDoc {
        name: "reading",
        usage: "reading [seconds]",
        about: "what every tower would read from a shot read out at a time (the playhead if none is given)",
        example: "reading 3.5",
    },
    CommandDoc { name: "undo", usage: "undo", about: "take back the last edit", example: "undo" },
    CommandDoc { name: "redo", usage: "redo", about: "reapply the edit last taken back", example: "redo" },
    CommandDoc {
        name: "select",
        usage: "select <tower N|body N|piece N|room|floor|world|none>",
        about: "select something, or nothing",
        example: "select tower 3",
    },
    CommandDoc {
        name: "seek",
        usage: "seek <seconds|start|end>",
        about: "move the playhead: to a time, to the start (0), or to the end (the scene's duration)",
        example: "seek 4.2",
    },
    CommandDoc {
        name: "view",
        usage: "view <iso|top|bottom|north|south|east|west|home> [@N]",
        about: "look from a named direction, or return to the pane's home camera",
        example: "view top",
    },
    CommandDoc {
        name: "proj",
        usage: "proj <persp|ortho|toggle> [@N]",
        about: "perspective or orthographic",
        example: "proj ortho",
    },
    CommandDoc {
        name: "style",
        usage: "style <shaded|flat|xray|wireframe|paper> [@N]",
        about: "the draw style",
        example: "style paper",
    },
    CommandDoc {
        name: "colour",
        usage: "colour <level|depth|mass|fill|height|distance|material|phase [tower]> [@N]",
        about: "what colours the leaves of voxel bodies; `material` is each leaf's material's colour, `phase` each leaf's share of a tower's ΔΦ (the legend is made from what is drawn)",
        example: "colour phase 1",
    },
    CommandDoc {
        name: "overlay",
        usage: "overlay <none | [leaves] [cut <level>] [tree [depth <a>..<b>] [fade deep|shallow] [faces] [alone]] [bands] [centroids] [audio-rays] [audio-probes] [fluid-slice] [fluid-volume] [fluid-streamlines] [fluid-surface] [fluid-octree] [octree|level|tower|ledger]> [@N]",
        about: "draw over voxel bodies: each leaf's bounds by level, the cut a level of detail would take, and the whole octree (every node from the root down, coloured by depth; `fade` makes one end faint, `faces` adds see-through faces in x-ray, `alone` hides the bodies' cubes); `bands` colours the world's clipmap by level; `centroids` marks each cut cell's piece's centroid; `fluid-slice`, `fluid-volume`, `fluid-streamlines`, `fluid-surface`, and `fluid-octree` toggle fluid overlays; over the world (once it is read), `octree` outlines the world's octree by level, `level` tints the world by level (and, in a tower's LOD view, outlines the blocks it reads below the chunk), `tower` and `ledger` outline a tower's LOD view's nodes by the tower that set them and by their share of its ledger",
        example: "overlay tree depth 0..4 fade deep",
    },
    CommandDoc {
        name: "fluid",
        usage: "fluid <off | mode <smooth|voxel> | field <theta|speed|pressure|vorticity|density|response|contribution|fill|levelset> | tower <N> | slice <on|off|x|y|z> [frac] [field] | volume <on|off|field|sigma S|steps N|slab|no-slab> | streamlines <on|off|x|y|z> [frac] [rake U [V]] [steps N] [dt T] [colour speed|theta] | surface [on|off] | octree [on|off]> [@N]",
        about: "configure fluid rendering mode (`smooth` or `voxel`), 2D axis-aligned slices, 3D volumetric ray marching (off in the data look), 3D RK4 velocity streamlines, 3D free-surface meshes, octree grid wireframe overlays, and tower response/contribution maps for a pane",
        example: "fluid slice y 0.5 theta",
    },
    CommandDoc {
        name: "draw",
        usage: "draw <voxels|fill|mesh|mesh-over-voxels|pieces> [@N]",
        about: "how bodies with a shape are drawn: their voxels coloured by the field; their voxels shaded by their exact fill (each boundary cell's clipped share of it, with a legend); their own triangles (a curved solid tessellated); the triangles inside the voxels' outlines; or each boundary cell as its exact clipped piece, shaded by its fill (a polyhedron or a mesh)",
        example: "draw fill",
    },
    CommandDoc {
        name: "lod-view",
        usage: "lod-view <camera | tower N | towers N M … | towers all> [@N]",
        about: "which levels of detail the world is drawn at: as the camera's screen-space error wants (the default); as tower N's read takes it (its cut: no new walk); or at the finest level any of several towers reads each region (their common refinement). Drawn once the world is read",
        example: "lod-view tower 1",
    },
    CommandDoc {
        name: "seams",
        usage: "seams <dither|off> [@N]",
        about: "how the world's rings of detail meet: cross-faded by an ordered dither over a band inside each finer ring, by the camera's place (no pop when a ring snaps), or cut at each ring's edge",
        example: "seams off",
    },
    CommandDoc {
        name: "lighting",
        usage: "lighting <data|beauty|scene> [@N]",
        about: "how a pane's world is lit: the data look (the default; colour maps reach the screen exactly as the legend says), the beauty look (the layers that make the world look good, which shift colours, so a pane that shows a colour map says so in a badge), or `scene`: the look the scene itself is saved with (`set look {\"emitter_light\": true}`)",
        example: "lighting beauty",
    },
    CommandDoc {
        name: "sky",
        usage: "sky <dawn|morning|midday|sunset|dusk|midnight|clear|cumulus|hazy|overcast|fog|storm|off|reset> | sky utc <YYYY-MM-DD> <HH:MM[:SS]> | sky site <lat> <lon> [elev] | sky clouds <off|c1|c2|dome> | sky fog <on|off|vis_m base_m scale_m> | sky glare <n> | sky wb <none|sun_zenith>",
        about: "edit the scene look's `look.sky_spec` (an edit: undo, redo and journal replay); refused with `SkyOnDataLook` when the scene uses the data look",
        example: "sky sunset",
    },
    CommandDoc {
        name: "section",
        usage: "section <off | x|y|z <metres>> [@N]",
        about: "a section plane square to an axis at a place along it (the world's frame): seen square-on (top, bottom, north, south, east, west) the bodies are cut to a 2-D section, the material filled by the colour field and empty where hollow, the tree overlay cut to its quadtree; from any other side the half nearer the camera is cut away",
        example: "section z 2.5",
    },
    CommandDoc {
        name: "show",
        usage: "show <scene|signal|periodogram|flight|cadence> [@N]",
        about: "what a pane shows: the scene, every tower's signal, the periodogram with the combs, the atoms' flights on absolute time, or the cadence's spectral window",
        example: "show signal",
    },
    CommandDoc {
        name: "span",
        usage: "span <from> <to>|all [@N]",
        about: "the stretch of a plot's horizontal axis a pane shows: seconds for the signal, hertz for the periodogram",
        example: "span 0 200",
    },
    CommandDoc {
        name: "periodogram",
        usage: "periodogram [tower] [gradiometer|lower|upper] [compared]",
        about: "the periodogram of a tower's signal: its largest peaks, and where each body's harmonics fold to",
        example: "periodogram 1",
    },
    CommandDoc {
        name: "cadence",
        usage: "cadence",
        about: "what the schedule is predicted to do: mean cycle, Nyquist, shots kept, each alias line and its height, the floor",
        example: "cadence",
    },
    CommandDoc {
        name: "window",
        usage: "window [tower] [to <hertz>]",
        about: "the spectral window of a tower's shots, |W|: its largest lines, one realisation for the scene's seed",
        example: "window 1 to 1.0",
    },
    CommandDoc {
        name: "panes",
        usage: "panes <1|2|4>",
        about: "split the figure into 1, 2 or 4 panes: short for `mosaic \"A\"`, `\"AB\"` and `\"AB;CD\"`",
        example: "panes 4",
    },
    CommandDoc {
        name: "mosaic",
        usage: "mosaic <\"AAB;CDB\" [cols <weights>] [rows <weights>] | even>",
        about: "arrange the figure as a mosaic of up to 12 viewports, as matplotlib's subplot_mosaic writes it: rows of one-letter labels (A to Z) separated by `;` and in quotes, a repeated label spanning cells (each label one rectangle); then a weight a column and a row if they are not all 1. Viewport N is the Nth label of the alphabet present; a viewport keeps its camera and what it shows with its label. `mosaic even` makes every weight 1",
        example: "mosaic \"AAB;CDB\" cols 2 1 1",
    },
    CommandDoc {
        name: "split",
        usage: "split <right|down> [@N]",
        about: "split a viewport in two: it keeps the left (or the top) half, and a new viewport with the first unused letter takes the other, starting as a copy of it (camera, style, what it shows). One `mosaic` command; a 13th viewport is refused",
        example: "split right",
    },
    CommandDoc {
        name: "close",
        usage: "close [@N]",
        about: "close a viewport: a neighbour that shares a whole edge with it grows into its place (left, else above, right, below); the others keep their cameras. The last viewport cannot be closed",
        example: "close",
    },
    CommandDoc {
        name: "swap",
        usage: "swap <N|label> <N|label>",
        about: "exchange the places of two viewports in the mosaic; each keeps its label, so its number, its camera and what it shows",
        example: "swap 1 3",
    },
    CommandDoc { name: "pane", usage: "pane <N>", about: "make pane N the active one", example: "pane 1" },
    CommandDoc {
        name: "orbit",
        usage: "orbit <yaw> <pitch> [@N]",
        about: "camera direction, degrees: yaw anticlockwise from east, pitch above the horizontal",
        example: "orbit -60 25",
    },
    CommandDoc {
        name: "zoom",
        usage: "zoom <metres> [@N]",
        about: "distance from the target to the camera",
        example: "zoom 18",
    },
    CommandDoc {
        name: "pan",
        usage: "pan <x> <y> <z> [@N]",
        about: "the point the camera looks at, metres",
        example: "pan 0 0 2.5",
    },
    CommandDoc {
        name: "get",
        usage: "get [path]",
        about: "the scene spec, or the part at a path such as array.towers[2].position",
        example: "get array.instrument",
    },
    CommandDoc {
        name: "ls",
        usage: "ls [path]",
        about: "what is inside a path: each field with its value, unit, kind, range and what it is",
        example: "ls array.instrument",
    },
    CommandDoc {
        name: "schema",
        usage: "schema [path]",
        about: "the JSON Schema of the scene spec, or of the field at a path",
        example: "schema bodies",
    },
    CommandDoc {
        name: "debug",
        usage: "debug list [--json] | debug show <id> [on|off] [@N] | debug dump <counters-id> [--json] [--limit <bytes>]",
        about: "the debug views and counter sets (ui/debug.ron): list them, switch a pane's overlay on or off or ask whether it is on, or read a counter set now (cav-debug/1 JSON, or at most 10 lines)",
        example: "debug list",
    },
    CommandDoc {
        name: "profile",
        usage: "profile start [counters|spans|detail] [frames <n>] [seconds <s>] | stop [save <file>] | status | summary [top <n>] | span <name> [frame <n>] | diff <a.json> <b.json>   (each but start and stop takes --json and --limit <bytes>)",
        about: "the profiler: record, stop, and read the last recording's summary (cav-profile/1), one span's tree, or two saved summaries compared; a client that has no profiler says so",
        example: "profile status",
    },
    CommandDoc { name: "stats", usage: "stats", about: "the engine's state at a glance", example: "stats" },
    CommandDoc {
        name: "camera",
        usage: "camera [<x> <y> <z> <yaw> <pitch> <distance>] [@N]",
        about: "a pane's view as data; with numbers, put the camera there in one step: the target (metres), yaw and pitch (degrees) and distance (metres)",
        example: "camera 0 0 2 -60 25 18",
    },
    CommandDoc {
        name: "log",
        usage: "log [count] [debug|info|warn|error] [text]",
        about: "the last entries of the event log",
        example: "log 5 info",
    },
    CommandDoc {
        name: "journal",
        usage: "journal [save <file.json> | restart]",
        about: "the commands applied so far, as JSON: a session that can be replayed (`cav replay <file>`); with `save`, written to a file; `restart` starts a new journal from the session as it stands (the way on once a journal has reached its size; the undo history starts again)",
        example: "journal",
    },
];

/// The console line that issues `command`. Pane-addressed commands carry `@N` unless they address
/// the active pane.
#[must_use]
pub fn describe(command: &Command, active_pane: usize) -> String {
    let at = |pane: usize| if pane == active_pane { String::new() } else { format!(" @{}", pane + 1) };
    match command {
        Command::Load(spec) => {
            // Only a library scene has a line that loads it again. A scene from a file is known
            // here by its contents alone, so the log says what it is rather than a line that
            // would load something else.
            let library =
                LIBRARY.iter().find(|s| s.name == spec.name).and_then(|s| SceneSpec::from_ron(s.ron).ok());
            if library.as_ref() == Some(&**spec) {
                format!("load {}", spec.name)
            } else {
                format!("load <the scene `{}`, not a library scene: load it from its file>", spec.name)
            }
        }
        Command::Set { path, value, .. } => format!("set {path} {value}"),
        Command::Insert { path, index: None, value } => format!("add {path} {value}"),
        Command::Insert { path, index: Some(at), value } => format!("add {path} {at} {value}"),
        Command::Remove { path } => format!("remove {path}"),
        Command::Folder(change) => {
            use cav_sim::{FolderEdit, FolderItem};
            match change {
                FolderEdit::New { name, within: None } => format!("folder new {}", quoted(name)),
                FolderEdit::New { name, within: Some(within) } => {
                    format!("folder new {} in {}", quoted(name), quoted(within))
                }
                FolderEdit::Move { items, to } => {
                    let items: Vec<String> = items
                        .iter()
                        .map(|item| match item {
                            FolderItem::Body(n) => format!("body {n}"),
                            FolderItem::Tower(n) => format!("tower {n}"),
                            FolderItem::Folder(label) => quoted(label),
                        })
                        .collect();
                    format!("folder move {} {}", items.join(" "), to.as_deref().map_or("none".into(), quoted))
                }
                FolderEdit::Rename { from, to } => format!("folder rename {} {}", quoted(from), quoted(to)),
                FolderEdit::Remove { name } => format!("folder remove {}", quoted(name)),
                FolderEdit::Duplicate { name } => format!("folder duplicate {}", quoted(name)),
            }
        }
        Command::Export { what: ExportKind::Scene, to } => format!("save {}", quoted(to)),
        Command::Export { what: ExportKind::Journal, to } => format!("journal save {}", quoted(to)),
        Command::Export { what: ExportKind::Bundle, to } => format!("export bundle {}", quoted(to)),
        Command::Export { what: ExportKind::Figure(figure), to } => {
            let mut line = format!("figure {}", figure.what.name());
            if let Some(view) = figure.paper {
                line.push_str(&format!(" {}", view.words()));
            }
            if let Some(tower) = figure.tower {
                line.push_str(&format!(" tower {tower}"));
            }
            if figure.channel != ChannelName::default() {
                line.push_str(&format!(" {}", figure.channel.name()));
            }
            if let Some([from, to]) = figure.span {
                line.push_str(&format!(" from {from} to {to}"));
            }
            line.push_str(&format!(" as {}", figure.preset));
            if let Some([width, height]) = figure.size_mm {
                line.push_str(&format!(" size {width}x{height}"));
            }
            if let Some(dpi) = figure.dpi {
                line.push_str(&format!(" dpi {dpi}"));
            }
            if !figure.title {
                line.push_str(" untitled");
            }
            line.push_str(&format!(" to {}", quoted(to)));
            if figure.what == crate::FigureKind::View {
                line.push_str(&at(figure.pane));
            }
            line
        }
        Command::Run { from: Stage::Forward } => "run".into(),
        Command::Compare(None) => "compare off".into(),
        Command::Compare(Some(instrument)) => {
            match cav_sim::presets::built_in().into_iter().find(|(_, _, preset)| preset == &**instrument) {
                Some((name, _, _)) => format!("compare {name}"),
                None => "compare <an instrument of your own: compare it from its file>".into(),
            }
        }
        Command::Seek(t) => format!("seek {t}"),
        Command::Select(None) => "select none".into(),
        Command::Select(Some(Target::Tower(n))) => format!("select tower {n}"),
        Command::Select(Some(Target::Room)) => "select room".into(),
        Command::Select(Some(Target::Floor)) => "select floor".into(),
        Command::Select(Some(Target::World)) => "select world".into(),
        Command::Select(Some(Target::WorldPiece(n))) => format!("select piece {n}"),
        Command::Select(Some(Target::Body(n))) => format!("select body {n}"),
        Command::Undo => "undo".into(),
        Command::Redo => "redo".into(),
        Command::View(view) => match *view {
            ViewCommand::Panes(n) => format!("panes {n}"),
            ViewCommand::Mosaic { ref layout, from: None } => format!("mosaic {}", layout.quoted()),
            ViewCommand::Mosaic { ref layout, from: Some(label) } => {
                format!("mosaic {} from {label}", layout.quoted())
            }
            ViewCommand::Activate(pane) => format!("pane {}", pane + 1),
            ViewCommand::Look { pane, view } => format!("view {}{}", view.name(), at(pane)),
            ViewCommand::Home { pane } => format!("view home{}", at(pane)),
            ViewCommand::Project { pane, projection } => {
                let word = if projection == Projection::Perspective { "persp" } else { "ortho" };
                format!("proj {word}{}", at(pane))
            }
            ViewCommand::Style { pane, style } => format!("style {}{}", style.name(), at(pane)),
            ViewCommand::Show { pane, content } => format!("show {}{}", content.name(), at(pane)),
            ViewCommand::Span { pane, span: None } => format!("span all{}", at(pane)),
            ViewCommand::Span { pane, span: Some([from, to]) } => format!("span {from} {to}{}", at(pane)),
            ViewCommand::Orbit { pane, yaw, pitch } => format!("orbit {yaw} {pitch}{}", at(pane)),
            ViewCommand::Zoom { pane, distance } => format!("zoom {distance}{}", at(pane)),
            ViewCommand::Pan { pane, target: [x, y, z] } => format!("pan {x} {y} {z}{}", at(pane)),
            ViewCommand::Camera { pane, target: [x, y, z], yaw, pitch, distance } => {
                format!("camera {x} {y} {z} {yaw} {pitch} {distance}{}", at(pane))
            }
            ViewCommand::Colour { pane, colour } => match colour.field {
                cav_sim::voxel_view::LeafField::Phase => {
                    format!("colour phase {}{}", colour.tower + 1, at(pane))
                }
                field => format!("colour {}{}", field.name(), at(pane)),
            },
            ViewCommand::Overlay { pane, overlay } => {
                let mut words = Vec::new();
                if overlay.leaves {
                    words.push("leaves".to_owned());
                }
                if let Some(level) = overlay.cut {
                    words.push(format!("cut {level}"));
                }
                if let Some(tree) = overlay.tree {
                    words.push("tree".to_owned());
                    match (tree.from, tree.to) {
                        (0, None) => {}
                        (from, None) => words.push(format!("depth {from}..")),
                        (from, Some(to)) => words.push(format!("depth {from}..{to}")),
                    }
                    if tree.fade != cav_sim::voxel_view::Fade::Off {
                        words.push(format!("fade {}", tree.fade.name()));
                    }
                    if tree.faces {
                        words.push("faces".to_owned());
                    }
                    if tree.alone {
                        words.push("alone".to_owned());
                    }
                }
                if overlay.bands {
                    words.push("bands".to_owned());
                }
                if overlay.centroids {
                    words.push("centroids".to_owned());
                }
                if !overlay.world.is_none() {
                    words.push(overlay.world.name().to_owned());
                }
                if overlay.audio_rays {
                    words.push("audio-rays".to_owned());
                }
                if overlay.audio_probes {
                    words.push("audio-probes".to_owned());
                }
                if overlay.fluid.slice.enabled {
                    words.push("fluid-slice".to_owned());
                }
                if overlay.fluid.volume.enabled {
                    words.push("fluid-volume".to_owned());
                }
                if overlay.fluid.streamlines.enabled {
                    words.push("fluid-streamlines".to_owned());
                }
                if overlay.fluid.free_surface {
                    words.push("fluid-surface".to_owned());
                }
                if overlay.fluid.octree_grid {
                    words.push("fluid-octree".to_owned());
                }
                if words.is_empty() {
                    words.push("none".to_owned());
                }
                format!("overlay {}{}", words.join(" "), at(pane))
            }
            ViewCommand::FluidVis { pane, fluid } => {
                if fluid == cav_sim::fluid_vis::FluidVisSpec::default() {
                    format!("fluid off{}", at(pane))
                } else {
                    let axis_word = |a: cav_sim::Axis| match a {
                        cav_sim::Axis::X => "x",
                        cav_sim::Axis::Y => "y",
                        cav_sim::Axis::Z => "z",
                    };
                    let on_off = |b: bool| if b { "on" } else { "off" };
                    let slab = if fluid.volume.uniform_slab { " slab" } else { "" };
                    let tower_clause =
                        if fluid.tower > 0 { format!("tower {} ", fluid.tower + 1) } else { String::new() };
                    let mode_clause =
                        if fluid.render_mode != cav_sim::fluid_vis::FluidRenderMode::Smooth {
                            format!("mode {} ", fluid.render_mode.name())
                        } else {
                            String::new()
                        };
                    let surface_clause = if fluid.free_surface { " surface on" } else { "" };
                    let octree_clause = if fluid.octree_grid { " octree on" } else { "" };
                    format!(
                        "fluid {tower_clause}{mode_clause}slice {} {} {} {} volume {} {} sigma {} steps {}{} streamlines {} {} {} rake {} {} steps {} dt {} colour {}{surface_clause}{octree_clause}{}",
                        on_off(fluid.slice.enabled),
                        axis_word(fluid.slice.axis),
                        fluid.slice.fraction,
                        fluid.slice.field.name(),
                        on_off(fluid.volume.enabled),
                        fluid.volume.field.name(),
                        fluid.volume.sigma,
                        fluid.volume.steps,
                        slab,
                        on_off(fluid.streamlines.enabled),
                        axis_word(fluid.streamlines.axis),
                        fluid.streamlines.fraction,
                        fluid.streamlines.rake_u,
                        fluid.streamlines.rake_v,
                        fluid.streamlines.max_steps,
                        fluid.streamlines.dt,
                        fluid.streamlines.colour_by.name(),
                        at(pane),
                    )
                }
            }
            ViewCommand::Draw { pane, draw } => format!("draw {}{}", draw.name(), at(pane)),
            ViewCommand::Seams { pane, seams } => format!("seams {}{}", seams.name(), at(pane)),
            ViewCommand::Lighting { pane, ref look } => {
                format!("lighting {}{}", look.as_deref().map_or("scene", |l| l.name()), at(pane))
            }
            ViewCommand::LodView { pane, ref view } => {
                use cav_sim::world::lod_view::LodView;
                let words = match view {
                    LodView::Camera => "camera".to_owned(),
                    LodView::Tower(n) => format!("tower {}", n + 1),
                    LodView::Towers(towers) => {
                        let list: Vec<String> = towers.iter().map(|n| (n + 1).to_string()).collect();
                        format!("towers {}", list.join(" "))
                    }
                };
                format!("lod-view {words}{}", at(pane))
            }
            ViewCommand::Hide { ref label, hidden } => {
                format!("{} {}", if hidden { "hide" } else { "unhide" }, quoted(label))
            }
            ViewCommand::Section { pane, section: None } => format!("section off{}", at(pane)),
            ViewCommand::Section { pane, section: Some(s) } => {
                let axis = match s.axis {
                    cav_sim::Axis::X => "x",
                    cav_sim::Axis::Y => "y",
                    cav_sim::Axis::Z => "z",
                };
                format!("section {axis} {}{}", s.offset, at(pane))
            }
        },
    }
}

/// A path as a console word: in double quotes when it has a space in it.
fn quoted(path: &str) -> String {
    if path.contains(char::is_whitespace) { format!("\"{path}\"") } else { path.to_owned() }
}

/// One caller-supplied word (a path, a span name) made safe to put in a console line: always in
/// double quotes, so a space, `--limit` or `;` in it stays inside the one word.
///
/// # Errors
/// A word with a double quote, a control character, or a trailing backslash (which would escape
/// the closing quote): none can be written as one word, so it is refused rather than spliced.
pub fn word(text: &str) -> Result<String, String> {
    if text.is_empty() {
        return Err("an empty name or path".into());
    }
    if text.contains('"') || text.chars().any(char::is_control) || text.ends_with('\\') {
        return Err(format!("`{text}` has a quote, a control character or a trailing backslash"));
    }
    Ok(format!("\"{text}\""))
}

/// Splits a console line into words. Double quotes keep what is between them together, so a path
/// with a space is one word: `load "C:/my scenes/pass.ron"`.
///
/// # Errors
/// A quote that is opened and not closed.
pub fn words(line: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut word = String::new();
    let (mut quoted, mut started) = (false, false);
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            // Inside quotes `\"` is a quote in the word, not the end of it. Nothing else is
            // escaped: a backslash is otherwise itself, as in a Windows path.
            '\\' if quoted && chars.peek() == Some(&'"') => {
                chars.next();
                word.push('"');
            }
            '"' => {
                quoted = !quoted;
                started = true;
            }
            c if c.is_whitespace() && !quoted => {
                if std::mem::take(&mut started) {
                    out.push(std::mem::take(&mut word));
                }
            }
            c => {
                word.push(c);
                started = true;
            }
        }
    }
    if quoted {
        return Err(format!("`{line}`: a `\"` is opened and never closed"));
    }
    if started {
        out.push(word);
    }
    Ok(out)
}

/// Splits a script into its statements: at `;` and at line breaks, except inside double quotes.
/// A statement that starts with `#` is a comment: it runs to the end of its line whatever it
/// holds (a `;`, a lone `"`), and is left out.
#[must_use]
pub fn statements(script: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut start, mut quoted) = (0, false);
    // Whether the statement being read has begun, and whether it began with `#`.
    let (mut begun, mut comment) = (false, false);
    // Whether the character before was a backslash that escapes this one.
    let mut escaped = false;
    for (at, c) in script.char_indices() {
        if !begun && !c.is_whitespace() {
            begun = true;
            comment = c == '#';
        }
        // Inside quotes a backslash takes the next character with it, as in JSON: `\"` does not
        // end the string and `\\` is one backslash. (It once did end it: over MCP,
        // `set name "a\"; get duration; set name \"b"` ran as three statements.)
        if quoted && !comment {
            if std::mem::take(&mut escaped) {
                continue;
            }
            if c == '\\' {
                escaped = true;
                continue;
            }
        }
        match c {
            '\n' if comment || !quoted => {
                if !comment {
                    out.push(&script[start..at]);
                }
                (start, quoted, begun, comment) = (at + 1, false, false, false);
            }
            _ if comment => {}
            '"' => quoted = !quoted,
            ';' if !quoted => {
                out.push(&script[start..at]);
                (start, begun) = (at + 1, false);
            }
            _ => {}
        }
    }
    if !comment {
        out.push(&script[start..]);
    }
    out.into_iter().map(str::trim).filter(|line| !line.is_empty()).collect()
}

/// The value `set` is given, as it was written: JSON, or a bare word taken as text, so that
/// `set name pass` needs no quotes. What begins as JSON's strings, lists and objects do (`"`,
/// `[`, `{`) must be JSON: a string with a quote missing is a mistake to be told about, not a
/// name with a quote in it.
///
/// # Errors
/// What is wrong with text that set out to be JSON.
pub fn value_of(text: &str) -> Result<serde_json::Value, String> {
    let text = text.trim();
    match serde_json::from_str(text) {
        Ok(value) => Ok(value),
        Err(why) if text.starts_with(['"', '[', '{']) => {
            Err(format!("`{text}` begins as JSON and is not JSON ({why}); a bare word needs no quotes"))
        }
        Err(_) => Ok(serde_json::Value::String(text.to_owned())),
    }
}

/// The usage line of a command, for error messages.
fn usage(name: &str) -> String {
    COMMANDS.iter().find(|c| c.name == name).map_or_else(String::new, |c| format!("usage: {}", c.usage))
}

/// The words after `import <file>`: `fit <m>` or `scale <f>`, `material <label>`, `pitch <m>`,
/// `at <x> <y> <z>`, each at most once, in any order.
fn import_options(words: &[&str]) -> Result<cav_sim::import::Options, String> {
    use cav_sim::import::{Options, Size};
    let mut options = Options { at: DEFAULT_PLACE, ..Options::default() };
    let mut rest = words;
    let positive = |word: &str, what: &str| -> Result<f64, String> {
        word.parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| format!("`{word}` is not a positive number ({what})"))
    };
    while let Some((&first, after)) = rest.split_first() {
        rest = match (first, after) {
            ("fit", [m, more @ ..]) => {
                options.size = Size::Fit(positive(m, "metres")?);
                more
            }
            ("scale", [f, more @ ..]) => {
                options.size = Size::Scale(positive(f, "metres per unit of the file")?);
                more
            }
            ("material", [label, more @ ..]) => {
                (*label).clone_into(&mut options.material);
                more
            }
            ("pitch", [m, more @ ..]) => {
                options.pitch = Some(positive(m, "metres")?);
                more
            }
            ("at", [x, y, z, more @ ..]) => {
                let n = |w: &str| w.parse::<f64>().map_err(|_| format!("`{w}` is not a number (metres)"));
                options.at = [n(x)?, n(y)?, n(z)?];
                more
            }
            _ => return Err(format!("`{first}` is not an option of import")),
        };
    }
    Ok(options)
}

fn number(word: &str, what: &str, command: &str) -> Result<f64, String> {
    word.parse::<f64>().map_err(|_| format!("`{word}` is not a number ({what}); {}", usage(command)))
}

/// `--json` and `--limit <bytes>` after a `debug dump` or a `profile` verb, in any order.
fn output_options(words: &[&str]) -> Result<(bool, Option<usize>), String> {
    let (mut json, mut limit) = (false, None);
    let mut rest = words;
    while let Some((&word, tail)) = rest.split_first() {
        match (word, tail) {
            ("--json", _) => {
                json = true;
                rest = tail;
            }
            ("--limit", [bytes, after @ ..]) => {
                limit =
                    Some(bytes.parse::<usize>().map_err(|_| format!("`{bytes}` is not a number of bytes"))?);
                rest = after;
            }
            (other, _) => return Err(format!("`{other}` is not an option here (--json, --limit <bytes>)")),
        }
    }
    Ok((json, limit))
}

/// The words after `profile`.
fn parse_profile(verb: &str, words: &[&str]) -> Result<ProfileRequest, String> {
    let count = |word: &str, what: &str| -> Result<u64, String> {
        word.parse::<u64>().map_err(|_| format!("`{word}` is not a whole number ({what})"))
    };
    match verb {
        "start" => {
            let (mut level, mut frames, mut seconds) = (ProfileLevel::Spans, None, None);
            let mut rest = words;
            while let Some((&word, tail)) = rest.split_first() {
                match (word, tail) {
                    (w, _) if ProfileLevel::parse(w).is_some() => {
                        level = ProfileLevel::parse(w).unwrap_or(level);
                        rest = tail;
                    }
                    ("frames", [n, after @ ..]) => {
                        frames = Some(u32::try_from(count(n, "frames")?).map_err(|_| "too many frames")?);
                        rest = after;
                    }
                    ("seconds", [s, after @ ..]) => {
                        let value: f64 =
                            s.parse().map_err(|_| format!("`{s}` is not a number of seconds"))?;
                        if !(value.is_finite() && value > 0.0) {
                            return Err(format!("`{s}` is not a positive number of seconds"));
                        }
                        seconds = Some(value);
                        rest = after;
                    }
                    (other, _) => return Err(format!("`{other}` does not belong after `profile start`")),
                }
            }
            Ok(ProfileRequest::Start { level, frames, seconds })
        }
        "stop" => match words {
            [] => Ok(ProfileRequest::Stop { save: None }),
            ["save", file] => Ok(ProfileRequest::Stop { save: Some((*file).to_owned()) }),
            _ => Err("`profile stop` takes `save <file>` or nothing".into()),
        },
        "status" => output_options(words).map(|(json, _)| ProfileRequest::Status { json }),
        "summary" => {
            let (mut top, mut rest_words) = (None, Vec::new());
            let mut rest = words;
            while let Some((&word, tail)) = rest.split_first() {
                if let ("top", [n, after @ ..]) = (word, tail) {
                    top = Some(usize::try_from(count(n, "spans")?).map_err(|_| "too many spans")?);
                    rest = after;
                } else {
                    rest_words.push(word);
                    rest = tail;
                }
            }
            let (json, limit) = output_options(&rest_words)?;
            Ok(ProfileRequest::Summary { json, top, limit })
        }
        "span" => {
            let Some((&name, mut rest)) = words.split_first() else {
                return Err("`profile span` needs a span's name (`docs/profile/spans.md`)".into());
            };
            let (mut frame, mut rest_words) = (None, Vec::new());
            while let Some((&word, tail)) = rest.split_first() {
                if let ("frame", [n, after @ ..]) = (word, tail) {
                    frame = Some(count(n, "a frame of the ring")?);
                    rest = after;
                } else {
                    rest_words.push(word);
                    rest = tail;
                }
            }
            let (json, limit) = output_options(&rest_words)?;
            Ok(ProfileRequest::Span { name: name.to_owned(), frame, json, limit })
        }
        "diff" => match words {
            [a, b, options @ ..] => {
                let (json, limit) = output_options(options)?;
                Ok(ProfileRequest::Diff { a: (*a).to_owned(), b: (*b).to_owned(), json, limit })
            }
            _ => Err("`profile diff` needs two summary files".into()),
        },
        other => {
            Err(format!("`{other}` is not a profile command (start, stop, status, summary, span, diff)"))
        }
    }
}

impl Engine {
    /// The edit that makes `tier` the scene's: `dynamics.tier`, or the whole `dynamics` group when
    /// the scene has none yet.
    fn set_tier(&self, tier: cav_sim::Tier) -> Request {
        let value = serde_json::to_value(tier).expect("a tier is JSON");
        if self.spec().dynamics.is_some() {
            Request::Do(Command::set("dynamics.tier", value))
        } else {
            Request::Do(Command::set("dynamics", serde_json::json!({ "tier": value })))
        }
    }

    /// Builds a `Command::Set` editing `look.sky_spec` (seeding from the active weather preset when
    /// `look.sky_spec` is currently `None`).
    fn set_sky(
        &self,
        mutate: impl FnOnce(&mut cav_sim::SkySpec) -> Result<(), String>,
    ) -> Result<Request, String> {
        let mut sky = cav_sim::SkySpec::seed_from_look(&self.spec().look);
        mutate(&mut sky)?;
        sky.validate("look.sky_spec")?;
        let value = serde_json::to_value(sky).expect("SkySpec is JSON");
        Ok(Request::Do(Command::set("look.sky_spec", value)))
    }

    /// Parses one console line against the current state (the active pane, `proj toggle`).
    /// Loading reads the library or the file here, so the command carries the scene itself and a
    /// journal replays without the file.
    ///
    /// # Errors
    /// What was expected instead.
    pub fn parse(&self, line: &str) -> Result<Request, String> {
        // `set` takes its value as it was written, quotes and all: the value is JSON, and a
        // body's motion or a label has strings in it. Every other line is words.
        if let Some(rest) = line.trim_start().strip_prefix("set")
            && rest.starts_with(char::is_whitespace)
            && let Some((path, value)) = rest.trim().split_once(char::is_whitespace)
        {
            return Ok(Request::Do(Command::set(path, value_of(value)?)));
        }
        // `add <starter> [at x y z]`: a starter by name (`cav_sim::starters`), put where it is
        // said, or beside the array.
        if let Some(rest) = line.trim_start().strip_prefix("add")
            && rest.starts_with(char::is_whitespace)
            && let Some(first) = rest.split_whitespace().next()
            && cav_sim::starters::find(first).is_some()
        {
            let words: Vec<&str> = rest.split_whitespace().collect();
            let at = match words.as_slice() {
                [_] => DEFAULT_PLACE,
                [_, "at", x, y, z] => {
                    [number(x, "metres", "add")?, number(y, "metres", "add")?, number(z, "metres", "add")?]
                }
                _ => return Err(format!("`{}`: {}", line.trim(), usage("add"))),
            };
            let (list, value) = cav_sim::starters::make(self.spec(), first, at)?;
            return Ok(Request::Do(Command::Insert { path: list.to_owned(), index: None, value }));
        }
        // `spawn <starter> at x y z [v vx vy vz] [spin wx wy wz]`: a live body from the playhead
        // (`cav_sim::live::spawn`, the one spec every surface makes).
        if let Some(rest) = line.trim_start().strip_prefix("spawn")
            && rest.starts_with(char::is_whitespace)
        {
            let words: Vec<&str> = rest.split_whitespace().collect();
            let wrong = || format!("`{}`: {}", line.trim(), usage("spawn"));
            let Some((&starter, mut rest)) = words.split_first() else { return Err(wrong()) };
            let mut triples: [Option<[f64; 3]>; 3] = [None; 3];
            let mut contact: Option<bool> = None;
            while let Some((&key, tail)) = rest.split_first() {
                // `contact` takes no numbers: it alone, or with `analytic` after it.
                if key == "contact" {
                    if contact.is_some() {
                        return Err(wrong());
                    }
                    let analytic = tail.first() == Some(&"analytic");
                    contact = Some(analytic);
                    rest = if analytic { &tail[1..] } else { tail };
                    continue;
                }
                let slot = match key {
                    "at" => 0,
                    "v" => 1,
                    "spin" => 2,
                    _ => return Err(wrong()),
                };
                let [x, y, z, tail @ ..] = tail else { return Err(wrong()) };
                if triples[slot].is_some() {
                    return Err(wrong());
                }
                triples[slot] = Some([
                    number(x, if slot == 2 { "radians per second" } else { "metres" }, "spawn")?,
                    number(y, if slot == 2 { "radians per second" } else { "metres" }, "spawn")?,
                    number(z, if slot == 2 { "radians per second" } else { "metres" }, "spawn")?,
                ]);
                rest = tail;
            }
            let [at, velocity, spin] = triples;
            let (list, value) = match contact {
                None => cav_sim::live::spawn(
                    self.spec(),
                    starter,
                    at.unwrap_or(DEFAULT_PLACE),
                    velocity.unwrap_or([0.0; 3]),
                    spin.unwrap_or([0.0; 3]),
                    self.time(),
                )?,
                Some(analytic) => cav_sim::dynamics::spawn_with_contact(
                    self.spec(),
                    starter,
                    at.unwrap_or(DEFAULT_PLACE),
                    velocity.unwrap_or([0.0; 3]),
                    spin.unwrap_or([0.0; 3]),
                    self.time(),
                    analytic,
                )?,
            };
            return Ok(Request::Do(Command::Insert { path: list.to_owned(), index: None, value }));
        }
        // `add` too: a list, an index if there is one, and the item as it was written.
        if let Some(rest) = line.trim_start().strip_prefix("add")
            && rest.starts_with(char::is_whitespace)
            && let Some((list, rest)) = rest.trim().split_once(char::is_whitespace)
        {
            let rest = rest.trim();
            let (index, text) = match rest.split_once(char::is_whitespace) {
                Some((first, item)) if first.parse::<usize>().is_ok() => (first.parse().ok(), item.trim()),
                _ => (None, rest),
            };
            let value = serde_json::from_str(text)
                .map_err(|e| format!("`{text}` is not JSON ({e}); {}", usage("add")))?;
            return Ok(Request::Do(Command::Insert { path: list.to_owned(), index, value }));
        }
        let owned = words(line)?;
        let mut words: Vec<&str> = owned.iter().map(String::as_str).collect();
        let Some(&name) = words.first() else {
            return Err("an empty line; try `help`".into());
        };
        // A trailing `@N` addresses pane N (from 1), and `@A` the viewport labelled A in the
        // mosaic; otherwise the active pane.
        let mut pane = self.active_pane();
        if let Some(n) = words.last().and_then(|w| w.strip_prefix('@')) {
            pane = match n.parse::<usize>() {
                Ok(n) => n.checked_sub(1).ok_or("panes are counted from 1")?,
                Err(_) => {
                    let mut letters = n.chars();
                    match (letters.next(), letters.next()) {
                        (Some(label), None) if label.is_ascii_uppercase() => {
                            self.mosaic().number(label).ok_or_else(|| {
                                format!(
                                    "`@{label}`: there is no viewport {label}; the figure is {}",
                                    self.mosaic().quoted()
                                )
                            })?
                        }
                        _ => {
                            return Err(format!(
                                "`@{n}`: a pane is addressed as @1, @2, … or by its letter, @A, @B, …"
                            ));
                        }
                    }
                }
            };
            words.pop();
        }
        // `compared` at the end of a signal or a periodogram asks for the comparison's.
        let compared = matches!(name, "signal" | "periodogram") && words.last() == Some(&"compared");
        if compared {
            words.pop();
        }
        let args = &words[1..];
        let wrong = || format!("`{line}`: {}", usage(name));
        let view = |change: ViewCommand| Ok(Request::Do(Command::View(change)));
        match (name, args) {
            ("help", []) => Ok(Request::Help(None)),
            ("help", [topic]) => Ok(Request::Help(Some((*topic).to_owned()))),
            ("scenes", []) => Ok(Request::Scenes),
            ("push", [body, x, y, z]) => {
                let impulse = [
                    number(x, "newton seconds", name)?,
                    number(y, "newton seconds", name)?,
                    number(z, "newton seconds", name)?,
                ];
                let (path, value) = cav_sim::dynamics::push(self.spec(), body, impulse, self.time())?;
                Ok(Request::Do(Command::set(&path, value)))
            }
            ("dynamics", ["tier", tier @ ("preview" | "standard" | "reference")]) => {
                let tier = match *tier {
                    "preview" => cav_sim::Tier::Preview,
                    "standard" => cav_sim::Tier::Standard,
                    _ => cav_sim::Tier::Reference,
                };
                Ok(self.set_tier(tier))
            }
            ("dynamics", ["tier", "custom", frame_log2, substeps]) => {
                let whole = |word: &str, what: &str| {
                    word.parse::<u32>().map_err(|_| {
                        format!("`{word}` is not a whole number ({what}); {}", usage("dynamics"))
                    })
                };
                let tier = cav_sim::Tier::Custom {
                    frame_log2: whole(frame_log2, "the frame is 2^-n seconds")?,
                    substeps: whole(substeps, "substeps in a frame")?,
                };
                tier.validate("dynamics.tier").map_err(|e| e.0)?;
                Ok(self.set_tier(tier))
            }
            ("load", [scene]) => {
                cav_sim::load(scene).map(|spec| Request::Do(Command::load(spec))).map_err(|e| e.0)
            }
            ("mass", [kg, "at", x, y, z]) => {
                let position =
                    [number(x, "metres", name)?, number(y, "metres", name)?, number(z, "metres", name)?];
                // The first label of the form `mass N` that no body has yet.
                let taken = |label: &str| self.spec().bodies.iter().any(|b| b.label == label);
                let label = (1..).map(|n| format!("mass {n}")).find(|l| !taken(l)).expect("a free label");
                let body = cav_sim::BodySpec::point(&label, number(kg, "kilograms", name)?, position);
                let value = serde_json::to_value(body).expect("a body is JSON");
                Ok(Request::Do(Command::Insert { path: "bodies".into(), index: None, value }))
            }
            ("remove", [path]) => Ok(Request::Do(Command::Remove { path: (*path).to_owned() })),
            ("events", []) => Ok(Request::Events),
            ("probe", [x, y, z]) => Ok(Request::Probe([
                number(x, "metres", name)?,
                number(y, "metres", name)?,
                number(z, "metres", name)?,
            ])),
            ("import", [file, options @ ..]) => {
                let options =
                    import_options(options).map_err(|why| format!("`{line}`: {why}; {}", usage(name)))?;
                // A dropped file first (a page's only way in), then the path, natively.
                let (bytes, path) = match self.dropped(file) {
                    Some(bytes) => (bytes.to_vec(), None),
                    None => {
                        let bytes = crate::files::read(
                            std::path::Path::new(file),
                            cav_core::voxel::mesh::MAX_MESH_BYTES,
                        )
                        .map_err(|e| {
                            format!(
                                "{file}: not a file dropped on the window, and not one that can be read ({e})"
                            )
                        })?;
                        (bytes, Some(*file))
                    }
                };
                let body = cav_sim::import::body(self.spec(), file, &bytes, path, &options)?;
                let value = serde_json::to_value(body).expect("a body is JSON");
                Ok(Request::Do(Command::Insert { path: "bodies".into(), index: None, value }))
            }
            ("duplicate", [path]) => {
                let (list, value) = cav_sim::starters::duplicate(self.spec(), path)?;
                Ok(Request::Do(Command::Insert { path: list.to_owned(), index: None, value }))
            }
            ("folder", [verb, rest @ ..]) => {
                use cav_sim::{FolderEdit, FolderItem};
                let owned = |word: &&str| (*word).to_owned();
                let change = match (*verb, rest) {
                    ("new", [new]) => FolderEdit::New { name: owned(new), within: None },
                    ("new", [new, "in", within]) => {
                        FolderEdit::New { name: owned(new), within: Some(owned(within)) }
                    }
                    ("move", [items @ .., to]) if !items.is_empty() => {
                        // `body N` and `tower N` are a body and a tower as on screen; any other
                        // word is a folder's label.
                        let mut moved = Vec::new();
                        let mut words = items.iter().peekable();
                        while let Some(word) = words.next() {
                            let number = words.peek().and_then(|n| n.parse::<usize>().ok());
                            match (*word, number) {
                                ("body", Some(n)) => moved.push(FolderItem::Body(n)),
                                ("tower", Some(n)) => moved.push(FolderItem::Tower(n)),
                                _ => {
                                    moved.push(FolderItem::Folder(owned(word)));
                                    continue;
                                }
                            }
                            words.next();
                        }
                        let to = (!to.eq_ignore_ascii_case("none")).then(|| owned(to));
                        FolderEdit::Move { items: moved, to }
                    }
                    ("rename", [from, to]) => FolderEdit::Rename { from: owned(from), to: owned(to) },
                    ("remove", [gone]) => FolderEdit::Remove { name: owned(gone) },
                    ("duplicate", [copied]) => FolderEdit::Duplicate { name: owned(copied) },
                    _ => return Err(wrong()),
                };
                Ok(Request::Do(Command::Folder(change)))
            }
            ("save", [file]) => {
                Ok(Request::Do(Command::Export { what: ExportKind::Scene, to: (*file).to_owned() }))
            }
            ("export", ["bundle", directory]) => {
                Ok(Request::Do(Command::Export { what: ExportKind::Bundle, to: (*directory).to_owned() }))
            }
            ("figure", [kind, options @ ..]) => {
                let kind = crate::FigureKind::parse(kind)
                    .ok_or_else(|| format!("`{kind}` is not something a figure shows; {}", usage(name)))?;
                self.parse_figure(kind, options, pane).map(|(figure, to)| {
                    Request::Do(Command::Export { what: ExportKind::Figure(Box::new(figure)), to })
                })
            }
            ("journal", ["save", file]) => {
                Ok(Request::Do(Command::Export { what: ExportKind::Journal, to: (*file).to_owned() }))
            }
            ("run", []) => Ok(Request::Do(Command::Run { from: Stage::Forward })),
            ("preset", [which]) => {
                let instrument = cav_sim::presets::load(which).map_err(|e| e.0)?;
                let value = serde_json::to_value(instrument).expect("an instrument is JSON");
                Ok(Request::Do(Command::set("array.instrument", value)))
            }
            ("launch", ["symmetric"]) => {
                let launch = cav_sim::presets::symmetric_launch(&self.spec().array.instrument);
                Ok(Request::Do(Command::set("array.instrument.launch_velocity", serde_json::json!(launch))))
            }
            ("compare", ["off"]) => Ok(Request::Do(Command::Compare(None))),
            ("compare", [which]) => {
                let instrument = cav_sim::presets::load(which).map_err(|e| e.0)?;
                Ok(Request::Do(Command::Compare(Some(Box::new(instrument)))))
            }
            ("signal", args) if args.len() <= 4 => {
                let (mut tower, mut channel) = (self.selected_tower().unwrap_or(1), ChannelName::default());
                // The words before a span are a tower and a channel, in either order; a span is
                // the last two words when there are more words than those can be, or when the
                // last word is not a whole number.
                let spanned = args.len() >= 2
                    && args[args.len() - 2..].iter().all(|word| word.parse::<f64>().is_ok())
                    && (args.len() > 2 || args[1].parse::<usize>().is_err());
                let (names, span) = if spanned {
                    let (names, ends) = args.split_at(args.len() - 2);
                    (names, Some([number(ends[0], "seconds", name)?, number(ends[1], "seconds", name)?]))
                } else {
                    (args, None)
                };
                for &arg in names {
                    match (arg.parse::<usize>(), ChannelName::parse(arg)) {
                        (Ok(n), _) => tower = n,
                        (_, Some(named)) => channel = named,
                        _ => {
                            return Err(format!(
                                "`{arg}` is neither a tower number nor a channel; {}",
                                usage(name)
                            ));
                        }
                    }
                }
                Ok(Request::Ask(Query::Signal { tower, channel, span, compared }))
            }
            ("reading", []) => Ok(Request::Ask(Query::Reading(None))),
            ("reading", [t]) => {
                Ok(Request::Ask(Query::Reading(Some(Time::from_seconds(number(t, "seconds", name)?)))))
            }
            ("undo", []) => Ok(Request::Do(Command::Undo)),
            ("redo", []) => Ok(Request::Do(Command::Redo)),
            ("select", ["none"]) => Ok(Request::Do(Command::Select(None))),
            ("select", ["room"]) => Ok(Request::Do(Command::Select(Some(Target::Room)))),
            ("select", ["floor"]) => Ok(Request::Do(Command::Select(Some(Target::Floor)))),
            ("select", ["world"]) => Ok(Request::Do(Command::Select(Some(Target::World)))),
            ("select", ["piece", n]) | ("select", ["world", "piece", n]) => {
                let n = n.parse().map_err(|_| format!("`{n}` is not a piece number; {}", usage(name)))?;
                Ok(Request::Do(Command::Select(Some(Target::WorldPiece(n)))))
            }
            ("select", ["body", n]) => {
                let n = n.parse().map_err(|_| format!("`{n}` is not a body number; {}", usage(name)))?;
                Ok(Request::Do(Command::Select(Some(Target::Body(n)))))
            }
            ("select", ["tower", n]) => {
                let n = n.parse().map_err(|_| format!("`{n}` is not a tower number; {}", usage(name)))?;
                Ok(Request::Do(Command::Select(Some(Target::Tower(n)))))
            }
            // `start` and `end` are read here, against the scene as it is: the command (and the
            // journal's line) is the seek to that time.
            ("seek", ["start"]) => Ok(Request::Do(Command::Seek(Time::ZERO))),
            ("seek", ["end"]) => Ok(Request::Do(Command::Seek(Time::from_seconds(self.spec().duration)))),
            ("seek", [t]) => Ok(Request::Do(Command::Seek(Time::from_seconds(number(t, "seconds", name)?)))),
            ("view", ["home"]) => view(ViewCommand::Home { pane }),
            ("view", [direction]) => match NamedView::parse(direction) {
                Some(named) => view(ViewCommand::Look { pane, view: named }),
                None => Err(format!("`{direction}` is not a view; {}", usage(name))),
            },
            ("proj", [word]) => {
                let projection = match *word {
                    "persp" | "perspective" => Projection::Perspective,
                    "ortho" | "orthographic" => Projection::Orthographic,
                    "toggle" => match self.view(pane.min(crate::MAX_PANES - 1)).projection {
                        Projection::Perspective => Projection::Orthographic,
                        Projection::Orthographic => Projection::Perspective,
                    },
                    other => return Err(format!("`{other}` is not a projection; {}", usage(name))),
                };
                view(ViewCommand::Project { pane, projection })
            }
            ("style", [word]) => match DrawStyle::parse(word) {
                Some(style) => view(ViewCommand::Style { pane, style }),
                None => Err(format!("`{word}` is not a draw style; {}", usage(name))),
            },
            ("colour" | "color", [word, rest @ ..]) if rest.len() <= 1 => {
                use cav_sim::voxel_view::{Colouring, LeafField};
                let field = LeafField::parse(word)
                    .ok_or_else(|| format!("`{word}` is not a field; {}", usage(name)))?;
                let tower = match rest {
                    [] => 0,
                    [n] if field == LeafField::Phase => match n.parse::<usize>() {
                        Ok(n) if n >= 1 => n - 1,
                        _ => return Err(format!("`{n}` is not a tower number; {}", usage(name))),
                    },
                    _ => return Err(format!("only `phase` takes a tower; {}", usage(name))),
                };
                view(ViewCommand::Colour { pane, colour: Colouring { field, tower } })
            }
            ("overlay", words) if !words.is_empty() => {
                use cav_sim::voxel_view::{Fade, TreeOverlay};
                let mut overlay = cav_sim::voxel_view::Overlay::default();
                let mut rest = words;
                while let Some((first, after)) = rest.split_first() {
                    match (*first, after) {
                        ("none", []) if words.len() == 1 => {}
                        ("leaves", _) => overlay.leaves = true,
                        ("bands", _) => overlay.bands = true,
                        ("centroids", _) => overlay.centroids = true,
                        ("audio-rays", _) => overlay.audio_rays = true,
                        ("audio-probes", _) => overlay.audio_probes = true,
                        ("fluid-slice", _) => overlay.fluid.slice.enabled = true,
                        ("fluid-volume", _) => overlay.fluid.volume.enabled = true,
                        ("fluid-streamlines", _) => overlay.fluid.streamlines.enabled = true,
                        ("fluid-surface", _) => overlay.fluid.free_surface = true,
                        ("fluid-octree", _) => overlay.fluid.octree_grid = true,
                        ("octree" | "level" | "tower" | "ledger", _) => {
                            overlay.world =
                                cav_sim::world::lod_view::WorldOverlay::parse(first).unwrap_or_default();
                        }
                        ("tree", _) => overlay.tree = Some(overlay.tree.unwrap_or_default()),
                        ("depth" | "fade" | "faces" | "alone", _) if overlay.tree.is_none() => {
                            return Err(format!("`{first}` follows `tree`; {}", usage(name)));
                        }
                        ("faces", _) => overlay.tree = overlay.tree.map(|t| TreeOverlay { faces: true, ..t }),
                        ("alone", _) => overlay.tree = overlay.tree.map(|t| TreeOverlay { alone: true, ..t }),
                        ("fade", [word, ..]) => {
                            let fade = Fade::parse(word).ok_or_else(|| {
                                format!("`{word}` is not a fade (off, deep or shallow); {}", usage(name))
                            })?;
                            overlay.tree = overlay.tree.map(|t| TreeOverlay { fade, ..t });
                            rest = &after[1..];
                            continue;
                        }
                        ("depth", [range, ..]) => {
                            let depth = |text: &str| {
                                text.parse::<u8>().ok().filter(|d| *d <= 32).ok_or_else(|| {
                                    format!(
                                        "`{range}` is not a depth or a range of depths (0..3, 4..); {}",
                                        usage(name)
                                    )
                                })
                            };
                            let (from, to) = match range.split_once("..") {
                                Some((from, "")) => (depth(from)?, None),
                                Some((from, to)) => (depth(from)?, Some(depth(to)?)),
                                None => (depth(range)?, Some(depth(range)?)),
                            };
                            if to.is_some_and(|to| to < from) {
                                return Err(format!("`{range}` runs backwards; {}", usage(name)));
                            }
                            overlay.tree = overlay.tree.map(|t| TreeOverlay { from, to, ..t });
                            rest = &after[1..];
                            continue;
                        }
                        ("cut", [level, ..]) => {
                            let level: u8 = level.parse().ok().filter(|l| *l <= 10).ok_or_else(|| {
                                format!("`{level}` is not a level from 0 to 10; {}", usage(name))
                            })?;
                            overlay.cut = Some(level);
                            rest = &after[1..];
                            continue;
                        }
                        (other, _) => return Err(format!("`{other}` is not an overlay; {}", usage(name))),
                    }
                    rest = after;
                }
                view(ViewCommand::Overlay { pane, overlay })
            }
            ("fluid", words) if !words.is_empty() => {
                let fluid =
                    parse_fluid_command(self.view(pane.min(crate::MAX_PANES - 1)).overlay.fluid, words)
                        .map_err(|why| format!("{why}; {}", usage(name)))?;
                view(ViewCommand::FluidVis { pane, fluid })
            }
            ("hide" | "unhide", [label]) => {
                if !self.spec().bodies.iter().any(|b| b.label == *label) {
                    return Err(format!("`{label}` is not a body of the scene; {}", usage(name)));
                }
                view(ViewCommand::Hide { label: (*label).to_owned(), hidden: name == "hide" })
            }
            ("lod-view", ["camera"]) => {
                view(ViewCommand::LodView { pane, view: cav_sim::world::lod_view::LodView::Camera })
            }
            ("lod-view", ["tower", n]) => match n.parse::<usize>() {
                Ok(n) if n >= 1 && n <= self.spec().array.towers.len() => {
                    view(ViewCommand::LodView { pane, view: cav_sim::world::lod_view::LodView::Tower(n - 1) })
                }
                _ => Err(format!("`{n}` is not a tower of the scene; {}", usage(name))),
            },
            ("lod-view", ["towers", rest @ ..]) if !rest.is_empty() => {
                use cav_sim::world::lod_view::{LodView, MAX_LOD_TOWERS};
                let count = self.spec().array.towers.len();
                let mut towers: Vec<usize> = if rest == ["all"] {
                    (0..count).collect()
                } else {
                    rest.iter()
                        .map(|w| match w.parse::<usize>() {
                            Ok(n) if n >= 1 && n <= count => Ok(n - 1),
                            _ => Err(format!("`{w}` is not a tower of the scene; {}", usage(name))),
                        })
                        .collect::<Result<_, _>>()?
                };
                towers.sort_unstable();
                towers.dedup();
                if towers.is_empty() || towers.len() > MAX_LOD_TOWERS {
                    return Err(format!("from 1 to {MAX_LOD_TOWERS} towers; {}", usage(name)));
                }
                view(ViewCommand::LodView { pane, view: LodView::Towers(towers) })
            }
            ("seams", [word]) => match cav_sim::world::clipmap::Seams::parse(word) {
                Some(seams) => view(ViewCommand::Seams { pane, seams }),
                None => Err(format!("`{word}` is not a way to draw seams; {}", usage(name))),
            },
            ("lighting", ["scene"]) => view(ViewCommand::Lighting { pane, look: None }),
            ("lighting", [word]) => match cav_sim::look::LookSpec::parse(word) {
                Some(look) => view(ViewCommand::Lighting { pane, look: Some(Box::new(look)) }),
                None => Err(format!("`{word}` is not a look (data, beauty or scene); {}", usage(name))),
            },
            ("sky", ["off"]) => Ok(Request::Do(Command::set("look.sky_spec", serde_json::Value::Null))),
            ("sky", ["reset"]) => {
                let value = serde_json::to_value(cav_sim::SkySpec::default()).expect("SkySpec is JSON");
                Ok(Request::Do(Command::set("look.sky_spec", value)))
            }
            ("sky", [word]) => {
                if let Some(tod) = cav_sim::TimeOfDayPreset::parse(word) {
                    self.set_sky(|sky| {
                        *sky = sky.with_tod(tod);
                        Ok(())
                    })
                } else if let Some(preset) = cav_sim::weather::WeatherPreset::parse(word) {
                    self.set_sky(|sky| {
                        *sky = sky.with_weather_preset(preset);
                        Ok(())
                    })
                } else {
                    Err(format!("`{word}` is not a sky time-of-day or weather preset; {}", usage(name)))
                }
            }
            ("sky", ["tod", word]) => {
                let tod = cav_sim::TimeOfDayPreset::parse(word)
                    .ok_or_else(|| format!("`{word}` is not a time-of-day preset; {}", usage(name)))?;
                self.set_sky(|sky| {
                    *sky = sky.with_tod(tod);
                    Ok(())
                })
            }
            ("sky", ["weather", word]) => {
                let preset = cav_sim::weather::WeatherPreset::parse(word)
                    .ok_or_else(|| format!("`{word}` is not a weather preset; {}", usage(name)))?;
                self.set_sky(|sky| {
                    *sky = sky.with_weather_preset(preset);
                    Ok(())
                })
            }
            ("sky", ["clouds", word]) => {
                let rung = cav_sim::CloudRungSpec::parse(word).ok_or_else(|| {
                    format!("`{word}` is not a cloud rung (off, c1, c2, dome); {}", usage(name))
                })?;
                self.set_sky(|sky| {
                    sky.cloud_rung = rung;
                    Ok(())
                })
            }
            ("sky", ["fog", "on"]) => self.set_sky(|sky| {
                if sky.weather.height_fog.is_none() {
                    sky.weather.height_fog = Some(cav_sim::HeightFogSpec::default());
                }
                Ok(())
            }),
            ("sky", ["fog", "off"]) => self.set_sky(|sky| {
                sky.weather.height_fog = None;
                Ok(())
            }),
            ("sky", ["fog", vis, base, scale]) => {
                let visibility_m = number(vis, "fog visibility", name)?;
                let base_altitude_m = number(base, "fog base altitude", name)?;
                let height_scale_m = number(scale, "fog height scale", name)?;
                self.set_sky(|sky| {
                    let prev = sky.weather.height_fog.unwrap_or_default();
                    sky.weather.height_fog = Some(cav_sim::HeightFogSpec {
                        visibility_m,
                        base_altitude_m,
                        height_scale_m,
                        ..prev
                    });
                    Ok(())
                })
            }
            ("sky", ["glare", val]) => {
                let glare = number(val, "sun glare", name)? as f32;
                self.set_sky(|sky| {
                    sky.sun_glare = glare;
                    Ok(())
                })
            }
            ("sky", ["wb", word]) => {
                let wb = match word.trim().to_ascii_lowercase().as_str() {
                    "none" | "off" => cav_sim::look::WhiteBalanceSpec::None,
                    "sun_zenith" | "sunzenith" | "daylight" => cav_sim::look::WhiteBalanceSpec::SunZenith,
                    _ => {
                        return Err(format!(
                            "`{word}` is not a white balance mode (none, sun_zenith); {}",
                            usage(name)
                        ));
                    }
                };
                self.set_sky(|sky| {
                    sky.white_balance = wb;
                    Ok(())
                })
            }
            ("sky", ["utc", date_str, time_str]) => {
                let mut dp = date_str.split('-');
                let (Some(y), Some(m), Some(d), None) = (dp.next(), dp.next(), dp.next(), dp.next()) else {
                    return Err(format!("`{date_str}` is not YYYY-MM-DD; {}", usage(name)));
                };
                let year = y.parse::<i32>().map_err(|_| format!("`{y}` is not a year; {}", usage(name)))?;
                let month = m.parse::<u8>().map_err(|_| format!("`{m}` is not a month; {}", usage(name)))?;
                let day = d.parse::<u8>().map_err(|_| format!("`{d}` is not a day; {}", usage(name)))?;
                let mut tp = time_str.split(':');
                let (Some(h), Some(min), sec_opt, None) = (tp.next(), tp.next(), tp.next(), tp.next()) else {
                    return Err(format!("`{time_str}` is not HH:MM[:SS]; {}", usage(name)));
                };
                let hour = h.parse::<u8>().map_err(|_| format!("`{h}` is not an hour; {}", usage(name)))?;
                let minute =
                    min.parse::<u8>().map_err(|_| format!("`{min}` is not a minute; {}", usage(name)))?;
                let second = match sec_opt {
                    Some(s) => {
                        s.parse::<f64>().map_err(|_| format!("`{s}` is not seconds; {}", usage(name)))?
                    }
                    None => 0.0,
                };
                self.set_sky(|sky| {
                    sky.tod = cav_sim::TimeOfDayPreset::Custom;
                    sky.date = cav_sim::SkyDateSpec { year, month, day };
                    sky.time = cav_sim::SkyTimeSpec { hour, minute, second };
                    sky.preserve_solar = false;
                    Ok(())
                })
            }
            ("sky", ["site", lat, lon]) => {
                let lat = number(lat, "latitude degrees", name)?;
                let lon = number(lon, "longitude degrees", name)?;
                self.set_sky(|sky| {
                    sky.site.latitude_deg = lat;
                    sky.site.longitude_deg = lon;
                    sky.preserve_solar = false;
                    Ok(())
                })
            }
            ("sky", ["site", lat, lon, elev]) => {
                let lat = number(lat, "latitude degrees", name)?;
                let lon = number(lon, "longitude degrees", name)?;
                let elev = number(elev, "elevation metres", name)?;
                self.set_sky(|sky| {
                    sky.site = cav_sim::SiteSpec { latitude_deg: lat, longitude_deg: lon, elevation_m: elev };
                    sky.preserve_solar = false;
                    Ok(())
                })
            }
            ("draw", [word]) => match cav_sim::body_draw::BodyDraw::parse(word) {
                Some(draw) => view(ViewCommand::Draw { pane, draw }),
                None => Err(format!("`{word}` is not a draw mode; {}", usage(name))),
            },
            ("section", ["off"]) => view(ViewCommand::Section { pane, section: None }),
            ("section", [axis, offset]) => {
                let axis = match *axis {
                    "x" => cav_sim::Axis::X,
                    "y" => cav_sim::Axis::Y,
                    "z" => cav_sim::Axis::Z,
                    other => return Err(format!("`{other}` is not an axis (x, y or z); {}", usage(name))),
                };
                let offset = number(offset, "the plane's place", name)?;
                if !offset.is_finite() || offset.abs() > 1.0e7 {
                    return Err(format!("{offset} m is further than 1e7 m; {}", usage(name)));
                }
                view(ViewCommand::Section {
                    pane,
                    section: Some(cav_sim::voxel_view::Section { axis, offset }),
                })
            }
            ("span", ["all"]) => view(ViewCommand::Span { pane, span: None }),
            ("span", [from, to]) => {
                let span = [number(from, "the start", name)?, number(to, "the end", name)?];
                view(ViewCommand::Span { pane, span: Some(span) })
            }
            ("show", [word]) => match PaneContent::parse(word) {
                Some(content) => view(ViewCommand::Show { pane, content }),
                None => Err(format!("`{word}` is not something a pane shows; {}", usage(name))),
            },
            ("periodogram", args) if args.len() <= 2 => {
                let (mut tower, mut channel) = (self.selected_tower().unwrap_or(1), ChannelName::default());
                for &arg in args {
                    match (arg.parse::<usize>(), ChannelName::parse(arg)) {
                        (Ok(n), _) => tower = n,
                        (_, Some(named)) => channel = named,
                        _ => {
                            return Err(format!(
                                "`{arg}` is neither a tower number nor a channel; {}",
                                usage(name)
                            ));
                        }
                    }
                }
                Ok(Request::Ask(Query::Periodogram { tower, channel, compared }))
            }
            ("mosaic", ["even"]) => view(ViewCommand::Mosaic { layout: self.mosaic().even(), from: None }),
            ("mosaic", [written @ .., "from", label]) if !written.is_empty() => {
                let mut letters = label.chars();
                match (letters.next(), letters.next()) {
                    (Some(from), None) => view(ViewCommand::Mosaic {
                        layout: Mosaic::parse(&written.join(" "))?,
                        from: Some(from),
                    }),
                    _ => Err(format!("`{label}` is not a viewport's label (one letter)")),
                }
            }
            ("mosaic", written) if !written.is_empty() => {
                view(ViewCommand::Mosaic { layout: Mosaic::parse(&written.join(" "))?, from: None })
            }
            ("split", [way @ ("right" | "down")]) => {
                let label = self.viewport(pane)?;
                let (layout, _) = if *way == "right" {
                    self.mosaic().split_right(label)?
                } else {
                    self.mosaic().split_down(label)?
                };
                view(ViewCommand::Mosaic { layout, from: Some(label) })
            }
            ("close", []) => {
                view(ViewCommand::Mosaic { layout: self.mosaic().close(self.viewport(pane)?)?, from: None })
            }
            ("swap", [a, b]) => {
                // A viewport by its number as on screen (from 1) or by its label.
                let named = |word: &str| -> Result<char, String> {
                    match word.parse::<usize>() {
                        Ok(n) => self.viewport(n.checked_sub(1).ok_or("panes are counted from 1")?),
                        Err(_) => {
                            let mut letters = word.chars();
                            match (letters.next(), letters.next()) {
                                (Some(label), None) => Ok(label),
                                _ => Err(format!(
                                    "`{word}` is neither a pane's number nor a label; {}",
                                    usage(name)
                                )),
                            }
                        }
                    }
                };
                view(ViewCommand::Mosaic { layout: self.mosaic().swap(named(a)?, named(b)?)?, from: None })
            }
            ("panes", [n]) => match n.parse() {
                Ok(n) => view(ViewCommand::Panes(n)),
                Err(_) => Err(wrong()),
            },
            ("pane", [n]) => match n.parse::<usize>().ok().and_then(|n| n.checked_sub(1)) {
                Some(pane) => view(ViewCommand::Activate(pane)),
                None => Err(wrong()),
            },
            ("orbit", [yaw, pitch]) => view(ViewCommand::Orbit {
                pane,
                yaw: number(yaw, "degrees", name)?,
                pitch: number(pitch, "degrees", name)?,
            }),
            ("zoom", [distance]) => {
                view(ViewCommand::Zoom { pane, distance: number(distance, "metres", name)? })
            }
            ("pan", [x, y, z]) => {
                let target =
                    [number(x, "metres", name)?, number(y, "metres", name)?, number(z, "metres", name)?];
                view(ViewCommand::Pan { pane, target })
            }
            ("cadence", []) => Ok(Request::Ask(Query::Cadence)),
            ("window", args) if args.len() <= 3 => {
                let (tower, to) = match args {
                    [] => (self.selected_tower().unwrap_or(1), None),
                    [tower] => (tower.parse().map_err(|_| wrong())?, None),
                    ["to", hertz] => {
                        (self.selected_tower().unwrap_or(1), Some(number(hertz, "hertz", name)?))
                    }
                    [tower, "to", hertz] => {
                        (tower.parse().map_err(|_| wrong())?, Some(number(hertz, "hertz", name)?))
                    }
                    _ => return Err(wrong()),
                };
                Ok(Request::Ask(Query::Window { tower, to }))
            }
            ("get", []) => Ok(Request::Ask(Query::Spec(None))),
            ("get", [path]) => Ok(Request::Ask(Query::Spec(Some((*path).to_owned())))),
            ("schema", []) => Ok(Request::Ask(Query::Schema(None))),
            ("schema", [path]) => Ok(Request::Ask(Query::Schema(Some((*path).to_owned())))),
            ("ls", []) => Ok(Request::Ask(Query::Ls(None))),
            ("ls", [path]) => Ok(Request::Ask(Query::Ls(Some((*path).to_owned())))),
            ("debug", ["list"]) => Ok(Request::Debug(DebugRequest::List { json: false })),
            ("debug", ["list", "--json"]) => Ok(Request::Debug(DebugRequest::List { json: true })),
            ("debug", ["show", id]) => {
                crate::debug::row(id)?;
                Ok(Request::Debug(DebugRequest::Show { id: (*id).to_owned(), pane }))
            }
            ("debug", ["show", id, state @ ("on" | "off")]) => {
                let row = crate::debug::row(id)?;
                let crate::debug::Kind::View(field) = &row.kind else {
                    return Err(format!("`{id}` is a {}, not a view; {}", row.kind.word(), row.line));
                };
                crate::debug::check_pane(pane)?;
                let overlay = field.set(self.view(pane).overlay, *state == "on");
                view(ViewCommand::Overlay { pane, overlay })
            }
            ("debug", ["dump", id, options @ ..]) => {
                let row = crate::debug::row(id)?;
                if !matches!(row.kind, crate::debug::Kind::Counters(_)) {
                    return Err(format!("`{id}` is a {}, not a counter set; {}", row.kind.word(), row.line));
                }
                let (json, limit) = output_options(options).map_err(|why| format!("`{line}`: {why}"))?;
                Ok(Request::Debug(DebugRequest::Dump { id: (*id).to_owned(), json, limit }))
            }
            ("profile", [verb, rest @ ..]) => parse_profile(verb, rest)
                .map(Request::Profile)
                .map_err(|why| format!("`{line}`: {why}; {}", usage(name))),
            ("stats", []) => Ok(Request::Ask(Query::Stats)),
            ("camera", []) => Ok(Request::Ask(Query::View(pane))),
            ("camera", [x, y, z, yaw, pitch, distance]) => view(ViewCommand::Camera {
                pane,
                target: [number(x, "metres", name)?, number(y, "metres", name)?, number(z, "metres", name)?],
                yaw: number(yaw, "degrees", name)?,
                pitch: number(pitch, "degrees", name)?,
                distance: number(distance, "metres", name)?,
            }),
            ("journal", []) => Ok(Request::Ask(Query::Journal)),
            ("journal", ["restart"]) => Ok(Request::Restart),
            ("log", args) => {
                let mut filter = LogFilter { last: Some(20), ..LogFilter::default() };
                for &arg in args {
                    match arg {
                        "debug" => filter.min_level = Some(Level::Debug),
                        "info" => filter.min_level = Some(Level::Info),
                        "warn" => filter.min_level = Some(Level::Warn),
                        "error" => filter.min_level = Some(Level::Error),
                        other => match other.parse::<usize>() {
                            Ok(count) => filter.last = Some(count),
                            Err(_) => filter.text = Some(other.to_owned()),
                        },
                    }
                }
                Ok(Request::Ask(Query::Log(filter)))
            }
            _ if COMMANDS.iter().any(|c| c.name == name) => Err(wrong()),
            _ => Err(format!("`{name}` is not a command; try `help`")),
        }
    }

    /// The label of pane `pane` (from 0) in the mosaic.
    fn viewport(&self, pane: usize) -> Result<char, String> {
        self.mosaic()
            .label(pane)
            .ok_or_else(|| format!("pane {} is not shown; the figure has {} pane(s)", pane + 1, self.panes()))
    }

    /// Runs one console line: parses it, applies or answers it, and returns what the console prints.
    /// A line that does not parse is logged as an error, like a command that is refused.
    ///
    /// # Errors
    /// Why the line was not understood or the command was refused. Nothing has changed.
    pub fn run_line(&mut self, line: &str) -> Result<String, String> {
        let request = match self.parse(line) {
            Ok(request) => request,
            Err(why) => {
                self.note(Level::Error, Subsystem::Engine, why.clone());
                return Err(why);
            }
        };
        match request {
            Request::Do(command) => {
                let described = describe(&command, self.active_pane());
                self.apply(command).map(|()| described)
            }
            // A client that prints numbers waits for the ones it asked for and no others
            // (`cav exec`, MCP); the application's patience is a tenth of a second, after which
            // it is told `stale`.
            Request::Ask(query) => self.ask(&query).map(|reply| render(&reply)).inspect_err(|why| {
                self.note(Level::Error, Subsystem::Engine, why.clone());
            }),
            Request::Restart => self
                .restart_journal()
                .map(|commands| {
                    format!(
                        "the journal starts again: {commands} commands that make the session as it stands. \
                         The undo history starts again too"
                    )
                })
                .inspect_err(|why| self.note(Level::Error, Subsystem::Engine, why.clone())),
            Request::Help(None) => Ok(help()),
            Request::Probe(point) => Ok(self.probe(point).words(self.spec())),
            Request::Events => Ok(self.events_words()),
            Request::Debug(request) => self.run_debug(&request).inspect_err(|why| {
                self.note(Level::Error, Subsystem::Engine, why.clone());
            }),
            Request::Profile(request) => self.run_profile(&request).inspect_err(|why| {
                self.note(Level::Error, Subsystem::Engine, why.clone());
            }),

            Request::Help(Some(topic)) => COMMANDS
                .iter()
                .find(|c| c.name == topic)
                .map(|c| format!("{}\n  {}\n  e.g. {}", c.usage, c.about, c.example))
                .ok_or_else(|| {
                    let why = format!("`{topic}` is not a command; try `help`");
                    self.note(Level::Error, Subsystem::Engine, why.clone());
                    why
                }),
            Request::Scenes => {
                // Two columns, the first as wide as the longest name and two spaces more.
                let width = LIBRARY.iter().map(|s| s.name.len()).max().unwrap_or(0) + 2;
                let lines: Vec<String> =
                    LIBRARY.iter().map(|s| format!("{:<width$}{}", s.name, s.path)).collect();
                Ok(lines.join("\n"))
            }
        }
    }

    /// The words of a `figure` line after what it shows: options in any order, then `to <file>`.
    fn parse_figure(
        &self,
        what: crate::FigureKind,
        mut words: &[&str],
        pane: usize,
    ) -> Result<(crate::Figure, String), String> {
        use crate::FigureKind;
        let wrong = |why: String| format!("{why}; {}", usage("figure"));
        let mut figure = crate::Figure::new(what, crate::FigureFormat::Svg);
        figure.pane = if what == FigureKind::View { pane } else { 0 };
        // A paper drawing is a plan unless a section is asked for.
        if what == FigureKind::Paper {
            figure.paper = Some(crate::PaperView::Plan);
        }
        // A periodogram and a window are one tower's: the selected one, or the first.
        if matches!(what, FigureKind::Periodogram | FigureKind::Cadence) {
            figure.tower = Some(self.selected_tower().unwrap_or(1));
        }
        loop {
            match words {
                ["to", file] => {
                    figure.format = crate::FigureFormat::of_file(file).ok_or_else(|| {
                        wrong(format!("`{file}` does not end in .svg, .pdf or .png, so it names no format"))
                    })?;
                    return Ok((figure, (*file).to_owned()));
                }
                ["tower", n, rest @ ..] => {
                    figure.tower =
                        Some(n.parse().map_err(|_| wrong(format!("`{n}` is not a tower number")))?);
                    words = rest;
                }
                ["from", from, "to", to, rest @ ..] if !rest.is_empty() => {
                    figure.span =
                        Some([number(from, "the start", "figure")?, number(to, "the end", "figure")?]);
                    words = rest;
                }
                ["as", preset, rest @ ..] => {
                    figure.preset = (*preset).to_owned();
                    words = rest;
                }
                ["size", size, rest @ ..] => {
                    let sides = size
                        .split_once(['x', '×'])
                        .and_then(|(w, h)| Some([w.parse::<f64>().ok()?, h.parse::<f64>().ok()?]))
                        .ok_or_else(|| {
                            wrong(format!("`{size}` is not a size; write it as 85x60 (millimetres)"))
                        })?;
                    figure.size_mm = Some(sides);
                    words = rest;
                }
                ["dpi", dpi, rest @ ..] => {
                    figure.dpi = Some(number(dpi, "pixels per inch", "figure")?);
                    words = rest;
                }
                ["untitled", rest @ ..] => {
                    figure.title = false;
                    words = rest;
                }
                ["plan", rest @ ..] if what == FigureKind::Paper => {
                    figure.paper = Some(crate::PaperView::Plan);
                    words = rest;
                }
                ["section", axis, at, rest @ ..] if what == FigureKind::Paper => {
                    let at = number(at, "the place of the cut, metres", "figure")?;
                    figure.paper = Some(match *axis {
                        "x" => crate::PaperView::SectionX(at),
                        "y" => crate::PaperView::SectionY(at),
                        _ => return Err(wrong(format!("a section is cut at x or y, not `{axis}`"))),
                    });
                    words = rest;
                }
                [channel, rest @ ..] if ChannelName::parse(channel).is_some() => {
                    figure.channel = ChannelName::parse(channel).expect("just checked");
                    words = rest;
                }
                [] | ["to"] => return Err(wrong("a figure needs `to <file>` at the end".into())),
                [other, ..] => return Err(wrong(format!("`{other}` is not an option of a figure"))),
            }
        }
    }

    /// The selected tower, from 1, if a tower is selected.
    fn selected_tower(&self) -> Option<usize> {
        match self.selection() {
            Some(Target::Tower(n)) => Some(n),
            _ => None,
        }
    }

    /// Runs several lines, separated by `;` or line breaks, stopping at the first that fails.
    ///
    /// # Errors
    /// The failing line and why; the lines before it have been applied.
    pub fn run_script(&mut self, script: &str) -> Result<Vec<String>, String> {
        cav_prof::span!(L1, "console.script");
        statements(script)
            .into_iter()
            .map(|line| self.run_line(line).map_err(|why| format!("`{line}`: {why}")))
            .collect()
    }
}

/// Parses `fluid ...` arguments starting from `current`.
fn parse_fluid_command(
    mut fluid: cav_sim::fluid_vis::FluidVisSpec,
    args: &[&str],
) -> Result<cav_sim::fluid_vis::FluidVisSpec, String> {
    use cav_sim::fluid_vis::{FluidFieldSpec, FluidRenderMode, FluidStreamlineColourBy};
    let parse_axis = |w: &str| match w {
        "x" | "X" => Some(cav_sim::Axis::X),
        "y" | "Y" => Some(cav_sim::Axis::Y),
        "z" | "Z" => Some(cav_sim::Axis::Z),
        _ => None,
    };
    let parse_frac = |w: &str| -> Result<f32, String> {
        let f: f32 = w.parse().map_err(|_| format!("`{w}` is not a fractional position in [0, 1]"))?;
        if !f.is_finite() || !(0.0..=1.0).contains(&f) {
            return Err(format!("`{w}` must be within [0, 1]"));
        }
        Ok(f)
    };
    let is_clause_head = |w: &str| {
        matches!(
            w,
            "none" | "mode" | "field" | "tower" | "slice" | "volume" | "streamlines" | "surface" | "octree"
        )
    };

    let mut i = 0usize;
    while i < args.len() {
        match args[i] {
            "off" | "none" => {
                fluid.slice.enabled = false;
                fluid.volume.enabled = false;
                fluid.streamlines.enabled = false;
                fluid.free_surface = false;
                fluid.octree_grid = false;
                i += 1;
            }
            "mode" => {
                let Some(&word) = args.get(i + 1) else {
                    return Err("expected `smooth` or `voxel` after `mode`".into());
                };
                let mode = FluidRenderMode::parse(word)
                    .ok_or_else(|| format!("`{word}` is not a fluid render mode (`smooth` or `voxel`)"))?;
                fluid.render_mode = mode;
                i += 2;
            }
            "surface" => {
                fluid.free_surface = true;
                i += 1;
                if let Some(&w) = args.get(i)
                    && !is_clause_head(w)
                {
                    match w {
                        "on" => {
                            fluid.free_surface = true;
                            i += 1;
                        }
                        "off" => {
                            fluid.free_surface = false;
                            i += 1;
                        }
                        other => return Err(format!("`{other}` is not `on` or `off` after `surface`")),
                    }
                }
            }
            "octree" => {
                fluid.octree_grid = true;
                i += 1;
                if let Some(&w) = args.get(i)
                    && !is_clause_head(w)
                {
                    match w {
                        "on" => {
                            fluid.octree_grid = true;
                            i += 1;
                        }
                        "off" => {
                            fluid.octree_grid = false;
                            i += 1;
                        }
                        other => return Err(format!("`{other}` is not `on` or `off` after `octree`")),
                    }
                }
            }
            "tower" => {
                let Some(&word) = args.get(i + 1) else {
                    return Err("expected 1-based tower index after `tower`".into());
                };
                let one_based: usize =
                    word.parse().map_err(|_| format!("`{word}` is not a 1-based tower number"))?;
                if one_based == 0 {
                    return Err("tower numbers start at 1".into());
                }
                fluid.tower = one_based - 1;
                i += 2;
            }
            "field" => {
                let Some(&word) = args.get(i + 1) else {
                    return Err("expected field name after `field`".into());
                };
                let f = FluidFieldSpec::parse(word).ok_or_else(|| {
                    format!(
                        "`{word}` is not a fluid field (theta, speed, pressure, vorticity, density, response, contribution, fill, levelset)"
                    )
                })?;
                fluid.slice.field = f;
                fluid.volume.field = f;
                i += 2;
            }
            "slice" => {
                fluid.slice.enabled = true;
                i += 1;
                while let Some(&w) = args.get(i) {
                    if is_clause_head(w) {
                        break;
                    }
                    match w {
                        "on" => {
                            fluid.slice.enabled = true;
                            i += 1;
                        }
                        "off" => {
                            fluid.slice.enabled = false;
                            i += 1;
                        }
                        _ if parse_axis(w).is_some() => {
                            fluid.slice.axis = parse_axis(w).expect("checked is_some");
                            i += 1;
                        }
                        _ if FluidFieldSpec::parse(w).is_some() => {
                            fluid.slice.field = FluidFieldSpec::parse(w).expect("checked is_some");
                            i += 1;
                        }
                        _ => {
                            fluid.slice.fraction = parse_frac(w)?;
                            i += 1;
                        }
                    }
                }
            }
            "volume" => {
                fluid.volume.enabled = true;
                i += 1;
                while let Some(&w) = args.get(i) {
                    if is_clause_head(w) {
                        break;
                    }
                    match w {
                        "on" => {
                            fluid.volume.enabled = true;
                            i += 1;
                        }
                        "off" => {
                            fluid.volume.enabled = false;
                            i += 1;
                        }
                        "slab" => {
                            fluid.volume.uniform_slab = true;
                            i += 1;
                        }
                        "no-slab" => {
                            fluid.volume.uniform_slab = false;
                            i += 1;
                        }
                        "sigma" => {
                            let Some(&val_w) = args.get(i + 1) else {
                                return Err("expected extinction value after `sigma`".into());
                            };
                            let val: f32 = val_w
                                .parse()
                                .map_err(|_| format!("`{val_w}` is not a finite extinction sigma"))?;
                            if !val.is_finite() || !(0.0..=100.0).contains(&val) {
                                return Err(format!("`{val_w}` sigma must be within [0, 100]"));
                            }
                            fluid.volume.sigma = val;
                            i += 2;
                        }
                        "steps" => {
                            let Some(&val_w) = args.get(i + 1) else {
                                return Err("expected step count after `steps`".into());
                            };
                            let steps: u32 =
                                val_w.parse().map_err(|_| format!("`{val_w}` is not a step count"))?;
                            if !(1..=256).contains(&steps) {
                                return Err(format!("`{val_w}` volume steps must be in 1..=256"));
                            }
                            fluid.volume.steps = steps;
                            i += 2;
                        }
                        _ if FluidFieldSpec::parse(w).is_some() => {
                            fluid.volume.field = FluidFieldSpec::parse(w).expect("checked is_some");
                            i += 1;
                        }
                        other => return Err(format!("`{other}` is not a fluid volume option")),
                    }
                }
            }
            "streamlines" => {
                fluid.streamlines.enabled = true;
                i += 1;
                while let Some(&w) = args.get(i) {
                    if is_clause_head(w) {
                        break;
                    }
                    match w {
                        "on" => {
                            fluid.streamlines.enabled = true;
                            i += 1;
                        }
                        "off" => {
                            fluid.streamlines.enabled = false;
                            i += 1;
                        }
                        "colour" | "color" => {
                            let Some(&c_w) = args.get(i + 1) else {
                                return Err("expected `speed` or `theta` after `colour`".into());
                            };
                            let c = FluidStreamlineColourBy::parse(c_w)
                                .ok_or_else(|| format!("`{c_w}` is not `speed` or `theta`"))?;
                            fluid.streamlines.colour_by = c;
                            i += 2;
                        }
                        "steps" => {
                            let Some(&val_w) = args.get(i + 1) else {
                                return Err("expected step count after `steps`".into());
                            };
                            let steps: u16 =
                                val_w.parse().map_err(|_| format!("`{val_w}` is not a step count"))?;
                            if !(1..=2048).contains(&steps) {
                                return Err(format!("`{val_w}` streamline steps must be in 1..=2048"));
                            }
                            fluid.streamlines.max_steps = steps;
                            i += 2;
                        }
                        "dt" => {
                            let Some(&val_w) = args.get(i + 1) else {
                                return Err("expected step dt after `dt`".into());
                            };
                            let dt: f32 = val_w.parse().map_err(|_| format!("`{val_w}` is not a step dt"))?;
                            if !dt.is_finite() || dt <= 0.0 || dt > 10.0 {
                                return Err(format!("`{val_w}` dt must be in (0, 10]"));
                            }
                            fluid.streamlines.dt = dt;
                            i += 2;
                        }
                        "rake" => {
                            let Some(&u_w) = args.get(i + 1) else {
                                return Err("expected seed count after `rake`".into());
                            };
                            let u: u16 =
                                u_w.parse().map_err(|_| format!("`{u_w}` is not a rake seed count"))?;
                            if !(1..=32).contains(&u) {
                                return Err(format!("`{u_w}` rake count must be in 1..=32"));
                            }
                            fluid.streamlines.rake_u = u;
                            if let Some(&v_w) = args.get(i + 2)
                                && let Ok(v) = v_w.parse::<u16>()
                            {
                                if !(1..=32).contains(&v) {
                                    return Err(format!("`{v_w}` rake count must be in 1..=32"));
                                }
                                fluid.streamlines.rake_v = v;
                                i += 3;
                            } else {
                                fluid.streamlines.rake_v = u;
                                i += 2;
                            }
                        }
                        _ if parse_axis(w).is_some() => {
                            fluid.streamlines.axis = parse_axis(w).expect("checked is_some");
                            i += 1;
                        }
                        _ => {
                            fluid.streamlines.fraction = parse_frac(w)?;
                            i += 1;
                        }
                    }
                }
            }
            other => return Err(format!("`{other}` is not a fluid command")),
        }
    }
    Ok(fluid)
}

/// The list of commands, one line each.
#[must_use]
pub fn help() -> String {
    let width = COMMANDS.iter().map(|c| c.usage.len()).max().unwrap_or(0);
    COMMANDS.iter().map(|c| format!("{:<width$}  {}", c.usage, c.about)).collect::<Vec<_>>().join("\n")
}

/// The most shots a signal's answer prints, one a line. A signal may hold two million; the text
/// of all of them would be a hundred megabytes in the log and over the wire.
pub const MAX_LINES: usize = 10_000;

/// A reply as the console prints it.
#[must_use]
pub fn render(reply: &Reply) -> String {
    let json = |value: &dyn erased::Json| value.pretty();
    match reply {
        Reply::Spec(value) | Reply::Schema(value) => json(value),
        Reply::Entries(entries) => {
            entries.iter().map(cav_sim::paths::Entry::line).collect::<Vec<_>>().join("\n")
        }
        Reply::Stats(stats) => json(stats),
        Reply::View(view) => json(&**view),
        Reply::Journal(journal) => {
            // The list as JSON, command by command, for as long as it fits. A journal that
            // fits is printed whole and is a journal file (`journal::parse` reads a bare list);
            // one that does not ends in a line that is not JSON, so it cannot pass for whole.
            let mut text = String::from("[");
            let mut printed = 0;
            for command in journal {
                let json = serde_json::to_string(command).expect("commands are JSON");
                if text.len() + json.len() + 2 > MAX_ANSWER_BYTES {
                    break;
                }
                if printed > 0 {
                    text.push(',');
                }
                text.push_str(&json);
                printed += 1;
            }
            text.push(']');
            if printed < journal.len() {
                text.push_str(&format!(
                    "\n# … {} more commands of {} are not printed (an answer is held to {MAX_ANSWER_BYTES} bytes): \
                     `journal save <file>` writes the whole journal",
                    journal.len() - printed,
                    journal.len()
                ));
            }
            text
        }
        Reply::Signal(signal) => {
            let mut lines = vec![format!(
                "# tower {} · {} · {} · {} shots · quadrature {}{}{} · t [s], phase [rad]",
                signal.tower,
                signal.channel.name(),
                signal.state,
                signal.times.len(),
                crate::estimate_text(signal.estimate, signal.settled, signal.truncated),
                signal.world.as_ref().map_or_else(String::new, |w| format!(" · {}", crate::world_text(w))),
                signal.sway.as_ref().map_or_else(String::new, |s| format!(" · {}", crate::sway_text(s))),
            )];
            lines.extend(signal.warnings.iter().map(|warning| format!("# warning: {warning}")));
            let shots = signal.times.iter().zip(&signal.values).enumerate();
            lines.extend(shots.take(MAX_LINES).map(|(k, (t, v))| {
                // A shot that was not taken has no value to print.
                if signal.taken.get(k).copied().unwrap_or(true) {
                    format!("{t}  {v:e}")
                } else {
                    format!("{t}  not taken")
                }
            }));
            if signal.times.len() > MAX_LINES {
                lines.push(format!(
                    "# … {} more shots are not printed: ask for a stretch, `signal {} {} <from> <to>`",
                    signal.times.len() - MAX_LINES,
                    signal.tower,
                    signal.channel.name()
                ));
            }
            lines.join("\n")
        }
        Reply::Periodogram(spectrum) => {
            let mut lines = vec![format!(
                "# tower {} · {} · {} · {} bins to the Nyquist frequency, {} Hz · {} of {} shots · f [Hz], √S [rad/√Hz]",
                spectrum.tower,
                spectrum.channel.name(),
                spectrum.state,
                spectrum.frequencies.len(),
                spectrum.nyquist,
                spectrum.method,
                spectrum.shots
            )];
            // The eight largest bins, largest first.
            let mut bins: Vec<usize> = (0..spectrum.power.len()).collect();
            bins.sort_by(|&a, &b| spectrum.power[b].total_cmp(&spectrum.power[a]));
            lines.extend(
                bins.iter()
                    .take(8)
                    .map(|&k| format!("{}  {:e}", spectrum.frequencies[k], spectrum.power[k].sqrt())),
            );
            for comb in &spectrum.combs {
                let places: Vec<String> = comb
                    .harmonics
                    .iter()
                    .map(|h| {
                        format!(
                            "{}f₀ at {:.6} Hz{}",
                            h.n,
                            h.appears_at,
                            if h.folded { " (folded)" } else { "" }
                        )
                    })
                    .collect();
                lines.push(format!(
                    "# comb of `{}`, f₀ = {:.6} Hz: {}",
                    comb.label,
                    comb.fundamental,
                    places.join(", ")
                ));
            }
            lines.join("\n")
        }
        Reply::Cadence(cadence) => {
            let fewest = cadence.kept.iter().min().copied().unwrap_or(0);
            let most = cadence.kept.iter().max().copied().unwrap_or(0);
            let mut lines = vec![
                format!(
                    "# mean cycle {} s · Nyquist {:.6} Hz · {} shots planned · {fewest} to {most} taken a tower",
                    cadence.mean_cycle, cadence.nyquist, cadence.shots
                ),
                // Each is said only where it is true: no floor outside the closed form's regime,
                // no factor for a tower that takes nothing (the notes below say why).
                format!(
                    "# {} · {}",
                    cadence.floor.map_or_else(
                        || "floor under a tone: not given here".to_owned(),
                        |floor| format!("floor under a tone {floor:.3e} of its power")
                    ),
                    cadence.noise_factor.map_or_else(
                        || "a tower takes no shot: no tone can be detected there".to_owned(),
                        |factor| format!("smallest detectable tone × {factor:.4} for the shots not taken")
                    )
                ),
                "# line [Hz]  height |W| (1 = as tall as the tone)  what".to_owned(),
            ];
            lines.extend(
                cadence
                    .lines
                    .iter()
                    .map(|line| format!("{:.6}  {:.4}  {}", line.frequency, line.height, line.what)),
            );
            lines.extend(cadence.notes.iter().map(|note| format!("# note: {note}")));
            lines.join("\n")
        }
        Reply::Window(window) => {
            let mut lines = vec![format!(
                "# tower {} · spectral window |W| at {} frequencies to {} Hz · its largest lines: f [Hz], |W|",
                window.tower,
                window.frequencies.len(),
                window.frequencies.last().copied().unwrap_or(0.0)
            )];
            // The local maxima away from zero frequency, largest first.
            let w = &window.window;
            let mut peaks: Vec<usize> =
                (1..w.len().saturating_sub(1)).filter(|&k| w[k] > w[k - 1] && w[k] >= w[k + 1]).collect();
            peaks.sort_by(|&a, &b| w[b].total_cmp(&w[a]));
            lines.extend(peaks.iter().take(8).map(|&k| format!("{:.6}  {:.4}", window.frequencies[k], w[k])));
            lines.join("\n")
        }
        Reply::Reading(reading) => {
            let towers = &reading.towers;
            let width = towers.iter().map(|t| t.label.len()).max().unwrap_or(5).max(5);
            let mut lines = vec![format!(
                "# a shot read out at {} s · {} · quadrature {}{}{}",
                reading.time,
                reading.state,
                crate::estimate_text(reading.estimate, reading.settled, reading.truncated),
                reading.world.as_ref().map_or_else(String::new, |w| format!(" · {}", crate::world_text(w))),
                reading.sway.as_ref().map_or_else(String::new, |s| format!(" · {}", crate::sway_text(s))),
            )];
            lines.extend(reading.warnings.iter().map(|warning| format!("# warning: {warning}")));
            lines.push(format!("# {:<width$}  ΔΦ [rad]  δφ₁ lower [rad]  δφ₂ upper [rad]", "tower"));
            lines.extend(
                towers.iter().map(|t| {
                    format!("{:<width$}  {:e}  {:e}  {:e}", t.label, t.gradiometer, t.lower, t.upper)
                }),
            );
            lines.join("\n")
        }
        Reply::Log(entries) => {
            // The newest entries that fit: the log is asked for what has just happened.
            let (mut lines, mut bytes) = (Vec::new(), 0);
            for e in entries.iter().rev() {
                let line = format!(
                    "{:>9.3}  {:<5}  {:<6}  {}",
                    e.at,
                    e.level.name(),
                    e.subsystem.name(),
                    entry_text(&e.message)
                );
                bytes += line.len() + 1;
                if bytes > MAX_ANSWER_BYTES {
                    break;
                }
                lines.push(line);
            }
            if lines.len() < entries.len() {
                lines.push(format!(
                    "# … {} earlier entries of {} are not printed (an answer is held to {MAX_ANSWER_BYTES} bytes): \
                     ask for fewer (`log 5`), or for a level or a word",
                    entries.len() - lines.len(),
                    entries.len()
                ));
            }
            lines.reverse();
            lines.join("\n")
        }
    }
}

/// The most bytes of one entry's message that `log` prints: 64 KiB. An entry keeps its whole text
/// (an answer of the console is one entry, however long); `log` prints its start and how much it
/// left out, so that a few long answers (the schema is a few hundred KiB, and grows with every
/// field) never push the entries after them out of [`MAX_ANSWER_BYTES`].
pub const MAX_LOG_ENTRY_BYTES: usize = 64 << 10;

/// What `log` prints of one entry's message: all of it, or its first [`MAX_LOG_ENTRY_BYTES`]
/// (cut at a character's edge) and a line saying how many bytes it left out.
fn entry_text(message: &str) -> std::borrow::Cow<'_, str> {
    if message.len() <= MAX_LOG_ENTRY_BYTES {
        return message.into();
    }
    let mut cut = MAX_LOG_ENTRY_BYTES;
    while !message.is_char_boundary(cut) {
        cut -= 1;
    }
    format!(
        "{}
# … {} more bytes of this entry (`log` prints an entry's first {MAX_LOG_ENTRY_BYTES})",
        &message[..cut],
        message.len() - cut
    )
    .into()
}

/// The most bytes of a journal or of log entries an answer prints: 1 MiB. A journal may hold
/// 64 MiB and the log 2000 entries of 64 KiB; `journal save` still writes the whole journal.
pub const MAX_ANSWER_BYTES: usize = 1 << 20;

/// Pretty JSON for anything serialisable, without a generic at every call site.
mod erased {
    pub trait Json {
        fn pretty(&self) -> String;
    }

    impl<T: serde::Serialize> Json for T {
        fn pretty(&self) -> String {
            serde_json::to_string_pretty(self).expect("replies are JSON")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FigureFormat, FigureKind};
    use cav_sim::dev;

    #[test]
    fn console_lines_parse_to_the_same_commands() {
        // Each row: the line a person types, and the command a button issues.
        let rows: Vec<(&str, Command)> = vec![
            ("load void", Command::load(dev::void())),
            ("load infinite-floor", Command::load(dev::infinite_floor())),
            ("undo", Command::Undo),
            ("redo", Command::Redo),
            (
                "folder new \"the rig\" in bodies",
                Command::Folder(cav_sim::FolderEdit::New {
                    name: "the rig".into(),
                    within: Some("bodies".into()),
                }),
            ),
            (
                "folder move body 2 tower 1 \"the rig\" none",
                Command::Folder(cav_sim::FolderEdit::Move {
                    items: vec![
                        cav_sim::FolderItem::Body(2),
                        cav_sim::FolderItem::Tower(1),
                        cav_sim::FolderItem::Folder("the rig".into()),
                    ],
                    to: None,
                }),
            ),
            (
                "folder rename a b",
                Command::Folder(cav_sim::FolderEdit::Rename { from: "a".into(), to: "b".into() }),
            ),
            ("folder remove a", Command::Folder(cav_sim::FolderEdit::Remove { name: "a".into() })),
            ("folder duplicate a", Command::Folder(cav_sim::FolderEdit::Duplicate { name: "a".into() })),
            ("select tower 3", Command::Select(Some(Target::Tower(3)))),
            ("select room", Command::Select(Some(Target::Room))),
            ("select floor", Command::Select(Some(Target::Floor))),
            ("select world", Command::Select(Some(Target::World))),
            ("select piece 4", Command::Select(Some(Target::WorldPiece(4)))),
            ("select body 2", Command::Select(Some(Target::Body(2)))),
            ("select none", Command::Select(None)),
            ("seek 4.2", Command::Seek(cav_core::time::Time::from_seconds(4.2))),
            ("view top", Command::View(ViewCommand::Look { pane: 0, view: NamedView::Top })),
            ("view west @3", Command::View(ViewCommand::Look { pane: 2, view: NamedView::West })),
            ("view home", Command::View(ViewCommand::Home { pane: 0 })),
            (
                "proj ortho",
                Command::View(ViewCommand::Project { pane: 0, projection: Projection::Orthographic }),
            ),
            (
                "proj persp @2",
                Command::View(ViewCommand::Project { pane: 1, projection: Projection::Perspective }),
            ),
            ("style xray", Command::View(ViewCommand::Style { pane: 0, style: DrawStyle::XRay })),
            (
                "colour height",
                Command::View(ViewCommand::Colour {
                    pane: 0,
                    colour: cav_sim::voxel_view::Colouring {
                        field: cav_sim::voxel_view::LeafField::Height,
                        tower: 0,
                    },
                }),
            ),
            (
                "colour phase 3 @2",
                Command::View(ViewCommand::Colour {
                    pane: 1,
                    colour: cav_sim::voxel_view::Colouring {
                        field: cav_sim::voxel_view::LeafField::Phase,
                        tower: 2,
                    },
                }),
            ),
            (
                "overlay leaves cut 3",
                Command::View(ViewCommand::Overlay {
                    pane: 0,
                    overlay: cav_sim::voxel_view::Overlay {
                        leaves: true,
                        cut: Some(3),
                        ..Default::default()
                    },
                }),
            ),
            (
                "overlay tree depth 1..4 fade deep faces alone @2",
                Command::View(ViewCommand::Overlay {
                    pane: 1,
                    overlay: cav_sim::voxel_view::Overlay {
                        tree: Some(cav_sim::voxel_view::TreeOverlay {
                            from: 1,
                            to: Some(4),
                            fade: cav_sim::voxel_view::Fade::Deep,
                            faces: true,
                            alone: true,
                        }),
                        ..Default::default()
                    },
                }),
            ),
            (
                "overlay leaves tree depth 2.. fade shallow",
                Command::View(ViewCommand::Overlay {
                    pane: 0,
                    overlay: cav_sim::voxel_view::Overlay {
                        leaves: true,
                        cut: None,
                        tree: Some(cav_sim::voxel_view::TreeOverlay {
                            from: 2,
                            to: None,
                            fade: cav_sim::voxel_view::Fade::Shallow,
                            faces: false,
                            alone: false,
                        }),
                        ..Default::default()
                    },
                }),
            ),
            (
                "overlay bands centroids",
                Command::View(ViewCommand::Overlay {
                    pane: 0,
                    overlay: cav_sim::voxel_view::Overlay {
                        bands: true,
                        centroids: true,
                        ..Default::default()
                    },
                }),
            ),
            (
                "overlay audio-rays audio-probes",
                Command::View(ViewCommand::Overlay {
                    pane: 0,
                    overlay: cav_sim::voxel_view::Overlay {
                        audio_rays: true,
                        audio_probes: true,
                        ..Default::default()
                    },
                }),
            ),
            (
                "fluid slice on y 0.25 theta volume on speed sigma 2 steps 32 streamlines on z 0.5 rake 4 5 steps 128 dt 0.02 colour theta",
                Command::View(ViewCommand::FluidVis {
                    pane: 0,
                    fluid: cav_sim::fluid_vis::FluidVisSpec {
                        tower: 0,
                        render_mode: cav_sim::fluid_vis::FluidRenderMode::Smooth,
                        slice: cav_sim::fluid_vis::FluidSliceOverlaySpec {
                            enabled: true,
                            axis: cav_sim::Axis::Y,
                            fraction: 0.25,
                            field: cav_sim::fluid_vis::FluidFieldSpec::Theta,
                        },
                        volume: cav_sim::fluid_vis::FluidVolumeOverlaySpec {
                            enabled: true,
                            field: cav_sim::fluid_vis::FluidFieldSpec::Speed,
                            sigma: 2.0,
                            steps: 32,
                            uniform_slab: false,
                        },
                        streamlines: cav_sim::fluid_vis::FluidStreamlinesOverlaySpec {
                            enabled: true,
                            axis: cav_sim::Axis::Z,
                            fraction: 0.5,
                            rake_u: 4,
                            rake_v: 5,
                            max_steps: 128,
                            dt: 0.02,
                            colour_by: cav_sim::fluid_vis::FluidStreamlineColourBy::Theta,
                        },
                        free_surface: false,
                        octree_grid: false,
                    },
                }),
            ),
            (
                "draw pieces @2",
                Command::View(ViewCommand::Draw { pane: 1, draw: cav_sim::body_draw::BodyDraw::Pieces }),
            ),
            (
                "overlay tree",
                Command::View(ViewCommand::Overlay {
                    pane: 0,
                    overlay: cav_sim::voxel_view::Overlay {
                        tree: Some(cav_sim::voxel_view::TreeOverlay::default()),
                        ..Default::default()
                    },
                }),
            ),
            (
                "section z 2.45 @2",
                Command::View(ViewCommand::Section {
                    pane: 1,
                    section: Some(cav_sim::voxel_view::Section { axis: cav_sim::Axis::Z, offset: 2.45 }),
                }),
            ),
            ("section off", Command::View(ViewCommand::Section { pane: 0, section: None })),
            (
                "colour depth",
                Command::View(ViewCommand::Colour {
                    pane: 0,
                    colour: cav_sim::voxel_view::Colouring {
                        field: cav_sim::voxel_view::LeafField::Depth,
                        tower: 0,
                    },
                }),
            ),
            (
                "overlay none",
                Command::View(ViewCommand::Overlay {
                    pane: 0,
                    overlay: cav_sim::voxel_view::Overlay::default(),
                }),
            ),
            ("panes 4", Command::View(ViewCommand::Panes(4))),
            ("pane 2", Command::View(ViewCommand::Activate(1))),
            (
                "mosaic \"AAB;CDB\" cols 2 1 1",
                Command::View(ViewCommand::Mosaic {
                    layout: Mosaic::parse("AAB;CDB cols 2 1 1").unwrap(),
                    from: None,
                }),
            ),
            (
                "mosaic \"AB\" from A",
                Command::View(ViewCommand::Mosaic { layout: Mosaic::parse("AB").unwrap(), from: Some('A') }),
            ),
            ("orbit -60 25", Command::View(ViewCommand::Orbit { pane: 0, yaw: -60.0, pitch: 25.0 })),
            ("zoom 0.30000000000000004", Command::View(ViewCommand::Zoom { pane: 0, distance: 0.1 + 0.2 })),
            ("pan 1 -2 0.5 @4", Command::View(ViewCommand::Pan { pane: 3, target: [1.0, -2.0, 0.5] })),
            (
                "camera 1 -2 0.5 -30 15 9.5 @2",
                Command::View(ViewCommand::Camera {
                    pane: 1,
                    target: [1.0, -2.0, 0.5],
                    yaw: -30.0,
                    pitch: 15.0,
                    distance: 9.5,
                }),
            ),
            (
                "figure periodogram tower 2 as paper-column to fig.pdf",
                figure(FigureKind::Periodogram, FigureFormat::Pdf, "fig.pdf", |f| f.tower = Some(2)),
            ),
            (
                "figure signal lower from 0.5 to 6 as slide size 200x100 dpi 96 to \"my figures/s.png\"",
                figure(FigureKind::Signal, FigureFormat::Png, "my figures/s.png", |f| {
                    f.channel = ChannelName::Lower;
                    f.span = Some([0.5, 6.0]);
                    f.preset = "slide".into();
                    f.size_mm = Some([200.0, 100.0]);
                    f.dpi = Some(96.0);
                }),
            ),
            (
                "figure cadence tower 1 as paper-column to window.svg",
                figure(FigureKind::Cadence, FigureFormat::Svg, "window.svg", |f| f.tower = Some(1)),
            ),
            (
                "figure flight as paper-full untitled to flight.pdf",
                figure(FigureKind::Flight, FigureFormat::Pdf, "flight.pdf", |f| {
                    f.preset = "paper-full".into();
                    f.title = false;
                }),
            ),
            (
                "figure view as screen to plan.png @3",
                figure(FigureKind::View, FigureFormat::Png, "plan.png", |f| {
                    f.preset = "screen".into();
                    f.pane = 2;
                }),
            ),
            (
                "figure paper plan as paper-full to plan.svg",
                figure(FigureKind::Paper, FigureFormat::Svg, "plan.svg", |f| {
                    f.preset = "paper-full".into();
                    f.paper = Some(crate::PaperView::Plan);
                }),
            ),
            (
                "figure paper section y -12.5 as paper-column to cut.pdf",
                figure(FigureKind::Paper, FigureFormat::Pdf, "cut.pdf", |f| {
                    f.paper = Some(crate::PaperView::SectionY(-12.5));
                }),
            ),
        ];
        let engine = Engine::new();
        for (line, command) in &rows {
            assert_eq!(engine.parse(line), Ok(Request::Do(command.clone())), "{line}");
            // And back: the log's description of the command is the line that issues it.
            assert_eq!(describe(command, 0), *line, "{command:?}");
        }
        // `seek start` and `seek end` are read against the scene and are the seek to that time
        // (which is what the log and the journal then say: `seek 0`, `seek 12`).
        assert_eq!(
            engine.parse("seek start"),
            Ok(Request::Do(Command::Seek(cav_core::time::Time::from_seconds(0.0))))
        );
        assert_eq!(
            engine.parse("seek end"),
            Ok(Request::Do(Command::Seek(cav_core::time::Time::from_seconds(engine.spec().duration))))
        );
        let mut longer = Engine::new();
        longer.run_line("set duration 20").unwrap();
        assert_eq!(
            longer.parse("seek end"),
            Ok(Request::Do(Command::Seek(cav_core::time::Time::from_seconds(20.0)))),
            "the scene's own end"
        );
        assert!(engine.parse("seek middle").is_err());
        // Control: lines that differ give commands that differ.
        assert_ne!(engine.parse("view top"), engine.parse("view bottom"));
        assert_ne!(engine.parse("view top"), engine.parse("view top @2"));
        assert_ne!(engine.parse("seek 4.2"), engine.parse("seek 4.200000000000001"));
    }

    /// The export of a figure of `what` to `to`, as `with` leaves it.
    fn figure(
        what: FigureKind,
        format: FigureFormat,
        to: &str,
        with: impl Fn(&mut crate::Figure),
    ) -> Command {
        let mut figure = crate::Figure::new(what, format);
        with(&mut figure);
        Command::Export { what: ExportKind::Figure(Box::new(figure)), to: to.to_owned() }
    }

    #[test]
    fn a_figure_line_is_checked_before_anything_is_drawn() {
        let mut engine = Engine::new();
        // Words that are not a figure's are refused with the usage.
        for (line, expected) in [
            ("figure spectrum to a.svg", "`spectrum` is not something a figure shows"),
            ("figure signal", "a figure needs `to <file>` at the end"),
            ("figure signal to a.jpg", "`a.jpg` does not end in .svg, .pdf or .png"),
            ("figure signal tower two to a.svg", "`two` is not a tower number"),
            ("figure signal size big to a.svg", "`big` is not a size; write it as 85x60"),
            ("figure signal sideways to a.svg", "`sideways` is not an option of a figure"),
            ("figure signal to a.svg b.svg", "is not an option of a figure"),
            ("figure paper section z 3 to a.svg", "a section is cut at x or y, not `z`"),
            ("figure paper section x north to a.svg", "`north` is not a number"),
            ("figure signal plan to a.svg", "`plan` is not an option of a figure"),
        ] {
            let why = engine.run_line(line).unwrap_err();
            assert!(why.contains(expected) && why.contains("usage: figure <signal|"), "`{line}`: {why}");
        }
        // A figure the engine can see is impossible is refused for that, before the exporter
        // (there is none here) is asked for anything.
        for (line, expected) in [
            ("figure signal tower 9 to a.svg", "there is no tower 9; the scene has towers 1 to 5"),
            ("figure signal size 5x60 to a.svg", "a figure of 5 × 60 mm cannot be made"),
            ("figure signal size 85x1e9 to a.svg", "each side is from 10 to 2000 mm"),
            ("figure signal dpi 0 to a.png", "0 is not a resolution"),
            ("figure signal dpi 1e9 to a.png", "from 10 to 2400"),
            ("figure signal from 6 to 2 to a.svg", "not from 6 to 2"),
            ("figure view to a.png @3", "there is no pane 3; the figure has 1"),
            ("figure paper section x inf to a.svg", "a section is cut at a place in metres"),
        ] {
            let why = engine.run_line(line).unwrap_err();
            assert!(why.contains(expected), "`{line}`: {why}");
        }
        // A command whose format is not its file's is refused too: a journal cannot say .pdf
        // and write a PNG.
        let lying = figure(FigureKind::Signal, FigureFormat::Png, "a.pdf", |_| {});
        assert!(engine.apply(lying).unwrap_err().contains("`a.pdf` is not the name of a .png file"));
        // Nothing of all that changed the engine or reached its journal.
        assert!(engine.journal().is_empty() && !engine.draws_figures());
        // Control: with an exporter the same kind of line is applied, journalled, and the
        // exporter is handed the figure and the path; a replay that skips exports calls nothing.
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let record = std::sync::Arc::clone(&seen);
        engine.set_figure_exporter(Box::new(move |_, figure, path| {
            record.lock().unwrap().push((figure.what, path.to_path_buf()));
            Ok(vec![path.to_path_buf()])
        }));
        engine.run_line("figure flight as slide to somewhere/f.svg").unwrap();
        assert_eq!(
            *seen.lock().unwrap(),
            [(FigureKind::Flight, std::path::PathBuf::from("somewhere/f.svg"))]
        );
        assert_eq!(engine.journal().len(), 1);
        assert!(engine.log().iter().next_back().unwrap().message.ends_with("f.svg (1 files)"));
        let replayed = Engine::replay(engine.journal()).unwrap();
        assert_eq!(replayed.digest(), engine.digest());
        assert_eq!(seen.lock().unwrap().len(), 1, "a replay with nowhere for exports to go draws nothing");
        // An exporter's own refusal is the command's.
        engine.set_figure_exporter(Box::new(|_, _, _| Err("no ink".into())));
        assert_eq!(engine.run_line("figure flight to f.svg").unwrap_err(), "no ink");
        assert_eq!(engine.journal().len(), 1);
    }

    #[test]
    fn unaddressed_view_commands_go_to_the_active_pane() {
        let mut engine = Engine::new();
        engine.run_script("panes 4; pane 3; view north; proj toggle").unwrap();
        assert_eq!(engine.view(2).named(), Some(NamedView::North));
        assert_eq!(engine.view(2).projection, Projection::Perspective, "pane 3 starts orthographic; toggled");
        // Control: the first pane was not touched.
        assert_eq!(engine.view(0).named(), Some(NamedView::Iso));
        // The log describes commands relative to the active pane.
        engine.run_line("style paper @1").unwrap();
        assert_eq!(engine.log().iter().next_back().unwrap().message, "style paper @1");
    }

    #[test]
    fn every_documented_command_parses() {
        let mut engine = Engine::new();
        // The examples that write a file write it under the build's own directory.
        let scratch =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp/console examples");
        std::fs::create_dir_all(&scratch).unwrap();
        engine.set_exports(crate::Exports::Into(scratch));
        for doc in COMMANDS {
            assert!(doc.example.starts_with(doc.name), "{}: the example shows the command", doc.name);
            assert!(doc.usage.starts_with(doc.name));
            // `redo` has nothing to redo on a fresh engine; give it something.
            if doc.name == "redo" {
                engine.run_script("load void; undo").unwrap();
            }
            if doc.name == "undo" {
                engine.run_line("load void").unwrap();
            }
            // `hide` and `unhide` name a body: the point scene's.
            if matches!(doc.name, "hide" | "unhide") {
                engine.run_line("load point").unwrap();
            }
            // `sky` edits a beauty look (`Data` looks refuse `sky_spec` with `SkyOnDataLook`).
            if doc.name == "sky" {
                engine.run_line("set look.daylight true").unwrap();
            }
            // `import` reads a file dropped on the window: drop one by the example's name.
            if doc.name == "import" {
                let half = cav_core::Vec3::new(0.2, 0.1, 0.05);
                let (v, t) = cav_core::voxel::mesh::box_mesh(-half, half);
                engine.keep_dropped("bracket.stl", cav_core::voxel::mesh::to_stl(&v, &t)).unwrap();
            }
            let out = engine.run_line(doc.example);
            if doc.name == "figure" {
                // The engine does not draw, and no client has given this one an exporter: the
                // example parses to a figure and is refused for that reason and no other.
                // (`cav-plot`'s tests run the same line with the exporter installed.)
                assert!(matches!(
                    engine.parse(doc.example),
                    Ok(Request::Do(Command::Export { what: ExportKind::Figure(_), .. }))
                ));
                let why = out.unwrap_err();
                assert!(why.starts_with("no figure exporter is installed in this client"), "{why}");
                continue;
            }
            assert!(out.is_ok(), "`{}` failed: {out:?}", doc.example);
            // The imported body is taken out again: the examples after it read the scene.
            if doc.name == "import" {
                engine.run_line("undo").unwrap();
            }
            // And the point/sky setup scenes are restored to `room` for subsequent examples.
            if matches!(doc.name, "hide" | "unhide" | "sky") {
                engine.run_line("load room").unwrap();
            }
        }
        assert!(help().lines().count() == COMMANDS.len());
        // Control: what is not documented is not a command, and says so.
        let why = engine.run_line("frobnicate 3").unwrap_err();
        assert!(why.contains("not a command"), "{why}");
    }

    #[test]
    fn fluid_commands_toggle_slices_volume_and_streamlines() {
        let mut engine = Engine::new();
        assert!(!engine.view(0).overlay.fluid.any_enabled());

        engine.run_line("fluid slice x 0.25 vorticity").unwrap();
        let ov = &engine.view(0).overlay.fluid;
        assert!(ov.slice.enabled);
        assert_eq!(ov.slice.axis, cav_sim::Axis::X);
        assert!((ov.slice.fraction - 0.25).abs() < 1e-6);
        assert_eq!(ov.slice.field, cav_sim::fluid_vis::FluidFieldSpec::Vorticity);

        engine.run_line("fluid volume speed sigma 2.5 steps 48").unwrap();
        let ov = &engine.view(0).overlay.fluid;
        assert!(ov.volume.enabled);
        assert_eq!(ov.volume.field, cav_sim::fluid_vis::FluidFieldSpec::Speed);
        assert!((ov.volume.sigma - 2.5).abs() < 1e-6);
        assert_eq!(ov.volume.steps, 48);

        engine.run_line("fluid streamlines colour theta rake 8 4 steps 512").unwrap();
        let ov = &engine.view(0).overlay.fluid;
        assert!(ov.streamlines.enabled);
        assert_eq!(ov.streamlines.colour_by, cav_sim::fluid_vis::FluidStreamlineColourBy::Theta);
        assert_eq!(ov.streamlines.rake_u, 8);
        assert_eq!(ov.streamlines.rake_v, 4);
        assert_eq!(ov.streamlines.max_steps, 512);

        engine.run_line("fluid off").unwrap();
        assert!(!engine.view(0).overlay.fluid.any_enabled());

        engine.run_line("overlay fluid-slice fluid-streamlines").unwrap();
        assert!(engine.view(0).overlay.fluid.slice.enabled);
        assert!(!engine.view(0).overlay.fluid.volume.enabled);
        assert!(engine.view(0).overlay.fluid.streamlines.enabled);

        // Clause-local `off` disables only its own clause and preserves the others; describe round-trips.
        engine.run_line("fluid volume on").unwrap();
        engine.run_line("fluid slice off").unwrap();
        assert!(!engine.view(0).overlay.fluid.slice.enabled);
        assert!(engine.view(0).overlay.fluid.volume.enabled);
        assert!(engine.view(0).overlay.fluid.streamlines.enabled);

        engine.run_line("fluid volume slab").unwrap();
        assert!(engine.view(0).overlay.fluid.volume.uniform_slab);
        engine.run_line("fluid volume no-slab").unwrap();
        assert!(!engine.view(0).overlay.fluid.volume.uniform_slab);

        engine.run_line("fluid streamlines off").unwrap();
        assert!(!engine.view(0).overlay.fluid.streamlines.enabled);
        assert!(engine.view(0).overlay.fluid.volume.enabled);

        let mixed = Command::View(ViewCommand::FluidVis { pane: 0, fluid: engine.view(0).overlay.fluid });
        let line = describe(&mixed, 0);
        assert_eq!(engine.parse(&line), Ok(Request::Do(mixed)));

        assert!(engine.run_line("fluid slice 1.5").is_err());
        assert!(engine.run_line("fluid volume steps 999").is_err());

        // Response and contribution fields + 1-based tower selector round-trip cleanly.
        engine.run_line("fluid tower 2 slice y 0.5 contribution volume response").unwrap();
        let ov_rc = &engine.view(0).overlay.fluid;
        assert_eq!(ov_rc.tower, 1);
        assert_eq!(ov_rc.slice.field, cav_sim::fluid_vis::FluidFieldSpec::PhaseContribution);
        assert_eq!(ov_rc.volume.field, cav_sim::fluid_vis::FluidFieldSpec::TowerResponse);
        let cmd_rc = Command::View(ViewCommand::FluidVis { pane: 0, fluid: *ov_rc });
        let line_rc = describe(&cmd_rc, 0);
        assert_eq!(engine.parse(&line_rc), Ok(Request::Do(cmd_rc)));
        assert!(engine.run_line("fluid tower 0").is_err());

        // Render mode, free surface, and octree grid toggle + describe round-trip cleanly.
        engine.run_line("fluid mode voxel surface on octree on field fill").unwrap();
        let ov_m = &engine.view(0).overlay.fluid;
        assert_eq!(ov_m.render_mode, cav_sim::fluid_vis::FluidRenderMode::Voxel);
        assert!(ov_m.free_surface);
        assert!(ov_m.octree_grid);
        assert_eq!(ov_m.slice.field, cav_sim::fluid_vis::FluidFieldSpec::FillFraction);
        assert_eq!(ov_m.volume.field, cav_sim::fluid_vis::FluidFieldSpec::FillFraction);
        let cmd_m = Command::View(ViewCommand::FluidVis { pane: 0, fluid: *ov_m });
        assert_eq!(engine.parse(&describe(&cmd_m, 0)), Ok(Request::Do(cmd_m)));

        engine.run_line("fluid mode smooth surface off octree off").unwrap();
        assert_eq!(engine.view(0).overlay.fluid.render_mode, cav_sim::fluid_vis::FluidRenderMode::Smooth);
        assert!(!engine.view(0).overlay.fluid.free_surface);
        assert!(!engine.view(0).overlay.fluid.octree_grid);
        assert!(engine.run_line("fluid mode invalid").is_err());
    }

    #[test]
    fn the_usage_lines_name_every_figure_and_every_pane_content() {
        // `show` and `figure` parse their word from `PaneContent::ALL` and `FigureKind::ALL`, so a
        // new plot works with no line here; their usage lines are written by hand and did not
        // follow it (docs/extending/a-plot.md, followed end to end).
        let choices = |usage: &str| -> Vec<String> {
            let open = usage.find('<').expect("a list of choices") + 1;
            let close = open + usage[open..].find('>').expect("its end");
            usage[open..close].split('|').map(str::to_owned).collect()
        };
        let usage_of = |name: &str| COMMANDS.iter().find(|doc| doc.name == name).expect(name).usage;
        let contents: Vec<String> = PaneContent::ALL.iter().map(|c| c.name().to_owned()).collect();
        let kinds: Vec<String> = FigureKind::ALL.iter().map(|k| k.name().to_owned()).collect();
        assert_eq!(choices(usage_of("show")), contents);
        assert_eq!(choices(usage_of("figure")), kinds);
        // Control: a line that lacks one of them is found.
        assert_ne!(choices("figure <signal|periodogram|cadence|view> to <file>"), kinds);
    }

    #[test]
    fn a_bad_line_says_what_was_expected_and_changes_nothing() {
        let bad = [
            ("", "empty"),
            ("view up", "usage: view <iso|top|bottom|north|south|east|west|home>"),
            ("view", "usage: view"),
            ("seek soon", "`soon` is not a number (seconds)"),
            ("select tower three", "not a tower number"),
            ("select body one", "not a body number"),
            ("panes many", "usage: panes <1|2|4>"),
            ("style x-ray", "usage: style <shaded|flat|xray|wireframe|paper>"),
            ("overlay depth 3", "`depth` follows `tree`"),
            ("section w 2", "`w` is not an axis"),
            ("section z", "usage: section"),
            ("overlay tree depth 4..2", "`4..2` runs backwards"),
            ("overlay tree depth deep", "`deep` is not a depth"),
            ("overlay tree fade sideways", "`sideways` is not a fade"),
            ("proj fisheye", "usage: proj <persp|ortho|toggle>"),
            ("view top @0", "counted from 1"),
            ("view top @two", "addressed as @1"),
            ("load nowhere", "not a library scene (room, void, infinite-floor, point, pass,"),
            ("get array.nothing", "has no field `nothing`"),
            ("help frobnicate", "not a command"),
        ];
        let mut engine = Engine::new();
        let before = engine.digest();
        for (n, (line, expected)) in bad.iter().enumerate() {
            let why = engine.run_line(line).unwrap_err();
            assert!(why.contains(expected), "`{line}`: `{why}` should contain `{expected}`");
            let errors =
                engine.log().select(&LogFilter { min_level: Some(Level::Error), ..LogFilter::default() });
            assert_eq!(errors.len(), n + 1, "`{line}` is logged as an error");
        }
        assert_eq!(engine.digest(), before);
        assert!(engine.journal().is_empty());
    }

    #[test]
    fn a_script_stops_at_the_first_failure() {
        let mut engine = Engine::new();
        let why = engine.run_script("panes 2; view top\n# a comment\nview sideways; panes 4").unwrap_err();
        assert!(why.starts_with("`view sideways`"), "{why}");
        assert_eq!(engine.panes(), 2, "the lines before the failure were applied");
        assert_eq!(engine.view(0).named(), Some(NamedView::Top));
        assert_eq!(engine.journal().len(), 2, "and the one after it was not");
    }

    #[test]
    fn queries_render_as_text() {
        let mut engine = Engine::new();
        assert_eq!(engine.run_line("get array.instrument.cycle").unwrap(), "2.0");
        assert!(engine.run_line("stats").unwrap().contains("\"towers\": 5"));
        assert!(engine.run_line("camera").unwrap().contains("\"projection\": \"Perspective\""));
        assert!(engine.run_line("schema").unwrap().contains("Length of the timeline, seconds."));
        let cycle = engine.run_line("schema array.instrument.cycle").unwrap();
        assert!(cycle.contains("\"x-unit\": \"s\"") && !cycle.contains("tower_height"), "{cycle}");
        let listed = engine.run_line("ls array.towers[1]").unwrap();
        // Its label, position and timing, and (since S3) its own instrument, none here.
        assert_eq!(listed.lines().count(), 4, "{listed}");
        assert!(listed.contains("label  =  \"tower 2\"  (text)"), "{listed}");
        assert!(listed.contains("position  =  [4.0,0.0,0.0] m  (vector of 3)"), "{listed}");
        assert!(engine.run_line("ls").unwrap().lines().count() == 8);
        assert!(engine.run_line("ls room.colour").unwrap_err().contains("it has: origin, size"));
        let scenes = engine.run_line("scenes").unwrap();
        assert!(scenes.contains("void") && scenes.contains("scenes/dev/infinite-floor.ron"));
        engine.run_script("seek 1; select tower 2").unwrap();
        let log = engine.run_line("log 1 info").unwrap();
        assert!(log.ends_with("select tower 2") && log.lines().count() == 1, "{log}");
        // The journal is JSON that replays to the same state.
        let journal: Vec<Command> = serde_json::from_str(&engine.run_line("journal").unwrap()).unwrap();
        assert_eq!(Engine::replay(&journal).unwrap().digest(), engine.digest());
    }

    #[test]
    fn a_caller_supplied_word_stays_one_word() {
        // Mutant: `word` returning its text unquoted lets the space and the `--limit` through.
        for text in ["C:/my dir/a b.json", "x --limit 5", "a;b"] {
            let line = format!("profile span {}", word(text).unwrap());
            assert_eq!(words(&line).unwrap(), ["profile", "span", text], "{line}");
        }
        // Control: spliced bare, the same text is several words.
        assert_eq!(words("profile span x --limit 5").unwrap().len(), 5);
        for bad in ["", "a\"b", "a\nb", "dir\\"] {
            assert!(word(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn quotes_keep_a_path_with_spaces_in_one_word() {
        assert_eq!(words("load void").unwrap(), ["load", "void"]);
        assert_eq!(words(r#"load "C:/my scenes/a pass.ron""#).unwrap(), ["load", "C:/my scenes/a pass.ron"]);
        assert_eq!(words(r#"  view   top  @2 "#).unwrap(), ["view", "top", "@2"]);
        assert_eq!(words(r#"get """#).unwrap(), ["get", ""], "an empty quoted word is a word");
        assert!(words(r#"load "unclosed"#).unwrap_err().contains("never closed"));
        // A script is not cut inside quotes.
        assert_eq!(statements(r#"load "a; b.ron"; panes 2"#), [r#"load "a; b.ron""#, "panes 2"]);
        assert_eq!(statements("panes 2;;\n view top \n"), ["panes 2", "view top"]);
        // An escaped quote does not end a string: this is one statement, a name with a quote,
        // a semicolon and what looks like two more commands in it. Control: without the
        // backslashes the same text is three statements.
        let sly = r#"set name "a\"; get duration; set name \"b""#;
        assert_eq!(statements(sly), [sly]);
        assert_eq!(statements(&sly.replace('\\', "")).len(), 3);
        assert_eq!(
            statements(r#"set name "a\\"; panes 2"#),
            [r#"set name "a\\""#, "panes 2"],
            "an escaped backslash"
        );
        assert_eq!(words(r#"load "my \"best\" scene.ron""#).unwrap(), ["load", r#"my "best" scene.ron"#]);
        assert_eq!(
            words(r#"load "C:\scenes\pass.ron""#).unwrap(),
            ["load", r"C:\scenes\pass.ron"],
            "a path keeps its backslashes"
        );
        // What `set` takes: JSON, or a bare word; what begins as JSON must be JSON.
        assert_eq!(value_of("pass").unwrap(), serde_json::json!("pass"));
        assert_eq!(value_of(r#""a\"b""#).unwrap(), serde_json::json!("a\"b"));
        assert_eq!(value_of("[1, 2]").unwrap(), serde_json::json!([1, 2]));
        assert_eq!(value_of("3rd").unwrap(), serde_json::json!("3rd"));
        for broken in [r#""open"#, "[1, 2", r#"{"a": }"#, r#""a" b"#] {
            assert!(value_of(broken).unwrap_err().contains("is not JSON"), "{broken}");
        }

        // End to end: a scene file in a folder whose name has a space.
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp/console test/my scenes");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("far void.ron");
        let mut scene = dev::void();
        scene.name = "far-void".into();
        std::fs::write(&path, scene.to_ron()).unwrap();
        let mut engine = Engine::new();
        let line = format!("load \"{}\"", path.display());
        engine.run_line(&line).unwrap();
        assert_eq!(engine.spec(), &scene);
        // Control: without the quotes the same path is several words, and is refused.
        let bare = format!("load {}", path.display());
        assert!(Engine::new().run_line(&bare).is_err());
    }

    #[test]
    fn a_comment_ends_at_its_line_whatever_it_holds() {
        // A comment with one `"` in it used to open a quote that swallowed the lines after it.
        let script = "panes 2\n# the 4\" pane; not a command\nview top\n  # last";
        assert_eq!(statements(script), ["panes 2", "view top"]);
        let mut engine = Engine::new();
        engine.run_script(script).unwrap();
        assert_eq!((engine.panes(), engine.view(0).named()), (2, Some(NamedView::Top)));
        // A `#` that does not start a statement is not a comment, and quotes still hold there.
        assert_eq!(statements("load \"a #1; b.ron\"; panes 2"), ["load \"a #1; b.ron\"", "panes 2"]);
        assert_eq!(statements("panes 2; # trailing; view top\npanes 4"), ["panes 2", "panes 4"]);
        // Control: the same line without the `#` is a statement with an unclosed quote, which
        // does take the rest of the script with it, and is refused.
        let bare = "panes 2\nthe 4\" pane\nview top";
        assert_eq!(statements(bare), ["panes 2", "the 4\" pane\nview top"]);
        assert!(Engine::new().run_script(bare).is_err());
    }

    #[test]
    fn launch_symmetric_follows_the_instrument_as_it_is_now() {
        use cav_sim::presets::{aice, aice_with_kicks, symmetric_launch};
        // The four things the rule reads. After each is changed the launch that was derived
        // for the preset is stale (a set moves nothing else: the control), and `launch
        // symmetric` derives it again from the instrument as it now is.
        for line in [
            "set array.instrument.kicks 4000",
            "set array.instrument.half_sequence 2",
            "set array.instrument.gravity 9.78",
            "set array.instrument.atom_mass 1.46e-25",
        ] {
            let mut engine = Engine::new();
            engine.run_line("preset aice").unwrap();
            engine.run_line(line).unwrap();
            let stale = engine.spec().array.instrument.clone();
            assert_eq!(stale.launch_velocity, aice().launch_velocity, "{line}");
            assert_ne!(stale.launch_velocity, symmetric_launch(&stale), "{line}");
            engine.run_line("launch symmetric").unwrap();
            let derived = engine.spec().array.instrument.clone();
            assert_eq!(derived.launch_velocity.to_bits(), symmetric_launch(&stale).to_bits(), "{line}");
            assert_eq!(
                derived,
                cav_sim::InstrumentSpec { launch_velocity: derived.launch_velocity, ..stale }
            );
            if line.contains("kicks") {
                // The preset at that kick number, by another road.
                assert_eq!(derived, aice_with_kicks(4000));
            }
        }
        // The kick number has a path, a unit and a range like any other field.
        let mut engine = Engine::new();
        assert_eq!(engine.run_line("get array.instrument.kicks").unwrap(), "1000");
        let schema = engine.run_line("schema array.instrument.kicks").unwrap();
        assert!(schema.contains("\"x-unit\": \"1\"") && schema.contains("kick number"), "{schema}");
        let why = engine.run_line("set array.instrument.kicks 0").unwrap_err();
        assert!(why.contains("array.instrument.kicks"), "{why}");
        // A whole number (George, 24 Nov 2026): a fraction is refused, never rounded.
        let why = engine.run_line("set array.instrument.kicks 1000.5").unwrap_err();
        assert!(why.contains("array.instrument.kicks") && why.contains("whole number"), "{why}");
        assert_eq!(engine.spec().array.instrument.kicks, 1000);
        // Control: a whole number is taken.
        engine.run_line("set array.instrument.kicks 1001").unwrap();
        assert_eq!(engine.spec().array.instrument.kicks, 1001);
    }

    #[test]
    fn the_log_does_not_offer_a_line_that_would_load_another_scene() {
        // A library scene: the described line loads it again.
        assert_eq!(describe(&Command::load(dev::void()), 0), "load void");
        // A scene that only shares a library name, or has none: no such line exists, and none is given.
        let mut edited = dev::void();
        edited.duration = 30.0;
        let described = describe(&Command::load(edited.clone()), 0);
        assert!(described.contains("not a library scene"), "{described}");
        assert_ne!(Engine::new().parse(&described), Ok(Request::Do(Command::load(edited))));
        let mut named = dev::void();
        named.name = "mine".into();
        assert!(describe(&Command::load(named), 0).contains("`mine`, not a library scene"));
    }
}
