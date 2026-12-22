//! The Cavendish application: an egui shell around the engine.
//!
//! [`Shell`] is the application without a window: its state, its input handling and its drawing,
//! all against an `egui::Ui` and a [`PaneSurface`]. [`app::App`] is it inside eframe: [`window`]
//! puts that in a native window, and [`platform`] (on `wasm32`) on a browser page's canvas;
//! [`headless::Headless`] draws it into a texture for screenshots and tests.
//!
//! ## What this crate is for
//! The window: the menus, the outliner, the properties and their editors (made from the scene
//! spec's schema), the timeline with a lane per tower, the panes and the console; and the editor
//! of S18 around them: the keyboard model of `docs/design/keyboard.md` ([`keyboard`]), the
//! actions, tools and layouts as data (`ui/*.ron`: [`actions`], [`tools`], [`layouts`]), the
//! palette, the camera's moves ([`camera`]) and the editor's windows ([`dialogs`]); and the
//! workspace of S20: the mosaic's window side (splitters, pop-out and dock, maximise: `panels`),
//! each viewport's header ([`header`]) and navigation gizmo ([`navgizmo`]), the floating tool
//! palette ([`tool_palette`]), the transport ([`transport`]), and the physical first-person camera
//! ([`first_person`], [`walk`], [`occupancy`]). Lengths on screen are egui points; times are
//! seconds on the scene's clock; positions in the world are metres in its frame (x east, y north,
//! z up).
//!
//! ## What it may depend on
//! Every other library crate of the workspace (`cav-core`, `cav-audio`, `cav-prof`, optional
//! `cav-prof-alloc` behind `prof-alloc`, `cav-sim`, `cav-engine`, `cav-gpu`, `cav-render`,
//! `cav-plot`), and nothing may depend on it: the command line and the MCP server do not link the
//! window. It must hold no scene state of its own: whatever a panel does is a
//! [`cav_engine::Command`], and whatever it shows is a reply.

#![warn(missing_docs)]

pub mod actions;
pub mod app;
pub mod audio_scene;
pub mod camera;
pub mod dialogs;
pub mod editors;
pub mod env_audio;
pub mod first_person;
pub mod header;
pub mod headless;
pub mod icons;
pub mod inspector;
pub mod keyboard;
pub mod lane;
pub mod layouts;
pub mod menus;
pub mod navgizmo;
pub mod occupancy;
pub mod outliner;
pub mod palette;
mod panels;
pub mod sheet;
pub mod sky_panel;
pub use panels::{MAX_OUTLINE_ROWS, MIN_FLOAT, MIN_VIEWPORT, VIEWPORT_MENU, splitter_moved};
pub use shell::HeaderControl;
/// The outliner's words, for its tests: what a tower's row says, and whether a scene reads
/// nothing; and the side panels' scroll area, with and without its bar's width reserved. Not an
/// interface.
#[doc(hidden)]
pub mod panels_for_tests {
    pub use crate::panels::{scrolling, silent, tower_detail, world_rows};
}
pub mod panes;
pub mod profiler_bench;
pub use cav_plot::plots;
pub mod shell;
pub mod theme;
pub mod timeline;
pub mod tool_palette;
pub mod tools;
pub mod transport;
pub mod walk;

pub mod address;
// The platform seam: the application's entry and what it does around each frame. Natively next
// to nothing (the window is `main.rs`); in a page, eframe's web runner, the address's `#exec`,
// downloads, the forward stage's workers.
#[cfg(not(target_arch = "wasm32"))]
#[path = "platform/native.rs"]
pub mod platform;
#[cfg(target_arch = "wasm32")]
#[path = "platform/web.rs"]
pub mod platform;
// The native window and its command line (the `cav-app` binary); a page has neither.
#[cfg(not(target_arch = "wasm32"))]
#[path = "window/native.rs"]
pub mod window;
#[cfg(target_arch = "wasm32")]
#[path = "window/web.rs"]
pub mod window;
// Live audio output (`TASK-S31-03`): `cpal` device stream natively, unavailable in a browser page
// until `TASK-S31-09`'s AudioWorklet host lands.
#[cfg(not(target_arch = "wasm32"))]
#[path = "audio/native.rs"]
pub mod audio;
#[cfg(target_arch = "wasm32")]
#[path = "audio/web.rs"]
pub mod audio;

pub use panes::{GpuPanes, NoSurface, PaneSurface};
pub use shell::{APP_COMMANDS, ConsoleFilter, Layout, Shell};
