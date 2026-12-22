//! The Cavendish renderer: the array, the room, the infinite floor and the bodies of a scene,
//! drawn in three dimensions. The big-scene renderer of REBUILD §5 grows from here.
//!
//! One entry point, [`Renderer::draw`], draws a [`Frame`] into a [`PaneTarget`]'s texture. The app
//! shows that texture in a pane; `cav render` and MCP `render_view` read it back and encode a PNG
//! ([`Renderer::render_png`]). Nothing here knows about windows or egui.
//!
//! ## What this crate is for
//! Turning a scene spec and a view into pixels in a texture, with or without a window: the
//! camera, the drawables of a scene (towers, room, floor, bodies, marks) and the renderer that
//! draws them and encodes PNGs.
//!
//! ## What it may depend on
//! Of the workspace, `cav-core`, `cav-prof`, `cav-sim` and `cav-gpu` (`cav-validate` and
//! `cav-memtest` in its tests).
//! It must not depend on the engine, and must not hold anything that knows about windows, egui
//! or plots: the app and `cav-plot` sit above it.

#![warn(missing_docs)]

pub mod aerial;
pub mod ao;
pub mod atmosphere;
pub mod auto_exposure;
pub mod bloom;
pub mod camera;
pub mod clouds;
pub mod colour;
pub mod daylight;
pub mod emitter_splat;
pub mod exposure;
pub mod fluid;
pub mod fluid_response;
pub mod fluid_vis;
pub mod gpu_time;
pub mod haze;
pub mod hdr;
pub mod light_flood;
pub mod light_shadow;
pub mod light_topk;
pub mod light_volume;
pub mod look;
pub mod path;
pub mod pieces;
pub mod rain;
pub mod renderer;
pub mod rig;
pub mod scene;
pub mod sky;
pub mod sun_shadow;
pub mod sway;
pub mod sway_lt;
pub mod tracked;
pub mod voxel_colour;
pub mod world;

pub use camera::{Camera, PaneRect, pane_rects};
pub use pieces::{PieceGpuStats, PieceInstance, PieceLocalMesh, PieceLod, PieceShadowGpu, PieceVertex};
pub use renderer::{
    COLOUR_FORMAT, Frame, GpuVramSnapshot, PaneTarget, RenderFrameStats, Renderer, SceneBufferStats,
    decode_png, encode_png, is_float_depth, reversed_z_depth_bias,
};
pub use rig::{RigDrawBatch, RigGpuStats, RigInstance, RigLod, select_rig_lod};
pub use scene::{
    BACKGROUND_SRGB, BODY_RADIUS, BODY_SRGB, Drawables, MAX_MARKS, PAPER_SRGB, Part, decimation, drawables,
    drawables_at, mark_step, tower_srgb,
};
