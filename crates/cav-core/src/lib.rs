//! Cavendish core: units, maths, the instrument's geometry and the forward model.
//!
//! `f64` vectors and matrices for cameras and frames, the default array and room, the physical
//! constants with their sources, the forward model (flight, arms, the propagation integral, the
//! audited read and the channels), spectra (FFT, Lomb–Scargle, the non-uniform FFT), the closed
//! forms of a cadence's spectral window with keyed random numbers, and `.npy` files; the voxel
//! tree, its shapes, the voxeliser, cut cells and their clippers, the cube kernel and the read of
//! a voxel body (S3, S5); the world volume's chunks and bricks (S4) and the summaries of its
//! octree's nodes (S5); the polyhedral closed form (S5), and for a linear density (S6); density as
//! a function of position and its exact cell moments (S6); the analytic bodies by closed forms and
//! exact 1-D integrals of Carlson's integrals (S29); the Rayleigh wave of a half-space and its
//! gravity potential below and above the surface (S12).
//!
//! ## What this crate is for
//! The numbers and the physics every other crate shares: `f64` vectors and matrices, the physical
//! constants with their sources, the default array and room, the forward model (flight, arms, the
//! propagation integral, the channels), spectra of unevenly sampled series, the cadence of a
//! schedule (keyed random numbers, spectral windows) and `.npy` files; the voxel tree, its shapes
//! and the cube kernel; the boundary cells clipped exactly and their moments and pieces
//! (`voxel::cut`), and the `Pieces` read with its ledger (`voxel::kernel`); the world volume's
//! chunks, bricks and region-file bytes (`voxel::world`, `voxel::region`), a chunk as packed
//! columns (`voxel::packed`) and a node's summary of its matter (`voxel::summary`); the gravity of a uniform or linearly graded polyhedron in closed
//! form (`polyhedral`, `polyhedral::linear`) and a closed mesh's exact moments (`polyhedral`); the
//! ellipsoid, ring, rod, sheet, disc and solids of revolution as exact potentials, `g` and `T` from
//! jets, with their exact moments (`analytic`); sine and cosine of turns, the same bits on every
//! platform (`trig`, S29); time as whole spans and an offset, with phases reduced exactly (`time`, S29);
//! a material's density field, its noise and hashes, and the exact moments of each leaf under it
//! (`density`), read by `voxel::graded`; the fundamental Rayleigh wave of a homogeneous half-space
//! (speed, `γ`, the traction-free field) and the potential, acceleration and vertical gradient it
//! makes in closed form (`rayleigh`, S12); a world as a recipe of layers, as data, made into chunks
//! that are the same bits on every platform (`recipe`, S25); the Sun's and Moon's directions and the
//! Moon's phase at a UTC instant and a site, to rendering grade (`sky`, S21); the photometric unit of the
//! look in lux, the pre-exposure that is a function of the sky state, the framebuffer cap and the
//! night tone, with a reference model of the half-float chain (`photometry`, S21); the spherical
//! lookup-table atmosphere (Hillaire 2020 / Bruneton 2008: Rayleigh, Koschmieder Mie and ozone, the
//! four `f32` LUTs and the order-by-order and white-furnace references, `atmosphere`, S21); the
//! wind-field trait and the stateless seekable analytic boundary-layer wind field (`wind`, S6:
//! logarithmic and power-law vertical mean shear plus keyed Kaimal gust sinusoids with
//! frozen-turbulence advection delay); single-leaf acoustic material physics (`acoustics`, S31:
//! areal mass, plate bending stiffness, coincidence frequency, limp-leaf mass-law and Sharp's
//! coincidence-damped transmission loss with flanking caps, portable bit-exact arithmetic).
//!
//! ## What it may depend on
//! No other workspace crate, and no outside crate either (`cav-validate` in its tests only).
//! It must not hold anything that knows about a scene's file format, a GPU, a window or the
//! engine: serde, wgpu and egui stay out, so that the hot numerical crate compiles fast and can
//! be optimised on its own.

#![warn(missing_docs)]

pub mod acoustics;
pub mod analytic;
pub mod anchors;
pub mod atmosphere;
pub mod cadence;
pub mod clouds;
pub mod constants;
pub mod defaults;
pub mod density;
pub mod fluid;
pub mod forward;
pub mod maths;
pub mod npy;
pub mod photometry;
pub mod polyhedral;
pub mod portable;
pub mod prefab;
pub mod rain;
pub mod rayleigh;
pub mod recipe;
pub mod sky;
pub mod spectrum;
pub mod sway;
pub mod time;
pub mod trig;
pub mod voxel;
pub mod wind;

pub use maths::{Mat4, Pose, Quat, Vec3};
