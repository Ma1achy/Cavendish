//! Cavendish datasets: what a table of simulated data holds, and what a model may be shown.
//!
//! ## What this crate is for
//! Everything about datasets that is not the read itself. Today that is the **field reference**
//! ([`fields`]): every column a dataset can hold, with its table, dtype, shape, unit, role and
//! description, as one `const` ([`fields::REFERENCE`]); the leak-proof choice of inputs and targets
//! ([`fields::select`]) with its typed refusals ([`fields::DatasetError`]); and the three texts
//! generated from the reference (`docs/datasets/fields.md`, the Python stub
//! `python/cavendish/_fields.pyi` and MCP's `fields` tool) so that none of them can drift.
//! The **dataset spec** ([`spec`]), its vary laws ([`law`]), keyed scenes ([`scene`]), sources and
//! windows ([`source`], [`window`]), the event rows ([`events`]), the split ([`split`]) and the
//! ledger of failed scenes ([`ledger`]) are here (TASK-S11-13). Shards, manifests, the run cache and
//! `verify` join them in the later tasks of slice S11 (`docs/slices/S11.md` §2).
//!
//! ## What it may depend on
//! Of the workspace: `cav-core` and `cav-sim` (the scene and its read), and nothing else. Outside
//! it: `serde`, `serde_json`, `ron` (the spec's text) and `sha2` (the split's hash, later the
//! manifest's digests). It must not
//! depend on the engine, the renderer, the plots or the window: a dataset is built *by* the engine
//! (`cav_engine::dataset`), and this crate says what the build makes. The field reference is plain
//! data; the spec, scenes and windows use both workspace crates.
//!
//! ## Frames and units
//! SI throughout; the world's frame is x east, y north, z up; phases are radians; times are
//! seconds on the scene's clock (`docs/ARCHITECTURE.md`). A field's unit is in its row of the
//! reference, never implied.

#![warn(missing_docs)]
// A failed scene is a ledger `Entry` (about 130 bytes) and is the rare path: boxing it would only
// add noise at every call and test.
#![allow(clippy::result_large_err)]

pub mod events;
pub mod fields;
pub mod law;
pub mod ledger;
pub mod portable;
pub mod scene;
pub mod source;
pub mod spec;
pub mod split;
pub mod window;

pub use scene::{Dataset, Made, scene_seed, sha256_hex};
pub use source::WindowOut;
pub use spec::{DatasetSpec, SpecError};
