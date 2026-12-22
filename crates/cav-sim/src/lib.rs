//! Cavendish simulation: scenes as data, and what the instrument reads from them. The scene spec
//! with its schema and paths, motions, presets, the schedule and its predicted spectral window,
//! the read of a scene into a signal, bundles, the view spec and the built-in scene library.
//! Voxel bodies (S3) with their representations and `Exact` bodies (S5, [`shape`], [`exact`]) and
//! how they are drawn ([`body_draw`]); the world volume of static matter (S4) read as one octree
//! with levels of detail, on a plane or a planet (S5, [`world`]); dynamics and fluids arrive with
//! their slices.
//!
//! ## What this crate is for
//! What a scene *is* and what the instrument reads from it: the scene spec, its validation and its
//! built-in library; motions; edits by path with their units and stages; the schedule of every
//! tower's shots; presets; the read (the forward model applied to a scene); bundles; the view
//! spec that says how a scene is looked at; and the mosaic that says how a figure is divided
//! into viewports ([`mosaic`]: pure data, with split, close, swap and resize as functions); the
//! scene tree's folders ([`folders`]: scene data for people, which the read ignores); and the
//! world ([`world`]): its pieces and base, the octree and each tower's walk on one ledger, the
//! chunks' own trees, the rings tier, the local expansion, the clipmap and the LOD views and
//! overlay's boxes ([`world::lod_view::LodFrame`]); and the spherical atmosphere medium as
//! validated scene data ([`atmosphere::AtmosphereSpec`], S21).
//!
//! ## What it may depend on
//! Of the workspace, `cav-core` only (`cav-validate` in its tests). Outside it, `rayon` for the
//! read's one pool of threads ([`pool`], the only place it is used).
//! It must not hold commands, queries, history or caching (those are the engine's), nor anything
//! that draws or touches a GPU. Its state is three things: [`assets`], the large mesh files this
//! session was given, by the hash of their bytes (input, not a cache of anything computed);
//! [`pool`]'s workers, made once and kept for the process, which hold nothing between steps; and
//! the one memo of [`live`]: the solo tracks a thread asked for lately, kept so that a drawing
//! that asks a stepped live body's pose every frame runs its law once and not once a frame (a
//! pure function's answers: it never changes one, and a test holds that).

#![warn(missing_docs)]

pub mod assets;
pub mod atmosphere;
pub mod audio;
pub mod body_draw;
pub mod bundle;
pub mod channels;
mod curve;
pub mod dev;
pub mod dynamics;
pub mod events;
pub mod exact;
pub mod fluid_vis;
pub mod folders;
pub mod import;
pub mod json_f64;
pub mod library;
pub mod live;
pub mod look;
pub mod materials;
pub mod mosaic;
pub mod motion;
pub mod motion_tree;
pub mod night_sky;
pub mod noise;
pub mod orientation;
pub mod paths;
pub mod pieces;
pub mod pool;
pub mod pose;
pub mod presets;
pub mod probe;
pub mod profile;
pub mod read;
pub mod rig;
pub mod road;
pub mod schedule;
pub mod shape;
mod shift;
pub mod sky;
pub mod spec;
pub mod starters;
pub mod sway_ledger;
pub mod sway_lt;
pub mod time_serde;
pub mod timing;
pub mod vehicle;
pub mod view;
pub mod voxel_view;
pub mod weather;
pub mod world;

pub use atmosphere::AtmosphereSpec;
pub use audio::{
    AudioOverlayFrame, AudioProbeOverlay, AudioRayKind, AudioRayOverlay, AudioSourceMarker,
    EmitterDirectivity, EmitterGainLaw, EmitterPlacement, FanTypeSpec, MAX_AUDIO_OVERLAY_PROBES,
    MAX_AUDIO_OVERLAY_RAYS, MAX_EMITTER_FREQUENCY_HZ, MAX_EMITTER_POWER_W, MAX_EMITTER_RPM,
    MAX_EMITTER_SAMPLE_INDEX, MAX_EMITTER_SEED, MAX_EMITTER_SPEED_M_S, MAX_EMITTER_U_STAR_M_S,
    MAX_MANIFEST_ENTRIES, MAX_MANIFEST_FRAME_COUNT, MAX_MANIFEST_SAMPLE_RATE_HZ, MAX_SCENE_EMITTERS,
    SampleEntrySpec, SampleManifestSpec, SoundEmitterKind, SoundEmitterSpec,
};
pub use channels::{Channel as SourceChannel, Injection, Towers};
pub use dynamics::{Collider, ContactRef, ContactRole, ContactSpec, DynamicsSpec, SleepSpec, Tier};
pub use folders::{FolderEdit, FolderGroup, FolderItem, FolderSpec};
pub use library::{LIBRARY, LibraryScene, inline, load};
pub use live::Live;
pub use materials::{
    AcousticMaterialError, BlendFaces, BlendSpec, ColourRuleSpec, ElasticSlab, GlowMode, GlowSpec,
    MaterialSpec, SwayKind, SwayRuleSpec,
};
pub use motion::{ModeSpec, Motion};
pub use motion_tree::{Between, CurveKind, Cycle, Ease, Key, Piece, Point, Stop, TimeMap};
pub use night_sky::NightSkySpec;
pub use noise::{NoiseModel, NoiseSpec};
pub use orientation::Orientation;
pub use pose::Poses;
pub use profile::{OutlineSpec, PathCurve, Point2, ProfileSpec, SweepPath};
pub use read::AcousticCouplingControl;
pub use rig::{
    BendingMode, BoneSpec, ChainBeamSpec, CompiledRig, DEFAULT_BRANCH_COUNT, DEFAULT_BRANCH_MASS_KG,
    DEFAULT_BRANCH_PIECES, DEFAULT_FALLBACK_SWAY_DAMPING_RATIO, DEFAULT_FOLIAGE_MASS_KG,
    DEFAULT_FOLIAGE_SCAFFOLD_RADIUS_M, DEFAULT_NEAR_RADIUS_M, DEFAULT_STEM_MASS_KG, DEFAULT_STEM_PIECES,
    Gait, GeneratedTreeRig, MAX_BONES, RigSpec, Rigged, RiggedGradedLedger, Skin, SwayJointSpec, SwaySpec,
    SwayWindProfile, SwayWindSpec, Swing, TreeCrownShape, TreeMassBreakdown, TreeRigSpec, chain_modes,
    chain_modes_with, single_material_library_tree_masses,
};
pub use shape::{Axis, PlatonicSolid, Representation, ShapeKind, ShapeSpec};
pub use sky::{CloudRungSpec, SiteSpec, SkyDateSpec, SkySpec, SkyTimeSpec, TimeOfDayPreset};
pub use spec::{
    ArraySpec, BodySpec, FloorKind, FloorSpec, GapSpec, InstrumentOverride, InstrumentSpec, JitterKind,
    JitterModel, JitterSpec, RoomSpec, SPEC_VERSION, SceneSpec, ScheduleOverride, ScheduleSpec, SignSpec,
    SpecError, Target, TimingSpec, TowerSpec, WindowSpec,
};
pub use sway_ledger::{
    FarMergeSwaySource, SwayFarMergeRig, SwayLedger, SwayPromotion, SwayTowerMergePlan, TowerSwayLedger,
    evaluate_sway_samples, promote_rig, visual_material_sway_bound,
};
pub use view::{
    DrawStyle, FOV_Y_DEGREES, FRAMING_ASPECT, FRAMING_MARGIN, NamedView, PaneContent, Projection, SceneView,
    ViewSpec,
};
pub use weather::{
    CloudKind, CloudWeatherSpec, GroundFogSpec, HeightFogSpec, WeatherPreset, WeatherSpec, WeatherWindSpec,
};
