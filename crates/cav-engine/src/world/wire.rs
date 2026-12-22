//! The world streaming and auto-light jobs as compact lossless bytes, so that they can run off
//! the caller's thread in a browser Web Worker pool (`cav-app/web/worker.js`) with zero
//! `SharedArrayBuffer`.
//!
//! Each worker keeps up to [`MAX_WORKER_WORLDS`] cached `(Arc<World>, Arc<SharedCoarseMemo>)`
//! entries keyed by `world_hash`, plus its thread-local `SURFACE_MESHER` (`super::SURFACE_MESHER`).
//! `WorldSpec` JSON is sent to a worker once per world load via [`with_world`]; subsequent
//! `(level, ChunkKey)` chunk/brick/surface jobs and `LightTree` emitter builds carry only the
//! `world_hash` and job parameters.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;
use std::sync::Arc;

use cav_core::voxel::coarse::mesh::SurfaceMesh;
use cav_core::voxel::tree::Leaf;
use cav_core::voxel::world::{Brick, CHUNK_CELLS, ChunkCells, ChunkKey, MAX_MATERIALS};
use cav_sim::world::cut::NodeInfo;
use cav_sim::world::emitters::EmitterTree;
use cav_sim::world::light::flat::FlatLight;
use cav_sim::world::light::{CutRule, LightParams};
use cav_sim::world::live_cut::LiveCut;
use cav_sim::world::{World, WorldSpec};

use super::{Made, SharedCoarseMemo, Want, make_one};

/// Maximum cached worlds per worker (`1` active world at a time keeps memory tightly bounded).
const MAX_WORKER_WORLDS: usize = 1;
/// Maximum serialized specs retained in the main-thread registry (strictly above
/// `MAX_WORKER_WORLDS` / `MAX_SLOT_WORLDS`).
const MAX_HELD_WORLDS: usize = 8;
/// Maximum per-worker `SharedCoarseMemo` byte budget (`24 MiB`, avoiding unbounded `512 MiB`
/// per-worker coarse cache growth across up to 6 browser Web Workers).
const WORKER_MEMO_MAX_BYTES: usize = 24 * 1024 * 1024;

const KIND_NOTHING: u8 = 0;
const KIND_SET_WORLD: u8 = 1;
const KIND_MAKE_ONE: u8 = 2;
const KIND_LIGHT_TREE: u8 = 3;
const KIND_CUT_ERROR: u8 = 4;
const KIND_CUT_ERROR_WITH_BRICK: u8 = 5;

const MADE_NONE: u8 = 0;
const MADE_CHUNK: u8 = 1;
const MADE_BRICK: u8 = 2;
const MADE_COARSE: u8 = 3;
const MADE_REFUSED: u8 = 4;

const LIGHT_EMPTY: u8 = 1;
const LIGHT_ACTIVE: u8 = 2;
const LIGHT_ERR: u8 = 3;

const CUT_OK: u8 = 1;
const CUT_ERR: u8 = 2;

/// Somewhere world streaming and emitter-tree jobs run off the caller's thread: in a page, the
/// application's multi-core Web Worker pool.
pub trait Remote {
    /// Hands over a job's request; returns a ticket for [`Self::take`]. Never waits.
    fn send(&self, request: Vec<u8>) -> u64;
    /// Polls/pumps any pending remote replies once before draining ready tickets.
    fn flush(&self) {}
    /// Returns the answer to `ticket` (what [`serve`] produced) once available, consuming it.
    fn take(&self, ticket: u64) -> Option<Vec<u8>>;
    /// Returns the answer to an already-pumped `ticket` without driving another pool pump.
    fn take_ready(&self, ticket: u64) -> Option<Vec<u8>> {
        self.take(ticket)
    }
    /// Discards any pending or completed state for `ticket` when the caller abandons the job.
    fn cancel(&self, _ticket: u64) {}
    /// Number of parallel worker lanes available behind this remote.
    fn workers(&self) -> usize {
        2
    }
}

thread_local! {
    static REMOTE: RefCell<Option<Rc<dyn Remote>>> = const { RefCell::new(None) };
    static WORLD_SPECS: RefCell<VecDeque<(u64, Arc<[u8]>)>> = const { RefCell::new(VecDeque::new()) };
    static WORKER_WORLDS: RefCell<VecDeque<CachedWorkerWorld>> = const { RefCell::new(VecDeque::new()) };
}

struct CachedWorkerWorld {
    hash: u64,
    world: Arc<World>,
    coarse_memo: Arc<SharedCoarseMemo>,
}

/// Installs the off-thread remote runner for world streaming jobs on this thread.
pub fn install(remote: Rc<dyn Remote>) {
    REMOTE.with_borrow_mut(|installed| *installed = Some(remote));
}

/// Returns the world remote installed on this thread, if any.
#[must_use]
pub fn remote() -> Option<Rc<dyn Remote>> {
    REMOTE.with_borrow(Clone::clone)
}

/// Computes a full-specification 64-bit cache key for worker [`World`] + [`SharedCoarseMemo`]
/// caching. Unlike [`WorldSpec::hash`], which omits visual appearance/base overrides for disk
/// cache stability, this key distinguishes changes to `base`, material `colour`, `glow`, and
/// `colour_rules`.
#[must_use]
pub fn spec_cache_key(spec: &WorldSpec) -> u64 {
    spec.full_spec_hash()
}

/// Caches the serialized [`WorldSpec`] JSON for `world_key` on the caller thread so
/// [`world_bytes`] can prepend [`with_world`] once per worker slot that has not yet seen
/// `world_key`. Maintains LRU order up to [`MAX_HELD_WORLDS`].
pub fn hold_world(world_key: u64, spec: &WorldSpec) {
    let hit = WORLD_SPECS.with_borrow_mut(|q| {
        let pos = q.iter().position(|(h, _)| *h == world_key)?;
        let entry = q.remove(pos).expect("valid index");
        q.push_back(entry);
        Some(())
    });
    if hit.is_some() {
        return;
    }
    let bytes: Arc<[u8]> = serde_json::to_vec(spec).expect("WorldSpec is JSON").into();
    WORLD_SPECS.with_borrow_mut(|q| {
        if let Some(pos) = q.iter().position(|(h, _)| *h == world_key) {
            q.remove(pos);
        }
        while q.len() >= MAX_HELD_WORLDS {
            q.pop_front();
        }
        q.push_back((world_key, bytes));
    });
}

/// Whether `world_key` currently has a serialized [`WorldSpec`] held in the registry.
#[must_use]
pub fn has_world(world_key: u64) -> bool {
    WORLD_SPECS.with_borrow(|q| q.iter().any(|(h, _)| *h == world_key))
}

/// Returns the cached serialized [`WorldSpec`] JSON for `world_key`, refreshing its LRU position.
#[must_use]
pub fn world_bytes(world_key: u64) -> Option<Arc<[u8]>> {
    WORLD_SPECS.with_borrow_mut(|q| {
        let pos = q.iter().position(|(h, _)| *h == world_key)?;
        let entry = q.remove(pos).expect("valid index");
        let bytes = Arc::clone(&entry.1);
        q.push_back(entry);
        Some(bytes)
    })
}

/// Returns the `world_hash` required by `request` if it is a world, light-tree, or cut-error job.
#[must_use]
pub fn needs_world(request: &[u8]) -> Option<u64> {
    let kind = *request.first()?;
    if !matches!(kind, KIND_MAKE_ONE | KIND_LIGHT_TREE | KIND_CUT_ERROR | KIND_CUT_ERROR_WITH_BRICK) {
        return None;
    }
    let bytes: [u8; 8] = request.get(1..9)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Returns a spatial subtree affinity key for `KIND_MAKE_ONE` and `KIND_CUT_ERROR*` jobs so
/// `Lane` routes `L0`..`L2` jobs sharing the same `L2` ancestor (and `L3+` bricks by `(level, key)`)
/// to the same warm worker slot while still allowing idle workers to steal work when busy.
#[must_use]
pub fn request_affinity(request: &[u8]) -> Option<u64> {
    let mut r = Reader { bytes: request, at: 0 };
    let mut kind = r.byte().ok()?;
    if kind == KIND_SET_WORLD {
        let _hash = r.u64().ok()?;
        let len = usize::try_from(r.u64().ok()?).ok()?;
        let _ = r.take(len).ok()?;
        kind = r.byte().ok()?;
    }
    let (level, key) = match kind {
        KIND_MAKE_ONE => {
            let _hash = r.u64().ok()?;
            let _use_cut = r.byte().ok()?;
            let _surface_min_level = r.byte().ok()?;
            (r.byte().ok()?, r.key().ok()?)
        }
        KIND_CUT_ERROR => {
            let _hash = r.u64().ok()?;
            (r.byte().ok()?, r.key().ok()?)
        }
        KIND_CUT_ERROR_WITH_BRICK => {
            let _hash = r.u64().ok()?;
            let _surface_min_level = r.byte().ok()?;
            (r.byte().ok()?, r.key().ok()?)
        }
        _ => return None,
    };
    let (bucket, anchor) =
        if level <= 2 { (2u8, cav_sim::world::clipmap::ancestor(level, key, 2)) } else { (level, key) };
    let mut h = splitmix64(u64::from(bucket));
    h = splitmix64(h ^ (anchor.x as u64));
    h = splitmix64(h ^ (anchor.y as u64));
    Some(splitmix64(h ^ (anchor.z as u64)))
}

/// Prepends world setup (`hash`, `spec_json`) before `request` so a worker caches `Arc<World>` and
/// `SharedCoarseMemo` once per world load.
#[must_use]
pub fn with_world(request: &[u8], hash: u64, spec_json: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + 8 + 8 + spec_json.len() + request.len());
    out.push(KIND_SET_WORLD);
    out.extend_from_slice(&hash.to_le_bytes());
    out.extend_from_slice(&(spec_json.len() as u64).to_le_bytes());
    out.extend_from_slice(spec_json);
    out.extend_from_slice(request);
    out
}

/// Encodes a streaming chunk/brick/surface job for `want` on world `world_hash`.
#[must_use]
pub fn make_request(world_hash: u64, use_cut: bool, surface_min_level: u8, want: Want) -> Vec<u8> {
    let mut out = Vec::with_capacity(36);
    out.push(KIND_MAKE_ONE);
    out.extend_from_slice(&world_hash.to_le_bytes());
    out.push(u8::from(use_cut));
    out.push(surface_min_level);
    out.push(want.0);
    for c in want.1.to_array() {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out
}

/// Encodes a cut-error (`NodeInfo`, geometric error, appearance error) job for `want` on world `world_hash`.
#[must_use]
pub fn cut_error_request(world_hash: u64, want: Want) -> Vec<u8> {
    let mut out = Vec::with_capacity(34);
    out.push(KIND_CUT_ERROR);
    out.extend_from_slice(&world_hash.to_le_bytes());
    out.push(want.0);
    for c in want.1.to_array() {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out
}

/// Encodes a cut-error job for `want` on `world_hash` that also piggybacks the compact visual
/// [`Brick`] when `1 <= want.0 < surface_min_level`, eliminating a second `KIND_MAKE_ONE` trip.
#[must_use]
pub fn cut_error_with_brick_request(world_hash: u64, surface_min_level: u8, want: Want) -> Vec<u8> {
    let mut out = Vec::with_capacity(35);
    out.push(KIND_CUT_ERROR_WITH_BRICK);
    out.extend_from_slice(&world_hash.to_le_bytes());
    out.push(surface_min_level);
    out.push(want.0);
    for c in want.1.to_array() {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out
}

/// Encodes an [`EmitterTree`] + [`FlatLight`] initial build job for `world_hash`.
#[must_use]
pub fn light_request(
    world_hash: u64,
    params: LightParams,
    resident: &BTreeMap<ChunkKey, Arc<ChunkCells>>,
) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(64 + resident.len() * 64));
    w.byte(KIND_LIGHT_TREE);
    w.u64(world_hash);
    w.f64(params.pitch);
    for v in params.origin {
        w.f64(v);
    }
    w.f64(params.epsilon);
    w.u32(u32::try_from(params.max_nodes).unwrap_or(u32::MAX));
    w.byte(match params.rule {
        CutRule::Gate => 0,
        CutRule::GateOnly => 1,
        CutRule::Fit => 2,
    });
    w.byte(u8::from(params.shadows));
    w.u32(u32::try_from(params.strata).unwrap_or(1));
    w.u32(u32::try_from(resident.len()).unwrap_or(u32::MAX));
    for cells in resident.values() {
        w.cells(cells);
    }
    w.0
}

fn cache_worker_world(hash: u64, spec: &WorldSpec) -> (Arc<World>, Arc<SharedCoarseMemo>) {
    WORKER_WORLDS.with_borrow_mut(|q| {
        if let Some(pos) = q.iter().position(|entry| entry.hash == hash) {
            let entry = q.remove(pos).expect("valid index");
            let pair = (Arc::clone(&entry.world), Arc::clone(&entry.coarse_memo));
            q.push_back(entry);
            return pair;
        }
        let world = Arc::new(World::new(spec));
        let coarse_memo = Arc::new(SharedCoarseMemo::default());
        coarse_memo.set_max_bytes(WORKER_MEMO_MAX_BYTES);
        while q.len() >= MAX_WORKER_WORLDS {
            q.pop_front();
        }
        q.push_back(CachedWorkerWorld {
            hash,
            world: Arc::clone(&world),
            coarse_memo: Arc::clone(&coarse_memo),
        });
        (world, coarse_memo)
    })
}

fn get_worker_world(hash: u64) -> Option<(Arc<World>, Arc<SharedCoarseMemo>)> {
    let found = WORKER_WORLDS.with_borrow_mut(|q| {
        let pos = q.iter().position(|entry| entry.hash == hash)?;
        let entry = q.remove(pos).expect("valid index");
        let pair = (Arc::clone(&entry.world), Arc::clone(&entry.coarse_memo));
        q.push_back(entry);
        Some(pair)
    });
    if found.is_some() {
        return found;
    }
    let spec_bytes = world_bytes(hash)?;
    let spec = serde_json::from_slice::<WorldSpec>(&spec_bytes).ok()?;
    Some(cache_worker_world(hash, &spec))
}

/// Runs a world streaming or light-tree request and encodes the answer as bytes.
#[must_use]
pub fn serve(request: &[u8]) -> Vec<u8> {
    let mut r = Reader { bytes: request, at: 0 };
    let Ok(mut kind) = r.byte() else { return vec![KIND_NOTHING] };
    // Allow at most one leading `KIND_SET_WORLD` setup header so hostile stacked headers
    // cannot recurse unboundedly.
    if kind == KIND_SET_WORLD {
        let Ok(hash) = r.u64() else { return vec![KIND_NOTHING] };
        let Ok(len) = r.u64() else { return vec![KIND_NOTHING] };
        let Ok(len) = usize::try_from(len) else { return vec![KIND_NOTHING] };
        let Ok(json) = r.take(len) else { return vec![KIND_NOTHING] };
        let already = WORKER_WORLDS.with_borrow(|q| q.iter().any(|e| e.hash == hash));
        if !already {
            let Ok(spec) = serde_json::from_slice::<WorldSpec>(json) else {
                return vec![KIND_NOTHING];
            };
            let _ = cache_worker_world(hash, &spec);
        }
        let Ok(next_kind) = r.byte() else { return vec![KIND_NOTHING] };
        if next_kind == KIND_SET_WORLD {
            return vec![KIND_NOTHING];
        }
        kind = next_kind;
    }
    let body_len = r.bytes.len();
    match kind {
        KIND_MAKE_ONE => {
            let Ok(hash) = r.u64() else { return encode_refused("malformed world job header") };
            let use_cut = match r.byte() {
                Ok(0) => false,
                Ok(1) => true,
                Ok(other) => return encode_refused(&format!("invalid use_cut flag {other}")),
                Err(_) => return encode_refused("malformed world job flags"),
            };
            let Ok(surface_min_level) = r.byte() else {
                return encode_refused("malformed world job surface level");
            };
            let Ok(level) = r.byte() else { return encode_refused("malformed world job level") };
            let Ok(key) = r.key() else { return encode_refused("malformed world job key") };
            if r.at != body_len {
                return encode_refused("world job has trailing bytes");
            }
            let Some((world, memo)) = get_worker_world(hash) else {
                return encode_refused(&format!("worker has no world cached for hash {hash:#x}"));
            };
            let result = make_one(&world, (level, key), use_cut, surface_min_level, Some(memo.as_ref()));
            encode_made(&result)
        }
        KIND_LIGHT_TREE => {
            let Ok(hash) = r.u64() else { return encode_light_err("malformed light job header") };
            let Ok(params) = r.light_params() else {
                return encode_light_err("malformed light job params");
            };
            let Ok(count) = r.u32() else { return encode_light_err("malformed light resident count") };
            let mut resident = BTreeMap::new();
            for _ in 0..count {
                let Ok(cells) = r.cells() else {
                    return encode_light_err("malformed light resident chunk");
                };
                resident.insert(cells.key, Arc::new(cells));
            }
            if r.at != body_len {
                return encode_light_err("light job has trailing bytes");
            }
            let Some((world, _)) = get_worker_world(hash) else {
                return encode_light_err(&format!("worker has no world cached for hash {hash:#x}"));
            };
            match world.build_flat_light_and_tree(params, Some(&resident)) {
                Ok(built) => encode_light_ok(built.as_ref()),
                Err(err) => encode_light_err(&err),
            }
        }
        KIND_CUT_ERROR => {
            let Ok(hash) = r.u64() else {
                return encode_cut_err(KIND_CUT_ERROR, "malformed cut-error job header");
            };
            let Ok(level) = r.byte() else {
                return encode_cut_err(KIND_CUT_ERROR, "malformed cut-error job level");
            };
            let Ok(key) = r.key() else {
                return encode_cut_err(KIND_CUT_ERROR, "malformed cut-error job key");
            };
            if r.at != body_len {
                return encode_cut_err(KIND_CUT_ERROR, "cut-error job has trailing bytes");
            }
            if level > cav_sim::world::clipmap::MAX_LEVELS {
                return encode_cut_err(
                    KIND_CUT_ERROR,
                    &format!("cut-error level {level} exceeds MAX_LEVELS"),
                );
            }
            let Some((world, memo)) = get_worker_world(hash) else {
                return encode_cut_err(
                    KIND_CUT_ERROR,
                    &format!("worker has no world cached for hash {hash:#x}"),
                );
            };
            match eval_cut_error(&world, &memo, level, key, None) {
                Ok((info, geom, app, _)) => encode_cut_ok(info, geom, app),
                Err(why) => encode_cut_err(KIND_CUT_ERROR, &why),
            }
        }
        KIND_CUT_ERROR_WITH_BRICK => {
            let Ok(hash) = r.u64() else {
                return encode_cut_err(KIND_CUT_ERROR_WITH_BRICK, "malformed cut-error job header");
            };
            let Ok(surface_min_level) = r.byte() else {
                return encode_cut_err(KIND_CUT_ERROR_WITH_BRICK, "malformed cut-error surface level");
            };
            let Ok(level) = r.byte() else {
                return encode_cut_err(KIND_CUT_ERROR_WITH_BRICK, "malformed cut-error job level");
            };
            let Ok(key) = r.key() else {
                return encode_cut_err(KIND_CUT_ERROR_WITH_BRICK, "malformed cut-error job key");
            };
            if r.at != body_len {
                return encode_cut_err(KIND_CUT_ERROR_WITH_BRICK, "cut-error job has trailing bytes");
            }
            if level > cav_sim::world::clipmap::MAX_LEVELS {
                return encode_cut_err(
                    KIND_CUT_ERROR_WITH_BRICK,
                    &format!("cut-error level {level} exceeds MAX_LEVELS"),
                );
            }
            let Some((world, memo)) = get_worker_world(hash) else {
                return encode_cut_err(
                    KIND_CUT_ERROR_WITH_BRICK,
                    &format!("worker has no world cached for hash {hash:#x}"),
                );
            };
            match eval_cut_error(&world, &memo, level, key, Some(surface_min_level)) {
                Ok((info, geom, app, brick)) => encode_cut_with_brick_ok(info, geom, app, brick.as_ref()),
                Err(why) => encode_cut_err(KIND_CUT_ERROR_WITH_BRICK, &why),
            }
        }
        _ => vec![KIND_NOTHING],
    }
}

fn encode_refused(why: &str) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(9 + why.len()));
    w.byte(KIND_MAKE_ONE);
    w.byte(MADE_REFUSED);
    w.str_bytes(why.as_bytes());
    w.0
}

fn encode_made(made: &Made) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(256));
    w.byte(KIND_MAKE_ONE);
    match made {
        Made::Cached(opt) | Made::Chunk(opt) | Made::Stored(opt) => match opt {
            None => w.byte(MADE_NONE),
            Some(cells) => {
                w.byte(MADE_CHUNK);
                w.cells(cells);
            }
        },
        Made::Brick(opt) => match opt {
            None => w.byte(MADE_NONE),
            Some(brick) => {
                w.byte(MADE_BRICK);
                w.brick(brick);
            }
        },
        Made::Coarse(opt) => match opt {
            None => w.byte(MADE_NONE),
            Some((brick, surface)) => {
                w.byte(MADE_COARSE);
                w.brick(brick);
                let surf = surface.to_wire_bytes();
                w.u32(u32::try_from(surf.len()).unwrap_or(u32::MAX));
                w.0.extend_from_slice(&surf);
            }
        },
        Made::Refused(why) => {
            w.byte(MADE_REFUSED);
            w.str_bytes(why.as_bytes());
        }
    }
    w.0
}

/// Decodes a [`Made`] answer returned by [`serve`] for a [`make_request`] job.
///
/// # Errors
/// Returns an error if `bytes` is empty, truncated, malformed, or has trailing bytes.
#[allow(dead_code)]
pub(super) fn decode_made(bytes: &[u8]) -> Result<Made, String> {
    let mut r = Reader { bytes, at: 0 };
    let kind = r.byte()?;
    if kind != KIND_MAKE_ONE {
        return Err(format!("unexpected world wire answer kind {kind}"));
    }
    let variant = r.byte()?;
    let made = match variant {
        MADE_NONE => Made::Chunk(None),
        MADE_CHUNK => Made::Chunk(Some(Arc::new(r.cells()?))),
        MADE_BRICK => Made::Brick(Some(r.brick()?)),
        MADE_COARSE => {
            let brick = Arc::new(r.brick()?);
            let surf_len = r.u32()? as usize;
            let surf_bytes = r.take(surf_len)?;
            let surface = Arc::new(SurfaceMesh::from_wire_bytes(surf_bytes)?);
            Made::Coarse(Some((brick, surface)))
        }
        MADE_REFUSED => {
            let msg = r.utf8()?;
            Made::Refused(msg)
        }
        other => return Err(format!("unexpected world wire Made variant {other}")),
    };
    if r.at != bytes.len() {
        return Err("world wire Made answer has trailing bytes".to_owned());
    }
    Ok(made)
}

/// Decodes a [`Made`] answer knowing the requested `want.0` level so `MADE_NONE` maps to the
/// matching empty variant (`Chunk(None)`, `Brick(None)`, or `Coarse(None)`).
///
/// # Errors
/// As [`decode_made`].
#[allow(dead_code)]
pub(super) fn decode_made_for(
    bytes: &[u8],
    level: u8,
    use_cut: bool,
    surface_min_level: u8,
) -> Result<Made, String> {
    match decode_made(bytes)? {
        Made::Chunk(None) if level > 0 && (!use_cut || level < surface_min_level) => Ok(Made::Brick(None)),
        Made::Chunk(None) if level > 0 => Ok(Made::Coarse(None)),
        other => Ok(other),
    }
}

fn encode_light_ok(built: Option<&(EmitterTree, FlatLight)>) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(64));
    w.byte(KIND_LIGHT_TREE);
    match built {
        None => w.byte(LIGHT_EMPTY),
        Some((tree, flat)) => {
            w.byte(LIGHT_ACTIVE);
            let tree_bytes = tree.to_wire_bytes();
            let flat_bytes = flat.to_wire_bytes();
            w.u32(u32::try_from(tree_bytes.len()).unwrap_or(u32::MAX));
            w.0.extend_from_slice(&tree_bytes);
            w.u32(u32::try_from(flat_bytes.len()).unwrap_or(u32::MAX));
            w.0.extend_from_slice(&flat_bytes);
        }
    }
    w.0
}

fn encode_light_err(why: &str) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(9 + why.len()));
    w.byte(KIND_LIGHT_TREE);
    w.byte(LIGHT_ERR);
    w.str_bytes(why.as_bytes());
    w.0
}

/// Decodes the answer returned by [`serve`] for a [`light_request`] job.
///
/// # Errors
/// Returns an error if the wire message itself is truncated, malformed, or has trailing bytes.
pub fn decode_light_answer(bytes: &[u8]) -> Result<Result<Option<(EmitterTree, FlatLight)>, String>, String> {
    let mut r = Reader { bytes, at: 0 };
    let kind = r.byte()?;
    if kind != KIND_LIGHT_TREE {
        return Err(format!("unexpected light wire answer kind {kind}"));
    }
    let out = match r.byte()? {
        LIGHT_EMPTY => Ok(None),
        LIGHT_ACTIVE => {
            let tree_len = r.u32()? as usize;
            let tree = EmitterTree::from_wire_bytes(r.take(tree_len)?)?;
            let flat_len = r.u32()? as usize;
            let flat = FlatLight::from_wire_bytes(r.take(flat_len)?)?;
            Ok(Some((tree, flat)))
        }
        LIGHT_ERR => Err(r.utf8()?),
        other => return Err(format!("unexpected light wire variant {other}")),
    };
    if r.at != bytes.len() {
        return Err("light wire answer has trailing bytes".to_owned());
    }
    Ok(out)
}

fn eval_cut_error(
    world: &World,
    memo: &SharedCoarseMemo,
    level: u8,
    key: ChunkKey,
    surface_min_level: Option<u8>,
) -> Result<(NodeInfo, u64, u64, Option<Brick>), String> {
    if !world.reaches_brick(level, key) {
        return Ok((NodeInfo { empty: true, error: 0, cost: 0 }, 0, 0, None));
    }
    if level == 0 {
        return Ok((NodeInfo { empty: false, error: 0, cost: 1 }, 0, 0, None));
    }
    let outcome = memo.get_brick_outcome(world, level, key)?;
    let (info, geom, app) =
        LiveCut::node_error_from_parts(&world.grid, level, outcome.brick.as_deref(), outcome.exact);
    let brick = if let (Some(min_lvl), Some(cb)) = (surface_min_level, outcome.brick.as_deref())
        && level < min_lvl
    {
        Some(cb.to_brick().unwrap_or_else(|| Brick::empty(level, key)))
    } else {
        None
    };
    Ok((info, geom, app, brick))
}

fn encode_cut_ok(info: NodeInfo, geom_err: u64, app_err: u64) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(35));
    w.byte(KIND_CUT_ERROR);
    w.byte(CUT_OK);
    w.byte(u8::from(info.empty));
    w.u64(info.error);
    w.u64(info.cost);
    w.u64(geom_err);
    w.u64(app_err);
    w.0
}

fn encode_cut_with_brick_ok(info: NodeInfo, geom_err: u64, app_err: u64, brick: Option<&Brick>) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(if brick.is_some() { 512 } else { 36 }));
    w.byte(KIND_CUT_ERROR_WITH_BRICK);
    w.byte(CUT_OK);
    w.byte(u8::from(info.empty));
    w.u64(info.error);
    w.u64(info.cost);
    w.u64(geom_err);
    w.u64(app_err);
    match brick {
        None => w.byte(0),
        Some(b) => {
            w.byte(1);
            w.brick(b);
        }
    }
    w.0
}

fn encode_cut_err(kind: u8, why: &str) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(9 + why.len()));
    w.byte(kind);
    w.byte(CUT_ERR);
    w.str_bytes(why.as_bytes());
    w.0
}

/// Decoded worker cut-error payload (`(NodeInfo, geom_error, app_error)` or worker refusal message).
pub type CutErrorAnswer = Result<(NodeInfo, u64, u64), String>;

/// Decoded worker cut-error payload with optional piggybacked visual [`Brick`].
pub type CutErrorWithBrickAnswer = Result<(NodeInfo, u64, u64, Option<Brick>), String>;

fn read_cut_info(r: &mut Reader<'_>) -> Result<(NodeInfo, u64, u64), String> {
    let empty = match r.byte()? {
        0 => false,
        1 => true,
        other => return Err(format!("invalid cut-error empty byte {other}")),
    };
    let error = r.u64()?;
    let cost = r.u64()?;
    if cost > 1 || (empty && (cost != 0 || error != 0)) {
        return Err(format!("invalid cut-error NodeInfo ({empty}, {error}, {cost})"));
    }
    let geom = r.u64()?;
    let app = r.u64()?;
    Ok((NodeInfo { empty, error, cost }, geom, app))
}

/// Decodes the answer returned by [`serve`] for a [`cut_error_request`] job.
///
/// # Errors
/// Returns an error if the wire message itself is truncated, malformed, or has trailing bytes.
#[allow(dead_code)]
pub fn decode_cut_error_answer(bytes: &[u8]) -> Result<CutErrorAnswer, String> {
    let mut r = Reader { bytes, at: 0 };
    let kind = r.byte()?;
    if kind != KIND_CUT_ERROR {
        return Err(format!("unexpected cut-error wire answer kind {kind}"));
    }
    let out = match r.byte()? {
        CUT_OK => Ok(read_cut_info(&mut r)?),
        CUT_ERR => Err(r.utf8()?),
        other => return Err(format!("unexpected cut-error wire variant {other}")),
    };
    if r.at != bytes.len() {
        return Err("cut-error wire answer has trailing bytes".to_owned());
    }
    Ok(out)
}

/// Decodes the answer returned by [`serve`] for a [`cut_error_with_brick_request`] job.
///
/// # Errors
/// Returns an error if the wire message itself is truncated, malformed, or has trailing bytes.
#[allow(dead_code)]
pub fn decode_cut_error_with_brick_answer(bytes: &[u8]) -> Result<CutErrorWithBrickAnswer, String> {
    let mut r = Reader { bytes, at: 0 };
    let kind = r.byte()?;
    if kind != KIND_CUT_ERROR_WITH_BRICK {
        return Err(format!("unexpected cut-error-with-brick wire answer kind {kind}"));
    }
    let out = match r.byte()? {
        CUT_OK => {
            let (info, geom, app) = read_cut_info(&mut r)?;
            let brick = match r.byte()? {
                0 => None,
                1 => {
                    if info.empty {
                        return Err("empty cut-error node cannot carry a brick".to_owned());
                    }
                    Some(r.brick()?)
                }
                other => return Err(format!("invalid cut-error brick flag {other}")),
            };
            Ok((info, geom, app, brick))
        }
        CUT_ERR => Err(r.utf8()?),
        other => return Err(format!("unexpected cut-error-with-brick wire variant {other}")),
    };
    if r.at != bytes.len() {
        return Err("cut-error-with-brick wire answer has trailing bytes".to_owned());
    }
    Ok(out)
}

struct Writer(Vec<u8>);

impl Writer {
    fn byte(&mut self, v: u8) {
        self.0.push(v);
    }

    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn i64(&mut self, v: i64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }

    fn key(&mut self, key: ChunkKey) {
        for c in key.to_array() {
            self.i64(c);
        }
    }

    fn str_bytes(&mut self, bytes: &[u8]) {
        self.u32(u32::try_from(bytes.len()).unwrap_or(u32::MAX));
        self.0.extend_from_slice(bytes);
    }

    fn cells(&mut self, cells: &ChunkCells) {
        self.key(cells.key);
        self.byte(u8::try_from(cells.palette.len()).unwrap_or(u8::MAX));
        self.0.extend_from_slice(&cells.palette);
        self.u32(u32::try_from(cells.leaves.len()).unwrap_or(u32::MAX));
        for leaf in &cells.leaves {
            self.u32(leaf.key);
            self.byte(leaf.level);
            self.byte(leaf.count);
            self.byte(leaf.material);
        }
    }

    fn brick(&mut self, brick: &Brick) {
        self.byte(brick.level);
        self.key(brick.key);
        self.u64(brick.mask);
        self.0.extend_from_slice(&brick.materials);
        if brick.mask != 0 {
            self.u32(u32::try_from(brick.bits.len()).unwrap_or(u32::MAX));
            for &word in &brick.bits {
                self.u32(word);
            }
        }
        self.cells(&brick.cells);
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).ok_or_else(|| "world wire overflow".to_owned())?;
        let slice = self.bytes.get(self.at..end).ok_or_else(|| "world wire truncated".to_owned())?;
        self.at = end;
        Ok(slice)
    }

    fn byte(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }

    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }

    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn key(&mut self) -> Result<ChunkKey, String> {
        Ok(ChunkKey::new(self.i64()?, self.i64()?, self.i64()?))
    }

    fn utf8(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes).map(str::to_owned).map_err(|_| "invalid UTF-8 on wire".to_owned())
    }

    fn cells(&mut self) -> Result<ChunkCells, String> {
        let key = self.key()?;
        let pal_len = usize::from(self.byte()?);
        if pal_len > MAX_MATERIALS {
            return Err(format!("palette length {pal_len} exceeds {MAX_MATERIALS}"));
        }
        let palette = self.take(pal_len)?.to_vec();
        let leaf_count = self.u32()? as usize;
        if leaf_count > CHUNK_CELLS {
            return Err(format!("leaf count {leaf_count} exceeds {CHUNK_CELLS}"));
        }
        let need = leaf_count * 7;
        if self.bytes.len().saturating_sub(self.at) < need {
            return Err("chunk leaves truncated".to_owned());
        }
        let mut leaves = Vec::with_capacity(leaf_count);
        for _ in 0..leaf_count {
            let lkey = self.u32()?;
            let level = self.byte()?;
            let count = self.byte()?;
            let material = self.byte()?;
            if usize::from(material) >= pal_len {
                return Err(format!("chunk leaf material {material} out of palette {pal_len}"));
            }
            leaves.push(Leaf { key: lkey, level, count, material });
        }
        Ok(ChunkCells { key, leaves, palette })
    }

    #[allow(dead_code)]
    fn brick(&mut self) -> Result<Brick, String> {
        let level = self.byte()?;
        let key = self.key()?;
        let mask = self.u64()?;
        let materials: [u8; 64] = self.take(64)?.try_into().expect("64 bytes");
        let bits = if mask == 0 {
            vec![0u32; Brick::WORDS]
        } else {
            let word_count = self.u32()? as usize;
            if word_count != Brick::WORDS {
                return Err(format!("unexpected brick bit word count {word_count}"));
            }
            let need = word_count * 4;
            if self.bytes.len().saturating_sub(self.at) < need {
                return Err("brick bits truncated".to_owned());
            }
            let mut words = Vec::with_capacity(word_count);
            for _ in 0..word_count {
                words.push(self.u32()?);
            }
            words
        };
        let cells = self.cells()?;
        Ok(Brick { level, key, bits, mask, materials, cells })
    }

    fn light_params(&mut self) -> Result<LightParams, String> {
        let pitch = self.f64()?;
        let origin = [self.f64()?, self.f64()?, self.f64()?];
        let epsilon = self.f64()?;
        let max_nodes = self.u32()? as usize;
        let rule = match self.byte()? {
            0 => CutRule::Gate,
            1 => CutRule::GateOnly,
            2 => CutRule::Fit,
            other => return Err(format!("invalid light cut rule {other}")),
        };
        let shadows = match self.byte()? {
            0 => false,
            1 => true,
            other => return Err(format!("invalid light shadows flag {other}")),
        };
        let strata = self.u32()? as usize;
        Ok(LightParams { pitch, origin, epsilon, max_nodes, rule, shadows, strata })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_sim::world::PieceKind;

    #[test]
    fn world_wire_codec_is_bit_identical_and_reuses_worker_cache() {
        WORKER_WORLDS.with_borrow_mut(VecDeque::clear);
        WORLD_SPECS.with_borrow_mut(VecDeque::clear);

        let mut stone = cav_sim::MaterialSpec::plain("stone", 2400.0, "#888888");
        stone.glow = None;
        let mut lamp = cav_sim::MaterialSpec::plain("lamp", 1800.0, "#ffb84d");
        lamp.glow = Some(cav_sim::GlowSpec {
            colour: "#ffb84d".into(),
            radiance: 20.0,
            mode: cav_sim::GlowMode::Surface,
        });
        let world_spec = WorldSpec {
            pitch: 0.25,
            supersample: 1,
            origin: [0.0; 3],
            materials: vec![stone, lamp],
            pieces: vec![
                cav_sim::world::PieceSpec {
                    label: "lamp".into(),
                    material: 1,
                    kind: PieceKind::Box { centre: [2.0, 2.0, 1.0], size: [2.0, 2.0, 2.0] },
                },
                cav_sim::world::PieceSpec {
                    label: "ground".into(),
                    material: 0,
                    kind: PieceKind::Terrain {
                        lo: [-32.0, -32.0],
                        hi: [32.0, 32.0],
                        bottom: -2.0,
                        level: 0.0,
                        relief: 0.8,
                        wavelength: 12.0,
                        seed: 7,
                    },
                },
            ],
            stream: Default::default(),
            read: Default::default(),
            lod: Default::default(),
            base: Default::default(),
            hills_frame: [0.0; 2],
            recipe: None,
            prefabs: Default::default(),
            instances: Vec::new(),
        };
        let hash = world_spec.hash();
        let spec_json = serde_json::to_vec(&world_spec).unwrap();
        let direct_world = World::new(&world_spec);
        let direct_memo = SharedCoarseMemo::default();

        let wants = [
            (0u8, ChunkKey::new(0, 0, 0)),    // L0 ChunkCells (occupied)
            (0u8, ChunkKey::new(99, 99, 99)), // L0 empty None
            (1u8, ChunkKey::new(0, 0, 0)),    // L1..3 Brick
            (4u8, ChunkKey::new(0, 0, 0)),    // L4+ Coarse (Brick + SurfaceMesh)
            (4u8, ChunkKey::new(50, 50, 50)), // L4+ empty None
        ];

        // First request sends `with_world`; subsequent requests omit `spec_json` and hit worker cache.
        for (idx, &want) in wants.iter().enumerate() {
            let direct = make_one(&direct_world, want, true, 4, Some(&direct_memo));
            let base_req = make_request(hash, true, 4, want);
            assert_eq!(needs_world(&base_req), Some(hash));
            let wire_req = if idx == 0 { with_world(&base_req, hash, &spec_json) } else { base_req };
            let reply = serve(&wire_req);
            let wired = decode_made_for(&reply, want.0, true, 4).unwrap();
            match (direct, wired) {
                (Made::Chunk(a), Made::Chunk(b)) => assert_eq!(a, b, "L0 chunk {want:?}"),
                (Made::Brick(a), Made::Brick(b)) => assert_eq!(a, b, "Brick {want:?}"),
                (Made::Coarse(Some((ab, asurf))), Made::Coarse(Some((bb, bsurf)))) => {
                    assert_eq!(ab, bb, "Coarse brick {want:?}");
                    assert_eq!(asurf, bsurf, "Coarse surface {want:?}");
                }
                (Made::Coarse(None), Made::Coarse(None)) => {}
                (a, b) => panic!(
                    "mismatched Made variants for {want:?}: direct={}, wired={}",
                    matches!(a, Made::Chunk(_) | Made::Brick(_) | Made::Coarse(_)),
                    matches!(b, Made::Chunk(_) | Made::Brick(_) | Made::Coarse(_)),
                ),
            }
        }
        assert_eq!(WORKER_WORLDS.with_borrow(|q| q.len()), 1, "worker must cache World once across all jobs");

        // Light emitter-tree round-trip reuses the cached worker world and matches bit-for-bit.
        let mut params = LightParams::new(direct_world.grid.pitch, direct_world.grid.origin.to_array());
        params.epsilon = 0.5;
        params.max_nodes = 256;
        params.strata = 1;
        let mut resident = BTreeMap::new();
        if let Ok(Some(c)) = direct_world.chunk(ChunkKey::new(0, 0, 0)) {
            resident.insert(c.key, Arc::new(ChunkCells::of(&c)));
        }
        let direct_light = direct_world.build_flat_light_and_tree(params, Some(&resident)).unwrap();
        let light_reply = serve(&light_request(hash, params, &resident));
        let wired_light = decode_light_answer(&light_reply).unwrap().unwrap();
        assert_eq!(direct_light, wired_light, "light emitter tree round-trip must be bit-identical");

        // Control: truncated, stacked `KIND_SET_WORLD`, out-of-range material, or non-canonical bool bytes fail cleanly.
        assert!(decode_made(&[]).is_err());
        assert!(decode_made(&[KIND_MAKE_ONE, MADE_COARSE, 0]).is_err());
        assert!(decode_light_answer(&[KIND_LIGHT_TREE, LIGHT_ACTIVE, 99]).is_err());

        // `spec_cache_key` must distinguish `glow`, `colour`, and `base` overrides while leaving `WorldSpec::hash()` unchanged.
        let mut altered_glow = world_spec.clone();
        altered_glow.materials[1].glow.as_mut().unwrap().radiance = 99.0;
        assert_eq!(altered_glow.hash(), hash);
        assert_ne!(spec_cache_key(&altered_glow), spec_cache_key(&world_spec));

        let mut altered_colour = world_spec.clone();
        altered_colour.materials[0].colour = "#112233".into();
        assert_eq!(altered_colour.hash(), hash);
        assert_ne!(spec_cache_key(&altered_colour), spec_cache_key(&world_spec));

        let mut altered_base = world_spec.clone();
        altered_base.base =
            cav_sim::world::BaseSpec::Plane { surface: -10.0, density: 2400.0, thickness: 100.0 };
        assert_eq!(altered_base.hash(), hash);
        assert_ne!(spec_cache_key(&altered_base), spec_cache_key(&world_spec));

        // Reject stacked `KIND_SET_WORLD`, non-canonical bools (`use_cut = 2`, `shadows = 2`), and out-of-range `leaf.material`.
        let stacked = with_world(
            &with_world(&make_request(hash, true, 4, wants[0]), hash, &spec_json),
            hash,
            &spec_json,
        );
        assert_eq!(serve(&stacked), vec![KIND_NOTHING]);

        let mut bad_cut_req = make_request(hash, true, 4, wants[0]);
        bad_cut_req[9] = 2;
        assert!(matches!(decode_made(&serve(&bad_cut_req)), Ok(Made::Refused(_))));

        let mut bad_shadow_req = light_request(hash, params, &resident);
        // Header: 1 (kind) + 8 (hash) + 8 (pitch) + 24 (origin) + 8 (eps) + 4 (max_nodes) + 1 (rule) = index 54 is shadows byte.
        bad_shadow_req[54] = 2;
        assert!(decode_light_answer(&serve(&bad_shadow_req)).unwrap().is_err());

        // Craft a malformed chunk answer with `pal_len = 1` and `leaf.material = 5`.
        let mut bad_mat_ans = vec![KIND_MAKE_ONE, MADE_CHUNK];
        bad_mat_ans.extend_from_slice(&0i64.to_le_bytes());
        bad_mat_ans.extend_from_slice(&0i64.to_le_bytes());
        bad_mat_ans.extend_from_slice(&0i64.to_le_bytes());
        bad_mat_ans.extend_from_slice(&1u32.to_le_bytes()); // pal_len = 1
        bad_mat_ans.push(0); // palette[0]
        bad_mat_ans.extend_from_slice(&1u32.to_le_bytes()); // leaf_count = 1
        bad_mat_ans.extend_from_slice(&0u32.to_le_bytes()); // key
        bad_mat_ans.extend_from_slice(&[0u8, 1u8, 5u8]); // level=0, count=1, material=5 (>= pal_len)
        assert!(decode_made(&bad_mat_ans).is_err());

        // Cut-error (`KIND_CUT_ERROR`) round-trip matches direct `LiveCut::node_error_from_brick`
        // bit-for-bit across occupied (`L1`), empty (`L4`), and missing (`L0`) nodes, and rejects
        // hostile truncated/non-canonical/trailing inputs.
        let mut brick_cache = cav_core::voxel::coarse::CoarseCache::new();
        for want in [(1u8, ChunkKey::new(0, 0, 0)), (4u8, ChunkKey::new(50, 50, 50))] {
            let cut_req = cut_error_request(hash, want);
            assert_eq!(needs_world(&cut_req), Some(hash));
            let ans = serve(&cut_req);
            let decoded = decode_cut_error_answer(&ans).unwrap().unwrap();
            let direct = if !direct_world.reaches_brick(want.0, want.1) {
                (NodeInfo { empty: true, error: 0, cost: 0 }, 0, 0)
            } else {
                let b = direct_world.coarse_brick(want.0, want.1, &mut brick_cache).unwrap();
                LiveCut::node_error_from_brick(&direct_world.grid, b.as_deref())
            };
            assert_eq!(decoded, direct, "cut-error mismatch for {want:?}");
        }
        assert!(decode_cut_error_answer(&[]).is_err());
        assert!(decode_cut_error_answer(&[KIND_CUT_ERROR, CUT_OK, 2, 0]).is_err());
        let mut cut_trailing = serve(&cut_error_request(hash, (1, ChunkKey::new(0, 0, 0))));
        cut_trailing.push(0);
        assert!(decode_cut_error_answer(&cut_trailing).is_err());
        let mut bad_level_req = cut_error_request(hash, (99, ChunkKey::new(0, 0, 0)));
        assert!(decode_cut_error_answer(&serve(&bad_level_req)).unwrap().is_err());
        bad_level_req.push(1);
        assert!(decode_cut_error_answer(&serve(&bad_level_req)).unwrap().is_err());

        // `KIND_CUT_ERROR_WITH_BRICK` returns `(NodeInfo, geom, app, Some(Brick))` when `1 <= level < surface_min_level`,
        // omits the brick when `level >= surface_min_level` or empty, and `request_affinity` maps L0..L2 children
        // to their shared L2 ancestor.
        let l1_req = cut_error_with_brick_request(hash, 4, (1, ChunkKey::new(0, 0, 0)));
        assert_eq!(needs_world(&l1_req), Some(hash));
        let l1_bytes = serve(&l1_req);
        let l1_ans = decode_cut_error_with_brick_answer(&l1_bytes).unwrap().unwrap();
        assert!(!l1_ans.0.empty);
        assert!(l1_ans.3.is_some(), "L1 < surface_min_level=4 must piggyback visual Brick");
        let l4_req = cut_error_with_brick_request(hash, 4, (4, ChunkKey::new(0, 0, 0)));
        let l4_ans = decode_cut_error_with_brick_answer(&serve(&l4_req)).unwrap().unwrap();
        assert!(l4_ans.3.is_none(), "L4 >= surface_min_level=4 must not encode Brick");
        assert_eq!(
            request_affinity(&make_request(hash, true, 4, (0, ChunkKey::new(3, 2, 1)))),
            request_affinity(&cut_error_with_brick_request(hash, 4, (2, ChunkKey::new(0, 0, 0)))),
        );

        // Hostile / malformed `KIND_CUT_ERROR_WITH_BRICK` validation.
        assert!(decode_cut_error_with_brick_answer(&[]).is_err());
        assert!(decode_cut_error_with_brick_answer(&[KIND_CUT_ERROR, CUT_ERR, 0, 0, 0, 0]).is_err());
        assert!(decode_cut_error_with_brick_answer(&[KIND_CUT_ERROR_WITH_BRICK, 99]).is_err());
        assert!(decode_cut_error_with_brick_answer(&[KIND_CUT_ERROR_WITH_BRICK, CUT_OK, 0]).is_err());
        assert!(decode_cut_error_with_brick_answer(&[KIND_CUT_ERROR_WITH_BRICK, CUT_OK, 2, 0]).is_err());
        let mut bad_flag = encode_cut_with_brick_ok(NodeInfo { empty: false, error: 0, cost: 1 }, 0, 0, None);
        *bad_flag.last_mut().unwrap() = 2;
        assert!(decode_cut_error_with_brick_answer(&bad_flag).is_err());
        let bad_empty_brick = encode_cut_with_brick_ok(
            NodeInfo { empty: true, error: 0, cost: 0 },
            0,
            0,
            Some(&Brick::empty(1, ChunkKey::new(0, 0, 0))),
        );
        assert!(decode_cut_error_with_brick_answer(&bad_empty_brick).is_err());
        let mut l1_trailing = l1_bytes;
        l1_trailing.push(0);
        assert!(decode_cut_error_with_brick_answer(&l1_trailing).is_err());
        let mut bad_brick_req = cut_error_with_brick_request(hash, 4, (99, ChunkKey::new(0, 0, 0)));
        assert!(decode_cut_error_with_brick_answer(&serve(&bad_brick_req)).unwrap().is_err());
        bad_brick_req.push(1);
        assert!(decode_cut_error_with_brick_answer(&serve(&bad_brick_req)).unwrap().is_err());

        // Over-budget L4 sampled miss on a non-empty thin 1-voxel mast must NOT produce `empty: true`.
        let mut mast_spec = world_spec.clone();
        mast_spec.pitch = 1.0;
        mast_spec.pieces = vec![cav_sim::world::PieceSpec {
            label: "thin_mast".into(),
            material: 0,
            kind: PieceKind::Box { centre: [4.0, 32.0, 256.0], size: [1.0, 1.0, 512.0] },
        }];
        let mast_hash = mast_spec.hash();
        let mast_json = serde_json::to_vec(&mast_spec).unwrap();
        let mast_req = with_world(
            &cut_error_with_brick_request(mast_hash, 4, (4, ChunkKey::new(0, 0, 0))),
            mast_hash,
            &mast_json,
        );
        let mast_ans = decode_cut_error_with_brick_answer(&serve(&mast_req)).unwrap().unwrap();
        assert!(!mast_ans.0.empty, "L4 thin mast must never be marked empty on wire");
        assert!(mast_ans.0.error > 0 && mast_ans.0.cost == 1);
    }

    #[test]
    #[ignore = "paired Wave 6 release CPU microbenchmark"]
    fn opt_wave6_bench_wire_codec() {
        WORKER_WORLDS.with_borrow_mut(VecDeque::clear);
        WORLD_SPECS.with_borrow_mut(VecDeque::clear);

        let spec = cav_sim::load("alpine-valley").expect("alpine-valley");
        let world_spec = spec.world.as_ref().expect("alpine-valley world");
        let wire_key = spec_cache_key(world_spec);
        let spec_json = serde_json::to_vec(world_spec).unwrap();
        let keys: Vec<ChunkKey> = (0..16).map(|i| ChunkKey::new((i % 4) - 2, ((i / 4) % 4) - 2, 0)).collect();

        // Baseline: fresh `World::new` + chunk build per job (no worker `World` cache).
        let uncached_count = 4usize;
        let uncached_t0 = web_time::Instant::now();
        for &k in &keys[..uncached_count] {
            let w = World::new(world_spec);
            let _ = make_one(&w, (0, k), true, 4, None);
        }
        let uncached_us = uncached_t0.elapsed().as_micros() / uncached_count as u128;

        // Warm worker: 1 initial setup carrying `spec_json`, then 16 distinct chunk wire round-trips.
        let _ = serve(&with_world(&make_request(wire_key, true, 4, (0, keys[0])), wire_key, &spec_json));
        let cached_t0 = web_time::Instant::now();
        for &k in &keys {
            let req = make_request(wire_key, true, 4, (0, k));
            let ans = serve(&req);
            let _ = decode_made_for(&ans, 0, true, 4).unwrap();
        }
        let cached_us = cached_t0.elapsed().as_micros() / keys.len() as u128;
        eprintln!(
            "opt_wave6_bench_wire_codec (alpine-valley, {} distinct L0 chunks): \
             uncached_world_per_chunk={uncached_us} us, cached_worker_wire_roundtrip={cached_us} us",
            keys.len()
        );
    }
}
