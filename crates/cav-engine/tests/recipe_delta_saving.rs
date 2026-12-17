//! Saved worlds as recipe + canonical sparse edit delta (`S25`, `TASK-S24-07`, rows `K6` and `X6`).
//!
//! Oracles and failing controls:
//! 1. Reloading a saved edited recipe world reproduces every chunk bit for bit (across both
//!    `CELL_DELTA_VERSION` per-cell deltas and `SEALED_VERSION` deflate-packed chunks), with
//!    bit-identical octree moments and tower gravity reads, and `Engine` loads and settles a
//!    recipe-backed scene cleanly.
//! 2. An unedited recipe world (and an edited-then-reverted world) saves as its recipe alone (`0`
//!    delta chunks; `< 512 B` fixed header).
//! 3. Applying the same net edits in two different orders produces byte-for-byte identical saved
//!    bytes.
//! 4. Saved byte size is proportional to edit size at `0`, `1`, `10`, and `100` edited chunks
//!    (measured for both sparse per-cell edits and deflate-sealed whole-chunk edits).
//! 5. Corrupt headers, out-of-order keys, redundant chunks, hash mismatches and tight load caps are
//!    refused cleanly before over-allocating.
//! 6. Three deterministic failing controls (`save_all_chunks`, `uncanonical_log`, `skip_delta`)
//!    each fail the check they guard.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use cav_core::recipe::{Expr, Generator, Layer, Recipe};
use cav_core::voxel::packed::{CELL_DELTA_VERSION, PACKED_VERSION, SEALED_VERSION};
use cav_core::voxel::world::{ChunkCells, ChunkKey};
use cav_engine::world::{
    DecodeControl, EncodeControl, MAX_DELTA_CHUNKS, SavedWorld, WORLD_FILE_MAGIC, decode_saved_world,
    decode_saved_world_with_cap, decode_saved_world_with_control, encode_saved_world,
    encode_saved_world_with_control, load_world_file, load_world_file_with_cap, save_world_file,
};
use cav_engine::{Command, Engine, Query, Reply};
use cav_sim::read::Readers;
use cav_sim::world::octree::{Octree, chunk_keys};
use cav_sim::world::{
    BaseSpec, LodSpec, MaterialSpec, PieceKind, PieceSpec, RecipeSpec, StreamSpec, World, WorldReadSpec,
    WorldSpec, read_world_of,
};
use cav_sim::{TowerSpec, dev};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-world-save")
            .join(format!("k6-{tag}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn terrain_recipe_world_spec() -> WorldSpec {
    let core = Recipe {
        seed: 0x0524_0007_1234_5678,
        layers: vec![
            Layer::Slab { material: 0, lo: [-80.0, -80.0, -8.0], hi: [80.0, 80.0, -2.0] },
            Layer::HeightField {
                material: 1,
                lo: [-80.0, -80.0],
                hi: [80.0, 80.0],
                bottom: -2.0,
                height: Expr::Add(
                    Box::new(Expr::Const(1.5)),
                    Box::new(Expr::Add(
                        Box::new(Expr::Value { spacing_log2: 4, amplitude: 2.0, salt: 3 }),
                        Box::new(Expr::Value { spacing_log2: 2, amplitude: 0.6, salt: 9 }),
                    )),
                ),
            },
        ],
    };
    WorldSpec {
        pitch: 0.5,
        supersample: 2,
        origin: [0.0, 0.0, 0.0],
        materials: vec![
            MaterialSpec::plain("limestone", 2650.0, "#a8a294"),
            MaterialSpec::plain("topsoil", 1850.0, "#7a8e5c"),
            MaterialSpec::plain("brick", 2200.0, "#b65848"),
            MaterialSpec::plain("granite", 2750.0, "#82848a"),
        ],
        pieces: Vec::new(),
        stream: StreamSpec::default(),
        read: WorldReadSpec::default(),
        lod: LodSpec::default(),
        base: BaseSpec::Patch,
        recipe: Some(RecipeSpec::from(&core)),
        hills_frame: [0.0; 2],
        prefabs: Default::default(),
        instances: Vec::new(),
    }
}

/// Generates a rich multi-material chunk from a secondary recipe seed so that deflate (`SEALED_VERSION`)
/// compresses its column-packed representation shorter than both `PACKED_VERSION` and `CELL_DELTA_VERSION`.
fn patterned_chunk_cells(spec: &WorldSpec, key: ChunkKey, seed_offset: u64) -> ChunkCells {
    let top_z = (key.z as f64 + 0.35) * 16.0;
    let rich = Recipe {
        seed: 0x9988_7766_5544_3322_u64.wrapping_add(seed_offset),
        layers: vec![
            Layer::Slab { material: 3, lo: [-512.0, -512.0, -32.0], hi: [512.0, 512.0, top_z] },
            Layer::HeightField {
                material: 2,
                lo: [-512.0, -512.0],
                hi: [512.0, 512.0],
                bottom: -32.0,
                height: Expr::Add(
                    Box::new(Expr::Const((key.z as f64 + 0.55) * 16.0)),
                    Box::new(Expr::Value { spacing_log2: 0, amplitude: 4.5, salt: 17 }),
                ),
            },
        ],
    };
    let generator = Generator::new(&rich).expect("valid rich recipe");
    let chunk =
        generator.chunk(&spec.grid(), key).expect("generate chunk").expect("non-empty patterned chunk");
    ChunkCells::of(&chunk)
}

/// Parses the delta record version bytes `(ChunkKey, version_byte, record_len)` out of a canonical
/// `"CAVW"` byte slice for inspection in tests.
fn delta_record_versions(bytes: &[u8]) -> Vec<(ChunkKey, u8, usize)> {
    assert_eq!(&bytes[0..4], &WORLD_FILE_MAGIC);
    let mat_count = usize::from(bytes[10]);
    let mut at = 60usize;
    for _ in 0..mat_count {
        let label_len = usize::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
        at += 2 + label_len + 8;
        let colour_len = usize::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
        at += 2 + colour_len;
        let mask = bytes[at];
        at += 1;
        for bit in 0..5u8 {
            if mask & (1 << bit) != 0 {
                at += 8;
            }
        }
        if mask & (1 << 5) != 0 {
            let src_len = usize::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
            at += 2 + src_len;
        }
    }
    let recipe_len = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    at += 4 + recipe_len;
    let extras_len = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    at += 4 + extras_len;
    let delta_count = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    at += 4;
    let mut out = Vec::with_capacity(delta_count);
    for _ in 0..delta_count {
        let x = i64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let y = i64::from_le_bytes(bytes[at + 8..at + 16].try_into().unwrap());
        let z = i64::from_le_bytes(bytes[at + 16..at + 24].try_into().unwrap());
        let rec_len = u32::from_le_bytes(bytes[at + 24..at + 28].try_into().unwrap()) as usize;
        let ver = bytes[at + 28];
        out.push((ChunkKey::new(x, y, z), ver, rec_len));
        at += 28 + rec_len;
    }
    assert_eq!(at, bytes.len());
    out
}

#[test]
fn a_saved_world_reloads_its_bytes() {
    let dir = TempDir::new("reload");
    let spec = terrain_recipe_world_spec();

    // 1. Unedited recipe world saves as its recipe alone (`0` delta chunks; `< 300` bytes).
    let unedited = SavedWorld::new(spec.clone()).expect("valid SavedWorld");
    let base_keys = chunk_keys(&unedited.to_world(), &|| false).unwrap().unwrap();
    assert!(base_keys.len() >= 200, "recipe generates {} chunks", base_keys.len());

    let file_unedited = dir.path().join("unedited.cavw");
    let written_0 = save_world_file(&file_unedited, &unedited).expect("save unedited");
    assert!(written_0 < 512, "unedited world saved in {written_0} B (< 512 B)");
    assert!(delta_record_versions(&std::fs::read(&file_unedited).unwrap()).is_empty());
    let loaded_0 = load_world_file(&file_unedited).expect("load unedited");
    assert_eq!(loaded_0.delta_chunk_count(), 0);
    assert_eq!(loaded_0.content_hash(), unedited.content_hash());

    // No leftover `.partial` files after atomic write.
    let partials: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().contains(".partial."))
        .collect();
    assert!(partials.is_empty(), "stale partial files left behind: {partials:?}");

    // 2. Edited-then-reverted world elides reverted chunks back to `0` deltas and identical bytes.
    let mut reverted = SavedWorld::new(spec.clone()).unwrap();
    let k_rev = ChunkKey::new(1, -1, 0);
    let orig_cells = reverted.generated_cells(k_rev).unwrap();
    reverted.set_cell([35, -28, 1], Some((8, 2))).unwrap();
    let rich = patterned_chunk_cells(&spec, ChunkKey::new(-2, 2, 0), 1);
    reverted.edit_cells(ChunkKey::new(-2, 2, 0), Some(&rich)).unwrap();
    assert_eq!(reverted.delta_chunk_count(), 2);
    reverted.edit_cells(k_rev, orig_cells.as_ref()).unwrap();
    assert!(reverted.revert_chunk(ChunkKey::new(-2, 2, 0)));
    assert_eq!(reverted.delta_chunk_count(), 0);
    assert_eq!(encode_saved_world(&reverted).unwrap(), std::fs::read(&file_unedited).unwrap());

    // 3. Same net edits applied in two different orders produce byte-for-byte identical files,
    //    combining sparse per-cell edits (`CELL_DELTA_VERSION`) and deflate-sealed whole-chunk
    //    edits (`SEALED_VERSION`).
    let sealed_key = ChunkKey::new(0, 0, 0);
    let sealed_cells = patterned_chunk_cells(&spec, sealed_key, 7);

    let mut order_a = SavedWorld::new(spec.clone()).unwrap();
    order_a.set_cell([40, 10, 2], Some((8, 2))).unwrap();
    order_a.edit_cells(sealed_key, Some(&sealed_cells)).unwrap();
    order_a.fill_cells([-50, -50, -2], [-48, -48, 0], None).unwrap(); // carved pit
    order_a.set_cell([40, 10, 2], Some((6, 3))).unwrap(); // overwrite cell
    order_a.set_cell([96, 96, 14], Some((8, 2))).unwrap();
    order_a.set_cell([96, 96, 14], None).unwrap(); // revert air cell

    let mut order_b = SavedWorld::new(spec.clone()).unwrap();
    order_b.fill_cells([-50, -50, -2], [-48, -48, 0], None).unwrap();
    order_b.set_cell([40, 10, 2], Some((6, 3))).unwrap();
    order_b.edit_cells(sealed_key, Some(&sealed_cells)).unwrap();

    let bytes_a = encode_saved_world(&order_a).unwrap();
    let bytes_b = encode_saved_world(&order_b).unwrap();
    assert_eq!(bytes_a, bytes_b, "two edit orders yield identical canonical CAVW bytes");

    let versions = delta_record_versions(&bytes_a);
    assert_eq!(versions.len(), 4);
    assert!(
        versions.iter().any(|(_, v, _)| *v == CELL_DELTA_VERSION),
        "sparse edits use CELL_DELTA_VERSION: {versions:?}"
    );
    assert!(
        versions.iter().any(|(k, v, _)| *k == sealed_key && *v == SEALED_VERSION),
        "patterned chunk uses SEALED_VERSION deflate: {versions:?}"
    );

    // 4. Atomic disk save & reload reproduces every chunk bit for bit, plus octree moments and
    //    tower gravity reads.
    let edited_path = dir.path().join("edited.cavw");
    let written_edited = save_world_file(&edited_path, &order_a).expect("save edited");
    assert_eq!(written_edited, bytes_a.len());
    let reloaded = load_world_file(&edited_path).expect("load edited");
    assert_eq!(reloaded.content_hash(), order_a.content_hash());
    assert_eq!(reloaded.delta_keys(), order_a.delta_keys());
    assert_eq!(encode_saved_world(&reloaded).unwrap(), bytes_a);

    let world_edited = order_a.to_world();
    let world_reloaded = reloaded.to_world();
    let keys_edited = chunk_keys(&world_edited, &|| false).unwrap().unwrap();
    let keys_reloaded = chunk_keys(&world_reloaded, &|| false).unwrap().unwrap();
    assert_eq!(keys_reloaded, keys_edited);
    for &key in &keys_edited {
        let ce = world_edited.chunk(key).unwrap().map(|c| ChunkCells::of(&c));
        let cr = world_reloaded.chunk(key).unwrap().map(|c| ChunkCells::of(&c));
        assert_eq!(cr, ce, "chunk {key:?} matches bit for bit on reload");
    }

    let oct_edited = Octree::build(&world_edited, &|| false).unwrap().unwrap();
    let oct_reloaded = Octree::build(&world_reloaded, &|| false).unwrap().unwrap();
    assert_eq!(oct_reloaded, oct_edited);
    for id in 0..oct_edited.len() {
        assert_eq!(oct_reloaded.summary(id).mass.to_bits(), oct_edited.summary(id).mass.to_bits());
    }

    let mut scene = dev::void();
    scene.name = "recipe-gravity".into();
    scene.duration = 2.0;
    scene.array.towers =
        vec![TowerSpec::at("tower 1", [4.0, 4.0, 16.0]), TowerSpec::at("tower 2", [-16.0, -16.0, 16.0])];
    scene.world = Some(spec.clone());
    scene.world.as_mut().unwrap().read.radius = 4.0;
    let readers = Readers::new(&scene);
    let read_edited =
        read_world_of(&world_edited, &scene, &readers, &[0.0, 0.0], &|| false).unwrap().unwrap();
    let read_reloaded =
        read_world_of(&world_reloaded, &scene, &readers, &[0.0, 0.0], &|| false).unwrap().unwrap();
    for (te, tr) in read_edited.towers.iter().zip(&read_reloaded.towers) {
        assert_eq!(tr.audited.reading.lower.to_bits(), te.audited.reading.lower.to_bits());
        assert_eq!(tr.audited.reading.upper.to_bits(), te.audited.reading.upper.to_bits());
        assert_eq!(tr.gradiometer.to_bits(), te.gradiometer.to_bits());
        assert_eq!(tr.ledger[0].to_bits(), te.ledger[0].to_bits());
    }

    // 5. `Engine` end-to-end check on a recipe + piece world (supporting S25 demo step 7 and
    //    `TASK-S25-53`).
    let mut engine_scene = scene.clone();
    {
        let w = engine_scene.world.as_mut().unwrap();
        // Keep a compact patch so `Engine::settle` runs in well under a second in debug builds.
        let compact = Recipe {
            seed: 0x0524_0007,
            layers: vec![Layer::HeightField {
                material: 1,
                lo: [-16.0, -16.0],
                hi: [16.0, 16.0],
                bottom: -2.0,
                height: Expr::Add(
                    Box::new(Expr::Const(0.5)),
                    Box::new(Expr::Value { spacing_log2: 2, amplitude: 0.8, salt: 5 }),
                ),
            }],
        };
        w.recipe = Some(RecipeSpec::from(&compact));
        w.pieces.push(PieceSpec {
            label: "monument".into(),
            material: 2,
            kind: PieceKind::Box { centre: [2.0, 0.0, 2.0], size: [2.0, 2.0, 3.0] },
        });
    }
    let mut engine = Engine::new();
    engine.apply(Command::load(engine_scene)).expect("load recipe scene in Engine");
    assert!(engine.settle(Duration::from_secs(60)), "recipe scene settled in Engine");
    let (_, sig) = engine.signal();
    let sig = sig.expect("settled signal");
    assert!(!sig.gradiometer.is_empty() && sig.gradiometer.iter().all(|v| v.is_finite()));
    let Ok(Reply::Reading(reading)) =
        engine.query(&Query::Reading(Some(cav_core::time::Time::from_seconds(0.5))))
    else {
        panic!("expected reading reply");
    };
    assert_eq!(reading.towers.len(), 2);

    // 6. Proportionality at 0, 1, 10, and 100 edited chunks — measured for both sparse per-cell
    //    deltas (`CELL_DELTA_VERSION`) and deflate-sealed whole-chunk edits (`SEALED_VERSION`).
    let precomputed_rich: Vec<(ChunkKey, ChunkCells)> = (0..100usize)
        .map(|idx| {
            let cx = (idx as i64 % 10) - 5;
            let cy = (idx as i64 / 10) - 5;
            let key = ChunkKey::new(cx, cy, 0);
            (key, patterned_chunk_cells(&spec, key, idx as u64 + 100))
        })
        .collect();
    let mut cell_sizes = [0usize; 4];
    let mut sealed_sizes = [0usize; 4];
    for (slot, count) in [0usize, 1, 10, 100].into_iter().enumerate() {
        let mut sparse_w = SavedWorld::new(spec.clone()).unwrap();
        let mut whole_w = SavedWorld::new(spec.clone()).unwrap();
        for &(key, ref rich_chunk) in precomputed_rich.iter().take(count) {
            let cell = [key.x * 32 + 12, key.y * 32 + 12, 3];
            sparse_w.fill_cells(cell, [cell[0] + 1, cell[1] + 1, cell[2] + 1], Some((8, 2))).unwrap();
            whole_w.edit_cells(key, Some(rich_chunk)).unwrap();
        }
        assert_eq!(sparse_w.delta_chunk_count(), count);
        assert_eq!(whole_w.delta_chunk_count(), count);
        let sparse_bytes = encode_saved_world(&sparse_w).unwrap();
        let whole_bytes = encode_saved_world(&whole_w).unwrap();
        if count > 0 {
            assert!(delta_record_versions(&sparse_bytes).iter().all(|(_, v, _)| *v == CELL_DELTA_VERSION));
            assert!(
                delta_record_versions(&whole_bytes)
                    .iter()
                    .all(|(_, v, _)| *v == SEALED_VERSION || *v == PACKED_VERSION)
            );
        }
        cell_sizes[slot] = sparse_bytes.len();
        sealed_sizes[slot] = whole_bytes.len();
    }
    println!(
        "K6 byte table (sparse per-cell 2x2x2 edit): 0={} B, 1={} B (+{} B), 10={} B (+{} B), 100={} B (+{} B)",
        cell_sizes[0],
        cell_sizes[1],
        cell_sizes[1] - cell_sizes[0],
        cell_sizes[2],
        cell_sizes[2] - cell_sizes[0],
        cell_sizes[3],
        cell_sizes[3] - cell_sizes[0],
    );
    println!(
        "K6 byte table (sealed whole-chunk edit):    0={} B, 1={} B (+{} B), 10={} B (+{} B), 100={} B (+{} B)",
        sealed_sizes[0],
        sealed_sizes[1],
        sealed_sizes[1] - sealed_sizes[0],
        sealed_sizes[2],
        sealed_sizes[2] - sealed_sizes[0],
        sealed_sizes[3],
        sealed_sizes[3] - sealed_sizes[0],
    );

    for sizes in [cell_sizes, sealed_sizes] {
        let [s0, s1, s10, s100] = sizes;
        let d1 = s1 - s0;
        let d10 = s10 - s0;
        let d100 = s100 - s0;
        assert!(s0 < 512 && s0 < s1 && s1 < s10 && s10 < s100, "{sizes:?}");
        assert!((7 * d1..=13 * d1).contains(&d10), "d10={d10} vs 10*d1={}", 10 * d1);
        assert!((70 * d1..=130 * d1).contains(&d100), "d100={d100} vs 100*d1={}", 100 * d1);
    }
    assert!(
        cell_sizes[3] * 4 < sealed_sizes[3],
        "per-cell sparse delta ({} B) is much smaller than 100 whole-chunk records ({} B)",
        cell_sizes[3],
        sealed_sizes[3]
    );

    // 7. Three deterministic failing controls (`K6`):
    //    Control 1: `save_all_chunks` writes all 400+ generated chunks on an unedited world.
    let all_chunks = encode_saved_world_with_control(
        &unedited,
        EncodeControl { save_all_chunks: true, uncanonical_log: false },
    )
    .unwrap();
    println!(
        "K6 control 1 (save_all_chunks on unedited {} chunks): {} B vs canonical {} B",
        base_keys.len(),
        all_chunks.len(),
        written_0
    );
    assert!(all_chunks.len() > 20_000 && all_chunks.len() > 50 * written_0);
    assert!(decode_saved_world(&all_chunks).is_err());

    //    Control 2: `uncanonical_log` fails order-independence and revert-to-recipe elision.
    let uncanon = EncodeControl { save_all_chunks: false, uncanonical_log: true };
    let uncanon_a = encode_saved_world_with_control(&order_a, uncanon).unwrap();
    let uncanon_b = encode_saved_world_with_control(&order_b, uncanon).unwrap();
    assert_ne!(uncanon_a, uncanon_b, "uncanonical append log depends on edit order");
    let uncanon_rev = encode_saved_world_with_control(&reverted, uncanon).unwrap();
    assert!(uncanon_rev.len() > written_0 + 200, "uncanonical log retains reverted chunks");
    assert!(decode_saved_world(&uncanon_a).is_err());

    //    Control 3: `skip_delta` ignores saved edits on reload and misses both chunks and gravity.
    let skipped = decode_saved_world_with_control(
        &bytes_a,
        cav_engine::world::MAX_WORLD_FILE_BYTES,
        DecodeControl { skip_delta: true },
    )
    .unwrap();
    assert_ne!(skipped.cells(sealed_key).unwrap(), order_a.cells(sealed_key).unwrap());
    let read_skipped =
        read_world_of(&skipped.to_world(), &scene, &readers, &[0.0, 0.0], &|| false).unwrap().unwrap();
    assert_ne!(read_skipped.towers[0].gradiometer.to_bits(), read_edited.towers[0].gradiometer.to_bits());
}

#[test]
fn saved_world_refuses_corrupt_headers_caps_and_non_canonical_deltas() {
    let dir = TempDir::new("corrupt");
    let spec = terrain_recipe_world_spec();
    let mut saved = SavedWorld::new(spec.clone()).unwrap();
    saved
        .edit_cells(ChunkKey::new(0, 0, 0), Some(&patterned_chunk_cells(&spec, ChunkKey::new(0, 0, 0), 1)))
        .unwrap();
    saved
        .edit_cells(ChunkKey::new(1, 0, 0), Some(&patterned_chunk_cells(&spec, ChunkKey::new(1, 0, 0), 2)))
        .unwrap();
    let good = encode_saved_world(&saved).unwrap();
    let path = dir.path().join("good.cavw");
    save_world_file(&path, &saved).unwrap();

    // Tight memory cap refused cleanly without truncation, both from slice and from file.
    let cap_err = decode_saved_world_with_cap(&good, 64).unwrap_err();
    assert!(cap_err.contains("byte cap"), "{cap_err}");
    let file_cap_err = load_world_file_with_cap(&path, 64).unwrap_err();
    assert!(file_cap_err.contains("byte cap"), "{file_cap_err}");

    // Bad magic.
    let mut bad_magic = good.clone();
    bad_magic[0] = b'X';
    assert!(decode_saved_world(&bad_magic).unwrap_err().contains("not a CAVW"));

    // Wrong version.
    let mut bad_ver = good.clone();
    bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
    assert!(decode_saved_world(&bad_ver).unwrap_err().contains("version 99"));

    // Corrupt recipe hash.
    let mut bad_rhash = good.clone();
    bad_rhash[20] ^= 0x01;
    assert!(decode_saved_world(&bad_rhash).unwrap_err().contains("recipe hash"));

    // Corrupt content hash.
    let mut bad_chash = good.clone();
    bad_chash[12] ^= 0x01;
    assert!(decode_saved_world(&bad_chash).unwrap_err().contains("content hash"));

    // Trailing byte refused.
    let mut trailing = good.clone();
    trailing.push(0);
    assert!(decode_saved_world(&trailing).unwrap_err().contains("trailing"));

    // Locate `delta_count` offset in `unedited` so we can craft hostile delta headers cleanly.
    let unedited_bytes = encode_saved_world(&SavedWorld::new(spec.clone()).unwrap()).unwrap();
    let delta_count_offset = unedited_bytes.len() - 4;

    // `delta_count > MAX_DELTA_CHUNKS` refused immediately.
    let mut over_max = unedited_bytes.clone();
    over_max[delta_count_offset..].copy_from_slice(&((MAX_DELTA_CHUNKS as u32) + 1).to_le_bytes());
    assert!(decode_saved_world(&over_max).unwrap_err().contains("MAX_DELTA_CHUNKS"));

    // `delta_count <= MAX_DELTA_CHUNKS` but impossible for remaining slice length refused before loop.
    let mut truncated_claim = unedited_bytes.clone();
    truncated_claim[delta_count_offset..].copy_from_slice(&50_000u32.to_le_bytes());
    assert!(decode_saved_world(&truncated_claim).unwrap_err().contains("delta entries need at least"));

    // Out-of-order delta keys refused.
    let versions = delta_record_versions(&good);
    assert_eq!(versions.len(), 2);
    let rec0_total = 28 + versions[0].2;
    let rec1_total = 28 + versions[1].2;
    let body_start = good.len() - rec0_total - rec1_total;
    let mut swapped = good[..body_start].to_vec();
    swapped.extend_from_slice(&good[body_start + rec0_total..]);
    swapped.extend_from_slice(&good[body_start..body_start + rec0_total]);
    assert!(decode_saved_world(&swapped).unwrap_err().contains("strictly ascending"));

    // Redundant delta entry (equal to what the recipe generates) refused as non-canonical.
    let base_0 = World::new(&spec).chunk(ChunkKey::new(0, 0, 0)).unwrap();
    let redundant_rec =
        cav_core::voxel::packed::encode_chunk(ChunkKey::new(0, 0, 0), spec.supersample, base_0.as_ref())
            .unwrap();
    let mut redundant = unedited_bytes.clone();
    redundant[delta_count_offset..].copy_from_slice(&1u32.to_le_bytes());
    for c in [0i64, 0, 0] {
        redundant.extend_from_slice(&c.to_le_bytes());
    }
    redundant.extend_from_slice(&(redundant_rec.len() as u32).to_le_bytes());
    redundant.extend_from_slice(&redundant_rec);
    assert!(decode_saved_world(&redundant).unwrap_err().contains("equals what the recipe generates"));

    // Non-canonical `PACKED_VERSION` and `SEALED_VERSION` delta records (8 unmerged identical sibling
    // level-0 leaves at Morton keys `0..8` that `packed::decode_cells` accepts and that differ from
    // `base_0`, yet collapse to 1 level-1 leaf under `canonicalise`) are refused before `content_hash`.
    let unmerged = cav_core::voxel::world::ChunkCells {
        key: ChunkKey::new(0, 0, 0),
        palette: vec![2],
        leaves: (0..8u32)
            .map(|m| cav_core::voxel::Leaf { key: m, level: 0, count: 8, material: 0 })
            .collect(),
    };
    let unmerged_packed =
        cav_core::voxel::packed::encode_cells(ChunkKey::new(0, 0, 0), spec.supersample, Some(&unmerged))
            .unwrap();
    let unmerged_sealed = cav_engine::sealed::seal(&unmerged_packed);
    for bad_rec in [&unmerged_packed, &unmerged_sealed] {
        let mut non_canon = unedited_bytes.clone();
        non_canon[delta_count_offset..].copy_from_slice(&1u32.to_le_bytes());
        for c in [0i64, 0, 0] {
            non_canon.extend_from_slice(&c.to_le_bytes());
        }
        non_canon.extend_from_slice(&(bad_rec.len() as u32).to_le_bytes());
        non_canon.extend_from_slice(bad_rec);
        let err = decode_saved_world(&non_canon).unwrap_err();
        assert!(err.contains("not canonical"), "expected canonicality refusal, got: {err}");
    }
}
