# TASK-S25-14: saving off the frame (region files and compressed chunks): report

Branch `task/TASK-S25-14`. Record: `docs/slices/S25.md` §7.37. Exit row `K7`.

## What was built
- **Region format 3 and region manifests (`crates/cav-core/src/voxel/region.rs`).**
  - Bumped `VERSION` from `2` to `3`: 64-bit `ChunkKey`s with compressed slot records (`packed`
    version 1 in `cav-core`, or deflated by `cav_engine::sealed` version 2, bounded by
    `MAX_RECORD_BYTES = MAX_PACKED_BYTES` and `MAX_REGION_BYTES`).
  - Added `Region::from_slots` (single-allocation compact region assembly), `chunk_of_slot`
    (inverse of `region_of`), `region_hash` (canonical 64-bit FNV-1a over the 512 slots' `packed`
    bytes so compressor versions never shift hashes), and `Manifest` (`"CAVM"` version 1, sorted
    `ChunkKey -> u64`, checked against `MAX_MANIFEST_REGIONS = 65,536` and byte length before any
    allocation).
  - Updated `convert_v1` and added `convert_v2` so both S5's 32-bit and `TASK-S24-02`'s 64-bit
    unpacked region files verify every record and convert to format-3 compressed regions (keeping
    S5's `encode_chunk` / `decode_chunk` as the unpacked reference for `K5`'s ratio and memory
    tests).
- **`sealed::encode_cells` and `sealed::decode_cells` (`crates/cav-engine/src/sealed.rs`).**
  - Encodes and decodes `ChunkCells` directly through deflate + column packing without building
    `VoxTree` mass moments on streaming/cache loads.
- **Off-frame world saving and compressed streaming cache (`crates/cav-engine/src/world/save.rs`,
  `crates/cav-engine/src/world/cache_native.rs`, `crates/cav-engine/src/world/cache_web.rs`,
  `crates/cav-engine/src/world/maker_native.rs`, `crates/cav-engine/src/engine.rs`,
  `crates/cav/src/bench.rs`).**
  - `WorldSave` (pure memory, target-independent, bounded by `MAX_WORLD_SAVE_BYTES` = 512 MiB)
    tracks chunks by 8³-chunk region with per-region `dirty` flags (`from_world`, `edit_chunk`,
    `edit_cells`, `update_from_spec` via `WorldKeys::tree`, `load`).
  - `RegionSaver` (`cav-world-save`) queues only dirty regions as lightweight `Arc` snapshots,
    coalesces repeated edits to the same region in place under `MAX_SAVE_QUEUE_BYTES` (64 MiB),
    seals slots with deflate off the frame, skips any region whose `region_hash` matches
    `manifest.cavr` on disk, writes `.cavr` and `manifest.cavr` atomically via unique
    `.partial.<pid>.<seq>` + `sync_all` + `std::fs::rename`, cleans stale `.partial` files, and
    drains/joins cleanly on `flush()` and `Drop`.
  - Streaming's `Cache` (`cav-cache-save`, `Engine::flush_world_cache`) stages canonical packed
    records in memory for immediate `load`, decodes outside the cache mutex in `maker_native`,
    converts format-1 and format-2 files to sealed format 3 on first use, coalesces background
    region writes atomically, and skips unchanged slots and regions. `cav bench flythrough --cache`
    flushes after the timed loop and reports written vs skipped regions in its trailer.
  - Clean `wasm32-unknown-unknown` seam in `world/cache_web.rs` (no `std::fs`, no `std::thread`,
    no stray `cfg(target_arch)`).

## Tests and failing controls
- `saving_an_edited_world_reloads_to_the_bit_and_rewrites_only_dirty_regions`
  (`crates/cav-engine/tests/world_saving.rs`): 4-region edited world round-trips bit for bit;
  no-op save and edit-then-revert save write 0 regions; editing 1 chunk rewrites only its region
  (`regions_written` delta = 1) while the other 3 regions keep their sentinel `modified()` time and
  exact bytes. **Failing control:** `SaverOptions { rewrite_unchanged: true, .. }` rewrites all 4
  regions and updates all 4 mtimes.
- `saving_off_the_frame_does_not_block_the_engine_step`
  (`crates/cav-engine/tests/world_saving.rs`): with `WriteGate` pausing `cav-world-save` mid-write,
  32 `Engine::poll` + `ViewCommand::Orbit` + `Engine::frame` steps complete while `is_saving()` is
  true, then flush and reload bit for bit. **Failing control:** `SaverOptions { synchronous: true, .. }`
  completes 0 engine steps while the write is held.
- `save_queue_coalesces_edits_enforces_its_cap_and_flushes_on_drop`
  (`crates/cav-engine/tests/world_saving.rs`): 25 same-region edits coalesce under a 2-region cap,
  queuing 4 regions past the cap is refused without exceeding the cap while preserving `dirty`,
  stale `.partial` debris is swept, and `Drop` flushes the final edit cleanly.
- `updating_from_an_edited_spec_and_streaming_cache_skip_unchanged_regions`
  (`crates/cav-engine/tests/world_saving.rs`): moving 1 building in `WorldSpec` re-voxelises only
  its chunks and rewrites 1 region; `Engine` streaming cache writes compressed v3 regions on cold
  run and rewrites 0 regions on warm run with bit-equal resident chunks.
- `load_cap_empty_world_save_as_retry_and_out_of_range_keys`
  (`crates/cav-engine/tests/world_saving.rs`, PR #365 review I1/I2/I5): `WorldSave::load_with_cap`
  tracks cumulative slot bytes and refuses before exceeding `cap` without silent truncation (control:
  exact byte budget loads all 4 regions); 0-region empty `WorldSave` writes `manifest.cavr` and
  round-trips in async and sync modes; Save-As (`RegionSaver::new(dir_b)`) after a 1-chunk edit
  writes all 4 regions; sync/async I/O failures preserve unsaved state for retry; crafted
  out-of-range manifest/slot keys (`> MAX_KEY`) are refused.
- `vacated_chunks_sparse_far_pieces_and_engine_drop_flush`
  (`crates/cav-engine/tests/world_saving.rs`, PR #365 review I2/I3/I4): moving and deleting an
  elevated piece clears vacated slots to `None`, matches `WorldSave::from_world` bit for bit, and
  prunes vacated `.cavr` files and manifest entries; two small boxes `10^6 m` apart are discovered
  sparsely via `octree::chunk_keys`; dropping `Engine` without `flush_world_cache()` joins `Maker`
  workers first and flushes all regions via `Cache::drop`.
- `in_flight_regions_are_not_evicted_while_writer_is_busy` (`cav-engine`, PR #365 review I4),
  `the_region_manifest_and_hash_round_trip_and_refuse_damage` and
  `a_version_1_region_is_converted_to_the_same_chunks` (`cav-core`, including `MAX_REGION_KEY` /
  `MAX_KEY` bounds), `s5_s_region_files_are_read_and_converted` (`cav-engine`), and hostile
  `Manifest` allocation guard in `reading_a_region_is_bounded` (`cav-memtest`).

## GPU / flythrough measurement on the build PC (`K7`, GTX 1660 SUPER, release `cav`)
1. **Cold off-frame save during flythrough** (`cav bench flythrough --scene town --frames 600 --size 1280x720 --max-frame-ms 1000 --read off --cache`):
   - First view resident in **0.52 s** (`2,529` made, `0` from the cache); **600 of 600** frames:
     mean **3.4 ms** (`297 fps`), median **2.971 ms**, 99th percentile **7.637 ms**, **worst frame
     13.5 ms** — every single frame strictly below `S25.md` §7.1's `15.42 ms` baseline `p99`.
   - `# region cache (off the frame): 429 region(s) written, 0 unchanged not rewritten (3068878 bytes)`.
2. **Warm flythrough over the same cache folder:**
   - First view resident in **0.22 s** (`1,243` `level == 0` chunks read from the compressed
     format-3 cache, `1,286` coarse `level > 0` bricks made); **600 of 600** frames: mean **3.1 ms**
     (`319 fps`), median **2.765 ms**, 99th percentile **7.360 ms**, worst **13.5 ms**.
   - `# region cache (off the frame): 0 region(s) written, 0 unchanged not rewritten (0 bytes)`.
- **`K7` met.**
