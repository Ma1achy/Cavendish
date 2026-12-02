# TASK-S24-06: compressed chunks: report

Branch `task/TASK-S24-06`. Record: `docs/slices/S25.md` §7.29 (criteria C1 to C6 written before any
measurement, then the results). Row K5.

## What was built
- `cav-core/src/voxel/packed.rs` (version 1): a chunk as five columns (gaps of empty cells over
  Morton order, levels, palette indices, a full-leaf flag, and the exact-skin side table: the partial
  counts of the leaves that are not full). Each column is a constant, bit-packed or run-length,
  whichever is shortest. `encode_chunk`, `encode_cells`, `decode_chunk`, `decode_cells`. Every count
  is checked before it is reserved (leaf count against the chunk's cells, bit-packed lengths from the
  count, runs against the values and the bytes, values against their column's maximum, nothing left
  over).
- `cav-engine/src/sealed.rs` (version 2): deflate over a packed record, only where shorter;
  `unseal` limits the inflater to the stated length (a bomb stops there). Dependency: `miniz_oxide`
  0.9 (pure Rust, already in the lock through png and flate2), in `cav-engine`, not `cav-core`
  (whose contract takes no outside crate). It earned its place by C6: 43 to 85 % off the packed bytes
  and about 134 MB s⁻¹ of packed bytes to unseal.
- `region::build_chunk` (shared tail of the S5 reader and the packed one). Region files are
  unchanged (version 2); the packed records are not yet written by them (TASK-S25-14 and
  TASK-S24-07 choose).
- Docs: ARCHITECTURE (the crates table and the world-volume row), `docs/extending/a-world-piece.md`
  step 6, the crate headers.

## Results (this PC: a shared cloud machine, release)
| world | S5 record B | packed B | ratio | sealed B | ratio |
|---|---|---|---|---|---|
| smooth terrain + house, k = 2 (48 chunks) | 149,841 | 22,477 | 0.150 | n/a | per-chunk deflate of packed: 0.57 |
| noise terrain, k = 3 (48 chunks) | 206,882 | 25,316 | 0.122 | n/a | 0.26 |
| `town`, all 5,454 chunks | 23,173,812 | 3,169,213 | 0.137 | 464,014 | 0.020 |

Speed, MB s⁻¹ of S5's bytes, `town`: pack 368, seal 219, `decode_cells` 706, `decode_chunk` 40
(S5's own 43: the tree's moments), `unseal` 983.

## Tests
`compressed_chunks_round_trip`, `the_packed_record_is_shorter`, `a_changed_chunk_is_a_changed_record`,
`a_broken_record_is_refused`, `a_worst_case_chunk_fits_the_cap`, `the_columns_choose_the_shortest_mode`
(`cav-core`); `a_sealed_chunk_round_trips_and_is_shorter`, `a_damaged_sealed_chunk_is_refused`
(`cav-engine`); `compressed_chunks_of_town_round_trip` (`cav-engine/tests`); `packed_memory`
(`cav-memtest`: 200,000 hostile records, at most 115,289 B held; control: a reserve-before-check
decoder holds over 100 MiB). Measurements, ignored, release: `packed_measured`, `town_measured`.

## Honest notes
- C5 (decode ≥ 100 MB s⁻¹): met by the encode and by `decode_cells`; **`decode_chunk` is 40 to 55
  MB s⁻¹, the same as S5's reader**, since both build the tree. Criterion not moved.
- zstd not measured (no crate or tool here); the criterion was met by deflate.
- The plan's "exact-skin side tables": a chunk here has no cut cells; its exact skin is the leaf
  `count`, which is the side table. Said in §7.29.
- A sealed stream's padding bits mean nothing: a flip there reads as the same chunk.
- Wall times are from a shared machine and are indicative.

## For the coordinator
No GPU tier test, picture or demo. CPU: `cargo test -p cav-core --lib packed`, `cargo test -p cav-engine
sealed` and `--test compressed_chunks`, `cargo test -p cav-memtest --test packed_memory`. To remeasure on the
owner's PC (release, ignored): `cargo test -p cav-core --release --lib packed_measured -- --ignored
--nocapture` and `cargo test -p cav-engine --release --test compressed_chunks town_measured -- --ignored
--nocapture`.

## After the review (PR 344)
Fixed: a sealed stream must end at the record's last byte; the inflater's buffer is exactly the stated
length (`a_bomb_inflates_no_further_than_its_stated_length`, `a_decode_reserves_in_proportion_to_its_claim`);
zero padding bits in bit-packed columns (every bit of every byte flipped in the test); the fuzz bound
512 KiB (worst 275,002 B); the sealed decode measured (50 MB s⁻¹ against 51 packed and S5's 52);
`miniz_oxide` pinned `=0.9.1`; nits. The record is now §7.29 (main took §7.25 to §7.28). See §7.29 "The review's fixes".
