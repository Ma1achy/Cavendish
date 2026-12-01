//! The world store's cap in a native process.

/// The most bytes the process's world store holds natively: 512 MiB (`docs/slices/S25.md` §3.1,
/// X1). `town`'s octree, tower reads and most of its chunks' trees fit (its trees alone are about
/// 580 MB, about 108 kB a chunk, `docs/slices/S25.md` §7.3; the rest are made again when a walk needs them).
pub const MAX_WORLD_STORE_BYTES: usize = 512 << 20;
