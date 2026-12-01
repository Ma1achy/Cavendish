//! The world store's cap in a page.

/// The most bytes a page's world store holds: 128 MiB in each of its Web Workers
/// (`docs/slices/S25.md` §3.1, X1); a page's whole memory is a few GiB at most.
pub const MAX_WORLD_STORE_BYTES: usize = 128 << 20;
