//! The pool's workers in a page (`crate::pool`'s seam): none, so every step runs on its caller.

/// Runs nothing and says so: a page makes no thread.
pub(super) fn lanes(_count: usize, _lane: &(dyn Fn() + Sync)) -> bool {
    false
}
