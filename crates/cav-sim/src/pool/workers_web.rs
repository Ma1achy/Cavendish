//! The pool's workers in a page (`crate::pool`'s seam): none, so every step runs on its caller.

/// Runs nothing and says so: a page makes no thread.
pub(super) fn lanes(_helpers: usize, _helper: &(dyn Fn() + Sync), _own: &(dyn Fn() + Sync)) -> bool {
    false
}

/// A page never makes workers.
pub(super) fn made() -> bool {
    false
}

/// A page has no workers.
pub(super) fn count() -> Option<usize> {
    None
}
