//! Bounded circular buffer of recent frames and their 32-byte [`SpanRecord`]s
//! (`docs/research/profiler.md` §§2.3, 7.1).

use crate::{SpanAlloc, SpanRecord};

/// Number of recent frames retained in the live ring (`docs/research/profiler.md` §7.1: `N = 512`).
pub const FRAME_RING_CAP: usize = 512;

/// Maximum [`SpanRecord`]s stored in a single frame slot before counting `dropped_spans`.
///
/// At 32 bytes per record, 16,384 records cap one frame slot at 512 KiB so an unbounded burst or a
/// run that never calls `end_frame` cannot grow memory without bound.
pub const MAX_FRAME_SPANS: usize = 16_384;

/// One completed frame stored in the [`FrameRing`].
#[derive(Clone, Debug, Default)]
pub struct FrameRecord {
    /// Monotonic 0-based frame number since the start of the process or last `reset`.
    pub index: u64,
    /// Frame start timestamp in nanoseconds since the profiler epoch.
    pub start_ns: u64,
    /// Frame wall duration in nanoseconds.
    pub duration_ns: u64,
    /// Span records drained during this frame (at most [`MAX_FRAME_SPANS`]).
    pub spans: Vec<SpanRecord>,
    /// Per-span allocation deltas aligned 1:1 with `spans` when allocator tracking is active
    /// (empty when allocator tracking is inactive).
    pub span_allocs: Vec<SpanAlloc>,
    /// Number of span records dropped from this frame's trace list past [`MAX_FRAME_SPANS`].
    pub dropped_spans: u64,
}

/// Bounded ring of the last [`FRAME_RING_CAP`] completed frames plus the in-progress frame.
#[derive(Debug)]
pub struct FrameRing {
    slots: Vec<FrameRecord>,
    head: usize,
    len: usize,
    next_index: u64,
    active: FrameRecord,
    frame_open: bool,
}

impl Default for FrameRing {
    fn default() -> Self {
        Self::new(FRAME_RING_CAP)
    }
}

impl FrameRing {
    /// Creates a bounded frame ring holding at most `capacity` completed frames (at least 1,
    /// at most [`FRAME_RING_CAP`]).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.clamp(1, FRAME_RING_CAP);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(FrameRecord::default());
        }
        Self { slots, head: 0, len: 0, next_index: 0, active: FrameRecord::default(), frame_open: false }
    }

    /// Clears all completed frames and the in-progress frame, keeping slot allocations.
    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            slot.spans.clear();
            slot.span_allocs.clear();
            slot.dropped_spans = 0;
            slot.duration_ns = 0;
            slot.start_ns = 0;
            slot.index = 0;
        }
        self.head = 0;
        self.len = 0;
        self.next_index = 0;
        self.active.spans.clear();
        self.active.span_allocs.clear();
        self.active.dropped_spans = 0;
        self.active.start_ns = 0;
        self.active.duration_ns = 0;
        self.frame_open = false;
    }

    /// Marks the start of a frame at `now_ns`.
    pub fn begin_frame(&mut self, now_ns: u64) {
        self.active.index = self.next_index;
        self.active.start_ns = now_ns;
        self.active.duration_ns = 0;
        self.active.spans.clear();
        self.active.span_allocs.clear();
        self.active.dropped_spans = 0;
        self.frame_open = true;
    }

    /// Appends drained `records` into the active frame slot up to [`MAX_FRAME_SPANS`], counting
    /// any excess in `dropped_spans`.
    pub fn push_records(&mut self, records: &[SpanRecord]) {
        self.push_records_with_allocs(records, &[]);
    }

    /// Appends drained `records` and optional parallel `allocs` into the active frame slot up to
    /// [`MAX_FRAME_SPANS`], counting any excess in `dropped_spans`.
    pub fn push_records_with_allocs(&mut self, records: &[SpanRecord], allocs: &[SpanAlloc]) {
        if records.is_empty() {
            return;
        }
        let room = MAX_FRAME_SPANS.saturating_sub(self.active.spans.len());
        let take = room.min(records.len());
        if take > 0 {
            let prev_len = self.active.spans.len();
            self.active.spans.extend_from_slice(&records[..take]);
            if !allocs.is_empty() || !self.active.span_allocs.is_empty() {
                if self.active.span_allocs.len() < prev_len {
                    self.active.span_allocs.resize(prev_len, SpanAlloc::default());
                }
                let take_allocs = take.min(allocs.len());
                self.active.span_allocs.extend_from_slice(&allocs[..take_allocs]);
                if take_allocs < take {
                    self.active.span_allocs.resize(prev_len + take, SpanAlloc::default());
                }
            }
        }
        if records.len() > take {
            self.active.dropped_spans += (records.len() - take) as u64;
        }
    }

    /// Completes the current frame at `now_ns`, rotating it into the bounded ring without
    /// reallocating existing frame `Vec`s, and returns its duration in nanoseconds.
    pub fn end_frame(&mut self, now_ns: u64) -> u64 {
        let start = if self.frame_open { self.active.start_ns } else { now_ns };
        let duration_ns = now_ns.saturating_sub(start);
        self.active.index = self.next_index;
        self.active.start_ns = start;
        self.active.duration_ns = duration_ns;
        self.next_index += 1;

        let cap = self.slots.len();
        let write_at = if self.len < cap {
            let idx = (self.head + self.len) % cap;
            self.len += 1;
            idx
        } else {
            let idx = self.head;
            self.head = (self.head + 1) % cap;
            idx
        };

        // Swap the active frame's `Vec<SpanRecord>` with the overwritten slot's `Vec` and clear it,
        // reusing its capacity on subsequent frames.
        std::mem::swap(&mut self.slots[write_at], &mut self.active);
        self.active.spans.clear();
        self.active.span_allocs.clear();
        self.active.dropped_spans = 0;
        self.active.start_ns = now_ns;
        self.active.duration_ns = 0;
        self.frame_open = true;
        duration_ns
    }

    /// Number of completed frames currently retained (`0..=capacity`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether zero completed frames are currently retained.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total number of frames ended since start or last `clear`.
    #[must_use]
    pub const fn total_frames(&self) -> u64 {
        self.next_index
    }

    /// Snapshots the retained frames in chronological order (oldest to newest).
    #[must_use]
    pub fn frames(&self) -> Vec<FrameRecord> {
        let cap = self.slots.len();
        (0..self.len).map(|i| self.slots[(self.head + i) % cap].clone()).collect()
    }

    /// Heap bytes owned by this ring's frame slots and active frame buffer.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        let slot_vecs: usize = self
            .slots
            .iter()
            .map(|s| {
                s.spans.capacity() * size_of::<SpanRecord>()
                    + s.span_allocs.capacity() * size_of::<SpanAlloc>()
            })
            .sum();
        self.slots.capacity() * size_of::<FrameRecord>()
            + slot_vecs
            + self.active.spans.capacity() * size_of::<SpanRecord>()
            + self.active.span_allocs.capacity() * size_of::<SpanAlloc>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_record(callsite: u32) -> SpanRecord {
        SpanRecord { callsite, thread: 0, depth: 0, start_ns: 10, duration_ns: 20, args: [0, 0] }
    }

    #[test]
    fn ring_wraps_at_capacity_and_caps_per_frame_spans() {
        let mut ring = FrameRing::new(4);
        ring.begin_frame(1_000);
        for f in 0..10u64 {
            let batch = vec![dummy_record(f as u32); 3];
            ring.push_records(&batch);
            ring.end_frame(1_000 + (f + 1) * 1_000);
        }
        assert_eq!(ring.len(), 4);
        assert_eq!(ring.total_frames(), 10);
        let kept = ring.frames();
        let indices: Vec<u64> = kept.iter().map(|r| r.index).collect();
        assert_eq!(indices, vec![6, 7, 8, 9], "oldest 6 frames overwritten in ring order");
        assert!(kept.iter().all(|r| r.duration_ns == 1_000 && r.spans.len() == 3));

        // Per-frame span cap: pushing past MAX_FRAME_SPANS across multiple drains bounds memory
        // and counts exact dropped_spans.
        let batch_a = vec![dummy_record(98); 10_000];
        let batch_b = vec![dummy_record(99); MAX_FRAME_SPANS - 10_000 + 250];
        let mut uncapped_control = Vec::new();
        for batch in [&batch_a, &batch_b] {
            ring.push_records(batch);
            uncapped_control.extend_from_slice(batch);
        }
        ring.end_frame(20_000);
        let last = ring.frames().pop().unwrap();
        assert_eq!(last.spans.len(), MAX_FRAME_SPANS);
        assert_eq!(last.dropped_spans, 250);

        // Control: the identical batch sequence fed to an uncapped accumulator exceeds MAX_FRAME_SPANS
        // by exactly `dropped_spans`.
        assert_eq!(uncapped_control.len(), MAX_FRAME_SPANS + 250);
        assert!(uncapped_control.len() > last.spans.len());
    }
}
