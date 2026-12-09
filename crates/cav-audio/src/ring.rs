//! Fixed `128`-sample internal DSP block and host-callback ring buffer
//! (`docs/research/audio.md` §3.4, §6.1, §6.2 `SA-7`).
//!
//! Host audio devices (WASAPI, CoreAudio, ALSA, Jack) ask for arbitrary callback chunk sizes
//! (`1 ..= 1 500` frames or more), whereas stateful block processing and control-tick alignment
//! require a fixed internal quantum of [`BLOCK_LEN`] (`128` samples).
//!
//! [`BlockRing`] decouples the two while maintaining the exact invariant
//! `input_staging_len + output_available_len == SOFTWARE_LATENCY_SAMPLES` (`128` frames):
//! 1. Every internal DSP call runs on exact `128`-frame boundaries `[0..128], [128..256], …`
//!    irrespective of the callback size sequence;
//! 2. Output bytes are bit-for-bit identical for every callback size sequence;
//! 3. An impulse at input/source sample `n` emerges at output sample
//!    `n + SOFTWARE_LATENCY_SAMPLES` (`L = 128` samples) for every callback size (`SA-7`).

use std::ops::{Add, AddAssign, Mul};

use crate::{BLOCK_LEN, SOFTWARE_LATENCY_SAMPLES};

/// One stereo sample frame (`left` and `right` channels, linear amplitude in `f64`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StereoFrame {
    /// Left ear / channel sample.
    pub left: f64,
    /// Right ear / channel sample.
    pub right: f64,
}

impl StereoFrame {
    /// Silence (`0.0, 0.0`).
    pub const ZERO: Self = Self { left: 0.0, right: 0.0 };

    /// Constructs a stereo frame `(left, right)`.
    #[must_use]
    pub const fn new(left: f64, right: f64) -> Self {
        Self { left, right }
    }
}

impl Add for StereoFrame {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self { left: self.left + rhs.left, right: self.right + rhs.right }
    }
}

impl AddAssign for StereoFrame {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.left += rhs.left;
        self.right += rhs.right;
    }
}

impl Mul<f64> for StereoFrame {
    type Output = Self;
    #[inline]
    fn mul(self, gain: f64) -> Self {
        Self { left: self.left * gain, right: self.right * gain }
    }
}

/// Fixed-block (`128`-frame) duplex/pull callback ring buffer with exact `128`-frame software
/// latency.
#[derive(Clone, Debug)]
pub struct BlockRing {
    in_staging: [StereoFrame; BLOCK_LEN],
    in_len: usize,
    out_ring: Vec<StereoFrame>,
    out_mask: usize,
    out_head: usize,
    out_len: usize,
    next_block_sample: u64,
}

impl BlockRing {
    /// Creates a ring buffer pre-primed with [`SOFTWARE_LATENCY_SAMPLES`] (`128`) silent frames so
    /// arbitrary host callback sizes never underflow.
    #[must_use]
    pub fn new() -> Self {
        let capacity = 512usize;
        Self {
            in_staging: [StereoFrame::ZERO; BLOCK_LEN],
            in_len: 0,
            out_ring: vec![StereoFrame::ZERO; capacity],
            out_mask: capacity - 1,
            out_head: 0,
            out_len: SOFTWARE_LATENCY_SAMPLES,
            next_block_sample: 0,
        }
    }

    /// Resets the ring buffer to its initial pre-primed state at sample `0`.
    pub fn reset(&mut self) {
        self.in_staging = [StereoFrame::ZERO; BLOCK_LEN];
        self.in_len = 0;
        self.out_ring.fill(StereoFrame::ZERO);
        self.out_head = 0;
        self.out_len = SOFTWARE_LATENCY_SAMPLES;
        self.next_block_sample = 0;
    }

    /// Stated fixed software latency in frames (`128` samples).
    #[must_use]
    pub const fn latency_samples(&self) -> usize {
        SOFTWARE_LATENCY_SAMPLES
    }

    /// Sample index at which the next internal `128`-sample DSP block will begin.
    #[must_use]
    pub const fn next_block_sample(&self) -> u64 {
        self.next_block_sample
    }

    /// Number of staged input frames waiting to complete a `128`-frame block (`0 .. 128`).
    #[must_use]
    pub const fn staged_input_len(&self) -> usize {
        self.in_len
    }

    /// Number of rendered output frames currently queued for the host (`1 ..= 128` between
    /// callbacks).
    #[must_use]
    pub const fn available_output_len(&self) -> usize {
        self.out_len
    }

    /// Feeds `input` frames and fills `output` (`input.len() == output.len()`) of arbitrary length,
    /// invoking `dsp_block(block_start_sample, &in_block, &mut out_block)` strictly on fixed
    /// [`BLOCK_LEN`] (`128`-sample) boundaries.
    pub fn process_callback(
        &mut self,
        input: &[StereoFrame],
        output: &mut [StereoFrame],
        mut dsp_block: impl FnMut(u64, &[StereoFrame; BLOCK_LEN], &mut [StereoFrame; BLOCK_LEN]),
    ) {
        assert_eq!(
            input.len(),
            output.len(),
            "BlockRing::process_callback requires input.len() == output.len()"
        );
        // Feed in bounded sub-slices so `out_ring` never needs to grow beyond 512 frames even if a
        // caller passes a multi-thousand-frame offline buffer at once.
        let mut offset = 0usize;
        let mut out_scratch = [StereoFrame::ZERO; BLOCK_LEN];
        while offset < output.len() {
            let chunk = (output.len() - offset).min(BLOCK_LEN);
            for i in 0..chunk {
                self.in_staging[self.in_len] = input[offset + i];
                self.in_len += 1;
                if self.in_len == BLOCK_LEN {
                    out_scratch.fill(StereoFrame::ZERO);
                    dsp_block(self.next_block_sample, &self.in_staging, &mut out_scratch);
                    self.next_block_sample += BLOCK_LEN as u64;
                    self.in_len = 0;
                    self.push_output_block(&out_scratch);
                }
            }
            for dst in &mut output[offset..offset + chunk] {
                *dst = self.pop_output_frame();
            }
            offset += chunk;
            debug_assert_eq!(self.in_len + self.out_len, SOFTWARE_LATENCY_SAMPLES);
        }
    }

    /// Pull-only callback convenience for source synthesis (no external audio input stream):
    /// fills `output` of arbitrary length while running `generate_block(block_start_sample, &mut
    /// out_block)` on fixed `128`-sample boundaries with the same [`SOFTWARE_LATENCY_SAMPLES`]
    /// (`128`-frame) offset as [`Self::process_callback`].
    pub fn pull_callback(
        &mut self,
        output: &mut [StereoFrame],
        mut generate_block: impl FnMut(u64, &mut [StereoFrame; BLOCK_LEN]),
    ) {
        let mut offset = 0usize;
        let mut out_scratch = [StereoFrame::ZERO; BLOCK_LEN];
        while offset < output.len() {
            let chunk = (output.len() - offset).min(BLOCK_LEN);
            for _ in 0..chunk {
                self.in_len += 1;
                if self.in_len == BLOCK_LEN {
                    out_scratch.fill(StereoFrame::ZERO);
                    generate_block(self.next_block_sample, &mut out_scratch);
                    self.next_block_sample += BLOCK_LEN as u64;
                    self.in_len = 0;
                    self.push_output_block(&out_scratch);
                }
            }
            for dst in &mut output[offset..offset + chunk] {
                *dst = self.pop_output_frame();
            }
            offset += chunk;
            debug_assert_eq!(self.in_len + self.out_len, SOFTWARE_LATENCY_SAMPLES);
        }
    }

    #[inline]
    fn push_output_block(&mut self, block: &[StereoFrame; BLOCK_LEN]) {
        debug_assert!(self.out_len + BLOCK_LEN <= self.out_ring.len());
        let mut write = (self.out_head + self.out_len) & self.out_mask;
        for &frame in block {
            self.out_ring[write] = frame;
            write = (write + 1) & self.out_mask;
        }
        self.out_len += BLOCK_LEN;
    }

    #[inline]
    fn pop_output_frame(&mut self) -> StereoFrame {
        debug_assert!(self.out_len > 0);
        let frame = self.out_ring[self.out_head];
        self.out_head = (self.out_head + 1) & self.out_mask;
        self.out_len -= 1;
        frame
    }
}

impl Default for BlockRing {
    fn default() -> Self {
        Self::new()
    }
}
