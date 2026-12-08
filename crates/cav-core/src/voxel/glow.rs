//! A body's glow sidecar (TASK-S21-07): a per-cell **glow scale** byte, kept sparse.
//!
//! A glowing material says how bright it is (`MaterialSpec.glow.radiance`); a *cell* of it may
//! shine at less than the material's full radiance (a lamp's dimmed part, a cooling ember): the
//! cell's scale, 0 to 255 for 0 to 1 of the material's radiance. A cell with no entry here has
//! the full scale [`FULL`], so a body that never sets one holds nothing and a scene that does not
//! use glow costs nothing (the memory rule of the undo history: the sidecar is a side map, never
//! an inline field of a body).
//!
//! Keys are a leaf's Morton key and level in the body's tree (the same pair a cut entry has), so
//! two cells merge into one drawn block only when their scales are equal ([`GlowSidecar::merges`]).
//! The scale is read by the beauty look only; the data look never reads it.
//!
//! Allowed dependencies: `std` only.

use std::collections::BTreeMap;

/// The scale of a cell with no entry: the material's full radiance.
pub const FULL: u8 = 255;

/// Per-cell glow scales of one body, sparse.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GlowSidecar {
    /// `(Morton key, level) → scale`, only where it differs from [`FULL`].
    scales: BTreeMap<(u32, u8), u8>,
}

impl GlowSidecar {
    /// The scale of the cell at (`key`, `level`): its entry, else [`FULL`].
    #[must_use]
    pub fn scale(&self, key: u32, level: u8) -> u8 {
        self.scales.get(&(key, level)).copied().unwrap_or(FULL)
    }

    /// Sets a cell's scale; [`FULL`] removes its entry, so the map holds only what differs.
    pub fn set(&mut self, key: u32, level: u8, scale: u8) {
        if scale == FULL {
            self.scales.remove(&(key, level));
        } else {
            self.scales.insert((key, level), scale);
        }
    }

    /// How many cells differ from [`FULL`].
    #[must_use]
    pub fn len(&self) -> usize {
        self.scales.len()
    }

    /// True when every cell has the full scale (nothing is stored).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.scales.is_empty()
    }

    /// Whether two cells may be drawn as one block: they have the same scale (the merge rule, on
    /// top of the same material).
    #[must_use]
    pub fn merges(&self, a: (u32, u8), b: (u32, u8)) -> bool {
        self.scale(a.0, a.1) == self.scale(b.0, b.1)
    }

    /// Resident heap bytes (a B-tree's nodes hold up to 11 entries of key, level and value each;
    /// counted at 16 bytes an entry, an upper bound for the small maps this holds).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.scales.len() * 16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_sidecar_is_full_scale_and_holds_nothing() {
        // Criteria: no entry means FULL and no bytes; setting FULL stores nothing; a dimmed cell
        // reads back and splits the merge; control: setting 100 stores an entry (a sidecar that
        // stored FULL would fail the emptiness check).
        let mut s = GlowSidecar::default();
        assert_eq!((s.scale(5, 0), s.len(), s.resident_bytes()), (FULL, 0, 0));
        s.set(5, 0, FULL);
        assert!(s.is_empty());
        s.set(5, 0, 100);
        assert_eq!((s.scale(5, 0), s.scale(6, 0), s.len()), (100, FULL, 1));
        assert!(!s.merges((5, 0), (6, 0)) && s.merges((6, 0), (7, 0)));
        s.set(5, 0, FULL);
        assert!(s.is_empty(), "back to full removes the entry");
    }
}
