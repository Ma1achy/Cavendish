//! K2 (`docs/slices/S25.md` §3, TASK-S24-03): `town` read a long way from the origin gives what it
//! gives at the origin. Pass criteria, written before the first run:
//!
//! 1. `town` (pitch 0.5 m, a dyadic pitch; its geometry otherwise unchanged) shifted by `2²⁴` m
//!    east and `2²³` m south, which is dyadic and exact on every number of it: every tower's
//!    channels, ledger, local audit, node count, halvings and cut are the **same bits** as at the
//!    origin.
//! 2. Shifted by `1e7` m east and `−7e6` m north (not dyadic: positions round at `2⁻²⁹ m`): every
//!    tower's phases (both interferometers, the gradiometer) are within `1e-12` of that tower's
//!    largest phase of the read at the origin.
//!    Why 1e-12 is expected, not lucky: the inputs round at 2⁻²⁹ m (1.9 nm) at 10⁷ m, but the
//!    read forms every offset from the *rounded* positions of both ends, and the town's numbers
//!    are integers and halves, so the shifted positions round alike and their differences are
//!    exact; the hills take `x − frame` of the same rounded numbers.
//! 3. Controls. 3a documents the test's own premise (it guards no code): the same town on a pitch that is not
//!    dyadic (0.3 m, whose chunk origins `k · 9.6` round) shifted by `2²⁴` m is *not* the same bits
//!    as at the origin (criterion 1 needs the dyadic pitch). 3b guards code: a shift that moves the pieces and not the world's
//!    `hills_frame` (so the hills are counted from the world's axes, S5's way) changes the phases by
//!    more than `1e-12` of the largest.

use cav_sim::read::Readers;
use cav_sim::world::{
    WorldRead, read_world_in,
    store::{MAX_WORLD_STORE_BYTES, WorldStore},
};
use cav_sim::{SceneSpec, dev};

/// `town` at a dyadic pitch, so that every chunk origin and cell centre is exact in `f64`.
fn town() -> SceneSpec {
    let mut spec = dev::town();
    spec.world.as_mut().unwrap().pitch = 0.5;
    spec
}

fn read(spec: &SceneSpec) -> WorldRead {
    let readers = Readers::new(spec);
    let readouts = vec![0.0; spec.array.towers.len()];
    let store = WorldStore::new(MAX_WORLD_STORE_BYTES);
    read_world_in(&store, spec, &readers, &readouts, &|| false).unwrap().unwrap()
}

/// Every number of the read, by bits, and its cuts.
fn bits(read: &WorldRead) -> Vec<u64> {
    let mut out = Vec::new();
    for t in &read.towers {
        let a = t.audited;
        out.extend([a.reading.lower, a.reading.upper, a.estimate.unwrap_or(-1.0), t.gradiometer]);
        out.extend(t.ledger);
        out.push(t.local.audit);
        out.extend([a.nodes as f64, f64::from(a.halvings), f64::from(u8::from(a.settled))]);
    }
    out.into_iter().map(f64::to_bits).collect()
}

/// The worst, over towers and phases, of `|a − b|` over that tower's largest phase of `a`.
fn worst_relative(a: &WorldRead, b: &WorldRead) -> f64 {
    let mut worst: f64 = 0.0;
    for (x, y) in a.towers.iter().zip(&b.towers) {
        let phases =
            |t: &cav_sim::world::TowerRead| [t.audited.reading.lower, t.audited.reading.upper, t.gradiometer];
        let (p, q) = (phases(x), phases(y));
        let scale = p.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(scale > 0.0, "town's read is zero: nothing to compare");
        for k in 0..3 {
            worst = worst.max((p[k] - q[k]).abs() / scale);
        }
    }
    worst
}

#[test]
fn town_is_the_same_far_from_the_origin() {
    let near_spec = town();
    let near = read(&near_spec);
    assert!(!near.towers.is_empty());

    // 1. Dyadic: the same bits.
    let dyadic = [16_777_216.0, -8_388_608.0, 0.0];
    let far = read(&near_spec.shifted(dyadic).unwrap());
    assert_eq!(bits(&far), bits(&near), "2^24 m away: every channel and the ledger the same bits");
    assert_eq!(
        far.towers.iter().map(|t| t.cut.clone()).collect::<Vec<_>>(),
        near.towers.iter().map(|t| t.cut.clone()).collect::<Vec<_>>(),
        "the same cut"
    );

    // 2. Not dyadic, 1e7 m: within 1e-12 of the phase.
    let planet = read(&near_spec.shifted([1.0e7, -7.0e6, 0.0]).unwrap());
    let over = worst_relative(&near, &planet);
    assert!(over <= 1e-12, "1e7 m away: worst phase difference {over:e} of the largest phase");

    // 3a. Control: a pitch that is not dyadic is not the same bits (the property needs it).
    let mut ragged_spec = town();
    ragged_spec.world.as_mut().unwrap().pitch = 0.3;
    let ragged_near = read(&ragged_spec);
    let ragged = read(&ragged_spec.shifted(dyadic).unwrap());
    assert_ne!(bits(&ragged), bits(&ragged_near), "control: a pitch that is not dyadic changes some bit");
    // 3b. Control: hills counted from the world's axes (the `hills_frame` left behind) are other hills.
    let mut left_behind = near_spec.shifted(dyadic).unwrap();
    left_behind.world.as_mut().unwrap().hills_frame = near_spec.world.as_ref().unwrap().hills_frame;
    let wrong = read(&left_behind);
    let off = worst_relative(&near, &wrong);
    assert!(off > 1e-12, "control: hills from the world's axes differ from the origin's, by {off:e}");
}
