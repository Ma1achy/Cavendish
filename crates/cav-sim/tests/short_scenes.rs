//! TASK-S6-12, row C1 (`docs/slices/S29.md` §3): below a span, nothing moves.
//!
//! Criteria, written before measuring:
//! - for every library scene that is fast to read and has **no periodic motion and no orientation**
//!   (a `Static` or `Pass` body, or no body): the scene file's bytes, every channel's bits, the
//!   readout times, the ledger's estimate, and the bytes of the bundle's `.npy` files are those
//!   of S6's build at `origin/main` e6ee6cf..a61bf93 (`tests/fixtures/c1-s6.txt`, made there by
//!   the ignored test `c1_write_the_fixture`, never regenerated from this code);
//! - a scene **with** a periodic motion or an orientation may move, because every phase is now
//!   reduced in turns and placed by the portable trig (`docs/slices/S29.md` §7): its gradiometer is
//!   within 1e-12 of its peak of S6's, and its schedule (times) is the same to the bit;
//! - controls: one bit of a stored hash is a difference; a gradiometer moved by 1e-9 of the
//!   peak leaves the bound; the fixture does name both kinds, and both are not empty.
//!
//! The S6 journal's replay is `cav-engine`'s `tests/journal.rs` (`an_s6_journal_replays`).

use std::fmt::Write as _;

use cav_sim::bundle::{self, Build};
use cav_sim::read;
use cav_sim::{Orientation, SceneSpec};

/// Scenes fast enough for a quick test (the rest of the library is read by its own tests).
const SCENES: [&str; 16] = [
    "room",
    "void",
    "infinite-floor",
    "point",
    "pass",
    "comb",
    "oscillator-zoo",
    "superposition",
    "mirror-pair",
    "switch-on",
    "flash",
    "time-reversal",
    "staggered",
    "cadence-lab",
    "mixed-array",
    "no-towers",
];

fn periodic(scene: &SceneSpec) -> bool {
    scene.bodies.iter().any(|b| b.motion.frequency(9.81).is_some() || b.orientation.is_some())
        || scene.bodies.iter().any(|b| matches!(b.orientation, Some(Orientation::Fixed { .. })))
}

fn fnv(bytes: &[u8], mut h: u64) -> u64 {
    for b in bytes {
        h = (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// One line: `name kind hash [gradiometer values]`.
fn line(name: &str) -> String {
    let scene = cav_sim::load(name).unwrap();
    let signal = read::signal(&scene).unwrap();
    let mut h = fnv(scene.to_ron().as_bytes(), 0xcbf2_9ce4_8422_2325);
    for v in signal.lower.iter().chain(&signal.upper).chain(&signal.gradiometer).chain(&signal.clock) {
        h = fnv(&v.to_bits().to_le_bytes(), h);
    }
    h = fnv(&signal.estimate.to_bits().to_le_bytes(), h);
    let dir = std::env::temp_dir().join(format!("c1-{name}-{}", std::process::id()));
    let build = Build { version: "c1".into(), revision: "c1".into(), dirty: Some(false) };
    let files = bundle::write(&dir, &scene, &signal, &build, None).unwrap_or_default();
    let mut names: Vec<_> = files.iter().filter(|f| f.extension().is_some_and(|e| e == "npy")).collect();
    names.sort();
    for f in names {
        h = fnv(&std::fs::read(f).unwrap(), h);
    }
    let _ = std::fs::remove_dir_all(&dir);
    let mut out = format!("{name} {} {h:016x}", if periodic(&scene) { "bounded" } else { "bits" });
    if periodic(&scene) {
        for v in &signal.gradiometer {
            let _ = write!(out, " {:e}", v);
        }
    }
    out
}

/// Writes the fixture; run at S6's build, never here: `CAV_C1_FIXTURE=path cargo test -p cav-sim
/// --test short_scenes c1_write_the_fixture -- --ignored`.
#[test]
#[ignore = "made once, at S6's build"]
fn c1_write_the_fixture() {
    let path = std::env::var("CAV_C1_FIXTURE").expect("CAV_C1_FIXTURE names the file");
    let text: Vec<String> = SCENES.iter().map(|n| line(n)).collect();
    std::fs::write(path, text.join("\n") + "\n").unwrap();
}

/// Whether `now` holds to `frozen`: by the bit for a scene of no periodic motion, within 1e-12 of
/// the peak otherwise. The distance as a fraction of the peak (0 for bits), or why not.
fn holds(frozen: &str, now: &str) -> Result<f64, String> {
    let (f, n): (Vec<&str>, Vec<&str>) = (frozen.split(' ').collect(), now.split(' ').collect());
    if f[..2] != n[..2] {
        return Err(format!("{}: kind", f[0]));
    }
    if f[1] == "bits" {
        return if f[2] == n[2] {
            Ok(0.0)
        } else {
            Err(format!("{}: a scene with no periodic motion changed a bit", f[0]))
        };
    }
    let parse = |w: &[&str]| w.iter().map(|v| v.parse::<f64>().unwrap()).collect::<Vec<_>>();
    let (a, b) = (parse(&f[3..]), parse(&n[3..]));
    if a.len() != b.len() {
        return Err(format!("{}: length", f[0]));
    }
    let peak = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let d = a.iter().zip(&b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    let rel = if peak > 0.0 { d / peak } else { d };
    if rel <= 1e-12 { Ok(rel) } else { Err(format!("{}: {rel:e} of the peak", f[0])) }
}

#[test]
fn short_scenes_keep_their_bits() {
    let fixture = include_str!("fixtures/c1-s6.txt");
    let (mut exact, mut bounded, mut worst) = (0, 0, 0.0f64);
    for frozen in fixture.lines().filter(|l| !l.starts_with('#')) {
        let name = frozen.split(' ').next().unwrap();
        let rel = holds(frozen, &line(name)).unwrap_or_else(|why| panic!("{why}"));
        worst = worst.max(rel);
        if frozen.contains(" bits ") { exact += 1 } else { bounded += 1 }
    }
    eprintln!("C1: {exact} scenes to the bit, {bounded} within a bound, worst {worst:e} of the peak");
    assert!(exact >= 6 && bounded >= 3, "the fixture holds both kinds");
    // Controls: a hash with one bit changed, and a gradiometer moved by 1e-9 of its peak, are found.
    let bits = fixture.lines().find(|l| l.contains(" bits ")).unwrap();
    let mut moved: Vec<String> = bits.split(' ').map(str::to_owned).collect();
    moved[2] = format!("{:016x}", u64::from_str_radix(&moved[2], 16).unwrap() ^ 1);
    assert!(holds(bits, &moved.join(" ")).is_err());
    let bounded_line = fixture.lines().find(|l| l.contains(" bounded ")).unwrap();
    let mut words: Vec<String> = bounded_line.split(' ').map(str::to_owned).collect();
    let peak = words[3..].iter().fold(0.0f64, |m, v| m.max(v.parse::<f64>().unwrap().abs()));
    let first: f64 = words[3].parse().unwrap();
    words[3] = format!("{:e}", first + 1e-9 * peak);
    assert!(holds(bounded_line, &words.join(" ")).is_err());
}
