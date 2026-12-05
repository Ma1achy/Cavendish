//! Measured vehicles held out of every fit: the independent oracle of V1 (`docs/research/vehicles.md`
//! §2.6 and §7). Nothing here is a target of [`super::fit`]; the tests compare the layout's numbers
//! with these.
//!
//! Both are from the NCAC (George Mason CCSA) validation decks, which report the **measured**
//! mass, centre and inertia of the real vehicle the finite-element model was validated against.
//! The decks are facts to cite, not files to redistribute (no licence stated).

/// A measured vehicle: what the test rig reported.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measured {
    /// Which vehicle.
    pub name: &'static str,
    /// Test mass, kg.
    pub mass: f64,
    /// Front axle fraction, `None` where the position was not read.
    pub front_fraction: Option<f64>,
    /// Centre height, m.
    pub cg_height: f64,
    /// Pitch inertia `Iyy`, kg m².
    pub pitch: f64,
    /// Yaw inertia `Izz`, kg m².
    pub yaw: f64,
    /// Roll inertia `Ixx`, kg m².
    pub roll: f64,
    /// Whether the numbers were read on the primary page. `false`: a search summary only, and
    /// nothing may be held to them beyond their own consistency.
    pub verified: bool,
    /// Where the numbers come from and how far they were checked.
    pub source: &'static str,
}

/// The NCAC 2010 Toyota Yaris (read from the detailed validation deck): 1078 kg, centre 1.022 m
/// behind the front axle of a 2.54 m wheelbase (front fraction 0.597), 0.558 m high; pitch,
/// yaw and roll 1498, 1647 and 388 kg m².
pub const YARIS: Measured = Measured {
    name: "Toyota Yaris 2010 (NCAC test)",
    mass: 1078.0,
    front_fraction: Some(0.597),
    cg_height: 0.558,
    pitch: 1498.0,
    yaw: 1647.0,
    roll: 388.0,
    verified: true,
    source: "NCAC / GMU CCSA 2010-toyota-yaris-detailed-validation-v2.pdf (read by the research agent, note §2.1)",
};

/// The NCAC 2007 Chevrolet Silverado 1500 2WD crew cab, with a 4.8 L V8: **only a search summary
/// of the validation deck was seen** (secondary), which printed two columns for each number
/// without saying which is the physical truck and which the model. So `cg_height`, `pitch`,
/// `yaw` and `roll` below are the **mean of the two columns**, `spread` gives their half-width as
/// a relative figure, and the mass is 2337 kg (the truck with a full tank; the model, with the
/// fuel removed, is 2270 kg). **No front axle fraction, wheelbase or outline was read**, so no
/// layout is held to it yet: the test checks the numbers' own consistency only, and the layout
/// waits for the deck to be read (a question in `plan/PROGRESS.md`).
pub const SILVERADO: Measured = Measured {
    name: "Chevrolet Silverado 1500 2007 (NCAC test)",
    mass: 2337.0,
    front_fraction: None,
    cg_height: 0.5 * (0.7101 + 0.7303),
    pitch: 0.5 * (6155.0 + 6059.0),
    yaw: 0.5 * (6453.0 + 6537.0),
    roll: 0.5 * (1051.0 + 1049.0),
    verified: false,
    source: "NCAC / GMU CCSA 2007-chevy-silverado-detailed-validation-v3.pdf (search summary only, secondary): columns 6155 / 6059, 6453 / 6537, 1051 / 1049 kg m², CG height 710.1 / 730.3 mm, order unverified",
};

/// The two columns' pairs of the Silverado, for the consistency test: `(first, second)`.
pub const SILVERADO_COLUMNS: SilveradoColumns = SilveradoColumns {
    pitch: (6155.0, 6059.0),
    yaw: (6453.0, 6537.0),
    roll: (1051.0, 1049.0),
    cg_height: (0.7101, 0.7303),
};

/// The raw pairs behind [`SILVERADO`].
#[derive(Clone, Copy, Debug)]
pub struct SilveradoColumns {
    /// Pitch, kg m².
    pub pitch: (f64, f64),
    /// Yaw, kg m².
    pub yaw: (f64, f64),
    /// Roll, kg m².
    pub roll: (f64, f64),
    /// Centre height, m.
    pub cg_height: (f64, f64),
}
