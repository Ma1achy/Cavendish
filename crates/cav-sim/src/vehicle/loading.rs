//! Loading and spread: who sits in a vehicle, what it carries and how much fuel it has, drawn per
//! member with keyed noise (TASK-S6-27; `docs/research/vehicles.md` §2.4, §2.5, §5 and §7, tasks
//! L1 and L2).
//!
//! ## What this is for
//! The research (§5, row 8): one more 75 kg adult in a car is 70 mrad at 5 m, and the adult-mass
//! uncertainty alone (68 against 75 kg) is 6.5 mrad, far over one shot's noise (250 µrad). So a
//! population's cars must not all weigh the same: occupants, luggage, payload and fuel are drawn
//! **per member**. This module is the closed, testable part of that:
//!
//! * [`Spread`]: a distribution whose mean and standard deviation are exact (a fixed number, a
//!   uniform, a triangular, or a four-uniform bell), drawn from a [`Key`] with `+ − × √` only, so the
//!   same bits on every platform;
//! * [`LoadingModel::of_spec`]: for a class's [`VehicleSpec`], the parts the loading replaces
//!   (the driver, the fuel, the payload) and the parts it leaves alone, the seats (hip joints), the
//!   tank and the payload box, and the spreads of the class (every number marked read or assumed in
//!   [`LoadingModel::of_spec`]);
//! * [`LoadingModel::draw`]: one member's [`Loading`] from `(seed, member)`;
//! * [`LoadingModel::build`]: the member's layout, a [`VehicleSpec`] whose occupants are laid out
//!   from de Leva's segment fractions ([`classes::occupant`]), whose fuel fills its tank from the
//!   floor up, and whose payload has the drawn mass and the drawn centre height.
//!
//! ## What is fixed and what is drawn
//! Every part the loading does not name is kept as it is, in its place in the list, so a member's
//! mass is **the fixed parts' mass plus what it carries**, and each carried part's mass is the
//! drawn number (an occupant's six segments sum to the drawn mass to rounding, 1e-14 relative, not
//! to the bit: de Leva's fractions are rounded to four places and add to one). The member's total
//! is the parts' sum in list order, the one sum [`mass_properties`](super::mass_properties) forms.
//!
//! ## Keyed, so a member does not depend on the others
//! Every number is `cav_core::cadence::unit(seed, STREAM_VEHICLE_LOADING, member, slot)`: member `k`
//! is the same whatever the number of members, the order they are drawn in or the thread count, and
//! adding a seat to a class does not change what the other seats draw (each seat has its own slots).
//!
//! ## What is not here
//! No scene wiring: populations (TASK-S6-01) do not exist yet, so [`LoadingModel::member`] is what a
//! population's template will call. A bus carries at most 50 passengers (10 rows of five), not the
//! 96 of a double-decker. The articulated lorry's tanks are inside its 2,000 kg frame part, so its
//! fuel is fixed. A tanker's slosh is [`super::slosh`].
//!
//! ## Frames and units
//! The vehicle frame of [`super`]: x forward, y left, z up, metres, kilograms.

use super::classes;
use super::{Group, LayoutError, Part, VehicleClass, VehicleSpec, try_mass_properties};
use cav_core::cadence;

/// The stream of [`cadence::keyed`] numbers a vehicle's loading is drawn from (the ASCII of "VEH",
/// then a stream number). None of `cadence`'s own streams (1, 2 and 16 to 19 plus a term in the bits
/// from 8 up) is this one; a test holds the two apart.
pub const STREAM_VEHICLE_LOADING: u64 = 0x5645_4800;

/// The most one person weighs in a loading, kilograms (a corrupt file's 1e300 is refused).
const MAX_PERSON_KG: f64 = 300.0;

/// The most one person's luggage weighs, kilograms.
const MAX_LUGGAGE_KG: f64 = 100.0;

/// The tallest a lorry may be, metres (Directive 96/53/EC, read).
const MAX_HEIGHT: f64 = 4.0;

/// What an occupied part of the key is for: the high bits of a slot.
mod kind {
    pub const OCCUPIED: u64 = 1;
    pub const MASS: u64 = 2;
    pub const LUGGAGE: u64 = 3;
    pub const CROWD: u64 = 4;
    pub const EMPTY: u64 = 5;
    pub const PAYLOAD: u64 = 6;
    pub const HEIGHT: u64 = 7;
    pub const FUEL: u64 = 8;
}

/// The key of one member's numbers: the seed and the member's index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    /// The population's seed.
    pub seed: u64,
    /// The member's index in the population.
    pub member: u64,
}

impl Key {
    /// The `j`-th (below 16) uniform number in `[0, 1)` of `slot`: what `kind` of number and which
    /// seat or part, packed by [`slot`].
    fn unit(self, slot: u64, j: u64) -> f64 {
        debug_assert!(j < 16);
        cadence::unit(self.seed, STREAM_VEHICLE_LOADING, self.member, (slot << 4) | j)
    }
}

/// The slot of the `index`-th thing of a `kind` (below 2¹² of each).
const fn slot(kind: u64, index: usize) -> u64 {
    (kind << 12) | index as u64
}

/// A distribution with an exact mean and standard deviation: what a quantity of a class is drawn
/// from. Four kinds, each from at most four uniform numbers and `+ − × √` (so the same bits on
/// every platform); none is a clipped normal, whose mean and deviation are not what they are
/// stated to be.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spread {
    /// Always this value.
    Fixed(f64),
    /// Uniform on `[lo, hi]`.
    Uniform {
        /// The least value.
        lo: f64,
        /// The greatest value.
        hi: f64,
    },
    /// Triangular on `[lo, hi]` peaking at `mode`.
    Triangular {
        /// The least value.
        lo: f64,
        /// The most likely value.
        mode: f64,
        /// The greatest value.
        hi: f64,
    },
    /// A bell: the sum of four uniforms, scaled to this mean and standard deviation. Its support is
    /// the mean ± 2√3 standard deviations (3.46σ), so a mass cannot come out negative; its excess
    /// kurtosis is −0.3.
    Bell {
        /// The mean.
        mean: f64,
        /// The standard deviation.
        sd: f64,
    },
}

impl Spread {
    /// One draw from the numbers of `slot` of `key`.
    #[must_use]
    pub fn draw(&self, key: Key, slot: u64) -> f64 {
        match *self {
            Self::Fixed(v) => v,
            Self::Uniform { lo, hi } => lo + (hi - lo) * key.unit(slot, 0),
            Self::Triangular { lo, mode, hi } => {
                let u = key.unit(slot, 0);
                let cut = (mode - lo) / (hi - lo);
                if u < cut {
                    lo + (u * (hi - lo) * (mode - lo)).sqrt()
                } else {
                    hi - ((1.0 - u) * (hi - lo) * (hi - mode)).sqrt()
                }
            }
            Self::Bell { mean, sd } => {
                let sum = key.unit(slot, 0) + key.unit(slot, 1) + key.unit(slot, 2) + key.unit(slot, 3);
                mean + sd * 3.0_f64.sqrt() * (sum - 2.0)
            }
        }
    }

    /// The exact mean.
    #[must_use]
    pub fn mean(&self) -> f64 {
        match *self {
            Self::Fixed(v) => v,
            Self::Uniform { lo, hi } => 0.5 * (lo + hi),
            Self::Triangular { lo, mode, hi } => (lo + mode + hi) / 3.0,
            Self::Bell { mean, .. } => mean,
        }
    }

    /// The exact variance.
    #[must_use]
    pub fn variance(&self) -> f64 {
        match *self {
            Self::Fixed(_) => 0.0,
            Self::Uniform { lo, hi } => (hi - lo) * (hi - lo) / 12.0,
            Self::Triangular { lo, mode, hi } => {
                (lo * lo + mode * mode + hi * hi - lo * mode - lo * hi - mode * hi) / 18.0
            }
            Self::Bell { sd, .. } => sd * sd,
        }
    }

    /// The exact standard deviation.
    #[must_use]
    pub fn sd(&self) -> f64 {
        self.variance().sqrt()
    }

    /// The kurtosis (fourth central moment over the variance squared; 3 for a normal), which sets
    /// how well a sample's standard deviation is known.
    #[must_use]
    pub fn kurtosis(&self) -> f64 {
        match *self {
            Self::Fixed(_) => 3.0,
            Self::Uniform { .. } => 1.8,
            Self::Triangular { .. } => 2.4,
            Self::Bell { .. } => 2.7,
        }
    }

    /// The least and the greatest value a draw can take.
    #[must_use]
    pub fn support(&self) -> (f64, f64) {
        match *self {
            Self::Fixed(v) => (v, v),
            Self::Uniform { lo, hi } | Self::Triangular { lo, hi, .. } => (lo, hi),
            Self::Bell { mean, sd } => (mean - 2.0 * 3.0_f64.sqrt() * sd, mean + 2.0 * 3.0_f64.sqrt() * sd),
        }
    }
}

/// A refused loading, in words.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadingError(pub String);

impl std::fmt::Display for LoadingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LoadingError {}

impl From<LayoutError> for LoadingError {
    fn from(e: LayoutError) -> Self {
        Self(e.0)
    }
}

/// A seat: where an occupant's hip joint is and how likely it is to be taken.
#[derive(Clone, Debug, PartialEq)]
pub struct Seat {
    /// What an occupant of it is called ("driver", "passenger 2").
    pub name: String,
    /// The hip joint, metres, vehicle frame.
    pub hip: [f64; 3],
    /// The probability the seat is taken (the driver's seat: [`LoadingModel::p_driver`]; the bus's
    /// passenger seats take [`LoadingModel::crowd`] instead).
    pub p: f64,
}

/// The luggage of a class: a part at the back of the car, in kilograms per occupant.
#[derive(Clone, Debug, PartialEq)]
pub struct LuggageModel {
    /// Each occupant's luggage, kilograms.
    pub per_person: Spread,
    /// The luggage part's centre, metres.
    pub centre: [f64; 3],
    /// Its full size, metres.
    pub size: [f64; 3],
}

/// The payload of a class: a box on the load floor.
#[derive(Clone, Debug, PartialEq)]
pub struct PayloadModel {
    /// The most it carries, kilograms.
    pub capacity: f64,
    /// The probability it runs empty.
    pub p_empty: f64,
    /// When laden, the share of the capacity it carries.
    pub fraction: Spread,
    /// The height of its centre of mass over the road, metres: the load is a box standing on
    /// `floor` whose centre is this high, so a lighter-and-taller load has a higher centre.
    pub centre_height: Spread,
    /// The load floor's height over the road, metres.
    pub floor: f64,
    /// The box's centre in x and y, metres.
    pub centre_xy: [f64; 2],
    /// The box's footprint along x and y, metres.
    pub footprint: [f64; 2],
}

/// The fuel tank of a class: a box the fuel fills from the floor up.
#[derive(Clone, Debug, PartialEq)]
pub struct FuelModel {
    /// The fuel's mass when the tank is full, kilograms.
    pub capacity: f64,
    /// The tank's centre, metres.
    pub tank_centre: [f64; 3],
    /// The tank's full size, metres.
    pub tank_size: [f64; 3],
    /// A tank shell that stays when the fuel is drawn, kilograms (0 if the layout has none in this
    /// part).
    pub shell: f64,
    /// The share of the tank that is full.
    pub fraction: Spread,
}

/// What one member carries: the numbers drawn, with no geometry (that is the model's).
#[derive(Clone, Debug, PartialEq)]
pub struct Loading {
    /// The occupants, in seat order.
    pub occupants: Vec<Occupant>,
    /// The payload, if it carries any.
    pub payload: Option<PayloadLoad>,
    /// The share of the tank that is full, if the class has one.
    pub fuel: Option<f64>,
}

/// One occupant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Occupant {
    /// The seat, an index into [`LoadingModel::seats`].
    pub seat: usize,
    /// The occupant's mass, kilograms.
    pub mass: f64,
    /// The occupant's luggage, kilograms.
    pub luggage: f64,
}

/// A payload as drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PayloadLoad {
    /// Kilograms.
    pub mass: f64,
    /// The centre of mass's height over the road, metres.
    pub centre_height: f64,
}

/// A class's loading: the parts it keeps, the seats and the spreads. See [`Self::of_spec`].
#[derive(Clone, Debug, PartialEq)]
pub struct LoadingModel {
    /// The class.
    pub class: VehicleClass,
    fixed: Vec<Part>,
    /// The seats; seat 0 is the driver's (the rider's).
    pub seats: Vec<Seat>,
    /// The probability the driver's seat is taken: 1 for every class of the table, but 0 is
    /// allowed (a parked, empty vehicle).
    pub p_driver: f64,
    /// The driver's mass (and the rider's), kilograms.
    pub driver_mass: Spread,
    /// A passenger's mass, kilograms.
    pub passenger_mass: Spread,
    /// A class whose passengers come in crowds (the bus): the share of the passenger seats taken,
    /// drawn once for the member, in place of each seat's own probability.
    pub crowd: Option<Spread>,
    /// Luggage, if the class carries any.
    pub luggage: Option<LuggageModel>,
    /// A payload, if the class has one.
    pub payload: Option<PayloadModel>,
    /// A fuel tank whose level varies, if the class has one.
    pub fuel: Option<FuelModel>,
    nominal: Loading,
}

/// What a wrong spec is refused for.
fn missing(spec: &VehicleSpec, name: &str) -> LoadingError {
    LoadingError(format!("the {:?} spec has no part named `{name}` to load", spec.class))
}

/// The first part named `name` or none, taken out of `parts` with the order of the rest kept.
fn take_named(parts: &mut Vec<Part>, name: &str) -> Option<Part> {
    let at = parts.iter().position(|p| p.name == name)?;
    Some(parts.remove(at))
}

impl LoadingModel {
    /// The loading of `spec`'s class. What is **read**: the 75 kg driver (EU Regulation 1230/2012)
    /// and the 68 kg passenger and the 7 kg of luggage (ISO 2416, the Directive 97/27's 68 kg:
    /// `docs/research/vehicles.md` §2.4), UMTRI's 80 in (2.03 m) payload centre with the 70 to
    /// 105 in range it studied as the triangular's span (§2.3), the Transit's 1,364 kg payload
    /// (secondary) and the lorries' tank (430 L, read). **Assumed**, every one: the mass spread
    /// (a standard deviation of 13 kg; the Health Survey for England's means are 86.2 and 73.0 kg,
    /// so the means here are the standards', not the population's), the seats' probabilities (a
    /// car's mean occupancy 1.5, memory of the National Travel Survey, unverified), luggage's 0 to
    /// 14 kg, the bus's load factor 5 % to 80 %, the share of lorries that run empty (25 %), the
    /// payload fractions and the fuel gauge's uniform 10 % to 100 %. (A tank's capacity is read
    /// off the spec's own fuel part, so no fuel density is used here.)
    ///
    /// The parts it replaces are found by name: the driver or rider (`driver …`, `rider …`), the
    /// fuel part, the `payload`. The rest is kept as it is. The nominal loading
    /// ([`Self::nominal`]) is what was replaced, so building it gives back the spec.
    ///
    /// # Errors
    /// A [`LoadingError`] if the spec has no driver, or no part where the class has fuel or a
    /// payload (a spec cannot be loaded that has been renamed).
    pub fn of_spec(spec: &VehicleSpec) -> Result<Self, LoadingError> {
        use VehicleClass as C;
        let two_wheeler = matches!(spec.class, C::Motorbike | C::Bicycle);
        let label = if two_wheeler { "rider" } else { "driver" };
        let mut fixed = spec.parts.clone();
        // The driver: de Leva segments ("driver head"…) or one block ("driver").
        let mut taken = Vec::new();
        let mut keep = Vec::with_capacity(fixed.len());
        for p in fixed {
            if p.name == label || p.name.starts_with(&format!("{label} ")) {
                taken.push(p);
            } else {
                keep.push(p);
            }
        }
        fixed = keep;
        if taken.is_empty() {
            return Err(missing(spec, label));
        }
        let driver_kg: f64 = taken.iter().map(|p| p.mass).sum();
        let reference = classes::occupant(1.0, [0.0; 3], "x");
        let reference_com = super::mass_properties(&reference).centre;
        let hip = match taken.iter().find(|p| p.name.ends_with(" trunk")) {
            Some(trunk) => {
                let c = trunk.centre();
                [c[0], c[1], c[2] - 0.25]
            }
            // One block: put the de Leva occupant's centre of mass where the block's was.
            None => {
                let c = taken[0].centre();
                [c[0] - reference_com[0], c[1] - reference_com[1], c[2] - reference_com[2]]
            }
        };
        let wb = spec.wheelbase;
        let mut seats = vec![Seat { name: label.to_string(), hip, p: 1.0 }];
        let mut crowd = None;
        let mut luggage = None;
        let seat_at = |n: usize, h: [f64; 3], p: f64| Seat { name: format!("passenger {n}"), hip: h, p };
        match spec.class {
            C::Hatchback | C::Saloon | C::Suv | C::ElectricHatchback | C::Supermini => {
                seats.push(seat_at(1, [hip[0], hip[1] + 0.70, hip[2]], 0.20));
                for (n, dy) in [0.0, 0.35, 0.70].into_iter().enumerate() {
                    seats.push(seat_at(n + 2, [hip[0] - 0.85, hip[1] + dy, hip[2]], 0.10));
                }
                luggage = Some(LuggageModel {
                    per_person: Spread::Uniform { lo: 0.0, hi: 14.0 },
                    centre: [-wb - 0.05, 0.0, 0.60],
                    size: [0.70, 1.00, 0.35],
                });
            }
            C::Van => {
                seats.push(seat_at(1, [hip[0], hip[1] + 0.70, hip[2]], 0.30));
                seats.push(seat_at(2, [hip[0], hip[1] + 0.35, hip[2]], 0.10));
            }
            C::Bus => {
                crowd = Some(Spread::Uniform { lo: 0.05, hi: 0.80 });
                // Ten rows of five along the saloon; hip 0.80 m over the road (assumed).
                let mut n = 1;
                for row in 0..10 {
                    for y in [-0.95, -0.50, 0.0, 0.50, 0.95] {
                        seats.push(seat_at(n, [-1.3 - 0.8 * f64::from(row), y, 0.80], 0.0));
                        n += 1;
                    }
                }
            }
            C::Motorbike => {
                seats.push(Seat {
                    name: "pillion".to_string(),
                    hip: [hip[0] - 0.45, hip[1], hip[2] + 0.02],
                    p: 0.10,
                });
            }
            C::RigidLorry | C::ArticulatedLorry | C::Bicycle => {}
        }
        // Fuel: the part's name, how full the layout has it, and the shell that is not fuel.
        let fuel_spec: Option<(&str, f64, f64)> = match spec.class {
            C::Hatchback | C::Saloon | C::Suv | C::Supermini => Some(("fuel", 0.9, 0.0)),
            C::Van => Some(("fuel (full)", 1.0, 0.0)),
            C::Motorbike => Some(("fuel (full, 14 L)", 1.0, 0.0)),
            C::RigidLorry => Some(("fuel tank, 20 % full (saddle)", 0.2, 55.0)),
            C::ElectricHatchback | C::Bus | C::ArticulatedLorry | C::Bicycle => None,
        };
        let mut fuel = None;
        let mut nominal_fuel = None;
        if let Some((name, fill, shell)) = fuel_spec {
            let part = take_named(&mut fixed, name).ok_or_else(|| missing(spec, name))?;
            let (c, s) = box_of(&part)?;
            if shell > 0.0 {
                // The tank's shell stays; it is a fixed part with the tank's box.
                let mut shell_part = part.clone();
                shell_part.name = "fuel tank shell".to_string();
                shell_part.mass = shell;
                fixed.push(shell_part);
            }
            fuel = Some(FuelModel {
                capacity: (part.mass - shell) / fill,
                tank_centre: c,
                tank_size: s,
                shell,
                fraction: Spread::Uniform { lo: 0.10, hi: 1.0 },
            });
            nominal_fuel = Some(fill);
        }
        // Payload.
        let mut payload = None;
        let mut nominal_payload = None;
        match spec.class {
            C::RigidLorry | C::ArticulatedLorry => {
                let part = take_named(&mut fixed, "payload").ok_or_else(|| missing(spec, "payload"))?;
                let (c, s) = box_of(&part)?;
                // UMTRI's nominal 80 in (2.03 m) for the articulated; the rigid's own base height.
                let nominal = if spec.class == C::ArticulatedLorry { 2.03 } else { c[2] };
                let floor = c[2] - s[2] / 2.0;
                // UMTRI's 105 in (2.67 m) practical maximum would stack a box 4.07 m high on this
                // floor, over the Directive's 4 m: the span stops where the box top reaches 4 m (a rigid lorry's: its box body's top, 3.6 m).
                // A rigid lorry's load is inside its box body: the ceiling is the body's top.
                let ceiling = fixed
                    .iter()
                    .find(|q| q.name == "box body")
                    .map_or(MAX_HEIGHT, |q| q.bounds().1[2].min(MAX_HEIGHT));
                let top = (nominal + 0.64).min((ceiling + floor) / 2.0);
                payload = Some(PayloadModel {
                    capacity: part.mass,
                    p_empty: 0.25,
                    fraction: Spread::Uniform { lo: 0.20, hi: 1.0 },
                    centre_height: Spread::Triangular { lo: nominal - 0.25, mode: nominal, hi: top },
                    floor,
                    centre_xy: [c[0], c[1]],
                    footprint: [s[0], s[1]],
                });
                nominal_payload = Some(PayloadLoad { mass: part.mass, centre_height: c[2] });
            }
            C::Van => {
                // The Transit's load box: the shell's footprint over the floor rails (assumed).
                let wbv = spec.wheelbase;
                payload = Some(PayloadModel {
                    capacity: 1364.0,
                    p_empty: 0.30,
                    fraction: Spread::Uniform { lo: 0.05, hi: 0.80 },
                    centre_height: Spread::Triangular { lo: 0.80, mode: 1.05, hi: 1.50 },
                    floor: 0.65,
                    centre_xy: [-wbv / 2.0 - 0.45, 0.0],
                    footprint: [3.0, 1.75],
                });
            }
            _ => {}
        }
        let mut model = Self {
            class: spec.class,
            fixed,
            seats,
            p_driver: 1.0,
            driver_mass: Spread::Bell { mean: if spec.class == C::Bicycle { 72.0 } else { 75.0 }, sd: 13.0 },
            passenger_mass: Spread::Bell { mean: 68.0, sd: 13.0 },
            crowd,
            luggage,
            payload,
            fuel,
            nominal: Loading { occupants: Vec::new(), payload: nominal_payload, fuel: nominal_fuel },
        };
        model.nominal.occupants.push(Occupant { seat: 0, mass: driver_kg, luggage: 0.0 });
        Ok(model)
    }

    /// The loading the spec stands for: its own driver, fuel level and payload, no passenger and no
    /// luggage. [`Self::build`] of it is the spec (the mass to 1e-12 relative; the cars' centre and
    /// inertia exactly, a lorry's driver block becoming a de Leva occupant at the block's centre
    /// of mass).
    #[must_use]
    pub fn nominal(&self) -> &Loading {
        &self.nominal
    }

    /// The mass of the parts the loading leaves alone, kilograms: what is fixed in every member.
    #[must_use]
    pub fn fixed_mass(&self) -> f64 {
        self.fixed.iter().map(|p| p.mass).sum()
    }

    /// The mass `loading` adds to the fixed parts, kilograms: occupants, luggage, fuel, payload.
    #[must_use]
    pub fn carried_mass(&self, loading: &Loading) -> f64 {
        let people: f64 = loading.occupants.iter().map(|o| o.mass + o.luggage).sum();
        let fuel = match (&self.fuel, loading.fuel) {
            (Some(f), Some(share)) => f.capacity * share,
            _ => 0.0,
        };
        let payload = loading.payload.map_or(0.0, |p| p.mass);
        people + fuel + payload
    }

    /// Member `member` of the population with `seed`: who sits where, how heavy they are, what is
    /// in the boot, what the lorry carries and how full the tank is. The same numbers whatever the
    /// other members, their order or the thread count.
    #[must_use]
    pub fn draw(&self, seed: u64, member: u64) -> Loading {
        let key = Key { seed, member };
        let crowd = self.crowd.map(|c| c.draw(key, slot(kind::CROWD, 0)));
        let mut occupants = Vec::new();
        for (i, seat) in self.seats.iter().enumerate() {
            let (p, mass) = if i == 0 {
                (self.p_driver, &self.driver_mass)
            } else {
                (crowd.unwrap_or(seat.p), &self.passenger_mass)
            };
            if key.unit(slot(kind::OCCUPIED, i), 0) >= p {
                continue;
            }
            let luggage =
                self.luggage.as_ref().map_or(0.0, |l| l.per_person.draw(key, slot(kind::LUGGAGE, i)));
            occupants.push(Occupant { seat: i, mass: mass.draw(key, slot(kind::MASS, i)), luggage });
        }
        let payload = self.payload.as_ref().and_then(|p| {
            if key.unit(slot(kind::EMPTY, 0), 0) < p.p_empty {
                return None;
            }
            Some(PayloadLoad {
                mass: p.capacity * p.fraction.draw(key, slot(kind::PAYLOAD, 0)),
                centre_height: p.centre_height.draw(key, slot(kind::HEIGHT, 0)),
            })
        });
        let fuel = self.fuel.as_ref().map(|f| f.fraction.draw(key, slot(kind::FUEL, 0)));
        Loading { occupants, payload, fuel }
    }

    /// The layout of a vehicle carrying `loading`: the fixed parts in their places, then the
    /// luggage, the fuel, the payload and the occupants in seat order. Its `mass` is the parts'
    /// sum, its `targets` are none (the published targets are the nominal loading's).
    ///
    /// # Errors
    /// A [`LoadingError`] for a seat that does not exist or is taken twice, a mass or luggage that
    /// is not a finite number at least zero, a fuel share outside `0..=1`, a payload that is
    /// negative or whose centre is not above its floor, or luggage or a payload the class does not
    /// have.
    pub fn build(&self, spec: &VehicleSpec, loading: &Loading) -> Result<VehicleSpec, LoadingError> {
        if spec.class != self.class {
            return Err(LoadingError(format!(
                "this model was made for a {:?}, not for the {:?} spec given",
                self.class, spec.class
            )));
        }
        let mut parts = self.fixed.clone();
        let mut luggage_kg = 0.0;
        let mut last: Option<usize> = None;
        for o in &loading.occupants {
            if o.seat >= self.seats.len() {
                return Err(LoadingError(format!(
                    "seat {} does not exist ({} seats)",
                    o.seat,
                    self.seats.len()
                )));
            }
            if last.is_some_and(|l| o.seat <= l) {
                return Err(LoadingError(format!("seat {} is taken twice or out of order", o.seat)));
            }
            last = Some(o.seat);
            for (what, v, cap) in [("mass", o.mass, MAX_PERSON_KG), ("luggage", o.luggage, MAX_LUGGAGE_KG)] {
                if !(v.is_finite() && (0.0..=cap).contains(&v)) {
                    return Err(LoadingError(format!(
                        "seat {}: {what} {v} kg must be a number of at least zero",
                        o.seat
                    )));
                }
            }
            luggage_kg += o.luggage;
        }
        if luggage_kg > 0.0 {
            let l = self
                .luggage
                .as_ref()
                .ok_or_else(|| LoadingError(format!("a {:?} carries no luggage", self.class)))?;
            parts.push(Part::cuboid("luggage", luggage_kg, l.centre, l.size, Group::Sprung));
        }
        match (&self.fuel, loading.fuel) {
            (Some(f), Some(share)) => {
                if !(share.is_finite() && (0.0..=1.0).contains(&share)) {
                    return Err(LoadingError(format!("a tank cannot be {share} full")));
                }
                if share > 0.0 {
                    let floor = f.tank_centre[2] - f.tank_size[2] / 2.0;
                    let depth = share * f.tank_size[2];
                    parts.push(Part::cuboid(
                        "fuel",
                        f.capacity * share,
                        [f.tank_centre[0], f.tank_centre[1], floor + depth / 2.0],
                        [f.tank_size[0], f.tank_size[1], depth],
                        Group::Sprung,
                    ));
                }
            }
            (None, Some(_)) => {
                return Err(LoadingError(format!("a {:?} has no fuel level to set", self.class)));
            }
            _ => {}
        }
        if let Some(load) = loading.payload {
            let p = self
                .payload
                .as_ref()
                .ok_or_else(|| LoadingError(format!("a {:?} carries no payload", self.class)))?;
            if !(load.mass.is_finite() && load.mass >= 0.0 && load.mass <= p.capacity * (1.0 + 1e-9)) {
                return Err(LoadingError(format!(
                    "a payload of {} kg (capacity {} kg)",
                    load.mass, p.capacity
                )));
            }
            let top = p.centre_height.support().1;
            if !(load.centre_height.is_finite()
                && load.centre_height > p.floor
                && load.centre_height <= top + 1e-9)
            {
                return Err(LoadingError(format!(
                    "the payload's centre at {} m is not between its floor at {} m and its ceiling's {top} m",
                    load.centre_height, p.floor
                )));
            }
            if load.mass > 0.0 {
                parts.push(Part::cuboid(
                    "payload",
                    load.mass,
                    [p.centre_xy[0], p.centre_xy[1], load.centre_height],
                    [p.footprint[0], p.footprint[1], 2.0 * (load.centre_height - p.floor)],
                    Group::Sprung,
                ));
            }
        }
        for o in &loading.occupants {
            let seat = &self.seats[o.seat];
            parts.extend(classes::occupant(o.mass, seat.hip, &seat.name));
        }
        let props = try_mass_properties(&parts)?;
        Ok(VehicleSpec { parts, mass: props.mass, targets: None, ..spec.clone() })
    }

    /// Member `member` of the population with `seed`, built: [`Self::draw`] then [`Self::build`].
    ///
    /// # Errors
    /// As [`Self::build`] (a drawn number is never one it refuses).
    pub fn member(&self, spec: &VehicleSpec, seed: u64, member: u64) -> Result<VehicleSpec, LoadingError> {
        self.build(spec, &self.draw(seed, member))
    }
}

/// A part's centre and full size if it is a cuboid.
fn box_of(part: &Part) -> Result<([f64; 3], [f64; 3]), LoadingError> {
    match part.shape {
        super::PartShape::Cuboid { centre, size } => Ok((centre, size)),
        super::PartShape::Wheel { .. } => {
            Err(LoadingError(format!("part `{}` is a wheel, not a box", part.name)))
        }
    }
}

#[cfg(test)]
mod tests;
