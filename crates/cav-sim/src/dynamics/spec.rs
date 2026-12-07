//! The spec of rigid dynamics: a body's `contact`, a scene's `dynamics` with its tiers, and the
//! friction and restitution numbers (S7, `docs/slices/S7.md` §2 "The spec").
//!
//! Every addition is written with `serde(default, skip_serializing_if = …)` (or sits inside an
//! optional group that is absent), so every scene file made before it loads and saves the same
//! bytes. Units: metres, seconds, kilograms, radians; friction and restitution are dimensionless.
//! Positions and vectors are world-frame (x east, y north, z up).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::spec::{BodySpec, SceneSpec, SpecError, within};

/// Friction used for a surface that names none, dimensionless: μ = 0.5. Recorded in the bundle's
/// numerics block by TASK-S7-12 so that a reader knows what "unset" meant.
pub const DEFAULT_FRICTION: f64 = 0.5;
/// Restitution used for a surface that names none, dimensionless: e = 0 (a dead landing).
pub const DEFAULT_RESTITUTION: f64 = 0.0;
/// The largest friction coefficient, dimensionless (X9).
pub const MAX_FRICTION: f64 = 5.0;
/// The most bodies with `contact` in one scene (X1).
pub const MAX_CONTACT_BODIES: usize = 8_192;
/// The most substeps in a frame (X4).
pub const MAX_SUBSTEPS: u32 = 64;
/// The mass ratio across a contact above which an island is solved exactly, when a scene names
/// none: the brief's starting 100, which TASK-S7-11 replaces by the measured one (§3.2 item 3).
pub const DEFAULT_EXACT_RATIO: f64 = 100.0;
/// The largest `frame_log2`: a frame of 2⁻¹² s (X4).
const FRAME_LOG2_MAX: u32 = 12;
/// The smallest `frame_log2`: a frame of 2⁻² s (X4).
const FRAME_LOG2_MIN: u32 = 2;
/// The strongest gravity the dynamics take, m s⁻² (a test device; the site's own is 0.1 to 100).
const GRAVITY_MAX: f64 = 1.0e3;

/// How a body's collisions are made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Collider {
    /// By its voxels (the default): any shape, found by the dual-tree descent of TASK-S7-02. Its
    /// collision surface lies within half a finest cell of the surface the read weighs.
    #[default]
    Voxel,
    /// By its closed form: a sphere or a cuboid, as the exact solid. It is the oracle the voxel
    /// path is tested against. Refused for any other shape, in words.
    Analytic,
}

/// A body's part in contact: what its `contact` and its motion make of it together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum ContactRole {
    /// `contact` and a `Live` motion: pushed by what it touches, moved by the solver.
    Dynamic,
    /// `contact` and any motion that is not `Live` or `Static`: infinite mass, its pose and
    /// velocity prescribed (a platform, a car). It pushes and is never pushed.
    Kinematic,
    /// `contact` and `Static`: a collider that never moves.
    Static,
}

impl ContactRole {
    /// The word the console and the inspector use.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Dynamic => "dynamic",
            Self::Kinematic => "kinematic",
            Self::Static => "static collider",
        }
    }
}

/// What a body does on touching another (`BodySpec.contact`). A body without it collides with
/// nothing, as before S7.
///
/// With a `Live` motion the body is **dynamic**, with `Static` a **static collider**, with any
/// other motion **kinematic** ([`ContactRole`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContactSpec {
    /// How it collides: by its voxels (the default) or as an exact sphere or cuboid.
    #[serde(default, skip_serializing_if = "is_voxel")]
    pub collider: Collider,
    /// A friction coefficient for every face of this body, dimensionless (0 to 5), in place of
    /// its materials'. Absent (the default) for the materials': a pair's friction is the square
    /// root of the product of the two surfaces' ([`pair_friction`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 5.0), extend("x-unit" = "1"))]
    pub friction: Option<f64>,
    /// A restitution for every face of this body, dimensionless (0, dead, to 1, elastic), in
    /// place of its materials'. Absent for the materials': a pair's is the larger of the two
    /// ([`pair_restitution`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
    pub restitution: Option<f64>,
}

/// The most distinct `contact` values one process keeps ([`ContactRef`]): a scene names a handful.
const MAX_DISTINCT_CONTACTS: usize = 65_536;

/// A body's `contact`, held as a four-byte handle to the (few) distinct values a process has met.
///
/// Why not the value inline or boxed: a scene is copied whole into the undo history, a thousand
/// bodies at a time, so every byte of [`BodySpec`] counts there (`cav-memtest`'s
/// `slow_the_undo_history_is_bounded_by_bytes` holds the total; an inline `Option<ContactSpec>`
/// put it 490 kB over, an `Option<Box<_>>` still 77 kB over). `Option<ContactRef>` is four bytes and
/// sits in the padding the struct already has, so a body that has no `contact` costs nothing more
/// than before S7. A handle is small, `Copy`, and compares and serialises as the [`ContactSpec`] it
/// stands for; the file and the schema see the value, never the handle. The table is process-wide
/// and append-only (values are interned, so equal values share a handle), capped at
/// [`MAX_DISTINCT_CONTACTS`] values, past which a new value is refused in words.
#[derive(Clone, Copy, Debug)]
pub struct ContactRef(std::num::NonZeroU32);

/// The distinct values, in the order met, and the handle of each by its text.
type ContactTable = (Vec<ContactSpec>, std::collections::HashMap<String, u32>);

fn contact_table() -> &'static std::sync::Mutex<ContactTable> {
    static TABLE: std::sync::OnceLock<std::sync::Mutex<ContactTable>> = std::sync::OnceLock::new();
    TABLE.get_or_init(Default::default)
}

impl ContactRef {
    /// A handle for `spec` (the same one for equal values).
    ///
    /// # Errors
    /// More than [`MAX_DISTINCT_CONTACTS`] distinct values, in words.
    pub fn new(spec: ContactSpec) -> Result<Self, String> {
        let mut table = contact_table().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // `Debug` prints a float with the digits that read back as it, so distinct values differ.
        let text = format!("{spec:?}");
        if let Some(&n) = table.1.get(&text) {
            return Ok(Self(std::num::NonZeroU32::new(n).expect("handles start at 1")));
        }
        if table.0.len() >= MAX_DISTINCT_CONTACTS {
            return Err(format!("contact: more than {MAX_DISTINCT_CONTACTS} distinct values in one session"));
        }
        table.0.push(spec);
        let n = u32::try_from(table.0.len()).expect("capped far below u32");
        table.1.insert(text, n);
        Ok(Self(std::num::NonZeroU32::new(n).expect("one or more")))
    }

    /// Changes the value this handle stands for (to the handle of the changed value).
    ///
    /// # Panics
    /// Past [`MAX_DISTINCT_CONTACTS`] distinct values.
    pub fn edit(&mut self, change: impl FnOnce(&mut ContactSpec)) {
        let mut spec = self.get();
        change(&mut spec);
        *self = spec.into();
    }

    /// The value this handle stands for.
    #[must_use]
    pub fn get(self) -> ContactSpec {
        let table = contact_table().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        table.0[self.0.get() as usize - 1]
    }
}

impl From<ContactSpec> for ContactRef {
    /// # Panics
    /// Past [`MAX_DISTINCT_CONTACTS`] distinct values; use [`ContactRef::new`] to be told in words.
    fn from(spec: ContactSpec) -> Self {
        Self::new(spec).unwrap_or_else(|why| panic!("{why}"))
    }
}

impl PartialEq for ContactRef {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 || self.get() == other.get()
    }
}

impl Serialize for ContactRef {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.get().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ContactRef {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::new(ContactSpec::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

impl JsonSchema for ContactRef {
    fn inline_schema() -> bool {
        ContactSpec::inline_schema()
    }

    fn schema_name() -> std::borrow::Cow<'static, str> {
        ContactSpec::schema_name()
    }

    fn schema_id() -> std::borrow::Cow<'static, str> {
        ContactSpec::schema_id()
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        ContactSpec::json_schema(generator)
    }
}

fn is_voxel(collider: &Collider) -> bool {
    *collider == Collider::Voxel
}

impl ContactSpec {
    /// The checks of one `contact`, under the path `at`.
    ///
    /// # Errors
    /// A friction outside 0 to 5 or a restitution outside 0 to 1, in words.
    pub fn validate(&self, at: &str) -> Result<(), SpecError> {
        if let Some(mu) = self.friction {
            within(&format!("{at}.friction"), mu, (0.0, MAX_FRICTION))?;
        }
        if let Some(e) = self.restitution {
            within(&format!("{at}.restitution"), e, (0.0, 1.0))?;
        }
        Ok(())
    }
}

/// Friction of a pair of surfaces, dimensionless: `√(μ_a μ_b)`, a surface naming none having
/// [`DEFAULT_FRICTION`]. Uses `√` and `×` only.
#[must_use]
pub fn pair_friction(a: Option<f64>, b: Option<f64>) -> f64 {
    (a.unwrap_or(DEFAULT_FRICTION) * b.unwrap_or(DEFAULT_FRICTION)).sqrt()
}

/// Restitution of a pair of surfaces, dimensionless: the larger of the two, a surface naming none
/// having [`DEFAULT_RESTITUTION`].
#[must_use]
pub fn pair_restitution(a: Option<f64>, b: Option<f64>) -> f64 {
    a.unwrap_or(DEFAULT_RESTITUTION).max(b.unwrap_or(DEFAULT_RESTITUTION))
}

/// Checks a surface's friction and restitution (a material's or the floor's), under `at`.
///
/// # Errors
/// A friction outside 0 to 5 or a restitution outside 0 to 1, in words.
pub fn validate_surface(at: &str, friction: Option<f64>, restitution: Option<f64>) -> Result<(), SpecError> {
    if let Some(mu) = friction {
        within(&format!("{at}.friction"), mu, (0.0, MAX_FRICTION))?;
    }
    if let Some(e) = restitution {
        within(&format!("{at}.restitution"), e, (0.0, 1.0))?;
    }
    Ok(())
}

/// How finely the dynamics step: a frame, and substeps in it. Frames and substeps are powers of
/// two, so `t = at + n·h` is exact (`docs/research/rigid-bodies.md` §4). Tiers are data: a named
/// tier is a pair of numbers, recorded in every bundle with the ledger line that says how far its
/// read can be from the reference tier's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Tier {
    /// A frame of 2⁻⁸ s with 1 substep (h = 2⁻⁸ s): fast, rough.
    Preview,
    /// A frame of 2⁻⁸ s with 4 substeps (h = 2⁻¹⁰ s): the default.
    #[default]
    Standard,
    /// A frame of 2⁻⁸ s with 16 substeps (h = 2⁻¹² s): the one `standard` is compared with.
    Reference,
    /// Your own: a frame of 2⁻`frame_log2` s with `substeps` substeps.
    Custom {
        /// The frame is 2⁻`frame_log2` seconds: from 2 (a quarter of a second) to 12.
        #[schemars(range(min = 2, max = 12), extend("x-unit" = "1"))]
        frame_log2: u32,
        /// Substeps in a frame: a power of two from 1 to 64.
        #[schemars(range(min = 1, max = 64), extend("x-unit" = "1"))]
        substeps: u32,
    },
}

impl Tier {
    /// The word the console uses.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Preview => "preview",
            Self::Standard => "standard",
            Self::Reference => "reference",
            Self::Custom { .. } => "custom",
        }
    }

    /// The frame is 2⁻ⁿ seconds: this `n`.
    #[must_use]
    pub const fn frame_log2(self) -> u32 {
        match self {
            Self::Custom { frame_log2, .. } => frame_log2,
            _ => 8,
        }
    }

    /// Substeps in a frame.
    #[must_use]
    pub const fn substeps(self) -> u32 {
        match self {
            Self::Preview => 1,
            Self::Standard => 4,
            Self::Reference => 16,
            Self::Custom { substeps, .. } => substeps,
        }
    }

    /// The frame, seconds: exactly 2⁻ⁿ.
    #[must_use]
    pub fn frame(self) -> f64 {
        1.0 / f64::from(1_u32 << self.frame_log2().min(FRAME_LOG2_MAX))
    }

    /// The substep `h`, seconds: the frame over the substeps, exact for powers of two.
    #[must_use]
    pub fn substep(self) -> f64 {
        self.frame() / f64::from(self.substeps().max(1))
    }

    /// The checks of one tier, under the path `at`.
    ///
    /// # Errors
    /// A `frame_log2` outside 2 to 12, or a substep count that is not a power of two from 1 to 64.
    pub fn validate(self, at: &str) -> Result<(), SpecError> {
        if let Self::Custom { frame_log2, substeps } = self {
            if !(FRAME_LOG2_MIN..=FRAME_LOG2_MAX).contains(&frame_log2) {
                return Err(SpecError(format!(
                    "{at}.Custom.frame_log2: {frame_log2} makes a frame of 2^-{frame_log2} s; \
                     from 2^-{FRAME_LOG2_MIN} s to 2^-{FRAME_LOG2_MAX} s (2 to {FRAME_LOG2_MAX})"
                )));
            }
            if !substeps.is_power_of_two() || substeps > MAX_SUBSTEPS {
                return Err(SpecError(format!(
                    "{at}.Custom.substeps: {substeps} is not a power of two from 1 to {MAX_SUBSTEPS}; \
                     frames and substeps are powers of two so that the clock is exact"
                )));
            }
        }
        Ok(())
    }
}

/// When a resting island is put to sleep (Box2D's design: per island). A sleeper's velocities are
/// set to zero and its pose is not written again, so it is bit-constant.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SleepSpec {
    /// A body is at rest below this speed, m s⁻¹ (default 1e-4).
    #[serde(default = "default_sleep_speed")]
    #[schemars(range(max = 1.0), extend("exclusiveMinimum" = 0.0, "x-unit" = "m/s"))]
    pub speed: f64,
    /// … and below this spin times its largest radius, rad s⁻¹ (default 1e-4).
    #[serde(default = "default_sleep_spin")]
    #[schemars(range(max = 1.0), extend("exclusiveMinimum" = 0.0, "x-unit" = "rad/s"))]
    pub spin: f64,
    /// An island sleeps once every body in it has been at rest this long, seconds (default 0.5).
    #[serde(default = "default_sleep_time")]
    #[schemars(range(max = 100.0), extend("exclusiveMinimum" = 0.0, "x-unit" = "s"))]
    pub time: f64,
}

const fn default_sleep_speed() -> f64 {
    1.0e-4
}
const fn default_sleep_spin() -> f64 {
    1.0e-4
}
const fn default_sleep_time() -> f64 {
    0.5
}

impl Default for SleepSpec {
    fn default() -> Self {
        Self { speed: default_sleep_speed(), spin: default_sleep_spin(), time: default_sleep_time() }
    }
}

impl SleepSpec {
    fn validate(&self, at: &str) -> Result<(), SpecError> {
        for (name, value, most) in
            [("speed", self.speed, 1.0), ("spin", self.spin, 1.0), ("time", self.time, 100.0)]
        {
            if !(value.is_finite() && value > 0.0 && value <= most) {
                return Err(SpecError(format!("{at}.{name}: {value} must be above 0 and at most {most}")));
            }
        }
        Ok(())
    }
}

/// How the scene's bodies with `contact` are simulated (`SceneSpec.dynamics`); absent for the
/// defaults. A scene whose bodies have no `contact` runs none of it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DynamicsSpec {
    /// How finely it steps: `Preview`, `Standard` (the default), `Reference` or your own.
    #[serde(default)]
    pub tier: Tier,
    /// The dynamics' gravity, m s⁻², world frame, absent for the site's `g` straight down. A test
    /// device: it tilts the dynamics only (an incline without a tilted floor) and does not move
    /// the instrument's atoms, which still fall along −z.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "m/s²"))]
    pub gravity: Option<[f64; 3]>,
    /// When resting islands sleep; absent for the defaults ([`SleepSpec::default`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sleep: Option<SleepSpec>,
    /// The mass ratio across a contact above which an island is solved exactly, at least 1;
    /// absent for [`DEFAULT_EXACT_RATIO`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1.0, max = 1.0e12), extend("x-unit" = "1"))]
    pub exact_ratio: Option<f64>,
}

impl DynamicsSpec {
    /// The checks of the whole group, under the path `at`.
    ///
    /// # Errors
    /// The first number out of range, or a tier that is not exact, in words.
    pub fn validate(&self, at: &str) -> Result<(), SpecError> {
        self.tier.validate(&format!("{at}.tier"))?;
        if let Some(g) = self.gravity
            && !g.iter().all(|c| c.is_finite() && c.abs() <= GRAVITY_MAX)
        {
            return Err(SpecError(format!(
                "{at}.gravity: {g:?} must be finite, each at most {GRAVITY_MAX} m/s²"
            )));
        }
        if let Some(sleep) = &self.sleep {
            sleep.validate(&format!("{at}.sleep"))?;
        }
        if let Some(ratio) = self.exact_ratio {
            within(&format!("{at}.exact_ratio"), ratio, (1.0, 1.0e12))?;
        }
        Ok(())
    }

    /// The gravity the dynamics use, m s⁻², world frame: the one named, else the site's `g` of
    /// `scene` straight down.
    #[must_use]
    pub fn gravity_in(&self, scene: &SceneSpec) -> [f64; 3] {
        self.gravity.unwrap_or([0.0, 0.0, -scene.array.instrument.gravity])
    }

    /// The sleep thresholds in force: the named, else the defaults.
    #[must_use]
    pub fn sleep_or_default(&self) -> SleepSpec {
        self.sleep.unwrap_or_default()
    }

    /// The exact-solve trigger ratio in force: the named, else [`DEFAULT_EXACT_RATIO`].
    #[must_use]
    pub fn exact_ratio_or_default(&self) -> f64 {
        self.exact_ratio.unwrap_or(DEFAULT_EXACT_RATIO)
    }
}

impl SceneSpec {
    /// The bodies with `contact`, in spec order, each with the part it plays: `(index into
    /// bodies, role)`.
    #[must_use]
    pub fn contact_bodies(&self) -> Vec<(usize, ContactRole)> {
        self.bodies
            .iter()
            .enumerate()
            .filter(|(_, body)| body.contact.is_some())
            .map(|(n, body)| (n, body.contact_role()))
            .collect()
    }

    /// The dynamics' settings: the scene's, or the defaults when it names none.
    #[must_use]
    pub fn dynamics_or_default(&self) -> DynamicsSpec {
        self.dynamics.clone().unwrap_or_default()
    }

    /// The scene-wide checks of `contact` and `dynamics`: the group's own numbers, the number of
    /// contact bodies, and for each body with `contact` the rules that need the scene (a body
    /// that weighs nothing cannot be pushed; an analytic collider needs a sphere or a cuboid; a
    /// body must exist for some time).
    ///
    /// # Errors
    /// The first problem, in words naming the path.
    pub fn validate_dynamics(&self) -> Result<(), SpecError> {
        if let Some(dynamics) = &self.dynamics {
            dynamics.validate("dynamics")?;
        }
        if let Some(floor) = &self.floor {
            validate_surface("floor", floor.friction, floor.restitution)?;
        }
        let contact = self.contact_bodies();
        if contact.len() > MAX_CONTACT_BODIES {
            return Err(SpecError(format!(
                "bodies: {} bodies with `contact` is more than {MAX_CONTACT_BODIES}",
                contact.len()
            )));
        }
        for (n, role) in contact {
            let body = &self.bodies[n];
            let at = format!("bodies[{n}]");
            let Some(spec) = body.contact.map(ContactRef::get) else { continue };
            spec.validate(&format!("{at}.contact"))?;
            if spec.collider == Collider::Analytic && !body.is_analytic_solid() {
                return Err(SpecError(format!(
                    "{at}.contact.collider: `Analytic` is for a sphere or a cuboid (a body with a `radius`, or a \
                     `Sphere` or `Cuboid` shape of one part), and `{}` is neither; use `Voxel`",
                    body.label
                )));
            }
            // A body that exists for no time has nothing to collide.
            // (A live body is simulated from the instant it is thrown, which may be later than
            // `appears`.)
            let thrown = body.motion.as_live().map(|live| live.at.seconds());
            let from = match (body.appears, thrown) {
                (Some(a), Some(t)) => Some(a.max(t)),
                (a, t) => a.or(t),
            };
            if let (Some(from), Some(until)) = (from, body.vanishes)
                && until <= from
            {
                return Err(SpecError(format!(
                    "{at}.vanishes: {until} s is not later than the instant `{}` appears, {from} s; a body \
                     with `contact` must exist for some time",
                    body.label
                )));
            }
            if role == ContactRole::Dynamic {
                let mass = body.mass_in(self).map_err(|why| SpecError(format!("{at}: {why}")))?;
                if !(mass.is_finite() && mass > 0.0) {
                    return Err(SpecError(format!(
                        "{at}.contact: a `Live` body with `contact` must weigh more than 0 kg to be pushed, and \
                         `{}` weighs {mass} kg",
                        body.label
                    )));
                }
            }
        }
        Ok(())
    }
}

impl BodySpec {
    /// The part this body plays in contact, from its motion: `Live` is [`ContactRole::Dynamic`],
    /// `Static` a [`ContactRole::Static`] collider, any other motion [`ContactRole::Kinematic`].
    /// Meaningful only for a body with `contact`.
    #[must_use]
    pub fn contact_role(&self) -> ContactRole {
        match self.motion {
            crate::Motion::Live(_) => ContactRole::Dynamic,
            crate::Motion::Static { .. } => ContactRole::Static,
            _ => ContactRole::Kinematic,
        }
    }

    /// Whether the body is a solid with a closed form for contact: a sphere (a body with a
    /// `radius` and no shape) or a `Sphere` or `Cuboid` shape laid with no further parts.
    #[must_use]
    pub fn is_analytic_solid(&self) -> bool {
        match &self.shape {
            None => self.radius > 0.0,
            Some(shape) => {
                shape.parts.is_empty()
                    && matches!(shape.kind, crate::ShapeKind::Sphere { .. } | crate::ShapeKind::Cuboid { .. })
            }
        }
    }
}
