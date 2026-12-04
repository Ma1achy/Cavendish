//! The file and wire form of a [`cav_core::time::Time`] (S29 §2, TASK-S6-12): `cav-core` holds no
//! serde, so the form lives here, for a field to name with `#[serde(with = "cav_sim::time_serde")]`
//! and `#[schemars(with = "cav_sim::time_serde::TimeRepr")]`.
//!
//! A time under one span (2²⁰ s) is **a bare number**, seconds: exactly what an `f64` field of
//! seconds wrote, so a file or a journal from before keeps its bytes. A later time is
//! `{ "span": n, "offset": s }` (whole spans, then seconds under a span).

use cav_core::time::Time;
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// What a time looks like in a file: seconds, or whole spans and the seconds beyond them.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
#[schemars(extend("x-unit" = "s"))]
pub enum TimeRepr {
    /// Seconds on the scene's clock, under one span (1,048,576 s) in size.
    Seconds(f64),
    /// A later or earlier time: `span · 1,048,576 + offset` seconds.
    Parts {
        /// Whole spans of 1,048,576 s.
        #[schemars(extend("x-unit" = "1"))]
        span: i64,
        /// Seconds beyond the whole spans, under one span in size.
        #[schemars(extend("x-unit" = "s"))]
        offset: f64,
    },
}

impl From<Time> for TimeRepr {
    fn from(t: Time) -> Self {
        if t.span() == 0 {
            Self::Seconds(t.offset())
        } else {
            Self::Parts { span: t.span(), offset: t.offset() }
        }
    }
}

impl From<TimeRepr> for Time {
    fn from(r: TimeRepr) -> Self {
        match r {
            TimeRepr::Seconds(s) => Self::from_seconds(s),
            TimeRepr::Parts { span, offset } => Self::new(span, offset),
        }
    }
}

/// `#[serde(serialize_with)]`: the bare number below a span, the parts otherwise.
///
/// # Errors
/// As the serialiser's.
pub fn serialize<S: Serializer>(t: &Time, s: S) -> Result<S::Ok, S::Error> {
    TimeRepr::from(*t).serialize(s)
}

/// `#[serde(deserialize_with)]`: a number or the parts.
///
/// # Errors
/// As the deserialiser's.
pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Time, D::Error> {
    TimeRepr::deserialize(d).map(Time::from)
}

/// The same for an `Option<Time>`: absent is `null`, as for any other optional number.
pub mod option {
    use cav_core::time::Time;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::TimeRepr;

    /// `#[serde(with = "cav_sim::time_serde::option")]`.
    ///
    /// # Errors
    /// As the serialiser's.
    pub fn serialize<S: Serializer>(t: &Option<Time>, s: S) -> Result<S::Ok, S::Error> {
        t.map(TimeRepr::from).serialize(s)
    }

    /// `#[serde(with = "cav_sim::time_serde::option")]`.
    ///
    /// # Errors
    /// As the deserialiser's.
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Time>, D::Error> {
        Option::<TimeRepr>::deserialize(d).map(|r| r.map(Time::from))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Holder(#[serde(with = "super")] Time);

    #[test]
    fn a_short_time_is_the_bare_number_it_was() {
        for seconds in [0.0, 1.5, -3.25, 1.0e6, 0.1 + 0.2] {
            let json = serde_json::to_string(&Holder(Time::from_seconds(seconds))).unwrap();
            assert_eq!(json, serde_json::to_string(&seconds).unwrap(), "{seconds}");
            let back: Holder = serde_json::from_str(&json).unwrap();
            assert_eq!(back.0.seconds().to_bits(), seconds.to_bits());
        }
        // A number from a file written before a span existed reads as the same time.
        let old: Holder = serde_json::from_str("123456.789").unwrap();
        assert_eq!(old.0, Time::from_seconds(123_456.789));
    }

    #[test]
    fn a_late_time_keeps_its_parts() {
        let late = Time::new(954, 0.123_456_789_012_345);
        let json = serde_json::to_string(&Holder(late)).unwrap();
        assert!(json.contains("span"), "{json}");
        let back: Holder = serde_json::from_str(&json).unwrap();
        assert_eq!((back.0.span(), back.0.offset().to_bits()), (954, late.offset().to_bits()));
        // Control: one number of seconds would not.
        let number = late.seconds();
        assert_ne!(Time::from_seconds(number).offset().to_bits(), late.offset().to_bits());
    }
}
