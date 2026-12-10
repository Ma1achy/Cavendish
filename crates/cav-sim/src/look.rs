//! The look of a pane: how the world is lit and finished on its way to the screen, as data
//! (TASK-S21-06; `docs/research/voxel-lighting.md` §8, `docs/research/emissive-light.md` §2.2).
//!
//! There are two looks. The **data look** is the identity on colour maps: the picture is the
//! colour a field, a material or a legend says, lit only by the key light the world has always
//! had, bit for bit as before this module. The **beauty look** adds layers that multiply or add to
//! that colour (light from glowing materials today; ambient occlusion, sun, sky, tone curve, fog,
//! voxel colour and shadows as their tasks land), and so shifts colours: a pane drawn in it that
//! shows a colour map says so in a badge ([`LookSpec::badge`]).
//!
//! A [`LookSpec`] is one record, a field a layer, each field's default the data look's value (so
//! files written before a field existed read as the data look and a data look writes nothing).
//! **To add a layer** (a recipe the tasks after this one follow): add the field here with its data
//! value as the default and `skip_serializing_if` its default; add its row to
//! [`LookSpec::layers`] saying whether it shifts colours; set it in [`LookSpec::beauty`]; read it
//! where the renderer resolves a look (`cav-render`'s `look` module). The test
//! `every_field_of_the_record_is_a_layer` fails until the row exists, so a layer cannot slip past
//! the badge.
//!
//! The look belongs to a pane's [`crate::view::ViewSpec`], so it is saved with the scene's saved
//! views and with a figure's layout, and the session's journal records the console line that sets
//! it (`lighting beauty`).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One layer of a look: its name as the badge and the console say it, whether it is on, and
/// whether, when on, it changes the colour a colour map would show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    /// The field's name in [`LookSpec`] and in its file.
    pub name: &'static str,
    /// Whether the look has the layer on.
    pub on: bool,
    /// Whether the layer, on, shifts colours (adds light to them or multiplies them). A layer
    /// that only reshapes where a colour is drawn would say `false`.
    pub shifts_colours: bool,
}

/// How a pane's world is lit and finished: the data look (the default) or the beauty look, or a
/// mixture a person made by hand in a file.
///
/// Every field is a layer whose default is its value in the data look, so [`LookSpec::default`] is
/// [`LookSpec::data`] and a file written before a layer existed has it off.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LookSpec {
    /// The light the world's glowing materials cast on the surfaces round them (the light volume,
    /// S21-09 and S21-10): the albedo times the irradiance over π, added to the shaded colour.
    /// Off in the data look, so an emissive material shows its ordinary colour and the bytes are
    /// what they were without it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub emitter_light: bool,
    /// Ambient occlusion baked into the world's meshes (TASK-S21-01): each face corner darkens
    /// the ambient light by how many of the three cells touching it on the open side are solid
    /// (`docs/research/voxel-lighting.md` §3.1). Off in the data look, which keeps the world's
    /// flat key light and meshes exactly as before; on, the world is meshed with it (more quads
    /// beside features) and a surface's colour is multiplied, never its field value.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ambient_occlusion: bool,
    /// Sun and sky light in linear light, a neutral tone curve and distance fog to the sky colour
    /// (TASK-S21-02; `docs/research/voxel-lighting.md` §4, §6): the key light `0.38 + 0.62 n·l`
    /// becomes a sun plus a hemisphere of ambient, the sum goes through the Khronos PBR Neutral
    /// curve, and what is far fades to the sky's horizon colour (the pane's background). Off in
    /// the data look, so a colour map keeps the colour its legend says and the bytes are those of
    /// a draw without it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub daylight: bool,
    /// Voxel colour (TASK-S21-05): each cell's colour jittered in lightness by a hash of its place
    /// and blended by height and face, by the rules in its material's `colour_rule`
    /// ([`crate::materials::ColourRuleSpec`]), computed at draw time. A material without a rule is
    /// untouched. Off in the data look, so a colour map is exact.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub voxel_colour: bool,
    /// Sky dome on uncovered background pixels (`depth == 0.0` in Reversed-Z, where nothing in the
    /// scene or world drew; TASK-S21-04, `docs/research/voxel-lighting.md` §6,
    /// `docs/research/atmosphere.md` §4, §8.5, §10): Hillaire 2020's `SkyViewLut` scattering dome
    /// (or the analytic Rayleigh-plus-solar gradient) in photometric unit whites, passed through
    /// the Khronos PBR Neutral curve when `daylight` is on. Off in the data look, keeping the flat
    /// background clear byte for byte; does not shift any surface or colour-map legend colour.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sky: bool,
    /// Physically based aerial perspective on drawn world surfaces (`TASK-S21-29`,
    /// `docs/research/atmosphere.md` §§1, 4.5): replaces the flat-horizon exponential distance fog
    /// with Hillaire 2020's `32 × 32 × 32` exponentially spaced froxel volume (`1 m` to `32 km`) and
    /// per-channel spherical transmittance (`colour = colour × T + π L_inscatter` in linear light
    /// before the Khronos PBR Neutral curve), keeping `Daylight::fog_density` (`0.0` by default) as
    /// an artist multiplier of the Mie aerosol scale. Off in the data look, so surfaces keep their
    /// unattenuated data-look colours byte for byte.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub aerial_perspective: bool,
}

impl LookSpec {
    /// The data look: every layer off. A colour map reaches the screen as the colour it names,
    /// under the key light the world has always had; the same bytes as before looks existed.
    #[must_use]
    pub const fn data() -> Self {
        Self {
            emitter_light: false,
            ambient_occlusion: false,
            daylight: false,
            voxel_colour: false,
            sky: false,
            aerial_perspective: false,
        }
    }

    /// The beauty look: every layer there is on. Its fields grow with the tasks of S21.
    #[must_use]
    pub const fn beauty() -> Self {
        Self {
            emitter_light: true,
            ambient_occlusion: true,
            daylight: true,
            voxel_colour: true,
            sky: true,
            aerial_perspective: true,
        }
    }

    /// Every layer of the record, in the order the badge lists them. One row per field.
    #[must_use]
    pub fn layers(&self) -> [Layer; 6] {
        [
            Layer { name: "emitter_light", on: self.emitter_light, shifts_colours: true },
            Layer { name: "ambient_occlusion", on: self.ambient_occlusion, shifts_colours: true },
            Layer { name: "daylight", on: self.daylight, shifts_colours: true },
            Layer { name: "voxel_colour", on: self.voxel_colour, shifts_colours: true },
            Layer { name: "sky", on: self.sky, shifts_colours: false },
            Layer { name: "aerial_perspective", on: self.aerial_perspective, shifts_colours: true },
        ]
    }

    /// Whether it is the data look (the default, which a file does not write).
    #[must_use]
    pub fn is_data(&self) -> bool {
        *self == Self::data()
    }

    /// Whether any layer that is on shifts colours.
    #[must_use]
    pub fn shifts_colours(&self) -> bool {
        self.layers().iter().any(|l| l.on && l.shifts_colours)
    }

    /// The word the console and the menus use for it: `data`, `beauty`, or `custom` for a mixture.
    #[must_use]
    pub fn name(&self) -> &'static str {
        if *self == Self::data() {
            "data"
        } else if *self == Self::beauty() {
            "beauty"
        } else {
            "custom"
        }
    }

    /// The look a word names (`data` or `beauty`), if there is one.
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "data" => Some(Self::data()),
            "beauty" => Some(Self::beauty()),
            _ => None,
        }
    }

    /// The note a pane's header shows when this look is drawn over a colour map: `Some` only when
    /// `colour_map_shown` (a legend or a field colouring is on the pane) and a layer that is on
    /// shifts colours. The colours the pane shows then are not the legend's.
    #[must_use]
    pub fn badge(&self, colour_map_shown: bool) -> Option<String> {
        if !colour_map_shown || !self.shifts_colours() {
            return None;
        }
        let names: Vec<&str> =
            self.layers().iter().filter(|l| l.on && l.shifts_colours).map(|l| l.name).collect();
        Some(format!(
            "lit: colours shifted by the {} look ({}); the legend is the data look's. `lighting data` restores them",
            self.name(),
            names.join(", ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_the_data_look_and_writes_nothing() {
        assert_eq!(LookSpec::default(), LookSpec::data());
        assert!(LookSpec::default().is_data());
        assert_eq!(serde_json::to_string(&LookSpec::data()).unwrap(), "{}");
        // Control: the beauty look is not it, and writes its layers.
        assert!(!LookSpec::beauty().is_data());
        assert_eq!(
            serde_json::to_string(&LookSpec::beauty()).unwrap(),
            r#"{"emitter_light":true,"ambient_occlusion":true,"daylight":true,"voxel_colour":true,"sky":true,"aerial_perspective":true}"#
        );
        // Each layer writes only itself.
        let only = LookSpec { daylight: true, ..LookSpec::data() };
        assert_eq!(serde_json::to_string(&only).unwrap(), r#"{"daylight":true}"#);
        let sky_only = LookSpec { sky: true, ..LookSpec::data() };
        assert_eq!(serde_json::to_string(&sky_only).unwrap(), r#"{"sky":true}"#);
        let aerial_only = LookSpec { aerial_perspective: true, ..LookSpec::data() };
        assert_eq!(serde_json::to_string(&aerial_only).unwrap(), r#"{"aerial_perspective":true}"#);
    }

    #[test]
    fn both_looks_round_trip_and_an_old_file_reads_as_data() {
        for look in [
            LookSpec::data(),
            LookSpec::beauty(),
            LookSpec { sky: true, ..LookSpec::data() },
            LookSpec { aerial_perspective: true, ..LookSpec::data() },
        ] {
            let text = serde_json::to_string(&look).unwrap();
            assert_eq!(serde_json::from_str::<LookSpec>(&text).unwrap(), look);
            let ron_text = ron::to_string(&look).unwrap();
            assert_eq!(ron::from_str::<LookSpec>(&ron_text).unwrap(), look);
        }
        assert_eq!(serde_json::from_str::<LookSpec>("{}").unwrap(), LookSpec::data());
        assert_eq!(ron::from_str::<LookSpec>("()").unwrap(), LookSpec::data());
        // A typo in a file is refused, not read as the data look.
        assert!(serde_json::from_str::<LookSpec>(r#"{"emiter_light":true}"#).is_err());
    }

    /// Every field of the record is a row of `layers`: a layer added without its row would be
    /// lit without the badge. Control: the check below fails for a record with an extra field
    /// (shown by the same comparison on a made-up list).
    #[test]
    fn every_field_of_the_record_is_a_layer() {
        let schema = schemars::schema_for!(LookSpec);
        let value = serde_json::to_value(&schema).unwrap();
        let mut fields: Vec<String> = value["properties"].as_object().unwrap().keys().cloned().collect();
        let mut rows: Vec<String> = LookSpec::beauty().layers().iter().map(|l| l.name.to_owned()).collect();
        fields.sort();
        rows.sort();
        assert_eq!(fields, rows);
        // Control arm: a record with a field the table does not know differs.
        let mut with_extra = fields.clone();
        with_extra.push("sun".to_owned());
        with_extra.sort();
        assert_ne!(with_extra, rows);
    }

    #[test]
    fn the_badge_needs_a_colour_map_and_a_layer_that_shifts_it() {
        // The data look never shows it, with or without a colour map.
        assert_eq!(LookSpec::data().badge(true), None);
        assert_eq!(LookSpec::data().badge(false), None);
        // The beauty look shows it over a colour map, and not over none, listing only layers that
        // shift surface colours (so `sky`, which only paints `depth == 0.0` background pixels, is
        // omitted from the colour-shift list).
        let beauty_badge = LookSpec::beauty().badge(true).expect("beauty shifts surface colours");
        assert!(beauty_badge.starts_with("lit: colours shifted"));
        assert!(!beauty_badge.contains("sky"), "{beauty_badge}");
        assert!(beauty_badge.contains("aerial_perspective"), "{beauty_badge}");
        assert_eq!(LookSpec::beauty().badge(false), None);
        // Sky alone paints background pixels where nothing drew, so it never shifts a colour map.
        let sky_only = LookSpec { sky: true, ..LookSpec::data() };
        assert!(!sky_only.is_data() && !sky_only.shifts_colours());
        assert_eq!(sky_only.badge(true), None);
        // Control: daylight shifts surface colours and turns the badge on.
        let daylight_only = LookSpec { daylight: true, ..LookSpec::data() };
        assert!(daylight_only.shifts_colours() && daylight_only.badge(true).is_some());
    }

    #[test]
    fn names_parse_back() {
        assert_eq!(LookSpec::parse(LookSpec::data().name()), Some(LookSpec::data()));
        assert_eq!(LookSpec::parse(LookSpec::beauty().name()), Some(LookSpec::beauty()));
        assert_eq!(LookSpec::parse("glossy"), None);
    }
}
