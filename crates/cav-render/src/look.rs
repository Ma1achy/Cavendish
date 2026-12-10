//! A pane's look as the renderer reads it (TASK-S21-06): [`cav_sim::look::LookSpec`] resolved,
//! with the draw style, to the switches the world's draw acts on.
//!
//! The look lives here and not in `world.rs` so that the layers of S21 (ambient occlusion, sun,
//! sky, tone curve, fog, colour, shadows) each add a field to [`ResolvedLook`] and one line to
//! [`ResolvedLook::of`] without touching the world's mesher. The data look must resolve to what
//! the renderer did before looks existed: [`ResolvedLook::of`] is tested against that.

use std::borrow::Cow;

use cav_sim::{DrawStyle, SceneSpec, ViewSpec};

/// What a pane's draw does with the look, decided once a frame on the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedLook {
    /// Whether surfaces take the key light (`base * (0.38 + 0.62 n·l)`); the draw style `Shaded`
    /// today, in every look.
    pub key_light: bool,
    /// Whether the light volume's fetch is bound for the pane's draws, so that glowing materials
    /// light the surfaces round them. Only in a lit (shaded) draw, and only in a look with the
    /// layer on. Off, the pane binds the volume's off group and the bytes are those of a world
    /// without emitters.
    pub emitter_light: bool,
    /// Whether the pane's draw scales the ambient light by the ambient occlusion baked into the
    /// meshes (TASK-S21-01, `crate::ao`), and so whether the world is meshed with it. Only in a
    /// lit (shaded) draw and a look with the layer on; off, the shader reads no AO byte and the
    /// bytes are those of a world drawn before the layer.
    pub ambient_occlusion: bool,
    /// Whether the sun and sky light, the tone curve and the fog are on (TASK-S21-02,
    /// [`crate::daylight`]): the lit draw of a look with the `daylight` layer.
    pub daylight: bool,
    /// Whether each cell's colour varies by its material's `colour_rule` (cell-hash lightness
    /// jitter, blends by height and face; TASK-S21-05, `voxel_colour.wgsl`). In any draw style,
    /// and only in a look with the layer on: the data look's colours are the palette's.
    pub voxel_colour: bool,
    /// Whether uncovered background pixels (`depth == 0.0` in Reversed-Z) draw the sky dome
    /// (TASK-S21-04, [`crate::sky`]): only in a lit (`Shaded`) draw and a look with `sky` on, so
    /// flat, wireframe, x-ray and paper styles keep their own plain backgrounds.
    pub sky: bool,
    /// Whether drawn world surfaces apply physically based aerial perspective from the
    /// `32 × 32 × 32` froxel volume and per-channel transmittance (`TASK-S21-29`,
    /// [`crate::aerial`]): only in a lit (`Shaded`) draw and a look with `aerial_perspective` on.
    pub aerial_perspective: bool,
}

impl ResolvedLook {
    /// The look `view` is drawn in.
    #[must_use]
    pub fn of(view: &ViewSpec) -> Self {
        let key_light = view.style == DrawStyle::Shaded;
        let look = view.look.unwrap_or_default();
        Self {
            key_light,
            emitter_light: key_light && look.emitter_light,
            ambient_occlusion: key_light && look.ambient_occlusion,
            daylight: key_light && look.daylight,
            voxel_colour: look.voxel_colour,
            sky: key_light && look.sky,
            aerial_perspective: key_light && look.aerial_perspective,
        }
    }
}

/// `view`, with the look it is drawn in written into it: its own, else the scene's. Borrowed
/// (no copy) whenever that changes nothing, which is every pane of a scene in the data look.
#[must_use]
pub fn with_scene_look<'a>(view: &'a ViewSpec, scene: &SceneSpec) -> Cow<'a, ViewSpec> {
    if view.look.is_some() || scene.look.is_data() {
        Cow::Borrowed(view)
    } else {
        Cow::Owned(ViewSpec { look: Some(scene.look), ..view.clone() })
    }
}

/// Whether the world's draw tints surfaces by level (`overlay bands`, `overlay level`): the one colour
/// map the world draws (its materials are not a legend). The renderer's `by_level`.
#[must_use]
pub fn world_colour_map(view: &ViewSpec) -> bool {
    view.overlay.bands || view.overlay.world == cav_sim::world::lod_view::WorldOverlay::Level
}

/// The note a pane's header shows when lighting shifts the colours of a colour map it draws, else
/// `None`. It follows what is drawn: the look the renderer resolves (the pane's own, else the scene's,
/// with the draw style), a world drawn (`world_drawn`: the look acts on the world's draw only, never on
/// voxel bodies), and the world's colour map shown ([`world_colour_map`]). A flat draw, a pane
/// without a world and a data look show none.
#[must_use]
pub fn badge(view: &ViewSpec, scene: &SceneSpec, world_drawn: bool) -> Option<String> {
    let resolved = with_scene_look(view, scene);
    let r = ResolvedLook::of(&resolved);
    if !world_drawn || !(r.emitter_light || r.ambient_occlusion || r.daylight || r.aerial_perspective) {
        return None;
    }
    resolved.look.unwrap_or_default().badge(world_colour_map(view))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_sim::look::LookSpec;
    use cav_sim::{NamedView, Projection, SceneSpec};

    fn view(style: DrawStyle, look: LookSpec) -> ViewSpec {
        let mut v = ViewSpec::framing(&SceneSpec::room(), NamedView::Iso, Projection::Perspective, style);
        v.look = Some(look);
        v
    }

    /// The data look is what the renderer did before looks: the key light by the style alone, no
    /// emitter light in any style.
    #[test]
    fn the_data_look_resolves_to_the_picture_before_looks() {
        for style in DrawStyle::ALL {
            let r = ResolvedLook::of(&view(style, LookSpec::data()));
            assert_eq!(r.key_light, style == DrawStyle::Shaded, "{style:?}");
            assert!(!r.emitter_light, "{style:?}");
            assert!(!r.ambient_occlusion, "{style:?}");
            assert!(!r.daylight, "{style:?}");
            assert!(!r.voxel_colour, "{style:?}");
            assert!(!r.sky, "{style:?}");
            assert!(!r.aerial_perspective, "{style:?}");
        }
    }

    /// The badge follows what is drawn. Each control arm turns it on or off by one condition.
    #[test]
    fn the_badge_follows_the_world_the_style_and_the_colour_map() {
        let mut scene = SceneSpec::room();
        let mut v = view(DrawStyle::Shaded, LookSpec::beauty());
        v.overlay.bands = true;
        assert!(badge(&v, &scene, true).is_some(), "beauty, shaded, a world tinted by level");
        let mut ao_only = v.clone();
        ao_only.look = Some(LookSpec { ambient_occlusion: true, ..LookSpec::data() });
        assert!(badge(&ao_only, &scene, true).is_some(), "ambient occlusion alone shifts colours too");
        let mut daylight_only = v.clone();
        daylight_only.look = Some(LookSpec { daylight: true, ..LookSpec::data() });
        assert!(badge(&daylight_only, &scene, true).is_some(), "daylight alone shifts colours too");
        let mut sky_only = v.clone();
        sky_only.look = Some(LookSpec { sky: true, ..LookSpec::data() });
        assert_eq!(badge(&sky_only, &scene, true), None, "sky only paints uncovered background pixels");
        let mut aerial_only = v.clone();
        aerial_only.look = Some(LookSpec { aerial_perspective: true, ..LookSpec::data() });
        assert!(badge(&aerial_only, &scene, true).is_some(), "aerial perspective shifts surface colours");
        // Control arms: each condition alone removes it.
        assert_eq!(badge(&v, &scene, false), None, "no world drawn: voxel bodies are not lit by emitters");
        let mut plain = v.clone();
        plain.overlay.bands = false;
        assert_eq!(badge(&plain, &scene, true), None, "no colour map shown");
        let mut level = plain.clone();
        level.overlay.world = cav_sim::world::lod_view::WorldOverlay::Level;
        assert!(badge(&level, &scene, true).is_some(), "the level overlay is a colour map too");
        let mut flat = v.clone();
        flat.style = DrawStyle::Flat;
        assert_eq!(badge(&flat, &scene, true), None, "a flat draw cannot be shifted");
        let mut data = v.clone();
        data.look = Some(LookSpec::data());
        assert_eq!(badge(&data, &scene, true), None, "the data look shifts nothing");
        // The scene's look counts for a pane with none.
        let mut follows = v.clone();
        follows.look = None;
        assert_eq!(badge(&follows, &scene, true), None);
        scene.look = LookSpec::beauty();
        assert!(badge(&follows, &scene, true).is_some());
    }

    /// A pane with no look of its own takes the scene's; its own wins; the data scene copies
    /// nothing. Control: without the resolution a beauty scene's pane resolves to the data look.
    #[test]
    fn a_pane_without_a_look_follows_the_scene_and_its_own_wins() {
        let mut scene = SceneSpec::room();
        scene.look = LookSpec::beauty();
        let mut follows = view(DrawStyle::Shaded, LookSpec::data());
        follows.look = None;
        assert!(!ResolvedLook::of(&follows).emitter_light, "unresolved, it is the data look");
        assert!(ResolvedLook::of(&with_scene_look(&follows, &scene)).emitter_light);
        let own = view(DrawStyle::Shaded, LookSpec::data());
        assert!(!ResolvedLook::of(&with_scene_look(&own, &scene)).emitter_light);
        assert!(matches!(with_scene_look(&follows, &SceneSpec::room()), Cow::Borrowed(_)));
    }

    /// Voxel colour (TASK-S21-05) is a layer of the beauty look alone and, unlike the light, does
    /// not need a lit draw: it is a colour, not a light. Control: the data look in the same styles
    /// has it off, and a look with only the emitter layer does not turn it on.
    #[test]
    fn the_beauty_look_varies_voxel_colour_in_every_style_and_the_data_look_never_does() {
        for style in DrawStyle::ALL {
            assert!(ResolvedLook::of(&view(style, LookSpec::beauty())).voxel_colour, "{style:?}");
            assert!(!ResolvedLook::of(&view(style, LookSpec::data())).voxel_colour, "{style:?}");
            let only_light = LookSpec { voxel_colour: false, ..LookSpec::beauty() };
            assert!(!ResolvedLook::of(&view(style, only_light)).voxel_colour, "{style:?}");
        }
    }

    /// The beauty look lights emitters in a shaded draw; control: a flat draw has no light to add
    /// to, and the data look in the same style does not.
    #[test]
    fn the_beauty_look_lights_emitters_in_a_shaded_draw_only() {
        assert!(ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::beauty())).emitter_light);
        assert!(!ResolvedLook::of(&view(DrawStyle::Flat, LookSpec::beauty())).emitter_light);
        assert_ne!(
            ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::beauty())),
            ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::data()))
        );
    }

    /// TASK-S21-02: the daylight layer is the beauty look's, in a lit draw, and its own field.
    /// Control: the data look and a flat draw resolve to none, and a look with only the emitter
    /// light has none.
    #[test]
    fn daylight_is_the_beauty_looks_in_a_shaded_draw_behind_its_own_field() {
        assert!(ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::beauty())).daylight);
        assert!(!ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::data())).daylight);
        assert!(!ResolvedLook::of(&view(DrawStyle::Flat, LookSpec::beauty())).daylight);
        let only_emitters = LookSpec { emitter_light: true, ..LookSpec::data() };
        assert!(!ResolvedLook::of(&view(DrawStyle::Shaded, only_emitters)).daylight);
        let only_daylight = LookSpec { daylight: true, ..LookSpec::data() };
        let r = ResolvedLook::of(&view(DrawStyle::Shaded, only_daylight));
        assert!(r.daylight && !r.emitter_light && !r.sky);
    }

    /// TASK-S21-04: the sky dome is drawn in the beauty look's shaded style only, behind its own
    /// `sky` field. Control: the data look, non-shaded styles (Flat, Wireframe, XRay, Paper), and
    /// a look with only `daylight` on resolve `sky` to `false`.
    #[test]
    fn sky_is_the_beauty_looks_in_a_shaded_draw_behind_its_own_field() {
        assert!(ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::beauty())).sky);
        assert!(!ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::data())).sky);
        for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
            assert!(!ResolvedLook::of(&view(style, LookSpec::beauty())).sky, "{style:?}");
        }
        let only_daylight = LookSpec { daylight: true, ..LookSpec::data() };
        assert!(!ResolvedLook::of(&view(DrawStyle::Shaded, only_daylight)).sky);
        let only_sky = LookSpec { sky: true, ..LookSpec::data() };
        let r = ResolvedLook::of(&view(DrawStyle::Shaded, only_sky));
        assert!(r.sky && !r.daylight && !r.emitter_light && !r.aerial_perspective);
    }

    /// TASK-S21-29: aerial perspective resolves on in the beauty look's shaded style only, behind
    /// its own `aerial_perspective` field. Control: the data look, non-shaded styles, and a look
    /// with only `sky` or `daylight` on resolve `aerial_perspective` to `false`.
    #[test]
    fn aerial_perspective_is_the_beauty_looks_in_a_shaded_draw_behind_its_own_field() {
        assert!(ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::beauty())).aerial_perspective);
        assert!(!ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::data())).aerial_perspective);
        for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
            assert!(!ResolvedLook::of(&view(style, LookSpec::beauty())).aerial_perspective, "{style:?}");
        }
        let only_sky = LookSpec { sky: true, ..LookSpec::data() };
        assert!(!ResolvedLook::of(&view(DrawStyle::Shaded, only_sky)).aerial_perspective);
        let only_aerial = LookSpec { aerial_perspective: true, ..LookSpec::data() };
        let r = ResolvedLook::of(&view(DrawStyle::Shaded, only_aerial));
        assert!(r.aerial_perspective && !r.sky && !r.daylight && !r.emitter_light);
    }
}
