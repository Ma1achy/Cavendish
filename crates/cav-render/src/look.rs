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
    /// Whether the sun and sky light, the tone curve and the fog are on (TASK-S21-02,
    /// [`crate::daylight`]): the lit draw of a look with the `daylight` layer.
    pub daylight: bool,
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
            daylight: key_light && look.daylight,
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
            assert!(!r.daylight, "{style:?}");
        }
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
        assert!(r.daylight && !r.emitter_light);
    }
}
