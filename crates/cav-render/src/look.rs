//! A pane's look as the renderer reads it (TASK-S21-06): [`cav_sim::look::LookSpec`] resolved,
//! with the draw style, to the switches the world's draw acts on.
//!
//! The look lives here and not in `world.rs` so that the layers of S21 (ambient occlusion, sun,
//! sky, tone curve, fog, colour, shadows) each add a field to [`ResolvedLook`] and one line to
//! [`ResolvedLook::of`] without touching the world's mesher. The data look must resolve to what
//! the renderer did before looks existed: [`ResolvedLook::of`] is tested against that.

use std::borrow::Cow;

use cav_sim::look::{
    BloomSpec, DEFAULT_SUN_GLARE, EmissiveQuality, PostQuality, PostSpec, SolarSpec, WhiteBalanceSpec,
};
use cav_sim::sky::{CloudRungSpec, SkySpec};
use cav_sim::weather::WeatherSpec;
use cav_sim::{DrawStyle, SceneSpec, ViewSpec};

/// What a pane's draw does with the look, decided once a frame on the CPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedLook {
    /// Whether surfaces take the key light (`base * (0.38 + 0.62 n·l)`); the draw style `Shaded`
    /// today, in every look.
    pub key_light: bool,
    /// Whether emissive surfaces emit self-glow (`GlowOnly` and above) in a shaded draw.
    /// Off in the data look and non-shaded styles, so bytes are those of a world without emitters.
    pub emitter_light: bool,
    /// Active 5-rung emissive quality ladder (`Off`, `GlowOnly`, `FloodFill`, `LightVolume`, `TopK`):
    /// always [`EmissiveQuality::Off`] in the data look and non-`Shaded` draw styles.
    pub emissive_quality: EmissiveQuality,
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
    /// Whether sunlit shaded world surfaces cast direct sun shadows through the camera-centred
    /// 3-level coarse occupancy volume (`TASK-S21-03`, [`crate::sun_shadow`]): only in a lit
    /// (`Shaded`) draw and a look with `sun_shadows` on.
    pub sun_shadows: bool,
    /// Whether the cloud layer (`TASK-S21-34`, [`crate::clouds`]) renders on the sky dome and
    /// casts projected ground shadows onto shaded world surfaces: only in a lit (`Shaded`) draw
    /// and a look with `clouds` on.
    pub clouds: bool,
    /// Whether volumetric haze around glowing emitters from the S21-10 light volume is active
    /// (`TASK-S21-23`, [`crate::haze`]): only in a lit (`Shaded`) draw and a look with `haze` on.
    pub haze: bool,
    /// Whether 3D volumetric fluid rendering is permitted on this pane (`TASK-S8-06`): only in a
    /// lit (`Shaded`) draw and never in the data look (`is_data_layers()`).
    pub fluid_volume: bool,
    /// Post-processing settings (`TASK-S21-21`, [`PostSpec`]): only in a lit (`Shaded`) draw,
    /// never in the data look (`is_data_layers()`), and `None` when `quality == PostQuality::Off`.
    pub post: Option<PostSpec>,
    /// Whether visual-only vertex-shader wind sway and leaf flutter are active (`TASK-S6-34`,
    /// `sway.wgsl`): `false` in the data look (`0.0` displacement bit-for-bit).
    pub visual_sway: bool,
    /// Active weather specification (`TASK-S21-38`, [`WeatherSpec`]): only in a lit (`Shaded`)
    /// draw and never in the data look (`is_data_layers()`).
    pub weather: Option<WeatherSpec>,
    /// Active solar & lunar time-of-day specification ([`SolarSpec`]): only in a lit (`Shaded`)
    /// draw and never in the data look (`is_data_layers()`).
    pub solar: Option<SolarSpec>,
    /// Combined sky, clock, site, weather, cloud-rung, sun-glare, and white-balance record
    /// ([`SkySpec`], `TASK-S21-41`): only in a lit (`Shaded`) draw and never in the data look
    /// (`is_data_layers()`).
    pub sky_spec: Option<SkySpec>,
}

impl ResolvedLook {
    /// Resolves a pane's look directly from `style` and `look` without cloning `ViewSpec`.
    #[must_use]
    pub fn of_style_and_look(style: DrawStyle, look: cav_sim::look::LookSpec) -> Self {
        let key_light = style == DrawStyle::Shaded;
        let emissive_quality =
            if key_light { look.effective_emissive_quality() } else { EmissiveQuality::Off };
        let active = key_light && !look.is_data_layers();
        let sky_spec = if active { look.sky_spec } else { None };
        let mut post = if active { look.post.filter(|p| p.quality != PostQuality::Off) } else { None };
        let mut weather = if active { look.weather } else { None };
        let mut solar = if active { look.solar } else { None };
        let mut clouds = key_light && look.clouds;
        if let Some(s) = sky_spec {
            weather = Some(s.weather);
            if solar.is_none() || !s.preserve_solar {
                solar = Some(s.to_solar_spec());
            }
            clouds = s.cloud_rung != CloudRungSpec::Off;
            if let Some(ref mut p) = post {
                p.bloom.sun_glare = s.sun_glare;
                p.white_balance = s.white_balance;
            } else if look.post.is_none()
                && (s.sun_glare != DEFAULT_SUN_GLARE || s.white_balance != WhiteBalanceSpec::None)
            {
                let beauty = PostSpec::beauty();
                let bloom_strength = if s.sun_glare > 0.0 && s.sun_glare != DEFAULT_SUN_GLARE {
                    beauty.bloom.strength
                } else {
                    0.0
                };
                post = Some(PostSpec {
                    bloom: BloomSpec { strength: bloom_strength, sun_glare: s.sun_glare, ..beauty.bloom },
                    white_balance: s.white_balance,
                    ..beauty
                });
            }
        }
        Self {
            key_light,
            emitter_light: key_light && emissive_quality.has_glow(),
            emissive_quality,
            ambient_occlusion: key_light && look.ambient_occlusion,
            daylight: key_light && look.daylight,
            voxel_colour: look.voxel_colour,
            sky: key_light && look.sky,
            aerial_perspective: key_light && look.aerial_perspective,
            sun_shadows: key_light && look.sun_shadows,
            clouds,
            haze: key_light && look.haze,
            fluid_volume: active,
            post,
            visual_sway: look.visual_sway,
            weather,
            solar,
            sky_spec,
        }
    }

    /// The look `view` is drawn in.
    #[must_use]
    pub fn of(view: &ViewSpec) -> Self {
        Self::of_style_and_look(view.style, view.look.unwrap_or_default())
    }

    /// The look a pane showing `view` in `scene` is drawn in, without cloning `ViewSpec`.
    #[must_use]
    pub fn of_pane(view: &ViewSpec, scene: &SceneSpec) -> Self {
        Self::of_style_and_look(view.style, view.look.unwrap_or(scene.look))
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
    let look = view.look.unwrap_or(scene.look);
    let r = ResolvedLook::of_style_and_look(view.style, look);
    let post_on = r.post.is_some_and(|p| p.is_active());
    if !world_drawn
        || !(r.emitter_light
            || r.ambient_occlusion
            || r.daylight
            || r.aerial_perspective
            || r.sun_shadows
            || r.clouds
            || r.haze
            || post_on
            || r.weather.is_some()
            || r.solar.is_some()
            || r.sky_spec.is_some())
    {
        return None;
    }
    look.badge(world_colour_map(view))
}

/// The `weather:` badge for a pane (`"weather: fog, 500 m"`), shown on shaded beauty panes when
/// weather is configured (`TASK-S21-38`), and `None` in the data look or non-`Shaded` styles.
#[must_use]
pub fn weather_badge(view: &ViewSpec, scene: &SceneSpec) -> Option<String> {
    ResolvedLook::of_pane(view, scene).weather.map(|w| w.badge())
}

/// The `post:` badge for a pane (`"post: bloom 0.03, exposure +0.0 EV, quality standard"`),
/// shown whenever the HDR/post route is active on a shaded beauty pane (`TASK-S21-21`,
/// `docs/research/bloom-and-post.md` §4.1), regardless of whether a colour map is shown.
#[must_use]
pub fn post_badge(view: &ViewSpec, scene: &SceneSpec) -> Option<String> {
    ResolvedLook::of_pane(view, scene).post.and_then(|p| p.badge())
}

/// [`post_badge`] with reached cap notes (`"post: ...; capped (frame time)"`).
#[must_use]
pub fn post_badge_with_caps(view: &ViewSpec, scene: &SceneSpec, caps: &[&str]) -> Option<String> {
    ResolvedLook::of_pane(view, scene).post.and_then(|p| p.badge_with_caps(caps))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_sim::look::{BloomSpec, LookSpec, PostQuality, PostSpec};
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
            assert_eq!(r.emissive_quality, EmissiveQuality::Off, "{style:?}");
            assert!(!r.ambient_occlusion, "{style:?}");
            assert!(!r.daylight, "{style:?}");
            assert!(!r.voxel_colour, "{style:?}");
            assert!(!r.sky, "{style:?}");
            assert!(!r.aerial_perspective, "{style:?}");
            assert!(!r.sun_shadows, "{style:?}");
            assert!(!r.clouds, "{style:?}");
            assert!(!r.haze, "{style:?}");
            assert!(!r.fluid_volume, "{style:?}");
            assert!(!r.visual_sway, "{style:?}");
            assert_eq!(r.post, None, "{style:?}");
            assert_eq!(r.weather, None, "{style:?}");
            assert_eq!(r.solar, None, "{style:?}");
            assert_eq!(r.sky_spec, None, "{style:?}");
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
        let mut shadows_only = v.clone();
        shadows_only.look = Some(LookSpec { sun_shadows: true, ..LookSpec::data() });
        assert!(badge(&shadows_only, &scene, true).is_some(), "sun shadows shift surface colours");
        let mut clouds_only = v.clone();
        clouds_only.look = Some(LookSpec { clouds: true, ..LookSpec::data() });
        assert!(badge(&clouds_only, &scene, true).is_some(), "clouds shift surface colours");
        let mut haze_only = v.clone();
        haze_only.look = Some(LookSpec { haze: true, ..LookSpec::data() });
        assert!(badge(&haze_only, &scene, true).is_some(), "volumetric haze shifts colours");
        let mut sky_plus_post = v.clone();
        sky_plus_post.look = Some(LookSpec { sky: true, post: Some(PostSpec::beauty()), ..LookSpec::data() });
        let post_lit_badge = badge(&sky_plus_post, &scene, true).expect("active post shifts colours");
        assert!(post_lit_badge.contains("post"), "{post_lit_badge}");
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

    #[test]
    fn fluid_volume_is_strictly_off_in_data_look_and_unshaded_styles() {
        for style in DrawStyle::ALL {
            let data_r = ResolvedLook::of(&view(style, LookSpec::data()));
            assert!(!data_r.fluid_volume, "data look must disable fluid volume in {style:?}");
            let beauty_r = ResolvedLook::of(&view(style, LookSpec::beauty()));
            assert_eq!(beauty_r.fluid_volume, style == DrawStyle::Shaded, "{style:?}");
        }
    }

    /// `T-LOOK1d`: `post_badge` emits the golden `post: ...` string on shaded beauty panes even
    /// with no colour map shown, follows `scene.look` when `view.look` is `None`, and is refused
    /// on data layers, non-`Shaded` styles, `PostQuality::Off`, and inactive post.
    #[test]
    fn t_look1d_post_badge_golden_and_controls() {
        let mut scene = SceneSpec::room();
        let beauty_plain = view(DrawStyle::Shaded, LookSpec::beauty());
        assert_eq!(
            post_badge(&beauty_plain, &scene).as_deref(),
            Some("post: bloom 0.03, exposure +0.0 EV, quality standard")
        );
        assert_eq!(
            post_badge_with_caps(&beauty_plain, &scene, &["capped (frame time)"]).as_deref(),
            Some("post: bloom 0.03, exposure +0.0 EV, quality standard; capped (frame time)")
        );

        // Controls: data look, unvalidated data+post, non-Shaded styles, Off quality, and
        // zero-strength/zero-EV all emit `None`.
        assert_eq!(post_badge(&view(DrawStyle::Shaded, LookSpec::data()), &scene), None);
        let unvalidated_data_post =
            view(DrawStyle::Shaded, LookSpec { post: Some(PostSpec::beauty()), ..LookSpec::data() });
        assert_eq!(ResolvedLook::of(&unvalidated_data_post).post, None);
        assert_eq!(post_badge(&unvalidated_data_post, &scene), None);
        for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
            assert_eq!(post_badge(&view(style, LookSpec::beauty()), &scene), None, "{style:?}");
        }
        let off_quality = LookSpec {
            post: Some(PostSpec { quality: PostQuality::Off, ..PostSpec::beauty() }),
            ..LookSpec::beauty()
        };
        assert_eq!(post_badge(&view(DrawStyle::Shaded, off_quality), &scene), None);
        let inert = LookSpec {
            post: Some(PostSpec {
                exposure_ev: 0.0,
                bloom: BloomSpec { strength: 0.0, ..BloomSpec::beauty() },
                quality: PostQuality::Standard,
                ..PostSpec::beauty()
            }),
            ..LookSpec::beauty()
        };
        assert_eq!(post_badge(&view(DrawStyle::Shaded, inert), &scene), None);

        // Scene look inheritance:
        let mut inherits = beauty_plain.clone();
        inherits.look = None;
        assert_eq!(post_badge(&inherits, &scene), None);
        scene.look = LookSpec::beauty();
        assert_eq!(
            post_badge(&inherits, &scene).as_deref(),
            Some("post: bloom 0.03, exposure +0.0 EV, quality standard")
        );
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

    /// TASK-S21-03: sun shadows resolve on in the beauty look's shaded style only, behind their
    /// own `sun_shadows` field. Control: the data look, non-shaded styles, and a look with only
    /// `daylight` on resolve `sun_shadows` to `false`.
    #[test]
    fn sun_shadows_is_the_beauty_looks_in_a_shaded_draw_behind_its_own_field() {
        assert!(ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::beauty())).sun_shadows);
        assert!(!ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::data())).sun_shadows);
        for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
            assert!(!ResolvedLook::of(&view(style, LookSpec::beauty())).sun_shadows, "{style:?}");
        }
        let only_daylight = LookSpec { daylight: true, ..LookSpec::data() };
        assert!(!ResolvedLook::of(&view(DrawStyle::Shaded, only_daylight)).sun_shadows);
        let only_shadows = LookSpec { sun_shadows: true, ..LookSpec::data() };
        let r = ResolvedLook::of(&view(DrawStyle::Shaded, only_shadows));
        assert!(r.sun_shadows && !r.daylight && !r.sky && !r.aerial_perspective && !r.emitter_light);
    }

    /// TASK-S21-34: clouds resolve on in the beauty look's shaded style only, behind their own
    /// `clouds` field. Control: the data look, non-shaded styles, and a look with only `sky` on
    /// resolve `clouds` to `false`.
    #[test]
    fn clouds_is_the_beauty_looks_in_a_shaded_draw_behind_its_own_field() {
        assert!(ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::beauty())).clouds);
        assert!(!ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::data())).clouds);
        for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
            assert!(!ResolvedLook::of(&view(style, LookSpec::beauty())).clouds, "{style:?}");
        }
        let only_sky = LookSpec { sky: true, ..LookSpec::data() };
        assert!(!ResolvedLook::of(&view(DrawStyle::Shaded, only_sky)).clouds);
        let only_clouds = LookSpec { clouds: true, ..LookSpec::data() };
        let r = ResolvedLook::of(&view(DrawStyle::Shaded, only_clouds));
        assert!(r.clouds && !r.daylight && !r.sky && !r.sun_shadows && !r.emitter_light);
    }

    /// TASK-S21-23: volumetric haze resolves on in the beauty look's shaded style only, behind its
    /// own `haze` field. Control: the data look, non-shaded styles, and a look with only `daylight`
    /// on resolve `haze` to `false`.
    #[test]
    fn haze_is_the_beauty_looks_in_a_shaded_draw_behind_its_own_field() {
        assert!(ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::beauty())).haze);
        assert!(!ResolvedLook::of(&view(DrawStyle::Shaded, LookSpec::data())).haze);
        for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
            assert!(!ResolvedLook::of(&view(style, LookSpec::beauty())).haze, "{style:?}");
        }
        let only_daylight = LookSpec { daylight: true, ..LookSpec::data() };
        assert!(!ResolvedLook::of(&view(DrawStyle::Shaded, only_daylight)).haze);
        let only_haze = LookSpec { haze: true, ..LookSpec::data() };
        let r = ResolvedLook::of(&view(DrawStyle::Shaded, only_haze));
        assert!(r.haze && !r.daylight && !r.sky && !r.aerial_perspective && !r.emitter_light);
    }

    /// `WTH-4` & `WTH-5`: `weather_badge` reads the active weather preset on shaded beauty panes,
    /// follows `scene.look` when `view.look` is `None`, and returns `None` on data-layer looks and
    /// non-`Shaded` draw styles.
    #[test]
    fn weather_badge_reads_preset_and_refuses_data_and_unshaded() {
        use cav_sim::weather::{WeatherPreset, WeatherSpec};

        let mut scene = SceneSpec::room();
        assert_eq!(weather_badge(&view(DrawStyle::Shaded, LookSpec::data()), &scene), None);

        let unvalidated_data_weather =
            view(DrawStyle::Shaded, LookSpec { weather: Some(WeatherSpec::fog()), ..LookSpec::data() });
        assert_eq!(ResolvedLook::of(&unvalidated_data_weather).weather, None);
        assert_eq!(weather_badge(&unvalidated_data_weather, &scene), None);

        for preset in WeatherPreset::ALL {
            let look = LookSpec { weather: Some(preset.spec()), ..LookSpec::beauty() };
            let shaded = view(DrawStyle::Shaded, look);
            let b = weather_badge(&shaded, &scene).expect("shaded beauty emits weather badge");
            assert!(b.contains(preset.name()), "badge `{b}` missing `{}`", preset.name());
            for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
                assert_eq!(weather_badge(&view(style, look), &scene), None, "{style:?}");
            }
        }

        let mut inherits = view(DrawStyle::Shaded, LookSpec::beauty());
        inherits.look = None;
        scene.look = LookSpec { weather: Some(WeatherSpec::hazy()), ..LookSpec::beauty() };
        assert!(
            weather_badge(&inherits, &scene)
                .expect("inherits scene weather")
                .contains(WeatherPreset::Hazy.name())
        );
    }

    #[test]
    fn emissive_quality_ladder_resolves_across_rungs_and_draw_styles() {
        for rung in EmissiveQuality::ALL {
            let look = LookSpec { emissive_quality: Some(rung), ..LookSpec::beauty() };
            let shaded = ResolvedLook::of(&view(DrawStyle::Shaded, look));
            assert_eq!(shaded.emissive_quality, rung);
            assert_eq!(shaded.emitter_light, rung.has_glow());
            assert_eq!(shaded.emissive_quality.has_light_volume(), rung.has_light_volume());
            for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
                let unshaded = ResolvedLook::of(&view(style, look));
                assert_eq!(unshaded.emissive_quality, EmissiveQuality::Off, "{style:?}");
                assert!(!unshaded.emitter_light, "{style:?}");
            }
        }
        // Backwards compat: emitter_light: true without emissive_quality resolves to LightVolume.
        let legacy = LookSpec { emitter_light: true, ..LookSpec::data() };
        let r = ResolvedLook::of(&view(DrawStyle::Shaded, legacy));
        assert_eq!(r.emissive_quality, EmissiveQuality::LightVolume);
        assert!(r.emitter_light);
    }

    #[test]
    fn sky_spec_resolves_solar_weather_cloud_rung_and_refuses_data_look() {
        use cav_sim::look::WhiteBalanceSpec;
        use cav_sim::weather::WeatherPreset;
        use cav_sim::{CloudRungSpec, SkySpec, TimeOfDayPreset};

        let unvalidated_data_sky = view(
            DrawStyle::Shaded,
            LookSpec {
                sky_spec: Some(SkySpec::from_presets(TimeOfDayPreset::Sunset, WeatherPreset::Storm)),
                ..LookSpec::data()
            },
        );
        let rd = ResolvedLook::of(&unvalidated_data_sky);
        assert_eq!(rd.sky_spec, None);
        assert_eq!(rd.solar, None);
        assert_eq!(rd.weather, None);

        let beauty_sky = SkySpec {
            cloud_rung: CloudRungSpec::Off,
            sun_glare: 0.04,
            white_balance: WhiteBalanceSpec::SunZenith,
            ..SkySpec::from_presets(TimeOfDayPreset::Sunset, WeatherPreset::Storm)
        };
        let r = ResolvedLook::of(&view(
            DrawStyle::Shaded,
            LookSpec { sky_spec: Some(beauty_sky), ..LookSpec::beauty() },
        ));
        assert_eq!(r.sky_spec, Some(beauty_sky));
        assert_eq!(r.weather.unwrap().preset, WeatherPreset::Storm);
        assert!(!r.clouds, "CloudRungSpec::Off disables clouds");
        assert!(r.solar.is_some());
        assert!((r.post.unwrap().bloom.sun_glare - 0.04).abs() < 1e-6);
        assert_eq!(r.post.unwrap().white_balance, WhiteBalanceSpec::SunZenith);

        // Selecting a non-Off `cloud_rung` on `sky_spec` activates `clouds` even if `look.clouds`
        // started `false`, and `sun_glare`/`white_balance` populate `post` even if `look.post` is `None`.
        let minimal_sky_look = LookSpec {
            daylight: true,
            sky: true,
            clouds: false,
            post: None,
            sky_spec: Some(SkySpec {
                cloud_rung: CloudRungSpec::C2,
                sun_glare: 0.05,
                white_balance: WhiteBalanceSpec::SunZenith,
                ..SkySpec::from_presets(TimeOfDayPreset::Morning, WeatherPreset::FairWeatherCumulus)
            }),
            ..LookSpec::data()
        };
        let rm = ResolvedLook::of(&view(DrawStyle::Shaded, minimal_sky_look));
        assert!(rm.clouds, "non-Off SkySpec cloud_rung enables clouds");
        let rp = rm.post.expect("SkySpec glare/wb populates ResolvedLook::post when look.post is None");
        assert!((rp.bloom.sun_glare - 0.05).abs() < 1e-6);
        assert_eq!(rp.white_balance, WhiteBalanceSpec::SunZenith);
    }

    #[test]
    fn sky_spec_overrides_existing_scene_solar_and_weather() {
        use cav_sim::weather::WeatherPreset;
        use cav_sim::{SkySpec, TimeOfDayPreset};

        let existing_solar = SolarSpec {
            sun_altitude_deg: 42.0,
            sun_azimuth_deg: 180.0,
            moon_enabled: false,
            moon_altitude_deg: -20.0,
            moon_azimuth_deg: 0.0,
            moon_phase_deg: 0.0,
        };
        let midnight = SkySpec::from_presets(TimeOfDayPreset::Midnight, WeatherPreset::Clear);
        let look = LookSpec { solar: Some(existing_solar), sky_spec: Some(midnight), ..LookSpec::beauty() };
        let resolved = ResolvedLook::of(&view(DrawStyle::Shaded, look));
        let expected_solar = midnight.to_solar_spec();
        assert_eq!(resolved.solar, Some(expected_solar));
        assert!(
            resolved.solar.unwrap().sun_altitude_deg < 0.0,
            "midnight sky_spec must override midday look.solar"
        );

        // When `preserve_solar` is set (e.g. weather-only edit seeded from a scene with `look.solar`),
        // `look.solar` is preserved instead of snapping to midday.
        let weather_only = SkySpec {
            preserve_solar: true,
            ..SkySpec::from_presets(TimeOfDayPreset::Midday, WeatherPreset::Overcast)
        };
        let preserved = ResolvedLook::of(&view(
            DrawStyle::Shaded,
            LookSpec { solar: Some(existing_solar), sky_spec: Some(weather_only), ..LookSpec::beauty() },
        ));
        assert_eq!(preserved.solar, Some(existing_solar));
        assert_eq!(preserved.weather.unwrap().preset, WeatherPreset::Overcast);
    }
}
