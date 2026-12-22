//! Headless egui tests for the `Sky` right-panel tab (`TASK-S21-41`, `SKY-2`, `SKY-4`).

use cav_app::headless::{context, run_frames};
use cav_app::outliner::RightTab;
use cav_app::{NoSurface, Shell};
use cav_engine::{Command, Engine};
use cav_sim::look::{LookSpec, WhiteBalanceSpec};
use cav_sim::weather::WeatherPreset;
use cav_sim::{CloudRungSpec, TimeOfDayPreset};
use egui::{Event, Modifiers, PointerButton, Pos2};

struct SkyRig {
    ctx: egui::Context,
    shell: Shell,
    clock: f64,
}

impl SkyRig {
    fn new() -> Self {
        let mut rig = Self { ctx: context(), shell: Shell::new(), clock: 0.0 };
        rig.frames(vec![vec![], vec![]]);
        rig
    }

    fn frames(&mut self, frames: Vec<Vec<Event>>) {
        run_frames(&self.ctx, &mut self.shell, &mut NoSurface, [1440, 900], &mut self.clock, frames);
    }

    fn button_pos(&self, name: &str) -> Pos2 {
        self.shell
            .layout()
            .buttons
            .iter()
            .find(|(label, _)| label == name)
            .unwrap_or_else(|| {
                let names: Vec<_> = self.shell.layout().buttons.iter().map(|(l, _)| l.as_str()).collect();
                panic!("button `{name}` not found in {names:?}")
            })
            .1
            .center()
    }

    fn click(&mut self, pos: Pos2) {
        let press = |pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        self.frames(vec![vec![Event::PointerMoved(pos)], vec![press(true)], vec![press(false)], vec![]]);
    }
}

#[test]
fn sky_panel_presets_route_through_engine_undo_and_refuse_data_look() {
    let mut rig = SkyRig::new();
    assert_eq!(rig.shell.right_tab, RightTab::Inspector);

    // Clicking the `Sky` tab button switches to `RightTab::Sky` (and `tab sky` also works).
    let tab_pos = rig.button_pos("tab Sky");
    rig.click(tab_pos);
    assert_eq!(rig.shell.right_tab, RightTab::Sky);
    rig.shell.run("tab inspector").unwrap();
    assert_eq!(rig.shell.right_tab, RightTab::Inspector);
    rig.shell.run("tab sky").unwrap();
    assert_eq!(rig.shell.right_tab, RightTab::Sky);
    rig.frames(vec![vec![]]);

    // Every registered target in the Sky tab meets the `theme::HIT` minimum target size.
    let least = cav_app::theme::HIT - 0.5;
    for (id, rect) in &rig.shell.layout().buttons {
        if id.starts_with("sky/") {
            assert!(
                rect.width() >= least && rect.height() >= least,
                "`{id}` target too small: {:.1} × {:.1}",
                rect.width(),
                rect.height()
            );
        }
    }

    // On the `Data` look, clicking disabled Sky preset buttons must leave `look` unchanged.
    assert!(rig.shell.engine.spec().look.is_data());
    let sunset_pos = rig.button_pos("sky/tod/sunset");
    rig.click(sunset_pos);
    assert_eq!(rig.shell.engine.spec().look, LookSpec::data());

    // Clicking `sky/enable-beauty` enables the beauty look through the engine.
    let enable_pos = rig.button_pos("sky/enable-beauty");
    rig.click(enable_pos);
    assert!(!rig.shell.engine.spec().look.is_data());

    // Now presets click cleanly through `Command::Set { path: "look.sky_spec", .. }`.
    for btn in ["sky/tod/sunset", "sky/weather/storm", "sky/clouds/dome", "sky/wb/sun_zenith"] {
        let pos = rig.button_pos(btn);
        rig.click(pos);
    }

    let sky = rig.shell.engine.spec().look.sky_spec.expect("sky_spec set by panel");
    assert_eq!(sky.tod, TimeOfDayPreset::Sunset);
    assert_eq!(sky.weather.preset, WeatherPreset::Storm);
    assert_eq!(sky.cloud_rung, CloudRungSpec::Dome);
    assert_eq!(sky.white_balance, WhiteBalanceSpec::SunZenith);

    // Every Sky edit recorded on `look.sky_spec` replays deterministically and supports undo.
    let sky_cmds: Vec<_> = rig
        .shell
        .engine
        .journal()
        .iter()
        .filter(|c| matches!(c, Command::Set { path, .. } if path == "look.sky_spec"))
        .collect();
    assert_eq!(sky_cmds.len(), 4);

    let replayed = Engine::replay(rig.shell.engine.journal()).expect("journal replay");
    assert_eq!(replayed.spec().look, rig.shell.engine.spec().look);

    rig.shell.run("undo").expect("undo last sky preset click");
    assert_eq!(rig.shell.engine.spec().look.sky_spec.unwrap().white_balance, WhiteBalanceSpec::None);

    // Preset click (`Midday`) followed by a slider drag produces TWO separate undo steps (never merges the
    // first drag frame into the previous preset click), and the multi-frame drag coalesces into one.
    rig.click(rig.button_pos("sky/tod/midday"));
    let pre_drag_sky = rig.shell.engine.spec().look.sky_spec.unwrap();
    assert_eq!(pre_drag_sky.tod, TimeOfDayPreset::Midday);

    let slider_rect =
        rig.shell.layout().buttons.iter().find(|(name, _)| name == "sky/glare").expect("sky/glare rect").1;
    let start = Pos2::new(slider_rect.left() + 4.0, slider_rect.center().y);
    let mid = Pos2::new(slider_rect.center().x, slider_rect.center().y);
    let end = Pos2::new(slider_rect.right() - 4.0, slider_rect.center().y);
    let btn = |pos, pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    rig.frames(vec![
        vec![Event::PointerMoved(start)],
        vec![btn(start, true)],
        vec![Event::PointerMoved(mid)],
        vec![Event::PointerMoved(end)],
        vec![btn(end, false)],
        vec![],
    ]);

    let dragged_glare = rig.shell.engine.spec().look.sky_spec.unwrap().sun_glare;
    assert!(
        (dragged_glare - pre_drag_sky.sun_glare).abs() > 0.01,
        "dragging sky/glare must move sun_glare (before={}, after={dragged_glare})",
        pre_drag_sky.sun_glare
    );

    // Undo #1 takes back ONLY the entire coalesced glare drag, restoring `Midday` with prior glare.
    rig.shell.run("undo").expect("undo dragged glare");
    assert_eq!(rig.shell.engine.spec().look.sky_spec, Some(pre_drag_sky));
    // Undo #2 takes back the `Midday` preset click, restoring `Sunset`.
    rig.shell.run("undo").expect("undo Midday click");
    assert_eq!(rig.shell.engine.spec().look.sky_spec.unwrap().tod, TimeOfDayPreset::Sunset);
}

#[test]
fn weather_only_sky_edit_preserves_scene_solar_while_tod_edit_overrides_it() {
    let mut rig = SkyRig::new();
    rig.shell.run("load lighting-plaza").unwrap();
    rig.shell.run("tab sky").unwrap();
    rig.frames(vec![vec![], vec![]]);

    let initial_solar = rig.shell.engine.spec().look.solar.expect("lighting-plaza defines look.solar");
    assert!((initial_solar.sun_altitude_deg - (-14.0)).abs() < 1e-4);

    // Clicking Weather (`Overcast`) in the Sky panel updates weather while preserving `-14°` night solar.
    let overcast_pos = rig.button_pos("sky/weather/overcast");
    rig.click(overcast_pos);
    let after_panel_weather = cav_render::look::ResolvedLook::of(&cav_render::look::with_scene_look(
        rig.shell.engine.view(0),
        rig.shell.engine.spec(),
    ));
    assert_eq!(after_panel_weather.weather.unwrap().preset, WeatherPreset::Overcast);
    assert_eq!(after_panel_weather.solar, Some(initial_solar));

    // Console weather-only command (`sky hazy`) also preserves `-14°` night solar.
    rig.shell.run("sky hazy").unwrap();
    let after_console_weather = cav_render::look::ResolvedLook::of(&cav_render::look::with_scene_look(
        rig.shell.engine.view(0),
        rig.shell.engine.spec(),
    ));
    assert_eq!(after_console_weather.weather.unwrap().preset, WeatherPreset::Hazy);
    assert_eq!(after_console_weather.solar, Some(initial_solar));

    // Explicitly choosing Midday (`sky midday`) overrides `lighting-plaza`'s `-14°` `look.solar`.
    rig.shell.run("sky midday").unwrap();
    let after_midday = cav_render::look::ResolvedLook::of(&cav_render::look::with_scene_look(
        rig.shell.engine.view(0),
        rig.shell.engine.spec(),
    ));
    assert!(
        after_midday.solar.unwrap().sun_altitude_deg > 20.0,
        "explicit `sky midday` must override scene `look.solar`: {:?}",
        after_midday.solar
    );
}

#[test]
fn sky_panel_visibility_and_height_fog_controls_emit_commands_and_respect_data_look() {
    let mut rig = SkyRig::new();
    rig.shell.run("tab sky").unwrap();
    rig.frames(vec![vec![]]);

    // Data look refuses fog toggle and visibility slider edits.
    assert!(rig.shell.engine.spec().look.is_data());
    let fog_toggle_pos = rig.button_pos("sky/fog/toggle");
    rig.click(fog_toggle_pos);
    assert_eq!(rig.shell.engine.spec().look, LookSpec::data());

    // Switch to beauty look, then toggle Vertical height fog on.
    rig.click(rig.button_pos("sky/enable-beauty"));
    assert!(!rig.shell.engine.spec().look.is_data());

    let fog_toggle_pos = rig.button_pos("sky/fog/toggle");
    rig.click(fog_toggle_pos);
    let after_toggle = rig.shell.engine.spec().look.sky_spec.expect("sky_spec set");
    assert!(after_toggle.weather.height_fog.is_some());

    // Height-fog sliders are now visible and meet HIT size; dragging visibility slider edits
    // `weather.visibility_m` via `Command::Set { path: "look.sky_spec", .. }`.
    let vis_rect = rig
        .shell
        .layout()
        .buttons
        .iter()
        .find(|(name, _)| name == "sky/fog/visibility")
        .expect("sky/fog/visibility rect")
        .1;
    let start = Pos2::new(vis_rect.right() - 6.0, vis_rect.center().y);
    let end = Pos2::new(vis_rect.left() + 6.0, vis_rect.center().y);
    let btn = |pos, pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    rig.frames(vec![
        vec![Event::PointerMoved(start)],
        vec![btn(start, true)],
        vec![Event::PointerMoved(end)],
        vec![btn(end, false)],
        vec![],
    ]);

    let after_vis = rig.shell.engine.spec().look.sky_spec.unwrap();
    assert!(
        after_vis.weather.visibility_m < after_toggle.weather.visibility_m,
        "dragging sky/fog/visibility left must reduce visibility_m (before={}, after={})",
        after_toggle.weather.visibility_m,
        after_vis.weather.visibility_m
    );

    // Dragging `sky/fog/base_alt` edits `height_fog.base_altitude_m`.
    let base_rect = rig
        .shell
        .layout()
        .buttons
        .iter()
        .find(|(name, _)| name == "sky/fog/base_alt")
        .expect("sky/fog/base_alt rect")
        .1;
    let b_start = base_rect.center();
    let b_end = Pos2::new(base_rect.right() - 4.0, base_rect.center().y);
    rig.frames(vec![
        vec![Event::PointerMoved(b_start)],
        vec![btn(b_start, true)],
        vec![Event::PointerMoved(b_end)],
        vec![btn(b_end, false)],
        vec![],
    ]);
    let after_base = rig.shell.engine.spec().look.sky_spec.unwrap();
    assert!(
        after_base.weather.height_fog.unwrap().base_altitude_m > 10.0,
        "dragging sky/fog/base_alt right must raise base_altitude_m, got {:?}",
        after_base.weather.height_fog
    );

    // Undo restores prior visibility & fog toggle cleanly (back to initial `None` sky_spec).
    rig.shell.run("undo").expect("undo base_alt");
    rig.shell.run("undo").expect("undo visibility");
    rig.shell.run("undo").expect("undo fog toggle");
    assert_eq!(rig.shell.engine.spec().look.sky_spec, None);
}
