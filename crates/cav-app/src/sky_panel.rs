//! The Sky & Weather tab of the right-hand panel (`TASK-S21-41`, `docs/research/atmosphere.md`
//! §10).
//!
//! Works identically on native desktop and `wasm32` web builds. Holds no scene state of its own:
//! every preset button, UTC date/time edit, site coordinate edit, weather preset, cloud rung,
//! sun-glare drag, and white-balance selection issues [`cav_engine::Command::Set`] on
//! `"look.sky_spec"`, giving full undo/redo, console symmetry, and journal replay. When the
//! active scene or pane is on the `Data` look, the panel displays the refusal status and disables
//! sky edits (enforcing `LookError::SkyOnDataLook`).

use cav_engine::Command;
use cav_sim::look::{LookSpec, MAX_BLOOM_STRENGTH, WhiteBalanceSpec};
use cav_sim::weather::{HeightFogSpec, WeatherPreset};
use cav_sim::{CloudRungSpec, SkySpec, TimeOfDayPreset};
use egui::{Color32, RichText, Stroke, vec2};

use crate::Shell;
use crate::keyboard::Kind;
use crate::theme;

const DRAG_DATE_TIME: &str = "sky_panel/date_time";
const DRAG_SITE: &str = "sky_panel/site";
const DRAG_GLARE: &str = "sky_panel/glare";
const DRAG_VISIBILITY: &str = "sky_panel/visibility";
const DRAG_HEIGHT_FOG: &str = "sky_panel/height_fog";

fn sky_seed(look: &LookSpec) -> SkySpec {
    SkySpec::seed_from_look(look)
}

fn commit_sky(shell: &mut Shell, next: SkySpec, continues: bool) {
    if next.validate("look.sky_spec").is_err() {
        return;
    }
    let value = serde_json::to_value(next).expect("SkySpec serialises to JSON");
    shell.apply(Command::Set { path: "look.sky_spec".into(), value, continues });
}

fn apply_continuous_edit(
    shell: &mut Shell,
    key: &str,
    next: SkySpec,
    changed: bool,
    dragged: bool,
    stopped: bool,
) {
    if changed {
        let continues = dragged && shell.editing.as_deref() == Some(key);
        if dragged && !continues {
            shell.editing = Some(key.to_owned());
        } else if !dragged {
            shell.editing = None;
        }
        commit_sky(shell, next, continues);
    }
    if stopped && shell.editing.as_deref() == Some(key) {
        shell.editing = None;
    }
}

fn preset_button(
    shell: &mut Shell,
    ui: &mut egui::Ui,
    id: &str,
    label: &str,
    active: bool,
    enabled: bool,
) -> bool {
    let mut btn =
        egui::Button::new(RichText::new(label).size(theme::BODY_PT)).min_size(vec2(58.0, theme::HIT));
    if active {
        btn = btn.fill(theme::SELECTION).stroke(Stroke::new(1.0, theme::SELECTION_EDGE));
    }
    let response = ui.add_enabled(enabled, btn);
    shell.register("inspector", id, label, Kind::Button, response.rect);
    shell.layout.buttons.push((id.to_owned(), response.rect));
    enabled && (response.clicked() || shell.take_click(id))
}

fn section_heading(ui: &mut egui::Ui, title: &str) {
    ui.add_space(theme::GRID);
    ui.label(RichText::new(title).size(theme::SMALL_PT).color(theme::WEAK));
}

/// Draws the Sky & Weather controls inside the `Sky` right-panel tab.
pub fn draw(shell: &mut Shell, ui: &mut egui::Ui) {
    theme::dense(ui, 0.0);
    let scene_look = shell.engine.spec().look;
    let effective_look = shell.engine.view(shell.engine.active_pane()).effective_look(shell.engine.spec());
    let refused_by_data = scene_look.is_data_layers() || effective_look.is_data_layers();
    let enabled = !refused_by_data;
    let current = sky_seed(&effective_look);

    if refused_by_data {
        egui::Frame::new()
            .fill(Color32::from_rgb(0x30, 0x22, 0x1e))
            .stroke(Stroke::new(1.0, theme::WARN))
            .corner_radius(3.0)
            .inner_margin(theme::GRID as i8)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(
                    RichText::new("Data look refuses sky edits")
                        .size(theme::BODY_PT)
                        .color(theme::WARN),
                )
                .on_hover_text(
                    "Data looks enforce LookError::SkyOnDataLook so colour maps stay exact. Switch to beauty look first.",
                );
                ui.add_space(theme::GRID * 0.5);
                let fix_id = "sky/enable-beauty";
                let btn = egui::Button::new("Enable beauty look").min_size(vec2(132.0, theme::HIT));
                let response = ui.add(btn);
                shell.register("inspector", fix_id, "Enable beauty look", Kind::Button, response.rect);
                shell.layout.buttons.push((fix_id.to_owned(), response.rect));
                if response.clicked() || shell.take_click(fix_id) {
                    shell.editing = None;
                    if scene_look.is_data_layers() {
                        let beauty = serde_json::to_value(LookSpec::beauty()).expect("LookSpec JSON");
                        shell.apply(Command::set("look", beauty));
                    } else {
                        let _ = shell.run("lighting scene");
                    }
                }
            });
    }

    let mut edited = current;
    let mut discrete_commit = false;

    section_heading(ui, "Time of day");
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(theme::GRID, theme::GRID);
        for tod in TimeOfDayPreset::ALL {
            let active = current.tod == tod;
            let id = format!("sky/tod/{}", tod.name());
            if preset_button(shell, ui, &id, tod.label(), active, enabled) {
                edited = current.with_tod(tod);
                discrete_commit = true;
            }
        }
    });

    section_heading(ui, "UTC date & time");
    let mut year = current.date.year;
    let mut month = current.date.month;
    let mut day = current.date.day;
    let mut hour = current.time.hour;
    let mut minute = current.time.minute;
    let mut second = current.time.second;

    let mut dt_changed = false;
    let mut dt_dragged = false;
    let mut dt_stopped = false;
    ui.add_enabled_ui(enabled, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Date").size(theme::BODY_PT).color(theme::TEXT));
            let ry = ui.add(egui::DragValue::new(&mut year).range(-4000..=4000).speed(0.2));
            let rm = ui.add(egui::DragValue::new(&mut month).range(1..=12).speed(0.1));
            let max_day = i32::from(cav_sim::sky::days_in_month(year, month).max(1));
            let rd = ui.add(egui::DragValue::new(&mut day).range(1..=max_day).speed(0.1));
            for r in [&ry, &rm, &rd] {
                dt_changed |= r.changed();
                dt_dragged |= r.dragged();
                dt_stopped |= r.drag_stopped() || r.lost_focus();
            }
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("UTC").size(theme::BODY_PT).color(theme::TEXT));
            let rh = ui.add(egui::DragValue::new(&mut hour).range(0..=23).speed(0.1).suffix(" h"));
            let rmin = ui.add(egui::DragValue::new(&mut minute).range(0..=59).speed(0.2).suffix(" m"));
            let rsec = ui.add(
                egui::DragValue::new(&mut second).range(0.0..=59.9).speed(0.2).max_decimals(1).suffix(" s"),
            );
            for r in [&rh, &rmin, &rsec] {
                dt_changed |= r.changed();
                dt_dragged |= r.dragged();
                dt_stopped |= r.drag_stopped() || r.lost_focus();
            }
        });
    });
    if dt_changed {
        let clamped_day = day.min(cav_sim::sky::days_in_month(year, month).max(1));
        edited.tod = TimeOfDayPreset::Custom;
        edited.date = cav_sim::SkyDateSpec { year, month, day: clamped_day };
        edited.time = cav_sim::SkyTimeSpec { hour, minute, second };
        edited.preserve_solar = false;
    }

    section_heading(ui, "Site");
    let mut lat = current.site.latitude_deg;
    let mut lon = current.site.longitude_deg;
    let mut elev = current.site.elevation_m;
    let mut site_changed = false;
    let mut site_dragged = false;
    let mut site_stopped = false;
    ui.add_enabled_ui(enabled, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Lat / Lon").size(theme::BODY_PT).color(theme::TEXT));
            let rlat = ui.add(
                egui::DragValue::new(&mut lat).range(-90.0..=90.0).speed(0.2).max_decimals(2).suffix("°"),
            );
            let rlon = ui.add(
                egui::DragValue::new(&mut lon).range(-180.0..=180.0).speed(0.2).max_decimals(2).suffix("°"),
            );
            for r in [&rlat, &rlon] {
                site_changed |= r.changed();
                site_dragged |= r.dragged();
                site_stopped |= r.drag_stopped() || r.lost_focus();
            }
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Elevation").size(theme::BODY_PT).color(theme::TEXT));
            let rel = ui.add(
                egui::DragValue::new(&mut elev)
                    .range(-500.0..=100_000.0)
                    .speed(1.0)
                    .max_decimals(0)
                    .suffix(" m"),
            );
            site_changed |= rel.changed();
            site_dragged |= rel.dragged();
            site_stopped |= rel.drag_stopped() || rel.lost_focus();
        });
    });
    if site_changed {
        edited.site = cav_sim::SiteSpec { latitude_deg: lat, longitude_deg: lon, elevation_m: elev };
        edited.preserve_solar = false;
    }

    section_heading(ui, "Weather");
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(theme::GRID, theme::GRID);
        for preset in WeatherPreset::ALL {
            let active = current.weather.preset == preset;
            let short = match preset {
                WeatherPreset::FairWeatherCumulus => "Cumulus",
                WeatherPreset::Clear => "Clear",
                WeatherPreset::Hazy => "Hazy",
                WeatherPreset::Overcast => "Overcast",
                WeatherPreset::Fog => "Fog",
                WeatherPreset::Storm => "Storm",
            };
            let id = format!("sky/weather/{}", short.to_ascii_lowercase());
            if preset_button(shell, ui, &id, short, active, enabled) {
                edited = current.with_weather_preset(preset);
                discrete_commit = true;
            }
        }
    });

    section_heading(ui, "Cloud rung");
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(theme::GRID, theme::GRID);
        for rung in CloudRungSpec::ALL {
            let active = current.cloud_rung == rung;
            let id = format!("sky/clouds/{}", rung.name());
            if preset_button(shell, ui, &id, rung.label(), active, enabled) {
                edited.cloud_rung = rung;
                discrete_commit = true;
            }
        }
    });

    section_heading(ui, "Atmosphere & fog");
    let mut vis_m = current.weather.visibility_m;
    let mut vis_changed = false;
    let mut vis_dragged = false;
    let mut vis_stopped = false;
    ui.add_enabled_ui(enabled, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Visibility").size(theme::BODY_PT).color(theme::TEXT));
            let rv = ui.add(
                egui::Slider::new(&mut vis_m, 100.0..=100_000.0)
                    .logarithmic(true)
                    .clamping(egui::SliderClamping::Never)
                    .max_decimals(0)
                    .suffix(" m"),
            );
            shell.register("inspector", "sky/fog/visibility", "Visibility", Kind::Button, rv.rect);
            shell.layout.buttons.push(("sky/fog/visibility".to_owned(), rv.rect));
            vis_changed |= rv.changed();
            vis_dragged |= rv.dragged();
            vis_stopped |= rv.drag_stopped() || rv.lost_focus();
        });
    });
    if vis_changed {
        edited.weather.visibility_m =
            vis_m.clamp(cav_sim::atmosphere::MIN_VISIBILITY_M, cav_sim::atmosphere::MAX_VISIBILITY_M);
    }

    let mut fog_on = current.weather.height_fog.is_some();
    let fog_resp = ui.add_enabled(enabled, egui::Checkbox::new(&mut fog_on, "Vertical height fog"));
    shell.register("inspector", "sky/fog/toggle", "Vertical height fog", Kind::Button, fog_resp.rect);
    shell.layout.buttons.push(("sky/fog/toggle".to_owned(), fog_resp.rect));
    if enabled && (fog_resp.changed() || shell.take_click("sky/fog/toggle")) {
        let next_on = if fog_resp.changed() { fog_on } else { current.weather.height_fog.is_none() };
        edited.weather.height_fog = if next_on { Some(HeightFogSpec::default()) } else { None };
        discrete_commit = true;
    }

    let mut hf_changed = false;
    let mut hf_dragged = false;
    let mut hf_stopped = false;
    if let Some(mut hf) = current.weather.height_fog {
        ui.add_enabled_ui(enabled, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Fog vis").size(theme::BODY_PT).color(theme::TEXT));
                let r = ui.add(
                    egui::Slider::new(&mut hf.visibility_m, 50.0..=20_000.0)
                        .logarithmic(true)
                        .clamping(egui::SliderClamping::Never)
                        .max_decimals(0)
                        .suffix(" m"),
                );
                shell.register("inspector", "sky/fog/fog_vis", "Fog visibility", Kind::Button, r.rect);
                shell.layout.buttons.push(("sky/fog/fog_vis".to_owned(), r.rect));
                hf_changed |= r.changed();
                hf_dragged |= r.dragged();
                hf_stopped |= r.drag_stopped() || r.lost_focus();
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Base alt").size(theme::BODY_PT).color(theme::TEXT));
                let r = ui.add(
                    egui::Slider::new(&mut hf.base_altitude_m, -100.0..=500.0)
                        .clamping(egui::SliderClamping::Never)
                        .max_decimals(0)
                        .suffix(" m"),
                );
                shell.register("inspector", "sky/fog/base_alt", "Base altitude", Kind::Button, r.rect);
                shell.layout.buttons.push(("sky/fog/base_alt".to_owned(), r.rect));
                hf_changed |= r.changed();
                hf_dragged |= r.dragged();
                hf_stopped |= r.drag_stopped() || r.lost_focus();
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Scale H").size(theme::BODY_PT).color(theme::TEXT));
                let r = ui.add(
                    egui::Slider::new(&mut hf.height_scale_m, 5.0..=500.0)
                        .logarithmic(true)
                        .clamping(egui::SliderClamping::Never)
                        .max_decimals(0)
                        .suffix(" m"),
                );
                shell.register("inspector", "sky/fog/scale_h", "Scale height", Kind::Button, r.rect);
                shell.layout.buttons.push(("sky/fog/scale_h".to_owned(), r.rect));
                hf_changed |= r.changed();
                hf_dragged |= r.dragged();
                hf_stopped |= r.drag_stopped() || r.lost_focus();
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Max opacity").size(theme::BODY_PT).color(theme::TEXT));
                let r = ui.add(
                    egui::Slider::new(&mut hf.max_opacity, 0.0..=1.0)
                        .clamping(egui::SliderClamping::Never)
                        .fixed_decimals(2),
                );
                shell.register("inspector", "sky/fog/max_opacity", "Max opacity", Kind::Button, r.rect);
                shell.layout.buttons.push(("sky/fog/max_opacity".to_owned(), r.rect));
                hf_changed |= r.changed();
                hf_dragged |= r.dragged();
                hf_stopped |= r.drag_stopped() || r.lost_focus();
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("In-scatter").size(theme::BODY_PT).color(theme::TEXT));
                let r = ui.add(
                    egui::Slider::new(&mut hf.sun_inscatter, 0.0..=1.0)
                        .clamping(egui::SliderClamping::Never)
                        .fixed_decimals(2),
                );
                shell.register("inspector", "sky/fog/inscatter", "Sun in-scatter", Kind::Button, r.rect);
                shell.layout.buttons.push(("sky/fog/inscatter".to_owned(), r.rect));
                hf_changed |= r.changed();
                hf_dragged |= r.dragged();
                hf_stopped |= r.drag_stopped() || r.lost_focus();
            });
        });
        if hf_changed {
            hf.visibility_m = hf.visibility_m.clamp(
                cav_sim::weather::MIN_HEIGHT_FOG_VISIBILITY_M,
                cav_sim::weather::MAX_HEIGHT_FOG_VISIBILITY_M,
            );
            hf.base_altitude_m = hf.base_altitude_m.clamp(
                cav_sim::weather::MIN_HEIGHT_FOG_BASE_ALTITUDE_M,
                cav_sim::weather::MAX_HEIGHT_FOG_BASE_ALTITUDE_M,
            );
            hf.height_scale_m = hf.height_scale_m.clamp(
                cav_sim::weather::MIN_HEIGHT_FOG_SCALE_HEIGHT_M,
                cav_sim::weather::MAX_HEIGHT_FOG_SCALE_HEIGHT_M,
            );
            hf.max_opacity = hf.max_opacity.clamp(0.0, 1.0);
            hf.sun_inscatter = hf.sun_inscatter.clamp(0.0, 1.0);
            edited.weather.height_fog = Some(hf);
        }
    }

    section_heading(ui, "Post & white balance");
    let mut glare = current.sun_glare;
    let mut glare_changed = false;
    let mut glare_dragged = false;
    let mut glare_stopped = false;
    ui.add_enabled_ui(enabled, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Sun glare").size(theme::BODY_PT).color(theme::TEXT));
            let rg = ui.add(
                egui::Slider::new(&mut glare, 0.0..=MAX_BLOOM_STRENGTH).fixed_decimals(3).show_value(true),
            );
            shell.layout.buttons.push(("sky/glare".to_owned(), rg.rect));
            glare_changed |= rg.changed();
            glare_dragged |= rg.dragged();
            glare_stopped |= rg.drag_stopped() || rg.lost_focus();
        });
    });
    if glare_changed {
        edited.sun_glare = glare;
    }

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = vec2(theme::GRID, theme::GRID);
        for (wb, label) in [(WhiteBalanceSpec::None, "No WB"), (WhiteBalanceSpec::SunZenith, "Daylight WB")] {
            let active = current.white_balance == wb;
            let id = format!("sky/wb/{}", wb.name());
            if preset_button(shell, ui, &id, label, active, enabled) {
                edited.white_balance = wb;
                discrete_commit = true;
            }
        }
    });

    section_heading(ui, "Ephemeris");
    let sky_state = edited.sky_state();
    let (sun_alt, sun_az, moon_alt) = if edited.preserve_solar
        && let Some(sol) = effective_look.solar
    {
        (f64::from(sol.sun_altitude_deg), f64::from(sol.sun_azimuth_deg), f64::from(sol.moon_altitude_deg))
    } else {
        (sky_state.sun.altitude_deg, sky_state.sun.azimuth_deg, sky_state.moon.position.altitude_deg)
    };
    let info_rows = [
        ("Sun", format!("{sun_alt:+.1}° alt, {sun_az:.0}° az")),
        ("Moon", format!("{moon_alt:+.1}° alt ({:.0}% lit)", sky_state.moon.illuminated_fraction * 100.0)),
        ("Visibility", format!("{:.0} m", edited.weather.visibility_m)),
    ];
    crate::inspector::info_rows(shell, ui, &info_rows);

    if enabled {
        if discrete_commit {
            shell.editing = None;
            commit_sky(shell, edited, false);
        } else {
            apply_continuous_edit(shell, DRAG_DATE_TIME, edited, dt_changed, dt_dragged, dt_stopped);
            apply_continuous_edit(shell, DRAG_SITE, edited, site_changed, site_dragged, site_stopped);
            apply_continuous_edit(shell, DRAG_VISIBILITY, edited, vis_changed, vis_dragged, vis_stopped);
            apply_continuous_edit(shell, DRAG_HEIGHT_FOG, edited, hf_changed, hf_dragged, hf_stopped);
            apply_continuous_edit(shell, DRAG_GLARE, edited, glare_changed, glare_dragged, glare_stopped);
        }
    }
}
