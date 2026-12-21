//! Engine tests for `SkySpec` console commands, single-path `Command::Set`, undo/redo,
//! journal replay, and `Data` look refusal (`TASK-S21-41`, `SKY-2`, `SKY-4`).

use cav_engine::{Command, Engine};
use cav_sim::look::{LookError, LookSpec, WhiteBalanceSpec};
use cav_sim::weather::WeatherPreset;
use cav_sim::{CloudRungSpec, SkySpec, TimeOfDayPreset};

#[test]
fn data_look_refuses_sky_spec_commands_and_console_lines_unchanged() {
    let mut engine = Engine::new();
    assert!(engine.spec().look.is_data());

    // Direct `Command::Set` on `look.sky_spec` refuses with the `SkyOnDataLook` message.
    let val = serde_json::to_value(SkySpec::default()).expect("SkySpec JSON");
    let err = engine.apply(Command::set("look.sky_spec", val)).expect_err("data look must refuse sky_spec");
    let want_frag = LookError::SkyOnDataLook.to_string();
    assert!(err.contains("look.sky_spec") && err.contains(&want_frag), "unexpected error: {err}");
    assert_eq!(engine.spec().look, LookSpec::data());

    // Sub-path edits (`set look.sky_spec.sun_glare ...`) on a Data look also refuse with `SkyOnDataLook`.
    let sub_err = engine
        .apply(Command::set("look.sky_spec.sun_glare", serde_json::json!(0.02)))
        .expect_err("data look must refuse look.sky_spec.sun_glare");
    assert!(sub_err.contains("look.sky_spec") && sub_err.contains(&want_frag), "unexpected error: {sub_err}");
    assert_eq!(engine.spec().look, LookSpec::data());

    // Console shortcuts also compile to `Command::Set` and are refused identically.
    for line in [
        "sky sunset",
        "sky weather storm",
        "sky clouds dome",
        "sky utc 2026-06-21 15:30:00",
        "sky site 40.0 -74.0 15.0",
        "sky glare 0.02",
        "sky wb sun_zenith",
        "sky reset",
    ] {
        let why = engine.run_line(line).expect_err(&format!("`{line}` must be refused on data look"));
        assert!(why.contains("look.sky_spec"), "`{line}` refused with: {why}");
        assert_eq!(engine.spec().look, LookSpec::data());
    }
}

#[test]
fn sky_console_commands_route_through_command_set_undo_redo_and_replay() {
    let mut engine = Engine::new();
    let beauty_json = serde_json::to_string(&LookSpec::beauty()).expect("beauty JSON");
    engine.run_line(&format!("set look {beauty_json}")).expect("enable beauty look");
    assert_eq!(engine.spec().look.sky_spec, None);

    engine.run_line("sky sunset").expect("sky sunset");
    let after_sunset = engine.spec().look.sky_spec.expect("sky_spec set");
    assert_eq!(after_sunset.tod, TimeOfDayPreset::Sunset);
    assert_eq!(after_sunset.time.hour, 18);

    engine.run_line("sky weather storm").expect("sky storm");
    engine.run_line("sky clouds dome").expect("sky dome");
    engine.run_line("sky utc 2025-12-21 08:15:30").expect("sky utc");
    engine.run_line("sky site 48.8566 2.3522 35.0").expect("sky site");
    engine.run_line("sky glare 0.025").expect("sky glare");
    engine.run_line("sky wb sun_zenith").expect("sky wb");

    let final_sky = engine.spec().look.sky_spec.expect("sky_spec populated");
    assert_eq!(final_sky.tod, TimeOfDayPreset::Custom);
    assert_eq!(final_sky.date.year, 2025);
    assert_eq!(final_sky.date.month, 12);
    assert_eq!(final_sky.date.day, 21);
    assert_eq!(final_sky.time.hour, 8);
    assert_eq!(final_sky.time.minute, 15);
    assert!((final_sky.time.second - 30.0).abs() < 1e-12);
    assert!((final_sky.site.latitude_deg - 48.8566).abs() < 1e-9);
    assert!((final_sky.site.longitude_deg - 2.3522).abs() < 1e-9);
    assert!((final_sky.site.elevation_m - 35.0).abs() < 1e-9);
    assert_eq!(final_sky.weather.preset, WeatherPreset::Storm);
    assert_eq!(final_sky.cloud_rung, CloudRungSpec::Dome);
    assert!((final_sky.sun_glare - 0.025).abs() < 1e-6);
    assert_eq!(final_sky.white_balance, WhiteBalanceSpec::SunZenith);

    // Every sky edit recorded strictly as `Command::Set { path: "look.sky_spec", .. }`.
    let sky_cmds: Vec<_> = engine
        .journal()
        .iter()
        .filter(|c| matches!(c, Command::Set { path, .. } if path == "look.sky_spec"))
        .collect();
    assert_eq!(sky_cmds.len(), 7);

    // Replay restores the exact final look & SkySpec.
    let replayed = Engine::replay(engine.journal()).expect("journal replay");
    assert_eq!(replayed.spec().look, engine.spec().look);

    // Undo & redo round-trip cleanly.
    engine.run_line("undo").expect("undo wb");
    assert_eq!(engine.spec().look.sky_spec.unwrap().white_balance, WhiteBalanceSpec::None);
    engine.run_line("redo").expect("redo wb");
    assert_eq!(engine.spec().look.sky_spec.unwrap().white_balance, WhiteBalanceSpec::SunZenith);

    engine.run_line("sky off").expect("sky off");
    assert_eq!(engine.spec().look.sky_spec, None);
    engine.run_line("undo").expect("undo sky off");
    assert_eq!(engine.spec().look.sky_spec, Some(final_sky));
}

#[test]
fn continuous_sky_glare_drag_coalesces_into_one_undo_step() {
    let mut engine = Engine::new();
    engine.run_line("set look.daylight true").expect("enable beauty layer");
    engine.run_line("sky midday").expect("seed sky_spec");

    let mut s1 = engine.spec().look.sky_spec.unwrap();
    s1.sun_glare = 0.01;
    let mut s2 = s1;
    s2.sun_glare = 0.04;
    let mut s3 = s2;
    s3.sun_glare = 0.08;

    engine
        .apply(Command::Set {
            path: "look.sky_spec".into(),
            value: serde_json::to_value(s1).unwrap(),
            continues: false,
        })
        .unwrap();
    engine
        .apply(Command::Set {
            path: "look.sky_spec".into(),
            value: serde_json::to_value(s2).unwrap(),
            continues: true,
        })
        .unwrap();
    engine
        .apply(Command::Set {
            path: "look.sky_spec".into(),
            value: serde_json::to_value(s3).unwrap(),
            continues: true,
        })
        .unwrap();
    assert!((engine.spec().look.sky_spec.unwrap().sun_glare - 0.08).abs() < 1e-6);

    // One undo returns directly to the value before the drag started (`DEFAULT_SUN_GLARE`).
    engine.run_line("undo").unwrap();
    assert!((engine.spec().look.sky_spec.unwrap().sun_glare - cav_sim::look::DEFAULT_SUN_GLARE).abs() < 1e-6);
}
