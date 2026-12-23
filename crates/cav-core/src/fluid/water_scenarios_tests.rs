//! Verification suite for `TASK-S10-04`: tanks (slosh and fill), Martin & Moyce (1952)
//! dam break, coupled floating & passing boats, steady `3600 s` & transient river, and
//! continuity-thinning waterfall stand-in (`WS1`–`WS6`).

use std::time::Instant;

use super::water_scenarios::{
    BoatScenarioReport, DamBreakReport, RiverLevelChangeReport, SteadyRiverReport, TankFillReport,
    TankSloshReport, WaterScenarioControl, WaterfallReport, run_boat_floating_and_passing,
    run_dam_break_martin_moyce, run_pressure_driven_channel, run_river_level_change, run_steady_river,
    run_steady_river_at_stage, run_steady_river_pressure_outlet, run_steady_river_pressure_outlet_at_stage,
    run_tank_fill, run_tank_slosh, run_waterfall_stand_in,
};

fn check_ws1() -> (TankSloshReport, TankFillReport, f64, f64) {
    let slosh = run_tank_slosh(WaterScenarioControl::None);
    assert!(slosh.freq_rel_err <= 0.01, "WS1 slosh freq err {:.4} > 1%", slosh.freq_rel_err);
    assert!(
        slosh.odd_symmetry_err <= 1e-12,
        "WS1 slosh odd symmetry err {:.3e} > 1e-12",
        slosh.odd_symmetry_err
    );
    assert!(
        slosh.ledger_rel_remainder <= 1e-13,
        "WS1 slosh ledger remainder {:.3e} > 1e-13",
        slosh.ledger_rel_remainder
    );

    let slosh_half = run_tank_slosh(WaterScenarioControl::DepthHalvedControl);
    let depth_shift =
        (slosh_half.omega_meas_rad_s - slosh.omega_theory_rad_s).abs() / slosh.omega_theory_rad_s;
    assert!(depth_shift > 0.05, "WS1 DepthHalvedControl shift {depth_shift:.4} <= 5%");

    let fill = run_tank_fill(WaterScenarioControl::None);
    assert!(fill.steps >= 40, "WS1 fill steps {} < 40", fill.steps);
    assert!(fill.delta_z_rel_err <= 0.01, "WS1 fill delta_z rel err {:.4} > 1%", fill.delta_z_rel_err);
    let fill_rem = fill.ledger.relative_remainder();
    assert!(fill_rem <= 1e-12, "WS1 fill ledger remainder {fill_rem:.3e} > 1e-12");
    assert!(fill.phase_rel_err <= 2e-3, "WS1 fill phase rel err {:.3e} > 2e-3", fill.phase_rel_err);

    let fill_bouss = run_tank_fill(WaterScenarioControl::BoussinesqOnlyControl);
    assert!(
        fill_bouss.phase_rel_err > 0.90,
        "WS1 BoussinesqOnlyControl err {:.4} <= 90%",
        fill_bouss.phase_rel_err
    );

    (slosh, fill, depth_shift, fill_bouss.phase_rel_err)
}

#[test]
fn ws1_tank_slosh_and_open_patch_fill() {
    let (slosh, fill, depth_shift, bouss_err) = check_ws1();
    eprintln!(
        "WS1: slosh_freq_err={:.4}, odd_sym={:.3e}, slosh_rem={:.3e}, depth_shift={depth_shift:.4}, fill_dz_err={:.4}, fill_rem={:.3e}, fill_phase_err={:.3e}, bouss_err={bouss_err:.4}",
        slosh.freq_rel_err,
        slosh.odd_symmetry_err,
        slosh.ledger_rel_remainder,
        fill.delta_z_rel_err,
        fill.ledger.relative_remainder(),
        fill.phase_rel_err,
    );
}

fn check_ws2() -> (DamBreakReport, f64, f64) {
    let db = run_dam_break_martin_moyce(1.0, true);
    assert!(
        db.max_table_normalised_err <= 1.0,
        "WS2 Martin & Moyce Table 2 norm err {:.4} > 1.0 (rel {:.4})",
        db.max_table_normalised_err,
        db.max_table_rel_err
    );
    assert!((1.5..=1.8).contains(&db.peak_dz_dt), "WS2 peak dZ/dT = {:.4} outside [1.5, 1.8]", db.peak_dz_dt);
    assert!(db.max_mass_rel_err <= 1e-12, "WS2 mass rel err {:.3e} > 1e-12", db.max_mass_rel_err);
    assert!(
        db.max_ledger_rel_remainder <= 1e-12,
        "WS2 ledger rel remainder {:.3e} > 1e-12",
        db.max_ledger_rel_remainder
    );

    let db_08g = run_dam_break_martin_moyce(0.8, true);
    assert!(
        db_08g.max_table_rel_err > 0.09,
        "WS2 0.8*g control rel err {:.4} <= 9%",
        db_08g.max_table_rel_err
    );

    let db_unshifted = run_dam_break_martin_moyce(1.0, false);
    assert!(
        db_unshifted.max_table_rel_err > 0.15,
        "WS2 unshifted t=0 control rel err {:.4} <= 15%",
        db_unshifted.max_table_rel_err
    );

    (db, db_08g.max_table_rel_err, db_unshifted.max_table_rel_err)
}

#[test]
fn ws2_dam_break_martin_moyce_table2() {
    let (db, err_08g, err_unshift) = check_ws2();
    eprintln!(
        "WS2: table_norm_err={:.4}, table_rel_err={:.4}, peak_dZ_dT={:.4}, mass_err={:.3e}, rem={:.3e}, ctrl_08g={err_08g:.4}, ctrl_unshift={err_unshift:.4}",
        db.max_table_normalised_err,
        db.max_table_rel_err,
        db.peak_dz_dt,
        db.max_mass_rel_err,
        db.max_ledger_rel_remainder,
    );
}

fn check_ws3() -> (BoatScenarioReport, f64, f64) {
    let boat = run_boat_floating_and_passing(WaterScenarioControl::None);
    assert!(boat.draught_rel_err <= 0.02, "WS3 draught rel err {:.4} > 2%", boat.draught_rel_err);
    assert!(boat.max_coupled_div <= 1e-11, "WS3 coupled div {:.3e} > 1e-11", boat.max_coupled_div);
    assert!(boat.water_mass_rel_err <= 1e-12, "WS3 water mass err {:.3e} > 1e-12", boat.water_mass_rel_err);
    assert!(boat.dipole_to_bare_ratio < 0.5, "WS3 dipole/bare ratio {:.4} >= 0.5", boat.dipole_to_bare_ratio);

    let boat_omit = run_boat_floating_and_passing(WaterScenarioControl::OmitDisplacedWaterControl);
    let omit_over_net = boat_omit.peak_net_phase_rad / boat.peak_net_phase_rad.max(1e-30);
    assert!(omit_over_net > 2.0, "WS3 OmitDisplacedWaterControl ratio {omit_over_net:.3} <= 2.0");

    let boat_dens = run_boat_floating_and_passing(WaterScenarioControl::DensityPlus10PctControl);
    assert!(
        boat_dens.draught_rel_err > 0.05,
        "WS3 DensityPlus10PctControl draught shift {:.4} <= 5%",
        boat_dens.draught_rel_err
    );

    (boat, omit_over_net, boat_dens.draught_rel_err)
}

#[test]
fn ws3_boat_floating_and_passing_dipole() {
    let (boat, omit_ratio, dens_shift) = check_ws3();
    eprintln!(
        "WS3: draught_err={:.4}, div={:.3e}, mass_err={:.3e}, dipole_to_bare={:.4}, ctrl_omit={omit_ratio:.2}x, ctrl_dens={dens_shift:.4}",
        boat.draught_rel_err, boat.max_coupled_div, boat.water_mass_rel_err, boat.dipole_to_bare_ratio,
    );
}

fn check_ws4() -> (SteadyRiverReport, SteadyRiverReport, RiverLevelChangeReport) {
    let river = run_steady_river(WaterScenarioControl::None);
    assert_eq!(river.steps, 7200, "WS4 steady river must execute 7200 steps (3600 s)");
    assert!((river.sim_time_s - 3600.0).abs() <= 1e-9, "WS4 sim time {:.3} != 3600 s", river.sim_time_s);
    assert!(river.max_cfl < 0.5, "WS4 CFL {:.4} >= 0.5", river.max_cfl);
    assert!(
        river.phase_std_rad < 1.2e-6,
        "WS4 steady river phase std {:.3e} >= 1.2e-6 rad",
        river.phase_std_rad
    );
    let river_rem = river.ledger.relative_remainder();
    assert!(river_rem <= 1e-12, "WS4 steady river ledger remainder {river_rem:.3e} > 1e-12");
    assert!(river.max_div_liquid <= 1e-12, "WS4 steady river max div {:.3e} > 1e-12", river.max_div_liquid);

    let p_out = run_steady_river_pressure_outlet(40);
    assert!(
        p_out.phase_std_rad < 1.2e-6,
        "WS4 OutflowPressure steady river std {:.3e} >= 1.2e-6 rad",
        p_out.phase_std_rad
    );
    assert!(
        p_out.ledger.relative_remainder() <= 1e-12,
        "WS4 OutflowPressure ledger remainder {:.3e} > 1e-12",
        p_out.ledger.relative_remainder()
    );
    assert!(
        p_out.max_div_liquid <= 1e-12,
        "WS4 OutflowPressure max div {:.3e} > 1e-12",
        p_out.max_div_liquid
    );

    // Non-grid-aligned fractional stage verification for both 0 < f < 0.5 (2.25*h = 1.125 m)
    // and 0.5 < f < 1.0 (2.75*h = 1.375 m) under OutflowMatchedVelocity and OutflowPressure.
    for &frac_z_m in &[1.125_f64, 1.375_f64] {
        for (label, r_frac) in [
            ("OutflowMatchedVelocity", run_steady_river_at_stage(frac_z_m, 40)),
            ("OutflowPressure", run_steady_river_pressure_outlet_at_stage(frac_z_m, 40)),
        ] {
            assert!(
                r_frac.phase_std_rad < 1.2e-6,
                "WS4 fractional stage {frac_z_m} m ({label}) phase std {:.3e} >= 1.2e-6 rad",
                r_frac.phase_std_rad
            );
            assert!(
                r_frac.ledger.relative_remainder() <= 1e-12,
                "WS4 fractional stage {frac_z_m} m ({label}) ledger rem {:.3e} > 1e-12",
                r_frac.ledger.relative_remainder()
            );
            assert!(
                r_frac.max_div_liquid <= 1e-12,
                "WS4 fractional stage {frac_z_m} m ({label}) max div {:.3e} > 1e-12",
                r_frac.max_div_liquid
            );
        }
    }

    // Non-zero OutflowPressure Dirichlet sign & exact acceleration verification in +x and -x.
    let p_fwd = run_pressure_driven_channel(1.0, -1.0, 4, 0.05);
    assert!(p_fwd.final_u_m_s > 0.0, "WS4 (+1 -> -1) pressure gradient must accelerate in +x");
    assert!(
        p_fwd.velocity_rel_err <= 1e-12 && p_fwd.max_face_spread_m_s <= 1e-12,
        "WS4 (+1 -> -1) vel rel err {:.3e}, spread {:.3e}",
        p_fwd.velocity_rel_err,
        p_fwd.max_face_spread_m_s
    );
    assert!(p_fwd.max_div_liquid <= 1e-12, "WS4 (+1 -> -1) max div {:.3e} > 1e-12", p_fwd.max_div_liquid);

    let p_rev = run_pressure_driven_channel(-1.0, 1.0, 4, 0.05);
    assert!(p_rev.final_u_m_s < 0.0, "WS4 (-1 -> +1) pressure gradient must accelerate in -x");
    assert!(
        p_rev.velocity_rel_err <= 1e-12 && p_rev.max_face_spread_m_s <= 1e-12,
        "WS4 (-1 -> +1) vel rel err {:.3e}, spread {:.3e}",
        p_rev.velocity_rel_err,
        p_rev.max_face_spread_m_s
    );
    assert!(p_rev.max_div_liquid <= 1e-12, "WS4 (-1 -> +1) max div {:.3e} > 1e-12", p_rev.max_div_liquid);

    let river_ctrl = run_steady_river(WaterScenarioControl::InflowPlus1PctControl);
    assert!(
        river_ctrl.stage_rise_frac > 0.01,
        "WS4 InflowPlus1PctControl stage rise {:.4} <= 1%",
        river_ctrl.stage_rise_frac
    );
    assert!(
        river_ctrl.phase_std_rad > 1.2e-6,
        "WS4 InflowPlus1PctControl phase std {:.3e} <= 1.2e-6",
        river_ctrl.phase_std_rad
    );

    let rise = run_river_level_change(WaterScenarioControl::None);
    assert!(rise.steps >= 40, "WS4 level-change steps {} < 40", rise.steps);
    assert!(rise.is_stage_monotonic, "WS4 river level change stage was not monotonic");
    let rise_rem = rise.ledger.relative_remainder();
    assert!(rise_rem <= 1e-12, "WS4 river rise ledger remainder {rise_rem:.3e} > 1e-12");
    assert!(
        rise.max_phase_rel_err <= 3e-3,
        "WS4 river rise phase rel err {:.3e} > 3e-3",
        rise.max_phase_rel_err
    );

    (river, river_ctrl, rise)
}

#[test]
fn ws4_steady_river_one_hour_and_level_change() {
    let (river, river_ctrl, rise) = check_ws4();
    eprintln!(
        "WS4: steady_std={:.3e}rad, steady_rem={:.3e}, steady_div={:.3e}, steady_elapsed={:.3}s, ctrl_rise={:.4}, ctrl_std={:.3e}, rise_rem={:.3e}, rise_phase_err={:.3e}",
        river.phase_std_rad,
        river.ledger.relative_remainder(),
        river.max_div_liquid,
        river.elapsed_s,
        river_ctrl.stage_rise_frac,
        river_ctrl.phase_std_rad,
        rise.ledger.relative_remainder(),
        rise.max_phase_rel_err,
    );
}

fn check_ws5() -> (WaterfallReport, f64, f64, f64) {
    let wf = run_waterfall_stand_in(WaterScenarioControl::None);
    assert!(
        wf.analytic_mass_rel_err <= 1e-12,
        "WS5 analytic mass err {:.3e} > 1e-12",
        wf.analytic_mass_rel_err
    );
    assert!(wf.grid_mass_rel_err <= 1e-3, "WS5 grid mass err {:.3e} > 1e-3", wf.grid_mass_rel_err);
    assert!(
        wf.flux_balance_rel_err <= 1e-12,
        "WS5 open flux balance err {:.3e} > 1e-12",
        wf.flux_balance_rel_err
    );
    assert!(
        wf.q_sweep_analytic_lin_err <= 1e-12,
        "WS5 Q-sweep analytic err {:.3e} > 1e-12",
        wf.q_sweep_analytic_lin_err
    );
    assert!(wf.q_sweep_grid_lin_err <= 1e-2, "WS5 Q-sweep grid err {:.3e} > 1e-2", wf.q_sweep_grid_lin_err);
    assert!(
        wf.h_sweep_analytic_rel_err <= 1e-10,
        "WS5 H-sweep analytic err {:.3e} > 1e-10",
        wf.h_sweep_analytic_rel_err
    );
    assert!(wf.h_sweep_grid_rel_err <= 5e-3, "WS5 H-sweep grid err {:.3e} > 5e-3", wf.h_sweep_grid_rel_err);

    let wf_const = run_waterfall_stand_in(WaterScenarioControl::ConstantThicknessSheetControl);
    assert!(
        wf_const.analytic_mass_rel_err > 0.20,
        "WS5 ConstantThicknessSheetControl mass err {:.4} <= 20%",
        wf_const.analytic_mass_rel_err
    );
    assert!(
        wf_const.phase_vs_nominal_rel_err > 0.20,
        "WS5 ConstantThicknessSheetControl phase err {:.4} <= 20%",
        wf_const.phase_vs_nominal_rel_err
    );

    let wf_bouss = run_waterfall_stand_in(WaterScenarioControl::BoussinesqOnlyControl);
    assert!(
        wf_bouss.phase_vs_nominal_rel_err > 0.90,
        "WS5 BoussinesqOnlyControl phase err {:.4} <= 90%",
        wf_bouss.phase_vs_nominal_rel_err
    );

    (wf, wf_const.analytic_mass_rel_err, wf_const.phase_vs_nominal_rel_err, wf_bouss.phase_vs_nominal_rel_err)
}

#[test]
fn ws5_waterfall_stand_in_continuity_thinning() {
    let (wf, const_mass_err, const_phase_err, bouss_err) = check_ws5();
    eprintln!(
        "WS5: analytic_mass_err={:.3e}, grid_mass_err={:.3e}, flux_err={:.3e}, q_ana={:.3e}, q_grid={:.3e}, h_ana={:.3e}, h_grid={:.3e}, ctrl_const_m={const_mass_err:.4}, ctrl_const_p={const_phase_err:.4}, ctrl_bouss={bouss_err:.4}",
        wf.analytic_mass_rel_err,
        wf.grid_mass_rel_err,
        wf.flux_balance_rel_err,
        wf.q_sweep_analytic_lin_err,
        wf.q_sweep_grid_lin_err,
        wf.h_sweep_analytic_rel_err,
        wf.h_sweep_grid_rel_err,
    );
}

cav_validate::case! {
    test: validation_water_scenarios,
    name: "fluid.water_scenarios",
    subsystem: "fluid",
    slice: "S10",
    reference: ClosedForm,
    against: "Macroscopic free-surface & coupled water scenarios: tank slosh & open-patch fill (WS1), Martin & Moyce (1952) Table 2 n^2=2 dam break (WS2), coupled floating & passing boats with Archimedes dipole cancellation (WS3), steady 3600 s silent river & transient stage rise (WS4), continuity-thinning waterfall stand-in (WS5), and all paired failing controls (WS6)",
    unit: Relative,
    tolerance: 1e-11,
    measure: {
        let t0 = Instant::now();
        let (slosh, fill, _, _) = check_ws1();
        let (db, _, _) = check_ws2();
        let (boat, _, _) = check_ws3();
        let (river, _, rise) = check_ws4();
        let (wf, _, _, _) = check_ws5();
        let elapsed_s = t0.elapsed().as_secs_f64();
        assert!(elapsed_s < 10.0, "water scenarios validation exceeded 10 s debug budget: {elapsed_s:.3} s");
        let worst = slosh
            .odd_symmetry_err
            .max(slosh.ledger_rel_remainder)
            .max(fill.ledger.relative_remainder())
            .max(db.max_mass_rel_err)
            .max(db.max_ledger_rel_remainder)
            .max(boat.max_coupled_div)
            .max(boat.water_mass_rel_err)
            .max(river.ledger.relative_remainder())
            .max(river.max_div_liquid)
            .max(rise.ledger.relative_remainder())
            .max(wf.analytic_mass_rel_err)
            .max(wf.flux_balance_rel_err)
            .max(wf.q_sweep_analytic_lin_err);
        cav_validate::Measured::Error(worst)
    },
}
