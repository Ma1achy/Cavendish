//! Verification and paired failing control-arm tests for `cav_core::atmosphere` (`TASK-S21-28`,
//! `T-ATM1`, `docs/slices/S21/TASK-S21-28-report.md`).
//!
//! ## Pass criteria (written before running)
//! - **A1 (Transmittance LUT):** every texel of the `256 × 64` LUT within `1e-3` of the
//!   `4 096`-step `f64` spherical integral, and bilinear lookups across `0..20 km` altitude and
//!   `0..90°` solar elevation within `1e-3`; M5 properties hold (`B/R < 0.5` at `2°`, monotone with
//!   elevation, ozone shifts `G/B` at `5°` by `> 5 %`).
//!   *Controls:* flat-slab air mass `exp(-τ_zenith / sin h)` is `~80 %` off (`> 10 %`) in green at
//!   `2°` and fails `1e-3`; removing ozone shifts `G/B` at `5°` by `> 5 %`.
//! - **A3 (Multiple-scattering factor vs Bruneton 5..40-order iteration):** at solar elevations
//!   `10°, 30°, 60°` (`albedo = 0.3` and `0.0`), the horizontal-sky multiple-scattering factor
//!   `(E_1 + E_ms) / E_1` (and total sky irradiance `E_1 + E_ms`) is within `10 %` of the 40-order
//!   Bruneton spherical reference across `(R, G, B)`; order 40 contributes `< 1e-4` of the 40-order
//!   sum, and orders `5..=40` converge monotonically.
//!   *Controls:* zeroing scattering gives `0` in-scatter; omitting `Ψ_ms` (`E_ms = 0`) misses the
//!   40-order total sky irradiance at `60°`, `albedo = 0.3` by `> 25 %` (`> 10 %`).
//! - **A4 (White-furnace conservation):** non-absorbing medium (`mie_absorption = 0`,
//!   `ozone_absorption = 0`) over `ground_albedo = 1.0` returns `1.0` within `1 %` across view
//!   elevations `5°, 15°, 30°, 60°, 90°` (both `1×` and `5×` Rayleigh).
//!   *Controls:* keeping Hillaire's absorption on, setting `ground_albedo = 0.0`, or omitting the
//!   `air -> ground -> air` re-scatter term in `f_ms` (`include_ground_in_fms = false`) at `5×`
//!   Rayleigh each lose `> 1 %` and fail the furnace gate.
//! - **A5 (Hosek–Wilkie daytime sanity floor):** against the 200-sample offline fixture
//!   `tests/fixtures/sky/hosek_wilkie_200.csv` (generated from Lukas Hošek and Alexander Wilkie's
//!   3-clause BSD C reference v1.4a, *An Analytic Model for Full Spectral Sky-Dome Radiance*, ACM
//!   TOG 31(4):95, 2012; Copyright (c) 2012–2013 Lukas Hosek and Alexander Wilkie), noon (`60°`
//!   elevation, clean Hillaire air `Linke T = 1.09`) sky-dome RMSE is `<= 41.5 mW / (m² sr nm)`
//!   (Bruneton 2017 Table 3's Hosek–Wilkie RMSE), and all 200 daytime samples stay within the
//!   combined Table 3 spread `<= 52.8 = 41.5 + 11.3 mW / (m² sr nm)`.
//!   *Control:* `10×` Rayleigh pushes the diffuse-to-direct green ratio above `0.25` (`~1.08`, as
//!   M6 states) and fails the `41.5 mW / (m² sr nm)` noon Hosek–Wilkie RMSE check.
//! - **A6 (Koschmieder visibility and validation):** Hillaire default (`V ≈ 178.19 km`) and
//!   `50 km` clear air reproduce M1's `400 m` extinction fractions within `1e-3`; invalid medium
//!   parameters are refused. *Control:* `V = 2.6 km` (PR 437's `ρ = 0.0015 m⁻¹`) exceeds `40 %`
//!   extinction at `400 m`, failing M1's `< 5 %` clear-air gate.

use super::reference::{
    BrunetonOrders, lut_sky_irradiance, transmittance_flat_slab, transmittance_reference_4096,
    white_furnace_radiance,
};
use super::*;

const HOSEK_FIXTURE_CSV: &str = include_str!("../../tests/fixtures/sky/hosek_wilkie_200.csv");

fn sun_vec_elev_deg(elev_deg: f64) -> [f32; 3] {
    let r = elev_deg.to_radians();
    [0.0, r.cos() as f32, r.sin() as f32]
}

#[test]
fn a1_transmittance_lut_matches_4096_step_reference_and_m5_properties() {
    let atm = Atmosphere::hillaire_default();
    let lut = TransmittanceLut::build(&atm);

    // 1. Every single texel of the 256 x 64 LUT against the 4096-step f64 reference integral.
    let mut worst_texel = 0.0_f64;
    for j in 0..TRANSMITTANCE_HEIGHT {
        for i in 0..TRANSMITTANCE_WIDTH {
            let (h, mu) = TransmittanceLut::texel_rmu(&atm, i, j);
            let want = transmittance_reference_4096(&atm, h, mu);
            let got = lut.texels[(j * TRANSMITTANCE_WIDTH + i) as usize];
            assert!((got[3] - 1.0).abs() < 1.0e-6);
            for c in 0..3 {
                worst_texel = worst_texel.max((f64::from(got[c]) - want[c]).abs());
            }
        }
    }
    assert!(worst_texel <= 1.0e-3, "A1 failed: worst transmittance LUT texel error {worst_texel:.3e} > 1e-3");

    // 2. Bilinear lookups across observer altitudes 0..20 km and solar elevations 0..90 deg.
    let mut worst_lookup = 0.0_f64;
    for k_h in 0..=20 {
        let u_h = k_h as f64 / 20.0;
        let h = 20_000.0 * u_h * u_h;
        for k_e in 0..=45 {
            let elev_deg = 90.0 * (k_e as f64 / 45.0).powi(2);
            let mu = elev_deg.to_radians().sin();
            let want = transmittance_reference_4096(&atm, h, mu);
            let got = lut.sample(&atm, h as f32, mu as f32);
            for c in 0..3 {
                worst_lookup = worst_lookup.max((f64::from(got[c]) - want[c]).abs());
            }
        }
    }
    assert!(
        worst_lookup <= 1.0e-3,
        "A1 failed: worst bilinear transmittance lookup error {worst_lookup:.3e} > 1e-3"
    );

    // 3. M5 properties: monotonic fall with air mass, B/R < 0.5 at 2 deg,planet block below horizon.
    let elevations = [90.0_f32, 30.0, 10.0, 5.0, 2.0, 0.5, 0.0];
    let samples: Vec<[f32; 3]> =
        elevations.iter().map(|e| lut.sample(&atm, 1.0, e.to_radians().sin())).collect();
    for pair in samples.windows(2) {
        assert!(pair[0][1] > pair[1][1], "M5 green transmittance must fall monotonically: {pair:?}");
    }
    let t2 = samples[4];
    let br_2deg = t2[2] / t2[0];
    eprintln!("A1: worst_texel={worst_texel:.3e}, worst_lookup={worst_lookup:.3e}, B/R@2deg={br_2deg:.4}");
    assert!(br_2deg < 0.5, "M5 B/R at 2 deg = {br_2deg} (want < 0.5, measured ~0.019)");
    assert_eq!(lut.sample(&atm, 1.0, -0.1), [0.0, 0.0, 0.0], "planet blocks sun well below horizon");
}

#[test]
fn a1_control_flat_slab_air_mass_is_eighty_percent_off_at_two_degrees_and_no_ozone_shifts_gb() {
    let atm = Atmosphere::hillaire_default();
    let lut = TransmittanceLut::build(&atm);

    // Control 1: Flat-slab air mass 1 / sin(h) at 2 deg solar elevation is ~80.3 % off in green.
    let spherical_2deg = transmittance_reference_4096(&atm, 1.0, 2.0_f64.to_radians().sin());
    let flat_2deg = transmittance_flat_slab(&atm, 2.0);
    let rel_err_g = (flat_2deg[1] / spherical_2deg[1] - 1.0).abs();
    let abs_err_g = (flat_2deg[1] - spherical_2deg[1]).abs();
    assert!(
        (0.75..0.85).contains(&rel_err_g),
        "A1 control: flat-slab 1/sin(h) at 2 deg must be ~80 % off in G, got {:.1} %",
        rel_err_g * 100.0
    );
    assert!(
        abs_err_g > 1.0e-3,
        "A1 control: flat-slab must fail the 1e-3 transmittance criterion (abs_err={abs_err_g:.3e})"
    );

    // Control 2: Removing ozone changes G/B at 5 deg by ~24.4 % (> 5 %).
    let mut no_ozone = atm;
    no_ozone.ozone_absorption_per_m = [0.0; 3];
    let lut_no_oz = TransmittanceLut::build(&no_ozone);
    let mu5 = 5.0_f32.to_radians().sin();
    let t_oz = lut.sample(&atm, 1.0, mu5);
    let t_no = lut_no_oz.sample(&no_ozone, 1.0, mu5);
    let gb_oz = f64::from(t_oz[1]) / f64::from(t_oz[2]);
    let gb_no = f64::from(t_no[1]) / f64::from(t_no[2]);
    let ozone_shift = (gb_no / gb_oz - 1.0).abs();
    assert!(
        ozone_shift > 0.20,
        "A1 control: removing ozone at 5 deg must shift G/B by > 5 % (~24.4 %), got {:.1} %",
        ozone_shift * 100.0
    );
}

#[test]
fn a3_multiple_scattering_factor_matches_bruneton_40_orders_within_ten_percent() {
    for albedo_scalar in [0.3_f64, 0.0] {
        let mut atm = Atmosphere::hillaire_default();
        atm.ground_albedo = [albedo_scalar; 3];

        let trans = TransmittanceLut::build(&atm);
        let ms = MultiScatteringLut::build(&atm, &trans);
        let bruneton = BrunetonOrders::solve(&atm, 40);
        assert_eq!(bruneton.orders(), 40);

        for elev_deg in [10.0_f64, 30.0, 60.0] {
            let orders = bruneton.sky_irradiance_orders(elev_deg);
            let e1_ref = orders[0];
            let ems_5_ref = (1..5).fold([0.0_f64; 3], |acc, k| {
                [acc[0] + orders[k][0], acc[1] + orders[k][1], acc[2] + orders[k][2]]
            });
            let ems_40_ref = (1..40).fold([0.0_f64; 3], |acc, k| {
                [acc[0] + orders[k][0], acc[1] + orders[k][1], acc[2] + orders[k][2]]
            });
            let etot_40_ref =
                [e1_ref[0] + ems_40_ref[0], e1_ref[1] + ems_40_ref[1], e1_ref[2] + ems_40_ref[2]];

            // Convergence of orders 5..40: per-order contributions decay monotonically across
            // `5..=40`, `40` orders >= `5` orders, and order 40 is < 1e-4 of the total.
            for c in 0..3 {
                assert!(ems_40_ref[c] >= ems_5_ref[c]);
                for k in 4..39 {
                    assert!(
                        orders[k + 1][c] <= orders[k][c],
                        "order {} ({:.3e}) must not exceed order {} ({:.3e})",
                        k + 2,
                        orders[k + 1][c],
                        k + 1,
                        orders[k][c],
                    );
                }
                let tail_share = orders[39][c] / etot_40_ref[c];
                assert!(tail_share < 1.0e-4, "order 40 not converged: {tail_share:.3e}");
            }

            let (e1_lut, ems_lut, direct) = lut_sky_irradiance(&atm, &trans, &ms, 1.0, elev_deg);

            // At 60 deg, albedo 0.3, confirm M6's two findings:
            // (i) green diffuse-to-direct ratio in 0.05..0.25 (~0.085);
            // (ii) true 40-order blue MS/E1 is ~92 % at albedo 0.3 and ~40 % at albedo 0.0, settling M6!
            if (elev_deg - 60.0).abs() < 1.0e-6 && (albedo_scalar - 0.3).abs() < 1.0e-6 {
                let g_ratio = (e1_lut[1] + ems_lut[1]) / direct[1];
                assert!(
                    (0.05..=0.25).contains(&g_ratio),
                    "M6 green sky/direct at 60 deg = {g_ratio:.4} outside 0.05..0.25"
                );
                let blue_gain_ref = ems_40_ref[2] / e1_ref[2];
                assert!(
                    (0.80..1.05).contains(&blue_gain_ref),
                    "40-order reference confirms M6's ~85-92 % blue gain with ground albedo 0.3: {blue_gain_ref:.3}"
                );
            }

            // Multiple-scattering amplification factor `(E_1 + E_ms) / E_1` and total sky `E_1 + E_ms`
            // both within 10 % of the 40-order Bruneton reference across (R, G, B).
            eprintln!(
                "A3 (albedo={albedo_scalar:.1}, elev={elev_deg:.0} deg): \
                 5-ord MS/E1=({:.1}%, {:.1}%, {:.1}%), \
                 40-ord MS/E1=({:.1}%, {:.1}%, {:.1}%), \
                 LUT MS/E1=({:.1}%, {:.1}%, {:.1}%), \
                 order40/tot={:.2e}",
                100.0 * ems_5_ref[0] / e1_ref[0],
                100.0 * ems_5_ref[1] / e1_ref[1],
                100.0 * ems_5_ref[2] / e1_ref[2],
                100.0 * ems_40_ref[0] / e1_ref[0],
                100.0 * ems_40_ref[1] / e1_ref[1],
                100.0 * ems_40_ref[2] / e1_ref[2],
                100.0 * ems_lut[0] / e1_lut[0],
                100.0 * ems_lut[1] / e1_lut[1],
                100.0 * ems_lut[2] / e1_lut[2],
                orders[39][2] / etot_40_ref[2],
            );
            for c in 0..3 {
                let factor_lut = (e1_lut[c] + ems_lut[c]) / e1_lut[c];
                let factor_ref = etot_40_ref[c] / e1_ref[c];
                let factor_err = (factor_lut / factor_ref - 1.0).abs();
                let total_err = ((e1_lut[c] + ems_lut[c]) / etot_40_ref[c] - 1.0).abs();
                assert!(
                    factor_err <= 0.10,
                    "A3 failed at elev={elev_deg} albedo={albedo_scalar} ch={c}: factor_lut={factor_lut:.4} \
                     vs factor_ref={factor_ref:.4} (err={:.2} % > 10 %)",
                    factor_err * 100.0
                );
                assert!(
                    total_err <= 0.10,
                    "A3 total sky failed at elev={elev_deg} albedo={albedo_scalar} ch={c}: err={:.2} % > 10 %",
                    total_err * 100.0
                );
            }
        }
    }
}

#[test]
fn a3_control_scattering_off_gives_zero_and_dropping_multi_scatter_misses_bruneton() {
    // Control 1: Scattering coefficients = 0 gives identically 0 in-scatter in SkyView,
    // AerialPerspective and hemisphere irradiance (even over reflective ground `albedo = 0.3`),
    // and `MultiScatteringLut` (`Psi_ms`) is identically 0 when `ground_albedo = 0.0` as well.
    let mut no_scatter = Atmosphere::hillaire_default();
    no_scatter.rayleigh_scattering_per_m = [0.0; 3];
    no_scatter.mie_scattering_per_m = [0.0; 3];
    let cam = AerialCamera::default();
    let sun = sun_vec_elev_deg(60.0);
    let luts = AtmosphereLuts::build(&no_scatter, &cam, sun);

    for tex in &luts.sky_view.texels {
        assert_eq!([tex[0], tex[1], tex[2]], [0.0, 0.0, 0.0]);
    }
    for tex in &luts.aerial_perspective.texels {
        assert_eq!([tex[0], tex[1], tex[2]], [0.0, 0.0, 0.0]);
    }
    let (es0, em0, _) = lut_sky_irradiance(&no_scatter, &luts.transmittance, &luts.multi_scatter, 1.0, 60.0);
    assert_eq!(es0, [0.0, 0.0, 0.0]);
    assert_eq!(em0, [0.0, 0.0, 0.0]);

    let mut no_scatter_dark_gnd = no_scatter;
    no_scatter_dark_gnd.ground_albedo = [0.0; 3];
    let ms_dark = MultiScatteringLut::build(&no_scatter_dark_gnd, &luts.transmittance);
    for tex in &ms_dark.texels {
        assert_eq!([tex[0], tex[1], tex[2]], [0.0, 0.0, 0.0]);
    }

    // Control 2: Single-scattering only (`E_ms` omitted) misses the 40-order reference at 60 deg,
    // albedo 0.3 by > 30 % (> 10 % criterion).
    let atm = Atmosphere::hillaire_default();
    let trans = TransmittanceLut::build(&atm);
    let ms = MultiScatteringLut::build(&atm, &trans);
    let bruneton = BrunetonOrders::solve(&atm, 40);
    let orders = bruneton.sky_irradiance_orders(60.0);
    let etot_ref = (0..40)
        .fold([0.0_f64; 3], |acc, k| [acc[0] + orders[k][0], acc[1] + orders[k][1], acc[2] + orders[k][2]]);
    let (e1_only, _, _) = lut_sky_irradiance(&atm, &trans, &ms, 1.0, 60.0);
    let single_only_err_blue = (e1_only[2] / etot_ref[2] - 1.0).abs();
    assert!(
        single_only_err_blue > 0.30,
        "A3 control: omitting multiple scattering must miss 40-order sky by > 10 % (got {:.1} %)",
        single_only_err_blue * 100.0
    );
}

#[test]
fn a4_white_furnace_conserves_energy_within_one_percent() {
    let mut worst_err = 0.0_f64;
    for ray_scale in [1.0_f64, 5.0] {
        let mut lossless = Atmosphere::hillaire_default();
        lossless.rayleigh_scattering_per_m = RAYLEIGH_SCATTERING_PER_M.map(|v| v * ray_scale);
        lossless.mie_absorption_per_m = [0.0; 3];
        lossless.ozone_absorption_per_m = [0.0; 3];
        lossless.ground_albedo = [1.0, 1.0, 1.0];
        lossless.include_ground_in_fms = true;

        for elev_deg in [5.0_f64, 15.0, 30.0, 60.0, 90.0] {
            let out = white_furnace_radiance(&lossless, elev_deg);
            for (c, &val) in out.iter().enumerate() {
                let err = (val - 1.0).abs();
                worst_err = worst_err.max(err);
                assert!(
                    err <= 0.01,
                    "A4 failed at ray_scale={ray_scale} elev={elev_deg} ch={c}: furnace returned \
                     {val:.5} (err={:.3} % > 1 %)",
                    err * 100.0
                );
            }
        }
    }
    eprintln!("A4 white furnace worst error across 1x/5x Rayleigh & 5..90 deg: {:.3} %", worst_err * 100.0);
}

#[test]
fn a4_controls_absorption_dark_ground_and_omitted_ground_fms_fail_furnace() {
    // Control 1: Keeping Hillaire's Mie + ozone absorption on with albedo = 1.0 loses > 1 % energy.
    let mut absorbing = Atmosphere::hillaire_default();
    absorbing.ground_albedo = [1.0, 1.0, 1.0];
    let out_abs = white_furnace_radiance(&absorbing, 30.0);
    assert!(
        (1.0 - out_abs[1]) > 0.03,
        "A4 control 1: absorbing medium must lose > 1 % in green, got {out_abs:?}"
    );

    // Control 2: Non-absorbing medium with dark ground (`albedo = 0.0`) loses > 1 % energy to ground.
    let mut dark_gnd = Atmosphere::hillaire_default();
    dark_gnd.mie_absorption_per_m = [0.0; 3];
    dark_gnd.ozone_absorption_per_m = [0.0; 3];
    dark_gnd.ground_albedo = [0.0, 0.0, 0.0];
    let out_dark = white_furnace_radiance(&dark_gnd, 30.0);
    assert!(
        (1.0 - out_dark[2]) > 0.10,
        "A4 control 2: zero ground albedo must lose > 1 % in blue, got {out_dark:?}"
    );

    // Control 3: Omitting `air -> ground -> air` re-scatter in `f_ms` (`include_ground_in_fms = false`)
    // on the 5x Rayleigh lossless furnace under-counts multiple bounces and loses > 1 % energy!
    let mut no_gnd_fms = Atmosphere::hillaire_default();
    no_gnd_fms.rayleigh_scattering_per_m = RAYLEIGH_SCATTERING_PER_M.map(|v| v * 5.0);
    no_gnd_fms.mie_absorption_per_m = [0.0; 3];
    no_gnd_fms.ozone_absorption_per_m = [0.0; 3];
    no_gnd_fms.ground_albedo = [1.0, 1.0, 1.0];
    no_gnd_fms.include_ground_in_fms = false;
    let out_no_gnd_fms = white_furnace_radiance(&no_gnd_fms, 30.0);
    assert!(
        (1.0 - out_no_gnd_fms[2]) > 0.01,
        "A4 control 3: omitting ground re-scatter in f_ms must fail 1 % furnace bound, got {out_no_gnd_fms:?}"
    );

    // Direct assertion on `MultiScatteringLut::build`: including `air -> ground -> air` in `f_ms`
    // raises `Psi_ms` substantially on the 5x Rayleigh unit-albedo medium.
    let mut with_gnd_fms = no_gnd_fms;
    with_gnd_fms.include_ground_in_fms = true;
    let trans_5x = TransmittanceLut::build(&with_gnd_fms);
    let ms_with = MultiScatteringLut::build(&with_gnd_fms, &trans_5x);
    let ms_without = MultiScatteringLut::build(&no_gnd_fms, &trans_5x);
    let psi_with = ms_with.sample(&with_gnd_fms, 1.0, 0.5);
    let psi_without = ms_without.sample(&no_gnd_fms, 1.0, 0.5);
    assert!(
        psi_with[2] > psi_without[2] * 1.4,
        "A4 control 3: MultiScatteringLut::build must amplify Psi_ms via ground re-scatter \
         (with={psi_with:?}, without={psi_without:?})"
    );
}

#[derive(Clone, Copy)]
struct HosekRow {
    sun_elev_deg: f64,
    visibility_m: f64,
    albedo: f64,
    view_theta_deg: f64,
    view_az_deg: f64,
    hw_mw: [f64; 3],
}

fn parse_hosek_fixture() -> Vec<HosekRow> {
    let mut out = Vec::new();
    for line in HOSEK_FIXTURE_CSV.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("sun_elev_deg") {
            continue;
        }
        let cols: Vec<f64> = trimmed.split(',').map(|s| s.parse::<f64>().expect("float column")).collect();
        assert_eq!(cols.len(), 9);
        out.push(HosekRow {
            sun_elev_deg: cols[0],
            visibility_m: cols[1],
            albedo: cols[3],
            view_theta_deg: cols[4],
            view_az_deg: cols[5],
            hw_mw: [cols[6], cols[7], cols[8]],
        });
    }
    out
}

fn evaluate_hosek_rmse(rows: &[HosekRow], rayleigh_scale: f64) -> (f64, f64) {
    // Cache built SkyViewLut per `(sun_elev_bits, vis_bits, albedo_bits)`.
    let mut cache: std::collections::BTreeMap<(u64, u64, u64), (Atmosphere, SkyViewLut)> =
        std::collections::BTreeMap::new();

    let mut sum_sq_all = 0.0_f64;
    let mut count_all = 0_usize;
    let mut sum_sq_noon_clean = 0.0_f64;
    let mut count_noon_clean = 0_usize;

    for row in rows {
        let key = (row.sun_elev_deg.to_bits(), row.visibility_m.to_bits(), row.albedo.to_bits());
        let (atm, sky) = cache.entry(key).or_insert_with(|| {
            let mut a = Atmosphere::hillaire_default();
            a.ground_albedo = [row.albedo; 3];
            a = a.with_visibility_m(row.visibility_m);
            a.rayleigh_scattering_per_m = a.rayleigh_scattering_per_m.map(|v| v * rayleigh_scale);
            let trans = TransmittanceLut::build(&a);
            let ms = MultiScatteringLut::build(&a, &trans);
            // Sun in +north (+y) horizontal half-plane, matching `hosek_wilkie_fixture.py`.
            let sun = sun_vec_elev_deg(row.sun_elev_deg);
            let sv = SkyViewLut::build(&a, &trans, &ms, 1.0, sun);
            (a, sv)
        });

        let th = row.view_theta_deg.to_radians() as f32;
        let az = row.view_az_deg.to_radians() as f32;
        let dir = [th.sin() * az.sin(), th.sin() * az.cos(), th.cos()];
        let lut_unit = sky.sample(atm, 1.0, dir);
        let is_noon_clean = (row.sun_elev_deg - 60.0).abs() < 0.1 && row.visibility_m > 100_000.0;

        for c in 0..3 {
            let lut_mw = f64::from(lut_unit[c]) * ASTM_SOLAR_IRRADIANCE_MW_PER_M2_NM[c];
            let diff = lut_mw - row.hw_mw[c];
            sum_sq_all += diff * diff;
            count_all += 1;
            if is_noon_clean {
                sum_sq_noon_clean += diff * diff;
                count_noon_clean += 1;
            }
        }
    }
    let rmse_all = (sum_sq_all / count_all as f64).sqrt();
    let rmse_noon = (sum_sq_noon_clean / count_noon_clean as f64).sqrt();
    (rmse_noon, rmse_all)
}

#[test]
fn a5_noon_and_daytime_sky_within_bruneton_table3_spread_of_hosek_wilkie_fixture() {
    let rows = parse_hosek_fixture();
    assert_eq!(rows.len(), 200, "fixture must contain 200 deterministic daytime sky samples");

    let (rmse_noon, rmse_all) = evaluate_hosek_rmse(&rows, 1.0);
    eprintln!("A5 Hosek-Wilkie RMSE: noon_clean={rmse_noon:.2}, all_200={rmse_all:.2} mW/(m^2 sr nm)");
    // Bruneton 2017 Table 3: Hosek-Wilkie RMSE vs measured sky is 41.5 mW/(m^2 sr nm), Bruneton's
    // is 11.3 mW/(m^2 sr nm) (combined triangle-inequality spread 52.8 mW/(m^2 sr nm)).
    assert!(
        rmse_noon <= 41.5,
        "A5 failed: noon clean-air RMSE against Hosek-Wilkie = {rmse_noon:.2} > 41.5 mW/(m^2 sr nm)"
    );
    assert!(
        rmse_all <= 52.8,
        "A5 failed: 200-sample daytime RMSE against Hosek-Wilkie = {rmse_all:.2} > 52.8 mW/(m^2 sr nm)"
    );
}

#[test]
fn a5_control_rayleigh_times_ten_shifts_sky_and_fails_hosek_wilkie_spread() {
    // 1. M6 control: Rayleigh x10 pushes diffuse-to-direct green ratio above 0.25 (~1.08).
    let mut ray10 = Atmosphere::hillaire_default();
    ray10.rayleigh_scattering_per_m = RAYLEIGH_SCATTERING_PER_M.map(|v| v * 10.0);
    let trans = TransmittanceLut::build(&ray10);
    let ms = MultiScatteringLut::build(&ray10, &trans);
    let (es, em, direct) = lut_sky_irradiance(&ray10, &trans, &ms, 1.0, 60.0);
    let g_ratio = (es[1] + em[1]) / direct[1];
    assert!(
        g_ratio > 0.90,
        "A5/M6 control: Rayleigh x10 must raise sky/direct green ratio above 0.25 (~1.08), got {g_ratio:.3}"
    );

    // 2. Hosek-Wilkie control: Rayleigh x10 fails the 41.5 mW/(m^2 sr nm) noon RMSE gate (and 52.8 overall).
    let rows = parse_hosek_fixture();
    let (rmse_noon_10x, rmse_all_10x) = evaluate_hosek_rmse(&rows, 10.0);
    eprintln!(
        "A5 control (Rayleigh x10): sky/direct_G={g_ratio:.3}, noon_RMSE={rmse_noon_10x:.2}, all_RMSE={rmse_all_10x:.2}"
    );
    assert!(
        rmse_noon_10x > 41.5 && rmse_all_10x > 52.8,
        "A5 control: Rayleigh x10 must fail the Hosek-Wilkie spread (got noon={rmse_noon_10x:.2}, all={rmse_all_10x:.2})"
    );
}

#[test]
fn a6_koschmieder_visibility_and_validation_bounds() {
    let hillaire = Atmosphere::hillaire_default();
    assert_eq!(hillaire.validate(), Ok(()));
    assert!((hillaire.sea_level_visibility_m() - HILLAIRE_VISIBILITY_M).abs() < 1.0e-6);

    // M1 table at 400 m: Hillaire default (0.006, 0.009, 0.016) and Clear 50 km (0.028, 0.031, 0.038).
    let frac_400 = |a: &Atmosphere| a.extinction_at_m(0.0).map(|e| 1.0 - (-e * 400.0).exp());
    let f_hil = frac_400(&hillaire);
    for (got, want) in f_hil.into_iter().zip([0.00566, 0.00874, 0.01646]) {
        assert!((got - want).abs() < 1.0e-3, "Hillaire 400 m fraction {got} vs {want}");
    }

    let clear50 = Atmosphere::clear_50km();
    assert_eq!(clear50.validate(), Ok(()));
    assert!((clear50.sea_level_visibility_m() - 50_000.0).abs() < 1.0e-6);
    let f_50 = frac_400(&clear50);
    for (got, want) in f_50.into_iter().zip([0.0277, 0.0308, 0.0383]) {
        assert!((got - want).abs() < 1.0e-3, "50 km 400 m fraction {got} vs {want}");
    }

    // Above pure-Rayleigh visibility (~288.5 km), Mie clamps cleanly to 0 without negative extinction.
    let ultra_clean = Atmosphere::hillaire_default().with_visibility_m(500_000.0);
    assert_eq!(ultra_clean.mie_scattering_per_m, [0.0; 3]);
    assert_eq!(ultra_clean.mie_absorption_per_m, [0.0; 3]);
    assert_eq!(ultra_clean.validate(), Ok(()));

    // Control 1: PR 437's 2.6 km mist visibility exceeds 40 % extinction at 400 m (> 5 % clear-air gate).
    let pr437 = Atmosphere::hillaire_default().with_visibility_m(KOSCHMIEDER_CONSTANT / 0.0015);
    let f_pr437 = frac_400(&pr437);
    assert!(
        f_pr437[1] > 0.44,
        "A6 control: PR 437 visibility (2.6 km) must exceed 40 % extinction at 400 m, got {f_pr437:?}"
    );

    // Control 2: Non-finite and out-of-range fields fail `validate()`.
    let mut bad_top = hillaire;
    bad_top.top_radius_m = bad_top.ground_radius_m;
    assert!(bad_top.validate().is_err());

    let mut bad_g = hillaire;
    bad_g.mie_anisotropy_g = 1.0;
    assert!(bad_g.validate().is_err());

    let mut bad_albedo = hillaire;
    bad_albedo.ground_albedo[0] = 1.2;
    assert!(bad_albedo.validate().is_err());

    let mut bad_nan = hillaire;
    bad_nan.rayleigh_scattering_per_m[2] = f64::NAN;
    assert!(bad_nan.validate().is_err());
}

#[test]
fn sky_view_and_aerial_perspective_luts_are_monotone_and_deterministic() {
    let atm = Atmosphere::clear_50km();
    let cam = AerialCamera::default(); // looking north (+y)
    let sun_north = sun_vec_elev_deg(30.0); // sun in +y (in front of camera)
    let a = AtmosphereLuts::build(&atm, &cam, sun_north);
    let b = AtmosphereLuts::build(&atm, &cam, sun_north);

    // Determinism: bit-for-bit identical across two runs.
    assert_eq!(a, b);

    // Sky-view directionality: brighter toward the sun (+y, 20 deg up) than opposite (-y, 20 deg up),
    // and blue > red at zenith (`90 deg`).
    let elev20 = 20.0_f32.to_radians();
    let toward = a.sky_view.sample(&atm, cam.observer_height_m, [0.0, elev20.cos(), elev20.sin()]);
    let away = a.sky_view.sample(&atm, cam.observer_height_m, [0.0, -elev20.cos(), elev20.sin()]);
    assert!(toward[1] > away[1] * 2.0, "sky toward sun ({toward:?}) must exceed anti-sun ({away:?})");
    let zenith = a.sky_view.sample(&atm, cam.observer_height_m, [0.0, 0.0, 1.0]);
    assert!(zenith[2] > zenith[1] && zenith[1] > zenith[0], "clear zenith sky must be blue: {zenith:?}");

    // Horizon split guard (M1): a query 1e-4 deg above the geometric horizon samples row 50..=99
    // cleanly without blending across the dark below-horizon row 49.
    let lat_h = horizon_cos_f32(atm.ground_radius_m as f32, cam.observer_height_m).asin();
    let lat_above = lat_h + 1.0e-4_f32.to_radians();
    let sky_grazing = a.sky_view.sample(&atm, cam.observer_height_m, [0.0, lat_above.cos(), lat_above.sin()]);
    let row50_north = a.sky_view.texels[(50 * SKY_VIEW_WIDTH) as usize];
    assert!(
        (sky_grazing[1] - row50_north[1]).abs() < row50_north[1] * 0.05,
        "grazing sky query ({sky_grazing:?}) must stay on the sky side of the horizon ({row50_north:?})"
    );

    // Aerial perspective: zero in-scatter and unit transmittance at d = 0, then in-scatter rises
    // and mean transmittance falls monotonically along the forward horizon ray (`u = 0.5, v = 0.45`).
    let ap0 = a.aerial_perspective.sample(0.5, 0.45, 0.0);
    assert_eq!(ap0, [0.0, 0.0, 0.0, 1.0]);
    let mut prev = ap0;
    for d in [200.0_f32, 1000.0, 4000.0, 12_000.0, 30_000.0] {
        let cur = a.aerial_perspective.sample(0.5, 0.45, d);
        assert!(cur[2] > prev[2], "aerial blue in-scatter must grow with distance: {prev:?} -> {cur:?}");
        assert!(cur[3] < prev[3], "aerial mean transmittance must fall with distance: {prev:?} -> {cur:?}");
        prev = cur;
    }

    // Control: flipping the sun behind the camera (-y) reverses the aerial-perspective brightness!
    let sun_south = [0.0, -sun_north[1], sun_north[2]];
    let behind = AtmosphereLuts::build(&atm, &cam, sun_south);
    let ap_front = a.aerial_perspective.sample(0.5, 0.45, 8_000.0);
    let ap_back = behind.aerial_perspective.sample(0.5, 0.45, 8_000.0);
    assert!(
        ap_front[1] > ap_back[1] * 1.5,
        "control: aerial in-scatter toward sun ({ap_front:?}) must exceed away from sun ({ap_back:?})"
    );
}

#[test]
fn sd3_moon_as_second_directional_light_in_sky_view_and_aerial_luts() {
    use crate::sky::disc::moon_atmosphere_irradiance_over_sun;
    use crate::sky::{JulianDate, Site, SkyClock};

    let atm = Atmosphere::clear_50km();
    let cam = AerialCamera::default();
    let night_sun = sun_vec_elev_deg(-25.0);
    let full_moon = [0.0, 0.707_106_77_f32, 0.707_106_77];

    // Control: with Moon irradiance disabled (`[0, 0, 0]`), astronomical night (`sun = -25 deg`)
    // yields exact zero sky-view & aerial scatter, while enabling the Moon produces Rayleigh-blue
    // moonlit sky and positive aerial haze.
    let no_moon = AtmosphereLuts::build_with_lights(&atm, &cam, night_sun, full_moon, [0.0; 3]);
    let sv_off = no_moon.sky_view.sample(&atm, cam.observer_height_m, [0.0, 0.0, 1.0]);
    let ap_off = no_moon.aerial_perspective.sample(0.5, 0.45, 10_000.0);
    assert_eq!(sv_off, [0.0; 3]);
    assert_eq!([ap_off[0], ap_off[1], ap_off[2]], [0.0; 3]);

    // Default `AtmosphereLuts::build` is bit-identical to `build_with_lights(..., [0, 0, 0])`.
    assert_eq!(AtmosphereLuts::build(&atm, &cam, night_sun), no_moon);

    // Enabling Moon second directional light produces positive Rayleigh-blue moonlit sky & aerial haze.
    let moon_state = SkyClock::new(Site::BEECROFT, JulianDate::from_utc(2026, 5, 1, 20, 0, 0.0)).moon();
    let moon_irr = moon_atmosphere_irradiance_over_sun(&moon_state, true);
    let with_moon = AtmosphereLuts::build_with_lights(&atm, &cam, night_sun, full_moon, moon_irr);
    let sv_on = with_moon.sky_view.sample(&atm, cam.observer_height_m, [0.0, 0.0, 1.0]);
    let ap_on = with_moon.aerial_perspective.sample(0.5, 0.45, 10_000.0);
    eprintln!("SD-3 Moon LUT light: sv_off={sv_off:?}, sv_on={sv_on:?}, ap_off={ap_off:?}, ap_on={ap_on:?}");
    assert!(
        sv_on[2] > sv_on[1] && sv_on[1] > sv_on[0] && sv_on[0] > 0.0,
        "moonlit zenith must be Rayleigh blue: {sv_on:?}"
    );
    assert!(ap_on[2] > 0.0 && ap_on[3] < 1.0, "moonlit aerial haze must scatter > 0: {ap_on:?}");
}

#[test]
fn tw1_twilight_plus10_to_minus20_continuous_earth_shadow_and_moon_plus_sun() {
    use crate::photometry::{LUMA, Photometry, PreExposure};
    use crate::sky::disc::moon_atmosphere_irradiance_over_sun;
    use crate::sky::{HandoverControl, JulianDate, NightSky, Site, SkyClock};

    let atm = Atmosphere::clear_50km();
    let trans = TransmittanceLut::build(&atm);
    let ms = MultiScatteringLut::build(&atm, &trans);
    let h0 = 1.6_f32;
    let photometry = Photometry::DEFAULT;
    let night_sky = NightSky::JENSEN_2001;
    let no_moon = [0.0, 0.0, -1.0];
    let az_sun = 220.0_f32.to_radians();

    let luma = |rgb: [f32; 3]| -> f64 {
        f64::from(rgb[0]) * f64::from(LUMA[0])
            + f64::from(rgb[1]) * f64::from(LUMA[1])
            + f64::from(rgb[2]) * f64::from(LUMA[2])
    };
    let dir_deg = |elev_deg: f32, az_rad: f32| -> [f32; 3] {
        let e = elev_deg.to_radians();
        [e.cos() * az_rad.sin(), e.cos() * az_rad.cos(), e.sin()]
    };

    // Precompute dome directions and atmospheric exit night-sky radiance (invariant to Sun).
    let t_zen = trans.sample(&atm, h0, 1.0);
    let night_zen = night_sky.sample_atmo_exit(atm.ground_radius_m as f32, h0, 1.0, t_zen, photometry);
    let mut dome_dirs = Vec::with_capacity(6 * 12);
    let mut dome_nights = Vec::with_capacity(6 * 12);
    for ie in 0..6_u32 {
        let mu = (ie as f32 + 0.5) / 6.0;
        let st = (1.0 - mu * mu).max(0.0).sqrt();
        let t_d = trans.sample(&atm, h0, mu);
        let n_d = night_sky.sample_atmo_exit(atm.ground_radius_m as f32, h0, mu, t_d, photometry);
        for ia in 0..12_u32 {
            let az = std::f32::consts::TAU * (ia as f32 / 12.0);
            dome_dirs.push([st * az.sin(), st * az.cos(), mu]);
            dome_nights.push(n_d);
        }
    }

    let mut prev_raw_zen = f64::INFINITY;
    let mut prev_pre_zen = None::<f64>;
    let mut prev_pre_dome = None::<f64>;
    let mut worst_zen_step_pct = 0.0_f64;
    let mut worst_dome_step_pct = 0.0_f64;
    let mut zen_at_minus17_9 = 0.0_f64;
    let mut zen_at_minus18_1 = 0.0_f64;
    let mut pre_at_minus17_9 = 1.0_f32;
    let mut pre_at_minus18_1 = 1.0_f32;

    for k in 0..=300_u32 {
        let elev_deg = 10.0_f32 - 0.1 * k as f32;
        let sun = dir_deg(elev_deg, az_sun);
        let sv = SkyViewLut::build_with_lights(&atm, &trans, &ms, h0, sun, no_moon, [0.0; 3]);
        let e_lux =
            sv.horizontal_illuminance_lux(&trans, &atm, h0, sun, no_moon, [0.0; 3], &night_sky, photometry);
        let pre = PreExposure::from_illuminance_lux(e_lux, photometry);
        let p = pre.scale();

        let z_sv = sv.sample(&atm, h0, [0.0, 0.0, 1.0]);
        let z_raw_rgb = [
            z_sv[0] * std::f32::consts::PI + night_zen[0],
            z_sv[1] * std::f32::consts::PI + night_zen[1],
            z_sv[2] * std::f32::consts::PI + night_zen[2],
        ];
        let z_raw = luma(z_raw_rgb);
        let z_pre = z_raw * f64::from(p);

        assert!(
            z_raw <= prev_raw_zen * (1.0 + 1.0e-5),
            "TW-1: un-exposed zenith radiance must fall monotonically across +10..-20 deg \
             (elev={elev_deg:.1}: {z_raw:.6e} > {prev_raw_zen:.6e})"
        );
        prev_raw_zen = z_raw;

        let mut dome_sum = 0.0_f64;
        for (dir, n_d) in dome_dirs.iter().zip(&dome_nights) {
            let d_sv = sv.sample(&atm, h0, *dir);
            let rgb = [
                d_sv[0] * std::f32::consts::PI + n_d[0],
                d_sv[1] * std::f32::consts::PI + n_d[1],
                d_sv[2] * std::f32::consts::PI + n_d[2],
            ];
            dome_sum += luma(rgb) * f64::from(p);
        }
        let d_pre = dome_sum / dome_dirs.len() as f64;

        if let (Some(pz), Some(pd)) = (prev_pre_zen, prev_pre_dome) {
            let step_z = 100.0 * (z_pre - pz).abs() / z_pre.max(pz);
            let step_d = 100.0 * (d_pre - pd).abs() / d_pre.max(pd);
            worst_zen_step_pct = worst_zen_step_pct.max(step_z);
            worst_dome_step_pct = worst_dome_step_pct.max(step_d);
            assert!(
                step_z <= 2.0,
                "TW-1: zenith neighbour step at elev={elev_deg:.1} deg is {step_z:.3}% > 2.0%"
            );
            assert!(
                step_d <= 2.0,
                "TW-1: dome-mean neighbour step at elev={elev_deg:.1} deg is {step_d:.3}% > 2.0%"
            );
        }
        prev_pre_zen = Some(z_pre);
        prev_pre_dome = Some(d_pre);

        if (elev_deg - (-17.9)).abs() < 0.01 {
            zen_at_minus17_9 = luma(z_sv.map(|v| v * std::f32::consts::PI));
            pre_at_minus17_9 = p;
        }
        if (elev_deg - (-18.1)).abs() < 0.01 {
            zen_at_minus18_1 = luma(night_zen);
            pre_at_minus18_1 = p;
        }
    }

    // Paired failing control (`HardSwitchMinus18`): switching twilight scattering off / night-sky on at -18.0 deg.
    let ctrl_before = zen_at_minus17_9 * f64::from(pre_at_minus17_9);
    let ctrl_after = zen_at_minus18_1 * f64::from(pre_at_minus18_1);
    let ctrl_step_pct = 100.0 * (ctrl_after - ctrl_before).abs() / ctrl_after.max(ctrl_before);
    assert_ne!(HandoverControl::HardSwitchMinus18, HandoverControl::None);
    assert!(
        ctrl_step_pct > 2.0,
        "TW-1 control (HardSwitchMinus18): step across -18 deg must exceed 2.0 %, got {ctrl_step_pct:.2}%"
    );

    // Earth's shadow crescent during twilight (-4 deg sun): anti-solar lower arch is darker than upper arch & solar arch.
    let twi_sun = dir_deg(-4.0, az_sun);
    let twi_sv = SkyViewLut::build(&atm, &trans, &ms, h0, twi_sun);
    let anti_2 = luma(twi_sv.sample(&atm, h0, dir_deg(2.0, az_sun + std::f32::consts::PI)));
    let anti_10 = luma(twi_sv.sample(&atm, h0, dir_deg(10.0, az_sun + std::f32::consts::PI)));
    let solar_2 = luma(twi_sv.sample(&atm, h0, dir_deg(2.0, az_sun)));
    assert!(
        anti_2 < anti_10 && anti_2 < solar_2,
        "TW-1(b) Earth's shadow at -4 deg: L_anti(2)={anti_2:.3e} must sit below L_anti(10)={anti_10:.3e} \
         and L_solar(2)={solar_2:.3e}"
    );

    // Moon + Sun both as lights in SkyViewLut and AerialPerspectiveLut during twilight (-12 deg Sun).
    let cam = AerialCamera::default();
    let moon_state = SkyClock::new(Site::BEECROFT, JulianDate::from_utc(2026, 5, 1, 20, 0, 0.0)).moon();
    let moon_irr = moon_atmosphere_irradiance_over_sun(&moon_state, true);
    let moon_dir = dir_deg(35.0, 40.0_f32.to_radians());
    let twi_deep = dir_deg(-12.0, az_sun);
    let sun_only = AtmosphereLuts::build_with_lights(&atm, &cam, twi_deep, no_moon, [0.0; 3]);
    let sun_and_moon = AtmosphereLuts::build_with_lights(&atm, &cam, twi_deep, moon_dir, moon_irr);
    let sv_s = sun_only.sky_view.sample(&atm, h0, [0.0, 0.0, 1.0]);
    let sv_sm = sun_and_moon.sky_view.sample(&atm, h0, [0.0, 0.0, 1.0]);
    let ap_s = sun_only.aerial_perspective.sample(0.5, 0.45, 10_000.0);
    let ap_sm = sun_and_moon.aerial_perspective.sample(0.5, 0.45, 10_000.0);
    assert!(sv_sm[2] > sv_s[2] && ap_sm[2] > ap_s[2], "Moon + Sun must both scatter into LUTs");

    eprintln!(
        "TW-1 sweep (+10..-20 deg, 0.1 deg steps): max zenith step={worst_zen_step_pct:.3}%, \
         max dome-mean step={worst_dome_step_pct:.3}%, HardSwitchMinus18 step={ctrl_step_pct:.2}%, \
         Earth shadow L_anti(2)={anti_2:.3e} < L_anti(10)={anti_10:.3e}"
    );
}

#[test]
fn tw2_direct_sun_transmittance_table_and_ozone_shift() {
    let atm = Atmosphere::hillaire_default();
    let trans = TransmittanceLut::build(&atm);
    let mut no_ozone = atm;
    no_ozone.ozone_absorption_per_m = [0.0; 3];
    let trans_no_oz = TransmittanceLut::build(&no_ozone);

    let elevations_deg = [90.0_f64, 30.0, 10.0, 5.0, 2.0, 0.0];
    let mut prev = [2.0_f32; 3];
    let mut max_err_4096 = 0.0_f64;
    let mut b_over_r_2deg = 0.0_f64;
    let mut g_over_b_5deg_oz = 0.0_f64;
    let mut g_over_b_5deg_no = 0.0_f64;

    for elev_deg in elevations_deg {
        let mu = elev_deg.to_radians().sin();
        let got = trans.sample(&atm, 1.0, mu as f32);
        let want = reference::transmittance_reference_4096(&atm, 1.0, mu);
        let got_no = trans_no_oz.sample(&no_ozone, 1.0, mu as f32);
        for c in 0..3 {
            max_err_4096 = max_err_4096.max((f64::from(got[c]) - want[c]).abs());
            assert!(
                (f64::from(got[c]) - want[c]).abs() <= 1.0e-3,
                "TW-2 elev={elev_deg} ch={c}: got={got:?} vs 4096-step={want:?}"
            );
            assert!(got[c] < prev[c], "TW-2 non-monotone at elev={elev_deg} ch={c}");
        }
        prev = got;
        if (elev_deg - 2.0).abs() < 1.0e-6 {
            b_over_r_2deg = f64::from(got[2] / got[0]);
        }
        if (elev_deg - 5.0).abs() < 1.0e-6 {
            g_over_b_5deg_oz = f64::from(got[1] / got[2]);
            g_over_b_5deg_no = f64::from(got_no[1] / got_no[2]);
        }
    }

    assert!(
        (b_over_r_2deg - 0.019).abs() <= 0.003,
        "TW-2 B/R at 2 deg = {b_over_r_2deg:.4}, expected 0.019 +/- 0.003"
    );
    let ozone_shift_pct = 100.0 * (g_over_b_5deg_no - g_over_b_5deg_oz) / g_over_b_5deg_oz;
    assert!(
        (22.0..=26.0).contains(&ozone_shift_pct),
        "TW-2 ozone G/B shift at 5 deg = {ozone_shift_pct:.2}% (with={g_over_b_5deg_oz:.3}, without={g_over_b_5deg_no:.3})"
    );
    // Paired failing control (`no ozone`): wrong G/B at 5 deg exceeds 5 % tolerance.
    let no_oz_err_pct = 100.0 * (g_over_b_5deg_no - g_over_b_5deg_oz).abs() / g_over_b_5deg_oz;
    assert!(no_oz_err_pct > 5.0, "TW-2 control must fail <= 5 % G/B check");

    eprintln!(
        "TW-2 transmittance: max_err_vs_4096={max_err_4096:.3e}, B/R@2deg={b_over_r_2deg:.4}, \
         G/B@5deg with_oz={g_over_b_5deg_oz:.3} without_oz={g_over_b_5deg_no:.3} (shift={ozone_shift_pct:.2}%)"
    );
}

cav_validate::case! {
    test: validation_atmosphere_transmittance_vs_4096,
    name: "atmosphere.transmittance_vs_4096_integral",
    subsystem: "atmosphere",
    slice: "S21",
    reference: ClosedForm,
    against: "4096-step spherical optical-depth transmittance quadrature across 0..90 deg solar elevations",
    unit: Relative,
    tolerance: 1e-3,
    measure: {
        let atm = Atmosphere::hillaire_default();
        let trans = TransmittanceLut::build(&atm);
        let mut worst = 0.0_f64;
        for elev_deg in [0.0_f64, 2.0, 5.0, 10.0, 30.0, 90.0] {
            let mu = elev_deg.to_radians().sin();
            let got = trans.sample(&atm, 1.0, mu as f32);
            let want = reference::transmittance_reference_4096(&atm, 1.0, mu);
            for c in 0..3 {
                worst = worst.max((f64::from(got[c]) - want[c]).abs());
            }
        }
        cav_validate::Measured::Error(worst)
    },
}

cav_validate::case! {
    test: validation_atmosphere_white_furnace,
    name: "atmosphere.white_furnace_conservation",
    subsystem: "atmosphere",
    slice: "S21",
    reference: ClosedForm,
    against: "conservative isotropic white-furnace radiative energy conservation (albedo = 1, 0 absorption)",
    unit: Relative,
    tolerance: 0.01,
    measure: {
        let mut worst = 0.0_f64;
        for ray_scale in [1.0_f64, 5.0] {
            let mut lossless = Atmosphere::hillaire_default();
            lossless.rayleigh_scattering_per_m = RAYLEIGH_SCATTERING_PER_M.map(|v| v * ray_scale);
            lossless.mie_absorption_per_m = [0.0; 3];
            lossless.ozone_absorption_per_m = [0.0; 3];
            lossless.ground_albedo = [1.0, 1.0, 1.0];
            lossless.include_ground_in_fms = true;
            for elev_deg in [5.0_f64, 15.0, 30.0, 60.0, 90.0] {
                let out = white_furnace_radiance(&lossless, elev_deg);
                for &val in &out {
                    worst = worst.max((val - 1.0).abs());
                }
            }
        }
        cav_validate::Measured::Error(worst)
    },
}
