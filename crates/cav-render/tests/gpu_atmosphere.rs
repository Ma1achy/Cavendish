//! GPU parity, paired failing controls, memory-ledger and timestamp-cost tests for the four
//! atmosphere lookup tables (`TASK-S21-28`, `T-ATM1`, `docs/slices/S21/TASK-S21-28-report.md`).
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_atmosphere --no-run`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator (`cargo xtask gpu`).
//!
//! ## Pass criteria (written before the first GPU run)
//! 1. **A2, texel-by-texel GPU vs CPU `f32` twin (`<= 1e-3`):** for both a daytime `50 km` clear
//!    sky (`30°` solar elevation) and a below-horizon twilight state (`-3°` solar elevation), every
//!    single texel and `(R, G, B, A)` channel of the `256 × 64` transmittance LUT, `32 × 32`
//!    multiple-scattering LUT, `200 × 100` sky-view LUT and `32 × 32 × 32` aerial-perspective
//!    volume (`70 176` texels, `280 704` floats per state) agrees with
//!    [`cav_core::atmosphere::AtmosphereLuts::build`] within **`1e-3`** absolute. Two consecutive
//!    rebuilds produce bit-identical bytes.
//!    *Controls:*
//!    - planting `AtmosphereGpu::set_fault(1)` (dropping `Ψ_ms` in sky-view and aerial perspective)
//!      exceeds `1e-3`;
//!    - switching scattering off (`rayleigh = 0`, `mie_s = 0`) yields identically `0.0` RGB
//!      in-scatter on the GPU and differs from the clear-sky twin by `> 1e-3`.
//! 2. **A7, GPU memory ledger and timestamp cost:** all four `rgba32float` textures
//!    (`TOTAL_LUT_BYTES = 1 122 816 B`) and the uniform buffer (`176 B`) are accounted in
//!    [`Gpu::memory`], temporary read-back buffers drop back to `0` live bytes, `PR-M3`
//!    cross-check passes, 8 rebuild cycles leave GPU live bytes and counts bit-identical, and the
//!    median GPU pass time of the four compute dispatches (`gpu.atmosphere.*`) is measured with
//!    [`GpuTimer`] and reported against Hillaire 2020's `0.3 ms` GTX 1080 figure.

use std::time::Duration;

use cav_core::atmosphere::{AerialCamera, Atmosphere, AtmosphereLuts};
use cav_gpu::{Gpu, GpuOptions, wgpu};
use cav_prof::memory::{GpuMemoryKind, MemoryLedger, check_gpu_ledger_vs_backend};
use cav_render::atmosphere::{AtmosphereGpu, AtmosphereUniform, TOTAL_LUT_BYTES};
use cav_render::gpu_time::GpuTimer;

fn sun_vec(elev_deg: f32, az_deg: f32) -> [f32; 3] {
    let e = elev_deg.to_radians();
    let a = az_deg.to_radians();
    [e.cos() * a.sin(), e.cos() * a.cos(), e.sin()]
}

fn max_abs_diff(a: &[[f32; 4]], b: &[[f32; 4]]) -> f32 {
    assert_eq!(a.len(), b.len(), "LUT texel count mismatch");
    let mut worst = 0.0_f32;
    for (ta, tb) in a.iter().zip(b) {
        for c in 0..4 {
            let d = (ta[c] - tb[c]).abs();
            assert!(d.is_finite(), "non-finite texel difference: gpu={ta:?} cpu={tb:?}");
            worst = worst.max(d);
        }
    }
    worst
}

fn rebuild_and_read(
    gpu: &Gpu,
    atmo_gpu: &mut AtmosphereGpu,
    atm: &Atmosphere,
    cam: &AerialCamera,
    sun: [f32; 3],
) -> AtmosphereLuts {
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    atmo_gpu.rebuild(gpu, &mut encoder, atm, cam, sun);
    gpu.queue.submit([encoder.finish()]);
    atmo_gpu.read_all(gpu, cam.max_distance_m).expect("read back 4 atmosphere LUTs")
}

#[test]
fn gpu_all_four_atmosphere_luts_match_cpu_f32_twin_within_1e_minus_3_and_fault_fails() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let mut atmo_gpu = AtmosphereGpu::new(&gpu);
    let cam = AerialCamera::default();

    for (label, atm, sun) in [
        ("clear 50 km daytime (+30 deg)", Atmosphere::clear_50km(), sun_vec(30.0, 25.0)),
        ("Hillaire default twilight (-3 deg)", Atmosphere::hillaire_default(), sun_vec(-3.0, 280.0)),
    ] {
        let cpu = AtmosphereLuts::build(&atm, &cam, sun);
        let got1 = rebuild_and_read(&gpu, &mut atmo_gpu, &atm, &cam, sun);
        let got2 = rebuild_and_read(&gpu, &mut atmo_gpu, &atm, &cam, sun);
        assert_eq!(got1, got2, "{label}: two consecutive GPU rebuilds must be bit-identical");

        let d_trans = max_abs_diff(&got1.transmittance.texels, &cpu.transmittance.texels);
        let d_ms = max_abs_diff(&got1.multi_scatter.texels, &cpu.multi_scatter.texels);
        let d_sky = max_abs_diff(&got1.sky_view.texels, &cpu.sky_view.texels);
        let d_ap = max_abs_diff(&got1.aerial_perspective.texels, &cpu.aerial_perspective.texels);
        let worst = d_trans.max(d_ms).max(d_sky).max(d_ap);

        eprintln!(
            "atmosphere parity ({label}): transmittance={d_trans:.3e}, multiscatter={d_ms:.3e}, \
             sky_view={d_sky:.3e}, aerial={d_ap:.3e}, worst={worst:.3e}"
        );
        assert!(
            worst <= 1.0e-3,
            "A2 failed ({label}): GPU LUTs diverge from CPU f32 twin by {worst:.3e} > 1e-3"
        );
    }

    // Control 1: planted shader fault (`fault = 1`, zeroing `Psi_ms` in sky-view & aerial) breaks 1e-3.
    let clear = Atmosphere::clear_50km();
    let sun_day = sun_vec(45.0, 10.0);
    let cpu_clear = AtmosphereLuts::build(&clear, &cam, sun_day);
    atmo_gpu.set_fault(1);
    let faulty = rebuild_and_read(&gpu, &mut atmo_gpu, &clear, &cam, sun_day);
    atmo_gpu.set_fault(0);
    let d_sky_fault = max_abs_diff(&faulty.sky_view.texels, &cpu_clear.sky_view.texels);
    let d_ap_fault = max_abs_diff(&faulty.aerial_perspective.texels, &cpu_clear.aerial_perspective.texels);
    assert!(
        d_sky_fault > 1.0e-3 && d_ap_fault > 1.0e-3,
        "A2 control 1: planted fault must break 1e-3 in sky_view ({d_sky_fault:.3e}) and aerial ({d_ap_fault:.3e})"
    );

    // Control 2: scattering coefficients = 0 yields identically 0 RGB in-scatter in SkyView and
    // AerialPerspective on the GPU (even over reflective ground `albedo = 0.3`), `MultiScattering`
    // is identically 0 when `ground_albedo = 0.0` as well, and SkyView breaks 1e-3 against the
    // clear-sky twin.
    let mut no_scatter = clear;
    no_scatter.rayleigh_scattering_per_m = [0.0; 3];
    no_scatter.mie_scattering_per_m = [0.0; 3];
    let dark = rebuild_and_read(&gpu, &mut atmo_gpu, &no_scatter, &cam, sun_day);
    for t in &dark.sky_view.texels {
        assert_eq!([t[0], t[1], t[2]], [0.0, 0.0, 0.0]);
    }
    for t in &dark.aerial_perspective.texels {
        assert_eq!([t[0], t[1], t[2]], [0.0, 0.0, 0.0]);
    }
    assert!(max_abs_diff(&dark.sky_view.texels, &cpu_clear.sky_view.texels) > 1.0e-2);

    let mut no_scatter_dark_gnd = no_scatter;
    no_scatter_dark_gnd.ground_albedo = [0.0; 3];
    let dark_gnd = rebuild_and_read(&gpu, &mut atmo_gpu, &no_scatter_dark_gnd, &cam, sun_day);
    for t in &dark_gnd.multi_scatter.texels {
        assert_eq!([t[0], t[1], t[2]], [0.0, 0.0, 0.0]);
    }
}

#[test]
fn gpu_atmosphere_lut_rebuild_cost_and_memory_ledger() {
    let gpu = Gpu::with_options(GpuOptions { timing: true, statistics: false })
        .expect("the GPU tier needs an adapter");
    let mut atmo_gpu = AtmosphereGpu::new(&gpu);
    let timer = GpuTimer::new(&gpu);
    let atm = Atmosphere::clear_50km();
    let cam = AerialCamera::default();

    // 1. Memory ledger check before and across 8 rebuild cycles (PR-M3 & PR-M2a).
    let mut ledger_c3 = MemoryLedger::empty();
    let mut ledger_c8 = MemoryLedger::empty();
    for cycle in 1..=8 {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        atmo_gpu.rebuild(&gpu, &mut encoder, &atm, &cam, sun_vec(20.0 + cycle as f32, 0.0));
        gpu.queue.submit([encoder.finish()]);
        gpu.wait_idle().expect("wait_idle");
        let _ = gpu.backend_memory();
        if cycle == 3 {
            gpu.memory(&mut ledger_c3);
        } else if cycle == 8 {
            gpu.memory(&mut ledger_c8);
        }
    }
    assert_eq!(ledger_c8.gpu_kind(GpuMemoryKind::Other).live_bytes, TOTAL_LUT_BYTES);
    assert_eq!(ledger_c8.gpu_kind(GpuMemoryKind::Other).live_count, 4);
    assert_eq!(ledger_c8.gpu_kind(GpuMemoryKind::Globals).live_bytes, size_of::<AtmosphereUniform>() as u64);
    assert_eq!(
        ledger_c3.gpu_live_bytes(),
        ledger_c8.gpu_live_bytes(),
        "8 rebuild cycles must allocate zero extra GPU bytes"
    );
    let backend = gpu.backend_memory();
    if backend.total_bytes() > 0 {
        let check = check_gpu_ledger_vs_backend(ledger_c8.gpu_live_bytes(), backend.total_bytes());
        assert!(check.passed, "PR-M3 ledger vs backend failed: {check:?} (backend={backend:?})");
    }

    // 2. Timestamp cost measurement across 16 timed rebuilds (4 warm-up + 12 measured).
    if !timer.available() {
        eprintln!(
            "gpu_atmosphere timing: adapter `{}` does not support TIMESTAMP_QUERY",
            gpu.adapter_report()
        );
        return;
    }

    for iter in 0..16 {
        let mut ft = timer.begin_frame(&gpu);
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        ft.frame_begin(&mut encoder);
        atmo_gpu.rebuild_timed(
            &gpu,
            &mut encoder,
            &atm,
            &cam,
            sun_vec(15.0 + iter as f32 * 2.0, 35.0),
            Some(&mut ft),
        );
        ft.frame_end(&mut encoder);
        ft.resolve(&mut encoder);
        gpu.queue.submit([encoder.finish()]);
        ft.submitted(&gpu);
        assert!(timer.settle(&gpu, Duration::from_secs(2)), "GpuTimer settle timed out");
    }

    let results = timer.drain_results();
    assert!(results.len() >= 12, "expected at least 12 timed frames, got {}", results.len());
    let measured = &results[results.len() - 12..];

    let median_of = |mut vals: Vec<f64>| -> f64 {
        vals.sort_by(f64::total_cmp);
        0.5 * (vals[vals.len() / 2 - 1] + vals[vals.len() / 2])
    };
    let scope_med =
        |name: &str| -> f64 { median_of(measured.iter().map(|r| r.scope_ms(name).unwrap_or(0.0)).collect()) };

    let ms_trans = scope_med("gpu.atmosphere.transmittance");
    let ms_multi = scope_med("gpu.atmosphere.multiscatter");
    let ms_sky = scope_med("gpu.atmosphere.sky_view");
    let ms_aerial = scope_med("gpu.atmosphere.aerial");
    let ms_pass_sum = median_of(measured.iter().map(|r| r.pass_sum_ms()).collect());
    let ms_frame = median_of(measured.iter().map(|r| r.frame_ms).collect());

    eprintln!(
        "atmosphere GPU LUT rebuild cost on `{}` (median of 12 runs, Hillaire GTX 1080 estimate 0.30 ms):\n\
         - transmittance (256x64)   : {ms_trans:.4} ms\n\
         - multiscatter  (32x32)    : {ms_multi:.4} ms\n\
         - sky_view      (200x100)  : {ms_sky:.4} ms\n\
         - aerial        (32x32x32) : {ms_aerial:.4} ms\n\
         - pass sum                 : {ms_pass_sum:.4} ms\n\
         - encoder frame            : {ms_frame:.4} ms",
        gpu.adapter_report()
    );

    assert!((0.0..25.0).contains(&ms_pass_sum), "unreasonable GPU pass time {ms_pass_sum} ms");
}
