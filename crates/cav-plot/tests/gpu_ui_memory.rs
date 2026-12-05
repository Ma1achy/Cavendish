//! `Headless::memory` keeps egui's GPU textures out of the CPU owner list (PR #373 re-review M1).
//! A `gpu_` test: it needs an adapter, so it runs on the owner's PC.

use cav_plot::headless::Painter;
use cav_prof::memory::{GpuMemoryKind, MemoryLedger};

#[test]
fn gpu_ui_textures_are_gpu_bytes_not_cpu_owners() {
    let ctx = egui::Context::default();
    let headless = Painter::new(ctx.clone()).expect("a GPU adapter");
    let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
        ui.label("memory ledger");
    });
    headless.take_textures(&mut output);
    headless.paint(output, [64, 64], egui::Color32::BLACK).expect("paint");
    let mut ledger = MemoryLedger::new();
    ledger.set_allocator(10_000_000, 10_000_000);
    headless.memory(&mut ledger);
    let ui = ledger.gpu_kind(GpuMemoryKind::Ui).live_bytes;
    assert!(ui > 0, "the font atlas is live UI VRAM");
    assert!(ledger.owner("ui.textures").is_none(), "UI VRAM is not a CPU owner");
    assert_eq!(ledger.owners_total_bytes(), 0);
    assert_eq!(ledger.unaccounted_bytes(), 10_000_000, "CPU unaccounted is untouched by VRAM");
    // Control: recording the VRAM as a CPU owner (the old wiring) moves the unaccounted figure.
    let mut polluted = ledger.clone();
    polluted.record("ui.textures", ui, None);
    assert_eq!(polluted.unaccounted_bytes(), 10_000_000 - ui as i64);
}
