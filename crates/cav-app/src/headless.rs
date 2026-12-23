//! The whole application drawn with no window: the same [`Shell::ui`] the window runs, laid out
//! by an egui context of our own and painted by `cav-plot`'s windowless painter into a texture.
//!
//! This is how screenshots and the UI's GPU tests are made. Nothing here opens a window or takes
//! the focus.

use std::sync::Arc;

pub use cav_plot::headless::input;
use cav_plot::headless::{FRAME_DT, Painter};

use crate::panes::{GpuPanes, PaneSurface};
use crate::shell::Shell;
use crate::theme;

/// An egui context styled as the application's, for running frames with no window.
#[must_use]
pub fn context() -> egui::Context {
    let ctx = egui::Context::default();
    theme::apply(&ctx);
    ctx
}

/// Runs frames of the shell: one per entry of `frames`, each with that entry's events. Returns the
/// last frame's output. Time advances by a sixtieth of a second per frame from `*clock`.
pub fn run_frames(
    ctx: &egui::Context,
    shell: &mut Shell,
    surface: &mut dyn PaneSurface,
    size: [u32; 2],
    clock: &mut f64,
    frames: Vec<Vec<egui::Event>>,
) -> egui::FullOutput {
    let mut last = None;
    for events in frames {
        *clock += FRAME_DT;
        let mut output = ctx.run_ui(input(size, *clock, events), |ui| shell.ui(ui, surface));
        // Nothing is painted here, so the font atlas updates have nowhere to go.
        output.textures_delta.clear();
        last = Some(output);
    }
    last.expect("at least one frame")
}

/// The application's renderer with no window.
pub struct Headless {
    painter: Painter,
    panes: GpuPanes,
}

impl Headless {
    /// Creates the device and the renderers.
    ///
    /// # Errors
    /// When there is no adapter or no device.
    pub fn new() -> Result<Self, String> {
        let painter = Painter::new(context())?;
        let mut panes = GpuPanes::new(painter.gpu.clone(), Arc::clone(&painter.egui));
        // A headless picture is taken once: the world's meshes are made whole in it.
        panes.complete = true;
        Ok(Self { painter, panes })
    }

    /// The adapter in use, for the About box and the timings.
    #[must_use]
    pub fn adapter(&self) -> String {
        self.painter.gpu.adapter_report().to_string()
    }

    /// How many times a pane has been drawn since the start.
    #[must_use]
    pub const fn pane_draws(&self) -> u64 {
        self.panes.draws
    }

    /// Shared [`cav_gpu::Gpu`] device of this headless session.
    #[must_use]
    pub const fn gpu(&self) -> &cav_gpu::Gpu {
        &self.painter.gpu
    }

    /// Populates `ledger` with CPU subsystem reports (`engine`, mesh caches, `"ui.textures"`) and
    /// GPU resource categories (`WorldBricks`, `ChunkMeshes`, `Targets`, `Ui`, …).
    pub fn memory(&self, engine: &cav_engine::Engine, ledger: &mut cav_prof::memory::MemoryLedger) {
        engine.memory(ledger);
        self.panes.cpu_mesh_memory(ledger);
        self.painter.memory(ledger);
    }

    /// Runs `frames` frames of input (each a list of events) and returns the last one as RGBA8
    /// pixels, `size[0] × size[1] × 4` bytes, rows top to bottom.
    ///
    /// # Errors
    /// When the read-back fails.
    pub fn render(
        &mut self,
        shell: &mut Shell,
        size: [u32; 2],
        frames: Vec<Vec<egui::Event>>,
    ) -> Result<Vec<u8>, String> {
        let size = [size[0].max(1), size[1].max(1)];
        let mut output = None;
        for events in frames {
            self.painter.clock += FRAME_DT;
            let mut frame = self
                .painter
                .ctx
                .run_ui(input(size, self.painter.clock, events), |ui| shell.ui(ui, &mut self.panes));
            // Every frame's texture changes must reach the renderer, not only the last frame's.
            self.painter.take_textures(&mut frame);
            output = Some(frame);
        }
        let output = output.ok_or("no frames to render")?;
        self.painter.paint(output, size, theme::BACKGROUND)
    }

    /// One plot pane of `engine` as a PNG: see [`Painter::plot_png`].
    ///
    /// # Errors
    /// As [`Painter::plot_png`].
    pub fn plot_png(
        &mut self,
        engine: &cav_engine::Engine,
        pane: usize,
        size: [u32; 2],
    ) -> Result<Vec<u8>, String> {
        self.painter.plot_png(engine, pane, size)
    }

    /// A screenshot: a dozen frames so everything settles, the last one encoded as a PNG.
    ///
    /// # Errors
    /// When the read-back or the encoding fails.
    pub fn screenshot(&mut self, shell: &mut Shell, size: [u32; 2]) -> Result<Vec<u8>, String> {
        // Enough frames for panels to settle and for a window's fade-in to finish. A pointer asked
        // for (`pointer x y`) is moved to its point of the active pane once that pane is laid out.
        let rgba = match shell.pointer_at {
            Some([x, y]) => {
                self.render(shell, size, vec![Vec::new(); 2])?;
                let pane = shell
                    .layout()
                    .canvases
                    .get(shell.engine.active_pane())
                    .copied()
                    .unwrap_or(egui::Rect::NOTHING);
                let at = pane.min + egui::vec2(x * pane.width(), y * pane.height());
                let mut frames = vec![Vec::new(); 10];
                frames[0].push(egui::Event::PointerMoved(at));
                self.render(shell, size, frames)?
            }
            None => self.render(shell, size, vec![Vec::new(); 12])?,
        };
        cav_render::encode_png(&rgba, [size[0].max(1), size[1].max(1)])
    }
}

#[cfg(all(test, feature = "prof"))]
mod tests {
    use std::sync::{Mutex, PoisonError};

    use super::*;
    use crate::panes::NoSurface;
    use cav_prof::check::{
        ATTRIBUTION_FLOOR, TOP_TWO_SELF_SHARE_FLOOR, check_grain_rule, check_snapshot_clock_and_nesting,
        evaluate_frame_l1_attribution,
    };

    static APP_PROF_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn pr_p6a_headless_shell_frame_attribution_and_omission_control() {
        let _guard = APP_PROF_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let mut shell = Shell::new();
        shell.engine.hold_workers(true);
        shell.engine.set_background_streaming(false);
        shell.run("load point").unwrap();
        shell.run("mosaic \"AB;CD\"").unwrap();
        shell.run("show signal @2").unwrap();
        shell.run("show flight @3").unwrap();

        let ctx = context();
        let mut clock = 0.0;
        let size = [1440, 900];
        // Warm up first frame (font atlas & layout cache) before measuring steady frames.
        run_frames(&ctx, &mut shell, &mut NoSurface, size, &mut clock, vec![Vec::new(); 2]);

        cav_prof::reset();
        cav_prof::with_state(cav_prof::State::Spans, || {
            run_frames(&ctx, &mut shell, &mut NoSurface, size, &mut clock, vec![Vec::new(); 12]);
        });
        let base = cav_prof::snapshot();
        assert_eq!(check_snapshot_clock_and_nesting(&base), Ok(()));
        assert_eq!(check_grain_rule(&base), Ok(()));

        let rep = evaluate_frame_l1_attribution(&base);
        assert_eq!(rep.frame_count, 12);
        assert!(
            rep.median_share >= ATTRIBUTION_FLOOR,
            "PR-P6a UI frame attribution {:.3} < {:.2}: {rep:?}",
            rep.median_share,
            ATTRIBUTION_FLOOR
        );
        let (top1, top2, top_share) = rep.top_two_l1.expect("at least two L1 panel spans");
        assert!(
            top_share >= TOP_TWO_SELF_SHARE_FLOOR,
            "top two L1 spans ({top1}, {top2}) share {top_share:.3} < 0.15"
        );

        // Failing control (`PR-P6a`): muting the two hottest L1 spans drops attribution below 90%.
        cav_prof::reset();
        cav_prof::with_state(cav_prof::State::Spans, || {
            cav_prof::with_muted_callsites(&[top1, top2], || {
                run_frames(&ctx, &mut shell, &mut NoSurface, size, &mut clock, vec![Vec::new(); 12]);
            });
        });
        let muted = cav_prof::snapshot();
        let ctrl = evaluate_frame_l1_attribution(&muted);
        assert!(
            ctrl.median_share < ATTRIBUTION_FLOOR,
            "PR-P6a control failed: omitting ({top1}, {top2}) still had median_share = {:.3} >= 0.90",
            ctrl.median_share
        );
    }
}

#[cfg(test)]
mod bench_wave8c {
    use super::*;
    use crate::panes::NoSurface;
    use cav_engine::{Command, Target};

    #[test]
    #[ignore = "paired Wave 8C release CPU microbenchmark"]
    fn opt_wave8c_bench_shell_ui() {
        let size = [1440, 900];
        let frames = 200usize;
        for scene in ["sway-garden", "aegean-village", "alpine-valley"] {
            for (sel_label, target) in [("none", None), ("body1", Some(Target::Body(1)))] {
                let mut shell = Shell::new();
                shell.engine.hold_workers(true);
                shell.engine.set_background_streaming(false);
                shell.run(&format!("load {scene}")).unwrap();
                shell.apply(Command::Select(target));

                let ctx = context();
                let mut clock = 0.0;
                // Warm up egui panel layout and font atlas.
                run_frames(&ctx, &mut shell, &mut NoSurface, size, &mut clock, vec![Vec::new(); 5]);

                let started = web_time::Instant::now();
                run_frames(&ctx, &mut shell, &mut NoSurface, size, &mut clock, vec![Vec::new(); frames]);
                let total_ms = started.elapsed().as_secs_f64() * 1e3;
                let per_frame_ms = total_ms / frames as f64;
                eprintln!(
                    "OPT_WAVE8C_SHELL_UI scene={scene} selection={sel_label} frames={frames} \
                     total_ms={total_ms:.2} mean_ms={per_frame_ms:.4}"
                );
            }
        }
    }

    #[test]
    #[ignore = "paired Wave 8H release CPU microbenchmark"]
    fn opt_wave8h_bench_ui() {
        use std::hint::black_box;

        let size = [1440, 900];
        let frames = 200usize;
        for scene in ["sway-garden", "aegean-village", "alpine-valley"] {
            for (sel_label, prof_open) in [("idle", false), ("profiler_open", true)] {
                let mut shell = Shell::new();
                shell.engine.hold_workers(true);
                shell.engine.set_background_streaming(true);
                shell.run(&format!("load {scene}")).unwrap();
                shell.profiler.set_open(prof_open);

                let ctx = context();
                let mut clock = 0.0;
                run_frames(&ctx, &mut shell, &mut NoSurface, size, &mut clock, vec![Vec::new(); 10]);

                let started = web_time::Instant::now();
                run_frames(&ctx, &mut shell, &mut NoSurface, size, &mut clock, vec![Vec::new(); frames]);
                let total_ms = started.elapsed().as_secs_f64() * 1e3;
                let per_frame_ms = total_ms / frames as f64;
                let (engine_step_ms, ui_mean_ms) =
                    if prof_open { shell.profiler.live_phase_means() } else { (0.0, per_frame_ms) };
                eprintln!(
                    "OPT_WAVE8H_UI scene={scene} mode={sel_label} frames={frames} \
                     total_ms={total_ms:.2} mean_ms={per_frame_ms:.4} engine_step_ms={engine_step_ms:.4} ui_ms={ui_mean_ms:.4}"
                );
            }
        }

        for scene in ["alpine-valley", "aegean-village"] {
            let mut shell = Shell::new();
            shell.engine.hold_workers(true);
            shell.engine.set_background_streaming(true);
            shell.run(&format!("load {scene}")).unwrap();
            let spec = shell.engine.spec_arc();
            let iters = 200usize;
            let t0 = web_time::Instant::now();
            for _ in 0..iters {
                let notes = cav_render::decimation(black_box(&spec));
                black_box(notes.len());
            }
            let dec_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let t1 = web_time::Instant::now();
            for _ in 0..iters {
                let w = crate::header::warnings(black_box(&shell), 0);
                black_box(w.len());
            }
            let warn_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let t2 = web_time::Instant::now();
            for _ in 0..iters {
                let dec = shell.cached_decimation();
                black_box(dec.len());
            }
            let cached_dec_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!(
                "OPT_WAVE8H_HEADER scene={scene} decimation_us={dec_us:.2} \
                 warnings_us={warn_us:.2} cached_dec_us={cached_dec_us:.4}"
            );
        }

        // FocusTree reset + swap vs new + take benchmark
        let big = crate::actions::table().big_scopes();
        let iters = 5000usize;
        let mut tree = crate::keyboard::FocusTree::new(&big);
        let mut building = crate::keyboard::FocusTree::new(&big);
        let t0 = web_time::Instant::now();
        for _ in 0..iters {
            building.reset(&big);
            for i in 0..150 {
                let id = format!("tree/row/body {i}");
                building.add("tree", &id, "body", crate::keyboard::Kind::Button);
                building.place(
                    &id,
                    egui::Rect::from_min_size(egui::pos2(0.0, i as f32 * 20.0), egui::vec2(100.0, 20.0)),
                );
            }
            std::mem::swap(&mut tree, &mut building);
            black_box(tree.len());
        }
        let ft_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("OPT_WAVE8H_FOCUSTREE mode=after_reset_swap iters={iters} mean_us={ft_us:.2}");
    }
}
