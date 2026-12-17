//! An engine with a renderer beside it, for the CLI and the MCP server.
//!
//! The device is created on first use and kept: creating one costs a few tenths of a second, and
//! commands that draw nothing (`scenes`, `schema`, `exec`) should not need a GPU at all.

use cav_engine::Engine;
use cav_gpu::Gpu;
use cav_render::Renderer;

/// The longest a picture of a plot waits for the signal it shows, seconds of wall time. The dev
/// scenes' signals take well under a second; a picture drawn before the signal is whole says
/// "computing the signal" (or "stale" in its title) rather than showing nothing.
const PLOT_PATIENCE: std::time::Duration = std::time::Duration::from_secs(10);
/// How long a picture of a scene waits for its world's chunks and bricks to be made.
const WORLD_PATIENCE: std::time::Duration = std::time::Duration::from_secs(60);

/// One engine and, once something has been drawn, its device and pipelines.
pub struct Session {
    pub engine: Engine,
    gpu: Option<(Gpu, Renderer)>,
    /// The painter with no window, for panes that show plots.
    plots: Option<cav_plot::headless::Painter>,
}

impl Session {
    /// A fresh engine; no device yet.
    pub fn new() -> Self {
        let mut engine = Engine::new();
        // A client that prints numbers waits for them: a line that asks for a signal gets the
        // current scene's, or, after a minute, the last whole one marked stale.
        engine.set_patience(std::time::Duration::from_secs(60));
        // The engine does not draw: figures are cav-plot's.
        cav_plot::figure::install(&mut engine);
        // The profiler is read by `cav-debug`, not by the engine: `debug dump` and `profile …`.
        cav_debug::install(&mut engine);
        Self { engine, gpu: None, plots: None }
    }

    /// The device and the renderer, created the first time they are asked for.
    ///
    /// # Errors
    /// When no adapter is found or the device cannot be created.
    pub fn gpu(&mut self) -> Result<&(Gpu, Renderer), String> {
        if self.gpu.is_none() {
            let gpu = Gpu::new()?;
            let renderer = Renderer::new(&gpu);
            self.gpu = Some((gpu, renderer));
        }
        Ok(self.gpu.as_ref().expect("just created"))
    }

    /// Loads a library scene or a scene file, as the command the engine journals. The name or
    /// path is taken whole, spaces and all: it never passes through the console's words.
    ///
    /// # Errors
    /// When the scene cannot be found or read, or the engine refuses it.
    pub fn load(&mut self, scene: &str) -> Result<(), String> {
        match cav_sim::load(scene) {
            Ok(spec) => self.engine.apply(cav_engine::Command::load(spec)),
            Err(why) => {
                // A scene that cannot be read is a refusal like any other: it goes in the log.
                self.engine.note(cav_engine::Level::Error, cav_engine::Subsystem::Engine, why.0.clone());
                Err(why.0)
            }
        }
    }

    /// Draws what a pane shows as a PNG: its view of the engine's scene with the selection
    /// highlighted, or its plot.
    ///
    /// A viewport that is not in the figure is refused, in words that say how many there are:
    /// the engine keeps a view for every pane up to its cap ([`cav_engine::MAX_PANES`], so that a
    /// viewport that comes back has its camera, and [`cav_engine::Engine::frame`] answers for
    /// each), but a picture is of a viewport that is shown, as `figure view … @N` is.
    ///
    /// # Errors
    /// When there is no GPU, the figure has no such pane, or the read-back fails.
    pub fn render_png(&mut self, pane: usize, size: [u32; 2]) -> Result<Vec<u8>, String> {
        // Refusing a pane the figure does not show comes first, before a device is made for
        // nothing; then the engine says what the pane shows.
        let shown = self.engine.panes();
        if pane >= shown {
            return Err(format!("there is no pane {}; the figure has {shown}", pane + 1));
        }
        let frame = self.engine.frame(pane)?;
        if frame.content != cav_engine::PaneContent::Scene {
            self.engine.set_forward_enabled(true);
            // A plot is drawn by the code the application draws it with, once the signal it
            // shows is the scene's (or as it stands, saying so, if that takes longer than the wait).
            self.engine.settle(PLOT_PATIENCE);
            if self.plots.is_none() {
                self.plots = Some(cav_plot::headless::Painter::new(cav_plot::headless::context())?);
            }
            return self.plots.as_mut().expect("just created").plot_png(&self.engine, pane, size);
        }
        // The world's chunks and bricks this pane and the towers want, made before the picture.
        // The world's read, when an overlay draws its octree or a tower's cut; then its streaming
        // for what the cut names.
        if self.engine.needs_world_read() {
            self.engine.set_forward_enabled(true);
        }
        self.engine.settle_overlays(PLOT_PATIENCE);
        self.engine.set_background_streaming(false);
        let _ = self.engine.settle_world(WORLD_PATIENCE);
        self.gpu()?;
        let (gpu, renderer) = self.gpu.as_ref().expect("just created");
        let size = [size[0].max(1), size[1].max(1)];
        // A picture drawn once is a still one: no level is mid-swap, so no brick is dithered by the
        // seams' band (the owner's town at 400 m, the back buildings' notched edges).
        renderer
            .world_parts()
            .1
            .lock()
            .map_err(|_| "the world's renderer state is poisoned".to_string())?
            .at_rest = true;
        let mut rgba = renderer.render_rgba(gpu, self.engine.frame(pane)?, size)?;
        // The legends the application paints in the pane's corner, made from what is drawn: the
        // field's at the bottom right and the tree overlay's above it.
        let frame = self.engine.frame(pane)?;
        if let Some(voxels) = frame.voxels {
            let style = cav_plot::style::Style::screen();
            let measure = cav_plot::fonts::Outlines;
            let keys: Vec<_> = [
                cav_plot::voxels::legend(voxels, frame.scene, &style, &measure),
                cav_plot::voxels::tree_legend(voxels, &style, &measure),
            ]
            .into_iter()
            .flatten()
            .collect();
            if !keys.is_empty() && self.plots.is_none() {
                self.plots = Some(cav_plot::headless::Painter::new(cav_plot::headless::context())?);
            }
            // At the application's size on a picture up to 960 wide, and larger on a larger one.
            let scale = (size[0] as f32 / 960.0).max(1.0);
            let margin = (8.0 * scale) as u32;
            let mut bottom = size[1].saturating_sub(margin);
            for key in keys {
                let w = (key.size[0] * scale).ceil() as u32;
                let h = (key.size[1] * w as f32 / key.size[0]).round() as u32;
                let painter = self.plots.as_mut().expect("just created");
                let pixels = painter.drawing_rgba(&key, [w, h], Default::default())?;
                let (x0, y0) = (size[0].saturating_sub(margin + w), bottom.saturating_sub(h));
                paste(&mut rgba, size, &pixels, [w, h], [x0, y0]);
                bottom = y0.saturating_sub(margin);
            }
        }
        cav_render::encode_png(&rgba, size)
    }
}

/// Copies the picture `pixels` (`[w, h]`, RGBA8) into `rgba` (a picture `size`) with its top
/// left at `at`, over what is there by its alpha; what falls outside is left out.
fn paste(rgba: &mut [u8], size: [u32; 2], pixels: &[u8], [w, h]: [u32; 2], at: [u32; 2]) {
    for y in 0..h.min(size[1].saturating_sub(at[1])) {
        for x in 0..w.min(size[0].saturating_sub(at[0])) {
            let from = ((y * w + x) * 4) as usize;
            let to = (((at[1] + y) * size[0] + at[0] + x) * 4) as usize;
            let a = u32::from(pixels[from + 3]);
            for c in 0..3 {
                let (s, d) = (u32::from(pixels[from + c]), u32::from(rgba[to + c]));
                rgba[to + c] = ((s * a + d * (255 - a)) / 255) as u8;
            }
            rgba[to + 3] = 255;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_viewport_that_is_not_shown_is_not_drawn() {
        // TASK-S20-06 (found by the GPU tier after S20 raised the engine's cap to twelve kept
        // views): a picture of a pane the figure does not show is refused before any device is
        // made, in words that say how many the figure has. Control: the engine itself still
        // answers for that pane's kept view, which is why the refusal has to be here.
        let mut session = Session::new();
        for pane in [1, 8, 11, 12, 40] {
            let why = session.render_png(pane, [64, 48]).unwrap_err();
            assert_eq!(why, format!("there is no pane {}; the figure has 1", pane + 1));
        }
        assert!(session.gpu.is_none() && session.plots.is_none(), "refused before a device is made");
        assert!(session.engine.frame(8).is_ok(), "control: the engine keeps a view for pane 9");
        session.engine.run_line("panes 4").unwrap();
        assert_eq!(session.render_png(4, [64, 48]).unwrap_err(), "there is no pane 5; the figure has 4");
    }
}
