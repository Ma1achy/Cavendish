//! GPU parity, near-L0-to-coarse-brick join seam, directional solar in-scattering, data-look byte
//! invariance, GPU memory-ledger and paired failing-control tests for surface aerial perspective
//! (`TASK-S21-29`, `docs/slices/S21/TASK-S21-29-report.md`).
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_aerial --no-run`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator
//! (`cargo test -p cav-render --test gpu_aerial -- --nocapture`).
//!
//! ## Pre-registered pass criteria (`AP-1` to `AP-5`)
//! 1. **`AP-4`, data-look byte-for-byte invariance:** when `ResolvedLook.aerial_perspective == false`
//!    (`LookSpec::data()`, `None`, non-`Shaded` styles `Flat` / `Wireframe` / `XRay` / `Paper`, or
//!    `LookSpec { aerial_perspective: false, .. }`), zero `AtmosphereGpu` LUTs are allocated on a
//!    data-only renderer, and rendered PNG bytes on `town`, `town-colour` and `thin3d` are
//!    byte-for-byte identical before and after a beauty draw on the same `Renderer`. *Controls:*
//!    `LookSpec::beauty()` (`aerial_perspective: true`) shifts distant `400 m` world surface pixels
//!    away from `aerial_perspective: false`, and PR 437's flat blend (`aerial_perspective: false,
//!    sky: false, fog_density = 0.0015`) washes the `400 m` surface toward constant
//!    `Daylight.horizon` identically in solar and anti-solar views.
//! 2. **`AP-3`, near-L0-mesh (`chunk_runs`) to far-coarse-brick (`brick_runs`) join seam test:**
//!    across a `level == 0` chunk to `level >= 1` coarse-brick join on a uniform horizontal plateau
//!    (located to the exact screen row via the `overlay.bands` level-tint map, tested in both
//!    default `QuadArena` `vs_quad` and `per_chunk_draw` `vs_chunk` pipelines, at default `V = 50 km`
//!    and hazy `fog_density = 0.003`), rendered sRGB pixels straddling the join differ by **`<= 2`
//!    sRGB codes (`0..2`)** per channel. *Control:* `WorldGpu::aerial_near_only = true` (omitting
//!    aerial perspective on `level >= 1` coarse-brick runs) opens a visible join step of **`> 10`
//!    sRGB codes** (`> 2` codes).
//! 3. **`AP-1`, `AP-2`, `AP-5`, GPU vs CPU `f32` twin parity (`<= 2` sRGB codes), solar
//!    directionality and ledger:** rendered surface pixels (`1x` and `4x` MSAA) agree within `<= 2`
//!    sRGB codes per channel of [`cav_render::aerial::Aerial::apply`] + [`cav_render::daylight::tone`]
//!    across distances `6 m`, `80 m`, `400 m` and `1 600 m`, looking toward vs away from the sun
//!    (`L_toward > L_away` on a dark distant wall, whereas PR 437's flat fog has `0` azimuthal
//!    difference), in default `V = 50 km` (`2..4 %` extinction at `400 m`), Hillaire `178.2 km`
//!    (`0.6..1.7 %`), and `fog_density = 0.0015` (`V ≈ 2.5 km`, `45.1 % ± 2 %`), in both
//!    `Perspective` (Euclidean eye distance) and `Orthographic` (view-axis depth); two consecutive
//!    frames are byte-identical, and `PR-M3` `GpuLedger` matches `wgpu` backend counters with zero
//!    drift over 8 rebuild cycles. *Controls:* planting `sky.aerial_fault = 1` (mirrored froxel `u`)
//!    or evaluating orthographic off-axis distance as Euclidean eye distance breaks `<= 2` codes.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::atmosphere::{Atmosphere, AtmosphereLuts};
use cav_core::time::Time;
use cav_core::voxel::world::{Brick, ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_prof::memory::{GpuMemoryKind, MemoryLedger, check_gpu_ledger_vs_backend};
use cav_render::aerial::Aerial;
use cav_render::atmosphere::TOTAL_LUT_BYTES;
use cav_render::daylight::{self, Daylight};
use cav_render::sky::{DEFAULT_OBSERVER_HEIGHT_M, Sky, SkyCamera};
use cav_render::world::BANDS;
use cav_render::{BACKGROUND_SRGB, Camera, Frame, Renderer};
use cav_sim::look::LookSpec;
use cav_sim::world::World;
use cav_sim::world::clipmap::{Seams, WorldFrame, ring};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec, dev};

const SIZE: [u32; 2] = [320, 180];

fn sun_vec(elev_deg: f32, az_deg: f32) -> [f32; 3] {
    let e = elev_deg.to_radians();
    let a = az_deg.to_radians();
    [e.cos() * a.sin(), e.cos() * a.cos(), e.sin()]
}

fn encode_srgb8(linear: f32) -> u8 {
    let v = linear.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round() as u8
}

fn encode_srgb8_rgb(c: [f32; 3]) -> [u8; 3] {
    c.map(encode_srgb8)
}

fn decode_srgb(byte: u8) -> f32 {
    let v = f32::from(byte) / 255.0;
    if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn pixel_rgb(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 3] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2]]
}

fn max_channel_diff(a: [u8; 3], b: [u8; 3]) -> u8 {
    (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0)
}

fn luma_u8(rgb: [u8; 3]) -> f32 {
    let lin = rgb.map(decode_srgb);
    0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
}

fn bare_scene() -> SceneSpec {
    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.floor = None;
    scene.array.towers.clear();
    scene.bodies.clear();
    scene.world = None;
    scene
}

/// One full chunk (`32^3` cells at `pitch`, side `32 * pitch` metres) at chunk `[0, 0, 0]` with
/// palette colour `albedo`.
fn single_chunk_frame(pitch: f64, albedo: [u8; 3], world_id: u64) -> WorldFrame {
    let grid = WorldGrid { origin: Vec3::ZERO, pitch, supersample: 1 };
    let key = ChunkKey::new(0, 0, 0);
    let mut frame = WorldFrame {
        grid: Some(grid),
        colours: vec![albedo],
        ring: 16,
        levels: 1,
        world: world_id,
        ..WorldFrame::default()
    };
    let cells = ChunkCells {
        key,
        leaves: vec![cav_core::voxel::Leaf { key: 0, level: 5, count: 1, material: 0 }],
        palette: vec![0],
    };
    frame.chunks_mut().insert(key, Arc::new(cells));
    frame
}

/// Uniform horizontal plateau (`z = 0..16 m`, `x = -128..128 m`, `y = -64..512 m`) populated across
/// `level == 0` chunks (`16 m` side at `pitch = 0.5 m`) AND `level == 1` (`32 m`) and `level == 2`
/// (`64 m`) coarse bricks with `ring = 3`, so a camera near the south end sees an explicit `L0 -> L1`
/// join across the middle of the viewport.
fn plateau_seam_frame(albedo: [u8; 3]) -> WorldFrame {
    let pitch = 0.5; // L0 chunk = 16 m, L1 brick = 32 m, L2 brick = 64 m
    let grid = WorldGrid { origin: Vec3::ZERO, pitch, supersample: 1 };
    let full_chunk = |key: ChunkKey| {
        Arc::new(ChunkCells {
            key,
            leaves: vec![cav_core::voxel::Leaf { key: 0, level: 5, count: 1, material: 0 }],
            palette: vec![0],
        })
    };
    // Build a full `32^3` coarse `Brick` of material 0 so `L1` and `L2` bricks fill their entire
    // `32 m` / `64 m` boxes up to `z = 16 m` (`z` in `0..16 m` is `z_l0 = 0`, which is the lower
    // half `z_cell in 0..16` of `L1` brick `z = 0` and lower quarter `z_cell in 0..8` of `L2` `z = 0`!).
    let half_z_brick = |z_cells: u32, key: ChunkKey| -> Arc<Brick> {
        // Build `ChunkCells` covering `x in 0..32, y in 0..32, z in 0..z_cells`.
        let mut leaves = Vec::new();
        // `z_cells` is 16 (two `8^3` level-3 blocks per 8x8 column) or 8 (one `8^3` level-3 block).
        for bz in 0..(z_cells / 8) {
            for by in 0..4 {
                for bx in 0..4 {
                    leaves.push(cav_core::voxel::Leaf {
                        key: cav_core::voxel::morton::encode([bx * 8, by * 8, bz * 8]),
                        level: 3,
                        count: 1,
                        material: 0,
                    });
                }
            }
        }
        leaves.sort_by_key(|l| l.key);
        let cells = ChunkCells { key, leaves, palette: vec![0] };
        Arc::new(Brick::of_cells(&cells))
    };

    let mut chunks = BTreeMap::new();
    for y in -4..=24 {
        for x in -8..=7 {
            let key = ChunkKey::new(x, y, 0);
            chunks.insert(key, full_chunk(key));
        }
    }
    let mut bricks = BTreeMap::new();
    let mut surfaces = BTreeMap::new();
    let make_half_z_cb = |z_top: usize, level: u8, key: ChunkKey| {
        let mut cb = cav_core::voxel::coarse::CoarseBrick::empty(level, key);
        for z in 0..z_top {
            for y in 0..32 {
                for x in 0..32 {
                    let i = x + 32 * (y + 32 * z);
                    cb.fraction[i] = 1.0;
                    cb.material[i] = 0;
                }
            }
        }
        cb
    };
    let mut cbs_l1 = BTreeMap::new();
    for y in -3..=13 {
        for x in -5..=4 {
            let k1 = ChunkKey::new(x, y, 0);
            cbs_l1.insert(k1, make_half_z_cb(16, 1, k1));
        }
    }
    for y in -2..=12 {
        for x in -4..=3 {
            let k1 = ChunkKey::new(x, y, 0);
            bricks.insert((1, k1), half_z_brick(16, k1));
            let cb = &cbs_l1[&k1];
            let mut nb = cav_core::voxel::coarse::mesh::Neighbourhood::alone(cb);
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if (dx, dy) == (0, 0) {
                        continue;
                    }
                    let nk = ChunkKey::new(k1.x + i64::from(dx), k1.y + i64::from(dy), 0);
                    if let Some(ncb) = cbs_l1.get(&nk) {
                        nb = nb.with([dx, dy, 0], ncb);
                    }
                }
            }
            let mut sm = cav_core::voxel::coarse::mesh::surface_mesh(&nb, &[albedo]);
            sm.build_finer_skirts(cb);
            surfaces.insert((1, k1), Arc::new(sm));
        }
    }
    for y in -1..=6 {
        for x in -2..=1 {
            let k2 = ChunkKey::new(x, y, 0);
            bricks.insert((2, k2), half_z_brick(8, k2));
        }
    }

    WorldFrame {
        grid: Some(grid),
        colours: vec![albedo],
        ring: 3,
        levels: 3,
        chunks: Arc::new(chunks),
        bricks: Arc::new(bricks),
        surfaces,
        world: 212_903,
        ..WorldFrame::default()
    }
}

fn small_dev_world_frame(spec: &SceneSpec) -> WorldFrame {
    let world_spec = spec.world.as_ref().expect("world scene");
    let world = World::new(world_spec);
    let mut chunks = BTreeMap::new();
    let mut bricks = BTreeMap::new();
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                let key = ChunkKey::new(x, y, z);
                if let Some(chunk) = world.chunk(key).expect("voxelise chunk") {
                    let cells = Arc::new(ChunkCells::of(&chunk));
                    chunks.insert(key, cells);
                }
            }
        }
    }
    // Populate coarse octree levels `1..=7` around the origin so a `distance = 400 m` camera's
    // clipmap rings reach the origin patch even on `0.1 m`-pitch `thin3d` (`3.2 m * 2^7 = 409.6 m`).
    for lvl in 1..=7 {
        for bz in -1..=0 {
            for by in -1..=0 {
                for bx in -1..=0 {
                    let bkey = ChunkKey::new(bx, by, bz);
                    if let Some(b) = world.brick(lvl, bkey) {
                        bricks.insert((lvl, bkey), Arc::new(b));
                    }
                }
            }
        }
    }
    WorldFrame {
        grid: Some(world.grid),
        colours: world.colours.clone(),
        glow: world.glow.clone(),
        colour_rules: world.colour_rules.clone(),
        ring: ring(world_spec.lod.error_px),
        levels: 8,
        extent: world.extent(),
        chunks: Arc::new(chunks),
        bricks: Arc::new(bricks),
        world: world_spec.hash(),
        pending: 0,
        waiting: HashSet::new(),
        ..WorldFrame::default()
    }
}

fn render_rgba(
    gpu: &Gpu,
    renderer: &Renderer,
    scene: &SceneSpec,
    world: Option<&WorldFrame>,
    view: &ViewSpec,
) -> Vec<u8> {
    renderer
        .render_rgba(
            gpu,
            Frame {
                scene,
                view,
                highlight: None,
                time: Time::ZERO,
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world,
                lod: None,
            },
            SIZE,
        )
        .expect("render_rgba")
}

fn render_png(
    gpu: &Gpu,
    renderer: &Renderer,
    scene: &SceneSpec,
    world: Option<&WorldFrame>,
    view: &ViewSpec,
) -> Vec<u8> {
    renderer
        .render_png(
            gpu,
            Frame {
                scene,
                view,
                highlight: None,
                time: Time::ZERO,
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world,
                lod: None,
            },
            SIZE,
        )
        .expect("render_png")
}

fn set_daylight(renderer: &Renderer, daylight: Daylight) {
    let (_, world) = renderer.world_parts();
    world.lock().unwrap_or_else(std::sync::PoisonError::into_inner).daylight = daylight;
}

#[test]
fn gpu_ap4_data_look_and_non_shaded_styles_are_byte_for_byte_invariant() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let bg_linear = BACKGROUND_SRGB.map(decode_srgb);

    for (label, mut scene) in
        [("town", dev::town()), ("town-colour", dev::town_colour()), ("thin3d", dev::thin3d())]
    {
        scene.array.towers.clear();
        let wf = small_dev_world_frame(&scene);

        let mut base_view =
            ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
        base_view.target = [0.0, 0.0, 2.0];
        base_view.pitch = 16.0;
        base_view.distance = 400.0;

        let renderer_data = Renderer::new(&gpu);
        let view_none = ViewSpec { look: None, ..base_view.clone() };
        let view_data = ViewSpec { look: Some(LookSpec::data()), ..base_view.clone() };

        let png_none = render_png(&gpu, &renderer_data, &scene, Some(&wf), &view_none);
        let png_data = render_png(&gpu, &renderer_data, &scene, Some(&wf), &view_data);
        assert_eq!(png_none, png_data, "{label}: no-look and data-look PNGs must be byte-identical");
        assert!(
            !renderer_data.sky_gpu().lock().unwrap().has_atmosphere_luts(),
            "{label}: data-only renderer must allocate zero AtmosphereGpu LUTs"
        );

        renderer_data.set_background_colour(Some(bg_linear));
        let png_flat_bg = render_png(&gpu, &renderer_data, &scene, Some(&wf), &view_data);
        renderer_data.set_background_colour(None);
        assert_eq!(png_data, png_flat_bg, "{label}: data look must keep exact BACKGROUND_SRGB clear");

        // Non-shaded styles never apply aerial perspective (`voxel_colour: false` isolates sky/aerial).
        let beauty_no_vc = LookSpec { voxel_colour: false, ..LookSpec::beauty() };
        for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
            let v_beauty = ViewSpec { style, look: Some(beauty_no_vc), ..base_view.clone() };
            let v_plain = ViewSpec { style, look: Some(LookSpec::data()), ..base_view.clone() };
            assert_eq!(
                render_png(&gpu, &renderer_data, &scene, Some(&wf), &v_beauty),
                render_png(&gpu, &renderer_data, &scene, Some(&wf), &v_plain),
                "{label} {style:?}: non-shaded draw must not run aerial perspective or sky"
            );
        }
        assert!(!renderer_data.sky_gpu().lock().unwrap().has_atmosphere_luts());

        // Draw aerial perspective on a non-AO look (`ambient_occlusion: false` so meshes are not
        // re-meshed with AO), verify surface pixels at 400 m shift, then confirm switching back to
        // `LookSpec::data()` on the same `Renderer` reproduces `png_data` byte for byte!
        let look_ap = LookSpec { daylight: true, sky: true, aerial_perspective: true, ..LookSpec::data() };
        let look_no_ap = LookSpec { aerial_perspective: false, ..look_ap };
        let rgba_ap = render_rgba(
            &gpu,
            &renderer_data,
            &scene,
            Some(&wf),
            &ViewSpec { look: Some(look_ap), ..base_view.clone() },
        );
        let rgba_no_ap = render_rgba(
            &gpu,
            &renderer_data,
            &scene,
            Some(&wf),
            &ViewSpec { look: Some(look_no_ap), ..base_view.clone() },
        );
        assert!(renderer_data.sky_gpu().lock().unwrap().has_atmosphere_luts());
        assert_ne!(
            rgba_ap, rgba_no_ap,
            "{label} @ 400 m: enabling aerial_perspective in clear 50 km air must shift distant world pixels"
        );

        let png_data_after = render_png(&gpu, &renderer_data, &scene, Some(&wf), &view_data);
        assert_eq!(
            png_data_after, png_data,
            "{label}: data-look PNG after a beauty aerial-perspective draw must stay byte-identical"
        );
    }
}

#[test]
fn gpu_ap3_near_l0_mesh_to_far_coarse_brick_join_has_no_seam() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let mut scene = bare_scene();
    scene.world = dev::town().world;
    let wf = plateau_seam_frame([180, 170, 155]);

    // Camera above the south end of the uniform `z = 16 m` plateau, looking north (`yaw = -90`,
    // `forward = +Y`) down at `18 deg` with `Seams::Off` so the `level == 0` chunk ring (`ring = 3`,
    // `16 m` chunks) meets `level == 1` (`32 m` coarse bricks) cleanly across a horizontal row near
    // the middle of the viewport.
    let mut base_view =
        ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    base_view.target = [0.0, 48.0, 16.0];
    base_view.yaw = -90.0;
    base_view.pitch = 18.0;
    base_view.distance = 48.0;
    base_view.seams = Seams::Off;

    // 1x MSAA avoids cross-row hardware sample averaging right on the join so any pipeline step
    // shows at full strength.
    let renderer = Renderer::with_samples(&gpu, 1);
    {
        let (_, world) = renderer.world_parts();
        let mut w = world.lock().unwrap();
        w.daylight = Daylight { sun_direction: sun_vec(28.0, 20.0), ..Daylight::BEAUTY };
    }

    // Locate the exact `L0 -> L1` transition row on the centre column `mid_x` using the unlit
    // `overlay.bands` level-tint draw (`BANDS[0]` = L0 chunk, `BANDS[1]` = L1 coarse brick).
    let mut bands_view = base_view.clone();
    bands_view.style = DrawStyle::Flat;
    bands_view.look = Some(LookSpec::data());
    bands_view.overlay.bands = true;
    let bands_rgba = render_rgba(&gpu, &renderer, &scene, Some(&wf), &bands_view);
    {
        let (_, world) = renderer.world_parts();
        let drawn = &world.lock().unwrap().drawn;
        assert!(drawn.iter().any(|&(lvl, _)| lvl == 0), "expected L0 chunks drawn");
        assert!(drawn.iter().any(|&(lvl, _)| lvl == 1), "expected L1 coarse bricks drawn");
    }

    let band_l0 = encode_srgb8_rgb(BANDS[0]);
    let band_l1 = encode_srgb8_rgb(BANDS[1]);
    let mid_x = SIZE[0] / 2;
    let mut join_rows: Option<(u32, u32)> = None;
    // Scan from bottom (near camera, L0) upward (farther north, L1).
    for y in (8..(SIZE[1] - 8)).rev() {
        let px_near = pixel_rgb(&bands_rgba, SIZE[0], mid_x, y);
        let px_far = pixel_rgb(&bands_rgba, SIZE[0], mid_x, y - 1);
        if max_channel_diff(px_near, band_l0) <= 2 && max_channel_diff(px_far, band_l1) <= 2 {
            join_rows = Some((y, y - 1));
            break;
        }
    }
    let (y_l0, y_l1) = join_rows.expect("expected an explicit L0 -> L1 join row along centre column");

    // Beauty look without AO/voxel-colour noise so the uniform plateau isolates surface lighting +
    // aerial perspective across `vs_quad` (`per_chunk_draw = false`) and `vs_chunk` (`true`).
    let seam_look = LookSpec { daylight: true, sky: true, aerial_perspective: true, ..LookSpec::data() };
    let mut shaded_view = base_view;
    shaded_view.look = Some(seam_look);

    for per_chunk_draw in [false, true] {
        // Construct a fresh 1x MSAA renderer per draw path so `per_chunk_draw = true` meshes
        // L0 chunks with per-chunk vertex/index buffers (`GpuMesh.buffers = Some(...)`) on the
        // first draw rather than reusing QuadArena-only (`buffers = None`) cached L0 entries.
        let mode_renderer = Renderer::with_samples(&gpu, 1);
        {
            let (_, world) = mode_renderer.world_parts();
            let mut w = world.lock().unwrap();
            w.per_chunk_draw = per_chunk_draw;
        }
        for fog_density in [0.0_f32, 0.003_f32] {
            {
                let (_, world) = mode_renderer.world_parts();
                let mut w = world.lock().unwrap();
                w.per_chunk_draw = per_chunk_draw;
                w.aerial_near_only = false;
                w.daylight = Daylight { sun_direction: sun_vec(28.0, 20.0), fog_density, ..Daylight::BEAUTY };
            }
            let rgba = render_rgba(&gpu, &mode_renderer, &scene, Some(&wf), &shaded_view);
            // Check 5 columns across the plateau around `mid_x`.
            let mut worst_join_diff = 0_u8;
            for dx in [-40_i32, -20, 0, 20, 40] {
                let x = (mid_x as i32 + dx) as u32;
                let p0 = pixel_rgb(&rgba, SIZE[0], x, y_l0);
                let p1 = pixel_rgb(&rgba, SIZE[0], x, y_l1);
                let diff = max_channel_diff(p0, p1);
                worst_join_diff = worst_join_diff.max(diff);
                assert!(
                    diff <= 2,
                    "AP-3 seam failed (per_chunk_draw={per_chunk_draw}, fog_density={fog_density}, x={x}, \
                     y_l0={y_l0}->y_l1={y_l1}): L0={p0:?} vs L1={p1:?} (diff={diff} > 2)"
                );
            }
            eprintln!(
                "AP-3 join (per_chunk_draw={per_chunk_draw}, fog_density={fog_density}): \
                 rows ({y_l0}->{y_l1}) worst diff = {worst_join_diff} / 255"
            );
        }

        // Paired failing control (`AP-3`): omitting aerial perspective on `level >= 1` coarse-brick
        // runs (`aerial_near_only = true`) opens a > 10 sRGB-code seam across the exact same join!
        {
            let (_, world) = mode_renderer.world_parts();
            let mut w = world.lock().unwrap();
            w.per_chunk_draw = per_chunk_draw;
            w.aerial_near_only = true;
            w.daylight =
                Daylight { sun_direction: sun_vec(28.0, 20.0), fog_density: 0.003, ..Daylight::BEAUTY };
        }
        let ctrl_rgba = render_rgba(&gpu, &mode_renderer, &scene, Some(&wf), &shaded_view);
        let c0 = pixel_rgb(&ctrl_rgba, SIZE[0], mid_x, y_l0);
        let c1 = pixel_rgb(&ctrl_rgba, SIZE[0], mid_x, y_l1);
        let ctrl_diff = max_channel_diff(c0, c1);
        assert!(
            ctrl_diff > 10,
            "AP-3 control (per_chunk_draw={per_chunk_draw}): aerial_near_only=true must expose > 10 codes \
             across L0/L1 join, got L0={c0:?} vs L1={c1:?} (diff={ctrl_diff})"
        );
    }

    // `I3`: Beauty-look (`ambient_occlusion: true`, `voxel_colour: true`) L0 -> L1 shading parity on a
    // vertical wall (`BlendFaces::Steep` blending material 0 green `[60, 170, 60]` to material 1 rock
    // `[150, 140, 125]`) meeting the horizontal floor (90° concave AO crease): `fs_surface` on `L1`
    // `SurfaceArena` must apply BOTH `surface_voxel_colour` (steep rock blend) and `shade_ao` (concave
    // crease darkening), matching `L0` `QuadArena`!
    let mut beauty_wf = wf.clone();
    beauty_wf.world = 212_904;
    beauty_wf.colours = vec![[60, 170, 60], [150, 140, 125]];
    // Material 0 blends to material 1 (`target + 1 = 2.0`) on steep faces (`flags = 1 << 1 = 2.0`).
    beauty_wf.colour_rules = vec![[0.0, 2.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4]];
    // Build an L-shaped wall+floor in `L1` `(0, 4, 0)` (drawn in `L1` right beyond the `L0` ring) so
    // vertical steep wall (`x < 16, z >= 16`) blends to rock and crease (`x == 16, z == 16`) has AO = 2.0.
    let k1_wall = ChunkKey::new(0, 4, 0);
    {
        let mut cb = cav_core::voxel::coarse::CoarseBrick::empty(1, k1_wall);
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    if z < 16 || x < 8 {
                        cb.fraction[x + 32 * (y + 32 * z)] = 1.0;
                    }
                }
            }
        }
        let sm = cav_core::voxel::coarse::mesh::surface_mesh(
            &cav_core::voxel::coarse::mesh::Neighbourhood::alone(&cb),
            &beauty_wf.colours,
        );
        assert!(
            sm.vertices.iter().any(|v| v.ao >= 160),
            "I3: L1 wall-floor crease must carry concave dual-cell AO >= 1.9 (ao_u8 >= 160)"
        );
        beauty_wf.surfaces.insert((1, k1_wall), Arc::new(sm));
    }
    let beauty_renderer = Renderer::new(&gpu);
    set_daylight(
        &beauty_renderer,
        Daylight { sun_direction: sun_vec(45.0, 90.0), fog_density: 0.0, ..Daylight::BEAUTY },
    );
    let mut wall_view =
        ViewSpec::framing(&scene, NamedView::East, Projection::Perspective, DrawStyle::Shaded);
    // At `pitch = 0.5 m`, `L1` brick `(0, 4, 0)` spans `x ∈ [0, 32], y ∈ [128, 160], z ∈ [0, 32]`,
    // with its `+X`-facing vertical cliff wall at `x = 8 m, y ∈ [128, 160], z ∈ [16, 32]`.
    wall_view.target = [8.0, 144.0, 24.0];
    wall_view.pitch = 0.0;
    wall_view.distance = 16.0;
    wall_view.look = Some(LookSpec::beauty());
    let wall_lod =
        cav_sim::world::lod_view::LodFrame { list: Some(vec![(1, k1_wall)]), ..Default::default() };
    let render_wall = |wf_arg: &WorldFrame| {
        beauty_renderer
            .render_rgba(
                &gpu,
                Frame {
                    scene: &scene,
                    view: &wall_view,
                    highlight: None,
                    time: Time::ZERO,
                    content: PaneContent::Scene,
                    span: None,
                    voxels: None,
                    world: Some(wf_arg),
                    lod: Some(&wall_lod),
                },
                SIZE,
            )
            .expect("render_rgba wall")
    };
    let with_rules = render_wall(&beauty_wf);
    let mut no_rules_wf = beauty_wf.clone();
    no_rules_wf.world = 212_905;
    no_rules_wf.colour_rules.clear();
    let without_rules = render_wall(&no_rules_wf);
    let p_with = pixel_rgb(&with_rules, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
    let p_without = pixel_rgb(&without_rules, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
    assert!(
        max_channel_diff(p_with, p_without) > 15,
        "I3: fs_surface must apply voxel_colour steep rock blend on L1 smooth wall ({p_with:?} vs unblended green {p_without:?})"
    );
}

/// Target-relative hit position on the wall passing through `view.target` perpendicular to
/// `camera.forward` at pixel centre `(px, py)` (valid for both `Perspective` and `Orthographic`
/// because `Camera::half_height = view.distance * slope` in both projections).
fn wall_hit_rel_target(cam: &Camera, px: u32, py: u32) -> [f32; 3] {
    let aspect = f64::from(SIZE[0]) / f64::from(SIZE[1]);
    let u = (f64::from(px) + 0.5) / f64::from(SIZE[0]);
    let v = (f64::from(py) + 0.5) / f64::from(SIZE[1]);
    let sx = 2.0 * u - 1.0;
    let sy = 1.0 - 2.0 * v;
    let pos = cam.right * (sx * cam.half_height * aspect) + cam.up * (sy * cam.half_height);
    pos.to_f32()
}

#[test]
fn gpu_ap5_aerial_perspective_matches_cpu_f32_twin_and_is_brighter_toward_sun() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let scene = bare_scene();
    // Sun due north (`+Y`) at `25 deg` elevation: `NamedView::South` looks `+Y` (toward the sun),
    // while `NamedView::North` looks `-Y` (away from the sun).
    let sun_north = sun_vec(25.0, 0.0);
    let ap_look = LookSpec { daylight: true, sky: true, aerial_perspective: true, ..LookSpec::data() };

    // `(distance_m, pitch_m)` chosen so `32 * pitch_m` fills the entire `320 x 180` viewport with
    // margin at `distance_m` (`half_width / half_side <= 0.71`), keeping every sampled pixel far
    // inside the flat wall even under 4x MSAA.
    let cases: [(f64, f64, u64); 4] =
        [(6.0, 0.25, 212_910), (80.0, 4.0, 212_911), (400.0, 20.0, 212_912), (1_600.0, 80.0, 212_913)];
    let sample_pixels: [(u32, u32); 5] = [
        (SIZE[0] / 2, SIZE[1] / 2),
        (24, 24),
        (SIZE[0] - 25, 24),
        (24, SIZE[1] - 25),
        (SIZE[0] - 25, SIZE[1] - 25),
    ];

    let aspect = f64::from(SIZE[0]) / f64::from(SIZE[1]);

    for samples in [1_u32, 4_u32] {
        let renderer = Renderer::with_samples(&gpu, samples);
        let mut worst_diff = 0_u8;

        for fog_density in [0.0_f32, 0.0015_f32] {
            let daylight = Daylight { sun_direction: sun_north, fog_density, ..Daylight::BEAUTY };
            set_daylight(&renderer, daylight);
            let sky_cfg = renderer.sky_gpu().lock().unwrap().sky;
            let eff_atm = sky_cfg.atmosphere.with_fog_density(f64::from(fog_density));

            for &(dist_m, pitch_m, base_id) in &cases {
                let side = 32.0 * pitch_m;
                let albedo = [150_u8, 142, 130];
                let albedo_lin = albedo.map(decode_srgb);
                let wf = single_chunk_frame(pitch_m, albedo, base_id + (samples as u64) * 100);

                for (named, target_y, normal) in [
                    (NamedView::South, 0.0_f64, [0.0_f32, -1.0, 0.0]),
                    (NamedView::North, side, [0.0_f32, 1.0, 0.0]),
                ] {
                    let mut view =
                        ViewSpec::framing(&scene, named, Projection::Perspective, DrawStyle::Shaded);
                    view.target = [0.5 * side, target_y, 0.5 * side];
                    view.distance = dist_m;
                    view.look = Some(ap_look);

                    let rgba1 = render_rgba(&gpu, &renderer, &scene, Some(&wf), &view);
                    if samples == 1 && (dist_m - 400.0).abs() < 1.0e-6 && named == NamedView::South {
                        let rgba2 = render_rgba(&gpu, &renderer, &scene, Some(&wf), &view);
                        assert_eq!(
                            rgba1, rgba2,
                            "consecutive aerial-perspective draws must be byte-identical"
                        );
                    }

                    let cam = Camera::for_scene(&view, aspect, &scene, true);
                    let obs_h = sky_cfg.observer_height_m(&scene, &cam);
                    assert_eq!(obs_h, DEFAULT_OBSERVER_HEIGHT_M);
                    let sky_cam = SkyCamera::of(&cam, SIZE, obs_h);
                    let luts = AtmosphereLuts::build(&eff_atm, &sky_cam.to_aerial_camera(), sun_north);
                    let aerial = Aerial::new(&eff_atm, SIZE, obs_h, sky_cfg.lut_radiance_scale());
                    let light = daylight.light(normal);
                    let surface_lit: [f32; 3] = std::array::from_fn(|c| albedo_lin[c] * light[c]);
                    let eye_f = cam.eye.to_f32();
                    let fwd_f = cam.forward.to_f32();

                    for (px, py) in sample_pixels {
                        let got = pixel_rgb(&rgba1, SIZE[0], px, py);
                        let pos = wall_hit_rel_target(&cam, px, py);
                        let ap_lin = aerial.apply(
                            &luts.aerial_perspective,
                            surface_lit,
                            pos,
                            eye_f,
                            fwd_f,
                            false,
                            px,
                            py,
                        );
                        let want = encode_srgb8_rgb(daylight::tone(ap_lin));
                        let diff = max_channel_diff(got, want);
                        worst_diff = worst_diff.max(diff);
                        assert!(
                            diff <= 2,
                            "AP-5 twin parity failed (samples={samples}, fog={fog_density}, d={dist_m} m, \
                             {named:?}, px=({px},{py})): GPU {got:?} vs CPU twin {want:?} (diff={diff} > 2)"
                        );
                    }
                }
            }
        }
        eprintln!("AP-5 GPU vs CPU f32 twin (samples={samples}): worst sRGB diff = {worst_diff} / 255");
    }

    // 1b. Hillaire's cleaner default (`V = 178.2 km`, `0.6..1.7 %` extinction at `400 m`):
    //     exercises `Sky { atmosphere: Atmosphere::hillaire_default(), ..Sky::default() }` on GPU.
    let renderer = Renderer::with_samples(&gpu, 1);
    {
        renderer.sky_gpu().lock().unwrap().sky =
            Sky { atmosphere: Atmosphere::hillaire_default(), ..Sky::default() };
    }
    let hillaire_daylight = Daylight { sun_direction: sun_north, fog_density: 0.0, ..Daylight::BEAUTY };
    set_daylight(&renderer, hillaire_daylight);
    let side_400 = 32.0 * 20.0;
    let grey_wall = single_chunk_frame(20.0, [150, 142, 130], 212_919);
    let mut hillaire_view =
        ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    hillaire_view.target = [0.5 * side_400, 0.0, 0.5 * side_400];
    hillaire_view.distance = 400.0;
    hillaire_view.look = Some(ap_look);
    let hillaire_rgba = render_rgba(&gpu, &renderer, &scene, Some(&grey_wall), &hillaire_view);
    let hillaire_cam = Camera::for_scene(&hillaire_view, aspect, &scene, true);
    let hillaire_sky = renderer.sky_gpu().lock().unwrap().sky;
    let hillaire_sky_cam = SkyCamera::of(&hillaire_cam, SIZE, DEFAULT_OBSERVER_HEIGHT_M);
    let hillaire_luts =
        AtmosphereLuts::build(&hillaire_sky.atmosphere, &hillaire_sky_cam.to_aerial_camera(), sun_north);
    let hillaire_aerial = Aerial::new(
        &hillaire_sky.atmosphere,
        SIZE,
        DEFAULT_OBSERVER_HEIGHT_M,
        hillaire_sky.lut_radiance_scale(),
    );
    let grey_lin = [150_u8, 142, 130].map(decode_srgb);
    let south_light = hillaire_daylight.light([0.0, -1.0, 0.0]);
    let grey_lit: [f32; 3] = std::array::from_fn(|c| grey_lin[c] * south_light[c]);
    let got_hil = pixel_rgb(&hillaire_rgba, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
    let want_hil = encode_srgb8_rgb(daylight::tone(hillaire_aerial.apply(
        &hillaire_luts.aerial_perspective,
        grey_lit,
        wall_hit_rel_target(&hillaire_cam, SIZE[0] / 2, SIZE[1] / 2),
        hillaire_cam.eye.to_f32(),
        hillaire_cam.forward.to_f32(),
        false,
        SIZE[0] / 2,
        SIZE[1] / 2,
    )));
    assert!(
        max_channel_diff(got_hil, want_hil) <= 2,
        "AP-5 Hillaire 178 km parity failed: GPU {got_hil:?} vs twin {want_hil:?}"
    );
    {
        renderer.sky_gpu().lock().unwrap().sky = Sky::default();
    }

    // 2. `AP-2` on GPU: on a horizontal `-Z` underside deck (`normal = [0, 0, -1]`, `albedo = [220, 220, 220]`
    //    so `surface_lit` is identical in all azimuths and sits well above `daylight_tone`'s `< 0.08`
    //    chromatic dark toe) at `distance = 400 m` and upward camera ray `view.pitch = -20 deg`
    //    (`camera.forward.z = +sin(20 deg)`, within `5 deg` of the `+25 deg` `+Y` sun in the Mie aureole
    //    when looking north via `NamedView::South`), `toward_view` renders strictly brighter in luminance
    //    and every RGB channel than `away_view` (`NamedView::North`), whereas PR 437's flat blend renders
    //    identical pixels in both directions!
    let neutral_plateau = single_chunk_frame(20.0, [220, 220, 220], 212_920);
    let plateau_centre = [0.5 * side_400, 0.5 * side_400, 0.0];
    for fog_density in [0.0_f32, 0.0015_f32] {
        set_daylight(&renderer, Daylight { sun_direction: sun_north, fog_density, ..Daylight::BEAUTY });
        let mut toward_view =
            ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
        toward_view.target = plateau_centre;
        toward_view.pitch = -20.0;
        toward_view.distance = 400.0;
        toward_view.look = Some(ap_look);

        let mut away_view =
            ViewSpec::framing(&scene, NamedView::North, Projection::Perspective, DrawStyle::Shaded);
        away_view.target = plateau_centre;
        away_view.pitch = -20.0;
        away_view.distance = 400.0;
        away_view.look = Some(ap_look);

        let rgba_toward = render_rgba(&gpu, &renderer, &scene, Some(&neutral_plateau), &toward_view);
        let rgba_away = render_rgba(&gpu, &renderer, &scene, Some(&neutral_plateau), &away_view);
        let px_toward = pixel_rgb(&rgba_toward, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
        let px_away = pixel_rgb(&rgba_away, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
        assert!(
            luma_u8(px_toward) > luma_u8(px_away)
                && px_toward[0] > px_away[0]
                && px_toward[1] > px_away[1]
                && px_toward[2] > px_away[2],
            "AP-2 failed at 400 m (fog={fog_density}): toward-sun {px_toward:?} must exceed away-from-sun {px_away:?}"
        );
    }

    // Paired failing control (`AP-2`): PR 437's flat blend (`sky: false, aerial_perspective: false,
    // fog_density = 0.0015`) produces zero azimuthal difference (`px_toward == px_away`).
    let flat_fog_look = LookSpec { daylight: true, ..LookSpec::data() };
    set_daylight(&renderer, Daylight { sun_direction: sun_north, fog_density: 0.0015, ..Daylight::BEAUTY });
    let mut flat_toward =
        ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    flat_toward.target = plateau_centre;
    flat_toward.pitch = -20.0;
    flat_toward.distance = 400.0;
    flat_toward.look = Some(flat_fog_look);
    let mut flat_away =
        ViewSpec::framing(&scene, NamedView::North, Projection::Perspective, DrawStyle::Shaded);
    flat_away.target = plateau_centre;
    flat_away.pitch = -20.0;
    flat_away.distance = 400.0;
    flat_away.look = Some(flat_fog_look);
    let flat_px_toward = pixel_rgb(
        &render_rgba(&gpu, &renderer, &scene, Some(&neutral_plateau), &flat_toward),
        SIZE[0],
        SIZE[0] / 2,
        SIZE[1] / 2,
    );
    let flat_px_away = pixel_rgb(
        &render_rgba(&gpu, &renderer, &scene, Some(&neutral_plateau), &flat_away),
        SIZE[0],
        SIZE[0] / 2,
        SIZE[1] / 2,
    );
    assert_eq!(
        flat_px_toward, flat_px_away,
        "AP-2 control: PR 437 flat blend is azimuthally isotropic ({flat_px_toward:?} vs {flat_px_away:?})"
    );

    // 3. Orthographic projection parity (`dot(pos - eye, forward)` constant slab depth across the
    //    viewport) vs its paired failing control (wrongly using Euclidean `length(pos - eye)`).
    let ortho_daylight = Daylight { sun_direction: sun_north, fog_density: 0.15, ..Daylight::BEAUTY };
    set_daylight(&renderer, ortho_daylight);
    let bright_wall = single_chunk_frame(0.5, [240, 240, 240], 212_930); // 16 m side
    let mut ortho_view =
        ViewSpec::framing(&scene, NamedView::North, Projection::Orthographic, DrawStyle::Shaded);
    ortho_view.target = [8.0, 16.0, 8.0];
    ortho_view.distance = 6.0;
    ortho_view.look = Some(ap_look);
    let ortho_rgba = render_rgba(&gpu, &renderer, &scene, Some(&bright_wall), &ortho_view);
    let ortho_cam = Camera::for_scene(&ortho_view, aspect, &scene, true);
    let sky_cfg = renderer.sky_gpu().lock().unwrap().sky;
    let eff_ortho_atm = sky_cfg.atmosphere.with_fog_density(0.15);
    let ortho_sky_cam = SkyCamera::of(&ortho_cam, SIZE, DEFAULT_OBSERVER_HEIGHT_M);
    let ortho_luts = AtmosphereLuts::build(&eff_ortho_atm, &ortho_sky_cam.to_aerial_camera(), sun_north);
    let ortho_aerial =
        Aerial::new(&eff_ortho_atm, SIZE, DEFAULT_OBSERVER_HEIGHT_M, sky_cfg.lut_radiance_scale());
    let bright_lin = [240_u8, 240, 240].map(decode_srgb);
    let north_light = ortho_daylight.light([0.0, 1.0, 0.0]);
    let bright_lit: [f32; 3] = std::array::from_fn(|c| bright_lin[c] * north_light[c]);

    let (opx, opy) = (SIZE[0] - 8, 8);
    let got_ortho = pixel_rgb(&ortho_rgba, SIZE[0], opx, opy);
    let opos = wall_hit_rel_target(&ortho_cam, opx, opy);
    let want_ortho = encode_srgb8_rgb(daylight::tone(ortho_aerial.apply(
        &ortho_luts.aerial_perspective,
        bright_lit,
        opos,
        ortho_cam.eye.to_f32(),
        ortho_cam.forward.to_f32(),
        true,
        opx,
        opy,
    )));
    let wrong_euclid = encode_srgb8_rgb(daylight::tone(ortho_aerial.apply(
        &ortho_luts.aerial_perspective,
        bright_lit,
        opos,
        ortho_cam.eye.to_f32(),
        ortho_cam.forward.to_f32(),
        false,
        opx,
        opy,
    )));
    assert!(
        max_channel_diff(got_ortho, want_ortho) <= 2,
        "AP-5 orthographic parity failed at ({opx},{opy}): GPU {got_ortho:?} vs twin {want_ortho:?}"
    );
    assert!(
        max_channel_diff(got_ortho, wrong_euclid) >= 5,
        "AP-5 orthographic control: wrong Euclidean distance must miss by >= 5 codes, got {got_ortho:?} vs {wrong_euclid:?}"
    );

    // 4. Planted shader fault control (`sky.aerial_fault = 1`, mirroring horizontal froxel `u`):
    //    put the `25 deg`-high sun near the right edge of the upward-pitched viewport (`az = 25 deg`)
    //    under moderate haze (`fog_density = 0.0004`, keeping `T_sun` strong through the 1.2 km Mie
    //    scale height) so the right side (`u ~ 0.95`, `theta ~ 3 deg`) sits inside the Mie solar
    //    aureole while the left side (`x = 16`, `u ~ 0.05`) sits ~46 deg away.
    let sun_east = sun_vec(25.0, 25.0);
    set_daylight(&renderer, Daylight { sun_direction: sun_east, fog_density: 0.0004, ..Daylight::BEAUTY });
    let mut cross_view =
        ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    cross_view.target = plateau_centre;
    cross_view.pitch = -22.0;
    cross_view.distance = 400.0;
    cross_view.look = Some(ap_look);
    let true_cross_rgba = render_rgba(&gpu, &renderer, &scene, Some(&neutral_plateau), &cross_view);
    {
        renderer.sky_gpu().lock().unwrap().sky.aerial_fault = 1;
    }
    let faulty_cross_rgba = render_rgba(&gpu, &renderer, &scene, Some(&neutral_plateau), &cross_view);
    {
        renderer.sky_gpu().lock().unwrap().sky.aerial_fault = 0;
    }
    let true_left = pixel_rgb(&true_cross_rgba, SIZE[0], 16, SIZE[1] / 2);
    let faulty_left = pixel_rgb(&faulty_cross_rgba, SIZE[0], 16, SIZE[1] / 2);
    assert!(
        max_channel_diff(true_left, faulty_left) > 2,
        "AP-5 fault control: aerial_fault=1 must break 2 sRGB codes on cross-sun pixel, got {faulty_left:?} vs {true_left:?}"
    );

    // 5. `PR-M3` & `PR-M2a` GPU memory ledger check across 8 camera/sun rebuild cycles: zero leaked
    //    buffers/textures and `TOTAL_LUT_BYTES` accounted in `GpuMemoryKind::Other`.
    let mut ledger_c3 = MemoryLedger::empty();
    let mut ledger_c8 = MemoryLedger::empty();
    for cycle in 1..=8 {
        set_daylight(
            &renderer,
            Daylight {
                sun_direction: sun_vec(18.0 + cycle as f32 * 2.0, cycle as f32 * 10.0),
                fog_density: 0.0,
                ..Daylight::BEAUTY
            },
        );
        let mut v = cross_view.clone();
        v.pitch = cycle as f64;
        let _ = render_rgba(&gpu, &renderer, &scene, Some(&neutral_plateau), &v);
        gpu.wait_idle().expect("wait_idle");
        let _ = gpu.backend_memory();
        if cycle == 3 {
            gpu.memory(&mut ledger_c3);
        } else if cycle == 8 {
            gpu.memory(&mut ledger_c8);
        }
    }
    assert!(
        ledger_c8.gpu_kind(GpuMemoryKind::Other).live_bytes >= TOTAL_LUT_BYTES,
        "AtmosphereGpu LUT bytes must be tracked in GpuMemoryKind::Other"
    );
    assert_eq!(
        ledger_c3.gpu_live_bytes(),
        ledger_c8.gpu_live_bytes(),
        "8 aerial-perspective rebuild cycles must allocate zero extra GPU bytes"
    );
    let backend = gpu.backend_memory();
    if backend.total_bytes() > 0 {
        let check = check_gpu_ledger_vs_backend(ledger_c8.gpu_live_bytes(), backend.total_bytes());
        assert!(check.passed, "PR-M3 ledger vs backend failed: {check:?} (backend={backend:?})");
    }
}
