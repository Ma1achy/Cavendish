//! GPU tier: each body draw mode draws its own picture (`docs/slices/S5.md` §3, D1; §7.12).
//! Every test here has `gpu_` in its name, which is how `cargo xtask gpu` finds it.

use std::sync::Arc;

use cav_core::voxel::cut::piece_surfaces;
use cav_gpu::Gpu;
use cav_render::{Frame, Renderer};
use cav_sim::body_draw::{BodyDraw, MAX_DRAWN_TRIANGLES, surface};
use cav_sim::voxel_view::{Extras, Look, VoxelFrame, voxel_frame_drawn};
use cav_sim::{DrawStyle, NamedView, Projection, SceneSpec, ViewSpec, dev};

const SIZE: [u32; 2] = [640, 480];

/// The scene's frame of its voxel bodies in `draw`, as the engine makes it.
fn frame(scene: &SceneSpec, view: &ViewSpec) -> VoxelFrame {
    let trees: Vec<_> = scene
        .bodies
        .iter()
        .map(|b| b.shape.as_ref().map(|s| Arc::new(s.tree(b.mass, &scene.materials).unwrap())))
        .collect();
    let surfaces: Vec<Extras> = scene
        .bodies
        .iter()
        .zip(&trees)
        .map(|(b, tree)| {
            let (Some(shape), Some(tree)) = (&b.shape, tree) else { return Extras::default() };
            let all: Vec<usize> = (0..tree.cuts.len()).collect();
            let solid = shape.kind.solid().unwrap();
            Extras {
                surface: Some(Arc::new(surface(&shape.kind).unwrap())),
                pieces: piece_surfaces(solid.as_ref(), tree, &all, MAX_DRAWN_TRIANGLES).ok().map(Arc::new),
                glow: None,
            }
        })
        .collect();
    let look = Look { colouring: view.colour, overlay: view.overlay, cutting: None, draw: view.body_draw };
    voxel_frame_drawn(scene, &trees, &surfaces, look, 0.0)
}

fn picture(gpu: &Gpu, renderer: &Renderer, scene: &SceneSpec, view: &ViewSpec) -> (Vec<u8>, f64) {
    let voxels = frame(scene, view);
    let frame = Frame {
        scene,
        view,
        highlight: None,
        time: cav_core::time::Time::ZERO,
        content: cav_sim::PaneContent::Scene,
        span: None,
        voxels: Some(&voxels),
        world: None,
        lod: None,
    };
    let started = std::time::Instant::now();
    let rgba = renderer.render_rgba(gpu, frame, SIZE).expect("render");
    (rgba, started.elapsed().as_secs_f64() * 1e3)
}

/// The fraction of pixels where two pictures differ by more than `tolerance` in some channel.
fn differ(a: &[u8], b: &[u8], tolerance: u8) -> f64 {
    let n = a.len() / 4;
    let count = (0..n).filter(|i| (0..3).any(|c| a[4 * i + c].abs_diff(b[4 * i + c]) > tolerance)).count();
    count as f64 / n as f64
}

#[test]
fn gpu_each_draw_mode_draws() {
    // D1's pixels (criterion written before measuring, §7.12): on `cut-cells`, framed on the two
    // bodies, each mode's picture differs from the voxels' in at least 1 % of its pixels, and
    // each differs from every other mode's; a mode drawn twice is the same picture (the control
    // that the difference is the mode's, not noise).
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let scene = dev::cut_cells();
    let mut view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    view.target = [2.0, 0.05, 2.5];
    view.distance = 4.0;
    let mut pictures = Vec::new();
    for draw in BodyDraw::ALL {
        let mode = ViewSpec { body_draw: draw, ..view.clone() };
        let (rgba, first) = picture(&gpu, &renderer, &scene, &mode);
        let (again, ms) = picture(&gpu, &renderer, &scene, &mode);
        assert_eq!(differ(&rgba, &again, 0), 0.0, "{}: the same picture twice", draw.name());
        eprintln!("{}: {first:.1} ms, then {ms:.1} ms ({}x{})", draw.name(), SIZE[0], SIZE[1]);
        pictures.push((draw, rgba));
    }
    for (i, (a, pa)) in pictures.iter().enumerate() {
        for (b, pb) in &pictures[i + 1..] {
            let d = differ(pa, pb, 8);
            eprintln!("{} against {}: {:.2} % of pixels differ", a.name(), b.name(), 100.0 * d);
            assert!(d >= 0.01, "{} and {} differ in {:.3} % of pixels", a.name(), b.name(), 100.0 * d);
        }
    }
}

#[test]
fn gpu_wl_m4_persistent_scene_buffers_and_six_axis_body_views() {
    // WL-M4 GPU check (`docs/research/world-lod-and-town.md` §2.4, §2.5, §6):
    // 1. Warm `SceneBuffers` reuse: across 12 frames (2 full cycles of all 6 axis views) AND a
    //    large-scene -> small-scene transition (`sphere` -> `unit_cube`), `SceneBuffers` allocates
    //    `globals` + `bind_group` once, grows `triangles`/`lines` only on high-water marks (zero
    //    allocations once warm), and every warm frame matches a cold `Renderer` byte-for-byte
    //    (proving leftover tail bytes in `GrowBuffer` are never drawn).
    // 2. Greedy `BodyLocalMesh` vs naive per-leaf `b.cuboid` (`1` sample/pixel): across all 6
    //    axis-aligned orthographic views (`Top`, `Bottom`, `North`, `South`, `East`, `West`) under
    //    both `LeafField::Material` and `LeafField::Phase`, solid `DrawStyle::Flat` views match
    //    with 0 differing pixels (`tolerance == 0`), lit `DrawStyle::Shaded` views match within at
    //    most 1/255 hardware barycentric rounding with 0 silhouette mismatches, and every view
    //    draws thousands of body pixels.
    // 3. Deterministic pixel controls: dropping an exposed front leaf cube and comparing distinct
    //    axis views both produce non-zero pixel differences.
    struct GreedyGuard;
    impl Drop for GreedyGuard {
        fn drop(&mut self) {
            cav_render::scene::set_body_greedy_meshing_for_test(true);
        }
    }
    let _reset = GreedyGuard;

    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let sphere_scene = dev::sphere();
    let small_scene = dev::unit_cube();
    let named = [
        NamedView::Top,
        NamedView::Bottom,
        NamedView::North,
        NamedView::South,
        NamedView::East,
        NamedView::West,
    ];

    // Part A: Warm vs cold `SceneBuffers` across all 12 frames + large-to-small buffer tail check.
    let mut warm_allocs = None;
    let mut cold_refs: Vec<Vec<u8>> = Vec::with_capacity(6);
    for (idx, axis_view) in named.into_iter().cycle().take(12).enumerate() {
        let mut view =
            ViewSpec::framing(&sphere_scene, axis_view, Projection::Orthographic, DrawStyle::Shaded);
        view.colour.field = cav_sim::voxel_view::LeafField::Material;
        let (rgba, _) = picture(&gpu, &renderer, &sphere_scene, &view);
        if idx < 6 {
            let fresh = Renderer::new(&gpu);
            let (cold_rgba, _) = picture(&gpu, &fresh, &sphere_scene, &view);
            assert_eq!(rgba, cold_rgba, "frame {idx} ({axis_view:?}): SceneBuffers != cold Renderer");
            cold_refs.push(cold_rgba);
        } else {
            assert_eq!(
                rgba,
                cold_refs[idx - 6],
                "frame {idx} ({axis_view:?}): warm reused SceneBuffers != cold Renderer"
            );
        }

        let stats = renderer.scene_buffer_stats();
        assert_eq!(stats.globals_allocs, 1);
        assert_eq!(stats.bind_group_allocs, 1);
        if idx == 0 {
            warm_allocs = Some((stats.triangle_allocs, stats.line_allocs, stats.triangle_capacity));
        } else {
            let (tri_a, line_a, tri_cap) = warm_allocs.unwrap();
            assert_eq!(
                (stats.triangle_allocs, stats.line_allocs, stats.triangle_capacity),
                (tri_a, line_a, tri_cap),
                "frame {idx}: unexpected SceneBuffers growth on warm frame"
            );
        }
    }
    // Large -> small transition: `unit_cube` has far fewer vertices than `sphere`; `SceneBuffers`
    // must slice `0..needed` cleanly without drawing stale tail vertices from `sphere`.
    let small_view =
        ViewSpec::framing(&small_scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    let (warm_small, _) = picture(&gpu, &renderer, &small_scene, &small_view);
    let (cold_small, _) = picture(&gpu, &Renderer::new(&gpu), &small_scene, &small_view);
    assert_eq!(warm_small, cold_small, "stale GrowBuffer tail leaked into smaller scene");
    assert_eq!(
        (renderer.scene_buffer_stats().triangle_allocs, renderer.scene_buffer_stats().line_allocs),
        (warm_allocs.unwrap().0, warm_allocs.unwrap().1)
    );
    assert!(renderer.scene_buffer_stats().writes >= 26);

    // Part B: 6-axis pixel parity between greedy `BodyLocalMesh` and naive per-leaf `b.cuboid`
    // at 1 sample/pixel across both `LeafField::Material` and `LeafField::Phase`.
    // Compute voxel frames on the full `dev::sphere()` scene (so `Phase` reflects all 5 towers),
    // then strip the analytic companion sphere, floor and tower gizmos so all 6 axis views frame
    // the voxel sphere at `[2.0, 0.0, 2.5]` with zero occlusion.
    let trees: Vec<_> = sphere_scene
        .bodies
        .iter()
        .map(|b| b.shape.as_ref().map(|s| Arc::new(s.tree(b.mass, &sphere_scene.materials).unwrap())))
        .collect();
    let mut clean_scene = sphere_scene.clone();
    clean_scene.bodies.truncate(1);
    clean_scene.floor = None;
    clean_scene.array.towers.clear();

    let r1 = Renderer::with_samples(&gpu, 1);
    let t1 = cav_render::PaneTarget::with_samples(&gpu, SIZE, 1);
    let draw_1spp = |view: &ViewSpec, vox: Option<&VoxelFrame>, greedy: bool| -> Vec<u8> {
        cav_render::scene::set_body_greedy_meshing_for_test(greedy);
        let f = Frame {
            scene: &clean_scene,
            view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: cav_sim::PaneContent::Scene,
            span: None,
            voxels: vox,
            world: None,
            lod: None,
        };
        r1.draw(&gpu, &t1, f).expect("draw 1spp");
        gpu.read_rgba8(t1.texture()).unwrap()
    };

    let mut material_west_flat = Vec::new();
    for field in [cav_sim::voxel_view::LeafField::Material, cav_sim::voxel_view::LeafField::Phase] {
        let mut vox = cav_sim::voxel_view::voxel_frame_drawn(
            &sphere_scene,
            &trees,
            &[Extras::default(), Extras::default()],
            Look {
                colouring: cav_sim::voxel_view::Colouring { field, tower: 1 },
                overlay: Default::default(),
                cutting: None,
                draw: BodyDraw::Voxels,
            },
            0.0,
        );
        assert!(vox.notes.is_empty(), "{field:?} notes: {:?}", vox.notes);
        vox.bodies.truncate(1);

        let mut west_flat = Vec::new();
        let mut east_flat = Vec::new();
        for axis_view in named {
            let mut flat_view =
                ViewSpec::framing(&clean_scene, axis_view, Projection::Orthographic, DrawStyle::Flat);
            flat_view.target = [2.0, 0.0, 2.5];
            flat_view.distance = 2.2;
            flat_view.colour.field = field;

            let empty_bg = draw_1spp(&flat_view, None, true);
            let greedy_flat = draw_1spp(&flat_view, Some(&vox), true);
            let naive_flat = draw_1spp(&flat_view, Some(&vox), false);
            let covered = greedy_flat
                .as_chunks::<4>()
                .0
                .iter()
                .zip(empty_bg.as_chunks::<4>().0.iter())
                .filter(|(px, bg)| px != bg)
                .count();
            assert!(covered >= 20_000, "{field:?} {axis_view:?}: covered={covered}");
            assert_eq!(
                greedy_flat, naive_flat,
                "{field:?} {axis_view:?}: Flat solid greedy != naive per-leaf cuboids"
            );

            // Also verify `DrawStyle::Shaded` silhouette identity and <= 1/255 barycentric FMA match.
            let mut shaded_view = flat_view.clone();
            shaded_view.style = DrawStyle::Shaded;
            let empty_shaded = draw_1spp(&shaded_view, None, true);
            let greedy_shaded = draw_1spp(&shaded_view, Some(&vox), true);
            let naive_shaded = draw_1spp(&shaded_view, Some(&vox), false);
            for ((gp, np), bg) in greedy_shaded
                .as_chunks::<4>()
                .0
                .iter()
                .zip(naive_shaded.as_chunks::<4>().0.iter())
                .zip(empty_shaded.as_chunks::<4>().0.iter())
            {
                assert_eq!(gp == bg, np == bg, "{field:?} {axis_view:?}: Shaded silhouette pixel mismatch");
            }
            assert_eq!(
                differ(&greedy_shaded, &naive_shaded, 1),
                0.0,
                "{field:?} {axis_view:?}: Shaded greedy vs naive differed beyond 1/255"
            );

            if axis_view == NamedView::West {
                west_flat = greedy_flat;
            } else if axis_view == NamedView::East {
                east_flat = greedy_flat;
            }
        }

        // Control 1: dropping the outermost `+x` rim column shrinks the outer `+X` silhouette
        // to background in `Top` under both `Material` and `Phase`.
        let mut missing_leaf = vox.clone();
        let max_x = missing_leaf.bodies[0].cubes.iter().map(|c| c.centre.x).fold(f64::NEG_INFINITY, f64::max);
        missing_leaf.bodies[0].cubes.retain(|c| c.centre.x < max_x - 1e-9);
        let mut top_view =
            ViewSpec::framing(&clean_scene, NamedView::Top, Projection::Orthographic, DrawStyle::Shaded);
        top_view.target = [2.0, 0.0, 2.5];
        top_view.distance = 2.2;
        top_view.colour.field = field;
        let intact_top = draw_1spp(&top_view, Some(&vox), true);
        let broken_top = draw_1spp(&top_view, Some(&missing_leaf), true);
        assert!(differ(&intact_top, &broken_top, 0) > 0.0, "{field:?}: missing-leaf control matched!");

        // Control 2: under `Phase`, `West` (facing the tower at `[0, 0, 0]`) differs from `East`
        // (away from the tower) AND from `Material`'s uniform grey on the exact same `VoxTree`
        // (proving `BODY_MESH_CACHE` invalidates when leaf colours change!).
        if field == cav_sim::voxel_view::LeafField::Material {
            material_west_flat = west_flat;
        } else {
            let d_we = differ(&west_flat, &east_flat, 0);
            let d_mp = differ(&material_west_flat, &west_flat, 2);
            assert!(d_we > 0.0, "Phase West vs East matched identically (d_we={d_we}, d_mp={d_mp})!");
            assert!(d_mp > 0.01, "Phase matched Material cache (d_mp={d_mp})!");
        }
    }
}

#[test]
fn gpu_pieces_slice1_beauty_lighting_ao_and_cache() {
    use cav_core::Vec3;
    use cav_core::voxel::{Grid, cut::PieceSurface, morton};
    use cav_sim::look::LookSpec;
    use cav_sim::voxel_view::{BodyCubes, Cube, DrawnPieces};

    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);

    // 1. `dev::cut_cells()` in `BodyDraw::Pieces` under beauty lighting:
    //    - Produces non-flat shaded pixels differing strongly from Flat data look.
    //    - Culls hidden interior cell walls (`last_frame_culled_walls > 0`).
    //    - Hits persistent GPU mesh cache on unchanged geometry even when camera moves.
    let cut_scene = dev::cut_cells();
    let mut beauty_view =
        ViewSpec::framing(&cut_scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    beauty_view.target = [2.0, 0.05, 2.5];
    beauty_view.distance = 3.2;
    beauty_view.body_draw = BodyDraw::Pieces;
    beauty_view.look = Some(LookSpec { post: None, ..LookSpec::beauty() });

    let (beauty_a, _) = picture(&gpu, &renderer, &cut_scene, &beauty_view);
    let stats_cold = renderer.piece_stats();
    assert_eq!(stats_cold.last_frame_instances, 2, "expected 2 cut-cell bodies drawn");
    assert!(stats_cold.mesh_misses >= 2, "cold frame must miss piece cache: {stats_cold:?}");
    assert!(stats_cold.gpu_uploads >= 2, "cold frame must upload GPU buffers: {stats_cold:?}");
    assert!(stats_cold.last_frame_culled_walls > 0, "expected interior cell walls culled: {stats_cold:?}");

    // Orbit camera (unchanged geometry revision): must hit cache with zero CPU re-meshing / GPU uploads.
    let mut orbited = beauty_view.clone();
    orbited.yaw += 18.0;
    let (_beauty_b, _) = picture(&gpu, &renderer, &cut_scene, &orbited);
    let stats_warm = renderer.piece_stats();
    assert_eq!(stats_warm.mesh_misses, stats_cold.mesh_misses, "warm camera move must not miss cache");
    assert_eq!(stats_warm.gpu_uploads, stats_cold.gpu_uploads, "warm camera move must not re-upload");
    assert!(stats_warm.mesh_hits >= stats_cold.mesh_hits + 2, "warm camera move must hit cache");

    // Flat control vs beauty shaded: beauty lighting + sky IBL + macro gradient must differ substantially.
    let mut flat_view = beauty_view.clone();
    flat_view.style = DrawStyle::Flat;
    flat_view.look = Some(LookSpec::data());
    let (flat_rgba, _) = picture(&gpu, &renderer, &cut_scene, &flat_view);
    assert!(
        differ(&beauty_a, &flat_rgba, 8) > 0.05,
        "beauty Pieces must differ from flat data look in > 5% of pixels"
    );

    // 2. `dev::exact_solids()` clipped via `Representation::Fill` + drawn in `BodyDraw::Pieces`
    //    must shade non-flat pixels across all 5 Platonic solids.
    let exact_scene = dev::exact_solids();
    let exact_trees: Vec<_> = exact_scene
        .bodies
        .iter()
        .map(|b| {
            b.shape.as_ref().map(|s| {
                let clipped =
                    cav_sim::ShapeSpec { representation: cav_sim::Representation::Fill, ..s.clone() };
                Arc::new(clipped.tree(b.mass, &exact_scene.materials).unwrap())
            })
        })
        .collect();
    let exact_extras: Vec<Extras> = exact_scene
        .bodies
        .iter()
        .zip(&exact_trees)
        .map(|(b, tree)| {
            let (Some(shape), Some(tree)) = (&b.shape, tree) else { return Extras::default() };
            let all: Vec<usize> = (0..tree.cuts.len()).collect();
            let solid = shape.kind.solid().unwrap();
            Extras {
                surface: None,
                pieces: piece_surfaces(solid.as_ref(), tree, &all, MAX_DRAWN_TRIANGLES).ok().map(Arc::new),
                glow: None,
            }
        })
        .collect();
    let mut exact_view =
        ViewSpec::framing(&exact_scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    exact_view.body_draw = BodyDraw::Pieces;
    exact_view.look = Some(LookSpec { post: None, ..LookSpec::beauty() });
    let exact_vox = voxel_frame_drawn(
        &exact_scene,
        &exact_trees,
        &exact_extras,
        Look {
            colouring: exact_view.colour,
            overlay: exact_view.overlay,
            cutting: None,
            draw: BodyDraw::Pieces,
        },
        0.0,
    );
    let exact_frame = Frame {
        scene: &exact_scene,
        view: &exact_view,
        highlight: None,
        time: cav_core::time::Time::ZERO,
        content: cav_sim::PaneContent::Scene,
        span: None,
        voxels: Some(&exact_vox),
        world: None,
        lod: None,
    };
    let exact_rgba = renderer.render_rgba(&gpu, exact_frame, SIZE).expect("exact_solids render");
    let exact_flat_view =
        ViewSpec { style: DrawStyle::Flat, look: Some(LookSpec::data()), ..exact_view.clone() };
    let exact_flat_rgba = renderer
        .render_rgba(&gpu, Frame { view: &exact_flat_view, ..exact_frame }, SIZE)
        .expect("exact_solids flat");
    assert!(
        differ(&exact_rgba, &exact_flat_rgba, 8) > 0.02,
        "exact-solids beauty Pieces must produce non-flat shaded pixels"
    );

    // 3. Crease AO darkening: a sloped wedge cut cell meeting a solid wall voxel at x = 1, z = 0
    //    must render measurably darker in the crease with `ambient_occlusion: true` than `false`.
    let mut ao_scene = dev::void();
    ao_scene.floor = None;
    ao_scene.array.towers.clear();
    ao_scene.bodies.push(cav_sim::BodySpec::shaped(
        "wedge_crease",
        10.0,
        cav_sim::ShapeSpec::new(cav_sim::ShapeKind::Cuboid { size: [2.0, 2.0, 2.0] }, 1.0, 1),
        cav_sim::Motion::Static { position: [0.0, 0.0, 0.0] },
    ));
    let h = 0.5;
    let p00 = Vec3::new(-h, -h, -h);
    let p10 = Vec3::new(h, -h, -h);
    let p01 = Vec3::new(-h, -h, h);
    let q00 = Vec3::new(-h, h, -h);
    let q10 = Vec3::new(h, h, -h);
    let q01 = Vec3::new(-h, h, h);
    let wedge_tris = vec![
        [p00, p10, p01],
        [q00, q01, q10],
        [p00, p01, q01],
        [p00, q01, q00],
        [p00, q00, q10],
        [p00, q10, p10],
        [p10, q10, q01],
        [p10, q01, p01],
    ];
    let wedge = PieceSurface {
        key: morton::encode([0, 0, 0]),
        centre: Vec3::new(0.5, 0.5, 0.5),
        triangles: wedge_tris,
    };
    let ao_vox = VoxelFrame {
        bodies: vec![BodyCubes {
            body: 0,
            at: Vec3::ZERO,
            grid: Grid { origin: Vec3::ZERO, pitch: 1.0, depth: 2, cells: [4, 4, 4], supersample: 1 },
            surface: None,
            pieces: Some(DrawnPieces { surfaces: Arc::new(vec![wedge]), drawn: vec![(0, 0.5)] }),
            cubes: vec![Cube {
                centre: Vec3::new(1.5, 0.5, 0.5),
                side: 1.0,
                value: 1.0,
                key: morton::encode([1, 0, 0]),
                level: 0,
                colour: None,
                glow: 0,
            }],
            cells: Vec::new(),
            cut: 0,
        }],
        range: Some((0.0, 1.0)),
        draw: BodyDraw::Pieces,
        ..VoxelFrame::default()
    };
    let mut ao_view =
        ViewSpec::framing(&ao_scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    ao_view.target = [0.75, 0.5, 0.25];
    ao_view.distance = 2.6;
    ao_view.body_draw = BodyDraw::Pieces;
    ao_view.look = Some(LookSpec { post: None, ..LookSpec::beauty() });
    let no_ao_view = ViewSpec {
        look: Some(LookSpec { ambient_occlusion: false, post: None, ..LookSpec::beauty() }),
        ..ao_view.clone()
    };
    let ao_r = Renderer::with_samples(&gpu, 1);
    let ao_t = cav_render::PaneTarget::with_samples(&gpu, SIZE, 1);
    ao_r.draw(
        &gpu,
        &ao_t,
        Frame {
            scene: &ao_scene,
            view: &ao_view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: cav_sim::PaneContent::Scene,
            span: None,
            voxels: Some(&ao_vox),
            world: None,
            lod: None,
        },
    )
    .unwrap();
    let with_ao_px = gpu.read_rgba8(ao_t.texture()).unwrap();
    ao_r.draw(
        &gpu,
        &ao_t,
        Frame {
            scene: &ao_scene,
            view: &no_ao_view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: cav_sim::PaneContent::Scene,
            span: None,
            voxels: Some(&ao_vox),
            world: None,
            lod: None,
        },
    )
    .unwrap();
    let without_ao_px = gpu.read_rgba8(ao_t.texture()).unwrap();
    let darker_pixels = with_ao_px
        .as_chunks::<4>()
        .0
        .iter()
        .zip(without_ao_px.as_chunks::<4>().0.iter())
        .filter(|(a, b)| (0..3).all(|c| a[c] <= b[c]) && (0..3).any(|c| b[c].saturating_sub(a[c]) >= 5))
        .count();
    assert!(darker_pixels >= 50, "expected >= 50 crease pixels darkened by AO, got {darker_pixels}");
}
