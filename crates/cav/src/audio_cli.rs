//! `cav audio`: headless offline audio rendering (`TASK-S31-03`, `TASK-S31-05`,
//! `docs/research/audio.md` §§2.1–2.3, 2.6, 3.4, 8, 9.1–9.2).
//!
//! Translates a [`cav_sim::SceneSpec`] and its active viewport camera into `R1` direct-sound or
//! `R2` occluded/diffracted [`cav_audio::TickSnapshot`]s on [`cav_audio::SampleClock`]'s
//! `1 024`-sample control ticks and writes deterministic 24-bit stereo RIFF/WAVE PCM bytes
//! (`48 000 Hz`) with zero GPU and zero hardware audio dependencies.

use std::io::Read as _;
use std::sync::Arc;

use cav_audio::{
    AcousticMaterial, AcousticWorld, AeolianSpec, AirMedium, AudioOutputMode, AudioRenderer,
    BluffBodyFlowSpec, BodyOccluder, DEFAULT_AIR_TEMPERATURE_C, DEFAULT_RELATIVE_HUMIDITY_PCT,
    DEFAULT_TYRE_SPEED_EXPONENT, DirectConfig, DirectModel, Directivity, EAR_BANDS, FanNoiseSpec, FanType,
    FoliageWindSpec, GainLaw, Generator, HrtfInterpolation, HrtfSet, INFRA_BANDS, MAX_DYNAMIC_BODY_OCCLUDERS,
    MAX_HRTF_FILE_BYTES, MAX_OFFLINE_FRAMES, MAX_SOURCES, ProudmanSpec, QualityRung, SAMPLE_RATE_HZ,
    STANDARD_PRESSURE_KPA, SampleClock, SoundSource, SourceAttachment, SourceId, SpatialMode, TonePartial,
    VehicleEngineSpec, VehicleTyreSpec, WindNoiseSpec, listener_pose_from_camera_basis,
    material::MAX_SLAB_DENSITY_KG_M3,
};
use cav_core::maths::{Pose, Vec3};
use cav_core::time::Time;
use cav_core::voxel::Aabb;
use cav_sim::{
    EmitterDirectivity, EmitterGainLaw, EmitterPlacement, FanTypeSpec, Poses, SceneSpec, SoundEmitterKind,
    SoundEmitterSpec,
};

use crate::args::Args;
use crate::session::Session;

const AUDIO_USAGE: &str = "\
cav audio <command>

  render <scene> --out <file.wav> [--duration <s>] [--from <time>]
         [--temperature <C>] [--humidity <%>] [--pressure <kPa>]
         [--rung r1|r2|r3|r4] [--r4-diffraction]
         [--output headphones|speakers]
         [--panning woodworth|equal-power|hrtf|hrtf-nearest]
         [--hrtf <file.cavhrtf>] [--threads <n>] [--exec \"<commands>\"]
                                 render R1 direct sound, R2 occluded + diffracted sound, R3
                                 reverberation + 256-ray echoes, or R4 full traced propagation to
                                 a deterministic 24-bit stereo WAV, headless
  help                           this text
";

/// Entry point for `cav audio …`.
pub fn run(raw: &[String], parse_time: fn(&str) -> Result<Time, String>) -> Result<(), String> {
    let Some((sub, rest)) = raw.split_first() else {
        print!("{AUDIO_USAGE}");
        return Ok(());
    };
    match sub.as_str() {
        "help" | "--help" | "-h" => {
            print!("{AUDIO_USAGE}");
            Ok(())
        }
        "render" => render_wav(rest, parse_time),
        other => Err(format!("`{other}` is not an audio command\n\n{AUDIO_USAGE}")),
    }
}

fn render_wav(raw: &[String], parse_time: fn(&str) -> Result<Time, String>) -> Result<(), String> {
    let mut args = Args::parse_with_flags(
        raw,
        &[
            "out",
            "duration",
            "from",
            "temperature",
            "humidity",
            "pressure",
            "rung",
            "output",
            "panning",
            "hrtf",
            "threads",
            "exec",
        ],
        &["r4-diffraction"],
    )?;
    let out = args.option("out").ok_or("`cav audio render` needs --out <file.wav>")?;
    if !out.to_ascii_lowercase().ends_with(".wav") {
        return Err(format!("--out `{out}`: audio output must be a `.wav` file"));
    }

    let max_duration_s = (MAX_OFFLINE_FRAMES as f64) / f64::from(SAMPLE_RATE_HZ);
    let asked_duration = match args.option("duration") {
        Some(text) => {
            let d = text
                .parse::<f64>()
                .ok()
                .filter(|d| d.is_finite() && *d > 0.0 && *d <= max_duration_s)
                .ok_or_else(|| {
                    format!("--duration {text}: expected seconds > 0 and <= {max_duration_s:.1}")
                })?;
            Some(d)
        }
        None => None,
    };

    let from_time = match args.option("from") {
        Some(text) => parse_time(&text)?,
        None => Time::ZERO,
    };

    let temperature_c =
        parse_f64_option(args.option("temperature"), DEFAULT_AIR_TEMPERATURE_C, "--temperature")?;
    let humidity_pct =
        parse_f64_option(args.option("humidity"), DEFAULT_RELATIVE_HUMIDITY_PCT, "--humidity")?;
    let pressure_kpa = parse_f64_option(args.option("pressure"), STANDARD_PRESSURE_KPA, "--pressure")?;
    let air = AirMedium::try_new(temperature_c, humidity_pct, pressure_kpa)
        .map_err(|e| format!("invalid air medium: {e}"))?;

    let rung = match args.option("rung").as_deref() {
        None | Some("r1" | "R1") => QualityRung::R1,
        Some("r2" | "R2") => QualityRung::R2,
        Some("r3" | "R3") => QualityRung::R3,
        Some("r4" | "R4") => QualityRung::R4,
        Some(other) => return Err(format!("--rung {other}: expected `r1`, `r2`, `r3` or `r4`")),
    };
    let enable_r4_diffraction_paths = args.flag("r4-diffraction");

    let output_mode = match args.option("output").as_deref() {
        None | Some("headphones") => AudioOutputMode::Headphones,
        Some("speakers") => AudioOutputMode::Speakers,
        Some(other) => return Err(format!("--output {other}: expected `headphones` or `speakers`")),
    };

    let explicit_panning = args.option("panning");
    let spatial_mode = match explicit_panning.as_deref() {
        None => output_mode.spatial_mode_for(rung, SAMPLE_RATE_HZ),
        Some("woodworth") => SpatialMode::WoodworthHeadShadow,
        Some("equal-power") => SpatialMode::EqualPower,
        Some("hrtf") => SpatialMode::Hrtf(HrtfInterpolation::TimeAligned),
        Some("hrtf-nearest") => SpatialMode::Hrtf(HrtfInterpolation::Nearest),
        Some(other) => {
            return Err(format!(
                "--panning {other}: expected `woodworth`, `equal-power`, `hrtf` or `hrtf-nearest`"
            ));
        }
    };

    let custom_hrtf = match args.option("hrtf") {
        Some(hrtf_path) => {
            let file = std::fs::File::open(&hrtf_path).map_err(|e| format!("--hrtf `{hrtf_path}`: {e}"))?;
            let cap = MAX_HRTF_FILE_BYTES + 1;
            let mut buf = Vec::new();
            file.take(cap as u64).read_to_end(&mut buf).map_err(|e| format!("--hrtf `{hrtf_path}`: {e}"))?;
            let set = HrtfSet::from_cavhrtf_bytes(&buf).map_err(|e| format!("--hrtf `{hrtf_path}`: {e}"))?;
            Some(Arc::new(set))
        }
        None => None,
    };

    let threads = match args.option("threads") {
        Some(text) => text
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=64).contains(n))
            .ok_or_else(|| format!("--threads {text}: expected an integer from 1 to 64"))?,
        None => 1,
    };

    let exec = args.option("exec");
    let [scene]: [String; 1] =
        args.finish(1)?.try_into().map_err(|_| "`cav audio render` takes one scene")?;

    let started = std::time::Instant::now();
    let mut session = Session::new();
    session.load(&scene)?;
    if let Some(script) = exec {
        session.engine.run_script(&script)?;
    }

    let spec = session.engine.spec();
    let duration_s = asked_duration.unwrap_or_else(|| {
        if spec.duration.is_finite() && spec.duration > 0.0 { spec.duration.clamp(0.1, 5.0) } else { 1.0 }
    });
    let total_frames = ((duration_s * f64::from(SAMPLE_RATE_HZ)).round() as usize).max(1);
    if total_frames > MAX_OFFLINE_FRAMES {
        return Err(format!("requested {total_frames} frames exceeds maximum {MAX_OFFLINE_FRAMES}"));
    }

    let active = session.engine.active_pane();
    let pane = if session.engine.content(active) == cav_engine::PaneContent::Scene {
        active
    } else {
        (0..session.engine.panes())
            .find(|&p| session.engine.content(p) == cav_engine::PaneContent::Scene)
            .unwrap_or(0)
    };
    let view = session.engine.view(pane).clone();
    let (to_eye, right, up) = view.basis();
    let eye = [
        view.target[0] + view.distance * to_eye[0],
        view.target[1] + view.distance * to_eye[1],
        view.target[2] + view.distance * to_eye[2],
    ];
    let listener_pose = listener_pose_from_camera_basis(eye, to_eye, right, up);

    let (sources, poses) = compile_scene_sources(spec)?;
    let dcfg =
        DirectConfig { rung, air, spatial_mode, enable_r4_diffraction_paths, ..DirectConfig::default() };
    let mut model = match custom_hrtf {
        Some(ref set) => DirectModel::try_with_hrtf(dcfg, Arc::clone(set)).map_err(|e| e.to_string())?,
        None => DirectModel::try_new(dcfg).map_err(|e| e.to_string())?,
    };
    if matches!(rung, QualityRung::R2 | QualityRung::R3 | QualityRung::R4) {
        let mut acoustic_world = compile_acoustic_world(spec, listener_pose.position, &poses, from_time)?;
        if matches!(rung, QualityRung::R3 | QualityRung::R4) {
            acoustic_world = Arc::new((*acoustic_world).clone().with_built_coarse_normals());
        }
        model.set_world(Some(acoustic_world));
        if matches!(rung, QualityRung::R3 | QualityRung::R4) {
            model
                .build_probe_field(&Aabb::new(listener_pose.position, listener_pose.position), threads)
                .map_err(|e| e.to_string())?;
        }
    }
    let clock = SampleClock::try_new(SAMPLE_RATE_HZ, from_time).map_err(|e| e.to_string())?;

    let pose_at = |id: u64, t_audio: f64| -> Pose {
        let idx = id as usize;
        if idx < poses.len() {
            poses.pose(idx, from_time.plus(Time::from_seconds(t_audio)))
        } else {
            Pose::at(Vec3::ZERO)
        }
    };
    let (snapshots, occ_stats) = model.build_snapshots_for_frames_with_bodies(
        &clock,
        total_frames,
        &sources,
        |_| listener_pose,
        |src, t_audio| match src.attachment() {
            SourceAttachment::World(p) => p,
            SourceAttachment::Body(id) => pose_at(id, t_audio),
            SourceAttachment::Emitter(_) => Pose::at(Vec3::ZERO),
        },
        pose_at,
    );

    let first_reverb = snapshots.first().and_then(|s| s.reverb);
    let source_count = sources.len();
    let mut rcfg = dcfg.render_config();
    rcfg.threads = threads;
    let diffuse_order = match explicit_panning.as_deref() {
        None => output_mode.diffuse_order_for(rung),
        Some(_) if matches!(spatial_mode, SpatialMode::Hrtf(_)) => rung.recommended_diffuse_order(),
        Some(_) => None,
    };
    let rendered = AudioRenderer::render_offline_with_hrtf(
        sources,
        snapshots,
        total_frames,
        rcfg,
        custom_hrtf,
        diffuse_order,
    )
    .map_err(|e| e.to_string())?;
    let wav_bytes = rendered.to_wav_pcm24_bytes();
    if let Some(parent) = std::path::Path::new(&out).parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("creating {}: {e}", parent.display()))?;
    }
    std::fs::write(&out, &wav_bytes).map_err(|e| format!("writing {out}: {e}"))?;

    let digest = rendered.digest_f64_fnv1a();
    let rung_tag = match rung {
        QualityRung::R4 => {
            let (t60_1k, wet) = first_reverb.map_or((0.0, 0.0), |r| (r.t60_s[4], r.wet_gain));
            format!(
                "R4 (rays={}/{}, diff_edges={}, echo_taps={}, r4_diff={}, probes={}, t60_1k={t60_1k:.2}s, wet={wet:.2})",
                occ_stats.blocked_rays,
                occ_stats.occlusion_rays,
                occ_stats.diffraction_paths,
                occ_stats.echo_taps,
                occ_stats.r4_diffraction_paths,
                model.probe_field().map_or(0, |pf| pf.probes().len()),
            )
        }
        QualityRung::R3 => {
            let (t60_1k, wet) = first_reverb.map_or((0.0, 0.0), |r| (r.t60_s[4], r.wet_gain));
            format!(
                "R3 (rays={}/{}, diff_edges={}, echo_taps={}, probes={}, t60_1k={t60_1k:.2}s, wet={wet:.2})",
                occ_stats.blocked_rays,
                occ_stats.occlusion_rays,
                occ_stats.diffraction_paths,
                occ_stats.echo_taps,
                model.probe_field().map_or(0, |pf| pf.probes().len()),
            )
        }
        QualityRung::R2 => format!(
            "R2 (rays={}/{}, diff_edges={})",
            occ_stats.blocked_rays, occ_stats.occlusion_rays, occ_stats.diffraction_paths
        ),
        QualityRung::R0 | QualityRung::R1 => "R1".to_owned(),
    };
    println!(
        "{out}: {} frames ({:.3} s @ {} Hz, 24-bit stereo), {} bytes, {} source(s), {rung_tag}, \
         scene `{}`, {:.1} C / {:.0} % RH, fnv1a={digest:016x}, {:.2} s",
        rendered.frames(),
        (rendered.frames() as f64) / f64::from(SAMPLE_RATE_HZ),
        SAMPLE_RATE_HZ,
        wav_bytes.len(),
        source_count,
        spec.name,
        air.temperature_c(),
        air.relative_humidity_pct(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn material_spec_to_acoustic(mat: &cav_sim::materials::MaterialSpec) -> AcousticMaterial {
    AcousticMaterial::try_new(
        mat.density.clamp(0.0, MAX_SLAB_DENSITY_KG_M3),
        mat.young,
        mat.poisson,
        mat.effective_absorption(),
        mat.effective_scattering(),
        mat.effective_loss_factor(),
        mat.effective_max_tl_db(),
    )
    .unwrap_or_else(|_| AcousticWorld::default_concrete_material())
}

fn compile_acoustic_world(
    spec: &SceneSpec,
    listener_pos: Vec3,
    poses: &Poses,
    from_time: Time,
) -> Result<Arc<AcousticWorld>, String> {
    let resolved = spec.resolved()?;
    let mut acoustic = if let Some(world_spec) = &resolved.world {
        let world = cav_sim::world::World::new(world_spec);
        let (occ, chunks) = match world.voxelise_for_occupancy(None, cav_sim::world::MAX_ACOUSTIC_CHUNKS) {
            Ok(pair) => pair,
            Err(_) => {
                let mut lo = listener_pos;
                let mut hi = listener_pos;
                for i in 0..poses.len() {
                    let p = poses.pose(i, from_time).position;
                    lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
                    hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
                }
                let pad = Vec3::new(32.0, 32.0, 32.0);
                let focus = Aabb::new(lo - pad, hi + pad);
                world.voxelise_for_occupancy(Some(&focus), cav_sim::world::MAX_ACOUSTIC_CHUNKS)?
            }
        };
        let mats: Vec<AcousticMaterial> =
            world_spec.materials.iter().map(material_spec_to_acoustic).collect();
        AcousticWorld::try_from_static(
            Some(Arc::new(occ)),
            mats,
            chunks,
            AcousticWorld::default_concrete_material(),
        )
        .map_err(|e| e.to_string())?
    } else {
        AcousticWorld::empty()
    };

    let mut body_occluders = Vec::new();
    for (idx, body) in resolved.bodies.iter().enumerate() {
        if body_occluders.len() >= MAX_DYNAMIC_BODY_OCCLUDERS {
            break;
        }
        let Some(shape) = &body.shape else {
            continue;
        };
        let Ok(tree) = shape.tree(body.mass, &resolved.materials) else {
            continue;
        };
        let mat = shape
            .palette()
            .first()
            .and_then(|label| cav_sim::materials::find(&resolved.materials, label))
            .map_or_else(AcousticWorld::default_concrete_material, material_spec_to_acoustic);
        let occ = Arc::new(cav_core::voxel::ray::Occupancy::of_tree(&tree));
        body_occluders.push(BodyOccluder::new(idx as u64, occ, mat));
    }
    if !body_occluders.is_empty() {
        acoustic = acoustic.with_bodies(body_occluders);
    }
    Ok(Arc::new(acoustic))
}

fn parse_f64_option(given: Option<String>, default: f64, flag: &str) -> Result<f64, String> {
    match given {
        Some(text) => text
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("{flag} {text}: expected a finite number")),
        None => Ok(default),
    }
}

fn compile_scene_sources(spec: &SceneSpec) -> Result<(Vec<SoundSource>, Poses), String> {
    let resolved = spec.resolved()?;
    let poses = Poses::try_new(&resolved)?;
    let mut sources = Vec::new();

    for (idx, body) in resolved.bodies.iter().enumerate() {
        if sources.len() >= MAX_SOURCES {
            break;
        }
        let mass_kg = if body.mass.is_finite() && body.mass > 0.0 { body.mass } else { 1.0 };
        let total_watts = (1.0e-3 * (1.0 + mass_kg.sqrt())).min(0.04);
        let f0 = 220.0 + 55.0 * ((idx % 8) as f64);
        let partials = vec![
            TonePartial { frequency_hz: f0, phase_turns: 0.0, weight: 0.40 },
            TonePartial { frequency_hz: 2.0 * f0, phase_turns: 0.125, weight: 0.30 },
            TonePartial { frequency_hz: 4.0 * f0, phase_turns: 0.25, weight: 0.18 },
            TonePartial { frequency_hz: 10.0 * f0, phase_turns: 0.375, weight: 0.12 },
        ];
        let mut ear_bands = [0.0; EAR_BANDS];
        for p in &partials {
            let b = SoundSource::octave_band_for_hz(p.frequency_hz);
            ear_bands[b] += total_watts * p.weight;
        }
        if let Ok(src) = SoundSource::try_new(
            SourceId(idx as u64),
            SourceAttachment::Body(idx as u64),
            ear_bands,
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::MultiTone { partials },
        ) {
            sources.push(src);
        }
    }

    if let Some(world) = &resolved.world {
        let base_id = resolved.bodies.len() as u64;
        for (p_idx, piece) in world.pieces.iter().enumerate() {
            if sources.len() >= MAX_SOURCES {
                break;
            }
            if !world.materials.get(piece.material).is_some_and(|m| m.glow.is_some()) {
                continue;
            }
            let centre = match &piece.kind {
                cav_sim::world::PieceKind::Box { centre, .. } => Vec3::new(centre[0], centre[1], centre[2]),
                cav_sim::world::PieceKind::Terrain { .. } => continue,
            };
            let f0 = 330.0 + 40.0 * ((p_idx % 6) as f64);
            if let Ok(src) = SoundSource::tone(
                SourceId(base_id + (p_idx as u64)),
                SourceAttachment::World(Pose::at(centre)),
                f0,
                0.005,
            ) {
                sources.push(src);
            }
        }
    }

    let emitter_base_id = (resolved.bodies.len() as u64)
        .saturating_add(resolved.world.as_ref().map_or(0, |w| w.pieces.len() as u64));
    for (e_idx, emitter) in resolved.emitters.iter().enumerate() {
        if sources.len() >= MAX_SOURCES {
            break;
        }
        let src_id = SourceId(emitter_base_id.saturating_add(e_idx as u64));
        if let Ok(src) = compile_emitter_source(src_id, emitter, &resolved.bodies) {
            sources.push(src);
        }
    }

    Ok((sources, poses))
}

fn compile_emitter_source(
    id: SourceId,
    emitter: &SoundEmitterSpec,
    bodies: &[cav_sim::BodySpec],
) -> Result<SoundSource, String> {
    let attachment = match &emitter.placement {
        EmitterPlacement::World { position } => {
            SourceAttachment::World(Pose::at(Vec3::from_array(*position)))
        }
        EmitterPlacement::Body { body } => {
            let b_idx = bodies
                .iter()
                .position(|b| b.label == *body)
                .ok_or_else(|| format!("emitter `{}`: unknown body `{body}`", emitter.label))?;
            SourceAttachment::Body(b_idx as u64)
        }
    };
    let directivity = match emitter.directivity {
        EmitterDirectivity::Monopole => Directivity::Monopole,
        EmitterDirectivity::Dipole { weight, axis } => {
            Directivity::Dipole { weight, axis: Vec3::from_array(axis) }
        }
        EmitterDirectivity::Cardioid { axis } => Directivity::Cardioid { axis: Vec3::from_array(axis) },
    };
    let gain_law = match emitter.gain_law {
        EmitterGainLaw::FreeField => GainLaw::FreeField,
        EmitterGainLaw::GroundPlane => GainLaw::GroundPlane,
    };
    match &emitter.kind {
        SoundEmitterKind::Tone { frequency_hz, phase_turns } => {
            let ear_bands = if let Some(explicit) = emitter.band_power_w {
                explicit
            } else if *frequency_hz < cav_audio::EAR_BAND_MIN_HZ && emitter.infra_power_w.is_none() {
                [0.0; EAR_BANDS]
            } else {
                let mut bands = [0.0; EAR_BANDS];
                bands[SoundSource::octave_band_for_hz(*frequency_hz)] = emitter.power_w;
                bands
            };
            SoundSource::try_new(
                id,
                attachment,
                ear_bands,
                emitter.effective_infra_power_w(),
                directivity,
                gain_law,
                Generator::Tone { frequency_hz: *frequency_hz, phase_turns: *phase_turns },
            )
            .map_err(|e| e.to_string())
        }
        SoundEmitterKind::BandNoise { seed } => {
            let ear_bands = emitter.band_power_w.unwrap_or([emitter.power_w / (EAR_BANDS as f64); EAR_BANDS]);
            SoundSource::try_new(
                id,
                attachment,
                ear_bands,
                emitter.effective_infra_power_w(),
                directivity,
                gain_law,
                Generator::BandNoise { seed: *seed },
            )
            .map_err(|e| e.to_string())
        }
        SoundEmitterKind::Engine { rpm, cylinders, four_stroke, load, is_electric, phase_turns } => {
            let src = SoundSource::from_vehicle_engine(
                id,
                attachment,
                &VehicleEngineSpec {
                    rpm: *rpm,
                    cylinders: *cylinders,
                    four_stroke: *four_stroke,
                    load: *load,
                    rated_acoustic_power_w: emitter.power_w,
                    is_electric: *is_electric,
                    phase_turns: *phase_turns,
                },
            )
            .map_err(|e| e.to_string())?
            .with_radiation(directivity, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())
            } else {
                Ok(src)
            }
        }
        SoundEmitterKind::Tyre { speed_m_s, scrub_speed_m_s, wheel_count, road_texture, seed } => {
            let src = SoundSource::from_vehicle_tyres(
                id,
                attachment,
                &VehicleTyreSpec {
                    speed_m_s: *speed_m_s,
                    scrub_speed_m_s: *scrub_speed_m_s,
                    wheel_count: *wheel_count,
                    reference_power_w: emitter.power_w,
                    road_texture: *road_texture,
                    speed_exponent: DEFAULT_TYRE_SPEED_EXPONENT,
                    seed: *seed,
                },
            )
            .map_err(|e| e.to_string())?
            .with_radiation(directivity, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())
            } else {
                Ok(src)
            }
        }
        SoundEmitterKind::Wind { mean_speed_m_s, u_star_m_s, seed } => {
            let src = SoundSource::from_wind_speed(
                id,
                attachment,
                &WindNoiseSpec {
                    mean_speed_m_s: *mean_speed_m_s,
                    u_star_m_s: *u_star_m_s,
                    reference_power_at_10m_s_w: emitter.power_w,
                    seed: *seed,
                },
            )
            .map_err(|e| e.to_string())?
            .with_radiation(directivity, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())
            } else {
                Ok(src)
            }
        }
        SoundEmitterKind::Sample { .. } => SoundSource::try_new(
            id,
            attachment,
            [0.0; EAR_BANDS],
            emitter.effective_infra_power_w(),
            directivity,
            gain_law,
            Generator::Silence,
        )
        .map_err(|e| e.to_string()),
        SoundEmitterKind::Aeolian {
            diameter_m,
            span_m,
            flow_velocity_m_s,
            axis,
            strouhal,
            lift_rms_coeff,
        } => {
            let src = SoundSource::from_aeolian(
                id,
                attachment,
                &AeolianSpec {
                    diameter_m: *diameter_m,
                    span_m: *span_m,
                    flow_velocity_m_s: Vec3::from_array(*flow_velocity_m_s),
                    axis: Vec3::from_array(*axis),
                    strouhal: *strouhal,
                    lift_rms_coeff: *lift_rms_coeff,
                    ..AeolianSpec::default()
                },
            )
            .map_err(|e| e.to_string())?;
            let eff_dir = if emitter.directivity == EmitterDirectivity::Monopole {
                src.directivity()
            } else {
                directivity
            };
            let src = src.with_radiation(eff_dir, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())
            } else {
                Ok(src)
            }
        }
        SoundEmitterKind::Foliage { wind_speed_m_s, leaf_area_m2, seed } => {
            let src = SoundSource::from_foliage_wind(
                id,
                attachment,
                &FoliageWindSpec {
                    wind_speed_m_s: *wind_speed_m_s,
                    leaf_area_m2: *leaf_area_m2,
                    seed: *seed,
                    ..FoliageWindSpec::default()
                },
            )
            .map_err(|e| e.to_string())?
            .with_radiation(directivity, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())
            } else {
                Ok(src)
            }
        }
        SoundEmitterKind::BluffBody {
            flow_speed_m_s,
            characteristic_width_m,
            frontal_area_m2,
            strouhal,
            seed,
        } => {
            let src = SoundSource::from_bluff_body_flow(
                id,
                attachment,
                &BluffBodyFlowSpec {
                    flow_speed_m_s: *flow_speed_m_s,
                    characteristic_width_m: *characteristic_width_m,
                    frontal_area_m2: *frontal_area_m2,
                    strouhal: *strouhal,
                    seed: *seed,
                    ..BluffBodyFlowSpec::default()
                },
            )
            .map_err(|e| e.to_string())?
            .with_radiation(directivity, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())
            } else {
                Ok(src)
            }
        }
        SoundEmitterKind::Fan {
            fan_type,
            flow_rate_m3_s,
            pressure_rise_pa,
            rpm,
            blades,
            is_passive_vent,
            specific_power_offset_db,
            seed,
        } => {
            let ft = match fan_type {
                FanTypeSpec::CentrifugalBackward => FanType::CentrifugalBackward,
                FanTypeSpec::CentrifugalForward => FanType::CentrifugalForward,
                FanTypeSpec::VaneAxial => FanType::VaneAxial,
                FanTypeSpec::TubeAxial => FanType::TubeAxial,
                FanTypeSpec::PropellerVent => FanType::PropellerVent,
            };
            let src = SoundSource::from_fan_vent(
                id,
                attachment,
                &FanNoiseSpec {
                    fan_type: ft,
                    flow_rate_m3_s: *flow_rate_m3_s,
                    pressure_rise_pa: *pressure_rise_pa,
                    rpm: *rpm,
                    blades: *blades,
                    is_passive_vent: *is_passive_vent,
                    specific_power_offset_db: *specific_power_offset_db,
                    seed: *seed,
                    ..FanNoiseSpec::default()
                },
            )
            .map_err(|e| e.to_string())?
            .with_radiation(directivity, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())
            } else {
                Ok(src)
            }
        }
        SoundEmitterKind::Proudman {
            turbulent_velocity_m_s,
            length_scale_m,
            volume_m3,
            alpha_epsilon,
            seed,
        } => {
            let src = SoundSource::from_proudman_turbulence(
                id,
                attachment,
                &ProudmanSpec {
                    turbulent_velocity_m_s: *turbulent_velocity_m_s,
                    length_scale_m: *length_scale_m,
                    volume_m3: *volume_m3,
                    alpha_epsilon: *alpha_epsilon,
                    seed: *seed,
                    ..ProudmanSpec::default()
                },
            )
            .map_err(|e| e.to_string())?
            .with_radiation(directivity, gain_law);
            if let Some(explicit) = emitter.infra_power_w {
                src.with_infra_power_watts(explicit).map_err(|e| e.to_string())
            } else {
                Ok(src)
            }
        }
    }
}
