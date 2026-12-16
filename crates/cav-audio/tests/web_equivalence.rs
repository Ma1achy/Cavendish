//! Cross-target `SA-7` and `SA-20` audio byte-identity equivalence test (`TASK-S31-09`,
//! `docs/research/audio.md` §§3.4, 6.1, 6.2).
//!
//! Run by `cargo xtask web`:
//! 1. Natively as `audio_web_equivalence_native_bytes` (`#[ignore]`), writing the deterministic
//!    `f64` IEEE-754 LE + 24-bit WAV + `libm sin` control bytes to `CAV_AUDIO_WEB_EQUIVALENCE`.
//! 2. Compiled for `wasm32-unknown-unknown` (`--profile web`) under `wasm-bindgen-test-runner` in
//!    Node.js (`wasm_audio_equals_native_sa7_and_sa20`), running both `SA-7` on `wasm32` and the
//!    `SA-20` byte-for-byte comparison against the embedded native output (`0` differing bytes, plus
//!    the failing `libm sin` control arm).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cav_audio::{
    AUDIO_WIRE_MAGIC, AcousticMaterial, AcousticWorld, AudioEvent, AudioRenderer, BandFilterKind,
    ControlTick, DEFAULT_MAX_TL_DB, DelayKind, DirectConfig, DirectModel, Directivity, DistanceGainLaw,
    EAR_BANDS, GainLaw, Generator, HrtfInterpolation, INFRA_BANDS, MIN_RAMP_SAMPLES, QualityRung,
    RenderConfig, SAMPLE_RATE, SAMPLE_RATE_HZ, SampleClock, SoundSource, SourceAttachment, SourceId,
    SourceParams, SpatialMode, TickSnapshot, TonePartial,
};
use cav_core::maths::{Pose, Vec3};
use cav_core::trig::{cos_turns, sin_turns};
use cav_core::voxel::Aabb;
use cav_core::voxel::ray::Occupancy;
use cav_core::voxel::shape::Cuboid;
use cav_core::voxel::world::{Brick, ChunkCells, ChunkKey, Piece, WorldGrid, voxelise_chunk};

/// Builds the `SA-7` `64`-source stateful DSP scene (`DelayKind::Cubic` & `Sinc16`, ramped
/// `OnePoleBands`, ramped stereo pan, `AudioEvent::Impulse` & `GainTarget`).
fn build_sa7_scene() -> (Vec<SoundSource>, Vec<TickSnapshot>) {
    let mut sources = Vec::with_capacity(64);
    for idx in 0..64u64 {
        let scrambled_id = SourceId((idx * 17 + 5) % 64);
        let exp = -6.0 + 8.0 * ((idx as f64) / 63.0);
        let power = cav_core::portable::exp(exp * cav_core::portable::ln(10.0));
        let src = match idx % 4 {
            0 => {
                let mut bands = [0.0; EAR_BANDS];
                bands[(idx as usize) % EAR_BANDS] = power;
                SoundSource::try_new(
                    scrambled_id,
                    SourceAttachment::World(Pose::at(Vec3::new((idx as f64) * 0.5, 2.0, 1.0))),
                    bands,
                    [0.0; INFRA_BANDS],
                    Directivity::Monopole,
                    GainLaw::FreeField,
                    Generator::Tone {
                        frequency_hz: 180.0 + 37.0 * (idx as f64),
                        phase_turns: (idx as f64) * 0.03,
                    },
                )
                .unwrap()
            }
            1 => {
                let mut bands = [0.0; EAR_BANDS];
                bands[3] = 0.6 * power;
                bands[5] = 0.4 * power;
                SoundSource::try_new(
                    scrambled_id,
                    SourceAttachment::Body(scrambled_id.0),
                    bands,
                    [0.0; INFRA_BANDS],
                    Directivity::Cardioid { axis: Vec3::X },
                    GainLaw::FreeField,
                    Generator::MultiTone {
                        partials: vec![
                            TonePartial {
                                frequency_hz: 240.0 + 19.0 * (idx as f64),
                                phase_turns: 0.1,
                                weight: 0.7,
                            },
                            TonePartial {
                                frequency_hz: 720.0 + 31.0 * (idx as f64),
                                phase_turns: 0.35,
                                weight: 0.3,
                            },
                        ],
                    },
                )
                .unwrap()
            }
            2 => {
                let mut bands = [power / (EAR_BANDS as f64); EAR_BANDS];
                bands[0] *= 1.5;
                SoundSource::white_noise(
                    scrambled_id,
                    SourceAttachment::Emitter(scrambled_id.0),
                    bands,
                    1_000 + idx,
                )
                .unwrap()
            }
            _ => {
                let table: Vec<f64> = (0..257)
                    .map(|k| sin_turns((k as f64) / 32.0) - 0.4 * cos_turns((k as f64) / 11.0))
                    .collect();
                let mut bands = [0.0; EAR_BANDS];
                bands[4] = power;
                SoundSource::try_new(
                    scrambled_id,
                    SourceAttachment::Body(scrambled_id.0),
                    bands,
                    [0.0; INFRA_BANDS],
                    Directivity::Dipole { weight: 0.5, axis: Vec3::Y },
                    GainLaw::GroundPlane,
                    Generator::Sample { samples: table, start_sample: 0, looping: true },
                )
                .unwrap()
            }
        };
        sources.push(src);
    }

    let mut snapshots = Vec::with_capacity(12);
    for t in 0..12u64 {
        let tick = ControlTick(t);
        let mut params = Vec::with_capacity(64);
        for id in 0..64u64 {
            let phase = (t as f64) * 0.07 + (id as f64) * 0.03;
            let gain = 0.25 + 0.65 * (0.5 + 0.5 * cos_turns(phase));
            let delay_samples = 18.0 + 45.0 * (0.5 + 0.5 * sin_turns(phase * 0.5));
            let pan = 0.85 * sin_turns(phase * 0.3);
            let mut band_gains = [1.0; EAR_BANDS];
            for (b, slot) in band_gains.iter_mut().enumerate() {
                *slot = 1.0 / (1.0 + 0.18 * (b as f64) * (0.5 + 0.5 * sin_turns(phase)));
            }
            let delay_kind = if id % 8 == 0 { DelayKind::Sinc16 } else { DelayKind::Cubic };
            params.push(SourceParams {
                id: SourceId(id),
                gain,
                band_gains,
                delay_samples,
                pan,
                delay_kind,
                binaural: None,
                diffraction: None,
                echo_taps: Vec::new(),
            });
        }
        let mut events = Vec::new();
        if t == 2 {
            events.push(AudioEvent::Impulse {
                source_id: SourceId(0),
                sample_index: tick.sample_start() + 137,
                amplitude: 0.125,
            });
        }
        if t == 5 {
            events.push(AudioEvent::GainTarget {
                source_id: SourceId(3),
                sample_index: tick.sample_start() + 500,
                gain: 0.15,
            });
        }
        snapshots.push(TickSnapshot {
            tick,
            listener_pose: Pose::at(Vec3::new((t as f64) * 0.2, 0.0, 1.62)),
            sources: params,
            events,
            reverb: None,
        });
    }
    (sources, snapshots)
}

/// Builds a compact multi-rung `R1`–`R3` scene (`AirMedium`, Doppler, `Hrtf`, `AcousticWorld`
/// occlusion & Fresnel diffraction, `ProbeField`, `FdnReverb`, 256-ray echoes) for `SA-20`.
fn build_r3_direct_model_scene() -> (Vec<SoundSource>, Vec<TickSnapshot>, RenderConfig) {
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.5, supersample: 1 };
    let wall_cuboid = Cuboid { centre: Vec3::new(5.25, 2.0, 2.0), half: Vec3::new(0.25, 2.0, 2.0) };
    let pieces = [Piece { solid: &wall_cuboid, material: 0 }];
    let mut keys = BTreeSet::new();
    let aabb = Aabb::new(wall_cuboid.centre - wall_cuboid.half, wall_cuboid.centre + wall_cuboid.half);
    let (k_lo, k_hi) = grid.bricks_of(0, &aabb);
    for kz in k_lo.z..=k_hi.z {
        for ky in k_lo.y..=k_hi.y {
            for kx in k_lo.x..=k_hi.x {
                keys.insert(ChunkKey::new(kx, ky, kz));
            }
        }
    }
    let mut bricks = Vec::new();
    let mut chunks = BTreeMap::new();
    for key in keys {
        if let Some(chunk) = voxelise_chunk(&pieces, &grid, key).unwrap() {
            bricks.push(Brick::of_chunk(&chunk));
            chunks.insert(key, Arc::new(ChunkCells::of(&chunk)));
        }
    }
    let occ = Occupancy::new(grid, bricks);
    let concrete = AcousticMaterial::try_new(
        2_400.0,
        Some(30.0e9),
        Some(0.20),
        [0.08; EAR_BANDS],
        0.10,
        0.015,
        DEFAULT_MAX_TL_DB,
    )
    .unwrap();
    let world = Arc::new(
        AcousticWorld::try_from_static(Some(Arc::new(occ)), vec![concrete], chunks, concrete)
            .unwrap()
            .with_built_coarse_normals(),
    );

    let cfg = DirectConfig {
        rung: QualityRung::R3,
        spatial_mode: SpatialMode::Hrtf(HrtfInterpolation::TimeAligned),
        distance_law: DistanceGainLaw::InverseDistance { ref_distance_m: 1.0 },
        enable_air_absorption: true,
        max_delay_samples: 8_192,
        ..DirectConfig::default()
    };
    let mut model = DirectModel::try_with_world(cfg, world).unwrap();
    let listener_pos = Vec3::new(1.5, 2.0, 1.5);
    let _ = model.build_probe_field(&cav_core::voxel::Aabb::new(listener_pos, listener_pos), 1);

    let sources = vec![
        SoundSource::tone(SourceId(0), SourceAttachment::Body(0), 620.0, 0.05).unwrap(),
        SoundSource::white_noise(
            SourceId(1),
            SourceAttachment::World(Pose::at(Vec3::new(7.5, 2.0, 1.5))),
            [0.01; EAR_BANDS],
            99,
        )
        .unwrap(),
    ];
    let clock = SampleClock::default_48k();
    let total_frames = 4_096usize;
    let snapshots = model.build_snapshots_for_frames(
        &clock,
        total_frames,
        &sources,
        |_| Pose::at(listener_pos),
        |src, t| match src.id().0 {
            0 => Pose::at(Vec3::new(2.0 + 12.0 * t, 1.5, 1.5)),
            _ => Pose::at(Vec3::new(7.5, 2.0, 1.5)),
        },
    );
    (sources, snapshots, cfg.render_config())
}

/// Renders the `libm sin` control-arm byte sequence (`(TAU * phase).sin()` across multiple
/// frequencies and samples).
fn libm_sin_control_bytes() -> Vec<u8> {
    let freqs = [217.3_f64, 443.1, 887.7, 1_319.9, 2_741.5, 4_127.9];
    let mut out = Vec::with_capacity(freqs.len() * 512 * 8);
    for &f in &freqs {
        for sample in 0..512i64 {
            let phase_turns = (sample as f64) * f / SAMPLE_RATE;
            let v = (std::f64::consts::TAU * phase_turns).sin();
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Computes the full deterministic `SA-20` byte payload (`(sa7_f64, sa7_wav, r3_f64, r3_wav, libm_ctrl)`).
fn render_sa20_bundle() -> [Vec<u8>; 5] {
    let (sa7_sources, sa7_snaps) = build_sa7_scene();
    let sa7_cfg = RenderConfig {
        sample_rate_hz: SAMPLE_RATE_HZ,
        ramp_samples: MIN_RAMP_SAMPLES,
        max_delay_samples: 512,
        threads: 1,
        track_late_ticks: true,
        band_filter: BandFilterKind::OnePole,
        pre_roll_sources: false,
        max_echo_taps: 0,
    };
    let sa7 = AudioRenderer::render_offline(sa7_sources, sa7_snaps, 10_240, sa7_cfg).unwrap();

    let (r3_sources, r3_snaps, r3_cfg) = build_r3_direct_model_scene();
    let r3 = AudioRenderer::render_offline(r3_sources, r3_snaps, 4_096, r3_cfg).unwrap();

    [
        sa7.to_f64_le_bytes(),
        sa7.to_wav_pcm24_bytes(),
        r3.to_f64_le_bytes(),
        r3.to_wav_pcm24_bytes(),
        libm_sin_control_bytes(),
    ]
}

/// Packs the 5 byte blobs into a single deterministic length-prefixed binary buffer.
fn pack_bundle(blobs: &[Vec<u8>; 5]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&AUDIO_WIRE_MAGIC);
    out.push(1);
    for blob in blobs {
        out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        out.extend_from_slice(blob);
    }
    out
}

fn unpack_bundle(bytes: &[u8]) -> [Vec<u8>; 5] {
    assert!(bytes.len() > 5 && bytes[0..4] == AUDIO_WIRE_MAGIC && bytes[4] == 1);
    let mut pos = 5usize;
    let mut blobs: [Vec<u8>; 5] = Default::default();
    for slot in &mut blobs {
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        *slot = bytes[pos..pos + len].to_vec();
        pos += len;
    }
    assert_eq!(pos, bytes.len());
    blobs
}

#[test]
fn audio_web_equivalence_bundle_round_trips_and_detects_single_bit_change() {
    let packed = pack_bundle(&render_sa20_bundle());
    let unpacked = unpack_bundle(&packed);
    assert_eq!(unpacked[0].len(), 10_240 * 16);
    assert_eq!(unpacked[2].len(), 4_096 * 16);

    let mut flipped = unpacked[0].clone();
    flipped[128] ^= 1;
    assert_ne!(flipped, unpacked[0]);
}

/// Natively: writes the native offline render bytes for the wasm `SA-20` run.
#[test]
#[ignore = "run by `cargo xtask web`, which names the file in CAV_AUDIO_WEB_EQUIVALENCE"]
fn audio_web_equivalence_native_bytes() {
    let path =
        std::env::var("CAV_AUDIO_WEB_EQUIVALENCE").expect("CAV_AUDIO_WEB_EQUIVALENCE names output file");
    let packed = pack_bundle(&render_sa20_bundle());
    std::fs::write(&path, &packed).expect("write audio equivalence native bytes");
    println!("audio web equivalence: {} native bytes written to {path}", packed.len());
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use cav_audio::{
        AudioWireMessage, BLOCK_LEN, SOFTWARE_LATENCY_SAMPLES, StereoFrame, WorkletAudioEngine,
        encode_message, verify_byte_identity,
    };
    use cav_core::cadence::keyed;
    use wasm_bindgen_test::wasm_bindgen_test;

    use super::*;

    const NATIVE: &[u8] = include_bytes!(env!("CAV_AUDIO_WEB_EQUIVALENCE"));

    #[wasm_bindgen_test]
    fn wasm_audio_equals_native_sa7_and_sa20() {
        // 1. SA-20: offline render bytes on wasm32-unknown-unknown equal native bytes bit for bit.
        let native_blobs = unpack_bundle(NATIVE);
        let wasm_blobs = render_sa20_bundle();
        let names = ["sa7_f64_le", "sa7_wav24", "r3_f64_le", "r3_wav24"];
        for (idx, name) in names.iter().enumerate() {
            assert_eq!(wasm_blobs[idx].len(), native_blobs[idx].len(), "SA-20 length mismatch on {name}");
            let diffs = wasm_blobs[idx].iter().zip(native_blobs[idx].iter()).filter(|(a, b)| a != b).count();
            assert_eq!(diffs, 0, "SA-20 {name} differed by {diffs} bytes between native and wasm");
        }

        // Control arm for SA-20: libm `f64::sin` differs between native and wasm platforms
        // (and differs from portable `sin_turns`).
        let libm_diffs_cross_platform =
            wasm_blobs[4].iter().zip(native_blobs[4].iter()).filter(|(a, b)| a != b).count();
        let mut portable_ref = Vec::with_capacity(wasm_blobs[4].len());
        for &f in &[217.3_f64, 443.1, 887.7, 1_319.9, 2_741.5, 4_127.9] {
            for sample in 0..512i64 {
                let phase_turns = (sample as f64) * f / SAMPLE_RATE;
                portable_ref.extend_from_slice(&sin_turns(phase_turns).to_le_bytes());
            }
        }
        let libm_vs_portable_diffs =
            wasm_blobs[4].iter().zip(portable_ref.iter()).filter(|(a, b)| a != b).count();
        assert!(
            libm_diffs_cross_platform > 0 || libm_vs_portable_diffs > 0,
            "SA-20 libm sin control must diverge (cross_platform={libm_diffs_cross_platform}, vs_portable={libm_vs_portable_diffs})"
        );

        // 2. SA-7 on wasm32: callback matrix (runs, 1..=1500 callbacks, 1/2/6 thread config via
        // single-thread wasm seam), wire split, impulse at n -> n + 128, and late-tick control.
        let (sources, snapshots) = build_sa7_scene();
        let cfg = RenderConfig {
            sample_rate_hz: SAMPLE_RATE_HZ,
            ramp_samples: MIN_RAMP_SAMPLES,
            max_delay_samples: 512,
            threads: 1,
            track_late_ticks: true,
            band_filter: BandFilterKind::OnePole,
            pre_roll_sources: false,
            max_echo_taps: 0,
        };
        let report = verify_byte_identity(&sources, &snapshots, 10_240, cfg).unwrap();
        assert_eq!(report.runs_compared, 10);
        assert_eq!(report.differing_f64_bytes, 0);
        assert_eq!(report.differing_wav_bytes, 0);

        // Exhaustive 1..=1500 callback sweep on wasm32 on a stateful voice.
        let sweep_src =
            vec![SoundSource::tone(SourceId(1), SourceAttachment::default(), 777.0, 0.05).unwrap()];
        let sweep_snaps: Vec<TickSnapshot> = (0..1_100u64)
            .map(|t| TickSnapshot {
                tick: ControlTick(t),
                listener_pose: Pose::at(Vec3::ZERO),
                sources: vec![SourceParams {
                    id: SourceId(1),
                    gain: 0.4 + 0.4 * cos_turns((t as f64) * 0.05),
                    band_gains: [0.85; EAR_BANDS],
                    delay_samples: 10.0 + 5.0 * sin_turns((t as f64) * 0.03),
                    pan: 0.5 * sin_turns((t as f64) * 0.02),
                    delay_kind: DelayKind::Cubic,
                    binaural: None,
                    diffraction: None,
                    echo_taps: Vec::new(),
                }],
                events: Vec::new(),
                reverb: None,
            })
            .collect();
        let sweep_sizes: Vec<usize> = (1..=1_500).collect();
        let sweep_total: usize = sweep_sizes.iter().sum();
        let sweep_offline =
            AudioRenderer::render_offline(sweep_src.clone(), sweep_snaps.clone(), sweep_total, cfg).unwrap();
        let sweep_cbs =
            AudioRenderer::render_with_callbacks(sweep_src, sweep_snaps, sweep_total, &sweep_sizes, cfg)
                .unwrap();
        assert_eq!(sweep_cbs.to_f64_le_bytes(), sweep_offline.to_f64_le_bytes());

        // Wire split round-trip on wasm32 in 128-frame worklet quanta == offline bytes.
        let mut engine = WorkletAudioEngine::try_new(SAMPLE_RATE_HZ).unwrap();
        let install_bytes = encode_message(&AudioWireMessage::InstallScene {
            epoch: 1,
            config: cfg,
            diffuse_order: None,
            sources: sources.clone(),
        })
        .unwrap();
        engine.apply_wire_bytes(&install_bytes).unwrap();
        for snap in &snapshots {
            let bytes =
                encode_message(&AudioWireMessage::Snapshot { epoch: 1, snapshot: Box::new(snap.clone()) })
                    .unwrap();
            engine.apply_wire_bytes(&bytes).unwrap();
        }
        let mut left = Vec::with_capacity(10_240);
        let mut right = Vec::with_capacity(10_240);
        while left.len() < 10_240 {
            let ask = BLOCK_LEN.min(10_240 - left.len());
            let (frames, _) = engine.pull_frames(ask);
            for f in frames {
                left.push(f.left);
                right.push(f.right);
            }
        }
        assert_eq!(engine.status().late_ticks, 0);
        let wire_rendered =
            cav_audio::RenderedAudio { sample_rate_hz: SAMPLE_RATE_HZ, left, right, late_ticks: Vec::new() };
        assert_eq!(wire_rendered.to_f64_le_bytes(), native_blobs[0]);
        assert_eq!(wire_rendered.to_wav_pcm24_bytes(), native_blobs[1]);

        // Exact software latency L = 128 on wasm32.
        let imp_src = vec![SoundSource::impulse(SourceId(7), SourceAttachment::default(), 37, 1.0).unwrap()];
        let imp_snap = TickSnapshot {
            tick: ControlTick(0),
            listener_pose: Pose::at(Vec3::ZERO),
            sources: vec![SourceParams {
                id: SourceId(7),
                gain: 1.0,
                band_gains: [1.0; EAR_BANDS],
                delay_samples: 0.0,
                pan: -1.0,
                delay_kind: DelayKind::Sinc16,
                binaural: None,
                diffraction: None,
                echo_taps: Vec::new(),
            }],
            events: Vec::new(),
            reverb: None,
        };
        let imp_out = AudioRenderer::render_with_callbacks(
            imp_src,
            vec![imp_snap],
            512,
            &[7, 128, 333],
            RenderConfig::default(),
        )
        .unwrap();
        for i in 0..512 {
            let want: f64 = if i == 37 + SOFTWARE_LATENCY_SAMPLES { 1.0 } else { 0.0 };
            assert_eq!(imp_out.left[i].to_bits(), want.to_bits(), "wasm impulse left[{i}]");
            assert_eq!(imp_out.right[i].to_bits(), 0.0_f64.to_bits(), "wasm impulse right[{i}]");
        }

        // Late-tick control on wasm32.
        let mut late_engine = WorkletAudioEngine::try_new(SAMPLE_RATE_HZ).unwrap();
        late_engine.apply_wire_bytes(&install_bytes).unwrap();
        for snap in snapshots.iter().filter(|s| s.tick != ControlTick(1)) {
            let bytes =
                encode_message(&AudioWireMessage::Snapshot { epoch: 1, snapshot: Box::new(snap.clone()) })
                    .unwrap();
            late_engine.apply_wire_bytes(&bytes).unwrap();
        }
        for _ in 0..20 {
            let _ = late_engine.pull_frames(BLOCK_LEN);
        }
        assert!(late_engine.status().late_ticks >= 1);

        let _ = keyed(0, 0, 0, 0);
        let _ = StereoFrame::ZERO;
    }
}
