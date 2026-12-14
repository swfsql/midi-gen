use super::*;
use crate::song::slice::{
    Event, Slice, SliceConfig, SliceSong, bpm_to_tempo_bin, canonical_after, parse_smf,
};
use burn_mamba::prelude::*;

fn tiny_model_config() -> SliceArConfig {
    let block = Mamba3Config::new(32)
        .with_state_rank(16)
        .with_expand(1)
        .with_per_head_dim(8)
        .with_ngroups(1)
        .with_mimo_rank(2)
        .with_micro_steps(1)
        .with_tap_pattern(TapPattern::HorizontalCarryOver)
        .with_gain(Gain::Projected)
        .with_kalman_kappa_init(1e-2)
        .with_tropical(Tropical::None)
        .with_untied(Vec::new())
        .with_a_floor(1e-4)
        .with_dt_min(1e-3)
        .with_dt_max(0.1)
        .with_dt_init_floor(1e-4)
        .with_dt_limit((0.0, 10.0))
        .with_has_proj_bias(true)
        .with_rotation_fraction(1.0)
        .with_has_outproj_norm(true)
        .with_rotation(RotationKind::Complex2D)
        .with_rotation_range(2.0)
        .with_siso_specialization(true)
        .with_siso_specialization_decode(true);
    SliceArConfig::new(2, block)
        .with_scan_options(
            Mamba3ScanOptions::new(SsdPath::SerialRecalculated)
                .with_chunk_len(Some(2))
                .with_pathway(Pathway::SingleSsd),
        )
        .with_d_inner(24)
        .with_n_enc_layers(1)
        .with_n_dec_layers(1)
        .with_inner_n_heads(2)
        .with_inner_mlp_dim(32)
        .with_max_events_per_slice(4)
        .with_active_harmony(true)
        .with_start_latents(2)
}

#[test]
fn greedy_and_sampled_rollouts_write_valid_midi() {
    let device = Device::default();
    device.seed(5);
    let cfg = tiny_model_config();
    let slice_cfg = SliceConfig::new().with_max_events_per_slice(cfg.max_events_per_slice);
    let model = cfg.init(&device).valid();
    let mut rng = ChaCha8Rng::seed_from_u64(123);

    let greedy_a = rollout_song(&model, &device, None, 6, DecodeMode::Greedy, &mut rng);
    let greedy_b = rollout_song(&model, &device, None, 6, DecodeMode::Greedy, &mut rng);
    assert_eq!(6, greedy_a.len());
    assert_eq!(greedy_a, greedy_b, "greedy decode must be deterministic");

    let sampled = rollout_song(
        &model,
        &device,
        None,
        6,
        DecodeMode::Sampled {
            temperature: 1.0,
            top_p: 0.95,
        },
        &mut rng,
    );
    assert_eq!(6, sampled.len());

    let tmp = temp_dir::TempDir::with_prefix("midi-gen-gen-test-").unwrap();
    let path = tmp.path().join("out.mid");
    write_song_mid(&sampled, &slice_cfg, &path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let smf = midly::Smf::parse(&bytes).expect("generated file must parse as valid SMF");
    let reparsed = parse_smf(&smf, &slice_cfg);
    assert!(!reparsed.is_empty());
}

#[test]
fn teacher_forced_render_produces_expected_length() {
    let device = Device::default();
    device.seed(9);
    let cfg = tiny_model_config();
    let model = cfg.init(&device).valid();
    let mut rng = ChaCha8Rng::seed_from_u64(77);

    let seed = SliceSong {
        song_id: 1,
        slices: vec![
            Slice {
                delta: 0,
                events: vec![
                    Event::Tempo {
                        bin: bpm_to_tempo_bin(120.0),
                    },
                    Event::Melodic {
                        instrument: 0,
                        pitch: 60,
                        duration: 10,
                    },
                ],
            },
            Slice {
                delta: 12,
                events: vec![Event::Melodic {
                    instrument: 0,
                    pitch: 64,
                    duration: 10,
                }],
            },
            Slice {
                delta: 12,
                events: vec![Event::Melodic {
                    instrument: 0,
                    pitch: 67,
                    duration: 10,
                }],
            },
        ],
    };

    let rendered = render_teacher_forced_song(&model, &device, &seed, 3, DecodeMode::Greedy, &mut rng);
    assert_eq!(3, rendered.len());
    let real: Vec<u8> = seed.slices.iter().map(|s| s.delta).collect();
    let got: Vec<u8> = rendered.slices.iter().map(|s| s.delta).collect();
    assert_eq!(real, got, "a teacher-forced render must keep the real deltas");
}

/// Every decoded slice keeps canonical order, even from an untrained model at a high temperature.
#[test]
fn decoded_slices_obey_canonical_order() {
    let device = Device::default();
    device.seed(11);
    let cfg = tiny_model_config();
    let model = cfg.init(&device).valid();
    let mut rng = ChaCha8Rng::seed_from_u64(2024);
    let mode = DecodeMode::Sampled {
        temperature: 3.0,
        top_p: 1.0,
    };

    let mut events_seen = 0usize;
    for _ in 0..4 {
        let song = rollout_song(&model, &device, None, 12, mode, &mut rng);
        for slice in &song.slices {
            let mut prev = None;
            for &ev in &slice.events {
                assert!(canonical_after(prev, ev), "{ev:?} breaks canonical order after {prev:?}");
                prev = Some(ev);
                events_seen += 1;
            }
        }
    }
    assert!(events_seen > 0, "the untrained model must emit events for the test to mean anything");
}
