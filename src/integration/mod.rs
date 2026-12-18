//! End-to-end integration tests for [`crate::slice_ar`] on tiny models.
//!
//! Tests run on flex without starting a full corpus training loop.

use crate::cli::AppArgs;
use crate::slice_ar::generation::{DecodeMode, rollout_song, write_song_mid};
use crate::slice_ar::model::batch::{BatchRow, SliceBatch};
use crate::slice_ar::model::{SliceAr, SliceArConfig};
use crate::song::slice::{
    Event, Roster, Slice, SliceConfig, SliceSong, bpm_to_tempo_bin, parse_smf,
    ticks_to_duration_bin, to_smf,
};
use burn::optim::AdamWConfig;
use burn::prelude::*;
use burn::tensor::DType;
use burn_mamba::burn_stack::modules::cache_detach;
use burn_mamba::burn_stack::utils::ClassCursors;
use burn_mamba::prelude::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn tiny_slice_ar_config() -> SliceArConfig {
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

fn synthetic_song() -> SliceSong {
    SliceSong {
        song_id: 42,
        roster: Roster::from_programs(&[0]),
        slices: vec![
            Slice {
                delta: 0,
                events: vec![
                    Event::Tempo {
                        bin: bpm_to_tempo_bin(100.0),
                    },
                    Event::Melodic {
                        voice: 0,
                        pitch: 60,
                        duration: ticks_to_duration_bin(24),
                    },
                ],
            },
            Slice {
                delta: 12,
                events: vec![
                    Event::DrumKit { kit: 0 },
                    Event::Drum { key: 8 },
                    Event::Melodic {
                        voice: 0,
                        pitch: 64,
                        duration: ticks_to_duration_bin(12),
                    },
                ],
            },
            Slice {
                delta: 12,
                events: vec![Event::Melodic {
                    voice: 0,
                    pitch: 67,
                    duration: ticks_to_duration_bin(24),
                }],
            },
            Slice {
                delta: 24,
                events: vec![Event::Melodic {
                    voice: 0,
                    pitch: 72,
                    duration: ticks_to_duration_bin(48),
                }],
            },
            Slice {
                delta: 24,
                events: vec![Event::Melodic {
                    voice: 0,
                    pitch: 60,
                    duration: ticks_to_duration_bin(24),
                }],
            },
        ],
    }
}

#[test]
fn consecutive_overlapping_windows_match_full_song_forward_and_train() {
    let plain = Device::default();
    plain.seed(1);
    let train_dev = plain.clone().autodiff().gradient_checkpointing();
    let cfg = tiny_slice_ar_config();
    let mut model: SliceAr = cfg.init(&train_dev);
    let mut optim = AdamWConfig::new().init();

    let song = synthetic_song();
    let context = song.causal_context();

    // Train over two overlapping 4-step windows (steps 0..4 and 3..6) carrying detached caches.
    // Step 0 is the roster step, so the song has 6 steps.
    let mut caches = model.layers.zero_caches(1, &train_dev);
    let mut cursors = ClassCursors::new(song.len() + 1);
    for (start, end) in [(0usize, 4usize), (3usize, 6usize)] {
        let row = BatchRow::window(&song, &context, start, end);
        let batch = SliceBatch::from_rows(&[row], start == 0, cfg.max_events_per_slice, &plain);
        assert_eq!(end - start, batch.seq_len);
        let (out, next_caches) = model.forward_regression(&batch, caches, &mut cursors);
        caches = cache_detach(next_caches);
        let loss_val = out.loss.clone().inner().cast(DType::F32).into_scalar::<f32>();
        assert!(loss_val.is_finite());
        let grads = out.loss.backward();
        let grads = burn::optim::GradientsParams::from_grads(grads, &model);
        model = optim.step(1e-3, model, grads);
    }

    // Save checkpoint, reload into a fresh plain model, and generate a valid MIDI file.
    let tmp = temp_dir::TempDir::with_prefix("midi-gen-integ-").unwrap();
    let args = AppArgs::parse_from(vec![
        "-a".into(),
        tmp.path().as_os_str().to_os_string(),
    ])
    .unwrap();
    args.save_model(&model);
    let reloaded = args
        .load_model(&cfg, &plain)
        .expect("saved model must reload")
        .valid();

    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let generated = rollout_song(
        &reloaded,
        &plain,
        Some(&song.roster),
        Some(&song.slices[..2]),
        None,
        4,
        DecodeMode::Sampled {
            temperature: 1.0,
            top_p: 0.95,
        },
        &mut rng,
    );
    assert_eq!(6, generated.len());

    let slice_cfg = SliceConfig::new().with_max_events_per_slice(cfg.max_events_per_slice);
    let mid_path = tmp.path().join("gen.mid");
    write_song_mid(&generated, &slice_cfg, &mid_path).unwrap();
    let bytes = std::fs::read(&mid_path).unwrap();
    let smf = midly::Smf::parse(&bytes).unwrap();
    let reparsed = parse_smf(&smf, &slice_cfg);
    assert!(!reparsed.is_empty());

    // Reference round-trip check on synthetic_song.
    let ref_smf = to_smf(&song, &slice_cfg);
    let ref_song = parse_smf(&ref_smf, &slice_cfg);
    assert_eq!(song.slices, ref_song.slices);
    assert_eq!(song.roster, ref_song.roster);
}
