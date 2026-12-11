use super::*;
use crate::song::slice::{Slice, SliceSong, bpm_to_tempo_bin, ticks_to_duration_bin};
use burn::tensor::DType;

fn tiny_config(causal_ctx: bool) -> SliceArConfig {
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
        .with_active_harmony(causal_ctx)
        .with_active_instruments(causal_ctx)
        .with_beat_phase(causal_ctx)
        .with_start_latents(2)
        .with_mlp_dim(Some(48))
        .with_multi_gate_streams(2)
}

fn sample_song_a() -> SliceSong {
    SliceSong {
        song_id: 1,
        slices: vec![
            Slice {
                delta: 0,
                events: vec![
                    Event::Tempo {
                        bin: bpm_to_tempo_bin(120.0),
                    },
                    Event::DrumKit { kit: 0 },
                    Event::Melodic {
                        instrument: 0,
                        pitch: 60,
                        duration: ticks_to_duration_bin(24),
                    },
                ],
            },
            Slice {
                delta: 12,
                events: vec![
                    Event::Drum {
                        key: 8,
                        duration: ticks_to_duration_bin(6),
                    },
                    Event::Melodic {
                        instrument: 5,
                        pitch: 64,
                        duration: ticks_to_duration_bin(12),
                    },
                ],
            },
            Slice {
                delta: 12,
                events: vec![],
            },
            Slice {
                delta: 24,
                events: vec![Event::Melodic {
                    instrument: 0,
                    pitch: 67,
                    duration: ticks_to_duration_bin(24),
                }],
            },
            Slice {
                delta: 12,
                events: vec![Event::Drum {
                    key: 10,
                    duration: ticks_to_duration_bin(3),
                }],
            },
        ],
    }
}

fn sample_song_b() -> SliceSong {
    SliceSong {
        song_id: 2,
        slices: vec![
            Slice {
                delta: 0,
                events: vec![
                    Event::Tempo {
                        bin: bpm_to_tempo_bin(100.0),
                    },
                    Event::Melodic {
                        instrument: 12,
                        pitch: 48,
                        duration: ticks_to_duration_bin(48),
                    },
                ],
            },
            Slice {
                delta: 24,
                events: vec![Event::Melodic {
                    instrument: 12,
                    pitch: 55,
                    duration: ticks_to_duration_bin(24),
                }],
            },
            Slice {
                delta: 24,
                events: vec![Event::Melodic {
                    instrument: 12,
                    pitch: 52,
                    duration: ticks_to_duration_bin(24),
                }],
            },
        ],
    }
}

fn to_f32_vec<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.cast(DType::F32)
        .into_data()
        .iter::<f32>()
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn prime_then_step_matches_chunked_forward_slice_by_slice() {
    let device = Device::default();
    device.seed(42);
    let cfg = tiny_config(true);
    let model = cfg.init(&device);
    let song = sample_song_a();
    let batch = SliceBatch::from_songs(&[&song], cfg.max_events_per_slice, &device);

    // Chunked forward over inputs[0..seq-1] predicts slices[0..seq].
    let inputs = batch.narrow_slices(0, batch.seq_len - 1);
    let caches = model.layers.zero_caches(1, &device);
    let mut cursors = ClassCursors::new(song.len());
    let (h_chunked, _c) = model.forward_temporal(&inputs, caches, &mut cursors);
    let chunked_vec = to_f32_vec(h_chunked);

    // Recurrent prime + step over the exact same slices.
    let caches = model.layers.zero_caches(1, &device);
    let mut cursors = ClassCursors::stream();
    let (h0, mut caches) = model.prime(1, caches, &mut cursors);
    let mut step_vecs = to_f32_vec(h0.expect("start latents must emit h0"));
    for t in 0..(batch.seq_len - 1) {
        let single = batch.narrow_slices(t, 1);
        let (ht, next_caches) = model.step(&single, caches, &mut cursors);
        caches = next_caches;
        step_vecs.extend(to_f32_vec(ht));
    }

    let diff = max_abs_diff(&chunked_vec, &step_vecs);
    assert!(diff < 1e-4, "prime+step vs chunked forward diff {diff} too large");
}

#[test]
fn sequential_slot_decoder_matches_parallel_teacher_forced_decoder() {
    let device = Device::default();
    device.seed(7);
    let cfg = tiny_config(true);
    let model = cfg.init(&device);
    let song = sample_song_a();
    let batch = SliceBatch::from_songs(&[&song], cfg.max_events_per_slice, &device);

    let inputs = batch.narrow_slices(0, batch.seq_len - 1);
    let caches = model.layers.zero_caches(1, &device);
    let mut cursors = ClassCursors::new(song.len());
    let (h_bmd, _) = model.forward_temporal(&inputs, caches, &mut cursors);
    let par = model.decode_teacher_forced(h_bmd.clone(), &batch);

    // Check slice 1 (has non-zero active harmony, seen instruments, and beat phase from slice 0).
    let ctx_all = song.causal_context();
    let slice = &song.slices[1];
    let h1_bd = h_bmd.narrow(1, 1, 1).reshape([1, cfg.mamba_block.d_model]);
    let mut prev_embs: Option<Tensor<3>> = None;
    for slot in 0..=slice.events.len() {
        let u_bd = model.decode_slot_hidden(&h1_bd, &[slice.delta], &[ctx_all[1]], prev_embs.as_ref());
        let kind_seq = to_f32_vec(model.heads.kind_logits_2d(&u_bd));
        let kind_par = to_f32_vec(par.kind_nlc.clone().narrow(0, 1, 1).narrow(1, slot, 1));
        assert!(
            max_abs_diff(&kind_seq, &kind_par) < 1e-4,
            "kind logits mismatch at slot {slot}"
        );

        if let Some(&ev) = slice.events.get(slot) {
            if let Event::Melodic {
                instrument, pitch, ..
            } = ev
            {
                let instr_seq = to_f32_vec(model.heads.instr_logits_2d(&u_bd));
                let instr_par =
                    to_f32_vec(par.instr_nlc.clone().narrow(0, 1, 1).narrow(1, slot, 1));
                assert!(max_abs_diff(&instr_seq, &instr_par) < 1e-4);

                let (pitch_t, u_p) =
                    model.heads.pitch_logits_2d(&u_bd, &[instrument], &model.event_embed);
                let pitch_par =
                    to_f32_vec(par.pitch_nlc.clone().narrow(0, 1, 1).narrow(1, slot, 1));
                assert!(max_abs_diff(&to_f32_vec(pitch_t), &pitch_par) < 1e-4);

                let dur_t = model.heads.dur_logits_2d(&u_p, &[pitch], &model.event_embed);
                let dur_par = to_f32_vec(par.dur_nlc.clone().narrow(0, 1, 1).narrow(1, slot, 1));
                assert!(max_abs_diff(&to_f32_vec(dur_t), &dur_par) < 1e-4);
            }
            let e_b1d = model.event_embed.embed_events_batch(&[ev], &device);
            prev_embs = Some(match prev_embs {
                Some(p) => Tensor::cat(vec![p, e_b1d], 1),
                None => e_b1d,
            });
        }
    }
}

#[test]
fn right_padded_batch_keeps_rows_independent() {
    let device = Device::default();
    device.seed(11);
    let cfg = tiny_config(true);
    let model = cfg.init(&device);
    let a = sample_song_a();
    let b = sample_song_b();

    let batch_ab = SliceBatch::from_songs(&[&a, &b], cfg.max_events_per_slice, &device);
    let inputs_ab = batch_ab.narrow_slices(0, batch_ab.seq_len - 1);
    let (h_ab, _) = model.forward_temporal(
        &inputs_ab,
        model.layers.zero_caches(2, &device),
        &mut ClassCursors::new(batch_ab.seq_len),
    );

    // Run row B alone (length 3, vs padded length 5 in batch_ab).
    let batch_b = SliceBatch::from_songs(&[&b], cfg.max_events_per_slice, &device);
    let inputs_b = batch_b.narrow_slices(0, batch_b.seq_len - 1);
    let (h_b_alone, _) = model.forward_temporal(
        &inputs_b,
        model.layers.zero_caches(1, &device),
        &mut ClassCursors::new(batch_b.seq_len),
    );

    let h_b_from_batch = h_ab.narrow(0, 1, 1).narrow(1, 0, b.len());
    let diff = max_abs_diff(&to_f32_vec(h_b_from_batch), &to_f32_vec(h_b_alone));
    assert!(diff < 1e-4, "padded row drifted from solo row by {diff}");
}

#[test]
fn autodiff_step_produces_finite_loss_and_gradients_across_all_parts() {
    let plain = Device::default();
    plain.seed(99);
    let train_dev = plain.clone().autodiff().gradient_checkpointing();
    let cfg = tiny_config(true);
    let model = cfg.init(&train_dev);

    let a = sample_song_a();
    let b = sample_song_b();
    let batch = SliceBatch::from_songs(&[&a, &b], cfg.max_events_per_slice, &plain);
    let caches = model.layers.zero_caches(2, &train_dev);
    let mut cursors = ClassCursors::new(batch.seq_len);

    let (out, _caches) = model.forward_regression(&batch, caches, &mut cursors);
    let loss_val = out.loss.clone().inner().cast(DType::F32).into_scalar::<f32>();
    assert!(loss_val.is_finite() && loss_val > 0.0, "unexpected loss {loss_val}");
    assert!(!out.nll_per_slice.is_autodiff());
    assert!(!out.delta.nll.is_autodiff());

    let grads = out.loss.backward();
    // Gradients must reach encoder, Mamba-3 backbone, and decoder heads.
    assert!(model.enc_to_model.weight.grad(&grads).is_some());
    assert!(model.delta_head.weight.grad(&grads).is_some());
    assert!(model.heads.kind_head.weight.grad(&grads).is_some());
    assert!(model.heads.pitch_head.weight.grad(&grads).is_some());
    assert!(model.heads.drum_dur_head.weight.grad(&grads).is_some());
    assert!(model.enc_ctx.harmony.as_ref().unwrap().weight.grad(&grads).is_some());
    assert!(model.enc_ctx.instruments.as_ref().unwrap().weight.grad(&grads).is_some());
    assert!(model.enc_ctx.beat_phase.as_ref().unwrap().weight.grad(&grads).is_some());
    assert!(model.dec_ctx.harmony.as_ref().unwrap().weight.grad(&grads).is_some());
    assert!(model.dec_ctx.instruments.as_ref().unwrap().weight.grad(&grads).is_some());
    assert!(model.dec_ctx.beat_phase.as_ref().unwrap().weight.grad(&grads).is_some());
}

#[test]
fn causal_context_off_control_runs_cleanly() {
    let device = Device::default();
    device.seed(3);
    let cfg = tiny_config(false);
    let model = cfg.init(&device);
    assert!(model.enc_ctx.harmony.is_none());
    assert!(model.enc_ctx.instruments.is_none());
    assert!(model.enc_ctx.beat_phase.is_none());
    assert!(model.dec_ctx.harmony.is_none());
    assert!(model.dec_ctx.instruments.is_none());
    assert!(model.dec_ctx.beat_phase.is_none());

    let song = sample_song_a();
    let batch = SliceBatch::from_songs(&[&song], cfg.max_events_per_slice, &device);
    let caches = model.layers.zero_caches(1, &device);
    let mut cursors = ClassCursors::new(song.len());
    let (out, _) = model.forward_regression(&batch, caches, &mut cursors);
    let loss_val = out.loss.cast(DType::F32).into_scalar::<f32>();
    assert!(loss_val.is_finite() && loss_val > 0.0);
}

#[test]
fn fixed_window_right_padding_preserves_exact_loss() {
    let device = Device::default();
    device.seed(19);
    let cfg = tiny_config(true);
    let model = cfg.init(&device);
    let song = sample_song_b();
    let ctx = song.causal_context();

    let unpadded = SliceBatch::from_windows(
        &[song.slices.as_slice()],
        &[ctx.as_slice()],
        cfg.max_events_per_slice,
        &device,
    );
    let (out_u, _) = model.forward_regression(
        &unpadded,
        model.layers.zero_caches(1, &device),
        &mut ClassCursors::new(song.len()),
    );

    let padded = SliceBatch::from_windows_padded(
        &[song.slices.as_slice()],
        &[ctx.as_slice()],
        cfg.max_events_per_slice,
        8,
        &device,
    );
    assert!(padded.has_padding);
    assert_eq!(8, padded.seq_len);
    let (out_p, _) = model.forward_regression(
        &padded,
        model.layers.zero_caches(1, &device),
        &mut ClassCursors::new(8),
    );

    let lu = out_u.loss.cast(DType::F32).into_scalar::<f32>();
    let lp = out_p.loss.cast(DType::F32).into_scalar::<f32>();
    assert!(
        (lu - lp).abs() < 1e-4,
        "padded loss {lp} drifted from unpadded loss {lu}"
    );
}
