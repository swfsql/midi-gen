use super::*;
use crate::slice_ar::model::batch::BatchRow;
use crate::song::slice::{Roster, Slice, SliceSong, bpm_to_tempo_bin, ticks_to_duration_bin};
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
        .with_active_voices(causal_ctx)
        .with_beat_phase(causal_ctx)
        .with_start_latents(2)
        .with_mlp_dim(Some(48))
        .with_multi_gate_streams(2)
}

fn sample_song_a() -> SliceSong {
    SliceSong {
        song_id: 1,
        roster: Roster::from_programs(&[0, 5]),
        slices: vec![
            Slice {
                delta: 0,
                events: vec![
                    Event::Tempo {
                        bin: bpm_to_tempo_bin(120.0),
                    },
                    Event::DrumKit { kit: 0 },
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
                    Event::Drum { key: 8 },
                    Event::Melodic {
                        voice: 1,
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
                    voice: 0,
                    pitch: 67,
                    duration: ticks_to_duration_bin(24),
                }],
            },
            Slice {
                delta: 12,
                events: vec![Event::Drum { key: 10 }],
            },
        ],
    }
}

fn sample_song_b() -> SliceSong {
    SliceSong {
        song_id: 2,
        roster: Roster::from_programs(&[12]),
        slices: vec![
            Slice {
                delta: 0,
                events: vec![
                    Event::Tempo {
                        bin: bpm_to_tempo_bin(100.0),
                    },
                    Event::Melodic {
                        voice: 0,
                        pitch: 48,
                        duration: ticks_to_duration_bin(48),
                    },
                ],
            },
            Slice {
                delta: 24,
                events: vec![Event::Melodic {
                    voice: 0,
                    pitch: 55,
                    duration: ticks_to_duration_bin(24),
                }],
            },
            Slice {
                delta: 24,
                events: vec![Event::Melodic {
                    voice: 0,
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

/// The recurrent path (prime, roster step, then one slice per step) matches the chunked forward
/// over the same steps.
#[test]
fn prime_then_step_matches_chunked_forward_slice_by_slice() {
    let device = Device::default();
    device.seed(42);
    let cfg = tiny_config(true);
    let model = cfg.init(&device);
    let song = sample_song_a();
    let batch = SliceBatch::from_songs(&[&song], cfg.max_events_per_slice, &device);
    assert!(batch.roster_step);
    assert_eq!(song.len() + 1, batch.seq_len);

    // Chunked forward over steps[0..seq-1] predicts the roster and slices[0..len].
    let inputs = batch.narrow_slices(0, batch.seq_len - 1);
    let caches = model.layers.zero_caches(1, &device);
    let mut cursors = ClassCursors::new(batch.seq_len);
    let (h_chunked, _c) = model.forward_temporal(&inputs, caches, &mut cursors);
    let chunked_vec = to_f32_vec(h_chunked);

    // Recurrent prime + step over the exact same steps. Step 0 is the roster step.
    let caches = model.layers.zero_caches(1, &device);
    let mut cursors = ClassCursors::stream();
    let (h0, mut caches) = model.prime(1, caches, &mut cursors);
    let mut step_vecs = to_f32_vec(h0.expect("start latents must emit h0"));
    for t in 0..(batch.seq_len - 1) {
        let single = batch.narrow_slices(t, 1);
        assert_eq!(t == 0, single.roster_step);
        let (ht, next_caches) = model.step(&single, caches, &mut cursors);
        caches = next_caches;
        step_vecs.extend(to_f32_vec(ht));
    }

    let diff = max_abs_diff(&chunked_vec, &step_vecs);
    assert!(diff < 1e-4, "prime+step vs chunked forward diff {diff} too large");
}

/// The sequential slot and roster decoders of generation match the parallel teacher-forced
/// decoders.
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
    let mut cursors = ClassCursors::new(batch.seq_len);
    let (h_bmd, _) = model.forward_temporal(&inputs, caches, &mut cursors);
    let par = model.decode_teacher_forced(h_bmd.clone(), &batch);
    let d_model = cfg.mamba_block.d_model;

    // Roster decoder: position j predicts voice j or End.
    let (instr_1v, group_1v, active_1v) = roster_tensors(&song.roster, &device);
    let keys_1vd = model.event_embed.roster_keys(instr_1v, group_1v);
    let roster_par = par.roster_bvc.clone().expect("the targets hold the roster step");
    let h0_bd = h_bmd.clone().narrow(1, 0, 1).reshape([1, d_model]);
    for j in 0..=song.roster.active_count() {
        let prefix = (j > 0).then(|| keys_1vd.clone().narrow(1, 0, j));
        let u_1jd = model.roster_decoder_hidden(&h0_bd, prefix, None);
        let u_1d = u_1jd.narrow(1, j, 1).reshape([1, cfg.d_inner]);
        let seq = to_f32_vec(model.heads.roster_logits_2d(&u_1d));
        let par_j = to_f32_vec(roster_par.clone().narrow(1, j, 1));
        assert!(max_abs_diff(&seq, &par_j) < 1e-4, "roster logits mismatch at position {j}");
    }

    // Slice 1 is step 2. It has non-zero active harmony, active voices, and beat phase.
    let ctx_all = song.causal_context();
    let slice = &song.slices[1];
    let step = 2;
    let h1_bd = h_bmd.narrow(1, step, 1).reshape([1, d_model]);
    let mut prev_embs: Option<Tensor<3>> = None;
    for slot in 0..=slice.events.len() {
        let u_bd = model.decode_slot_hidden(
            &h1_bd,
            &[slice.delta],
            &[ctx_all[1]],
            prev_embs.as_ref(),
            None,
        );
        let kind_seq = to_f32_vec(model.heads.kind_logits_2d(&u_bd));
        let kind_par = to_f32_vec(par.kind_nlc.clone().narrow(0, step, 1).narrow(1, slot, 1));
        assert!(
            max_abs_diff(&kind_seq, &kind_par) < 1e-4,
            "kind logits mismatch at slot {slot}"
        );

        if let Some(&ev) = slice.events.get(slot) {
            if let Event::Melodic { voice, pitch, .. } = ev {
                let voice_seq = to_f32_vec(model.heads.voice_logits_2d(&u_bd, &keys_1vd, &active_1v));
                let voice_par =
                    to_f32_vec(par.voice_nlc.clone().narrow(0, step, 1).narrow(1, slot, 1));
                assert!(max_abs_diff(&voice_seq, &voice_par) < 1e-4);
                // Only the two declared voices keep a finite score.
                assert!(voice_seq[2..].iter().all(|&x| x <= INACTIVE_VOICE_LOGIT + 1.0));

                let (pitch_t, u_p) =
                    model
                        .heads
                        .pitch_logits_2d(&u_bd, &[voice], &song.roster, &model.event_embed);
                let pitch_par =
                    to_f32_vec(par.pitch_nlc.clone().narrow(0, step, 1).narrow(1, slot, 1));
                assert!(max_abs_diff(&to_f32_vec(pitch_t), &pitch_par) < 1e-4);

                let dur_t = model.heads.dur_logits_2d(&u_p, &[pitch], &model.event_embed);
                let dur_par =
                    to_f32_vec(par.dur_nlc.clone().narrow(0, step, 1).narrow(1, slot, 1));
                assert!(max_abs_diff(&to_f32_vec(dur_t), &dur_par) < 1e-4);
            }
            let e_b1d = model
                .event_embed
                .embed_events_batch(&[ev], &song.roster, &device);
            prev_embs = Some(match prev_embs {
                Some(p) => Tensor::cat(vec![p, e_b1d], 1),
                None => e_b1d,
            });
        }
    }
}

/// A right-padded row with its own roster matches the same row alone, in the temporal stack, the
/// voice head and the roster head.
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

    // Run row B alone (4 steps, vs padded length 6 in batch_ab).
    let batch_b = SliceBatch::from_songs(&[&b], cfg.max_events_per_slice, &device);
    let inputs_b = batch_b.narrow_slices(0, batch_b.seq_len - 1);
    let (h_b_alone, _) = model.forward_temporal(
        &inputs_b,
        model.layers.zero_caches(1, &device),
        &mut ClassCursors::new(batch_b.seq_len),
    );

    let steps_b = b.len() + 1;
    let h_b_from_batch = h_ab.clone().narrow(0, 1, 1).narrow(1, 0, steps_b);
    let diff = max_abs_diff(&to_f32_vec(h_b_from_batch), &to_f32_vec(h_b_alone.clone()));
    assert!(diff < 1e-4, "padded row drifted from solo row by {diff}");

    let par_ab = model.decode_teacher_forced(h_ab, &batch_ab);
    let par_b = model.decode_teacher_forced(h_b_alone, &batch_b);
    let m_ab = batch_ab.seq_len;
    let voice_ab = to_f32_vec(par_ab.voice_nlc.narrow(0, m_ab, steps_b));
    let voice_b = to_f32_vec(par_b.voice_nlc);
    assert!(max_abs_diff(&voice_ab, &voice_b) < 1e-4, "voice logits leak across rows");
    let roster_ab = to_f32_vec(par_ab.roster_bvc.unwrap().narrow(0, 1, 1));
    let roster_b = to_f32_vec(par_b.roster_bvc.unwrap());
    assert!(max_abs_diff(&roster_ab, &roster_b) < 1e-4, "roster logits leak across rows");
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
    // Roster positions: 2 voices + End for song a, 1 voice + End for song b.
    let roster_count = out.roster.count.clone().into_scalar::<f32>();
    assert_eq!(5.0, roster_count);
    // Every slice is supervised, and the roster step supervises no slice.
    let slice_count = out.slice_count.clone().into_scalar::<f32>();
    assert_eq!((a.len() + b.len()) as f32, slice_count);

    let grads = out.loss.backward();
    // Gradients must reach encoder, Mamba-3 backbone, decoder heads, and the roster path.
    assert!(model.enc_to_model.weight.grad(&grads).is_some());
    assert!(model.delta_head.weight.grad(&grads).is_some());
    assert!(model.heads.kind_head.weight.grad(&grads).is_some());
    assert!(model.heads.voice_query.weight.grad(&grads).is_some());
    assert!(model.heads.cond_voice.weight.grad(&grads).is_some());
    assert!(model.heads.pitch_head.weight.grad(&grads).is_some());
    assert!(model.heads.drum_head.weight.grad(&grads).is_some());
    assert!(model.heads.roster_head.weight.grad(&grads).is_some());
    assert!(model.event_embed.voice.weight.grad(&grads).is_some());
    assert!(model.roster_token.val().grad(&grads).is_some());
    assert!(model.roster_pos_embed.val().grad(&grads).is_some());
    assert!(model.enc_ctx.harmony.as_ref().unwrap().weight.grad(&grads).is_some());
    assert!(model.enc_ctx.voices.as_ref().unwrap().weight.grad(&grads).is_some());
    assert!(model.enc_ctx.beat_phase.as_ref().unwrap().weight.grad(&grads).is_some());
    assert!(model.dec_ctx.harmony.as_ref().unwrap().weight.grad(&grads).is_some());
    assert!(model.dec_ctx.voices.as_ref().unwrap().weight.grad(&grads).is_some());
    assert!(model.dec_ctx.beat_phase.as_ref().unwrap().weight.grad(&grads).is_some());
}

/// A window that does not start at step 0 holds no roster step and no roster loss.
#[test]
fn later_window_has_no_roster_targets() {
    let device = Device::default();
    device.seed(23);
    let cfg = tiny_config(true);
    let model = cfg.init(&device);
    let song = sample_song_a();
    let ctx = song.causal_context();

    let row = BatchRow::window(&song, &ctx, 3, 6);
    assert_eq!(&song.slices[2..5], row.slices);
    let batch = SliceBatch::from_rows(&[row], false, cfg.max_events_per_slice, &device);
    assert!(!batch.roster_step);
    assert!(batch.decoder_targets_with_end().roster.is_none());

    // The cursors already passed the start latents, as in a later training window.
    let mut cursors = ClassCursors::stream();
    cursors.stack = model.start_latents() + 3;
    let (out, _) = model.forward_regression(&batch, model.layers.zero_caches(1, &device), &mut cursors);
    assert_eq!(0.0, out.roster.count.into_scalar::<f32>());
    assert!(out.loss.cast(DType::F32).into_scalar::<f32>().is_finite());
}

#[test]
fn causal_context_off_control_runs_cleanly() {
    let device = Device::default();
    device.seed(3);
    let cfg = tiny_config(false);
    let model = cfg.init(&device);
    assert!(model.enc_ctx.harmony.is_none());
    assert!(model.enc_ctx.voices.is_none());
    assert!(model.enc_ctx.beat_phase.is_none());
    assert!(model.dec_ctx.harmony.is_none());
    assert!(model.dec_ctx.voices.is_none());
    assert!(model.dec_ctx.beat_phase.is_none());

    let song = sample_song_a();
    let batch = SliceBatch::from_songs(&[&song], cfg.max_events_per_slice, &device);
    let caches = model.layers.zero_caches(1, &device);
    let mut cursors = ClassCursors::new(batch.seq_len);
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
    let row = BatchRow::window(&song, &ctx, 0, song.len() + 1);

    let unpadded = SliceBatch::from_rows(&[row], true, cfg.max_events_per_slice, &device);
    let (out_u, _) = model.forward_regression(
        &unpadded,
        model.layers.zero_caches(1, &device),
        &mut ClassCursors::new(unpadded.seq_len),
    );

    let padded = SliceBatch::from_rows_padded(&[row], true, cfg.max_events_per_slice, 8, &device);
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

/// Style conditioning keeps forward-step parity, batch independence, and finite gradients with
/// dropout and fractional Quaternion4D rotation.
#[test]
fn style_tier_dropout_and_quaternion_parity() {
    let plain = Device::default();
    plain.seed(31);
    let mut cfg = tiny_config(true)
        .with_num_style_tiers(4)
        .with_dropout(0.15);
    cfg.mamba_block = cfg
        .mamba_block
        .with_rotation(RotationKind::Quaternion4D)
        .with_rotation_fraction(0.25);

    let train_dev = plain.clone().autodiff().gradient_checkpointing();
    let train_model = cfg.init(&train_dev);
    let a = sample_song_a();
    let b = sample_song_b();
    let batch = SliceBatch::from_songs_with_tiers(
        &[(&a, Some(0)), (&b, Some(2))],
        cfg.max_events_per_slice,
        &plain,
    );
    let (out, _) = train_model.forward_regression(
        &batch,
        train_model.layers.zero_caches(2, &train_dev),
        &mut ClassCursors::new(batch.seq_len),
    );
    let loss_val = out.loss.clone().inner().cast(DType::F32).into_scalar::<f32>();
    assert!(loss_val.is_finite() && loss_val > 0.0);
    let grads = out.loss.backward();
    assert!(
        train_model
            .style_embed
            .as_ref()
            .unwrap()
            .weight
            .grad(&grads)
            .is_some()
    );

    // Valid mode disables dropout and matches solo forward vs prime+step per row.
    let valid = train_model.valid();
    let batch_a = SliceBatch::from_songs_with_tiers(&[(&a, Some(0))], cfg.max_events_per_slice, &plain);
    let inputs_a = batch_a.narrow_slices(0, batch_a.seq_len - 1);
    let (h_fwd, _) = valid.forward_temporal(
        &inputs_a,
        valid.layers.zero_caches(1, &plain),
        &mut ClassCursors::new(batch_a.seq_len),
    );

    let mut cursors = ClassCursors::stream();
    let (h0, mut caches) = valid.prime(1, valid.layers.zero_caches(1, &plain), &mut cursors);
    let mut step_vecs = to_f32_vec(h0.unwrap());
    for t in 0..(batch_a.seq_len - 1) {
        let single = batch_a.narrow_slices(t, 1);
        let (ht, next_c) = valid.step(&single, caches, &mut cursors);
        caches = next_c;
        step_vecs.extend(to_f32_vec(ht));
    }
    let diff = max_abs_diff(&to_f32_vec(h_fwd), &step_vecs);
    assert!(diff < 1e-4, "style+quat forward vs step diff {diff} too large");

    // Batch independence across different style tiers.
    let inputs_ab = batch.narrow_slices(0, batch.seq_len - 1);
    let (h_ab, _) = valid.forward_temporal(
        &inputs_ab,
        valid.layers.zero_caches(2, &plain),
        &mut ClassCursors::new(batch.seq_len),
    );
    let batch_b = SliceBatch::from_songs_with_tiers(&[(&b, Some(2))], cfg.max_events_per_slice, &plain);
    let inputs_b = batch_b.narrow_slices(0, batch_b.seq_len - 1);
    let (h_b_alone, _) = valid.forward_temporal(
        &inputs_b,
        valid.layers.zero_caches(1, &plain),
        &mut ClassCursors::new(batch_b.seq_len),
    );
    let steps_b = b.len() + 1;
    let h_b_batch = h_ab.narrow(0, 1, 1).narrow(1, 0, steps_b);
    assert!(max_abs_diff(&to_f32_vec(h_b_batch), &to_f32_vec(h_b_alone)) < 1e-4);
}
