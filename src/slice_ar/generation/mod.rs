//! Autoregressive song generation, teacher-forced diagnostic renders, and MIDI file export.
//!
//! All generation runs on `model.valid()` on a plain device so no autodiff graph steps accumulate.

use crate::cli::AppArgs;
use crate::slice_ar::model::batch::SliceBatch;
use crate::slice_ar::model::{SliceAr, SliceArConfig};
use crate::song::slice::{
    Event, EventKind, SLICE_CONTEXT_DIM, Slice, SliceConfig, SliceContextTracker, SliceSong, to_smf,
};
use burn::prelude::*;
use burn::tensor::DType;
use burn_mamba::burn_stack::utils::ClassCursors;
use log::info;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::path::Path;

/// Sampling rule for decoding categorical logits into discrete slice events.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DecodeMode {
    /// Deterministic argmax over each output head.
    Greedy,
    /// Temperature-scaled nucleus (top-p) sampling.
    Sampled {
        /// Softmax temperature (`> 0.0`).
        temperature: f32,
        /// Cumulative probability cutoff in `(0.0, 1.0]`.
        top_p: f32,
    },
}

/// Configuration for standalone song generation (`--inference`).
#[derive(Config, Debug)]
pub struct GenerationConfig {
    /// Model configuration.
    pub model: SliceArConfig,
    /// Beat-relative slice configuration.
    pub slice: SliceConfig,
    /// Maximum number of slices to generate after any seed prefix.
    #[config(default = 512)]
    pub max_slices: usize,
    /// Number of songs to generate.
    #[config(default = 4)]
    pub items: usize,
    /// Sampling temperature for stochastic renders.
    #[config(default = 1.0)]
    pub temperature: f32,
    /// Nucleus (top-p) probability cutoff for stochastic renders.
    #[config(default = 0.95)]
    pub top_p: f32,
    /// Random seed for sampling.
    #[config(default = 0)]
    pub seed: u64,
}

fn read_logits_1d(logits_1c: Tensor<2>) -> Vec<f32> {
    assert!(!logits_1c.is_autodiff(), "generation must run on model.valid()");
    let [b, _c] = logits_1c.dims();
    assert_eq!(1, b);
    logits_1c
        .cast(DType::F32)
        .into_data()
        .iter::<f32>()
        .collect()
}

/// Pick one class index from raw logits under `mode`.
pub fn pick_from_logits<R: Rng + ?Sized>(logits: &[f32], mode: DecodeMode, rng: &mut R) -> usize {
    assert!(!logits.is_empty(), "logits slice must not be empty");
    match mode {
        DecodeMode::Greedy => {
            let mut best = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best = i;
                    best_v = v;
                }
            }
            best
        }
        DecodeMode::Sampled { temperature, top_p } => {
            let temp = temperature.max(1e-4) as f64;
            let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut probs: Vec<(usize, f64)> = logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (i, ((v as f64 - max_v) / temp).exp()))
                .collect();
            let sum: f64 = probs.iter().map(|&(_, p)| p).sum();
            if sum <= 0.0 || !sum.is_finite() {
                return 0;
            }
            for (_, p) in probs.iter_mut() {
                *p /= sum;
            }
            let cutoff = (top_p as f64).clamp(1e-6, 1.0);
            if cutoff < 1.0 {
                probs.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut acc = 0.0f64;
                let mut keep = 0usize;
                for &(_, p) in &probs {
                    acc += p;
                    keep += 1;
                    if acc >= cutoff {
                        break;
                    }
                }
                probs.truncate(keep.max(1));
                let kept_sum: f64 = probs.iter().map(|&(_, p)| p).sum();
                for (_, p) in probs.iter_mut() {
                    *p /= kept_sum;
                }
            }
            let draw: f64 = rng.random();
            let mut acc = 0.0f64;
            for &(idx, p) in &probs {
                acc += p;
                if draw < acc {
                    return idx;
                }
            }
            probs.last().map(|&(idx, _)| idx).unwrap_or(0)
        }
    }
}

/// Decode one complete [`Slice`] autoregressively from temporal context `h_1d` (`[1, d_model]`).
///
/// Advances `tracker` by the drawn `delta`, takes the causal context snapshot for decoder
/// conditioning, emits events, applies them to `tracker`, and returns `(slice, context_snapshot)`.
/// When `force_zero_delta` is `true` (slice 0), `delta` is fixed to `0`.
pub fn decode_one_slice<R: Rng + ?Sized>(
    model: &SliceAr,
    h_1d: &Tensor<2>,
    force_zero_delta: bool,
    tracker: &mut SliceContextTracker,
    mode: DecodeMode,
    rng: &mut R,
) -> (Slice, [f32; SLICE_CONTEXT_DIM]) {
    assert!(!h_1d.is_autodiff(), "generation must run on model.valid()");
    let device = h_1d.device();

    let delta = if force_zero_delta {
        0u8
    } else {
        let delta_logits = read_logits_1d(model.delta_logits_step(h_1d));
        pick_from_logits(&delta_logits, mode, rng) as u8
    };

    tracker.advance(delta as u64);
    let ctx_snap = tracker.snapshot();

    let mut events: Vec<Event> = Vec::new();
    let mut prev_embs: Option<Tensor<3>> = None;

    for _slot in 0..model.max_events_per_slice {
        let u_1d = model.decode_slot_hidden(h_1d, &[delta], &[ctx_snap], prev_embs.as_ref());
        let kind_logits = read_logits_1d(model.heads.kind_logits_2d(&u_1d));
        let kind_idx = pick_from_logits(&kind_logits, mode, rng);
        let kind = EventKind::from_index(kind_idx).unwrap_or(EventKind::End);

        let ev = match kind {
            EventKind::End => break,
            EventKind::Melodic => {
                let instr_logits = read_logits_1d(model.heads.instr_logits_2d(&u_1d));
                let instr = pick_from_logits(&instr_logits, mode, rng) as u8;
                let (pitch_t, u_p) =
                    model
                        .heads
                        .pitch_logits_2d(&u_1d, &[instr], &model.event_embed);
                let pitch_logits = read_logits_1d(pitch_t);
                let pitch = pick_from_logits(&pitch_logits, mode, rng) as u8;
                let dur_logits = read_logits_1d(
                    model
                        .heads
                        .dur_logits_2d(&u_p, &[pitch], &model.event_embed),
                );
                let dur = pick_from_logits(&dur_logits, mode, rng) as u8;
                Event::Melodic {
                    instrument: instr,
                    pitch,
                    duration: dur,
                }
            }
            EventKind::Drum => {
                let drum_logits = read_logits_1d(model.heads.drum_logits_2d(&u_1d));
                let key = pick_from_logits(&drum_logits, mode, rng) as u8;
                let dur_logits = read_logits_1d(
                    model
                        .heads
                        .drum_dur_logits_2d(&u_1d, &[key], &model.event_embed),
                );
                let dur = pick_from_logits(&dur_logits, mode, rng) as u8;
                Event::Drum { key, duration: dur }
            }
            EventKind::Tempo => {
                let tempo_logits = read_logits_1d(model.heads.tempo_logits_2d(&u_1d));
                let bin = pick_from_logits(&tempo_logits, mode, rng) as u8;
                Event::Tempo { bin }
            }
            EventKind::DrumKit => {
                let kit_logits = read_logits_1d(model.heads.kit_logits_2d(&u_1d));
                let kit = pick_from_logits(&kit_logits, mode, rng) as u8;
                Event::DrumKit { kit }
            }
        };

        events.push(ev);
        let emb_11d = model.event_embed.embed_events_batch(&[ev], &device);
        prev_embs = Some(match prev_embs {
            Some(prev) => Tensor::cat(vec![prev, emb_11d], 1),
            None => emb_11d,
        });
    }

    tracker.apply_events(&events);
    (Slice { delta, events }, ctx_snap)
}

/// Generate one song by priming start latents, optionally teacher-forcing a seed prefix, and
/// free-running for `max_generated_slices` slices.
pub fn rollout_song<R: Rng + ?Sized>(
    model: &SliceAr,
    device: &Device,
    seed: Option<&[Slice]>,
    max_generated_slices: usize,
    mode: DecodeMode,
    rng: &mut R,
) -> SliceSong {
    assert!(!device.is_autodiff(), "generation must run on a plain device");
    let caches = model.layers.zero_caches(1, device);
    let mut cursors = ClassCursors::stream();
    let (h_init, mut caches) = model.prime(1, caches, &mut cursors);

    let mut tracker = SliceContextTracker::new();
    let mut out_slices: Vec<Slice> = Vec::new();
    let mut h_opt = h_init;

    let seed_slices = seed.unwrap_or(&[]);
    let total_slices = seed_slices.len() + max_generated_slices;

    for idx in 0..total_slices {
        let (slice, ctx_snap) = if idx < seed_slices.len() {
            let s = seed_slices[idx].clone();
            tracker.advance(s.delta as u64);
            let snap = tracker.snapshot();
            tracker.apply_events(&s.events);
            (s, snap)
        } else {
            let h_1d = h_opt
                .as_ref()
                .expect("start latents or a non-empty seed must supply the first context");
            decode_one_slice(model, h_1d, idx == 0, &mut tracker, mode, rng)
        };

        let single_slice = std::slice::from_ref(&slice);
        let single_ctx: &[[f32; SLICE_CONTEXT_DIM]] = std::slice::from_ref(&ctx_snap);
        let batch = SliceBatch::from_windows(
            &[single_slice],
            &[single_ctx],
            model.max_events_per_slice,
            device,
        );
        out_slices.push(slice);

        if idx + 1 < total_slices {
            let (next_h, next_caches) = model.step(&batch, caches, &mut cursors);
            h_opt = Some(next_h);
            caches = next_caches;
        }
    }

    SliceSong {
        song_id: 0,
        slices: out_slices,
    }
}

/// Teacher-forced diagnostic render over a real song prefix.
///
/// Runs one chunked temporal forward pass over `song[0..limit]` and decodes each slice from its
/// teacher-forced temporal context `h_m`.
pub fn render_teacher_forced_song<R: Rng + ?Sized>(
    model: &SliceAr,
    device: &Device,
    song: &SliceSong,
    max_slices: usize,
    mode: DecodeMode,
    rng: &mut R,
) -> SliceSong {
    assert!(!device.is_autodiff(), "generation must run on a plain device");
    let limit = song.len().min(max_slices);
    if limit < 2 {
        return SliceSong {
            song_id: song.song_id,
            slices: song.slices[..limit].to_vec(),
        };
    }

    let truncated = SliceSong {
        song_id: song.song_id,
        slices: song.slices[..limit].to_vec(),
    };
    let batch = SliceBatch::from_songs(&[&truncated], model.max_events_per_slice, device);
    let inputs = batch.narrow_slices(0, limit - 1);
    let caches = model.layers.zero_caches(1, device);
    let mut cursors = ClassCursors::new(limit);
    let (h_bmd, _) = model.forward_temporal(&inputs, caches, &mut cursors);
    let d_model = h_bmd.dims()[2];
    let n_pred = h_bmd.dims()[1];
    let start_offset = limit - n_pred;

    let mut tf_tracker = SliceContextTracker::new();
    let mut out_slices: Vec<Slice> = Vec::with_capacity(limit);
    for t in 0..start_offset {
        let real = &truncated.slices[t];
        tf_tracker.advance(real.delta as u64);
        tf_tracker.apply_events(&real.events);
        out_slices.push(real.clone());
    }
    for j in 0..n_pred {
        let h_1d = h_bmd.clone().narrow(1, j, 1).reshape([1, d_model]);
        let target_idx = start_offset + j;
        let mut probe = tf_tracker.clone();
        let (pred_slice, _) = decode_one_slice(model, &h_1d, target_idx == 0, &mut probe, mode, rng);
        out_slices.push(pred_slice);

        let real = &truncated.slices[target_idx];
        tf_tracker.advance(real.delta as u64);
        tf_tracker.apply_events(&real.events);
    }

    SliceSong {
        song_id: 0,
        slices: out_slices,
    }
}

/// Write a [`SliceSong`] as a `.mid` file to `path`.
pub fn write_song_mid(song: &SliceSong, config: &SliceConfig, path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let smf = to_smf(song, config);
    let mut bytes = Vec::new();
    smf.write(&mut bytes)
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    std::fs::write(path, bytes)
}

/// Standalone `--inference` entry point: load the saved model and render seedless `.mid` songs.
pub async fn generate(
    model_config: SliceArConfig,
    slice_config: SliceConfig,
    device: Device,
    app_args: &AppArgs,
    max_slices: usize,
    items: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
) -> crate::Result<()> {
    let model = app_args
        .load_model(&model_config, &device)
        .expect("saved model record must exist for --inference");
    let valid = model.valid();
    let out_dir = app_args.artifacts_path.join("inference");
    std::fs::create_dir_all(&out_dir)?;

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let sampled_mode = DecodeMode::Sampled { temperature, top_p };

    for i in 0..items {
        let song = rollout_song(&valid, &device, None, max_slices, sampled_mode, &mut rng);
        let path = out_dir.join(format!("song-{i:03}.mid"));
        write_song_mid(&song, &slice_config, &path)?;
        info!(
            "Wrote inference song {path:?} ({} slices, {} notes).",
            song.len(),
            song.note_count()
        );
    }

    let greedy = rollout_song(&valid, &device, None, max_slices, DecodeMode::Greedy, &mut rng);
    let greedy_path = out_dir.join("song-greedy.mid");
    write_song_mid(&greedy, &slice_config, &greedy_path)?;
    info!(
        "Wrote greedy inference song {greedy_path:?} ({} slices, {} notes).",
        greedy.len(),
        greedy.note_count()
    );
    Ok(())
}

#[cfg(test)]
mod tests;
