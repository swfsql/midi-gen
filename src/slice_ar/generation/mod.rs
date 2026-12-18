//! Autoregressive song generation, teacher-forced diagnostic renders, and MIDI file export.
//!
//! All generation runs on `model.valid()` on a plain device so no autodiff graph steps accumulate.
//!
//! A free run first fixes the [`Roster`]. A seeded run pins the roster of the seed song. A
//! seedless run decodes it from the start latents. Every slice decode then masks the voice head to
//! the active voices, so a free run cannot add an instrument after the roster step.

use crate::cli::AppArgs;
use crate::slice_ar::model::batch::{BatchRow, ROSTER_END_CLASS, SliceBatch, style_tier_index};
use crate::slice_ar::model::{SliceAr, SliceArConfig, roster_tensors};
use crate::song::instruments::NUM_DRUM_KEYS;
use crate::song::slice::{
    EVENT_KIND_BINS, Event, EventKind, MAX_VOICES, PITCH_BINS, Roster, SLICE_CONTEXT_DIM, Slice,
    SliceConfig, SliceContextTracker, SliceSong, canonical_after, to_smf,
};
use burn::prelude::*;
use burn::tensor::{DType, TensorData};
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

/// Set the logit of every class with `ok[i] == false` to negative infinity.
fn masked(mut logits: Vec<f32>, ok: &[bool]) -> Vec<f32> {
    assert_eq!(logits.len(), ok.len(), "mask width must match the logit width");
    for (v, &keep) in logits.iter_mut().zip(ok) {
        if !keep {
            *v = f32::NEG_INFINITY;
        }
    }
    logits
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

/// A [`Roster`] with its voice keys, computed once for each decode.
pub struct RosterKeys {
    /// The roster of the song.
    pub roster: Roster,
    /// The voice keys of the roster, `[1, MAX_VOICES, d_inner]`.
    keys_1vd: Tensor<3>,
    /// `true` on each active voice, `[1, MAX_VOICES]`.
    active_1v: Tensor<2, Bool>,
}

impl RosterKeys {
    /// Compute the voice keys of `roster` with the event embeddings of `model`.
    pub fn new(model: &SliceAr, roster: &Roster, device: &Device) -> Self {
        let (instr_1v, group_1v, active_1v) = roster_tensors(roster, device);
        Self {
            roster: *roster,
            keys_1vd: model.event_embed.roster_keys(instr_1v, group_1v),
            active_1v,
        }
    }
}

/// Decode a [`Roster`] autoregressively from the temporal context `h_1d` before the roster step.
///
/// Position `j` picks the instrument of voice `j` or `End`. Position `0` cannot pick `End`, so
/// the roster declares at least one voice. The decode stops at `End` or after [`MAX_VOICES`]
/// voices.
pub fn decode_roster<R: Rng + ?Sized>(
    model: &SliceAr,
    h_1d: &Tensor<2>,
    style_tier: Option<u8>,
    mode: DecodeMode,
    rng: &mut R,
) -> Roster {
    assert!(!h_1d.is_autodiff(), "generation must run on model.valid()");
    let device = h_1d.device();
    let style_t = Tensor::<1, Int>::from_data(
        TensorData::new(vec![style_tier_index(style_tier)], [1]),
        &device.clone().inner(),
    );
    let mut programs: Vec<u8> = Vec::new();
    let mut prefix: Option<Tensor<3>> = None;
    while programs.len() < MAX_VOICES {
        let u_1jd = model.roster_decoder_hidden(h_1d, prefix.clone(), Some(&style_t));
        let len = u_1jd.dims()[1];
        let d = u_1jd.dims()[2];
        let u_1d = u_1jd.narrow(1, len - 1, 1).reshape([1, d]);
        let mut logits = read_logits_1d(model.heads.roster_logits_2d(&u_1d));
        // A roster declares at least one voice.
        if programs.is_empty() {
            logits[ROSTER_END_CLASS] = f32::NEG_INFINITY;
        }
        let class = pick_from_logits(&logits, mode, rng);
        if class == ROSTER_END_CLASS {
            break;
        }
        programs.push(class as u8);
        if programs.len() < MAX_VOICES {
            let keys = RosterKeys::new(model, &Roster::from_programs(&programs), &device);
            prefix = Some(keys.keys_1vd.narrow(1, 0, programs.len()));
        }
    }
    Roster::from_programs(&programs)
}

/// Decode one complete [`Slice`] autoregressively from temporal context `h_1d` (`[1, d_model]`).
///
/// Advances `tracker` by the drawn `delta`, takes the causal context snapshot for decoder
/// conditioning, emits events, applies them to `tracker`, and returns `(slice, context_snapshot)`.
/// When `forced_delta` is `Some(d)`, `delta` is fixed to `d`: `0` for slice 0, or the real delta
/// in a teacher-forced render, which matches the decoder conditioning of training.
///
/// Every head is masked with [`canonical_after`], so the slice keeps canonical order and holds
/// no duplicate drum key or melodic `(voice, pitch)`. The voice head is also masked to the active
/// voices of `roster`.
#[allow(clippy::too_many_arguments)]
pub fn decode_one_slice<R: Rng + ?Sized>(
    model: &SliceAr,
    h_1d: &Tensor<2>,
    forced_delta: Option<u8>,
    tracker: &mut SliceContextTracker,
    roster: &RosterKeys,
    style_tier: Option<u8>,
    mode: DecodeMode,
    rng: &mut R,
) -> (Slice, [f32; SLICE_CONTEXT_DIM]) {
    assert!(!h_1d.is_autodiff(), "generation must run on model.valid()");
    let device = h_1d.device();

    let delta = match forced_delta {
        Some(d) => d,
        None => {
            let delta_logits = read_logits_1d(model.delta_logits_step(h_1d));
            pick_from_logits(&delta_logits, mode, rng) as u8
        }
    };

    tracker.advance(delta as u64);
    let ctx_snap = tracker.snapshot();

    let mut events: Vec<Event> = Vec::new();
    let mut prev_embs: Option<Tensor<3>> = None;

    for _slot in 0..model.max_events_per_slice {
        let prev = events.last().copied();
        let allowed = |ev: Event| canonical_after(prev, ev);
        let melodic = |voice: usize, pitch: usize| Event::Melodic {
            voice: voice as u8,
            pitch: pitch as u8,
            duration: 0,
        };
        let pitch_ok =
            |v: usize| -> Vec<bool> { (0..PITCH_BINS).map(|p| allowed(melodic(v, p))).collect() };
        let voice_ok: Vec<bool> = (0..MAX_VOICES)
            .map(|v| {
                roster.roster.is_active(v as u8) && pitch_ok(v).into_iter().any(|ok| ok)
            })
            .collect();
        let drum_ok: Vec<bool> = (0..NUM_DRUM_KEYS)
            .map(|k| allowed(Event::Drum { key: k as u8 }))
            .collect();
        let kind_ok: Vec<bool> = (0..EVENT_KIND_BINS)
            .map(|k| match EventKind::from_index(k) {
                Some(EventKind::Melodic) => voice_ok.iter().any(|&ok| ok),
                Some(EventKind::Drum) => drum_ok.iter().any(|&ok| ok),
                Some(EventKind::Tempo) => allowed(Event::Tempo { bin: 0 }),
                Some(EventKind::DrumKit) => allowed(Event::DrumKit { kit: 0 }),
                Some(EventKind::End) | None => true,
            })
            .collect();

        let u_1d = model.decode_slot_hidden(
            h_1d,
            &[delta],
            &[ctx_snap],
            prev_embs.as_ref(),
            style_tier,
        );
        let kind_logits = masked(read_logits_1d(model.heads.kind_logits_2d(&u_1d)), &kind_ok);
        let kind_idx = pick_from_logits(&kind_logits, mode, rng);
        let kind = EventKind::from_index(kind_idx).unwrap_or(EventKind::End);

        let ev = match kind {
            EventKind::End => break,
            EventKind::Melodic => {
                let voice_logits = masked(
                    read_logits_1d(model.heads.voice_logits_2d(
                        &u_1d,
                        &roster.keys_1vd,
                        &roster.active_1v,
                    )),
                    &voice_ok,
                );
                let voice = pick_from_logits(&voice_logits, mode, rng) as u8;
                let (pitch_t, u_p) = model.heads.pitch_logits_2d(
                    &u_1d,
                    &[voice],
                    &roster.roster,
                    &model.event_embed,
                );
                let pitch_logits = masked(read_logits_1d(pitch_t), &pitch_ok(voice as usize));
                let pitch = pick_from_logits(&pitch_logits, mode, rng) as u8;
                let dur_logits = read_logits_1d(
                    model
                        .heads
                        .dur_logits_2d(&u_p, &[pitch], &model.event_embed),
                );
                let dur = pick_from_logits(&dur_logits, mode, rng) as u8;
                Event::Melodic {
                    voice,
                    pitch,
                    duration: dur,
                }
            }
            EventKind::Drum => {
                let drum_logits =
                    masked(read_logits_1d(model.heads.drum_logits_2d(&u_1d)), &drum_ok);
                let key = pick_from_logits(&drum_logits, mode, rng) as u8;
                Event::Drum { key }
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
        let emb_11d = model
            .event_embed
            .embed_events_batch(&[ev], &roster.roster, &device);
        prev_embs = Some(match prev_embs {
            Some(prev) => Tensor::cat(vec![prev, emb_11d], 1),
            None => emb_11d,
        });
    }

    tracker.apply_events(&events);
    (Slice { delta, events }, ctx_snap)
}

/// Generate one song: prime the start latents, fix the roster, optionally teacher-force a seed
/// prefix, and free-run for `max_generated_slices` slices.
///
/// With `roster = Some(r)` the roster step pins `r`. With `None` the model decodes the roster
/// from the start latents under `mode`. A seed needs a pinned roster, because its melodic events
/// name the voices of that roster.
#[allow(clippy::too_many_arguments)]
pub fn rollout_song<R: Rng + ?Sized>(
    model: &SliceAr,
    device: &Device,
    roster: Option<&Roster>,
    seed: Option<&[Slice]>,
    style_tier: Option<u8>,
    max_generated_slices: usize,
    mode: DecodeMode,
    rng: &mut R,
) -> SliceSong {
    assert!(!device.is_autodiff(), "generation must run on a plain device");
    assert!(
        seed.is_none() || roster.is_some(),
        "a seeded rollout needs the roster of the seed song"
    );
    let caches = model.layers.zero_caches(1, device);
    let mut cursors = ClassCursors::stream();
    let (h_init, caches) = model.prime(1, caches, &mut cursors);

    let roster = match roster {
        Some(r) => *r,
        None => {
            let h_1d = h_init
                .as_ref()
                .expect("a seedless rollout needs start latents to decode the roster");
            decode_roster(model, h_1d, style_tier, mode, rng)
        }
    };
    let keys = RosterKeys::new(model, &roster, device);

    // The roster step supplies the context that predicts slice 0.
    let roster_row = BatchRow {
        roster: &roster,
        slices: &[],
        context: &[],
        style_tier,
    };
    let roster_batch = SliceBatch::from_rows(&[roster_row], true, model.max_events_per_slice, device);
    let (h_first, mut caches) = model.step(&roster_batch, caches, &mut cursors);
    let mut h_1d = h_first;

    let mut tracker = SliceContextTracker::new();
    let mut out_slices: Vec<Slice> = Vec::new();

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
            let forced_delta = (idx == 0).then_some(0);
            decode_one_slice(
                model,
                &h_1d,
                forced_delta,
                &mut tracker,
                &keys,
                style_tier,
                mode,
                rng,
            )
        };

        if idx + 1 < total_slices {
            let row = BatchRow {
                roster: &roster,
                slices: std::slice::from_ref(&slice),
                context: std::slice::from_ref(&ctx_snap),
                style_tier,
            };
            let batch = SliceBatch::from_rows(&[row], false, model.max_events_per_slice, device);
            let (next_h, next_caches) = model.step(&batch, caches, &mut cursors);
            h_1d = next_h;
            caches = next_caches;
        }
        out_slices.push(slice);
    }

    SliceSong {
        song_id: 0,
        roster,
        slices: out_slices,
    }
}

/// Teacher-forced diagnostic render over a real song prefix.
///
/// Runs one chunked temporal forward pass over the roster step and `song[0..limit]`, and decodes
/// each slice from its teacher-forced temporal context `h_m`. The render keeps the real roster.
/// Each slice uses the real delta, as in training, so the render keeps the real timing and shows
/// only the event predictions.
pub fn render_teacher_forced_song<R: Rng + ?Sized>(
    model: &SliceAr,
    device: &Device,
    song: &SliceSong,
    style_tier: Option<u8>,
    max_slices: usize,
    mode: DecodeMode,
    rng: &mut R,
) -> SliceSong {
    assert!(!device.is_autodiff(), "generation must run on a plain device");
    let limit = song.len().min(max_slices);
    let truncated = SliceSong {
        song_id: song.song_id,
        roster: song.roster,
        slices: song.slices[..limit].to_vec(),
    };
    if limit < 2 {
        return truncated;
    }

    // Steps 0..limit: the roster step and slices 0..limit - 1.
    let batch = SliceBatch::from_songs_with_tiers(
        &[(&truncated, style_tier)],
        model.max_events_per_slice,
        device,
    );
    let inputs = batch.narrow_slices(0, limit);
    let caches = model.layers.zero_caches(1, device);
    let mut cursors = ClassCursors::new(limit + 1);
    let (h_bmd, _) = model.forward_temporal(&inputs, caches, &mut cursors);
    let d_model = h_bmd.dims()[2];
    // With start latents, h[0] predicts the roster step and h[t + 1] predicts slice t.
    let primed = h_bmd.dims()[1] - limit;
    let keys = RosterKeys::new(model, &truncated.roster, device);

    let mut tf_tracker = SliceContextTracker::new();
    let mut out_slices: Vec<Slice> = Vec::with_capacity(limit);
    for (t, real) in truncated.slices.iter().enumerate() {
        let h_1d = h_bmd.clone().narrow(1, t + primed, 1).reshape([1, d_model]);
        let mut probe = tf_tracker.clone();
        let (pred_slice, _) = decode_one_slice(
            model,
            &h_1d,
            Some(real.delta),
            &mut probe,
            &keys,
            style_tier,
            mode,
            rng,
        );
        out_slices.push(pred_slice);

        tf_tracker.advance(real.delta as u64);
        tf_tracker.apply_events(&real.events);
    }

    SliceSong {
        song_id: 0,
        roster: truncated.roster,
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
    let default_tier = valid.style_embed.as_ref().map(|_| 0u8);

    for i in 0..items {
        let song = rollout_song(
            &valid,
            &device,
            None,
            None,
            default_tier,
            max_slices,
            sampled_mode,
            &mut rng,
        );
        let path = out_dir.join(format!("song-{i:03}.mid"));
        write_song_mid(&song, &slice_config, &path)?;
        info!(
            "Wrote inference song {path:?} ({} slices, {} notes).",
            song.len(),
            song.note_count()
        );
    }

    let greedy = rollout_song(
        &valid,
        &device,
        None,
        None,
        default_tier,
        max_slices,
        DecodeMode::Greedy,
        &mut rng,
    );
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
