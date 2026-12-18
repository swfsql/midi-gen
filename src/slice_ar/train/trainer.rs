//! Length-bucketed full-song training loop for [`SliceAr`].
//!
//! One epoch is one full shuffled pass over the corpus. Songs group into megabatches and sort by
//! slice count inside each megabatch to limit right-padding waste. Each megabatch splits into
//! mini-batches of `batch_size`, and the mini-batches shuffle again.
//!
//! A song is a sequence of steps: the roster step, then its slices (see
//! [`crate::slice_ar::model::batch`]). Songs up to [`TrainingConfig::max_window_slices`] steps
//! run in a single full-song forward and backward pass. Longer batches split into consecutive
//! windows with a 1-step overlap and carry Mamba-3 caches through `cache_detach`. Only window 0
//! holds the roster step.

use super::TrainingConfig;
use crate::cli::AppArgs;
use crate::slice_ar::generation::{
    DecodeMode, render_teacher_forced_song, rollout_song, write_song_mid,
};
use crate::slice_ar::model::batch::{BatchRow, SliceBatch};
use crate::slice_ar::model::loss::{HeadMetrics, SliceLossOutput};
use crate::slice_ar::model::{SliceAr, SliceArConfig};
use crate::song::slice::{SLICE_CONTEXT_DIM, SliceSong};
use crate::train_harness::{self, EpochOutcome};
use burn::optim::ModuleOptimizer;
use burn::prelude::*;
use burn::tensor::DType;
use burn::{
    data::dataloader::Progress,
    train::metric::{IterationSpeedMetric, LossInput, LossMetric, Metric, MetricMetadata, Numeric},
};
use burn_mamba::burn_stack::modules::cache_detach;
use burn_mamba::burn_stack::utils::ClassCursors;
use burn_mamba::prelude::*;
use log::info;
use rand::Rng;
use rand::seq::IndexedRandom;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use tensorboard_rs::summary_writer::SummaryWriter;

/// Immutable configuration and devices for the training loop.
struct Env<'a> {
    config: &'a TrainingConfig,
    app_args: &'a AppArgs,
    train_device: Device,
    plain_device: Device,
}

/// Mutable state carried across epochs and checkpoints.
struct TrainerState {
    optim: ModuleOptimizer,
    rng: ChaCha8Rng,
    epoch: usize,
    initial_epoch: usize,
    total_steps: usize,
    checkpoint_timing: tokio::time::Instant,
    flush_timing: tokio::time::Instant,
    train_start: tokio::time::Instant,
    log_writer: SummaryWriter,
    loss_metric: LossMetric,
    iter_speed_metric: IterationSpeedMetric,
    metric_meta: MetricMetadata,
    sample_song: Option<(SliceSong, Option<u8>)>,
    val_songs: Vec<(SliceSong, Option<u8>)>,
    val_contexts: Vec<Vec<[f32; SLICE_CONTEXT_DIM]>>,
    emitted_reference: bool,
    last_train_loss: f32,
    last_train_per_note: f32,
}

/// Plain host-side snapshot of one head's `(nll, acc, count)`.
#[derive(Clone, Copy)]
struct HeadSnapshot {
    nll: f32,
    acc: f32,
    count: f32,
}

/// All scalar metrics for one training step, read in a single [`burn::tensor::Transaction`].
struct StepMetrics {
    loss: f32,
    nll_per_slice: f32,
    nll_per_note: f32,
    slice_count: f32,
    note_count: f32,
    delta: HeadSnapshot,
    kind: HeadSnapshot,
    voice: HeadSnapshot,
    pitch: HeadSnapshot,
    dur: HeadSnapshot,
    drum: HeadSnapshot,
    tempo: HeadSnapshot,
    kit: HeadSnapshot,
    roster: HeadSnapshot,
}

impl StepMetrics {
    fn read(out: &SliceLossOutput) -> Self {
        let mut tx = burn::tensor::Transaction::default()
            .register(out.loss.clone().inner().cast(DType::F32))
            .register(out.nll_per_slice.clone())
            .register(out.nll_per_note.clone())
            .register(out.slice_count.clone())
            .register(out.note_count.clone());

        let heads: [&HeadMetrics; 9] = [
            &out.delta,
            &out.kind,
            &out.voice,
            &out.pitch,
            &out.dur,
            &out.drum,
            &out.tempo,
            &out.kit,
            &out.roster,
        ];
        for h in heads {
            tx = tx
                .register(h.nll.clone())
                .register(h.acc.clone())
                .register(h.count.clone());
        }

        let data = tx.execute();
        let mut it = data.iter();
        let mut next = || -> f32 {
            it.next()
                .expect("transaction returned fewer tensors than registered")
                .iter::<f32>()
                .next()
                .unwrap()
        };

        let loss = next();
        let nll_per_slice = next();
        let nll_per_note = next();
        let slice_count = next();
        let note_count = next();
        let mut read_head = || HeadSnapshot {
            nll: next(),
            acc: next(),
            count: next(),
        };

        Self {
            loss,
            nll_per_slice,
            nll_per_note,
            slice_count,
            note_count,
            delta: read_head(),
            kind: read_head(),
            voice: read_head(),
            pitch: read_head(),
            dur: read_head(),
            drum: read_head(),
            tempo: read_head(),
            kit: read_head(),
            roster: read_head(),
        }
    }

    fn scalar_planes(&self, lr: f64) -> Vec<(&'static str, HashMap<String, f32>)> {
        let named_heads = [
            ("delta", self.delta),
            ("kind", self.kind),
            ("voice", self.voice),
            ("pitch", self.pitch),
            ("dur", self.dur),
            ("drum", self.drum),
            ("tempo", self.tempo),
            ("kit", self.kit),
            ("roster", self.roster),
        ];

        let mut head_nll = HashMap::new();
        let mut head_acc = HashMap::new();
        for (name, h) in named_heads {
            if h.count >= 0.5 {
                head_nll.insert(name.to_string(), h.nll);
                head_acc.insert(name.to_string(), h.acc * 100.0);
            }
        }

        let mut song_nll = HashMap::new();
        if self.slice_count >= 0.5 {
            song_nll.insert("per_slice".to_string(), self.nll_per_slice);
        }
        if self.note_count >= 0.5 {
            song_nll.insert("per_note".to_string(), self.nll_per_note);
        }

        vec![
            (
                "loss/total",
                HashMap::from([("total".to_string(), self.loss)]),
            ),
            ("loss/song", song_nll),
            ("loss/head", head_nll),
            ("acc/head", head_acc),
            ("lr/lr", HashMap::from([("lr".to_string(), lr as f32)])),
        ]
    }
}

/// Accumulated exact validation totals across all validation songs.
struct ValSummary {
    loss_total: f64,
    per_slice: f64,
    per_note: f64,
    slots: f64,
    slices: f64,
    notes: f64,
    heads: [(&'static str, f64, f64, f64); 9],
    tier_per_note: Vec<(u8, f64, f64)>,
}

/// Evaluate `valid_model` across every validation song (full-song multi-window).
fn evaluate_validation(
    valid_model: &SliceAr,
    plain_device: &Device,
    config: &TrainingConfig,
    val_songs: &[(SliceSong, Option<u8>)],
    val_contexts: &[Vec<[f32; SLICE_CONTEXT_DIM]>],
) -> ValSummary {
    let mut total_nll = 0.0f64;
    let mut total_slots = 0.0f64;
    let mut total_slices = 0.0f64;
    let mut total_notes = 0.0f64;

    let head_names: [&'static str; 9] = [
        "delta", "kind", "voice", "pitch", "dur", "drum", "tempo", "kit", "roster",
    ];
    let mut head_nll = [0.0f64; 9];
    let mut head_ok = [0.0f64; 9];
    let mut head_cnt = [0.0f64; 9];
    let mut tier_nll: HashMap<u8, (f64, f64)> = HashMap::new();

    for ((song, tier), ctx) in val_songs.iter().zip(val_contexts.iter()) {
        let max_len = song.len() + 1;
        if max_len < 2 {
            continue;
        }
        let mut caches = valid_model.layers.zero_caches(1, plain_device);
        let mut cursors = ClassCursors::new(max_len);
        let mut song_nll = 0.0f64;
        let mut song_notes = 0.0f64;

        for win_idx in 0.. {
            let start = config.window_start(win_idx);
            if start + 2 > max_len {
                break;
            }
            let end = max_len.min(start + config.max_window_slices);
            let row = BatchRow::window(song, ctx, start, end).with_style_tier(*tier);
            let batch = SliceBatch::from_rows(
                &[row],
                start == 0,
                config.slice.max_events_per_slice,
                plain_device,
            );
            let (out, next_caches) = valid_model.forward_regression(&batch, caches, &mut cursors);
            caches = next_caches;

            let m = StepMetrics::read(&out);
            let win_slots = (m.kind.count + m.roster.count) as f64;
            let win_nll = (m.loss as f64) * win_slots;
            total_nll += win_nll;
            total_slots += win_slots;
            total_slices += m.slice_count as f64;
            total_notes += m.note_count as f64;
            song_nll += win_nll;
            song_notes += m.note_count as f64;

            let snaps = [
                m.delta, m.kind, m.voice, m.pitch, m.dur, m.drum, m.tempo, m.kit, m.roster,
            ];
            for (i, h) in snaps.iter().enumerate() {
                if h.count >= 0.5 {
                    let c = h.count as f64;
                    head_nll[i] += (h.nll as f64) * c;
                    head_ok[i] += (h.acc as f64) * c;
                    head_cnt[i] += c;
                }
            }
        }
        if let Some(t) = *tier {
            let entry = tier_nll.entry(t).or_insert((0.0, 0.0));
            entry.0 += song_nll;
            entry.1 += song_notes;
        }
    }

    let mut heads = [("", 0.0, 0.0, 0.0); 9];
    for i in 0..9 {
        let c = head_cnt[i];
        let denom = c.max(1.0);
        heads[i] = (head_names[i], head_nll[i] / denom, (head_ok[i] / denom) * 100.0, c);
    }

    let mut tier_per_note: Vec<(u8, f64, f64)> = tier_nll
        .into_iter()
        .map(|(t, (nll, notes))| (t, nll / notes.max(1.0), notes))
        .collect();
    tier_per_note.sort_by_key(|&(t, _, _)| t);

    ValSummary {
        loss_total: total_nll / total_slots.max(1.0),
        per_slice: total_nll / total_slices.max(1.0),
        per_note: total_nll / total_notes.max(1.0),
        slots: total_slots,
        slices: total_slices,
        notes: total_notes,
        heads,
        tier_per_note,
    }
}

/// Build an epoch copy of one song with optional pitch transposition and voice permutation.
fn augment_song(
    song: &SliceSong,
    tier: Option<u8>,
    config: &TrainingConfig,
    rng: &mut ChaCha8Rng,
) -> (SliceSong, Option<u8>) {
    let mut out = if config.transpose_semitones > 0 {
        let (lo, hi) = song.safe_transpose_range(config.transpose_semitones);
        let shift = if lo < hi {
            rng.random_range(lo..=hi)
        } else {
            lo
        };
        song.transposed(shift)
    } else {
        song.clone()
    };

    if config.permute_voices {
        let count = out.roster.active_count();
        if count > 1 {
            let mut perm: Vec<u8> = (0..count as u8).collect();
            perm.shuffle(rng);
            out = out.permuted_voices(&perm);
        }
    }

    let eff_tier = match tier {
        Some(_) if config.style_dropout > 0.0 && rng.random::<f64>() < config.style_dropout => None,
        other => other,
    };
    (out, eff_tier)
}

/// One scheduled training mini-batch and its padded window length in steps.
struct EpochBatch {
    indices: Vec<usize>,
    window_len: usize,
}

/// Build uniform-size length-bucketed mini-batches of song indices for one corpus pass.
fn build_epoch_batches_refs(
    songs: &[&SliceSong],
    batch_size: usize,
    max_window_slices: usize,
    eff_len_cap: Option<usize>,
    rng: &mut ChaCha8Rng,
) -> Vec<EpochBatch> {
    let batch_size = batch_size.max(1).min(songs.len().max(1));
    let mut order: Vec<usize> = (0..songs.len()).collect();
    order.shuffle(rng);

    // Effective length in steps: the roster step plus the slices.
    let eff_len = |idx: usize| -> usize {
        let len = songs[idx].len() + 1;
        eff_len_cap.map_or(len, |cap| len.min(cap))
    };

    // Sort within megabatches of `16 * batch_size` songs so paired songs have similar lengths.
    let mega = batch_size * 16;
    let mut batches: Vec<EpochBatch> = Vec::with_capacity(songs.len().div_ceil(batch_size));
    for chunk in order.chunks_mut(mega) {
        chunk.sort_by_key(|&idx| eff_len(idx));
        for group in chunk.chunks(batch_size) {
            let mut batch = group.to_vec();
            // Fill any short trailing batch from this megabatch so cubecl sees a uniform batch size.
            while batch.len() < batch_size {
                if let Some(&extra) = chunk.choose(rng) {
                    batch.push(extra);
                } else {
                    break;
                }
            }
            batches.push(EpochBatch {
                indices: batch,
                window_len: max_window_slices,
            });
        }
    }
    batches.shuffle(rng);
    batches
}

/// Group songs into fixed step-length buckets sized by a constant `batch_slices` budget.
fn build_bucketed_epoch_batches(
    songs: &[&SliceSong],
    length_buckets: &[usize],
    batch_slices: usize,
    eff_len_cap: Option<usize>,
    rng: &mut ChaCha8Rng,
) -> Vec<EpochBatch> {
    let mut buckets = length_buckets.to_vec();
    buckets.sort_unstable();
    buckets.dedup();
    assert!(!buckets.is_empty(), "length_buckets must not be empty");
    assert!(buckets[0] >= 2, "each length bucket must be at least 2");

    let mut by_bucket: Vec<Vec<usize>> = vec![Vec::new(); buckets.len()];
    for (idx, song) in songs.iter().enumerate() {
        let len = song.len() + 1;
        let eff = eff_len_cap.map_or(len, |cap| len.min(cap));
        let b_idx = buckets
            .iter()
            .position(|&b| eff <= b)
            .unwrap_or(buckets.len() - 1);
        by_bucket[b_idx].push(idx);
    }

    let mut batches: Vec<EpochBatch> = Vec::new();
    for (&bucket_len, mut members) in buckets.iter().zip(by_bucket) {
        if members.is_empty() {
            continue;
        }
        members.shuffle(rng);
        let bs = (batch_slices / bucket_len).max(1);
        for group in members.chunks(bs) {
            let mut batch = group.to_vec();
            while batch.len() < bs {
                if let Some(&extra) = members.choose(rng) {
                    batch.push(extra);
                } else {
                    break;
                }
            }
            batches.push(EpochBatch {
                indices: batch,
                window_len: bucket_len,
            });
        }
    }
    batches.shuffle(rng);
    batches
}

impl<'a> Env<'a> {
    fn new(config: &'a TrainingConfig, app_args: &'a AppArgs, train_device: Device) -> Self {
        let plain_device = train_device.clone().inner();
        Self {
            config,
            app_args,
            train_device,
            plain_device,
        }
    }

    fn init_state(
        &self,
        log_dir: &Path,
        rng: ChaCha8Rng,
        sample_song: Option<(SliceSong, Option<u8>)>,
        val_songs: Vec<(SliceSong, Option<u8>)>,
    ) -> TrainerState {
        train_harness::clear_sentinel(self.app_args);
        let optim = self.app_args.load_or_save_optim(&self.config.optimizer);
        let resume = train_harness::resume(self.app_args);
        if resume.total_batch_iterations > 0 {
            info!(
                "Resuming from epoch {} step {}.",
                resume.epoch, resume.total_batch_iterations
            );
        }

        let log_writer = SummaryWriter::new(log_dir);
        let metric_meta = MetricMetadata {
            progress: Progress::new(resume.epoch, self.config.run.num_epochs, None),
            iteration: Some(resume.total_batch_iterations),
            lr: Some(self.config.run.lr.get_lr(resume.total_batch_iterations).into()),
        };
        let val_contexts = val_songs
            .iter()
            .map(|(s, _)| s.causal_context())
            .collect();

        TrainerState {
            optim,
            rng,
            epoch: resume.epoch,
            initial_epoch: resume.epoch,
            total_steps: resume.total_batch_iterations,
            checkpoint_timing: tokio::time::Instant::now(),
            flush_timing: tokio::time::Instant::now(),
            train_start: tokio::time::Instant::now(),
            log_writer,
            loss_metric: LossMetric::new(),
            iter_speed_metric: IterationSpeedMetric::new(),
            metric_meta,
            sample_song,
            val_songs,
            val_contexts,
            emitted_reference: false,
            last_train_loss: f32::NAN,
            last_train_per_note: f32::NAN,
        }
    }

    /// Run one full corpus pass (one epoch) over `base_songs`, applying per-epoch augmentation.
    fn run_epoch(
        &self,
        st: &mut TrainerState,
        mut model: SliceAr,
        base_songs: &[(SliceSong, Option<u8>)],
        base_contexts: &[Vec<[f32; SLICE_CONTEXT_DIM]>],
    ) -> (SliceAr, EpochOutcome) {
        if self
            .config
            .max_steps
            .is_some_and(|cap| st.total_steps >= cap)
        {
            train_harness::write_sentinel(self.app_args);
            return (model, EpochOutcome::Completed);
        }

        st.epoch += 1;
        if st.epoch > self.config.run.num_epochs {
            train_harness::write_sentinel(self.app_args);
            return (model, EpochOutcome::Completed);
        }

        let need_aug = self.config.transpose_semitones > 0 || self.config.permute_voices;
        let aug_storage: Vec<(SliceSong, Option<u8>)>;
        let aug_contexts: Vec<Vec<[f32; SLICE_CONTEXT_DIM]>>;
        let (songs, tiers, contexts): (
            Vec<&SliceSong>,
            Vec<Option<u8>>,
            &[Vec<[f32; SLICE_CONTEXT_DIM]>],
        ) = if need_aug {
            aug_storage = base_songs
                .iter()
                .map(|(s, t)| augment_song(s, *t, self.config, &mut st.rng))
                .collect();
            aug_contexts = aug_storage.iter().map(|(s, _)| s.causal_context()).collect();
            let s_refs = aug_storage.iter().map(|(s, _)| s).collect();
            let t_vals = aug_storage.iter().map(|(_, t)| *t).collect();
            (s_refs, t_vals, &aug_contexts)
        } else {
            let s_refs = base_songs.iter().map(|(s, _)| s).collect();
            let t_vals = base_songs
                .iter()
                .map(|(_, t)| match *t {
                    Some(_)
                        if self.config.style_dropout > 0.0
                            && st.rng.random::<f64>() < self.config.style_dropout =>
                    {
                        None
                    }
                    other => other,
                })
                .collect();
            (s_refs, t_vals, base_contexts)
        };

        let eff_len_cap = self
            .config
            .max_windows_per_song
            .map(|w| w.saturating_mul(self.config.max_window_slices));
        let batches = if !self.config.length_buckets.is_empty() && self.config.batch_slices > 0 {
            build_bucketed_epoch_batches(
                &songs,
                &self.config.length_buckets,
                self.config.batch_slices,
                eff_len_cap,
                &mut st.rng,
            )
        } else {
            build_epoch_batches_refs(
                &songs,
                self.config.run.batch_size,
                self.config.max_window_slices,
                eff_len_cap,
                &mut st.rng,
            )
        };
        let mut first_step_of_epoch = true;

        for eb in batches {
            let (next_model, outcome) = self.train_song_batch(
                st,
                model,
                &songs,
                &tiers,
                contexts,
                &eb.indices,
                eb.window_len,
                &mut first_step_of_epoch,
            );
            model = next_model;
            match outcome {
                EpochOutcome::Continue => {}
                EpochOutcome::Completed => {
                    train_harness::write_sentinel(self.app_args);
                    return (model, EpochOutcome::Completed);
                }
                EpochOutcome::RuntimeCapped => {
                    return (model, EpochOutcome::RuntimeCapped);
                }
            }
        }

        (model, EpochOutcome::Continue)
    }

    /// Train one mini-batch of songs across windows of `window_len` steps.
    #[allow(clippy::too_many_arguments)]
    fn train_song_batch(
        &self,
        st: &mut TrainerState,
        mut model: SliceAr,
        songs: &[&SliceSong],
        tiers: &[Option<u8>],
        contexts: &[Vec<[f32; SLICE_CONTEXT_DIM]>],
        batch_indices: &[usize],
        window_len: usize,
        first_step_of_epoch: &mut bool,
    ) -> (SliceAr, EpochOutcome) {
        let b = batch_indices.len();
        // Length in steps: the roster step plus the slices.
        let max_len = batch_indices
            .iter()
            .map(|&idx| songs[idx].len() + 1)
            .max()
            .unwrap_or(0);
        if max_len < 2 {
            return (model, EpochOutcome::Continue);
        }

        let mut caches: Vec<Mamba3Cache> = model.layers.zero_caches(b, &self.train_device);
        let mut cursors = ClassCursors::new(max_len.max(window_len));

        for win_idx in 0.. {
            if self
                .config
                .max_windows_per_song
                .is_some_and(|cap| win_idx >= cap)
            {
                break;
            }
            let start = TrainingConfig::window_start_for(win_idx, window_len);
            if start + 2 > max_len {
                break;
            }
            let end = max_len.min(start + window_len);

            let rows: Vec<BatchRow<'_>> = batch_indices
                .iter()
                .map(|&idx| {
                    BatchRow::window(songs[idx], &contexts[idx], start, end)
                        .with_style_tier(tiers[idx])
                })
                .collect();

            if self.config.vram_cleanup_every > 0
                && st.total_steps.is_multiple_of(self.config.vram_cleanup_every)
            {
                self.plain_device.memory_cleanup();
            }

            let batch = SliceBatch::from_rows_padded(
                &rows,
                start == 0,
                self.config.slice.max_events_per_slice,
                window_len,
                &self.plain_device,
            );
            let (out, next_caches) = model.forward_regression(&batch, caches, &mut cursors);
            caches = cache_detach(next_caches);

            let loss = out.loss.clone();
            let m = StepMetrics::read(&out);
            assert!(
                m.loss.is_finite(),
                "loss is not finite at epoch {} step {}",
                st.epoch,
                st.total_steps
            );
            st.last_train_loss = m.loss;
            st.last_train_per_note = m.nll_per_note;

            let grads = loss.backward();
            let grads = burn::optim::GradientsParams::from_grads(grads, &model);
            let lr = self.config.run.lr.get_lr(st.total_steps);

            for (chart, series) in m.scalar_planes(lr) {
                if !series.is_empty() {
                    st.log_writer.add_scalars(chart, &series, st.total_steps);
                }
            }

            st.metric_meta.iteration = Some(st.total_steps + 1);
            st.metric_meta.lr = Some(lr.into());
            st.metric_meta.progress.items_processed = st.epoch;
            st.loss_metric
                .update(
                    &LossInput::new(loss.clone().inner().cast(DType::F32)),
                    &st.metric_meta,
                )
                .expect("loss metric update failed");
            st.iter_speed_metric
                .update(&(), &st.metric_meta)
                .expect("speed metric update failed");

            let fmt_acc = |h: HeadSnapshot| {
                if h.count >= 0.5 {
                    h.acc * 100.0
                } else {
                    f32::NAN
                }
            };
            info!(
                "e {}/{}, step {}, b {}, len {}, loss {:0>6.4} (sl {:0>5.2} nt {:0>5.2}), \
                 acc dt {:0>4.1}% k {:0>4.1}% v {:0>4.1}% p {:0>4.1}% d {:0>4.1}% dr {:0>4.1}%, lr {:.2e}.",
                st.epoch,
                self.config.run.num_epochs,
                st.total_steps,
                b,
                end - start,
                train_harness::metric_current(st.loss_metric.value()),
                m.nll_per_slice,
                m.nll_per_note,
                fmt_acc(m.delta),
                fmt_acc(m.kind),
                fmt_acc(m.voice),
                fmt_acc(m.pitch),
                fmt_acc(m.dur),
                fmt_acc(m.drum),
                lr,
            );

            model = st.optim.step(lr, model, grads);
            drop(loss);

            let step_limit_hit = self
                .config
                .max_steps
                .is_some_and(|cap| st.total_steps + 1 >= cap);
            let mut capped = false;
            if step_limit_hit
                || train_harness::checkpoint_due(
                    st.epoch,
                    st.initial_epoch,
                    self.config.run.num_epochs,
                    self.config.run.checkpoint_secs,
                    &st.checkpoint_timing,
                    *first_step_of_epoch,
                )
            {
                let (next_model, is_capped) = self.run_checkpoint(st, model);
                model = next_model;
                capped = is_capped;
            }
            *first_step_of_epoch = false;
            st.total_steps += 1;

            if st.flush_timing.elapsed() > std::time::Duration::from_secs(30) {
                st.flush_timing = tokio::time::Instant::now();
                st.log_writer.flush();
            }

            if step_limit_hit {
                drop(caches);
                return (model, EpochOutcome::Completed);
            }
            if capped {
                drop(caches);
                return (model, EpochOutcome::RuntimeCapped);
            }
        }

        drop(caches);
        (model, EpochOutcome::Continue)
    }

    /// Save checkpoints, run validation, render `.mid` samples, and check runtime cap.
    fn run_checkpoint(&self, st: &mut TrainerState, model: SliceAr) -> (SliceAr, bool) {
        let epoch = st.epoch;
        let step = st.total_steps;
        info!("Start checkpoint at epoch {epoch} step {step}.");

        train_harness::save_checkpoint(
            self.app_args,
            epoch,
            step,
            &model,
            &st.optim,
            self.config.run.checkpoint_history_limit,
        );

        let sample_dir = self.app_args.artifacts_path.join(format!(
            "{}sample-e{epoch}-it{step}",
            self.app_args.prefix()
        ));
        let valid = model.valid();

        // 0. Validation evaluation across full songs.
        if self.config.eval_val_at_checkpoints && !st.val_songs.is_empty() {
            let val = evaluate_validation(
                &valid,
                &self.plain_device,
                self.config,
                &st.val_songs,
                &st.val_contexts,
            );
            st.log_writer.add_scalars(
                "val/loss",
                &HashMap::from([("total".to_string(), val.loss_total as f32)]),
                step,
            );
            st.log_writer.add_scalars(
                "val/song",
                &HashMap::from([
                    ("per_slice".to_string(), val.per_slice as f32),
                    ("per_note".to_string(), val.per_note as f32),
                ]),
                step,
            );
            let mut vh_nll = HashMap::new();
            let mut vh_acc = HashMap::new();
            for &(name, nll, acc, cnt) in &val.heads {
                if cnt >= 0.5 {
                    vh_nll.insert(name.to_string(), nll as f32);
                    vh_acc.insert(name.to_string(), acc as f32);
                }
            }
            st.log_writer.add_scalars("val/head", &vh_nll, step);
            st.log_writer.add_scalars("val/acc", &vh_acc, step);

            let mut tier_map = HashMap::new();
            for &(t, pn, _) in &val.tier_per_note {
                tier_map.insert(format!("tier_{t}_per_note"), pn as f32);
            }
            if !tier_map.is_empty() {
                st.log_writer.add_scalars("val/tier", &tier_map, step);
            }

            let tier0_pn = val
                .tier_per_note
                .iter()
                .find(|&&(t, _, _)| t == 0)
                .map_or(f64::NAN, |&(_, pn, _)| pn);
            info!(
                "Val e {epoch} step {step}: loss {:.4} (sl {:.3} nt {:.3}, t0_nt {:.3}), \
                 head dt {:.3} v {:.3} p {:.3} d {:.3} r {:.3} ({:.0} slots, {:.0} notes).",
                val.loss_total,
                val.per_slice,
                val.per_note,
                tier0_pn,
                val.heads[0].1,
                val.heads[2].1,
                val.heads[3].1,
                val.heads[4].1,
                val.heads[8].1,
                val.slots,
                val.notes,
            );

            // Append one machine-readable JSON line for fast experiment comparison.
            let metrics_path = self
                .app_args
                .artifacts_path
                .join(format!("{}metrics.jsonl", self.app_args.prefix()));
            if let Ok(mut f) = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&metrics_path)
            {
                let heads_json: serde_json::Map<String, serde_json::Value> = val
                    .heads
                    .iter()
                    .filter(|&&(_, _, _, c)| c >= 0.5)
                    .map(|&(name, nll, acc, _)| {
                        (
                            name.to_string(),
                            serde_json::json!({ "nll": nll, "acc": acc }),
                        )
                    })
                    .collect();
                let tiers_json: serde_json::Map<String, serde_json::Value> = val
                    .tier_per_note
                    .iter()
                    .map(|&(t, pn, _)| (format!("tier_{t}"), serde_json::json!(pn)))
                    .collect();
                let rec = serde_json::json!({
                    "epoch": epoch,
                    "step": step,
                    "elapsed_secs": st.train_start.elapsed().as_secs_f64(),
                    "train_loss": st.last_train_loss,
                    "train_per_note": st.last_train_per_note,
                    "val_loss": val.loss_total,
                    "val_per_slice": val.per_slice,
                    "val_per_note": val.per_note,
                    "val_slots": val.slots,
                    "val_slices": val.slices,
                    "val_notes": val.notes,
                    "val_heads": heads_json,
                    "val_tiers_per_note": tiers_json,
                });
                let _ = writeln!(f, "{rec}");
            }
        }

        let sampled_mode = DecodeMode::Sampled {
            temperature: self.config.sample_temperature,
            top_p: self.config.sample_top_p,
        };
        let seedless_tier = valid.style_embed.as_ref().map(|_| 0u8);

        // 1. Seedless free run (sampled, Tier 0 when style conditioning is active).
        let seedless_s = rollout_song(
            &valid,
            &self.plain_device,
            None,
            None,
            seedless_tier,
            self.config.sample_max_slices,
            sampled_mode,
            &mut st.rng,
        );
        write_song_mid(
            &seedless_s,
            &self.config.slice,
            &sample_dir.join("seedless-sampled.mid"),
        )
        .expect("failed to write seedless sampled render");

        // When style conditioning is active, also render an unconditioned seedless track.
        if valid.style_embed.is_some() {
            let seedless_u = rollout_song(
                &valid,
                &self.plain_device,
                None,
                None,
                None,
                self.config.sample_max_slices,
                sampled_mode,
                &mut st.rng,
            );
            write_song_mid(
                &seedless_u,
                &self.config.slice,
                &sample_dir.join("seedless-uncond.mid"),
            )
            .expect("failed to write unconditioned seedless render");
        }

        // Optional longer seedless rollout for multi-minute listening checks.
        if self.config.sample_long_slices > 0 {
            let seedless_long = rollout_song(
                &valid,
                &self.plain_device,
                None,
                None,
                seedless_tier,
                self.config.sample_long_slices,
                sampled_mode,
                &mut st.rng,
            );
            write_song_mid(
                &seedless_long,
                &self.config.slice,
                &sample_dir.join("seedless-long.mid"),
            )
            .expect("failed to write long seedless render");
        }

        // 2. Seeded continuations and teacher-forced render on the fixed sample song.
        if let Some((seed_song, seed_tier)) = &st.sample_song {
            let seed_len = self.config.sample_seed_slices.min(seed_song.len());
            let seed_prefix = &seed_song.slices[..seed_len];

            let seeded_s = rollout_song(
                &valid,
                &self.plain_device,
                Some(&seed_song.roster),
                Some(seed_prefix),
                *seed_tier,
                self.config.sample_max_slices,
                sampled_mode,
                &mut st.rng,
            );
            write_song_mid(
                &seeded_s,
                &self.config.slice,
                &sample_dir.join("seeded-sampled.mid"),
            )
            .expect("failed to write seeded sampled render");

            let seeded_g = rollout_song(
                &valid,
                &self.plain_device,
                Some(&seed_song.roster),
                Some(seed_prefix),
                *seed_tier,
                self.config.sample_max_slices,
                DecodeMode::Greedy,
                &mut st.rng,
            );
            write_song_mid(
                &seeded_g,
                &self.config.slice,
                &sample_dir.join("seeded-greedy.mid"),
            )
            .expect("failed to write seeded greedy render");

            let tf_limit = seed_len + self.config.sample_max_slices;
            if self.config.sample_teacher_forced {
                let tf_s = render_teacher_forced_song(
                    &valid,
                    &self.plain_device,
                    seed_song,
                    *seed_tier,
                    tf_limit,
                    sampled_mode,
                    &mut st.rng,
                );
                write_song_mid(
                    &tf_s,
                    &self.config.slice,
                    &sample_dir.join("teacher-forced-sampled.mid"),
                )
                .expect("failed to write teacher-forced sampled render");

                // The greedy render shows the model choices without sampling noise.
                let tf_g = render_teacher_forced_song(
                    &valid,
                    &self.plain_device,
                    seed_song,
                    *seed_tier,
                    tf_limit,
                    DecodeMode::Greedy,
                    &mut st.rng,
                );
                write_song_mid(
                    &tf_g,
                    &self.config.slice,
                    &sample_dir.join("teacher-forced-greedy.mid"),
                )
                .expect("failed to write teacher-forced greedy render");
            }

            if !st.emitted_reference {
                let gt = SliceSong {
                    song_id: seed_song.song_id,
                    roster: seed_song.roster,
                    slices: seed_song.slices[..seed_song.len().min(tf_limit)].to_vec(),
                };
                write_song_mid(
                    &gt,
                    &self.config.slice,
                    &self.app_args.artifacts_path.join("ground-truth.mid"),
                )
                .expect("failed to write ground-truth reference");
                st.emitted_reference = true;
            }
        }

        drop(valid);
        self.plain_device.memory_cleanup();

        info!("Saved checkpoint and renders into {sample_dir:?}.");
        st.checkpoint_timing = tokio::time::Instant::now();
        st.log_writer.flush();

        if train_harness::runtime_capped(&st.train_start, self.config.run.max_runtime_secs) {
            info!(
                "Reached max_runtime_secs at epoch {epoch} step {step}. Stop for restart."
            );
            return (model, true);
        }
        (model, false)
    }
}

/// Run the blocking training loop until `num_epochs` complete, `max_steps` hits, or runtime caps.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_training(
    config: &TrainingConfig,
    model_config: &SliceArConfig,
    train_device: Device,
    app_args: &AppArgs,
    log_dir: &Path,
    rng: ChaCha8Rng,
    train_songs: Vec<(SliceSong, Option<u8>)>,
    val_songs: Vec<(SliceSong, Option<u8>)>,
    sample_song: Option<(SliceSong, Option<u8>)>,
) {
    let env = Env::new(config, app_args, train_device);
    let mut model: SliceAr = app_args.load_or_save_model(model_config, &env.train_device);
    info!("Model parameter count: {}.", model.num_params());

    let base_contexts: Vec<Vec<[f32; SLICE_CONTEXT_DIM]>> =
        train_songs.iter().map(|(s, _)| s.causal_context()).collect();
    let mut st = env.init_state(log_dir, rng, sample_song, val_songs);

    info!("Start training loop.");
    loop {
        let (next_model, outcome) =
            env.run_epoch(&mut st, model, &train_songs, &base_contexts);
        model = next_model;
        match outcome {
            EpochOutcome::Continue => {}
            EpochOutcome::Completed | EpochOutcome::RuntimeCapped => break,
        }
    }
    st.log_writer.flush();
    info!("Training loop stopped.");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::song::slice::{Roster, Slice};
    use rand::SeedableRng;
    use std::collections::HashSet;

    fn dummy_song(n_slices: usize) -> SliceSong {
        SliceSong {
            song_id: n_slices as u64,
            roster: Roster::from_programs(&[0]),
            slices: vec![
                Slice {
                    delta: 12,
                    events: Vec::new(),
                };
                n_slices
            ],
        }
    }

    #[test]
    fn bucketed_batches_cover_every_song_with_uniform_bucket_sizes() {
        let owned = vec![
            dummy_song(100),
            dummy_song(200),
            dummy_song(400),
            dummy_song(600),
            dummy_song(900),
            dummy_song(1500),
            dummy_song(2500),
        ];
        let refs: Vec<&SliceSong> = owned.iter().collect();
        let buckets = [512, 1024, 2048, 3072];
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let batches = build_bucketed_epoch_batches(&refs, &buckets, 2048, None, &mut rng);

        let mut seen = HashSet::new();
        for eb in &batches {
            let expected_bs = (2048 / eb.window_len).max(1);
            assert_eq!(expected_bs, eb.indices.len());
            for &idx in &eb.indices {
                assert!(owned[idx].len() + 1 <= eb.window_len);
                seen.insert(idx);
            }
        }
        assert_eq!(owned.len(), seen.len(), "every song must appear in the epoch");
    }
}
