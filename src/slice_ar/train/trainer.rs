//! Length-bucketed full-song training loop for [`SliceAr`].
//!
//! One epoch is one full shuffled pass over the corpus. Songs group into megabatches and sort by
//! slice count inside each megabatch to limit right-padding waste. Each megabatch splits into
//! mini-batches of `batch_size`, and the mini-batches shuffle again.
//!
//! Songs up to [`TrainingConfig::max_window_slices`] run in a single full-song forward and
//! backward pass. Longer batches split into consecutive windows with a 1-slice overlap and carry
//! Mamba-3 caches through `cache_detach`.

use super::TrainingConfig;
use crate::cli::AppArgs;
use crate::slice_ar::generation::{
    DecodeMode, render_teacher_forced_song, rollout_song, write_song_mid,
};
use crate::slice_ar::model::batch::SliceBatch;
use crate::slice_ar::model::loss::{HeadMetrics, SliceLossOutput};
use crate::slice_ar::model::{SliceAr, SliceArConfig};
use crate::song::slice::{SLICE_CONTEXT_DIM, Slice, SliceSong};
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
use rand::seq::IndexedRandom;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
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
    sample_song: Option<SliceSong>,
    emitted_reference: bool,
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
    instr: HeadSnapshot,
    pitch: HeadSnapshot,
    dur: HeadSnapshot,
    drum: HeadSnapshot,
    tempo: HeadSnapshot,
    kit: HeadSnapshot,
}

impl StepMetrics {
    fn read(out: &SliceLossOutput) -> Self {
        let mut tx = burn::tensor::Transaction::default()
            .register(out.loss.clone().inner().cast(DType::F32))
            .register(out.nll_per_slice.clone())
            .register(out.nll_per_note.clone())
            .register(out.slice_count.clone())
            .register(out.note_count.clone());

        let heads: [&HeadMetrics; 8] = [
            &out.delta,
            &out.kind,
            &out.instr,
            &out.pitch,
            &out.dur,
            &out.drum,
            &out.tempo,
            &out.kit,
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
            instr: read_head(),
            pitch: read_head(),
            dur: read_head(),
            drum: read_head(),
            tempo: read_head(),
            kit: read_head(),
        }
    }

    fn scalar_planes(&self, lr: f64) -> Vec<(&'static str, HashMap<String, f32>)> {
        let named_heads = [
            ("delta", self.delta),
            ("kind", self.kind),
            ("instr", self.instr),
            ("pitch", self.pitch),
            ("dur", self.dur),
            ("drum", self.drum),
            ("tempo", self.tempo),
            ("kit", self.kit),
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

/// Build uniform-size length-bucketed mini-batches of song indices for one corpus pass.
fn build_epoch_batches(
    songs: &[SliceSong],
    batch_size: usize,
    eff_len_cap: Option<usize>,
    rng: &mut ChaCha8Rng,
) -> Vec<Vec<usize>> {
    let batch_size = batch_size.max(1).min(songs.len().max(1));
    let mut order: Vec<usize> = (0..songs.len()).collect();
    order.shuffle(rng);

    let eff_len = |idx: usize| -> usize {
        let len = songs[idx].len();
        eff_len_cap.map_or(len, |cap| len.min(cap))
    };

    // Sort within megabatches of `16 * batch_size` songs so paired songs have similar lengths.
    let mega = batch_size * 16;
    let mut batches: Vec<Vec<usize>> = Vec::with_capacity(songs.len().div_ceil(batch_size));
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
            batches.push(batch);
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
        sample_song: Option<SliceSong>,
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
            emitted_reference: false,
        }
    }

    /// Run one full corpus pass (one epoch) over `songs` and their precomputed contexts.
    fn run_epoch(
        &self,
        st: &mut TrainerState,
        mut model: SliceAr,
        songs: &[SliceSong],
        contexts: &[Vec<[f32; SLICE_CONTEXT_DIM]>],
    ) -> (SliceAr, EpochOutcome) {
        st.epoch += 1;
        if st.epoch > self.config.run.num_epochs {
            train_harness::write_sentinel(self.app_args);
            return (model, EpochOutcome::Completed);
        }

        let eff_len_cap = self
            .config
            .max_windows_per_song
            .map(|w| w.saturating_mul(self.config.max_window_slices));
        let batches = build_epoch_batches(songs, self.config.run.batch_size, eff_len_cap, &mut st.rng);
        let mut first_step_of_epoch = true;

        for batch_indices in batches {
            let (next_model, capped) = self.train_song_batch(
                st,
                model,
                songs,
                contexts,
                &batch_indices,
                &mut first_step_of_epoch,
            );
            model = next_model;
            if capped {
                return (model, EpochOutcome::RuntimeCapped);
            }
        }

        (model, EpochOutcome::Continue)
    }

    /// Train one mini-batch of songs across windows up to `max_windows_per_song`.
    fn train_song_batch(
        &self,
        st: &mut TrainerState,
        mut model: SliceAr,
        songs: &[SliceSong],
        contexts: &[Vec<[f32; SLICE_CONTEXT_DIM]>],
        batch_indices: &[usize],
        first_step_of_epoch: &mut bool,
    ) -> (SliceAr, bool) {
        let b = batch_indices.len();
        let max_len = batch_indices
            .iter()
            .map(|&idx| songs[idx].len())
            .max()
            .unwrap_or(0);
        if max_len < 2 {
            return (model, false);
        }

        let mut caches: Vec<Mamba3Cache> = model.layers.zero_caches(b, &self.train_device);
        let mut cursors = ClassCursors::new(max_len.max(self.config.max_window_slices));

        for win_idx in 0.. {
            if self
                .config
                .max_windows_per_song
                .is_some_and(|cap| win_idx >= cap)
            {
                break;
            }
            let start = self.config.window_start(win_idx);
            if start + 2 > max_len {
                break;
            }
            let end = max_len.min(start + self.config.max_window_slices);

            let slice_refs: Vec<&[Slice]> = batch_indices
                .iter()
                .map(|&idx| {
                    let s = &songs[idx].slices;
                    if start < s.len() {
                        &s[start..s.len().min(end)]
                    } else {
                        &[]
                    }
                })
                .collect();
            let ctx_refs: Vec<&[[f32; SLICE_CONTEXT_DIM]]> = batch_indices
                .iter()
                .map(|&idx| {
                    let c = &contexts[idx];
                    if start < c.len() {
                        &c[start..c.len().min(end)]
                    } else {
                        &[]
                    }
                })
                .collect();

            if self.config.vram_cleanup_every > 0
                && st.total_steps.is_multiple_of(self.config.vram_cleanup_every)
            {
                self.plain_device.memory_cleanup();
            }

            let batch = SliceBatch::from_windows_padded(
                &slice_refs,
                &ctx_refs,
                self.config.slice.max_events_per_slice,
                self.config.max_window_slices,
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
                 acc dt {:0>4.1}% k {:0>4.1}% i {:0>4.1}% p {:0>4.1}% d {:0>4.1}% dr {:0>4.1}%, lr {:.2e}.",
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
                fmt_acc(m.instr),
                fmt_acc(m.pitch),
                fmt_acc(m.dur),
                fmt_acc(m.drum),
                lr,
            );

            model = st.optim.step(lr, model, grads);
            drop(loss);

            let mut capped = false;
            if train_harness::checkpoint_due(
                st.epoch,
                st.initial_epoch,
                self.config.run.num_epochs,
                self.config.run.checkpoint_secs,
                &st.checkpoint_timing,
                *first_step_of_epoch,
            ) {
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

            if capped {
                drop(caches);
                return (model, true);
            }
        }

        drop(caches);
        (model, false)
    }

    /// Save model and optimizer checkpoints, render diagnostic `.mid` files, and check runtime cap.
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
        let sampled_mode = DecodeMode::Sampled {
            temperature: self.config.sample_temperature,
            top_p: self.config.sample_top_p,
        };

        // 1. Seedless free run (sampled).
        let seedless_s = rollout_song(
            &valid,
            &self.plain_device,
            None,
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

        // 2. Seeded continuations and teacher-forced render on the fixed sample song.
        if let Some(seed_song) = &st.sample_song {
            let seed_len = self.config.sample_seed_slices.min(seed_song.len());
            let seed_prefix = &seed_song.slices[..seed_len];

            let seeded_s = rollout_song(
                &valid,
                &self.plain_device,
                Some(seed_prefix),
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
                Some(seed_prefix),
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

/// Run the blocking training loop until `num_epochs` complete or `max_runtime_secs` expires.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_training(
    config: &TrainingConfig,
    model_config: &SliceArConfig,
    train_device: Device,
    app_args: &AppArgs,
    log_dir: &Path,
    rng: ChaCha8Rng,
    songs: Vec<SliceSong>,
    sample_song: Option<SliceSong>,
) {
    let env = Env::new(config, app_args, train_device);
    let mut model: SliceAr = app_args.load_or_save_model(model_config, &env.train_device);
    info!("Model parameter count: {}.", model.num_params());

    let contexts: Vec<Vec<[f32; SLICE_CONTEXT_DIM]>> =
        songs.iter().map(|s| s.causal_context()).collect();
    let mut st = env.init_state(log_dir, rng, sample_song);

    info!("Start training loop.");
    loop {
        let (next_model, outcome) = env.run_epoch(&mut st, model, &songs, &contexts);
        model = next_model;
        match outcome {
            EpochOutcome::Continue => {}
            EpochOutcome::Completed | EpochOutcome::RuntimeCapped => break,
        }
    }
    st.log_writer.flush();
    info!("Training loop stopped.");
}
