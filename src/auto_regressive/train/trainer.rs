//! The AR training loop, decomposed like the AE trainer (`auto_encoder/train/trainer.rs`):
//! an immutable [`Env`] (configs, devices, the frozen AE, config-constant derivations) and
//! a mutable [`TrainerState`] (optimizer, counters, timings, writers, song buffer), with
//! the model threaded **by value** (`optim.step` consumes and returns it) through
//! `run_training` → [`Env::run_epoch`] → [`Env::train_window`] → [`Env::run_checkpoint`].
//! The per-epoch SSM `caches` and the curriculum `max_patch_index` are loop-carried values
//! threaded alongside the model, not struct fields.

use super::z_cache::{self, PreparedSong, ZCacheCtx};
use super::{ArGridPlan, TrainingConfig, align_z_hat, encode_song_lane_z_hat};
use crate::auto_encoder::note_sequence::ChannelsNotes;
use crate::auto_encoder::{SoftVqVaeConfig, SoftVqVaeModel};
use crate::auto_regressive::generation::GenerationConfig;
use crate::auto_regressive::{AutoRegressive, AutoRegressiveConfig};
use crate::cli::AppArgs;
use crate::train_harness::{self, EpochOutcome};
use crate::utils::cache::unset_grad_and_detach;
use burn::module::AutodiffModule;
use burn::optim::ModuleOptimizer;
use burn::prelude::*;
use burn::{
    data::dataloader::Progress,
    train::metric::{IterationSpeedMetric, LossInput, LossMetric, Metric, MetricMetadata, Numeric},
};
use burn_mamba::mamba3::single_ssd::cache;
use burn_mamba::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::path::Path;
use tensorboard_rs::summary_writer::SummaryWriter;

/// Everything the AR training loop reads but never mutates: configs, devices, the frozen
/// auto-encoder, and the config-constant derivations the loop conditions on.
pub(super) struct Env<'a> {
    config: &'a TrainingConfig,
    model_config: &'a AutoRegressiveConfig,
    ae_config: SoftVqVaeConfig,
    app_args: &'a AppArgs,
    /// Autodiff device (the training steps).
    train_device: Device,
    /// Inner, non-autodiff device (the AE encode of the aligned grid, metrics, samples).
    inference_device: Device,
    /// The trained auto-encoder (encoder + codebook for the grid encode, decoder kept
    /// for the periodic generated samples). Owned here; borrowed at use sites.
    ae_model: SoftVqVaeModel,
    /// = `outer_io.latent_dim` (per-channel `z` width).
    latent_dim: usize,
    /// = `inner_io.codebook_size` (per-channel target vocabulary).
    k: usize,
    ar_clock_enabled: bool,
    /// Whether newly-encoded whole-song `ẑ` is queued for the disk cache
    /// (`z_cache.write`). Reads happen in the loader worker, not here.
    z_cache_write: bool,
    /// Outbound queue to the cacher worker (see [`z_cache::z_cacher_worker`]).
    cache_tx: async_channel::Sender<z_cache::CacheWrite>,
    /// Shared cache identity + catalog, so the checkpoint can persist the catalog
    /// alongside the model (belt-and-braces; the cacher already saves on every write).
    z_cache_ctx: ZCacheCtx,
}

/// Everything the loop mutates (besides the by-value model/caches).
pub(super) struct TrainerState {
    optim: ModuleOptimizer,
    rng: ChaCha8Rng,
    epoch: usize,
    initial_epoch: usize,
    total_batch_iterations: usize,
    checkpoint_timing: tokio::time::Instant,
    cleanup_timing: tokio::time::Instant,
    /// Wall-clock start of THIS process, for the `max_runtime_secs` graceful-restart
    /// cap (the RAM-leak mitigation). Resets per process; resume state lives on disk.
    train_start: tokio::time::Instant,
    log_writer: SummaryWriter,
    loss_metric: LossMetric,
    iter_speed_metric: IterationSpeedMetric,
    metric_meta: MetricMetadata,
    /// The fixed generation seed song. `Some` from `sample_song_path`, else captured
    /// from the first streamed song (mirrors the AE's stable held-out sample).
    sample_channels: Option<ChannelsNotes>,
    /// Batch buffer (`batch_size == 1` asserted for the V2 global-grid alignment).
    songs: Vec<PreparedSong>,
    songs_rx: async_channel::Receiver<PreparedSong>,
}

/// Hold-pad `x` `[1, n, f]` to `[1, n + pad, f]` by repeating its final tick — the
/// freeze semantics (a settled lane repeats its z / target code), so the JIT keeps ONE
/// window shape and the padding stays in-distribution. `pad == 0` is a no-op.
pub(super) fn pad_hold_tail(x: Tensor<3>, pad: usize) -> Tensor<3> {
    if pad == 0 {
        return x;
    }
    let [_, n, _] = x.dims();
    let last = x.clone().narrow(1, n - 1, 1);
    Tensor::cat(vec![x, last.repeat_dim(1, pad)], 1)
}

/// Zero-pad `x` `[1, n, f]` to `[1, n + pad, f]` along the tick dim — for the
/// active/transition grids, whose padding ticks are neither active nor transitions (so
/// the active-masked metrics automatically exclude them). `pad == 0` is a no-op.
pub(super) fn pad_zeros_tail(x: Tensor<3>, pad: usize) -> Tensor<3> {
    if pad == 0 {
        return x;
    }
    let [_, _, f] = x.dims();
    let zeros = Tensor::<3>::zeros([1, pad, f], &x.device()).cast(x.dtype());
    Tensor::cat(vec![x, zeros], 1)
}

/// `[1, n_targets, 16]` per-target-tick validity factor for a hold-padded window:
/// `1.0` on the `real_targets` leading real target ticks, `0.0` on the padding.
/// Folded into the CE loss weight so `weighted_mean` excludes the padding from both
/// the numerator and the denominator (the padding never dilutes the real ticks).
pub(super) fn tail_valid_weight(
    n_targets: usize,
    real_targets: usize,
    device: &Device,
) -> Tensor<3> {
    let data: Vec<f32> = (0..n_targets)
        .flat_map(|j| {
            let v = if j < real_targets { 1.0f32 } else { 0.0 };
            core::iter::repeat(v).take(16)
        })
        .collect();
    Tensor::<3>::from_data(
        burn::tensor::TensorData::new(data, [1, n_targets, 16]),
        device,
    )
    .cast(crate::PRECISION_D_TYPE)
}

/// One song's aligned grid uploaded to its devices: `z`/`probs`/clock on the train
/// (autodiff) device, `active`/`transition` on the inner device (loss-weight + metrics).
struct SongGrids {
    t_global: usize,
    z_full: Tensor<3>,
    probs_full: Tensor<3>,
    active_full: Tensor<3>,
    transition_full: Tensor<3>,
    /// Metric-only stacked flag (own-or-prev stack bit; see `AlignedArSong::stacked`).
    stacked_full: Tensor<3>,
    ar_clock_full: Option<Tensor<3>>,
}

/// KL-normalized accuracy (percent) over a masked channel-tick population: the target
/// is the AE's SOFT code distribution, so the irreducible loss per channel-tick is its
/// entropy `H` and the reducible budget is `lnK − H`; `acc = 1 − ΣKL/Σ(lnK − H)` over
/// the population. 0% = uniform-over-codes guess, 100% = exact match. `NaN` when the
/// population is empty or the budget vanishes (callers skip logging it).
pub(super) fn kl_norm_acc_perc(masked_kl: f32, sum_masked_h: f32, count: f32, ln_k: f32) -> f32 {
    let budget = count * ln_k - sum_masked_h;
    if count >= 0.5 && budget > 1e-6 {
        (1.0 - masked_kl / budget) * 100.0
    } else {
        f32::NAN
    }
}

impl<'a> Env<'a> {
    pub(super) fn new(
        config: &'a TrainingConfig,
        model_config: &'a AutoRegressiveConfig,
        ae_config: SoftVqVaeConfig,
        app_args: &'a AppArgs,
        train_device: Device,
        cache_tx: async_channel::Sender<z_cache::CacheWrite>,
        z_cache_ctx: ZCacheCtx,
    ) -> Self {
        let mut inference_device = train_device.clone().inner();
        crate::utils::device::configure_dtype(&mut inference_device);
        inference_device.seed(config.run.seed);

        // load the trained auto-encoder (encoder + codebook for training,
        // decoder kept for the periodic generated samples).
        let ae_model: SoftVqVaeModel = app_args
            .load_ae_model(&ae_config, &inference_device)
            .expect("no trained auto-encoder model found in the AE artifacts directory");

        // Config-constant derivations + invariants (hoisted out of the epoch loop).
        assert_eq!(
            1, config.outer_io.patch_dim,
            "the AR assumes a per-tick auto-encoder (outer patch_dim == 1)"
        );
        // V2 AR aligns each song's 16 lanes onto its own global grid (ragged t_global),
        // so batching different-length songs is not supported — process one song per epoch.
        assert_eq!(
            1, config.run.batch_size,
            "the V2 AR global-grid alignment requires batch_size == 1"
        );
        let latent_dim = config.outer_io.latent_dim;
        let k = model_config.inner_io.codebook_size;
        assert_eq!(16 * latent_dim, model_config.inner_io.io_dim());
        assert_eq!(16 * k, model_config.inner_io.early_output_dim());
        let ar_clock_enabled = model_config.clock.enabled;

        Self {
            config,
            model_config,
            ae_config,
            app_args,
            train_device,
            inference_device,
            ae_model,
            latent_dim,
            k,
            ar_clock_enabled,
            z_cache_write: config.z_cache.write,
            cache_tx,
            z_cache_ctx,
        }
    }

    pub(super) fn init_state(
        &self,
        model: &AutoRegressive,
        log_dir: &Path,
        rng: ChaCha8Rng,
        sample_channels: Option<ChannelsNotes>,
        songs_rx: async_channel::Receiver<PreparedSong>,
    ) -> TrainerState {
        let log_dir_str = log_dir.to_string_lossy().to_string();
        let log_writer = SummaryWriter::new(&log_dir_str);

        // NOTE: the optimizer is loaded against the post-tie model — the tie re-mints
        // the tied weight's ParamId, but that param is frozen (never optimizer-tracked),
        // so pruning against the post-tie live-id set drops nothing that matters.
        let optim = self
            .app_args
            .load_or_save_optim(&self.config.optimizer, model);

        let loss_metric = LossMetric::new();
        let iter_speed_metric = IterationSpeedMetric::new();
        let metric_meta = MetricMetadata {
            progress: Progress::new(0, 1, None),
            iteration: Some(0),
            lr: Some(self.config.run.lr.get_lr(0).into()),
        };

        // Resume counters from the newest on-disk checkpoint, if the artifacts dir
        // already holds history (the canonical model/optim were loaded above from
        // the canonical copy → that same newest checkpoint). A fresh dir starts at 0.
        let resume = train_harness::resume(self.app_args);
        if resume.epoch > 0 {
            log::info!(
                "resuming AR from checkpoint e{}-it{} (continuing at epoch {})",
                resume.epoch,
                resume.total_batch_iterations,
                resume.epoch + 1
            );
        }
        // Clear any stale completion sentinel at startup (see `train_harness`): it is
        // written only when the run finishes ALL `num_epochs`, so an outer `while` loop can
        // tell "relaunch me" (time finalize, no sentinel) from "done" (sentinel present).
        train_harness::clear_sentinel(self.app_args);

        TrainerState {
            optim,
            rng,
            epoch: resume.epoch,
            initial_epoch: resume.epoch,
            total_batch_iterations: resume.total_batch_iterations,
            checkpoint_timing: tokio::time::Instant::now(),
            cleanup_timing: tokio::time::Instant::now(),
            train_start: tokio::time::Instant::now(),
            log_writer,
            loss_metric,
            iter_speed_metric,
            metric_meta,
            sample_channels,
            songs: Vec::with_capacity(self.config.run.batch_size),
            songs_rx,
        }
    }

    /// Build this song's globally-aligned AR grid ONCE (§6): each lane's raw
    /// musical-step notes are stack-expanded + encoded IN-DISTRIBUTION, then the 16
    /// ragged lanes are aligned onto a shared grid where step `s` spans
    /// `D(s)=max_i c_i(s)` ticks; a lane serializes its `c_i` changes then FREEZES
    /// (repeat-z + repeat target code). Only the curriculum prefix is built/encoded.
    fn build_song_grids(&self, item: &mut PreparedSong) -> SongGrids {
        let t_global = item.t_prefix;
        let width = 16 * self.latent_dim;
        let want = t_global * width;
        // `align_z_hat` and `build_sidecars` walk the same freeze recurrence separately
        // (only the ẑ half can come from disk), so pin that they agree on the tick count —
        // a divergence here would silently misalign every per-tick weight and metric.
        assert_eq!(
            t_global, item.sidecars.t_global,
            "the sidecars span a different number of global ticks than the grid prefix"
        );

        let z_hat_prefix: Vec<f32> = match item.z_hat.take() {
            // HIT — the blob is whole-song, so the curriculum prefix is a plain prefix of
            // it (the alignment lays steps down in order). No encoder runs at all.
            Some(full) => {
                assert!(
                    full.len() >= want,
                    "z_cache: cached ẑ holds {} floats, short of the {want} the curriculum \
                     prefix needs — the blob should always be whole-song",
                    full.len()
                );
                full[..want].to_vec()
            }
            // MISS — encode the WHOLE song here (the only place it can run: one CUDA
            // stream, so this cannot overlap the train step), train on the prefix, and
            // hand the full grid to the cacher so this never happens for this song again.
            None => {
                let plan = ArGridPlan::new(&item.song, &self.config.outer_io);
                let lanes = encode_song_lane_z_hat(
                    &plan,
                    &self.ae_model.encoder,
                    &self.ae_config,
                    &self.config.outer_io,
                    &self.inference_device,
                );
                let (t_full, full) = align_z_hat(&plan, &lanes, self.latent_dim, usize::MAX);
                let prefix = full[..want].to_vec();
                if self.z_cache_write {
                    // Non-blocking: the trainer must never stall on disk. A dropped write
                    // only costs a re-encode next time (the cacher is orders of magnitude
                    // faster than the encode, so a full channel is not expected).
                    if let Err(e) = self.cache_tx.try_send(z_cache::CacheWrite {
                        song_id: item.song.song_id,
                        t_global: t_full,
                        latent_dim: self.latent_dim,
                        z_hat: full,
                    }) {
                        log::warn!(
                            "z_cache: could not queue song {:016x} for caching ({e}); it will \
                             be re-encoded on the next visit",
                            item.song.song_id
                        );
                    }
                }
                prefix
            }
        };

        // AR input `z` + target `probs`, recovered from `ẑ` through the frozen codebook.
        let (z_full, probs_full) = self.upload_and_quantize(&z_hat_prefix, t_global);
        // active / transition (loss-weight + metric source), inner device `[1, t, 16]`.
        let sidecars = &item.sidecars;
        let active_full: Tensor<3> = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(sidecars.active.clone(), [1, t_global, 16]),
            &self.inference_device,
        )
        .cast(crate::PRECISION_D_TYPE);
        let transition_full: Tensor<3> = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(sidecars.transition.clone(), [1, t_global, 16]),
            &self.inference_device,
        )
        .cast(crate::PRECISION_D_TYPE);
        let stacked_full: Tensor<3> = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(sidecars.stacked.clone(), [1, t_global, 16]),
            &self.inference_device,
        )
        .cast(crate::PRECISION_D_TYPE);
        // AR clock: one value per global tick (= its musical-step index, frozen across
        // the step's span); narrowed per inner-patch window below.
        let ar_clock_full: Option<Tensor<3>> = self.ar_clock_enabled.then(|| {
            crate::auto_encoder::clock::clock_signals(
                &self.model_config.clock.periods,
                &sidecars.clock_positions,
                &self.train_device,
            )
        });
        SongGrids {
            t_global,
            z_full,
            probs_full,
            active_full,
            transition_full,
            stacked_full,
            ar_clock_full,
        }
    }

    /// Recover the AR's input `z` and target `probs` from the prefix `ẑ` through the
    /// frozen codebook, and upload them to the train device.
    ///
    /// **Chunked over ticks on purpose.** `probs` is `codebook_size`-wide (512) against
    /// `latent_dim` (32), so quantizing a whole 7680-tick prefix in one call would
    /// materialize ~251 MB for the output alone, plus same-shaped distance/softmax
    /// intermediates inside [`Codebook::forward`] — comfortably over 1 GB transient
    /// against a ~4.6 GB budget where burn OOMs **silently and corrupts memory**. With
    /// chunking the device only ever holds one chunk (~17 MB); the full `probs` is
    /// accumulated on the HOST, exactly as the pre-cache code did, and uploaded once.
    /// Do not raise `CHUNK_TICKS` without measuring VRAM.
    ///
    /// The codebook runs on the INNER (plain) device: it is gradient-free work, and the
    /// autodiff-device discipline keeps it off the train device. The two grids are then
    /// *created on* the train device from host data (never `from_inner`, which would
    /// carry the source's checkpointing strategy into tensors that must meet a
    /// gradient-checkpointed model).
    fn upload_and_quantize(&self, z_hat: &[f32], t_global: usize) -> (Tensor<3>, Tensor<3>) {
        const CHUNK_TICKS: usize = 512;
        let width = 16 * self.latent_dim;
        let mut z_host: Vec<f32> = Vec::with_capacity(t_global * width);
        let mut probs_host: Vec<f32> = Vec::with_capacity(t_global * 16 * self.k);

        let mut start = 0usize;
        while start < t_global {
            let n = CHUNK_TICKS.min(t_global - start);
            // The codebook is a pure per-row map, so ticks and channels flatten together.
            let chunk: Tensor<3> = Tensor::<3>::from_data(
                burn::tensor::TensorData::new(
                    z_hat[start * width..(start + n) * width].to_vec(),
                    [1, n * 16, self.latent_dim],
                ),
                &self.inference_device,
            )
            .cast(crate::PRECISION_D_TYPE);
            let (probs, z) = self.ae_model.codebook.forward(chunk);
            z_host.extend(z.into_data().iter::<f32>());
            probs_host.extend(probs.into_data().iter::<f32>());
            start += n;
        }

        // Host data is f32; `.cast` to the working dtype (no-op for the f32 default, F16
        // under `dev-f16`) so it matches the model params.
        let z_full: Tensor<3> = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(z_host, [1, t_global, width]),
            &self.train_device,
        )
        .cast(crate::PRECISION_D_TYPE);
        let probs_full: Tensor<3> = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(probs_host, [1, t_global, 16 * self.k]),
            &self.train_device,
        )
        .cast(crate::PRECISION_D_TYPE);
        (z_full, probs_full)
    }

    /// One epoch = one song: buffer it, build its aligned grid, then run the inner
    /// patch-window loop. Returns the model with the epoch's [`EpochOutcome`].
    pub(super) fn run_epoch(
        &self,
        st: &mut TrainerState,
        mut model: AutoRegressive,
        item: PreparedSong,
    ) -> (AutoRegressive, EpochOutcome) {
        // Capture the first streamed song as the fixed generation seed when no
        // `sample_song_path` was configured, so every checkpoint's sample is
        // teacher-forced from the SAME song (stable across checkpoints).
        if st.sample_channels.is_none() {
            st.sample_channels = Some(item.song.clone());
        }

        // Buffer `batch_size` songs before processing.
        st.songs.push(item);
        if st.songs.len() < self.config.run.batch_size {
            if st.epoch == 0 {
                log::info!("added song");
            }
            return (model, EpochOutcome::Continue);
        }
        st.epoch += 1;
        if st.epoch > self.config.run.num_epochs {
            // Natural completion (all epochs done) — drop the sentinel so the outer
            // restart loop stops instead of relaunching a finished run.
            train_harness::write_sentinel(self.app_args);
            return (model, EpochOutcome::Completed);
        }

        // prepare cache (once per epoch)
        let mut caches: Mamba3Caches = cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
            self.model_config.n_layer,
            self.config.run.batch_size,
            self.model_config.mamba_block.clone(),
        )
        .init(&self.train_device)
        .into();

        let grids = self.build_song_grids(&mut st.songs[0]);

        let mut outcome = EpochOutcome::Continue;
        let mut max_patch_index = 1;
        for i in 0.. {
            // The final window may be PARTIAL (the song's tail): it is consumed as long
            // as it holds ≥ 2 real ticks (⇒ ≥ 1 real target tick) — `train_window`
            // hold-pads it to the exact `inner_patch_dim` and masks the padding out of
            // the loss. (Previously `(i+1)*inner_patch_dim > t_global` dropped up to
            // `inner_patch_dim − 1` ticks of song ENDING every epoch.)
            if i + 1 > max_patch_index
                || i * self.config.inner_patch_dim + 2 > grids.t_global
                || i >= self.config.max_consecutive_inner_patches
            {
                break;
            }
            let (model_, caches_, capped) =
                self.train_window(st, model, caches, &grids, i, &mut max_patch_index);
            model = model_;
            caches = caches_;
            if capped {
                outcome = EpochOutcome::RuntimeCapped;
                break;
            }
        }
        drop(caches);
        st.songs.clear();
        (model, outcome)
    }

    /// One inner-patch window: slice the grid, teacher-forced forward + CE, metrics,
    /// backward + optimizer step, then the periodic checkpoint/sample. Returns
    /// `capped = true` when `run_checkpoint` hit the `max_runtime_secs` finalize.
    fn train_window(
        &self,
        st: &mut TrainerState,
        mut model: AutoRegressive,
        caches: Mamba3Caches,
        grids: &SongGrids,
        i: usize,
        max_patch_index: &mut usize,
    ) -> (AutoRegressive, Mamba3Caches, bool) {
        let k = self.k;
        // slice this inner-patch window from the pre-built aligned grid. The final
        // window may cover only `real < t` ticks of the song's tail: it is hold-padded
        // (repeat the last real tick — the freeze semantics) to the exact `t` so the
        // JIT sees one window shape, and the padded target ticks are zero-weighted in
        // the loss below. `real >= 2` by the caller's break guard.
        let t = self.config.inner_patch_dim;
        let start = i * t;
        let real = t.min(grids.t_global - start);
        let pad = t - real;
        let patch_latents: Tensor<3> =
            pad_hold_tail(grids.z_full.clone().narrow(1, start, real), pad); // [1, t, 16*latent]
        let target_probs: Tensor<3> =
            pad_hold_tail(grids.probs_full.clone().narrow(1, start, real), pad); // [1, t, 16*K]
        let ar_clock: Option<Tensor<3>> = grids
            .ar_clock_full
            .clone()
            .map(|c| pad_hold_tail(c.narrow(1, start, real), pad));

        // Peakedness probe of the AE per-tick code distribution (soft↔hard): `ppl`
        // = effective codes per tick (1 = one-hot/hard, K = uniform/diffuse),
        // `top1` = mean mass on the top code. Read off an inner copy of THIS
        // window's target `probs` (silent ticks dominate ⇒ biased toward hard, so a
        // diffuse reading is a strong soft signal). Includes the frozen (repeated)
        // ticks — and, on a final partial window, the tail's hold-padding (the same
        // settled repeats) — which are as peaked as their settled code.
        let (probs_entropy, probs_top1) = {
            let p = target_probs.clone().inner().reshape([t * 16, k]);
            let eps = 1e-9f32;
            let h = -(p.clone() * (p.clone() + eps).log()).sum_dim(1);
            let [d_h, d_top1]: [burn::tensor::TensorData; 2] = burn::tensor::Transaction::default()
                .register(h.mean())
                .register(p.max_dim(1).mean())
                .execute()
                .try_into()
                .expect("transaction returned the wrong number of tensors");
            let sc = |d: burn::tensor::TensorData| d.iter::<f32>().next().unwrap();
            (sc(d_h), sc(d_top1))
        };
        let probs_ppl = probs_entropy.exp();

        // Per-target-tick, per-channel loss weights over this window's target
        // ticks `1..t` (silence stays 1.0, never masked); active/transition come
        // from the aligned grid. A frozen (repeated) tick is neither note-active-
        // changed nor a transition, so it keeps weight 1.0. The tail's hold-padding
        // ticks are ZERO-padded here (not active, not transitions), so the
        // active-masked metrics below automatically exclude them.
        let act_t = pad_zeros_tail(
            grids.active_full.clone().narrow(1, start + 1, real - 1),
            pad,
        ); // [1, t-1, 16]
        let trans_t = pad_zeros_tail(
            grids.transition_full.clone().narrow(1, start + 1, real - 1),
            pad,
        );
        let stk_t = pad_zeros_tail(
            grids.stacked_full.clone().narrow(1, start + 1, real - 1),
            pad,
        );
        // (active?acw:1) * (transition?tw:1) knob weight, × the tail-padding validity
        // factor (0.0 on padded targets — `weighted_mean` then excludes them from both
        // numerator and denominator); built inner then moved to train. `None` on the
        // no-op combination (both knobs 1.0, unpadded window), exactly as before.
        let knob_w: Option<Tensor<3>> = if self.config.active_channel_loss_weight == 1.0
            && self.config.transition_loss_weight == 1.0
        {
            None
        } else {
            Some(
                (act_t.clone() * (self.config.active_channel_loss_weight - 1.0) + 1.0)
                    * (trans_t.clone() * (self.config.transition_loss_weight - 1.0) + 1.0),
            )
        };
        let valid_w: Option<Tensor<3>> =
            (pad > 0).then(|| tail_valid_weight(t - 1, real - 1, &self.inference_device));
        let loss_weight: Option<Tensor<3>> = match (knob_w, valid_w) {
            (Some(kw), Some(vw)) => Some(kw * vw),
            (Some(kw), None) => Some(kw),
            (None, Some(vw)) => Some(vw),
            (None, None) => None,
        }
        .map(|w| Tensor::from_data(w.into_data(), &self.train_device));

        // Active-or-transition mask (metric-only, inner device) for the KL-
        // normalized active accuracy: `1.0` where the channel-tick bears a note OR
        // its content changed. Both are 0/1, so `min(sum,1)` is the OR.
        let active_mask: Tensor<3> = (act_t + trans_t.clone()).clamp(0.0, 1.0); // [1, t-1, 16]
        // Transition-masked populations (metric-only; the AE convention): transitions
        // are the "genuine work" rate — holds/freezes are ~free under the copy path —
        // split `stacked` (inside a multi-tick serialization, the dense-rapid-change
        // hard case) vs `isolated` (single-change steps).
        let trans_stacked_mask: Tensor<3> = trans_t.clone() * stk_t.clone();
        let trans_isolated_mask: Tensor<3> = trans_t.clone() * (stk_t.neg() + 1.0);
        let trans_mask: Tensor<3> = trans_t;
        // per-(target-tick, channel) target entropy H (nats): the irreducible part
        // of the CE, so KL = CE - H per channel-tick. From an inner copy of this
        // window's target probs at ticks `1..t`.
        let target_entropy_pc: Tensor<3> = {
            let tn = target_probs
                .clone()
                .inner()
                .narrow(1, 1, t - 1)
                .reshape([1, t - 1, 16, k]);
            let eps = 1e-9f32;
            -(tn.clone() * (tn + eps).log())
                .sum_dim(3)
                .squeeze_dim::<3>(3) // [1, t-1, 16]
        };

        if st.epoch == 1 {
            log::info!("forward training (first epoch)");
        }
        let (output, ce_per_channel, caches_) = model.forward_regression(
            patch_latents,
            ar_clock,
            target_probs,
            loss_weight,
            caches,
            self.model_config.inner_io.clone(),
        );
        let caches = unset_grad_and_detach(caches_);

        let loss: Tensor<1> = output.loss.clone();
        assert_eq!([1], loss.dims());

        // Batch the loss read + the three active-masked reductions into ONE
        // device sync (was 4 separate `into_scalar` syncs). `loss` keeps the autodiff
        // graph clone for `backward()`; the transaction reads `output.loss.inner()`.
        // `ce_per_channel`, `target_entropy_pc` and `active_mask` are all on the inner
        // backend, so `kl_pc` and the reductions run off autodiff → the Transaction is
        // homogeneous-inner (audited in debug).
        let kl_pc = (ce_per_channel.clone() - target_entropy_pc.clone()).clamp_min(0.0);
        crate::utils::debug_assert_inner(&kl_pc);
        // One reduction triple (ΣKL·m, ΣH·m, Σm) per masked population, all in ONE
        // device sync: active-or-transition, then the three transition splits.
        let masked = |m: &Tensor<3>| {
            [
                (kl_pc.clone() * m.clone()).sum(),
                (target_entropy_pc.clone() * m.clone()).sum(),
                m.clone().sum(),
            ]
        };
        let [a_kl, a_h, a_n] = masked(&active_mask);
        let [t_kl, t_h, t_n] = masked(&trans_mask);
        let [ts_kl, ts_h, ts_n] = masked(&trans_stacked_mask);
        let [ti_kl, ti_h, ti_n] = masked(&trans_isolated_mask);
        let d: [burn::tensor::TensorData; 13] = burn::tensor::Transaction::default()
            .register(output.loss.clone().inner())
            .register(a_kl)
            .register(a_h)
            .register(a_n)
            .register(t_kl)
            .register(t_h)
            .register(t_n)
            .register(ts_kl)
            .register(ts_h)
            .register(ts_n)
            .register(ti_kl)
            .register(ti_h)
            .register(ti_n)
            .execute()
            .try_into()
            .expect("transaction returned the wrong number of tensors");
        let sc = |d: &burn::tensor::TensorData| d.iter::<f32>().next().unwrap();
        let [
            d_loss,
            d_masked_kl,
            d_sum_masked_h,
            d_active_count,
            d_t_kl,
            d_t_h,
            d_t_n,
            d_ts_kl,
            d_ts_h,
            d_ts_n,
            d_ti_kl,
            d_ti_h,
            d_ti_n,
        ] = &d;
        let f32_loss = sc(d_loss);

        // KL-normalized accuracy. The target is the AE's SOFT code distribution,
        // so the irreducible loss is its entropy H(target) (≈ `probs_entropy`),
        // not 0. Normalize the reducible part: `acc = 1 - KL/(lnK - H)`, where
        // KL = CE - H. So 0% = uniform-over-codes guess, 100% = perfect match
        // (KL→0) — and unlike the raw `1 - CE/lnK` it is NOT capped below 100%
        // by how soft the target is. (Uses the full-tensor `probs_entropy`, so
        // under heavy active/transition weighting the baseline is approximate.)
        let ln_k = (k as f32).ln();
        let kl = (f32_loss - probs_entropy).max(0.0);
        let acc = 1.0 - kl / (ln_k - probs_entropy).max(1e-6);

        // Active/transition-only KL-normalized accuracy: same metric, but the
        // KL and the reducible budget (`lnK - H`) are summed over ONLY the
        // active/transition channel-ticks (per `active_mask`). This is the
        // honest signal for whether the AR is learning the sparse note dynamics
        // rather than just predicting silence. `NaN` when the patch has no such
        // channel-ticks (a fully-silent stretch) → not logged for that step.
        let acc_active_perc = kl_norm_acc_perc(
            sc(d_masked_kl),
            sc(d_sum_masked_h),
            sc(d_active_count),
            ln_k,
        );
        // Transition-only accuracies (the genuine-work rate; NaN-skipped like
        // `acc_active` when the window has no such channel-ticks).
        let acc_transition_perc = kl_norm_acc_perc(sc(d_t_kl), sc(d_t_h), sc(d_t_n), ln_k);
        let acc_transition_stacked_perc =
            kl_norm_acc_perc(sc(d_ts_kl), sc(d_ts_h), sc(d_ts_n), ln_k);
        let acc_transition_isolated_perc =
            kl_norm_acc_perc(sc(d_ti_kl), sc(d_ti_h), sc(d_ti_n), ln_k);

        let acc_perc = acc * 100.;
        // Window-curriculum gate: advance only when the model actually predicts the
        // TRANSITION ticks well (or the window has none — a fully-silent/hold-only
        // stretch shouldn't stall the curriculum). `acc_transition` is the genuine-work
        // rate: holds/freezes are ~free under the `prev_copy` path, so `acc_active` is
        // copy-inflated and would advance the frontier while the model can still only
        // hold. `acc_transition_perc` is on the 0..100 percent scale, so the threshold is.
        let mut frontier_gate = if acc_transition_stacked_perc.is_nan() {
            1.0
        } else {
            acc_transition_stacked_perc / 100.
        };
        frontier_gate *= if acc_transition_isolated_perc.is_nan() {
            1.0
        } else {
            acc_transition_isolated_perc / 100.
        };
        if frontier_gate >= 0.90 {
            *max_patch_index += 1;
        }

        if st.epoch == 1 {
            log::info!("calculating backwards (first epoch)");
        }
        let grads = loss.backward();
        let grads = burn::optim::GradientsParams::from_grads(grads, &model);
        let _grads_len = grads.len();

        // per-step learning rate from the schedule (warmup + cosine decay).
        // `total_batch_iterations` is the global, 0-indexed optimizer step.
        let lr = self.config.run.lr.get_lr(st.total_batch_iterations);

        // tensorboard logging
        {
            let mut log_write: HashMap<String, f32> = HashMap::new();
            log_write.insert("loss".into(), f32_loss);
            log_write.insert("acc".into(), acc_perc);
            // active/transition-only accuracies (skip when undefined this step).
            if acc_active_perc.is_finite() {
                log_write.insert("acc_active".into(), acc_active_perc);
            }
            if acc_transition_perc.is_finite() {
                log_write.insert("acc_transition".into(), acc_transition_perc);
            }
            if acc_transition_stacked_perc.is_finite() {
                log_write.insert("acc_transition_stacked".into(), acc_transition_stacked_perc);
            }
            if acc_transition_isolated_perc.is_finite() {
                log_write.insert(
                    "acc_transition_isolated".into(),
                    acc_transition_isolated_perc,
                );
            }
            log_write.insert("lr".into(), lr as f32);
            // AE per-tick code-distribution peakedness (soft↔hard probe).
            log_write.insert("probs_ppl".into(), probs_ppl);
            log_write.insert("probs_top1".into(), probs_top1);
            st.log_writer
                .add_scalars("metrics", &log_write, st.total_batch_iterations);
            // note: tensorboard flush may be delayed
        }

        // structured loss / iteration-speed metrics (burn-mamba style).
        st.metric_meta.iteration = Some(st.total_batch_iterations + 1);
        st.metric_meta.lr = Some(lr.into());
        st.metric_meta.progress.items_processed += 1;
        st.loss_metric
            .update(&LossInput::new(loss.clone()), &st.metric_meta);
        st.iter_speed_metric.update(&(), &st.metric_meta);
        log::info!(
            "e {}/{}; it {}/{max_patch_index}; loss {:0>7.4} (acc {acc_perc:0>5.1}%, active {acc_active_perc:0>5.1}%, trans {acc_transition_perc:0>5.1}%); code ppl {probs_ppl:0>5.1}/{k} (top1 {probs_top1:0>5.2}); lr {:.2e}",
            st.epoch,
            self.config.run.num_epochs,
            i + 1,
            train_harness::metric_current(st.loss_metric.value()),
            lr,
        );

        // Update the model using the optimizer.
        model = st.optim.step(lr, model, grads);

        // Periodically checkpoint model + optimizer and emit a generated
        // `.mid` sample so quality can be watched over time.
        let mut capped = false;
        if train_harness::checkpoint_due(
            st.epoch,
            st.initial_epoch,
            self.config.run.num_epochs,
            self.config.run.checkpoint_secs,
            &st.checkpoint_timing,
        ) {
            let (model_, capped_) = self.run_checkpoint(st, model);
            model = model_;
            capped = capped_;
        }
        st.total_batch_iterations += 1;

        drop(loss);

        if st.cleanup_timing.elapsed() > std::time::Duration::from_secs(30) {
            st.cleanup_timing = tokio::time::Instant::now();
            st.log_writer.flush(); // ensure the tensorboard log is sometimes flushed
        }

        (model, caches, capped)
    }

    /// The checkpoint + periodic-sample block: the shared save sequence, a generated
    /// `.mid` rollout, then the `max_runtime_secs` graceful-finalize check (returns
    /// `capped = true` when the process should exit for the restart loop).
    fn run_checkpoint(
        &self,
        st: &mut TrainerState,
        model: AutoRegressive,
    ) -> (AutoRegressive, bool) {
        let epoch = st.epoch;
        let total_batch_iterations = st.total_batch_iterations;
        // The shared 5-call save sequence: a per-step history binary, the
        // LR-schedule step, the canonical model/optim mirror (latest, for
        // resume), and history prune (the newest, just copied, is never pruned).
        train_harness::save_checkpoint(
            self.app_args,
            epoch,
            total_batch_iterations,
            &model,
            &st.optim,
            self.config.run.checkpoint_history_limit,
        );
        // Persist the ẑ-cache catalog alongside the checkpoint. Belt-and-braces: the
        // cacher already saves it after every blob write (which is what actually makes
        // the cache survive a SIGKILL at the runtime cap); this just keeps the on-disk
        // catalog consistent with the step we just saved.
        if let Ok(catalog) = self.z_cache_ctx.catalog.lock() {
            if let Err(e) = catalog.save(&self.z_cache_ctx.catalog_path) {
                log::warn!("z_cache: failed to save the catalog at checkpoint: {e}");
            }
        }

        let gen_config = GenerationConfig::new(
            self.model_config.clone(),
            self.ae_config.clone(),
            String::new(),
            String::new(),
            self.config.note_sequence_config.clone(),
            self.config.outer_io.clone(),
        )
        .with_batch_size(1)
        .with_max_steps(self.config.sample_max_steps)
        .with_items(1)
        .with_seed(self.config.run.seed);
        let sample_dir = self.app_args.artifacts_path.join(format!(
            "{}sample-e{epoch}-it{total_batch_iterations}",
            self.app_args.prefix()
        ));
        // V2 teacher-forcing seed: the first `sample_seed_ticks` of the seed
        // song's globally-aligned grid (instrument-establishment + opening),
        // priming the AR exactly as it was fed during training before it
        // free-runs. The fixed `sample_song_path` song when set, else the first
        // streamed song (both stable across checkpoints; set by the first
        // checkpoint via the capture above).
        let seed_song = st
            .sample_channels
            .as_ref()
            .expect("generation seed song must be set by the first checkpoint");
        let seed_patches: Vec<Tensor<3>> =
            crate::auto_regressive::generation::build_aligned_seed_patches(
                seed_song,
                &self.config.outer_io,
                self.config.sample_seed_ticks,
                &self.inference_device,
            );
        crate::auto_regressive::generation::generate_songs(
            &self.ae_model.encoder,
            &self.ae_model.codebook,
            &self.ae_model.decoder,
            &model.valid(),
            &gen_config,
            &self.inference_device,
            &seed_patches,
            &sample_dir,
            &mut st.rng,
        );
        log::info!("e: {epoch}; checkpoint + generated sample saved to {sample_dir:?}");
        st.checkpoint_timing = tokio::time::Instant::now();

        // Graceful finalize for the RAM-leak mitigation: now that a fresh
        // checkpoint (model/optim/step) is on disk, exit if this process has
        // run past its wall-clock cap. The outer `while` loop relaunches and
        // resumes seamlessly from the just-saved state.
        if train_harness::runtime_capped(&st.train_start, self.config.run.max_runtime_secs) {
            log::info!(
                "max_runtime_secs reached ({}s ≥ {}s) at e {epoch}/it {total_batch_iterations} — finalizing for restart",
                st.train_start.elapsed().as_secs(),
                self.config.run.max_runtime_secs.unwrap(),
            );
            return (model, true);
        }
        (model, false)
    }
}

/// The blocking training driver (runs inside `block_in_place`): build the [`Env`], load
/// the AR model (+ the idempotent codebook tie), init the [`TrainerState`], then drive
/// one [`Env::run_epoch`] per streamed song until completion / runtime cap / channel end.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_training(
    config: &TrainingConfig,
    model_config: &AutoRegressiveConfig,
    ae_config: SoftVqVaeConfig,
    train_device: Device,
    app_args: &AppArgs,
    log_dir: &Path,
    rng: ChaCha8Rng,
    sample_channels: Option<ChannelsNotes>,
    songs_rx: async_channel::Receiver<PreparedSong>,
    cache_tx: async_channel::Sender<z_cache::CacheWrite>,
    z_cache_ctx: ZCacheCtx,
) {
    let env = Env::new(
        config,
        model_config,
        ae_config,
        app_args,
        train_device,
        cache_tx,
        z_cache_ctx,
    );

    // load (or init and save) the AR model and its optimizer.
    let mut model: AutoRegressive = app_args.load_or_save_model(model_config, &env.train_device);
    // Tie the shared code readout to the AE codebook (frozen weight, trainable
    // bias). Re-applied after EVERY load — the codebook is fixed for the run, so
    // this is idempotent and guarantees the freeze survives checkpoint round-trips.
    // The plain inference-device tensor is passed as-is; the tie re-creates it on
    // the model's (checkpointing autodiff) device itself.
    if model_config.tie_code_unembed {
        model = model.tie_code_unembed(env.ae_model.codebook.codebook.val());
    }
    // Source the copy path's frozen β = 2·τ⁻¹ from the AE's learned tau. Idempotent
    // like the tie (the AE is fixed for the run), so it survives checkpoint round-trips.
    if model_config.prev_copy {
        model = model.source_copy_scale(env.ae_model.codebook.tau_logit.val());
    }
    log::info!("Number of parameters: {}", model.num_params());

    let mut st = env.init_state(&model, log_dir, rng, sample_channels, songs_rx);

    log::info!("starting training loop");
    loop {
        let Ok(item) =
            tokio::runtime::Handle::current().block_on(async { st.songs_rx.recv().await })
        else {
            // The reader channel closed — end the loop (no completion sentinel;
            // mirrors the pre-decomposition `while let` semantics).
            break;
        };
        let (model_, outcome) = env.run_epoch(&mut st, model, item);
        model = model_;
        match outcome {
            EpochOutcome::Continue => {}
            EpochOutcome::Completed | EpochOutcome::RuntimeCapped => break,
        }
    }
    log::info!("finished training");
}
