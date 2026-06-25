use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::ChannelsNotes;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::train::{
    MiniEpoch, midi_reader_worker, mini_epoch_builder_worker, smf_to_channels_notes,
};
use crate::auto_encoder::{Codebook, Encoder, SoftVqVaeConfig, SoftVqVaeModel};
use crate::auto_regressive::generation::GenerationConfig;
use crate::auto_regressive::{AutoRegressive, AutoRegressiveConfig};
use crate::cli::AppArgs;
use crate::utils::cache::unset_grad_and_detach;
use burn::module::AutodiffModule;
use burn::optim::AdamWConfig;
use burn::prelude::*;
use burn::{
    data::dataloader::Progress,
    train::metric::{IterationSpeedMetric, LossInput, LossMetric, Metric, MetricMetadata, Numeric},
};
use burn_mamba::mamba3::single_ssd::cache;
use burn_mamba::prelude::*;
use burn_mamba::utils::{ConstantLr, Lr};
use midly::Smf;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use tensorboard_rs::summary_writer::SummaryWriter;

/// Training-side configuration for the auto-regressive model.
///
/// The AR **model** config ([`AutoRegressiveConfig`]) is persisted separately
/// (`model_config.json`); the trained auto-encoder is loaded from the
/// `--ae-artifacts-path` directory (its model + `model_config.json`).
#[derive(Config, Debug)]
pub struct TrainingConfig {
    /// Mostly about how ticks are normalized in time and quantized.
    pub note_sequence_config: NoteSequenceConfig,

    /// Configuration needed by the AutoEncoder data pipeline.
    pub outer_io: OuterConfig,

    pub optimizer: AdamWConfig,

    #[config(default = 2)]
    pub num_epochs: usize,

    #[config(default = 1)]
    pub batch_size: usize,

    /// How many inner (latent) timesteps are trained as a sequence (in parallel).
    ///
    /// Each inner timestep refers to the latent representation of a set of an "outer" patch: [`OuterConfig::patch_dim`].
    /// E.g. for `patch_dim`=32 on the AutoEncoder, then 32 quantized ticks become a single latent timestep by the AutoEncoder.
    /// For `inner_patch_dim`=8, then a sequence of 8 latent timestep are trained together as a sequence.
    /// This roughly means that 32*8=256 quantized (outer) ticks would be trained together.
    #[config(default = 8)]
    pub inner_patch_dim: usize,

    /// Maximum amount of mini-batches.
    ///
    /// Each mini-batch sequentially follows from the previous one.
    #[config(default = 1)]
    pub max_consecutive_inner_patches: usize,

    #[config(default = 0)]
    pub seed: u64,

    /// When `true`, ignore [`Self::seed`] and draw a fresh **thread-random** seed at
    /// startup instead (logged so a run can still be reproduced by pinning it back into
    /// `seed`). Lets repeated runs explore different shuffles / inits without editing
    /// the config. `false` (default) keeps the deterministic `seed`.
    #[config(default = false)]
    pub randomize_seed: bool,

    /// Nominal/legacy learning rate. Superseded by [`Self::lr`] (the schedule)
    /// for the actual per-step rate; kept for back-compat of persisted configs.
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,

    /// Learning-rate schedule driving the per-step rate (cosine annealing with
    /// linear warmup, etc). Defaults to a constant rate so existing configs
    /// behave unchanged; override in `_main/config/auto_regressive/a.rs`.
    #[config(default = "Lr::Constant(ConstantLr::new())")]
    pub lr: Lr,

    /// How often (seconds) to checkpoint model+optim and emit a generated sample.
    #[config(default = 300)]
    pub checkpoint_secs: u64,

    /// How many historical per-step checkpoint pairs (`model-*`/`optim-*`) to
    /// keep on disk; older ones are pruned after each save. The canonical
    /// `model`/`optim` files are never pruned. `0` = keep all (no pruning).
    #[config(default = 5)]
    pub checkpoint_history_limit: usize,

    /// Rollout length (ticks, since `patch_dim == 1`) for the periodic generated
    /// `.mid` samples.
    #[config(default = 256)]
    pub sample_max_steps: usize,

    /// How many of the song's real leading ticks to **teacher-force** at the start of
    /// each periodic sample before the AR free-runs. By data construction the first
    /// three are `null`, `instrument`, `song0`, so a value `>= 3` primes the AR with
    /// the instrument selection and the opening note exactly as it was fed during
    /// training — breaking the cold-start silence fixed-point. `0` = free-run from null.
    #[config(default = 3)]
    pub sample_seed_ticks: usize,

    /// Loss weight on **active** (note-carrying) channel-ticks relative to silent
    /// ones (weight `1.0`). Silent channel-ticks are deliberately **not** masked —
    /// the AR must learn to predict silence too — only down-weighted so the abundant
    /// silence doesn't drown the sounding parts. `1.0` = uniform (no-op). Mirrors the
    /// spirit of the AE's gate `note_gate_pos_weight`. See `MiniEpoch::patch_range_ar_weights`.
    #[config(default = 1.0)]
    pub active_channel_loss_weight: f32,

    /// Loss weight on **transition** channel-ticks (content changed vs the previous
    /// tick: onset / release / instrument change) relative to holds (weight `1.0`).
    /// Focuses gradient on the rare musical changes that the trivial persistence
    /// ("copy the previous tick") baseline gets for free. `1.0` = uniform (no-op).
    /// Multiplies with [`Self::active_channel_loss_weight`].
    #[config(default = 1.0)]
    pub transition_loss_weight: f32,

    /// Optional path to a specific `.mid` file to use as the **seed song** for the
    /// periodic generated samples. When set, that exact song is loaded once at startup
    /// and its leading ticks teacher-force every generated sample, so the sample is
    /// stable and comparable across runs/checkpoints. When `None` (the default), the
    /// first song that streams is captured once and reused for every sample (matching
    /// the AE's held-out reconstruction sample), rather than the current batch's song.
    pub sample_song_path: Option<String>,

    /// Optional **wall-clock runtime cap** for a single process, in seconds. When set,
    /// the training loop finalizes gracefully (right after a checkpoint save) once this
    /// many seconds have elapsed since the process started, returning `Ok` so an outer
    /// `while` loop can relaunch it. This is the mitigation for the long-run RAM leak
    /// (ours or burn's, unknown): periodically restarting the process sheds the leaked
    /// memory, and all run state — model/optim and the global step / LR schedule —
    /// resumes from the latest checkpoint, so the restart is seamless. The cap is checked
    /// at the end of each checkpoint, so it fires within one `checkpoint_secs` of the
    /// limit (keep `checkpoint_secs` ≤ this). `None` (default) = no cap (run to
    /// `num_epochs`). Mirrors the AE's `max_runtime_secs`.
    pub max_runtime_secs: Option<u64>,
}

pub async fn train(
    training_config: TrainingConfig,
    model_config: AutoRegressiveConfig,
    train_device: Device,
    app_args: &AppArgs,
) -> crate::Result<()> {
    let config = training_config;
    // persist the configs into the artifacts directory.
    app_args.save_training_config(&config);
    app_args.save_model_config(&model_config);

    // the trained auto-encoder lives in the --ae-artifacts-path directory.
    let ae_config: SoftVqVaeConfig = app_args
        .load_ae_model_config::<SoftVqVaeConfig>()
        .expect("no auto-encoder ae-model_config.json found in the AE artifacts directory");

    // stage-prefixed (`ar-tensorboard/`) so the AE and AR runs log to separate dirs.
    let log_dir = app_args
        .artifacts_path
        .join(format!("{}tensorboard", app_args.prefix()));
    std::fs::create_dir_all(&log_dir).ok();

    // Optional fixed seed song for the periodic generated samples: load the exact file
    // once (sorted channels, matching the AR reader's `sort_channels = true`) so every
    // sample is teacher-forced from the same song. `None` falls back to the current
    // batch's first song at generation time.
    let sample_mini_epoch: Option<MiniEpoch> = config.sample_song_path.as_ref().map(|p| {
        let bytes = std::fs::read(p).unwrap_or_else(|e| panic!("sample_song_path {p:?}: {e}"));
        let smf = Smf::parse(&bytes)
            .unwrap_or_else(|e| panic!("sample_song_path {p:?}: parse failed: {e}"))
            .make_static();
        let channels_notes =
            smf_to_channels_notes(smf, &config.note_sequence_config, &config.outer_io, true);
        log::info!("using fixed generation seed song: {p}");
        MiniEpoch::from_single_song(&channels_notes, &config.outer_io)
    });

    let mut inference_device = train_device.clone().inner();
    crate::utils::device::configure_dtype(&mut inference_device);
    inference_device.seed(config.seed);
    let rng = ChaCha8Rng::seed_from_u64(config.seed);

    // a channel for each song, each with 16 parallel streams
    let (songs_tx, songs_rx): (
        async_channel::Sender<ChannelsNotes>,
        async_channel::Receiver<ChannelsNotes>,
    ) = async_channel::bounded::<ChannelsNotes>(2);
    let midi_reader_handle = tokio::spawn(midi_reader_worker(
        config.note_sequence_config.clone(),
        config.outer_io.clone(),
        rng.clone(),
        true,
        true,
        songs_tx,
    ));

    // a channel for each mini-epoch (a single or a couple of songs)
    let (mini_epoch_tx, mini_epoch_rx): (
        async_channel::Sender<MiniEpoch>,
        async_channel::Receiver<MiniEpoch>,
    ) = async_channel::bounded::<MiniEpoch>(2);
    let mini_epoch_builder_handle = tokio::spawn(mini_epoch_builder_worker(
        config.outer_io.clone(),
        songs_rx,
        mini_epoch_tx,
    ));

    let () = tokio::task::block_in_place(move || {
        let mut rng = rng;
        // Mutable so the first streamed song can be captured into it when no fixed
        // `sample_song_path` was given (mirrors the AE's stable held-out sample).
        let mut sample_mini_epoch = sample_mini_epoch;
        let log_dir_str = log_dir.to_string_lossy().to_string();
        let mut log_writer = SummaryWriter::new(&log_dir_str);

        // load the trained auto-encoder (encoder + codebook for training,
        // decoder kept for the periodic generated samples).
        let ae_model: SoftVqVaeModel = app_args
            .load_ae_model(&ae_config, &inference_device)
            .expect("no trained auto-encoder model found in the AE artifacts directory");
        let encoder_model: &Encoder = &ae_model.encoder;
        let codebook_model: &Codebook = &ae_model.codebook;

        // load (or init and save) the AR model and its optimizer.
        let mut model: AutoRegressive = app_args.load_or_save_model(&model_config, &train_device);
        log::info!("Number of parameters: {}", model.num_params());
        let mut optim = app_args.load_or_save_optim::<AutoRegressive>(&config.optimizer);

        let mut loss_metric = LossMetric::new();
        let mut iter_speed_metric = IterationSpeedMetric::new();
        let mut metric_meta = MetricMetadata {
            progress: Progress::new(0, 1),
            global_progress: Progress::new(0, 1),
            iteration: Some(0),
            lr: Some(config.lr.get_lr(0)),
        };

        // Resume counters from the newest on-disk checkpoint, if the artifacts dir
        // already holds history (the canonical model/optim were loaded above from
        // the canonical copy → that same newest checkpoint). A fresh dir starts at 0.
        let (mut epoch, mut total_batch_iterations) = match app_args.latest_checkpoint() {
            Some((e, s)) => {
                log::info!(
                    "resuming AR from checkpoint e{e}-it{s} (continuing at epoch {})",
                    e + 1
                );
                (e, s)
            }
            None => (0, 0),
        };
        let initial_epoch = epoch;
        let mut checkpoint_timing = tokio::time::Instant::now();
        let mut cleanup_timing = tokio::time::Instant::now();
        // Wall-clock start of THIS process, for the `max_runtime_secs` graceful-restart
        // cap (the RAM-leak mitigation). Resets per process; resume state lives on disk.
        let train_start = tokio::time::Instant::now();
        // Completion sentinel for the restart loop: written only when the run finishes
        // ALL `num_epochs` (not on a time-limited finalize), so an outer `while` loop can
        // tell "relaunch me" (time finalize, exit 0, no sentinel) from "done" (sentinel
        // present) and stop instead of tight-restarting. Clear any stale one at startup.
        let complete_path = app_args
            .artifacts_path
            .join(format!("{}COMPLETE", app_args.prefix()));
        let _ = std::fs::remove_file(&complete_path);
        let mut mini_epochs = Vec::with_capacity(config.batch_size);
        log::info!("starting training loop");
        'outer: while let Ok(mini_epoch) =
            tokio::runtime::Handle::current().block_on(async { mini_epoch_rx.clone().recv().await })
        {
            // Capture the first streamed song as the fixed generation seed when no
            // `sample_song_path` was configured, so every checkpoint's sample is
            // teacher-forced from the SAME song (stable across checkpoints) instead of
            // whatever happens to be in the current batch — matching the AE's held-out
            // reconstruction sample.
            if sample_mini_epoch.is_none() {
                sample_mini_epoch = Some(mini_epoch.clone());
            }

            // Buffer `batch_size` songs, one per batch element, before processing.
            mini_epochs.push(mini_epoch);
            if mini_epochs.len() < config.batch_size {
                if epoch == 0 {
                    log::info!("added mini epoch");
                }
                continue;
            }
            epoch += 1;
            if epoch > config.num_epochs {
                // Natural completion (all epochs done) — drop the sentinel so the outer
                // restart loop stops instead of relaunching a finished run.
                let _ = std::fs::write(&complete_path, b"done\n");
                break;
            }

            // prepare cache (once per epoch)
            let mut caches: Mamba3Caches =
                cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
                    model_config.n_layer,
                    config.batch_size,
                    model_config.mamba_block.clone(),
                )
                .init(&train_device)
                .into();
            let mut encoder_caches: Mamba3Caches =
                cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
                    ae_config.encoder.n_layer,
                    config.batch_size * 16,
                    ae_config.encoder.mamba_block.clone(),
                )
                .init(&inference_device)
                .into();
            // debug!("e: {epoch}; RAM MIDI data created");

            let patches_maxlen = mini_epochs
                .iter()
                .map(|mini_epoch| mini_epoch.channels[0].len())
                .min()
                .unwrap();
            let mut max_patch_index = 1;
            // Per-song positional-clock cursors, carried across inner-patch ranges
            // (transparent all-channel null/instrument ticks don't advance). Reused for
            // BOTH the AE-encoder clock (always built when the AE's own knob is on) and
            // the AR clock (built when the AR's knob is on).
            let mut clock_cursors: Vec<crate::auto_encoder::clock::ClockCursor> =
                vec![Default::default(); config.batch_size];
            let ae_clock_enabled = ae_config.common.clock.enabled;
            let ar_clock_enabled = model_config.clock.enabled;
            for i in 0.. {
                if i + 1 > max_patch_index
                    // TODO: check if tail patches are missed?
                    || (i + 1) * config.inner_patch_dim > patches_maxlen
                    || i >= config.max_consecutive_inner_patches
                {
                    break;
                }

                // Build the whole inner-patch tick sequence and encode it in ONE
                // parallel SSM scan, rather than `inner_patch_dim` single-tick
                // forwards. The AE is a per-tick codec (`patch_dim == 1`), so the
                // inner-patch tick count `T` is just `inner_patch_dim`; the encoder
                // is `patch_dim`-agnostic (it carries its cache across calls), so a
                // single length-`T` scan yields the same latents far more cheaply.
                assert_eq!(
                    1, config.outer_io.patch_dim,
                    "the AR assumes a per-tick auto-encoder (outer patch_dim == 1)"
                );
                let t = config.inner_patch_dim * config.outer_io.patch_dim;

                let mut channels_seqs = Vec::with_capacity(config.batch_size);
                for b in 0..config.batch_size {
                    let channels_seq: Tensor<3> = mini_epochs[b].patch_range_to_tensor(
                        i * config.inner_patch_dim,
                        config.inner_patch_dim,
                        &config.outer_io,
                        &inference_device,
                    );
                    channels_seqs.push(channels_seq);
                }
                let channels_seqs = Tensor::cat(channels_seqs, 0);
                assert_eq!(
                    [config.batch_size * 16, t, config.outer_io.io_dim()],
                    channels_seqs.dims()
                );

                // Per-song duration-bearing tick positions for this inner-patch range
                // (global all-channel null detection; transparent ticks don't advance).
                // Shared by the AE-encoder clock and the AR clock.
                let song_positions: Vec<Vec<usize>> = (0..config.batch_size)
                    .map(|b| {
                        (0..t)
                            .map(|k| {
                                let tick = i * config.inner_patch_dim + k;
                                let global_null = (0..16).all(|ch| {
                                    mini_epochs[b].channels[ch][tick].patch[0].is_empty()
                                });
                                clock_cursors[b].advance(global_null)
                            })
                            .collect()
                    })
                    .collect();

                // AE-encoder clock `[b*16, t, 2K]`: each song's clock repeated over its 16
                // channels. Always built when the AE's own clock knob is on (the AR "passes
                // the tick index to the AE" regardless of the AR knob); `None` otherwise.
                let ae_clock: Option<Tensor<3>> = ae_clock_enabled.then(|| {
                    let per: Vec<Tensor<3>> = (0..config.batch_size)
                        .map(|b| {
                            crate::auto_encoder::clock::clock_signals(
                                &ae_config.common.clock.periods,
                                &song_positions[b],
                                &inference_device,
                            )
                            .repeat_dim(0, 16)
                        })
                        .collect();
                    Tensor::cat(per, 0)
                });

                // Single encoder scan over all T ticks (carry + detach the cache once),
                // then a single codebook quantization. Keep BOTH the latent `z` (the
                // AR input) and the soft code distribution `probs` (the AR target).
                let (z_hat, encoder_caches_): (Tensor<3>, Mamba3Caches) = encoder_model
                    .forward_with_caches(
                        crate::auto_encoder::clock::cat_clock3(channels_seqs, &ae_clock),
                        encoder_caches,
                    );
                encoder_caches = unset_grad_and_detach(encoder_caches_);
                let latent_dim = config.outer_io.latent_dim;
                let k = model_config.inner_io.codebook_size;
                let (probs, z): (Tensor<3>, Tensor<3>) = codebook_model.forward(z_hat);
                assert_eq!([config.batch_size * 16, t, latent_dim], z.dims());
                assert_eq!([config.batch_size * 16, t, k], probs.dims());

                // Peakedness probe of the AE's per-tick code distribution — the
                // soft↔hard diagnostic that decides whether hard-sampling at
                // generation is in-distribution. `ppl` = effective codes per tick
                // (1 = one-hot/hard, K = uniform/diffuse); `top1` = average mass on
                // the most-likely code (→1 hard, →1/eff diffuse). NOTE: silent ticks
                // dominate the corpus and tend to be peaked, so this mean is biased
                // toward "hard"; a diffuse reading here is a strong soft signal.
                // Batch the entropy + top-1 mass reads into one device sync (was 2).
                crate::utils::debug_assert_inner(&probs); // AE encode/codebook ⇒ inner backend
                let (probs_entropy, probs_top1) = {
                    let eps = 1e-9f32;
                    let h = -(probs.clone() * (probs.clone() + eps).log()).sum_dim(2); // [b*16, t, 1] nats
                    let [d_h, d_top1]: [burn::tensor::TensorData; 2] =
                        burn::tensor::Transaction::default()
                            .register(h.mean())
                            .register(probs.clone().max_dim(2).mean())
                            .execute()
                            .try_into()
                            .expect("transaction returned the wrong number of tensors");
                    let sc = |d: burn::tensor::TensorData| d.iter::<f32>().next().unwrap();
                    (sc(d_h), sc(d_top1))
                };
                let probs_ppl = probs_entropy.exp();

                // re-layout both to the AR [b, T, 16*·] shape: the 16 channels (in the
                // batch-major `b*16` dim) move into the per-tick feature vector.
                let relayout = |x: Tensor<3>, per_channel: usize| -> Tensor<3> {
                    x.reshape([config.batch_size, 16, t, per_channel])
                        .permute([0, 2, 1, 3]) // [b, T, 16, per_channel]
                        .reshape([config.batch_size, t, 16 * per_channel])
                };
                let inner_patch_latents = relayout(z, latent_dim); // [b, T, 16*latent]
                let target_probs = relayout(probs, k); // [b, T, 16*K]
                assert_eq!(16 * latent_dim, model_config.inner_io.io_dim());
                assert_eq!(16 * k, model_config.inner_io.early_output_dim());

                // transfer over to the autodiff device
                assert!(
                    !inner_patch_latents.device().is_autodiff(),
                    "uses into_data, autodiff device is not allowed"
                );
                let patch_latents: Tensor<3> =
                    Tensor::from_data(inner_patch_latents.into_data(), &train_device);
                let target_probs: Tensor<3> =
                    Tensor::from_data(target_probs.into_data(), &train_device);

                // Per-(batch, target-tick, channel) loss weights: up-weight active /
                // transition channel-ticks (silence stays at 1.0, never masked). Built
                // only when a knob is non-default, since uniform weights are a no-op.
                let loss_weight: Option<Tensor<3>> = if config.active_channel_loss_weight == 1.0
                    && config.transition_loss_weight == 1.0
                {
                    None
                } else {
                    let per_b: Vec<Tensor<3>> = (0..config.batch_size)
                        .map(|b| {
                            mini_epochs[b]
                                .patch_range_ar_weights(
                                    i * config.inner_patch_dim,
                                    config.inner_patch_dim,
                                    config.active_channel_loss_weight,
                                    config.transition_loss_weight,
                                    &inference_device,
                                )
                                .permute([1, 0]) // [16, T-1] -> [T-1, 16]
                                .unsqueeze_dim::<3>(0) // [1, T-1, 16]
                        })
                        .collect();
                    let w = Tensor::cat(per_b, 0); // [b, T-1, 16]
                    Some(Tensor::from_data(w.into_data(), &train_device))
                };

                // Diagnostics for the active/transition-only accuracy (computed below,
                // after the forward). The aggregate `acc` is dominated by — and, under
                // loss weighting, biased by — the abundant silent channel-ticks, so it
                // barely moves when the AR fails to learn the sparse note dynamics.
                // Restrict the KL-normalized accuracy to channel-ticks that are active
                // or a transition. Built from `target_probs` BEFORE it is moved into the
                // forward, on the target ticks `1..T` (matching `forward_regression`).
                let active_mask: Tensor<3> = {
                    let per_b: Vec<Tensor<3>> = (0..config.batch_size)
                        .map(|b| {
                            mini_epochs[b]
                                .patch_range_ar_active_mask(
                                    i * config.inner_patch_dim,
                                    config.inner_patch_dim,
                                    &inference_device,
                                )
                                .permute([1, 0]) // [16, T-1] -> [T-1, 16]
                                .unsqueeze_dim::<3>(0) // [1, T-1, 16]
                        })
                        .collect();
                    // Metric-only (never fed to the forward), so keep it on the INNER
                    // (inference) device — the masked reductions below then run off autodiff.
                    Tensor::cat(per_b, 0) // [b, T-1, 16], on inference_device
                };
                // per-(batch, target-tick, channel) target entropy H (nats): the
                // irreducible part of the CE, so KL = CE - H per channel-tick.
                let target_entropy_pc: Tensor<3> = {
                    // Diagnostic ⇒ inner backend; `target_probs` itself stays on the autodiff
                    // device as the forward's (constant) loss target.
                    let tn = target_probs.clone().inner().narrow(1, 1, t - 1).reshape([
                        config.batch_size,
                        t - 1,
                        16,
                        k,
                    ]);
                    let eps = 1e-9f32;
                    -(tn.clone() * (tn + eps).log())
                        .sum_dim(3)
                        .squeeze_dim::<3>(3) // [b, T-1, 16]
                };

                if epoch == 1 {
                    log::info!("forward training (first epoch)");
                }
                // AR clock `[b, t, 2K]` (one per song, not per channel); fed to the AR
                // input. Independent of the AE clock; `None` when the AR knob is off.
                let ar_clock: Option<Tensor<3>> = ar_clock_enabled.then(|| {
                    let per: Vec<Tensor<3>> = (0..config.batch_size)
                        .map(|b| {
                            crate::auto_encoder::clock::clock_signals(
                                &model_config.clock.periods,
                                &song_positions[b],
                                &train_device,
                            )
                        })
                        .collect();
                    Tensor::cat(per, 0)
                });
                let (output, ce_per_channel, caches_) = model.forward_regression(
                    patch_latents,
                    ar_clock,
                    target_probs,
                    loss_weight,
                    caches,
                    model_config.inner_io.clone(),
                );
                caches = unset_grad_and_detach(caches_);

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
                let [d_loss, d_masked_kl, d_sum_masked_h, d_active_count]: [burn::tensor::TensorData;
                    4] = burn::tensor::Transaction::default()
                    .register(output.loss.clone().inner())
                    .register((kl_pc * active_mask.clone()).sum())
                    .register((target_entropy_pc.clone() * active_mask.clone()).sum())
                    .register(active_mask.clone().sum())
                    .execute()
                    .try_into()
                    .expect("transaction returned the wrong number of tensors");
                let sc = |d: burn::tensor::TensorData| d.iter::<f32>().next().unwrap();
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
                let acc_active_perc = {
                    let masked_kl = sc(d_masked_kl);
                    let sum_masked_h = sc(d_sum_masked_h);
                    let active_count = sc(d_active_count);
                    let masked_budget = active_count * ln_k - sum_masked_h;
                    if active_count >= 0.5 && masked_budget > 1e-6 {
                        (1.0 - masked_kl / masked_budget) * 100.0
                    } else {
                        f32::NAN
                    }
                };

                let acc_perc = acc * 100.;
                if acc_active_perc >= 0.95 || acc_active_perc.is_nan() {
                    max_patch_index += 1;
                }

                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; calculating gradients");
                if epoch == 1 {
                    log::info!("calculating backwards (first epoch)");
                }
                let grads = loss.backward();
                let grads = burn::optim::GradientsParams::from_grads(grads, &model);
                let grads_len = grads.len();

                // per-step learning rate from the schedule (warmup + cosine decay).
                // `total_batch_iterations` is the global, 0-indexed optimizer step.
                let lr = config.lr.get_lr(total_batch_iterations);

                // tensorboard logging
                {
                    let mut log_write: HashMap<String, f32> = HashMap::new();
                    log_write.insert("loss".into(), f32_loss);
                    log_write.insert("acc".into(), acc_perc);
                    // active/transition-only accuracy (skip when undefined this step).
                    if acc_active_perc.is_finite() {
                        log_write.insert("acc_active".into(), acc_active_perc);
                    }
                    log_write.insert("lr".into(), lr as f32);
                    // AE per-tick code-distribution peakedness (soft↔hard probe).
                    log_write.insert("probs_ppl".into(), probs_ppl);
                    log_write.insert("probs_top1".into(), probs_top1);
                    log_writer.add_scalars("metrics", &log_write, total_batch_iterations);
                    // note: tensorboard flush may be delayed
                }

                // structured loss / iteration-speed metrics (burn-mamba style).
                metric_meta.iteration = Some(total_batch_iterations + 1);
                metric_meta.lr = Some(lr);
                metric_meta.progress.items_processed += 1;
                metric_meta.global_progress.items_processed += 1;
                loss_metric.update(&LossInput::new(loss.clone()), &metric_meta);
                iter_speed_metric.update(&(), &metric_meta);
                log::info!(
                    "e {epoch}/{}; it {}/{max_patch_index}; loss {:.4} (acc {acc_perc:.1}%, active {acc_active_perc:.1}%); code ppl {probs_ppl:.1}/{k} (top1 {probs_top1:.2}); lr {:.2e}; grads {grads_len}; it/s {:.2}",
                    config.num_epochs,
                    i + 1,
                    loss_metric.value().current(),
                    lr,
                    iter_speed_metric.value().current(),
                );

                // Update the model using the optimizer.
                use burn::optim::Optimizer;
                model = optim.step(lr, model, grads);

                // Periodically checkpoint model + optimizer and emit a generated
                // `.mid` sample so quality can be watched over time.
                if checkpoint_timing.elapsed()
                    > std::time::Duration::from_secs(config.checkpoint_secs)
                    || epoch == initial_epoch + 1
                    || epoch == config.num_epochs
                {
                    // Save a per-step history binary, mirror it into the canonical
                    // model/optim files (latest, for resume), then prune the oldest
                    // beyond the limit (the newest, just copied, is never pruned).
                    let ckpt = format!("e{epoch}-it{total_batch_iterations}");
                    app_args.save_model_as(&format!("model-{ckpt}"), &model);
                    app_args.save_optim_as(&format!("optim-{ckpt}"), &optim);
                    app_args.save_step(total_batch_iterations);
                    app_args.update_canonical(&ckpt);
                    app_args.prune_checkpoints(config.checkpoint_history_limit);

                    let gen_config = GenerationConfig::new(
                        model_config.clone(),
                        ae_config.clone(),
                        String::new(),
                        String::new(),
                        config.note_sequence_config.clone(),
                        config.outer_io.clone(),
                    )
                    .with_batch_size(1)
                    .with_max_steps(config.sample_max_steps)
                    .with_items(1)
                    .with_seed(config.seed);
                    let sample_dir = app_args.artifacts_path.join(format!(
                        "{}sample-e{epoch}-it{total_batch_iterations}",
                        app_args.prefix()
                    ));
                    // Teacher-forcing seed: the song's first `sample_seed_ticks` real
                    // ticks (`[null, instrument, song0, …]` by construction) prime the
                    // AR before it free-runs, matching how it was fed during training.
                    // The fixed `sample_song_path` song when set, else the first song
                    // captured from the stream (both stable across checkpoints); the
                    // `mini_epochs[0]` arm is an unreachable safety net (the capture above
                    // always ran by the first checkpoint).
                    let seed_song = sample_mini_epoch.as_ref().unwrap_or(&mini_epochs[0]);
                    let seed_patches: Vec<Tensor<3>> = (0..config
                        .sample_seed_ticks
                        .min(seed_song.channels[0].len()))
                        .map(|j| {
                            seed_song.single_patch_to_tensor(j, &config.outer_io, &inference_device)
                        })
                        .collect();
                    crate::auto_regressive::generation::generate_songs(
                        &ae_model.encoder,
                        &ae_model.codebook,
                        &ae_model.decoder,
                        &model.valid(),
                        &gen_config,
                        &inference_device,
                        &seed_patches,
                        &sample_dir,
                        &mut rng,
                    );
                    log::info!("e: {epoch}; checkpoint + generated sample saved to {sample_dir:?}");
                    checkpoint_timing = tokio::time::Instant::now();

                    // Graceful finalize for the RAM-leak mitigation: now that a fresh
                    // checkpoint (model/optim/step) is on disk, exit if this process has
                    // run past its wall-clock cap. The outer `while` loop relaunches and
                    // resumes seamlessly from the just-saved state.
                    if let Some(limit) = config.max_runtime_secs {
                        let elapsed = train_start.elapsed().as_secs();
                        if elapsed >= limit {
                            log::info!(
                                "max_runtime_secs reached ({elapsed}s ≥ {limit}s) at e {epoch}/it {total_batch_iterations} — finalizing for restart",
                            );
                            break 'outer;
                        }
                    }
                }
                total_batch_iterations += 1;

                drop(loss);

                if cleanup_timing.elapsed() > std::time::Duration::from_secs(30) {
                    cleanup_timing = tokio::time::Instant::now();
                    // let () = AutoB::graph_cleanup();
                    // let () = AutoB::sync(&train_device);
                    // let () = AutoB::memory_cleanup(&train_device);
                    log_writer.flush(); // ensure the tensorboard log is sometimes flushed
                }
            }
            drop(caches);
            mini_epochs.clear();
            // log::debug!("e: {epoch}; end of epoch");
        }
        log::info!("finished training");

        ()
    });
    // the data workers loop forever; stop them now that training has finished.
    midi_reader_handle.abort();
    mini_epoch_builder_handle.abort();

    Ok(())
}
