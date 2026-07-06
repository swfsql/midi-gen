use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::ChannelsNotes;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::train::{
    midi_reader_worker, smf_to_channels_notes,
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

/// One song's V2-aligned AR training data (host-side; uploaded to the train device by the
/// caller). See [`build_aligned_ar_song`]. All per-tick arrays are over the shared GLOBAL
/// grid (`t_global` ticks); the feature/channel order is channel-major, matching the AR
/// model's `[b, t, 16·]` layout.
pub(crate) struct AlignedArSong {
    pub(crate) t_global: usize,
    /// `[t_global * 16 * latent]` — the AR input `z` (channel-major per tick).
    pub(crate) z: Vec<f32>,
    /// `[t_global * 16 * k]` — the AR target soft code distribution (channel-major).
    pub(crate) probs: Vec<f32>,
    /// `[t_global]` — the musical-step index of each global tick (the frozen clock value).
    pub(crate) clock_positions: Vec<usize>,
    /// `[t_global * 16]` — 1.0 where the channel bears a note at that global tick.
    pub(crate) active: Vec<f32>,
    /// `[t_global * 16]` — 1.0 where the channel's content changed vs the previous global
    /// tick (a serialize step; a freeze tick repeats the settled state ⇒ no transition).
    pub(crate) transition: Vec<f32>,
}

/// Segment a lane's **expanded** stream into musical steps: each step is the run
/// `[stack_bit=false, stack_bit=true…]` starting at a non-frozen tick. Returns
/// `(start, len)` per step; `len` = `cᵢ(s)` (the number of serialized changes).
pub(crate) fn segment_steps(expanded: &[crate::auto_encoder::note_sequence::SingleTickNotes]) -> Vec<(usize, usize)> {
    let mut steps = Vec::new();
    let mut i = 0;
    while i < expanded.len() {
        let start = i;
        // look-ahead stack bit: a step is a run of "more coming" (bit=1) ticks terminated
        // by the settled/last tick (bit=0). A normal single tick has bit=0 (a 1-tick step).
        while i < expanded.len() && expanded[i].stack_bit {
            i += 1;
        }
        if i < expanded.len() {
            i += 1; // consume the settled (bit=0) tick that ends the step
        }
        steps.push((start, i - start));
    }
    steps
}

/// Encode one lane's expanded tick stream through the AE (encoder → codebook), returning
/// host `(z [len*latent], probs [len*k])` row-major. In-distribution (the same stacked
/// stream training/recon use); the AE clock is frozen across stacks via `stack_bit`.
fn encode_lane_z_probs(
    ticks: &[crate::auto_encoder::note_sequence::SingleTickNotes],
    encoder: &Encoder,
    codebook: &Codebook,
    ae_config: &SoftVqVaeConfig,
    outer_io: &OuterConfig,
    device: &Device,
) -> (Vec<f32>, Vec<f32>) {
    let mut z_host: Vec<f32> = Vec::new();
    let mut probs_host: Vec<f32> = Vec::new();
    if ticks.is_empty() {
        return (z_host, probs_host);
    }
    let mut enc_caches: Mamba3Caches = cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
        ae_config.encoder.n_layer,
        1,
        ae_config.encoder.mamba_block.clone(),
    )
    .init(device)
    .into();
    let mut clock_cursor = crate::auto_encoder::clock::ClockCursor::default();
    let clock_enabled = ae_config.common.clock.enabled;
    let periods = &ae_config.common.clock.periods;
    // decode in bounded windows (truncated BPTT; caches carry) to cap VRAM.
    const CHUNK: usize = 256;
    for chunk in ticks.chunks(CHUNK) {
        let ts: Vec<Tensor<1>> = chunk.iter().map(|t| t.to_tensor(device, outer_io)).collect();
        let ipatch: Tensor<3> = Tensor::stack::<2>(ts, 0).unsqueeze_dim::<3>(0); // [1, len, io]
        let clock_3: Option<Tensor<3>> = clock_enabled.then(|| {
            let positions = clock_cursor.positions_ticks(chunk);
            crate::auto_encoder::clock::clock_signals(periods, &positions, device)
        });
        let (z_hat, enc_): (Tensor<3>, Mamba3Caches) = encoder
            .forward_with_caches(crate::auto_encoder::clock::cat_clock3(ipatch, &clock_3), enc_caches);
        enc_caches = enc_;
        let (probs, z): (Tensor<3>, Tensor<3>) = codebook.forward(z_hat);
        z_host.extend(z.into_data().iter::<f32>());
        probs_host.extend(probs.into_data().iter::<f32>());
    }
    (z_host, probs_host)
}

/// Build one song's globally-aligned AR training data (§6 of the V2 plan). For each lane
/// the raw musical-step notes are stack-**expanded** and encoded in-distribution; the 16
/// ragged lanes are then aligned onto a shared grid where musical step `s` spans
/// `D(s) = max(1, maxᵢ cᵢ(s))` ticks: lane `i` lays down its `cᵢ(s)` change-tick z/probs,
/// then **freezes** (repeats its settled z/probs) for `D(s) − cᵢ(s)` ticks — so a frozen
/// lane is literally static (same z, same target code). Only the first `needed_global_ticks`
/// of the grid are built + encoded (a curriculum prefix; bounds the encode cost).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_aligned_ar_song(
    song: &ChannelsNotes,
    encoder: &Encoder,
    codebook: &Codebook,
    ae_config: &SoftVqVaeConfig,
    outer_io: &OuterConfig,
    latent_dim: usize,
    k: usize,
    needed_global_ticks: usize,
    device: &Device,
) -> AlignedArSong {
    // 1. expand + segment every lane (cheap, host-side).
    let expanded: Vec<Vec<crate::auto_encoder::note_sequence::SingleTickNotes>> = (0..16)
        .map(|c| crate::auto_encoder::note_sequence::expand_lane(&song.channels[c].notes, outer_io))
        .collect();
    let steps: Vec<Vec<(usize, usize)>> = expanded.iter().map(|e| segment_steps(e)).collect();
    let n_steps = steps[0].len();
    for c in 1..16 {
        assert_eq!(n_steps, steps[c].len(), "lanes disagree on musical-step count");
    }

    // 2. how many musical steps fit in the requested global-tick prefix.
    let d_of = |s: usize| -> usize { (0..16).map(|c| steps[c][s].1).max().unwrap_or(1).max(1) };
    let mut needed_steps = 0usize;
    let mut acc = 0usize;
    while needed_steps < n_steps && acc < needed_global_ticks {
        acc += d_of(needed_steps);
        needed_steps += 1;
    }

    // 3. encode each lane's expanded prefix (up to the step boundary covering the prefix).
    let mut lane_z: Vec<Vec<f32>> = Vec::with_capacity(16);
    let mut lane_probs: Vec<Vec<f32>> = Vec::with_capacity(16);
    for c in 0..16 {
        let end = if needed_steps == 0 {
            0
        } else {
            let (s, l) = steps[c][needed_steps - 1];
            s + l
        };
        let (z, p) = encode_lane_z_probs(&expanded[c][0..end], encoder, codebook, ae_config, outer_io, device);
        lane_z.push(z);
        lane_probs.push(p);
    }

    // 4. build the global grid (z-level; freeze = repeat the settled local index).
    let mut z: Vec<f32> = Vec::new();
    let mut probs: Vec<f32> = Vec::new();
    let mut clock_positions: Vec<usize> = Vec::new();
    let mut active: Vec<f32> = Vec::new();
    let mut transition: Vec<f32> = Vec::new();
    // previous global tick's local index per channel (for the transition flag).
    let mut prev_local: [Option<usize>; 16] = [None; 16];
    for s in 0..needed_steps {
        let d = d_of(s);
        for dd in 0..d {
            clock_positions.push(s);
            for c in 0..16 {
                let (start, len) = steps[c][s];
                let local = if dd < len { start + dd } else { start + len - 1 }; // freeze=settled
                z.extend_from_slice(&lane_z[c][local * latent_dim..(local + 1) * latent_dim]);
                probs.extend_from_slice(&lane_probs[c][local * k..(local + 1) * k]);
                let tick = &expanded[c][local];
                active.push(if tick.has_any_note() { 1. } else { 0. });
                let trans = match prev_local[c] {
                    Some(p) => !tick.same_content(&expanded[c][p]),
                    None => false, // first global tick: no transition (not a target tick)
                };
                transition.push(if trans { 1. } else { 0. });
                prev_local[c] = Some(local);
            }
        }
    }
    let t_global = clock_positions.len();
    AlignedArSong {
        t_global,
        z,
        probs,
        clock_positions,
        active,
        transition,
    }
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
    // V2 generation seed: the RAW musical-step `ChannelsNotes` (the seed patches are the
    // aligned-grid leading ticks, built by `build_aligned_seed_patches` at sample time).
    let sample_channels: Option<ChannelsNotes> = config.sample_song_path.as_ref().map(|p| {
        let bytes = std::fs::read(p).unwrap_or_else(|e| panic!("sample_song_path {p:?}: {e}"));
        let smf = Smf::parse(&bytes)
            .unwrap_or_else(|e| panic!("sample_song_path {p:?}: parse failed: {e}"))
            .make_static();
        log::info!("using fixed generation seed song: {p}");
        smf_to_channels_notes(smf, &config.note_sequence_config, &config.outer_io, true)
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
    // V2: the AR consumes the RAW musical-step `ChannelsNotes` directly and does its own
    // per-lane stack expansion + global alignment (`build_aligned_ar_song`) — no
    // `mini_epoch_builder_worker` (which prepends the pre-stack null/instrument lead-in the
    // V2 AE never sees).

    let () = tokio::task::block_in_place(move || {
        let mut rng = rng;
        // Mutable so the first streamed song can be captured into it when no fixed
        // `sample_song_path` was given (mirrors the AE's stable held-out sample).
        let mut sample_channels = sample_channels;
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
        // Tie the shared code readout to the AE codebook (frozen weight, trainable
        // bias). Re-applied after EVERY load — the codebook is fixed for the run, so
        // this is idempotent and guarantees the freeze survives checkpoint round-trips.
        // The plain inference-device tensor is passed as-is; the tie re-creates it on
        // the model's (checkpointing autodiff) device itself.
        if model_config.tie_code_unembed {
            model = model.tie_code_unembed(codebook_model.codebook.val());
        }
        log::info!("Number of parameters: {}", model.num_params());
        // NOTE: the optimizer is loaded against the post-tie model — the tie re-mints
        // the tied weight's ParamId, but that param is frozen (never optimizer-tracked),
        // so pruning against the post-tie live-id set drops nothing that matters.
        let mut optim = app_args.load_or_save_optim(&config.optimizer, &model);

        let mut loss_metric = LossMetric::new();
        let mut iter_speed_metric = IterationSpeedMetric::new();
        let mut metric_meta = MetricMetadata {
            progress: Progress::new(0, 1, None),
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
        // V2 AR aligns each song's 16 lanes onto its own global grid (ragged t_global),
        // so batching different-length songs is not supported — process one song per epoch.
        assert_eq!(
            1, config.batch_size,
            "the V2 AR global-grid alignment requires batch_size == 1"
        );
        let mut songs: Vec<ChannelsNotes> = Vec::with_capacity(config.batch_size);
        log::info!("starting training loop");
        'outer: while let Ok(channels_notes) =
            tokio::runtime::Handle::current().block_on(async { songs_rx.recv().await })
        {
            // Capture the first streamed song as the fixed generation seed when no
            // `sample_song_path` was configured, so every checkpoint's sample is
            // teacher-forced from the SAME song (stable across checkpoints).
            if sample_channels.is_none() {
                sample_channels = Some(channels_notes.clone());
            }

            // Buffer `batch_size` songs before processing.
            songs.push(channels_notes);
            if songs.len() < config.batch_size {
                if epoch == 0 {
                    log::info!("added song");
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
            assert_eq!(
                1, config.outer_io.patch_dim,
                "the AR assumes a per-tick auto-encoder (outer patch_dim == 1)"
            );
            let latent_dim = config.outer_io.latent_dim;
            let k = model_config.inner_io.codebook_size;
            let ar_clock_enabled = model_config.clock.enabled;

            // Build this song's globally-aligned AR grid ONCE (§6): each lane's raw
            // musical-step notes are stack-expanded + encoded IN-DISTRIBUTION, then the 16
            // ragged lanes are aligned onto a shared grid where step `s` spans
            // `D(s)=max_i c_i(s)` ticks; a lane serializes its `c_i` changes then FREEZES
            // (repeat-z + repeat target code). Only the curriculum prefix is built/encoded.
            let needed_global = config.max_consecutive_inner_patches * config.inner_patch_dim;
            let aligned = build_aligned_ar_song(
                &songs[0],
                encoder_model,
                codebook_model,
                &ae_config,
                &config.outer_io,
                latent_dim,
                k,
                needed_global,
                &inference_device,
            );
            let t_global = aligned.t_global;
            assert_eq!(16 * latent_dim, model_config.inner_io.io_dim());
            assert_eq!(16 * k, model_config.inner_io.early_output_dim());
            // AR input `z` + target `probs` uploaded to the autodiff device once. The host
            // data is f32; `.cast` to the working dtype (no-op for the f32 default; F16
            // under `dev-f16`) so it matches the model params.
            let z_full: Tensor<3> = Tensor::<3>::from_data(
                burn::tensor::TensorData::new(aligned.z, [1, t_global, 16 * latent_dim]),
                &train_device,
            )
            .cast(crate::PRECISION_D_TYPE);
            let probs_full: Tensor<3> = Tensor::<3>::from_data(
                burn::tensor::TensorData::new(aligned.probs, [1, t_global, 16 * k]),
                &train_device,
            )
            .cast(crate::PRECISION_D_TYPE);
            // active / transition (loss-weight + metric source), inner device `[1, t, 16]`.
            let active_full: Tensor<3> = Tensor::<3>::from_data(
                burn::tensor::TensorData::new(aligned.active, [1, t_global, 16]),
                &inference_device,
            )
            .cast(crate::PRECISION_D_TYPE);
            let transition_full: Tensor<3> = Tensor::<3>::from_data(
                burn::tensor::TensorData::new(aligned.transition, [1, t_global, 16]),
                &inference_device,
            )
            .cast(crate::PRECISION_D_TYPE);
            // AR clock: one value per global tick (= its musical-step index, frozen across
            // the step's span); narrowed per inner-patch window below.
            let ar_clock_full: Option<Tensor<3>> = ar_clock_enabled.then(|| {
                crate::auto_encoder::clock::clock_signals(
                    &model_config.clock.periods,
                    &aligned.clock_positions,
                    &train_device,
                )
            });

            let mut max_patch_index = 1;
            for i in 0.. {
                if i + 1 > max_patch_index
                    || (i + 1) * config.inner_patch_dim > t_global
                    || i >= config.max_consecutive_inner_patches
                {
                    break;
                }
                // slice this inner-patch window from the pre-built aligned grid.
                let t = config.inner_patch_dim;
                let start = i * t;
                let patch_latents: Tensor<3> = z_full.clone().narrow(1, start, t); // [1, t, 16*latent]
                let target_probs: Tensor<3> = probs_full.clone().narrow(1, start, t); // [1, t, 16*K]
                let ar_clock: Option<Tensor<3>> =
                    ar_clock_full.clone().map(|c| c.narrow(1, start, t));

                // Peakedness probe of the AE per-tick code distribution (soft↔hard): `ppl`
                // = effective codes per tick (1 = one-hot/hard, K = uniform/diffuse),
                // `top1` = mean mass on the top code. Read off an inner copy of THIS
                // window's target `probs` (silent ticks dominate ⇒ biased toward hard, so a
                // diffuse reading is a strong soft signal). Includes the frozen (repeated)
                // ticks, which are as peaked as their settled code.
                let (probs_entropy, probs_top1) = {
                    let p = target_probs.clone().inner().reshape([t * 16, k]);
                    let eps = 1e-9f32;
                    let h = -(p.clone() * (p.clone() + eps).log()).sum_dim(1);
                    let [d_h, d_top1]: [burn::tensor::TensorData; 2] =
                        burn::tensor::Transaction::default()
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
                // changed nor a transition, so it keeps weight 1.0.
                let act_t = active_full.clone().narrow(1, start + 1, t - 1); // [1, t-1, 16]
                let trans_t = transition_full.clone().narrow(1, start + 1, t - 1);
                let loss_weight: Option<Tensor<3>> = if config.active_channel_loss_weight == 1.0
                    && config.transition_loss_weight == 1.0
                {
                    None
                } else {
                    // (active?acw:1) * (transition?tw:1), built inner then moved to train.
                    let w = (act_t.clone() * (config.active_channel_loss_weight - 1.0) + 1.0)
                        * (trans_t.clone() * (config.transition_loss_weight - 1.0) + 1.0);
                    Some(Tensor::from_data(w.into_data(), &train_device))
                };

                // Active-or-transition mask (metric-only, inner device) for the KL-
                // normalized active accuracy: `1.0` where the channel-tick bears a note OR
                // its content changed. Both are 0/1, so `min(sum,1)` is the OR.
                let active_mask: Tensor<3> = (act_t + trans_t).clamp(0.0, 1.0); // [1, t-1, 16]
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

                if epoch == 1 {
                    log::info!("forward training (first epoch)");
                }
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
                let _grads_len = grads.len();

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
                loss_metric.update(&LossInput::new(loss.clone()), &metric_meta);
                iter_speed_metric.update(&(), &metric_meta);
                log::info!(
                    "e {epoch}/{}; it {}/{max_patch_index}; loss {:0>7.4} (acc {acc_perc:0>5.1}%, active {acc_active_perc:0>5.1}%); code ppl {probs_ppl:0>5.1}/{k} (top1 {probs_top1:0>5.2}); lr {:.2e}",
                    config.num_epochs,
                    i + 1,
                    loss_metric.value().current(),
                    lr,
                );

                // Update the model using the optimizer.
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
                    // V2 teacher-forcing seed: the first `sample_seed_ticks` of the seed
                    // song's globally-aligned grid (instrument-establishment + opening),
                    // priming the AR exactly as it was fed during training before it
                    // free-runs. The fixed `sample_song_path` song when set, else the first
                    // streamed song (both stable across checkpoints; set by the first
                    // checkpoint via the capture above).
                    let seed_song = sample_channels
                        .as_ref()
                        .expect("generation seed song must be set by the first checkpoint");
                    let seed_patches: Vec<Tensor<3>> =
                        crate::auto_regressive::generation::build_aligned_seed_patches(
                            seed_song,
                            &config.outer_io,
                            config.sample_seed_ticks,
                            &inference_device,
                        );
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
            songs.clear();
            // log::debug!("e: {epoch}; end of epoch");
        }
        log::info!("finished training");

        ()
    });
    // the data workers loop forever; stop them now that training has finished.
    midi_reader_handle.abort();

    Ok(())
}

#[cfg(test)]
mod tests;
