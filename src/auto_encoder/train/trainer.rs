//! The AE training loop, decomposed.
//!
//! [`run_training`] (called from `train()` inside `block_in_place`) builds an immutable
//! [`Env`] (configs, devices, clocks, synthetic-phase inputs, artifact paths, the fixed
//! sample song) and a mutable [`TrainerState`] (optimizer, counters, phase gates,
//! TensorBoard writers, the lane-score/catalog machinery and the hunter channel), then
//! drives [`Env::run_epoch`] until completion or the `max_runtime_secs` finalize. The
//! model itself is threaded **by value** through every method (burn's `optim.step`
//! consumes and returns it), never stored.
//!
//! Epoch shape (unchanged from the monolithic `train()`):
//! synthetic phases (set → wide-silence → set → deep-silence → set, each probe-gated) →
//! one hunted lane-batch of `max_consecutive_patches` windows → instrument change-phase
//! → cadenced checkpoint (pre-save phase top-ups, save/prune, sample reconstruction,
//! optional sweep, score/catalog persistence, runtime-cap check).

use crate::auto_encoder::SoftVqVaeConfig;
use crate::auto_encoder::SoftVqVaeModel;
use crate::auto_encoder::auto_encoder::RegressionOutputVae;
use crate::auto_encoder::lane_score::{LaneCatalog, LaneId, LaneScores};
use crate::auto_encoder::note_sequence::{ChannelsNotes, SingleTickNotes};
use crate::cli::AppArgs;
use crate::train_harness::{self, EpochOutcome};
use crate::utils::cache::unset_grad_and_detach;
use crate::utils::sanity::sanity as san;
use burn::module::AutodiffModule;
use burn::prelude::*;
use burn::{
    data::dataloader::Progress,
    optim::ModuleOptimizer,
    train::metric::{IterationSpeedMetric, LossInput, LossMetric, Metric, MetricMetadata, Numeric},
};
use burn_mamba::prelude::*;
use midly::Smf;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tensorboard_rs::summary_writer::SummaryWriter;

use super::TrainingConfig;
use super::data::{NotesPatch, smf_to_channels_notes};
use super::phases::*;

/// Run one forward-only lane sweep against the current (valid) model and log its
/// `lane_sweep_*` ceiling/score percentiles to TensorBoard. Shared by the startup sweep
/// and the optional per-checkpoint sweep so both behave identically. Merges into `scores`
/// and `catalog` but does NOT persist them — the caller decides when/whether to save.
/// `log_step` is the TensorBoard x-axis (optimizer steps, matching every other chart);
/// `lanes_trained` is the recency clock (`epoch × batch_size`) stamped into
/// newly-swept lanes' `last_seen_step`.
#[allow(clippy::too_many_arguments)]
fn run_lane_sweep(
    model_v: &SoftVqVaeModel,
    model_config: &SoftVqVaeConfig,
    config: &TrainingConfig,
    valid_device: &Device,
    scores: &Mutex<LaneScores>,
    catalog: &mut LaneCatalog,
    log_acc_writer: &mut SummaryWriter,
    log_step: usize,
    lanes_trained: usize,
) {
    let scope = config
        .lane_sweep_limit
        .map(|n| format!("{n} songs"))
        .unwrap_or_else(|| "the whole corpus".into());
    log::info!(
        "lane sweep: scoring {scope} (forward-only, batch {}, seed {})",
        config.lane_sweep_batch_size,
        config.lane_sweep_seed,
    );
    let n_lanes = crate::auto_encoder::lane_hunter::sweep_lanes(
        model_v,
        model_config,
        &config.note_sequence_config,
        &config.outer_io,
        valid_device,
        crate::MIDI_FILES_PATTERN,
        config.max_consecutive_patches,
        config.lane_sweep_batch_size,
        config.lane_sweep_limit,
        config.lane_sweep_seed,
        scores,
        catalog,
        lanes_trained,
    )
    .expect("lane sweep failed");

    let qs = [0.50, 0.90, 0.95, 0.99, 1.0];
    let labels = ["p50", "p90", "p95", "p99", "max"];
    // Snapshot the percentiles/means under a single brief lock (the heavy sweep already ran
    // lock-free above).
    let (loss_pcts, score_pcts, mean_loss, mean_score) = {
        let scores = scores.lock().expect("lane scores mutex poisoned");
        (
            scores.mean_loss_percentiles(&qs),
            scores.score_percentiles(&qs),
            scores.mean_loss(),
            scores.mean_score(),
        )
    };
    let mut ceil_w: HashMap<String, f32> = HashMap::new();
    for (l, v) in labels.iter().zip(loss_pcts.iter()) {
        ceil_w.insert((*l).to_string(), *v);
    }
    ceil_w.insert("mean".into(), mean_loss);
    ceil_w.insert("lanes".into(), n_lanes as f32);
    log_acc_writer.add_scalars("lane_sweep_ceiling", &ceil_w, log_step);
    let mut score_w: HashMap<String, f32> = HashMap::new();
    for (l, v) in labels.iter().zip(score_pcts.iter()) {
        score_w.insert((*l).to_string(), *v);
    }
    score_w.insert("mean".into(), mean_score);
    log_acc_writer.add_scalars("lane_sweep_score", &score_w, log_step);
    log_acc_writer.flush();
    log::info!(
        "lane sweep done: {n_lanes} lanes scored; ceiling(mean-loss) p50/p95/p99/max = {:0>6.3}/{:0>6.3}/{:0>6.3}/{:0>6.3}, mean {:0>6.3}",
        loss_pcts[0],
        loss_pcts[2],
        loss_pcts[3],
        loss_pcts[4],
        mean_loss,
    );
}

/// Log the corpus-wide **training frontier**: the average, over every catalogued lane, of
/// how far training has reached into the lane (`reached / max_iters`, where `max_iters =
/// min(len, max_consecutive_patches)`; never-trained lanes count as 0). `100%` ⇒ every lane
/// is trained to its last reachable patch. Called whenever the catalogs are (re)built —
/// startup and each checkpoint. Needs the FULL catalog (built up front) to be meaningful, so
/// the denominator is the whole corpus rather than only the lanes seen so far.
fn log_frontier(
    catalog: &LaneCatalog,
    scores: &LaneScores,
    max_consecutive_patches: usize,
    writer: &mut SummaryWriter,
    step: usize,
) {
    let (sum, n) = catalog.frontier_sum(scores, max_consecutive_patches);
    if n == 0 {
        return;
    }
    let avg_pct = 100.0 * sum / n as f32;
    let mut w: HashMap<String, f32> = HashMap::new();
    w.insert("avg_pct".into(), avg_pct);
    writer.add_scalars("frontier", &w, step);
    writer.flush();
    log::info!("frontier: avg {avg_pct:0>5.1}% trained-depth over {n} catalogued lanes");
}

/// How one epoch left the run.
/// Per-phase skip schedulers (persist across epochs). One per call site so the
/// set→silence→set repair chain stays coherent: a healthy phase backs off on its
/// own cadence, and an earlier phase running forces the later ones to re-probe.
struct Gates {
    set_pre_silence: PhaseGate,
    wide_silence: PhaseGate,
    set_pre_deep: PhaseGate,
    deep_silence: PhaseGate,
    set_pre_main: PhaseGate,
}

impl Gates {
    fn new(max_skip: usize) -> Self {
        Self {
            set_pre_silence: PhaseGate::new(max_skip),
            wide_silence: PhaseGate::new(max_skip),
            set_pre_deep: PhaseGate::new(max_skip),
            deep_silence: PhaseGate::new(max_skip),
            set_pre_main: PhaseGate::new(max_skip),
        }
    }
}

/// Immutable run environment: everything the epoch methods read but never write.
/// Built once per process in [`Env::new`]; the mutable counterpart is
/// [`TrainerState`]. Keeping the two apart lets every method borrow `&Env` and
/// `&mut TrainerState` simultaneously without field-borrow gymnastics.
pub(super) struct Env<'a> {
    config: &'a TrainingConfig,
    model_config: &'a SoftVqVaeConfig,
    app_args: &'a AppArgs,
    /// Autodiff device (the training steps).
    train_device: Device,
    /// Inner, non-autodiff device (forward-only probes, sweeps, reconstruction).
    valid_device: Device,
    /// Flex/CPU device data tensors are built on before transfer to `train_device`.
    data_device: Device,
    /// AE positional clock (default-disabled ⇒ every clock tensor is `None` and the
    /// model is byte-identical to a no-clock build). See the clock setup comment in
    /// [`Env::new`].
    clock_enabled: bool,
    clock_periods: Vec<usize>,
    clock_step0_train: Option<Tensor<2>>,
    clock_zeros_train: Option<Tensor<2>>,
    clock_step0_valid: Option<Tensor<2>>,
    clock_zeros_valid: Option<Tensor<2>>,
    /// Constant inputs for the synthetic instrument phases, on the autodiff train
    /// device: the null tick `[1, io_dim]` and the all-instruments batch
    /// `[instrument_bins, io_dim]` (row 0 = no-instrument). `None` when both
    /// consumers are disabled. See the build comment in [`Env::new`].
    set_phase_inputs: Option<(Tensor<2>, Tensor<2>)>,
    /// Same inputs on the non-autodiff valid device (cheap health probes).
    set_phase_inputs_valid: Option<(Tensor<2>, Tensor<2>)>,
    /// Per-lane loss scores CSV (survives the periodic restart).
    lane_scores_path: PathBuf,
    /// Lane-catalog CSV (the lane universe; survives the restart).
    lane_catalog_path: PathBuf,
    /// A held-out full song (all 16 channels), reconstructed at each checkpoint. The
    /// hunter doesn't stream songs, so `sample_song_path` is REQUIRED: it's loaded
    /// once here (fixed & comparable across runs); there's no "first streamed song"
    /// fallback any more.
    sample_channels: ChannelsNotes,
}

impl<'a> Env<'a> {
    pub(super) fn new(
        config: &'a TrainingConfig,
        model_config: &'a SoftVqVaeConfig,
        app_args: &'a AppArgs,
        train_device: Device,
        data_device: Device,
    ) -> Self {
        let valid_device = train_device.clone().inner();

        // Per-lane loss "ceiling" tracker file, keyed canonically by `(song, channel)`.
        // Loaded from (and saved to) `lane_scores.csv` so the accumulation survives the
        // periodic restart. The catalog persists next to it.
        let lane_scores_path = app_args.artifacts_path.join(format!(
            "{}{}",
            app_args.prefix(),
            crate::cli::LANE_SCORES_FILE
        ));
        let lane_catalog_path = app_args.artifacts_path.join(format!(
            "{}{}",
            app_args.prefix(),
            crate::cli::LANE_CATALOG_FILE
        ));

        // The held-out reconstruction sample (see the field doc).
        let sample_channels = if let Some(sample_path) = &config.run.sample_song_path {
            let bytes = std::fs::read(sample_path)
                .unwrap_or_else(|e| panic!("sample_song_path {sample_path:?}: {e}"));
            let smf = Smf::parse(&bytes)
                .unwrap_or_else(|e| panic!("sample_song_path {sample_path:?}: parse failed: {e}"))
                .make_static();
            // Match the AE reader's channel convention (unsorted, like the streamed
            // samples) so the fixed sample renders the same way they would. Kept as the
            // raw musical-step `ChannelsNotes`: `reconstruct_song` stack-expands each lane
            // itself (exactly as training), so no `from_single_song` lead-in is prepended.
            let channels_notes =
                smf_to_channels_notes(smf, &config.note_sequence_config, &config.outer_io, false);
            log::info!("using fixed reconstruction sample song: {sample_path}");
            channels_notes
        } else {
            panic!(
                "AE training requires `sample_song_path` (the held-out reconstruction sample): \
                 the uniform-loader fallback that captured the first streamed song was removed \
                 when the lane hunter became the sole loader"
            );
        };

        // ===== (b) synthetic instrument "set"-phase — constant inputs =====
        //
        // Built once and reused: single-tick (rank-2) inputs for the recurrent `step`
        // path — the null tick `[1, io_dim]` and the all-instruments batch
        // `[instrument_bins, io_dim]` (the null tick's all-rest note encoding paired
        // with the `instrument_bins`-way identity, one row per instrument index, row 0 =
        // no-instrument). Shared by the (b) set-phase AND the (d1) wide-silence phase
        // (same null + all-instruments eye), so build them when *either* is enabled;
        // `None` when both consumers are disabled. The CPU (non-autodiff) tensor data is
        // built once and then materialized on both the autodiff `train_device` (the
        // gradient phases) and the `valid_device` (the forward-only health probes).
        let set_phase_inputs_data = if config.instrument_pretrain_max_iters > 0
            || (config.wide_silence_phase && config.wide_silence_phase_max_iters > 0)
        {
            let n_instr = config.outer_io.instrument_bins;
            let io_dim = config.outer_io.io_dim();
            let note_width = io_dim - n_instr;

            let null_vec: Tensor<1> =
                SingleTickNotes::new(&config.outer_io).to_tensor(&data_device, &config.outer_io);
            let null_input_cpu = null_vec.clone().reshape([1, io_dim]);
            let notes_part = null_vec.narrow(0, 0, note_width); // [note_width]
            let notes_b = notes_part.unsqueeze_dim::<2>(0).repeat_dim(0, n_instr); // [n_instr, note_width]
            let instr_eye: Tensor<2> = Tensor::eye(n_instr, &data_device);
            let instr_eye = instr_eye.cast(notes_b.dtype()); // [n_instr, n_instr]
            let instr_input_cpu = Tensor::cat(vec![notes_b, instr_eye], 1); // [n_instr, io_dim]

            // `data_device` is flex/CPU (non-autodiff), so `into_data` is allowed here.
            Some((null_input_cpu.into_data(), instr_input_cpu.into_data()))
        } else {
            None
        };
        // Inputs on the autodiff train device (gradient phases).
        let set_phase_inputs: Option<(Tensor<2>, Tensor<2>)> =
            set_phase_inputs_data.as_ref().map(|(null, instr)| {
                (
                    Tensor::from_data(null.clone(), &train_device),
                    Tensor::from_data(instr.clone(), &train_device),
                )
            });
        // Same inputs on the non-autodiff valid device (cheap health probes).
        let set_phase_inputs_valid: Option<(Tensor<2>, Tensor<2>)> =
            set_phase_inputs_data.as_ref().map(|(null, instr)| {
                (
                    Tensor::from_data(null.clone(), &valid_device),
                    Tensor::from_data(instr.clone(), &valid_device),
                )
            });

        // ===== Positional-clock setup (AE clock; see `auto_encoder::clock`) =====
        // Default-disabled ⇒ all clocks are `None` and the model is byte-identical to a
        // no-clock build. When enabled, every encoder/decoder call must feed a
        // width-correct clock. The synthetic instrument/silence phases are
        // position-agnostic lead-in/hold ticks, so they take the phase-0 (lead-in) clock;
        // the main note path advances a per-lane `ClockCursor` (transparent null/instrument
        // ticks do not advance — matching generation's no-duration skip).
        let clock_enabled = model_config.common.clock.enabled;
        let clock_periods = model_config.common.clock.periods.clone();
        let clock_dim = model_config.common.clock.dim();
        let clock_step0_train: Option<Tensor<2>> = clock_enabled.then(|| {
            crate::auto_encoder::clock::clock_signals(&clock_periods, &[0], &train_device)
                .reshape([1, clock_dim])
        });
        let clock_step0_valid: Option<Tensor<2>> = clock_enabled.then(|| {
            crate::auto_encoder::clock::clock_signals(&clock_periods, &[0], &valid_device)
                .reshape([1, clock_dim])
        });
        // Infinite-hold clock: all-zeros. The `step_infinite` fixed point holds a tick
        // forever, so the phase sweeps every value uniformly → the marginal sin/cos is 0
        // for every period (the position-agnostic centroid, NOT phase-0 whose cos is 1).
        let clock_zeros_train: Option<Tensor<2>> =
            clock_enabled.then(|| Tensor::<2>::zeros([1, clock_dim], &train_device));
        let clock_zeros_valid: Option<Tensor<2>> =
            clock_enabled.then(|| Tensor::<2>::zeros([1, clock_dim], &valid_device));

        Self {
            config,
            model_config,
            app_args,
            train_device,
            valid_device,
            data_device,
            clock_enabled,
            clock_periods,
            clock_step0_train,
            clock_zeros_train,
            clock_step0_valid,
            clock_zeros_valid,
            set_phase_inputs,
            set_phase_inputs_valid,
            lane_scores_path,
            lane_catalog_path,
            sample_channels,
        }
    }

    /// Shared, immutable context for the synthetic instrument phases (`wide_phase_step`
    /// / `probe_wide_acc` / `run_set_phase` / `run_wide_silence_phase`). Borrows the
    /// configs, devices and clocks from this environment.
    fn phase_ctx(&self) -> PhaseCtx<'_> {
        PhaseCtx {
            config: self.config,
            model_config: self.model_config,
            train_device: &self.train_device,
            valid_device: &self.valid_device,
            clock_step0_train: &self.clock_step0_train,
            clock_zeros_train: &self.clock_zeros_train,
            clock_step0_valid: &self.clock_step0_valid,
            clock_zeros_valid: &self.clock_zeros_valid,
        }
    }
}

/// Mutable training state: everything that changes across epochs. The model itself is
/// NOT here — burn's `optim.step` consumes and returns it, so it is threaded by value
/// through the [`Env`] methods instead.
pub(super) struct TrainerState {
    optim: ModuleOptimizer,
    rng: ChaCha8Rng,
    /// 1-indexed epoch counter (incremented at the top of each epoch; resumes from the
    /// newest on-disk checkpoint).
    epoch: usize,
    /// The resumed epoch at startup; `epoch == initial_epoch + 1` marks the first epoch
    /// of THIS process (forces an initial checkpoint + the ground-truth sample emit).
    initial_epoch: usize,
    /// Global, 0-indexed optimizer step — drives the LR/tau schedules, the TensorBoard
    /// x-axis and the checkpoint names; persisted via `save_step` for resume.
    total_batch_iterations: usize,
    checkpoint_timing: tokio::time::Instant,
    cleanup_timing: tokio::time::Instant,
    /// Wall-clock start of THIS process, for the `max_runtime_secs` graceful-restart
    /// cap (the RAM-leak mitigation). Resets per process; resume state lives on disk.
    train_start: tokio::time::Instant,
    log_loss_writer: SummaryWriter,
    log_acc_writer: SummaryWriter,
    // structured metrics (loss + iteration speed), mirroring the burn-mamba examples.
    loss_metric: LossMetric,
    iter_speed_metric: IterationSpeedMetric,
    metric_meta: MetricMetadata,
    /// Shared with the background lane-prefetch worker: it locks this only across each
    /// in-memory pick, the main loop locks it for the online `record` / sweep / save /
    /// percentile reads. A `std::sync::Mutex` (no guard ever crosses an `.await`) is the
    /// right tool — the main loop runs in a sync `block_in_place` closure that can't await.
    lane_scores: Arc<Mutex<LaneScores>>,
    /// The full, name-carrying lane universe (the hunter's own copy lacks names).
    lane_catalog: LaneCatalog,
    /// Publishes the current epoch to the prefetch worker (read-ceiling + recency clock).
    shared_epoch: Arc<AtomicUsize>,
    /// Ready-to-train lane batches from the background hunter worker.
    batch_rx: async_channel::Receiver<Vec<(LaneId, Vec<NotesPatch>)>>,
    /// emit the "batch_size > 1 disables per-lane tracking" warning at most once.
    warned_lane_score_batch: bool,
    // Per-phase warmup step counters: GLOBAL — they persist across batches and
    // are never reset, so each phase pays its warmup once (early) and then runs
    // at full rate. See `set_phase_warmup_steps` / `change_phase_warmup_steps`.
    set_phase_step: usize,
    change_phase_step: usize,
    wide_silence_phase_step: usize,
    deep_silence_phase_step: usize,
    gates: Gates,
    /// Per-epoch instrument shuffle for the all-instruments phases' batch selection
    /// (when `wide_phase_max_batch` caps below `instrument_bins`). Rebuilt ONCE at the
    /// top of each epoch — not per phase iteration — and the cursor is shared by both
    /// all-instruments phases within the epoch, so successive iterations draw unique,
    /// rotating subsets. No-instrument (index 0) is added separately by
    /// `select_instr_batch`, so the pool is just `1..instrument_bins`.
    wide_instr_shuffle: Vec<usize>,
    wide_instr_cursor: usize,
    /// Set true once any synthetic phase actually runs this epoch, so the later
    /// phases re-probe (rather than blind-skip) the weights it just perturbed.
    phase_perturbed: bool,
}

impl<'a> Env<'a> {
    /// Build the mutable state: load/init the optimizer, resume the epoch/step counters
    /// from the newest checkpoint, bootstrap the lane catalog (+ optional startup sweep)
    /// and spawn the background lane-prefetch worker. `model` is only borrowed — for the
    /// optimizer shape and the sweep's forward passes.
    pub(super) fn init_state(
        &self,
        model: &SoftVqVaeModel,
        log_dir: &Path,
        rng: ChaCha8Rng,
    ) -> TrainerState {
        let config = self.config;
        let log_dir_str = log_dir.to_string_lossy().to_string();
        let log_loss_writer = SummaryWriter::new(&log_dir_str);
        let mut log_acc_writer = SummaryWriter::new(&log_dir_str);

        let optim = self.app_args.load_or_save_optim(&config.optimizer, model);

        let metric_meta = MetricMetadata {
            progress: Progress::new(0, 1, None),
            iteration: Some(0),
            lr: Some(config.run.lr.get_lr(0).into()),
        };

        // Resume counters from the newest on-disk checkpoint, if the artifacts dir
        // already holds history (the canonical model/optim were loaded above from
        // the canonical copy → that same newest checkpoint). A fresh dir starts at 0.
        let resume = train_harness::resume(self.app_args);
        let (epoch, total_batch_iterations) = (resume.epoch, resume.total_batch_iterations);
        if resume.epoch > 0 {
            log::info!(
                "resuming AE from checkpoint e{}-it{} (continuing at epoch {})",
                resume.epoch,
                resume.total_batch_iterations,
                resume.epoch + 1
            );
        }

        let lane_scores = Arc::new(Mutex::new(LaneScores::load(&self.lane_scores_path)));

        // Clear any stale completion sentinel at startup so it reflects only this run.
        train_harness::clear_sentinel(self.app_args);

        // ===== LANE CATALOG + startup LANE SWEEP (forward-only) =====
        // The lane "universe" — every non-empty `(song, channel)`, its patch length and its
        // filename — lives in `lane_catalog`. Load whatever a prior run persisted, then do a
        // PARSE-ONLY full-corpus scan so the catalog is COMPLETE before training starts (the
        // frontier metric + the hunter see the whole corpus from step 0, not lazily). The
        // scan does no forward pass — scoring stays slow-and-deferred to the sweep/training.
        let mut lane_catalog = LaneCatalog::load(&self.lane_catalog_path);
        crate::auto_encoder::lane_hunter::build_catalog(
            &config.note_sequence_config,
            &config.outer_io,
            crate::MIDI_FILES_PATTERN,
            &mut lane_catalog,
        )
        .expect("failed to build the lane catalog");
        // Echo the catalog's filenames into the score tracker so its CSV carries them too.
        lane_scores
            .lock()
            .expect("lane scores mutex poisoned")
            .merge_names(lane_catalog.names());

        // Optional startup sweep (gated by `lane_sweep_initial`): (re)score the corpus — or
        // a seeded `lane_sweep_limit` subset — on the non-autodiff `valid` backend. The
        // UNBIASED ceiling snapshot, since the during-training samples are selection-biased
        // (hunting) and stale by up to a corpus pass. Plotted under `lane_sweep_*`.
        if config.lane_sweep_initial {
            run_lane_sweep(
                &model.valid(),
                self.model_config,
                config,
                &self.valid_device,
                &lane_scores,
                &mut lane_catalog,
                &mut log_acc_writer,
                total_batch_iterations,
                epoch * config.run.batch_size,
            );
            // Persist the freshly-swept scores so the periodic restart resumes them.
            if let Err(e) = lane_scores
                .lock()
                .expect("lane scores mutex poisoned")
                .save(&self.lane_scores_path)
            {
                log::warn!(
                    "failed to save swept lane scores to {:?}: {e}",
                    self.lane_scores_path
                );
            }
        }
        // Persist the (now-complete, name-carrying) catalog so the hunter below loads the
        // full lane universe, and a restart resumes it even with the sweep off/limited.
        if let Err(e) = lane_catalog.save(&self.lane_catalog_path) {
            log::warn!(
                "failed to save lane catalog to {:?}: {e}",
                self.lane_catalog_path
            );
        }
        // Frontier snapshot now that the catalog is built (and any startup sweep is in).
        log_frontier(
            &lane_catalog,
            &lane_scores.lock().expect("lane scores mutex poisoned"),
            config.max_consecutive_patches,
            &mut log_acc_writer,
            total_batch_iterations,
        );

        // Loss-hunting lane sampler (the AE's sole lane loader): hunts high-loss lanes
        // across the corpus (`hunt_score_beta = 0` ⇒ uniform). Its lane catalog persists
        // next to the scores so a restart resumes without re-parsing.
        let lane_hunter = crate::auto_encoder::lane_hunter::LaneHunter::new(
            crate::MIDI_FILES_PATTERN,
            config.note_sequence_config.clone(),
            config.outer_io.clone(),
            config.hunt_explore_eps,
            config.hunt_score_beta,
            config.hunt_starvation_floor,
            config.hunt_recency_rate,
            config.hunt_unknown_iter_weight,
            config.hunt_song_cache,
            &self.lane_catalog_path,
        )
        .expect("failed to initialize the lane sampler");

        // Spawn the background lane-prefetch worker (design A): it owns the hunter and feeds
        // ready-to-train batches into a bounded(2) channel, so the ~200ms song parse overlaps
        // the GPU lane-train rather than stalling it. It reads the live scores (locked only per
        // pick) and the current epoch via a shared atomic, kept fresh each batch below (the
        // recency clock `epoch × batch_size` and the read-ceiling both derive from it).
        // Spawned via `Handle::current()` because we're inside `block_in_place` (which keeps
        // the runtime context); the worker runs on another runtime thread.
        let (batch_tx, batch_rx) = async_channel::bounded::<Vec<(LaneId, Vec<NotesPatch>)>>(2);
        let shared_epoch = Arc::new(AtomicUsize::new(epoch));
        // Dropping the JoinHandle detaches the worker; it exits when `batch_rx` closes.
        let _prefetch_handle =
            tokio::runtime::Handle::current().spawn(lane_hunter.prefetch_worker(
                lane_scores.clone(),
                shared_epoch.clone(),
                config.run.batch_size,
                config.max_consecutive_patches,
                config.run.seed ^ 0x1a2e_5c3d_7b9f_4e61,
                batch_tx,
            ));

        // ===== all-instruments phases: micro-batch budget (startup log) =====
        //
        // Both all-instruments phases broadcast a post-null cache to ALL `instrument_bins`
        // instruments and run two grad ticks (select + hold); done at once that holds
        // `instrument_bins * 2` (~244) single-tick caches in the autodiff graph — far
        // above the main phase's footprint and a VRAM blowout. `wide_phase_grad_accum`
        // instead micro-batches the instruments and accumulates the gradients into a
        // SINGLE optimizer step (identical update, bounded memory); the budget matches
        // the main phase's ~`batch*patch_dim*2/3` live caches, so at most
        // `batch*patch_dim/3` instruments (2 grad ticks each) per backward. The actual
        // `n`/micro-batch are recomputed inside `wide_phase_step` from the batch it is
        // handed (the full set, or a `wide_phase_max_batch`-capped subset); this is just
        // the uncapped reference for the startup log.
        let n_instr = config.outer_io.instrument_bins;
        let wide_logical_batch = match config.wide_phase_max_batch {
            None => n_instr,
            Some(x) => x.min(n_instr).max(1),
        };
        let wide_micro_batch = if config.wide_phase_grad_accum {
            ((config.run.batch_size * config.outer_io.patch_dim) / 3)
                .max(1)
                .min(wide_logical_batch)
        } else {
            wide_logical_batch
        };
        log::info!(
            "all-instruments phases: batch {wide_logical_batch}/{n_instr} instruments (max_batch {:?}), micro-batch {wide_micro_batch} per backward (grad_accum {})",
            config.wide_phase_max_batch,
            config.wide_phase_grad_accum,
        );

        TrainerState {
            optim,
            rng,
            epoch,
            initial_epoch: epoch,
            total_batch_iterations,
            checkpoint_timing: tokio::time::Instant::now(),
            cleanup_timing: tokio::time::Instant::now(),
            train_start: tokio::time::Instant::now(),
            log_loss_writer,
            log_acc_writer,
            loss_metric: LossMetric::new(),
            iter_speed_metric: IterationSpeedMetric::new(),
            metric_meta,
            lane_scores,
            lane_catalog,
            shared_epoch,
            batch_rx,
            warned_lane_score_batch: false,
            set_phase_step: 0,
            change_phase_step: 0,
            wide_silence_phase_step: 0,
            deep_silence_phase_step: 0,
            gates: Gates::new(config.phase_skip_max_epochs),
            wide_instr_shuffle: Vec::new(),
            wide_instr_cursor: 0,
            phase_perturbed: false,
        }
    }
}

impl<'a> Env<'a> {
    /// One full epoch: synthetic phases → hunted lane-batch → change-phase → cadenced
    /// checkpoint. Returns the (threaded) model and how the epoch left the run.
    pub(super) fn run_epoch(
        &self,
        st: &mut TrainerState,
        mut model: SoftVqVaeModel,
    ) -> (SoftVqVaeModel, EpochOutcome) {
        let config = self.config;
        st.epoch += 1;
        if st.epoch > config.run.num_epochs {
            // Natural completion (all epochs done) — drop the sentinel so the outer
            // restart loop stops instead of relaunching a finished run.
            train_harness::write_sentinel(self.app_args);
            return (model, EpochOutcome::Completed);
        }
        log::info!("---");

        // Fresh per-epoch instrument rotation for the all-instruments phases (see the
        // `wide_instr_shuffle` field doc) + the phase-perturbation flag.
        st.wide_instr_shuffle = (1..config.outer_io.instrument_bins).collect();
        st.wide_instr_shuffle.shuffle(&mut st.rng);
        st.wide_instr_cursor = 0;
        st.phase_perturbed = false;

        model = self.run_synthetic_phases(st, model);

        let (model, encoder_caches, decoder_caches, batch_lanes, prev_boundary) =
            self.train_lane_batch(st, model);
        let mut model = self.run_change_phase(
            st,
            model,
            encoder_caches,
            decoder_caches,
            &batch_lanes,
            prev_boundary,
        );

        // Periodically checkpoint model + optimizer and emit a
        // reconstruction sample (.mid) so quality can be watched.
        if self.checkpoint_due(st) {
            let (model_, runtime_capped) = self.run_checkpoint(st, model);
            model = model_;
            if runtime_capped {
                return (model, EpochOutcome::RuntimeCapped);
            }
        }
        (model, EpochOutcome::Continue)
    }

    /// The per-epoch synthetic instrument/silence phases, in their repair-chain order:
    /// (b) set-phase #1 → (d1) wide-silence → (b) set-phase → (d2) deep-silence →
    /// (b) set-phase #2 (pre-main). Each is probe-gated by its [`PhaseGate`] via
    /// [`phase_gate_decision`]; a phase that actually runs sets `st.phase_perturbed`
    /// so the later gates re-probe instead of blind-skipping.
    fn run_synthetic_phases(
        &self,
        st: &mut TrainerState,
        mut model: SoftVqVaeModel,
    ) -> SoftVqVaeModel {
        let config = self.config;
        let ctx = self.phase_ctx();
        let skip_disabled = config.phase_skip_max_epochs == 0;

        // (b) set-phase #1 — re-sharpen the null→instrument transition before the
        // (d1) wide-silence phase resets the caches to a fresh null state.
        if config.instrument_pretrain_max_iters > 0 {
            let run = phase_gate_decision(
                &mut st.gates.set_pre_silence,
                skip_disabled,
                st.phase_perturbed,
                st.epoch,
                "set-phase (pre-silence)",
                config.instrument_pretrain_acc_target,
                || {
                    self.set_phase_inputs_valid
                        .as_ref()
                        .map(|(null_v, instr_v)| {
                            let instr_probe = select_instr_batch(
                                instr_v,
                                &st.wide_instr_shuffle,
                                &mut st.wide_instr_cursor,
                                config.wide_phase_max_batch,
                            );
                            let accs =
                                probe_wide_acc(&model, null_v, &instr_probe, 0., false, &ctx);
                            // instrument acc over the select + hold ticks.
                            (accs[0][2] + accs[1][2]) / 2.
                        })
                },
            );
            if run {
                model = run_set_phase(
                    model,
                    &mut st.optim,
                    &mut st.set_phase_step,
                    &st.wide_instr_shuffle,
                    &mut st.wide_instr_cursor,
                    st.epoch,
                    "pre-silence",
                    config.instrument_pretrain_acc_target,
                    &self.set_phase_inputs,
                    &ctx,
                );
                st.phase_perturbed = true;
            }
        }

        // ===== (d1) synthetic "wide-silence"-phase — re-run each epoch =====
        //
        // Instrument-wide silence: like the set-phase it covers ALL `instrument_bins`
        // instruments (null step → broadcast → per-instrument `step`), but trains
        // SILENCE rather than just the instrument, with the silent notes TRAINED
        // (`note_loss_scale = 1`) and an INFINITE-HOLD tick — the cacheless
        // `step_infinite` fixed point of holding that silent instrument tick forever —
        // so every instrument learns to sustain rest *indefinitely* after being set
        // (see `run_wide_silence_phase`). `set_phase_inputs` Some is required (the
        // phase body no-ops without it); the `valid`-backend pair drives the probe.
        if let (Some(_), Some((null_v, instr_v))) =
            (&self.set_phase_inputs, &self.set_phase_inputs_valid)
        {
            if config.wide_silence_phase && config.wide_silence_phase_max_iters > 0 {
                let run = phase_gate_decision(
                    &mut st.gates.wide_silence,
                    skip_disabled,
                    st.phase_perturbed,
                    st.epoch,
                    "wide-silence-phase",
                    config.wide_silence_phase_acc_target,
                    || {
                        let instr_probe = select_instr_batch(
                            instr_v,
                            &st.wide_instr_shuffle,
                            &mut st.wide_instr_cursor,
                            config.wide_phase_max_batch,
                        );
                        let accs = probe_wide_acc(&model, null_v, &instr_probe, 1., true, &ctx);
                        // avg (note-on/off/instr) acc over both ticks.
                        let a2 = (accs[0][0] + accs[0][1] + accs[0][2]) / 3.;
                        let a3 = (accs[1][0] + accs[1][1] + accs[1][2]) / 3.;
                        Some((a2 + a3) / 2.)
                    },
                );
                if run {
                    let (model_, last_acc) = run_wide_silence_phase(
                        model,
                        &mut st.optim,
                        &mut st.wide_silence_phase_step,
                        &st.wide_instr_shuffle,
                        &mut st.wide_instr_cursor,
                        st.epoch,
                        "epoch",
                        config.wide_silence_phase_acc_target,
                        &self.set_phase_inputs,
                        &ctx,
                    );
                    model = model_;
                    {
                        let mut log_w: HashMap<String, f32> = HashMap::new();
                        log_w.insert("acc".into(), last_acc * 100.);
                        st.log_acc_writer.add_scalars(
                            "wide_silence",
                            &log_w,
                            st.total_batch_iterations,
                        );
                    }
                    st.phase_perturbed = true;
                }
            }
        }

        // (b) set-phase (pre-deep-silence) — the (d2) deep-silence phase, like
        // wide-silence, starts from a fresh null state and must reconstruct the
        // no-instrument slot, so re-sharpen the null→instrument transition first
        // (wide-silence just before it perturbed the weights). Gated behind
        // `deep_silence_phase` so a disabled deep phase adds no extra set-phase.
        if config.instrument_pretrain_max_iters > 0 && config.deep_silence_phase {
            let run = phase_gate_decision(
                &mut st.gates.set_pre_deep,
                skip_disabled,
                st.phase_perturbed,
                st.epoch,
                "set-phase (pre-deep-silence)",
                config.instrument_pretrain_acc_target,
                || {
                    self.set_phase_inputs_valid
                        .as_ref()
                        .map(|(null_v, instr_v)| {
                            let instr_probe = select_instr_batch(
                                instr_v,
                                &st.wide_instr_shuffle,
                                &mut st.wide_instr_cursor,
                                config.wide_phase_max_batch,
                            );
                            let accs =
                                probe_wide_acc(&model, null_v, &instr_probe, 0., false, &ctx);
                            (accs[0][2] + accs[1][2]) / 2.
                        })
                },
            );
            if run {
                model = run_set_phase(
                    model,
                    &mut st.optim,
                    &mut st.set_phase_step,
                    &st.wide_instr_shuffle,
                    &mut st.wide_instr_cursor,
                    st.epoch,
                    "pre-deep-silence",
                    config.instrument_pretrain_acc_target,
                    &self.set_phase_inputs,
                    &ctx,
                );
                st.phase_perturbed = true;
            }
        }

        // ===== (d2) synthetic "deep-silence"-phase — one forward iteration =====
        //
        // Forever-silent, no-instrument lanes over a real forward window: one
        // `forward_regression_prefix` over `[1, patch_dim, io_dim]` all-rest,
        // no-instrument ticks with an advancing clock (see `run_deep_silence_phase`).
        // Complements the (d1) wide-silence `step` chain, which never exercises the
        // clock⇄state dynamics of a silent lane over a forward window. Probe-gated
        // per epoch (forced to re-probe if an earlier phase ran); when it runs it does
        // exactly one iteration. `set_phase_inputs` Some is required (it supplies the
        // null tick row); the valid pair drives the health probe.
        if config.deep_silence_phase {
            if let (Some((null_t, _)), Some((null_v, _))) =
                (&self.set_phase_inputs, &self.set_phase_inputs_valid)
            {
                let run = phase_gate_decision(
                    &mut st.gates.deep_silence,
                    skip_disabled,
                    st.phase_perturbed,
                    st.epoch,
                    "deep-silence-phase",
                    config.deep_silence_phase_acc_target,
                    || Some(probe_deep_silence_acc(&model, null_v, &ctx)),
                );
                if run {
                    let (model_, acc) = run_deep_silence_phase(
                        model,
                        &mut st.optim,
                        &mut st.deep_silence_phase_step,
                        st.epoch,
                        "epoch",
                        null_t,
                        &ctx,
                    );
                    model = model_;
                    {
                        let mut log_w: HashMap<String, f32> = HashMap::new();
                        log_w.insert("acc".into(), acc * 100.);
                        st.log_acc_writer.add_scalars(
                            "deep_silence",
                            &log_w,
                            st.total_batch_iterations,
                        );
                    }
                    st.phase_perturbed = true;
                }
            }
        }

        // (b) set-phase #2 — when the wide-silence phase ran it perturbed the
        // null→instrument transition; re-sharpen it again before the main phase
        // creates its own fresh null caches and must reconstruct the instrument.
        // Skipped while a valid-backend probe finds it already at target (forced to
        // re-probe if an earlier phase ran this epoch).
        if config.instrument_pretrain_max_iters > 0 {
            let run = phase_gate_decision(
                &mut st.gates.set_pre_main,
                skip_disabled,
                st.phase_perturbed,
                st.epoch,
                "set-phase (pre-main)",
                config.instrument_pretrain_acc_target,
                || {
                    self.set_phase_inputs_valid
                        .as_ref()
                        .map(|(null_v, instr_v)| {
                            let instr_probe = select_instr_batch(
                                instr_v,
                                &st.wide_instr_shuffle,
                                &mut st.wide_instr_cursor,
                                config.wide_phase_max_batch,
                            );
                            let accs =
                                probe_wide_acc(&model, null_v, &instr_probe, 0., false, &ctx);
                            (accs[0][2] + accs[1][2]) / 2.
                        })
                },
            );
            if run {
                model = run_set_phase(
                    model,
                    &mut st.optim,
                    &mut st.set_phase_step,
                    &st.wide_instr_shuffle,
                    &mut st.wide_instr_cursor,
                    st.epoch,
                    "pre-main",
                    config.instrument_pretrain_acc_target,
                    &self.set_phase_inputs,
                    &ctx,
                );
            }
        }

        model
    }
}

/// Scalar readouts of one main-phase step, pulled from the forward's
/// [`RegressionOutputVae`] in a single device sync by [`read_step_metrics`]. Field
/// semantics (and the count-gated "skip when the population is empty" logging rules)
/// are documented on [`RegressionOutputVae`] and at the use sites.
struct StepMetrics {
    loss: f32,
    mi_loss: f32,
    notes_on_loss: f32,
    restrike_loss: f32,
    instr_loss: f32,
    acc_instr: f32,
    /// `on*`: gate×key KEY-head confidence on sounding keys only (active fingers),
    /// undiluted by the gate / rest slots.
    acc_note_on_active: f32,
    /// active-finger count: when 0 (an all-rest batch), the active-acc above is
    /// undefined and must NOT be logged as 0% (it would pollute the trend with
    /// spurious zeros).
    active_on_count: f32,
    /// `sil*`: gate specificity on rest fingers (gate correctly off on silence).
    acc_note_on_rest: f32,
    rest_on_count: f32,
    /// gate RECALL: σ(gate) on active fingers (did the gate fire for sounding
    /// fingers) — the omission-detection signal. `*_count == 0` (all-rest batch)
    /// ⇒ undefined, skip logging (same mechanic as on*/sil*).
    acc_note_on_gate_recall: f32,
    gate_recall_count: f32,
    /// per-tick JOINT correctness (every finger + instrument argmax-correct;
    /// ≈ p^fingers, far stricter than the per-finger means), split by tick
    /// population: `active` over note-bearing ticks (catches missed notes),
    /// `silent` over all-rest ticks (catches the F-way silence accumulation).
    acc_note_on_joint_active: f32,
    /// Tick-population counts: `act`/`sil` are vacuously 100% when their
    /// population is empty (active==0 on a pure-silence patch, the common
    /// case). Used to print "--" / skip logging, NOT to gate the frontier —
    /// there the vacuous 1.0 is intentional (the `min` falls to the other
    /// half). Mirrors the on*/sil* count mechanic.
    acc_note_on_joint_active_count: f32,
    acc_note_on_joint_silent: f32,
    acc_note_on_joint_silent_count: f32,
    /// SETTLED-tick joint correctness (per musical step = what renders): the
    /// apples-to-apples number vs pre-stack runs. The all-tick versions above are
    /// inflated by the easy stack-continuation ticks; these count only the last
    /// tick of each clock run. `*_count == 0` ⇒ skip logging (vacuous 1.0).
    acc_note_on_joint_active_settled: f32,
    acc_note_on_joint_active_settled_count: f32,
    acc_note_on_joint_silent_settled: f32,
    acc_note_on_joint_silent_settled_count: f32,
    /// TRANSITION-masked joint correctness (readout only, never a gate): joint over
    /// ticks whose target differs from the previous tick — the copy-mode-agnostic
    /// "genuine work" rate (holds are ~free under the prev-tick copy path, so the
    /// populations above are hold-inflated). Split by stack membership: `stacked` =
    /// changed ticks inside a multi-tick stack (the rapid-dense-change hard case),
    /// `isolated` = single-change musical steps. `*_count == 0` ⇒ skip logging.
    acc_note_on_joint_changed: f32,
    acc_note_on_joint_changed_count: f32,
    acc_note_on_joint_changed_stacked: f32,
    acc_note_on_joint_changed_stacked_count: f32,
    acc_note_on_joint_changed_isolated: f32,
    acc_note_on_joint_changed_isolated_count: f32,
    /// IN-MASK probability mass (readout only — the settled-collection reference
    /// touches neither io nor loss): key-softmax mass on in-scale pitch classes over
    /// active fingers. "Did the model DISCOVER the scale?" — diagnostics ceiling ≈ 97%,
    /// uninformed 128-key spread ≈ the mask coverage (~75% at K=9). `*_count == 0`
    /// (no masks / all-rest window) ⇒ skip logging.
    acc_note_on_in_mask: f32,
    acc_note_on_in_mask_count: f32,
    /// restrike head: recall (of true re-strikes, the fraction predicted —
    /// the honest #4 collapse guard) and specificity, each over active
    /// fingers. The *_count == 0 cases (no active re-strike / no active
    /// sustain in the batch) leave the metric undefined → skip when logging.
    restrike_recall: f32,
    restrike_recall_count: f32,
    restrike_specificity: f32,
    restrike_specificity_count: f32,
    /// stack-bit head: loss + recall (of true stack/frozen ticks, the fraction
    /// predicted — the collapse guard) and specificity over non-stack ticks.
    /// `*_count == 0` (a patch with no stack / no normal ticks) ⇒ skip logging.
    stack_loss: f32,
    stack_recall: f32,
    stack_recall_count: f32,
    stack_specificity: f32,
    stack_specificity_count: f32,
    codebook_perplexity: f32,
    /// per-tick assignment perplexity: the sharpness / AR-difficulty readout
    /// (healthy = usage ppl ≫ tick ppl; `codebook_sharpness_weight` pushes it down).
    codebook_tick_perplexity: f32,
    /// sigmoid(tau_logit)^-1 == the inverse temperature actually used.
    tau_inv: f32,
    /// decoder rim-gate means `(mean g_tmp, mean g_copy)` — the copy-path engagement
    /// readout (both start ≈0.982 init-open; see `Output::path_gate_means`). `None`
    /// when `prev_tick` is off ⇒ skip logging.
    path_gate_means: Option<(f32, f32)>,
}

impl StepMetrics {
    /// Per-tick JOINT correctness gated on the WORSE of the note-bearing and silent
    /// populations (`min`) — the frontier-gate metric (see the frontier comment at the
    /// use site: a single all-ticks rate would be silence-dominated).
    fn joint(&self) -> f32 {
        self.acc_note_on_joint_active
            .min(self.acc_note_on_joint_silent)
    }
}

/// Batch every per-step metric read into ONE device sync. Each `into_scalar` is a
/// blocking sync that stalls the GPU pipeline; a `Transaction` registers all the
/// scalars and reads them in a single sync (41→1 per logged step). REGISTRATION ORDER
/// MUST match the destructuring order. `output.loss` is clone+`.inner()`'d so the
/// autodiff graph tensor survives for `backward()` — it is returned alongside the
/// scalars. Every registered tensor is on the inner backend (metrics from
/// `regression_loss`, loss/tau via `.inner()`) → the Transaction is homogeneous
/// (audited in debug). `tau_logit` is the codebook's current (inner) temperature param.
fn read_step_metrics(
    output: RegressionOutputVae,
    tau_logit: Tensor<1>,
) -> (Tensor<1>, StepMetrics) {
    crate::utils::debug_assert_inner(&output.instrument.acc);
    // rim-gate means: the Transaction destructure is a fixed-size array, so a missing
    // reading (prev_tick off) registers a zeros placeholder and is dropped after.
    let has_path_gates = output.path_gate_means.is_some();
    let path_gates_reg = output
        .path_gate_means
        .clone()
        .unwrap_or_else(|| Tensor::zeros([2], &output.instrument.acc.device()));
    let [
        d_loss,
        d_mi_loss,
        d_notes_on_loss,
        d_restrike_loss,
        d_instr_loss,
        d_acc_instr,
        d_acc_note_on_active,
        d_active_on_count,
        d_acc_note_on_rest,
        d_rest_on_count,
        d_acc_note_on_gate_recall,
        d_gate_recall_count,
        d_acc_note_on_joint_active,
        d_acc_note_on_joint_active_count,
        d_acc_note_on_joint_silent,
        d_acc_note_on_joint_silent_count,
        d_acc_note_on_joint_active_settled,
        d_acc_note_on_joint_active_settled_count,
        d_acc_note_on_joint_silent_settled,
        d_acc_note_on_joint_silent_settled_count,
        d_acc_note_on_joint_changed,
        d_acc_note_on_joint_changed_count,
        d_acc_note_on_joint_changed_stacked,
        d_acc_note_on_joint_changed_stacked_count,
        d_acc_note_on_joint_changed_isolated,
        d_acc_note_on_joint_changed_isolated_count,
        d_acc_note_on_in_mask,
        d_acc_note_on_in_mask_count,
        d_restrike_recall,
        d_restrike_recall_count,
        d_restrike_specificity,
        d_restrike_specificity_count,
        d_stack_loss,
        d_stack_recall,
        d_stack_recall_count,
        d_stack_specificity,
        d_stack_specificity_count,
        d_codebook_perplexity,
        d_codebook_tick_perplexity,
        d_tau_logit,
        d_path_gates,
    ]: [burn::tensor::TensorData; 41] = burn::tensor::Transaction::default()
        .register(output.loss.clone().inner())
        .register(output.codebook.mi_loss)
        .register(output.note_on.loss)
        .register(output.restrike.loss)
        .register(output.instrument.loss)
        .register(output.instrument.acc)
        .register(output.note_on.active_acc)
        .register(output.note_on.active_count)
        .register(output.note_on.rest_acc)
        .register(output.note_on.rest_count)
        .register(output.note_on.gate_recall)
        .register(output.note_on.gate_recall_count)
        .register(output.joint.active_acc)
        .register(output.joint.active_count)
        .register(output.joint.silent_acc)
        .register(output.joint.silent_count)
        .register(output.joint.active_settled_acc)
        .register(output.joint.active_settled_count)
        .register(output.joint.silent_settled_acc)
        .register(output.joint.silent_settled_count)
        .register(output.joint.changed_acc)
        .register(output.joint.changed_count)
        .register(output.joint.changed_stacked_acc)
        .register(output.joint.changed_stacked_count)
        .register(output.joint.changed_isolated_acc)
        .register(output.joint.changed_isolated_count)
        .register(output.note_on.in_mask_mass)
        .register(output.note_on.in_mask_count)
        .register(output.restrike.recall)
        .register(output.restrike.recall_count)
        .register(output.restrike.specificity)
        .register(output.restrike.specificity_count)
        .register(output.stack.loss)
        .register(output.stack.recall)
        .register(output.stack.recall_count)
        .register(output.stack.specificity)
        .register(output.stack.specificity_count)
        .register(output.codebook.perplexity)
        .register(output.codebook.tick_perplexity)
        .register(tau_logit)
        .register(path_gates_reg)
        .execute()
        .try_into()
        .expect("transaction returned the wrong number of tensors");
    // Each metric is a size-1 tensor; pull its single f32 out (the iterator
    // converts from the stored dtype, so dev-f16 is handled transparently).
    let scalar = |d: burn::tensor::TensorData| d.iter::<f32>().next().unwrap();

    let metrics = StepMetrics {
        loss: scalar(d_loss),
        mi_loss: scalar(d_mi_loss),
        notes_on_loss: scalar(d_notes_on_loss),
        restrike_loss: scalar(d_restrike_loss),
        instr_loss: scalar(d_instr_loss),
        acc_instr: scalar(d_acc_instr),
        acc_note_on_active: scalar(d_acc_note_on_active),
        active_on_count: scalar(d_active_on_count),
        acc_note_on_rest: scalar(d_acc_note_on_rest),
        rest_on_count: scalar(d_rest_on_count),
        acc_note_on_gate_recall: scalar(d_acc_note_on_gate_recall),
        gate_recall_count: scalar(d_gate_recall_count),
        acc_note_on_joint_active: scalar(d_acc_note_on_joint_active),
        acc_note_on_joint_active_count: scalar(d_acc_note_on_joint_active_count),
        acc_note_on_joint_silent: scalar(d_acc_note_on_joint_silent),
        acc_note_on_joint_silent_count: scalar(d_acc_note_on_joint_silent_count),
        acc_note_on_joint_active_settled: scalar(d_acc_note_on_joint_active_settled),
        acc_note_on_joint_active_settled_count: scalar(d_acc_note_on_joint_active_settled_count),
        acc_note_on_joint_silent_settled: scalar(d_acc_note_on_joint_silent_settled),
        acc_note_on_joint_silent_settled_count: scalar(d_acc_note_on_joint_silent_settled_count),
        acc_note_on_joint_changed: scalar(d_acc_note_on_joint_changed),
        acc_note_on_joint_changed_count: scalar(d_acc_note_on_joint_changed_count),
        acc_note_on_joint_changed_stacked: scalar(d_acc_note_on_joint_changed_stacked),
        acc_note_on_joint_changed_stacked_count: scalar(d_acc_note_on_joint_changed_stacked_count),
        acc_note_on_joint_changed_isolated: scalar(d_acc_note_on_joint_changed_isolated),
        acc_note_on_joint_changed_isolated_count: scalar(
            d_acc_note_on_joint_changed_isolated_count,
        ),
        acc_note_on_in_mask: scalar(d_acc_note_on_in_mask),
        acc_note_on_in_mask_count: scalar(d_acc_note_on_in_mask_count),
        restrike_recall: scalar(d_restrike_recall),
        restrike_recall_count: scalar(d_restrike_recall_count),
        restrike_specificity: scalar(d_restrike_specificity),
        restrike_specificity_count: scalar(d_restrike_specificity_count),
        stack_loss: scalar(d_stack_loss),
        stack_recall: scalar(d_stack_recall),
        stack_recall_count: scalar(d_stack_recall_count),
        stack_specificity: scalar(d_stack_specificity),
        stack_specificity_count: scalar(d_stack_specificity_count),
        codebook_perplexity: scalar(d_codebook_perplexity),
        codebook_tick_perplexity: scalar(d_codebook_tick_perplexity),
        tau_inv: {
            let tau_logit = scalar(d_tau_logit);
            (-tau_logit).exp() + 1.
        },
        path_gate_means: has_path_gates.then(|| {
            // the one size-2 reading: `[mean g_tmp, mean g_copy]`.
            let mut it = d_path_gates.iter::<f32>();
            (it.next().unwrap(), it.next().unwrap())
        }),
    };
    (output.loss, metrics)
}

impl TrainerState {
    /// TensorBoard logging for one main-phase step: the loss / acc / codebook scalar
    /// groups. Count-gated metrics are skipped when their population is empty so the
    /// trends aren't polluted (see the [`StepMetrics`] field docs).
    fn log_step_metrics(&mut self, m: &StepMetrics, lr: f64) {
        let step = self.total_batch_iterations;
        let mut log_loss_write: HashMap<String, f32> = HashMap::new();
        let mut log_acc_write: HashMap<String, f32> = HashMap::new();
        log_loss_write.insert("loss".into(), m.loss);
        log_loss_write.insert("loss_mi".into(), m.mi_loss);
        log_loss_write.insert("loss_notes_on".into(), m.notes_on_loss);
        log_loss_write.insert("loss_restrike".into(), m.restrike_loss);
        log_loss_write.insert("loss_instr".into(), m.instr_loss);
        log_acc_write.insert("acc_instr".into(), m.acc_instr * 100.);
        // skip count==0 batches so the active/silence/restrike trends aren't polluted.
        if m.active_on_count > 0. {
            log_acc_write.insert("acc_note_on_active".into(), m.acc_note_on_active * 100.);
        }
        if m.rest_on_count > 0. {
            log_acc_write.insert("acc_note_on_silence".into(), m.acc_note_on_rest * 100.);
        }
        // gate recall (active-finger detection) — the omission-detection signal.
        if m.gate_recall_count > 0. {
            log_acc_write.insert(
                "acc_note_on_gate_recall".into(),
                m.acc_note_on_gate_recall * 100.,
            );
        }
        // per-tick joint correctness: the gated `min` is always defined →
        // always logged (`acc_note_on_joint` is the frontier gate metric).
        // The `active`/`silent` halves are vacuously 100% on an empty
        // population (pure-silence patch ⇒ no note-bearing ticks), so skip
        // those — count==0 — to keep the trend clean, same as on*/sil*.
        log_acc_write.insert("acc_note_on_joint".into(), m.joint() * 100.);
        if m.acc_note_on_joint_active_count > 0. {
            log_acc_write.insert(
                "acc_note_on_joint_active".into(),
                m.acc_note_on_joint_active * 100.,
            );
        }
        if m.acc_note_on_joint_silent_count > 0. {
            log_acc_write.insert(
                "acc_note_on_joint_silent".into(),
                m.acc_note_on_joint_silent * 100.,
            );
        }
        // settled-tick joint (per musical step) — comparable across reps.
        if m.acc_note_on_joint_active_settled_count > 0. {
            log_acc_write.insert(
                "acc_note_on_joint_active_settled".into(),
                m.acc_note_on_joint_active_settled * 100.,
            );
        }
        if m.acc_note_on_joint_silent_settled_count > 0. {
            log_acc_write.insert(
                "acc_note_on_joint_silent_settled".into(),
                m.acc_note_on_joint_silent_settled * 100.,
            );
        }
        // transition-masked joint (readout only, never a gate): the copy-mode-agnostic
        // "genuine work" rate over changed ticks, split stacked (dense rapid changes)
        // vs isolated (single-change steps). Expect these FAR below the hold-inflated
        // rates above; the decision signal is `changed_stacked` plateauing while the
        // unmasked joint still climbs.
        if m.acc_note_on_joint_changed_count > 0. {
            log_acc_write.insert(
                "acc_note_on_joint_changed".into(),
                m.acc_note_on_joint_changed * 100.,
            );
        }
        if m.acc_note_on_joint_changed_stacked_count > 0. {
            log_acc_write.insert(
                "acc_note_on_joint_changed_stacked".into(),
                m.acc_note_on_joint_changed_stacked * 100.,
            );
        }
        if m.acc_note_on_joint_changed_isolated_count > 0. {
            log_acc_write.insert(
                "acc_note_on_joint_changed_isolated".into(),
                m.acc_note_on_joint_changed_isolated * 100.,
            );
        }
        // IN-MASK probability mass (readout only): key-softmax mass on in-scale pitch
        // classes over active fingers — "did the model DISCOVER the running scale?".
        // Diagnostics ceiling ≈ 97%; an uninformed 128-key spread reads the mask's
        // coverage (~75% at K=9), so the informative range starts above that.
        if m.acc_note_on_in_mask_count > 0. {
            log_acc_write.insert("acc_note_on_in_mask".into(), m.acc_note_on_in_mask * 100.);
        }
        // restrike recall is the honest #4 collapse guard (mostly-zeros target);
        // specificity is its complement. Both only over active fingers.
        if m.restrike_recall_count > 0. {
            log_acc_write.insert("acc_restrike_recall".into(), m.restrike_recall * 100.);
        }
        if m.restrike_specificity_count > 0. {
            log_acc_write.insert(
                "acc_restrike_specificity".into(),
                m.restrike_specificity * 100.,
            );
        }
        // stack-bit head: loss always logged; recall (true frozen ticks
        // predicted — the collapse guard) and specificity skipped when their
        // population is empty (no stack / no normal ticks in the patch).
        log_loss_write.insert("loss_stack".into(), m.stack_loss);
        if m.stack_recall_count > 0. {
            log_acc_write.insert("acc_stack_recall".into(), m.stack_recall * 100.);
        }
        if m.stack_specificity_count > 0. {
            log_acc_write.insert("acc_stack_specificity".into(), m.stack_specificity * 100.);
        }

        let mut log_codebook_write: HashMap<String, f32> = HashMap::new();
        log_codebook_write.insert("perplexity".into(), m.codebook_perplexity);
        log_codebook_write.insert("tick_perplexity".into(), m.codebook_tick_perplexity);
        log_codebook_write.insert("tau_inv".into(), m.tau_inv);
        log_codebook_write.insert("lr".into(), lr as f32);

        self.log_loss_writer
            .add_scalars("loss", &log_loss_write, step);
        self.log_acc_writer.add_scalars("acc", &log_acc_write, step);
        self.log_acc_writer
            .add_scalars("codebook", &log_codebook_write, step);
        // decoder rim-gate means (prev_tick only): copy-path engagement — both halves
        // start at the ≈0.982 init-open bias; divergence = learned path arbitration.
        if let Some((g_tmp, g_copy)) = m.path_gate_means {
            let mut log_gates_write: HashMap<String, f32> = HashMap::new();
            log_gates_write.insert("gate_tmp_mean".into(), g_tmp);
            log_gates_write.insert("gate_copy_mean".into(), g_copy);
            self.log_acc_writer
                .add_scalars("gates", &log_gates_write, step);
        }
        // note: tensorboard flush may be delayed
    }
}

impl<'a> Env<'a> {
    /// The main phase: receive one hunted lane-batch from the prefetch worker and train
    /// `max_consecutive_patches` consecutive `patch_dim`-tick windows over it (truncated
    /// BPTT: caches carried, detached per window), gating depth on the per-tick joint
    /// correctness frontier. Records the lane's loss score. Returns the model, the
    /// end-of-batch SSM caches (the change-phase's starting state) and the batch's lanes.
    fn train_lane_batch(
        &self,
        st: &mut TrainerState,
        mut model: SoftVqVaeModel,
    ) -> (
        SoftVqVaeModel,
        Mamba3Caches,
        Mamba3Caches,
        Vec<(LaneId, Vec<NotesPatch>)>,
        // The batch's final prev-tick boundary (last fed tick per lane), so the
        // change-phase continues the teacher-forced prev stream the caches ended on.
        Option<Tensor<2>>,
    ) {
        let config = self.config;
        let epoch = st.epoch;
        let train_device = self.train_device.clone();
        let device = self.data_device.clone();

        // Publish the current epoch for the prefetch worker, which uses it to size the
        // silence-skip `read_ceiling` (`4 + (epoch·batch·20)/341`, capped by
        // `max_consecutive_patches`) and to derive the recency clock
        // (`epoch × batch_size` = lanes trained). A couple-batch staleness in the
        // worker's view is harmless for a sampler.
        st.shared_epoch.store(epoch, Ordering::Relaxed);

        // Assemble this batch's lanes: the background hunter worker has already picked
        // `batch_size` lanes from across the corpus (biased toward the high-loss tail, or
        // uniform when `hunt_score_beta == 0`) and parsed/cached the songs they need, so
        // this just receives the ready batch — the ~200ms parse overlapped the previous
        // GPU step. The held-out sample comes from `sample_song_path`, not here.
        let mut batch_lanes: Vec<(LaneId, Vec<NotesPatch>)> = tokio::runtime::Handle::current()
            .block_on(async { st.batch_rx.recv().await })
            .expect("lane prefetch worker closed unexpectedly");

        // Sort the batch's lanes by length (descending) so that, as shorter lanes
        // finish, the still-running lanes are always a contiguous PREFIX. We then run
        // to the LONGEST lane, padding the shorter ones up to it (constant batch width ⇒
        // the per-lane caches stay aligned) and excluding the padding rows from the loss
        // via the valid-prefix count (`forward_regression_prefix`) — instead of
        // truncating every lane to the shortest, which dropped the longer lanes' tails.
        // No-op at `batch_size == 1`.
        batch_lanes.sort_by_key(|(_, lane)| std::cmp::Reverse(lane.len()));

        // Caches live for the whole batch: created here, detached per patch
        // (truncated BPTT over each `patch_dim`-tick window).
        let mut encoder_caches: Mamba3Caches =
            build_encoder_caches(self.model_config, config.run.batch_size, &train_device);
        let mut decoder_caches: Mamba3Caches =
            build_decoder_caches(self.model_config, config.run.batch_size, &train_device);

        // Run to the LONGEST lane in the batch; shorter lanes are padded with their last
        // patch and masked out of the loss (sorted descending above, so the valid lanes
        // at patch `i` are the prefix `[0, n_valid)`).
        let patches_maxlen: usize = batch_lanes
            .iter()
            .map(|(_, lane)| lane.len())
            .max()
            .unwrap();
        let mut max_patch_index = 1;
        // accumulate this lane-batch's per-iteration RECON-ONLY loss (total − the MI
        // codebook regularizer, see the accumulation site) for the per-lane score
        // (mean over iterations run × the lane's reachable depth). Exact only at
        // `batch_size == 1`, where the batch loss IS the single lane's loss.
        let mut lane_loss_sum = 0f32;
        let mut lane_iters = 0usize;
        // Per-lane positional-clock cursors, advanced across patches (transparent
        // null/instrument ticks don't advance). One per batch element; unused when
        // the AE clock is disabled.
        let mut clock_cursors: Vec<crate::auto_encoder::clock::ClockCursor> =
            vec![Default::default(); batch_lanes.len()];
        // Prev-tick boundary: the previous patch's last tick per lane, carried across
        // patches alongside the caches (`None` = lane start ⇒ zeros inside the shift).
        // See `CommonConfig::prev_tick` / `shift_prev3`.
        let mut prev_boundary: Option<Tensor<2>> = None;
        for i in 0.. {
            // `i` represents patch advancement
            if i >= max_patch_index || i >= patches_maxlen || i >= config.max_consecutive_patches {
                break;
            }

            let channels_ipatch: Vec<_> = batch_lanes
                .iter()
                // pad lanes shorter than `i` with their final patch (masked out of the
                // loss below via `n_valid`); valid lanes use their real patch `i`.
                .map(|(_, lane)| lane[i.min(lane.len() - 1)].to_tensor(&config.outer_io, &device))
                .collect();
            let channels_ipatch = Tensor::stack(channels_ipatch, 0);
            assert_eq!(
                [
                    config.run.batch_size,
                    config.outer_io.patch_dim,
                    config.outer_io.io_dim()
                ],
                channels_ipatch.dims()
            );

            // TODO: move inputs to the correct device
            assert!(
                !channels_ipatch.device().is_autodiff(),
                "uses into_data, autodiff device is not allowed"
            );
            let channels_ipatch = Tensor::from_data(channels_ipatch.into_data(), &train_device);

            // Positional clock `[batch, patch_dim, 2K]` for this patch: per-lane
            // duration-bearing positions (advancing the carried cursors), stacked over
            // the batch. `None` (no concat) when the AE clock is disabled.
            let clock_3: Option<Tensor<3>> = self.clock_enabled.then(|| {
                let per: Vec<Tensor<3>> = batch_lanes
                    .iter()
                    .enumerate()
                    .map(|(b, (_, lane))| {
                        let positions =
                            clock_cursors[b].positions_ticks(&lane[i.min(lane.len() - 1)].patch);
                        crate::auto_encoder::clock::clock_signals(
                            &self.clock_periods,
                            &positions,
                            &train_device,
                        )
                    })
                    .collect();
                Tensor::cat(per, 0)
            });

            // Codebook-temperature anneal: override the learned `tau` with the
            // scheduled (geometric) inverse temperature, sharpening the per-tick
            // code assignment so the codebook becomes a more discrete vocabulary for
            // the AR prior. `tau_logit` is set as a frozen constant (the schedule, not
            // the optimizer, drives it); `tau_inv = (-tau_logit).exp() + 1`. This is a
            // legitimate FROZEN PARAMETER (on the train device, by design) — not the
            // gradient-free-metric strip handled by `crate::utils::strip_if` elsewhere.
            // The freeze must be `.no_grad()` on the Param: `Param::from_tensor`
            // re-enables grad tracking on its input tensor (a pre-applied
            // `set_require_grad(false)` is silently undone), and a trainable
            // fresh-`ParamId` param minted every step makes AdamW accumulate a new
            // optimizer-state entry per iteration.
            if config.tau_anneal {
                let t = (st.total_batch_iterations as f32 / config.tau_anneal_steps.max(1) as f32)
                    .clamp(0.0, 1.0);
                let tau_inv =
                    config.tau_inv_start * (config.tau_inv_end / config.tau_inv_start).powf(t);
                let tau_logit = -((tau_inv - 1.0).max(1e-6)).ln();
                model.codebook.tau_logit = burn::module::Param::from_tensor(Tensor::from_floats(
                    [tau_logit],
                    &train_device,
                ))
                .no_grad();
            }

            // Valid (non-padding) lanes at this patch step: those still within their own
            // length. Sorted descending above, so they are the prefix `[0, n_valid)`; the
            // padded suffix is excluded from the loss / metrics.
            let n_valid = batch_lanes
                .iter()
                .filter(|(_, lane)| i < lane.len())
                .count();

            // Per-tick validity mask for the tail padding: the final song-tail chunk is
            // now kept (was discarded by `chunks_exact`) and hold-padded up to `patch_dim`
            // — its padding ticks must not count toward the loss / frontier. `Some` only
            // when some lane in the batch is on its (hold-padded) tail patch this step;
            // otherwise `None`, keeping the forward byte-identical to the pre-tail-padding
            // behavior. Laid out `[batch, patch_dim, 1]` on `train_device` (the loss
            // device), matching `channels_ipatch`; narrowed to the valid prefix inside
            // `forward_regression_prefix`.
            let valid_mask: Option<Tensor<3>> = {
                let pd = config.outer_io.patch_dim;
                let vlens: Vec<usize> = batch_lanes
                    .iter()
                    .map(|(_, lane)| lane[i.min(lane.len() - 1)].valid_len)
                    .collect();
                vlens.iter().any(|&v| v < pd).then(|| {
                    let mut data = Vec::with_capacity(config.run.batch_size * pd);
                    for &v in &vlens {
                        for t in 0..pd {
                            data.push(if t < v { 1.0f32 } else { 0.0 });
                        }
                    }
                    Tensor::from_data(
                        burn::tensor::TensorData::new(data, [config.run.batch_size, pd, 1]),
                        &train_device,
                    )
                })
            };

            // Settled-collection pc masks `[batch, patch_dim, 12]` for the in-mask-mass
            // READOUT — built directly on the INNER `valid_device` (it only ever meets
            // the stripped `_m` metric tensors; metric-only by the V3 io principle:
            // never io, never loss). `None` when no lane carries masks this step (an
            // all-zero batch would only produce a skipped count anyway).
            let collection_m: Option<Tensor<3>> = {
                let pd = config.outer_io.patch_dim;
                let any = batch_lanes.iter().any(|(_, lane)| {
                    lane[i.min(lane.len() - 1)]
                        .collection
                        .iter()
                        .any(|&m| m != 0)
                });
                any.then(|| {
                    let mut data = Vec::with_capacity(config.run.batch_size * pd * 12);
                    for (_, lane) in &batch_lanes {
                        let collection = &lane[i.min(lane.len() - 1)].collection;
                        for t in 0..pd {
                            let mask = collection.get(t).copied().unwrap_or(0);
                            for p in 0..12 {
                                data.push(if mask & (1 << p) != 0 { 1.0f32 } else { 0.0 });
                            }
                        }
                    }
                    Tensor::from_data(
                        burn::tensor::TensorData::new(data, [config.run.batch_size, pd, 12]),
                        &self.valid_device,
                    )
                })
            };

            // Next patch's prev boundary = this patch's last tick (captured before the
            // tensor moves into the forward).
            let next_prev_boundary = channels_ipatch
                .clone()
                .narrow(1, config.outer_io.patch_dim - 1, 1)
                .squeeze_dim(1);
            let (output, encoder_caches_, decoder_caches_) = model.forward_regression_prefix(
                channels_ipatch,
                prev_boundary.take(),
                clock_3,
                1., // note_loss_scale: main training trains the notes
                n_valid,
                valid_mask,
                collection_m,
                encoder_caches,
                decoder_caches,
                &config.outer_io,
            );
            prev_boundary = Some(next_prev_boundary);
            // Truncate BPTT at the patch boundary: each patch is itself the
            // BPTT window (one forward over `patch_dim` ticks), so detach the
            // carried state between patches.
            encoder_caches = unset_grad_and_detach(encoder_caches_);
            decoder_caches = unset_grad_and_detach(decoder_caches_);

            // One device sync for all ~32 scalar readouts; `loss` keeps the autodiff
            // graph for `backward()` below.
            let (loss, m) = read_step_metrics(output, model.codebook.tau_logit.val().inner());

            // Lane score accumulates the RECON-ONLY loss (total − regularizer): the MI
            // term is a global codebook statistic (~lane-independent, and ≤ 0 with
            // usage ≥ sharpness), so keeping it in the score pushes learned lanes below
            // the hunter's starvation floor (weight `(score+floor).max(1e-6)^beta` ≈ 0
            // ⇒ never re-checked) and lets the negative regularizer mask real recon
            // error ("total ≈ 0" ≠ learned). Recon-only is a sum of BCE/NLL terms,
            // all ≥ 0, so "score 0 = fully reconstructs" stays exact. Must match
            // `sweep_losses` (both feed the same `LaneScores`).
            lane_loss_sum += m.loss - m.mi_loss;
            lane_iters += 1;

            if m.loss.is_nan() || m.loss.is_infinite() {
                panic!(
                    "e: {epoch}; it {}/{patches_maxlen}: NAN or infinite loss",
                    i + 1
                );
            }
            assert_eq!([1], loss.dims());

            // Advance the curriculum frontier on the per-tick JOINT correctness — the
            // fraction of ticks fully reconstructed (every finger + instrument argmax
            // -correct) — gated on the WORSE of the note-bearing and silent populations
            // (`min`). This replaced the product of per-finger means, which hid F-way
            // accumulation (an 8-finger lane at 90% per-finger rest acc ≈ 45% clean
            // ticks yet passed); but an all-ticks joint is silence-dominated and would
            // PASS a lane that nails silence while missing every note (low `on*`). The
            // min requires BOTH: bad silence drops `silent`, missed notes drop `active`.
            // Honest but much stricter (0.85 ⇒ per-finger ≈ 0.98), so the frontier
            // advances slowly — by design, so noisy lanes don't unlock new patches.
            if m.joint() >= config.frontier_joint_acc_target {
                max_patch_index += 1;
            }

            let mut grads = loss.backward();

            use burn::optim::GradientsParams;
            let grads_params = GradientsParams::from_module(&mut grads, &model);

            // per-step learning rate from the schedule (warmup + cosine decay).
            // `total_batch_iterations` is the global, 0-indexed optimizer step.
            let lr = config.run.lr.get_lr(st.total_batch_iterations);

            // tensorboard logging
            st.log_step_metrics(&m, lr);

            // structured loss / iteration-speed metrics (burn-mamba style).
            st.metric_meta.iteration = Some(st.total_batch_iterations + 1);
            st.metric_meta.lr = Some(lr.into());
            st.metric_meta.progress.items_processed += 1;
            st.loss_metric
                .update(&LossInput::new(loss.clone()), &st.metric_meta);
            st.iter_speed_metric.update(&(), &st.metric_meta);
            // active note-on acc (`on*`) and its silence complement (`sil*`), or
            // "--" when that half is empty (count==0) for this batch.
            let on_active_str = if m.active_on_count > 0. {
                format!("{:0>5.1}%", m.acc_note_on_active * 100.)
            } else {
                "------".to_string()
            };
            // gate recall (active-finger detection), grouped with the `on` (key) metric.
            let gate_recall_str = if m.gate_recall_count > 0. {
                format!("{:0>5.1}%", m.acc_note_on_gate_recall * 100.)
            } else {
                "------".to_string()
            };
            let on_silence_str = if m.rest_on_count > 0. {
                format!("{:0>5.1}%", m.acc_note_on_rest * 100.)
            } else {
                "------".to_string()
            };
            // `act`/`sil` (the joint halves) are vacuously 100% on an empty
            // population — print "--" instead, same as on*/sil* above. A
            // pure-silence patch shows `act --`; `joint*` (the min) stays real.
            let joint_act_str = if m.acc_note_on_joint_active_count > 0. {
                format!("{:0>5.1}%", m.acc_note_on_joint_active * 100.)
            } else {
                "------".to_string()
            };
            let joint_sil_str = if m.acc_note_on_joint_silent_count > 0. {
                format!("{:0>5.1}%", m.acc_note_on_joint_silent * 100.)
            } else {
                "------".to_string()
            };
            log::info!(
                "e {epoch}/{}; it {:0>2}/{patches_maxlen:0>2}; loss {:0>7.4}; instr {:0>5.1}%; on {on_active_str}:{joint_act_str} gate {gate_recall_str}; sil {on_silence_str}:{joint_sil_str}",
                config.run.num_epochs,
                i + 1,
                train_harness::metric_current(st.loss_metric.value()),
                m.acc_instr * 100.,
            );

            {
                let in_proj = model.encoder.in_proj.weight.val().inner();
                san(&in_proj);
            }

            // Update the model using the optimizer.
            model = st.optim.step(lr, model, grads_params);

            {
                let in_proj = model.encoder.in_proj.weight.val().inner();
                san(&in_proj);
            }

            st.total_batch_iterations += 1;

            drop(loss);

            if st.cleanup_timing.elapsed() > std::time::Duration::from_secs(30) {
                st.cleanup_timing = tokio::time::Instant::now();
                st.log_loss_writer.flush(); // ensure the tensorboard log is sometimes flushed
                st.log_acc_writer.flush(); // ensure the tensorboard log is sometimes flushed
            }
        }

        // Record this lane-batch's per-lane loss score (canonical `(song, channel)`
        // key). Attribution is exact only when `batch_size == 1` (the batch loss is
        // the single lane's loss); for larger batches the forward returns one
        // batch-mean, so per-lane disaggregation would be needed — skip with a
        // one-time warning instead of mis-attributing.
        if lane_iters > 0 {
            if config.run.batch_size == 1 {
                let max_iters = patches_maxlen.min(config.max_consecutive_patches);
                let mean_loss = lane_loss_sum / lane_iters as f32;
                let (lane_id, _) = &batch_lanes[0];
                // `lane_iters` = patches actually run this visit (the 85%-gated reach) ⇒
                // `unreached = max_iters − lane_iters`, the locked tail the unknown-iter
                // bonus funds + the frontier shortfall. This is the only `visits`/
                // `last_seen_step`-bumping path (the sweep uses `record_sweep`); the
                // stamp is the lanes-trained clock (`epoch × batch_size`), the recency
                // bonus's time base — NOT optimizer steps.
                st.lane_scores
                    .lock()
                    .expect("lane scores mutex poisoned")
                    .record(
                        *lane_id,
                        mean_loss,
                        max_iters,
                        lane_iters,
                        epoch * config.run.batch_size,
                    );
            } else if !st.warned_lane_score_batch {
                st.warned_lane_score_batch = true;
                log::warn!(
                    "per-lane loss tracking is disabled at batch_size {} (>1): the forward \
                     returns a single batch-mean loss; per-lane disaggregation is needed",
                    config.run.batch_size,
                );
            }
        }

        (
            model,
            encoder_caches,
            decoder_caches,
            batch_lanes,
            prev_boundary,
        )
    }

    /// ===== (c) synthetic instrument "change"-phase (end of batch) =====
    ///
    /// Start from the just-computed end-of-batch SSM state (each slot holds
    /// its lane's current instrument) and take one step on a synthetic tick
    /// whose instrument is a *different* random instrument of the same family
    /// (drum→drum, non-drum→non-drum), no notes. Training the reconstruction
    /// to emit the new instrument forces `z` to *override* the state-held
    /// instrument — the counterpart to (b), which only taught setting it from
    /// the null state. The end-of-batch caches already carry per-slot state
    /// at batch=`batch_size`, so this is a single batched step (one random
    /// target per slot → per-step class diversity); no cache split needed.
    /// The caches are detached (truncated BPTT), so the change step only
    /// trains model params, using the state as a fixed starting point.
    /// A no-op (caches dropped) when `instrument_change_phase` is disabled.
    fn run_change_phase(
        &self,
        st: &mut TrainerState,
        mut model: SoftVqVaeModel,
        encoder_caches: Mamba3Caches,
        decoder_caches: Mamba3Caches,
        batch_lanes: &[(LaneId, Vec<NotesPatch>)],
        // The lane batch's final fed tick per lane (see `train_lane_batch`): the change
        // tick's teacher-forced prev, continuing the stream the caches ended on.
        prev_boundary: Option<Tensor<2>>,
    ) -> SoftVqVaeModel {
        let config = self.config;
        if !config.instrument_change_phase {
            return model;
        }
        let epoch = st.epoch;
        let device = self.data_device.clone();

        // per slot: current instrument (constant per lane) → a different one
        // of the same family, as a no-notes tick.
        let change_rows: Vec<Tensor<1>> = batch_lanes
            .iter()
            .map(|(_, lane)| {
                let current = lane
                    .iter()
                    .flat_map(|patch| patch.patch.iter())
                    .find_map(|tick| tick.get_instrument());
                let new_idx = pick_changed_instrument(current, &mut st.rng);
                let mut tick = SingleTickNotes::new(&config.outer_io);
                tick.set_instrument(Some(new_idx));
                tick.to_tensor(&device, &config.outer_io)
            })
            .collect();
        // single-tick (rank-2) batch for the recurrent `step` path.
        let change_input = Tensor::stack::<2>(change_rows, 0); // [batch_size, io_dim]
        let change_input: Tensor<2> =
            Tensor::from_data(change_input.into_data(), &self.train_device);

        // Teacher-forced prev for the change tick = the lane's last fed tick (zeros
        // fallback covers the degenerate empty-batch case; ignored when `prev_tick` off).
        let prev = prev_boundary.or_else(|| Some(change_input.zeros_like()));
        let (output, _enc, _dec) = model.step_regression(
            change_input,
            prev,
            self.clock_step0_train.clone(),
            0., // note_loss_scale: change-phase ticks carry no notes (keep instr + reg)
            encoder_caches,
            decoder_caches,
            &config.outer_io,
        );
        // Batch the loss + instr-acc reads into one device sync (was 2). Both inner →
        // homogeneous Transaction (audited in debug).
        crate::utils::debug_assert_inner(&output.instrument.acc);
        let [d_loss, d_acc]: [burn::tensor::TensorData; 2] = burn::tensor::Transaction::default()
            .register(output.loss.clone().inner())
            .register(output.instrument.acc)
            .execute()
            .try_into()
            .expect("transaction returned the wrong number of tensors");
        let sc = |d: burn::tensor::TensorData| d.iter::<f32>().next().unwrap();
        let f32_loss = sc(d_loss);
        let f32_acc = sc(d_acc);
        if f32_loss.is_nan() || f32_loss.is_infinite() {
            panic!("instrument change-phase e{epoch}: NAN or infinite loss");
        }

        // per-phase warmup on a global counter (never reset per batch).
        let lr = warmup_lr(
            config.run.learning_rate,
            st.change_phase_step,
            config.change_phase_warmup_steps,
        );
        let mut grads = output.loss.backward();
        let grads_params = burn::optim::GradientsParams::from_module(&mut grads, &model);
        model = st.optim.step(lr, model, grads_params);
        st.change_phase_step += 1;

        {
            let mut log_change_write: HashMap<String, f32> = HashMap::new();
            log_change_write.insert("loss_instr".into(), f32_loss);
            log_change_write.insert("acc_instr".into(), f32_acc * 100.);
            st.log_acc_writer
                .add_scalars("change", &log_change_write, st.total_batch_iterations);
        }
        log::info!(
            "e {epoch}: instrument change-phase: loss {f32_loss:0>7.4}; instr acc {:0>6.2}%",
            f32_acc * 100.,
        );
        model
    }

    /// Checkpoint cadence: every `checkpoint_secs`, plus the first epoch of this
    /// process (`initial_epoch + 1`) and the final epoch.
    fn checkpoint_due(&self, st: &TrainerState) -> bool {
        train_harness::checkpoint_due(
            st.epoch,
            st.initial_epoch,
            self.config.run.num_epochs,
            self.config.run.checkpoint_secs,
            &st.checkpoint_timing,
        )
    }

    /// One checkpoint: pre-save synthetic-phase top-ups, persist model/optim/step (+
    /// canonical mirror + history prune), emit the reconstruction sample (and, on the
    /// first checkpoint, the ground-truth quantized song), optionally re-sweep the
    /// lanes, log the per-lane ceiling/frontier, persist scores + catalog, and check
    /// the `max_runtime_secs` cap. Returns `(model, runtime_capped)` — `true` means the
    /// caller should finalize for the restart loop.
    fn run_checkpoint(
        &self,
        st: &mut TrainerState,
        mut model: SoftVqVaeModel,
    ) -> (SoftVqVaeModel, bool) {
        let config = self.config;
        let app_args = self.app_args;
        let ctx = self.phase_ctx();
        let epoch = st.epoch;

        // Right before persisting, run an extra wide-silence THEN set-phase at
        // the elevated `checkpoint_phase_acc_target`. Deactivated lanes are never
        // seen by the main phase — only by these synthetic phases — so without a
        // fresh pre-save top-up the saved weights let them drift into a spurious
        // instrument and notes at sampled reconstruction/generation. Wide-silence
        // first (it resets caches to a fresh null and trains the sustained-rest
        // fixed point), then the set-phase re-sharpens the null→instrument
        // transition the wide-silence pass perturbed — same order as the per-epoch
        // silence→set repair chain. Same iteration caps as the per-epoch phases;
        // only the target is higher. Reuses this epoch's instrument rotation; the
        // global phase steps make these quick top-ups (converge early once at
        // target).
        {
            let (model_, _acc) = run_wide_silence_phase(
                model,
                &mut st.optim,
                &mut st.wide_silence_phase_step,
                &st.wide_instr_shuffle,
                &mut st.wide_instr_cursor,
                epoch,
                "checkpoint",
                config.checkpoint_phase_acc_target,
                &self.set_phase_inputs,
                &ctx,
            );
            model = model_;
        }
        model = run_set_phase(
            model,
            &mut st.optim,
            &mut st.set_phase_step,
            &st.wide_instr_shuffle,
            &mut st.wide_instr_cursor,
            epoch,
            "checkpoint",
            config.checkpoint_phase_acc_target,
            &self.set_phase_inputs,
            &ctx,
        );
        // (d2) deep-silence runs MANDATORILY before every checkpoint (one forward
        // iteration), so forever-silent no-instrument lanes are pinned over a full
        // window in the saved weights — then a final set-phase re-sharpens the
        // null→instrument transition the deep pass may have perturbed, matching the
        // per-epoch set→deep→set bracket.
        if config.deep_silence_phase {
            if let Some((null_t, _)) = &self.set_phase_inputs {
                let (model_, _acc) = run_deep_silence_phase(
                    model,
                    &mut st.optim,
                    &mut st.deep_silence_phase_step,
                    epoch,
                    "checkpoint",
                    null_t,
                    &ctx,
                );
                model = model_;
            }
            model = run_set_phase(
                model,
                &mut st.optim,
                &mut st.set_phase_step,
                &st.wide_instr_shuffle,
                &mut st.wide_instr_cursor,
                epoch,
                "checkpoint (post-deep)",
                config.checkpoint_phase_acc_target,
                &self.set_phase_inputs,
                &ctx,
            );
        }
        // The shared 5-call save sequence: fresh per-step history binaries (kept as
        // history rather than overwriting the fixed files), the LR-schedule step (for
        // resume), the canonical model/optim mirror, and history prune. `ckpt` is rebuilt
        // here for the reconstruction sample's output directory below.
        let ckpt = format!("e{epoch}-it{}", st.total_batch_iterations);
        train_harness::save_checkpoint(
            app_args,
            epoch,
            st.total_batch_iterations,
            &model,
            &st.optim,
            config.run.checkpoint_history_limit,
        );

        // On the very first checkpoint, also emit the ground-truth
        // quantized song so the reconstructions can be compared
        // side-by-side against the actual (quantized) input.
        if epoch == st.initial_epoch + 1 {
            crate::utils::auto_encode::emit_quantized_song(
                &self.sample_channels,
                &config.note_sequence_config,
                &app_args
                    .artifacts_path
                    .join(format!("{}quantized-song", app_args.prefix())),
            );
        }

        let sample_dir = app_args
            .artifacts_path
            .join(format!("{}sample-{ckpt}", app_args.prefix()));
        crate::utils::auto_encode::reconstruct_song(
            &model.valid(),
            self.model_config,
            &self.sample_channels,
            &config.outer_io,
            &config.note_sequence_config,
            &self.valid_device,
            &sample_dir,
            &mut st.rng,
        );
        log::info!("saved reconstruction sample to {sample_dir:?}");

        // Optional per-checkpoint sweep (gated by `lane_sweep_at_checkpoint`):
        // refresh the unbiased `lane_sweep_*` ceiling against the just-checkpointed
        // weights. Reseeds from `lane_sweep_seed`, so a `lane_sweep_limit`ed sweep
        // revisits the same subset every checkpoint. Run before the `lane_ceiling`
        // logging below so the latter reflects the freshly-swept scores.
        if config.lane_sweep_at_checkpoint {
            run_lane_sweep(
                &model.valid(),
                self.model_config,
                config,
                &self.valid_device,
                &st.lane_scores,
                &mut st.lane_catalog,
                &mut st.log_acc_writer,
                st.total_batch_iterations,
                epoch * config.run.batch_size,
            );
        }

        // Per-lane loss "ceiling" curve: high percentiles of per-lane mean loss
        // across every lane seen so far (the accuracy floor ↔ loss ceiling). An
        // old lane's score reflects an older model, so this lags by up to ~one
        // corpus pass — it's a trend indicator, not an instantaneous snapshot.
        // Also logs the score (mean_loss × reachable depth) percentiles, the
        // Phase-2 sampling key, for comparison. Snapshot under one brief lock.
        {
            let scores = st.lane_scores.lock().expect("lane scores mutex poisoned");
            if !scores.is_empty() {
                let qs = [0.50, 0.90, 0.95, 0.99, 1.0];
                let labels = ["p50", "p90", "p95", "p99", "max"];
                let loss_pcts = scores.mean_loss_percentiles(&qs);
                let score_pcts = scores.score_percentiles(&qs);
                let mut ceil_w: HashMap<String, f32> = HashMap::new();
                for (l, v) in labels.iter().zip(loss_pcts.iter()) {
                    ceil_w.insert((*l).to_string(), *v);
                }
                ceil_w.insert("lanes_seen".into(), scores.len() as f32);
                st.log_acc_writer
                    .add_scalars("lane_ceiling", &ceil_w, st.total_batch_iterations);
                let mut score_w: HashMap<String, f32> = HashMap::new();
                for (l, v) in labels.iter().zip(score_pcts.iter()) {
                    score_w.insert((*l).to_string(), *v);
                }
                st.log_acc_writer
                    .add_scalars("lane_score", &score_w, st.total_batch_iterations);
                log::info!(
                    "lane ceiling (mean-loss) p50/p90/p95/p99/max = {:0>6.3}/{:0>6.3}/{:0>6.3}/{:0>6.3}/{:0>6.3} over {} lanes",
                    loss_pcts[0],
                    loss_pcts[1],
                    loss_pcts[2],
                    loss_pcts[3],
                    loss_pcts[4],
                    scores.len(),
                );
            }
        }
        // Corpus-wide training-frontier snapshot (catalog just refreshed by the
        // optional sweep; the online records advanced the trained depths).
        log_frontier(
            &st.lane_catalog,
            &st.lane_scores.lock().expect("lane scores mutex poisoned"),
            config.max_consecutive_patches,
            &mut st.log_acc_writer,
            st.total_batch_iterations,
        );
        // Persist the ceiling accumulation so the periodic restart resumes it.
        if let Err(e) = st
            .lane_scores
            .lock()
            .expect("lane scores mutex poisoned")
            .save(&self.lane_scores_path)
        {
            log::warn!(
                "failed to save lane scores to {:?}: {e}",
                self.lane_scores_path
            );
        }
        // Persist the lane catalog (the full, name-carrying `lane_catalog`, built up
        // front + merged by the sweep) so a restart resumes the whole lane universe
        // with its filenames. (The hunter's own copy lacks names, so don't save it.)
        if let Err(e) = st.lane_catalog.save(&self.lane_catalog_path) {
            log::warn!(
                "failed to save lane catalog to {:?}: {e}",
                self.lane_catalog_path
            );
        }

        st.checkpoint_timing = tokio::time::Instant::now();

        // Graceful finalize for the RAM-leak mitigation: now that a fresh
        // checkpoint (model/optim/step + lane scores) is on disk, exit if this
        // process has run past its wall-clock cap. The outer `while` loop
        // relaunches and resumes seamlessly from the just-saved state.
        if train_harness::runtime_capped(&st.train_start, config.run.max_runtime_secs) {
            log::info!(
                "max_runtime_secs reached ({}s ≥ {}s) at e {epoch}/it {} — finalizing for restart",
                st.train_start.elapsed().as_secs(),
                config.run.max_runtime_secs.unwrap(),
                st.total_batch_iterations,
            );
            return (model, true);
        }
        (model, false)
    }
}

/// The blocking training driver: build the [`Env`], load the model, build the
/// [`TrainerState`] (optimizer, counters, lane machinery, prefetch worker) and run
/// epochs until natural completion or the `max_runtime_secs` finalize. Runs inside
/// `tokio::task::block_in_place` (the prefetch worker is spawned onto the surrounding
/// runtime; the batch channel is bridged with `Handle::current().block_on`).
pub(super) fn run_training(
    config: &TrainingConfig,
    model_config: &SoftVqVaeConfig,
    train_device: &Device,
    app_args: &AppArgs,
    log_dir: &Path,
    data_device: &Device,
    rng: ChaCha8Rng,
) {
    let env = Env::new(
        config,
        model_config,
        app_args,
        train_device.clone(),
        data_device.clone(),
    );

    // load (or init and save) model and optimizer.
    let mut model: SoftVqVaeModel = app_args.load_or_save_model(model_config, train_device);
    log::info!("Number of parameters: {}", model.num_params());

    let mut st = env.init_state(&model, log_dir, rng);

    log::info!("starting training loop");
    loop {
        let (model_, outcome) = env.run_epoch(&mut st, model);
        model = model_;
        match outcome {
            EpochOutcome::Continue => {}
            EpochOutcome::Completed | EpochOutcome::RuntimeCapped => break,
        }
    }
    log::info!("finished training");
}
