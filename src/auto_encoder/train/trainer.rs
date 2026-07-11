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
pub(super) enum EpochOutcome {
    /// Keep looping.
    Continue,
    /// All `num_epochs` finished — the `COMPLETE` sentinel was written so the outer
    /// restart loop stops instead of relaunching a finished run.
    Completed,
    /// `max_runtime_secs` reached right after a checkpoint — finalize (exit `Ok`) so the
    /// outer restart loop relaunches and resumes from the just-saved state (the RAM-leak
    /// mitigation).
    RuntimeCapped,
}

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
    /// Completion sentinel for the restart loop: written only when the run finishes
    /// ALL `num_epochs` (not on a time-limited finalize), so an outer `while` loop can
    /// tell "relaunch me" (time finalize, exit 0, no sentinel) from "done" (sentinel
    /// present) and stop instead of tight-restarting.
    complete_path: PathBuf,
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
        let complete_path = app_args
            .artifacts_path
            .join(format!("{}COMPLETE", app_args.prefix()));

        // The held-out reconstruction sample (see the field doc).
        let sample_channels = if let Some(sample_path) = &config.sample_song_path {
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
            complete_path,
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
        let mut log_acc_writer = SummaryWriter::new(&log_dir_str);
        let log_loss_writer = SummaryWriter::new(&log_dir_str);

        let optim = self.app_args.load_or_save_optim(&config.optimizer, model);

        let metric_meta = MetricMetadata {
            progress: Progress::new(0, 1, None),
            iteration: Some(0),
            lr: Some(config.lr.get_lr(0)),
        };

        // Resume counters from the newest on-disk checkpoint, if the artifacts dir
        // already holds history (the canonical model/optim were loaded above from
        // the canonical copy → that same newest checkpoint). A fresh dir starts at 0.
        let (epoch, total_batch_iterations) = match self.app_args.latest_checkpoint() {
            Some((e, s)) => {
                log::info!(
                    "resuming AE from checkpoint e{e}-it{s} (continuing at epoch {})",
                    e + 1
                );
                (e, s)
            }
            None => (0, 0),
        };

        let lane_scores = Arc::new(Mutex::new(LaneScores::load(&self.lane_scores_path)));

        // Clear any stale completion sentinel at startup so it reflects only this run.
        let _ = std::fs::remove_file(&self.complete_path);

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
                epoch * config.batch_size,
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
        let _prefetch_handle = tokio::runtime::Handle::current().spawn(lane_hunter.prefetch_worker(
            lane_scores.clone(),
            shared_epoch.clone(),
            config.batch_size,
            config.max_consecutive_patches,
            config.seed ^ 0x1a2e_5c3d_7b9f_4e61,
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
            ((config.batch_size * config.outer_io.patch_dim) / 3)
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
        if st.epoch > config.num_epochs {
            // Natural completion (all epochs done) — drop the sentinel so the outer
            // restart loop stops instead of relaunching a finished run.
            let _ = std::fs::write(&self.complete_path, b"done\n");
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

        let (model, encoder_caches, decoder_caches, batch_lanes) =
            self.train_lane_batch(st, model);
        let mut model =
            self.run_change_phase(st, model, encoder_caches, decoder_caches, &batch_lanes);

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
                    self.set_phase_inputs_valid.as_ref().map(|(null_v, instr_v)| {
                        let instr_probe = select_instr_batch(
                            instr_v,
                            &st.wide_instr_shuffle,
                            &mut st.wide_instr_cursor,
                            config.wide_phase_max_batch,
                        );
                        let accs = probe_wide_acc(&model, null_v, &instr_probe, 0., false, &ctx);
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
                    self.set_phase_inputs_valid.as_ref().map(|(null_v, instr_v)| {
                        let instr_probe = select_instr_batch(
                            instr_v,
                            &st.wide_instr_shuffle,
                            &mut st.wide_instr_cursor,
                            config.wide_phase_max_batch,
                        );
                        let accs = probe_wide_acc(&model, null_v, &instr_probe, 0., false, &ctx);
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
                    self.set_phase_inputs_valid.as_ref().map(|(null_v, instr_v)| {
                        let instr_probe = select_instr_batch(
                            instr_v,
                            &st.wide_instr_shuffle,
                            &mut st.wide_instr_cursor,
                            config.wide_phase_max_batch,
                        );
                        let accs = probe_wide_acc(&model, null_v, &instr_probe, 0., false, &ctx);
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
/// scalars and reads them in a single sync (32→1 per logged step). REGISTRATION ORDER
/// MUST match the destructuring order. `output.loss` is clone+`.inner()`'d so the
/// autodiff graph tensor survives for `backward()` — it is returned alongside the
/// scalars. Every registered tensor is on the inner backend (metrics from
/// `regression_loss`, loss/tau via `.inner()`) → the Transaction is homogeneous
/// (audited in debug). `tau_logit` is the codebook's current (inner) temperature param.
fn read_step_metrics(
    output: RegressionOutputVae,
    tau_logit: Tensor<1>,
) -> (Tensor<1>, StepMetrics) {
    crate::utils::debug_assert_inner(&output.instruments_acc);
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
    ]: [burn::tensor::TensorData; 32] = burn::tensor::Transaction::default()
        .register(output.loss.clone().inner())
        .register(output.mi_loss)
        .register(output.notes_on_loss)
        .register(output.restrike_loss)
        .register(output.instruments_loss)
        .register(output.instruments_acc)
        .register(output.notes_on_active_acc)
        .register(output.notes_on_active_count)
        .register(output.notes_on_rest_acc)
        .register(output.notes_on_rest_count)
        .register(output.notes_on_gate_recall)
        .register(output.notes_on_gate_recall_count)
        .register(output.notes_on_joint_active_acc)
        .register(output.notes_on_joint_active_count)
        .register(output.notes_on_joint_silent_acc)
        .register(output.notes_on_joint_silent_count)
        .register(output.notes_on_joint_active_settled_acc)
        .register(output.notes_on_joint_active_settled_count)
        .register(output.notes_on_joint_silent_settled_acc)
        .register(output.notes_on_joint_silent_settled_count)
        .register(output.restrike_recall)
        .register(output.restrike_recall_count)
        .register(output.restrike_specificity)
        .register(output.restrike_specificity_count)
        .register(output.stack_loss)
        .register(output.stack_recall)
        .register(output.stack_recall_count)
        .register(output.stack_specificity)
        .register(output.stack_specificity_count)
        .register(output.codebook_perplexity)
        .register(output.codebook_tick_perplexity)
        .register(tau_logit)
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
        // note: tensorboard flush may be delayed
    }
}
