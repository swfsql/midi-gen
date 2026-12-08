//! The **run harness** of the trainer (`auto_regressive/train/`): the config fields of the run
//! lifecycle, and the thin orchestration over the checkpoint primitives of [`crate::cli`].
//!
//! This module holds the logic of the resume, the checkpoint cadence, the save sequence, the
//! `COMPLETE` sentinel and the exit at `max_runtime_secs`. The restart protocol is the
//! load-bearing mitigation of the host-RAM leak.
//!
//! The low-level primitives ([`AppArgs::save_model_as`], [`AppArgs::latest_checkpoint`], the
//! load and save of the model and optim records, the checkpoint prune, …) live in
//! [`crate::cli`]. This module is only the orchestration layer above them, and the
//! [`RunConfig`] that `TrainingConfig` holds as a nested field.

#[cfg(test)]
mod tests;

use crate::cli::AppArgs;
use burn::optim::ModuleOptimizer;
use burn::prelude::*;
use burn::train::metric::NumericEntry;
use burn_mamba::burn_stack::utils::{ConstantLr, Lr};
use std::path::PathBuf;
use tokio::time::Instant;

/// The knobs of the run lifecycle. `TrainingConfig` holds them as a nested `run: RunConfig`
/// field, as it nests `io` and `optimizer`. The persisted JSON then has a `"run": { … }`
/// object. Each field has a default, so a parent can default the whole `run` field, and its
/// `new()` keeps its positional arguments.
///
/// The default of `checkpoint_secs` is `600`. The experiment config sets its own value.
#[derive(Config, Debug)]
pub struct RunConfig {
    /// The number of songs in a training batch. The trainer asserts that it is `1`, because
    /// the grid alignment needs it.
    #[config(default = 1)]
    pub batch_size: usize,

    /// The number of epochs of the run. After the last one, the trainer writes the `COMPLETE`
    /// sentinel.
    #[config(default = 2)]
    pub num_epochs: usize,

    /// The seed of the run. It seeds the device (the model init) and the RNG of the data
    /// pipeline.
    #[config(default = 0)]
    pub seed: u64,

    /// When `true`, the run ignores [`Self::seed`] and draws a new **thread-random** seed at
    /// startup. The log shows the drawn seed, so a run can be reproduced: pin that value into
    /// `seed`. Thus repeated runs explore different shuffles and inits, with no edit of the
    /// config. `false` (the default) keeps the deterministic `seed`.
    #[config(default = false)]
    pub randomize_seed: bool,

    /// A nominal learning rate. The trainer does not read it: [`Self::lr`] (the schedule) gives
    /// the rate of each training step. The field stays so that the persisted configs load.
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,

    /// The learning-rate schedule. It gives the rate of each training step to the optimizer
    /// (for example, cosine annealing with a linear warmup). The default is a constant rate.
    /// Set the warmup and the cosine decay in the `_main/config` builder.
    #[config(default = "Lr::Constant(ConstantLr::new())")]
    pub lr: Lr,

    /// The interval, in seconds, between two checkpoints of the model and the optim during
    /// training. Each checkpoint also writes a sample.
    #[config(default = 600)]
    pub checkpoint_secs: u64,

    /// The number of history checkpoint pairs (`model-*` and `optim-*`) to keep on disk. The
    /// trainer prunes the older pairs after each save. It never prunes the canonical `model`
    /// and `optim` files. `0` keeps all pairs (no prune).
    #[config(default = 5)]
    pub checkpoint_history_limit: usize,

    /// An optional **wall-clock runtime cap** for one process, in seconds. When it is set, the
    /// training loop finalizes right after a checkpoint save, once this many seconds elapsed
    /// since the process start. It returns `Ok`, so that an outer `while` loop can start it
    /// again.
    ///
    /// This is the mitigation of the long-run RAM leak, whose source (this crate or burn) is
    /// unknown. A periodic restart of the process frees the leaked memory. All run state
    /// resumes from the latest checkpoint: the model, the optim, and the global training step
    /// that drives the LR schedule. Thus the restart loses no state.
    ///
    /// The trainer checks the cap at the end of each checkpoint. Thus the cap fires within one
    /// `checkpoint_secs` of the limit (keep `checkpoint_secs` ≤ this). `None` (the default)
    /// means no cap: the run continues to `num_epochs`.
    pub max_runtime_secs: Option<u64>,

    /// Optional file name of the sample song, a `.mid` file in the corpus directory
    /// (`--corpus`). At each checkpoint, the renders start from this song. When set, the
    /// stage loads that exact song once at startup, so the sample is stable and comparable
    /// across runs.
    pub sample_song_file: Option<String>,
}

/// The result of one epoch. It drives the outer run loop.
pub enum EpochOutcome {
    /// Keep looping.
    Continue,
    /// All `num_epochs` finished. The trainer wrote the `COMPLETE` sentinel, so the outer
    /// restart loop stops and does not start a finished run again.
    Completed,
    /// The process reached `max_runtime_secs` right after a checkpoint. It finalizes (exit
    /// `Ok`), so the outer restart loop starts it again, and it resumes from the saved state
    /// (the RAM-leak mitigation).
    RuntimeCapped,
}

/// The `current` value of a burn `Numeric` metric, or `NaN` when the metric has no value yet.
/// The metric accumulates for each batch and computes its value at the end of the epoch. The
/// trainer logs through this helper.
pub fn metric_current(entry: Option<NumericEntry>) -> f64 {
    entry.map_or(f64::NAN, |entry| entry.current())
}

/// The counters that a process resumes at its start, from the newest checkpoint on disk.
pub struct Resume {
    /// The epoch of the newest checkpoint (0 if there is none). The first epoch of this
    /// process is `epoch + 1`.
    pub epoch: usize,
    /// Equal to `epoch`. `epoch == initial_epoch + 1` marks the first epoch of THIS process,
    /// which forces an initial checkpoint.
    pub initial_epoch: usize,
    /// The global training step, from 0. It drives the LR schedule and the checkpoint names.
    pub total_batch_iterations: usize,
}

/// Resumes the counters of the epoch and the training step from the newest
/// `{prefix}model-e{E}-it{S}` checkpoint. The trainer loads the model and optim *weights*
/// separately, from the canonical copy. With no checkpoint (a new run), it starts at `(0, 0)`.
pub fn resume(app_args: &AppArgs) -> Resume {
    let (epoch, total_batch_iterations) = match app_args.latest_checkpoint() {
        Some((e, s)) => (e, s),
        None => (0, 0),
    };
    Resume {
        epoch,
        initial_epoch: epoch,
        total_batch_iterations,
    }
}

/// The path of the completion sentinel (`{prefix}COMPLETE`). The trainer writes it ONLY when a
/// run finishes all `num_epochs` (see [`write_sentinel`]). A `max_runtime_secs` finalize exits
/// without it. Thus an outer `while` loop can tell "start me again" from "done".
pub fn complete_path(app_args: &AppArgs) -> PathBuf {
    app_args
        .artifacts_path
        .join(format!("{}COMPLETE", app_args.prefix()))
}

/// Deletes a stale sentinel at the process start, because a resumed run is not complete.
pub fn clear_sentinel(app_args: &AppArgs) {
    let _ = std::fs::remove_file(complete_path(app_args));
}

/// Writes the completion sentinel. The trainer calls it once, when it finishes all
/// `num_epochs`.
pub fn write_sentinel(app_args: &AppArgs) {
    let _ = std::fs::write(complete_path(app_args), b"done\n");
}

/// Whether a checkpoint is due. It is due when the periodic interval elapsed, OR on one of the
/// two **epoch-level** forcings:
///
/// - the first epoch of THIS process (`initial_epoch + 1`), so that the resumed or new state
///   is always on disk,
/// - the final epoch.
///
/// The caller checks this **for each window**, not for each epoch. Thus the two epoch clauses
/// also need `first_window_of_epoch`, because they hold for the whole epoch. Without that
/// condition, each window of that epoch would save a checkpoint pair and render the samples
/// again. Under the window curriculum, an epoch runs up to `max_consecutive_windows` windows.
/// Then each process restart would give a burst of that many checkpoints. That burst would
/// also fill the whole `checkpoint_history_limit` history with one minute of the run.
pub fn checkpoint_due(
    epoch: usize,
    initial_epoch: usize,
    num_epochs: usize,
    checkpoint_secs: u64,
    since: &Instant,
    first_window_of_epoch: bool,
) -> bool {
    since.elapsed() > std::time::Duration::from_secs(checkpoint_secs)
        || (first_window_of_epoch && (epoch == initial_epoch + 1 || epoch == num_epochs))
}

/// The checkpoint save sequence of 5 calls, with `ckpt = "e{epoch}-it{step}"`:
///
/// 1. Save a new history pair for the training step (`model-{ckpt}` and `optim-{ckpt}`), in
///    two calls.
/// 2. Save the record of the training step.
/// 3. Copy the pair onto the canonical `model` and `optim`.
/// 4. Delete the older history past `history_limit`. This never deletes the newest pair.
pub fn save_checkpoint<M: Module>(
    app_args: &AppArgs,
    epoch: usize,
    step: usize,
    model: &M,
    optim: &ModuleOptimizer,
    history_limit: usize,
) {
    let ckpt = format!("e{epoch}-it{step}");
    app_args.save_model_as(&format!("model-{ckpt}"), model);
    app_args.save_optim_as(&format!("optim-{ckpt}"), optim);
    app_args.save_step(step);
    app_args.update_canonical(&ckpt);
    app_args.prune_checkpoints(history_limit);
}

/// Whether this process reached its `max_runtime_secs` cap and should finalize for the
/// restart loop. With `None` (no cap), it is never true.
pub fn runtime_capped(train_start: &Instant, max_runtime_secs: Option<u64>) -> bool {
    max_runtime_secs.is_some_and(|limit| train_start.elapsed().as_secs() >= limit)
}
