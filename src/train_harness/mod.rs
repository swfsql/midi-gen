//! Shared **run harness** for both trainers (AE `auto_encoder/train/` and AR
//! `auto_regressive/train/`): the run-lifecycle config fields plus the thin orchestration
//! over the checkpoint primitives in [`crate::cli`]. The AE and AR trainers each used to
//! hand-roll the identical resume / checkpoint-cadence / save-sequence / `COMPLETE`-sentinel
//! / `max_runtime_secs`-finalize logic; the bugs that live there (the restart protocol is the
//! load-bearing mitigation for the host-RAM leak) had to be fixed twice. This module hosts
//! that logic once.
//!
//! The low-level primitives ([`AppArgs::save_model_as`], [`AppArgs::latest_checkpoint`], the
//! model/optim record load+save, the checkpoint prune, …) already live in [`crate::cli`]; this
//! is only the orchestration layer above them, plus the shared [`RunConfig`] both
//! `TrainingConfig`s embed as a nested field.

#[cfg(test)]
mod tests;

use crate::cli::AppArgs;
use burn::optim::ModuleOptimizer;
use burn::prelude::*;
use burn::train::metric::NumericEntry;
use burn_mamba::burn_stack::utils::{ConstantLr, Lr};
use std::path::PathBuf;
use tokio::time::Instant;

/// Run-lifecycle knobs shared by the AE and AR `TrainingConfig`s (embedded as a nested
/// `run: RunConfig` field — idiomatic here, since `io`/`optimizer` already nest, so the
/// persisted JSON simply gains a `"run": { … }` object). All fields are defaulted, so a parent
/// can default the whole `run` field and its `new()` positional args are unchanged.
///
/// `checkpoint_secs`'s default (`600`) is the AE value; the AR builder sets `300` explicitly
/// (its historical value) — every other field's default is identical across the two stages.
#[derive(Config, Debug)]
pub struct RunConfig {
    #[config(default = 1)]
    pub batch_size: usize,

    #[config(default = 2)]
    pub num_epochs: usize,

    #[config(default = 0)]
    pub seed: u64,

    /// When `true`, ignore [`Self::seed`] and draw a fresh **thread-random** seed at
    /// startup instead (logged so a run can still be reproduced by pinning it back into
    /// `seed`). Lets repeated runs explore different shuffles / inits without editing
    /// the config. `false` (default) keeps the deterministic `seed`.
    #[config(default = false)]
    pub randomize_seed: bool,

    /// Nominal/legacy learning rate. Superseded by [`Self::lr`] (the schedule)
    /// for the actual per-training-step rate; kept for back-compat of persisted configs.
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,

    /// Learning-rate schedule driving the per-training-step rate passed to the optimizer
    /// (e.g. cosine annealing with linear warmup). Defaults to a constant rate so
    /// existing configs behave unchanged; override in the `_main/config` builder for
    /// warmup + cosine decay.
    #[config(default = "Lr::Constant(ConstantLr::new())")]
    pub lr: Lr,

    /// How often (seconds) to checkpoint model+optim (and emit a sample) during training.
    #[config(default = 600)]
    pub checkpoint_secs: u64,

    /// How many historical per-training-step checkpoint pairs (`model-*`/`optim-*`) to
    /// keep on disk; older ones are pruned after each save. The canonical
    /// `model`/`optim` files are never pruned. `0` = keep all (no pruning).
    #[config(default = 5)]
    pub checkpoint_history_limit: usize,

    /// Optional **wall-clock runtime cap** for a single process, in seconds. When set,
    /// the training loop finalizes gracefully (right after a checkpoint save) once this
    /// many seconds have elapsed since the process started, returning `Ok` so an outer
    /// `while` loop can relaunch it. This is the mitigation for the long-run RAM leak
    /// (ours or burn's, unknown): periodically restarting the process sheds the leaked
    /// memory, and all run state — model/optim, the global training step / LR / tau schedule, and
    /// any per-lane ceiling — resumes from the latest checkpoint, so the restart is
    /// seamless. The cap is checked at the end of each checkpoint, so it fires within one
    /// `checkpoint_secs` of the limit (keep `checkpoint_secs` ≤ this). `None` (default) =
    /// no cap (run to `num_epochs`).
    pub max_runtime_secs: Option<u64>,

    /// Optional file name of the sample song, a `.mid` file in the corpus directory
    /// (`--corpus`). At each checkpoint, the renders start from this song. When set, the
    /// stage loads that exact song once at startup, so the sample is stable and comparable
    /// across runs.
    pub sample_song_file: Option<String>,
}

/// The result of one epoch, driving the outer run loop. Shared so both trainers name the
/// same three terminal states (the AE consumes it directly; the AR uses `break`).
pub enum EpochOutcome {
    /// Keep looping.
    Continue,
    /// All `num_epochs` finished — the `COMPLETE` sentinel was written so the outer restart
    /// loop stops instead of relaunching a finished run.
    Completed,
    /// `max_runtime_secs` reached right after a checkpoint — finalize (exit `Ok`) so the
    /// outer restart loop relaunches and resumes from the just-saved state (the RAM-leak
    /// mitigation).
    RuntimeCapped,
}

/// Current value of a burn `Numeric` metric, `NaN` when the metric has nothing yet (it only
/// accumulates per batch and computes its value at epoch end). Mirrors the same helper in the
/// burn-mamba examples (`examples/common/training.rs`); both trainers log through it.
pub fn metric_current(entry: Option<NumericEntry>) -> f64 {
    entry.map_or(f64::NAN, |entry| entry.current())
}

/// Counters resumed from the newest on-disk checkpoint at process start.
pub struct Resume {
    /// Newest checkpoint's epoch (0 if none). The trainer increments to `epoch + 1` for its
    /// first epoch of this process.
    pub epoch: usize,
    /// `= epoch`; `epoch == initial_epoch + 1` marks THIS process's first epoch (forces an
    /// initial checkpoint).
    pub initial_epoch: usize,
    /// Global, 0-indexed training step (drives the LR/tau schedules + checkpoint names).
    pub total_batch_iterations: usize,
}

/// Resume the epoch/training-step counters from the newest `{prefix}model-e{E}-it{S}`
/// checkpoint (the model/optim *weights* themselves are loaded separately from the canonical copy). `None`
/// (fresh run) starts at `(0, 0)`.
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

/// The completion-sentinel path (`{prefix}COMPLETE`). Written ONLY when a run finishes all
/// `num_epochs` (see [`write_sentinel`]); a `max_runtime_secs` finalize exits without it, so
/// an outer `while` loop distinguishes "relaunch me" from "done".
pub fn complete_path(app_args: &AppArgs) -> PathBuf {
    app_args
        .artifacts_path
        .join(format!("{}COMPLETE", app_args.prefix()))
}

/// Clear any stale sentinel at process start (a resumed/relaunched run is not complete).
pub fn clear_sentinel(app_args: &AppArgs) {
    let _ = std::fs::remove_file(complete_path(app_args));
}

/// Write the completion sentinel (called once, on finishing all `num_epochs`).
pub fn write_sentinel(app_args: &AppArgs) {
    let _ = std::fs::write(complete_path(app_args), b"done\n");
}

/// Whether a checkpoint is due: the periodic interval elapsed, OR one of the two
/// **epoch-level** forcings — it is THIS process's first epoch (`initial_epoch + 1`, so the
/// resumed/fresh state is always captured) or the final epoch.
///
/// The caller checks this **per window**, not per epoch, so the two epoch clauses also need
/// `first_window_of_epoch`: they hold for the whole epoch, and without that condition every
/// window of that epoch would save a checkpoint pair and re-render the samples. Under the window
/// curriculum an epoch runs up to `max_consecutive_windows` windows, so the unconditional form
/// turned each process restart into a burst of that many checkpoints (which also flushed the whole
/// `checkpoint_history_limit` history to one minute of the run).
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

/// The shared 5-call checkpoint save sequence: a fresh per-training-step history pair
/// (`model-{ckpt}`/`optim-{ckpt}`), the training-step record, mirror into the canonical
/// `model`/`optim`, then prune older history beyond `history_limit` (the just-saved newest is
/// never pruned). `ckpt = "e{epoch}-it{step}"`.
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

/// Whether this process has hit its `max_runtime_secs` cap and should finalize for the
/// restart loop. `None` = no cap (never true).
pub fn runtime_capped(train_start: &Instant, max_runtime_secs: Option<u64>) -> bool {
    max_runtime_secs.is_some_and(|limit| train_start.elapsed().as_secs() >= limit)
}
