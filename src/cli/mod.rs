//! CLI plumbing for midi-gen, adapted from `burn-mamba/examples/common/cli.rs`.
//!
//! Parses arguments into [`AppArgs`] (including a [`Stage`] selector, since
//! midi-gen is a single binary with several tasks), manages the artifacts
//! directory, and loads/saves the training config, model config, model weights,
//! and optimizer state. Model and optimizer state is persisted with the burnpack
//! [`store`](burn::store) format.

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::optim::{AdamWConfig, ModuleOptimizer};
use burn::prelude::*;
use burn::store::ModuleRecord;
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// A model config that can build its module on a device — the seam the generic
/// load/save helpers use to stay model-agnostic. Mirrors the burn-mamba
/// `ModelConfigExt`.
pub trait ModelConfigExt: Config {
    /// The module type this config builds.
    type Model: Module;
    /// Allocate and initialise the model on `device`.
    fn init(&self, device: &Device) -> Self::Model;
}

impl ModelConfigExt for crate::auto_encoder::SoftVqVaeConfig {
    type Model = crate::auto_encoder::SoftVqVaeModel;
    fn init(&self, device: &Device) -> Self::Model {
        // inherent `init` wins over the trait method, so this delegates.
        self.init(device)
    }
}

impl ModelConfigExt for crate::auto_regressive::AutoRegressiveConfig {
    type Model = crate::auto_regressive::AutoRegressive;
    fn init(&self, device: &Device) -> Self::Model {
        self.init(device)
    }
}

/// Which stage/task the binary runs (single binary, several tasks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// VQ-VAE auto-encoder. `--training` trains it; `--inference` reconstructs
    /// songs to `.mid`.
    Ae,
    /// Autoregressive Mamba-3. `--training` trains it; `--inference` generates
    /// `.mid` (needs a trained auto-encoder; see `--ae-artifacts-path`).
    Ar,
    /// Sanity dumps (quantization / note-sequence) — no training.
    Sanity,
}

impl Stage {
    fn parse(s: &str) -> Result<Self, &'static str> {
        match s {
            "ae" | "auto-encoder" => Ok(Stage::Ae),
            "ar" | "auto-regressive" => Ok(Stage::Ar),
            "sanity" => Ok(Stage::Sanity),
            _ => Err("--stage must be one of: ae, ar, sanity"),
        }
    }
}

/// The `--help` text describing every flag and the train/infer/config flow.
pub const HELP: &str = "\
midi-gen

Generate MIDI songs with a two-stage Mamba-3 model (VQ-VAE auto-encoder + an
autoregressive latent model). Models, optimizers, and configurations are
persisted in an artifacts directory.

USAGE:
    midi-gen [OPTIONS] [-- <EXTRA_ARGS>...]

When neither --training nor --inference is provided, the program exits after
handling configuration logic.

FLAGS:
    -h, --help                  Show this help message and exit

OPTIONS:
    -s, --stage <STAGE>         Which stage to run: ae | ar | sanity (default: ae)
    -t, --training              Run training (creates or updates model / optimizer)
    -i, --inference             Run inference (AE: reconstruct; AR: generate) after
                                training (if both flags) or immediately
    -r, --remove-artifacts      Delete existing model and optimizer files from the
                                artifacts directory before training
    -c, --training-config <PATH>
                                Load training configuration from this file
                                (overrides any config in the artifacts directory)
    -m, --model-config <PATH>   Load model configuration from this file
                                (overrides any config in the artifacts directory)
    -a, --artifacts-path <PATH>
                                Directory where configurations, model weights, and
                                optimizer state are saved and loaded. Created if
                                missing. Defaults to a fresh temporary directory
                                (path will be printed).
        --ae-artifacts-path <PATH>
                                For --stage ar: the auto-encoder artifacts directory
                                to load the trained VQ-VAE (model + model_config)
                                from. Defaults to --artifacts-path.

ARGS:
    -- <EXTRA_ARGS>             All arguments after -- are forwarded verbatim.
";

/// Parsed command-line arguments. For field descriptions, see [`HELP`].
#[derive(Debug)]
pub struct AppArgs {
    /// Which stage/task to run.
    pub stage: Stage,
    /// Whether to run training.
    pub training: bool,
    /// Whether to run inference.
    pub inference: bool,
    /// Whether to delete existing model/optim artifacts before training.
    pub remove_artifacts: bool,
    /// Optional path to load the training config from.
    pub training_config: Option<PathBuf>,
    /// Optional path to load the model config from.
    pub model_config: Option<PathBuf>,
    /// Directory for configs, model weights, and optimizer state.
    pub artifacts_path: PathBuf,
    /// For `--stage ar`: auto-encoder artifacts directory (defaults to
    /// [`Self::artifacts_path`]).
    pub ae_artifacts_path: PathBuf,
    /// Arguments after `--`, forwarded verbatim to downstream processing.
    pub extra_args: Vec<OsString>,
}

impl AppArgs {
    /// Parse [`AppArgs`] from `std::env::args_os` (handles `--`, `-h/--help`).
    pub fn parse() -> Result<Self, pico_args::Error> {
        let mut args: Vec<_> = std::env::args_os().collect();
        args.remove(0); // remove the executable path.

        // Find and process `--`.
        let extra_args = if let Some(dash_dash) = args.iter().position(|arg| arg == "--") {
            let later_args = args.drain(dash_dash + 1..).collect();
            args.pop(); // remove the `--`
            later_args
        } else {
            Vec::new()
        };

        let mut pargs = pico_args::Arguments::from_vec(args);

        if pargs.contains(["-h", "--help"]) {
            println!("{}", HELP);
            std::process::exit(0);
        }

        let stage = pargs
            .opt_value_from_fn(["-s", "--stage"], |s: &str| Stage::parse(s))?
            .unwrap_or(Stage::Ae);

        let artifacts_path = pargs
            .opt_value_from_os_str(["-a", "--artifacts-path"], parse_path)?
            .unwrap_or_else(|| {
                let name = format!("{}-", std::env!("CARGO_PKG_NAME"));
                let tmp = temp_dir::TempDir::with_prefix(name)
                    .expect("Failed to create the temporary directory")
                    .dont_delete_on_drop();
                let path = tmp.path();
                println!("new artifacts directory: {path:?}");
                path.into()
            });
        let ae_artifacts_path = pargs
            .opt_value_from_os_str("--ae-artifacts-path", parse_path)?
            .unwrap_or_else(|| artifacts_path.clone());

        let args = AppArgs {
            stage,
            training_config: pargs
                .opt_value_from_os_str(["-c", "--training-config"], parse_path)?,
            model_config: pargs.opt_value_from_os_str(["-m", "--model-config"], parse_path)?,
            artifacts_path,
            ae_artifacts_path,
            // must parse flags after values
            training: pargs.contains(["-t", "--training"]),
            inference: pargs.contains(["-i", "--inference"]),
            remove_artifacts: pargs.contains(["-r", "--remove-artifacts"]),
            extra_args,
        };

        let remaining = pargs.finish();
        if !remaining.is_empty() {
            panic!("unused arguments: {remaining:?}");
        }

        Ok(args)
    }

    /// Filename prefix namespacing this run's artifacts so an AE and an AR run can
    /// share one artifacts directory without clobbering each other: `ae-` for the
    /// auto-encoder stage, `ar-` for the auto-regressive stage. Applied to every
    /// persisted model/config/optim/state file and every created sub-directory
    /// (`{prefix}sample-…`, `{prefix}quantized-song`). The AE-artifacts loaders
    /// (`load_ae_*`) always use the `ae-` prefix regardless of the current stage.
    pub fn prefix(&self) -> &'static str {
        match self.stage {
            Stage::Ae => "ae-",
            Stage::Ar => "ar-",
            Stage::Sanity => "",
        }
    }

    /// Create the artifacts directory (removing model/optim first if requested).
    pub fn create_artifact_dir(&self) {
        create_artifact_dir(
            &self.artifacts_path,
            self.prefix(),
            self.remove_artifacts && self.training,
        )
    }

    /// Save the training config into the artifacts directory.
    pub fn save_training_config(&self, training_config: &impl Config) {
        let path = self
            .artifacts_path
            .join(format!("{}{TRAINING_CONFIG_FILE}", self.prefix()));
        save_config(&path, training_config, "training config")
    }

    /// Load the training config (from `--training-config` or the artifacts dir).
    pub fn load_training_config<C: Config>(&self) -> Option<C> {
        self.training_config
            .as_ref()
            .map(|path| load_config(path, "training config").expect("training config not found"))
            .or_else(|| {
                let path = self
                    .artifacts_path
                    .join(format!("{}{TRAINING_CONFIG_FILE}", self.prefix()));
                load_config(&path, "training config")
            })
    }

    /// Save the model config into the artifacts directory.
    pub fn save_model_config(&self, model_config: &impl Config) {
        let path = self
            .artifacts_path
            .join(format!("{}{MODEL_CONFIG_FILE}", self.prefix()));
        save_config(&path, model_config, "model config")
    }

    /// Load the model config (from `--model-config` or the artifacts dir).
    pub fn load_model_config<C: ModelConfigExt>(&self) -> Option<C> {
        self.model_config
            .as_ref()
            .map(|path| load_config::<C>(path, "model config").expect("model config not found"))
            .or_else(|| {
                let path = self
                    .artifacts_path
                    .join(format!("{}{MODEL_CONFIG_FILE}", self.prefix()));
                load_config::<C>(&path, "model config")
            })
    }

    /// Load the auto-encoder model config from the AE artifacts directory.
    pub fn load_ae_model_config<C: ModelConfigExt>(&self) -> Option<C> {
        let path = self
            .ae_artifacts_path
            .join(format!("ae-{MODEL_CONFIG_FILE}"));
        load_config::<C>(&path, "ae model config")
    }

    /// Load the auto-encoder **training** config from the AE artifacts directory.
    ///
    /// This is the source of truth for the data-layout [`OuterConfig`] the AE was
    /// trained under (latent dim, fingers/bins, sticky assignment, …); the AR side
    /// must drive its data pipeline with the *same* layout so the loaded encoder
    /// sees in-distribution inputs.
    pub fn load_ae_training_config<C: Config>(&self) -> Option<C> {
        let path = self
            .ae_artifacts_path
            .join(format!("ae-{TRAINING_CONFIG_FILE}"));
        load_config::<C>(&path, "ae training config")
    }

    /// Save the model weights into the artifacts directory.
    pub fn save_model(&self, model: &impl Module) {
        save_model(
            &self.artifacts_path,
            &format!("{}{MODEL_NAME}", self.prefix()),
            model,
        )
    }

    /// Load model weights from the artifacts directory, if present.
    pub fn load_model<C: ModelConfigExt>(
        &self,
        model_config: &C,
        device: &Device,
    ) -> Option<C::Model> {
        load_model(
            &self.artifacts_path,
            &format!("{}{MODEL_NAME}", self.prefix()),
            model_config,
            device,
        )
    }

    /// Load the model if saved, otherwise initialise a new one and save it.
    pub fn load_or_save_model<C: ModelConfigExt>(
        &self,
        model_config: &C,
        device: &Device,
    ) -> C::Model {
        self.load_model(model_config, device).unwrap_or_else(|| {
            println!("Initializing new model");
            let model_init = model_config.init(device);
            self.save_model(&model_init);
            model_init
        })
    }

    /// Load the trained auto-encoder model from the AE artifacts directory.
    pub fn load_ae_model<C: ModelConfigExt>(
        &self,
        model_config: &C,
        device: &Device,
    ) -> Option<C::Model> {
        load_model(
            &self.ae_artifacts_path,
            &format!("ae-{MODEL_NAME}"),
            model_config,
            device,
        )
    }

    /// Save the optimizer state into the artifacts directory.
    pub fn save_optim(&self, optim: &ModuleOptimizer) {
        save_optim(
            &self.artifacts_path,
            &format!("{}{OPTIM_NAME}", self.prefix()),
            optim,
        )
    }

    /// Save model weights into the artifacts directory under a custom base name
    /// (e.g. a per-checkpoint `model-e{epoch}-it{step}`), stage-prefixed like the
    /// canonical [`MODEL_NAME`] file but kept separate from it. The written file is
    /// marked **read-only** — history checkpoints are immutable snapshots (only
    /// `prune_checkpoints` removes them; unlinking is unaffected by file perms).
    pub fn save_model_as(&self, name: &str, model: &impl Module) {
        let base = format!("{}{name}", self.prefix());
        save_model(&self.artifacts_path, &base, model);
        set_readonly(&record_path(&self.artifacts_path.join(&base)));
    }

    /// Save optimizer state into the artifacts directory under a custom base name
    /// (e.g. a per-checkpoint `optim-e{epoch}-it{step}`), stage-prefixed like the
    /// canonical [`OPTIM_NAME`] file but kept separate from it. Written read-only
    /// (see [`Self::save_model_as`]).
    pub fn save_optim_as(&self, name: &str, optim: &ModuleOptimizer) {
        let base = format!("{}{name}", self.prefix());
        save_optim(&self.artifacts_path, &base, optim);
        set_readonly(&record_path(&self.artifacts_path.join(&base)));
    }

    /// Keep at most `limit` historical checkpoint pairs in the artifacts dir,
    /// deleting the oldest (by file mtime). History files are the per-step
    /// `{prefix}model-*` / `{prefix}optim-*` binaries written by
    /// [`Self::save_model_as`] / [`Self::save_optim_as`]; the canonical
    /// `{prefix}model` / `{prefix}optim` files are **never** touched. `limit == 0`
    /// disables pruning (keep all history). Scans the directory each call, so it
    /// also reclaims history left by an earlier (resumed) run.
    pub fn prune_checkpoints(&self, limit: usize) {
        if limit == 0 {
            return;
        }
        let ext = RECORD_EXT;
        let model_prefix = format!("{}{MODEL_NAME}-", self.prefix());
        let suffix = format!(".{ext}");

        // Collect history model files as (ckpt_name, mtime). The trailing `-` in
        // `model_prefix` excludes the canonical `{prefix}model.{ext}` (a separate
        // copy, not a history file) and the `{prefix}model_config.json` files.
        let read = match std::fs::read_dir(&self.artifacts_path) {
            Ok(r) => r,
            Err(e) => {
                log::warn!(
                    "prune_checkpoints: cannot read {:?}: {e}",
                    self.artifacts_path
                );
                return;
            }
        };
        let mut ckpts: Vec<(String, std::time::SystemTime)> = Vec::new();
        for entry in read.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let Some(rest) = name.strip_prefix(&model_prefix) else {
                continue;
            };
            let Some(ckpt) = rest.strip_suffix(&suffix) else {
                continue;
            };
            let mtime = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            ckpts.push((ckpt.to_string(), mtime));
        }
        if ckpts.len() <= limit {
            return;
        }
        // Oldest first; drop everything beyond the newest `limit`. The newest
        // (the one mirrored into the canonical files) is always within `limit`
        // (>= 1 here), so it is never removed.
        ckpts.sort_by_key(|(_, mtime)| *mtime);
        let remove_count = ckpts.len() - limit;
        for (ckpt, _) in ckpts.into_iter().take(remove_count) {
            let model = self
                .artifacts_path
                .join(format!("{}{MODEL_NAME}-{ckpt}{suffix}", self.prefix()));
            let optim = self
                .artifacts_path
                .join(format!("{}{OPTIM_NAME}-{ckpt}{suffix}", self.prefix()));
            log::info!("pruning old checkpoint {ckpt:?}: {model:?}, {optim:?}");
            std::fs::remove_file(&model).ok();
            std::fs::remove_file(&optim).ok();
        }
    }

    /// Mirror the newest checkpoint pair `{prefix}model-{ckpt}` /
    /// `{prefix}optim-{ckpt}` into the canonical `{prefix}model` / `{prefix}optim`
    /// files, so loading the canonical name always yields the newest weights.
    ///
    /// Implemented as a plain **file copy** (not a symlink) to stay portable:
    /// Windows symlink creation needs a special privilege, whereas a copy works
    /// everywhere and keeps the canonical files self-contained. The canonical
    /// files are the mutable "latest" pointer; the history snapshots stay
    /// read-only and immutable.
    pub fn update_canonical(&self, ckpt: &str) {
        let ext = RECORD_EXT;
        for base in [MODEL_NAME, OPTIM_NAME] {
            let src = self
                .artifacts_path
                .join(format!("{}{base}-{ckpt}.{ext}", self.prefix()));
            let dst = self
                .artifacts_path
                .join(format!("{}{base}.{ext}", self.prefix()));
            // Remove any existing canonical first: a prior copy may have inherited
            // the source's read-only bit, which would make `copy` fail to truncate
            // it (unlinking ignores the read-only bit).
            std::fs::remove_file(&dst).ok();
            if let Err(e) = std::fs::copy(&src, &dst) {
                log::warn!("update_canonical: copy {src:?} -> {dst:?} failed: {e}");
                continue;
            }
            // Keep the canonical writable — only the history snapshots are frozen.
            set_writable(&dst);
        }
    }

    /// Scan the artifacts dir for per-step history checkpoints
    /// `{prefix}model-e{epoch}-it{step}.{ext}` and return the `(epoch, step)` of
    /// the newest (largest `step`), or `None` when there is no history to resume
    /// from. Used to continue a run started against a pre-existing directory.
    pub fn latest_checkpoint(&self) -> Option<(usize, usize)> {
        let ext = RECORD_EXT;
        let model_prefix = format!("{}{MODEL_NAME}-", self.prefix());
        let suffix = format!(".{ext}");
        let mut best: Option<(usize, usize)> = None;
        for entry in std::fs::read_dir(&self.artifacts_path).ok()?.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let Some(ckpt) = name
                .strip_prefix(&model_prefix)
                .and_then(|r| r.strip_suffix(&suffix))
            else {
                continue;
            };
            if let Some((epoch, step)) = parse_ckpt(ckpt) {
                if best.map_or(true, |(_, s)| step > s) {
                    best = Some((epoch, step));
                }
            }
        }
        best
    }

    /// Persist the current global training step (the optimizer-step counter that
    /// drives the LR schedule) so a future run can resume the schedule. Writes the
    /// canonical [`TRAINING_STATE_FILE`] (latest step).
    pub fn save_step(&self, step: usize) {
        let path = self
            .artifacts_path
            .join(format!("{}{TRAINING_STATE_FILE}", self.prefix()));
        save_config(&path, &TrainingState::new(step), "training state");
    }

    /// Load the persisted global training step, or `None` if absent.
    pub fn load_step(&self) -> Option<usize> {
        let path = self
            .artifacts_path
            .join(format!("{}{TRAINING_STATE_FILE}", self.prefix()));
        load_config::<TrainingState>(&path, "training state").map(|s| s.step)
    }

    /// Load optimizer state from the artifacts directory, if present. `model` is the
    /// (already loaded) module the optimizer drives — its live `ParamId`s prune
    /// orphaned state entries from the record (see the free [`load_optim`]).
    pub fn load_optim(
        &self,
        optim_config: &AdamWConfig,
        model: &impl Module,
    ) -> Option<ModuleOptimizer> {
        load_optim(
            &self.artifacts_path,
            &format!("{}{OPTIM_NAME}", self.prefix()),
            optim_config,
            model,
        )
    }

    /// Load the optimizer if saved, otherwise initialise a new one and save it.
    pub fn load_or_save_optim(
        &self,
        optim_config: &AdamWConfig,
        model: &impl Module,
    ) -> ModuleOptimizer {
        self.load_optim(optim_config, model).unwrap_or_else(|| {
            println!("Initializing new optim");
            let optim_init = optim_config.init();
            self.save_optim(&optim_init);
            optim_init
        })
    }
}

/// `pico-args` value parser turning an `OsStr` into a `PathBuf`.
pub fn parse_path(s: &std::ffi::OsStr) -> Result<std::path::PathBuf, &'static str> {
    Ok(s.into())
}

/// Parse a checkpoint stem `e{epoch}-it{step}` (as written by the training loops)
/// into `(epoch, step)`. Returns `None` for any other shape.
fn parse_ckpt(ckpt: &str) -> Option<(usize, usize)> {
    let (epoch, step) = ckpt.strip_prefix('e')?.split_once("-it")?;
    Some((epoch.parse().ok()?, step.parse().ok()?))
}

/// Create the artifacts directory; when `delete` is set, remove any existing
/// (stage-`prefix`ed) `model`/`optim`/`training_state` files first — including
/// the per-step checkpoint history (`model-*`/`optim-*`), so a wiped run does
/// not accidentally resume from a stale epoch.
pub fn create_artifact_dir(artifact_dir: &Path, prefix: &str, delete: bool) {
    if delete {
        let model = record_path(&artifact_dir.join(format!("{prefix}{MODEL_NAME}")));
        let optim = record_path(&artifact_dir.join(format!("{prefix}{OPTIM_NAME}")));
        let state = artifact_dir.join(format!("{prefix}{TRAINING_STATE_FILE}"));
        // AE lane-sampler state (plain text, persists across restarts): wipe it too so a
        // reused dir can't resume the hunter from a stale catalog/scores against a fresh
        // model. Harmless no-ops when the files are absent (e.g. the AR stage).
        let lane_scores = artifact_dir.join(format!("{prefix}{LANE_SCORES_FILE}"));
        let lane_catalog = artifact_dir.join(format!("{prefix}{LANE_CATALOG_FILE}"));
        println!("removing {model:?}, {optim:?} and {state:?}");
        std::fs::remove_file(&model).ok();
        std::fs::remove_file(&optim).ok();
        std::fs::remove_file(&state).ok();
        std::fs::remove_file(&lane_scores).ok();
        std::fs::remove_file(&lane_catalog).ok();

        // Also clear the history pairs so `latest_checkpoint` finds nothing.
        let model_hist = format!("{prefix}{MODEL_NAME}-");
        let optim_hist = format!("{prefix}{OPTIM_NAME}-");
        if let Ok(read) = std::fs::read_dir(artifact_dir) {
            for entry in read.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with(&model_hist) || name.starts_with(&optim_hist) {
                    println!("removing history {:?}", entry.path());
                    std::fs::remove_file(entry.path()).ok();
                }
            }
        }
    }
    std::fs::create_dir_all(artifact_dir).ok();
}

/// Filename for the persisted training config.
pub const TRAINING_CONFIG_FILE: &str = "training_config.json";
/// Filename for the persisted model config.
pub const MODEL_CONFIG_FILE: &str = "model_config.json";
/// Filename for the persisted mutable training state (the global optimizer-step
/// counter that drives the LR schedule), enabling schedule-resume.
pub const TRAINING_STATE_FILE: &str = "training_state.json";
/// Filename for the AE per-lane loss "ceiling" scores
/// ([`crate::auto_encoder::lane_score::LaneScores`]) — mutable training state that
/// persists across the periodic restart, wiped on `-r` alongside model/optim/state.
pub const LANE_SCORES_FILE: &str = "lane_scores.csv";
/// Filename for the AE loss-hunting sampler's lane catalog
/// ([`crate::auto_encoder::lane_hunter::LaneHunter`]) — same lifecycle as
/// [`LANE_SCORES_FILE`].
pub const LANE_CATALOG_FILE: &str = "lane_catalog.csv";
/// Filename for the AR's `ẑ` disk-cache catalog
/// ([`crate::auto_regressive::train::z_cache::ZCacheCatalog`]) — the sole authority on
/// which songs have a cached blob (the cache directory is never scanned).
///
/// Unlike the lane files above this is NOT wiped on `-r`: the cache is derived from the
/// frozen AE, every row is gated on an AE+layout hash so a stale entry cannot be served,
/// and discarding it would cost a full corpus re-encode for no correctness benefit.
pub const Z_CACHE_CATALOG_FILE: &str = "zcache_catalog.csv";

/// Mutable training state persisted alongside the model checkpoints.
///
/// Currently just the global optimizer-step counter (the input to the LR
/// schedule). Kept as its own JSON so a future run can resume the schedule
/// without re-deriving the step from epoch/patch bookkeeping.
#[derive(Config, Debug)]
pub struct TrainingState {
    /// Global, 0-indexed optimizer step reached at the last checkpoint.
    pub step: usize,
}
/// Base filename (without extension) for the persisted model weights.
pub const MODEL_NAME: &str = "model";
/// Base filename (without extension) for the persisted optimizer state.
pub const OPTIM_NAME: &str = "optim";
/// Canonical burnpack file extension appended to the model/optim records.
///
/// `ModuleRecord`/`ModuleOptimizer` save/load auto-append this when the path
/// carries no extension; spelling it out lets the existence checks, pruning, and
/// canonical-copy logic match the files actually written.
pub const RECORD_EXT: &str = "bpk";

/// Append the recorder's file extension to a base path (avoids relying on the
/// unstable `Path::with_added_extension`).
fn record_path(base: &Path) -> PathBuf {
    let mut s = base.as_os_str().to_owned();
    s.push(".");
    s.push(RECORD_EXT);
    PathBuf::from(s)
}

/// Mark a file read-only (best-effort; logs a warning on failure). Used for the
/// immutable per-step history checkpoints. Note unlinking the file later (e.g. in
/// `prune_checkpoints`) is governed by directory write permission, not this bit.
/// `set_readonly`/`set_writable` are cross-platform (std maps the bit per OS).
fn set_readonly(path: &Path) {
    set_perms_readonly(path, true);
}

/// Clear the read-only bit (best-effort). Used for the canonical "latest" copies,
/// which `update_canonical` overwrites each checkpoint.
fn set_writable(path: &Path) {
    set_perms_readonly(path, false);
}

fn set_perms_readonly(path: &Path, readonly: bool) {
    match std::fs::metadata(path) {
        Ok(meta) => {
            let mut perms = meta.permissions();
            perms.set_readonly(readonly);
            if let Err(e) = std::fs::set_permissions(path, perms) {
                log::warn!("set_permissions({readonly}) {path:?} failed: {e}");
            }
        }
        Err(e) => log::warn!("set_permissions: cannot stat {path:?}: {e}"),
    }
}

/// Save a config as JSON to `path`.
fn save_config(path: &Path, config: &impl Config, what: &str) {
    println!("Saving {what} into {path:?}");
    config.save(path).expect("Failed to save the config");
}

/// Load a config from `path`, or `None` if the file is absent.
fn load_config<C: Config>(path: &Path, what: &str) -> Option<C> {
    let exists = std::fs::exists(path).expect("failed to check config path");
    if exists {
        println!("Loading {what} from {path:?}");
        Some(C::load(path).expect("Failed to load the config"))
    } else {
        None
    }
}

/// Save model weights into `artifact_dir` under `name` as a burnpack record.
pub fn save_model(artifact_dir: &Path, name: &str, model: &impl Module) {
    let path = artifact_dir.join(name);
    let path_ext = record_path(&path);
    println!("Saving model to {path_ext:?}");
    model
        .clone()
        .into_record()
        .save(path) // ext added automatically
        .expect("Failed to save the model");
}

/// Load model weights from `artifact_dir`/`name`, or `None` if absent.
///
/// After applying the record, the persisted `ParamId`s are restored onto the model
/// (see [`restore_param_ids`]) so the ParamId-keyed optimizer state stays associated
/// across process relaunches.
pub fn load_model<C: ModelConfigExt>(
    artifact_dir: &Path,
    name: &str,
    model_config: &C,
    device: &Device,
) -> Option<C::Model> {
    let path = artifact_dir.join(name);
    let path_ext = record_path(&path);
    let exists = std::fs::exists(&path_ext).expect("failed to check model path");
    if exists {
        println!("Loading model from {path_ext:?}");
        let record = ModuleRecord::load(path).expect("Failed to load the model record"); // ext added automatically
        let model = model_config.init(device).load_record(record);
        let model = restore_param_ids(model, &path_ext);
        Some(model)
    } else {
        None
    }
}

/// Restore each parameter's persisted `ParamId` onto a freshly-loaded model.
///
/// A burnpack record stores every tensor's originating `ParamId` ("training-state
/// identity"), but burn's `load_record` discards them: the loaded module keeps the ids
/// freshly minted by `init()`, re-keying the whole model on every process launch.
/// Optimizer state, however, is keyed BY `ParamId` — so without this restore, each
/// relaunch of the restart loop orphaned the entire loaded optimizer state (silently
/// resetting the Adam moments) and every checkpoint re-saved the dead entries alongside
/// the new ones: the optim record grew by one full-model AdamW cohort (~2× model size)
/// per relaunch. Stamping the saved ids back keeps the (model, optim) key space stable;
/// [`load_optim`] then drops any entries that remain orphaned (the pre-fix cohorts).
fn restore_param_ids<M: Module>(model: M, record_path_ext: &Path) -> M {
    let ids = read_param_ids(record_path_ext);
    let mut stamper = ParamIdStamper {
        path: Vec::new(),
        ids,
        missing: 0,
    };
    let model = model.map(&mut stamper);
    if stamper.missing > 0 {
        log::warn!(
            "restore_param_ids: {} params have no persisted id in {record_path_ext:?} \
             (their optimizer state starts fresh)",
            stamper.missing
        );
    }
    model
}

/// Read the `module path → persisted ParamId` map from a burnpack record file.
/// Header/metadata only — no tensor data is read.
fn read_param_ids(path_ext: &Path) -> HashMap<String, ParamId> {
    let reader = burn_pack::Reader::from_file(path_ext).unwrap_or_else(|e| {
        panic!("Failed to re-read the record {path_ext:?} for ParamIds: {e:?}")
    });
    reader
        .into_tensors()
        .unwrap_or_else(|e| panic!("Failed to list the record tensors of {path_ext:?}: {e:?}"))
        .into_iter()
        .filter_map(|t| t.param_id.map(|id| (t.name, ParamId::from(id))))
        .collect()
}

/// [`ModuleMapper`] that replaces each parameter's fresh (`init()`-minted) `ParamId`
/// with the id persisted in the record, matched by module path. Values, param mappers,
/// and `require_grad` are untouched. The traversal mirrors burn-core's record
/// collector/mapper: every submodule name is pushed (no enum-variant skipping) and
/// paths join with `.` — the map keys come from the same collector-written record, so
/// the two stay symmetric.
struct ParamIdStamper {
    path: Vec<String>,
    ids: HashMap<String, ParamId>,
    missing: usize,
}

macro_rules! stamp_kind {
    ($method:ident, $kind:ty) => {
        fn $method<const D: usize>(
            &mut self,
            param: Param<Tensor<D, $kind>>,
        ) -> Param<Tensor<D, $kind>> {
            match self.ids.get(&self.path.join(".")) {
                Some(&id) => {
                    let (_fresh_id, value, mapper) = param.consume();
                    Param::from_mapped_value(id, value, mapper)
                }
                None => {
                    self.missing += 1;
                    param
                }
            }
        }
    };
}

impl ModuleMapper for ParamIdStamper {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }
    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }
    stamp_kind!(map_float, Float);
    stamp_kind!(map_int, Int);
    stamp_kind!(map_bool, Bool);
}

/// Collect the `ParamId` of every parameter in a module (the "live" id set).
fn collect_param_ids(module: &impl Module) -> HashSet<ParamId> {
    struct ParamIdCollector(HashSet<ParamId>);
    impl ModuleVisitor for ParamIdCollector {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.0.insert(param.id);
        }
        fn visit_int<const D: usize>(&mut self, param: &Param<Tensor<D, Int>>) {
            self.0.insert(param.id);
        }
        fn visit_bool<const D: usize>(&mut self, param: &Param<Tensor<D, Bool>>) {
            self.0.insert(param.id);
        }
    }
    let mut collector = ParamIdCollector(HashSet::new());
    module.visit(&mut collector);
    collector.0
}

/// Save optimizer state into `artifact_dir` under `name` as a burnpack record.
pub fn save_optim(artifact_dir: &Path, name: &str, optim: &ModuleOptimizer) {
    let path = artifact_dir.join(name);
    let path_ext = record_path(&path);
    println!("Saving optim to {path_ext:?}");
    optim.save(path).expect("Failed to save the optim"); // ext added automatically
}

/// Load optimizer state from `artifact_dir`/`name`, or `None` if absent.
///
/// The record is filtered against `model`'s live `ParamId`s before loading: optimizer
/// state is keyed by `ParamId` and burn never prunes entries whose parameter no longer
/// exists — before [`restore_param_ids`], every relaunch re-keyed the whole model, so
/// long runs accreted one dead full-model AdamW cohort (~2× model size) per restart.
/// Dropping the orphans here heals those bloated records on the next load→checkpoint
/// cycle and keeps the dead state from occupying device memory for the whole run.
pub fn load_optim<M: Module>(
    artifact_dir: &Path,
    name: &str,
    optim_config: &AdamWConfig,
    model: &M,
) -> Option<ModuleOptimizer> {
    let path = artifact_dir.join(name);
    let path_ext = record_path(&path);
    let exists = std::fs::exists(&path_ext).expect("failed to check optim path");
    if !exists {
        return None;
    }
    println!("Loading optim from {path_ext:?}");
    let live = collect_param_ids(model);
    let reader = burn_pack::Reader::from_file(&path_ext)
        .unwrap_or_else(|e| panic!("Failed to read the optim record {path_ext:?}: {e:?}"));
    // Optimizer-record scalar keys are `"{param_id}.{field}"` (`__rank`, Adam `time`).
    let scalar_is_live = |key: &str| {
        key.split_once('.')
            .and_then(|(id, _)| id.parse::<u64>().ok())
            .is_some_and(|id| live.contains(&ParamId::from(id)))
    };
    let scalars: Vec<(String, burn_pack::Scalar)> = reader
        .scalars()
        .iter()
        .filter(|(key, _)| scalar_is_live(key))
        .map(|(key, value)| (key.clone(), *value))
        .collect();
    let tensors = reader
        .into_tensors()
        .unwrap_or_else(|e| panic!("Failed to read the optim tensors of {path_ext:?}: {e:?}"));
    let total = tensors.len();
    let tensors: Vec<_> = tensors
        .into_iter()
        .filter(|t| {
            t.param_id
                .is_some_and(|id| live.contains(&ParamId::from(id)))
        })
        .collect();
    if tensors.len() < total {
        log::warn!(
            "load_optim: dropping {} of {total} optimizer-state tensors as orphaned \
             (ParamIds absent from the model — dead cohorts from pre-fix relaunches); \
             the next checkpoint re-saves the record pruned",
            total - tensors.len()
        );
    }
    let mut writer = burn_pack::Writer::new(tensors);
    for (key, value) in &scalars {
        writer = writer.with_scalar(key, *value);
    }
    let bytes = writer
        .into_bytes()
        .unwrap_or_else(|e| panic!("Failed to repack the optim record {path_ext:?}: {e:?}"));
    let optim = optim_config
        .init()
        .from_bytes(bytes)
        .expect("Failed to load the optim");
    Some(optim)
}

#[cfg(test)]
mod tests;
