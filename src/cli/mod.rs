//! The command line of midi-gen, and the files of the artifacts directory.
//!
//! [`AppArgs`] holds the parsed arguments. Its [`Stage`] selects the task, because
//! midi-gen is one binary with several tasks. This module also manages the artifacts
//! directory. It loads and saves the training config, the model config, the model
//! weights and the optimizer state. The model and the optimizer state persist in the
//! burnpack [`store`](burn::store) format.

use burn::module::Module;
use burn::optim::{AdamWConfig, ModuleOptimizer};
use burn::prelude::*;
use burn::store::ModuleRecord;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// A model config that can build its module on a device. The generic load and save
/// functions use this seam, so they do not depend on the model. Its `Model` and `init`
/// match those of `burn_stack::modules::ModelConfigExt`.
pub trait ModelConfigExt: Config {
    /// The module type this config builds.
    type Model: Module;
    /// Allocate and initialise the model on `device`.
    fn init(&self, device: &Device) -> Self::Model;
}

impl ModelConfigExt for crate::auto_regressive::model::IoArConfig {
    type Model = crate::auto_regressive::model::IoAr;
    fn init(&self, device: &Device) -> Self::Model {
        self.init(device)
    }
}

/// The task that the binary runs. midi-gen is one binary with several tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// The io autoregressor. `--training` trains it, and `--inference` generates `.mid` files.
    Ar,
    /// The sanity dumps (corpus diagnostics), with no training.
    Sanity,
}

impl Stage {
    fn parse(s: &str) -> Result<Self, &'static str> {
        match s {
            "ar" | "auto-regressive" => Ok(Stage::Ar),
            "sanity" => Ok(Stage::Sanity),
            _ => Err("--stage must be one of: ar, sanity"),
        }
    }
}

/// The `--help` text: each flag, and the flow of the training, the inference and the
/// configs.
pub const HELP: &str = "\
midi-gen

Generate MIDI songs with a Mamba-3 autoregressor over a stacked note
representation. An artifacts directory holds the models, the optimizers and the
configurations.

USAGE:
    midi-gen [OPTIONS] [-- <EXTRA_ARGS>...]

With --stage ar, when you give none of --training, --inference and
--lane-diag, the program reads the configurations, prints this help, then
stops.

FLAGS:
    -h, --help                  Show this help message and exit

OPTIONS:
    -s, --stage <STAGE>         The stage to run: ar | sanity (default: ar)
    -t, --training              Run training (creates or updates model / optimizer)
    -i, --inference             Run inference (generate .mid) after training (if both
                                flags) or immediately
        --lane-diag             Diagnostic: dump the per-lane logits and targets of one
                                teacher-forced span as .npy into <artifacts>/lane-diag/,
                                and the free-run dump into <artifacts>/lane-diag-free/.
                                Then exit. It reads a trained checkpoint. It trains
                                nothing and writes no .mid. Analyse the dumps with
                                scripts/lane_diag.py
    -r, --remove-artifacts      Before training, delete the model, optimizer and
                                training-state files and the checkpoint history from
                                the artifacts directory
    -c, --training-config <PATH>
                                Load training configuration from this file
                                (overrides any config in the artifacts directory)
    -m, --model-config <PATH>   Load model configuration from this file
                                (overrides any config in the artifacts directory)
    -a, --artifacts-path <PATH>
                                The directory that holds the configurations, the
                                model weights and the optimizer state. The program
                                creates it if it is missing. The default is a new
                                temporary directory, and the program prints its path.
        --corpus <DIR>          The directory of the songs. The stage reads each
                                *.mid file in it. --training, --lane-diag and
                                --stage sanity need it.

ARGS:
    -- <EXTRA_ARGS>             The program keeps all arguments after -- as given.
";

/// Why [`AppArgs::parse`] stops.
#[derive(Debug, thiserror::Error)]
pub enum ArgsError {
    /// pico-args cannot parse an argument.
    #[error(transparent)]
    Parse(#[from] pico_args::Error),
    /// A stage that reads songs has no `--corpus`.
    #[error(
        "--training, --lane-diag and --stage sanity read songs. Give the corpus directory with --corpus <dir>."
    )]
    MissingCorpus,
}

/// The parsed command-line arguments. [`HELP`] describes each field.
#[derive(Debug)]
pub struct AppArgs {
    /// The stage to run.
    pub stage: Stage,
    /// Whether to run training.
    pub training: bool,
    /// Whether to run inference.
    pub inference: bool,
    /// Whether to run the lane-identity dump, in place of the training and the inference.
    /// See `auto_regressive::generation::lane_diag`.
    pub lane_diag: bool,
    /// Whether to delete the old model and optimizer artifacts before training.
    pub remove_artifacts: bool,
    /// The optional path of the training config to load.
    pub training_config: Option<PathBuf>,
    /// The optional path of the model config to load.
    pub model_config: Option<PathBuf>,
    /// The directory of the configs, the model weights and the optimizer state.
    pub artifacts_path: PathBuf,
    /// The corpus directory: the stage reads each `*.mid` file in it. Read it with
    /// [`Self::corpus`].
    corpus: Option<PathBuf>,
    /// The arguments after `--`, as given. No code of this crate reads them.
    pub extra_args: Vec<OsString>,
}

impl AppArgs {
    /// Parse [`AppArgs`] from `std::env::args_os`. It handles `--` and `-h/--help`.
    pub fn parse() -> Result<Self, ArgsError> {
        // Skip the executable path.
        Self::parse_from(std::env::args_os().skip(1).collect())
    }

    /// Parse [`AppArgs`] from `args`, the arguments after the executable path.
    ///
    /// A parse that gives an error creates no directory.
    pub fn parse_from(mut args: Vec<OsString>) -> Result<Self, ArgsError> {
        // Find and process `--`.
        let extra_args = if let Some(dash_dash) = args.iter().position(|arg| arg == "--") {
            let later_args = args.drain(dash_dash + 1..).collect();
            args.pop(); // drop the `--`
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
            .unwrap_or(Stage::Ar);

        let artifacts_path = pargs.opt_value_from_os_str(["-a", "--artifacts-path"], parse_path)?;
        let training_config =
            pargs.opt_value_from_os_str(["-c", "--training-config"], parse_path)?;
        let model_config = pargs.opt_value_from_os_str(["-m", "--model-config"], parse_path)?;
        let corpus = pargs.opt_value_from_os_str("--corpus", parse_path)?;
        // the flags must parse after the values
        let training = pargs.contains(["-t", "--training"]);
        let inference = pargs.contains(["-i", "--inference"]);
        let lane_diag = pargs.contains("--lane-diag");
        let remove_artifacts = pargs.contains(["-r", "--remove-artifacts"]);

        let remaining = pargs.finish();
        if !remaining.is_empty() {
            panic!("unused arguments: {remaining:?}");
        }
        // Inference starts from the start latents, so it reads no song.
        let reads_songs = match stage {
            Stage::Ar => training || lane_diag,
            Stage::Sanity => true,
        };
        if reads_songs && corpus.is_none() {
            return Err(ArgsError::MissingCorpus);
        }

        // The checks above come first, so a parse that stops creates no directory.
        let artifacts_path = artifacts_path.unwrap_or_else(|| {
            let name = format!("{}-", std::env!("CARGO_PKG_NAME"));
            let tmp = temp_dir::TempDir::with_prefix(name)
                .expect("Failed to create the temporary directory")
                .dont_delete_on_drop();
            let path = tmp.path();
            println!("The new artifacts directory is {path:?}.");
            path.into()
        });
        Ok(AppArgs {
            stage,
            training,
            inference,
            lane_diag,
            remove_artifacts,
            training_config,
            model_config,
            artifacts_path,
            corpus,
            extra_args,
        })
    }

    /// The corpus directory of `--corpus`.
    ///
    /// # Panics
    ///
    /// When `--corpus` is not set.
    pub fn corpus(&self) -> &Path {
        self.corpus
            .as_deref()
            .expect("this stage reads songs and needs --corpus <dir>")
    }

    /// The file name prefix of the artifacts of this stage. Thus a run and the sanity dumps can
    /// share one artifacts directory, and neither writes over the files of the other. Each
    /// persisted model, config, optimizer and state file has the prefix. So do the
    /// sub-directories of a training run (`{prefix}sample-…`, `{prefix}tensorboard`).
    pub fn prefix(&self) -> &'static str {
        match self.stage {
            Stage::Ar => "ar-",
            Stage::Sanity => "",
        }
    }

    /// Create the artifacts directory. With `--remove-artifacts` and `--training`, first
    /// delete the old model and optimizer artifacts (see the free function
    /// `create_artifact_dir`).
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

    /// Load the training config, from `--training-config` or from the artifacts directory.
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

    /// Load the model config, from `--model-config` or from the artifacts directory.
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

    /// Load the saved model. If there is none, initialise a new model and save it.
    pub fn load_or_save_model<C: ModelConfigExt>(
        &self,
        model_config: &C,
        device: &Device,
    ) -> C::Model {
        self.load_model(model_config, device).unwrap_or_else(|| {
            println!("There is no saved model. The program initializes a new model.");
            let model_init = model_config.init(device);
            self.save_model(&model_init);
            model_init
        })
    }

    /// Save the optimizer state into the artifacts directory.
    pub fn save_optim(&self, optim: &ModuleOptimizer) {
        save_optim(
            &self.artifacts_path,
            &format!("{}{OPTIM_NAME}", self.prefix()),
            optim,
        )
    }

    /// Save the model weights into the artifacts directory, under a custom base name (for
    /// example `model-e{epoch}-it{step}` for one checkpoint). The name has the stage prefix,
    /// as the canonical [`MODEL_NAME`] file has, but it is a separate file. The function marks
    /// the file **read-only**, because a history checkpoint is an immutable snapshot. Only
    /// `prune_checkpoints` and the `-r` delete of `create_artifact_dir` delete it. The file
    /// permissions do not stop a delete.
    pub fn save_model_as(&self, name: &str, model: &impl Module) {
        let base = format!("{}{name}", self.prefix());
        save_model(&self.artifacts_path, &base, model);
        set_readonly(&record_path(&self.artifacts_path.join(&base)));
    }

    /// Save the optimizer state into the artifacts directory, under a custom base name (for
    /// example `optim-e{epoch}-it{step}` for one checkpoint). The name has the stage prefix,
    /// as the canonical [`OPTIM_NAME`] file has, but it is a separate file. The file is
    /// read-only (see [`Self::save_model_as`]).
    pub fn save_optim_as(&self, name: &str, optim: &ModuleOptimizer) {
        let base = format!("{}{name}", self.prefix());
        save_optim(&self.artifacts_path, &base, optim);
        set_readonly(&record_path(&self.artifacts_path.join(&base)));
    }

    /// Keep at most `limit` history checkpoint pairs in the artifacts directory, and delete
    /// the oldest pairs (by file mtime). The history files are the `{prefix}model-*` and
    /// `{prefix}optim-*` files of each checkpoint, which [`Self::save_model_as`] and
    /// [`Self::save_optim_as`] write. This function **never** touches the canonical
    /// `{prefix}model` and `{prefix}optim` files. `limit == 0` disables the prune and keeps
    /// all the history. Each call reads the directory again, so it also deletes the history
    /// of an earlier run in the same directory.
    pub fn prune_checkpoints(&self, limit: usize) {
        if limit == 0 {
            return;
        }
        let ext = RECORD_EXT;
        let model_prefix = format!("{}{MODEL_NAME}-", self.prefix());
        let suffix = format!(".{ext}");

        // Collect the history model files as (ckpt_name, mtime). The trailing `-` of
        // `model_prefix` excludes the canonical `{prefix}model.{ext}` (a separate file, not a
        // history file) and the `{prefix}model_config.json` file.
        let read = match std::fs::read_dir(&self.artifacts_path) {
            Ok(r) => r,
            Err(e) => {
                log::warn!(
                    "prune_checkpoints could not read the directory {:?}: {e}",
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
        // Oldest first. Delete each pair that is older than the newest `limit` pairs. The
        // newest pair (the one that the canonical files copy) is always among them, because
        // `limit >= 1` here. Thus the prune never deletes it.
        ckpts.sort_by_key(|(_, mtime)| *mtime);
        let remove_count = ckpts.len() - limit;
        for (ckpt, _) in ckpts.into_iter().take(remove_count) {
            let model = self
                .artifacts_path
                .join(format!("{}{MODEL_NAME}-{ckpt}{suffix}", self.prefix()));
            let optim = self
                .artifacts_path
                .join(format!("{}{OPTIM_NAME}-{ckpt}{suffix}", self.prefix()));
            log::info!("The prune deletes the old checkpoint {ckpt:?}: {model:?} and {optim:?}.");
            std::fs::remove_file(&model).ok();
            std::fs::remove_file(&optim).ok();
        }
    }

    /// Copy the newest checkpoint pair, `{prefix}model-{ckpt}` and `{prefix}optim-{ckpt}`,
    /// onto the canonical `{prefix}model` and `{prefix}optim` files. Thus a load of the
    /// canonical name always gives the newest weights.
    ///
    /// It is a plain **file copy**, not a symlink, so that it is portable. On Windows, a
    /// symlink needs a special privilege. A copy works on each platform, and each canonical
    /// file is complete by itself. The canonical files are the mutable "latest" pointer. The
    /// history snapshots stay read-only and immutable.
    pub fn update_canonical(&self, ckpt: &str) {
        let ext = RECORD_EXT;
        for base in [MODEL_NAME, OPTIM_NAME] {
            let src = self
                .artifacts_path
                .join(format!("{}{base}-{ckpt}.{ext}", self.prefix()));
            let dst = self
                .artifacts_path
                .join(format!("{}{base}.{ext}", self.prefix()));
            // Delete the old canonical file first. An earlier copy may have the read-only bit
            // of its source, and then `copy` cannot truncate it. A delete ignores the
            // read-only bit.
            std::fs::remove_file(&dst).ok();
            if let Err(e) = std::fs::copy(&src, &dst) {
                log::warn!("update_canonical could not copy {src:?} to {dst:?}: {e}");
                continue;
            }
            // Keep the canonical file writable. Only the history snapshots are read-only.
            set_writable(&dst);
        }
    }

    /// Search the artifacts directory for the history checkpoints
    /// `{prefix}model-e{epoch}-it{step}.{ext}`. Return the `(epoch, step)` of the newest
    /// (the largest `step`), or `None` when there is no history to resume from. A run on an
    /// existing directory uses it to continue.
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
            if let Some((epoch, step)) = parse_ckpt(ckpt)
                && best.is_none_or(|(_, s)| step > s)
            {
                best = Some((epoch, step));
            }
        }
        best
    }

    /// Save the current global training step: the optimizer counter that drives the LR
    /// schedule. Thus a later run can resume the schedule. It writes the canonical
    /// [`TRAINING_STATE_FILE`].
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

    /// Load optimizer state from the artifacts directory, if present.
    pub fn load_optim(&self, optim_config: &AdamWConfig) -> Option<ModuleOptimizer> {
        load_optim(
            &self.artifacts_path,
            &format!("{}{OPTIM_NAME}", self.prefix()),
            optim_config,
        )
    }

    /// Load the saved optimizer. If there is none, initialise a new optimizer and save it.
    pub fn load_or_save_optim(&self, optim_config: &AdamWConfig) -> ModuleOptimizer {
        self.load_optim(optim_config).unwrap_or_else(|| {
            println!("There is no saved optimizer. The program initializes a new optimizer.");
            let optim_init = optim_config.init();
            self.save_optim(&optim_init);
            optim_init
        })
    }
}

/// The `pico-args` value parser that turns an `OsStr` into a `PathBuf`.
pub fn parse_path(s: &std::ffi::OsStr) -> Result<std::path::PathBuf, &'static str> {
    Ok(s.into())
}

/// Parse a checkpoint stem `e{epoch}-it{step}`, the name that the training loop writes,
/// into `(epoch, step)`. Any other shape gives `None`.
fn parse_ckpt(ckpt: &str) -> Option<(usize, usize)> {
    let (epoch, step) = ckpt.strip_prefix('e')?.split_once("-it")?;
    Some((epoch.parse().ok()?, step.parse().ok()?))
}

/// Create the artifacts directory. When `delete` is set, first delete the `model`, `optim`
/// and `training_state` files with the stage `prefix`. This includes the checkpoint history
/// (`model-*` and `optim-*`), so that a wiped run does not resume from an old epoch.
pub fn create_artifact_dir(artifact_dir: &Path, prefix: &str, delete: bool) {
    if delete {
        let model = record_path(&artifact_dir.join(format!("{prefix}{MODEL_NAME}")));
        let optim = record_path(&artifact_dir.join(format!("{prefix}{OPTIM_NAME}")));
        let state = artifact_dir.join(format!("{prefix}{TRAINING_STATE_FILE}"));
        // No code of this crate writes these two files, but an old run directory can hold
        // them. The delete does nothing when a file is absent.
        let lane_scores = artifact_dir.join(format!("{prefix}{LANE_SCORES_FILE}"));
        let lane_catalog = artifact_dir.join(format!("{prefix}{LANE_CATALOG_FILE}"));
        println!("The program deletes {model:?}, {optim:?} and {state:?}.");
        std::fs::remove_file(&model).ok();
        std::fs::remove_file(&optim).ok();
        std::fs::remove_file(&state).ok();
        std::fs::remove_file(&lane_scores).ok();
        std::fs::remove_file(&lane_catalog).ok();

        // Also delete the history pairs, so that `latest_checkpoint` finds nothing.
        let model_hist = format!("{prefix}{MODEL_NAME}-");
        let optim_hist = format!("{prefix}{OPTIM_NAME}-");
        if let Ok(read) = std::fs::read_dir(artifact_dir) {
            for entry in read.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with(&model_hist) || name.starts_with(&optim_hist) {
                    println!("The program deletes the history file {:?}.", entry.path());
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
/// Filename for the persisted mutable training state: the global training step that drives
/// the LR schedule. [`AppArgs::save_step`] writes it at each checkpoint. No code of this crate
/// reads it: a resume takes the training step from the name of the newest checkpoint (see
/// `train_harness::resume`).
pub const TRAINING_STATE_FILE: &str = "training_state.json";
/// Filename of the lane scores. [`create_artifact_dir`] deletes it on `-r`, with the model,
/// optimizer and state files. No code of this crate writes it.
pub const LANE_SCORES_FILE: &str = "lane_scores.csv";
/// Filename of the lane catalog. It has the same lifecycle as [`LANE_SCORES_FILE`].
pub const LANE_CATALOG_FILE: &str = "lane_catalog.csv";

/// The mutable training state that persists next to the model checkpoints.
///
/// It holds only the global training step, the input of the LR schedule. It is a separate
/// JSON file, so that a later run can resume the schedule. That run does not need to derive
/// the training step from other counters. [`AppArgs::load_step`] reads it, but no caller uses
/// that method (see [`TRAINING_STATE_FILE`]).
#[derive(Config, Debug)]
pub struct TrainingState {
    /// The global training step (from 0) at the last checkpoint.
    pub step: usize,
}
/// Base filename (without extension) for the persisted model weights.
pub const MODEL_NAME: &str = "model";
/// Base filename (without extension) for the persisted optimizer state.
pub const OPTIM_NAME: &str = "optim";
/// The burnpack file extension of the model and optimizer records.
///
/// The save and the load of `ModuleRecord` and `ModuleOptimizer` append it when the path
/// has no extension. With this constant, the existence checks, the prune and the canonical
/// copy match the files on disk.
pub const RECORD_EXT: &str = "bpk";

/// Append the record file extension to a base path. It does not use the unstable
/// `Path::with_added_extension`.
fn record_path(base: &Path) -> PathBuf {
    let mut s = base.as_os_str().to_owned();
    s.push(".");
    s.push(RECORD_EXT);
    PathBuf::from(s)
}

/// Mark a file read-only, with best effort: a failure logs a warning. The immutable history
/// checkpoints use it. A later delete of the file (for example in `prune_checkpoints`)
/// depends on the write permission of the directory, not on this bit. `set_readonly` and
/// `set_writable` work on each OS, because std maps the bit for each OS.
fn set_readonly(path: &Path) {
    set_perms_readonly(path, true);
}

/// Clear the read-only bit, with best effort. The canonical "latest" files use it, because
/// `update_canonical` writes them again at each checkpoint.
fn set_writable(path: &Path) {
    set_perms_readonly(path, false);
}

fn set_perms_readonly(path: &Path, readonly: bool) {
    match std::fs::metadata(path) {
        Ok(meta) => {
            let mut perms = meta.permissions();
            perms.set_readonly(readonly);
            if let Err(e) = std::fs::set_permissions(path, perms) {
                log::warn!("set_permissions({readonly}) failed on {path:?}: {e}");
            }
        }
        Err(e) => log::warn!("set_permissions could not read the metadata of {path:?}: {e}"),
    }
}

/// Save a config as JSON to `path`.
fn save_config(path: &Path, config: &impl Config, what: &str) {
    println!("The program saves the {what} into {path:?}.");
    config.save(path).expect("Failed to save the config");
}

/// Load a config from `path`, or `None` if the file is absent.
fn load_config<C: Config>(path: &Path, what: &str) -> Option<C> {
    let exists = std::fs::exists(path).expect("failed to check config path");
    if exists {
        println!("The program loads the {what} from {path:?}.");
        Some(C::load(path).expect("Failed to load the config"))
    } else {
        None
    }
}

/// Save model weights into `artifact_dir` under `name` as a burnpack record.
pub fn save_model(artifact_dir: &Path, name: &str, model: &impl Module) {
    let path = artifact_dir.join(name);
    let path_ext = record_path(&path);
    println!("The program saves the model into {path_ext:?}.");
    model
        .clone()
        .into_record()
        .save(path) // the save appends the extension
        .expect("Failed to save the model");
}

/// Load model weights from `artifact_dir`/`name`, or `None` if absent.
///
/// `load_record` restores the persisted `ParamId` of each parameter. `ParamId` keys the
/// optimizer state, so that state stays with its parameter across process relaunches.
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
        println!("The program loads the model from {path_ext:?}.");
        // the load appends the extension
        let record = ModuleRecord::load(path).expect("Failed to load the model record");
        let model = model_config.init(device).load_record(record);
        Some(model)
    } else {
        None
    }
}

/// Save optimizer state into `artifact_dir` under `name` as a burnpack record.
pub fn save_optim(artifact_dir: &Path, name: &str, optim: &ModuleOptimizer) {
    let path = artifact_dir.join(name);
    let path_ext = record_path(&path);
    println!("The program saves the optimizer into {path_ext:?}.");
    optim.save(path).expect("Failed to save the optim"); // the save appends the extension
}

/// Load optimizer state from `artifact_dir`/`name`, or `None` if absent.
///
/// `ParamId` keys the optimizer state. [`load_model`] keeps the persisted ids, so the loaded
/// state goes to the parameters of the resumed model.
pub fn load_optim(
    artifact_dir: &Path,
    name: &str,
    optim_config: &AdamWConfig,
) -> Option<ModuleOptimizer> {
    let path = artifact_dir.join(name);
    let path_ext = record_path(&path);
    let exists = std::fs::exists(&path_ext).expect("failed to check optim path");
    if !exists {
        return None;
    }
    println!("The program loads the optimizer from {path_ext:?}.");
    let optim = optim_config
        .init()
        .load(&path_ext)
        .expect("Failed to load the optim");
    Some(optim)
}

#[cfg(test)]
mod tests;
