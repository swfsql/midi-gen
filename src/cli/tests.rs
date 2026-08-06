//! Tests for CLI parsing + artifact/checkpoint bookkeeping.
//!
//! The pure parts (`Stage::parse`, `prefix`, `parse_ckpt`) are exact string logic. The
//! checkpoint helpers (`latest_checkpoint`, `prune_checkpoints`) drive the graceful-restart
//! loop that sheds the long-run RAM leak, so we exercise them against a real temp
//! artifacts directory: the newest step must be found, and pruning must keep exactly the
//! newest `limit` snapshots (model + optim) by mtime.

use super::*;

#[test]
fn stage_parse_accepts_aliases_and_rejects_junk() {
    assert_eq!(Ok(Stage::Ae), Stage::parse("ae"));
    assert_eq!(Ok(Stage::Ae), Stage::parse("auto-encoder"));
    assert_eq!(Ok(Stage::Ar), Stage::parse("ar"));
    assert_eq!(Ok(Stage::Ar), Stage::parse("auto-regressive"));
    assert_eq!(Ok(Stage::Sanity), Stage::parse("sanity"));
    assert!(Stage::parse("nope").is_err());
}

#[test]
fn parse_ckpt_reads_epoch_and_step() {
    assert_eq!(Some((0, 10)), parse_ckpt("e0-it10"));
    assert_eq!(Some((3, 4200)), parse_ckpt("e3-it4200"));
    // malformed forms are rejected (no panic).
    assert_eq!(None, parse_ckpt("model"));
    assert_eq!(None, parse_ckpt("e1"));
    assert_eq!(None, parse_ckpt("ex-ity"));
}

/// A minimal [`AppArgs`] pointed at `dir`, stage AE (prefix `ae-`).
fn args_in(dir: &std::path::Path) -> AppArgs {
    AppArgs {
        stage: Stage::Ae,
        training: false,
        inference: false,
        remove_artifacts: false,
        training_config: None,
        model_config: None,
        artifacts_path: dir.to_path_buf(),
        ae_artifacts_path: dir.to_path_buf(),
        extra_args: vec![],
    }
}

#[test]
fn prefix_tracks_the_stage() {
    let d = std::path::Path::new(".");
    assert_eq!("ae-", args_in(d).prefix());
    let mut ar = args_in(d);
    ar.stage = Stage::Ar;
    assert_eq!("ar-", ar.prefix());
    let mut sanity = args_in(d);
    sanity.stage = Stage::Sanity;
    assert_eq!("", sanity.prefix());
}

/// Unique temp dir removed on drop.
struct TmpDir(std::path::PathBuf);
impl TmpDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("midi_gen_cli_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        TmpDir(p)
    }
}
impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Touch a history checkpoint pair `ae-model-{ckpt}.bpk` / `ae-optim-{ckpt}.bpk` with the
/// given modified time (so mtime ordering is deterministic).
fn write_ckpt(dir: &std::path::Path, ckpt: &str, mtime: std::time::SystemTime) {
    for base in [MODEL_NAME, OPTIM_NAME] {
        let p = dir.join(format!("ae-{base}-{ckpt}.{RECORD_EXT}"));
        std::fs::write(&p, b"x").unwrap();
        std::fs::File::open(&p)
            .unwrap()
            .set_modified(mtime)
            .unwrap();
    }
}

#[test]
fn latest_checkpoint_finds_the_highest_step() {
    let d = TmpDir::new("latest");
    write_ckpt(&d.0, "e0-it10", std::time::UNIX_EPOCH);
    write_ckpt(&d.0, "e1-it250", std::time::UNIX_EPOCH);
    write_ckpt(&d.0, "e1-it90", std::time::UNIX_EPOCH);
    // a canonical (non-history) file must be ignored (no `-` step suffix).
    std::fs::write(d.0.join(format!("ae-{MODEL_NAME}.{RECORD_EXT}")), b"x").unwrap();

    assert_eq!(Some((1, 250)), args_in(&d.0).latest_checkpoint());
}

#[test]
fn latest_checkpoint_is_none_without_history() {
    let d = TmpDir::new("latest_empty");
    assert_eq!(None, args_in(&d.0).latest_checkpoint());
}

#[test]
fn prune_checkpoints_keeps_the_newest_limit_by_mtime() {
    let d = TmpDir::new("prune");
    let base = std::time::UNIX_EPOCH;
    let at = |secs: u64| base + std::time::Duration::from_secs(secs);
    // three snapshots, oldest → newest by mtime.
    write_ckpt(&d.0, "e0-it10", at(10));
    write_ckpt(&d.0, "e0-it20", at(20));
    write_ckpt(&d.0, "e0-it30", at(30));

    args_in(&d.0).prune_checkpoints(2);

    let exists = |ckpt: &str| {
        d.0.join(format!("ae-{MODEL_NAME}-{ckpt}.{RECORD_EXT}"))
            .exists()
            && d.0
                .join(format!("ae-{OPTIM_NAME}-{ckpt}.{RECORD_EXT}"))
                .exists()
    };
    assert!(!exists("e0-it10"), "oldest pair should be pruned");
    assert!(exists("e0-it20"));
    assert!(exists("e0-it30"));
}

#[test]
fn prune_checkpoints_limit_zero_is_a_noop() {
    let d = TmpDir::new("prune_zero");
    write_ckpt(&d.0, "e0-it10", std::time::UNIX_EPOCH);
    args_in(&d.0).prune_checkpoints(0);
    assert_eq!(Some((0, 10)), args_in(&d.0).latest_checkpoint());
}

// ---- ParamId persistence + optimizer-record GC ------------------------------------
//
// Optimizer state is keyed by `ParamId`, but `init()` mints fresh random ids on every
// process launch and burn's `load_record` keeps them (discarding the record's persisted
// ids). Unfixed, each restart-loop relaunch therefore orphaned the whole loaded AdamW
// state (silent moment reset) and every checkpoint re-saved the dead entries alongside
// the new cohort — the optim record grew by ~2× model size per relaunch (seen live:
// ALL-021 at 1.13 GB = 8 dead cohorts). These tests pin the fix: `load_model` restores
// the persisted ids, and `load_optim` prunes entries orphaned before the fix.

/// One-param model + config, the minimal unit the generic load/save helpers accept.
#[derive(Module, Debug)]
struct TinyModel {
    w: Param<Tensor<1>>,
}

#[derive(Config, Debug)]
struct TinyConfig {}

impl ModelConfigExt for TinyConfig {
    type Model = TinyModel;
    fn init(&self, device: &Device) -> TinyModel {
        TinyModel {
            w: Param::from_data([1.0, 2.0], device),
        }
    }
}

/// One AdamW step on `loss = sum(w)` (gradient of ones), creating/advancing the
/// optimizer state for `w`.
fn step_once(model: TinyModel, optim: &mut ModuleOptimizer) -> TinyModel {
    let loss = model.w.val().sum();
    let grads = loss.backward();
    let grads = burn::optim::GradientsParams::from_grads(grads, &model);
    optim.step(1e-2, model, grads)
}

/// Read the optim record file back and return `(tensor param_ids, momentum time)` —
/// the on-disk facts the growth bug corrupted.
fn optim_file_facts(dir: &std::path::Path) -> (Vec<Option<u64>>, u64) {
    let path = dir.join(format!("ae-{OPTIM_NAME}.{RECORD_EXT}"));
    let reader = burn_pack::Reader::from_file(&path).unwrap();
    let time = reader
        .scalars()
        .iter()
        .find(|(key, _)| key.ends_with(".momentum.time"))
        .map(|(_, s)| u64::try_from(*s).unwrap())
        .expect("AdamW state must persist its `time` counter");
    let ids = reader
        .into_tensors()
        .unwrap()
        .into_iter()
        .map(|t| t.param_id)
        .collect();
    (ids, time)
}

#[test]
fn load_model_restores_persisted_param_ids() {
    let d = TmpDir::new("param_ids");
    let args = args_in(&d.0);
    let device = Device::default();

    let model = TinyConfig {}.init(&device);
    let saved_id = model.w.id;
    args.save_model(&model);

    // A fresh `init()` mints a new random id; loading must restore the persisted one
    // (the optimizer state is keyed by it).
    let loaded: TinyModel = args.load_model(&TinyConfig {}, &device).unwrap();
    assert_eq!(saved_id, loaded.w.id);
    // The value loaded alongside it.
    let w: Vec<f32> = loaded.w.val().into_data().iter::<f32>().collect();
    assert_eq!(vec![1.0, 2.0], w);
}

#[test]
fn optim_state_survives_relaunch_without_growing() {
    let d = TmpDir::new("optim_relaunch");
    let args = args_in(&d.0);
    let device = Device::default().autodiff();
    let optim_config = AdamWConfig::new();

    // Process 1: init, one step (creates the AdamW state), checkpoint.
    let model = args.load_or_save_model(&TinyConfig {}, &device);
    let live_id = model.w.id.val();
    let mut optim = args.load_or_save_optim(&optim_config, &model);
    let model = step_once(model, &mut optim);
    args.save_model(&model);
    args.save_optim(&optim);

    // AdamW state for the single param = moment_1 + moment_2, first step ⇒ time = 1.
    let (ids, time) = optim_file_facts(&d.0);
    assert_eq!(vec![Some(live_id); 2], ids);
    assert_eq!(1, time);

    // Two simulated restart-loop relaunches: the state must be re-associated (time
    // keeps counting), not orphaned (a fresh state restarts at time = 1) — and the
    // record must not grow (unfixed, each pass appended 2 more dead tensors).
    for relaunch in 1..=2u64 {
        let model = args.load_or_save_model(&TinyConfig {}, &device);
        assert_eq!(
            live_id,
            model.w.id.val(),
            "relaunch {relaunch}: id restored"
        );
        let mut optim = args.load_or_save_optim(&optim_config, &model);
        let model = step_once(model, &mut optim);
        args.save_model(&model);
        args.save_optim(&optim);

        let (ids, time) = optim_file_facts(&d.0);
        assert_eq!(
            vec![Some(live_id); 2],
            ids,
            "relaunch {relaunch}: no growth"
        );
        assert_eq!(
            1 + relaunch,
            time,
            "relaunch {relaunch}: moments carried over"
        );
    }
}

#[test]
fn load_optim_drops_orphaned_state_entries() {
    let d = TmpDir::new("optim_orphans");
    let args = args_in(&d.0);
    let device = Device::default().autodiff();
    let optim_config = AdamWConfig::new();

    // State created for model A's param id...
    let model_a = TinyConfig {}.init(&device);
    let mut optim = optim_config.init();
    let _ = step_once(model_a, &mut optim);
    args.save_optim(&optim);

    // ...loaded against an unrelated model B (fresh id): every entry is orphaned and
    // pruned — the healing path for records bloated by pre-fix relaunch cohorts.
    let model_b = TinyConfig {}.init(&device);
    let optim = args.load_optim(&optim_config, &model_b).unwrap();
    assert!(optim.to_record().is_empty());
}
