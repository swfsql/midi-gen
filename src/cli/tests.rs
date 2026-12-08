//! Tests for the CLI parse and for the files of the artifacts directory.
//!
//! The pure parts (`Stage::parse`, `prefix`, `parse_ckpt`) are exact string logic. The
//! checkpoint functions (`latest_checkpoint`, `prune_checkpoints`) drive the restart loop,
//! which frees the host RAM that a long run leaks. Thus the tests run them on a real
//! temporary artifacts directory. `latest_checkpoint` must find the newest training step.
//! The prune must keep exactly the newest `limit` snapshots (model + optim), by mtime.

use super::*;
use burn::module::Param;

#[test]
fn stage_parse_accepts_aliases_and_rejects_junk() {
    assert_eq!(Ok(Stage::Ar), Stage::parse("ar"));
    assert_eq!(Ok(Stage::Ar), Stage::parse("auto-regressive"));
    assert_eq!(Ok(Stage::Sanity), Stage::parse("sanity"));
    assert!(Stage::parse("nope").is_err());
}

#[test]
fn parse_ckpt_reads_epoch_and_step() {
    assert_eq!(Some((0, 10)), parse_ckpt("e0-it10"));
    assert_eq!(Some((3, 4200)), parse_ckpt("e3-it4200"));
    // a malformed name gives `None` (no panic).
    assert_eq!(None, parse_ckpt("model"));
    assert_eq!(None, parse_ckpt("e1"));
    assert_eq!(None, parse_ckpt("ex-ity"));
}

/// A minimal [`AppArgs`] pointed at `dir`, at the model stage (prefix `ar-`).
fn args_in(dir: &std::path::Path) -> AppArgs {
    AppArgs {
        stage: Stage::Ar,
        training: false,
        inference: false,
        lane_diag: false,
        remove_artifacts: false,
        training_config: None,
        model_config: None,
        artifacts_path: dir.to_path_buf(),
        corpus: None,
        extra_args: vec![],
    }
}

/// Parse `args`, the words after the executable path. Each call gives `--artifacts-path`, so
/// the parse makes no temporary directory.
fn parse(args: &[&str]) -> Result<AppArgs, ArgsError> {
    AppArgs::parse_from(args.iter().map(OsString::from).collect())
}

#[test]
fn the_corpus_flag_parses_into_its_directory() {
    let args = parse(&["--training", "--corpus", "songs", "-a", "art"])
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(std::path::Path::new("songs"), args.corpus());
}

#[test]
fn a_stage_that_reads_songs_stops_without_the_corpus_flag() {
    for stage in [&["--training"][..], &["--lane-diag"], &["--stage", "sanity"]] {
        let args = [stage, &["-a", "art"]].concat();
        match parse(&args) {
            Err(e @ ArgsError::MissingCorpus) => {
                assert!(e.to_string().contains("--corpus"), "{stage:?}: {e}")
            }
            Err(e) => panic!("{stage:?}: another error: {e}"),
            Ok(_) => panic!("{stage:?} parsed without --corpus"),
        }
    }
}

#[test]
fn a_stage_that_reads_no_song_needs_no_corpus() {
    // Inference starts from the start latents, so it reads no song. With no task flag, the
    // binary reads the configs and prints the help.
    for stage in [&["--inference"][..], &[]] {
        let args = [stage, &["-a", "art"]].concat();
        let args = parse(&args).unwrap_or_else(|e| panic!("{stage:?}: {e}"));
        assert_eq!(None, args.corpus);
    }
}

#[test]
fn prefix_tracks_the_stage() {
    let d = std::path::Path::new(".");
    assert_eq!("ar-", args_in(d).prefix());
    let mut sanity = args_in(d);
    sanity.stage = Stage::Sanity;
    assert_eq!("", sanity.prefix());
}

/// A unique temporary directory, which the drop deletes.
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

/// Touch a history checkpoint pair `ar-model-{ckpt}.bpk` / `ar-optim-{ckpt}.bpk` with the
/// given modified time (so mtime ordering is deterministic).
fn write_ckpt(dir: &std::path::Path, ckpt: &str, mtime: std::time::SystemTime) {
    for base in [MODEL_NAME, OPTIM_NAME] {
        let p = dir.join(format!("ar-{base}-{ckpt}.{RECORD_EXT}"));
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
    // the search must ignore a canonical (non-history) file (no `-it` training-step suffix).
    std::fs::write(d.0.join(format!("ar-{MODEL_NAME}.{RECORD_EXT}")), b"x").unwrap();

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
        d.0.join(format!("ar-{MODEL_NAME}-{ckpt}.{RECORD_EXT}"))
            .exists()
            && d.0
                .join(format!("ar-{OPTIM_NAME}-{ckpt}.{RECORD_EXT}"))
                .exists()
    };
    assert!(!exists("e0-it10"), "the prune must delete the oldest pair");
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

// ---- ParamId persistence across relaunches ----------------------------------------
//
// `ParamId` keys the optimizer state, and `init()` mints new random ids in each new
// process. Thus a resumed run keeps its AdamW state only if `load_record` restores the
// persisted id of each param. Without that, each relaunch of the restart loop orphans the
// whole loaded state, a silent reset of the moments. Each checkpoint then saves the dead
// entries again, next to the new ones. The optim record then grows by ~2× the model size
// at each relaunch. These tests pin the restore of the ids.

/// A model and config with one param: the minimal unit that the generic load and save
/// functions accept.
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

/// One AdamW training step on `loss = sum(w)` (a gradient of ones). It creates or advances
/// the optimizer state of `w`.
fn step_once(model: TinyModel, optim: &mut ModuleOptimizer) -> TinyModel {
    let loss = model.w.val().sum();
    let grads = loss.backward();
    let grads = burn::optim::GradientsParams::from_grads(grads, &model);
    optim.step(1e-2, model, grads)
}

/// Read the optim record file and return `(tensor param_ids, momentum time)`: the facts on
/// disk that show an orphaned state or a growth of the record.
fn optim_file_facts(dir: &std::path::Path) -> (Vec<Option<u64>>, u64) {
    let path = dir.join(format!("ar-{OPTIM_NAME}.{RECORD_EXT}"));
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

    // A new `init()` mints a new random id. The load must restore the persisted id, because
    // it keys the optimizer state.
    let loaded: TinyModel = args.load_model(&TinyConfig {}, &device).unwrap();
    assert_eq!(saved_id, loaded.w.id);
    // The load also restores the value.
    let w: Vec<f32> = loaded.w.val().into_data().iter::<f32>().collect();
    assert_eq!(vec![1.0, 2.0], w);
}

#[test]
fn optim_state_survives_relaunch_without_growing() {
    let d = TmpDir::new("optim_relaunch");
    let args = args_in(&d.0);
    let device = Device::default().autodiff();
    let optim_config = AdamWConfig::new();

    // Process 1: init, one training step (creates the AdamW state), checkpoint.
    let model = args.load_or_save_model(&TinyConfig {}, &device);
    let live_id = model.w.id.val();
    let mut optim = args.load_or_save_optim(&optim_config);
    let model = step_once(model, &mut optim);
    args.save_model(&model);
    args.save_optim(&optim);

    // AdamW state for the single param = moment_1 + moment_2, first training step ⇒ time = 1.
    let (ids, time) = optim_file_facts(&d.0);
    assert_eq!(vec![Some(live_id); 2], ids);
    assert_eq!(1, time);

    // Two simulated relaunches of the restart loop. The state must stay with its param (the
    // time counter continues), not become orphaned (a new state has time = 1). The
    // record must not grow (an orphaned state adds 2 dead tensors at each pass).
    for relaunch in 1..=2u64 {
        let model = args.load_or_save_model(&TinyConfig {}, &device);
        assert_eq!(
            live_id,
            model.w.id.val(),
            "relaunch {relaunch}: id restored"
        );
        let mut optim = args.load_or_save_optim(&optim_config);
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
