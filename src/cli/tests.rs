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
        std::fs::File::open(&p).unwrap().set_modified(mtime).unwrap();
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
        d.0.join(format!("ae-{MODEL_NAME}-{ckpt}.{RECORD_EXT}")).exists()
            && d.0.join(format!("ae-{OPTIM_NAME}-{ckpt}.{RECORD_EXT}")).exists()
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
