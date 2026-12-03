# 01: The check script, the access hook, the box list, and no host path

Status: ready-for-agent
Blocked by: None (can start immediately)
Spec: `.scratch/docs-overhaul/spec.md`

**What to build:** One command, `scripts/check.sh`, checks a commit. It checks
for zero warnings on the three feature sets, the tests, the docs, no host path
and no worse prose. The code reads the corpus from a CLI flag, so no tracked file
holds a path of this box. `run.sh` stops when a run is complete. A local hook
limits access to an allowlist. The spec gives the details (Implementation
Decisions, "Ticket 01").

## Context

This ticket is the first of ten (`.scratch/docs-overhaul/issues/`). Each later
ticket runs `scripts/check.sh` before each commit. Ticket 06 rewrites
`CLAUDE.md`, so this ticket changes only the lines of `CLAUDE.md` that name an
item that it changes.

## Acceptance criteria

### The check

- [ ] `scripts/check.sh` runs the six steps of the spec, in order. Its header
      lists them.
- [ ] Each cargo step fails on a warning, also when a color code comes before
      the word.
- [ ] The host-path step fails on a path of this box in a tracked or an
      untracked file. The script gets the roots from this box, so it names no
      path of the box.
- [ ] The prose ratchet runs `ste-lint.py --enable history` on each `.rs` and
      `.md` file that differs from `HEAD`, and on each new file. A new file
      has no hard violation. A changed file has no more hard violations than at
      `HEAD`. When the linter is not on the box, the step prints a note and
      passes.
- [ ] Each warning that the cargo steps give at the start of this ticket is
      fixed, `cargo doc` included.
- [ ] `scripts/check.sh` passes before each commit of this ticket, from the
      commit that adds it.

### The hook and the box list

- [ ] The hook is a copy of the access hook of `../burn-mamba-example`, with
      the roots of the spec. The two data roots are the directories that
      `MIDI_FILES_PATTERN` and `ARTIFACT_DIR` name before this ticket. The
      hook and its settings stay local: git ignores `.claude/`.
- [ ] One allowed path passes the hook and one other path is refused. The
      result is under `## Comments`.
- [ ] `.gitignore` has `tmp/`.
- [ ] `docs/box.tsv` lists `burn-mamba`, `burn-stack` and `burn` (`v0.22.1`),
      in the format of `../burn-stack/docs/box.tsv`.

### No host path

- [ ] `MIDI_FILES_PATTERN` is gone. Each stage that reads a song takes a
      required `--corpus <dir>` and reads the `*.mid` files in it. A missing
      flag stops the stage with a message that names the flag.
- [ ] The sample song of the run config is a file name inside the corpus
      directory.
- [ ] `ARTIFACT_DIR` is gone. The quantization dump of `--stage sanity` writes
      under `--artifacts-path`. `get_sub_dir` takes the parent directory.
- [ ] `run.sh` finds the repo from its own path. Its usage is
      `run.sh <artifacts-dir> <corpus-dir>`, with the stage `ar`. It passes
      `--corpus`, and it stops when `ar-COMPLETE` exists. The loop does not
      change in other ways. `bash -n run.sh` passes.
- [ ] `scripts/instrument_changes.py` takes a required `--dir`. The examples of
      `scripts/lane_diag.py` and `scripts/README.md` use placeholders.
- [ ] `CLAUDE.md`, `BACKLOG.md`, `docs/agents/testing.md` and the resolved
      ticket 03 of `bump-burn-mamba-main` use placeholders for their host
      paths. In the resolved ticket, only the path changes.

### Tests, docs and version

- [ ] `src/cli/tests.rs` tests that `--corpus` parses, and that a stage that
      reads a song stops without it. The `get_sub_dir` tests of
      `src/utils/tests.rs` are ported to a parent directory that the test
      gives. No test is deleted.
- [ ] `docs/agents/code-review.md` and `docs/agents/testing.md` name
      `scripts/check.sh` as the checks that already ran.
- [ ] In `CLAUDE.md`, the run command, the check command and each changed name
      follow. Nothing else in it changes.
- [ ] `Cargo.toml` goes from 0.3.0 to 0.4.0 in the first commit that changes the
      CLI or the run config. That commit message also says that phase B moved
      burn-mamba from 0.33.0 to 0.90.0 with no bump.

## Run directory

The sample song field of the run config changes, so an old run directory does
not load. This is already true since phase B. The next run needs a fresh
`name--NNN` directory, and the restart loop gets the corpus directory as its
second argument.

## References

- `../burn-mamba-example/scripts/check.sh`: `no_warnings`, `check_prose` and
  the host-path step. Its ratchet compares with another base, and it has a
  `CI` guard. Here the base is `HEAD`, and there is no guard.
- `../burn-mamba-example/.claude/hooks/access-allowlist.py`, and the hook entry
  of its `.claude/settings.local.json`.
- `../burn-stack/docs/box.tsv`, and the header of
  `../burn-stack/scripts/setup-box.sh` for the format.
- The corpus pattern in `src/lib.rs`, the artifact root and `get_sub_dir` in
  `src/utils/`, the sample song of the experiment config, the CLI in
  `src/cli/`, and the sentinel name in `src/train_harness/`.
- Seam: "Training windows and the run harness" of `docs/agents/testing.md`
  (`src/cli/tests.rs`).
