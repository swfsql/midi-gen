# 01: The check script, the access hook, the box list, and no host path

Status: resolved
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

- [x] `scripts/check.sh` runs the six steps of the spec, in order. Its header
      lists them.
- [x] Each cargo step fails on a warning, also when a color code comes before
      the word.
- [x] The host-path step fails on a path of this box in a tracked or an
      untracked file. The script gets the roots from this box, so it names no
      path of the box.
- [x] The prose ratchet runs `ste-lint.py --enable history` on each `.rs` and
      `.md` file that differs from `HEAD`, and on each new file. A new file
      has no hard violation. A changed file has no more hard violations than at
      `HEAD`. When the linter is not on the box, the step prints a note and
      passes.
- [x] Each warning that the cargo steps give at the start of this ticket is
      fixed, `cargo doc` included.
- [x] `scripts/check.sh` passes before each commit of this ticket, from the
      commit that adds it.

### The hook and the box list

- [x] The hook is a copy of the access hook of `../burn-mamba-example`, with
      the roots of the spec. The two data roots are the directories that
      `MIDI_FILES_PATTERN` and `ARTIFACT_DIR` name before this ticket. The
      hook and its settings stay local: git ignores `.claude/`.
- [x] One allowed path passes the hook and one other path is refused. The
      result is under `## Comments`.
- [x] `.gitignore` has `tmp/`.
- [x] `docs/box.tsv` lists `burn-mamba`, `burn-stack` and `burn` (`v0.22.1`),
      in the format of `../burn-stack/docs/box.tsv`.

### No host path

- [x] `MIDI_FILES_PATTERN` is gone. Each stage that reads a song takes a
      required `--corpus <dir>` and reads the `*.mid` files in it. A missing
      flag stops the stage with a message that names the flag.
- [x] The sample song of the run config is a file name inside the corpus
      directory.
- [x] `ARTIFACT_DIR` is gone. The quantization dump of `--stage sanity` writes
      under `--artifacts-path`. `get_sub_dir` takes the parent directory.
- [x] `run.sh` finds the repo from its own path. Its usage is
      `run.sh <artifacts-dir> <corpus-dir>`, with the stage `ar`. It passes
      `--corpus`, and it stops when `ar-COMPLETE` exists. The loop does not
      change in other ways. `bash -n run.sh` passes.
- [x] `scripts/instrument_changes.py` takes a required `--dir`. The examples of
      `scripts/lane_diag.py` and `scripts/README.md` use placeholders.
- [x] `CLAUDE.md`, `BACKLOG.md`, `docs/agents/testing.md` and the resolved
      ticket 03 of `bump-burn-mamba-main` use placeholders for their host
      paths. In the resolved ticket, only the path changes.

### Tests, docs and version

- [x] `src/cli/tests.rs` tests that `--corpus` parses, and that a stage that
      reads a song stops without it. The `get_sub_dir` tests of
      `src/utils/tests.rs` are ported to a parent directory that the test
      gives. No test is deleted.
- [x] `docs/agents/code-review.md` and `docs/agents/testing.md` name
      `scripts/check.sh` as the checks that already ran.
- [x] In `CLAUDE.md`, the run command, the check command and each changed name
      follow. Nothing else in it changes.
- [x] `Cargo.toml` goes from 0.3.0 to 0.4.0 in the first commit that changes the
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

## Comments

**2026-12-06, implementation.** Two commits: `f95e018` (zero doc warnings, the
box list and `tmp/`), and the commit of this note (the rest).

- **The warnings at the start of this ticket.** The three `cargo check` steps
  gave no warning. `cargo doc --no-deps` gave 32 warnings, all doc links. A
  link to a private item, or to an item that is gone, is a code span now, with
  the same words. Three links got the right target, and three redundant
  explicit targets are gone. Tickets 07 to 09 rewrite this prose.
- **The binary.** `src/main.rs` has `#![allow(warnings)]`, so a warning of the
  binary does not reach the check. With `--force-warn` on `unused`,
  `dead_code`, `deprecated` and `unused_must_use`, the binary gave no warning.
  After the review, the maintainer asked to delete the attribute. Without it,
  the three `cargo check` steps gave no warning on the binary.
- **The corpus flag.** `AppArgs::parse_from` reads the arguments after the
  executable path, so a test can parse them. `--training`, `--lane-diag` and
  `--stage sanity` read songs. `--inference` alone reads no song, because
  inference is seedless. The parse makes its default temporary directory after
  its checks, so a parse that stops makes no directory. The error is
  `ArgsError::MissingCorpus`.
- **The corpus files.** `song::corpus::corpus_files` gives the `*.mid` files of
  the directory, in alphabetical order. It escapes the glob characters of the
  directory name. It has no test, because the tests of `song/corpus` do not
  read the disk.
- **The sample song.** `RunConfig::sample_song_path` becomes
  `sample_song_file`, a file name in the corpus directory. The new name shows
  that the value is not a path. `meta.json` of `--lane-diag` holds the joined
  path, as before. `scripts/lane_diag.py` does not read that field.
- **The sanity dumps** take the corpus directory. The quantization dump takes
  `--artifacts-path` and the corpus directory. No code calls the quantization
  dump, as at the start of this ticket.
- **`run.sh`** also stops before the build when the corpus directory does not
  exist. Without the two arguments, it prints the usage and stops. In both
  cases, it makes no artifacts directory.
- **The check.** These results come from copies of `no_warnings` and
  `check_prose` in `/tmp`, and from probe files that are gone now:
  - `no_warnings` gave exit 1 for a warning with a color code, 1 for a plain
    warning, 1 for a failed command and 0 for clean output.
  - An untracked file with a host path failed step 1.
  - A new `.md` file with one semicolon failed the prose step.
  - With no linter in `$HOME`, the prose step printed its note and passed.
  - Before the commit of this note, `scripts/check.sh` passed: zero warnings
    in each cargo step, and 284 tests.
- **Mutation result.** The `get_sub_dir` tests needed the new signature before
  they compiled. Both breaks are undone.
  - Break 1: `get_sub_dir` ignores its parent and joins under `mutant`.
    `get_sub_dir_joins_a_direct_child_of_its_parent` failed.
  - Break 2: no parent assert. `get_sub_dir_rejects_a_nested_path` failed.

  The three CLI tests failed at run time before their code.
- **The hook.** A `Read` of `../burn-stack/GLOSSARY.md` and a `Read` in the
  corpus directory pass. A `Write` in the artifacts root, a `Read` of
  `../hf-hub/README.md` and the Bash command `ls /etc` each get `deny`.
- **The approval file.** The auto mode of the agent refused to write
  `.claude/access-approved.txt`, because only the user edits it. The user adds
  the two lines `../burn-mamba/.scratch/` and `../burn-stack/.scratch/`.
- **The deny message** names "the access allowlist of CLAUDE.md", as in the
  copy of burn-mamba-example. `CLAUDE.md` gets that rule in ticket 06.
- **The box list** is equal to the first five lines of
  `../burn-mamba-example/docs/box.tsv`. This ticket did not run
  `setup-box.sh`, because it clones the three repos.
- **A new term** for the glossary: **corpus directory**, the directory of
  `--corpus`. `GLOSSARY.md` does not have it.
- **The version.** `Cargo.toml` goes from 0.3.0 to 0.4.0 in the second commit.
  Phase B moved burn-mamba from 0.33.0 to 0.90.0, and midi-gen stayed at 0.3.0.
- **The review** (`/mattpocock-skills:code-review`, standards and spec). These
  findings are fixed in the second commit:
  - The `corpus` field of `AppArgs` is private, so `AppArgs::corpus` is the
    one way to read it.
  - The stop test pins `ArgsError::MissingCorpus`, and the message names
    `--corpus`.
  - A `get_sub_dir` test name, a placeholder of `CLAUDE.md`, two long doc
    lines, a name in `lane_diag.rs`, and two comments of `scripts/check.sh`.
  - `scripts/README.md` points `--dir` at the full set in `bak/` again.
- **The review findings that stay:**
  - The two `.scratch/` roots come from the approval file, as in
    burn-mamba-example. The hook code does not hold them.
  - `/tmp` is a read root, as in burn-mamba-example. Bash can write there.
  - The parse panics on an unused argument, as before this ticket.
  - The training and `--lane-diag` each read the sample song, as before this
    ticket.
