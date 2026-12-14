# AGENTS.md

midi-gen generates polyphonic multi-instrument MIDI songs with a beat-relative
Mamba-3 slice autoregressor (`SliceAr`). Each song parses into beat-relative
simultaneity slices (`PPQ = 24`). A bidirectional slice encoder embeds each
slice, a `burn-mamba` `Layers<Mamba3>` stack models temporal progression with
`O(1)` recurrent state, and a causal slice decoder emits the next slice.
[`burn-mamba`](../burn-mamba) re-exports [`burn-stack`](../burn-stack).

## Build and test

```bash
scripts/check.sh   # check before each commit (its header lists all six steps)
cargo check        # debug session on flex (CPU default)
cargo test --lib --features "check-inf,check-nan" <test name> -- --test-threads=1
bash -n run.sh     # only check of run.sh that an agent runs
# the user runs these, not you, on CUDA:
./run.sh <artifacts>/<name>--NNN <corpus-dir>
cargo run --release --features "backend-cuda,fusion" -- --inference --artifacts-path <artifacts>/<name>--NNN
cargo run --release -- --stage sanity --artifacts-path <artifacts> --corpus <corpus-dir>
```

Operational constraints for runs (the user runs all training and CUDA runs):

- **Restart loop (`run.sh`):** stops after `max_runtime_secs` (~2 h) to free a
  host RAM leak and resumes from records on disk until `ar-COMPLETE`. Every
  piece of volatile training state must survive a restart.
- **VRAM cap:** RTX 2060 (6 GB). Keep training peak at or below ~4.6 GB.
  `cubecl.toml` pins `max_streams = 1` against a VRAM leak.
- **Run directory (`<artifacts>/<name>--NNN`):** holds `ar-` configs, `.bpk`
  records, `ar-tensorboard/`, renders (`sampled`, `greedy`, `teacher-forced`,
  `ground-truth.mid`) and `ar-COMPLETE`. Training optimizes exact unweighted NLL
  (`loss/total`) across all eight categorical heads.

## Where to look

- `CODING_STANDARDS.md`: code, autodiff, doc and prose standards (read before
  writing or reviewing code).
- `GLOSSARY.md`, `../burn-mamba/GLOSSARY.md` and `../burn-stack/GLOSSARY.md`:
  domain terms. `docs/adr/`: architectural decisions.
- `docs/notation.md`: tensor shape suffixes. `docs/file-map.md`: directory and
  module map. `src/integration/mod.rs` header: test builders and hints.
- `src/slice_ar/mod.rs`, `src/slice_ar/model/mod.rs` and
  `src/slice_ar/model/loss.rs` headers: pipeline and math reference.
  `.scratch/slice-ar/spec.md`: full architecture spec.
- `BACKLOG.md`: priority list, measured evidence and §History decoder for old
  commits and configs. `README.md` and `scripts/README.md`: user and reader
  scripts docs.
- `docs/agents/`: skill wiring (`issue-tracker.md`, `triage-labels.md`,
  `domain.md`, `testing.md`, `agent-brief.md`, `code-review.md`).
- `../burn-mamba/` and `../burn-stack/`: start from their `AGENTS.md` (the revs
  in `Cargo.lock` win over HEAD).
  `../burn-stack/docs/burn/autodiff-semantics.md`: Burn 0.22.1 autodiff rules.
- `docs/box.tsv`: sibling directories (`../burn-stack/scripts/setup-box.sh`
  creates missing ones).

## Workspace rules

- **Access allowlist** (applies to every agent and command):
  - Read and write: this repo and auto-memory.
  - Read: `../{burn-mamba,burn-stack,burn,cubecl,cubek,burn-mamba-example}/`,
    corpus and artifacts roots, cargo registry, toolchains and
    `~/{.claude,.gemini}/`.
  - Write tickets only: `../burn-mamba/.scratch/` and `../burn-stack/.scratch/`.
    Changes in those repos start as tickets in their own trackers.
  - `/tmp`: read tool output and move discarded work into it.
  - Reach allowed siblings by exact path, not by listing the parent directory.
    Ask the user before touching any other path.
- **File edits:** always use Edit/Write tools (no `sed -i`, heredoc writes or
  Python writes). Use the shell to read, inspect (`rg`, `cat`), move or copy
  whole files (`mv`, `cp`), and write throwaway scripts in `tmp/`. Never run
  `cargo fmt`.
- **Dangerous-command guard (`dcg`):** blocks `git add -A`, `git commit --amend`
  and `>` redirects with variable paths. Use explicit paths and write complete
  commit messages upfront.
- **Background work:** run commands longer than ~1 min in the background and
  return the turn rather than polling with foreground loops or `sleep`.
- **Agents:** on Claude, run one agent at a time to avoid cold prompt caches.
  Keep each agent batch around 2–3k lines of reads and state the batches first.
- **Temporary work:** store in `tmp/<ticket>/` with a sibling `<name>.discard`
  tag (restarts clear `/tmp`). Move expired tagged items to `/tmp` at session
  end.
- **Memory:** ask the user before writing to auto-memory.
- **Commits and pushes:** commit complete work when `scripts/check.sh` passes,
  with a title, short body and `Co-Authored-By:` trailer. Bump the minor version
  on the first breaking commit (persisted config/record field, CLI, or minor
  dependency pin bump). Skills that change `.scratch/` ticket files commit only
  those files automatically. Do not push (the user pushes).
