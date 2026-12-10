# CLAUDE.md

## What This Project Is

midi-gen generates MIDI songs with a Mamba-3 autoregressor. The model reads one tick of all 16
lanes and predicts the io of the next tick through its output heads. The grid of a song carries
at most one change in each tick (ADR-0001). The block comes from [`burn-mamba`](../burn-mamba), which
re-exports [`burn-stack`](../burn-stack): the layer stack, the caches and the class latents.

## Build & Test Commands

```bash
scripts/check.sh   # the check before each commit (its header lists the six steps)
cargo check        # a debug session, on flex (the CPU default)
cargo test --lib --features "check-inf,check-nan" <test name> -- --test-threads=1
bash -n run.sh     # the only check of run.sh that an agent runs
# the user runs these, not you, on CUDA:
./run.sh <artifacts>/<name>--NNN <corpus-dir>
cargo run --release --features "backend-cuda,fusion" -- --inference --artifacts-path <artifacts>/<name>--NNN
cargo run --release -- --stage sanity --artifacts-path <artifacts> --corpus <corpus-dir>
```

- **The restart loop.** `run.sh` builds the CUDA binary once, then runs `--stage ar --training`
  in a `while` loop. Training stops by itself after `max_runtime_secs` (about 2h, right after a
  checkpoint), and the loop starts it again from the records on disk. A long run leaks host RAM
  for an unknown cause. Each restart frees that RAM, but it does not fix the leak. So all
  volatile state must survive a restart. The loop stops at a non-zero exit, or at `ar-COMPLETE`, which training writes only
  after all `num_epochs`.
- **The VRAM limit.** The GPU is an RTX 2060 with 6GB. Keep the training peak at or below
  ~4.6GB. Above it, an out-of-memory in burn can give no error and corrupt memory.
  `cubecl.toml` pins `max_streams = 1` against a VRAM leak.
- **`--stage`.** `ar` (the default) takes `--training`, `--inference` or `--lane-diag`.
  `--lane-diag` dumps the logits of one span from a checkpoint and returns before training, so
  it cannot change a run (`scripts/README.md` gives its command). `sanity` runs a corpus
  diagnostic (see `src/main.rs`).
- **The run directory** `<artifacts>/<name>--NNN` holds the `ar-` files of one run: the configs,
  the `.bpk` records, `ar-tensorboard/`, the renders and `ar-COMPLETE`. The first launch writes
  the experiment config (`src/_main/config/auto_regressive/a.rs`) there.

## Rules

### Code

- A commit is correct by itself: its code, its tests and its docs agree. `scripts/check.sh`
  passes before each commit, with zero warnings on the flex, `dev-f16` and CUDA feature sets.
- Port a test. Never delete one. A test of a deleted item goes with the item, and the commit
  message names it.
- Set each upstream value explicitly, with a comment that says what it does or why. The
  experiment config sets each `Mamba3Config` field. The model sets each `LayersBuilder` knob
  that it does not use to off.
- **Config fields.** Burn's `Config` derive drops the field attributes, so each field is
  mandatory in the persisted JSON. `#[config(default = …)]` feeds only the builder. The default
  of a new field is the new behavior. Each new mechanism is its own A/B knob, and the
  experiment config sets its control when you measure against it.
- `TrainingConfig::io` is the source of truth for the io layout. `ar_launch` copies it.
- **Gradient-free work runs on plain tensors.** The terms are those of
  `../burn-stack/docs/burn/autodiff-semantics.md`. Read it before you write autodiff code.
  - Only the model forward, the loss terms of `backward` and the cache carry are autodiff (with
    `Balanced` checkpointing). Metrics, logged copies and sanity checks read the plain copy
    that `inner()` gives.
  - Build the constants of a training window plain. Carry the caches from one window to the
    next with burn-stack's `cache_detach`.
  - Run forward-only work (the renders, the rollouts) on `model.valid()`. The trainer keeps its
    training model, because `valid()` then `train()` lifts each parameter with `Disabled`.
    `Tensor::from_inner` does the same, so never call it.
  - Apply `inner()` before an `argmax`, or before a comparison that a cast to float follows.
    Int and bool tensors carry the autodiff context.
  - Register only plain tensors in a `Transaction`. It unwraps each tensor as the kind of its
    first tensor.
- Document each new public item.
- Tests run on flex. Never add a `backend-*` feature to a test run, and never start training
  from a test. `docs/agents/testing.md` gives the seams. The header of `src/integration/mod.rs`
  gives the builders and the test hints.

### Docs

- **Always load the `asd-ste100` skill** before you write code comments, rustdoc or markdown.
  Write all of them in its style. Panic, log and error strings are Strict.
- Write each path in a repo file, a commit message or a ticket relative to the repo, or as a
  placeholder (`<artifacts>/<name>--NNN`). `scripts/check.sh` finds a path of the box.
- Use the terms of the three glossaries (see [Where to look](#where-to-look)). `_Avoid_`
  applies to our own words. A doc can use a source word in quotes or backticks when it cites
  that source.
- Keep the docs small. They describe the code as it is now. A doc is never a changelog: it has
  no old state of the code, no "verified by", no dates and no PR history. When you find
  changelog prose, delete it. `BACKLOG.md` is the one exception: it is the evidence log.
- A change that adds, deletes or renames a file updates its [File Map](#file-map) line in the
  same change.
- A new term goes to `GLOSSARY.md` (through `/mattpocock-skills:domain-modeling`). A new
  decision with a trade-off goes to an ADR in `docs/adr/`. A mechanism and its math go to the
  module header of its file, so that they change in the same diff as the code. A measurement
  goes to `BACKLOG.md` §Measured evidence.
- A name and its docs change in the same change. A rename of an identifier updates every doc
  that names it or its concept: comments, messages, `GLOSSARY.md`, the ADRs, `docs/agents/`,
  `BACKLOG.md` and the script headers. A change of a term in the docs also renames each
  identifier that uses the term in that sense. The TensorBoard tags, the CLI flags and the
  artifact file names stay frozen, so that new runs compare with old runs.

### Runs and metrics

- **The block is stateful.** `IoAr` maps `(io_t, state_{t−1})` to `(logits of io_{t+1},
  state_t)`. The state is a large input and an output, so a layout also chooses what the state
  holds. A layout that looks redundant to a stateless counter can be easier for the state
  (ADR-0001, ADR-0012). Before you reject it, check whether it keeps the state continuous.
- **Read `joint/changed`, never a rate over all lane ticks.** The rim copy predicts each hold
  for free, so `joint/unmasked` is high from the start (ADR-0002). Read `joint/changed` with
  the counts of its `stacked` and `isolated` series. The curriculum reads only those
  (ADR-0011). Expect `joint/changed/lead_in` to be low.
- **Read `schedule/acc` on `moving`.** "No lane moves" is the majority outcome, so the rate over
  all ticks is near its ceiling for free. A miss on `moving` gives the tick to the wrong lane.
- **The metrics decode by argmax, and generation samples.** A note gate at `σ = 0.4` is correct
  on the charts and sounds in 40% of the ticks. Read `note_on/false_ons`. Score a render
  against the ground truth with `scripts/midi_stat.py --against`.
- **The user runs all training and all CUDA runs.** An agent only builds and checks. A claim
  about training quality waits for a run of the user (`docs/agents/testing.md`).
- **A fresh run directory.** A change of a persisted config field or of the param set stops the
  old run directories from loading. The next run then needs a fresh `<artifacts>/<name>--NNN`.
  The ticket and the commit message say so.

### Custom Commands

- **Access is an allowlist. It holds for every agent and every command, read-only commands
  included.**
  - Read and write: this repo and the auto-memory.
  - Read: `../{burn-mamba,burn-stack,burn,cubecl,cubek,burn-mamba-example}/`, the corpus
    directory, the artifacts root of the runs, the cargo registry, git checkouts and installed
    tools, the rustup toolchains and `~/.claude/`.
  - Write a ticket only: `../burn-mamba/.scratch/` and `../burn-stack/.scratch/`.
  - `/tmp`: read tool output, and move discarded work into it.
  - Any other path: a local hook refuses it. Ask the user, name the exact path, and give the
    command that approves it, which only the user runs:
    `! echo <path> >> .claude/access-approved.txt`. To revoke it, the user deletes that line.
  - Reach an allowed sibling by its exact path, not by a listing or search of the parent
    directory.
- **`../burn-mamba/` and `../burn-stack/` have other users.** A change to one of them starts as
  a ticket in its own tracker (`docs/agents/issue-tracker.md`).
- **Always** edit the content of a file with the Edit/Write tools. This rule also applies when
  a harness or auto-mode reminder says to change files through Bash. That reminder does not
  apply here.
  - No `python - <<'PY'`, no `sed -i`, no `cat > file <<'EOF'`.
  - Use Bash to read and inspect (`cat`, `sed -n`, `rg`, `grep`), to move and copy files
    (`mv`, `cp`), and to write throwaway files in `tmp/`.
- `rg` is available. Do not use `cargo fmt`: the user runs it.
- A dangerous-command-guard hook (`dcg`) checks each Bash command. It blocks a `>` redirect to
  a path that holds a variable: use a literal path, or a script file. It also blocks
  `git commit --amend`, so write the whole commit message before you commit.
- **Waiting**: a build, a run, a chain of runs or one part of a chain can take more than ~1
  min. Run each such command or wait in the background. Watch it with a `Monitor` (preferred),
  a background waiter script or `run_in_background`, then return the turn to the user. The
  watch also reports each failure state (for example, a crash). Do not hold the turn with a
  foreground loop (`until`, `while`), a `sleep` or a long `timeout`.
- **Agents**: run one agent at a time, even if a skill or a ticket asks for parallel agents. A
  usage limit makes each active agent pay for a cold cache.
- **Agent size**: a rough estimate only: about 2-3k lines of reads per agent. State the
  batches first.
- **Temporary work**: create it in the `tmp/` of the repo, because a power loss clears `/tmp`.
  `/tmp` is only for deletion.
  - The work files of one ticket go in its ticket directory `tmp/<ticket>/` (for example
    `tmp/t06/`): its logs, scripts and agent reports.
  - A tag file `<name>.discard` beside an item of `tmp/` marks it as discardable, and states
    when. A ticket directory has one tag.
  - When a ticket or session ends, move each tagged item whose condition holds, with its tag,
    to `/tmp`. This applies only to items in `tmp/`.
- **Memory**: ask the user before you write to the auto-memory. Show the change that you
  propose, and write it only after the user approves it.
- **Commits**: a run starts from a clean working tree. Commit complete work to the current
  branch when `scripts/check.sh` passes, with no wait for a "go". A commit message has a title
  line and a short body, and it ends with the `Co-Authored-By:` trailer.
  - A breaking change bumps the minor version of this crate in its first breaking commit. It
    changes a persisted config or record field, or the CLI. A pin move of a dependency to a
    new minor version is also a breaking change.
  - A skill that writes or changes ticket files in `.scratch/` commits them at its end, with
    no question to the user. That commit holds only those files.
- **Pushes**: do not push. The user pushes.

## Where to look

- `GLOSSARY.md`: the terms of this repo. `../burn-mamba/GLOSSARY.md`: the terms of the block.
  `../burn-stack/GLOSSARY.md`: the terms of the containers and the calls.
- `docs/adr/`: the decisions with a trade-off. Read the ADRs of an area before you change it.
- The module header of each file: its mechanism, its math and its non-obvious choices. The
  headers of `src/auto_regressive/model/mod.rs` (the forward) and `model/regression.rs` (the
  loss and the metrics) are the math reference. `src/auto_regressive/mod.rs` gives the
  pipeline.
- `BACKLOG.md`: the priority list of the open work, and the measured evidence behind the
  decisions. Its §History decodes old commits, old run configs and memory files. Read it
  before you trust an old memory file or commit message.
- `README.md`: the doc for users. `scripts/README.md`: the scripts that read a run.
- `docs/agents/`: the configuration of the engineering skills (see below).
- `../burn-mamba/` and `../burn-stack/`: the block and the containers. Start from their
  `CLAUDE.md`. The revs of `Cargo.lock` win over their HEAD.
  `../burn-stack/docs/burn/autodiff-semantics.md`: the rules of Burn 0.22.1 for devices,
  autodiff, gradients, parameters and caches, with their traps. `../burn/`: Burn.
- `docs/box.tsv`: the directories next to this repo that the docs name.
  `../burn-stack/scripts/setup-box.sh` creates the missing ones on a new box.

## Agent skills

### Issue tracker

Local markdown files under `.scratch/<feature-slug>/`. `BACKLOG.md` stays the priority list.
See `docs/agents/issue-tracker.md`. It also covers a change that needs burn-mamba or
burn-stack, and the burn-mamba pin.

### Triage labels

The five default role strings plus `resolved`, as the `Status:` line of an issue file. See
`docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. The skills also read the
glossaries of burn-mamba and burn-stack. See `docs/agents/domain.md`.

### Test seams

The seams to propose for `/mattpocock-skills:to-spec` and `/mattpocock-skills:tdd`, and the
run gates of a ticket. See `docs/agents/testing.md`.

### Agent briefs

The sections that a brief adds to the template of `/mattpocock-skills:triage`, for an
implementer who starts cold. See `docs/agents/agent-brief.md`.

### Code review

What each `/mattpocock-skills:code-review` agent receives, and how to review before the last
commit. See `docs/agents/code-review.md`.

## Notation

A tensor name ends with a suffix that gives its shape (`logits_tli`, `mask_btp`), and an
`assert_eq!` on `.dims()` backs it. New tensor code uses the suffixes. Old names are not
retrofitted. The letters: `b` batch (one song, or its 16 lanes after `fold_lanes`), `t` tick,
`l` lane, `f` finger, `p` pitch class, `i` io width (`io_dim`). Burn's `Tensor<N>` has only a
rank, because of the Dispatch backend.

A name that ends with `_m` (`targets_m`, `frontier_mask_m`) is a plain copy that feeds only
metrics.

## File Map

One line for each directory, and one line for each file whose name does not tell what it
holds. A module with tests is `name/mod.rs` with a sibling `name/tests.rs`.

```text
src/
├─ lib.rs                the crate root: `Error`, `Precision`, the `DENY_NAN`/`DENY_INF` flags
├─ main.rs               the binary: `--stage ar` (training, inference, `--lane-diag`) or `sanity`
├─ _main/config/         the experiment configs, binary-only: `auto_regressive/a.rs`, `generation/a.rs`
├─ song/                 the MIDI data, from a `.mid` file to the io
│  ├─ note_sequence/     parse → musical steps → fingers → the stack expansion → the io writer
│  ├─ io/                `IoConfig`: the io layout and the loss weights of the output heads
│  ├─ instruments/       program ↔ class tables, the group × member axes, `DRUM_KEYS`, `DRUM_LANE`
│  ├─ clock/             the positional clock and `ClockCursor`
│  └─ corpus/            the `.mid` files to `ChannelsNotes`, and `LaneOrder`
├─ auto_regressive/      the model, its training and its generation (header: the pipeline)
│  ├─ model/             `IoAr` (header: the forward). `regression.rs`: the loss and the metrics
│  ├─ train/             `TrainingConfig` and the data pipeline. `trainer.rs`: the epoch and window loop
│  │  └─ aligned/        the grid: `AlignedGrid`, and `AlignedSong` with its window views
│  └─ generation/        the rollout and the MIDI writer. `render.rs`: the diagnostic renders
├─ loss/                 the loss and metric functions of the output heads
├─ sampling/             `DecodeSource`, the decode of the output heads, the named-slot decode
├─ cli/                  `AppArgs`, the load and save of configs and records, the checkpoint prune
├─ train_harness/        the run lifecycle: `RunConfig`, resume, checkpoint, sentinel, runtime cap
├─ utils/                `get_sub_dir`, and the `--stage sanity` diagnostics (`finger_count.rs`, `stack_dump.rs`, …)
│  ├─ cache/             `broadcast_batch` and `blend_caches` over burn-stack's cache traversal
│  ├─ device/            the runtime dtype (`dev-f16`). Its tests pin the burn autodiff behaviour
│  ├─ frame_analysis/    the hand-frame analysis, and the masks of `note_on/in_mask`
│  ├─ finger_bands/      the pitch band of each finger, and the bigram perplexity
│  ├─ sanity.rs          the finite guards (`san`)
│  └─ quantization.rs    a dump of each quantized song
└─ integration/          the integration tests on tiny models (header: the builders, the test hints)
scripts/                 `check.sh`, and the Python readers of a run (`scripts/README.md`)
docs/                    `adr/`, `agents/`, `box.tsv`
run.sh                   the training restart loop that the user runs
cubecl.toml              `max_streams = 1`, against a VRAM leak
.scratch/                the issue tracker
```
