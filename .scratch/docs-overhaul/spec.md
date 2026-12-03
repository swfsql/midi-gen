# Docs overhaul: the standards of burn-mamba, burn-stack and burn-mamba-example

Status: ready-for-agent

## Problem Statement

The maintainer wants this repo to follow the docs standards of `../burn-mamba`
and `../burn-stack`, and the organization of the user reference
`../burn-mamba-example`. burn-mamba-example did the same work in its
`.scratch/docs-overhaul/`. Its `CLAUDE.md` is the target shape for a consumer
repo.

The docs of this repo do not follow these standards yet:

- `CLAUDE.md` has 1045 lines, about 4 times the sibling files. Most of it is
  architecture, formulas and measured narrative ("measured on HAR-036 …"). Its
  sibling destinations are the module headers, the ADRs, the glossary and the
  evidence log.
- The repo has no `GLOSSARY.md` and no ADRs. The code and the docs use sibling
  words in other senses: "step", "row", "padding", "gate", "head",
  "transition", "readout". Some names come from the removed VQ-VAE stage
  (`clean_decoded_latents`). Some names are wrong (`sample_max_steps` counts
  ticks).
- The repo has no check script, no access allowlist hook, no box list and no
  `README.md`. 114 public items have no doc comment.
- The code holds paths of this box: the corpus pattern, the artifact root of
  the sanity dump, and the sample song. `run.sh` holds the repo path. It also
  waits for an AE-era sentinel (`ae-COMPLETE`), so a run that finishes
  relaunches forever.

## Solution

The grilling session of this spec already did these parts:

- `GLOSSARY.md`: the terms of this repo, in six groups. Each term that the
  sibling glossaries define keeps the sibling meaning. Where this repo needs
  another sense, the glossary gives a qualified term and puts the bare word on
  an `_Avoid_` line.
- `docs/adr/0001` to `0012`, the decisions with a trade-off:
  1. one change per tick
  2. the rim copy
  3. the rectified veto
  4. the chained output heads
  5. the seedless start
  6. the random lane order
  7. training on the generated distribution
  8. the codec-minimal io
  9. the legality projection
  10. no held-out split
  11. the curriculum that reads only changed ticks
  12. moving-hand fingers
- `docs/agents/domain.md` points to the glossary for the words that the
  sibling glossaries also define.

Ten tickets do the rest, in this order. Each ticket is blocked by the ticket
before it, because the tickets share files.

1. A check script, an access allowlist hook, a box list, and no host path in
   the repo.
2. to 5. The renames that the glossary asks for, in four groups of terms.
   One group of terms is small enough for one session, and the code compiles
   after each group.
6. A short `CLAUDE.md`, in the shape of the sibling files.
7. to 9. A prose sweep of the code docs, in three areas of the code. The last
   area adds `#![warn(missing_docs)]`.
10. A short `README.md`.

One more ticket, in its own feature directory, needs triage: the copy of
burn-stack's sanity guards in `utils/sanity`.

## User Stories

1. As an agent, I want a short `CLAUDE.md` that points to each kind of knowledge, so that I load only what my task needs.
2. As an agent, I want the same rules as in the sibling repos, so that I do not learn a second set of rules.
3. As an agent, I want a glossary that keeps the sibling meanings, so that a word means one thing in all three repos.
4. As an agent, I want a qualified term for each other sense of a sibling word, so that "step" has one meaning in a text.
5. As an agent, I want each identifier to use the glossary term, so that a search for a term finds the code.
6. As an agent, I want the ADRs, so that I do not undo a decision that looks strange without its reason.
7. As an agent, I want the math in the module headers, so that the math and the code change in the same diff.
8. As a test writer, I want the formulas in the header of the code under test, so that I derive each expected value by hand.
9. As an agent, I want rules about runs and metrics, so that I do not trust an inflated rate or an argmax metric.
10. As an agent, I want a rule that the block is stateful, so that I judge a layout with its state in mind.
11. As an agent, I want a Notation section, so that I read `_m` and the shape suffixes correctly.
12. As an agent, I want a File Map of directories and unclear file names, so that I find a module fast.
13. As the maintainer, I want one tracked check script, so that each commit gives zero warnings and passes the tests, with one command.
14. As the maintainer, I want the check to cover the flex, `dev-f16` and CUDA feature sets, so that no build breaks unseen.
15. As the maintainer, I want the check to fail on a host path, so that the repo works on a new box.
16. As the maintainer, I want a prose ratchet in the check, so that the prose of a changed file never gets worse.
17. As the maintainer, I want an access allowlist hook, so that an agent cannot read or write a path outside the list without my approval.
18. As the maintainer, I want the corpus directory as a CLI flag, so that the code holds no path of this box.
19. As the maintainer, I want `run.sh` to stop when a run finishes, so that a complete run does not relaunch forever.
20. As the maintainer, I want a box list, so that `../burn-stack/scripts/setup-box.sh` can create the sibling directories on a new box.
21. As the maintainer, I want a version bump on each breaking change, so that the version shows when an old run stops loading.
22. As the maintainer, I want the config fields renamed now, so that the renames cost nothing: the next run needs a fresh directory.
23. As the maintainer, I want the TensorBoard tags, CLI flags and artifact names frozen, so that I can compare new and old runs.
24. As the maintainer, I want a decoder line for each renamed config field, so that I can read the JSON of an old run.
25. As the maintainer, I want the measured narrative in the evidence log, so that `CLAUDE.md` describes only the code as it is now.
26. As the maintainer, I want an agent to ask me before it writes to the auto-memory, so that the memory holds only what I approve.
27. As a reader of the code, I want module headers with no changelog or VQ-VAE prose, so that they describe the code as it is.
28. As a reader of the code, I want a doc on each public item, so that the docs stay complete as the code changes.
29. As a GitHub reader, I want a short `README.md`, so that I can see what the project is and how to run it.
30. As a GitHub reader, I want the README to link the ADRs, so that I can read the reasons behind the design.

## Implementation Decisions

### Rules for all tickets

- Load the `asd-ste100` skill before you write a comment, rustdoc or
  markdown. Comments, rustdoc and markdown are STE-flavored. Panic, log and
  error strings are Strict.
- Use the terms of `GLOSSARY.md` and of the two sibling glossaries. Do not
  edit `GLOSSARY.md` or the ADRs, except for a rename of tickets 02 to 05. A
  new term or a new decision goes as a note under `## Comments` of the ticket.
- Write no host path in a tracked file. Write a path relative to the repo, or
  a placeholder such as `<artifacts>/<name>--NNN`.
- A commit is correct by itself: its code, its tests and its docs agree.
- Do not delete a test. Port it. A test of a deleted item goes with the item,
  and the commit message names it.

### Ticket 01: the check script, the hook, the box list and the host paths

- `scripts/check.sh` runs these steps. Each cargo step fails on a warning.
  1. The host-path step and the prose ratchet. The prose ratchet reads each
     `.rs` and `.md` file that differs from `HEAD`, and each new file. A new
     file has no hard violation. A changed file has no more hard violations
     than at `HEAD`. Both steps always run.
  2. `cargo check --lib --tests --bins --features "check-inf,check-nan"`.
  3. `cargo check --lib --bins --features dev-f16`.
  4. `cargo check --lib --bins --features "backend-cuda,fusion"`: a check, not
     a release build.
  5. `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`.
  6. `cargo doc --no-deps`.
- No CI workflow.
- The hook is a copy of `../burn-mamba-example/.claude/hooks/access-allowlist.py`,
  with these roots:
  - Read and write: this repo and the auto-memory.
  - Read: `../{burn-mamba,burn-stack,burn,cubecl,cubek,burn-mamba-example}/`,
    the corpus directory, the artifacts root of the runs, the cargo registry,
    git checkouts and installed tools, the rustup toolchains, and `~/.claude/`.
  - Write a ticket only: `../burn-mamba/.scratch/` and `../burn-stack/.scratch/`.
  - `/tmp`: tool output and discarded work.
  - The approval file is `.claude/access-approved.txt`.

  Git ignores `.claude/`, so the hook and its settings stay local. Merge the
  hook entry into the existing local settings.
- `.gitignore` adds `tmp/`.
- `docs/box.tsv` lists `burn-mamba` and `burn-stack` (git, no version) and
  `burn` (git, `v0.22.1`), in the format of the sibling lists.
- The host paths go:
  - `MIDI_FILES_PATTERN` goes. Each stage that reads a song takes a required
    `--corpus <dir>` and reads `*.mid` in it. A missing flag stops the stage
    with a clear message.
  - The sample song of the run config becomes a file name inside the corpus
    directory. This changes a persisted config field.
  - `ARTIFACT_DIR` goes. Its one user, the quantization dump of
    `--stage sanity`, writes under `--artifacts-path`. `get_sub_dir` takes the
    parent directory, and its tests are ported.
  - `run.sh` finds the repo from its own path. Its usage is
    `run.sh <artifacts-dir> <corpus-dir>`, with the stage `ar`. It passes
    `--corpus`, and it waits for `ar-COMPLETE`. No other change to the loop.
  - `scripts/instrument_changes.py` takes a required `--dir`. The examples of
    `scripts/lane_diag.py` and `scripts/README.md` use placeholders.
  - Each doc with a host path uses a placeholder: `CLAUDE.md`, `BACKLOG.md`,
    `docs/agents/testing.md`, and the resolved ticket 03 of
    `bump-burn-mamba-main` (only its path changes).
- `docs/agents/code-review.md` and `docs/agents/testing.md` name the check
  script as the checks that already ran, as the sibling files do.
- The version goes from 0.3.0 to 0.4.0 in the first commit that changes the
  CLI or the config. The commit message also records that phase B moved
  burn-mamba from 0.33.0 to 0.90.0 with no bump.
- `CLAUDE.md` changes only the command lines and the names that this ticket
  changes. Ticket 06 rewrites it.

### Tickets 02 to 05: the renames

- **The rule.** Some names use a word of an `_Avoid_` line in the avoided
  sense. Each of them changes to the glossary term. This applies to
  identifiers, persisted config fields, file names, test names, messages, log
  lines and comments.
- **Frozen**: the TensorBoard tags, the CLI flags, and the artifact file names
  (`ar-*`, the `.mid` renders, the `.npy` files that `scripts/lane_diag.py`
  reads).
- Each ticket applies the rule to its own group of terms. The rule decides
  each case that the tables do not name.
- **Ticket 02: musical step, MIDI tick, channel.**

  | Now | After |
  |---|---|
  | "step" in the musical sense: `step_pos`, `pos_in_step`, `new_step`, `StepSpan`, `segment_steps` | musical step: `musical_step…` names |
  | `sample_max_steps` (it counts ticks) | `sample_max_ticks` |
  | "tick" for the time unit of a MIDI file | MIDI tick |
  | "tick" for a quantized slice of the parse, before the stack expansion: `ticks_per_minute` | musical step |
  | "lane" for a channel of the song ("4902 note-bearing lanes") | channel |

- **Ticket 03: lane tick, tail fill, start latent, and the calls of phase B.**

  | Now | After |
  |---|---|
  | "row" for one lane at one tick: `write_io_row`, `RowOverlay`, `io_row`, the pre-song row, a logits row | lane tick, pre-song io |
  | `tail_padding.rs`, `padded_len`, the hold-padded tail | tail fill |
  | `clean_decoded_latents`, `decoded_latents`, the VQ comments | names of ticks or logits |

  "Row" stays where it is burn-stack's row: one sequence of a batch, which
  each lane is after the lanes fold into the batch. The four naming calls that
  phase B left:
  - `Env::inference_device` becomes `plain_device`.
  - The three decode asserts share one message constant.
  - The `caches` and `ar_caches` test builders stay.
  - `drum_mask_m` stays.
- **Ticket 04: note gate, rim gate, frontier threshold, output head.**

  | Now | After |
  |---|---|
  | "gate" for the finger head: `gate_*` | note gate |
  | "gate" for the rim gates: `path_gate_proj`, `gate_from_query` | rim gate |
  | `frontier_gate` | `frontier_threshold` |
  | "head" alone for an output head | output head |

- **Ticket 05: changed tick, rim copy, output rim.**

  | Now | After |
  |---|---|
  | `transition_loss_weight`, "transition-masked" | changed tick: `changed_tick_loss_weight`, "changed-tick" |
  | "copy" or "structural copy" for the rim copy, `g_copy` | rim copy |
  | "readout" for the output map or for a metric | output rim, output map, metric |

  "Transition" stays in the bigram counts of `utils/finger_bands`.
- Each doc that names a renamed item follows in the same change: `CLAUDE.md`
  (names only), `GLOSSARY.md`, the ADRs, `docs/agents/`, `scripts/`, and the
  open ticket of `dev-f16-configure-once`. Resolved tickets stay as they are.
- `BACKLOG.md` follows the glossary in all of its sections. §History gets one
  decoder line for each renamed config field or param, so that the files of an
  old run directory stay readable.
- A rename ticket that renames a persisted config field or a param of the
  model record bumps the minor version in its first such commit. Ticket 02
  goes from 0.4.0 to 0.5.0. A rename ticket with no such rename does not bump.

### Ticket 06: the `CLAUDE.md` redo

- Before you write, load the `mattpocock-skills:writing-for-agents` and
  `asd-ste100` skills. Read the three glossaries and `docs/adr/`.
- The sections follow the sibling files, at about 250 lines or fewer:
  1. a summary of about 4 lines,
  2. Build & Test Commands: `check.sh`, the CUDA run through `run.sh`, the
     restart loop and the `COMPLETE` sentinel, the VRAM limit, the host-RAM
     leak, `--stage` and `--lane-diag`,
  3. Rules: Code, Docs, Runs and metrics, Custom Commands,
  4. Where to look,
  5. Agent skills, in its current `###` form,
  6. Notation,
  7. File Map.
- **Code rules**:
  - A commit is correct by itself.
  - Zero warnings at each commit.
  - Port tests, and never delete one.
  - Set each upstream value explicitly, with a comment that says what it does
    or why.
  - Each config field is mandatory in the persisted JSON. The default of a new
    field is the new behavior. Each new mechanism is its own A/B knob, and the
    experiment config sets its control.
  - `TrainingConfig::io` is the source of truth for the io layout.
  - Gradient-free work runs on plain tensors, as a short list with a link to
    `../burn-stack/docs/burn/autodiff-semantics.md`.
  - Document each new public item.
  - Tests run on flex: never a `backend-*` feature, never training.
- **Docs rules**: the sibling rules. `BACKLOG.md` is the one exception to
  "never a changelog", because it is the evidence log.
- **Runs and metrics rules**:
  - The block is stateful (ADR-0001, ADR-0012).
  - Read `joint/changed`, never the rates over all lane ticks (ADR-0002,
    ADR-0011).
  - Read `schedule/acc` on `moving`.
  - The metrics use argmax and generation samples: read
    `note_on/false_ons`, and score a render with `midi_stat.py --against`.
  - The user runs all training and all CUDA runs. An agent only builds.
  - A config field or a change of the param set needs a fresh `name--NNN`
    directory.
- **Custom Commands rules**: the sibling rules, with these changes:
  - the access allowlist with the roots of ticket 01
  - the waiting rule, one agent at a time, and the agent size
  - `tmp/` with `.discard` tags
  - the `dcg` hook, and no `git commit --amend`
  - ask the user before you write to the auto-memory
  - commits as now, and do not push: the user pushes
  - a breaking change bumps the minor version in its first breaking commit.
    A breaking change is a persisted config or record field, a CLI change, or
    a pin move of a dependency to a new minor version.
  - edit with the Edit and Write tools only, `rg`, no `cargo fmt`
- **Notation**: `_m` is a plain copy that feeds only metrics. The shape letters
  in use are `b` batch, `t` tick, `l` lane, `f` finger, `p` pitch class and `i`
  io width. New tensor code uses the suffixes, with shape asserts. Old names
  are not retrofitted.
- **Where to look**: the three glossaries, `docs/adr/`, the module headers
  (`model/mod.rs` and `model/regression.rs` are the math reference),
  `BACKLOG.md`, `README.md`, `scripts/README.md`, `docs/agents/`,
  `../burn-mamba/`, `../burn-stack/` with its autodiff doc, `../burn/`, and
  `docs/box.tsv`.
- Move each section to its destination. Delete a paragraph only after you
  find its content in a module header, the glossary or an ADR. If you find it
  in none, move it to the module header. If it holds a new term or a new
  decision, add a note under `## Comments`.

  | Section now | Destination |
  |---|---|
  | What This Project Is | the summary |
  | Cargo Commands | Build & Test Commands |
  | Entry Point & Configs | Build & Test, the headers of `main.rs` and of the experiment config, a Code rule |
  | The block is stateful, the design hypothesis | the Runs and metrics rules, ADR-0001, ADR-0002, ADR-0012 |
  | The pipeline diagram | the header of `auto_regressive/mod.rs` |
  | The model, the ties, the loss, the grid, the bootstrap, generation | the headers of `model/mod.rs`, `model/regression.rs`, `train/aligned`, `generation/mod.rs`, and ADRs 0002 to 0005 and 0009 |
  | Formulas | forward, veto, `logit_view`, ties, chains: `model/mod.rs`. Loss, releases, weight tilt, frontier metrics, in-mask: `model/regression.rs`. Io width: `song/io`. Clock: `song/clock` |
  | Measured narrative | `BACKLOG.md` §Measured evidence, where it is not already there |
  | Mamba-3 usage, the MLP, MGR, the cursors | the header of `model/mod.rs` |
  | Data representation | the glossary, ADR-0006, ADR-0012, the headers of `song/note_sequence`, `song/io`, `song/corpus` |
  | Training pipeline, windows, curriculum, TensorBoard planes | the headers of `train/mod.rs` and `train/trainer.rs` |
  | Diagnostics, timing, batched decodes | the headers of `generation/render.rs` and `generation/mod.rs` |
  | Conventions | Notation, the Code rules |
  | Autodiff device discipline | the Code rules, the headers of the sites |
  | Tests | Build & Test, `docs/agents/testing.md`, the header of `src/integration/mod.rs` |
  | Custom Commands, Agent skills | Rules, Agent skills |

- The File Map has about 45 lines or fewer. It has one line for each
  directory, and one line for each file whose name does not tell what it holds.
- `docs/agents/` follows: `testing.md` and `agent-brief.md` cite the module
  headers in place of §Formulas, and the Code rules in place of §Autodiff
  device discipline. `code-review.md` cites the Code rules in place of
  §Conventions. `domain.md` names the new section of the autodiff rules.

### Tickets 07 to 09: the prose sweep and `missing_docs`

- Load `asd-ste100`. Before you change a string, search the tests for a match
  of a part of it, and keep each matched part.
- The scope of each ticket:
  - the doc comments and comments of each `.rs` file of its area
  - the panic, log and error strings of its area
  - a doc on each public item of its area
- The areas:
  - Ticket 07: `song/`, `sampling/`, `loss/`, `cli/`, `train_harness/`, the
    crate root, `main.rs` and `_main/` (about 8.9k lines).
  - Ticket 08: `auto_regressive/model/`, `auto_regressive/train/` and
    `auto_regressive/mod.rs` (about 7.4k lines).
  - Ticket 09: `auto_regressive/generation/`, `utils/` and `integration/`
    (about 9.7k lines). Also the comments of `Cargo.toml`, `run.sh`,
    `.cargo/config.toml` and `cubecl.toml`, the headers of `scripts/*.py`, and
    `scripts/README.md`.
- Each ticket reads its area in batches of about 2k to 3k lines, one agent at
  a time, with the batches stated first.
- Delete changelog prose, VQ-VAE and AE prose, dead commented-out code, and
  comments that ask a question.
- Ticket 09 adds `#![warn(missing_docs)]` to the lib, when each public item
  has a doc (114 had none at the time of this spec). `scripts/check.sh` then
  stays free of warnings.
- No change of logic.

### Ticket 10: the `README.md`

- Load `asd-ste100`. The README is STE-flavored, about 100 lines or fewer.
- The sections, in order:
  1. what it is, in about 3 lines
  2. how it works, in one paragraph that links the ADRs
  3. build and run: the CUDA build, training through `run.sh` and its
     restart loop, inference
  4. the corpus and its flag
  5. inspect a run: a link to `scripts/README.md`
  6. a map of the docs
- No measured results.

### The ticket of burn-stack's sanity guards

- In `.scratch/sanity-from-burn-stack/issues/01-…`, with `Status: needs-triage`.
- `utils/sanity` is the same as `burn_stack::modules::sanity`. The ticket
  states the facts and the open question: replace the copy with the burn-stack
  module, or keep it, and why.

## Testing Decisions

- These tickets change docs and names. Only ticket 01 changes behavior: the
  corpus flag, the sample song as a file name, the dump under
  `--artifacts-path`, and `run.sh`.
- The seams of `docs/agents/testing.md` stay. Ticket 01 tests its CLI change in
  `src/cli/tests.rs`: the flag parses, and a missing flag gives the clear
  error. It ports the `get_sub_dir` tests of `src/utils/tests.rs` to a parent
  directory that the test gives.
- `run.sh` starts training, so an agent only checks it with `bash -n`. The
  user runs it.
- Tickets 02 to 05 delete no test. A test whose name uses an avoided word
  changes its name, and `docs/agents/testing.md` follows.
- From ticket 01, each commit passes `scripts/check.sh`: run it before each
  commit. Its prose ratchet covers each changed `.rs` and `.md` file,
  `.scratch/` included.
- No run gate. No ticket claims a change of training quality.

## Out of Scope

- The auto-memory. A later session prunes it, file by file, with the approval
  of the user. The rule "ask before you write to the auto-memory" starts now.
- A CI workflow.
- The dtype configure that burn-stack's examples also hold, and the ticket
  `.scratch/dev-f16-configure-once/` (except its rename update).
- Turning the open items of `BACKLOG.md` into tickets.
- Any change in `../burn-mamba` or `../burn-stack`.
- A change of logic, other than the host paths and `run.sh` of ticket 01.
- A training run.

## Further Notes

- A later session deprecates and deletes `BACKLOG.md`. Until then, it stays
  the priority list and the evidence log, and this spec adapts it to the
  glossary.
- The old run directories already do not load since phase B. Tickets 01 to 05
  change persisted config fields again, so the next run needs a fresh
  `name--NNN` directory, as it did before this spec.
- `domain.md` of `docs/agents/` changed in the grilling commit, together with
  the glossary that it points to.
- The template of this spec is `../burn-mamba-example/.scratch/docs-overhaul/`
  and its commit `d0be3dd`.
