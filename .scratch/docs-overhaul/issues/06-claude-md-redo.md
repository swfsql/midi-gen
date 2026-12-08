# 06: A short `CLAUDE.md`, in the shape of the sibling files

Status: resolved
Blocked by: 05
Spec: `.scratch/docs-overhaul/spec.md`

**What to build:** `CLAUDE.md` has the sibling shape and about 250 lines or
fewer. It holds the commands, the rules, where to look, the agent skills, the
notation and the File Map. Each part of the architecture text is in its
destination: a module header, the glossary, an ADR or `BACKLOG.md`. The math
of the model and of the loss is in the module headers, and the docs of
`docs/agents/` cite it there. The spec gives the sections, the rule lists and
the destination table (Implementation Decisions, "Ticket 06").

## Context

Tickets 02 to 05 renamed the terms in `CLAUDE.md`, so this ticket writes the
new names only once. Tickets 07 to 09 then sweep the prose of the code,
including the module headers that this ticket fills.

## Acceptance criteria

- [x] Before you write, load `mattpocock-skills:writing-for-agents` and
      `asd-ste100`. Read the three glossaries and `docs/adr/`.
- [x] `CLAUDE.md` has the seven sections of the spec, in order, and about 250
      lines or fewer.
- [x] The Code, Docs, Runs and metrics, and Custom Commands rules hold each
      rule that the spec lists.
- [x] Notation names `_m` and the six shape letters in use.
- [x] Where to look names each source of the spec.
- [x] The File Map has about 45 lines or fewer. It has one line for each
      directory, and one line for each file whose name does not tell what it
      holds.
- [x] Each section of the destination table of the spec is moved. A paragraph
      is deleted only after its content is found in a module header, the
      glossary or an ADR. Else it moves to the module header.
- [x] The formulas are in the module headers that the spec names, with the
      same math. A formula that no module header can hold is under
      `## Comments`, with its reason.
- [x] The measured narrative is in `BACKLOG.md` §Measured evidence, where it is
      not already there.
- [x] `GLOSSARY.md` and the ADRs do not change. A new term or a new decision is
      a note under `## Comments`.
- [x] `docs/agents/testing.md` and `docs/agents/agent-brief.md` cite the module
      headers in place of §Formulas, and the Code rules in place of §Autodiff
      device discipline. `docs/agents/code-review.md` cites the Code rules in
      place of §Conventions. `docs/agents/domain.md` names the new place of the
      autodiff rules.
- [x] No doc of the repo cites a section of `CLAUDE.md` that is gone.
- [x] No logic changes.
- [x] `scripts/check.sh` passes before each commit.

## References

- `../burn-mamba-example/CLAUDE.md`: the target shape for a consumer repo.
  `../burn-mamba/CLAUDE.md` and `../burn-stack/CLAUDE.md`: the sibling rules.
- `../burn-mamba-example/.scratch/docs-overhaul/issues/03-claude-md-redo.md`:
  the same work in the template, with its comments.
- The tests that take their expected values from the formulas: the "Output heads
  and metrics" seam of `docs/agents/testing.md`.

## Comments

- **The reading.** This ticket loaded `mattpocock-skills:writing-for-agents`
  and `asd-ste100`. It read the three glossaries, the 12 ADRs, the three
  sibling `CLAUDE.md` files and ticket 03 of burn-mamba-example.
- **The size.** `CLAUDE.md` has 279 lines, and its File Map has 34. That is
  above "about 250". The rules that the spec lists take most of the file. Code
  has 33 lines, Runs and metrics 21, Custom Commands 57, and Agent skills 30. The sibling files have 258 (burn-stack) and 294
  (burn-mamba) lines.
- **Where each section went.**
  - What This Project Is: the summary. The corpus counts (415 songs, 4902
    channels) are in `BACKLOG.md` (the instrument-change census).
  - Cargo Commands: Build & Test Commands. The parse cost moved to a "Host
    costs" entry of `BACKLOG.md` §Measured evidence. The header of
    `utils/device` already gives the backend selection. Two lines are gone. The `release` profile line was false:
    `Cargo.toml` holds its two lines as comments. The clang and lld line is a
    lookup in `.cargo/config.toml`.
  - Entry Point & Configs: Build & Test (`--stage`, `--lane-diag`, the run
    directory), a new header of `main.rs`, and a Code rule. The header of the
    experiment config gained the first launch, the relaunch and the
    `Mamba3Config` fields.
  - The block is stateful, the design hypothesis: the Runs and metrics rules.
    ADR-0001, ADR-0002 and ADR-0012 hold the rest. The sentence on the VQ-VAE
    command `z` is history, and `BACKLOG.md` §History covers it.
  - The pipeline diagram: the header of `auto_regressive/mod.rs`.
  - The model, the ties, the loss, the grid, the bootstrap, generation: the
    headers of `model/mod.rs`, `model/regression.rs`, `train/aligned` and a new
    header of `generation/mod.rs`. The header of `model/mod.rs` gained the
    layer stack, the three calls and the cursors. The header of `train/aligned`
    gained the third part of the overlay and the batch of one song. The ADRs
    0002 to 0005 and 0009 hold the reasons.
  - Formulas: the header of `model/mod.rs` has the forward block (with the
    start-latent splice, `f_io`, `coords` and `scatter`) and the chains (`Δoct`,
    `Δmem`, `Δnamed`). It also has the table of the ties, the map of
    `logit_view` and the init of the veto.

    The doc of `IoArConfig::silence_veto`, the doc of `VETO_INIT_BIAS` and
    ADR-0003 already held the reasons of the veto. The doc of `logit_view`
    gained the reason of the centered `acting` column and the three writers of
    a restrike bit, with their round-trip test.

    The loss, the releases, the weight tilt, the frontier and the in-mask
    metric went to the header of `model/regression.rs`. The io width went to a
    new header of `song/io`. The header of `song/clock` and the doc of
    `ClockCursor` already held the clock.
  - The measured narrative: `BACKLOG.md` §Measured evidence has a new HAR-036
    entry. It holds 88 of 248, 79, −1.22, 134 of 176, ~20 against ~98, and 220
    musical steps on 256 ticks against 131. The "order of magnitude" of sampled
    against argmax false positives went to the Done entry of
    `note_on/false_ons`. The census table has a line for the lanes with no
    sounding channel: 6640 − 4902 = 1738, or 26.2%. The width, falling-edge and
    lead-in censuses were already there.
  - Mamba-3 usage, the MLP, MGR, the cursors: the header of `model/mod.rs`.
    The docs of `scan_options`, `mlp_dim` and `residuals` already held the
    details.
  - Data representation: a new header of `song/note_sequence`, the new header
    of `song/io`, and the header of `song/corpus` (the three lane orders and
    their users). The glossary, ADR-0006, ADR-0012, the docs of `IoConfig` and
    the doc of `expand_lane` held the rest. `BACKLOG.md` §History already had
    the old drum-pin bug.
  - Training pipeline, windows, curriculum, TensorBoard planes: the headers of
    `train/mod.rs` (the trainer, the records, the harness, the curriculum,
    ADR-0007) and `train/trainer.rs` (the stride, the cursors, the planes,
    `schedule/acc`, `note_on/false_ons`). The ~60 skips of the old stride and
    the two old bugs of the restrike expiry are decoder lines of §History.
  - Diagnostics, timing, batched decodes: the header of `generation/render.rs`
    already held the renders. The new header of `generation/mod.rs` holds the
    timing, the chunked span and the batched decodes.
  - Conventions: Notation, the Code rules, and a new header of `lib.rs`
    (`Error`, `Precision`, the finite-guard flags).
  - Autodiff device discipline: a short list in the Code rules, with the link
    to the burn doc. The comments at the sites already held each rule: the
    window constants, `cache_detach`, `model.valid()` at the checkpoint and
    `StepMetrics::read`.
  - Tests: a Code rule, `docs/agents/testing.md`, and the header of
    `src/integration/mod.rs` (the builders, the test hints, and the rule that
    keeps each effect at the parse boundary).
  - Custom Commands, Agent skills: Rules, Agent skills.
- **Doc against code.** The moved text follows the code where they differed:
  - The loss formula of `CLAUDE.md` had no scheduler term. `regression_loss`
    adds `acting_w·acting + change_w·change`. The header has both NLL lines.
  - The header of `train/aligned` named two overlay columns as "the sole
    exception". `LaneTickOverlay` also ends the restrike pulse of a waiting
    lane. The header names the three parts.
  - The header of `train/aligned` gave window sizes for the old io width of
    1163. At 757 they are ~12.1k floats for each tick, ~560 MB and ~9 MB, the
    numbers of `CLAUDE.md`.
  - The header of `model/mod.rs` said "Watch `acc_changed_*`", an old tag. It
    says `joint/changed`.
  - `CLAUDE.md` gave the rim blocks as "~2.9M of the rim's 3.53M", and the doc
    of `lane_address_rank` gives 3.17M. This ticket did not count the params,
    so the doc keeps its number.
  - The doc of `IoConfig` said that the io "shrinks from 1163 to 747". It is
    757, and the new header of the same file gives 757. The clause is gone.
  - `CLAUDE.md` said that generation uses `assign_sticky_fingers` as its causal
    fallback. Generation keeps the finger slots of its own decode
    (`reconcile_finger_slots`), and only `FingerLayout::Sticky` and
    `utils/finger_bands` call `assign_sticky_fingers`. The header of
    `song/note_sequence` says so. **ADR-0012 states the old claim** ("Generation
    uses it as the fallback for its streaming encode"). This ticket does not
    change an ADR, so a later change of ADR-0012 must fix that line.
- **Citations of gone sections**, all changed: `model/mod.rs` (2),
  `model/regression.rs`, `train/trainer.rs`, `generation/lane_diag.rs`, the
  headers of `song/corpus` and `utils/sanity.rs`, `loss/tests.rs`,
  `utils/device/tests.rs`, `song/note_sequence/tests.rs`, `BACKLOG.md` (3, and
  its preamble), and `docs/agents/` (`testing.md` 3, `agent-brief.md` 3,
  `code-review.md` 1, `domain.md` 2). The spec and the resolved tickets of
  `bump-burn-mamba-main` still cite old sections. They are records of finished
  work, which stay as they are.
- **No new term and no new decision.** The rename rule of the Docs rules adds
  the frozen TensorBoard tags, CLI flags and artifact file names (user story
  23 of the spec). Where to look names `README.md`, as the spec says. Ticket
  10 writes it.
- **A trap for the next tickets.** The access hook reads `//!` in a Bash
  command as a path, and refuses the command. Write such text with the Write
  tool.
- **No logic change, so no test and no TDD.** 285 tests before and after.
- **The prose ratchet.** `CLAUDE.md` goes from 238 hard violations to 0. Each
  other changed file is at or below its count at `HEAD`.
- **The review.** A standards agent and then a spec agent reviewed the diff.
  This change fixes their findings:
  - "one change in each tick" was false: a musical step with no change takes
    one tick with no acting lane. It is "at most one change".
  - The wrong fallback of `assign_sticky_fingers` (above), and
    "[`notes_sequence`] parses a `.mid`": it takes a parsed `Smf`.
  - Changelog prose beside the new text is gone. In the `train/aligned` header,
    it was "the now-global stack bit" and a lead-in that stopped being a special
    construction. Also "Unlike the two-stage era" (`train/mod.rs`) and the
    1163 → 747 clause of `IoConfig`.
  - Glossary words: `{sustain: …}` is `{sounding hold: …, silent hold: …}`, the
    rim gates and the veto count "column groups" and "columns", not "slots",
    and the change NLL names the "change slot". "The streaming state" is "the
    cache of the stack".
  - In the `generation/mod.rs` header, "row" kept only its burn-stack sense. A
    whole decode is a "decode".
  - The links `[`modules::sanity`]` of `DENY_NAN` and `DENY_INF` pointed to no
    item. They sit on the `check-*` variants, which the check does not
    document. They are `[`utils::sanity`]`, and a `cargo doc` with
    `check-inf,check-nan` gives no warning.
  - Duplicated meaning, each now in one place:
    - the reason of `schedule/acc`: a Runs and metrics rule, not the trainer
      header
    - the restrike expiry: `LaneTickOverlay::waiting`, which the `train/aligned`
      header cites
    - the `Mamba3Config` rule: the experiment config, not the model header
    - the reason of the hold: ADR-0009, which the generation header cites
    - the expected values: `docs/agents/testing.md`, which the integration
      header cites
  - The parse cost is a measurement, so it moved to `BACKLOG.md`.
  - `BACKLOG.md` pointed to the model header for the reason of the veto. It
    points to `IoArConfig::silence_veto` and ADR-0003.
  - The `logit_view` map and the veto init were only in item docs. The model
    header has them, as the spec says.
- **The review findings that stay**, with the reason:
  - The size (279 lines, above).
  - The File Map line `_main/config/` covers its two subdirectories, and the
    line `docs/` covers `adr/` and `agents/`, as in the sibling File Maps.
  - The `generation/mod.rs` header gives the steps of the legality projection,
    which ADR-0009 also gives. The header holds the mechanism, and the ADR
    holds the decision. The destination table names both.
  - `.scratch/bump-burn-mamba-main/spec.md` cites "`CLAUDE.md` §Formulas". Its
    five tickets are resolved, so it is a record of finished work, although
    its `Status:` line says `ready-for-agent`.
  - The doc of `IoArConfig::silence_veto` opens with changelog prose ("This
    replaces a multiplicative silence gate"). Ticket 08 sweeps `model/`.
  - The `lib.rs` header is new. The crate-root facts of the Conventions
    section had no header to go to.
  - The census row 1738 (26.2%) is arithmetic on two counts of the census.
