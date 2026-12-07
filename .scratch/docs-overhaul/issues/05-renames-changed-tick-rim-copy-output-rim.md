# 05: Renames: changed tick, rim copy, output rim

Status: resolved
Blocked by: 04
Spec: `.scratch/docs-overhaul/spec.md`

**What to build:** A lane tick whose content changed is a "changed tick", not a
transition. The parameter-free hold prediction is the "rim copy". The output
map of the network is the "output rim", and a reported number is a "metric",
so "readout" keeps only its burn-mamba sense. The spec gives the rule, the
table and the frozen names (Implementation Decisions, "Tickets 02 to 05").

## Context

This ticket is the last of four rename tickets (02 to 05). Ticket 06 then
rewrites `CLAUDE.md`, so here only its names change.

## Acceptance criteria

- [ ] Each rename of the table of ticket 05 in the spec is done.
- [ ] No name, message or comment uses "transition" for a changed tick. The
      same holds for "copy" alone or "structural copy" for the rim copy, and
      for "readout" for the output map or a metric. Names include identifiers,
      config fields, params, file names and test names.
- [ ] The frozen names of the spec do not change.
- [ ] Each doc that names a renamed item follows in the same commit, as the
      spec lists. In `CLAUDE.md`, only the names change. Resolved tickets do
      not change.
- [ ] `BACKLOG.md` uses these terms in all of its sections. Its §History has
      one decoder line for each renamed config field or record param.
- [ ] No test is deleted. A renamed test keeps its assertions, and
      `docs/agents/testing.md` follows.
- [ ] If this ticket renames a persisted config field or a param of the model
      record, `Cargo.toml` bumps the minor version in the first such commit.
      Else the version does not change.
- [ ] `scripts/check.sh` passes before each commit.

## Names that stay

| Name | What it is |
|---|---|
| the symbol transitions of `utils/finger_bands` | a bigram count, not a changed tick |
| "copy" for a plain copy of a tensor (for example the `_m` copies), a file copy, `Copy`, `copy_from_slice` | general senses, not the rim copy |
| the plant readout of the block | burn-mamba's readout |
| the TensorBoard tags | frozen |

## Run directory

`transition_loss_weight` is a persisted config field. If a config field or a
record param changes, an old run directory does not load. The next run needs a
fresh `name--NNN` directory.

## References

- `GLOSSARY.md`: Changed tick, Rim copy, Output rim, Rim. The burn-mamba
  glossary: Transition, Readout.
- The rim copy and `logit_view` (`src/auto_regressive/model/`), the loss
  weights (`src/song/io/`, `model/regression.rs`), and the trainer's weights
  (`src/auto_regressive/train/`).
- Seams: "Output heads and metrics" and "Forward/step/prime parity" of
  `docs/agents/testing.md`.

## Comments

**2026-12-07, implementation.** One commit.

- **The persisted renames.** The version goes from 0.6.0 to 0.7.0, and an old
  run directory does not load. `BACKLOG.md` §History has a decoder line for
  each.
  - `IoConfig::transition_loss_weight` is `changed_tick_loss_weight`.
  - `IoArConfig::prev_copy` is `rim_copy`.
  - `IoArConfig::copy_scale_init` is `rim_copy_scale_init`.
  - `IoArConfig::copy_combiner` is `rim_copy_combiner`.
  - The record param `copy_scale` is `rim_copy_scale`.
- **The changed tick in code.** The local `transition_weight` of the loss is
  `changed_tick_weight`. "Transition-masked" says "changed-tick", and "the
  transition weight" says "the changed-tick weight".
- **The rim copy in code.** `g_copy` and `copy_t` of the formulas are
  `g_rim_copy` and `rim_copy_t`, and so are the locals of the forward. "The
  copy", "the structural copy", "the copy path" and "an exact hold predictor"
  say "the rim copy" or "predicts each hold exactly". The record field
  `combiner` keeps its name: no avoided word is in it, and a rename would change
  the record again.
- **The output rim in code.** `IoAr::finger_readout` and `IoAr::lane_readout`
  are `finger_output_map` and `lane_output_map`. The argument `readout` of
  `expand_fingers` is `output_map`. The output side of a tie (`TiedOut`) is "the
  output map". A "readout column" is an "output column". The bias that absorbs
  the flat veto at init is "the output rim's own bias".
- **"Readout" for a metric or a render.** A reported number says "metric": the
  in-mask metric, the silence metric, the accuracy metrics, the per-window
  metrics of the curriculum, and the metrics of `frame_analysis`. A render or a
  pair of renders is not a number, so it says what it is:
  - "the honest render" and "the render with no drift"
  - "the stuck-note comparison" and "measures the calibration"
- **Other senses of a word of this group.** Each now says what it means:
  - "instrument transition" is "instrument change", also in
    `scripts/instrument_changes.py`.
  - "every trained transition is one tick wide" is "every trained prediction".
  - "one readout shared across the lanes" (the rim gates from the query) is "one
    projection".
  - "whose readout predicts the first tick" (the start latents) is "the output
    at the last one predicts".
  - "Note-gate logits by transition" (`BACKLOG.md`) is "by finger state
    (previous → current)", because its rows include holds.
- **The renamed tests.** Each keeps its assertions. `docs/agents/testing.md`
  names none of them, but its run gates say "the changed-tick series".
  - `structural_copy_decodes_back_to_its_own_input_tick` is
    `the_rim_copy_decodes_back_to_its_own_input_tick`.
  - `a_hold_only_window_is_already_correct_under_the_copy_path` is
    `a_hold_only_window_is_already_correct_under_the_rim_copy`.
  - `the_tied_finger_readout_is_exactly_the_embedding_transposed` is
    `the_tied_finger_output_map_is_exactly_the_embedding_transposed`.
  - `the_tied_readout_trains_the_embedding_it_reuses` is
    `the_tied_output_map_trains_the_embedding_it_reuses`.
  - `the_rim_gate_from_query_is_one_readout_shared_across_the_lanes` is
    `the_rim_gate_from_query_is_one_projection_shared_across_the_lanes`.
- **Names that stay.**
  - The symbol transitions of `utils/finger_bands`, and its "transition-rarity"
    in `CLAUDE.md` and `main.rs`.
  - The transition decomposition of `utils/frame_analysis`, with its test
    `transition_decomposition_distinguishes_rotation_and_inversion_relations`.
    An old → new frame relation is a bigram count, as in `finger_bands`, not a
    changed tick. The spec names only `finger_bands`, so this is a call of the
    rule.
  - The TensorBoard series `copy` of `rim_gate/mean`. A comment in the trainer
    marks it as frozen.
  - "copy" in general senses:
    - the `_m` copies and the logged copy of a loss term
    - the file copy of `cli` and the frozen binary of `run.sh`
    - the stored io that the legality projection copies
    - the test `a_fully_shared_model_trains_through_its_single_copy_of_each_weight`
- **Scripts.** `scripts/bpk_read.py` and `scripts/README.md` name
  `rim_copy_scale`. The printed labels of `scripts/lane_diag.py` say "the rim
  copy" and "metric". These labels are output text, not artifact names.
- **A drive-by.** The doc of `IoArConfig::rim_copy` says "lane ticks" in place of
  "channel-ticks", a word of ticket 03. Other words of the earlier groups stay
  in the sentences that this ticket did not change. Examples are
  "channel-ticks" in `CLAUDE.md`, `train/mod.rs` and the experiment config, and
  "lane slots" in about ten places. Tickets 06 to 09 read that prose.
- **No new test.** The change renames items and changes no behavior, so no test
  could fail first. 285 tests before, 285 after.
- **The review.** A standards agent and a spec agent reviewed the diff. This
  commit fixes their findings:
  - "the stuck-note metric" named a pair of renders. It is "the stuck-note
    comparison".
  - `ChainInputs::named` is a tensor, so it is "the output of one plain map",
    not "a plain output map".
  - "the state read keeps its own scale" is "the tied `early_out_proj` keeps its
    own scale".
  - "their rim copy scales `β` want to differ" read as a verb. It is "the two
    want different rim copy scales `β`".
  - a reflow that left an orphan line, the order of the "Readout" decoder line,
    and a semicolon in a print string of `scripts/lane_diag.py`.
