# 04: Renames: note gate, rim gate, frontier threshold, output head

Status: resolved
Blocked by: 03
Spec: `.scratch/docs-overhaul/spec.md`

**What to build:** "Gate" alone keeps only its burn-mamba sense. The output
head that tells whether a finger sounds is the "note gate". The two weights
that mix the temporal path and the rim copy are the "rim gates". The value at
which the curriculum grows the window cap is the "frontier threshold". "Head"
alone keeps only its burn-mamba sense, and ours is the "output head". The spec
gives the rule, the table and the frozen names (Implementation Decisions,
"Tickets 02 to 05").

## Context

This ticket is the third of four rename tickets (02 to 05). Ticket 06
rewrites `CLAUDE.md`, so here only its names change.

## Acceptance criteria

- [ ] Each rename of the table of ticket 04 in the spec is done.
- [ ] No name, message or comment uses "gate" alone or "head" alone in our
      senses. Names include identifiers, config fields, params, file names and
      test names.
- [ ] The frozen names of the spec do not change. The TensorBoard tags
      `note_on/gate` and `rim_gate/mean` stay.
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
| the SiLU output gate of a Mamba-3 block, and its config | burn-mamba's gate |
| `MultiGate`, the multi-gate residuals, the β gate | burn-stack's residual scheme |
| `GatedMlp` | burn-stack's feed-forward |
| `nheads` and each plant head of the block config | burn-mamba's head |
| the TensorBoard tags | frozen |

## Run directory

`frontier_gate` and `gate_from_query` are persisted config fields, and
`path_gate_proj` names a param of the model record. If they change, an old run
directory does not load. The next run needs a fresh `name--NNN` directory.

## References

- `GLOSSARY.md`: Note gate, Rim gate, Frontier threshold, Output head. The
  burn-mamba glossary: Gate, Head.
- The model and its rim gates (`src/auto_regressive/model/`), the loss units
  (`src/loss/`, `model/regression.rs`), the sampler (`src/sampling/`), and the
  curriculum (`src/auto_regressive/train/`).
- Seams: "Output heads and metrics", "Forward/step/prime parity" and "Decode and
  generation" of `docs/agents/testing.md`.

## Comments

**2026-12-07, implementation.** One commit.

- **The persisted renames.** The version goes from 0.5.0 to 0.6.0, and an old
  run directory does not load. `BACKLOG.md` §History has a decoder line for
  each.
  - `TrainingConfig::frontier_gate` is `frontier_threshold`.
  - `IoConfig::gate_weight_covers_releases` is
    `note_gate_weight_covers_releases`.
  - `IoArConfig::gate_from_query` is `rim_gate_from_query`.
  - The record param `path_gate_proj` is `rim_gate_proj`.
- **The note gate in code.** `loss::gate_key` is `loss::note_gate_key`.
  `GateSilence` is `NoteGateSilence`. `gate_silence`, `gate_recall` and
  `gate_specificity` are `note_gate_*`, and so are the fields of `NoteOnHead`
  and `StepMetrics` and the locals of the loss and the sampler.
- **The rim gates in code.** `GATE_OPEN_BIAS` is `RIM_GATE_OPEN_BIAS`,
  `IoArConfig::gate_slots` is `rim_gate_slots`, `ChainInputs::temporal_gate` is
  `temporal_rim_gate`, and `RegressionOutputIo::path_gate_means` is
  `rim_gate_means`. Prose says "scaled by the rim gate `g_tmp`" in place of
  "gated by `g_tmp`", and "no rim gate scales it" in place of "ungated".
- **The frontier threshold.** The field of `CurriculumStep` is `threshold`.
  "The curriculum gates on X" says "the curriculum reads X" or "the curriculum
  grows the window cap on X".
- **The output heads.** Bare "head", "the heads", "per-head" and "head stack"
  say "output head". Two type names change too:
  - `ScheduleHead` and `schedule_head` are `SchedulerHead` and
    `scheduler_head`, because the glossary avoids "schedule head".
  - `TickHeads` and `decode_tick_heads` are `TickOutputHeads` and
    `decode_tick_output_heads`.
- **The rule for a qualified head.** A name that says which output head it is
  stays. Examples:
  - the note-on head and the restrike head
  - the key, pitch-class, octave, member, instrument and content heads
  - `NoteOnHead`, `BitHead` and `InstrumentHead`
  - the "flat head" of the test
    `the_drum_lane_trains_its_flat_head_instead_of_the_pitch_class_chain`
  - the chained head of the glossary

  Two qualified names change, because their words have a second sense in music:
  - "the drum head" is "the drum-key output head"
  - "the note heads" are "the note output heads"
- **A third sense of "head".** In `embed_fingers` and `expand_fingers`, the
  locals `head` and `head_w` were the front of a list, so they are
  `finger_blocks` and `finger_blocks_w`. "The io is rebuilt as head ++ forced ++
  TAIL" says "prefix".
- **"Gate" in a sense of no glossary.** The ticket keeps bare "gate" for the
  burn-mamba sense only. So these words now say what they mean:
  - "gated on the first window" (`train_harness`)
  - "gated by the compile-time flags" (`utils/sanity`)
  - "count-gated" (the trainer)
  - "gate" for a diagnostic check (`finger_bands`, `frame_analysis`)
  - the verb "gate on a training run" (`docs/agents/testing.md`)

  The noun "run gate" of `testing.md` stays: it is a qualified term of the
  tickets.
- **The removed silence gate.** Prose that described it as "a multiplicative
  gate" says "a multiplicative silence gate", as ADR-0003 and `BACKLOG.md` do.
- **The renamed tests.** Each keeps its assertions. `docs/agents/testing.md`
  names none of them, but its seam "Heads and metrics" is "Output heads and
  metrics", and the open tickets 05, 06 and 08 follow.
  - `note_gate_recall_is_mean_sigmoid_over_active_fingers`,
    `note_gate_specificity_is_mean_one_minus_sigmoid_over_rest_fingers`,
    `all_correct_per_tick_matches_the_greedy_note_gate_key_decode`,
    `note_gate_key_loss_is_note_gate_bce_plus_masked_key_nll`,
    `note_gate_key_loss_tick_weight_is_a_weighted_mean_over_ticks`,
    `note_gate_key_loss_tick_weight_shifts_the_note_gate_share`,
    `note_gate_silence_counts_the_sampled_on_mass_over_a_rows_population` and
    `note_gate_silence_drops_tail_fill_ticks_from_both_populations`
  - `collapse_greedy_note_gates_keys_and_restrike`,
    `a_named_resting_finger_strikes_even_when_its_note_gate_says_rest` and
    `a_named_finger_whose_note_gate_is_shut_releases`
  - `the_rim_gate_from_query_is_one_readout_shared_across_the_lanes` and
    `the_generation_tables_are_total_even_for_a_bias_only_chained_head`
  - `the_frontier_mask_moves_ticks_from_the_frontier_to_the_lead_in_series` and
    `a_named_finger_strikes_even_when_its_own_note_gate_would_have_rested`
- **Names that stay.** The TensorBoard tags `note_on/gate` and `rim_gate/mean`,
  and the `gate` series of `curriculum/frontier`, which a comment in the
  trainer marks as frozen. The heads of the Mamba-3 block in the experiment
  config, `GatedMlp`, and the gates of the Multi-Gate Residuals. The removed
  silence gate keeps its name in `BACKLOG.md`, because `silence_gate` was its
  config field. The title of ADR-0003 is a heading, so it stays.
- **Scripts.** `scripts/bpk_read.py` names `rim_gate_proj.bias`.
  `scripts/lane_diag.py` has `note_gate_cols`, and its printed labels say
  "note-gate logit", in a wider label column. These labels are output text, not
  artifact names.
- **Two locals that named the wrong thing.** The local `gate` of
  `a_named_finger_strikes_even_when_its_own_note_gate_would_have_rested`, and
  the local `gate` of `embed_fingers`, read column 0 of an io, which is the rest
  sentinel. Both are `rest_sentinel` now. The `note_gate` locals of
  `expand_fingers` and `logit_view` hold logits.
- **No new test.** The change renames items and changes no behavior, so no
  test could fail first. 285 tests before, 285 after.
- **Left for a later ticket.**
  - The experiment config calls `GatedMlp` burn-mamba's. It is burn-stack's.
    Ticket 07 reads that prose.
  - The `sil_proj.bias` example of `scripts/bpk_read.py` and the "silence gate"
    in the memoryless terms of `scripts/lane_diag.py` name the removed silence
    gate. Ticket 09 reads the script headers.
- **The review.** A standards agent and a spec agent reviewed the diff. This
  commit fixes their findings:
  - a replace-all cut "aggregate" in the test name
    `the_two_silence_populations_partition_the_aggregate_specificity`. The
    name is back to its HEAD form.
  - `StepMetrics::rim_gates` is `rim_gate_means`, as at the other sites.
  - the `rest_sentinel` local of `embed_fingers`, and the wording of the
    removed silence gate
  - unclear sentences: "no output head changes" and "a window reads"
  - "a faithful frontier": the frontier is a defined product, so it says
    "metric"
  - "the one output head" for the scheduler, which is two output heads
  - leftovers: "gate-offset sweep" and `decode_tick_heads` in `BACKLOG.md`, and
    the seam name in the open ticket 06
  - the scope of the script edits: this commit reverts the two stale-content
    changes.
