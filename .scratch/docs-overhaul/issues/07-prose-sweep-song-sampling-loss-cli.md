# 07: Prose sweep: song, sampling, loss, cli, the run harness and the crate root

Status: resolved
Blocked by: 06
Spec: `.scratch/docs-overhaul/spec.md`

**What to build:** The area is `song/`, `sampling/`, `loss/`, `cli/`,
`train_harness/`, the crate root, `main.rs` and `_main/`. In it, each module
header and comment describes the code as it is now, in STE and in the glossary
terms. Each public
item of these modules has a doc. The logic does not change. The spec gives the
scope (Implementation Decisions, "Tickets 07 to 09").

## Context

This ticket is the first of three sweep tickets (07 to 09), one for each area
of the code. Ticket 06 filled the module headers with the text that left
`CLAUDE.md`. Ticket 09 adds `#![warn(missing_docs)]` when each area has its
docs.

## Acceptance criteria

- [x] Load `asd-ste100`. Comments and docs are STE-flavored. Panic, log and
      error strings are Strict.
- [x] Read the area (about 8.9k lines) in batches of about 2k to 3k lines, one
      agent at a time. State the batches first.
- [x] No comment or doc of the area has changelog prose.
      `ste-lint.py --enable history` finds none.
- [x] No comment of the area uses a word of an `_Avoid_` line in our own words.
- [x] No dead commented-out code, no VQ-VAE or AE prose, and no comment that
      asks a question.
- [x] Each public item of the area has a doc.
- [x] Each changed string that a test matches keeps the matched part.
- [x] No logic changes.
- [x] The count of hard violations of the area, before and after, is under
      `## Comments`.
- [x] `scripts/check.sh` passes before each commit.

## References

- `GLOSSARY.md`, the sibling glossaries, and the module headers that ticket 06
  wrote.
- `../burn-mamba-example/.scratch/docs-overhaul/issues/04-prose-sweep-and-missing-docs.md`:
  the same work in the template.

## Comments

- **The batches.** Four writer agents ran one at a time, with one brief:
  1. `song/note_sequence` and `song/mod.rs` (2.5k lines), commit `c07cb10`.
  2. `song/clock`, `song/corpus`, `song/instruments`, `song/io` and
     `train_harness/` (2.1k lines), commit `9ee4709`.
  3. `sampling/` and `cli/` (2.5k lines), commit `27d4253`.
  4. `loss/`, `lib.rs`, `main.rs` and `_main/` (2.2k lines), in the last
     commit, with the fixes of the review.

  The review also ran one agent at a time: one Spec agent for the whole area,
  and one Standards agent for each batch.
- **The hard STE violations of the area** (`ste-lint.py --enable history`):

  | Part                      | Before (`714538a`) | After |
  | ------------------------- | ------------------ | ----- |
  | Docs and comments         | 432                | 0     |
  | Panic and assert messages | 2                  | 0     |

  The four batches had 112, 120, 78 and 122 violations in the docs and
  comments. The linter does not read log and error strings. Each log string
  of the area is a Strict sentence, by eye.
- **The missing docs.** The area had 44 public items with no doc in the lib
  (`cargo rustc --lib -- -W missing-docs`), and 6 in the binary (`_main/` and
  `main.rs`). Each has a doc. The one item left, `pub mod utils;`, belongs to
  ticket 09. The count of the whole lib went from 104 to 60.
- **No logic change.** A token compare of the 23 files, with the comments
  removed, shows only changes of string literals. No test matches a changed
  part. No CLI flag, TensorBoard tag, artifact file name or persisted config
  field changed. The `HELP` text changed as Strict text, with the same flags.
- **The commented-out calls of `sanity()`** stay. The header of `main.rs` and
  the doc of `sanity` describe them as diagnostics that the user enables.
  Each call matches a `pub` function. Thus they are documented toggles, not
  dead code. A selector flag would replace them, but that changes the CLI.
- **Open questions for the user.** In each case the docs describe the code,
  and the code can be the bug:
  1. `resolve_random_seed` never clears `randomize_seed`, and the experiment
     config sets it to `true`. So each restart of `run.sh` draws a new seed
     for the device and the data RNG. The old doc said that the resolve
     clears the flag, so that a resume reproduces the run.
  2. `FingerLayout` and `IoConfig::finger_layout` default to `Sticky`.
     ADR-0012 and the experiment config use `MovingHand`. The Code rules say
     that the default of a new field is the new behavior.
  3. The experiment config sets `note_gate_weight_covers_releases` and
     `active_weight_covers_releases` to `true`. At `note_gate_pos_weight` 1
     and `active_channel_loss_weight` 1, they have no effect.
  4. Generation passes `None` to `collapse_named_instrument_host` for a lane
     that holds `none` after its turn, as on a first turn. Then the decode
     removes no outcome, so a named instrument change of that lane can decode
     `none`: a no-op.
  5. `all_correct_per_tick` reads a note gate of exactly 0 as "on"
     (`greater_equal_elem`). The greedy decode reads it as rest (`> 0`). The
     test `all_correct_per_tick_matches_the_greedy_note_gate_key_decode`
     expects "on" at 0.
  6. `AppArgs::save_step` writes `TRAINING_STATE_FILE` at each checkpoint, but
     no code reads it. A resume takes the training step from the name of the
     newest checkpoint.
- **Code with no use, for a code ticket.** No code writes `LANE_SCORES_FILE`
  and `LANE_CATALOG_FILE`. No code reads the fields `song_id` and
  `song_hash`. Only tests call `ClockCursor::advance`, `all_channels_null` and
  `cat_clock2`.
- **Names and terms.** The docs of `song/clock` say "empty tick" where the
  identifiers say `null` (`prev_null`, `is_null`, `all_channels_null`). A
  prose ticket does not rename identifiers. "Finger tick" (one finger at one
  tick) is a new term of `loss/`. `GLOSSARY.md` does not have it.
- **ADRs.** ADR-0012 says that generation uses the sticky assignment as the
  fallback of its streaming encode. No code outside `note_sequence` calls
  `assign_sticky_fingers_streaming`: generation uses `reconcile_finger_slots`.
  The title of ADR-0005 says "seedless", and the glossary avoids "seed".
- **Removed run history.** `BACKLOG.md` does not hold two removed notes. The
  first is "ALL-021 at 1.13 GB = 8 dead cohorts" (`cli/tests.rs`). The second
  is "every run up to ALL-039 trained at rotation_range 1.0" (the experiment
  config). The kept measurements lost
  only their run names.
- **For ticket 08.** `model/mod.rs:552` says "~13M" for the MLP (it is about
  10.6M). `model/regression.rs:124` says "1/10–1/40" for the muted lanes (the
  experiment config sets both weights to 1). The assert strings at `model/mod.rs:636` and `:640` have
  14 spaces in a sentence. `regression.rs:275-280` describes a 129-wide
  one-hot.
- The TODO list of `song/io/mod.rs` (velocity, CC, and the map location) stays
  in the code. It can move to `BACKLOG.md`.
