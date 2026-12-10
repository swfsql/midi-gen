# 08: Prose sweep: the model and the training

Status: resolved
Blocked by: 07
Spec: `.scratch/docs-overhaul/spec.md`

**What to build:** In `auto_regressive/model/`, `auto_regressive/train/` and
`auto_regressive/mod.rs`, each module header and comment describes the code as
it is now, in STE and in the glossary terms. Each public item of these modules
has a doc. The math in the module headers stays the same math. The logic does
not change. The spec gives the scope (Implementation Decisions, "Tickets 07 to
09").

## Context

This ticket is the second of three sweep tickets (07 to 09). The headers of
`model/mod.rs` and `model/regression.rs` are the math reference since ticket
06. Tests take their expected values from them.

## Acceptance criteria

- [x] Load `asd-ste100`. Comments and docs are STE-flavored. Panic, log and
      error strings are Strict.
- [x] Read the area (about 7.4k lines) in batches of about 2k to 3k lines, one
      agent at a time. State the batches first.
- [x] No comment or doc of the area has changelog prose.
      `ste-lint.py --enable history` finds none.
- [x] No comment of the area uses a word of an `_Avoid_` line in our own words.
- [x] No dead commented-out code, no VQ-VAE or AE prose, and no comment that
      asks a question.
- [x] Each formula of the module headers keeps its math. Only its prose
      changes.
- [x] Each public item of the area has a doc.
- [x] Each changed string that a test matches keeps the matched part.
- [x] No logic changes.
- [x] The count of hard violations of the area, before and after, is under
      `## Comments`.
- [x] `scripts/check.sh` passes before each commit.

## References

- `GLOSSARY.md`, the sibling glossaries, and the ADRs of the model (0002 to
  0005, 0011).
- The "Output heads and metrics" and "Training windows and the run harness" seams of
  `docs/agents/testing.md`.

## Comments

- **The batches.** Three writer agents run one at a time, with one brief:
  1. `auto_regressive/mod.rs` and `model/mod.rs` (2.4k lines), commit `0e8a331`.
  2. `model/regression.rs` and `model/tests.rs` (2.8k lines), commit `41574d5`.
  3. `train/` (2.5k lines), commit `7132a07`.

  The code review did not run, because the usage quota was near its limit.
  The user resolved the ticket with no review.
- **The hard STE violations** (`ste-lint.py --enable history`), before at `21b0c82`:

  | File                    | Docs and comments | Messages |
  | ----------------------- | ----------------- | -------- |
  | `model/mod.rs`          | 156 → 0           | 6 → 0    |
  | `model/regression.rs`   | 56 → 0            | 0 → 0    |
  | `model/tests.rs`        | 46 → 0            | 1 → 0    |
  | `train/trainer.rs`      | 44 → 0            | 10 → 0   |
  | `train/aligned/mod.rs`  | 22 → 0            | 0 → 0    |
  | `train/mod.rs`          | 17 → 0            | 0 → 0    |
  | `train/aligned/tests.rs`| 12 → 0            | 0 → 0    |
  | `train/tests.rs`        | 4 → 0             | 0 → 0    |
  | `auto_regressive/mod.rs`| 0 → 0             | 0 → 0    |
  | **Total**               | **357 → 0**       | **17 → 0** |

  The linter does not read log strings. Each log string of the area is a
  Strict sentence, by eye.
- **The missing docs.** The area had 43 public items with no doc (25 in
  `model/mod.rs`, 15 in `model/regression.rs`, 3 in `train/mod.rs`). Each has
  a doc. `-W missing-docs` gives no finding in the area.
- **No logic change.** A token compare of the 9 files, with the comments
  removed, shows only changes of string literals. No test matches a changed
  part. No TensorBoard tag, CLI flag, file name or persisted config field
  changed. No script parses a changed log string. The status line of a window
  uses `,` and `.` in place of `;`.
- **Open question for the user: the settled mask.** `joint_metrics`
  (`model/regression.rs`, the `settled` block) marks tick `t` as settled when
  the target stack bit of tick `t + 1` is 0. The stack bit is a look-ahead bit:
  it is 1 when more ticks of the musical step follow
  (`song/note_sequence/mod.rs`, `stack_bit`). Then a tick is settled when its
  OWN bit is 0. The `stacked` mask of the same function uses the own bit.

  If the code is wrong, the `joint/*/settled` charts read the wrong population.
  The doc describes the code. A code ticket can fix it.
- **The docs that disagreed with the code** now follow the code. The main
  ones:
  - The rim gates have `fingers + 4` column groups. The header said
    `fingers + 2`.
  - The copy floor of a chained key is `e^β/(e^β+n−1)`.
  - The MLP has about 10.6M parameters, not ~13M.
  - The experiment config sets `RotationKind::Complex2D`, not the model.
  - The finger block is `1+pc+octave+drum` wide, not 129.
  - `tiny_io` of the model tests has an `io_dim` of 28, not 24.
  - The `true_key` floor is 1/132 on a melodic lane and 1/65 on the drum
    lane, not 1/128.
  - The grid order is `[t][lane][io]`.

  The full lists are in the batch reports of `tmp/t08/`.
- **Check the intent: the reference render.** The doc of
  `emitted_reference` (`train/trainer.rs`) said "once per run". `init_state`
  sets it to `false` in each process. So each restart of `run.sh` writes the
  ground-truth render again. If "once per run" is the intent, the code is the
  bug.
- **Check the intent:** `apply_chain_cond` gives a resting finger with a held
  key a non-zero octave correction. Only a finger before its first strike has
  an all-zero selector.
- **Removed run history** that `BACKLOG.md` does not hold:
  - the multiplicative silence gate that the optimizer pinned open
  - the HAR-034 octave decode (53% from the raw scores, 100% conditioned)
  - the HAR-036 named-slot misses (88 of 248)

  The numbers stay in the docs, with no run name.
- **New terms** that `GLOSSARY.md` does not have:
  - of `model/`: column group (`rim_gate_slots`), coordinate columns
    (`finger_coord_dim`), state rim, content prefix (`content_width`),
    settled collection, tail fill
  - of `train/`: pre-turn lane tick, waiting tick, global tick (`t_global`),
    sound flag, weight tilt
