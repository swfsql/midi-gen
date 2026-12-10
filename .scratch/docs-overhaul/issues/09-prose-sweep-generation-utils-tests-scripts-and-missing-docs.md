# 09: Prose sweep: generation, utils, the integration tests, scripts and configs, and `missing_docs`

Status: resolved
Blocked by: 08
Spec: `.scratch/docs-overhaul/spec.md`

**What to build:** In `auto_regressive/generation/`, `utils/` and
`integration/`, each module header and comment describes the code as it is
now, in STE and in the glossary terms. The same holds for the comments of
`Cargo.toml`, `run.sh`, `.cargo/config.toml` and `cubecl.toml`, the headers of
`scripts/*.py`, and `scripts/README.md`. Each public item of the lib has a doc,
and `#![warn(missing_docs)]` keeps it so. The logic does not change. The spec
gives the scope (Implementation Decisions, "Tickets 07 to 09").

## Context

This ticket is the last of three sweep tickets (07 to 09). Tickets 07 and 08
documented the public items of their areas. This ticket documents the rest,
then adds the lint.

## Acceptance criteria

- [x] Load `asd-ste100`. Comments and docs are STE-flavored. Panic, log and
      error strings are Strict.
- [x] Read the area in batches of about 2k to 3k lines, one agent at a time.
      State the batches first. The area is about 9.7k lines of Rust, plus the
      scripts and configs.
- [x] No comment or doc of the area has changelog prose.
      `ste-lint.py --enable history` finds none.
- [x] No comment of the area uses a word of an `_Avoid_` line in our own words.
- [x] No dead commented-out code, no VQ-VAE or AE prose, and no comment that
      asks a question. This includes the comment of the cleaner about a
      "re-encoded" latent.
- [x] The lib has `#![warn(missing_docs)]`, and each public item has a doc.
- [x] Each changed string that a test matches keeps the matched part.
- [x] The scripts and `run.sh` keep their behavior. `bash -n run.sh` passes.
- [x] No logic changes.
- [x] The count of hard violations of the area, before and after, is under
      `## Comments`.
- [x] `scripts/check.sh` passes before each commit.

## References

- `GLOSSARY.md`, the sibling glossaries, and ADR-0009 (the legality
  projection).
- The "Decode and generation" seam of `docs/agents/testing.md`, and
  `scripts/README.md`.

## Comments

- **The batches.** Five writer agents ran one at a time, with one brief:
  1. `src/auto_regressive/generation/mod.rs` (2.5k lines), commit `3235510`.
  2. `src/auto_regressive/generation/{lane_diag,render,tests}.rs` and `src/utils/`
     excluding `frame_analysis/` (2.7k lines), commit `f5d8cb7`.
  3. `src/utils/frame_analysis/{mod,tests}.rs` (2.2k lines), commit `53f592f`.
  4. `src/integration/` (8 files, 2.5k lines), commit `af3b0d8`.
  5. `Cargo.toml`, `run.sh`, `.cargo/config.toml`, `cubecl.toml`, `scripts/*.py`,
     `scripts/README.md`, and `#![warn(missing_docs)]` in `src/lib.rs`, commit `755ff4a`.

  Then `/mattpocock-skills:code-review` ran one agent at a time (Spec, then Standards).
  Review fixes and this ticket update land in the last commit.
- **The hard STE violations** (`ste-lint.py --enable history`), before at `39c4e42`:

  | File | Docs and comments | Messages |
  | --- | --- | --- |
  | `generation/mod.rs` | 179 → 0 | 4 → 0 |
  | `utils/frame_analysis/mod.rs` | 73 → 0 | 37 → 0 |
  | `utils/finger_bands/mod.rs` | 48 → 0 | 18 → 0 |
  | `integration/generation_clean.rs` | 46 → 0 | 2 → 0 |
  | `utils/frame_analysis/tests.rs` | 34 → 0 | 0 → 0 |
  | `generation/lane_diag.rs` | 29 → 0 | 1 → 0 |
  | `generation/tests.rs` | 23 → 0 | 0 → 0 |
  | `integration/oracle_metrics.rs` | 14 → 0 | 0 → 0 |
  | `integration/ar_regression.rs` | 11 → 0 | 0 → 0 |
  | `integration/mod.rs` | 9 → 0 | 0 → 0 |
  | `scripts/README.md` | 8 → 0 | — |
  | `generation/render.rs` | 7 → 0 | 2 → 0 |
  | `integration/training_step.rs` | 7 → 0 | 0 → 0 |
  | `utils/device/tests.rs` | 4 → 0 | 0 → 0 |
  | `integration/ar_alignment.rs` | 3 → 0 | 0 → 0 |
  | `utils/sanity.rs` | 3 → 0 | 0 → 0 |
  | `utils/finger_bands/tests.rs` | 3 → 0 | 0 → 0 |
  | `utils/device/mod.rs` | 2 → 0 | 0 → 0 |
  | `integration/data_pipeline.rs` | 2 → 0 | 0 → 0 |
  | `utils/cache/mod.rs` | 2 → 0 | 0 → 0 |
  | `utils/cache/tests.rs` | 2 → 0 | 0 → 0 |
  | `utils/finger_count.rs` | 1 → 0 | 0 → 0 |
  | `utils/stack_dump.rs` | 1 → 0 | 2 → 0 |
  | `integration/tail_fill.rs` | 0 → 0 | 0 → 0 |
  | `utils/mod.rs` | 0 → 0 | 0 → 0 |
  | `utils/quantization.rs` | 0 → 0 | 0 → 0 |
  | `utils/tests.rs` | 0 → 0 | 0 → 0 |
  | `src/lib.rs` | 0 → 0 | 0 → 0 |
  | **Total** | **511 → 0** | **66 → 0** |

  Review checked log strings and comments in `Cargo.toml`, `run.sh`, `cubecl.toml`, and
  `scripts/*.py` by eye. `.cargo/config.toml` needed no prose changes.
- **Missing docs and `#![warn(missing_docs)]`.** The lib had 18 items with no doc
  (`pub mod utils;` in `src/lib.rs`, `utils/mod.rs` plus `pub mod quantization;` and
  `create_artifact_sub_dir`, and 15 items in `generation/mod.rs`). Each now has a doc,
  and `#![warn(missing_docs)]` in `src/lib.rs` passes with zero warnings.
- **No logic change.** Token comparison (`tmp/t08/codecmp.py`), AST comparison on
  `scripts/*.py`, `python3 -m py_compile scripts/*.py`, and `bash -n run.sh` show no
  logic changes. The only structural Rust edits split three long `log::info!` calls in
  `utils/finger_bands/mod.rs` and formatted `write_meta` JSON lines in
  `generation/lane_diag.rs` with identical output.
- **Docs that disagreed with the code** now follow the code:
  - `generation/mod.rs`: `io.split` returns 7 segments, not 4. `Rollout::emit_real` uses
    `DecodeSource::RealIo` on `0..emit_real` and `mode.outputs` after. `DecodeSource::Greedy`
    checks `note_gate_logit > 0.0`, while frontier metrics check `>= 0.0`. `force_settled`
    tail width depends on `IoConfig`. `pin_schedule_columns` covers stack, acting, change,
    and restrike columns. `clean_decoded_ticks` calls `SingleTickNotes::write_io`.
  - `generation/render.rs`: predicting renders are `generate_songs` and
    `render_teacher_forced`, configured by `Rollout::outputs` (not `predicted_decode`).
  - `generation/tests.rs`: `timing_tick` takes `more: bool`, `actor`, and `established`.
  - `utils/finger_count.rs` & `utils/quantization.rs`: `finger_count` counts only `note_on`.
    `quantization` writes 1 song (`song_amount = 1`).
  - `integration/mod.rs` & `integration/generation_clean.rs`: `tiny_mamba3` sets
    `nheads = d_model`. `chord_plus_single_song` widens step 1 to `D = 3`. Waiting lanes
    drop stale restrike bits. `restruck_pair_song` is the test song name.
  - `scripts/bpk_read.py`, `scripts/lane_diag.py`, `scripts/README.md`: updated
    `rim_copy_scale` shape `[fingers + 4]`, replaced removed `sil_proj.bias` with
    `veto_proj.bias`, and clarified unconditioned base logits vs chained corrections.
- **Removed facts that `BACKLOG.md` can hold:**
  - `HAR-037` teacher-forced `ProgramChange` miss and the `~1/4` muted-lane corpus ratio
    (`generation/mod.rs`, `integration/generation_clean.rs`).
  - `HAR-036` run measurements already recorded in `BACKLOG.md`.
  - Corpus `rest / active` ratio (`~20.5`) from `utils/finger_bands/mod.rs`.
  - Iteration 1–5 frame-analysis measurements (`utils/frame_analysis/mod.rs`).
- **New term candidates for `GLOSSARY.md`:**
  - `generation/mod.rs` and `lane_diag.rs`: phase marker, stack-runaway guard, instrument lock,
    lane-identity leak.
  - `utils/finger_bands/` and `utils/frame_analysis/`: finger replacement, hand frame, frame
    event, hand-region run, alteration hatch, core pc-set, running collection, symmetry ladder.
