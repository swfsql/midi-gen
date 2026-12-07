# 03: Renames: lane tick, tail fill, start latent, and the naming calls of phase B

Status: resolved
Blocked by: 02
Spec: `.scratch/docs-overhaul/spec.md`

**What to build:** Each name for one lane at one tick says "lane tick". The
constant input before the first tick is the "pre-song io". The ticks that
complete the last window of a song are the "tail fill", not padding. No name
keeps a word of the removed VQ-VAE stage. Phase B's four naming calls are
done. The spec gives the rule, the table and the frozen names (Implementation
Decisions, "Tickets 02 to 05").

## Context

This ticket is the second of four rename tickets (02 to 05). Ticket 02 renamed
the time terms. Ticket 06 rewrites `CLAUDE.md`, so here only its names change.

## Acceptance criteria

- [ ] Each rename of the table of ticket 03 in the spec is done.
- [ ] No name, message or comment uses "row" for a lane tick, "padding" for
      the tail fill, or "latent" for anything but a class latent. Names include
      identifiers, config fields, file names and test names.
- [ ] `Env::inference_device` is `plain_device`. The three decode asserts use
      one shared message constant.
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
| "row" for one sequence of a batch, also each lane after the lanes fold into the batch | burn-stack's row |
| `start_latents`, `ClassLatent`, the class-latent cursors | burn-stack's class latents. A start latent is a class latent of the `Start` level |
| the `caches` and `ar_caches` test builders | phase B's call: they stay |
| `drum_mask_m` | the `_m` convention |
| padding of the scan inside burn-mamba | burn-stack's padding |

## Run directory

If a persisted config field or a record param changes, an old run directory
does not load. The next run needs a fresh `name--NNN` directory.

## References

- `GLOSSARY.md`: Lane tick, Io, Pre-song io, Start latent. burn-stack's
  glossary: Row, Padding, Class latent.
- The row writer and the row overlay (`src/song/note_sequence/`), the windows
  and their tail (`src/auto_regressive/train/`), the cleaner of the decode
  (`src/auto_regressive/generation/`, `src/sampling/`), and the decode asserts.
- Seams: "Aligned grid", "Heads and metrics" (the tail-fill test) and "Decode
  and generation" of `docs/agents/testing.md`.

## Comments

**2026-12-07, implementation.** One commit.

- **The new names.**
  - `write_io_row` and `write_io_row_with` are `SingleTickNotes::write_io` and
    `write_io_with`. The glossary defines an io as the vector of one lane tick,
    so "io" says enough. The prose calls it "the io writer".
  - `RowOverlay` is `LaneTickOverlay`.
  - `clean_decoded_latents` is `clean_decoded_ticks`, and its argument
    `decoded_latents` is `decoded`. The argument holds logits, or real io under
    `DecodeSource::RealIo`.
  - `IoAr::primed_rows` is `IoAr::primed_predictions`. The start latents add a
    prediction, not a tick, so "primed tick" was wrong too. The prose says "the
    primed prediction".
  - `IoAr::null_rim_io` is `IoAr::pre_song_io`, and the local `null_io` of the
    rollout is `pre_song_io`.
  - The tail fill: `integration/tail_padding.rs` is `integration/tail_fill.rs`,
    `window_*_padded` is `window_*_filled`, and `padded_len` is `filled_len`.
  - `Env::inference_device` is `Env::plain_device`.
  - The three decode asserts use `sampling::DECODE_ON_AUTODIFF`.
- **The flattened lane ticks of the model.** In `model/mod.rs`, each entry of a
  `[b·seq·lanes, width]` tensor is one lane tick. So the `*_rows` helpers lost
  "rows":
  - `flatten_lane_ticks` and `unflatten_lane_ticks`
  - `embed_fingers` and `expand_fingers` (the formulas of `CLAUDE.md` already
    used `expand_fingers`)
  - `state_queries`, `named_mask`, `veto`, `pc_selector`, `group_selector` and
    `rim_lane_ticks`
  - `expand_slots`, because it broadcasts a per-slot vector (a gate or `β`)
  - `rim_copy`, the glossary term (ticket 05 renames the "copy" prose)
  - `p_flat` and `io_flat`, and the dim name `lane_ticks`
- **The renamed tests.** Each keeps its assertions. `docs/agents/testing.md`
  names the file of the tail-fill tests and none of the test names.
  - `clean_decoded_ticks_preserves_shape_and_stays_finite`
  - the four tests of `tail_fill.rs` (`the_tail_fill_repeats_the_last_real_tick`
    and three more)
  - `a_rows_only_onset_landing_on_the_tail_fill_reads_as_muted` and
    `gate_silence_drops_tail_fill_ticks_from_both_populations`
  - `a_real_io_acting_tick_names_its_lane_by_the_column_not_by_a_ranking`
  - test helpers: `lane_tick_io`, `stack_2d`, `silent_tick`, `tick_with_lane3`
- **The new test.** `a_decode_on_autodiff_stops_with_the_shared_message` runs
  the two categorical draws on autodiff and compares the panic text with
  `DECODE_ON_AUTODIFF`. It failed first (the constant did not exist). A broken
  message at one site made it fail, as expected. 284 tests before, 285 after.
- **"Row" that stays.** These are not a lane tick:
  - burn-stack's row: the lanes folded into the batch (`voiced_row_mask`,
    `drum_rows`), and the decodes of a rollout batch
  - a row of a matrix or a weight (`in_proj`'s lane rows, the clock rows,
    "row-major")
  - a row of a table (the `ChainCond` correction table, the program tables)
  - the finger-major rows of `loss/mod.rs` and of the finger collapse in
    `sampling`. One such row is one finger at one tick. The glossary has no term
    for it, so a later ticket can add one.
- **"Padding" that stays.**
  - the padding of the scan (burn-stack)
  - the header of a `.npy` file
  - the zero column of a shifted stack bit in `regression.rs`
  - the alignment of the program tables
- **VQ words.** "Latent" means a start latent or a class latent everywhere. A
  start latent is a `d_model` vector, not a "row". These VQ comments changed:
  - the latent `z` in the model header, and "repeat-z" in the cleaner
  - the `z`-driven silence gate in the experiment config
  - `patch_dim` in the cleaner and in the aligned tests `cli::Z_CACHE_CATALOG_FILE` had no user and named the
  removed `ẑ` cache, so this commit deletes it.
- **Left for a later ticket.**
  - `CleanMode::Reconstruction` and its doc ("V1 / AE reconstruction") keep an AE
    word. A rename of the variant is outside the table of this ticket.
  - "Null tick" in `song/clock` and in the V1 path of the cleaner names the
    all-null block of the AE era, not the pre-song io.
  - `LANE_SCORES_FILE` and `LANE_CATALOG_FILE` in `cli` are AE files. Ticket 07
    reads that prose.
  - The duplicated one-line decode assert stays at three sites. The ticket asks
    for a shared constant, not a helper.
- **A new term.** The spec uses "tail fill", but `GLOSSARY.md` has no entry for
  it. A proposed entry: "**Tail fill**: the ticks that complete the last window
  of a song to the window length. They repeat the last real tick and have zero
  weight in the loss and the metrics. _Avoid_: padding (for these ticks)."
- **No persisted name changed.** No config field and no param of the model
  record has a new name. So `Cargo.toml` stays at 0.5.0, and an old run
  directory of 0.5.0 still loads. `BACKLOG.md` §History has one line for the old
  code names anyway, because old memory files use them.
- **Scripts.** `scripts/lane_diag.py` prints `mean ||delta logits||`, `mean
  ||logits||` and `mean cos(lane_a, lane_b)`. The table of `BACKLOG.md` follows.
  These labels are output text, not artifact names.
- **The review.** A standards agent and a spec agent reviewed the diff. This
  commit fixes their findings:
  - "primed tick" for the prediction of the start latents
  - "null tick" and `null_rim_io` for the pre-song io
  - the open ticket of `dev-f16-configure-once`
  - unclear names and the rustfmt drift of the renames
  - the Strict text of the decode message
  - the VQ comments about `patch_dim`
