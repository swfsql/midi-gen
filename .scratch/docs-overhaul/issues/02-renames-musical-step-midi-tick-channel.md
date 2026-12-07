# 02: Renames: musical step, MIDI tick, channel

Status: resolved
Blocked by: 01
Spec: `.scratch/docs-overhaul/spec.md`

**What to build:** Each name that means a slice of musical time says "musical
step". Each name for the time unit of a MIDI file says "MIDI tick". Each name
for a MIDI channel of a song says "channel", not "lane". "Step" alone keeps
only its burn-stack sense, the recurrent call. The spec gives the rule, the
table and the frozen names (Implementation Decisions, "Tickets 02 to 05").

## Context

This ticket is the first of four rename tickets (02 to 05). Each one renames
one group of terms, and the code compiles after each one. Ticket 01 delivers
`scripts/check.sh`. Ticket 06 rewrites `CLAUDE.md`, so here only its names
change.

## Acceptance criteria

- [ ] Each rename of the table of ticket 02 in the spec is done.
- [ ] No name, message or comment uses "step" alone for a musical step. The
      same holds for "tick" alone for a MIDI tick, and "lane" for a channel of
      a song. Names include identifiers, config fields, file names and test
      names.
- [ ] The frozen names of the spec do not change.
- [ ] Each doc that names a renamed item follows in the same commit, as the
      spec lists. In `CLAUDE.md`, only the names change. Resolved tickets do
      not change.
- [ ] `BACKLOG.md` uses these terms in all of its sections. Its §History has
      one decoder line for each renamed config field.
- [ ] No test is deleted. A renamed test keeps its assertions, and
      `docs/agents/testing.md` follows.
- [ ] `Cargo.toml` goes from 0.4.0 to 0.5.0 in the first commit that renames a
      persisted config field (`sample_max_steps`).
- [ ] `scripts/check.sh` passes before each commit.

## Names that stay

| Name | What it is |
|---|---|
| `IoAr::step`, "step" for the recurrent call | burn-stack's step |
| the training step counter, the `ar-step` record, the `-it` checkpoint names | burn-stack's training step, and frozen artifact names |
| `SingleTickNotes` | it holds a tick after the stack expansion. Rename it only if the rule finds that a name of the parse holds a whole musical step |

## Run directory

`sample_max_steps` is a persisted config field, so an old run directory does
not load. The next run needs a fresh `name--NNN` directory.

## References

- `GLOSSARY.md`: Musical step, MIDI tick, Tick, Channel, Lane.
- The parse and the stack expansion (`src/song/note_sequence/`), the grid
  (`src/auto_regressive/train/aligned/`), the clock, and the timing of the
  rollout (`src/auto_regressive/generation/`).
- Seams: "Song representation", "Aligned grid" and "Decode and generation" of
  `docs/agents/testing.md`.

## Comments

**2026-12-06, implementation.** One commit.

- **`SingleTickNotes` stays.** The parse and the stack expansion share the
  type. In the parse it holds a musical step, and after the expansion it holds
  a tick. No type of the parse alone holds a musical step, so the rule does not
  rename it. Its doc comment now says both.
- **The parse keeps the MIDI tick.** `notes_sequence` wrote the musical step
  into the MIDI-tick field of each merged event. The event now keeps its MIDI
  tick (`MidiTickedEvent::abs_midi_tick_after_delta`), and the musical steps
  are in a vector of their own. The values do not change. The tests of the
  parse and of the grid pass as before.
- **Two dead writes stay.** The quantize loop still writes
  `abs_us_after_delta` and `inner.delta` in musical-step units, as at `HEAD`.
  No code reads them after that loop, and a comment says so. A later ticket
  can delete the two writes.
- **`next_sticky_fingers`.** `step_sticky_fingers` used "step" for one
  position of the sticky assignment, which is neither a musical step nor the
  recurrent call. Its new name is `next_sticky_fingers`.
- **The training step.** A comment that used "step" alone for a training step
  now says "training step". These names stay: the training step counter
  (`TrainingState::step`, `save_step`, `load_step`), the `-it{step}`
  checkpoint names, `StepMetrics` and `CurriculumStep`. The table of this
  ticket does not name the last two. A later ticket can rename them.
- **Other steps stay.** "Graph step" (burn), "step size" and "micro-step"
  (burn-mamba), "scale step" and "melodic steps" (music theory), and the steps
  of `scripts/check.sh` are other terms.
- **The generation config.** `GenerationConfig::max_steps` is now `max_ticks`,
  and `MAX_STEPS` is now `MAX_TICKS`. No file holds a `GenerationConfig`, so
  this rename does not break a run directory, and §History has no decoder
  line for it.
- **The sanity diagnostics read the parse.** So in `frame_analysis`,
  `finger_bands`, `finger_count` and `stack_dump`, "lane" was a channel and
  "tick" was a musical step. `scripts/midi_stat.py` reads `.mid` files, so its
  "lanes" were channels. Its output headers changed (`chan`, `1-musical-step`,
  `channels`), and the tables in `BACKLOG.md` follow.
- **Open for a later ticket.** The glossary avoids "channel" for an io position,
  and "lane slot". Some names still do that:
  - `ChannelsNotes::channels` after the lane order,
  - the `channels_*` locals of the decode in `generation`,
  - the doc of `LANES` in `model/mod.rs` ("MIDI channels ('lanes')"),
  - "lane slots" in `CLAUDE.md`.

  Ticket 03 or 06 can take them.
- **The review.** A standards agent and a spec agent reviewed the diff. This
  commit fixes their findings:
  - three leftover terms (`frame_analysis`, `BACKLOG.md`, ADR-0006),
  - `next_sticky_fingers` and the comment on the quantize loop,
  - a half-renamed paragraph of `CLAUDE.md` and two diagrams,
  - ragged or over-width comment lines.
- **The prose ratchet.** "Musical step" is longer than "step", so some
  sentences went over the cap of 25 words. I split sentences until each changed
  file had no more hard violations than at `HEAD`.
- **The tests.** 284 tests before and after. Renamed tests keep their
  assertions. `docs/agents/testing.md` names none of them.
