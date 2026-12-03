# 02: Renames: musical step, MIDI tick, channel

Status: ready-for-agent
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
