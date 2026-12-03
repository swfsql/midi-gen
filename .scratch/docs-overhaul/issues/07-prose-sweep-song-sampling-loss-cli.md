# 07: Prose sweep: song, sampling, loss, cli, the run harness and the crate root

Status: ready-for-agent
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

- [ ] Load `asd-ste100`. Comments and docs are STE-flavored. Panic, log and
      error strings are Strict.
- [ ] Read the area (about 8.9k lines) in batches of about 2k to 3k lines, one
      agent at a time. State the batches first.
- [ ] No comment or doc of the area has changelog prose.
      `ste-lint.py --enable history` finds none.
- [ ] No comment of the area uses a word of an `_Avoid_` line in our own words.
- [ ] No dead commented-out code, no VQ-VAE or AE prose, and no comment that
      asks a question.
- [ ] Each public item of the area has a doc.
- [ ] Each changed string that a test matches keeps the matched part.
- [ ] No logic changes.
- [ ] The count of hard violations of the area, before and after, is under
      `## Comments`.
- [ ] `scripts/check.sh` passes before each commit.

## References

- `GLOSSARY.md`, the sibling glossaries, and the module headers that ticket 06
  wrote.
- `../burn-mamba-example/.scratch/docs-overhaul/issues/04-prose-sweep-and-missing-docs.md`:
  the same work in the template.
