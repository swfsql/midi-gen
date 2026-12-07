# 08: Prose sweep: the model and the training

Status: ready-for-agent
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

- [ ] Load `asd-ste100`. Comments and docs are STE-flavored. Panic, log and
      error strings are Strict.
- [ ] Read the area (about 7.4k lines) in batches of about 2k to 3k lines, one
      agent at a time. State the batches first.
- [ ] No comment or doc of the area has changelog prose.
      `ste-lint.py --enable history` finds none.
- [ ] No comment of the area uses a word of an `_Avoid_` line in our own words.
- [ ] No dead commented-out code, no VQ-VAE or AE prose, and no comment that
      asks a question.
- [ ] Each formula of the module headers keeps its math. Only its prose
      changes.
- [ ] Each public item of the area has a doc.
- [ ] Each changed string that a test matches keeps the matched part.
- [ ] No logic changes.
- [ ] The count of hard violations of the area, before and after, is under
      `## Comments`.
- [ ] `scripts/check.sh` passes before each commit.

## References

- `GLOSSARY.md`, the sibling glossaries, and the ADRs of the model (0002 to
  0005, 0011).
- The "Output heads and metrics" and "Training windows and the run harness" seams of
  `docs/agents/testing.md`.
