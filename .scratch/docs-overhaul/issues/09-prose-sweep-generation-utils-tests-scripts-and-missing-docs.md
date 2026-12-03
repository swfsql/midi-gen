# 09: Prose sweep: generation, utils, the integration tests, scripts and configs, and `missing_docs`

Status: ready-for-agent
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

- [ ] Load `asd-ste100`. Comments and docs are STE-flavored. Panic, log and
      error strings are Strict.
- [ ] Read the area in batches of about 2k to 3k lines, one agent at a time.
      State the batches first. The area is about 9.7k lines of Rust, plus the
      scripts and configs.
- [ ] No comment or doc of the area has changelog prose.
      `ste-lint.py --enable history` finds none.
- [ ] No comment of the area uses a word of an `_Avoid_` line in our own words.
- [ ] No dead commented-out code, no VQ-VAE or AE prose, and no comment that
      asks a question. This includes the comment of the cleaner about a
      "re-encoded" latent.
- [ ] The lib has `#![warn(missing_docs)]`, and each public item has a doc.
- [ ] Each changed string that a test matches keeps the matched part.
- [ ] The scripts and `run.sh` keep their behavior. `bash -n run.sh` passes.
- [ ] No logic changes.
- [ ] The count of hard violations of the area, before and after, is under
      `## Comments`.
- [ ] `scripts/check.sh` passes before each commit.

## References

- `GLOSSARY.md`, the sibling glossaries, and ADR-0009 (the legality
  projection).
- The "Decode and generation" seam of `docs/agents/testing.md`, and
  `scripts/README.md`.
