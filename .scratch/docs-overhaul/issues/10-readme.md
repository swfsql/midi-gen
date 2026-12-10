# 10: A short `README.md`

Status: resolved
Blocked by: 09
Spec: `.scratch/docs-overhaul/spec.md`

**What to build:** A GitHub reader can see what midi-gen is, why it is built
this way, and how to build, train and generate. The README is about 100 lines
or fewer, and it claims nothing that the code does not do. The spec gives the
sections (Implementation Decisions, "Ticket 10").

## Context

This ticket is the last of ten. `CLAUDE.md` (ticket 06), the glossary, the ADRs
and `scripts/README.md` hold the details. The README links them and does not
repeat them.

## Acceptance criteria

- [x] Load `asd-ste100`. The README is STE-flavored.
- [x] It has the six sections of the spec, in order, and about 100 lines or
      fewer.
- [x] How it works is one paragraph, in the glossary terms, with links to the
      ADRs.
- [x] Build and run gives the CUDA build, training through `run.sh` with its
      two arguments, and inference. Each command works at `HEAD`, with the
      flags of the CLI.
- [x] It has no measured result and no host path.
- [x] Each link resolves.
- [x] `scripts/check.sh` passes.

## References

- `../burn-mamba-example/README.md` and its ticket 05
  (`../burn-mamba-example/.scratch/docs-overhaul/issues/05-readme-redo.md`).
- `run.sh`, the CLI (`src/cli/`), and `scripts/README.md`.

## Comments

- **Result.** `README.md` (commit `ed6af8c`) is 80 lines with 0 hard and 0
  advisory violations from `ste-lint.py --enable history`. It has all six
  sections of the spec in order and links all 12 ADRs (`0001` to `0012`) in one
  paragraph.
- **Code review.** `/mattpocock-skills:code-review` ran one agent at a time
  (Spec, then Standards). Commit `b215643` fixed the one Standards breach
  (`16 MIDI channels` -> `16 lanes` on an io tick per `GLOSSARY.md`), split the
  restart sentence for explicit subject clarity, and stated `--training`,
  `--lane-diag`, and `--stage sanity` directly under `## Corpus`.
- **Checks.** Each relative link in `README.md` resolves on disk, and
  `scripts/check.sh` passed after the final edit.
