# 10: A short `README.md`

Status: ready-for-agent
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

- [ ] Load `asd-ste100`. The README is STE-flavored.
- [ ] It has the six sections of the spec, in order, and about 100 lines or
      fewer.
- [ ] How it works is one paragraph, in the glossary terms, with links to the
      ADRs.
- [ ] Build and run gives the CUDA build, training through `run.sh` with its
      two arguments, and inference. Each command works at `HEAD`, with the
      flags of the CLI.
- [ ] It has no measured result and no host path.
- [ ] Each link resolves.
- [ ] `scripts/check.sh` passes.

## References

- `../burn-mamba-example/README.md` and its ticket 05
  (`../burn-mamba-example/.scratch/docs-overhaul/issues/05-readme-redo.md`).
- `run.sh`, the CLI (`src/cli/`), and `scripts/README.md`.
