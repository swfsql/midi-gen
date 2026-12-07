# 06: A short `CLAUDE.md`, in the shape of the sibling files

Status: ready-for-agent
Blocked by: 05
Spec: `.scratch/docs-overhaul/spec.md`

**What to build:** `CLAUDE.md` has the sibling shape and about 250 lines or
fewer. It holds the commands, the rules, where to look, the agent skills, the
notation and the File Map. Each part of the architecture text is in its
destination: a module header, the glossary, an ADR or `BACKLOG.md`. The math
of the model and of the loss is in the module headers, and the docs of
`docs/agents/` cite it there. The spec gives the sections, the rule lists and
the destination table (Implementation Decisions, "Ticket 06").

## Context

Tickets 02 to 05 renamed the terms in `CLAUDE.md`, so this ticket writes the
new names only once. Tickets 07 to 09 then sweep the prose of the code,
including the module headers that this ticket fills.

## Acceptance criteria

- [ ] Before you write, load `mattpocock-skills:writing-for-agents` and
      `asd-ste100`. Read the three glossaries and `docs/adr/`.
- [ ] `CLAUDE.md` has the seven sections of the spec, in order, and about 250
      lines or fewer.
- [ ] The Code, Docs, Runs and metrics, and Custom Commands rules hold each
      rule that the spec lists.
- [ ] Notation names `_m` and the six shape letters in use.
- [ ] Where to look names each source of the spec.
- [ ] The File Map has about 45 lines or fewer. It has one line for each
      directory, and one line for each file whose name does not tell what it
      holds.
- [ ] Each section of the destination table of the spec is moved. A paragraph
      is deleted only after its content is found in a module header, the
      glossary or an ADR. Else it moves to the module header.
- [ ] The formulas are in the module headers that the spec names, with the
      same math. A formula that no module header can hold is under
      `## Comments`, with its reason.
- [ ] The measured narrative is in `BACKLOG.md` §Measured evidence, where it is
      not already there.
- [ ] `GLOSSARY.md` and the ADRs do not change. A new term or a new decision is
      a note under `## Comments`.
- [ ] `docs/agents/testing.md` and `docs/agents/agent-brief.md` cite the module
      headers in place of §Formulas, and the Code rules in place of §Autodiff
      device discipline. `docs/agents/code-review.md` cites the Code rules in
      place of §Conventions. `docs/agents/domain.md` names the new place of the
      autodiff rules.
- [ ] No doc of the repo cites a section of `CLAUDE.md` that is gone.
- [ ] No logic changes.
- [ ] `scripts/check.sh` passes before each commit.

## References

- `../burn-mamba-example/CLAUDE.md`: the target shape for a consumer repo.
  `../burn-mamba/CLAUDE.md` and `../burn-stack/CLAUDE.md`: the sibling rules.
- `../burn-mamba-example/.scratch/docs-overhaul/issues/03-claude-md-redo.md`:
  the same work in the template, with its comments.
- The tests that take their expected values from the formulas: the "Output heads
  and metrics" seam of `docs/agents/testing.md`.
