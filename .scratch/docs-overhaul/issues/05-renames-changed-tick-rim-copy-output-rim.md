# 05: Renames: changed tick, rim copy, output rim

Status: ready-for-agent
Blocked by: 04
Spec: `.scratch/docs-overhaul/spec.md`

**What to build:** A lane tick whose content changed is a "changed tick", not a
transition. The parameter-free hold prediction is the "rim copy". The output
map of the network is the "output rim", and a reported number is a "metric",
so "readout" keeps only its burn-mamba sense. The spec gives the rule, the
table and the frozen names (Implementation Decisions, "Tickets 02 to 05").

## Context

This ticket is the last of four rename tickets (02 to 05). Ticket 06 then
rewrites `CLAUDE.md`, so here only its names change.

## Acceptance criteria

- [ ] Each rename of the table of ticket 05 in the spec is done.
- [ ] No name, message or comment uses "transition" for a changed tick. The
      same holds for "copy" alone or "structural copy" for the rim copy, and
      for "readout" for the output map or a metric. Names include identifiers,
      config fields, params, file names and test names.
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
| the symbol transitions of `utils/finger_bands` | a bigram count, not a changed tick |
| "copy" for a plain copy of a tensor (for example the `_m` copies), a file copy, `Copy`, `copy_from_slice` | general senses, not the rim copy |
| the plant readout of the block | burn-mamba's readout |
| the TensorBoard tags | frozen |

## Run directory

`transition_loss_weight` is a persisted config field. If a config field or a
record param changes, an old run directory does not load. The next run needs a
fresh `name--NNN` directory.

## References

- `GLOSSARY.md`: Changed tick, Rim copy, Output rim, Rim. The burn-mamba
  glossary: Transition, Readout.
- The rim copy and `logit_view` (`src/auto_regressive/model/`), the loss
  weights (`src/song/io/`, `model/regression.rs`), and the trainer's weights
  (`src/auto_regressive/train/`).
- Seams: "Output heads and metrics" and "Forward/step/prime parity" of
  `docs/agents/testing.md`.
