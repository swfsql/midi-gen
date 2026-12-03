# 04: Renames: note gate, rim gate, frontier threshold, output head

Status: ready-for-agent
Blocked by: 03
Spec: `.scratch/docs-overhaul/spec.md`

**What to build:** "Gate" alone keeps only its burn-mamba sense. The output
head that tells whether a finger sounds is the "note gate". The two weights
that mix the temporal path and the rim copy are the "rim gates". The value at
which the curriculum grows the window cap is the "frontier threshold". "Head"
alone keeps only its burn-mamba sense, and ours is the "output head". The spec
gives the rule, the table and the frozen names (Implementation Decisions,
"Tickets 02 to 05").

## Context

This ticket is the third of four rename tickets (02 to 05). Ticket 06
rewrites `CLAUDE.md`, so here only its names change.

## Acceptance criteria

- [ ] Each rename of the table of ticket 04 in the spec is done.
- [ ] No name, message or comment uses "gate" alone or "head" alone in our
      senses. Names include identifiers, config fields, params, file names and
      test names.
- [ ] The frozen names of the spec do not change. The TensorBoard tags
      `note_on/gate` and `rim_gate/mean` stay.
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
| the SiLU output gate of a Mamba-3 block, and its config | burn-mamba's gate |
| `MultiGate`, the multi-gate residuals, the β gate | burn-stack's residual scheme |
| `GatedMlp` | burn-stack's feed-forward |
| `nheads` and each plant head of the block config | burn-mamba's head |
| the TensorBoard tags | frozen |

## Run directory

`frontier_gate` and `gate_from_query` are persisted config fields, and
`path_gate_proj` names a param of the model record. If they change, an old run
directory does not load. The next run needs a fresh `name--NNN` directory.

## References

- `GLOSSARY.md`: Note gate, Rim gate, Frontier threshold, Output head. The
  burn-mamba glossary: Gate, Head.
- The model and its rim gates (`src/auto_regressive/model/`), the loss units
  (`src/loss/`, `model/regression.rs`), the sampler (`src/sampling/`), and the
  curriculum (`src/auto_regressive/train/`).
- Seams: "Heads and metrics", "Forward/step/prime parity" and "Decode and
  generation" of `docs/agents/testing.md`.
