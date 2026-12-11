# Agent briefs

`/mattpocock-skills:triage` and `/mattpocock-skills:to-tickets` produce `ready-for-agent` tickets. A ticket in this repo also has the sections below, each one when its condition holds.

The implementer of a ticket starts cold. It has the ticket, `AGENTS.md`, `CODING_STANDARDS.md` and the repos, but not the design conversation. So the ticket holds each fact and each reason that the conversation found.

| Section | When | What it holds |
|---|---|---|
| **Context** | The ticket is one of a split, or a blocker gives it an interface | The order of the tickets, the path of each one, and what each blocker delivers before this ticket starts |
| **Move or removal** | Most of the diff deletes code | Whether the capability moves or goes. For a move: where it goes, and a check that the old way and the new way agree, run before the deletion |
| **Names that stay** | The diff deletes a name, and other names look like it | A table of the look-alike names to keep, with what each one is. Then the exact list of the items that go |
| **References** | Always | The module headers and the ADRs of the mechanism, and the tests and helpers to copy (`src/integration/mod.rs`). The seam of each new test, from `docs/agents/testing.md` |
| **Formulas** | The change touches the math of the model or of the loss | The lines of the module headers that change with the code, in the same commit. The math reference is the headers of `src/auto_regressive/model/mod.rs` and `src/auto_regressive/model/regression.rs` |
| **Burn autodiff rules** | The change creates or strips a tensor on the autodiff device, casts a tensor, carries a cache, freezes a parameter, or tests a gradient | The autodiff rules of `CODING_STANDARDS.md` that apply, and the sections of `../burn-stack/docs/burn/autodiff-semantics.md` under them |
| **Run directory** | The change adds, deletes or renames a field of a persisted config | That old run directories stop loading, and that the next run needs a fresh `name--NNN` directory |
| **Run gate** | The ticket claims a gain in training quality | The `BASE` run and the series to compare, from the run gates of `docs/agents/testing.md` |
| **Rejected options** | The ticket asks for an ADR | Each option that the triage rejected, with its reason, in the brief or in its **Triage notes**. The ADR gives them as its considered options |

Each check of the acceptance criteria names its tolerance and the command that runs it.
