# Code review

The additions of this repo to `/mattpocock-skills:code-review`.

## What each agent receives

- **Standards agent:** `CODING_STANDARDS.md` plus the **Constraints** and **Names** sections of the ticket, when the ticket has them. A constraint of the ticket wins over a general rule of `CODING_STANDARDS.md` or `AGENTS.md`.
- **Spec agent:** a change can add, delete or rename a field of a persisted config (for example `IoArConfig` or `TrainingConfig`). Then each old run directory stops loading (`CODING_STANDARDS.md`). The ticket must say so. Flag such a change when the ticket does not.
- **Both agents:** the results of the checks that already ran. `scripts/check.sh` covers the warnings of the flex, `dev-f16` and CUDA feature sets, the doc links, and the tests on flex. It also covers the host paths. The prose step reads each changed `.rs` and `.md` file outside `tmp/` and `downloads/`, with relaxed word limits under `.scratch/`. A file fails when it has more hard violations of `ste-lint.py` (semicolons, sentence length, changelog phrasing) than at `HEAD`. Each agent uses these results as they are, and it reports what the checks cannot see.

## Review before the last commit

A ticket with a fixed list of commits holds the fixes of the review in its last commit. The diff of `/mattpocock-skills:code-review` ends at `HEAD`, so it does not show uncommitted work. Before the review:

1. Run `git add -N <path>` for each new file.
2. Give each agent the command `git diff <base>`, in place of `git diff <base>...HEAD`.

The review can start when `git diff <base> --stat` lists each changed file.
