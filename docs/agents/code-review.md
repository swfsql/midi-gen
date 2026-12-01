# Code review

The additions of this repo to `/mattpocock-skills:code-review`.

## What each agent receives

- **Standards agent:** the **Constraints** and **Names** sections of the ticket, when the ticket has them. A constraint of the ticket wins over a general rule of `CLAUDE.md`.
- **Spec agent:** a change can add, delete or rename a field of a persisted config (for example `IoArConfig` or `TrainingConfig`). Then each old run directory stops loading (`CLAUDE.md` §Conventions). The ticket must say so. Flag such a change when the ticket does not.
- **Both agents:** the results of the checks that already ran: `cargo check`, and `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`, on flex. Each agent uses these results as they are, and it reports what the checks cannot see.

## Review before the last commit

A ticket with a fixed list of commits holds the fixes of the review in its last commit. The diff of `/mattpocock-skills:code-review` ends at `HEAD`, so it does not show uncommitted work. Before the review:

1. Run `git add -N <path>` for each new file.
2. Give each agent the command `git diff <base>`, in place of `git diff <base>...HEAD`.

The review can start when `git diff <base> --stat` lists each changed file.
