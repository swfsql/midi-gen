# Issue tracker: Local Markdown

Issues and specs for this repo are markdown files in `.scratch/`.

## Conventions

- Each feature has one directory: `.scratch/<feature-slug>/`.
- The spec is `.scratch/<feature-slug>/spec.md`. It has no `Status:` line.
- Each implementation ticket is one file: `.scratch/<feature-slug>/issues/<NN>-<slug>.md`. The numbers start at `01`. Never put all the tickets in one combined file.
- A `Status:` line near the top of each issue file records the triage state. `triage-labels.md` gives the role strings. When a ticket finishes review and its commits land, set `Status: resolved`.
- Every `ready-for-agent` ticket (from `/to-tickets` or `/triage`) includes the applicable sections of `docs/agents/agent-brief.md`.
- Large third-party research clones live in `tmp/<feature-slug>/` with a `.discard` tag. Keep only small cited artifacts in `.scratch/<feature-slug>/downloads/`.
- Comments and conversation history go at the bottom of the file, under a `## Comments` heading.

## Relation to `BACKLOG.md`

`BACKLOG.md` stays the priority list of the open work, and the log of the measured evidence behind the decisions. `.scratch/` holds the specs and the tickets that the skills write. When a spec or a ticket comes from an item of `BACKLOG.md`, name that item near the top (for example, `From: BACKLOG.md §Open 3`). Do not move content between the two unless the user tells you to.

## When a skill says "publish to the issue tracker"

Create a new file under `.scratch/<feature-slug>/`. Create the directory if it does not exist.

## When a skill says "fetch the relevant ticket"

Read the file at the given path. The user usually gives the path or the issue number.

## A change that also needs burn-mamba or burn-stack

This tracker holds only the work of this repo. `../burn-mamba` and `../burn-stack` have other users and other sessions, so a session of this repo does not change them.

- **The sibling part**: a ticket in the tracker of that repo (its `docs/agents/issue-tracker.md`). A session of this repo can write that ticket, under `../burn-mamba/.scratch/` or `../burn-stack/.scratch/`. A session of that repo does the change, under the rules of that repo.
- **Blocking**: the `Blocked by:` line of a ticket here gives the path of the sibling ticket.
- **Review**: `/mattpocock-skills:code-review` here reads only the diff of this repo.

### The burn-mamba pin

`Cargo.toml` pins `burn-mamba` to a GitHub rev. This repo has no direct burn-stack dependency. burn-mamba pins burn-stack, so a burn-stack change arrives through a new burn-mamba pin.

The `burn` and `burn-pack` lines must give the same burn as the active `burn` line of `../burn-mamba` at the pinned rev. That is the same crates.io version, or the same git rev. Else cargo resolves two burn crates, and no types unify.

Pin only a pushed commit. The working trees of `../burn-mamba` and `../burn-stack` can hold the unpushed work of another session. While the burn-mamba part is in progress, use one of these:

- **No active burn-mamba session or parallel agent:** enable the commented `path` line of `burn-mamba` in `Cargo.toml`. The build then uses the working tree of `../burn-mamba`.
- **An active burn-mamba session or parallel agent**: it can change that working tree. Wait for its push, then move the pin to the pushed commit.

Each commit of this repo builds against a pushed pin. Before you commit in this repo:

1. Set the `burn-mamba` rev to the pushed burn-mamba commit.
2. Set the burn lines to the active `burn` line of `../burn-mamba` at that commit.
3. Comment out the `path` lines, and enable the git lines.
4. Run `cargo check`, which updates `Cargo.lock`.

## Wayfinding operations

`/mattpocock-skills:wayfinder` uses these. The **map** is one file, with one **child** file per ticket.

- **Map**: `.scratch/<effort>/map.md` (the Notes / Decisions-so-far / Fog body).
- **Child ticket**: `.scratch/<effort>/issues/NN-<slug>.md`, numbered from `01`, with the question in the body. A `Type:` line records the ticket type (`research`/`prototype`/`grilling`/`task`). A `Status:` line records `claimed`/`resolved`.
- **Blocking**: a `Blocked by: NN, NN` line near the top. A ticket is unblocked when each file in that line is `resolved`.
- **Frontier**: scan `.scratch/<effort>/issues/` for the files that are open, unblocked and unclaimed. The lowest number wins.
- **Claim**: set `Status: claimed` and save the file before any other work.
- **Resolve**: write the answer under an `## Answer` heading and set `Status: resolved`. Then add a context pointer (gist + link) to the Decisions-so-far of `map.md`.
