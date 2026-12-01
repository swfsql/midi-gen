# Handoff: phase C, the docs overhaul of midi-gen

Written 2026-12-01, at commit `6058756`, by the session that grilled phase B.
At that time, **phase B was specified but not implemented**. You start clean
from this file, after phase B is done.

Your job in this session: `/grill-with-docs` → `/to-spec` → `/to-tickets` for
phase C. Do not implement. Keep the grill, the spec and the tickets in one
context window (no `/compact` or `/clear` before the tickets are published).

## 0. First, check the start state

1. Each ticket in `.scratch/bump-burn-mamba-main/issues/` has `Status: resolved`,
   and `git log` shows their five commits after `6058756`. If not, stop and
   tell the user: phase C was planned to start after phase B.
2. Read `## Comments` of each B ticket. Ticket 04 records the site-by-site
   autodiff check, and it can record findings that matter here.
3. The working tree is clean.

## 1. The three phases

- **A, done:** the mattpocock engineering skills, configured like the
  siblings. Commits `bed5ae1` and `9027364`. Files: `docs/agents/*.md` and the
  "Agent skills" section of `CLAUDE.md`.
- **B, done before you start:** the bump to burn-mamba `1ad0fba5`, burn-stack
  `2f1fc06` (via burn-mamba) and burn `0.22.1`. Spec:
  `.scratch/bump-burn-mamba-main/spec.md`. Read its Out of Scope: several items
  are explicitly deferred to C.
- **C, this session:** bring the docs and the doc organization of midi-gen to
  the standards of the three sibling repos. In the user's words: reflect the
  meta files of the dependencies (burn-stack, burn-mamba) and of the user
  reference (burn-mamba-example), such as their `CLAUDE.md`, and their overall
  organization.

## 2. The template: burn-mamba-example already did this

burn-mamba-example (`../burn-mamba-example/`) ran the same three phases in
the same order:

- `1823625`: the skills setup, which matches our A;
- `.scratch/bump-burn-mamba-main/`: its bump, which matches our B;
- `.scratch/docs-overhaul/`: its C.

Read its C first:

- `.scratch/docs-overhaul/spec.md` and its seven issues:
  - 01: check script, hook and box list;
  - 02: glossary renames;
  - 03: CLAUDE.md redo;
  - 04: prose sweep and `missing_docs`;
  - 05: README redo;
  - 06 and 07: app-specific, no midi-gen equivalent.
- Commit `d0be3dd`, "Grill the docs overhaul: glossary, ADRs, spec and
  tickets". The grilling commit produced `GLOSSARY.md`, four ADRs, the spec
  and the tickets together, so the glossary and the ADRs were written during
  the grill (`/domain-modeling`), not by a ticket.
- Commits `bae215a` to `63a566f`: the implementation, one ticket each.
- Its `CLAUDE.md` after ticket 03 (219 lines): the target shape for a consumer
  repo.

burn-mamba-example is the user's reference. Read its local HEAD: it can hold
commits that are not pushed yet. Read **burn-mamba** and **burn-stack** only
at `origin/main` (`git show origin/main:<path>`). Other sessions can have
unpushed changes in their working trees.

## 3. The primary sources (read them; do not trust this summary over them)

**Siblings (at `origin/main`):**

- `CLAUDE.md` of burn-mamba (289 lines) and burn-stack (255 lines). Their
  sections: What This Project Is, Build & Test Commands, Rules (Code, Docs,
  Custom Commands), Where to look, Agent skills, Notation, File Map.
- `GLOSSARY.md` of burn-stack (361 lines) and of burn-mamba (264 lines).
  midi-gen's `docs/agents/domain.md` already tells the skills to read both.
- `docs/adr/`: burn-stack 10, burn-mamba 12, burn-mamba-example 4. Note the
  "our terms over source terms" ADRs: burn-stack 0009, burn-mamba 0008.
- `docs/source-terms.md`, `docs/box.tsv`, `scripts/check.sh` (the warning
  gates, the host-path step, the prose ratchet with `ste-lint.py`), and
  `.github/workflows/check.yml`.
- burn-stack `docs/burn/autodiff-semantics.md`: the burn 0.22.1 vocabulary
  (plain/autodiff, take down/lift, tracked/untracked, the `Disabled` and
  `Balanced` strategies). The user said that this vocabulary matters for C as
  well as for B. B rewrote midi-gen's autodiff section in these words.

**midi-gen:**

- `CLAUDE.md`: 1003 lines before B, about 4× the siblings. Its sections at the
  time of writing:
  - What This Project Is, Cargo Commands, Entry Point & Configs, File Map;
  - Architecture, which holds most of the length: the stateful block, the
    command-grammar hypothesis, the pipeline, Formulas (~310 lines), Mamba-3
    usage, Data representation, Training pipeline;
  - Conventions, Autodiff device discipline, Tests, Custom Commands, Agent
    skills.
- `BACKLOG.md` (921 lines): Open, Done, Measured evidence, and History (a
  decoder ring for old commits and memory files, which still speak of a
  removed VQ-VAE stage).
- `docs/agents/*.md`, from A.
- `scripts/README.md`, and the read-only Python helpers in `scripts/`.
- No `README.md`, no `GLOSSARY.md`, no `docs/adr/` yet. midi-gen has a GitHub
  remote (`origin`). It has no CI workflow and no check script.
- The auto-memory: `MEMORY.md` (an index, about 6k tokens loaded into each
  session) and 28 memory files. Many describe the pre-refactor AE/VQ era.

## 4. What phases A and B already decided, and what binds C

- **The tracker** (A, `docs/agents/issue-tracker.md`): local markdown under
  `.scratch/<feature>/`. `BACKLOG.md` stays the priority list and the evidence
  log, and content does not move between the two **unless the user says so**.
  C is the natural place to ask.
- **Glossary and ADRs** (A, `docs/agents/domain.md`): created lazily by
  `/domain-modeling`. The sibling glossaries describe the HEAD of their repos.
  No midi-gen glossary entry or ADR came out of the B grill: its terms belong
  to burn and burn-stack.
- **Deferred to C by B** (spec, Out of Scope):
  - the restructure of `CLAUDE.md`;
  - `GLOSSARY.md` and the ADRs;
  - the vocabulary sweep outside the autodiff words;
  - renames of midi-gen concepts to sibling or glossary terms.

  B renamed identifiers only where the compiler forced it, or where the
  autodiff meaning changed.
- **Left out of B and assigned to no phase:**
  - the midi-gen helpers that burn-stack duplicates and that are not about
    gradients (`utils/sanity` is the same as `burn_stack::modules::sanity`;
    the dtype configure has a copy only behind burn-stack's `examples-common`);
  - `.scratch/dev-f16-configure-once/` (`needs-triage`).

  Decide with the user whether C takes them.
- **Rules the user stated during A and B.** They are durable; keep them in
  mind when you propose rules for `CLAUDE.md`:
  - A commit must be correct by itself: its code, its tests and its docs
    agree. "Just compiling is not enough."
  - Fix every warning, including the ones that already exist. Zero warnings
    at each commit.
  - Port tests and do not delete them. A test that has no counterpart in
    burn-mamba or burn-stack meant something concrete for midi-gen.
  - Set each upstream value explicitly, with a comment that says what it
    does or why, never "default".
  - Edit files only with the Edit and Write tools (already in `CLAUDE.md`).
  - The user runs all training and all CUDA runs. An agent only builds.
  - Commit only when a skill or the user says so, to the current branch.
  - One session at a time, so tickets can form one total order.
- **How the user likes to work:** the `/ask-matt` flow. Grill in numbered
  rounds, with a recommended answer for each question. Find the facts
  yourself, with subagents for big searches. Put each decision to the user.
  The user answers tersely ("yes to all", plus notes), and a note often
  overrides the recommendation, so read the notes closely.

## 5. Open questions to seed the C design tree

These are prompts, not decisions. Ask them in rounds.

1. **The shape of `CLAUDE.md`.** Is the sibling shape (about 250 to 290
   lines) the target? Where does each part of the current architecture text
   go?
   - A decision with a trade-off goes to an ADR.
   - A term goes to `GLOSSARY.md`.
   - A mechanism goes to the module header (`//!`) of its file.
   - Measured evidence goes to `BACKLOG.md`.
   - The Formulas section: keep it in `CLAUDE.md`, move it to a doc of its
     own, or put it in the module headers? Tests use it as the source of
     hand-derived expected values (`docs/agents/testing.md`).
2. **ADR candidates** seen in the current `CLAUDE.md`. Keep only those that
   are hard to reverse, surprising, and the result of a real trade-off:
   - the structural rim copy (`logit_view` · β) and the two rim gates;
   - the rectified veto (additive, one-directional, ungated);
   - the chained factored heads (pitch class × octave, group × member, the
     scheduler → content chain);
   - one change per tick, with the lanes serialized globally;
   - the opening lead-in, and the start-latent bootstrap with no seed;
   - `LaneOrder::Random`, with lane 9 pinned as the definition of a drum;
   - training only on the generated distribution (no synthetic or augmented
     data);
   - the io carries only codec-minimal content derived from MIDI, with no
     analyzer annotations;
   - the legality projection at decode time;
   - consecutive windows overlap by one tick;
   - no test or validation split (from memory);
   - the weight ties as separate A/B knobs.
3. **Glossary candidates, and overloaded words to resolve.** Candidates:
   lane, tick, musical step, stack, stack bit, settled tick, finger, lead-in,
   rim, rim copy, grid, waiting/change/settled, freeze, acting, change slot,
   scheduler, named slot, legality projection, frontier, the populations of
   `joint/changed`, voiced/muted, window, curriculum, A/B control.
   Overloaded words:
   - **"step"**: a musical step, a training step, and the recurrent `step()`
     decode.
   - **"padding"**: the hold-padded tail of a window, the scan's suffix
     padding, and the row end of burn-mamba.
   - **"latent"**: the start latents, and the removed VQ latent.
     `clean_decoded_latents` is a VQ-era name.
   - **"strip"** against burn's "take down".
   - **"copy"** and **"window"**.

   Also check each candidate against the two sibling glossaries before you
   coin a midi-gen term.
4. **Rules to adopt from the siblings:**
   - the `asd-ste100` prose rule for comments, rustdoc and markdown;
   - docs are small, describe the code as it is now, and are never a
     changelog. midi-gen's `CLAUDE.md` has much measured narrative (for
     example, "measured on HAR-036 …"), and BACKLOG is its evidence log;
   - a rename updates every doc in the same change, and a File Map line
     changes in the same change as its file;
   - the access allowlist and its hook (`.claude/access-approved.txt` in
     burn-mamba-example);
   - "ask before you write to the auto-memory";
   - a push rule;
   - a "Where to look" section and a "Notation" section (midi-gen has a
     shape-suffix naming convention).
5. **`scripts/check.sh`.** Should midi-gen get one? Its steps could be B's
   three zero-warning builds plus the tests, the host-path step with a
   `docs/box.tsv`, and the prose ratchet. Should it also get a CI workflow
   (the remote exists, but CUDA cannot run in CI)?
6. **BACKLOG.md and `.scratch/`.** Keep BACKLOG as the priority list and the
   evidence log (the rule from A)? Split its Open items into `.scratch/`
   tickets? Move its History decoder ring somewhere else?
7. **The auto-memory.** Prune the pre-refactor entries, or fold their
   durable facts into ADRs, the glossary or BACKLOG? Under the rule "ask
   first", the user approves each memory change.
8. **A `README.md`.** midi-gen has none. Should it get a short one, like
   burn-mamba-example's ticket 05?
9. **Code renames from the glossary** (burn-mamba-example ticket 02), and a
   prose sweep with `missing_docs` (ticket 04): are they in C, or a later
   spec?
10. **The `docs/agents/` files of A.** C may need to update them: for example,
    `code-review.md` pointing at the check script (as burn-mamba-example's
    does), and `domain.md` once `GLOSSARY.md` exists.

## 6. Suggested skills

- `mattpocock-skills:grill-with-docs`: start here. It loads
  `mattpocock-skills:grilling` and `mattpocock-skills:domain-modeling`. Write
  `GLOSSARY.md` and the ADRs during the grill, as burn-mamba-example did.
- `mattpocock-skills:writing-for-agents`: before you propose the new shape of
  `CLAUDE.md` or edit `docs/agents/`.
- `asd-ste100`: if the user adopts the sibling prose rule, load it before you
  write the spec, the tickets, `GLOSSARY.md` or the ADRs, and write them in
  its style.
- `mattpocock-skills:to-spec`, then `mattpocock-skills:to-tickets`: publish to
  `.scratch/docs-overhaul/` (`spec.md` and `issues/NN-<slug>.md`).
- `ask-matt`: if you need to re-check the flow.
