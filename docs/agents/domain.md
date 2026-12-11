# Domain Docs

How the engineering skills read the domain documentation of this repo when they explore the code.

## Before exploring, read these

- **`GLOSSARY.md`** at the repo root.
- **`../burn-mamba/GLOSSARY.md`**: it defines the terms of the blocks (plant, head, SSD path, rotation, …).
- **`../burn-stack/GLOSSARY.md`**: it defines the terms of the containers and the calls (block, layer, cache, step, prime, class latent, residual stream, …).
- **`docs/adr/`**: read the ADRs that touch the area of your work.
- **The module headers** describe the system as it is now. **`AGENTS.md`**, **`CODING_STANDARDS.md`** and **`docs/file-map.md`** give the rules and the file map. **`BACKLOG.md`** holds the open work, the measured evidence behind the decisions, and (§History) the decoder ring for old commits and memory files. Read the parts that touch your work, as you read the ADRs.

If `GLOSSARY.md` or `docs/adr/` does not exist, **continue silently**. Do not report that it is missing. Do not propose to create it in advance. The `/mattpocock-skills:domain-modeling` skill (through `/mattpocock-skills:grill-with-docs` and `/mattpocock-skills:improve-codebase-architecture`) creates these files when a term or a decision is resolved.

The two sibling glossaries describe the HEAD of their repos. The burn-mamba rev that `Cargo.toml` pins can be older, so the pinned API can use older names. Use the glossary terms in new prose. Keep each name of the pinned API as it is. The pin wins for what builds.

### Words that the sibling glossaries also define

`GLOSSARY.md` uses each sibling term with the sibling meaning. Where this repo needs another sense of a sibling word, the glossary gives it a qualified term. The bare word then goes on an `_Avoid_` line. Examples: **musical step** (not "step"), **lane tick** (not "row"), **output head** (not "head"), and **note gate** or **rim gate** (not "gate").

## Before you write autodiff code

Read `CODING_STANDARDS.md` and `../burn-stack/docs/burn/autodiff-semantics.md` before you strip, cast or detach a tensor, carry a cache, or freeze a parameter. The first gives the rules of this repo. The second gives the burn semantics under them.

## File structure

This repo is single-context. There is no `GLOSSARY-MAP.md`.

```
/
├── GLOSSARY.md
├── docs/adr/
│   └── 0001-<decision-slug>.md
└── src/
```

## Use the glossary's vocabulary

When your output names a domain concept, use the term that a glossary defines. This applies to issue titles, refactor proposals, hypotheses and test names. Do not change to a synonym that the glossary tells you to avoid.

If no glossary has the concept, that is a signal. Either you invent language that the project does not use (think again), or the glossary has a real gap (record it for `/mattpocock-skills:domain-modeling`).

## Flag ADR conflicts

If your output contradicts an ADR, say so explicitly. Do not silently override it:

> _Contradicts ADR-<NNNN> (<title>), but worth reopening because…_
