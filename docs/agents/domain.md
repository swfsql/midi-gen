# Domain Docs

How the engineering skills read the domain documentation of this repo when they explore the code.

## Before exploring, read these

- **`GLOSSARY.md`** at the repo root.
- **`../burn-mamba/GLOSSARY.md`**: it defines the terms of the blocks (plant, head, SSD path, rotation, …).
- **`../burn-stack/GLOSSARY.md`**: it defines the terms of the containers and the calls (block, layer, cache, step, prime, class latent, residual stream, …).
- **`docs/adr/`**: read the ADRs that touch the area of your work.
- **`CLAUDE.md`** describes the system as it is now. **`BACKLOG.md`** holds the open work, the measured evidence behind the decisions, and (§History) the decoder ring for old commits and memory files. Read the parts that touch your work, as you read the ADRs.

If `GLOSSARY.md` or `docs/adr/` does not exist, **continue silently**. Do not report that it is missing. Do not propose to create it in advance. The `/mattpocock-skills:domain-modeling` skill (through `/mattpocock-skills:grill-with-docs` and `/mattpocock-skills:improve-codebase-architecture`) creates these files when a term or a decision is resolved.

The two sibling glossaries describe the HEAD of their repos. The burn-mamba rev that `Cargo.toml` pins can be older, so the pinned API can use older names. Use the glossary terms in new prose. Keep each name of the pinned API as it is. The pin wins for what builds.

### Words with two senses

Some words have one sense in a sibling glossary and another sense in this repo:

- **step**: the recurrent call in burn-stack. A slice of musical time here.
- **row**: one sequence of a batch in burn-stack. One io tick of a lane here.
- **slot**: one entry of a fixed-size buffer in burn-stack. A lane slot or a change slot here.
- **head**: one recurrence of a plant in burn-mamba. An output head of the loss here.
- **gate**: the SiLU output gate `z` in burn-mamba. A note gate or a rim gate here.

Until `GLOSSARY.md` resolves one of these words, make its sense clear each time you use it.

## Before you write autodiff code

Read `CLAUDE.md` §Autodiff device discipline and `../burn-stack/docs/burn/autodiff-semantics.md` before you take down, cast or detach a tensor, carry a cache, or freeze a parameter. The first gives the rules of this repo. The second gives the burn semantics under them.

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
