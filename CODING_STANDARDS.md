# Coding standards

Review standards for `midi-gen`. Mechanical checks (warnings across flex,
`dev-f16` and CUDA feature sets, doc links, host paths, banned APIs
(`Tensor::from_inner`, `try_to_vec`), STE-100 lint and flex tests) run in
`scripts/check.sh`.

## Code

- Keep every commit self-contained so its code, tests and docs agree.
- Port every test. Never delete one unless its subject goes, and name any
  deleted test in the commit message.
- Set every upstream value explicitly, with a comment explaining why. The
  experiment config sets every `Mamba3Config` field, and the model disables
  unused `LayersBuilder` knobs.
- **Config fields:** Burn's `Config` derive drops field attributes, so every
  field is mandatory in persisted JSON (`#[config(default = …)]` feeds only the
  builder). Make the default of a new field the new behavior. Expose each new
  mechanism as an A/B knob and set its control in the experiment config.
- `TrainingConfig::slice` is the source of truth for the slice layout, and
  `ar_launch` copies it.
- Document every new public item.
- Run tests on flex only. Never add a `backend-*` feature to a test run, and
  never start training from a test.
- Do not run `cargo fmt`. Edit files with Edit and Write tools only.

## Autodiff rules

Read `../burn-stack/docs/burn/autodiff-semantics.md` before writing autodiff
code.

- Run gradient-free work on plain tensors. Only model forward, loss terms of
  `backward` and cache carry stay autodiff (with `Balanced` checkpointing).
- Read metrics, logged copies and sanity checks from the plain copy returned by
  `inner()`.
- Build training window constants plain, and carry caches across windows with
  burn-stack's `cache_detach`.
- Run forward-only work (renders, rollouts) on `model.valid()`. Keep the
  training model intact, because `valid()` then `train()` lifts parameters with
  `Disabled`, as does `Tensor::from_inner`. Never call `Tensor::from_inner`.
- Call `inner()` before `argmax` or before any comparison followed by a float
  cast, because int and bool tensors carry the autodiff context.
- Register only plain tensors in a `Transaction`.

## Docs and prose

- Load the `asd-ste100` skill before writing code comments, rustdoc or Markdown.
  Keep panic, log and error strings Strict.
- Write every path relative to the repo or as a placeholder
  (`<artifacts>/<name>--NNN`).
- Use the terms of `GLOSSARY.md`, `../burn-mamba/GLOSSARY.md` and
  `../burn-stack/GLOSSARY.md`. `_Avoid_` applies to our own words. A doc can use
  a source word in quotes or backticks when citing that source.
- Describe the code as it works now. Delete changelog prose where you find it
  (`BACKLOG.md` is the one exception as the evidence log).
- Update `docs/file-map.md` in the same change that adds, deletes or renames a
  listed file.
- Add new domain terms to `GLOSSARY.md` through
  `/mattpocock-skills:domain-modeling`, trade-offs to `docs/adr/`, mechanisms
  and math to module headers, and measurements to `BACKLOG.md`.
- Keep names and docs in sync in the same change across comments, messages,
  `GLOSSARY.md`, ADRs, `docs/agents/`, `BACKLOG.md` and script headers. Freeze
  TensorBoard tags, CLI flags and artifact file names so new runs compare with
  old runs.
- Note in both the ticket and the commit message whenever a persisted config or
  parameter change requires a fresh `<artifacts>/<name>--NNN` directory.
