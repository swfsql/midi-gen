# Bump burn-mamba to its main, and burn to 0.22.1

Status: ready-for-agent

## Problem Statement

midi-gen pins burn-mamba to `a484504c`, which is 373 commits behind the main of
burn-mamba, and it pins burn to a git rev (`1893b608`). Since then:

- burn-mamba moved its general containers to burn-stack: the layer stack, the
  residual schemes, the gated MLP, the class latents and their cursors, the
  cache traversal and the learning-rate schedules. burn-mamba pins burn-stack
  and re-exports it.
- burn-mamba, burn-stack and burn fixed numerical defects on the paths that
  midi-gen trains: the `softplus` overflow, the f32 drift of the angle scan,
  and the RMS guard. Burn 0.22.1 has its own fixes.
- burn 0.22.1 changed the meaning of several autodiff names, and the gradient
  handling of midi-gen is built on those names. For example, `inner()` no
  longer panics on a plain tensor, and `from_inner` now resets the
  checkpointing strategy. midi-gen keeps workarounds for the old meanings, and
  its docs describe the old meanings. A commit that compiles at the new pins
  but keeps those workarounds and docs is wrong in its own right.
- The upstream crates added knobs and changed defaults: a rotation range of
  2.0, and a MIMO chunk length of 32 where midi-gen ran 96. A default that
  changes silently changes the model that a run trains.

The maintainer wants midi-gen on the new pins, with the fixes, with each
upstream value set on purpose, and with its gradient handling and its docs
correct under burn 0.22.1 from the bump commit on.

## Solution

Five commits, one ticket each:

1. `cargo update` at the current pins, with zero warnings.
2. The backward tests train under the `Balanced` checkpointing strategy, still
   at the current pins, plus a new test that carries the cache across two
   training windows.
3. A prefactor at the current pins: each upstream value that exists there is
   set explicitly, and the model config gets a chunk-length field, so that the
   parity tests cross chunk boundaries before the bump.
4. The bump. It moves the pins, ports the code, sets each new upstream value
   explicitly, turns the chunk-length field into the scan options, completes
   the gradient handling under burn 0.22.1, ports each test that it touches,
   and makes the docs true.
5. `cargo update` at the new pins, with zero warnings.

After the bump, each upstream config value that a production run uses is set
explicitly in the experiment config or where the model builds the layer stack.
Each test from before the bump still exists and passes. `CLAUDE.md` describes
the gradient handling in the words of the burn autodiff doc of burn-stack. No
training run gates this work: the tests and three builds are the gate.

## User Stories

1. As the maintainer, I want burn-mamba pinned to `1ad0fba5`, so that midi-gen trains on the blocks and the fixes that burn-mamba ships now.
2. As the maintainer, I want burn and burn-pack from crates.io `0.22.1`, so that midi-gen and burn-mamba resolve to one burn crate.
3. As the maintainer, I want burn-store removed if nothing uses it, and otherwise taken from crates.io `0.22.1`, so that the manifest holds no unused dependency.
4. As the maintainer, I want no direct burn-stack dependency, so that only the burn-mamba pin and the burn version must agree.
5. As the maintainer, I want the pins frozen for this spec, so that a later push to burn-mamba does not move the target during the build.
6. As the maintainer, I want `cargo update` at the current pins as its own commit, so that the crates.io changes stay apart from the port.
7. As the maintainer, I want `cargo update` at the new pins as its own commit, so that the new dependency tree also gets the newest compatible versions.
8. As the maintainer, I want each commit to build from git pins and crates.io only, with no local path dependency, so that a clean clone builds.
9. As the maintainer, I want zero compiler warnings at each commit, on the test build, on the CUDA release build and on the `dev-f16` build, so that a new warning shows at once.
10. As the maintainer, I want the two warnings that exist now fixed in the first commit, so that the bump starts from zero warnings.
11. As the maintainer, I want `unicode-width` kept only if a transitive version conflict needs it, and the commit to say which conflict, so that its `# conflicts` note stays true.
12. As the maintainer, I want the backward tests to train on a `Balanced` autodiff device before the bump, so that this gate exists at the old pins and runs on both sides of the bump.
13. As the maintainer, I want a test that carries the cache across two windows, each with a backward and an AdamW step, so that a strategy mismatch or a consumed graph tape in the carry shows in a test and not in a run.
14. As the maintainer, I want the bump commit to be correct under burn 0.22.1 by itself, code and docs, so that no commit in the history is wrong in its own right.
15. As the maintainer, I want each site that uses a burn name whose meaning changed checked against the new meaning in the bump commit, so that a name that compiles but means something else cannot pass.
16. As the implementing agent, I want a table of those names in this spec, so that I know which sites to check.
17. As the maintainer, I want each field of the Mamba-3 block config set explicitly in the experiment config, also the unchanged ones and the ones that the current settings ignore, so that a later default change upstream cannot change a run.
18. As the maintainer, I want the rotation range set to 2.0, so that midi-gen takes the new rotation range of burn-mamba on purpose.
19. As a reader of the experiment config, I want a short comment on each explicit value that says what it does or why, and never "default", so that I do not trust a default that can change.
20. As the maintainer, I want the scan options (the SSD path, the chunk length and the pathway) as a field of the model config, set in the experiment config, so that the model config file of each run records its chunk length.
21. As the maintainer, I want the chunk length set to 96, so that the training forward keeps the chunking that ALL-039 used.
22. As the maintainer, I want the layer-stack knobs that midi-gen does not use set explicitly to off where the model builds the stack, so that a default upstream cannot turn one on.
23. As the maintainer, I want the Multi-Gate Residuals helper to write the renamed offset field with the same ramp, so that the residual streams start as before.
24. As the maintainer, I want the new padding mask of the layer-stack forward set to none, so that the forward computes what it computed before.
25. As the maintainer, I want the tiny test configs to use a chunk length of 2, so that the parity tests cross chunk boundaries and the suffix padding of the scan.
26. As the maintainer, I want the cache carry between training windows done by the cache detach of burn-stack, so that the carry takes the cache down and lifts it back with its `Balanced` strategy.
27. As the maintainer, I want the cache helpers module of midi-gen kept, with the broadcast and blend helpers moved onto the cache traversal of burn-stack, so that their tests keep their meaning.
28. As the maintainer, I want each test that the bump touches ported and none deleted, so that each property that midi-gen pinned stays pinned.
29. As the maintainer, I want the conditional strip helper and the autodiff-flag plumbing of the loss deleted, so that the code holds no workaround for a panic that burn no longer raises.
30. As the maintainer, I want the tests of the strip helpers kept as pins of `inner()` (it takes an autodiff tensor down, and it does nothing to a plain tensor), so that midi-gen pins the burn behaviour that its take-downs now rely on.
31. As the maintainer, I want the "live burn bug" tests kept as pins of intended behaviour (int and bool tensors carry the autodiff context), so that the rule "take down before argmax or a comparison" keeps its pin.
32. As the maintainer, I want the constants of a training window (io, validity, loss weights, clock, drum mask) to enter the forward as plain tensors, with no `detach` on them, so that they cost no graph step and the code does what it says.
33. As the maintainer, I want the loss given to the loss metric as a plain tensor, so that the metric adds no tracked op after the backward.
34. As the maintainer, I want the result of a metric update checked, so that a metric error does not pass silently.
35. As the maintainer, I want the assert messages that say `into_data` is not allowed on autodiff corrected, so that each message gives the real reason: a forward-only decode must not run on autodiff.
36. As the maintainer, I want the rule "gradient-free work runs on plain tensors" kept, with the reason of the burn doc (an untracked op on autodiff still registers a graph step that only a backward frees), so that the rule rests on a true reason.
37. As a reader of `CLAUDE.md`, I want its autodiff section written in the words of the burn autodiff doc of burn-stack, with a pointer to that doc, so that midi-gen and its dependencies use one vocabulary.
38. As a reader of `CLAUDE.md`, I want each other statement that the bump makes false corrected, so that the docs describe the code at each commit.
39. As the maintainer of the later docs overhaul, I want no other restructure of `CLAUDE.md` in this spec, so that the overhaul starts from one known state.
40. As the maintainer, I want the test-seam doc updated where a seam changes, so that `/mattpocock-skills:to-spec` and `/mattpocock-skills:tdd` keep proposing the right seams.
41. As the maintainer, I want the CUDA release binary built (not run) at each commit, so that a CUDA compile or link failure shows before my next launch.
42. As the implementing agent, I want each ticket to state its verification, so that I run what the maintainer runs and nothing more.
43. As the maintainer, I want the double device configure under `dev-f16` filed as its own ticket outside this spec, so that this spec stays the bump.

## Implementation Decisions

### Dependencies

- burn-mamba: the git rev `1ad0fba5a6c1ad960ee368d3ac7c7e2b3e235e98` of
  `swfsql/burn-mamba` (its pushed main when this spec was written).
- burn and burn-pack: the crates.io release `0.22.1`, with the features they
  have now. burn-store follows the same rule if the first commit finds a use
  for it. Otherwise the first commit removes it.
- The commented git-rev line and the commented path line stay, in the layout of
  the manifest of burn-mamba.
- burn-stack: no direct dependency. burn-mamba pins burn-stack at
  `2f1fc06215ac4eebf2ff15ab347ac86d103849c2`. midi-gen reaches burn-stack items
  through the prelude of burn-mamba and its `burn_stack` re-export.
- `cargo tree` resolves exactly one burn (0.22.1), with and without
  `backend-cuda,fusion`.
- The feature names of midi-gen and their forwards stay the same. Each forward
  target still exists at the new burn-mamba rev.

### The port (forced by the compiler)

- The learning-rate schedules, the class cursors and `div_eps` come from the
  utils of burn-stack. The layer stack and its builder, the residual schemes
  (with the depth init bias), the gated MLP and the class latents come from the
  modules of burn-stack. Most of them are in the prelude.
- A stack of Mamba-3 layers keeps a vector of the one Mamba-3 cache type. The
  zero-cache constructor of the layer stack builds fresh caches.
- The SSD-path enum that carried the chunk length is replaced by the Mamba-3
  scan options (see Explicit values).
- The layer-stack forward takes a padding mask as a new last argument. midi-gen
  gives none. The hold-padded tail of a window already has zero weight in the
  loss, and no code reads the state after the last tick of a song.
- Renames: the rope fraction is the rotation fraction. The step of the
  Multi-Gate Residuals init-bias ramp is its offset. The warmup and total steps
  of the learning-rate schedule are training steps (the formula is the same).
- burn merged `AutodiffModule` into `Module`. `valid()` is a method of `Module`.
- `Metric::update` returns a `Result`. The trainer handles it with `expect`, as
  burn-mamba does.

### Explicit values

- **The Mamba-3 block config of the experiment config** sets every field:
  - The values of ALL-039 for the fields that existed then: `d_model` 384,
    `state_rank` 224, `expand` 1, `per_head_dim` 32, `ngroups` 1, `mimo_rank` 4,
    `a_floor` 1e-4, `dt_min` 1e-3, `dt_max` 0.1, `dt_init_floor` 1e-4,
    `dt_limit` (0, 10), `has_proj_bias` true, `has_outproj_norm` true,
    `rotation` `Complex2D`, `rotation_fraction` 1.0, `siso_specialization`
    true, `siso_specialization_decode` true. The two SISO fields have no
    effect at MIMO rank 4. Their comments say so.
  - `rotation_range` 2.0. This is the new value of burn-mamba, taken on
    purpose. The code before the bump behaved as 1.0.
  - The stock values of the new fields: `micro_steps` 1, `tap_pattern`
    `HorizontalCarryOver`, `gain` `Projected`, `kalman_kappa_init` 1e-2 (no
    effect under `Projected`, and its comment says so), `tropical` `None`,
    `untied` empty.
  - The removed learnable-init-state field goes.
- **The scan options** become a field of the model config (`IoArConfig`). The
  Mamba-3 scan options are a burn `Config`, so the field persists in the model
  config file of a run. The experiment config sets the `SerialRecalculated`
  SSD path, the chunk length 96 and the single-SSD pathway. The chunked
  forward of the model reads the field (the training windows and the
  teacher-forced span). The recurrent step and the prime do not chunk.
- **The layer-stack knobs that midi-gen does not use** are set explicitly to
  off at the builder call in the model: no virtual layers, no ignored first or
  last residual, no gradient horizon, no untied parameters. The class latents,
  the MLP and the residual scheme still come from the model config.
- **The Multi-Gate Residuals helper** of the model config writes the renamed
  offset field with the same ramp: the same depth-derived carry bias, and the
  same offset across the streams.
- **Test builders** keep only what each test needs, with one exception: the
  two tiny configs set the chunk length 2 (see Testing Decisions).
- A new model-config field needs a fresh run directory. Each run after the
  bump needs one in any case (see Further Notes).
- **The split with the prefactor.** Commit 3 sets, at the current pins, each
  value above whose field exists there, and each layer-stack knob that exists
  there. It adds a chunk-length field to the model config: the experiment
  config sets 96 (the value that the old optimum gave, so behaviour does not
  change), and the two tiny configs set 2. The old SSD-path type is not serde,
  so this field is a plain optional length. The bump then adds the new fields,
  applies the renames, and turns the chunk-length field into the scan options.

### Gradient handling under burn 0.22.1

These burn names kept their spelling but changed their meaning. The bump
commit checks each site of each name, and records each check under
`## Comments` of its ticket. The source is `docs/burn/autodiff-semantics.md` of
burn-stack at its pinned rev.

| Name | Meaning in burn 0.22.1 |
|---|---|
| `inner()` | An alias of `without_autodiff()`. It takes an autodiff tensor down, and it returns a plain tensor unchanged. It does not panic. |
| `from_inner` | An alias of `autodiff()`. It enables autodiff with the `Disabled` strategy, so it resets a `Balanced` tensor. |
| `x.no_grad()` on a tensor | Resolves to `Module::no_grad`, and does nothing. |
| `detach` | Starts a new lineage. The tensor stays on autodiff. |
| `set_require_grad(false)` | On a non-leaf, starts a new lineage, as `detach` does. |
| `valid()` | A method of `Module`. It removes autodiff and the strategies. |
| `Param::from_tensor` | On autodiff, a `Grad` leaf. On a plain device, the tensor does not change, and the parameter is active. |
| `to_device` | Keeps the autodiff context of the tensor. |
| int and bool tensors | Carry the autodiff context, by design. |

Decisions:

- The conditional strip helper, the autodiff flag that the loss captures for
  it, and the debug assert of a plain tensor go. A take-down is an
  unconditional `inner()`. midi-gen keeps the name `inner()`: it is not
  deprecated, and burn-stack uses it.
- The constants of a training window (io, validity, loss weights, clock, and
  the drum mask) are built on the plain device under the training device. They
  enter the tracked forward as constants. The `detach` calls on the loss
  targets and their sidecars go.
- The trainer gives the loss metric a plain loss.
- The cache carry between windows calls the cache detach of burn-stack. It
  takes the cache down and lifts it back with the strategy of its device. The
  midi-gen carry helper goes.
- The cache helpers module stays. The broadcast and blend helpers move onto the
  cache traversal (`zip_tensors`) of burn-stack, at their current names. The
  clone helper goes, because a vector of caches is `Clone`.
- These rules still hold, and they stay:
  - Gradient-free work (metrics, logged copies, sanity checks) runs on plain
    tensors. Only the forward, the loss and the cache carry stay on autodiff.
    The reason is the one of the burn doc: an untracked op on autodiff still
    registers a graph step, and only a backward frees it. A plain op costs no
    graph step.
  - A `Transaction` must be homogeneous. The burn doc does not say this.
  - Take a tensor down before an argmax or a comparison and a cast to float,
    because int and bool tensors carry the autodiff context.
  - The checkpoint renders and the song sweep run on `valid()`, and the trainer
    keeps the original training model.
  - The decode asserts stay. Their messages give the real reason.
- No `from_inner`, no `Tensor::no_grad()`, no `valid()` then `train()`, and no
  forward-only loop on the training model exist in midi-gen now. The bump adds
  none.

### Docs

- The autodiff section of `CLAUDE.md` is rewritten, short, in the words of the
  burn doc: plain and autodiff, take down and lift, tracked and untracked, the
  `Disabled` and `Balanced` strategies. It points at the burn doc of
  burn-stack for the semantics. It keeps the midi-gen rule and the
  `Transaction` fact. The "live burn bug" paragraph goes.
- The bump also corrects each other statement of `CLAUDE.md` that it makes
  false:
  - the Mamba-3 usage section (the scan options, the cache type, the cache
    carry);
  - the owner of the class latents, the cursors, the gated MLP and the
    Multi-Gate Residuals (burn-stack);
  - the File Map lines of the cache and device helpers;
  - the statement that burn-mamba is a path dependency (it is a git pin).
- The test-seam doc updates three rows: the training seam (the `Balanced`
  device, the two-window carry), the parity seam (the chunk length), and the
  burn behaviour pins (the new names of the pins).
- No other restructure of `CLAUDE.md`, and no rename of a midi-gen concept
  outside the autodiff words. The docs overhaul does those.

### Order of the commits

1. **`cargo update` at the current pins, with zero warnings.** It fixes the two
   warnings that exist now: the unused `burn-store`, and the unused
   `unicode-width` on the builds without CUDA.
2. **The backward tests train under `Balanced`.** The memorize test and the
   two backward tests of the regression seam use an autodiff device with
   gradient checkpointing. The new two-window carry test joins them. This
   commit is at the current pins.
3. **Each upstream value is explicit, at the current pins.** See "The split
   with the prefactor" under Explicit values.
4. **The bump.** Each decision above, except those of commits 1, 2, 3 and 5.
5. **`cargo update` at the new pins, with zero warnings.**

The maintainer runs one session at a time, so the tickets form one total
order: 01 to 05.

Each commit is on the current branch, and it passes the verification of
Testing Decisions.

## Testing Decisions

A good test checks external behaviour: what a forward, a backward or a decode
gives, not how a helper does it. Each expected value comes from a source
outside the code under test: a hand-derived formula of `CLAUDE.md` §Formulas,
a song small enough to count by hand, or the documented semantics of burn
0.22.1.

### Seams

There is no new seam. Three existing seams get stronger inputs, and one of
them gets a new test.

1. **Training windows and the run harness** (commit 2).
   - The memorize test and the two backward tests of the regression seam run
     on an autodiff device with gradient checkpointing (`Balanced`), as the
     binary trains.
   - New test: two consecutive windows, each with a backward and an AdamW step.
     The cache goes from the first window to the second through the carry that
     the trainer uses. Before the bump that carry is the midi-gen helper. After
     the bump it is the cache detach of burn-stack. The test stays green across
     the bump.
   - It catches a checkpointing-strategy mismatch (trap 2 of the burn doc) and
     a backward through a consumed graph tape (trap 11).
   - Prior art: the memorize test, and the test that only the first of the
     consecutive windows primes the start latents (it carries the caches, but
     runs no backward).
2. **Forward, step and prime parity** (commit 3, and commit 4 for the cache
   helpers).
   - The two tiny configs (the one of the model tests and the one of the
     integration tests) set the chunk length 2. The step-parity test (three
     ticks, no start latents) then spans two chunks, the second one with one
     padded position. The prime-parity test (three start latents and three
     ticks) spans three chunks. The parity tests and the chunked-span test
     cross chunk boundaries and the suffix padding of the scan.
   - The tests of the broadcast and blend helpers are ported to the new cache
     type.
3. **Burn behaviour pins** (commit 4).
   - The "live burn bug" tests become pins of intended behaviour: int and bool
     tensors carry the autodiff context, so a cast to float stays on autodiff.
   - The tests of the strip helpers become pins of `inner()`: it takes an
     autodiff tensor down, and it returns a plain tensor unchanged.

Each other test stays as it is, and it stays green.

### The tests that the bump touches

The bump ports each test that it touches, and deletes none. A test of a
deleted helper becomes a test of its replacement. A test that pinned an old
burn behaviour becomes a pin of the new one.

### A test that cannot fail first

The tests of commit 2 check the behaviour that exists, so they pass at their
first run. Per `docs/agents/testing.md`, break the code once for each, and
record the break under `## Comments`:

- The two-window carry: feed the second window the cache without the carry.
  Under burn 0.22.1 the test must fail: a backward through a consumed graph
  tape panics (burn `68a92fdfc`, #5645). That commit is not in the current
  burn pin, so commit 2 records what the break does at the current pins, and
  commit 4 repeats the break under 0.22.1, where it must fail.
- The `Balanced` device: build one input of the forward with `from_inner`, so
  that the input has the `Disabled` strategy. The test must panic with a
  strategy mismatch, at the current pins and after the bump.

The chunk length 2 of commit 3 has no midi-gen code to break: each set of scan
options gives the same values and gradients, so no test sees which chunk
length reaches the scan. It widens the inputs of the parity tests, at the old
pins and again after the bump. The model config file of a run records the
chunk length.

### Verification of each commit

The agent runs these, and each must give zero warnings:

- `cargo check --lib --tests --bins --features "check-inf,check-nan"`
- `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`
  (flex), which must pass
- `cargo build --release --features "backend-cuda,fusion"`. This is a build
  only. Never run the binary.
- `cargo check --lib --bins --features dev-f16`

No training run, no run gate and no render are part of the verification.

## Out of Scope

- The new mechanisms of burn-mamba and burn-stack: virtual layers, untied
  parameters, gradient horizons, class markers, captured steps, H-Nets,
  MambaProduct, gains, tropical registers, mixed rotations, micro-steps above 1.
- The new backend features of burn-mamba.
- A new default other than the rotation range. The chunk length stays 96.
- A migration of the run ALL-039: its model config, its training config and
  its model records do not load after the bump.
- The midi-gen helpers that burn-stack duplicates but that are not about
  gradients: the sanity guards and the dtype configure.
- A change of the crate version, of `cubecl.toml`, or of the feature names.
- The restructure of `CLAUDE.md`, a `GLOSSARY.md`, ADRs, and the vocabulary
  sweep outside the autodiff words. The docs overhaul does those.
- The double device configure under `dev-f16`. It is its own ticket:
  `.scratch/dev-f16-configure-once/issues/01-configure-each-device-once.md`.
- A training run.

## Further Notes

- **The last run.** ALL-039 ran at `bf1fdb9` (a clean tree) from 2026-08-20,
  and stopped at step 80231. Its code is the HEAD of this spec minus docs-only
  commits. No run compares with it in this spec.
- **Changes that the bump brings with no knob.** The `softplus` threshold (it
  overflowed above 88.7 in f32), the angle scan that reduces on the circle (the
  f32 drift grew with the call length), the RMS guard `√max(mean x², ε)`, and a
  `check_spec` assert at each forward and step. No change to the init of
  Mamba-3. A run after the bump also differs from ALL-039 through the rotation
  range 2.0.
- **The chunk length.** With no explicit chunk length, burn-mamba now gives
  `isqrt(state_rank · per_head_dim) / mimo_rank`, rounded up to a multiple of
  32 and clamped to `32..=512`. For midi-gen that is 32, where the old code
  gave 96. An explicit chunk length is rounded only to a multiple of
  `micro_steps`, so 2 stays 2.
- **The suffix padding of the scan.** The chunked forward pads the end of the
  sequence with positions that change nothing, up to a multiple of the chunk
  length. The glossary of burn-mamba has no term for it. Its §Padding names the
  row end, which the new padding mask of the layer-stack forward marks.
- **The records of ALL-039.** Its model config misses the new Mamba-3 fields,
  and its training config misses the renamed schedule fields. Its model record
  parses, but its paths say `mamba_block` where the new stack says `block`.
- **burn-stack moved on.** Its `origin/main` is two commits after the rev that
  burn-mamba pins. This spec does not pin it.
- **Old memory files.** The memory files about burn autodiff (for example,
  `burn-autodiff-device-api.md`) describe the old semantics. Update them only
  after the user approves the change.
