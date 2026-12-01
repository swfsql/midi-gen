# 04: The bump, complete in meaning

Status: ready-for-agent
Blocked by: 03
Spec: `.scratch/bump-burn-mamba-main/spec.md`

**What to build:** midi-gen builds against burn-mamba `1ad0fba5` and burn `0.22.1`, and this one commit is correct under burn 0.22.1 by itself: its code, its tests and its docs. Each new upstream value is set on purpose. The gradient handling has no workaround for an old burn meaning, and `CLAUDE.md` describes it in the words of the burn autodiff doc of burn-stack. Every test from before the bump still exists and passes. The spec gives each decision in full (Implementation Decisions). This is the largest ticket. The implementer can give the mechanical part of the port to subagents.

## Acceptance criteria

### Dependencies

- [ ] burn-mamba is pinned to `1ad0fba5a6c1ad960ee368d3ac7c7e2b3e235e98`.
- [ ] burn and burn-pack (and burn-store, if ticket 01 kept it) are the crates.io release `0.22.1`, with their current features. The commented git-rev and path lines stay, in the layout of the manifest of burn-mamba.
- [ ] There is no direct burn-stack dependency. `cargo tree` resolves exactly one burn, with and without `backend-cuda,fusion`.
- [ ] The feature names and their forwards do not change.

### The port

- [ ] The items that moved to burn-stack come through the prelude of burn-mamba or its `burn_stack` re-export.
- [ ] The caches of the stack are a vector of the one Mamba-3 cache type. Fresh caches come from the zero-cache constructor of the layer stack.
- [ ] The layer-stack forward gets no padding mask.
- [ ] The renames are applied: the rotation fraction, the offset of the Multi-Gate Residuals ramp, and the training steps of the learning-rate schedule.
- [ ] `valid()` is called as a method of `Module`. The result of each `Metric::update` is checked with `expect`.

### Explicit values

- [ ] The block config of the experiment config sets the new `Mamba3Config` fields: `rotation_range` 2.0 (taken on purpose, and its comment says that the code before the bump behaved as 1.0), `micro_steps` 1, `tap_pattern` `HorizontalCarryOver`, `gain` `Projected`, `kalman_kappa_init` 1e-2 (no effect under `Projected`), `tropical` `None`, `untied` empty. The removed learnable-init-state field goes.
- [ ] The chunk-length field of ticket 03 becomes the Mamba-3 scan options: the experiment config sets `SerialRecalculated`, the chunk length 96 and the single-SSD pathway. The two tiny configs keep the chunk length 2.
- [ ] The new layer-stack knobs that midi-gen does not use are set explicitly to off where the model builds the stack.
- [ ] The Multi-Gate Residuals helper writes the renamed offset field with the same ramp.

### Gradient handling under burn 0.22.1

- [ ] Each site that uses a name of the table in the spec (Gradient handling under burn 0.22.1) is checked against its new meaning. `## Comments` lists each site and its result.
- [ ] The conditional strip helper, the autodiff flag that the loss captures for it, and the debug assert of a plain tensor are deleted. A take-down is an unconditional `inner()`.
- [ ] The constants of a training window (io, validity, loss weights, clock, drum mask) are built on the plain device under the training device. The `detach` calls on the loss targets and their sidecars are deleted.
- [ ] The trainer gives the loss metric a plain loss.
- [ ] The cache carry between windows calls the cache detach of burn-stack. The midi-gen carry helper is deleted.
- [ ] The cache helpers module stays. The broadcast and blend helpers keep their names and run on the cache traversal (`zip_tensors`) of burn-stack. The clone helper is deleted, because a vector of caches is `Clone`.
- [ ] The decode assert messages give the real reason: a forward-only decode must not run on autodiff.

### Tests

- [ ] No test is deleted. A test of a deleted helper becomes a test of its replacement. A test that pinned an old burn behaviour becomes a pin of the new one.
- [ ] The "live burn bug" tests become pins of intended behaviour (int and bool tensors carry the autodiff context, so a cast to float stays on autodiff), with names that say so.
- [ ] The tests of the strip helpers become pins of `inner()`: it takes an autodiff tensor down, and it returns a plain tensor unchanged.
- [ ] The tests of the broadcast and blend helpers run on the new cache type, with the same expected values.
- [ ] The two-window carry test of ticket 02 passes, now through the cache detach of burn-stack.
- [ ] **Mutation result:** feed the second window the cache without the carry. Under burn 0.22.1 the test must fail (a backward through a consumed graph tape). Record it under `## Comments`, then undo it.

### Docs

- [ ] The autodiff section of `CLAUDE.md` is rewritten, short, in the words of the burn doc of burn-stack (plain and autodiff, take down and lift, tracked and untracked, the `Disabled` and `Balanced` strategies), with a pointer to that doc. It keeps the midi-gen rule (gradient-free work runs on plain tensors, with the reason of the doc) and the `Transaction` fact. The "live burn bug" paragraph is gone.
- [ ] Each other statement of `CLAUDE.md` that the bump makes false is corrected: the Mamba-3 usage section (scan options, cache type, cache carry), the owner of the class latents, the cursors, the gated MLP and the Multi-Gate Residuals (burn-stack), the File Map lines of the cache and device helpers, and the statement that burn-mamba is a path dependency.
- [ ] The doc comments that name an old burn meaning are corrected (for example, the ones that call the int and bool context a bug).
- [ ] `docs/agents/testing.md`: the burn behaviour pins row names the new pins.
- [ ] No other restructure of `CLAUDE.md`, and no rename of a midi-gen concept outside the autodiff words.

### Verification

- [ ] `cargo check --lib --tests --bins --features "check-inf,check-nan"`: zero warnings.
- [ ] `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`: all pass.
- [ ] `cargo build --release --features "backend-cuda,fusion"`: zero warnings. Build only, never run the binary.
- [ ] `cargo check --lib --bins --features dev-f16`: zero warnings.
- [ ] One commit on the current branch.

## Comments
