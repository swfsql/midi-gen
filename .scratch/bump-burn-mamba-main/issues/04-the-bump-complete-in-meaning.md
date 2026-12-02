# 04: The bump, complete in meaning

Status: resolved
Blocked by: 03
Spec: `.scratch/bump-burn-mamba-main/spec.md`

**What to build:** midi-gen builds against burn-mamba `1ad0fba5` and burn `0.22.1`, and this one commit is correct under burn 0.22.1 by itself: its code, its tests and its docs. Each new upstream value is set on purpose. The gradient handling has no workaround for an old burn meaning, and `CLAUDE.md` describes it in the words of the burn autodiff doc of burn-stack. Every test from before the bump still exists and passes. The spec gives each decision in full (Implementation Decisions). This is the largest ticket. The implementer can give the mechanical part of the port to subagents.

## Acceptance criteria

### Dependencies

- [x] burn-mamba is pinned to `1ad0fba5a6c1ad960ee368d3ac7c7e2b3e235e98`.
- [x] burn and burn-pack (and burn-store, if ticket 01 kept it) are the crates.io release `0.22.1`, with their current features. The commented git-rev and path lines stay, in the layout of the manifest of burn-mamba.
- [x] There is no direct burn-stack dependency. `cargo tree` resolves exactly one burn, with and without `backend-cuda,fusion`.
- [x] The feature names and their forwards do not change.

### The port

- [x] The items that moved to burn-stack come through the prelude of burn-mamba or its `burn_stack` re-export.
- [x] The caches of the stack are a vector of the one Mamba-3 cache type. Fresh caches come from the zero-cache constructor of the layer stack.
- [x] The layer-stack forward gets no padding mask.
- [x] The renames are applied: the rotation fraction, the offset of the Multi-Gate Residuals ramp, and the training steps of the learning-rate schedule.
- [x] `valid()` is called as a method of `Module`. The result of each `Metric::update` is checked with `expect`.

### Explicit values

- [x] The block config of the experiment config sets the new `Mamba3Config` fields: `rotation_range` 2.0 (taken on purpose, and its comment says that the code before the bump behaved as 1.0), `micro_steps` 1, `tap_pattern` `HorizontalCarryOver`, `gain` `Projected`, `kalman_kappa_init` 1e-2 (no effect under `Projected`), `tropical` `None`, `untied` empty. The removed learnable-init-state field goes.
- [x] The chunk-length field of ticket 03 becomes the Mamba-3 scan options: the experiment config sets `SerialRecalculated`, the chunk length 96 and the single-SSD pathway. The two tiny configs keep the chunk length 2.
- [x] The new layer-stack knobs that midi-gen does not use are set explicitly to off where the model builds the stack.
- [x] The Multi-Gate Residuals helper writes the renamed offset field with the same ramp.

### Gradient handling under burn 0.22.1

- [x] Each site that uses a name of the table in the spec (Gradient handling under burn 0.22.1) is checked against its new meaning. `## Comments` lists each site and its result.
- [x] The conditional strip helper, the autodiff flag that the loss captures for it, and the debug assert of a plain tensor are deleted. A take-down is an unconditional `inner()`.
- [x] The constants of a training window (io, validity, loss weights, clock, drum mask) are built on the plain device under the training device. The `detach` calls on the loss targets and their sidecars are deleted.
- [x] The trainer gives the loss metric a plain loss.
- [x] The cache carry between windows calls the cache detach of burn-stack. The midi-gen carry helper is deleted.
- [x] The cache helpers module stays. The broadcast and blend helpers keep their names and run on the cache traversal (`zip_tensors`) of burn-stack. The clone helper is deleted, because a vector of caches is `Clone`.
- [x] The decode assert messages give the real reason: a forward-only decode must not run on autodiff.

### Tests

- [x] No test is deleted. A test of a deleted helper becomes a test of its replacement. A test that pinned an old burn behaviour becomes a pin of the new one.
- [x] The "live burn bug" tests become pins of intended behaviour (int and bool tensors carry the autodiff context, so a cast to float stays on autodiff), with names that say so.
- [x] The tests of the strip helpers become pins of `inner()`: it takes an autodiff tensor down, and it returns a plain tensor unchanged.
- [x] The tests of the broadcast and blend helpers run on the new cache type, with the same expected values.
- [x] The two-window carry test of ticket 02 passes, now through the cache detach of burn-stack.
- [x] **Mutation result:** feed the second window the cache without the carry. Under burn 0.22.1 the test must fail (a backward through a consumed graph tape). Record it under `## Comments`, then undo it.

### Docs

- [x] The autodiff section of `CLAUDE.md` is rewritten, short, in the words of the burn doc of burn-stack (plain and autodiff, take down and lift, tracked and untracked, the `Disabled` and `Balanced` strategies), with a pointer to that doc. It keeps the midi-gen rule (gradient-free work runs on plain tensors, with the reason of the doc) and the `Transaction` fact. The "live burn bug" paragraph is gone.
- [x] Each other statement of `CLAUDE.md` that the bump makes false is corrected: the Mamba-3 usage section (scan options, cache type, cache carry), the owner of the class latents, the cursors, the gated MLP and the Multi-Gate Residuals (burn-stack), the File Map lines of the cache and device helpers, and the statement that burn-mamba is a path dependency.
- [x] The doc comments that name an old burn meaning are corrected (for example, the ones that call the int and bool context a bug).
- [x] `docs/agents/testing.md`: the burn behaviour pins row names the new pins.
- [x] No other restructure of `CLAUDE.md`, and no rename of a midi-gen concept outside the autodiff words.

### Verification

- [x] `cargo check --lib --tests --bins --features "check-inf,check-nan"`: zero warnings.
- [x] `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`: all pass.
- [x] `cargo build --release --features "backend-cuda,fusion"`: zero warnings. Build only, never run the binary.
- [x] `cargo check --lib --bins --features dev-f16`: zero warnings.
- [x] One commit on the current branch.

## Comments

**2026-12-02, implementation.**

- **Dependencies.** burn-mamba is pinned to `1ad0fba5`. burn and burn-pack are crates.io `0.22.1`, with their features unchanged. Each `[dependencies.burn*]` table keeps its commented git-rev and path lines, in burn-mamba's three groups ("For the main branch", "For a burn git revision", "For local development"). The burn-pack comment no longer names the removed ẑ disk cache: only the cli tests read a record through it. There is no direct burn-stack dependency, and the feature names and their forwards are unchanged. With and without `backend-cuda,fusion`, `cargo tree` resolves one `burn v0.22.1`, `cargo tree -d` lists no duplicated `burn*` crate, and burn-stack comes only through burn-mamba (`2f1fc062`). The lock's pliron family is consistent (0.19), so the ticket-01 split did not recur.
- **The port.**
  - `ClassCursors`, the LR schedules and `div_eps` come from `burn_mamba::burn_stack::utils`. `cache_detach` and `TensorZip` come from `burn_mamba::burn_stack::modules`. The layer stack, `GatedMlpConfig`, `ClassLatent`, `Residuals` and the MGR config come from the prelude.
  - The caches are `Vec<Mamba3Cache>`, from `Layers::zero_caches` (in the trainer, both generation sites and the test builders).
  - The stack forward gets the scan options and `None` for the padding mask.
  - The renames applied are `rotation_fraction`, `init_bias_offset`, and `warmup_training_steps` (with `total_training_steps`).
  - `valid()` is called as a `Module` method: both `AutodiffModule` imports are gone. Both `Metric::update` results are checked with `expect`.
- **Explicit values.**
  - `block_config()` sets `micro_steps` 1, `tap_pattern` `HorizontalCarryOver`, `gain` `Projected`, `kalman_kappa_init` 1e-2 (its comment says that `Projected` ignores it), `tropical` `None`, `untied` empty, and `rotation_range` 2.0. The `rotation_range` comment says that the code before the bump behaved as 1.0. `has_learnable_init_state` is gone.
  - `IoArConfig::chunk_len` became `IoArConfig::scan_options: Mamba3ScanOptions`. The config default is `SerialRecalculated` with no chunk length. The experiment config sets `SerialRecalculated`, 96 and `SingleSsd`, and both tiny configs set 2. The inline tiny config of `generation/tests.rs` also sets 2, as in ticket 03.
  - `IoAr` carries the scan options as a `#[module(skip)]` field: a config, with no param and no record.
  - The builder also sets `with_grad_horizon(None)` and `with_untied(Vec::new())`.
  - `with_multi_gate_streams` writes `init_bias_offset` with the same ramp. burn-stack's formula (`init_bias + i · init_bias_offset`) is the old one under a new name.
- **Persisted config (no old run loads).** `IoArConfig` renames `chunk_len` to `scan_options`, and `mamba_block` gains the new `Mamba3Config` fields and loses `has_learnable_init_state`. The LR schedule inside `TrainingConfig.run.lr` renames its step fields. So the model and training configs of ALL-039, and of every earlier run, no longer load (CLAUDE.md §Conventions). A run after the bump needs a fresh `name--NNN` dir, as the spec says.
- **The gradient handling.**
  - `strip_if`, `debug_assert_inner`, the `is_ad` flag and its plumbing through the five head units are deleted. Each take-down is an unconditional `inner()`.
  - The trainer builds the window's io, validity, loss weight and clock on `inference_device`, the plain device under `train_device`. `forward_regression` builds the drum mask on `logits.device().inner()`. The `detach` calls on the loss targets, on `valid_mask` and `loss_weight`, and on `condition_logits`' selector are gone.
  - The loss metric gets `loss.clone().inner()`.
  - The carry is `cache_detach`. `unset_grad_and_detach` and `clone_caches` are deleted.
  - `broadcast_batch` and `blend_caches` keep their names and run on `zip_tensors`. They now also reach the tap FIFO, which the old hand-written lists never knew.
  - The three decode asserts (`sampling` ×2, `generation::decode_tick_heads`) now say that a forward-only decode must not run on autodiff (no backward frees its graph steps), and point at `model.valid()`.
- **Site audit: each name of the spec's table, at each site, under its burn 0.22.1 meaning.**
  - `inner()` (tensor):
    - The five head loss copies, `valid_m`, `drum_mask_m`, the `logits` and `targets` metric copies (`regression.rs`).
    - The two gate-mean copies (`model/mod.rs`).
    - `StepMetrics::read` and the `LossInput` (`trainer.rs`).
    - Two log reads in `training_step.rs`.

    Each site is a take-down that also runs on plain tensors (the plain-model tests). There it is now a no-op, where the old `inner()` panicked, which is the reason `strip_if` existed. **OK.**
  - `inner()` (device): `train_device.clone().inner()` (`inference_device`), `logits.device().inner()` (drum mask), and `device.clone().inner()` in the tests. A device `inner()` is idempotent and gives the plain device on the same hardware. **OK.**
  - `from_inner`: no site, before or after. burn-stack's `lift` (inside `cache_detach`) restores the device's strategy. **OK.**
  - `x.no_grad()` on a tensor: no site. **OK.**
  - `detach`: four sites before (the cache carry, the loss targets, `valid_mask`/`loss_weight`, and the `condition_logits` selector). Under 0.22.1 each of them left the tensor on autodiff, so the constants still cost graph steps. All are deleted (see above). **Fixed.**
  - `set_require_grad(false)`: one site, the cache carry, on non-leaves. That is a new lineage, as `detach` gives. It is deleted with `unset_grad_and_detach`. **Fixed.**
  - `valid()`: `run_checkpoint` (`let valid = model.valid()` feeds both renders, and the trainer goes on with the original `model`; nothing calls `train()`), and the fresh-cache measure in `a_cache_carries_across_two_trained_windows`. `valid()` removes autodiff and the strategies, which these forward-only uses want. **OK.**
  - `Param::from_tensor`: `ChainCond::init` (basis, bias), `TiedOut::init` (bias, scale), the path-gate bias and copy scale, and the veto bias (`model/mod.rs`), plus two test overrides on plain devices (`model/tests.rs`). Each wraps a fresh tensor that is made on the model's device. On autodiff it becomes a `Grad` leaf, as before. On a plain device the tensor is unchanged and the parameter active. No frozen parameter exists. **OK.**
  - `to_device`: `ChainCond::table` moves `bias.expand(..)` onto `self.octave_cond.bias.device()`, the param's own device, so source and target already share the context. Only `cond_tables` reaches it, on `model.valid()` in generation. **OK.**
  - int and bool tensors: every argmax or comparison that a float cast follows runs on a plain copy. These are the metric helpers in `loss/mod.rs` and `regression.rs` (on the `_m` copies), `changed_tick_mask` (now plain also on the loss side, from the plain targets), and the decode (plain on `valid()`). Pinned by `int_and_bool_carry_the_autodiff_context`. **OK.**
- **Tests.** 281 pass. 280 existed before, none is deleted, and one is new.
  - `utils::device::tests`: the two `strip_if` tests became `inner_takes_an_autodiff_tensor_down` and `inner_returns_a_plain_tensor_unchanged`. `debug_assert_inner_accepts_a_plain_tensor` became `a_transaction_of_plain_tensors_reads_back_in_order`, because the helper's one job was to guard the homogeneity of the trainer's `Transaction`. The new test is `a_transaction_that_mixes_plain_and_autodiff_panics` (`should_panic(expected = "Tensor is on the wrong backend")`, the panic of burn-dispatch's `tr_execute`, which dispatches on the first tensor). It pins the fact that `CLAUDE.md` keeps beside the burn doc.
  - `loss::tests::autodiff_implicit_recast` became `int_and_bool_carry_the_autodiff_context`, with five tests whose names state the intended behaviour. Their assertions are the same.
  - The cache tests build their caches from a tiny block's `zero_cache`, with the same expected values. The first blend test also checks the tap FIFO.
  - `model::tests` (`debug_assert_inner` on a metric) now uses a real `assert!(!…is_autodiff())`.
  - `ar_caches` and the model-test `caches` take the model, because zero caches come from the layer stack.
  - **A deviation:** the memorize test, the two-window carry test and the two backward tests of `ar_regression.rs` now build their windows plain (`device.clone().inner()`), as the trainer now does. The model and caches stay on `balanced_device()`. Their assertions did not change.
- **Mutation result (no carry, burn 0.22.1).** In `a_cache_carries_across_two_trained_windows`, `caches = cache_detach(caches_)` became `caches = caches_`. The test **fails** at the second backward: `Cannot run backward: graph tape has already been consumed at NodeId(196). Burn does not support retain_graph.` (burn-autodiff 0.22.1 `runtime/server.rs:74`). This is the consumed-tape panic that the spec predicts, where ticket 02 saw the `Balanced` checkpointer's `unwrap` on `None` at the old pin. Undone.
- **Mutation result (the `Balanced` device, burn 0.22.1).** The spec asks for this break "at the current pins and after the bump". In `the_model_memorizes_a_fixed_window_over_a_few_adamw_steps`, the plain window was lifted with `Tensor::from_inner`. That is the one forward input that is built outside the model and the caches now, and the lift gives it the `Disabled` strategy. The test **panics** in the forward: `Gradient checkpointing strategy mismatch: Disabled vs Balanced. Tensors in the same operation must share a strategy.` (burn-dispatch 0.22.1 `tensor.rs:230`). Undone.
- **Docs.**
  - `CLAUDE.md` §Autodiff device discipline is rewritten in the burn doc's words (plain/autodiff, take down/lift, tracked/untracked, `Disabled`/`Balanced`). It points at `../burn-stack/docs/burn/autodiff-semantics.md`, and it keeps the rule with the doc's reason, the int/bool rule and the `Transaction` fact. The "live burn bug" paragraph is gone.
  - Also corrected: the intro (git pin, burn-stack), the File Map lines of `cache` and `device`, the bootstrap's latent owner, §Mamba-3 usage (scan options, `rotation_range`, no padding mask, `Vec<Mamba3Cache>`, `zero_caches`, `cache_detach`), the owners of the MLP, the MGR and the cursors, and the Tests hint (`balanced_device()`, plain windows; the ticket-02 follow-up).
  - `docs/agents/testing.md`: the burn behaviour pins row names the new pins, and the training row says that the windows are plain and that the carry is `cache_detach`.
  - Doc comments that named `strip_if` or "stripped" copies (`loss/mod.rs`, `trainer.rs`, `regression.rs`) and burn-mamba as the owner of the MLP, the MGR or `prime` (`model/mod.rs`, `model/tests.rs`) are corrected.
- **Review.** `/mattpocock-skills:code-review` ran against `git diff 253febf` (Standards and Spec axes). The fixes are in this commit:
  - Spec: the `Balanced` mutation had not been repeated after the bump. It is now (above).
  - Standards: `CLAUDE.md` keeps the spec's rule that sanity checks run on plain tensors, but `utils::sanity::{sanity, sanity_nan}` queried the tensor as given, which is autodiff in training (under `check-nan`/`check-inf`). They now check a plain copy (`t.clone().inner()`).
  - Standards: the doc of `regression_loss` said that the splits run "on both topologies (autodiff for the loss terms …)". It now says that only the logits are autodiff, beside plain targets.
  - Standards: `docs/agents/domain.md` said "strip" a tensor. It now says "take down".

  Not changed:
  - "Take down" is the burn doc's own phrase (§10, "Take its inputs down with `without_autodiff()`"), so `CLAUDE.md` keeps crediting it to the doc.
  - "inner backend" stays in doc comments: the burn doc uses the term too, and it is true under 0.22.1.
  - These judgement calls are left for the docs overhaul or later: renaming `Env::inference_device` (it also renders the samples), a shared const for the three decode-assert messages, the two thin `caches`/`ar_caches` test builders (they keep the builders' names), and the separate `drum_mask_m` (the `_m` convention keeps the metric inputs independent of the caller).
- **Verification.** Zero warnings on `cargo check --lib --tests --bins --features "check-inf,check-nan"` and on `cargo check --lib --bins --features dev-f16`. `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`: 281 passed. `cargo build --release --features "backend-cuda,fusion"`: zero warnings (built, not run). All of these ran again after the review fixes.
