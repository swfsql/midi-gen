# 02: The backward tests train under `Balanced`, and a cache carries across two windows

Status: resolved
Blocked by: 01
Spec: `.scratch/bump-burn-mamba-main/spec.md`

**What to build:** At the current pins, the tests that run a backward use the same checkpointing strategy as the training binary (`Balanced`: an autodiff device with gradient checkpointing). A new test trains two consecutive windows, and carries the cache from the first to the second the way the trainer does. No test does that today. This gate exists before the bump and must stay green across it (spec: Testing Decisions, seam 1).

## Acceptance criteria

### The `Balanced` device

- [x] The memorize test of the training seam runs on an autodiff device with gradient checkpointing, as the binary builds its training device.
- [x] The two backward tests of the regression seam (the backward into both shared alphabets, and the fully shared model) run on the same kind of device.
- [x] Each of them passes with its existing assertions unchanged.

### The two-window carry

- [x] A new test in the training seam trains two consecutive windows of one song on the `Balanced` device. Each window runs the regression forward, a backward and an AdamW step.
- [x] The cache goes from the first window to the second through the carry that the trainer uses at these pins.
- [x] The test checks that both losses are finite, that both backwards complete, and that the second window starts from the carried cache, not from a fresh one.
- [x] The test uses the shared builders of the integration tests, and a song small enough to count by hand.

### Mutation checks

These tests check behaviour that exists, so they pass at their first run. Record each break and its result under `## Comments` as a **Mutation result** (`docs/agents/testing.md`), then undo the break.

- [x] Build one input of a forward with `Tensor::from_inner`, so that it has no `Balanced` strategy. A test must panic with a strategy mismatch.
- [x] Feed the second window the cache without the carry. Record what happens. The current burn pin does not have the consumed-tape panic (burn `68a92fdfc`), so this break may pass here. Ticket 04 repeats it under burn 0.22.1, where it must fail.

### Docs

- [x] The training seam row of `docs/agents/testing.md` says that the backward tests run under `Balanced`, and names the two-window carry.

### Verification

- [x] `cargo check --lib --tests --bins --features "check-inf,check-nan"`: zero warnings.
- [x] `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`: all pass.
- [x] `cargo build --release --features "backend-cuda,fusion"`: zero warnings. Build only, never run the binary.
- [x] `cargo check --lib --bins --features dev-f16`: zero warnings.
- [x] One commit on the current branch.

## Comments

**2026-12-01, implementation.**

- `balanced_device()` in `src/integration/mod.rs` builds the device as `main.rs` builds the training device: `Device::default().autodiff().gradient_checkpointing()`. The memorize test (`training_step.rs`) and the two backward tests of `ar_regression.rs` use it. Their assertions did not change, and they pass. The other `autodiff()` tests (model, cli, loss and device tests) are outside this ticket and did not change.
- The new test is `integration::training_step::a_cache_carries_across_two_trained_windows`. The song is `chord_plus_single_song`, counted by hand: the lead-in (16 ticks), the strike step (3 ticks), the release step (3 ticks), and a closing step where nothing changes (1 tick), so 23 ticks. The test asserts this count. With `t = 12` the two windows are ticks 0..=11 and 11..=22, at the stride of the trainer, and they cover the song. The test does what the trainer does, in the same order: the forward, then the carry (`unset_grad_and_detach`), then the backward and the AdamW step (`GradientsParams::from_grads`). After each backward, `in_proj` must have a finite gradient. For the second window, the test also runs the same model from a fresh cache, as a measure only: on `model.valid()`, with its window and caches on the plain device, so it adds no graph to the autodiff device. The two losses must differ. The windows come from a new shared builder, `aligned_window_at` in `src/integration/mod.rs`. `aligned_window` now calls it, with no change in behaviour.
- **Mutation result 1 (the `Balanced` device).** In `the_model_memorizes_a_fixed_window_over_a_few_adamw_steps`, the window was built on the plain device and lifted with `Tensor::from_inner`. The test panicked in the forward: `Autodiff strategy mismatch: None vs Balanced. Tensors in the same operation must share a strategy.` Control: the same break on the old device (`Device::default().autodiff()`, no checkpointing) passed. So the old device did not catch it, and the `Balanced` device does. Undone.
- **Mutation result 2 (no carry).** In `a_cache_carries_across_two_trained_windows`, the second window got the cache straight from the forward of the first window. At these pins the test **fails**, at the backward of the second window: `called Option::unwrap() on a None value` in `burn-autodiff/src/checkpoint/base.rs:67` (`Checkpointer::topological_sort`, under the `Mul` backward). The checkpointer walks into the graph of the first window, which the first backward already freed. This is not the consumed-tape panic of burn `68a92fdfc`. It comes from the `Balanced` checkpointer. Control: the same break on the old device passed with no error. So at these pins, only the `Balanced` device catches a carry that keeps the graph. Run again after the fresh-cache measure moved to `valid()`, with the same result. Ticket 04 repeats the break under burn 0.22.1. Undone.
- **Mutation result 3 (extra: a carry that loses the strategy).** In `unset_grad_and_detach`, one cache tensor was taken down and lifted back with `Tensor::from_inner(t.inner())`. `a_cache_carries_across_two_trained_windows` failed in the second forward. The panic is not the strategy mismatch. It is the device check of `Add`: `The provided tensors are not on the same device`, with both devices printed as `Autodiff(Flex(Cpu))`. The strategy is part of the device, and the printout does not show it. Undone.
- **Mutation result 4 (extra: a fresh cache).** In `a_cache_carries_across_two_trained_windows`, the second window got a fresh cache in place of the carried one. The test failed at `window 1 must read the carried cache`. Run again after the fresh-cache measure moved to `valid()`: it still fails, and both losses are equal to the last bit (`14.681438`). So the plain forward and the autodiff forward give the same value, and the check is not vacuous. Undone.
- The training seam row of `docs/agents/testing.md` now lists the new test and the two backward tests of `ar_regression.rs`. Its Catches column names the `Balanced` device, `balanced_device`, and what the two-window test catches.
- **Follow-up for ticket 04.** `CLAUDE.md` §Tests (Hints) still says "`.autodiff()` for `backward` tests". The statement is not false, but the integration backward tests now use `balanced_device()`. The spec puts the `CLAUDE.md` edits in ticket 04, so this ticket does not change it.
- Verification: zero warnings on the check build, the CUDA release build (built, not run) and `dev-f16`. The flex suite passes, 280 tests (279 before, plus the new test).
