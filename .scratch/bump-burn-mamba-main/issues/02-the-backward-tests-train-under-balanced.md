# 02: The backward tests train under `Balanced`, and a cache carries across two windows

Status: ready-for-agent
Blocked by: 01
Spec: `.scratch/bump-burn-mamba-main/spec.md`

**What to build:** At the current pins, the tests that run a backward use the same checkpointing strategy as the training binary (`Balanced`: an autodiff device with gradient checkpointing). A new test trains two consecutive windows, and carries the cache from the first to the second the way the trainer does. No test does that today. This gate exists before the bump and must stay green across it (spec: Testing Decisions, seam 1).

## Acceptance criteria

### The `Balanced` device

- [ ] The memorize test of the training seam runs on an autodiff device with gradient checkpointing, as the binary builds its training device.
- [ ] The two backward tests of the regression seam (the backward into both shared alphabets, and the fully shared model) run on the same kind of device.
- [ ] Each of them passes with its existing assertions unchanged.

### The two-window carry

- [ ] A new test in the training seam trains two consecutive windows of one song on the `Balanced` device. Each window runs the regression forward, a backward and an AdamW step.
- [ ] The cache goes from the first window to the second through the carry that the trainer uses at these pins.
- [ ] The test checks that both losses are finite, that both backwards complete, and that the second window starts from the carried cache, not from a fresh one.
- [ ] The test uses the shared builders of the integration tests, and a song small enough to count by hand.

### Mutation checks

These tests check behaviour that exists, so they pass at their first run. Record each break and its result under `## Comments` as a **Mutation result** (`docs/agents/testing.md`), then undo the break.

- [ ] Build one input of a forward with `Tensor::from_inner`, so that it has no `Balanced` strategy. A test must panic with a strategy mismatch.
- [ ] Feed the second window the cache without the carry. Record what happens. The current burn pin does not have the consumed-tape panic (burn `68a92fdfc`), so this break may pass here. Ticket 04 repeats it under burn 0.22.1, where it must fail.

### Docs

- [ ] The training seam row of `docs/agents/testing.md` says that the backward tests run under `Balanced`, and names the two-window carry.

### Verification

- [ ] `cargo check --lib --tests --bins --features "check-inf,check-nan"`: zero warnings.
- [ ] `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`: all pass.
- [ ] `cargo build --release --features "backend-cuda,fusion"`: zero warnings. Build only, never run the binary.
- [ ] `cargo check --lib --bins --features dev-f16`: zero warnings.
- [ ] One commit on the current branch.

## Comments
