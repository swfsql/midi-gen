# 03: Every upstream value is explicit, at the current pins

Status: resolved
Blocked by: 02
Spec: `.scratch/bump-burn-mamba-main/spec.md`

**What to build:** A prefactor for the bump. At the current pins, the experiment config sets every upstream value that a production run uses and that exists at these pins, so a default can no longer decide one. The model config gets a chunk-length field. Production keeps the chunk length that it runs now, and the tiny test configs use a chunk length of 2, so the parity tests cross chunk boundaries under the old code too. No production behaviour changes (spec: Implementation Decisions, Explicit values, and "The split with the prefactor").

## Acceptance criteria

### The Mamba-3 block config

- [x] The block config of the experiment config sets every field of `Mamba3Config` that exists at the current burn-mamba pin, at the values of ALL-039 (spec: Explicit values). That includes the fields that it leaves at their default now (`a_floor`, `dt_min`, `dt_max`, `dt_init_floor`, the two SISO fields, the learnable init state).
- [x] Each value has a short comment that says what it does or why. No comment says "default". The SISO fields say that they have no effect at MIMO rank 4.

### The layer stack

- [x] Where the model builds its layer stack, each builder knob that exists at the current pin and that midi-gen does not use is set explicitly to off.

### The chunk length

- [x] The model config (`IoArConfig`) has a chunk-length field: an optional length. The old SSD-path type is not serde, so the field is the length alone.
- [x] The chunked forward of the model uses the `SerialRecalculated` SSD path with that length, in the training windows and in the teacher-forced span.
- [x] The experiment config sets 96, the value that the old optimum gave for the production block. A comment says so.
- [x] The tiny config of the model tests and the tiny config of the integration tests set 2.
- [x] The step-parity test (three ticks) now spans two chunks with one padded position, and the prime-parity test (three start latents and three ticks) spans three chunks. Each parity test and the chunked-span test pass with their tolerances unchanged.

### Docs

- [x] The parity seam row of `docs/agents/testing.md` says that the tiny configs use a chunk length of 2, so that the tests cross chunk boundaries.
- [x] `CLAUDE.md` §Mamba-3 usage names the chunk length as a model-config field.

### Verification

- [x] `cargo check --lib --tests --bins --features "check-inf,check-nan"`: zero warnings.
- [x] `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`: all pass.
- [x] `cargo build --release --features "backend-cuda,fusion"`: zero warnings. Build only, never run the binary.
- [x] `cargo check --lib --bins --features dev-f16`: zero warnings.
- [x] One commit on the current branch.

## Comments

**2026-12-02, implementation.**

- **The block config.** `block_config()` in `src/_main/config/auto_regressive/a.rs` sets all 18 fields of `Mamba3Config` at burn-mamba `a484504`. Each value is equal to `mamba_block` in `/shared/artifacts/ALL-039/ar-model_config.json`. The new explicit fields are `a_floor` 1e-4, `dt_min` 1e-3, `dt_max` 0.1, `dt_init_floor` 1e-4, `has_learnable_init_state` false, `siso_specialization` true and `siso_specialization_decode` true. The comment of `dt_init_floor` says that it has no effect here: the draw is log-uniform in `[dt_min, dt_max]`, and `dt_min` is above the floor.
- **The layer stack.** At this pin, `LayersBuilder` has three knobs that midi-gen does not use: `n_virtual_layers`, `ignore_first_residual` and `ignore_last_residual`. `IoArConfig::init` now sets them to `None`, `false` and `false`. Its other knobs (`class_latents`, `mlp`, `residuals`) still come from the model config. `GatedMlpConfig` (`multiple_of`, `has_proj_bias`) and the `MultiGate` residuals were already set completely.
- **The chunk length.** `IoArConfig::chunk_len: Option<usize>`, with the default `None`. `IoAr` carries the field, and `forward_with_caches`, the only `layers.forward` site, passes it as `Mamba3SsdPath::SerialRecalculated(chunk_len)`. Both the training windows and `generation::chunked_span` go through that site. `step` and `prime` do not chunk (`Layers::prime` runs the step cascade). The default is `None` and not a length, because no one length fits every block, and `None` keeps every config that does not set the field on the exact path from before this change. 96 is `isqrt(224 · 32) = 84`, rounded up to a multiple of 32, which is `Mamba3SsdPath::optimal_chunk_len` at this pin.
- **A deviation from the spec wording.** The spec says "with one exception: the two tiny configs set the chunk length 2". It also says "the parity tests and the chunked-span test cross chunk boundaries". But `generation::tests::a_chunked_span_answers_every_tick_exactly_as_stepping_would` does not use a tiny config. It builds an inline copy of `tiny_io_ar_config`. At the optimum (`isqrt(2 · 1)`, rounded up to 32), its 2 start latents and 5 input ticks fit in one chunk. So that test sets `.with_chunk_len(Some(2))` too: 7 positions, 4 chunks, and the last chunk is padded.
- **Persisted config.** `chunk_len` is a new field of `IoArConfig`. So from this commit on, a model config written before it (ALL-039 included) does not load (`CLAUDE.md` §Conventions). A run needs a fresh `name--NNN` dir. Each run after the bump needs one in any case.
- **Mutation result 1 (the field reaches the scan).** `tiny_config` set `Some(0)`. `step_matches_the_chunked_forward_tick_by_tick` panicked in the scan: `attempt to calculate the remainder with a divisor of zero`. Undone.
- **Mutation result 2 (the forward ignores the field).** `forward_with_caches` passed `SerialRecalculated(None)`. The whole suite **passed** (280). This is what the spec predicts: each chunk length gives the same values and gradients up to float rounding, so no test sees which chunk length reaches the scan. The chunk length 2 widens the inputs of the parity tests and does not pin the plumbing. Mutation 1 pins the plumbing. Undone.
- **Review.** `/mattpocock-skills:code-review` ran against `git diff HEAD`. The fixes are in this commit:
  - The doc comment of `block_config` said "default". It does not now.
  - The comments of `a_floor`, `dt_init_floor` and `has_proj_bias` are now exact.
  - Each "same values and gradients" claim now adds "up to float rounding".
  - `CLAUDE.md` now limits its claim to "no burn-mamba default decides the block or the layer stack": AdamW, `RmsNorm` and `Linear` still use burn defaults.
  - The doc of `chunk_len` says that an older model config does not load.

  Not changed:
  - The `None` default (see above).
  - No assert against `Some(0)`: the scan panics at once in any case, and an assert would add a knob test that this ticket does not ask for.
  - The inline copy of the tiny config in `generation/tests.rs`, which was there before.
- Verification, after the review fixes: zero warnings on the check build, the CUDA release build (built, not run) and `dev-f16`. The flex suite passes, 280 tests (the same count as before: this ticket adds no test).
