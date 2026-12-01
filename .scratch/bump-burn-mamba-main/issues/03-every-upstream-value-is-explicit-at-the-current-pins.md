# 03: Every upstream value is explicit, at the current pins

Status: ready-for-agent
Blocked by: 02
Spec: `.scratch/bump-burn-mamba-main/spec.md`

**What to build:** A prefactor for the bump. At the current pins, the experiment config sets every upstream value that a production run uses and that exists at these pins, so a default can no longer decide one. The model config gets a chunk-length field. Production keeps the chunk length that it runs now, and the tiny test configs use a chunk length of 2, so the parity tests cross chunk boundaries under the old code too. No production behaviour changes (spec: Implementation Decisions, Explicit values, and "The split with the prefactor").

## Acceptance criteria

### The Mamba-3 block config

- [ ] The block config of the experiment config sets every field of `Mamba3Config` that exists at the current burn-mamba pin, at the values of ALL-039 (spec: Explicit values). That includes the fields that it leaves at their default now (`a_floor`, `dt_min`, `dt_max`, `dt_init_floor`, the two SISO fields, the learnable init state).
- [ ] Each value has a short comment that says what it does or why. No comment says "default". The SISO fields say that they have no effect at MIMO rank 4.

### The layer stack

- [ ] Where the model builds its layer stack, each builder knob that exists at the current pin and that midi-gen does not use is set explicitly to off.

### The chunk length

- [ ] The model config (`IoArConfig`) has a chunk-length field: an optional length. The old SSD-path type is not serde, so the field is the length alone.
- [ ] The chunked forward of the model uses the `SerialRecalculated` SSD path with that length, in the training windows and in the teacher-forced span.
- [ ] The experiment config sets 96, the value that the old optimum gave for the production block. A comment says so.
- [ ] The tiny config of the model tests and the tiny config of the integration tests set 2.
- [ ] The step-parity test (three ticks) now spans two chunks with one padded position, and the prime-parity test (three start latents and three ticks) spans three chunks. Each parity test and the chunked-span test pass with their tolerances unchanged.

### Docs

- [ ] The parity seam row of `docs/agents/testing.md` says that the tiny configs use a chunk length of 2, so that the tests cross chunk boundaries.
- [ ] `CLAUDE.md` §Mamba-3 usage names the chunk length as a model-config field.

### Verification

- [ ] `cargo check --lib --tests --bins --features "check-inf,check-nan"`: zero warnings.
- [ ] `cargo test --lib --features "check-inf,check-nan" -- --test-threads=1`: all pass.
- [ ] `cargo build --release --features "backend-cuda,fusion"`: zero warnings. Build only, never run the binary.
- [ ] `cargo check --lib --bins --features dev-f16`: zero warnings.
- [ ] One commit on the current branch.

## Comments
