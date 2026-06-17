# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

A Rust application that **generates MIDI songs with a Mamba-3 SSM**. It is a two-stage
model: a VQ-VAE compresses each quantized MIDI tick into a latent code, and an
autoregressive Mamba-3 predicts the next latent. Both stages use the SSM core from the
sibling crate [`burn-mamba`](../burn-mamba/CLAUDE.md) (a **path dependency** at
`../burn-mamba`) on top of the [Burn](https://github.com/tracel-ai/burn/) framework.
RuneScape `.mid` files are the current test corpus (`MIDI_FILES_PATTERN` in `lib.rs`,
`/shared/data/runescape/*.mid`).

## Check Command

```bash
# default features = flex (CPU) backend
cargo check
```

- **Manual runs**: Runs are slow and are always be executed by the user.
- **No test suite exists** (no `#[test]`); `cargo test` runs nothing meaningful.
- **Backend**: Burn's Dispatch architecture picks the backend at runtime from the
  enabled `backend-*` feature (`Device::default()`, honouring `BURN_DEVICE`). 
  CUDA has priority if enabled, and flex/CPU is always available as a fallback.
- `default = ["burn-mamba/mamba3", "autodiff"]`. `dev-f16` switches precision to fp16
  (see `utils/device.rs`); `release` profile keeps `overflow-checks`/`debug-assertions`
  on (temporary testing setting).
- `.cargo/config.toml` uses clang + lld. `cubecl.toml` pins `max_streams = 1` to avoid a
  VRAM leak.
- The current hardware is an RTX 2060 with 6GB VRAM. The maximum VRAM during training
  must be ~4.6GB. It is problematic to go above this because `burn` *can* silently OOM
  and *silently* corrupt memory.

## Entry Point & Configs

`src/main.rs` is the dispatcher: **uncomment one `run_*` call** to choose the task
(`run_training_auto_encoder`, `run_training_auto_regressive`, `run_generation`, or the
`run_quantization`/`run_note_sequence`/`run_auto_encode` sanity dumps). Each pulls a
hardcoded config from `src/_main/config/` (binary-only module, not part of the lib):
`auto_encoder/a.rs` (`config_00..02`), `auto_regressive/a.rs`, `generation/a.rs`. Numbered
configs are named experiments; artifacts and TensorBoard logs go under `/shared/artifacts`
(`utils::ARTIFACT_DIR`), each run creating a fresh `name--NNN` subdir.

## File Map

```text
src/
├─ lib.rs
├─ main.rs
├─ _main/
│  ├─ config/
│  │  ├─ auto_encoder/
│  │  ├─ auto_regressive/
│  │  ├─ generation/
│  │  └─ mod.rs
│  └─ mod.rs
├─ auto_encoder/
│  ├─ auto_encoder.rs
│  ├─ data.rs
│  ├─ instruments.rs
│  ├─ note_sequence.rs
│  ├─ train.rs
│  └─ mod.rs
├─ auto_regressive/
│  ├─ auto_regressive.rs
│  ├─ data.rs
│  ├─ generation.rs
│  ├─ regression_output2.rs
│  ├─ train.rs
│  └─ mod.rs
├─ utils/
│  ├─ auto_encode.rs
│  ├─ cache.rs
│  ├─ device.rs
│  ├─ note_sequence.rs
│  ├─ quantization.rs
│  ├─ sanity.rs
│  └─ mod.rs
├─ cli.rs
├─ loss.rs
└─ sampling.rs
```

## Architecture

### Two-stage pipeline

```text
MIDI (.mid) ──parse(midly)──► quantized note sequence ──► [Stage 1: VQ-VAE] ──► latents
latents ──► [Stage 2: autoregressive Mamba-3 ──►──latents──►[VAE decoder]──decode──►generated MIDI
```

- **Stage 1 — Auto-encoder** (`src/auto_encoder/`, `SoftVqVaeModel`): a soft **VQ-VAE**.
  `Encoder` (`Linear` in-proj → `Layers<Mamba3>` → latent `Linear`) maps a tick/patch to
  `ẑ`; `Codebook` does **soft** vector quantization (softmax over squared distances to
  codebook entries, learnable temperature `tau_logit`) → `z`; `Decoder`
  (`Linear` → `Layers<Mamba3>` → out-proj) reconstructs. Output splits into note-on /
  restrike / instrument heads (see `OuterConfig::split`). The note-on head is **polyphony
  "fingers"**: `note_on_fingers` independent softmaxes over `{rest, key0..key127}` (sticky
  finger↔key assignment, see `note_sequence::assign_sticky_fingers`), so the loss is
  per-finger categorical NLL focused on the few sounding keys rather than a 124-of-129-off
  multi-hot BCE. The **restrike** head is one sigmoid bit per note-on finger ("the note in
  this finger is re-articulated *now*" — a legato re-strike while note-on stays high); it
  replaced the former note-off head, whose genuine note-ends are already recoverable from
  the note-on falling edge (only the re-strike bit was non-redundant). Loss = note-on NLL +
  restrike masked pos-weighted BCE (`loss::restrike`, guarded against all-zero collapse by
  `restrike_pos_weight` + a logged recall) + instrument NLL + a KL term toward a uniform
  codebook prior (`forward_regression`).
- **Stage 2 — Auto-regressive** (`src/auto_regressive/`, `AutoRegressive`): in-proj →
  `Layers<Mamba3>` → `RmsNorm` → out-proj, a **discrete code prior over the soft-VQ
  codebook ("Regime B")**. Its **input** is the previous tick's continuous latent `z`
  (`latents_per_channel == latent_dim` per channel); its **output** is, per channel, a
  categorical over the AE's `codebook_size` codes. The training target is the AE's own
  soft assignment `probs` (from `Codebook::forward`), and the loss is the per-channel
  soft-target cross-entropy (`codebook_ce_loss`, == `KL(probs ‖ softmax(logits))` up to
  the target entropy), optionally re-weighted per channel-tick by active / transition
  knobs. Operates on all 16 channels at once.
- **Generation** (`auto_regressive/generation.rs`): loads both trained models, rolls out
  the AR model, blends each predicted categorical back through the codebook
  (`z = softmax(logits)·codebook` via `Codebook::dequantize`, always on the convex hull of
  code directions so the decoder never sees off-manifold input), feeds `z` through the VAE
  decoder, samples discrete note/instrument events (`sampling::fingers::sample_on_and_restrike`
  collapses the per-finger note-on categoricals + restrike bits back to a flat per-channel
  key set, re-strikes rendered as NoteOff+NoteOn), and writes an SMF. A teacher-forced
  **seed** (`sample_seed_ticks`)
  feeds the song's first real ticks — null tick, instrument-selection tick, then the first
  actual song tick — into the AR before free-running, to escape the silence fixed-point.

### Mamba-3 usage

Both stages use `Layers<Mamba3>` (built via `LayersBuilder::<Mamba3Config>`) with
`Mamba3SsdPath::SerialRecalculated(None)` and `RotationKind::Complex2D`. `forward()` is
the chunked/parallel path (training); `step()` is recurrent token-by-token decode. Streaming
state lives in `Mamba3Caches` (single-ssd variant here); `utils/cache.rs` detaches caches
between segments. See `../burn-mamba/CLAUDE.md` for the SSM internals and `../burn/` for
`burn` source.

### Data representation

MIDI is turned into a **quantized note sequence** (`auto_encoder/note_sequence.rs`):
per quantized tick, per each of **16 channels**, a `SingleTickNotes` holding the active
note-on keys, note-off-after keys (kept **internally only** — derives the restrike bit, no
longer an IO head), and a one-hot instrument class. Internally the notes are 129-wide
multi-hots, but `to_tensor` re-encodes the note-on into `note_on_fingers` **sticky** one-hot
blocks (the polyphony "fingers"; overflow beyond the finger count is dropped) plus a
per-finger restrike bit (`restrike = note_off_after AND note_on`). Sticky is the only finger
layout. Run `--stage sanity` to print the corpus-wide max simultaneous note-on count that
sizes `note_on_fingers` (`utils/finger_count.rs`). `NoteSequenceConfig` sets tick
quantization / TPQN / tempo (controls ms-per-tick); `OuterConfig` (`auto_encoder/data.rs`)
sets the bin/finger counts → `io_dim()`, plus `latent_dim` and `patch_dim`. Instrument programs
are mapped through fixed tables in `auto_encoder/instruments.rs` (114 non-drum + 7 drum).
`InnerConfig` (`auto_regressive/data.rs`) lays out the AR model's per-channel `z` input
width (`latents_per_channel`) and code-categorical output width (`codebook_size`), both
sourced from the trained AE at runtime in `ar_launch`.

### Training pipeline (custom, not Burn's `Learner`)

`*/train.rs` run a hand-written **tokio async pipeline**, not `burn::train::Learner`:
`midi_reader_worker` (glob → parse → note-sequence, with song/channel shuffling) feeds
`async_channel`s → `MiniEpoch`/`NotesPatch` batching → manual `AdamW` optimizer steps over
the autodiff backend, with metrics logged to **TensorBoard** (`tensorboard-rs`) and model +
optimizer state saved via `NamedMpkFileRecorder` (`utils/device.rs::RecorderTy`). The AE
trains **one MIDI channel (lane) at a time** (batch dim = songs, not the 16 channels),
skipping fully-silent lanes (`MiniEpoch::lane_is_empty`) to save VRAM; sequences are
streamed in patches carrying SSM caches forward.

## Conventions

- **Shape-suffixed tensor names** (`x_bhpr`, etc.) backed by `assert_eq!` on `.dims()`,
  matching burn-mamba's notation (see its CLAUDE.md notation table). Burn `Tensor<N>` here
  is rank-only (no `<B>`) because of the Dispatch backend.
- **Sanity guards**: `lib.rs` `DENY_NAN`/`DENY_INF` + `utils::sanity::sanity` (aliased `san`)
  is sprinkled through forward passes to catch non-finite values early.
- `Precision`/`PRECISION_D_TYPE` in `lib.rs` set the working float type (f32 default).
- `crate::Error` (`lib.rs`, `thiserror`) wraps IO / `midly` / `soundfont` / glob / tokio
  errors; `crate::Result<E>` is the alias.
- `src/_main/` is binary-only (experiment configs); everything else is the `midi_gen` lib.
