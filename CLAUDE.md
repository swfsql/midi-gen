# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

A Rust application that **generates MIDI songs with a Mamba-3 SSM**. It is a two-stage
model: a VQ-VAE compresses each quantized MIDI tick into a latent code, and an
autoregressive Mamba-3 predicts the next latent. Both stages use the SSM core from the
sibling crate [`burn-mamba`](../burn-mamba/CLAUDE.md) (a **path dependency** at
`../burn-mamba`) on top of the [Burn](https://github.com/tracel-ai/burn/) framework.
RuneScape `.mid` files are the current test corpus (`MIDI_FILES_PATTERN` in `lib.rs`,
`/shared/data/runescape/*.mid`): **415 songs** totalling **4902 note-bearing lanes**
(≈ 11.81 lanes/song), where a "lane" is one note-bearing MIDI channel of one song — the
AE's per-lane training unit (silent and instrument-only lanes are skipped, see
`MiniEpoch::lane_has_any_note`).

## Check Command

```bash
# default features = flex (CPU) backend
cargo check
```

- **Manual runs**: Runs are slow and are always executed by the user, via CUDA, e.g.
  `cargo run --release --features "backend-cuda,fusion" -- --stage ae --training --artifacts-path "$ARTIFACTS"`.
  Long runs are wrapped in an outer bash `while` loop: training self-finalizes after
  `max_runtime_secs` (~2h, right after a checkpoint), exits, and the loop relaunches it —
  resuming model/optim/step + lane scores from disk. This sheds the host-RAM leak (below).
  A run writes a `COMPLETE` sentinel **only** when it finishes all `num_epochs`; the loop
  uses it to tell "done, stop" from "time-finalized, relaunch."
- **Rough per-song costs** (for reasoning about latency): parsing one `.mid` to a note sequence 
  is **~200 ms** (e.g. the parse-only catalog build over the corpus); a inference-only 
  forward pass (fusion + autotune) over all lanes of a song is **~10-20 s** (e.g. scoring the
  lanes during the song sweep). Inference-wise, a full parse is cheap; the forward sweep is
  the expensive part — which is why the catalog is built by parsing (always, fully)
  but scoring is gated/limited.
  Training with fusion + autotune is **~700 ms** epoch-to-epoch (single iteration,
  no extra phases), and **~690 ms** iteration-to-iteration (same lane) — this is
  with GPU at **~85%** utilization. Disabling autotune increases these timings by **~1.7x**.
  Probably when on high temperature, GPU utilization often drops to **~60%** and timings
  increase to **~1000ms** (reasonable).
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
- **Host-RAM leak** (distinct from the VRAM cap): long AE/AR runs leak *host* RAM and slow
  down badly over time; root cause unknown. Mitigated — not fixed — by the `max_runtime_secs`
  graceful-restart loop above, so all volatile state must survive a restart (hence the
  on-disk lane scores/catalog).
- **Per-run artifact dir** (`name--NNN/`, files stage-prefixed `ae-`/`ar-`): model/optim/step
  `NamedMpkFileRecorder` records, a `tensorboard/` log dir, `…lane_scores.txt` + `…lane_catalog.txt`
  (per-lane loss tracker / hunter catalog), `…training_state.json` (volatile step), and the
  `…COMPLETE` sentinel.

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
│  ├─ clock.rs          # synthetic positional clock conditioning (default-off, AE+AR independent)
│  ├─ data.rs
│  ├─ instruments.rs
│  ├─ lane_hunter.rs    # loss-hunting lane sampler (default-off) + full-corpus startup sweep
│  ├─ lane_score.rs     # canonical per-(song,channel) lane loss tracker (the sweep/hunter key)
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
│  ├─ finger_count.rs   # `--stage sanity`: corpus-wide max simultaneous note-on (sizes note_on_fingers)
│  ├─ note_sequence.rs
│  ├─ quantization.rs
│  ├─ sanity.rs
│  └─ mod.rs
├─ cli.rs
├─ loss.rs
└─ sampling.rs
```

## Architecture

### The blocks are STATEFUL — past state is an input, future state is an output

Read this before reasoning about any I/O layout, head design, or "what does this block
need to represent." **The stateful blocks here (`Encoder`, `Decoder`, the AR) are each a
Mamba-3 SSM with a carried recurrent state, not a memoryless function.** It is a standing trap
to reason as if it were stateless — to picture the encoder as `notes ↦ ẑ` and the decoder as
`z ↦ output`. That picture is *false*, and reasoning from it has cost us real ideas.

(The one **exception is the `Codebook`**: soft-VQ is a genuinely memoryless per-tick map
`ẑ_t ↦ (z_t, probs_t)` — no carried state in, none out. So the stateful reasoning below applies
to the `Encoder`, `Decoder`, and AR; the codebook sits *between* the stateful encoder and
stateful decoder but is not itself stateful.)

The true signatures are:

```text
Encoder:  (notes_t , state_{t-1})  ↦  (ẑ_t , state_t)
Codebook: ẑ_t                      ↦  (z_t , probs_t)          # stateless
Decoder:  (z_t     , state_{t-1})  ↦  (output_t , state_t)
AR:       (z_{t-1} , state_{t-1})  ↦  (code_dist_t , state_t)
```

Consequences to keep fresh in mind:

- **The carried state is *also* an input** — and a much larger, richer one than the raw
  per-tick input. The encoder at tick `t` sees all prior ticks through `state_{t-1}`; the
  decoder reconstructs `output_t` from `z_t` *and* everything `z_{<t}` deposited in its state.
  A head's per-tick input is the *small* part of what it conditions on.
- **The state is *also* an output** — each block emits its own next state, which it (and only
  it) consumes. Choosing a representation is choosing what gets latched into that state, not
  just what fits in the visible I/O width.
- **So "minimal / sufficient to represent the combinations" is the wrong yardstick.** A
  layout that looks redundant or non-minimal to a stateless counter can be far *easier* for a
  stateful block, because inertia and continuity across ticks do the work. This is exactly why
  **sticky-fingers** beat **sorted-fingers** empirically: sorted is minimal over the *set* of
  simultaneous-note combinations, but sticky keeps each finger↔key assignment *stable across
  ticks*, which is cheap and natural for an SSM to track and predict (low state churn), whereas
  sorted forces the state to absorb a re-sort every time the chord changes. We nearly dismissed
  sticky on minimality grounds and only gave it a chance after remembering the blocks are
  stateful. Treat that as the cautionary tale: **when a design "feels redundant," check whether
  it's actually buying state continuity before rejecting it.**
- The AR rarely needs this reminder (autoregressive statefulness is standard practice), but the
  same logic applies — its `z_{t-1}` input is the small part; the rolled state is the rest, and
  the seed exists precisely to put that state somewhere useful before free-running.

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

### Autodiff device discipline (gradient-free work)

**Policy: the autodiff device is touched ONLY by the model forward, the loss terms that feed
`loss.backward()`, and SSM cache carry. Everything gradient-free — metrics, logged-scalar
copies, sanity checks, diagnostics — must run on the inner (plain) backend.** Stray
gradient-free work on the autodiff device accumulates autograd-graph nodes that are never
backpropped (slower; a suspected contributor to the long-run host-RAM leak).

How to produce gradient-free work correctly:

- **`.detach()` / `.set_require_grad(false)` do NOT move a tensor off the autodiff device** —
  they only drop the grad graph. They are *not* a backend strip; never rely on them to make a
  metric "plain."
- **The strip is `.inner()`** (device-side, no host sync) — but it **panics if the tensor is
  already off the autodiff backend**, so it can't be called blindly. `Device::inner()` /
  `Device::is_autodiff()` are safe on any device.
- **Minimise the runtime check.** The only genuinely dual-topology function is the AE
  `regression_loss` (called by autodiff *training* and the plain-backend lane *sweep*). There,
  capture the topology **once** — `let is_ad = reconstructed.device().is_autodiff();` — and
  strip via `crate::utils::strip_if(t, is_ad)` (no-op when `!is_ad`). Everywhere else (all of
  `train.rs`, AR training) is **statically autodiff** → call `.inner()` directly, no check.
  `crate::utils::debug_assert_inner(&t)` audits "this should be plain" in dev (compiled out in
  release).
- **`Transaction` must be homogeneous.** The Dispatch transaction dispatches on the FIRST
  registered tensor's kind and unwraps the rest as that kind (`burn-dispatch` `unwrap_vec!`),
  so it **panics if you mix autodiff + plain**. Register only inner tensors (strip the logged
  `loss` copy and any param `.val()` read).
- **The only legitimate non-cache grad-strips** are the loss *target* constant
  (`inputs.clone().detach()`, kept on the logits' device so the loss op doesn't cross backends)
  and *frozen parameters* (`Param::from_tensor(... .set_require_grad(false))`, e.g. the
  tau-anneal). SSM cache detach between segments lives in `utils::cache`.

**Live burn bug to be aware of** (issue filed upstream; tests in `loss.rs`
`mod autodiff_implicit_recast`): an **Int/Bool → Float cast** (`argmax(..).float()`,
`bool.float()`) **implicitly re-promotes** a tensor that reports `is_autodiff() == false` back
onto the autodiff backend, because the Int/Bool intermediate silently inherits a `checkpointing`
marker from its autodiff source. The current burn's `.inner()` **does** clear that marker, so
**the rule of thumb is: strip with `.inner()` BEFORE any `argmax/comparison → .float()` chain**
(as `regression_loss` does for its metric inputs). A plain-origin tensor never re-promotes. If a
metric ever panics with *"tensors are not on the same backend: Autodiff(Cuda) and Cuda"*, this
cast re-promotion is the first suspect — strip the inputs, don't normalize after.
