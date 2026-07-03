# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

A Rust application that **generates MIDI songs with a Mamba-3 SSM**. It is a two-stage
model: a VQ-VAE compresses each tick of an **event-serialized ("stacked") note
representation** (see Data representation) into a latent code, and an autoregressive
Mamba-3 predicts the next latent. Both stages use the SSM core from the
sibling crate [`burn-mamba`](../burn-mamba/CLAUDE.md) (a **path dependency** at
`../burn-mamba`) on top of the [Burn](https://github.com/tracel-ai/burn/) framework.
RuneScape `.mid` files are the current test corpus (`MIDI_FILES_PATTERN` in `lib.rs`,
`/shared/data/runescape/*.mid`): **415 songs** totalling **4902 note-bearing lanes**
(≈ 11.81 lanes/song), where a "lane" is one note-bearing MIDI channel of one song — the
AE's per-lane training unit (silent and instrument-only lanes are skipped, see
`MiniEpoch::lane_has_any_note`).

## Cargo Commands

```bash
# default features = flex (CPU) backend
cargo check
cargo check --bins
cargo test --lib
```

- **Manual runs**: All non-test runs are slow and are always executed by the user, via CUDA,
  e.g. `cargo run --release --features "backend-cuda,fusion" -- --stage ae --training --artifacts-path "$ARTIFACTS"`.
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
- **Tests**: `cargo test --lib` runs the whole suite on the **flex/CPU** backend (default
  features, sub-second). Unit tests live in per-module `tests.rs`; integration tests build
  *tiny* real models in `src/integration/`. Never test with a `backend-*`/CUDA feature, and
  never launch training from a test. See **§Tests**.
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

A leaf module is either `name.rs` or, when it has tests, `name/mod.rs` + a sibling
`name/tests.rs` (§Tests); the tree lists modules by name (test files omitted).

```text
src/
├─ lib.rs                # crate root: MIDI_FILES_PATTERN, Error/Result, Precision
├─ main.rs               # dispatcher — uncomment one run_* (see Entry Point)
├─ _main/config/         # binary-only experiment configs: {auto_encoder,auto_regressive,generation}/a.rs
├─ auto_encoder/
│  ├─ auto_encoder       # SoftVqVaeModel = Encoder → Codebook (soft-VQ) → Decoder; forward_regression + regression_loss
│  ├─ clock              # synthetic positional clock (default-off, AE+AR independent); ClockCursor stack-bit timing
│  ├─ data               # OuterConfig: io layout (4-way split), head weights, FingerLayout
│  ├─ instruments        # program ↔ class-index tables (114 non-drum + 7 drum)
│  ├─ lane_hunter        # loss-hunting lane sampler = SOLE AE loader; new (file I/O) delegates to from_songs (in-memory)
│  ├─ lane_score         # per-(song,channel) lane loss tracker + catalog (sweep/hunter key; CSV-persisted)
│  ├─ note_sequence      # parse(Smf) → fingers (assign_moving_hand_fingers) → expand_lane (stack) → to_tensor
│  └─ train.rs           # tokio AE pipeline: from_single_song_stacked; per-lane batched training
├─ auto_regressive/
│  ├─ auto_regressive    # AutoRegressive model; codebook_ce_loss (Regime B); teacher-forced forward_regression
│  ├─ data               # InnerConfig: per-channel z / codebook widths (×16 channels)
│  ├─ generation         # z-space per-tick rollout w/ per-lane freeze; SmfState::clean_decoded_latents; build_aligned_seed_patches
│  ├─ regression_output2.rs  # AR loss wrapper struct
│  └─ train              # global-grid alignment (build_aligned_ar_song, segment_steps)
├─ utils/
│  ├─ auto_encode.rs     # AE reconstruction render (reconstruct_song): stacked → settled-tick collapse
│  ├─ cache              # SSM cache detach + clone/blend_caches (per-lane freeze) + broadcast_batch
│  ├─ device             # runtime dtype (dev-f16); strip_if/.inner() autodiff discipline
│  ├─ finger_bands       # `--stage sanity`: transition-rarity symbol/perplexity diagnostic
│  ├─ finger_count.rs    # `--stage sanity`: corpus max simultaneous note-on (sizes note_on_fingers)
│  ├─ note_sequence.rs   # async MIDI reader driver
│  ├─ quantization.rs
│  ├─ sanity.rs          # DENY_NAN/DENY_INF finite guards (`san`)
│  └─ stack_dump.rs      # `--stage sanity`: stacked-grammar dump for one song
├─ cli                   # AppArgs (pico-args); checkpoint prune/load; Stage::parse
├─ loss                  # bce / nll / gate_key / restrike heads + accuracy readouts
└─ sampling              # host + tensor multinomial/binary/finger-collapse decode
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
  stateful block, because inertia and continuity across ticks do the work. Two live examples:
  the **moving-hand fingers** keep each finger↔key assignment *stable across rests* (a parked
  finger, not a re-sort every chord — low state churn); and the **stack expansion** turns a
  simultaneous chord (one big latent jump) into a run of atomic single-finger changes the SSM
  tracks cheaply. Both look redundant to a stateless counter but buy state continuity.
  Cautionary tale: **when a design "feels redundant," check whether it's actually buying state
  continuity before rejecting it** (we nearly rejected the sticky-finger idea on minimality
  grounds before remembering the blocks are stateful).
- The AR rarely needs this reminder (autoregressive statefulness is standard practice), but the
  same logic applies — its `z_{t-1}` input is the small part; the rolled state is the rest, and
  the seed exists precisely to put that state somewhere useful before free-running.

### The design hypothesis: `z` is a *command*, not a projection

The whole project is a bet on what the statefulness above lets `z` become. **The hypothesis
is that the encoder and decoder co-learn a "command grammar": the encoder tracks, in its own
state, what the decoder's state already holds, and emits only a minimal `z_t` — the *command*
that moves the decoder from its current reconstruction to the next one. The decoder consumes
that command, updates its own state, and emits the tick.** This is the opposite of a stateless
autoencoder, where `z` must be a *projection* — a self-contained bottleneck code carrying the
full tick, encoded in and decoded out with no shared history to lean on.

Why this matters for how we read every metric and design every representation:

- **`z` is small on purpose.** A command grammar wants a *narrow* `z` (and a *small*
  codebook): most of what the decoder needs is already latched in its state, so the command
  only has to name the delta. A wide `z` would be the stateless-projection failure mode —
  re-transmitting what the decoder already knows. The V2 stack expansion is this hypothesis
  made literal: it rewrites a big simultaneous change into a run of atomic single-finger
  *commands*, each one a small reusable delta rather than a fat "here is the whole chord" code.
- **Codebook usage IS state management, not per-tick description.** This is why the
  transition-rarity diagnostic found codebook ppl is ~98% *state-addressing* (which command,
  given the state) and only ~2% raw per-tick input — and why the correct reaction was "good,
  lean on the state," not "shrink the state." A code's meaning is *contextual*: the same code
  is a different musical event depending on the decoder state it lands in. Reusable atomic
  commands are what let a small codebook cover a large event space.
- **The two states must stay in sync — that's the training job.** Reconstruction quality is
  the encoder and decoder agreeing on a shared command vocabulary *and* keeping their states
  aligned tick-to-tick. A cold onset is hard precisely because it is the moment the decoder
  state is *least* primed (least shared history), so the command must carry the most — the
  hardest case for a command grammar, and where we watch tail reconstruction.
- **Consequence for evaluation**: never judge `z`/codebook width by "can this code vector
  hold one tick's worth of information" (the projection yardstick). Judge it by "is this a
  sufficient *command alphabet* over the decoder's state trajectory" — the same shift in
  yardstick the STATEFUL section makes for representations.

### Two-stage pipeline

```text
MIDI (.mid) ──parse(midly)──► quantized note sequence ──► [Stage 1: VQ-VAE] ──► latents
latents ──► [Stage 2: autoregressive Mamba-3 ──►──latents──►[VAE decoder]──decode──►generated MIDI
```

- **Stage 1 — Auto-encoder** (`src/auto_encoder/`, `SoftVqVaeModel`): a soft **VQ-VAE**.
  `Encoder` (`Linear` in-proj → `Layers<Mamba3>` → latent `Linear`) maps a tick to `ẑ`;
  `Codebook` does **soft** vector quantization (softmax over squared distances to codebook
  entries, learnable temperature `tau_logit`) → `z` (the AR's input/target is this blended
  `z` = `probs·codebook`); `Decoder` (`Linear` → `Layers<Mamba3>` → out-proj) reconstructs.
  With `CommonConfig::key_factor_dim = Some(d_k)` the per-finger 128-key blocks route
  through a **shared key alphabet** on both rims (encoder-side embed `Linear(keys→d_k)`,
  decoder-side readout `logits[f,k] = q_f·E'_k + b_k`), so pitch structure is learned once
  from all fingers' data instead of per (finger, key) cell; io contract/loss/sampling
  untouched, `None` = dense (not record-compatible across the switch).
  Output splits (`OuterConfig::split`, **4-way**) into **note-on / restrike / instrument /
  stack** heads. The note-on head is **polyphony "fingers"** read as a **gate×key split**:
  each finger's 129 logits are a sigmoid `gate` ("is this finger on?") × a 128-key softmax
  ("which key"), so detection and pitch decouple (weights `note_gate_pos_weight`,
  `note_key_loss_weight`; key NLL is masked to active fingers). **restrike** = one sigmoid
  bit per finger (re-articulation while note-on stays high). **stack** = one sigmoid bit per
  tick (the look-ahead stack bit, below). Loss = gate BCE + masked key NLL + restrike +
  stack masked pos-weighted BCE (`loss::restrike`, reused; each guarded against all-zero
  collapse by a `*_pos_weight` + a logged recall) + instrument NLL + a codebook
  **usage/sharpness regularizer** (`λ_sharp·mean_t H(p_t) − λ_use·H(p̄)` — sharp per tick,
  diverse in aggregate; `OuterConfig::codebook_{sharpness,usage}_weight`, replacing the old
  ±KL-to-uniform term) (`forward_regression`). Every reconstruction head's weighted mean
  also folds in a per-tick **transition weight** (`OuterConfig::transition_loss_weight`:
  ticks whose io content changed vs the previous tick weigh more than holds; `1.0` = off).
  The AE trains **one lane at a time on its
  stacked tick stream**; the frontier/quality metric is the per-tick JOINT (all fingers'
  gate+key AND instrument) correctness, split into note-bearing/silent, and further into
  **settled-tick** (per-musical-step, the apples-to-apples number).
- **Stage 2 — Auto-regressive** (`src/auto_regressive/`, `AutoRegressive`): in-proj →
  `Layers<Mamba3>` → `RmsNorm` → out-proj, a **discrete code prior over the soft-VQ
  codebook ("Regime B")**. Input = the previous tick's continuous `z` per channel; output =
  per channel a categorical over the AE's `codebook_size` codes; target = the AE's soft
  assignment `probs`; loss = per-channel soft-target CE (`codebook_ce_loss`), optionally
  re-weighted per channel-tick by active/transition knobs. Both io rims can share a
  **lane-invariant alphabet** across the 16 channel slots (the AR analogue of
  `key_factor_dim`; all channels speak the literally-same AE codebook): input-side an
  optional shared `Linear(latents_per_channel→d_z)` per slot (`latent_factor_dim`);
  output-side an optional factored readout `logits[ch,c] = q_ch·E'_c + b_c`
  (`code_factor_dim`), whose alphabet `E'` can be **tied to the frozen AE codebook**
  (`tie_code_unembed`; `d_c` then = AE `latent_dim`, sourced in `ar_launch`; the soft
  target is itself a dot-product-vs-codebook softmax, so the tied readout matches the
  target's parametrization). `None`/`false` = dense; not record-compatible across the
  switch. It operates on all 16 channels
  **globally aligned** (`build_aligned_ar_song`, **batch_size = 1**): each lane's stacked
  stream is encoded in-distribution, then the 16 ragged lanes are placed on a shared grid
  where a musical step spans `D = maxᵢ cᵢ` ticks — a lane serializes its `cᵢ` change-ticks
  then **freezes** (repeats its settled `z` + settled target code) for the rest. It reads
  the raw musical-step `ChannelsNotes` and does the expansion/alignment itself.
- **Generation** (`auto_regressive/generation.rs`, `generate_songs`): a joint **z-space
  per-tick rollout** (batch_size = 1). Per tick: `AR(clean_z)` → predicted code →
  dequantize (`z = probs·codebook`, on the convex hull so the decoder never sees off-manifold
  input) → **peek-decode** (state discarded) → **clean** (Phase-B: erase non-strike finger
  movement, force instrument one-hot; emit MIDI via `SmfState::clean_decoded_latents`) →
  **re-encode** the cleaned tick → next `clean_z` → **real-decode** `clean_z` (this is where
  the decoder state advances). A **frozen** lane (settled while another lane still stacks)
  re-feeds its stored `clean_z` and does **not** advance its encoder/decoder cache
  (`utils::cache::clone_caches`/`blend_caches` revert its per-lane slice). Clock is frozen
  across a stack (look-ahead bit); only settled ticks render. A teacher-forced **seed**
  (`build_aligned_seed_patches`, `sample_seed_ticks`) feeds the song's leading aligned ticks
  (instrument-establishment + opening) before free-running, escaping the silence fixed-point.

### Mamba-3 usage

Both stages use `Layers<Mamba3>` (built via `LayersBuilder::<Mamba3Config>`) with
`Mamba3SsdPath::SerialRecalculated(None)` and `RotationKind::Complex2D`. `forward()` is
the chunked/parallel path (training); `step()` is recurrent token-by-token decode. Streaming
state lives in `Mamba3Caches` (single-ssd variant here); `utils/cache.rs` detaches caches
between segments. See `../burn-mamba/CLAUDE.md` for the SSM internals and `../burn/` for
`burn` source.

### Data representation

MIDI is parsed (`midly`) into a **quantized note sequence** (`auto_encoder/note_sequence.rs`):
per quantized **musical step**, per each of **16 channels**, a `SingleTickNotes` (129-wide
note-on + note-off-after multi-hots — note-off is internal-only, it derives the restrike bit
— and a one-hot instrument). Per lane, `assign_moving_hand_fingers` assigns each sounding key
to one of `note_on_fingers` (=8) polyphony **"fingers"**: an offline, movement-minimising
layout, then register-relabeled so finger index tracks pitch (finger 0 = lowest band). It is
the layout the stacked representation assumes. (`assign_sticky_fingers` is a causal fallback
used only for ad-hoc/generation ticks.)

**Stacked event representation (`expand_lane`) — the model does NOT consume musical steps
directly.** Distinguish **step** (one quantized slice of musical time) from **tick** (one
position the model consumes). Per lane, a step where `c` fingers change state (strike /
relocation / release / restrike, plus an instrument change) is **serialized** into a **stack**
of `c` ticks — one change applied per tick, instrument-change first then fingers ascending —
so a cold chord onset becomes a run of small, reusable, low-state-churn transitions rather
than one big latent jump (the SSM-friendly move; cf. the STATEFUL note above). `c ≤ 1` is a
single normal tick. **A step spans ≥1 ticks; the settled (last) tick is the full step and the
only one that renders.**

**Stack bit** (look-ahead): a per-tick scalar — an io input feature *and* a sigmoid output
head — `1` iff **more stack ticks follow** this one (this is not the settled/last tick), `0`
on the settled/last tick and normal ticks. It drives the frozen **clock** (advances once per
musical step: `ClockCursor::positions_ticks` advances iff the *previous* tick's bit was `0`,
so a stack is known at its first tick) and, at generation, per-lane freeze (a lane is settled
once it emits bit `0`).

`to_tensor` lays out `io_dim` as `[note_on (fingers·129) | restrike (fingers) | instrument |
stack (1)]` (`OuterConfig::io_lengths`/`split`). It writes each finger's gate×key block, the
restrike bit, the instrument, and the stack bit. **Phase-B held keys**: a *resting* finger's
key channel carries its **last-struck key** (input only — the key-head loss stays rest-masked,
so no supervision), **uniform** ("position unknown") before that finger's first strike. The
instrument is a **sustained per-tick attribute** (present on every tick); its *change* is a
stack event, so there is no null/instrument-change block — the leading instrument-set /
no-note tick is the generation seed.

`--stage sanity` prints the corpus finger histogram (`utils/finger_count.rs`, sizes
`note_on_fingers`) and a stacked-grammar sample (`utils/stack_dump.rs`). `NoteSequenceConfig`
sets quantization / TPQN / tempo (ms-per-tick); `OuterConfig` (`auto_encoder/data.rs`) the
finger/bin counts → `io_dim()`, `latent_dim`, `patch_dim`, and the head weights. Instruments
map through fixed tables (`instruments.rs`, 114 non-drum + 7 drum). `InnerConfig`
(`auto_regressive/data.rs`) is the AR's per-channel `z` width (`latents_per_channel`) +
`codebook_size`, both sourced from the trained AE at runtime in `ar_launch`.

### Training pipeline (custom, not Burn's `Learner`)

`*/train.rs` run a hand-written **tokio async pipeline**, not `burn::train::Learner`:
`midi_reader_worker` (glob → parse → note-sequence, with song/channel shuffling) feeds
`async_channel`s, then manual `AdamW` optimizer steps over the autodiff backend, with metrics
logged to **TensorBoard** (`tensorboard-rs`) and model+optim saved via `NamedMpkFileRecorder`
(`utils/device.rs::RecorderTy`). The **AE** trains **one lane at a time** (batch dim = songs,
not the 16 channels) on the lane's **stacked** tick stream, built by
`MiniEpoch::from_single_song_stacked` and served by the loss-hunting `lane_hunter` (the sole
AE loader; note-less lanes skipped). The **AR** builds its globally-aligned per-song grid with
`build_aligned_ar_song` (batch_size = 1). Sequences stream in `patch_dim` windows carrying SSM
caches forward (truncated BPTT).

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
  and *frozen parameters* — which must be `Param::from_tensor(t).no_grad()` (e.g. the
  tau-anneal, the AR's tied code readout): `Param::from_tensor` **re-enables grad tracking**
  on its input, so a pre-applied `set_require_grad(false)` is silently undone (and a
  trainable fresh-`ParamId` param minted per step makes AdamW accumulate optimizer-state
  entries). SSM cache detach between segments lives in `utils::cache`.
- **The checkpointing strategy is part of tensor identity**: binary ops panic when operands
  mix autodiff checkpointing strategies (*"Autodiff strategy mismatch: Balanced vs None"*),
  and `Tensor::from_inner` **preserves the source's strategy** — so a from_inner-lifted
  tensor can never meet a `.gradient_checkpointing()` model. Constants destined for the
  train device must be **created on it** (`from_data`/`from_floats` with `&train_device`;
  host round-trip is fine for startup-time constants like the tau-anneal / AR codebook tie).

**Live burn bug to be aware of** (issue filed upstream; pinned in
`loss/tests.rs::autodiff_implicit_recast`): an **Int/Bool → Float cast** (`argmax(..).float()`,
`bool.float()`) **implicitly re-promotes** a tensor that reports `is_autodiff() == false` back
onto the autodiff backend, because the Int/Bool intermediate silently inherits a `checkpointing`
marker from its autodiff source. The current burn's `.inner()` **does** clear that marker, so
**the rule of thumb is: strip with `.inner()` BEFORE any `argmax/comparison → .float()` chain**
(as `regression_loss` does for its metric inputs). A plain-origin tensor never re-promotes. If a
metric ever panics with *"tensors are not on the same backend: Autodiff(Cuda) and Cuda"*, this
cast re-promotion is the first suspect — strip the inputs, don't normalize after.

## Tests

Tests runs everything on the **flex/CPU** backend (default features). **Never** add a `backend-*`/CUDA
feature to a test run, and never launch training from a test — real runs are always user-driven
(see Cargo Commands).

**Layout.** Two layers, both compiled into the lib under `#[cfg(test)]`:
- **Unit** — a sibling `name/tests.rs` per module (wired by `#[cfg(test)] mod tests;` at the
  end of `name/mod.rs`), for pure logic and minimal single-tensor checks. `use super::*`
  re-exports the parent's imports (so **don't** re-`use burn::prelude::*` — it warns) and
  reaches the module's private items.
- **Integration** — `src/integration/` builds *tiny real models* and drives whole paths end
  to end. `mod.rs` holds the shared builders: `tiny_ae_config`/`tiny_ar_config` (1 Mamba
  layer, `d_model = 2`, Complex2D 1-head), the `*_caches` helpers
  (`Mamba3SingleSsdCachesConfig::new_from_block_config`), and the in-memory MIDI/song helpers.
  Covers AE/AR forward + `step`, the codebook simplex, the parse→stack→tensor→model data
  path, AE/AR loss + `backward` (plain *and* autodiff), an AdamW convergence loop, the
  lane-hunter sampler, AR global-grid alignment, and generation cleaning.

**Hints.**
- Flex tensors: `Device::default()` (plain); `Device::default().autodiff()` for gradient/
  `backward` tests. Read back via `.into_data().iter::<f32>()` / `.into_scalar::<f32>()`.
- **Hand-derive** every expected value from the documented formula (BCE@logit 0 = `ln 2`,
  `σ(0) = 0.5`, uniform-`n` NLL = `ln n`) — never pin whatever the code happens to return.
- `Tensor::<D>::from_floats` needs a rank-`D` literal; from a flat `&[f32]` build rank-1 then
  `.reshape([...])`.
- **Effects are already isolated at the parse boundary** — `notes_sequence` takes an in-memory
  `Smf` and `LaneHunter::from_songs` an in-memory song list, so tests build these directly
  (no filesystem). Keep that boundary: push any new file/CUDA effect out of the core so it
  stays constructible in a test.
- Autodiff-only fns (e.g. AR `forward_regression`, which calls `.inner()` unconditionally)
  must run on `.autodiff()`; the AE `regression_loss` works on either backend (§Autodiff
  device discipline).
- Prefer **deterministic** assertions: greedy/argmax decode, one-hot weight vectors, or seeded
  `ChaCha8Rng`. Making an internal item `pub(crate)` to test it is fine.
