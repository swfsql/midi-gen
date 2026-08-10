# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

A Rust application that **generates MIDI songs with a Mamba-3 SSM**. **One model**: an
autoregressor that reads a whole globally-aligned tick of an **event-serialized
("stacked") note representation** — all 16 MIDI channels at once — and predicts the
**next** tick's io, supervised by a factored head stack (gate×key note-on, restrike,
instrument, stack bit). The SSM core comes from the sibling crate
[`burn-mamba`](../burn-mamba/CLAUDE.md) (path dependency at `../burn-mamba`) on the
[Burn](https://github.com/tracel-ai/burn/) framework. Test corpus = RuneScape `.mid`
files (`MIDI_FILES_PATTERN` in `lib.rs`): **415 songs**, **4902 note-bearing lanes** (a
"lane" = one note-bearing MIDI channel of one song).

> **History**: this used to be a two-stage VQ-VAE + latent-AR pipeline. The auto-encoder
> and its codebook were removed on the `AR-only` branch; everything else it had learned
> (the shared key alphabet, the prev-tick rim copy, the transition weighting, the joint
> frontier metrics, the in-mask readout, the instrument set-phase) ported onto the AR.
> Old memory files and commit messages that talk about `z`, the codebook, the ẑ disk
> cache or `--stage ae` describe the removed stage.

## Cargo Commands

```bash
# default features = flex (CPU) backend
cargo check
cargo test --lib --features "check-inf,check-nan"
```

- **Manual runs**: all non-test runs are slow and always executed by the user, via CUDA,
  e.g. `cargo run --release --features "backend-cuda,fusion" -- --training --artifacts-path "$ARTIFACTS"`.
  Long runs sit in an outer bash `while` loop: training self-finalizes after
  `max_runtime_secs` (~2h, right after a checkpoint), exits, and the loop relaunches —
  resuming model/optim/step from disk (sheds the host-RAM leak). A `COMPLETE` sentinel is
  written **only** on finishing all `num_epochs` (tells the loop "done" from
  "time-finalized, relaunch").
- **Rough costs**: parse one `.mid` ~200 ms. The whole data path is host-side and cheap —
  there is no encode step to amortize, so nothing is cached to disk.
- **Tests**: `cargo test --lib` = whole suite on **flex/CPU** (default features,
  sub-second). Never test with a `backend-*`/CUDA feature; never launch training from a
  test. See §Tests.
- **Backend**: Burn Dispatch picks the backend at runtime from the enabled `backend-*`
  feature (`Device::default()`, honours `BURN_DEVICE`); CUDA priority, flex/CPU fallback.
- `default = ["burn-mamba/mamba3", "autodiff"]`. `dev-f16` = fp16 (`utils/device.rs`);
  `release` keeps `overflow-checks`/`debug-assertions` on (temporary).
- `.cargo/config.toml` uses clang + lld. `cubecl.toml` pins `max_streams = 1` (VRAM leak).
- Hardware = RTX 2060, 6GB VRAM; keep training peak ≤ ~4.6GB — above that `burn` can
  **silently OOM and silently corrupt memory**.
- **Host-RAM leak**: long runs leak *host* RAM and slow down; root cause unknown,
  mitigated (not fixed) by the restart loop — so all volatile state must survive a restart.
- **Per-run artifact dir** (`name--NNN/`, files prefixed `ar-`): model/optim/step records,
  `ar-tensorboard/`, `ar-sample-eN-itM/` renders, `ar-training_state.json`, `ar-COMPLETE`
  sentinel.

## Entry Point & Configs

`src/main.rs` dispatches on `--stage`: `ar` (default; `--training` / `--inference`) or
`sanity` (corpus diagnostics, no training). The hardcoded experiment config lives in
`src/_main/config/auto_regressive/a.rs` (binary-only); artifacts/TensorBoard go under
`/shared/artifacts` (`utils::ARTIFACT_DIR`), each run creating a fresh `name--NNN` subdir.

**The io layout's source of truth is the TRAINING config** (`TrainingConfig::io`); the
model config's layout fields are adopted from it in `ar_launch`, so the two can never drift.

## File Map

A leaf module is either `name.rs` or, with tests, `name/mod.rs` + sibling `name/tests.rs`
(§Tests; test files omitted).

```text
src/
├─ lib.rs                # crate root: MIDI_FILES_PATTERN, Error/Result, Precision
├─ main.rs               # dispatcher: --stage ar | sanity
├─ _main/config/         # binary-only experiment configs: {auto_regressive,generation}/a.rs
├─ song/                 # the MIDI data representation (parse → tensor), shared by everything
│  ├─ note_sequence      # parse(Smf) → fingers (assign_moving_hand_fingers) → expand_lane
│  │                     #   (stack) → to_tensor / write_io_row (the host row writer)
│  ├─ io.rs              # IoConfig: io layout (4-way split) + per-head loss weights
│  ├─ instruments        # program ↔ class-index tables (114 non-drum + 7 drum)
│  ├─ clock              # synthetic positional clock; ClockCursor stack-bit timing
│  └─ corpus.rs          # glob → parse → ChannelsNotes (midi_reader_worker, song_hash)
├─ auto_regressive/
│  ├─ model/             # mod = IoAr: the 16-lane io autoregressor (§Formulas);
│  │                     #   regression = the per-head loss/metric units + regression_loss
│  ├─ train/             # mod = TrainingConfig + async train entry + prep_worker;
│  │  │                  #   aligned = ArGridPlan → AlignedGrid → AlignedSong (window views);
│  │  │                  #   phases = the synthetic instrument set-phase + PhaseGate;
│  │  └─                 #   trainer = Env (immutable) / TrainerState (mutable) epoch driver
│  └─ generation/        # mod = SmfState + clean_decoded_latents + the rollout + MIDI emission;
│                        #   render = teacher-forced + ground-truth diagnostics
├─ utils/
│  ├─ cache              # SSM cache detach + broadcast_batch
│  ├─ device             # runtime dtype (dev-f16); strip_if/.inner() autodiff discipline
│  ├─ finger_bands       # `--stage sanity`: transition-rarity symbol/perplexity diagnostic
│  ├─ finger_count.rs    # `--stage sanity`: corpus max simultaneous note-on
│  ├─ frame_analysis     # `--stage sanity`: V3 hand-frame feasibility; settled_step_masks =
│  │                     #   the in-mask-mass readout's reference
│  ├─ quantization.rs
│  ├─ sanity.rs          # DENY_NAN/DENY_INF finite guards (`san`)
│  └─ stack_dump.rs      # `--stage sanity`: stacked-grammar dump for one song
├─ cli                   # AppArgs (pico-args); checkpoint prune/load; model+optim records
├─ loss                  # bce / nll / gate_key / restrike heads + accuracy readouts
├─ sampling              # DecodeSource (Sampled/Greedy/RealIo) + host/tensor decode
└─ train_harness         # run lifecycle: RunConfig + resume/checkpoint_due/save_checkpoint/
                         #   sentinel/runtime_capped over cli's primitives
```

## Architecture

### The block is STATEFUL — past state is an input, future state is an output

**The model is a Mamba-3 SSM with a carried recurrent state, not a memoryless function.**
It is a standing trap to reason as if it were stateless.

```text
IoAr:  (io_t , state_{t-1})  ↦  (logits for io_{t+1} , state_t)
```

- **The carried state is *also* an input** — much larger and richer than the per-tick
  input; the visible tick is the *small* part of what the model conditions on.
- **The state is *also* an output** — choosing a representation is choosing what gets
  latched into state, not just what fits the visible io width.
- **So "minimal / sufficient" is the wrong yardstick.** A layout that looks redundant to a
  stateless counter can be far *easier* for a stateful block — inertia and continuity do
  the work. Live examples: **moving-hand fingers** keep each finger↔key assignment stable
  across rests (parked finger, low state churn); the **stack expansion** turns a chord (one
  big jump) into a run of atomic single-finger changes. **When a design "feels redundant,"
  check whether it buys state continuity before rejecting it.**

### The design hypothesis: the stacked io IS the command grammar

The removed VQ-VAE had a latent "command" `z` between an encoder and a decoder. Without
it, the *representation itself* carries that role: a musical step where `c` fingers change
is **serialized into `c` ticks, one change each**, so every tick is one atomic command and
the model's job per tick is small.

- **Holds are free, transitions are the work.** The overwhelming majority of channel-ticks
  repeat the previous tick (sustains, rests, and the per-lane freezes the alignment
  introduces). The **structural rim copy** predicts those exactly, with no parameters and
  no state (see §Formulas), so the temporal path only ever owes the *deltas*. This is why
  one `d_model` vector can serve all 16 lanes.
- **Therefore: never read the hold-inflated metrics.** The `joint/unmasked` chart
  (`active` / `silent`) is ~free under the copy. The honest numbers are the
  **transition-masked** `joint/changed` chart (`all`, split `stacked` / `isolated`), and the
  curriculum gates on those alone.
- **One change per tick is also what makes the factored heads samplable.** The output is a
  product of independent per-finger/instrument/stack distributions; that is only faithful
  because at most one of them actually moves per lane-tick. A representation that allowed
  simultaneous multi-finger changes would need a joint chord distribution.

### Single-stage pipeline

```text
MIDI (.mid) ──parse(midly)──► quantized musical steps ──expand_lane──► per-lane stacked ticks
   ──align (16 lanes, freeze)──► global grid ──► [Mamba-3 IoAr] ──► next-tick io logits
   ──sample + clean──► generated MIDI
```

- **The model** (`auto_regressive/model`, `IoAr`): shared key embed → shared lane embed →
  `in_proj` → `Layers<Mamba3>` → `RmsNorm` → per-lane queries → shared lane readout →
  shared key readout, arbitrated against the structural copy by two gates. Three levels of
  parameter sharing (key alphabet across fingers *and* lanes; io alphabet across the 16
  lane slots; lane identity kept in `in_proj`/`early_out_proj`'s per-lane columns).
- **The loss** (`model/regression.rs`): the 16 lanes are folded into the batch axis
  (`fold_lanes`), so every head is a plain `[batch, sequence, io_dim]` unit — no per-lane
  loop. Note-on = 8 polyphony "fingers", each a **gate×key split**: sigmoid `gate` ("on?")
  × 128-key softmax ("which key") — detection and pitch decoupled. **restrike** =
  per-finger sigmoid bit (re-articulation while note-on stays high). **stack** = per-tick
  sigmoid bit (look-ahead, below). The bit heads are pos-weighted against all-zero collapse
  (with logged recall), and everything folds in the per-tick **transition weight**
  (`IoConfig::transition_loss_weight`: changed ticks > holds; `1.0` = off).
- **The grid** (`train/aligned`): the 16 lanes expand independently and are *ragged*, so a
  musical step spans `D = maxᵢ cᵢ` ticks — a lane serializes its `cᵢ` change-ticks then
  **freezes** (repeats its settled tick). `batch_size = 1`: one song's grid is its own
  length, so songs cannot be batched.
- **Generation** (`generation`): per tick, feed the previous cleaned io tick, sample +
  clean the predicted next tick (emitting its MIDI), feed it back. No latent, no round
  trip: the model's input language and its output language are the same hard 0/1 io, so
  the free-run distribution matches training by construction. A **frozen** lane re-feeds
  its stored settled tick and emits nothing — purely an io-level operation, since the SSM
  state is joint over all 16 lanes and a frozen lane is *supposed* to look static to it.

### Formulas

The canonical math (matches the code; update together). `σ` = sigmoid, `⊙` = elementwise,
`[a | b]` = concat, `io` = one lane's width (`fingers·129 + fingers + instr + 1` = **1163**
at the production layout), `f_io` = its factored width (`fingers·(1+d_k) + …` = **651** at
`d_k = 64`). Every loss is a **weighted mean** `wmean[w](v) = Σ w·v / Σ w` — re-weighting
shifts per-element shares, not the loss scale.

**Forward** (`model/mod.rs`; all rims shared across the 16 lanes):

```text
P_t[ch] = E_key(io_t[ch])                      # per finger [rest | keys·E] ⧺ tails    → f_io
u_t[ch] = lane_in(P_t[ch])                     # shared Linear(f_io → d_l)             → d_l
x       = RmsNorm( mamba( in_proj([u_t[0] … u_t[15] | clock_t]) ) )
q_t[ch] = lane_out(early_out_proj(x)[ch])      # d_model → 16·d_q, then Linear(d_q → f_io)
g_tmp, g_copy = σ(path_gate_proj(x))           # 2 × 16 × (fingers+2) slots, init-open
g_sil[ch]     = σ(sil_proj(P_t[ch]))           # memoryless per-finger veto, init-open
copy_t[ch]    = β ⊙ logit_view(io_t[ch])       # STRUCTURAL copy — see below
              [+ expand_nobias(combiner(P_t[ch]))]        # optional zero-init delta
y_t[ch] = g_sil ⊙ ( g_tmp ⊙ expand_keys(q_t[ch]) + g_copy ⊙ copy_t[ch] )
        [+ prev_to_out(P_t[ch])]                          # optional always-on skip
```

**`logit_view`** — the io tick reinterpreted as the logits that re-emit it. The io row and
the logits row share a layout, but two segments read inverted, so the map is fixed:

```text
per-finger col 0 :  x ↦ 1 − 2x     # io REST sentinel → ON-gate logit (rest → −1, active → +1)
128 key columns  :  x ↦ x          # feeds a softmax, which is shift-invariant
instrument one-hot: x ↦ x          # ditto
restrike, stack  :  x ↦ 2x − 1     # sigmoid bits, centered
```

Scaled by the learnable per-slot `β` this is an **exact hold predictor**, which is why the
temporal path never has to learn identity, and why holds/freezes are correct from step 0.

**Loss** (`model/regression.rs`; `bce(ℓ, b) = (1−b)·ℓ − log σ(ℓ)`). Inputs `io[0..T-1]`
predict targets `io[1..T]`; the clock is **output-aligned** (input tick `i` is paired with
`clock[i+1]`, the position of the tick being predicted):

```text
tick_w      = (changed_from_prev_tick ? transition_loss_weight : 1) · valid · extra_weight
gate BCE    = wmean[(active ? gate_pos_w : 1)·tick_w]( bce(ℓ, active) )
key NLL     = wmean[active·tick_w]( −log softmax₁₂₈(true key) )        # rest fingers excluded
restrike    = wmean[(bit ? restrike_pos_w : 1)·active·tick_w]( bce(ℓ, bit) )
stack       = wmean[(bit ? stack_pos_w : 1)·tick_w]( bce(ℓ, bit) )     # every tick
instr NLL   = wmean[tick_w]( −log softmax(true class) )
loss        = note_loss_scale·(gate + key_w·key) + restrike_w·restrike + instr + stack_w·stack
```

`valid` = 0 on hold-padded window-tail ticks; `extra_weight` = the trainer's
`active_channel_loss_weight` (per lane-tick). `note_loss_scale = 0` is how the set-phase
trains the instrument head alone.

**Frontier metrics** (metric-only): a tick is **joint**-correct iff ALL fingers are
gate+key argmax-correct AND the instrument is argmax-correct. Populations:
note-bearing/silent, their **settled** variants (next tick's target stack bit is 0 = one
musical step, the only tick that renders), and the **changed** population (target ≠ previous
tick) split `stacked` (own OR prev stack bit set — the dense-rapid-change hard case) vs
`isolated`. An empty population reads a vacuous 1.0 with count 0 ⇒ callers skip it.
**The curriculum gates on `changed_stacked × changed_isolated ≥ frontier_gate`** and never
on the hold-inflated rates. Plus the **in-mask probability mass** readout
(`note_on/in_mask`): key-softmax mass on pitch classes inside the lane's settled running
collection (`utils/frame_analysis::settled_step_masks`) — "did the model DISCOVER the scale
by itself?"; the reference masks feed metrics ONLY, never io and never the loss (the
standing V3 io principle: io carries codec-minimal MIDI-derivable content, no analyzer
annotations).

**Clock** (`song/clock`): per period `p`, the pair `sin/cos(TAU · (t mod p) / p)`; `t`
advances once per musical step — `ClockCursor` advances iff the *previous* tick's stack bit
was 0, so a whole stacked step shares one position.

### Mamba-3 usage

`Layers<Mamba3>` (via `LayersBuilder::<Mamba3Config>`) with
`Mamba3SsdPath::SerialRecalculated(None)` and `RotationKind::Complex2D`. `forward()` =
chunked/parallel (training); `step()` = recurrent decode (generation) — the two must agree
tick for tick (pinned by `model::tests::step_matches_the_chunked_forward_tick_by_tick`).
Streaming state lives in `Mamba3Caches`; `utils/cache.rs` detaches caches between windows.
See `../burn-mamba/CLAUDE.md` for SSM internals and `../burn/` for `burn` source.

### Data representation

MIDI parses (`midly`) into a **quantized note sequence** (`song/note_sequence`): per
quantized **musical step**, per each of 16 channels, a `SingleTickNotes` (129-wide note-on
+ note-off-after multi-hots — note-off is internal-only, deriving restrike — and a one-hot
instrument). Per lane, `assign_moving_hand_fingers` assigns each sounding key to one of
`note_on_fingers` (=8) **"fingers"**: an offline movement-minimising layout,
register-relabeled so finger index tracks pitch. (`assign_sticky_fingers` = the causal
fallback used for generation's streaming re-encode.)

**Stacked event representation (`expand_lane`) — the model does NOT consume musical steps
directly.** **Step** = one quantized slice of musical time; **tick** = one position the
model consumes. A step where `c` fingers change state (strike/relocation/release/restrike,
plus instrument change) is **serialized** into a **stack** of `c` ticks — one change per
tick, instrument first then fingers ascending. `c ≤ 1` = a single normal tick. **A step
spans ≥1 ticks; the settled (last) tick is the full step and the only one that renders.**

**Stack bit** (look-ahead): per-tick scalar — io input feature *and* sigmoid output head —
`1` iff **more stack ticks follow**, `0` on the settled tick and normal ticks. Drives the
frozen **clock** and, at generation, the per-lane freeze (a lane is settled once it emits
`0`).

`to_tensor` / `write_io_row` lay out `io_dim` as `[note_on (fingers·129) | restrike
(fingers) | instrument | stack (1)]` (`IoConfig::io_lengths`/`split`). **Phase-B held
keys**: a *resting* finger's key channel carries its **last-struck key** (input only — key
loss stays rest-masked), all-zeros before its first strike. The instrument is a **sustained
per-tick attribute**; its *change* is a stack event, and the leading instrument-set/no-note
tick doubles as the generation seed.

`--stage sanity` currently runs the V3 hand-frame feasibility analyzer
(`utils/frame_analysis`); the earlier dumps are commented in `main.rs::sanity` — uncomment
to re-run. `NoteSequenceConfig` sets quantization / TPQN / tempo; `IoConfig` the finger/bin
counts → `io_dim()` and the per-head loss weights.

### Training pipeline (custom, not Burn's `Learner`)

`train/` runs a hand-written **tokio async pipeline**: `midi_reader_worker` (glob → parse →
note-sequence, shuffled) → `prep_worker` (expand + segment + align + collection masks, all
host-side) → the trainer, which is the only stage that touches the device. Manual `AdamW`
steps over the autodiff backend, metrics to **TensorBoard**, model+optim persisted as
burnpack `.bpk` records via the `cli` helpers. The run lifecycle lives in `train_harness`
(the nested `RunConfig` + `resume` / `checkpoint_due` / `save_checkpoint` /
`clear`+`write_sentinel` / `runtime_capped`), so the `COMPLETE`-sentinel +
`max_runtime_secs`-restart protocol is in one place.

**TensorBoard planes** (`StepMetrics::scalar_planes`): `add_scalars(chart, series)` puts every
series of one call on **one chart** (each becomes a run dir `<chart>/<name>`), so charts are
the unit of separation and the tag prefix before the first `/` is the dashboard section.
Series share a chart only when they share a **unit and a range** — `loss/{total,nll,bit}`,
`joint/{changed,unmasked}`, `note_on/{gate,key,in_mask}`, `bit/{restrike,stack}`,
`instrument/acc`, `rim_gate/mean`, `curriculum/{frontier,window_cap}`, `optim/lr`. Everything
in `[0, 1]` is logged as a percentage, so no two planes disagree on scale; a new head's
metrics get their own chart rather than joining an unrelated one. `curriculum/frontier` plots
the gate's decision variable (the *product*, so it is not readable off `joint/changed`)
against `frontier_gate`, and `curriculum/window_cap` the live per-epoch cap against both
ceilings (`max_consecutive_windows` and the song's own window count).

**One epoch = one song.** Its aligned grid is sliced into `window_ticks`-long windows that
carry the SSM caches forward (truncated BPTT); the **final partial window is kept** —
hold-padded to the exact shape (repeat the last real tick, the same freeze the grid uses)
with the padded targets zero-weighted out of every head, so song endings train. The window
curriculum grows from 1 toward `max_consecutive_windows` as the transition-masked joint
rates clear `frontier_gate`.

**Windows, not whole songs.** The io is `16 × 1163` floats per tick, so a whole ~11.5k-tick
curriculum prefix would be ~850 MB host-side. `AlignedSong::window_io` materializes one
window (~14 MB at 192 ticks) as a single host buffer for one upload; the alignment itself
is resolved once into `AlignedGrid::locals` and every per-tick view (io, active, collection,
clock) is a gather off that one array, so they cannot drift apart.

**The set-phase** (`train/phases.rs`): one streamed song exercises a handful of the 122
instrument classes, so the rest of the readout would rot. Each synthetic batch element is a
song opening — all 16 lanes set a distinct instrument, then hold it — so 8 elements cover
the whole alphabet per iteration (lane 9 draws drums, matching the corpus convention).
Only the **hold** transitions are supervised: which instrument a song opens with is a free
choice, not a prediction, so training the select transition would teach a uniform prior the
corpus does not have. A `PhaseGate` probes and then skips the phase for a doubling run of
epochs while it stays healthy.

**Diagnostics per checkpoint** (`generation/render.rs`), all through the *same* rollout
loop so they cannot disagree on timing/cleaning/freeze: the free-run sample
(`generation-*.mid`), the **teacher-forced render** (`teacher-forced-*.mid` — real io in,
the model's own predictions out, so no drift is possible and what you hear is purely the
per-tick distribution), and once per run the **ground-truth reference**
(`quantized-song-*.mid`).

## Conventions

- **Shape-suffixed tensor names** (`x_bhpr`, etc.) backed by `assert_eq!` on `.dims()`,
  matching burn-mamba's notation. Burn `Tensor<N>` is rank-only (no `<B>`) because of the
  Dispatch backend.
- **Sanity guards**: `lib.rs` `DENY_NAN`/`DENY_INF` + `utils::sanity::sanity` (alias `san`)
  sprinkled through forward passes.
- `Precision`/`PRECISION_D_TYPE` in `lib.rs` set the working float type (f32 default).
- `crate::Error` (`lib.rs`, `thiserror`) wraps IO/`midly`/`soundfont`/glob/tokio errors;
  `crate::Result<E>` is the alias.
- `src/_main/` is binary-only; everything else is the `midi_gen` lib.
- Note burn's `Config` derive drops field attributes, so **every field is mandatory in the
  persisted JSON** — adding a config field requires a fresh `name--NNN` dir.
- **Commit messages**: runs always launch from a **clean working tree**, so the user asks
  for a commit message before each run. **Just write the message as text** (a title line +
  a short body) for the user to copy — do NOT run `git commit` or any git command to create
  the commit. End the message with the `Co-Authored-By:` trailer.

### Autodiff device discipline (gradient-free work)

**Policy: the autodiff device is touched ONLY by the model forward, the loss terms feeding
`loss.backward()`, and SSM cache carry. Everything gradient-free — metrics, logged-scalar
copies, sanity checks — runs on the inner (plain) backend.** Stray gradient-free work on
the autodiff device accumulates autograd nodes never backpropped (slower; a suspected
host-RAM-leak contributor).

- **`.detach()` / `.set_require_grad(false)` do NOT move a tensor off the autodiff
  device** — they only drop the grad graph; never rely on them to make a metric "plain."
- **The strip is `.inner()`** (device-side, no host sync) — but it **panics if the tensor is
  already off the autodiff backend**. `Device::inner()`/`Device::is_autodiff()` are safe
  anywhere.
- **Minimise the runtime check.** The only dual-topology fn is `regression_loss` (autodiff
  training AND the forward-only phase probe): capture `let is_ad =
  logits.device().is_autodiff();` once, strip via `crate::utils::strip_if(t, is_ad)`.
  Everywhere else is statically autodiff → call `.inner()` directly.
  `crate::utils::debug_assert_inner(&t)` audits "should be plain" in dev.
- **`Transaction` must be homogeneous** — it dispatches on the FIRST registered tensor's
  kind and unwraps the rest as that kind; mixing autodiff + plain panics. Register only
  inner tensors (the trainer's `StepMetrics::read` is the big one).
- **The only legitimate non-cache grad-strips**: the loss *target* constant
  (`inputs.clone().detach()`, on the logits' device) and *frozen parameters* — which must be
  `Param::from_tensor(t).no_grad()`: `Param::from_tensor` **re-enables grad tracking**,
  silently undoing a pre-applied `set_require_grad(false)`.
- **The checkpointing strategy is part of tensor identity**: binary ops panic on mixed
  strategies (*"Autodiff strategy mismatch: Balanced vs None"*), and `Tensor::from_inner`
  **preserves the source's strategy** — a from_inner-lifted tensor can never meet a
  `.gradient_checkpointing()` model. Constants for the train device must be **created on
  it** (`from_data`/`from_floats` with `&train_device`; host round-trip fine at startup).

**Live burn bug** (filed upstream; pinned in `loss/tests.rs::autodiff_implicit_recast`): an
**Int/Bool → Float cast** (`argmax(..).float()`, `bool.float()`) **implicitly re-promotes**
a tensor reporting `is_autodiff() == false` back onto the autodiff backend. Rule: **strip
with `.inner()` BEFORE any `argmax/comparison → .float()` chain**. A *"tensors are not on
the same backend"* panic in a metric = suspect this first.

## Tests

Everything runs on the **flex/CPU** backend (default features). **Never** add a
`backend-*`/CUDA feature to a test run; never launch training from a test.

**Layout** — two layers, both in the lib under `#[cfg(test)]`:
- **Unit** — sibling `name/tests.rs` per module (`#[cfg(test)] mod tests;`), for pure logic
  and minimal single-tensor checks. `use super::*` re-exports the parent's imports (don't
  re-`use burn::prelude::*`— it warns) and reaches private items.
- **Integration** — `src/integration/` builds *tiny real models* end to end. `mod.rs` holds
  the shared builders (`tiny_io_ar_config`: 1 Mamba layer, `d_model = 2`, both rims
  factored; `ar_caches`; in-memory MIDI/song helpers; `aligned`/`aligned_window`). Covers
  the alignment + freeze, the head stack + backward, the tail-padding contract, an AdamW
  convergence loop, and generation cleaning.

**Hints.**
- Flex tensors: `Device::default()` (plain); `.autodiff()` for `backward` tests. Read back
  via `.into_data().iter::<f32>()` / `.into_scalar::<f32>()`.
- **Hand-derive** every expected value from the documented formula (BCE@logit 0 = `ln 2`,
  uniform-`n` NLL = `ln n`) — never pin whatever the code returns.
- `Tensor::<D>::from_floats` needs a rank-`D` literal; from a flat `&[f32]` build rank-1
  then `.reshape([...])`.
- **Effects are isolated at the parse boundary** — `notes_sequence` takes an in-memory
  `Smf`, so tests build songs directly. Keep that boundary: push any new file/CUDA effect
  out of the core.
- A toy io layout must keep `note_on_bins = 129` if the test uses real MIDI key numbers
  (`set_on`); shrink `note_on_fingers`/`instrument_bins` instead.
- Prefer **deterministic** assertions: greedy/argmax decode, one-hot weights, or seeded
  `ChaCha8Rng`. Making an internal item `pub(crate)` to test it is fine.
