# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

A Rust application that **generates MIDI songs with a Mamba-3 SSM**. Two-stage model: a
VQ-VAE compresses each tick of an **event-serialized ("stacked") note representation**
(see Data representation) into a latent code, and an autoregressive Mamba-3 predicts the
next latent. Both stages use the SSM core from the sibling crate
[`burn-mamba`](../burn-mamba/CLAUDE.md) (path dependency at `../burn-mamba`) on the
[Burn](https://github.com/tracel-ai/burn/) framework. Test corpus = RuneScape `.mid`
files (`MIDI_FILES_PATTERN` in `lib.rs`): **415 songs**, **4902 note-bearing lanes**; a
"lane" = one note-bearing MIDI channel of one song — the AE's per-lane training unit
(silent/instrument-only lanes skipped, `MiniEpoch::lane_has_any_note`).

## Cargo Commands

```bash
# default features = flex (CPU) backend
cargo check
cargo test --lib --features "check-inf,check-nan"
```

- **Manual runs**: all non-test runs are slow and always executed by the user, via CUDA,
  e.g. `cargo run --release --features "backend-cuda,fusion" -- --stage ae --training --artifacts-path "$ARTIFACTS"`.
  Long runs sit in an outer bash `while` loop: training self-finalizes after
  `max_runtime_secs` (~2h, right after a checkpoint), exits, and the loop relaunches —
  resuming model/optim/step + lane scores from disk (sheds the host-RAM leak). A
  `COMPLETE` sentinel is written **only** on finishing all `num_epochs` (tells the loop
  "done" from "time-finalized, relaunch").
- **Rough costs**: parse one `.mid` ~200 ms; inference forward over a song's lanes
  ~10–20 s (so catalogs are built by parsing — always, fully — while scoring is
  gated/limited). Training ~700 ms/epoch with fusion+autotune (~85% GPU util; autotune
  off ≈ 1.7× slower).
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
- **Host-RAM leak** (distinct from the VRAM cap): long runs leak *host* RAM and slow
  down; root cause unknown, mitigated (not fixed) by the restart loop — so all volatile
  state must survive a restart (hence on-disk lane scores/catalog).
- **Per-run artifact dir** (`name--NNN/`, files stage-prefixed `ae-`/`ar-`): model/optim/
  step records, `tensorboard/`, `…lane_scores.txt` + `…lane_catalog.txt`,
  `ar-zcache/` + `ar-zcache_catalog.csv` (AR ẑ cache; NOT wiped on `-r`),
  `…training_state.json`, `…COMPLETE` sentinel.

## Entry Point & Configs

`src/main.rs` is the dispatcher: **uncomment one `run_*` call** (`run_training_auto_encoder`,
`run_training_auto_regressive`, `run_generation`, or the sanity dumps). Each pulls a
hardcoded config from `src/_main/config/` (binary-only): `auto_encoder/a.rs`
(`config_00..02`), `auto_regressive/a.rs`, `generation/a.rs`. Numbered configs = named
experiments; artifacts/TensorBoard go under `/shared/artifacts` (`utils::ARTIFACT_DIR`),
each run creating a fresh `name--NNN` subdir.

## File Map

A leaf module is either `name.rs` or, with tests, `name/mod.rs` + sibling `name/tests.rs`
(§Tests; test files omitted).

```text
src/
├─ lib.rs                # crate root: MIDI_FILES_PATTERN, Error/Result, Precision
├─ main.rs               # dispatcher — uncomment one run_*
├─ _main/config/         # binary-only experiment configs: {auto_encoder,auto_regressive,generation}/a.rs
├─ auto_encoder/
│  ├─ auto_encoder       # SoftVqVaeModel = Encoder → Codebook (soft-VQ) → Decoder; mod = forward_regression;
│  │                     #   regression = per-head loss/metric units (each ↦ (autodiff term, head struct); strip
│  │                     #   discipline local per unit) composed by regression_loss into nested RegressionOutputVae
│  ├─ clock              # synthetic positional clock (default-off, AE+AR independent); ClockCursor stack-bit timing
│  ├─ data               # OuterConfig: io layout (4-way split), head weights, FingerLayout
│  ├─ instruments        # program ↔ class-index tables (114 non-drum + 7 drum)
│  ├─ lane_hunter        # loss-hunting lane sampler = SOLE AE loader; new (file I/O) delegates to from_songs (in-memory)
│  ├─ lane_score         # per-(song,channel) lane loss tracker + catalog (CSV-persisted)
│  ├─ note_sequence      # parse(Smf) → fingers (assign_moving_hand_fingers) → expand_lane (stack) → to_tensor
│  └─ train/             # AE training. mod = TrainingConfig + train/infer entries (re-exports data::*);
│     │                  #   data = MiniEpoch/NotesPatch (last chunk hold-padded to patch_dim, valid_len-masked) + song readers (from_single_song_stacked);
│     │                  #   phases = synthetic set/silence phases + PhaseGate/phase_gate_decision;
│     └─                 #   trainer = Env (immutable) / TrainerState (mutable) epoch driver, model threaded by value
├─ auto_regressive/
│  ├─ auto_regressive    # AutoRegressive model; codebook_ce_loss (Regime B); teacher-forced forward_regression
│  ├─ data               # InnerConfig: per-channel z / codebook widths (×16 channels)
│  ├─ generation         # z-space per-tick rollout w/ per-lane freeze; SmfState::clean_decoded_latents(DecodeSource, CleanMode); build_aligned_seed_patches
│  ├─ regression_output2.rs  # AR loss wrapper struct
│  └─ train/             # AR training. mod = TrainingConfig + ZCacheConfig + async train entry (re-exports data::*);
│     │                  #   data = ArGridPlan (expand/segment) → encode_song_lane_z_hat (AE encode, the only GPU part)
│     │                  #          → align_z_hat + build_sidecars (global-grid alignment; segment_steps);
│     │                  #   z_cache = on-disk ẑ cache: FNV ae/layout identity, burnpack blob, CSV catalog,
│     │                  #          loader + cacher workers (CPU-only, see §z-cache);
│     └─                 #   trainer = Env/TrainerState epoch driver (mirrors the AE trainer) + tail-window hold-pad/mask helpers
├─ utils/
│  ├─ auto_encode.rs     # AE reconstruction render (reconstruct_song): stacked → settled-tick collapse
│  ├─ cache              # SSM cache detach + clone/blend_caches (per-lane freeze) + broadcast_batch
│  ├─ device             # runtime dtype (dev-f16); strip_if/.inner() autodiff discipline
│  ├─ finger_bands       # `--stage sanity`: transition-rarity symbol/perplexity diagnostic
│  ├─ finger_count.rs    # `--stage sanity`: corpus max simultaneous note-on
│  ├─ frame_analysis     # `--stage sanity`: V3 hand-frame feasibility diagnostics; settled_step_masks = the in-mask-mass readout's reference
│  ├─ note_sequence.rs   # async MIDI reader driver
│  ├─ quantization.rs
│  ├─ sanity.rs          # DENY_NAN/DENY_INF finite guards (`san`)
│  └─ stack_dump.rs      # `--stage sanity`: stacked-grammar dump for one song
├─ cli                   # AppArgs (pico-args); checkpoint prune/load; ParamId restore + optim-record GC on load; Stage::parse
├─ loss                  # bce / nll / gate_key / restrike heads + accuracy readouts
├─ sampling              # DecodeSource (Sampled/Greedy/RealIo) + host/tensor multinomial/binary/finger-collapse decode
└─ train_harness         # shared AE/AR run lifecycle: RunConfig (nested in both TrainingConfigs) + resume/checkpoint_due/save_checkpoint/sentinel/runtime_capped over cli's primitives
```

## Architecture

### The blocks are STATEFUL — past state is an input, future state is an output

**`Encoder`, `Decoder`, and the AR are each a Mamba-3 SSM with a carried recurrent state,
not a memoryless function.** It is a standing trap to reason as if they were stateless —
encoder as `notes ↦ ẑ`, decoder as `z ↦ output`. That picture is *false* and has cost us
real ideas. (The one **exception is the `Codebook`**: soft-VQ is a genuinely memoryless
per-tick map `ẑ_t ↦ (z_t, probs_t)`.)

```text
Encoder:  (notes_t , prev_t , state_{t-1})  ↦  (ẑ_t , state_t)
Codebook: ẑ_t                               ↦  (z_t , probs_t)          # stateless
Decoder:  (z_t     , prev_t , state_{t-1})  ↦  (output_t , state_t)
AR:       (z_{t-1} , state_{t-1})           ↦  (code_dist_t , state_t)
```

`prev_t` = **prev-tick conditioning** (`CommonConfig::prev_tick`, default ON; not
record-compatible with `false`): the previous io tick — teacher-forced `notes_{t-1}` in
training (`shift_prev3`: zeros at song start, boundary carried across windows alongside
the caches by every teacher-forced loop, sweep/recon/AR-encode identically), the previous
**cleaned** decoded tick at generation, the held tick itself at the `step_infinite` fixed
points. Both rims consume it as an input concat (embedded through the shared key
alphabet, after the clock); the decoder additionally has a **gated rim copy** (see
§Formulas) so a hold is structurally "temporal off, copy on" — no learned zeroing of
`out_proj` — and `z` alone vetoes copy persistence during rests. Division of labor:
**rim copy owns holds, input concat owns deltas, state owns addressing** —
identity-for-holds and delta computation stop costing state capacity (the rim
realization of design item "G").

- **The carried state is *also* an input** — much larger and richer than the per-tick
  input; a head's per-tick input is the *small* part of what it conditions on.
- **The state is *also* an output** — choosing a representation is choosing what gets
  latched into state, not just what fits the visible io width.
- **So "minimal / sufficient" is the wrong yardstick.** A layout that looks redundant to
  a stateless counter can be far *easier* for a stateful block — inertia and continuity
  do the work. Live examples: **moving-hand fingers** keep each finger↔key assignment
  stable across rests (parked finger, low state churn); the **stack expansion** turns a
  chord (one big latent jump) into a run of atomic single-finger changes. **When a design
  "feels redundant," check whether it buys state continuity before rejecting it** (we
  nearly rejected sticky fingers on minimality grounds).
- The AR rarely needs this reminder, but its `z_{t-1}` input is likewise the small part;
  the seed exists to put its rolled state somewhere useful before free-running.

### The design hypothesis: `z` is a *command*, not a projection

**The encoder and decoder co-learn a "command grammar": the encoder tracks, in its own
state, what the decoder's state already holds, and emits only a minimal `z_t` — the
*command* that moves the decoder from its current reconstruction to the next.** The
opposite of a stateless autoencoder, where `z` must be a *projection* — a self-contained
bottleneck code carrying the full tick.

- **`z` is small on purpose.** A command grammar wants a narrow `z` and a small codebook:
  most of what the decoder needs is already in its state; the command names the delta. A
  wide `z` is the stateless-projection failure mode. The V2 stack expansion is the
  hypothesis made literal: atomic single-finger *commands*, small reusable deltas.
- **Codebook usage IS state management.** The transition-rarity diagnostic found codebook
  ppl is ~98% *state-addressing* (which command, given the state), ~2% raw per-tick input
  — and the correct reaction was "good, lean on the state," not "shrink the state." A
  code's meaning is *contextual*: the same code is a different musical event depending on
  the decoder state it lands in.
- **The two states must stay in sync — that's the training job.** A cold onset is hard
  precisely because the decoder state is least primed there — watch tail reconstruction.
- **Evaluation**: never judge `z`/codebook width by "can this code hold one tick"
  (projection yardstick); judge "is this a sufficient *command alphabet* over the
  decoder's state trajectory."

### Two-stage pipeline

```text
MIDI (.mid) ──parse(midly)──► quantized note sequence ──► [Stage 1: VQ-VAE] ──► latents
latents ──► [Stage 2: autoregressive Mamba-3 ──►──latents──►[VAE decoder]──decode──►generated MIDI
```

- **Stage 1 — Auto-encoder** (`src/auto_encoder/`, `SoftVqVaeModel`): a soft **VQ-VAE**
  (per-component math in §Formulas). `Encoder` (in-proj → `Layers<Mamba3>` → latent
  `Linear`) → `ẑ`; `Codebook` = **soft** VQ (softmax over squared distances, learnable
  temperature `tau_logit`) → `z` (the AR's input/target is this blended
  `z = probs·codebook`); `Decoder` (in-proj → `Layers<Mamba3>` → out-proj + the gated rim
  paths) reconstructs. `CommonConfig::key_factor_dim = Some(d_k)` routes the per-finger
  128-key blocks through a **shared key alphabet** on both rims so pitch structure is
  learned once across fingers; `None` = dense (not record-compatible across the switch).
  Output splits 4-way (`OuterConfig::split`): **note-on / restrike / instrument /
  stack**. Note-on = 8 polyphony "fingers", each a **gate×key split**: sigmoid `gate`
  ("on?") × 128-key softmax ("which key") — detection and pitch decoupled
  (`note_gate_pos_weight`, `note_key_loss_weight`). **restrike** = per-finger sigmoid bit
  (re-articulation while note-on stays high). **stack** = per-tick sigmoid bit
  (look-ahead, below). Loss = the §Formulas head sum: the bit heads pos-weighted against
  all-zero collapse (with logged recall), the codebook **usage/sharpness regularizer**
  (`OuterConfig::codebook_{sharpness,usage}_weight`), all folding in the per-tick
  **transition weight** (`transition_loss_weight`: changed ticks > holds; `1.0` = off).
  The AE trains **one lane at a time on its stacked tick stream**; the quality metric is
  the per-tick JOINT correctness (§Formulas), split note-bearing/silent, and
  **settled-tick** (per-musical-step) — the apples-to-apples number.
- **Stage 2 — Auto-regressive** (`src/auto_regressive/`, `AutoRegressive`): in-proj →
  `Layers<Mamba3>` → `RmsNorm` → out-proj — a **discrete code prior over the soft-VQ
  codebook ("Regime B")**. Input = previous tick's continuous `z` per channel; output =
  per-channel categorical over `codebook_size`; target = the AE's soft `probs`; loss =
  soft-target CE (`codebook_ce_loss`), optionally re-weighted by active/transition knobs.
  Both io rims can share a **lane-invariant alphabet** across the 16 channel slots
  (§Formulas): input-side an optional shared `Linear(latents_per_channel→d_z)` per slot
  (`latent_factor_dim`); output-side a factored code readout (`code_factor_dim`), with
  `E'` optionally **tied to the frozen AE codebook** (`tie_code_unembed`; `d_c` = AE
  `latent_dim`, sourced in `ar_launch` — like `latent_factor_dim`, re-sourced to the
  AE's actual latent width when enabled; the soft target is itself a dot-vs-codebook
  softmax, so the tied readout matches the target's parametrization). `None`/`false` =
  dense; not record-compatible across the switch. **`prev_copy`** adds the **two-gate
  rim copy** (§Formulas, the AE decoder's rim-copy analogue over the hold/freeze-
  dominated grid): a copy path re-emits the input tick's own code assignment
  (`g_copy·β·ẑ_in·E'`, β = 2/τ frozen from the AE) against the gated temporal logits
  (`g_tmp`) — holds/freezes structurally free, the temporal path owes only transition
  deltas, no learned zeroing on freezes; requires the tie. Training logs KL-normalized
  accuracies: `acc`/`acc_active` plus the **transition-masked** populations
  (`acc_transition`, split `_stacked` own-or-prev stack bit vs `_isolated`) — the
  genuine-work rate, since holds are ~free under the copy; the window curriculum gates
  on **`acc_transition ≥ 70%`** (NaN — a window with no transitions — also advances, so a
  silent/hold-only stretch never stalls it). It deliberately does NOT gate on `acc_active`,
  which the copy path inflates.
  Operates on all 16 channels **globally aligned** (`ArGridPlan`+`align_z_hat`,
  **batch_size = 1**): lanes' stacked streams are encoded in-distribution, then placed on
  a shared grid where a musical step spans `D = maxᵢ cᵢ` ticks — a lane serializes its
  `cᵢ` change-ticks then **freezes** (repeats its settled `z` + target code). It reads
  raw musical-step `ChannelsNotes` and does the expansion/alignment itself.
- **Generation** (`auto_regressive/generation.rs`, `generate_songs`): joint **z-space
  per-tick rollout** (batch_size = 1). Per tick: `AR(clean_z)` → predicted code →
  dequantize (`z = probs·codebook`, on-hull) → **peek-decode** (state discarded) →
  **clean** (erase non-strike finger movement, force instrument one-hot; emit MIDI via
  `SmfState::clean_decoded_latents`) → **re-encode** the cleaned tick → next `clean_z` →
  **real-decode** `clean_z` (decoder state advances here). All three AE calls per tick
  take `prev` = the previous tick's cleaned io (`last_clean_info`, zeros at t=0). A
  **frozen** lane (settled while another still stacks) re-feeds its stored `clean_z` and
  keeps its `last_clean_info` slice pinned, its enc/dec cache slices
  reverted via `utils::cache::clone_caches`/`blend_caches`. Clock frozen across a stack;
  only settled ticks render; the AR clock (when enabled) is fed per step at the
  *consumed* tick's step index (tick t−1 — training pairs each input tick with its own
  clock position). A teacher-forced **seed** (`build_aligned_seed_patches`,
  `sample_seed_ticks`) feeds the song's leading aligned ticks before free-running,
  escaping the silence fixed-point.

### Formulas

The canonical per-component math (matches the code; update together). Notation: `σ` =
sigmoid, `H` = entropy, `⊙` = elementwise, `[a | b]` = feature concat, `?(·)` =
config-optional, `x` = the **last Mamba layer's output** (`d_model`), `mamba(·)` =
`Layers<Mamba3>` with carried caches. Every loss is a **weighted mean**
`wmean[w](v) = Σ w·v / Σ w` — re-weighting shifts per-element shares, not the loss scale.

**Shared key alphabet** (`key_factor_dim = Some(d_k)`; identity when `None`) — used by
the encoder input, the decoder prev embed, and the decoder readout:

```text
embed   E(tick)      : per finger [rest | keys·E] ⧺ tails      # Linear(keys→d_k) shared over fingers; rest bin + restrike/instr/stack/clock tails dense
readout logits[f,k]  = q_f · E'_k + b_k                        # expand_keys: per finger [rest | query(d_k)] → [rest | 128]; _nobias drops b_k
```

**AE forward** (`auto_encoder/auto_encoder/mod.rs`; enc/dec E's and the decoder's
`prev_key_embed` are three separate alphabets):

```text
ẑ_t     = ?RmsNorm( latent( mamba_enc( in_proj([E(x_t) | clock_t | E(prev_t)]) ) ) )
probs_t = softmax_c( −‖ẑ_t − code_c‖² · τ⁻¹ ),   τ⁻¹ = exp(−tau_logit) + 1
z_t     = probs_t · codebook                     # dequantize(probs) = the same blend; both ẑ and rows L2-normalized first when is_unit_norm (MANDATORY true)
P_t     = E_prev(prev_t)                         # embedded ONCE, two consumers below
x       = mamba_dec( z_in_proj([z_t | clock_t | P_t]) )
g_tmp, g_copy = σ(path_gate_proj(x))             # halves; per finger (bcast over its keys + restrike) + 1 instr + 1 stack scalar; init-open
g_sil   = σ(gate_proj(z_t))                      # per finger, bare z (clock stripped); instr/stack slots pinned 1; init-open
recon_t = g_sil ⊙ [ g_tmp ⊙ expand(out_proj(x)) + g_copy ⊙ expand_nobias(prev_combiner(P_t)) ]
        + z_to_out(z_t)                          # always-on content skip, bare z, bias-free
```

**AE loss** (`regression.rs` heads; each folds `tick_w`;
`bce(ℓ, b) = (1−b)·ℓ − log σ(ℓ)` = BCE of logit `ℓ` against bit `b`):

```text
tick_w      = (changed_from_prev_tick ? transition_loss_weight : 1) · valid_mask     # window tick 0 counts as changed; padded tail ticks = 0
gate BCE    = wmean[(active ? gate_pos_w : 1)·tick_w]( bce(ℓ, active) )              # ℓ = gate logit, active = target finger sounding
key NLL     = wmean[active·tick_w]( −log softmax₁₂₈(true key) )                      # rest fingers excluded
restrike    = wmean[(bit ? restrike_pos_w : 1)·active·tick_w]( bce(ℓ, bit) )         # supervised on active fingers only
stack       = wmean[(bit ? stack_pos_w : 1)·tick_w]( bce(ℓ, bit) )                   # supervised on every tick
instr NLL   = wmean[tick_w]( −log softmax(true class) )
mi          = λ_sharp · mean_t H(p_t) − λ_use · H(p̄)          # p̄ = mean probs over (b,t); usage ppl = exp(H(p̄)), tick ppl = exp(mean_t H(p_t))
loss        = note_loss_scale·(gate + key_w·key) + restrike_w·restrike + instr + stack_w·stack + mi
```

Frontier **joint** metric (metric-only): a tick is correct iff ALL fingers gate+key
argmax-correct AND instrument argmax-correct; split note-bearing/silent populations
(empty population = vacuous 1.0 with count 0 ⇒ callers skip it), `settled` = next tick's
target stack bit is 0; the curriculum gate advances on `min(active, silent)`. Plus
**transition-masked** populations (readout only, never gated): the joint rate over
`changed` ticks (io ≠ prev tick, same mask convention as `transition_loss_weight` — the
copy-mode-agnostic "genuine work" rate; holds are ~free under the prev-tick copy), split
`stacked` (own OR prev target stack bit set = inside a multi-tick stack, the
dense-rapid-change hard case) vs `isolated` (single-change steps). Plus the **in-mask
probability mass** readout (`acc_note_on_in_mask`, metric-only): key-softmax mass on
pitch classes inside the lane's settled running collection
(`utils/frame_analysis::settled_step_masks`, carried per tick on
`NotesPatch::collection`) — "did the model DISCOVER the scale by itself?"; the reference
masks feed metrics ONLY, never io and never the loss (the standing V3 io principle:
io/loss carry codec-minimal MIDI-derivable content, no analyzer annotations).

**AR forward + loss** (`auto_regressive/auto_regressive/mod.rs`; lane-shared alphabets
are identity when dense):

```text
emb     = [z_ch · Emb]₁₆                          # latent_embed: Linear(lpc→d_z) shared over the 16 channel slots
x       = RmsNorm( mamba_ar( in_proj([emb_t | clock_t]) ) )
tmp[ch] = q_ch · E' + b                           # expand_codes(early_out_proj(x)); code_unembed shared over slots; E' frozen = AE codebookᵀ when tie_code_unembed
copy[ch]= β · (ẑ_ch · E')                         # prev_copy two-gate rim: ẑ = the RAW input slot z L2-normalized; bias-free;
                                                  #   β = 2·τ⁻¹ frozen from the AE tau (softmax(β·ẑ·e_c+b) ≈ the input's own soft assignment)
y_t[ch] = g_tmp[ch]·tmp[ch] + g_copy[ch]·copy[ch] # g halves = σ(path_gate_proj(x)), init-open; y = tmp when prev_copy off (requires tie)
CE_t,ch = −Σ_c target_probs_{t+1,ch,c} · log softmax_K(y_t,ch)   # teacher-forced shift: input z_t ↦ AE soft probs of tick t+1
loss    = wmean[w](CE)                            # w: active/transition re-weighting; hold-padded tail ticks = 0
```

**Clock** (`auto_encoder/clock`): per period `p`, the pair
`sin/cos(TAU · (t mod p) / p)`; `t` advances once per musical step —
`ClockCursor` advances iff the *previous* tick's stack bit was 0.

**Generation per-tick** (`generation/mod.rs`; all AE calls take `prev = last cleaned tick`):

```text
AR(clean_z_{t-1}) → probs → dirty_z = dequantize(probs) → peek-decode (cache discarded)
→ clean (sample/greedy → hard 0/1 io, MIDI emitted) → clean_z_t = codebook(encode(clean_tick))
→ real-decode clean_z_t (decoder cache advances);   frozen lane: re-feed stored clean_z + prev, revert its cache slice
```

### Mamba-3 usage

Both stages use `Layers<Mamba3>` (via `LayersBuilder::<Mamba3Config>`) with
`Mamba3SsdPath::SerialRecalculated(None)` and `RotationKind::Complex2D`. `forward()` =
chunked/parallel (training); `step()` = recurrent decode. Streaming state lives in
`Mamba3Caches`; `utils/cache.rs` detaches caches between segments. See
`../burn-mamba/CLAUDE.md` for SSM internals and `../burn/` for `burn` source.

### Data representation

MIDI parses (`midly`) into a **quantized note sequence** (`auto_encoder/note_sequence.rs`):
per quantized **musical step**, per each of 16 channels, a `SingleTickNotes` (129-wide
note-on + note-off-after multi-hots — note-off is internal-only, deriving restrike — and a
one-hot instrument). Per lane, `assign_moving_hand_fingers` assigns each sounding key to
one of `note_on_fingers` (=8) **"fingers"**: an offline movement-minimising layout,
register-relabeled so finger index tracks pitch. (`assign_sticky_fingers` = causal
fallback for ad-hoc/generation ticks.)

**Stacked event representation (`expand_lane`) — the model does NOT consume musical steps
directly.** **Step** = one quantized slice of musical time; **tick** = one position the
model consumes. A step where `c` fingers change state (strike/relocation/release/restrike,
plus instrument change) is **serialized** into a **stack** of `c` ticks — one change per
tick, instrument first then fingers ascending — so a cold chord onset becomes a run of
small low-churn transitions. `c ≤ 1` = a single normal tick. **A step spans ≥1 ticks; the
settled (last) tick is the full step and the only one that renders.**

**Stack bit** (look-ahead): per-tick scalar — io input feature *and* sigmoid output head —
`1` iff **more stack ticks follow**, `0` on the settled tick and normal ticks. Drives the
frozen **clock** (advances once per musical step: `ClockCursor::positions_ticks` advances
iff the *previous* tick's bit was `0`, so a stack is known at its first tick) and, at
generation, per-lane freeze (a lane is settled once it emits `0`).

`to_tensor` lays out `io_dim` as `[note_on (fingers·129) | restrike (fingers) | instrument
| stack (1)]` (`OuterConfig::io_lengths`/`split`). **Phase-B held keys**: a *resting*
finger's key channel carries its **last-struck key** (input only — key loss stays
rest-masked), all-zeros before its first strike. The instrument is a **sustained per-tick
attribute**; its *change* is a stack event — no null/instrument-change block; the leading
instrument-set/no-note tick doubles as the generation seed.

`--stage sanity` currently runs the V3 hand-frame feasibility analyzer
(`utils/frame_analysis`); the earlier dumps (finger histogram, stacked-grammar sample,
finger bands, …) are commented in `main.rs::sanity` — uncomment to re-run. `NoteSequenceConfig` sets quantization /
TPQN / tempo; `OuterConfig` (`auto_encoder/data.rs`) the finger/bin counts → `io_dim()`,
`latent_dim`, `patch_dim`, head weights. `InnerConfig` (`auto_regressive/data.rs`) = the
AR's `latents_per_channel` + `codebook_size`, both sourced from the trained AE in
`ar_launch`.

### Training pipeline (custom, not Burn's `Learner`)

`*/train/` run a hand-written **tokio async pipeline**: `midi_reader_worker` (glob →
parse → note-sequence, shuffled) feeds `async_channel`s, then manual `AdamW` steps over
the autodiff backend, metrics to **TensorBoard**, model+optim persisted as burnpack `.bpk`
records via the `cli` helpers. Both trainers share their **run lifecycle** through
`train_harness`: the nested `RunConfig` (seed/epochs/LR/checkpoint cadence/runtime cap/
sample song) both `TrainingConfig`s embed, plus `resume` / `checkpoint_due` /
`save_checkpoint` / `clear`+`write_sentinel` / `runtime_capped` over `cli`'s primitives —
so the `COMPLETE`-sentinel + `max_runtime_secs`-restart protocol lives in one place. The
**AE** trains **one lane at a time** (batch dim = songs, not the 16 channels) on the lane's
stacked stream (`MiniEpoch::from_single_song_stacked`), served by the loss-hunting
`lane_hunter` (sole AE loader). The AE loop is decomposed in `train/trainer.rs`: an
immutable `Env` (configs, devices, clocks, synthetic-phase inputs, paths, sample song) + a
mutable `TrainerState` (optim, counters, `PhaseGate`s, writers, lane machinery), the model
threaded by value through `run_epoch` → synthetic phases → `train_lane_batch` →
change-phase → checkpoint. The **AR** mirrors that decomposition (`train/trainer.rs`: `Env` /
`TrainerState`, one song per epoch, model + per-epoch caches threaded by value through
`run_epoch` → `train_window` → `run_checkpoint`), building its aligned per-song grid with
`ArGridPlan`/`align_z_hat` (`train/data.rs`, batch_size = 1), served by the `z_cache`
loader (§z-cache). Sequences stream in
`inner_patch_dim` windows carrying SSM caches forward (truncated BPTT); the **final partial
window is kept** — hold-padded to the exact window shape (freeze-style settled repeats, one
JIT kernel) with the padded target ticks zero-weighted out of the CE (`weighted_mean`
excludes them from numerator and denominator), so song endings train. Song tails are likewise
kept on the AE side (`from_single_song_stacked`) and the sanity dump (`from_single_song`),
hold-padded with `NotesPatch::valid_len` masking.

### The AR `ẑ` disk cache (`auto_regressive/train/z_cache`)

The AR's per-epoch cost was dominated by re-running the **frozen** AE encoder over the
whole song (~20s at `max_consecutive_inner_patches=20`, ~40s at 40) on *every* revisit
(~320/song). Since the AE is frozen for the run and the encode path is deterministic (no
dropout, no RNG), the result is a pure function of (AE weights, data layout, song) — so it
is computed **once ever** and cached.

- **What**: the **whole song's aligned `ẑ`**, uncapped — never a per-window slice and never
  capped by `max_consecutive_inner_patches`, so the cache is config-independent (raising
  that knob is a non-event) and a partial cache never needs *extending*. That matters
  because the encoder is causal + **stateful**: a window cannot be encoded without the
  state at its start. Causality makes any prefix of a cached grid exact ("cache whole,
  slice N").
- **Why `ẑ` and not `z`/`probs`**: `probs` is `codebook_size`-wide (512) vs `latent_dim`
  (32) — ~250MB/song vs ~8MB (~3.5GB corpus-wide). The trainer recovers both with
  `Codebook::forward`, sound because that is a pure per-row map, so
  `align(codebook(ẑ)) == codebook(align(ẑ))` (pinned by
  `integration/ar_z_cache::codebook_commutes_with_freeze_alignment`). The
  `active/transition/stacked/clock` sidecars are **recomputed**, not stored.
- **Storage**: burnpack `.bpk` via the **low-level `burn_pack::Reader`/`Writer`** (as
  `cli::load_optim` does) — NOT a `Module` record, which would need a `&Device` at load
  (building CUDA tensors inside the loader worker) and a known shape before `load_record`.
  Payload is always f32 so `dev-f16` does not invalidate it. Writes are temp+rename.
- **Identity**: every blob and catalog row is gated on `ae_hash` (FNV-1a over
  `ae-model.bpk` + `ae-model_config.json`) **and** `layout_hash` (over `NoteSequenceConfig`
  + `OuterConfig` — these change `ẑ` without changing the AE). A mismatch = miss = re-encode
  + overwrite, so stale entries self-heal and a changed AE degrades to today's behaviour for
  one pass. FNV, not `DefaultHasher` (not stable across Rust releases).
- **Catalog** (`ar-zcache_catalog.csv`) is the sole authority — the cache dir is **never
  scanned**. Mirrors `LaneCatalog` (skippable header, malformed rows dropped, new columns
  appended last). Saved after **every** blob flush, which is what makes the cache survive a
  `SIGKILL` at the 2h cap; blob renamed *then* catalogued (the reverse would leave a row
  pointing at nothing).
- **Pipeline**: `midi_reader_worker → z_cache_loader_worker → trainer → z_cacher_worker`,
  all `bounded(2)`. Both new workers are **CPU-only** (expand/segment/sidecars/disk); every
  GPU op (encode on a miss, codebook on both paths) stays on the trainer thread — one CUDA
  stream (`max_streams=1`), so nothing may overlap the train step. The cacher is **drained,
  not aborted** at shutdown (an abort at the runtime cap would discard a just-computed
  encode). `upload_and_quantize` chunks the codebook over ticks: a whole 7680-tick prefix
  would transient ~1GB+ against the ~4.6GB silent-OOM budget.
- **Knobs**: `ZCacheConfig { read, write, max_bytes }`, nested in the AR `TrainingConfig`.
  Note burn's `Config` derive drops field attributes, so every field is mandatory in the
  persisted JSON — adding a config field requires a fresh `name--NNN` dir (long-standing).

## Conventions

- **Shape-suffixed tensor names** (`x_bhpr`, etc.) backed by `assert_eq!` on `.dims()`,
  matching burn-mamba's notation. Burn `Tensor<N>` is rank-only (no `<B>`) because of the
  Dispatch backend.
- **Sanity guards**: `lib.rs` `DENY_NAN`/`DENY_INF` + `utils::sanity::sanity` (alias
  `san`) sprinkled through forward passes.
- `Precision`/`PRECISION_D_TYPE` in `lib.rs` set the working float type (f32 default).
- `crate::Error` (`lib.rs`, `thiserror`) wraps IO/`midly`/`soundfont`/glob/tokio errors;
  `crate::Result<E>` is the alias.
- `src/_main/` is binary-only; everything else is the `midi_gen` lib.
- **Commit messages**: runs always launch from a **clean working tree**, so the user asks
  for a commit message before each run. **Just write the message as text** (a title line +
  a short body) for the user to copy — do NOT run `git commit` or any git command to create
  the commit. End the message with the `Co-Authored-By:` trailer.

### Autodiff device discipline (gradient-free work)

**Policy: the autodiff device is touched ONLY by the model forward, the loss terms
feeding `loss.backward()`, and SSM cache carry. Everything gradient-free — metrics,
logged-scalar copies, sanity checks — runs on the inner (plain) backend.** Stray
gradient-free work on the autodiff device accumulates autograd nodes never backpropped
(slower; a suspected host-RAM-leak contributor).

- **`.detach()` / `.set_require_grad(false)` do NOT move a tensor off the autodiff
  device** — they only drop the grad graph; never rely on them to make a metric "plain."
- **The strip is `.inner()`** (device-side, no host sync) — but it **panics if the tensor
  is already off the autodiff backend**. `Device::inner()`/`Device::is_autodiff()` are
  safe anywhere.
- **Minimise the runtime check.** The only dual-topology fn is the AE `regression_loss`
  (autodiff training AND the plain lane sweep): capture
  `let is_ad = reconstructed.device().is_autodiff();` once, strip via
  `crate::utils::strip_if(t, is_ad)`. Everywhere else (the AE trainer, AR training) is
  statically autodiff → call `.inner()` directly. `crate::utils::debug_assert_inner(&t)`
  audits "should be plain" in dev.
- **`Transaction` must be homogeneous** — it dispatches on the FIRST registered tensor's
  kind and unwraps the rest as that kind; mixing autodiff + plain panics. Register only
  inner tensors.
- **The only legitimate non-cache grad-strips**: the loss *target* constant
  (`inputs.clone().detach()`, on the logits' device) and *frozen parameters* — which must
  be `Param::from_tensor(t).no_grad()` (tau-anneal, AR tied readout):
  `Param::from_tensor` **re-enables grad tracking**, silently undoing a pre-applied
  `set_require_grad(false)` (and a fresh-`ParamId` trainable param per step makes AdamW
  accumulate optimizer-state entries).
- **The checkpointing strategy is part of tensor identity**: binary ops panic on mixed
  strategies (*"Autodiff strategy mismatch: Balanced vs None"*), and `Tensor::from_inner`
  **preserves the source's strategy** — a from_inner-lifted tensor can never meet a
  `.gradient_checkpointing()` model. Constants for the train device must be **created on
  it** (`from_data`/`from_floats` with `&train_device`; host round-trip fine at startup).

**Live burn bug** (filed upstream; pinned in `loss/tests.rs::autodiff_implicit_recast`):
an **Int/Bool → Float cast** (`argmax(..).float()`, `bool.float()`) **implicitly
re-promotes** a tensor reporting `is_autodiff() == false` back onto the autodiff backend
(the intermediate inherits a `checkpointing` marker; `.inner()` clears it). Rule: **strip
with `.inner()` BEFORE any `argmax/comparison → .float()` chain**. A *"tensors are not on
the same backend"* panic in a metric = suspect this first; strip the inputs, don't
normalize after.

## Tests

Everything runs on the **flex/CPU** backend (default features). **Never** add a
`backend-*`/CUDA feature to a test run; never launch training from a test.

**Layout** — two layers, both in the lib under `#[cfg(test)]`:
- **Unit** — sibling `name/tests.rs` per module (`#[cfg(test)] mod tests;`), for pure
  logic and minimal single-tensor checks. `use super::*` re-exports the parent's imports
  (don't re-`use burn::prelude::*` — it warns) and reaches private items.
- **Integration** — `src/integration/` builds *tiny real models* end to end. `mod.rs`
  holds shared builders (`tiny_ae_config`/`tiny_ar_config`: 1 Mamba layer, `d_model = 2`,
  Complex2D 1-head; `*_caches` helpers; in-memory MIDI/song helpers). Covers AE/AR
  forward + `step`, the codebook simplex, parse→stack→tensor→model, losses + `backward`
  (plain and autodiff), an AdamW convergence loop, the lane-hunter, AR alignment, and
  generation cleaning.

**Hints.**
- Flex tensors: `Device::default()` (plain); `.autodiff()` for `backward` tests. Read
  back via `.into_data().iter::<f32>()` / `.into_scalar::<f32>()`.
- **Hand-derive** every expected value from the documented formula (BCE@logit 0 = `ln 2`,
  uniform-`n` NLL = `ln n`) — never pin whatever the code returns.
- `Tensor::<D>::from_floats` needs a rank-`D` literal; from a flat `&[f32]` build rank-1
  then `.reshape([...])`.
- **Effects are isolated at the parse boundary** — `notes_sequence` takes an in-memory
  `Smf`, `LaneHunter::from_songs` an in-memory song list; tests build these directly.
  Keep that boundary: push any new file/CUDA effect out of the core.
- Autodiff-only fns (e.g. AR `forward_regression`) must run on `.autodiff()`; the AE
  `regression_loss` works on either backend.
- Prefer **deterministic** assertions: greedy/argmax decode, one-hot weights, or seeded
  `ChaCha8Rng`. Making an internal item `pub(crate)` to test it is fine.
