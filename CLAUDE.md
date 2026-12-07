# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

A Rust application that **generates MIDI songs with a Mamba-3 SSM**. **One model**: an
autoregressor that reads a whole globally-aligned tick of an **event-serialized
("stacked") note representation** — all 16 MIDI channels at once — and predicts the
**next** tick's io, supervised by factored output heads (note gate + chained pitch class ×
octave note-on, restrike, chained instrument group × member, stack bit, and the chained
scheduler naming which lane changes and in which slot — which the named slot's own content
then chains off in turn). The serialization is **global**: a
tick carries at most one change, of one lane. The sequence opens
on **learnable start latents** whose output predicts the song's first tick, so generation
bootstraps seedlessly from the model itself. The SSM core comes from the sibling crate
[`burn-mamba`](../burn-mamba/CLAUDE.md) (a git pin in `Cargo.toml`; its working tree is at
`../burn-mamba`) on the [Burn](https://github.com/tracel-ai/burn/) framework. burn-mamba
re-exports [`burn-stack`](../burn-stack/), which owns everything around the block: the layer
stack, the residual schemes, the gated MLP, the class latents and their cursors, and the cache
traversal. Test corpus = RuneScape `.mid`
files (the `--corpus <dir>` directory): **415 songs**, **4902 note-bearing channels** (a
"channel" = one note-bearing MIDI channel of one song).

> **This file describes the system as it is now, and stays run-agnostic.** Open work, the
> measured evidence behind decisions already taken, and the decoder ring for old commits and
> memory files (which still speak of a removed VQ-VAE stage) all live in
> [`BACKLOG.md`](BACKLOG.md). Per-change narrative goes in the commit message. Read the
> backlog's §History before trusting an old memory file or commit message.

## Cargo Commands

```bash
# the check of a commit, before each commit: the host paths, the prose, zero warnings on
# the flex, dev-f16 and CUDA feature sets, the tests and the docs
scripts/check.sh
# default features = flex (CPU) backend
cargo check
cargo test --lib --features "check-inf,check-nan" -- --test-threads=1
```

- **Manual runs**: all non-test runs are slow and always executed by the user, via CUDA,
  e.g. `cargo run --release --features "backend-cuda,fusion" -- --training --artifacts-path "$ARTIFACTS" --corpus "$CORPUS"`.
  Long runs sit in an outer bash `while` loop (`run.sh <artifacts-dir> <corpus-dir>`): training self-finalizes after
  `max_runtime_secs` (~2h, right after a checkpoint), exits, and the loop relaunches —
  resuming model/optim/step from disk (sheds the host-RAM leak). A `COMPLETE` sentinel is
  written **only** on finishing all `num_epochs` (tells the loop "done" from
  "time-finalized, relaunch").
- **Formatting**: never run `cargo fmt`, this is often run manually by the user.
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

`src/main.rs` dispatches on `--stage`: `ar` (default; `--training` / `--inference` /
`--lane-diag`) or `sanity` (corpus diagnostics, no training). `--lane-diag` is a read-only
model diagnostic: it loads a checkpoint, dumps one teacher-forced span's per-lane logits and
returns before training, so it can never perturb a run (see `generation/lane_diag`). The
hardcoded experiment config lives in
`src/_main/config/auto_regressive/a.rs` (binary-only); artifacts/TensorBoard go under
`--artifacts-path`, a fresh `<artifacts>/<name>--NNN` dir for each run.

**The io layout's source of truth is the TRAINING config** (`TrainingConfig::io`); the
model config's layout fields are adopted from it in `ar_launch`, so the two can never drift.

## File Map

A leaf module is either `name.rs` or, with tests, `name/mod.rs` + sibling `name/tests.rs`
(§Tests; test files omitted).

```text
src/
├─ lib.rs                # crate root: Error/Result, Precision
├─ main.rs               # dispatcher: --stage ar | sanity
├─ _main/config/         # binary-only experiment configs: {auto_regressive,generation}/a.rs
├─ song/                 # the MIDI data representation (parse → tensor), shared by everything
│  ├─ note_sequence      # parse(Smf) → fingers (assign_moving_hand_fingers) → expand_lane
│  │                     #   (stack) → to_tensor / write_io (the host io writer);
│  │                     #   ChangeSlot = the command a tick names; LaneTickOverlay = what the
│  │                     #   aligned grid owns rather than the gathered tick (acting, the
│  │                     #   global stack bit, and the restrike pulse's expiry)
│  ├─ io                 # IoConfig: io layout (5-way split) + output-head loss weights
│  ├─ instruments        # program ↔ class-index tables (114 non-drum + 7 drum); the io's
│  │                     #   group × member axes; DRUM_KEYS + DRUM_LANE
│  ├─ clock              # synthetic positional clock; ClockCursor stack-bit timing
│  └─ corpus             # glob → parse → ChannelsNotes (midi_reader_worker, song_hash);
│                        #   LaneOrder = which lane slot each channel takes
├─ auto_regressive/
│  ├─ model/             # mod = IoAr: the 16-lane io autoregressor (§Formulas);
│  │                     #   regression = the output-head loss/metric units + regression_loss
│  ├─ train/             # mod = TrainingConfig + async train entry + prep_worker;
│  │  │                  #   aligned = ArGridPlan → AlignedGrid → AlignedSong (window views);
│  │  │                  #     MusicalStepSpan = a lane's slice of a musical step
│  │  │                  #       (waiting/change/settled);
│  │  └─                 #   trainer = Env (immutable) / TrainerState (mutable) epoch driver
│  └─ generation/        # mod = SmfState + clean_decoded_ticks + the rollout + MIDI emission;
│                        #   render = teacher-forced + ground-truth diagnostics;
│                        #   lane_diag = `--lane-diag`: per-lane logits → .npy, teacher-
│                        #     forced AND free-run (the latter via RolloutCapture)
├─ utils/
│  ├─ cache              # broadcast_batch + blend_caches over burn-stack's cache traversal
│  ├─ device             # runtime dtype (dev-f16); tests pin the burn autodiff behaviour
│  ├─ finger_bands       # `--stage sanity`: transition-rarity symbol/perplexity diagnostic
│  ├─ finger_count.rs    # `--stage sanity`: corpus max simultaneous note-on
│  ├─ frame_analysis     # `--stage sanity`: V3 hand-frame feasibility;
│  │                     #   settled_musical_step_masks =
│  │                     #   the in-mask-mass metric's reference
│  ├─ quantization.rs
│  ├─ sanity.rs          # DENY_NAN/DENY_INF finite guards (`san`)
│  └─ stack_dump.rs      # `--stage sanity`: stacked-grammar dump for one song
├─ cli                   # AppArgs (pico-args); checkpoint prune/load; model+optim records
├─ loss                  # bce / nll / note_gate_key / restrike output heads + accuracy metrics
├─ sampling              # DecodeSource (Sampled/Greedy/RealIo) + host/tensor decode;
│                        #   schedule = the acting-lane × change-slot collapse;
│                        #   collapse_named_{finger,instrument}_host = the NAMED slot, drawn
│                        #     with its no-op atom removed (§the legality projection)
└─ train_harness         # run lifecycle: RunConfig + resume/checkpoint_due/save_checkpoint/
                         #   sentinel/runtime_capped over cli's primitives
```

**`scripts/`** (outside the crate) holds read-only Python helpers for inspecting a run's
artifacts — `midi_stat.py` (score a render against the ground-truth `.mid`), `tb_read.py`
(TensorBoard scalars), `bpk_read.py` (tensors out of a `.bpk`), `lane_diag.py` (the
`--lane-diag` dumps; the one script that needs numpy). No other third-party deps; see
`scripts/README.md`. Reach for `midi_stat.py --against` whenever a question is about what a
render *sounds* like: every frontier metric decodes by **argmax** while generation **samples**,
so a note gate at `σ = 0.4` is correct to the charts and fires 40% of the time in the `.mid`.

**[`BACKLOG.md`](BACKLOG.md)** (repo root) holds the open work, the measured numbers behind
the knobs this file documents, and the decoder ring for pre-`AR-only` commits and memories.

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

- **Holds are free, changed ticks are the work.** The overwhelming majority of channel-ticks
  repeat the previous tick (sustains, rests, and the per-lane freezes the alignment
  introduces). The **rim copy** predicts those exactly, with no parameters and
  no state (see §Formulas), so the temporal path only ever owes the *deltas*. This is why
  one `d_model` vector can serve all 16 lanes.
- **Therefore: never read the hold-inflated metrics.** The `joint/unmasked` chart
  (`active` / `silent`) is ~free under the rim copy. The honest numbers are the
  **changed-tick** `joint/changed` chart (`all`, split `stacked` / `isolated`), and the
  curriculum reads those alone — minus the opening lead-in, which is withheld onto the
  same chart's `lead_in` series because its targets are irreducibly random under
  `LaneOrder::Random` (see §Formulas → Frontier metrics).
- **One change per tick is also what makes the factored output heads samplable.** The output is a
  product of independent per-finger/instrument/stack distributions; that is only faithful
  because at most one of them actually moves per lane-tick. A representation that allowed
  simultaneous multi-finger changes would need a joint chord distribution.

### Single-stage pipeline

```text
MIDI (.mid) ──parse(midly)──► quantized musical steps ──expand_lane (+ opening lead-in)──►
   per-lane stacked ticks ──align (16 lanes, freeze)──► global grid ──► [Mamba-3 IoAr]
   ──► next-tick io logits ──sample + clean──► generated MIDI
```

- **The model** (`auto_regressive/model`, `IoAr`): shared finger embed → shared lane embed →
  `in_proj` → `Layers<Mamba3>` → `RmsNorm` → per-lane queries → shared lane output map →
  shared finger output map → the chained heads' corrections, arbitrated against the rim copy by
  two rim gates. Three levels of parameter sharing (coordinate alphabet across fingers *and*
  lanes; io alphabet across the 16 lane slots; identity kept in the per-lane columns of
  `in_proj`/`early_out_proj` and the per-finger position in the io). **Factoring the key
  did not remove the need for the finger alphabet** — it made a pitch class 12 columns
  instead of 128, but still 12 columns *per finger*, and `MovingHand`'s register bands
  starve most `(finger, octave)` cells by construction.
- **The ties** (`IoArConfig::tie_*`, each its own A/B knob; §Weight ties): either alphabet's
  two maps can be **tied across the rims** (`E' = Eᵀ`, `lane_out = lane_inᵀ`) so a coordinate
  / io feature is ONE direction, trained by every occurrence of it as an input *and* as a
  target; likewise the state rim (`early_out_proj` = `in_proj`'s lane rowsᵀ). A tie shares
  **weights only** — the output map keeps its own bias and one learnable output scale (`TiedOut`)
  — and there is exactly one `Param` per pair, read transposed at the use site. Plus
  `rim_gate_from_query` (the rim gates read each lane's own query, one projection for all 16 instead
  of per-lane columns off `d_model`) and `lane_address_rank` (the per-lane rim blocks factor
  into a per-lane address into ONE shared `r`-wide bottleneck).
- **The loss** (`model/regression.rs`): the 16 lanes are folded into the batch axis
  (`fold_lanes`), so every output head is a plain `[batch, sequence, io_dim]` unit — no per-lane
  loop. Note-on = 8 polyphony "fingers", each a **note gate + which-note split**: sigmoid
  note gate ("on?") × the key coordinates, so detection and pitch decouple. The key is **chained**,
  `P(pitch class) · P(octave | pitch class)` — a product of *independent* softmaxes is a
  rank-1 table, so a model torn between C2 and D4 would put equal mass on the phantoms C4
  and D2; the chain rule is an identity and costs nothing. **Lane 9 is exempt**: a GM drum
  number names a sound, not a pitch, so it keeps one flat softmax over the corpus's 65-key
  percussion vocabulary. The instrument chains the same way (`group × member`). **restrike**
  = per-finger sigmoid **pulse** (re-articulation while note-on stays high; it belongs to the
  tick that names it and is cleared by the next). **stack** = per-tick sigmoid bit
  (look-ahead, below), now GLOBAL — the lanes are serialized, so "does this musical step
  continue?" has one answer and all 16 columns carry it. The **scheduler** chains the same way
  as the instrument: `P(which lane changes) · P(which of its slots | that lane)`, the first
  factor being the 16 lanes' `acting` columns read as ONE 17-way categorical (16 lanes + "no
  lane moves"), the second a per-lane `1 + fingers`-way softmax masked to the acting lane. The
  bit output heads are pos-weighted against all-zero collapse (with logged recall), and everything
  folds in the per-tick **changed-tick weight** (`IoConfig::changed_tick_loss_weight`: changed
  ticks > holds; `1.0` = off), which reads the io's musical CONTENT only — the scheduler tail
  moves on every lane at every tick by construction (`regression::content_width`).
- **The grid** (`train/aligned`): the 16 lanes expand independently and are *ragged*, and the
  grid serializes **them** against each other too, so a musical step spans `D = Σᵢ cᵢ` ticks:
  the lanes take their turns in ascending index, a lane holding its **waiting** tick until its
  turn, laying down its `cᵢ` change-ticks one per global tick, then **freezing** on its settled
  tick. `batch_size = 1`: one song's grid is its own length, so songs cannot be batched. Step 0
  is the **opening lead-in** (below) — no longer a special construction, just this rule applied
  to a step in which every lane changes exactly once. Three things cannot be a gather off
  `locals` and are overlaid per `(tick, lane)` (`song::note_sequence::LaneTickOverlay`): `acting`,
  the global stack bit, and the **expiry of the restrike pulse** — a lane still *waiting* its
  turn is showing a lane tick from an earlier musical step, so its restrike bits are stale and get
  dropped. A lane that already acted **in this step** keeps them: the pulse's life is the
  musical step, not the tick, which is exactly what `logit_view` reads (`2·stack·r − 1`) and
  what generation's `pin_schedule_columns` reproduces from the other side.
- **The bootstrap** (`IoArConfig::start_latents`, 2): `k` learnable `d_model` vectors
  (burn-stack `ClassLatent::Start`; its layer stack owns their param) open every sequence **below
  `in_proj`** — they are not io ticks and carry no io semantics, only state. The **last**
  one's output predicts grid tick 0, so the opening is a supervised target like any other
  tick and generation needs no handed-over input: `IoAr::prime` emits exactly those latents and
  reads that same prediction (`prime` then `step` = what a bare `step` would run, so the
  chunked and recurrent paths agree tick for tick). The rim, being a function of *the previous
  tick*, reads the constant **pre-song io** there (`IoAr::pre_song_io`: all-rest,
  no-instrument, stack bit 1) — never a grid tick, never a target. `0` = the A/B control (the
  opening tick is then an input only, never supervised).
- **Generation** (`generation`): tick 0 comes from the prime; thereafter feed the previous
  cleaned io tick, sample + clean the predicted next tick (emitting its MIDI), feed it back.
  No round trip: the model's input language and its output language are the same
  hard 0/1 io, so the free-run distribution matches training by construction. The sample is a
  **legality projection** onto the grammar, not a free tick: the acting draw names one lane,
  every other lane re-feeds its stored io and emits nothing, and the named lane's next
  lane tick is its previous one with ONLY the named slot re-decoded (restrike pulses clear
  either way). So a spurious event has to *displace* a real one rather than ride alongside it.
  **The projection covers the VALUE as well as the structure.** The scheduler and the content
  heads are independent draws off the logits of one tick, and the content head's marginal is
  pinned to "hold" by the rim copy — 15 of 16 lanes really are holding — so the two disagree
  constantly: measured on HAR-036, 88 of 248 teacher-forced change ticks decoded a slot that
  moves nothing, 79 of them missed onsets, and on every one of those the pitch-class head had
  already named the right class while only the note gate refused (median logit −1.22). Since
  `expand_lane` only names a slot that really changes, "the named slot moves" is a property of
  the grammar, so the named slot is drawn from **the model's own distribution with its single
  no-op atom removed** (`sampling::{fingers::collapse_named_finger_host,
  instrument::collapse_named_instrument_host}`) — a resting named finger therefore strikes on
  its own best key, and a sounding one releases, relocates or re-articulates. Real io is exempt
  (a hard io names its own coordinates and the grid already guarantees the move). The
  instrument's decode is constrained only where the lane already holds one, which is also the
  one lane-tick that lifts the emitter's instrument lock: `instrument → other instrument` is
  the only instrument change the corpus demonstrates, and the scheduler naming the slot is
  exactly the signal the lock used to stand in for.
  What is left over — an instrument with nowhere to move, a finger whose whole key
  distribution names no MIDI key — is reported as the **hold** it is (no actor), but the
  musical step is *not* settled with it: the stack bit is the model's answer about TIMING and
  the miss was about CONTENT. Settling instead is what wrecked HAR-036's renders (220 musical
  steps on 256 ticks against the grid's 131 — the song raced past at ~1.6× with most of its
  events dropped). Both readings are off-distribution — no grid tick carries `acting = none`
  with the stack bit set — and this one confines the damage to the tick that failed; a run of
  them is bounded by the stack-runaway guard. Freezing is purely
  an io-level operation — the SSM state is joint over all 16 lanes and a frozen lane is
  *supposed* to look static to it.

### Formulas

The canonical math (matches the code; update together). `σ` = sigmoid, `⊙` = elementwise,
`[a | b]` = concat. One lane's io width is

```text
io    = fingers·(1 + pc + octave + drum) + fingers + groups + members + 1 + 1 + (1 + fingers)
      = 8·(1 + 12 + 11 + 65) + 8 + 18 + 8 + 1 + 1 + 9 = 757   # the production layout
        #                                     stack ─┘ │   └─ change (acting lane's slot)
        #                                      acting ─┘
f_io  = fingers·(1 + d_f) + tail = 8·(1 + 48) + 45 = 437  # the factored view, d_f = 48
coords= 1 + pc + octave + drum − 1 = 88                   # what d_f compresses
```

**Input and output share the `io` layout exactly** — that is what makes the rim copy
a fixed map, and what makes tying the two rims possible at all (§Weight ties). Every loss is a
**weighted mean** `wmean[w](v) = Σ w·v / Σ w` — re-weighting shifts per-element shares, not
the scale.

**Forward** (`model/mod.rs`; all rims shared across the 16 lanes):

```text
P_t[ch] = E_finger(io_t[ch])                   # per finger [note gate | coords·E]     → f_io
u_t[ch] = lane_in(P_t[ch])                     # shared Linear(f_io → d_l)             → d_l
x       = RmsNorm( mamba([S_0 … S_{k-1} | in_proj([u_t[0] … u_t[15] | clock_t])]) )
                                               # S_i = start latents, d_model-wide, NO in_proj;
                                               # spliced once (cursor at 0), S_{k-1}'s output
                                               # predicting tick 0 against the pre-song io
q_t[ch] = early_out_proj(x)[ch]                # d_model → 16·d_q; the chain's CONTEXT
y_t[ch] = expand_fingers(lane_out(q_t[ch]))    # Linear(d_q → f_io), then E' per finger → io
g_tmp, g_rim_copy = σ(rim_gate_proj(x))        # 2 × 16 × (fingers+2) slots, init-open
                                               # any of the three maps above may be a TIED
                                               # transpose, and the rim gate may read q_t[ch]
                                               # instead of x — see §Weight ties
v_t[ch]       = softplus(veto_proj(q_t[ch]))   # RECTIFIED VETO, 2·fingers+1 slots, NO RIM GATE
rim_copy_t[ch] = β ⊙ logit_view(io_t[ch])      # the RIM COPY — see below
              [+ expand_nobias(combiner(P_t[ch]))]        # optional zero-init delta
y_t[ch] = g_tmp ⊙ y_t[ch] + g_rim_copy ⊙ rim_copy_t[ch] − scatter(v_t[ch])
        [+ prev_to_out(P_t[ch])]                          # optional always-on skip
```

**The rectified veto** (`IoArConfig::silence_veto`, on; `false` = the control) is an
**additive, one-directional** correction that **no rim gate scales**, subtracted from every
**sigmoid** logit of the lane tick — each finger's note gate, each finger's restrike bit, the
stack bit — and from nothing
else: `scatter` writes exact zeros over the softmax segments, where a uniform shift is the
identity and a slot would be a no-op carrying parameters. Three properties carry it, and each
is a fix for something the multiplicative silence gate it replaces could not do.

- **Additive and rectified.** Scaling a logit by `σ ∈ (0, 1)` can only shrink it toward `0`,
  and `σ(0) = 0.5` — so the old "fully closed" was *maximum uncertainty*, not silence: on a
  resting finger sitting at the rim copy's `ℓ ≈ −9` it **raised** the on-probability ~4000×, and
  the most it could ever win against a false positive was a coin flip. `−softplus` is off most
  of the time and unbounded when on, so it can push a logit past the boundary.
- **Outside the rim gates.** No rim gate scales it. `g_rim_copy` runs wide open and the rim copy
  insists on holding; the temporal path can argue only through `g_tmp`, which is attenuable on
  that very slot. This is the one term that can oppose a wide-open rim copy unconditionally — which
  is what "release a note the rim copy is holding" needs. The fixed sign is load-bearing: a
  *bidirectional* term outside the rim gates, on the note-gate column, would simply take that
  column out of the rim gates, and the rim copy's free holds would go with it.
- **Read off `q_t[ch]`, not `P_t[ch]`.** Cross-lane onset bleed is time-locked to *another*
  lane onsetting this tick; a function of this lane's own previous io is identical on both
  populations. That lives in the state alone. Reading `q` is also cheaper (`d_q < f_io`) and
  non-redundant — "was this finger resting?" is already what `rim_copy_t` encodes structurally.

The note gate and restrike take **separate** slots per finger rather than sharing one: they encode
different predicates (existence vs articulation-given-existence) over different populations —
restrike's loss is masked to target-active fingers — so one shared scalar would let the
abundant sustain-without-restrike population push the veto *up* on the note gate of a correctly
sounding note. Init is `W = 0`, `b = −2`: no structure, a flat `softplus(−2) = 0.127` the
output rim's own bias absorbs, and `∂v/∂W = σ(−2)·q ≠ 0` so the weight moves on step 1. There is
deliberately **no** learnable output scale (the `TiedOut` / ReZero idiom): `softplus' = σ`, so
in the left tail the value and the gradient are the same number and "exact no-op at init"
would cost as much gradient as it bought, while a scale init at 0 would hand the term's sign
to one global scalar statistic. Inert under `bypass`.

**`E_finger` / `E'` = the shared coordinate alphabet** (`finger_factor_dim`, `Some(48)`):
one bias-free `Linear(coords → d_f)` in and one `Linear(d_f → coords)` out, applied to every
finger of every lane, with the note-gate column and the tail left dense. `logits[f, c] = q_f · E'_c`
— so a coordinate is ONE output direction and the finger only supplies register/context. The
compression **is** the sharing: at `d_f = coords` the map is invertible and each finger's
downstream weights undo it, so `d_f < coords` is asserted. The two maps are exact transposes
in shape, and `tie_finger_alphabet` makes them one weight (below).

**Weight ties** (`tie_*` / `rim_gate_from_query` / `lane_address_rank`; all default off, each its
own A/B knob). A tie shares **weights only**: the mirrored side owns no weight at all, reads
the owner's transposed at the use site (so there is exactly one `Param` per pair — never two
module fields holding one id), and keeps its own bias plus **one learnable output scale**
(`TiedOut`, init 1) — the input rim reads hard 0/1 io while the output rim emits logits, so
the tie pinning the magnitude to the input side needs that one scalar back.

```text
tie_finger_alphabet : E'      = Eᵀ                     owner finger_embed   (needs d_f)
tie_lane_alphabet   : lane_out= lane_inᵀ               owner lane_in        (needs d_l = d_q)
tie_rims            : early_out_proj = in_proj[lanes]ᵀ owner in_proj        (clock rows free)
rim_gate_from_query : σ(Linear(d_q → 2·slots)) on q_t[ch], shared over the 16 lanes
lane_address_rank r : a_t = Σ_c N_c u_t[c] ; x = in_proj([a_t | clock]) ; q_t[c] = M_c·read(x)
                      N_c : d_l → r,  M_c : r → d_q  (per lane; M_c = N_cᵀ under tie_rims)
```

The first two tie a **vocabulary** (the same io language at both ends — textbook tied
embeddings, one level apart), and they compose: with both on, the code a tick embeds to and
the query that re-emits it live in one basis, so "repeat" is the identity direction there.
`tie_rims` is a **stronger claim** — the residual-stream subspace a lane writes into is the
one it is read from, across the whole Mamba stack — hence its own knob. `lane_address_rank`
answers the redundancy `LaneOrder::Random` creates: the 15 non-drum lanes are exchangeable by
construction, so their per-lane rim blocks (~2.9M of the rim's 3.53M) are 15 copies of the
same statistics — but tying them outright would collapse the model (identical read columns ⇒
identical queries ⇒ all 15 lanes predict the same notes), so the sharing goes into the decode
instead: one `r`-wide bottleneck all lanes write into and read out of, lane identity being
only the address. `r < d_model` is asserted (at `r = d_model` the shared write is invertible).
Every one of these changes the param set ⇒ **fresh `name--NNN` dir**.

**Chained heads** (`ChainCond`, plus the scheduler chain below) — each split's second factor
is finished only once the first is known, which is what lets two narrow softmaxes lose nothing
to one wide one:

```text
Δoct[f] = (code(q)·U_oct)[pc_f] + A_oct[pc_f]     code(q) = V·q (rank r) or q (full)
Δmem    = (code(q)·U_mem)[group] + A_mem[group]
y[finger f's octave sub-segment] += g_tmp[f] · Δoct[f]    # temporal CONTENT, rides g_tmp
y[member segment]                += g_tmp[instr] · Δmem   #  ⇒ the rim copy stays an exact hold
```

`U`/`A` are **zero-init**, so training starts at the plain independent product `P(a)·P(b)`
and pays weight decay for every interaction it introduces — "independent unless the data
earns otherwise". A phantom costs NLL directly (mass on C4/D2 is mass not on C2/D4), so the
loss pulls the interaction in exactly where it belongs. The **selector** is the target tick in
training and the drawn outcome at generation; for argmax metrics the two coincide (when the
first factor is right the correction is the same table row, when it is wrong the tick already
fails), so training never needs a second pass. `r` caps how many correction patterns a chained
head keeps — full is `min(d_q, G·M)` = 132 / 144, of which `G + M − 1` directions are invisible
under the softmax or already covered by the base logits.

**The scheduler → content chain** (`IoArConfig::named_cond`, on; `false` = the control) is the
same idiom one level up, and the one the serialized grammar made necessary:

```text
Δnamed = expand_fingers(named_out(q))            # zero-init Linear(d_q → f_io), io-wide
y      += g_tmp ⊙ named_mask(acting, change) ⊙ Δnamed
         # named_mask = this lane's `acting` column × its `change` one-hot, scattered to the
         # named slot's columns ONLY: finger f's key block + its restrike bit, or BOTH
         # instrument axes. The scheduler tail (stack | acting | change) takes nothing —
         # conditioning the scheduler on its own draw is circular.
```

`acting × change` says which lane's which slot moves; the content heads say what every slot's
value will be. The two were drawn off the logits of one tick with nothing tying them together,
so the content head answered a **marginal** ("will finger f sound next tick?" — whose honest answer
is "it holds", because 15 lanes in 16 really are holding) where generation reads a
**conditional** ("given finger f is the change, what does it change to?"). Measured on
HAR-036, 88 of 248 teacher-forced change ticks decoded a named slot that moves *nothing* — 79
of them missed onsets, and on every one of those the pitch-class head had already named the
right class while only the note gate refused, at a median logit of −1.22. In the free run that was
134 of 176 named changes discarded, ~20 onsets against the grid's ~98, and 220 musical steps
spent on 256 ticks against 131.

So the base logits stay the marginal — which is what the rim copy is cheap at, what
`joint/changed` scores, and what the other fifteen lanes need — and the zero-init correction,
trained only on the ticks where the slot really is named, carries the difference. It is not a
`ChainCond` table: the delta for slot `s` lives in slot `s`'s own columns, so ONE io-wide vector
carries every outcome at once and the selector only has to mask it. That vector rides
`ChainInputs::named` to `condition_logits` (loss/metrics, selected by the target tick) and to
`cond_tables` (generation, selected by the drawn slot). The decode-time legality projection
(§Generation) stays either way — removing an atom the grammar forbids is right whatever the
model believes — but with the correction trained, that atom should carry little mass and the
renormalization becomes a residual rather than the whole fix.

**`logit_view`** — the io tick reinterpreted as the logits that re-emit it. The io and the
logits of a lane tick share a layout, but two segments read inverted, so the map is fixed:

```text
per-finger col 0  : x ↦ 1 − 2x         # io REST sentinel → note-gate logit (rest → −1, active → +1)
pc | octave | drum: x ↦ x              # each feeds a softmax, which is shift-invariant
group | member    : x ↦ x              # ditto
change            : x ↦ x              # ditto (the acting lane's slot)
stack, acting     : x ↦ 2x − 1         # single centered columns
restrike          : x ↦ 2·stack·x − 1  # CONDITIONAL — see below
```

Scaled by the learnable per-slot `β` this is the **rim copy**, which predicts each hold
exactly. That is why the temporal path never has to learn identity, and why holds/freezes
are correct from step 0.

Restrike is the one conditional row, and it is still parameter-free. The bits are **pulses**,
and a pulse's life is the musical STEP: a restrike belongs to the step it is struck in and is
cleared at the boundary, so "repeat this lane tick" means repeating them only while the lane
tick's own stack bit says the step continues — `stack·(2r − 1) + (1 − stack)·(−1)`, which
collapses to the line above. That stack factor is a column of the input io, so the map stays a fixed
elementwise function of it. Without the rule, `io_t = io_{t−1} + the named change` would not
be an identity: a bit would survive a freeze it does not belong to, and generation's fed-back
io would drift off-distribution from tick 1.

**All three places that write a restrike bit have to agree on that, and two of them used to be
wrong in opposite directions.** The grid left a lane asserting its pulse for as long as it then
sat *waiting* out a later step, which made the rim copy wrong on a recurring pattern; generation
cleared it the moment any other lane took a turn, which threw away live articulations once the
lanes were serialized. Both now expire it exactly at the step boundary (`LaneTickOverlay::waiting`
and `pin_schedule_columns`' `new_musical_step`), and the round-trip test
`integration::generation_clean::the_rollout_feedback_reproduces_the_aligned_grid_tick_for_tick`
— real grid in, cleaner + freeze + overlay, diffed against the grid cell for cell — is red
without either half.
`acting` is centered rather than passed through because a per-lane shift is **not** invariant
there — the 16 columns are one categorical across the lanes, not sixteen separate softmaxes.

**Loss** (`model/regression.rs`; `bce(ℓ, b) = (1−b)·ℓ − log σ(ℓ)`). Inputs `io[0..T-1]`
predict targets `io[1..T]` — **plus `io[0]` from the start latents on a song's first window**
(`primed_predictions`), which shifts that window's targets to `io[0..T]` and every per-target
sidecar with them; the clock is **output-aligned** (input tick `i` is paired with
`clock[i+1]`, the position of the tick being predicted, and the primed prediction rides no
clock — its position is 0 by construction):

```text
tick_w     = (changed_from_prev_tick ? changed_tick_loss_weight : 1) · valid · extra_weight
mel / drum = active·tick_w on a melodic lane / on lane 9      # disjoint by construction
note gate  = wmean[(active OR falling ? gate_pos_w : 1)·tick_w]( bce(ℓ, active) )
             # falling = active on the PREVIOUS tick, rest now (note_gate_weight_covers_releases)
pc NLL     = wmean[mel]( −log softmax₁₂(true pitch class) )   # rest fingers excluded
octave NLL = wmean[mel]( −log softmax₁₁(true octave | true pitch class) )
drum NLL   = wmean[drum]( −log softmax₆₅(true drum key) )
restrike   = wmean[(bit ? restrike_pos_w : 1)·active·tick_w]( bce(ℓ, bit) )
stack      = wmean[(bit ? stack_pos_w : 1)·tick_w]( bce(ℓ, bit) )     # every tick
group NLL  = wmean[tick_w]( −log softmax₁₈(true group) )
member NLL = wmean[(group ≠ none)·tick_w]( −log softmax₈(true member | true group) )
note       = note gate + pc_w·pc + oct_w·octave + drum_w·drum
loss       = note_loss_scale·note + restrike_w·restrike
           + (group + member_w·member) + stack_w·stack
```

`pc NLL + octave NLL` **is** the joint key NLL — the chain rule, an identity, not an
approximation — and likewise for group/member. `valid` = 0 on the tail-fill ticks of a window;
`extra_weight` = the trainer's `active_channel_loss_weight` `A` (per lane-tick). The member term
is masked where the group is no-instrument: that is the corpus's most common state (a lane
that never sounds holds it all song) and it names no member to predict.

**Releases are half of a note**, at two levels — the per-**finger** note-gate weight
(`IoConfig::note_gate_weight_covers_releases`, on) and the per-**lane-tick** weight
(`TrainingConfig::active_weight_covers_releases`, on). Both say the same thing: a note's *end*
is the note's work, not the silence around it.

The finger-level one is the general case. `note_gate_pos_weight` is a **class** rebalancer
(rare actives vs abundant rests) applied to a signal that also encodes **direction**: its
negatives lump "silent finger stays silent" — abundant, free under the rim copy — with "sounding
finger lets go", which is rare, real work, and the one case the rim copy actively opposes. So per
event an onset carried `gate_pos_w`× the gradient of the release mirroring it. Counting a
**falling edge** (active on the previous tick, rest now) as a positive weights by *change*
rather than by class — what `changed_tick_loss_weight` already does one level up. Falling edges
and onsets occur at comparable rates (census in `BACKLOG.md`), so the two halves of a note's
life were an order of magnitude apart in weight. Only the note-gate term moves (a released finger
rests, and the which-note losses are rest-masked); a window's first tick has no predecessor in
the loss's view and never counts as falling.

The lane-level one is the special case where the lane goes *fully* silent. Crossed
with the changed-tick weight `T`, the per-lane-tick weights are `{sustain: A, onset: T·A,
rest: 1, release: T}` — keying `A` off the TARGET bearing a note put a note's *end* 10× below
its *start*, on the one cell the rim copy argues against (it predicts "hold the note")
and `note_gate_pos_weight` biases away from. The knob counts the tick a lane goes fully silent
as active too (`T·A`, on par with its onset); the silence *after* it stays at 1, and a partial
release is unaffected (its target still sounds ⇒ already `A`). This is generation's most
visible failure — a note that never ends. Watch `note_on/false_ons` and the note gate's
specificity against its recall; `false` on either knob is that knob's A/B control.

**These three weights MULTIPLY**, and their product is an odds tilt the decode reads
literally: an onset can carry `pos_w · A · T` times a held rest's weight, so the note gate's
minimiser sits far above the true conditional probability, and further above it on a muted
lane than on a sounding one. Re-tuning any of them is a live question — see `BACKLOG.md`.

**Frontier metrics** (metric-only): a tick is **joint**-correct iff ALL fingers are
note-gate+key argmax-correct AND the instrument is (group, member) argmax-correct — a `none`
group needing only the group right. Populations:
note-bearing/silent, their **settled** variants (next tick's target stack bit is 0 = one
musical step, the only tick that renders), and the **changed** population (target ≠ previous
tick, asked of the io's musical CONTENT only — `regression::content_width`) split `stacked`
(own OR prev stack bit set — the dense-rapid-change hard case) vs `isolated`. An empty
population reads a vacuous 1.0 with count 0 ⇒ callers skip it.
**The curriculum grows the window cap on `changed_stacked × changed_isolated ≥
frontier_threshold`** and never on the hold-inflated rates.

**Serializing the lanes made `isolated` much the rarer split.** The stack bit is global, so it
is set on every tick of a multi-change step: a tick counts as isolated only when its whole
musical step — across all 16 lanes — is one tick wide, i.e. exactly one change anywhere in the
arrangement at that instant. Sparse passages still produce them, but the frontier is now carried
in practice by `changed_stacked`, and on a window that happens to contain none the product
degenerates to that factor alone (the vacuous-1.0 rule). Read the two counts on
`joint/changed`, not just the rates.

**The opening lead-in is withheld from those three populations** (`frontier_mask`, the
trainer's per-target-tick metric-only mask → `regression_loss`'s `frontier_mask_m`) and
reported as `joint/changed/lead_in` instead. Lane `c` first names its instrument at global
tick `c`, and `LaneOrder::Random` redraws the channel→lane permutation per parse, so those
targets are a fresh draw from the song's instrument multiset every epoch — **irreducible
entropy the model cannot remove**. A lane settles its lead-in tick with its stack bit still
set, so the reveals land almost entirely in `changed_stacked` (bar lane 0, which settles at
tick 0 ⇒ `changed_isolated`). They are a large enough share of window 0's changed ticks to cap
the frontier product below any useful frontier threshold (measurement in `BACKLOG.md`), and
since the cap resets to 1 every epoch and every window 0 carries the whole lead-in, a frontier
that read them **deadlocked every song at window 0**. They stay fully weighted in the LOSS
(learning the instrument marginal is real work) —
the frontier just stops reading them, and `lead_in` keeps them visible. Expect it LOW under `Random`;
that is the point, not a regression.

Plus the **in-mask probability mass** metric
(`note_on/in_mask`): the pitch-class softmax's mass on the classes inside the lane's settled
running collection (`utils/frame_analysis::settled_musical_step_masks`) — "did the model DISCOVER
the scale by itself?". Under the factored layout this is **exact**: the mask's axis and the
output head's axis are the same 12 pitch classes, so it is a dot product rather than a sum over the
128 keys sharing an in-mask class. Melodic lanes only (drums have no pitch classes). The
reference masks feed metrics ONLY, never io and never the loss (the standing V3 io
principle: io carries codec-minimal MIDI-derivable content, no analyzer annotations).

**Clock** (`song/clock`): per period `p`, the pair `sin/cos(TAU · (t mod p) / p)`; `t`
advances once per musical step — `ClockCursor` advances iff the *previous* tick's stack bit
was 0, so a whole stacked step shares one position.

### Mamba-3 usage

burn-stack's `Layers<Mamba3>` (via `LayersBuilder::<Mamba3Config>`) with
`RotationKind::Complex2D` at `rotation_range` 2.0. The chunked forward reads the model-config
field `IoArConfig::scan_options` (burn-mamba's `Mamba3ScanOptions`: the SSD path, the chunk
length and the pathway; production = `SerialRecalculated`, 96, `SingleSsd`; a `None` chunk
length = burn-mamba's optimum, a rule that can change upstream). It is a cost knob: every set
of scan options computes the same values and gradients, up to float rounding. The experiment
config sets every `Mamba3Config` field, and the model sets every `LayersBuilder` knob it does
not use to off and gives the stack's forward no padding mask, so no burn-mamba or burn-stack
default decides the block or the layer stack of a run. `forward()` = chunked/parallel (training); `step()` = recurrent decode (generation);
`prime()` = the class latents alone, no user token (the bootstrap) — all three must agree
tick for tick (pinned by `model::tests::step_matches_the_chunked_forward_tick_by_tick` and
`prime_then_step_matches_the_chunked_forward_under_start_latents`; the tiny test configs use
a chunk length of 2, so those tests cross chunk boundaries).
Streaming state is a `Vec<Mamba3Cache>` (one cache per layer), fresh from
`Layers::zero_caches`; the trainer carries it between windows with burn-stack's
`cache_detach` (§Autodiff device discipline).

**Optional per-layer MLP** (`IoArConfig::mlp_dim`, default `None` = the A/B control): with
`Some(d_ff)` each layer runs burn-stack's SwiGLU `GatedMlp` as a second Pre-LN residual
sub-block after the mixer (`out = x + mixer(norm1(x)) + mlp(norm2(x + h₁))`). Point-wise in
the sequence ⇒ no state, and `forward`/`step`/`prime` parity is untouched (pinned by
`model::tests::the_mlp_knob_allocates_one_sub_block_per_layer_and_keeps_step_parity`). Costs
`3·d_model·d_ff` params **per layer**; passed unrounded (`multiple_of = 1` — nothing here has
to match a reference checkpoint) with biases following `Mamba3Config::has_proj_bias`.

**Optional Multi-Gate Residuals** (`IoArConfig::residuals`, default `ResidualsConfig::Standard`
= the A/B control): `MultiGate { n_stream, .. }` replaces the stack's plain additive skip with
burn-stack's MGR — `n_stream` residual streams that grow by *accumulation* over the first
`n_stream − 1` layers, then are each lerped towards the layer output by their own sigmoid gate
and pooled back by a depth-wise softmax. Prefer `IoArConfig::with_multi_gate_streams(n)`, which
derives the Highway carry bias from *this* config's depth (`depth_init_bias` over the
`n_layer − (n − 1)` layers that actually mix) and ramps it across the streams so they start on
different depth timescales. It is point-wise over `(batch, sequence)` — the streams evolve
along **depth** only — so it carries no extra recurrent state and `forward`/`step`/`prime`
parity is untouched, start latents included (pinned by
`model::tests::the_multi_gate_knob_replaces_the_additive_skip_and_keeps_every_path_in_parity`).
Costs `2·d_model + n_stream` params per layer, but the carried streams tensor is `n_stream ×`
the residual activations over a window — check VRAM. MGR's output stays `O(1)` where the
additive skip grows with depth; `norm_f` runs before the output rim either way, so no output head
has to be re-tuned for the switch.

**`ClassCursors` is the caller's to carry.** burn-stack's layer stack owns the latents' param
and their placement; midi-gen owns *one cursor set per sequence* and passes it to every `forward` /
`step` / `prime` of that sequence, which is what makes the latents fire exactly once at its
start. The trainer creates them per epoch (= per song, with the song's grid length as the
`full_len` hint — free to state, inert for `Start`) and asserts the offset window by window;
a rollout creates a `ClassCursors::stream()` per song. `IoAr::primed_predictions(&cursors)` is the
single source of truth for "does this call carry the extra leading prediction".
See `../burn-mamba/CLAUDE.md` for SSM internals, `../burn-stack/` for the layer stack, and
`../burn/` for `burn` source.

### Data representation

MIDI parses (`midly`) into a **quantized note sequence** (`song/note_sequence`): per
quantized **musical step**, per each of 16 channels, a `SingleTickNotes` (129-wide note-on
+ note-off-after multi-hots — note-off is internal-only, deriving restrike — and a one-hot
instrument). Per lane, `assign_moving_hand_fingers` assigns each sounding key to one of
`note_on_fingers` (=8) **"fingers"**: an offline movement-minimising layout,
register-relabeled so finger index tracks pitch. (`assign_sticky_fingers` = the causal
fallback used for generation's streaming re-encode.)

**Stacked event representation (`expand_lane`) — the model does NOT consume musical steps
directly.** **Musical step** = one quantized slice of musical time; **tick** = one position the
model consumes. A musical step where `c` fingers change state (strike/relocation/release/restrike,
plus instrument change) is **serialized** into a **stack** of `c` ticks — one change per
tick, instrument first then fingers ascending. `c ≤ 1` = a single normal tick. **A musical step
spans ≥1 ticks; the settled (last) tick is the full musical step and the only one that renders.**
Every emitted tick **names** the change it applies (`SingleTickNotes::change`), which the io
carries as the `acting` column plus the `change` one-hot — so the model reads the command
instead of recovering it by diffing lane ticks. `c` is also the lane's contribution to the grid's
global step width, so a lane holding still costs the grid nothing.

**Stack bit** (look-ahead): per-tick scalar — io input feature *and* sigmoid output head —
`1` iff **more ticks of this musical step follow**, `0` on the settled tick and normal ticks.
Drives the frozen **clock**. Per-lane on a ragged expanded lane (which is what cuts it into
steps); **global** on the aligned grid, where the lanes are serialized too and the question
has one answer.

**Opening lead-in** (`IoConfig::opening_lead_in`, on): one synthetic step ahead of the song,
`D(0) = LANES` ticks wide, in which lane `c` holds its pre-turn lane tick until tick `c`,
establishes its instrument there, and freezes — the 16 establishments serialized **one lane
per tick**. It is not a special construction any more: each lane's expansion just opens with a
pre-turn lane tick and one instrument change, and the grid's ordinary `Σᵢ cᵢ` serialization
spreads them out. The pre-turn lane tick is what the general rule needs and cannot otherwise
get — "a waiting lane shows the tick before its first change", and at step 0 there is no
earlier step to supply one. What it buys: the 16 instrument choices become an autoregressive
chain instead of a product of marginals drawn from one state — the same serialization the
stack applies *within* a lane, applied *across* lanes, and the one place cross-lane
independence would hurt most (mid-song the SSM state conditions the lanes; at the opening
there is none). A lane whose instrument is
`none` still takes its turn: "this lane is unused" is part of the arrangement. The lead-in
**consumes** the establishment, so the song's first step no longer re-emits it. There is
deliberately **no leading all-null tick**: supervising the opening tick is the *model's* job
(the start latents predict it), so every grid tick is a target. Note the standing asymmetry
the lead-in used to leave standing — one-change-per-tick was a **per-lane** grammar and all 16
lanes were sampled independently within a tick — is now closed by the grid's own
serialization; the lead-in is simply its first step.

**Lane order** (`song/corpus::LaneOrder`, `TrainingConfig::lane_order`, `Random` in
production): which of the 16 lane slots each parsed MIDI channel lands in. **Lane 9 never
moves under any variant** — `DRUM_LANE` is not a convention but the *definition* of
drum-ness, read off the lane index alone by the io writer, the loss's drum mask, the
sampler and both MIDI emitters, so a permutation that moved it would silently write drum
note numbers as `key % 12`/`key / 12` and drop melodic keys through the `DRUM_KEYS` lookup.
Every variant therefore lifts lane 9 out, reorders the other 15, and re-inserts it (a
*structural* pin — the pre-AR shuffle pinned it afterwards via `find(..).0`, which reads the
stored original channel, always 9, so its `swap(9, 9)` was a no-op and drums moved freely;
pinned by `corpus::tests`). `Random` redraws per parse, which costs nothing since the corpus
is re-parsed every pass. It exists because `Sorted` (the previous behavior — non-drum lanes
ascending by instrument program) leaks: the parse back-fills a lane's first instrument to
tick 0, so the sort key **is** what the lead-in establishes for that lane, making the lane
index a monotone code for the instrument head's own target, and silent lanes cluster at the
top under the sentinel key. Expect the lead-in's `instrument/{group,member}` to read *worse*
under `Random` — that entropy is real and was previously being handed over. The fixed sample
seed song stays `Sorted` (reproducible without the run seed ⇒ renders comparable across
checkpoints *and* runs); `--stage sanity`'s quantization dump uses `Source`.

`to_tensor` / `write_io` lay out `io_dim` as `[note_on (fingers·89) | restrike (fingers)
| instrument_group (18) | instrument_member (8) | stack (1)]`
(`IoConfig::io_lengths`/`split`), each finger's block being
`[rest/note gate | pitch class (12) | octave (11) | drum key (65)]`. **Which key sub-segment is
live depends on the lane**: melodic lanes write pitch class + octave and leave the drum
segment zero, lane 9 does the reverse (`write_io` takes the drum-lane flag; drum-ness is
`channel == 9` and nothing else — the parser reads no bank select). A ch9 key outside
`DRUM_KEYS` has no slot and the finger degrades to **rest**, dropping the hit rather than
aliasing it onto a neighbouring percussion sound.

**Two alphabets, deliberately apart**: `note_on_bins` (129) and `instrument_bins` (122) stay
the *class* spaces `SingleTickNotes` and the key-aligned decode multi-hots speak; the io
uses neither, carrying coordinates instead. **Phase-B held keys**: a *resting* finger's key
coordinates carry its **last-struck key** (input only — the key losses stay rest-masked),
all-zeros before its first strike. The instrument is a **sustained per-tick attribute**; its
*change* is a stack event, established once per lane in the opening lead-in (above).
`none` writes group 0 with an **all-zero member segment** (nothing to name,
and the member loss is masked there); of the `18 × 8` cells 15 have no program behind them,
all at a group's tail, so `member ≥ group_members(group)` is the whole validity test and a
sampled stray decodes as "no selection".

`--stage sanity` currently runs the V3 hand-frame feasibility analyzer
(`utils/frame_analysis`); the earlier dumps are commented in `main.rs::sanity` — uncomment
to re-run. `NoteSequenceConfig` sets quantization / TPQN / tempo; `IoConfig` the finger/bin
counts → `io_dim()` and the loss weights of the output heads.

### Training pipeline (custom, not Burn's `Learner`)

`train/` runs a hand-written **tokio async pipeline**: `midi_reader_worker` (glob → parse →
note-sequence; song order shuffled, lane order per `LaneOrder`) → `prep_worker` (expand + segment + align + collection masks, all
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
`joint/{changed,unmasked}`, `note_on/{gate,key,in_mask,false_ons}`, `bit/{restrike,stack}`,
`instrument/acc`, `schedule/acc`, `rim_gate/mean`, `curriculum/{frontier,window_cap}`,
`optim/lr`. Everything
in `[0, 1]` is logged as a percentage, so no two planes disagree on scale; a new output head's
metrics get their own chart rather than joining an unrelated one. The chained heads report
their **factors alongside their joint** on one chart — `note_on/key` carries
`{true_key, pitch_class, octave, drum_key}` and `instrument/acc` carries
`{argmax, group, member}` — because that is how you tell *which* link is lagging: a high
pitch class against a low octave is "right note, wrong register", the failure the chaining
exists to let the model fix. `joint/changed` additionally carries `lead_in` — the same unit
and range as its siblings, but the one series `frontier()` deliberately does NOT read.
`curriculum/frontier` plots
the curriculum's decision variable (the *product*, so it is not readable off `joint/changed`)
against `frontier_threshold`, and `curriculum/window_cap` the live per-epoch cap against both
ceilings (`max_consecutive_windows` and the song's own window count).

**`schedule/acc` is read on `moving`, not on `all`.** The acting head is the serialized
grammar's scheduler, and "no lane moves" is its majority outcome (most musical steps change
nothing anywhere), so the all-ticks rate sits near the ceiling for free. `moving` restricts to
the ticks where some lane really does change; `change` is the slot within that lane, over the
acting lane-ticks. A miss on `moving` is not a wrong column — generation reads that draw to
decide which lane is even allowed to move and copies the other fifteen verbatim, so it hands
the tick to the wrong lane.

**`note_on/false_ons` is the silence chart to read** — expected spurious note-ons per grid
tick under a sampled decode (`{all, voiced, muted}`, the last two summing to the first).

It exists because **every metric above decodes by ARGMAX (`note gate ≥ 0`) while generation
SAMPLES `σ(note gate)`**, so a note gate parked anywhere in `(0, 0.5)` is free to the joint rates and
fully audible in a render; observed sampled false-positive rates have run over an order of
magnitude above the argmax ones. A percentage cannot show this: at 8 fingers × 16 lanes, 98%
specificity is ~2.5 spurious note-ons per tick and 99.9% is ~0.13 — one pixel apart on a
`[0, 100]` chart, 20× apart in what you hear.

The `voiced` / `muted` split (a lane sounding somewhere in the window vs silent throughout,
`loss::note_gate_key::voiced_row_mask`) is on the same chart, and `note_on/gate` carries the
matching `spec_{voiced,muted}`. The two populations sit on opposite ends of the multiplied
weight tilt above, so their aggregate is not a rate of anything. Muted lanes are ~26% of the
corpus's lane slots and the least supervised part of the output.

**One epoch = one song.** Its aligned grid is sliced into `window_ticks`-long windows that
carry the SSM caches forward (truncated BPTT) — **and one `ClassCursors` with them**, so the
start latents open the first window and only that one (asserted per window against a closed
form). The **final partial window is kept** — a **tail fill** completes it to the exact shape
(repeat the last real tick, the same freeze the grid uses), and the tail-fill targets have zero
weight in every output head, so song endings train. The window curriculum grows from 1 toward
`max_consecutive_windows` as the changed-tick joint rates clear `frontier_threshold`.

**Consecutive windows OVERLAP BY ONE TICK** — the stride is `window_ticks − 1`, and all three
sites that need it read `TrainingConfig::{window_start, song_windows, window_budget}`. A
`t`-tick window feeds its first `t − 1` ticks and targets its last `t − 1`: the closing tick is
a *target only* and the opening tick an *input only* (bar window 0, where the start latents
predict it). So the next window has to open **on** that closing tick, or the fed stream skips
it — which is what striding by the full `t` did: the carried SSM state jumped two grid ticks at
every boundary where every trained prediction is one tick wide, and the prediction across the
boundary was never scored (~60 such jumps per epoch at `window_ticks = 512`, cap 60). Pinned by
`train::tests::windows_overlap_by_one_tick_so_the_fed_stream_is_contiguous` and, end to end, by
`integration::ar_regression::consecutive_windows_prime_only_the_first`. Note the class-latent
cursor assert is blind to the stride — it counts ticks *fed*, which is `t − 1` per window
either way.

**Windows, not whole songs.** The io is `16 × 747` floats per tick, so a whole ~11.5k-tick
curriculum prefix would be ~550 MB host-side. `AlignedSong::window_io` materializes one
window (~9 MB at 192 ticks) as a single host buffer for one upload; the alignment itself
is resolved once into `AlignedGrid::locals` and every per-tick view (io, active, collection,
clock) is a gather off that one array, so they cannot drift apart.

**Training is on-marginal only.** There is no synthetic phase and no augmented data: in
AR-only the training distribution *is* the generated distribution, so anything drilled
off-marginal is a distributional commitment rather than free robustness. Rare classes are
covered by parameterization instead — a program seen a handful of times inherits its
family's statistics from the `group × member` split's group axis, rather than owning a lone
output column with nothing to train it.

**Diagnostics per checkpoint** (`generation/render.rs`), all through the *same* rollout
loop so they cannot disagree on timing/cleaning/freeze: the free-run sample
(`generation-*.mid`), the **teacher-forced render** (`teacher-forced-*.mid` — real io in,
the model's own predictions out, so no drift is possible and what you hear is purely the
per-tick distribution), and once per run the **ground-truth reference**
(`quantized-song-*.mid`). `sample_seed_ticks` / `sample_max_ticks` count ticks of **actual
song**: `build_aligned_seed_patches` prepends the opening lead-in's `LANES` establishment
ticks on top of the budget rather than spending it on them (the start latents cost no tick —
they sit below `in_proj` and occupy no grid position), so the renders keep their length when
the opening's layout changes.

**Both predicting renders write one `.mid` per decode of the model's own logits**
(`Rollout::outputs`): `DecodeSource::Sampled` keeps the plain name and `DecodeSource::Greedy`
writes a `-argmax` sibling, so a sample dir holds
`{generation, generation-argmax, teacher-forced, teacher-forced-argmax}-*.mid`. Neither
subsumes the other — **sampled** is the model's actual distribution and what a listener
hears, **argmax** is what every frontier metric scores (`note gate ≥ 0`, argmax per softmax) and
so is the render that should agree with the charts. The gap between the two is calibration,
which no single render can show. The ground-truth dump is neither: every tick of it is
`RealIo`.

**Timing comes from the real grid whenever every input tick is real**
(`Rollout::timing_from_real_grid`, i.e. `feed_real >= total`: the teacher-forced render and
the ground-truth dump). `real_grid_timing` runs the same musical-step / freeze recurrence the
free run does, but reads the **real** stack bits instead of the decoded ones, in one device
sync for the whole span. It has to: `musical_step_pos` is a *counter*, so one wrong decoded stack bit
offsets the clock for the entire rest of the render. A free run must NOT do this — there the
decode's own step count *is* the truth.

Consequence: a teacher-forced prediction that opens a stack the grid closes on the next tick
does not stretch anything. The predicted bit is inert — `last_clean_info` is unreachable
while every input is real, so nothing the model conditions on ever sees it, and the render
stays tick-aligned with the reference `.mid`.

**That makes the model input decode-independent, so a teacher-forced span resolves in ONE
chunked forward** (`chunked_span`) — literally the call training makes over a window: inputs
are real ticks `0..total−1`, the primed prediction answers tick 0, and input `i` carries target
`i+1`'s clock position. `total` recurrent steps collapse into one parallel pass, batch 1, and
every decode reads the same logits (pinned tick-for-tick against the recurrent path, clock
enabled, by `generation::tests::a_chunked_span_answers_every_tick_exactly_as_stepping_would`).

**The free run cannot do that — it is autoregressive — so its decodes ride the MODEL BATCH.**
`Rollout::outputs` is a list, `decodes` is the model batch (`batch_size` stays one song), and
each tick is a single batched `step`: `n` renders cost `n×` the arithmetic but the **same
number of kernel launches**, which is what a batch-1 recurrent decode is bound by. Everything
that was a per-rollout scalar (`settled`, `musical_step_pos`, `pos_in_musical_step`, `last_clean_info`, the
`SmfState`) is per-decode, laid out decode-major to match `clean_decoded_ticks`'
`ibatch · 16 + lane` rows, so a decode behaves exactly as it would in a rollout of its own.
`clean_decoded_ticks` therefore takes a **per-batch-row** `sources: &[DecodeSource]`.

Two invariants make that equivalent to separate rollouts, both pinned:
`model::tests::a_batched_step_keeps_its_rows_independent` (no bleed through the carried SSM
state — nothing exercised batch > 1 before this) and
`integration::generation_clean::a_batched_clean_keeps_its_rows_independent_and_lets_them_decode_differently`
(no bleed through `SmfState`, and a sampled row sharing the call does not perturb the greedy
row's decode). A greedy collapse draws from the rng nowhere and rows are walked in index
order, so the sampled free run keeps the exact stream it had before the siblings existed.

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
  **`#[config(default = …)]` is NOT `#[serde(default)]`** — very unlike serde, it feeds the
  *builder* only and deserialization has no defaults at all, so a missing field is a hard
  load error rather than a silently-defaulted one. A new field therefore gains nothing from a
  back-compat default: **make the default the behavior new configs should have**, and set the
  A/B control explicitly at the experiment site when you want to measure against it.
- **Commits**: runs always launch from a **clean working tree**. When your work is complete
  and `scripts/check.sh` passes, commit it to the current branch. Never ask the user for
  permission to commit. This rule replaces the harness default, which commits only when the
  user asks. Do not push. When the user asks only for a commit message, write it as text for
  the user to copy, and do not commit. A commit message has a title
  line and a short body, and it ends with the `Co-Authored-By:` trailer.

### Autodiff device discipline (gradient-free work)

The semantics are burn 0.22.1's, as burn-stack states them in
`../burn-stack/docs/burn/autodiff-semantics.md` (at the rev burn-mamba pins). Read it before
you touch a device, a cache carry or a metric. Its words, as used here:

- A float tensor is **plain** or **autodiff**, and an autodiff tensor has a checkpointing
  strategy: **`Disabled`** or **`Balanced`**. The binary trains on
  `Device::default().autodiff().gradient_checkpointing()`, so the model, its caches and its
  loss are autodiff with `Balanced`. An op with one autodiff input is autodiff, and a plain
  input is a constant in it. Two autodiff inputs with different strategies panic.
- **Take down** is `inner()` (an alias of `without_autodiff()`): it takes an autodiff tensor
  down and returns a plain tensor unchanged. **Lift** is the way back onto autodiff with the
  strategy of the device (burn-stack's `lift`). A bare `Tensor::from_inner` lifts with
  `Disabled`, so midi-gen never calls it.
- A **tracked** tensor is one that a gradient reaches; an **untracked** autodiff tensor
  (a constant made on an autodiff device, a `detach`ed one) gets none. Both register a graph
  step at each op, and only a backward frees it. `detach` starts a new lineage and leaves the
  tensor on autodiff.

**The rule: gradient-free work runs on plain tensors.** Only the model forward, the loss terms
that feed `loss.backward()` and the cache carry are autodiff. Metrics, logged copies and
sanity checks run on copies taken down with an unconditional `inner()`. The reason is the
doc's: an untracked op on autodiff still registers a graph step that only a backward frees,
and a plain op costs no graph step.

- **The constants of a training window** (io, validity, loss weights, clock, drum mask) are
  built plain, on the device under the training device. They enter the tracked forward as
  constants, so they need no `detach`.
- **The cache carry** between windows is burn-stack's `cache_detach`: it takes each cache
  tensor down and lifts it back with the strategy of its device. The next window starts a new
  lineage, and the previous window's backward frees the graph behind it.
- **Forward-only work runs on `model.valid()`** (the checkpoint renders and rollouts), which
  removes autodiff and the strategies. The trainer keeps the original training model:
  `valid()` then `train()` would lift every parameter with `Disabled`. A forward-only decode
  on autodiff never frees its graph steps, so the decode asserts refuse it.
- **Take a tensor down before an `argmax` or a comparison that a cast to float follows.** Int
  and bool tensors carry the autodiff context by design, so the cast lands on autodiff
  (pinned in `loss/tests.rs::int_and_bool_carry_the_autodiff_context`).
- **A `Transaction` must be homogeneous** (the burn doc does not say this): it dispatches on
  the kind of its FIRST registered tensor and unwraps the rest as that kind, so mixing
  autodiff and plain panics. Register only plain tensors (the trainer's `StepMetrics::read`
  is the big one; pinned in `utils/device/tests.rs`).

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
  the alignment + freeze, the output heads + backward, the tail-fill contract, an AdamW
  convergence loop, and generation cleaning.

**Hints.**
- Flex tensors: `Device::default()` (plain); `.autodiff()` for `backward` tests, and
  `integration::balanced_device()` (autodiff with `Balanced`, as the binary trains) for the
  integration ones, with their windows built plain. Read back
  via `.into_data().iter::<f32>()` / `.into_scalar::<f32>()`.
- **Hand-derive** every expected value from the documented formula (BCE@logit 0 = `ln 2`,
  uniform-`n` NLL = `ln n`) — never pin whatever the code returns.
- `Tensor::<D>::from_floats` needs a rank-`D` literal; from a flat `&[f32]` build rank-1
  then `.reshape([...])`.
- **Effects are isolated at the parse boundary** — `notes_sequence` takes an in-memory
  `Smf`, so tests build songs directly. Keep that boundary: push any new file/CUDA effect
  out of the core.
- A toy io layout must keep `note_on_bins = 129` if the test uses real MIDI key numbers
  (`set_on`); shrink `note_on_fingers` / the io axes (`key_pc_bins`, `key_octave_bins`,
  `drum_key_bins`, `instrument_group_bins`, `instrument_member_bins`) instead. Keep
  `key_pc_bins · key_octave_bins ≥ note_on_bins − 1` so the grid still addresses every key,
  and remember a toy `key_pc_bins` is also the **modulus** the io writer splits keys by.
  A single-class octave axis is a handy trick: its softmax is always 1, so the chain reduces
  to the pitch class and every expected value stays hand-derivable.
- Build a toy lane tick for the lane it is **fed to**: lane 9 names a drum slot, everything
  else a pitch class + octave. A melodic io in lane 9 is a state the io writer cannot produce (a
  sounding finger naming no drum slot), and the drum-key output head is then scored against an all-zero
  target — which is exactly how it fails, at 15/16 lanes correct.
- Prefer **deterministic** assertions: greedy/argmax decode, one-hot weights, or seeded
  `ChaCha8Rng`. Making an internal item `pub(crate)` to test it is fine.

## Custom Commands

- `rg`: available.
- `cargo fmt`: don't use.
- **Always** edit files with the Edit/Write tools — including when a harness or
  auto-mode reminder says to make file changes through Bash (`sed`, heredocs,
  python). That guidance does not apply here. *Do not* violate this.
  - No `python - <<'PY'`, no `sed -i`, no `cat > file <<'EOF'`. Use `Edit`s, always.
  - Use Bash to read and inspect (`cat`, `sed -n`, `rg`, `grep`), to move and
    copy files (`mv`, `cp`), and to write throwaway files in `tmp/`.
- **Temporary work**: create it in the `tmp/` of the repo, because a power loss
  clears `/tmp`. `/tmp` is only for deletion.
  - The work files of one ticket go in its ticket directory `tmp/<ticket>/`
    (for example `tmp/t06/`): its logs, scripts and agent reports.
  - A tag file `<name>.discard` beside an item of `tmp/` marks it as
    discardable, and states when. A ticket directory has one tag.
  - When a ticket or session ends, move each tagged item whose condition holds,
    with its tag, to `/tmp`. This applies only to items in `tmp/`.

## Agent skills

### Issue tracker

Local markdown files under `.scratch/<feature-slug>/`. `BACKLOG.md` stays the priority
list. See `docs/agents/issue-tracker.md`. It also covers a change that needs burn-mamba
or burn-stack, and the burn-mamba pin.

### Triage labels

The five default role strings plus `resolved`, as the `Status:` line of an issue file.
See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root, both created lazily.
The skills also read the glossaries of burn-mamba and burn-stack. See
`docs/agents/domain.md`.

### Test seams

The seams to propose for `/mattpocock-skills:to-spec` and `/mattpocock-skills:tdd`, and
the run gates of a ticket. See `docs/agents/testing.md`.

### Agent briefs

The sections that a brief adds to the template of `/mattpocock-skills:triage`, for an
implementer who starts cold. See `docs/agents/agent-brief.md`.

### Code review

What each `/mattpocock-skills:code-review` agent receives, and how to review before the
last commit. See `docs/agents/code-review.md`.