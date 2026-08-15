# BACKLOG

Working notes that deliberately do **not** live in `CLAUDE.md`: open work, the measured
evidence behind decisions already taken, and a decoder ring for old commits and memory
files.

The split: `CLAUDE.md` describes the system **as it is now** and stays run-agnostic.
Anything of the form *"run X measured Y"* or *"Z used to be W"* belongs here. Per-change
narrative belongs in the commit message.

Runs are `HAR-NNN` (single song, `runescape-harmony.mid`) and `ALL-NNN` (whole corpus),
with artifacts under `/shared/artifacts/<name>/`. `scripts/` reads a run's TensorBoard,
checkpoints and renders with no third-party dependencies — see `scripts/README.md`.

---

## Open

Ordered by priority. Each is its own A/B; a knob's stated control is the value every result
before it was measured on. Changing a **config field** or the **param set** needs a fresh
`name--NNN` dir (burn's `Config` derive gives deserialization no defaults).

### 1. `note_gate_pos_weight: 8 → 1`

**Why.** The gate's three weights multiply, and the product is an odds tilt the decode then
reads literally:

| gate element | `T` | `A` | pos_w | total |
|---|---|---|---|---|
| onset / release, sounding lane | 4 | 10 | 8 | **320** |
| rest finger, sounding lane, change tick | 4 | 10 | 1 | 40 |
| rest finger, **muted lane**, hold | 1 | 1 | 1 | **1** |

The minimiser for a resting finger is `p* = 320q / (320q + (1−q))`, so break-even at the
`0.5` decode threshold is `q ≈ 0.31%`: any state where a rest finger has more than a ~1/320
chance of firing decodes ON, and is *sampled* ON more than half the time. The tilt is 40×
worse on muted lanes than on sounding ones — exactly the population that misbehaves.

The anti-collapse job `pos_weight` was hired for is now done three times over: the
structural rim copy makes holds correct from step 0, `transition_loss_weight` re-concentrates
on change, and `gate_weight_covers_releases` puts falling edges on the positive side. What is
left is close to pure tilt.

**Watch.** `note_on/false_ons` (should fall hard), `note_on/gate/recall` (the thing being
traded away — it has headroom at 99.4%).
**Control.** `8.0`.

### 2. `active_channel_loss_weight: 10 → 1..2`

**Why.** Same reasoning one level up, and it is the specific reason muted lanes are
under-trained: a muted lane's ticks weigh `1` while a sounding lane's note-bearing ticks
weigh `10` (and `40` on change ticks). Muted lanes are ~26% of the corpus's lane slots
(4902 note-bearing lanes over 415 songs ⇒ ~4.2 silent lanes per song) and get ~3% of the
loss's attention. It hits the **instrument** head identically — `tick_weight` feeds the
group/member NLL — so the learned `P(group = none)` is biased down by the same factor.

Like item 1 this predates the rim copy: it was an anti-silence-dominance knob from an era
when holds were not free.

**Watch.** `note_on/false_ons/muted`, `note_on/gate/spec_muted`, `instrument/acc`.
**Control.** `10.0`. Run it **separately** from item 1 so the effect is attributable.

### 3. The silence gate is inert by construction

`IoArConfig::silence_gate` multiplies the combined rim output by `σ(·) ∈ (0, 1)` — but the
output is **logits**, so the product moves `σ(gate)` toward `0.5`, never toward `0`. It
cannot flip a sign, so it can never veto anything; all it can do is erode the copy's clean
`−β` on rest fingers. Its docstring claims the opposite.

The optimizer agrees: `sil_proj.bias` learned to `3.56 … 4.12` ⇒ `g_sil ≈ 0.98`, pinned
open, because closing it would *raise* the false-ON rate. ~5k parameters doing nothing.

**Options.** Make it additive in logit space (e.g. `gate += −softplus(sil_proj(P))`), or
delete it. Either changes the param set ⇒ fresh run dir.

### 4. "Too many lanes get active" is the instrument head, not the gate

Provably independent of item 1: across the whole gate-offset sweep the number of lanes given
an instrument stayed **13–16** at every offset. Two compounding causes:

- the `A` tilt on the group NLL (item 2);
- `clean_decoded_latents` **locks** the instrument — once a lane is set it can never return
  to `none`, and a `none` lane is hard-muted. So whether a lane sounds *at all* is an
  irreversible single draw made at its lead-in tick, from a state carrying almost no
  information.

The lead-in is serialized one lane per tick precisely so the 16 choices form an
autoregressive chain the model can *count* along ("12 placed, make the rest none").
`joint/changed/lead_in` has been flat at ~60% for a whole run, so it is not learning to.
Item 2 is the cheap first probe; if it does not move, this needs its own thinking.

### 5. A gate threshold / temperature at generation

The argmax half of this is **done** (see below) — both decodes are now rendered every
checkpoint. What is still open is the middle ground the offset sweep explored: a per-head
threshold or temperature, so the free run can keep its variety without reading a tilted
gate literally.

If it is built, note that free-run needs a **smaller** offset than teacher-forced —
suppression compounds through the feedback loop (`−3.47` put free-run total onsets at 1.18×
the reference while `−5.77` overshot to 0.44×). And it treats the symptom: items 1–2 fix the
calibration itself, and should be measured first so the offset is not compensating for a
knob that is about to move.

### 6. The teacher-forced render's clock drifts off the real grid

Found while batching the renders. In a teacher-forced rollout the **io** is real at every
tick, but the **clock** is not: `step_pos` is a counter advanced by
`SmfState::prev_more`, which comes from each decode's own *predicted* stack bits. One wrong
stack bit offsets `step_pos` by one **for the rest of the render** — and `bit/stack`
specificity has been ~98.4%, so a divergence within the first few dozen ticks is likely.

Two consequences:

- the render is not measuring what it claims. It exists so that "what you hear is purely the
  per-tick distribution, no drift", but the model is being fed an increasingly
  out-of-distribution clock, which is itself a drift.
- it is why the two decodes of a teacher-forced span cannot share one forward: their clocks
  differ, so their logits differ. Fixing this makes the model input decode-independent and
  collapses that render to a single batch-1 forward whose logits both decodes read — the
  literal "one forward, two decodes".

**Fix.** Derive `step_pos` from the real grid whenever the tick's input is real, instead of
from `prev_more`. The real ticks' stack bits are already in `Rollout::real_ticks`.

**Caveat.** This changes the existing sampled teacher-forced render's output, so it is a
deliberate A/B rather than a silent cleanup. Free-run is unaffected and must stay as it is —
there the decode's own step count *is* the truth.

### 7. The window curriculum is stuck near the song opening

`curriculum/window_cap` sat at ~2.5 of the song's 21 windows for all of HAR-032, so the run
only ever trained on roughly the **first 500 of 4032 grid ticks**. `max_window_index` resets
to 1 each epoch and grows one window per window that clears `frontier_gate = 0.95`, so a
song's tail is only reachable through a chain of 20 consecutive clears within one epoch.

On a corpus run this means every song contributes only its opening. Worth resolving before
reading any `ALL-NNN` result as evidence about long-range structure.

### 8. Residual: within-lane over-density on lanes that do sound

The gate offset does not touch it — on the 4 genuinely-sounding lanes the model emitted ~276
onsets against a reference 158 **at every offset**. A second, smaller failure (onset /
restrike over-firing on already-active lanes). Do not expect items 1–2 to cure it.

---

## Done

### Gate-logit offset sweep (branch `HAR-032-A`, commit `a875d47`)

A diagnostic pass that adds a constant offset to the gate logits at decode time, to separate
"the model does not know" from "the decode threshold is in the wrong place". **The tilt
hypothesis is confirmed.**

### Argmax renders alongside the sampled ones, on one batched rollout

Every checkpoint now writes both decodes of both predicting renders —
`{generation, generation-argmax, teacher-forced, teacher-forced-argmax}-*.mid` — from a
single rollout each: `Rollout::outputs` is a list and the decodes occupy the **model batch**,
so two renders cost one sequence of `step` calls, not two. A batch-1 recurrent decode is
launch-bound, so the extra arithmetic is close to free.

Sampling is not lost: the sampled render keeps its historical name and its exact rng stream
(a greedy collapse draws nowhere, and rows are walked in index order). Batch > 1 had never
been exercised before this, so both isolation invariants are pinned —
`model::tests::a_batched_step_keeps_its_rows_independent` (SSM state) and
`integration::generation_clean::a_batched_clean_keeps_its_rows_independent_and_lets_them_decode_differently`
(`SmfState`, and a sampled row not perturbing a greedy one).

The pair at one checkpoint is the calibration readout the charts cannot give: same model,
same span, same truth, so the whole difference between them is the per-tick distribution's
spread around its own mode. Score them together with `scripts/midi_stat.py --against`.

Not done: a *literal* single forward for the teacher-forced pair. Its two decodes feed
different clocks, so their logits genuinely differ — see open item 6.

### `note_on/false_ons` chart

Expected spurious note-ons per grid tick under a sampled decode, split `voiced` / `muted`,
plus `spec_{voiced,muted}` on `note_on/gate`. Exists because every frontier metric decodes by
**argmax** while generation **samples**, and because a percentage cannot show the audible
range. See `CLAUDE.md` §TensorBoard planes.

---

## Measured evidence

### HAR-032 (single song, current architecture)

TensorBoard, mean of the last 200 windows at ~it15.5k:

| series | value | reading |
|---|---|---|
| `note_on/gate/specificity` | 98.24% | ⇒ ~2.2 sampled false note-ons **per grid tick** |
| `note_on/gate/recall` | 99.35% | omissions are not the problem |
| `joint/unmasked/silent` | 88.6% | ⇒ argmax false-positive rate ≈ 0.095% per finger-tick |
| `joint/changed/lead_in` | ~60% | flat for the whole run |
| `rim_gate/mean` | copy 90.2%, temporal 64.8% | the copy is engaged |
| `curriculum/window_cap` | ~2.5 of 21 | see open item 6 |

**Sampled false positives run ~18× the argmax ones** (1.76% vs 0.095%) — the gap that lets
every frontier metric read healthy while a render is unlistenable.

Learned scalars out of `ar-model.bpk` (`scripts/bpk_read.py`):

- `copy_scale` (8 fingers, instrument, stack): `7.59 7.41 7.32 7.08 6.88 6.82 6.46 6.53 |
  8.37 | 5.32`, up from `copy_scale_init = 6.0`. The copy is healthy and strengthening; the
  rest-gate floor it alone implies is `σ(−7 × 0.9) ≈ 0.0018` ⇒ only ~0.23 pops/tick, so
  ~90% of the noise is the temporal path actively pushing positive.
- `sil_proj.bias`: `3.56 … 4.12` ⇒ `g_sil ≈ 0.98` (open item 3).

Renders, 288 song ticks, `scripts/midi_stat.py --against`:

- reference: **158** onsets on lanes 0/7/9/12; the other 12 lanes quiet in span.
- teacher-forced @ offset `0`: **308 spurious / 289 voiced**, 79% of notes one tick long.
- teacher-forced @ offset `−5.77` (`= −ln 320`): **26 spurious / 276 voiced**, 59% one tick.
  ⇒ **92% of the noise removed for 4.5% of the real notes.** (Reference: 9% one-tick.)
- free-run total onsets vs reference: `0` → 4.00×, `−2.08` → 1.97×, `−3.47` → **1.18×**,
  `−5.77` → 0.44×. Free-run needs a smaller offset than teacher-forced.
- lanes given an instrument: **13–16 at every offset** (open item 4).

### ALL-028 (whole corpus, commit `2724e8e`) — the collapse

Generations degenerated into every finger firing continuously. The weights at `2724e8e` are
the ones still in the config (`8 × 10 × 4`), so the tilt in open item 1 explains it without
needing anything from the tie/rim refactor (`93628e7`):

`p* = 320q / (320q + 1−q)`. On one memorised song `q → 0` and the tilt only leaks residual
noise; across 415 songs an honest `q ≈ 1%` gives `p* = 0.76` — **every rest finger decodes
ON**. This is why single-song runs looked fine and the corpus run did not.

### HAR-030 — the pinned frontier (motivated `active_weight_covers_releases`)

At e7528 the gated `changed_isolated` population sat pinned one lane-tick short for thousands
of steps on a single release-to-silence tick — a one-step phrase break where the model emitted
the copy verbatim (gate logit +5.8, copy gate wide open) while releasing the *same* lane and
finger correctly elsewhere.

### Falling-edge census (`runescape-harmony.mid`, first window)

Motivated `gate_weight_covers_releases`. Of 181 changed lane-ticks, **86 carry a falling
edge** (31 of the 37 in the gated `isolated` population) against **90 onsets** — near-equal
in frequency, an order of magnitude apart in weight before the knob. 8 of those 86 are the
lane going *fully* silent, which is the narrower `active_weight_covers_releases` case.

### Lead-in frontier cap (`runescape-harmony.mid`, window 0)

Motivated `frontier_mask`. **15 of 174 `changed_stacked` and 1 of 38 `changed_isolated`**
ticks are lead-in instrument reveals, capping those rates at 91.4% / 97.4% — a frontier
product of 0.890 against a 0.95 gate. Since the cap resets to 1 every epoch and every window
0 carries the whole lead-in, gating on them **deadlocked every song at window 0**.

---

## History — decoder ring for old commits and memory files

This project used to be a two-stage **VQ-VAE + latent-AR** pipeline. The auto-encoder and its
codebook were removed on the `AR-only` branch; everything else it had learned (the prev-tick
rim copy, the transition weighting, the joint frontier metrics, the in-mask readout) ported
onto the AR.

- Commits and memories mentioning `z`, the codebook, the ẑ disk cache or `--stage ae`
  describe the **removed stage**.
- Ones mentioning a 128-key or 122-instrument softmax, or the **instrument set-phase**,
  describe the **io layout this branch replaced**.
- `key_factor_dim` became `finger_factor_dim`: same mechanism (a shared alphabet across
  fingers and lanes), now spanning a finger's whole coordinate block rather than just its
  128 key columns.

**The instrument set-phase.** A synthetic training phase used to drill all 122 instrument
classes uniformly, because one streamed song exercises a handful and the rest of the readout
would rot between visits. Deleted: in AR-only the training distribution *is* the generated
distribution, so a uniform drill is a distributional commitment rather than free robustness.
The `group × member` parameterization is its on-marginal replacement.

**`LaneOrder`'s drum pin.** The pre-AR shuffle pinned lane 9 *afterwards* via
`find(|(i, _)| *i == 9).unwrap().0`, which reads the tuple's stored original channel (always
9) rather than its position in the permuted vec — so the follow-up `swap(9, 9)` was a no-op
and drums moved freely. The current code lifts the lane out before reordering, a structural
pin that cannot express the bug.
