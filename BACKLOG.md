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

Ordered by priority. Where an item names a knob it is its own A/B, and the stated control is
the value every result before it was measured on. Changing a **config field** or the **param
set** needs a fresh `name--NNN` dir (burn's `Config` derive gives deserialization no defaults).

Moving two knobs in one run costs the attribution — the weighting change below did exactly
that and the split between its two halves is now unknowable. It was worth it there because the
pair was predicted to act on the same mechanism; do not make it the habit.

### 1. Lane identity is collapsing on the READ rim

**The symptom.** By ear, the model confuses which lane is entitled to do what, and collapses
several lanes' melodic content onto one lane — identifiable as *specific* melodies from the
known song landing on the wrong lane or interfering with another's. Present early in training
and **still present at high step counts**, so it is not a warm-up artifact.

**It is a FREE-RUN symptom** (`generation-*.mid`), and teacher-forcing cannot show it by
construction: there every lane is handed its own correct input every tick, so no lane can
drift into another's part however confused the readout is. That splits the item in two, and
the split is the diagnosis:

- lane-confused in the **teacher-forced** per-tick distribution ⇒ the readout is at fault, and
  the free run only amplifies it;
- clean there but collapsed in the **free run** ⇒ the distribution is fine and the collapse is
  a feedback effect — a different bug needing a different fix.

`--lane-diag` currently covers only the teacher-forced half. A free-run variant (same arrays,
decoded ticks fed back) is the missing measurement.

**The mechanism is measurable in the weights, and it is the failure `93628e7` predicted.**
That commit rejected tying the 15 exchangeable non-drum lanes outright because "identical read
columns ⇒ identical queries ⇒ all 15 lanes predict the same notes", and pushed the sharing into
`lane_address_rank` instead: every lane's query is `q_c = M_c · (W x)`, a linear image of one
`r`-wide read. Nothing *enforces* that the `M_c` stay distinct, and they are not staying
distinct. Decomposing the 15 non-drum maps into a shared mean plus a residual
(`scripts/bpk_read.py` + a Frobenius projection):

| run | steps | `lane_addr_in` shared energy | `lane_addr_out` shared energy |
|---|---|---|---|
| HAR-032 | 18.0k | 5.3% | 22.9% |
| HAR-033 | 12.2k | 6.3% | 21.6% |
| HAR-034 | 38.7k | 6.5% | **36.0%** |

The **write** side stays clean — lanes address near-orthogonal directions (pairwise
`|cos| ≈ 0.016`) and it does not drift. The **read** side does not: at HAR-034 a third of every
lane's read map is a component *common to all 15 lanes*, and feeding one state through all 15
maps gives queries with pairwise `cos ≈ 0.30` (chance ≈ 0.004). Removing the shared mean still
leaves residual pairwise `|cos| = 0.072`, ~18× chance, so it is not a single mode.

So the state still knows which lane is which (writes are separated); **the readout has
partially stopped asking.** That is exactly "several lanes play the same thing". Only the final
checkpoint of each run survives pruning, so the within-run trend is not directly observable —
but the three runs are monotone in step count across two different knob settings, which points
at training time rather than at the weighting change (see Done).

**Why it drifts that way.** The 15 lanes really are exchangeable under `LaneOrder::Random`, so
a shared read component is the loss-minimising thing to do *on average*; what it costs is
exactly the ability to differentiate, which the loss barely prices (a wrong-lane note is scored
identically to a right-lane one by every per-lane head — the frontier joint is per-tick over
folded lanes, so lane-swapped content is only wrong twice, never "misassigned").

**Probes, cheapest first.**
- A **free-run** `--lane-diag` variant — the half that can actually see the symptom (above).
- Log the shared-energy fraction of `lane_addr_out` as a scalar. It is 16 small matrices; a
  per-checkpoint readout turns this from an autopsy into a trend.
- A/B `lane_address_rank: Some(256) → None` (the dense rim, the pre-`93628e7` control). Costs
  ~2M parameters and settles whether the bottleneck causes it or merely exposes it.
- `r` is currently equal to `d_q = 256`, which makes every `M_c` square and invertible — the
  per-lane map has full freedom to *not* differentiate. `assert_sharing` only checks
  `r < d_model`; it does not relate `r` to `d_q`. Try `r < d_q`.
- Consider a decorrelation penalty on the `M_c` (or on the queries they produce), which is the
  direct expression of "lane identity must survive the decode".

**Watch.** No existing series shows this. `joint/changed/*` cannot: it folds the lane axis into
the batch, so it scores each lane against *its own* target and a swap fails both lanes
symmetrically rather than reading as a distinct failure mode. A **per-lane-permutation** metric
(is the emitted content a better match under some other lane assignment?) would be the honest
readout and does not exist yet.

### 2. Residual spurious note-ons, and they get STUCK in free-run

The weighting change (see Done) cut the sampled false-positive rate ~19× and that is **not
yet good enough**. At
HAR-034's last checkpoint the teacher-forced render still puts 14 spurious onsets on lanes that
are silent in the reference span, and the per-lane dump shows what they are:

```
lane  onsets  median dur  1-tick        (teacher-forced, HAR-034 @ it38692)
   1       1         192    100%
   3       1         192    100%
   4       4         192    100%
   5       3         192    100%
  10       3         192    100%
  14       2         192    100%
```

Every one is a single-tick pop of exactly one grid tick, and they land hardest on lanes that
**have not sounded yet at all** — the population the retired item 7 was supposed to have
fixed, and only mostly did.

**The free-run consequence is worse than the count suggests.** Free-run carries *more* total
onsets than teacher-forced (199 vs 190) but a far lower one-tick share (8% vs 19%). The pops are
not disappearing under feedback — they are **lengthening**. A pop that teacher-forcing corrects
on the next tick is, in free-run, fed back as a real note-on; the rim copy then holds it, and
releasing it is the cell the copy argues against. HAR-034's free-run lane 7 carries 28 onsets
with a median duration of 960 against a reference 6 onsets at 576.

So this is the note-on gate and the **release** path compounding, not the gate alone. Candidate
directions: raise `active_weight_covers_releases`'s reach (it currently covers only the tick a
lane goes *fully* silent), a dedicated release weight, or an explicit maximum-duration prior.
See also item 1 — lane 7 picking up 28 onsets is as much a misassignment as an over-firing.

### 3. The silence gate is inert by construction

`IoArConfig::silence_gate` multiplies the combined rim output by `σ(·) ∈ (0, 1)` — but the
output is **logits**, so the product moves `σ(gate)` toward `0.5`, never toward `0`. It
cannot flip a sign, so it can never veto anything; all it can do is erode the copy's clean
`−β` on rest fingers. Its docstring claims the opposite.

The optimizer agrees: `sil_proj.bias` learned to `3.56 … 4.12` in HAR-032 and `2.94 … 4.47`
in HAR-034 ⇒ `g_sil ≈ 0.95…0.99`, pinned open across every weighting so far, because closing
it would *raise* the false-ON rate. ~5k parameters doing nothing.

**Options.** Make it additive in logit space (e.g. `gate += −softplus(sil_proj(P))`), or
delete it. Either changes the param set ⇒ fresh run dir.

### 4. The lane COUNT: the instrument head and the lead-in lock

Distinct from item 1 (which lane plays what) — this is how many lanes play at all. Two
compounding causes:

- the `A` tilt on the group NLL, which biases the learned `P(group = none)` down. The
  weighting change moved this: lanes carrying notes went **16 → 10** (HAR-033 → HAR-034)
  against a reference of 4 sounding in span / 13 ever instrumented. So it is *not* independent
  of the weighting, as the gate-offset sweep had suggested — an offset cannot change it, but a
  retrained `A` can.
- `clean_decoded_latents` **locks** the instrument — once a lane is set it can never return to
  `none`, and a `none` lane is hard-muted. So whether a lane sounds *at all* is an irreversible
  single draw made at its lead-in tick, from a state carrying almost no information.

The lead-in is serialized one lane per tick precisely so the 16 choices form an autoregressive
chain the model can *count* along ("12 placed, make the rest none"). `joint/changed/lead_in`
has been flat at ~60% across HAR-032/033/034 — three runs, two weightings, 12k–39k steps — so
the chain is not being used. The cheap probes are spent; this now needs its own thinking, and
it plausibly shares a root with item 1 (both are "the model does not commit to a per-lane
role").

### 5. The window curriculum is stuck near the song opening

`curriculum/window_cap` sat at ~2.5 of the song's 21 windows in HAR-032 and **2.62 in
HAR-034** — unchanged by the weighting change — so every run so far has only ever trained on
roughly the
**first 500 of 4032 grid ticks**. `max_window_index` resets to 1 each epoch and grows one
window per window that clears `frontier_gate = 0.95`, so a song's tail is only reachable
through a chain of 20 consecutive clears within one epoch.

On a corpus run this means every song contributes only its opening. Worth resolving before
reading any `ALL-NNN` result as evidence about long-range structure — and note it interacts
with item 1: the opening is exactly where lane roles are least established.

### 6. A gate threshold / temperature at generation

Largely **overtaken** by the weighting fix (see Done) — the calibration it was compensating for
is gone, and both decodes are now rendered every checkpoint. Keep only as a fallback for
residual tuning.

If it is ever built, note that free-run needs a **smaller** offset than teacher-forced —
suppression compounds through the feedback loop (`−3.47` put free-run total onsets at 1.18× the
reference while `−5.77` overshot to 0.44×).

---

## Done

### The gate weight stack: `note_gate_pos_weight 8 → 1`, `active_channel_loss_weight 10 → 1`

Shipped in two steps — `7331e47` (both to `2`, run as HAR-033) and `baa3116` (both to `1`, run
as HAR-034). ⚠ **The two knobs moved together, so the split between them is not attributable.**
`transition_loss_weight` stays at `4.0`; it is now the only per-tick concentration left, which
is the intended end state (it weights *change*, which is the thing the rim copy does not
already give away).

**It worked, and it cost nothing at convergence.** Sampled false note-ons per grid tick fell
from ~2.4 to **0.122**, gate specificity 98.15% → **99.90%**, and `joint/changed/all` went *up*
(96.98% → 98.14%) while `gate/recall` gave back 0.4pp. Renders: spurious onsets 308 → **14**,
free-run total 4.00× the reference → **1.21×**. Numbers below.

Two things this taught that the plan did not predict:

- **Old item 7 (within-lane over-density) was wrong.** It claimed the gate offset did not touch
  it and items 1–2 would not cure it. They largely did: voiced onsets 289 → 176 against a
  reference 164. What survives is a different failure — single-tick pops on never-sounded lanes
  that *lengthen* under free-run feedback (new item 2).
- **The weights were a learning accelerant as much as a distortion.** Step-matched at ~12k,
  HAR-034 is *behind* the control on every learning series (recall 95.90 vs 98.72,
  `joint/changed/all` 91.03 vs 94.33, `window_cap` 1.37 vs 2.22); it only passes after ~2× more
  steps. A corpus run must budget for the slower ramp rather than reading an early plateau as a
  regression.

### Gate-logit offset sweep (branch `HAR-032-A`, commit `a875d47`)

A diagnostic pass that adds a constant offset to the gate logits at decode time, to separate
"the model does not know" from "the decode threshold is in the wrong place". **The tilt
hypothesis is confirmed.**

### Grid-driven timing, a chunked teacher-forced span, and both decodes per render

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

**Then the timing fix, which was both a correctness bug and the blocker for the real win.**
`step_pos` was a counter advanced by each decode's *predicted* stack bits — so at ~98.4%
stack specificity, one wrong bit early on offset the teacher-forced render's clock for the
whole rest of its span, feeding the model an increasingly out-of-distribution clock. The
render that exists to show "the per-tick distribution with **no** drift" was itself drifting.

Timing now comes from the real grid whenever every input tick is real
(`Rollout::timing_from_real_grid`). That also makes the teacher-forced model input
decode-independent, which collapses the whole span into **one chunked forward**
(`chunked_span`) — the same call training makes over a window — instead of ~300 recurrent
steps. Both decodes read those logits, which is the literal "one forward, two decodes".
Pinned tick-for-tick against the recurrent path, clock enabled, by
`generation::tests::a_chunked_span_answers_every_tick_exactly_as_stepping_would`.

⚠ This **changes the sampled teacher-forced render's output** — deliberately. Renders from
before it are not byte-comparable. Free-run timing is untouched and must stay that way: there
the decode's own step count *is* the truth.

Still open from this thread: `decode_tick_heads` does one device sync per (tick, decode)
— ~1200 per checkpoint. With the teacher-forced logits now all resolved upfront, its span
could decode in a single transaction and leave a pure host-side loop.

### `note_on/false_ons` chart

Expected spurious note-ons per grid tick under a sampled decode, split `voiced` / `muted`,
plus `spec_{voiced,muted}` on `note_on/gate`. Exists because every frontier metric decodes by
**argmax** while generation **samples**, and because a percentage cannot show the audible
range. See `CLAUDE.md` §TensorBoard planes.

---

## Measured evidence

### HAR-033 / HAR-034 (single song, the weighting A/B)

Config: HAR-032 = `pos_w 8 / A 10` (control, 18.0k steps), HAR-033 = `2 / 2` (12.2k),
HAR-034 = `1 / 1` (38.7k). TensorBoard, mean of the last 200 windows:

| series | HAR-032 | HAR-033 | HAR-034 |
|---|---|---|---|
| `note_on/false_ons/all` | ~2.4 *(est. from specificity)* | 0.525 | **0.122** |
| `note_on/false_ons/muted` | — | 0.387 | **0.068** |
| `note_on/false_ons/voiced` | — | 0.137 | 0.053 |
| `note_on/gate/specificity` | 98.15% | 99.57% | **99.90%** |
| `note_on/gate/recall` | 99.35% | 97.93% | 98.93% |
| `joint/changed/all` | 96.98% | 95.05% | **98.14%** |
| `joint/changed/lead_in` | 59.8% | 60.0% | 61.1% |
| `curriculum/window_cap` | 2.52 | 2.07 | 2.62 |

**Step-matched at ~it12k**, which is where the speed cost shows — the same three runs read the
other way round:

| series @ ~12k | HAR-032 | HAR-033 | HAR-034 |
|---|---|---|---|
| `note_on/gate/specificity` | 97.69% | 99.57% | 99.77% |
| `note_on/gate/recall` | 98.72% | 97.92% | 95.90% |
| `joint/changed/all` | 94.33% | 94.88% | 91.03% |
| `curriculum/window_cap` | 2.22 | 2.02 | 1.37 |

Renders, `scripts/midi_stat.py --against`, 164-onset reference on lanes 0/7/9/12:

| render | spurious | voiced | vs ref | 1-tick | lanes |
|---|---|---|---|---|---|
| HAR-032 TF @ offset 0 | 308 | 289 | — | 79% | — |
| HAR-033 TF @ it11.5k | 93 | 202 | 1.80× | 46% | 16 |
| **HAR-034 TF @ it38.7k** | **14** | **176** | **1.16×** | 19% | 10 |
| HAR-034 TF-argmax | 8 | 170 | 1.09× | 15% | 8 |
| HAR-034 free-run | 15 | 184 | 1.21× | 8% | 9 |
| HAR-034 free-run argmax | 11 | 172 | 1.12× | 9% | 7 |
| (reference) | 0 | 164 | 1.00× | 6% | 4 |

The free-run / teacher-forced pair is the stuck-note readout (open item 2): free-run carries
*more* onsets at a *lower* one-tick share, so the pops are lengthening under feedback rather
than vanishing. HAR-034 free-run lane 7: 28 onsets at median duration 960, against a reference
6 at 576.

Learned scalars, HAR-034 `ar-model.bpk`:

- `copy_scale`: `9.30 9.22 8.99 8.95 8.77 8.01 8.28 7.42 | 11.16 instr | 5.33 stack`, up from
  HAR-032's `7.59 … 6.53 | 8.37 | 5.32` and an init of `6.0`. With the tilt gone the copy
  absorbed more of the work, which is the tilt story holding together.
- `sil_proj.bias`: `2.94 … 4.47` ⇒ still pinned open (open item 3).
- Per-lane rim map coherence (open item 1): see that item's table.

### HAR-032 (single song, the pre-A/B architecture)

TensorBoard, mean of the last 200 windows at ~it15.5k:

| series | value | reading |
|---|---|---|
| `note_on/gate/specificity` | 98.24% | ⇒ ~2.2 sampled false note-ons **per grid tick** |
| `note_on/gate/recall` | 99.35% | omissions are not the problem |
| `joint/unmasked/silent` | 88.6% | ⇒ argmax false-positive rate ≈ 0.095% per finger-tick |
| `joint/changed/lead_in` | ~60% | flat for the whole run |
| `rim_gate/mean` | copy 90.2%, temporal 64.8% | the copy is engaged |
| `curriculum/window_cap` | ~2.5 of 21 | see open item 5 |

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
the ones the weighting change later removed (`8 × 10 × 4`), so that tilt explains it without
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
