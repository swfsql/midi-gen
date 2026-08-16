# BACKLOG

Working notes that deliberately do **not** live in `CLAUDE.md`: open work, the measured
evidence behind decisions already taken, and a decoder ring for old commits and memory
files.

The split: `CLAUDE.md` describes the system **as it is now** and stays run-agnostic.
Anything of the form *"run X measured Y"* or *"Z used to be W"* belongs here. Per-change
narrative belongs in the commit message.

Runs are `HAR-NNN` (single song, `runescape-harmony.mid`) and `ALL-NNN` (whole corpus),
with artifacts under `/shared/artifacts/<name>/`. `scripts/` reads a run's TensorBoard,
checkpoints and renders, and answers corpus-level questions off the `.mid` files themselves
— see `scripts/README.md` (two of them need `pip install -r scripts/requirements.txt`; the
box does not preserve pip installs).

---

## Open

Ordered by priority. Where an item names a knob it is its own A/B, and the stated control is
the value every result before it was measured on. Changing a **config field** or the **param
set** needs a fresh `name--NNN` dir (burn's `Config` derive gives deserialization no defaults).

Moving two knobs in one run costs the attribution — the weighting change below did exactly
that and the split between its two halves is now unknowable. It was worth it there because the
pair was predicted to act on the same mechanism; do not make it the habit.

### 1. Cross-lane onset bleed: one lane's event leaks into the lanes that are holding

**The symptom, by ear, in the free run — two forms, with different fates.**

- **Leak (PERSISTS to the latest checkpoint).** A quiet-but-instrumented lane pops a note
  closely related to *another* lane's melody; once popped and stuck it may continue with a few
  more of that melody's notes. Sometimes two lanes that should both be quiet replicate the same
  super-position.
- **Absorb-and-drain (LARGELY RESOLVED, slowly).** A lane super-imposes another's melody
  outright and the source lane thins out or stops. Common at early checkpoints, gone by the
  late ones — the model learns its way out, but it takes a long time. **A learning-incentive
  boost for this is wanted**, since nothing in the objective rewards it directly.

The drain is visible in the renders (`scripts/midi_stat.py`, onsets per lane, same 288-tick
span):

| lane | reference | e7815 | e24973 |
|---|---|---|---|
| 0 | 56 | **33** (59%) | 63 (113%) |
| 7 | 6 | **0** | 28 |
| 9 (drums) | 14 | **5** (36%) | 15 (107%) |
| 12 | 88 | **104** (118%) | 78 (89%) |

At e7815 lane 12 carried **69%** of all onsets against a reference 54%, while 0/7/9 drained; by
e24973 every major lane is within ±13% of its reference count. So the two forms are not one
phenomenon at different strengths — one heals with training and the other does not.

**Measured, `--lane-diag` on HAR-034 (teacher-forced, 304 ticks).** A melodic lane that should
be HOLDING fires a spurious note-on:

| holding melodic lane | argmax | sampled | population |
|---|---|---|---|
| **another lane onsets that tick** | 0.148% | 0.262% | 1433 lane-ticks |
| no other lane onsets | **0.000%** | 0.009% | 2821 lane-ticks |

Every argmax false positive in the span lands on a tick where some other lane onsets — none at
all on the 2821 quiet ones — and the sampled rate is **29× higher** there. The leaked note is
not arbitrary: **82% of them (14/17) carry a pitch class another lane struck that same tick**,
against a 10% chance baseline. Twice, two different silent lanes leaked the *same* note on the
same tick (t=247, lanes 2 and 3, both pitch class 9) — the replicated super-position, visible
under teacher-forcing.

So the per-tick distribution already contains the seed. What teacher-forcing cannot show is the
*sustained* version — the note sticking, the follow-on notes, the source lane thinning out —
because the teacher corrects the leak on the next tick. That is item 2's stuck-note mechanism
compounding this one's seed, and it is why the two items are probably one.

**And in the free run it accumulates** (`lane-diag-free/`, 256 ticks past a 48-tick seed).
Onsets per lane per window, plus how many lanes sound at all:

```
lane |    48    80   112   144   176   208   240   272
   0 |     6     6     4     7     4     0     7     5
   2 |     0     0     0     0     0     0     2     3
   3 |     0     0     0     0     0     0     0     1
   4 |     0     0     0     1     0     0     2     2
   7 |     1     0     7     8     4     2     8     3
  10 |     0     0     0     0     0     0     0     1
  12 |     8    10     8     7     5     9     8     9
   9 |     0     0     3     1     0     1     5     5
lanes|     3     2     4     5     3     3     6     8
```

- **No drain.** Lane 12 (the busiest) holds its part start to finish, and lane 0 nearly so —
  consistent with that form having healed.
- **Lane 7 acquires one.** It starts at the reference's ~1 onset per window and becomes a busy
  lane from t=112 on (33 onsets over the free run against a reference ~6). The leak sticks.
- **The lane count climbs 3 → 8.** Lanes 2, 3, 4 and 10 wake up only in the last two windows.
  Contamination compounds with distance from the seed, which is precisely what teacher-forcing
  cannot show.

And the leak is **time-locked, not just pitch-related**: all 12 sparse-lane onsets landed on a
tick where a busy lane also onset, against a baseline of 36% of ticks carrying one — `p ≈ 4e-6`
under independence — and 58% shared its pitch class (chance 15%). So the sparse lanes are not
firing on their own schedule at all; they fire *when something else does*.

**The lanes are NOT confused about their roles — that hypothesis is refuted.** This item used to
claim the per-lane read maps had converged and lanes could no longer be told apart. The
assignment matrix says otherwise: scored against its own target on its own changed ticks, each
sounding lane beats every other lane by 20–160×.

| predicted lane | own target | best other lane |
|---|---|---|
| 0 | 97.2% | 0.0% |
| 7 | 57.1% | 7.1% |
| 12 | 98.3% | 0.6% |

3/3 sounding lanes win their own target. Folded over all 16 lanes the same decode reads 97.17%
against the trainer's `joint/changed/all` of 98.14% — it is the training metric, reproduced.

**So the 36% shared read-map energy is a COMMON MODE, not a collapse.** The measurement stands
(`lane_addr_out` shared energy 22.9% / 21.6% / 36.0% over HAR-032/033/034, the write side
near-orthogonal at `|cos| ≈ 0.016`), but its reading inverts: remove each tick's cross-lane mean
and the residuals are essentially orthogonal (`cos 0.0062`) and demonstrably carry working
lane-specific information. All 16 lanes genuinely do share "mostly hold, mostly rest" — that is
what the shared component encodes. Identical-input lane pairs also stay distinguishable
(`|Δgate| 1.35` against `|gate| 11.6`, `cos 0.967`).

**Where it does go wrong is the SPARSE lane, and it fails on everything at once.**

| lane | reference onsets | joint | gate | key | instrument |
|---|---|---|---|---|---|
| 0 | 56 | 97.2% | 98.1% | 99.0% | 99.1% |
| **7** | **6** | **57.1%** | **64.3%** | **50.0%** | **92.9%** |
| 9 (drums) | 14 | 100.0% | 100.0% | 100.0% | 100.0% |
| 12 | 88 | 98.3% | 98.9% | 99.8% | 99.4% |

Lane 7 is the sparsest sounding lane and is bad on *every head simultaneously* — the signature
of "barely supervised", not of lane confusion. It also takes 7 of the 17 leaks, and it is the
lane that blows up in the free run (28 onsets against a reference 6, median duration 960 against
576). Sparse lanes look like the shared root of this item and item 2.

**Why the loss does not price it.** A leaked note costs `joint/changed/*` exactly one wrong
lane-tick, identically to any other error: the metric folds the lane axis into the batch, so
"lane B played lane A's note" and "lane B played a random note" are the same number. Nothing in
the objective says an event belongs to exactly one lane.

**Probes, cheapest first.**
- ✅ **Done**: the free-run `--lane-diag` half (`lane-diag-free/`, sections F1–F3), captured
  from inside the render's own rollout. Measured above.
- Re-run the dump under two or three `LaneOrder::Random` draws. If the weakness follows the
  *sparse part* rather than lane index 7, it is a supervision problem; if it follows the index,
  lane identity is implicated after all. Cheap, and decisive between the two readings.
- Promote the bleed rate to a logged series — it is a conditional false-positive rate, and
  `note_on/false_ons` already computes the unconditional one.
- Only if those implicate the rim: A/B `lane_address_rank: Some(256) → None` (the dense rim, the
  pre-`93628e7` control, ~2M parameters), or `r < d_q` — `r` currently equals `d_q = 256`, which
  makes every `M_c` square and invertible, and `assert_sharing` never relates the two.

**Caveats.** One song, one permutation (`Sorted`), 17 leak events, and lane 7 carries only 14
changed ticks. The direction is strong (0.000% is a hard floor) but the magnitudes are not.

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

**These pops are not uniform noise — item 1 measured where they come from.** Every argmax
false positive on a holding lane in that span fires on a tick when another lane onsets, and 82%
carry that lane's pitch class. So the residual is a *routing* failure at event ticks, not a
threshold sitting slightly too low, and this item is plausibly item 1 plus feedback: lane 7's
28 free-run onsets against a reference 6 are the same lane that takes 7 of the 17 leaks.

### 3. ✅ The silence gate was inert by construction — replaced by the rectified veto

**Shipped for HAR-035.** `IoArConfig::silence_gate` is gone; `IoArConfig::silence_veto` is the
replacement. Kept here because the diagnosis is the design rationale, and because **every run
to date is a fair "off" control** for it.

**The diagnosis.** The old gate multiplied the combined rim output by `σ(·) ∈ (0, 1)` — but
the output is **logits**, so the product moves `σ(gate)` toward `0.5`, never toward `0`. It
could not flip a sign, so it could never veto anything; all it could do is erode the copy's
clean `−β` on rest fingers. On a resting finger at `ℓ ≈ −9` a fully closed gate *raised* the
on-probability ~4000×, and against a false positive at `ℓ = +2` the best it could win was a
coin flip. Two further faults found while implementing:

- On the **softmax** segments `×g` is a **temperature**: closing it made the key *more* random.
- It landed at `model/mod.rs`'s rim, **before** `condition_logits`. So a closing gate flattened
  the octave/member *base* while leaving the zero-init chain correction at full size —
  desynchronising the two factors of a chained head, and worsening as it closed.

The optimizer agreed: `sil_proj.bias` learned to `3.56 … 4.12` in HAR-032 and `2.94 … 4.47` in
HAR-034 ⇒ `g_sil ≈ 0.95…0.99`, pinned open across every weighting, because closing it would
*raise* the false-ON rate. Companion evidence: `copy_scale` climbed 6.0 → 9.30 while
`g_sil ≈ 0.97` — multiply out and effective `β ≈ 9.0`, i.e. a constant ~3% shrink the copy paid
back. That is the whole reason prior runs are a valid control.

**What shipped**: `v[f] = softplus(W·q_t[ch] + b)` subtracted from the logits, `W` zero-init,
`b = −2`, no output scale, ungated, `2·fingers + 1` slots. Rationale in
`IoArConfig::silence_veto` and CLAUDE.md §Formulas; the reasoning that moved between the
proposal and the ship:

- **Which slots — every sigmoid, nothing else.** Earlier draft said fingers-only. Corrected:
  restrike and the stack bit are sigmoids too, and withholding the term from them withholds
  real expressive power. The softmax segments get nothing for a *mathematical* reason, not a
  statistical one — a uniform additive shift on a softmax is the exact identity, so a slot
  there would be a no-op carrying parameters. (This supersedes the earlier "no positive
  examples for `group[none]`" argument, which was true but not the reason.) On the stack bit
  the fixed sign points toward **settling sooner**, which is the direction the rollout's
  runaway guard already defends — the risk is truncated stacks, not unbounded ones.
- **Gate and restrike get SEPARATE slots per finger.** They encode different predicates
  (existence vs articulation-given-existence) over different populations: restrike's BCE is
  masked to target-**active** fingers (`loss/mod.rs`), so it contributes nothing on the resting
  and releasing fingers the gate cares about, while the abundant sustain-with-`bit = 0`
  population would push a shared scalar **up** — onto the gate of a correctly sounding note.
  Restrike also wants the term *bidirectionally* (the copy re-predicts a restrike on the tick
  after every restrike), which a one-sided term only half serves — a known limitation, not a
  bug.
- **No learnable output scale.** The proposal reached for the `TiedOut` / ReZero idiom (`s`
  init 0) to get an exact no-op at init. Dropped, because the tension it solves is not real:
  the residual at `b = −2` is a *constant* `0.127` on every slot, lane and tick — that is a
  bias, and the readout's own bias absorbs it in a step or two. What must be absent at init is
  **structure**, and `W = 0` already gives that. Meanwhile `∂v/∂W = σ(−2)·q = 0.119·q ≠ 0`, so
  the weight moves on step 1 without any bootstrap. The scale would have cost two things: it
  zeroes `∂L/∂W` at init (`W` frozen until `s` moves), and at init `v` is constant, so `∂L/∂s`
  is one global scalar — "is the gate on average too high?" — deciding the term's **sign**. A
  negative `s` turns the rectifier into a global additive *boost*, permanently. The sign is
  load-bearing: a bidirectional ungated term on the gate column is just "ungate that column",
  and the copy's free holds go with it.
- **Read `q`, not `P_t`.** Cheaper (`d_q → slots` beats `f_io → slots`), and a per-finger
  function of the lane's own previous tick is *identical* across the two populations item 1
  separates ("another lane onsets" 0.148% vs "nobody does" 0.000%) — that information is in the
  state and nowhere else. Its content is redundant besides: "was this finger resting?" is what
  the structural copy already encodes. Consequence: the veto is inert under `bypass`, which
  runs no temporal query.

The placement is the point: an ungated downward term is the one thing that can oppose a
wide-open `g_copy` (mean 90.2% in HAR-032, exactly 1.000 on HAR-030's stuck tick), which is
item 2's failure mode.

**What to watch on HAR-035.** `note_on/false_ons` (`{all, voiced, muted}`) against
`joint/changed`; the veto is meant to buy the first without paying the second. `bit/restrike`'s
recall is the canary for the restrike slots — a one-sided term can suppress spurious restrikes
but cannot help genuine ones, so a falling recall against a rising specificity means the
restrike slots want their own bidirectional treatment. A per-slot mean readout of `v` is not
logged yet; `bpk_read.py` on `veto_proj` covers it offline.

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

**The lock is not a modelling shortcut — it is what the corpus demonstrates** (census below).
The instrument rides *note events*, not program-change ticks, so a lane is either silent and
`none` for its whole length or sounding and instrumented from tick 0: `none → instrument` and
`instrument → none` both occur **zero** times in 4902 sounding lanes. `instrument → other
instrument` is real (87 events) but never touches `none`.

That changes what a fix can be. "Let the model revise the draw later" is a capability with no
training signal behind it — nothing in training ever revises it, so nothing could teach it.
The options are to make the single draw better, or to manufacture the signal. The second is
already written down as a TODO at `note_sequence/mod.rs:1360` ("consider sometimes randomly
delaying the early initialization of the instruments so the model better learns to change
instruments on-the-fly"), and it sits in direct tension with the no-off-marginal-training
principle: delaying establishment is arguably a *representation* choice about when a lane's
instrument becomes known rather than augmentation, and progressive lane entries are musically
ordinary — but it is unambiguously a distribution the corpus does not contain. Decide it
deliberately.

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

A sharp instance, from the census below: mid-song instrument changes sit at p50 = 49% of song
length, and only **30 of 87** fall within the first 500 musical steps — an *upper* bound, since
one musical step spans ≥ 1 grid tick. So corpus-wide, across every run to date, the instrument
head has been trained on the lead-in establishment plus at most ~30 change events.

### 6. A gate threshold / temperature at generation

Largely **overtaken** by the weighting fix (see Done) — the calibration it was compensating for
is gone, and both decodes are now rendered every checkpoint. Keep only as a fallback for
residual tuning.

If it is ever built, note that free-run needs a **smaller** offset than teacher-forced —
suppression compounds through the feedback loop (`−3.47` put free-run total onsets at 1.18× the
reference while `−5.77` overshot to 0.44×).

### 7. PROPOSAL (user, not yet worked): lane stacking, and positions inside a stack

Not actionable yet — recorded so the design survives the session. Two halves:

**Give the LANES stacking semantics too.** They already have it for one thing: the opening
lead-in serializes the 16 instrument establishments one lane per tick. The proposal is to
extend that to *every* tick, so a step's cross-lane changes serialize the way a lane's
per-finger changes already do. Today one-change-per-tick is a **per-lane** grammar and all 16
lanes are still sampled independently within a tick (`CLAUDE.md` says so explicitly) — which is
exactly the independence item 1 measures leaking. If a tick carried at most one *lane's* change,
a leak would have to displace a real event rather than ride alongside it.

**Give a stack a POSITION.** The clock advances per musical step and is frozen for a whole
stack (`ClockCursor`), so every tick inside a stack shares one position and the model is left to
infer where it is in the run from state alone. An SSM should manage that, but the model is small
and a positional signal is cheap — for the finger stack and, under the above, for the lane stack
too. The precedent is direct: serializing simultaneous onsets into a finger stack helped
enormously in the AE era, when the single-lane model could not predict simultaneous onsets.

The hypothesis is that making lanes and fingers alike in their stacking semantics is what makes
lane separation easy, rather than something the model has to hold together by itself.

Costs: a wider grid (every multi-lane step gets wider), a changed io layout and clock, and a
fresh `name--NNN` dir. Worth measuring the width blow-up on the corpus before committing.

**Measure it as `Σ_s Σ_i c_i` vs `Σ_s max_i c_i`, twice**: pooled, *and* restricted to the
first `window_ticks × max_consecutive_windows` of each song. Item 5 says every run so far has
consumed only the opening, which is precisely where lanes co-onset hardest (everyone enters),
so the pooled ratio understates the cost in the region that actually gets trained. Compare
against the current grid **including** its `D(0) = LANES` lead-in, since full serialization
subsumes that construction — part of the widening is already being paid. Hold steps are `D = 1`
either way, so the blow-up concentrates on event steps and the ratio is empirical.

**A cheaper probe first: a within-tick lane chain.** The mechanism is already in the repo twice
(`ChainCond`: pc → octave, group → member). Ascending over lanes, `q_t[c] += Σ_{c' < c} W ·
lane_in(drawn_row[c'])` with `W` zero-init ⇒ starts as today's independent product, a clean A/B
paying weight decay for any cross-lane dependence. Training costs nothing (the selector is the
target row, teacher-forced, one chunked pass); no grid, clock or data-layout change; and under
`LaneOrder::Random` the chain order is a fresh permutation per parse, so it learns an
order-agnostic "condition on whoever went before". It buys the *selection* the leak needs ("A
took it, I hold") but **not** the density anchor — only serialization makes a leak displace a
real event instead of adding one. Run it first: if it moves the bleed rate, serialization is
worth its cost; if it does not, the leak is something else. Its cost lands entirely in the
rollout — each lane's context needs the previous lanes' *drawn and cleaned* rows, so the 16
readouts serialize with a clean between each, and `decode_tick_heads` already syncs once per
(tick, decode) ⇒ 16× that per tick. Affordable (renders are a per-checkpoint diagnostic) but it
makes the `decode_tick_heads` sync a soft prerequisite, and it shows up as slower checkpoints,
which is easy to misattribute.

Note from the census below what the *existing* within-stack instrument slot is worth: outside
the lead-in, a lane changes instrument 87 times in the whole corpus. The "instrument first,
then fingers ascending" position inside a stack is very nearly a lead-in-only phenomenon.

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

### `--lane-diag` + `scripts/lane_diag.py`

One chunked teacher-forced forward, dumped as `.npy` (logits, targets, and both chain
correction tables), so the lane-identity question can be re-asked in Python without a CUDA run
per hypothesis. Five measurements; see the module docs. It refuted the read-rim collapse
hypothesis and found the onset bleed instead — both now in open item 1.

**Two traps it encodes, both of which caught me first.**

`IoAr::output_logits` returns the octave and member segments **unconditioned** — they are the
chain's first factor, and the second is *entirely* in a correction selected by the first
factor's outcome. Decoding without it scores the octave **marginal**: 53% where the conditioned
decode reads 100%, because the true octave sits a median 13.8 logits behind the max until the
correction lands. Sizing that correction from the static parameters (`octave_cond.bias` ≤ 0.13
against gate logits ~11.6) is what makes it look ignorable — the dynamic term is `code(q)·U`
and scales with `‖q‖`. Any consumer that decodes, scores or dumps these logits must apply
`condition_logits` or ship `cond_tables` with them. Now documented at `output_logits` itself.

The **assignment matrix and the bleed measure different things**, and only the second sees the
symptom. `S[p, t]` asks whether lane `p` can impersonate lane `t` on `t`'s own changed ticks —
a question about roles, which the model passes. The symptom is the complement: does `p` fire at
all on a tick where it should hold and someone else onsets? A model can be perfect on the first
and bad on the second, and this one is.

Validation: the folded decode reproduces the trainer's `joint/changed/all` (97.17% vs 98.14%),
and the octave bug was caught by an independent path — the argmax teacher-forced render's ch12
octaves match the reference almost exactly.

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
- `sil_proj.bias`: `2.94 … 4.47` ⇒ still pinned open (the removed gate; item 3).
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
- `sil_proj.bias`: `3.56 … 4.12` ⇒ `g_sil ≈ 0.98` (the removed gate; item 3).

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

### Instrument-change census (whole corpus, `scripts/instrument_changes.py`)

Motivated open items 3/4/5/7. **Counting `ProgramChange` messages answers the wrong
question** — the parse stores no such event. It keeps a running `active_instruments[16]`,
stamps it onto each *note-on* (`note_sequence/mod.rs:1284–1290`), back-fills the first stamp
to tick 0 and forward-fills every later one to the end of the song (`1355–1376`). The script
reproduces that pipeline; its sounding-lane total lands on the documented **4902** exactly,
which is its regression test.

| | |
|---|---|
| songs | 415 |
| songs with ≥1 mid-song instrument change | 38 (9.2%) |
| sounding lanes | 4902 |
| sounding lanes that change instrument | 42 (0.9%) |
| mid-song change events | 87 |
|   crossing a group boundary | 61 |
|   same group, different member | 26 |
|   drum-lane kit swap | 1 |
| program changes on silent lanes | 37 *(invisible to the representation)* |
| change position, fraction of song | p50 0.49, max 0.98 |
| changes within the first 500 musical steps | 30 / 87 |
| changes per changing lane | 1×31, 2×3, 3×5, 4×2, **27×1** |

The 27-event outlier is `runescape-egypt.mid` ch0 — one lane cycling instruments carries 31%
of every change event in the corpus. Under `LaneOrder::Random` it lands on any lane slot.

**Two structural facts, not statistics.** Because the instrument rides note events:

- a lane with no notes is `none` for its whole length; a lane with notes is instrumented from
  tick 0. So `none → instrument` and `instrument → none` are **unreachable**, not merely rare
  — the io can express them and the corpus demonstrates neither (item 4's reframing; it was
  also item 3's original reason to skip the instrument slots, though the shipped veto skips
  them for the stronger reason that a shift on a softmax is the identity).
- a program change with no note after it never reaches the model at all (37 in the corpus).

Two corpus mechanics worth knowing before running anything over it: `MIDI_FILES_PATTERN` is
`/shared/data/runescape/*.mid`, which at time of writing holds **one** file
(`runescape-harmony.mid`) — the 415 live in `bak/`, and the pattern needs restoring before an
`ALL-NNN` run. And `runescape-attack 1.mid` is RIFF-wrapped RMID: `midly` reads it, `mido`
refuses, so any Python sweep must strip the wrapper or it silently drops a song (12 lanes —
the difference between 4890 and 4902).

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
