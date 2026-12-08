# BACKLOG

Working notes that deliberately do **not** live in `CLAUDE.md` or the code: open work, the
measured evidence behind decisions already taken, and a decoder ring for old commits and
memory files.

The split: `CLAUDE.md`, the module headers and the ADRs describe the system **as it is now**,
and they stay run-agnostic.
Anything of the form *"run X measured Y"* or *"Z used to be W"* belongs here. Per-change
narrative belongs in the commit message.

Runs are `HAR-NNN` (single song, `runescape-harmony.mid`) and `ALL-NNN` (whole corpus),
with artifacts under `<artifacts>/<name>/`. `scripts/` reads a run's TensorBoard,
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

**After HAR-036, items 1 and 2 need re-measuring before they can be worked on.** Lane
serialization changed what both of them are: their old metrics described a failure the
sampler can no longer express, and each now reduces to a narrower question the new
`schedule/acc` chart answers directly. Both entries open with what survived and what has to be
re-run. Item 5 is the one item HAR-036 made unambiguously *worse*, and is the most likely thing
to be blocking everything else.

### 1. Cross-lane onset bleed: one lane's event leaks into the lanes that are holding

**Status after HAR-036 (lane serialization): the ADD form is now structurally impossible;
whether the leak survives as a DISPLACEMENT is the open question, and it is a fresh
measurement, not a re-read of the old one.** A tick carries at most one change of one lane,
drawn from a single categorical, so two lanes can no longer fire together and a holding lane
cannot pop a note alongside the lane that is actually moving. What that does *not* rule out is
the model spending its one draw on the wrong lane — naming a quiet lane and giving it the
melody that belonged to the moving one. The old metric (`--lane-diag`, "share of a lane's
predicted onsets that carry a co-onsetting lane's pitch class") does not measure that, because
under the new grammar there is no co-onsetting lane. **The replacement metric is
`schedule/acc`'s `moving` series plus the acting head's confusion over lanes** — build the
latter into the `--lane-diag` dump before drawing any conclusion. Everything below is the
pre-serialization evidence and is kept as the baseline the new measurement has to beat.

**The symptom, by ear, in the free run — two forms, with different fates.**

- **Leak (PERSISTS to the latest checkpoint).** A quiet-but-instrumented lane pops a note
  closely related to *another* lane's melody; once popped and stuck it may continue with a few
  more of that melody's notes. Sometimes two lanes that should both be quiet replicate the same
  super-position.
- **Absorb-and-drain (LARGELY RESOLVED, slowly).** A lane super-imposes another's melody
  outright and the source lane thins out or stops. Common at early checkpoints, gone by the
  late ones — the model learns its way out, but it takes a long time. **A learning-incentive
  boost for this is wanted**, since nothing in the objective rewards it directly.

The drain is visible in the renders (`scripts/midi_stat.py`, onsets per channel, where channel
`i` of a render is lane `i`, same 288-tick span):

| lane | reference | e7815 | e24973 |
|---|---|---|---|
| 0 | 56 | **33** (59%) | 63 (113%) |
| 7 | 6 | **0** | 28 |
| 9 (drums) | 14 | **5** (36%) | 15 (107%) |
| 12 | 88 | **104** (118%) | 78 (89%) |

At e7815 lane 12 carried **69%** of all onsets against a reference 54%, while 0/7/9 drained; by
e24973 every major lane is within ±13% of its reference count. So the two forms are not one
phenomenon at different strengths — one heals with training and the other does not.

**Unmoved by HAR-035's rectified veto** — same 0.148% argmax rate, same 17 leaks, same
time-locking (§Measured evidence → HAR-035). The veto reads `q`, so it *could* have learned the
cross-lane predicate; nothing forced it to, and it did not. This item is exactly where it was.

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
(`|Δnote gate| 1.35` against `|note gate| 11.6`, `cos 0.967`).

**Where it does go wrong is the SPARSE lane, and it fails on everything at once.**

| lane | reference onsets | joint | note gate | key | instrument |
|---|---|---|---|---|---|
| 0 | 56 | 97.2% | 98.1% | 99.0% | 99.1% |
| **7** | **6** | **57.1%** | **64.3%** | **50.0%** | **92.9%** |
| 9 (drums) | 14 | 100.0% | 100.0% | 100.0% | 100.0% |
| 12 | 88 | 98.3% | 98.9% | 99.8% | 99.4% |

Lane 7 is the sparsest sounding lane and is bad on *every output head simultaneously* — the signature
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

**Status after HAR-036: the mechanism described below is cut off at two points, and the
residue is a different failure that has not been measured.** The pops were one Bernoulli per
finger per lane per tick, all 16 lanes at once; now a tick spends one draw on one lane and
copies the other fifteen, so a pop must win the acting draw *and* the slot draw against the
real event competing for the same tick. The lengthening story is cut too: a pop that gets fed
back can only be extended by a lane that keeps being named. What can still happen is the model
spending a tick on a silent lane — the same wrong-lane failure item 1 now reduces to — so
**`note_on/false_ons` and `schedule/acc`'s `moving` are now the same question asked twice**,
and a divergence between them is informative. Re-measure before acting on anything below; it
is the HAR-034 baseline.

The weighting change (see Done) cut the sampled false-positive rate ~19× and that is **not
yet good enough**. At
HAR-034's last checkpoint the teacher-forced render still puts 14 spurious onsets on lanes that
are silent in the reference span, and the per-channel dump shows what they are:

```
chan  onsets  median dur  1-musical-step   (teacher-forced, HAR-034 @ it38692)
   1       1         192    100%
   3       1         192    100%
   4       4         192    100%
   5       3         192    100%
  10       3         192    100%
  14       2         192    100%
```

Every one is a pop of exactly one musical step (192 MIDI ticks), and they land hardest on lanes that
**have not sounded yet at all** — the population the *retired* item 7 (within-lane
over-density, refuted by the note-gate offset sweep; see Done) was supposed to have fixed, and only
mostly did. Not the live item 7 above, which is a different question that reused the number.

**The free-run consequence is worse than the count suggests.** Free-run carries *more* total
onsets than teacher-forced (199 vs 190) but a far lower one-musical-step share (8% vs 19%). The pops are
not disappearing under feedback — they are **lengthening**. A pop that teacher-forcing corrects
on the next tick is, in free-run, fed back as a real note-on; the rim copy then holds it, and
releasing it is the cell the rim copy argues against. HAR-034's free-run lane 7 carries 28 onsets
with a median duration of 960 against a reference 6 onsets at 576.

So this is the note gate and the **release** path compounding, not the note gate alone. Candidate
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

**The diagnosis.** The old silence gate multiplied the combined rim output by `σ(·) ∈ (0, 1)` — but
the output is **logits**, so the product moves `σ(logit)` toward `0.5`, never toward `0`. It
could not flip a sign, so it could never veto anything; all it could do is erode the rim copy's
clean `−β` on rest fingers. On a resting finger at `ℓ ≈ −9` a fully closed silence gate *raised* the
on-probability ~4000×, and against a false positive at `ℓ = +2` the best it could win was a
coin flip. Two further faults found while implementing:

- On the **softmax** segments `×g` is a **temperature**: closing it made the key *more* random.
- It landed at `model/mod.rs`'s rim, **before** `condition_logits`. So a closing silence gate flattened
  the octave/member *base* while leaving the zero-init chain correction at full size —
  desynchronising the two factors of a chained head, and worsening as it closed.

The optimizer agreed: `sil_proj.bias` learned to `3.56 … 4.12` in HAR-032 and `2.94 … 4.47` in
HAR-034 ⇒ `g_sil ≈ 0.95…0.99`, pinned open across every weighting, because closing it would
*raise* the false-ON rate. Companion evidence: `rim_copy_scale` climbed 6.0 → 9.30 while
`g_sil ≈ 0.97` — multiply out and effective `β ≈ 9.0`, i.e. a constant ~3% shrink the rim copy paid
back. That is the whole reason prior runs are a valid control.

**What shipped**: `v[f] = softplus(W·q_t[ch] + b)` subtracted from the logits, `W` zero-init,
`b = −2`, no output scale, no rim gate, `2·fingers + 1` slots. Rationale in
`IoArConfig::silence_veto` and ADR-0003; the reasoning that moved between the proposal and the
ship:

- **Which slots — every sigmoid, nothing else.** Earlier draft said fingers-only. Corrected:
  restrike and the stack bit are sigmoids too, and withholding the term from them withholds
  real expressive power. The softmax segments get nothing for a *mathematical* reason, not a
  statistical one — a uniform additive shift on a softmax is the exact identity, so a slot
  there would be a no-op carrying parameters. (This supersedes the earlier "no positive
  examples for `group[none]`" argument, which was true but not the reason.) On the stack bit
  the fixed sign points toward **settling sooner**, which is the direction the rollout's
  runaway guard already defends — the risk is truncated stacks, not unbounded ones.
- **The note gate and restrike get SEPARATE slots per finger.** They encode different predicates
  (existence vs articulation-given-existence) over different populations: restrike's BCE is
  masked to target-**active** fingers (`loss/mod.rs`), so it contributes nothing on the resting
  and releasing fingers the note gate cares about, while the abundant sustain-with-`bit = 0`
  population would push a shared scalar **up** — onto the note gate of a correctly sounding note.
  Restrike also wants the term *bidirectionally* (the rim copy re-predicts a restrike on the tick
  after every restrike), which a one-sided term only half serves — a known limitation, not a
  bug.
- **No learnable output scale.** The proposal reached for the `TiedOut` / ReZero idiom (`s`
  init 0) to get an exact no-op at init. Dropped, because the tension it solves is not real:
  the residual at `b = −2` is a *constant* `0.127` on every slot, lane and tick — that is a
  bias, and the output rim's own bias absorbs it in a training step or two. What must be absent at
  init is **structure**, and `W = 0` already gives that. Meanwhile `∂v/∂W = σ(−2)·q = 0.119·q ≠
  0`, so the weight moves on training step 1 without any bootstrap. The scale would have cost two things: it
  zeroes `∂L/∂W` at init (`W` frozen until `s` moves), and at init `v` is constant, so `∂L/∂s`
  is one global scalar — "is the note gate on average too high?" — deciding the term's **sign**. A
  negative `s` turns the rectifier into a global additive *boost*, permanently. The sign is
  load-bearing. A bidirectional term outside the rim gates, on the note-gate column, just takes
  that column out of the rim gates. The rim copy's free holds then go with it.
- **Read `q`, not `P_t`.** Cheaper (`d_q → slots` beats `f_io → slots`), and a per-finger
  function of the lane's own previous tick is *identical* across the two populations item 1
  separates ("another lane onsets" 0.148% vs "nobody does" 0.000%) — that information is in the
  state and nowhere else. Its content is redundant besides: "was this finger resting?" is what
  the rim copy already encodes. Consequence: the veto is inert under `bypass`, which
  runs no temporal query.

The placement is the point. A downward term outside the rim gates is the one thing that can
oppose a wide-open `g_rim_copy` (mean 90.2% in HAR-032, exactly 1.000 on HAR-030's stuck tick).
That wide-open rim copy is item 2's failure mode.

**Outcome: accepted on HAR-035.** Numbers in §Measured evidence → HAR-035. In short: same
quality as HAR-034 at ~65% of the training steps, the gain concentrated on **muted** lanes (`false_ons`
−41% vs −7% voiced), note-gate recall *and* specificity both up, and every one of the 17 slots
learned a live weight. The two slots I argued against including (restrike, stack) both improved
their recall, so neither the restrike canary nor the stack's settle-sooner bias fired.

**Two things this left open.**

- **The veto term is still not directly observable.** Everything above is inferred from the
  logits it acts on. A `veto/mean` TensorBoard plane (per family: note gate / restrike / stack) and a
  `veto.npy` in the `--lane-diag` dump are both trivial and would remove the inference. Do this
  before the next run rather than infer it a third time.
- **The one-directional limitation may be biting on ONSETS, not restrike.** On HAR-035's
  lane-diag span, genuine onsets sit 1.2 logits lower than HAR-034's with p05 crossing zero
  (+0.69 → −0.97) and argmax failures 3.2% → 10.3%. That is the signature of a downward-only
  term over-applying — but the two dumps are **not matched by training step** (24.7k vs 38.7k)
  and the TensorBoard numbers at matched training steps say the opposite, so it is a
  hypothesis, not a finding. The
  free test: re-run `--lane-diag` once HAR-035 passes ~38.7k. If onsets recover it is clean; if
  10% persists at matched training steps, a second opposite-signed rectified term on the note-gate column is
  justified — with the caveat that it is the bidirectional design rejected above, whose objection
  (it takes the note-gate column out of the rim gates, losing the rim copy's free holds) is *weakened* by
  the `silent` population having 13.6 logits of margin and not having moved.

### 4. The lane COUNT: the instrument head and the lead-in lock

Distinct from item 1 (which lane plays what) — this is how many lanes play at all. Two
compounding causes:

- the `A` tilt on the group NLL, which biases the learned `P(group = none)` down. The
  weighting change moved this: lanes carrying notes went **16 → 10** (HAR-033 → HAR-034)
  against a reference of 4 sounding in span / 13 ever instrumented. So it is *not* independent
  of the weighting, as the note-gate offset sweep had suggested — an offset cannot change it, but a
  retrained `A` can.
- `clean_decoded_ticks` **locks** the instrument — once a lane is set it can never return to
  `none`, and a `none` lane is hard-muted. So whether a lane sounds *at all* is an irreversible
  single draw made at its lead-in tick, from a state carrying almost no information.

The lead-in is serialized one lane per tick precisely so the 16 choices form an autoregressive
chain the model can *count* along ("12 placed, make the rest none"). `joint/changed/lead_in`
has been flat at ~60% across HAR-032/033/034 — three runs, two weightings, 12k–39k training
steps — so
the chain is not being used. The cheap probes are spent; this now needs its own thinking, and
it plausibly shares a root with item 1 (both are "the model does not commit to a per-lane
role").

**HAR-036 gave this a signal it did not have.** The lead-in is no longer a bespoke
construction — it is the ordinary `Σᵢ cᵢ` serialization applied to a musical step in which every lane
changes exactly once — so the opening is now supervised by the *same* scheduler as the
rest of the song, and `schedule/acc` reads it. More to the point, the acting head makes the
count observable: at the lead-in the target sequence is exactly "lane 0, lane 1, …, lane 15",
the most predictable acting sequence in the corpus, so `moving` over the opening 16 ticks is a
direct metric of whether the model tracks its position in the chain at all. If it cannot
predict *which lane's turn it is* when the answer is a counter, the "does not commit to a
per-lane role" reading is confirmed at its cheapest possible instance. **Split `schedule/acc`
by lead-in vs the rest before spending a run on this.**

**The lock is not a modelling shortcut — it is what the corpus demonstrates** (census below).
The instrument rides *note events*, not program-change events, so a channel is either silent
and `none` for its whole length or sounding and instrumented from musical step 0: `none →
instrument` and `instrument → none` both occur **zero** times in 4902 sounding channels. `instrument → other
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
window per window that clears `frontier_threshold = 0.95`, so a song's tail is only reachable
through a chain of 20 consecutive clears within one epoch.

On a corpus run this means every song contributes only its opening. Worth resolving before
reading any `ALL-NNN` result as evidence about long-range structure — and note it interacts
with item 1: the opening is exactly where lane roles are least established.

**HAR-036 made this strictly worse and it is now the clearest blocker.** Lane serialization
widened the grid ~1.65× over exactly this prefix (census under Done), and `window_ticks` stayed
at 192, so the same window cap now reaches ~40% less *music* than the numbers above describe.
The 500-grid-tick figure is unchanged; the musical span behind it shrank. Two levers, and they
are not equivalent: widening `window_ticks` costs VRAM against the 4.6GB corruption cliff and
is bounded, whereas the cap itself is bounded by nothing but the frontier threshold — which is the thing to
look at first, especially now that `changed_isolated` has degenerated (see Done) and the
product is effectively `changed_stacked` alone.

A sharp instance, from the census below: mid-song instrument changes sit at p50 = 49% of song
length, and only **30 of 87** fall within the first 500 musical steps — an *upper* bound, since
one musical step spans ≥ 1 grid tick. So corpus-wide, across every run to date, the instrument
head has been trained on the lead-in establishment plus at most ~30 change events.

### 6. A note-gate threshold / temperature at generation

Largely **overtaken** by the weighting fix (see Done) — the calibration it was compensating for
is gone, and both decodes are now rendered every checkpoint. Keep only as a fallback for
residual tuning.

If it is ever built, note that free-run needs a **smaller** offset than teacher-forced —
suppression compounds through the feedback loop (`−3.47` put free-run total onsets at 1.18× the
reference while `−5.77` overshot to 0.44×).

### 7. Positions inside a stack (the half of lane stacking that did NOT ship)

Lane serialization shipped in HAR-036 (see Done below). Its second half did not, and is
still worth a slot.

**Give a stack a POSITION.** The clock advances per musical step and is frozen for the whole
musical step (`ClockCursor`), so every tick inside it shares one position and the model has to
infer
where it is in the run from state alone. That was already true of the finger stack; under
`Σ` the runs are ~1.65× longer, so it is more true now. An SSM should manage it, but the
model is small and a positional signal is cheap.

**It is nearly free — `pos_in_musical_step` is already tracked on both paths.** `real_grid_timing`
computes it and so does the free-run loop (reset on settle, incremented otherwise), pinned by
`generation::tests`, and its only consumer today is the runaway cap. So the work is: `align`
pushes `dd` into a parallel `sub_positions` vec (one line), a second period bank in
`ClockConfig`, and the rollout passes the counter it already has. Causality is already handled
(only elapsed `j` is ever available), and it inherits the existing output-aligned exposure
rather than a new one. It belongs in the **clock, not the io** — the clock is explicitly
synthetic positional conditioning that is never supervised, so it does not touch the "io
carries codec-minimal MIDI-derivable content, no analyzer annotations" principle. The run slot
is the whole cost.

**Also still unbuilt, from the same analysis: a per-tick COUNT output head.** An output head predicting how
many lanes onset at `t+1`, logged against the free run's realized count, turns item 1's
accumulation into a per-tick calibration error you can watch. Serialization has since made the
*sampler* incapable of firing two lanes at once, so the question it answers has narrowed — but
"does the model know how dense this passage should be?" is not the same question as "can it
emit two events in one tick", and only the first is now open. Ship it as a metric; the obvious
follow-on (sample `N`, take the top-`N` onset probabilities) is a genuine distributional edit
and stays undecided.

## Done

### Lane stacking: one change, of one lane, per tick (HAR-036, commit `24d8349`)

Item 7's first half, and the direct answer to item 1. The grid now serializes the **lanes**
against each other as well as each lane's own changes: a musical step spans `D = Σᵢ cᵢ` ticks
instead of `maxᵢ cᵢ`, lanes take their turns in ascending index, and a lane holds its waiting
tick until its turn then freezes on its settled tick. The io names the command outright —
`acting (1)` + `change (1 + fingers)` per lane, io 747 → 757 — supervised as a chain,
`P(which lane moves) · P(which slot | that lane)`, the first factor being the 16 `acting`
columns read as ONE 17-way categorical. Generation draws from that joint and **projects** onto
it: unnamed lanes are copied verbatim, and the named lane tick is its previous one with only
the named slot re-decoded. Full design rationale is in the commit message. ADR-0001 and the
module headers describe the resulting system.

**The width census that decided it** (415 songs, `LaneOrder::Random`, production `IoConfig`;
`c` counted per lane per musical step, the lead-in as one change per lane):

| grid width                       | pooled    | first ~500 current-grid ticks |
| -------------------------------- | --------- | ----------------------------- |
| current, `Σₛ maxᵢ cᵢ`            | 1.00×     | 1.00×                         |
| full serialization, `Σₛ Σᵢ cᵢ`   | **1.96×** | **1.65×**                     |
| drums-parallel hybrid            | 1.56×     | 1.40×                         |

Widest single musical step under `Σ`: **35 ticks**, against a theoretical `LANES · (1 + fingers)` =
144. Per-lane share of `Σ cᵢ`: lane 9 alone is **27.3%**, the 15 melodic lanes a near-uniform
4.6–5.2% each (which is `LaneOrder::Random` working — there is no lane-index structure left to
read).

Two predictions from the earlier analysis came out **wrong**, both usefully:

- The prefix ratio is *lower* than the pooled one (1.65× vs 1.96×), not higher. The reasoning
  was that the opening is where lanes co-onset hardest, so restricting to the region a run
  actually reaches should make serialization look worse. It does the opposite — the opening's
  16-tick lead-in is already fully serialized under both schemes, and the entries it front-loads
  are spread over more musical steps than assumed.
- The runaway guard's 16× loosening (`max_stack_ticks` 9 → 144) was called "the sharpest
  argument against full serialization". At a measured widest musical step of 35 it is a
  backstop, not a live constraint. It remains true that under `Σ` **any** lane's spurious stack
  bit stalls the whole global musical step, where under `max` one lane's was bounded by the
  widest of the musical step — that is a
  real change in failure mode, just not a real change in headroom.

The hybrid (drums parallel, the 15 melodic lanes serialized) was rejected: it saves 1.65 → 1.40
and splits the grammar in two, and the whole point is that the sampler cannot express a
simultaneous pair.

**Three things this changed that were not the point, and are easy to trip over:**

- **The changed-tick weight and the frontier's `changed` populations now compare the io's musical
  CONTENT only** (`regression::content_width` = the io minus `stack | acting | change`). The
  scheduler tail moves on *every* lane at *every* tick by construction, so comparing the whole
  io would mark every lane tick changed and flatten both into no-ops — silently, with every chart
  still drawing.
- **`changed_isolated` degenerated into the rare split.** The stack bit is global, so it is set
  on every tick of a multi-change step: a tick is isolated only when its whole musical step,
  across all 16 lanes, is one tick wide. Sparse passages still produce them (the tiny
  integration song has 2 of 10 changed ticks), but the frontier product is now carried in
  practice by `changed_stacked`, and on a window with no isolated ticks it degenerates to that
  factor alone via the vacuous-1.0 rule. **Read the counts on `joint/changed`, not just the
  rates.**
- **Restrike became a one-tick pulse**, cleared by the next tick unless re-named. It had to:
  otherwise `io_t = io_{t−1} + the named change` is not an identity — a bit survives a freeze
  it does not belong to — and generation's fed-back io drifts off-distribution from tick 1.
  `logit_view` reads the same rule (`x ↦ 2·stack·x − 1`), so the rim copy stays exact and
  parameter-free.

**`window_ticks` stayed at 192.** A tick buys ~40% less music now, and widening the window is
the obvious compensation — but VRAM is already near the 4.6GB corruption cliff, and holding it
fixed keeps HAR-036 a single-variable change against HAR-035 on everything but the
representation. The consequence lands on item 5, which is now strictly more binding than when
it was written.

### The note-gate weight stack: `note_gate_pos_weight 8 → 1`, `active_channel_loss_weight 10 → 1`

Shipped in two commits — `7331e47` (both to `2`, run as HAR-033) and `baa3116` (both to `1`, run
as HAR-034). ⚠ **The two knobs moved together, so the split between them is not attributable.**
`changed_tick_loss_weight` stays at `4.0`; it is now the only per-tick concentration left, which
is the intended end state (it weights *change*, which is the thing the rim copy does not
already give away).

**It worked, and it cost nothing at convergence.** Sampled false note-ons per grid tick fell
from ~2.4 to **0.122**, note-gate specificity 98.15% → **99.90%**, and `joint/changed/all` went *up*
(96.98% → 98.14%) while `gate/recall` gave back 0.4pp. Renders: spurious onsets 308 → **14**,
free-run total 4.00× the reference → **1.21×**. Numbers below.

Two things this taught that the plan did not predict:

- **The then-item 7 (within-lane over-density) was wrong.** It claimed the note-gate offset did not touch
  it and items 1–2 would not cure it. They largely did: voiced onsets 289 → 176 against a
  reference 164. What survives is a different failure — pops of one musical step on never-sounded lanes
  that *lengthen* under free-run feedback (new item 2).
- **The weights were a learning accelerant as much as a distortion.** At matched training steps
  (~12k), HAR-034 is *behind* the control on every learning series (recall 95.90 vs 98.72,
  `joint/changed/all` 91.03 vs 94.33, `window_cap` 1.37 vs 2.22); it only passes after ~2× more
  training steps. A corpus run must budget for the slower ramp rather than reading an early plateau as a
  regression.

### Note-gate logit offset sweep (branch `HAR-032-A`, commit `a875d47`)

A diagnostic pass that adds a constant offset to the note-gate logits at decode time, to separate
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

The pair at one checkpoint measures the calibration that the charts cannot give: same model,
same span, same truth, so the whole difference between them is the per-tick distribution's
spread around its own mode. Score them together with `scripts/midi_stat.py --against`.

**Then the timing fix, which was both a correctness bug and the blocker for the real win.**
`musical_step_pos` was a counter advanced by each decode's *predicted* stack bits — so at ~98.4%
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
the decode's own musical step count *is* the truth.

Still open from this thread: `decode_tick_output_heads` does one device sync per (tick, decode)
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
against note-gate logits ~11.6) is what makes it look ignorable — the dynamic term is `code(q)·U`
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
range. The sampled false-positive rates measured so far ran more than an order of magnitude
above the argmax rates. See the header of `train/trainer.rs`.

---

## Measured evidence

### HAR-036 (single song, the scheduler against the content heads)

Motivated `named_cond` and the decode of the named slot without its no-op value (ADR-0004,
ADR-0009). The scheduler and the content heads were independent draws from the logits of one
tick. The content heads answered the marginal, which is "it holds" for 15 lanes of 16.

- Teacher-forced: **88 of 248** change ticks decoded a named slot that moves nothing. **79** of
  them were missed onsets. On each of those 79, the pitch-class head named the right class,
  and only the note gate refused, at a median logit of **−1.22**.
- Free run: the decode discarded **134 of 176** named changes, and it played **~20 onsets**
  against the **~98** of the grid.
- The free run settled the musical step at each miss. It spent **220 musical steps on 256
  ticks**, against **131** for the grid. So the song played ~1.6× too fast and dropped most of
  its events. A miss is now a hold that does not settle.

### HAR-035 (single song, the rectified-veto A/B)

Config diff against HAR-034 is **exactly one field** (`silence_gate` → `silence_veto`);
everything else — weights, ties, `mlp_dim`, `pos_w 1`, `A 1`, `T 4` — is identical, so this is a
clean single-variable comparison. Only the RNG seed differs. HAR-034 ran to 39.3k, HAR-035 was
accepted at 24.7k, so **`tb_read`'s trailing means are NOT comparable**; everything below is
banded to `[23k, 25.4k]` on both runs.

| series | HAR-034 | HAR-035 | Δ |
|---|---:|---:|---:|
| `joint/changed/all` | 95.399 | **97.085** | +1.686 |
| `joint/changed/stacked` | 95.762 | 97.132 | +1.370 |
| `joint/changed/isolated` | 95.509 | 97.233 | +1.724 |
| `note_on/false_ons/all` | 0.1856 | **0.1333** | −28% |
| ↳ `muted` | 0.1154 | **0.0678** | **−41%** |
| ↳ `voiced` | 0.0702 | 0.0655 | −7% |
| `note_on/gate/recall` | 97.777 | 98.564 | +0.787 |
| `note_on/gate/specificity` | 99.849 | 99.891 | +0.042 |
| `curriculum/window_cap/cap` | 1.983 | 2.381 | +20% |
| `loss/total` | 0.0396 | 0.0292 | −26% |
| `bit/restrike/recall` | 99.749 | 99.902 | +0.153 |
| `bit/stack/recall` | 99.492 | 99.705 | +0.213 |
| `joint/changed/lead_in` | 60.93 | 60.48 | −0.45 |
| `rim_gate/mean/copy` | 96.92 | 93.68 | −3.24 |
| `rim_gate/mean/temporal` | 79.68 | 69.99 | −9.69 |

**HAR-035 at 25.4k ≈ HAR-034 at 39.3k across the board** (`joint/changed/all` 97.92 vs 98.14,
`false_ons/all` 0.115 vs 0.122 — already better, curriculum cap 2.59 vs 2.62): same quality at
~65% of the training steps, still climbing.

**Recall AND specificity both rose.** A term that merely biased toward silence trades one for the
other; both moving is discrimination, not thresholding. And the gain is concentrated on **muted**
lanes (−41% vs −7% voiced) — the population the design targeted.

**The learned veto (`bpk_read.py` on `veto_proj`, 24.7k).** Every slot alive: weights moved from
exactly 0 to ±0.33, biases from −2.0 to −1.10…−1.70.

| family | mean bias | `softplus(b)` | mean ‖w‖ (per unit ‖q‖) |
|---|---:|---:|---:|
| note gate (8) | −1.394 | 0.222 | **1.324** |
| restrike (8) | −1.174 | 0.272 | 0.760 |
| stack (1) | −1.454 | 0.210 | 0.746 |

The note gate carries **1.74×** the conditional weight of restrike, and the two families split in
*opposite* directions on bias vs weight — restrike took the largest constant veto and the
smallest conditional one, the note gate the reverse. **A shared scalar per finger could not have
represented that**, which retroactively settles the separate-slots decision.

**`--lane-diag` on HAR-035 (24.7k) vs HAR-034 (38.7k, its final checkpoint).** Not matched by training step —
HAR-034 has 57% more training — so read directional results only where the gap makes them harder,
not easier.

*Cross-lane bleed is UNMOVED* (item 1 untouched, as designed — nothing forced the veto to learn a
cross-lane predicate):

| teacher-forced | HAR-034 | HAR-035 |
|---|---:|---:|
| another lane onsets — argmax | 0.148% | 0.148% |
| another lane onsets — sampled | 0.262% | 0.254% |
| no other onset — argmax | 0.000% | 0.000% |
| leaked notes | 17 | 17 |
| pitch class = one just onset elsewhere | 82% | 88% |

*Note-gate logits by finger state (previous → current)* — the measurement that shows where the veto acts (`wrong` = argmax
error on that population):

| population | n | HAR-034 mean | wrong | HAR-035 mean | wrong |
|---|---:|---:|---:|---:|---:|
| **release** (act→rest) | 154 | −7.41 | 0.649% | **−9.00** | **0.000%** |
| sustain (act→act) | 1196 | +8.51 | 0.167% | +7.86 | 0.836% |
| onset (rest→act) | 156 | +5.01 | 3.205% | +3.81 | 10.256% |
| silent (rest→rest) | 37278 | −12.77 | 0.056% | −13.56 | 0.054% |

On a release the rim copy pushes ON by `β·g_rim_copy ≈ 7.7 × 0.94 ≈ +7.2`, and HAR-035 still reaches
−9.0 — **~16 logits of net downward force against a wide-open rim copy**, with release failures
1/154 → **0/154**. That is the design's central claim, and it survives the training-step gap because
HAR-034 had *more* training and still missed one. **It is conditional, not a bias**: `silent` is
96% of the population and barely moved, so all the movement sits in the four ticks around a
note's life. The onset/sustain regressions are the open question recorded in item 3.

*Lane individuation improved* (with 36% fewer training steps):

| | HAR-034 | HAR-035 |
|---|---:|---:|
| mean \|Δnote-gate logit\| / mean \|note-gate logit\| | 0.116 | 0.133 |
| mean `cos(lane_a, lane_b)` | 0.9673 | 0.9496 |
| `cos` after removing each tick's mean | +0.0062 | **−0.0218** |
| `lane_addr_out` shared energy | 36.0% | **29.7%** |
| `lane_addr_out` pairwise \|cos\| | 0.3147 | 0.2465 |

The mean logit norm of a lane tick also halved (178 → 88) while mean \|note-gate logit\| rose
(11.63 → 12.12) — magnitude concentrating on the decision column.

**Trap this run encodes: single-checkpoint renders are worthless here.** HAR-034's free-run
spurious count swings 8 → 31 → 25 on *adjacent* checkpoints. Band them. Over `[15k, 25.5k]`,
lanes sounding: HAR-034 `12,14,10,13,10,13,12,14` (mean 12.25, no trend) vs HAR-035
`11,11,8,10,7,8,8` (mean 9.0, trending down) against a reference of **4** — while spurious and
voiced onset counts are a wash. The audible win is lanes that should not sound at all, which is
item 4's *symptom* moving without item 4's causes being touched.

### HAR-033 / HAR-034 (single song, the weighting A/B)

Config: HAR-032 = `pos_w 8 / A 10` (control, 18.0k training steps), HAR-033 = `2 / 2` (12.2k),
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

**At matched training steps (~it12k)**, which is where the speed cost shows — the same three runs read the
other way round:

| series @ ~12k | HAR-032 | HAR-033 | HAR-034 |
|---|---|---|---|
| `note_on/gate/specificity` | 97.69% | 99.57% | 99.77% |
| `note_on/gate/recall` | 98.72% | 97.92% | 95.90% |
| `joint/changed/all` | 94.33% | 94.88% | 91.03% |
| `curriculum/window_cap` | 2.22 | 2.02 | 1.37 |

Renders, `scripts/midi_stat.py --against`, 164-onset reference on channels 0/7/9/12:

| render | spurious | voiced | vs ref | 1-musical-step | channels |
|---|---|---|---|---|---|
| HAR-032 TF @ offset 0 | 308 | 289 | — | 79% | — |
| HAR-033 TF @ it11.5k | 93 | 202 | 1.80× | 46% | 16 |
| **HAR-034 TF @ it38.7k** | **14** | **176** | **1.16×** | 19% | 10 |
| HAR-034 TF-argmax | 8 | 170 | 1.09× | 15% | 8 |
| HAR-034 free-run | 15 | 184 | 1.21× | 8% | 9 |
| HAR-034 free-run argmax | 11 | 172 | 1.12× | 9% | 7 |
| (reference) | 0 | 164 | 1.00× | 6% | 4 |

The free-run / teacher-forced pair is the stuck-note comparison (open item 2): free-run carries
*more* onsets at a *lower* one-musical-step share, so the pops are lengthening under feedback
rather than vanishing. HAR-034 free-run channel 7: 28 onsets at median duration 960, against a reference
6 at 576.

Learned scalars, HAR-034 `ar-model.bpk`:

- `rim_copy_scale`: `9.30 9.22 8.99 8.95 8.77 8.01 8.28 7.42 | 11.16 instr | 5.33 stack`, up from
  HAR-032's `7.59 … 6.53 | 8.37 | 5.32` and an init of `6.0`. With the tilt gone the rim copy
  absorbed more of the work, which is the tilt story holding together.
- `sil_proj.bias`: `2.94 … 4.47` ⇒ still pinned open (the removed silence gate; item 3).
- Per-lane rim map coherence (open item 1): see that item's table.

### HAR-032 (single song, the pre-A/B architecture)

TensorBoard, mean of the last 200 windows at ~it15.5k:

| series | value | reading |
|---|---|---|
| `note_on/gate/specificity` | 98.24% | ⇒ ~2.2 sampled false note-ons **per grid tick** |
| `note_on/gate/recall` | 99.35% | omissions are not the problem |
| `joint/unmasked/silent` | 88.6% | ⇒ argmax false-positive rate ≈ 0.095% per finger-tick |
| `joint/changed/lead_in` | ~60% | flat for the whole run |
| `rim_gate/mean` | `copy` 90.2%, `temporal` 64.8% | the rim copy is engaged |
| `curriculum/window_cap` | ~2.5 of 21 | see open item 5 |

**Sampled false positives run ~18× the argmax ones** (1.76% vs 0.095%) — the gap that lets
every frontier metric read healthy while a render is unlistenable.

Learned scalars out of `ar-model.bpk` (`scripts/bpk_read.py`):

- `rim_copy_scale` (8 fingers, instrument, stack): `7.59 7.41 7.32 7.08 6.88 6.82 6.46 6.53 |
  8.37 | 5.32`, up from `rim_copy_scale_init = 6.0`. The rim copy is healthy and strengthening; the
  note-gate floor on rest fingers it alone implies is `σ(−7 × 0.9) ≈ 0.0018` ⇒ only ~0.23 pops/tick, so
  ~90% of the noise is the temporal path actively pushing positive.
- `sil_proj.bias`: `3.56 … 4.12` ⇒ `g_sil ≈ 0.98` (the removed silence gate; item 3).

Renders, 288 song ticks, `scripts/midi_stat.py --against`:

- reference: **158** onsets on channels 0/7/9/12; the other 12 channels quiet in span.
- teacher-forced @ offset `0`: **308 spurious / 289 voiced**, 79% of notes one musical step
  long.
- teacher-forced @ offset `−5.77` (`= −ln 320`): **26 spurious / 276 voiced**, 59% one
  musical step.
  ⇒ **92% of the noise removed for 4.5% of the real notes.** (Reference: 9% one musical
  step.)
- free-run total onsets vs reference: `0` → 4.00×, `−2.08` → 1.97×, `−3.47` → **1.18×**,
  `−5.77` → 0.44×. Free-run needs a smaller offset than teacher-forced.
- channels given an instrument: **13–16 at every offset** (open item 4).

### ALL-028 (whole corpus, commit `2724e8e`) — the collapse

Generations degenerated into every finger firing continuously. The weights at `2724e8e` are
the ones the weighting change later removed (`8 × 10 × 4`), so that tilt explains it without
needing anything from the tie/rim refactor (`93628e7`):

`p* = 320q / (320q + 1−q)`. On one memorised song `q → 0` and the tilt only leaks residual
noise; across 415 songs an honest `q ≈ 1%` gives `p* = 0.76` — **every rest finger decodes
ON**. This is why single-song runs looked fine and the corpus run did not.

### HAR-030 — the pinned frontier (motivated `active_weight_covers_releases`)

At e7528 the frontier population `changed_isolated` sat pinned one lane-tick short for thousands
of training steps on a single release-to-silence tick — a phrase break of one musical step
where the model emitted
the rim copy verbatim (note-gate logit +5.8, rim gate `g_rim_copy` wide open) while releasing the *same* lane and
finger correctly elsewhere.

### Falling-edge census (`runescape-harmony.mid`, first window)

Motivated `note_gate_weight_covers_releases`. Of 181 changed lane-ticks, **86 carry a falling
edge** (31 of the 37 in the frontier's `isolated` population) against **90 onsets** — near-equal
in frequency, an order of magnitude apart in weight before the knob. 8 of those 86 are the
lane going *fully* silent, which is the narrower `active_weight_covers_releases` case.

### Lead-in frontier cap (`runescape-harmony.mid`, window 0)

Motivated `frontier_mask`. **15 of 174 `changed_stacked` and 1 of 38 `changed_isolated`**
ticks are lead-in instrument reveals, capping those rates at 91.4% / 97.4% — a frontier
product of 0.890 against a 0.95 frontier threshold. The cap resets to 1 every epoch, and every
window 0 carries the whole lead-in. So a frontier that read them **deadlocked every song at
window 0**.

### Instrument-change census (whole corpus, `scripts/instrument_changes.py`)

Motivated open items 3/4/5/7. **Counting `ProgramChange` messages answers the wrong
question** — the parse stores no such event. It keeps a running `active_instruments[16]`,
stamps it onto each *note-on* (`note_sequence/mod.rs:1284–1290`), back-fills the first stamp
to musical step 0 and forward-fills every later one to the end of the song (`1355–1376`). The
script reproduces that pipeline; its sounding-channel total lands on the documented **4902**
exactly, which is its regression test.

| | |
|---|---|
| songs | 415 |
| songs with ≥1 mid-song instrument change | 38 (9.2%) |
| sounding channels | 4902 |
| lanes with no sounding channel, of 415 · 16 = 6640 | 1738 (26.2%) |
| sounding channels that change instrument | 42 (0.9%) |
| mid-song change events | 87 |
|   crossing a group boundary | 61 |
|   same group, different member | 26 |
|   drum-channel kit swap | 1 |
| program changes on silent channels | 37 *(invisible to the representation)* |
| change position, fraction of song | p50 0.49, max 0.98 |
| changes within the first 500 musical steps | 30 / 87 |
| changes per changing channel | 1×31, 2×3, 3×5, 4×2, **27×1** |

The 27-event outlier is `runescape-egypt.mid` ch0 — one channel cycling instruments carries
31% of every change event in the corpus. Under `LaneOrder::Random` it lands on any lane.

**Two structural facts, not statistics.** Because the instrument rides note events:

- a channel with no notes is `none` for its whole length; a channel with notes is
  instrumented from musical step 0. So `none → instrument` and `instrument → none` are **unreachable**, not merely rare
  — the io can express them and the corpus demonstrates neither (item 4's reframing; it was
  also item 3's original reason to skip the instrument slots, though the shipped veto skips
  them for the stronger reason that a shift on a softmax is the identity).
- a program change with no note after it never reaches the model at all (37 in the corpus).

Two corpus mechanics worth knowing before running anything over it: the corpus directory
(`--corpus <corpus>`) at time of writing holds **one** file
(`runescape-harmony.mid`) — the 415 live in `<corpus>/bak/`, and the directory needs restoring
before an `ALL-NNN` run. And `runescape-attack 1.mid` is RIFF-wrapped RMID: `midly` reads it, `mido`
refuses, so any Python sweep must strip the wrapper or it silently drops a song (12 channels —
the difference between 4890 and 4902).

### Host costs

The parse of one `.mid` takes about 200 ms. The data path has no encode step, so the trainer
caches nothing on disk.

---

## History — decoder ring for old commits and memory files

This project used to be a two-stage **VQ-VAE + latent-AR** pipeline. The auto-encoder and its
codebook were removed on the `AR-only` branch; everything else it had learned (the prev-tick
rim copy, the changed-tick weighting, the joint frontier metrics, the in-mask metric) ported
onto the AR.

- Commits and memories mentioning `z`, the codebook, the ẑ disk cache or `--stage ae`
  describe the **removed stage**.
- Ones mentioning a 128-key or 122-instrument softmax, or the **instrument set-phase**,
  describe the **io layout this branch replaced**.
- `key_factor_dim` became `finger_factor_dim`: same mechanism (a shared alphabet across
  fingers and lanes), now spanning a finger's whole coordinate block rather than just its
  128 key columns.
- Anything stating an **io width of 747**, a musical step width of `D = maxᵢ cᵢ`, a
  **per-lane** stack bit, or "all 16 lanes are sampled independently within a tick" predates
  HAR-036 (`24d8349`). See the Done entry above: the io is 757, a musical step is `Σᵢ cᵢ` wide,
  the stack bit
  is global on the grid (per-lane only on a ragged expanded lane), and a tick carries at most
  one change of one lane.
- **`expand_lane`'s third argument changed meaning**, silently and compatibly: it was
  `Option<lane_index>` (how many null ticks to prepend) and is now `bool` (lead-in on/off).
  The grid, not the expansion, is what spreads the 16 establishments over 16 ticks.
- A **restrike bit that persists across a freeze** is pre-HAR-036 behavior. Restrike is now a
  one-tick pulse.
- Two later fixes set the life of the restrike pulse to the musical step. The grid kept the
  pulse of a lane while it waited for its turn in a later musical step. Generation cleared it
  as soon as another lane took a turn. Both now end it at the boundary of the musical step.
- A **window stride of `window_ticks`** is the old behavior. The carried state skipped one
  grid tick at each window boundary, and no loss scored the prediction across the boundary:
  about 60 skips in each epoch at `window_ticks = 512` and a window cap of 60. The stride is
  `window_ticks − 1`.
- **`sample_max_steps`** in the `ar-training_config.json` of an old run directory is the field
  `TrainingConfig::sample_max_ticks` (version 0.5.0). The value always counted ticks.
- Old commits and memories use these code names, which ticket 03 of the docs overhaul
  renamed. No persisted config field or record param changed with them.
  - `clean_decoded_latents` is `SmfState::clean_decoded_ticks`.
  - `write_io_row` and `write_io_row_with` are `SingleTickNotes::write_io` and `write_io_with`.
  - `RowOverlay` is `LaneTickOverlay`, and `IoAr::primed_rows` is `IoAr::primed_predictions`.
  - The hold-padded tail of a window is the **tail fill**: `window_*_padded` is
    `window_*_filled`, and `integration/tail_padding.rs` is `integration/tail_fill.rs`.
  - `Env::inference_device` is `Env::plain_device`.
  - A "row" for one lane at one tick is a **lane tick**, and the pre-song row is the
    **pre-song io**.
- Ticket 04 of the docs overhaul renamed these persisted names in version 0.6.0. An old run
  directory does not load. In its JSON and its `.bpk` records:
  - `frontier_gate` in `ar-training_config.json` is `TrainingConfig::frontier_threshold`.
  - `gate_weight_covers_releases` in the `io` object is
    `IoConfig::note_gate_weight_covers_releases`.
  - `gate_from_query` in the model config is `IoArConfig::rim_gate_from_query`.
  - The record param `path_gate_proj` (`.weight`, `.bias`) is `IoAr::rim_gate_proj`.
- Old commits and memories also use these code names of ticket 04:
  - `loss::gate_key` is `loss::note_gate_key`. Its `GateSilence`, `gate_silence`,
    `gate_recall` and `gate_specificity` are `NoteGateSilence` and `note_gate_*`.
  - `ChainInputs::temporal_gate` is `temporal_rim_gate`, `RegressionOutputIo::path_gate_means`
    is `rim_gate_means`, `IoArConfig::gate_slots` is `rim_gate_slots`, and `GATE_OPEN_BIAS` is
    `RIM_GATE_OPEN_BIAS`.
  - `ScheduleHead` and `schedule_head` are `SchedulerHead` and `scheduler_head`. `TickHeads`
    and `decode_tick_heads` are `TickOutputHeads` and `decode_tick_output_heads`.
  - "Gate" alone in old prose is one of three things:
    - the **note gate**, the output head that tells whether a finger sounds (the "on-gate")
    - a **rim gate**, `g_tmp` or `g_rim_copy` (the "path gate")
    - the **frontier threshold** (the "curriculum gate")
  - "Head" alone in old prose is an **output head**.
  - The TensorBoard tags keep their names: `note_on/gate`, `rim_gate/mean`, and the `gate`
    series of `curriculum/frontier`.
- Ticket 05 of the docs overhaul renamed these persisted names in version 0.7.0. An old run
  directory does not load. In its JSON and its `.bpk` records:
  - `transition_loss_weight` in the `io` object is `IoConfig::changed_tick_loss_weight`.
  - `prev_copy` in the model config is `IoArConfig::rim_copy`.
  - `copy_scale_init` in the model config is `IoArConfig::rim_copy_scale_init`.
  - `copy_combiner` in the model config is `IoArConfig::rim_copy_combiner`.
  - The record param `copy_scale` is `IoAr::rim_copy_scale`.
- Old commits and memories also use these code names of ticket 05:
  - `g_copy` and `copy_t` are `g_rim_copy` and `rim_copy_t`.
  - `IoAr::finger_readout` and `IoAr::lane_readout` are `finger_output_map` and
    `lane_output_map`.
  - "Transition", "transition-masked" and "the transition weight" in old prose are a
    **changed tick**, "changed-tick" and "the changed-tick weight". The symbol transitions of
    `utils/finger_bands` and the frame transitions of `utils/frame_analysis` keep the word.
  - "The copy", "the structural copy", "the copy path" and "the hold predictor" in old prose
    are the **rim copy**.
  - "Readout" in old prose is one of two things:
    - the **output rim**, or one of its output maps: the finger readout `E'`, the lane
      readout `lane_out`
    - a **metric**: the in-mask readout, the silence readout

    The readout of a burn-mamba plant keeps its name.
  - The TensorBoard series `rim_gate/mean/copy` keeps its name. It is the rim gate of the rim
    copy.

**The instrument set-phase.** A synthetic training phase used to drill all 122 instrument
classes uniformly, because one streamed song exercises a handful and the rest of the output
columns would rot between visits. Deleted: in AR-only the training distribution *is* the generated
distribution, so a uniform drill is a distributional commitment rather than free robustness.
The `group × member` parameterization is its on-marginal replacement.

**`LaneOrder`'s drum pin.** The pre-AR shuffle pinned lane 9 *afterwards* via
`find(|(i, _)| *i == 9).unwrap().0`, which reads the tuple's stored original channel (always
9) rather than its position in the permuted vec — so the follow-up `swap(9, 9)` was a no-op
and drums moved freely. The current code lifts the lane out before reordering, a structural
pin that cannot express the bug.
