//! The **loss/metric units of the output heads** and their composition, [`regression_loss`].
//!
//! Each output head (note-gate×key note-on, restrike, stack bit, instrument) is one small
//! unit: `(autodiff loss term, output-head struct)`. The struct carries the output head's
//! logged metrics and an **inner-backend copy of its unweighted loss term**; the autodiff term
//! feeds the weighted total. The frontier joint metric across the output heads
//! ([`JointMetrics`]) is its own metric-only unit.
//!
//! Everything here is written against `[batch, sequence, *]` and is per-(batch, tick), so
//! the 16 lanes are scored by **folding the lane axis into the batch axis**
//! ([`super::fold_lanes`]) — one call, no per-lane loop, and no output head needs a change.
//!
//! **The loss.** `bce(ℓ, b) = (1−b)·ℓ − log σ(ℓ)`. Each term is a weighted mean,
//! `wmean[w](v) = Σ w·v / Σ w`, so a weight moves the shares of the elements, not the scale.
//! The inputs `io[0..T-1]` predict the targets `io[1..T]`. On the first window of a song, the
//! start latents also predict `io[0]` (`IoAr::primed_predictions`), so the targets are
//! `io[0..T]`. The clock of input `i` is the position of target `i + 1`. The primed
//! prediction has no clock input, because its position is 0.
//!
//! ```text
//! tick_w     = (changed ? changed_tick_loss_weight : 1) · valid · extra_weight
//! mel / drum = active·tick_w on a melodic lane / on lane 9      # disjoint
//! note gate  = wmean[(active OR falling ? note_gate_pos_w : 1)·tick_w]( bce(ℓ, active) )
//!              # falling = active at the previous tick, rest now (note_gate_weight_covers_releases)
//! pc NLL     = wmean[mel]( −log softmax₁₂(true pitch class) )   # rest fingers excluded
//! octave NLL = wmean[mel]( −log softmax₁₁(true octave | true pitch class) )
//! drum NLL   = wmean[drum]( −log softmax₆₅(true drum key) )
//! restrike   = wmean[(bit ? restrike_pos_w : 1)·active·tick_w]( bce(ℓ, bit) )
//! stack      = wmean[(bit ? stack_pos_w : 1)·tick_w]( bce(ℓ, bit) )     # each tick
//! group NLL  = wmean[tick_w]( −log softmax₁₈(true group) )
//! member NLL = wmean[(group ≠ none)·tick_w]( −log softmax₈(true member | true group) )
//! acting NLL = wmean[lane mean of tick_w]( −log softmax₁₇(true acting lane, or none) )
//! change NLL = wmean[acting·tick_w]( −log softmax₉(true change slot | acting lane) )
//! note       = note gate + pc_w·pc + oct_w·octave + drum_w·drum
//! loss       = note_loss_scale·note + restrike_w·restrike + (group + member_w·member)
//!            + stack_w·stack + (acting_w·acting + change_w·change)
//! ```
//!
//! - `changed` compares only the content of the io (`content_width`). The scheduler
//!   columns move at each tick. The first tick of a window counts as changed.
//! - `valid` is 0 on the tail-fill ticks of a window. `extra_weight` is the
//!   `active_channel_loss_weight` `A` of the trainer, for each lane tick.
//! - `pc NLL + octave NLL` is the joint NLL of the key, by the chain rule. The same holds for
//!   the group and the member. The member term ignores a `none` group, which names no member.
//! - The 17th acting logit is a constant 0: "no lane moves".
//!
//! **A release is half of a note**, at two levels. A finger that lets go is rare work, and the
//! rim copy argues against it. [`IoConfig::note_gate_weight_covers_releases`] counts a falling
//! edge as a positive of the note gate. `TrainingConfig::active_weight_covers_releases` counts
//! the tick where a lane goes fully silent as active. With `T` the changed-tick weight, the
//! weights of a lane tick are then `{sounding hold: A, onset: T·A, silent hold: 1,
//! release: T·A}`.
//!
//! **These weights multiply.** An onset can carry `note_gate_pos_weight · A · T` times the
//! weight of a held rest. So the minimum of the note-gate loss is far above the true
//! probability. It is further above it on a muted lane than on a voiced lane. The decode
//! reads that tilt as it is. `BACKLOG.md` holds the open question of their values.
//!
//! **The frontier metrics** ([`JointMetrics`], metric only). A tick is joint-correct when each
//! finger is correct (note gate and key, by argmax) and the instrument is correct (group and
//! member). A `none` group needs only the group. The populations:
//!
//! - note-bearing and silent ticks, and their **settled** variants. A settled tick has a
//!   next target stack bit of 0. It is a whole musical step, and only such a tick renders.
//! - the **changed** ticks (their content differs from the previous tick), split into
//!   **stacked** (their own or their previous stack bit is 1) and **isolated**.
//!
//! An empty population reads 1.0 with a count of 0, and a caller skips it. The curriculum
//! increases the window cap when `changed_stacked × changed_isolated ≥ frontier_threshold`
//! (ADR-0011). The stack bit is global, so a tick is isolated only when its whole musical
//! step, over the 16 lanes, is one tick wide. Isolated ticks are rare, and the stacked rate
//! usually decides. Read the counts on `joint/changed`, not only the rates.
//!
//! **The in-mask mass** (`note_on/in_mask`) is the mass of the pitch-class softmax on the
//! classes of the settled running collection of the lane
//! (`utils::frame_analysis::settled_musical_step_masks`). It shows whether the model finds the
//! scale by itself. The mask and the output head share the 12 pitch classes, so the metric is
//! an exact dot product. It reads the melodic lanes only. The masks feed only this metric
//! (ADR-0008).
//!
//! **The plain/autodiff split is local to each unit** (see the Code rules of `CLAUDE.md`):
//! a unit's parameters say which side they are on — `logits` are autodiff in
//! training and feed only the loss term (the `targets` beside them are plain constants), the
//! `*_m` twins are plain copies, taken down once, and feed only metrics — and the unit's
//! single `inner()` is the logged copy of its own loss term. `joint_metrics` takes only
//! `*_m` inputs and so cannot touch autodiff by construction.
//!
//! **Adding an output head** (velocity, pitch-bend, CC — see the `song::io` TODOs) is
//! mechanical. Extend [`IoConfig::split`], and write one
//! `fn *_head(...) -> (Tensor<1>, NewHead)` that follows the parameter convention above. Then
//! add the term to the total and the struct to [`RegressionOutputIo`].

use crate::loss;
use crate::song::io::IoConfig;
use crate::utils::sanity::sanity as san;
use burn::prelude::*;

/// Note-gate×key note-on head output: logged loss + the soft metrics.
pub struct NoteOnHead {
    /// Inner-backend copy of the unweighted note-gate BCE + masked key NLL term.
    pub loss: Tensor<1>,
    /// `on*`: the which-note heads' confidence on the true key, averaged over the *active*
    /// fingers — the chained `P(pc) · P(octave | pc)` on melodic lanes and the flat
    /// `P(drum key)` on the drum lane, undiluted by the note-gate / rest slots. See
    /// [`loss::note_gate_key::key_acc_active`].
    pub active_acc: Tensor<1>,
    /// The same accuracy split per chain factor: `(pitch class, octave, drum key)`, each with
    /// its own population count (`0` ⇒ skip logging). A high pitch class against a low octave
    /// is "right note, wrong register" — see [`loss::note_gate_key::key_factor_acc`].
    pub factor_acc: [(Tensor<1>, Tensor<1>); 3],
    /// Number of active fingers the accuracy above was averaged over. `0` means the metric
    /// is undefined for this batch (all-rest) — callers skip logging it rather than read it
    /// as 0%.
    pub active_count: Tensor<1>,
    /// `sil*`: the **note-gate specificity** — `E[1 − σ(note gate)]` over the *rest* fingers
    /// (note gate correctly off on silence). See [`loss::note_gate_key::note_gate_specificity`].
    pub rest_acc: Tensor<1>,
    /// Number of rest fingers averaged over (`0` ⇒ skip logging).
    pub rest_count: Tensor<1>,
    /// The note gate's silence metric on the rows that **sound somewhere in this window**, and
    /// on the rows that are **silent throughout** — the split
    /// [`rest_acc`](Self::rest_acc) averages away.
    ///
    /// A muted lane's rest fingers carry `1/10`–`1/40` of a sounding lane's loss weight
    /// (`active_channel_loss_weight` × `changed_tick_loss_weight`) while a sounding finger's
    /// note gate additionally carries `note_gate_pos_weight`, so the two populations are trained
    /// on opposite ends of a ~320× tilt and cannot be read as one number. See
    /// [`loss::note_gate_key::NoteGateSilence`] for why the raw mass is kept rather than a
    /// percentage.
    pub silence_voiced: loss::note_gate_key::NoteGateSilence,
    pub silence_muted: loss::note_gate_key::NoteGateSilence,
    /// **Note-gate recall**: `E[σ(note gate)]` over the *active* fingers (did the note gate
    /// fire for the fingers that should sound). The omission-detection signal — low recall is
    /// missed notes, the part that drags the joint `act` half while the key head reads high.
    pub note_gate_recall: Tensor<1>,
    pub note_gate_recall_count: Tensor<1>,
    /// **In-mask probability mass** (metric ONLY — the reference masks touch neither io nor
    /// the loss, per the V3 io principle): over active fingers on ticks that carry a
    /// settled-collection mask, the key softmax's total mass on keys whose pitch class is in
    /// the mask. Measures whether the model DISCOVERED the running scale by itself. A random
    /// 128-key spread reads the mask's coverage (~9/12 ≈ 75% at K=9). `in_mask_count == 0`
    /// (no masks provided, or an all-rest window) ⇒ skip logging.
    pub in_mask_mass: Tensor<1>,
    pub in_mask_count: Tensor<1>,
}

/// Frontier **joint** correctness across the output heads (note-on fingers AND the chained
/// instrument, per tick),
/// split into its note-bearing/silent populations, their settled-tick variants, and the
/// changed-tick populations. Metric-only and entirely on the inner backend.
pub struct JointMetrics {
    /// Per-tick **joint** correctness over the **note-bearing** ticks (≥1 active finger):
    /// fraction where every note-on finger AND the instrument are argmax-correct
    /// (≈ `p^fingers`). Vacuously `1.0` on an all-silent batch.
    pub active_acc: Tensor<1>,
    pub active_count: Tensor<1>,
    /// Per-tick **joint** correctness over the **silent** ticks (all fingers at rest).
    /// Catches bad silence — the F-way accumulation (90% per-finger ⇒ ~45% clean rest ticks)
    /// that a product of per-finger means hides. Vacuously `1.0` on a fully-active batch.
    pub silent_acc: Tensor<1>,
    pub silent_count: Tensor<1>,
    /// Per-tick joint correctness over **settled** note-bearing ticks (the last tick of each
    /// clock run = one musical step, the only tick that renders) — the per-musical-step
    /// rate, comparable across representations.
    pub active_settled_acc: Tensor<1>,
    pub active_settled_count: Tensor<1>,
    /// The analog for silence.
    pub silent_settled_acc: Tensor<1>,
    pub silent_settled_count: Tensor<1>,
    /// Per-tick joint correctness over **changed** ticks (the target differs from the
    /// previous tick; window tick 0 counts as changed). **This is the honest rate**: under
    /// the rim copy every hold is right for free, so the populations above are
    /// hold-inflated. The curriculum reads the two splits below, never those.
    pub changed_acc: Tensor<1>,
    pub changed_count: Tensor<1>,
    /// The changed population's **stack-conditioned split**: changed ticks inside a
    /// multi-tick stack (own OR previous tick's target stack bit set). The dense-rapid-change
    /// hard case — long runs of ticks each needing a distinct genuine command.
    pub changed_stacked_acc: Tensor<1>,
    pub changed_stacked_count: Tensor<1>,
    /// The complement: changed ticks that are whole musical steps on their own.
    pub changed_isolated_acc: Tensor<1>,
    pub changed_isolated_count: Tensor<1>,
    /// The changed ticks the caller **withheld** from the three populations above via
    /// `frontier_mask` — in practice the opening lead-in (see [`IoConfig::opening_lead_in`]).
    /// Reported so nothing is hidden. It is the one place the frontier deliberately stops
    /// looking. It reads how much of the opening arrangement the model has pinned down.
    /// Expect it LOW under [`LaneOrder::Random`](crate::song::corpus::LaneOrder::Random) —
    /// that is the point. See [`regression_loss`]'s `frontier_mask_m`.
    pub lead_in_acc: Tensor<1>,
    pub lead_in_count: Tensor<1>,
}

/// Output of a per-something sigmoid-bit output head — shared by the **restrike** and
/// **stack** output heads, whose loss (pos-weighted masked BCE, [`loss::restrike`]) and
/// metrics have identical shapes. What the bit *means* per output head is documented on
/// [`RegressionOutputIo::restrike`] / [`RegressionOutputIo::stack`].
pub struct BitHead {
    /// Inner-backend copy of the unweighted pos-weighted masked BCE term.
    pub loss: Tensor<1>,
    /// **Recall**: mean predicted prob over supervised positions whose target bit is 1 — the
    /// honest guard against the all-zero collapse. `recall_count == 0` ⇒ skip logging.
    pub recall: Tensor<1>,
    pub recall_count: Tensor<1>,
    /// **Specificity**: mean predicted `1 − prob` over supervised positions whose target bit
    /// is 0.
    pub specificity: Tensor<1>,
    pub specificity_count: Tensor<1>,
}

/// Chained instrument head output (`P(group) · P(member | group)`).
pub struct InstrumentHead {
    /// Inner-backend copy of the group NLL + masked member NLL term.
    pub loss: Tensor<1>,
    /// **Joint** argmax accuracy: the group is right AND, where the target names one, so is
    /// the member. A `none` target needs only the group, since no member is emitted there.
    pub acc: Tensor<1>,
    /// Group-only argmax accuracy (all ticks) — the first link of the chain.
    pub group_acc: Tensor<1>,
    /// Member argmax accuracy over the ticks that HAVE a member (target group ≠ none).
    /// `member_count == 0` ⇒ skip logging.
    pub member_acc: Tensor<1>,
    pub member_count: Tensor<1>,
}

/// Regression output, one nested struct per output head. Every field except [`Self::loss`] is
/// gradient-free and on the inner backend.
pub struct RegressionOutputIo {
    /// The total loss (autodiff in training — the one tensor that feeds `.backward()`).
    pub loss: Tensor<1>,
    /// Note-gate×key note-on head. See [`loss::note_gate_key`].
    pub note_on: NoteOnHead,
    /// Frontier joint metric across the output heads (note-on × instrument, settled via the
    /// stack bit).
    pub joint: JointMetrics,
    /// Per-finger restrike bit ("the note in this finger is re-articulated now"), supervised
    /// on ACTIVE fingers only. `recall` = of true re-strikes, the fraction predicted;
    /// `specificity` = sustains/onsets correctly left un-restruck.
    pub restrike: BitHead,
    /// Per-tick stack bit (1 = more stack ticks follow), supervised on every tick.
    /// `recall` = mean predicted σ over true stack ticks (the collapse guard).
    pub stack: BitHead,
    /// Instrument one-hot output head.
    pub instrument: InstrumentHead,
    /// The serialized grammar's **scheduler**: which lane moves at this tick, and which of
    /// its slots. See [`SchedulerHead`].
    pub schedule: SchedulerHead,
    /// Diagnostic rim-gate means `[2]` = `[mean g_tmp, mean g_rim_copy]`. Set by the forward
    /// wrapper; `None` when the rim copy is off. Tracks how much the output rim uses the rim copy.
    pub rim_gate_means: Option<Tensor<1>>,
}

/// The scheduler's output: the acting-lane categorical and the chained change slot.
///
/// The **acting** rate is reported twice on purpose. Most musical steps change nothing
/// anywhere, so `acting_acc` over every tick is dominated by the `none` class and reads high
/// for free — `acting_acc_moving`, restricted to the ticks where some lane really does move,
/// is the honest one, and it is the number to watch: it is what decides who is allowed to
/// change at generation, so a miss there is not a wrong column, it is the tick handed to the
/// wrong lane.
pub struct SchedulerHead {
    /// Inner-backend copy of the unweighted `acting + change` term.
    pub loss: Tensor<1>,
    /// Argmax accuracy of the `LANES + 1`-way acting categorical over **every** tick.
    pub acting_acc: Tensor<1>,
    /// The same, restricted to ticks where some lane moves (`none` excluded).
    pub acting_acc_moving: Tensor<1>,
    /// How many ticks that population held (`0` ⇒ skip logging).
    pub acting_moving_count: Tensor<1>,
    /// Argmax accuracy of the change slot over the acting lane-ticks.
    pub change_acc: Tensor<1>,
    pub change_count: Tensor<1>,
}

/// Note-gate×key note-on head.
///
/// Notes are modelled as a small set of polyphonic "fingers". Each finger's 129 logits are
/// read as a **note-gate×key split**: a sigmoid note gate ("this finger is on") + a 128-way key
/// softmax ("which key", supervised only on active fingers). Finger *i* is supervised
/// against target finger *i* (the moving-hand layout keeps that pairing stable across
/// ticks).
#[allow(clippy::too_many_arguments)]
fn note_on_head(
    logits: Tensor<3>,
    targets: Tensor<3>,
    logits_m: Tensor<3>,
    targets_m: Tensor<3>,
    tick_weight: Option<Tensor<3>>,
    // Settled-collection pc masks `[b, seq, 12]` (inner backend, metric-only) for the
    // in-mask-mass metric; `None` ⇒ the metric is skipped (count 0).
    collection_m: Option<Tensor<3>>,
    valid_m: Option<Tensor<2>>,
    // Drum-lane flag per batch row, twice: the loss term's constant and the metrics' copy.
    drum_mask: Option<Tensor<2>>,
    drum_mask_m: Option<Tensor<2>>,
    config: &IoConfig,
) -> (Tensor<1>, NoteOnHead) {
    let [batch_size, sequence_len, _] = logits_m.dims();
    let layout = key_layout(config);
    let (active_acc, active_count) = loss::note_gate_key::key_acc_active(
        logits_m.clone(),
        targets_m.clone(),
        layout,
        drum_mask_m.clone(),
    );
    let factor_acc = loss::note_gate_key::key_factor_acc(
        logits_m.clone(),
        targets_m.clone(),
        layout,
        drum_mask_m.clone(),
    );
    let (rest_acc, rest_count) = loss::note_gate_key::note_gate_specificity(
        logits_m.clone(),
        targets_m.clone(),
        config.note_on_fingers,
    );
    let (in_mask_mass, in_mask_count) = in_mask_mass_metric(
        logits_m.clone(),
        targets_m.clone(),
        collection_m,
        valid_m.clone(),
        drum_mask_m,
        config,
    );
    // Silence, split by lane kind. The mask is derived from the targets themselves rather
    // than plumbed in: "silent for this whole window" is exactly what the note-on target
    // already says, and deriving it here keeps the split from drifting off the population
    // the specificity above is measured on.
    let voiced_rows = loss::note_gate_key::voiced_row_mask(
        targets_m.clone(),
        config.note_on_fingers,
        valid_m.clone(),
    );
    let muted_rows = voiced_rows.clone().neg() + 1.;
    let silence_voiced = loss::note_gate_key::note_gate_silence(
        logits_m.clone(),
        targets_m.clone(),
        config.note_on_fingers,
        voiced_rows,
        valid_m.clone(),
    );
    let silence_muted = loss::note_gate_key::note_gate_silence(
        logits_m.clone(),
        targets_m.clone(),
        config.note_on_fingers,
        muted_rows,
        valid_m,
    );
    let (note_gate_recall, note_gate_recall_count) =
        loss::note_gate_key::note_gate_recall(logits_m, targets_m, config.note_on_fingers);
    let term = loss::note_gate_key::loss(
        logits,
        targets,
        layout,
        config.note_gate_pos_weight,
        config.note_gate_weight_covers_releases,
        config.note_pc_loss_weight,
        config.note_octave_loss_weight,
        config.note_drum_key_loss_weight,
        tick_weight.map(|w| w.reshape([batch_size, sequence_len])),
        drum_mask,
    );
    let output_head = NoteOnHead {
        loss: term.clone().inner(),
        active_acc,
        factor_acc,
        active_count,
        rest_acc,
        rest_count,
        silence_voiced,
        silence_muted,
        note_gate_recall,
        note_gate_recall_count,
        in_mask_mass,
        in_mask_count,
    };
    (term, output_head)
}

/// The per-finger block layout the note output heads slice by, read off the io config.
fn key_layout(config: &IoConfig) -> loss::note_gate_key::KeyLayout {
    loss::note_gate_key::KeyLayout {
        fingers: config.note_on_fingers,
        pc_bins: config.key_pc_bins,
        octave_bins: config.key_octave_bins,
        drum_bins: config.drum_key_bins,
    }
}

/// **In-mask probability mass** (metric-only, inner backend — see [`NoteOnHead::in_mask_mass`]):
/// per ACTIVE finger of a MELODIC lane, the pitch-class softmax's total mass on the classes
/// set in the tick's settled-collection mask. Weighted mean over those fingers ×
/// mask-carrying ticks (an all-zero mask = "no reference here", excluded) × the validity
/// mask; empty population ⇒ vacuous `(1.0, 0)`.
///
/// The factored layout makes this **exact**: the mask's axis and the output head's axis are the
/// same 12 pitch classes, so the metric is a dot product rather than the old sum over the
/// 128 keys sharing an in-mask class. The drum lane is excluded — it has no pitch classes.
pub(super) fn in_mask_mass_metric(
    logits_m: Tensor<3>,
    targets_m: Tensor<3>,
    collection_m: Option<Tensor<3>>,
    valid_m: Option<Tensor<2>>,
    drum_mask_m: Option<Tensor<2>>,
    config: &IoConfig,
) -> (Tensor<1>, Tensor<1>) {
    let device = logits_m.device();
    let Some(mask_btp) = collection_m else {
        return (Tensor::ones([1], &device), Tensor::zeros([1], &device));
    };
    let [batch_size, sequence_len, _] = logits_m.dims();
    let fingers = config.note_on_fingers;
    let width = config.note_on_finger_width();
    let pc_bins = config.key_pc_bins;
    assert_eq!([batch_size, sequence_len, pc_bins], mask_btp.dims());
    // pitch-class softmax per finger (the sub-segment right after the note-gate column).
    let logits_btfp = logits_m
        .narrow(2, 0, fingers * width)
        .reshape([batch_size, sequence_len, fingers, width])
        .narrow(3, 1, pc_bins);
    let probs_btfp = burn::tensor::activation::softmax(logits_btfp, 3);
    let mass_btf = (probs_btfp
        * mask_btp
            .clone()
            .reshape([batch_size, sequence_len, 1, pc_bins]))
    .sum_dim(3)
    .reshape([batch_size, sequence_len, fingers]);
    // weights: active fingers, on ticks that actually carry a mask, minus the tail fill.
    let rest_btf = targets_m
        .narrow(2, 0, fingers * width)
        .reshape([batch_size, sequence_len, fingers, width])
        .narrow(3, 0, 1)
        .reshape([batch_size, sequence_len, fingers]);
    let mut active_btf = rest_btf.neg() + 1.;
    if let Some(d) = &drum_mask_m {
        active_btf = active_btf * (d.clone().reshape([batch_size, 1, 1]).neg() + 1.);
    }
    // all-zero mask = no settled collection at this tick (empty lanes / defensive) —
    // excluded. All tensors here are already inner, so comparison → .float() is safe.
    let present_bt1 =
        mask_btp
            .sum_dim(2)
            .greater_elem(0.5)
            .float()
            .reshape([batch_size, sequence_len, 1]);
    let mut weight_btf = active_btf * present_bt1;
    if let Some(vm) = valid_m {
        weight_btf = weight_btf * vm.reshape([batch_size, sequence_len, 1]);
    }
    let count = weight_btf.clone().sum();
    let has = count.clone().greater_elem(0.5).float();
    let mean = has.clone() * ((mass_btf * weight_btf).sum() / count.clone().clamp_min(1.))
        + (has.neg() + 1.);
    (mean, count)
}

/// Per-tick "changed from the previous tick in the window" mask `[b, seq]`: `1.0` where the
/// tick's io content differs from the previous tick in ANY output head (onset / release /
/// restrike / stack sub-change / instrument change), `0.0` on holds. Window tick 0 counts as
/// changed (no previous tick to compare — also where the detached SSM state is coldest).
/// Shared by the changed-tick loss weight (on the loss device) and the changed-tick joint
/// populations (on the inner backend) so the two definitions can never drift.
/// The io's **content** prefix — everything before the scheduler tail, i.e. `note_on |
/// restrike | group | member`.
///
/// This is what "did this tick change?" has to be asked of. The tail's three columns move on
/// *every* lane at *every* tick by construction: the acting one-hot follows whichever lane
/// is taking its turn, its `change` slot moves with it, and the global stack bit counts down
/// the musical step. Comparing the whole io would therefore mark every lane tick as changed.
/// That would quietly flatten both the changed-tick loss weight and the frontier's `changed`
/// populations into no-ops. The musical content — onset, release, relocation, restrike,
/// instrument change — is the thing those two are about, and it lives entirely in this prefix.
pub(super) fn content_width(config: &IoConfig) -> usize {
    config.io_dim() - config.stack_width() - config.acting_width() - config.change_bins()
}

/// Per-tick "the target differs from the previous tick" mask, `[b, seq]`. Pass the
/// [`content_width`] prefix, not the whole io.
pub(super) fn changed_tick_mask(t: Tensor<3>) -> Tensor<2> {
    let [batch_size, sequence_len, _] = t.dims();
    if sequence_len > 1 {
        let cur = t.clone().narrow(1, 1, sequence_len - 1);
        let prev = t.narrow(1, 0, sequence_len - 1);
        let diff = (cur - prev)
            .abs()
            .sum_dim(2)
            .reshape([batch_size, sequence_len - 1])
            .greater_elem(0.5)
            .float();
        let first = Tensor::<2>::ones([batch_size, 1], &diff.device());
        Tensor::cat(vec![first, diff], 1)
    } else {
        Tensor::<2>::ones([batch_size, 1], &t.device())
    }
}

/// Per-tick JOINT correctness, split into its populations (see [`JointMetrics`]).
///
/// A single all-ticks mean is dominated by whichever population is larger: silence is
/// abundant, so a model that nails silence but MISSES every (rare) note reads ~98% even
/// though `on*` ≈ 0. An empty population is vacuously 1.0 (nothing to get wrong), so on a
/// pure-silence window only `silent` counts, and the window never stalls on `active`.
///
/// `frontier_m` `[b, seq]` (`1.0` = counts) withholds ticks from the three **changed**
/// populations — the curriculum's decision variable — reporting them as `lead_in` instead.
/// See [`regression_loss`]'s `frontier_mask_m` for why the frontier must not read the opening
/// lead-in.
#[allow(clippy::too_many_arguments)]
pub(super) fn joint_metrics(
    notes_on_m: Tensor<3>,
    tgt_on_m: Tensor<3>,
    instr_ok: Tensor<2>,
    tgt_stack_m: Tensor<3>,
    // Per-tick changed mask `[b, seq]` ([`changed_tick_mask`] of the full inner io).
    changed_m: Tensor<2>,
    valid_m: Option<Tensor<2>>,
    frontier_m: Option<Tensor<2>>,
    drum_mask_m: Option<Tensor<2>>,
    layout: loss::note_gate_key::KeyLayout,
) -> JointMetrics {
    let [batch_size, sequence_len, _] = tgt_stack_m.dims();
    let fingers = layout.fingers;
    let stack = tgt_stack_m.reshape([batch_size, sequence_len]); // target stack bit
    let fingers_ok = loss::note_gate_key::all_correct_per_tick(
        notes_on_m,
        tgt_on_m.clone(),
        layout,
        drum_mask_m,
    );
    let active = loss::fingers::active_tick_mask(tgt_on_m, fingers); // 1.0 on note-bearing ticks
    let silent = active.clone().neg() + 1.; // 1.0 on all-rest ticks
    // Drop the tail fill from BOTH frontier populations (the loss is already
    // masked via `tick_weight`), so the rates stay honest on a final partial window.
    let (active, silent) = match &valid_m {
        Some(vm) => (active * vm.clone(), silent * vm.clone()),
        None => (active, silent),
    };
    // SETTLED-tick mask: the last tick of each clock run (= one musical step, the only tick
    // that renders). A tick is settled iff the NEXT tick does not freeze the clock (its stack
    // bit is 0), or it is the last tick.
    let settled = {
        let next_stack = if sequence_len > 1 {
            let shifted = stack.clone().narrow(1, 1, sequence_len - 1); // ticks 1..seq
            let pad = Tensor::<2>::zeros([batch_size, 1], &stack.device()); // last → settled
            Tensor::cat(vec![shifted, pad], 1)
        } else {
            Tensor::<2>::zeros([batch_size, sequence_len], &stack.device())
        };
        next_stack.neg() + 1.
    };
    let active_settled = active.clone() * settled.clone();
    let silent_settled = silent.clone() * settled;
    // CHANGED-tick populations: `changed` restricts the joint rate to ticks whose target
    // differs from the previous tick, where a correct answer is genuine work regardless of how
    // much the model leans on the rim copy (holds are free under the rim copy). A changed tick
    // is `stacked` iff it sits inside a multi-tick stack — own stack bit 1 (mid-stack) OR the
    // previous tick's bit 1 (the settled tick of a stack); window tick 0's previous bit is
    // unknown ⇒ treated 0. `isolated` is the complement.
    let changed_all = match &valid_m {
        Some(vm) => changed_m * vm.clone(),
        None => changed_m,
    };
    // Ticks the caller withholds from the frontier (the opening lead-in). Still scored, just on
    // their own series, so the frontier never reads irreducible entropy.
    let (changed, lead_in) = match &frontier_m {
        Some(fm) => (
            changed_all.clone() * fm.clone(),
            changed_all * (fm.clone().neg() + 1.),
        ),
        None => {
            let device = changed_all.device();
            let none = Tensor::<2>::zeros([batch_size, sequence_len], &device);
            (changed_all, none)
        }
    };
    let stacked = {
        let prev_stack = if sequence_len > 1 {
            let shifted = stack.clone().narrow(1, 0, sequence_len - 1); // ticks 0..seq-1
            let pad = Tensor::<2>::zeros([batch_size, 1], &stack.device()); // tick 0 → not stacked
            Tensor::cat(vec![pad, shifted], 1)
        } else {
            Tensor::<2>::zeros([batch_size, sequence_len], &stack.device())
        };
        (stack + prev_stack).clamp_max(1.)
    };
    let changed_stacked = changed.clone() * stacked.clone();
    let changed_isolated = changed.clone() * (stacked.neg() + 1.);
    let full_ok = fingers_ok * instr_ok; // [b, seq], 1.0 where the whole tick is exact
    // masked mean over each population; empty population → vacuous 1.0 (the `clamp_min(1)`
    // only guards the dead `has == 0` branch's divide). The count is returned too so callers
    // can print "--"/skip the vacuous 1.0 instead of polluting the trend with spurious 100%s.
    let masked_mean = |full: Tensor<2>, mask: Tensor<2>| {
        let count = mask.clone().sum(); // [1]
        let has = count.clone().greater_elem(0.5).float();
        let mean =
            has.clone() * ((full * mask).sum() / count.clone().clamp_min(1.)) + (has.neg() + 1.);
        (mean, count)
    };
    let (active_acc, active_count) = masked_mean(full_ok.clone(), active);
    let (silent_acc, silent_count) = masked_mean(full_ok.clone(), silent);
    let (active_settled_acc, active_settled_count) = masked_mean(full_ok.clone(), active_settled);
    let (silent_settled_acc, silent_settled_count) = masked_mean(full_ok.clone(), silent_settled);
    let (changed_acc, changed_count) = masked_mean(full_ok.clone(), changed);
    let (changed_stacked_acc, changed_stacked_count) =
        masked_mean(full_ok.clone(), changed_stacked);
    let (changed_isolated_acc, changed_isolated_count) =
        masked_mean(full_ok.clone(), changed_isolated);
    let (lead_in_acc, lead_in_count) = masked_mean(full_ok, lead_in);
    JointMetrics {
        active_acc,
        active_count,
        silent_acc,
        silent_count,
        active_settled_acc,
        active_settled_count,
        silent_settled_acc,
        silent_settled_count,
        changed_acc,
        changed_count,
        changed_stacked_acc,
        changed_stacked_count,
        changed_isolated_acc,
        changed_isolated_count,
        lead_in_acc,
        lead_in_count,
    }
}

/// Restrike head: one sigmoid bit per note-on finger ("the note in this finger is
/// re-articulated now"). Supervised by a masked, positive-weighted BCE over the ACTIVE
/// fingers only — the restrike bit is meaningless on rest fingers. The active mask is the
/// one-hot note-on target's non-rest mass per finger; `restrike_pos_weight` fights the
/// all-zero collapse, and the masked positive recall is the honest guard.
#[allow(clippy::too_many_arguments)]
fn restrike_head(
    logits: Tensor<3>,
    targets: Tensor<3>,
    targets_notes_on: Tensor<3>,
    logits_m: Tensor<3>,
    targets_m: Tensor<3>,
    tgt_on_m: Tensor<3>,
    tick_weight: Option<Tensor<3>>,
    config: &IoConfig,
) -> (Tensor<1>, BitHead) {
    let [batch_size, sequence_len, _] = logits_m.dims();
    // Active mask for the restrike LOSS (autodiff device, from the loss targets). The
    // per-tick weight folds into the mask (the loss is a weighted mean over `mask`, so the
    // normalization keeps the scale).
    let active_mask = {
        let f = config.note_on_fingers;
        let width = config.note_on_finger_width();
        let rest = targets_notes_on
            .reshape([batch_size, sequence_len, f, width])
            .narrow(3, 0, 1)
            .reshape([batch_size, sequence_len, f]); // 1.0 where finger is rest
        let active = rest.neg() + 1.;
        match &tick_weight {
            Some(w) => active * w.clone().expand([batch_size, sequence_len, f]),
            None => active,
        }
    };
    let term = loss::restrike::bce_loss_masked_pos_weighted(
        logits,
        targets,
        active_mask,
        config.restrike_pos_weight,
    );
    // Recall/specificity METRIC — all plain: the plain logit + target copies, and a plain
    // active mask rebuilt from the plain note-on target.
    let (recall, recall_count, specificity, specificity_count) = {
        let active_mask_m = {
            let f = config.note_on_fingers;
            let width = config.note_on_finger_width();
            let rest = tgt_on_m
                .reshape([batch_size, sequence_len, f, width])
                .narrow(3, 0, 1)
                .reshape([batch_size, sequence_len, f]);
            rest.neg() + 1.
        };
        loss::restrike::recall_specificity(logits_m, targets_m, active_mask_m)
    };
    let output_head = BitHead {
        loss: term.clone().inner(),
        recall,
        recall_count,
        specificity,
        specificity_count,
    };
    (term, output_head)
}

/// Stack-bit head: one sigmoid bit per tick (1 = more stack ticks follow). Positives are
/// rare (only ticks `2..c` of each `c ≥ 2` musical step), so a pos-weighted BCE fights the
/// all-zero collapse — reuse the restrike helpers with an all-ones mask (the bit is
/// meaningful on every tick, unlike restrike's active-only mask).
fn stack_head(
    logits: Tensor<3>,
    targets: Tensor<3>,
    logits_m: Tensor<3>,
    targets_m: Tensor<3>,
    tick_weight: Option<Tensor<3>>,
    config: &IoConfig,
) -> (Tensor<1>, BitHead) {
    let [bsz, slen, stack_w] = logits.dims();
    let mask = match &tick_weight {
        Some(w) => w.clone().expand([bsz, slen, stack_w]),
        None => Tensor::<3>::ones([bsz, slen, stack_w], &logits.device()),
    };
    let term = loss::restrike::bce_loss_masked_pos_weighted(
        logits,
        targets,
        mask,
        config.stack_pos_weight,
    );
    let (recall, recall_count, specificity, specificity_count) = {
        let ones_m = Tensor::<3>::ones([bsz, slen, stack_w], &logits_m.device());
        loss::restrike::recall_specificity(logits_m, targets_m, ones_m)
    };
    let output_head = BitHead {
        loss: term.clone().inner(),
        recall,
        recall_count,
        specificity,
        specificity_count,
    };
    (term, output_head)
}

/// Per-tick instrument correctness under the chained argmax decode, `[b, seq]`, plus the
/// "this tick names a member at all" mask (target group ≠ no-instrument).
///
/// A `none` target is correct on the group alone — there is no member to emit under it, and
/// the io leaves that segment zero. Shared by [`instrument_head`] and [`joint_metrics`]
/// so the logged instrument accuracy and the frontier can never disagree.
fn instrument_correct_per_tick(
    groups_m: Tensor<3>,
    tgt_group_m: Tensor<3>,
    members_m: Tensor<3>,
    tgt_member_m: Tensor<3>,
) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
    let [batch_size, sequence_len, _] = tgt_group_m.dims();
    let group_ok = loss::categorical::correct_per_tick(groups_m, tgt_group_m.clone());
    let member_ok = loss::categorical::correct_per_tick(members_m, tgt_member_m);
    // group class 0 is no-instrument, so `1 − mass(class 0)` flags a real group.
    let has_member = (tgt_group_m.narrow(2, 0, 1).neg() + 1.).reshape([batch_size, sequence_len]);
    let ok = group_ok.clone()
        * (member_ok.clone() * has_member.clone() + (has_member.clone().neg() + 1.));
    (ok, group_ok, has_member * member_ok)
}

/// Chained instrument head: group NLL + member NLL conditioned on the group, and the joint
/// argmax accuracy.
///
/// The member term is **masked to the ticks that have a member**. Not masking it would train
/// the member output head to predict member 0 under `none` — and `none` is the single most
/// common state in the corpus, since a lane that never sounds holds it for the whole song.
#[allow(clippy::too_many_arguments)]
fn instrument_head(
    group_logits: Tensor<3>,
    group_targets: Tensor<3>,
    member_logits: Tensor<3>,
    member_targets: Tensor<3>,
    groups_m: Tensor<3>,
    tgt_group_m: Tensor<3>,
    members_m: Tensor<3>,
    tgt_member_m: Tensor<3>,
    tick_weight: Option<Tensor<3>>,
    config: &IoConfig,
) -> (Tensor<1>, InstrumentHead, Tensor<2>) {
    let [batch_size, sequence_len, groups] = group_targets.dims();
    let members = member_targets.dims()[2];
    let (ok, group_ok, member_ok_masked) = instrument_correct_per_tick(
        groups_m.clone(),
        tgt_group_m.clone(),
        members_m,
        tgt_member_m,
    );
    let acc = ok.clone().mean();
    let group_acc = group_ok.mean();
    let member_count = (tgt_group_m.narrow(2, 0, 1).neg() + 1.).sum();
    let member_acc = member_ok_masked.sum() / member_count.clone().clamp_min(1.);

    // group NLL over every tick; the per-tick weight rides the masked variant (mask = the
    // weight broadcast over classes ⇒ a weighted mean over ticks, identical to `nll_loss`
    // at weight 1.0).
    let tick_w = tick_weight.unwrap_or_else(|| {
        Tensor::<3>::ones([batch_size, sequence_len, 1], &group_logits.device())
    });
    let group_term = loss::categorical::nll_loss_masked(
        group_logits,
        group_targets.clone(),
        tick_w.clone().expand([batch_size, sequence_len, groups]),
    );
    // member NLL only where a member exists, folded into the same per-tick weight.
    let member_w = (group_targets.narrow(2, 0, 1).neg() + 1.) * tick_w;
    let member_term = loss::categorical::nll_loss_masked(
        member_logits,
        member_targets,
        member_w.expand([batch_size, sequence_len, members]),
    );
    let term = group_term + member_term * config.instrument_member_loss_weight;
    let output_head = InstrumentHead {
        loss: term.clone().inner(),
        acc,
        group_acc,
        member_acc,
        member_count,
    };
    (term, output_head, ok)
}

/// The **scheduler**: which lane changes at this tick, and which of its slots.
///
/// Its acting output head is the one output head that is NOT per-lane. `acting` is a single io
/// column, but the 16 lanes' copies of it are one categorical: at most one lane may move per
/// tick, so the distribution has `LANES + 1` outcomes (each lane, or "nothing moves"). Reading
/// them as 16 independent bits would put the whole point of serializing the lanes back where it
/// was — a sampled tick could fire two lanes at once, and a cross-lane leak could ride alongside
/// a real event instead of having to displace it.
///
/// The 17th logit is a **constant `0`**, not a parameter. `lane_out`'s bias on the acting
/// column is shared across the lanes, so shifting all 16 logits together is already
/// expressible; a learnable reference would be exactly that degree of freedom twice.
///
/// `change` chains off it — `P(which lane) · P(which slot | that lane)` — and is masked to
/// the acting lane, the same way the member NLL is masked where the group is `none`: a lane
/// that is not moving names no slot, and its io leaves the segment all-zero.
///
/// Both `logits`/`targets` pairs arrive in the **lane-folded** view (`batch = b · LANES`,
/// laid out batch-major then lane, per [`super::fold_lanes`]); the acting term unfolds back.
#[allow(clippy::too_many_arguments)]
fn scheduler_head(
    acting_logits: Tensor<3>,
    acting_targets: Tensor<3>,
    change_logits: Tensor<3>,
    change_targets: Tensor<3>,
    acting_m: Tensor<3>,
    tgt_acting_m: Tensor<3>,
    change_m: Tensor<3>,
    tgt_change_m: Tensor<3>,
    tick_weight: Option<Tensor<3>>,
    lanes: usize,
    config: &IoConfig,
) -> (Tensor<1>, SchedulerHead) {
    let [rows, sequence_len, _] = acting_targets.dims();
    assert_eq!(0, rows % lanes);
    let batch = rows / lanes;
    let change_bins = change_targets.dims()[2];
    let device = acting_logits.device();

    // `[b·lanes, seq, 1] → [b, seq, lanes]`, then the 17th "nothing moves" outcome: a
    // constant-0 logit, and a target column that is 1 exactly when no lane's is.
    let across = |x: Tensor<3>| -> Tensor<3> {
        x.reshape([batch, lanes, sequence_len]).swap_dims(1, 2)
    };
    let with_none = |x: Tensor<3>, none: Tensor<3>| Tensor::cat(vec![x, none], 2);
    let zeros = |d: &Device| Tensor::<3>::zeros([batch, sequence_len, 1], d);
    let acting_l = across(acting_logits);
    let acting_t = across(acting_targets.clone());
    let none_t = (acting_t.clone().sum_dim(2).neg() + 1.).clamp(0., 1.);
    let acting_l17 = with_none(acting_l, zeros(&device));
    let acting_t17 = with_none(acting_t, none_t.clone());

    // Per-TICK weight for a per-tick output head: the lane-mean of the per-lane-tick weight. The
    // tail fill is zero on every lane, so a tail-fill tick still drops out entirely.
    let tick_w = tick_weight.unwrap_or_else(|| Tensor::<3>::ones([rows, sequence_len, 1], &device));
    let acting_w = across(tick_w.clone()).mean_dim(2);
    let acting_term = loss::categorical::nll_loss_masked(
        acting_l17,
        acting_t17.clone(),
        acting_w.expand([batch, sequence_len, lanes + 1]),
    );
    // The slot, only where a lane actually moves.
    let change_term = loss::categorical::nll_loss_masked(
        change_logits,
        change_targets,
        (acting_targets.clone() * tick_w).expand([rows, sequence_len, change_bins]),
    );
    let term = acting_term * config.acting_loss_weight + change_term * config.change_loss_weight;

    // ---- metrics (inner backend) ----
    let m_device = acting_m.device();
    let acting_m17 = with_none(across(acting_m), zeros(&m_device));
    let tgt_m17 = {
        let t = across(tgt_acting_m.clone());
        let none = (t.clone().sum_dim(2).neg() + 1.).clamp(0., 1.);
        with_none(t, none)
    };
    let acting_ok = loss::categorical::correct_per_tick(acting_m17, tgt_m17.clone());
    // The `none` class is the majority (most musical steps change nothing anywhere), so the
    // aggregate rate is not readable on its own — split out the ticks that actually move.
    let moving = (tgt_m17.narrow(2, lanes, 1).neg() + 1.).reshape([batch, sequence_len]);
    let moving_count = moving.clone().sum();
    let acting_acc_moving = (acting_ok.clone() * moving).sum() / moving_count.clone().clamp_min(1.);
    let acting_flag_m = tgt_acting_m.reshape([rows, sequence_len]);
    let change_ok =
        loss::categorical::correct_per_tick(change_m, tgt_change_m) * acting_flag_m.clone();
    let change_count = acting_flag_m.sum();
    let output_head = SchedulerHead {
        loss: term.clone().inner(),
        acting_acc: acting_ok.mean(),
        acting_acc_moving,
        acting_moving_count: moving_count,
        change_acc: change_ok.sum() / change_count.clone().clamp_min(1.),
        change_count,
    };
    (term, output_head)
}

/// Loss + metrics for one batch of **lane-ticks**, `[batch, sequence, io_dim]` — call it on
/// the lane-folded view ([`super::fold_lanes`]), so `batch = b · 16`.
///
/// `targets` are the hard 0/1 io of the ticks being predicted; `logits` the model's output
/// for the same ticks. The preamble builds what every output head shares — the 4-way io splits
/// twice (for the loss terms: the logits, autodiff in training, beside the plain targets; and
/// the `_m` plain copies for the metrics) and the per-tick weight — then each output head is
/// one unit fn
/// and the weighted total is composed at the end.
///
/// - `valid_mask` `[b, seq, 1]`: `1.0` real / `0.0` on a tail-fill tick of a window. Folded
///   into the per-tick weight (the tail fill drops out of every output head) **and** into the
///   frontier
///   populations. `None` ⇒ every tick valid.
/// - `loss_weight` `[b, seq, 1]`: any extra non-negative per-tick weight (the trainer's
///   active-channel weighting). Loss only — metrics stay unweighted so they remain readable
///   rates.
/// - `collection_m` `[b, seq, 12]`: settled-collection pc masks for the in-mask metric,
///   already on the INNER backend (metric-only by the V3 io principle: never conditions the
///   model, never enters the loss).
/// - `frontier_mask_m` `[b, seq, 1]`: `1.0` on ticks the frontier reads, `0.0` on
///   ticks withheld from the three **changed** populations and reported as `lead_in` instead.
///   **Metric-only, INNER backend** — like `collection_m`, and for the same reason: it decides
///   what a rate *means*, never what the model learns.
///
///   Its one caller withholds the **opening lead-in**, where each lane first names its
///   instrument. Under [`LaneOrder::Random`](crate::song::corpus::LaneOrder::Random) the
///   channel→lane permutation is redrawn per parse, so those targets are a fresh draw from
///   the song's instrument multiset every epoch — irreducible entropy, not a model failure.
///   A lane settles its lead-in tick with its stack bit still set, so the reveals land almost
///   entirely in `changed_stacked` (bar lane 0, which settles at tick 0 and lands in
///   `changed_isolated`) and cap both rates under `frontier_threshold`. Since the curriculum
///   resets its window cap to 1 every epoch and every window 0 carries the whole lead-in, a
///   frontier that reads them deadlocks every song at window 0. They stay fully weighted in
///   the LOSS — learning the instrument marginal is real work — but the frontier does not
///   read them.
#[allow(clippy::too_many_arguments)]
pub fn regression_loss(
    targets_io: Tensor<3>,
    logits: Tensor<3>,
    note_loss_scale: f32,
    valid_mask: Option<Tensor<3>>,
    loss_weight: Option<Tensor<3>>,
    collection_m: Option<Tensor<3>>,
    frontier_mask_m: Option<Tensor<3>>,
    drum_mask: Option<Tensor<2>>,
    lanes: usize,
    config: &IoConfig,
) -> RegressionOutputIo {
    let [batch_size, sequence_len, input_dim] = targets_io.dims();
    assert_eq!(config.io_dim(), input_dim);
    assert!(sequence_len > 0);
    assert_eq!([batch_size, sequence_len, input_dim], logits.dims());
    san(&logits);

    // In training the logits are autodiff; on a plain model (`model.valid()`, or a model built
    // on a plain device) everything here is plain. Metrics are gradient-free work, so they
    // run on plain copies: an untracked op on autodiff still registers a graph step that only
    // a backward frees. The forward tensors are taken down ONCE (`inner()`, which leaves a
    // plain tensor as it is) and every metric derives from the `_m` copies.
    // Changed ticks are asked of the musical content only — see `content_width`.
    let content_w = content_width(config);

    // Targets for the LOSS: plain constants (the caller builds a window's constants plain), so
    // a loss term that mixes them with the autodiff logits treats them as constants.
    let [
        targets_notes_on,
        targets_restrike,
        targets_groups,
        targets_members,
        targets_stack,
        targets_acting,
        targets_change,
    ] = config.split(targets_io.clone());
    let [
        notes_on,
        restrike_logits,
        group_logits,
        member_logits,
        stack_logits,
        acting_logits,
        change_logits,
    ] = config.split(logits.clone());

    // Per-tick **changed-tick weight** `[b, seq, 1]`: a tick whose io content differs from the
    // previous tick weighs `changed_tick_loss_weight`, a hold tick weighs 1.0 — most ticks are
    // holds the rim copy reproduces for free, so this re-concentrates the gradient on the
    // rare events that actually move the model. A loss-only constant, derived from the targets.
    let changed_tick_weight: Option<Tensor<3>> = (config.changed_tick_loss_weight != 1.0).then(|| {
        let changed = changed_tick_mask(targets_io.clone().narrow(2, 0, content_w)); // [b, seq]
        let w = changed * (config.changed_tick_loss_weight - 1.) + 1.;
        san(&w);
        w.reshape([batch_size, sequence_len, 1])
    });
    // Fold in the tail-fill validity mask and the caller's extra weighting; both are
    // loss-only constants (like the targets).
    let tick_weight: Option<Tensor<3>> = [changed_tick_weight, valid_mask.clone(), loss_weight]
        .into_iter()
        .flatten()
        .reduce(|a, b| a * b);
    // Plain `[b, seq]` copy of the validity mask for the frontier populations.
    let valid_m: Option<Tensor<2>> =
        valid_mask.map(|v| v.inner().reshape([batch_size, sequence_len]));
    // Already plain (metric-only, like `collection_m`).
    let frontier_m: Option<Tensor<2>> =
        frontier_mask_m.map(|f| f.reshape([batch_size, sequence_len]));

    // The drum-lane flag twice: the loss terms' constant, and the metrics' plain copy.
    let drum_mask_m = drum_mask.clone().map(|d| d.inner());

    // Plain copies for ALL metrics — each forward tensor taken down once, then split.
    let [
        notes_on_m,
        restrike_m,
        groups_m,
        members_m,
        stack_m,
        acting_m,
        change_m,
    ] = config.split(logits.inner());
    let targets_m = targets_io.inner();
    // Plain changed mask for the changed-tick joint populations (the same helper as the
    // loss weight, on the metric copy; computed unconditionally — the metric exists even
    // at `changed_tick_loss_weight` 1.0).
    let changed_m = changed_tick_mask(targets_m.clone().narrow(2, 0, content_w));
    let [
        tgt_on_m,
        tgt_re_m,
        tgt_group_m,
        tgt_member_m,
        tgt_stack_m,
        tgt_acting_m,
        tgt_change_m,
    ] = config.split(targets_m);

    let (notes_on_term, note_on) = note_on_head(
        notes_on,
        targets_notes_on.clone(),
        notes_on_m.clone(),
        tgt_on_m.clone(),
        tick_weight.clone(),
        collection_m,
        valid_m.clone(),
        drum_mask,
        drum_mask_m.clone(),
        config,
    );
    let (instrument_term, instrument, instr_ok) = instrument_head(
        group_logits,
        targets_groups,
        member_logits,
        targets_members,
        groups_m,
        tgt_group_m.clone(),
        members_m,
        tgt_member_m,
        tick_weight.clone(),
        config,
    );
    let joint = joint_metrics(
        notes_on_m,
        tgt_on_m.clone(),
        // the very tensor the instrument head scored itself with, so the frontier and
        // the `instrument/acc` chart can never disagree.
        instr_ok,
        tgt_stack_m.clone(),
        changed_m,
        valid_m,
        frontier_m,
        drum_mask_m,
        key_layout(config),
    );
    let (restrike_term, restrike) = restrike_head(
        restrike_logits,
        targets_restrike,
        targets_notes_on,
        restrike_m,
        tgt_re_m,
        tgt_on_m,
        tick_weight.clone(),
        config,
    );
    let (stack_term, stack) = stack_head(
        stack_logits,
        targets_stack,
        stack_m,
        tgt_stack_m,
        tick_weight.clone(),
        config,
    );
    let (schedule_term, schedule) = scheduler_head(
        acting_logits,
        targets_acting,
        change_logits,
        targets_change,
        acting_m,
        tgt_acting_m,
        change_m,
        tgt_change_m,
        tick_weight,
        lanes,
        config,
    );

    // total loss: the output heads logged their unweighted terms; the weights live here (the
    // scheduler carries its own two, since it composes two terms).
    let loss: Tensor<1> = notes_on_term * note_loss_scale
        + restrike_term * config.restrike_loss_weight
        + instrument_term
        + stack_term * config.stack_loss_weight
        + schedule_term;
    san(&loss);

    RegressionOutputIo {
        loss,
        note_on,
        joint,
        restrike,
        stack,
        instrument,
        schedule,
        rim_gate_means: None,
    }
}
