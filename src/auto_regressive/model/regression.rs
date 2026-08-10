//! The **per-head loss/metric units** and their composition, [`regression_loss`].
//!
//! Each head (gate×key note-on, restrike, stack bit, instrument) is one small unit:
//! `(autodiff loss term, head-output struct)`. The struct carries the head's logged metrics
//! and an **inner-backend copy of its unweighted loss term**; the autodiff term feeds the
//! weighted total. The cross-head frontier joint metric ([`JointMetrics`]) is its own
//! metric-only unit.
//!
//! Everything here is written against `[batch, sequence, *]` and is per-(batch, tick), so
//! the 16 lanes are scored by **folding the lane axis into the batch axis**
//! ([`super::fold_lanes`]) — one call, no per-lane loop, no head changes.
//!
//! **Autodiff-strip discipline is local to each unit** (see CLAUDE.md §Autodiff device
//! discipline): a unit's parameters name their topology explicitly — `logits`/`targets`
//! ride the (possibly) autodiff device and feed only the loss term, the `*_m` twins are
//! pre-stripped inner copies and feed only metrics — and the unit's single `strip_if` is the
//! logged copy of its own loss term. [`joint_metrics`] takes only `*_m` inputs and so cannot
//! touch the autodiff device by construction.
//!
//! **Adding a head** (velocity, pitch-bend, CC — see the `song::io` TODOs) is mechanical:
//! extend [`IoConfig::split`], write one `fn *_head(...) -> (Tensor<1>, NewHead)` following
//! the parameter convention above, add the term to the total and the struct to
//! [`RegressionOutputIo`].

use crate::loss;
use crate::song::io::IoConfig;
use crate::utils::sanity::sanity as san;
use crate::utils::strip_if;
use burn::prelude::*;

/// Gate×key note-on head output: logged loss + the soft metrics.
pub struct NoteOnHead {
    /// Inner-backend copy of the unweighted gate BCE + masked key NLL term.
    pub loss: Tensor<1>,
    /// `on*`: the **key head's** confidence on the true key, averaged over the *active*
    /// fingers (`E[softmax₁₂₈(true key)]`) — the melodic accuracy, undiluted by the gate /
    /// rest slots. See [`loss::gate_key::key_acc_active`].
    pub active_acc: Tensor<1>,
    /// Number of active fingers the accuracy above was averaged over. `0` means the metric
    /// is undefined for this batch (all-rest) — callers skip logging it rather than read it
    /// as 0%.
    pub active_count: Tensor<1>,
    /// `sil*`: the **gate specificity** — `E[1 − σ(gate)]` over the *rest* fingers (gate
    /// correctly off on silence). See [`loss::gate_key::gate_specificity`].
    pub rest_acc: Tensor<1>,
    /// Number of rest fingers averaged over (`0` ⇒ skip logging).
    pub rest_count: Tensor<1>,
    /// **Gate recall**: `E[σ(gate)]` over the *active* fingers (did the gate fire for the
    /// fingers that should sound). The omission-detection signal — low recall is missed
    /// notes, the part that drags the joint `act` half while the key head reads high.
    pub gate_recall: Tensor<1>,
    pub gate_recall_count: Tensor<1>,
    /// **In-mask probability mass** (readout ONLY — the reference masks touch neither io nor
    /// the loss, per the V3 io principle): over active fingers on ticks that carry a
    /// settled-collection mask, the key softmax's total mass on keys whose pitch class is in
    /// the mask. Measures whether the model DISCOVERED the running scale by itself. A random
    /// 128-key spread reads the mask's coverage (~9/12 ≈ 75% at K=9). `in_mask_count == 0`
    /// (no masks provided, or an all-rest window) ⇒ skip logging.
    pub in_mask_mass: Tensor<1>,
    pub in_mask_count: Tensor<1>,
}

/// Cross-head frontier **joint** correctness (note-on fingers AND instrument, per tick),
/// split into its note-bearing/silent populations, their settled-tick variants, and the
/// transition-masked populations. Metric-only and entirely on the inner backend.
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
    /// the structural rim copy every hold is right for free, so the populations above are
    /// hold-inflated. The curriculum gates on the two splits below, never on those.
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
}

/// Output of a per-something sigmoid-bit head — shared by the **restrike** and **stack**
/// heads, whose loss (pos-weighted masked BCE, [`loss::restrike`]) and metrics have
/// identical shapes. What the bit *means* per head is documented on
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

/// Instrument (one-hot class) head output.
pub struct InstrumentHead {
    /// Inner-backend copy of the instrument NLL term.
    pub loss: Tensor<1>,
    /// Instrument argmax accuracy (all ticks).
    pub acc: Tensor<1>,
}

/// Regression output, one nested struct per head. Every field except [`Self::loss`] is
/// gradient-free and on the inner backend.
pub struct RegressionOutputIo {
    /// The total loss (autodiff in training — the one tensor that feeds `.backward()`).
    pub loss: Tensor<1>,
    /// Gate×key note-on head. See [`loss::gate_key`].
    pub note_on: NoteOnHead,
    /// Cross-head frontier joint metric (note-on × instrument, settled via the stack bit).
    pub joint: JointMetrics,
    /// Per-finger restrike bit ("the note in this finger is re-articulated now"), supervised
    /// on ACTIVE fingers only. `recall` = of true re-strikes, the fraction predicted;
    /// `specificity` = sustains/onsets correctly left un-restruck.
    pub restrike: BitHead,
    /// Per-tick stack bit (1 = more stack ticks follow), supervised on every tick.
    /// `recall` = mean predicted σ over true stack ticks (the collapse guard).
    pub stack: BitHead,
    /// Instrument one-hot head.
    pub instrument: InstrumentHead,
    /// Diagnostic rim-gate means `[2]` = `[mean g_tmp, mean g_copy]`. Set by the forward
    /// wrapper; `None` when the rim copy is off. Tracks copy-path engagement.
    pub path_gate_means: Option<Tensor<1>>,
}

/// Gate×key note-on head.
///
/// Notes are modelled as a small set of polyphonic "fingers". Each finger's 129 logits are
/// read as a **gate×key split**: a sigmoid gate ("this finger is on") + a 128-way key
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
    // in-mask-mass readout; `None` ⇒ the readout is skipped (count 0).
    collection_m: Option<Tensor<3>>,
    valid_m: Option<Tensor<2>>,
    is_ad: bool,
    config: &IoConfig,
) -> (Tensor<1>, NoteOnHead) {
    let [batch_size, sequence_len, _] = logits_m.dims();
    let (active_acc, active_count) =
        loss::gate_key::key_acc_active(logits_m.clone(), targets_m.clone(), config.note_on_fingers);
    let (rest_acc, rest_count) = loss::gate_key::gate_specificity(
        logits_m.clone(),
        targets_m.clone(),
        config.note_on_fingers,
    );
    let (in_mask_mass, in_mask_count) = in_mask_mass_metric(
        logits_m.clone(),
        targets_m.clone(),
        collection_m,
        valid_m,
        config,
    );
    let (gate_recall, gate_recall_count) =
        loss::gate_key::gate_recall(logits_m, targets_m, config.note_on_fingers);
    let term = loss::gate_key::loss(
        logits,
        targets,
        config.note_on_fingers,
        config.note_gate_pos_weight,
        config.note_key_loss_weight,
        tick_weight.map(|w| w.reshape([batch_size, sequence_len])),
    );
    let head = NoteOnHead {
        loss: strip_if(term.clone(), is_ad),
        active_acc,
        active_count,
        rest_acc,
        rest_count,
        gate_recall,
        gate_recall_count,
        in_mask_mass,
        in_mask_count,
    };
    (term, head)
}

/// **In-mask probability mass** (metric-only, inner backend — see [`NoteOnHead::in_mask_mass`]):
/// per ACTIVE finger, the 128-key softmax's total mass on keys whose pitch class (`key column
/// k` = key class `k+1` ⇒ `pc = k % 12`) is set in the tick's settled-collection mask.
/// Weighted mean over active fingers × mask-carrying ticks (an all-zero mask = "no reference
/// here", excluded) × the validity mask; empty population ⇒ vacuous `(1.0, 0)`.
pub(super) fn in_mask_mass_metric(
    logits_m: Tensor<3>,
    targets_m: Tensor<3>,
    collection_m: Option<Tensor<3>>,
    valid_m: Option<Tensor<2>>,
    config: &IoConfig,
) -> (Tensor<1>, Tensor<1>) {
    let device = logits_m.device();
    let Some(mask_btp) = collection_m else {
        return (Tensor::ones([1], &device), Tensor::zeros([1], &device));
    };
    let [batch_size, sequence_len, _] = logits_m.dims();
    let fingers = config.note_on_fingers;
    let bins = config.note_on_bins; // 129 = [gate/rest col | 128 keys]
    let keys = bins - 1;
    assert_eq!([batch_size, sequence_len, 12], mask_btp.dims());
    // key softmax per finger (col 0 is the gate logit — the key head is cols 1..).
    let logits_btfk = logits_m
        .reshape([batch_size, sequence_len, fingers, bins])
        .narrow(3, 1, keys);
    let probs_btfk = burn::tensor::activation::softmax(logits_btfk, 3);
    // pc → key indicator: `M[p, k] = 1 iff k % 12 == p`, so `mask · M` marks in-mask keys.
    let pc_to_key: Vec<f32> = (0..12)
        .flat_map(|p| (0..keys).map(move |k| if k % 12 == p { 1.0 } else { 0.0 }))
        .collect();
    let m_pk = Tensor::<2>::from_data(
        burn::tensor::TensorData::new(pc_to_key, [12, keys]),
        &device,
    );
    let in_keys_btk = mask_btp
        .clone()
        .reshape([batch_size * sequence_len, 12])
        .matmul(m_pk)
        .reshape([batch_size, sequence_len, 1, keys]);
    let mass_btf =
        (probs_btfk * in_keys_btk)
            .sum_dim(3)
            .reshape([batch_size, sequence_len, fingers]);
    // weights: active fingers, on ticks that actually carry a mask, minus padding.
    let rest_btf = targets_m
        .reshape([batch_size, sequence_len, fingers, bins])
        .narrow(3, 0, 1)
        .reshape([batch_size, sequence_len, fingers]);
    let active_btf = rest_btf.neg() + 1.;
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
/// tick's io content differs from the previous tick in ANY head (onset / release / restrike /
/// stack sub-change / instrument change), `0.0` on holds. Window tick 0 counts as changed (no
/// previous tick to compare — also where the detached SSM state is coldest). Shared by the
/// transition loss weight (on the loss device) and the transition-masked joint populations
/// (on the inner backend) so the two definitions can never drift.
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
/// though `on*` ≈ 0. An empty population is vacuously 1.0 (nothing to get wrong), so a
/// pure-silence window is gated by `silent` alone and never stalls on `active`.
#[allow(clippy::too_many_arguments)]
pub(super) fn joint_metrics(
    notes_on_m: Tensor<3>,
    tgt_on_m: Tensor<3>,
    instruments_m: Tensor<3>,
    tgt_in_m: Tensor<3>,
    tgt_stack_m: Tensor<3>,
    // Per-tick changed mask `[b, seq]` ([`changed_tick_mask`] of the full inner io).
    changed_m: Tensor<2>,
    valid_m: Option<Tensor<2>>,
    fingers: usize,
) -> JointMetrics {
    let [batch_size, sequence_len, _] = tgt_stack_m.dims();
    let stack = tgt_stack_m.reshape([batch_size, sequence_len]); // target stack bit
    let fingers_ok = loss::gate_key::all_correct_per_tick(notes_on_m, tgt_on_m.clone(), fingers);
    let instr_ok = loss::categorical::correct_per_tick(instruments_m, tgt_in_m);
    let active = loss::fingers::active_tick_mask(tgt_on_m, fingers); // 1.0 on note-bearing ticks
    let silent = active.clone().neg() + 1.; // 1.0 on all-rest ticks
    // Drop hold-padded window-tail ticks from BOTH frontier populations (the loss is already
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
    // TRANSITION-masked populations: `changed` restricts the joint rate to ticks whose target
    // differs from the previous tick, where a correct answer is genuine work regardless of the
    // model's internal copy mode (holds are free under the structural rim copy). A changed tick
    // is `stacked` iff it sits inside a multi-tick stack — own stack bit 1 (mid-stack) OR the
    // previous tick's bit 1 (the settled tick of a stack); window tick 0's previous bit is
    // unknown ⇒ treated 0. `isolated` is the complement.
    let changed = match &valid_m {
        Some(vm) => changed_m * vm.clone(),
        None => changed_m,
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
    let (changed_isolated_acc, changed_isolated_count) = masked_mean(full_ok, changed_isolated);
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
    is_ad: bool,
    config: &IoConfig,
) -> (Tensor<1>, BitHead) {
    let [batch_size, sequence_len, _] = logits_m.dims();
    // Active mask for the restrike LOSS (autodiff device, from the loss targets). The
    // per-tick weight folds into the mask (the loss is a weighted mean over `mask`, so the
    // normalization keeps the scale).
    let active_mask = {
        let f = config.note_on_fingers;
        let bins = config.note_on_bins;
        let rest = targets_notes_on
            .reshape([batch_size, sequence_len, f, bins])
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
    // Recall/specificity METRIC — all inner: the stripped head + target, and an inner active
    // mask rebuilt from the stripped note-on target.
    let (recall, recall_count, specificity, specificity_count) = {
        let active_mask_m = {
            let f = config.note_on_fingers;
            let bins = config.note_on_bins;
            let rest = tgt_on_m
                .reshape([batch_size, sequence_len, f, bins])
                .narrow(3, 0, 1)
                .reshape([batch_size, sequence_len, f]);
            rest.neg() + 1.
        };
        loss::restrike::recall_specificity(logits_m, targets_m, active_mask_m)
    };
    let head = BitHead {
        loss: strip_if(term.clone(), is_ad),
        recall,
        recall_count,
        specificity,
        specificity_count,
    };
    (term, head)
}

/// Stack-bit head: one sigmoid bit per tick (1 = more stack ticks follow). Positives are
/// rare (only ticks `2..c` of each `c ≥ 2` step), so a pos-weighted BCE fights the all-zero
/// collapse — reuse the restrike helpers with an all-ones mask (the bit is meaningful on
/// every tick, unlike restrike's active-only mask).
fn stack_head(
    logits: Tensor<3>,
    targets: Tensor<3>,
    logits_m: Tensor<3>,
    targets_m: Tensor<3>,
    tick_weight: Option<Tensor<3>>,
    is_ad: bool,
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
    let head = BitHead {
        loss: strip_if(term.clone(), is_ad),
        recall,
        recall_count,
        specificity,
        specificity_count,
    };
    (term, head)
}

/// Instrument head: one-hot class NLL + argmax accuracy.
fn instrument_head(
    logits: Tensor<3>,
    targets: Tensor<3>,
    logits_m: Tensor<3>,
    targets_m: Tensor<3>,
    tick_weight: Option<Tensor<3>>,
    is_ad: bool,
) -> (Tensor<1>, InstrumentHead) {
    let acc = loss::categorical::acc_target(logits_m, targets_m);
    // The per-tick weight rides the masked variant (mask = the weight broadcast over classes
    // ⇒ a weighted mean over ticks; identical to `nll_loss` at weight 1.0).
    let term = match &tick_weight {
        Some(w) => {
            let [batch_size, sequence_len, bins] = targets.dims();
            loss::categorical::nll_loss_masked(
                logits,
                targets,
                w.clone().expand([batch_size, sequence_len, bins]),
            )
        }
        None => loss::categorical::nll_loss(logits, targets),
    };
    let head = InstrumentHead {
        loss: strip_if(term.clone(), is_ad),
        acc,
    };
    (term, head)
}

/// Loss + metrics for one batch of **lane-ticks**, `[batch, sequence, io_dim]` — call it on
/// the lane-folded view ([`super::fold_lanes`]), so `batch = b · 16`.
///
/// `targets` are the hard 0/1 io of the ticks being predicted; `logits` the model's output
/// for the same ticks. The preamble builds what every head shares — the 4-way io splits on
/// both topologies (autodiff for the loss terms, `_m` inner copies for the metrics) and the
/// per-tick weight — then each head is one unit fn and the weighted total is composed at the
/// end.
///
/// - `valid_mask` `[b, seq, 1]`: `1.0` real / `0.0` on a hold-padded window-tail tick. Folded
///   into the per-tick weight (padding drops out of every head) **and** into the frontier
///   populations. `None` ⇒ every tick valid.
/// - `loss_weight` `[b, seq, 1]`: any extra non-negative per-tick weight (the trainer's
///   active-channel weighting). Loss only — metrics stay unweighted so they remain readable
///   rates.
/// - `collection_m` `[b, seq, 12]`: settled-collection pc masks for the in-mask readout,
///   already on the INNER backend (metric-only by the V3 io principle: never conditions the
///   model, never enters the loss).
pub fn regression_loss(
    targets_io: Tensor<3>,
    logits: Tensor<3>,
    note_loss_scale: f32,
    valid_mask: Option<Tensor<3>>,
    loss_weight: Option<Tensor<3>>,
    collection_m: Option<Tensor<3>>,
    config: &IoConfig,
) -> RegressionOutputIo {
    let [batch_size, sequence_len, input_dim] = targets_io.dims();
    assert_eq!(config.io_dim(), input_dim);
    assert!(sequence_len > 0);
    assert_eq!([batch_size, sequence_len, input_dim], logits.dims());
    san(&logits);

    // One topology query for this dual-purpose fn: in training every tensor here rides the
    // autodiff device; in the forward-only song sweep (`model.valid()`) they are all plain.
    // Metrics must run OFF the autodiff device (no autograd-graph accumulation, no host
    // round-trips), so the forward tensors are stripped to the inner backend ONCE via this
    // bool and every metric derives from the `_m` copies.
    let is_ad = logits.device().is_autodiff();

    // Targets for the LOSS: grad-free but on the logits' device (autodiff in training).
    let [
        targets_notes_on,
        targets_restrike,
        targets_instruments,
        targets_stack,
    ] = config.split(targets_io.clone().detach());
    let [notes_on, restrike_logits, instruments, stack_logits] = config.split(logits.clone());

    // Per-tick **transition weight** `[b, seq, 1]`: a tick whose io content differs from the
    // previous tick weighs `transition_loss_weight`, a hold tick weighs 1.0 — most ticks are
    // holds the rim copy reproduces for free, so this re-concentrates the gradient on the
    // rare events that actually move the model. A loss-only CONSTANT on the logits' device.
    let transition_weight: Option<Tensor<3>> = (config.transition_loss_weight != 1.0).then(|| {
        let changed = changed_tick_mask(targets_io.clone().detach()); // [b, seq]
        let w = changed * (config.transition_loss_weight - 1.) + 1.;
        san(&w);
        w.reshape([batch_size, sequence_len, 1])
    });
    // Fold in the tail-padding validity mask and the caller's extra weighting; both are
    // loss-only constants on the logits' device (like the targets).
    let tick_weight: Option<Tensor<3>> = [
        transition_weight,
        valid_mask.clone().map(|v| v.detach()),
        loss_weight.map(|w| w.detach()),
    ]
    .into_iter()
    .flatten()
    .reduce(|a, b| a * b);
    // Inner `[b, seq]` copy of the validity mask for the frontier populations.
    let valid_m: Option<Tensor<2>> =
        valid_mask.map(|v| strip_if(v, is_ad).reshape([batch_size, sequence_len]));

    // Inner (plain) copies for ALL metrics — each forward tensor stripped once, then split.
    let [notes_on_m, restrike_m, instruments_m, stack_m] = config.split(strip_if(logits, is_ad));
    let targets_m = strip_if(targets_io, is_ad);
    // Inner changed mask for the transition-masked joint populations (the same helper as the
    // loss weight, on the metric topology; computed unconditionally — the metric exists even
    // at `transition_loss_weight` 1.0).
    let changed_m = changed_tick_mask(targets_m.clone());
    let [tgt_on_m, tgt_re_m, tgt_in_m, tgt_stack_m] = config.split(targets_m);

    let (notes_on_term, note_on) = note_on_head(
        notes_on,
        targets_notes_on.clone(),
        notes_on_m.clone(),
        tgt_on_m.clone(),
        tick_weight.clone(),
        collection_m,
        valid_m.clone(),
        is_ad,
        config,
    );
    let joint = joint_metrics(
        notes_on_m,
        tgt_on_m.clone(),
        instruments_m.clone(),
        tgt_in_m.clone(),
        tgt_stack_m.clone(),
        changed_m,
        valid_m,
        config.note_on_fingers,
    );
    let (restrike_term, restrike) = restrike_head(
        restrike_logits,
        targets_restrike,
        targets_notes_on,
        restrike_m,
        tgt_re_m,
        tgt_on_m,
        tick_weight.clone(),
        is_ad,
        config,
    );
    let (stack_term, stack) = stack_head(
        stack_logits,
        targets_stack,
        stack_m,
        tgt_stack_m,
        tick_weight.clone(),
        is_ad,
        config,
    );
    let (instrument_term, instrument) = instrument_head(
        instruments,
        targets_instruments,
        instruments_m,
        tgt_in_m,
        tick_weight,
        is_ad,
    );

    // total loss: the heads logged their unweighted terms; the weights live here.
    let loss: Tensor<1> = notes_on_term * note_loss_scale
        + restrike_term * config.restrike_loss_weight
        + instrument_term
        + stack_term * config.stack_loss_weight;
    san(&loss);

    RegressionOutputIo {
        loss,
        note_on,
        joint,
        restrike,
        stack,
        instrument,
        path_gate_means: None,
    }
}
