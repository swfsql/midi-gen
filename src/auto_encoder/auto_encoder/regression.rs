//! The AE's **per-head loss/metric units** and their composition,
//! [`SoftVqVaeModel::regression_loss`].
//!
//! Each reconstruction head (gate×key note-on, restrike, stack bit, instrument) plus
//! the codebook regularizer is one small unit: `(autodiff loss term, head-output
//! struct)`. The struct carries the head's logged metrics and an **inner-backend copy
//! of its unweighted loss term**; the autodiff term feeds the weighted total in
//! [`SoftVqVaeModel::regression_loss`]. The cross-head frontier joint metric
//! ([`JointMetrics`]) is its own metric-only unit.
//!
//! **Autodiff-strip discipline is local to each unit** (see CLAUDE.md §Autodiff device
//! discipline): a unit's parameters name their topology explicitly — `logits`/`targets`
//! ride the (possibly) autodiff device and feed only the loss term, the `*_m` twins are
//! pre-stripped inner copies and feed only metrics — and the unit's single `strip_if`
//! is the logged copy of its own loss term. [`joint_metrics`] takes only `*_m` inputs
//! and so cannot touch the autodiff device by construction.
//!
//! **Adding a head** (velocity, pitch-bend, CC — see the `data` TODOs) is mechanical:
//! extend `OuterConfig::split`, write one `fn *_head(...) -> (Tensor<1>, NewHead)`
//! following the parameter convention above, add the term to the total and the struct
//! to [`RegressionOutputVae`].

use super::SoftVqVaeModel;
use crate::auto_encoder::data::OuterConfig;
use crate::loss;
use crate::utils::sanity::sanity as san;
use crate::utils::strip_if;
use burn::prelude::*;
use burn_mamba::utils::div_eps;

/// Gate×key note-on head output: logged loss + the three soft metrics.
pub struct NoteOnHead {
    /// Inner-backend copy of the unweighted gate BCE + masked key NLL term.
    pub loss: Tensor<1>,
    /// `on*`: the gate×key **key head's** confidence on the true key, averaged over the
    /// *active* fingers (`E[softmax₁₂₈(true key)]`) — the melodic accuracy, undiluted by the
    /// gate / rest slots. See [`loss::gate_key::key_acc_active`].
    pub active_acc: Tensor<1>,
    /// Number of active fingers (target ≠ rest) the accuracy above was averaged
    /// over. `0` means the metric is undefined for this batch (all-rest, e.g. the
    /// silence phase) — callers should skip logging it rather than read it as 0%.
    pub active_count: Tensor<1>,
    /// `sil*`: the gate×key **gate specificity** — `E[1 − σ(gate)]` over the *rest* fingers
    /// (gate correctly off on silence). The successor to the old rest-finger softmax acc.
    /// See [`loss::gate_key::gate_specificity`].
    pub rest_acc: Tensor<1>,
    /// Number of rest fingers averaged over (`0` ⇒ skip logging, a fully-active batch).
    pub rest_count: Tensor<1>,
    /// Gate×key **gate recall**: `E[σ(gate)]` over the *active* fingers (did the gate fire
    /// for the fingers that should sound). The omission-detection signal — low recall is
    /// missed notes, the part that drags the joint `act` half while the key head reads high.
    /// See [`loss::gate_key::gate_recall`]. `gate_recall_count == 0` ⇒ skip logging.
    pub gate_recall: Tensor<1>,
    pub gate_recall_count: Tensor<1>,
    /// **In-mask probability mass** (readout ONLY — the reference masks touch neither io
    /// nor the loss, per the V3 io principle): over active fingers on ticks that carry a
    /// settled-collection mask, the key softmax's total mass on keys whose pitch class is
    /// in the mask. Measures whether the model DISCOVERED the running scale by itself —
    /// the diagnostics-measured ceiling is ≈ 97%; a random 128-key spread reads the
    /// mask's coverage (~9/12 ≈ 75% at K=9). `in_mask_count == 0` (no masks provided —
    /// synthetic phases, `step_*` paths — or an all-rest window) ⇒ skip logging.
    pub in_mask_mass: Tensor<1>,
    pub in_mask_count: Tensor<1>,
}

/// Cross-head frontier **joint** correctness (note-on fingers AND instrument, per tick),
/// split into its note-bearing/silent populations and their settled-tick variants.
/// Metric-only and entirely on the inner backend (built from `*_m` inputs).
pub struct JointMetrics {
    /// Per-tick **joint** correctness over the **note-bearing** ticks (≥1 active
    /// finger): fraction where every note-on finger AND the instrument are
    /// argmax-correct (≈ `p^fingers`). The audible "this chord was fully reconstructed"
    /// rate; catches **missed notes** (low `on*`) that the rest-dominated all-ticks
    /// rate hides. Vacuously `1.0` on an all-silent batch. The frontier gate advances on
    /// `min(active, silent)`. See [`loss::gate_key::all_correct_per_tick`] /
    /// [`active_tick_mask`](loss::fingers::active_tick_mask).
    pub active_acc: Tensor<1>,
    /// Number of **note-bearing** ticks the joint-active acc was averaged over. `0`
    /// (a pure-silence patch) ⇒ the acc above is the vacuous `1.0`; callers print "--"
    /// / skip logging it rather than read it as 100% (same as [`NoteOnHead::active_count`]).
    pub active_count: Tensor<1>,
    /// Per-tick **joint** correctness over the **silent** ticks (all fingers at rest):
    /// fraction where every finger predicts rest AND the instrument is argmax-correct.
    /// Catches **bad silence** — the F-way accumulation (90% per-finger ⇒ ~45% clean
    /// rest ticks) the product of per-finger means hid. Vacuously `1.0` on a fully-active
    /// batch. The frontier gate advances on `min(active, silent)`.
    pub silent_acc: Tensor<1>,
    /// Number of **silent** ticks the joint-silent acc was averaged over. `0` (a
    /// fully note-bearing patch) ⇒ the acc above is the vacuous `1.0`; callers print
    /// "--" / skip logging it (same mechanic as the active count).
    pub silent_count: Tensor<1>,
    /// Per-tick joint correctness over **settled** note-bearing ticks (the last tick of
    /// each clock run = one musical step, the only tick that renders). Comparable ACROSS
    /// representations: V1 (no stacks) had every tick settled, so this equals its
    /// joint-active; V2's all-tick joint-active is inflated by easy stack-continuation
    /// ticks, so THIS is the apples-to-apples number. `count == 0` ⇒ skip logging.
    pub active_settled_acc: Tensor<1>,
    pub active_settled_count: Tensor<1>,
    /// Per-tick joint correctness over **settled silent** ticks (the analog for silence).
    pub silent_settled_acc: Tensor<1>,
    pub silent_settled_count: Tensor<1>,
    /// Per-tick joint correctness over **changed** ticks (io differs from the previous
    /// tick in the window; same convention as the transition loss weight — window tick
    /// 0 counts as changed). The transition-masked readout: with the prev-tick copy
    /// path, argmax on hold ticks is ~free ("copy + spike the change"), so the
    /// hold-inflated populations above overstate genuine per-tick work; conditioning
    /// on target ≠ prev makes a correct tick genuine work regardless of the model's
    /// internal copy mode. **Readout only** — the frontier gate stays
    /// `min(active, silent)`. `count == 0` ⇒ skip logging (vacuous 1.0).
    pub changed_acc: Tensor<1>,
    pub changed_count: Tensor<1>,
    /// The changed population's **stack-conditioned split**: changed ticks inside a
    /// multi-tick stack (own OR previous tick's target stack bit set — mid-stack ticks
    /// plus the settled tick of a stack). The rapid-dense-change hard case: long runs
    /// of ticks each needing a distinct genuine command, no redundancy for the copy
    /// path to exploit. `count == 0` ⇒ skip logging.
    pub changed_stacked_acc: Tensor<1>,
    pub changed_stacked_count: Tensor<1>,
    /// The complement within the changed population: changed ticks that are whole
    /// musical steps on their own (`c ≤ 1`, no stack on either side of the
    /// transition). `count == 0` ⇒ skip logging.
    pub changed_isolated_acc: Tensor<1>,
    pub changed_isolated_count: Tensor<1>,
}

/// Output of a per-something sigmoid-bit head — shared by the **restrike** and
/// **stack** heads, whose loss (pos-weighted masked BCE, [`loss::restrike`]) and
/// metrics ([`loss::restrike::recall_specificity`]) have identical shapes. What the
/// bit *means* per head is documented on [`RegressionOutputVae::restrike`] /
/// [`RegressionOutputVae::stack`].
pub struct BitHead {
    /// Inner-backend copy of the unweighted pos-weighted masked BCE term.
    pub loss: Tensor<1>,
    /// **Recall**: mean predicted prob over supervised positions whose target bit is 1
    /// (of true positives, the fraction predicted) — the honest guard against the
    /// all-zero collapse. `recall_count == 0` ⇒ skip logging.
    pub recall: Tensor<1>,
    pub recall_count: Tensor<1>,
    /// **Specificity**: mean predicted (1 − prob) over supervised positions whose
    /// target bit is 0 (negatives correctly left off).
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

/// Codebook regularizer + usage diagnostics.
pub struct CodebookHead {
    /// Inner-backend copy of the regularizer: `λ_sharp · mean_t H(p_t) − λ_use · H(p̄)`
    /// — the mutual-information split (per-tick sharpness, aggregate usage diversity).
    /// See [`OuterConfig::codebook_sharpness_weight`] /
    /// [`OuterConfig::codebook_usage_weight`].
    pub mi_loss: Tensor<1>,
    /// Perplexity of the batch-averaged codebook assignment (usage diagnostic):
    /// `exp(H(p̄))` — how many codes the window uses in aggregate.
    pub perplexity: Tensor<1>,
    /// Per-tick assignment perplexity `exp(mean_t H(p_t))` — how many codes a single
    /// tick's soft assignment effectively spreads over. The direct sharpness /
    /// AR-difficulty readout (what [`OuterConfig::codebook_sharpness_weight`] pushes
    /// down); healthy is `usage ≫ tick` (sharp per tick, diverse in aggregate).
    pub tick_perplexity: Tensor<1>,
}

/// Regression output, one nested struct per head. Every field except [`Self::loss`]
/// is gradient-free and on the inner backend.
pub struct RegressionOutputVae {
    /// The total loss (autodiff in training — the one tensor that feeds `.backward()`):
    /// note-on term (scaled by `note_loss_scale`) + restrike BCE (×
    /// [`OuterConfig::restrike_loss_weight`]) + instrument NLL + stack BCE (×
    /// [`OuterConfig::stack_loss_weight`]) + the codebook regularizer.
    pub loss: Tensor<1>,
    /// Gate×key note-on head. See [`loss::gate_key`].
    pub note_on: NoteOnHead,
    /// Cross-head frontier joint metric (note-on × instrument, settled via the stack bit).
    pub joint: JointMetrics,
    /// Per-finger restrike bit ("the note in this finger is re-articulated now"),
    /// supervised on ACTIVE fingers only. `recall` = of true re-strikes, the fraction
    /// predicted; `specificity` = sustains/onsets correctly left un-restruck. See
    /// [`loss::restrike`] / [`OuterConfig::restrike_pos_weight`].
    pub restrike: BitHead,
    /// Per-tick stack bit (1 = frozen stack continuation), supervised on every tick.
    /// `recall` = mean predicted σ over true stack ticks (the collapse guard, like the
    /// restrike recall); `specificity` = mean predicted (1 − σ) over non-stack ticks.
    /// See [`loss::restrike`] (reused) / [`OuterConfig::stack_pos_weight`].
    pub stack: BitHead,
    /// Instrument one-hot head.
    pub instrument: InstrumentHead,
    /// Codebook regularizer + perplexity diagnostics.
    pub codebook: CodebookHead,
    /// Diagnostic decoder rim-gate means `[2]` = `[mean g_tmp, mean g_copy]` (see
    /// [`super::Output::path_gate_means`]). Set by the forward wrappers (not by
    /// `regression_loss`, which never sees the decoder internals); `None` when
    /// `prev_tick` is off or the output came from a `step_*` path.
    pub path_gate_means: Option<Tensor<1>>,
}

/// Gate×key note-on head.
///
/// Notes are modelled as a small set of polyphonic "fingers". Each finger's 129
/// logits are read as a **gate×key split** (Ladder-A · Step A, see `loss::gate_key`):
/// a sigmoid gate ("this finger is on") + a 128-way key softmax ("which key",
/// supervised only on active fingers). Finger *i* is supervised against target finger
/// *i* (the sticky/moving-hand layout keeps that pairing stable across ticks). The
/// three soft metrics read one head each: `on*` = key-head confidence on active
/// fingers (undiluted by silence), `sil*` = gate specificity on rest fingers, and the
/// gate recall on active fingers = the omission-detection signal.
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
    config: &OuterConfig,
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

/// **In-mask probability mass** (metric-only, inner backend — see
/// [`NoteOnHead::in_mask_mass`]): per ACTIVE finger, the 128-key softmax's total mass on
/// keys whose pitch class (`key column k` = key class `k+1` ⇒ `pc = k % 12`) is set in
/// the tick's settled-collection mask. Weighted mean over active fingers × mask-carrying
/// ticks (an all-zero mask = "no reference here", excluded) × the validity mask; empty
/// population ⇒ vacuous `(1.0, 0)` like every count-gated readout. `None` masks (the
/// synthetic phases / `step_*` paths never carry them) short-circuit to `(1.0, 0)`.
pub(super) fn in_mask_mass_metric(
    logits_m: Tensor<3>,
    targets_m: Tensor<3>,
    collection_m: Option<Tensor<3>>,
    valid_m: Option<Tensor<2>>,
    config: &OuterConfig,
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

/// Per-tick "changed from the previous tick in the window" mask `[b, seq]`: `1.0`
/// where the tick's io content differs from the previous tick in ANY head (onset /
/// release / restrike / stack sub-change / instrument change), `0.0` on holds. Window
/// tick 0 counts as changed (no previous tick to compare — also where the detached
/// SSM state is coldest). Shared by the transition loss weight (on the loss device)
/// and the transition-masked joint populations (on the inner backend) so the two
/// definitions can never drift.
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

/// Per-tick JOINT correctness, split into its NOTE-BEARING and SILENT populations
/// so the frontier gate can require BOTH (it advances on the worse of the two).
/// A single all-ticks mean is dominated by whichever population is larger: silence
/// is abundant, so a model that nails silence but MISSES every (rare) note reads
/// ~98% here even though `on*` ≈ 0 — and inversely the original failure (noisy
/// silence) only registers because silence is plentiful. Each is the audible "tick
/// fully reconstructed" rate (≈ `p^fingers`) over its half: `active` catches missed
/// notes, `silent` catches the F-way silence accumulation (90% per-finger ⇒ ~45%
/// clean rest ticks). An empty population is vacuously 1.0 (nothing to get wrong),
/// so a pure-silence patch is gated by `silent` alone and never stalls on `active`.
pub(super) fn joint_metrics(
    notes_on_m: Tensor<3>,
    tgt_on_m: Tensor<3>,
    instruments_m: Tensor<3>,
    tgt_in_m: Tensor<3>,
    tgt_stack_m: Tensor<3>,
    // Per-tick changed mask `[b, seq]` ([`changed_tick_mask`] of the full inner io) for
    // the transition-masked populations.
    changed_m: Tensor<2>,
    valid_m: Option<Tensor<2>>,
    fingers: usize,
) -> JointMetrics {
    let [batch_size, sequence_len, _] = tgt_stack_m.dims();
    let stack = tgt_stack_m.reshape([batch_size, sequence_len]); // target stack bit
    let fingers_ok = loss::gate_key::all_correct_per_tick(notes_on_m, tgt_on_m.clone(), fingers);
    // [b, seq], 1.0 where all note-on fingers (gate+key) decode-correct
    let instr_ok = loss::categorical::correct_per_tick(instruments_m, tgt_in_m);
    // [b, seq], 1.0 where instrument argmax-correct
    let active = loss::fingers::active_tick_mask(tgt_on_m, fingers);
    // [b, seq], 1.0 on note-bearing ticks
    let silent = active.clone().neg() + 1.; // 1.0 on all-rest ticks
    // Drop hold-padded song-tail ticks from BOTH frontier populations (the recon
    // loss is already masked via `tick_weight`), so `min(active, silent)` stays an
    // honest per-musical-step rate on the final tail patch instead of being
    // inflated by the padding holds. `active_settled`/`silent_settled` inherit the
    // mask through `active`/`silent` below. No-op when unpadded.
    let (active, silent) = match &valid_m {
        Some(vm) => (active * vm.clone(), silent * vm.clone()),
        None => (active, silent),
    };
    // SETTLED-tick mask: the last tick of each clock run (= one musical step, the
    // only tick that renders). A tick is settled iff the NEXT tick does not FREEZE
    // the clock (its stack bit is 0), or it is the last tick. This makes the
    // joint-active/silent rates comparable ACROSS representations: V1 (no stacks)
    // had every tick settled, so its joint == its settled-joint; V2's settled-joint
    // is the per-musical-step rate, apples-to-apples with V1 (the all-tick rate is
    // inflated by the abundant easy stack-continuation ticks). `tgt_stack_m` is the
    // (inner) target stack bit [b, seq, 1].
    let settled = {
        let next_stack = if sequence_len > 1 {
            let shifted = stack.clone().narrow(1, 1, sequence_len - 1); // ticks 1..seq
            let pad = Tensor::<2>::zeros([batch_size, 1], &stack.device()); // last → settled
            Tensor::cat(vec![shifted, pad], 1)
        } else {
            Tensor::<2>::zeros([batch_size, sequence_len], &stack.device())
        };
        next_stack.neg() + 1. // 1.0 where the next tick advances the clock (settled)
    };
    let active_settled = active.clone() * settled.clone();
    let silent_settled = silent.clone() * settled;
    // TRANSITION-masked populations (readout only — the frontier gate stays
    // `min(active, silent)`): `changed` restricts the joint rate to ticks whose target
    // differs from the previous tick, where a correct answer is genuine work regardless
    // of the model's internal copy mode (holds are ~free under the prev-tick copy path).
    // Stack-conditioned split: a changed tick is `stacked` iff it sits inside a
    // multi-tick stack — own stack bit 1 (mid-stack) OR previous tick's bit 1 (the
    // settled tick of a stack); window tick 0's previous bit is unknown ⇒ treated 0,
    // like the boundary conventions above. `isolated` is the complement (single-change
    // musical steps). Padding folds in via `valid_m` like the other populations.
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
    // Every input above is already on the inner (non-autodiff) backend (the `_m`
    // copies), so the two hard metrics share a backend and combine directly — no host
    // round-trip / device normalization needed (the whole metric is off autodiff).
    let full_ok = fingers_ok * instr_ok; // [b, seq], 1.0 where the whole tick is exact
    // masked mean over each population; empty population → vacuous 1.0 (the
    // `clamp_min(1)` only guards the dead `has==0` branch's divide). The count
    // is returned too so callers can print "--"/skip the vacuous 1.0 (a
    // pure-silence patch has count==0 active ticks) instead of polluting the
    // `act`/`sil` trend with spurious 100%s — same mechanic as on*/sil*.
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

/// Restrike head: one sigmoid bit per note-on finger ("the note in this finger
/// is re-articulated now"). Supervised by a masked, positive-weighted BCE over
/// the ACTIVE fingers only — the restrike bit is meaningless on rest fingers. The
/// active mask is the one-hot note-on target's non-rest (1 − class-0) mass per
/// finger; `restrike_pos_weight` fights the all-zero collapse, and the masked
/// positive recall is the honest guard. See `loss::restrike`. `targets_notes_on` /
/// `tgt_on_m` are the note-on head's targets (the cross-head active-mask input),
/// on the loss/metric topology respectively.
fn restrike_head(
    logits: Tensor<3>,
    targets: Tensor<3>,
    targets_notes_on: Tensor<3>,
    logits_m: Tensor<3>,
    targets_m: Tensor<3>,
    tgt_on_m: Tensor<3>,
    tick_weight: Option<Tensor<3>>,
    is_ad: bool,
    config: &OuterConfig,
) -> (Tensor<1>, BitHead) {
    let [batch_size, sequence_len, _] = logits_m.dims();
    // Active mask for the restrike LOSS (autodiff device, from the loss targets).
    // The per-tick transition weight folds into the mask (the loss is a weighted
    // mean over `mask`, so the normalization keeps the scale).
    let active_mask = {
        let f = config.note_on_fingers;
        let bins = config.note_on_bins;
        let rest = targets_notes_on
            .reshape([batch_size, sequence_len, f, bins])
            .narrow(3, 0, 1)
            .reshape([batch_size, sequence_len, f]); // 1.0 where finger is rest
        let active = rest.neg() + 1.; // 1.0 on active fingers, 0.0 on rest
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
    // Restrike recall/specificity METRIC — all inner: the stripped restrike head + target,
    // and an inner active mask rebuilt from the stripped note-on target.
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

/// Stack-bit head: one sigmoid bit per tick (1 = frozen continuation of a stack).
/// Positives are rare (only ticks 2..c of each c≥2 step), so a pos-weighted BCE
/// fights the all-zero collapse — reuse the restrike helpers with an all-ones mask
/// (the bit is meaningful on every tick, unlike restrike's active-only mask). The
/// per-tick transition weight replaces the plain ones when enabled.
fn stack_head(
    logits: Tensor<3>,
    targets: Tensor<3>,
    logits_m: Tensor<3>,
    targets_m: Tensor<3>,
    tick_weight: Option<Tensor<3>>,
    is_ad: bool,
    config: &OuterConfig,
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
    // Stack recall/specificity METRIC (all inner): the stripped stack head + target,
    // all-ones mask. `recall` = mean σ over true stack ticks (the collapse guard).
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
    // TODO: possibly divide instr_loss by log(instr_classes) to somewhat normalize the loss
    // let instr_target_null = targets_instruments.clone().narrow(2, 0, 1).mean();
    // The per-tick transition weight rides the masked variant (mask = the weight
    // broadcast over classes ⇒ a weighted mean over ticks; identical to `nll_loss`
    // at weight 1.0).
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

/// Codebook regularizer + usage diagnostics — the only unit taking the soft
/// assignment `probabilities` (autodiff in training) instead of an io split.
///
/// Regularizer: the mutual-information split of the old ±KL-to-uniform term,
/// `λ_sharp · mean_t H(p_t) − λ_use · H(p̄)`. Minimizing the first sharpens
/// each tick's assignment (commitment toward code directions — the AR-friendliness
/// axis, and what gives `z = probs·codebook` magnitude/contrast as a conditioning
/// signal); minimizing the second maximizes the AGGREGATE usage entropy (codes stay
/// alive and spread — the anti-collapse half). The old `neg_kl` direction maximized
/// per-tick entropy instead, which achieved "uniform usage" only by making every
/// tick's assignment uniform (diffuseness, fighting the sharpness the AR needs).
/// See `OuterConfig::codebook_sharpness_weight` / `codebook_usage_weight`.
///
/// Diagnostics: perplexity of the *batch-averaged* soft assignment,
/// `exp(H(mean_b probs))` — ~1 means collapse (every input maps to one code); large
/// means many codes are in use — and the per-tick assignment perplexity.
pub(super) fn codebook_head(
    probabilities: Tensor<3>,
    is_ad: bool,
    config: &OuterConfig,
) -> (Tensor<1>, CodebookHead) {
    let [batch_size, sequence_len, codebook_size] = probabilities.dims();
    // flatten (batch, tick) into independent assignment rows for the diagnostics.
    let probs2d = probabilities.reshape([batch_size * sequence_len, codebook_size]);
    let (perplexity, tick_perplexity) = {
        // Diagnostics ⇒ inner backend; `probs2d` itself stays autodiff for the
        // codebook-regularizer loss below.
        let probs2d_m = strip_if(probs2d.clone(), is_ad);
        let dtype = probs2d_m.dtype();
        // usage perplexity: exp(H(p̄)) of the batch-averaged assignment — how many
        // codes the window uses in aggregate.
        let p_bar = probs2d_m.clone().mean_dim(0); // [1, codebook_size]
        let ent = -(p_bar.clone() * (p_bar + div_eps(dtype)).log()).sum_dim(1); // [1, 1]
        let usage_ppl = ent.reshape([1]).exp();
        // per-tick assignment perplexity: exp(mean_t H(p_t)) — how many codes a single
        // tick's soft assignment effectively spreads over (the direct AR-difficulty /
        // sharpness readout; what `codebook_sharpness_weight` pushes down).
        let tick_ent = -(probs2d_m.clone() * (probs2d_m + div_eps(dtype)).log()).sum_dim(1); // [rows, 1]
        let tick_ppl = tick_ent.mean().exp();
        (usage_ppl, tick_ppl)
    };
    san(&perplexity);
    san(&tick_perplexity);
    let term = {
        let dtype = probs2d.dtype();
        let log_probs = (probs2d.clone() + div_eps(dtype)).log();
        let entropies = -(probs2d.clone() * log_probs).sum_dim(1); // [rows, 1]
        let mean_entropy = entropies.mean(); // [1]
        let p_bar = probs2d.mean_dim(0); // [1, codebook_size]
        let usage_entropy = -(p_bar.clone() * (p_bar + div_eps(dtype)).log()).sum(); // [1]
        mean_entropy * config.codebook_sharpness_weight
            - usage_entropy * config.codebook_usage_weight
    };
    san(&term);
    let head = CodebookHead {
        mi_loss: strip_if(term.clone(), is_ad),
        perplexity,
        tick_perplexity,
    };
    (term, head)
}

impl SoftVqVaeModel {
    /// Shared loss + metrics for both the chunked [`Self::forward_regression`] and
    /// the single-tick [`Self::step_regression`] paths. Operates on rank-3
    /// `[batch, sequence, *]` tensors (the step path passes a length-1 sequence).
    ///
    /// The preamble here builds what every head shares — the 4-way io splits on both
    /// topologies (autodiff for the loss terms, `_m` inner copies for the metrics) and
    /// the per-tick `tick_weight` — then each head is one unit fn (see the module doc)
    /// and the weighted total is composed at the end.
    pub(super) fn regression_loss(
        &self,
        inputs: Tensor<3>,
        reconstructed: Tensor<3>,
        probabilities: Tensor<3>,
        note_loss_scale: f32,
        // Optional per-tick **validity** mask `[batch, seq, 1]` (`1.0` real, `0.0` on a
        // hold-padded song-tail tick — see [`crate::auto_encoder::train::NotesPatch::new_padded`]).
        // Folded into `tick_weight` so padding ticks drop out of every reconstruction
        // head + the frontier joint metric; the codebook regularizer / secondary
        // diagnostics are left unmasked (negligible — padding is a settled hold, and only
        // ever the final patch of a short lane). `None` ⇒ every tick valid, the existing
        // path byte-identical.
        valid_mask: Option<Tensor<3>>,
        // Optional settled-collection pc masks `[batch, seq, 12]` for the in-mask-mass
        // READOUT ([`NoteOnHead::in_mask_mass`]) — already on the INNER backend (it is
        // metric-only by the V3 io principle: it never conditions the model and never
        // enters the loss). `None` (sweep / phases / step paths) ⇒ readout skipped.
        collection_m: Option<Tensor<3>>,
        config: &OuterConfig,
    ) -> RegressionOutputVae {
        let [batch_size, sequence_len, input_dim] = inputs.dims();
        let [codebook_size, latent_dim] = self.codebook.codebook.dims();
        assert_eq!(config.io_dim(), input_dim);
        assert_eq!(config.latent_dim, latent_dim);
        assert!(sequence_len > 0);
        assert_eq!([batch_size, sequence_len, input_dim], reconstructed.dims());
        assert_eq!(
            [batch_size, sequence_len, codebook_size],
            probabilities.dims()
        );
        san(&reconstructed);
        san(&probabilities);

        // One topology query for this dual-purpose fn: in training every tensor here rides the
        // autodiff device; in the forward-only lane sweep (`model.valid()`) they are all plain.
        // Metrics/diagnostics must run OFF the autodiff device (no autograd-graph accumulation,
        // no host round-trips), so we strip the two forward tensors to the inner backend ONCE
        // via this bool and derive every metric from the `_m` copies; the loss terms keep the
        // autodiff tensors. See [`crate::utils::strip_if`].
        let is_ad = reconstructed.device().is_autodiff();
        debug_assert_eq!(
            is_ad,
            inputs.device().is_autodiff(),
            "regression_loss: inputs and reconstruction must share autodiff topology"
        );

        // Targets for the LOSS: grad-free but on the logits' device (autodiff in training).
        let [
            targets_notes_on,
            targets_restrike,
            targets_instruments,
            targets_stack,
        ] = config.split(inputs.clone().detach());
        // Logits for the LOSS (grad-carrying in training).
        let [notes_on, restrike_logits, instruments, stack_logits] =
            config.split(reconstructed.clone());

        // Per-tick **transition weight** `[b, seq]` for the reconstruction heads: a tick
        // whose io content differs from the previous tick in the window (onset / release /
        // restrike / stack sub-change / instrument change) weighs
        // `transition_loss_weight`, a hold tick weighs 1.0 — most ticks are holds the SSM
        // state carries trivially, so this re-concentrates the gradient on the rare events
        // (see `OuterConfig::transition_loss_weight`). A loss-only CONSTANT on the logits'
        // device, like the targets (grad-free; the diff reads the detached inputs). The
        // first tick of the window counts as a transition (no previous tick to compare —
        // also where the detached SSM state is coldest); a length-1 window is therefore a
        // constant weight = a no-op under the heads' normalized weighted means. `None` at
        // weight 1.0 keeps the unweighted path byte-identical.
        let transition_weight: Option<Tensor<3>> =
            (config.transition_loss_weight != 1.0).then(|| {
                let changed = changed_tick_mask(inputs.clone().detach()); // [b, seq]
                let w = changed * (config.transition_loss_weight - 1.) + 1.; // [b, seq]
                san(&w);
                w.reshape([batch_size, sequence_len, 1])
            });
        // Fold the tail-padding validity mask (0 on hold-padded song-tail ticks) into the
        // per-tick weight: padding ticks then contribute 0 to every reconstruction head
        // (gate/key, restrike, stack, instrument — all normalized weighted means over
        // `tick_weight`) and, below, to the frontier joint populations. `detach()` keeps
        // it a loss-only constant on the logits' device (like the targets / transition
        // weight). With no padding (`valid_mask` None) `tick_weight` is exactly what the
        // transition logic produced — the existing path stays byte-identical.
        let tick_weight: Option<Tensor<3>> = match (transition_weight, valid_mask.clone()) {
            (Some(w), Some(v)) => Some(w * v.detach()),
            (Some(w), None) => Some(w),
            (None, Some(v)) => Some(v.detach()),
            (None, None) => None,
        };
        // Inner `[b, seq]` copy of the validity mask for the frontier joint populations
        // (metrics run off the autodiff device). `None` ⇒ no masking (identical).
        let valid_m: Option<Tensor<2>> =
            valid_mask.map(|v| strip_if(v, is_ad).reshape([batch_size, sequence_len]));

        // Inner (plain) copies for ALL metrics — each forward tensor stripped once, then split.
        let [notes_on_m, restrike_m, instruments_m, stack_m] =
            config.split(strip_if(reconstructed, is_ad));
        let inputs_m = strip_if(inputs, is_ad);
        // Inner changed mask for the transition-masked joint populations (the same
        // helper as the loss weight, on the metric topology; computed unconditionally —
        // the metric exists even at transition_loss_weight 1.0).
        let changed_m = changed_tick_mask(inputs_m.clone());
        let [tgt_on_m, tgt_re_m, tgt_in_m, tgt_stack_m] = config.split(inputs_m);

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
        let (mi_term, codebook) = codebook_head(probabilities, is_ad, config);

        // total loss: note-on NLL (scaled by `note_loss_scale`) + restrike BCE (scaled
        // by `restrike_loss_weight`) + instrument NLL + stack BCE + the codebook
        // regularizer. The heads logged the unweighted terms; the weights live here.
        let loss: Tensor<1> = notes_on_term * note_loss_scale
            + restrike_term * config.restrike_loss_weight
            + instrument_term
            + stack_term * config.stack_loss_weight
            + mi_term;
        san(&loss);

        // `loss` stays autodiff (it feeds `.backward()`); every other field is gradient-free
        // and already on the inner backend — the metrics were computed from the `_m` copies,
        // and each head stripped its own logged loss copy.
        RegressionOutputVae {
            loss,
            note_on,
            joint,
            restrike,
            stack,
            instrument,
            codebook,
            path_gate_means: None,
        }
    }
}
