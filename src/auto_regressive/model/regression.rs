//! The **loss and metric units of the output heads**, and their sum, [`regression_loss`].
//!
//! Each output head (the note gate and key, the restrike, the stack bit, the instrument, the
//! scheduler) is one small unit. A unit returns `(autodiff loss term, output-head struct)`.
//! The struct holds the logged metrics of the output head and an **inner-backend copy of its
//! unweighted loss term**. The autodiff term goes into the weighted total. The frontier joint
//! metric over the output heads ([`JointMetrics`]) is a separate metric-only unit.
//!
//! Each function here takes `[batch, sequence, *]` and works on each (batch, tick) pair. To
//! score the 16 lanes, the caller **folds the lane axis into the batch axis**
//! ([`super::fold_lanes`]). Thus one call scores all lanes, with no loop over the lanes and no
//! change to an output head.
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
//! **Each unit keeps its own plain/autodiff split** (see the Code rules of `CLAUDE.md`). The
//! parameters of a unit tell which side they are on:
//!
//! - `logits` are autodiff in training and feed only the loss term. The `targets` beside them
//!   are plain constants.
//! - The `*_m` copies are plain. Each is unwrapped one time, and they feed only metrics.
//! - The one `inner()` call of a unit gives the logged copy of its own loss term.
//!
//! `joint_metrics` takes only `*_m` inputs, so it cannot touch autodiff.
//!
//! **To add an output head** (velocity, pitch bend or CC, see the TODO in `song::io`):
//! extend [`IoConfig::split`], and write one `fn *_head(...) -> (Tensor<1>, NewHead)` that
//! follows the parameter rule above. Then add the term to the total and the struct to
//! [`RegressionOutputIo`].

use crate::loss;
use crate::song::io::IoConfig;
use crate::utils::sanity::sanity as san;
use burn::prelude::*;

/// The output of the note-gate and key unit: the logged loss and the soft metrics.
pub struct NoteOnHead {
    /// The inner-backend copy of the unweighted term: the note-gate BCE plus the masked key
    /// NLL.
    pub loss: Tensor<1>,
    /// `on*`: the confidence of the key output heads on the true key, as a mean over the
    /// *active* fingers. On a melodic lane it is the chained `P(pc) · P(octave | pc)`. On the
    /// drum lane it is the flat `P(drum key)`. The note gate and the rest fingers do not
    /// dilute it. See [`loss::note_gate_key::key_acc_active`].
    pub active_acc: Tensor<1>,
    /// The same accuracy for each chain factor: `(pitch class, octave, drum key)`, each with
    /// its own population count (`0` ⇒ skip the log). A high pitch class with a low octave
    /// means "right note, wrong register". See [`loss::note_gate_key::key_factor_acc`].
    pub factor_acc: [(Tensor<1>, Tensor<1>); 3],
    /// The number of active fingers in the mean of [`active_acc`](Self::active_acc). `0`
    /// means that the batch has no active finger and the metric has no value. A caller then
    /// skips the log. It does not read the value as 0%.
    pub active_count: Tensor<1>,
    /// `sil*`: the **note-gate specificity**, `E[1 − σ(note gate)]` over the *rest* fingers
    /// (the note gate is off on a rest, as it must be). See
    /// [`loss::note_gate_key::note_gate_specificity`].
    pub rest_acc: Tensor<1>,
    /// The number of rest fingers in the mean (`0` ⇒ skip the log).
    pub rest_count: Tensor<1>,
    /// The silence metric of the note gate on the **voiced lanes** of this window. With
    /// [`silence_muted`](Self::silence_muted), it splits what
    /// [`rest_acc`](Self::rest_acc) averages.
    ///
    /// The two populations train at different weights. On a voiced lane, a lane tick gets the
    /// factor `active_channel_loss_weight` when it sounds. The note gate of a sounding finger
    /// also gets `note_gate_pos_weight`. A muted lane gets neither factor. Thus one number
    /// cannot describe the two populations. See [`loss::note_gate_key::NoteGateSilence`] for
    /// the reason that it keeps the raw mass and not a percentage.
    pub silence_voiced: loss::note_gate_key::NoteGateSilence,
    /// The silence metric of the note gate on the **muted lanes** of this window. See
    /// [`silence_voiced`](Self::silence_voiced).
    pub silence_muted: loss::note_gate_key::NoteGateSilence,
    /// **Note-gate recall**: `E[σ(note gate)]` over the *active* fingers. It tells whether
    /// the note gate opens for the fingers that must sound. It finds omissions: a low recall
    /// means missed notes. These pull down the joint rate of the note-bearing ticks while the
    /// key output heads read high.
    pub note_gate_recall: Tensor<1>,
    /// The number of active fingers in the mean of
    /// [`note_gate_recall`](Self::note_gate_recall) (`0` ⇒ skip the log).
    pub note_gate_recall_count: Tensor<1>,
    /// **In-mask probability mass**. It is a metric only: the reference masks touch neither
    /// the io nor the loss (ADR-0008). It is the mass of the pitch-class softmax on the
    /// classes in the mask. It reads the active fingers of a melodic lane, on the ticks that
    /// have a settled-collection mask. It shows whether the model finds the running scale by
    /// itself. A uniform pitch-class softmax reads the coverage of the mask (`K/12`, thus
    /// about 75% at `K = 9`).
    pub in_mask_mass: Tensor<1>,
    /// The number of fingers in the mean of [`in_mask_mass`](Self::in_mask_mass). `0` (no
    /// masks, or no active melodic finger) ⇒ skip the log.
    pub in_mask_count: Tensor<1>,
}

/// The frontier **joint** correctness over the output heads, for each tick: each note-on
/// finger and the chained instrument. It splits into the note-bearing and silent populations,
/// their settled variants, and the changed populations. It is a metric only, and all of it
/// is on the inner backend.
pub struct JointMetrics {
    /// The **joint** correctness over the **note-bearing** ticks (one or more active
    /// fingers). It is the fraction of ticks in which each note-on finger and the instrument
    /// are correct under argmax (≈ `p^fingers`). It reads `1.0` on a batch with no note.
    pub active_acc: Tensor<1>,
    /// The number of ticks in the mean of [`active_acc`](Self::active_acc).
    pub active_count: Tensor<1>,
    /// The **joint** correctness over the **silent** ticks (all fingers at rest). It finds a
    /// bad silence. The errors of `F` fingers add up (90% for each finger ⇒ about 45% clean
    /// rest ticks). A product of the means for each finger hides that. It reads `1.0` on
    /// a batch with no silent tick.
    pub silent_acc: Tensor<1>,
    /// The number of ticks in the mean of [`silent_acc`](Self::silent_acc).
    pub silent_count: Tensor<1>,
    /// The joint correctness over the **settled** note-bearing ticks (the module header gives
    /// the mask). Only a settled tick renders. Thus this is the rate for each musical step,
    /// and it compares across io layouts.
    pub active_settled_acc: Tensor<1>,
    /// The number of ticks in the mean of [`active_settled_acc`](Self::active_settled_acc).
    pub active_settled_count: Tensor<1>,
    /// The joint correctness over the **settled** silent ticks.
    pub silent_settled_acc: Tensor<1>,
    /// The number of ticks in the mean of [`silent_settled_acc`](Self::silent_settled_acc).
    pub silent_settled_count: Tensor<1>,
    /// The joint correctness over the **changed** ticks. The content of a changed target is
    /// not equal to the content of the previous tick. Tick 0 of a window counts as changed.
    /// **Read this rate.** The rim copy predicts each hold for free, so the rates above are
    /// high because of the holds (ADR-0002). The curriculum reads only the two splits below.
    pub changed_acc: Tensor<1>,
    /// The number of ticks in the mean of [`changed_acc`](Self::changed_acc).
    pub changed_count: Tensor<1>,
    /// The **stacked** changed ticks: the target stack bit of the tick or of the previous
    /// tick is 1. This is the hard case of dense changes: many ticks in sequence, and each
    /// tick must apply a different change.
    pub changed_stacked_acc: Tensor<1>,
    /// The number of ticks in the mean of
    /// [`changed_stacked_acc`](Self::changed_stacked_acc).
    pub changed_stacked_count: Tensor<1>,
    /// The **isolated** changed ticks: each of them is a full musical step by itself.
    pub changed_isolated_acc: Tensor<1>,
    /// The number of ticks in the mean of
    /// [`changed_isolated_acc`](Self::changed_isolated_acc).
    pub changed_isolated_count: Tensor<1>,
    /// The changed ticks that the caller **withholds** from the three populations above with
    /// `frontier_mask`. The trainer withholds the lead-in (see [`IoConfig::opening_lead_in`]).
    /// The metric reports these ticks, so that no tick is hidden.
    ///
    /// It is the only population that the frontier does not read on purpose. It shows how
    /// much of the opening arrangement the model predicts. Expect it to be low under
    /// [`LaneOrder::Random`](crate::song::corpus::LaneOrder::Random) (ADR-0011). See
    /// `frontier_mask_m` of [`regression_loss`].
    pub lead_in_acc: Tensor<1>,
    /// The number of ticks in the mean of [`lead_in_acc`](Self::lead_in_acc).
    pub lead_in_count: Tensor<1>,
}

/// The output of a sigmoid-bit output head. The **restrike** and **stack** output heads share
/// it, because their loss (a masked BCE with a positive weight, [`loss::restrike`]) and their
/// metrics have the same shapes. [`RegressionOutputIo::restrike`] and
/// [`RegressionOutputIo::stack`] tell what each bit means.
pub struct BitHead {
    /// The inner-backend copy of the unweighted masked BCE term, with its positive weight.
    pub loss: Tensor<1>,
    /// **Recall**: the mean predicted probability over the supervised positions whose target
    /// bit is 1. It is the guard against a collapse to all zeros. `recall_count == 0` ⇒ skip
    /// the log.
    pub recall: Tensor<1>,
    /// The number of positions in the mean of [`recall`](Self::recall).
    pub recall_count: Tensor<1>,
    /// **Specificity**: the mean predicted `1 − prob` over the supervised positions whose
    /// target bit is 0.
    pub specificity: Tensor<1>,
    /// The number of positions in the mean of [`specificity`](Self::specificity).
    pub specificity_count: Tensor<1>,
}

/// The output of the chained instrument output heads (`P(group) · P(member | group)`).
pub struct InstrumentHead {
    /// The inner-backend copy of the term: the group NLL plus the masked member NLL.
    pub loss: Tensor<1>,
    /// The **joint** argmax accuracy: the group is correct and, if the target names a
    /// member, the member is correct. A `none` target needs only the group, because the io
    /// has no member under it.
    pub acc: Tensor<1>,
    /// The argmax accuracy of the group alone, over all ticks. The group is the first link of
    /// the chain.
    pub group_acc: Tensor<1>,
    /// The argmax accuracy of the member over the ticks that have a member (target group ≠
    /// `none`). `member_count == 0` ⇒ skip the log.
    pub member_acc: Tensor<1>,
    /// The number of ticks in the mean of [`member_acc`](Self::member_acc).
    pub member_count: Tensor<1>,
}

/// The output of [`regression_loss`], with one nested struct for each output head. Each field
/// except [`Self::loss`] is gradient-free and on the inner backend.
pub struct RegressionOutputIo {
    /// The total loss. In training it is autodiff, and it is the one tensor that feeds
    /// `.backward()`.
    pub loss: Tensor<1>,
    /// The note gate and the key output heads. See [`loss::note_gate_key`].
    pub note_on: NoteOnHead,
    /// The frontier joint metric over the output heads (the note-on fingers and the
    /// instrument, with the settled ticks from the stack bit).
    pub joint: JointMetrics,
    /// The restrike bit of each finger ("the finger strikes its key again now"). Only the
    /// active fingers are supervised. `recall` is the fraction of the true restrikes that the
    /// model predicts. `specificity` is the fraction of holds and onsets that it correctly
    /// predicts with no restrike.
    pub restrike: BitHead,
    /// The stack bit of each tick (1 = more ticks of the stack follow). Each tick is
    /// supervised. `recall` is the mean predicted σ over the true stack ticks (the guard
    /// against a collapse).
    pub stack: BitHead,
    /// The chained instrument output heads.
    pub instrument: InstrumentHead,
    /// The **scheduler** of the grid: the acting lane of this tick and its named slot. See
    /// [`SchedulerHead`].
    pub schedule: SchedulerHead,
    /// The diagnostic rim-gate means `[2]` = `[mean g_tmp, mean g_rim_copy]`. The forward
    /// wrapper sets it. It is `None` when the rim copy is off. It shows how much the output
    /// rim uses the rim copy.
    pub rim_gate_means: Option<Tensor<1>>,
}

/// The output of the scheduler: the acting-lane categorical and the chained change slot.
///
/// The unit reports the **acting** rate two times, on purpose. Most musical steps change
/// nothing, so the `none` class is the majority of the ticks, and `acting_acc` over all ticks
/// reads high for free. `acting_acc_moving` reads only the ticks in which a lane moves.
/// **Watch that rate.** At generation, the acting lane decides which lane can change. Thus a
/// miss there gives the tick to the wrong lane, which is worse than one wrong column.
pub struct SchedulerHead {
    /// The inner-backend copy of the unweighted `acting + change` term.
    pub loss: Tensor<1>,
    /// The argmax accuracy of the `LANES + 1`-way acting categorical over **all** ticks.
    pub acting_acc: Tensor<1>,
    /// The same accuracy over only the ticks in which a lane moves (no `none` target).
    pub acting_acc_moving: Tensor<1>,
    /// The number of ticks in that population (`0` ⇒ skip the log).
    pub acting_moving_count: Tensor<1>,
    /// The argmax accuracy of the change slot over the lane ticks of the acting lane.
    pub change_acc: Tensor<1>,
    /// The number of lane ticks in the mean of [`change_acc`](Self::change_acc).
    pub change_count: Tensor<1>,
}

/// The note gate and key output heads of the note-on fingers.
///
/// Each finger has a block of `1 + pc + octave + drum key` logits
/// ([`IoConfig::note_on_finger_width`]). The unit reads the block as a sigmoid note gate
/// ("this finger sounds") and a chained key. On a melodic lane the key is a pitch-class
/// softmax and an octave softmax. On the drum lane it is one drum-key softmax. Only the active
/// fingers supervise the key.
///
/// The unit supervises finger *i* against target finger *i*. The
/// finger layout keeps that pair stable from tick to tick.
#[allow(clippy::too_many_arguments)]
fn note_on_head(
    logits: Tensor<3>,
    targets: Tensor<3>,
    logits_m: Tensor<3>,
    targets_m: Tensor<3>,
    tick_weight: Option<Tensor<3>>,
    // The pitch-class masks of the settled collection, `[b, seq, 12]` (inner backend, metric
    // only), for the in-mask metric. `None` ⇒ the unit skips the metric (count 0).
    collection_m: Option<Tensor<3>>,
    valid_m: Option<Tensor<2>>,
    // The drum-lane flag of each lane of the folded batch, two times: the constant of the
    // loss term and the copy of the metrics.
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
    // The silence metric, split into voiced and muted lanes. The unit makes the mask from the
    // targets and does not take it as an argument. The note-on target already tells whether
    // a lane is muted for the whole window. A mask from the same targets keeps the split on
    // the same population as the specificity above.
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

/// The layout of the block of each finger, from the io config. The note output heads cut
/// their segments with it.
fn key_layout(config: &IoConfig) -> loss::note_gate_key::KeyLayout {
    loss::note_gate_key::KeyLayout {
        fingers: config.note_on_fingers,
        pc_bins: config.key_pc_bins,
        octave_bins: config.key_octave_bins,
        drum_bins: config.drum_key_bins,
    }
}

/// **In-mask probability mass** (a metric only, on the inner backend, see
/// [`NoteOnHead::in_mask_mass`]). It reads each active finger of a melodic lane. There, it is
/// the total mass of the pitch-class softmax on the classes of the settled-collection mask.
/// The result is a weighted mean over these fingers. The weight is the product of three
/// masks:
///
/// - the active fingers,
/// - the ticks that have a mask (an all-zero mask means "no reference here"),
/// - the valid ticks.
///
/// An empty population gives `(1.0, 0)`.
///
/// The metric is **exact**, because the mask and the output head use the same axis of 12
/// pitch classes. Thus it is a dot product. The drum lane has no pitch classes, so the
/// metric does not read it.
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
    // The pitch-class softmax of each finger (the sub-segment after the note-gate column).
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
    // The weights: the active fingers, on the ticks that have a mask, without the tail fill.
    let rest_btf = targets_m
        .narrow(2, 0, fingers * width)
        .reshape([batch_size, sequence_len, fingers, width])
        .narrow(3, 0, 1)
        .reshape([batch_size, sequence_len, fingers]);
    let mut active_btf = rest_btf.neg() + 1.;
    if let Some(d) = &drum_mask_m {
        active_btf = active_btf * (d.clone().reshape([batch_size, 1, 1]).neg() + 1.);
    }
    // An all-zero mask means no settled collection at this tick (an empty lane, or a guard).
    // The metric skips it. All tensors here are inner, so a comparison and then `.float()`
    // is safe.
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

/// The width of the **content** prefix of the io: all columns before the scheduler columns,
/// thus `note_on | restrike | group | member`.
///
/// A test for a changed tick must read only this prefix. The three scheduler columns move on
/// each lane at each tick:
///
/// - the acting one-hot follows the lane of the current turn,
/// - the change slot moves with it,
/// - the global stack bit counts the ticks of the musical step.
///
/// A comparison of the whole io thus marks each lane tick as changed. Then the changed-tick
/// loss weight and the `changed` populations of the frontier have no effect. These two are
/// about the musical content (onset, release, relocation, restrike, instrument change), and
/// all of it is in this prefix.
pub(super) fn content_width(config: &IoConfig) -> usize {
    config.io_dim() - config.stack_width() - config.acting_width() - config.change_bins()
}

/// The mask of the changed ticks, `[b, seq]`: `1.0` where the target is not equal to the
/// previous tick of the window, `0.0` on a hold. Tick 0 of a window counts as changed. It
/// has no previous tick to compare, and the detached state is least trained there.
///
/// Pass the [`content_width`] prefix, not the whole io. Then a change is a change of the
/// fingers, the restrikes or the instrument. Two users call this function: the changed-tick
/// loss weight (on the loss device) and the changed populations of the frontier (on the
/// inner backend). Thus the two definitions stay the same.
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

/// The JOINT correctness of each tick, split into its populations (see [`JointMetrics`]).
///
/// One mean over all ticks follows the larger population. Silence is frequent. Thus a model
/// that is correct on each silence but misses each (rare) note reads about 98%, while `on*`
/// is about 0. An empty population reads 1.0 (it has nothing to get wrong). Thus on a window
/// with only silence, only `silent` counts, and `active` does not stop the window.
///
/// `frontier_m` `[b, seq]` (`1.0` = counts) withholds ticks from the three **changed**
/// populations, which the curriculum reads. The function reports these ticks as `lead_in`.
/// See `frontier_mask_m` of [`regression_loss`] for the reason that the frontier does not
/// read the lead-in.
#[allow(clippy::too_many_arguments)]
pub(super) fn joint_metrics(
    notes_on_m: Tensor<3>,
    tgt_on_m: Tensor<3>,
    instr_ok: Tensor<2>,
    tgt_stack_m: Tensor<3>,
    // The changed mask of each tick, `[b, seq]` ([`changed_tick_mask`] of the content prefix
    // of the inner io).
    changed_m: Tensor<2>,
    valid_m: Option<Tensor<2>>,
    frontier_m: Option<Tensor<2>>,
    drum_mask_m: Option<Tensor<2>>,
    layout: loss::note_gate_key::KeyLayout,
) -> JointMetrics {
    let [batch_size, sequence_len, _] = tgt_stack_m.dims();
    let fingers = layout.fingers;
    let stack = tgt_stack_m.reshape([batch_size, sequence_len]); // the target stack bit
    let fingers_ok = loss::note_gate_key::all_correct_per_tick(
        notes_on_m,
        tgt_on_m.clone(),
        layout,
        drum_mask_m,
    );
    let active = loss::fingers::active_tick_mask(tgt_on_m, fingers); // 1.0 on note-bearing ticks
    let silent = active.clone().neg() + 1.; // 1.0 on all-rest ticks
    // Remove the tail fill from BOTH populations (`tick_weight` already masks the loss).
    // Thus the rates stay correct on a last window that the song does not fill.
    let (active, silent) = match &valid_m {
        Some(vm) => (active * vm.clone(), silent * vm.clone()),
        None => (active, silent),
    };
    // The SETTLED-tick mask. This code marks a tick as settled when the target stack bit of
    // the NEXT tick is 0. It also marks the last tick of the window as settled.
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
    // The CHANGED-tick populations. `changed` keeps only the ticks whose target is not equal
    // to the previous tick. There, a correct answer is real work, however much the model uses
    // the rim copy (the rim copy predicts each hold for free). A changed tick is `stacked` if
    // and only if it is in a stack of two or more ticks. That is, one of these is true:
    // - its own stack bit is 1 (a tick before the end of the stack).
    // - the bit of the previous tick is 1 (the settled tick of a stack).
    // The previous bit of tick 0 of a window is not known, so the code uses 0. `isolated` is
    // the complement.
    let changed_all = match &valid_m {
        Some(vm) => changed_m * vm.clone(),
        None => changed_m,
    };
    // The ticks that the caller withholds from the frontier (the lead-in). The function still
    // scores them, in their own series. Thus the frontier never reads targets that the model
    // cannot predict.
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
    // The masked mean over each population. An empty population gives 1.0. The `clamp_min(1)`
    // only guards the division of the unused `has == 0` branch. The closure also returns the
    // count. A caller then prints "--" or skips the 1.0, and the trend shows no false 100%.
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

/// The restrike output head: one sigmoid bit for each note-on finger ("the finger strikes its
/// key again now"). A masked BCE with a positive weight supervises it, over only the ACTIVE
/// fingers. The restrike bit has no meaning on a rest finger. The active mask of a finger is
/// `1 − (rest column)` of its note-on target. `restrike_pos_weight` works against a collapse
/// to all zeros, and the masked recall of the positives is the guard.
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
    // The active mask of the restrike LOSS (on the loss device, from the loss targets). The
    // weight of each tick goes into the mask. The loss is a weighted mean over `mask`, so the
    // normalization keeps the scale.
    let active_mask = {
        let f = config.note_on_fingers;
        let width = config.note_on_finger_width();
        let rest = targets_notes_on
            .reshape([batch_size, sequence_len, f, width])
            .narrow(3, 0, 1)
            .reshape([batch_size, sequence_len, f]); // 1.0 where the finger rests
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
    // The recall and specificity METRIC. All of it is plain: the plain copies of the logits
    // and the targets, and a plain active mask from the plain note-on target.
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

/// The stack-bit output head: one sigmoid bit for each tick (1 = more ticks of the stack
/// follow). The positives are rare: only the first `c − 1` ticks of a musical step of
/// `c ≥ 2` ticks. Thus a BCE with a positive weight works against a collapse to all zeros.
/// The unit uses the restrike functions with an all-ones mask, because the stack bit has a
/// meaning on each tick. The restrike mask keeps only the active fingers.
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

/// The instrument correctness of each tick under the chained argmax decode, `[b, seq]`.
/// Returns `(ok, group_ok, member_ok)`. `member_ok` is the member correctness masked to the
/// ticks that name a member (target group ≠ no instrument).
///
/// A `none` target is correct on the group alone. It has no member, and the io leaves that
/// segment zero. [`instrument_head`] returns `ok`, and [`regression_loss`] gives the same
/// tensor to [`joint_metrics`]. Thus the logged instrument accuracy and the frontier always
/// agree.
fn instrument_correct_per_tick(
    groups_m: Tensor<3>,
    tgt_group_m: Tensor<3>,
    members_m: Tensor<3>,
    tgt_member_m: Tensor<3>,
) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
    let [batch_size, sequence_len, _] = tgt_group_m.dims();
    let group_ok = loss::categorical::correct_per_tick(groups_m, tgt_group_m.clone());
    let member_ok = loss::categorical::correct_per_tick(members_m, tgt_member_m);
    // Group class 0 is "no instrument", so `1 − mass(class 0)` marks a real group.
    let has_member = (tgt_group_m.narrow(2, 0, 1).neg() + 1.).reshape([batch_size, sequence_len]);
    let ok = group_ok.clone()
        * (member_ok.clone() * has_member.clone() + (has_member.clone().neg() + 1.));
    (ok, group_ok, has_member * member_ok)
}

/// The chained instrument output heads: the group NLL plus the member NLL given the group,
/// and the joint argmax accuracy.
///
/// The member term is **masked to the ticks that have a member**. With no mask, the member
/// output head learns to predict member 0 under `none`. `none` is the most frequent state in
/// the corpus, because a lane that never sounds keeps it for the whole song.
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

    // The group NLL over each tick. The weight of each tick goes through the masked variant.
    // The mask is the weight, broadcast over the classes. Thus it is a weighted mean over the
    // ticks, equal to `nll_loss` at weight 1.0.
    let tick_w = tick_weight.unwrap_or_else(|| {
        Tensor::<3>::ones([batch_size, sequence_len, 1], &group_logits.device())
    });
    let group_term = loss::categorical::nll_loss_masked(
        group_logits,
        group_targets.clone(),
        tick_w.clone().expand([batch_size, sequence_len, groups]),
    );
    // The member NLL only where a member exists, multiplied into the same tick weight.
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

/// The **scheduler**: the acting lane of this tick, and its named slot.
///
/// Its acting output head is the only output head that does NOT work on each lane alone.
/// `acting` is one io column, but its 16 copies over the lanes are one categorical. At most
/// one lane moves at a tick, so the distribution has `LANES + 1` outcomes (each lane, or "no
/// lane moves"). If the unit read them as 16 independent bits, it would undo the
/// serialization of the lanes. A sampled tick could then move two lanes at once. A leak into
/// another lane could then occur next to a real change, and it would not have to replace it.
///
/// The 17th logit is a **constant `0`**, not a parameter. All lanes share the bias of
/// `lane_out` on the acting column, so the model can already move all 16 logits together. A
/// learnable reference would add the same degree of freedom a second time.
///
/// `change` is chained on the acting lane: `P(which lane) · P(which change slot | that lane)`.
/// Its loss is masked to the acting lane, as the member NLL is masked where the group is
/// `none`. A lane that does not move names no change slot, and its io leaves the segment
/// all-zero.
///
/// Both `logits`/`targets` pairs come in the **lane-folded** view (`batch = b · LANES`, in
/// batch-major order and then lane order, see [`super::fold_lanes`]). The acting term unfolds
/// them.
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

    // `[b·lanes, seq, 1] → [b, seq, lanes]`. Then add the 17th outcome, "no lane moves". Its
    // logit is a constant 0. Its target column is 1 when and only when no lane column is 1.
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

    // The weight of each TICK, for an output head that works on the tick: the mean over the
    // lanes of the lane-tick weights. The tail fill is zero on each lane, so the loss still
    // skips a tick of the tail fill fully.
    let tick_w = tick_weight.unwrap_or_else(|| Tensor::<3>::ones([rows, sequence_len, 1], &device));
    let acting_w = across(tick_w.clone()).mean_dim(2);
    let acting_term = loss::categorical::nll_loss_masked(
        acting_l17,
        acting_t17.clone(),
        acting_w.expand([batch, sequence_len, lanes + 1]),
    );
    // The change slot, only where a lane moves.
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
    // The `none` class is the majority (most musical steps change nothing), so the rate over
    // all ticks tells little by itself. Thus the unit also scores the ticks in which a lane
    // moves.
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

/// The loss and the metrics of one batch of **lane ticks**, `[batch, sequence, io_dim]`.
/// Call it on the lane-folded view ([`super::fold_lanes`]), so `batch = b · 16`.
///
/// `targets_io` is the hard 0/1 io of the predicted ticks. `logits` is the output of the
/// model for the same ticks. The first part of the function makes what all output heads
/// share:
///
/// - the 7-way io split ([`IoConfig::split`]) for the loss terms: the logits (autodiff in
///   training) beside the plain targets,
/// - the same split of the plain `_m` copies, for the metrics,
/// - the weight of each lane tick.
///
/// Then each output head is one unit function, and the weighted total comes at the end.
///
/// - `valid_mask` `[b, seq, 1]`: `1.0` on a real tick, `0.0` on a tick of the tail fill of a
///   window. It goes into the tick weight (no output head reads the tail fill) **and** into
///   the frontier populations. `None` ⇒ each tick is valid.
/// - `loss_weight` `[b, seq, 1]`: an optional extra non-negative weight for each lane tick
///   (`active_channel_loss_weight` of the trainer). It applies to the loss only. The metrics stay
///   unweighted, so that they stay readable rates.
/// - `collection_m` `[b, seq, 12]`: the pitch-class masks of the settled collection, for the
///   in-mask metric. They are already on the INNER backend. They are a metric only
///   (ADR-0008): they never condition the model and never go into the loss.
/// - `frontier_mask_m` `[b, seq, 1]`: `1.0` on the ticks that the frontier reads, `0.0` on
///   the ticks that the function withholds from the three **changed** populations and
///   reports as `lead_in`. It is a **metric only, on the INNER backend**, as `collection_m`
///   is. The reason is the same: it decides what a rate *means*, never what the model
///   learns.
///
///   Its one caller withholds the **lead-in**, where each lane first names its instrument.
///   Under [`LaneOrder::Random`](crate::song::corpus::LaneOrder::Random), each parse draws a
///   new lane for each channel. Thus each epoch, these targets are a new draw from the
///   instruments of the song. The model cannot predict them, and this is not a failure of
///   the model.
///
///   A lane settles its lead-in tick with its stack bit still set. Thus almost all
///   of these ticks go into `changed_stacked` (but lane 0 settles at tick 0 and goes into
///   `changed_isolated`). They keep both rates below `frontier_threshold`.
///
///   The curriculum
///   sets the window cap of each epoch back to 1, and each window 0 holds the whole lead-in.
///   Thus a frontier that reads these ticks stops each song at window 0 (ADR-0011). The LOSS
///   keeps their full weight, because to learn the distribution of the instruments is real
///   work. Only the frontier does not read them.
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

    // In training the logits are autodiff. On a plain model (`model.valid()`, or a model on a
    // plain device) all of this is plain. Metrics are gradient-free work, so they run on plain
    // copies. An untracked op on autodiff still records a graph step that only a backward
    // frees. The function unwraps each forward tensor ONE time (`inner()`, which leaves a
    // plain tensor as it is), and each metric comes from the `_m` copies.
    // The test for a changed tick reads only the musical content (see `content_width`).
    let content_w = content_width(config);

    // The targets of the LOSS are plain constants (the caller builds the constants of a
    // window plain). Thus a loss term that mixes them with the autodiff logits treats them
    // as constants.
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

    // The **changed-tick weight** `[b, seq, 1]`. A changed tick weighs
    // `changed_tick_loss_weight`, and a hold weighs 1.0. Most ticks are holds, and the rim copy
    // predicts them for free. Thus this weight puts the gradient back on the rare changes. It
    // is a constant of the loss only, made from the targets.
    let changed_tick_weight: Option<Tensor<3>> = (config.changed_tick_loss_weight != 1.0).then(|| {
        let changed = changed_tick_mask(targets_io.clone().narrow(2, 0, content_w)); // [b, seq]
        let w = changed * (config.changed_tick_loss_weight - 1.) + 1.;
        san(&w);
        w.reshape([batch_size, sequence_len, 1])
    });
    // Multiply in the validity mask of the tail fill and the extra weight of the caller. Both
    // are constants of the loss only (as the targets are).
    let tick_weight: Option<Tensor<3>> = [changed_tick_weight, valid_mask.clone(), loss_weight]
        .into_iter()
        .flatten()
        .reduce(|a, b| a * b);
    // A plain `[b, seq]` copy of the validity mask, for the frontier populations.
    let valid_m: Option<Tensor<2>> =
        valid_mask.map(|v| v.inner().reshape([batch_size, sequence_len]));
    // It is already plain (a metric only, as `collection_m` is).
    let frontier_m: Option<Tensor<2>> =
        frontier_mask_m.map(|f| f.reshape([batch_size, sequence_len]));

    // The drum-lane flag, two times: the constant of the loss terms, and the plain copy of
    // the metrics.
    let drum_mask_m = drum_mask.clone().map(|d| d.inner());

    // The plain copies of ALL metrics. The function unwraps each forward tensor one time,
    // and then splits it.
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
    // The plain changed mask of the changed joint populations. It uses the same function as
    // the loss weight, on the metric copy. The function always computes it, because the
    // metric also exists at `changed_tick_loss_weight` 1.0.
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
        // The same tensor that the instrument unit scores itself with. Thus the frontier and
        // the `instrument/acc` chart always agree.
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

    // The total loss. The output heads log their unweighted terms, and the weights apply
    // here. The scheduler applies its own two weights, because it adds two terms.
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
