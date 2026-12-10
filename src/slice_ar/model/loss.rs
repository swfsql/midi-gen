//! Exact unweighted negative log-likelihood loss and per-head metrics for [`super::SliceAr`].
//!
//! Each output head computes `log_softmax` in `f32` for `dev-f16` stability.
//! All metric tensors live on the inner backend as `f32` scalars so the trainer reads them in
//! one [`burn::tensor::Transaction`].

use super::batch::DecoderTargets;
use crate::song::slice::EventKind;
use crate::utils::sanity::sanity as san;
use burn::prelude::*;
use burn::tensor::DType;

/// Raw logits from the delta head and the factored intra-slice decoder heads.
///
/// Shape suffixes: `b` batch, `m` slices, `n = b * m`, `l = max_events + 1`.
pub struct SliceLogits {
    /// Delta-time logits, `[b, m, DELTA_BINS]`.
    pub delta_bmc: Tensor<3>,
    /// Event kind logits, `[n, l, EVENT_KIND_BINS]`.
    pub kind_nlc: Tensor<3>,
    /// Melodic instrument logits, `[n, l, NUM_MELODIC_INSTRUMENTS]`.
    pub instr_nlc: Tensor<3>,
    /// Melodic pitch logits conditioned on instrument, `[n, l, PITCH_BINS]`.
    pub pitch_nlc: Tensor<3>,
    /// Melodic duration logits conditioned on instrument and pitch, `[n, l, DURATION_BINS]`.
    pub dur_nlc: Tensor<3>,
    /// Drum key logits, `[n, l, NUM_DRUM_KEYS]`.
    pub drum_nlc: Tensor<3>,
    /// Drum duration logits conditioned on drum key, `[n, l, DURATION_BINS]`.
    pub drum_dur_nlc: Tensor<3>,
    /// Tempo bin logits, `[n, l, TEMPO_BINS]`.
    pub tempo_nlc: Tensor<3>,
    /// Drum kit logits, `[n, l, NUM_DRUM_KITS]`.
    pub kit_nlc: Tensor<3>,
}

/// Logged metrics for one categorical output head, all plain `f32` `[1]` tensors.
pub struct HeadMetrics {
    /// Mean NLL over the supervised population of this head.
    pub nll: Tensor<1>,
    /// Argmax accuracy over the supervised population of this head.
    pub acc: Tensor<1>,
    /// Number of supervised positions in this batch (`0` means skip logging).
    pub count: Tensor<1>,
}

/// Total loss and per-head diagnostic metrics for one forward pass.
pub struct SliceLossOutput {
    /// Total exact NLL per valid decoder slot. Autodiff in training, feeds `.backward()`.
    pub loss: Tensor<1>,
    /// Total exact NLL divided by the number of valid slices (plain `f32`).
    pub nll_per_slice: Tensor<1>,
    /// Total exact NLL divided by the number of melodic and drum notes (plain `f32`).
    pub nll_per_note: Tensor<1>,
    /// Number of valid slices in the batch (plain `f32`).
    pub slice_count: Tensor<1>,
    /// Number of melodic and drum notes in the batch (plain `f32`).
    pub note_count: Tensor<1>,
    /// Delta-time head metrics.
    pub delta: HeadMetrics,
    /// Event-kind head metrics.
    pub kind: HeadMetrics,
    /// Melodic instrument head metrics.
    pub instr: HeadMetrics,
    /// Melodic pitch head metrics.
    pub pitch: HeadMetrics,
    /// Melodic duration head metrics.
    pub dur: HeadMetrics,
    /// Drum key head metrics.
    pub drum: HeadMetrics,
    /// Drum duration head metrics.
    pub drum_dur: HeadMetrics,
    /// Tempo head metrics.
    pub tempo: HeadMetrics,
    /// Drum kit head metrics.
    pub kit: HeadMetrics,
}

/// Masked categorical NLL sum (autodiff `f32`) plus plain `(nll_mean, acc, count)`.
fn head_nll_sum(
    logits_nc: Tensor<2>,
    targets_n: Tensor<1, Int>,
    mask_n: Tensor<1>,
) -> (Tensor<1>, HeadMetrics) {
    let [n, _c] = logits_nc.dims();
    assert_eq!([n], targets_n.dims());
    assert_eq!([n], mask_n.dims());

    let logits_f32 = logits_nc.cast(DType::F32);
    let log_probs_nc = burn::tensor::activation::log_softmax(logits_f32.clone(), 1);
    let idx_n1 = targets_n.clone().reshape([n, 1]);
    let nll_n = log_probs_nc.gather(1, idx_n1).reshape([n]).neg();

    let mask_f32 = mask_n.cast(DType::F32);
    let nll_sum = (nll_n * mask_f32.clone()).sum();

    // Plain metrics on the inner backend.
    let mask_m = mask_f32.inner();
    let count_m = mask_m.clone().sum();
    let denom_m = count_m.clone().clamp_min(1.0);
    let nll_m = nll_sum.clone().inner() / denom_m.clone();

    let pred_n = logits_f32.inner().argmax(1).reshape([n]);
    let ok_n = pred_n
        .equal(targets_n.inner())
        .float()
        .cast(DType::F32);
    let acc_m = (ok_n * mask_m).sum() / denom_m;

    let metrics = HeadMetrics {
        nll: nll_m,
        acc: acc_m,
        count: count_m,
    };
    (nll_sum, metrics)
}

/// Compute the exact unweighted NLL loss and per-head metrics from [`SliceLogits`].
pub fn slice_loss(logits: SliceLogits, targets: &DecoderTargets) -> SliceLossOutput {
    let [b, m, delta_c] = logits.delta_bmc.dims();
    let [n, l, kind_c] = logits.kind_nlc.dims();
    assert_eq!(b * m, n);
    let orig_dt = logits.delta_bmc.dtype();
    san(&logits.delta_bmc);
    san(&logits.kind_nlc);

    let nl = n * l;

    // Delta-time head over valid slices.
    let slice_mask_n = targets
        .slice_valid_bm
        .clone()
        .float()
        .cast(DType::F32)
        .reshape([n]);
    let (delta_sum, delta) = head_nll_sum(
        logits.delta_bmc.reshape([n, delta_c]),
        targets.delta_bm.clone().reshape([n]),
        slice_mask_n.clone(),
    );

    // Event-kind head over valid decoder slots (real events plus one End slot per slice).
    let slot_valid_nl = targets.slot_valid_bml.clone().reshape([nl]);
    let slot_mask_nl = slot_valid_nl.clone().float().cast(DType::F32);
    let kind_t_nl = targets.kind_bml.clone().reshape([nl]);
    let (kind_sum, kind) = head_nll_sum(
        logits.kind_nlc.reshape([nl, kind_c]),
        kind_t_nl.clone(),
        slot_mask_nl.clone(),
    );

    // Per-kind payload masks: active only on valid slots whose target kind matches.
    let kind_mask = |k: EventKind| -> Tensor<1> {
        kind_t_nl
            .clone()
            .equal_elem(k as i64)
            .bool_and(slot_valid_nl.clone())
            .float()
            .cast(DType::F32)
    };
    let mel_mask = kind_mask(EventKind::Melodic);
    let drum_mask = kind_mask(EventKind::Drum);
    let tempo_mask = kind_mask(EventKind::Tempo);
    let kit_mask = kind_mask(EventKind::DrumKit);

    let instr_c = logits.instr_nlc.dims()[2];
    let pitch_c = logits.pitch_nlc.dims()[2];
    let dur_c = logits.dur_nlc.dims()[2];
    let drum_c = logits.drum_nlc.dims()[2];
    let tempo_c = logits.tempo_nlc.dims()[2];
    let kit_c = logits.kit_nlc.dims()[2];

    let (instr_sum, instr) = head_nll_sum(
        logits.instr_nlc.reshape([nl, instr_c]),
        targets.instr_bml.clone().reshape([nl]),
        mel_mask.clone(),
    );
    let (pitch_sum, pitch) = head_nll_sum(
        logits.pitch_nlc.reshape([nl, pitch_c]),
        targets.pitch_bml.clone().reshape([nl]),
        mel_mask.clone(),
    );
    let (dur_sum, dur) = head_nll_sum(
        logits.dur_nlc.reshape([nl, dur_c]),
        targets.dur_bml.clone().reshape([nl]),
        mel_mask.clone(),
    );
    let (drum_sum, drum) = head_nll_sum(
        logits.drum_nlc.reshape([nl, drum_c]),
        targets.drum_bml.clone().reshape([nl]),
        drum_mask.clone(),
    );
    let (drum_dur_sum, drum_dur) = head_nll_sum(
        logits.drum_dur_nlc.reshape([nl, dur_c]),
        targets.dur_bml.clone().reshape([nl]),
        drum_mask.clone(),
    );
    let (tempo_sum, tempo) = head_nll_sum(
        logits.tempo_nlc.reshape([nl, tempo_c]),
        targets.tempo_bml.clone().reshape([nl]),
        tempo_mask,
    );
    let (kit_sum, kit) = head_nll_sum(
        logits.kit_nlc.reshape([nl, kit_c]),
        targets.kit_bml.clone().reshape([nl]),
        kit_mask,
    );

    let total_sum = delta_sum
        + kind_sum
        + instr_sum
        + pitch_sum
        + dur_sum
        + drum_sum
        + drum_dur_sum
        + tempo_sum
        + kit_sum;

    // Normalize the exact joint NLL by the number of valid decoder slots.
    let slot_count_f32 = slot_mask_nl.inner().sum();
    let slice_count_f32 = slice_mask_n.inner().sum();
    let note_count_f32 = (mel_mask.inner() + drum_mask.inner()).sum();

    let loss = (total_sum.clone() / slot_count_f32.clone().clamp_min(1.0)).cast(orig_dt);
    san(&loss);

    let total_m = total_sum.inner();
    let nll_per_slice = total_m.clone() / slice_count_f32.clone().clamp_min(1.0);
    let nll_per_note = total_m / note_count_f32.clone().clamp_min(1.0);

    SliceLossOutput {
        loss,
        nll_per_slice,
        nll_per_note,
        slice_count: slice_count_f32,
        note_count: note_count_f32,
        delta,
        kind,
        instr,
        pitch,
        dur,
        drum,
        drum_dur,
        tempo,
        kit,
    }
}
