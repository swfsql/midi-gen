use burn::prelude::*;
use burn_mamba::utils::div_eps;

pub mod binary_cross_entropy {
    use super::*;

    /// Binary cross-entropy loss for classification (negative log-likelihood for binomial).
    ///
    /// The `logits` get sigmoid-mapped by this function. The `targets` must be already either 0 or 1.
    /// All dimensions are assumed to be batches.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, instances]`
    ///   - targets `[batch_size, sequence, instances]`
    ///   - output `[1]`
    pub fn bce_loss(logits: Tensor<3>, targets: Tensor<3>) -> Tensor<1> {
        let [batch_size, sequence, instances] = logits.dims();
        assert_eq!([batch_size, sequence, instances], targets.dims());

        let bce_loss =
            (targets.neg() + 1.) * logits.clone() - burn::tensor::activation::log_sigmoid(logits);
        let bce_loss = (bce_loss).sum() / (batch_size * sequence * instances) as f32;
        assert_eq!([1], bce_loss.dims());
        bce_loss
    }

    /// Binary cross-entropy loss for classification (negative log-likelihood for binomial).
    ///
    /// The `logits` get sigmoid-mapped by this function. The `targets` must be already either 0 or 1.
    /// All dimensions are assumed to be batches.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, instances]`
    ///   - targets `[batch_size, sequence, instances]`
    ///   - loss_mask `[batch_size, sequence, instances]`
    ///   - output `[1]`
    pub fn bce_loss_masked(
        logits: Tensor<3>,
        targets: Tensor<3>,
        loss_mask: Tensor<3>,
    ) -> Tensor<1> {
        let [batch_size, sequence, instances] = logits.dims();
        assert_eq!([batch_size, sequence, instances], targets.dims());
        assert_eq!([batch_size, sequence, instances], loss_mask.dims());

        let bce_loss =
            (targets.neg() + 1.) * logits.clone() - burn::tensor::activation::log_sigmoid(logits);
        let dtype = loss_mask.dtype();
        let bce_loss = (bce_loss * loss_mask.clone()).sum() / (loss_mask.sum() + div_eps(dtype));
        assert_eq!([1], bce_loss.dims());

        bce_loss
    }

    /// The baseline entropy (or expected nll) from a random guess given an analyzed model.
    pub fn rangom_guess_bce(neg_entropy: f32) -> f32 {
        neg_entropy
    }

    /// The minimum entropy (or expected nll) from a perfect or best prediction of the target.
    ///
    /// In the bce loss, this is when the prediction logit is -∞ for a target of 0, or +∞ for a target of 1.
    pub const fn best_bce() -> f32 {
        0.
    }

    /// Ad-hoc accuracy.
    ///
    /// This can be negative, but not >+100%.
    ///
    /// * +100% means it is the best possible prediction.
    /// * 0% means it is equivalent to a good random guess over an IID data.
    pub fn acc(bce: f32, neg_entropy: f32) -> f32 {
        let best = best_bce();
        let guess = rangom_guess_bce(neg_entropy);
        1. - (bce - best) / (guess - best)
    }

    /// Binary cross-entropy accuracy for classification.
    ///
    /// The `logits` get sigmoid-mapped by this function. The `targets` must be already either 0 or 1.
    /// All dimensions are assumed to be batches.
    ///
    /// The result can be in between 0 and 100%.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, instances]`
    ///   - targets `[batch_size, sequence, instances]`
    ///   - output `[1]`
    pub fn acc_target(logits: Tensor<3>, targets: Tensor<3>) -> Tensor<1> {
        let [batch_size, sequence, instances] = logits.dims();
        assert_eq!([batch_size, sequence, instances], targets.dims());

        let prediction = burn::tensor::activation::log_sigmoid(logits).exp();

        let bce_acc =
            (prediction.clone() * targets.clone()) + (prediction.neg() + 1.) * (targets.neg() + 1.);
        let bce_acc = bce_acc.sum() / (batch_size * sequence * instances) as f32;
        assert_eq!([1], bce_acc.dims());
        bce_acc
    }
}

pub mod categorical {
    use super::*;

    /// Cross-entropy loss for classification (negative log-likelihood for multinomial).
    ///
    /// The `logits` gets normalized by this function. The `targets` must be already one-hot encoded.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, classes]`
    ///   - targets `[batch_size, sequence, classes]`
    ///   - output `[1]`
    pub fn nll_loss(logits: Tensor<3>, targets: Tensor<3>) -> Tensor<1> {
        let [batch_size, sequence, classes] = logits.dims();
        assert_eq!([batch_size, sequence, classes], targets.dims());

        // let logits_sum_avg = logits.clone().sum() / (batch_size * sequence) as f32;
        // let target_sum = targets.clone().sum() / (batch_size * sequence) as f32;
        // log::info!(
        //     "target_sum_avg: {}",
        //     target_sum.into_scalar::<f32>().to_f32()
        // );
        // log::info!(
        //     "logits_sum_avg sum avg: {}",
        //     logits_sum_avg.into_scalar::<f32>().to_f32()
        // );

        let logs_probabilities = burn::tensor::activation::log_softmax(logits, 2);
        let nll = -(targets * logs_probabilities).sum_dim(2);
        assert_eq!([batch_size, sequence, 1], nll.dims());
        let nll = nll.sum() * classes as f32 / (batch_size * sequence * classes) as f32;
        assert_eq!([1], nll.dims());

        nll
    }
    /// Cross-entropy loss for classification (negative log-likelihood for multinomial).
    ///
    /// The `logits` gets normalized by this function. The `targets` must be already one-hot encoded.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, classes]`
    ///   - targets `[batch_size, sequence, classes]`
    ///   - loss_mask `[batch_size, sequence, classes]`
    ///   - output `[1]`
    pub fn nll_loss_masked(
        logits: Tensor<3>,
        targets: Tensor<3>,
        loss_mask: Tensor<3>,
    ) -> Tensor<1> {
        let [batch_size, sequence, classes] = logits.dims();
        assert_eq!([batch_size, sequence, classes], targets.dims());
        assert_eq!([batch_size, sequence, classes], loss_mask.dims());

        let logs_probabilities = burn::tensor::activation::log_softmax(logits, 2);
        let nll = -(targets * logs_probabilities * loss_mask.clone()).sum_dim(2);
        assert_eq!([batch_size, sequence, 1], nll.dims());
        let dtype = loss_mask.dtype();
        let nll = nll.sum() * classes as f32 / (loss_mask.sum() + div_eps(dtype));
        assert_eq!([1], nll.dims());

        nll
    }

    /// The baseline entropy (or expected nll) from a random guess given an analyzed model.
    pub fn rangom_guess_nll(neg_entropy: f32) -> f32 {
        neg_entropy
    }

    /// The minimum entropy (or expected nll) from a perfect or best prediction of the target.
    ///
    /// In the nll loss, this is when the prediction is -∞ for the classes other than the correct one,
    /// making the log_softmax result in 0.
    pub const fn best_nll() -> f32 {
        0.
    }

    /// Ad-hoc accuracy.
    ///
    /// This can be negative, but not >+100%.
    ///
    /// * +100% means it is the best possible prediction.
    /// * 0% means it is equivalent to a good random guess over an IID data.
    pub fn acc(nll: f32, neg_entropy: f32) -> f32 {
        let best = best_nll();
        let guess = rangom_guess_nll(neg_entropy);
        1. - (nll - best) / (guess - best)
    }

    /// Cross-entropy accuracy for classification.
    ///
    /// The `logits` gets normalized by this function. The `targets` must be already one-hot encoded.
    ///
    /// The result can be in between 0 and 100%.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, classes]`
    ///   - targets `[batch_size, sequence, classes]`
    ///   - output `[1]`
    pub fn acc_target(logits: Tensor<3>, targets: Tensor<3>) -> Tensor<1> {
        let [batch_size, sequence, classes] = logits.dims();
        assert_eq!([batch_size, sequence, classes], targets.dims());

        let logs_probabilities = burn::tensor::activation::log_softmax(logits, 2);
        let acc = (targets * logs_probabilities.exp()).sum_dim(2);
        assert_eq!([batch_size, sequence, 1], acc.dims());
        let acc = acc.sum() * classes as f32 / (batch_size * sequence * classes) as f32;
        assert_eq!([1], acc.dims());

        acc
    }

    /// Per-position **hard** (argmax) correctness mask: `1.0` where the prediction's
    /// argmax class equals the target's argmax class, else `0.0`. Unlike the soft
    /// [`acc_target`] (which reads `E[p(true class)]`), this is the exact match the
    /// greedy decode actually emits — used to compose per-tick joint correctness
    /// across heads (see [`gate_key::all_correct_per_tick`]).
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, classes]`
    ///   - targets `[batch_size, sequence, classes]`
    ///   - output `[batch_size, sequence]`
    pub fn correct_per_tick(logits: Tensor<3>, targets: Tensor<3>) -> Tensor<2> {
        let [batch_size, sequence, _classes] = logits.dims();
        let pred = logits.argmax(2); // [b, seq, 1]
        let tgt = targets.argmax(2); // [b, seq, 1]
        pred.equal(tgt).float().reshape([batch_size, sequence])
    }
}

/// Per-finger categorical loss/accuracy for the polyphonic note-on head.
///
/// The note-on segment is laid out as `fingers` consecutive one-hot blocks of
/// `classes` each (see `auto_encoder::note_sequence::sorted_finger_slots`). Each
/// finger is an independent categorical, so these just reshape the segment to
/// `[batch, sequence * fingers, classes]` and reuse [`categorical`].
pub mod fingers {
    use super::*;
    /// Reshape a `[batch, sequence, fingers * classes]` finger segment into
    /// `[batch, sequence * fingers, classes]` (finger-major, contiguity preserved).
    /// Shared with the [`super::gate_key`] submodule (the gate×key reinterpretation
    /// of this same per-finger segment).
    pub fn split_fingers(x: Tensor<3>, fingers: usize) -> Tensor<3> {
        let [batch, sequence, width] = x.dims();
        assert_eq!(
            width % fingers,
            0,
            "finger segment width {width} not divisible by fingers {fingers}"
        );
        let classes = width / fingers;
        x.reshape([batch, sequence * fingers, classes])
    }

    /// Per-tick **active** mask: `1.0` at a (batch, tick) where at least one finger's
    /// *target* is a real key (non-rest, class ≠ 0), else `0.0` (an all-rest / silent
    /// tick). Used to split the per-tick joint correctness ([`all_correct_per_tick`])
    /// into its **note-bearing** and **silent** populations and gate on the worse of
    /// the two. Over *all* ticks the joint rate is dominated by whichever population is
    /// larger: a model that nails abundant silence reads high while missing every
    /// (rare) note (false PASS on missed notes), and inversely a noisy-silence model
    /// can be dragged down only because silence is plentiful — neither population alone
    /// is a faithful gate. Conditioning on each separately catches both **bad silence**
    /// (noisy rest ticks, the F-way accumulation) *and* **missed notes** (low `on*`).
    ///
    /// # Shapes
    ///   - targets `[batch_size, sequence, fingers * classes]`
    ///   - output `[batch_size, sequence]`
    pub fn active_tick_mask(targets: Tensor<3>, fingers: usize) -> Tensor<2> {
        let targets = split_fingers(targets, fingers); // [b, seq*fingers, classes]
        let [batch_size, rows, _classes] = targets.dims();
        let sequence = rows / fingers;
        // targets are one-hot with rest at class 0, so the class-0 mass is exactly the
        // rest indicator; `1 − rest` flags a finger sounding a real key.
        let rest = targets.narrow(2, 0, 1); // [b, rows, 1], 1.0 when target == rest
        let active = (rest.neg() + 1.).reshape([batch_size, sequence, fingers]);
        // ≥1 active finger ⇒ the tick bears a note. (Like all the joint helpers this is a
        // gradient-free metric; callers pass inner-backend tensors — stripped once via
        // `crate::utils::strip_if` — so every op here runs off the autodiff device.)
        active
            .sum_dim(2)
            .reshape([batch_size, sequence])
            .greater_elem(0.5)
            .float()
    }
}

/// **Gate×key** reinterpretation of the per-finger note-on head (Ladder-A · Step A).
///
/// The note-on segment stays `fingers × classes` wide (`classes = 129`), but each
/// finger's `classes` logits are read as `[gate_logit(1) , key_logits(128)]` instead of
/// one softmax over `{rest, key0..key127}`. The gate is a **sigmoid** ("this finger is
/// on"); the keys are a **128-way softmax** over `key0..key127` ("which key"), supervised
/// only where the finger is active. The represented per-finger distribution is
/// `P(rest)=1−σ(g)`, `P(key j)=σ(g)·softmax₁₂₈(key)[j]` — the same family as the old
/// 129-softmax, just split so "is it on?" and "which key?" decouple into two loss terms /
/// two weights and the key head trains undiluted by the ~95% rest slots.
///
/// Targets are the existing 129-wide one-hot per finger (rest = class 0): the **gate
/// target** is the active indicator `1 − class0` and the **key target** is the class
/// `1..128` mass (all-zero, hence masked out, on rest fingers). Reuses
/// [`fingers::split_fingers`] (finger-major reshape) and [`fingers::active_tick_mask`]
/// (targets-only, unchanged). All metrics here are gradient-free: callers pass inner-backend
/// tensors (stripped once via `crate::utils::strip_if`), so nothing here touches autodiff.
pub mod gate_key {
    use super::*;

    /// Split a finger-major `[b, rows, classes]` tensor into `(gate_logit [b,rows,1],
    /// key_logits [b,rows,128])` — `classes = 1 + 128`.
    fn gate_keys(x: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        let [_b, _rows, classes] = x.dims();
        let keys = classes - 1;
        (x.clone().narrow(2, 0, 1), x.narrow(2, 1, keys))
    }

    /// Combined per-finger note loss: a positive-weighted **gate BCE** over *all* fingers
    /// plus a **masked key NLL** over the active fingers, scaled by `key_loss_weight`.
    ///
    /// - gate BCE: target = active indicator (1 on sounding fingers, 0 on rest); per-finger
    ///   weight `gate_pos_weight` on the rare active positives, `1.0` on rest — fights the
    ///   rest-dominated all-off collapse, exactly like the restrike head's `pos_weight`.
    ///   `gate_pos_weight == 1.0` is a plain gate BCE.
    /// - key NLL: per-finger categorical NLL over the 128 key logits, normalized over the
    ///   active fingers only (rest fingers contribute nothing). `key_loss_weight == 1.0`
    ///   weights it equally with the gate.
    ///
    /// At `gate_pos_weight == key_loss_weight == 1.0` the sum equals the (unit-weight)
    /// 129-way per-finger NLL term-for-term.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, fingers * classes]`
    ///   - targets `[batch_size, sequence, fingers * classes]`
    ///   - output `[1]`
    pub fn loss(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
        gate_pos_weight: f32,
        key_loss_weight: f32,
    ) -> Tensor<1> {
        let logits = fingers::split_fingers(logits, fingers); // [b, rows, classes]
        let targets = fingers::split_fingers(targets, fingers);
        let (gate_logit, key_logits) = gate_keys(logits);
        let rest = targets.clone().narrow(2, 0, 1); // [b, rows, 1], 1.0 on rest
        let active = rest.neg() + 1.; // 1.0 on active fingers
        let (_, key_target) = gate_keys(targets); // [b, rows, 128], zero on rest rows

        // gate BCE (positive = active). `(1−z)·logit − log σ(logit)` (see `restrike`).
        let bce = (active.clone().neg() + 1.) * gate_logit.clone()
            - burn::tensor::activation::log_sigmoid(gate_logit);
        let gate_weight = active.clone() * (gate_pos_weight - 1.) + 1.; // active→pw, rest→1
        let dtype = gate_weight.dtype();
        let gate_loss = (bce * gate_weight.clone()).sum() / (gate_weight.sum() + div_eps(dtype));

        // masked key NLL over active fingers (key_target is zero on rest rows, so only the
        // normalization by the active count differs from a sum).
        let key_log_probs = burn::tensor::activation::log_softmax(key_logits, 2);
        let key_nll_row = -(key_target * key_log_probs).sum_dim(2); // [b, rows, 1]
        let active_count = active.clone().sum();
        let key_loss = (key_nll_row * active).sum() / (active_count + div_eps(dtype));

        let total = gate_loss + key_loss * key_loss_weight;
        assert_eq!([1], total.dims());
        total
    }

    /// `on*`: the **key head's** confidence on the true key, averaged over the **active**
    /// fingers — `E[softmax₁₂₈(true key)]`. Undiluted by the gate / rest slots (the whole
    /// point of the split). Returns `(acc, active_count)`; `count == 0` ⇒ skip logging.
    ///
    /// # Shapes
    ///   - logits / targets `[batch_size, sequence, fingers * classes]`
    pub fn key_acc_active(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
    ) -> (Tensor<1>, Tensor<1>) {
        let logits = fingers::split_fingers(logits, fingers);
        let targets = fingers::split_fingers(targets, fingers);
        let (_, key_logits) = gate_keys(logits);
        let rest = targets.clone().narrow(2, 0, 1);
        let active = rest.neg() + 1.; // [b, rows, 1]
        let (_, key_target) = gate_keys(targets);
        let probs = burn::tensor::activation::log_softmax(key_logits, 2).exp();
        let row_acc = (key_target * probs).sum_dim(2); // [b, rows, 1], 0 on rest rows
        let count = active.clone().sum();
        let dtype = active.dtype();
        let acc = (row_acc * active).sum() / (count.clone() + div_eps(dtype));
        (acc, count)
    }

    /// Gate **recall**: `E[σ(gate)]` over the **active** fingers (did the gate fire for the
    /// fingers that should sound). The omission-detection signal — low recall is missed
    /// notes (it directly drags the joint `act` half). Returns `(recall, active_count)`;
    /// `count == 0` ⇒ skip logging.
    ///
    /// # Shapes
    ///   - logits / targets `[batch_size, sequence, fingers * classes]`
    pub fn gate_recall(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
    ) -> (Tensor<1>, Tensor<1>) {
        let logits = fingers::split_fingers(logits, fingers);
        let targets = fingers::split_fingers(targets, fingers);
        let (gate_logit, _) = gate_keys(logits);
        let rest = targets.narrow(2, 0, 1);
        let active = rest.neg() + 1.; // [b, rows, 1]
        let p = burn::tensor::activation::sigmoid(gate_logit);
        let count = active.clone().sum();
        let dtype = active.dtype();
        let recall = (p * active).sum() / (count.clone() + div_eps(dtype));
        (recall, count)
    }

    /// `sil*`: gate **specificity** — `E[1 − σ(gate)]` over the **rest** fingers (gate
    /// correctly off on silence). Replaces the old rest-finger softmax accuracy (the same
    /// quantity, now read straight off the gate). Returns `(spec, rest_count)`;
    /// `count == 0` ⇒ skip logging.
    ///
    /// # Shapes
    ///   - logits / targets `[batch_size, sequence, fingers * classes]`
    pub fn gate_specificity(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
    ) -> (Tensor<1>, Tensor<1>) {
        let logits = fingers::split_fingers(logits, fingers);
        let targets = fingers::split_fingers(targets, fingers);
        let (gate_logit, _) = gate_keys(logits);
        let rest = targets.narrow(2, 0, 1); // [b, rows, 1], 1.0 on rest
        let p = burn::tensor::activation::sigmoid(gate_logit);
        let count = rest.clone().sum();
        let dtype = rest.dtype();
        let spec = ((p.neg() + 1.) * rest).sum() / (count.clone() + div_eps(dtype));
        (spec, count)
    }

    /// Per-tick **joint** (all-fingers) hard correctness under the **gate+key argmax
    /// decode** — the analog of the old `fingers::all_correct_per_tick`, recomputed for the
    /// split. Per finger the greedy decode emits `rest` when `σ(gate) < 0.5` (i.e.
    /// `gate ≤ 0`) else `key = argmax(key_logits)`; a finger is correct iff that symbol
    /// matches the target (both rest, or both on with the same key). `1.0` at a (batch,
    /// tick) only when *every* finger is correct. Compose with
    /// [`categorical::correct_per_tick`] on the instrument for the frontier gate metric.
    ///
    /// # Shapes
    ///   - logits / targets `[batch_size, sequence, fingers * classes]`
    ///   - output `[batch_size, sequence]`
    pub fn all_correct_per_tick(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
    ) -> Tensor<2> {
        let logits = fingers::split_fingers(logits, fingers); // [b, rows, classes]
        let targets = fingers::split_fingers(targets, fingers);
        let [batch_size, rows, _classes] = logits.dims();
        let sequence = rows / fingers;
        let (gate_logit, key_logits) = gate_keys(logits);
        // Encode each finger's decoded SYMBOL as one number: `0` = rest, else `key + 1`
        // (1..=128). Predicted on iff σ(gate) ≥ 0.5 ⇔ gate ≥ 0; predicted key = argmax over
        // the 128 keys. Computing each side's symbol keeps every op within one source's
        // backend (no cross-backend mix), and a single per-finger `.equal()` then folds gate
        // + key + rest into one comparison.
        let pred_on = gate_logit.greater_equal_elem(0.0).float(); // [b, rows, 1]
        let pred_key = key_logits.argmax(2).float(); // [b, rows, 1], 0..127
        let pred_symbol = pred_on * (pred_key + 1.); // on→key+1, off→0
        let (tgt_rest, tgt_keys) = gate_keys(targets);
        let tgt_active = tgt_rest.neg() + 1.; // 1.0 on active
        let tgt_key = tgt_keys.argmax(2).float(); // [b, rows, 1], 0..127 (junk on rest rows)
        let tgt_symbol = tgt_active * (tgt_key + 1.); // active→key+1, rest→0
        // Callers pass inner-backend tensors (this is a gradient-free metric), so both symbols
        // share the (non-autodiff) backend and the strict float `.equal()` is safe — no device
        // normalization. Symbols are exact small integers in f32 (0..=128), so it is exact.
        let correct = pred_symbol
            .equal(tgt_symbol)
            .float()
            .reshape([batch_size, sequence, fingers]);
        // product over fingers → 1.0 only when ALL fingers are correct at this tick.
        correct.prod_dim(2).reshape([batch_size, sequence])
    }
}

/// Per-finger **restrike** bit: a masked, positive-weighted binary head.
///
/// The restrike segment is `note_on_fingers` sigmoid logits (one per note-on finger).
/// A finger's restrike bit means "the note held in this finger is being re-articulated
/// *now*" (a legato re-strike while note-on stays high). It is only meaningful where a
/// note actually sounds, so loss and metrics run over an **active mask** (1.0 on
/// fingers whose note-on target is a real key, 0.0 on rest fingers) — built from the
/// one-hot note-on target's `1 − class0` mass, exactly like the [`gate_key`] gate target.
///
/// Restrike=1 is rare even among active fingers (sustains and clean onsets are
/// restrike=0), so a plain masked BCE collapses to all-zero and merges repeated notes /
/// drum rolls into one held note. `pos_weight` up-weights the restrike=1 targets to
/// fight that; the masked positive **recall** is the honest collapse guard.
pub mod restrike {
    use super::*;

    /// Masked, positive-weighted BCE over the per-finger restrike bit.
    ///
    /// Per element the weight is `pos_weight` on restrike=1 targets and `1.0` on
    /// restrike=0, then multiplied by `active_mask`; the loss is the weighted mean.
    /// `pos_weight == 1.0` reduces to a plain masked BCE.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, fingers]`
    ///   - targets `[batch_size, sequence, fingers]` (0/1 restrike bit)
    ///   - active_mask `[batch_size, sequence, fingers]` (1.0 on active on-fingers)
    ///   - output `[1]`
    pub fn bce_loss_masked_pos_weighted(
        logits: Tensor<3>,
        targets: Tensor<3>,
        active_mask: Tensor<3>,
        pos_weight: f32,
    ) -> Tensor<1> {
        let [b, s, f] = logits.dims();
        assert_eq!([b, s, f], targets.dims());
        assert_eq!([b, s, f], active_mask.dims());

        let bce =
            (targets.clone().neg() + 1.) * logits.clone() - burn::tensor::activation::log_sigmoid(logits);
        // per-element weight: restrike=1 → pos_weight, restrike=0 → 1.0, then masked.
        let weight = (targets * (pos_weight - 1.) + 1.) * active_mask;
        let dtype = weight.dtype();
        let loss = (bce * weight.clone()).sum() / (weight.sum() + div_eps(dtype));
        assert_eq!([1], loss.dims());
        loss
    }

    /// Restrike recall / specificity over the masked (active) fingers.
    ///
    /// Returns `(recall, pos_count, specificity, neg_count)`:
    /// - `recall` = mean `sigmoid(logit)` over active fingers whose target is restrike=1
    ///   (of the true restrikes, the fraction the model predicts — the honest #4 collapse
    ///   signal; `pos_count == 0` ⇒ undefined, skip logging),
    /// - `specificity` = mean `1 − sigmoid(logit)` over active fingers whose target is
    ///   restrike=0 (sustains/onsets correctly left un-restruck; `neg_count == 0` ⇒ skip).
    ///
    /// # Shapes
    ///   - logits / targets / active_mask `[batch_size, sequence, fingers]`
    pub fn recall_specificity(
        logits: Tensor<3>,
        targets: Tensor<3>,
        active_mask: Tensor<3>,
    ) -> (Tensor<1>, Tensor<1>, Tensor<1>, Tensor<1>) {
        let [b, s, f] = logits.dims();
        assert_eq!([b, s, f], targets.dims());
        assert_eq!([b, s, f], active_mask.dims());

        let p = burn::tensor::activation::sigmoid(logits);
        let pos = targets.clone() * active_mask.clone(); // 1.0 on active restrike=1
        let neg = (targets.neg() + 1.) * active_mask; // 1.0 on active restrike=0
        let dtype = pos.dtype();
        let pos_count = pos.clone().sum();
        let neg_count = neg.clone().sum();
        let recall = (p.clone() * pos).sum() / (pos_count.clone() + div_eps(dtype));
        let specificity = ((p.neg() + 1.) * neg).sum() / (neg_count.clone() + div_eps(dtype));
        (recall, pos_count, specificity, neg_count)
    }
}

/// Characterization of the **current burn behavior** around an Int/Bool → Float cast and the
/// autodiff backend (see the "Autodiff device discipline" section of `CLAUDE.md`). These tests
/// **all pass** and intentionally pin today's behavior — they are NOT failing/red TODOs.
///
/// What they pin:
/// - **Bug (still live):** `argmax(..).float()` / `bool.float()` on a tensor *derived from* an
///   autodiff source **re-promotes** the result back onto the autodiff backend, even though the
///   Int/Bool intermediate reports `is_autodiff() == false` (it silently inherits a
///   `checkpointing` marker). See `*_relifts_to_autodiff`.
/// - **Mitigation:** the current burn's `.inner()` clears that marker, so stripping with
///   `.inner()` BEFORE the cast keeps the result plain. See `*_inner`.
/// - **Control:** a plain-origin tensor (never autodiff) never re-promotes.
///
/// If burn fixes the cast, the `*_relifts_to_autodiff` tests go red — at which point flip their
/// final assertion to `!is_autodiff()` (the desired invariant) and drop this note.
#[cfg(test)]
mod autodiff_implicit_recast {
    use burn::prelude::*;

    fn ad_device() -> Device {
        Device::default().autodiff()
    }

    fn sample(device: &Device) -> Tensor<2> {
        Tensor::<2>::from_floats([[0.0f32, 1.0], [2.0, 0.5]], device)
    }

    #[test]
    fn int_into_float_relifts_to_autodiff() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.device().is_autodiff()); // ok (autodiff)
        let x_idx = x.argmax(1); // float->int
        assert!(!x_idx.device().is_autodiff()); // ok (plain — Int drops the autodiff kind)
        let x_idx = x_idx.float(); // int->float
        // BUG: re-promoted to autodiff via the inherited `checkpointing` marker.
        assert!(x_idx.device().is_autodiff(), "expected int->float to re-promote (current burn bug)");
    }

    #[test]
    fn int_into_float_inner() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.device().is_autodiff()); // ok (autodiff)
        let x = x.inner(); // (plain — clears the checkpointing marker)
        assert!(!x.device().is_autodiff()); // ok (plain)
        let x_idx = x.argmax(1); // float->int
        assert!(!x_idx.device().is_autodiff()); // ok (plain)
        let x_idx = x_idx.float(); // int->float
        assert!(!x_idx.device().is_autodiff()); // ok (plain — no marker to re-promote from)
    }

    #[test]
    fn bool_into_float_relifts_to_autodiff() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.device().is_autodiff()); // ok (autodiff)
        let x_mask = x.greater_equal_elem(1.0); // float->bool
        assert!(!x_mask.device().is_autodiff()); // ok (plain — Bool drops the autodiff kind)
        let x_mask = x_mask.float(); // bool->float
        // BUG: re-promoted to autodiff via the inherited `checkpointing` marker.
        assert!(x_mask.device().is_autodiff(), "expected bool->float to re-promote (current burn bug)");
    }

    #[test]
    fn bool_into_float_inner() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.device().is_autodiff()); // ok (autodiff)
        let x = x.inner(); // (plain — clears the checkpointing marker)
        assert!(!x.device().is_autodiff()); // ok (plain)
        let x_mask = x.greater_equal_elem(1.0); // float->bool
        assert!(!x_mask.device().is_autodiff()); // ok (plain)
        let x_mask = x_mask.float(); // bool->float
        assert!(!x_mask.device().is_autodiff()); // ok (plain — no marker to re-promote from)
    }

    #[test]
    fn plain_origin_does_not_lift() {
        let x = sample(&Device::default()); // (plain)
        assert!(!x.device().is_autodiff()); // ok (plain)
        let x_idx = x.argmax(1); // float->int (plain)
        assert!(!x_idx.device().is_autodiff()); // ok (plain)
        let x_idx = x_idx.float(); // int->float
        assert!(!x_idx.device().is_autodiff()); // ok (plain)
    }
}