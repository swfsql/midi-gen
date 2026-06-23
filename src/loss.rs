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
    /// across heads (see [`fingers::all_correct_per_tick`]).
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
    fn split_fingers(x: Tensor<3>, fingers: usize) -> Tensor<3> {
        let [batch, sequence, width] = x.dims();
        assert_eq!(
            width % fingers,
            0,
            "finger segment width {width} not divisible by fingers {fingers}"
        );
        let classes = width / fingers;
        x.reshape([batch, sequence * fingers, classes])
    }

    /// Summed per-finger categorical NLL. See [`categorical::nll_loss`].
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, fingers * classes]`
    ///   - targets `[batch_size, sequence, fingers * classes]`
    ///   - output `[1]`
    pub fn nll_loss(logits: Tensor<3>, targets: Tensor<3>, fingers: usize) -> Tensor<1> {
        categorical::nll_loss(
            split_fingers(logits, fingers),
            split_fingers(targets, fingers),
        )
    }

    /// Per-finger categorical NLL with the **active** fingers (target ≠ `rest`)
    /// up-weighted relative to the `rest` fingers. A weighted mean: rest fingers keep
    /// weight `1.0`, active fingers get `active_weight`, and the total is normalized
    /// by the summed weight — so `active_weight == 1.0` reproduces [`nll_loss`]
    /// exactly (plain per-finger mean). Most fingers are `rest`, so raising
    /// `active_weight` shifts gradient onto the few sounding keys (the melodic
    /// accuracy `on*` measures) instead of the abundant silence. The weight is built
    /// from the (constant) one-hot targets, so it carries no gradient.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, fingers * classes]`
    ///   - targets `[batch_size, sequence, fingers * classes]`
    ///   - output `[1]`
    pub fn nll_loss_active_weighted(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
        active_weight: f32,
    ) -> Tensor<1> {
        let logits = split_fingers(logits, fingers); // [b, rows, classes]
        let targets = split_fingers(targets, fingers);
        let log_probs = burn::tensor::activation::log_softmax(logits, 2);
        let nll = -(targets.clone() * log_probs).sum_dim(2); // [b, rows, 1]
        // per-finger weight: rest → 1.0, active → active_weight (targets are one-hot,
        // so class-0 mass is exactly 1.0 on rest fingers and 0.0 on active ones).
        let rest = targets.narrow(2, 0, 1); // [b, rows, 1], 1.0 when target == rest
        let weight = (rest.clone().neg() + 1.) * active_weight + rest; // active→aw, rest→1
        let dtype = weight.dtype();
        let loss = (nll * weight.clone()).sum() / (weight.sum() + div_eps(dtype));
        assert_eq!([1], loss.dims());
        loss
    }

    /// Mean per-finger categorical accuracy. See [`categorical::acc_target`].
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, fingers * classes]`
    ///   - targets `[batch_size, sequence, fingers * classes]`
    ///   - output `[1]`
    pub fn acc_target(logits: Tensor<3>, targets: Tensor<3>, fingers: usize) -> Tensor<1> {
        categorical::acc_target(
            split_fingers(logits, fingers),
            split_fingers(targets, fingers),
        )
    }

    /// Per-finger categorical accuracy restricted to one half of the fingers, split
    /// by whether the *target* is `rest` (class 0) or a real key. `keep_rest = false`
    /// keeps the **active** fingers (real keys); `keep_rest = true` keeps the
    /// **rest** fingers. The two masks (`1 − rest` and `rest`) partition every
    /// finger, so [`active_acc_target`] and [`rest_acc_target`] are exact
    /// complements — each measures the mean E[p(true class)] over its half, plus the
    /// count of fingers in that half (so callers can skip the metric when `count==0`).
    fn masked_finger_acc(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
        keep_rest: bool,
    ) -> (Tensor<1>, Tensor<1>) {
        let logits = split_fingers(logits, fingers); // [b, rows, classes]
        let targets = split_fingers(targets, fingers);
        let rest = targets.clone().narrow(2, 0, 1); // [b, rows, 1], 1.0 when target == rest
        let mask = if keep_rest { rest } else { rest.neg() + 1. };
        // E[p(true class)] per finger (targets are one-hot).
        let probs = burn::tensor::activation::log_softmax(logits, 2).exp();
        let row_acc = (targets * probs).sum_dim(2); // [b, rows, 1]
        let count = mask.clone().sum(); // [1]
        let dtype = mask.dtype();
        let acc = (row_acc * mask).sum() / (count.clone() + div_eps(dtype));
        (acc, count)
    }

    /// Per-finger categorical accuracy over the **active** fingers — those whose
    /// *target* is a real key, not `rest` (class 0). Most fingers are `rest` most of
    /// the time, so plain [`acc_target`] is rest-dominated and reads high even when
    /// the few sounding keys are wrong; this isolates the model's *melodic* accuracy
    /// on the notes that actually sound. Complement of [`rest_acc_target`].
    ///
    /// Returns `(active_acc, active_count)`; `count == 0` (an all-rest batch, e.g. a
    /// silence phase) means the metric is undefined — skip logging it.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, fingers * classes]`
    ///   - targets `[batch_size, sequence, fingers * classes]`
    ///   - output.0 active_acc `[1]`, output.1 active_count `[1]`
    pub fn active_acc_target(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
    ) -> (Tensor<1>, Tensor<1>) {
        masked_finger_acc(logits, targets, fingers, false)
    }

    /// Per-finger categorical accuracy over the **rest** fingers — those whose
    /// *target* is `rest` (class 0), i.e. silence. The exact complement of
    /// [`active_acc_target`] (it keeps precisely the fingers the active metric
    /// skips, and vice-versa): the model's accuracy at reconstructing *silence*.
    ///
    /// Returns `(rest_acc, rest_count)`; `count == 0` (a fully-active batch, rare)
    /// means the metric is undefined — skip logging it.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, fingers * classes]`
    ///   - targets `[batch_size, sequence, fingers * classes]`
    ///   - output.0 rest_acc `[1]`, output.1 rest_count `[1]`
    pub fn rest_acc_target(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
    ) -> (Tensor<1>, Tensor<1>) {
        masked_finger_acc(logits, targets, fingers, true)
    }

    /// Per-tick **joint** (all-fingers) hard correctness: `1.0` at a (batch, tick)
    /// position only when *every* finger's argmax matches its target's argmax, else
    /// `0.0`. The per-finger means ([`acc_target`], [`active_acc_target`],
    /// [`rest_acc_target`]) hide F-way accumulation — a layout with per-finger
    /// accuracy `p` reads ≈ `p^fingers` here — but this is the audible "is this tick
    /// fully reconstructed" rate, since the greedy decode emits a wrong note for *any*
    /// finger that misses. Compose with [`categorical::correct_per_tick`] on the
    /// instrument for the full joint-tick metric the frontier gate uses.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, fingers * classes]`
    ///   - targets `[batch_size, sequence, fingers * classes]`
    ///   - output `[batch_size, sequence]`
    pub fn all_correct_per_tick(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
    ) -> Tensor<2> {
        let logits = split_fingers(logits, fingers); // [b, seq*fingers, classes]
        let targets = split_fingers(targets, fingers);
        let [batch_size, rows, _classes] = logits.dims();
        let sequence = rows / fingers;
        let pred = logits.argmax(2); // [b, seq*fingers, 1]
        let tgt = targets.argmax(2);
        let correct = pred
            .equal(tgt)
            .float()
            .reshape([batch_size, sequence, fingers]);
        // product over fingers → 1.0 only when ALL fingers are correct at this tick.
        correct.prod_dim(2).reshape([batch_size, sequence])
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
        // gradient-free metric; the caller passes inner-backend tensors via `.inner()`.)
        active
            .sum_dim(2)
            .reshape([batch_size, sequence])
            .greater_elem(0.5)
            .float()
    }
}

/// Per-finger **restrike** bit: a masked, positive-weighted binary head.
///
/// The restrike segment is `note_on_fingers` sigmoid logits (one per note-on finger).
/// A finger's restrike bit means "the note held in this finger is being re-articulated
/// *now*" (a legato re-strike while note-on stays high). It is only meaningful where a
/// note actually sounds, so loss and metrics run over an **active mask** (1.0 on
/// fingers whose note-on target is a real key, 0.0 on rest fingers) — built from the
/// one-hot note-on target exactly like `fingers::nll_loss_active_weighted`'s weight.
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
