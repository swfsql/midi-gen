use burn::module::Module;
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
}

/// Per-finger categorical loss/accuracy for the polyphonic note heads.
///
/// The note-on / note-off segments are laid out as `fingers` consecutive one-hot
/// blocks of `classes` each (see `auto_encoder::note_sequence::encode_fingers`).
/// Each finger is an independent categorical, so these just reshape the segment to
/// `[batch, sequence * fingers, classes]` and reuse [`categorical`].
pub mod fingers {
    use super::*;
    use burn::tensor::{Int, TensorData};

    /// Bundle returned by [`nll_loss_matched_eval`]: the (differentiable) matched note
    /// loss plus the matching-consistent accuracies (all detached). The accuracies are
    /// computed under the SAME min-cost assignment as the loss, so `on*`/`sil*`/overall
    /// stay honest when finger identity is no longer supervised.
    pub struct MatchedNoteEval {
        pub loss: Tensor<1>,
        /// Overall mean E[p(true class)] over every finger, under the matching.
        pub acc: Tensor<1>,
        /// E[p(true)] over **active** target fingers (target ≠ rest), matched.
        pub active_acc: Tensor<1>,
        pub active_count: Tensor<1>,
        /// E[p(true)] over **rest** target fingers (silence), matched.
        pub rest_acc: Tensor<1>,
        pub rest_count: Tensor<1>,
    }

    /// Min-cost perfect assignment for a square `n×n` cost matrix (`cost[i*n + j]`,
    /// row-major, `i` = row, `j` = column). Hungarian / Jonker-Volgenant potentials
    /// method, `O(n³)`. Returns `col_to_row` where `col_to_row[j]` is the row assigned
    /// to column `j`. Costs must be finite; negatives are fine (potentials make it
    /// translation-invariant).
    fn hungarian_min_cost(cost: &[f64], n: usize) -> Vec<usize> {
        const INF: f64 = f64::INFINITY;
        // 1-indexed; index 0 is the augmenting-path sentinel column.
        let mut u = vec![0f64; n + 1];
        let mut v = vec![0f64; n + 1];
        let mut p = vec![0usize; n + 1]; // p[j] = row matched to column j
        let mut way = vec![0usize; n + 1];
        for i in 1..=n {
            p[0] = i;
            let mut j0 = 0usize;
            let mut minv = vec![INF; n + 1];
            let mut used = vec![false; n + 1];
            loop {
                used[j0] = true;
                let i0 = p[j0];
                let mut delta = INF;
                let mut j1 = 0usize;
                for j in 1..=n {
                    if !used[j] {
                        let cur = cost[(i0 - 1) * n + (j - 1)] - u[i0] - v[j];
                        if cur < minv[j] {
                            minv[j] = cur;
                            way[j] = j0;
                        }
                        if minv[j] < delta {
                            delta = minv[j];
                            j1 = j;
                        }
                    }
                }
                for j in 0..=n {
                    if used[j] {
                        u[p[j]] += delta;
                        v[j] -= delta;
                    } else {
                        minv[j] -= delta;
                    }
                }
                j0 = j1;
                if p[j0] == 0 {
                    break;
                }
            }
            // walk the augmenting path back, flipping matches.
            loop {
                let j1 = way[j0];
                p[j0] = p[j1];
                j0 = j1;
                if j0 == 0 {
                    break;
                }
            }
        }
        let mut col_to_row = vec![0usize; n];
        for j in 1..=n {
            col_to_row[j - 1] = p[j] - 1;
        }
        col_to_row
    }

    /// Prediction-matched ("assignment-invariant") per-finger note loss + accuracies.
    ///
    /// Instead of supervising predicted finger *i* against target finger *i*, each tick
    /// runs a min-cost assignment of predicted fingers → target fingers over the `F×F`
    /// NLL cost matrix (`cost[i,j] = -log p_i(target_class_j)`, weighted by the target's
    /// active/rest weight), then supervises each target under its matched prediction. So
    /// "right key, wrong finger" is not punished — only the target KEY SET must be
    /// covered, which is exactly what the decode (`sample_to_multihot`, collapses fingers
    /// to a flat keyset) keeps. This frees `z` from carrying the `~log(F!)`/tick finger
    /// bookkeeping → tighter codebook / smoother AR latents. The matching is solved on
    /// the **detached** cost (DETR-style: a target selector, not in the graph); gradient
    /// flows only through the matched NLL terms. `active_weight` up-weights active
    /// fingers (target ≠ rest) in both the matching cost and the final weighted mean
    /// (so `active_weight == 1.0` is plain matching). Accuracies use the SAME assignment.
    ///
    /// # Shapes
    ///   - logits  `[batch, sequence, fingers * classes]`
    ///   - targets `[batch, sequence, fingers * classes]` (one-hot per finger)
    pub fn nll_loss_matched_eval(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
        active_weight: f32,
    ) -> MatchedNoteEval {
        let [batch, sequence, width] = logits.dims();
        assert_eq!([batch, sequence, width], targets.dims());
        assert_eq!(
            width % fingers,
            0,
            "finger segment width {width} not divisible by fingers {fingers}"
        );
        let classes = width / fingers;
        let n = batch * sequence;
        let device = logits.device();

        // group fingers per tick: [N, F, C].
        let logits = logits.reshape([n, fingers, classes]);
        let targets = targets.reshape([n, fingers, classes]);
        let log_probs = burn::tensor::activation::log_softmax(logits, 2); // [N, F, C]

        // target class index per (tick, target-finger): one-hot → argmax. [N, F, 1]
        let target_class = targets.clone().argmax(2);
        // cost[n, i, j] = -log p_i(target_class[n, j]); gather classes by target.
        // idx[n, i, j] = target_class[n, j] (broadcast over the predicted-finger i).
        let idx_nff = target_class
            .clone()
            .reshape([n, 1, fingers])
            .expand([n, fingers, fingers]);
        let cost = log_probs.clone().gather(2, idx_nff).neg(); // [N, F, F], differentiable

        // per-target-finger weight: rest (class 0) → 1.0, active → active_weight. [N,1,F]
        let rest_1f = targets.narrow(2, 0, 1).reshape([n, 1, fingers]); // 1.0 where rest
        let weight_n1f = (rest_1f.clone().neg() + 1.) * active_weight + rest_1f.clone();

        // Hungarian over the weighted, detached cost → for each (tick, target j) the
        // matched predicted finger i.
        let weighted_host: Vec<f32> = (cost.clone() * weight_n1f.clone())
            .set_require_grad(false)
            .detach()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let mut assign_flat: Vec<i64> = vec![0; n * fingers]; // assign_flat[n*F + j] = pred i
        let mut mat = vec![0f64; fingers * fingers];
        for tick in 0..n {
            let base = tick * fingers * fingers;
            for i in 0..fingers {
                for j in 0..fingers {
                    mat[i * fingers + j] = weighted_host[base + i * fingers + j] as f64;
                }
            }
            let col_to_row = hungarian_min_cost(&mat, fingers);
            for j in 0..fingers {
                assign_flat[tick * fingers + j] = col_to_row[j] as i64;
            }
        }
        // index over the predicted-finger dim (dim 1): [N, 1, F].
        let assign = Tensor::<1, Int>::from_data(TensorData::new(assign_flat, [n * fingers]), &device)
            .reshape([n, 1, fingers]);

        // matched (unweighted) NLL per (tick, target j) = cost[n, assign, j]. [N, F]
        let matched_nll = cost.gather(1, assign.clone()).reshape([n, fingers]);
        let weight_nf = weight_n1f.reshape([n, fingers]);
        let dtype = weight_nf.dtype();
        let loss = (matched_nll * weight_nf.clone()).sum() / (weight_nf.clone().sum() + div_eps(dtype));
        assert_eq!([1], loss.dims());

        // matching-consistent accuracies (detached): reorder the predicted fingers'
        // probs by the assignment, then read p(true class) per target finger.
        let probs = log_probs.exp().set_require_grad(false).detach(); // [N, F, C]
        let assign_c = assign
            .reshape([n, fingers, 1])
            .expand([n, fingers, classes]); // assign_c[n, j, c] = matched pred i for target j
        let probs_matched = probs.gather(1, assign_c); // [N, F, C]
        let p_true = probs_matched
            .gather(2, target_class.reshape([n, fingers, 1]))
            .reshape([n, fingers]); // [N, F]

        let rest_nf = rest_1f.reshape([n, fingers]); // 1.0 where target == rest
        let active_mask = rest_nf.clone().neg() + 1.;
        let dtype = rest_nf.dtype();
        let active_count = active_mask.clone().sum();
        let rest_count = rest_nf.clone().sum();
        let active_acc =
            (p_true.clone() * active_mask).sum() / (active_count.clone() + div_eps(dtype));
        let rest_acc = (p_true.clone() * rest_nf).sum() / (rest_count.clone() + div_eps(dtype));
        let acc = p_true.mean();

        MatchedNoteEval {
            loss,
            acc,
            active_acc,
            active_count,
            rest_acc,
            rest_count,
        }
    }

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
}

pub mod mdn {
    use super::*;
    /// The minimum standard deviation allowed.
    pub const MIN_STDDEV: f32 = 0.001;

    /// Computes log_probs.exp().sum().log() along the specified dimension.
    /// Avoids overflow/underflow by subtracting max before exp and summing.
    pub fn logsumexp_manual(log_probs: Tensor<3>, dim: usize) -> Tensor<3> {
        // note: max_dim finds the maximum value along the given dimension.
        let max_log_probs: Tensor<3> = log_probs.clone().max_dim(dim);
        let stable_log_probs: Tensor<3> = log_probs - max_log_probs.clone();
        stable_log_probs.exp().sum_dim(dim).log() + max_log_probs
    }

    /// Rank-generic [`logsumexp_manual`] that keeps the reduced dimension (size 1).
    pub fn logsumexp_keepdim<const N: usize>(log_probs: Tensor<N>, dim: usize) -> Tensor<N> {
        let max_log_probs: Tensor<N> = log_probs.clone().max_dim(dim);
        let stable: Tensor<N> = log_probs - max_log_probs.clone();
        stable.exp().sum_dim(dim).log() + max_log_probs
    }

    /// Vectorized gaussian-mixture NLL over a flat `[b, seq, L, G]` layout, where
    /// `L` is *all* latents across the 16 channels and `G = gaussians_per_latent`.
    ///
    /// This is the bulk counterpart of [`nll_loss`]: instead of one call per
    /// (channel, latent) — which builds thousands of tiny ops and a huge autodiff
    /// graph — the whole AR output is scored in a handful of ops. The result is the
    /// per-latent NLL averaged over `(b, seq, L)`, identical to summing [`nll_loss`]
    /// over latents and dividing by their count.
    ///
    /// `pi_logits` is `None` for a single gaussian (`G == 1`): there is nothing to
    /// select between, so the mixture-weight `log_softmax` is skipped (and the
    /// `logsumexp` over the single component is a no-op). `target` is `[b, seq, L, 1]`,
    /// broadcast over the `G` gaussians.
    ///
    /// # Shapes
    ///   - pi_logits `Some([b, seq, L, G])` / `None`
    ///   - mu `[b, seq, L, G]`
    ///   - logsigma `[b, seq, L, G]`
    ///   - target `[b, seq, L, 1]`
    ///   - Output loss `[1]`
    pub fn nll_loss_vectorized(
        pi_logits: Option<Tensor<4>>,
        mu: Tensor<4>,
        logsigma: Tensor<4>,
        target: Tensor<4>,
    ) -> Tensor<1> {
        let device = mu.device();
        let [b, s, l, g] = mu.dims();
        assert_eq!([b, s, l, g], logsigma.dims());
        assert_eq!([b, s, l, 1], target.dims());

        // regularization
        let logsigma = logsigma.clamp_min(MIN_STDDEV.ln());

        // log Gaussian probability per component (broadcasting the target over G).
        let log_2pi: Tensor<1> = Tensor::from_floats([2. * core::f32::consts::PI], &device).log();
        let log_2pi = log_2pi.unsqueeze_dims(&[0, 1, 2]); // [1, 1, 1, 1]
        let _2logsigma: Tensor<4> = logsigma * 2.;
        let dtype = _2logsigma.dtype();
        let sq_term = (target - mu).powi_scalar(2) / (_2logsigma.clone().exp() + div_eps(dtype));
        let log_gauss: Tensor<4> = -0.5 * (log_2pi + _2logsigma + sq_term);

        // Mixture: add the log-weights then logsumexp over the gaussian axis. A
        // single gaussian has no weights to apply and the logsumexp is a no-op.
        let combined: Tensor<4> = match pi_logits {
            Some(pi) => {
                assert_eq!([b, s, l, g], pi.dims());
                burn::tensor::activation::log_softmax(pi, 3) + log_gauss
            }
            None => log_gauss,
        };
        let log_prob: Tensor<4> = logsumexp_keepdim(combined, 3); // [b, s, l, 1]

        -log_prob.sum() / (b * s * l) as f32
    }

    /// Negative Log-Likelihood Loss for Gaussian Mixture.
    ///
    /// The `logits` gets normalized by this function.
    ///
    /// # Shapes
    ///   - Input pi_logits `[batch_size, sequence, gaussians_per_latent]`
    ///   - Input mu `[batch_size, sequence, gaussians_per_latent]`
    ///   - Input logsigma `[batch_size, sequence, gaussians_per_latent]`
    ///   - Input single_latent_target `[batch_size, sequence, 1]`
    ///   - Output loss `[1]`.
    pub fn nll_loss(
        pi_logits: Tensor<3>,
        mu: Tensor<3>,
        logsigma: Tensor<3>,
        single_latent_target: Tensor<3>,
    ) -> Tensor<1> {
        let device = single_latent_target.device();
        let [batch_size, sequence, gaussians_per_latent] = pi_logits.dims();
        assert_eq!([batch_size, sequence, gaussians_per_latent], mu.dims());
        assert_eq!(
            [batch_size, sequence, gaussians_per_latent],
            logsigma.dims()
        );
        assert_eq!([batch_size, sequence, 1], single_latent_target.dims());

        // regularization
        let logsigma = logsigma.clamp_min(MIN_STDDEV.ln());

        // log probabilities for mixture weights (stable softmax in log space)
        let log_pi = burn::tensor::activation::log_softmax(pi_logits, 2);
        assert_eq!([batch_size, sequence, gaussians_per_latent], log_pi.dims());

        // log Gaussian probabilities for each component
        let log_2pi: Tensor<1> = Tensor::from_floats([2. * core::f32::consts::PI], &device).log();
        let log_2pi = log_2pi.unsqueeze_dims(&[0, 1]);
        let _2logsigma: Tensor<3> = 2. * logsigma;
        let dtype = _2logsigma.dtype();
        let sq_term = (single_latent_target - mu).powi_scalar(2)
            / (_2logsigma.clone().exp() + div_eps(dtype));
        let log_gauss: Tensor<3> = -0.5 * (log_2pi + _2logsigma + sq_term);

        // log mixture probability using manual logsumexp
        let log_prob: Tensor<3> = logsumexp_manual(log_pi + log_gauss, 2);
        assert_eq!([batch_size, sequence, 1], log_prob.dims());

        let nll = -log_prob.sum() / (batch_size * sequence) as f32;
        nll
    }

    /// Negative Log-Likelihood Loss for Gaussian Mixture.
    ///
    /// The `logits` gets normalized by this function.
    ///
    /// # Shapes
    ///   - Input pi_logits `[batch_size, sequence, gaussians_per_latent]`
    ///   - Input mu `[batch_size, sequence, gaussians_per_latent]`
    ///   - Input logsigma `[batch_size, sequence, gaussians_per_latent]`
    ///   - Input single_latent_target `[batch_size, sequence, 1]`
    ///   - Input loss_mask `[batch_size, sequence, 1]`
    ///   - Output loss `[1]`.
    pub fn nll_loss_masked(
        pi_logits: Tensor<3>,
        mu: Tensor<3>,
        logsigma: Tensor<3>,
        single_latent_target: Tensor<3>,
        loss_mask: Tensor<3>,
    ) -> Tensor<1> {
        let device = single_latent_target.device();
        let [batch_size, sequence, gaussians_per_latent] = pi_logits.dims();
        assert_eq!([batch_size, sequence, gaussians_per_latent], mu.dims());
        assert_eq!(
            [batch_size, sequence, gaussians_per_latent],
            logsigma.dims()
        );
        assert_eq!([batch_size, sequence, 1], single_latent_target.dims());
        assert_eq!([batch_size, sequence, 1], loss_mask.dims());

        // regularization
        let logsigma = logsigma.clamp_min(MIN_STDDEV.ln());

        // log probabilities for mixture weights (stable softmax in log space)
        let log_pi = burn::tensor::activation::log_softmax(pi_logits, 2);
        assert_eq!([batch_size, sequence, gaussians_per_latent], log_pi.dims());

        // log Gaussian probabilities for each component
        let log_2pi: Tensor<1> = Tensor::from_floats([2. * core::f32::consts::PI], &device).log();
        let log_2pi = log_2pi.unsqueeze_dims(&[0, 1]);
        let _2logsigma: Tensor<3> = 2. * logsigma;
        let dtype = _2logsigma.dtype();
        let sq_term = (single_latent_target - mu).powi_scalar(2)
            / (_2logsigma.clone().exp() + div_eps(dtype));
        let log_gauss: Tensor<3> = -0.5 * (log_2pi + _2logsigma + sq_term);

        // log mixture probability using manual logsumexp
        let log_prob: Tensor<3> = logsumexp_manual(log_pi + log_gauss, 2);
        assert_eq!([batch_size, sequence, 1], log_prob.dims());
        assert_eq!([batch_size, sequence, 1], loss_mask.dims());

        let log_prob = log_prob * loss_mask.clone();
        let dtype = loss_mask.dtype();
        let nll = -log_prob.sum() / (loss_mask.sum() + div_eps(dtype));
        nll
    }

    /// The baseline entropy (or expected nll) from a random guess given a single gaussian with (mu=0, sigma=1)
    /// over a z-score normalized IID target data.
    ///
    /// This results in 1.4189.
    pub fn rangom_guess_nll() -> f32 {
        use core::f32::consts;
        const SIGMA: f32 = 1.0;
        0.5 * f32::ln(2. * consts::PI * consts::E * SIGMA * SIGMA)
    }

    /// The minimum entropy (or expected nll) from a perfect or best prediction of the target.
    ///
    /// For SIGMA=0.001, this results in -5.9888.
    pub fn best_nll() -> f32 {
        use core::f32::consts;
        const SIGMA: f32 = MIN_STDDEV;
        let log_probability = -0.5 * (f32::ln(2. * consts::PI) + 2. * f32::ln(SIGMA));
        -log_probability
    }

    /// Ad-hoc accuracy.
    ///
    /// This can be negative, but not >+100%.
    ///
    /// * +100% means it is the best possible prediction.
    /// * 0% means it is equivalent to a good random guess over an IID z-score normalized data.
    pub fn acc(nll: f32) -> f32 {
        let best = best_nll();
        let guess = rangom_guess_nll();
        1. - (nll - best) / (guess - best)
    }
}
