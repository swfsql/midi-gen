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

/// The minimum standard deviation allowed.
pub mod mdn {
    use super::*;
    pub const MIN_STDDEV: f32 = 0.001;

    /// Computes log_probs.exp().sum().log() along the specified dimension.
    /// Avoids overflow/underflow by subtracting max before exp and summing.
    pub fn logsumexp_manual(log_probs: Tensor<3>, dim: usize) -> Tensor<3> {
        // note: max_dim finds the maximum value along the given dimension.
        let max_log_probs: Tensor<3> = log_probs.clone().max_dim(dim);
        let stable_log_probs: Tensor<3> = log_probs - max_log_probs.clone();
        stable_log_probs.exp().sum_dim(dim).log() + max_log_probs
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
