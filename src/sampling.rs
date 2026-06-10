use burn::prelude::*;
use rand::Rng;

pub mod binary_classification {
    use super::*;

    /// Binary classification.
    ///
    /// # Shapes
    ///   - Input tensor `[batch_size]`.
    ///   - Output `[batch_size]`.
    pub fn binary_class_batch<R: Rng + ?Sized>(
        tensor: Tensor<1>,
        apply_sigmoid: bool,
        rng: &mut R,
    ) -> Vec<bool> {
        // materialize the whole batch to host once, instead of one device->host
        // sync per element (which makes large patches pathologically slow).
        let probabilities = if apply_sigmoid {
            burn::tensor::activation::sigmoid(tensor)
        } else {
            tensor
        };
        probabilities
            .into_data()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(|p| rng.random_bool(p.to_f64()))
            .collect()
    }

    /// Binary classification.
    ///
    /// # Shapes
    ///   - Input tensor `[1]`.
    pub fn binary_class<R: Rng + ?Sized>(
        tensor: Tensor<1>,
        apply_sigmoid: bool,
        rng: &mut R,
    ) -> bool {
        assert_eq!([1], tensor.dims());
        let probability = if apply_sigmoid {
            burn::tensor::activation::sigmoid(tensor)
        } else {
            tensor
        };
        let probability_f64 = probability.into_scalar::<f32>().to_f64();
        rng.random_bool(probability_f64)
    }
}

pub mod categorical {
    use super::*;

    /// Multinominal classification.
    ///
    /// `greedy = true` takes the **argmax** of each row (deterministic, ties → first
    /// index) — the faithful "what did the model predict" decode used for
    /// reconstruction. `greedy = false` draws each row from its distribution (used
    /// for generation, where diversity is wanted). Argmax is invariant to the
    /// softmax, so `apply_softmax` only matters for the sampling branch.
    ///
    /// # Shapes
    ///   - Input tensor `[batch_size, num_classes]`.
    ///   - Output `[batch_size]`.
    pub fn multinomial_class_batch<R: Rng + ?Sized>(
        tensor: Tensor<2>,
        apply_softmax: bool,
        greedy: bool,
        rng: &mut R,
    ) -> Vec<usize> {
        let [batch_size, num_classes] = tensor.dims();
        let probabilities = if apply_softmax {
            burn::tensor::activation::softmax(tensor, 1)
        } else {
            tensor
        };
        assert!(
            !probabilities.device().is_autodiff(),
            "uses into_data, autodiff device is not allowed"
        );
        // materialize the whole batch to host once, then pick each row.
        let flat = probabilities.into_data().to_vec::<f32>().unwrap();
        (0..batch_size)
            .map(|b| {
                let row = &flat[b * num_classes..(b + 1) * num_classes];
                if greedy {
                    // argmax (ties → first index).
                    row.iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| {
                            a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal)
                        })
                        .map(|(i, _)| i)
                        .unwrap()
                } else {
                    let get_weight = |index: usize| -> f64 { row[index].to_f64() };
                    rand::seq::index::sample_weighted(rng, num_classes, get_weight, 1)
                        .unwrap()
                        .iter()
                        .next()
                        .unwrap()
                }
            })
            .collect()
    }

    /// Multinominal classification.
    ///
    /// # Shapes
    ///   - Input tensor `[num_classes]`.
    pub fn multinomial_class<R: Rng + ?Sized>(
        tensor: Tensor<1>,
        apply_softmax: bool,
        rng: &mut R,
    ) -> usize {
        let [num_classes] = tensor.dims();
        let probabilities = if apply_softmax {
            burn::tensor::activation::softmax(tensor, 0)
        } else {
            tensor
        };
        assert!(
            !probabilities.device().is_autodiff(),
            "uses into_data, autodiff device is not allowed"
        );
        let probabilities = probabilities.into_data().to_vec::<f32>().unwrap();
        let get_weight = |index: usize| -> f64 { probabilities[index].to_f64() };
        let class = rand::seq::index::sample_weighted(rng, num_classes, get_weight, 1).unwrap();
        class.iter().next().unwrap()
    }
}

pub mod fingers {
    use super::*;

    /// Samples a per-finger categorical and collapses the chosen key-classes back
    /// into a flat per-channel multi-hot `Vec<bool>` (the shape the MIDI-emitting
    /// decode logic consumes).
    ///
    /// Each of the `fingers` per channel is sampled independently over `classes`
    /// (`{rest, key0..key127}`); the rest/sentinel class at index 0 is never set
    /// true, and two fingers landing on the same key collapse to a single note.
    ///
    /// `greedy` is forwarded to [`super::categorical::multinomial_class_batch`]:
    /// `true` picks each finger's argmax (faithful reconstruction), `false` samples
    /// (generation).
    ///
    /// # Shapes
    ///   - Input logits `[channels, fingers, classes]`.
    ///   - Output `[channels * classes]`.
    pub fn sample_to_multihot<R: Rng + ?Sized>(
        logits: Tensor<3>,
        apply_softmax: bool,
        greedy: bool,
        rng: &mut R,
    ) -> Vec<bool> {
        let [channels, fingers, classes] = logits.dims();
        let picks = super::categorical::multinomial_class_batch(
            logits.reshape([channels * fingers, classes]),
            apply_softmax,
            greedy,
            rng,
        );
        let mut out = vec![false; channels * classes];
        for (idx, class) in picks.into_iter().enumerate() {
            if class != 0 {
                let channel = idx / fingers;
                out[channel * classes + class] = true;
            }
        }
        out
    }
}

pub mod mdn {
    use super::*;

    /// Gaussian Mixture.
    ///
    /// The `pi_logits` gets softmax-normalized by this function.
    ///
    /// # Shapes
    ///   - Input pi_logits `[batch_size, gaussians_per_latent]`.
    ///   - Input mu `[batch_size, gaussians_per_latent]`.
    ///   - Input logsigma `[batch_size, gaussians_per_latent]`.
    ///   - Output `[batch_size]`.
    pub fn mdn_batch<R: Rng + ?Sized>(
        pi_logits: Tensor<2>,
        mu: Tensor<2>,
        logsigma: Tensor<2>,
        rng: &mut R,
    ) -> Vec<f32> {
        let [batch_size, gaussians_per_latent] = pi_logits.dims();
        assert_eq!(pi_logits.dims(), mu.dims());
        assert_eq!(pi_logits.dims(), logsigma.dims());

        let mut pi_logits = pi_logits
            .reshape([batch_size * gaussians_per_latent])
            .chunk(batch_size, 0)
            .into_iter();
        let mut mu = mu
            .reshape([batch_size * gaussians_per_latent])
            .chunk(batch_size, 0)
            .into_iter();
        let mut logsigma = logsigma
            .reshape([batch_size * gaussians_per_latent])
            .chunk(batch_size, 0)
            .into_iter();

        pi_logits
            .zip(mu)
            .zip(logsigma)
            .map(|((pi_logits, mu), logsigma)| mdn(pi_logits, mu, logsigma, rng))
            .collect()
    }

    /// Gaussian Mixture.
    ///
    /// The `pi_logits` gets softmax-normalized by this function.
    ///
    /// # Shapes
    ///   - Input pi_logits `[gaussians_per_latent]`.
    ///   - Input mu `[gaussians_per_latent]`.
    ///   - Input logsigma `[gaussians_per_latent]`.
    pub fn mdn<R: Rng + ?Sized>(
        pi_logits: Tensor<1>,
        mu: Tensor<1>,
        logsigma: Tensor<1>,
        rng: &mut R,
    ) -> f32 {
        use rand_distr::{Distribution, Normal};
        let [gaussians_per_latent] = pi_logits.dims();

        let pi_probs = burn::tensor::activation::softmax(pi_logits, 0);
        assert!(
            !pi_probs.device().is_autodiff(),
            "uses into_data, autodiff device is not allowed"
        );
        let pi_prob: Vec<f32> = pi_probs
            .into_data()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(|e| e.to_f32())
            .collect();
        assert!(
            !mu.device().is_autodiff(),
            "uses into_data, autodiff device is not allowed"
        );
        let mu: Vec<f32> = mu
            .into_data()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(|e| e.to_f32())
            .collect();
        assert!(
            !logsigma.device().is_autodiff(),
            "uses into_data, autodiff device is not allowed"
        );
        let sigma: Vec<f32> = logsigma
            .exp()
            .into_data()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(|e| e.to_f32())
            .collect();

        let mut acc = 0f32;
        for i in 0..gaussians_per_latent {
            let pi_prob = pi_prob[i];
            let mu = mu[i];
            let sigma = sigma[i];
            let normal = Normal::new(mu, sigma).unwrap();
            acc += pi_prob * normal.sample(rng);
        }
        acc
    }
}
