use burn::prelude::*;
use rand::Rng;

pub mod binary_classification {
    use super::*;

    /// Binary classification.
    ///
    /// # Shapes
    ///   - Input tensor `[batch_size]`.
    ///   - Output `[batch_size]`.
    pub fn binary_class_batch<B: Backend, R: Rng + ?Sized>(
        tensor: Tensor<B, 1>,
        apply_sigmoid: bool,
        rng: &mut R,
    ) -> Vec<bool> {
        let [batch_size] = tensor.dims();
        tensor
            .chunk(batch_size, 0)
            .into_iter()
            .map(|p| binary_class(p, apply_sigmoid, rng))
            .collect()
    }

    /// Binary classification.
    ///
    /// # Shapes
    ///   - Input tensor `[1]`.
    pub fn binary_class<B: Backend, R: Rng + ?Sized>(tensor: Tensor<B, 1>, apply_sigmoid: bool, rng: &mut R) -> bool {
        assert_eq!([1], tensor.dims());
        let probability = if apply_sigmoid {
            burn::tensor::activation::sigmoid(tensor)
        } else {
            tensor
        };
        let probability_f64 = probability.into_scalar().to_f64();
        rng.random_bool(probability_f64)
    }
}

pub mod categorical {
    use super::*;

    /// Multinominal classification.
    ///
    /// # Shapes
    ///   - Input tensor `[batch_size, num_classes]`.
    ///   - Output `[batch_size]`.
    pub fn multinomial_class_batch<B: Backend, R: Rng + ?Sized>(
        tensor: Tensor<B, 2>,
        apply_softmax: bool,
        rng: &mut R,
    ) -> Vec<usize> {
        let [batch_size, num_classes] = tensor.dims();
        tensor
            .reshape([batch_size * num_classes])
            .chunk(batch_size, 0)
            .into_iter()
            .map(|classes_probabilities| multinomial_class(classes_probabilities, apply_softmax, rng))
            .collect()
    }

    /// Multinominal classification.
    ///
    /// # Shapes
    ///   - Input tensor `[num_classes]`.
    pub fn multinomial_class<B: Backend, R: Rng + ?Sized>(
        tensor: Tensor<B, 1>,
        apply_softmax: bool,
        rng: &mut R,
    ) -> usize {
        let [num_classes] = tensor.dims();
        let probabilities = if apply_softmax {
            burn::tensor::activation::softmax(tensor, 0)
        } else {
            tensor
        };
        let probabilities = probabilities.into_data().to_vec::<B::FloatElem>().unwrap();
        let get_weight = |index: usize| -> f64 { probabilities[index].to_f64() };
        let class = rand::seq::index::sample_weighted(rng, num_classes, get_weight, 1).unwrap();
        class.iter().next().unwrap()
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
    pub fn mdn_batch<B: Backend, R: Rng + ?Sized>(
        pi_logits: Tensor<B, 2>,
        mu: Tensor<B, 2>,
        logsigma: Tensor<B, 2>,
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
    pub fn mdn<B: Backend, R: Rng + ?Sized>(
        pi_logits: Tensor<B, 1>,
        mu: Tensor<B, 1>,
        logsigma: Tensor<B, 1>,
        rng: &mut R,
    ) -> f32 {
        use rand_distr::{Distribution, Normal};
        let [gaussians_per_latent] = pi_logits.dims();

        let pi_probs = burn::tensor::activation::softmax(pi_logits, 0);
        let pi_prob: Vec<f32> = pi_probs
            .into_data()
            .to_vec::<B::FloatElem>()
            .unwrap()
            .into_iter()
            .map(|e| e.to_f32())
            .collect();
        let mu: Vec<f32> = mu
            .into_data()
            .to_vec::<B::FloatElem>()
            .unwrap()
            .into_iter()
            .map(|e| e.to_f32())
            .collect();
        let sigma: Vec<f32> = logsigma
            .exp()
            .into_data()
            .to_vec::<B::FloatElem>()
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
