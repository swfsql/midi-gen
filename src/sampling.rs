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
