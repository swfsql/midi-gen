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

    /// Samples the per-finger note-on key categorical AND its per-finger **restrike**
    /// sigmoid bit together, collapsing both to flat per-channel multi-hots that stay
    /// **key-aligned** (so the MIDI-emitting decode can read "is key `k` re-struck this
    /// tick?" without finger bookkeeping). A finger's restrike bit applies to the key
    /// that finger picked; rest fingers (key 0) emit nothing. Two fingers landing on
    /// the same key collapse to a single note, OR-ing their restrike bits.
    ///
    /// `greedy = true` (faithful reconstruction): argmax per note-on finger, restrike
    /// bit thresholded at 0.5. `greedy = false` (generation): sample both.
    ///
    /// # Shapes
    ///   - on_logits `[channels, fingers, classes]`
    ///   - restrike_logits `[channels, fingers]`
    ///   - output.0 note-on `[channels * classes]`, output.1 restrike `[channels * classes]`
    pub fn sample_on_and_restrike<R: Rng + ?Sized>(
        on_logits: Tensor<3>,
        restrike_logits: Tensor<2>,
        apply_activations: bool,
        greedy: bool,
        rng: &mut R,
    ) -> (Vec<bool>, Vec<bool>) {
        let [channels, fingers, classes] = on_logits.dims();
        assert_eq!([channels, fingers], restrike_logits.dims());

        let on_picks = super::categorical::multinomial_class_batch(
            on_logits.reshape([channels * fingers, classes]),
            apply_activations,
            greedy,
            rng,
        );
        let restrike_p = if apply_activations {
            burn::tensor::activation::sigmoid(restrike_logits)
        } else {
            restrike_logits
        };
        let restrike_p = restrike_p
            .reshape([channels * fingers])
            .into_data()
            .to_vec::<f32>()
            .unwrap();

        let mut on = vec![false; channels * classes];
        let mut restrike = vec![false; channels * classes];
        for (idx, class) in on_picks.into_iter().enumerate() {
            if class != 0 {
                let channel = idx / fingers;
                on[channel * classes + class] = true;
                let p = restrike_p[idx];
                let strike = if greedy {
                    p >= 0.5
                } else {
                    rng.random_bool(p.to_f64().clamp(0., 1.))
                };
                if strike {
                    restrike[channel * classes + class] = true;
                }
            }
        }
        (on, restrike)
    }
}
