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
        multinomial_pick_host(&flat, batch_size, num_classes, greedy, rng)
    }

    /// Host-side multinomial pick over a row-major `[batch_size, num_classes]` slice
    /// that has ALREADY been materialized to CPU. Split out from
    /// [`multinomial_class_batch`] so several decode heads can share ONE device sync
    /// (a single [`burn::tensor::Transaction`]) and then each run its host-side pick
    /// here. `greedy` = argmax (ties → first index); else a weight-proportional draw.
    pub fn multinomial_pick_host<R: Rng + ?Sized>(
        flat: &[f32],
        batch_size: usize,
        num_classes: usize,
        greedy: bool,
        rng: &mut R,
    ) -> Vec<usize> {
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

        // Read the note-on (softmax) and restrike (sigmoid) heads in ONE device sync,
        // then collapse on the host.
        let on_p = on_logits.reshape([channels * fingers, classes]);
        let on_p = if apply_activations {
            burn::tensor::activation::softmax(on_p, 1)
        } else {
            on_p
        };
        let restrike_p = restrike_logits.reshape([channels * fingers]);
        let restrike_p = if apply_activations {
            burn::tensor::activation::sigmoid(restrike_p)
        } else {
            restrike_p
        };
        assert!(
            !on_p.device().is_autodiff(),
            "uses into_data, autodiff device is not allowed"
        );
        let [d_on, d_restrike]: [burn::tensor::TensorData; 2] = burn::tensor::Transaction::default()
            .register(on_p)
            .register(restrike_p)
            .execute()
            .try_into()
            .expect("transaction returned the wrong number of tensors");
        let on_flat = d_on.to_vec::<f32>().unwrap();
        let restrike_flat = d_restrike.to_vec::<f32>().unwrap();
        collapse_on_and_restrike_host(
            &on_flat,
            &restrike_flat,
            channels,
            fingers,
            classes,
            greedy,
            rng,
        )
    }

    /// Host-side collapse of ALREADY-materialized note-on probabilities (`on_flat`,
    /// row-major `[channels*fingers, classes]`) and restrike probabilities
    /// (`restrike_flat`, `[channels*fingers]`) into the two key-aligned per-channel
    /// multi-hots. Split out from [`sample_on_and_restrike`] so the generation decode
    /// can read the note-on, restrike AND instrument heads in a single device sync and
    /// still reuse this exact collapse. Semantics identical to the inlined original.
    pub fn collapse_on_and_restrike_host<R: Rng + ?Sized>(
        on_flat: &[f32],
        restrike_flat: &[f32],
        channels: usize,
        fingers: usize,
        classes: usize,
        greedy: bool,
        rng: &mut R,
    ) -> (Vec<bool>, Vec<bool>) {
        let on_picks = super::categorical::multinomial_pick_host(
            on_flat,
            channels * fingers,
            classes,
            greedy,
            rng,
        );
        let mut on = vec![false; channels * classes];
        let mut restrike = vec![false; channels * classes];
        for (idx, class) in on_picks.into_iter().enumerate() {
            if class != 0 {
                let channel = idx / fingers;
                on[channel * classes + class] = true;
                let p = restrike_flat[idx];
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
