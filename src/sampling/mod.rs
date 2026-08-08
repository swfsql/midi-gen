use burn::prelude::*;
use rand::Rng;

/// How decoded head values arrive and are collapsed to discrete events — the decode
/// mode shared by the cleaning stage ([`SmfState::clean_decoded_latents`]) and the
/// host-side collapse primitives here.
///
/// [`SmfState::clean_decoded_latents`]: crate::auto_regressive::generation::SmfState::clean_decoded_latents
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeSource {
    /// Decoder **logits**, stochastic draw (the generation free-run): gates are
    /// `Bernoulli(σ(logit))`, categorical heads are softmax-weighted draws.
    Sampled,
    /// Decoder **logits**, argmax everywhere (the reconstruction faithfulness
    /// decode and any deterministic dump of decoder output).
    Greedy,
    /// **Real 0/1 io** (teacher-forced seed / null tick / ground-truth dumps)
    /// rather than decoder logits: the note-on gate column is the io convention's
    /// **REST sentinel** (`1` = resting) — the INVERSE of the decoder's on-gate
    /// logit — and is decoded as such (see [`fingers::collapse_on_and_restrike_host`]).
    /// Real io is always decoded greedily (exact on one-hots), and its heads are
    /// already 0/1 distributions, so the instrument softmax is skipped.
    RealIo,
}

impl DecodeSource {
    /// Deterministic collapse (argmax / thresholds)? Only [`Self::Sampled`] draws.
    pub fn is_greedy(self) -> bool {
        !matches!(self, Self::Sampled)
    }

    /// Is the input real 0/1 io (REST-sentinel gate read) instead of decoder logits?
    pub fn is_real_io(self) -> bool {
        matches!(self, Self::RealIo)
    }

    /// Logits need probabilities for a sampled instrument draw (and the softmax is
    /// an argmax-preserving no-op when greedy); real io is already a distribution.
    pub fn applies_instrument_softmax(self) -> bool {
        !self.is_real_io()
    }
}

/// Argmax of a slice, returning the **first** index on ties. `std`'s `Iterator::max_by`
/// returns the *last* maximum on ties, so we fold with a strict `>` to keep the earliest
/// (the documented greedy-decode contract). NaNs never win (`v > best` is false for NaN),
/// so ties among real values resolve to the lowest index. Empty slice → `0`.
fn argmax_first(vals: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best = i;
            best_v = v;
        }
    }
    best
}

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
                    argmax_first(row)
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

    /// Numerically-plain logistic sigmoid for a single host-side logit.
    fn sigmoid_f32(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// Host-side collapse of the per-finger note-on head — read as a **gate×key split**
    /// (Ladder-A · Step A) — together with the per-finger restrike head, into the two
    /// key-aligned per-channel multi-hots the MIDI-emitting decode consumes. Inputs are
    /// **raw logits** (no pre-applied activation): each finger's `classes = 1 + 128`
    /// values are a sigmoid **gate** (column 0) + 128 **key** logits (columns 1..). The
    /// caller reads the note-on, restrike (and instrument) heads in a single device sync
    /// and hands the raw rows here.
    ///
    /// Per finger: it sounds iff the gate is on, where the **gate read depends on the
    /// input domain** ([`DecodeSource`]):
    /// - [`DecodeSource::Greedy`] — decoder LOGITS: column 0 is the on-gate logit (BCE
    ///   target = active); `σ(gate) > 0.5` ⇔ `gate > 0` (STRICT — `0.0` decodes OFF).
    /// - [`DecodeSource::Sampled`] — decoder LOGITS: `Bernoulli(σ(gate))`.
    /// - [`DecodeSource::RealIo`] — REAL 0/1 io: column 0 is the io convention's
    ///   **REST sentinel** (`1` = resting) — the INVERSE of the logit gate — so the
    ///   finger sounds iff `col0 < 0.5`. Reading real io through the logit branch
    ///   fired every resting finger (its all-zero unknown-key block argmax'd to key 0
    ///   — the "continuous C0" artifact) and dropped every active one. Real io is
    ///   always decoded greedily — a mixed "sampled real io" state is unrepresentable.
    ///
    /// The key pick is greedy = argmax of the 128 key values (exact on one-hots), sampled
    /// = softmax-weighted draw. The emitted class is `key + 1`, so index 0 stays the
    /// unused rest slot and the `channels * classes` layout is unchanged. The restrike
    /// bit applies to the key that finger picked; the strict `> 0` threshold is exact on
    /// both domains (real-io `0` = no restrike). Rest fingers emit nothing. Two fingers
    /// landing on the same key collapse to one note, OR-ing their restrike bits.
    ///
    /// Besides the two key-aligned multi-hots, the **per-finger slot assignment** the
    /// decode itself produced is returned (class index per finger, `0` = rest): the
    /// key-indexed collapse above is lossy about *which* finger played what, and the
    /// generation cleaning needs that identity to re-encode the tick in the model's own
    /// finger layout rather than re-deriving one (see
    /// `crate::auto_regressive::generation::reconcile_finger_slots`). Slots are reported
    /// **as decoded**, duplicates included: two fingers on one key is a legal transient
    /// mid-stack state (`expand_lane` emits it on a register re-rank), so whether a
    /// collision survives is the cleaning's call — it is the side that knows the tick's
    /// stack bit — not this decode's.
    ///
    /// # Shapes
    ///   - `on_logits_flat` `[channels*fingers, classes]` raw, gate at column 0
    ///   - `restrike_logits_flat` `[channels*fingers]` raw sigmoid logits
    ///   - output.0 note-on `[channels * classes]`, output.1 restrike `[channels * classes]`,
    ///     output.2 finger slots `[channels * fingers]` (class indices, `0` = rest)
    pub fn collapse_on_and_restrike_host<R: Rng + ?Sized>(
        on_logits_flat: &[f32],
        restrike_logits_flat: &[f32],
        channels: usize,
        fingers: usize,
        classes: usize,
        source: DecodeSource,
        rng: &mut R,
    ) -> (Vec<bool>, Vec<bool>, Vec<usize>) {
        let greedy = source.is_greedy();
        let keys = classes - 1;
        let mut on = vec![false; channels * classes];
        let mut restrike = vec![false; channels * classes];
        let mut slots = vec![0usize; channels * fingers];
        for row in 0..channels * fingers {
            let base = row * classes;
            // gate: is this finger on? (domain-dependent read — see the doc above)
            let gate_logit = on_logits_flat[base];
            let gate_on = match source {
                // col0 is the io REST sentinel: 0 = active, 1 = rest
                DecodeSource::RealIo => gate_logit < 0.5,
                // σ(gate) > 0.5, STRICT: exactly-0 decodes as rest
                DecodeSource::Greedy => gate_logit > 0.0,
                DecodeSource::Sampled => {
                    rng.random_bool(sigmoid_f32(gate_logit).to_f64().clamp(0., 1.))
                }
            };
            if !gate_on {
                continue; // rest finger emits nothing
            }
            // key: which key (within the 128-key block); emitted class = key + 1.
            let key_logits = &on_logits_flat[base + 1..base + 1 + keys];
            let key = if greedy {
                // argmax of the 128 key logits (ties → first index).
                argmax_first(key_logits)
            } else {
                // softmax-weighted draw (shift by max for numerical stability).
                let max = key_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f64> = key_logits
                    .iter()
                    .map(|&l| ((l - max) as f64).exp())
                    .collect();
                rand::seq::index::sample_weighted(rng, keys, |i| weights[i], 1)
                    .unwrap()
                    .iter()
                    .next()
                    .unwrap()
            };
            let class = key + 1; // 1..=128
            let channel = row / fingers;
            // the slot is the finger's own pick (collisions preserved); the note-on
            // multi-hot merges them into the single sounding note.
            slots[row] = class;
            on[channel * classes + class] = true;
            // restrike bit for the key this finger picked.
            let rp = restrike_logits_flat[row];
            let strike = if greedy {
                rp > 0.0 // σ(restrike) > 0.5, STRICT: real-io 0 must decode as no-restrike
            } else {
                rng.random_bool(sigmoid_f32(rp).to_f64().clamp(0., 1.))
            };
            if strike {
                restrike[channel * classes + class] = true;
            }
        }
        (on, restrike, slots)
    }
}

#[cfg(test)]
mod tests;
