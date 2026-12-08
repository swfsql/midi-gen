//! The loss and metric functions of the output heads.
//!
//! - [`binary_cross_entropy`]: the loss and the accuracy of a sigmoid output.
//! - [`categorical`]: the loss and the accuracy of a softmax output.
//! - [`fingers`]: the reshape of the note-on segment into one position for each finger tick.
//! - [`note_gate_key`]: the note gate and the chained key output heads of each finger.
//! - [`restrike`]: the masked, positive-weighted BCE of the restrike bit. The stack bit also
//!   uses it.

use burn::prelude::*;
use burn_mamba::burn_stack::utils::div_eps;

/// Binary cross-entropy: the loss and the accuracy of a sigmoid output.
pub mod binary_cross_entropy {
    use super::*;

    /// Binary cross-entropy loss for classification (negative log-likelihood for binomial).
    ///
    /// This function maps the `logits` through a sigmoid. Each `targets` value must be 0 or 1.
    /// The function reads all dimensions as batch dimensions.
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
    /// This function maps the `logits` through a sigmoid. Each `targets` value must be 0 or 1.
    /// The function reads all dimensions as batch dimensions.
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
    pub fn random_guess_bce(neg_entropy: f32) -> f32 {
        neg_entropy
    }

    /// The minimum entropy (or expected nll) from a perfect or best prediction of the target.
    ///
    /// In the bce loss, this is when the prediction logit is -∞ for a target of 0, or +∞ for a
    /// target of 1.
    pub const fn best_bce() -> f32 {
        0.
    }

    /// Ad-hoc accuracy.
    ///
    /// This can be negative, but not >+100%.
    ///
    /// * +100% means it is the best possible prediction.
    /// * 0% means it is equivalent to a good random guess over IID data.
    pub fn acc(bce: f32, neg_entropy: f32) -> f32 {
        let best = best_bce();
        let guess = random_guess_bce(neg_entropy);
        1. - (bce - best) / (guess - best)
    }

    /// Binary cross-entropy accuracy for classification.
    ///
    /// This function maps the `logits` through a sigmoid. Each `targets` value must be 0 or 1.
    /// The function reads all dimensions as batch dimensions.
    ///
    /// The result can be any value from 0 to 100%.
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

/// Categorical cross-entropy: the loss and the accuracy of a softmax output.
pub mod categorical {
    use super::*;

    /// Cross-entropy loss for classification (negative log-likelihood for multinomial).
    ///
    /// This function normalizes the `logits`. The `targets` must be one-hot already.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, classes]`
    ///   - targets `[batch_size, sequence, classes]`
    ///   - output `[1]`
    pub fn nll_loss(logits: Tensor<3>, targets: Tensor<3>) -> Tensor<1> {
        let [batch_size, sequence, classes] = logits.dims();
        assert_eq!([batch_size, sequence, classes], targets.dims());

        let logs_probabilities = burn::tensor::activation::log_softmax(logits, 2);
        let nll = -(targets * logs_probabilities).sum_dim(2);
        assert_eq!([batch_size, sequence, 1], nll.dims());
        let nll = nll.sum() * classes as f32 / (batch_size * sequence * classes) as f32;
        assert_eq!([1], nll.dims());

        nll
    }
    /// Cross-entropy loss for classification (negative log-likelihood for multinomial).
    ///
    /// This function normalizes the `logits`. The `targets` must be one-hot already.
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
    pub fn random_guess_nll(neg_entropy: f32) -> f32 {
        neg_entropy
    }

    /// The minimum entropy (or expected nll) from a perfect or best prediction of the target.
    ///
    /// In the nll loss, this is when the prediction is -∞ for each class other than the correct
    /// one. Then the log_softmax of the correct class is 0.
    pub const fn best_nll() -> f32 {
        0.
    }

    /// Ad-hoc accuracy.
    ///
    /// This can be negative, but not >+100%.
    ///
    /// * +100% means it is the best possible prediction.
    /// * 0% means it is equivalent to a good random guess over IID data.
    pub fn acc(nll: f32, neg_entropy: f32) -> f32 {
        let best = best_nll();
        let guess = random_guess_nll(neg_entropy);
        1. - (nll - best) / (guess - best)
    }

    /// Cross-entropy accuracy for classification.
    ///
    /// This function normalizes the `logits`. The `targets` must be one-hot already.
    ///
    /// The result can be any value from 0 to 100%.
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

    /// The **hard** (argmax) correctness mask of each position: `1.0` where the argmax class
    /// of the prediction equals the argmax class of the target, else `0.0`. The soft
    /// [`acc_target`] reads `E[p(true class)]`. This mask is the exact match of what the
    /// greedy decode gives. The callers combine it into the joint correctness of a tick across
    /// the output heads (see [`note_gate_key::all_correct_per_tick`]).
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

/// The per-finger helpers of the note-on segment of the polyphonic note-on output head.
///
/// The note-on segment is `fingers` consecutive blocks of the same width, one block for each
/// finger (see `song::note_sequence::sorted_finger_slots`). These helpers reshape the segment
/// to `[batch, sequence * fingers, width]`: one position for each finger tick (one finger at
/// one tick). The fingers of one tick are adjacent.
pub mod fingers {
    use super::*;
    /// Reshape a finger segment `[batch, sequence, fingers * width]` into
    /// `[batch, sequence * fingers, width]` (finger-major, and the data stays contiguous).
    /// The [`super::note_gate_key`] module also uses it, on the same per-finger segment.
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

    /// The **active** mask of each tick. It is `1.0` at a (batch, tick) where the *target* of
    /// at least one finger is a real key (its rest column is 0). Else it is `0.0` (an all-rest
    /// tick).
    ///
    /// The joint correctness of a tick
    /// ([`all_correct_per_tick`](super::note_gate_key::all_correct_per_tick)) splits by this
    /// mask into its **note-bearing** and **all-rest** populations. Over *all* ticks, the
    /// larger population dominates the joint rate. A model that is correct on the abundant
    /// silence reads high while it misses each rare note. A model with a noisy silence reads
    /// low only because silence is plentiful.
    ///
    /// Thus one rate for each population shows both failures. One is a **bad silence**: the
    /// false ons of all F fingers accumulate on a rest tick. The other is **missed notes**.
    ///
    /// # Shapes
    ///   - targets `[batch_size, sequence, fingers * classes]`
    ///   - output `[batch_size, sequence]`
    pub fn active_tick_mask(targets: Tensor<3>, fingers: usize) -> Tensor<2> {
        let targets = split_fingers(targets, fingers); // [b, seq*fingers, classes]
        let [batch_size, rows, _classes] = targets.dims();
        let sequence = rows / fingers;
        // Column 0 of the target block of a finger is the rest indicator. So `1 − rest` flags
        // a finger that sounds a real key.
        let rest = targets.narrow(2, 0, 1); // [b, rows, 1], 1.0 when target == rest
        let active = (rest.neg() + 1.).reshape([batch_size, sequence, fingers]);
        // ≥1 active finger ⇒ the tick bears a note. Like all the joint helpers, this is a
        // gradient-free metric. The callers pass plain tensors (the `inner()` copies of
        // `regression_loss`), so no op here runs on autodiff.
        active
            .sum_dim(2)
            .reshape([batch_size, sequence])
            .greater_elem(0.5)
            .float()
    }
}

/// The **note gate** and the **key** output heads of the per-finger note-on segment.
///
/// The block of each finger is `[rest/note gate | pitch class | octave | drum key]`. In the
/// logits, column 0 is the note gate: a **sigmoid** ("this finger sounds"). In the targets,
/// column 0 is the rest indicator, so the **note-gate target** is `1 − rest`.
///
/// The key columns are the which-note factors. On a melodic lane, they are the chain
/// `P(pitch class) · P(octave | pitch class)`. On the drum lane, they are one flat softmax over
/// the drum keys. They train only where the finger is active, and their targets are all-zero on
/// the rest fingers.
///
/// The distribution of one finger is `P(rest) = 1 − σ(g)` and `P(key) = σ(g) · P(key | on)`.
/// The split gives "does it sound?" and "which key?" their own loss terms and their own
/// weights. Thus the which-note output heads train with no dilution by the rest fingers (about
/// 95% of the fingers).
///
/// This module uses [`fingers::split_fingers`] (the finger-major reshape) and
/// [`fingers::active_tick_mask`] (it reads only the targets). All metrics here are
/// gradient-free. The callers pass plain tensors (the `inner()` copies of `regression_loss`),
/// so no metric here touches autodiff.
pub mod note_gate_key {
    use super::*;

    /// The layout of the block of one note-on finger:
    /// `[rest/note gate | pitch class | octave | drum key]`. It holds all that the note output
    /// heads need to slice the block of a finger tick. The caller builds it from the io config,
    /// so this module does not depend on `song::io`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct KeyLayout {
        /// The number of note-on fingers of a lane tick.
        pub fingers: usize,
        /// The width of the pitch-class sub-segment.
        pub pc_bins: usize,
        /// The width of the octave sub-segment.
        pub octave_bins: usize,
        /// The width of the drum-key sub-segment.
        pub drum_bins: usize,
    }

    impl KeyLayout {
        /// The width of the block of one finger: the rest/note-gate column and the three
        /// sub-segments.
        pub const fn finger_width(&self) -> usize {
            1 + self.pc_bins + self.octave_bins + self.drum_bins
        }
    }

    /// The block of a finger tick, split into its four sub-segments: `(note gate [b,rows,1],
    /// pitch class, octave, drum key)`.
    fn key_parts(x: Tensor<3>, layout: KeyLayout) -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>) {
        let [_b, _rows, width] = x.dims();
        assert_eq!(layout.finger_width(), width);
        (
            x.clone().narrow(2, 0, 1),
            x.clone().narrow(2, 1, layout.pc_bins),
            x.clone().narrow(2, 1 + layout.pc_bins, layout.octave_bins),
            x.narrow(2, 1 + layout.pc_bins + layout.octave_bins, layout.drum_bins),
        )
    }

    /// The drum flag of each batch row, `[b, 1]`, broadcast over the finger ticks, `[b, rows,
    /// 1]`. `None` ⇒ each lane is melodic (a caller with no drum lane passes it).
    fn drum_rows(drum_mask: Option<&Tensor<2>>, b: usize, rows: usize) -> Option<Tensor<3>> {
        drum_mask.map(|m| {
            assert_eq!([b, 1], m.dims());
            m.clone().reshape([b, 1, 1]).expand([b, rows, 1])
        })
    }

    /// The masked categorical NLL over one sub-segment. It is a **weighted mean**, so a new
    /// weighting changes which finger ticks dominate, not the loss scale. The finger ticks
    /// outside the mask add nothing. Their targets are all-zero on the axis that they do not
    /// use, in any case.
    fn masked_nll(logits: Tensor<3>, targets: Tensor<3>, weight: Tensor<3>) -> Tensor<1> {
        let log_probs = burn::tensor::activation::log_softmax(logits, 2);
        let nll = -(targets * log_probs).sum_dim(2); // [b, rows, 1]
        let dtype = weight.dtype();
        let total = weight.clone().sum();
        (nll * weight).sum() / (total + div_eps(dtype))
    }

    /// `P(true class)` of each finger tick, `[b, rows, 1]`: the soft confidence that the
    /// accuracy metrics average. Zero where the target is all-zero (an unused axis).
    fn class_confidence(logits: Tensor<3>, targets: Tensor<3>) -> Tensor<3> {
        let probs = burn::tensor::activation::log_softmax(logits, 2).exp();
        (targets * probs).sum_dim(2)
    }

    /// The combined note loss of the fingers: a positive-weighted **note-gate BCE** over *all*
    /// fingers, plus the **chained which-note NLLs** over the active ones.
    ///
    /// - The note-gate BCE. Its target is the active indicator (1 on a sounding finger, 0 on
    ///   rest). Each finger has the weight `note_gate_pos_weight` on the rare active positives,
    ///   and `1.0` on rest. The weight fights the all-off collapse of a rest-dominated target,
    ///   as the `pos_weight` of the restrike output head does. `note_gate_pos_weight == 1.0`
    ///   gives a plain note-gate BCE.
    /// - With `covers_releases`, a **falling edge** (active at the previous tick, rest now)
    ///   also gets the weight of a positive. The positive weight then separates *change* from
    ///   *hold*, not ON from OFF. See
    ///   [`IoConfig::note_gate_weight_covers_releases`](crate::song::io::IoConfig).
    /// - The pitch-class and octave NLL (melodic lanes): the chain `P(pc) · P(octave | pc)`.
    ///   Its two `−log` terms add. The mean runs over the active fingers only.
    /// - The drum-key NLL (the drum lane): one flat categorical over the percussion vocabulary
    ///   of the corpus. A GM drum number names a sound, not a pitch.
    ///
    /// `tick_weight` (optional) is a loss weight for each **tick**, `[batch, sequence]`, for
    /// example the changed-tick weight (see `IoConfig::changed_tick_loss_weight`). It is
    /// broadcast over the fingers of each tick and folded into each weighted mean. Thus the
    /// normalization keeps the loss scale, and only the shares of the ticks move. `None` is
    /// the plain path, with no weight.
    ///
    /// `drum_mask` `[batch, 1]` flags the batch rows that are the **drum lane**. The lane axis
    /// is folded into the batch, so a row is one lane of one song. The fingers of the drum
    /// lane train the flat drum-key output head. Each other row trains the pitch class and the
    /// octave. The two populations are disjoint by construction. The target of each
    /// sub-segment is all-zero on the lanes that do not use it.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, fingers * finger_width]`
    ///   - targets `[batch_size, sequence, fingers * finger_width]`
    ///   - tick_weight `[batch_size, sequence]`
    ///   - drum_mask `[batch_size, 1]`
    ///   - output `[1]`
    #[allow(clippy::too_many_arguments)]
    pub fn loss(
        logits: Tensor<3>,
        targets: Tensor<3>,
        layout: KeyLayout,
        note_gate_pos_weight: f32,
        covers_releases: bool,
        pc_loss_weight: f32,
        octave_loss_weight: f32,
        drum_loss_weight: f32,
        tick_weight: Option<Tensor<2>>,
        drum_mask: Option<Tensor<2>>,
    ) -> Tensor<1> {
        let fingers = layout.fingers;
        let logits = fingers::split_fingers(logits, fingers); // [b, rows, finger_width]
        let targets = fingers::split_fingers(targets, fingers);
        let [b, rows, _width] = logits.dims();
        let (note_gate_logit, pc_logits, oct_logits, drum_logits) = key_parts(logits, layout);
        let (rest, pc_target, oct_target, drum_target) = key_parts(targets, layout);
        let active = rest.neg() + 1.; // 1.0 on active fingers

        // The weight of each tick, broadcast over the fingers of the tick → [b, rows, 1]. The
        // finger ticks are `sequence * fingers`, so expand each tick, then flatten.
        let tick_weight_rows = tick_weight.map(|w| {
            let [wb, seq] = w.dims();
            assert_eq!(b, wb);
            assert_eq!(rows, seq * fingers);
            w.reshape([b, seq, 1])
                .expand([b, seq, fingers])
                .reshape([b, rows, 1])
        });

        // note-gate BCE (positive = active). `(1−z)·logit − log σ(logit)` (see `restrike`).
        let bce = (active.clone().neg() + 1.) * note_gate_logit.clone()
            - burn::tensor::activation::log_sigmoid(note_gate_logit);
        // active → pw, rest → 1
        let mut note_gate_weight = active.clone() * (note_gate_pos_weight - 1.) + 1.;
        if covers_releases {
            // A falling edge is a rest that follows a sounding finger. The finger ticks are
            // tick-major, and the fingers of a tick are adjacent. So the previous tick is one
            // block of `fingers` finger ticks back. The first tick of the window has no
            // previous tick here, so it does not count as falling. The falling edges and
            // `active` are disjoint by construction (the finger rests now). So the two weights
            // add exactly: rest+falling → 1 + (pw − 1) = pw.
            let seq = rows / fingers;
            let a = active.clone().reshape([b, seq, fingers]);
            let zeros = Tensor::<3>::zeros([b, 1, fingers], &a.device()).cast(a.dtype());
            // a single-tick window has no previous tick at all ⇒ nothing falls
            let prev = match seq {
                1 => zeros,
                _ => Tensor::cat(vec![zeros, a.clone().narrow(1, 0, seq - 1)], 1),
            };
            let falling = (prev * (a.neg() + 1.)).reshape([b, rows, 1]);
            note_gate_weight = note_gate_weight + falling * (note_gate_pos_weight - 1.);
        }
        if let Some(w) = &tick_weight_rows {
            note_gate_weight = note_gate_weight * w.clone();
        }
        let dtype = note_gate_weight.dtype();
        let device = note_gate_weight.device();
        let note_gate_loss =
            (bce * note_gate_weight.clone()).sum() / (note_gate_weight.sum() + div_eps(dtype));

        // The which-note terms. Each is a weighted mean over its own population of ACTIVE
        // fingers.
        let active_w = match &tick_weight_rows {
            Some(w) => active * w.clone(),
            None => active,
        };
        let (melodic_w, drum_w) = match drum_rows(drum_mask.as_ref(), b, rows) {
            Some(d) => (active_w.clone() * (d.clone().neg() + 1.), active_w * d),
            None => (active_w, Tensor::<3>::zeros([b, rows, 1], &device)),
        };
        // The octave logits arrive already corrected by the TARGET pitch class (the
        // conditioning of the chain, in `IoAr::condition_logits`). So this term is
        // `−log P(octave | true pitch class)`. The sum of the two terms is the exact joint
        // NLL, not the NLL of a product of independent marginals.
        let pc_loss = masked_nll(pc_logits, pc_target, melodic_w.clone());
        let oct_loss = masked_nll(oct_logits, oct_target, melodic_w);
        let drum_loss = masked_nll(drum_logits, drum_target, drum_w);

        let total = note_gate_loss
            + pc_loss * pc_loss_weight
            + oct_loss * octave_loss_weight
            + drum_loss * drum_loss_weight;
        assert_eq!([1], total.dims());
        total
    }

    /// The confidence of the which-note output heads on the true key, as a mean over the
    /// **active** fingers. The note gate and the rest fingers do not dilute it (the purpose of
    /// the split).
    ///
    /// On a melodic lane, it is the chained joint `P(pc) · P(octave | true pc)`. On the drum
    /// lane, it is the flat `P(drum key)`. It is the probability that the model gives exactly
    /// the right sound, so the two lane kinds compare. Returns `(acc, active_count)`.
    /// `count == 0` ⇒ skip the log.
    ///
    /// # Shapes
    ///   - logits / targets `[batch_size, sequence, fingers * finger_width]`
    ///   - drum_mask `[batch_size, 1]`
    pub fn key_acc_active(
        logits: Tensor<3>,
        targets: Tensor<3>,
        layout: KeyLayout,
        drum_mask: Option<Tensor<2>>,
    ) -> (Tensor<1>, Tensor<1>) {
        let logits = fingers::split_fingers(logits, layout.fingers);
        let targets = fingers::split_fingers(targets, layout.fingers);
        let [b, rows, _w] = logits.dims();
        let (_, pc_logits, oct_logits, drum_logits) = key_parts(logits, layout);
        let (rest, pc_target, oct_target, drum_target) = key_parts(targets, layout);
        let active = rest.neg() + 1.; // [b, rows, 1]
        // melodic: the chain multiplies. drum: one flat categorical.
        let melodic =
            class_confidence(pc_logits, pc_target) * class_confidence(oct_logits, oct_target);
        let drum = class_confidence(drum_logits, drum_target);
        let row_acc = match drum_rows(drum_mask.as_ref(), b, rows) {
            Some(d) => melodic * (d.clone().neg() + 1.) + drum * d,
            None => melodic,
        };
        let count = active.clone().sum();
        let dtype = active.dtype();
        let acc = (row_acc * active).sum() / (count.clone() + div_eps(dtype));
        (acc, count)
    }

    /// The factors behind [`key_acc_active`]: the confidence of each axis on its own true
    /// class, over the active fingers of the lanes that use it. Returns
    /// `[(pitch class, count), (octave, count), (drum key, count)]`. A `count` of 0 means an
    /// empty population (for example, no drum lane in the batch) ⇒ skip the log.
    ///
    /// The separate factors show *which* half of the chain is behind. A high pitch class with
    /// a low octave means that the model names the right note in the wrong register. The chain
    /// is there to let the model remove exactly that failure.
    ///
    /// # Shapes
    ///   - logits / targets `[batch_size, sequence, fingers * finger_width]`
    ///   - drum_mask `[batch_size, 1]`
    pub fn key_factor_acc(
        logits: Tensor<3>,
        targets: Tensor<3>,
        layout: KeyLayout,
        drum_mask: Option<Tensor<2>>,
    ) -> [(Tensor<1>, Tensor<1>); 3] {
        let logits = fingers::split_fingers(logits, layout.fingers);
        let targets = fingers::split_fingers(targets, layout.fingers);
        let [b, rows, _w] = logits.dims();
        let (_, pc_logits, oct_logits, drum_logits) = key_parts(logits, layout);
        let (rest, pc_target, oct_target, drum_target) = key_parts(targets, layout);
        let active = rest.neg() + 1.;
        let dtype = active.dtype();
        let (melodic_w, drum_w) = match drum_rows(drum_mask.as_ref(), b, rows) {
            Some(d) => (active.clone() * (d.clone().neg() + 1.), active * d),
            None => {
                let device = active.device();
                (active, Tensor::<3>::zeros([b, rows, 1], &device))
            }
        };
        let mean = |conf: Tensor<3>, w: Tensor<3>| -> (Tensor<1>, Tensor<1>) {
            let count = w.clone().sum();
            let acc = (conf * w).sum() / (count.clone() + div_eps(dtype));
            (acc, count)
        };
        [
            mean(class_confidence(pc_logits, pc_target), melodic_w.clone()),
            mean(class_confidence(oct_logits, oct_target), melodic_w),
            mean(class_confidence(drum_logits, drum_target), drum_w),
        ]
    }

    /// The note-gate **recall**: `E[σ(note gate)]` over the **active** fingers. It tells
    /// whether the note gate fires for the fingers that must sound. It is the signal of the
    /// omissions: a low recall means missed notes, and it lowers the joint rate of the
    /// note-bearing ticks. Returns `(recall, active_count)`. `count == 0` ⇒ skip the log.
    ///
    /// # Shapes
    ///   - logits / targets `[batch_size, sequence, fingers * classes]`
    pub fn note_gate_recall(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
    ) -> (Tensor<1>, Tensor<1>) {
        let logits = fingers::split_fingers(logits, fingers);
        let targets = fingers::split_fingers(targets, fingers);
        let note_gate_logit = logits.narrow(2, 0, 1);
        let rest = targets.narrow(2, 0, 1);
        let active = rest.neg() + 1.; // [b, rows, 1]
        let p = burn::tensor::activation::sigmoid(note_gate_logit);
        let count = active.clone().sum();
        let dtype = active.dtype();
        let recall = (p * active).sum() / (count.clone() + div_eps(dtype));
        (recall, count)
    }

    /// The folded batch rows that **sound at all** in this window, `[b, 1]`. It is `1.0`
    /// where the row (one lane of one song) has at least one active finger on at least one
    /// valid tick.
    ///
    /// Its complement is the muted lanes. On this population, the sampled false-ON rate is
    /// the worst, and the aggregate metrics hide it. Muted lanes are about 26% of the lanes of
    /// the corpus. Only 4902 of the 16 × 415 channels sound, so about 4.2 lanes of each song
    /// are muted. A lane tick of a muted lane carries `1/A` to `1/(T · A)` of the loss weight of a
    /// sounding lane tick (`A` is `active_channel_loss_weight`, `T` is
    /// `changed_tick_loss_weight`). So their note gate is the least supervised and the most
    /// audible.
    ///
    /// The mask is local to the window by construction. A lane that plays only later in the
    /// song reads as muted here. That is exactly the question of the metric: *did the model
    /// stay quiet where the data of this window is quiet*.
    ///
    /// # Shapes
    ///   - targets `[batch_size, sequence, fingers * finger_width]`
    ///   - valid `[batch_size, sequence]` (optional, `0.0` on the ticks of the tail fill)
    ///   - output `[batch_size, 1]`
    pub fn voiced_row_mask(
        targets: Tensor<3>,
        fingers: usize,
        valid: Option<Tensor<2>>,
    ) -> Tensor<2> {
        let [b, _seq, _w] = targets.dims();
        let mut active = fingers::active_tick_mask(targets, fingers); // [b, seq]
        if let Some(v) = valid {
            active = active * v;
        }
        // callers pass inner-backend tensors, so the comparison → `.float()` is safe.
        active.sum_dim(1).reshape([b, 1]).greater_elem(0.5).float()
    }

    /// The **silence metric** of the note gate over one population of folded rows. It holds
    /// the total predicted ON mass on the rest fingers, and the two populations that can
    /// normalize it.
    ///
    /// [`note_gate_specificity`] reports `1 − mass / rest_count`. That puts the whole audible
    /// range into the last fraction of a percent. At 8 fingers × 16 lanes, 98% specificity is
    /// about 2.5 spurious note-ons for each grid tick, and 99.9% is about 0.13. On a `[0, 100]`
    /// chart they look the same, but they are 20× apart in what you hear.
    ///
    /// With the raw mass, the caller can report the **count**, which is the quantity that
    /// generation samples. The rollout draws `rng.random_bool(σ(note gate))` for each finger.
    /// So `false_on_mass` for each grid tick *is* the expected count of spurious note-ons for
    /// each tick.
    pub struct NoteGateSilence {
        /// `Σ σ(note gate)` over the rest fingers of the population.
        pub false_on_mass: Tensor<1>,
        /// `Σ 1` over those same rest fingers: the denominator of [`note_gate_specificity`].
        pub rest_count: Tensor<1>,
        /// `Σ 1` over the `(row, tick)` pairs of the population. These are lane ticks, not grid
        /// ticks. A caller that knows the lane count divides by it to get grid ticks.
        pub lane_ticks: Tensor<1>,
    }

    /// [`NoteGateSilence`] over the rows `row_mask` selects (see [`voiced_row_mask`]).
    ///
    /// # Shapes
    ///   - logits / targets `[batch_size, sequence, fingers * finger_width]`
    ///   - row_mask `[batch_size, 1]`
    ///   - valid `[batch_size, sequence]` (optional)
    pub fn note_gate_silence(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
        row_mask: Tensor<2>,
        valid: Option<Tensor<2>>,
    ) -> NoteGateSilence {
        let [b, seq, _w] = logits.dims();
        assert_eq!([b, 1], row_mask.dims());
        // the membership of each (row, tick) in this population, without the tail fill.
        let mut cell = row_mask.expand([b, seq]);
        if let Some(v) = valid {
            cell = cell * v;
        }
        let lane_ticks = cell.clone().sum();
        // The finger ticks are tick-major, and the fingers of a tick are adjacent. So the
        // membership of each tick broadcasts as the loss weight of each tick does in `loss`.
        let cell_rows = cell
            .reshape([b, seq, 1])
            .expand([b, seq, fingers])
            .reshape([b, seq * fingers, 1]);
        let logits = fingers::split_fingers(logits, fingers);
        let targets = fingers::split_fingers(targets, fingers);
        let rest = targets.narrow(2, 0, 1); // [b, rows, 1], 1.0 on rest
        let note_gate = logits.narrow(2, 0, 1);
        let weight = rest * cell_rows;
        let false_on_mass = (burn::tensor::activation::sigmoid(note_gate) * weight.clone()).sum();
        NoteGateSilence {
            false_on_mass,
            rest_count: weight.sum(),
            lane_ticks,
        }
    }

    /// The note-gate **specificity**: `E[1 − σ(note gate)]` over the **rest** fingers (the note
    /// gate is correctly off on silence). It reads the note gate directly. Returns
    /// `(spec, rest_count)`. `count == 0` ⇒ skip the log.
    ///
    /// **Read this against [`NoteGateSilence`], not alone.** Its doc tells why a percentage
    /// hides the audible range.
    ///
    /// # Shapes
    ///   - logits / targets `[batch_size, sequence, fingers * classes]`
    pub fn note_gate_specificity(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
    ) -> (Tensor<1>, Tensor<1>) {
        let logits = fingers::split_fingers(logits, fingers);
        let targets = fingers::split_fingers(targets, fingers);
        let note_gate_logit = logits.narrow(2, 0, 1);
        let rest = targets.narrow(2, 0, 1); // [b, rows, 1], 1.0 on rest
        let p = burn::tensor::activation::sigmoid(note_gate_logit);
        let count = rest.clone().sum();
        let dtype = rest.dtype();
        let spec = ((p.neg() + 1.) * rest).sum() / (count.clone() + div_eps(dtype));
        (spec, count)
    }

    /// The **joint** (all-fingers) hard correctness of each tick under the chained argmax
    /// decode.
    ///
    /// For each finger, this metric reads `rest` when `σ(note gate) < 0.5` (that is,
    /// `note gate < 0`). The greedy decode of `crate::sampling` also gives `rest` at exactly
    /// `0`, so the two differ only there. Else the metric reads the key that the coordinates
    /// name. On a melodic lane, that is `argmax(pitch class)` together with `argmax(octave)`.
    /// On the drum lane, it is `argmax(drum key)`.
    ///
    /// A finger is correct iff that symbol matches the target (both rest, or both on with the
    /// same key). `1.0` at a (batch, tick) only when *each* finger is correct. Combine it with
    /// [`categorical::correct_per_tick`] on the instrument for the frontier metric.
    ///
    /// **The conditioning is exact here.** The octave logits arrive corrected by the *target*
    /// pitch class, not by the predicted one. That changes nothing. Where the argmax of the
    /// pitch class is right, the two corrections are the same table row. Where it is wrong,
    /// the finger already fails on the pitch class.
    ///
    /// # Shapes
    ///   - logits / targets `[batch_size, sequence, fingers * finger_width]`
    ///   - drum_mask `[batch_size, 1]`
    ///   - output `[batch_size, sequence]`
    pub fn all_correct_per_tick(
        logits: Tensor<3>,
        targets: Tensor<3>,
        layout: KeyLayout,
        drum_mask: Option<Tensor<2>>,
    ) -> Tensor<2> {
        let fingers = layout.fingers;
        let logits = fingers::split_fingers(logits, fingers); // [b, rows, finger_width]
        let targets = fingers::split_fingers(targets, fingers);
        let [batch_size, rows, _width] = logits.dims();
        let sequence = rows / fingers;
        let (note_gate_logit, pc_logits, oct_logits, drum_logits) = key_parts(logits, layout);
        let (tgt_rest, tgt_pc, tgt_oct, tgt_drum) = key_parts(targets, layout);
        // Encode the decoded SYMBOL of each finger as one number: `0` = rest, else `key + 1`.
        // A melodic key is `octave · pc_bins + pc`, and a drum key is its index in the drum
        // vocabulary. A lane is entirely one kind or the other, so the two encodings never
        // meet in one row. Each side computes its own symbol, so each op stays on the backend
        // of one source (no mix of backends). Then one `.equal()` for each finger folds the
        // note gate, the key and the rest into one comparison.
        let pc_bins = layout.pc_bins as f32;
        let key_symbol = |pc: Tensor<3>, oct: Tensor<3>, drum: Tensor<3>| -> Tensor<3> {
            let melodic = oct.argmax(2).float() * pc_bins + pc.argmax(2).float();
            match drum_rows(drum_mask.as_ref(), batch_size, rows) {
                Some(d) => melodic * (d.clone().neg() + 1.) + drum.argmax(2).float() * d,
                None => melodic,
            }
        };
        let pred_on = note_gate_logit.greater_equal_elem(0.0).float(); // [b, rows, 1]
        let pred_symbol = pred_on * (key_symbol(pc_logits, oct_logits, drum_logits) + 1.);
        let tgt_active = tgt_rest.neg() + 1.; // 1.0 on active
        // junk on rest rows, masked out by `tgt_active`
        let tgt_symbol = tgt_active * (key_symbol(tgt_pc, tgt_oct, tgt_drum) + 1.);
        // The callers pass plain tensors (this is a gradient-free metric). So both symbols are
        // on the same plain backend, and the strict float `.equal()` is safe, with no device
        // normalization. Each symbol is a small integer, exact in f32: at most
        // `octave_bins · pc_bins` on a melodic lane, and at most `drum_bins` on the drum lane.
        // So the comparison is exact.
        let correct = pred_symbol
            .equal(tgt_symbol)
            .float()
            .reshape([batch_size, sequence, fingers]);
        // product over fingers → 1.0 only when ALL fingers are correct at this tick.
        correct.prod_dim(2).reshape([batch_size, sequence])
    }
}

/// The per-finger **restrike** bit: a masked, positive-weighted binary output head.
///
/// The restrike segment is `note_on_fingers` sigmoid logits, one for each note-on finger. The
/// restrike bit of a finger means "the held note gets a new attack *now*" (a legato restrike
/// while the note stays on). It has a meaning only where a note sounds.
///
/// So the loss and the metrics run over an **active mask**. It is 1.0 on the fingers whose
/// note-on target is a real key, and 0.0 on the rest fingers. The caller builds it from the
/// rest column of the note-on target (`1 − rest`), as the note-gate target of
/// [`note_gate_key`].
///
/// Restrike=1 is rare even on the active fingers. A key that keeps sounding and a clean onset
/// are restrike=0. So a plain masked BCE collapses to all zeros and merges repeated notes and
/// drum rolls into one long note. `pos_weight` up-weights the restrike=1 targets against
/// that. The masked positive **recall** is the true guard against the collapse.
///
/// The stack bit also uses these functions. Its mask is the tick weight, or ones when there is
/// no tick weight.
pub mod restrike {
    use super::*;

    /// The masked, positive-weighted BCE over the per-finger restrike bit.
    ///
    /// The weight of each element is `pos_weight` on the restrike=1 targets and `1.0` on
    /// restrike=0, times `active_mask`. The loss is the weighted mean. `pos_weight == 1.0`
    /// gives a plain masked BCE.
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

        let bce = (targets.clone().neg() + 1.) * logits.clone()
            - burn::tensor::activation::log_sigmoid(logits);
        // the weight of each element: restrike=1 → pos_weight, restrike=0 → 1.0, then masked.
        let weight = (targets * (pos_weight - 1.) + 1.) * active_mask;
        let dtype = weight.dtype();
        let loss = (bce * weight.clone()).sum() / (weight.sum() + div_eps(dtype));
        assert_eq!([1], loss.dims());
        loss
    }

    /// The restrike recall and specificity over the masked (active) fingers.
    ///
    /// Returns `(recall, pos_count, specificity, neg_count)`:
    /// - `recall` = the mean `sigmoid(logit)` over the active fingers whose target is
    ///   restrike=1. It is the fraction of the true restrikes that the model predicts: the
    ///   true signal of the collapse. `pos_count == 0` ⇒ undefined, skip the log.
    /// - `specificity` = the mean `1 − sigmoid(logit)` over the active fingers whose target is
    ///   restrike=0 (keys that keep sounding, and onsets, correctly with no restrike).
    ///   `neg_count == 0` ⇒ skip.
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

#[cfg(test)]
mod tests;
