use burn::prelude::*;
use burn_mamba::burn_stack::utils::div_eps;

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
    pub fn random_guess_bce(neg_entropy: f32) -> f32 {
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
        let guess = random_guess_bce(neg_entropy);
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
    pub fn random_guess_nll(neg_entropy: f32) -> f32 {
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
        let guess = random_guess_nll(neg_entropy);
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
    /// across output heads (see [`note_gate_key::all_correct_per_tick`]).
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
/// `classes` each (see `song::note_sequence::sorted_finger_slots`). Each
/// finger is an independent categorical, so these just reshape the segment to
/// `[batch, sequence * fingers, classes]` and reuse [`categorical`].
pub mod fingers {
    use super::*;
    /// Reshape a `[batch, sequence, fingers * classes]` finger segment into
    /// `[batch, sequence * fingers, classes]` (finger-major, contiguity preserved).
    /// Shared with the [`super::note_gate_key`] submodule (the note-gate×key reinterpretation
    /// of this same per-finger segment).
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

    /// Per-tick **active** mask: `1.0` at a (batch, tick) where at least one finger's
    /// *target* is a real key (non-rest, class ≠ 0), else `0.0` (an all-rest / silent
    /// tick). Used to split the per-tick joint correctness
    /// ([`all_correct_per_tick`](super::note_gate_key::all_correct_per_tick))
    /// into its **note-bearing** and **silent** populations and read the worse of
    /// the two. Over *all* ticks the joint rate is dominated by whichever population is
    /// larger: a model that nails abundant silence reads high while missing every
    /// (rare) note (false PASS on missed notes), and inversely a noisy-silence model
    /// can be dragged down only because silence is plentiful — neither population alone
    /// is a faithful metric. Conditioning on each separately catches both **bad silence**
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
        // gradient-free metric; callers pass plain tensors — taken down once with `inner()`
        // in `regression_loss` — so every op here runs off autodiff.)
        active
            .sum_dim(2)
            .reshape([batch_size, sequence])
            .greater_elem(0.5)
            .float()
    }
}

/// **Note-gate×key** reinterpretation of the per-finger note-on head (Ladder-A · Step A).
///
/// The note-on segment stays `fingers × classes` wide (`classes = 129`), but each
/// finger's `classes` logits are read as `[note_gate_logit(1) , key_logits(128)]` instead of
/// one softmax over `{rest, key0..key127}`. The note gate is a **sigmoid** ("this finger is
/// on"); the keys are a **128-way softmax** over `key0..key127` ("which key"), supervised
/// only where the finger is active. The represented per-finger distribution is
/// `P(rest)=1−σ(g)`, `P(key j)=σ(g)·softmax₁₂₈(key)[j]` — the same family as the old
/// 129-softmax, just split so "is it on?" and "which key?" decouple into two loss terms /
/// two weights and the key head trains undiluted by the ~95% rest slots.
///
/// Targets are the existing 129-wide one-hot per finger (rest = class 0): the **note-gate
/// target** is the active indicator `1 − class0` and the **key target** is the class
/// `1..128` mass (all-zero, hence masked out, on rest fingers). Reuses
/// [`fingers::split_fingers`] (finger-major reshape) and [`fingers::active_tick_mask`]
/// (targets-only, unchanged). All metrics here are gradient-free: callers pass plain tensors
/// (taken down once with `inner()` in `regression_loss`), so nothing here touches autodiff.
pub mod note_gate_key {
    use super::*;

    /// One note-on finger's block layout, `[rest/note gate | pitch class | octave | drum key]`
    /// — everything the note output heads need to slice a finger-major row. Built from the io
    /// config by the caller, so this module stays independent of `song::io`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct KeyLayout {
        pub fingers: usize,
        pub pc_bins: usize,
        pub octave_bins: usize,
        pub drum_bins: usize,
    }

    impl KeyLayout {
        pub const fn finger_width(&self) -> usize {
            1 + self.pc_bins + self.octave_bins + self.drum_bins
        }
    }

    /// One finger-major block split into its four sub-segments: `(note gate [b,rows,1],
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

    /// A per-batch-row drum flag `[b, 1]` broadcast over the finger-major rows, `[b, rows,
    /// 1]`. `None` ⇒ every lane is melodic (what a caller with no drum lane passes).
    fn drum_rows(drum_mask: Option<&Tensor<2>>, b: usize, rows: usize) -> Option<Tensor<3>> {
        drum_mask.map(|m| {
            assert_eq!([b, 1], m.dims());
            m.clone().reshape([b, 1, 1]).expand([b, rows, 1])
        })
    }

    /// Masked categorical NLL over one sub-segment — a **weighted mean**, so re-weighting
    /// shifts which rows dominate rather than the loss scale. Rows outside the mask
    /// contribute nothing (their targets are all-zero anyway on the axis they do not use).
    fn masked_nll(logits: Tensor<3>, targets: Tensor<3>, weight: Tensor<3>) -> Tensor<1> {
        let log_probs = burn::tensor::activation::log_softmax(logits, 2);
        let nll = -(targets * log_probs).sum_dim(2); // [b, rows, 1]
        let dtype = weight.dtype();
        let total = weight.clone().sum();
        (nll * weight).sum() / (total + div_eps(dtype))
    }

    /// `P(true class)` per row, `[b, rows, 1]` — the soft confidence the accuracy metrics
    /// average. Zero on rows whose target is all-zero (an unused axis).
    fn class_confidence(logits: Tensor<3>, targets: Tensor<3>) -> Tensor<3> {
        let probs = burn::tensor::activation::log_softmax(logits, 2).exp();
        (targets * probs).sum_dim(2)
    }

    /// Combined per-finger note loss: a positive-weighted **note-gate BCE** over *all* fingers
    /// plus the **chained which-note NLLs** over the active ones.
    ///
    /// - note-gate BCE: target = active indicator (1 on sounding fingers, 0 on rest);
    ///   per-finger weight `note_gate_pos_weight` on the rare active positives, `1.0` on rest
    ///   — fights the rest-dominated all-off collapse, exactly like the restrike head's
    ///   `pos_weight`. `note_gate_pos_weight == 1.0` is a plain note-gate BCE. With
    ///   `covers_releases`, a **falling edge** (active on the previous tick, rest now) is
    ///   weighted like a positive too: the
    ///   pos-weight then separates *change* from *hold* rather than ON from OFF. See
    ///   [`IoConfig::note_gate_weight_covers_releases`](crate::song::io::IoConfig).
    /// - pitch class + octave NLL (melodic lanes): the chain `P(pc) · P(octave | pc)`, whose
    ///   two `−log` terms simply add. Normalized over the active fingers only.
    /// - drum-key NLL (the drum lane): one flat categorical over the corpus's percussion
    ///   vocabulary, since a GM drum number names a sound rather than a pitch.
    ///
    /// `tick_weight` (optional) is a per-**tick** loss weight `[batch, sequence]`
    /// (e.g. the changed-tick weight, see `IoConfig::changed_tick_loss_weight`),
    /// broadcast over each tick's fingers and folded into every weighted mean, so the
    /// normalization keeps the loss scale and only the per-tick shares shift. `None` is the
    /// plain unweighted path.
    ///
    /// `drum_mask` `[batch, 1]` flags the batch rows that are the **drum lane** (the lane
    /// axis is folded into the batch, so a row is one lane of one song). Its fingers train
    /// the flat drum-key head; every other row trains pitch class and octave. The two
    /// populations are disjoint by construction and each sub-segment's target is all-zero on
    /// the lanes that do not use it.
    ///
    /// # Shapes
    ///   - logits `[batch_size, sequence, fingers * finger_width]`
    ///   - targets `[batch_size, sequence, fingers * finger_width]`
    ///   - tick_weight `[batch_size, sequence]`; drum_mask `[batch_size, 1]`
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

        // per-tick weight broadcast over the tick's fingers → [b, rows, 1] (finger-major
        // rows are `sequence * fingers`, so expand per tick then flatten).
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
            // A falling edge is a rest whose predecessor sounded. Rows are tick-major with a
            // tick's fingers contiguous, so the previous tick is one `fingers`-wide row block
            // back; the window's first tick has no predecessor here and counts as not-falling.
            // Disjoint from `active` by construction (the finger rests now), so the two
            // weights add exactly: rest+falling → 1 + (pw − 1) = pw.
            let seq = rows / fingers;
            let a = active.clone().reshape([b, seq, fingers]);
            let zeros = Tensor::<3>::zeros([b, 1, fingers], &a.device()).cast(a.dtype());
            // a single-tick window has no predecessor at all ⇒ nothing falls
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

        // Which-note terms, each a weighted mean over its own population of ACTIVE fingers.
        let active_w = match &tick_weight_rows {
            Some(w) => active * w.clone(),
            None => active,
        };
        let (melodic_w, drum_w) = match drum_rows(drum_mask.as_ref(), b, rows) {
            Some(d) => (active_w.clone() * (d.clone().neg() + 1.), active_w * d),
            None => (active_w, Tensor::<3>::zeros([b, rows, 1], &device)),
        };
        // The octave logits arrive already corrected by the TARGET pitch class (the chain's
        // conditioning, applied in `IoAr::condition_logits`), so this really is
        // `−log P(octave | true pitch class)` and the two terms compose into the exact joint
        // NLL — not a product of independent marginals.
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

    /// `on*`: the which-note heads' confidence on the true key, averaged over the **active**
    /// fingers. Undiluted by the note-gate / rest slots (the whole point of the split).
    ///
    /// The chained joint, `P(pc) · P(octave | true pc)`, on melodic lanes and the flat
    /// `P(drum key)` on the drum lane — the probability the model puts on emitting exactly
    /// the right sound, comparable across the two lane kinds. Returns
    /// `(acc, active_count)`; `count == 0` ⇒ skip logging.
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
        // melodic: the chain multiplies; drum: one flat categorical.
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

    /// The per-factor breakdown behind [`key_acc_active`]: each axis's confidence on its own
    /// true class, over the active fingers of the lanes that use it. Returns
    /// `[(pitch class, count), (octave, count), (drum key, count)]`; a `count` of 0 means
    /// the population was empty (e.g. no drum lane in the batch) ⇒ skip logging.
    ///
    /// Reading them apart is how you tell *which* half of the chain is lagging: a high pitch
    /// class with a low octave is the model naming the right note in the wrong register,
    /// which is exactly the failure the chaining exists to let it fix.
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

    /// Note-gate **recall**: `E[σ(note gate)]` over the **active** fingers (did the note gate
    /// fire for the fingers that should sound). The omission-detection signal — low recall is
    /// missed notes (it directly drags the joint `act` half). Returns `(recall, active_count)`;
    /// `count == 0` ⇒ skip logging.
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

    /// Which folded batch rows **sound at all** in this window: `[b, 1]`, `1.0` where the row
    /// (one lane of one song) has at least one active finger on at least one valid tick.
    ///
    /// Its complement is a lane that is silent for the whole window — the population the
    /// sampled false-ON rate is worst on, and the one the aggregate metrics hide. Muted
    /// lanes are ~26% of the corpus's lane slots (4902 note-bearing lanes over 415 songs ⇒
    /// ~4.2 silent lanes per song) and carry `1/10`–`1/40` of a sounding lane's loss weight,
    /// so their note gate is the least supervised and the most audible.
    ///
    /// Window-local by construction: a lane that plays only later in the song reads as muted
    /// here, which is exactly what the metric asks — *did the model stay quiet where this
    /// window's data is quiet*.
    ///
    /// # Shapes
    ///   - targets `[batch_size, sequence, fingers * finger_width]`
    ///   - valid `[batch_size, sequence]` (optional; `0.0` on tail-fill ticks)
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

    /// The note gate's **silence metric** over one population of folded rows. It holds the
    /// total predicted ON mass on rest fingers, and the two populations that can normalize it.
    ///
    /// [`note_gate_specificity`] reports `1 − mass / rest_count`, which compresses the whole
    /// audible range into the last fraction of a percent: at 8 fingers × 16 lanes, 98%
    /// specificity is ~2.5 spurious note-ons per grid tick and 99.9% is ~0.13 — visually
    /// identical on a `[0, 100]` chart, 20× apart in what you hear. Keeping the raw mass lets
    /// the caller report the **count** instead, which is the quantity generation samples:
    /// the rollout draws `rng.random_bool(σ(note gate))` per finger, so `false_on_mass` per grid
    /// tick *is* the expected spurious note-ons per tick.
    pub struct NoteGateSilence {
        /// `Σ σ(note gate)` over the population's rest fingers.
        pub false_on_mass: Tensor<1>,
        /// `Σ 1` over those same rest fingers — [`note_gate_specificity`]'s denominator.
        pub rest_count: Tensor<1>,
        /// `Σ 1` over the population's `(row, tick)` cells. Lane-ticks, not grid ticks: a
        /// caller that knows the lane count divides by it to get grid ticks.
        pub lane_ticks: Tensor<1>,
    }

    /// [`NoteGateSilence`] over the rows `row_mask` selects (see [`voiced_row_mask`]).
    ///
    /// # Shapes
    ///   - logits / targets `[batch_size, sequence, fingers * finger_width]`
    ///   - row_mask `[batch_size, 1]`; valid `[batch_size, sequence]` (optional)
    pub fn note_gate_silence(
        logits: Tensor<3>,
        targets: Tensor<3>,
        fingers: usize,
        row_mask: Tensor<2>,
        valid: Option<Tensor<2>>,
    ) -> NoteGateSilence {
        let [b, seq, _w] = logits.dims();
        assert_eq!([b, 1], row_mask.dims());
        // per-(row, tick) membership in this population, minus the tail fill.
        let mut cell = row_mask.expand([b, seq]);
        if let Some(v) = valid {
            cell = cell * v;
        }
        let lane_ticks = cell.clone().sum();
        // finger-major rows are tick-major with a tick's fingers contiguous, so the per-tick
        // membership broadcasts the same way the per-tick loss weight does in `loss`.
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

    /// `sil*`: note-gate **specificity** — `E[1 − σ(note gate)]` over the **rest** fingers
    /// (note gate correctly off on silence). Replaces the old rest-finger softmax accuracy
    /// (the same quantity, now read straight off the note gate). Returns `(spec, rest_count)`;
    /// `count == 0` ⇒ skip logging.
    ///
    /// **Read this against [`NoteGateSilence`], not on its own** — see there for why a
    /// percentage hides the audible range.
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

    /// Per-tick **joint** (all-fingers) hard correctness under the chained argmax decode.
    ///
    /// Per finger the greedy decode emits `rest` when `σ(note gate) < 0.5` (i.e. `note gate ≤ 0`),
    /// else the key its coordinates name: on a melodic lane
    /// `argmax(pitch class)` together with `argmax(octave)`, on the drum lane
    /// `argmax(drum key)`. A finger is correct iff that symbol matches the target (both
    /// rest, or both on with the same key). `1.0` at a (batch, tick) only when *every*
    /// finger is correct. Compose with [`categorical::correct_per_tick`] on the instrument
    /// for the frontier metric.
    ///
    /// **Conditioning is exact here.** The octave logits arrive corrected by the *target*
    /// pitch class rather than the predicted one, which changes nothing: where the pitch
    /// class argmax is right the two corrections are the same table row, and where it is
    /// wrong the finger already fails on the pitch class.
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
        // Encode each finger's decoded SYMBOL as one number: `0` = rest, else `key + 1`.
        // Melodic keys number `octave · pc_bins + pc`, drum keys their vocabulary slot; a
        // lane is entirely one kind or the other, so the two encodings never meet within a
        // row. Computing each side's symbol keeps every op within one source's backend (no
        // cross-backend mix), and a single per-finger `.equal()` then folds note gate + key +
        // rest into one comparison.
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
        // Callers pass inner-backend tensors (this is a gradient-free metric), so both symbols
        // share the (non-autodiff) backend and the strict float `.equal()` is safe — no device
        // normalization. Symbols are exact small integers in f32 (0..=128), so it is exact.
        let correct = pred_symbol
            .equal(tgt_symbol)
            .float()
            .reshape([batch_size, sequence, fingers]);
        // product over fingers → 1.0 only when ALL fingers are correct at this tick.
        correct.prod_dim(2).reshape([batch_size, sequence])
    }
}

/// Per-finger **restrike** bit: a masked, positive-weighted binary output head.
///
/// The restrike segment is `note_on_fingers` sigmoid logits (one per note-on finger).
/// A finger's restrike bit means "the note held in this finger is being re-articulated
/// *now*" (a legato re-strike while note-on stays high). It is only meaningful where a
/// note actually sounds, so loss and metrics run over an **active mask** (1.0 on
/// fingers whose note-on target is a real key, 0.0 on rest fingers) — built from the
/// one-hot note-on target's `1 − class0` mass, exactly like the note-gate target of
/// [`note_gate_key`].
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

        let bce = (targets.clone().neg() + 1.) * logits.clone()
            - burn::tensor::activation::log_sigmoid(logits);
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

#[cfg(test)]
mod tests;
