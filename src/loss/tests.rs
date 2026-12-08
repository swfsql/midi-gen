//! Tests for `crate::loss`.

/// Numeric checks of the loss and accuracy functions of the output heads, on flex (CPU)
/// tensors. Each expected value comes by hand from the documented formula of the output head
/// (for example, a BCE at a zero logit is `ln 2`). Thus a regression in the math fails a test,
/// not only a change of shape.
mod numeric {
    use crate::loss::*;

    const LN2: f32 = core::f32::consts::LN_2;
    const TOL: f32 = 1e-5;

    fn scalar(t: Tensor<1>) -> f32 {
        t.into_scalar::<f32>()
    }

    // ---- binary cross-entropy ----

    #[test]
    fn bce_loss_at_zero_logit_is_ln2_regardless_of_target() {
        // `(1−t)·0 − log σ(0)` = `−ln 0.5` = `ln 2`, for either target.
        let logits = Tensor::<3>::zeros([1, 1, 4], &Device::default());
        let targets = Tensor::<3>::from_floats([[[1., 0., 1., 0.]]], &Device::default());
        assert!((scalar(binary_cross_entropy::bce_loss(logits, targets)) - LN2).abs() < TOL);
    }

    #[test]
    fn bce_loss_is_near_zero_for_a_confident_correct_prediction() {
        let logits = Tensor::<3>::from_floats([[[20., -20.]]], &Device::default());
        let targets = Tensor::<3>::from_floats([[[1., 0.]]], &Device::default());
        assert!(scalar(binary_cross_entropy::bce_loss(logits, targets)) < 1e-4);
    }

    #[test]
    fn bce_acc_maps_random_guess_to_zero_and_perfect_to_one() {
        // acc = 1 − (bce − 0)/(neg_entropy − 0). A random-guess bce == neg_entropy → 0.
        assert!((binary_cross_entropy::acc(LN2, LN2) - 0.0).abs() < TOL);
        assert!((binary_cross_entropy::acc(0.0, LN2) - 1.0).abs() < TOL);
        assert_eq!(LN2, binary_cross_entropy::random_guess_bce(LN2));
    }

    #[test]
    fn bce_loss_masked_averages_only_the_unmasked_elements() {
        // 3 elements at zero logit (each `ln 2`), but the middle one is masked out.
        // The masked mean divides the summed `ln 2`s by the mask sum (2), so it stays `ln 2`.
        let logits = Tensor::<3>::zeros([1, 1, 3], &Device::default());
        let targets = Tensor::<3>::from_floats([[[1., 0., 1.]]], &Device::default());
        let mask = Tensor::<3>::from_floats([[[1., 0., 1.]]], &Device::default());
        let got = scalar(binary_cross_entropy::bce_loss_masked(logits, targets, mask));
        assert!((got - LN2).abs() < TOL);
    }

    // ---- categorical NLL ----

    #[test]
    fn nll_loss_of_uniform_logits_is_ln_of_class_count() {
        // 2 equal logits ⇒ softmax 0.5 ⇒ NLL of the true class = ln 2.
        let logits = Tensor::<3>::zeros([1, 1, 2], &Device::default());
        let targets = Tensor::<3>::from_floats([[[1., 0.]]], &Device::default());
        assert!((scalar(categorical::nll_loss(logits, targets)) - LN2).abs() < TOL);
    }

    #[test]
    fn nll_loss_handles_a_soft_blended_target() {
        // The formula also takes a soft target (a distribution, not a one-hot).
        // logits [ln1, ln3] ⇒ softmax [0.25, 0.75]. soft target [0.5, 0.5].
        // NLL = −(0.5·ln0.25 + 0.5·ln0.75) = −0.5·(ln0.25 + ln0.75).
        let logits = Tensor::<3>::from_floats([[[1.0_f32.ln(), 3.0_f32.ln()]]], &Device::default());
        let targets = Tensor::<3>::from_floats([[[0.5, 0.5]]], &Device::default());
        let expected = -0.5 * (0.25_f32.ln() + 0.75_f32.ln());
        assert!((scalar(categorical::nll_loss(logits, targets)) - expected).abs() < TOL);
    }

    #[test]
    fn nll_acc_maps_random_guess_to_zero_and_perfect_to_one() {
        assert!((categorical::acc(LN2, LN2) - 0.0).abs() < TOL);
        assert!((categorical::acc(0.0, LN2) - 1.0).abs() < TOL);
    }

    #[test]
    fn correct_per_tick_is_the_argmax_match() {
        // tick0: pred argmax=1 == tgt argmax=1 → 1. tick1: pred argmax=0 != tgt=1 → 0.
        let logits = Tensor::<3>::from_floats([[[0.1, 0.9], [0.8, 0.2]]], &Device::default());
        let targets = Tensor::<3>::from_floats([[[0., 1.], [0., 1.]]], &Device::default());
        let got = categorical::correct_per_tick(logits, targets);
        assert_eq!([1, 2], got.dims());
        let v: Vec<f32> = got.into_data().iter::<f32>().collect();
        assert_eq!(vec![1.0, 0.0], v);
    }

    // ---- per-finger note-on helpers ----

    #[test]
    fn split_fingers_reshapes_finger_major() {
        // [b=1, seq=1, fingers*classes = 2*3] → [1, seq*fingers=2, classes=3].
        let x = Tensor::<3>::from_floats([[[0., 1., 2., 3., 4., 5.]]], &Device::default());
        let got = fingers::split_fingers(x, 2);
        assert_eq!([1, 2, 3], got.dims());
        let v: Vec<f32> = got.into_data().iter::<f32>().collect();
        // finger0 = [0,1,2], finger1 = [3,4,5].
        assert_eq!(vec![0., 1., 2., 3., 4., 5.], v);
    }

    #[test]
    fn active_tick_mask_flags_only_ticks_with_a_sounding_finger() {
        // 2 fingers, 3 columns (rest at 0). tick0: both rest → inactive. tick1: finger0
        // sounds a key → active.
        let targets = Tensor::<3>::from_floats(
            [[
                [1., 0., 0., 1., 0., 0.], // both rest
                [0., 1., 0., 1., 0., 0.], // finger0 on key, finger1 rest
            ]],
            &Device::default(),
        );
        let got = fingers::active_tick_mask(targets, 2);
        assert_eq!([1, 2], got.dims());
        let v: Vec<f32> = got.into_data().iter::<f32>().collect();
        assert_eq!(vec![0.0, 1.0], v);
    }

    // ---- the note gate and the key output heads ----

    /// A toy block of one finger: `[note gate | 2 pitch classes | 1 octave | 1 drum key]`,
    /// width 5.
    ///
    /// One octave keeps that factor a **single-class softmax**: its probability is always 1,
    /// and its NLL is 0. So each expectation below comes only from the note gate and the pitch
    /// class, and a hand can derive it. The tests still run the real chained code path.
    const TOY: note_gate_key::KeyLayout = note_gate_key::KeyLayout {
        fingers: 1,
        pc_bins: 2,
        octave_bins: 1,
        drum_bins: 1,
    };

    /// One finger. The target of tick0 is active (pitch class 1), and the target of tick1 is
    /// rest. Each note_gate_key metric reads this layout.
    fn note_gate_key_sample() -> (Tensor<3>, Tensor<3>) {
        let logits = Tensor::<3>::from_floats(
            [[
                [0., 0., 5., 0., 0.], // note gate 0 (σ=0.5), pitch classes [0,5] → pc1
                [0., 5., 0., 0., 0.], // note gate 0, pitch classes [5,0] → pc0
            ]],
            &Device::default(),
        );
        let targets = Tensor::<3>::from_floats(
            [[
                [0., 0., 1., 1., 0.], // active, pitch class 1, octave 0
                [1., 0., 0., 0., 0.], // rest
            ]],
            &Device::default(),
        );
        (logits, targets)
    }

    #[test]
    fn note_gate_recall_is_mean_sigmoid_over_active_fingers() {
        let (logits, targets) = note_gate_key_sample();
        // only tick0 is active. Its note-gate logit is 0 → σ(0) = 0.5.
        let (recall, count) = note_gate_key::note_gate_recall(logits, targets, 1);
        assert!((scalar(recall) - 0.5).abs() < TOL);
        assert_eq!(1.0, scalar(count));
    }

    #[test]
    fn note_gate_specificity_is_mean_one_minus_sigmoid_over_rest_fingers() {
        let (logits, targets) = note_gate_key_sample();
        // only tick1 rests. Note-gate logit 0 → 1 − σ(0) = 0.5.
        let (spec, count) = note_gate_key::note_gate_specificity(logits, targets, 1);
        assert!((scalar(spec) - 0.5).abs() < TOL);
        assert_eq!(1.0, scalar(count));
    }

    #[test]
    fn all_correct_per_tick_matches_the_greedy_note_gate_key_decode() {
        // With one octave, the key symbol is only the pitch class.
        // tick0: note gate 0 ⇒ on, pc argmax=1 ⇒ symbol 2. Target active pc1 ⇒ symbol 2 → correct.
        // tick1: note gate 0 ⇒ on, pc argmax=0 ⇒ symbol 1. Target rest ⇒ symbol 0 → wrong.
        let (logits, targets) = note_gate_key_sample();
        let got = note_gate_key::all_correct_per_tick(logits, targets, TOY, None);
        assert_eq!([1, 2], got.dims());
        let v: Vec<f32> = got.into_data().iter::<f32>().collect();
        assert_eq!(vec![1.0, 0.0], v);
    }

    /// A toy block with a REAL second factor and a real drum vocabulary:
    /// `[note gate | 2 pitch classes | 2 octaves | 2 drum keys]`, width 7.
    const TOY_CHAIN: note_gate_key::KeyLayout = note_gate_key::KeyLayout {
        fingers: 1,
        pc_bins: 2,
        octave_bins: 2,
        drum_bins: 2,
    };

    #[test]
    fn the_chained_nlls_sum_to_the_joint_key_nll() {
        // One active finger, all logits 0. The chain rule says
        //   −log P(key) = −log P(pitch class) − log P(octave | pitch class),
        // so the two terms must ADD to the joint. Here each factor is a uniform 2-way
        // softmax ⇒ 0.5 each, joint P(key) = 0.25, and −log 0.25 = 2·ln2. With the note-gate
        // BCE (−log σ(0) = ln2), the total is 3·ln2. The SUM carries the meaning. That is why
        // two narrow softmaxes lose nothing against one wide one.
        let logits = Tensor::<3>::zeros([1, 1, 7], &Device::default());
        // active, pitch class 0, octave 1, no drum coordinates
        let targets =
            Tensor::<3>::from_floats([[[0., 1., 0., 0., 1., 0., 0.]]], &Device::default());
        let loss = note_gate_key::loss(
            logits.clone(),
            targets.clone(),
            TOY_CHAIN,
            1.0,
            true,
            1.0,
            1.0,
            1.0,
            None,
            None,
        );
        assert!((scalar(loss) - 3.0 * LN2).abs() < TOL);
        // and the joint confidence metric is the PRODUCT of the two factors.
        let (acc, count) = note_gate_key::key_acc_active(logits, targets, TOY_CHAIN, None);
        assert!((scalar(acc) - 0.25).abs() < TOL);
        assert_eq!(1.0, scalar(count));
    }

    #[test]
    fn the_drum_lane_trains_its_flat_head_instead_of_the_pitch_class_chain() {
        // The two which-note populations are disjoint. A lane tick trains the chain of the pitch
        // class and the octave OR the flat drum vocabulary, never both. The logits and the note
        // gate are the same in both cases, so the difference is exactly the supervised factors.
        let device = Device::default();
        let logits = Tensor::<3>::zeros([1, 1, 7], &device);
        // melodic: active, pitch class 0, octave 1 ⇒ note gate ln2 + pc ln2 + octave ln2.
        let melodic_t = Tensor::<3>::from_floats([[[0., 1., 0., 0., 1., 0., 0.]]], &device);
        let melodic = note_gate_key::loss(
            logits.clone(),
            melodic_t,
            TOY_CHAIN,
            1.0,
            true,
            1.0,
            1.0,
            1.0,
            None,
            None,
        );
        assert!((scalar(melodic) - 3.0 * LN2).abs() < TOL);

        // drum: active, drum key 1 ⇒ note gate ln2 + drum ln2, and NOTHING from the pitch class
        // or the octave. Their population is empty, so those terms add 0. They do not score the
        // all-zero coordinates of the drum lane tick.
        let drum_t = Tensor::<3>::from_floats([[[0., 0., 0., 0., 0., 0., 1.]]], &device);
        let drum_mask = Tensor::<2>::from_floats([[1.0]], &device);
        let drum = note_gate_key::loss(
            logits.clone(),
            drum_t.clone(),
            TOY_CHAIN,
            1.0,
            true,
            1.0,
            1.0,
            1.0,
            None,
            Some(drum_mask.clone()),
        );
        assert!((scalar(drum) - 2.0 * LN2).abs() < TOL);

        // the per-factor metric reports the split. The drum population has the count, and the
        // melodic factors are empty (count 0 ⇒ the callers do not log them).
        let [(_, pc_count), (_, oct_count), (drum_acc, drum_count)] =
            note_gate_key::key_factor_acc(logits, drum_t, TOY_CHAIN, Some(drum_mask));
        assert_eq!(0.0, scalar(pc_count));
        assert_eq!(0.0, scalar(oct_count));
        assert_eq!(1.0, scalar(drum_count));
        assert!((scalar(drum_acc) - 0.5).abs() < TOL);
    }

    #[test]
    fn restrike_pos_weight_of_one_reduces_to_a_plain_masked_bce() {
        // all-active mask, zero logits, all targets 0 ⇒ every element is `ln 2`.
        let logits = Tensor::<3>::zeros([1, 1, 3], &Device::default());
        let targets = Tensor::<3>::zeros([1, 1, 3], &Device::default());
        let mask = Tensor::<3>::ones([1, 1, 3], &Device::default());
        let loss = restrike::bce_loss_masked_pos_weighted(logits, targets, mask, 1.0);
        assert!((scalar(loss) - LN2).abs() < TOL);
    }

    // ---- accuracy metrics ----

    #[test]
    fn bce_acc_target_is_half_at_a_zero_logit() {
        // σ(0)=0.5 ⇒ E[correct] = 0.5·t + 0.5·(1−t) = 0.5 for any target.
        let logits = Tensor::<3>::zeros([1, 1, 2], &Device::default());
        let targets = Tensor::<3>::from_floats([[[1., 0.]]], &Device::default());
        assert!((scalar(binary_cross_entropy::acc_target(logits, targets)) - 0.5).abs() < TOL);
    }

    #[test]
    fn categorical_acc_target_is_expected_true_class_prob() {
        // uniform 2-way logits ⇒ softmax 0.5 on the true class.
        let logits = Tensor::<3>::zeros([1, 1, 2], &Device::default());
        let targets = Tensor::<3>::from_floats([[[0., 1.]]], &Device::default());
        assert!((scalar(categorical::acc_target(logits, targets)) - 0.5).abs() < TOL);
    }

    #[test]
    fn nll_loss_masked_with_all_ones_mask_equals_plain_nll() {
        let logits = Tensor::<3>::zeros([1, 1, 2], &Device::default());
        let targets = Tensor::<3>::from_floats([[[1., 0.]]], &Device::default());
        let mask = Tensor::<3>::ones([1, 1, 2], &Device::default());
        assert!((scalar(categorical::nll_loss_masked(logits, targets, mask)) - LN2).abs() < TOL);
    }

    #[test]
    fn key_acc_active_reads_the_true_key_softmax_over_active_fingers() {
        // one active finger with EQUAL pitch-class logits ⇒ softmax 0.5 on the true class.
        // The single-class octave gives a factor of exactly 1.
        let logits = Tensor::<3>::from_floats([[[0.0, 2.0, 2.0, 0.0, 0.0]]], &Device::default());
        // active, pitch class 0, octave 0
        let targets = Tensor::<3>::from_floats([[[0., 1., 0., 1., 0.]]], &Device::default());
        let (acc, count) = note_gate_key::key_acc_active(logits, targets, TOY, None);
        assert!((scalar(acc) - 0.5).abs() < TOL);
        assert_eq!(1.0, scalar(count));
    }

    #[test]
    fn note_gate_key_loss_is_note_gate_bce_plus_masked_key_nll() {
        // one active finger, all logits 0:
        // - note-gate BCE = −log σ(0) = ln2
        // - pitch-class NLL over the 2 equal logits = −log 0.5 = ln2
        // - the NLL of the single-class octave = −log 1 = 0
        // - no drum lane ⇒ that term is 0 too
        // Total = 2·ln2. (The loss of these output heads is the note-gate sigmoid BCE + the
        // CHAINED which-note NLLs, not one wide softmax NLL.)
        let logits = Tensor::<3>::zeros([1, 1, 5], &Device::default());
        // active, pitch class 0, octave 0
        let targets = Tensor::<3>::from_floats([[[0., 1., 0., 1., 0.]]], &Device::default());
        let loss = note_gate_key::loss(logits, targets, TOY, 1.0, true, 1.0, 1.0, 1.0, None, None);
        assert!((scalar(loss) - 2.0 * LN2).abs() < TOL);
    }

    #[test]
    fn note_gate_key_loss_tick_weight_is_a_weighted_mean_over_ticks() {
        // 2 ticks, 1 finger, all logits 0. Tick0 is active (note-gate BCE ln2, key NLL ln2).
        // Tick1 is rest (note-gate BCE −log(1−σ(0)) = ln2, no key term). Tick weights [3, 1]:
        // - note gate = (3·ln2 + 1·ln2)/(3+1) = ln2. The BCEs of the elements are equal, so the
        //   weights do not show on the note gate.
        // - key = the weighted mean over the active mask = (3·ln2)/3 = ln2 ⇒ total = 2·ln2.
        // A CONSTANT weight must also have no effect. Both are checks by hand that the
        // normalization keeps the scale.
        let logits = Tensor::<3>::zeros([1, 2, 5], &Device::default());
        let targets = Tensor::<3>::from_floats(
            [[[0., 1., 0., 1., 0.], [1., 0., 0., 0., 0.]]],
            &Device::default(),
        );
        let w = Tensor::<2>::from_floats([[3., 1.]], &Device::default());
        let loss = note_gate_key::loss(
            logits.clone(),
            targets.clone(),
            TOY,
            1.0,
            true,
            1.0,
            1.0,
            1.0,
            Some(w),
            None,
        );
        assert!((scalar(loss) - 2.0 * LN2).abs() < TOL);
        // constant weight ⇒ the same as the path with no weight.
        let w2 = Tensor::<2>::from_floats([[2., 2.]], &Device::default());
        let weighted = scalar(note_gate_key::loss(
            logits.clone(),
            targets.clone(),
            TOY,
            1.0,
            true,
            1.0,
            1.0,
            1.0,
            Some(w2),
            None,
        ));
        let unweighted = scalar(note_gate_key::loss(
            logits, targets, TOY, 1.0, true, 1.0, 1.0, 1.0, None, None,
        ));
        assert!((weighted - unweighted).abs() < TOL);
    }

    #[test]
    fn note_gate_key_loss_tick_weight_shifts_the_note_gate_share() {
        // 2 ticks, 1 finger, both REST. The note-gate logit of tick0 is 2 (wrongly "on": BCE =
        // 2 − log σ(2) = 2 + softplus(−2)). The logit of tick1 is 0 (BCE = ln2). A 3× weight on
        // tick0 must pull the weighted mean toward the larger BCE of tick0:
        //   (3·b0 + 1·b1)/4  with  b0 = 2 + ln(1+e⁻²), b1 = ln2.
        let logits = Tensor::<3>::from_floats(
            [[[2., 0., 0., 0., 0.], [0., 0., 0., 0., 0.]]],
            &Device::default(),
        );
        let targets = Tensor::<3>::from_floats(
            [[[1., 0., 0., 0., 0.], [1., 0., 0., 0., 0.]]],
            &Device::default(),
        );
        let b0 = 2.0 + (1.0f32 + (-2.0f32).exp()).ln();
        let b1 = LN2;
        let expected = (3.0 * b0 + b1) / 4.0;
        let w = Tensor::<2>::from_floats([[3., 1.]], &Device::default());
        let loss = note_gate_key::loss(
            logits,
            targets,
            TOY,
            1.0,
            true,
            1.0,
            1.0,
            1.0,
            Some(w),
            None,
        );
        assert!((scalar(loss) - expected).abs() < TOL);
    }

    /// A window whose finger sounds on tick 0 and rests on tick 1: one falling edge. The
    /// second finger of tick 0 is a held rest, for contrast.
    fn released_finger_window() -> (Tensor<3>, Tensor<3>) {
        let device = Device::default();
        // 2 fingers × [rest | pc(2) | octave(1) | drum(1)] = 2 × 5 columns.
        // tick0: finger0 active (pitch class 0), finger1 rest. tick1: both rest.
        let targets = Tensor::<3>::from_floats(
            [[
                [0., 1., 0., 1., 0., /**/ 1., 0., 0., 0., 0.],
                [1., 0., 0., 0., 0., /**/ 1., 0., 0., 0., 0.],
            ]],
            &device,
        );
        // Each note-gate logit is 0 (BCE = ln2), except the logit of the released finger, at 2.
        // The model still says "on" after the note ended, so the term that the weight scales
        // is distinct.
        let logits = Tensor::<3>::from_floats(
            [[
                [0., 0., 0., 0., 0., /**/ 0., 0., 0., 0., 0.],
                [2., 0., 0., 0., 0., /**/ 0., 0., 0., 0., 0.],
            ]],
            &device,
        );
        (logits, targets)
    }

    const TOY_TWO: note_gate_key::KeyLayout = note_gate_key::KeyLayout {
        fingers: 2,
        pc_bins: 2,
        octave_bins: 1,
        drum_bins: 1,
    };

    #[test]
    fn covering_releases_weights_a_falling_edge_like_a_positive() {
        // The note-gate BCE is a weighted mean over the 4 finger ticks, with `pos_weight = P`.
        // - tick0 finger0 ACTIVE   → P, bce = ln2
        // - tick0 finger1 rest     → 1, bce = ln2
        // - tick1 finger0 FALLING  → 1 (control) or P (covered), bce = softplus(2)
        // - tick1 finger1 rest     → 1, bce = ln2
        // The key NLL adds a constant here (one active finger, uniform 2-way pitch class ⇒
        // ln2 on both paths). So the difference is exactly the new weight of the note-gate term.
        let (logits, targets) = released_finger_window();
        let p = 4.0f32;
        let fall = 2.0f32 + (1.0f32 + (-2.0f32).exp()).ln(); // softplus(2)
        let key = LN2; // pitch class NLL on the single active finger
        let control = (p * LN2 + LN2 + fall + LN2) / (p + 3.0) + key;
        let covered = (p * LN2 + LN2 + p * fall + LN2) / (2.0 * p + 2.0) + key;
        let run = |covers| {
            scalar(note_gate_key::loss(
                logits.clone(),
                targets.clone(),
                TOY_TWO,
                p,
                covers,
                1.0,
                1.0,
                1.0,
                None,
                None,
            ))
        };
        assert!((run(false) - control).abs() < TOL, "control: {}", run(false));
        assert!((run(true) - covered).abs() < TOL, "covered: {}", run(true));
        // …and the covered path gives more weight to the release that the model did not learn.
        // That is the purpose: the same wrong logit costs more.
        assert!(run(true) > run(false));
    }

    #[test]
    fn a_held_rest_is_not_a_falling_edge() {
        // Both ticks rest from start to end. Nothing fell, so the knob cannot change a thing.
        // This keeps it from an "up-weight of the silence".
        let device = Device::default();
        let targets = Tensor::<3>::from_floats(
            [[
                [1., 0., 0., 0., 0., /**/ 1., 0., 0., 0., 0.],
                [1., 0., 0., 0., 0., /**/ 1., 0., 0., 0., 0.],
            ]],
            &device,
        );
        let logits = Tensor::<3>::from_floats(
            [[
                [2., 0., 0., 0., 0., /**/ 0., 0., 0., 0., 0.],
                [0., 0., 0., 0., 0., /**/ 1., 0., 0., 0., 0.],
            ]],
            &device,
        );
        let run = |covers| {
            scalar(note_gate_key::loss(
                logits.clone(),
                targets.clone(),
                TOY_TWO,
                4.0,
                covers,
                1.0,
                1.0,
                1.0,
                None,
                None,
            ))
        };
        assert!((run(true) - run(false)).abs() < TOL);
    }

    #[test]
    fn a_rising_edge_keeps_its_own_weight() {
        // tick0 rest → tick1 ACTIVE. The onset is a note-gate positive and already carries the
        // positive weight. The knob must not double it (a finger cannot rise and fall at once).
        let device = Device::default();
        let targets = Tensor::<3>::from_floats(
            [[
                [1., 0., 0., 0., 0., /**/ 1., 0., 0., 0., 0.],
                [0., 1., 0., 1., 0., /**/ 1., 0., 0., 0., 0.],
            ]],
            &device,
        );
        let logits = Tensor::<3>::zeros([1, 2, 10], &device);
        let run = |covers| {
            scalar(note_gate_key::loss(
                logits.clone(),
                targets.clone(),
                TOY_TWO,
                4.0,
                covers,
                1.0,
                1.0,
                1.0,
                None,
                None,
            ))
        };
        assert!((run(true) - run(false)).abs() < TOL);
    }

    #[test]
    fn the_windows_first_tick_has_no_predecessor_to_fall_from() {
        // A single-tick window: the finger rests. This call has no earlier tick that could
        // sound, so the rest must read as a held rest, not as a release.
        let device = Device::default();
        let targets =
            Tensor::<3>::from_floats([[[1., 0., 0., 0., 0., 1., 0., 0., 0., 0.]]], &device);
        let logits = Tensor::<3>::from_floats([[[2., 0., 0., 0., 0., 0., 0., 0., 0., 0.]]], &device);
        let run = |covers| {
            scalar(note_gate_key::loss(
                logits.clone(),
                targets.clone(),
                TOY_TWO,
                4.0,
                covers,
                1.0,
                1.0,
                1.0,
                None,
                None,
            ))
        };
        assert!((run(true) - run(false)).abs() < TOL);
        // both fingers rest, with weight 1 each ⇒ the plain mean of the two BCEs
        let expected = (2.0 + (1.0f32 + (-2.0f32).exp()).ln() + LN2) / 2.0;
        assert!((run(true) - expected).abs() < TOL);
    }

    // ---- the silence split into sounding and muted lanes ----

    /// Two folded rows (= two lanes) × two ticks × two fingers, in the block layout of
    /// `TOY_TWO`. Row 0 **sounds** (finger 0 active on tick 0). Row 1 is **muted** in the whole
    /// window. Each note-gate logit is 0, so `σ = 0.5` everywhere, and each expectation below
    /// is a count.
    fn two_lane_window() -> (Tensor<3>, Tensor<3>) {
        let device = Device::default();
        let targets = Tensor::<3>::from_floats(
            [
                // row 0: tick0 finger0 active (pitch class 0), all else rest
                [
                    [0., 1., 0., 1., 0., /**/ 1., 0., 0., 0., 0.],
                    [1., 0., 0., 0., 0., /**/ 1., 0., 0., 0., 0.],
                ],
                // row 1: all four finger ticks rest
                [
                    [1., 0., 0., 0., 0., /**/ 1., 0., 0., 0., 0.],
                    [1., 0., 0., 0., 0., /**/ 1., 0., 0., 0., 0.],
                ],
            ],
            &device,
        );
        let logits = Tensor::<3>::zeros([2, 2, 10], &device);
        (logits, targets)
    }

    #[test]
    fn voiced_row_mask_flags_the_rows_that_sound_somewhere_in_the_window() {
        let (_, targets) = two_lane_window();
        let got = note_gate_key::voiced_row_mask(targets, TOY_TWO.fingers, None);
        assert_eq!([2, 1], got.dims());
        let v: Vec<f32> = got.into_data().iter::<f32>().collect();
        assert_eq!(vec![1.0, 0.0], v);
    }

    #[test]
    fn a_rows_only_onset_landing_on_the_tail_fill_reads_as_muted() {
        // The single active finger of row 0 is on tick 0. With tick 0 not valid, nothing of
        // the row sounds, so it joins the muted population. Each other metric of a window
        // follows the same rule for the tail fill.
        let (_, targets) = two_lane_window();
        let valid = Tensor::<2>::from_floats([[0., 1.], [1., 1.]], &Device::default());
        let got = note_gate_key::voiced_row_mask(targets, TOY_TWO.fingers, Some(valid));
        let v: Vec<f32> = got.into_data().iter::<f32>().collect();
        assert_eq!(vec![0.0, 0.0], v);
    }

    #[test]
    fn note_gate_silence_counts_the_sampled_on_mass_over_a_rows_population() {
        let (logits, targets) = two_lane_window();
        let voiced = note_gate_key::voiced_row_mask(targets.clone(), TOY_TWO.fingers, None);
        let muted = voiced.clone().neg() + 1.;
        let g = |rows| {
            note_gate_key::note_gate_silence(
                logits.clone(),
                targets.clone(),
                TOY_TWO.fingers,
                rows,
                None,
            )
        };
        let (v, m) = (g(voiced), g(muted));
        // row 0 has 4 finger ticks, and 1 of them is active ⇒ 3 rest. Row 1 has all 4.
        assert_eq!(3.0, scalar(v.rest_count));
        assert_eq!(4.0, scalar(m.rest_count));
        // every note-gate logit is 0 ⇒ σ = 0.5 on each rest finger.
        assert!((scalar(v.false_on_mass) - 1.5).abs() < TOL);
        assert!((scalar(m.false_on_mass) - 2.0).abs() < TOL);
        // 2 ticks per row, and the two populations partition the rows.
        assert_eq!(2.0, scalar(v.lane_ticks));
        assert_eq!(2.0, scalar(m.lane_ticks));
    }

    #[test]
    fn the_two_silence_populations_partition_the_aggregate_specificity() {
        // The split must be a decomposition, not a second opinion. The pooled
        // `1 − mass / rest_count` must give `note_gate_specificity` exactly.
        let (logits, targets) = two_lane_window();
        let voiced = note_gate_key::voiced_row_mask(targets.clone(), TOY_TWO.fingers, None);
        let muted = voiced.clone().neg() + 1.;
        let g = |rows| {
            note_gate_key::note_gate_silence(
                logits.clone(),
                targets.clone(),
                TOY_TWO.fingers,
                rows,
                None,
            )
        };
        let (v, m) = (g(voiced), g(muted));
        let mass = scalar(v.false_on_mass) + scalar(m.false_on_mass);
        let rest = scalar(v.rest_count) + scalar(m.rest_count);
        let (spec, count) = note_gate_key::note_gate_specificity(logits, targets, TOY_TWO.fingers);
        assert_eq!(scalar(count), rest);
        assert!((scalar(spec) - (1. - mass / rest)).abs() < TOL);
    }

    #[test]
    fn note_gate_silence_drops_tail_fill_ticks_from_both_populations() {
        let (logits, targets) = two_lane_window();
        // In both rows, tick 1 is tail fill: 2 valid lane ticks stay, one in each row.
        let valid = Tensor::<2>::from_floats([[1., 0.], [1., 0.]], &Device::default());
        let voiced =
            note_gate_key::voiced_row_mask(targets.clone(), TOY_TWO.fingers, Some(valid.clone()));
        let g = |rows| {
            note_gate_key::note_gate_silence(
                logits.clone(),
                targets.clone(),
                TOY_TWO.fingers,
                rows,
                Some(valid.clone()),
            )
        };
        let (v, m) = (g(voiced.clone()), g(voiced.neg() + 1.));
        // tick 0 of row 0: finger0 active, finger1 rest ⇒ 1 rest. tick 0 of row 1: 2 rest.
        assert_eq!(1.0, scalar(v.rest_count));
        assert_eq!(2.0, scalar(m.rest_count));
        assert_eq!(1.0, scalar(v.lane_ticks));
        assert_eq!(1.0, scalar(m.lane_ticks));
    }

    #[test]
    fn restrike_recall_specificity_split_active_positives_and_negatives() {
        // 2 active fingers: finger0 restrike=1, finger1 restrike=0. Both restrike logits are 0.
        let logits = Tensor::<3>::zeros([1, 1, 2], &Device::default());
        let targets = Tensor::<3>::from_floats([[[1., 0.]]], &Device::default());
        let mask = Tensor::<3>::ones([1, 1, 2], &Device::default());
        let (recall, pos, spec, neg) = restrike::recall_specificity(logits, targets, mask);
        assert!((scalar(recall) - 0.5).abs() < TOL); // σ(0) over the one positive
        assert_eq!(1.0, scalar(pos));
        assert!((scalar(spec) - 0.5).abs() < TOL); // 1−σ(0) over the one negative
        assert_eq!(1.0, scalar(neg));
    }
}

/// Pins of **intended** burn 0.22.1 behaviour around an Int/Bool → Float cast (see
/// the Code rules of `CLAUDE.md`, and §2 of burn-stack's
/// `docs/burn/autodiff-semantics.md`).
///
/// - **Int and bool tensors carry the autodiff context, by design.** An `argmax` or a
///   comparison of an autodiff tensor gives an int/bool tensor. Autodiff never tracks it, but
///   it still holds the enabled context, so the cast back to float lands on autodiff. See
///   `*_carries_the_autodiff_context`.
/// - **The rule that this pins:** apply `inner()` BEFORE an argmax or a comparison that a
///   cast to float follows, and the whole chain stays plain. See `taking_down_before_*`. Each
///   metric chain in the codebase follows it.
/// - **Control:** a plain-origin tensor stays plain through the cast.
mod int_and_bool_carry_the_autodiff_context {
    use burn::prelude::*;

    fn ad_device() -> Device {
        Device::default().autodiff()
    }

    fn sample(device: &Device) -> Tensor<2> {
        Tensor::<2>::from_floats([[0.0f32, 1.0], [2.0, 0.5]], device)
    }

    #[test]
    fn an_argmax_carries_the_autodiff_context_so_its_float_cast_stays_on_autodiff() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.is_autodiff());
        let x_idx = x.argmax(1); // float->int: untracked, but it holds the enabled context
        assert!(x_idx.device().is_autodiff());
        let x_idx = x_idx.float(); // int->float
        assert!(
            x_idx.is_autodiff(),
            "an int tensor of autodiff origin carries the context into its float cast"
        );
    }

    #[test]
    fn taking_down_before_an_argmax_keeps_the_float_cast_plain() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.is_autodiff());
        let x = x.inner(); // after `inner()`: plain
        assert!(!x.is_autodiff());
        let x_idx = x.argmax(1); // float->int
        assert!(!x_idx.device().is_autodiff());
        let x_idx = x_idx.float(); // int->float
        assert!(!x_idx.is_autodiff()); // plain: there is no context to carry
    }

    #[test]
    fn a_comparison_carries_the_autodiff_context_so_its_float_cast_stays_on_autodiff() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.is_autodiff());
        let x_mask = x.greater_equal_elem(1.0); // float->bool: untracked, enabled context
        assert!(x_mask.device().is_autodiff());
        let x_mask = x_mask.float(); // bool->float
        assert!(
            x_mask.is_autodiff(),
            "a bool tensor of autodiff origin carries the context into its float cast"
        );
    }

    #[test]
    fn taking_down_before_a_comparison_keeps_the_float_cast_plain() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.is_autodiff());
        let x = x.inner(); // after `inner()`: plain
        assert!(!x.is_autodiff());
        let x_mask = x.greater_equal_elem(1.0); // float->bool
        assert!(!x_mask.device().is_autodiff());
        let x_mask = x_mask.float(); // bool->float
        assert!(!x_mask.is_autodiff()); // plain: there is no context to carry
    }

    #[test]
    fn a_plain_origin_stays_plain_through_the_cast() {
        let x = sample(&Device::default()); // (plain)
        assert!(!x.is_autodiff());
        let x_idx = x.argmax(1); // float->int (plain)
        assert!(!x_idx.device().is_autodiff());
        let x_idx = x_idx.float(); // int->float
        assert!(!x_idx.is_autodiff());
    }
}
