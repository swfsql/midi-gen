//! Tests for `crate::loss`.

/// Hand-computable numeric checks of the loss/accuracy heads (flex/CPU tensors). Every
/// expected value is derived by hand from the head's documented formula (e.g. a BCE at a
/// zero logit is `ln 2`), so a regression in the math — not just a shape change — trips.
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
        // acc = 1 − (bce − 0)/(neg_entropy − 0); a random-guess bce == neg_entropy → 0.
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
        // the AR trains on soft targets (a codebook prob distribution, not a one-hot).
        // logits [ln1, ln3] ⇒ softmax [0.25, 0.75]; soft target [0.5, 0.5].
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
        // tick0 pred argmax=1 == tgt argmax=1 → 1; tick1 pred argmax=0 != tgt=1 → 0.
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
        // 2 fingers, 3 classes (rest at 0). tick0: both rest → inactive; tick1: finger0
        // sounds key → active.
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

    // ---- gate×key head ----

    /// A toy per-finger block: `[gate | 2 pitch classes | 1 octave | 1 drum key]`, width 5.
    ///
    /// One octave keeps that factor a **single-class softmax** — always probability 1, NLL 0
    /// — so every expectation below reduces to the gate + pitch-class arithmetic and stays
    /// hand-derivable, while still exercising the real chained code path.
    const TOY: gate_key::KeyLayout = gate_key::KeyLayout {
        fingers: 1,
        pc_bins: 2,
        octave_bins: 1,
        drum_bins: 1,
    };

    /// One finger. tick0 target active (pitch class 1), tick1 target rest — the layout every
    /// gate_key metric consumes.
    fn gate_key_sample() -> (Tensor<3>, Tensor<3>) {
        let logits = Tensor::<3>::from_floats(
            [[
                [0., 0., 5., 0., 0.], // gate 0 (σ=0.5), pitch classes [0,5] → pc1
                [0., 5., 0., 0., 0.], // gate 0, pitch classes [5,0] → pc0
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
    fn gate_recall_is_mean_sigmoid_over_active_fingers() {
        let (logits, targets) = gate_key_sample();
        // only tick0 is active; its gate logit is 0 → σ(0) = 0.5.
        let (recall, count) = gate_key::gate_recall(logits, targets, 1);
        assert!((scalar(recall) - 0.5).abs() < TOL);
        assert_eq!(1.0, scalar(count));
    }

    #[test]
    fn gate_specificity_is_mean_one_minus_sigmoid_over_rest_fingers() {
        let (logits, targets) = gate_key_sample();
        // only tick1 rests; gate logit 0 → 1 − σ(0) = 0.5.
        let (spec, count) = gate_key::gate_specificity(logits, targets, 1);
        assert!((scalar(spec) - 0.5).abs() < TOL);
        assert_eq!(1.0, scalar(count));
    }

    #[test]
    fn all_correct_per_tick_matches_the_greedy_gate_key_decode() {
        // With one octave the key symbol is just the pitch class.
        // tick0: gate 0 ⇒ on, pc argmax=1 ⇒ symbol 2; target active pc1 ⇒ symbol 2 → correct.
        // tick1: gate 0 ⇒ on, pc argmax=0 ⇒ symbol 1; target rest ⇒ symbol 0 → wrong.
        let (logits, targets) = gate_key_sample();
        let got = gate_key::all_correct_per_tick(logits, targets, TOY, None);
        assert_eq!([1, 2], got.dims());
        let v: Vec<f32> = got.into_data().iter::<f32>().collect();
        assert_eq!(vec![1.0, 0.0], v);
    }

    /// A toy block with a REAL second factor and a real drum vocabulary:
    /// `[gate | 2 pitch classes | 2 octaves | 2 drum keys]`, width 7.
    const TOY_CHAIN: gate_key::KeyLayout = gate_key::KeyLayout {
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
        // softmax ⇒ 0.5 each, joint P(key) = 0.25, and −log 0.25 = 2·ln2. With the gate BCE
        // (−log σ(0) = ln2) on top the total is 3·ln2 — and it is the SUM that carries the
        // meaning, which is exactly why two narrow softmaxes lose nothing to one wide one.
        let logits = Tensor::<3>::zeros([1, 1, 7], &Device::default());
        // active, pitch class 0, octave 1, no drum coordinates
        let targets =
            Tensor::<3>::from_floats([[[0., 1., 0., 0., 1., 0., 0.]]], &Device::default());
        let loss = gate_key::loss(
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
        // and the joint confidence readout is the PRODUCT of the two factors.
        let (acc, count) = gate_key::key_acc_active(logits, targets, TOY_CHAIN, None);
        assert!((scalar(acc) - 0.25).abs() < TOL);
        assert_eq!(1.0, scalar(count));
    }

    #[test]
    fn the_drum_lane_trains_its_flat_head_instead_of_the_pitch_class_chain() {
        // The two which-note populations are disjoint: a lane-tick trains the pitch class +
        // octave chain OR the flat drum vocabulary, never both. Same logits and gate either
        // way, so the difference is exactly which factors are supervised.
        let device = Device::default();
        let logits = Tensor::<3>::zeros([1, 1, 7], &device);
        // melodic: active, pitch class 0, octave 1 ⇒ gate ln2 + pc ln2 + octave ln2.
        let melodic_t = Tensor::<3>::from_floats([[[0., 1., 0., 0., 1., 0., 0.]]], &device);
        let melodic = gate_key::loss(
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

        // drum: active, drum slot 1 ⇒ gate ln2 + drum ln2, and NOTHING from pitch class or
        // octave — their population is empty, so those terms contribute 0 rather than
        // scoring the drum row's all-zero coordinates.
        let drum_t = Tensor::<3>::from_floats([[[0., 0., 0., 0., 0., 0., 1.]]], &device);
        let drum_mask = Tensor::<2>::from_floats([[1.0]], &device);
        let drum = gate_key::loss(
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

        // the per-factor readout reports the split: the drum population has the count, the
        // melodic factors are empty (count 0 ⇒ callers skip logging them).
        let [(_, pc_count), (_, oct_count), (drum_acc, drum_count)] =
            gate_key::key_factor_acc(logits, drum_t, TOY_CHAIN, Some(drum_mask));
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

    // ---- accuracy readouts ----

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
        // one active finger with EQUAL pitch-class logits ⇒ softmax 0.5 on the true class;
        // the single-class octave contributes a factor of exactly 1.
        let logits = Tensor::<3>::from_floats([[[0.0, 2.0, 2.0, 0.0, 0.0]]], &Device::default());
        // active, pitch class 0, octave 0
        let targets = Tensor::<3>::from_floats([[[0., 1., 0., 1., 0.]]], &Device::default());
        let (acc, count) = gate_key::key_acc_active(logits, targets, TOY, None);
        assert!((scalar(acc) - 0.5).abs() < TOL);
        assert_eq!(1.0, scalar(count));
    }

    #[test]
    fn gate_key_loss_is_gate_bce_plus_masked_key_nll() {
        // one active finger, all logits 0: gate BCE = −log σ(0) = ln2; pitch-class NLL over
        // the 2 equal logits = −log 0.5 = ln2; the single-class octave NLL is −log 1 = 0;
        // no drum lane ⇒ that term is 0 too. Total = 2·ln2. (The head's loss is
        // gate-sigmoid-BCE + the CHAINED which-note NLLs, not one wide softmax NLL.)
        let logits = Tensor::<3>::zeros([1, 1, 5], &Device::default());
        // active, pitch class 0, octave 0
        let targets = Tensor::<3>::from_floats([[[0., 1., 0., 1., 0.]]], &Device::default());
        let loss = gate_key::loss(logits, targets, TOY, 1.0, true, 1.0, 1.0, 1.0, None, None);
        assert!((scalar(loss) - 2.0 * LN2).abs() < TOL);
    }

    #[test]
    fn gate_key_loss_tick_weight_is_a_weighted_mean_over_ticks() {
        // 2 ticks, 1 finger, all logits 0. Tick0 active (gate BCE ln2, key NLL ln2),
        // tick1 rest (gate BCE −log(1−σ(0)) = ln2, no key contribution). Tick weights
        // [3, 1]: gate = (3·ln2 + 1·ln2)/(3+1) = ln2 (per-element BCEs are equal, so the
        // weighting is invisible on the gate); key = weighted mean over the active mask
        // = (3·ln2)/3 = ln2 ⇒ total = 2·ln2. A CONSTANT weight must also be a no-op:
        // both are hand-derivable checks that the normalization keeps the scale.
        let logits = Tensor::<3>::zeros([1, 2, 5], &Device::default());
        let targets = Tensor::<3>::from_floats(
            [[[0., 1., 0., 1., 0.], [1., 0., 0., 0., 0.]]],
            &Device::default(),
        );
        let w = Tensor::<2>::from_floats([[3., 1.]], &Device::default());
        let loss = gate_key::loss(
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
        // constant weight ⇒ identical to the unweighted path.
        let w2 = Tensor::<2>::from_floats([[2., 2.]], &Device::default());
        let weighted = scalar(gate_key::loss(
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
        let unweighted = scalar(gate_key::loss(
            logits, targets, TOY, 1.0, true, 1.0, 1.0, 1.0, None, None,
        ));
        assert!((weighted - unweighted).abs() < TOL);
    }

    #[test]
    fn gate_key_loss_tick_weight_shifts_the_gate_share() {
        // 2 ticks, 1 finger, both REST. Tick0's gate logit is 2 (wrongly "on": BCE =
        // 2 − log σ(2) = 2 + softplus(−2)), tick1's is 0 (BCE = ln2). Weighting tick0 3×
        // must pull the weighted mean toward tick0's larger BCE:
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
        let loss = gate_key::loss(logits, targets, TOY, 1.0, true, 1.0, 1.0, 1.0, Some(w), None);
        assert!((scalar(loss) - expected).abs() < TOL);
    }

    /// A window whose finger sounds on tick 0 and rests on tick 1 — one falling edge, and a
    /// held rest on tick 0's second finger to contrast against.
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
        // every gate logit 0 (BCE = ln2) except the released finger's, at 2 — the model
        // still saying "on" after the note ended, so the term the weight scales is distinct.
        let logits = Tensor::<3>::from_floats(
            [[
                [0., 0., 0., 0., 0., /**/ 0., 0., 0., 0., 0.],
                [2., 0., 0., 0., 0., /**/ 0., 0., 0., 0., 0.],
            ]],
            &device,
        );
        (logits, targets)
    }

    const TOY_TWO: gate_key::KeyLayout = gate_key::KeyLayout {
        fingers: 2,
        pc_bins: 2,
        octave_bins: 1,
        drum_bins: 1,
    };

    #[test]
    fn covering_releases_weights_a_falling_edge_like_a_positive() {
        // The gate BCE is a weighted mean over the 4 finger-ticks. With `pos_weight = P`:
        //   tick0 finger0 ACTIVE   → P, bce = ln2
        //   tick0 finger1 rest     → 1, bce = ln2
        //   tick1 finger0 FALLING  → 1 (control) or P (covered), bce = softplus(2)
        //   tick1 finger1 rest     → 1, bce = ln2
        // The key NLL adds a constant here (one active finger, uniform 2-way pitch class ⇒
        // ln2 on both paths), so the difference is exactly the gate term's re-weighting.
        let (logits, targets) = released_finger_window();
        let p = 4.0f32;
        let fall = 2.0f32 + (1.0f32 + (-2.0f32).exp()).ln(); // softplus(2)
        let key = LN2; // pitch class NLL on the single active finger
        let control = (p * LN2 + LN2 + fall + LN2) / (p + 3.0) + key;
        let covered = (p * LN2 + LN2 + p * fall + LN2) / (2.0 * p + 2.0) + key;
        let run = |covers| {
            scalar(gate_key::loss(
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
        // …and the covered path weighs the un-learned release more heavily, which is the
        // entire point: the same wrong logit costs more.
        assert!(run(true) > run(false));
    }

    #[test]
    fn a_held_rest_is_not_a_falling_edge() {
        // Both ticks rest throughout: nothing fell, so the knob cannot change a thing. This
        // is what keeps it from becoming "up-weight silence".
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
            scalar(gate_key::loss(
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
        // tick0 rest → tick1 ACTIVE. The onset is a gate positive and already carries the
        // pos-weight; the knob must not double it (a finger cannot rise and fall at once).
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
            scalar(gate_key::loss(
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
        // A single-tick window: the finger rests, and there is no earlier tick in this call
        // to have sounded, so it must read as a held rest rather than a release.
        let device = Device::default();
        let targets =
            Tensor::<3>::from_floats([[[1., 0., 0., 0., 0., 1., 0., 0., 0., 0.]]], &device);
        let logits = Tensor::<3>::from_floats([[[2., 0., 0., 0., 0., 0., 0., 0., 0., 0.]]], &device);
        let run = |covers| {
            scalar(gate_key::loss(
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
        // both fingers rest, weight 1 each ⇒ the plain mean of the two BCEs
        let expected = (2.0 + (1.0f32 + (-2.0f32).exp()).ln() + LN2) / 2.0;
        assert!((run(true) - expected).abs() < TOL);
    }

    // ---- the lane-kind silence split ----

    /// Two folded rows (= two lanes) × two ticks × two fingers, `TOY_TWO`'s block layout.
    /// Row 0 **sounds** (finger 0 active on tick 0); row 1 is **silent throughout**. Every
    /// gate logit is 0, so `σ = 0.5` everywhere and every expectation below is a count.
    fn two_lane_window() -> (Tensor<3>, Tensor<3>) {
        let device = Device::default();
        let targets = Tensor::<3>::from_floats(
            [
                // row 0: tick0 finger0 active (pitch class 0), everything else rest
                [
                    [0., 1., 0., 1., 0., /**/ 1., 0., 0., 0., 0.],
                    [1., 0., 0., 0., 0., /**/ 1., 0., 0., 0., 0.],
                ],
                // row 1: all four finger-ticks rest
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
        let got = gate_key::voiced_row_mask(targets, TOY_TWO.fingers, None);
        assert_eq!([2, 1], got.dims());
        let v: Vec<f32> = got.into_data().iter::<f32>().collect();
        assert_eq!(vec![1.0, 0.0], v);
    }

    #[test]
    fn a_rows_only_onset_landing_on_padding_reads_as_muted() {
        // Row 0's single active finger is on tick 0; zeroing tick 0's validity leaves the row
        // with nothing sounding, so it joins the muted population — the same freeze/padding
        // rule every other windowed readout follows.
        let (_, targets) = two_lane_window();
        let valid = Tensor::<2>::from_floats([[0., 1.], [1., 1.]], &Device::default());
        let got = gate_key::voiced_row_mask(targets, TOY_TWO.fingers, Some(valid));
        let v: Vec<f32> = got.into_data().iter::<f32>().collect();
        assert_eq!(vec![0.0, 0.0], v);
    }

    #[test]
    fn gate_silence_counts_the_sampled_on_mass_over_a_rows_population() {
        let (logits, targets) = two_lane_window();
        let voiced = gate_key::voiced_row_mask(targets.clone(), TOY_TWO.fingers, None);
        let muted = voiced.clone().neg() + 1.;
        let g = |rows| {
            gate_key::gate_silence(logits.clone(), targets.clone(), TOY_TWO.fingers, rows, None)
        };
        let (v, m) = (g(voiced), g(muted));
        // row 0 has 4 finger-ticks of which 1 is active ⇒ 3 rest; row 1 has all 4.
        assert_eq!(3.0, scalar(v.rest_count));
        assert_eq!(4.0, scalar(m.rest_count));
        // every gate logit is 0 ⇒ σ = 0.5 on each rest finger.
        assert!((scalar(v.false_on_mass) - 1.5).abs() < TOL);
        assert!((scalar(m.false_on_mass) - 2.0).abs() < TOL);
        // 2 ticks per row, and the two populations partition the rows.
        assert_eq!(2.0, scalar(v.lane_ticks));
        assert_eq!(2.0, scalar(m.lane_ticks));
    }

    #[test]
    fn the_two_silence_populations_partition_the_aggregate_specificity() {
        // The split must be a decomposition, not a second opinion: the pooled
        // `1 − mass / rest_count` has to reproduce `gate_specificity` exactly.
        let (logits, targets) = two_lane_window();
        let voiced = gate_key::voiced_row_mask(targets.clone(), TOY_TWO.fingers, None);
        let muted = voiced.clone().neg() + 1.;
        let g = |rows| {
            gate_key::gate_silence(logits.clone(), targets.clone(), TOY_TWO.fingers, rows, None)
        };
        let (v, m) = (g(voiced), g(muted));
        let mass = scalar(v.false_on_mass) + scalar(m.false_on_mass);
        let rest = scalar(v.rest_count) + scalar(m.rest_count);
        let (spec, count) = gate_key::gate_specificity(logits, targets, TOY_TWO.fingers);
        assert_eq!(scalar(count), rest);
        assert!((scalar(spec) - (1. - mass / rest)).abs() < TOL);
    }

    #[test]
    fn gate_silence_drops_padded_ticks_from_both_populations() {
        let (logits, targets) = two_lane_window();
        // hold-pad tick 1 out of both rows: 2 valid lane-ticks left, one per row.
        let valid = Tensor::<2>::from_floats([[1., 0.], [1., 0.]], &Device::default());
        let voiced =
            gate_key::voiced_row_mask(targets.clone(), TOY_TWO.fingers, Some(valid.clone()));
        let g = |rows| {
            gate_key::gate_silence(
                logits.clone(),
                targets.clone(),
                TOY_TWO.fingers,
                rows,
                Some(valid.clone()),
            )
        };
        let (v, m) = (g(voiced.clone()), g(voiced.neg() + 1.));
        // row 0's tick 0: finger0 active, finger1 rest ⇒ 1 rest. row 1's tick 0: 2 rest.
        assert_eq!(1.0, scalar(v.rest_count));
        assert_eq!(2.0, scalar(m.rest_count));
        assert_eq!(1.0, scalar(v.lane_ticks));
        assert_eq!(1.0, scalar(m.lane_ticks));
    }

    #[test]
    fn restrike_recall_specificity_split_active_positives_and_negatives() {
        // 2 active fingers: finger0 restrike=1, finger1 restrike=0; both gate logits 0.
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

/// Characterization of the **current burn behavior** around an Int/Bool → Float cast and the
/// autodiff backend (see the "Autodiff device discipline" section of `CLAUDE.md`). These tests
/// **all pass** and intentionally pin today's behavior — they are NOT failing/red TODOs.
///
/// What they pin:
/// - **Bug (still live):** `argmax(..).float()` / `bool.float()` on a tensor *derived from* an
///   autodiff source **re-promotes** the result back onto the autodiff backend. As of the burn
///   bump at `3f3018a` the Int/Bool intermediate now reports `is_autodiff() == true` outright
///   rather than hiding the inherited `checkpointing` marker behind a `false` — the cast's
///   outcome is unchanged, only its visibility. See `*_relifts_to_autodiff`.
/// - **Mitigation:** the current burn's `.inner()` clears that marker, so stripping with
///   `.inner()` BEFORE the cast keeps the result plain. See `*_inner`. This is the rule the
///   codebase follows, and it is unaffected by the visibility change above.
/// - **Control:** a plain-origin tensor (never autodiff) never re-promotes.
///
/// If burn fixes the cast, the `*_relifts_to_autodiff` tests go red — at which point flip their
/// final assertion to `!is_autodiff()` (the desired invariant) and drop this note.
mod autodiff_implicit_recast {
    use burn::prelude::*;

    fn ad_device() -> Device {
        Device::default().autodiff()
    }

    fn sample(device: &Device) -> Tensor<2> {
        Tensor::<2>::from_floats([[0.0f32, 1.0], [2.0, 0.5]], device)
    }

    #[test]
    fn int_into_float_relifts_to_autodiff() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.device().is_autodiff()); // ok (autodiff)
        let x_idx = x.argmax(1); // float->int
        // since `3f3018a`'s burn bump the Int intermediate REPORTS the autodiff kind it always
        // carried; before, this read `false` and the promotion only surfaced after the cast.
        assert!(x_idx.device().is_autodiff());
        let x_idx = x_idx.float(); // int->float
        // BUG: still on the autodiff backend.
        assert!(
            x_idx.device().is_autodiff(),
            "expected int->float to re-promote (current burn bug)"
        );
    }

    #[test]
    fn int_into_float_inner() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.device().is_autodiff()); // ok (autodiff)
        let x = x.inner(); // (plain — clears the checkpointing marker)
        assert!(!x.device().is_autodiff()); // ok (plain)
        let x_idx = x.argmax(1); // float->int
        assert!(!x_idx.device().is_autodiff()); // ok (plain)
        let x_idx = x_idx.float(); // int->float
        assert!(!x_idx.device().is_autodiff()); // ok (plain — no marker to re-promote from)
    }

    #[test]
    fn bool_into_float_relifts_to_autodiff() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.device().is_autodiff()); // ok (autodiff)
        let x_mask = x.greater_equal_elem(1.0); // float->bool
        // as above: the Bool intermediate now reports the autodiff kind outright.
        assert!(x_mask.device().is_autodiff());
        let x_mask = x_mask.float(); // bool->float
        // BUG: still on the autodiff backend.
        assert!(
            x_mask.device().is_autodiff(),
            "expected bool->float to re-promote (current burn bug)"
        );
    }

    #[test]
    fn bool_into_float_inner() {
        let x = sample(&ad_device()); // (autodiff)
        assert!(x.device().is_autodiff()); // ok (autodiff)
        let x = x.inner(); // (plain — clears the checkpointing marker)
        assert!(!x.device().is_autodiff()); // ok (plain)
        let x_mask = x.greater_equal_elem(1.0); // float->bool
        assert!(!x_mask.device().is_autodiff()); // ok (plain)
        let x_mask = x_mask.float(); // bool->float
        assert!(!x_mask.device().is_autodiff()); // ok (plain — no marker to re-promote from)
    }

    #[test]
    fn plain_origin_does_not_lift() {
        let x = sample(&Device::default()); // (plain)
        assert!(!x.device().is_autodiff()); // ok (plain)
        let x_idx = x.argmax(1); // float->int (plain)
        assert!(!x_idx.device().is_autodiff()); // ok (plain)
        let x_idx = x_idx.float(); // int->float
        assert!(!x_idx.device().is_autodiff()); // ok (plain)
    }
}
