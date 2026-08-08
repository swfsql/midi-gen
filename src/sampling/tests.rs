//! Tests for the host-side sampling/collapse helpers.
//!
//! We exercise the **deterministic** branches (greedy argmax; weighted draws with a
//! degenerate one-hot weight vector) so the assertions are exact despite the RNG — the
//! greedy path is what reconstruction uses, and `collapse_on_and_restrike_host` is the
//! finger→multi-hot decode the MIDI emitter consumes, so its gate/key/restrike logic
//! and same-key collapse must be pinned.

use super::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn rng() -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64(0)
}

#[test]
fn multinomial_pick_host_greedy_is_row_argmax() {
    // row-major [batch=2, classes=2]: row0 argmax=1, row1 argmax=0.
    let flat = [0.1f32, 0.9, 0.8, 0.2];
    let picks = categorical::multinomial_pick_host(&flat, 2, 2, true, &mut rng());
    assert_eq!(vec![1, 0], picks);
}

#[test]
fn multinomial_pick_host_greedy_breaks_ties_to_first_index() {
    // documented contract: greedy argmax resolves ties to the lowest index.
    let flat = [0.5f32, 0.5, 0.5];
    let picks = categorical::multinomial_pick_host(&flat, 1, 3, true, &mut rng());
    assert_eq!(vec![0], picks);
}

#[test]
fn multinomial_pick_host_weighted_draw_lands_on_the_only_nonzero_weight() {
    // a one-hot weight vector makes the (otherwise random) weighted draw deterministic.
    let flat = [0.0f32, 1.0, 0.0];
    let picks = categorical::multinomial_pick_host(&flat, 1, 3, false, &mut rng());
    assert_eq!(vec![1], picks);
}

#[test]
fn binary_class_is_deterministic_at_probability_extremes() {
    use burn::prelude::*;
    let device = Device::default();
    // apply_sigmoid = false ⇒ the value IS the probability. p=1 always true, p=0 always false.
    let always = binary_classification::binary_class(
        Tensor::<1>::from_floats([1.0], &device),
        false,
        &mut rng(),
    );
    let never = binary_classification::binary_class(
        Tensor::<1>::from_floats([0.0], &device),
        false,
        &mut rng(),
    );
    assert!(always);
    assert!(!never);
}

#[test]
fn multinomial_class_batch_greedy_is_per_row_argmax() {
    use burn::prelude::*;
    // [batch=2, classes=2]: row0 argmax=1, row1 argmax=0. apply_softmax irrelevant to argmax.
    let t = Tensor::<2>::from_floats([[0.1, 0.9], [0.8, 0.2]], &Device::default());
    let picks = categorical::multinomial_class_batch(t, false, true, &mut rng());
    assert_eq!(vec![1, 0], picks);
}

#[test]
fn multinomial_class_weighted_draw_lands_on_the_only_nonzero_weight() {
    use burn::prelude::*;
    let t = Tensor::<1>::from_floats([0.0, 1.0, 0.0], &Device::default());
    assert_eq!(1, categorical::multinomial_class(t, false, &mut rng()));
}

#[test]
fn binary_class_batch_is_deterministic_at_probability_extremes() {
    use burn::prelude::*;
    // apply_sigmoid=false ⇒ values are probabilities; 1→always true, 0→always false.
    let t = Tensor::<1>::from_floats([1.0, 0.0, 1.0], &Device::default());
    let bits = binary_classification::binary_class_batch(t, false, &mut rng());
    assert_eq!(vec![true, false, true], bits);
}

#[test]
fn collapse_greedy_gates_keys_and_restrike() {
    // channels=1, fingers=2, classes=3 (keys=2). finger0 on (gate>0), key argmax=0 ⇒
    // class 1, restrike on; finger1 off ⇒ emits nothing.
    let on_logits = [
        1.0f32, 5.0, 0.0, // finger0: gate 1, keys [5,0] → key0 → class 1
        -1.0, 0.0, 5.0, // finger1: gate -1 (off)
    ];
    let restrike_logits = [2.0f32, -2.0]; // finger0 strike, finger1 (off anyway)
    let (on, restrike, _slots) = fingers::collapse_on_and_restrike_host(
        &on_logits,
        &restrike_logits,
        1,
        2,
        3,
        DecodeSource::Greedy,
        &mut rng(),
    );
    // class layout is [rest, key0→class1, key1→class2].
    assert_eq!(vec![false, true, false], on);
    assert_eq!(vec![false, true, false], restrike);
}

#[test]
fn collapse_greedy_key_tie_breaks_to_first_key() {
    // equal key logits ⇒ lowest key wins (key0 → class 1), same first-index contract.
    let on_logits = [1.0f32, 5.0, 5.0]; // gate on, keys [5,5]
    let restrike_logits = [-5.0f32];
    let (on, _restrike, _slots) = fingers::collapse_on_and_restrike_host(
        &on_logits,
        &restrike_logits,
        1,
        1,
        3,
        DecodeSource::Greedy,
        &mut rng(),
    );
    assert_eq!(vec![false, true, false], on);
}

#[test]
fn collapse_off_finger_emits_nothing() {
    let on_logits = [-3.0f32, 5.0, 0.0]; // single finger, gate off
    let restrike_logits = [5.0f32];
    let (on, restrike, _slots) = fingers::collapse_on_and_restrike_host(
        &on_logits,
        &restrike_logits,
        1,
        1,
        3,
        DecodeSource::Greedy,
        &mut rng(),
    );
    assert_eq!(vec![false, false, false], on);
    assert_eq!(vec![false, false, false], restrike);
}

#[test]
fn collapse_two_fingers_on_same_key_merge_and_or_their_restrike() {
    // both fingers land on key0 (class 1); finger0 restrikes, finger1 doesn't → OR = strike.
    let on_logits = [
        1.0f32, 5.0, 0.0, // finger0 → class 1
        1.0, 5.0, 0.0, // finger1 → class 1
    ];
    let restrike_logits = [3.0f32, -3.0];
    let (on, restrike, _slots) = fingers::collapse_on_and_restrike_host(
        &on_logits,
        &restrike_logits,
        1,
        2,
        3,
        DecodeSource::Greedy,
        &mut rng(),
    );
    assert_eq!(vec![false, true, false], on); // collapsed to one note
    assert_eq!(vec![false, true, false], restrike); // OR of the two bits
}

#[test]
fn collapse_reports_the_per_finger_slots_the_flat_key_collapse_hides() {
    // The generation cleaning re-encodes the tick in the model's OWN finger layout, so
    // the decode must report WHICH finger picked each key — `on` alone cannot say.
    // channels=2, fingers=2, classes=3. ch0: finger0 rests, finger1 → class 2.
    // ch1: both fingers pick class 1 — the note-on multi-hot merges them into the one
    // sounding note, but BOTH slots keep the pick: two fingers on one key is a legal
    // transient mid-stack state, so resolving it belongs to the cleaning (which knows
    // the tick's stack bit), not here.
    let on_logits = [
        -1.0f32, 5.0, 0.0, // ch0 finger0: gate off → rest slot
        1.0, 0.0, 5.0, // ch0 finger1: → class 2
        1.0, 5.0, 0.0, // ch1 finger0: → class 1
        1.0, 5.0, 0.0, // ch1 finger1: → class 1 (merged away)
    ];
    let restrike_logits = [-1.0f32, -1.0, -1.0, -1.0];
    let (on, _restrike, slots) = fingers::collapse_on_and_restrike_host(
        &on_logits,
        &restrike_logits,
        2,
        2,
        3,
        DecodeSource::Greedy,
        &mut rng(),
    );
    assert_eq!(vec![0, 2, 1, 1], slots);
    // the flat multi-hot is unchanged by the slot bookkeeping: ch1's pair is ONE note.
    assert_eq!(vec![false, false, true, false, true, false], on);
}

#[test]
fn collapse_decodes_real_zero_one_io_under_the_rest_sentinel_convention() {
    // The generation SEED (and the ground-truth sanity dump) feed real 0/1 io through
    // this decode as `DecodeSource::RealIo`, where column 0 is the io REST sentinel
    // (1 = resting, 0 = active) — the INVERSE of the decoder's on-gate logit. Reading
    // it as an on-gate fired every resting finger (its all-zero unknown-key block
    // argmax'd to key 0) and dropped every active one — the "continuous C0 at the
    // start" artifact. channels=1, fingers=3, classes=3:
    let on = [
        0.0f32, 0.0, 1.0, // finger0: ACTIVE (sentinel 0), key one-hot [0,1] → class 2
        1.0, 1.0, 0.0, // finger1: REST + Phase-B held-key one-hot — must NOT fire
        1.0, 0.0, 0.0, // finger2: REST + all-zero unknown keys — must NOT fire (no C0)
    ];
    let restrike = [0.0f32, 0.0, 0.0]; // real-io zeros: no restrikes
    let (on, restrike, _slots) = fingers::collapse_on_and_restrike_host(
        &on,
        &restrike,
        1,
        3,
        3,
        DecodeSource::RealIo,
        &mut rng(),
    );
    assert_eq!(vec![false, false, true], on);
    assert_eq!(vec![false, false, false], restrike);
}

#[test]
fn collapse_real_io_active_finger_with_restrike_fires_it() {
    // real-io restrike bit 1 must decode as a strike (strict `> 0` is exact on 0/1).
    let on = [0.0f32, 1.0, 0.0]; // active, key one-hot [1,0] → class 1
    let restrike = [1.0f32];
    let (on, restrike, _slots) = fingers::collapse_on_and_restrike_host(
        &on,
        &restrike,
        1,
        1,
        3,
        DecodeSource::RealIo,
        &mut rng(),
    );
    assert_eq!(vec![false, true, false], on);
    assert_eq!(vec![false, true, false], restrike);
}
