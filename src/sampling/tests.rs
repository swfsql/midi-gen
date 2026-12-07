//! Tests for the host-side sampling/collapse helpers.
//!
//! We exercise the **deterministic** branches (greedy argmax; weighted draws with a
//! degenerate one-hot weight vector) so the assertions are exact despite the RNG — the
//! greedy path is what reconstruction uses, and `collapse_on_and_restrike_host` is the
//! finger→multi-hot decode the MIDI emitter consumes, so its note-gate/key/restrike logic
//! and same-key collapse must be pinned.

use super::*;
use crate::song::io::IoConfig;
use crate::song::note_sequence::ChangeSlot;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn rng() -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64(0)
}

/// A toy io layout for the finger decode: each block is
/// `[note gate | 2 pitch classes | 1 octave | 1 drum key]`, width 5, over a 3-class space
/// (rest + 2 keys). The single-class octave means the melodic key is just its pitch class,
/// which keeps every expected value below hand-derivable.
fn toy_io(fingers: usize) -> crate::song::io::IoConfig {
    crate::song::io::IoConfig::new()
        .with_note_on_bins(3)
        .with_note_on_fingers(fingers)
        .with_key_pc_bins(2)
        .with_key_octave_bins(1)
        .with_drum_key_bins(1)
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

/// Run `decode` and return the text of its panic. The decode must panic.
fn decode_panic_message(decode: impl FnOnce()) -> String {
    let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(decode))
        .expect_err("a decode on autodiff must stop");
    match payload.downcast::<String>() {
        Ok(message) => *message,
        Err(payload) => payload
            .downcast_ref::<&str>()
            .map(|message| message.to_string())
            .unwrap_or_default(),
    }
}

#[test]
fn a_decode_on_autodiff_stops_with_the_shared_message() {
    // The three decode asserts (the two categorical draws here, and `decode_tick_output_heads` in
    // `generation`) use one message constant. This test runs the two draws. The third site
    // reads the same constant, which the compiler checks.
    let device = Device::default().autodiff();
    let batch = Tensor::<2>::from_floats([[0.0, 1.0]], &device);
    let message = decode_panic_message(|| {
        categorical::multinomial_class_batch(batch, false, true, &mut rng());
    });
    assert_eq!(DECODE_ON_AUTODIFF, message);

    let single = Tensor::<1>::from_floats([0.0, 1.0], &device);
    let message = decode_panic_message(|| {
        categorical::multinomial_class(single, false, &mut rng());
    });
    assert_eq!(DECODE_ON_AUTODIFF, message);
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
fn collapse_greedy_note_gates_keys_and_restrike() {
    // channels=1, fingers=2. finger0 on (note gate>0), pitch-class argmax=0 ⇒ class 1,
    // restrike on; finger1 off ⇒ emits nothing.
    let on_logits = [
        1.0f32, 5.0, 0.0, 0.0, 0.0, // finger0: note gate 1, pcs [5,0] → pc0 → class 1
        -1.0, 0.0, 5.0, 0.0, 0.0, // finger1: note gate -1 (off)
    ];
    let restrike_logits = [2.0f32, -2.0]; // finger0 strike, finger1 (off anyway)
    let (on, restrike, _slots) = fingers::collapse_on_and_restrike_host(
        &on_logits,
        &restrike_logits,
        None,
        1,
        &toy_io(2),
        DecodeSource::Greedy,
        &mut rng(),
    );
    // class layout is [rest, key0→class1, key1→class2].
    assert_eq!(vec![false, true, false], on);
    assert_eq!(vec![false, true, false], restrike);
}

#[test]
fn collapse_greedy_key_tie_breaks_to_first_key() {
    // equal pitch-class logits ⇒ lowest wins (pc0 → class 1), same first-index contract.
    let on_logits = [1.0f32, 5.0, 5.0, 0.0, 0.0]; // note gate on, pcs [5,5]
    let restrike_logits = [-5.0f32];
    let (on, _restrike, _slots) = fingers::collapse_on_and_restrike_host(
        &on_logits,
        &restrike_logits,
        None,
        1,
        &toy_io(1),
        DecodeSource::Greedy,
        &mut rng(),
    );
    assert_eq!(vec![false, true, false], on);
}

#[test]
fn collapse_off_finger_emits_nothing() {
    let on_logits = [-3.0f32, 5.0, 0.0, 0.0, 0.0]; // single finger, note gate off
    let restrike_logits = [5.0f32];
    let (on, restrike, _slots) = fingers::collapse_on_and_restrike_host(
        &on_logits,
        &restrike_logits,
        None,
        1,
        &toy_io(1),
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
        1.0f32, 5.0, 0.0, 0.0, 0.0, // finger0 → class 1
        1.0, 5.0, 0.0, 0.0, 0.0, // finger1 → class 1
    ];
    let restrike_logits = [3.0f32, -3.0];
    let (on, restrike, _slots) = fingers::collapse_on_and_restrike_host(
        &on_logits,
        &restrike_logits,
        None,
        1,
        &toy_io(2),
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
    // channels=2, fingers=2. ch0: finger0 rests, finger1 → class 2.
    // ch1: both fingers pick class 1 — the note-on multi-hot merges them into the one
    // sounding note, but BOTH slots keep the pick: two fingers on one key is a legal
    // transient mid-stack state, so resolving it belongs to the cleaning (which knows
    // the tick's stack bit), not here.
    let on_logits = [
        -1.0f32, 5.0, 0.0, 0.0, 0.0, // ch0 finger0: note gate off → rest slot
        1.0, 0.0, 5.0, 0.0, 0.0, // ch0 finger1: → class 2
        1.0, 5.0, 0.0, 0.0, 0.0, // ch1 finger0: → class 1
        1.0, 5.0, 0.0, 0.0, 0.0, // ch1 finger1: → class 1 (merged away)
    ];
    let restrike_logits = [-1.0f32, -1.0, -1.0, -1.0];
    let (on, _restrike, slots) = fingers::collapse_on_and_restrike_host(
        &on_logits,
        &restrike_logits,
        None,
        2,
        &toy_io(2),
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
    // (1 = resting, 0 = active) — the INVERSE of the decoder's note-gate logit. Reading
    // it as a note gate fired every resting finger (its all-zero unknown-key block
    // argmax'd to key 0) and dropped every active one — the "continuous C0 at the
    // start" artifact. channels=1, fingers=3:
    let on = [
        0.0f32, 0.0, 1.0, 1.0, 0.0, // finger0: ACTIVE (sentinel 0), pc1 + octave0 → class 2
        1.0, 1.0, 0.0, 1.0, 0.0, // finger1: REST + Phase-B held key — must NOT fire
        1.0, 0.0, 0.0, 0.0,
        0.0, // finger2: REST + all-zero unknown key — must NOT fire (no C0)
    ];
    let restrike = [0.0f32, 0.0, 0.0]; // real-io zeros: no restrikes
    let (on, restrike, _slots) = fingers::collapse_on_and_restrike_host(
        &on,
        &restrike,
        None,
        1,
        &toy_io(3),
        DecodeSource::RealIo,
        &mut rng(),
    );
    assert_eq!(vec![false, false, true], on);
    assert_eq!(vec![false, false, false], restrike);
}

#[test]
fn collapse_real_io_active_finger_with_restrike_fires_it() {
    // real-io restrike bit 1 must decode as a strike (strict `> 0` is exact on 0/1).
    let on = [0.0f32, 1.0, 0.0, 1.0, 0.0]; // active, pc0 + octave0 → class 1
    let restrike = [1.0f32];
    let (on, restrike, _slots) = fingers::collapse_on_and_restrike_host(
        &on,
        &restrike,
        None,
        1,
        &toy_io(1),
        DecodeSource::RealIo,
        &mut rng(),
    );
    assert_eq!(vec![false, true, false], on);
    assert_eq!(vec![false, true, false], restrike);
}

#[test]
fn the_octave_draw_reads_the_row_its_pitch_class_selected() {
    // The chained decode, pinned: the pitch class is drawn first, and the octave is drawn
    // from logits CORRECTED by that pitch class. Two fingers with identical octave logits
    // but different pitch classes must therefore land on different octaves — which is
    // precisely what an independent product could never do.
    let io = crate::song::io::IoConfig::new()
        .with_note_on_bins(5) // rest + the 4 keys a 2 × 2 grid addresses
        .with_note_on_fingers(2)
        .with_key_pc_bins(2)
        .with_key_octave_bins(2)
        .with_drum_key_bins(1);
    // block = [note gate | pc0 pc1 | oct0 oct1 | drum0], width 6. Both fingers have FLAT octave
    // logits, so the octave is decided entirely by the correction.
    let on_logits = [
        1.0f32, 9.0, 0.0, 0.0, 0.0, 0.0, // finger0: note gate on, pitch class 0
        1.0, 0.0, 9.0, 0.0, 0.0, 0.0, // finger1: note gate on, pitch class 1
    ];
    let restrike_logits = [-9.0f32, -9.0];
    // [finger, pitch class, octave]: pitch class 0 → octave 1, pitch class 1 → octave 0.
    let mut cond = vec![0.0f32; 2 * io.key_pc_bins * io.key_octave_bins];
    for finger in 0..2 {
        let base = finger * io.key_pc_bins * io.key_octave_bins;
        cond[base + 1] = 5.0; // pc0 → octave 1
        cond[base + io.key_octave_bins] = 5.0; // pc1 → octave 0
    }
    let (_on, _restrike, slots) = fingers::collapse_on_and_restrike_host(
        &on_logits,
        &restrike_logits,
        Some(&cond),
        1,
        &io,
        DecodeSource::Greedy,
        &mut rng(),
    );
    // key = octave · pc_bins + pitch class ⇒ finger0 = 1·2 + 0 = 2 (class 3),
    // finger1 = 0·2 + 1 = 1 (class 2).
    assert_eq!(vec![3, 2], slots);

    // Without the correction both fall back to octave 0 (the flat logits' first index), so
    // the two fingers would collapse onto the same octave.
    let (_on, _restrike, flat) = fingers::collapse_on_and_restrike_host(
        &on_logits,
        &restrike_logits,
        None,
        1,
        &io,
        DecodeSource::Greedy,
        &mut rng(),
    );
    assert_eq!(vec![1, 2], flat);
}

#[test]
fn a_key_outside_the_grid_is_dropped_rather_than_folded_onto_a_real_one() {
    // pitch class × octave spans more cells than there are MIDI keys, so the last few name
    // nothing. A sampled stray must vanish, not alias onto a neighbour.
    let io = crate::song::io::IoConfig::new()
        .with_note_on_bins(4) // rest + 3 keys, but the 2 × 2 grid addresses 4
        .with_note_on_fingers(1)
        .with_key_pc_bins(2)
        .with_key_octave_bins(2)
        .with_drum_key_bins(1);
    // note gate on, pitch class 1, octave 1 ⇒ key = 1·2 + 1 = 3, which is past the 3 real keys.
    let on_logits = [1.0f32, 0.0, 9.0, 0.0, 9.0, 0.0];
    let (on, _restrike, slots) = fingers::collapse_on_and_restrike_host(
        &on_logits,
        &[-9.0f32],
        None,
        1,
        &io,
        DecodeSource::Greedy,
        &mut rng(),
    );
    assert_eq!(vec![0], slots, "the finger emits nothing");
    assert_eq!(vec![false; 4], on);
}

// --------------------------------------------------------------------------------------
// the NAMED slot: the same distribution with its no-op removed
// --------------------------------------------------------------------------------------

#[test]
fn a_named_resting_finger_strikes_even_when_its_note_gate_says_rest() {
    // The failure the constrained draw exists for. The scheduler named this finger, so the
    // grammar says it moves; its note gate nevertheless prefers rest (σ(−1.5) ≈ 0.18), which
    // is what the structural rim copy pins every holding finger to. Unconstrained the finger
    // emits nothing; constrained, the only no-op atom (stay resting) is gone and the key
    // head's own argmax is what is left.
    let io = toy_io(1);
    let on_logits = [-1.5f32, 0.0, 5.0, 0.0, 0.0]; // note gate off, pitch class 1 → class 2
    let restrike = -9.0f32;

    let (_on, _re, slots) = fingers::collapse_on_and_restrike_host(
        &on_logits, &[restrike], None, 1, &io, DecodeSource::Greedy, &mut rng(),
    );
    assert_eq!(vec![0], slots, "unconstrained, the note gate wins and the finger rests");

    let got = fingers::collapse_named_finger_host(
        &on_logits, restrike, None, 0, false, &io, true, &mut rng(),
    );
    assert_eq!(Some((2, false)), got, "named ⇒ it must strike, on its own best key");
}

#[test]
fn a_named_sounding_finger_never_re_decodes_the_key_it_already_holds() {
    // The mirror case: the finger holds class 1, the note gate is wide open (σ(5) ≈ 0.993) and the
    // key head still prefers class 1. That combination IS the no-op, so it is removed —
    // leaving the release, the relocations and the restrike to compete on the model's own
    // weights.
    let io = toy_io(1);
    // note gate +5; pitch classes [5, 0] ⇒ class 1 at ≈0.993, class 2 at ≈0.0067.
    let peaked = [5.0f32, 5.0, 0.0, 0.0, 0.0];

    // restrike at σ(0) = 0.5: re-articulating the held key is worth ≈0.993·0.993·0.5 ≈ 0.49,
    // far above the release (≈0.0067) and the relocation (≈0.0033). Re-articulation is a
    // legal move, and the only one that keeps the key.
    assert_eq!(
        Some((1, true)),
        fingers::collapse_named_finger_host(&peaked, 0.0, None, 1, false, &io, true, &mut rng()),
    );

    // With the restrike head shut off, the no-op's whole mass is gone and whatever wins, it
    // is not the state the finger is already in.
    let got = fingers::collapse_named_finger_host(
        &peaked, -30.0, None, 1, false, &io, true, &mut rng(),
    );
    assert_ne!(Some((1, false)), got, "the no-op atom must never be returned");

    // …and when the key head itself points elsewhere, the move is the relocation:
    // ≈0.993 · 0.993 ≈ 0.99 against a ≈0.0067 release.
    let elsewhere = [5.0f32, 0.0, 5.0, 0.0, 0.0]; // pitch class 1 ⇒ class 2
    assert_eq!(
        Some((2, false)),
        fingers::collapse_named_finger_host(
            &elsewhere, -30.0, None, 1, false, &io, true, &mut rng()
        ),
    );
}

#[test]
fn a_named_finger_whose_note_gate_is_shut_releases() {
    // Nothing is forced ON: with the note gate closed the release is the heaviest survivor,
    // which is the whole point of removing only the no-op rather than only the rest.
    let io = toy_io(1);
    let on_logits = [-5.0f32, 5.0, 0.0, 0.0, 0.0]; // note gate shut, key head still says class 1
    let got = fingers::collapse_named_finger_host(
        &on_logits, -9.0, None, 1, false, &io, true, &mut rng(),
    );
    assert_eq!(Some((0, false)), got, "the named change is the note ending");
}

#[test]
fn the_named_finger_keeps_the_chain_its_pitch_class_selects() {
    // The constrained draw enumerates the chain's JOINT, so the octave correction still
    // decides the register — a product of marginals would not.
    let io = crate::song::io::IoConfig::new()
        .with_note_on_bins(5)
        .with_note_on_fingers(1)
        .with_key_pc_bins(2)
        .with_key_octave_bins(2)
        .with_drum_key_bins(1);
    // note gate off (so only the constraint makes it strike), pitch class 0, flat octaves.
    let on_logits = [-2.0f32, 9.0, 0.0, 0.0, 0.0, 0.0];
    let mut cond = vec![0.0f32; io.key_pc_bins * io.key_octave_bins];
    cond[1] = 5.0; // pitch class 0 → octave 1 ⇒ key = 1·2 + 0 = 2 ⇒ class 3
    let got = fingers::collapse_named_finger_host(
        &on_logits, -9.0, Some(&cond), 0, false, &io, true, &mut rng(),
    );
    assert_eq!(Some((3, false)), got);
}

#[test]
fn a_named_finger_with_no_valid_key_and_nothing_to_release_reports_nothing() {
    // Degenerate, and the reason the return is an Option: every pitch-class × octave cell of
    // this layout overruns the key space, and the finger is already resting — so the moving
    // set is empty and the caller must be told rather than handed a silent no-op.
    let io = crate::song::io::IoConfig::new()
        .with_note_on_bins(1) // rest only: the grid addresses keys the space does not have
        .with_note_on_fingers(1)
        .with_key_pc_bins(2)
        .with_key_octave_bins(2)
        .with_drum_key_bins(1);
    let on_logits = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0];
    let got = fingers::collapse_named_finger_host(
        &on_logits, 0.0, None, 0, false, &io, true, &mut rng(),
    );
    assert_eq!(None, got);
}

#[test]
fn a_named_instrument_leaves_the_one_the_lane_already_holds() {
    // `settle` folds in the caller's resolution, so the abundant `none` outcome — which would
    // resolve straight back to the held instrument — is excluded along with a literal re-pick
    // of it. Group 0 is `none`; groups 1.. are real.
    let io = crate::song::io::IoConfig::new();
    let (groups, members) = (io.instrument_group_bins, io.instrument_member_bins);
    let mut group_logits = vec![0.0f32; groups];
    group_logits[crate::song::instruments::GROUP_NONE] = 9.0; // the model wants `none`
    group_logits[1] = 5.0; // …and group 1 is its best real alternative
    let mut member_logits = vec![0.0f32; members];
    member_logits[2] = 9.0;

    let held_class = match crate::song::instruments::instrument_from_group_member(1, 2) {
        crate::song::instruments::InstrumentPick::Instrument(i) => i.0 + 1,
        other => panic!("group 1 member 2 must name a program, got {other:?}"),
    };
    // `none` settles back onto the held instrument, and so does re-picking it.
    let settle = |class: usize| if class == 0 { held_class } else { class };
    let got = instrument::collapse_named_instrument_host(
        &group_logits, &member_logits, None, Some(held_class), settle, &io, true, &mut rng(),
    );
    let got = got.expect("some other program must remain");
    assert_ne!(0, got, "`none` settles back onto the held instrument — a no-op");
    assert_ne!(held_class, got, "and so does the instrument it already holds");
}

#[test]
fn a_lane_holding_nothing_yet_excludes_no_instrument_at_all() {
    // The opening turn. `None` = "this lane holds nothing", where every outcome moves it —
    // `none` included, since "this lane is unused" is a real choice the arrangement makes.
    // The correction still applies (the caller adds it to these logits); only the exclusion
    // is withheld, so the model's own preference survives intact.
    let io = crate::song::io::IoConfig::new();
    let mut group_logits = vec![0.0f32; io.instrument_group_bins];
    group_logits[crate::song::instruments::GROUP_NONE] = 9.0;
    let member_logits = vec![0.0f32; io.instrument_member_bins];
    let got = instrument::collapse_named_instrument_host(
        &group_logits,
        &member_logits,
        None,
        None, // no held instrument yet
        |_| panic!("`settle` is only consulted when there is something to exclude"),
        &io,
        true,
        &mut rng(),
    );
    assert_eq!(Some(0), got, "the model wanted `none`, and on turn one it may have it");
}

#[test]
fn a_named_instrument_with_nowhere_to_go_reports_nothing() {
    // Every outcome settles back onto the held class, so there is no instrument change to
    // make and the caller falls through to the hold path.
    let io = crate::song::io::IoConfig::new();
    let group_logits = vec![0.0f32; io.instrument_group_bins];
    let member_logits = vec![0.0f32; io.instrument_member_bins];
    let got = instrument::collapse_named_instrument_host(
        &group_logits, &member_logits, None, Some(7), |_| 7, &io, true, &mut rng(),
    );
    assert_eq!(None, got);
}

#[test]
fn the_drum_lane_decodes_its_vocabulary_slot_back_to_a_midi_key() {
    // Lane 9 reads the flat drum block; its slot maps through DRUM_KEYS, so the emitted
    // class is the real percussion note number + 1 rather than a pitch-class product.
    use crate::song::instruments::{DRUM_KEYS, DRUM_LANE};
    let io = crate::song::io::IoConfig::new().with_note_on_fingers(1);
    let width = io.note_on_finger_width();
    let mut on_logits = vec![0.0f32; (DRUM_LANE + 1) * width];
    // every lane below 9 rests; lane 9's finger sounds and picks vocabulary slot 4.
    for lane in 0..DRUM_LANE {
        on_logits[lane * width] = -9.0;
    }
    on_logits[DRUM_LANE * width] = 9.0;
    on_logits[DRUM_LANE * width + io.drum_key_offset() + 4] = 9.0;
    let restrike = vec![-9.0f32; DRUM_LANE + 1];
    let (on, _restrike, slots) = fingers::collapse_on_and_restrike_host(
        &on_logits,
        &restrike,
        None,
        DRUM_LANE + 1,
        &io,
        DecodeSource::Greedy,
        &mut rng(),
    );
    let expected_class = DRUM_KEYS[4] as usize + 1;
    assert_eq!(expected_class, slots[DRUM_LANE]);
    assert!(on[DRUM_LANE * io.note_on_bins + expected_class]);
}

#[test]
fn an_impossible_group_member_cell_decodes_as_no_selection() {
    // 15 of the 18 × 8 cells have no program behind them. The conditional head learns to
    // leave them empty, but a sampled stray must decode as "nothing selected" so the cleaner
    // holds whatever the channel already had — never as some arbitrary neighbouring program.
    use crate::song::instruments::{GROUP_NONE, InstrumentIndex, group_members};
    let io = crate::song::io::IoConfig::new();
    let (groups, members) = (io.instrument_group_bins, io.instrument_member_bins);
    let pick = |group: usize, member: usize| -> usize {
        let mut g = vec![0.0f32; groups];
        let mut m = vec![0.0f32; members];
        g[group] = 9.0;
        m[member] = 9.0;
        instrument::collapse_group_member_host(
            &g,
            &m,
            None,
            1,
            &io,
            DecodeSource::Greedy,
            &mut rng(),
        )[0]
    };
    // Synth Lead (group 11) has 5 members, so slot 5 names no program.
    assert_eq!(5, group_members(11));
    assert_eq!(0, pick(11, 5), "an impossible cell selects nothing");
    // ... while its last real member round-trips to its class.
    let expected = InstrumentIndex::from_non_drum_program(midly::num::u7::new(87)); // Lead 8
    assert_eq!(expected.0 + 1, pick(11, 4));
    // group 0 is no-instrument whatever the member says.
    assert_eq!(0, pick(GROUP_NONE, 3));
}

// --------------------------------------------------------------------------------------
// the scheduler collapse: one lane per tick, and the slot it names
// --------------------------------------------------------------------------------------

/// A `[lanes · change_bins]` change block with one lane's slot set.
fn change_block(io: &IoConfig, lanes: usize, lane: usize, slot: usize) -> Vec<f32> {
    let mut v = vec![0f32; lanes * io.change_bins()];
    v[lane * io.change_bins() + slot] = 1.0;
    v
}

#[test]
fn a_real_io_acting_tick_names_its_lane_by_the_column_not_by_a_ranking() {
    // Real io is hard 0/1 and the 17th ("nothing moves") logit is a constant 0, so an argmax
    // over the 16 columns plus that reference would resolve ALL-ZERO acting columns — a
    // musical step where nothing changes — to lane 0 on the tie. The real-io branch must test
    // the column.
    let io = IoConfig::new().with_note_on_fingers(2);
    let lanes = 16;
    let mut acting = vec![0f32; lanes];
    let (actor, change) = schedule::collapse_schedule_host(
        &acting,
        &change_block(&io, lanes, 0, 0),
        lanes,
        &io,
        DecodeSource::RealIo,
        &mut rng(),
    );
    assert_eq!(None, actor, "all-zero acting columns move no lane");
    assert_eq!(None, change);

    // …and acting columns that do name a lane read that lane, with its slot.
    acting[5] = 1.0;
    let (actor, change) = schedule::collapse_schedule_host(
        &acting,
        &change_block(&io, lanes, 5, 2),
        lanes,
        &io,
        DecodeSource::RealIo,
        &mut rng(),
    );
    assert_eq!(Some(5), actor);
    assert_eq!(Some(ChangeSlot::Finger(1)), change); // slot 2 = instrument, finger0, finger1
}

#[test]
fn the_acting_draw_is_one_categorical_across_the_lanes() {
    // The whole point of serializing the lanes: the 16 columns are ONE distribution, so a
    // draw returns at most one lane however many of them are confident. Two lanes at +20
    // each would both fire under independent sigmoids.
    let io = IoConfig::new().with_note_on_fingers(2);
    let lanes = 16;
    let mut acting = vec![-20f32; lanes];
    acting[2] = 20.0;
    acting[7] = 20.0;
    let change = change_block(&io, lanes, 2, 1);
    let mut seen = std::collections::HashSet::new();
    for seed in 0..64u64 {
        let (actor, _) = schedule::collapse_schedule_host(
            &acting,
            &change,
            lanes,
            &io,
            DecodeSource::Sampled,
            &mut rand_chacha::ChaCha8Rng::seed_from_u64(seed),
        );
        seen.insert(actor.expect("one of the two confident lanes must win"));
    }
    // both are reachable — it is a draw, not an argmax — but never together.
    assert_eq!(std::collections::HashSet::from([2usize, 7]), seen);

    // and the `none` outcome is reachable when no lane is confident.
    let quiet = vec![-2f32; lanes];
    assert!(
        (0..64u64).any(|seed| {
            schedule::collapse_schedule_host(
                &quiet,
                &change,
                lanes,
                &io,
                DecodeSource::Sampled,
                &mut rand_chacha::ChaCha8Rng::seed_from_u64(seed),
            )
            .0
            .is_none()
        }),
        "the 17th outcome must be drawable"
    );
}

#[test]
fn a_change_column_outside_the_layout_names_no_slot() {
    // `change_bins` is `1 + fingers`, so every column maps — but the decode is shared with
    // toy layouts and a stray index must degrade to "nothing" rather than index a finger
    // that does not exist.
    let io = IoConfig::new().with_note_on_fingers(2);
    assert_eq!(None, ChangeSlot::from_index(io.change_bins(), io.note_on_fingers));
    assert_eq!(
        Some(ChangeSlot::Instrument),
        ChangeSlot::from_index(0, io.note_on_fingers)
    );
    assert_eq!(
        Some(ChangeSlot::Finger(1)),
        ChangeSlot::from_index(2, io.note_on_fingers)
    );
}
