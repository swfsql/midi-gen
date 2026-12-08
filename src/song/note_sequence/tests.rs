//! Tests for the note-sequence representation.
//!
//! The main subject is [`expand_lane`]: the stack serialization. It turns a change of many
//! fingers at once into a run of ticks with one change each, and a look-ahead stack bit.
//! Its invariants are subtle, and the stacked grammar and the generation freeze depend on
//! them:
//!   - exactly one **settled** tick (stack bit `0`) for each musical step,
//!   - the settled tick holds the note content of the musical step again,
//!   - a cold chord serializes the instrument first, then the fingers in ascending order,
//!   - the held keys persist across rests.
//!
//! The tests also pin [`sorted_finger_slots`], the io layout of
//! [`SingleTickNotes::to_tensor`] (the stack bit and the held-key overlay), and the tick
//! predicates.

use super::*;

fn cfg() -> IoConfig {
    IoConfig::new()
}

/// A musical step: an instrument and a set of sounding keys. The finger slots stay `None`,
/// so `expand_lane` takes them from the pitch sort.
fn musical_step(c: &IoConfig, instr: Option<usize>, keys: &[u8]) -> SingleTickNotes {
    let mut t = SingleTickNotes::new(c);
    t.set_instrument(instr.map(InstrumentIndex));
    for &k in keys {
        t.set_on(u7::new(k));
    }
    t
}

// ---------------------------------------------------------------------------
// sorted_finger_slots
// ---------------------------------------------------------------------------

#[test]
fn sorted_finger_slots_sorts_ascending_and_pads_with_rest() {
    // note_on is 129-wide: index 0 is the rest sentinel, key `k` lives at `k+1`.
    let mut multi = vec![0f32; 129];
    multi[68] = 1.; // key 67
    multi[61] = 1.; // key 60
    multi[65] = 1.; // key 64
    // ascending by class index, unused fingers = rest (0).
    assert_eq!(
        vec![61, 65, 68, 0, 0, 0, 0, 0],
        sorted_finger_slots(&multi, 8)
    );
}

#[test]
fn sorted_finger_slots_drops_highest_pitched_overflow() {
    let mut multi = vec![0f32; 129];
    for &c in &[11usize, 21, 31] {
        multi[c] = 1.;
    }
    // only 2 fingers ⇒ the function drops the highest class (31).
    assert_eq!(vec![11, 21], sorted_finger_slots(&multi, 2));
}

// ---------------------------------------------------------------------------
// expand_lane
// ---------------------------------------------------------------------------

#[test]
fn expand_lane_leaves_single_changes_as_normal_ticks() {
    let c = cfg();
    // instrument-set, then a single note, then a sustain: each musical step changes ≤1 thing.
    let lane = vec![
        musical_step(&c, Some(0), &[]),
        musical_step(&c, Some(0), &[60]),
        musical_step(&c, Some(0), &[60]),
    ];
    let out = expand_lane(&lane, &c, false);
    // no stacking ⇒ one tick per musical step, every stack bit 0 (all settled).
    assert_eq!(3, out.len());
    assert!(out.iter().all(|t| !t.stack_bit));
}

#[test]
fn expand_lane_serializes_a_cold_chord_instrument_first_then_fingers() {
    let c = cfg();
    // one musical step: set instrument AND strike a C-major triad from silence ⇒ 3 fingers +
    // 1 instrument = 4 changes ⇒ a stack of 4 ticks.
    let lane = vec![musical_step(&c, Some(0), &[60, 64, 67])];
    let out = expand_lane(&lane, &c, false);
    assert_eq!(4, out.len());

    // look-ahead stack bits: "more coming" on the first three, 0 on the settled tick.
    let bits: Vec<bool> = out.iter().map(|t| t.stack_bit).collect();
    assert_eq!(vec![true, true, true, false], bits);

    // the instrument applies first, so each emitted tick already carries it.
    assert!(
        out.iter()
            .all(|t| t.get_instrument() == Some(InstrumentIndex(0)))
    );

    // fingers apply one per tick, ascending: {} → {60} → {60,64} → {60,64,67}.
    let slots = |i: usize| out[i].note_on_finger_slots.clone().unwrap();
    assert_eq!(vec![0, 0, 0, 0, 0, 0, 0, 0], slots(0)); // instrument-only tick
    assert_eq!(vec![61, 0, 0, 0, 0, 0, 0, 0], slots(1));
    assert_eq!(vec![61, 65, 0, 0, 0, 0, 0, 0], slots(2));
    assert_eq!(vec![61, 65, 68, 0, 0, 0, 0, 0], slots(3)); // settled: full chord
}

#[test]
fn expand_lane_lead_in_waits_its_turn_and_consumes_the_instrument_establishment() {
    let c = cfg();
    // the same cold chord as above, with the opening lead-in before it.
    let lane = vec![musical_step(&c, Some(0), &[60, 64, 67])];
    let out = expand_lane(&lane, &c, true);

    // Two ticks, whatever the lane index: a pre-turn lane tick and the instrument tick. The
    // instrument tick names the one change of the lane in the opening musical step. The GRID
    // spreads the 16 lanes over 16 global ticks. It serializes them as it serializes the
    // changes of any other musical step.
    let bits: Vec<bool> = out[..2].iter().map(|t| t.stack_bit).collect();
    assert_eq!(vec![true, false], bits);
    assert!(out[0].is_empty());
    assert_eq!(None, out[0].change);
    assert_eq!(Some(ChangeSlot::Instrument), out[1].change);
    assert_eq!(Some(InstrumentIndex(0)), out[1].get_instrument());
    assert!(!out[1].has_any_note());

    // the lead-in CONSUMED the instrument set. The first musical step of the song is the 3
    // finger strikes alone: one tick less than the 4 of the expansion with no lead-in.
    let song_ticks = &out[2..];
    assert_eq!(3, song_ticks.len());
    assert_eq!(
        vec![true, true, false],
        song_ticks.iter().map(|t| t.stack_bit).collect::<Vec<_>>()
    );
    let slots = |t: &SingleTickNotes| t.note_on_finger_slots.clone().unwrap();
    assert_eq!(vec![61, 0, 0, 0, 0, 0, 0, 0], slots(&song_ticks[0]));
    assert_eq!(vec![61, 65, 68, 0, 0, 0, 0, 0], slots(&song_ticks[2]));
}

#[test]
fn expand_lane_lead_in_on_a_lane_that_names_no_instrument_is_a_plain_null_tick() {
    let c = cfg();
    // an unused lane still takes its turn: "this lane is silent" is part of the opening
    // arrangement. So it emits the lead-in shape, with `none` as its instrument.
    let lane = vec![musical_step(&c, None, &[]), musical_step(&c, None, &[])];
    let out = expand_lane(&lane, &c, true);
    // the pre-turn lane tick and its own (empty) instrument tick, then the 2 musical steps of
    // the song with no change.
    assert_eq!(2 + 2, out.len());
    assert!(out.iter().all(|t| t.is_empty()));
    assert_eq!(
        vec![true, false, false, false],
        out.iter().map(|t| t.stack_bit).collect::<Vec<_>>()
    );
    // it still NAMES a change, so it still costs the grid one global tick. "This lane is
    // unused" is a decision of the opening arrangement.
    assert_eq!(
        vec![None, Some(ChangeSlot::Instrument), None, None],
        out.iter().map(|t| t.change).collect::<Vec<_>>()
    );
}

#[test]
fn expand_lane_settled_ticks_reconstruct_the_original_musical_steps() {
    let c = cfg();
    let lane = vec![
        musical_step(&c, Some(0), &[]),           // instrument set, silent
        musical_step(&c, Some(0), &[60]),         // single note
        musical_step(&c, Some(0), &[60, 64, 67]), // cold chord
        musical_step(&c, Some(0), &[60]),         // release two fingers
        musical_step(&c, Some(0), &[]),           // release all
    ];
    let out = expand_lane(&lane, &c, false);

    // exactly one settled (stack bit 0) tick per musical step.
    let settled: Vec<&SingleTickNotes> = out.iter().filter(|t| !t.stack_bit).collect();
    assert_eq!(lane.len(), settled.len());

    // and each settled tick gives again the note-on and the instrument of its musical step. The
    // chords fit the fingers, so no key drops.
    for (orig, got) in lane.iter().zip(settled.iter()) {
        assert_eq!(orig.note_on, got.note_on);
        assert_eq!(orig.get_instrument(), got.get_instrument());
    }
}

#[test]
fn expand_lane_carries_phase_b_held_keys_across_a_rest() {
    let c = cfg();
    let lane = vec![
        musical_step(&c, Some(0), &[60, 64, 67]), // strike the triad
        musical_step(&c, Some(0), &[]),           // release everything
    ];
    let out = expand_lane(&lane, &c, false);
    let last = out.last().unwrap();
    assert!(!last.stack_bit); // settled rest tick
    // no fingers sounding...
    assert_eq!(vec![0; 8], last.note_on_finger_slots.clone().unwrap());
    // ...but each finger still holds its last struck key (the held key).
    assert_eq!(
        vec![61, 65, 68, 0, 0, 0, 0, 0],
        last.note_on_finger_held.clone().unwrap()
    );
}

#[test]
fn expand_lane_serializes_two_simultaneous_releases_lowest_finger_first() {
    let c = cfg();
    // build a sustain of 2 notes WITHOUT a chord onset (one note for each musical step). Then
    // release both at once. So the only stack under test is the release at once (c = 2).
    let lane = vec![
        musical_step(&c, None, &[60]),     // strike C            → finger0, normal tick
        musical_step(&c, None, &[60, 64]), // add E (finger1)     → 1 change, normal tick
        musical_step(&c, None, &[]),       // release BOTH        → 2 changes ⇒ stack of 2
    ];
    let out = expand_lane(&lane, &c, false);
    assert_eq!(4, out.len()); // 1 + 1 + 2

    // only the release musical step stacks. Its first tick carries the look-ahead bit.
    let bits: Vec<bool> = out.iter().map(|t| t.stack_bit).collect();
    assert_eq!(vec![false, false, true, false], bits);

    let slots = |i: usize| out[i].note_on_finger_slots.clone().unwrap();
    // the releases apply one for each tick, in ascending finger order. finger0 (C) releases
    // first while finger1 (E) still sustains. Then finger1 releases on the settled tick.
    assert_eq!(vec![0, 65, 0, 0, 0, 0, 0, 0], slots(2)); // finger0 released, finger1 (E=64) held
    assert_eq!(vec![0, 0, 0, 0, 0, 0, 0, 0], slots(3)); // settled: silence
    // the held keys: the settled rest tick still holds both last struck keys.
    assert_eq!(
        vec![61, 65, 0, 0, 0, 0, 0, 0],
        out[3].note_on_finger_held.clone().unwrap()
    );
}

#[test]
fn expand_lane_treats_a_single_finger_relocation_as_one_tick() {
    let c = cfg();
    // one melodic finger C → D. The same (lowest) finger moves, so it is ONE change, and it
    // must NOT split. A relocation strike is one atomic event.
    let lane = vec![
        musical_step(&c, None, &[60]), // C on finger0
        musical_step(&c, None, &[62]), // D on finger0 (relocation)
    ];
    let out = expand_lane(&lane, &c, false);
    assert_eq!(2, out.len()); // no stacking
    assert!(out.iter().all(|t| !t.stack_bit)); // both settled

    let slots = |i: usize| out[i].note_on_finger_slots.clone().unwrap();
    assert_eq!(vec![61, 0, 0, 0, 0, 0, 0, 0], slots(0)); // C (60→class61)
    assert_eq!(vec![63, 0, 0, 0, 0, 0, 0, 0], slots(1)); // D (62→class63)
    // the held key moved with the relocation.
    assert_eq!(63, out[1].note_on_finger_held.clone().unwrap()[0]);
}

#[test]
fn expand_lane_folds_a_release_plus_higher_strike_into_one_relocation() {
    let c = cfg();
    // "release C, strike E" with nothing else sounding. The register relabel ranks the
    // surviving note back onto finger0. So a release and a strike (two events) become one
    // relocation of finger0 ⇒ ONE tick, not a stack. Compare the test of the release at once:
    // the slot changes after the register relabel decide the split, not a count of note-ons
    // and note-offs.
    let lane = vec![
        musical_step(&c, None, &[60]), // C on finger0
        musical_step(&c, None, &[64]), // release C, strike E: E ranks onto finger0
    ];
    let out = expand_lane(&lane, &c, false);
    assert_eq!(2, out.len());
    assert!(out.iter().all(|t| !t.stack_bit)); // no split

    let slots = |i: usize| out[i].note_on_finger_slots.clone().unwrap();
    assert_eq!(vec![61, 0, 0, 0, 0, 0, 0, 0], slots(0)); // C
    assert_eq!(vec![65, 0, 0, 0, 0, 0, 0, 0], slots(1)); // E (64→class65) on the SAME finger0
}

#[test]
fn expand_lane_rerank_may_transiently_collide_two_fingers_on_one_key() {
    let c = cfg();
    // Release the lowest note and strike one ABOVE the sustained note. This forces a full
    // register re-rank. {C,E} → {E,G} moves E from finger1 down to finger0, and G takes
    // finger1. So BOTH finger0 and finger1 change slot ⇒ a 2-tick stack.
    //
    // The stack order follows the finger INDEX (ascending). At the intermediate tick, finger0
    // is at its new key (E), and finger1 still holds its previous key. That key is also E,
    // because the re-rank moved the register down by one. So two fingers show the SAME key for
    // one tick. We ACCEPT this: it is not a bug. To prevent it, the stack order must stop
    // following the finger index.
    //
    // The collision lands only on an intermediate tick, which does not render. The settled
    // tick has no collision and gives the musical step correctly.
    let lane = vec![
        musical_step(&c, None, &[60]),     // C            → finger0
        musical_step(&c, None, &[60, 64]), // add E        → finger1 (slots [61,65])
        // release C, sustain E, strike G → re-rank ⇒ 2-tick stack
        musical_step(&c, None, &[64, 67]),
    ];
    let out = expand_lane(&lane, &c, false);
    assert_eq!(4, out.len()); // 1 + 1 + 2

    let bits: Vec<bool> = out.iter().map(|t| t.stack_bit).collect();
    assert_eq!(vec![false, false, true, false], bits);

    let slots = |i: usize| out[i].note_on_finger_slots.clone().unwrap();
    // intermediate stack tick: finger0 → E (class65 = key64), finger1 still at its prev key,
    // which is ALSO class65. This is the accepted short collision of two fingers on one key.
    assert_eq!(vec![65, 65, 0, 0, 0, 0, 0, 0], slots(2));
    // but the note-on multi-hot is a plain single key (key64 = class65 on), never doubled.
    assert_eq!(1., out[2].note_on[65]);
    assert_eq!(0., out[2].note_on[0]); // not the rest sentinel: a note sounds
    // settled tick is collision-free: E on finger0, G (67→class68) on finger1.
    assert_eq!(vec![65, 68, 0, 0, 0, 0, 0, 0], slots(3));
}

// ---------------------------------------------------------------------------
// to_tensor io layout
// ---------------------------------------------------------------------------

#[test]
fn to_tensor_lays_out_stack_bit_and_phase_b_held_keys() {
    let c = cfg();
    let width = c.note_on_finger_width();
    let device = Device::default();
    // key `k` writes pitch class `k % 12` and octave `k / 12` inside its finger's block.
    let pc = |block: usize, key: usize| block * width + c.key_pc_offset() + key % c.key_pc_bins;
    let oct =
        |block: usize, key: usize| block * width + c.key_octave_offset() + key / c.key_pc_bins;

    let mut t = SingleTickNotes::new(&c);
    t.note_on_finger_slots = Some(vec![61, 0, 0, 0, 0, 0, 0, 0]); // finger0 plays key60
    // finger0 held (ignored: it's active), finger1 rests on a known key70, finger2 never struck
    t.note_on_finger_held = Some(vec![61, 71, 0, 0, 0, 0, 0, 0]);
    t.stack_bit = true;

    let v: Vec<f32> = t
        .to_tensor(&device, &c, false)
        .into_data()
        .iter::<f32>()
        .collect();
    assert_eq!(c.io_dim(), v.len());

    // finger0 active ⇒ its key's two coordinates set, rest sentinel off.
    assert_eq!(1., v[pc(0, 60)]);
    assert_eq!(1., v[oct(0, 60)]);
    assert_eq!(0., v[0]);
    // a melodic lane leaves the drum sub-segment untouched.
    assert_eq!(0., v[c.drum_key_offset()]);

    // finger1 rests ⇒ sentinel on, held key70's coordinates overlaid.
    assert_eq!(1., v[width]); // finger1 rest sentinel
    assert_eq!(1., v[pc(1, 70)]);
    assert_eq!(1., v[oct(1, 70)]);

    // finger2 never struck ⇒ sentinel on, and coordinates ALL-ZEROES. "Position unknown" is
    // no signal, not a uniform value. Uniform key bins drag the instrument accuracy down.
    assert_eq!(1., v[2 * width]);
    assert_eq!(
        vec![0.; width - 1],
        v[2 * width + 1..3 * width].to_vec(),
        "an unstruck finger names no coordinates at all"
    );

    // the tail of the io is `[… | stack | acting | change]`.
    let stack_at = c.io_dim() - c.change_bins() - c.acting_width() - c.stack_width();
    assert_eq!(1., v[stack_at]);
    // this tick names no change, so it does not act, and its change segment is all-zero. A
    // `none` instrument group leaves its member segment in the same shape.
    assert_eq!(0., v[stack_at + 1]);
    assert_eq!(vec![0.; c.change_bins()], v[stack_at + 2..].to_vec());

    // the stack bit is 0 when the tick is settled…
    let mut t0 = t.clone();
    t0.stack_bit = false;
    let v0: Vec<f32> = t0
        .to_tensor(&device, &c, false)
        .into_data()
        .iter::<f32>()
        .collect();
    assert_eq!(0., v0[stack_at]);

    // …and a tick that NAMES a change is acting, with that slot one-hot.
    let mut t1 = t.clone();
    t1.change = Some(ChangeSlot::Finger(1));
    let v1: Vec<f32> = t1
        .to_tensor(&device, &c, false)
        .into_data()
        .iter::<f32>()
        .collect();
    assert_eq!(1., v1[stack_at + 1]);
    let mut want = vec![0.; c.change_bins()];
    want[ChangeSlot::Finger(1).index()] = 1.;
    assert_eq!(want, v1[stack_at + 2..].to_vec());
}

#[test]
fn to_tensor_writes_the_drum_lane_as_a_flat_vocabulary_slot() {
    // The drum lane does not use the pitch-class × octave split. A GM percussion number names
    // a sound, not a pitch. So lane 9 writes one slot of `DRUM_KEYS` and leaves the melodic
    // coordinates zero. The same finger and the same key give two encodings, by lane.
    let c = cfg();
    let width = c.note_on_finger_width();
    let device = Device::default();
    let key = 38usize; // acoustic snare
    let slot = crate::song::instruments::drum_key_index(key as u8).unwrap();

    let mut t = SingleTickNotes::new(&c);
    t.note_on_finger_slots = Some(vec![key + 1, 0, 0, 0, 0, 0, 0, 0]);

    let drum: Vec<f32> = t
        .to_tensor(&device, &c, true)
        .into_data()
        .iter::<f32>()
        .collect();
    assert_eq!(
        0., drum[0],
        "the finger sounds, so the note-gate column is clear"
    );
    assert_eq!(1., drum[c.drum_key_offset() + slot]);
    assert_eq!(
        vec![0.; c.key_pc_bins + c.key_octave_bins],
        drum[c.key_pc_offset()..c.drum_key_offset()].to_vec(),
        "a drum lane names no pitch class or octave"
    );

    let melodic: Vec<f32> = t
        .to_tensor(&device, &c, false)
        .into_data()
        .iter::<f32>()
        .collect();
    assert_eq!(1., melodic[c.key_pc_offset() + key % c.key_pc_bins]);
    assert_eq!(1., melodic[c.key_octave_offset() + key / c.key_pc_bins]);
    assert_eq!(
        vec![0.; c.drum_key_bins],
        melodic[c.drum_key_offset()..width].to_vec(),
        "a melodic lane names no drum slot"
    );

    // A key that the corpus never plays on ch9 has no slot. The finger becomes a REST, and
    // it does not alias onto a neighbouring percussion sound.
    let unplayed = 30usize;
    assert_eq!(
        None,
        crate::song::instruments::drum_key_index(unplayed as u8)
    );
    let mut t2 = SingleTickNotes::new(&c);
    t2.note_on_finger_slots = Some(vec![unplayed + 1, 0, 0, 0, 0, 0, 0, 0]);
    let dropped: Vec<f32> = t2
        .to_tensor(&device, &c, true)
        .into_data()
        .iter::<f32>()
        .collect();
    assert_eq!(
        1., dropped[0],
        "unknown drum key ⇒ the finger reads as rest"
    );
    assert_eq!(vec![0.; width - 1], dropped[1..width].to_vec());
}

#[test]
fn to_tensor_writes_the_instrument_as_group_and_member() {
    use crate::song::instruments::{GROUP_NONE, InstrumentIndex, instrument_from_group_member};
    let c = cfg();
    let device = Device::default();
    let group_at = c.note_on_width() + c.restrike_width();
    let member_at = group_at + c.instrument_group_bins;

    // A real class writes both axes, and they invert back to it.
    let mut t = SingleTickNotes::new(&c);
    let instrument = InstrumentIndex::from_non_drum_program(midly::num::u7::new(56)); // Trumpet
    t.set_instrument(Some(instrument));
    let v: Vec<f32> = t
        .to_tensor(&device, &c, false)
        .into_data()
        .iter::<f32>()
        .collect();
    assert_eq!(1., v[group_at + instrument.group()]);
    assert_eq!(1., v[member_at + instrument.member()]);
    assert_eq!(
        instrument_from_group_member(instrument.group(), instrument.member()),
        crate::song::instruments::InstrumentPick::Instrument(instrument)
    );

    // No-instrument writes group 0 and leaves the member segment ALL-ZERO. There is no
    // member to name, and the loss masks the member there.
    let mut t0 = SingleTickNotes::new(&c);
    t0.set_instrument(None);
    let v0: Vec<f32> = t0
        .to_tensor(&device, &c, false)
        .into_data()
        .iter::<f32>()
        .collect();
    assert_eq!(1., v0[group_at + GROUP_NONE]);
    assert_eq!(
        vec![0.; c.instrument_member_bins],
        v0[member_at..member_at + c.instrument_member_bins].to_vec()
    );
}

// ---------------------------------------------------------------------------
// instrument set/get + tick predicates
// ---------------------------------------------------------------------------

#[test]
fn instrument_set_get_roundtrips() {
    let c = cfg();
    let mut t = SingleTickNotes::new(&c);
    assert_eq!(None, t.get_instrument()); // fresh = no-instrument
    t.set_instrument(Some(InstrumentIndex(42)));
    assert_eq!(Some(InstrumentIndex(42)), t.get_instrument());
    t.set_instrument(None);
    assert_eq!(None, t.get_instrument());
}

#[test]
fn empty_and_note_predicates() {
    let c = cfg();
    let empty = SingleTickNotes::new(&c);
    assert!(empty.is_empty());
    assert!(!empty.has_any_note());

    let mut noted = SingleTickNotes::new(&c);
    noted.set_on(u7::new(60));
    assert!(!noted.is_empty());
    assert!(noted.has_any_note());

    // same_content ignores the finger slots. It compares only the musical content.
    let mut a = SingleTickNotes::new(&c);
    a.set_on(u7::new(60));
    let mut b = SingleTickNotes::new(&c);
    b.set_on(u7::new(60));
    b.note_on_finger_slots = Some(vec![61, 0, 0, 0, 0, 0, 0, 0]);
    assert!(a.same_content(&b));
    b.set_on(u7::new(64));
    assert!(!a.same_content(&b));
}

// ---------------------------------------------------------------------------
// finger layouts
// ---------------------------------------------------------------------------

/// The finger holding class `key+1` in a tick's slots (panics if absent).
fn finger_of(t: &SingleTickNotes, key: u8) -> usize {
    let slots = t.note_on_finger_slots.clone().unwrap();
    slots.iter().position(|&k| k == key as usize + 1).unwrap()
}

#[test]
fn sticky_fingers_keep_a_held_key_on_its_finger() {
    let c = cfg();
    let mut lane = vec![
        musical_step(&c, None, &[60]),     // 60 → finger0
        musical_step(&c, None, &[60, 64]), // 64 fills the next free finger (1)
        musical_step(&c, None, &[64]),     // 60 released: 64 STAYS on finger1 (sticky)
    ];
    assign_sticky_fingers(&mut lane, &c);
    assert_eq!(
        vec![61, 0, 0, 0, 0, 0, 0, 0],
        lane[0].note_on_finger_slots.clone().unwrap()
    );
    assert_eq!(
        vec![61, 65, 0, 0, 0, 0, 0, 0],
        lane[1].note_on_finger_slots.clone().unwrap()
    );
    // the distinguishing sticky behavior: 64 is on finger1, NOT re-sorted down to finger0.
    assert_eq!(
        vec![0, 65, 0, 0, 0, 0, 0, 0],
        lane[2].note_on_finger_slots.clone().unwrap()
    );
}

#[test]
fn moving_hand_relabels_fingers_by_register() {
    let c = cfg();
    // two disjoint keys alternate. The onset order (70 first) is not the pitch order.
    let mut lane = vec![
        musical_step(&c, None, &[70]),
        musical_step(&c, None, &[60]),
        musical_step(&c, None, &[70]),
        musical_step(&c, None, &[60]),
    ];
    assign_moving_hand_fingers(&mut lane, &c);
    // after the register relabel, the LOWER pitch (60) gets the lower finger index
    // everywhere, regardless of which key sounded first.
    assert_eq!(0, finger_of(&lane[1], 60));
    assert_eq!(1, finger_of(&lane[0], 70));
    assert_eq!(0, finger_of(&lane[3], 60));
    assert_eq!(1, finger_of(&lane[2], 70));
}

#[test]
fn moving_hand_chord_fingers_are_pitch_ordered() {
    let c = cfg();
    let mut lane = vec![musical_step(&c, None, &[60, 64, 67])];
    assign_moving_hand_fingers(&mut lane, &c);
    // a simultaneous chord lays the three keys onto fingers 0,1,2 ascending by pitch.
    assert_eq!(
        vec![61, 65, 68, 0, 0, 0, 0, 0],
        lane[0].note_on_finger_slots.clone().unwrap()
    );
}

// ---------------------------------------------------------------------------
// NoteSequenceConfig timing
// ---------------------------------------------------------------------------

#[test]
fn note_sequence_config_timing_matches_the_documented_grid() {
    // defaults: 960 TPQN, 120 bpm, quantization 192 ⇒ 600 musical steps/min, 100 ms for each
    // musical step (the worked example in the doc of `NoteSequenceConfig`).
    let c = NoteSequenceConfig::new();
    assert!((c.musical_steps_per_minute() - 600.0).abs() < 1e-9);
    assert_eq!(
        core::time::Duration::from_millis(100),
        c.duration_per_musical_step()
    );
}

// ---------------------------------------------------------------------------
// MIDI merge/parse (merge_events)
// ---------------------------------------------------------------------------

/// The multi-track merge that turns a raw `Smf` into one event stream with resolved deltas.
/// The tests build tiny `Smf`s by hand. So the sums of MIDI ticks and µs, the tempo changes and
/// the delta subtraction across tracks are all exactly predictable.
mod merge {
    use super::*;
    use midly::{Format, Header, Timing, TrackEvent, TrackEventKind};

    const TPQN: u16 = 960;
    // default 120 bpm = 500_000 µs/qn ⇒ 500_000 / 960 µs per MIDI tick.
    const US_PER_MIDI_TICK: f64 = 500_000.0 / TPQN as f64;

    fn ev(delta: u32, kind: TrackEventKind<'static>) -> TrackEvent<'static> {
        TrackEvent {
            delta: u28::new(delta),
            kind,
        }
    }
    fn note_on(ch: u8, key: u8) -> TrackEventKind<'static> {
        TrackEventKind::Midi {
            channel: u4::new(ch),
            message: MidiMessage::NoteOn {
                key: u7::new(key),
                vel: u7::new(64),
            },
        }
    }
    fn tempo(us_per_qn: u32) -> TrackEventKind<'static> {
        TrackEventKind::Meta(MetaMessage::Tempo(u24::new(us_per_qn)))
    }
    fn eot() -> TrackEventKind<'static> {
        TrackEventKind::Meta(MetaMessage::EndOfTrack)
    }
    fn smf(tracks: Vec<Vec<TrackEvent<'static>>>) -> Smf<'static> {
        Smf {
            header: Header::new(Format::Parallel, Timing::Metrical(u15::new(TPQN))),
            tracks,
        }
    }
    fn midi_ticks(e: &crate::song::note_sequence::MidiTickedEvent) -> u32 {
        e.abs_midi_tick_after_delta.as_int()
    }

    #[test]
    fn accumulates_absolute_midi_ticks_and_microseconds() {
        let s = smf(vec![vec![
            ev(0, tempo(500_000)),
            ev(480, note_on(0, 60)),
            ev(480, note_on(0, 60)),
            ev(0, eot()),
        ]]);
        let res = merge_events(s);
        // the merge keeps the tempo and the 2 notes. It drops EndOfTrack.
        assert_eq!(3, res.len());
        assert_eq!(0, midi_ticks(&res[0]));
        assert_eq!(480, midi_ticks(&res[1]));
        assert_eq!(960, midi_ticks(&res[2]));
        assert!((res[2].abs_us_after_delta - 960.0 * US_PER_MIDI_TICK).abs() < 1e-6);
    }

    #[test]
    fn a_tempo_change_rescales_later_microseconds_not_midi_ticks() {
        let s = smf(vec![vec![
            ev(480, note_on(0, 60)), // MIDI tick 480 @ 500_000 µs/qn
            ev(0, tempo(250_000)),   // halve the tempo (µs/MIDI tick) from here
            ev(480, note_on(0, 60)), // MIDI tick 960, but only +half the µs
            ev(0, eot()),
        ]]);
        let res = merge_events(s);
        let last = res.last().unwrap();
        assert_eq!(960, midi_ticks(last)); // MIDI ticks are tempo-independent
        // µs = 480·(500_000/960) + 480·(250_000/960).
        let expected = 480.0 * (500_000.0 + 250_000.0) / TPQN as f64;
        assert!((last.abs_us_after_delta - expected).abs() < 1e-6);
    }

    #[test]
    fn interleaves_two_tracks_by_global_midi_tick() {
        // track0 fires at MIDI tick 0, track1 at MIDI tick 480. The merge must subtract the
        // consumed delta from the other track, so that the global MIDI tick stays monotonic.
        let s = smf(vec![
            vec![ev(0, note_on(0, 60)), ev(960, eot())],
            vec![ev(480, note_on(1, 67)), ev(480, eot())],
        ]);
        let res = merge_events(s);
        assert_eq!(2, res.len());
        assert_eq!(0, midi_ticks(&res[0]));
        assert_eq!(480, midi_ticks(&res[1]));
    }
}
