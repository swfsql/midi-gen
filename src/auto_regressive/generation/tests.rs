//! Tests for the pure generation helpers: the decoded-instrument channel policy and the
//! per-batch musical-time delta accumulator.
//!
//! [`resolve_decoded_instrument`] enforces the channel-9 drum convention — the drum channel
//! is trusted and overrides the decode (a melodic decode there is upgraded to drums), while a
//! drum decoded onto a melodic channel is discarded rather than destroying the lane. Getting
//! any of the four (is_drum × is_ch9) cases wrong mis-renders instruments, so all four plus
//! the "no instrument" sentinel are pinned. The [`SmfState`] delta helpers are a plain
//! round-and-accumulate / drain-to-`u28` the MIDI emitter relies on for event timing.

use super::*;

#[test]
fn resolve_instrument_class_zero_is_no_instrument() {
    // class 0 = "none" on any channel (melodic or drum).
    assert_eq!(None, resolve_decoded_instrument(0, 0));
    assert_eq!(None, resolve_decoded_instrument(0, 9));
}

#[test]
fn resolve_melodic_instrument_on_a_melodic_channel_is_kept() {
    // class n ⇒ InstrumentIndex(n-1); index 0 is non-drum, channel 0 is melodic ⇒ kept.
    let got = resolve_decoded_instrument(1, 0);
    assert_eq!(Some(InstrumentIndex(0)), got);
    assert!(!got.unwrap().is_drum());
}

#[test]
fn resolve_melodic_instrument_on_the_drum_channel_is_upgraded_to_drums() {
    // a non-drum decode on channel 9 is UPGRADED to the standard drum program.
    let got = resolve_decoded_instrument(1, 9);
    assert_eq!(Some(InstrumentIndex::from_drum_program(u7::new(0))), got);
    assert!(got.unwrap().is_drum());
}

#[test]
fn resolve_drum_instrument_on_the_drum_channel_is_kept() {
    // a genuine drum index decoded on channel 9 is the right kind ⇒ kept as-is.
    let drum = InstrumentIndex::from_drum_program(u7::new(0));
    let got = resolve_decoded_instrument(drum.0 + 1, 9); // +1 undoes the class→index shift
    assert_eq!(Some(drum), got);
    assert!(got.unwrap().is_drum());
}

#[test]
fn resolve_drum_instrument_on_a_melodic_channel_is_ignored() {
    // a drum index on a non-drum channel is invalid ⇒ None (caller holds current/unset),
    // so a stray drum decode never destroys a melodic lane.
    let drum = InstrumentIndex::from_drum_program(u7::new(0));
    assert_eq!(None, resolve_decoded_instrument(drum.0 + 1, 0));
}

#[test]
fn inc_delta_rounds_and_accumulates_per_batch() {
    let mut st = SmfState::new(2, &NoteSequenceConfig::new());
    // 1.4 rounds to 1, 1.4 more → 2 accumulated on batch 0; batch 1 stays independent.
    st.inc_delta(0, 1.4);
    st.inc_delta(0, 1.4);
    st.inc_delta(1, 2.6); // rounds to 3 on batch 1
    assert_eq!(u28::new(2), st.get_and_reset_delta(0));
    assert_eq!(u28::new(3), st.get_and_reset_delta(1));
}

#[test]
fn get_and_reset_delta_drains_the_accumulator() {
    let mut st = SmfState::new(1, &NoteSequenceConfig::new());
    st.inc_delta(0, 5.0);
    assert_eq!(u28::new(5), st.get_and_reset_delta(0));
    // after a drain the accumulator is back to zero.
    assert_eq!(u28::new(0), st.get_and_reset_delta(0));
}

#[test]
fn closing_diagnostic_ends_dangling_notes_and_plays_a_common_c_on_all_channels() {
    let config = NoteSequenceConfig::new();
    let q = config.quantization; // 192 default
    let mut st = SmfState::new(1, &config);
    // a note left sounding by the rollout…
    st.active_notes.insert((0, u4::new(3), u7::new(72)));
    let before = st.smfs[0].tracks[0].len();

    st.emit_closing_diagnostic(0, q);

    // 1 dangling off + 16 common-note ons + 16 offs, and the dangling set is drained.
    let events = st.smfs[0].tracks[0][before..].to_vec();
    assert_eq!(1 + 16 + 16, events.len());
    assert!(st.active_notes.is_empty());

    // dangling note-off: one step after the last event.
    assert_eq!(u28::new(q as u32), events[0].delta);
    assert!(matches!(
        events[0].kind,
        TrackEventKind::Midi { channel, message: MidiMessage::NoteOff { key, .. } }
            if channel == u4::new(3) && key == u7::new(72)
    ));
    // common note: channel i's on at index 1+i — first one a step later, rest simultaneous.
    for i in 0..16u8 {
        let e = &events[1 + i as usize];
        assert_eq!(u28::new(if i == 0 { q as u32 } else { 0 }), e.delta);
        assert!(matches!(
            e.kind,
            TrackEventKind::Midi { channel, message: MidiMessage::NoteOn { key, .. } }
                if channel == u4::new(i) && key == u7::new(60)
        ));
    }
    // released together four steps later.
    for i in 0..16u8 {
        let e = &events[17 + i as usize];
        assert_eq!(u28::new(if i == 0 { 4 * q as u32 } else { 0 }), e.delta);
        assert!(matches!(
            e.kind,
            TrackEventKind::Midi { channel, message: MidiMessage::NoteOff { key, .. } }
                if channel == u4::new(i) && key == u7::new(60)
        ));
    }
}

#[test]
fn marker_note_skips_channels_already_sounding_that_key_and_leaves_tracking_alone() {
    let config = NoteSequenceConfig::new();
    let q = config.quantization;
    let mut st = SmfState::new(1, &config);
    // channel 5 is mid-note on the marker key: the marker must not note-off it.
    st.active_notes
        .insert((0, u4::new(5), u7::new(MARKER_KEY_SWITCH)));
    let before = st.smfs[0].tracks[0].len();

    st.emit_marker_note(0, q, MARKER_KEY_SWITCH, 2);

    // 15 ons + 15 offs (channel 5 skipped in both), tracking untouched.
    let events = st.smfs[0].tracks[0][before..].to_vec();
    assert_eq!(15 + 15, events.len());
    assert!(
        st.active_notes
            .contains(&(0, u4::new(5), u7::new(MARKER_KEY_SWITCH)))
    );
    for e in &events {
        let TrackEventKind::Midi { channel, message } = e.kind else {
            panic!("marker events must be channel messages");
        };
        assert_ne!(u4::new(5), channel);
        assert!(matches!(
            message,
            MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. }
                if key == u7::new(MARKER_KEY_SWITCH)
        ));
    }
    // deltas: one step to the first on, `hold_steps` = 2 steps to the first off.
    assert_eq!(u28::new(q as u32), events[0].delta);
    assert_eq!(u28::new(0), events[1].delta);
    assert_eq!(u28::new(2 * q as u32), events[15].delta);
    assert_eq!(u28::new(0), events[16].delta);
}

/// Class-indexed `note_on` multi-hot of the CLEANED tick (index 0 = the rest sentinel).
fn on_mask(classes: usize, sounding: &[usize]) -> Vec<f32> {
    let mut v = vec![0f32; classes];
    for &c in sounding {
        v[c] = 1.;
    }
    v
}

#[test]
fn finger_slots_keep_the_decodes_own_layout_instead_of_re_deriving_one() {
    // The decode put class 3 on finger1 (e.g. its register band under MovingHand). The
    // re-encoded feedback must keep it there: re-deriving the layout here (the old
    // sticky pass) would fill the lowest free finger and hand back [3, 0, 0] — a key on
    // a finger the model never trained to see it on.
    let slots = reconcile_finger_slots(&[0, 3, 0], &[0, 0, 0], &on_mask(5, &[3]), true, 3);
    assert_eq!(vec![0, 3, 0], slots);
}

#[test]
fn a_sustained_key_is_pinned_to_the_finger_already_holding_it() {
    // finger2 holds class 2; the decode drifted it to finger0 without the note ending.
    // Both parse-path layouts hold a key on ONE finger for its whole sounding run, and
    // an un-erased drift reads as two slot changes in one tick (one-change-per-tick).
    let slots = reconcile_finger_slots(&[2, 0, 0], &[0, 0, 2], &on_mask(5, &[2]), true, 3);
    assert_eq!(vec![0, 0, 2], slots);
}

#[test]
fn a_released_key_frees_its_finger_for_whatever_the_decode_put_there() {
    // class 3 stopped sounding, so finger0 is not pinned; the decode's new class 4 on
    // finger1 stays on finger1 (a genuine relocation is never erased).
    let slots = reconcile_finger_slots(&[0, 4, 0], &[3, 0, 0], &on_mask(5, &[4]), true, 3);
    assert_eq!(vec![0, 4, 0], slots);
}

#[test]
fn a_new_key_displaced_by_a_pinned_one_falls_back_to_the_lowest_free_finger() {
    // finger1 sustains class 2 (pinned) while the decode moved 2 to finger0 and asked
    // for a new class 4 on finger1. The pin wins; the new key takes the lowest free
    // finger — the rare arbitration case, and the only place a fallback rule applies.
    let slots = reconcile_finger_slots(&[2, 4, 0], &[0, 2, 0], &on_mask(5, &[2, 4]), true, 3);
    assert_eq!(vec![4, 2, 0], slots);
}

#[test]
fn keys_dropped_by_the_cleaning_keep_no_finger() {
    // A channel with no instrument emits no notes, so the cleaned tick sounds nothing —
    // the slots must not carry keys the re-encode would then feed back as sounding.
    let slots = reconcile_finger_slots(&[1, 3, 0], &[0, 3, 0], &on_mask(5, &[]), true, 3);
    assert_eq!(vec![0, 0, 0], slots);
}

#[test]
fn a_mid_stack_two_fingers_one_key_collision_passes_through_untouched() {
    // `expand_lane` emits exactly this transient on a register re-rank: one change per
    // tick means the arriving finger takes the key a tick BEFORE the leaving one gives
    // it up, so both hold class 3 while the stack bit still says "more coming". Erasing
    // it here would hand the model a state its training stream never contains.
    let slots = reconcile_finger_slots(&[3, 3, 0], &[0, 3, 0], &on_mask(5, &[3]), false, 3);
    assert_eq!(vec![3, 3, 0], slots);
}

#[test]
fn a_collision_on_a_settled_tick_releases_the_newcomer() {
    // Same decode, but the tick settles — the grammar admits no collision there (nor on
    // any single-change tick). Finger1 already held class 3, so finger0 is the newcomer
    // and rests; the note keeps sounding on finger1 rather than being dropped.
    let slots = reconcile_finger_slots(&[3, 3, 0], &[0, 3, 0], &on_mask(5, &[3]), true, 3);
    assert_eq!(vec![0, 3, 0], slots);
}

#[test]
fn a_collision_carried_in_from_a_stack_resolves_when_the_stack_settles() {
    // The previous (mid-stack) tick legally left class 3 on two fingers. At the settled
    // tick the lowest-index holder keeps it, even when the decode still asks for both.
    let slots = reconcile_finger_slots(&[3, 3, 0], &[3, 3, 0], &on_mask(5, &[3]), true, 3);
    assert_eq!(vec![3, 0, 0], slots);
}

#[test]
fn the_sampled_render_keeps_the_historical_stem_and_argmax_is_a_sibling() {
    // A run directory holds both decodes of the same span, so the two must not collide —
    // and the sampled one must keep the name every existing render, script and habit already
    // uses (`generation-0-0.mid`, `teacher-forced-0-0.mid`).
    assert_eq!("generation", decode_stem("generation", DecodeSource::Sampled));
    assert_eq!(
        "generation-argmax",
        decode_stem("generation", DecodeSource::Greedy)
    );
    assert_eq!(
        "teacher-forced-argmax",
        decode_stem("teacher-forced", DecodeSource::Greedy)
    );
    // the ground-truth dump names no decode: every tick of it is real io.
    assert_eq!(
        "quantized-song",
        decode_stem("quantized-song", DecodeSource::RealIo)
    );
}
