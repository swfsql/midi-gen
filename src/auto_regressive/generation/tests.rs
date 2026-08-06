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
