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
