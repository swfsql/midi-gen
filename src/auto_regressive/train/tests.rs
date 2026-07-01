//! Tests for the AR global-alignment helpers.
//!
//! [`segment_steps`] cuts a lane's expanded stream into musical steps — each a run of
//! look-ahead "more coming" ticks (`stack_bit = true`) terminated by one settled tick
//! (`stack_bit = false`). Its `(start, len)` output drives the ragged-lane alignment onto
//! the shared grid, so an off-by-one would misplace every downstream lane freeze.

use super::segment_steps;
use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::SingleTickNotes;

/// Expanded ticks carrying just the look-ahead stack bits (`true` = more coming).
fn ticks(bits: &[bool]) -> Vec<SingleTickNotes> {
    let c = OuterConfig::new();
    bits.iter()
        .map(|&b| {
            let mut t = SingleTickNotes::new(&c);
            t.stack_bit = b;
            t
        })
        .collect()
}

#[test]
fn normal_ticks_are_one_tick_steps() {
    assert_eq!(vec![(0, 1), (1, 1), (2, 1)], segment_steps(&ticks(&[false, false, false])));
}

#[test]
fn a_stack_is_one_step_of_its_full_length() {
    // step0 normal | step1 = stack of 3 (two "more coming" + settled) | step2 normal.
    let steps = segment_steps(&ticks(&[false, true, true, false, false]));
    assert_eq!(vec![(0, 1), (1, 3), (4, 1)], steps);
    // step lengths sum back to the tick count.
    assert_eq!(5, steps.iter().map(|&(_, l)| l).sum::<usize>());
}

#[test]
fn empty_stream_has_no_steps() {
    assert!(segment_steps(&ticks(&[])).is_empty());
}

#[test]
fn unterminated_trailing_stack_is_taken_as_one_step() {
    // defensive: a stream ending mid-stack (no settled tick) still yields a single step
    // spanning the remaining ticks rather than looping or panicking.
    assert_eq!(vec![(0, 2)], segment_steps(&ticks(&[true, true])));
}
