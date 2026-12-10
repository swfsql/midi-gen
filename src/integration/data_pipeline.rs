//! The data pipeline from an in-memory `Smf` to a model forward.
//!
//! [`notes_sequence`] takes a parsed `Smf`, so these tests do not read from the filesystem.
//! They run the full data path together: parse, quantize, and assign fingers
//! ([`notes_sequence`]), expand each lane ([`expand_lane`]), encode per-tick io tensors
//! ([`SingleTickNotes::to_tensor`]), and run [`IoAr::forward_with_caches`].
//! A layout width drift or finger wiring break surfaces here as a shape error or a non-finite
//! output.

use super::*;
use crate::auto_regressive::model::LANES;

#[test]
fn notes_sequence_places_notes_only_on_the_played_channel() {
    let io = io_tiny();
    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), &io);
    // Channel 0 sounds. Every other channel is silent.
    assert!(cn.channels[0].notes.iter().any(|t| t.has_any_note()));
    for ch in 1..16 {
        assert!(
            !cn.channels[ch].notes.iter().any(|t| t.has_any_note()),
            "channel {ch} should be silent"
        );
    }
}

#[test]
fn parse_expand_tensorize_feeds_the_model_end_to_end() {
    let device = Device::default();
    let io = io_tiny();
    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), &io);

    // Expand the musical steps of channel 0 into the tick stream that the model reads.
    let ticks = expand_lane(&cn.channels[0].notes, &io, false);
    assert!(!ticks.is_empty());

    // Each tick tensor has the io width of one lane.
    let x = lane_tensor(&ticks, &io, &device);
    assert_eq!([1, ticks.len(), io.io_dim()], x.dims());
    assert!(all_finite(&x));

    // Run the same song through the full 16-lane grid pipeline.
    let a = aligned(two_note_song(), &io);
    let window = aligned_window(&a, &io, &device);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);
    let mut cursors = ar_cursors(a.t_global());
    // The start latents add one leading prediction for the first tick.
    let primed = model.primed_predictions(&cursors);
    let (y, _caches, _chain, _rim_gate_means) =
        model.forward_with_caches(window, None, ar_caches(&model, 1, &device), &mut cursors);
    assert_eq!([1, a.t_global() + primed, LANES * io.io_dim()], y.dims());
    assert!(all_finite(&y));
}

#[test]
fn expanded_settled_ticks_carry_the_stack_bit_grammar() {
    // The stack bit looks ahead: the settled tick of each musical step clears it.
    // Therefore the last tick of the lane must be settled with bit 0.
    let io = io_tiny();
    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), &io);
    let ticks = expand_lane(&cn.channels[0].notes, &io, false);
    assert!(
        !ticks.last().unwrap().stack_bit,
        "the last tick of the lane must be settled"
    );
}
