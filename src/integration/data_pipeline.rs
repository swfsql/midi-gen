//! The MIDI-parse → stacked-tick → tensor → model pipeline, driven from an **in-memory**
//! `Smf` (no filesystem: [`notes_sequence`] already takes the parsed `Smf`, so the file-read
//! effect is out of scope here). This is the one place the whole data path is exercised as a
//! unit: parse + quantize + finger assignment ([`notes_sequence`]) → event-stack serialization
//! ([`expand_lane`]) → per-tick `io_dim` tensor ([`SingleTickNotes::to_tensor`]) → a tiny real
//! model forward. A regression anywhere in that chain (a layout width drift, a finger/stack
//! wiring break) surfaces as a shape mismatch or a non-finite prediction here.

use super::*;
use crate::auto_regressive::model::LANES;

#[test]
fn notes_sequence_places_notes_only_on_the_played_channel() {
    let io = io_tiny();
    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), &io);
    // channel 0 was played; every other channel is silent.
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

    // event-stack serialization of channel 0's musical steps → the tick stream the model reads.
    let ticks = expand_lane(&cn.channels[0].notes, &io, false);
    assert!(!ticks.is_empty());

    // per-tick tensor is exactly one lane's io width.
    let x = lane_tensor(&ticks, &io, &device);
    assert_eq!([1, ticks.len(), io.io_dim()], x.dims());
    assert!(all_finite(&x));

    // the same song through the whole 16-lane pipeline the model actually reads.
    let a = aligned(two_note_song(), &io);
    let window = aligned_window(&a, &io, &device);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);
    let mut cursors = ar_cursors(a.t_global());
    // the start latents add one leading prediction (the opening tick's) to the window's own.
    let primed = model.primed_predictions(&cursors);
    let (y, _caches, _chain, _rim_gate_means) =
        model.forward_with_caches(window, None, ar_caches(&model, 1, &device), &mut cursors);
    assert_eq!([1, a.t_global() + primed, LANES * io.io_dim()], y.dims());
    assert!(all_finite(&y));
}

#[test]
fn expanded_settled_ticks_carry_the_stack_bit_grammar() {
    // every expanded tick's stack bit is a look-ahead flag: the settled (last) tick of each
    // musical step clears it. So the final tick of the whole lane must be settled (bit 0).
    let io = io_tiny();
    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), &io);
    let ticks = expand_lane(&cn.channels[0].notes, &io, false);
    assert!(
        !ticks.last().unwrap().stack_bit,
        "the lane's final tick must be settled"
    );
}
