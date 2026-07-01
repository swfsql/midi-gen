//! The MIDI-parse → stacked-tick → tensor → model pipeline, driven from an **in-memory**
//! `Smf` (no filesystem: [`notes_sequence`] already takes the parsed `Smf`, so the file-read
//! effect is out of scope here). This is the one place the whole data path is exercised as a
//! unit: parse + quantize + finger assignment ([`notes_sequence`]) → event-stack serialization
//! ([`expand_lane`]) → per-tick `io_dim` tensor ([`SingleTickNotes::to_tensor`]) → a tiny real
//! VQ-VAE forward. A regression anywhere in that chain (a layout width drift, a finger/stack
//! wiring break) surfaces as a shape mismatch or a non-finite reconstruction here.

use super::*;
use crate::auto_encoder::data::{FingerLayout, OuterConfig};
use crate::auto_encoder::note_sequence::{
    NoteSequenceConfig, SingleTickNotes, expand_lane, notes_sequence,
};
use midly::num::*;
use midly::{Format, Header, MetaMessage, MidiMessage, Smf, Timing, TrackEvent, TrackEventKind};

const TPQN: u16 = 960;

fn ev(delta: u32, kind: TrackEventKind<'static>) -> TrackEvent<'static> {
    TrackEvent { delta: u28::new(delta), kind }
}
fn note(ch: u8, key: u8, on: bool) -> TrackEventKind<'static> {
    TrackEventKind::Midi {
        channel: u4::new(ch),
        message: if on {
            MidiMessage::NoteOn { key: u7::new(key), vel: u7::new(64) }
        } else {
            MidiMessage::NoteOff { key: u7::new(key), vel: u7::new(0) }
        },
    }
}
fn tempo(us_per_qn: u32) -> TrackEventKind<'static> {
    TrackEventKind::Meta(MetaMessage::Tempo(u24::new(us_per_qn)))
}
fn eot() -> TrackEventKind<'static> {
    TrackEventKind::Meta(MetaMessage::EndOfTrack)
}
fn smf(track: Vec<TrackEvent<'static>>) -> Smf<'static> {
    Smf {
        header: Header::new(Format::Parallel, Timing::Metrical(u15::new(TPQN))),
        tracks: vec![track],
    }
}

/// The production finger layout, with fewer fingers to keep the io width small/fast.
fn outer() -> OuterConfig {
    OuterConfig::new()
        .with_note_on_fingers(2)
        .with_finger_layout(FingerLayout::MovingHand)
}

/// Stack a lane's expanded ticks into a `[1, seq, io_dim]` model input.
fn lane_tensor(ticks: &[SingleTickNotes], outer: &OuterConfig, device: &Device) -> Tensor<3> {
    let rows: Vec<Tensor<1>> = ticks.iter().map(|t| t.to_tensor(device, outer)).collect();
    Tensor::stack::<2>(rows, 0).unsqueeze_dim::<3>(0)
}

/// A short two-note melody on channel 0 (nothing on other channels).
fn two_note_song() -> Smf<'static> {
    smf(vec![
        ev(0, tempo(500_000)), // 120 bpm
        ev(0, note(0, 60, true)),
        ev(192, note(0, 60, false)),
        ev(0, note(0, 64, true)),
        ev(192, note(0, 64, false)),
        ev(0, eot()),
    ])
}

#[test]
fn notes_sequence_places_notes_only_on_the_played_channel() {
    let outer = outer();
    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), &outer);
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
fn parse_expand_tensorize_feeds_a_tiny_ae_end_to_end() {
    let device = Device::default();
    let outer = outer();
    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), &outer);

    // event-stack serialization of channel 0's musical steps → the tick stream the model reads.
    let ticks = expand_lane(&cn.channels[0].notes, &outer);
    assert!(!ticks.is_empty());

    // per-tick tensor is exactly the model's io width.
    let x = lane_tensor(&ticks, &outer, &device);
    assert_eq!([1, ticks.len(), outer.io_dim()], x.dims());
    assert!(all_finite(&x));

    // feed the real parsed lane through a tiny VQ-VAE.
    let cfg = tiny_ae_config(outer.io_dim(), 2, 4);
    let model = cfg.init(&device);
    let out = model.forward_with_caches(
        x,
        None,
        encoder_caches(&cfg, 1, &device),
        decoder_caches(&cfg, 1, &device),
    );
    assert_eq!([1, ticks.len(), outer.io_dim()], out.reconstructed.dims());
    assert!(all_finite(&out.reconstructed));
    assert!(all_finite(&out.probabilities));
}

#[test]
fn expanded_settled_ticks_carry_the_stack_bit_grammar() {
    // every expanded tick's stack bit is a look-ahead flag: the settled (last) tick of each
    // musical step clears it. So the final tick of the whole lane must be settled (bit 0).
    let outer = outer();
    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), &outer);
    let ticks = expand_lane(&cn.channels[0].notes, &outer);
    assert!(!ticks.last().unwrap().stack_bit, "the lane's final tick must be settled");
}
