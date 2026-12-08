//! Integration tests that build **tiny** real models on the flex (CPU) backend and drive them
//! end-to-end. Unlike the per-module unit tests, these exercise whole paths (MIDI parse →
//! stack expansion → global alignment → model → loss → generation cleaning), so a
//! shape/wiring regression that no single unit test would catch trips here.
//!
//! Everything runs at toy sizes (1 Mamba layer, `d_model = 2`, a handful of ticks) so the
//! whole suite stays sub-second. The MIDI-file *read* effect is avoided entirely:
//! [`crate::song::note_sequence::notes_sequence`] takes an in-memory `Smf`, so these
//! hand-build songs rather than touching the filesystem.
//!
//! **The builders** of this file: `tiny_io_ar_config` (1 Mamba layer, `d_model = 2`, both lane
//! rims factored, a chunk length of 2), `ar_caches`, `ar_cursors`, `balanced_device`, the
//! in-memory songs (`two_note_song`, …), `parse_song`, `aligned` and `aligned_window`.
//!
//! **Test hints**, for each test of the crate:
//!
//! - A module with tests has a sibling `tests.rs` for its pure logic and its small tensor
//!   checks. There, `use super::*` gives the imports of the parent and its private items. A
//!   second `use burn::prelude::*` gives a warning.
//! - `Device::default()` gives a plain flex device, and `.autodiff()` gives one for a backward
//!   test. An integration test that trains uses `balanced_device()` (autodiff with `Balanced`,
//!   as the binary trains), and it builds its windows plain.
//! - Read a value back with `.into_data().iter::<f32>()` or `.into_scalar::<f32>()`.
//!   `Tensor::<D>::from_floats` needs a rank-`D` literal. From a flat `&[f32]`, build rank 1,
//!   then `.reshape([...])`.
//! - Derive each expected value by hand (`docs/agents/testing.md`, "Expected values").
//! - A toy io layout with real MIDI keys keeps `note_on_bins = 129`. Shrink `note_on_fingers`
//!   and the io axes instead (`key_pc_bins`, `key_octave_bins`, `drum_key_bins`,
//!   `instrument_group_bins`, `instrument_member_bins`). Keep
//!   `key_pc_bins · key_octave_bins ≥ note_on_bins − 1`, so that the axes still hold each key.
//!   A toy `key_pc_bins` is also the modulus that splits a key.
//! - An octave axis with one class has a softmax of 1. The chain then reduces to the pitch
//!   class, and each expected value stays easy to derive.
//! - Build a toy lane tick for the lane that it feeds. Lane 9 names a drum slot, and each
//!   other lane names a pitch class and an octave. The io writer cannot write a melodic io on
//!   lane 9. With one, the drum-key output head scores against an all-zero target, and the
//!   test fails at 15 lanes of 16.
//! - Prefer deterministic asserts: a greedy decode, one-hot weights, or a seeded `ChaCha8Rng`.
//!   An internal item can be `pub(crate)` for a test.
//! - Keep each effect at the parse boundary. A new file or CUDA effect stays out of the core,
//!   so that a test can build its input in memory.

use burn::prelude::*;
use burn_mamba::burn_stack::utils::ClassCursors;
use burn_mamba::prelude::*;

use crate::auto_regressive::model::{IoAr, IoArConfig, LANES};
use crate::auto_regressive::train::aligned::AlignedSong;
use crate::song::io::{FingerLayout, IoConfig};
use crate::song::note_sequence::{
    ChannelsNotes, NoteSequenceConfig, SingleTickNotes, expand_lane, notes_sequence,
};
use midly::num::*;
use midly::{Format, Header, MetaMessage, MidiMessage, Smf, Timing, TrackEvent, TrackEventKind};

mod ar_alignment;
mod ar_regression;
mod data_pipeline;
mod generation_clean;
mod oracle_metrics;
mod tail_fill;
mod training_step;

/// The smallest valid Mamba-3 block (Complex2D, one head of width 1). Enough to init and run
/// a forward — we test wiring/shapes, not learned behavior.
pub(super) fn tiny_mamba3(d_model: usize) -> Mamba3Config {
    Mamba3Config::new(d_model)
        .with_state_rank(2)
        .with_expand(1)
        .with_per_head_dim(1) // d_inner = d_model, nheads = d_model
        .with_ngroups(1)
        .with_mimo_rank(1)
        .with_rotation_fraction(1.0)
        .with_rotation(RotationKind::Complex2D)
}

/// A tiny model at the given io layout: 1 Mamba layer, `d_model = 2`, both lane rims
/// factored, the rim copy on, and both chained heads at a small interaction rank.
/// The clock stays default-disabled. A chunk length of 2, so a window of a few ticks already
/// crosses chunk boundaries and the scan's padding.
pub(super) fn tiny_io_ar_config(io: &IoConfig) -> IoArConfig {
    IoArConfig::new(1, tiny_mamba3(2))
        .with_scan_options(
            Mamba3ScanOptions::new(SsdPath::SerialRecalculated).with_chunk_len(Some(2)),
        )
        .with_io_layout(io)
        .with_finger_factor_dim(Some(4))
        .with_lane_factor_dim(Some(3))
        .with_lane_out_dim(Some(3))
        .with_octave_cond_rank(Some(2))
        .with_member_cond_rank(Some(2))
}

/// The same tiny model with **every** sharing knob on: both alphabets tied, the state rim
/// tied, the rim gates read off each lane's own query, and the per-lane rim blocks factored
/// through a shared address bottleneck (rank 1 — the toy `d_model` is 2, and the rank has to
/// compress it). The production run enables a subset; this is what pins that the whole stack
/// wires up and still trains.
pub(super) fn tiny_io_ar_config_shared(io: &IoConfig) -> IoArConfig {
    tiny_io_ar_config(io)
        .with_tie_finger_alphabet(true)
        .with_tie_lane_alphabet(true)
        .with_tie_rims(true)
        .with_rim_gate_from_query(true)
        .with_lane_address_rank(Some(1))
}

/// The device the binary trains on (`main.rs`): autodiff with gradient checkpointing, i.e. the
/// `Balanced` strategy. A backward test builds its model and caches on this device and its
/// window plain (the device under it), as the trainer does. So an autodiff tensor that reaches
/// the forward with another strategy panics here, as it would in a run.
pub(super) fn balanced_device() -> Device {
    Device::default().autodiff().gradient_checkpointing()
}

/// Fresh caches for `model`, from its layer stack's zero-cache constructor (one cache per
/// layer), for `batch` rows on `device`.
pub(super) fn ar_caches(model: &IoAr, batch: usize, device: &Device) -> Vec<Mamba3Cache> {
    model.layers.zero_caches(batch, device)
}

/// Class-latent cursors at the start of a `ticks`-long sequence — what a song's FIRST
/// training window (or a fresh rollout) is handed, so the start latents fire on the next call.
pub(super) fn ar_cursors(ticks: usize) -> ClassCursors {
    ClassCursors::new(ticks)
}

/// True iff every element of `t` is finite (no NaN/Inf) — the basic health check for a
/// forward pass through a freshly-initialized tiny model.
pub(super) fn all_finite<const D: usize>(t: &Tensor<D>) -> bool {
    t.clone().into_data().iter::<f32>().all(|v| v.is_finite())
}

// ---- shared in-memory MIDI + parse helpers (no filesystem) ----

const TPQN: u16 = 960;

fn ev(delta: u32, kind: TrackEventKind<'static>) -> TrackEvent<'static> {
    TrackEvent {
        delta: u28::new(delta),
        kind,
    }
}
fn note(ch: u8, key: u8, on: bool) -> TrackEventKind<'static> {
    TrackEventKind::Midi {
        channel: u4::new(ch),
        message: if on {
            MidiMessage::NoteOn {
                key: u7::new(key),
                vel: u7::new(64),
            }
        } else {
            MidiMessage::NoteOff {
                key: u7::new(key),
                vel: u7::new(0),
            }
        },
    }
}
fn tempo(us_per_qn: u32) -> TrackEventKind<'static> {
    TrackEventKind::Meta(MetaMessage::Tempo(u24::new(us_per_qn)))
}
fn eot() -> TrackEventKind<'static> {
    TrackEventKind::Meta(MetaMessage::EndOfTrack)
}

/// A short two-note melody on channel 0 (nothing on any other channel), as an in-memory `Smf`.
pub(super) fn two_note_song() -> Smf<'static> {
    Smf {
        header: Header::new(Format::Parallel, Timing::Metrical(u15::new(TPQN))),
        tracks: vec![vec![
            ev(0, tempo(500_000)), // 120 bpm
            ev(0, note(0, 60, true)),
            ev(192, note(0, 60, false)),
            ev(0, note(0, 64, true)),
            ev(192, note(0, 64, false)),
            ev(0, eot()),
        ]],
    }
}

/// A song with a **2-note chord on channel 0** (both struck on the same musical step ⇒ that
/// musical step serializes into a stack of ≥2 ticks) and a **single note on channel 1** (1
/// tick). The change counts of that musical step differ across lanes. So the global grid must
/// widen it to `D = max cᵢ` and freeze channel 1 for the extra ticks — the alignment behavior
/// under test.
pub(super) fn chord_plus_single_song() -> Smf<'static> {
    Smf {
        header: Header::new(Format::Parallel, Timing::Metrical(u15::new(TPQN))),
        tracks: vec![vec![
            ev(0, tempo(500_000)),
            ev(0, note(0, 60, true)), // chord on ch0
            ev(0, note(0, 64, true)),
            ev(0, note(1, 67, true)), // single note on ch1
            ev(192, note(0, 60, false)),
            ev(0, note(0, 64, false)),
            ev(0, note(1, 67, false)),
            ev(0, eot()),
        ]],
    }
}

/// A song that **re-articulates on both lanes at once**, which is what it takes to reach both
/// halves of the restrike pulse's lifetime.
///
/// Two channels sound, re-strike on the same middle musical step, and release together. A
/// re-strike is a note-off and a note-on at one quantized time — the restrike bit's
/// definition. Lanes take
/// their turns in ascending index, so that middle musical step serializes into two ticks and:
///
/// - channel 0 restrikes on the FIRST of them and is then **frozen** for the second, still
///   inside the musical step it struck in — its pulse is live and must survive;
/// - channel 1 restrikes on the second, and at the first tick of the release musical step it
///   is **waiting** out channel 0's turn — showing the lane tick it froze on, pulse and all, one
///   musical step too late.
///
/// No other fixture in this file reaches either.
pub(super) fn restruck_pair_song() -> Smf<'static> {
    Smf {
        header: Header::new(Format::Parallel, Timing::Metrical(u15::new(TPQN))),
        tracks: vec![vec![
            ev(0, tempo(500_000)),
            ev(0, note(0, 60, true)), // both sound through musical step 0
            ev(0, note(1, 67, true)),
            // musical step 1: each closes and reopens at the same quantized time — a RESTRIKE,
            // on both lanes, so the musical step serializes into two ticks.
            ev(192, note(0, 60, false)),
            ev(0, note(0, 60, true)),
            ev(0, note(1, 67, false)),
            ev(0, note(1, 67, true)),
            ev(192, note(0, 60, false)), // musical step 2: both release
            ev(0, note(1, 67, false)),
            ev(0, eot()),
        ]],
    }
}

/// The production (MovingHand) finger layout at a **small** width (`note_on_fingers = 2`), so
/// `io_dim` stays modest while the note-on classes keep their real 129-key span.
pub(super) fn io_tiny() -> IoConfig {
    IoConfig::new()
        .with_note_on_fingers(2)
        .with_finger_layout(FingerLayout::MovingHand)
}

/// Parse an in-memory song into the 16-lane [`ChannelsNotes`] the pipeline consumes.
pub(super) fn parse_song(smf: Smf<'static>, io: &IoConfig) -> ChannelsNotes {
    notes_sequence(smf, &NoteSequenceConfig::new(), io)
}

/// The globally-aligned grid of an in-memory song.
pub(super) fn aligned(smf: Smf<'static>, io: &IoConfig) -> AlignedSong {
    AlignedSong::new(&parse_song(smf, io), io, usize::MAX)
}

/// A whole aligned song as the model's `[1, ticks, 16 · io_dim]` input.
pub(super) fn aligned_window(aligned: &AlignedSong, io: &IoConfig, device: &Device) -> Tensor<3> {
    aligned_window_at(aligned, 0, aligned.t_global(), io, device)
}

/// The `len` grid ticks from `start` of an aligned song, as the model's `[1, len, 16 · io_dim]`
/// input: one training window.
pub(super) fn aligned_window_at(
    aligned: &AlignedSong,
    start: usize,
    len: usize,
    io: &IoConfig,
    device: &Device,
) -> Tensor<3> {
    Tensor::<3>::from_data(
        burn::tensor::TensorData::new(
            aligned.window_io(start, len, io),
            [1, len, LANES * io.io_dim()],
        ),
        device,
    )
}

/// Stack a lane's expanded ticks into a `[1, seq, io_dim]` single-lane tensor.
pub(super) fn lane_tensor(ticks: &[SingleTickNotes], io: &IoConfig, device: &Device) -> Tensor<3> {
    let lane_ticks: Vec<Tensor<1>> = ticks
        .iter()
        .map(|t| t.to_tensor(device, io, false))
        .collect();
    Tensor::stack::<2>(lane_ticks, 0).unsqueeze_dim::<3>(0)
}
