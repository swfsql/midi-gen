//! Integration tests that build tiny real models on the flex (CPU) backend and run them
//! end-to-end.
//!
//! These tests exercise full paths together: MIDI parse, stack expansion, grid alignment, model,
//! loss, and decode with legality projection.
//! Everything runs at toy sizes (1 Mamba-3 layer, `d_model = 2`, a few ticks) so the suite
//! stays fast.
//! [`crate::song::note_sequence::notes_sequence`] takes an in-memory `Smf`, so these tests
//! build songs in memory without touching the filesystem.
//!
//! **Builders** in this module: `tiny_io_ar_config` (1 Mamba-3 layer, `d_model = 2`, both lane
//! rims factored, chunk length 2), `ar_caches`, `ar_cursors`, `balanced_device`, in-memory
//! songs (`two_note_song`, `chord_plus_single_song`, `restruck_pair_song`), `parse_song`,
//! `aligned`, and `aligned_window`.
//!
//! **Test hints**, for every test in the crate:
//!
//! - A module with tests has a sibling `tests.rs` for pure logic and small tensor checks.
//!   There, `use super::*` imports parent and private items. A second `use burn::prelude::*`
//!   triggers a warning.
//! - `Device::default()` gives a plain flex device, and `.autodiff()` gives one for a backward
//!   test. A training test uses `balanced_device()` (autodiff with `Balanced`, as the binary
//!   trains) and builds windows as plain tensors.
//! - Read values back with `.into_data().iter::<f32>()` or `.into_scalar::<f32>()`.
//!   `Tensor::<D>::from_floats` requires a rank-`D` literal. From a flat `&[f32]`, build rank 1
//!   and call `.reshape([...])`.
//! - Derive each expected value by hand (`docs/agents/testing.md`, "Expected values").
//! - A toy io layout with real MIDI keys keeps `note_on_bins = 129`. Shrink `note_on_fingers`
//!   and the io axes instead (`key_pc_bins`, `key_octave_bins`, `drum_key_bins`,
//!   `instrument_group_bins`, `instrument_member_bins`). Keep
//!   `key_pc_bins · key_octave_bins ≥ note_on_bins − 1` so the axes hold every key. A toy
//!   `key_pc_bins` is also the modulus that splits a key.
//! - An octave axis with one class has a softmax of 1. The chain reduces to the pitch class,
//!   so expected values stay easy to derive.
//! - Build each toy lane tick for the lane it feeds. Lane 9 names a drum slot, and each other
//!   lane names a pitch class and an octave. The io writer cannot write a melodic io on lane 9.
//!   With one, the drum-key output head scores against an all-zero target, and the test fails
//!   at 15 lanes of 16.
//! - Prefer deterministic assertions: a greedy decode, one-hot weights, or a seeded
//!   `ChaCha8Rng`. An internal item can be `pub(crate)` for a test.
//! - Keep side effects at the parse boundary. Keep file and CUDA effects out of the core so
//!   tests build inputs in memory.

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

/// Smallest valid Mamba-3 block (`Complex2D`, `expand = 1`, head width 1, `nheads = d_model`).
/// Used to test wiring and shapes, not learned behavior.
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

/// Tiny model config for the given io layout: 1 Mamba-3 layer, `d_model = 2`, factored
/// finger and lane rims, rim copy on, and rank-2 chained heads.
/// The clock stays disabled by default.
/// Chunk length 2 makes a short window cross chunk boundaries and scan padding.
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

/// Same tiny model config with all sharing options enabled.
/// Ties both alphabets and the state rim, reads rim gates from each lane query, and factors
/// per-lane rim blocks through a rank-1 address bottleneck.
/// Production runs enable a subset. This config checks that all sharing options wire and train.
pub(super) fn tiny_io_ar_config_shared(io: &IoConfig) -> IoArConfig {
    tiny_io_ar_config(io)
        .with_tie_finger_alphabet(true)
        .with_tie_lane_alphabet(true)
        .with_tie_rims(true)
        .with_rim_gate_from_query(true)
        .with_lane_address_rank(Some(1))
}

/// Training device used by `main.rs`: autodiff with `Balanced` gradient checkpointing.
/// Backward tests build the model and caches on this device and build windows as plain tensors.
/// An autodiff input with another checkpointing strategy panics here, matching a real run.
pub(super) fn balanced_device() -> Device {
    Device::default().autodiff().gradient_checkpointing()
}

/// Zero caches for `model` on `device`, one cache per layer for `batch` rows.
pub(super) fn ar_caches(model: &IoAr, batch: usize, device: &Device) -> Vec<Mamba3Cache> {
    model.layers.zero_caches(batch, device)
}

/// Class-latent cursors at the start of a `ticks`-long sequence.
/// Window 0 of a song (or a fresh rollout) takes this cursor so start latents fire next.
pub(super) fn ar_cursors(ticks: usize) -> ClassCursors {
    ClassCursors::new(ticks)
}

/// True when every element of `t` is finite (no NaN or Inf).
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

/// In-memory `Smf` with a short two-note melody on channel 0 and all other channels silent.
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

/// In-memory `Smf` with a 2-note chord on channel 0 and one note on channel 1.
/// Channel 0 serializes into 2 change ticks and channel 1 into 1 change tick.
/// The grid widens the musical step to `D = Σᵢ cᵢ = 3` ticks and holds the idle lane.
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

/// In-memory `Smf` that restrikes on both lanes in the same musical step.
///
/// Two channels sound, restrike on the middle musical step, and release together.
/// A restrike is a note-off and a note-on at one musical step.
/// Lanes take turns in ascending index, so the middle musical step takes two ticks:
///
/// - Channel 0 restrikes on tick 1 and freezes on tick 2 with its restrike bit live.
/// - Channel 1 restrikes on tick 2, then waits during channel 0's turn in the release
///   musical step. While waiting, it shows its settled lane tick from musical step 1 without
///   the restrike bit.
pub(super) fn restruck_pair_song() -> Smf<'static> {
    Smf {
        header: Header::new(Format::Parallel, Timing::Metrical(u15::new(TPQN))),
        tracks: vec![vec![
            ev(0, tempo(500_000)),
            ev(0, note(0, 60, true)), // both sound through musical step 0
            ev(0, note(1, 67, true)),
            // Musical step 1: both lanes close and open at one time, creating a restrike on each.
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

/// Production `MovingHand` finger layout at width `note_on_fingers = 2` with 129 key classes.
pub(super) fn io_tiny() -> IoConfig {
    IoConfig::new()
        .with_note_on_fingers(2)
        .with_finger_layout(FingerLayout::MovingHand)
}

/// Parse an in-memory song into the 16-lane [`ChannelsNotes`] the pipeline consumes.
pub(super) fn parse_song(smf: Smf<'static>, io: &IoConfig) -> ChannelsNotes {
    notes_sequence(smf, &NoteSequenceConfig::new(), io)
}

/// The grid of an in-memory song.
pub(super) fn aligned(smf: Smf<'static>, io: &IoConfig) -> AlignedSong {
    AlignedSong::new(&parse_song(smf, io), io, usize::MAX)
}

/// A whole grid as the model's `[1, ticks, 16 · io_dim]` input.
pub(super) fn aligned_window(aligned: &AlignedSong, io: &IoConfig, device: &Device) -> Tensor<3> {
    aligned_window_at(aligned, 0, aligned.t_global(), io, device)
}

/// The `len` grid ticks from `start` of a grid, as the model's `[1, len, 16 · io_dim]` input:
/// one training window.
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
