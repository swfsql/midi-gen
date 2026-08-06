//! Integration tests that build **tiny** real models on the flex (CPU) backend and drive
//! them end-to-end. Unlike the per-module unit tests, these exercise whole forward paths
//! (encode → soft-VQ → decode; the AR prior; the MIDI-parse → stacked-tick → tensor → model
//! pipeline), so a shape/wiring regression that no single unit test would catch trips here.
//!
//! Everything runs at toy sizes (1 Mamba layer, `d_model = 2`, a handful of ticks) so the
//! whole file stays sub-second. Model construction reuses the same tiny-config idiom the
//! `Decoder::init` unit test introduced. The MIDI-file *read* effect is avoided entirely:
//! [`crate::auto_encoder::note_sequence::notes_sequence`] already takes an in-memory `Smf`,
//! so the data-pipeline test hand-builds one rather than touching the filesystem.

use burn::prelude::*;
use burn_mamba::mamba3::single_ssd::cache::Mamba3SingleSsdCachesConfig;
use burn_mamba::prelude::*;

use crate::auto_encoder::data::{FingerLayout, OuterConfig};
use crate::auto_encoder::note_sequence::{
    NoteSequenceConfig, SingleTickNotes, expand_lane, notes_sequence,
};
use crate::auto_encoder::{
    CodebookConfig, CommonConfig, DecoderConfig, EncoderConfig, SoftVqVaeConfig, shift_prev3,
};
use crate::auto_regressive::AutoRegressiveConfig;
use crate::auto_regressive::data::InnerConfig;
use midly::num::*;
use midly::{Format, Header, MetaMessage, MidiMessage, Smf, Timing, TrackEvent, TrackEventKind};

mod ae_regression;
mod ae_roundtrip;
mod ar_alignment;
mod ar_regression;
mod ar_roundtrip;
mod ar_z_cache;
mod data_pipeline;
mod generation_clean;
mod tail_padding;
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
        .with_rope_fraction(1.0)
        .with_rotation(RotationKind::Complex2D)
}

/// A tiny full VQ-VAE config: 1-layer encoder/decoder, `d_model = 2`, the given io/latent/
/// codebook widths. `note_on_fingers`/`instrument_bins`/`stack_bins` are set to a
/// self-consistent toy layout (only consulted if the silence gate is enabled, which it
/// is not here). Clock stays default-disabled.
pub(super) fn tiny_ae_config(
    input_dim: usize,
    latent_dim: usize,
    codebook_size: usize,
) -> SoftVqVaeConfig {
    let common = CommonConfig::new(input_dim, latent_dim)
        .with_note_on_fingers(2)
        .with_instrument_bins(3)
        .with_stack_bins(1);
    let mb = tiny_mamba3(2);
    SoftVqVaeConfig::new(
        common.clone(),
        EncoderConfig::new(common.clone(), 1, mb.clone()),
        CodebookConfig::new(common.clone(), codebook_size),
        DecoderConfig::new(common, 1, mb),
    )
}

/// Like [`tiny_ae_config`], but with the io layout derived from a real [`OuterConfig`]
/// (dense key heads). The prev-tick conditioning (default-on) asserts at init that the
/// finger/instrument/stack counts exactly tile `input_dim`, so any test feeding a real
/// `outer.io_dim()` width must carry the real layout too (the bare [`tiny_ae_config`]
/// toy layout only tiles its own toy widths).
pub(super) fn tiny_ae_config_outer(outer: &OuterConfig, codebook_size: usize) -> SoftVqVaeConfig {
    let common = CommonConfig::new(outer.io_dim(), outer.latent_dim)
        .with_note_on_fingers(outer.note_on_fingers)
        .with_instrument_bins(outer.instrument_bins)
        .with_stack_bins(outer.stack_width());
    let mb = tiny_mamba3(2);
    SoftVqVaeConfig::new(
        common.clone(),
        EncoderConfig::new(common.clone(), 1, mb.clone()),
        CodebookConfig::new(common.clone(), codebook_size),
        DecoderConfig::new(common, 1, mb),
    )
}

/// Like [`tiny_ae_config`], with the **factorized key heads** enabled
/// (`CommonConfig::key_factor_dim = d_k`). The factorization asserts that the layout
/// fields exactly tile `input_dim`, so this derives them all from the real `OuterConfig`
/// instead of taking a bare width.
pub(super) fn tiny_ae_config_factored(
    outer: &OuterConfig,
    codebook_size: usize,
    d_k: usize,
) -> SoftVqVaeConfig {
    let common = CommonConfig::new(outer.io_dim(), outer.latent_dim)
        .with_note_on_fingers(outer.note_on_fingers)
        .with_instrument_bins(outer.instrument_bins)
        .with_stack_bins(outer.stack_width())
        .with_key_factor_dim(Some(d_k));
    let mb = tiny_mamba3(2);
    SoftVqVaeConfig::new(
        common.clone(),
        EncoderConfig::new(common.clone(), 1, mb.clone()),
        CodebookConfig::new(common.clone(), codebook_size),
        DecoderConfig::new(common, 1, mb),
    )
}

/// Fresh single-SSD caches for the tiny encoder, at `batch` on `device`.
pub(super) fn encoder_caches(cfg: &SoftVqVaeConfig, batch: usize, device: &Device) -> Mamba3Caches {
    Mamba3SingleSsdCachesConfig::new_from_block_config(
        cfg.encoder.n_layer,
        batch,
        cfg.encoder.mamba_block.clone(),
    )
    .init(device)
    .into()
}

/// Fresh single-SSD caches for the tiny decoder, at `batch` on `device`.
pub(super) fn decoder_caches(cfg: &SoftVqVaeConfig, batch: usize, device: &Device) -> Mamba3Caches {
    Mamba3SingleSsdCachesConfig::new_from_block_config(
        cfg.decoder.n_layer,
        batch,
        cfg.decoder.mamba_block.clone(),
    )
    .init(device)
    .into()
}

/// A tiny AR config over 16 channels: `latents_per_channel`/`codebook_size` set small so the
/// io/early-output widths (`16··`) stay manageable.
pub(super) fn tiny_ar_config(
    latents_per_channel: usize,
    codebook_size: usize,
) -> AutoRegressiveConfig {
    let inner = InnerConfig::new()
        .with_latents_per_channel(latents_per_channel)
        .with_codebook_size(codebook_size);
    AutoRegressiveConfig::new(inner, 1, tiny_mamba3(2))
}

/// [`tiny_ar_config`] with both shared-alphabet rims on: input embed `d_z`, tied code
/// readout (`code_factor_dim = latents_per_channel`, the tie's requirement).
pub(super) fn tiny_ar_config_factored(
    latents_per_channel: usize,
    codebook_size: usize,
    d_z: usize,
) -> AutoRegressiveConfig {
    tiny_ar_config(latents_per_channel, codebook_size)
        .with_latent_factor_dim(Some(d_z))
        .with_code_factor_dim(Some(latents_per_channel))
        .with_tie_code_unembed(true)
}

/// Fresh single-SSD caches for the tiny AR, at `batch` on `device`.
pub(super) fn ar_caches(cfg: &AutoRegressiveConfig, batch: usize, device: &Device) -> Mamba3Caches {
    Mamba3SingleSsdCachesConfig::new_from_block_config(cfg.n_layer, batch, cfg.mamba_block.clone())
        .init(device)
        .into()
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

/// A song with a **2-note chord on channel 0** (both struck on the same step ⇒ that step
/// serializes into a stack of ≥2 ticks) and a **single note on channel 1** (1 tick). The
/// per-step change counts differ across lanes, so the AR global grid must widen that step to
/// `D = max cᵢ` and freeze channel 1 for the extra ticks — the alignment behavior under test.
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

/// The production (MovingHand) finger layout at a **tiny** latent width (`latent_dim = 2`,
/// `note_on_fingers = 2`) so the io width stays small and — crucially — `latent_dim` matches
/// the tiny model's codebook (the `regression_loss` layout assertions require this).
pub(super) fn outer_tiny() -> OuterConfig {
    OuterConfig::new()
        .with_note_on_fingers(2)
        .with_finger_layout(FingerLayout::MovingHand)
        .with_latent_dim(2)
}

/// Stack a lane's expanded ticks into a `[1, seq, io_dim]` model input.
pub(super) fn lane_tensor(
    ticks: &[SingleTickNotes],
    outer: &OuterConfig,
    device: &Device,
) -> Tensor<3> {
    let rows: Vec<Tensor<1>> = ticks.iter().map(|t| t.to_tensor(device, outer)).collect();
    Tensor::stack::<2>(rows, 0).unsqueeze_dim::<3>(0)
}

/// Parse [`two_note_song`] and serialize channel 0 into the model's `[1, seq, io_dim]` input.
pub(super) fn parsed_lane_input(outer: &OuterConfig, device: &Device) -> Tensor<3> {
    let cn = notes_sequence(two_note_song(), &NoteSequenceConfig::new(), outer);
    let ticks = expand_lane(&cn.channels[0].notes, outer);
    lane_tensor(&ticks, outer, device)
}
