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

use crate::auto_encoder::{
    CodebookConfig, CommonConfig, DecoderConfig, EncoderConfig, SoftVqVaeConfig,
};
use crate::auto_regressive::AutoRegressiveConfig;
use crate::auto_regressive::data::InnerConfig;

mod ae_roundtrip;
mod ar_roundtrip;
mod data_pipeline;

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
pub(super) fn tiny_ar_config(latents_per_channel: usize, codebook_size: usize) -> AutoRegressiveConfig {
    let inner = InnerConfig::new()
        .with_latents_per_channel(latents_per_channel)
        .with_codebook_size(codebook_size);
    AutoRegressiveConfig::new(inner, 1, tiny_mamba3(2))
}

/// Fresh single-SSD caches for the tiny AR, at `batch` on `device`.
pub(super) fn ar_caches(cfg: &AutoRegressiveConfig, batch: usize, device: &Device) -> Mamba3Caches {
    Mamba3SingleSsdCachesConfig::new_from_block_config(
        cfg.n_layer,
        batch,
        cfg.mamba_block.clone(),
    )
    .init(device)
    .into()
}

/// True iff every element of `t` is finite (no NaN/Inf) — the basic health check for a
/// forward pass through a freshly-initialized tiny model.
pub(super) fn all_finite<const D: usize>(t: &Tensor<D>) -> bool {
    t.clone().into_data().iter::<f32>().all(|v| v.is_finite())
}
