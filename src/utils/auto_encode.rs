//! Reconstruct a song through the trained VQ-VAE and write it out as `.mid`.
//!
//! [`reconstruct_mini_epoch`] runs encode → codebook → decode over every patch
//! of one song (16 channels in parallel, `batch_size = 1`), cleans the decoded
//! tick events with the generation heuristics ([`SmfState::clean_decoded_latents`]),
//! and saves the resulting MIDI. It is reused both as a sanity check and as the
//! periodic sampling step during auto-encoder training.

use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::train::MiniEpoch;
use crate::auto_encoder::{SoftVqVaeConfig, SoftVqVaeModel};
use crate::auto_regressive::generation::SmfState;
use burn::prelude::*;
use burn_mamba::mamba3::single_ssd::cache;
use burn_mamba::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::path::Path;

/// Reconstruct a single song ([`MiniEpoch`], 16 channels) with the (non-autodiff)
/// auto-encoder `model` and write the reconstruction(s) as `.mid` into `out_dir`.
///
/// `model` must live on `device` (e.g. `model.valid()` for the inner backend).
pub fn reconstruct_mini_epoch(
    model: &SoftVqVaeModel,
    model_config: &SoftVqVaeConfig,
    mini_epoch: &MiniEpoch,
    outer_io: &OuterConfig,
    note_sequence_config: &NoteSequenceConfig,
    device: &Device,
    out_dir: &Path,
    rng: &mut ChaCha8Rng,
) {
    std::fs::create_dir_all(out_dir).ok();
    let batch_size = 1;

    let mut encoder_caches: Mamba3Caches =
        cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
            model_config.encoder.n_layer,
            16 * batch_size,
            model_config.encoder.mamba_block.clone(),
        )
        .init(device)
        .into();
    let mut decoder_caches: Mamba3Caches =
        cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
            model_config.decoder.n_layer,
            16 * batch_size,
            model_config.decoder.mamba_block.clone(),
        )
        .init(device)
        .into();

    let mut smfs = SmfState::new(batch_size, note_sequence_config);

    let patches_maxlen = mini_epoch.channels[0].len().min(8);
    for j in 0..patches_maxlen {
        let channels_ipatch: Tensor<3> = mini_epoch.single_patch_to_tensor(j, outer_io, device);
        assert_eq!(
            [batch_size * 16, outer_io.patch_dim, outer_io.io_dim()],
            channels_ipatch.dims()
        );

        let (z_hat, encoder_caches_): (Tensor<2>, Mamba3Caches) =
            model.encoder.forward_with_caches(channels_ipatch, encoder_caches, None);
        encoder_caches = encoder_caches_;
        let (_probs, z): (_, Tensor<2>) = model.codebook.forward(z_hat);
        assert_eq!([batch_size * 16, outer_io.latent_dim], z.dims());
        let (reconstructed, decoder_caches_): (Tensor<3>, Mamba3Caches) =
            model
                .decoder
                .forward_with_caches(z, outer_io.patch_dim, decoder_caches, None);
        decoder_caches = decoder_caches_;

        let apply_activations = true;
        let _clean = smfs.clean_decoded_latents(
            reconstructed,
            apply_activations,
            j,
            batch_size,
            outer_io,
            note_sequence_config.quantization,
            rng,
        );
    }

    for (s, smf) in smfs.smfs.iter().enumerate() {
        smf.save(out_dir.join(format!("reconstruction-{s}.mid")))
            .unwrap();
    }
}
