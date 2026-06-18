//! Reconstruct a song through the trained VQ-VAE and write it out as `.mid`.
//!
//! [`reconstruct_mini_epoch`] runs encode → codebook → decode over every patch
//! of one song (16 channels in parallel, `batch_size = 1`), cleans the decoded
//! tick events with the generation heuristics ([`SmfState::clean_decoded_latents`]),
//! and saves the resulting MIDI. It is reused both as a sanity check and as the
//! periodic sampling step during auto-encoder training.

use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::{ChannelsNotes, NoteSequence, NoteSequenceConfig};
use crate::auto_encoder::train::MiniEpoch;
use crate::auto_encoder::{SoftVqVaeConfig, SoftVqVaeModel};
use crate::auto_regressive::generation::SmfState;
use burn::prelude::*;
use burn_mamba::mamba3::single_ssd::cache;
use burn_mamba::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::path::Path;

/// How many leading patches (null + instrument lead-ins + song patches) to emit
/// per reconstruction/ground-truth sample.
pub const SAMPLE_PATCHES: usize = 16;

/// Write the *ground-truth* quantized song (the actual model input, before any
/// encode/decode) — the **whole** `mini_epoch`, every patch — as
/// `quantized-song.mid` into `out_dir`.
///
/// Emitted once (at the first checkpoint) so the periodic reconstructions can be
/// compared against the input the model is trying to reproduce. Unlike the
/// reconstructions (capped at [`SAMPLE_PATCHES`] for VRAM/time), this is the full
/// song so it is actually listenable.
pub fn emit_quantized_song(
    mini_epoch: &MiniEpoch,
    note_sequence_config: &NoteSequenceConfig,
    out_dir: &Path,
) {
    std::fs::create_dir_all(out_dir).ok();
    let patches = mini_epoch.channels[0].len();
    // flatten the per-channel patches back into a contiguous tick sequence.
    let channels: [NoteSequence; 16] = core::array::from_fn(|ch| {
        let mut notes = Vec::new();
        for p in 0..patches {
            notes.extend(mini_epoch.channels[ch][p].patch.iter().cloned());
        }
        NoteSequence { notes }
    });
    let channels_notes = ChannelsNotes {
        channels,
        song_id: 0,
    };
    let smf = channels_notes.to_smf(note_sequence_config);
    smf.save(out_dir.join("quantized-song.mid"))
        .expect("failed to save the quantized ground-truth song");
}

/// Reconstruct a single song ([`MiniEpoch`], 16 channels) with the (non-autodiff)
/// auto-encoder `model` and write the reconstruction(s) as `.mid` into `out_dir`.
///
/// `model` must live on `device` (e.g. `model.valid()` for the inner backend).
///
/// To keep peak VRAM low (burn does not reclaim the 16-lane peak), each MIDI
/// channel (lane) is decoded **independently** on `device` and its decoded ticks
/// are moved to the CPU immediately, so only one lane is resident on the GPU at a
/// time. The 16 lanes are then recombined on the CPU, where the MIDI-emitting
/// cleanup (which carries per-channel state across ticks) runs.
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
    let patches_maxlen = mini_epoch.channels[0].len().min(SAMPLE_PATCHES);

    // CPU device where the per-lane decodes are gathered and combined.
    let mut cpu_device = Device::flex();
    crate::utils::device::configure_dtype(&mut cpu_device);

    // Phase 1 (on `device`, e.g. CUDA): decode each lane on its own, batch=1, with
    // its own caches; ship each decoded tick to the CPU and drop the GPU tensor.
    // `lane_decoded[lane][j]` is a `[1, patch_dim, io_dim]` CPU tensor.
    let mut lane_decoded: Vec<Vec<Tensor<3>>> = Vec::with_capacity(16);
    for lane in 0..16 {
        let mut encoder_caches: Mamba3Caches =
            cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
                model_config.encoder.n_layer,
                batch_size,
                model_config.encoder.mamba_block.clone(),
            )
            .init(device)
            .into();
        let mut decoder_caches: Mamba3Caches =
            cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
                model_config.decoder.n_layer,
                batch_size,
                model_config.decoder.mamba_block.clone(),
            )
            .init(device)
            .into();

        // Per-lane positional-clock cursor, advanced across this lane's patches
        // (transparent null/instrument ticks don't advance). `None` when disabled.
        let mut clock_cursor = crate::auto_encoder::clock::ClockCursor::default();
        let clock_enabled = model_config.common.clock.enabled;
        let clock_periods = &model_config.common.clock.periods;

        let mut decoded_ticks: Vec<Tensor<3>> = Vec::with_capacity(patches_maxlen);
        for j in 0..patches_maxlen {
            let ipatch: Tensor<3> = mini_epoch
                .single_lane_patch_to_tensor(lane, j, outer_io, device)
                .unsqueeze_dim::<3>(0); // [1, patch_dim, io_dim]
            assert_eq!(
                [batch_size, outer_io.patch_dim, outer_io.io_dim()],
                ipatch.dims()
            );

            // Positional clock for this patch (fed to encoder + decoder, bypassing the
            // codebook), matching the AE training convention exactly.
            let clock_3: Option<Tensor<3>> = clock_enabled.then(|| {
                let positions = clock_cursor.positions_ticks(&mini_epoch.channels[lane][j].patch);
                crate::auto_encoder::clock::clock_signals(clock_periods, &positions, device)
            });

            let (z_hat, encoder_caches_): (Tensor<3>, Mamba3Caches) = model
                .encoder
                .forward_with_caches(
                    crate::auto_encoder::clock::cat_clock3(ipatch, &clock_3),
                    encoder_caches,
                );
            encoder_caches = encoder_caches_;
            let (_probs, z): (_, Tensor<3>) = model.codebook.forward(z_hat);
            assert_eq!(
                [batch_size, outer_io.patch_dim, outer_io.latent_dim],
                z.dims()
            );
            let (reconstructed, decoder_caches_): (Tensor<3>, Mamba3Caches) = model
                .decoder
                .forward_with_caches(
                    crate::auto_encoder::clock::cat_clock3(z, &clock_3),
                    decoder_caches,
                );
            decoder_caches = decoder_caches_;

            // move this lane's decoded tick to the CPU; the GPU tensor is freed.
            let reconstructed_cpu: Tensor<3> =
                Tensor::from_data(reconstructed.into_data(), &cpu_device);
            decoded_ticks.push(reconstructed_cpu);
        }
        lane_decoded.push(decoded_ticks);
    }

    // Phase 2 (CPU): recombine the 16 lanes per tick and run the MIDI-emitting
    // cleanup, which maintains per-channel state across ticks.
    let mut smfs = SmfState::new(batch_size, note_sequence_config);
    for j in 0..patches_maxlen {
        let channels_ipatch: Vec<Tensor<3>> =
            (0..16).map(|lane| lane_decoded[lane][j].clone()).collect();
        let channels_ipatch = Tensor::cat(channels_ipatch, 0); // [16, patch_dim, io_dim]
        assert_eq!(
            [batch_size * 16, outer_io.patch_dim, outer_io.io_dim()],
            channels_ipatch.dims()
        );

        let apply_activations = true;
        // reconstruction is a faithfulness test → decode greedily (argmax), not
        // sampled, so a ~99%-accurate model isn't flickered into wrong instruments/
        // notes by per-tick stochastic sampling.
        let greedy = true;
        // reconstruction's first patch (j==0) holds the song's real opening after the
        // 2 lead-in ticks — keep its note-ons (the iteration>0 guard is generation-only).
        let allow_first_iter_notes = true;
        let _clean = smfs.clean_decoded_latents(
            channels_ipatch,
            apply_activations,
            greedy,
            allow_first_iter_notes,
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
