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
    let patch_dim = outer_io.patch_dim;
    let patches_maxlen = mini_epoch.channels[0].len().min(SAMPLE_PATCHES);
    // cap in MUSICAL STEPS (not expanded ticks), so every lane covers the same
    // musical-step range → their settled ticks stay aligned after collapse.
    let max_steps = patches_maxlen * patch_dim;

    // CPU device where the per-lane decodes are gathered and combined.
    let mut cpu_device = Device::flex();
    crate::utils::device::configure_dtype(&mut cpu_device);

    let clock_enabled = model_config.common.clock.enabled;
    let clock_periods = &model_config.common.clock.periods;

    // Phase 1 (on `device`): decode each lane INDEPENDENTLY on the in-distribution
    // **stacked** stream (the model learned to build chords one finger per tick — a
    // full simultaneous chord would be out-of-distribution), then keep only the
    // **settled** decoded tick of each clock run (= one musical step, the only tick
    // that renders). Each lane yields exactly `n_steps` settled `[1, 1, io]` CPU tensors
    // (same across lanes: they share the song's musical steps), so the collapse re-aligns
    // the ragged expanded lanes back onto the musical-step grid.
    let mut lane_settled: Vec<Vec<Tensor<3>>> = Vec::with_capacity(16);
    let mut n_steps_ref: Option<usize> = None;
    for lane in 0..16 {
        // this lane's musical-step ticks (flatten patches), capped, then stack-expanded.
        let steps: Vec<crate::auto_encoder::note_sequence::SingleTickNotes> = mini_epoch.channels
            [lane]
            .iter()
            .flat_map(|p| p.patch.iter().cloned())
            .take(max_steps)
            .collect();
        let expanded = crate::auto_encoder::note_sequence::expand_lane(&steps, outer_io);
        // settled[i] = last tick of its clock run = the next tick does not freeze the
        // clock (or `i` is the last). Its count equals the musical-step count.
        let settled: Vec<bool> = (0..expanded.len())
            .map(|i| i + 1 == expanded.len() || !expanded[i + 1].stack_bit)
            .collect();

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
        // Per-lane positional-clock cursor, advanced across the expanded stream (frozen
        // across stacks via `stack_bit`), carried over the patch_dim decode windows.
        let mut clock_cursor = crate::auto_encoder::clock::ClockCursor::default();

        let mut settled_ticks: Vec<Tensor<3>> = Vec::new();
        // decode the expanded stream in patch_dim windows (truncated BPTT; caches carry).
        for (w, chunk) in expanded.chunks(patch_dim).enumerate() {
            let off = w * patch_dim;
            let len = chunk.len();
            let ticks: Vec<Tensor<1>> = chunk.iter().map(|t| t.to_tensor(device, outer_io)).collect();
            let ipatch: Tensor<3> = Tensor::stack::<2>(ticks, 0).unsqueeze_dim::<3>(0); // [1, len, io]
            assert_eq!([batch_size, len, outer_io.io_dim()], ipatch.dims());

            let clock_3: Option<Tensor<3>> = clock_enabled.then(|| {
                let positions = clock_cursor.positions_ticks(chunk);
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
            let (reconstructed, decoder_caches_): (Tensor<3>, Mamba3Caches) = model
                .decoder
                .forward_with_caches(
                    crate::auto_encoder::clock::cat_clock3(z, &clock_3),
                    decoder_caches,
                );
            decoder_caches = decoder_caches_;

            // move to CPU, then keep only this window's settled ticks.
            let reconstructed_cpu: Tensor<3> =
                Tensor::from_data(reconstructed.into_data(), &cpu_device);
            for k in 0..len {
                if settled[off + k] {
                    settled_ticks.push(reconstructed_cpu.clone().narrow(1, k, 1)); // [1, 1, io]
                }
            }
        }
        if let Some(n) = n_steps_ref {
            assert_eq!(n, settled_ticks.len(), "lanes disagree on musical-step count");
        } else {
            n_steps_ref = Some(settled_ticks.len());
        }
        lane_settled.push(settled_ticks);
    }
    let n_steps = n_steps_ref.unwrap_or(0);

    // Phase 2 (CPU): recombine the 16 lanes at MUSICAL-STEP granularity and run the
    // MIDI-emitting cleanup in patch_dim windows. Only settled ticks are fed, so
    // `clean_decoded_latents` renders each as one musical step (one clock advance) —
    // intermediate stack ticks contribute no events and no duration (frozen clock).
    let mut smfs = SmfState::new(batch_size, note_sequence_config);
    let mut s = 0usize;
    while s < n_steps {
        let win = (n_steps - s).min(patch_dim);
        // [16, win, io]: for each lane cat its settled ticks [s, s+win) along time.
        let channels: Vec<Tensor<3>> = (0..16)
            .map(|lane| Tensor::cat(lane_settled[lane][s..s + win].to_vec(), 1))
            .collect();
        let channels_ipatch = Tensor::cat(channels, 0); // [16, win, io]
        assert_eq!(
            [batch_size * 16, win, outer_io.io_dim()],
            channels_ipatch.dims()
        );

        let apply_activations = true;
        // reconstruction is a faithfulness test → decode greedily (argmax), not sampled.
        let greedy = true;
        // keep the opening note-ons (the iteration>0 guard is generation-only).
        let allow_first_iter_notes = true;
        let _clean = smfs.clean_decoded_latents(
            channels_ipatch,
            apply_activations,
            greedy,
            allow_first_iter_notes,
            s, // iteration: 0 on the first window only
            batch_size,
            outer_io,
            note_sequence_config.quantization,
            rng,
        );
        s += win;
    }

    for (s, smf) in smfs.smfs.iter().enumerate() {
        smf.save(out_dir.join(format!("reconstruction-{s}.mid")))
            .unwrap();
    }
}
