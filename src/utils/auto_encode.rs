//! Reconstruct a song through the trained VQ-VAE and write it out as `.mid`.
//!
//! [`reconstruct_song`] stack-expands each lane (as training does), runs encode →
//! codebook → decode, collapses to the settled tick of each clock run (one musical
//! step), cleans the decoded tick events with the generation heuristics
//! ([`SmfState::clean_decoded_latents`]), and saves the resulting MIDI. It is reused
//! both as a sanity check and as the periodic sampling step during auto-encoder training.

use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::{ChannelsNotes, NoteSequenceConfig};
use crate::auto_encoder::{SoftVqVaeConfig, SoftVqVaeModel};
use crate::auto_regressive::generation::{MARKER_KEY_START, SmfState};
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
    channels_notes: &ChannelsNotes,
    note_sequence_config: &NoteSequenceConfig,
    out_dir: &Path,
) {
    std::fs::create_dir_all(out_dir).ok();
    // The ground truth is the raw musical-step song (no stacks — those live only in the
    // AE's per-lane encode grammar; rendering is always at musical-step granularity).
    let smf = channels_notes.to_smf(note_sequence_config);
    smf.save(out_dir.join("quantized-song.mid"))
        .expect("failed to save the quantized ground-truth song");
}

/// Reconstruct a single song (raw musical-step [`ChannelsNotes`], 16 channels) with the
/// (non-autodiff) auto-encoder `model` and write the reconstruction(s) as `.mid`.
///
/// `model` must live on `device` (e.g. `model.valid()` for the inner backend).
///
/// Each lane is stack-**expanded exactly as training does** (`expand_lane` on the raw
/// lane — the model learned to build chords one finger per tick, so a full simultaneous
/// chord or a lead-in it never saw would be out-of-distribution), decoded independently
/// (low peak VRAM: one lane resident at a time, moved to CPU immediately), and then
/// collapsed to its **settled** ticks (the last tick of each clock run = one musical
/// step). Every lane yields the same `n_steps` settled `[1,1,io]` tensors (they share the
/// song's musical steps), re-aligning the ragged expanded lanes onto the musical-step grid
/// for the CPU MIDI cleanup. Note-less lanes are decoded like any other (the AE learns to
/// hold them silent in the wide-silence phase — a capability the AR relies on, so it is
/// exactly what the recon should surface).
pub fn reconstruct_song(
    model: &SoftVqVaeModel,
    model_config: &SoftVqVaeConfig,
    channels_notes: &ChannelsNotes,
    outer_io: &OuterConfig,
    note_sequence_config: &NoteSequenceConfig,
    device: &Device,
    out_dir: &Path,
    rng: &mut ChaCha8Rng,
) {
    use crate::auto_encoder::note_sequence::{SingleTickNotes, expand_lane};
    std::fs::create_dir_all(out_dir).ok();
    let batch_size = 1;
    let patch_dim = outer_io.patch_dim;
    // cap in MUSICAL STEPS, so every lane covers the same musical-step range → their
    // settled ticks stay aligned after collapse. All lanes share the song's step count.
    let n_steps = channels_notes.channels[0]
        .notes
        .len()
        .min(SAMPLE_PATCHES * patch_dim);

    // CPU device where the per-lane decodes are gathered and combined.
    let mut cpu_device = Device::flex();
    crate::utils::device::configure_dtype(&mut cpu_device);

    let clock_enabled = model_config.common.clock.enabled;
    let clock_periods = &model_config.common.clock.periods;

    let mut lane_settled: Vec<Vec<Tensor<3>>> = Vec::with_capacity(16);
    for lane in 0..16 {
        // this lane's first `n_steps` raw musical-step ticks, stack-expanded exactly as
        // training (`from_single_song_stacked`) — the raw lane, no null/instrument lead-in.
        // Note-less lanes go through the same path (all-rest ⇒ every tick settled): the
        // recon should show whether the AE holds them silent (a wide-silence capability
        // the AR relies on), not hide them.
        let steps: Vec<SingleTickNotes> = channels_notes.channels[lane]
            .notes
            .iter()
            .take(n_steps)
            .cloned()
            .collect();
        let expanded = expand_lane(&steps, outer_io);
        // settled[i] = the last tick of its clock run = a tick whose (look-ahead) stack
        // bit is 0 ("no more coming"). Its count equals the musical-step count.
        let settled: Vec<bool> = (0..expanded.len())
            .map(|i| !expanded[i].stack_bit)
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
        // Prev-tick boundary carried across the decode windows (teacher-forced recon:
        // prev = the input shifted by one; `None` = lane start ⇒ zeros in the shift).
        let mut prev_boundary: Option<Tensor<2>> = None;
        // decode the expanded stream in patch_dim windows (truncated BPTT; caches carry).
        for (w, chunk) in expanded.chunks(patch_dim).enumerate() {
            let off = w * patch_dim;
            let len = chunk.len();
            let ticks: Vec<Tensor<1>> = chunk
                .iter()
                .map(|t| t.to_tensor(device, outer_io))
                .collect();
            let ipatch: Tensor<3> = Tensor::stack::<2>(ticks, 0).unsqueeze_dim::<3>(0); // [1, len, io]
            assert_eq!([batch_size, len, outer_io.io_dim()], ipatch.dims());

            let clock_3: Option<Tensor<3>> = clock_enabled.then(|| {
                let positions = clock_cursor.positions_ticks(chunk);
                crate::auto_encoder::clock::clock_signals(clock_periods, &positions, device)
            });

            let prev = model
                .prev_tick()
                .then(|| crate::auto_encoder::shift_prev3(ipatch.clone(), prev_boundary.take()));
            prev_boundary = Some(ipatch.clone().narrow(1, len - 1, 1).squeeze_dim(1));

            let (z_hat, encoder_caches_): (Tensor<3>, Mamba3Caches) =
                model.encoder.forward_with_caches(
                    crate::auto_encoder::clock::cat_clock3(ipatch, &clock_3),
                    prev.clone(),
                    encoder_caches,
                );
            encoder_caches = encoder_caches_;
            let (_probs, z): (_, Tensor<3>) = model.codebook.forward(z_hat);
            let (reconstructed, decoder_caches_, _gate_means): (Tensor<3>, Mamba3Caches, _) =
                model.decoder.forward_with_caches(
                    crate::auto_encoder::clock::cat_clock3(z, &clock_3),
                    prev,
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
        assert_eq!(
            n_steps,
            settled_ticks.len(),
            "settled-tick count must equal the musical-step count"
        );
        // Instrument majority vote (reconstruction faithfulness): the instrument is a
        // per-tick head (~92% accurate) that is CONSTANT per lane, but the MIDI emitter
        // LOCKS each channel to its FIRST settled tick's decoded instrument (a
        // generation-robustness heuristic that, at a fresh-state opening, is unreliable —
        // it made recon instruments look random). Overwrite every settled tick's
        // instrument segment with the per-lane majority one-hot so the lock (and the
        // null-block detection) see the robust value. Class 0 (no-instrument) can win for
        // a genuinely silent lane, which correctly renders it empty.
        if !settled_ticks.is_empty() {
            let instr_off = outer_io.note_on_width() + outer_io.restrike_width();
            let instr_bins = outer_io.instrument_bins;
            let classes: Vec<f32> = Tensor::cat(settled_ticks.clone(), 1) // [1, n_steps, io]
                .narrow(2, instr_off, instr_bins)
                .argmax(2)
                .reshape([n_steps])
                .float()
                .into_data()
                .iter::<f32>()
                .collect();
            let mut counts = vec![0usize; instr_bins];
            for c in classes {
                counts[c as usize] += 1;
            }
            let maj = counts
                .iter()
                .enumerate()
                .max_by_key(|&(_, &n)| n)
                .map(|(i, _)| i)
                .unwrap_or(0);
            let mut oh = vec![0f32; instr_bins];
            oh[maj] = 1.;
            let oh_t =
                Tensor::<1>::from_floats(oh.as_slice(), &cpu_device).reshape([1, 1, instr_bins]);
            for t in settled_ticks.iter_mut() {
                *t = t.clone().slice_assign(
                    [0..1, 0..1, instr_off..instr_off + instr_bins],
                    oh_t.clone(),
                );
            }
        }
        lane_settled.push(settled_ticks);
    }

    // Phase 2 (CPU): recombine the 16 lanes at MUSICAL-STEP granularity and run the
    // MIDI-emitting cleanup in patch_dim windows. Only settled ticks are fed, so
    // `clean_decoded_latents` renders each as one musical step (one clock advance) —
    // intermediate stack ticks contribute no events and no duration (frozen clock).
    let mut smfs = SmfState::new(batch_size, note_sequence_config);
    // Song-start phase marker (C3, same scheme as the generation rollout) — marks the
    // true beginning so leading silence in the reconstruction is identifiable.
    for b in 0..batch_size {
        smfs.emit_marker_note(b, note_sequence_config.quantization, MARKER_KEY_START, 2);
    }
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

        // reconstruction is a faithfulness test → decoder LOGITS decoded greedily
        // (argmax), not sampled; recon feeds pre-collapsed settled ticks (the V1
        // per-tick timing path, no frozen lanes).
        let _clean = smfs.clean_decoded_latents(
            channels_ipatch,
            crate::sampling::DecodeSource::Greedy,
            crate::auto_regressive::generation::CleanMode::Reconstruction,
            batch_size,
            outer_io,
            note_sequence_config.quantization,
            rng,
        );
        s += win;
    }

    // Diagnostic closing note (same as the generation rollout): dangling note-offs +
    // a common middle C on every channel, so each channel's instrument is audible at
    // a glance next to the reconstruction it just played.
    for b in 0..batch_size {
        smfs.emit_closing_diagnostic(b, note_sequence_config.quantization);
    }

    for (s, smf) in smfs.smfs.iter().enumerate() {
        smf.save(out_dir.join(format!("reconstruction-{s}.mid")))
            .unwrap();
    }
}
