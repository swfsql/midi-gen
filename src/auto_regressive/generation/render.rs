//! **Teacher-forced render** and **ground-truth render** diagnostics.
//!
//! A free-run render conflates next-tick distribution errors with rollout drift. Both
//! diagnostics below run through `super::rollout`, so they share timing, legality projection,
//! and freeze semantics with [`super::generate_songs`]:
//!
//! - [`render_teacher_forced`] feeds the song's real grid at every tick and renders the
//!   model's next-tick predictions with zero drift.
//! - [`emit_quantized_song`] renders the real grid itself once per run as the ground-truth
//!   reference.
//!
//! The two predicting renders ([`super::generate_songs`] and [`render_teacher_forced`]) write
//! one `.mid` file per entry in `Rollout::outputs`. The sampled decode keeps the plain stem,
//! and the greedy decode adds `-argmax`. Comparing both decodes at one checkpoint shows the
//! calibration gap, because frontier metrics score argmax while free runs sample. Comparing
//! teacher-forced against free-run isolates drift, and comparing either against the
//! ground-truth render measures quality.

use super::{GenerationConfig, Rollout, build_aligned_seed_patches, decode_stem, rollout};
use crate::auto_regressive::model::IoAr;
use crate::sampling::DecodeSource;
use crate::song::io::IoConfig;
use crate::song::note_sequence::ChannelsNotes;
use burn::prelude::*;
use rand_chacha::ChaCha8Rng;

/// Render the model's next-tick predictions from the real grid at every tick.
///
/// Writes `teacher-forced-0-0.mid` (and `-argmax-0-0.mid` for greedy). `ticks` caps song ticks
/// before prepending opening lead-in ticks via [`build_aligned_seed_patches`].
#[allow(clippy::too_many_arguments)]
pub fn render_teacher_forced(
    model: &IoAr,
    config: &GenerationConfig,
    song: &ChannelsNotes,
    ticks: usize,
    // One render per decode source in one batched rollout (see `Rollout::outputs`).
    decodes: &[DecodeSource],
    device: &Device,
    out_dir: &std::path::Path,
    rng: &mut ChaCha8Rng,
) {
    let real = build_aligned_seed_patches(song, &config.io, ticks, device);
    let n = real.len();
    let stems: Vec<(DecodeSource, String)> = decodes
        .iter()
        .map(|&d| (d, decode_stem("teacher-forced", d)))
        .collect();
    let outputs: Vec<(DecodeSource, &str)> =
        stems.iter().map(|(d, s)| (*d, s.as_str())).collect();
    rollout(
        Some(model),
        config,
        device,
        Rollout {
            real_ticks: &real,
            feed_real: n, // Feed real ticks at every position.
            emit_real: 0, // Emit model predictions at every position.
            total: n,
            outputs: &outputs,
        },
        out_dir,
        rng,
        None,
    );
}

/// Write the ground-truth render as `quantized-song-0-0.mid` once at the first checkpoint.
///
/// `ticks` counts song ticks as in [`render_teacher_forced`].
pub fn emit_quantized_song(
    config: &GenerationConfig,
    song: &ChannelsNotes,
    ticks: usize,
    device: &Device,
    out_dir: &std::path::Path,
    rng: &mut ChaCha8Rng,
) {
    let real = build_aligned_seed_patches(song, &config.io, ticks, device);
    let n = real.len();
    rollout(
        None, // Emit real ticks only, so no model executes.
        config,
        device,
        Rollout {
            real_ticks: &real,
            feed_real: n,
            emit_real: n,
            total: n,
            // Use `Greedy` as the single stem label because every tick emits real io.
            outputs: &[(DecodeSource::Greedy, "quantized-song")],
        },
        out_dir,
        rng,
        None,
    );
}

/// Format a summary of the io layout and grid tick count for a render.
pub fn render_summary(io: &IoConfig, ticks: usize) -> String {
    format!(
        "Render: {ticks} grid ticks, io_dim {}. Layout: {} fingers ({} pc, {} octave, \
         {} drum key), {} groups x {} members.",
        io.io_dim(),
        io.note_on_fingers,
        io.key_pc_bins,
        io.key_octave_bins,
        io.drum_key_bins,
        io.instrument_group_bins,
        io.instrument_member_bins,
    )
}
