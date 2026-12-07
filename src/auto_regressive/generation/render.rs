//! **Teacher-forced render** diagnostics — the successor of the auto-encoder era's
//! `reconstruct_song` / `emit_quantized_song`.
//!
//! A free-run sample answers "what does the model invent?", which conflates two failures:
//! a bad next-tick distribution, and drift compounding over a rollout. These two renders
//! separate them, and both go through the *same* `super::rollout` loop as generation, so
//! they cannot disagree with it on timing, cleaning or freeze semantics:
//!
//! - [`render_teacher_forced`] feeds the song's REAL aligned grid at every tick and renders
//!   the model's own next-tick predictions. No drift is possible, so what you hear is purely
//!   the per-tick distribution. Play it against the reference below.
//! - [`emit_quantized_song`] renders the real grid itself — the exact input the model is
//!   trained on, after quantization / finger assignment / stack expansion. Emitted once per
//!   run as the thing every other render is compared to.
//!
//! The two *predicting* renders are each emitted twice, once per `Rollout::predicted_decode`
//! (the sampled one keeps the plain stem, the deterministic one gets `-argmax`). That third
//! axis separates a third failure: every frontier metric scores the ARGMAX decode while
//! generation SAMPLES, so a note gate parked in `(0, 0.5)` is invisible to the charts and loud in
//! the `.mid`. Sampled-vs-argmax at one checkpoint is the calibration gap; teacher-forced vs
//! free-run is the drift; either against the reference is the quality.

use super::{GenerationConfig, Rollout, build_aligned_seed_patches, decode_stem, rollout};
use crate::auto_regressive::model::IoAr;
use crate::sampling::DecodeSource;
use crate::song::io::IoConfig;
use crate::song::note_sequence::ChannelsNotes;
use burn::prelude::*;
use rand_chacha::ChaCha8Rng;

/// Render the model's next-tick predictions while it is fed the song's REAL grid at every
/// tick. This render has no drift, so it shows the quality of each prediction. Written as
/// `teacher-forced-0-0.mid`.
///
/// `ticks` caps how much of the song is rendered, in ticks of **actual song** — the opening
/// lead-in's establishment ticks are prepended on top (see
/// [`build_aligned_seed_patches`]), the same budget the free-run sample uses, so the two are
/// comparable side by side.
#[allow(clippy::too_many_arguments)]
pub fn render_teacher_forced(
    model: &IoAr,
    config: &GenerationConfig,
    song: &ChannelsNotes,
    ticks: usize,
    // One render per decode, all in ONE batched rollout — see `Rollout::outputs`. Teacher
    // forcing is where the two are most worth comparing: with drift ruled out, the whole
    // difference between the sampled and the argmax render IS the per-tick distribution's
    // spread around its own mode.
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
            feed_real: n, // the model always sees the truth …
            emit_real: 0, // … and we always hear its own answer
            total: n,
            outputs: &outputs,
        },
        out_dir,
        rng,
        None,
    );
}

/// Write the **ground-truth** quantized song — the actual model input, before any
/// prediction — as `quantized-song-0-0.mid`, so every render can be compared against what
/// the model is trying to reproduce. Emitted once (at the first checkpoint). `ticks` counts
/// song ticks, as in [`render_teacher_forced`].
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
        None, // every tick is real: no prediction is consulted, so no model is stepped
        config,
        device,
        Rollout {
            real_ticks: &real,
            feed_real: n,
            emit_real: n,
            total: n,
            // One output, and its decode is never consulted: every tick is real io. The
            // deterministic mode is the honest label for a dump that draws nothing.
            outputs: &[(DecodeSource::Greedy, "quantized-song")],
        },
        out_dir,
        rng,
        None,
    );
}

/// The io layout a render was produced under — kept next to the renders so a `.mid` can be
/// traced back to the grid that produced it.
pub fn render_summary(io: &IoConfig, ticks: usize) -> String {
    format!(
        "render: {ticks} aligned ticks; io_dim {} ({} fingers × [note gate | {} pc | {} octave | \
         {} drum key], instrument {} groups × {} members)",
        io.io_dim(),
        io.note_on_fingers,
        io.key_pc_bins,
        io.key_octave_bins,
        io.drum_key_bins,
        io.instrument_group_bins,
        io.instrument_member_bins,
    )
}
