//! AR global-grid alignment: [`build_aligned_ar_song`] places the 16 ragged per-lane stacked
//! streams onto one shared grid where a musical step spans `D = maxᵢ cᵢ` global ticks, each
//! lane serializing its `cᵢ` changes then **freezing** (repeating its settled `z`/code) for the
//! rest of the step. This drives a real (tiny) encoder + codebook, then checks the assembled
//! grid against the step lengths [`segment_steps`] reports — the alignment's core contract.

use super::*;
use crate::auto_encoder::note_sequence::{NoteSequenceConfig, expand_lane, notes_sequence};
use crate::auto_regressive::train::{build_aligned_ar_song, segment_steps};

const K: usize = 4; // codebook size

#[test]
fn aligned_grid_widens_each_step_to_the_max_lane_change_count_and_freezes() {
    let device = Device::default();
    let outer = outer_tiny();
    let latent = outer.latent_dim;
    let cn = notes_sequence(chord_plus_single_song(), &NoteSequenceConfig::new(), &outer);

    // reference step lengths per lane (what the aligner must agree with).
    let steps: Vec<Vec<(usize, usize)>> = (0..16)
        .map(|c| segment_steps(&expand_lane(&cn.channels[c].notes, &outer)))
        .collect();
    let n_steps = steps[0].len();
    let d_of = |s: usize| (0..16).map(|c| steps[c][s].1).max().unwrap().max(1);
    let expected_clock: Vec<usize> = (0..n_steps)
        .flat_map(|s| std::iter::repeat(s).take(d_of(s)))
        .collect();

    // a tiny AE supplies the encoder + codebook the aligner encodes lanes with.
    let cfg = tiny_ae_config(outer.io_dim(), latent, K);
    let model = cfg.init(&device);
    let aligned = build_aligned_ar_song(
        &cn,
        &model.encoder,
        &model.codebook,
        &cfg,
        &outer,
        latent,
        K,
        usize::MAX, // include every step
        &device,
    );

    // the global clock is exactly the run-length grid: step s repeated D_s times.
    assert_eq!(expected_clock, aligned.clock_positions);
    assert_eq!(aligned.t_global, aligned.clock_positions.len());

    // channel-major payload widths line up with t_global × 16.
    assert_eq!(aligned.t_global * 16 * latent, aligned.z.len());
    assert_eq!(aligned.t_global * 16 * K, aligned.probs.len());
    assert_eq!(aligned.t_global * 16, aligned.active.len());
    assert_eq!(aligned.t_global * 16, aligned.transition.len());

    // the chord makes at least one step span >1 global tick (the freeze path is exercised).
    assert!((0..n_steps).any(|s| d_of(s) > 1), "expected a stacked (D>1) step");

    // every payload value is finite (encoder/codebook produced usable z/probs).
    assert!(aligned.z.iter().all(|v| v.is_finite()));
    assert!(aligned.probs.iter().all(|v| v.is_finite()));
}

#[test]
fn needed_global_ticks_truncates_the_grid_to_a_prefix() {
    let device = Device::default();
    let outer = outer_tiny();
    let latent = outer.latent_dim;
    let cn = notes_sequence(chord_plus_single_song(), &NoteSequenceConfig::new(), &outer);
    let cfg = tiny_ae_config(outer.io_dim(), latent, K);
    let model = cfg.init(&device);

    // requesting a single global tick yields exactly the first musical step's worth of grid.
    let aligned = build_aligned_ar_song(
        &cn, &model.encoder, &model.codebook, &cfg, &outer, latent, K, 1, &device,
    );
    // clock positions are all 0 (only step 0 fits) and payload widths stay consistent.
    assert!(aligned.clock_positions.iter().all(|&p| p == 0));
    assert_eq!(aligned.t_global * 16 * latent, aligned.z.len());
    assert!(aligned.t_global >= 1);
}
