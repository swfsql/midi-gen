//! AR global-grid alignment: [`align_z_hat`] places the 16 ragged per-lane stacked
//! streams onto one shared grid where a musical step spans `D = maxᵢ cᵢ` global ticks, each
//! lane serializing its `cᵢ` changes then **freezing** (repeating its settled latent) for the
//! rest of the step. This drives a real (tiny) encoder + codebook, then checks the assembled
//! grid against the step lengths [`segment_steps`] reports — the alignment's core contract.

use super::*;
use crate::auto_encoder::note_sequence::{NoteSequenceConfig, expand_lane, notes_sequence};
use crate::auto_regressive::train::{
    ArGridPlan, GridSidecars, align_z_hat, build_sidecars, encode_song_lane_z_hat, segment_steps,
};

const K: usize = 4; // codebook size

/// One song's full aligned grid, exactly as `Env::build_song_grids` assembles it:
/// plan → encode to `ẑ` → align → recover `z`/`probs` through the codebook.
pub(super) struct Grid {
    pub(super) t_global: usize,
    pub(super) z_hat: Vec<f32>,
    pub(super) z: Vec<f32>,
    pub(super) probs: Vec<f32>,
    pub(super) sidecars: GridSidecars,
}

/// Build [`Grid`] for `cn` over the first `budget`-covering musical steps.
pub(super) fn aligned_grid(
    cn: &crate::auto_encoder::note_sequence::ChannelsNotes,
    outer: &crate::auto_encoder::data::OuterConfig,
    cfg: &crate::auto_encoder::SoftVqVaeConfig,
    model: &crate::auto_encoder::SoftVqVaeModel,
    budget: usize,
    device: &Device,
) -> Grid {
    let latent = outer.latent_dim;
    let plan = ArGridPlan::new(cn, outer);
    let lanes = encode_song_lane_z_hat(&plan, &model.encoder, cfg, outer, device);
    let (t_global, z_hat) = align_z_hat(&plan, &lanes, latent, budget);
    let sidecars = build_sidecars(&plan, budget);

    // The codebook is a pure per-row map, so ticks and channels flatten together.
    let zh: Tensor<3> = Tensor::<3>::from_data(
        burn::tensor::TensorData::new(z_hat.clone(), [1, t_global * 16, latent]),
        device,
    );
    let (probs, z) = model.codebook.forward(zh);
    Grid {
        t_global,
        z_hat,
        z: z.into_data().iter::<f32>().collect(),
        probs: probs.into_data().iter::<f32>().collect(),
        sidecars,
    }
}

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
    let cfg = tiny_ae_config_outer(&outer, K);
    let model = cfg.init(&device);
    let g = aligned_grid(&cn, &outer, &cfg, &model, usize::MAX, &device);

    // the global clock is exactly the run-length grid: step s repeated D_s times.
    assert_eq!(expected_clock, g.sidecars.clock_positions);
    assert_eq!(g.t_global, g.sidecars.clock_positions.len());

    // channel-major payload widths line up with t_global × 16.
    assert_eq!(g.t_global * 16 * latent, g.z_hat.len());
    assert_eq!(g.t_global * 16 * latent, g.z.len());
    assert_eq!(g.t_global * 16 * K, g.probs.len());
    assert_eq!(g.t_global * 16, g.sidecars.active.len());
    assert_eq!(g.t_global * 16, g.sidecars.transition.len());

    // the chord makes at least one step span >1 global tick (the freeze path is exercised).
    assert!(
        (0..n_steps).any(|s| d_of(s) > 1),
        "expected a stacked (D>1) step"
    );

    // every payload value is finite (encoder/codebook produced usable z/probs).
    assert!(g.z_hat.iter().all(|v| v.is_finite()));
    assert!(g.z.iter().all(|v| v.is_finite()));
    assert!(g.probs.iter().all(|v| v.is_finite()));
}

#[test]
fn stacked_flags_mark_exactly_the_serialization_ticks_of_multi_tick_steps() {
    let device = Device::default();
    let outer = outer_tiny();
    let cn = notes_sequence(chord_plus_single_song(), &NoteSequenceConfig::new(), &outer);
    let steps: Vec<Vec<(usize, usize)>> = (0..16)
        .map(|c| segment_steps(&expand_lane(&cn.channels[c].notes, &outer)))
        .collect();
    let n_steps = steps[0].len();
    let d_of = |s: usize| (0..16).map(|c| steps[c][s].1).max().unwrap().max(1);

    let cfg = tiny_ae_config_outer(&outer, K);
    let model = cfg.init(&device);
    let g = aligned_grid(&cn, &outer, &cfg, &model, usize::MAX, &device);
    assert_eq!(g.t_global * 16, g.sidecars.stacked.len());

    // Hand-derived from the own-OR-prev convention: a stack of `len` ticks carries bits
    // `[1 × (len−1), 0]`, and the grid tick BEFORE any step's first tick is always a
    // settled or freeze tick (bit 0). So within a step spanning `D` grid ticks, a lane's
    // stacked flags are `[1 × len, 0 × (D − len)]` when `len > 1` (the settled tick is
    // still stacked via its predecessor), and all-0 for a single-change step — freezes
    // are never "stacked".
    let mut g_cursor = 0usize; // global tick cursor
    for s in 0..n_steps {
        let d = d_of(s);
        for dd in 0..d {
            for c in 0..16 {
                let len = steps[c][s].1;
                let expected = if len > 1 && dd < len { 1.0 } else { 0.0 };
                assert_eq!(
                    expected,
                    g.sidecars.stacked[(g_cursor + dd) * 16 + c],
                    "step {s}, in-step tick {dd}, channel {c} (len {len}, D {d})"
                );
            }
        }
        g_cursor += d;
    }
    // the chord lane exercises the stacked=1 branch at least once.
    assert!(g.sidecars.stacked.iter().any(|&v| v == 1.0));
}

#[test]
fn needed_global_ticks_truncates_the_grid_to_a_prefix() {
    let device = Device::default();
    let outer = outer_tiny();
    let latent = outer.latent_dim;
    let cn = notes_sequence(chord_plus_single_song(), &NoteSequenceConfig::new(), &outer);
    let cfg = tiny_ae_config_outer(&outer, K);
    let model = cfg.init(&device);

    // requesting a single global tick yields exactly the first musical step's worth of grid.
    let g = aligned_grid(&cn, &outer, &cfg, &model, 1, &device);
    // clock positions are all 0 (only step 0 fits) and payload widths stay consistent.
    assert!(g.sidecars.clock_positions.iter().all(|&p| p == 0));
    assert_eq!(g.t_global * 16 * latent, g.z_hat.len());
    assert!(g.t_global >= 1);
}
