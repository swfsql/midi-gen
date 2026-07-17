//! The AR's per-song training data: stack-expansion, musical-step segmentation and
//! the globally-aligned grid (`build_aligned_ar_song`) the trainer consumes.

use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::ChannelsNotes;
use crate::auto_encoder::{Codebook, Encoder, SoftVqVaeConfig};
use burn::prelude::*;
use burn_mamba::mamba3::single_ssd::cache;
use burn_mamba::prelude::*;

/// One song's V2-aligned AR training data (host-side; uploaded to the train device by the
/// caller). See [`build_aligned_ar_song`]. All per-tick arrays are over the shared GLOBAL
/// grid (`t_global` ticks); the feature/channel order is channel-major, matching the AR
/// model's `[b, t, 16·]` layout.
pub(crate) struct AlignedArSong {
    pub(crate) t_global: usize,
    /// `[t_global * 16 * latent]` — the AR input `z` (channel-major per tick).
    pub(crate) z: Vec<f32>,
    /// `[t_global * 16 * k]` — the AR target soft code distribution (channel-major).
    pub(crate) probs: Vec<f32>,
    /// `[t_global]` — the musical-step index of each global tick (the frozen clock value).
    pub(crate) clock_positions: Vec<usize>,
    /// `[t_global * 16]` — 1.0 where the channel bears a note at that global tick.
    pub(crate) active: Vec<f32>,
    /// `[t_global * 16]` — 1.0 where the channel's content changed vs the previous global
    /// tick (a serialize step; a freeze tick repeats the settled state ⇒ no transition).
    pub(crate) transition: Vec<f32>,
    /// `[t_global * 16]` — 1.0 where the channel-tick is inside a multi-tick stack: its
    /// own OR the previous global tick's stack bit is set (the AE metric convention).
    /// Metric-only: splits the transition accuracy into the dense-rapid-change stacked
    /// case vs isolated single-change steps.
    pub(crate) stacked: Vec<f32>,
}

/// Segment a lane's **expanded** stream into musical steps: each step is the run
/// `[stack_bit=false, stack_bit=true…]` starting at a non-frozen tick. Returns
/// `(start, len)` per step; `len` = `cᵢ(s)` (the number of serialized changes).
pub(crate) fn segment_steps(expanded: &[crate::auto_encoder::note_sequence::SingleTickNotes]) -> Vec<(usize, usize)> {
    let mut steps = Vec::new();
    let mut i = 0;
    while i < expanded.len() {
        let start = i;
        // look-ahead stack bit: a step is a run of "more coming" (bit=1) ticks terminated
        // by the settled/last tick (bit=0). A normal single tick has bit=0 (a 1-tick step).
        while i < expanded.len() && expanded[i].stack_bit {
            i += 1;
        }
        if i < expanded.len() {
            i += 1; // consume the settled (bit=0) tick that ends the step
        }
        steps.push((start, i - start));
    }
    steps
}

/// Encode one lane's expanded tick stream through the AE (encoder → codebook), returning
/// host `(z [len*latent], probs [len*k])` row-major. In-distribution (the same stacked
/// stream training/recon use); the AE clock is frozen across stacks via `stack_bit`.
fn encode_lane_z_probs(
    ticks: &[crate::auto_encoder::note_sequence::SingleTickNotes],
    encoder: &Encoder,
    codebook: &Codebook,
    ae_config: &SoftVqVaeConfig,
    outer_io: &OuterConfig,
    device: &Device,
) -> (Vec<f32>, Vec<f32>) {
    let mut z_host: Vec<f32> = Vec::new();
    let mut probs_host: Vec<f32> = Vec::new();
    if ticks.is_empty() {
        return (z_host, probs_host);
    }
    let mut enc_caches: Mamba3Caches = cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
        ae_config.encoder.n_layer,
        1,
        ae_config.encoder.mamba_block.clone(),
    )
    .init(device)
    .into();
    let mut clock_cursor = crate::auto_encoder::clock::ClockCursor::default();
    let clock_enabled = ae_config.common.clock.enabled;
    let periods = &ae_config.common.clock.periods;
    // Prev-tick boundary carried across the encode windows (in-distribution: teacher-
    // forced shift, matching AE training; `None` = lane start ⇒ zeros in the shift).
    let mut prev_boundary: Option<Tensor<2>> = None;
    // decode in bounded windows (truncated BPTT; caches carry) to cap VRAM.
    const CHUNK: usize = 256;
    for chunk in ticks.chunks(CHUNK) {
        let ts: Vec<Tensor<1>> = chunk.iter().map(|t| t.to_tensor(device, outer_io)).collect();
        let ipatch: Tensor<3> = Tensor::stack::<2>(ts, 0).unsqueeze_dim::<3>(0); // [1, len, io]
        let clock_3: Option<Tensor<3>> = clock_enabled.then(|| {
            let positions = clock_cursor.positions_ticks(chunk);
            crate::auto_encoder::clock::clock_signals(periods, &positions, device)
        });
        let prev = encoder.prev_tick.then(|| {
            crate::auto_encoder::shift_prev3(ipatch.clone(), prev_boundary.take())
        });
        prev_boundary = Some(
            ipatch
                .clone()
                .narrow(1, chunk.len() - 1, 1)
                .squeeze_dim(1),
        );
        let (z_hat, enc_): (Tensor<3>, Mamba3Caches) = encoder.forward_with_caches(
            crate::auto_encoder::clock::cat_clock3(ipatch, &clock_3),
            prev,
            enc_caches,
        );
        enc_caches = enc_;
        let (probs, z): (Tensor<3>, Tensor<3>) = codebook.forward(z_hat);
        z_host.extend(z.into_data().iter::<f32>());
        probs_host.extend(probs.into_data().iter::<f32>());
    }
    (z_host, probs_host)
}

/// Build one song's globally-aligned AR training data (§6 of the V2 plan). For each lane
/// the raw musical-step notes are stack-**expanded** and encoded in-distribution; the 16
/// ragged lanes are then aligned onto a shared grid where musical step `s` spans
/// `D(s) = max(1, maxᵢ cᵢ(s))` ticks: lane `i` lays down its `cᵢ(s)` change-tick z/probs,
/// then **freezes** (repeats its settled z/probs) for `D(s) − cᵢ(s)` ticks — so a frozen
/// lane is literally static (same z, same target code). Only the first `needed_global_ticks`
/// of the grid are built + encoded (a curriculum prefix; bounds the encode cost).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_aligned_ar_song(
    song: &ChannelsNotes,
    encoder: &Encoder,
    codebook: &Codebook,
    ae_config: &SoftVqVaeConfig,
    outer_io: &OuterConfig,
    latent_dim: usize,
    k: usize,
    needed_global_ticks: usize,
    device: &Device,
) -> AlignedArSong {
    // 1. expand + segment every lane (cheap, host-side).
    let expanded: Vec<Vec<crate::auto_encoder::note_sequence::SingleTickNotes>> = (0..16)
        .map(|c| crate::auto_encoder::note_sequence::expand_lane(&song.channels[c].notes, outer_io))
        .collect();
    let steps: Vec<Vec<(usize, usize)>> = expanded.iter().map(|e| segment_steps(e)).collect();
    let n_steps = steps[0].len();
    for c in 1..16 {
        assert_eq!(n_steps, steps[c].len(), "lanes disagree on musical-step count");
    }

    // 2. how many musical steps fit in the requested global-tick prefix.
    let d_of = |s: usize| -> usize { (0..16).map(|c| steps[c][s].1).max().unwrap_or(1).max(1) };
    let mut needed_steps = 0usize;
    let mut acc = 0usize;
    while needed_steps < n_steps && acc < needed_global_ticks {
        acc += d_of(needed_steps);
        needed_steps += 1;
    }

    // 3. encode each lane's expanded prefix (up to the step boundary covering the prefix).
    let mut lane_z: Vec<Vec<f32>> = Vec::with_capacity(16);
    let mut lane_probs: Vec<Vec<f32>> = Vec::with_capacity(16);
    for c in 0..16 {
        let end = if needed_steps == 0 {
            0
        } else {
            let (s, l) = steps[c][needed_steps - 1];
            s + l
        };
        let (z, p) = encode_lane_z_probs(&expanded[c][0..end], encoder, codebook, ae_config, outer_io, device);
        lane_z.push(z);
        lane_probs.push(p);
    }

    // 4. build the global grid (z-level; freeze = repeat the settled local index).
    let mut z: Vec<f32> = Vec::new();
    let mut probs: Vec<f32> = Vec::new();
    let mut clock_positions: Vec<usize> = Vec::new();
    let mut active: Vec<f32> = Vec::new();
    let mut transition: Vec<f32> = Vec::new();
    let mut stacked: Vec<f32> = Vec::new();
    // previous global tick's local index per channel (for the transition flag).
    let mut prev_local: [Option<usize>; 16] = [None; 16];
    for s in 0..needed_steps {
        let d = d_of(s);
        for dd in 0..d {
            clock_positions.push(s);
            for c in 0..16 {
                let (start, len) = steps[c][s];
                let local = if dd < len { start + dd } else { start + len - 1 }; // freeze=settled
                z.extend_from_slice(&lane_z[c][local * latent_dim..(local + 1) * latent_dim]);
                probs.extend_from_slice(&lane_probs[c][local * k..(local + 1) * k]);
                let tick = &expanded[c][local];
                active.push(if tick.has_any_note() { 1. } else { 0. });
                let trans = match prev_local[c] {
                    Some(p) => !tick.same_content(&expanded[c][p]),
                    None => false, // first global tick: no transition (not a target tick)
                };
                transition.push(if trans { 1. } else { 0. });
                // Inside a multi-tick stack iff the own OR previous grid tick's stack
                // bit is set (a freeze tick repeats the settled bit-0 tick, so a frozen
                // span is never "stacked").
                let prev_stack = prev_local[c].map(|p| expanded[c][p].stack_bit).unwrap_or(false);
                stacked.push(if tick.stack_bit || prev_stack { 1. } else { 0. });
                prev_local[c] = Some(local);
            }
        }
    }
    let t_global = clock_positions.len();
    AlignedArSong {
        t_global,
        z,
        probs,
        clock_positions,
        active,
        transition,
        stacked,
    }
}
