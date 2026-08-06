//! The AR's per-song training data: stack-expansion, musical-step segmentation, the
//! AE encode to `ẑ`, and the globally-aligned grid the trainer consumes.
//!
//! The pipeline is split into four pieces so the **disk cache** (see
//! [`super::z_cache`]) can skip the expensive one:
//!
//! ```text
//! ArGridPlan::new         expand + segment          CPU, cheap        (always)
//! encode_song_lane_z_hat  AE encoder → ẑ per lane   GPU, ~20-40 s/song (miss only)
//! align_z_hat             ẑ → the global grid       CPU, cheap        (always)
//! build_sidecars          active/transition/…       CPU, cheap        (always)
//! ```
//!
//! `align_z_hat` and `build_sidecars` walk the *same* freeze/alignment recurrence and
//! must stay in lockstep — see the note on [`align_z_hat`].

use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::{ChannelsNotes, SingleTickNotes};
use crate::auto_encoder::{Encoder, SoftVqVaeConfig};
use burn::prelude::*;
use burn_mamba::mamba3::single_ssd::cache;
use burn_mamba::prelude::*;

/// The per-tick host arrays that ride alongside the grid's `ẑ` (all over the shared
/// GLOBAL grid of `t_global` ticks, channel-major to match the model's `[b, t, 16·]`).
///
/// Deliberately NOT cached to disk: every field is a deterministic CPU function of the
/// song plus [`OuterConfig`], and the cache loader holds the parsed [`ChannelsNotes`]
/// anyway, so recomputing is cheaper than storing and cannot drift from the `ẑ` it
/// accompanies (the extent is fixed by `needed_global_ticks`).
pub(crate) struct GridSidecars {
    pub(crate) t_global: usize,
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
pub(crate) fn segment_steps(expanded: &[SingleTickNotes]) -> Vec<(usize, usize)> {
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

/// One song's stack-expanded lanes and their musical-step segmentation — the purely
/// host-side skeleton of the aligned grid, with no device and no AE involved.
///
/// Built by the cache loader worker (off the GPU thread) and again by the trainer on a
/// cache miss; cheap either way relative to the encode.
pub(crate) struct ArGridPlan {
    /// Per lane, the stack-expanded tick stream.
    pub(crate) expanded: Vec<Vec<SingleTickNotes>>,
    /// Per lane, `(start, len)` per musical step (see [`segment_steps`]).
    pub(crate) steps: Vec<Vec<(usize, usize)>>,
    pub(crate) n_steps: usize,
}

impl ArGridPlan {
    /// Expand + segment every lane. All 16 lanes must agree on the musical-step count
    /// (they are the same song's timeline).
    pub(crate) fn new(song: &ChannelsNotes, outer_io: &OuterConfig) -> Self {
        let expanded: Vec<Vec<SingleTickNotes>> = (0..16)
            .map(|c| {
                crate::auto_encoder::note_sequence::expand_lane(&song.channels[c].notes, outer_io)
            })
            .collect();
        let steps: Vec<Vec<(usize, usize)>> = expanded.iter().map(|e| segment_steps(e)).collect();
        let n_steps = steps[0].len();
        for c in 1..16 {
            assert_eq!(
                n_steps,
                steps[c].len(),
                "lanes disagree on musical-step count"
            );
        }
        Self {
            expanded,
            steps,
            n_steps,
        }
    }

    /// `D(s)` — the global grid's width at musical step `s`: the max serialized-change
    /// count over the 16 lanes (at least 1).
    pub(crate) fn d_of(&self, s: usize) -> usize {
        (0..16)
            .map(|c| self.steps[c][s].1)
            .max()
            .unwrap_or(1)
            .max(1)
    }

    /// How many whole musical steps fit in the requested global-tick budget, and the
    /// exact tick count they span.
    ///
    /// Steps are never split, so the returned tick count **overshoots** `budget` up to
    /// the step boundary (the long-standing behaviour). `usize::MAX` ⇒ the whole song.
    pub(crate) fn ticks_for(&self, budget: usize) -> (usize, usize) {
        let mut needed_steps = 0usize;
        let mut acc = 0usize;
        while needed_steps < self.n_steps && acc < budget {
            acc += self.d_of(needed_steps);
            needed_steps += 1;
        }
        (needed_steps, acc)
    }
}

/// Encode every lane's **whole** expanded stream through the AE encoder, returning the
/// per-lane host `ẑ` (`[len_c * latent_dim]` row-major, 16 lanes).
///
/// In-distribution: the same stacked stream training/recon use, with the AE clock frozen
/// across stacks via `stack_bit` and prev-tick conditioning teacher-forced across the
/// window boundary — the encoder is stateful, so this MUST run start-to-finish over the
/// lane; a suffix cannot be encoded on its own.
///
/// Stops at the encoder: the codebook is applied later, on the *aligned* grid, which is
/// equivalent (it is a pure per-row map) and lets the cache store the `latent_dim`-wide
/// `ẑ` instead of the `codebook_size`-wide `probs`.
pub(crate) fn encode_song_lane_z_hat(
    plan: &ArGridPlan,
    encoder: &Encoder,
    ae_config: &SoftVqVaeConfig,
    outer_io: &OuterConfig,
    device: &Device,
) -> Vec<Vec<f32>> {
    (0..16)
        .map(|c| encode_lane_z_hat(&plan.expanded[c], encoder, ae_config, outer_io, device))
        .collect()
}

/// Encode one lane's expanded tick stream through the AE encoder, returning host
/// `ẑ [len*latent]` row-major.
fn encode_lane_z_hat(
    ticks: &[SingleTickNotes],
    encoder: &Encoder,
    ae_config: &SoftVqVaeConfig,
    outer_io: &OuterConfig,
    device: &Device,
) -> Vec<f32> {
    let mut z_hat_host: Vec<f32> = Vec::new();
    if ticks.is_empty() {
        return z_hat_host;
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
    //
    // NOTE: `CHUNK` is part of the numerics. The chunking carries state, so the result is
    // mathematically identical at any size, but floating-point non-associativity means a
    // different `CHUNK` produces last-bit differences — which would make freshly-encoded
    // `ẑ` disagree with `ẑ` already cached on disk. Harmless for training, but do not
    // change it casually and then wonder why a metric wobbled.
    const CHUNK: usize = 256;
    for chunk in ticks.chunks(CHUNK) {
        let ts: Vec<Tensor<1>> = chunk
            .iter()
            .map(|t| t.to_tensor(device, outer_io))
            .collect();
        let ipatch: Tensor<3> = Tensor::stack::<2>(ts, 0).unsqueeze_dim::<3>(0); // [1, len, io]
        let clock_3: Option<Tensor<3>> = clock_enabled.then(|| {
            let positions = clock_cursor.positions_ticks(chunk);
            crate::auto_encoder::clock::clock_signals(periods, &positions, device)
        });
        let prev = encoder
            .prev_tick
            .then(|| crate::auto_encoder::shift_prev3(ipatch.clone(), prev_boundary.take()));
        prev_boundary = Some(ipatch.clone().narrow(1, chunk.len() - 1, 1).squeeze_dim(1));
        let (z_hat, enc_): (Tensor<3>, Mamba3Caches) = encoder.forward_with_caches(
            crate::auto_encoder::clock::cat_clock3(ipatch, &clock_3),
            prev,
            enc_caches,
        );
        enc_caches = enc_;
        z_hat_host.extend(z_hat.into_data().iter::<f32>());
    }
    z_hat_host
}

/// Lay the per-lane `ẑ` onto the shared global grid over the first `budget`-covering
/// musical steps, returning `(t_global, ẑ [t_global * 16 * latent_dim])`.
///
/// Musical step `s` spans `D(s) = max(1, maxᵢ cᵢ(s))` ticks: lane `i` lays down its
/// `cᵢ(s)` change-tick latents, then **freezes** (repeats its settled latent) for
/// `D(s) − cᵢ(s)` ticks — so a frozen lane is literally static.
///
/// Shares its freeze recurrence with [`build_sidecars`]; the two are walked separately
/// only so the expensive `ẑ` half can come from disk. **Any change to the `local` /
/// `prev_local` logic must be mirrored in both**, which `sidecars_match_align` pins.
pub(crate) fn align_z_hat(
    plan: &ArGridPlan,
    lane_z_hat: &[Vec<f32>],
    latent_dim: usize,
    budget: usize,
) -> (usize, Vec<f32>) {
    let (needed_steps, ticks) = plan.ticks_for(budget);
    let mut z_hat: Vec<f32> = Vec::with_capacity(ticks * 16 * latent_dim);
    for s in 0..needed_steps {
        let d = plan.d_of(s);
        for dd in 0..d {
            for c in 0..16 {
                let (start, len) = plan.steps[c][s];
                let local = if dd < len {
                    start + dd
                } else {
                    start + len - 1
                }; // freeze=settled
                z_hat.extend_from_slice(
                    &lane_z_hat[c][local * latent_dim..(local + 1) * latent_dim],
                );
            }
        }
    }
    (ticks, z_hat)
}

/// The per-tick sidecars over the same global-grid prefix [`align_z_hat`] produces.
/// See that function's note: the freeze recurrence here is the same one.
pub(crate) fn build_sidecars(plan: &ArGridPlan, budget: usize) -> GridSidecars {
    let (needed_steps, _ticks) = plan.ticks_for(budget);
    let mut clock_positions: Vec<usize> = Vec::new();
    let mut active: Vec<f32> = Vec::new();
    let mut transition: Vec<f32> = Vec::new();
    let mut stacked: Vec<f32> = Vec::new();
    // previous global tick's local index per channel (for the transition flag).
    let mut prev_local: [Option<usize>; 16] = [None; 16];
    for s in 0..needed_steps {
        let d = plan.d_of(s);
        for dd in 0..d {
            clock_positions.push(s);
            for c in 0..16 {
                let (start, len) = plan.steps[c][s];
                let local = if dd < len {
                    start + dd
                } else {
                    start + len - 1
                }; // freeze=settled
                let tick = &plan.expanded[c][local];
                active.push(if tick.has_any_note() { 1. } else { 0. });
                let trans = match prev_local[c] {
                    Some(p) => !tick.same_content(&plan.expanded[c][p]),
                    None => false, // first global tick: no transition (not a target tick)
                };
                transition.push(if trans { 1. } else { 0. });
                // Inside a multi-tick stack iff the own OR previous grid tick's stack
                // bit is set (a freeze tick repeats the settled bit-0 tick, so a frozen
                // span is never "stacked").
                let prev_stack = prev_local[c]
                    .map(|p| plan.expanded[c][p].stack_bit)
                    .unwrap_or(false);
                stacked.push(if tick.stack_bit || prev_stack { 1. } else { 0. });
                prev_local[c] = Some(local);
            }
        }
    }
    let t_global = clock_positions.len();
    GridSidecars {
        t_global,
        clock_positions,
        active,
        transition,
        stacked,
    }
}
