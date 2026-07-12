//! Default auto-encoder (VQ-VAE) configs. Split into a model config (persisted
//! as `model_config.json`) and a training config (`training_config.json`), so
//! they map onto the burn-mamba-style CLI load-or-init flow.

use burn::{grad_clipping::GradientClippingConfig, optim::AdamWConfig};
use burn_mamba::prelude::*;
use burn_mamba::utils::{CosineAnnealingLr, Lr};
use midi_gen::auto_encoder::{
    self, CodebookConfig, DecoderConfig, EncoderConfig, SoftVqVaeConfig, data::{OuterConfig, FingerLayout},
    note_sequence::NoteSequenceConfig, train::TrainingConfig,
};
use midi_gen::train_harness::RunConfig;

pub fn adam_w() -> AdamWConfig {
    AdamWConfig::new()
        .with_cautious_weight_decay(true)
        // Norm-based clipping (was `Value(0.1)`): the element-wise value clip saturates
        // every large-gradient component to ±0.1 — a sign-SGD-like update that discards
        // direction information exactly when the loss surface is steep (early training,
        // new heads), a suspected drag on learning speed. The global-norm clip rescales
        // the whole gradient instead, preserving direction; 1.0 is the conventional
        // setting. If a NaN/spike regression appears, back off toward `Value(0.1)`.
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
}

/// Data layout shared by the model and training configs (must match the AR side).
///
/// The model is now a **per-tick** codec (one latent `z` per quantized tick), so
/// `patch_dim` is just the **training window**: how many ticks are fed per forward
/// (one parallel SSM scan) and the truncated-BPTT length (caches detached between
/// patches). Larger = more temporal context + efficiency, more activation VRAM.
/// Notes use the default 8 polyphony fingers per head (see
/// [`OuterConfig::note_on_fingers`]).
pub fn outer() -> OuterConfig {
    OuterConfig::new()
        .with_latent_dim(32)
        .with_patch_dim(256 + 64 + 32)
        // Gate×key note head (Ladder-A · Step A). The gate (active-finger detection) keeps
        // the silence-suppression / graceful-degradation strength of the old active weight;
        // the key head (which-note) trains undiluted at weight 1.
        // pos-weight 4→12 for HAR-09: the decoupled gate cold-starts uncalibrated and lags
        // ~1k steps behind the old coupled softmax's detection (gate_recall < on*), an
        // early-quiet window the decoder learns recon against (over-silencing by ear). The
        // higher pos-weight front-loads the active-positive gradient so the gate calibrates
        // sooner, without diluting the key head. Watch `g{…}` closing on `on*`, `sil*` for
        // overshoot.
        .with_note_gate_pos_weight(8.)
        .with_note_key_loss_weight(1.)
        // Restrike head (replaces the old note-off head): up-weight the rare re-strike
        // positives so the model doesn't collapse to all-zero (which would merge
        // repeated notes / drum rolls). Watch the logged restrike recall.
        .with_restrike_pos_weight(6.0)
        .with_restrike_loss_weight(1.0)
        .with_finger_layout(FingerLayout::MovingHand)
        // Transition-weighted reconstruction: most ticks are holds (sustains/rests) the
        // SSM state carries trivially, so a uniform per-tick mean gives the rare events
        // (onsets / releases / restrikes / stack sub-changes / instrument changes) only a
        // few percent of the gradient. 4× re-concentrates it; folded into each head's
        // weighted mean, so the total loss scale is preserved. Multiplicative with the
        // pos-weights (an active transition gate slot weighs gate_pos·4) — if the gate
        // over-fires, lower this before touching `note_gate_pos_weight`.
        .with_transition_loss_weight(4.0)
        // Codebook regularizer (replaces the old neg-KL, which maximized per-tick
        // assignment entropy — per-tick-uniform diffuseness that kept `z` a weak
        // near-centroid blend and fought the sharpness the AR needs). MI split: sharp per
        // tick (`λ_sharp·mean H(p_t)`, watch codebook/tick_perplexity fall), diverse in
        // aggregate (`−λ_use·H(p̄)`, watch codebook/perplexity stay high). Keep
        // usage ≥ sharpness; raise sharpness gradually (it is the tau-squeeze successor)
        // gated on recon accuracy holding.
        .with_codebook_sharpness_weight(0.02)
        .with_codebook_usage_weight(0.04)
}

/// The default VQ-VAE model config (FiLM decoder conditioning).
pub fn model_config() -> SoftVqVaeConfig {
    let outer = outer();
    let mamba_block = Mamba3Config::new(384) // d_model
        .with_state_rank(224)
        .with_expand(1)
        // d_inner = 384, per_head_dim = 32, nheads = 12
        .with_per_head_dim(32)
        .with_ngroups(1)
        .with_mimo_rank(4)
        .with_rope_fraction(1.0)
        .with_has_proj_bias(true)
        .with_has_outproj_norm(true)
        .with_rotation(RotationKind::Complex2D)
        .with_dt_limit((0., 10.));

    let common = auto_encoder::CommonConfig::new(outer.io_dim(), outer.latent_dim)
        // Layout the decoder's silence gate maps onto (must match `outer`).
        .with_note_on_fingers(outer.note_on_fingers)
        .with_instrument_bins(outer.instrument_bins)
        .with_stack_bins(outer.stack_width())
        .with_clock(
            midi_gen::auto_encoder::clock::ClockConfig::new().with_enabled(true),
        )
        // Factorized key heads ("C"): one shared key alphabet across all 8 fingers on
        // both the encoder input embed and the decoder key readout, so pitch structure
        // is learned once from all fingers' data instead of 8× independently — the
        // dense projections leave (finger, key) cells at the MovingHand band edges
        // starved, which is exactly the frontier's cold-onset cost. io contract, loss
        // and sampling untouched. `None` restores the dense projections (the HAR-18
        // baseline). NOT record-compatible with dense checkpoints — fresh runs only.
        .with_key_factor_dim(Some(64))
        ;
    let common = common;
    let encoder = EncoderConfig::new(common.clone(), 6, mamba_block.clone())
        .with_multi_gate_residual(false)
        .with_normalize_latent(false)
        .with_bypass(false);
    let codebook = CodebookConfig::new(common.clone(), 512)
        // Keep this TRUE. Unit-norm (cosine) soft-VQ puts both `ẑ` and the codes on the
        // unit sphere, so the assignment depends only on DIRECTION (angle), not magnitude.
        // Conclusions:
        // - true:  discriminative from init (random directions are already spread) → trains
        //          fast; ppl is governed by `tau` alone → smooth, and you anneal it down to
        //          the AR-friendly range. Magnitude is the nuisance axis; the decoder's
        //          in-proj re-expands it, so nothing useful is lost.
        // - false: distances scale with uncontrolled magnitudes → slow plateau out of a
        //          near-uniform start, and ppl is noisy (effective temperature floats). Its
        //          lower-looking ppl is magnitude-driven (partial collapse / dead codes), an
        //          unstable target for the AR — not a win. With the bottleneck on it fully
        //          re-collapses to an input-independent `z`.
        .with_is_unit_norm(true)
        .with_bypass(false);
    // Per-tick causal SSM decoder (no FiLM/positional queries). Residuals default
    // to Standard (matching the known-good mnist-ae); `.with_multi_gate_residual(true)`
    // re-enables the gated variant as an ablation. `z_skip` adds a direct
    // `z → output` path (bypassing the temporal state) so the decoder is forced to
    // make `z_t` informative rather than latching per-lane-constant attributes
    // (e.g. the instrument) into the carried SSM state.
    let decoder = DecoderConfig::new(common.clone(), 8, mamba_block.clone())
        .with_multi_gate_residual(false)
        // Clock-free direct z→out skip (content path): reads bare `z`, the clock is
        // stripped so the skip is position-agnostic (mirrors step_infinite's zeroed
        // clock). See `DecoderConfig::z_skip`.
        .with_z_skip(true)
        // Independent per-finger silence gate on the temporal path (clock-free,
        // init-open): lets `z` veto temporal hallucination during rests while the
        // additive skip keeps forcing `z` to carry per-key content. Instrument tail
        // ungated. See `DecoderConfig::silence_gate`.
        .with_silence_gate(true)
        .with_bypass(false);
    SoftVqVaeConfig::new(common, encoder, codebook, decoder)
}

const N_SONGS: usize = 415;

/// The default auto-encoder training config.
pub fn training_config() -> TrainingConfig {
    let warmup = N_SONGS;

    // Learning-rate schedule: linear warmup → cosine decay.
    //
    // The warmup eases the now-active decoder in gently (once the unit-norm
    // codebook makes `z` informative, the decoder trains for real and its
    // activations can spike — see the quaternion-generator NaN). `total_steps` is
    // measured in *optimizer steps* (one per patch, the global counter), not
    // epochs; midi-gen's steps/epoch grow as patches unlock, so this is a tunable
    // horizon after which the LR rides at `min_lr` rather than an exact run length.
    // max_lr 1e-4 → 2e-4: conservative for d_model 384; paired with the norm-based
    // gradient clip (see `adam_w`), which keeps spike protection while preserving
    // gradient direction. If instability appears, drop back to 1e-4 first.
    let lr = Lr::CosineAnnealing(
        CosineAnnealingLr::new(200_000)
            .with_max_lr(2e-4)
            .with_min_lr(1e-5)
            .with_warmup_steps(warmup),
    );

    TrainingConfig::new(NoteSequenceConfig::new(), outer(), adam_w())
        // Shared run-lifecycle knobs (see `RunConfig`). `checkpoint_secs` is pinned
        // explicitly (600) — it came from the per-stage struct default before the merge,
        // and the shared `RunConfig` default now matches the AE value. RAM-leak
        // mitigation: `max_runtime_secs` finalizes gracefully every 2h (right after a
        // checkpoint) so an outer `while` loop relaunches a fresh process; all state
        // resumes from the latest checkpoint + persisted lane scores. checkpoint_secs < this.
        .with_run(
            RunConfig::new()
                .with_batch_size(1)
                // with batch==1, each song's instrument consumes one epoch
                .with_num_epochs(N_SONGS * 10 * 8) // 33200
                .with_lr(lr)
                .with_randomize_seed(true)
                .with_checkpoint_secs(600)
                .with_max_runtime_secs(Some(7200))
                .with_sample_song_path(Some(
                    "/shared/data/runescape/runescape-harmony.mid".into(),
                )),
        )
        // TODO: None has wrong behavior, it should default to the max.
        .with_wide_phase_max_batch(Some(64))
        .with_instrument_change_phase(false)
        .with_wide_phase_grad_accum(false)
        .with_checkpoint_phase_acc_target(0.995)
        .with_max_consecutive_patches(20)
        .with_tau_anneal(false)
        // .with_tau_inv_start(2.0) // soft start
        // .with_tau_inv_end(30.0)
        .with_tau_anneal_steps(N_SONGS * 10 * 2) // geometric ramp over global steps, then held
        .with_set_phase_warmup_steps(warmup)
        .with_change_phase_warmup_steps(warmup) // unused
        .with_wide_silence_phase_warmup_steps(warmup)
        // Forward-only lane sweep: scores the corpus (or a subset) on the `valid` backend
        // and logs the unbiased `lane_sweep_*` ceiling. Forward-only ⇒ low VRAM ⇒ a bigger
        // batch than the (=1) training batch is fine; raise if slow / lower if it OOMs.
        .with_lane_sweep_batch_size(6)
        // Sweep at training start (seeds the catalog + every lane score from step 0). The
        // full-corpus pass is slow; set `lane_sweep_limit` below to shorten it, or flip this
        // off and let the uniform loader / hunter rebuild the catalog incrementally.
        .with_lane_sweep_initial(true)
        // Also sweep at every checkpoint (keeps the ceiling fresh in a long process). Off by
        // default — only worth it paired with a `lane_sweep_limit` so each pass is cheap.
        .with_lane_sweep_at_checkpoint(true)
        // Cap songs visited per sweep (the seed-shuffled prefix). `None` = whole corpus.
        .with_lane_sweep_limit(Some(1))
        // Seed for the sweep's song-order shuffle, reset every sweep — so a limited sweep
        // always hits the same subset in the same order across restarts.
        .with_lane_sweep_seed(0)
        // Lane sampler (the AE's sole loader): hunts the high-loss tail. Tunables:
        // `hunt_score_beta` (greediness; **0 = uniform** random access over lanes — the
        // neutral baseline), `hunt_explore_eps` (discovery), `hunt_song_cache`.
        .with_hunt_explore_eps(0.15)
        .with_hunt_score_beta(2.0)
        .with_hunt_song_cache(32)
        // Anti-starvation floor (`weight = (score + floor)^beta`): keeps fully-learned
        // (score≈0) lanes from decaying to weight≈0 so they're still occasionally
        // re-checked. At step ~24k nearly all lanes score <10, so a floor of 1.0 is a
        // meaningful but non-dominant baseline.
        .with_hunt_starvation_floor(1.0)
        // Per-lane staleness bonus, in score per FULL LANE-CORPUS EPOCH unvisited (the
        // hunter divides by the live catalog size and ages lanes on the lanes-trained
        // clock, so this is corpus-size-independent — no more hardcoded "~15k steps ≈ one
        // pass" guess). 0.25 ⇒ a buried lane climbs +0.75 over three corpus passes, enough
        // to lift a learned lane back toward the ~1.0 floor neighbourhood. Tune against
        // how fast you want buried lanes revived; 0 disables.
        .with_hunt_recency_rate(0.25)
        .with_frontier_joint_acc_target(0.7)
        // Unknown-iteration bonus: `score += weight × (max_iters − reached)`, funding the
        // locked tail of lanes stalled at the 85% accuracy frontier (a curriculum push to
        // each lane's first unlearned patch; self-extinguishing as it unlocks, 0 on the
        // sweep). Fixed 1.0/iter (not p50-scaled): at step ~24k ~all lanes score <10, so a
        // max +~19 lifts stuck lanes meaningfully without a dynamic-threshold feedback loop.
        .with_hunt_unknown_iter_weight(1.0)
        // .with_instrument_pretrain_max_iters(1)
        // .with_wide_silence_phase_max_iters(1)
        // .with_wide_silence_phase(false)
        .with_instrument_change_phase(false)
}
