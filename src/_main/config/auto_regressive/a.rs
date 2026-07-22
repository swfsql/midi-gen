//! Default auto-regressive configs. Split into a model config
//! (`model_config.json`) and a training config (`training_config.json`). The
//! data layout (note-sequence + outer io) must match the auto-encoder it is
//! trained against (loaded from `--ae-artifacts-path`).

use burn::{grad_clipping::GradientClippingConfig, optim::AdamWConfig};
use burn_mamba::prelude::*;
use burn_mamba::utils::{CosineAnnealingLr, Lr};
use midi_gen::auto_encoder::data::OuterConfig;
use midi_gen::auto_encoder::note_sequence::NoteSequenceConfig;
use midi_gen::auto_regressive::{AutoRegressiveConfig, data::InnerConfig, train::TrainingConfig};
use midi_gen::train_harness::RunConfig;
use crate::_main::config::auto_encoder::a::N_SONGS;

pub fn adam_w() -> AdamWConfig {
    AdamWConfig::new()
        .with_cautious_weight_decay(true)
        .with_weight_decay(0.1)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
}

/// With 16 layers, this results in a ~7.7 MB model.
pub fn block_config() -> Mamba3Config {
    Mamba3Config::new(384) // d_model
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
        .with_dt_limit((0., 10.))
}

/// Placeholder data layout. **The real layout is the AE's `OuterConfig`**, adopted
/// at runtime in `ar_launch` from the AE's `training_config.json` (its encoder was
/// trained under it). Only the AR-free knob `patch_dim` is overridden there. The
/// values here just make the standalone config valid before that load; `latent_dim`
/// is re-derived into `InnerConfig::latents_per_channel` from the AE at runtime.
pub fn outer() -> OuterConfig {
    OuterConfig::new().with_latent_dim(64).with_patch_dim(1)
}

/// The default auto-regressive model config.
pub fn model_config() -> AutoRegressiveConfig {
    let outer = outer();
    AutoRegressiveConfig::new(
        // `latents_per_channel` (input) and `codebook_size` (output vocab) are both
        // re-sourced from the trained AE at runtime in `ar_launch`; these are placeholders.
        InnerConfig::new().with_latents_per_channel(outer.latent_dim),
        12, // layers
        block_config(),
    )
    // Lane-shared code alphabet (the AR analogue of the AE's `key_factor_dim`): the
    // readout scores 16 per-channel queries against ONE shared alphabet, tied to the
    // AE codebook itself (frozen weight, trainable per-code bias). `code_factor_dim`
    // is re-sourced from the AE latent width at runtime in `ar_launch`; the value here
    // only keeps the standalone config valid (tie requires d_c == latents_per_channel).
    .with_code_factor_dim(Some(outer.latent_dim))
    .with_tie_code_unembed(true)
    // Two-gate output rim (the AE decoder's rim-copy analogue): the copy path re-emits
    // the input tick's own code assignment (`β·ẑ_in·E'`, β sourced from the AE tau), so
    // freezes/holds are structurally free and the temporal path owes only the
    // transition deltas — it no longer has to learn to output zero on freezes.
    .with_prev_copy(true)
    // Input-rim analogue: one shared bias-free embed reads every channel slot's `z`
    // (all slots are convex combos of the SAME codebook). When `Some`, the width is
    // re-sourced to the AE's actual latent width at runtime in `ar_launch` (pure
    // sharing, no bottleneck); the value here only keeps the standalone config valid.
    .with_latent_factor_dim(Some(32))
    // The AR has its own independent positional-clock knob: fed to the
    // AR input, separate from the AE clock. `{AE on, AR off}` / `{AE off, AR on}` are both
    // valid; the AR always passes the tick index to the AE regardless.
    .with_clock(midi_gen::auto_encoder::clock::ClockConfig::new().with_enabled(true))
}

/// The default auto-regressive training config.
pub fn training_config() -> TrainingConfig {
    let warmup = 50;
    // Learning-rate schedule: linear warmup → cosine decay (see the AE config for
    // the rationale). `total_steps` is in optimizer steps (one per patch), a
    // tunable decay horizon rather than an exact run length.
    let lr = Lr::CosineAnnealing(
        CosineAnnealingLr::new(400_000)
            .with_max_lr(2e-4)
            .with_min_lr(4e-5)
            .with_warmup_steps(warmup),
    );

    TrainingConfig::new(NoteSequenceConfig::new(), outer(), adam_w())
        // Shared run-lifecycle knobs (see `RunConfig`). `checkpoint_secs` is pinned
        // explicitly to 300 (the AR's historical value) — the shared `RunConfig` default
        // is the AE's 600, so it MUST be set here to preserve behavior through the merge.
        // RAM-leak mitigation: `max_runtime_secs` finalizes gracefully every 2h (right
        // after a checkpoint) so an outer `while` loop relaunches a fresh process; state
        // resumes from the latest checkpoint. checkpoint_secs < this. Mirrors the AE config.
        .with_run(
            RunConfig::new()
                .with_num_epochs(N_SONGS * 10 * 8 * 3) // 99600
                .with_batch_size(1)
                .with_lr(lr)
                .with_randomize_seed(true)
                .with_checkpoint_secs(1800) // 30 min
                .with_max_runtime_secs(Some(7200)) // 2h
                .with_sample_song_path(Some(
                    "/shared/data/runescape/runescape-harmony.mid".into(),
                )),
        )
        .with_max_consecutive_inner_patches(60)
        .with_inner_patch_dim(128 + 64) // the sequence-len at the forward call
        .with_active_channel_loss_weight(10.)
        .with_transition_loss_weight(2.)
        .with_sample_seed_ticks(32) // initial ticks from original song
        .with_sample_max_steps(64) // how many ticks (after seed) to generate during sampling
}
