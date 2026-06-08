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

pub fn adam_w() -> AdamWConfig {
    AdamWConfig::new()
        .with_cautious_weight_decay(true)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
}

/// With 16 layers, this results in a ~7.7 MB model.
pub fn block_config() -> Mamba3Config {
    Mamba3Config::new(512) // d_model
        .with_state_rank(512)
        .with_expand(2)
        // d_inner = 256, per_head_dim = 64, nheads = 16
        .with_per_head_dim(64)
        .with_ngroups(1)
        .with_mimo_rank(4)
        .with_rope_fraction(1.0)
        .with_has_proj_bias(true)
        .with_has_outproj_norm(true)
        .with_rotation(RotationKind::Quaternion4D)
}

/// Data layout shared with the auto-encoder (must match its `outer()`).
pub fn outer() -> OuterConfig {
    OuterConfig::new().with_latent_dim(16).with_patch_dim(4)
}

/// The default auto-regressive model config.
pub fn model_config() -> AutoRegressiveConfig {
    let outer = outer();
    AutoRegressiveConfig::new(
        InnerConfig::new()
            .with_gaussians_per_latent(1)
            .with_latents_per_channel(outer.latent_dim),
        16, // layers
        block_config(),
    )
}

/// The default auto-regressive training config.
pub fn training_config() -> TrainingConfig {
    // Learning-rate schedule: linear warmup → cosine decay (see the AE config for
    // the rationale). `total_steps` is in optimizer steps (one per patch), a
    // tunable decay horizon rather than an exact run length.
    let lr = Lr::CosineAnnealing(
        CosineAnnealingLr::new(200_000)
            .with_max_lr(1e-4)
            .with_min_lr(1e-5)
            .with_warmup_steps(500),
    );

    TrainingConfig::new(NoteSequenceConfig::new(), outer(), adam_w())
        .with_num_epochs(20_000)
        .with_max_consecutive_inner_patches(500)
        .with_chunk_size(8)
        .with_inner_patch_dim(16) // the sequence-len at the forward call
        .with_batch_size(8)
        .with_lr(lr)
}
