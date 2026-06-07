use burn::{grad_clipping::GradientClippingConfig, optim::AdamWConfig};
use burn_mamba::prelude::*;
use midi_gen::auto_encoder::data::OuterConfig;
use midi_gen::auto_regressive::{AutoRegressiveConfig, data::InnerConfig, train::TrainingConfig};

pub fn adam_w() -> AdamWConfig {
    AdamWConfig::new()
        .with_cautious_weight_decay(true)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
}

/// With 16 layers, this results in a 7.7 MB model.
pub fn block_config() -> Mamba3Config {
    Mamba3Config::new(128) // d_model
        .with_state_rank(64)
        .with_expand(2)
        // d_inner = expand·d_model = 2·128 = 256
        // per_head_dim = 16
        // nheads = d_inner/per_head_dim = 256/16 = 16
        .with_per_head_dim(16)
        .with_ngroups(1)
        .with_mimo_rank(4)
        .with_rope_fraction(1.0)
        // .with_dt_limit((0., 5.))
        .with_has_proj_bias(true)
        .with_has_outproj_norm(true)
        .with_rotation(RotationKind::Quaternion4D)
}

pub mod train {
    use super::*;

    /// For testing.
    pub fn config_00(auto_encode_filename_path: &str) -> (String, TrainingConfig) {
        let (_auto_encode_name, auto_encode_config) =
            crate::config::auto_encoder::a::train::config_02();
        let outer = OuterConfig::new().with_latent_dim(16).with_patch_dim(4);
        (
            "midi_gen-A-00".into(),
            TrainingConfig::new(
                AutoRegressiveConfig::new(
                    InnerConfig::new()
                        .with_gaussians_per_latent(1)
                        .with_latents_per_channel(outer.latent_dim),
                    16, // layers
                    block_config(),
                ),
                auto_encode_config.model,
                auto_encode_filename_path.into(),
                auto_encode_config.note_sequence_config,
                auto_encode_config.outer_io,
                adam_w(),
            )
            .with_num_epochs(20_000)
            .with_max_consecutive_inner_patches(500)
            .with_chunk_size(8)
            .with_inner_patch_dim(64) // the sequence-len at the forward call
            .with_batch_size(8),
        )
    }
}
