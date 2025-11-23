use crate::rmg2k;
use burn::{grad_clipping::GradientClippingConfig, optim::AdamWConfig};
use burn_mamba::mamba2_block::Mamba2BlockConfig;
use rmg2k::auto_encoder::data::OuterConfig;
use rmg2k::auto_regressive::{AutoRegressiveConfig, data::InnerConfig, train::TrainingConfig};

pub fn adam_w() -> AdamWConfig {
    AdamWConfig::new()
        .with_cautious_weight_decay(true)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
}

/// With 16 layers, this results in a 7.7 MB model.
pub fn block_config() -> Mamba2BlockConfig {
    Mamba2BlockConfig::new(192) // d_model
        .with_d_state(32)
        .with_d_conv(4)
        .with_expand(2)
        .with_headdim(8)
        .with_ngroups(1)
        .with_has_proj_bias(true)
}

pub mod train {
    use super::*;

    /// For testing.
    pub fn config_00(auto_encode_filename_path: &str) -> (String, TrainingConfig) {
        let (_auto_encode_name, auto_encode_config) =
            crate::config::auto_encoder::a::train::config_00();
        let outer = OuterConfig::new().with_latent_dim(2).with_patch_dim(2);
        (
            "rmg2k-A-00".into(),
            TrainingConfig::new(
                AutoRegressiveConfig::new(
                    InnerConfig::new()
                        .with_gaussians_per_latent(1)
                        .with_latents_per_channel(outer.latent_dim),
                    2,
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
            .with_chunk_size(32)
            .with_inner_patch_dim(8),
        )
    }
}
