use crate::rmg2k;
use burn::{grad_clipping::GradientClippingConfig, optim::AdamWConfig};
use burn_mamba::mamba2_block::Mamba2BlockConfig;
use rmg2k::auto_encoder::data::OuterConfig;
use rmg2k::auto_regressive::{
    AutoRegressiveConfig, data::InnerConfig, generation::GenerationConfig, train::TrainingConfig,
};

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

pub mod generation {
    use super::*;

    /// For testing.
    pub fn config_00(
        vae_filename_path: &str,
        auto_regressive_filename_path: &str,
    ) -> (String, GenerationConfig) {
        // let (_vae_name, vae) = crate::config::auto_encoder::a::train::config_00();
        // let (_auto_regressive_name, aeuto_regressive) = crate::config::auto_encoder::a::train::config_00();
        let (_auto_regressive_name, auto_regressive) =
            crate::config::auto_regressive::a::train::config_00(vae_filename_path);
        (
            "rmg2k-gen-A-00".into(),
            GenerationConfig::new(
                auto_regressive.model,
                auto_regressive.auto_encoder_model,
                vae_filename_path.into(),
                auto_regressive_filename_path.into(),
                auto_regressive.note_sequence_config,
                auto_regressive.outer_io,
            )
            .with_batch_size(1)
            .with_max_steps(1024)
            .with_items(10)
            .with_seed(0),
        )
    }
}
