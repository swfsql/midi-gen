use burn::{grad_clipping::GradientClippingConfig, optim::AdamWConfig};
use burn_mamba::prelude::*;
use midi_gen::auto_encoder::data::OuterConfig;
use midi_gen::auto_regressive::{
    AutoRegressiveConfig, data::InnerConfig, generation::GenerationConfig, train::TrainingConfig,
};

/// With 16 layers, this results in a 7.7 MB model.
pub fn block_config() -> Mamba3Config {
    Mamba3Config::new(192) // d_model
        .with_state_rank(32)
        .with_expand(2)
        // d_inner = expand·d_model = 2·192 = 384
        // per_head_dim = 48
        // nheads = d_inner/per_head_dim = 384/48 = 8
        .with_per_head_dim(48)
        .with_ngroups(1)
        .with_mimo_rank(1)
        .with_rope_fraction(1.0)
        // .with_dt_limit((0., 5.))
        .with_has_proj_bias(true)
        .with_has_outproj_norm(true)
        .with_rotation(RotationKind::Quaternion4D)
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
            "midi_gen-gen-A-00".into(),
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
