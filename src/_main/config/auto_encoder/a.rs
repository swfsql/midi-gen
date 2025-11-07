use crate::rmg2k;
use burn::{grad_clipping::GradientClippingConfig, optim::AdamWConfig};
use rmg2k::auto_encoder::{
    data::OuterConfig, note_sequence::NoteSequenceConfig, train::TrainingConfig, SoftVqVaeConfig,
};

pub fn adam_w() -> AdamWConfig {
    AdamWConfig::new()
        .with_cautious_weight_decay(true)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
}

pub mod train {
    use super::*;

    /// For testing.
    pub fn config_00() -> (String, TrainingConfig) {
        let outer = OuterConfig::new().with_latent_dim(2).with_patch_dim(2);
        (
            "rmg2k-vae-A-00".into(),
            TrainingConfig::new(
                SoftVqVaeConfig::new(outer.patch_dim, outer.io_dim(), 2, outer.latent_dim, 2),
                NoteSequenceConfig::new(), // 100ms/tick
                outer.clone(),
                adam_w(),
            )
                .with_num_epochs(20_000)
                .with_max_consecutive_patches(500)
        )
    }

    pub fn config_01() -> (String, TrainingConfig) {
        let outer = OuterConfig::new().with_latent_dim(8).with_patch_dim(32);
        (
            "rmg2k-vae-A-01".into(),
            TrainingConfig::new(
                SoftVqVaeConfig::new(outer.patch_dim, outer.io_dim(), 8, outer.latent_dim, 256),
                NoteSequenceConfig::new(), // 100ms/tick
                outer.clone(),
                adam_w(),
            )
                .with_num_epochs(20_000)
                .with_max_consecutive_patches(500)
        )
    }
}
