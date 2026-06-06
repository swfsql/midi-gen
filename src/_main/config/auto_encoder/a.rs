use burn::{grad_clipping::GradientClippingConfig, optim::AdamWConfig};
use midi_gen::auto_encoder::{
    self, data::OuterConfig, note_sequence::NoteSequenceConfig, train::TrainingConfig,
    SoftVqVaeConfig,
};

pub fn adam_w() -> AdamWConfig {
    AdamWConfig::new()
        .with_cautious_weight_decay(true)
        .with_grad_clipping(Some(GradientClippingConfig::Value(0.1)))
}

pub mod train {
    use super::*;
    use burn_mamba::prelude::*;
    use midi_gen::auto_encoder::{CodebookConfig, DecoderConfig, EncoderConfig};

    /// For testing.
    pub fn config_00() -> (String, TrainingConfig) {
        let outer = OuterConfig::new().with_latent_dim(2).with_patch_dim(2);
        let mamba_block = Mamba3Config::new(192) // d_model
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
            .with_rotation(RotationKind::Quaternion4D);
        let ae_common = auto_encoder::CommonConfig::new(outer.io_dim(), outer.latent_dim);
        let encoder = EncoderConfig::new(ae_common.clone(), 2, mamba_block.clone());
        let codebook = CodebookConfig::new(ae_common.clone(), 10).with_is_unit_norm(false);
        let decoder = DecoderConfig::new(ae_common.clone(), 2, mamba_block.clone());
        (
            "midi_gen-vae-A-00".into(),
            TrainingConfig::new(
                SoftVqVaeConfig::new(ae_common.clone(), encoder, codebook, decoder),
                NoteSequenceConfig::new(), // 100ms/tick
                outer.clone(),
                adam_w(),
            )
                .with_num_epochs(20_000)
                .with_max_consecutive_patches(500),
        )
    }

    pub fn config_01() -> (String, TrainingConfig) {
        let outer = OuterConfig::new().with_latent_dim(8).with_patch_dim(32);
        let mamba_block = Mamba3Config::new(192) // d_model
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
            .with_rotation(RotationKind::Quaternion4D);
        
        let ae_common = auto_encoder::CommonConfig::new(outer.io_dim(), outer.latent_dim);
        let encoder = EncoderConfig::new(ae_common.clone(), 6, mamba_block.clone());
        let codebook = CodebookConfig::new(ae_common.clone(), 2048).with_is_unit_norm(false);
        let decoder = DecoderConfig::new(ae_common.clone(), 12, mamba_block.clone());
        (
            "midi_gen-vae-A-01".into(),
            TrainingConfig::new(
                SoftVqVaeConfig::new(ae_common.clone(), encoder, codebook, decoder),
                NoteSequenceConfig::new(), // 100ms/tick
                outer.clone(),
                adam_w(),
            )
                .with_batch_size(4)
                .with_num_epochs(20_000)
                .with_max_consecutive_patches(500),
        )
    }

    pub fn config_02() -> (String, TrainingConfig) {
        let outer = OuterConfig::new()
            .with_instrument_bins(2)
            .with_latent_dim(512).with_patch_dim(1);
        let mamba_block =  Mamba3Config::new(512) // d_model
            .with_state_rank(512)
            .with_expand(2)
            // d_inner = expand·d_model = 2·512 = 1024
            // per_head_dim = 64
            // nheads = d_inner/per_head_dim = 1024/64 = 16
            .with_per_head_dim(64)
            .with_ngroups(1)
            .with_mimo_rank(1)
            .with_rope_fraction(1.0)
            // .with_dt_limit((0., 5.))
            .with_has_proj_bias(true)
            .with_has_outproj_norm(true)
            .with_rotation(RotationKind::Quaternion4D);
        
        let ae_common = auto_encoder::CommonConfig::new(outer.io_dim(), outer.latent_dim);
        let encoder = EncoderConfig::new(ae_common.clone(), 8, mamba_block.clone());
        let codebook = CodebookConfig::new(ae_common.clone(), 2048).with_is_unit_norm(false);
        let decoder = DecoderConfig::new(ae_common.clone(), 16, mamba_block.clone());
        (
            "midi_gen-vae-A-02".into(),
            TrainingConfig::new(
                SoftVqVaeConfig::new(ae_common.clone(), encoder, codebook, decoder),
                NoteSequenceConfig::new(), // 100ms/tick
                outer.clone(),
                adam_w(),
            )
                .with_batch_size(1)
                .with_num_epochs(20_000)
                .with_max_consecutive_patches(500),
        )
    }
}
