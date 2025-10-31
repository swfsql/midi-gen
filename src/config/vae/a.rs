#![allow(dead_code)]
use super::TrainingConfig;
use crate::config::config::GenerationConfig;

pub mod train {
    use super::*;

    /// For testing.
    pub fn config_00() -> TrainingConfig {
        TrainingConfig {
            name: "rmg2k-vae-A-00".into(),
            epochs: 9,
            // batch_size: 1,
            seq_len: 4,
            latent_dim: 4,
            embedding_dim: 8,
        }
    }

    /// For testing.
    pub fn config_01() -> TrainingConfig {
        TrainingConfig {
            name: "rmg2k-vae-A-01".into(),
            epochs: 415 * 40,
            // batch_size: 1,
            seq_len: 32,
            latent_dim: 8,
            embedding_dim: 16,
        }
    }
}
