#![allow(dead_code)]
use super::TrainingConfig;
use crate::config::config::GenerationConfig;
use burn_mamba::mamba2_block::Mamba2BlockConfig;
use mambascape::model::PreOutputConfig;

// note: note_acc stagnated at around 3% acc, given config_01@4k steps.
//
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

pub fn pre_output_config() -> PreOutputConfig {
    PreOutputConfig::new()
}

pub mod train {
    use super::*;

    /// For testing.
    pub fn config_00() -> TrainingConfig {
        TrainingConfig {
            name: "mambascape-A-00".into(),
            epochs: 9,
            layers: 1,
            batch_size: 1,
            seq_len: 9,
            chunk_size: 1,
            block_config: block_config(),
            pre_output_config: pre_output_config(),
        }
    }

    /// Config focusing on batch-size.
    ///
    /// This is likely appropriate for pre-training, focusing on the start of each song.
    /// Iteration: 3-6s.
    ///
    /// Model 7.7 MB | ~5.3 GB VRAM.
    pub fn config_01() -> TrainingConfig {
        TrainingConfig {
            name: "mambascape-A-01".into(),
            epochs: 20000,
            layers: 16,
            batch_size: 64,
            seq_len: 32,
            chunk_size: 16,
            block_config: block_config(),
            pre_output_config: pre_output_config(),
        }
    }

    /// Config focusing on batch-size.
    ///
    /// This is likely appropriate for pre-training, focusing on the start of each song.
    /// Iteration: 3-6s.
    ///
    /// Model 7.7 MB | ~5.1 GB VRAM.
    pub fn config_02() -> TrainingConfig {
        TrainingConfig {
            name: "mambascape-A-02".into(),
            epochs: 20000,
            layers: 16,
            batch_size: 36,
            seq_len: 64,
            chunk_size: 16,
            block_config: block_config(),
            pre_output_config: pre_output_config(),
        }
    }

    /// Config focusing on both batch-size and sequence length.
    ///
    /// This is likely appropriate for pre-training, focusing on the start of each song.
    /// Iteration: 3-6s.
    ///
    /// Model 7.7 MB | ~5.0 GB VRAM.
    pub fn config_03() -> TrainingConfig {
        TrainingConfig {
            name: "mambascape-A-03".into(),
            epochs: 20000,
            layers: 16,
            batch_size: 16,
            seq_len: 128,
            chunk_size: 32,
            block_config: block_config(),
            pre_output_config: pre_output_config(),
        }
    }

    /// Config focusing on both batch-size and sequence length.
    ///
    /// This is likely appropriate for pre-training, focusing on the start of each song.
    /// Iteration: 3-6s.
    ///
    /// Model 7.7 MB | ~4.2 GB VRAM.
    pub fn config_04() -> TrainingConfig {
        TrainingConfig {
            name: "mambascape-A-04".into(),
            epochs: 20000,
            layers: 16,
            batch_size: 6,
            seq_len: 256,
            chunk_size: 32,
            block_config: block_config(),
            pre_output_config: pre_output_config(),
        }
    }

    /// Config focusing on sequence length.
    ///
    /// This is likely appropriate for post-training, focusing on the longer ranges of each song.
    /// Iteration: 30-60s.
    ///
    /// Model 7.7 MB | <5 GB VRAM.
    pub fn config_05() -> TrainingConfig {
        TrainingConfig {
            name: "mambascape-A-05".into(),
            epochs: 20000,
            layers: 16,
            batch_size: 1,
            seq_len: 1280,
            chunk_size: 32,
            block_config: block_config(),
            pre_output_config: pre_output_config(),
        }
    }
}

pub mod generation {
    use super::*;

    pub fn config_01() -> GenerationConfig {
        GenerationConfig {
            name: "mambascape-A-01".into(),
            items: 10,
            layers: 16,
            block_config: block_config(),
            pre_output_config: pre_output_config(),
        }
    }
}
