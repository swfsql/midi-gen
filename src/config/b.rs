#![allow(dead_code)]
use super::TrainingConfig;
use crate::config::config::GenerationConfig;
use burn_mamba::mamba2_block::Mamba2BlockConfig;
use mambascape::model::PreOutputConfig;

/// With 8 layers, this results in a TODO MB model.
pub fn block_config() -> Mamba2BlockConfig {
    Mamba2BlockConfig::new(320) // d_model
        .with_d_state(256)
        .with_d_conv(16)
        .with_expand(2)
        .with_headdim(16)
        .with_ngroups(1)
        .with_has_proj_bias(true)
}

pub fn pre_output_config() -> PreOutputConfig {
    PreOutputConfig::new()
        .with_channel_aftertouch(2)
        .with_pitch_bend(2)
        .with_cc1(2)
        .with_cc7(2)
        .with_cc10(2)
        .with_cc91(2)
        .with_cc93(2)
}

pub mod train {
    use super::*;

    /// For testing.
    pub fn config_00() -> TrainingConfig {
        TrainingConfig {
            name: "mambascape-B-00".into(),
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
    pub fn config_01() -> TrainingConfig {
        TrainingConfig {
            name: "mambascape-B-01".into(),
            epochs: 20000,
            layers: 16,
            batch_size: 8,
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
    pub fn config_02() -> TrainingConfig {
        TrainingConfig {
            name: "mambascape-B-02".into(),
            epochs: 20000,
            layers: 8,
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
    pub fn config_03() -> TrainingConfig {
        TrainingConfig {
            name: "mambascape-B-03".into(),
            epochs: 20000,
            layers: 8,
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
    pub fn config_04() -> TrainingConfig {
        TrainingConfig {
            name: "mambascape-B-04".into(),
            epochs: 20000,
            layers: 8,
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
    pub fn config_05() -> TrainingConfig {
        TrainingConfig {
            name: "mambascape-B-05".into(),
            epochs: 20000,
            layers: 8,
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
            name: "mambascape-B-01".into(),
            items: 10,
            layers: 16,
            block_config: block_config(),
            pre_output_config: pre_output_config(),
        }
    }
}
