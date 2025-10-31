use crate::rmg2k::model::PreOutputConfig;

pub struct TrainingConfig {
    pub name: String,
    pub epochs: usize,
    pub layers: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub chunk_size: usize,
    pub block_config: burn_mamba::mamba2_block::Mamba2BlockConfig,
    pub pre_output_config: PreOutputConfig,
}

pub struct GenerationConfig {
    pub name: String,
    /// How many items to generate.
    pub items: usize,
    pub layers: usize,
    pub block_config: burn_mamba::mamba2_block::Mamba2BlockConfig,
    pub pre_output_config: PreOutputConfig,
}
