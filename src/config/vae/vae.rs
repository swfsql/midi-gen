pub struct TrainingConfig {
    pub name: String,
    pub epochs: usize,
    /// Amount of palallel lanes = batch_size * 16.
    pub batch_size: usize,
    /// How many ticks in sequence length per batch.
    pub seq_len: usize,
    pub latent_dim: usize,
    pub embedding_dim: usize,
}
