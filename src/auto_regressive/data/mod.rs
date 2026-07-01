use burn::config::Config;

/// Inner/Prediction Config.
///
/// The AR is a **discrete code prior** over the AE's soft-VQ codebook ("Regime B"):
/// it consumes the previous tick's continuous latent `z` (one [`Self::latents_per_channel`]
/// vector per channel — the AE's compact representation) and predicts, per channel, a
/// categorical over the [`Self::codebook_size`] codebook entries. The training target is
/// the AE's own soft assignment `probs`; at generation the predicted distribution is
/// blended back through the codebook (`z = softmax(logits)·codebook`), which stays on the
/// convex hull of code directions (never off-manifold for the decoder).
#[derive(Config, Debug, PartialEq)]
pub struct InnerConfig {
    /// How many VAE latent values are used per MIDI channel per inner timestep — the
    /// AR **input** width per channel. Same as [`OuterConfig::latent_dim`].
    #[config(default = 1)]
    pub latents_per_channel: usize,

    /// Size of the AE codebook = the AR **output** vocabulary per channel: each channel
    /// predicts a categorical over these codes. Sourced from the trained AE at runtime
    /// (see `ar_launch`), like [`Self::latents_per_channel`].
    #[config(default = 1)]
    pub codebook_size: usize,
}
impl InnerConfig {
    /// The **input** dimension, across all 16 MIDI channels (`16 * latents_per_channel`).
    pub fn io_dim(&self) -> usize {
        self.io_lengths().into_iter().sum()
    }

    /// The input ordered lengths: one `latents_per_channel`-wide block per channel.
    pub fn io_lengths(&self) -> Vec<usize> {
        vec![self.latents_per_channel; 16]
    }

    /// The **early output** dimension, across all channels (`16 * codebook_size`): one
    /// categorical (logits over the codebook) per channel.
    pub fn early_output_dim(&self) -> usize {
        self.early_output_lengths().iter().sum()
    }

    /// The early output ordered lengths: one `codebook_size`-wide categorical per
    /// channel (channel-major), i.e. `[codebook_size; 16]`.
    pub fn early_output_lengths(&self) -> Vec<usize> {
        vec![self.codebook_size; 16]
    }
}

#[cfg(test)]
mod tests;
