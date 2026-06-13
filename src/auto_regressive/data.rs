use burn::config::Config;

/// Inner/Prediction Config.
#[derive(Config, Debug, PartialEq)]
pub struct InnerConfig {
    /// Gaussians for each VAE latent value.
    #[config(default = 1)]
    pub gaussians_per_latent: usize,

    /// How many VAE latent values are used per MIDI channel per inner timestep.
    ///
    /// Same as [`OuterConfig::latent_dim`].
    #[config(default = 1)]
    pub latents_per_channel: usize,
}
impl InnerConfig {
    /// Whether the per-latent gaussian mixture has selection weights.
    ///
    /// With a single gaussian per latent there is nothing to select between, so
    /// the `pi_logits` are unnecessary and are dropped entirely — from the output
    /// projection ([`Self::early_output_lengths`]) and from the loss / sampling
    /// math. Only `> 1` gaussians produce mixture weights.
    pub fn has_mixture_weights(&self) -> bool {
        self.gaussians_per_latent > 1
    }

    /// The input/output dimension, considering all MIDI channels.
    ///
    /// This does not contains the gaussian mixes, differently from [`Self::early_output_dim`].
    pub fn io_dim(&self) -> usize {
        self.io_lengths().into_iter().sum()
    }

    /// The input/output ordered lengths, considering all MIDI channels.
    ///
    /// This does not contains the gaussian mixes, differently from [`Self::early_output_lengths`].
    pub fn io_lengths(&self) -> Vec<usize> {
        vec![ // all channels
              vec![ // single channel
                    1 // single latent
                    ; self.latents_per_channel
              ]
              ; 16
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// The early output dimension, considering all MIDI channels.
    ///
    /// This contains the gaussian mixes, differently from [`Self::io_dim`].
    ///
    /// See [`Self::early_output_lengths`] for the ordering information.
    pub fn early_output_dim(&self) -> usize {
        self.early_output_lengths().iter().sum()
    }

    /// The early output ordered lengths, considering all MIDI channels.
    ///
    /// This contains the gaussian mixes, differently from [`Self::io_lengths`].
    ///
    /// Order:
    /// - All channels: `[single channel * 16]` (flat).
    /// - Single channel: `[single latent *`  [`Self::latents_per_channel`] ] (flat).
    /// - Single latent: `[`
    ///   `pi_logits *`  [`Self::gaussians_per_latent`] (only when [`Self::has_mixture_weights`]),
    ///   `mu *`  [`Self::gaussians_per_latent`] ,
    ///   `logsigma *`  [`Self::gaussians_per_latent`] ,
    /// `]` (flat). The `pi_logits` block is omitted for a single gaussian.
    pub fn early_output_lengths(&self) -> Vec<usize> {
        let g = self.gaussians_per_latent;
        // Per single latent: optional mixture-weight logits, then mu, then logsigma.
        let single_latent: Vec<usize> = if self.has_mixture_weights() {
            vec![g, g, g] // pi_logits, mu, logsigma
        } else {
            vec![g, g] // mu, logsigma (single gaussian → no selection logits)
        };
        (0..16)
            .flat_map(|_| (0..self.latents_per_channel).flat_map(|_| single_latent.clone()))
            .collect()
    }
}
