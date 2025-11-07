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
    /// - Single channel: `[single latent * `[`Self::latents_per_channel`]`]` (flat).
    /// - Single latent: `[`
    ///   `pi_logits * `[`Self::gaussians_per_latent`]`,`
    ///   `mu * `[`Self::gaussians_per_latent`]`,`
    ///   `logsigma * `[`Self::gaussians_per_latent`]`,`
    /// `]` (flat).
    pub fn early_output_lengths(&self) -> Vec<usize> {
        vec![ // all channels
              vec![ // single channel
                    vec![ // single latent
                          vec![self.gaussians_per_latent; 1], // pi_logits
                          vec![self.gaussians_per_latent; 1], // mu
                          vec![self.gaussians_per_latent; 1], // logsigma
                    ]
                    ;
                    self.latents_per_channel
              ];
              16
        ]
            .into_iter()
            .flat_map(|v| v.into_iter().flatten())
            .flatten()
            .collect()
    }
}
