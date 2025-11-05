use crate::model::regression_output2::RegressionOutput2;
// use crate::statistics::{DRUM_PROGRAMS, NON_DRUM_PROGRAMS};
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn_mamba::mamba2::{Mamba2Layer, Mamba2LayerConfig};
use burn_mamba::mamba2_block::{Mamba2BlockCache, Mamba2BlockConfig};

pub const N_LAYER: usize = 12;
pub const D_MODEL: usize = 4;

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

#[derive(Config, Debug)]
pub struct AutoRegressiveConfig {
    /// IO configuration.
    pub io: InnerConfig,

    // #[config(default = "INPUT_PROJECTION")]
    // pub io_channels: usize,
    // pub early_output_config: IoConfig,
    /// Number of [`Mamba2Block`].
    pub n_layer: usize,

    /// Configuration for each [`Mamba2Block`].
    pub mamba_block: Mamba2BlockConfig,
}

#[derive(Module, Debug)]
pub struct AutoRegressive<B: Backend> {
    pub in_proj: Linear<B>,
    pub layers: Vec<Mamba2Layer<B>>,
    pub norm_f: burn::nn::RmsNorm<B>,
    pub early_out_proj: Linear<B>,
}

#[derive(Default)]
pub struct IoChannels<B: Backend> {
    /// Shape: `[16]`.
    pub channels: [IoChannel<B>; 16],
}

#[derive(Default)]
pub struct IoChannel<B: Backend> {
    /// Shape: `[latents_per_channel]`.
    pub latents: Vec<IoLatent<B>>,
}

pub struct IoLatent<B: Backend> {
    /// Shape: `[batch_size, sequence, 1]`.
    pub single_latent: Tensor<B, 3>,
}

impl<B: Backend> IoChannels<B> {
    /// # Shapes
    ///   - Input targets `[batch_size, sequence, io_dim]`
    pub fn from_targets(targets: Tensor<B, 3>, io_config: &InnerConfig) -> Self {
        let mut targets_vec = targets
            .split_with_sizes(io_config.io_lengths(), 2)
            .into_iter();
        let mut channels = IoChannels::default();
        for ch in 0..16 {
            let mut channel = IoChannel::default();
            for _latent in 0..io_config.latents_per_channel {
                let latent = targets_vec.next().unwrap();
                channel.latents.push(IoLatent {
                    single_latent: latent,
                });
            }
            channels.channels[ch] = channel;
        }
        assert!(targets_vec.next().is_none());
        channels
    }
}

#[derive(Default)]
pub struct EarlyOutputChannels<B: Backend> {
    /// Shape: `[16]`.
    pub channels: [EarlyOutputChannel<B>; 16],
}

#[derive(Default)]
pub struct EarlyOutputChannel<B: Backend> {
    /// Shape: `[latents_per_channel]`.
    pub latents: Vec<EarlyOutputLatent<B>>,
}

pub struct EarlyOutputLatent<B: Backend> {
    /// Shape: `[batch_size, sequence, gaussians_per_latent]`.
    pub pi_logits: Tensor<B, 3>,
    /// Shape: `[batch_size, sequence, gaussians_per_latent]`.
    pub mu: Tensor<B, 3>,
    /// Shape: `[batch_size, sequence, gaussians_per_latent]`.
    pub logsigma: Tensor<B, 3>,
}

impl<B: Backend> EarlyOutputChannels<B> {
    /// # Shapes
    ///   - Input early_output `[batch_size, sequence, early_output_dim]`
    pub fn from_early_output(early_output: Tensor<B, 3>, io_config: &InnerConfig) -> Self {
        let mut early_output_vec = early_output
            .split_with_sizes(io_config.early_output_lengths(), 2)
            .into_iter();
        let mut channels = EarlyOutputChannels::default();
        for ch in 0..16 {
            let mut channel = EarlyOutputChannel::default();
            for _latent in 0..io_config.latents_per_channel {
                // each has io_config.gaussians_per_latent elements
                let mut pi_logits = early_output_vec.next().unwrap();
                let mut mu = early_output_vec.next().unwrap();
                let mut logsigma = early_output_vec.next().unwrap();
                channel.latents.push(EarlyOutputLatent {
                    pi_logits,
                    mu,
                    logsigma,
                });
            }
            channels.channels[ch] = channel;
        }
        assert!(early_output_vec.next().is_none());
        channels
    }

    /// # Shapes
    ///   - Output loss `[1]`
    pub fn loss(self, targets: IoChannels<B>) -> Tensor<B, 1> {
        assert!(targets.channels[0].latents.len() > 0);
        let device = targets.channels[0].latents[0].single_latent.device();
        let early_outputs = self.channels.into_iter();
        let targets = targets.channels.into_iter();
        let mut loss = Tensor::zeros([1], &device);
        for (early_output_channel, target_channel) in early_outputs.zip(targets) {
            let early_output_latents = early_output_channel.latents.into_iter();
            let target_latents = target_channel.latents.into_iter();
            for (early_output_latents, target_latent) in early_output_latents.zip(target_latents) {
                let loss_mask = Tensor::ones_like(&target_latent.single_latent);
                loss = loss
                    + crate::loss::mdn::nll_loss_masked(
                        early_output_latents.pi_logits,
                        early_output_latents.mu,
                        early_output_latents.logsigma,
                        target_latent.single_latent,
                        loss_mask,
                    );
            }
        }
        loss
    }
}

impl AutoRegressiveConfig {
    /// Returns the initialized model.
    pub fn init<B: Backend>(&self, device: &B::Device) -> AutoRegressive<B> {
        let mut layers = Vec::with_capacity(self.n_layer);
        for _ in 0..self.n_layer {
            let block_config = self.mamba_block.clone();
            let layer = Mamba2LayerConfig::new(block_config).init(device);
            layers.push(layer);
        }
        let d_model = self.mamba_block.d_model;

        AutoRegressive {
            in_proj: LinearConfig::new(self.io.io_dim(), d_model)
                .with_bias(true)
                .init(device),
            layers,
            norm_f: burn::nn::RmsNormConfig::new(d_model).init(device),
            early_out_proj: LinearConfig::new(d_model, self.io.early_output_dim())
                .with_bias(true)
                .init(device),
        }
    }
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

impl<B: Backend> AutoRegressive<B> {
    /// `chunk_size` defaults to 256.
    ///
    /// # Shapes
    ///   - Input x `[batch_size, sequence, io_dim]`
    ///   - Output early_y `[batch_size, sequence, early_output_dim]`
    pub fn forward_with_caches(
        &self,
        x: Tensor<B, 3>,
        mut caches: Vec<Mamba2BlockCache<B>>,
        chunk_size: Option<usize>,
    ) -> (Tensor<B, 3>, Vec<Mamba2BlockCache<B>>) {
        let [batch_size, _sequence, _io_dim] = x.dims();
        let chunk_size = chunk_size.unwrap_or(256);

        let mut x = self.in_proj.forward(x);

        for (i, layer) in self.layers.iter().enumerate() {
            let (x_, cache_) = layer.forward_with_cache(x, caches[i].clone(), chunk_size);
            x = x_;
            caches[i] = cache_;
        }
        x = self.norm_f.forward(x);

        let early_output = self.early_out_proj.forward(x);
        (early_output, caches)
    }

    /// # Shapes
    ///   - Input x `[batch_size, io_dim]`
    ///   - Output early_y `[batch_size, early_output_dim]`
    pub fn step(
        &self,
        x: Tensor<B, 2>,
        mut caches: Vec<Mamba2BlockCache<B>>,
    ) -> (Tensor<B, 2>, Vec<Mamba2BlockCache<B>>) {
        let [batch_size, _d_model_1] = x.dims();
        let x = x.unsqueeze();

        let mut x = self.in_proj.forward(x);

        for (i, layer) in self.layers.iter().enumerate() {
            let (x_, cache) = layer.step(x, caches[i].clone());
            x = x_;
            caches[i] = cache;
        }
        x = self.norm_f.forward(x);

        let early_output = self.early_out_proj.forward(x);
        (early_output, caches)
    }
}

impl<B: Backend> AutoRegressive<B> {
    /// # Shapes
    ///   - inputs `[batch_size, sequence, io_dim]`
    ///   - loss_mask `[batch_size, sequence, io_dim]`
    pub fn forward_regression(
        &self,
        inputs: Tensor<B, 3>,
        caches: Vec<Mamba2BlockCache<B>>,
        io_config: InnerConfig,
        // pre_output_config: IoConfig,
        // loss_mask: Tensor<B, 3>,
        // stats: &StatsConfig,
        chunk_size: Option<usize>,
    ) -> (RegressionOutput2<B>, Vec<Mamba2BlockCache<B>>) {
        // let device = self.pre_out_proj.weight.device();
        let [batch, sequence, _io_dim] = inputs.dims();
        // let [_io_channels, _d_model] = self.in_proj.weight.dims();

        assert!(sequence > 0);
        let sequence_narrow = sequence - 1;
        let inputs_narrow = inputs.clone().narrow(1, 0, sequence_narrow);
        let targets_narrow = inputs.clone().narrow(1, 1, sequence_narrow);
        drop(inputs);

        let early_output_dim = io_config.early_output_dim();
        let (early_output, caches) = self.forward_with_caches(inputs_narrow, caches, chunk_size);
        assert_eq!(
            [batch, sequence_narrow, early_output_dim],
            early_output.dims()
        );

        // early-outputs
        let early_output_channels = crate::model::model::EarlyOutputChannels::from_early_output(
            early_output.clone(),
            &io_config,
        );
        let target_channels = IoChannels::from_targets(targets_narrow, &io_config);

        let loss = early_output_channels.loss(target_channels);

        (RegressionOutput2::new(loss), caches)
    }
}
