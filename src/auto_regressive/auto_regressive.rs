use crate::auto_regressive::data::InnerConfig;
use crate::auto_regressive::regression_output2::RegressionOutput2;
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn_mamba::modules::LayersBuilder;
use burn_mamba::prelude::*;

#[derive(Config, Debug)]
pub struct AutoRegressiveConfig {
    /// IO configuration.
    pub inner_io: InnerConfig,

    // #[config(default = "INPUT_PROJECTION")]
    // pub io_channels: usize,
    // pub early_output_config: IoConfig,
    /// Number of [`Mamba2Block`].
    pub n_layer: usize,

    /// Configuration for each [`Mamba2Block`].
    pub mamba_block: Mamba3Config,
}

#[derive(Module, Debug)]
pub struct AutoRegressive {
    pub in_proj: Linear,
    pub layers: Layers<Mamba3>,
    pub norm_f: burn::nn::RmsNorm,
    pub early_out_proj: Linear,
}

#[derive(Default)]
pub struct IoChannels {
    /// Shape: `[16]`.
    pub channels: [IoChannel; 16],
}

#[derive(Default)]
pub struct IoChannel {
    /// Shape: [ [`InnerConfig::latents_per_channel`] ].
    pub latents: Vec<IoLatent>,
}

pub struct IoLatent {
    /// Shape: `[batch_size, sequence, 1]`.
    pub single_latent: Tensor<3>,
}

impl IoChannels {
    /// # Shapes
    ///   - Input targets `[batch_size, sequence,`  [`InnerConfig::io_dim`] ]
    pub fn from_targets(targets: Tensor<3>, io_config: &InnerConfig) -> Self {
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
pub struct EarlyOutputChannels {
    /// Shape: `[16]`.
    pub channels: [EarlyOutputChannel; 16],
}

#[derive(Default)]
pub struct EarlyOutputChannel {
    /// Shape: [ [`InnerConfig::latents_per_channel`] ].
    pub latents: Vec<EarlyOutputLatent>,
}

pub struct EarlyOutputLatent {
    /// Shape: `[batch_size, sequence,`  [`InnerConfig::gaussians_per_latent`] ].
    pub pi_logits: Tensor<3>,
    /// Shape: `[batch_size, sequence,`  [`InnerConfig::gaussians_per_latent`] ].
    pub mu: Tensor<3>,
    /// Shape: `[batch_size, sequence,`  [`InnerConfig::gaussians_per_latent`] ].
    pub logsigma: Tensor<3>,
}

impl EarlyOutputChannels {
    /// # Shapes
    ///   - Input early_output `[batch_size, sequence,`  [`InnerConfig::early_output_dim`] ]
    pub fn from_early_output(early_output: Tensor<3>, io_config: &InnerConfig) -> Self {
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

    /// The loss is normalized by the amount of latents and channels.
    ///
    /// # Shapes
    ///   - Output loss `[1]`
    pub fn loss(self, targets: IoChannels) -> Tensor<1> {
        let channels_len = self.channels.len();
        let latents_len = targets.channels[0].latents.len();
        assert!(latents_len > 0);
        let device = targets.channels[0].latents[0].single_latent.device();
        let early_outputs = self.channels.into_iter();
        let targets = targets.channels.into_iter();
        let mut loss = Tensor::zeros([1], &device);
        for (early_output_channel, target_channel) in early_outputs.zip(targets) {
            let early_output_latents = early_output_channel.latents.into_iter();
            let target_latents = target_channel.latents.into_iter();
            for (early_output_latents, target_latent) in early_output_latents.zip(target_latents) {
                loss = loss
                    + crate::loss::mdn::nll_loss(
                        early_output_latents.pi_logits,
                        early_output_latents.mu,
                        early_output_latents.logsigma,
                        target_latent.single_latent,
                    );
            }
        }
        loss / (channels_len * latents_len) as f32
    }
}

impl AutoRegressiveConfig {
    /// Returns the initialized model.
    pub fn init(&self, device: &Device) -> AutoRegressive {
        let layers =
            LayersBuilder::<Mamba3Config>::new(self.n_layer, self.mamba_block.clone()).init(device);
        let d_model = self.mamba_block.d_model;

        AutoRegressive {
            in_proj: LinearConfig::new(self.inner_io.io_dim(), d_model)
                .with_bias(true)
                .init(device),
            layers,
            norm_f: burn::nn::RmsNormConfig::new(d_model).init(device),
            early_out_proj: LinearConfig::new(d_model, self.inner_io.early_output_dim())
                .with_bias(true)
                .init(device),
        }
    }
}

impl AutoRegressive {
    /// `chunk_size` defaults to 256.
    ///
    /// # Shapes
    ///   - Input x `[batch_size, sequence,`  [`InnerConfig::io_dim`] ]
    ///   - Output.0 early_y `[batch_size, sequence,`  [`InnerConfig::early_output_dim`] ]
    pub fn forward_with_caches(
        &self,
        x: Tensor<3>,
        mut caches: Mamba3Caches,
        chunk_size: Option<usize>,
    ) -> (Tensor<3>, Mamba3Caches) {
        let [batch_size, _sequence, _io_dim] = x.dims();
        let chunk_size = chunk_size.unwrap_or(256);

        let mut x = self.in_proj.forward(x);

        let (x, caches) =
            self.layers
                .forward(x, Some(caches), Mamba3SsdPath::SerialRecalculated(None));
        let x = self.norm_f.forward(x);

        let early_output = self.early_out_proj.forward(x);
        (early_output, caches)
    }

    /// # Shapes
    ///   - Output.0 early_y `[batch_size,`  [`InnerConfig::early_output_dim`] ]
    pub fn step(&self, x: Tensor<2>, mut caches: Mamba3Caches, index: &mut usize, indexes: &mut Vec<usize>) -> (Tensor<2>, Mamba3Caches) {
        let [batch_size, _d_model_1] = x.dims();
        let x = x.unsqueeze();

        let mut x = self.in_proj.forward(x);

        let (x, caches) = self.layers.step(x, Some(caches), Some(index), Some(indexes));
        let x = self.norm_f.forward(x);

        let early_output = self.early_out_proj.forward(x);
        (early_output, caches)
    }
}

impl AutoRegressive {
    /// # Shapes
    ///   - Input inputs `[batch_size, sequence,`  [`InnerConfig::io_dim`] ]
    pub fn forward_regression(
        &self,
        inputs: Tensor<3>,
        caches: Mamba3Caches,
        io_config: InnerConfig,
        chunk_size: Option<usize>,
    ) -> (RegressionOutput2, Mamba3Caches) {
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
        let early_output_channels =
            EarlyOutputChannels::from_early_output(early_output.clone(), &io_config);
        let target_channels = IoChannels::from_targets(targets_narrow, &io_config);

        let loss = early_output_channels.loss(target_channels);

        (RegressionOutput2::new(loss), caches)
    }
}
