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
    /// `None` for a single gaussian (no mixture-selection weights — see
    /// [`InnerConfig::has_mixture_weights`]).
    pub pi_logits: Option<Tensor<3>>,
    /// Shape: `[batch_size, sequence,`  [`InnerConfig::gaussians_per_latent`] ].
    pub mu: Tensor<3>,
    /// Shape: `[batch_size, sequence,`  [`InnerConfig::gaussians_per_latent`] ].
    pub logsigma: Tensor<3>,
}

impl EarlyOutputChannels {
    /// # Shapes
    ///   - Input early_output `[batch_size, sequence,`  [`InnerConfig::early_output_dim`] ]
    pub fn from_early_output(early_output: Tensor<3>, io_config: &InnerConfig) -> Self {
        let has_pi = io_config.has_mixture_weights();
        let mut early_output_vec = early_output
            .split_with_sizes(io_config.early_output_lengths(), 2)
            .into_iter();
        let mut channels = EarlyOutputChannels::default();
        for ch in 0..16 {
            let mut channel = EarlyOutputChannel::default();
            for _latent in 0..io_config.latents_per_channel {
                // each block has io_config.gaussians_per_latent elements; the
                // pi_logits block is only present for a multi-gaussian mixture.
                let pi_logits = has_pi.then(|| early_output_vec.next().unwrap());
                let mu = early_output_vec.next().unwrap();
                let logsigma = early_output_vec.next().unwrap();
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
}

/// Vectorized mixture-density NLL over the entire AR output in a handful of ops
/// (no per-channel / per-latent loop — that builds thousands of tiny tensors and
/// a backward graph that is enormously expensive to JIT). `early_output` is
/// reshaped to expose the `[.., latent, component, gaussian]` axes and scored in
/// bulk; the mixture-weight branch is skipped entirely for a single gaussian.
///
/// # Shapes
///   - early_output `[batch_size, sequence,`  [`InnerConfig::early_output_dim`] ]
///   - targets `[batch_size, sequence,`  [`InnerConfig::io_dim`] ]
///   - Output loss `[1]`
pub fn mdn_loss(early_output: Tensor<3>, targets: Tensor<3>, io_config: &InnerConfig) -> Tensor<1> {
    let [b, s, _early] = early_output.dims();
    let l = 16 * io_config.latents_per_channel; // latents across all 16 channels
    let g = io_config.gaussians_per_latent;
    let has_pi = io_config.has_mixture_weights();
    let k = if has_pi { 3 } else { 2 }; // per-latent blocks: [pi?], mu, logsigma

    // [b, s, L*k*G] -> [b, s, L, k, G]; the `k` axis indexes (pi?), mu, logsigma.
    let early_output: Tensor<5> = early_output.reshape([b, s, l, k, g]);
    let target: Tensor<4> = targets.reshape([b, s, l, 1]);

    let (pi, mu, logsigma) = if has_pi {
        let pi = early_output.clone().narrow(3, 0, 1).reshape([b, s, l, g]);
        let mu = early_output.clone().narrow(3, 1, 1).reshape([b, s, l, g]);
        let logsigma = early_output.narrow(3, 2, 1).reshape([b, s, l, g]);
        (Some(pi), mu, logsigma)
    } else {
        let mu = early_output.clone().narrow(3, 0, 1).reshape([b, s, l, g]);
        let logsigma = early_output.narrow(3, 1, 1).reshape([b, s, l, g]);
        (None, mu, logsigma)
    };

    crate::loss::mdn::nll_loss_vectorized(pi, mu, logsigma, target)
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

        // vectorized mixture-density NLL over the whole output at once.
        let loss = mdn_loss(early_output, targets_narrow, &io_config);

        (RegressionOutput2::new(loss), caches)
    }
}
