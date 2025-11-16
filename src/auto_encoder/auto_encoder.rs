use crate::auto_encoder::data::OuterConfig;
use crate::loss;
use burn::module::{AutodiffModule, Initializer, Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;

#[derive(Config, Debug)]
pub struct SoftVqVaeConfig {
    /// In ticks.
    ///
    /// See [`OuterConfig::patch_dim`].
    pub sequence_len: usize,
    /// See [`OuterConfig::io_dim`].
    pub input_dim: usize,
    /// Single tick embedding.
    pub embedding_dim: usize,
    /// Dimension for `z` (used as input to the [`Decoder`]).
    ///
    /// See [`OuterConfig::latent_dim`].
    pub latent_dim: usize,
    /// Number of entries in the codebook.
    pub codebook_size: usize,
}

#[derive(Config, Debug)]
pub struct EncoderConfig {
    /// In ticks.
    ///
    /// See [`OuterConfig::patch_dim`].
    pub sequence_len: usize,
    /// See [`OuterConfig::io_dim`].
    pub input_dim: usize,
    /// Single tick embedding.
    pub embedding_dim: usize,
    /// Dimension for `z` (used as input to the [`Decoder`]).
    ///
    /// See [`OuterConfig::latent_dim`].
    pub latent_dim: usize,
}

#[derive(Config, Debug)]
pub struct CodebookConfig {
    /// Dimension for `z` (used as input to the [`Decoder`]).
    ///
    /// See [`OuterConfig::latent_dim`].
    pub latent_dim: usize,
    /// Number of entries in the codebook.
    pub codebook_size: usize,
    #[config(
        default = "Initializer::KaimingUniform{gain:1.0/num_traits::Float::sqrt(3.0), fan_out_only:false}"
    )]
    pub initializer: Initializer,
}

#[derive(Config, Debug)]
pub struct DecoderConfig {
    /// In ticks.
    ///
    /// See [`OuterConfig::patch_dim`].
    pub sequence_len: usize,
    /// See [`OuterConfig::io_dim`].
    pub input_dim: usize,
    /// Single tick embedding.
    pub embedding_dim: usize,
    /// Dimension for `z` (used as input to the [`Decoder`]).
    ///
    /// See [`OuterConfig::latent_dim`].
    pub latent_dim: usize,
}

#[derive(Module, Debug)]
pub struct SoftVqVaeModel<B: Backend> {
    pub encoder: Encoder<B>,
    pub codebook: Codebook<B>,
    pub decoder: Decoder<B>,
}

#[derive(Module, Debug)]
pub struct Encoder<B: Backend> {
    pub embedding: Linear<B>,
    pub latent: Linear<B>,
}

#[derive(Module, Debug)]
pub struct Codebook<B: Backend> {
    /// Shape: `[codebook_size, latent_dim]`.
    pub codebook: Param<Tensor<B, 2>>,

    /// Temperature parameter for softmax in soft quantization.
    ///
    /// Shape: `[1]`.
    pub tau_logit: Param<Tensor<B, 1>>,
}

#[derive(Module, Debug)]
pub struct Decoder<B: Backend> {
    pub de_latent: Linear<B>,
    pub de_embedding: Linear<B>,
}

impl From<SoftVqVaeConfig> for EncoderConfig {
    fn from(
        SoftVqVaeConfig {
            sequence_len,
            input_dim,
            embedding_dim,
            latent_dim,
            codebook_size: _codebook_size,
        }: SoftVqVaeConfig,
    ) -> Self {
        Self {
            sequence_len,
            input_dim,
            embedding_dim,
            latent_dim,
        }
    }
}

impl From<SoftVqVaeConfig> for CodebookConfig {
    fn from(
        SoftVqVaeConfig {
            sequence_len: _sequence_len,
            input_dim: _input_dim,
            embedding_dim: _embedding_dim,
            latent_dim,
            codebook_size,
        }: SoftVqVaeConfig,
    ) -> Self {
        Self::new(latent_dim, codebook_size)
    }
}

impl From<SoftVqVaeConfig> for DecoderConfig {
    fn from(
        SoftVqVaeConfig {
            sequence_len,
            input_dim,
            embedding_dim,
            latent_dim,
            codebook_size: _codebook_size,
        }: SoftVqVaeConfig,
    ) -> Self {
        Self {
            sequence_len,
            input_dim,
            embedding_dim,
            latent_dim,
        }
    }
}

impl SoftVqVaeConfig {
    /// Returns the initialized model.
    pub fn init<B: Backend>(&self, device: &B::Device) -> SoftVqVaeModel<B> {
        let encoder = EncoderConfig::from(self.clone()).init(device);
        let codebook = CodebookConfig::from(self.clone()).init(device);
        let decoder = DecoderConfig::from(self.clone()).init(device);
        SoftVqVaeModel {
            encoder,
            codebook,
            decoder,
        }
    }
}

impl EncoderConfig {
    /// Returns the initialized model.
    pub fn init<B: Backend>(&self, device: &B::Device) -> Encoder<B> {
        let embedding = LinearConfig::new(self.input_dim, self.embedding_dim)
            .with_bias(true)
            .init(device);
        let latent = LinearConfig::new(self.embedding_dim * self.sequence_len, self.latent_dim)
            .with_bias(true)
            .init(device);
        Encoder { embedding, latent }
    }
}

impl CodebookConfig {
    /// Returns the initialized model.
    pub fn init<B: Backend>(&self, device: &B::Device) -> Codebook<B> {
        let shape = [self.codebook_size, self.latent_dim];
        let codebook = self.initializer.init_with(
            shape,
            Some(self.codebook_size),
            Some(self.latent_dim),
            device,
        );
        let tau_logit = Param::from_tensor(Tensor::zeros([1], device));
        Codebook {
            codebook,
            tau_logit,
        }
    }
}

impl DecoderConfig {
    /// Returns the initialized model.
    pub fn init<B: Backend>(&self, device: &B::Device) -> Decoder<B> {
        let de_latent = LinearConfig::new(self.latent_dim, self.embedding_dim * self.sequence_len)
            .with_bias(true)
            .init(device);
        let de_embedding = LinearConfig::new(self.embedding_dim, self.input_dim)
            .with_bias(true)
            .init(device);

        Decoder {
            de_latent,
            de_embedding,
        }
    }
}

impl<B: Backend> SoftVqVaeModel<B> {
    /// Returns:
    /// - reconstructed: Reconstructed input tensor.
    /// - probs: Soft assignment probabilities.
    /// - z: Quantized latent representation.
    ///
    /// # Shapes
    ///   - Input `[batch_size, sequence, input_dim]`.
    ///   - Output.0 reconstructed `[batch_size, sequence, input_dim]`.
    ///   - Output.1 probs `[batch_size, latent_dim]`.
    ///   - Output.2 z `[batch_size, latent_dim]`.
    pub fn forward(&self, x: Tensor<B, 3>) -> (Tensor<B, 3>, Tensor<B, 2>, Tensor<B, 2>) {
        let [_batch_size, _sequence_len, _input_dim] = x.dims();

        // encode
        let z_hat = self.encoder.forward(x);
        let [_batch_size, latent_dim] = z_hat.dims();

        // codebook
        let (probs, z) = self.codebook.forward(z_hat);

        // decode
        let reconstructed = self.decoder.forward(z.clone());

        (reconstructed, probs, z)
    }
}

impl<B: Backend> Encoder<B> {
    /// Returns:
    /// - ẑ: latent representation.
    ///
    /// # Shapes
    ///   - Input `[batch_size, sequence_len, input_dim]`.
    ///   - Output ẑ `[batch_size, latent_dim]`.
    pub fn forward(&self, mut x: Tensor<B, 3>) -> Tensor<B, 2> {
        let [batch_size, sequence_len, input_dim] = x.dims();
        let [_input_dim, embedding_dim] = self.embedding.weight.dims();
        let [sequence_embedding_dim, latent_dim] = self.latent.weight.dims();
        assert_eq!(input_dim, _input_dim);
        assert_eq!(sequence_embedding_dim, sequence_len * embedding_dim);

        // embedding
        x = self.embedding.forward(x);
        assert_eq!([batch_size, sequence_len, embedding_dim], x.dims());
        x = burn_mamba::silu::Silu::new().forward(x);

        // flat sequence
        let mut x = x.reshape([batch_size, sequence_len * embedding_dim]);
        // latent
        x = self.latent.forward(x);
        assert_eq!([batch_size, latent_dim], x.dims());
        x = burn_mamba::silu::Silu::new().forward(x);
        x
    }
}

impl<B: Backend> Codebook<B> {
    /// Returns:
    /// - probs: Soft assignment probabilities.
    /// - z: Quantized latent representation.
    ///
    /// # Shapes
    ///   - Input ẑ `[batch_size, latent_dim]`.
    ///   - Output.0 probs `[batch_size, latent_dim]`.
    ///   - Output.1 z `[batch_size, latent_dim]`.
    pub fn forward(&self, z_hat: Tensor<B, 2>) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let [batch_size, latent_dim] = z_hat.dims();
        let [codebook_size, _latent_dim] = self.codebook.dims();
        assert_eq!(latent_dim, _latent_dim);

        // squared Euclidean distances
        let z_hat = z_hat
            .unsqueeze_dim::<3>(1)
            .expand([batch_size, codebook_size, latent_dim]);
        let codebook = self.codebook.val();
        assert_eq!([codebook_size, latent_dim], codebook.dims());
        let codebook_ =
            codebook
                .clone()
                .unsqueeze_dim::<3>(0)
                .expand([batch_size, codebook_size, latent_dim]);
        let dist = (z_hat - codebook_).square().sum_dim(2).squeeze_dim(2);
        assert_eq!([batch_size, codebook_size], dist.dims());

        let tau_logit = self.tau_logit.val();
        assert_eq!([1], tau_logit.dims());
        let tau_inv = (-tau_logit).exp() + 1.; // == sigmoid(tau_logit).inv()
        let tau_inv = tau_inv
            .unsqueeze_dim::<2>(0)
            .expand([batch_size, codebook_size]);
        // soft assignments (softmax)
        let probs = (-dist * tau_inv).exp();
        let probs = probs.clone().div(probs.sum_dim(1));
        assert_eq!([batch_size, codebook_size], probs.dims());

        // softly quantized latent
        let z = probs.clone().matmul(codebook);
        assert_eq!([batch_size, latent_dim], z.dims());

        (probs, z)
    }
}

impl<B: Backend> Decoder<B> {
    /// Returns:
    /// - reconstructed: Reconstructed input tensor.
    ///
    /// # Shapes
    ///   - Input z `[batch_size,`  [`DecoderConfig::latent_dim`] ].
    ///   - Output reconstructed `[batch_size,` [`DecoderConfig::sequence_len`], [`DecoderConfig::input_dim`] `]`.
    pub fn forward(&self, mut z: Tensor<B, 2>) -> Tensor<B, 3> {
        let [batch_size, latent_dim] = z.dims();
        let [_latent_dim, sequence_embedding_dim] = self.de_latent.weight.dims();
        let [embedding_dim, input_dim] = self.de_embedding.weight.dims();
        let sequence_len = sequence_embedding_dim / embedding_dim;
        assert_eq!(sequence_len * embedding_dim, sequence_embedding_dim);

        // de-latent
        z = self.de_latent.forward(z);
        assert_eq!([batch_size, sequence_embedding_dim], z.dims());
        z = burn_mamba::silu::Silu::new().forward(z);

        // unflat sequence
        let mut z = z.reshape([batch_size, sequence_len, embedding_dim]);

        // de-embedding
        z = self.de_embedding.forward(z);
        assert_eq!([batch_size, sequence_len, input_dim], z.dims());

        z
    }
}

impl<B: Backend> SoftVqVaeModel<B> {
    /// lambda_kl defaults to 0.01.
    ///
    /// # Shapes
    ///   - inputs `[batch_size * 16, sequence_len, input_dim]`
    pub fn forward_regression(
        &self,
        inputs: Tensor<B, 3>,
        lambda_kl: Option<f32>,
        config: &OuterConfig,
    ) -> RegressionOutputVae<B> {
        let lambda_kl = lambda_kl.unwrap_or(0.01);
        // let device = self.pre_out_proj.weight.device();
        let [batch_size, sequence_len, input_dim] = inputs.dims();
        let [codebook_size, latent_dim] = self.codebook.codebook.dims();
        // let [_io_channels, _d_model] = self.in_proj.weight.dims();
        assert_eq!(config.io_dim(), input_dim);
        assert_eq!(config.latent_dim, latent_dim);
        assert!(sequence_len > 0);

        let targets_detached = inputs.clone().detach();
        let [
            targets_notes_on,
            targets_notes_off_after,
            targets_instruments,
        ] = config.split(targets_detached);

        let (prediction, probs, _z) = self.forward(inputs);
        assert_eq!([batch_size, sequence_len, input_dim], prediction.dims());
        assert_eq!([batch_size, latent_dim], probs.dims());

        let [notes_on, notes_off_after, instruments] = config.split(prediction);

        // losses
        // kl term
        let kl_loss = {
            let log_probs = (probs.clone() + 1e-10).log();
            let entropies = -(probs * log_probs).sum_dim(1);
            let mean_entropy = entropies.mean();
            // cross-entropy (uniform prior)
            let log_k = (codebook_size as f32).ln();
            mean_entropy - log_k
        };
        // binary cross-entropy losses
        let notes_on_bce_loss = loss::binary_cross_entropy::bce_loss(notes_on, targets_notes_on);
        let notes_off_after_bce_loss =
            loss::binary_cross_entropy::bce_loss(notes_off_after, targets_notes_off_after);
        // nll loss
        // TODO: possibly divide instr_loss by log(instr_classes) to somewhat normalize the loss
        let instrument_loss = loss::categorical::nll_loss(instruments, targets_instruments);
        // TODO: get acc
        // log::info!("losses: notes-on: {}, notes-off: {}, instr: {}",
        //     notes_on_bce_loss.clone().into_scalar().to_f32(),
        //     notes_off_after_bce_loss.clone().into_scalar().to_f32(),
        //     instrument_loss.clone().into_scalar().to_f32(),
        // );

        // total loss
        let loss =
            notes_on_bce_loss + notes_off_after_bce_loss + instrument_loss + (kl_loss * lambda_kl);

        RegressionOutputVae::new(loss)
    }
}

/// Simple regression output adapted for multiple metrics.
#[derive(derive_new::new)]
pub struct RegressionOutputVae<B: Backend> {
    /// The loss.
    pub loss: Tensor<B, 1>,
    // /// The targets.
    // pub targets: Tensor<B, 3>,
}
