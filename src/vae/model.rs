use crate::model::regression_output2::{Loss, RegressionOutput2};
use crate::statistics::{DRUM_PROGRAMS, NON_DRUM_PROGRAMS};
use crate::ticker_data::INPUT_PROJECTION;
use crate::ticker_data::stats::StatsConfig;
use burn::module::Module;
use burn::nn::loss::{BinaryCrossEntropyLoss, BinaryCrossEntropyLossConfig};
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::Distribution;
use burn_mamba::mamba2::{Mamba2Layer, Mamba2LayerConfig};
use burn_mamba::mamba2_block::{Mamba2BlockCache, Mamba2BlockConfig};

pub const N_LAYER: usize = 12;
pub const D_MODEL: usize = 4;
pub const VAE_IO: usize = 128 /* note-on */ + 128 /* note-off after */;

#[derive(Config, Debug)]
pub struct VaeConfig {
    // pub embedding_dims: Vec<usize>,
    // /// eg. [4] represents one fc_mu and another fc_logvar linear layer (4, latent_dim).
    // /// eg. [8, 4] represents a single linear layer (8, 4), followed by fc_mu and fc_logvar.
    // /// eg. [16, 8, 4] represents two linear layers (16, 8) and (8, 4), followed by fc_mu and fc_logvar.
    // pub mlp_dims: Vec<usize>,
    pub latent_dim: usize,
    pub sequence_len: usize,
    pub embedding_len: usize,
}

#[derive(Config, Debug)]
pub struct VaeEncoderConfig {
    // /// eg. [4] represents one fc_mu and another fc_logvar linear layer (4, latent_dim).
    // /// eg. [8, 4] represents a single linear layer (8, 4), followed by fc_mu and fc_logvar.
    // /// eg. [16, 8, 4] represents two linear layers (16, 8) and (8, 4), followed by fc_mu and fc_logvar.
    // pub mlp_dims: Vec<usize>,
    pub latent_dim: usize,
    pub sequence_len: usize,
    pub embedding_len: usize,
}

#[derive(Config, Debug)]
pub struct VaeDecoderConfig {
    // /// eg. [4] represents one fc_mu and another fc_logvar linear layer (4, latent_dim).
    // /// eg. [8, 4] represents a single linear layer (8, 4), followed by fc_mu and fc_logvar.
    // /// eg. [16, 8, 4] represents two linear layers (16, 8) and (8, 4), followed by fc_mu and fc_logvar.
    // pub mlp_dims: Vec<usize>,
    pub latent_dim: usize,
    pub sequence_len: usize,
    pub embedding_len: usize,
}

#[derive(Module, Debug)]
pub struct VaeModel<B: Backend> {
    pub encoder: VaeEncoder<B>,
    pub decoder: VaeDecoder<B>,
}

#[derive(Module, Debug)]
pub struct VaeEncoder<B: Backend> {
    pub embedding: Linear<B>,
    pub encoder_mlp: Vec<Linear<B>>,
    pub fc_mu: Linear<B>,
    pub fc_logvar: Linear<B>,
}

#[derive(Module, Debug)]
pub struct VaeDecoder<B: Backend> {
    pub decoder_mlp: Vec<Linear<B>>,
    pub de_embedding: Linear<B>,
}

impl VaeConfig {
    /// Returns the initialized model.
    pub fn init<B: Backend>(&self, device: &B::Device) -> VaeModel<B> {
        let VaeConfig {
            latent_dim,
            sequence_len,
            embedding_len,
        } = self.clone();
        let encoder = VaeEncoderConfig::new(latent_dim, sequence_len, embedding_len).init(device);
        let decoder = VaeDecoderConfig::new(latent_dim, sequence_len, embedding_len).init(device);
        VaeModel { encoder, decoder }
    }
}

impl VaeEncoderConfig {
    /// Returns the initialized model.
    pub fn init<B: Backend>(&self, device: &B::Device) -> VaeEncoder<B> {
        let embedding = LinearConfig::new(VAE_IO, self.embedding_len)
            .with_bias(true)
            .init(device);
        let encoder_mlp = vec![
            LinearConfig::new(self.embedding_len * self.sequence_len, 16)
                .with_bias(true)
                .init(device),
            LinearConfig::new(16, 16).with_bias(true).init(device),
            LinearConfig::new(16, 16).with_bias(true).init(device),
        ];
        let fc_mu = LinearConfig::new(16, self.latent_dim)
            .with_bias(true)
            .init(device);
        let fc_logvar = LinearConfig::new(16, self.latent_dim)
            .with_bias(true)
            .init(device);

        VaeEncoder {
            embedding,
            encoder_mlp,
            fc_mu,
            fc_logvar,
        }
    }
}

impl VaeDecoderConfig {
    /// Returns the initialized model.
    pub fn init<B: Backend>(&self, device: &B::Device) -> VaeDecoder<B> {
        let decoder_mlp = vec![
            LinearConfig::new(self.latent_dim, 16)
                .with_bias(true)
                .init(device),
            LinearConfig::new(16, 16).with_bias(true).init(device),
            LinearConfig::new(16, 16).with_bias(true).init(device),
            LinearConfig::new(16, self.embedding_len * self.sequence_len)
                .with_bias(true)
                .init(device),
        ];
        let de_embedding = LinearConfig::new(self.embedding_len, VAE_IO)
            .with_bias(true)
            .init(device);

        VaeDecoder {
            decoder_mlp,
            de_embedding,
        }
    }
}

impl<B: Backend> VaeModel<B> {
    /// # Shapes
    ///   - Input [batch_size, sequence, VAE_IO]
    ///   - Output.0 decoded_z [batch_size, sequence, VAE_IO]
    ///   - Output.1 mu [batch_size, latent_dim]
    ///   - Output.2 logvar [batch_size, latent_dim]
    pub fn forward(&self, x: Tensor<B, 3>) -> (Tensor<B, 3>, Tensor<B, 2>, Tensor<B, 2>) {
        let [_batch_size, _sequence, vae_io] = x.dims();
        assert_eq!(vae_io, VAE_IO);

        // encode
        let (mu, logvar) = self.encoder.forward(x);

        // reparameterize
        let z = {
            let std_ = (logvar.clone() * 0.5).exp();
            let eps = Tensor::random_like(&std_, Distribution::Normal(0., 1.));
            mu.clone() + eps * std_
        };

        // decode
        let decoded_z = self.decoder.forward(z);

        (decoded_z, mu, logvar)
    }
}

impl<B: Backend> VaeEncoder<B> {
    /// # Shapes
    ///   - Input [batch_size, sequence, VAE_IO]
    ///   - Output.1 mu [batch_size, latent_dim]
    ///   - Output.2 logvar [batch_size, latent_dim]
    pub fn forward(&self, mut x: Tensor<B, 3>) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let [batch_size, sequence, vae_io] = x.dims();
        let [_vae_io, embedding_len] = self.embedding.weight.dims();
        assert_eq!(vae_io, _vae_io);
        assert_eq!(vae_io, VAE_IO);

        // embedding
        x = self.embedding.forward(x);
        assert_eq!([batch_size, sequence, embedding_len], x.dims());
        x = burn_mamba::silu::Silu::new().forward(x);
        // flat sequence
        let mut x = x.reshape([batch_size, sequence * embedding_len]);

        for linear in self.encoder_mlp.iter() {
            x = linear.forward(x);
            x = burn_mamba::silu::Silu::new().forward(x);
        }
        assert_eq!([batch_size, 16], x.dims());

        let mu = self.fc_mu.forward(x.clone());
        let logvar = self.fc_logvar.forward(x);

        (mu, logvar)
    }
}

impl<B: Backend> VaeDecoder<B> {
    /// # Shapes
    ///   - Input z [batch_size, latent_dim]
    ///   - Output decoded_z [batch_size, sequence, VAE_IO]
    pub fn forward(&self, mut z: Tensor<B, 2>) -> Tensor<B, 3> {
        let [batch_size, _latent_dim] = z.dims();
        let [embedding_len, vae_io] = self.de_embedding.weight.dims();
        assert_eq!(vae_io, VAE_IO);

        for linear in self.decoder_mlp.iter() {
            z = linear.forward(z);
            z = burn_mamba::silu::Silu::new().forward(z);
        }

        // unflatten sequence
        let [_batch_size, sequence_embedding_len] = z.dims();
        let sequence_len = sequence_embedding_len / embedding_len;
        assert_eq!(sequence_embedding_len, sequence_len * embedding_len);
        assert_eq!(_batch_size, batch_size);
        let mut z = z.reshape([batch_size, sequence_len, embedding_len]);
        // de-embedding
        z = self.de_embedding.forward(z);
        assert_eq!([batch_size, sequence_len, vae_io], z.dims());

        z
    }
}

impl<B: Backend> VaeModel<B> {
    /// # Shapes
    ///   - inputs [batch_size * 16, sequence, VAE_IO]
    pub fn forward_regression(
        &self,
        inputs: Tensor<B, 3>,
        stats: &StatsConfig,
    ) -> RegressionOutputVae<B> {
        // let device = self.pre_out_proj.weight.device();
        let [batch, sequence, vae_channels] = inputs.dims();
        assert_eq!(vae_channels, VAE_IO);
        // let [_io_channels, _d_model] = self.in_proj.weight.dims();

        assert!(sequence > 0);
        // let inputs = inputs.reshape([batch * sequence, VAE_IO]);
        let targets_detached = inputs.clone().detach();
        let mut tagets_split = targets_detached
            .split_with_sizes(vec![128, 128], 2)
            .into_iter();
        let targets_notes_on = tagets_split.next().unwrap();
        let targets_notes_off_after = tagets_split.next().unwrap();
        assert!(tagets_split.next().is_none());

        let (prediction, mu, logvar) = self.forward(inputs);
        assert_eq!([batch, sequence, VAE_IO], prediction.dims());
        let [_batch, latent_dim] = mu.dims();
        let mut split = prediction.split_with_sizes(vec![128, 128], 2).into_iter();
        let notes_on = split.next().unwrap();
        let notes_off_after = split.next().unwrap();
        assert!(split.next().is_none());

        // losses
        let kld_loss: Tensor<B, 1> =
            -0.5 * (logvar.clone() - mu.powf_scalar(2.) - logvar.exp() + 1.).sum();
        let notes_on_bce_loss = (targets_notes_on.neg() + 1.) * notes_on.clone()
            - burn::tensor::activation::log_sigmoid(notes_on);
        let notes_off_after_bce_loss = (targets_notes_off_after.neg() + 1.)
            * notes_off_after.clone()
            - burn::tensor::activation::log_sigmoid(notes_off_after);
        let mut loss = (kld_loss / (latent_dim as f32))
            + (notes_on_bce_loss.sum() + notes_off_after_bce_loss.sum()) / (VAE_IO as f32);
        loss = loss / (batch as f32);
        // TODO: get acc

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
