use crate::auto_encoder::data::OuterConfig;
use crate::loss;
use crate::utils::sanity::sanity as san;
use burn::module::{AutodiffModule, Initializer, Module, Param};
use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::DType;
use burn_mamba::modules::LayersBuilder;
use burn_mamba::prelude::*;
use burn_mamba::utils::div_eps;

/// How the [`Decoder`] conditions its per-position queries on the latent `z`.
///
/// A plain `Copy` enum (no `Module`/`Config` derive) usable both as a
/// `#[derive(Module)]` constant field (via `#[module(skip)]`) and a
/// `#[derive(Config)]` field — same recipe as `RotationKind`. Mirrors the
/// `mnist-ae` example's `DecoderCond`, but the midi-gen decoder stays **causal**.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DecoderCond {
    /// FiLM: `dec_in = (1 + scale(z)) · query + shift(z)` — `z` multiplicatively
    /// modulates and biases each learned positional query channel (recommended).
    Film,
    /// Additive broadcast: `dec_in = query + shift(z)` — `z` added identically at
    /// every position (the weaker, original-style conditioning).
    Add,
}

#[derive(Config, Debug)]
pub struct CommonConfig {
    /// See [`OuterConfig::io_dim`].
    pub input_dim: usize,
    // /// Single tick embedding.
    // pub embedding_dim: usize,
    /// Dimension for `z` (used as input to the [`Decoder`]).
    ///
    /// See [`OuterConfig::latent_dim`].
    pub latent_dim: usize,
}

#[derive(Config, Debug)]
pub struct SoftVqVaeConfig {
    pub common: CommonConfig,
    pub encoder: EncoderConfig,
    pub codebook: CodebookConfig,
    pub decoder: DecoderConfig,
}

#[derive(Config, Debug)]
pub struct EncoderConfig {
    pub common: CommonConfig,
    /// Number of [`Mamba2Block`].
    pub n_layer: usize,
    /// Configuration for each [`Mamba2Block`].
    pub mamba_block: Mamba3Config,
    /// Whether to RmsNorm `ẑ` right before it enters the codebook.
    ///
    /// Normalizing gives the latent a stable, unit-RMS scale (more stable and
    /// predictable, and a consistently-scaled target for the AR stage). Disabling
    /// it lets the latent be "more free" (unconstrained magnitude), which can help
    /// while the auto-encoding task is still under-fit. See [`Encoder::latent_norm`].
    #[config(default = true)]
    pub normalize_latent: bool,
}

#[derive(Config, Debug)]
pub struct CodebookConfig {
    pub common: CommonConfig,
    /// Number of entries in the codebook.
    pub codebook_size: usize,
    #[config(default = false)]
    pub is_unit_norm: bool,

    #[config(
        default = "Initializer::KaimingUniform{gain:1.0/num_traits::Float::sqrt(3.0), fan_out_only:false}"
    )]
    pub initializer: Initializer,
}

#[derive(Config, Debug)]
pub struct DecoderConfig {
    pub common: CommonConfig,
    /// Number of [`Mamba2Block`].
    pub n_layer: usize,
    /// Configuration for each [`Mamba2Block`].
    pub mamba_block: Mamba3Config,
    /// Length of the learned per-position query embedding ([`Decoder::dec_pos`]).
    ///
    /// Must equal [`OuterConfig::patch_dim`]: one query per reconstructed tick.
    #[config(default = 32)]
    pub patch_dim: usize,
    /// How the decoder conditions its per-position queries on `z`.
    #[config(default = "DecoderCond::Film")]
    pub cond: DecoderCond,
}

#[derive(Module, Debug)]
pub struct SoftVqVaeModel {
    pub encoder: Encoder,
    pub codebook: Codebook,
    pub decoder: Decoder,
}

#[derive(Module, Debug)]
pub struct Encoder {
    pub in_proj: Linear,
    pub layers: Layers<Mamba3>,
    pub latent: Linear,
    /// Optional RmsNorm applied to `ẑ` right before it enters the codebook. When
    /// present, gives the latent a stable, unit-RMS scale (learnable per-dim gain),
    /// which stabilizes the codebook assignment and — more importantly — hands the
    /// autoregressive stage a consistently-scaled target to model. Disabled (`None`)
    /// when [`EncoderConfig::normalize_latent`] is `false`, leaving `ẑ` unconstrained.
    pub latent_norm: Option<RmsNorm>,
}

#[derive(Module, Debug)]
pub struct Codebook {
    /// Shape: `[codebook_size, latent_dim]`.
    pub codebook: Param<Tensor<2>>,

    /// Temperature parameter for softmax in soft quantization.
    ///
    /// Shape: `[1]`.
    pub tau_logit: Param<Tensor<1>>,

    /// Whether the ẑ and codebook are L2 normalized.
    pub is_unit_norm: bool,
}

#[derive(Module, Debug)]
pub struct Decoder {
    /// Learned per-position query embedding, `[patch_dim, d_model]`. Carries
    /// *where* (which tick within the patch); the sample-specific *what* is
    /// injected from `z` via FiLM.
    pub dec_pos: Param<Tensor<2>>,
    /// FiLM scale projection `latent_dim → d_model` (used when `cond = Film`).
    pub z_to_scale: Linear,
    /// FiLM shift projection `latent_dim → d_model` (also the additive seed when
    /// `cond = Add`).
    pub z_to_shift: Linear,
    pub layers: Layers<Mamba3>,
    pub out_proj: Linear,
    /// How the decoder conditions on `z`.
    #[module(skip)]
    pub cond: DecoderCond,
    /// Per-position query length (== [`OuterConfig::patch_dim`]).
    pub patch_dim: usize,
}

impl SoftVqVaeConfig {
    /// Returns the initialized model.
    pub fn init(&self, device: &Device) -> SoftVqVaeModel {
        let encoder = self.encoder.init(device);
        let codebook = self.codebook.init(device);
        let decoder = self.decoder.init(device);
        SoftVqVaeModel {
            encoder,
            codebook,
            decoder,
        }
    }
}

impl EncoderConfig {
    /// Returns the initialized model.
    pub fn init(&self, device: &Device) -> Encoder {
        // let embedding = LinearConfig::new(self.common.input_dim, self.common.embedding_dim)
        //     .with_bias(true)
        //     .init(device);
        let d_model = self.mamba_block.d_model;
        let in_proj = LinearConfig::new(self.common.input_dim, d_model)
            .with_bias(true)
            .init(device);
        let layers =
            LayersBuilder::<Mamba3Config>::new(self.n_layer, self.mamba_block.clone())
                .with_residuals(ResidualsConfig::MultiGate {
                    n_stream: 2,
                    init_bias: -1.,
                    per_virtual_layer: true,
                })
                .with_ignore_last_residual(true) // z comes from the last layer's state
                .init(device);
        let latent = LinearConfig::new(d_model, self.common.latent_dim)
            .with_bias(true)
            .init(device);
        let latent_norm = self
            .normalize_latent
            .then(|| RmsNormConfig::new(self.common.latent_dim).init(device));
        Encoder {
            in_proj,
            layers,
            latent,
            latent_norm,
        }
    }
}

impl CodebookConfig {
    /// Returns the initialized model.
    pub fn init(&self, device: &Device) -> Codebook {
        let shape = [self.codebook_size, self.common.latent_dim];
        let codebook = self.initializer.init_with(
            shape,
            Some(self.codebook_size),
            Some(self.common.latent_dim),
            device,
        );
        let tau_logit = Param::from_tensor(Tensor::zeros([1], device));
        Codebook {
            codebook,
            tau_logit,
            is_unit_norm: self.is_unit_norm,
        }
    }
}

impl DecoderConfig {
    /// Returns the initialized model.
    pub fn init(&self, device: &Device) -> Decoder {
        let d_model = self.mamba_block.d_model;
        let pos_init = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        };
        let dec_pos = pos_init.init([self.patch_dim, d_model], device);
        let z_to_scale = LinearConfig::new(self.common.latent_dim, d_model)
            .with_bias(true)
            .init(device);
        let z_to_shift = LinearConfig::new(self.common.latent_dim, d_model)
            .with_bias(true)
            .init(device);
        let layers =
            LayersBuilder::<Mamba3Config>::new(self.n_layer, self.mamba_block.clone())
                .with_residuals(ResidualsConfig::MultiGate {
                    n_stream: 4,
                    init_bias: -1.,
                    per_virtual_layer: true,
                })
                .init(device);
        let out_proj = LinearConfig::new(d_model, self.common.input_dim)
            .with_bias(true)
            .init(device);
        Decoder {
            dec_pos,
            z_to_scale,
            z_to_shift,
            layers,
            out_proj,
            cond: self.cond,
            patch_dim: self.patch_dim,
        }
    }
}

pub struct Output {
    /// Reconstructed input tensor.
    ///
    /// Shape: `[batch_size, sequence, input_dim]`.
    pub reconstructed: Tensor<3>,
    /// Soft assignment probabilities.
    ///
    /// Shape: `[batch_size, latent_dim]`.
    pub probabilities: Tensor<2>,
    /// Quantized latent representation.
    ///
    /// Shape: `[batch_size, latent_dim]`.
    pub z: Tensor<2>,
    pub encoder_caches: Mamba3Caches,
    pub decoder_caches: Mamba3Caches,
}

impl SoftVqVaeModel {
    pub fn forward_with_caches(
        &self,
        x: Tensor<3>,
        encoder_caches: Mamba3Caches,
        decoder_caches: Mamba3Caches,
        chunk_size: Option<usize>,
    ) -> Output {
        let [_batch_size, sequence_len, _input_dim] = x.dims();

        let (z_hat, encoder_caches) =
            self.encoder
                .forward_with_caches(x, encoder_caches, chunk_size.clone());
        let [_batch_size, latent_dim] = z_hat.dims();

        // codebook
        let (probabilities, z) = self.codebook.forward(z_hat);

        // decode
        let (reconstructed, decoder_caches) =
            self.decoder
                .forward_with_caches(z.clone(), sequence_len, decoder_caches, chunk_size);

        Output {
            reconstructed,
            probabilities,
            z,
            encoder_caches,
            decoder_caches,
        }
    }
}

impl Encoder {
    /// Returns:
    /// - ẑ: latent representation.
    ///
    /// # Shapes
    ///   - Input `[batch_size, sequence_len, input_dim]`.
    ///   - Output ẑ `[batch_size, latent_dim]`.
    pub fn forward_with_caches(
        &self,
        mut x: Tensor<3>,
        mut caches: Mamba3Caches,
        chunk_size: Option<usize>,
    ) -> (Tensor<2>, Mamba3Caches) {
        let [batch_size, sequence_len, input_dim] = x.dims();
        let [_input_dim, d_model] = self.in_proj.weight.dims();
        let [_d_model, latent_dim] = self.latent.weight.dims();
        let chunk_size = chunk_size.unwrap_or(256);
        san(&x);

        let in_proj = self.in_proj.weight.val().no_grad();
        san(&in_proj);

        let mut x = self.in_proj.forward(x);
        assert_eq!([batch_size, sequence_len, d_model], x.dims());
        san(&x);
        // x = burn_mamba::silu::Silu::new().forward(x);
        x = burn::tensor::activation::leaky_relu(x, -0.01);
        san(&x);

        let (x, caches) =
            self.layers
                .forward(x, Some(caches), Mamba3SsdPath::SerialRecalculated(None));
        // for (i, layer) in self.layers.iter().enumerate() {
        //     let mut x_ = x.squeeze_dim(1);
        //     // let (x_, cache_) = layer.forward_with_cache(x, caches[i].clone(), chunk_size);
        //     let (x_, cache_) = layer.step(x_, caches[i].clone());
        //     x = x_.unsqueeze_dim(1);
        //     caches[i] = cache_;
        //     san(&x);
        // }
        san(&x);
        // x = burn_mamba::silu::Silu::new().forward(x);
        // x = burn::tensor::activation::leaky_relu(x, -0.01);

        // compress info to the last output of the last layer
        let pre_z_hat = x.narrow(1, sequence_len - 1, 1);
        let pre_z_hat = pre_z_hat.squeeze_dim(1);
        assert_eq!([batch_size, d_model], pre_z_hat.dims());
        san(&pre_z_hat);

        // latent
        let mut z_hat = self.latent.forward(pre_z_hat);
        assert_eq!([batch_size, latent_dim], z_hat.dims());
        // z_hat = burn_mamba::silu::Silu::new().forward(z_hat);
        z_hat = burn::tensor::activation::leaky_relu(z_hat, -0.01);
        san(&z_hat);
        // Optional RmsNorm just before the codebook: stable unit-RMS latent scale.
        // Skipped (per `EncoderConfig::normalize_latent`) to let `ẑ` be "more free".
        if let Some(latent_norm) = &self.latent_norm {
            z_hat = latent_norm.forward(z_hat);
            san(&z_hat);
        }
        (z_hat, caches)
    }
}

/// L2-normalize each row (last dim) of a 2D tensor to unit length.
///
/// The norm is eps-guarded: the sum-of-squares is clamped *before* the sqrt
/// (dtype-aware eps), avoiding a `sqrt(0)` → NaN gradient — the same recipe used
/// for the burn-mamba quaternion-rotation fix.
fn l2_normalize_rows(x: Tensor<2>, dtype: DType) -> Tensor<2> {
    let eps = div_eps(dtype);
    let sumsq = x.clone().powi_scalar(2).sum_dim(1); // [rows, 1]
    let norm = sumsq.clamp_min(eps).sqrt(); // [rows, 1]
    x / norm // broadcast over the last dim
}

impl Codebook {
    /// Returns:
    /// - probs: Soft assignment probabilities.
    /// - z: Quantized latent representation.
    ///
    /// # Shapes
    ///   - Input ẑ `[batch_size, latent_dim]`.
    ///   - Output.0 probs `[batch_size, latent_dim]`.
    ///   - Output.1 z `[batch_size, latent_dim]`.
    pub fn forward(&self, z_hat: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let z_hat_copy = z_hat.clone();
        let [batch_size, latent_dim] = z_hat.dims();
        let [codebook_size, _latent_dim] = self.codebook.dims();
        assert_eq!(latent_dim, _latent_dim);

        let codebook = self.codebook.val();
        assert_eq!([codebook_size, latent_dim], codebook.dims());
        san(&codebook);
        let dtype = z_hat.dtype();

        // Optionally L2-normalize the encoder output and the codebook so the soft
        // assignment is driven by *direction* (cosine), not magnitude.
        //
        // This is what makes the assignment input-dependent from the start. With
        // the default (tiny) codebook init, the raw squared distance
        //   ‖z_hat - code‖² = ‖z_hat‖² - 2·z_hat·code + ‖code‖²
        // is dominated by the shared ‖z_hat‖² term (every code is ~equidistant),
        // so the softmax is ~uniform and z = probs·codebook collapses to a
        // near-constant vector regardless of the input — the decoder then can only
        // learn input-independent biases (e.g. always predicting "no instrument").
        // Normalizing both removes the magnitude terms (‖·‖² = 1), leaving the
        // cosine term, which differs per code direction → input-dependent z.
        //
        // The previous `is_unit_norm` path was a no-op-but-wrong: `l2_norm`
        // returns the norm *magnitude* (reducing the last dim to 1), not a unit
        // vector, so it compared products of norms rather than directions.
        let (z_hat_dist, codebook_z) = if self.is_unit_norm {
            (
                l2_normalize_rows(z_hat.clone(), dtype),
                l2_normalize_rows(codebook.clone(), dtype),
            )
        } else {
            (z_hat.clone(), codebook.clone())
        };

        // squared Euclidean distances (on the normalized vectors when unit-norm).
        let z_hat_e = z_hat_dist
            .unsqueeze_dim::<3>(1)
            .expand([batch_size, codebook_size, latent_dim]);
        let codebook_e = codebook_z
            .clone()
            .unsqueeze_dim::<3>(0)
            .expand([batch_size, codebook_size, latent_dim]);
        let dist = (z_hat_e - codebook_e).square().sum_dim(2).squeeze_dim(2);
        assert_eq!([batch_size, codebook_size], dist.dims());
        san(&dist);

        let tau_logit = self.tau_logit.val();
        assert_eq!([1], tau_logit.dims());
        let tau_inv = (-tau_logit).exp() + 1.; // == sigmoid(tau_logit).inv()
        let tau_inv = tau_inv
            .unsqueeze_dim::<2>(0)
            .expand([batch_size, codebook_size]);
        san(&tau_inv);
        // soft assignments via a numerically STABLE softmax over `-dist * tau_inv`.
        //
        // The previous manual `exp(.) / (sum + eps)` had no max-subtraction: as
        // activations grow (e.g. a larger model), the squared distances grow,
        // `exp(-dist * tau_inv)` underflows to 0 for every entry, and the sum
        // collapses to ~0. The forward loss stays finite, but the softmax
        // backward becomes 0/0 → NaN gradients that propagate back into the
        // encoder's `in_proj`. `activation::softmax` subtracts the max first.
        let logits = -dist * tau_inv;
        san(&logits);
        let probs = burn::tensor::activation::softmax(logits, 1);
        assert_eq!([batch_size, codebook_size], probs.dims());
        san(&probs);

        // softly quantized latent (uses the same codebook representation the
        // distances were computed against, so z lives on the unit-sphere scale
        // when unit-norm — giving the decoder a well-scaled conditioning signal).
        let z = probs.clone().matmul(codebook_z);
        assert_eq!([batch_size, latent_dim], z.dims());
        san(&z);

        // (probs, z)
        (probs, z_hat_copy)
    }
}

impl Decoder {
    /// Returns:
    /// - reconstructed: Reconstructed input tensor.
    ///
    /// # Shapes
    ///   - Input z `[batch_size,`  [`DecoderConfig::latent_dim`] ].
    ///   - Output reconstructed `[batch_size,` [`DecoderConfig::sequence_len`], [`DecoderConfig::input_dim`] `]`.
    pub fn forward_with_caches(
        &self,
        z: Tensor<2>,
        sequence_len: usize,
        caches: Mamba3Caches,
        _chunk_size: Option<usize>,
    ) -> (Tensor<3>, Mamba3Caches) {
        let [batch_size, _latent_dim] = z.dims();
        let [_d_model, input_dim] = self.out_proj.weight.dims();
        let [patch_dim, d_model] = self.dec_pos.dims();
        assert_eq!(
            sequence_len, patch_dim,
            "FiLM decoder query length must equal patch_dim"
        );
        san(&z);

        // Per-position learned queries: the same for every sample (they carry
        // *where* within the patch, not *what*). The only sample-specific signal
        // the decoder sees is injected from `z`.
        let pos = self.dec_pos.val().unsqueeze_dim::<3>(0); // [1, patch_dim, d_model]
        let dec_in = match self.cond {
            DecoderCond::Film => {
                // (1 + scale(z)) · query + shift(z): z modulates the canvas.
                let scale = self.z_to_scale.forward(z.clone()).unsqueeze_dim::<3>(1); // [batch, 1, d_model]
                let shift = self.z_to_shift.forward(z).unsqueeze_dim::<3>(1);
                pos.mul(scale.add_scalar(1.0)).add(shift) // → [batch, patch_dim, d_model]
            }
            DecoderCond::Add => {
                let shift = self.z_to_shift.forward(z).unsqueeze_dim::<3>(1);
                pos.add(shift) // broadcast → [batch, patch_dim, d_model]
            }
        };
        assert_eq!([batch_size, sequence_len, d_model], dec_in.dims());
        san(&dec_in);
        let dec_in = burn::tensor::activation::leaky_relu(dec_in, -0.01);
        san(&dec_in);

        // causal SSM refinement (state carried across patches via `caches`)
        let (z, caches) =
            self.layers
                .forward(dec_in, Some(caches), Mamba3SsdPath::SerialRecalculated(None));
        san(&z);

        // de-embedding
        let z = self.out_proj.forward(z);
        assert_eq!([batch_size, sequence_len, input_dim], z.dims());
        san(&z);

        (z, caches)
    }
}

impl SoftVqVaeModel {
    /// lambda_kl defaults to 0.01.
    ///
    /// # Shapes
    ///   - inputs `[batch_size * 16, sequence_len, input_dim]`
    pub fn forward_regression(
        &self,
        inputs: Tensor<3>,
        lambda_kl: Option<f32>,
        neg_kl: bool,
        encoder_caches: Mamba3Caches,
        decoder_caches: Mamba3Caches,
        chunk_size: Option<usize>,
        config: &OuterConfig,
    ) -> (RegressionOutputVae, Mamba3Caches, Mamba3Caches) {
        let lambda_kl = lambda_kl.unwrap_or(0.01);
        // let device = self.pre_out_proj.weight.device();
        let [batch_size, sequence_len, input_dim] = inputs.dims();
        let [codebook_size, latent_dim] = self.codebook.codebook.dims();
        // let [_io_channels, _d_model] = self.in_proj.weight.dims();
        assert_eq!(config.io_dim(), input_dim);
        assert_eq!(config.latent_dim, latent_dim);
        assert!(sequence_len > 0);
        san(&inputs);

        let targets_detached = inputs.clone().set_require_grad(false).detach();
        let [
            targets_notes_on,
            targets_notes_off_after,
            targets_instruments,
        ] = config.split(targets_detached);

        let output = self.forward_with_caches(inputs, encoder_caches, decoder_caches, chunk_size);
        assert_eq!(
            [batch_size, sequence_len, input_dim],
            output.reconstructed.dims()
        );
        assert_eq!([batch_size, codebook_size], output.probabilities.dims());
        san(&output.reconstructed);
        san(&output.probabilities);
        san(&output.z);

        let [notes_on, notes_off_after, instruments] = config.split(output.reconstructed);

        // acc
        // Notes are modelled as a small set of polyphonic "fingers", each a
        // softmax over `{rest, key0..key127}` (see `OuterConfig::note_on_fingers`
        // and `note_sequence::encode_fingers`). So the note heads use *per-finger
        // categorical* accuracy/loss, focused on the few sounding keys, rather than
        // a 129-way multi-hot whose loss is swamped by the off bins. The instrument
        // stays a single one-hot categorical.
        let notes_on_acc = loss::fingers::acc_target(
            notes_on.clone().set_require_grad(false).detach(),
            targets_notes_on.clone().set_require_grad(false).detach(),
            config.note_on_fingers,
        );
        let notes_off_acc = loss::fingers::acc_target(
            notes_off_after.clone().set_require_grad(false).detach(),
            targets_notes_off_after
                .clone()
                .set_require_grad(false)
                .detach(),
            config.note_off_fingers,
        );
        let instruments_acc = loss::categorical::acc_target(
            instruments.clone().set_require_grad(false).detach(),
            targets_instruments.clone().set_require_grad(false).detach(),
        );

        // codebook usage diagnostic: perplexity of the *batch-averaged* soft
        // assignment, exp(H(mean_b probs)). ~1 means collapse (every input maps to
        // one code); large means many codes are in use. Watch this go up once the
        // codebook becomes input-dependent.
        let codebook_perplexity = {
            let p_bar = output.probabilities.clone().mean_dim(0); // [1, codebook_size]
            let dtype = p_bar.dtype();
            let ent = -(p_bar.clone() * (p_bar + div_eps(dtype)).log()).sum_dim(1); // [1, 1]
            ent.reshape([1]).exp()
        };
        san(&codebook_perplexity);

        // losses
        // kl term
        let mut kl_loss = {
            let dtype = output.probabilities.dtype();
            let log_probs = (output.probabilities.clone() + div_eps(dtype)).log();
            let entropies = -(output.probabilities * log_probs).sum_dim(1);
            let mean_entropy = entropies.mean();
            // cross-entropy (uniform prior)
            let log_k = (codebook_size as f32).ln();
            mean_entropy - log_k
        };
        san(&kl_loss);
        if neg_kl {
            // increase stability by making this positive,
            // avoiding kl term dominance on high accuracy reconstruction,
            // encouraging uniform usage.
            kl_loss = kl_loss.neg();
        }
        kl_loss = kl_loss * lambda_kl;
        // per-finger categorical NLL for the note heads. Each finger is a softmax
        // over `{rest, key0..key127}`; the pitch-sorted assignment means a wrong
        // key now costs real loss (unlike multi-hot BCE, where predicting "all
        // off" already scored ~96% of the bins). Most fingers are "rest", which is
        // a far milder imbalance than 124-of-129 off bins.
        let notes_on_bce_loss =
            loss::fingers::nll_loss(notes_on, targets_notes_on, config.note_on_fingers);
        // log::info!(
        //     "^notes_on loss: {}",
        //     notes_on_bce_loss.clone().into_scalar::<f32>().to_f32()
        // );
        let notes_off_after_bce_loss = loss::fingers::nll_loss(
            notes_off_after,
            targets_notes_off_after,
            config.note_off_fingers,
        );
        // log::info!(
        //     "^notes_off loss: {}",
        //     notes_off_after_bce_loss
        //         .clone()
        //         .into_scalar::<f32>()
        //         .to_f32()
        // );
        // nll loss
        // TODO: possibly divide instr_loss by log(instr_classes) to somewhat normalize the loss
        let instr_target_null = targets_instruments.clone().narrow(2, 0, 1).mean();
        let instrument_loss = loss::categorical::nll_loss(instruments, targets_instruments);
        // log::info!(
        //     "^instr loss: {}; null target mean: {}",
        //     instrument_loss.clone().into_scalar::<f32>().to_f32(),
        //     instr_target_null.into_scalar::<f32>().to_f32()
        // );
        // TODO: get acc
        // log::info!("losses: notes-on: {}, notes-off: {}, instr: {}",
        //     notes_on_bce_loss.clone().into_scalar().to_f32(),
        //     notes_off_after_bce_loss.clone().into_scalar().to_f32(),
        //     instrument_loss.clone().into_scalar().to_f32(),
        // );

        // total loss
        let loss: Tensor<1> = notes_on_bce_loss.clone() * 0.
            + notes_off_after_bce_loss.clone() * 0.
            + instrument_loss.clone()
            + (kl_loss.clone()) * 0.;
        san(&loss);

        (
            RegressionOutputVae {
                loss,
                kl_loss: kl_loss.set_require_grad(false).detach(),
                notes_on_loss: notes_on_bce_loss.set_require_grad(false).detach(),
                notes_off_loss: notes_off_after_bce_loss.set_require_grad(false).detach(),
                instruments_loss: instrument_loss.set_require_grad(false).detach(),
                notes_on_acc,
                notes_off_acc,
                instruments_acc,
                codebook_perplexity: codebook_perplexity.set_require_grad(false).detach(),
            },
            output.encoder_caches,
            output.decoder_caches,
        )
    }
}

/// Simple regression output adapted for multiple metrics.
#[derive(derive_new::new)]
pub struct RegressionOutputVae {
    /// The loss.
    pub loss: Tensor<1>,
    pub kl_loss: Tensor<1>,
    pub notes_on_loss: Tensor<1>,
    pub notes_off_loss: Tensor<1>,
    pub instruments_loss: Tensor<1>,
    pub notes_on_acc: Tensor<1>,
    pub notes_off_acc: Tensor<1>,
    pub instruments_acc: Tensor<1>,
    /// Perplexity of the batch-averaged codebook assignment (usage diagnostic).
    pub codebook_perplexity: Tensor<1>,
    // /// The targets.
    // pub targets: Tensor<3>,
}
