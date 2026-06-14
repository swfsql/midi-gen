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

/// Soft-target cross-entropy of the per-channel code categorical against the AE's
/// soft assignment `probs` — the Regime-B AR loss. One categorical per channel over
/// `codebook_size`; minimizing it is equivalent (up to the constant target entropy)
/// to minimizing `KL(probs_target ‖ softmax(logits))`. Vectorized over the whole
/// output (no per-channel loop).
///
/// `weight` is an optional per-(batch, tick, channel) loss weight (e.g. up-weighting
/// active / transition channel-ticks; see `MiniEpoch::patch_range_ar_weights`). When
/// present the loss is a **weighted** mean (`Σ w·ce / Σ w`), so a uniform weight
/// reproduces the plain mean and the loss scale stays comparable across weightings.
///
/// # Shapes
///   - logits `[batch_size, sequence,`  [`InnerConfig::early_output_dim`] ] (`16 * codebook_size`)
///   - target_probs `[batch_size, sequence,`  [`InnerConfig::early_output_dim`] ]
///   - weight `Some([batch_size, sequence, 16])` / `None`
///   - Output loss `[1]`
pub fn codebook_ce_loss(
    logits: Tensor<3>,
    target_probs: Tensor<3>,
    weight: Option<Tensor<3>>,
    io_config: &InnerConfig,
) -> Tensor<1> {
    let [b, s, early] = logits.dims();
    let k = io_config.codebook_size;
    assert_eq!(early, 16 * k);
    assert_eq!([b, s, early], target_probs.dims());

    // [b, s, 16*K] -> [b, s, 16, K]: one categorical per channel, normalized over K.
    let logits = logits.reshape([b, s, 16, k]);
    let target_probs = target_probs.reshape([b, s, 16, k]);
    let log_probs = burn::tensor::activation::log_softmax(logits, 3);

    // cross-entropy per (batch, tick, channel): [b, s, 16].
    let ce = -(target_probs * log_probs).sum_dim(3).squeeze_dim::<3>(3);
    match weight {
        Some(w) => {
            assert_eq!([b, s, 16], w.dims());
            let dtype = w.dtype();
            (ce * w.clone()).sum() / (w.sum() + burn_mamba::utils::div_eps(dtype))
        }
        None => ce.sum() / (b * s * 16) as f32,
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
    /// Teacher-forced next-tick prediction. `inputs` are the continuous latents `z`
    /// (the AR's input language); `target_probs` are the AE's soft code distributions
    /// for the *same* ticks. The next-tick shift pairs `z[0..T-1]` (input) with
    /// `probs[1..T]` (target), and the loss is the per-channel soft cross-entropy.
    ///
    /// # Shapes
    ///   - inputs `[batch_size, sequence,`  [`InnerConfig::io_dim`] ] (latents `z`)
    ///   - target_probs `[batch_size, sequence,`  [`InnerConfig::early_output_dim`] ] (AE `probs`)
    pub fn forward_regression(
        &self,
        inputs: Tensor<3>,
        target_probs: Tensor<3>,
        weight: Option<Tensor<3>>,
        caches: Mamba3Caches,
        io_config: InnerConfig,
        chunk_size: Option<usize>,
    ) -> (RegressionOutput2, Mamba3Caches) {
        let [batch, sequence, _io_dim] = inputs.dims();
        assert!(sequence > 1);
        let sequence_narrow = sequence - 1;
        // input: z at ticks 0..T-1; target: code distribution at the next tick 1..T.
        // `weight` (if any) is already laid out for the target ticks 1..T → [b, T-1, 16].
        let inputs_narrow = inputs.narrow(1, 0, sequence_narrow);
        let targets_narrow = target_probs.narrow(1, 1, sequence_narrow);

        let early_output_dim = io_config.early_output_dim();
        let (early_output, caches) = self.forward_with_caches(inputs_narrow, caches, chunk_size);
        assert_eq!(
            [batch, sequence_narrow, early_output_dim],
            early_output.dims()
        );

        let loss = codebook_ce_loss(early_output, targets_narrow, weight, &io_config);

        (RegressionOutput2::new(loss), caches)
    }
}
