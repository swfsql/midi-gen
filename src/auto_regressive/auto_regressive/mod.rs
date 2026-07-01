use crate::auto_encoder::clock::{ClockConfig, cat_clock2, cat_clock3};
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

    /// Number of [`Mamba2Block`].
    pub n_layer: usize,

    /// Configuration for each [`Mamba2Block`].
    pub mamba_block: Mamba3Config,

    /// Synthetic positional clock fed to the AR input (the per-channel `z`). Adds
    /// [`ClockConfig::dim`] columns to `in_proj` when enabled. **Independent** of the
    /// AE clock — `{AE on, AR off}` and `{AE off, AR on}` are both valid (the AR always
    /// passes the tick index to the AE encoder; whether the AE uses it is the AE's knob).
    #[config(default = "ClockConfig::new()")]
    pub clock: ClockConfig,
}

#[derive(Module, Debug)]
pub struct AutoRegressive {
    pub in_proj: Linear,
    pub layers: Layers<Mamba3>,
    pub norm_f: burn::nn::RmsNorm,
    pub early_out_proj: Linear,
}

/// Per-(batch, tick, channel) soft cross-entropy of the per-channel code categorical
/// against the AE's soft assignment `probs` — the un-reduced building block of the
/// Regime-B AR loss. One categorical per channel over `codebook_size`; vectorized over
/// the whole output (no per-channel loop). Reused to log an active/transition-only
/// accuracy from the same numbers the loss is built on.
///
/// # Shapes
///   - logits `[batch_size, sequence,`  [`InnerConfig::early_output_dim`] ] (`16 * codebook_size`)
///   - target_probs `[batch_size, sequence,`  [`InnerConfig::early_output_dim`] ]
///   - Output ce `[batch_size, sequence, 16]`
pub fn codebook_ce_per_channel(
    logits: Tensor<3>,
    target_probs: Tensor<3>,
    io_config: &InnerConfig,
) -> Tensor<3> {
    let [b, s, early] = logits.dims();
    let k = io_config.codebook_size;
    assert_eq!(early, 16 * k);
    assert_eq!([b, s, early], target_probs.dims());

    // [b, s, 16*K] -> [b, s, 16, K]: one categorical per channel, normalized over K.
    let logits = logits.reshape([b, s, 16, k]);
    let target_probs = target_probs.reshape([b, s, 16, k]);
    let log_probs = burn::tensor::activation::log_softmax(logits, 3);

    // cross-entropy per (batch, tick, channel): [b, s, 16].
    -(target_probs * log_probs).sum_dim(3).squeeze_dim::<3>(3)
}

/// Reduce a per-(batch, tick, channel) tensor to a scalar: a **weighted** mean
/// (`Σ w·x / Σ w`) when `weight` is given (e.g. up-weighting active / transition
/// channel-ticks; see `MiniEpoch::patch_range_ar_weights`), else a plain mean. A
/// uniform weight reproduces the plain mean, so the scale stays comparable across
/// weightings.
///
/// # Shapes
///   - x `[batch_size, sequence, 16]`, weight `Some([batch_size, sequence, 16])` / `None`
///   - Output `[1]`
pub fn weighted_mean(x: Tensor<3>, weight: Option<Tensor<3>>) -> Tensor<1> {
    match weight {
        Some(w) => {
            assert_eq!(x.dims(), w.dims());
            let dtype = w.dtype();
            (x * w.clone()).sum() / (w.sum() + burn_mamba::utils::div_eps(dtype))
        }
        None => {
            let [b, s, c] = x.dims();
            x.sum() / (b * s * c) as f32
        }
    }
}

/// Soft-target cross-entropy AR loss (the Regime-B objective): the weighted mean of
/// the per-channel cross-entropy. Minimizing it is equivalent (up to the constant
/// target entropy) to minimizing `KL(probs_target ‖ softmax(logits))`.
pub fn codebook_ce_loss(
    logits: Tensor<3>,
    target_probs: Tensor<3>,
    weight: Option<Tensor<3>>,
    io_config: &InnerConfig,
) -> Tensor<1> {
    weighted_mean(
        codebook_ce_per_channel(logits, target_probs, io_config),
        weight,
    )
}

impl AutoRegressiveConfig {
    /// Returns the initialized model.
    pub fn init(&self, device: &Device) -> AutoRegressive {
        let layers =
            LayersBuilder::<Mamba3Config>::new(self.n_layer, self.mamba_block.clone()).init(device);
        let d_model = self.mamba_block.d_model;

        AutoRegressive {
            // The clock (when enabled) is concatenated onto the AR input, so the
            // in-projection reads `io_dim + clock.dim()` features.
            in_proj: LinearConfig::new(self.inner_io.io_dim() + self.clock.dim(), d_model)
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
    /// # Shapes
    ///   - Input x `[batch_size, sequence,`  [`InnerConfig::io_dim`] ]
    ///   - Output.0 early_y `[batch_size, sequence,`  [`InnerConfig::early_output_dim`] ]
    pub fn forward_with_caches(
        &self,
        x: Tensor<3>,
        // Optional AR positional clock `[1, seq, 2K]`, concatenated onto the input.
        clock: Option<Tensor<3>>,
        caches: Mamba3Caches,
    ) -> (Tensor<3>, Mamba3Caches) {
        let x = self.in_proj.forward(cat_clock3(x, &clock));

        let (x, caches) =
            self.layers
                .forward(x, Some(caches), Mamba3SsdPath::SerialRecalculated(None));
        let x = self.norm_f.forward(x);

        let early_output = self.early_out_proj.forward(x);
        (early_output, caches)
    }

    /// # Shapes
    ///   - Output.0 early_y `[batch_size,`  [`InnerConfig::early_output_dim`] ]
    pub fn step(
        &self,
        x: Tensor<2>,
        // Optional AR positional clock `[1, 2K]`/`[b, 2K]` for this single tick.
        clock: Option<Tensor<2>>,
        caches: Mamba3Caches,
        index: &mut usize,
        indexes: &mut Vec<usize>,
    ) -> (Tensor<2>, Mamba3Caches) {
        let x = cat_clock2(x, &clock).unsqueeze();

        let x = self.in_proj.forward(x);

        let (x, caches) = self
            .layers
            .step(x, Some(caches), Some(index), Some(indexes));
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
    /// Returns the loss, the **detached** per-(batch, target-tick, channel)
    /// cross-entropy (for the active/transition-only accuracy logged during training),
    /// and the advanced caches.
    ///
    /// # Shapes
    ///   - inputs `[batch_size, sequence,`  [`InnerConfig::io_dim`] ] (latents `z`)
    ///   - target_probs `[batch_size, sequence,`  [`InnerConfig::early_output_dim`] ] (AE `probs`)
    ///   - Output.1 ce_per_channel `[batch_size, sequence - 1, 16]`
    pub fn forward_regression(
        &self,
        inputs: Tensor<3>,
        // Optional AR positional clock `[b, sequence, 2K]` (same length as `inputs`);
        // narrowed to the input ticks `0..T-1` alongside `inputs`.
        clock: Option<Tensor<3>>,
        target_probs: Tensor<3>,
        weight: Option<Tensor<3>>,
        caches: Mamba3Caches,
        io_config: InnerConfig,
    ) -> (RegressionOutput2, Tensor<3>, Mamba3Caches) {
        let [batch, sequence, _io_dim] = inputs.dims();
        assert!(sequence > 1);
        let sequence_narrow = sequence - 1;
        // input: z at ticks 0..T-1; target: code distribution at the next tick 1..T.
        // `weight` (if any) is already laid out for the target ticks 1..T → [b, T-1, 16].
        let inputs_narrow = inputs.narrow(1, 0, sequence_narrow);
        let clock_narrow = clock.map(|c| c.narrow(1, 0, sequence_narrow));
        let targets_narrow = target_probs.narrow(1, 1, sequence_narrow);

        let early_output_dim = io_config.early_output_dim();
        let (early_output, caches) = self.forward_with_caches(inputs_narrow, clock_narrow, caches);
        assert_eq!(
            [batch, sequence_narrow, early_output_dim],
            early_output.dims()
        );

        // per-(batch, tick, channel) CE; reduced for the loss, and also returned
        // returned on the INNER backend (this fn is autodiff-only — training), so the caller's
        // logging reductions run off the autodiff device; `loss` keeps the autodiff clone.
        let ce_per_channel = codebook_ce_per_channel(early_output, targets_narrow, &io_config);
        let loss = weighted_mean(ce_per_channel.clone(), weight);

        (
            RegressionOutput2::new(loss),
            ce_per_channel.inner(),
            caches,
        )
    }
}

#[cfg(test)]
mod tests;
