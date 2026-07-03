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

    /// Output-rim factorization — the **lane-shared code alphabet** (the AR analogue of
    /// the AE's `key_factor_dim`): with `Some(d_c)`, `early_out_proj` emits 16 per-channel
    /// *queries* of width `d_c` and a single shared readout scores every channel against
    /// ONE code alphabet, `logits[ch, c] = q_ch · E'_c + b_c` — every occurrence of code
    /// `c` in ANY lane trains the same `E'_c` (all 16 channels predict over the literally
    /// same AE codebook, so the alphabet is channel-invariant by construction). `None` =
    /// dense (the pre-factorization layout). NOT record-compatible across the switch.
    #[config(default = "None")]
    pub code_factor_dim: Option<usize>,

    /// Input-rim analogue: with `Some(d_z)`, one shared bias-free
    /// `Linear(latents_per_channel → d_z)` embeds every channel slot's `z` before
    /// `in_proj` (each slot is a convex combo of the SAME codebook, so the input
    /// alphabet is identical across channels; `d_z = latents_per_channel` is pure
    /// sharing, no bottleneck). `None` = dense.
    #[config(default = "None")]
    pub latent_factor_dim: Option<usize>,

    /// Tie the shared code readout to the AE codebook itself: training overwrites
    /// `code_unembed`'s weight with `codebookᵀ` and **freezes** it (per-code bias stays
    /// trainable), so the AR predicts a per-channel *direction in z-space* scored against
    /// the true code geometry — the same parametrization family as its soft target
    /// (for the unit-norm codebook, `softmax(−‖z−e_c‖²/τ) = softmax((2/τ)·z·e_c + const)`).
    /// Requires `code_factor_dim == Some(latents_per_channel)` (the codebook vector
    /// width); `ar_launch` sources it that way automatically.
    #[config(default = false)]
    pub tie_code_unembed: bool,
}

impl AutoRegressiveConfig {
    /// Width `in_proj` reads (before the clock columns): `16·d_z` when the input rim is
    /// factorized, else the dense [`InnerConfig::io_dim`].
    pub fn in_width(&self) -> usize {
        16 * self
            .latent_factor_dim
            .unwrap_or(self.inner_io.latents_per_channel)
    }

    /// Width `early_out_proj` emits: `16·d_c` (per-channel queries) when the output rim
    /// is factorized, else the dense [`InnerConfig::early_output_dim`].
    pub fn early_width(&self) -> usize {
        16 * self.code_factor_dim.unwrap_or(self.inner_io.codebook_size)
    }
}

#[derive(Module, Debug)]
pub struct AutoRegressive {
    /// Optional shared latent embedding, one `Linear(latents_per_channel → d_z)` applied
    /// per channel slot. Present when [`AutoRegressiveConfig::latent_factor_dim`] is set.
    pub latent_embed: Option<Linear>,
    pub in_proj: Linear,
    pub layers: Layers<Mamba3>,
    pub norm_f: burn::nn::RmsNorm,
    pub early_out_proj: Linear,
    /// Optional shared code readout `E'` (+ per-code bias): `logits[ch, c] = q_ch·E'_c
    /// + b_c`, learned once from all channels' data. Present when
    /// [`AutoRegressiveConfig::code_factor_dim`] is set; its weight is overwritten with
    /// the frozen AE codebook when [`AutoRegressiveConfig::tie_code_unembed`] is on.
    pub code_unembed: Option<Linear>,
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
        let lpc = self.inner_io.latents_per_channel;
        let k = self.inner_io.codebook_size;

        // Optional shared input alphabet (see `latent_factor_dim`): one embedding reads
        // every channel slot's `z`.
        let latent_embed = self.latent_factor_dim.map(|d_z| {
            assert!(d_z >= 1, "latent_factor_dim must be ≥ 1");
            LinearConfig::new(lpc, d_z).with_bias(false).init(device)
        });
        // Optional shared code readout (see `code_factor_dim`): `early_out_proj` emits
        // per-channel queries; one alphabet scores all channels.
        let code_unembed = self.code_factor_dim.map(|d_c| {
            assert!(
                (1..k).contains(&d_c),
                "code_factor_dim must compress the code alphabet (1 ≤ d_c < codebook_size = {k})"
            );
            LinearConfig::new(d_c, k).with_bias(true).init(device)
        });
        if self.tie_code_unembed {
            assert_eq!(
                Some(lpc),
                self.code_factor_dim,
                "tie_code_unembed scores queries against the AE codebook vectors, so \
                 code_factor_dim must equal latents_per_channel (the codebook width)"
            );
        }

        AutoRegressive {
            latent_embed,
            // The clock (when enabled) is concatenated onto the AR input, so the
            // in-projection reads `in_width + clock.dim()` features (in_width ==
            // io_dim when the input rim is dense).
            in_proj: LinearConfig::new(self.in_width() + self.clock.dim(), d_model)
                .with_bias(true)
                .init(device),
            layers,
            norm_f: burn::nn::RmsNormConfig::new(d_model).init(device),
            early_out_proj: LinearConfig::new(d_model, self.early_width())
                .with_bias(true)
                .init(device),
            code_unembed,
        }
    }
}

impl AutoRegressive {
    /// Embed each channel slot's latent `z` through the shared alphabet (identity when
    /// the input rim is dense — see [`AutoRegressiveConfig::latent_factor_dim`]):
    /// `[.., 16·latents_per_channel]` → `[.., 16·d_z]`. Runs before the clock concat.
    pub(crate) fn embed_latents3(&self, x: Tensor<3>) -> Tensor<3> {
        let Some(embed) = &self.latent_embed else {
            return x;
        };
        let [b, s, width] = x.dims();
        let [lpc, d_z] = embed.weight.dims();
        assert_eq!(width, 16 * lpc);
        // shared alphabet: the same embedding reads every channel slot's z.
        embed
            .forward(x.reshape([b, s, 16, lpc]))
            .reshape([b, s, 16 * d_z])
    }

    /// Rank-2 (single-tick) variant of [`Self::embed_latents3`].
    pub(crate) fn embed_latents2(&self, x: Tensor<2>) -> Tensor<2> {
        if self.latent_embed.is_none() {
            return x;
        }
        self.embed_latents3(x.unsqueeze_dim(1)).squeeze_dim(1)
    }

    /// Expand the per-channel queries into full per-channel code logits through the
    /// shared readout (identity when the output rim is dense): `[.., 16·d_c]` →
    /// `[.., 16·codebook_size]` with `logits[ch, c] = q_ch · E'_c + b_c`.
    pub(crate) fn expand_codes3(&self, y: Tensor<3>) -> Tensor<3> {
        let Some(unembed) = &self.code_unembed else {
            return y;
        };
        let [b, s, width] = y.dims();
        let [d_c, k] = unembed.weight.dims();
        assert_eq!(width, 16 * d_c);
        // shared alphabet: the same readout scores every channel's query.
        unembed
            .forward(y.reshape([b, s, 16, d_c]))
            .reshape([b, s, 16 * k])
    }

    /// Rank-2 (single-tick) variant of [`Self::expand_codes3`].
    pub(crate) fn expand_codes2(&self, y: Tensor<2>) -> Tensor<2> {
        if self.code_unembed.is_none() {
            return y;
        }
        self.expand_codes3(y.unsqueeze_dim(1)).squeeze_dim(1)
    }

    /// Tie the shared code readout to the AE codebook (see
    /// [`AutoRegressiveConfig::tie_code_unembed`]): overwrite `code_unembed`'s weight
    /// with `codebookᵀ` as a **frozen** param (the per-code bias stays trainable).
    /// `codebook` may live on ANY device (train passes the plain inference-device AE
    /// tensor): it is re-created on the readout weight's own device via a host
    /// round-trip, because burn-dispatch panics on ops mixing autodiff *checkpointing
    /// strategies* — the train device is `.gradient_checkpointing()` (`Balanced`) and a
    /// `Tensor::from_inner` lift keeps the source's strategy (`None`), so a device-side
    /// move cannot work. One-time `[K, d_c]` copy at startup — negligible. Idempotent —
    /// the codebook is fixed for the run, so train re-applies this after every
    /// checkpoint load, guaranteeing the freeze survives record round-trips.
    ///
    /// # Shapes
    ///   - codebook `[codebook_size, latents_per_channel]` (the AE `Codebook::codebook`)
    pub fn tie_code_unembed(mut self, codebook: Tensor<2>) -> Self {
        let unembed = self
            .code_unembed
            .as_mut()
            .expect("tie_code_unembed requires the factored readout (code_factor_dim)");
        let [d_c, k] = unembed.weight.dims();
        assert_eq!([k, d_c], codebook.dims());
        let device = unembed.weight.device();
        let codebook = Tensor::<2>::from_data(codebook.into_data(), &device);
        // NOTE: `Param::from_tensor` unconditionally re-enables grad tracking
        // (`value.require_grad()`), so the freeze must be applied on the Param itself.
        unembed.weight = burn::module::Param::from_tensor(codebook.transpose()).no_grad();
        self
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
        // Shared-alphabet rims (no-ops when dense): embed the channel slots before the
        // clock concat; expand the per-channel queries back to full code logits.
        let x = self.in_proj.forward(cat_clock3(self.embed_latents3(x), &clock));

        let (x, caches) =
            self.layers
                .forward(x, Some(caches), Mamba3SsdPath::SerialRecalculated(None));
        let x = self.norm_f.forward(x);

        let early_output = self.expand_codes3(self.early_out_proj.forward(x));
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
        let x = cat_clock2(self.embed_latents2(x), &clock).unsqueeze();

        let x = self.in_proj.forward(x);

        let (x, caches) = self
            .layers
            .step(x, Some(caches), Some(index), Some(indexes));
        let x = self.norm_f.forward(x);

        let early_output = self.expand_codes2(self.early_out_proj.forward(x));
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
