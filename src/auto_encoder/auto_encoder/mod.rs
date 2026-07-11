use crate::auto_encoder::clock::{ClockConfig, cat_clock2, cat_clock3};
use crate::auto_encoder::data::OuterConfig;
use crate::loss;
use crate::utils::sanity::sanity as san;
use burn::module::{Initializer, Module, Param};
use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::DType;
use burn_mamba::modules::LayersBuilder;
use burn_mamba::prelude::*;
use burn_mamba::utils::div_eps;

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

    /// Synthetic positional clock fed to the encoder input and the decoder's `z`
    /// input (bypassing the codebook). Adds [`ClockConfig::dim`] columns to both
    /// in-projections when enabled; default-disabled ⇒ identical to a no-clock build.
    #[config(default = "ClockConfig::new()")]
    pub clock: ClockConfig,

    /// Note-on polyphony fingers (see [`OuterConfig::note_on_fingers`]). Carried here
    /// only so the decoder's silence gate ([`DecoderConfig::silence_gate`]) can build a
    /// per-finger gate mapped onto the output layout; unused otherwise.
    #[config(default = 8)]
    pub note_on_fingers: usize,

    /// Instrument classification bins (see [`OuterConfig::instrument_bins`]). The
    /// decoder's silence gate leaves this output tail **ungated** (the instrument
    /// persists through within-song rests); unused otherwise.
    #[config(
        default = "1 + crate::auto_encoder::instruments::NON_DRUM_PROGRAMS.len() + crate::auto_encoder::instruments::DRUM_PROGRAMS.len()"
    )]
    pub instrument_bins: usize,

    /// Stack-bit width (see [`OuterConfig::stack_width`], always `1`). Carried here so the
    /// decoder's silence gate can leave this output tail **ungated** (the stack bit is a
    /// per-tick clock-freeze flag, not a per-finger note); it sits after the instrument
    /// tail in the io layout. Unused otherwise.
    #[config(default = 1)]
    pub stack_bins: usize,

    /// **Factorized key heads — a shared key alphabet across fingers.** When `Some(d_k)`,
    /// the per-finger 128-key blocks stop being independent dense columns of the encoder
    /// `in_proj` / rows of the decoder `out_proj` (which learn "key k" once *per finger*,
    /// each from ~1/fingers of the data — the starved (finger, key) cells at every
    /// MovingHand band edge are exactly the frontier's cold onsets) and instead route
    /// through **one key embedding shared by all fingers**:
    ///
    /// - encoder input: each finger's 128 key channels are compressed to `d_k` via a
    ///   shared bias-free `Linear(keys → d_k)` (`E`), so "finger f holds key k" injects
    ///   the same pitch vector regardless of `f`, and the Phase-B uniform
    ///   "position unknown" becomes `mean(E)` — one well-defined point. The per-finger
    ///   `rest` bin stays dense (no starvation: every finger's gate gets gradient every
    ///   tick), as do the restrike/instrument/stack tails.
    /// - decoder output: `out_proj` emits per finger `[rest | query (d_k)]` and the key
    ///   logits are read out as `logits[f, k] = q_f · E'_k + b_k` via a shared
    ///   `Linear(d_k → keys)` — every strike of key `k` by *any* finger trains the same
    ///   `E'_k`, so pitch structure is learned at ~fingers× the sample rate and a
    ///   never-seen (finger, key) combination gets a calibrated logit from a well-trained
    ///   `E'_k` dotted with a well-trained per-finger query.
    ///
    /// Encoder-side and decoder-side alphabets are separate (untied) parameters. The io
    /// contract, losses, sampling and cleaning are untouched — the factorization lives
    /// entirely inside the encoder/decoder projections (the memoryless rim; no SSM/state
    /// change). `None` disables (byte-identical dense projections).
    #[config(default = "None")]
    pub key_factor_dim: Option<usize>,
}

impl CommonConfig {
    /// Per-finger note-on class count (`1 rest + keys`, canonically 129), recovered from
    /// the io layout — `note_on_bins` is not stored here (same recovery the decoder's
    /// silence gate uses).
    pub fn note_on_bins(&self) -> usize {
        (self.input_dim - self.note_on_fingers - self.instrument_bins - self.stack_bins)
            / self.note_on_fingers.max(1)
    }

    /// The io width as seen by the encoder `in_proj` / emitted by the decoder `out_proj`:
    /// per finger `1 (rest) + d_k` instead of `1 + keys` when the key heads are
    /// factorized (see [`Self::key_factor_dim`]); the restrike/instrument/stack tails are
    /// unchanged. Identity (`input_dim`) when factorization is off.
    pub fn factored_io_dim(&self) -> usize {
        match self.key_factor_dim {
            Some(d_k) => {
                let keys = self.note_on_bins() - 1;
                assert!(
                    d_k >= 1 && d_k < keys,
                    "key_factor_dim must compress the key alphabet (1 ≤ d_k < keys = {keys})",
                );
                self.input_dim - self.note_on_fingers * (keys - d_k)
            }
            None => self.input_dim,
        }
    }

    /// Layout-consistency guard for the key factorization: the finger/instrument/stack
    /// counts carried here must exactly tile [`Self::input_dim`] (the same invariant the
    /// decoder's silence gate asserts).
    fn assert_key_factor_layout(&self) {
        let bins = self.note_on_bins();
        assert_eq!(
            self.note_on_fingers * bins
                + self.note_on_fingers
                + self.instrument_bins
                + self.stack_bins,
            self.input_dim,
            "key factorization: note_on_fingers/instrument_bins/stack_bins on CommonConfig must match the io layout",
        );
    }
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

    /// Use `MultiGate` residuals (gated multi-stream) instead of plain `Standard`
    /// residuals. Default `false` (Standard), matching the known-good `mnist-ae`
    /// reconstruction example. `MultiGate`'s near-closed `init_bias = -1` gates
    /// throttle every layer to ~¼ at init, which was the prime suspect for the AE
    /// failing to make `z` informative / used (latent collapse).
    #[config(default = false)]
    pub multi_gate_residual: bool,

    /// Completely bypass the temporal encoder: map each tick's input directly to
    /// its latent with a single per-position linear (`in_to_latent`), skipping the
    /// `in_proj`/Mamba stack/`latent` projection entirely. With this on, `ẑ_t` is a
    /// fixed linear map of input tick `t` alone (no carried SSM state). Combined
    /// with the codebook+decoder bypasses, the whole model collapses to a plain
    /// per-tick linear autoencoder `input → ẑ → recon`, the ultimate test that the
    /// loss/metric/data pipeline can learn a trivial copy at all. The optional
    /// `latent_norm` (per [`Self::normalize_latent`]) still applies. Default `false`.
    #[config(default = false)]
    pub bypass: bool,
}

#[derive(Config, Debug)]
pub struct CodebookConfig {
    pub common: CommonConfig,
    /// Number of entries in the codebook.
    pub codebook_size: usize,
    #[config(default = false)]
    pub is_unit_norm: bool,

    /// Completely bypass the soft-VQ bottleneck: the codebook returns the encoder
    /// latent `ẑ` unchanged (`z = ẑ`, gradient flows straight through), so the
    /// quantization/assignment does not gate the reconstruction at all. Used to
    /// isolate whether the bottleneck (vs. encoder/decoder) is what limits the AE.
    /// The soft assignment is still computed (for the perplexity/KL metrics) but
    /// not used for `z`. Default `false` (the VQ bottleneck is active).
    #[config(default = false)]
    pub bypass: bool,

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
    /// Use `MultiGate` residuals instead of plain `Standard` residuals. Default
    /// `false` (Standard), matching the known-good `mnist-ae`. See
    /// [`EncoderConfig::multi_gate_residual`].
    #[config(default = false)]
    pub multi_gate_residual: bool,
    /// Add a per-position `z → output` skip: a bias-free `Linear(latent_dim →
    /// input_dim)` whose output is added directly to the reconstruction, bypassing
    /// the temporal Mamba state. Gives the latent `z_t` a path to the logits that
    /// does *not* go through the carried SSM state, so the decoder cannot
    /// reconstruct a per-lane-constant attribute (e.g. the instrument) purely by
    /// integrating it into state and ignoring `z` — the cheapest loss reduction at
    /// every position is to make `z_t` informative, which back-props a strong
    /// gradient into the encoder. Matches the EnCodec-style codec bias (render tick
    /// `t` primarily from code `z_t`). Default `false`.
    ///
    /// The skip **excludes the positional clock**: `z_to_out` reads bare `z`
    /// (`latent_dim`, clock stripped), so the direct `z → output` path is
    /// position-agnostic — mirroring `step_infinite`'s zeroed clock. Feeding it the
    /// clock would let the skip key its output (e.g. a silence veto) off metrical
    /// phase instead of forcing `z_t` to carry the content. (Full [`Self::bypass`]
    /// keeps the clock, since there `z_to_out` *is* the whole decoder.)
    #[config(default = false)]
    pub z_skip: bool,

    /// Completely bypass the temporal decoder: reconstruct each tick directly from
    /// its latent with a single per-position linear (`z_to_out`), skipping the
    /// `z_in_proj`/Mamba stack/`out_proj` entirely. This removes *all* carried SSM
    /// state from the decode path, so the reconstruction at tick `t` is a fixed
    /// linear map of `z_t` alone — isolating "is `z_t` informative?" (the encoder's
    /// job) from "does the decoder use `z_t`?". Forces `z_to_out` to exist
    /// regardless of [`Self::z_skip`]. Default `false`.
    #[config(default = false)]
    pub bypass: bool,

    /// Add an independent **silence gate** on the temporal decoder path: a per-finger
    /// `sigmoid(Linear(latent_dim → note_on_fingers))` (clock-free, bare `z`) that
    /// multiplies the temporal output `out_proj(mamba(...))` *before* the additive
    /// `z_skip` is added — so the reconstruction is
    /// `recon = g(z) ⊙ out_proj(temporal) + z_to_out(z)`. The gate lets `z` *suppress*
    /// temporal hallucination during rests (a true veto: `g→0` ⇒ `recon = z_to_out(z)`,
    /// whose `rest` logits then win), while the always-on additive skip keeps forcing
    /// `z` to carry per-key content (so the gate doesn't let `z` off the content hook).
    /// The per-finger gate is broadcast over each finger's key bins + its restrike bit;
    /// the instrument tail is **left ungated** (`g=1`) since the instrument persists
    /// through within-song rests. The gate is **init-open** (large positive bias ⇒
    /// `g≈1`), so initial behavior ≈ the no-gate `temporal + skip` and training learns
    /// to *close* it on silence. Independent of [`Self::z_skip`] (though they pair
    /// naturally); ignored under [`Self::bypass`] (no temporal path to gate). Default
    /// `false`.
    #[config(default = false)]
    pub silence_gate: bool,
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
    /// Optional per-position `input → latent` map (`input_dim → latent_dim`),
    /// present when [`EncoderConfig::bypass`] is set, used in place of the
    /// `in_proj`/Mamba/`latent` stack.
    pub in_to_latent: Option<Linear>,
    /// Optional **shared key embedding** `E: Linear(keys → d_k)` (bias-free, one matrix
    /// shared by all fingers): each finger's key channels are compressed through it
    /// before `in_proj` (or `in_to_latent`), so every key's pitch vector is learned once
    /// from all fingers' data. Present when [`CommonConfig::key_factor_dim`] is set.
    pub key_embed: Option<Linear>,
    /// Io layout the key embedding maps over (finger count / per-finger class count).
    /// Only meaningful when [`Self::key_embed`] is present.
    pub key_fingers: usize,
    pub key_note_on_bins: usize,
    /// Fully bypass the temporal encoder, reading `ẑ` from `in_to_latent(x)` alone.
    /// See [`EncoderConfig::bypass`].
    pub bypass: bool,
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

    /// Bypass the VQ bottleneck: return `ẑ` as `z`. See [`CodebookConfig::bypass`].
    pub bypass: bool,
}

#[derive(Module, Debug)]
pub struct Decoder {
    /// Projects each tick's latent `z` into the model width, `latent_dim → d_model`.
    pub z_in_proj: Linear,
    pub layers: Layers<Mamba3>,
    pub out_proj: Linear,
    /// Optional per-position `z → output` skip (`latent_dim → input_dim`, bias-free),
    /// added directly to the reconstruction, bypassing the temporal Mamba state.
    /// Present when [`DecoderConfig::z_skip`] or [`DecoderConfig::bypass`] is set.
    pub z_to_out: Option<Linear>,
    /// Optional per-finger **silence gate** (`latent_dim → note_on_fingers`, init-open)
    /// multiplying the temporal output before the `z_to_out` skip is added. Present when
    /// [`DecoderConfig::silence_gate`] is set (and not [`DecoderConfig::bypass`]). See
    /// [`DecoderConfig::silence_gate`] and [`Decoder::silence_gate_full3`].
    pub gate_proj: Option<Linear>,
    /// Optional **shared key readout** `Linear(d_k → keys)` (with per-key bias, one
    /// matrix shared by all fingers): `out_proj` emits per finger `[rest | query (d_k)]`
    /// and the key logits are expanded as `logits[f, k] = q_f · E'_k + b_k`, so every
    /// key's readout row is trained by all fingers' strikes. Present when
    /// [`CommonConfig::key_factor_dim`] is set. Untied from the encoder's `key_embed`.
    pub key_unembed: Option<Linear>,
    /// Output-layout sizes the silence gate broadcasts over and the key readout expands
    /// into (note-on fingers, classes-per-finger, instrument/stack tails). Consulted by
    /// [`Self::gate_proj`] and [`Self::key_unembed`].
    pub gate_fingers: usize,
    pub gate_note_on_bins: usize,
    pub gate_instrument_bins: usize,
    pub gate_stack_bins: usize,
    /// Fully bypass the temporal decoder, reading `recon` from `z_to_out(z)` alone.
    /// See [`DecoderConfig::bypass`].
    pub bypass: bool,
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
        // Optional shared key embedding (see `CommonConfig::key_factor_dim`): one
        // bias-free `Linear(keys → d_k)` applied to every finger's key block before the
        // in-projection. The per-finger rest bin and the tails stay dense.
        let key_embed = self.common.key_factor_dim.map(|d_k| {
            self.common.assert_key_factor_layout();
            LinearConfig::new(self.common.note_on_bins() - 1, d_k)
                .with_bias(false)
                .init(device)
        });
        // The clock (when enabled) is concatenated onto the encoder input, so the
        // in-projection reads `factored_io_dim + clock.dim()` features (factored ==
        // input_dim when the key factorization is off).
        let in_proj = LinearConfig::new(
            self.common.factored_io_dim() + self.common.clock.dim(),
            d_model,
        )
        .with_bias(true)
        .init(device);
        let residuals = if self.multi_gate_residual {
            ResidualsConfig::MultiGate {
                n_stream: 2,
                init_bias: -1.,
                per_virtual_layer: true,
            }
        } else {
            ResidualsConfig::Standard
        };
        let layers = LayersBuilder::<Mamba3Config>::new(self.n_layer, self.mamba_block.clone())
            .with_residuals(residuals)
            .with_ignore_last_residual(true) // z comes from the last layer's state
            .init(device);
        let latent = LinearConfig::new(d_model, self.common.latent_dim)
            .with_bias(true)
            .init(device);
        let latent_norm = self
            .normalize_latent
            .then(|| RmsNormConfig::new(self.common.latent_dim).init(device));
        let in_to_latent = self.bypass.then(|| {
            LinearConfig::new(
                self.common.factored_io_dim() + self.common.clock.dim(),
                self.common.latent_dim,
            )
            .with_bias(true)
            .init(device)
        });
        Encoder {
            in_proj,
            layers,
            latent,
            latent_norm,
            in_to_latent,
            key_embed,
            key_fingers: self.common.note_on_fingers,
            key_note_on_bins: if self.common.key_factor_dim.is_some() {
                self.common.note_on_bins()
            } else {
                0
            },
            bypass: self.bypass,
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
            bypass: self.bypass,
        }
    }
}

impl DecoderConfig {
    /// Returns the initialized model.
    pub fn init(&self, device: &Device) -> Decoder {
        let d_model = self.mamba_block.d_model;
        // The clock (when enabled) is concatenated onto the decoder's `z` input
        // (bypassing the codebook), so the in-projection reads `latent_dim + clock.dim()`.
        let z_in_proj = LinearConfig::new(self.common.latent_dim + self.common.clock.dim(), d_model)
            .with_bias(true)
            .init(device);
        let residuals = if self.multi_gate_residual {
            ResidualsConfig::MultiGate {
                n_stream: 4,
                init_bias: -1.,
                per_virtual_layer: true,
            }
        } else {
            ResidualsConfig::Standard
        };
        let layers = LayersBuilder::<Mamba3Config>::new(self.n_layer, self.mamba_block.clone())
            .with_residuals(residuals)
            .init(device);
        // Optional shared key readout (see `CommonConfig::key_factor_dim`): `out_proj`
        // then emits the factored width (per finger `[rest | query (d_k)]`) and the key
        // logits are expanded through one shared `Linear(d_k → keys)` (per-key bias).
        let key_unembed = self.common.key_factor_dim.map(|d_k| {
            self.common.assert_key_factor_layout();
            LinearConfig::new(d_k, self.common.note_on_bins() - 1)
                .with_bias(true)
                .init(device)
        });
        let out_proj = LinearConfig::new(d_model, self.common.factored_io_dim())
            .with_bias(true)
            .init(device);
        // `bypass` reconstructs from `z_to_out(z)` alone, so it needs the skip too.
        // The `z_skip` path is **clock-free** (bare `latent_dim`): a position-agnostic
        // direct `z → output` path (see `DecoderConfig::z_skip`). Full `bypass` instead
        // IS the whole decoder, so it keeps the clock to retain positional info.
        let z_to_out = (self.z_skip || self.bypass).then(|| {
            let in_dim = if self.bypass {
                self.common.latent_dim + self.common.clock.dim()
            } else {
                self.common.latent_dim
            };
            LinearConfig::new(in_dim, self.common.input_dim)
                .with_bias(false)
                .init(device)
        });
        // Output layout the silence gate broadcasts over: note-on is `fingers * bins`,
        // restrike is `fingers`, then the ungated tails (instrument + stack bit).
        let gate_fingers = self.common.note_on_fingers;
        let gate_instrument_bins = self.common.instrument_bins;
        let gate_stack_bins = self.common.stack_bins;
        let gate_note_on_bins = (self.common.input_dim
            - gate_fingers
            - gate_instrument_bins
            - gate_stack_bins)
            / gate_fingers.max(1);
        // Independent per-finger silence gate on the temporal path (clock-free). Ignored
        // under `bypass` (there is no temporal path to gate). Init-open: the bias is set
        // to a large positive constant so `sigmoid ≈ 1` and the initial reconstruction
        // matches the no-gate `temporal + skip`; training learns to CLOSE it on silence.
        let gate_proj = (self.silence_gate && !self.bypass).then(|| {
            assert_eq!(
                gate_fingers * gate_note_on_bins
                    + gate_fingers
                    + gate_instrument_bins
                    + gate_stack_bins,
                self.common.input_dim,
                "silence gate: note_on_fingers/instrument_bins/stack_bins on CommonConfig must match the io layout",
            );
            const GATE_OPEN_BIAS: f32 = 4.0; // sigmoid(4) ≈ 0.982
            let mut lin = LinearConfig::new(self.common.latent_dim, gate_fingers)
                .with_bias(true)
                .init(device);
            let bias = Tensor::<1>::ones([gate_fingers], device).mul_scalar(GATE_OPEN_BIAS);
            lin.bias = Some(Param::from_tensor(bias));
            lin
        });
        Decoder {
            z_in_proj,
            layers,
            out_proj,
            z_to_out,
            key_unembed,
            gate_proj,
            gate_fingers,
            gate_note_on_bins,
            gate_instrument_bins,
            gate_stack_bins,
            bypass: self.bypass,
        }
    }
}

pub struct Output {
    /// Reconstructed input tensor.
    ///
    /// Shape: `[batch_size, sequence, input_dim]`.
    pub reconstructed: Tensor<3>,
    /// Soft assignment probabilities, **per tick**.
    ///
    /// Shape: `[batch_size, sequence, codebook_size]`.
    pub probabilities: Tensor<3>,
    /// Quantized latent representation, **per tick**.
    ///
    /// Shape: `[batch_size, sequence, latent_dim]`.
    pub z: Tensor<3>,
    pub encoder_caches: Mamba3Caches,
    pub decoder_caches: Mamba3Caches,
}

impl SoftVqVaeModel {
    pub fn forward_with_caches(
        &self,
        x: Tensor<3>,
        // Optional positional clock `[1, seq, 2K]` (see [`crate::auto_encoder::clock`]).
        // Concatenated onto the encoder input AND the decoder's `z` input, but NOT into
        // the codebook — so it conditions both halves while bypassing the bottleneck.
        clock: Option<Tensor<3>>,
        encoder_caches: Mamba3Caches,
        decoder_caches: Mamba3Caches,
    ) -> Output {
        // per-tick latent: one `z` per input timestep (no temporal compression).
        let (z_hat, encoder_caches) =
            self.encoder.forward_with_caches(cat_clock3(x, &clock), encoder_caches);

        // codebook (per tick) — the clock is NOT part of `z_hat`, so it never enters here.
        let (probabilities, z) = self.codebook.forward(z_hat);

        // decode (per tick): the clock rejoins on the decoder's `z` input, bypassing the VQ.
        let (reconstructed, decoder_caches) =
            self.decoder
                .forward_with_caches(cat_clock3(z.clone(), &clock), decoder_caches);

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
    /// Compress each finger's key block through the shared key embedding `E` (identity
    /// when factorization is off — see [`CommonConfig::key_factor_dim`]). Input is the
    /// full io tick (optionally clock-tailed): `[.., fingers·(1+keys) | tails]` →
    /// `[.., fingers·(1+d_k) | tails]`. The per-finger rest bin and everything after the
    /// note-on segment (restrike | instrument | stack | clock) pass through untouched.
    fn embed_keys3(&self, x: Tensor<3>) -> Tensor<3> {
        let Some(embed) = &self.key_embed else {
            return x;
        };
        let [b, seq, width] = x.dims();
        let f = self.key_fingers;
        let bins = self.key_note_on_bins;
        let keys = bins - 1;
        let [_keys, d_k] = embed.weight.dims();
        let note_on = x.clone().narrow(2, 0, f * bins).reshape([b, seq, f, bins]);
        let tail = x.narrow(2, f * bins, width - f * bins);
        let rest = note_on.clone().narrow(3, 0, 1); // per-finger rest bin, kept dense
        // shared alphabet: the same E embeds every finger's key content (one-hot onset,
        // Phase-B held key, or the uniform "unknown" → mean(E)).
        let emb = embed.forward(note_on.narrow(3, 1, keys)); // [b, seq, f, d_k]
        let head = Tensor::cat(vec![rest, emb], 3).reshape([b, seq, f * (1 + d_k)]);
        Tensor::cat(vec![head, tail], 2)
    }

    /// Rank-2 (single-tick) variant of [`Self::embed_keys3`].
    fn embed_keys2(&self, x: Tensor<2>) -> Tensor<2> {
        if self.key_embed.is_none() {
            return x;
        }
        self.embed_keys3(x.unsqueeze_dim(1)).squeeze_dim(1)
    }

    /// Returns:
    /// - ẑ: per-tick latent representation.
    ///
    /// # Shapes
    ///   - Input `[batch_size, sequence_len, input_dim]`.
    ///   - Output ẑ `[batch_size, sequence_len, latent_dim]`.
    pub fn forward_with_caches(
        &self,
        x: Tensor<3>,
        caches: Mamba3Caches,
    ) -> (Tensor<3>, Mamba3Caches) {
        san(&x);
        // Shared-key factorization (no-op when off) — before every input consumer,
        // including the bypass `in_to_latent`.
        let x = self.embed_keys3(x);
        let [batch_size, sequence_len, _input_dim] = x.dims();
        let [_input_dim, d_model] = self.in_proj.weight.dims();
        let [_d_model, latent_dim] = self.latent.weight.dims();

        // Full encoder bypass: map each input tick directly to its latent via the
        // per-position linear, skipping the in_proj/Mamba stack entirely. Caches
        // pass through untouched. The optional `latent_norm` still applies. See
        // `EncoderConfig::bypass`.
        if self.bypass {
            let proj = self
                .in_to_latent
                .as_ref()
                .expect("encoder bypass requires the in_to_latent linear");
            let mut z_hat = proj.forward(x);
            assert_eq!([batch_size, sequence_len, latent_dim], z_hat.dims());
            san(&z_hat);
            if let Some(latent_norm) = &self.latent_norm {
                z_hat = latent_norm.forward(z_hat);
                san(&z_hat);
            }
            return (z_hat, caches);
        }

        let x = self.in_proj.forward(x);
        assert_eq!([batch_size, sequence_len, d_model], x.dims());
        san(&x);

        let (x, caches) =
            self.layers
                .forward(x, Some(caches), Mamba3SsdPath::SerialRecalculated(None));
        san(&x);

        // per-tick latent: a `z` for every timestep (the SSM is causal, so `z_t`
        // summarizes `x_{≤t}`).
        let mut z_hat = self.latent.forward(x);
        assert_eq!([batch_size, sequence_len, latent_dim], z_hat.dims());
        san(&z_hat);
        // Optional RmsNorm just before the codebook: stable unit-RMS latent scale.
        // Skipped (per `EncoderConfig::normalize_latent`) to let `ẑ` be "more free".
        if let Some(latent_norm) = &self.latent_norm {
            z_hat = latent_norm.forward(z_hat);
            san(&z_hat);
        }
        (z_hat, caches)
    }

    /// Single-tick recurrent variant of [`Self::forward_with_caches`] using the
    /// Mamba `step` path (no chunk/parallel scan). The class-token cursors are
    /// unused here, so both index args are `None`.
    ///
    /// # Shapes
    ///   - Input `[batch_size, input_dim]`.
    ///   - Output ẑ `[batch_size, latent_dim]`.
    pub fn step(&self, x: Tensor<2>, caches: Mamba3Caches) -> (Tensor<2>, Mamba3Caches) {
        san(&x);
        // Shared-key factorization (no-op when off).
        let x = self.embed_keys2(x);
        let [batch_size, _input_dim] = x.dims();
        let [_d_model, latent_dim] = self.latent.weight.dims();

        // Full encoder bypass (see `EncoderConfig::bypass`): caches pass through.
        if self.bypass {
            let proj = self
                .in_to_latent
                .as_ref()
                .expect("encoder bypass requires the in_to_latent linear");
            let mut z_hat = proj.forward(x);
            assert_eq!([batch_size, latent_dim], z_hat.dims());
            san(&z_hat);
            if let Some(latent_norm) = &self.latent_norm {
                z_hat = latent_norm.forward(z_hat);
                san(&z_hat);
            }
            return (z_hat, caches);
        }

        let x = self.in_proj.forward(x);
        san(&x);

        let (x, caches) = self.layers.step(x, Some(caches), None, None);
        san(&x);

        let mut z_hat = self.latent.forward(x);
        assert_eq!([batch_size, latent_dim], z_hat.dims());
        san(&z_hat);
        if let Some(latent_norm) = &self.latent_norm {
            z_hat = latent_norm.forward(z_hat);
            san(&z_hat);
        }
        (z_hat, caches)
    }

    /// Constant-input fixed point of the encoder: the limit of [`Self::step`]'s
    /// ẑ as the same tick `x` is fed *forever* (via [`Layers::step_infinite`]).
    /// Takes and returns **no cache** — the limit forgets the starting state.
    /// Used by the synthetic phases' final "infinite-hold" tick.
    ///
    /// # Shapes
    ///   - Input `[batch_size, input_dim]`.
    ///   - Output ẑ `[batch_size, latent_dim]`.
    pub fn step_infinite(&self, x: Tensor<2>) -> Tensor<2> {
        san(&x);
        // Shared-key factorization (no-op when off).
        let x = self.embed_keys2(x);
        let [batch_size, _input_dim] = x.dims();
        let [_d_model, latent_dim] = self.latent.weight.dims();

        // Bypass: pointwise projection, state-independent → identical to `step`.
        if self.bypass {
            let proj = self
                .in_to_latent
                .as_ref()
                .expect("encoder bypass requires the in_to_latent linear");
            let mut z_hat = proj.forward(x);
            assert_eq!([batch_size, latent_dim], z_hat.dims());
            san(&z_hat);
            if let Some(latent_norm) = &self.latent_norm {
                z_hat = latent_norm.forward(z_hat);
                san(&z_hat);
            }
            return z_hat;
        }

        let x = self.in_proj.forward(x);
        san(&x);

        let x = self.layers.step_infinite(x);
        san(&x);

        let mut z_hat = self.latent.forward(x);
        assert_eq!([batch_size, latent_dim], z_hat.dims());
        san(&z_hat);
        if let Some(latent_norm) = &self.latent_norm {
            z_hat = latent_norm.forward(z_hat);
            san(&z_hat);
        }
        z_hat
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
    ///   - Input ẑ `[batch_size, sequence, latent_dim]`.
    ///   - Output.0 probs `[batch_size, sequence, codebook_size]`.
    ///   - Output.1 z `[batch_size, sequence, latent_dim]`.
    pub fn forward(&self, z_hat: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        let [b, seq, latent_dim] = z_hat.dims();
        let [codebook_size, _latent_dim] = self.codebook.dims();

        // When `bypass`, return `ẑ` unchanged (`z = ẑ`, grad flows straight through),
        // skipping the VQ bottleneck entirely; otherwise return the quantized latent.
        if self.bypass {
            let device = z_hat.device();
            return (
                Tensor::zeros([b, seq, codebook_size], &device),
                z_hat.clone(),
            );
        }

        assert_eq!(latent_dim, _latent_dim);
        // flatten the (batch, tick) pairs into independent rows for the assignment.
        let batch_size = b * seq;
        let z_hat = z_hat.reshape([batch_size, latent_dim]);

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
        let z_hat_e =
            z_hat_dist
                .unsqueeze_dim::<3>(1)
                .expand([batch_size, codebook_size, latent_dim]);
        let codebook_e = codebook_z.clone().unsqueeze_dim::<3>(0).expand([
            batch_size,
            codebook_size,
            latent_dim,
        ]);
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

        // restore the (batch, tick) split.
        let probs = probs.reshape([b, seq, codebook_size]);
        let z = z.reshape([b, seq, latent_dim]);
        (probs, z)
    }

    /// Reverse of the soft assignment: blend a code distribution back into a latent
    /// `z = probs · codebook_z`, using the *same* (L2-normalized when unit-norm)
    /// codebook the forward distances are computed against. The result is a convex
    /// combination of code directions, so it lies on the same manifold the decoder
    /// was trained on — used by the Regime-B AR to turn a predicted code categorical
    /// back into a decodable latent.
    ///
    /// # Shapes
    ///   - Input probs `[batch_size, sequence, codebook_size]`.
    ///   - Output z `[batch_size, sequence, latent_dim]`.
    pub fn dequantize(&self, probs: Tensor<3>) -> Tensor<3> {
        let [b, seq, codebook_size] = probs.dims();
        let codebook = self.codebook.val();
        let [cb_size, latent_dim] = codebook.dims();
        assert_eq!(codebook_size, cb_size);
        let dtype = codebook.dtype();
        let codebook_z = if self.is_unit_norm {
            l2_normalize_rows(codebook, dtype)
        } else {
            codebook
        };
        let z = probs.reshape([b * seq, codebook_size]).matmul(codebook_z);
        z.reshape([b, seq, latent_dim])
    }

    /// Single-tick variant of [`Self::forward`]. The codebook is stateless (no SSM),
    /// so this just wraps the rank-3 path with an implicit length-1 sequence.
    ///
    /// # Shapes
    ///   - Input ẑ `[batch_size, latent_dim]`.
    ///   - Output.0 probs `[batch_size, codebook_size]`.
    ///   - Output.1 z `[batch_size, latent_dim]`.
    pub fn step(&self, z_hat: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let (probs, z) = self.forward(z_hat.unsqueeze_dim::<3>(1));
        (probs.squeeze_dim(1), z.squeeze_dim(1))
    }
}

impl Decoder {
    /// Full io width of the reconstruction: `out_proj`'s width, plus the key expansion
    /// (`d_k → keys` per finger) when the key readout is factorized.
    fn io_dim(&self) -> usize {
        let [_d_model, out_dim] = self.out_proj.weight.dims();
        match &self.key_unembed {
            Some(unembed) => {
                let [d_k, keys] = unembed.weight.dims();
                out_dim + self.gate_fingers * (keys - d_k)
            }
            None => out_dim,
        }
    }

    /// Expand the factored `out_proj` output back to full io logits through the shared
    /// key readout (identity when factorization is off): per finger
    /// `[rest | query (d_k)]` → `[rest | keys]` with `logits[f, k] = q_f · E'_k + b_k`;
    /// the restrike/instrument/stack tail passes through untouched. Runs **before** the
    /// silence gate / `z_to_out` skip, which operate on the full io width.
    fn expand_keys3(&self, y: Tensor<3>) -> Tensor<3> {
        let Some(unembed) = &self.key_unembed else {
            return y;
        };
        let [b, seq, width] = y.dims();
        let f = self.gate_fingers;
        let [d_k, _keys] = unembed.weight.dims();
        let head_w = f * (1 + d_k);
        let head = y.clone().narrow(2, 0, head_w).reshape([b, seq, f, 1 + d_k]);
        let tail = y.narrow(2, head_w, width - head_w);
        let rest = head.clone().narrow(3, 0, 1); // per-finger rest logit, kept dense
        // shared alphabet: the same readout expands every finger's key query.
        let keys = unembed.forward(head.narrow(3, 1, d_k)); // [b, seq, f, keys]
        let note_on =
            Tensor::cat(vec![rest, keys], 3).reshape([b, seq, f * self.gate_note_on_bins]);
        Tensor::cat(vec![note_on, tail], 2)
    }

    /// Rank-2 (single-tick) variant of [`Self::expand_keys3`].
    fn expand_keys2(&self, y: Tensor<2>) -> Tensor<2> {
        if self.key_unembed.is_none() {
            return y;
        }
        self.expand_keys3(y.unsqueeze_dim(1)).squeeze_dim(1)
    }

    /// Build the full-width per-finger **silence gate** `[b, seq, input_dim]` from the
    /// (clock-carrying) decoder input `z`: a clock-free per-finger sigmoid (the clock is
    /// narrowed off, like the `z_skip`) broadcast over each finger's key bins + its
    /// restrike bit, with the instrument tail pinned to `1` (the instrument persists
    /// through rests). `None` when the gate is disabled. See [`DecoderConfig::silence_gate`].
    fn silence_gate_full3(&self, z: Tensor<3>) -> Option<Tensor<3>> {
        let proj = self.gate_proj.as_ref()?;
        let device = z.device();
        let [b, seq, _] = z.dims();
        let f = self.gate_fingers;
        let bins = self.gate_note_on_bins;
        let gate_in = proj.weight.dims()[0]; // bare latent_dim (clock stripped)
        let g = burn::tensor::activation::sigmoid(proj.forward(z.narrow(2, 0, gate_in))); // [b, seq, f]
        let note_on = g
            .clone()
            .reshape([b, seq, f, 1])
            .expand([b, seq, f, bins])
            .reshape([b, seq, f * bins]);
        let instr = Tensor::<3>::ones([b, seq, self.gate_instrument_bins], &device);
        let stack = Tensor::<3>::ones([b, seq, self.gate_stack_bins], &device);
        // io layout: [note_on (f*bins) | restrike (f) | instrument | stack] — the two
        // tails ungated (=1): the instrument persists through rests, the stack bit is a
        // per-tick clock-freeze flag, not a per-finger note.
        Some(Tensor::cat(vec![note_on, g, instr, stack], 2))
    }

    /// Rank-2 (single-tick) variant of [`Self::silence_gate_full3`].
    fn silence_gate_full2(&self, z: Tensor<2>) -> Option<Tensor<2>> {
        let proj = self.gate_proj.as_ref()?;
        let device = z.device();
        let [b, _] = z.dims();
        let f = self.gate_fingers;
        let bins = self.gate_note_on_bins;
        let gate_in = proj.weight.dims()[0];
        let g = burn::tensor::activation::sigmoid(proj.forward(z.narrow(1, 0, gate_in))); // [b, f]
        let note_on = g
            .clone()
            .reshape([b, f, 1])
            .expand([b, f, bins])
            .reshape([b, f * bins]);
        let instr = Tensor::<2>::ones([b, self.gate_instrument_bins], &device);
        let stack = Tensor::<2>::ones([b, self.gate_stack_bins], &device);
        Some(Tensor::cat(vec![note_on, g, instr, stack], 1))
    }

    /// Reconstruct one tick per latent: `z [b, seq, latent] → recon [b, seq, io]`.
    ///
    /// A plain causal SSM decoder (mirror of the encoder): project each tick's `z`
    /// into the model width, refine with the Mamba stack (state carried across
    /// patches via `caches`), and project to the output logits. No positional
    /// queries / FiLM — each `z` maps to exactly one reconstructed tick.
    pub fn forward_with_caches(
        &self,
        z: Tensor<3>,
        caches: Mamba3Caches,
    ) -> (Tensor<3>, Mamba3Caches) {
        let [batch_size, sequence_len, _latent_dim] = z.dims();
        let input_dim = self.io_dim();
        san(&z);

        // Full decoder bypass: reconstruct each tick directly from its latent via
        // the per-position linear, skipping the Mamba stack entirely. Caches pass
        // through untouched (no state is read or written). See `DecoderConfig::bypass`.
        if self.bypass {
            let proj = self
                .z_to_out
                .as_ref()
                .expect("decoder bypass requires the z_to_out skip linear");
            let recon = proj.forward(z);
            assert_eq!([batch_size, sequence_len, input_dim], recon.dims());
            san(&recon);
            return (recon, caches);
        }

        // optional per-position skip straight from `z` to the output logits,
        // bypassing the temporal Mamba state (see `DecoderConfig::z_skip`). The skip
        // is clock-free: narrow `z` back to the skip's bare `latent_dim`, dropping the
        // appended clock so the direct `z → output` path stays position-agnostic.
        let z_out_skip = self.z_to_out.as_ref().map(|proj| {
            let skip_in = proj.weight.dims()[0];
            proj.forward(z.clone().narrow(2, 0, skip_in))
        });
        // optional per-finger silence gate on the temporal path (see `silence_gate`).
        let gate = self.silence_gate_full3(z.clone());

        let x = self.z_in_proj.forward(z); // [batch, seq, d_model]
        san(&x);

        // causal SSM refinement (state carried across patches via `caches`)
        let (x, caches) =
            self.layers
                .forward(x, Some(caches), Mamba3SsdPath::SerialRecalculated(None));
        san(&x);

        // de-embedding: `recon = g(z) ⊙ out_proj(temporal) + z_to_out(z)` (gate first,
        // then add the always-on content skip — see `DecoderConfig::silence_gate`).
        // The shared-key expansion (no-op when off) restores the full io width before
        // the gate/skip, which operate on the expanded layout.
        let mut recon = self.expand_keys3(self.out_proj.forward(x));
        if let Some(g) = gate {
            recon = recon * g;
        }
        if let Some(skip) = z_out_skip {
            recon = recon + skip;
        }
        assert_eq!([batch_size, sequence_len, input_dim], recon.dims());
        san(&recon);

        (recon, caches)
    }

    /// Single-tick recurrent variant of [`Self::forward_with_caches`] using the
    /// Mamba `step` path. The class-token cursors are unused, so both index args
    /// are `None`.
    ///
    /// # Shapes
    ///   - Input z `[batch_size, latent_dim]`.
    ///   - Output recon `[batch_size, input_dim]`.
    pub fn step(&self, z: Tensor<2>, caches: Mamba3Caches) -> (Tensor<2>, Mamba3Caches) {
        let [batch_size, _latent_dim] = z.dims();
        let input_dim = self.io_dim();
        san(&z);

        // Full decoder bypass (see `DecoderConfig::bypass`): caches pass through.
        if self.bypass {
            let proj = self
                .z_to_out
                .as_ref()
                .expect("decoder bypass requires the z_to_out skip linear");
            let recon = proj.forward(z);
            assert_eq!([batch_size, input_dim], recon.dims());
            san(&recon);
            return (recon, caches);
        }

        // optional per-position `z → output` skip (see `DecoderConfig::z_skip`);
        // clock-free — narrow `z` back to the skip's bare `latent_dim`.
        let z_out_skip = self.z_to_out.as_ref().map(|proj| {
            let skip_in = proj.weight.dims()[0];
            proj.forward(z.clone().narrow(1, 0, skip_in))
        });
        let gate = self.silence_gate_full2(z.clone());

        let x = self.z_in_proj.forward(z); // [batch, d_model]
        san(&x);

        let (x, caches) = self.layers.step(x, Some(caches), None, None);
        san(&x);

        // Shared-key expansion (no-op when off) before the full-width gate/skip.
        let mut recon = self.expand_keys2(self.out_proj.forward(x));
        if let Some(g) = gate {
            recon = recon * g;
        }
        if let Some(skip) = z_out_skip {
            recon = recon + skip;
        }
        assert_eq!([batch_size, input_dim], recon.dims());
        san(&recon);

        (recon, caches)
    }

    /// Constant-input fixed point of the decoder: the limit of [`Self::step`]'s
    /// reconstruction as the same latent `z` is fed *forever* (via
    /// [`Layers::step_infinite`]). Takes and returns **no cache**.
    ///
    /// # Shapes
    ///   - Input z `[batch_size, latent_dim]`.
    ///   - Output recon `[batch_size, input_dim]`.
    pub fn step_infinite(&self, z: Tensor<2>) -> Tensor<2> {
        let [batch_size, _latent_dim] = z.dims();
        let input_dim = self.io_dim();
        san(&z);

        if self.bypass {
            let proj = self
                .z_to_out
                .as_ref()
                .expect("decoder bypass requires the z_to_out skip linear");
            let recon = proj.forward(z);
            assert_eq!([batch_size, input_dim], recon.dims());
            san(&recon);
            return recon;
        }

        // optional per-position `z → output` skip (see `DecoderConfig::z_skip`);
        // clock-free — narrow `z` back to the skip's bare `latent_dim`. (Here the
        // appended clock is already all-zeros, but the narrow keeps the widths exact.)
        let z_out_skip = self.z_to_out.as_ref().map(|proj| {
            let skip_in = proj.weight.dims()[0];
            proj.forward(z.clone().narrow(1, 0, skip_in))
        });
        // Silence gate from bare `z` (the appended clock here is all-zeros anyway).
        let gate = self.silence_gate_full2(z.clone());

        let x = self.z_in_proj.forward(z); // [batch, d_model]
        san(&x);

        let x = self.layers.step_infinite(x);
        san(&x);

        // Shared-key expansion (no-op when off) before the full-width gate/skip.
        let mut recon = self.expand_keys2(self.out_proj.forward(x));
        if let Some(g) = gate {
            recon = recon * g;
        }
        if let Some(skip) = z_out_skip {
            recon = recon + skip;
        }
        assert_eq!([batch_size, input_dim], recon.dims());
        san(&recon);

        recon
    }
}

impl SoftVqVaeModel {
    /// # Shapes
    ///   - inputs `[batch_size, sequence_len, input_dim]`
    pub fn forward_regression(
        &self,
        inputs: Tensor<3>,
        // Optional positional clock `[1, seq, 2K]`; fed to the encoder/decoder only,
        // never to `regression_loss` (the clean `inputs` remain the io_dim targets).
        clock: Option<Tensor<3>>,
        // Scale applied to the note-on/note-off NLL terms in the *total* loss.
        // `1.0` trains the notes (main training); `0.0` drops them while keeping
        // the instrument + codebook-regularizer terms (the synthetic instrument
        // set/change phases, whose ticks carry no notes). The note accuracies/losses
        // are still reported regardless (diagnostic).
        note_loss_scale: f32,
        encoder_caches: Mamba3Caches,
        decoder_caches: Mamba3Caches,
        config: &OuterConfig,
    ) -> (RegressionOutputVae, Mamba3Caches, Mamba3Caches) {
        let n = inputs.dims()[0];
        self.forward_regression_prefix(
            inputs,
            clock,
            note_loss_scale,
            n,
            None, // no tail-padding: every row is a full patch here
            encoder_caches,
            decoder_caches,
            config,
        )
    }

    /// Like [`Self::forward_regression`], but the loss + metrics are computed over only
    /// the **first `n_valid` batch rows** (the valid lanes), while the SSM forward — and
    /// thus the returned caches — still cover the full (padded) batch.
    ///
    /// The lane-batch training loop sorts a batch's lanes by length (descending) and pads
    /// the shorter ones up to the longest, so the batch width is constant (the per-lane
    /// caches stay aligned across patch steps) and a padded row only ever appears in the
    /// suffix `[n_valid..]` at the patch steps past its own length. This narrow drops those
    /// padding rows from the loss — replacing the old "truncate every lane to the shortest
    /// in the batch" policy, so no information from the longer lanes is lost. `n_valid ==
    /// batch` reduces to plain [`Self::forward_regression`].
    pub fn forward_regression_prefix(
        &self,
        inputs: Tensor<3>,
        clock: Option<Tensor<3>>,
        note_loss_scale: f32,
        n_valid: usize,
        // Optional per-tick validity mask `[batch, seq, 1]` (`0.0` on hold-padded
        // song-tail ticks); `None` when no lane in the batch is on its padded tail. Row
        // dimension matches `inputs` (the full padded batch); it is narrowed to the valid
        // prefix alongside `inputs` below.
        valid_mask: Option<Tensor<3>>,
        encoder_caches: Mamba3Caches,
        decoder_caches: Mamba3Caches,
        config: &OuterConfig,
    ) -> (RegressionOutputVae, Mamba3Caches, Mamba3Caches) {
        san(&inputs);
        let batch = inputs.dims()[0];
        let n_valid = n_valid.clamp(1, batch);
        let output =
            self.forward_with_caches(inputs.clone(), clock, encoder_caches, decoder_caches);
        san(&output.z);
        // Keep only the valid (non-padding) prefix for the loss/metrics. The caches above
        // already advanced over the full padded batch, so they remain aligned per lane.
        let inputs = inputs.narrow(0, 0, n_valid);
        let reconstructed = output.reconstructed.narrow(0, 0, n_valid);
        let probabilities = output.probabilities.narrow(0, 0, n_valid);
        let valid_mask = valid_mask.map(|v| v.narrow(0, 0, n_valid));
        let regression = self.regression_loss(
            inputs,
            reconstructed,
            probabilities,
            note_loss_scale,
            valid_mask,
            config,
        );
        (regression, output.encoder_caches, output.decoder_caches)
    }

    /// Forward-only **per-lane reconstruction loss** for a batch of lanes at one patch
    /// step — the scoring primitive of the startup corpus sweep
    /// ([`crate::auto_encoder::lane_hunter::sweep_lanes`]).
    ///
    /// The expensive SSM forward runs **batched** (`forward_with_caches` over the whole
    /// `[batch, seq, io]`); each lane's scalar loss is then recovered by slicing the
    /// batch and running the cheap, elementwise [`Self::regression_loss`] on each
    /// `[1, seq, *]` slice. So batching buys the full SSM parallelism without any
    /// per-batch-element loss plumbing, and the numerics are identical to training.
    /// Returns one loss per batch element plus the advanced caches (carry them forward;
    /// the caller is forward-only so there is no BPTT to truncate). `note_loss_scale`
    /// is fixed at `1.0` (full reconstruction, matching the main-phase score).
    ///
    /// The returned value is **recon-only** (`loss − mi_loss`): the codebook
    /// usage/sharpness regularizer is a global codebook statistic, roughly
    /// lane-independent and `≤ 0` (usage ≥ sharpness ⇒ `mean H(p_t) ≤ H(p̄)` makes the
    /// term negative), so including it would shift every lane's score below the
    /// hunter's starvation floor (weight `(score + floor).max(1e-6)^beta` → learned
    /// lanes never re-checked) and blur "score 0 = fully reconstructs". Recon-only is a
    /// sum of BCE/NLL terms, all `≥ 0`, so the score scale stays honest. Must match the
    /// training-loop accumulation (`lane_loss_sum`) — the two feed the same `LaneScores`.
    pub fn sweep_losses(
        &self,
        inputs: Tensor<3>,
        clock: Option<Tensor<3>>,
        // Optional per-tick validity mask `[batch, seq, 1]` (`0.0` on hold-padded
        // song-tail ticks), sliced per lane below so a lane's recon score excludes its
        // padding — must match the training accumulation. `None` ⇒ no padding this step.
        valid_mask: Option<Tensor<3>>,
        encoder_caches: Mamba3Caches,
        decoder_caches: Mamba3Caches,
        config: &OuterConfig,
    ) -> (Vec<f32>, Mamba3Caches, Mamba3Caches) {
        san(&inputs);
        let out = self.forward_with_caches(inputs.clone(), clock, encoder_caches, decoder_caches);
        let batch = inputs.dims()[0];
        let mut losses = Vec::with_capacity(batch);
        for b in 0..batch {
            let inp_b = inputs.clone().narrow(0, b, 1);
            let rec_b = out.reconstructed.clone().narrow(0, b, 1);
            let prob_b = out.probabilities.clone().narrow(0, b, 1);
            let mask_b = valid_mask.clone().map(|v| v.narrow(0, b, 1));
            let r = self.regression_loss(inp_b, rec_b, prob_b, 1.0, mask_b, config);
            // recon-only: strip the (lane-independent, ≤0) codebook regularizer from the
            // score — see the doc above. Both tensors are plain here (forward-only sweep),
            // so the subtraction stays on one backend and syncs once.
            losses.push((r.loss - r.mi_loss).into_scalar::<f32>().to_f32());
        }
        (losses, out.encoder_caches, out.decoder_caches)
    }

    /// Shared loss + metrics for both the chunked [`Self::forward_regression`] and
    /// the single-tick [`Self::step_regression`] paths. Operates on rank-3
    /// `[batch, sequence, *]` tensors (the step path passes a length-1 sequence).
    fn regression_loss(
        &self,
        inputs: Tensor<3>,
        reconstructed: Tensor<3>,
        probabilities: Tensor<3>,
        note_loss_scale: f32,
        // Optional per-tick **validity** mask `[batch, seq, 1]` (`1.0` real, `0.0` on a
        // hold-padded song-tail tick — see [`crate::auto_encoder::train::NotesPatch::new_padded`]).
        // Folded into `tick_weight` so padding ticks drop out of every reconstruction
        // head + the frontier joint metric; the codebook regularizer / secondary
        // diagnostics are left unmasked (negligible — padding is a settled hold, and only
        // ever the final patch of a short lane). `None` ⇒ every tick valid, the existing
        // path byte-identical.
        valid_mask: Option<Tensor<3>>,
        config: &OuterConfig,
    ) -> RegressionOutputVae {
        let [batch_size, sequence_len, input_dim] = inputs.dims();
        let [codebook_size, latent_dim] = self.codebook.codebook.dims();
        assert_eq!(config.io_dim(), input_dim);
        assert_eq!(config.latent_dim, latent_dim);
        assert!(sequence_len > 0);
        assert_eq!([batch_size, sequence_len, input_dim], reconstructed.dims());
        assert_eq!(
            [batch_size, sequence_len, codebook_size],
            probabilities.dims()
        );
        san(&reconstructed);
        san(&probabilities);

        // One topology query for this dual-purpose fn: in training every tensor here rides the
        // autodiff device; in the forward-only lane sweep (`model.valid()`) they are all plain.
        // Metrics/diagnostics must run OFF the autodiff device (no autograd-graph accumulation,
        // no host round-trips), so we strip the two forward tensors to the inner backend ONCE
        // via this bool and derive every metric from the `_m` copies; the loss terms keep the
        // autodiff tensors. See [`crate::utils::strip_if`].
        let is_ad = reconstructed.device().is_autodiff();
        debug_assert_eq!(
            is_ad,
            inputs.device().is_autodiff(),
            "regression_loss: inputs and reconstruction must share autodiff topology"
        );

        // Targets for the LOSS: grad-free but on the logits' device (autodiff in training).
        let [targets_notes_on, targets_restrike, targets_instruments, targets_stack] =
            config.split(inputs.clone().detach());
        // Logits for the LOSS (grad-carrying in training).
        let [notes_on, restrike_logits, instruments, stack_logits] =
            config.split(reconstructed.clone());

        // Per-tick **transition weight** `[b, seq]` for the reconstruction heads: a tick
        // whose io content differs from the previous tick in the window (onset / release /
        // restrike / stack sub-change / instrument change) weighs
        // `transition_loss_weight`, a hold tick weighs 1.0 — most ticks are holds the SSM
        // state carries trivially, so this re-concentrates the gradient on the rare events
        // (see `OuterConfig::transition_loss_weight`). A loss-only CONSTANT on the logits'
        // device, like the targets (grad-free; the diff reads the detached inputs). The
        // first tick of the window counts as a transition (no previous tick to compare —
        // also where the detached SSM state is coldest); a length-1 window is therefore a
        // constant weight = a no-op under the heads' normalized weighted means. `None` at
        // weight 1.0 keeps the unweighted path byte-identical.
        let transition_weight: Option<Tensor<3>> = (config.transition_loss_weight != 1.0).then(|| {
            let t = inputs.clone().detach(); // [b, seq, io]
            let changed = if sequence_len > 1 {
                let cur = t.clone().narrow(1, 1, sequence_len - 1);
                let prev = t.narrow(1, 0, sequence_len - 1);
                let diff = (cur - prev)
                    .abs()
                    .sum_dim(2)
                    .reshape([batch_size, sequence_len - 1])
                    .greater_elem(0.5)
                    .float();
                let first = Tensor::<2>::ones([batch_size, 1], &diff.device());
                Tensor::cat(vec![first, diff], 1)
            } else {
                Tensor::<2>::ones([batch_size, 1], &t.device())
            };
            let w = changed * (config.transition_loss_weight - 1.) + 1.; // [b, seq]
            san(&w);
            w.reshape([batch_size, sequence_len, 1])
        });
        // Fold the tail-padding validity mask (0 on hold-padded song-tail ticks) into the
        // per-tick weight: padding ticks then contribute 0 to every reconstruction head
        // (gate/key, restrike, stack, instrument — all normalized weighted means over
        // `tick_weight`) and, below, to the frontier joint populations. `detach()` keeps
        // it a loss-only constant on the logits' device (like the targets / transition
        // weight). With no padding (`valid_mask` None) `tick_weight` is exactly what the
        // transition logic produced — the existing path stays byte-identical.
        let tick_weight: Option<Tensor<3>> = match (transition_weight, valid_mask.clone()) {
            (Some(w), Some(v)) => Some(w * v.detach()),
            (Some(w), None) => Some(w),
            (None, Some(v)) => Some(v.detach()),
            (None, None) => None,
        };
        // Inner `[b, seq]` copy of the validity mask for the frontier joint populations
        // (metrics run off the autodiff device). `None` ⇒ no masking (identical).
        let valid_m: Option<Tensor<2>> = valid_mask
            .map(|v| crate::utils::strip_if(v, is_ad).reshape([batch_size, sequence_len]));

        // Inner (plain) copies for ALL metrics — each forward tensor stripped once, then split.
        let [notes_on_m, restrike_m, instruments_m, stack_m] =
            config.split(crate::utils::strip_if(reconstructed, is_ad));
        let [tgt_on_m, tgt_re_m, tgt_in_m, tgt_stack_m] =
            config.split(crate::utils::strip_if(inputs, is_ad));

        // acc + note loss
        // Notes are modelled as a small set of polyphonic "fingers". Each finger's 129
        // logits are read as a **gate×key split** (Ladder-A · Step A, see `loss::gate_key`):
        // a sigmoid gate ("this finger is on") + a 128-way key softmax ("which key",
        // supervised only on active fingers). Finger *i* is supervised against target finger
        // *i* (the sticky/moving-hand layout keeps that pairing stable across ticks). The
        // three soft metrics read one head each: `on*` = key-head confidence on active
        // fingers (undiluted by silence), `sil*` = gate specificity on rest fingers, and the
        // gate recall on active fingers = the omission-detection signal. Instrument stays a
        // single one-hot.
        let (notes_on_active_acc, notes_on_active_count) = loss::gate_key::key_acc_active(
            notes_on_m.clone(),
            tgt_on_m.clone(),
            config.note_on_fingers,
        );
        let (notes_on_rest_acc, notes_on_rest_count) = loss::gate_key::gate_specificity(
            notes_on_m.clone(),
            tgt_on_m.clone(),
            config.note_on_fingers,
        );
        let (notes_on_gate_recall, notes_on_gate_recall_count) = loss::gate_key::gate_recall(
            notes_on_m.clone(),
            tgt_on_m.clone(),
            config.note_on_fingers,
        );
        // Per-tick JOINT correctness, split into its NOTE-BEARING and SILENT populations
        // so the frontier gate can require BOTH (it advances on the worse of the two).
        // A single all-ticks mean is dominated by whichever population is larger: silence
        // is abundant, so a model that nails silence but MISSES every (rare) note reads
        // ~98% here even though `on*` ≈ 0 — and inversely the original failure (noisy
        // silence) only registers because silence is plentiful. Each is the audible "tick
        // fully reconstructed" rate (≈ `p^fingers`) over its half: `active` catches missed
        // notes, `silent` catches the F-way silence accumulation (90% per-finger ⇒ ~45%
        // clean rest ticks). An empty population is vacuously 1.0 (nothing to get wrong),
        // so a pure-silence patch is gated by `silent` alone and never stalls on `active`.
        let (
            notes_on_joint_active_acc,
            notes_on_joint_active_count,
            notes_on_joint_silent_acc,
            notes_on_joint_silent_count,
            notes_on_joint_active_settled_acc,
            notes_on_joint_active_settled_count,
            notes_on_joint_silent_settled_acc,
            notes_on_joint_silent_settled_count,
        ) = {
            let fingers_ok = loss::gate_key::all_correct_per_tick(
                notes_on_m.clone(),
                tgt_on_m.clone(),
                config.note_on_fingers,
            ); // [b, seq], 1.0 where all note-on fingers (gate+key) decode-correct
            let instr_ok =
                loss::categorical::correct_per_tick(instruments_m.clone(), tgt_in_m.clone());
            // [b, seq], 1.0 where instrument argmax-correct
            let active = loss::fingers::active_tick_mask(tgt_on_m.clone(), config.note_on_fingers);
            // [b, seq], 1.0 on note-bearing ticks
            let silent = active.clone().neg() + 1.; // 1.0 on all-rest ticks
            // Drop hold-padded song-tail ticks from BOTH frontier populations (the recon
            // loss is already masked via `tick_weight`), so `min(active, silent)` stays an
            // honest per-musical-step rate on the final tail patch instead of being
            // inflated by the padding holds. `active_settled`/`silent_settled` inherit the
            // mask through `active`/`silent` below. No-op when unpadded.
            let (active, silent) = match &valid_m {
                Some(vm) => (active * vm.clone(), silent * vm.clone()),
                None => (active, silent),
            };
            // SETTLED-tick mask: the last tick of each clock run (= one musical step, the
            // only tick that renders). A tick is settled iff the NEXT tick does not FREEZE
            // the clock (its stack bit is 0), or it is the last tick. This makes the
            // joint-active/silent rates comparable ACROSS representations: V1 (no stacks)
            // had every tick settled, so its joint == its settled-joint; V2's settled-joint
            // is the per-musical-step rate, apples-to-apples with V1 (the all-tick rate is
            // inflated by the abundant easy stack-continuation ticks). `tgt_stack_m` is the
            // (inner) target stack bit [b, seq, 1].
            let settled = {
                let stack = tgt_stack_m.clone().reshape([batch_size, sequence_len]);
                let next_stack = if sequence_len > 1 {
                    let shifted = stack.clone().narrow(1, 1, sequence_len - 1); // ticks 1..seq
                    let pad = Tensor::<2>::zeros([batch_size, 1], &stack.device()); // last → settled
                    Tensor::cat(vec![shifted, pad], 1)
                } else {
                    Tensor::<2>::zeros([batch_size, sequence_len], &stack.device())
                };
                next_stack.neg() + 1. // 1.0 where the next tick advances the clock (settled)
            };
            let active_settled = active.clone() * settled.clone();
            let silent_settled = silent.clone() * settled;
            // Every input above is already on the inner (non-autodiff) backend (the `_m`
            // copies), so the two hard metrics share a backend and combine directly — no host
            // round-trip / device normalization needed (the whole metric is off autodiff).
            let full_ok = fingers_ok * instr_ok; // [b, seq], 1.0 where the whole tick is exact
            // masked mean over each population; empty population → vacuous 1.0 (the
            // `clamp_min(1)` only guards the dead `has==0` branch's divide). The count
            // is returned too so callers can print "--"/skip the vacuous 1.0 (a
            // pure-silence patch has count==0 active ticks) instead of polluting the
            // `act`/`sil` trend with spurious 100%s — same mechanic as on*/sil*.
            let masked_mean = |full: Tensor<2>, mask: Tensor<2>| {
                let count = mask.clone().sum(); // [1]
                let has = count.clone().greater_elem(0.5).float();
                let mean = has.clone() * ((full * mask).sum() / count.clone().clamp_min(1.))
                    + (has.neg() + 1.);
                (mean, count)
            };
            let (active_acc, active_count) = masked_mean(full_ok.clone(), active);
            let (silent_acc, silent_count) = masked_mean(full_ok.clone(), silent);
            let (active_settled_acc, active_settled_count) =
                masked_mean(full_ok.clone(), active_settled);
            let (silent_settled_acc, silent_settled_count) = masked_mean(full_ok, silent_settled);
            (
                active_acc,
                active_count,
                silent_acc,
                silent_count,
                active_settled_acc,
                active_settled_count,
                silent_settled_acc,
                silent_settled_count,
            )
        };
        let notes_on_bce_loss = loss::gate_key::loss(
            notes_on,
            targets_notes_on.clone(),
            config.note_on_fingers,
            config.note_gate_pos_weight,
            config.note_key_loss_weight,
            tick_weight
                .clone()
                .map(|w| w.reshape([batch_size, sequence_len])),
        );

        // Restrike head: one sigmoid bit per note-on finger ("the note in this finger
        // is re-articulated now"). Supervised by a masked, positive-weighted BCE over
        // the ACTIVE fingers only — the restrike bit is meaningless on rest fingers. The
        // active mask is the one-hot note-on target's non-rest (1 − class-0) mass per
        // finger; `restrike_pos_weight` fights the all-zero collapse, and the masked
        // positive recall (below) is the honest guard. See `loss::restrike`.
        // Active mask for the restrike LOSS (autodiff device, from the loss targets).
        // The per-tick transition weight folds into the mask (the loss is a weighted
        // mean over `mask`, so the normalization keeps the scale).
        let restrike_active_mask = {
            let f = config.note_on_fingers;
            let bins = config.note_on_bins;
            let rest = targets_notes_on
                .reshape([batch_size, sequence_len, f, bins])
                .narrow(3, 0, 1)
                .reshape([batch_size, sequence_len, f]); // 1.0 where finger is rest
            let active = rest.neg() + 1.; // 1.0 on active fingers, 0.0 on rest
            match &tick_weight {
                Some(w) => {
                    active * w.clone().expand([batch_size, sequence_len, f])
                }
                None => active,
            }
        };
        let restrike_loss = loss::restrike::bce_loss_masked_pos_weighted(
            restrike_logits,
            targets_restrike,
            restrike_active_mask,
            config.restrike_pos_weight,
        );
        // Restrike recall/specificity METRIC — all inner: the stripped restrike head + target,
        // and an inner active mask rebuilt from the stripped note-on target.
        let (
            restrike_recall,
            restrike_recall_count,
            restrike_specificity,
            restrike_specificity_count,
        ) = {
            let active_mask_m = {
                let f = config.note_on_fingers;
                let bins = config.note_on_bins;
                let rest = tgt_on_m
                    .clone()
                    .reshape([batch_size, sequence_len, f, bins])
                    .narrow(3, 0, 1)
                    .reshape([batch_size, sequence_len, f]);
                rest.neg() + 1.
            };
            loss::restrike::recall_specificity(restrike_m, tgt_re_m, active_mask_m)
        };
        // Stack-bit head: one sigmoid bit per tick (1 = frozen continuation of a stack).
        // Positives are rare (only ticks 2..c of each c≥2 step), so a pos-weighted BCE
        // fights the all-zero collapse — reuse the restrike helpers with an all-ones mask
        // (the bit is meaningful on every tick, unlike restrike's active-only mask). The
        // per-tick transition weight replaces the plain ones when enabled.
        let [bsz, slen, stack_w] = stack_logits.dims();
        let stack_mask = match &tick_weight {
            Some(w) => w.clone().expand([bsz, slen, stack_w]),
            None => Tensor::<3>::ones([bsz, slen, stack_w], &stack_logits.device()),
        };
        let stack_loss = loss::restrike::bce_loss_masked_pos_weighted(
            stack_logits,
            targets_stack,
            stack_mask,
            config.stack_pos_weight,
        );
        // Stack recall/specificity METRIC (all inner): the stripped stack head + target,
        // all-ones mask. `recall` = mean σ over true stack ticks (the collapse guard).
        let (stack_recall, stack_recall_count, stack_specificity, stack_specificity_count) = {
            let ones_m = Tensor::<3>::ones([bsz, slen, stack_w], &stack_m.device());
            loss::restrike::recall_specificity(stack_m, tgt_stack_m, ones_m)
        };

        let instruments_acc =
            loss::categorical::acc_target(instruments_m.clone(), tgt_in_m.clone());

        // codebook usage diagnostic: perplexity of the *batch-averaged* soft
        // assignment, exp(H(mean_b probs)). ~1 means collapse (every input maps to
        // one code); large means many codes are in use. Watch this go up once the
        // codebook becomes input-dependent.
        // flatten (batch, tick) into independent assignment rows for the diagnostics.
        let probs2d = probabilities
            .clone()
            .reshape([batch_size * sequence_len, codebook_size]);
        let (codebook_perplexity, codebook_tick_perplexity) = {
            // Diagnostics ⇒ inner backend; `probs2d` itself stays autodiff for the
            // codebook-regularizer loss below.
            let probs2d_m = crate::utils::strip_if(probs2d.clone(), is_ad);
            let dtype = probs2d_m.dtype();
            // usage perplexity: exp(H(p̄)) of the batch-averaged assignment — how many
            // codes the window uses in aggregate.
            let p_bar = probs2d_m.clone().mean_dim(0); // [1, codebook_size]
            let ent = -(p_bar.clone() * (p_bar + div_eps(dtype)).log()).sum_dim(1); // [1, 1]
            let usage_ppl = ent.reshape([1]).exp();
            // per-tick assignment perplexity: exp(mean_t H(p_t)) — how many codes a single
            // tick's soft assignment effectively spreads over (the direct AR-difficulty /
            // sharpness readout; what `codebook_sharpness_weight` pushes down).
            let tick_ent =
                -(probs2d_m.clone() * (probs2d_m + div_eps(dtype)).log()).sum_dim(1); // [rows, 1]
            let tick_ppl = tick_ent.mean().exp();
            (usage_ppl, tick_ppl)
        };
        san(&codebook_perplexity);
        san(&codebook_tick_perplexity);

        // losses
        // Codebook regularizer — the mutual-information split of the old ±KL-to-uniform
        // term: `λ_sharp · mean_t H(p_t) − λ_use · H(p̄)`. Minimizing the first sharpens
        // each tick's assignment (commitment toward code directions — the AR-friendliness
        // axis, and what gives `z = probs·codebook` magnitude/contrast as a conditioning
        // signal); minimizing the second maximizes the AGGREGATE usage entropy (codes stay
        // alive and spread — the anti-collapse half). The old `neg_kl` direction maximized
        // per-tick entropy instead, which achieved "uniform usage" only by making every
        // tick's assignment uniform (diffuseness, fighting the sharpness the AR needs).
        // See `OuterConfig::codebook_sharpness_weight` / `codebook_usage_weight`.
        let mi_loss = {
            let dtype = probs2d.dtype();
            let log_probs = (probs2d.clone() + div_eps(dtype)).log();
            let entropies = -(probs2d.clone() * log_probs).sum_dim(1); // [rows, 1]
            let mean_entropy = entropies.mean(); // [1]
            let p_bar = probs2d.clone().mean_dim(0); // [1, codebook_size]
            let usage_entropy = -(p_bar.clone() * (p_bar + div_eps(dtype)).log()).sum(); // [1]
            mean_entropy * config.codebook_sharpness_weight
                - usage_entropy * config.codebook_usage_weight
        };
        san(&mi_loss);
        // note-on NLL (`notes_on_bce_loss`) and the restrike BCE (`restrike_loss`) were
        // already computed above, alongside their accuracies / recall.

        // nll loss
        // TODO: possibly divide instr_loss by log(instr_classes) to somewhat normalize the loss
        // let instr_target_null = targets_instruments.clone().narrow(2, 0, 1).mean();
        // The per-tick transition weight rides the masked variant (mask = the weight
        // broadcast over classes ⇒ a weighted mean over ticks; identical to `nll_loss`
        // at weight 1.0).
        let instrument_loss = match &tick_weight {
            Some(w) => {
                let bins = targets_instruments.dims()[2];
                loss::categorical::nll_loss_masked(
                    instruments,
                    targets_instruments,
                    w.clone().expand([batch_size, sequence_len, bins]),
                )
            }
            None => loss::categorical::nll_loss(instruments, targets_instruments),
        };

        // total loss: note-on NLL (scaled by `note_loss_scale`) + restrike BCE (scaled
        // by `restrike_loss_weight`) + instrument NLL + the codebook regularizer.
        let loss: Tensor<1> = notes_on_bce_loss.clone() * note_loss_scale
            + restrike_loss.clone() * config.restrike_loss_weight
            + instrument_loss.clone()
            + stack_loss.clone() * config.stack_loss_weight
            + mi_loss.clone();
        san(&loss);

        // `loss` stays autodiff (it feeds `.backward()`); every other field is gradient-free
        // and already on the inner backend — the metrics are computed from the `_m` copies, and
        // the logged loss terms are stripped once here via the captured topology bool.
        RegressionOutputVae {
            mi_loss: crate::utils::strip_if(mi_loss, is_ad),
            notes_on_loss: crate::utils::strip_if(notes_on_bce_loss, is_ad),
            restrike_loss: crate::utils::strip_if(restrike_loss, is_ad),
            instruments_loss: crate::utils::strip_if(instrument_loss, is_ad),
            stack_loss: crate::utils::strip_if(stack_loss, is_ad),
            loss,
            instruments_acc,
            notes_on_active_acc,
            notes_on_active_count,
            notes_on_rest_acc,
            notes_on_rest_count,
            notes_on_gate_recall,
            notes_on_gate_recall_count,
            notes_on_joint_active_acc,
            notes_on_joint_active_count,
            notes_on_joint_silent_acc,
            notes_on_joint_silent_count,
            notes_on_joint_active_settled_acc,
            notes_on_joint_active_settled_count,
            notes_on_joint_silent_settled_acc,
            notes_on_joint_silent_settled_count,
            restrike_recall,
            restrike_recall_count,
            restrike_specificity,
            restrike_specificity_count,
            stack_recall,
            stack_recall_count,
            stack_specificity,
            stack_specificity_count,
            codebook_perplexity,
            codebook_tick_perplexity,
        }
    }

    /// Single-tick recurrent forward through encoder → codebook → decoder using the
    /// Mamba `step` path (one token, no chunk/parallel scan), the efficient route
    /// for the length-1 synthetic instrument phases. Returns
    /// `(reconstructed [b, io], probabilities [b, K], z [b, latent], enc, dec)`.
    pub fn step(
        &self,
        x: Tensor<2>,
        // Optional positional clock `[1, 2K]` for this single tick (see [`Self::forward_with_caches`]).
        clock: Option<Tensor<2>>,
        encoder_caches: Mamba3Caches,
        decoder_caches: Mamba3Caches,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>, Mamba3Caches, Mamba3Caches) {
        let (z_hat, encoder_caches) = self.encoder.step(cat_clock2(x, &clock), encoder_caches);
        let (probabilities, z) = self.codebook.step(z_hat);
        let (reconstructed, decoder_caches) =
            self.decoder.step(cat_clock2(z.clone(), &clock), decoder_caches);
        (
            reconstructed,
            probabilities,
            z,
            encoder_caches,
            decoder_caches,
        )
    }

    /// Single-tick variant of [`Self::forward_regression`] using the recurrent
    /// [`Self::step`] path. `inputs` is `[batch, io_dim]` (one tick); the loss is
    /// computed via the shared [`Self::regression_loss`] with a length-1 sequence.
    pub fn step_regression(
        &self,
        inputs: Tensor<2>,
        clock: Option<Tensor<2>>,
        note_loss_scale: f32,
        encoder_caches: Mamba3Caches,
        decoder_caches: Mamba3Caches,
        config: &OuterConfig,
    ) -> (RegressionOutputVae, Mamba3Caches, Mamba3Caches) {
        san(&inputs);
        let (reconstructed, probabilities, _z, encoder_caches, decoder_caches) =
            self.step(inputs.clone(), clock, encoder_caches, decoder_caches);
        let regression = self.regression_loss(
            inputs.unsqueeze_dim::<3>(1),
            reconstructed.unsqueeze_dim::<3>(1),
            probabilities.unsqueeze_dim::<3>(1),
            note_loss_scale,
            None, // single tick: no tail padding
            config,
        );
        (regression, encoder_caches, decoder_caches)
    }

    /// Constant-input fixed point of the whole AE (encoder → codebook → decoder):
    /// the limit of [`Self::step`]'s reconstruction as the same tick `x` is fed
    /// *forever*. The codebook is stateless, so this composes the encoder's and
    /// decoder's [`step_infinite`](Encoder::step_infinite) limits around one
    /// codebook assignment. Takes/returns **no cache** (the limit forgets the
    /// starting state). Returns `(reconstructed [b, io], probabilities [b, K],
    /// z [b, latent])`.
    pub fn step_infinite(
        &self,
        x: Tensor<2>,
        clock: Option<Tensor<2>>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        let z_hat = self.encoder.step_infinite(cat_clock2(x, &clock));
        let (probabilities, z) = self.codebook.step(z_hat);
        let reconstructed = self.decoder.step_infinite(cat_clock2(z.clone(), &clock));
        (reconstructed, probabilities, z)
    }

    /// Single-tick variant of [`Self::step_regression`] using the constant-input
    /// fixed point [`Self::step_infinite`] (no caches): trains the model to emit
    /// the correct reconstruction for an input held *forever* — the synthetic
    /// phases' infinite-hold tick (sustain the instrument for the set-phase,
    /// sustain silence for wide-silence).
    pub fn step_infinite_regression(
        &self,
        inputs: Tensor<2>,
        clock: Option<Tensor<2>>,
        note_loss_scale: f32,
        config: &OuterConfig,
    ) -> RegressionOutputVae {
        san(&inputs);
        let (reconstructed, probabilities, _z) = self.step_infinite(inputs.clone(), clock);
        self.regression_loss(
            inputs.unsqueeze_dim::<3>(1),
            reconstructed.unsqueeze_dim::<3>(1),
            probabilities.unsqueeze_dim::<3>(1),
            note_loss_scale,
            None, // single tick: no tail padding
            config,
        )
    }
}

/// Simple regression output adapted for multiple metrics.
#[derive(derive_new::new)]
pub struct RegressionOutputVae {
    /// The loss.
    pub loss: Tensor<1>,
    /// Codebook regularizer: `λ_sharp · mean_t H(p_t) − λ_use · H(p̄)` — the
    /// mutual-information split (per-tick sharpness, aggregate usage diversity). See
    /// [`OuterConfig::codebook_sharpness_weight`] / [`OuterConfig::codebook_usage_weight`].
    pub mi_loss: Tensor<1>,
    pub notes_on_loss: Tensor<1>,
    /// Masked, positive-weighted BCE of the per-finger restrike head. See [`loss::restrike`].
    pub restrike_loss: Tensor<1>,
    pub instruments_loss: Tensor<1>,
    pub instruments_acc: Tensor<1>,
    /// `on*`: the gate×key **key head's** confidence on the true key, averaged over the
    /// *active* fingers (`E[softmax₁₂₈(true key)]`) — the melodic accuracy, undiluted by the
    /// gate / rest slots. See [`loss::gate_key::key_acc_active`].
    pub notes_on_active_acc: Tensor<1>,
    /// Number of active fingers (target ≠ rest) the accuracy above was averaged
    /// over. `0` means the metric is undefined for this batch (all-rest, e.g. the
    /// silence phase) — callers should skip logging it rather than read it as 0%.
    pub notes_on_active_count: Tensor<1>,
    /// `sil*`: the gate×key **gate specificity** — `E[1 − σ(gate)]` over the *rest* fingers
    /// (gate correctly off on silence). The successor to the old rest-finger softmax acc.
    /// See [`loss::gate_key::gate_specificity`].
    pub notes_on_rest_acc: Tensor<1>,
    /// Number of rest fingers averaged over (`0` ⇒ skip logging, a fully-active batch).
    pub notes_on_rest_count: Tensor<1>,
    /// Gate×key **gate recall**: `E[σ(gate)]` over the *active* fingers (did the gate fire
    /// for the fingers that should sound). The omission-detection signal — low recall is
    /// missed notes, the part that drags the joint `act` half while the key head reads high.
    /// See [`loss::gate_key::gate_recall`]. `notes_on_gate_recall_count == 0` ⇒ skip logging.
    pub notes_on_gate_recall: Tensor<1>,
    pub notes_on_gate_recall_count: Tensor<1>,
    /// Per-tick **joint** correctness over the **note-bearing** ticks (≥1 active
    /// finger): fraction where every note-on finger AND the instrument are
    /// argmax-correct (≈ `p^fingers`). The audible "this chord was fully reconstructed"
    /// rate; catches **missed notes** (low `on*`) that the rest-dominated all-ticks
    /// rate hides. Vacuously `1.0` on an all-silent batch. The frontier gate advances on
    /// `min(active, silent)`. See [`loss::gate_key::all_correct_per_tick`] /
    /// [`active_tick_mask`](loss::fingers::active_tick_mask).
    pub notes_on_joint_active_acc: Tensor<1>,
    /// Number of **note-bearing** ticks the joint-active acc was averaged over. `0`
    /// (a pure-silence patch) ⇒ the acc above is the vacuous `1.0`; callers print "--"
    /// / skip logging it rather than read it as 100% (same as `notes_on_active_count`).
    pub notes_on_joint_active_count: Tensor<1>,
    /// Per-tick **joint** correctness over the **silent** ticks (all fingers at rest):
    /// fraction where every finger predicts rest AND the instrument is argmax-correct.
    /// Catches **bad silence** — the F-way accumulation (90% per-finger ⇒ ~45% clean
    /// rest ticks) the product of per-finger means hid. Vacuously `1.0` on a fully-active
    /// batch. The frontier gate advances on `min(active, silent)`.
    pub notes_on_joint_silent_acc: Tensor<1>,
    /// Number of **silent** ticks the joint-silent acc was averaged over. `0` (a
    /// fully note-bearing patch) ⇒ the acc above is the vacuous `1.0`; callers print
    /// "--" / skip logging it (same mechanic as the active count).
    pub notes_on_joint_silent_count: Tensor<1>,
    /// Per-tick joint correctness over **settled** note-bearing ticks (the last tick of
    /// each clock run = one musical step, the only tick that renders). Comparable ACROSS
    /// representations: V1 (no stacks) had every tick settled, so this equals its
    /// joint-active; V2's all-tick joint-active is inflated by easy stack-continuation
    /// ticks, so THIS is the apples-to-apples number. `count == 0` ⇒ skip logging.
    pub notes_on_joint_active_settled_acc: Tensor<1>,
    pub notes_on_joint_active_settled_count: Tensor<1>,
    /// Per-tick joint correctness over **settled silent** ticks (the analog for silence).
    pub notes_on_joint_silent_settled_acc: Tensor<1>,
    pub notes_on_joint_silent_settled_count: Tensor<1>,
    /// Restrike **recall**: mean predicted prob over active fingers whose target is
    /// restrike=1 (of true re-strikes, the fraction predicted) — the honest guard
    /// against the all-zero collapse. `restrike_recall_count == 0` ⇒ skip logging.
    pub restrike_recall: Tensor<1>,
    pub restrike_recall_count: Tensor<1>,
    /// Restrike **specificity**: mean predicted (1 − prob) over active fingers whose
    /// target is restrike=0 (sustains/onsets correctly left un-restruck).
    pub restrike_specificity: Tensor<1>,
    pub restrike_specificity_count: Tensor<1>,
    /// Pos-weighted BCE of the per-tick stack-bit head (1 = frozen stack continuation).
    /// See [`loss::restrike`] (reused) / [`OuterConfig::stack_pos_weight`].
    pub stack_loss: Tensor<1>,
    /// Stack-bit **recall**: mean predicted σ over true stack ticks (the collapse guard,
    /// like the restrike recall). `stack_recall_count == 0` ⇒ skip logging.
    pub stack_recall: Tensor<1>,
    pub stack_recall_count: Tensor<1>,
    /// Stack-bit **specificity**: mean predicted (1 − σ) over non-stack ticks.
    pub stack_specificity: Tensor<1>,
    pub stack_specificity_count: Tensor<1>,
    /// Perplexity of the batch-averaged codebook assignment (usage diagnostic):
    /// `exp(H(p̄))` — how many codes the window uses in aggregate.
    pub codebook_perplexity: Tensor<1>,
    /// Per-tick assignment perplexity `exp(mean_t H(p_t))` — how many codes a single
    /// tick's soft assignment effectively spreads over. The direct sharpness /
    /// AR-difficulty readout (what [`OuterConfig::codebook_sharpness_weight`] pushes
    /// down); healthy is `usage ≫ tick` (sharp per tick, diverse in aggregate).
    pub codebook_tick_perplexity: Tensor<1>,
    // /// The targets.
    // pub targets: Tensor<3>,
}

#[cfg(test)]
mod tests;
