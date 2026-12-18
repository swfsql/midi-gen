//! Portable Pre-LN multi-head self-attention and SwiGLU Transformer blocks.
//!
//! Each [`TransformerBlock`] supports both bidirectional mode (for the intra-slice encoder) and
//! causal mode (for the intra-slice decoder).
//! Attention scores compute in `f32` so masking and softmax stay stable under `dev-f16`.

use burn::nn::{Dropout, DropoutConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use burn_mamba::prelude::{GatedMlp, GatedMlpConfig};

/// Configuration for [`MultiHeadAttention`].
#[derive(Config, Debug)]
pub struct MultiHeadAttentionConfig {
    /// Model feature width.
    pub d_model: usize,
    /// Number of attention heads. Must divide [`Self::d_model`].
    pub n_heads: usize,
    /// Apply a strict upper-triangular causal mask when `true`.
    #[config(default = false)]
    pub causal: bool,
    /// Include bias terms in the linear projections when `true`.
    #[config(default = false)]
    pub has_bias: bool,
}

impl MultiHeadAttentionConfig {
    /// Allocate and initialize [`MultiHeadAttention`] on `device`.
    pub fn init(&self, device: &Device) -> MultiHeadAttention {
        assert!(self.n_heads > 0, "n_heads must be positive");
        assert_eq!(
            0,
            self.d_model % self.n_heads,
            "d_model ({}) must be divisible by n_heads ({})",
            self.d_model,
            self.n_heads
        );
        let head_dim = self.d_model / self.n_heads;
        MultiHeadAttention {
            q_proj: LinearConfig::new(self.d_model, self.d_model)
                .with_bias(self.has_bias)
                .init(device),
            k_proj: LinearConfig::new(self.d_model, self.d_model)
                .with_bias(self.has_bias)
                .init(device),
            v_proj: LinearConfig::new(self.d_model, self.d_model)
                .with_bias(self.has_bias)
                .init(device),
            o_proj: LinearConfig::new(self.d_model, self.d_model)
                .with_bias(self.has_bias)
                .init(device),
            q_norm: RmsNormConfig::new(head_dim).init(device),
            k_norm: RmsNormConfig::new(head_dim).init(device),
            n_heads: self.n_heads,
            head_dim,
            causal: self.causal,
        }
    }
}

/// Multi-head self-attention with per-head QK-RMSNorm.
#[derive(Module, Debug)]
pub struct MultiHeadAttention {
    /// Query projection.
    pub q_proj: Linear,
    /// Key projection.
    pub k_proj: Linear,
    /// Value projection.
    pub v_proj: Linear,
    /// Output projection.
    pub o_proj: Linear,
    /// Query head RMSNorm.
    pub q_norm: RmsNorm,
    /// Key head RMSNorm.
    pub k_norm: RmsNorm,
    /// Number of heads.
    pub n_heads: usize,
    /// Width of each head.
    pub head_dim: usize,
    /// Whether future keys are masked out.
    pub causal: bool,
}

impl MultiHeadAttention {
    /// Run multi-head self-attention over `x_nsd` (`[n, seq, d_model]`).
    ///
    /// When `key_pad_ns` (`[n, seq]`, `true` at padded keys) is present, padded key positions
    /// receive zero attention weight. Every row must leave at least one unmasked key.
    pub fn forward(&self, x_nsd: Tensor<3>, key_pad_ns: Option<Tensor<2, Bool>>) -> Tensor<3> {
        let [n, seq, d] = x_nsd.dims();
        assert_eq!(self.n_heads * self.head_dim, d);
        let orig_dt = x_nsd.dtype();

        let q_nhsd = self
            .q_norm
            .forward(
                self.q_proj
                    .forward(x_nsd.clone())
                    .reshape([n, seq, self.n_heads, self.head_dim]),
            )
            .swap_dims(1, 2);
        let k_nhsd = self
            .k_norm
            .forward(
                self.k_proj
                    .forward(x_nsd.clone())
                    .reshape([n, seq, self.n_heads, self.head_dim]),
            )
            .swap_dims(1, 2);
        let v_nhsd = self
            .v_proj
            .forward(x_nsd)
            .reshape([n, seq, self.n_heads, self.head_dim])
            .swap_dims(1, 2);

        let scale = (self.head_dim as f32).powf(-0.5);
        let q_f32 = q_nhsd.cast(DType::F32);
        let k_f32 = k_nhsd.cast(DType::F32);
        let mut scores_nhss = q_f32.matmul(k_f32.swap_dims(2, 3)).mul_scalar(scale);

        if self.causal && seq > 1 {
            let mut mask_host = vec![false; seq * seq];
            for i in 0..seq {
                for j in (i + 1)..seq {
                    mask_host[i * seq + j] = true;
                }
            }
            let mask_ss = Tensor::<2, Bool>::from_data(
                TensorData::new(mask_host, [seq, seq]),
                &scores_nhss.device().inner(),
            );
            let mask_nhss = mask_ss
                .reshape([1, 1, seq, seq])
                .expand([n, self.n_heads, seq, seq]);
            scores_nhss = scores_nhss.mask_fill(mask_nhss, -1.0e9);
        }

        if let Some(pad_ns) = key_pad_ns {
            assert_eq!([n, seq], pad_ns.dims());
            let pad_nhss = pad_ns
                .reshape([n, 1, 1, seq])
                .expand([n, self.n_heads, seq, seq]);
            scores_nhss = scores_nhss.mask_fill(pad_nhss, -1.0e9);
        }

        let attn_nhss = burn::tensor::activation::softmax(scores_nhss, 3).cast(orig_dt);
        let out_nsd = attn_nhss
            .matmul(v_nhsd)
            .swap_dims(1, 2)
            .reshape([n, seq, d]);
        self.o_proj.forward(out_nsd)
    }
}

/// Configuration for [`TransformerBlock`].
#[derive(Config, Debug)]
pub struct TransformerBlockConfig {
    /// Model feature width.
    pub d_model: usize,
    /// Number of attention heads.
    pub n_heads: usize,
    /// Hidden width of the SwiGLU feed-forward sub-block.
    pub mlp_dim: usize,
    /// Apply a causal attention mask when `true`.
    #[config(default = false)]
    pub causal: bool,
    /// Include bias terms in linear projections when `true`.
    #[config(default = false)]
    pub has_bias: bool,
    /// Residual dropout probability (`0.0` disables dropout).
    #[config(default = 0.0)]
    pub dropout: f64,
}

impl TransformerBlockConfig {
    /// Allocate and initialize [`TransformerBlock`] on `device`.
    pub fn init(&self, device: &Device) -> TransformerBlock {
        assert!(
            (0.0..1.0).contains(&self.dropout),
            "dropout must be in [0.0, 1.0)"
        );
        let dropout = (self.dropout > 0.0).then(|| DropoutConfig::new(self.dropout).init());
        TransformerBlock {
            norm1: RmsNormConfig::new(self.d_model).init(device),
            attn: MultiHeadAttentionConfig::new(self.d_model, self.n_heads)
                .with_causal(self.causal)
                .with_has_bias(self.has_bias)
                .init(device),
            norm2: RmsNormConfig::new(self.d_model).init(device),
            mlp: GatedMlpConfig::new(self.d_model, self.mlp_dim)
                .with_multiple_of(1)
                .with_has_proj_bias(self.has_bias)
                .init(device),
            dropout,
        }
    }
}

/// Pre-LN Transformer block: RMSNorm, multi-head self-attention, RMSNorm, and SwiGLU MLP.
#[derive(Module, Debug)]
pub struct TransformerBlock {
    /// Pre-attention RMSNorm.
    pub norm1: RmsNorm,
    /// Self-attention sub-block.
    pub attn: MultiHeadAttention,
    /// Pre-MLP RMSNorm.
    pub norm2: RmsNorm,
    /// SwiGLU feed-forward sub-block.
    pub mlp: GatedMlp,
    /// Optional residual dropout applied after attention and MLP during training.
    pub dropout: Option<Dropout>,
}

impl TransformerBlock {
    /// Apply one Pre-LN attention and SwiGLU residual block to `x_nsd` (`[n, seq, d_model]`).
    pub fn forward(&self, x_nsd: Tensor<3>, key_pad_ns: Option<Tensor<2, Bool>>) -> Tensor<3> {
        let mut h_nsd = self.attn.forward(self.norm1.forward(x_nsd.clone()), key_pad_ns);
        if let Some(drop) = &self.dropout {
            h_nsd = drop.forward(h_nsd);
        }
        let x_nsd = x_nsd + h_nsd;
        let mut m_nsd = self.mlp.forward(self.norm2.forward(x_nsd.clone()));
        if let Some(drop) = &self.dropout {
            m_nsd = drop.forward(m_nsd);
        }
        x_nsd + m_nsd
    }
}
