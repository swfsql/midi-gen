//! Tests for the AR's Regime-B soft-target objective and its weighted reduction.
//!
//! [`codebook_ce_per_channel`] reshapes the flat `16·K` logits into 16 independent
//! categoricals and returns each channel's soft-target cross-entropy; [`weighted_mean`]
//! reduces that `[b,s,16]` grid to the scalar loss, plain-averaging when no weight is given
//! and `Σw·x/Σw` otherwise (a uniform weight must reproduce the plain mean so the loss scale
//! is comparable across weightings). Every expected value is hand-derived at zero logits
//! (softmax over `K=2` ⇒ `ln 2` per channel).

use super::*;

const LN2: f32 = core::f32::consts::LN_2;
const TOL: f32 = 1e-5;

/// `K = 2` codebook ⇒ each channel is a 2-way categorical, 16·2 = 32 wide.
fn cfg_k2() -> InnerConfig {
    InnerConfig::new().with_latents_per_channel(1).with_codebook_size(2)
}

#[test]
fn weighted_mean_none_is_the_plain_mean() {
    let x = Tensor::<3>::from_floats([[[1.0, 3.0]]], &Device::default());
    // (1 + 3) / 2 = 2.
    assert!((weighted_mean(x, None).into_scalar::<f32>() - 2.0).abs() < TOL);
}

#[test]
fn weighted_mean_weights_by_sum_w_x_over_sum_w() {
    let x = Tensor::<3>::from_floats([[[1.0, 3.0]]], &Device::default());
    let w = Tensor::<3>::from_floats([[[3.0, 1.0]]], &Device::default());
    // (1·3 + 3·1) / (3 + 1) = 6/4 = 1.5.
    assert!((weighted_mean(x, Some(w)).into_scalar::<f32>() - 1.5).abs() < TOL);
}

#[test]
fn weighted_mean_uniform_weight_reproduces_the_plain_mean() {
    let x = Tensor::<3>::from_floats([[[1.0, 3.0]]], &Device::default());
    let w = Tensor::<3>::ones([1, 1, 2], &Device::default());
    let plain = weighted_mean(x.clone(), None).into_scalar::<f32>();
    let weighted = weighted_mean(x, Some(w)).into_scalar::<f32>();
    assert!((plain - weighted).abs() < TOL);
}

#[test]
fn codebook_ce_per_channel_is_ln2_at_zero_logits_with_a_one_hot_target() {
    let device = Device::default();
    let io = cfg_k2();
    // zero logits ⇒ softmax [0.5, 0.5] per channel; one-hot target ⇒ CE = −ln0.5 = ln2.
    let logits = Tensor::<3>::zeros([1, 1, 16 * 2], &device);
    // per-channel target [1, 0], tiled across all 16 channels.
    let target: Vec<f32> = (0..16).flat_map(|_| [1.0f32, 0.0]).collect();
    let target = Tensor::<1>::from_floats(target.as_slice(), &device).reshape([1, 1, 32]);
    let per_ch = codebook_ce_per_channel(logits, target, &io);
    assert_eq!([1, 1, 16], per_ch.dims());
    assert!(per_ch.into_data().iter::<f32>().all(|c| (c - LN2).abs() < TOL));
}

#[test]
fn codebook_ce_loss_averages_the_per_channel_ce() {
    let device = Device::default();
    let io = cfg_k2();
    let logits = Tensor::<3>::zeros([1, 1, 32], &device);
    let target: Vec<f32> = (0..16).flat_map(|_| [1.0f32, 0.0]).collect();
    let target = Tensor::<1>::from_floats(target.as_slice(), &device).reshape([1, 1, 32]);
    // all 16 channels = ln2 ⇒ unweighted mean = ln2.
    let loss = codebook_ce_loss(logits, target, None, &io).into_scalar::<f32>();
    assert!((loss - LN2).abs() < TOL);
}

#[test]
fn codebook_ce_per_channel_is_near_zero_for_a_confident_correct_prediction() {
    let device = Device::default();
    let io = cfg_k2();
    // strong logit on class 0 for every channel; target one-hot on class 0 ⇒ CE ≈ 0.
    let logits: Vec<f32> = (0..16).flat_map(|_| [10.0f32, -10.0]).collect();
    let logits = Tensor::<1>::from_floats(logits.as_slice(), &device).reshape([1, 1, 32]);
    let target: Vec<f32> = (0..16).flat_map(|_| [1.0f32, 0.0]).collect();
    let target = Tensor::<1>::from_floats(target.as_slice(), &device).reshape([1, 1, 32]);
    let per_ch = codebook_ce_per_channel(logits, target, &io);
    assert!(per_ch.into_data().iter::<f32>().all(|c| c < 1e-3));
}

#[test]
fn factored_rim_widths_default_to_dense() {
    let inner = InnerConfig::new()
        .with_latents_per_channel(3)
        .with_codebook_size(5);
    let cfg = AutoRegressiveConfig::new(inner, 1, Mamba3Config::new(2));
    // dense: the rims read/emit the full io widths.
    assert_eq!(cfg.inner_io.io_dim(), cfg.in_width());
    assert_eq!(cfg.inner_io.early_output_dim(), cfg.early_width());
    // factored: 16 slots of the factor widths.
    let cfg = cfg
        .with_latent_factor_dim(Some(2))
        .with_code_factor_dim(Some(4));
    assert_eq!(16 * 2, cfg.in_width());
    assert_eq!(16 * 4, cfg.early_width());
}
