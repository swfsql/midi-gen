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
    InnerConfig::new()
        .with_latents_per_channel(1)
        .with_codebook_size(2)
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
    assert!(
        per_ch
            .into_data()
            .iter::<f32>()
            .all(|c| (c - LN2).abs() < TOL)
    );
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

/// A tiny initializable AR with the two-gate copy rim on: `lpc = 2`, `K = 3`, the
/// readout tied to a known **unit-norm** codebook `e0 = [1,0]`, `e1 = [0,1]`,
/// `e2 = [0.6,0.8]`.
fn tiny_copy_model() -> (AutoRegressive, Device) {
    let device = Device::default();
    let inner = InnerConfig::new()
        .with_latents_per_channel(2)
        .with_codebook_size(3);
    let mb = Mamba3Config::new(2)
        .with_state_rank(2)
        .with_expand(1)
        .with_per_head_dim(1)
        .with_ngroups(1)
        .with_mimo_rank(1)
        .with_rope_fraction(1.0)
        .with_rotation(RotationKind::Complex2D);
    let cfg = AutoRegressiveConfig::new(inner, 1, mb)
        .with_code_factor_dim(Some(2))
        .with_tie_code_unembed(true)
        .with_prev_copy(true);
    let codebook = Tensor::<2>::from_floats([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], &device);
    (cfg.init(&device).tie_code_unembed(codebook), device)
}

#[test]
fn copy_scale_is_sourced_as_twice_the_ae_inverse_temperature() {
    let (model, device) = tiny_copy_model();
    // the codebook's τ⁻¹ = exp(−tau_logit) + 1, so β = 2·τ⁻¹:
    // tau_logit = 0      ⇒ β = 2·(1 + 1) = 4.
    // tau_logit = −ln 3  ⇒ β = 2·(3 + 1) = 8.
    let m = model.source_copy_scale(Tensor::<1>::zeros([1], &device));
    assert!((m.copy_scale.as_ref().unwrap().val().into_scalar::<f32>() - 4.0).abs() < TOL);
    let m = m.source_copy_scale(Tensor::<1>::from_floats([-(3.0f32.ln())], &device));
    assert!((m.copy_scale.as_ref().unwrap().val().into_scalar::<f32>() - 8.0).abs() < TOL);
}

#[test]
fn copy_logits_score_the_normalized_input_slot_against_the_codebook_times_beta() {
    let (model, device) = tiny_copy_model();
    let model = model.source_copy_scale(Tensor::<1>::zeros([1], &device)); // β = 4
    // channel 0: z = [0, 2] (normalizes to e1) ⇒ β·[z_n·e0, z_n·e1, z_n·e2] = [0, 4, 3.2];
    // channels 1..16: z = [3, 0] (normalizes to e0) ⇒ [4, 0, 2.4].
    let mut z: Vec<f32> = vec![];
    z.extend([0.0, 2.0]);
    for _ in 1..16 {
        z.extend([3.0, 0.0]);
    }
    let raw_z = Tensor::<1>::from_floats(z.as_slice(), &device).reshape([1, 1, 32]);
    let copy = model.copy_logits3(raw_z);
    assert_eq!([1, 1, 16, 3], copy.dims());
    let got: Vec<f32> = copy.into_data().iter::<f32>().collect();
    let tol = 1e-3; // the normalization's div-eps shifts values slightly
    assert!((got[0] - 0.0).abs() < tol && (got[1] - 4.0).abs() < tol && (got[2] - 3.2).abs() < tol);
    assert!((got[3] - 4.0).abs() < tol && (got[4] - 0.0).abs() < tol && (got[5] - 2.4).abs() < tol);
}

#[test]
fn copy_logits_are_flat_for_an_all_zero_input_slot() {
    let (model, device) = tiny_copy_model();
    // a silent-start all-zero slot must stay finite and score 0 everywhere (flat copy).
    let raw_z = Tensor::<3>::zeros([1, 1, 32], &device);
    let got: Vec<f32> = model
        .copy_logits3(raw_z)
        .into_data()
        .iter::<f32>()
        .collect();
    assert!(got.iter().all(|v| v.abs() < 1e-4));
}

#[test]
fn with_the_temporal_path_zeroed_the_rim_argmax_reproduces_the_input_code() {
    // Two-gate rim with the temporal path zeroed (early_out_proj weight+bias = 0, tied
    // bias = 0): logits = g_copy·β·(ẑ_in·E'), and since g_copy > 0 is a per-channel
    // scalar, each channel's argmax must be its input z's nearest (unit-norm) code.
    let (mut model, device) = tiny_copy_model();
    model.early_out_proj.weight =
        burn::module::Param::from_tensor(model.early_out_proj.weight.val().zeros_like());
    model.early_out_proj.bias = model
        .early_out_proj
        .bias
        .map(|b| burn::module::Param::from_tensor(b.val().zeros_like()));
    let unembed = model.code_unembed.as_mut().unwrap();
    unembed.bias = unembed
        .bias
        .take()
        .map(|b| burn::module::Param::from_tensor(b.val().zeros_like()));
    // channel c's input = code (c mod 3) direction, scaled by c+1 (scale must not matter).
    let codes = [[1.0f32, 0.0], [0.0, 1.0], [0.6, 0.8]];
    let mut z: Vec<f32> = vec![];
    for c in 0..16 {
        let e = codes[c % 3];
        z.extend([e[0] * (c + 1) as f32, e[1] * (c + 1) as f32]);
    }
    let raw_z = Tensor::<1>::from_floats(z.as_slice(), &device).reshape([1, 1, 32]);
    let x = Tensor::<3>::zeros([1, 1, 2], &device); // gates = sigmoid(open bias) > 0
    let logits = model.output_logits3(x, Some(raw_z));
    assert_eq!([1, 1, 16 * 3], logits.dims());
    let got: Vec<f32> = logits.into_data().iter::<f32>().collect();
    for c in 0..16 {
        let ch = &got[c * 3..(c + 1) * 3];
        let argmax = (0..3).max_by(|&a, &b| ch[a].total_cmp(&ch[b])).unwrap();
        assert_eq!(c % 3, argmax, "channel {c}: logits {ch:?}");
    }
}

#[test]
fn the_two_gates_are_init_open() {
    let (model, _device) = tiny_copy_model();
    // both halves' bias = the AE's open-gate constant ⇒ sigmoid ≈ 0.982 at init: the
    // copy path re-emits the input code from step 0.
    let bias: Vec<f32> = model
        .path_gate_proj
        .as_ref()
        .unwrap()
        .bias
        .as_ref()
        .unwrap()
        .val()
        .into_data()
        .iter::<f32>()
        .collect();
    assert_eq!(32, bias.len());
    assert!(bias.iter().all(|&b| (b - 4.0).abs() < TOL));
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
