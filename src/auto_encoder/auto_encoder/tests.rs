//! Tests for the soft-VQ codebook dequantization + its row-normalization helper.
//!
//! [`Codebook::dequantize`] is `z = probs · codebook` — the exact map generation walks the
//! convex hull with (so the decoder never sees off-manifold input), so a one-hot prob must
//! recover a codebook row verbatim and a blend must return the convex combination. The
//! `is_unit_norm` path routes each codebook row through [`l2_normalize_rows`] first (cosine
//! VQ), so that helper's per-row L2 (with the div-eps floor) is pinned too.

use super::*;

/// Build a bare [`Codebook`] with a chosen codebook matrix — no `init`, no encoder/decoder,
/// so `dequantize` (the only thing under test) is exercised in isolation on the flex backend.
fn codebook(rows: Tensor<2>, is_unit_norm: bool) -> Codebook {
    let device = rows.device();
    Codebook {
        codebook: Param::from_tensor(rows),
        tau_logit: Param::from_tensor(Tensor::zeros([1], &device)),
        is_unit_norm,
        bypass: false,
    }
}

#[test]
fn dequantize_of_a_one_hot_prob_recovers_that_codebook_row() {
    let device = Device::default();
    // 3 entries, latent_dim 2.
    let cb = codebook(Tensor::<2>::from_floats([[1., 2.], [3., 4.], [5., 6.]], &device), false);
    // probs [b=1, seq=1, codebook=3], one-hot on entry 1 ⇒ z = row 1 = [3, 4].
    let probs = Tensor::<3>::from_floats([[[0., 1., 0.]]], &device);
    let z = cb.dequantize(probs);
    assert_eq!([1, 1, 2], z.dims());
    assert_eq!(vec![3.0, 4.0], z.into_data().iter::<f32>().collect::<Vec<f32>>());
}

#[test]
fn dequantize_of_a_blend_returns_the_convex_combination() {
    let device = Device::default();
    let cb = codebook(Tensor::<2>::from_floats([[1., 2.], [3., 4.], [5., 6.]], &device), false);
    // 0.5·row0 + 0.5·row2 = 0.5·[1,2] + 0.5·[5,6] = [3, 4].
    let probs = Tensor::<3>::from_floats([[[0.5, 0.0, 0.5]]], &device);
    let z = cb.dequantize(probs);
    assert_eq!(vec![3.0, 4.0], z.into_data().iter::<f32>().collect::<Vec<f32>>());
}

#[test]
fn dequantize_unit_norm_projects_rows_onto_the_unit_sphere_first() {
    let device = Device::default();
    // row0 = [3,4] (‖·‖=5) → [0.6, 0.8]; row1 = [0,1] already unit.
    let cb = codebook(Tensor::<2>::from_floats([[3., 4.], [0., 1.]], &device), true);
    let probs = Tensor::<3>::from_floats([[[1., 0.]]], &device);
    let z = cb.dequantize(probs);
    let v: Vec<f32> = z.into_data().iter::<f32>().collect();
    assert!((v[0] - 0.6).abs() < 1e-5);
    assert!((v[1] - 0.8).abs() < 1e-5);
}

#[test]
fn codebook_forward_concentrates_probs_on_the_nearest_entry() {
    let device = Device::default();
    // three well-separated entries; z_hat sits exactly on entry 0.
    let cb = codebook(
        Tensor::<2>::from_floats([[10., 0.], [-10., 0.], [0., 10.]], &device),
        false,
    );
    let z_hat = Tensor::<3>::from_floats([[[10.0, 0.0]]], &device);
    let (probs, z) = cb.forward(z_hat);

    assert_eq!([1, 1, 3], probs.dims());
    assert_eq!([1, 1, 2], z.dims());
    let p: Vec<f32> = probs.clone().into_data().iter::<f32>().collect();
    // softmax over −dist·tau_inv (dist 0 for entry 0, 400/200 for the others) ⇒ ~all mass on 0.
    assert!(p[0] > 0.99, "expected concentration on entry 0, got {p:?}");
    assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    // z = probs·codebook ≈ entry 0.
    let zv: Vec<f32> = z.into_data().iter::<f32>().collect();
    assert!((zv[0] - 10.0).abs() < 0.2 && zv[1].abs() < 0.2, "z ≈ entry 0, got {zv:?}");
}

#[test]
fn l2_normalize_rows_makes_each_row_unit_norm() {
    let device = Device::default();
    let x = Tensor::<2>::from_floats([[3., 4.], [0., 5.]], &device);
    let out = l2_normalize_rows(x, DType::F32);
    let v: Vec<f32> = out.into_data().iter::<f32>().collect();
    // [3,4]/5 = [0.6,0.8]; [0,5]/5 = [0,1].
    assert!((v[0] - 0.6).abs() < 1e-5);
    assert!((v[1] - 0.8).abs() < 1e-5);
    assert!((v[2] - 0.0).abs() < 1e-5);
    assert!((v[3] - 1.0).abs() < 1e-5);
}

#[test]
fn l2_normalize_rows_floors_a_zero_row_by_div_eps_instead_of_dividing_by_zero() {
    let device = Device::default();
    // an all-zero row would divide by 0; the div-eps floor keeps the output finite (≈0).
    let x = Tensor::<2>::from_floats([[0., 0.]], &device);
    let out = l2_normalize_rows(x, DType::F32);
    let v: Vec<f32> = out.into_data().iter::<f32>().collect();
    assert!(v.iter().all(|e| e.is_finite()));
    assert!(v.iter().all(|e| e.abs() < 1e-3));
}

// ---- Decoder::init silence-gate dim recovery (integration: builds a tiny Decoder) ----

/// The smallest valid Mamba-3 block (Complex2D, one head of width 1) — enough to run
/// `Decoder::init`, which is all we need to exercise the silence-gate dim recovery.
fn tiny_mamba3(d_model: usize) -> Mamba3Config {
    Mamba3Config::new(d_model)
        .with_state_rank(2)
        .with_expand(1)
        .with_per_head_dim(1) // d_inner = d_model, nheads = d_model
        .with_ngroups(1)
        .with_mimo_rank(1)
        .with_rope_fraction(1.0)
        .with_rotation(RotationKind::Complex2D)
}

/// A `CommonConfig` carrying an io layout of `fingers·note_on_bins + fingers +
/// instrument_bins + stack_bins`. `note_on_bins` is not stored on `CommonConfig` (it is
/// recovered from `input_dim` by the decoder), so it is baked into the caller's `input_dim`;
/// perturbing `input_dim` by one (the historical 1162-vs-1163 bug) makes the layout
/// inconsistent. Clock stays default-disabled (so `z_in_proj` reads bare `latent_dim`).
fn common_for(fingers: usize, instr: usize, stack: usize, input_dim: usize) -> CommonConfig {
    CommonConfig::new(input_dim, /* latent_dim */ 2)
        .with_note_on_fingers(fingers)
        .with_instrument_bins(instr)
        .with_stack_bins(stack)
}

#[test]
fn decoder_silence_gate_recovers_note_on_bins_from_a_consistent_io_layout() {
    // fingers=2, note_on_bins=5, instr=3, stack=1 ⇒ input_dim = 2·5 + 2 + 3 + 1 = 16.
    let common = common_for(2, 3, 1, 16);
    let decoder = DecoderConfig::new(common, 1, tiny_mamba3(2)).with_silence_gate(true);
    let d = decoder.init(&Device::default());
    // gate_note_on_bins = (input_dim − fingers − instrument_bins − stack_bins) / fingers.
    assert_eq!(5, d.gate_note_on_bins);
    assert_eq!(2, d.gate_fingers);
    assert_eq!(3, d.gate_instrument_bins);
    assert_eq!(1, d.gate_stack_bins);
    assert!(d.gate_proj.is_some()); // silence gate requested + not bypassed ⇒ present.
}

#[test]
fn decoder_without_silence_gate_has_no_gate_projection() {
    let common = common_for(2, 3, 1, 16);
    let decoder = DecoderConfig::new(common, 1, tiny_mamba3(2)); // silence_gate defaults off
    let d = decoder.init(&Device::default());
    assert!(d.gate_proj.is_none());
}

#[test]
#[should_panic(expected = "silence gate")]
fn decoder_silence_gate_panics_on_an_off_by_one_io_layout() {
    // input_dim one too large (16→17): (17−2−3−1)/2 = 5 truncates, and 2·5+2+3+1 = 16 ≠ 17,
    // so the gate-layout assertion fires — the 1162-vs-1163 mismatch guard.
    let common = common_for(2, 3, 1, 17);
    let decoder = DecoderConfig::new(common, 1, tiny_mamba3(2)).with_silence_gate(true);
    let _ = decoder.init(&Device::default());
}
