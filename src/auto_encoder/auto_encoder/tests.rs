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
    let cb = codebook(
        Tensor::<2>::from_floats([[1., 2.], [3., 4.], [5., 6.]], &device),
        false,
    );
    // probs [b=1, seq=1, codebook=3], one-hot on entry 1 ⇒ z = row 1 = [3, 4].
    let probs = Tensor::<3>::from_floats([[[0., 1., 0.]]], &device);
    let z = cb.dequantize(probs);
    assert_eq!([1, 1, 2], z.dims());
    assert_eq!(
        vec![3.0, 4.0],
        z.into_data().iter::<f32>().collect::<Vec<f32>>()
    );
}

#[test]
fn dequantize_of_a_blend_returns_the_convex_combination() {
    let device = Device::default();
    let cb = codebook(
        Tensor::<2>::from_floats([[1., 2.], [3., 4.], [5., 6.]], &device),
        false,
    );
    // 0.5·row0 + 0.5·row2 = 0.5·[1,2] + 0.5·[5,6] = [3, 4].
    let probs = Tensor::<3>::from_floats([[[0.5, 0.0, 0.5]]], &device);
    let z = cb.dequantize(probs);
    assert_eq!(
        vec![3.0, 4.0],
        z.into_data().iter::<f32>().collect::<Vec<f32>>()
    );
}

#[test]
fn dequantize_unit_norm_projects_rows_onto_the_unit_sphere_first() {
    let device = Device::default();
    // row0 = [3,4] (‖·‖=5) → [0.6, 0.8]; row1 = [0,1] already unit.
    let cb = codebook(
        Tensor::<2>::from_floats([[3., 4.], [0., 1.]], &device),
        true,
    );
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
    assert!(
        (zv[0] - 10.0).abs() < 0.2 && zv[1].abs() < 0.2,
        "z ≈ entry 0, got {zv:?}"
    );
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
    // so the gate-layout assertion fires — the 1162-vs-1163 mismatch guard. `prev_tick`
    // off so its own (earlier) layout assert doesn't preempt the one under test.
    let common = common_for(2, 3, 1, 17).with_prev_tick(false);
    let decoder = DecoderConfig::new(common, 1, tiny_mamba3(2)).with_silence_gate(true);
    let _ = decoder.init(&Device::default());
}

#[test]
#[should_panic(expected = "key factorization")]
fn prev_tick_panics_on_an_off_by_one_io_layout() {
    // The prev-tick embed maps over the same layout the silence gate broadcasts over, so
    // it asserts the identical tiling at init (here: the earliest guard to fire).
    let common = common_for(2, 3, 1, 17);
    let decoder = DecoderConfig::new(common, 1, tiny_mamba3(2));
    let _ = decoder.init(&Device::default());
}

// ---- Factorized key heads (shared key alphabet, `CommonConfig::key_factor_dim`) ----
//
// Toy layout throughout: fingers=2, note_on_bins=3 (rest + 2 keys), instr=3, stack=1
// ⇒ input_dim = 2·3 + 2 + 3 + 1 = 12; d_k=1 ⇒ factored io = 12 − 2·(2−1) = 10.

#[test]
fn key_factorization_narrows_the_projections_and_keeps_the_io_contract() {
    let device = Device::default();
    // `prev_tick` off: this test pins the bare factorized widths (the prev-tick concat
    // widths get their own pin below).
    let common = common_for(2, 3, 1, 12)
        .with_key_factor_dim(Some(1))
        .with_prev_tick(false);
    let enc = EncoderConfig::new(common.clone(), 1, tiny_mamba3(2)).init(&device);
    // in_proj reads the factored width (no clock here); E is `[keys, d_k]`.
    assert_eq!([10, 2], enc.in_proj.weight.dims());
    assert_eq!([2, 1], enc.key_embed.as_ref().unwrap().weight.dims());
    let dec = DecoderConfig::new(common, 1, tiny_mamba3(2)).init(&device);
    // out_proj emits the factored width; the readout is `[d_k, keys]`; the expanded
    // reconstruction width is the full io contract.
    assert_eq!([2, 10], dec.out_proj.weight.dims());
    assert_eq!([1, 2], dec.key_unembed.as_ref().unwrap().weight.dims());
    assert_eq!(12, dec.io_dim());
}

#[test]
fn encoder_shared_key_embedding_is_a_hand_checkable_per_finger_map() {
    let device = Device::default();
    let common = common_for(2, 3, 1, 12).with_key_factor_dim(Some(1));
    let mut enc = EncoderConfig::new(common, 1, tiny_mamba3(2)).init(&device);
    // E = [[2], [3]]: key0 ↦ 2, key1 ↦ 3 — ONE alphabet shared by both fingers.
    let mut lin = enc.key_embed.take().unwrap();
    lin.weight = Param::from_tensor(Tensor::<2>::from_floats([[2.], [3.]], &device));
    enc.key_embed = Some(lin);
    // One io tick: f0 = [rest 1 | key one-hot on key1], f1 = [rest 0 | uniform ½ ½]
    // (the Phase-B "position unknown"), tail (restrike 2 | instr 3 | stack 1) = 9..4.
    let x = Tensor::<3>::from_floats(
        [[[1., 0., 1., 0., 0.5, 0.5, 9., 8., 7., 6., 5., 4.]]],
        &device,
    );
    let y = enc.embed_keys3(x);
    assert_eq!([1, 1, 10], y.dims());
    let v: Vec<f32> = y.into_data().iter::<f32>().collect();
    // f0 → [1 | 0·2 + 1·3 = 3]; f1 → [0 | ½·2 + ½·3 = 2.5] (uniform = mean of E);
    // the rest bins and the whole tail pass through untouched.
    let expected = [1., 3., 0., 2.5, 9., 8., 7., 6., 5., 4.];
    for (i, (a, b)) in v.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 1e-6, "slot {i}: got {a}, want {b} ({v:?})");
    }
}

#[test]
fn decoder_shared_key_readout_expands_queries_through_one_alphabet() {
    let device = Device::default();
    let common = common_for(2, 3, 1, 12).with_key_factor_dim(Some(1));
    let mut dec = DecoderConfig::new(common, 1, tiny_mamba3(2)).init(&device);
    // E' = [[4, 5]] (query q ↦ key logits [4q, 5q]) + per-key bias [1, −1] — shared by
    // both fingers, so logits[f, k] = q_f·E'_k + b_k.
    let mut lin = dec.key_unembed.take().unwrap();
    lin.weight = Param::from_tensor(Tensor::<2>::from_floats([[4., 5.]], &device));
    lin.bias = Some(Param::from_tensor(Tensor::<1>::from_floats(
        [1., -1.],
        &device,
    )));
    dec.key_unembed = Some(lin);
    // One factored tick: f0 = [rest 7 | q 2], f1 = [rest 0 | q 1], tail = 9..4.
    let y = Tensor::<3>::from_floats([[[7., 2., 0., 1., 9., 8., 7., 6., 5., 4.]]], &device);
    let out = dec.expand_keys3(y);
    assert_eq!([1, 1, 12], out.dims());
    let v: Vec<f32> = out.into_data().iter::<f32>().collect();
    // f0 → [7 | 2·4+1, 2·5−1] = [7, 9, 9]; f1 → [0 | 1·4+1, 1·5−1] = [0, 5, 4]; tail through.
    let expected = [7., 9., 9., 0., 5., 4., 9., 8., 7., 6., 5., 4.];
    for (i, (a, b)) in v.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 1e-6, "slot {i}: got {a}, want {b} ({v:?})");
    }
}

// ---- Prev-tick conditioning (`CommonConfig::prev_tick`) ----
//
// Same toy layout as the factorization tests: fingers=2, note_on_bins=3, instr=3,
// stack=1 ⇒ input_dim = 12; d_k=1 ⇒ factored io = 10.

#[test]
fn shift_prev3_shifts_by_one_with_a_zero_or_boundary_row() {
    let device = Device::default();
    let x = Tensor::<3>::from_floats([[[1., 2.], [3., 4.], [5., 6.]]], &device);
    // No boundary (song start): row 0 = zeros, rows 1.. = x shifted by one.
    let p = shift_prev3(x.clone(), None);
    assert_eq!([1, 3, 2], p.dims());
    let v: Vec<f32> = p.into_data().iter::<f32>().collect();
    assert_eq!(vec![0., 0., 1., 2., 3., 4.], v);
    // With a boundary (carried from the previous window): row 0 = the boundary.
    let b = Tensor::<2>::from_floats([[9., 8.]], &device);
    let p = shift_prev3(x, Some(b));
    let v: Vec<f32> = p.into_data().iter::<f32>().collect();
    assert_eq!(vec![9., 8., 1., 2., 3., 4.], v);
}

#[test]
fn shift_prev3_window_boundary_carry_equals_the_unchunked_shift() {
    // Two consecutive windows with the boundary carried = one long window's shift —
    // the invariant every teacher-forced caller (trainer, sweep, recon, AR encode)
    // relies on.
    let device = Device::default();
    let x = Tensor::<3>::from_floats([[[1.], [2.], [3.], [4.]]], &device);
    let full: Vec<f32> = shift_prev3(x.clone(), None)
        .into_data()
        .iter::<f32>()
        .collect();
    let w1 = x.clone().narrow(1, 0, 2);
    let w2 = x.narrow(1, 2, 2);
    let boundary = w1.clone().narrow(1, 1, 1).squeeze_dim(1); // w1's last tick
    let p1: Vec<f32> = shift_prev3(w1, None).into_data().iter::<f32>().collect();
    let p2: Vec<f32> = shift_prev3(w2, Some(boundary))
        .into_data()
        .iter::<f32>()
        .collect();
    assert_eq!(full, [p1, p2].concat());
}

#[test]
fn prev_tick_widens_both_in_projections_by_the_factored_io_width() {
    let device = Device::default();
    // factored io = 10 (d_k=1) ⇒ encoder in_proj reads 10 + 10, decoder z_in_proj reads
    // latent(2) + 10. New decoder params: prev embed `[keys, d_k]`, zero-init combiner
    // `[10, 10]`, path gates `[d_model, 2·(fingers+2)]` (temporal half + copy half).
    let common = common_for(2, 3, 1, 12).with_key_factor_dim(Some(1));
    let enc = EncoderConfig::new(common.clone(), 1, tiny_mamba3(2)).init(&device);
    assert!(enc.prev_tick);
    assert_eq!([20, 2], enc.in_proj.weight.dims());
    let dec = DecoderConfig::new(common, 1, tiny_mamba3(2)).init(&device);
    assert!(dec.prev_tick);
    assert_eq!([12, 2], dec.z_in_proj.weight.dims());
    assert_eq!([2, 1], dec.prev_key_embed.as_ref().unwrap().weight.dims());
    let combiner = dec.prev_combiner.as_ref().unwrap();
    assert_eq!([10, 10], combiner.weight.dims());
    // zero-init: the copy path starts as an exact no-op.
    assert_eq!(0.0, combiner.weight.val().abs().sum().into_scalar::<f32>());
    assert_eq!(
        0.0,
        combiner
            .bias
            .as_ref()
            .unwrap()
            .val()
            .abs()
            .sum()
            .into_scalar::<f32>()
    );
    assert_eq!([2, 8], dec.path_gate_proj.as_ref().unwrap().weight.dims());
    // io contract unchanged: the copy path lives inside the decoder.
    assert_eq!(12, dec.io_dim());
}

#[test]
fn path_gates_broadcast_per_finger_then_instrument_then_stack_per_half() {
    let device = Device::default();
    let common = common_for(2, 3, 1, 12); // dense: bins=3
    let mut dec = DecoderConfig::new(common, 1, tiny_mamba3(2)).init(&device);
    // Gate logits fully determined by the bias (weight = 0). First half = g_tmp
    // (temporal): per-finger [+10, −10] (g≈1, g≈0), instrument −10, stack +10; second
    // half = g_copy: the complement — distinct per slot group AND per half, so both the
    // broadcast layout and the half split are visible in the outputs.
    let mut lin = dec.path_gate_proj.take().unwrap();
    lin.weight = Param::from_tensor(Tensor::<2>::zeros([2, 8], &device));
    lin.bias = Some(Param::from_tensor(Tensor::<1>::from_floats(
        [10., -10., -10., 10., -10., 10., 10., -10.],
        &device,
    )));
    dec.path_gate_proj = Some(lin);
    let x = Tensor::<3>::from_floats([[[0.5, -0.5]]], &device); // arbitrary temporal features
    let (g_tmp, g_copy, gate_means) = dec.path_gates_full3(&x);
    assert_eq!([1, 1, 12], g_tmp.dims());
    assert_eq!([1, 1, 12], g_copy.dims());
    // diagnostic means over the PRE-broadcast slot scalars: each half is two σ(10) and
    // two σ(−10) ⇒ mean ≈ 0.5 (per slot, not inflated by the per-key broadcast).
    let means: Vec<f32> = gate_means.into_data().iter::<f32>().collect();
    assert_eq!(2, means.len());
    for (i, m) in means.iter().enumerate() {
        assert!(
            (m - 0.5).abs() < 1e-4,
            "gate mean half {i}: got {m}, want 0.5"
        );
    }
    // io layout: [f0 bins ×3 | f1 bins ×3 | restrike f0, f1 | instr ×3 | stack].
    let want_tmp = [1., 1., 1., 0., 0., 0., 1., 0., 0., 0., 0., 1.];
    let vt: Vec<f32> = g_tmp.into_data().iter::<f32>().collect();
    for (i, (a, b)) in vt.iter().zip(want_tmp).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "g_tmp slot {i}: got {a}, want {b} ({vt:?})"
        );
    }
    // g_copy = the complement (its bias half is negated).
    let vc: Vec<f32> = g_copy.into_data().iter::<f32>().collect();
    for (i, (a, b)) in vc.iter().zip(want_tmp).enumerate() {
        let b = 1.0 - b;
        assert!(
            (a - b).abs() < 1e-4,
            "g_copy slot {i}: got {a}, want {b} ({vc:?})"
        );
    }
}

#[test]
fn expand_keys_nobias_is_the_shared_readout_without_the_per_key_bias() {
    let device = Device::default();
    let common = common_for(2, 3, 1, 12).with_key_factor_dim(Some(1));
    let mut dec = DecoderConfig::new(common, 1, tiny_mamba3(2)).init(&device);
    // Same hand alphabet as the biased-expansion pin: E' = [[4, 5]], b = [1, −1].
    let mut lin = dec.key_unembed.take().unwrap();
    lin.weight = Param::from_tensor(Tensor::<2>::from_floats([[4., 5.]], &device));
    lin.bias = Some(Param::from_tensor(Tensor::<1>::from_floats(
        [1., -1.],
        &device,
    )));
    dec.key_unembed = Some(lin);
    let y = Tensor::<3>::from_floats([[[7., 2., 0., 1., 9., 8., 7., 6., 5., 4.]]], &device);
    let out = dec.expand_keys3_nobias(y);
    assert_eq!([1, 1, 12], out.dims());
    let v: Vec<f32> = out.into_data().iter::<f32>().collect();
    // f0 → [7 | 2·4, 2·5] (no +b); f1 → [0 | 1·4, 1·5]; tail through untouched.
    let expected = [7., 8., 10., 0., 4., 5., 9., 8., 7., 6., 5., 4.];
    for (i, (a, b)) in v.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 1e-6, "slot {i}: got {a}, want {b} ({v:?})");
    }
}

#[test]
fn copy_path_reproduces_the_prev_tick_when_the_combiner_is_identity() {
    // Identity-for-holds, isolated: dense layout (expansion = identity), `out_proj`
    // zeroed (the temporal path contributes nothing), combiner = identity, gate weight
    // zeroed (g = sigmoid(bias) = sigmoid(4) exactly) ⇒
    // recon = sigmoid(4) · prev, elementwise — the memoryless copy carries the tick.
    let device = Device::default();
    let common = common_for(2, 3, 1, 12); // dense
    let mut dec = DecoderConfig::new(common, 1, tiny_mamba3(2)).init(&device);
    let mut out_proj = dec.out_proj;
    out_proj.weight = Param::from_tensor(Tensor::<2>::zeros([2, 12], &device));
    out_proj.bias = Some(Param::from_tensor(Tensor::<1>::zeros([12], &device)));
    dec.out_proj = out_proj;
    let mut combiner = dec.prev_combiner.take().unwrap();
    let eye: Vec<f32> = (0..12 * 12)
        .map(|i| if i / 12 == i % 12 { 1.0 } else { 0.0 })
        .collect();
    combiner.weight = Param::from_tensor(Tensor::<2>::from_data(
        burn::tensor::TensorData::new(eye, [12, 12]),
        &device,
    ));
    dec.prev_combiner = Some(combiner);
    let mut gate = dec.path_gate_proj.take().unwrap();
    gate.weight = Param::from_tensor(Tensor::<2>::zeros([2, 8], &device));
    dec.path_gate_proj = Some(gate); // bias stays at the init-open +4 (both halves)
    let prev =
        Tensor::<2>::from_floats([[0., 1., 0., 1., 0., 0., 1., 0., 0., 0., 1., 0.]], &device);
    let z = Tensor::<2>::zeros([1, 2], &device);
    let caches =
        burn_mamba::mamba3::single_ssd::cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
            1,
            1,
            tiny_mamba3(2),
        )
        .init(&device)
        .into();
    let (recon, _caches) = dec.step(z, Some(prev.clone()), caches);
    let g = 1.0 / (1.0 + (-4.0f32).exp()); // sigmoid(4) ≈ 0.98201
    let want: Vec<f32> = prev.into_data().iter::<f32>().map(|p: f32| g * p).collect();
    let got: Vec<f32> = recon.into_data().iter::<f32>().collect();
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() < 1e-5,
            "slot {i}: got {a}, want {b} ({got:?})"
        );
    }
}

#[test]
fn silence_gate_vetoes_the_copy_path_on_finger_slots_but_not_the_tails() {
    // The copy path joins the temporal content INSIDE the silence gate:
    // `recon = g_sil(z) ⊙ (temporal + copy) + z_to_out(z)` — so `z` alone can kill a
    // persisting copied note. Setup mirrors the identity-for-holds pin (temporal
    // zeroed, combiner = identity, copy gate pinned at sigmoid(4)) plus a silence gate
    // forced CLOSED (weight 0, bias −20 ⇒ g_sil ≈ 0 on the finger slots; the
    // instrument/stack tails stay pinned at 1). Expected: finger slots ≈ 0 (the copied
    // note is vetoed), tails = sigmoid(4) · prev (the copy survives ungated).
    let device = Device::default();
    let common = common_for(2, 3, 1, 12); // dense
    let mut dec = DecoderConfig::new(common, 1, tiny_mamba3(2))
        .with_silence_gate(true)
        .init(&device);
    let mut out_proj = dec.out_proj;
    out_proj.weight = Param::from_tensor(Tensor::<2>::zeros([2, 12], &device));
    out_proj.bias = Some(Param::from_tensor(Tensor::<1>::zeros([12], &device)));
    dec.out_proj = out_proj;
    let mut combiner = dec.prev_combiner.take().unwrap();
    let eye: Vec<f32> = (0..12 * 12)
        .map(|i| if i / 12 == i % 12 { 1.0 } else { 0.0 })
        .collect();
    combiner.weight = Param::from_tensor(Tensor::<2>::from_data(
        burn::tensor::TensorData::new(eye, [12, 12]),
        &device,
    ));
    dec.prev_combiner = Some(combiner);
    let mut gate = dec.path_gate_proj.take().unwrap();
    gate.weight = Param::from_tensor(Tensor::<2>::zeros([2, 8], &device));
    dec.path_gate_proj = Some(gate); // bias stays at the init-open +4 (both halves)
    let mut sil = dec.gate_proj.take().unwrap();
    sil.weight = Param::from_tensor(Tensor::<2>::zeros([2, 2], &device));
    sil.bias = Some(Param::from_tensor(
        Tensor::<1>::ones([2], &device).mul_scalar(-20.0),
    ));
    dec.gate_proj = Some(sil);
    // prev holds a note on each finger (key slots), a restrike, an instrument, the
    // stack bit — every io group carries signal so the veto split is visible.
    let prev =
        Tensor::<2>::from_floats([[0., 1., 0., 0., 0., 1., 1., 1., 0., 1., 0., 1.]], &device);
    let z = Tensor::<2>::zeros([1, 2], &device);
    let caches =
        burn_mamba::mamba3::single_ssd::cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
            1,
            1,
            tiny_mamba3(2),
        )
        .init(&device)
        .into();
    let (recon, _caches) = dec.step(z, Some(prev.clone()), caches);
    let g = 1.0 / (1.0 + (-4.0f32).exp()); // copy gate = sigmoid(4)
    let got: Vec<f32> = recon.into_data().iter::<f32>().collect();
    let pv: Vec<f32> = prev.into_data().iter::<f32>().collect();
    // io layout: [f0 bins ×3 | f1 bins ×3 | restrike ×2] gated ≈ 0 | [instr ×3 | stack] = g·prev.
    for (i, a) in got.iter().enumerate() {
        let want = if i < 8 { 0.0 } else { g * pv[i] };
        assert!(
            (a - want).abs() < 1e-4,
            "slot {i}: got {a}, want {want} ({got:?})"
        );
    }
}

// ---- Per-head regression units (`regression.rs`) ----
//
// The head fns are verbatim recompositions of already-pinned `loss::` primitives; these
// pins cover the two units with no direct test of their own: the cross-head frontier
// joint metric (population split × settled mask × validity mask) and the codebook
// regularizer/perplexity unit.

/// Hand-derived [`regression::joint_metrics`] pin. Layout: 1 finger × 3 classes
/// (gate + 2 keys), 2 instrument bins, 4 ticks:
///   t0 active+all-correct · t1 silent+instrument-WRONG · t2 active+key-WRONG
///   · t3 silent+all-correct;  target stack bits `[0,0,1,0]` ⇒ settled = `[1,0,1,1]`
/// (a tick is settled iff the NEXT tick's stack bit is 0, last tick always settled).
#[test]
fn joint_metrics_split_populations_settled_and_validity_masks_are_exact() {
    let device = Device::default();
    // per-finger blocks: [gate_logit, key0_logit, key1_logit]; gate on ⇔ logit ≥ 0.
    let notes_on_m = Tensor::<3>::from_floats(
        [[[5., 3., 1.], [-5., 3., 1.], [5., 3., 1.], [-5., 3., 1.]]],
        &device,
    );
    // 129-style one-hot targets (class 0 = rest): t0 key0, t1 rest, t2 key1, t3 rest.
    let tgt_on_m = Tensor::<3>::from_floats(
        [[[0., 1., 0.], [1., 0., 0.], [0., 0., 1.], [1., 0., 0.]]],
        &device,
    );
    // instrument argmax is always class 0; only t1's target disagrees.
    let instruments_m =
        Tensor::<3>::from_floats([[[2., 1.], [2., 1.], [2., 1.], [2., 1.]]], &device);
    let tgt_in_m = Tensor::<3>::from_floats([[[1., 0.], [0., 1.], [1., 0.], [1., 0.]]], &device);
    let tgt_stack_m = Tensor::<3>::from_floats([[[0.], [0.], [1.], [0.]]], &device);
    // hand-fed changed mask: t1 is a hold, the rest are transitions.
    let changed_m = Tensor::<2>::from_floats([[1., 0., 1., 1.]], &device);
    // ⇒ fingers_ok [1,1,0,1] · instr_ok [1,0,1,1] · full_ok [1,0,0,1]
    //   active [1,0,1,0] · silent [0,1,0,1] · settled [1,0,1,1]
    //   stacked (own OR prev stack bit) [0,0,1,1]
    let j = regression::joint_metrics(
        notes_on_m.clone(),
        tgt_on_m.clone(),
        instruments_m.clone(),
        tgt_in_m.clone(),
        tgt_stack_m.clone(),
        changed_m.clone(),
        None,
        1,
    );
    let sc = |t: Tensor<1>| t.into_scalar::<f32>();
    // actives t0 (ok) + t2 (wrong) ⇒ ½ of 2; silents t1 (wrong) + t3 (ok) ⇒ ½ of 2.
    assert_eq!(0.5, sc(j.active_acc));
    assert_eq!(2.0, sc(j.active_count));
    assert_eq!(0.5, sc(j.silent_acc));
    assert_eq!(2.0, sc(j.silent_count));
    // settled actives = t0, t2 (unchanged); settled silents = t3 only (t1 unsettled).
    assert_eq!(0.5, sc(j.active_settled_acc));
    assert_eq!(2.0, sc(j.active_settled_count));
    assert_eq!(1.0, sc(j.silent_settled_acc));
    assert_eq!(1.0, sc(j.silent_settled_count));
    // transition-masked: changed = t0(ok), t2(wrong), t3(ok) ⇒ 2 of 3. Stack split:
    // stacked ∧ changed = t2(wrong), t3(ok) ⇒ ½ of 2; isolated = t0(ok) ⇒ 1 of 1.
    assert_eq!(2. / 3., sc(j.changed_acc));
    assert_eq!(3.0, sc(j.changed_count));
    assert_eq!(0.5, sc(j.changed_stacked_acc));
    assert_eq!(2.0, sc(j.changed_stacked_count));
    assert_eq!(1.0, sc(j.changed_isolated_acc));
    assert_eq!(1.0, sc(j.changed_isolated_count));

    // Masking out t3 (a hold-padded tail tick): actives unchanged; silents lose their
    // correct tick (acc 0 of 1); settled silents become EMPTY ⇒ the vacuous 1.0 + count 0.
    let valid_m = Tensor::<2>::from_floats([[1., 1., 1., 0.]], &device);
    let j = regression::joint_metrics(
        notes_on_m,
        tgt_on_m,
        instruments_m,
        tgt_in_m,
        tgt_stack_m,
        changed_m,
        Some(valid_m),
        1,
    );
    assert_eq!(0.5, sc(j.active_acc));
    assert_eq!(2.0, sc(j.active_count));
    assert_eq!(0.0, sc(j.silent_acc));
    assert_eq!(1.0, sc(j.silent_count));
    assert_eq!(
        1.0,
        sc(j.silent_settled_acc),
        "empty population is vacuously 1.0"
    );
    assert_eq!(
        0.0,
        sc(j.silent_settled_count),
        "…and the count says to skip it"
    );
    // the changed populations inherit the validity mask: t3 drops out everywhere.
    assert_eq!(0.5, sc(j.changed_acc));
    assert_eq!(2.0, sc(j.changed_count));
    assert_eq!(0.0, sc(j.changed_stacked_acc));
    assert_eq!(1.0, sc(j.changed_stacked_count));
    assert_eq!(1.0, sc(j.changed_isolated_acc));
    assert_eq!(1.0, sc(j.changed_isolated_count));
}

/// Hand-derived [`regression::changed_tick_mask`] pin: any-head io diff vs the
/// previous tick in the window; window tick 0 always counts as changed; a length-1
/// window is all-changed.
#[test]
fn changed_tick_mask_flags_any_io_diff_and_counts_tick_zero_as_changed() {
    let device = Device::default();
    // [1, 4, 2]: t1 holds t0; t2 changes one component; t3 holds t2.
    let io = Tensor::<3>::from_floats([[[0., 1.], [0., 1.], [1., 1.], [1., 1.]]], &device);
    let mask: Vec<f32> = regression::changed_tick_mask(io)
        .into_data()
        .iter::<f32>()
        .collect();
    assert_eq!(vec![1., 0., 1., 0.], mask);

    let single = Tensor::<3>::from_floats([[[0., 1.]]], &device);
    let mask: Vec<f32> = regression::changed_tick_mask(single)
        .into_data()
        .iter::<f32>()
        .collect();
    assert_eq!(vec![1.], mask);
}

/// Hand-derived [`regression::codebook_head`] pin, from the documented formulas:
/// `perplexity = exp(H(p̄))`, `tick_perplexity = exp(mean_t H(p_t))`,
/// `mi_loss = λ_sharp·mean_t H(p_t) − λ_use·H(p̄)`.
#[test]
fn codebook_head_perplexities_and_mi_loss_match_the_hand_derived_entropies() {
    let device = Device::default();
    let config = OuterConfig::new()
        .with_codebook_sharpness_weight(0.7)
        .with_codebook_usage_weight(0.3);
    let close = |t: Tensor<1>, want: f32, name: &str| {
        let got = t.into_scalar::<f32>();
        assert!((got - want).abs() < 1e-3, "{name}: got {got}, want {want}");
    };

    // Uniform over K=4 on every tick: H(p_t) = H(p̄) = ln 4 ⇒ both perplexities = 4,
    // mi = (0.7 − 0.3)·ln 4.
    let uniform = Tensor::<3>::from_floats(
        [[[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]]],
        &device,
    );
    let (term, head) = regression::codebook_head(uniform, false, &config);
    let ln4 = 4.0f32.ln();
    close(head.perplexity, 4.0, "uniform usage ppl");
    close(head.tick_perplexity, 4.0, "uniform tick ppl");
    close(head.mi_loss, 0.4 * ln4, "uniform mi_loss");
    // plain backend ⇒ the autodiff-side term and the logged copy are the same value.
    close(term, 0.4 * ln4, "uniform mi term");

    // One-hot rotating over 2 of the 4 codes: H(p_t) = 0 ⇒ tick ppl 1 (sharp), while
    // p̄ = [½, ½, 0, 0] ⇒ usage ppl 2; mi = 0.7·0 − 0.3·ln 2 (negative: usage-dominated).
    let one_hot = Tensor::<3>::from_floats([[[1., 0., 0., 0.], [0., 1., 0., 0.]]], &device);
    let (_, head) = regression::codebook_head(one_hot, false, &config);
    close(head.perplexity, 2.0, "one-hot usage ppl");
    close(head.tick_perplexity, 1.0, "one-hot tick ppl");
    close(head.mi_loss, -0.3 * 2.0f32.ln(), "one-hot mi_loss");
}

/// Hand-derived [`regression::in_mask_mass_metric`] pin (the in-mask probability mass
/// readout — metric-only, per the V3 io principle): a uniform 128-key softmax puts
/// `(in-mask keys)/128` of its mass in-mask; the population counts only ACTIVE fingers
/// on ticks that CARRY a mask, minus the validity padding.
#[test]
fn in_mask_mass_metric_matches_hand_derived_masses_and_counts() {
    let device = Device::default();
    let config = OuterConfig::new().with_note_on_fingers(1);
    let bins = config.note_on_bins; // 129 = [rest/gate col | 128 keys]
    let close = |t: Tensor<1>, want: f32, name: &str| {
        let got = t.into_scalar::<f32>();
        assert!((got - want).abs() < 1e-5, "{name}: got {got}, want {want}");
    };

    // Targets: tick 0 active (key class 61), tick 1 rest. Masks: tick 0 = pc 0 only,
    // tick 1 all-zero (= no reference, excluded). Logits all zero → uniform key softmax.
    let logits = Tensor::<3>::zeros([1, 2, bins], &device);
    let mut tgt = vec![0f32; 2 * bins];
    tgt[61] = 1.; // tick 0: finger active on key class 61
    tgt[bins] = 1.; // tick 1: rest sentinel
    let targets = Tensor::<1>::from_data(burn::tensor::TensorData::new(tgt, [2 * bins]), &device)
        .reshape([1, 2, bins]);
    let mut m = vec![0f32; 2 * 12];
    m[0] = 1.; // tick 0: pc 0 in the collection
    let mask = Tensor::<1>::from_data(burn::tensor::TensorData::new(m, [2 * 12]), &device)
        .reshape([1, 2, 12]);

    // pc 0 covers key columns {0, 12, …, 120} = 11 of 128 ⇒ uniform mass 11/128;
    // count = 1 (tick 1 is rest AND mask-less).
    let (mass, count) = regression::in_mask_mass_metric(
        logits.clone(),
        targets.clone(),
        Some(mask.clone()),
        None,
        &config,
    );
    close(mass, 11.0 / 128.0, "uniform in-mask mass");
    close(count, 1.0, "one active masked finger-tick");

    // A ln(3) logit on key column 0 (an in-mask key): softmax = 3/(3+127) there and
    // 1/130 elsewhere ⇒ in-mask mass = (3 + 10·1)/130 = 0.1 exactly.
    let mut lg = vec![0f32; 2 * bins];
    lg[1] = 3f32.ln(); // finger-block col 1 = key column 0
    let logits3 = Tensor::<1>::from_data(burn::tensor::TensorData::new(lg, [2 * bins]), &device)
        .reshape([1, 2, bins]);
    let (mass3, count3) = regression::in_mask_mass_metric(
        logits3,
        targets.clone(),
        Some(mask.clone()),
        None,
        &config,
    );
    close(mass3, 0.1, "weighted in-mask mass");
    close(count3, 1.0, "same population");

    // No masks provided ⇒ the readout is vacuous (1.0, count 0) — skip-logging land.
    let (m_none, c_none) =
        regression::in_mask_mass_metric(logits.clone(), targets.clone(), None, None, &config);
    close(m_none, 1.0, "no-mask vacuous mean");
    close(c_none, 0.0, "no-mask count");

    // A validity mask zeroing tick 0 empties the population (tick 1 is rest + mask-less).
    let valid = Tensor::<2>::from_floats([[0., 1.]], &device);
    let (m_v, c_v) =
        regression::in_mask_mass_metric(logits, targets, Some(mask), Some(valid), &config);
    close(m_v, 1.0, "validity-emptied vacuous mean");
    close(c_v, 0.0, "validity-emptied count");
}
