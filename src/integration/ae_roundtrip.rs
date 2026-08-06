//! End-to-end forward of a tiny [`SoftVqVaeModel`]: encode → soft-VQ codebook → decode.
//!
//! Pins the wiring the per-module unit tests can't see together: the encoder emits one
//! latent per tick, the codebook returns a per-tick soft assignment (a genuine probability
//! simplex) alongside the blended `z`, and the decoder reconstructs at the input width — all
//! finite from a fresh init. Also checks the recurrent `step` path agrees in shape with the
//! chunked `forward` path (the two must stay interchangeable across the training/generation
//! split).

use super::*;

const INPUT_DIM: usize = 16;
const LATENT_DIM: usize = 2;
const CODEBOOK: usize = 4;
const SEQ: usize = 3;

#[test]
fn forward_roundtrip_shapes_are_consistent_and_finite() {
    let device = Device::default();
    let cfg = tiny_ae_config(INPUT_DIM, LATENT_DIM, CODEBOOK);
    let model = cfg.init(&device);

    // a small arbitrary input tick stream [batch=1, seq, input_dim].
    let x = Tensor::<3>::from_floats(
        [[[0.1; INPUT_DIM], [0.2; INPUT_DIM], [-0.3; INPUT_DIM]]],
        &device,
    );
    let out = model.forward_with_caches(
        x.clone(),
        Some(shift_prev3(x, None)), // teacher-forced prev (zeros at song start)
        None,
        encoder_caches(&cfg, 1, &device),
        decoder_caches(&cfg, 1, &device),
    );

    // one latent + one code distribution + one reconstruction per tick.
    assert_eq!([1, SEQ, LATENT_DIM], out.z.dims());
    assert_eq!([1, SEQ, CODEBOOK], out.probabilities.dims());
    assert_eq!([1, SEQ, INPUT_DIM], out.reconstructed.dims());
    assert!(all_finite(&out.z));
    assert!(all_finite(&out.reconstructed));
    assert!(all_finite(&out.probabilities));
}

#[test]
fn codebook_assignment_is_a_probability_simplex() {
    let device = Device::default();
    let cfg = tiny_ae_config(INPUT_DIM, LATENT_DIM, CODEBOOK);
    let model = cfg.init(&device);
    let x = Tensor::<3>::from_floats([[[0.5; INPUT_DIM], [-0.5; INPUT_DIM]]], &device);

    let out = model.forward_with_caches(
        x.clone(),
        Some(shift_prev3(x, None)),
        None,
        encoder_caches(&cfg, 1, &device),
        decoder_caches(&cfg, 1, &device),
    );

    // soft-VQ is a softmax over codebook distances ⇒ each tick's assignment is non-negative
    // and sums to 1.
    let probs: Vec<f32> = out
        .probabilities
        .clone()
        .into_data()
        .iter::<f32>()
        .collect();
    assert!(probs.iter().all(|&p| p >= 0.0 && p <= 1.0));
    let per_tick_sum = out.probabilities.sum_dim(2); // [1, 2, 1]
    for s in per_tick_sum.into_data().iter::<f32>() {
        assert!(
            (s - 1.0).abs() < 1e-5,
            "codebook probs must sum to 1, got {s}"
        );
    }
}

#[test]
fn prev_tick_off_restores_the_old_topology_and_ignores_prev() {
    // `prev_tick = false` must byte-restore the pre-prev-tick model: no new params, the
    // narrow in-projections, and a forward that runs without any prev input (`None`).
    let device = Device::default();
    let common = crate::auto_encoder::CommonConfig::new(INPUT_DIM, LATENT_DIM)
        .with_note_on_fingers(2)
        .with_instrument_bins(3)
        .with_stack_bins(1)
        .with_prev_tick(false);
    let mb = tiny_mamba3(2);
    let cfg = SoftVqVaeConfig::new(
        common.clone(),
        EncoderConfig::new(common.clone(), 1, mb.clone()),
        CodebookConfig::new(common.clone(), CODEBOOK),
        DecoderConfig::new(common, 1, mb),
    );
    let model = cfg.init(&device);
    assert!(!model.prev_tick());
    assert_eq!([INPUT_DIM, 2], model.encoder.in_proj.weight.dims());
    assert_eq!([LATENT_DIM, 2], model.decoder.z_in_proj.weight.dims());
    assert!(model.decoder.prev_key_embed.is_none());
    assert!(model.decoder.prev_combiner.is_none());
    assert!(model.decoder.path_gate_proj.is_none());

    let x = Tensor::<3>::from_floats([[[0.1; INPUT_DIM], [0.2; INPUT_DIM]]], &device);
    let out = model.forward_with_caches(
        x,
        None, // no prev needed (and none exists)
        None,
        encoder_caches(&cfg, 1, &device),
        decoder_caches(&cfg, 1, &device),
    );
    assert_eq!([1, 2, INPUT_DIM], out.reconstructed.dims());
    assert!(all_finite(&out.reconstructed));
}

#[test]
fn encoder_step_matches_forward_latent_width() {
    let device = Device::default();
    let cfg = tiny_ae_config(INPUT_DIM, LATENT_DIM, CODEBOOK);
    let model = cfg.init(&device);

    // the recurrent single-tick path must produce the same latent width as the chunked path,
    // so training (forward) and generation (step) stay interchangeable.
    let x1 = Tensor::<2>::from_floats([[0.1; INPUT_DIM]], &device);
    let prev = x1.zeros_like(); // first tick ⇒ prev = zeros
    let (z_hat, _caches) = model
        .encoder
        .step(x1, Some(prev), encoder_caches(&cfg, 1, &device));
    assert_eq!([1, LATENT_DIM], z_hat.dims());
    assert!(all_finite(&z_hat));
}
