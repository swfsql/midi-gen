//! End-to-end AE **loss** path: [`SoftVqVaeModel::forward_regression`] on a real parsed lane.
//!
//! `forward_regression` is the dual-topology function (autodiff training vs the plain-backend
//! lane sweep), so both branches are exercised here: the plain path must produce a finite loss
//! and in-range accuracy metrics, and the autodiff path must yield gradients that flow back to
//! the encoder parameters. This is the widest wiring test — encode → soft-VQ → decode → the
//! 4-way head split (note-on gate×key / restrike / instrument / stack) → the codebook
//! usage/sharpness regularizer — all keyed off the same `OuterConfig` layout the tensor was
//! built with.

use super::*;

/// A tiny AE whose `latent_dim`/`io_dim` match `outer_tiny()` (the `regression_loss` layout
/// asserts require it): `latent_dim = 2`, `codebook_size = 4`.
fn model_and_outer(
    device: &Device,
) -> (
    crate::auto_encoder::SoftVqVaeModel,
    OuterConfig,
    SoftVqVaeConfig,
) {
    let outer = outer_tiny();
    let cfg = tiny_ae_config_outer(&outer, 4);
    (cfg.init(device), outer, cfg)
}

#[test]
fn plain_backend_regression_loss_and_metrics_are_finite_and_in_range() {
    let device = Device::default(); // plain (flex) backend = the lane-sweep topology
    let (model, outer, cfg) = model_and_outer(&device);
    let inputs = parsed_lane_input(&outer, &device);

    let (out, _enc, _dec) = model.forward_regression(
        inputs,
        None, // prev boundary: song start
        None, // no clock
        1.0,  // note_loss_scale (train the notes)
        encoder_caches(&cfg, 1, &device),
        decoder_caches(&cfg, 1, &device),
        &outer,
    );

    // total + component losses are finite scalars.
    for (name, t) in [
        ("loss", &out.loss),
        ("mi_loss", &out.codebook.mi_loss),
        ("notes_on_loss", &out.note_on.loss),
        ("restrike_loss", &out.restrike.loss),
        ("instruments_loss", &out.instrument.loss),
        ("stack_loss", &out.stack.loss),
    ] {
        assert_eq!([1], t.dims());
        assert!(all_finite(t), "{name} must be finite");
    }
    // instrument accuracy is a probability.
    let acc = out.instrument.acc.into_scalar::<f32>();
    assert!(
        (0.0..=1.0).contains(&acc),
        "instrument acc out of range: {acc}"
    );
}

#[test]
fn autodiff_regression_loss_backpropagates_to_the_encoder() {
    let device = Device::default().autodiff(); // training topology
    let outer = outer_tiny();
    let cfg = tiny_ae_config_outer(&outer, 4);
    let model = cfg.init(&device);
    let inputs = parsed_lane_input(&outer, &device);

    let (out, _enc, _dec) = model.forward_regression(
        inputs,
        None, // prev boundary: song start
        None, // no clock
        1.0,
        encoder_caches(&cfg, 1, &device),
        decoder_caches(&cfg, 1, &device),
        &outer,
    );
    assert!(out.loss.device().is_autodiff());
    assert!(all_finite(&out.loss));

    // gradients must flow back to the encoder's input projection (a finite, non-empty grad).
    let grads = out.loss.backward();
    let g = model.encoder.in_proj.weight.val().grad(&grads);
    let g = g.expect("encoder in_proj should receive a gradient");
    assert!(all_finite(&g));
    assert_eq!(model.encoder.in_proj.weight.val().dims(), g.dims());
}

#[test]
fn factorized_key_heads_train_the_shared_alphabet_on_both_sides() {
    // Full loss path with `key_factor_dim` on: the reconstruction must come back at the
    // full io width (the 4-way `regression_loss` split asserts the layout), and the loss
    // gradient must reach BOTH shared key alphabets — the encoder-side embedding and the
    // decoder-side readout (the sample-efficiency mechanism the factorization exists for).
    let device = Device::default().autodiff();
    let outer = outer_tiny(); // fingers=2, note_on_bins=129 ⇒ keys=128
    let cfg = tiny_ae_config_factored(&outer, 4, 2);
    let model = cfg.init(&device);
    let inputs = parsed_lane_input(&outer, &device);

    let (out, _enc, _dec) = model.forward_regression(
        inputs,
        None, // prev boundary: song start
        None, // no clock
        1.0,
        encoder_caches(&cfg, 1, &device),
        decoder_caches(&cfg, 1, &device),
        &outer,
    );
    assert!(all_finite(&out.loss));

    let grads = out.loss.backward();
    let e = model.encoder.key_embed.as_ref().unwrap().weight.val();
    let ge = e
        .grad(&grads)
        .expect("encoder shared key embedding should receive a gradient");
    assert!(all_finite(&ge));
    assert_eq!([128, 2], ge.dims()); // `[keys, d_k]`
    let d = model.decoder.key_unembed.as_ref().unwrap().weight.val();
    let gd = d
        .grad(&grads)
        .expect("decoder shared key readout should receive a gradient");
    assert!(all_finite(&gd));
    assert_eq!([2, 128], gd.dims()); // `[d_k, keys]`
}
