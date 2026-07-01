//! The full training mechanism end-to-end: forward_regression → `backward()` →
//! `GradientsParams::from_module` → `AdamW::step`, iterated on a fixed input.
//!
//! Unlike the single-`backward()` regression test, this closes the optimizer loop and checks
//! that the loss actually *decreases* — i.e. gradients, the grad→param mapping, and the AdamW
//! update all agree well enough for a tiny model to memorize one trivial example. A wiring
//! break (grads not reaching params, an update on the wrong tensor) leaves the loss flat and
//! trips this, where a one-shot backward would not.

use super::*;
use burn::optim::{AdamWConfig, GradientsParams};

#[test]
fn tiny_ae_memorizes_a_fixed_input_over_a_few_adamw_steps() {
    let device = Device::default().autodiff();
    let outer = outer_tiny();
    let cfg = tiny_ae_config(outer.io_dim(), outer.latent_dim, 4);
    let mut model = cfg.init(&device);
    let mut optim = AdamWConfig::new().init();

    // one fixed real lane, taught repeatedly.
    let inputs = parsed_lane_input(&outer, &device);

    let mut losses = Vec::new();
    for _ in 0..20 {
        let (out, _enc, _dec) = model.forward_regression(
            inputs.clone(),
            None,
            Some(0.01),
            false,
            1.0,
            encoder_caches(&cfg, 1, &device),
            decoder_caches(&cfg, 1, &device),
            &outer,
        );
        // read the scalar off the inner backend (no autograd-graph retention for the log).
        losses.push(out.loss.clone().inner().into_scalar::<f32>());

        let mut grads = out.loss.backward();
        let grads_params = GradientsParams::from_module(&mut grads, &model);
        model = optim.step(1e-2, model, grads_params);
    }

    // every logged loss is finite, and 20 AdamW steps strictly reduce it (learning happened).
    assert!(losses.iter().all(|l| l.is_finite()), "losses: {losses:?}");
    assert!(
        losses.last().unwrap() < losses.first().unwrap(),
        "loss should decrease over training: {losses:?}"
    );
}
