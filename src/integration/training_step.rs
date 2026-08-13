//! The full training mechanism end-to-end: `forward_regression` → `backward()` →
//! `GradientsParams::from_module` → `AdamW::step`, iterated on a fixed window.
//!
//! Unlike the single-`backward()` regression test, this closes the optimizer loop and checks
//! that the loss actually *decreases* — i.e. gradients, the grad→param mapping, and the AdamW
//! update all agree well enough for a tiny model to memorize one trivial song. A wiring break
//! (grads not reaching params, an update on the wrong tensor) leaves the loss flat and trips
//! this, where a one-shot backward would not.

use super::*;
use burn::optim::{AdamWConfig, GradientsParams};

#[test]
fn the_model_memorizes_a_fixed_window_over_a_few_adamw_steps() {
    let device = Device::default().autodiff();
    let io = io_tiny();
    let cfg = tiny_io_ar_config(&io);
    let mut model = cfg.init(&device);
    let mut optim = AdamWConfig::new().init();

    // one fixed real song, taught repeatedly.
    let a = aligned(chord_plus_single_song(), &io);
    let window = aligned_window(&a, &io, &device);

    let mut losses = Vec::new();
    for _ in 0..20 {
        let (out, _caches) = model.forward_regression(
            window.clone(),
            None,
            1.0,
            None,
            None,
            None,
            None,
            ar_caches(&cfg, 1, &device),
            // each iteration re-teaches the song from its start, so the latents fire every time
            &mut ar_cursors(a.t_global()),
            &io,
        );
        // read the scalar off the inner backend (no autograd-graph retention for the log).
        losses.push(out.loss.clone().inner().into_scalar::<f32>());

        let mut grads = out.loss.backward();
        let grads_params = GradientsParams::from_module(&mut grads, &model);
        model = optim.step(1e-2, model, grads_params);
    }

    assert!(losses.iter().all(|l| l.is_finite()), "losses: {losses:?}");
    assert!(
        losses.last().unwrap() < losses.first().unwrap(),
        "loss should decrease over training: {losses:?}"
    );
}
