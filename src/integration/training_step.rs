//! The training step end-to-end: `forward_regression`, `backward`, `GradientsParams`, and
//! `AdamW::step`.
//!
//! The memorize test closes the optimizer loop on one fixed window and checks that the loss
//! decreases.
//! Gradients, parameter mapping, and the AdamW update must agree for a tiny model to memorize
//! one song.
//! A broken gradient path or wrong tensor update leaves the loss flat.
//!
//! The carry test trains two consecutive windows of one song.
//! It carries the caches from the first window to the second as the trainer does.
//! Both tests train on [`balanced_device`] and build windows as plain tensors, matching the
//! binary.

use super::*;
use burn::optim::{AdamWConfig, GradientsParams};
use burn_mamba::burn_stack::modules::cache_detach;

#[test]
fn the_model_memorizes_a_fixed_window_over_a_few_adamw_steps() {
    let device = balanced_device();
    let io = io_tiny();
    let cfg = tiny_io_ar_config(&io);
    let mut model = cfg.init(&device);
    let mut optim = AdamWConfig::new().init();

    // Teach one fixed song repeatedly. Build the window as a plain tensor, as the trainer does.
    let a = aligned(chord_plus_single_song(), &io);
    let window = aligned_window(&a, &io, &device.clone().inner());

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
            ar_caches(&model, 1, &device),
            // Each training step restarts from tick 0, so the start latents fire every time.
            &mut ar_cursors(a.t_global()),
            &io,
        );
        // Read the scalar from a plain copy so logging adds no op to the autodiff graph.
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

#[test]
fn a_cache_carries_across_two_trained_windows() {
    // Run two consecutive windows of one song with forward, backward, and AdamW::step.
    // Carry the caches through `cache_detach` right after the forward, before `backward`.
    // `cache_detach` must strip the autodiff graph without changing the `Balanced` strategy.
    // Another strategy panics on the next forward, and an unstripped graph fails on backward.
    let device = balanced_device();
    let io = io_tiny();
    let cfg = tiny_io_ar_config(&io);
    let mut model = cfg.init(&device);
    let mut optim = AdamWConfig::new().init();

    // Count the song ticks by hand:
    // - lead-in: 16 ticks (lane `c` names its instrument at tick `c`),
    // - strike musical step: 3 ticks (two fingers on channel 0 and one on channel 1),
    // - release musical step: 3 ticks (same three changes),
    // - closing musical step: 1 tick (no change).
    let a = aligned(chord_plus_single_song(), &io);
    assert_eq!(16 + 3 + 3 + 1, a.t_global());

    // Two windows of length `t = 12` at stride `t - 1` (`TrainingConfig::window_start`).
    // They cover ticks `0..12` and `11..23`, through the closing musical step.
    let t = 12;
    assert_eq!(2 * t - 1, a.t_global());

    let plain = device.clone().inner();
    let mut cursors = ar_cursors(a.t_global());
    let mut caches = ar_caches(&model, 1, &device);
    for i in 0..2 {
        let start = i * (t - 1);
        // Measure the second window from a fresh cache on the plain device via `valid()`.
        let fresh = (i == 1).then(|| {
            let (out, _) = model.valid().forward_regression(
                aligned_window_at(&a, start, t, &io, &plain),
                None,
                1.0,
                None,
                None,
                None,
                None,
                ar_caches(&model, 1, &plain),
                &mut cursors.clone(),
                &io,
            );
            out.loss.into_scalar::<f32>()
        });

        let (out, caches_) = model.forward_regression(
            aligned_window_at(&a, start, t, &io, &plain),
            None,
            1.0,
            None,
            None,
            None,
            None,
            caches,
            &mut cursors,
            &io,
        );
        caches = cache_detach(caches_);
        let loss = out.loss.clone().inner().into_scalar::<f32>();
        assert!(loss.is_finite(), "window {i}: loss {loss}");
        // The second window reads the carried cache, not a fresh cache.
        if let Some(fresh) = fresh {
            assert_ne!(fresh, loss, "window {i} must read the carried cache");
        }

        let grads = out.loss.backward();
        let g = model
            .in_proj
            .weight
            .val()
            .grad(&grads)
            .unwrap_or_else(|| panic!("window {i}: in_proj got no gradient"));
        assert!(all_finite(&g), "window {i}: the in_proj gradient is not finite");
        let grads = GradientsParams::from_grads(grads, &model);
        model = optim.step(1e-2, model, grads);
    }
}
