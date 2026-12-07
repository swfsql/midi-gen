//! The full training mechanism end-to-end: `forward_regression` → `backward()` →
//! `GradientsParams` → `AdamW::step`.
//!
//! Unlike the single-`backward()` regression test, the memorize test closes the optimizer loop
//! on a fixed window and checks that the loss actually *decreases* — i.e. gradients, the
//! grad→param mapping, and the AdamW update all agree well enough for a tiny model to memorize
//! one trivial song. A wiring break (grads not reaching params, an update on the wrong tensor)
//! leaves the loss flat and trips this, where a one-shot backward would not.
//!
//! The carry test trains two consecutive windows of one song, and carries the SSM caches from
//! the first to the second the way the trainer does.
//!
//! Every test here trains on [`balanced_device`], the device the binary trains on, and builds
//! its windows plain, as the trainer builds them.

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

    // one fixed real song, taught repeatedly. The window is a plain constant, as in the trainer.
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
            // each iteration re-teaches the song from its start, so the latents fire every time
            &mut ar_cursors(a.t_global()),
            &io,
        );
        // read the scalar off a plain copy (the log adds no op to the graph).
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
    // The trainer's window loop, cut down to two windows of one song: each window runs the
    // forward, a backward and an AdamW step, and the SSM caches go from the first window to the
    // second through the trainer's carry (burn-stack's `cache_detach`), in the trainer's order
    // (carry right after the forward, before the backward). The carry must take the graph off
    // the cache without breaking its `Balanced` strategy: a carried cache with another
    // strategy panics in the second forward, and one that still holds the first window's
    // graph sends the second backward into a graph that the first backward already consumed.
    let device = balanced_device();
    let io = io_tiny();
    let cfg = tiny_io_ar_config(&io);
    let mut model = cfg.init(&device);
    let mut optim = AdamWConfig::new().init();

    // The song, counted by hand: the opening lead-in (16 ticks, lane `c` names its instrument
    // at tick `c`), the strike musical step (channel 0's two fingers and channel 1's one
    // finger, one change per tick ⇒ 3 ticks), the release musical step (the same 3 changes ⇒
    // 3 ticks), and the closing musical step, where nothing changes (1 tick).
    let a = aligned(chord_plus_single_song(), &io);
    assert_eq!(16 + 3 + 3 + 1, a.t_global());

    // Two whole windows at the trainer's stride `t − 1` (`TrainingConfig::window_start`) that
    // cover the song: ticks 0..=11, then 11..=22 — the end of the lead-in, the strike, the
    // release and the closing musical step.
    let t = 12;
    assert_eq!(2 * t - 1, a.t_global());

    let plain = device.clone().inner();
    let mut cursors = ar_cursors(a.t_global());
    let mut caches = ar_caches(&model, 1, &device);
    for i in 0..2 {
        let start = i * (t - 1);
        // What the same model scores the second window at from a FRESH cache. This forward
        // only measures, so it runs on the plain device, through `valid()`.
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
        // The second window starts from the carried cache, not from a fresh one.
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
