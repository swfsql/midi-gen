//! End-to-end **training** path: [`IoAr::forward_regression`] on a real parsed song.
//!
//! This is the whole objective wired up on one forward: the teacher-forced shift pairs input
//! tick `t` with target tick `t+1`, the 16 lanes are folded into the batch axis, and every
//! head (gate×key note-on, restrike, stack bit, instrument) scores the same window. What is
//! pinned here is the wiring the unit tests cannot see: that the loss backpropagates to both
//! rims, that the shared alphabets carry gradient from every lane, that the metric
//! populations partition the window exactly, and that a song's consecutive windows carry the
//! class-latent cursor the way the trainer's loop assumes.

use super::*;
use crate::auto_regressive::model::LANES;

#[test]
fn the_teacher_forced_loss_backpropagates_into_both_shared_alphabets() {
    let device = Device::default().autodiff();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);

    let (out, _caches) = model.forward_regression(
        aligned_window(&a, &io, &device),
        None,
        1.0,
        None,
        None,
        None,
        ar_caches(&cfg, 1, &device),
        &mut ar_cursors(a.t_global()),
        &io,
    );
    assert!(out.loss.device().is_autodiff());
    assert!(all_finite(&out.loss));

    let grads = out.loss.backward();
    let has_grad = |name: &str, p: &burn::module::Param<Tensor<2>>| {
        let g = p
            .val()
            .grad(&grads)
            .unwrap_or_else(|| panic!("{name} got no gradient"));
        assert!(all_finite(&g), "{name} gradient is not finite");
        assert_eq!(p.val().dims(), g.dims());
    };
    has_grad("in_proj", &model.in_proj.weight);
    has_grad("early_out_proj", &model.early_out_proj.weight);
    // the io alphabet shared across the 16 lane slots — the whole point of factoring it.
    has_grad("lane_in", &model.lane_in.as_ref().unwrap().weight);
    has_grad("lane_out", &model.lane_out.as_ref().unwrap().weight);
    // the coordinate alphabet shared across fingers AND lanes: one gradient here is every
    // finger of every lane contributing to the same pitch-class / octave / drum directions.
    has_grad(
        "finger_embed",
        &model.finger_embed.as_ref().unwrap().weight,
    );
    has_grad(
        "finger_unembed",
        &model.finger_unembed.as_ref().unwrap().weight,
    );
    // the chained heads' interaction: zero-init, so it only ever moves off the independent
    // product because a gradient pushed it there.
    has_grad(
        "octave_cond.proj",
        &model.octave_cond.proj.as_ref().unwrap().weight,
    );
    has_grad("octave_cond.bias", &model.octave_cond.bias);
    has_grad(
        "member_cond.proj",
        &model.member_cond.proj.as_ref().unwrap().weight,
    );
    has_grad("member_cond.bias", &model.member_cond.bias);
    // the copy path's scale is trainable too (the gates decide *when* it applies).
    let beta = model.copy_scale.as_ref().unwrap();
    assert!(
        beta.val().grad(&grads).is_some(),
        "copy_scale got no gradient"
    );
}

#[test]
fn the_metric_populations_partition_the_window() {
    let device = Device::default();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);

    let mut cursors = ar_cursors(a.t_global());
    // the start latents predict the window's opening tick, so it is a target too
    let primed = model.primed_rows(&cursors);
    let (out, _caches) = model.forward_regression(
        aligned_window(&a, &io, &device),
        None,
        1.0,
        None,
        None,
        None,
        ar_caches(&cfg, 1, &device),
        &mut cursors,
        &io,
    );
    let n = |t: &Tensor<1>| t.clone().into_scalar::<f32>();
    let j = &out.joint;
    let targets = (LANES * (a.t_global() - 1 + primed)) as f32;
    // note-bearing + silent covers every lane-tick exactly once …
    assert_eq!(targets, n(&j.active_count) + n(&j.silent_count));
    // … and so does the changed/stacked/isolated split of the transition population.
    assert_eq!(
        n(&j.changed_count),
        n(&j.changed_stacked_count) + n(&j.changed_isolated_count)
    );
    // the settled populations are subsets of their parents.
    assert!(n(&j.active_settled_count) <= n(&j.active_count));
    assert!(n(&j.silent_settled_count) <= n(&j.silent_count));
    // this song stacks a chord, so the hard population is non-empty.
    assert!(n(&j.changed_stacked_count) > 0.0);
}

#[test]
fn a_zero_validity_mask_removes_a_tick_from_both_the_loss_and_the_metrics() {
    // The tail-padding contract: a target tick masked to 0 must not move the loss and must
    // not be counted by any population — `weighted_mean` drops it from numerator AND
    // denominator, so the remaining ticks are not diluted either.
    let device = Device::default();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);
    let window = aligned_window(&a, &io, &device);
    let targets = a.t_global() - 1 + model.primed_rows(&ar_cursors(a.t_global()));

    let run = |mask: Option<Tensor<3>>| {
        let (out, _c) = model.forward_regression(
            window.clone(),
            None,
            1.0,
            mask,
            None,
            None,
            ar_caches(&cfg, 1, &device),
            &mut ar_cursors(a.t_global()),
            &io,
        );
        let n = |t: Tensor<1>| t.into_scalar::<f32>();
        (
            out.loss.into_scalar::<f32>(),
            n(out.joint.active_count) + n(out.joint.silent_count),
        )
    };
    let all_valid: Vec<f32> = vec![1.0; targets * LANES];
    let (loss_full, count_full) = run(Some(Tensor::<3>::from_data(
        burn::tensor::TensorData::new(all_valid, [1, targets, LANES]),
        &device,
    )));
    // an all-ones mask must be identical to no mask at all.
    let (loss_none, count_none) = run(None);
    assert!((loss_full - loss_none).abs() < 1e-5);
    assert_eq!(count_full, count_none);

    // masking the LAST target tick drops exactly 16 lane-ticks from the populations.
    let mut partial: Vec<f32> = vec![1.0; targets * LANES];
    for l in 0..LANES {
        partial[(targets - 1) * LANES + l] = 0.0;
    }
    let (_loss_partial, count_partial) = run(Some(Tensor::<3>::from_data(
        burn::tensor::TensorData::new(partial, [1, targets, LANES]),
        &device,
    )));
    assert_eq!(count_full - LANES as f32, count_partial);
}

#[test]
fn consecutive_windows_prime_only_the_first() {
    // The trainer carries ONE cursor set across a song's windows and asserts its offset with a
    // closed form (`start_latents + i · (window_ticks − 1)`). This pins the contract that
    // formula reads: the start latents fire on window 0 and add its extra leading target, and
    // every later window is a plain teacher-forced shift resuming where the last one stopped.
    let device = Device::default();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);
    let latents = model.start_latents();
    assert!(latents > 0, "the default config carries the bootstrap");

    // two whole windows out of the song's grid, the second starting where the first ended.
    let t = 3;
    assert!(a.t_global() >= 2 * t, "need two whole windows");
    let window = |start: usize| {
        Tensor::<3>::from_data(
            burn::tensor::TensorData::new(
                a.window_io(start, t, &io),
                [1, t, LANES * io.io_dim()],
            ),
            &device,
        )
    };

    let mut cursors = ar_cursors(a.t_global());
    let mut caches = ar_caches(&cfg, 1, &device);
    for i in 0..2 {
        let primed = model.primed_rows(&cursors);
        assert_eq!(usize::from(i == 0), primed, "window {i}");
        assert_eq!(
            if i == 0 { 0 } else { latents + i * (t - 1) },
            cursors.stack,
            "window {i}: the trainer's closed-form offset"
        );
        let (out, caches_) = model.forward_regression(
            window(i * t),
            None,
            1.0,
            None,
            None,
            None,
            caches,
            &mut cursors,
            &io,
        );
        caches = caches_;
        let n = |t: Tensor<1>| t.into_scalar::<f32>();
        let scored = n(out.joint.active_count) + n(out.joint.silent_count);
        assert_eq!((LANES * (t - 1 + primed)) as f32, scored, "window {i}");
    }
    // the latents were spliced once, and the cursor counts them plus every tick fed since.
    assert_eq!(latents + 2 * (t - 1), cursors.stack);
}
