//! End-to-end training forward and backward: [`IoAr::forward_regression`] on a real parsed song.
//!
//! One call runs the full objective.
//! The teacher-forced shift pairs tick `t` with target `t + 1`, folds the 16 lanes into the
//! batch axis, and scores every output head.
//! These tests pin wiring that unit tests miss: gradients reach both rims and the shared
//! alphabets.
//! Metric populations partition the window, and consecutive windows advance the class-latent
//! cursors as the trainer expects.
//! The backward tests train on [`balanced_device`], the device that the binary uses.

use super::*;
use crate::auto_regressive::model::LANES;

#[test]
fn the_teacher_forced_loss_backpropagates_into_both_shared_alphabets() {
    let device = balanced_device();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);

    let (out, _caches) = model.forward_regression(
        // Build the window as a plain constant, as the trainer does.
        aligned_window(&a, &io, &device.clone().inner()),
        None,
        1.0,
        None,
        None,
        None,
        None,
        ar_caches(&model, 1, &device),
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
    has_grad(
        "early_out_proj",
        &model.early_out_proj.as_ref().unwrap().weight,
    );
    // All 16 lanes share the lane alphabet.
    has_grad("lane_in", &model.lane_in.as_ref().unwrap().weight);
    has_grad("lane_out", &model.lane_out.as_ref().unwrap().weight);
    // All fingers and lanes share the finger alphabet.
    // Every finger of every lane contributes gradients to pitch-class, octave, and drum weights.
    has_grad("finger_embed", &model.finger_embed.as_ref().unwrap().weight);
    has_grad(
        "finger_unembed",
        &model.finger_unembed.as_ref().unwrap().weight,
    );
    // Chained-head interactions start at zero, so gradients must push them off zero.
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
    // The rim-copy scale is trainable, and rim gates choose when it applies.
    let beta = model.rim_copy_scale.as_ref().unwrap();
    assert!(
        beta.val().grad(&grads).is_some(),
        "rim_copy_scale got no gradient"
    );
}

#[test]
fn a_fully_shared_model_trains_through_its_single_copy_of_each_weight() {
    // Tied pairs collapse two maps into one parameter.
    // Lane-address factorization replaces 16 lane rim blocks with per-lane addresses into one
    // shared bottleneck.
    // Gradients must reach every remaining weight, including tied maps shared by both rims and
    // output scales that restore output magnitude.
    let device = balanced_device();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config_shared(&io);
    let model = cfg.init(&device);

    // The mirrored sides hold no weights when tied.
    assert!(model.finger_unembed.is_none());
    assert!(model.lane_out.is_none());
    assert!(model.early_out_proj.is_none());
    assert!(model.lane_addr_out.is_none());

    let (out, _caches) = model.forward_regression(
        // Build the window as a plain constant, as the trainer does.
        aligned_window(&a, &io, &device.clone().inner()),
        None,
        1.0,
        None,
        None,
        None,
        None,
        ar_caches(&model, 1, &device),
        &mut ar_cursors(a.t_global()),
        &io,
    );
    assert!(all_finite(&out.loss));
    let grads = out.loss.backward();

    let has_grad = |name: &str, t: Tensor<2>| {
        let g = t
            .grad(&grads)
            .unwrap_or_else(|| panic!("{name} got no gradient"));
        assert!(all_finite(&g), "{name} gradient is not finite");
    };
    // Owners of the three tied pairs each carry gradients from both rims.
    has_grad(
        "finger_embed (tied both ways)",
        model.finger_embed.as_ref().unwrap().weight.val(),
    );
    has_grad(
        "lane_in (tied both ways)",
        model.lane_in.as_ref().unwrap().weight.val(),
    );
    has_grad("in_proj (tied both ways)", model.in_proj.weight.val());
    // Per-lane addresses also serve as per-lane output reads under `tie_rims`.
    assert!(
        model
            .lane_addr_in
            .as_ref()
            .unwrap()
            .val()
            .grad(&grads)
            .is_some(),
        "lane_addr_in got no gradient"
    );
    // Output scales and biases for the tied projections.
    for (name, tied) in [
        ("finger", &model.finger_unembed_tied),
        ("lane", &model.lane_out_tied),
        ("rim", &model.early_out_tied),
    ] {
        let tied = tied.as_ref().unwrap();
        assert!(
            tied.scale.val().grad(&grads).is_some(),
            "the {name} output map's scale got no gradient"
        );
        assert!(
            tied.bias.as_ref().unwrap().val().grad(&grads).is_some(),
            "the {name} output map's bias got no gradient"
        );
    }
}

#[test]
fn the_metric_populations_partition_the_window() {
    let device = Device::default();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);

    let mut cursors = ar_cursors(a.t_global());
    // The start latents predict tick 0 of the window, so tick 0 counts as a target.
    let primed = model.primed_predictions(&cursors);
    let (out, _caches) = model.forward_regression(
        aligned_window(&a, &io, &device),
        None,
        1.0,
        None,
        None,
        None,
        None,
        ar_caches(&model, 1, &device),
        &mut cursors,
        &io,
    );
    let n = |t: &Tensor<1>| t.clone().into_scalar::<f32>();
    let j = &out.joint;
    let targets = (LANES * (a.t_global() - 1 + primed)) as f32;
    // Note-bearing plus silent covers every lane tick once.
    assert_eq!(targets, n(&j.active_count) + n(&j.silent_count));
    // Stacked plus isolated partitions the changed-tick population.
    assert_eq!(
        n(&j.changed_count),
        n(&j.changed_stacked_count) + n(&j.changed_isolated_count)
    );
    // Settled populations are subsets of their parent populations.
    assert!(n(&j.active_settled_count) <= n(&j.active_count));
    assert!(n(&j.silent_settled_count) <= n(&j.silent_count));
    // This song stacks two notes, so the stacked population is non-empty.
    assert!(n(&j.changed_stacked_count) > 0.0);
    // With no frontier mask, the metric withholds nothing from the frontier.
    assert_eq!(0.0, n(&j.lead_in_count));

    // Voiced and muted lane counts partition the window and its rest fingers.
    // That lets the trainer report voiced and muted rates as parts of one total.
    let (v, m) = (&out.note_on.silence_voiced, &out.note_on.silence_muted);
    assert_eq!(targets, n(&v.lane_ticks) + n(&m.lane_ticks));
    assert_eq!(
        n(&out.note_on.rest_count),
        n(&v.rest_count) + n(&m.rest_count)
    );
    // This song voices some lanes and mutes others, so both populations are non-empty.
    // The trainer's empty-population guard relies on handling both cases.
    assert!(n(&v.lane_ticks) > 0.0);
    assert!(n(&m.lane_ticks) > 0.0);
}

#[test]
fn the_frontier_mask_moves_ticks_from_the_frontier_to_the_lead_in_series() {
    // Lead-in exclusion contract: a withheld target tick leaves all three `changed`
    // populations and appears under `lead_in`.
    // Total changed ticks stay conserved, nothing disappears, and the loss stays identical
    // because the mask affects metrics only.
    let device = Device::default();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);
    let window = aligned_window(&a, &io, &device);
    let targets = a.t_global() - 1 + model.primed_predictions(&ar_cursors(a.t_global()));
    let n = |t: &Tensor<1>| t.clone().into_scalar::<f32>();

    let run = |withheld: usize| {
        // Zero on the first `withheld` target ticks (the lead-in shape), 1.0 after.
        let mask = (withheld > 0).then(|| {
            let data: Vec<f32> = (0..targets)
                .flat_map(|j| std::iter::repeat_n(f32::from(j >= withheld), LANES))
                .collect();
            Tensor::<3>::from_data(
                burn::tensor::TensorData::new(data, [1, targets, LANES]),
                &device,
            )
        });
        let (out, _c) = model.forward_regression(
            window.clone(),
            None,
            1.0,
            None,
            None,
            None,
            mask,
            ar_caches(&model, 1, &device),
            &mut ar_cursors(a.t_global()),
            &io,
        );
        out
    };

    let base = run(0);
    let masked = run(2);
    let (b, m) = (&base.joint, &masked.joint);

    // `lead_in` holds the changed subset of withheld ticks, because holds remain free under the
    // rim copy and stay outside frontier populations.
    // Thus `lead_in` is non-empty and bounded by the withheld lane ticks.
    assert!(n(&m.lead_in_count) > 0.0);
    assert!(n(&m.lead_in_count) <= (2 * LANES) as f32);
    assert_eq!(0.0, n(&b.lead_in_count));
    // Total changed ticks stay conserved: `lead_in` receives what the frontier drops.
    assert_eq!(
        n(&b.changed_count),
        n(&m.changed_count) + n(&m.lead_in_count)
    );
    // Stacked and isolated still partition the remaining frontier ticks.
    assert_eq!(
        n(&m.changed_count),
        n(&m.changed_stacked_count) + n(&m.changed_isolated_count)
    );
    // The frontier mask affects metrics only, so the loss stays unchanged.
    assert_eq!(
        base.loss.clone().into_scalar::<f32>(),
        masked.loss.clone().into_scalar::<f32>()
    );
    // Populations outside the frontier stay unchanged.
    assert_eq!(n(&b.active_count), n(&m.active_count));
    assert_eq!(n(&b.silent_count), n(&m.silent_count));
}

#[test]
fn a_zero_validity_mask_removes_a_tick_from_both_the_loss_and_the_metrics() {
    // Tail-fill contract: a target tick masked to 0 moves neither loss nor population counts.
    // `weighted_mean` drops zero-weight elements from numerator and denominator without diluting
    // remaining ticks.
    let device = Device::default();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);
    let window = aligned_window(&a, &io, &device);
    let targets = a.t_global() - 1 + model.primed_predictions(&ar_cursors(a.t_global()));

    let run = |mask: Option<Tensor<3>>| {
        let (out, _c) = model.forward_regression(
            window.clone(),
            None,
            1.0,
            mask,
            None,
            None,
            None,
            ar_caches(&model, 1, &device),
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
    // An all-ones mask matches having no mask.
    let (loss_none, count_none) = run(None);
    assert!((loss_full - loss_none).abs() < 1e-5);
    assert_eq!(count_full, count_none);

    // Masking the last target tick removes 16 lane ticks from the populations.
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
    // The trainer carries one cursor state across a song's windows and checks its offset with
    // `start_latents + i · (window_ticks − 1)`.
    // Start latents fire on window 0 and add one leading target.
    // Every later window runs a plain teacher-forced shift from where the prior window stopped.
    let device = Device::default();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);
    let latents = model.start_latents();
    assert!(latents > 0, "the default config carries the bootstrap");

    // Two windows at stride `t - 1` (`TrainingConfig::window_start`) overlap by one tick.
    // Window 0 uses its closing tick as a target only, so window 1 opens on that tick as input.
    // The cursor counts fed ticks (`t - 1` per window), so the test checks the overlap directly.
    let t = 3;
    assert!(a.t_global() >= 2 * t - 1, "need two whole windows");
    let window = |start: usize| {
        Tensor::<3>::from_data(
            burn::tensor::TensorData::new(a.window_io(start, t, &io), [1, t, LANES * io.io_dim()]),
            &device,
        )
    };

    // Window 0's last input tick is `t - 2`, so window 1 opens on `t - 1` (window 0's
    // closing target tick).
    let diff = (window(0).narrow(1, t - 1, 1) - window(t - 1).narrow(1, 0, 1))
        .abs()
        .max()
        .into_scalar::<f32>();
    assert_eq!(0.0, diff, "the windows must overlap by exactly one grid tick");

    let mut cursors = ar_cursors(a.t_global());
    let mut caches = ar_caches(&model, 1, &device);
    for i in 0..2 {
        let primed = model.primed_predictions(&cursors);
        assert_eq!(usize::from(i == 0), primed, "window {i}");
        assert_eq!(
            if i == 0 { 0 } else { latents + i * (t - 1) },
            cursors.stack,
            "window {i}: the trainer's closed-form offset"
        );
        let (out, caches_) = model.forward_regression(
            window(i * (t - 1)),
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
        caches = caches_;
        let n = |t: Tensor<1>| t.into_scalar::<f32>();
        let scored = n(out.joint.active_count) + n(out.joint.silent_count);
        assert_eq!((LANES * (t - 1 + primed)) as f32, scored, "window {i}");
    }
    // Start latents fired once, and the cursor counts them plus every fed tick.
    assert_eq!(latents + 2 * (t - 1), cursors.stack);
}

