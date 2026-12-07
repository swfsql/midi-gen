//! End-to-end **training** path: [`IoAr::forward_regression`] on a real parsed song.
//!
//! This is the whole objective wired up on one forward: the teacher-forced shift pairs input
//! tick `t` with target tick `t+1`, the 16 lanes are folded into the batch axis, and every
//! output head (note-gate×key note-on, restrike, stack bit, instrument) scores the same window.
//! What is pinned here is the wiring the unit tests cannot see: that the loss backpropagates
//! to both rims, that the shared alphabets carry gradient from every lane, that the metric
//! populations partition the window exactly, and that a song's consecutive windows carry the
//! class-latent cursor the way the trainer's loop assumes. The backward tests run on
//! [`balanced_device`], the device the binary trains on.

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
        // a plain constant, as the trainer builds a window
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
    // the io alphabet shared across the 16 lane slots — the whole point of factoring it.
    has_grad("lane_in", &model.lane_in.as_ref().unwrap().weight);
    has_grad("lane_out", &model.lane_out.as_ref().unwrap().weight);
    // the coordinate alphabet shared across fingers AND lanes: one gradient here is every
    // finger of every lane contributing to the same pitch-class / octave / drum directions.
    has_grad("finger_embed", &model.finger_embed.as_ref().unwrap().weight);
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
    // the rim copy's scale is trainable too (the rim gates decide *when* it applies).
    let beta = model.rim_copy_scale.as_ref().unwrap();
    assert!(
        beta.val().grad(&grads).is_some(),
        "rim_copy_scale got no gradient"
    );
}

#[test]
fn a_fully_shared_model_trains_through_its_single_copy_of_each_weight() {
    // Every tie collapses a pair of maps into one Param, and the lane-address factorization
    // replaces 16 independent rim blocks with a per-lane address into one shared bottleneck.
    // What must survive all of that: the loss still reaches every remaining weight, including
    // the ones that are now doing double duty (a tied map gets gradient from BOTH rims) and
    // the per-output-map scales that buy the output magnitude back.
    let device = balanced_device();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config_shared(&io);
    let model = cfg.init(&device);

    // the mirrored sides own no weights at all — that is the tie.
    assert!(model.finger_unembed.is_none());
    assert!(model.lane_out.is_none());
    assert!(model.early_out_proj.is_none());
    assert!(model.lane_addr_out.is_none());

    let (out, _caches) = model.forward_regression(
        // a plain constant, as the trainer builds a window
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
    // the owners of the three tied pairs: each now carries its rim's gradient AND its twin's.
    has_grad(
        "finger_embed (tied both ways)",
        model.finger_embed.as_ref().unwrap().weight.val(),
    );
    has_grad(
        "lane_in (tied both ways)",
        model.lane_in.as_ref().unwrap().weight.val(),
    );
    has_grad("in_proj (tied both ways)", model.in_proj.weight.val());
    // the per-lane addresses, which are also the per-lane reads under `tie_rims`.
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
    // and the insurance scalars.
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
    // the start latents predict the window's opening tick, so it is a target too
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
    // note-bearing + silent covers every lane-tick exactly once …
    assert_eq!(targets, n(&j.active_count) + n(&j.silent_count));
    // … and so does the changed/stacked/isolated split of the changed-tick population.
    assert_eq!(
        n(&j.changed_count),
        n(&j.changed_stacked_count) + n(&j.changed_isolated_count)
    );
    // the settled populations are subsets of their parents.
    assert!(n(&j.active_settled_count) <= n(&j.active_count));
    assert!(n(&j.silent_settled_count) <= n(&j.silent_count));
    // this song stacks a chord, so the hard population is non-empty.
    assert!(n(&j.changed_stacked_count) > 0.0);
    // no frontier mask ⇒ nothing is withheld from the frontier.
    assert_eq!(0.0, n(&j.lead_in_count));

    // The silence split partitions the same window at the real io width: every scored
    // lane-tick lands in exactly one of the two lane kinds, and so does every rest finger.
    // (`voiced + muted = the aggregate` is what lets the trainer report the two as a
    // decomposition of one number rather than as two unrelated series.)
    let (v, m) = (&out.note_on.silence_voiced, &out.note_on.silence_muted);
    assert_eq!(targets, n(&v.lane_ticks) + n(&m.lane_ticks));
    assert_eq!(
        n(&out.note_on.rest_count),
        n(&v.rest_count) + n(&m.rest_count)
    );
    // this song sounds on some lanes and not others, so neither population is empty —
    // which is the case the trainer's empty-population check has to survive.
    assert!(n(&v.lane_ticks) > 0.0);
    assert!(n(&m.lane_ticks) > 0.0);
}

#[test]
fn the_frontier_mask_moves_ticks_from_the_frontier_to_the_lead_in_series() {
    // The lead-in exclusion contract. A withheld target tick must leave all three `changed`
    // populations (the curriculum's decision variable) and reappear under `lead_in`, with the
    // total changed population conserved — the frontier stops looking, nothing is hidden, and the
    // loss is untouched (the mask is metric-only).
    let device = Device::default();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);
    let window = aligned_window(&a, &io, &device);
    let targets = a.t_global() - 1 + model.primed_predictions(&ar_cursors(a.t_global()));
    let n = |t: &Tensor<1>| t.clone().into_scalar::<f32>();

    let run = |withheld: usize| {
        // 0.0 on the first `withheld` target ticks (the lead-in's shape), 1.0 after.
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

    // `lead_in` is the CHANGED subset of the withheld ticks (holds there are still free under
    // the rim copy and belong in no frontier population), so it is non-empty but bounded by
    // the withheld lane-ticks.
    assert!(n(&m.lead_in_count) > 0.0);
    assert!(n(&m.lead_in_count) <= (2 * LANES) as f32);
    assert_eq!(0.0, n(&b.lead_in_count));
    // … the changed population is conserved: what the frontier dropped, `lead_in` picked up.
    assert_eq!(
        n(&b.changed_count),
        n(&m.changed_count) + n(&m.lead_in_count)
    );
    // … and the split still partitions what remains.
    assert_eq!(
        n(&m.changed_count),
        n(&m.changed_stacked_count) + n(&m.changed_isolated_count)
    );
    // the mask is metric-only: the loss must not move by so much as a float.
    assert_eq!(
        base.loss.clone().into_scalar::<f32>(),
        masked.loss.clone().into_scalar::<f32>()
    );
    // the populations the frontier does NOT read are untouched.
    assert_eq!(n(&b.active_count), n(&m.active_count));
    assert_eq!(n(&b.silent_count), n(&m.silent_count));
}

#[test]
fn a_zero_validity_mask_removes_a_tick_from_both_the_loss_and_the_metrics() {
    // The tail-fill contract: a target tick masked to 0 must not move the loss and must
    // not be counted by any population — `weighted_mean` drops it from numerator AND
    // denominator, so the remaining ticks are not diluted either.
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

    // Two whole windows out of the song's grid, at the trainer's own stride
    // (`TrainingConfig::window_start`): `t - 1`, so they OVERLAP BY ONE TICK. A window's
    // closing tick is a target only, so it has to open the next window as its first input or
    // the fed stream skips it. (The cursor assertion below is blind to that — it counts ticks
    // FED, which is `t - 1` per window at any stride — so the overlap is asserted directly.)
    let t = 3;
    assert!(a.t_global() >= 2 * t - 1, "need two whole windows");
    let window = |start: usize| {
        Tensor::<3>::from_data(
            burn::tensor::TensorData::new(a.window_io(start, t, &io), [1, t, LANES * io.io_dim()]),
            &device,
        )
    };

    // The overlap, directly: window 0's last INPUT tick is `t - 2`, so window 1 must open on
    // `t - 2 + 1` — i.e. window 0's closing tick, which it only ever saw as a target.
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
    // the latents were spliced once, and the cursor counts them plus every tick fed since.
    assert_eq!(latents + 2 * (t - 1), cursors.stack);
}

