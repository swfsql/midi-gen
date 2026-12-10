//! Reachability of a 100% frontier score against an oracle predictor with no weights.
//!
//! The curriculum raises the window cap when
//! `changed_stacked × changed_isolated ≥ frontier_threshold`.
//! If any lane tick in those populations could not reach 1.0, the curriculum would stall.
//! An unrepresentable target io, a misaligned shift, or a wrong key output head would cap
//! accuracy below 1.0.
//! Feeding ideal logits must therefore score every population, including `lead_in`, at 1.0.
//!
//! The oracle scales up [`logit_view`] of the target io, the same map that the rim copy uses.
//! The rest sentinel becomes a positive note-gate logit, one-hot axes enter softmax directly,
//! and bits center around zero, so argmax matches the target by construction.
//!
//! The negative control corrupts one lane tick and checks that its population drops by one
//! count, showing that the positive test scores real items.

use super::*;
use crate::auto_regressive::model::regression::regression_loss;
use crate::auto_regressive::model::{fold_lanes, logit_view};

/// Song covering every case that frontier populations distinguish.
/// It includes a stacked musical step and a lane that releases to silence (an isolated
/// changed tick with no active finger).
/// It also includes a holding melodic lane and the drum lane (flat drum-key output head).
fn mixed_song() -> Smf<'static> {
    Smf {
        header: Header::new(Format::Parallel, Timing::Metrical(u15::new(TPQN))),
        tracks: vec![vec![
            ev(0, tempo(500_000)),
            ev(0, note(0, 60, true)), // ch0: two notes ⇒ a stacked musical step
            ev(0, note(0, 64, true)),
            ev(0, note(1, 67, true)), // ch1: one note, released early ⇒ isolated silence
            ev(0, note(9, 36, true)), // ch9: a drum hit
            ev(192, note(1, 67, false)),
            ev(0, note(9, 36, false)),
            ev(192, note(0, 60, false)),
            ev(0, note(0, 64, false)),
            ev(192, note(0, 62, true)), // a lone re-entry ⇒ an isolated onset
            ev(192, note(0, 62, false)),
            ev(0, eot()),
        ]],
    }
}

/// Oracle logits for a folded target stream: scaled [`logit_view`] of each lane tick.
/// Note-gate and bit sigmoids saturate so argmax matches the targets by construction.
fn oracle_logits(targets_folded: Tensor<3>, io: &IoConfig) -> Tensor<3> {
    let [rows, seq, width] = targets_folded.dims();
    logit_view(
        targets_folded.reshape([rows * seq, width]),
        io.note_on_fingers,
        io.note_on_finger_width(),
        io.stack_width(),
        io.acting_width(),
        io.change_bins(),
    )
    .reshape([rows, seq, width])
    .mul_scalar(8.0)
}

/// `[LANES, 1]` mask marking the drum lane in the folded batch layout (`batch · LANES + lane`).
fn drum_rows(device: &Device) -> Tensor<2> {
    let flags: Vec<f32> = (0..LANES)
        .map(|r| f32::from(r == crate::song::instruments::DRUM_LANE))
        .collect();
    Tensor::<1>::from_data(burn::tensor::TensorData::new(flags, [LANES]), device).reshape([LANES, 1])
}

/// Metric-only frontier mask: `0.0` on lead-in target ticks (global tick `< LANES`), `1.0` after.
/// Target index `j` matches global tick `1 - primed + j`.
fn frontier_mask(targets: usize, primed: usize, device: &Device) -> Tensor<3> {
    let data: Vec<f32> = (0..targets)
        .map(|j| f32::from(1 - primed + j >= LANES))
        .collect();
    Tensor::<3>::from_data(
        burn::tensor::TensorData::new(data, [1, targets, 1]),
        device,
    )
    .repeat_dim(2, LANES)
    .reshape([1, targets, LANES])
}

/// Full metric output for one teacher-forced window, including the primed leading target.
fn scored(io: &IoConfig, corrupt: Option<(usize, usize)>) -> crate::auto_regressive::model::regression::RegressionOutputIo {
    let device = Device::default();
    let a = aligned(mixed_song(), io);
    let io_dim = io.io_dim();
    let t = a.t_global();
    let primed = 1; // start latents predict tick 0 of the window
    let targets_count = t - 1 + primed;
    let window = aligned_window(&a, io, &device);
    // Teacher-forced shift applied by `forward_regression`.
    let targets = window.narrow(1, 1 - primed, targets_count);
    let targets_folded = fold_lanes(targets, io_dim);
    let mut logits = oracle_logits(targets_folded.clone(), io);
    if let Some((tick, lane)) = corrupt {
        // Flip finger 0's note gate on one lane tick so one output head predicts the opposite.
        let [rows, seq, width] = logits.dims();
        let mut host: Vec<f32> = logits.into_data().iter::<f32>().collect();
        let at = (lane * seq + tick) * width;
        host[at] = -host[at];
        logits = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(host, [rows, seq, width]),
            &device,
        );
    }
    regression_loss(
        targets_folded,
        logits,
        1.0,
        None,
        None,
        None,
        Some(fold_lanes(frontier_mask(targets_count, primed, &device), 1)),
        Some(drum_rows(&device)),
        LANES,
        io,
    )
}

/// Host-side `(tick, lane, releases_to_silence, isolated)` for each changed target lane tick
/// after the lead-in.
///
/// `releases_to_silence` marks targets with no active finger, which carry the lowest loss
/// weight (`active_channel_loss_weight` keys on sounding targets).
/// `isolated` marks a tick whose entire musical step across all 16 lanes spans one global
/// tick.
fn changed_targets(io: &IoConfig) -> Vec<(usize, usize, bool, bool)> {
    let device = Device::default();
    let a = aligned(mixed_song(), io);
    let (io_dim, t) = (io.io_dim(), a.t_global());
    let host: Vec<f32> = aligned_window(&a, io, &device)
        .into_data()
        .iter::<f32>()
        .collect();
    let io_at = |tick: usize, lane: usize| {
        let at = (tick * LANES + lane) * io_dim;
        &host[at..at + io_dim]
    };
    // The io tail is `[... | stack | acting | change]`.
    let stack_at = io_dim - io.change_bins() - io.acting_width() - io.stack_width();
    let stack = |tick: usize, lane: usize| io_at(tick, lane)[stack_at] > 0.5;
    // Column 0 of each finger block is the rest sentinel, so all fingers rest when all set.
    let silent = |tick: usize, lane: usize| {
        (0..io.note_on_fingers).all(|f| io_at(tick, lane)[f * io.note_on_finger_width()] > 0.5)
    };
    let mut out = vec![];
    for tick in LANES..t {
        for lane in 0..LANES {
            // Compare musical content only, matching `regression::content_width`.
            // Scheduler columns move by construction, so comparing full io marks every tick.
            let changed = io_at(tick, lane)[..stack_at] != io_at(tick - 1, lane)[..stack_at];
            if changed {
                let isolated = !stack(tick, lane) && !stack(tick - 1, lane);
                out.push((tick, lane, silent(tick, lane), isolated));
            }
        }
    }
    out
}

#[test]
fn an_oracle_predictor_scores_every_joint_population_at_one_hundred_percent() {
    let io = io_tiny();
    let out = scored(&io, None);
    let n = |t: &Tensor<1>| t.clone().into_scalar::<f32>();
    let j = &out.joint;
    // Every population must reach 1.0.
    // A rate below 1.0 means some target lane tick cannot score right, stalling the curriculum.
    for (name, acc, count) in [
        ("active", &j.active_acc, &j.active_count),
        ("silent", &j.silent_acc, &j.silent_count),
        ("active_settled", &j.active_settled_acc, &j.active_settled_count),
        ("silent_settled", &j.silent_settled_acc, &j.silent_settled_count),
        ("changed", &j.changed_acc, &j.changed_count),
        ("changed_stacked", &j.changed_stacked_acc, &j.changed_stacked_count),
        ("changed_isolated", &j.changed_isolated_acc, &j.changed_isolated_count),
        ("lead_in", &j.lead_in_acc, &j.lead_in_count),
    ] {
        assert!(n(count) > 0.0, "{name} is empty: the test song does not cover it");
        assert_eq!(1.0, n(acc), "{name} cannot reach 100% against a perfect predictor");
    }
    // Thus the curriculum frontier product reaches 1.0 and clears the frontier threshold.
    assert_eq!(
        1.0,
        n(&j.changed_stacked_acc) * n(&j.changed_isolated_acc),
        "the frontier product must be reachable"
    );
    // Check that the frontier population includes both hard cases:
    // a drum lane tick (flat drum-key output head) and a release to silence.
    let changed = changed_targets(&io);
    assert!(
        changed
            .iter()
            .any(|(_, lane, _, _)| *lane == crate::song::instruments::DRUM_LANE),
        "the frontier population must include a drum lane-tick"
    );
    assert!(
        changed.iter().any(|(_, _, silent, _)| *silent),
        "the frontier population must include a release to full silence"
    );
    // Both frontier splits must stay non-empty so the product cannot pass vacuously.
    // The global stack bit marks every tick of a multi-change musical step.
    // Thus `isolated` holds only when a musical step spans one tick across all 16 lanes.
    assert!(changed.iter().any(|(_, _, _, isolated)| *isolated));
    assert!(changed.iter().any(|(_, _, _, isolated)| !*isolated));
}

#[test]
fn one_corrupted_lane_tick_costs_its_population_exactly_one_count() {
    // Negative control: corrupt one isolated lane tick's note gate.
    // Its population must drop by one count while other populations stay unchanged.
    let io = io_tiny();
    // Pick a release to silence, the lowest-weighted changed shape.
    let (tick, lane, _, _) = *changed_targets(&io)
        .iter()
        .find(|(_, _, silent, isolated)| *silent && *isolated)
        .expect("the test song must contain an isolated release to silence");
    let base = scored(&io, None);
    // The frontier mask shifts target index by `primed`, so global tick `t` maps to target `t`.
    let hurt = scored(&io, Some((tick, lane)));
    let n = |t: &Tensor<1>| t.clone().into_scalar::<f32>();
    let count = n(&base.joint.changed_isolated_count);
    assert!(count > 0.0);
    assert_eq!(
        (count - 1.0) / count,
        n(&hurt.joint.changed_isolated_acc),
        "one corrupted isolated lane-tick must cost exactly one count"
    );
    assert_eq!(
        count,
        n(&hurt.joint.changed_isolated_count),
        "corrupting a prediction must not move the population itself"
    );
    assert_eq!(1.0, n(&hurt.joint.lead_in_acc), "the lead-in was not touched");
}

#[test]
fn the_scheduler_head_scores_one_actor_per_tick_and_its_slot() {
    // The acting output head is global rather than per-lane: 16 acting columns plus a 17th
    // "nothing moves" outcome form one categorical, and `change` chains off it.
    // Two properties must hold for the scheduler metrics to stay valid:
    //
    // 1. `change_count` equals `acting_moving_count` (one acting lane tick per moving tick).
    // 2. The oracle scores both at 100%, because each moving tick names one lane and one
    //    change slot.
    let io = io_tiny();
    let out = scored(&io, None);
    let n = |t: &Tensor<1>| t.clone().into_scalar::<f32>();
    let s = &out.schedule;

    assert!(
        n(&s.acting_moving_count) > 0.0,
        "the window must move some lane"
    );
    assert_eq!(
        n(&s.acting_moving_count),
        n(&s.change_count),
        "a moving tick names exactly one lane, and that lane names exactly one slot"
    );
    // One lane tick per moving tick, not one per lane.
    assert!(n(&s.change_count) < (LANES as f32) * n(&s.acting_moving_count));

    assert_eq!(1.0, n(&s.acting_acc));
    assert_eq!(1.0, n(&s.acting_acc_moving));
    assert_eq!(1.0, n(&s.change_acc));
}
