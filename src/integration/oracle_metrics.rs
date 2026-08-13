//! **Is a perfect score reachable?** — the frontier populations scored against an *oracle*
//! predictor built by construction, with no trained (or even initialized) weights anywhere.
//!
//! The curriculum gates on `changed_stacked × changed_isolated ≥ frontier_gate`, so if any
//! lane-tick in those populations were impossible to score correct — an unrepresentable
//! target row, a shift that pairs a prediction with the wrong tick, a lane scored against the
//! wrong key head, a mask that keeps a tick the model was never asked to predict — the gate
//! would deadlock and *look* like a model that refuses to learn one stubborn tick. This
//! pins that the ceiling is really 100%: feed the metrics the ideal logits and every
//! population, including the withheld `lead_in` one, must read exactly 1.0.
//!
//! The oracle is [`logit_view`] of the target row — the same fixed map the structural rim
//! copy uses to re-emit a tick — scaled up. It is not a model output and needs no weights:
//! the rest sentinel becomes a positive ON-gate logit, each one-hot passes straight through
//! into its softmax, and the bits get centered, so every argmax lands on the target by
//! definition.
//!
//! The negative control below keeps the positive test honest: corrupt exactly one lane-tick
//! and the population it belongs to must drop by exactly one count, so a vacuous "everything
//! is 1.0 because nothing is scored" cannot pass.

use super::*;
use crate::auto_regressive::model::regression::regression_loss;
use crate::auto_regressive::model::{fold_lanes, logit_view};

/// A song exercising every structure the frontier populations distinguish: a chord (a step
/// that serializes into a stack), a lane that releases to **full silence** (an isolated
/// changed tick whose target has no active finger — the least-weighted target in the loss),
/// a second melodic lane that keeps sounding across it, and the drum lane (scored against the
/// flat percussion head instead of pitch class × octave).
fn mixed_song() -> Smf<'static> {
    Smf {
        header: Header::new(Format::Parallel, Timing::Metrical(u15::new(TPQN))),
        tracks: vec![vec![
            ev(0, tempo(500_000)),
            ev(0, note(0, 60, true)), // ch0: a chord ⇒ a stacked step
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

/// The oracle's logits for a folded target stream: [`logit_view`] row by row, scaled so the
/// gate and bit sigmoids saturate. Argmax-exact against the targets by construction.
fn oracle_logits(targets_folded: Tensor<3>, io: &IoConfig) -> Tensor<3> {
    let [rows, seq, width] = targets_folded.dims();
    logit_view(
        targets_folded.reshape([rows * seq, width]),
        io.note_on_fingers,
        io.note_on_finger_width(),
        io.stack_width(),
    )
    .reshape([rows, seq, width])
    .mul_scalar(8.0)
}

/// `[LANES, 1]` — which folded batch row is the drum lane, exactly as `forward_regression`
/// builds it (`fold_lanes` lays rows out as `batch · LANES + lane`).
fn drum_rows(device: &Device) -> Tensor<2> {
    let flags: Vec<f32> = (0..LANES)
        .map(|r| f32::from(r == crate::song::instruments::DRUM_LANE))
        .collect();
    Tensor::<1>::from_data(burn::tensor::TensorData::new(flags, [LANES]), device).reshape([LANES, 1])
}

/// The trainer's metric-only frontier mask: `0.0` on the opening lead-in's target ticks
/// (global tick `< LANES`), `1.0` after. Target index `j` is global tick `1 - primed + j`.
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

/// Everything the trainer feeds the metrics for one window, teacher-forced with the primed
/// leading target the start latents supply.
fn scored(io: &IoConfig, corrupt: Option<(usize, usize)>) -> crate::auto_regressive::model::regression::RegressionOutputIo {
    let device = Device::default();
    let a = aligned(mixed_song(), io);
    let io_dim = io.io_dim();
    let t = a.t_global();
    let primed = 1; // the start latents predict the window's opening tick
    let targets_count = t - 1 + primed;
    let window = aligned_window(&a, io, &device);
    // the teacher-forced shift `forward_regression` applies
    let targets = window.narrow(1, 1 - primed, targets_count);
    let targets_folded = fold_lanes(targets, io_dim);
    let mut logits = oracle_logits(targets_folded.clone(), io);
    if let Some((tick, lane)) = corrupt {
        // flip finger 0's gate on one lane-tick: whatever the target says, predict the
        // opposite. One lane-tick, one head — the smallest possible miss.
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
        io,
    )
}

/// Host-side `(tick, lane, releases_to_silence)` of every target lane-tick in the
/// **changed & isolated** population past the lead-in — the population the curriculum gates
/// on and the one a stalled run pins one short. The flag marks the ticks whose target has no
/// active finger at all: the release the structural copy argues against and the loss weighs
/// least (`active_channel_loss_weight` keys off the target bearing a note), so it is the
/// coverage this file most needs to keep.
fn isolated_targets(io: &IoConfig) -> Vec<(usize, usize, bool)> {
    let device = Device::default();
    let a = aligned(mixed_song(), io);
    let (io_dim, t) = (io.io_dim(), a.t_global());
    let host: Vec<f32> = aligned_window(&a, io, &device)
        .into_data()
        .iter::<f32>()
        .collect();
    let row = |tick: usize, lane: usize| {
        let at = (tick * LANES + lane) * io_dim;
        &host[at..at + io_dim]
    };
    let stack = |tick: usize, lane: usize| row(tick, lane)[io_dim - 1] > 0.5;
    // column 0 of each finger block is the REST sentinel, so "all fingers rest" = all set.
    let silent = |tick: usize, lane: usize| {
        (0..io.note_on_fingers).all(|f| row(tick, lane)[f * io.note_on_finger_width()] > 0.5)
    };
    let mut out = vec![];
    for tick in LANES..t {
        for lane in 0..LANES {
            let changed = row(tick, lane) != row(tick - 1, lane);
            if changed && !stack(tick, lane) && !stack(tick - 1, lane) {
                out.push((tick, lane, silent(tick, lane)));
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
    // Every population must be reachable — a rate below 1.0 here means some target row
    // cannot be scored correct even by the row itself, and the curriculum would gate on a
    // ceiling it can never touch.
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
        assert!(n(count) > 0.0, "{name} is empty — the test song stopped covering it");
        assert_eq!(1.0, n(acc), "{name} cannot reach 100% against a perfect predictor");
    }
    // …so the curriculum's decision variable is 1.0 and the gate is clearable.
    assert_eq!(
        1.0,
        n(&j.changed_stacked_acc) * n(&j.changed_isolated_acc),
        "the frontier product must be reachable"
    );
    // The coverage the assertions above are worth only if the gated population really
    // contains the hard shapes: a drum lane-tick (scored against the flat percussion head,
    // not pitch class × octave) and a release to full silence.
    let isolated = isolated_targets(&io);
    assert!(
        isolated
            .iter()
            .any(|(_, lane, _)| *lane == crate::song::instruments::DRUM_LANE),
        "the gated population must include a drum lane-tick"
    );
    assert!(
        isolated.iter().any(|(_, _, silent)| *silent),
        "the gated population must include a release to full silence"
    );
}

#[test]
fn one_corrupted_lane_tick_costs_its_population_exactly_one_count() {
    // The negative control for the test above: if the populations were vacuous (nothing
    // actually scored), a deliberate miss would not move them. Corrupt one isolated
    // lane-tick's gate and that population must lose exactly one count's worth of rate,
    // while the stacked one — and the loss's own accounting — stay put.
    let io = io_tiny();
    // pick a release to full silence — the exact shape a stalled run leaves unlearned.
    let (tick, lane, _) = *isolated_targets(&io)
        .iter()
        .find(|(_, _, silent)| *silent)
        .expect("the test song must contain an isolated release to silence");
    let base = scored(&io, None);
    // the frontier mask shifts target index by the primed row: global tick t ⇒ target t.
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
