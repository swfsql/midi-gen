//! The grid alignment from an in-memory song to a model forward and loss.
//!
//! [`expand_lane`] expands each of the 16 lanes on its own.
//! A musical step where lane `i` changes `cᵢ` change slots becomes `cᵢ` ticks.
//! The grid serializes the lanes against each other, so musical step `s` spans `D = Σᵢ cᵢ`
//! ticks (at least 1).
//! The lanes take turns in ascending index, and each lane freezes outside its own turn.
//!
//! [`chord_plus_single_song`] gives channel 0 two simultaneous notes and channel 1 a single note.
//! An alignment bug misplaces downstream lanes, so training and rollout would disagree.

use super::*;
use crate::auto_regressive::model::LANES;

#[test]
fn a_widened_musical_step_freezes_the_lane_that_settled_first() {
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);

    // Channel 0 needs at least two change ticks.
    let widest = (0..a.plan.n_musical_steps).map(|s| a.plan.d_of(s)).max().unwrap();
    assert!(
        widest >= 2,
        "the stacked musical step must serialize into ≥2 ticks, got {widest}"
    );

    // Outside its own turn, a lane must hold one lane tick.
    // It holds the waiting tick before its turn, and its settled tick after its turn.
    let mut froze_somewhere = false;
    let mut t = 0usize;
    for s in 0..a.plan.n_musical_steps {
        let d = a.plan.d_of(s);
        let mut offsets = [0usize; LANES];
        let mut acc = 0usize;
        for (c, off) in offsets.iter_mut().enumerate() {
            *off = acc;
            acc += a.plan.musical_steps[c][s].changes;
        }
        for dd in 0..d {
            for (c, &offset) in offsets.iter().enumerate() {
                let span = a.plan.musical_steps[c][s];
                let local = a.grid.locals[t * LANES + c] as usize;
                if dd >= offset && dd < offset + span.changes {
                    assert_eq!(
                        span.change(dd - offset),
                        local,
                        "musical step {s} offset {dd} lane {c}"
                    );
                    assert!(a.plan.expanded[c][local].change.is_some());
                } else {
                    froze_somewhere = true;
                    let want = if dd < offset {
                        span.waiting()
                    } else {
                        span.settled()
                    };
                    assert_eq!(want, local, "a held lane must repeat a settled tick");
                }
            }
            t += 1;
        }
    }
    assert!(froze_somewhere, "the test song must exercise a freeze");
    assert_eq!(t, a.t_global());
}

#[test]
fn the_aligned_grid_drives_a_real_forward_and_loss() {
    let device = Device::default();
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    assert!(a.t_global() >= 2, "need at least one teacher-forced pair");

    let cfg = tiny_io_ar_config(&io);
    let model = cfg.init(&device);
    let window = aligned_window(&a, &io, &device);
    assert_eq!([1, a.t_global(), LANES * io.io_dim()], window.dims());

    let mut cursors = ar_cursors(a.t_global());
    let primed = model.primed_predictions(&cursors);
    let (output, _caches) = model.forward_regression(
        window,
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
    let loss = output.loss.into_scalar::<f32>();
    assert!(loss.is_finite() && loss > 0.0, "loss {loss}");
    // The loss scores every lane tick of the window, including tick 0 from the start latents.
    // The two frontier populations split that total count.
    let count = |t: Tensor<1>| t.into_scalar::<f32>();
    let total = count(output.joint.active_count) + count(output.joint.silent_count);
    assert_eq!((LANES * (a.t_global() - 1 + primed)) as f32, total);
}

#[test]
fn the_clock_freezes_across_a_stacked_musical_step() {
    // The clock advances once per musical step.
    // Every tick of a widened musical step keeps that position, so stacked notes render together.
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let clock = a.window_clock(0, a.t_global());
    let mut t = 0usize;
    for s in 0..a.plan.n_musical_steps {
        for _ in 0..a.plan.d_of(s) {
            assert_eq!(s, clock[t], "tick {t} must carry its musical step index");
            t += 1;
        }
    }
    // The clock is non-decreasing and advances by at most 1.
    assert!(clock.windows(2).all(|w| w[1] == w[0] || w[1] == w[0] + 1));
}
