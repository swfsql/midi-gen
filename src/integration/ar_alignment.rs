//! Parse → stack-expand → **globally align** → model, end to end on a real (in-memory) song.
//!
//! The 16 lanes are expanded independently and are therefore *ragged*: a step where lane `i`
//! changes `cᵢ` fingers becomes `cᵢ` ticks. [`chord_plus_single_song`] makes the lanes
//! disagree on purpose — channel 0 strikes a 2-note chord (≥2 change ticks) while channel 1
//! strikes one note (1 tick) — so the grid must widen that step to `D = maxᵢ cᵢ` and FREEZE
//! channel 1 (repeat its settled tick) for the remainder. Getting this wrong misplaces every
//! lane downstream, and the model would train against a grid generation does not reproduce.

use super::*;
use crate::auto_regressive::model::LANES;

#[test]
fn a_widened_step_freezes_the_lane_that_settled_first() {
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);

    // the chord lane needs at least two change ticks somewhere.
    let widest = (0..a.plan.n_steps).map(|s| a.plan.d_of(s)).max().unwrap();
    assert!(
        widest >= 2,
        "the chord step must serialize into ≥2 ticks, got {widest}"
    );

    // wherever a lane runs out of changes before the step ends, the grid must repeat its
    // SETTLED tick (stack bit 0) rather than advance it.
    let mut froze_somewhere = false;
    let mut t = 0usize;
    for s in 0..a.plan.n_steps {
        let d = a.plan.d_of(s);
        for dd in 0..d {
            for c in 0..LANES {
                let (start, len) = a.plan.steps[c][s];
                let local = a.grid.locals[t * LANES + c] as usize;
                if dd < len {
                    assert_eq!(start + dd, local, "step {s} offset {dd} lane {c}");
                } else {
                    froze_somewhere = true;
                    assert_eq!(
                        start + len - 1,
                        local,
                        "a frozen lane must repeat its settled tick"
                    );
                    assert!(!a.plan.expanded[c][local].stack_bit);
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
    let primed = model.primed_rows(&cursors);
    let (output, _caches) = model.forward_regression(
        window,
        None,
        1.0,
        None,
        None,
        None,
        None,
        ar_caches(&cfg, 1, &device),
        &mut cursors,
        &io,
    );
    let loss = output.loss.into_scalar::<f32>();
    assert!(loss.is_finite() && loss > 0.0, "loss {loss}");
    // every lane-tick of the window is scored, split between the two frontier populations —
    // including the opening tick, which the primed start latents predict.
    let count = |t: Tensor<1>| t.into_scalar::<f32>();
    let total = count(output.joint.active_count) + count(output.joint.silent_count);
    assert_eq!((LANES * (a.t_global() - 1 + primed)) as f32, total);
}

#[test]
fn the_clock_freezes_across_a_stacked_step() {
    // The clock advances once per MUSICAL step, so every tick of a widened step shares one
    // position — that is what lets a stack land as a simultaneous chord at render time.
    let io = io_tiny();
    let a = aligned(chord_plus_single_song(), &io);
    let clock = a.window_clock(0, a.t_global());
    let mut t = 0usize;
    for s in 0..a.plan.n_steps {
        for _ in 0..a.plan.d_of(s) {
            assert_eq!(s, clock[t], "tick {t} must carry its step index");
            t += 1;
        }
    }
    // and it is monotonic, never skipping a step.
    assert!(clock.windows(2).all(|w| w[1] == w[0] || w[1] == w[0] + 1));
}
