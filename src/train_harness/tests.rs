//! The unit tests of the pure harness helpers (no model, no filesystem). The save and resume
//! helpers are thin wrappers over the `cli` primitives, which have their own tests. Thus these
//! tests pin only the decision logic (`checkpoint_due`, `runtime_capped`).

use super::*;
use std::time::Duration;

/// A `tokio::time::Instant` `secs` in the past (so `.elapsed()` ≈ `secs`), with no runtime.
fn ago(secs: u64) -> Instant {
    Instant::now() - Duration::from_secs(secs)
}

#[test]
fn checkpoint_due_forces_the_first_epoch_of_this_process() {
    // epoch == initial_epoch + 1 ⇒ due, even with a timer that just reset and a huge interval.
    assert!(checkpoint_due(3, 2, 10, 10_000, &ago(0), true));
}

#[test]
fn checkpoint_due_forces_the_final_epoch() {
    // epoch == num_epochs ⇒ due, even in the middle of the interval.
    assert!(checkpoint_due(10, 2, 10, 10_000, &ago(0), true));
}

#[test]
fn checkpoint_due_epoch_forcings_fire_only_on_the_epochs_first_window() {
    // Both epoch clauses hold for the WHOLE epoch, but the caller asks for each window. On a
    // later window of that epoch, they must not fire again. Else one epoch would write one
    // checkpoint (and one sample render) for each window.
    assert!(!checkpoint_due(3, 2, 10, 10_000, &ago(0), false));
    assert!(!checkpoint_due(10, 2, 10, 10_000, &ago(0), false));
}

#[test]
fn checkpoint_due_is_false_mid_run_before_the_interval() {
    // Not the first epoch (3), not the last (10), and the interval did not elapse ⇒ not due.
    assert!(!checkpoint_due(5, 2, 10, 600, &ago(0), true));
}

#[test]
fn checkpoint_due_fires_once_the_interval_elapses() {
    // The same epoch in the middle of the run, but the timer is older than checkpoint_secs ⇒
    // due.
    assert!(checkpoint_due(5, 2, 10, 600, &ago(10_000), true));
}

#[test]
fn checkpoint_due_interval_is_window_level_not_epoch_level() {
    // The periodic cadence is the one clause that does NOT need the first window. It must
    // also fire in the middle of an epoch. Else a long epoch could run past `checkpoint_secs`
    // with no save.
    assert!(checkpoint_due(5, 2, 10, 600, &ago(10_000), false));
}

#[test]
fn runtime_capped_is_false_without_a_cap() {
    assert!(!runtime_capped(&ago(10_000), None));
}

#[test]
fn runtime_capped_is_false_below_the_limit() {
    assert!(!runtime_capped(&ago(0), Some(7200)));
}

#[test]
fn runtime_capped_fires_at_or_past_the_limit() {
    assert!(runtime_capped(&ago(10_000), Some(7200)));
}
