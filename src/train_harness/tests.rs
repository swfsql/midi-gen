//! Unit tests for the pure harness helpers (no model / filesystem). The save/resume helpers
//! are thin wrappers over the already-tested `cli` primitives, so only the decision logic
//! (`checkpoint_due`, `runtime_capped`) is pinned here.

use super::*;
use std::time::Duration;

/// A `tokio::time::Instant` `secs` in the past (so `.elapsed()` ≈ `secs`), without a runtime.
fn ago(secs: u64) -> Instant {
    Instant::now() - Duration::from_secs(secs)
}

#[test]
fn checkpoint_due_forces_the_first_epoch_of_this_process() {
    // epoch == initial_epoch + 1 ⇒ due even with a just-reset timer and a huge interval.
    assert!(checkpoint_due(3, 2, 10, 10_000, &ago(0), true));
}

#[test]
fn checkpoint_due_forces_the_final_epoch() {
    // epoch == num_epochs ⇒ due even mid-interval.
    assert!(checkpoint_due(10, 2, 10, 10_000, &ago(0), true));
}

#[test]
fn checkpoint_due_epoch_forcings_fire_only_on_the_epochs_first_window() {
    // Both epoch clauses hold for the WHOLE epoch, but the caller asks per window: on any
    // later window of that same epoch they must not fire again, or one epoch would emit one
    // checkpoint (and one sample render) per window.
    assert!(!checkpoint_due(3, 2, 10, 10_000, &ago(0), false));
    assert!(!checkpoint_due(10, 2, 10, 10_000, &ago(0), false));
}

#[test]
fn checkpoint_due_is_false_mid_run_before_the_interval() {
    // not first (3), not last (10), interval not elapsed ⇒ not due.
    assert!(!checkpoint_due(5, 2, 10, 600, &ago(0), true));
}

#[test]
fn checkpoint_due_fires_once_the_interval_elapses() {
    // same mid-run epoch, but the timer is older than checkpoint_secs ⇒ due.
    assert!(checkpoint_due(5, 2, 10, 600, &ago(10_000), true));
}

#[test]
fn checkpoint_due_interval_is_window_level_not_epoch_level() {
    // the periodic cadence is the one clause that is NOT gated on the first window: it must
    // still fire mid-epoch, otherwise a long epoch could outrun `checkpoint_secs` unsaved.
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
