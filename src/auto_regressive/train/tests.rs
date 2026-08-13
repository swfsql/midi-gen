use super::*;
use crate::auto_regressive::model::LANES;

/// `[targets · LANES]` note-bearing flags from a per-tick list of sounding lanes.
fn active_of(ticks: &[&[usize]]) -> Vec<f32> {
    let mut out = vec![0.0; ticks.len() * LANES];
    for (j, lanes) in ticks.iter().enumerate() {
        for lane in *lanes {
            out[j * LANES + lane] = 1.0;
        }
    }
    out
}

fn silent_row() -> Vec<f32> {
    vec![0.0; LANES]
}

/// Read one lane's weights down the ticks.
fn lane(weights: &[f32], lane: usize) -> Vec<f32> {
    weights
        .iter()
        .skip(lane)
        .step_by(LANES)
        .copied()
        .collect()
}

#[test]
fn the_active_weight_alone_leaves_every_silent_tick_at_one() {
    // lane 3 sounds on ticks 0 and 1, then rests: the control behavior, where the release
    // (tick 2) is indistinguishable from the rest that follows it.
    let active = active_of(&[&[3], &[3], &[], &[]]);
    let w = lane_tick_weights(&active, &silent_row(), 10.0, false);
    assert_eq!(vec![10.0, 10.0, 1.0, 1.0], lane(&w, 3));
    // every other lane is silent throughout
    assert_eq!(vec![1.0, 1.0, 1.0, 1.0], lane(&w, 0));
}

#[test]
fn covering_releases_lifts_exactly_the_tick_the_note_ends_on() {
    // The point of the knob: the release inherits the note's weight, and ONLY the release —
    // the silence that follows stays at 1, so this is not "boost silence".
    let active = active_of(&[&[3], &[3], &[], &[]]);
    let w = lane_tick_weights(&active, &silent_row(), 10.0, true);
    assert_eq!(vec![10.0, 10.0, 10.0, 1.0], lane(&w, 3));
    assert_eq!(vec![1.0, 1.0, 1.0, 1.0], lane(&w, 0));
}

#[test]
fn a_re_entry_after_the_release_is_weighted_as_the_note_it_is() {
    // strike, release, rest, strike again: the second onset is active on its own account.
    let active = active_of(&[&[1], &[], &[], &[1]]);
    let w = lane_tick_weights(&active, &silent_row(), 4.0, true);
    assert_eq!(vec![4.0, 4.0, 1.0, 4.0], lane(&w, 1));
}

#[test]
fn the_handed_in_predecessor_answers_the_windows_first_tick() {
    // A window that opens right after a note ends: target 0 is the release, and the tick it
    // released FROM lies outside the target range — that is what `prev_active` carries. The
    // pre-song row (all resting, a song's first window) must NOT read as a release.
    let active = active_of(&[&[], &[], &[]]);
    let mut prev = silent_row();
    prev[7] = 1.0;
    let w = lane_tick_weights(&active, &prev, 10.0, true);
    assert_eq!(vec![10.0, 1.0, 1.0], lane(&w, 7), "lane 7 released at target 0");
    assert_eq!(vec![1.0, 1.0, 1.0], lane(&w, 6), "lane 6 was already silent");
    // …and with the pre-song row nothing is a release.
    let w = lane_tick_weights(&active, &silent_row(), 10.0, true);
    assert!(w.iter().all(|v| *v == 1.0));
}

#[test]
fn lanes_do_not_leak_into_each_other() {
    // The predecessor lookup steps back one whole TICK (LANES entries), not one entry — an
    // off-by-one there would read the neighbouring lane's state.
    let active = active_of(&[&[0, 5], &[5], &[]]);
    let w = lane_tick_weights(&active, &silent_row(), 10.0, true);
    assert_eq!(vec![10.0, 10.0, 1.0], lane(&w, 0), "lane 0 releases at tick 1");
    assert_eq!(vec![10.0, 10.0, 10.0], lane(&w, 5), "lane 5 releases at tick 2");
    assert_eq!(vec![1.0, 1.0, 1.0], lane(&w, 1), "lane 1 never sounds");
}

#[test]
fn a_no_op_weight_is_a_no_op_either_way() {
    let active = active_of(&[&[2], &[]]);
    for covers in [false, true] {
        let w = lane_tick_weights(&active, &silent_row(), 1.0, covers);
        assert!(w.iter().all(|v| *v == 1.0));
    }
}
