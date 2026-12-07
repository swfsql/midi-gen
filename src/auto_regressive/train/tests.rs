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

fn silent_tick() -> Vec<f32> {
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
    let w = lane_tick_weights(&active, &silent_tick(), 10.0, false);
    assert_eq!(vec![10.0, 10.0, 1.0, 1.0], lane(&w, 3));
    // every other lane is silent throughout
    assert_eq!(vec![1.0, 1.0, 1.0, 1.0], lane(&w, 0));
}

#[test]
fn covering_releases_lifts_exactly_the_tick_the_note_ends_on() {
    // The point of the knob: the release inherits the note's weight, and ONLY the release —
    // the silence that follows stays at 1, so this is not "boost silence".
    let active = active_of(&[&[3], &[3], &[], &[]]);
    let w = lane_tick_weights(&active, &silent_tick(), 10.0, true);
    assert_eq!(vec![10.0, 10.0, 10.0, 1.0], lane(&w, 3));
    assert_eq!(vec![1.0, 1.0, 1.0, 1.0], lane(&w, 0));
}

#[test]
fn a_re_entry_after_the_release_is_weighted_as_the_note_it_is() {
    // strike, release, rest, strike again: the second onset is active on its own account.
    let active = active_of(&[&[1], &[], &[], &[1]]);
    let w = lane_tick_weights(&active, &silent_tick(), 4.0, true);
    assert_eq!(vec![4.0, 4.0, 1.0, 4.0], lane(&w, 1));
}

#[test]
fn the_handed_in_predecessor_answers_the_windows_first_tick() {
    // A window that opens right after a note ends: target 0 is the release, and the tick it
    // released FROM lies outside the target range — that is what `prev_active` carries. The
    // pre-song io (all resting, a song's first window) must NOT read as a release.
    let active = active_of(&[&[], &[], &[]]);
    let mut prev = silent_tick();
    prev[7] = 1.0;
    let w = lane_tick_weights(&active, &prev, 10.0, true);
    assert_eq!(vec![10.0, 1.0, 1.0], lane(&w, 7), "lane 7 released at target 0");
    assert_eq!(vec![1.0, 1.0, 1.0], lane(&w, 6), "lane 6 was already silent");
    // …and with the pre-song io nothing is a release.
    let w = lane_tick_weights(&active, &silent_tick(), 10.0, true);
    assert!(w.iter().all(|v| *v == 1.0));
}

#[test]
fn lanes_do_not_leak_into_each_other() {
    // The predecessor lookup reads one whole TICK earlier (LANES entries), not one entry — an
    // off-by-one there would read the neighbouring lane's state.
    let active = active_of(&[&[0, 5], &[5], &[]]);
    let w = lane_tick_weights(&active, &silent_tick(), 10.0, true);
    assert_eq!(vec![10.0, 10.0, 1.0], lane(&w, 0), "lane 0 releases at tick 1");
    assert_eq!(vec![10.0, 10.0, 10.0], lane(&w, 5), "lane 5 releases at tick 2");
    assert_eq!(vec![1.0, 1.0, 1.0], lane(&w, 1), "lane 1 never sounds");
}

#[test]
fn a_no_op_weight_is_a_no_op_either_way() {
    let active = active_of(&[&[2], &[]]);
    for covers in [false, true] {
        let w = lane_tick_weights(&active, &silent_tick(), 1.0, covers);
        assert!(w.iter().all(|v| *v == 1.0));
    }
}

#[test]
fn windows_overlap_by_one_tick_so_the_fed_stream_is_contiguous() {
    // The stride contract, hand-derived. A `t`-tick window feeds its first `t - 1` ticks and
    // targets its last `t - 1`, so window `i + 1` has to OPEN on window `i`'s closing tick —
    // the one that window only ever saw as a target. Striding by `t` skipped it, which put a
    // two-tick jump in the carried SSM state at every boundary and left the transition across
    // it unscored.
    let cfg = TrainingConfig::new(
        NoteSequenceConfig::new(),
        crate::song::io::IoConfig::new(),
        burn::optim::AdamWConfig::new(),
    )
    .with_window_ticks(4)
    .with_max_consecutive_windows(3);

    // stride `t - 1 = 3`, not `t = 4`.
    assert_eq!([0, 3, 6, 9], std::array::from_fn(|i| cfg.window_start(i)));
    // window i feeds ticks `[start, start + t - 1)` — so window 1 opens exactly where window
    // 0's inputs stopped, and its first input is window 0's last TARGET.
    for i in 0..3 {
        let last_input = cfg.window_start(i) + cfg.window_ticks - 2;
        assert_eq!(cfg.window_start(i + 1), last_input + 1);
    }

    // `w` windows reach `window_start(w) + 1` ticks: 3 windows of 4 at stride 3 = 10.
    assert_eq!(10, cfg.window_budget());

    // A grid is consumed while a window still covers ≥ 2 real ticks. At stride 3: ticks 0..=1
    // are one window, 2..=4 add a second (window 1 opens at 3 and covers 3..=4), and so on.
    for (t_global, want) in [(2, 1), (3, 1), (4, 1), (5, 2), (7, 2), (8, 3), (11, 4)] {
        assert_eq!(want, cfg.song_windows(t_global), "t_global = {t_global}");
    }
    // and the count agrees with walking the epoch loop's own stop condition.
    for t_global in 2..40 {
        let walked = (0..).take_while(|i| cfg.window_start(*i) + 2 <= t_global).count();
        assert_eq!(walked, cfg.song_windows(t_global), "t_global = {t_global}");
    }
}
