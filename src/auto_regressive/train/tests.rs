use super::*;
use crate::auto_regressive::model::LANES;

/// The sound flags `[targets · LANES]`, from a list of the lanes that sound at each tick.
fn active_of(ticks: &[&[usize]]) -> Vec<f32> {
    let mut out = vec![0.0; ticks.len() * LANES];
    for (j, lanes) in ticks.iter().enumerate() {
        for lane in *lanes {
            out[j * LANES + lane] = 1.0;
        }
    }
    out
}

/// The sound flags of one tick at which each lane rests.
fn silent_tick() -> Vec<f32> {
    vec![0.0; LANES]
}

/// The weights of one lane, tick after tick.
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
    // Lane 3 sounds at ticks 0 and 1, then rests. This is the control behavior: the release
    // (tick 2) has the same weight as the rest after it.
    let active = active_of(&[&[3], &[3], &[], &[]]);
    let w = lane_tick_weights(&active, &silent_tick(), 10.0, false);
    assert_eq!(vec![10.0, 10.0, 1.0, 1.0], lane(&w, 3));
    // Each other lane rests at each tick.
    assert_eq!(vec![1.0, 1.0, 1.0, 1.0], lane(&w, 0));
}

#[test]
fn covering_releases_lifts_exactly_the_tick_the_note_ends_on() {
    // The release gets the weight of the note, and ONLY the release does. The rest after it
    // stays at 1, so the knob does not make the rest weight larger.
    let active = active_of(&[&[3], &[3], &[], &[]]);
    let w = lane_tick_weights(&active, &silent_tick(), 10.0, true);
    assert_eq!(vec![10.0, 10.0, 10.0, 1.0], lane(&w, 3));
    assert_eq!(vec![1.0, 1.0, 1.0, 1.0], lane(&w, 0));
}

#[test]
fn a_re_entry_after_the_release_is_weighted_as_the_note_it_is() {
    // Strike, release, rest, strike again. The second onset sounds, so it gets the weight.
    let active = active_of(&[&[1], &[], &[], &[1]]);
    let w = lane_tick_weights(&active, &silent_tick(), 4.0, true);
    assert_eq!(vec![4.0, 4.0, 1.0, 4.0], lane(&w, 1));
}

#[test]
fn the_handed_in_predecessor_answers_the_windows_first_tick() {
    // A window starts immediately after the end of a note, so target 0 is the release. The
    // tick before the release is not in the target range. `prev_active` holds that tick. The
    // pre-song io (each lane rests, the first window of a song) must NOT give a release.
    let active = active_of(&[&[], &[], &[]]);
    let mut prev = silent_tick();
    prev[7] = 1.0;
    let w = lane_tick_weights(&active, &prev, 10.0, true);
    assert_eq!(vec![10.0, 1.0, 1.0], lane(&w, 7), "lane 7 released at target 0");
    assert_eq!(vec![1.0, 1.0, 1.0], lane(&w, 6), "lane 6 rests at each tick");
    // With the pre-song io, no lane tick is a release.
    let w = lane_tick_weights(&active, &silent_tick(), 10.0, true);
    assert!(w.iter().all(|v| *v == 1.0));
}

#[test]
fn lanes_do_not_leak_into_each_other() {
    // The lookup of the previous tick moves one full TICK (LANES entries), not one entry.
    // An off-by-one error there reads the flag of the adjacent lane.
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
    // The stride contract, with values derived by hand. A window of `t` ticks reads its first
    // `t - 1` ticks as inputs and its last `t - 1` ticks as targets. Thus window `i + 1` must
    // START at the last tick of window `i`, which window `i` reads only as a target. A stride
    // of `t` skips that tick. The carried state then jumps two ticks at each window edge, and
    // the loss does not score the prediction across the edge.
    let cfg = TrainingConfig::new(
        NoteSequenceConfig::new(),
        crate::song::io::IoConfig::new(),
        burn::optim::AdamWConfig::new(),
    )
    .with_window_ticks(4)
    .with_max_consecutive_windows(3);

    // The stride is `t - 1 = 3`, not `t = 4`.
    assert_eq!([0, 3, 6, 9], std::array::from_fn(|i| cfg.window_start(i)));
    // Window i reads the input ticks `[start, start + t - 1)`. Thus window 1 starts
    // immediately after the inputs of window 0, and its first input is the last TARGET of
    // window 0.
    for i in 0..3 {
        let last_input = cfg.window_start(i) + cfg.window_ticks - 2;
        assert_eq!(cfg.window_start(i + 1), last_input + 1);
    }

    // `w` windows reach `window_start(w) + 1` ticks: 3 windows of 4 at stride 3 = 10.
    assert_eq!(10, cfg.window_budget());

    // The trainer uses a window while it covers ≥ 2 real ticks. At stride 3, ticks 0..=1 are
    // one window. Ticks 2..=4 add a second window (window 1 starts at 3 and covers 3..=4).
    for (t_global, want) in [(2, 1), (3, 1), (4, 1), (5, 2), (7, 2), (8, 3), (11, 4)] {
        assert_eq!(want, cfg.song_windows(t_global), "t_global = {t_global}");
    }
    // The count agrees with a walk of the stop condition of the epoch loop.
    for t_global in 2..40 {
        let walked = (0..).take_while(|i| cfg.window_start(*i) + 2 <= t_global).count();
        assert_eq!(walked, cfg.song_windows(t_global), "t_global = {t_global}");
    }
}
