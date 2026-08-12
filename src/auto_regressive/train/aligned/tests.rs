use super::*;
use crate::song::instruments::InstrumentIndex;
use crate::song::note_sequence::NoteSequence;
use burn::prelude::*;
use midly::num::u7;

/// A small io layout: the REAL 129 note-on classes (so real MIDI key numbers are valid
/// inputs) but only 2 fingers and 3 instruments, keeping `io_dim` at 264. `patch_dim` is
/// irrelevant here — the AR slices its own windows.
fn tiny_io() -> IoConfig {
    IoConfig::new()
        .with_note_on_fingers(2)
        .with_instrument_bins(3)
        .with_finger_layout(crate::song::io::FingerLayout::MovingHand)
}

/// Build a song from per-lane key sets: `lanes[c][step]` = the keys sounding in lane `c` at
/// musical step `step`. Lane 0 always carries an instrument (so its opening step is an
/// instrument-set change, as a real parse produces); the rest stay silent unless given keys.
fn song(io: &IoConfig, lanes: &[Vec<Vec<u8>>]) -> ChannelsNotes {
    let n_steps = lanes.iter().map(|l| l.len()).max().unwrap_or(0);
    let channels = core::array::from_fn(|c| {
        let notes = (0..n_steps)
            .map(|s| {
                let mut tick = SingleTickNotes::new(io);
                if c == 0 {
                    tick.set_instrument(Some(InstrumentIndex(0)));
                }
                if let Some(keys) = lanes.get(c).and_then(|l| l.get(s)) {
                    for &k in keys {
                        tick.set_on(u7::from(k));
                    }
                }
                tick
            })
            .collect();
        NoteSequence { notes }
    });
    ChannelsNotes {
        channels,
        song_id: 0,
    }
}

#[test]
fn segment_steps_splits_on_the_settled_tick() {
    let io = tiny_io();
    let mut a = SingleTickNotes::new(&io);
    a.stack_bit = true;
    let mut b = SingleTickNotes::new(&io);
    b.stack_bit = true;
    let settled = SingleTickNotes::new(&io); // stack_bit = false
    // [more, more, settled, settled] = one 3-tick step then one 1-tick step.
    let ticks = vec![a, b, settled.clone(), settled];
    assert_eq!(vec![(0, 3), (3, 1)], segment_steps(&ticks));
}

#[test]
fn a_lane_that_settles_early_freezes_on_its_settled_tick() {
    let io = tiny_io();
    // lane 0 strikes two keys at step 1 (2 serialized changes + it already holds an
    // instrument); lane 1 strikes one. The step is as wide as the widest lane, so lane 1
    // must repeat its settled tick for the remainder.
    let s = song(&io, &[vec![vec![], vec![60, 64]], vec![vec![], vec![48]]]);
    let aligned = AlignedSong::new(&s, &io, usize::MAX);
    let plan = &aligned.plan;
    // the synthetic opening lead-in step ahead of the song's own 2 musical steps.
    assert_eq!(1 + 2, plan.n_steps);

    for st in 0..plan.n_steps {
        let d = plan.d_of(st);
        for c in 0..LANES {
            let (_start, len) = plan.steps[c][st];
            assert!(len >= 1, "every lane must emit at least one tick per step");
            assert!(len <= d);
        }
    }
    // every lane's last tick of a step is its settled one, and it is what a frozen lane
    // repeats for the rest of the step.
    let mut t = 0usize;
    for st in 0..plan.n_steps {
        let d = plan.d_of(st);
        for dd in 0..d {
            for c in 0..LANES {
                let (start, len) = plan.steps[c][st];
                let want = if dd < len {
                    start + dd
                } else {
                    start + len - 1
                };
                assert_eq!(
                    want as u32,
                    aligned.grid.locals[t * LANES + c],
                    "step {st} offset {dd} lane {c}"
                );
                if dd >= len {
                    assert!(
                        !plan.expanded[c][want].stack_bit,
                        "a frozen lane must repeat a SETTLED tick"
                    );
                }
            }
            // the clock is frozen across the whole step.
            assert_eq!(st, aligned.grid.clock_positions[t]);
            t += 1;
        }
    }
    assert_eq!(t, aligned.t_global());
}

#[test]
fn window_io_matches_a_tick_by_tick_to_tensor_reference() {
    // The host row writer feeding one big upload must agree, float for float, with the
    // per-tick device path every other caller (seeds, generation) uses.
    let device = Device::default();
    let io = tiny_io();
    let s = song(
        &io,
        &[
            vec![vec![60], vec![60, 64], vec![62]],
            vec![vec![], vec![48], vec![48]],
            vec![vec![72], vec![], vec![74, 76]],
        ],
    );
    let aligned = AlignedSong::new(&s, &io, usize::MAX);
    let (start, len) = (1, 3.min(aligned.t_global() - 1));
    let host = aligned.window_io(start, len, &io);

    let io_dim = io.io_dim();
    assert_eq!(len * LANES * io_dim, host.len());
    for t in 0..len {
        for c in 0..LANES {
            let local = aligned.grid.locals[(start + t) * LANES + c] as usize;
            let want: Vec<f32> = aligned.plan.expanded[c][local]
                .to_tensor(&device, &io, false)
                .into_data()
                .iter::<f32>()
                .collect();
            let at = (t * LANES + c) * io_dim;
            assert_eq!(&want[..], &host[at..at + io_dim], "tick {t} lane {c}");
        }
    }
}

#[test]
fn window_sidecars_line_up_with_the_io_they_accompany() {
    let io = tiny_io();
    let s = song(
        &io,
        &[
            vec![vec![60], vec![], vec![62, 65]],
            vec![vec![], vec![48], vec![]],
        ],
    );
    let aligned = AlignedSong::new(&s, &io, usize::MAX);
    let len = aligned.t_global();
    let active = aligned.window_active(0, len);
    let collection = aligned.window_collection(0, len);
    assert_eq!(len * LANES, active.len());
    assert_eq!(len * LANES * 12, collection.len());

    // `active` must be exactly the io's "some finger is not resting" reading.
    let host = aligned.window_io(0, len, &io);
    let io_dim = io.io_dim();
    for t in 0..len {
        for c in 0..LANES {
            let at = (t * LANES + c) * io_dim;
            // column 0 of each finger's BLOCK is the rest sentinel
            let sounding =
                (0..io.note_on_fingers).any(|f| host[at + f * io.note_on_finger_width()] == 0.0);
            assert_eq!(
                sounding,
                active[t * LANES + c] == 1.0,
                "tick {t} lane {c}: active flag disagrees with the io rest sentinels"
            );
        }
    }
    // masks are bit-unpacked, so every entry is 0 or 1.
    assert!(collection.iter().all(|v| *v == 0.0 || *v == 1.0));
    // a sounding lane must have at least one pitch class in its running collection.
    let any_mask = (0..len * LANES).any(|i| collection[i * 12..(i + 1) * 12].contains(&1.0));
    assert!(any_mask, "no collection reference was tracked at all");
}

#[test]
fn the_tick_budget_never_splits_a_musical_step() {
    let io = tiny_io();
    let s = song(
        &io,
        &[
            vec![vec![60, 64, 67], vec![62], vec![64, 67]],
            vec![vec![48], vec![], vec![50, 53]],
        ],
    );
    let plan = ArGridPlan::new(&s, &io);
    let (_all_steps, full) = plan.ticks_for(usize::MAX);
    for budget in 1..=full {
        let (steps, ticks) = plan.ticks_for(budget);
        assert!(ticks >= budget.min(full), "budget {budget} under-covered");
        // the tick count is exactly the sum of the covered steps' widths.
        let want: usize = (0..steps).map(|s| plan.d_of(s)).sum();
        assert_eq!(want, ticks, "budget {budget}");
        assert_eq!(ticks, plan.align(budget).t_global);
    }
}

#[test]
fn the_opening_lead_in_serializes_one_instrument_establishment_per_lane() {
    let io = tiny_io();
    // lanes 0..=2 carry an instrument (see `song`: only lane 0 does by default, so give the
    // others notes — a note-bearing lane still establishes `none` here, which is the point:
    // every lane takes its own turn whether or not it has something to name).
    let s = song(
        &io,
        &[
            vec![vec![60], vec![62]],
            vec![vec![48], vec![]],
            vec![vec![], vec![72]],
        ],
    );
    let aligned = AlignedSong::new(&s, &io, usize::MAX);

    // the lead-in is one musical step exactly `LANES` ticks wide: one establishment per lane,
    // and no synthetic all-null tick (the model's start latents predict tick 0 instead).
    assert_eq!(LANES, aligned.plan.d_of(0));

    // lane `c` establishes its instrument at global tick `c`, and not before: at every
    // earlier tick of the step it is still holding the null state.
    for c in 0..LANES {
        let want = s.channels[c].notes[0].get_instrument();
        for t in 0..c {
            assert!(
                aligned.tick_at(t, c).is_empty(),
                "lane {c} moved at tick {t}, before its turn"
            );
        }
        assert_eq!(
            want,
            aligned.tick_at(c, c).get_instrument(),
            "lane {c} did not establish its instrument at tick {c}",
        );
        // ...and holds it, frozen, for the remainder of the lead-in step.
        for t in c..LANES {
            assert_eq!(want, aligned.tick_at(t, c).get_instrument());
            assert!(!aligned.tick_at(t, c).has_any_note());
        }
    }

    // the lead-in occupies clock position 0 whole, so the song's first real step starts at
    // tick `LANES` on position 1 — and does NOT re-establish the instrument (the lead-in
    // consumed it), so the lane's first sounding tick is already its settled one.
    assert!((0..LANES).all(|t| aligned.grid.clock_positions[t] == 0));
    assert_eq!(1, aligned.grid.clock_positions[LANES]);
    assert_eq!(
        s.channels[0].notes[0].get_instrument(),
        aligned.tick_at(LANES, 0).get_instrument()
    );
    assert!(aligned.tick_at(LANES, 0).has_any_note());
}

#[test]
fn the_opening_lead_in_can_be_switched_off() {
    let io = tiny_io().with_opening_lead_in(false);
    let s = song(&io, &[vec![vec![60], vec![62]]]);
    let aligned = AlignedSong::new(&s, &io, usize::MAX);
    // no synthetic step, and the song's own opening tick is the instrument establishment
    // that `expand_lane` derives from its all-rest synthetic `prev`.
    assert_eq!(2, aligned.plan.n_steps);
    assert_eq!(
        s.channels[0].notes[0].get_instrument(),
        aligned.tick_at(0, 0).get_instrument()
    );
    assert!(!aligned.tick_at(0, 0).has_any_note());
}

#[test]
fn a_song_tick_budget_is_widened_by_the_lead_in() {
    let io = tiny_io();
    // 6 single-change musical steps after the lead-in ⇒ 6 song ticks available.
    let s = song(
        &io,
        &[vec![
            vec![60],
            vec![62],
            vec![64],
            vec![65],
            vec![67],
            vec![69],
        ]],
    );
    let (aligned, lead_in) = AlignedSong::new_after_lead_in(&s, &io, 4);
    // the lead-in is the full `LANES`-tick establishment step and is NOT charged to the
    // budget: 4 ticks of song are still there behind it.
    assert_eq!(LANES, lead_in);
    assert_eq!(LANES + 4, aligned.t_global());
    // the first tick past the lead-in is the song's first sounding tick.
    assert!(aligned.tick_at(LANES, 0).has_any_note());

    // with the lead-in off the budget is exact again (the establishment is then the song's
    // own first tick, as `expand_lane` derives it).
    let io = tiny_io().with_opening_lead_in(false);
    let (aligned, lead_in) = AlignedSong::new_after_lead_in(&s, &io, 4);
    assert_eq!(0, lead_in);
    assert_eq!(4, aligned.t_global());
}

#[test]
fn a_silent_song_reports_no_notes() {
    let io = tiny_io();
    let s = song(&io, &[vec![vec![], vec![]]]);
    let aligned = AlignedSong::new(&s, &io, usize::MAX);
    assert!(!aligned.has_any_note());

    let s = song(&io, &[vec![vec![], vec![60]]]);
    let aligned = AlignedSong::new(&s, &io, usize::MAX);
    assert!(aligned.has_any_note());
}
