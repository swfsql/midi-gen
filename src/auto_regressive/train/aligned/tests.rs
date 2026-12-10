use super::*;
use crate::song::instruments::InstrumentIndex;
use crate::song::note_sequence::NoteSequence;
use burn::prelude::*;
use midly::num::u7;

/// A small io layout. It keeps the REAL key bins (12 pitch classes, 11 octaves, 65 drum
/// keys), so real MIDI key numbers are valid inputs. It has only 2 fingers and an instrument
/// class space of 3. Thus `io_dim = 2·89 + 2 + 18 + 8 + 1 + 1 + 3 = 211`.
fn tiny_io() -> IoConfig {
    IoConfig::new()
        .with_note_on_fingers(2)
        .with_instrument_bins(3)
        .with_finger_layout(crate::song::io::FingerLayout::MovingHand)
}

/// Builds a song from the key sets of each lane: `lanes[c][s]` = the keys that sound in lane
/// `c` at musical step `s`. Lane 0 always has an instrument, so its first musical step is an
/// instrument change, as in a real parse. The other lanes rest, except at the keys they get.
fn song(io: &IoConfig, lanes: &[Vec<Vec<u8>>]) -> ChannelsNotes {
    let n_musical_steps = lanes.iter().map(|l| l.len()).max().unwrap_or(0);
    let channels = core::array::from_fn(|c| {
        let notes = (0..n_musical_steps)
            .map(|s| {
                let mut musical_step = SingleTickNotes::new(io);
                if c == 0 {
                    musical_step.set_instrument(Some(InstrumentIndex(0)));
                }
                if let Some(keys) = lanes.get(c).and_then(|l| l.get(s)) {
                    for &k in keys {
                        musical_step.set_on(u7::from(k));
                    }
                }
                musical_step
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
fn segment_musical_steps_splits_on_the_settled_tick_and_counts_its_changes() {
    let io = tiny_io();
    let mut a = SingleTickNotes::new(&io);
    a.stack_bit = true;
    a.change = Some(crate::song::note_sequence::ChangeSlot::Instrument);
    let mut b = SingleTickNotes::new(&io);
    b.stack_bit = true;
    b.change = Some(crate::song::note_sequence::ChangeSlot::Finger(0));
    let mut settled = SingleTickNotes::new(&io); // stack_bit = false
    settled.change = Some(crate::song::note_sequence::ChangeSlot::Finger(1));
    let hold = SingleTickNotes::new(&io); // no change
    // [more, more, settled, hold] = one musical step of 3 ticks (3 changes), then one musical
    // step of 1 hold tick.
    let ticks = vec![a, b, settled, hold];
    assert_eq!(
        vec![
            MusicalStepSpan {
                start: 0,
                len: 3,
                changes: 3
            },
            MusicalStepSpan {
                start: 3,
                len: 1,
                changes: 0
            },
        ],
        segment_musical_steps(&ticks)
    );
}

#[test]
fn a_musical_step_is_as_wide_as_the_sum_of_its_lanes_changes() {
    let io = tiny_io();
    // Lane 0 strikes two keys at musical step 1 (2 serialized changes). Lane 1 strikes one.
    // The lanes are serialized, so the width of the musical step is their SUM, not their max.
    let s = song(&io, &[vec![vec![], vec![60, 64]], vec![vec![], vec![48]]]);
    let aligned = AlignedSong::new(&s, &io, usize::MAX);
    let plan = &aligned.plan;
    // The synthetic lead-in musical step comes before the 2 musical steps of the song.
    assert_eq!(1 + 2, plan.n_musical_steps);
    // In the lead-in, each lane names its instrument exactly once, so it is LANES ticks wide.
    assert_eq!(LANES, plan.d_of(0));

    for st in 0..plan.n_musical_steps {
        let want: usize = (0..LANES).map(|c| plan.musical_steps[c][st].changes).sum();
        assert_eq!(want.max(1), plan.d_of(st), "musical step {st}");
    }
}

#[test]
fn exactly_one_lane_changes_per_global_tick() {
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
    let plan = &aligned.plan;
    let mut t = 0usize;
    for st in 0..plan.n_musical_steps {
        let d = plan.d_of(st);
        // For each lane, the start of its turn in the musical step.
        let mut offsets = [0usize; LANES];
        let mut acc = 0usize;
        for (c, off) in offsets.iter_mut().enumerate() {
            *off = acc;
            acc += plan.musical_steps[c][st].changes;
        }
        for dd in 0..d {
            // At most one lane acts, and the grid names it.
            let actors: Vec<usize> = (0..LANES)
                .filter(|&c| {
                    let n = plan.musical_steps[c][st].changes;
                    dd >= offsets[c] && dd < offsets[c] + n
                })
                .collect();
            assert!(actors.len() <= 1, "musical step {st} offset {dd}: {actors:?}");
            assert_eq!(
                actors.first().map(|&c| c as u8),
                aligned.grid.acting[t],
                "musical step {st} offset {dd}"
            );
            for c in 0..LANES {
                let span = plan.musical_steps[c][st];
                let local = aligned.grid.locals[t * LANES + c] as usize;
                let overlay = aligned.grid.overlay(t, c);
                assert_eq!(actors.first() == Some(&c), overlay.acting);
                // A lane that does not act shows a lane tick that it HOLDS. This is the tick
                // before its turn, or its settled tick after its turn.
                if !overlay.acting {
                    assert!(
                        local == span.waiting() || local == span.settled(),
                        "musical step {st} offset {dd} lane {c}: local {local} is not the \
                         waiting tick or the settled tick"
                    );
                }
            }
            // The clock is frozen across the full musical step. The global stack bit is 1 at
            // each tick of the musical step except the last.
            assert_eq!(st, aligned.grid.clock_positions[t]);
            assert_eq!(dd + 1 < d, aligned.grid.musical_step_more[t]);
            // **No acting lane ⟹ a settled tick.** The change ticks of a musical step fill it
            // fully. Thus a tick with no acting lane is a musical step with no change, and that
            // musical step is one tick wide. (The converse is NOT true: the last change tick
            // of a musical step has an acting lane and is settled.)
            //
            // The free run uses this direction. The legality projection makes a hold from a
            // decoded change that applies nothing. The musical step must then settle with it.
            // If not, the fed-back tick shows a stack bit of 1 that no grid tick shows.
            assert!(
                aligned.grid.acting[t].is_some() || !aligned.grid.musical_step_more[t],
                "musical step {st} offset {dd}: a tick with no acting lane must be a settled \
                 tick"
            );
            t += 1;
        }
    }
    assert_eq!(t, aligned.t_global());
}

#[test]
fn the_lead_in_establishes_one_lane_per_global_tick() {
    let io = tiny_io();
    let s = song(&io, &[vec![vec![60]], vec![vec![48]]]);
    let aligned = AlignedSong::new(&s, &io, usize::MAX);
    // Lane `c` takes its turn at global tick `c`. This is the general serialization rule, not
    // a special construction.
    for c in 0..LANES {
        assert_eq!(Some(c as u8), aligned.grid.acting[c], "tick {c}");
        assert_eq!(
            Some(crate::song::note_sequence::ChangeSlot::Instrument),
            aligned.plan.expanded[c][aligned.grid.locals[c * LANES + c] as usize].change,
            "lane {c} must name its instrument at its turn"
        );
    }
    assert_eq!(LANES, aligned.plan.lead_in_ticks(&io));
}

#[test]
fn window_io_matches_a_tick_by_tick_to_tensor_reference() {
    // The host io writer of the window upload must agree, float for float, with the io
    // writer of one lane tick. Each other caller (the seeds, the free run) uses that writer.
    let _device = Device::default();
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
            let mut want = vec![0.0f32; io_dim];
            aligned.plan.expanded[c][local].write_io_with(
                &mut want,
                &io,
                false,
                aligned.grid.overlay(start + t, c),
            );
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

    // `active` must be exactly "one or more fingers do not rest", as the io shows it.
    let host = aligned.window_io(0, len, &io);
    let io_dim = io.io_dim();
    for t in 0..len {
        for c in 0..LANES {
            let at = (t * LANES + c) * io_dim;
            // Column 0 of the BLOCK of each finger is the rest sentinel.
            let sounding =
                (0..io.note_on_fingers).any(|f| host[at + f * io.note_on_finger_width()] == 0.0);
            assert_eq!(
                sounding,
                active[t * LANES + c] == 1.0,
                "tick {t} lane {c}: the sound flag does not agree with the rest sentinels of the io"
            );
        }
    }
    // The masks are unpacked from bits, so each value is 0 or 1.
    assert!(collection.iter().all(|v| *v == 0.0 || *v == 1.0));
    // A lane that sounds must have one or more pitch classes in its running collection.
    let any_mask = (0..len * LANES).any(|i| collection[i * 12..(i + 1) * 12].contains(&1.0));
    assert!(any_mask, "no lane tick has a collection reference");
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
    let (_all_musical_steps, full) = plan.ticks_for(usize::MAX);
    for budget in 1..=full {
        let (musical_steps, ticks) = plan.ticks_for(budget);
        assert!(ticks >= budget.min(full), "budget {budget}: the ticks do not cover the budget");
        // The tick count is exactly the sum of the widths of the covered musical steps.
        let want: usize = (0..musical_steps).map(|s| plan.d_of(s)).sum();
        assert_eq!(want, ticks, "budget {budget}");
        assert_eq!(ticks, plan.align(budget).t_global);
    }
}

#[test]
fn the_opening_lead_in_serializes_one_instrument_establishment_per_lane() {
    let io = tiny_io();
    // Lanes 0..=2 have notes. Only lane 0 has an instrument (see `song`). A lane with notes
    // and no instrument names `none` here. That is the point: each lane takes its own turn,
    // also when it has no instrument to name.
    let s = song(
        &io,
        &[
            vec![vec![60], vec![62]],
            vec![vec![48], vec![]],
            vec![vec![], vec![72]],
        ],
    );
    let aligned = AlignedSong::new(&s, &io, usize::MAX);

    // The lead-in is one musical step of exactly `LANES` ticks: one instrument change for each
    // lane. It has no synthetic empty tick, because the start latents predict tick 0.
    assert_eq!(LANES, aligned.plan.d_of(0));

    // Lane `c` names its instrument at global tick `c`, and not before. At each earlier tick
    // of the musical step, it shows the empty pre-turn lane tick.
    for c in 0..LANES {
        let want = s.channels[c].notes[0].get_instrument();
        for t in 0..c {
            assert!(
                aligned.tick_at(t, c).is_empty(),
                "lane {c} changed at tick {t}, before its turn"
            );
        }
        assert_eq!(
            want,
            aligned.tick_at(c, c).get_instrument(),
            "lane {c} did not name its instrument at tick {c}",
        );
        // The lane then holds it, frozen, until the lead-in musical step ends.
        for t in c..LANES {
            assert_eq!(want, aligned.tick_at(t, c).get_instrument());
            assert!(!aligned.tick_at(t, c).has_any_note());
        }
    }

    // The lead-in takes all of clock position 0. Thus the first real musical step of the song
    // starts at tick `LANES`, at position 1. It does NOT name the instrument again, because
    // the lead-in consumed it. Thus the first tick of the lane that sounds is its settled tick.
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
    // No synthetic musical step. The first tick of the song is the instrument change that
    // `expand_lane` derives from its synthetic `prev`, in which each finger rests.
    assert_eq!(2, aligned.plan.n_musical_steps);
    assert_eq!(
        s.channels[0].notes[0].get_instrument(),
        aligned.tick_at(0, 0).get_instrument()
    );
    assert!(!aligned.tick_at(0, 0).has_any_note());
}

#[test]
fn a_song_tick_budget_is_widened_by_the_lead_in() {
    let io = tiny_io();
    // 6 musical steps of one change each, after the lead-in ⇒ 6 ticks of song.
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
    // The lead-in is the full musical step of `LANES` instrument changes, and the budget does
    // NOT count it. The 4 ticks of song come after it.
    assert_eq!(LANES, lead_in);
    assert_eq!(LANES + 4, aligned.t_global());
    // The first tick after the lead-in is the first tick of the song that sounds.
    assert!(aligned.tick_at(LANES, 0).has_any_note());

    // With the lead-in off, the budget is exact. The instrument change is then the first
    // tick of the song, as `expand_lane` derives it.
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
