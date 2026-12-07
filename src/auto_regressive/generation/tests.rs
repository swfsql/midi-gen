//! Tests for the pure generation helpers: the decoded-instrument channel policy and the
//! per-batch musical-time delta accumulator.
//!
//! [`resolve_decoded_instrument`] enforces the channel-9 drum convention — the drum channel
//! is trusted and overrides the decode (a melodic decode there is upgraded to drums), while a
//! drum decoded onto a melodic channel is discarded rather than destroying the lane. Getting
//! any of the four (is_drum × is_ch9) cases wrong mis-renders instruments, so all four plus
//! the "no instrument" sentinel are pinned. The [`SmfState`] delta helpers are a plain
//! round-and-accumulate / drain-to-`u28` the MIDI emitter relies on for event timing.

use super::*;

#[test]
fn resolve_instrument_class_zero_is_no_instrument() {
    // class 0 = "none" on any channel (melodic or drum).
    assert_eq!(None, resolve_decoded_instrument(0, 0));
    assert_eq!(None, resolve_decoded_instrument(0, 9));
}

#[test]
fn resolve_melodic_instrument_on_a_melodic_channel_is_kept() {
    // class n ⇒ InstrumentIndex(n-1); index 0 is non-drum, channel 0 is melodic ⇒ kept.
    let got = resolve_decoded_instrument(1, 0);
    assert_eq!(Some(InstrumentIndex(0)), got);
    assert!(!got.unwrap().is_drum());
}

#[test]
fn resolve_melodic_instrument_on_the_drum_channel_is_upgraded_to_drums() {
    // a non-drum decode on channel 9 is UPGRADED to the standard drum program.
    let got = resolve_decoded_instrument(1, 9);
    assert_eq!(Some(InstrumentIndex::from_drum_program(u7::new(0))), got);
    assert!(got.unwrap().is_drum());
}

#[test]
fn resolve_drum_instrument_on_the_drum_channel_is_kept() {
    // a genuine drum index decoded on channel 9 is the right kind ⇒ kept as-is.
    let drum = InstrumentIndex::from_drum_program(u7::new(0));
    let got = resolve_decoded_instrument(drum.0 + 1, 9); // +1 undoes the class→index shift
    assert_eq!(Some(drum), got);
    assert!(got.unwrap().is_drum());
}

#[test]
fn resolve_drum_instrument_on_a_melodic_channel_is_ignored() {
    // a drum index on a non-drum channel is invalid ⇒ None (caller holds current/unset),
    // so a stray drum decode never destroys a melodic lane.
    let drum = InstrumentIndex::from_drum_program(u7::new(0));
    assert_eq!(None, resolve_decoded_instrument(drum.0 + 1, 0));
}

#[test]
fn inc_delta_rounds_and_accumulates_per_batch() {
    let mut st = SmfState::new(2, &NoteSequenceConfig::new());
    // 1.4 rounds to 1, 1.4 more → 2 accumulated on batch 0; batch 1 stays independent.
    st.inc_delta(0, 1.4);
    st.inc_delta(0, 1.4);
    st.inc_delta(1, 2.6); // rounds to 3 on batch 1
    assert_eq!(u28::new(2), st.get_and_reset_delta(0));
    assert_eq!(u28::new(3), st.get_and_reset_delta(1));
}

#[test]
fn get_and_reset_delta_drains_the_accumulator() {
    let mut st = SmfState::new(1, &NoteSequenceConfig::new());
    st.inc_delta(0, 5.0);
    assert_eq!(u28::new(5), st.get_and_reset_delta(0));
    // after a drain the accumulator is back to zero.
    assert_eq!(u28::new(0), st.get_and_reset_delta(0));
}

#[test]
fn closing_diagnostic_ends_dangling_notes_and_plays_a_common_c_on_all_channels() {
    let config = NoteSequenceConfig::new();
    let q = config.quantization; // 192 default
    let mut st = SmfState::new(1, &config);
    // a note left sounding by the rollout…
    st.active_notes.insert((0, u4::new(3), u7::new(72)));
    let before = st.smfs[0].tracks[0].len();

    st.emit_closing_diagnostic(0, q);

    // 1 dangling off + 16 common-note ons + 16 offs, and the dangling set is drained.
    let events = st.smfs[0].tracks[0][before..].to_vec();
    assert_eq!(1 + 16 + 16, events.len());
    assert!(st.active_notes.is_empty());

    // dangling note-off: one musical step after the last event.
    assert_eq!(u28::new(q as u32), events[0].delta);
    assert!(matches!(
        events[0].kind,
        TrackEventKind::Midi { channel, message: MidiMessage::NoteOff { key, .. } }
            if channel == u4::new(3) && key == u7::new(72)
    ));
    // common note: channel i's on at index 1+i — first one a musical step later, rest
    // simultaneous.
    for i in 0..16u8 {
        let e = &events[1 + i as usize];
        assert_eq!(u28::new(if i == 0 { q as u32 } else { 0 }), e.delta);
        assert!(matches!(
            e.kind,
            TrackEventKind::Midi { channel, message: MidiMessage::NoteOn { key, .. } }
                if channel == u4::new(i) && key == u7::new(60)
        ));
    }
    // released together four musical steps later.
    for i in 0..16u8 {
        let e = &events[17 + i as usize];
        assert_eq!(u28::new(if i == 0 { 4 * q as u32 } else { 0 }), e.delta);
        assert!(matches!(
            e.kind,
            TrackEventKind::Midi { channel, message: MidiMessage::NoteOff { key, .. } }
                if channel == u4::new(i) && key == u7::new(60)
        ));
    }
}

#[test]
fn marker_note_skips_channels_already_sounding_that_key_and_leaves_tracking_alone() {
    let config = NoteSequenceConfig::new();
    let q = config.quantization;
    let mut st = SmfState::new(1, &config);
    // channel 5 is mid-note on the marker key: the marker must not note-off it.
    st.active_notes
        .insert((0, u4::new(5), u7::new(MARKER_KEY_SWITCH)));
    let before = st.smfs[0].tracks[0].len();

    st.emit_marker_note(0, q, MARKER_KEY_SWITCH, 2);

    // 15 ons + 15 offs (channel 5 skipped in both), tracking untouched.
    let events = st.smfs[0].tracks[0][before..].to_vec();
    assert_eq!(15 + 15, events.len());
    assert!(
        st.active_notes
            .contains(&(0, u4::new(5), u7::new(MARKER_KEY_SWITCH)))
    );
    for e in &events {
        let TrackEventKind::Midi { channel, message } = e.kind else {
            panic!("marker events must be channel messages");
        };
        assert_ne!(u4::new(5), channel);
        assert!(matches!(
            message,
            MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. }
                if key == u7::new(MARKER_KEY_SWITCH)
        ));
    }
    // deltas: one musical step to the first on, `hold_musical_steps` = 2 musical steps to the
    // first off.
    assert_eq!(u28::new(q as u32), events[0].delta);
    assert_eq!(u28::new(0), events[1].delta);
    assert_eq!(u28::new(2 * q as u32), events[15].delta);
    assert_eq!(u28::new(0), events[16].delta);
}

/// Class-indexed `note_on` multi-hot of the CLEANED tick (index 0 = the rest sentinel).
fn on_mask(classes: usize, sounding: &[usize]) -> Vec<f32> {
    let mut v = vec![0f32; classes];
    for &c in sounding {
        v[c] = 1.;
    }
    v
}

#[test]
fn finger_slots_keep_the_decodes_own_layout_instead_of_re_deriving_one() {
    // The decode put class 3 on finger1 (e.g. its register band under MovingHand). The
    // re-encoded feedback must keep it there: re-deriving the layout here (the old
    // sticky pass) would fill the lowest free finger and hand back [3, 0, 0] — a key on
    // a finger the model never trained to see it on.
    let slots = reconcile_finger_slots(&[0, 3, 0], &[0, 0, 0], &on_mask(5, &[3]), true, 3);
    assert_eq!(vec![0, 3, 0], slots);
}

#[test]
fn a_sustained_key_is_pinned_to_the_finger_already_holding_it() {
    // finger2 holds class 2; the decode drifted it to finger0 without the note ending.
    // Both parse-path layouts hold a key on ONE finger for its whole sounding run, and
    // an un-erased drift reads as two slot changes in one tick (one-change-per-tick).
    let slots = reconcile_finger_slots(&[2, 0, 0], &[0, 0, 2], &on_mask(5, &[2]), true, 3);
    assert_eq!(vec![0, 0, 2], slots);
}

#[test]
fn a_released_key_frees_its_finger_for_whatever_the_decode_put_there() {
    // class 3 stopped sounding, so finger0 is not pinned; the decode's new class 4 on
    // finger1 stays on finger1 (a genuine relocation is never erased).
    let slots = reconcile_finger_slots(&[0, 4, 0], &[3, 0, 0], &on_mask(5, &[4]), true, 3);
    assert_eq!(vec![0, 4, 0], slots);
}

#[test]
fn a_new_key_displaced_by_a_pinned_one_falls_back_to_the_lowest_free_finger() {
    // finger1 sustains class 2 (pinned) while the decode moved 2 to finger0 and asked
    // for a new class 4 on finger1. The pin wins; the new key takes the lowest free
    // finger — the rare arbitration case, and the only place a fallback rule applies.
    let slots = reconcile_finger_slots(&[2, 4, 0], &[0, 2, 0], &on_mask(5, &[2, 4]), true, 3);
    assert_eq!(vec![4, 2, 0], slots);
}

#[test]
fn keys_dropped_by_the_cleaning_keep_no_finger() {
    // A channel with no instrument emits no notes, so the cleaned tick sounds nothing —
    // the slots must not carry keys the re-encode would then feed back as sounding.
    let slots = reconcile_finger_slots(&[1, 3, 0], &[0, 3, 0], &on_mask(5, &[]), true, 3);
    assert_eq!(vec![0, 0, 0], slots);
}

#[test]
fn a_mid_stack_two_fingers_one_key_collision_passes_through_untouched() {
    // `expand_lane` emits exactly this transient on a register re-rank: one change per
    // tick means the arriving finger takes the key a tick BEFORE the leaving one gives
    // it up, so both hold class 3 while the stack bit still says "more coming". Erasing
    // it here would hand the model a state its training stream never contains.
    let slots = reconcile_finger_slots(&[3, 3, 0], &[0, 3, 0], &on_mask(5, &[3]), false, 3);
    assert_eq!(vec![3, 3, 0], slots);
}

#[test]
fn a_collision_on_a_settled_tick_releases_the_newcomer() {
    // Same decode, but the tick settles — the grammar admits no collision there (nor on
    // any single-change tick). Finger1 already held class 3, so finger0 is the newcomer
    // and rests; the note keeps sounding on finger1 rather than being dropped.
    let slots = reconcile_finger_slots(&[3, 3, 0], &[0, 3, 0], &on_mask(5, &[3]), true, 3);
    assert_eq!(vec![0, 3, 0], slots);
}

#[test]
fn a_collision_carried_in_from_a_stack_resolves_when_the_stack_settles() {
    // The previous (mid-stack) tick legally left class 3 on two fingers. At the settled
    // tick the lowest-index holder keeps it, even when the decode still asks for both.
    let slots = reconcile_finger_slots(&[3, 3, 0], &[3, 3, 0], &on_mask(5, &[3]), true, 3);
    assert_eq!(vec![3, 0, 0], slots);
}

#[test]
fn the_sampled_render_keeps_the_historical_stem_and_argmax_is_a_sibling() {
    // A run directory holds both decodes of the same span, so the two must not collide —
    // and the sampled one must keep the name every existing render, script and habit already
    // uses (`generation-0-0.mid`, `teacher-forced-0-0.mid`).
    assert_eq!("generation", decode_stem("generation", DecodeSource::Sampled));
    assert_eq!(
        "generation-argmax",
        decode_stem("generation", DecodeSource::Greedy)
    );
    assert_eq!(
        "teacher-forced-argmax",
        decode_stem("teacher-forced", DecodeSource::Greedy)
    );
    // the ground-truth dump names no decode: every tick of it is real io.
    assert_eq!(
        "quantized-song",
        decode_stem("quantized-song", DecodeSource::RealIo)
    );
}

// ---- grid-driven timing, and the chunked span it unlocks ----

/// A `[LANES, 1, io_dim]` real tick: every lane resting, `stacking` naming the lanes whose
/// stack bit is set ("more coming").
/// One global tick of hard io. `established` names the lanes that have taken their opening
/// turn by the END of this tick, and `actor` the lane whose change this tick applies.
///
/// The change is always an **instrument establishment** — the opening lead-in's own shape,
/// and the simplest change that is unambiguously real: `none → some` moves the lane tick,
/// needs no prior state, and is what the grammar requires before a lane may sound at all.
///
/// **The stream a caller builds has to be a valid one.** A tick that names a change but
/// leaves the lane tick identical is not something `expand_lane` can emit, and the cleaner projects
/// it back onto a hold — so a seed built from no-op changes would be feeding the rollout a
/// grammar the corpus does not contain. Hence `established` accumulates.
fn timing_tick(
    io: &IoConfig,
    more: bool,
    actor: Option<usize>,
    established: &[usize],
    device: &Device,
) -> Tensor<3> {
    let io_dim = io.io_dim();
    let lane_ticks: Vec<Tensor<1>> = (0..LANES)
        .map(|l| {
            let mut tick = SingleTickNotes::new(io);
            tick.note_on_finger_slots = Some(vec![0usize; io.note_on_fingers]);
            tick.note_on_finger_held = Some(vec![0usize; io.note_on_fingers]);
            if established.contains(&l) {
                tick.set_instrument(Some(crate::song::instruments::InstrumentIndex(0)));
            }
            tick.change = Some(crate::song::note_sequence::ChangeSlot::Instrument);
            let mut lane_io = vec![0.0f32; io_dim];
            tick.write_io_with(
                &mut lane_io,
                io,
                l == crate::song::instruments::DRUM_LANE,
                crate::song::note_sequence::LaneTickOverlay {
                    acting: actor == Some(l),
                    stack_bit: more,
                    waiting: false,
                },
            );
            Tensor::<1>::from_floats(lane_io.as_slice(), device)
        })
        .collect();
    Tensor::stack::<2>(lane_ticks, 0).reshape([LANES, 1, io_dim])
}

#[test]
fn grid_timing_reads_the_musical_step_clock_and_freeze_off_the_real_grid_columns() {
    // Hand-derived against the documented grammar. The stack bit is GLOBAL and the acting
    // column names the one lane allowed to move, so the freeze is simply "everyone else":
    //
    //   tick 0: musical step continues, lane 0 acts -> musical step 0, all lanes but 0 frozen
    //   tick 1: musical step ends,      lane 3 acts -> still musical step 0, all but 3 frozen
    //   tick 2: a fresh one-tick musical step, nobody -> musical step 1, all 16 frozen
    let device = Device::default();
    let io = IoConfig::new().with_note_on_fingers(2);
    let ticks = vec![
        timing_tick(&io, true, Some(0), &[], &device),
        timing_tick(&io, false, Some(3), &[], &device),
        timing_tick(&io, false, None, &[], &device),
    ];
    let change_idx = io.io_dim() - io.change_bins();
    let acting_idx = change_idx - io.acting_width();
    let t = real_grid_timing(&ticks, 3, acting_idx - io.stack_width(), acting_idx);

    // the musical-step clock freezes for the whole of the stacked musical step, then advances
    // once.
    assert_eq!(vec![0, 0, 1], t.musical_step_pos);
    assert_eq!(vec![0, 1, 0], t.pos_in_musical_step);
    assert_eq!(vec![true, false, false], t.more);
    let frozen_at = |tick: usize| -> Vec<bool> { t.frozen[tick * LANES..(tick + 1) * LANES].to_vec() };
    assert_eq!(
        (0..LANES).map(|l| l != 0).collect::<Vec<_>>(),
        frozen_at(0)
    );
    assert_eq!(
        (0..LANES).map(|l| l != 3).collect::<Vec<_>>(),
        frozen_at(1)
    );
    assert!(
        frozen_at(2).iter().all(|&f| f),
        "a musical step that nothing moves in freezes every lane"
    );
}

#[test]
fn a_chunked_span_answers_every_tick_exactly_as_stepping_would() {
    // The teacher-forced render resolves its whole span in ONE forward. That is only sound if
    // it is the same function as the recurrent path it replaces — including the two things
    // this wiring could get wrong and the model-level parity test cannot see: which real
    // ticks are fed as inputs, and which clock position each one is paired with.
    //
    // The clock is ENABLED here on purpose: with it off, an off-by-one in the pairing would
    // pass unnoticed. The chunk length is 2 on purpose too: the 2 start latents and 5 input
    // ticks are then 4 chunks, the last one padded, so the span crosses chunk boundaries.
    let device = Device::default();
    let io = IoConfig::new().with_note_on_fingers(2);
    let model_cfg = IoArConfig::new(
        1,
        Mamba3Config::new(2)
            .with_state_rank(2)
            .with_expand(1)
            .with_per_head_dim(1)
            .with_ngroups(1)
            .with_mimo_rank(1)
            .with_rotation_fraction(1.0)
            .with_rotation(RotationKind::Complex2D),
    )
    .with_scan_options(Mamba3ScanOptions::new(SsdPath::SerialRecalculated).with_chunk_len(Some(2)))
    .with_io_layout(&io)
    .with_finger_factor_dim(Some(4))
    .with_lane_factor_dim(Some(3))
    .with_lane_out_dim(Some(3))
    .with_octave_cond_rank(Some(2))
    .with_member_cond_rank(Some(2))
    .with_clock(crate::song::clock::ClockConfig::new().with_enabled(true));
    let model = model_cfg.clone().init(&device);
    let config = GenerationConfig::new(model_cfg, NoteSequenceConfig::new(), io.clone());

    // a span whose musical steps have different widths, so `musical_step_pos` is not just
    // `0, 1, 2, …`.
    let ticks: Vec<Tensor<3>> = [
        (true, Some(0usize)),
        (false, Some(1)),
        (false, None),
        (true, Some(3)),
        (false, Some(4)),
        (false, None),
    ]
    .iter()
    .map(|&(more, actor)| timing_tick(&io, more, actor, &[], &device))
    .collect();
    let total = ticks.len();
    let change_idx = io.io_dim() - io.change_bins();
    let acting_idx = change_idx - io.acting_width();
    let timing = real_grid_timing(&ticks, total, acting_idx - io.stack_width(), acting_idx);

    let (chunked, _chain) = chunked_span(
        &model,
        &config,
        &ticks,
        &timing.musical_step_pos,
        &mut ClassCursors::stream(),
        &device,
    );

    // the recurrent path the rollout used to run: prime for tick 0, then one step per tick
    // carrying that tick's clock position.
    let mut caches = model.layers.zero_caches(1, &device);
    let mut cursors = ClassCursors::stream();
    let width = LANES * io.io_dim();
    for t in 0..total {
        let stepped: Tensor<2> = if t == 0 {
            let (out, c) = model.prime(1, caches, &mut cursors);
            caches = c;
            out.expect("the start latents answer tick 0").0
        } else {
            let clock = crate::song::clock::clock_signals(
                &config.model.clock.periods,
                &[timing.musical_step_pos[t]],
                &device,
            )
            .reshape([1, config.model.clock.dim()]);
            let (y, c, _chain) = model.step(
                ticks[t - 1].clone().reshape([1, width]),
                Some(clock),
                caches,
                &mut cursors,
            );
            caches = c;
            y
        };
        let want = chunked.clone().narrow(1, t, 1).reshape([1, width]);
        let diff = (stepped - want).abs().max().into_scalar::<f32>();
        assert!(
            diff < 1e-4,
            "tick {t}: the chunked span and the recurrent path disagree by {diff}"
        );
    }
}

#[test]
fn the_rollout_capture_records_every_tick_without_perturbing_the_render() {
    // `--lane-diag`'s free-run half reads the rollout from the INSIDE rather than re-running
    // the loop, so the dump cannot disagree with `generation-*.mid` about timing, cleaning or
    // the per-lane freeze. That only holds if the capture is inert: same rng draws, same
    // bytes. Run the identical rollout twice — once plain, once capturing — and compare.
    let device = Device::default();
    let io = IoConfig::new().with_note_on_fingers(2);
    let model_cfg = IoArConfig::new(
        1,
        Mamba3Config::new(2)
            .with_state_rank(2)
            .with_expand(1)
            .with_per_head_dim(1)
            .with_ngroups(1)
            .with_mimo_rank(1)
            .with_rotation_fraction(1.0)
            .with_rotation(RotationKind::Complex2D),
    )
    .with_io_layout(&io)
    .with_finger_factor_dim(Some(4))
    .with_lane_factor_dim(Some(3))
    .with_lane_out_dim(Some(3))
    .with_octave_cond_rank(Some(2))
    .with_member_cond_rank(Some(2));
    let model = model_cfg.clone().init(&device);
    let config = GenerationConfig::new(model_cfg, NoteSequenceConfig::new(), io.clone())
        .with_batch_size(1)
        .with_items(1);

    // Each tick strikes ONE new lane, keeping the earlier ones sounding — a stream whose
    // every named change really changes something, as the grid's own output is.
    // Each tick establishes ONE more lane, exactly as the opening lead-in does — a stream
    // whose every named change really changes something, as the grid's own output is.
    let seed: Vec<Tensor<3>> = [
        (true, 0usize, vec![0usize]),
        (true, 1, vec![0, 1]),
        (false, 3, vec![0, 1, 3]),
    ]
    .iter()
    .map(|(more, actor, done)| timing_tick(&io, *more, Some(*actor), done, &device))
    .collect();
    let total = seed.len() + 4; // 3 teacher-forced seed ticks, then 4 free-run
    let outputs = [(DecodeSource::Sampled, "generation")];
    let dir = std::env::temp_dir().join("midi_gen_rollout_capture_test");
    let (plain, captured) = (dir.join("plain"), dir.join("captured"));

    let run = |out: &std::path::Path, cap: Option<&mut RolloutCapture>| {
        std::fs::create_dir_all(out).unwrap();
        rollout(
            Some(&model),
            &config,
            &device,
            Rollout {
                real_ticks: &seed,
                feed_real: seed.len(),
                emit_real: seed.len(),
                total,
                outputs: &outputs,
            },
            out,
            // the SAME seed both times: a capture that drew from the rng would diverge here
            &mut ChaCha8Rng::seed_from_u64(7),
            cap,
        );
    };
    let mut capture = RolloutCapture::default();
    run(&plain, None);
    run(&captured, Some(&mut capture));

    // `items` defaults to 10 and the rollout loops over it, so a capture on a multi-song
    // config would silently concatenate the trajectories. It must refuse instead.
    let many = GenerationConfig::new(
        config.model.clone(),
        config.note_sequence_config.clone(),
        io.clone(),
    )
    .with_batch_size(1)
    .with_items(2);
    let mut two = RolloutCapture::default();
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rollout(
            Some(&model),
            &many,
            &device,
            Rollout {
                real_ticks: &seed,
                feed_real: seed.len(),
                emit_real: seed.len(),
                total,
                outputs: &outputs,
            },
            &captured,
            &mut ChaCha8Rng::seed_from_u64(7),
            Some(&mut two),
        );
    }));
    assert!(caught.is_err(), "a captured rollout must reject items > 1");

    let a = std::fs::read(plain.join("generation-0-0.mid")).unwrap();
    let b = std::fs::read(captured.join("generation-0-0.mid")).unwrap();
    assert_eq!(a, b, "capturing changed the render");

    let width = LANES * io.io_dim();
    assert_eq!(total, capture.predicted.len());
    assert_eq!(total * width, capture.logits.len());
    assert_eq!(total * width, capture.decoded.len());
    // the seed is emitted as truth, everything past it is the model's own
    let want: Vec<f32> = (0..total)
        .map(|t| if t < seed.len() { 0.0 } else { 1.0 })
        .collect();
    assert_eq!(want, capture.predicted);
    // `decoded` is CLEANED io — hard 0/1 values, never logits.
    assert!(
        capture.decoded.iter().all(|v| *v == 0.0 || *v == 1.0),
        "the decoded stream must be hard io"
    );
    // and over the teacher-forced seed it is exactly the ticks that were fed in
    for (t, tick) in seed.iter().enumerate() {
        let want: Vec<f32> = tick
            .clone()
            .reshape([width])
            .into_data()
            .iter::<f32>()
            .collect();
        assert_eq!(
            want,
            capture.decoded[t * width..(t + 1) * width].to_vec(),
            "seed tick {t} was not reproduced in the capture"
        );
    }

    // THE claim of the serialized grammar, checked on the free run rather than on the grid:
    // every committed tick moves at most one lane. It holds by construction — the acting head
    // is one draw over the 16 lanes plus "nothing moves", and the rollout copies every lane it
    // does not name — so a spurious event can only DISPLACE a real one, never ride alongside
    // it. If the freeze or the draw ever stopped being exclusive this is where it would show.
    let io_dim = io.io_dim();
    let acting_at = io_dim - io.change_bins() - io.acting_width();
    for t in 0..total {
        let actors: Vec<usize> = (0..LANES)
            .filter(|&l| capture.decoded[t * width + l * io_dim + acting_at] > 0.5)
            .collect();
        assert!(actors.len() <= 1, "tick {t} moved {actors:?}");
    }
}

#[test]
fn the_runaway_guard_touches_the_stack_column_and_nothing_else() {
    // The guard replaces ONE column of the io. It used to rebuild the io as
    // `prefix ++ forced`, which was the whole io back when the stack bit was last — with
    // `acting` and `change` after it that silently returned an io 10 floats short, and the
    // failure surfaced far away, as a width mismatch inside the cleaning stage. So this pins
    // the two things that matter: the width survives, and only the stack column moves.
    let device = Device::default();
    let io = IoConfig::new().with_note_on_fingers(2);
    let io_dim = io.io_dim();
    let stack_idx = io_dim - io.change_bins() - io.acting_width() - io.stack_width();
    let rows = 2 * LANES;

    // an io whose every column is distinct, so a dropped or reordered one cannot hide.
    let host: Vec<f32> = (0..rows * io_dim).map(|i| i as f32 + 1.0).collect();
    let before = Tensor::<3>::from_data(
        burn::tensor::TensorData::new(host.clone(), [rows, 1, io_dim]),
        &device,
    );
    // force the second decode's lanes only.
    let force: Vec<f32> = (0..rows)
        .map(|r| if r >= LANES { 1.0 } else { 0.0 })
        .collect();
    let after = force_settled(before, &force, stack_idx, &device);

    assert_eq!(
        [rows, 1, io_dim],
        after.dims(),
        "the io must keep its width"
    );
    let got: Vec<f32> = after.into_data().iter::<f32>().collect();
    for (r, &forced) in force.iter().enumerate() {
        for c in 0..io_dim {
            let i = r * io_dim + c;
            if c == stack_idx && forced > 0.5 {
                assert_eq!(-30.0, got[i], "row {r} must be forced settled");
            } else {
                assert_eq!(host[i], got[i], "row {r} column {c} must be untouched");
            }
        }
    }
}
