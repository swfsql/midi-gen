//! Tests for the pure generation helpers: instrument channel rules and MIDI delta timing.
//!
//! [`resolve_decoded_instrument`] enforces the channel-9 drum rule. It upgrades melodic decodes
//! on channel 9 to drums and ignores drum decodes on melodic channels. The [`SmfState`] delta
//! helpers round, accumulate, and drain pending MIDI delta ticks as `u28` per batch row.

use super::*;

#[test]
fn resolve_instrument_class_zero_is_no_instrument() {
    // class 0 = "none" on any channel (melodic or drum).
    assert_eq!(None, resolve_decoded_instrument(0, 0));
    assert_eq!(None, resolve_decoded_instrument(0, 9));
}

#[test]
fn resolve_melodic_instrument_on_a_melodic_channel_is_kept() {
    // Class `n` maps to `InstrumentIndex(n - 1)`, so class 1 stays melodic on channel 0.
    let got = resolve_decoded_instrument(1, 0);
    assert_eq!(Some(InstrumentIndex(0)), got);
    assert!(!got.unwrap().is_drum());
}

#[test]
fn resolve_melodic_instrument_on_the_drum_channel_is_upgraded_to_drums() {
    // Upgrade a non-drum decode on channel 9 to the standard drum program.
    let got = resolve_decoded_instrument(1, 9);
    assert_eq!(Some(InstrumentIndex::from_drum_program(u7::new(0))), got);
    assert!(got.unwrap().is_drum());
}

#[test]
fn resolve_drum_instrument_on_the_drum_channel_is_kept() {
    // Keep a drum decode on channel 9 unchanged.
    let drum = InstrumentIndex::from_drum_program(u7::new(0));
    let got = resolve_decoded_instrument(drum.0 + 1, 9); // +1 undoes the class→index shift
    assert_eq!(Some(drum), got);
    assert!(got.unwrap().is_drum());
}

#[test]
fn resolve_drum_instrument_on_a_melodic_channel_is_ignored() {
    // Ignore a drum index on a melodic channel (`None` preserves the channel's held value).
    let drum = InstrumentIndex::from_drum_program(u7::new(0));
    assert_eq!(None, resolve_decoded_instrument(drum.0 + 1, 0));
}

#[test]
fn inc_delta_rounds_and_accumulates_per_batch() {
    let mut st = SmfState::new(2, &NoteSequenceConfig::new());
    // Batch 0 accumulates two rounded ticks (`1.4 -> 1` twice). Batch 1 stays independent.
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
    // Verify that `get_and_reset_delta` resets the accumulator to zero.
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

    // Expect 1 dangling NoteOff, 16 NoteOns, and 16 NoteOffs with `active_notes` empty.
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
    // Channel `i` starts at `1 + i`: first channel waits one musical step, others follow at 0.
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
            panic!("Marker events must be channel messages.");
        };
        assert_ne!(u4::new(5), channel);
        assert!(matches!(
            message,
            MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. }
                if key == u7::new(MARKER_KEY_SWITCH)
        ));
    }
    // Wait one musical step before the first NoteOn and two musical steps before the first NoteOff.
    assert_eq!(u28::new(q as u32), events[0].delta);
    assert_eq!(u28::new(0), events[1].delta);
    assert_eq!(u28::new(2 * q as u32), events[15].delta);
    assert_eq!(u28::new(0), events[16].delta);
}

/// Return a class-indexed `note_on` multi-hot slice (index 0 is rest).
fn on_mask(classes: usize, sounding: &[usize]) -> Vec<f32> {
    let mut v = vec![0f32; classes];
    for &c in sounding {
        v[c] = 1.;
    }
    v
}

#[test]
fn finger_slots_keep_the_decodes_own_layout_instead_of_re_deriving_one() {
    // Keep the decoded finger layout (such as a register band) instead of packing with
    // `FingerLayout::Sticky`, which would place the key on a different finger.
    let slots = reconcile_finger_slots(&[0, 3, 0], &[0, 0, 0], &on_mask(5, &[3]), true, 3);
    assert_eq!(vec![0, 3, 0], slots);
}

#[test]
fn a_sustained_key_is_pinned_to_the_finger_already_holding_it() {
    // Pin sustained key 2 to finger 2 so decode drift does not create two slot changes.
    let slots = reconcile_finger_slots(&[2, 0, 0], &[0, 0, 2], &on_mask(5, &[2]), true, 3);
    assert_eq!(vec![0, 0, 2], slots);
}

#[test]
fn a_released_key_frees_its_finger_for_whatever_the_decode_put_there() {
    // Class 3 ended, so finger 0 unpins and the new class 4 stays on finger 1.
    let slots = reconcile_finger_slots(&[0, 4, 0], &[3, 0, 0], &on_mask(5, &[4]), true, 3);
    assert_eq!(vec![0, 4, 0], slots);
}

#[test]
fn a_new_key_displaced_by_a_pinned_one_falls_back_to_the_lowest_free_finger() {
    // Finger 1 keeps sustained class 2, so displaced class 4 moves to lowest free finger 0.
    let slots = reconcile_finger_slots(&[2, 4, 0], &[0, 2, 0], &on_mask(5, &[2, 4]), true, 3);
    assert_eq!(vec![4, 2, 0], slots);
}

#[test]
fn keys_dropped_by_the_cleaning_keep_no_finger() {
    // Drop keys that do not sound in `note_on` so feedback never emits muted notes.
    let slots = reconcile_finger_slots(&[1, 3, 0], &[0, 3, 0], &on_mask(5, &[]), true, 3);
    assert_eq!(vec![0, 0, 0], slots);
}

#[test]
fn a_mid_stack_two_fingers_one_key_collision_passes_through_untouched() {
    // Allow two fingers to hold one key mid-stack while `settled` is `false`.
    // During a register swap, `expand_lane` assigns the new finger before releasing the other.
    let slots = reconcile_finger_slots(&[3, 3, 0], &[0, 3, 0], &on_mask(5, &[3]), false, 3);
    assert_eq!(vec![3, 3, 0], slots);
}

#[test]
fn a_collision_on_a_settled_tick_releases_the_newcomer() {
    // Release the newcomer finger 0 at a settled tick so sustained finger 1 keeps class 3.
    let slots = reconcile_finger_slots(&[3, 3, 0], &[0, 3, 0], &on_mask(5, &[3]), true, 3);
    assert_eq!(vec![0, 3, 0], slots);
}

#[test]
fn a_collision_carried_in_from_a_stack_resolves_when_the_stack_settles() {
    // Resolve a carried collision at a settled tick in favor of the lowest-index finger.
    let slots = reconcile_finger_slots(&[3, 3, 0], &[3, 3, 0], &on_mask(5, &[3]), true, 3);
    assert_eq!(vec![3, 0, 0], slots);
}

#[test]
fn the_sampled_render_keeps_the_historical_stem_and_argmax_is_a_sibling() {
    // Sampled renders keep the plain stem, while greedy renders add `-argmax`.
    assert_eq!("generation", decode_stem("generation", DecodeSource::Sampled));
    assert_eq!(
        "generation-argmax",
        decode_stem("generation", DecodeSource::Greedy)
    );
    assert_eq!(
        "teacher-forced-argmax",
        decode_stem("teacher-forced", DecodeSource::Greedy)
    );
    // Ground-truth renders emit real io and keep the plain stem.
    assert_eq!(
        "quantized-song",
        decode_stem("quantized-song", DecodeSource::RealIo)
    );
}

// ---- grid-driven timing, and the chunked span it unlocks ----

/// Build one `[LANES, 1, io_dim]` tick of hard io with an instrument-establishment change.
///
/// `more` sets the global stack bit. `actor` names the acting lane, and `established` lists
/// the lanes that hold an instrument at the end of this tick. Every lane rests all fingers.
/// Using `none -> some` instrument sets produces legal ticks without prior note state.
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
    // Verify the musical-step clock and per-lane freeze against the real grid columns.
    // Tick 0 (`more = true`, `actor = 0`): musical step 0, freeze all except lane 0.
    // Tick 1 (`more = false`, `actor = 3`): musical step 0, freeze all except lane 3.
    // Tick 2 (`more = false`, `actor = None`): musical step 1, freeze all 16 lanes.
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

    // The musical-step clock holds during the stack and increments after the settled tick.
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
        "A hold tick freezes all 16 lanes."
    );
}

#[test]
fn a_chunked_span_answers_every_tick_exactly_as_stepping_would() {
    // Verify that `chunked_span` matches recurrent `prime` and `step` at every tick.
    // Enable the clock to catch off-by-one timing mismatches, and use `chunk_len = 2` so
    // the 2 start latents plus 5 input ticks cross 4 chunks with padding.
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

    // Run the recurrent path: prime for tick 0, then step each tick with its clock position.
    let mut caches = model.layers.zero_caches(1, &device);
    let mut cursors = ClassCursors::stream();
    let width = LANES * io.io_dim();
    for t in 0..total {
        let stepped: Tensor<2> = if t == 0 {
            let (out, c) = model.prime(1, caches, &mut cursors);
            caches = c;
            out.expect("Start latents must answer tick 0.").0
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
            "Tick {t}: chunked span and recurrent path differ by {diff}."
        );
    }
}

#[test]
fn the_rollout_capture_records_every_tick_without_perturbing_the_render() {
    // Verify that `RolloutCapture` records the free-run rollout without changing RNG draws or
    // output MIDI bytes. Run identical inputs with and without capture and compare outputs.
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

    // Establish one lane per tick so every named change produces a valid grid tick.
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
            // Use the same RNG seed to prove capture draws no random numbers.
            &mut ChaCha8Rng::seed_from_u64(7),
            cap,
        );
    };
    let mut capture = RolloutCapture::default();
    run(&plain, None);
    run(&captured, Some(&mut capture));

    // Reject `items > 1` when capturing so multiple songs do not concatenate into one buffer.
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
    assert!(caught.is_err(), "Captured rollout must reject items > 1.");

    let a = std::fs::read(plain.join("generation-0-0.mid")).unwrap();
    let b = std::fs::read(captured.join("generation-0-0.mid")).unwrap();
    assert_eq!(a, b, "Capture changed the render.");

    let width = LANES * io.io_dim();
    assert_eq!(total, capture.predicted.len());
    assert_eq!(total * width, capture.logits.len());
    assert_eq!(total * width, capture.decoded.len());
    // Emit the teacher-forced prefix as `0.0` and model predictions as `1.0`.
    let want: Vec<f32> = (0..total)
        .map(|t| if t < seed.len() { 0.0 } else { 1.0 })
        .collect();
    assert_eq!(want, capture.predicted);
    // Verify `decoded` holds hard 0/1 io values rather than raw logits.
    assert!(
        capture.decoded.iter().all(|v| *v == 0.0 || *v == 1.0),
        "Decoded stream must hold hard io."
    );
    // Verify the teacher-forced prefix reproduces the input ticks verbatim.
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
            "Capture missed prefix tick {t}."
        );
    }

    // Verify that every committed tick moves at most one lane under the serialized grammar.
    // The acting output head selects at most one lane, and frozen lanes keep stored io.
    let io_dim = io.io_dim();
    let acting_at = io_dim - io.change_bins() - io.acting_width();
    for t in 0..total {
        let actors: Vec<usize> = (0..LANES)
            .filter(|&l| capture.decoded[t * width + l * io_dim + acting_at] > 0.5)
            .collect();
        assert!(actors.len() <= 1, "Tick {t} moved multiple lanes: {actors:?}.");
    }
}

#[test]
fn the_runaway_guard_touches_the_stack_column_and_nothing_else() {
    // Pin the runaway guard: keep the io width and replace only the stack column.
    // Preserving columns after `stack` avoids dropping `acting` and `change`.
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
        "Io must keep its width."
    );
    let got: Vec<f32> = after.into_data().iter::<f32>().collect();
    for (r, &forced) in force.iter().enumerate() {
        for c in 0..io_dim {
            let i = r * io_dim + c;
            if c == stack_idx && forced > 0.5 {
                assert_eq!(-30.0, got[i], "Row {r} must settle.");
            } else {
                assert_eq!(host[i], got[i], "Row {r} column {c} must stay unchanged.");
            }
        }
    }
}
