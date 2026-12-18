use super::*;
use crate::song::instruments::{DRUM_KEYS, DRUM_PROGRAMS, NON_DRUM_PROGRAMS};

#[test]
fn tempo_bin_round_trip_stays_within_half_step() {
    for bin in 0..TEMPO_BINS as u8 {
        let bpm = tempo_bin_to_bpm(bin);
        assert_eq!(bin, bpm_to_tempo_bin(bpm));
        let us = tempo_bin_to_us_per_quarter(bin);
        assert_eq!(bin, us_per_quarter_to_tempo_bin(us));
    }
}

#[test]
fn duration_table_round_trips_exact_entries() {
    for (idx, &ticks) in DURATION_TICKS.iter().enumerate() {
        assert_eq!(idx as u8, ticks_to_duration_bin(ticks));
        assert_eq!(ticks, duration_bin_to_ticks(idx as u8));
    }
}

#[test]
fn parse_and_export_round_trip_preserves_tempo_drums_and_melody() {
    let config = SliceConfig::new();
    let original = SliceSong {
        song_id: 0,
        roster: Roster::from_programs(&[0, 5]),
        slices: vec![
            Slice {
                delta: 0,
                events: vec![
                    Event::Tempo {
                        bin: bpm_to_tempo_bin(100.0),
                    },
                    Event::DrumKit { kit: 1 },
                    Event::Drum { key: 8 },
                    Event::Melodic {
                        voice: 0,
                        pitch: 60,
                        duration: ticks_to_duration_bin(24),
                    },
                    Event::Melodic {
                        voice: 1,
                        pitch: 64,
                        duration: ticks_to_duration_bin(12),
                    },
                ],
            },
            Slice {
                delta: 24,
                events: vec![
                    Event::Tempo {
                        bin: bpm_to_tempo_bin(140.0),
                    },
                    Event::Melodic {
                        voice: 0,
                        pitch: 67,
                        duration: ticks_to_duration_bin(48),
                    },
                ],
            },
        ],
    };

    let smf = to_smf(&original, &config);
    let reparsed = parse_smf(&smf, &config);
    assert_eq!(original, reparsed);
}

#[test]
fn long_rest_splits_into_wait_slices_and_round_trips() {
    let config = SliceConfig::new();
    let mut smf = Smf::new(Header::new(
        Format::SingleTrack,
        Timing::Metrical(u15::new(480)),
    ));
    let tpqn = 480u32;
    let track = vec![
        TrackEvent {
            delta: u28::new(0),
            kind: TrackEventKind::Midi {
                channel: u4::new(0),
                message: MidiMessage::NoteOn {
                    key: u7::new(60),
                    vel: u7::new(90),
                },
            },
        },
        TrackEvent {
            delta: u28::new(tpqn / 2),
            kind: TrackEventKind::Midi {
                channel: u4::new(0),
                message: MidiMessage::NoteOff {
                    key: u7::new(60),
                    vel: u7::new(0),
                },
            },
        },
        // Rest 4.5 quarter notes -> total gap from tick 0 is 5 quarter notes = 120 beat ticks.
        TrackEvent {
            delta: u28::new(tpqn * 4 + tpqn / 2),
            kind: TrackEventKind::Midi {
                channel: u4::new(0),
                message: MidiMessage::NoteOn {
                    key: u7::new(62),
                    vel: u7::new(90),
                },
            },
        },
        TrackEvent {
            delta: u28::new(tpqn),
            kind: TrackEventKind::Midi {
                channel: u4::new(0),
                message: MidiMessage::NoteOff {
                    key: u7::new(62),
                    vel: u7::new(0),
                },
            },
        },
        TrackEvent {
            delta: u28::new(0),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        },
    ];
    smf.tracks.push(track);

    let song = parse_smf(&smf, &config);
    // 120 = 48 + 48 + 24 -> 2 wait slices + final note slice.
    assert_eq!(4, song.slices.len());
    assert_eq!(48, song.slices[1].delta);
    assert!(song.slices[1].events.is_empty());
    assert_eq!(48, song.slices[2].delta);
    assert!(song.slices[2].events.is_empty());
    assert_eq!(24, song.slices[3].delta);

    let exported = to_smf(&song, &config);
    let reparsed = parse_smf(&exported, &config);
    assert_eq!(song, reparsed);
}

#[test]
fn overflow_slice_splits_with_zero_delta_and_drops_no_notes() {
    let config = SliceConfig::new().with_max_events_per_slice(2);
    let mut smf = Smf::new(Header::new(
        Format::SingleTrack,
        Timing::Metrical(u15::new(24)),
    ));
    let mut track = Vec::new();
    for pitch in [60u8, 64, 67, 72] {
        track.push(TrackEvent {
            delta: u28::new(0),
            kind: TrackEventKind::Midi {
                channel: u4::new(0),
                message: MidiMessage::NoteOn {
                    key: u7::new(pitch),
                    vel: u7::new(90),
                },
            },
        });
    }
    for (i, pitch) in [60u8, 64, 67, 72].into_iter().enumerate() {
        track.push(TrackEvent {
            delta: u28::new(if i == 0 { 24 } else { 0 }),
            kind: TrackEventKind::Midi {
                channel: u4::new(0),
                message: MidiMessage::NoteOff {
                    key: u7::new(pitch),
                    vel: u7::new(0),
                },
            },
        });
    }
    track.push(TrackEvent {
        delta: u28::new(0),
        kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
    });
    smf.tracks.push(track);

    let song = parse_smf(&smf, &config);
    // 1 Tempo + 4 Melodic = 5 events -> 3 slices (2, 2, 1), all at delta 0.
    assert_eq!(3, song.slices.len());
    assert_eq!(5, song.event_count());
    assert_eq!(4, song.note_count());
    assert_eq!(0, song.slices[0].delta);
    assert_eq!(0, song.slices[1].delta);
    assert_eq!(0, song.slices[2].delta);
}

/// The voice segment flags only voices that sound now. It keeps no latch of voices played before.
#[test]
fn causal_context_tracks_harmony_voices_and_beat_phase() {
    let song = SliceSong {
        song_id: 0,
        roster: Roster::from_programs(&[0, 0, 7, 7, 9, 3]),
        slices: vec![
            Slice {
                delta: 0,
                events: vec![Event::Melodic {
                    voice: 0,
                    pitch: 60,
                    duration: ticks_to_duration_bin(24),
                }],
            },
            Slice {
                delta: 12,
                events: vec![Event::Melodic {
                    voice: 5,
                    pitch: 64,
                    duration: ticks_to_duration_bin(24),
                }],
            },
            Slice {
                delta: 12,
                events: vec![],
            },
            Slice {
                delta: 12,
                events: vec![],
            },
        ],
    };

    let ctx = song.causal_context();
    assert_eq!(4, ctx.len());
    assert_eq!(160, SLICE_CONTEXT_DIM);

    // Before slice 0 (t=0): nothing sounds. Beat phase cos(0) = 1.
    assert_eq!(0.0, ctx[0][CTX_HARMONY_OFFSET + 60]);
    assert_eq!(0.0, ctx[0][CTX_VOICE_OFFSET]);
    assert!((ctx[0][CTX_BEAT_OFFSET + 1] - 1.0).abs() < 1e-6);

    // Before slice 1 (t=12): pitch 60 and voice 0 ring until t=24. Voice 5 is silent.
    assert_eq!(1.0, ctx[1][CTX_HARMONY_OFFSET + 60]);
    assert_eq!(0.0, ctx[1][CTX_HARMONY_OFFSET + 64]);
    assert_eq!(1.0, ctx[1][CTX_VOICE_OFFSET]);
    assert_eq!(0.0, ctx[1][CTX_VOICE_OFFSET + 5]);
    // Quarter-note period (24) at t=12 -> half turn -> cos(pi) = -1.
    assert!((ctx[1][CTX_BEAT_OFFSET + 3] + 1.0).abs() < 1e-5);

    // Before slice 2 (t=24): pitch 60 and voice 0 ended. Pitch 64 and voice 5 ring.
    assert_eq!(0.0, ctx[2][CTX_HARMONY_OFFSET + 60]);
    assert_eq!(1.0, ctx[2][CTX_HARMONY_OFFSET + 64]);
    assert_eq!(0.0, ctx[2][CTX_VOICE_OFFSET]);
    assert_eq!(1.0, ctx[2][CTX_VOICE_OFFSET + 5]);

    // Before slice 3 (t=36): nothing sounds, and no voice flag stays set.
    assert_eq!(0.0, ctx[3][CTX_HARMONY_OFFSET + 64]);
    for v in 0..MAX_VOICES {
        assert_eq!(0.0, ctx[3][CTX_VOICE_OFFSET + v], "voice {v} keeps a latch");
    }
}

/// Sixteen voices need 16 melodic channels, but only 15 exist. Two voices share one channel.
#[test]
fn channel_allocator_handles_16_voices_without_touching_drums() {
    let config = SliceConfig::new();
    let mut slices = vec![Slice {
        delta: 0,
        events: vec![Event::Tempo {
            bin: bpm_to_tempo_bin(120.0),
        }],
    }];
    // Play 16 voices with distinct instruments one beat apart, plus drums.
    for voice in 0..MAX_VOICES as u8 {
        slices.push(Slice {
            delta: 24,
            events: vec![
                Event::Drum { key: 0 },
                Event::Melodic {
                    voice,
                    pitch: 60,
                    duration: ticks_to_duration_bin(12),
                },
            ],
        });
    }
    let programs: Vec<u8> = (0..MAX_VOICES as u8).collect();
    let song = SliceSong {
        song_id: 0,
        roster: Roster::from_programs(&programs),
        slices,
    };
    let smf = to_smf(&song, &config);
    let reparsed = parse_smf(&smf, &config);
    // Every melodic note and drum hit survives round-trip, and so does the roster.
    assert_eq!(song.note_count(), reparsed.note_count());
    assert_eq!(song.roster, reparsed.roster);
    let _ = (NON_DRUM_PROGRAMS[0], DRUM_PROGRAMS[0], DRUM_KEYS[0]);
}

/// Each `(channel, instrument)` pair is one voice, in first-onset order.
///
/// A program change on a channel starts a new voice. Two channels with one program are two
/// voices.
#[test]
fn parse_numbers_voices_by_first_onset() {
    let config = SliceConfig::new();
    let mut smf = Smf::new(Header::new(
        Format::SingleTrack,
        Timing::Metrical(u15::new(24)),
    ));
    let midi = |delta: u32, channel: u8, message: MidiMessage| TrackEvent {
        delta: u28::new(delta),
        kind: TrackEventKind::Midi {
            channel: u4::new(channel),
            message,
        },
    };
    let on = |key: u8| MidiMessage::NoteOn {
        key: u7::new(key),
        vel: u7::new(90),
    };
    let prog = |p: u8| MidiMessage::ProgramChange {
        program: u7::new(NON_DRUM_PROGRAMS[p as usize]),
    };
    let track = vec![
        midi(0, 0, prog(4)),
        midi(0, 1, prog(4)),
        // Tick 0: channel 1 plays first. Tick 12: channel 0. Tick 24: channel 0 on a new program.
        midi(0, 1, on(50)),
        midi(12, 0, on(60)),
        midi(12, 0, prog(9)),
        midi(0, 0, on(70)),
        TrackEvent {
            delta: u28::new(0),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        },
    ];
    smf.tracks.push(track);

    let song = parse_smf(&smf, &config);
    assert_eq!(Roster::from_programs(&[4, 4, 9]), song.roster);
    let voices: Vec<(u8, u8)> = song
        .slices
        .iter()
        .flat_map(|s| s.events.iter())
        .filter_map(|e| match *e {
            Event::Melodic { voice, pitch, .. } => Some((voice, pitch)),
            _ => None,
        })
        .collect();
    assert_eq!(vec![(0, 50), (1, 60), (2, 70)], voices);
}

/// Past [`MAX_VOICES`] voices, a new pair uses the voice with the same instrument, or it drops.
#[test]
fn voices_past_max_share_an_instrument_or_drop() {
    let config = SliceConfig::new();
    let mut smf = Smf::new(Header::new(
        Format::SingleTrack,
        Timing::Metrical(u15::new(24)),
    ));
    let midi = |delta: u32, channel: u8, message: MidiMessage| TrackEvent {
        delta: u28::new(delta),
        kind: TrackEventKind::Midi {
            channel: u4::new(channel),
            message,
        },
    };
    let mut track = Vec::new();
    // Channel 0 plays 17 instruments, one note each, 12 ticks apart.
    for (i, p) in (0..=MAX_VOICES as u8).enumerate() {
        track.push(midi(
            if i == 0 { 0 } else { 12 },
            0,
            MidiMessage::ProgramChange {
                program: u7::new(NON_DRUM_PROGRAMS[p as usize]),
            },
        ));
        track.push(midi(
            0,
            0,
            MidiMessage::NoteOn {
                key: u7::new(60),
                vel: u7::new(90),
            },
        ));
    }
    // Channel 1 plays instrument 0, which voice 0 already holds.
    track.push(midi(12, 1, MidiMessage::NoteOn {
        key: u7::new(40),
        vel: u7::new(90),
    }));
    track.push(TrackEvent {
        delta: u28::new(0),
        kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
    });
    smf.tracks.push(track);

    let song = parse_smf(&smf, &config);
    assert_eq!(MAX_VOICES, song.roster.active_count());
    // The 17th instrument drops, and the channel-1 note joins voice 0.
    assert_eq!(MAX_VOICES + 1, song.note_count());
    let last = song.slices.last().unwrap().events.last().copied();
    assert!(matches!(last, Some(Event::Melodic { voice: 0, pitch: 40, .. })));
}

#[test]
fn roster_reports_active_voices_and_prefix_shape() {
    let r = Roster::from_programs(&[3, 3, 8]);
    assert_eq!(3, r.active_count());
    assert!(r.is_prefix());
    assert_eq!(Some(8), r.program(2));
    assert!(!r.is_active(3));
    let mut gap = r;
    gap.programs[1] = None;
    assert!(!gap.is_prefix());
}

/// A velocity-0 NoteOn on the drum channel is a note-off and never starts a new hit.
#[test]
fn drum_velocity_zero_note_on_ends_hit_without_phantom_hit() {
    let config = SliceConfig::new();
    let mut smf = Smf::new(Header::new(
        Format::SingleTrack,
        Timing::Metrical(u15::new(24)),
    ));
    let drum_on = |delta: u32, key: u8, vel: u8| TrackEvent {
        delta: u28::new(delta),
        kind: TrackEventKind::Midi {
            channel: u4::new(DRUM_LANE as u8),
            message: MidiMessage::NoteOn {
                key: u7::new(key),
                vel: u7::new(vel),
            },
        },
    };
    let track = vec![
        // Hit at tick 0.
        drum_on(0, 36, 100),
        // Tick 24: the track writes the next hit before the end of the first hit.
        drum_on(24, 36, 100),
        drum_on(0, 36, 0),
        // Tick 30: end the second hit.
        drum_on(6, 36, 0),
        // Tick 40: a velocity-0 NoteOn without an open note has no effect.
        drum_on(10, 38, 0),
        TrackEvent {
            delta: u28::new(0),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        },
    ];
    smf.tracks.push(track);

    let song = parse_smf(&smf, &config);
    let key = drum_key_index(36).expect("key 36 is a drum key") as u8;
    let expected = vec![
        Slice {
            delta: 0,
            events: vec![
                Event::Tempo {
                    bin: bpm_to_tempo_bin(DEFAULT_TEMPO_BPM),
                },
                Event::DrumKit { kit: 0 },
                Event::Drum { key },
            ],
        },
        Slice {
            delta: 24,
            events: vec![Event::Drum { key }],
        },
    ];
    assert_eq!(expected, song.slices);
    assert_eq!(2, song.note_count());
}

/// Two copies of one melodic `(voice, pitch)` at one tick merge into the longest copy.
///
/// A same-tick retrigger on one channel closes the first copy after one tick, and the copies
/// merge. Two channels with the same program are two voices, so both of their copies stay.
#[test]
fn duplicate_melodic_voice_pitch_keeps_the_longest_copy() {
    let config = SliceConfig::new();
    let mut smf = Smf::new(Header::new(
        Format::SingleTrack,
        Timing::Metrical(u15::new(24)),
    ));
    let midi = |delta: u32, channel: u8, message: MidiMessage| TrackEvent {
        delta: u28::new(delta),
        kind: TrackEventKind::Midi {
            channel: u4::new(channel),
            message,
        },
    };
    let on = |key: u8| MidiMessage::NoteOn {
        key: u7::new(key),
        vel: u7::new(90),
    };
    let off = |key: u8| MidiMessage::NoteOff {
        key: u7::new(key),
        vel: u7::new(0),
    };
    let track = vec![
        // Channels 0 and 1 both keep program 0. Both play pitch 60: 12 and 24 ticks.
        midi(0, 0, on(60)),
        midi(0, 1, on(60)),
        // Channel 2 retriggers pitch 64 at tick 0, then holds it for 6 ticks.
        midi(0, 2, on(64)),
        midi(0, 2, on(64)),
        midi(6, 2, off(64)),
        midi(6, 0, off(60)),
        midi(12, 1, off(60)),
        TrackEvent {
            delta: u28::new(0),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        },
    ];
    smf.tracks.push(track);

    let song = parse_smf(&smf, &config);
    assert_eq!(1, song.slices.len());
    let melodic: Vec<Event> = song.slices[0]
        .events
        .iter()
        .copied()
        .filter(|e| e.kind() == EventKind::Melodic)
        .collect();
    assert_eq!(
        vec![
            Event::Melodic {
                voice: 0,
                pitch: 60,
                duration: ticks_to_duration_bin(12),
            },
            Event::Melodic {
                voice: 1,
                pitch: 60,
                duration: ticks_to_duration_bin(24),
            },
            Event::Melodic {
                voice: 2,
                pitch: 64,
                duration: ticks_to_duration_bin(6),
            },
        ],
        melodic
    );
}

#[test]
fn canonical_after_orders_kinds_and_rejects_repeats() {
    let mel = |voice: u8, pitch: u8| Event::Melodic {
        voice,
        pitch,
        duration: 3,
    };
    let tempo = Event::Tempo { bin: 1 };
    let kit = Event::DrumKit { kit: 0 };
    assert!(canonical_after(None, mel(5, 60)));
    assert!(canonical_after(Some(tempo), kit));
    assert!(!canonical_after(Some(tempo), tempo));
    assert!(!canonical_after(Some(kit), tempo));
    assert!(canonical_after(Some(kit), Event::Drum { key: 0 }));
    assert!(canonical_after(Some(Event::Drum { key: 3 }), Event::Drum { key: 4 }));
    assert!(!canonical_after(Some(Event::Drum { key: 3 }), Event::Drum { key: 3 }));
    assert!(canonical_after(Some(Event::Drum { key: 64 }), mel(0, 0)));
    assert!(!canonical_after(Some(mel(0, 0)), Event::Drum { key: 0 }));
    assert!(canonical_after(Some(mel(5, 60)), mel(5, 61)));
    assert!(canonical_after(Some(mel(5, 60)), mel(6, 10)));
    assert!(!canonical_after(Some(mel(5, 60)), mel(5, 60)));
    assert!(!canonical_after(Some(mel(5, 60)), mel(4, 70)));
}

/// Every slice that [`parse_smf`] writes passes the [`canonical_after`] rule of the decode mask.
#[test]
fn parsed_slices_pass_the_canonical_order_rule() {
    let config = SliceConfig::new().with_max_events_per_slice(4);
    let mut events = vec![Event::Tempo { bin: 7 }, Event::DrumKit { kit: 2 }];
    for key in [9u8, 2, 5] {
        events.push(Event::Drum { key });
    }
    for (voice, pitch) in [(3u8, 70u8), (0, 64), (3, 60), (0, 60), (7, 40)] {
        events.push(Event::Melodic {
            voice,
            pitch,
            duration: ticks_to_duration_bin(12),
        });
    }
    events.sort();
    let programs: Vec<u8> = (0..8).collect();
    let song = SliceSong {
        song_id: 0,
        roster: Roster::from_programs(&programs),
        slices: vec![Slice { delta: 0, events }],
    };
    let reparsed = parse_smf(&to_smf(&song, &config), &config);
    assert_eq!(10, reparsed.event_count());
    for slice in &reparsed.slices {
        let mut prev = None;
        for &ev in &slice.events {
            assert!(canonical_after(prev, ev), "{ev:?} breaks canonical order after {prev:?}");
            prev = Some(ev);
        }
    }
}

/// Transposition shifts melodic pitches, keeps drums intact, and stays in canonical order.
#[test]
fn melodic_transposition_and_safe_range() {
    let song = SliceSong {
        song_id: 7,
        roster: Roster::from_programs(&[0, 48]),
        slices: vec![Slice {
            delta: 0,
            events: vec![
                Event::Tempo { bin: 20 },
                Event::Drum { key: 8 },
                Event::Melodic {
                    voice: 0,
                    pitch: 3,
                    duration: 10,
                },
                Event::Melodic {
                    voice: 1,
                    pitch: 125,
                    duration: 10,
                },
            ],
        }],
    };
    assert_eq!((-3, 2), song.safe_transpose_range(5));
    let shifted = song.transposed(2);
    assert_eq!(song.roster, shifted.roster);
    assert_eq!(
        vec![
            Event::Tempo { bin: 20 },
            Event::Drum { key: 8 },
            Event::Melodic {
                voice: 0,
                pitch: 5,
                duration: 10,
            },
            Event::Melodic {
                voice: 1,
                pitch: 127,
                duration: 10,
            },
        ],
        shifted.slices[0].events
    );
}

/// Voice permutation remaps roster slots and melodic events, and keeps canonical order.
#[test]
fn voice_permutation_remaps_and_sorts() {
    let song = SliceSong {
        song_id: 9,
        roster: Roster::from_programs(&[6, 45, 73]),
        slices: vec![Slice {
            delta: 0,
            events: vec![
                Event::Drum { key: 5 },
                Event::Melodic {
                    voice: 0,
                    pitch: 60,
                    duration: 12,
                },
                Event::Melodic {
                    voice: 2,
                    pitch: 72,
                    duration: 12,
                },
            ],
        }],
    };
    let perm = song.permuted_voices(&[2, 0, 1]);
    assert_eq!(Roster::from_programs(&[45, 73, 6]), perm.roster);
    assert_eq!(
        vec![
            Event::Drum { key: 5 },
            Event::Melodic {
                voice: 1,
                pitch: 72,
                duration: 12,
            },
            Event::Melodic {
                voice: 2,
                pitch: 60,
                duration: 12,
            },
        ],
        perm.slices[0].events
    );
}
