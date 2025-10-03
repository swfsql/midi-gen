use crate::ticker_data::Bipolar;
use crate::ticker_data::MidiTickerData;
use crate::ticker_data::stats::StatsConfig;
use midly::Smf;
use midly::num::*;
use soundfont::SoundFont2;
use std::collections::HashMap;

// note: index 56 is never used, so we are kept with 8 drum instruments
pub const DRUM_SETS: [usize; 8] = [0usize, 8, 16, 24, 25, 32, 40, 48];
pub fn smf_to_ticker_data<'a>(
    _sf2: &SoundFont2,
    smf: &Smf<'a>,
    stats: &StatsConfig,
) -> anyhow::Result<Vec<MidiTickerData>> {
    let drum_track = 9;

    match smf.header.format {
        midly::Format::SingleTrack => unimplemented!(),
        midly::Format::Parallel => {}
        midly::Format::Sequential => unimplemented!(),
    };

    // let mut metrical_timing: f32;
    let metrical_timing: u15;
    match smf.header.timing {
        midly::Timing::Metrical(metrical) => {
            metrical_timing = metrical;
            // metrical_timing =
            //     ((metrical.as_int() as u32) * 2) as f32 - u15::max_value().as_int() as f32;
        }
        midly::Timing::Timecode(_fps, _) => unimplemented!(),
    };

    // currently, all tempos are in track 0
    let track0 = &smf.tracks[0];
    let mut track0_tempos = vec![];
    {
        let mut track0_cum_delta = u28::new(0);
        for track0event in track0 {
            let delta = track0event.delta;
            assert!(
                track0_cum_delta.as_int() as usize + delta.as_int() as usize
                    <= u28::max_value().as_int() as usize
            );
            track0_cum_delta += delta;
            match track0event.kind {
                midly::TrackEventKind::Meta(meta_message) => match meta_message {
                    midly::MetaMessage::Tempo(tempo) => {
                        track0_tempos.push((track0_cum_delta, tempo));
                    }
                    _ => {}
                },
                _ => {}
            };
        }
    }

    let mut last_tempo_index = 0;
    let mut current_tempo = track0_tempos.get(last_tempo_index).unwrap().1;
    let reset_current_tempo = |last_tempo_index: &mut usize, current_tempo: &mut u24| {
        *last_tempo_index = 0;
        *current_tempo = track0_tempos.get(*last_tempo_index).unwrap().1;
    };
    let update_current_tempo = |current_tick: u28,
                                last_tempo_index: &mut usize,
                                current_tempo: &mut u24| loop {
        if let Some((next_tick, next_tempo)) = track0_tempos.iter().skip(*last_tempo_index).next() {
            if current_tick >= *next_tick {
                *last_tempo_index += 1;
                *current_tempo = *next_tempo;
            } else {
                break;
            }
        } else {
            break;
        };
    };

    let mut merged_events = vec![];
    for (_t, track) in smf.tracks.iter().enumerate() {
        // log::info!("track {t}");
        reset_current_tempo(&mut last_tempo_index, &mut current_tempo);
        let mut current_tick = u28::new(0);
        update_current_tempo(current_tick, &mut last_tempo_index, &mut current_tempo);
        // let mut events = vec![0];
        for (_e, event) in track.iter().enumerate() {
            let delta = event.delta;
            assert!(
                current_tick.as_int() as usize + delta.as_int() as usize
                    <= u28::max_value().as_int() as usize
            );
            current_tick += delta;

            let mut event_copy = event.clone();
            event_copy.delta = current_tick;
            merged_events.push(event_copy);

            // tracks.push(events);
        }
    }
    merged_events.sort_by(|a, b| a.delta.cmp(&b.delta));

    // drums are guaranteed to be kept at 9 (10th).
    let channel_shuffled = {
        use rand::seq::SliceRandom;
        let mut numbers: Vec<u4> = (0..16).into_iter().map(|n| u4::new(n)).collect();
        numbers.shuffle(&mut rand::rng());
        let drum_channel_index = numbers
            .iter()
            .enumerate()
            .find(|(_index, n)| **n == drum_track)
            .unwrap()
            .0;
        numbers.swap(drum_channel_index, drum_track as usize);
        numbers
    };

    // midi data and absolute tick
    let mut midi_data: Vec<(MidiTickerData, u28)> = vec![];
    // always add an "empty" end of track at the start of each song
    // we use the average values (aka zscore raw value of 0)
    midi_data.push((
        MidiTickerData::from_end_of_track(
            u15::new(stats.metrical_timing.mean as u16),
            u24::new(stats.tempo.mean as u32),
            u28::new(stats.delta.mean as u32),
            &stats,
        ),
        u28::new(0),
    ));
    let mut channel_instruments: Vec<Option<(usize, usize)>> = vec![None; 16];
    reset_current_tempo(&mut last_tempo_index, &mut current_tempo);
    let mut current_tick;
    let mut prev_tick = u28::new(0);
    assert!(merged_events.len() > 0);
    let last_event_index = merged_events.len() - 1;
    // log::info!("starting ordered events");
    let mut active_notes: HashMap<(u4, u7), usize> = HashMap::new();
    for (e, event) in merged_events.iter().enumerate() {
        current_tick = event.delta;
        let actual_delta = current_tick - prev_tick;
        prev_tick = current_tick;
        update_current_tempo(current_tick, &mut last_tempo_index, &mut current_tempo);

        match event.kind {
            midly::TrackEventKind::Midi { channel, message } => {
                // use shuffled channel
                let channel = channel_shuffled[channel.as_int() as usize];

                match message {
                    midly::MidiMessage::NoteOff { key, vel } => {
                        if let Some(note_event_index) = active_notes.get(&(channel, key)) {
                            let (note, note_tick) = midi_data.get_mut(*note_event_index).unwrap();
                            let note_duration = current_tick - *note_tick;
                            note.duration =
                                Bipolar::normalize(note_duration.as_int() as f32, &stats.duration);
                            note.off_velocity =
                                Bipolar::normalize(vel.as_int() as f32, &stats.off_velocity);
                        } else {
                            // ignore a note-off from a note that wasn't open
                        }
                        active_notes.remove(&(channel, key));
                    }
                    midly::MidiMessage::NoteOn { key, vel } => {
                        let instrument = channel_instruments
                            .get(channel.as_int() as usize)
                            .unwrap()
                            .unwrap_or_default();
                        let event_index = midi_data.len();

                        if vel == 0 {
                            // treat as a note_off
                            if let Some(note_event_index) = active_notes.get(&(channel, key)) {
                                let (note, note_tick) =
                                    midi_data.get_mut(*note_event_index).unwrap();
                                let note_duration = current_tick - *note_tick;
                                note.duration = Bipolar::normalize(
                                    note_duration.as_int() as f32,
                                    &stats.duration,
                                );
                                note.off_velocity =
                                    Bipolar::normalize(vel.as_int() as f32, &stats.off_velocity);
                            } else {
                                // ignore a note-off from a note that wasn't open
                            }
                            active_notes.remove(&(channel, key));
                        } else {
                            active_notes.insert((channel, key), event_index);
                            midi_data.push((
                                MidiTickerData::from_note_on(
                                    metrical_timing,
                                    current_tempo,
                                    actual_delta,
                                    channel,
                                    instrument.0,
                                    instrument.1,
                                    key,
                                    vel,
                                    &stats,
                                ),
                                current_tick,
                            ));
                        }
                    }
                    midly::MidiMessage::Controller { controller, value } => {
                        match controller.as_int() {
                            // Vibrato (Modulation Wheel)
                            1 => {
                                midi_data.push((
                                    MidiTickerData::from_cc1_vibrato(
                                        metrical_timing,
                                        current_tempo,
                                        actual_delta,
                                        channel,
                                        value,
                                        &stats,
                                    ),
                                    current_tick,
                                ));
                            }
                            // Channel volume
                            7 => {
                                midi_data.push((
                                    MidiTickerData::from_cc7_channel_volume(
                                        metrical_timing,
                                        current_tempo,
                                        actual_delta,
                                        channel,
                                        value,
                                        &stats,
                                    ),
                                    current_tick,
                                ));
                            }
                            // Pan
                            10 => {
                                midi_data.push((
                                    MidiTickerData::from_cc10_pan(
                                        metrical_timing,
                                        current_tempo,
                                        actual_delta,
                                        channel,
                                        value,
                                        &stats,
                                    ),
                                    current_tick,
                                ));
                            }
                            // Reverb (Effects 1 Depth)
                            91 => {
                                midi_data.push((
                                    MidiTickerData::from_cc91_reverb(
                                        metrical_timing,
                                        current_tempo,
                                        actual_delta,
                                        channel,
                                        value,
                                        &stats,
                                    ),
                                    current_tick,
                                ));
                            }
                            // Chorus (Effects 3 Depth)
                            93 => {
                                midi_data.push((
                                    MidiTickerData::from_cc93_chorus(
                                        metrical_timing,
                                        current_tempo,
                                        actual_delta,
                                        channel,
                                        value,
                                        &stats,
                                    ),
                                    current_tick,
                                ));
                            }
                            // ignore
                            _ => {}
                        };
                    }
                    midly::MidiMessage::ProgramChange { program } => {
                        let program = program.as_int() as usize;
                        let instrument_group;
                        let sub_index;
                        // drums
                        if channel == 9 {
                            instrument_group = 16;
                            if let Some((index, _val)) = DRUM_SETS
                                .iter()
                                .enumerate()
                                .find(|(_i, val)| **val == program)
                            {
                                sub_index = index;
                            } else {
                                // missing program fallbacks sub_index to 0
                                sub_index = 0;
                            };
                        }
                        // non-drums
                        else {
                            instrument_group = program / 8;
                            sub_index = program % 8;
                        }
                        channel_instruments[channel.as_int() as usize] =
                            Some((instrument_group, sub_index));
                    }
                    midly::MidiMessage::ChannelAftertouch { vel } => {
                        midi_data.push((
                            MidiTickerData::from_channel_aftertouch(
                                metrical_timing,
                                current_tempo,
                                actual_delta,
                                channel,
                                vel,
                                &stats,
                            ),
                            current_tick,
                        ));
                    }
                    midly::MidiMessage::PitchBend { bend } => {
                        midi_data.push((
                            MidiTickerData::from_channel_pitch_bend(
                                metrical_timing,
                                current_tempo,
                                actual_delta,
                                channel,
                                bend.0,
                                &stats,
                            ),
                            current_tick,
                        ));
                    }
                    //
                    // non-existing message
                    //
                    midly::MidiMessage::Aftertouch {
                        key: _key,
                        vel: _vel,
                    } => unimplemented!(),
                };
            }
            midly::TrackEventKind::Meta(meta_message) => match meta_message {
                midly::MetaMessage::EndOfTrack => {
                    if e == last_event_index {
                        midi_data.push((
                            MidiTickerData::from_end_of_track(
                                metrical_timing,
                                current_tempo,
                                actual_delta,
                                &stats,
                            ),
                            current_tick,
                        ));
                    }
                }
                //
                // ignored meta messages
                //
                midly::MetaMessage::TrackNumber(_) => {}
                midly::MetaMessage::Text(_items) => {}
                midly::MetaMessage::Copyright(_items) => {}
                midly::MetaMessage::TrackName(_items) => {}
                midly::MetaMessage::InstrumentName(_items) => {}
                midly::MetaMessage::Marker(_items) => {}
                midly::MetaMessage::Tempo(_u24) => {}
                midly::MetaMessage::TimeSignature(_, _, _, _) => {}
                midly::MetaMessage::KeySignature(_, _) => {}
                //
                // non-existing meta-messages
                //
                midly::MetaMessage::Lyric(_items) => unimplemented!(),
                midly::MetaMessage::CuePoint(_items) => unimplemented!(),
                midly::MetaMessage::ProgramName(_items) => unimplemented!(),
                midly::MetaMessage::DeviceName(_items) => unimplemented!(),
                midly::MetaMessage::MidiChannel(_u4) => unimplemented!(),
                midly::MetaMessage::MidiPort(_u7) => unimplemented!(),
                midly::MetaMessage::SmpteOffset(_smpte_time) => unimplemented!(),
                midly::MetaMessage::SequencerSpecific(_items) => unimplemented!(),
                midly::MetaMessage::Unknown(_, _items) => unimplemented!(),
            },
            //
            // non-existing events
            //
            midly::TrackEventKind::SysEx(_items) => unimplemented!(),
            midly::TrackEventKind::Escape(_items) => unimplemented!(),
        }
    }

    let midi_data = midi_data.into_iter().map(|(data, _tick)| data).collect();

    Ok(midi_data)
}
