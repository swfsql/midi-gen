use midly::Smf;
use midly::TrackEvent;
use midly::num::*;

pub fn reset_current_tempo(
    last_tempo_index: &mut usize,
    current_tempo: &mut u24,
    track0_tempos: &Vec<(u28, u24)>,
) {
    *last_tempo_index = 0;
    *current_tempo = track0_tempos.get(*last_tempo_index).unwrap().1;
}

pub fn update_current_tempo(
    current_tick: u28,
    last_tempo_index: &mut usize,
    current_tempo: &mut u24,
    track0_tempos: &Vec<(u28, u24)>,
) {
    loop {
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
    }
}

pub struct TickedEvent<'a> {
    pub inner: TrackEvent<'a>,
    /// The absolute tick (after delta).
    pub tick_after_delta: u28,
}

/// Returns (`track0event`, merged events).
pub fn merge_events<'a>(smf: &Smf<'a>) -> (Vec<(u28, u24)>, Vec<TickedEvent<'a>>) {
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

    let mut merged_events = vec![];
    for (_t, track) in smf.tracks.iter().enumerate() {
        let mut current_tick = u28::new(0);

        for (_e, event) in track.iter().enumerate() {
            let delta = event.delta;
            assert!(
                current_tick.as_int() as usize + delta.as_int() as usize
                    <= u28::max_value().as_int() as usize
            );
            current_tick += delta;

            let ticked_event = TickedEvent {
                inner: event.clone(),
                tick_after_delta: current_tick,
            };
            merged_events.push(ticked_event);
        }
    }
    merged_events.sort_by(|a, b| a.tick_after_delta.cmp(&b.tick_after_delta));
    (track0_tempos, merged_events)
}

// note: index 56 is never used, so we are kept with 8 drum instruments
pub const DRUM_SETS: [usize; 8] = [0usize, 8, 16, 24, 25, 32, 40, 48];
// pub fn smf_to_ticker_data<'a>(smf: &Smf<'a>, stats: &StatsConfig) -> Vec<MidiTickerData> {
//     let drum_track = 9;
//
//     match smf.header.format {
//         midly::Format::SingleTrack => unimplemented!(),
//         midly::Format::Parallel => {}
//         midly::Format::Sequential => unimplemented!(),
//     };
//
//     // let mut metrical_timing: f32;
//     let metrical_timing: u15;
//     match smf.header.timing {
//         midly::Timing::Metrical(metrical) => {
//             metrical_timing = metrical;
//             // metrical_timing =
//             //     ((metrical.as_int() as u32) * 2) as f32 - u15::max_value().as_int() as f32;
//         }
//         midly::Timing::Timecode(_fps, _) => unimplemented!(),
//     };
//
//     let (track0_tempos, merged_events) = merge_events(smf);
//     let mut last_tempo_index = 0;
//     let mut current_tempo = track0_tempos.get(last_tempo_index).unwrap().1;
//
//     // drums are guaranteed to be kept at 9 (10th).
//     let channel_shuffled = {
//         use rand::seq::SliceRandom;
//         let mut numbers: Vec<u4> = (0..16).into_iter().map(|n| u4::new(n)).collect();
//         numbers.shuffle(&mut rand::rng());
//         let drum_channel_index = numbers
//             .iter()
//             .enumerate()
//             .find(|(_index, n)| **n == drum_track)
//             .unwrap()
//             .0;
//         numbers.swap(drum_channel_index, drum_track as usize);
//         numbers
//     };
//
//     // midi data and absolute tick
//     let mut midi_data: Vec<MidiTickerData> = vec![];
//     // always add an "empty" end of track at the start of each song
//     // we mostly use the average values (aka zscore raw value of 0)
//     midi_data.push(MidiTickerData::from_end_of_track(
//         u15::new(stats.metrical_timing.mean as u16),
//         u24::new(stats.tempo.mean as u32),
//         u28::new(0),
//         u28::new(0),
//         &stats,
//     ));
//     let mut channel_instruments: Vec<Option<InstrumentIndex>> = vec![None; 16];
//     let () = reset_current_tempo(&mut last_tempo_index, &mut current_tempo, &track0_tempos);
//     let mut current_tick = u28::new(0);
//     let mut prev_tick;
//     assert!(merged_events.len() > 0);
//     let last_event_index = merged_events.len() - 1;
//     // log::info!("starting ordered events");
//     let mut active_notes: HashMap<(u4, u7), usize> = HashMap::new();
//     for (e, event) in merged_events.iter().enumerate() {
//         prev_tick = current_tick;
//         current_tick = event.tick_after_delta;
//         let actual_delta = current_tick - prev_tick;
//         let () = update_current_tempo(
//             current_tick,
//             &mut last_tempo_index,
//             &mut current_tempo,
//             &track0_tempos,
//         );
//
//         match event.inner.kind {
//             midly::TrackEventKind::Midi { channel, message } => {
//                 // use shuffled channel
//                 let channel = channel_shuffled[channel.as_int() as usize];
//
//                 match message {
//                     midly::MidiMessage::NoteOff { key, vel } => {
//                         // note: this is not considered a new event, but changes a previously defined one.
//                         if let Some(note_event_index) = active_notes.get(&(channel, key)) {
//                             let note = midi_data.get_mut(*note_event_index).unwrap();
//                             let note_duration = current_tick - note.tick_after_delta;
//                             note.duration =
//                                 Bipolar::normalize(note_duration.as_int() as f32, &stats.duration);
//                             note.off_velocity =
//                                 Bipolar::normalize(vel.as_int() as f32, &stats.off_velocity);
//                         } else {
//                             // ignore a note-off from a note that wasn't open
//                         }
//                         active_notes.remove(&(channel, key));
//                     }
//                     midly::MidiMessage::NoteOn { key, vel } => {
//                         let instrument_index = match channel_instruments
//                             .get(channel.as_int() as usize)
//                             .cloned()
//                             .unwrap() // channel selection should always be valid
//                         {
//                             Some(i) => i,
//                             // using a channel without any instrument configured for it yet
//                             None => {
//                                 let instrument_index = if channel == 9 {
//                                     // defaults to the first drum
//                                     let instrument_index =
//                                         InstrumentIndex::from_drum_program(u7::new(DRUM_PROGRAMS[0]));
//                                     log::warn!("default instrument set to {instrument_index:?} drum");
//                                     instrument_index
//                                 } else {
//                                     let instrument_index =
//                                         InstrumentIndex::from_non_drum_program(u7::new(NON_DRUM_PROGRAMS[0]));
//                                     log::warn!("default instrument set to {instrument_index:?}");
//                                     instrument_index
//                                 };
//                                 channel_instruments[channel.as_int() as usize] = Some(instrument_index.clone());
//                                 instrument_index
//                             }
//                         };
//                         let event_index = midi_data.len();
//
//                         if channel != 9 && vel == 0 {
//                             // treat as a note_off (for non-drums)
//                             if let Some(note_event_index) = active_notes.get(&(channel, key)) {
//                                 let note = midi_data.get_mut(*note_event_index).unwrap();
//                                 let note_duration = current_tick - note.tick_after_delta;
//                                 note.duration = Bipolar::normalize(
//                                     note_duration.as_int() as f32,
//                                     &stats.duration,
//                                 );
//                                 note.off_velocity =
//                                     Bipolar::normalize(vel.as_int() as f32, &stats.off_velocity);
//                             } else {
//                                 // ignore a "note-off" from a note that wasn't open
//                             }
//                             active_notes.remove(&(channel, key));
//                         } else {
//                             // actual note-on
//                             let previous_note_event_index: Option<usize> =
//                                 active_notes.insert((channel, key), event_index);
//                             if let Some(previous_note_event_index) = previous_note_event_index {
//                                 // only drums can have open-ended note-on
//                                 if channel != 9 {
//                                     // the previous non-drum note should be closed before the start of the
//                                     // new note
//                                     let prev_note =
//                                         midi_data.get_mut(previous_note_event_index).unwrap();
//                                     let prev_note_duration =
//                                         current_tick - prev_note.tick_after_delta;
//                                     prev_note.duration = Bipolar::normalize(
//                                         prev_note_duration.as_int() as f32,
//                                         &stats.duration,
//                                     );
//                                     prev_note.off_velocity =
//                                         Bipolar::normalize(0., &stats.off_velocity);
//                                 }
//                             }
//                             if channel == 9 {
//                                 assert!(
//                                     instrument_index.is_drum(),
//                                     "{instrument_index:?} should be a drum, channel 9"
//                                 );
//                                 midi_data.push(MidiTickerData::from_drum_note_on(
//                                     metrical_timing,
//                                     current_tempo,
//                                     actual_delta,
//                                     current_tick,
//                                     channel,
//                                     instrument_index,
//                                     key,
//                                     vel,
//                                     &stats,
//                                 ));
//                             } else {
//                                 midi_data.push(MidiTickerData::from_non_drum_note_on(
//                                     metrical_timing,
//                                     current_tempo,
//                                     actual_delta,
//                                     current_tick,
//                                     channel,
//                                     instrument_index,
//                                     key,
//                                     vel,
//                                     &stats,
//                                 ));
//                             }
//                         }
//                     }
//                     midly::MidiMessage::Controller { controller, value } => {
//                         match controller.as_int() {
//                             // Vibrato (Modulation Wheel)
//                             1 => {
//                                 midi_data.push(MidiTickerData::from_cc1_vibrato(
//                                     metrical_timing,
//                                     current_tempo,
//                                     actual_delta,
//                                     current_tick,
//                                     channel,
//                                     value,
//                                     &stats,
//                                 ));
//                             }
//                             // Channel volume
//                             7 => {
//                                 midi_data.push(MidiTickerData::from_cc7_channel_volume(
//                                     metrical_timing,
//                                     current_tempo,
//                                     actual_delta,
//                                     current_tick,
//                                     channel,
//                                     value,
//                                     &stats,
//                                 ));
//                             }
//                             // Pan
//                             10 => {
//                                 midi_data.push(MidiTickerData::from_cc10_pan(
//                                     metrical_timing,
//                                     current_tempo,
//                                     actual_delta,
//                                     current_tick,
//                                     channel,
//                                     value,
//                                     &stats,
//                                 ));
//                             }
//                             // Reverb (Effects 1 Depth)
//                             91 => {
//                                 midi_data.push(MidiTickerData::from_cc91_reverb(
//                                     metrical_timing,
//                                     current_tempo,
//                                     actual_delta,
//                                     current_tick,
//                                     channel,
//                                     value,
//                                     &stats,
//                                 ));
//                             }
//                             // Chorus (Effects 3 Depth)
//                             93 => {
//                                 midi_data.push(MidiTickerData::from_cc93_chorus(
//                                     metrical_timing,
//                                     current_tempo,
//                                     actual_delta,
//                                     current_tick,
//                                     channel,
//                                     value,
//                                     &stats,
//                                 ));
//                             }
//                             // ignore
//                             _ => {}
//                         };
//                     }
//                     midly::MidiMessage::ProgramChange { program } => {
//                         let instrument_index: InstrumentIndex = if channel == 9 {
//                             InstrumentIndex::from_drum_program(program)
//                         } else {
//                             InstrumentIndex::from_non_drum_program(program)
//                         };
//                         channel_instruments[channel.as_int() as usize] = Some(instrument_index);
//                     }
//                     midly::MidiMessage::ChannelAftertouch { vel } => {
//                         midi_data.push(MidiTickerData::from_channel_aftertouch(
//                             metrical_timing,
//                             current_tempo,
//                             actual_delta,
//                             current_tick,
//                             channel,
//                             vel,
//                             &stats,
//                         ));
//                     }
//                     midly::MidiMessage::PitchBend { bend } => {
//                         midi_data.push(MidiTickerData::from_channel_pitch_bend(
//                             metrical_timing,
//                             current_tempo,
//                             actual_delta,
//                             current_tick,
//                             channel,
//                             bend.0,
//                             &stats,
//                         ));
//                     }
//                     //
//                     // non-existing message
//                     //
//                     midly::MidiMessage::Aftertouch {
//                         key: _key,
//                         vel: _vel,
//                     } => unimplemented!(),
//                 };
//             }
//             midly::TrackEventKind::Meta(meta_message) => match meta_message {
//                 midly::MetaMessage::EndOfTrack => {
//                     if e == last_event_index {
//                         midi_data.push(MidiTickerData::from_end_of_track(
//                             metrical_timing,
//                             current_tempo,
//                             actual_delta,
//                             current_tick,
//                             &stats,
//                         ));
//                     }
//                 }
//                 //
//                 // ignored meta messages
//                 //
//                 midly::MetaMessage::TrackNumber(_) => {}
//                 midly::MetaMessage::Text(_items) => {}
//                 midly::MetaMessage::Copyright(_items) => {}
//                 midly::MetaMessage::TrackName(_items) => {}
//                 midly::MetaMessage::InstrumentName(_items) => {}
//                 midly::MetaMessage::Marker(_items) => {}
//                 midly::MetaMessage::Tempo(_u24) => {}
//                 midly::MetaMessage::TimeSignature(_, _, _, _) => {}
//                 midly::MetaMessage::KeySignature(_, _) => {}
//                 //
//                 // non-existing meta-messages
//                 //
//                 midly::MetaMessage::Lyric(_items) => unimplemented!(),
//                 midly::MetaMessage::CuePoint(_items) => unimplemented!(),
//                 midly::MetaMessage::ProgramName(_items) => unimplemented!(),
//                 midly::MetaMessage::DeviceName(_items) => unimplemented!(),
//                 midly::MetaMessage::MidiChannel(_u4) => unimplemented!(),
//                 midly::MetaMessage::MidiPort(_u7) => unimplemented!(),
//                 midly::MetaMessage::SmpteOffset(_smpte_time) => unimplemented!(),
//                 midly::MetaMessage::SequencerSpecific(_items) => unimplemented!(),
//                 midly::MetaMessage::Unknown(_, _items) => unimplemented!(),
//             },
//             //
//             // non-existing events
//             //
//             midly::TrackEventKind::SysEx(_items) => unimplemented!(),
//             midly::TrackEventKind::Escape(_items) => unimplemented!(),
//         }
//     }
//     for ((ch, _k), _e) in active_notes {
//         // only drums can have non-ending note-on
//         assert_eq!(ch, u4::new(9));
//     }
//
//     midi_data
// }
