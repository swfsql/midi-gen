use crate::ticker_data::Bipolar;
use crate::ticker_data::MidiTickerData;
use midly::Smf;
use midly::num::*;
use soundfont::SoundFont2;
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct RawStats {
    pub metrical_timing: Vec<f32>,
    pub tempo: Vec<f32>,
    pub delta: Vec<f32>,
    pub note: Vec<f32>,
    pub duration: Vec<f32>,
    pub on_velocity: Vec<f32>,
    pub off_velocity: Vec<f32>,
    pub channel_aftertouch: Vec<f32>,
    pub pitch_bend: Vec<f32>,
    pub cc1_vibrato: Vec<f32>,
    pub cc7_channel_volume: Vec<f32>,
    pub cc10_pan: Vec<f32>,
    pub cc91_reverb: Vec<f32>,
    pub cc93_chorus: Vec<f32>,
}

#[derive(burn::config::Config, Debug, PartialOrd, PartialEq)]
pub struct ZScore {
    #[config(default = 0.0)]
    pub mean: f32,
    #[config(default = 1.0)]
    pub stddev: f32,
}

impl Default for ZScore {
    fn default() -> Self {
        Self {
            mean: 0.,
            stddev: 1.,
        }
    }
}

#[derive(Default, burn::config::Config, Debug, PartialOrd, PartialEq)]
pub struct StatsConfig {
    pub metrical_timing: ZScore,
    pub tempo: ZScore,
    pub delta: ZScore,
    pub note: ZScore,
    pub duration: ZScore,
    pub on_velocity: ZScore,
    pub off_velocity: ZScore,
    pub channel_aftertouch: ZScore,
    pub pitch_bend: ZScore,
    pub cc1_vibrato: ZScore,
    pub cc7_channel_volume: ZScore,
    pub cc10_pan: ZScore,
    pub cc91_reverb: ZScore,
    pub cc93_chorus: ZScore,
}

pub fn mean(data: &[f32]) -> f32 {
    if data.is_empty() {
        return 0.0;
    }
    data.iter().sum::<f32>() / data.len() as f32
}

pub fn stddev(data: &[f32], mean_val: f32) -> f32 {
    if data.len() <= 1 {
        return 0.0;
    }
    let variance = data.iter().map(|&x| (x - mean_val).powi(2)).sum::<f32>() / data.len() as f32;
    if variance == 0. {
        crate::model::MIN_STD
    } else {
        variance.sqrt()
    }
}

impl ZScore {
    pub fn normalize(&self, raw_value: f32) -> f32 {
        if self.stddev == 0.0 {
            panic!("Standard deviation is zero; normalization undefined");
        }
        (raw_value - self.mean) / self.stddev
    }
    pub fn normalize_vec(&self, raw_values: &[f32]) -> Vec<f32> {
        if self.stddev == 0.0 {
            panic!("Standard deviation is zero; normalization undefined");
        }
        raw_values.into_iter().map(|x| self.normalize(*x)).collect()
    }
    pub fn denormalize(&self, normalized_value: f32) -> f32 {
        if self.stddev == 0.0 {
            panic!("Standard deviation is zero; denormalization undefined");
        }
        (normalized_value * self.stddev) + self.mean
    }

    pub fn from_values(data: &[f32]) -> Self {
        let mean = mean(data);
        let stddev = stddev(data, mean);
        Self { mean, stddev }
    }
}

pub fn gen_normalized_smf_stats() -> anyhow::Result<StatsConfig> {
    let mut acc_stats = RawStats::default();
    for entry in glob::glob("/shared/data/runescape/*.mid")? {
        let path = entry?;
        let bytes = std::fs::read(&path)?;
        let smf = Smf::parse(&bytes)?;

        let stats = smf_stats(&smf).unwrap();
        acc_stats.metrical_timing.extend(stats.metrical_timing);
        acc_stats.tempo.extend(stats.tempo);
        acc_stats.delta.extend(stats.delta);
        acc_stats.note.extend(stats.note);
        acc_stats.duration.extend(stats.duration);
        acc_stats.on_velocity.extend(stats.on_velocity);
        acc_stats.off_velocity.extend(stats.off_velocity);
        acc_stats
            .channel_aftertouch
            .extend(stats.channel_aftertouch);
        acc_stats.pitch_bend.extend(stats.pitch_bend);
        acc_stats.cc1_vibrato.extend(stats.cc1_vibrato);
        acc_stats
            .cc7_channel_volume
            .extend(stats.cc7_channel_volume);
        acc_stats.cc10_pan.extend(stats.cc10_pan);
        acc_stats.cc91_reverb.extend(stats.cc91_reverb);
        acc_stats.cc93_chorus.extend(stats.cc93_chorus);
    }
    Ok(StatsConfig {
        metrical_timing: ZScore::from_values(&acc_stats.metrical_timing),
        tempo: ZScore::from_values(&acc_stats.tempo),
        delta: ZScore::from_values(&acc_stats.delta),
        note: ZScore::from_values(&acc_stats.note),
        duration: ZScore::from_values(&acc_stats.duration),
        on_velocity: ZScore::from_values(&acc_stats.on_velocity),
        off_velocity: ZScore::from_values(&acc_stats.off_velocity),
        channel_aftertouch: ZScore::from_values(&acc_stats.channel_aftertouch),
        pitch_bend: ZScore::from_values(&acc_stats.pitch_bend),
        cc1_vibrato: ZScore::from_values(&acc_stats.cc1_vibrato),
        cc7_channel_volume: ZScore::from_values(&acc_stats.cc7_channel_volume),
        cc10_pan: ZScore::from_values(&acc_stats.cc10_pan),
        cc91_reverb: ZScore::from_values(&acc_stats.cc91_reverb),
        cc93_chorus: ZScore::from_values(&acc_stats.cc93_chorus),
    })
}

pub fn smf_stats<'a>(smf: &Smf<'a>) -> anyhow::Result<RawStats> {
    let drum_track = 9;
    let mut stats = RawStats::default();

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
                        stats.tempo.push(tempo.as_int() as f32);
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

    // note: information that gets normalized by this default stats are not really used for anything
    let default_stats = StatsConfig::default();
    assert_ne!(default_stats.cc10_pan.stddev, 0.);

    // midi data and absolute tick
    let mut midi_data: Vec<(MidiTickerData, u28)> = vec![];
    midi_data.push((
        MidiTickerData::from_end_of_track(u15::new(0), u24::new(0), u28::new(0), &default_stats),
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
                match message {
                    midly::MidiMessage::NoteOff { key, vel } => {
                        if let Some(note_event_index) = active_notes.get(&(channel, key)) {
                            let (note, note_tick) = midi_data.get(*note_event_index).unwrap();
                            let note_duration = current_tick - *note_tick;
                            stats.duration.push(note_duration.as_int() as f32);
                            stats.off_velocity.push(vel.as_int() as f32);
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
                                let (note, note_tick) = midi_data.get(*note_event_index).unwrap();
                                let note_duration = current_tick - *note_tick;
                                stats.duration.push(note_duration.as_int() as f32);
                                stats.off_velocity.push(vel.as_int() as f32);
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
                                    &default_stats,
                                ),
                                current_tick,
                            ));
                            stats.note.push(key.as_int() as f32);
                            stats.on_velocity.push(vel.as_int() as f32);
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
                                        &default_stats,
                                    ),
                                    current_tick,
                                ));
                                stats.cc1_vibrato.push(value.as_int() as f32);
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
                                        &default_stats,
                                    ),
                                    current_tick,
                                ));
                                stats.cc7_channel_volume.push(value.as_int() as f32);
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
                                        &default_stats,
                                    ),
                                    current_tick,
                                ));
                                stats.cc10_pan.push(value.as_int() as f32);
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
                                        &default_stats,
                                    ),
                                    current_tick,
                                ));
                                stats.cc91_reverb.push(value.as_int() as f32);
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
                                        &default_stats,
                                    ),
                                    current_tick,
                                ));
                                stats.cc93_chorus.push(value.as_int() as f32);
                            }
                            // ignore
                            _ => {}
                        };
                    }
                    midly::MidiMessage::ProgramChange { program } => continue,
                    midly::MidiMessage::ChannelAftertouch { vel } => {
                        midi_data.push((
                            MidiTickerData::from_channel_aftertouch(
                                metrical_timing,
                                current_tempo,
                                actual_delta,
                                channel,
                                vel,
                                &default_stats,
                            ),
                            current_tick,
                        ));
                        stats.channel_aftertouch.push(vel.as_int() as f32);
                    }
                    midly::MidiMessage::PitchBend { bend } => {
                        midi_data.push((
                            MidiTickerData::from_channel_pitch_bend(
                                metrical_timing,
                                current_tempo,
                                actual_delta,
                                channel,
                                bend.0,
                                &default_stats,
                            ),
                            current_tick,
                        ));
                        stats.pitch_bend.push(bend.0.as_int() as f32);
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
                                &default_stats,
                            ),
                            current_tick,
                        ));
                    }
                }
                //
                // ignored meta messages
                //
                midly::MetaMessage::TrackNumber(_) => continue,
                midly::MetaMessage::Text(_items) => continue,
                midly::MetaMessage::Copyright(_items) => continue,
                midly::MetaMessage::TrackName(_items) => continue,
                midly::MetaMessage::InstrumentName(_items) => continue,
                midly::MetaMessage::Marker(_items) => continue,
                midly::MetaMessage::Tempo(_u24) => continue,
                midly::MetaMessage::TimeSignature(_, _, _, _) => continue,
                midly::MetaMessage::KeySignature(_, _) => continue,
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
        stats.metrical_timing.push(metrical_timing.as_int() as f32);
        stats.tempo.push(current_tempo.as_int() as f32);
        stats.delta.push(actual_delta.as_int() as f32);
    }

    Ok(stats)
}
