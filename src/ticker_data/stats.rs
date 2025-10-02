use crate::ticker_data::Bipolar;
use crate::ticker_data::MidiTickerData;
use midly::Smf;
use midly::num::*;
use soundfont::SoundFont2;
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct RawStats {
    /// Classes count.
    ///
    /// [`MidiTickerData::is_end_of_track`] | [`MidiTickerData::is_note`] | [`MidiTickerData::is_control_change`].
    pub classes: [usize; 3],
    /// Raw value (int to f32).
    pub metrical_timing: Vec<f32>,
    /// Raw value (int to f32).
    pub tempo: Vec<f32>,
    /// Raw value (int to f32).
    pub delta: Vec<f32>,
    /// Channels count.
    ///
    /// Non-drums | drums.
    pub channel: [usize; 2],
    /// Instrument groups count.
    ///
    /// 16 normal instruments | drums.
    pub instrument_group: [usize; 17],
    /// Instrument sub index count.
    pub instrument_sub_index: [usize; 8],
    /// Raw value (int to f32).
    pub note: Vec<f32>,
    /// Raw value (int to f32).
    pub duration: Vec<f32>,
    /// Raw value (int to f32).
    pub on_velocity: Vec<f32>,
    /// Raw value (int to f32).
    pub off_velocity: Vec<f32>,
    /// Channel effects count.
    ///
    /// channel_aftertouch | pitch_bend | cc1_vibrato | cc7_channel_volume | cc10_pan | cc91_reverb | cc93_chorus.
    pub channel_effects: [usize; 7],
    /// Raw value (int to f32).
    pub channel_aftertouch: Vec<f32>,
    /// Raw value (int to f32).
    pub pitch_bend: Vec<f32>,
    /// Raw value (int to f32).
    pub cc1_vibrato: Vec<f32>,
    /// Raw value (int to f32).
    pub cc7_channel_volume: Vec<f32>,
    /// Raw value (int to f32).
    pub cc10_pan: Vec<f32>,
    /// Raw value (int to f32).
    pub cc91_reverb: Vec<f32>,
    /// Raw value (int to f32).
    pub cc93_chorus: Vec<f32>,
}

/// Informaiton required to normalize or denormalize to and from a zscore.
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
    /// Negative entropy, value=0.5193263.
    pub classes: f32,
    /// mean: 765.55927, stddev: 240.91792.
    pub metrical_timing: ZScore,
    /// mean: 519317.6, stddev: 120441.07.
    pub tempo: ZScore,
    /// mean: 27.422987, stddev: 133.79115.
    pub delta: ZScore,
    /// Negative entropy, e.g. value=2.724209.
    pub channels: f32,
    /// Negative entropy, e.g. value=2.3510323.
    pub instrument_group: f32,
    /// Negative entropy, e.g. value=1.8241191.
    pub instrument_sub_index: f32,
    /// mean: 57.877808, stddev: 14.354342.
    pub note: ZScore,
    /// mean: 341.19888, stddev: 906.29706.
    pub duration: ZScore,
    /// mean: 90.90815, stddev: 22.736103.
    pub on_velocity: ZScore,
    /// mean: 0.10162079, stddev: 2.5462103.
    pub off_velocity: ZScore,
    /// Negative entropy, e.g. value=1.0978588.
    pub channel_effects: f32,
    /// mean: 0.0, stddev: 0.001.
    pub channel_aftertouch: ZScore,
    /// mean: 6557.9956, stddev: 3400.4094.
    pub pitch_bend: ZScore,
    /// mean: 57.62447, stddev: 35.49382.
    pub cc1_vibrato: ZScore,
    /// mean: 59.027996, stddev: 32.336575.
    pub cc7_channel_volume: ZScore,
    /// mean: 62.19319, stddev: 33.294777.
    pub cc10_pan: ZScore,
    /// mean: 66.04762, stddev: 41.717274.
    pub cc91_reverb: ZScore,
    /// mean: 24.5, stddev: 28.98994.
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
        crate::model::MIN_STDDEV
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

fn array_add<const N: usize>(a: &mut [usize; N], b: &[usize; N]) {
    for i in 0..N {
        a[i] += b[i];
    }
}

pub fn gen_normalized_smf_stats() -> anyhow::Result<StatsConfig> {
    let mut acc_stats = RawStats::default();
    for entry in glob::glob("/shared/data/runescape/*.mid")? {
        let path = entry?;
        let bytes = std::fs::read(&path)?;
        let smf = Smf::parse(&bytes)?;

        let stats = smf_stats(&smf).unwrap();
        array_add(&mut acc_stats.classes, &stats.classes);
        acc_stats.metrical_timing.extend(stats.metrical_timing);
        acc_stats.tempo.extend(stats.tempo);
        acc_stats.delta.extend(stats.delta);
        array_add(&mut acc_stats.channel, &stats.channel);
        array_add(&mut acc_stats.instrument_group, &stats.instrument_group);
        array_add(
            &mut acc_stats.instrument_sub_index,
            &stats.instrument_sub_index,
        );
        acc_stats.note.extend(stats.note);
        acc_stats.duration.extend(stats.duration);
        acc_stats.on_velocity.extend(stats.on_velocity);
        acc_stats.off_velocity.extend(stats.off_velocity);
        array_add(&mut acc_stats.channel_effects, &stats.channel_effects);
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
    let entropy_from_probs = |item_probs: &[f32]| -> f32 {
        item_probs
            .into_iter()
            // element-wise entropy, i.e. element-wise expectation of the probability
            .map(|prob| prob * f32::ln(*prob))
            .sum()
    };
    let entropy_from_count = |num_items: &[usize]| -> f32 {
        let total: usize = num_items.iter().sum();
        let item_probs: Vec<f32> = num_items
            .into_iter()
            // element-wise probability
            .map(|num_item| *num_item as f32 / total as f32)
            .collect();
        entropy_from_probs(&item_probs)
    };

    // channel
    let channel_total: usize = acc_stats.channel.iter().sum();
    let channel_non_drum_average = acc_stats.channel[0] as f32 / (channel_total as f32 * 15.);
    let mut channel_probs = vec![channel_non_drum_average; 15]; // non-drums
    channel_probs.push(acc_stats.channel[1] as f32 / channel_total as f32); // drums

    Ok(StatsConfig {
        classes: -entropy_from_count(&acc_stats.classes),
        metrical_timing: ZScore::from_values(&acc_stats.metrical_timing),
        tempo: ZScore::from_values(&acc_stats.tempo),
        delta: ZScore::from_values(&acc_stats.delta),
        channels: -entropy_from_probs(&channel_probs),
        instrument_group: -entropy_from_count(&acc_stats.instrument_group),
        instrument_sub_index: -entropy_from_count(&acc_stats.instrument_sub_index),
        note: ZScore::from_values(&acc_stats.note),
        duration: ZScore::from_values(&acc_stats.duration),
        on_velocity: ZScore::from_values(&acc_stats.on_velocity),
        off_velocity: ZScore::from_values(&acc_stats.off_velocity),
        channel_effects: -entropy_from_count(&acc_stats.channel_effects),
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

    // TODO: check statistics and use the averages
    // midi_data.push((
    //     MidiTickerData::from_end_of_track(u15::new(0), u24::new(0), u28::new(0), &default_stats),
    //     u28::new(0),
    // ));
    let mut channel_instruments: Vec<Option<(usize, usize)>> = vec![None; 16];
    reset_current_tempo(&mut last_tempo_index, &mut current_tempo);
    let mut current_tick = u28::new(0);
    let mut prev_tick;
    assert!(merged_events.len() > 0);
    let last_event_index = merged_events.len() - 1;
    // log::info!("starting ordered events");
    let mut active_notes: HashMap<(u4, u7), usize> = HashMap::new();
    for (e, event) in merged_events.iter().enumerate() {
        prev_tick = current_tick;
        current_tick = event.delta;
        let actual_delta = current_tick - prev_tick;
        update_current_tempo(current_tick, &mut last_tempo_index, &mut current_tempo);

        match event.kind {
            midly::TrackEventKind::Midi { channel, message } => {
                match message {
                    midly::MidiMessage::NoteOff { key, vel } => {
                        // note: this is not considered a new event, but changes a previously defined one.
                        if let Some(note_event_index) = active_notes.get(&(channel, key)) {
                            let (_note, note_tick) = midi_data.get(*note_event_index).unwrap();
                            let note_duration = current_tick - *note_tick;
                            stats.duration.push(note_duration.as_int() as f32);
                            stats.off_velocity.push(vel.as_int() as f32);
                        } else {
                            // ignore a note-off from a note that wasn't open
                        }
                        active_notes.remove(&(channel, key));
                        continue; // skip timings
                    }
                    midly::MidiMessage::NoteOn { key, vel } => {
                        // note: this is a new event that encompasses of an instrument and note.
                        let instrument = channel_instruments
                            .get(channel.as_int() as usize)
                            .unwrap()
                            .unwrap_or_default();
                        let event_index = midi_data.len();

                        if vel == 0 {
                            // treat as a note_off
                            if let Some(note_event_index) = active_notes.get(&(channel, key)) {
                                let (_note, note_tick) = midi_data.get(*note_event_index).unwrap();
                                let note_duration = current_tick - *note_tick;
                                stats.duration.push(note_duration.as_int() as f32);
                                stats.off_velocity.push(vel.as_int() as f32);
                            } else {
                                // ignore a note-off from a note that wasn't open
                                continue; // skip timings
                            }
                            active_notes.remove(&(channel, key));
                        } else {
                            // actual note-on
                            stats.classes[1] += 1; // it's a new note
                            if instrument.0 == 16 {
                                stats.channel[1] += 1; // drums
                            } else {
                                stats.channel[0] += 1; // non-drums
                            };
                            stats.instrument_group[instrument.0] += 1; // already accounts for drums' case
                            stats.instrument_sub_index[instrument.1] += 1; // already accounts for drums' case
                            stats.note.push(key.as_int() as f32);
                            stats.on_velocity.push(vel.as_int() as f32);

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
                                // get timings
                            ));
                        }
                    }
                    midly::MidiMessage::Controller { controller, value } => {
                        match controller.as_int() {
                            // Vibrato (Modulation Wheel)
                            1 => {
                                stats.classes[2] += 1; // effect
                                stats.channel_effects[2] += 1;
                                stats.cc1_vibrato.push(value.as_int() as f32);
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
                                // get timings
                            }
                            // Channel volume
                            7 => {
                                stats.classes[2] += 1; // effect
                                stats.channel_effects[3] += 1;
                                stats.cc7_channel_volume.push(value.as_int() as f32);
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
                                // get timings
                            }
                            // Pan
                            10 => {
                                stats.classes[2] += 1; // effect
                                stats.channel_effects[4] += 1;
                                stats.cc10_pan.push(value.as_int() as f32);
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
                                // get timings
                            }
                            // Reverb (Effects 1 Depth)
                            91 => {
                                stats.classes[2] += 1; // effect
                                stats.channel_effects[5] += 1;
                                stats.cc91_reverb.push(value.as_int() as f32);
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
                                // get timings
                            }
                            // Chorus (Effects 3 Depth)
                            93 => {
                                stats.classes[2] += 1; // effect
                                stats.delta.push(actual_delta.as_int() as f32);
                                stats.channel_effects[6] += 1;
                                stats.cc93_chorus.push(value.as_int() as f32);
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
                                // get timings
                            }
                            // ignore
                            _ => {
                                continue; // skip timings
                            }
                        };
                    }
                    midly::MidiMessage::ProgramChange { program } => {
                        let program = program.as_int() as usize;
                        let instrument_group;
                        let sub_index;
                        // drums
                        if channel == 9 {
                            instrument_group = 16;
                            if let Some((index, _val)) = crate::ticker_data::smf::DRUM_SETS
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
                        continue; // skip timings
                    }
                    midly::MidiMessage::ChannelAftertouch { vel } => {
                        stats.classes[2] += 1; // effect
                        stats.channel_effects[0] += 1;
                        stats.channel_aftertouch.push(vel.as_int() as f32);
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
                        // get timings
                    }
                    midly::MidiMessage::PitchBend { bend } => {
                        stats.classes[2] += 1; // effect
                        stats.channel_effects[1] += 1;
                        stats.pitch_bend.push(bend.0.as_int() as f32);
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
                        // get timings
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
                    stats.classes[0] += 1; // end-of-track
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
                    // get timings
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
