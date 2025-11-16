use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::instruments::InstrumentIndex;
use burn::config::Config;
use burn::prelude::*;
use midly::Smf;
use midly::num::*;
use rand_distr::num_traits::Zero;
use std::collections::HashMap;

/// Overall note information of a single quantized tick.
#[derive(Clone, Debug, PartialEq)]
pub struct SingleTickNotes {
    /// Either 0. or 1.
    ///
    /// Shape: [ [`OuterConfig::note_on_bins`] ].
    pub note_on: Vec<f32>,

    /// Either 0. or 1.
    ///
    /// A `note_off_after` at time=T closes a previously open note-on from time=T-1 and before.
    /// If both `note_on` and `note_off_after` happens at the same time=T,
    /// then the `note_off_after` closes a previously opened `note_on` (from time=T-1 and earlier),
    /// and the current `note_on` opens a new note.
    ///
    /// Shape: [ [`OuterConfig::note_off_bins`] ].
    pub note_off_after: Vec<f32>,

    /// Either 0. or 1.
    /// One-hot encoding for classification, sums to 1.
    ///
    /// This is similar to [`InstrumentIndex`], but in here the first index,
    /// when set, is reserved to represent a "no-instrument" class.
    ///
    /// Shape: [ [`OuterConfig::instrument_bins`] ].
    pub instrument: Vec<f32>,
}

impl SingleTickNotes {
    /// Creates a new empty note information.
    ///
    /// - No notes are on nor off.
    /// - Instrument is set to none.
    pub fn new(config: &OuterConfig) -> Self {
        let mut _self = Self {
            note_on: vec![0.; config.note_on_bins],
            note_off_after: vec![0.; config.note_off_bins],
            instrument: vec![0.; config.instrument_bins],
        };
        _self.set_instrument(None);
        _self
    }

    /// Sets an "on" note key.
    ///
    /// See [`Self::note_on`] for more info.
    pub fn set_on(&mut self, key: u7) {
        let key = key.as_int() as usize;
        self.note_on[key] = 1.0;
    }

    /// Unsets an "on" note key.
    ///
    /// See [`Self::note_on`] for more info.
    pub fn unset_on(&mut self, key: u7) {
        let key = key.as_int() as usize;
        self.note_on[key] = 0.;
    }

    /// Sets an "off" note key.
    ///
    /// See [`Self::note_off_after`] for more info.
    pub fn set_off(&mut self, key: u7) {
        let key = key.as_int() as usize;
        self.note_off_after[key] = 1.0;
    }

    /// Unsets an "off" note key.
    ///
    /// See [`Self::note_off_after`] for more info.
    pub fn unset_off(&mut self, key: u7) {
        let key = key.as_int() as usize;
        self.note_off_after[key] = 0.;
    }

    /// Sets or replaces the selected instrument.
    ///
    /// Use `None` to "unset" the instrument, i.e. set to the "no-instrument" value.
    ///
    /// See [`Self::instrument`] for more info.
    pub fn set_instrument(&mut self, instrument: Option<InstrumentIndex>) {
        self.instrument = self.instrument.iter_mut().map(|_v| 0.).collect();
        if let Some(instrument) = instrument {
            assert!(self.instrument.len() > instrument.0 + 1);
            self.instrument[instrument.0 + 1] = 1.;
        } else {
            assert!(self.instrument.len() > 0);
            self.instrument[0] = 1.;
        }
    }

    pub fn get_instrument(&self) -> Option<InstrumentIndex> {
        let idx = self
            .instrument
            .iter()
            .enumerate()
            .find(|(i, v)| **v == 1.)
            .unwrap()
            .0;
        if idx == 0 {
            None
        } else {
            Some(InstrumentIndex(idx - 1))
        }
    }

    /// Fill [`Self::note_on`] and [`Self::note_off_after`] with zeros.
    pub fn clear_notes(mut self) -> Self {
        self.note_on.fill(0.);
        self.note_off_after.fill(0.);
        self
    }

    /// Whether no key is set (neither "on" nor "off") and the "no-instrument" is set.
    pub fn is_empty(&self) -> bool {
        // no key set to "on"
        self.note_on.iter().all(|key| (*key).is_zero())
            // no key set to "off
            && self.note_off_after.iter().all(|key| (*key).is_zero())
            // "no-instrument" is set
            && *self.instrument.first().unwrap() == 1.
            // no other instrument is set
            && self.instrument.iter().skip(1).all(|instrument| (*instrument).is_zero())
    }

    /// Asserts the instance matches the config.
    pub fn check_config(&self, config: &OuterConfig) {
        assert_eq!(self.note_on.len(), config.note_on_bins);
        assert_eq!(self.note_off_after.len(), config.note_off_bins);
        assert_eq!(self.instrument.len(), config.instrument_bins);
    }

    /// Returns a [ [`OuterConfig::io_dim`] ] representation of this single tick note.
    pub fn to_tensor<B: Backend>(
        &self,
        device: &<B as Backend>::Device,
        config: &OuterConfig,
    ) -> Tensor<B, 1> {
        self.check_config(config);
        let mut tensor = vec![0.; config.io_dim()];
        let mut skip = 0;
        tensor[skip..skip + config.note_on_bins].copy_from_slice(&self.note_on);
        skip += config.note_on_bins;
        tensor[skip..skip + config.note_off_bins].copy_from_slice(&self.note_off_after);
        skip += config.note_off_bins;
        tensor[skip..skip + config.instrument_bins].copy_from_slice(&self.instrument);
        skip += config.instrument_bins;
        assert_eq!(skip, config.io_dim());
        Tensor::from_floats(tensor.as_slice(), device)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NoteSequence {
    /// A sequence of [`SingleTickNotes`] made of quantized ticks.
    ///
    /// A fully silent `Notes` is represented by `None`.
    pub notes: Vec<SingleTickNotes>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NoteEvent {
    pub channel: u4,
    pub key: u7,
    /// The default should be 1.
    pub duration: u28,
    pub tick_after_delta: u28,

    /// The instrument this is being played on.
    pub instrument: Option<InstrumentIndex>,
}

/// Configuration examples:
///
/// - All examples assume timing==960TPQN.
/// - For tempo==120bpm -> 500msPQN:
///   - quantization==256 -> 133.33 ms/tick, 450 ticks/min.
///   - quantization==192 -> 100.00 ms/tick, 600 ticks/min (default).
///   - quantization==64 -> 33.33 ms/tick, 1800 ticks/min.
///   - quantization==32 -> 16.17 ms/tick, 3711 ticks/min.
///   - quantization==19 -> 9.90 ms/tick, 6061 ticks/min.
///   - quantization==2 -> 1.04 ms/tick, 57692 ticks/min.
///   - quantization==1 -> 0.52 ms/tick, 115385 ticks/min.
/// - For tempo==180bpm -> 333msPQN:
///   - quantization==256 -> 177.6 ms/tick, 338 ticks/min.
///   - quantization==288 -> 99.9 ms/tick 601 ticks/min.
///   - quantization==256 -> 88.8 ms/tick 676 ticks/min.
///   - quantization==64 -> 22.2 ms/tick 2703 ticks/min.
///   - quantization==32 -> 11.1 ms/tick 5405 ticks/min.
///   - quantization==29 -> 10.06 ms/tick 5964 ticks/min.
///   - quantization==3 -> 1.04 ms/tick 57692 ticks/min.
///   - quantization==1 -> 0.35 ms/tick 171429 ticks/min.
///
/// See also [`Self::ticks_per_minute`] and [`Self::duration_per_tick`].
#[derive(Config, Debug, PartialEq)]
pub struct NoteSequenceConfig {
    /// Tick quantization.
    ///
    /// Converted to a `u28` value.
    #[config(default = 192)]
    pub quantization: usize,

    /// Measured in Ticks Per Quarter Note.
    ///
    /// Converted to a `u15` value.
    #[config(default = "Some(960)")]
    pub normalized_metrical_timing: Option<usize>,

    /// Measured in Quarter Notes per minute.
    ///
    /// The tempo_bpm is 60_000_000 / tempo.
    #[config(default = "Some(120.)")]
    pub normalized_tempo_bpm: Option<f64>,
}

impl NoteSequenceConfig {
    /// See also [`Self::duration_per_tick`].
    pub fn ticks_per_minute(&self) -> f64 {
        // ticks per quarter note
        let metrical_timing = self
            .normalized_metrical_timing
            .expect("missing the metrical timing");
        // quarter notes per minute
        let tempo_bpm = self.normalized_tempo_bpm.expect("missing the tempo (bpm)");

        metrical_timing as f64 * tempo_bpm as f64 / self.quantization as f64
    }

    /// See also [`Self::ticks_per_minute`].
    pub fn duration_per_tick(&self) -> core::time::Duration {
        let tpm = self.ticks_per_minute();
        core::time::Duration::from_micros((60_000_000. / tpm).round() as u64)
    }
}

/// Returns an outer list for each channel. Each outer list has an inner list of [`NoteSequence`], where each has a list of [`SingleTickNotes`].
///
/// - `quantization`: How many ticks each sequence step has. `1` means no quantization.
/// - `sequence`: How many quantized steps to consider for each `NoteList`.
///
/// E.g.:
/// - A full 2/2 measure (4 quarter notes) in 960 TPQN at no quantization requires 960*4 = 3840 ticks (sequence).
/// - A half 2/2 measure (2 quarter notes) in 960 TPQN at quantization=4 requires 960*2/4 = 480 quantized ticks (sequence).
/// - A quarter 2/2 measure (1 quarter note) in 960 TPQN at quantization=8 requires 960*1/8 = 120 quantized ticks (sequence).
///
/// The tracks are merged and then each channel is considered separately.
pub fn notes_sequence<'a>(
    smf: &Smf<'a>,
    sequence_config: &NoteSequenceConfig,
    io_config: &OuterConfig,
) -> [Vec<SingleTickNotes>; 16] {
    let quantization = u28::new(sequence_config.quantization as u32).as_int();
    let normalized_metrical_timing = sequence_config
        .normalized_metrical_timing
        .map(|t| u15::new(t as u16));
    let normalized_tempo_bpm = sequence_config.normalized_tempo_bpm;

    let (track0_tempos, mut merged_events) = merge_events(smf);
    let mut last_tempo_index = 0;
    let mut current_tempo = track0_tempos.get(last_tempo_index).unwrap().1;

    let last_tick = |events: &[TickedEvent]| {
        events
            .iter()
            .filter_map(|e| match e.inner.kind {
                midly::TrackEventKind::Midi { channel, message } => match message {
                    midly::MidiMessage::NoteOn { key, vel } => Some(e.tick_after_delta),
                    midly::MidiMessage::NoteOff { key, vel } => Some(e.tick_after_delta),
                    _ => None,
                },
                _ => None,
            })
            .max()
            .unwrap()
            .as_int()
    };

    let last_raw_tick = last_tick(&merged_events);
    log::info!("last raw tick: {last_raw_tick}");

    // either 1.0 or 2.0, assuming normalized_metrical_timing==960
    let metrical_timing_factor = {
        let current_metrical_timing: u15 = match smf.header.timing {
            midly::Timing::Metrical(metrical) => metrical,
            midly::Timing::Timecode(_fps, _) => unimplemented!(),
        };
        normalized_metrical_timing
            .map(|t| t.as_int() as f64 / current_metrical_timing.as_int() as f64)
            .unwrap_or(1.0)
    };

    log::info!("metrical_timing_factor: {metrical_timing_factor}");

    // normalize and quantisize events
    // note: the events are just shifted according to the quantization, but they are not scaled by it.
    let () = reset_current_tempo(&mut last_tempo_index, &mut current_tempo, &track0_tempos);
    let mut last_normalized_tick = 0f64;
    for event in merged_events.iter_mut() {
        let tick_after_delta = event.tick_after_delta;
        let () = update_current_tempo(
            tick_after_delta,
            &mut last_tempo_index,
            &mut current_tempo,
            &track0_tempos,
        );
        let tempo_bpm_factor = normalized_tempo_bpm
            .map(|nt_bpm| {
                let current_bpm = 60_000_000. / current_tempo.as_int() as f64;
                nt_bpm / current_bpm
            })
            .unwrap_or(1.);
        let normalized_delta =
            event.inner.delta.as_int() as f64 * tempo_bpm_factor * metrical_timing_factor;
        let normalized_tick_after_delta = last_normalized_tick + normalized_delta;
        last_normalized_tick = normalized_tick_after_delta;
        event.inner.delta = u28::new(normalized_delta as u32);

        // TODO: also normalize note velocities, etc (if needed)

        let remainder = event.inner.delta.as_int() % quantization;
        if remainder != 0 {
            let diff = quantization - remainder;
            if diff <= quantization / 2 {
                // make event happen earlier
                event.inner.delta -= u28::new(remainder);
            } else {
                // make event happen later
                event.inner.delta += u28::new(diff);
            }
            // note: events ordering are not changed
        }
    }

    let last_non_quant_tick = last_tick(&merged_events);
    log::info!("last non-quant tick: {last_non_quant_tick}");

    // filter for notes only, and get their duration
    let mut active_notes: HashMap<(u4, u7), usize> = HashMap::new();
    let mut note_messages: Vec<NoteEvent> = vec![];
    let mut active_instruments: [Option<InstrumentIndex>; 16] = [None; 16]; // starts each as "no instrument"
    for event in merged_events.iter() {
        match event.inner.kind {
            midly::TrackEventKind::Midi { channel, message } => match message {
                midly::MidiMessage::NoteOff { key, vel: _vel } => {
                    if let Some(note_on) = active_notes.remove(&(channel, key)) {
                        note_messages[note_on].duration =
                            event.tick_after_delta - note_messages[note_on].tick_after_delta;
                    }
                }
                midly::MidiMessage::NoteOn { key, vel } => {
                    if channel != 9 && vel == 0 {
                        // treat non-drum vel==0 as a note-off
                        if let Some(note_on) = active_notes.remove(&(channel, key)) {
                            note_messages[note_on].duration =
                                event.tick_after_delta - note_messages[note_on].tick_after_delta;
                        }
                    } else {
                        let previous_note_event_index: Option<usize> =
                            active_notes.insert((channel, key), note_messages.len());
                        if let Some(previous_note_event_index) = previous_note_event_index {
                            // only drums can have open-ended note-on
                            if channel != 9 {
                                // the previous non-drum note should be closed before the start of the
                                // new note
                                let prev_note =
                                    note_messages.get_mut(previous_note_event_index).unwrap();
                                prev_note.duration =
                                    event.tick_after_delta - prev_note.tick_after_delta;
                            }
                        }
                        let channel_idx = channel.as_int() as usize;
                        if active_instruments[channel_idx].is_none() {
                            // note on a previously unset instrument
                            // sets to the first non-drum instrument
                            active_instruments[channel_idx] =
                                Some(InstrumentIndex::from_non_drum_program(u7::new(0)));
                        }

                        note_messages.push(NoteEvent {
                            channel,
                            key,
                            duration: u28::new(1),
                            tick_after_delta: event.tick_after_delta,
                            instrument: active_instruments[channel_idx],
                        });
                    }
                }
                midly::MidiMessage::ProgramChange { program } => {
                    let channel_idx = channel.as_int() as usize;
                    let instrument = if channel != 9 {
                        // non-drum channel
                        InstrumentIndex::from_non_drum_program(program)
                    } else {
                        // drum channel
                        InstrumentIndex::from_drum_program(program)
                    };
                    // skip 1 because index zero is reserved to "no-instrument".
                    active_instruments[channel_idx] = Some(instrument);
                }
                _ => {}
            },
            _ => {}
        }
    }
    for ((ch, _k), _e) in active_notes {
        // only drums can have non-ending note-on
        assert_eq!(ch, u4::new(9));
    }

    let last_quantized_tick = note_messages
        .iter()
        .map(|note| note.tick_after_delta + note.duration)
        .max()
        .unwrap()
        .as_int()
        / quantization
        + 2;

    log::info!("last quantized tick: {last_quantized_tick}");

    let mut notes: [Vec<SingleTickNotes>; 16] = std::array::from_fn(|_i| {
        vec![SingleTickNotes::new(io_config); last_quantized_tick as usize]
    });
    let mut first_instrument_ticks: [Option<(InstrumentIndex, usize)>; 16] = [None; 16];
    for note in note_messages {
        let duration = if note.channel == 9 {
            // always consider drum notes to have a duration of at least 1
            note.duration.as_int().max(1) as usize
        } else {
            if note.duration == 0 {
                // ignore melodic notes with zero duration
                continue;
            } else {
                note.duration.as_int() as usize
            }
        };
        let quantized_duration = (duration / quantization as usize).max(1);
        let quantized_tick = (note.tick_after_delta.as_int() / quantization) as usize;
        let notes = &mut notes[note.channel.as_int() as usize];
        let notes_on = &mut notes[quantized_tick..=quantized_tick + quantized_duration - 1];
        for note_on in notes_on.iter_mut() {
            note_on.set_on(note.key);
        }
        notes[quantized_tick + quantized_duration].set_off(note.key);

        // instrument
        assert_ne!(
            note.instrument, None,
            "A note event should have a no-instrument in here"
        );
        let channel_idx = note.channel.as_int() as usize;
        if first_instrument_ticks[channel_idx].is_none() {
            // sets the first instrument information, if not yet set
            first_instrument_ticks[channel_idx] = Some((note.instrument.unwrap(), quantized_tick));
            // all ticks for this channel preemptively get an instrument set
            for previous_note in notes[0..quantized_tick].iter_mut() {
                // TODO: consider sometimes randomly delaying the early initialization of the instruments
                // so the model better learns to change instruments on-the-fly;
                // uniform delay between 0 and quantized_tick should work.
                previous_note.set_instrument(note.instrument);
            }
            for later_note in notes[quantized_tick..].iter_mut() {
                later_note.set_instrument(note.instrument);
            }
        }
        let set_instrument = notes[quantized_tick].get_instrument();
        if set_instrument != note.instrument {
            // marks all notes in this channel, to the end of the song, to this instrument
            // note: in case the instrument changes later, the remaining then is also replaced
            for later_note in notes[quantized_tick..].iter_mut() {
                later_note.set_instrument(note.instrument);
            }
        }
    }

    notes
}

pub struct TickedEvent<'a> {
    pub inner: midly::TrackEvent<'a>,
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
