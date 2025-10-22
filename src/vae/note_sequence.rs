use burn::config::Config;
use burn::prelude::*;
use midly::Smf;
use midly::num::*;
use rand_distr::num_traits::Zero;
use std::collections::HashMap;

use crate::ticker_data::smf::merge_events;
use crate::ticker_data::smf::reset_current_tempo;
use crate::ticker_data::smf::update_current_tempo;
use crate::vae::model::VAE_IO;

#[derive(Clone, Debug, PartialEq)]
pub struct Notes {
    /// Either 0. or 1.
    pub note_on: [f32; 128],
    /// Either 0. or 1.
    ///
    /// A `note_off_after` at time=T closes a previously open note-on from time=T-1 and before.
    /// If both `note_on` and `note_off_after` happens at the same time=T,
    /// then the `note_off_after` closes a previously openned `note_on` (from time=T-1 and earlier),
    /// and the current `note_on` opens a new note.
    pub note_off_after: [f32; 128],
    // pub keys: [f32; 127],
    // pub durations: [f32; 127],
}

impl Default for Notes {
    fn default() -> Self {
        Self {
            note_on: [0.; 128],
            note_off_after: [0.; 128],
        }
    }
}

impl Notes {
    pub fn on(&mut self, key: u7) {
        let key = key.as_int() as usize;
        self.note_on[key] = 1.0;
    }
    pub fn off(&mut self, key: u7) {
        let key = key.as_int() as usize;
        self.note_off_after[key] = 1.0;
    }
    pub fn is_empty(&self) -> bool {
        self.note_on.iter().all(|key| (*key).is_zero())
            && self.note_off_after.iter().all(|key| (*key).is_zero())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NoteSequence {
    /// A sequence of [`Notes`] made of quantized ticks.
    ///
    /// A fully silent `Notes` is represented by `None`.
    pub notes: Vec<Option<Notes>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NoteEvent {
    pub channel: u4,
    pub key: u7,
    /// The default should be 1.
    pub duration: u28,
    pub tick_after_delta: u28,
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
#[derive(Config, Debug, PartialEq)]
pub struct NoteSequenceConfig {
    /// Tick quantization.
    ///
    /// Converted to a `u28` value.
    #[config(default = 192)]
    quantization: usize,
    /// Measured in Ticks Per Quarter Note.
    ///
    /// Converted to a `u15` value.
    #[config(default = "Some(960)")]
    normalized_metrical_timing: Option<usize>,
    /// Measured in Quarter Notes per minute.
    ///
    /// The tempo_bpm is 60_000_000 / tempo.
    #[config(default = "Some(120.)")]
    normalized_tempo_bpm: Option<f64>,
}

/// Returns an outer list for each channel. Each outer list has an inner list of [`NoteSequence`], where each has a list of [`Notes`].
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
pub fn notes_sequence<'a>(smf: &Smf<'a>, config: &NoteSequenceConfig) -> [Vec<Notes>; 16] {
    let quantization = u28::new(config.quantization as u32).as_int();
    let normalized_metrical_timing = config
        .normalized_metrical_timing
        .map(|t| u15::new(t as u16));
    let normalized_tempo_bpm = config.normalized_tempo_bpm;

    let (track0_tempos, mut merged_events) = merge_events(smf);
    let mut last_tempo_index = 0;
    let mut current_tempo = track0_tempos.get(last_tempo_index).unwrap().1;

    let last_raw_tick = merged_events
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
        .as_int();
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

    let last_non_quant_tick = merged_events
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
        .as_int();
    log::info!("last non-quant tick: {last_non_quant_tick}");

    // filter for notes only, and get their duration
    let mut active_notes: HashMap<(u4, u7), usize> = HashMap::new();
    let mut note_messages: Vec<NoteEvent> = vec![];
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

                        note_messages.push(NoteEvent {
                            channel: channel,
                            key,
                            duration: u28::new(1),
                            tick_after_delta: event.tick_after_delta,
                        });
                    }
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

    let mut notes: [Vec<Notes>; 16] =
        std::array::from_fn(|_i| vec![Notes::default(); last_quantized_tick as usize]);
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
            note_on.on(note.key);
        }
        notes[quantized_tick + quantized_duration].off(note.key);
    }

    notes
}

impl Notes {
    pub fn to_tensor<B: Backend>(&self, device: &<B as Backend>::Device) -> Tensor<B, 1> {
        // 128 note-on, 128 note-off
        let mut tensor = vec![0.; VAE_IO];
        tensor[0..128].copy_from_slice(&self.note_on);
        tensor[128..128 + 128].copy_from_slice(&self.note_off_after);
        Tensor::from_floats(tensor.as_slice(), device)
    }
}
