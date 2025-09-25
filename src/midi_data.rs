use burn::prelude::*;
use log::{debug, info};
use midly::Smf;
use midly::num::*;
use soundfont::{
    SoundFont2,
    raw::{
        ControllerPalette, GeneralPalette, GeneratorType, ModulatorSource, ModulatorTransform,
        SourceDirection, SourcePolarity, SourceType,
    },
};
use std::collections::HashSet;

/// A Midi Data input.
///
/// Doesn't necessarily refer to a single MIDI 1.0 event.
/// Assumes a single track is used (MIDI Type 0).
#[derive(Default, Clone, Debug, PartialOrd, PartialEq)]
pub struct MidiTickerData {
    // /// Whether the information not only has a channel information,
    // /// but it is *only* specific to channels (not to notes).
    // pub is_channel_specific: bool,
    /// Whether this is an EndOfTrack meta message.
    ///
    /// Only has timing information.
    /// Only the last EndOfTrack is considered.
    pub is_end_of_track: bool,

    // /// Whether this is a NoteOff MIDI message.
    // pub is_note_off: bool,
    /// Whether this is a NoteOn MIDI message.
    pub is_note: bool,

    // /// Whether this is a PitchBend MIDI message.
    // pub is_pitch_bend: bool,
    // /// Whether this is a ChannelAftertouch MIDI message.
    // pub is_channel_aftertouch: bool,
    pub is_control_change: bool,

    /// In Ticks Per Quarter Note (TPQN).
    ///
    /// u15 (0~960/32_767) -> -1.0~+1.0.
    pub metrical_timing: Bipolar,
    /// In Microseconds Per Quarter Note.
    ///
    /// u24 (0~1_200_000/16_777_215) -> -1.0~+1.0.
    pub tempo: Bipolar,
    /// In Ticks. u28 (0~84_480/268_435_455) -> -1.0~+1.0.
    pub delta: Bipolar,

    /// The Channel index this data refers to.
    /// Defaults to 0.
    ///
    /// Onehot 0~15.
    pub channel: u4,
    // /// Whether this data should refer to a channel.
    // ///
    // /// Decides whether to mask out some losses.
    // pub has_channel: bool,

    //
    /// Onehot 0~16 (16_i0 one is for the channel 9_i0 drums).
    ///
    /// Bank 0 Program (instrument index) / 8.
    pub instrument_group: usize,
    /// Onehot 0~7. The index within the group.
    ///
    /// For group 16_i0 (Bank 128, drums), missing instruments fallback to 0.
    pub instrument_sub_index: usize,

    /// u7 (0~127) -> -1.0~+1.0.
    pub note: Bipolar,
    /// In Ticks. u28 (0~61_279/268_435_455) -> -1.0~+1.0.
    pub duration: Bipolar,
    /// u7 (0-127) -> -1.0~+1.0.
    pub on_velocity: Bipolar,
    pub off_velocity: Bipolar,

    /// Considered similar to a CC message.
    ///
    /// u7 (0-127) -> -1.0~+1.0.
    pub channel_aftertouch: Bipolar,
    pub has_channel_aftertouch: bool,

    /// Considered similar to a CC message.
    ///
    /// u14 (0-16_383) -> -1.0~+1.0.
    pub pitch_bend: Bipolar,
    pub has_pitch_bend: bool,

    // TODO: consider dealing with insturments that has a different meaning to CC1.
    ///  Vibrato (Modulation Wheel).
    ///
    /// u7 (0-127) -> -1.0~+1.0.
    pub cc1: Bipolar,
    pub has_vibrato: bool,

    /// Channel volume.
    ///
    /// u7 (0-127) -> -1.0~+1.0.
    pub cc7: Bipolar,
    pub has_channel_volume: bool,

    /// Pan.
    ///
    /// u7 (0-127) -> -1.0~+1.0.
    pub cc10: Bipolar,
    pub has_pan: bool,

    // TODO: deal with instruments that have a different sf2 intensity
    /// Reverb (Effects 1 Depth).
    ///
    /// u7 (0-127) -> -1.0~+1.0.
    pub cc91: Bipolar,
    pub has_reverb: bool,

    // TODO: deal with instruments that have a different sf2 intensity
    /// Chorus (Effects 3 Depth).
    ///
    /// u7 (0-127) -> -1.0~+1.0.
    pub cc93: Bipolar,
    pub has_chorus: bool,
}

/// Valued in between -1.0 ~ +1.0.
#[derive(Clone, Default, Debug, PartialOrd, PartialEq)]
pub struct Bipolar(f32);
impl Bipolar {
    fn from_max(value: usize, max: usize) -> Self {
        let max = max as f32;
        Bipolar(((value * 2) as f32 - max) / max)
    }
    pub fn from_metrical_timing(value: u15) -> Self {
        Bipolar::from_max(value.as_int() as usize, 960)
    }
    pub fn from_tempo(value: u24) -> Self {
        Bipolar::from_max(value.as_int() as usize, 1_200_000)
    }
    pub fn from_delta(value: u28) -> Self {
        Bipolar::from_max(value.as_int() as usize, 84_480)
    }
    pub fn from_duration(value: u28) -> Self {
        Bipolar::from_max(value.as_int() as usize, 61_279)
    }
}
impl From<u7> for Bipolar {
    fn from(value: u7) -> Self {
        let max = u7::max_value().as_int() as f32;
        Bipolar((((value.as_int() as u32) * 2) as f32 - max) / max)
    }
}
impl From<u14> for Bipolar {
    fn from(value: u14) -> Self {
        let max = u14::max_value().as_int() as f32;
        Bipolar((((value.as_int() as u32) * 2) as f32 - max) / max)
    }
}
impl From<u15> for Bipolar {
    fn from(value: u15) -> Self {
        let max = u15::max_value().as_int() as f32;
        Bipolar((((value.as_int() as u32) * 2) as f32 - max) / max)
    }
}
impl From<u24> for Bipolar {
    fn from(value: u24) -> Self {
        let max = u24::max_value().as_int() as f32;
        Bipolar((((value.as_int() as u32) * 2) as f32 - max) / max)
    }
}
impl From<u28> for Bipolar {
    fn from(value: u28) -> Self {
        let max = u28::max_value().as_int() as f32;
        Bipolar((((value.as_int() as u32) * 2) as f32 - max) / max)
    }
}

pub const INPUT_PROJECTION: usize = 3 + 3 + 16 + 17 + 8 + 4 + 7 + 7;
impl MidiTickerData {
    pub fn from_end_of_track(metrical_timing: u15, tempo: u24, delta: u28) -> Self {
        MidiTickerData {
            is_end_of_track: true,
            metrical_timing: Bipolar::from_metrical_timing(metrical_timing),
            tempo: Bipolar::from_tempo(tempo),
            delta: Bipolar::from_delta(delta),
            ..Default::default()
        }
    }
    pub fn from_note_on(
        metrical_timing: u15,
        tempo: u24,
        delta: u28,
        channel: u4,
        instrument_group: usize,
        instrument_sub_index: usize,
        note: u7,
        velocity: u7,
    ) -> Self {
        MidiTickerData {
            is_note: true,
            metrical_timing: Bipolar::from_metrical_timing(metrical_timing),
            tempo: Bipolar::from_tempo(tempo),
            delta: Bipolar::from_delta(delta),
            channel,
            instrument_group,
            instrument_sub_index,
            note: note.into(),
            duration: Bipolar(-1.),
            on_velocity: velocity.into(),
            off_velocity: Bipolar(-1.),
            ..Default::default()
        }
    }
    pub fn from_channel_aftertouch(
        metrical_timing: u15,
        tempo: u24,
        delta: u28,
        channel: u4,
        channel_aftertouch: u7,
    ) -> Self {
        MidiTickerData {
            is_control_change: true,
            metrical_timing: Bipolar::from_metrical_timing(metrical_timing),
            tempo: Bipolar::from_tempo(tempo),
            delta: Bipolar::from_delta(delta),
            channel,
            channel_aftertouch: channel_aftertouch.into(),
            has_channel_aftertouch: true,
            ..Default::default()
        }
    }
    pub fn from_channel_pitch_bend(
        metrical_timing: u15,
        tempo: u24,
        delta: u28,
        channel: u4,
        pitch_bend: u14,
    ) -> Self {
        MidiTickerData {
            is_control_change: true,
            metrical_timing: Bipolar::from_metrical_timing(metrical_timing),
            tempo: Bipolar::from_tempo(tempo),
            delta: Bipolar::from_delta(delta),
            channel,
            pitch_bend: pitch_bend.into(),
            has_pitch_bend: true,
            ..Default::default()
        }
    }
    pub fn from_cc1_vibrato(
        metrical_timing: u15,
        tempo: u24,
        delta: u28,
        channel: u4,
        vibrato: u7,
    ) -> Self {
        MidiTickerData {
            is_control_change: true,
            metrical_timing: Bipolar::from_metrical_timing(metrical_timing),
            tempo: Bipolar::from_tempo(tempo),
            delta: Bipolar::from_delta(delta),
            channel,
            cc1: vibrato.into(),
            has_vibrato: true,
            ..Default::default()
        }
    }
    pub fn from_cc7_channel_volume(
        metrical_timing: u15,
        tempo: u24,
        delta: u28,
        channel: u4,
        channel_volume: u7,
    ) -> Self {
        MidiTickerData {
            is_control_change: true,
            metrical_timing: Bipolar::from_metrical_timing(metrical_timing),
            tempo: Bipolar::from_tempo(tempo),
            delta: Bipolar::from_delta(delta),
            channel,
            cc7: channel_volume.into(),
            has_channel_volume: true,
            ..Default::default()
        }
    }
    pub fn from_cc10_pan(
        metrical_timing: u15,
        tempo: u24,
        delta: u28,
        channel: u4,
        pan: u7,
    ) -> Self {
        MidiTickerData {
            is_control_change: true,
            metrical_timing: Bipolar::from_metrical_timing(metrical_timing),
            tempo: Bipolar::from_tempo(tempo),
            delta: Bipolar::from_delta(delta),
            channel,
            cc10: pan.into(),
            has_pan: true,
            ..Default::default()
        }
    }
    pub fn from_cc91_reverb(
        metrical_timing: u15,
        tempo: u24,
        delta: u28,
        channel: u4,
        reverb: u7,
    ) -> Self {
        MidiTickerData {
            is_control_change: true,
            metrical_timing: Bipolar::from_metrical_timing(metrical_timing),
            tempo: Bipolar::from_tempo(tempo),
            delta: Bipolar::from_delta(delta),
            channel,
            cc91: reverb.into(),
            has_reverb: true,
            ..Default::default()
        }
    }
    pub fn from_cc93_chorus(
        metrical_timing: u15,
        tempo: u24,
        delta: u28,
        channel: u4,
        chorus: u7,
    ) -> Self {
        MidiTickerData {
            is_control_change: true,
            metrical_timing: Bipolar::from_metrical_timing(metrical_timing),
            tempo: Bipolar::from_tempo(tempo),
            delta: Bipolar::from_delta(delta),
            channel,
            cc93: chorus.into(),
            has_chorus: true,
            ..Default::default()
        }
    }

    /// Returns the input tensor and it's loss mask.
    ///
    /// # Shapes
    ///   - Input [INPUT_PROJECTION]
    ///   - Loss Mask [INPUT_PROJECTION]
    pub fn to_tensor<B: Backend>(
        &self,
        device: &<B as Backend>::Device,
    ) -> (Tensor<B, 1>, Tensor<B, 1>) {
        assert_eq!(INPUT_PROJECTION, 65);

        // TODO: the following comment is outdated
        //
        // output projection: 4+6+6+36+16+17+8+48+9+7+9*7 values = 220 values
        //
        // 4 overall class bins: is_end_of_track | is_note_off | is_note_on | is_control_change
        // 6 metrical timing (2 Gaussian Mixture)
        // 6 tempo (2 Gaussian Mixture)
        // 36 delta (12 Gaussian Mixture)
        // 16 channel bins: 0~8 & drums & 10~15
        // 17 instrument group bins:
        //   | Piano | Chromatic Percussion | Organ | Guitar
        //   | Bass | Strings | Ensemble | Brass
        //   | Reed | Pipe | Synth Lead | Synth Pad
        //   | Synth Effects | Ethnic | Percursive | Sound Effects
        //   | Drum Kits
        // 8 instrument sub index bins: 0~7
        // 48 note key (16 Gaussian Mixture)
        // 9 note velocity (3 Gaussian Mixture)
        // 7 channel effects bins: channel_aftertouch | pitch_bend | cc1 | cc7 | cc10 | cc91 | cc93
        // 9 channel effect channel_aftertouch (3 Gaussian Mixture)
        // 9 channel effect pitch_bend (3 Gaussian Mixture)
        // 9 channel effect cc1 (3 Gaussian Mixture)
        // 9 channel effect cc7 (3 Gaussian Mixture)
        // 9 channel effect cc10 (3 Gaussian Mixture)
        // 9 channel effect cc91 (3 Gaussian Mixture)
        // 9 channel effect cc93 (3 Gaussian Mixture)

        let sum_to_one = |v: &[f32]| -> bool { v.iter().sum::<f32>() == 1. };
        let sum_to_zero_or_one =
            |v: &[f32]| -> bool { v.iter().sum::<f32>() == 0. || v.iter().sum::<f32>() == 1. };

        let classes: Vec<f32> = vec![self.is_end_of_track, self.is_note, self.is_control_change]
            .into_iter()
            .map(|b| if b { 1.0f32 } else { 0. })
            .collect();
        assert!(sum_to_one(&classes));
        assert_eq!(classes.len(), 3);

        let timings = vec![self.metrical_timing.0, self.tempo.0, self.delta.0];
        assert_eq!(timings.len(), 3);

        let mut channel = vec![0.; 16];
        channel[self.channel.as_int() as usize] = 1.0;
        assert!(sum_to_one(&channel));
        assert_eq!(channel.len(), 16);

        let mut instrument_group = vec![0.; 17];
        instrument_group[self.instrument_group] = 1.0;
        assert!(sum_to_one(&instrument_group));
        assert_eq!(instrument_group.len(), 17);

        let mut instrument_sub_index = vec![0.; 8];
        instrument_sub_index[self.instrument_sub_index] = 1.0;
        assert!(sum_to_one(&instrument_sub_index));
        assert_eq!(instrument_sub_index.len(), 8);

        let key = vec![
            self.note.0,
            self.duration.0,
            self.on_velocity.0,
            self.off_velocity.0,
        ];
        assert_eq!(key.len(), 4);

        let effect_bins: Vec<f32> = vec![
            self.has_channel_aftertouch,
            self.has_pitch_bend,
            self.has_vibrato,
            self.has_channel_volume,
            self.has_pan,
            self.has_reverb,
            self.has_chorus,
        ]
        .into_iter()
        .map(|b| if b { 1.0f32 } else { 0. })
        .collect();
        assert!(sum_to_zero_or_one(&effect_bins));
        assert_eq!(effect_bins.len(), 7);

        let effects = vec![
            self.channel_aftertouch.0,
            self.pitch_bend.0,
            self.cc1.0,
            self.cc7.0,
            self.cc10.0,
            self.cc91.0,
            self.cc93.0,
        ];
        assert_eq!(effects.len(), 7);

        let tensor = vec![
            classes,              // 3
            timings,              // 3
            channel,              // 16
            instrument_group,     // 17
            instrument_sub_index, // 8
            key,                  // 4
            effect_bins.clone(),  // 7
            effects,              // 7
        ]
        .concat();
        assert_eq!(tensor.len(), INPUT_PROJECTION);

        let tensor: Tensor<B, 1> = Tensor::from_floats(tensor.as_slice(), device);

        let mut loss_mask = vec![0.; INPUT_PROJECTION];
        loss_mask[0..3].fill(1.); // classes
        loss_mask[3..3 + 3].fill(1.); // timings
        if !self.is_end_of_track {
            loss_mask[6..6 + 16].fill(1.); // channel
        }
        if self.is_note {
            loss_mask[22..22 + 17].fill(1.); // instrument_group
            loss_mask[39..39 + 8].fill(1.); // instrument_sub_index
            loss_mask[47..47 + 4].fill(1.); // key
        }
        if self.is_control_change {
            loss_mask[51..51 + 7].fill(1.); // effect_bins
            loss_mask[58..58 + 7].copy_from_slice(&effect_bins); // effetcs
        }
        assert_eq!(loss_mask.len(), INPUT_PROJECTION);
        let loss_mask: Tensor<B, 1> = Tensor::from_floats(loss_mask.as_slice(), device);

        (tensor, loss_mask)
    }
}
