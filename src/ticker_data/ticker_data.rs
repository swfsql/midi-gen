use burn::prelude::*;
use rand::Rng;

// use crate::{
//     statistics::InstrumentIndex,
//     ticker_data::stats::ZScore,
// };

// /// A Midi Data input.
// ///
// /// Doesn't necessarily refer to a single MIDI 1.0 event.
// /// Assumes a single track is used (MIDI Type 0).
// #[derive(Default, Clone, Debug, PartialOrd, PartialEq)]
// pub struct MidiTickerDataToDelete {
//     // /// Whether the information not only has a channel information,
//     // /// but it is *only* specific to channels (not to notes).
//     // pub is_channel_specific: bool,
//     /// Whether this is an EndOfTrack meta message.
//     ///
//     /// Only has timing information.
//     /// Only the last EndOfTrack is considered.
//     pub is_end_of_track: bool,
//
//     // /// Whether this is a NoteOff MIDI message.
//     // pub is_note_off: bool,
//     /// Whether this is a NoteOn MIDI message.
//     pub is_note: bool,
//
//     // /// Whether this is a PitchBend MIDI message.
//     // pub is_pitch_bend: bool,
//     // /// Whether this is a ChannelAftertouch MIDI message.
//     // pub is_channel_aftertouch: bool,
//     /// Whether this is a channel effect or a channel control change.
//     ///
//     /// Applies for: channel_aftertouch | pitch_bend | cc1 | cc7 | cc10 | cc91 | cc93.
//     pub is_control_change: bool,
//
//     /// In Ticks Per Quarter Note (TPQN).
//     ///
//     /// Either 480 or 960.
//     ///
//     /// u15 (0~960/32_767) -> -1.0~+1.0.
//     pub metrical_timing: Bipolar,
//     /// In Microseconds Per Quarter Note.
//     ///
//     /// usually in between 333333 and 882353.
//     ///
//     /// u24 (0~1_200_000/16_777_215) -> -1.0~+1.0.
//     pub tempo: Bipolar,
//     /// In Ticks. u28 (0~84_480/268_435_455) -> -1.0~+1.0.
//     pub delta: Bipolar,
//     /// Absolute tick (after applying delta).
//     pub tick_after_delta: u28,
//
//     /// The Channel index this data refers to.
//     /// Defaults to 0.
//     ///
//     /// Onehot 0~15.
//     pub channel: u4,
//     // /// Whether this data should refer to a channel.
//     // ///
//     // /// Decides whether to mask out some losses.
//     // pub has_channel: bool,
//
//     //
//     pub instrument_index: InstrumentIndex,
//
//     // //
//     // /// Onehot 0~16 (16_i0 one is for the channel 9_i0 drums).
//     // ///
//     // /// Bank 0 Program (instrument index) / 8.
//     // ///
//     // /// 17 instrument group bins:
//     // /// | Piano | Chromatic Percussion | Organ | Guitar
//     // /// | Bass | Strings | Ensemble | Brass
//     // /// | Reed | Pipe | Synth Lead | Synth Pad
//     // /// | Synth Effects | Ethnic | Percursive | Sound Effects
//     // /// | Drum Kits
//     // pub instrument_group: u8,
//     // /// Onehot 0~7. The index within the group.
//     // ///
//     // /// For group 16_i0 (Bank 128, drums), missing instruments fallback to 0.
//     // pub instrument_sub_index: u4,
//     /// u7 (0~127) -> -1.0~+1.0.
//     pub note: Bipolar,
//     /// In Ticks. u28 (0~61_279/268_435_455) -> -1.0~+1.0.
//     pub duration: Bipolar,
//     /// u7 (0-127) -> -1.0~+1.0.
//     pub on_velocity: Bipolar,
//     pub off_velocity: Bipolar,
//
//     /// Considered similar to a CC message.
//     ///
//     /// u7 (0-127) -> -1.0~+1.0.
//     pub channel_aftertouch: Bipolar,
//     pub has_channel_aftertouch: bool,
//
//     /// Considered similar to a CC message.
//     ///
//     /// u14 (0-16_383) -> -1.0~+1.0.
//     pub pitch_bend: Bipolar,
//     pub has_pitch_bend: bool,
//
//     // TODO: consider dealing with insturments that has a different meaning to CC1.
//     ///  Vibrato (Modulation Wheel).
//     ///
//     /// u7 (0-127) -> -1.0~+1.0.
//     pub cc1_vibrato: Bipolar,
//     pub has_cc1_vibrato: bool,
//
//     /// Channel volume.
//     ///
//     /// u7 (0-127) -> -1.0~+1.0.
//     pub cc7_channel_volume: Bipolar,
//     pub has_cc7_channel_volume: bool,
//
//     /// Pan.
//     ///
//     /// u7 (0-127) -> -1.0~+1.0.
//     pub cc10_pan: Bipolar,
//     pub has_cc10_pan: bool,
//
//     // TODO: deal with instruments that have a different sf2 intensity
//     /// Reverb (Effects 1 Depth).
//     ///
//     /// u7 (0-127) -> -1.0~+1.0.
//     pub cc91_reverb: Bipolar,
//     pub has_cc91_reverb: bool,
//
//     // TODO: deal with instruments that have a different sf2 intensity
//     /// Chorus (Effects 3 Depth).
//     ///
//     /// u7 (0-127) -> -1.0~+1.0.
//     pub cc93_chorus: Bipolar,
//     pub has_cc93_chorus: bool,
// }

// /// Usually valued in between -1.0 ~ +1.0.
// #[derive(Clone, Default, Debug, PartialOrd, PartialEq)]
// pub struct Bipolar(f32);
// impl Bipolar {
//     /// Create a value already normalized.
//     pub fn raw(value: f32) -> Self {
//         Self(value)
//     }
//     pub fn normalize(value: f32, zscore: &ZScore) -> Self {
//         Self(zscore.normalize(value))
//     }
//     pub fn denormalize(&self, zscore: &ZScore) -> f32 {
//         zscore.denormalize(self.0)
//     }
// }

//
// /// - 3 classes: [`MidiTickerData::is_end_of_track`] | [`MidiTickerData::is_note`] | [`MidiTickerData::is_control_change`]
// /// - 3 timing values: [`MidiTickerData::metrical_timing`] | [`MidiTickerData::tempo`] | [`MidiTickerData::delta`]
// /// - 16 channels: [`MidiTickerData::channel`]
// /// - 121 instrument indexes: [`MidiTickerData::instrument_index`]
// /// - 4 note values: [`MidiTickerData::note`] | [`MidiTickerData::duration`] | [`MidiTickerData::on_velocity`] | [`MidiTickerData::off_velocity`]
// /// - 7 effects choice: [`MidiTickerData::has_channel_aftertouch`] | [`MidiTickerData::has_pitch_bend`] | [`MidiTickerData::has_cc1_vibrato`] | [`MidiTickerData::has_cc7_channel_volume`] | [`MidiTickerData::has_cc10_pan`] | [`MidiTickerData::has_cc91_reverb`] | [`MidiTickerData::has_cc93_chorus`]
// /// - 7 effects values (same order as above)
// // pub const INPUT_PROJECTION: usize = 3 + 3 + 16 + 121 + 4 + 7 + 7;
// impl MidiTickerData {
//     pub fn from_end_of_track(
//         metrical_timing: u15,
//         tempo: u24,
//         delta: u28,
//         tick_after_delta: u28,
//         stats: &StatsConfig,
//     ) -> Self {
//         MidiTickerData {
//             is_end_of_track: true,
//             metrical_timing: Bipolar::normalize(
//                 metrical_timing.as_int() as f32,
//                 &stats.metrical_timing,
//             ),
//             tempo: Bipolar::normalize(tempo.as_int() as f32, &stats.tempo),
//             delta: Bipolar::normalize(delta.as_int() as f32, &stats.delta),
//             tick_after_delta,
//             ..Default::default()
//         }
//     }
//     pub fn from_non_drum_note_on(
//         metrical_timing: u15,
//         tempo: u24,
//         delta: u28,
//         tick_after_delta: u28,
//         channel: u4,
//         instrument_index: InstrumentIndex,
//         note: u7,
//         velocity: u7,
//         stats: &StatsConfig,
//     ) -> Self {
//         assert!(
//             !instrument_index.is_drum(),
//             "{instrument_index:?} should not be a drum"
//         );
//         MidiTickerData {
//             is_note: true,
//             metrical_timing: Bipolar::normalize(
//                 metrical_timing.as_int() as f32,
//                 &stats.metrical_timing,
//             ),
//             tempo: Bipolar::normalize(tempo.as_int() as f32, &stats.tempo),
//             delta: Bipolar::normalize(delta.as_int() as f32, &stats.delta),
//             tick_after_delta,
//             channel,
//             instrument_index,
//             note: Bipolar::normalize(note.as_int() as f32, &stats.note),
//             duration: Bipolar::normalize(1., &stats.duration), // single tick duration by default
//             on_velocity: Bipolar::normalize(velocity.as_int() as f32, &stats.on_velocity),
//             off_velocity: Bipolar::default(),
//             ..Default::default()
//         }
//     }
//     pub fn from_drum_note_on(
//         metrical_timing: u15,
//         tempo: u24,
//         delta: u28,
//         tick_after_delta: u28,
//         channel: u4,
//         instrument_index: InstrumentIndex,
//         note: u7,
//         velocity: u7,
//         stats: &StatsConfig,
//     ) -> Self {
//         assert!(
//             instrument_index.is_drum(),
//             "{instrument_index:?} should be a drum"
//         );
//         MidiTickerData {
//             is_note: true,
//             metrical_timing: Bipolar::normalize(
//                 metrical_timing.as_int() as f32,
//                 &stats.metrical_timing,
//             ),
//             tempo: Bipolar::normalize(tempo.as_int() as f32, &stats.tempo),
//             delta: Bipolar::normalize(delta.as_int() as f32, &stats.delta),
//             tick_after_delta,
//             channel,
//             instrument_index,
//             note: Bipolar::normalize(note.as_int() as f32, &stats.note),
//             duration: Bipolar::normalize(1., &stats.duration), // single tick duration by default
//             on_velocity: Bipolar::normalize(velocity.as_int() as f32, &stats.on_velocity),
//             off_velocity: Bipolar::normalize(0., &stats.off_velocity),
//             ..Default::default()
//         }
//     }
//     pub fn from_channel_aftertouch(
//         metrical_timing: u15,
//         tempo: u24,
//         delta: u28,
//         tick_after_delta: u28,
//         channel: u4,
//         channel_aftertouch: u7,
//         stats: &StatsConfig,
//     ) -> Self {
//         MidiTickerData {
//             is_control_change: true,
//             metrical_timing: Bipolar::normalize(
//                 metrical_timing.as_int() as f32,
//                 &stats.metrical_timing,
//             ),
//             tempo: Bipolar::normalize(tempo.as_int() as f32, &stats.tempo),
//             delta: Bipolar::normalize(delta.as_int() as f32, &stats.delta),
//             tick_after_delta,
//             channel,
//             channel_aftertouch: Bipolar::normalize(
//                 channel_aftertouch.as_int() as f32,
//                 &stats.channel_aftertouch,
//             ),
//             has_channel_aftertouch: true,
//             ..Default::default()
//         }
//     }
//     pub fn from_channel_pitch_bend(
//         metrical_timing: u15,
//         tempo: u24,
//         delta: u28,
//         tick_after_delta: u28,
//         channel: u4,
//         pitch_bend: u14,
//         stats: &StatsConfig,
//     ) -> Self {
//         MidiTickerData {
//             is_control_change: true,
//             metrical_timing: Bipolar::normalize(
//                 metrical_timing.as_int() as f32,
//                 &stats.metrical_timing,
//             ),
//             tempo: Bipolar::normalize(tempo.as_int() as f32, &stats.tempo),
//             delta: Bipolar::normalize(delta.as_int() as f32, &stats.delta),
//             tick_after_delta,
//             channel,
//             pitch_bend: Bipolar::normalize(pitch_bend.as_int() as f32, &stats.pitch_bend),
//             has_pitch_bend: true,
//             ..Default::default()
//         }
//     }
//     pub fn from_cc1_vibrato(
//         metrical_timing: u15,
//         tempo: u24,
//         delta: u28,
//         tick_after_delta: u28,
//         channel: u4,
//         vibrato: u7,
//         stats: &StatsConfig,
//     ) -> Self {
//         MidiTickerData {
//             is_control_change: true,
//             metrical_timing: Bipolar::normalize(
//                 metrical_timing.as_int() as f32,
//                 &stats.metrical_timing,
//             ),
//             tempo: Bipolar::normalize(tempo.as_int() as f32, &stats.tempo),
//             delta: Bipolar::normalize(delta.as_int() as f32, &stats.delta),
//             tick_after_delta,
//             channel,
//             cc1_vibrato: Bipolar::normalize(vibrato.as_int() as f32, &stats.cc1_vibrato),
//             has_cc1_vibrato: true,
//             ..Default::default()
//         }
//     }
//     pub fn from_cc7_channel_volume(
//         metrical_timing: u15,
//         tempo: u24,
//         delta: u28,
//         tick_after_delta: u28,
//         channel: u4,
//         channel_volume: u7,
//         stats: &StatsConfig,
//     ) -> Self {
//         MidiTickerData {
//             is_control_change: true,
//             metrical_timing: Bipolar::normalize(
//                 metrical_timing.as_int() as f32,
//                 &stats.metrical_timing,
//             ),
//             tempo: Bipolar::normalize(tempo.as_int() as f32, &stats.tempo),
//             delta: Bipolar::normalize(delta.as_int() as f32, &stats.delta),
//             tick_after_delta,
//             channel,
//             cc7_channel_volume: Bipolar::normalize(
//                 channel_volume.as_int() as f32,
//                 &stats.cc7_channel_volume,
//             ),
//             has_cc7_channel_volume: true,
//             ..Default::default()
//         }
//     }
//     pub fn from_cc10_pan(
//         metrical_timing: u15,
//         tempo: u24,
//         delta: u28,
//         tick_after_delta: u28,
//         channel: u4,
//         pan: u7,
//         stats: &StatsConfig,
//     ) -> Self {
//         MidiTickerData {
//             is_control_change: true,
//             metrical_timing: Bipolar::normalize(
//                 metrical_timing.as_int() as f32,
//                 &stats.metrical_timing,
//             ),
//             tempo: Bipolar::normalize(tempo.as_int() as f32, &stats.tempo),
//             delta: Bipolar::normalize(delta.as_int() as f32, &stats.delta),
//             tick_after_delta,
//             channel,
//             cc10_pan: Bipolar::normalize(pan.as_int() as f32, &stats.cc10_pan),
//             has_cc10_pan: true,
//             ..Default::default()
//         }
//     }
//     pub fn from_cc91_reverb(
//         metrical_timing: u15,
//         tempo: u24,
//         delta: u28,
//         tick_after_delta: u28,
//         channel: u4,
//         reverb: u7,
//         stats: &StatsConfig,
//     ) -> Self {
//         MidiTickerData {
//             is_control_change: true,
//             metrical_timing: Bipolar::normalize(
//                 metrical_timing.as_int() as f32,
//                 &stats.metrical_timing,
//             ),
//             tempo: Bipolar::normalize(tempo.as_int() as f32, &stats.tempo),
//             delta: Bipolar::normalize(delta.as_int() as f32, &stats.delta),
//             tick_after_delta,
//             channel,
//             cc91_reverb: Bipolar::normalize(reverb.as_int() as f32, &stats.cc91_reverb),
//             has_cc91_reverb: true,
//             ..Default::default()
//         }
//     }
//     pub fn from_cc93_chorus(
//         metrical_timing: u15,
//         tempo: u24,
//         delta: u28,
//         tick_after_delta: u28,
//         channel: u4,
//         chorus: u7,
//         stats: &StatsConfig,
//     ) -> Self {
//         MidiTickerData {
//             is_control_change: true,
//             metrical_timing: Bipolar::normalize(
//                 metrical_timing.as_int() as f32,
//                 &stats.metrical_timing,
//             ),
//             tempo: Bipolar::normalize(tempo.as_int() as f32, &stats.tempo),
//             delta: Bipolar::normalize(delta.as_int() as f32, &stats.delta),
//             tick_after_delta,
//             channel,
//             cc93_chorus: Bipolar::normalize(chorus.as_int() as f32, &stats.cc93_chorus),
//             has_cc93_chorus: true,
//             ..Default::default()
//         }
//     }
//
//     // /// Returns the input tensor and it's loss mask.
//     // ///
//     // /// # Shapes
//     // ///   - Input [INPUT_PROJECTION]
//     // ///   - Loss Mask [INPUT_PROJECTION]
//     // pub fn to_tensor_TODO_delete<B: Backend>(
//     //     &self,
//     //     device: &<B as Backend>::Device,
//     // ) -> (Tensor<B, 1>, Tensor<B, 1>) {
//     //     // assert_eq!(INPUT_PROJECTION, 65);
//     //
//     //     let sum_to_one = |v: &[f32]| -> bool { v.iter().sum::<f32>() == 1. };
//     //     let sum_to_zero_or_one =
//     //         |v: &[f32]| -> bool { v.iter().sum::<f32>() == 0. || v.iter().sum::<f32>() == 1. };
//     //
//     //     let classes: Vec<f32> = vec![self.is_end_of_track, self.is_note, self.is_control_change]
//     //         .into_iter()
//     //         .map(|b| if b { 1.0f32 } else { 0. })
//     //         .collect();
//     //     assert!(sum_to_one(&classes));
//     //     assert_eq!(classes.len(), 3);
//     //
//     //     let timings = vec![self.metrical_timing.0, self.tempo.0, self.delta.0];
//     //     assert_eq!(timings.len(), 3);
//     //
//     //     let mut channel = vec![0.; 16];
//     //     channel[self.channel.as_int() as usize] = 1.0;
//     //     assert!(sum_to_one(&channel));
//     //     assert_eq!(channel.len(), 16);
//     //
//     //     let mut instrument_index = vec![0.; NON_DRUM_PROGRAMS.len() + DRUM_PROGRAMS.len()];
//     //     instrument_index[self.instrument_index.0] = 1.0;
//     //     assert!(sum_to_one(&instrument_index));
//     //     assert_eq!(instrument_index.len(), 114 + 7);
//     //
//     //     let key = vec![
//     //         self.note.0,
//     //         self.duration.0,
//     //         self.on_velocity.0,
//     //         self.off_velocity.0,
//     //     ];
//     //     assert_eq!(key.len(), 4);
//     //
//     //     let effect_bins: Vec<f32> = vec![
//     //         self.has_channel_aftertouch,
//     //         self.has_pitch_bend,
//     //         self.has_cc1_vibrato,
//     //         self.has_cc7_channel_volume,
//     //         self.has_cc10_pan,
//     //         self.has_cc91_reverb,
//     //         self.has_cc93_chorus,
//     //     ]
//     //         .into_iter()
//     //         .map(|b| if b { 1.0f32 } else { 0. })
//     //         .collect();
//     //     assert!(sum_to_zero_or_one(&effect_bins));
//     //     assert_eq!(effect_bins.len(), 7);
//     //
//     //     let effects = vec![
//     //         self.channel_aftertouch.0,
//     //         self.pitch_bend.0,
//     //         self.cc1_vibrato.0,
//     //         self.cc7_channel_volume.0,
//     //         self.cc10_pan.0,
//     //         self.cc91_reverb.0,
//     //         self.cc93_chorus.0,
//     //     ];
//     //     assert_eq!(effects.len(), 7);
//     //
//     //     let tensor = vec![
//     //         classes,             // 3
//     //         timings,             // 3
//     //         channel,             // 16
//     //         instrument_index,    // 114 + 7
//     //         key,                 // 4
//     //         effect_bins.clone(), // 7
//     //         effects,             // 7
//     //     ]
//     //         .concat();
//     //     assert_eq!(tensor.len(), INPUT_PROJECTION);
//     //
//     //     let tensor: Tensor<B, 1> = Tensor::from_floats(tensor.as_slice(), device);
//     //
//     //     let mut start = 0;
//     //     let mut loss_mask = vec![0.; INPUT_PROJECTION];
//     //     loss_mask[start..start + 3].fill(1.); // classes
//     //     start += 3;
//     //     loss_mask[start..start + 3].fill(1.); // timings
//     //     start += 3;
//     //     if !self.is_end_of_track {
//     //         loss_mask[start..start + 16].fill(1.); // channel
//     //     }
//     //     start += 16;
//     //     assert_eq!(121, NON_DRUM_PROGRAMS.len() + DRUM_PROGRAMS.len());
//     //     if self.is_note {
//     //         loss_mask[start..start + 121].fill(1.); // instrument_index
//     //         start += 121;
//     //         loss_mask[start..start + 4].fill(1.); // note, duration, on_vel, off_vel
//     //         start += 4;
//     //     } else {
//     //         start += 121 + 4;
//     //     }
//     //     if self.is_control_change {
//     //         loss_mask[start..start + 7].fill(1.); // effect_bins
//     //         start += 7;
//     //         loss_mask[start..start + 7].copy_from_slice(&effect_bins); // effetcs
//     //         start += 7;
//     //     } else {
//     //         start += 7 + 7;
//     //     }
//     //     assert_eq!(start, INPUT_PROJECTION);
//     //     assert_eq!(loss_mask.len(), INPUT_PROJECTION);
//     //     let loss_mask: Tensor<B, 1> = Tensor::from_floats(loss_mask.as_slice(), device);
//     //
//     //     (tensor, loss_mask)
//     // }
//
//     // /// # Shapes
//     // ///   - pre_output [pre_output_channels]
//     // pub fn from_pre_output_tensor<B: Backend, R: Rng + ?Sized>(
//     //     pre_output: Tensor<B, 1>,
//     //     pre_output_config: IoConfig,
//     //     stats: &StatsConfig,
//     //     tick_before_delta: u28,
//     //     rng: &mut R,
//     // ) -> Self {
//     //     // classes
//     //     // end of track | note | effect
//     //     let classes_length = 3;
//     //     let mut start = 0;
//     //     let classes = pre_output.clone().narrow(0, start, classes_length);
//     //     let classes = multinomial_class(classes, rng);
//     //     start += classes_length;
//     //
//     //     // metrical_timing
//     //     let metrical_timing_guassian_3 = pre_output_config.metrical_timing * 3;
//     //     let metrical_timing = pre_output
//     //         .clone()
//     //         .narrow(0, start, metrical_timing_guassian_3);
//     //     let metrical_timing =
//     //         Bipolar::raw(mdn(metrical_timing, rng)).denormalize(&stats.metrical_timing);
//     //     let metrical_timing = u15::from(metrical_timing as u16);
//     //     start += metrical_timing_guassian_3;
//     //
//     //     // tempo
//     //     let tempo_guassian_3 = pre_output_config.tempo * 3;
//     //     let tempo = pre_output.clone().narrow(0, start, tempo_guassian_3);
//     //     let tempo = Bipolar::raw(mdn(tempo, rng)).denormalize(&stats.tempo);
//     //     let tempo = u24::from(tempo as u32);
//     //     start += tempo_guassian_3;
//     //
//     //     // delta
//     //     let delta_guassian_3 = pre_output_config.delta * 3;
//     //     let delta = pre_output.clone().narrow(0, start, delta_guassian_3);
//     //     let delta = Bipolar::raw(mdn(delta, rng)).denormalize(&stats.delta);
//     //     let delta = u28::from(delta as u32);
//     //     start += delta_guassian_3;
//     //
//     //     let tick_after_delta = tick_before_delta + delta;
//     //
//     //     // end of track
//     //     if classes == 0 {
//     //         return Self::from_end_of_track(
//     //             metrical_timing,
//     //             tempo,
//     //             delta,
//     //             tick_after_delta,
//     //             &stats,
//     //         );
//     //     };
//     //
//     //     // channel
//     //     // 0-15
//     //     let channels_length = 16;
//     //     let channel = pre_output.clone().narrow(0, start, channels_length);
//     //     let channel = u4::new(multinomial_class(channel, rng) as u8);
//     //     start += channels_length;
//     //
//     //     // note
//     //     let instrument_index_length = NON_DRUM_PROGRAMS.len() + DRUM_PROGRAMS.len();
//     //     let note_guassian_3 = pre_output_config.note * 3;
//     //     let duration_guassian_3 = pre_output_config.duration * 3;
//     //     let on_velocity_guassian_3 = pre_output_config.on_velocity * 3;
//     //     let off_velocity_guassian_3 = pre_output_config.off_velocity * 3;
//     //     if classes == 1 {
//     //         // instrument index
//     //         // 114 non-drums | 7 drums
//     //         let instrument_index = pre_output.clone().narrow(0, start, instrument_index_length);
//     //         let instrument_index = multinomial_class(instrument_index, rng);
//     //         let instrument_index = InstrumentIndex(instrument_index);
//     //         start += instrument_index_length;
//     //
//     //         // note
//     //         // 0-127
//     //         let note = pre_output.clone().narrow(0, start, note_guassian_3);
//     //         let note = Bipolar::raw(mdn(note, rng)).denormalize(&stats.note);
//     //         let note = u7::from(note as u8);
//     //         start += note_guassian_3;
//     //
//     //         // duration
//     //         // 0-127
//     //         let duration = pre_output.clone().narrow(0, start, duration_guassian_3);
//     //         let duration = Bipolar::raw(mdn(duration, rng));
//     //         start += duration_guassian_3;
//     //
//     //         // on-velocity
//     //         // 0-127
//     //         let on_velocity = pre_output.clone().narrow(0, start, on_velocity_guassian_3);
//     //         let on_velocity = Bipolar::raw(mdn(on_velocity, rng)).denormalize(&stats.on_velocity);
//     //         let on_velocity = u7::from(on_velocity as u8);
//     //         start += on_velocity_guassian_3;
//     //
//     //         // off-velocity
//     //         // 0-127
//     //         let off_velocity = pre_output.clone().narrow(0, start, off_velocity_guassian_3);
//     //         let off_velocity = Bipolar::raw(mdn(off_velocity, rng));
//     //         start += off_velocity_guassian_3;
//     //
//     //         let mut note_event = Self::from_non_drum_note_on(
//     //             metrical_timing,
//     //             tempo,
//     //             delta,
//     //             tick_after_delta,
//     //             channel,
//     //             instrument_index,
//     //             note,
//     //             on_velocity,
//     //             &stats,
//     //         );
//     //         note_event.duration = duration;
//     //         note_event.off_velocity = off_velocity;
//     //         let _start = start;
//     //         return note_event;
//     //     };
//     //     start += instrument_index_length;
//     //     start += note_guassian_3;
//     //     start += duration_guassian_3;
//     //     start += on_velocity_guassian_3;
//     //     start += off_velocity_guassian_3;
//     //
//     //     // effect
//     //     // channel_aftertouch | pitch_bend | vibrato cc1 | channel_volume cc7 | pan cc10 | reverb cc91 | chorus cc93
//     //     let effect_length = 7;
//     //     let channel_aftertouch_guassian_3 = pre_output_config.channel_aftertouch * 3;
//     //     let pitch_bend_guassian_3 = pre_output_config.pitch_bend * 3;
//     //     let vibrato_guassian_3 = pre_output_config.cc1 * 3; // vibrato
//     //     let channel_volume_guassian_3 = pre_output_config.cc7 * 3; // channel_volume
//     //     let pan_guassian_3 = pre_output_config.cc10 * 3; // pan
//     //     let reverb_guassian_3 = pre_output_config.cc91 * 3; // reverb
//     //     let chorus_guassian_3 = pre_output_config.cc93 * 3; // chorus
//     //     if classes == 2 {
//     //         // effect
//     //         // 0-6
//     //         let effect = pre_output.clone().narrow(0, start, effect_length);
//     //         let effect = multinomial_class(effect, rng);
//     //         start += effect_length;
//     //
//     //         // channel_aftertouch
//     //         if effect == 0 {
//     //             // 0-127
//     //             let channel_aftertouch =
//     //                 pre_output
//     //                     .clone()
//     //                     .narrow(0, start, channel_aftertouch_guassian_3);
//     //             let channel_aftertouch = Bipolar::raw(mdn(channel_aftertouch, rng))
//     //                 .denormalize(&stats.channel_aftertouch);
//     //             let channel_aftertouch = u7::from(channel_aftertouch as u8);
//     //             return Self::from_channel_aftertouch(
//     //                 metrical_timing,
//     //                 tempo,
//     //                 delta,
//     //                 tick_after_delta,
//     //                 channel,
//     //                 channel_aftertouch,
//     //                 &stats,
//     //             );
//     //         }
//     //         start += channel_aftertouch_guassian_3;
//     //
//     //         // pitch_bend
//     //         if effect == 1 {
//     //             // 0-127
//     //             let channel_pitch_bend = pre_output.clone().narrow(0, start, pitch_bend_guassian_3);
//     //             let channel_pitch_bend =
//     //                 Bipolar::raw(mdn(channel_pitch_bend, rng)).denormalize(&stats.pitch_bend);
//     //             let channel_pitch_bend = u14::from(channel_pitch_bend as u16);
//     //             return Self::from_channel_pitch_bend(
//     //                 metrical_timing,
//     //                 tempo,
//     //                 delta,
//     //                 tick_after_delta,
//     //                 channel,
//     //                 channel_pitch_bend,
//     //                 &stats,
//     //             );
//     //         }
//     //         start += pitch_bend_guassian_3;
//     //
//     //         // vibrato cc1
//     //         if effect == 2 {
//     //             // 0-127
//     //             let vibrato = pre_output.clone().narrow(0, start, vibrato_guassian_3);
//     //             let vibrato = Bipolar::raw(mdn(vibrato, rng)).denormalize(&stats.cc1_vibrato);
//     //             let vibrato = u7::from(vibrato as u8);
//     //             return Self::from_cc1_vibrato(
//     //                 metrical_timing,
//     //                 tempo,
//     //                 delta,
//     //                 tick_after_delta,
//     //                 channel,
//     //                 vibrato,
//     //                 &stats,
//     //             );
//     //         }
//     //         start += vibrato_guassian_3;
//     //
//     //         // channel_volume cc7
//     //         if effect == 3 {
//     //             // 0-127
//     //             let channel_volume = pre_output
//     //                 .clone()
//     //                 .narrow(0, start, channel_volume_guassian_3);
//     //             let channel_volume =
//     //                 Bipolar::raw(mdn(channel_volume, rng)).denormalize(&stats.cc7_channel_volume);
//     //             let channel_volume = u7::from(channel_volume as u8);
//     //             return Self::from_cc7_channel_volume(
//     //                 metrical_timing,
//     //                 tempo,
//     //                 delta,
//     //                 tick_after_delta,
//     //                 channel,
//     //                 channel_volume,
//     //                 &stats,
//     //             );
//     //         }
//     //         start += channel_volume_guassian_3;
//     //
//     //         // pan cc10
//     //         if effect == 4 {
//     //             // 0-127
//     //             let pan = pre_output.clone().narrow(0, start, pan_guassian_3);
//     //             let pan = Bipolar::raw(mdn(pan, rng)).denormalize(&stats.cc10_pan);
//     //             let pan = u7::from(pan as u8);
//     //             return Self::from_cc10_pan(
//     //                 metrical_timing,
//     //                 tempo,
//     //                 delta,
//     //                 tick_after_delta,
//     //                 channel,
//     //                 pan,
//     //                 &stats,
//     //             );
//     //         }
//     //         start += pan_guassian_3;
//     //
//     //         // reverb cc91
//     //         if effect == 5 {
//     //             // 0-127
//     //             let reverb = pre_output.clone().narrow(0, start, reverb_guassian_3);
//     //             let reverb = Bipolar::raw(mdn(reverb, rng)).denormalize(&stats.cc91_reverb);
//     //             let reverb = u7::from(reverb as u8);
//     //             return Self::from_cc91_reverb(
//     //                 metrical_timing,
//     //                 tempo,
//     //                 delta,
//     //                 tick_after_delta,
//     //                 channel,
//     //                 reverb,
//     //                 &stats,
//     //             );
//     //         }
//     //         start += reverb_guassian_3;
//     //
//     //         // chorus cc93
//     //         if effect == 6 {
//     //             // 0-127
//     //             let chorus = pre_output.clone().narrow(0, start, chorus_guassian_3);
//     //             let chorus = Bipolar::raw(mdn(chorus, rng)).denormalize(&stats.cc93_chorus);
//     //             let chorus = u7::from(chorus as u8);
//     //             return Self::from_cc93_chorus(
//     //                 metrical_timing,
//     //                 tempo,
//     //                 delta,
//     //                 tick_after_delta,
//     //                 channel,
//     //                 chorus,
//     //                 &stats,
//     //             );
//     //         }
//     //         start += chorus_guassian_3;
//     //
//     //         let _start = start;
//     //         unreachable!()
//     //     };
//     //     unreachable!();
//     // }
// }

/// Multinominal classification.
///
/// The `tensor` gets normalized by this function.
///
/// # Shapes
///   - tensor `[num_classes]`.
pub fn multinomial_class<B: Backend, R: Rng + ?Sized>(tensor: Tensor<B, 1>, rng: &mut R) -> usize {
    let [num_classes] = tensor.dims();
    let probabilities = burn::tensor::activation::softmax(tensor, 0);
    let probabilities = probabilities.into_data().to_vec::<B::FloatElem>().unwrap();
    let get_weight = |index: usize| -> f64 { probabilities[index].to_f64() };
    let class = rand::seq::index::sample_weighted(rng, num_classes, get_weight, 1).unwrap();
    class.iter().next().unwrap()
}

/// Gaussian Mixture.
///
/// The `pi_logits` gets normalized by this function.
///
/// # Shapes
///   - inputs`[0 * gaussian..1 * gaussian]` as pi_logits `[gaussian]`
///   - inputs`[1 * gaussian..2 * gaussian]` as mu `[gaussian]`
///   - inputs`[2 * gaussian..3 * gaussian]` as logsigma `[gaussian]`
pub fn mdn<B: Backend, R: Rng + ?Sized>(tensor: Tensor<B, 1>, rng: &mut R) -> f32 {
    use rand_distr::{Distribution, Normal};
    let [gaussian_3] = tensor.dims();
    let gaussian_1 = gaussian_3 / 3;
    assert_eq!(gaussian_1 * 3, gaussian_3);
    let pi_logits = tensor.clone().narrow(0, 0, gaussian_1);
    let mu = tensor.clone().narrow(0, gaussian_1, gaussian_1);
    let log_sigma = tensor.clone().narrow(0, gaussian_1 * 2, gaussian_1);

    let pi_logits: Vec<f32> = burn::tensor::activation::softmax(pi_logits, 0)
        .into_data()
        .to_vec::<B::FloatElem>()
        .unwrap()
        .into_iter()
        .map(|e| e.to_f32())
        .collect();
    let mu: Vec<f32> = mu
        .into_data()
        .to_vec::<B::FloatElem>()
        .unwrap()
        .into_iter()
        .map(|e| e.to_f32())
        .collect();
    let sigma: Vec<f32> = log_sigma
        .exp()
        .into_data()
        .to_vec::<B::FloatElem>()
        .unwrap()
        .into_iter()
        .map(|e| e.to_f32())
        .collect();

    let mut acc = 0f32;
    for i in 0..gaussian_1 {
        let pi_logit = pi_logits[i];
        let mu = mu[i];
        let sigma = sigma[i];
        let normal = Normal::new(mu, sigma).unwrap();
        acc += normal.sample(rng) * pi_logit;
    }
    acc
}
