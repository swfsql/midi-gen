use crate::model::AutoRegressiveConfig;
use burn::prelude::*;

#[derive(Config, Debug)]
pub struct GenerationConfig {
    pub model: AutoRegressiveConfig,
    #[config(default = 1)]
    pub batch_size: usize,
    #[config(default = 0)]
    pub seed: u64,
    #[config(default = 1)]
    pub items: u64,
    #[config(default = 128)]
    pub sequence_limit: u64,
}

//
// pub fn generate<B: Backend>(
//     sub_dir: &str,
//     config: GenerationConfig,
//     stats: &StatsConfig,
// ) -> crate::Result<()> {
//     // tries to check the base artifact dir is correct
//     let artifact_sub_dir = crate::utils::get_sub_dir(sub_dir);
//     #[allow(unused_variables)]
//     let sub_dir = ();
//
//     let () = config
//         .save(artifact_sub_dir.join("gen_config.json"))
//         .expect("Config should be saved successfully");
//
//     let device: <B as Backend>::Device = Default::default();
//     let () = B::seed(&device, config.seed);
//     let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
//
//     // let global_pre_output_config = PreOutputConfig::new();
//
//     let mut model = config.model.init::<B>(&device);
//
//     model = model
//         .load_file(
//             artifact_sub_dir.join(&format!("model-init")),
//             &CompactRecorder::new(),
//             &device,
//         )
//         .expect("Model should be loaded successfully");
//     info!("model-init loaded");
//
//     assert_eq!(
//         config.batch_size, 1,
//         "only single batch generation is currently supported"
//     );
//
//     info!("started generating");
//     // Iterate over our training and validation loop for X epochs.
//     for epoch in 1..config.items + 1 {
//         info!("e: {epoch}; start");
//
//         // prepare cache (once per epoch)
//         let layer0_block = &model.layers[0].mamba_block;
//         let [conv_dim, _, d_conv] = layer0_block.conv1d.weight.dims();
//         let mut caches: Vec<Mamba2BlockCache<B>> = Vec::with_capacity(model.layers.len());
//         for _ in 0..model.layers.len() {
//             let conv = Tensor::zeros(Shape::new([config.batch_size, conv_dim, d_conv]), &device);
//             let ssm = Tensor::zeros(
//                 Shape::new([
//                     config.batch_size,
//                     layer0_block.nheads(),
//                     layer0_block.headdim(),
//                     layer0_block.d_state,
//                 ]),
//                 &device,
//             );
//             let cache = Mamba2BlockCache { conv, ssm };
//             caches.push(cache);
//         }
//         info!("e: {epoch}; initial cache created");
//
//         // initial input (an end-of-track signal)
//         let last_metrical_timing = u15::new(stats.metrical_timing.mean as u16); // max = 960
//         let mut last_tempo = u24::new(stats.tempo.mean as u32); // max ~ 1_200_000
//         let mut current_tempo;
//         let mut delta;
//         let mut input = MidiTickerData::from_end_of_track(
//             u15::new(stats.metrical_timing.mean as u16),
//             u24::new(stats.tempo.mean as u32),
//             u28::new(0),
//             u28::new(0),
//             &stats,
//         );
//
//         // (channel, note) => (starting_tick, duration, off_velocity)
//         let mut active_notes: HashMap<(u4, u7), (u28, u28, u7)> = HashMap::new();
//         let mut channel_instruments: Vec<Option<InstrumentIndex>> = vec![None; 16];
//         let mut current_tick = u28::new(0);
//
//         let mut smf_header =
//             Header::new(Format::SingleTrack, Timing::Metrical(last_metrical_timing));
//         let mut smf = Smf::new(smf_header);
//
//         for i in 0.. {
//             info!("---");
//             let mut next_input = input.clone();
//             let (input_tensor, _loss_mask) = input.to_tensor(&device);
//
//             let (pre_output, caches_) =
//                 model.step(input_tensor, caches, config.model.early_output_config.clone());
//             caches = caches_;
//             let midi_data = MidiTickerData::from_pre_output_tensor(
//                 pre_output,
//                 config.model.early_output_config.clone(),
//                 &stats,
//                 current_tick,
//                 &mut rng,
//             );
//
//             let metrical_timing = midi_data
//                 .metrical_timing
//                 .denormalize(&stats.metrical_timing);
//             let metrical_timing = u15::from(metrical_timing as u16);
//             current_tempo = u24::from(midi_data.tempo.denormalize(&stats.tempo) as u32);
//             delta = u28::from(midi_data.delta.denormalize(&stats.delta) as u32);
//             let mut negative_delta = u28::new(0);
//
//             // header and general setup
//             if i == 0 {
//                 smf_header = Header::new(Format::SingleTrack, Timing::Metrical(metrical_timing));
//                 smf = Smf::new(smf_header);
//
//                 // first (unique) track
//                 let track0 = midly::Track::new();
//                 smf.tracks.push(track0);
//                 info!("e: {epoch}; i: {i}; pushed header");
//             }
//
//             // tempo
//             if i == 0 || last_tempo != current_tempo {
//                 let tempo = midly::MetaMessage::Tempo(current_tempo);
//                 let tempo = TrackEventKind::Meta(tempo);
//                 let tempo = TrackEvent {
//                     delta: u28::new(0),
//                     kind: tempo,
//                 };
//                 smf.tracks[0].push(tempo);
//                 last_tempo = current_tempo;
//                 info!("e: {epoch}; i: {i}; pushed tempo");
//             }
//
//             // check active notes (for note-offs)
//             let mut active_notes_vec: Vec<((u4, u7), (u28, u28, u7))> = active_notes
//                 .iter()
//                 .map(|((ch, note), (start, duration, off_vel))| {
//                     ((*ch, *note), (*start, *duration, *off_vel))
//                 })
//                 .collect();
//             // sort by how early the notes end
//             let () = active_notes_vec.sort_by(
//                 |((_ch0, _note0), (start0, duration0, _off_vel0)),
//                  ((_ch1, _note1), (start1, duration1, _off_vel1))| {
//                     (*start0 + *duration0).cmp(&(*start1 + *duration1))
//                 },
//             );
//             for ((ch, note), (starting_tick, duration, off_vel)) in active_notes_vec {
//                 if current_tick + delta >= starting_tick + duration {
//                     info!("current {current_tick}+{delta} >= active {starting_tick}+{duration}");
//                     assert!(current_tick <= starting_tick + duration);
//                     // early note-off
//                     let note_off_delta = (starting_tick + duration) - current_tick - negative_delta;
//                     let note_off = MidiMessage::NoteOff {
//                         key: note,
//                         vel: off_vel,
//                     };
//                     let note_off = TrackEventKind::Midi {
//                         channel: ch,
//                         message: note_off,
//                     };
//                     let note_off = TrackEvent {
//                         delta: note_off_delta,
//                         kind: note_off,
//                     };
//                     smf.tracks[0].push(note_off);
//                     negative_delta += note_off_delta;
//                     active_notes.remove(&(ch, note));
//                     // note: current_tick is not updated when negative_delta is updated.
//                     info!("e: {epoch}; i: {i}; pushed note off; negative={negative_delta}");
//                 } else {
//                     info!(
//                         "current {current_tick}+{delta} < active {starting_tick}+{duration} [ignored]"
//                     );
//                 }
//             }
//
//             // end of track
//             if midi_data.is_end_of_track || i >= config.sequence_limit {
//                 if i == 0 {
//                     log::warn!("first output as end_of_track");
//                 }
//                 if i >= config.sequence_limit {
//                     log::warn!("sequence limit");
//                 }
//                 let eot = midly::MetaMessage::EndOfTrack;
//                 let eot = TrackEventKind::Meta(eot);
//                 let eot = TrackEvent {
//                     delta: delta - negative_delta,
//                     kind: eot,
//                 };
//                 smf.tracks[0].push(eot);
//                 #[allow(unused_assignments)]
//                 {
//                     next_input = MidiTickerData::from_end_of_track(
//                         metrical_timing,
//                         last_tempo,
//                         delta,
//                         current_tick + delta,
//                         &stats,
//                     );
//                 };
//                 info!("e: {epoch}; i: {i}; pushed end of track; tick {current_tick} + {delta}");
//                 current_tick += delta;
//                 break;
//             }
//
//             let mut channel = midi_data.channel;
//             let mut channel_u = channel.as_int() as usize;
//             if midi_data.is_note {
//                 // instrument
//                 let mut instrument_index = midi_data.instrument_index;
//
//                 if instrument_index.is_drum() {
//                     if channel != 9 {
//                         log::warn!("drums on non-drums channel");
//                         // force channel to be 9
//                         channel = u4::new(9);
//                         channel_u = channel.as_int() as usize;
//                     }
//                 } else {
//                     if channel == 9 {
//                         log::warn!("drums-channel without drums");
//                         // force instrument to be drums
//                         instrument_index =
//                             InstrumentIndex::from_drum_program(u7::new(DRUM_PROGRAMS[0]));
//                     }
//                 };
//
//                 let instrument = channel_instruments.get_mut(channel_u).unwrap();
//
//                 let is_replace_instrument = match instrument {
//                     None => true,
//                     Some(previous_instrument_index) => {
//                         *previous_instrument_index != instrument_index
//                     }
//                 };
//                 if is_replace_instrument {
//                     // setup or change channel instrument
//                     *instrument = Some(instrument_index.clone());
//                     // note: the program can be either assuming bank 0 (non-drum) or bank 128 (drums)
//                     let program = MidiMessage::ProgramChange {
//                         program: if instrument_index.is_drum() {
//                             instrument_index.drum_program().unwrap() // assumes bank 128
//                         } else {
//                             instrument_index.non_drum_program().unwrap() // assumes bank 0
//                         },
//                     };
//                     let program = TrackEventKind::Midi {
//                         channel: channel,
//                         message: program,
//                     };
//                     let program = TrackEvent {
//                         delta: u28::new(0),
//                         kind: program,
//                     };
//                     smf.tracks[0].push(program);
//                     info!("e: {epoch}; i: {i}; pushed program change");
//                 }
//
//                 // note-on
//                 let note = midi_data.note.denormalize(&stats.note);
//                 let note = u7::from(note as u8);
//                 let on_vel = midi_data.on_velocity.denormalize(&stats.on_velocity);
//                 let on_vel = u7::from(on_vel as u8);
//                 let off_vel = midi_data.off_velocity.denormalize(&stats.off_velocity);
//                 let off_vel = u7::from(off_vel as u8);
//                 let duration = midi_data.duration.denormalize(&stats.duration);
//                 let duration = u28::from(duration as u32);
//                 let note_on = MidiMessage::NoteOn {
//                     key: note,
//                     vel: on_vel,
//                 };
//                 let note_on = TrackEventKind::Midi {
//                     channel: channel,
//                     message: note_on,
//                 };
//                 let note_on = TrackEvent {
//                     delta: delta - negative_delta,
//                     kind: note_on,
//                 };
//                 // there may have been a previous active note that had a longer duration
//                 // we just ignore it (we don't send a noteoff event)
//                 // TODO: send the noteoff?
//                 let _old_active_note =
//                     active_notes.insert((channel, note), (current_tick + delta, duration, off_vel));
//                 smf.tracks[0].push(note_on);
//                 next_input = MidiTickerData::from_non_drum_note_on(
//                     metrical_timing,
//                     last_tempo,
//                     delta,
//                     current_tick + delta,
//                     channel,
//                     instrument_index,
//                     note,
//                     on_vel,
//                     &stats,
//                 );
//                 next_input.duration = Bipolar::normalize(duration.as_int() as f32, &stats.duration);
//                 next_input.off_velocity =
//                     Bipolar::normalize(off_vel.as_int() as f32, &stats.off_velocity);
//                 info!("e: {epoch}; i: {i}; pushed note-on; tick {current_tick} + {delta}");
//                 current_tick += delta;
//             }
//
//             if midi_data.is_control_change {
//                 if midi_data.has_channel_aftertouch || midi_data.has_pitch_bend {
//                     let message = if midi_data.has_channel_aftertouch {
//                         let vel = midi_data
//                             .channel_aftertouch
//                             .denormalize(&stats.channel_aftertouch);
//                         let vel = u7::from(vel as u8);
//                         next_input = MidiTickerData::from_channel_aftertouch(
//                             metrical_timing,
//                             last_tempo,
//                             delta,
//                             current_tick + delta,
//                             channel,
//                             vel,
//                             &stats,
//                         );
//                         MidiMessage::ChannelAftertouch { vel: vel }
//                     } else if midi_data.has_pitch_bend {
//                         let bend = midi_data.pitch_bend.denormalize(&stats.pitch_bend);
//                         let bend = u14::from(bend as u16);
//                         next_input = MidiTickerData::from_channel_pitch_bend(
//                             metrical_timing,
//                             last_tempo,
//                             delta,
//                             current_tick + delta,
//                             channel,
//                             bend,
//                             &stats,
//                         );
//                         MidiMessage::PitchBend {
//                             bend: midly::PitchBend(bend),
//                         }
//                     } else {
//                         unreachable!()
//                     };
//                     let event_kind = TrackEventKind::Midi {
//                         channel: channel,
//                         message: message,
//                     };
//                     let event = TrackEvent {
//                         delta: delta - negative_delta,
//                         kind: event_kind,
//                     };
//                     smf.tracks[0].push(event);
//                     info!(
//                         "e: {epoch}; i: {i}; pushed aftertouch or pitch bend; tick {current_tick} + {delta}"
//                     );
//                     current_tick += delta;
//                 }
//
//                 if midi_data.has_cc1_vibrato
//                     || midi_data.has_cc7_channel_volume
//                     || midi_data.has_cc10_pan
//                     || midi_data.has_cc91_reverb
//                     || midi_data.has_cc93_chorus
//                 {
//                     let (controller, value) = if midi_data.has_cc1_vibrato {
//                         let value = midi_data.cc1_vibrato.denormalize(&stats.cc1_vibrato);
//                         let value = u7::from(value as u8);
//                         next_input = MidiTickerData::from_cc1_vibrato(
//                             metrical_timing,
//                             last_tempo,
//                             delta,
//                             current_tick + delta,
//                             channel,
//                             value,
//                             &stats,
//                         );
//                         (u7::new(1), value)
//                     } else if midi_data.has_cc7_channel_volume {
//                         let value = midi_data
//                             .cc7_channel_volume
//                             .denormalize(&stats.cc7_channel_volume);
//                         let value = u7::from(value as u8);
//                         next_input = MidiTickerData::from_cc7_channel_volume(
//                             metrical_timing,
//                             last_tempo,
//                             delta,
//                             current_tick + delta,
//                             channel,
//                             value,
//                             &stats,
//                         );
//                         (u7::new(7), value)
//                     } else if midi_data.has_cc10_pan {
//                         let value = midi_data.cc10_pan.denormalize(&stats.cc10_pan);
//                         let value = u7::from(value as u8);
//                         next_input = MidiTickerData::from_cc10_pan(
//                             metrical_timing,
//                             last_tempo,
//                             delta,
//                             current_tick + delta,
//                             channel,
//                             value,
//                             &stats,
//                         );
//                         (u7::new(10), value)
//                     } else if midi_data.has_cc91_reverb {
//                         let value = midi_data.cc91_reverb.denormalize(&stats.cc91_reverb);
//                         let value = u7::from(value as u8);
//                         next_input = MidiTickerData::from_cc91_reverb(
//                             metrical_timing,
//                             last_tempo,
//                             delta,
//                             current_tick + delta,
//                             channel,
//                             value,
//                             &stats,
//                         );
//                         (u7::new(91), value)
//                     } else if midi_data.has_cc93_chorus {
//                         let value = midi_data.cc93_chorus.denormalize(&stats.cc93_chorus);
//                         let value = u7::from(value as u8);
//                         next_input = MidiTickerData::from_cc93_chorus(
//                             metrical_timing,
//                             last_tempo,
//                             delta,
//                             current_tick + delta,
//                             channel,
//                             value,
//                             &stats,
//                         );
//                         (u7::new(93), value)
//                     } else {
//                         unreachable!()
//                     };
//                     let message = MidiMessage::Controller {
//                         controller: controller,
//                         value: value,
//                     };
//                     let event_kind = TrackEventKind::Midi {
//                         channel: channel,
//                         message: message,
//                     };
//                     let event = TrackEvent {
//                         delta: delta - negative_delta,
//                         kind: event_kind,
//                     };
//                     smf.tracks[0].push(event);
//                     info!(
//                         "e: {epoch}; i: {i}; pushed control change; tick {current_tick} + {delta}"
//                     );
//                     current_tick += delta;
//                 }
//             }
//             input = next_input;
//
//             let () = B::sync(&device);
//             let () = B::memory_cleanup(&device);
//         }
//         drop(caches);
//
//         smf.save(artifact_sub_dir.join(&format!("generation-epoch-{epoch}.mid")))
//             .unwrap();
//
//         debug!("e: {epoch}; end of epoch");
//     }
//     info!("finished generation");
//
//     // info!("saving checkpoint");
//     // model
//     //     .save_file(
//     // artifact_sub_dir.join(&format!(
//     //     "model-final-epoch-{}-tit-{total_batch_iterations}",
//     //     config.num_epochs
//     // )),
//     //         &CompactRecorder::new(),
//     //     )
//     //     .expect("Trained model should be saved successfully");
//     // info!("checkpoint saved");
//
//     Ok(())
// }
