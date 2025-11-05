// pub fn gen_sf2_statistics(sf2: &soundfont::SoundFont2) -> anyhow::Result<()> {
//     let mut valid_bag_ids = HashSet::new();
//
//     log::info!("{:?}", sf2.info);
//     log::info!(
//         "presets: {}; instruments: {}; samples: {}",
//         sf2.presets.len(),
//         sf2.instruments.len(),
//         sf2.sample_headers.len()
//     );
//     for preset in sf2.presets.iter() {
//         if preset.header.bank != 0 && preset.header.bank != 128 {
//             // ignore non-zero and non-drum banks
//             continue;
//         }
//         log::info!(
//             " name: {}, preset: {}, bank: {}, bag_id: {}",
//             preset.header.name,
//             preset.header.preset,
//             preset.header.bank,
//             preset.header.bag_id
//         );
//         assert_eq!(preset.header.library, 0);
//         assert_eq!(preset.header.genre, 0);
//         assert_eq!(preset.header.morphology, 0);
//
//         valid_bag_ids.insert(preset.header.bag_id);
//     }
//
//     log::info!("{:?}", valid_bag_ids);
//
//     let _allowed_cc = [1, 6, 7, 10, 72, 73, 91, 93, 98, 99];
//
//     for instrument in sf2.instruments.iter() {
//         if !valid_bag_ids.contains(&instrument.header.bag_id) {
//             // ignore invalid bag_ids
//             continue;
//         }
//         log::info!("new instrument {:?}", instrument.header);
//         for zone in instrument.zones.iter() {
//             info!("new instrument zone");
//
//             for generator in zone.gen_list.iter() {
//                 log::debug!("{:?}", generator);
//             }
//             for modulator in zone.mod_list.iter() {
//                 log::debug!(
//                     "modulator src: idx-{} ctrl-{:?} polarity-{:?}; dest: {:?}; amount: {}",
//                     modulator.src.index,
//                     modulator.src.controller_palette,
//                     modulator.src.polarity,
//                     modulator.dest,
//                     modulator.amount,
//                 );
//
//                 // common to all transforms
//                 assert_eq!(modulator.src.direction, SourceDirection::Positive);
//                 assert_eq!(modulator.src.ty, SourceType::Linear);
//                 assert_eq!(modulator.transform, ModulatorTransform::Linear);
//                 if modulator.dest == GeneratorType::ModLfoToPitch {
//                     // not always set to zero
//                     // note: also ChannelPressure (Channel Aftertouch) no longer changes the VibLfoToPitch
//                 }
//                 if modulator.dest == GeneratorType::Pan {
//                     assert_eq!(modulator.amount, 1000);
//                 }
//                 if modulator.dest == GeneratorType::ReverbEffectsSend {
//                     assert_eq!(modulator.amount, 1000);
//                 }
//                 if modulator.dest == GeneratorType::ChorusEffectsSend {
//                     assert_eq!(modulator.amount, 1000);
//                 }
//                 match modulator.src.controller_palette {
//                     ControllerPalette::General(general_palette) => {
//                         assert_eq!(general_palette, GeneralPalette::ChannelPressure)
//                     }
//                     ControllerPalette::Midi(cc) => {
//                         // modulation wheel || pan || reverb || chorus
//                         assert!(cc == 1 || cc == 10 || cc == 91 || cc == 93);
//                     }
//                 };
//
//                 // all amt_src are "empty" (no controller)
//                 assert_eq!(
//                     modulator.amt_src,
//                     ModulatorSource {
//                         index: 0,
//                         controller_palette: ControllerPalette::General(
//                             GeneralPalette::NoController
//                         ),
//                         direction: SourceDirection::Positive,
//                         polarity: SourcePolarity::Unipolar,
//                         ty: SourceType::Linear,
//                     }
//                 );
//             }
//         }
//     }
//     // for sample_header in sf.sample_headers.iter() {
//     //     log::info!("{:?}", sample_header);
//     // }
//     Ok(())
// }

// pub fn gen_midi_statistics() -> anyhow::Result<()> {
//     // [0, 415, 0]
//     let mut headers = [0usize, 0, 0];
//     // [415, 0]
//     let mut timing = [0usize, 0];
//     // 7-19
//     let mut tracks_len = vec![];
//
//     // actually either 480 or 960
//     let mut metrical_vals = vec![];
//     // should be ticks/beat, but tempo meta msgs should be checked
//
//     // 0-587520
//     let mut event_deltas = vec![];
//
//     let mut non_drum_program_changes = HashSet::new();
//     let mut drum_program_changes = HashSet::new();
//     let mut controllers = HashSet::new();
//     let mut note_on_deltas_by_track = HashSet::new();
//     // TODO: note range by instrument
//
//     let mut f = 0;
//     // for entry in glob::glob("/shared/data/runescape_type0/*.mid")? {
//     for entry in glob::glob("/shared/data/runescape/*.mid")? {
//         f += 1;
//
//         // if f != 395 {
//         //     // way of the enchanter
//         //     continue;
//         // }
//
//         let path = entry?;
//         let filename = path.file_name().unwrap().to_string_lossy();
//         let bytes = std::fs::read(&path)?;
//         let midi = Smf::parse(&bytes)?;
//         match midi.header.format {
//             midly::Format::SingleTrack => headers[0] += 1,
//             midly::Format::Parallel => headers[1] += 1,
//             midly::Format::Sequential => headers[2] += 1,
//         };
//
//         // TODO: if header.format is parallel, check if first track is about the tempo
//
//         match midi.header.timing {
//             // 480 or 960
//             midly::Timing::Metrical(u15) => {
//                 timing[0] += 1;
//                 metrical_vals.push(u15.as_int());
//                 log::info!("metrical timing¹: {u15} TPQN (Ticks Per Quarter Note)");
//             }
//             midly::Timing::Timecode(_fps, _) => timing[1] += 1,
//         };
//
//         info!("{f} new file ({filename})");
//         for (t, track) in midi.tracks.iter().enumerate() {
//             debug!("{f} {t} new track");
//             let mut tempo = None;
//
//             for (e, event) in track.iter().enumerate() {
//                 let delta = event.delta;
//                 event_deltas.push(delta);
//                 // debug!("{e}: {:?}", event.kind);
//                 match event.kind {
//                     midly::TrackEventKind::Midi { channel, message } => {
//                         let c = channel;
//
//                         // all midi events are not on the first track
//                         assert_ne!(t, 0); // for Type 1
//
//                         // if c != 9 {
//                         //     // drums
//                         //     continue;
//                         // }
//
//                         match message {
//                             midly::MidiMessage::NoteOff {
//                                 key: _key,
//                                 vel: _vel,
//                             } => {
//                                 debug!("{f} {t} {e}: ch {c} delta {delta} midi note off");
//                             }
//                             midly::MidiMessage::NoteOn { key: _key, vel } => {
//                                 debug!("{f} {t} {e}: ch {c} delta {delta} midi note on");
//                                 // note: sometimes there is a note-on with a vel=0
//                                 // i.e. a note-off with a vel=0
//                                 if vel != 0 {
//                                     note_on_deltas_by_track.insert(delta);
//                                 }
//                             }
//                             midly::MidiMessage::Controller { controller, value } => {
//                                 debug!(
//                                     "{f} {t} {e}: ch {c} delta {delta} midi controller {controller} {value}"
//                                 );
//                                 // controller values: 1 6 7 10 72 73 91 93 98 99
//                                 controllers.insert((controller.as_int(), value.as_int()));
//                                 let controller = controller.as_int();
//                                 if controller != 1
//                                     && controller != 7
//                                     && controller != 10
//                                     && controller != 91
//                                     && controller != 93
//                                 {
//                                     log::warn!(
//                                         "{f}: controller: {controller}/ value: {value} ({filename})"
//                                     );
//                                 }
//                             }
//                             midly::MidiMessage::ProgramChange { program } => {
//                                 debug!(
//                                     "{f} {t} {e}: ch {c} delta {delta} midi program change {program}"
//                                 );
//                                 // this changes the instrument (u7)
//                                 // 0-127 bins
//                                 if channel == 9 {
//                                     let drum_program = InstrumentIndex::from_drum_program(program);
//
//                                     drum_program_changes.insert(drum_program);
//                                 } else {
//                                     let non_drum_program =
//                                         InstrumentIndex::from_non_drum_program(program);
//                                     non_drum_program_changes.insert(non_drum_program);
//                                 }
//
//                                 // note: a channel that is set can be changed from it
//                             }
//                             midly::MidiMessage::ChannelAftertouch { vel: _vel } => {
//                                 debug!("{f} {t} {e}: ch {c} delta {delta} midi chanel after");
//                                 assert_eq!(delta, 0);
//                             }
//                             midly::MidiMessage::PitchBend { bend: _bend } => {
//                                 debug!("{f} {t} {e}: ch {c} delta {delta} midi pitch bend");
//                             }
//                             //
//                             // doesn't have the below
//                             //
//                             midly::MidiMessage::Aftertouch {
//                                 key: _key,
//                                 vel: _vel,
//                             } => {
//                                 panic!("Aftertouch")
//                             }
//                         }
//                     }
//                     //
//                     // doesn't have the below
//                     //
//                     midly::TrackEventKind::SysEx(_items) => panic!("SysEx"),
//                     midly::TrackEventKind::Escape(_items) => panic!("Escape"),
//
//                     midly::TrackEventKind::Meta(meta_message) => {
//                         match meta_message {
//                             midly::MetaMessage::TrackName(items) => {
//                                 assert_eq!(e, 0); // for Type 1
//                                 assert_eq!(delta, 0);
//                                 debug!(
//                                     "{f} {t} {e}: delta {delta} track name: {}",
//                                     String::from_utf8_lossy(items)
//                                 );
//                             }
//                             midly::MetaMessage::EndOfTrack => {
//                                 debug!("{f} {t} {e}: delta {delta} end of track");
//                                 // sometimes delta != 0,
//                                 // i.e. account for it
//                             }
//                             //
//                             // other meta events are for track == 0
//                             //
//                             midly::MetaMessage::Text(items) => {
//                                 debug!(
//                                     "{f} {t} {e}: delta {delta} text: {}",
//                                     String::from_utf8_lossy(items)
//                                 );
//                                 assert_eq!(t, 0); // for Type 1
//                                 assert_eq!(delta, 0);
//                             }
//                             midly::MetaMessage::Copyright(items) => {
//                                 debug!(
//                                     "{f} {t} {e}: delta {delta} copyright: {}",
//                                     String::from_utf8_lossy(items)
//                                 );
//                                 assert_eq!(t, 0); // for Type 1
//                                 assert_eq!(delta, 0);
//                             }
//                             midly::MetaMessage::Marker(items) => {
//                                 // random comments, ignore
//                                 info!(
//                                     "{f} {t} {e}: delta {delta} marker: {}",
//                                     String::from_utf8_lossy(items)
//                                 );
//                                 assert_eq!(t, 0); // for Type 1
//                             }
//                             midly::MetaMessage::Tempo(u24) => {
//                                 info!(
//                                     "{f} {t} {e}: delta {delta} tempo²: {} us Per Quarter Note",
//                                     u24.as_int()
//                                 );
//                                 assert_eq!(t, 0); // for Type 1
//                                 // note: sometimes delta == 0, sometimes delta != 0
//                                 // i.e. ignore
//
//                                 // a tempo that is set is never changed
//                                 let prev = tempo.replace(u24);
//
//                                 if prev != None && prev != Some(u24) {
//                                     // log::warn!("tempo changed");
//                                 }
//                             }
//                             midly::MetaMessage::TimeSignature(
//                                 numerator,
//                                 denominator,
//                                 clocks_per_tick,
//                                 _32nd_notes_per_quarter,
//                             ) => {
//                                 // doesn't affect absolute timing, ignore
//                                 info!(
//                                     "{f} {t} {e}: delta {delta} time signature: {numerator}/{denominator} {clocks_per_tick} {_32nd_notes_per_quarter}"
//                                 );
//                                 assert_eq!(t, 0); // for Type 1
//                                 // assert_eq!(delta, 0); // may have a non-zero delta
//
//                                 let tuple = (
//                                     numerator,
//                                     denominator,
//                                     clocks_per_tick,
//                                     _32nd_notes_per_quarter,
//                                 );
//                                 assert!(
//                                     tuple == (4, 2, 24, 8)
//                                         || tuple == (3, 2, 24, 8)
//                                         || tuple == (2, 2, 24, 8),
//                                     "{tuple:?}"
//                                 );
//
//                                 // note: a time signature that is set can be changed
//                             }
//                             midly::MetaMessage::KeySignature(a, b) => {
//                                 info!("{f} {t} {e}: delta {delta} key signature: {a} {b:?}");
//                                 assert_eq!(t, 0); // for Type 1
//                                 assert_eq!(delta, 0);
//
//                                 // all the same, ignore
//                                 assert_eq!(a, 0);
//                                 assert_eq!(b, false);
//                             }
//                             //
//                             // doesn't have the below
//                             //
//                             midly::MetaMessage::TrackNumber(_) => panic!("TrackNumber"),
//                             midly::MetaMessage::InstrumentName(_items) => panic!("InstrumentName"),
//                             midly::MetaMessage::Lyric(_items) => panic!("Lyric"),
//                             midly::MetaMessage::CuePoint(_items) => panic!("CuePoint"),
//                             midly::MetaMessage::ProgramName(_items) => panic!("ProgramName"),
//                             midly::MetaMessage::DeviceName(_items) => panic!("DeviceName"),
//                             midly::MetaMessage::MidiChannel(_u4) => panic!("MidiChannel"),
//                             midly::MetaMessage::MidiPort(_u7) => panic!("MidiPort"),
//                             midly::MetaMessage::SmpteOffset(_smpte_time) => panic!("SmpteOffset"),
//                             midly::MetaMessage::SequencerSpecific(_items) => {
//                                 panic!("SequencerSpecific")
//                             }
//                             midly::MetaMessage::Unknown(_, _items) => panic!("Unknown"),
//                         }
//                     }
//                 }
//             }
//         }
//
//         tracks_len.push(midi.tracks.len());
//     }
//     tracks_len.sort();
//     metrical_vals.sort();
//     event_deltas.sort();
//     let mut controllers: Vec<_> = controllers.iter().collect();
//     controllers.sort();
//     let mut non_drum_program_changes: Vec<u8> =
//         non_drum_program_changes.iter().map(|i| i.0 as u8).collect();
//     non_drum_program_changes.sort();
//     let mut drum_program_changes: Vec<u8> =
//         drum_program_changes.iter().map(|i| i.0 as u8).collect();
//     drum_program_changes.sort();
//     assert!(
//         non_drum_program_changes
//             .iter()
//             .all(|i| (*i as usize) < NON_DRUM_PROGRAMS.len())
//     );
//     assert!(
//         drum_program_changes
//             .iter()
//             .all(|i| (*i as usize) >= NON_DRUM_PROGRAMS.len()
//                 && (*i as usize) < NON_DRUM_PROGRAMS.len() + DRUM_PROGRAMS.len())
//     );
//
//     // [0, 415, 0]
//     info!("{headers:?}");
//
//     // [415, 0]
//     info!("{timing:?}");
//     // actually either 480 or 960
//     info!(
//         "metrical vals: {}-{}",
//         metrical_vals.first().unwrap(),
//         metrical_vals.last().unwrap()
//     );
//
//     // 7-19
//     info!(
//         "tracks len: {}-{}",
//         tracks_len.first().unwrap(),
//         tracks_len.last().unwrap()
//     );
//
//     // 0-587520
//     info!(
//         "event deltas: {}-{}",
//         event_deltas.first().unwrap(),
//         event_deltas.last().unwrap()
//     );
//
//     // info!("controllers: {controllers:?}");
//     info!("non-drum program_changes: {non_drum_program_changes:?}");
//     info!("drum program_changes: {drum_program_changes:?}");
//
//     Ok(())
// }
