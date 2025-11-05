// #[derive(Clone, Debug, Default)]
// pub struct RawStats {
//     /// Classes count.
//     ///
//     /// [`MidiTickerData::is_end_of_track`] | [`MidiTickerData::is_note`] | [`MidiTickerData::is_control_change`].
//     pub classes: [usize; 3],
//     /// Raw value (int to f32).
//     pub metrical_timing: Vec<f32>,
//     /// Raw value (int to f32).
//     pub tempo: Vec<f32>,
//     /// Raw value (int to f32).
//     pub delta: Vec<f32>,
//     /// Channels count.
//     ///
//     /// Non-drums | drums.
//     pub channel: [usize; 2],
//     // /// Instrument groups count.
//     // ///
//     // /// 16 normal instruments | drums.
//     // pub instrument_group: [usize; 17],
//     // /// Instrument sub index count.
//     // pub instrument_sub_index: [usize; 8],
//     /// Raw value (int to f32).
//     pub note: Vec<f32>,
//     /// Raw value (int to f32).
//     pub duration: Vec<f32>,
//     /// Raw value (int to f32).
//     pub on_velocity: Vec<f32>,
//     /// Raw value (int to f32).
//     pub off_velocity: Vec<f32>,
//     /// 0-127. See [`crate::statistics::NON_DRUM_PROGRAMS`].
//     pub non_drum_instr_stats: HashMap<InstrumentIndex, IntrumentRawStats>,
//     /// 0-48. See [`crate::statistics::DRUM_PROGRAMS`].
//     pub drum_instr_stats: HashMap<InstrumentIndex, IntrumentRawStats>,
//     /// Channel effects count.
//     ///
//     /// channel_aftertouch | pitch_bend | cc1_vibrato | cc7_channel_volume | cc10_pan | cc91_reverb | cc93_chorus.
//     pub channel_effects: [usize; 7],
//     /// Raw value (int to f32).
//     pub channel_aftertouch: Vec<f32>,
//     /// Raw value (int to f32).
//     pub pitch_bend: Vec<f32>,
//     /// Raw value (int to f32).
//     pub cc1_vibrato: Vec<f32>,
//     /// Raw value (int to f32).
//     pub cc7_channel_volume: Vec<f32>,
//     /// Raw value (int to f32).
//     pub cc10_pan: Vec<f32>,
//     /// Raw value (int to f32).
//     pub cc91_reverb: Vec<f32>,
//     /// Raw value (int to f32).
//     pub cc93_chorus: Vec<f32>,
// }
//
// #[derive(Clone, Debug, Default)]
// pub struct IntrumentRawStats {
//     /// Absolute tick position for the same instrument.
//     ///
//     /// Raw value.
//     pub tick: Vec<u28>,
//     /// Raw value (int to f32).
//     pub note: Vec<f32>,
//     /// Raw value (int to f32).
//     pub duration: Vec<f32>,
//     /// Raw value (int to f32).
//     pub on_velocity: Vec<f32>,
//     /// Raw value (int to f32).
//     pub off_velocity: Vec<f32>,
//     // TODO: account for channel effects.
// }

// /// Informaiton required to normalize or denormalize to and from a zscore.
// #[derive(Debug, PartialEq, PartialOrd, burn::config::Config)]
// pub struct ZScore {
//     #[config(default = 0.0)]
//     pub mean: f32,
//     #[config(default = 1.0)]
//     pub stddev: f32,
//     #[config(default = "core::f32::MAX")]
//     pub min: f32,
//     #[config(default = "core::f32::MIN")]
//     pub max: f32,
// }

// impl Default for ZScore {
//     fn default() -> Self {
//         Self {
//             mean: 0.,
//             stddev: 1.,
//             min: core::f32::MAX,
//             max: core::f32::MIN,
//         }
//     }
// }

// #[derive(Default, burn::config::Config, Debug, PartialEq)]
// pub struct StatsConfig {
//     /// Negative entropy, value=0.4854508.
//     pub classes: f32,
//     /// mean: 723.52484, stddev: 240.04999, min: 480.0, max: 960.0.
//     pub metrical_timing: ZScore,
//     /// mean: 523600.38, stddev: 121489.82, min: 240000.0, max: 1200000.0.
//     pub tempo: ZScore,
//     /// mean: 24.196474, stddev: 146.81992, min: 0.0, max: 84480.0.
//     pub delta: ZScore,
//     /// Negative entropy, e.g. value=2.4200113.
//     pub channels: f32,
//     /// 0-127. See [`crate::statistics::NON_DRUM_PROGRAMS`].
//     pub non_drum_instr_stats: HashMap<InstrumentIndex, InstrumentStatsConfig>,
//     /// 0-48. See [`crate::statistics::DRUM_PROGRAMS`].
//     pub drum_instr_stats: HashMap<InstrumentIndex, InstrumentStatsConfig>,
//     /// Negative entropy e.g. value=2.981226.
//     pub instrument_index: f32,
//     /// mean: 57.27597, stddev: 14.302738, min: 0.0, max: 122.0.
//     pub note: ZScore,
//     /// mean: 367.75125, stddev: 981.1722, min: 0.0, max: 61279.0.
//     pub duration: ZScore,
//     /// mean: 78.59086, stddev: 37.53874, min: 0.0, max: 127.0.
//     pub on_velocity: ZScore,
//     /// mean: 0.12048812, stddev: 2.7717478, min: 0.0, max: 64.0.
//     pub off_velocity: ZScore,
//     /// Negative entropy, e.g. value=1.0978588.
//     pub channel_effects: f32,
//     /// mean: 0.0, stddev: 0.001, min: 0.0, max: 0.0.
//     pub channel_aftertouch: ZScore,
//     /// mean: 6557.9956, stddev: 3400.4094, min: 0.0, max: 16383.0.
//     pub pitch_bend: ZScore,
//     /// mean: 57.62447, stddev: 35.49382, min: 0.0, max: 127.0.
//     pub cc1_vibrato: ZScore,
//     /// mean: 59.027996, stddev: 32.336575, min: 0.0, max: 127.0.
//     pub cc7_channel_volume: ZScore,
//     /// mean: 62.19319, stddev: 33.294777, min: 0.0, max: 127.0.
//     pub cc10_pan: ZScore,
//     /// mean: 66.04762, stddev: 41.717274, min: 0.0, max: 127.0.
//     pub cc91_reverb: ZScore,
//     ///  mean: 24.5, stddev: 28.98994, min: 0.0, max: 74.0.
//     pub cc93_chorus: ZScore,
// }

// /// Stats about a given instrument.
// #[derive(Clone, Default, Debug, PartialEq, PartialOrd, serde::Deserialize, serde::Serialize)]
// pub struct InstrumentStatsConfig {
//     /// Delta over the same instrument on the same channel.
//     pub delta: ZScore,
//     ///
//     pub note: ZScore,
//     ///
//     pub duration: ZScore,
//     ///
//     pub on_velocity: ZScore,
//     ///
//     pub off_velocity: ZScore,
//     // TODO: measure channel effects.
// }
//
// pub fn mean(data: &[f32]) -> f32 {
//     if data.is_empty() {
//         return 0.0;
//     }
//     data.iter().sum::<f32>() / data.len() as f32
// }
//
// pub fn stddev(data: &[f32], mean_val: f32) -> f32 {
//     if data.len() <= 1 {
//         return 0.0;
//     }
//     let variance = data.iter().map(|&x| (x - mean_val).powi(2)).sum::<f32>() / data.len() as f32;
//     if variance == 0. {
//         crate::model::MIN_STDDEV
//     } else {
//         variance.sqrt()
//     }
// }
//
// impl ZScore {
//     pub fn normalize(&self, raw_value: f32) -> f32 {
//         if self.stddev == 0.0 {
//             panic!("Standard deviation is zero; normalization undefined");
//         }
//         (raw_value - self.mean) / self.stddev
//     }
//     pub fn normalize_vec(&self, raw_values: &[f32]) -> Vec<f32> {
//         if self.stddev == 0.0 {
//             panic!("Standard deviation is zero; normalization undefined");
//         }
//         raw_values.into_iter().map(|x| self.normalize(*x)).collect()
//     }
//     pub fn denormalize(&self, normalized_value: f32) -> f32 {
//         if self.stddev == 0.0 {
//             panic!("Standard deviation is zero; denormalization undefined");
//         }
//         (normalized_value * self.stddev) + self.mean
//     }
//
//     pub fn from_values(data: &[f32]) -> Self {
//         if data.is_empty() {
//             return Self::default();
//         }
//         let mean = mean(data);
//         let stddev = stddev(data, mean);
//         let min = *data
//             .iter()
//             .min_by(|a, b| (**a).partial_cmp(*b).unwrap())
//             .unwrap();
//         let max = *data
//             .iter()
//             .max_by(|a, b| (**a).partial_cmp(*b).unwrap())
//             .unwrap();
//         Self {
//             mean,
//             stddev,
//             min,
//             max,
//         }
//     }
// }
//
// fn array_add<const N: usize>(a: &mut [usize; N], b: &[usize; N]) {
//     for i in 0..N {
//         a[i] += b[i];
//     }
// }

// pub fn gen_normalized_smf_stats() -> anyhow::Result<StatsConfig> {
//     let mut acc_stats = RawStats::default();
//     for entry in glob::glob("/shared/data/runescape/*.mid")? {
//         let path = entry?;
//         let bytes = std::fs::read(&path)?;
//         let smf = Smf::parse(&bytes)?;
//
//         let stats = smf_stats(&smf).unwrap();
//         array_add(&mut acc_stats.classes, &stats.classes);
//         acc_stats.metrical_timing.extend(stats.metrical_timing);
//         acc_stats.tempo.extend(stats.tempo);
//         acc_stats.delta.extend(stats.delta);
//         array_add(&mut acc_stats.channel, &stats.channel);
//
//         // instr already existing on the acc
//         for (instrument_index, instr_acc_stats) in acc_stats.non_drum_instr_stats.iter_mut() {
//             if let Some(instr_stats) = stats.non_drum_instr_stats.get(instrument_index) {
//                 instr_acc_stats.note.extend(&instr_stats.note);
//                 instr_acc_stats.tick.extend(&instr_stats.tick);
//                 instr_acc_stats.on_velocity.extend(&instr_stats.on_velocity);
//                 instr_acc_stats
//                     .off_velocity
//                     .extend(&instr_stats.off_velocity);
//             }
//         }
//         for (instrument_index, instr_acc_stats) in acc_stats.drum_instr_stats.iter_mut() {
//             if let Some(instr_stats) = stats.drum_instr_stats.get(instrument_index) {
//                 instr_acc_stats.note.extend(&instr_stats.note);
//                 instr_acc_stats.tick.extend(&instr_stats.tick);
//                 instr_acc_stats.on_velocity.extend(&instr_stats.on_velocity);
//                 instr_acc_stats
//                     .off_velocity
//                     .extend(&instr_stats.off_velocity);
//             }
//         }
//         // instr not already existing on the acc
//         for (instrument_index, instr_stats) in stats.non_drum_instr_stats.iter() {
//             if !acc_stats
//                 .non_drum_instr_stats
//                 .contains_key(instrument_index)
//             {
//                 acc_stats.non_drum_instr_stats.insert(
//                     instrument_index.clone(),
//                     IntrumentRawStats {
//                         tick: instr_stats.tick.clone(),
//                         note: instr_stats.note.clone(),
//                         duration: instr_stats.duration.clone(),
//                         on_velocity: instr_stats.on_velocity.clone(),
//                         off_velocity: instr_stats.off_velocity.clone(),
//                     },
//                 );
//             }
//         }
//         for (instrument_index, instr_stats) in stats.drum_instr_stats.iter() {
//             if !acc_stats.drum_instr_stats.contains_key(instrument_index) {
//                 acc_stats.drum_instr_stats.insert(
//                     instrument_index.clone(),
//                     IntrumentRawStats {
//                         tick: instr_stats.tick.clone(),
//                         note: instr_stats.note.clone(),
//                         duration: instr_stats.duration.clone(),
//                         on_velocity: instr_stats.on_velocity.clone(),
//                         off_velocity: instr_stats.off_velocity.clone(),
//                     },
//                 );
//             }
//         }
//
//         acc_stats.note.extend(stats.note);
//         acc_stats.duration.extend(stats.duration);
//         acc_stats.on_velocity.extend(stats.on_velocity);
//         acc_stats.off_velocity.extend(stats.off_velocity);
//         array_add(&mut acc_stats.channel_effects, &stats.channel_effects);
//         acc_stats
//             .channel_aftertouch
//             .extend(stats.channel_aftertouch);
//         acc_stats.pitch_bend.extend(stats.pitch_bend);
//         acc_stats.cc1_vibrato.extend(stats.cc1_vibrato);
//         acc_stats
//             .cc7_channel_volume
//             .extend(stats.cc7_channel_volume);
//         acc_stats.cc10_pan.extend(stats.cc10_pan);
//         acc_stats.cc91_reverb.extend(stats.cc91_reverb);
//         acc_stats.cc93_chorus.extend(stats.cc93_chorus);
//     }
//     let entropy_from_probs = |item_probs: &[f32]| -> f32 {
//         item_probs
//             .into_iter()
//             // element-wise entropy, i.e. element-wise expectation of the probability
//             .map(|prob| {
//                 if prob.is_zero() {
//                     0.
//                 } else {
//                     prob * f32::ln(*prob)
//                 }
//             })
//             .sum()
//     };
//     let entropy_from_count = |num_items: &[usize]| -> f32 {
//         let total: usize = num_items.iter().sum();
//         let item_probs: Vec<f32> = num_items
//             .into_iter()
//             // element-wise probability
//             .map(|num_item| *num_item as f32 / total as f32)
//             .collect();
//         entropy_from_probs(&item_probs)
//     };
//
//     // channel
//     let channel_total: usize = acc_stats.channel.iter().sum();
//     let channel_non_drum_average = acc_stats.channel[0] as f32 / (channel_total as f32 * 15.);
//     let mut channel_probs = vec![channel_non_drum_average; 15]; // non-drums
//     channel_probs.push(acc_stats.channel[1] as f32 / channel_total as f32); // drums
//
//     let mut instrument_index = vec![0; DRUM_PROGRAMS.len() + NON_DRUM_PROGRAMS.len()];
//     let mut non_drums = HashMap::new();
//     for (instr_index, instr_stats) in acc_stats.non_drum_instr_stats {
//         instrument_index[instr_index.0] += instr_stats.tick.len();
//         let mut curr_tick = instr_stats
//             .tick
//             .iter()
//             .cloned()
//             .next()
//             .unwrap_or(u28::new(0));
//         let deltas: Vec<f32> = instr_stats
//             .tick
//             .iter()
//             .map(|tick| {
//                 if *tick >= curr_tick {
//                     let delta = *tick - curr_tick;
//                     curr_tick = *tick;
//                     delta.as_int() as f32
//                 } else {
//                     // abs tick got reset, separated song
//                     curr_tick = *tick;
//                     // assumes first tick to be at zero delta
//                     0.
//                 }
//             })
//             .collect();
//         {
//             let mut sort_deltas: Vec<f32> =
//                 deltas.iter().filter(|d| !d.is_zero()).cloned().collect();
//             sort_deltas.sort_by(|a, b| a.partial_cmp(&b).unwrap());
//             if sort_deltas.len() < 4 {
//                 log::info!("non_drum instr: {}, {sort_deltas:?}", instr_index.0,);
//             } else {
//                 log::info!(
//                     "non_drum instr: {}, min deltas (non-zero): {:?}, max deltas (non-zero): {:?}",
//                     instr_index.0,
//                     &sort_deltas[0..3],
//                     &sort_deltas[sort_deltas.len() - 3..]
//                 );
//             }
//         }
//         non_drums.insert(
//             instr_index,
//             InstrumentStatsConfig {
//                 delta: ZScore::from_values(&deltas),
//                 note: ZScore::from_values(&instr_stats.note),
//                 duration: ZScore::from_values(&instr_stats.duration),
//                 on_velocity: ZScore::from_values(&instr_stats.on_velocity),
//                 off_velocity: ZScore::from_values(&instr_stats.off_velocity),
//             },
//         );
//     }
//     let mut drums = HashMap::new();
//     for (instr_index, instr_stats) in acc_stats.drum_instr_stats {
//         instrument_index[instr_index.0] += instr_stats.tick.len();
//         let mut curr_tick = instr_stats
//             .tick
//             .iter()
//             .cloned()
//             .next()
//             .unwrap_or(u28::new(0));
//         let deltas: Vec<f32> = instr_stats
//             .tick
//             .iter()
//             .map(|tick| {
//                 if *tick >= curr_tick {
//                     let delta = *tick - curr_tick;
//                     curr_tick = *tick;
//                     delta.as_int() as f32
//                 } else {
//                     // abs tick got reset, separated song
//                     curr_tick = *tick;
//                     // assumes first tick to be at zero delta
//                     0.
//                 }
//             })
//             .collect();
//         {
//             let mut sort_deltas: Vec<f32> =
//                 deltas.iter().filter(|d| !d.is_zero()).cloned().collect();
//             sort_deltas.sort_by(|a, b| a.partial_cmp(&b).unwrap());
//             if sort_deltas.len() < 4 {
//                 log::info!("drum instr: {}, {sort_deltas:?}", instr_index.0,);
//             } else {
//                 log::info!(
//                     "drum instr: {}, min deltas (non-zero): {:?}, max deltas (non-zero): {:?}",
//                     instr_index.0,
//                     &sort_deltas[0..3],
//                     &sort_deltas[sort_deltas.len() - 3..]
//                 );
//             }
//         }
//         drums.insert(
//             instr_index,
//             InstrumentStatsConfig {
//                 delta: ZScore::from_values(&deltas),
//                 note: ZScore::from_values(&instr_stats.note),
//                 duration: ZScore::from_values(&instr_stats.duration),
//                 on_velocity: ZScore::from_values(&instr_stats.on_velocity),
//                 off_velocity: ZScore::from_values(&instr_stats.off_velocity),
//             },
//         );
//     }
//
//     let inverse_tempo: Vec<f32> = acc_stats.tempo.iter().map(|t| 60_000_000. / *t).collect();
//     let inverse_tempo = ZScore::from_values(&inverse_tempo);
//     log::info!("inverse_tempo stats (bpm): {inverse_tempo:?}");
//
//     Ok(StatsConfig {
//         classes: -entropy_from_count(&acc_stats.classes),
//         metrical_timing: ZScore::from_values(&acc_stats.metrical_timing),
//         tempo: ZScore::from_values(&acc_stats.tempo),
//         delta: ZScore::from_values(&acc_stats.delta),
//         channels: -entropy_from_probs(&channel_probs),
//         non_drum_instr_stats: non_drums,
//         drum_instr_stats: drums,
//         instrument_index: -entropy_from_count(&instrument_index),
//         note: ZScore::from_values(&acc_stats.note),
//         duration: ZScore::from_values(&acc_stats.duration),
//         on_velocity: ZScore::from_values(&acc_stats.on_velocity),
//         off_velocity: ZScore::from_values(&acc_stats.off_velocity),
//         channel_effects: -entropy_from_count(&acc_stats.channel_effects),
//         channel_aftertouch: ZScore::from_values(&acc_stats.channel_aftertouch),
//         pitch_bend: ZScore::from_values(&acc_stats.pitch_bend),
//         cc1_vibrato: ZScore::from_values(&acc_stats.cc1_vibrato),
//         cc7_channel_volume: ZScore::from_values(&acc_stats.cc7_channel_volume),
//         cc10_pan: ZScore::from_values(&acc_stats.cc10_pan),
//         cc91_reverb: ZScore::from_values(&acc_stats.cc91_reverb),
//         cc93_chorus: ZScore::from_values(&acc_stats.cc93_chorus),
//     })
// }

// pub fn smf_stats<'a>(smf: &Smf<'a>) -> anyhow::Result<RawStats> {
//     let mut stats = RawStats::default();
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
//     // note: information that gets normalized by this default stats are not really used for anything
//     let default_stats = StatsConfig::default();
//     assert_ne!(default_stats.cc10_pan.stddev, 0.);
//
//     // midi data and absolute tick
//     let mut midi_data: Vec<MidiTickerData> = vec![];
//
//     // vec of (instrument groups, instrument sub index)
//     let mut channel_instruments: Vec<Option<InstrumentIndex>> = vec![None; 16];
//     let () = reset_current_tempo(&mut last_tempo_index, &mut current_tempo, &track0_tempos);
//     let mut current_tick = u28::new(0);
//     let mut prev_tick;
//     assert!(merged_events.len() > 0);
//     let last_event_index = merged_events.len() - 1;
//     // log::info!("starting ordered events");
//     let mut active_notes: HashMap<(u4, u7), usize> = HashMap::new();
//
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
//                 match message {
//                     midly::MidiMessage::NoteOff { key, vel } => {
//                         // note: this is not considered a new event, but changes a previously defined one.
//                         if let Some(note_event_index) = active_notes.get(&(channel, key)) {
//                             let note = midi_data.get(*note_event_index).unwrap();
//                             let note_duration = current_tick - note.tick_after_delta;
//                             stats.duration.push(note_duration.as_int() as f32);
//                             stats.off_velocity.push(vel.as_int() as f32);
//
//                             let instrument_index = channel_instruments
//                                 .get(channel.as_int() as usize)
//                                 .cloned()
//                                 .unwrap() // channel selection should always be valid
//                                 .unwrap(); // an instrument should always be configured for it
//
//                             let instr_stats = if channel == 9 {
//                                 stats.drum_instr_stats.get_mut(&instrument_index).unwrap()
//                             } else {
//                                 stats
//                                     .non_drum_instr_stats
//                                     .get_mut(&instrument_index)
//                                     .unwrap()
//                             };
//                             instr_stats.duration.push(note_duration.as_int() as f32);
//                             instr_stats.off_velocity.push(vel.as_int() as f32);
//                         } else {
//                             // ignore a note-off from a note that wasn't open
//                         }
//                         active_notes.remove(&(channel, key));
//                         continue; // skip timings
//                     }
//                     midly::MidiMessage::NoteOn { key, vel } => {
//                         // note: this is a new event that encompasses of an instrument and note.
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
//                                     stats
//                                         .drum_instr_stats
//                                         .insert(instrument_index.clone(), Default::default());
//                                     instrument_index
//                                 } else {
//                                     let instrument_index =
//                                         InstrumentIndex::from_non_drum_program(u7::new(NON_DRUM_PROGRAMS[0]));
//                                     log::warn!("default instrument set to {instrument_index:?}");
//                                     stats
//                                         .non_drum_instr_stats
//                                         .insert(instrument_index.clone(), Default::default());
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
//                                 let note = midi_data.get(*note_event_index).unwrap();
//                                 let note_duration = current_tick - note.tick_after_delta;
//                                 stats.duration.push(note_duration.as_int() as f32);
//                                 stats.off_velocity.push(vel.as_int() as f32);
//
//                                 let instr_stats = if channel == 9 {
//                                     stats.drum_instr_stats.get_mut(&instrument_index).unwrap()
//                                 } else {
//                                     stats
//                                         .non_drum_instr_stats
//                                         .get_mut(&instrument_index)
//                                         .unwrap()
//                                 };
//                                 instr_stats.duration.push(note_duration.as_int() as f32);
//                                 instr_stats.off_velocity.push(vel.as_int() as f32);
//                             } else {
//                                 // ignore a note-off from a note that wasn't open
//                                 continue; // skip timings
//                             }
//                             active_notes.remove(&(channel, key));
//                             // skip timings
//                             continue;
//                         } else {
//                             // actual note-on
//                             stats.classes[1] += 1; // it's a new note
//                             if instrument_index.is_drum() {
//                                 stats.channel[1] += 1; // drums
//                             } else {
//                                 stats.channel[0] += 1; // non-drums
//                             };
//
//                             let instr_stats = if channel == 9 {
//                                 stats.drum_instr_stats.get_mut(&instrument_index).unwrap()
//                             } else {
//                                 stats
//                                     .non_drum_instr_stats
//                                     .get_mut(&instrument_index)
//                                     .unwrap()
//                             };
//
//                             stats.note.push(key.as_int() as f32);
//                             stats.on_velocity.push(vel.as_int() as f32);
//                             instr_stats.note.push(key.as_int() as f32);
//                             instr_stats.on_velocity.push(vel.as_int() as f32);
//
//                             let previous_note_event_index: Option<usize> =
//                                 active_notes.insert((channel, key), event_index);
//                             if let Some(previous_note_event_index) = previous_note_event_index {
//                                 // only drums can have open-ended note-on
//                                 if channel != 9 {
//                                     // the previous non-drum note should be closed before the start of the
//                                     // new note
//                                     let prev_note =
//                                         midi_data.get(previous_note_event_index).unwrap();
//                                     let prev_note_duration =
//                                         current_tick - prev_note.tick_after_delta;
//                                     stats.duration.push(prev_note_duration.as_int() as f32);
//                                     stats.off_velocity.push(0.);
//
//                                     // instr_stats is already correct (non-drum)
//                                     instr_stats
//                                         .duration
//                                         .push(prev_note_duration.as_int() as f32);
//                                     instr_stats.off_velocity.push(0.);
//                                 }
//                             }
//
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
//                                     &default_stats,
//                                 ));
//                                 stats.metrical_timing.push(metrical_timing.as_int() as f32);
//                                 stats.tempo.push(current_tempo.as_int() as f32);
//                                 stats.delta.push(actual_delta.as_int() as f32);
//                                 instr_stats.tick.push(current_tick);
//                                 continue;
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
//                                     &default_stats,
//                                 ));
//                                 stats.metrical_timing.push(metrical_timing.as_int() as f32);
//                                 stats.tempo.push(current_tempo.as_int() as f32);
//                                 stats.delta.push(actual_delta.as_int() as f32);
//                                 instr_stats.tick.push(current_tick);
//                                 continue;
//                             }
//                         }
//                     }
//                     midly::MidiMessage::Controller { controller, value } => {
//                         match controller.as_int() {
//                             // Vibrato (Modulation Wheel)
//                             1 => {
//                                 stats.classes[2] += 1; // effect
//                                 stats.channel_effects[2] += 1;
//                                 stats.cc1_vibrato.push(value.as_int() as f32);
//                                 midi_data.push(MidiTickerData::from_cc1_vibrato(
//                                     metrical_timing,
//                                     current_tempo,
//                                     actual_delta,
//                                     current_tick,
//                                     channel,
//                                     value,
//                                     &default_stats,
//                                 ));
//                                 stats.metrical_timing.push(metrical_timing.as_int() as f32);
//                                 stats.tempo.push(current_tempo.as_int() as f32);
//                                 stats.delta.push(actual_delta.as_int() as f32);
//                                 continue;
//                             }
//                             // Channel volume
//                             7 => {
//                                 stats.classes[2] += 1; // effect
//                                 stats.channel_effects[3] += 1;
//                                 stats.cc7_channel_volume.push(value.as_int() as f32);
//                                 midi_data.push(MidiTickerData::from_cc7_channel_volume(
//                                     metrical_timing,
//                                     current_tempo,
//                                     actual_delta,
//                                     current_tick,
//                                     channel,
//                                     value,
//                                     &default_stats,
//                                 ));
//                                 stats.metrical_timing.push(metrical_timing.as_int() as f32);
//                                 stats.tempo.push(current_tempo.as_int() as f32);
//                                 stats.delta.push(actual_delta.as_int() as f32);
//                                 continue;
//                             }
//                             // Pan
//                             10 => {
//                                 stats.classes[2] += 1; // effect
//                                 stats.channel_effects[4] += 1;
//                                 stats.cc10_pan.push(value.as_int() as f32);
//                                 midi_data.push(MidiTickerData::from_cc10_pan(
//                                     metrical_timing,
//                                     current_tempo,
//                                     actual_delta,
//                                     current_tick,
//                                     channel,
//                                     value,
//                                     &default_stats,
//                                 ));
//                                 stats.metrical_timing.push(metrical_timing.as_int() as f32);
//                                 stats.tempo.push(current_tempo.as_int() as f32);
//                                 stats.delta.push(actual_delta.as_int() as f32);
//                                 continue;
//                             }
//                             // Reverb (Effects 1 Depth)
//                             91 => {
//                                 stats.classes[2] += 1; // effect
//                                 stats.channel_effects[5] += 1;
//                                 stats.cc91_reverb.push(value.as_int() as f32);
//                                 midi_data.push(MidiTickerData::from_cc91_reverb(
//                                     metrical_timing,
//                                     current_tempo,
//                                     actual_delta,
//                                     current_tick,
//                                     channel,
//                                     value,
//                                     &default_stats,
//                                 ));
//                                 stats.metrical_timing.push(metrical_timing.as_int() as f32);
//                                 stats.tempo.push(current_tempo.as_int() as f32);
//                                 stats.delta.push(actual_delta.as_int() as f32);
//                                 continue;
//                             }
//                             // Chorus (Effects 3 Depth)
//                             93 => {
//                                 stats.classes[2] += 1; // effect
//                                 stats.delta.push(actual_delta.as_int() as f32);
//                                 stats.channel_effects[6] += 1;
//                                 stats.cc93_chorus.push(value.as_int() as f32);
//                                 midi_data.push(MidiTickerData::from_cc93_chorus(
//                                     metrical_timing,
//                                     current_tempo,
//                                     actual_delta,
//                                     current_tick,
//                                     channel,
//                                     value,
//                                     &default_stats,
//                                 ));
//                                 stats.metrical_timing.push(metrical_timing.as_int() as f32);
//                                 stats.tempo.push(current_tempo.as_int() as f32);
//                                 stats.delta.push(actual_delta.as_int() as f32);
//                                 continue;
//                             }
//                             // ignore
//                             _ => {
//                                 continue; // skip timings
//                             }
//                         };
//                     }
//                     midly::MidiMessage::ProgramChange { program } => {
//                         let instrument_index: InstrumentIndex = if channel == 9 {
//                             let instrument_index = InstrumentIndex::from_drum_program(program);
//                             stats
//                                 .drum_instr_stats
//                                 .insert(instrument_index.clone(), Default::default());
//                             instrument_index
//                         } else {
//                             let instrument_index = InstrumentIndex::from_non_drum_program(program);
//                             stats
//                                 .non_drum_instr_stats
//                                 .insert(instrument_index.clone(), Default::default());
//                             instrument_index
//                         };
//                         channel_instruments[channel.as_int() as usize] = Some(instrument_index);
//                         continue; // skip timings
//                     }
//                     midly::MidiMessage::ChannelAftertouch { vel } => {
//                         stats.classes[2] += 1; // effect
//                         stats.channel_effects[0] += 1;
//                         stats.channel_aftertouch.push(vel.as_int() as f32);
//                         midi_data.push(MidiTickerData::from_channel_aftertouch(
//                             metrical_timing,
//                             current_tempo,
//                             actual_delta,
//                             current_tick,
//                             channel,
//                             vel,
//                             &default_stats,
//                         ));
//                         stats.metrical_timing.push(metrical_timing.as_int() as f32);
//                         stats.tempo.push(current_tempo.as_int() as f32);
//                         stats.delta.push(actual_delta.as_int() as f32);
//                         continue;
//                     }
//                     midly::MidiMessage::PitchBend { bend } => {
//                         stats.classes[2] += 1; // effect
//                         stats.channel_effects[1] += 1;
//                         stats.pitch_bend.push(bend.0.as_int() as f32);
//                         midi_data.push(MidiTickerData::from_channel_pitch_bend(
//                             metrical_timing,
//                             current_tempo,
//                             actual_delta,
//                             current_tick,
//                             channel,
//                             bend.0,
//                             &default_stats,
//                         ));
//                         stats.metrical_timing.push(metrical_timing.as_int() as f32);
//                         stats.tempo.push(current_tempo.as_int() as f32);
//                         stats.delta.push(actual_delta.as_int() as f32);
//                         continue;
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
//                     stats.classes[0] += 1; // end-of-track
//                     if e == last_event_index {
//                         midi_data.push(MidiTickerData::from_end_of_track(
//                             metrical_timing,
//                             current_tempo,
//                             actual_delta,
//                             current_tick,
//                             &default_stats,
//                         ));
//                     }
//                     stats.metrical_timing.push(metrical_timing.as_int() as f32);
//                     stats.tempo.push(current_tempo.as_int() as f32);
//                     stats.delta.push(actual_delta.as_int() as f32);
//                     continue;
//                 }
//                 //
//                 // ignored meta messages
//                 //
//                 midly::MetaMessage::TrackNumber(_) => continue,
//                 midly::MetaMessage::Text(_items) => continue,
//                 midly::MetaMessage::Copyright(_items) => continue,
//                 midly::MetaMessage::TrackName(_items) => continue,
//                 midly::MetaMessage::InstrumentName(_items) => continue,
//                 midly::MetaMessage::Marker(_items) => continue,
//                 midly::MetaMessage::Tempo(_u24) => continue,
//                 midly::MetaMessage::TimeSignature(_, _, _, _) => continue,
//                 midly::MetaMessage::KeySignature(_, _) => continue,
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
//     Ok(stats)
// }
