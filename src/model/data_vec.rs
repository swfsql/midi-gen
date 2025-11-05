// #[derive(Clone, Debug, Default)]
// pub struct MidiFile {
//     // pub filename: String,
//     /// MidiTickerData length.
//     pub len: usize,
//     // This is kept as a non-tensor because it's still unknown whether this will be used for inference or training.
//     pub midi: SingleMidiFile,
// }

// #[derive(Clone, Debug, Default)]
// pub struct MidiFiles {
//     pub midis: Vec<MidiFile>,
// }

// impl MidiFiles {
//     pub fn try_new(stats: &StatsConfig, early_output_config: InnerConfig) -> crate::Result<Self> {
//         let mut midis = vec![];
//         for entry in glob::glob("/shared/data/runescape/*.mid")? {
//             let pre_output_config = early_output_config.clone();
//             // f += 1;
//
//             let path = entry?;
//             let filename = path.file_name().unwrap().to_string_lossy();
//             let bytes = std::fs::read(&path)?;
//             let smf = Smf::parse(&bytes)?;
//
//             let midi_data: Vec<MidiTickerData> =
//                 crate::ticker_data::smf::smf_to_ticker_data(&smf, stats);
//             let single_midi_file = SingleMidiFile {
//                 filename: filename.into(),
//                 midi_data,
//                 early_output_config: pre_output_config,
//             };
//             let midi = MidiFile {
//                 len: single_midi_file.midi_data.len(),
//                 midi: single_midi_file,
//             };
//
//             midis.push(midi)
//         }
//         Ok(MidiFiles { midis })
//     }
//
//     pub async fn async_try_new(
//         stats: &StatsConfig,
//         early_output_config: InnerConfig,
//     ) -> crate::Result<Self> {
//         let mut midis = vec![];
//         for entry in glob::glob(crate::MIDI_FILES_PATTERN)? {
//             let pre_output_config = early_output_config.clone();
//
//             let path = entry?;
//             let filename = path.file_name().unwrap().to_string_lossy();
//             let bytes = tokio::fs::read(&path).await?;
//             let smf = Smf::parse(&bytes)?;
//
//             let midi_data: Vec<MidiTickerData> =
//                 crate::ticker_data::smf::smf_to_ticker_data(&smf, stats);
//             let single_midi_file = SingleMidiFile {
//                 filename: filename.into(),
//                 midi_data,
//                 early_output_config: pre_output_config,
//             };
//             let midi = MidiFile {
//                 len: single_midi_file.midi_data.len(),
//                 midi: single_midi_file,
//             };
//
//             midis.push(midi)
//         }
//         Ok(MidiFiles { midis })
//     }
// }
