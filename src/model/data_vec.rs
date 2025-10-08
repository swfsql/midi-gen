use crate::MidiTickerData;
use crate::model::PreOutputConfig;
use crate::model::data::SingleMidiFile;
use crate::ticker_data::stats::StatsConfig;
use midly::Smf;

#[derive(Clone, Debug, Default)]
pub struct MidiFile {
    pub filename: String,
    /// MidiTickerData length.
    pub len: usize,
    // This is kept as a non-tensor because it's still unknown whether this will be used for inference or training.
    pub midi: SingleMidiFile,
}

#[derive(Clone, Debug, Default)]
pub struct MidiFiles {
    pub midis: Vec<MidiFile>,
}

impl MidiFiles {
    pub fn try_new(stats: &StatsConfig, pre_output_config: PreOutputConfig) -> crate::Result<Self> {
        let mut midis = vec![];
        for entry in glob::glob("/shared/data/runescape/*.mid")? {
            let pre_output_config = pre_output_config.clone();
            // f += 1;

            let path = entry?;
            let filename = path.file_name().unwrap().to_string_lossy();
            let bytes = std::fs::read(&path)?;
            let smf = Smf::parse(&bytes)?;

            let midi_data: Vec<MidiTickerData> =
                crate::ticker_data::smf::smf_to_ticker_data(&smf, stats);
            let single_midi_file = SingleMidiFile {
                midi_data,
                pre_output_config,
            };
            let midi = MidiFile {
                filename: filename.into(),
                len: single_midi_file.midi_data.len(),
                midi: single_midi_file,
            };

            midis.push(midi)
        }
        Ok(MidiFiles { midis })
    }

    pub async fn async_try_new(
        stats: &StatsConfig,
        pre_output_config: PreOutputConfig,
    ) -> crate::Result<Self> {
        let mut midis = vec![];
        for entry in glob::glob("/shared/data/runescape/*.mid")? {
            let pre_output_config = pre_output_config.clone();

            let path = entry?;
            let filename = path.file_name().unwrap().to_string_lossy();
            let bytes = tokio::fs::read(&path).await?;
            let smf = Smf::parse(&bytes)?;

            let midi_data: Vec<MidiTickerData> =
                crate::ticker_data::smf::smf_to_ticker_data(&smf, stats);
            let single_midi_file = SingleMidiFile {
                midi_data,
                pre_output_config,
            };
            let midi = MidiFile {
                filename: filename.into(),
                len: single_midi_file.midi_data.len(),
                midi: single_midi_file,
            };

            midis.push(midi)
        }
        Ok(MidiFiles { midis })
    }
}
