use burn::data::dataloader::batcher::Batcher;
// use burn::data::dataloader::batcher::Batcher;
use crate::midi_data::INPUT_PROJECTION;
use crate::model::data::SingleMidiFile;
use burn::data::dataset::transform::{
    Mapper, MapperDataset, PartialDataset, ShuffledDataset, WindowsDataset,
};
use burn::data::dataset::{Dataset, InMemDataset};
use burn::prelude::*;
use burn_mamba::mamba2_block::Mamba2BlockCache;
use log::info;
use midly::Smf;
use soundfont::SoundFont2;

use crate::MidiTickerData;
use crate::model::PreOutputConfig;
// use mini_ascii::{MiniAscii, byte_oriented::ByteOriented};
// use unicode_normalization::UnicodeNormalization;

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
    pub fn try_new(sf2: &SoundFont2) -> anyhow::Result<Self> {
        let pre_output_config = PreOutputConfig::new();
        let mut midis = vec![];
        for entry in glob::glob("/shared/data/runescape/*.mid")? {
            let pre_output_config = pre_output_config.clone();
            // f += 1;

            let path = entry?;
            let filename = path.file_name().unwrap().to_string_lossy();
            let bytes = std::fs::read(&path)?;
            let smf = Smf::parse(&bytes)?;

            let midi_data: Vec<MidiTickerData> = crate::gen_data(&sf2, &smf)?;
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
