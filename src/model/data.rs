use crate::MidiTickerData;
use crate::model::PreOutputConfig;
use crate::ticker_data::stats::StatsConfig;
use burn::data::dataset::transform::ShuffledDataset;
use burn::data::dataset::{Dataset, InMemDataset};
use burn::prelude::*;
use burn_mamba::mamba2_block::Mamba2BlockCache;
use midly::Smf;
use soundfont::SoundFont2;

pub struct MidiDataset {
    pub dataset: MappedDataset,
}

impl MidiDataset {
    pub fn try_new(sf2: &SoundFont2, stats: &StatsConfig, seed: u64) -> anyhow::Result<Self> {
        let pre_output_config = PreOutputConfig::new();
        let mut dataset = vec![];
        for entry in glob::glob("/shared/data/runescape/*.mid")? {
            let pre_output_config = pre_output_config.clone();
            // f += 1;

            let path = entry?;
            // let filename = path.file_name().unwrap().to_string_lossy();
            let bytes = std::fs::read(&path)?;
            let smf = Smf::parse(&bytes)?;

            let midi_data = crate::ticker_data::smf::smf_to_ticker_data(&sf2, &smf, stats)?;
            let single_midi_file = SingleMidiFile {
                midi_data,
                pre_output_config,
            };
            dataset.push(single_midi_file)
        }
        let dataset = InMemDataset::new(dataset);
        let dataset = ShuffledDataset::new(dataset, seed);
        Ok(MidiDataset { dataset: dataset })
    }
}

impl Dataset<SingleMidiFile> for MidiDataset {
    fn get(&self, index: usize) -> Option<SingleMidiFile> {
        self.dataset.get(index)
    }

    fn len(&self) -> usize {
        self.dataset.len()
    }
}

type MappedDataset = ShuffledDataset<InMemDataset<SingleMidiFile>, SingleMidiFile>;

#[derive(Clone, Debug)]
pub struct SingleMidiFile {
    /// Length is the sequence length.
    pub midi_data: Vec<MidiTickerData>,
    pub pre_output_config: PreOutputConfig,
}

impl Default for SingleMidiFile {
    fn default() -> Self {
        Self {
            midi_data: Vec::new(),
            pre_output_config: PreOutputConfig::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct MidiFileBatch<B: Backend> {
    /// dims = [batch_size, sequence, io_channels].
    pub inputs: Tensor<B, 3>,
    pub pre_output_config: PreOutputConfig,
    /// dims = [batch_size, sequence, io_channels].
    pub loss_mask: Tensor<B, 3>,
    pub caches: Option<Vec<Mamba2BlockCache<B>>>,
}
