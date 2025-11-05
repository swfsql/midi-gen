use crate::model::InnerConfig;
use burn::prelude::*;
use burn_mamba::mamba2_block::Mamba2BlockCache;

// pub struct MidiDataset {
//     pub dataset: MappedDataset,
// }

// impl MidiDataset {
//     pub fn try_new(stats: &StatsConfig, early_output_config: &InnerConfig, seed: u64) -> anyhow::Result<Self> {
//         let mut dataset = vec![];
//         for entry in glob::glob("/shared/data/runescape/*.mid")? {
//             let pre_output_config = early_output_config.clone();
//
//             let path = entry?;
//             let filename = path.file_name().unwrap().to_string_lossy();
//             let bytes = std::fs::read(&path)?;
//             let smf = Smf::parse(&bytes)?;
//
//             let midi_data = crate::ticker_data::smf::smf_to_ticker_data(&smf, stats);
//             let single_midi_file = SingleMidiFile {
//                 filename: filename.to_string(),
//                 midi_data,
//                 early_output_config: pre_output_config,
//             };
//             dataset.push(single_midi_file)
//         }
//         let dataset = InMemDataset::new(dataset);
//         let dataset = ShuffledDataset::new(dataset, seed);
//         Ok(MidiDataset { dataset: dataset })
//     }
// }

// impl Dataset<SingleMidiFile> for MidiDataset {
//     fn get(&self, index: usize) -> Option<SingleMidiFile> {
//         self.dataset.get(index)
//     }
//
//     fn len(&self) -> usize {
//         self.dataset.len()
//     }
// }

// type MappedDataset = ShuffledDataset<InMemDataset<SingleMidiFile>, SingleMidiFile>;

#[derive(Clone, Debug)]
pub struct SingleMidiFileToDelete {
    pub filename: String,
    /// Length is the sequence length.
    // pub midi_data: Vec<MidiTickerData>,
    pub early_output_config: InnerConfig,
}

// impl Default for SingleMidiFile {
//     fn default() -> Self {
//         Self {
//             filename: "".into(),
//             midi_data: Vec::new(),
//             early_output_config: InnerConfig::new(),
//         }
//     }
// }

#[derive(Clone, Debug)]
pub struct MidiFileBatch<B: Backend> {
    /// dims = `[batch_size, sequence, io_channels]`.
    pub inputs: Tensor<B, 3>,
    pub early_output_config: InnerConfig,
    /// dims = `[batch_size, sequence, io_channels]`.
    pub loss_mask: Tensor<B, 3>,
    pub caches: Option<Vec<Mamba2BlockCache<B>>>,
}
