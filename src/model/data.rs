use burn::data::dataloader::batcher::Batcher;
// use burn::data::dataloader::batcher::Batcher;
use crate::midi_data::INPUT_PROJECTION;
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

pub struct MidiDataset {
    pub dataset: MappedDataset,
}

impl MidiDataset {
    pub fn try_new(sf2: &SoundFont2, seed: u64) -> anyhow::Result<Self> {
        let pre_output_config = PreOutputConfig::new();
        let mut dataset = vec![];
        for entry in glob::glob("/shared/data/runescape/*.mid")? {
            let pre_output_config = pre_output_config.clone();
            // f += 1;

            let path = entry?;
            // let filename = path.file_name().unwrap().to_string_lossy();
            let bytes = std::fs::read(&path)?;
            let smf = Smf::parse(&bytes)?;

            let midi_data = crate::gen_data(&sf2, &smf)?;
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

#[derive(Clone)]
pub struct MidiFileBatcher<B: Backend> {
    device: B::Device,
}

impl<B: Backend> MidiFileBatcher<B> {
    pub fn new(device: B::Device) -> Self {
        Self { device }
    }
}

impl<B: Backend> Batcher<B, SingleMidiFile, MidiFileBatch<B>> for MidiFileBatcher<B> {
    fn batch(&self, items: Vec<SingleMidiFile>, device: &B::Device) -> MidiFileBatch<B> {
        assert!(items.len() > 0);
        let first_len = items[0].midi_data.len();

        if items.len() == 1 {
            let item = &items[0];
            let (inputs, loss_mask): (Vec<_>, Vec<_>) = item
                .midi_data
                .iter()
                .map(|data| data.to_tensor::<B>(device))
                .unzip();
            let inputs = Tensor::stack::<2>(inputs, 0);
            assert_eq!([first_len, INPUT_PROJECTION], inputs.dims());
            let loss_mask = Tensor::stack::<2>(loss_mask, 0);
            assert_eq!([first_len, INPUT_PROJECTION], loss_mask.dims());

            MidiFileBatch {
                inputs: inputs.unsqueeze_dim(0),
                pre_output_config: item.pre_output_config.clone(),
                loss_mask: loss_mask.unsqueeze_dim(0),
                caches: None,
            }
        } else if items
            .iter()
            .map(|item| item.midi_data.len())
            .all(|len| len == first_len)
        {
            // more than one and all have the same sequence length
            todo!()
        } else {
            // more than one and not all have the same sequence length
            todo!()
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
