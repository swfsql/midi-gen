use crate::MidiTickerData;
use crate::midi_data::INPUT_PROJECTION;
use crate::model::data::{MidiDataset, MidiFileBatcher, SingleMidiFile};
use crate::model::data_vec::MidiFiles;
use crate::model::{ModelConfig, PreOutputConfig};
use burn::data::dataloader::DataLoaderBuilder;
use burn::module::AutodiffModule;
use burn::optim::{AdamConfig, Optimizer};
use burn::prelude::*;
use burn::record::CompactRecorder;
use burn::tensor::backend::AutodiffBackend;
use burn::train::LearnerBuilder;
use burn::train::metric::{AccuracyMetric, LossMetric};
use log::{debug, info};
// use mini_ascii::MiniAscii;
use burn_mamba::mamba2_block::Mamba2BlockCache;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::path::{Path, PathBuf};

#[derive(Config, Debug)]
pub struct TrainingConfig {
    pub model: ModelConfig,
    pub optimizer: AdamConfig,
    #[config(default = 2)]
    pub num_epochs: usize,
    #[config(default = 32)]
    pub batch_size: usize,
    #[config(default = 128)]
    pub max_seq_len: usize,
    #[config(default = 32)]
    pub chunk_size: usize,
    #[config(default = 1)]
    pub num_workers: usize,
    #[config(default = 0)]
    pub seed: u64,
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,
}

const ARTIFACT_DIR: &str = "/shared/artifacts";
pub fn get_sub_dir(sub_dir: &str) -> PathBuf {
    let parent = PathBuf::from(ARTIFACT_DIR);
    let sub_dir = parent.join(sub_dir);
    // let sub_dir = sub_dir.canonicalize().unwrap();
    assert_eq!(
        parent,
        sub_dir.parent().unwrap(),
        "{parent:?} not a parent of {:?}",
        sub_dir
    );
    sub_dir
}

// Remove existing artifacts before to get an accurate learner summary
pub fn create_artifact_sub_dir(artifact_sub_dir: &Path) {
    let parent = PathBuf::from(ARTIFACT_DIR);
    assert_eq!(parent, artifact_sub_dir.parent().unwrap());
    info!(
        "cleaning/creating artifact directory {}/*",
        artifact_sub_dir.to_string_lossy()
    );
    std::fs::remove_dir_all(&artifact_sub_dir).ok();
    std::fs::create_dir_all(&artifact_sub_dir).ok();
}

const LOAD_FILE: bool = true;
pub fn train<AutoB: AutodiffBackend>(sub_dir: &str, config: TrainingConfig) -> anyhow::Result<()> {
    // tries to check the base artifact dir is correct
    let artifact_sub_dir = get_sub_dir(sub_dir);
    #[allow(unused_variables)]
    let sub_dir = ();

    if !LOAD_FILE {
        let () = create_artifact_sub_dir(&artifact_sub_dir);
    }
    let () = config
        .save(artifact_sub_dir.join("config.json"))
        .expect("Config should be saved successfully");

    let train_device: <AutoB as Backend>::Device = Default::default();
    let () = AutoB::seed(&train_device, config.seed);
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);

    let mut sf = std::fs::read("/shared/data/soundfont/Older RuneScape.sf2")?;
    let mut cursor = std::io::Cursor::new(sf);
    let sf2 = soundfont::SoundFont2::load(&mut cursor)?;

    let global_pre_output_config = PreOutputConfig::new();

    let midi_files = MidiFiles::try_new(&sf2)?;
    let midis_len = midi_files.midis.len();

    let batcher_train = MidiFileBatcher::<AutoB>::new(train_device.clone());
    // let batcher_valid = MidiFileBatcher::<B::InnerBackend>::new(sevice.clone());

    // let dataset_type = crate::data::DatasetTypeConfig::new(0.8, 0.1, 0.1);
    let dataloader_train = DataLoaderBuilder::new(batcher_train)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(MidiDataset::try_new(&sf2, config.seed)?);
    // let dataloader_val = DataLoaderBuilder::new(batcher_valid)
    //     .batch_size(config.batch_size)
    //     .shuffle(config.seed)
    //     .num_workers(config.num_workers)
    //     .build(MidiDataset::try_new(&sf2, config.seed).unwrap());

    let mut model = config.model.init::<AutoB>(&train_device);
    if LOAD_FILE {
        model = model.load_file(
            artifact_sub_dir.join(&format!("model-init")),
            &CompactRecorder::new(),
            &train_device,
        )
        .expect("Model should be loaded successfully");
        info!("model-init loaded");
    }

    let mut optim = config.optimizer.init();

    let mut total_batch_iterations = 0;

    info!("started training");
    // Iterate over our training and validation loop for X epochs.
    for epoch in 1..config.num_epochs + 1 {
        debug!("e: {epoch}; start");
        if total_batch_iterations == 0 && !LOAD_FILE {
            info!("e: {epoch}; saving checkpoint (total it: {total_batch_iterations})");
            model
                .clone()
                .save_file(
                    artifact_sub_dir.join(&format!("model-init")),
                    &CompactRecorder::new(),
                )
                .expect("Trained model should be saved successfully");
            info!("e: {epoch}; checkpoint saved");
        }

        debug!("e: {epoch}; creating RAM MIDI data");

        // each midi lane has a concatenated sequence of midis
        let mut midi_lanes = vec![SingleMidiFile::default(); config.batch_size];

        // lanes_len: (len, index)
        let mut lanes_len: Vec<(usize, usize)> = (0..config.batch_size).map(|i| (0, i)).collect();
        let midis_shuffle = {
            use rand::seq::SliceRandom;
            let mut indexes: Vec<usize> = (0..midis_len).collect();
            let () = indexes.shuffle(&mut rng);
            indexes
        };

        // fill the lanes with concat midi data (best-effort balancing)
        for midi_index in midis_shuffle {
            lanes_len.sort_unstable();
            let lane_index = lanes_len[0].1;
            let midi = &midi_files.midis[midi_index];
            let lane = &mut midi_lanes[lane_index];
            assert_eq!(lane.pre_output_config, midi.midi.pre_output_config);
            assert_eq!(lane.pre_output_config, global_pre_output_config);
            lanes_len[0].0 += midi.midi.midi_data.len();
            let () = lane.midi_data.append(&mut midi.midi.midi_data.clone());
        }

        // split each lane into sub-batches: lane > sub-lane > exact max_seq_len chunks
        let mut level0_midi_lanes: Vec<Vec<Vec<MidiTickerData>>> = vec![];
        // note: other lanes' data that go beyond the minimum lane's are discarded
        let min_lane_chunk_len = lanes_len.iter().map(|l| l.0).min().unwrap() / config.max_seq_len;
        for lane in midi_lanes {
            let mut level1_midi_lanes = vec![];
            // note: lasting data beyond the last full chunk is discarded
            let chunks = lane.midi_data.chunks_exact(config.max_seq_len);
            for chunk in chunks.take(min_lane_chunk_len) {
                level1_midi_lanes.push(chunk.to_vec());
            }
            level0_midi_lanes.push(level1_midi_lanes);
        }

        // prepare cache (once per epoch)
        let layer0_block = &model.layers[0].mamba_block;
        let [conv_dim, _, d_conv] = layer0_block.conv1d.weight.dims();
        let mut caches: Vec<Mamba2BlockCache<AutoB>> = Vec::with_capacity(model.layers.len());
        for _ in 0..model.layers.len() {
            let conv = Tensor::zeros(
                Shape::new([config.batch_size, conv_dim, d_conv]),
                &train_device,
            );
            let ssm = Tensor::zeros(
                Shape::new([
                    config.batch_size,
                    layer0_block.nheads(),
                    layer0_block.headdim(),
                    layer0_block.d_state,
                ]),
                &train_device,
            );
            // let conv = conv.set_require_grad(false);
            // let ssm = ssm.set_require_grad(false);
            let cache = Mamba2BlockCache { conv, ssm };
            caches.push(cache);
        }
        debug!("e: {epoch}; RAM MIDI data created");

        let max_shuper_chunks = level0_midi_lanes[0].len();
        let mut max_sub_chunk_index = 1;
        let mut fixed_max_i = 2; // used for finetuning on zeroed initial cache
        for i in 0.. {
            if i + 1 > max_sub_chunk_index || i > max_shuper_chunks || i > fixed_max_i {
                break;
            }
            debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; creating VRAM MIDI data");
            let batch: Vec<(Tensor<AutoB, 2>, Tensor<AutoB, 2>)> = level0_midi_lanes
                .iter()
                .map(|super_chunks: &Vec<Vec<MidiTickerData>>| {
                    let (input, loss_mask): (Vec<Tensor<AutoB, 1>>, Vec<Tensor<AutoB, 1>>) =
                        super_chunks[i]
                            .iter()
                            .map(|tick| tick.to_tensor::<AutoB>(&train_device))
                            .unzip();
                    let input: Tensor<AutoB, 2> = Tensor::stack(input, 0);
                    let loss_mask: Tensor<AutoB, 2> = Tensor::stack(loss_mask, 0);
                    (input, loss_mask)
                })
                .collect();
            let (batch_input, batch_loss_mask): (Vec<Tensor<AutoB, 2>>, Vec<Tensor<AutoB, 2>>) =
                batch.into_iter().unzip();
            let batch_input: Tensor<AutoB, 3> = Tensor::stack(batch_input, 0);
            let batch_loss_mask: Tensor<AutoB, 3> = Tensor::stack(batch_loss_mask, 0);
            assert_eq!(
                [config.batch_size, config.max_seq_len, INPUT_PROJECTION],
                batch_input.dims()
            );
            assert_eq!(batch_input.dims(), batch_loss_mask.dims());
            debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; VRAM MIDI data created");

            debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; forward regression");
            let (output, caches_) = model.forward_regression(
                batch_input,
                caches,
                global_pre_output_config.clone(),
                batch_loss_mask,
                Some(config.chunk_size),
            );
            caches = caches_;

            let loss: Tensor<AutoB, 1> = output.loss;
            assert_eq!([1], loss.dims());
            let loss_val = loss.clone().into_scalar();
            if i == max_sub_chunk_index - 1 && loss_val.to_f32() < -3. {
                max_sub_chunk_index += 1;
            } else if max_sub_chunk_index > 1 && loss_val.to_f32() > 0. {
                // not necessary
                max_sub_chunk_index -= 1;
            }

            info!(
                "e: {epoch}; it {i}/{max_sub_chunk_index}; loss: {:.3}",
                loss.clone().into_scalar(),
            );

            debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; calculating gradients");
            let grads = loss.backward();

            // calculate and discard grads from the cache, preventing their AutoDiff graphs from building up
            for cache in caches.iter() {
                let _grads_cache = (cache.conv.clone().sum() + cache.ssm.clone().sum()).backward();
            }

            // log::warn!(
            //     "e: {epoch}; it {i}/{max_sub_chunk_index}; grads len: {}",
            //     grads.len()
            // );
            let grads = burn::optim::GradientsParams::from_grads(grads, &model);
            // log::warn!(
            //     "e: {epoch}; it {i}/{max_sub_chunk_index}; grads len: {}",
            //     grads.len()
            // );
            // assert!(grads.is_empty());
            // Update the model using the optimizer.
            debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; updating model");
            model = optim.step(config.learning_rate, model, grads);
            debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; model updated");

            if total_batch_iterations != 0 && total_batch_iterations % 20 == 0 {
                info!("e: {epoch}; saving checkpoint (total it: {total_batch_iterations})");
                model
                    .clone()
                    .save_file(
                        artifact_sub_dir
                            .join(&format!("model-epoch-{epoch}-tit-{total_batch_iterations}")),
                        &CompactRecorder::new(),
                    )
                    .expect("Trained model should be saved successfully");
                info!("e: {epoch}; checkpoint saved");
            }
            total_batch_iterations += 1;

            drop(loss);
            let () = AutoB::sync(&train_device);
            let () = AutoB::memory_cleanup(&train_device);
            // return Ok(());
        }
        drop(caches);
        debug!("e: {epoch}; end of epoch");
    }
    info!("finished training");

    info!("saving checkpoint");
    model
        .save_file(
            artifact_sub_dir.join(&format!(
                "model-final-epoch-{}-tit-{total_batch_iterations}",
                config.num_epochs
            )),
            &CompactRecorder::new(),
        )
        .expect("Trained model should be saved successfully");
    info!("checkpoint saved");

    Ok(())
}
