use crate::model::ModelConfig;
use crate::model::data::{MidiDataset, MidiFileBatcher};
use burn::data::dataloader::DataLoaderBuilder;
use burn::module::AutodiffModule;
use burn::optim::{AdamConfig, Optimizer};
use burn::prelude::*;
use burn::record::CompactRecorder;
use burn::tensor::backend::AutodiffBackend;
use burn::train::LearnerBuilder;
use burn::train::metric::{AccuracyMetric, LossMetric};
use log::info;
// use mini_ascii::MiniAscii;
use std::path::{Path, PathBuf};

#[derive(Config, Debug)]
pub struct TrainingConfig {
    pub model: ModelConfig,
    pub optimizer: AdamConfig,
    #[config(default = 2)]
    pub num_epochs: usize,
    #[config(default = 1)]
    pub batch_size: usize,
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

// pub fn train<B: AutodiffBackend>(
//     sub_dir: &str,
//     config: TrainingConfig,
//     src_txt_path: &str,
//     device: B::Device,
// ) {
//     // tries to check the base artifact dir is correct
//     let artifact_sub_dir = get_sub_dir(sub_dir);
//     #[allow(unused_variables)]
//     let sub_dir = ();

//     let () = create_artifact_sub_dir(&artifact_sub_dir);
//     let () = config
//         .save(artifact_sub_dir.join("config.json"))
//         .expect("Config should be saved successfully");

//     B::seed(config.seed);

//     let batcher_train = TextItemBatcher::<B>::new(device.clone());
//     let batcher_valid = TextItemBatcher::<B::InnerBackend>::new(device.clone());

//     let dataset_type = crate::data::DatasetTypeConfig::new(0.8, 0.1, 0.1);
//     let dataloader_train = DataLoaderBuilder::new(batcher_train)
//         .batch_size(config.batch_size)
//         .shuffle(config.seed)
//         .num_workers(config.num_workers)
//         .build(
//             ContiguousSingleTextDataset::new(
//                 src_txt_path,
//                 dataset_type.train(),
//                 miniascii,
//                 config.seed,
//                 config.timestep_size_size,
//             )
//             .unwrap(),
//         );
//     let dataloader_val = DataLoaderBuilder::new(batcher_valid)
//         .batch_size(config.batch_size)
//         .shuffle(config.seed)
//         .num_workers(config.num_workers)
//         .build(
//             ContiguousSingleTextDataset::new(
//                 src_txt_path,
//                 dataset_type.val(),
//                 miniascii,
//                 config.seed,
//                 config.timestep_size_size,
//             )
//             .unwrap(),
//         );

//     let learner = LearnerBuilder::new(&artifact_sub_dir)
//         .metric_train_numeric(AccuracyMetric::new())
//         .metric_valid_numeric(AccuracyMetric::new())
//         .metric_train_numeric(LossMetric::new())
//         .metric_valid_numeric(LossMetric::new())
//         .with_file_checkpointer(burn::record::NamedMpkGzFileRecorder::<
//             burn::record::HalfPrecisionSettings,
//         >::new())
//         // .with_file_checkpointer(CompactRecorder::new())
//         .devices(vec![device.clone()])
//         .num_epochs(config.num_epochs)
//         .summary()
//         .build(
//             config.model.init::<B>(&device),
//             config.optimizer.init(),
//             config.learning_rate,
//         );

//     info!("started training");
//     let model_trained = learner.fit(dataloader_train, dataloader_val);
//     info!("finished training");

//     info!("saving checkpoint");
//     model_trained
//         .save_file(artifact_sub_dir.join("model"), &CompactRecorder::new())
//         .expect("Trained model should be saved successfully");
//     info!("checkpoint saved");
// }

pub fn train_old<B: AutodiffBackend>(sub_dir: &str, config: TrainingConfig, device: B::Device) {
    // tries to check the base artifact dir is correct
    let artifact_sub_dir = get_sub_dir(sub_dir);
    #[allow(unused_variables)]
    let sub_dir = ();

    let () = create_artifact_sub_dir(&artifact_sub_dir);
    let () = config
        .save(artifact_sub_dir.join("config.json"))
        .expect("Config should be saved successfully");

    B::seed(&device, config.seed);

    let batcher_train = MidiFileBatcher::<B>::new(device.clone());
    let batcher_valid = MidiFileBatcher::<B::InnerBackend>::new(device.clone());

    let mut sf = std::fs::read("/shared/data/soundfont/Older RuneScape.sf2").unwrap();
    let mut cursor = std::io::Cursor::new(sf);
    let sf2 = soundfont::SoundFont2::load(&mut cursor).unwrap();

    // let dataset_type = crate::data::DatasetTypeConfig::new(0.8, 0.1, 0.1);
    let dataloader_train = DataLoaderBuilder::new(batcher_train)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(MidiDataset::try_new(&sf2, config.seed).unwrap());
    let dataloader_val = DataLoaderBuilder::new(batcher_valid)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(MidiDataset::try_new(&sf2, config.seed).unwrap());

    let learner = LearnerBuilder::new(&artifact_sub_dir)
        // .metric_train_numeric(AccuracyMetric::new())
        // .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(burn::record::NamedMpkGzFileRecorder::<
            burn::record::HalfPrecisionSettings,
        >::new())
        // .with_file_checkpointer(CompactRecorder::new())
        // .devices(vec![device.clone()])
        .num_epochs(config.num_epochs)
        .summary()
        .build(
            config.model.init::<B>(&device),
            config.optimizer.init(),
            config.learning_rate,
        );

    info!("started training");
    let model_trained = learner.fit(dataloader_train, dataloader_val);
    info!("finished training");

    info!("saving checkpoint");
    model_trained
        .model
        .save_file(artifact_sub_dir.join("model"), &CompactRecorder::new())
        .expect("Trained model should be saved successfully");
    info!("checkpoint saved");
}

pub fn train<AutoB: AutodiffBackend>(sub_dir: &str, config: TrainingConfig) {
    // tries to check the base artifact dir is correct
    let artifact_sub_dir = get_sub_dir(sub_dir);
    #[allow(unused_variables)]
    let sub_dir = ();

    let () = create_artifact_sub_dir(&artifact_sub_dir);
    let () = config
        .save(artifact_sub_dir.join("config.json"))
        .expect("Config should be saved successfully");

    let train_device: <AutoB as Backend>::Device = Default::default();
    let () = AutoB::seed(&train_device, config.seed);

    let batcher_train = MidiFileBatcher::<AutoB>::new(train_device.clone());
    // let batcher_valid = MidiFileBatcher::<B::InnerBackend>::new(device.clone());

    let mut sf = std::fs::read("/shared/data/soundfont/Older RuneScape.sf2").unwrap();
    let mut cursor = std::io::Cursor::new(sf);
    let sf2 = soundfont::SoundFont2::load(&mut cursor).unwrap();

    // let dataset_type = crate::data::DatasetTypeConfig::new(0.8, 0.1, 0.1);
    let dataloader_train = DataLoaderBuilder::new(batcher_train)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(MidiDataset::try_new(&sf2, config.seed).unwrap());
    // let dataloader_val = DataLoaderBuilder::new(batcher_valid)
    //     .batch_size(config.batch_size)
    //     .shuffle(config.seed)
    //     .num_workers(config.num_workers)
    //     .build(MidiDataset::try_new(&sf2, config.seed).unwrap());

    let mut model = config.model.init::<AutoB>(&train_device);
    let mut optim = config.optimizer.init();

    info!("started training");
    // Iterate over our training and validation loop for X epochs.
    for epoch in 1..config.num_epochs + 1 {
        // Implement our training loop.
        #[allow(clippy::never_loop)]
        for (iteration, batch) in dataloader_train.iter().enumerate() {

            if iteration % 100 == 0 {
                info!("saving checkpoint");
                model
                    .clone().save_file(artifact_sub_dir.join(&format!("model-{epoch}-{iteration}")), &CompactRecorder::new())
                    .expect("Trained model should be saved successfully");
                info!("checkpoint saved");
            }


            let output =
                model.forward_regression(batch.inputs, batch.pre_output_config, batch.loss_mask);
            let loss = output.loss;

            info!(
                "[Train - Epoch {epoch} - Iteration {iteration}] Loss {:.3} %",
                loss.clone().into_scalar(),
            );

            // Gradients for the current backward pass
            let grads = loss.backward();
            info!("1/3 got grads"); // TODO: freeze
            // Gradients linked to each parameter of the model.
            let grads = burn::optim::GradientsParams::from_grads(grads, &model);
            info!("2/3 got param grads");
            // Update the model using the optimizer.
            model = optim.step(config.learning_rate, model, grads);
            info!("3/3 model updated");

        }
        info!("finished training");

        // // Get the model without autodiff.
        // let model_valid = model.valid();
        //
        // info!("starting validation");
        // // Implement our validation loop.
        // for (iteration, batch) in dataloader_val.iter().enumerate() {
        //     let output = model_valid.forward_regression(
        //         batch.inputs,
        //         batch.pre_output_config,
        //         batch.loss_mask,
        //     );
        //     let loss = output.loss;
        //
        //     info!(
        //         "[Valid - Epoch {epoch} - Iteration {iteration}] Loss {} ",
        //         loss.clone().into_scalar(),
        //     );
        // }
        // info!("finished validation");
    }

    info!("saving checkpoint");
    model
        .save_file(artifact_sub_dir.join("model-final"), &CompactRecorder::new())
        .expect("Trained model should be saved successfully");
    info!("checkpoint saved");
}
