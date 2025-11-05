use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
// use crate::vae::model::VaeConfig;
use crate::auto_encoder::note_sequence::Notes;
// use crate::ticker_data::stats::StatsConfig;
use crate::auto_encoder::SoftVqVaeConfig;
// use crate::model::data::SingleMidiFile;
// use crate::model::data_vec::MidiFiles;
use crate::model::AutoRegressiveConfig;
// use crate::{Error, MidiTickerData};
use crate::Error;
use burn::optim::{AdamConfig, AdamWConfig, Optimizer};
use burn::prelude::*;
use burn::record::CompactRecorder;
use burn::tensor::backend::AutodiffBackend;
use burn_mamba::mamba2_block::Mamba2BlockCache;
use log::{debug, info};
use midly::Smf;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::path::PathBuf;
use tensorboard_rs::summary_writer::SummaryWriter;
use tokio::sync::mpsc::channel;

#[derive(Config, Debug)]
pub struct TrainingConfig {
    pub model: SoftVqVaeConfig,
    pub note_sequence_config: NoteSequenceConfig,
    pub io_config: OuterConfig,
    pub optimizer: AdamWConfig,
    #[config(default = 2)]
    pub num_epochs: usize,

    // /// How many songs are processed in parallel, each song having 16 parallel streams.
    // /// - batch_size==1 -> 16 streams from a single song.
    // /// - batch_size==2 -> 32 streams from two songs.
    // #[config(default = 1)]
    // pub batch_size: usize,
    // /// How many serial songs are analyzed per batch.
    // ///
    // /// For `songs_sequence_per_batch`==3, each song lane will have
    // /// at most three consecutive songs.
    // #[config(default = 1)]
    // pub songs_sequence_per_batch: usize,
    /// See [`OuterConfig::patch_dim`].
    #[config(default = 32)]
    pub patch_dim: usize,

    /// Maximum amount of mini-batches.
    ///
    /// Each mini-batch sequentially follows from the previous one.
    #[config(default = 1)]
    pub max_consecutive_batch: usize,

    #[config(default = 0)]
    pub seed: u64,

    #[config(default = 1.0e-4)]
    pub learning_rate: f64,
}

pub async fn train<AutoB: AutodiffBackend>(
    sub_dir: &str,
    config: TrainingConfig,
    // stats: &StatsConfig,
    load_file: bool,
) -> crate::Result<()> {
    // tries to check the base artifact dir is correct
    let mut subdir_ext = String::new();
    let mut dir_increment = 0;
    let mut artifact_sub_dir;
    let log_topdir = "/shared/logs/rune-music/vae";
    let mut log_subdir;

    if load_file {
        artifact_sub_dir = crate::utils::get_sub_dir(&format!("{sub_dir}{subdir_ext}"));
        log_subdir = PathBuf::from(log_topdir).join(&format!("{sub_dir}{subdir_ext}"));
    } else {
        // always tries to create a new empty directory
        loop {
            artifact_sub_dir = crate::utils::get_sub_dir(&format!("{sub_dir}{subdir_ext}"));
            log_subdir = PathBuf::from(log_topdir).join(&format!("{sub_dir}{subdir_ext}"));
            if std::fs::exists(&artifact_sub_dir)? || std::fs::exists(&log_subdir)? {
                dir_increment += 1;
                subdir_ext = format!("--{dir_increment}");
                continue;
            }
            break;
        }
    }

    #[allow(unused_variables)]
    let sub_dir = ();

    if !load_file {
        let () = crate::utils::create_artifact_sub_dir(&artifact_sub_dir);
    }
    let () = config
        .save(artifact_sub_dir.join("vae-config.json"))
        .expect("Config should be saved successfully");

    let train_device: <AutoB as Backend>::Device = Default::default();
    let () = AutoB::seed(&train_device, config.seed);
    let rng = ChaCha8Rng::seed_from_u64(config.seed);

    // a channel for each song, each with 16 parallel streams
    let (songs_tx, mut songs_rx) =
        // note sequence channel
        channel::<[Vec<Notes>; 16]>(2);
    // let local_stats = stats.clone();
    let local_config = config.clone();
    let local_rng = rng.clone();
    let midi_reader_handle = tokio::spawn(async move {
        // let stats = local_stats.clone();
        let config = local_config.clone();
        let mut rng = local_rng;
        let mut songs = vec![];
        for entry in glob::glob(crate::MIDI_FILES_PATTERN)? {
            let path = entry?;
            let filename = path.file_name().unwrap().to_string_lossy();
            let bytes = tokio::fs::read(&path).await?;
            let smf = Smf::parse(&bytes)?;

            // let note_sequence = crate::vae::notes_sequence(&smf, &config.note_sequence_config);

            songs.push(smf.make_static());
        }

        'outer: loop {
            // shuffle songs' order
            songs.shuffle(&mut rng);
            for song in songs.iter() {
                let mut note_sequence = crate::auto_encoder::note_sequence::notes_sequence(
                    &song,
                    &config.note_sequence_config,
                    &config.io_config,
                );
                // shuffle channel positions
                // note: not needed since each lane is independent
                note_sequence.shuffle(&mut rng);
                if let Err(_err) = songs_tx.send(note_sequence).await {
                    break 'outer;
                }
            }
        }
        Result::<(), Error>::Ok(())
    });

    /// batch_size * 16 lanes > sub-lane > exact max_seq_len chunks.
    type Lanes = Vec<Vec<Vec<Notes>>>;
    let (epoch_tx, epoch_rx) = async_channel::bounded::<Lanes>(2);
    let local_rng = rng.clone();
    let epoch_builder_handle = tokio::spawn(async move {
        let mut rng = local_rng;
        while let Some(song) = songs_rx.recv().await {
            let mut lanes = song.to_vec();

            // split each lane into sub-batches: lane > sub-lane > exact max_seq_len chunks
            let mut level0_lanes: Lanes = vec![];
            // TODO: don't discard last chunk (but don't fill with zeroes)
            // note: this will be somewhat avoidable when we sequentialize songs
            let chunk_qty = lanes[0].len() / config.patch_dim;
            for lane in lanes {
                let mut level1_lanes = vec![];
                // note: lasting data beyond the last full chunk is discarded
                let chunks = lane.chunks_exact(config.patch_dim);
                for chunk in chunks.take(chunk_qty) {
                    level1_lanes.push(chunk.to_vec());
                }
                level0_lanes.push(level1_lanes);
            }

            // TODO: don't send the whole lanes per await point, just a single exact chunk
            if let Err(_err) = epoch_tx.send(level0_lanes).await {
                break;
            }
        }

        Result::<(), Error>::Ok(())
    });

    let () = tokio::task::block_in_place(move || {
        let mut log_writer = SummaryWriter::new(&(log_topdir.to_string()));

        let mut model = config.model.init::<AutoB>(&train_device);
        if load_file {
            model = model
                .load_file(
                    artifact_sub_dir.join(&format!("model-vae-init")),
                    &CompactRecorder::new(),
                    &train_device,
                )
                .expect("Model should be loaded successfully");
            info!("model-vae-init loaded");
        }

        let mut optim = config
            .optimizer
            .init::<AutoB, crate::auto_encoder::SoftVqVaeModel<AutoB>>();

        let mut epoch = 0;
        let mut total_batch_iterations = 0;
        let mut last_total_batch_iterations = 0;
        let mut checkpoint_timing = tokio::time::Instant::now();
        let mut cleanup_timing = tokio::time::Instant::now();
        let mut print_timing = tokio::time::Instant::now();
        while let Ok(lanes) =
            tokio::runtime::Handle::current().block_on(async { epoch_rx.clone().recv().await })
        {
            epoch += 1;

            debug!("e: {epoch}; midi notes data created");

            let max_shuper_chunks = lanes[0].len();
            let mut max_sub_chunk_index = 1;
            for i in 0.. {
                if i + 1 > max_sub_chunk_index
                    || (i + 1) > max_shuper_chunks
                    || i >= config.max_consecutive_batch
                {
                    break;
                }
                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; creating VRAM notes data");
                let batch: Vec<Tensor<AutoB, 2>> = lanes
                    .iter()
                    .map(|super_chunks: &Vec<Vec<Notes>>| {
                        let input: Vec<Tensor<AutoB, 1>> = super_chunks[i]
                            .iter()
                            .map(|tick| tick.to_tensor::<AutoB>(&train_device, &config.io_config))
                            .collect();
                        let input: Tensor<AutoB, 2> = Tensor::stack(input, 0);
                        input
                    })
                    .collect();
                let batch_input: Vec<Tensor<AutoB, 2>> = batch.into_iter().collect();
                let batch_input: Tensor<AutoB, 3> = Tensor::stack(batch_input, 0);
                assert_eq!(
                    [16, config.patch_dim, config.io_config.io_dim()],
                    batch_input.dims()
                );
                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; VRAM notes data created");

                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; forward regression");
                let output = model.forward_regression(batch_input, None, &config.io_config);

                let f32_loss = output.loss.clone().detach().into_scalar().to_f32();
                if f32_loss.is_nan() || f32_loss.is_infinite() {
                    panic!(
                        "e: {epoch}; it {}/{max_sub_chunk_index}: NAN or infinite loss",
                        i + 1
                    );
                }
                let loss: Tensor<AutoB, 1> = output.loss;
                assert_eq!([1], loss.dims());

                max_sub_chunk_index += 1;

                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; calculating gradients");
                let grads = loss.backward();
                let grads = burn::optim::GradientsParams::from_grads(grads, &model);
                let grads_len = grads.len();

                // tensorboard logging
                {
                    let mut log_write: HashMap<String, f32> = HashMap::new();
                    log_write.insert("loss".into(), f32_loss);

                    log_writer.add_scalars(
                        &log_subdir.to_string_lossy().to_string(),
                        &log_write,
                        total_batch_iterations,
                    );
                }

                if print_timing.elapsed() > std::time::Duration::from_secs(5) {
                    print_timing = tokio::time::Instant::now();
                    info!(
                        "e: {epoch}; it {}/{max_sub_chunk_index}; loss: {f32_loss:.4}; grads: {grads_len}; steps/min: {:.2}",
                        i + 1,
                        (total_batch_iterations - last_total_batch_iterations) as f32 * 60. / 5.
                    );
                }

                // Update the model using the optimizer.
                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; updating model");
                model = optim.step(config.learning_rate, model, grads);
                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; model updated");

                if checkpoint_timing.elapsed() > tokio::time::Duration::from_mins(15)
                    || total_batch_iterations == 0
                {
                    checkpoint_timing = tokio::time::Instant::now();
                    // info!("e: {epoch}; saving checkpoint (total it: {total_batch_iterations})");
                    model
                        .clone()
                        .save_file(
                            artifact_sub_dir.join(&format!(
                                "model-vae-epoch-{epoch}-tit-{total_batch_iterations}"
                            )),
                            &CompactRecorder::new(),
                        )
                        .expect("Trained model should be saved successfully");
                    info!(
                        "e: {epoch}; it {}/{max_sub_chunk_index}; overall: {f32_loss:.2}; checkpoint saved",
                        i + 1
                    );
                    last_total_batch_iterations = total_batch_iterations;
                }
                total_batch_iterations += 1;

                drop(loss);

                if cleanup_timing.elapsed() > std::time::Duration::from_secs(30) {
                    cleanup_timing = tokio::time::Instant::now();
                    let () = AutoB::sync(&train_device);
                    let () = AutoB::graph_cleanup();
                    let () = AutoB::memory_cleanup(&train_device);
                    log_writer.flush(); // ensure the log is sometimes flushed
                }
            }
            // log_writer.flush();
            // drop(caches);
            // debug!("e: {epoch}; end of epoch");
        }
        info!("finished training");

        info!("saving checkpoint");
        model
            .save_file(
                artifact_sub_dir.join(&format!(
                    "model-vae-final-epoch-{}-tit-{total_batch_iterations}",
                    config.num_epochs
                )),
                &CompactRecorder::new(),
            )
            .expect("Trained model should be saved successfully");
        info!("checkpoint saved");

        ()
    });
    let (join1, join2) = tokio::join!(midi_reader_handle, epoch_builder_handle);
    let () = join1??;
    let () = join2??;

    Ok(())
}
