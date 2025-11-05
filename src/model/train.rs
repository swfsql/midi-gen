// use crate::model::data::SingleMidiFile;
// use crate::model::data_vec::MidiFiles;
use crate::model::AutoRegressiveConfig;
use burn::optim::AdamWConfig;
use burn::prelude::*;

#[derive(Config, Debug)]
pub struct TrainingConfig {
    pub model: AutoRegressiveConfig,
    pub optimizer: AdamWConfig,
    #[config(default = 2)]
    pub num_epochs: usize,
    #[config(default = 32)]
    pub batch_size: usize,
    #[config(default = 128)]
    pub max_seq_len: usize,
    /// Maximum amount of mini-batches.
    ///
    /// Each mini-batch sequencially follows from the previous one.
    #[config(default = 1)]
    pub max_mini_batch: usize,
    #[config(default = 32)]
    pub chunk_size: usize,
    #[config(default = 1)]
    pub num_workers: usize,
    #[config(default = 0)]
    pub seed: u64,
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,
}
//
// pub async fn train<AutoB: AutodiffBackend>(
//     sub_dir: &str,
//     config: TrainingConfig,
//     stats: &StatsConfig,
//     load_file: bool,
// ) -> crate::Result<()> {
//     // tries to check the base artifact dir is correct
//     let mut subdir_ext = String::new();
//     let mut dir_increment = 0;
//     let mut artifact_sub_dir;
//     let log_topdir = "/shared/logs";
//     let mut log_subdir;
//
//     if load_file {
//         artifact_sub_dir = crate::utils::get_sub_dir(&format!("{sub_dir}{subdir_ext}"));
//         log_subdir = PathBuf::from(log_topdir).join(&format!("{sub_dir}{subdir_ext}"));
//     } else {
//         // always tries to create a new empty directory
//         loop {
//             artifact_sub_dir = crate::utils::get_sub_dir(&format!("{sub_dir}{subdir_ext}"));
//             log_subdir = PathBuf::from(log_topdir).join(&format!("{sub_dir}{subdir_ext}"));
//             if tokio::fs::try_exists(&artifact_sub_dir).await?
//                 || tokio::fs::try_exists(&log_subdir).await?
//             {
//                 dir_increment += 1;
//                 subdir_ext = format!("--{dir_increment}");
//                 continue;
//             }
//             break;
//         }
//     }
//
//     #[allow(unused_variables)]
//     let sub_dir = ();
//
//     if !load_file {
//         let () = crate::utils::create_artifact_sub_dir(&artifact_sub_dir);
//     }
//     let () = config
//         .save(artifact_sub_dir.join("config.json"))
//         .expect("Config should be saved successfully");
//
//     let train_device: <AutoB as Backend>::Device = Default::default();
//     let () = AutoB::seed(&train_device, config.seed);
//     let rng = ChaCha8Rng::seed_from_u64(config.seed);
//
//     let io_config = config.model.io.clone();
//
//     let (midi_files_tx, mut midi_files_rx) = tokio::sync::mpsc::channel::<MidiFiles>(2);
//     let local_io_config = io_config.clone();
//     let local_stats = stats.clone();
//     let midi_reader_handle = tokio::spawn(async move {
//         loop {
//             let io_config = local_io_config.clone();
//             let stats = local_stats.clone();
//             let midi_files = MidiFiles::async_try_new(&stats, io_config).await?;
//             if let Err(_err) = midi_files_tx.send(midi_files).await {
//                 break;
//             }
//         }
//         Result::<(), Error>::Ok(())
//     });
//
//     /// lane > sub-lane > exact max_seq_len chunks
//     type Lanes = Vec<Vec<Vec<MidiTickerData>>>;
//     let (epoch_tx, epoch_rx) = async_channel::bounded::<Lanes>(2);
//     let local_io_config = io_config.clone();
//     let local_rng = rng.clone();
//     let epoch_builder_handle = tokio::spawn(async move {
//         let mut rng = local_rng;
//         while let Some(midi_files) = midi_files_rx.recv().await {
//             let io_config = local_io_config.clone();
//             let midis_len = midi_files.midis.len();
//
//             // each midi lane has a concatenated sequence of midis
//             let mut midi_lanes = vec![];
//             for i in 0..config.batch_size {
//                 midi_lanes.push(
//                     SingleMidiFile {
//                         filename: format!("(lane-{i})"),
//                         midi_data: Vec::new(),
//                         early_output_config: io_config.clone(),
//                     }
//                 );
//             }
//
//             // lanes_len: (len, index)
//             let mut lanes_len: Vec<(usize, usize)> =
//                 (0..config.batch_size).map(|i| (0, i)).collect();
//             let midis_shuffle = {
//                 use rand::seq::SliceRandom;
//                 let mut indexes: Vec<usize> = (0..midis_len).collect();
//                 let () = indexes.shuffle(&mut rng);
//                 indexes
//             };
//
//             // fill the lanes with concat midi data (best-effort balancing)
//             for midi_index in midis_shuffle {
//                 lanes_len.sort_unstable();
//                 let lane_index = lanes_len[0].1;
//                 let midi = &midi_files.midis[midi_index];
//                 let lane = &mut midi_lanes[lane_index];
//                 assert_eq!(lane.early_output_config, midi.midi.early_output_config);
//                 assert_eq!(lane.early_output_config, io_config);
//                 lanes_len[0].0 += midi.midi.midi_data.len();
//                 let () = lane.midi_data.append(&mut midi.midi.midi_data.clone());
//             }
//
//             // split each lane into sub-batches: lane > sub-lane > exact max_seq_len chunks
//             let mut level0_midi_lanes: Lanes = vec![];
//             // note: other lanes' data that go beyond the minimum lane's are discarded
//             let min_lane_chunk_len =
//                 lanes_len.iter().map(|l| l.0).min().unwrap() / config.max_seq_len;
//             for lane in midi_lanes {
//                 let mut level1_midi_lanes = vec![];
//                 // note: lasting data beyond the last full chunk is discarded
//                 let chunks = lane.midi_data.chunks_exact(config.max_seq_len);
//                 for chunk in chunks.take(min_lane_chunk_len) {
//                     level1_midi_lanes.push(chunk.to_vec());
//                 }
//                 level0_midi_lanes.push(level1_midi_lanes);
//             }
//
//             // TODO: don't send the whole lanes per await point, just a single exact chunk
//             if let Err(_err) = epoch_tx.send(level0_midi_lanes).await {
//                 break;
//             }
//         }
//
//         Result::<(), Error>::Ok(())
//     });
//
//     let () = tokio::task::block_in_place(move || {
//         let mut log_writer = SummaryWriter::new(&(log_topdir.to_string()));
//
//         let mut model = config.model.init::<AutoB>(&train_device);
//         if load_file {
//             model = model
//                 .load_file(
//                     artifact_sub_dir.join(&format!("model-init")),
//                     &CompactRecorder::new(),
//                     &train_device,
//                 )
//                 .expect("Model should be loaded successfully");
//             info!("model-init loaded");
//         }
//
//         let mut optim = config.optimizer.init::<AutoB, crate::AutoRegressive<AutoB>>();
//
//         let mut epoch = 0;
//         let mut total_batch_iterations = 0;
//         let mut checkpoint_timing = std::time::Instant::now();
//         let mut cleanup_timing = std::time::Instant::now();
//         let mut print_timing = std::time::Instant::now();
//         while let Ok(lanes) =
//             tokio::runtime::Handle::current().block_on(async { epoch_rx.clone().recv().await })
//         {
//             epoch += 1;
//
//             // prepare cache (once per epoch)
//             let layer0_block = &model.layers[0].mamba_block;
//             let [conv_dim, _, d_conv] = layer0_block.conv1d.weight.dims();
//             let mut caches: Vec<Mamba2BlockCache<AutoB>> = Vec::with_capacity(model.layers.len());
//             for _ in 0..model.layers.len() {
//                 let conv = Tensor::zeros(
//                     Shape::new([config.batch_size, conv_dim, d_conv]),
//                     &train_device,
//                 );
//                 let ssm = Tensor::zeros(
//                     Shape::new([
//                         config.batch_size,
//                         layer0_block.nheads(),
//                         layer0_block.headdim(),
//                         layer0_block.d_state,
//                     ]),
//                     &train_device,
//                 );
//                 let cache = Mamba2BlockCache { conv, ssm };
//                 caches.push(cache);
//             }
//             // debug!("e: {epoch}; RAM MIDI data created");
//
//             let max_shuper_chunks = lanes[0].len();
//             let mut max_sub_chunk_index = 1;
//             for i in 0.. {
//                 if i + 1 > max_sub_chunk_index
//                     || i > max_shuper_chunks
//                     || i >= config.max_mini_batch
//                 {
//                     break;
//                 }
//                 // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; creating VRAM MIDI data");
//                 let batch: Vec<(Tensor<AutoB, 2>, Tensor<AutoB, 2>)> = lanes
//                     .iter()
//                     .map(|super_chunks: &Vec<Vec<MidiTickerData>>| {
//                         let (input, loss_mask): (Vec<Tensor<AutoB, 1>>, Vec<Tensor<AutoB, 1>>) =
//                             super_chunks[i]
//                                 .iter()
//                                 .map(|tick| tick.to_tensor::<AutoB>(&train_device))
//                                 .unzip();
//                         let input: Tensor<AutoB, 2> = Tensor::stack(input, 0);
//                         let loss_mask: Tensor<AutoB, 2> = Tensor::stack(loss_mask, 0);
//                         (input, loss_mask)
//                     })
//                     .collect();
//                 let (batch_input, batch_loss_mask): (Vec<Tensor<AutoB, 2>>, Vec<Tensor<AutoB, 2>>) =
//                     batch.into_iter().unzip();
//                 let batch_input: Tensor<AutoB, 3> = Tensor::stack(batch_input, 0);
//                 let batch_loss_mask: Tensor<AutoB, 3> = Tensor::stack(batch_loss_mask, 0);
//                 assert_eq!(
//                     [config.batch_size, config.max_seq_len, INPUT_PROJECTION],
//                     batch_input.dims()
//                 );
//                 assert_eq!(batch_input.dims(), batch_loss_mask.dims());
//                 // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; VRAM MIDI data created");
//
//                 // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; forward regression");
//                 let (output, caches_) = model.forward_regression(
//                     batch_input,
//                     caches,
//                     io_config.clone(),
//                     batch_loss_mask,
//                     &stats,
//                     Some(config.chunk_size),
//                 );
//                 caches = caches_;
//
//                 let f32_loss = output.loss.loss.clone().detach().into_scalar().to_f32();
//                 let loss: Tensor<AutoB, 1> = output.loss.loss;
//                 assert_eq!([1], loss.dims());
//                 if output.loss.acc
//                     >= (-(-(max_sub_chunk_index as f32 - 1.) / 30.).exp() + 1.2).clamp(0.2, 0.5)
//                 {
//                     // note: min required acc grows from 20% to 50% in about 10 steps
//                     max_sub_chunk_index += 1;
//                 }
//
//                 // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; calculating gradients");
//                 let grads = loss.backward();
//
//                 // detach cache (they will be "raw" inputs to the next mini-batch)
//                 let mut detached_cache = vec![];
//                 for cache in caches {
//                     detached_cache.push(Mamba2BlockCache {
//                         // 3.. 2.. 1.. detach
//                         conv: cache.conv.detach(),
//                         ssm: cache.ssm.detach(),
//                     });
//                 }
//                 caches = detached_cache;
//
//                 // log::warn!(
//                 //     "e: {epoch}; it {i}/{max_sub_chunk_index}; grads len: {}",
//                 //     grads.len()
//                 // );
//                 let grads = burn::optim::GradientsParams::from_grads(grads, &model);
//                 let grads_len = grads.len();
//
//                 // tensorboard logging
//                 {
//                     let mut log_write: HashMap<String, f32> = HashMap::new();
//                     log_write.insert("loss".into(), f32_loss);
//                     log_write.insert("acc".into(), output.loss.acc);
//                     log_write.insert("classes_loss".into(), output.loss.classes_loss);
//                     log_write.insert("classes_acc".into(), output.loss.classes_acc);
//                     log_write.insert(
//                         "metrical_timing_loss".into(),
//                         output.loss.metrical_timing_loss,
//                     );
//                     log_write.insert(
//                         "metrical_timing_acc".into(),
//                         output.loss.metrical_timing_acc,
//                     );
//                     log_write.insert("tempo_loss".into(), output.loss.tempo_loss);
//                     log_write.insert("tempo_acc".into(), output.loss.tempo_acc);
//                     log_write.insert("delta_loss".into(), output.loss.delta_loss);
//                     log_write.insert("delta_acc".into(), output.loss.delta_acc);
//                     log_write.insert("channels_loss".into(), output.loss.channels_loss);
//                     log_write.insert("channels_acc".into(), output.loss.channels_acc);
//                     log_write.insert(
//                         "instrument_index_loss".into(),
//                         output.loss.instrument_index_loss,
//                     );
//                     log_write.insert(
//                         "instrument_index_acc".into(),
//                         output.loss.instrument_index_acc,
//                     );
//                     log_write.insert("note_loss".into(), output.loss.note_loss);
//                     log_write.insert("note_acc".into(), output.loss.note_acc);
//                     log_write.insert("duration_loss".into(), output.loss.duration_loss);
//                     log_write.insert("duration_acc".into(), output.loss.duration_acc);
//                     log_write.insert("on_velocity_loss".into(), output.loss.on_velocity_loss);
//                     log_write.insert("on_velocity_acc".into(), output.loss.on_velocity_acc);
//                     log_write.insert("off_velocity_loss".into(), output.loss.off_velocity_loss);
//                     log_write.insert("off_velocity_acc".into(), output.loss.off_velocity_acc);
//                     log_write.insert(
//                         "channel_effects_loss".into(),
//                         output.loss.channel_effects_loss,
//                     );
//                     log_write.insert(
//                         "channel_effects_acc".into(),
//                         output.loss.channel_effects_acc,
//                     );
//                     log_write.insert(
//                         "channel_aftertouch_loss".into(),
//                         output.loss.channel_aftertouch_loss,
//                     );
//                     log_write.insert(
//                         "channel_aftertouch_acc".into(),
//                         output.loss.channel_aftertouch_acc,
//                     );
//                     log_write.insert("pitch_bend_loss".into(), output.loss.pitch_bend_loss);
//                     log_write.insert("pitch_bend_acc".into(), output.loss.pitch_bend_acc);
//                     log_write.insert("cc1_loss".into(), output.loss.cc1_loss);
//                     log_write.insert("cc1_acc".into(), output.loss.cc1_acc);
//                     log_write.insert("cc7_loss".into(), output.loss.cc7_loss);
//                     log_write.insert("cc7_acc".into(), output.loss.cc7_acc);
//                     log_write.insert("cc10_loss".into(), output.loss.cc10_loss);
//                     log_write.insert("cc10_acc".into(), output.loss.cc10_acc);
//                     log_write.insert("cc91_loss".into(), output.loss.cc91_loss);
//                     log_write.insert("cc91_acc".into(), output.loss.cc91_acc);
//                     log_write.insert("cc93_loss".into(), output.loss.cc93_loss);
//                     log_write.insert("cc93_acc".into(), output.loss.cc93_acc);
//                     log_writer.add_scalars(
//                         &log_subdir.to_string_lossy().to_string(),
//                         &log_write,
//                         total_batch_iterations,
//                     );
//                     log_writer.flush();
//                 }
//
//                 if print_timing.elapsed() > std::time::Duration::from_secs(5) {
//                     print_timing = std::time::Instant::now();
//                     info!(
//                         "e: {epoch}; it {}/{max_sub_chunk_index}; overall: {:.2}/{:.1}%; class: {:.2}/{:.1}%; grads: {grads_len};",
//                         i + 1,
//                         loss.clone().detach().into_scalar(),
//                         output.loss.acc,
//                         output.loss.classes_loss,
//                         output.loss.classes_acc * 100.,
//                     );
//                 }
//
//
//                 // Update the model using the optimizer.
//                 // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; updating model");
//                 model = optim.step(config.learning_rate, model, grads);
//                 // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; model updated");
//
//                 if total_batch_iterations != 0 && total_batch_iterations % 20 == 0 {
//                     info!("e: {epoch}; saving checkpoint (total it: {total_batch_iterations})");
//                     model
//                         .clone()
//                         .save_file(
//                             artifact_sub_dir
//                                 .join(&format!("model-epoch-{epoch}-tit-{total_batch_iterations}")),
//                             &CompactRecorder::new(),
//                         )
//                         .expect("Trained model should be saved successfully");
//                     info!("e: {epoch}; checkpoint saved");
//                 }
//                 total_batch_iterations += 1;
//
//                 drop(loss);
//                 let () = AutoB::sync(&train_device);
//                 let () = AutoB::memory_cleanup(&train_device);
//                 // return Ok(());
//             }
//             drop(caches);
//             debug!("e: {epoch}; end of epoch");
//             ()
//         }
//         info!("finished training");
//
//         info!("saving checkpoint");
//         model
//             .save_file(
//                 artifact_sub_dir.join(&format!(
//                     "model-final-epoch-{}-tit-{total_batch_iterations}",
//                     config.num_epochs
//                 )),
//                 &CompactRecorder::new(),
//             )
//             .expect("Trained model should be saved successfully");
//         info!("checkpoint saved");
//
//         ()
//     });
//     let (join1, join2) = tokio::join!(midi_reader_handle, epoch_builder_handle);
//     let () = join1??;
//     let () = join2??;
//
//     Ok(())
// }
