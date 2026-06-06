use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::ChannelsNotes;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::train::{midi_reader_worker, mini_epoch_builder_worker, MiniEpoch};
use crate::auto_encoder::{Codebook, Encoder, SoftVqVaeModel};
use crate::auto_regressive::AutoRegressiveConfig;
use crate::utils::unset_grad_and_detach;
use burn::optim::AdamWConfig;
use burn::prelude::*;
use burn::record::CompactRecorder;
use burn::tensor::backend::AutodiffBackend;
use burn_mamba::mamba2_block::{Mamba2BlockCache, Mamba2BlockCacheConfig};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::path::PathBuf;
use tensorboard_rs::summary_writer::SummaryWriter;
use tokio::sync::mpsc::{channel, Receiver, Sender};

#[derive(Config, Debug)]
pub struct TrainingConfig {
    pub model: AutoRegressiveConfig,

    /// Configuration needed by the AutoEncoder.
    pub auto_encoder_model: crate::auto_encoder::SoftVqVaeConfig,

    /// The filename path for the auto-encoder model.
    ///
    /// e.g. `/some/path/auto-encoder-model` (without extension).
    pub outer_auto_encoder_filename_path: String,

    /// Mostly about how ticks are normalized in time and quantized.
    ///
    /// Configuration needed by the AutoEncoder.
    pub note_sequence_config: NoteSequenceConfig,

    /// Configuration needed by the AutoEncoder.
    pub outer_io: OuterConfig,

    pub optimizer: AdamWConfig,

    #[config(default = 2)]
    pub num_epochs: usize,

    #[config(default = 1)]
    pub batch_size: usize,

    /// How many inner (latent) timesteps are trained as a sequence (in parallel).
    ///
    /// Each inner timestep refers to the latent representation of a set of an "outer" patch: [`OuterConfig::patch_dim`].
    /// E.g. for `patch_dim`=32 on the AutoEncoder, then 32 quantized ticks become a single latent timestep by the AutoEncoder.
    /// For `inner_patch_dim`=8, then a sequence of 8 latent timestep are trained together as a sequence.
    /// This roughly means that 32*8=256 quantized (outer) ticks would be trained together.
    #[config(default = 8)]
    pub inner_patch_dim: usize,

    /// Maximum amount of mini-batches.
    ///
    /// Each mini-batch sequentially follows from the previous one.
    #[config(default = 1)]
    pub max_consecutive_inner_patches: usize,

    #[config(default = 32)]
    pub chunk_size: usize,

    #[config(default = 0)]
    pub seed: u64,

    #[config(default = 1.0e-4)]
    pub learning_rate: f64,
}

pub async fn train<AutoB: AutodiffBackend>(
    sub_dir: &str,
    config: TrainingConfig,
    load_auto_regressive_file: bool,
) -> crate::Result<()> {
    // tries to check the base artifact dir is correct
    let mut dir_increment = 0;
    let mut subdir_ext = format!("--{dir_increment:03}");
    let mut artifact_sub_dir;
    let log_topdir = "/shared/logs";
    let mut log_subdir;

    if load_auto_regressive_file {
        artifact_sub_dir = crate::utils::get_sub_dir(&format!("{sub_dir}{subdir_ext}"));
        log_subdir = PathBuf::from(log_topdir).join(&format!("{sub_dir}{subdir_ext}"));
    } else {
        // always tries to create a new empty directory
        loop {
            artifact_sub_dir = crate::utils::get_sub_dir(&format!("{sub_dir}{subdir_ext}"));
            log_subdir = PathBuf::from(log_topdir).join(&format!("{sub_dir}{subdir_ext}"));
            if tokio::fs::try_exists(&artifact_sub_dir).await?
                || tokio::fs::try_exists(&log_subdir).await?
            {
                dir_increment += 1;
                subdir_ext = format!("--{dir_increment:03}");
                continue;
            }
            break;
        }
    }

    #[allow(unused_variables)]
    let sub_dir = ();

    if !load_auto_regressive_file {
        let () = crate::utils::create_artifact_sub_dir(&artifact_sub_dir);
    }
    let () = config
        .save(artifact_sub_dir.join("auto-regressive-config.json"))
        .expect("Config should be saved successfully");

    let train_device: <AutoB as Backend>::Device = Default::default();
    let inference_device: <AutoB::InnerBackend as Backend>::Device = Default::default();
    let () = AutoB::seed(&train_device, config.seed);
    let () = <AutoB::InnerBackend as Backend>::seed(&inference_device, config.seed);
    let rng = ChaCha8Rng::seed_from_u64(config.seed);

    // a channel for each song, each with 16 parallel streams
    let (songs_tx, songs_rx): (
        async_channel::Sender<ChannelsNotes>,
        async_channel::Receiver<ChannelsNotes>,
    ) = async_channel::bounded::<ChannelsNotes>(2);
    let midi_reader_handle = tokio::spawn(midi_reader_worker(
        config.note_sequence_config.clone(),
        config.outer_io.clone(),
        rng.clone(),
        true,
        true,
        songs_tx,
    ));

    // a channel for each mini-epoch (a single or a couple of songs)
    let (mini_epoch_tx, mini_epoch_rx): (
        async_channel::Sender<MiniEpoch>,
        async_channel::Receiver<MiniEpoch>,
    ) = async_channel::bounded::<MiniEpoch>(2);
    let mini_epoch_builder_handle = tokio::spawn(mini_epoch_builder_worker(
        config.outer_io.clone(),
        songs_rx,
        mini_epoch_tx,
    ));

    let () = tokio::task::block_in_place(move || {
        let mut log_writer = SummaryWriter::new(&(log_topdir.to_string()));

        let (encoder_model, codebook_model): (
            Encoder<AutoB::InnerBackend>,
            Codebook<AutoB::InnerBackend>,
        ) = {
            let mut auto_encoder_model: SoftVqVaeModel<AutoB::InnerBackend> =
                config.auto_encoder_model.init(&inference_device);
            auto_encoder_model = auto_encoder_model
                .load_file(
                    config.outer_auto_encoder_filename_path,
                    &CompactRecorder::new(),
                    &inference_device,
                )
                .expect("Model should be loaded successfully");
            let SoftVqVaeModel {
                encoder,
                codebook,
                decoder,
            } = auto_encoder_model;
            drop(decoder);
            (encoder, codebook)
        };

        let mut model = config.model.init::<AutoB>(&train_device);
        if load_auto_regressive_file {
            model = model
                .load_file(
                    artifact_sub_dir.join(&format!("model-init")),
                    &CompactRecorder::new(),
                    &train_device,
                )
                .expect("Model should be loaded successfully");
            log::info!("model-init loaded");
        }

        let mut optim = config
            .optimizer
            .init::<AutoB, crate::auto_regressive::AutoRegressive<AutoB>>();

        let mut epoch = 0;
        let mut total_batch_iterations = 0;
        let mut last_total_batch_iterations = 0;
        let mut checkpoint_timing = tokio::time::Instant::now();
        let mut cleanup_timing = tokio::time::Instant::now();
        let mut print_timing = tokio::time::Instant::now();
        while let Ok(mini_epoch) =
            tokio::runtime::Handle::current().block_on(async { mini_epoch_rx.clone().recv().await })
        {
            epoch += 1;

            // prepare cache (once per epoch)
            let mut caches: Vec<Mamba2BlockCache<AutoB>> = Vec::with_capacity(config.model.n_layer);
            for _ in 0..config.model.n_layer {
                let cache: Mamba2BlockCache<AutoB> = Mamba2BlockCacheConfig::new(
                    config.batch_size,
                    config.model.mamba_block.clone(),
                )
                    .init(&train_device);
                caches.push(cache);
            }
            let mut encoder_caches: Vec<Mamba2BlockCache<AutoB::InnerBackend>> =
                Vec::with_capacity(config.auto_encoder_model.encoder.n_layer);
            for _ in 0..config.auto_encoder_model.encoder.n_layer {
                let cache: Mamba2BlockCache<AutoB::InnerBackend> = Mamba2BlockCacheConfig::new(
                    16,
                    config.auto_encoder_model.encoder.mamba_block.clone(),
                )
                    .init(&inference_device);
                encoder_caches.push(cache);
            }
            // debug!("e: {epoch}; RAM MIDI data created");

            let patches_maxlen = mini_epoch.channels[0].len();
            let mut max_patch_index = 1;
            for i in 0.. {
                if i + 1 > max_patch_index
                    // TODO: check if tail patches are missed?
                    || (i + 1) * config.inner_patch_dim > patches_maxlen
                    || i >= config.max_consecutive_inner_patches
                {
                    break;
                }

                // the ticks must be patched, then encoded, codebooked into latents and then patched again.
                // those tensors don't yet require grads, but they are still done on the non-autodiff device
                let mut inner_patch_latents = vec![];
                for j in 0..config.inner_patch_dim {
                    let channels_ipatch: Tensor<AutoB::InnerBackend, 3> = mini_epoch
                        .single_patch_to_tensor(
                            i * config.inner_patch_dim + j,
                            &config.outer_io,
                            &inference_device,
                        );
                    // TODO: although dim0=16, this is still batch_size=1 (for the auto-regressive model)
                    assert_eq!(
                        [16, config.outer_io.patch_dim, config.outer_io.io_dim()],
                        channels_ipatch.dims()
                    );

                    let (z_hat, encoder_caches_): (
                        Tensor<AutoB::InnerBackend, 2>,
                        Vec<Mamba2BlockCache<AutoB::InnerBackend>>,
                    ) = encoder_model.forward_with_caches(channels_ipatch, encoder_caches, None);
                    encoder_caches = unset_grad_and_detach(encoder_caches_);
                    let (_probs, z): (_, Tensor<AutoB::InnerBackend, 2>) =
                        codebook_model.forward(z_hat);
                    // TODO: although dim0=16, this is still batch_size=1 (for the auto-regressive model)
                    assert_eq!([16, config.outer_io.latent_dim], z.dims());

                    inner_patch_latents.push(z);
                }
                let inner_patch_latents: Tensor<AutoB::InnerBackend, 3> =
                    Tensor::stack(inner_patch_latents, 0);
                // TODO: although dim0=16, this is still batch_size=1 (for the auto-regressive model)
                assert_eq!(
                    [config.inner_patch_dim, 16, config.outer_io.latent_dim],
                    inner_patch_latents.dims()
                );
                let inner_patch_latents = inner_patch_latents
                    .reshape([config.inner_patch_dim, 16 * config.outer_io.latent_dim]);
                let inner_patch_latents = inner_patch_latents.unsqueeze_dim(0);
                // TODO: only batch_size=1 available for now
                // for batching: do this in loop and stack vectors into dim0 (before unsqueeze)
                //
                // other related ideas:
                // - use another auto-encoder to encode the 16 streams of latents into a single latent stream
                // - adopt mamba3 and mess with the MIMO part of it, making a new stream dimension for the input
                // - possibly combine the above two..? and leave auto-regressive with a single latent stream.
                assert_eq!(
                    [1, config.inner_patch_dim, 16 * config.outer_io.latent_dim],
                    inner_patch_latents.dims()
                );
                // log::info!("{:?}", config.model.inner_io);
                assert_eq!(
                    16 * config.outer_io.latent_dim,
                    config.model.inner_io.io_dim()
                );

                // transfer over to the autodiff device
                let patch_latents: Tensor<AutoB, 3> =
                    Tensor::from_data(inner_patch_latents.into_data(), &train_device);
                patch_latents.to_data().into_vec::<f32>();

                let (output, caches_) = model.forward_regression(
                    patch_latents,
                    caches,
                    config.model.inner_io.clone(),
                    Some(config.chunk_size),
                );
                caches = unset_grad_and_detach(caches_);

                let f32_loss = output.loss.clone().detach().into_scalar().to_f32();
                let loss: Tensor<AutoB, 1> = output.loss;
                assert_eq!([1], loss.dims());

                // note: ad-hoc accuracy, assuming 0% is a random-guess at an iid z-score normalized latent data
                let acc = crate::loss::mdn::acc(f32_loss);
                let acc_perc = acc * 100.;
                let mini_epoch_progress =
                    (i * config.inner_patch_dim) as f32 / patches_maxlen as f32;
                let mini_epoch_progress_perc = mini_epoch_progress * 100.;
                // required_acc_perc grows from ~0% to ~80%.
                let required_acc_perc = f32::sqrt(256. * mini_epoch_progress_perc) * 0.5;
                // mini_epoch@1% requires acc@8%
                // mini_epoch@2% requires acc@11%
                // mini_epoch@5% requires acc@18%
                // mini_epoch@10% requires acc@25%
                // mini_epoch@25% requires acc@40%
                // mini_epoch@50% requires acc@56%
                // mini_epoch@75% requires acc@69% nice
                // mini_epoch@100% requires acc@80%
                if acc_perc >= required_acc_perc.clamp(0., 80.) {
                    max_patch_index += 1;
                }

                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; calculating gradients");
                let grads = loss.backward();
                let grads = burn::optim::GradientsParams::from_grads(grads, &model);
                let grads_len = grads.len();

                // tensorboard logging
                {
                    let mut log_write: HashMap<String, f32> = HashMap::new();
                    log_write.insert("loss".into(), f32_loss);
                    log_write.insert("acc".into(), acc_perc);
                    log_writer.add_scalars(
                        &log_subdir.to_string_lossy().to_string(),
                        &log_write,
                        total_batch_iterations,
                    );
                    // note: tensorboard flush may be delayed
                }

                let print_loss =
                    |i: usize,
                     total_batch_iterations: usize,
                     last_total_batch_iterations: &mut usize| {
                        log::info!(
                            "e: {epoch}; it {}/{max_patch_index}; loss/acc: {f32_loss:.4}/{:.1}; grads: {grads_len}; steps/min: {:.2}",
                            i + 1,
                            acc_perc,
                            (total_batch_iterations - *last_total_batch_iterations) as f32 * 60.
                                / 5.
                        );
                        *last_total_batch_iterations = total_batch_iterations;
                    };
                if print_timing.elapsed() > std::time::Duration::from_secs(5) {
                    print_timing = tokio::time::Instant::now();
                    print_loss(i, total_batch_iterations, &mut last_total_batch_iterations);
                }

                // Update the model using the optimizer.
                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; updating model");
                use burn::optim::Optimizer;
                model = optim.step(config.learning_rate, model, grads);
                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; model updated");

                if checkpoint_timing.elapsed() > tokio::time::Duration::from_mins(15)
                    || total_batch_iterations == 0
                {
                    checkpoint_timing = tokio::time::Instant::now();
                    model
                        .clone()
                        .save_file(
                            artifact_sub_dir
                                .join(&format!("model-epoch-{epoch}-tit-{total_batch_iterations}")),
                            &CompactRecorder::new(),
                        )
                        .expect("Trained model should be saved successfully");
                    print_loss(i, total_batch_iterations, &mut last_total_batch_iterations);
                    log::info!("e: {epoch}; checkpoint saved");
                }
                total_batch_iterations += 1;

                drop(loss);

                if cleanup_timing.elapsed() > std::time::Duration::from_secs(30) {
                    cleanup_timing = tokio::time::Instant::now();
                    let () = AutoB::graph_cleanup();
                    // let () = AutoB::sync(&train_device);
                    // let () = AutoB::memory_cleanup(&train_device);
                    log_writer.flush(); // ensure the tensorboard log is sometimes flushed
                }
            }
            drop(caches);
            // log::debug!("e: {epoch}; end of epoch");
        }
        log::info!("finished training");

        log::info!("saving checkpoint");
        model
            .save_file(
                artifact_sub_dir.join(&format!(
                    "model-final-epoch-{}-tit-{total_batch_iterations}",
                    config.num_epochs
                )),
                &CompactRecorder::new(),
            )
            .expect("Trained model should be saved successfully");
        log::info!("checkpoint saved");

        ()
    });
    let (join1, join2) = tokio::join!(midi_reader_handle, mini_epoch_builder_handle);
    let () = join1??;
    let () = join2??;

    Ok(())
}
