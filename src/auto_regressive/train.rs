use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::train::{
    MiniEpoch, SingleSong, midi_reader, mini_epoch_builder, prepare_patch,
};
use crate::auto_encoder::{Codebook, Encoder, SoftVqVaeModel};
use crate::auto_regressive::AutoRegressiveConfig;
use burn::optim::AdamWConfig;
use burn::prelude::*;
use burn::record::CompactRecorder;
use burn::tensor::backend::AutodiffBackend;
use burn_mamba::mamba2_block::Mamba2BlockCache;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::path::PathBuf;
use tensorboard_rs::summary_writer::SummaryWriter;
use tokio::sync::mpsc::{Receiver, Sender, channel};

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
    load_auto_regression_file: bool,
) -> crate::Result<()> {
    // tries to check the base artifact dir is correct
    let mut subdir_ext = String::new();
    let mut dir_increment = 0;
    let mut artifact_sub_dir;
    let log_topdir = "/shared/logs";
    let mut log_subdir;

    if load_auto_regression_file {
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
                subdir_ext = format!("--{dir_increment}");
                continue;
            }
            break;
        }
    }

    #[allow(unused_variables)]
    let sub_dir = ();

    if !load_auto_regression_file {
        let () = crate::utils::create_artifact_sub_dir(&artifact_sub_dir);
    }
    let () = config
        .save(artifact_sub_dir.join("config.json"))
        .expect("Config should be saved successfully");

    let train_device: <AutoB as Backend>::Device = Default::default();
    let inference_device: <AutoB::InnerBackend as Backend>::Device = Default::default();
    let () = AutoB::seed(&train_device, config.seed);
    let rng = ChaCha8Rng::seed_from_u64(config.seed);

    // a channel for each song, each with 16 parallel streams
    let (songs_tx, songs_rx): (Sender<SingleSong>, Receiver<SingleSong>) = channel::<SingleSong>(2);
    let midi_reader_handle = tokio::spawn(midi_reader(
        config.note_sequence_config.clone(),
        config.outer_io.clone(),
        rng.clone(),
        songs_tx,
    ));

    // a channel for each mini-epoch (a single or a couple of songs)
    let (mini_epoch_tx, mini_epoch_rx): (
        async_channel::Sender<MiniEpoch>,
        async_channel::Receiver<MiniEpoch>,
    ) = async_channel::bounded::<MiniEpoch>(2);
    let mini_epoch_builder_handle = tokio::spawn(mini_epoch_builder(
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
        if load_auto_regression_file {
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
        let mut checkpoint_timing = tokio::time::Instant::now();
        let mut cleanup_timing = tokio::time::Instant::now();
        let mut print_timing = tokio::time::Instant::now();
        while let Ok(lanes) =
            tokio::runtime::Handle::current().block_on(async { mini_epoch_rx.clone().recv().await })
        {
            epoch += 1;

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
                let cache = Mamba2BlockCache { conv, ssm };
                caches.push(cache);
            }
            // debug!("e: {epoch}; RAM MIDI data created");

            let patches_maxlen = lanes.channels[0].len();
            let mut max_patch_index = 1;
            for i in 0.. {
                if i + 1 > max_patch_index
                    || i > patches_maxlen
                    || i >= config.max_consecutive_inner_patches
                {
                    break;
                }

                // the ticks must be patched, then encoded, codebooked into latents and then patched again.
                // those tensors don't yet require grads, but they are still done on the non-autodiff device
                let mut inner_patch_latents = vec![];
                for j in 0..config.inner_patch_dim {
                    let channels_ipatch: Tensor<AutoB::InnerBackend, 3> = prepare_patch(
                        &lanes,
                        i * config.inner_patch_dim + j,
                        &config.outer_io,
                        &train_device,
                    );
                    assert_eq!(
                        [16, config.outer_io.patch_dim, config.outer_io.io_dim()],
                        channels_ipatch.dims()
                    );

                    let z_hat: Tensor<AutoB::InnerBackend, 2> =
                        encoder_model.forward(channels_ipatch);
                    let (_probs, z): (_, Tensor<AutoB::InnerBackend, 2>) =
                        codebook_model.forward(z_hat);
                    assert_eq!([16, config.outer_io.latent_dim], z.dims());

                    inner_patch_latents.push(z);
                }
                let inner_patch_latents: Tensor<AutoB::InnerBackend, 3> =
                    Tensor::stack(inner_patch_latents, 1);
                assert_eq!(
                    [16, config.inner_patch_dim, config.outer_io.latent_dim],
                    inner_patch_latents.dims()
                );

                // transfer over to the autodiff device
                let patch_latents: Tensor<AutoB, 3> =
                    Tensor::from_data(inner_patch_latents.into_data(), &train_device);

                let (output, caches_) = model.forward_regression(
                    patch_latents,
                    caches,
                    config.model.inner_io.clone(),
                    Some(config.chunk_size),
                );
                // detach caches (and unset require_grad)
                // ie. caches should be the same as inputs (not params)
                let mut detached_cache = vec![];
                for cache in caches_ {
                    detached_cache.push(Mamba2BlockCache {
                        // 3.. 2.. 1.. detach!
                        // TODO: detach after require_grad unset may be redundant
                        conv: cache.conv.set_require_grad(false).detach(),
                        ssm: cache.ssm.set_require_grad(false).detach(),
                    });
                }
                caches = detached_cache;

                let f32_loss = output.loss.clone().detach().into_scalar().to_f32();
                let loss: Tensor<AutoB, 1> = output.loss;
                assert_eq!([1], loss.dims());

                // TODO: have an accuracy measure? Or an actual loss decision
                if f32_loss <= 8_000. {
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
                    log_writer.add_scalars(
                        &log_subdir.to_string_lossy().to_string(),
                        &log_write,
                        total_batch_iterations,
                    );
                    // note: tensorboard flush may be delayed
                }

                if print_timing.elapsed() > std::time::Duration::from_secs(5) {
                    print_timing = tokio::time::Instant::now();
                    log::info!(
                        "e: {epoch}; it {}/{max_patch_index}; loss: {:.4}; grads: {grads_len};",
                        i + 1,
                        loss.clone().detach().into_scalar(),
                    );
                }

                // Update the model using the optimizer.
                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; updating model");
                use burn::optim::Optimizer;
                model = optim.step(config.learning_rate, model, grads);
                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; model updated");

                if checkpoint_timing.elapsed() > tokio::time::Duration::from_mins(15)
                    || total_batch_iterations == 0
                {
                    log::info!(
                        "e: {epoch}; saving checkpoint (total it: {total_batch_iterations})"
                    );
                    model
                        .clone()
                        .save_file(
                            artifact_sub_dir
                                .join(&format!("model-epoch-{epoch}-tit-{total_batch_iterations}")),
                            &CompactRecorder::new(),
                        )
                        .expect("Trained model should be saved successfully");
                    log::info!("e: {epoch}; checkpoint saved");
                }
                total_batch_iterations += 1;

                drop(loss);

                if cleanup_timing.elapsed() > std::time::Duration::from_secs(30) {
                    cleanup_timing = tokio::time::Instant::now();
                    let () = AutoB::graph_cleanup();
                    let () = AutoB::sync(&train_device);
                    let () = AutoB::memory_cleanup(&train_device);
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
