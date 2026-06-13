use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::ChannelsNotes;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::train::{MiniEpoch, midi_reader_worker, mini_epoch_builder_worker};
use crate::auto_encoder::{Codebook, Decoder, Encoder, SoftVqVaeConfig, SoftVqVaeModel};
use crate::auto_regressive::generation::GenerationConfig;
use crate::auto_regressive::{AutoRegressive, AutoRegressiveConfig};
use crate::cli::AppArgs;
use crate::utils::cache::unset_grad_and_detach;
use burn::module::AutodiffModule;
use burn::optim::AdamWConfig;
use burn::prelude::*;
use burn::{
    data::dataloader::Progress,
    train::metric::{IterationSpeedMetric, LossInput, LossMetric, Metric, MetricMetadata, Numeric},
};
use burn_mamba::mamba3::single_ssd::cache;
use burn_mamba::prelude::*;
use burn_mamba::utils::{ConstantLr, Lr};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use tensorboard_rs::summary_writer::SummaryWriter;

/// Training-side configuration for the auto-regressive model.
///
/// The AR **model** config ([`AutoRegressiveConfig`]) is persisted separately
/// (`model_config.json`); the trained auto-encoder is loaded from the
/// `--ae-artifacts-path` directory (its model + `model_config.json`).
#[derive(Config, Debug)]
pub struct TrainingConfig {
    /// Mostly about how ticks are normalized in time and quantized.
    pub note_sequence_config: NoteSequenceConfig,

    /// Configuration needed by the AutoEncoder data pipeline.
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

    /// Nominal/legacy learning rate. Superseded by [`Self::lr`] (the schedule)
    /// for the actual per-step rate; kept for back-compat of persisted configs.
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,

    /// Learning-rate schedule driving the per-step rate (cosine annealing with
    /// linear warmup, etc). Defaults to a constant rate so existing configs
    /// behave unchanged; override in `_main/config/auto_regressive/a.rs`.
    #[config(default = "Lr::Constant(ConstantLr::new())")]
    pub lr: Lr,

    /// How often (seconds) to checkpoint model+optim and emit a generated sample.
    #[config(default = 300)]
    pub checkpoint_secs: u64,

    /// Rollout length (outer-patches) for the periodic generated `.mid` samples.
    #[config(default = 8)]
    pub sample_max_steps: usize,
}

pub async fn train(
    training_config: TrainingConfig,
    model_config: AutoRegressiveConfig,
    train_device: Device,
    app_args: &AppArgs,
) -> crate::Result<()> {
    let config = training_config;
    // persist the configs into the artifacts directory.
    app_args.save_training_config(&config);
    app_args.save_model_config(&model_config);

    // the trained auto-encoder lives in the --ae-artifacts-path directory.
    let ae_config: SoftVqVaeConfig = app_args
        .load_ae_model_config::<SoftVqVaeConfig>()
        .expect("no auto-encoder ae-model_config.json found in the AE artifacts directory");

    let log_dir = app_args.artifacts_path.join("tensorboard");
    std::fs::create_dir_all(&log_dir).ok();

    let mut inference_device = train_device.clone().inner();
    crate::utils::device::configure_dtype(&mut inference_device);
    inference_device.seed(config.seed);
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
        let mut rng = rng;
        let log_dir_str = log_dir.to_string_lossy().to_string();
        let mut log_writer = SummaryWriter::new(&log_dir_str);

        // load the trained auto-encoder (encoder + codebook for training,
        // decoder kept for the periodic generated samples).
        let ae_model: SoftVqVaeModel = app_args
            .load_ae_model(&ae_config, &inference_device)
            .expect("no trained auto-encoder model found in the AE artifacts directory");
        let encoder_model: &Encoder = &ae_model.encoder;
        let codebook_model: &Codebook = &ae_model.codebook;

        // load (or init and save) the AR model and its optimizer.
        let mut model: AutoRegressive = app_args.load_or_save_model(&model_config, &train_device);
        log::info!("Number of parameters: {}", model.num_params());
        let mut optim = app_args.load_or_save_optim::<AutoRegressive>(&config.optimizer);

        let mut loss_metric = LossMetric::new();
        let mut iter_speed_metric = IterationSpeedMetric::new();
        let mut metric_meta = MetricMetadata {
            progress: Progress::new(0, 1),
            global_progress: Progress::new(0, 1),
            iteration: Some(0),
            lr: Some(config.lr.get_lr(0)),
        };

        let mut epoch = 0;
        let mut total_batch_iterations = 0;
        let mut checkpoint_timing = tokio::time::Instant::now();
        let mut cleanup_timing = tokio::time::Instant::now();
        let mut mini_epochs = Vec::with_capacity(config.batch_size);
        log::info!("starting training loop");
        while let Ok(mini_epoch) =
            tokio::runtime::Handle::current().block_on(async { mini_epoch_rx.clone().recv().await })
        {
            if mini_epochs.len() < config.batch_size {
                if epoch == 0 {
                    log::info!("added mini epoch");
                }
                mini_epochs.push(mini_epoch);
                continue;
            }
            epoch += 1;
            if epoch > config.num_epochs {
                break;
            }

            // prepare cache (once per epoch)
            let mut caches: Mamba3Caches =
                cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
                    model_config.n_layer,
                    config.batch_size,
                    model_config.mamba_block.clone(),
                )
                .init(&train_device)
                .into();
            let mut encoder_caches: Mamba3Caches =
                cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
                    ae_config.encoder.n_layer,
                    config.batch_size * 16,
                    ae_config.encoder.mamba_block.clone(),
                )
                .init(&inference_device)
                .into();
            // debug!("e: {epoch}; RAM MIDI data created");

            let patches_maxlen = mini_epochs.iter().map(|mini_epoch| mini_epoch.channels[0].len()).min().unwrap();
            let mut max_patch_index = 1;
            for i in 0.. {
                if i + 1 > max_patch_index
                    // TODO: check if tail patches are missed?
                    || (i + 1) * config.inner_patch_dim > patches_maxlen
                    || i >= config.max_consecutive_inner_patches
                {
                    break;
                }

                // Encode each outer patch into its **per-tick** latents and
                // concatenate them into one long latent sequence; the AR models
                // it tick-by-tick (one latent-vector per channel per tick).
                let mut per_patch_latents = vec![]; // each [b*16, patch_dim, latent]
                for j in 0..config.inner_patch_dim {
                    let mut channels_ipatches = Vec::with_capacity(config.batch_size);
                    for _b in 0..config.batch_size {
                        let channels_ipatch: Tensor<3> = mini_epoch.single_patch_to_tensor(
                            i * config.inner_patch_dim + j,
                            &config.outer_io,
                            &inference_device,
                        );
                        assert_eq!(
                            [16, config.outer_io.patch_dim, config.outer_io.io_dim()],
                            channels_ipatch.dims()
                        );
                        channels_ipatches.push(channels_ipatch);
                    }
                    let channels_ipatches = Tensor::cat(channels_ipatches, 0);
                    assert_eq!(
                        [config.batch_size * 16, config.outer_io.patch_dim, config.outer_io.io_dim()],
                        channels_ipatches.dims()
                    );

                    let (z_hat, encoder_caches_): (Tensor<3>, Mamba3Caches) =
                        encoder_model.forward_with_caches(channels_ipatches, encoder_caches, None);
                    encoder_caches = unset_grad_and_detach(encoder_caches_);
                    let (_probs, z): (_, Tensor<3>) = codebook_model.forward(z_hat);
                    assert_eq!(
                        [
                            config.batch_size * 16,
                            config.outer_io.patch_dim,
                            config.outer_io.latent_dim
                        ],
                        z.dims()
                    );
                    per_patch_latents.push(z);
                }
                // [b*16, T, latent] with T = inner_patch_dim * patch_dim consecutive ticks.
                let t = config.inner_patch_dim * config.outer_io.patch_dim;
                let inner_patch_latents = Tensor::cat(per_patch_latents, 1);
                assert_eq!(
                    [config.batch_size * 16, t, config.outer_io.latent_dim],
                    inner_patch_latents.dims()
                );
                // re-layout to the AR input [b, T, 16*latent]: the 16 channels (in
                // the batch-major `b*16` dim) move into the per-tick feature vector.
                let inner_patch_latents = inner_patch_latents
                    .reshape([config.batch_size, 16, t, config.outer_io.latent_dim])
                    .permute([0, 2, 1, 3]) // [b, T, 16, latent]
                    .reshape([config.batch_size, t, 16 * config.outer_io.latent_dim]);
                assert_eq!(
                    [config.batch_size, t, 16 * config.outer_io.latent_dim],
                    inner_patch_latents.dims()
                );
                assert_eq!(
                    16 * config.outer_io.latent_dim,
                    model_config.inner_io.io_dim()
                );

                // transfer over to the autodiff device
                assert!(
                    !inner_patch_latents.device().is_autodiff(),
                    "uses into_data, autodiff device is not allowed"
                );
                let patch_latents: Tensor<3> =
                    Tensor::from_data(inner_patch_latents.into_data(), &train_device);
                patch_latents.to_data().into_vec::<f32>();

                if epoch == 1 {
                    log::info!("forward training (first epoch)");
                }
                let (output, caches_) = model.forward_regression(
                    patch_latents,
                    caches,
                    model_config.inner_io.clone(),
                    Some(config.chunk_size),
                );
                caches = unset_grad_and_detach(caches_);

                let f32_loss = output.loss.clone().detach().into_scalar::<f32>().to_f32();
                let loss: Tensor<1> = output.loss;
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
                if epoch == 1 {
                    log::info!("calculating backwards (first epoch)");
                }
                let grads = loss.backward();
                let grads = burn::optim::GradientsParams::from_grads(grads, &model);
                let grads_len = grads.len();

                // per-step learning rate from the schedule (warmup + cosine decay).
                // `total_batch_iterations` is the global, 0-indexed optimizer step.
                let lr = config.lr.get_lr(total_batch_iterations);

                // tensorboard logging
                {
                    let mut log_write: HashMap<String, f32> = HashMap::new();
                    log_write.insert("loss".into(), f32_loss);
                    log_write.insert("acc".into(), acc_perc);
                    log_write.insert("lr".into(), lr as f32);
                    log_writer.add_scalars("metrics", &log_write, total_batch_iterations);
                    // note: tensorboard flush may be delayed
                }

                // structured loss / iteration-speed metrics (burn-mamba style).
                metric_meta.iteration = Some(total_batch_iterations + 1);
                metric_meta.lr = Some(lr);
                metric_meta.progress.items_processed += 1;
                metric_meta.global_progress.items_processed += 1;
                loss_metric.update(&LossInput::new(loss.clone()), &metric_meta);
                iter_speed_metric.update(&(), &metric_meta);
                log::info!(
                    "e {epoch}/{}; it {}/{max_patch_index}; loss {:.4} (acc {acc_perc:.1}%); lr {:.2e}; grads {grads_len}; it/s {:.2}",
                    config.num_epochs,
                    i + 1,
                    loss_metric.value().current(),
                    lr,
                    iter_speed_metric.value().current(),
                );

                // Update the model using the optimizer.
                use burn::optim::Optimizer;
                model = optim.step(lr, model, grads);

                // Periodically checkpoint model + optimizer and emit a generated
                // `.mid` sample so quality can be watched over time.
                if checkpoint_timing.elapsed()
                    > std::time::Duration::from_secs(config.checkpoint_secs)
                    || total_batch_iterations == 0
                {
                    checkpoint_timing = tokio::time::Instant::now();
                    app_args.save_model(&model);
                    app_args.save_optim(&optim);

                    let gen_config = GenerationConfig::new(
                        model_config.clone(),
                        ae_config.clone(),
                        String::new(),
                        String::new(),
                        config.note_sequence_config.clone(),
                        config.outer_io.clone(),
                    )
                    .with_batch_size(1)
                    .with_max_steps(config.sample_max_steps)
                    .with_items(1)
                    .with_seed(config.seed);
                    let sample_dir = app_args
                        .artifacts_path
                        .join(format!(
                            "{}sample-e{epoch}-it{total_batch_iterations}",
                            app_args.prefix()
                        ));
                    crate::auto_regressive::generation::generate_songs(
                        &ae_model.encoder,
                        &ae_model.codebook,
                        &ae_model.decoder,
                        &model.valid(),
                        &gen_config,
                        &inference_device,
                        &sample_dir,
                        &mut rng,
                    );
                    log::info!("e: {epoch}; checkpoint + generated sample saved to {sample_dir:?}");
                }
                total_batch_iterations += 1;

                drop(loss);

                if cleanup_timing.elapsed() > std::time::Duration::from_secs(30) {
                    cleanup_timing = tokio::time::Instant::now();
                    // let () = AutoB::graph_cleanup();
                    // let () = AutoB::sync(&train_device);
                    // let () = AutoB::memory_cleanup(&train_device);
                    log_writer.flush(); // ensure the tensorboard log is sometimes flushed
                }
            }
            drop(caches);
            mini_epochs.clear();
            // log::debug!("e: {epoch}; end of epoch");
        }
        log::info!("finished training");

        log::info!("saving final checkpoint");
        app_args.save_model(&model);
        app_args.save_optim(&optim);
        log::info!("checkpoint saved");

        ()
    });
    // the data workers loop forever; stop them now that training has finished.
    midi_reader_handle.abort();
    mini_epoch_builder_handle.abort();

    Ok(())
}
