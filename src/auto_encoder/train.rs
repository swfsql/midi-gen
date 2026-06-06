use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::ChannelsNotes;
use crate::auto_encoder::note_sequence::NoteSequence;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::note_sequence::SingleTickNotes;
use crate::auto_encoder::SoftVqVaeConfig;
use crate::utils::unset_grad_and_detach;
use crate::Error;
use burn::optim::AdamWConfig;
use burn::prelude::*;
use burn::record::CompactRecorder;
use burn::tensor::backend::AutodiffBackend;
use burn_mamba::mamba2_block::{Mamba2BlockCache, Mamba2BlockCacheConfig};
use midly::Smf;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::path::PathBuf;
use tensorboard_rs::summary_writer::SummaryWriter;
use tokio::sync::mpsc::{channel, Receiver, Sender};

// TODO: allow appending multiple songs as a single training sequence
// currently, only one song is added as a training sequence (with the tail ticks of the song being lost)
// TODO: allow songs to be trained in parallel
// currently, a song is split in 16 parts and those are trained in parallel. There could be more songs, eg 4*16.
#[derive(Config, Debug)]
pub struct TrainingConfig {
    /// Required information for the AutoEncoder itself.
    ///
    /// Many settings come from [`Self::io`].
    pub model: SoftVqVaeConfig,

    /// Mostly about how ticks are normalized in time and quantized.
    pub note_sequence_config: NoteSequenceConfig,

    pub outer_io: OuterConfig,

    #[config(default = 32)]
    pub chunk_size: usize,

    #[config(default = 1)]
    pub batch_size: usize,

    pub optimizer: AdamWConfig,

    #[config(default = 2)]
    pub num_epochs: usize,

    /// Maximum amount of patches.
    ///
    /// Each patch sequentially follows from the previous one.
    #[config(default = 1)]
    pub max_consecutive_patches: usize,

    #[config(default = 0)]
    pub seed: u64,

    #[config(default = 1.0e-4)]
    pub learning_rate: f64,
}

// /// Represents a single song, with it's 16 channels in parallel.
// #[derive(Default, Clone, derive_new::new)]
// pub struct SingleSong {
//     /// Each channel is divided in sequential quantized ticks.
//     ///
//     /// All channels have the same length of notes.
//     pub channels: [Vec<SingleTickNotes>; 16],
// }

/// Emits [`SingleSong`]s.
///
/// MIDI channel positions are shuffled, except for the drums channel.
pub async fn midi_reader_worker(
    note_sequence_config: NoteSequenceConfig,
    io_config: OuterConfig,
    mut rng: ChaCha8Rng,
    shuffle_songs: bool,
    shuffle_channels: bool,
    songs_tx: async_channel::Sender<ChannelsNotes>,
) -> Result<(), Error> {
    let mut songs = vec![];
    for entry in glob::glob(crate::MIDI_FILES_PATTERN)? {
        let path = entry?;
        let filename = path.file_name().unwrap().to_string_lossy();
        let bytes = tokio::fs::read(&path).await?;
        let smf = Smf::parse(&bytes)?;
        songs.push((filename.to_string(), smf.make_static()));
    }

    'outer: loop {
        // shuffle songs' order
        if shuffle_songs {
            songs.shuffle(&mut rng);
        }
        for song in songs.iter() {
            log::info!("sending song {}", song.0);
            let mut note_sequence = crate::auto_encoder::note_sequence::notes_sequence(
                song.1.clone(),
                &note_sequence_config,
                &io_config,
            );

            let mut note_sequence_: Vec<_> =
                note_sequence.channels.into_iter().enumerate().collect();
            if shuffle_channels {
                // shuffle channel positions (except drums at channel 9)
                let () = note_sequence_.shuffle(&mut rng);
                let drum_index = note_sequence_.iter().find(|(i, _note)| *i == 9).unwrap().0;
                note_sequence_.swap(drum_index, 9);
            }

            let mut channels = core::array::from_fn(|_| NoteSequence::default());
            for i in 0..16 {
                let notes = core::mem::take(&mut note_sequence_[i].1);
                core::mem::replace(&mut channels[i], notes);
            }
            if let Err(_err) = songs_tx.send(ChannelsNotes { channels }).await {
                break 'outer;
            }
        }
    }
    Ok(())
}

// TODO: when the batch_size is implemented, the layer0 won't have only a size of 16
/// batch_size * 16 lanes > sub-lane > chunks of exact patch_dim.

/// Represents a [`SingleSong`], with it's 16 channels in parallel.
/// The notes are chunked as patches.
#[derive(Default, Clone, derive_new::new)]
pub struct MiniEpoch {
    /// Each channel is divided in sequential patches (or batches).
    ///
    /// All channels have the same length of note patches.
    pub channels: [Vec<NotesPatch>; 16],
}

impl MiniEpoch {
    /// Replicates a single notes_patch to all 16 MIDI channels,
    /// each as a single starting chunk.
    pub fn from_single_notes_patch(notes_patch: NotesPatch) -> Self {
        Self {
            channels: core::array::from_fn(|_i| vec![notes_patch.clone()]),
        }
    }

    pub fn from_single_song(song: &ChannelsNotes, io_config: &OuterConfig) -> Self {
        let lanes = song;

        // split each lane into sub-batches: lane > sub-lane > chunks of exact patch_dim.
        let mut level0_lanes: MiniEpoch = MiniEpoch::new(core::array::from_fn(|_i| Vec::new()));

        for i in 0..16 {
            let level1_lane = &mut level0_lanes.channels[i];

            // null chunk, without any notes nor any instruments.
            // this is useful as a common/null/standard starting point during generation.
            let null_chunk = vec![SingleTickNotes::new(&io_config); io_config.patch_dim];
            level1_lane.push(NotesPatch::new(null_chunk));
            // TODO: add another null chunk in-between separate songs

            // instrument chunk, without any notes but (possibly) just instruments,
            // according to the first available tick.
            // this is useful to allow manual instrument configuration during generation.
            assert!(lanes.channels.len() > i);
            assert!(lanes.channels[i].notes.len() > 0);
            let first_note = lanes.channels[i].notes[0].clone().clear_notes();
            let instrument_chunk = vec![first_note; io_config.patch_dim];
            level1_lane.push(NotesPatch::new(instrument_chunk));
            // TODO: add another instrument chunk in-between separate songs
        }

        // TODO: don't discard last chunk
        // filling with zreroes may be the best approach
        // note: this will be somewhat avoidable when we sequentialize songs
        let chunk_qty = lanes.channels[0].notes.len() / io_config.patch_dim;
        for i in 0..16 {
            let lane = &lanes.channels[i];
            let level1_lane = &mut level0_lanes.channels[i];
            // note: lasting data beyond the last full chunk is discarded
            let chunks = lane.notes.chunks_exact(io_config.patch_dim);
            for chunk in chunks.take(chunk_qty) {
                level1_lane.push(NotesPatch::new(chunk.to_vec()));
            }
        }

        level0_lanes
    }

    // TODO: consider doing the tensor preparation in another device
    // https://burn.dev/books/burn/performance/good-practices/asynchronous-execution.html#using-different-backends-for-different-tasks
    // TODO: this will be different when patches are read sequentially
    /// All 16 MIDI channels for a single patch.
    ///
    /// # Shapes
    ///   - Output channels_ipatch `[16, `[`OuterConfig::patch_dim`],  [`OuterConfig::io_dim`] ].
    pub fn single_patch_to_tensor<B: Backend>(
        &self,
        ith_patch: usize,
        outer_io: &OuterConfig,
        device: &B::Device,
    ) -> Tensor<B, 3> {
        let channels_ipatch: Vec<Tensor<B, 2>> = self
            .channels
            .iter()
            .map(|patches: &Vec<NotesPatch>| {
                let ipatch = &patches[ith_patch];
                let single_channel_ipatch: Tensor<B, 2> = ipatch.to_tensor(outer_io, device);
                single_channel_ipatch
            })
            .collect();
        let channels_ipatch: Tensor<B, 3> = Tensor::stack(channels_ipatch, 0);
        assert_eq!(
            [16, outer_io.patch_dim, outer_io.io_dim()],
            channels_ipatch.dims()
        );
        channels_ipatch
    }
}

/// Represents a fixed-length sequence of notes.
#[derive(Default, Clone, derive_new::new)]
pub struct NotesPatch {
    /// Each patch contains [`OuterConfig::patch_dim`] sequential quantized ticks.
    pub patch: Vec<SingleTickNotes>,
}

impl NotesPatch {
    pub fn from_single_tick_notes(notes: SingleTickNotes, outer_io: &OuterConfig) -> Self {
        Self {
            patch: vec![notes.clone(); outer_io.patch_dim],
        }
    }

    /// Tensor representation of a fixed chunk (patch), for a single MIDI channel.
    ///
    /// # Shapes
    ///   - Output single_channel_ipatch `[`[`OuterConfig::patch_dim`],  [`OuterConfig::io_dim`] ].
    pub fn to_tensor<B: Backend>(
        &self,
        outer_io: &OuterConfig,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let ipatch_ticks: Vec<Tensor<B, 1>> = self
            .patch
            .iter()
            .map(|tick| tick.to_tensor::<B>(&device, &outer_io))
            .collect();
        let single_channel_ipatch: Tensor<B, 2> = Tensor::stack(ipatch_ticks, 0);
        single_channel_ipatch
    }
}

/// Reads [`ChannelsNotes`]s, emits [`MiniEpoch`]s.
pub async fn mini_epoch_builder_worker(
    io_config: OuterConfig,
    mut songs_rx: async_channel::Receiver<ChannelsNotes>,
    mini_epoch_tx: async_channel::Sender<MiniEpoch>,
) -> Result<(), Error> {
    while let Ok(song) = songs_rx.recv().await {
        let mini_epoch = MiniEpoch::from_single_song(&song, &io_config);
        // TODO: don't send the whole lanes per await point, just a single exact chunk
        if let Err(_err) = mini_epoch_tx.send(mini_epoch).await {
            break;
        }
    }
    Ok(())
}

pub async fn train<AutoB: AutodiffBackend>(
    sub_dir: &str,
    config: TrainingConfig,
    load_file: bool,
) -> crate::Result<()> {
    // tries to check the base artifact dir is correct
    let mut dir_increment = 0;
    let mut subdir_ext = format!("--{dir_increment:03}");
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
                subdir_ext = format!("--{dir_increment:03}");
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
        .save(artifact_sub_dir.join("auto-encoder-config.json"))
        .expect("Config should be saved successfully");

    let train_device: <AutoB as Backend>::Device = Default::default();
    let () = AutoB::seed(&train_device, config.seed);
    let rng = ChaCha8Rng::seed_from_u64(config.seed);

    // a channel for each song, each with 16 parallel streams
    let (songs_tx, songs_rx): (
        async_channel::Sender<ChannelsNotes>,
        async_channel::Receiver<ChannelsNotes>,
    ) = async_channel::bounded::<ChannelsNotes>(2 + config.batch_size);
    let midi_reader_handle = tokio::spawn(midi_reader_worker(
        config.note_sequence_config.clone(),
        config.outer_io.clone(),
        rng.clone(),
        true,
        false,
        songs_tx,
    ));

    // a channel for each mini-epoch (a single or a couple of songs)
    let (mini_epoch_tx, mini_epoch_rx): (
        async_channel::Sender<MiniEpoch>,
        async_channel::Receiver<MiniEpoch>,
    ) = async_channel::bounded::<MiniEpoch>(2 + config.batch_size);
    let mini_epoch_builder_handle = tokio::spawn(mini_epoch_builder_worker(
        config.outer_io.clone(),
        songs_rx,
        mini_epoch_tx,
    ));

    // actual training code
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
            log::info!("model-vae-init loaded");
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

        'outer: loop {
            epoch += 1;

            let mut mini_epochs = Vec::with_capacity(config.batch_size);
            for b in 0..config.batch_size {
                match tokio::runtime::Handle::current()
                    .block_on(async { mini_epoch_rx.clone().recv().await })
                {
                    Ok(mini_epoch) => {
                        mini_epochs.push(mini_epoch);
                    }
                    Err(e) => {
                        break 'outer;
                    }
                }
            }

            // log::debug!("e: {epoch}; midi notes data created");

            // prepare caches (once per epoch)
            let mut encoder_caches: Vec<Mamba2BlockCache<AutoB>> =
                Vec::with_capacity(config.model.encoder.n_layer);
            for _ in 0..config.model.encoder.n_layer {
                let cache: Mamba2BlockCache<AutoB> = Mamba2BlockCacheConfig::new(
                    16 * config.batch_size,
                    config.model.encoder.mamba_block.clone(),
                )
                    .init(&train_device);
                encoder_caches.push(cache);
            }
            let mut decoder_caches: Vec<Mamba2BlockCache<AutoB>> =
                Vec::with_capacity(config.model.decoder.n_layer);
            for _ in 0..config.model.decoder.n_layer {
                let cache: Mamba2BlockCache<AutoB> = Mamba2BlockCacheConfig::new(
                    16 * config.batch_size,
                    config.model.decoder.mamba_block.clone(),
                )
                    .init(&train_device);
                decoder_caches.push(cache);
            }

            let patches_maxlen: usize = mini_epochs
                .iter()
                .map(|mini_epoch| mini_epoch.channels[0].len())
                .min()
                .unwrap();
            let mut max_patch_index = 4;
            for i in 0.. {
                log::info!("i: {i}");
                // `i` represents patch advancement
                if i >= max_patch_index
                    || i >= patches_maxlen
                    || i >= config.max_consecutive_patches
                {
                    break;
                }
                // debug!("e: {epoch}; it {i}/{patches_maxlen}; creating VRAM notes data");

                let channels_ipatch: Vec<_> = mini_epochs
                    .iter()
                    .map(|mini_epoch| {
                        mini_epoch.single_patch_to_tensor(i, &config.outer_io, &train_device)
                    })
                    .collect();
                let channels_ipatch = Tensor::stack(channels_ipatch, 0);
                assert_eq!(
                    [
                        config.batch_size,
                        16,
                        config.outer_io.patch_dim,
                        config.outer_io.io_dim()
                    ],
                    channels_ipatch.dims()
                );
                let channels_ipatch = channels_ipatch.reshape([
                    config.batch_size * 16,
                    config.outer_io.patch_dim,
                    config.outer_io.io_dim(),
                ]);
                // debug!("e: {epoch}; it {i}/{patches_maxlen}; VRAM notes data created");

                // // save quantized tensor
                // use burn::module::Param;
                // #[derive(Module, Debug)]
                // pub struct Model<B: Backend> {
                //     pub quantized: Param<Tensor<B, 3>>,
                // }
                // {
                //     use burn_store::{ModuleSnapshot, SafetensorsStore};
                //     log::info!("[{}, {}, {}]", config.batch_size * 16, config.outer_io.patch_dim, config.outer_io.io_dim());
                //     let model = Model {
                //         quantized: Param::from_tensor(channels_ipatch.clone()),
                //     };
                //     let file_path = "/shared/data/harmony_quant";
                //     let mut store = SafetensorsStore::from_file(&format!("{file_path}.safetensors"));
                //     let () = model.save_into(&mut store).unwrap();
                //     log::info!("model saved");
                //     panic!();
                // }
                
                
                // debug!("e: {epoch}; it {i}/{patches_maxlen}; forward regression");
                let (output, encoder_caches_, decoder_caches_) = model.forward_regression(
                    channels_ipatch,
                    // Some(0.00003),
                    // Some(0.003),
                    None,
                    false,
                    encoder_caches,
                    decoder_caches,
                    Some(config.chunk_size),
                    &config.outer_io,
                );
                encoder_caches = unset_grad_and_detach(encoder_caches_);
                decoder_caches = unset_grad_and_detach(decoder_caches_);
                // encoder_caches = encoder_caches_;
                // decoder_caches = decoder_caches_;

                // TODO: make a transaction
                let f32_loss = output.loss.clone().detach().into_scalar().to_f32();
                let f32_kl_loss = output.kl_loss.into_scalar().to_f32();
                let f32_notes_on_loss = output.notes_on_loss.into_scalar().to_f32();
                let f32_notes_off_loss = output.notes_off_loss.into_scalar().to_f32();
                let f32_instr_loss = output.instruments_loss.into_scalar().to_f32();
                let f32_acc_note_on = output.notes_on_acc.into_scalar().to_f32();
                let f32_acc_note_off = output.notes_off_acc.into_scalar().to_f32();
                let f32_acc_instr = output.instruments_acc.into_scalar().to_f32();
                if f32_loss.is_nan() || f32_loss.is_infinite() {
                    panic!(
                        "e: {epoch}; it {}/{patches_maxlen}: NAN or infinite loss",
                        i + 1
                    );
                }
                let loss: Tensor<AutoB, 1> = output.loss;
                assert_eq!([1], loss.dims());

                // TODO: this will be different when patches are read sequentially
                let avg_acc = (f32_acc_note_on + f32_acc_note_off + f32_acc_instr) / 3.;
                let avg_acc_perc = avg_acc * 100.;
                let mini_epoch_progress = i as f32 / patches_maxlen as f32;
                let mini_epoch_progress_perc = mini_epoch_progress * 100.;
                // required_acc_perc grows from ~60% to ~100%.
                let required_acc_perc =
                    f32::sqrt(256. * (2. * mini_epoch_progress_perc + 20.)) * 0.245 + 42.;
                if avg_acc_perc >= required_acc_perc.clamp(60., 100.) {
                    max_patch_index += 1;
                    max_patch_index =
                        max_patch_index.min(4 + (epoch * config.batch_size * 20) / 341);
                }

                // debug!("e: {epoch}; it {i}/{patches_maxlen}; calculating gradients");
                let mut grads = loss.backward();
                
                use burn::optim::GradientsParams;
                let grads_params = GradientsParams::from_module(&mut grads, &model);
                
                
                use burn_mamba::utils::contains_nan_or_inf;
                let ei = model.encoder.in_proj.weight.id; // 2d
                let eib = model.encoder.in_proj.bias.as_ref().unwrap().id; // 1d
                let elayers: Vec<_> = model.decoder.layers.iter().map(|l| {
                    let n = l.norm.gamma.id; // 1d
                    let block = &l.mamba_block;
                    let bi = block.in_proj.weight.id; // 2d
                    let bib = block.in_proj.bias.as_ref().unwrap().id; // 1d
                    let bc = block.conv1d.weight.id; // 2d
                    let bcb = block.conv1d.bias.as_ref().unwrap().id; // 1d
                    let bdtb = block.dt_bias.id; // 1d
                    let ba = block.a_log.id; // 1d
                    let bd = block.d.id; // 1d
                    let bn = block.norm.gamma.id; // 1d
                    let bo = block.out_proj.weight.id; // 2d
                    let bob = block.out_proj.bias.as_ref().unwrap().id; // 1d
                    (n, bi, bib, bc, bcb, bdtb, ba, bd, bn, bo, bob)
                }).collect();
                let el = model.encoder.latent.weight.id; // 2d
                let elb = model.encoder.latent.bias.as_ref().unwrap().id; // 1d
                let cc = model.codebook.codebook.id; // 2d
                let ct = model.codebook.tau_logit.id; // 1d
                let di = model.decoder.in_proj.weight.id; // 2d
                let dib = model.decoder.in_proj.bias.as_ref().unwrap().id; // 1d
                let dlayers: Vec<_> = model.decoder.layers.iter().map(|l| {
                    let n = l.norm.gamma.id; // 1d
                    let block = &l.mamba_block;
                    let bi = block.in_proj.weight.id; // 2d
                    let bib = block.in_proj.bias.as_ref().unwrap().id; // 1d
                    let bc = block.conv1d.weight.id; // 2d
                    let bcb = block.conv1d.bias.as_ref().unwrap().id; // 1d
                    let bdtb = block.dt_bias.id; // 1d
                    let ba = block.a_log.id; // 1d
                    let bd = block.d.id; // 1d
                    let bn = block.norm.gamma.id; // 1d
                    let bo = block.out_proj.weight.id; // 2d
                    let bob = block.out_proj.bias.as_ref().unwrap().id; // 1d
                    (n, bi, bib, bc, bcb, bdtb, ba, bd, bn, bo, bob)
                }).collect();
                let do_ = model.decoder.out_proj.weight.id;
                let dob = model.decoder.out_proj.bias.as_ref().unwrap().id;
                
                let gg1 = |id: burn::module::ParamId| {
                    grads_params.get::<AutoB::InnerBackend, 1>(id).unwrap()
                };
                let gg2 = |id: burn::module::ParamId| {
                    grads_params.get::<AutoB::InnerBackend, 2>(id).unwrap()
                };
                
                let gei = gg2(ei);
                let geib = gg1(eib);
                let gelayers: Vec<_> = elayers.into_iter().map(|(n, bi, bib, bc, bcb, bdtb, ba, bd, bn, bo, bob)| {
                    let n = gg1(n);
                    let bi = gg2(bi);
                    let bib = gg1(bib);
                    let bc = gg2(bc);
                    let bcb = gg1(bcb);
                    let bdtb = gg1(bdtb);
                    let ba = gg1(ba);
                    let bd = gg1(bd);
                    let bn = gg1(bn);
                    let bo = gg2(bo);
                    let bob = gg1(bob);
                    (n, bi, bib, bc, bcb, bdtb, ba, bd, bn, bo, bob)
                }).collect();
                let gel = gg2(el);
                let gelb = gg1(elb);
                let gcc = gg2(cc);
                let gct = gg1(ct);
                let gdi = gg2(di);
                let gdib = gg1(dib);
                let gdlayers: Vec<_> = dlayers.into_iter().map(|(n, bi, bib, bc, bcb, bdtb, ba, bd, bn, bo, bob)| {
                    let n = gg1(n);
                    let bi = gg2(bi);
                    let bib = gg1(bib);
                    let bc = gg2(bc);
                    let bcb = gg1(bcb);
                    let bdtb = gg1(bdtb);
                    let ba = gg1(ba);
                    let bd = gg1(bd);
                    let bn = gg1(bn);
                    let bo = gg2(bo);
                    let bob = gg1(bob);
                    (n, bi, bib, bc, bcb, bdtb, ba, bd, bn, bo, bob)
                }).collect();
                let gdo = gg2(do_);
                let gdob = gg1(dob);
                
                if contains_nan_or_inf(&gdob) {
                    log::error!("{gdob}");
                    panic!();
                }
                if contains_nan_or_inf(&gdo) {
                    log::error!("{gdo}");
                    panic!();
                }
                for (l, gdlayer) in gdlayers.into_iter().enumerate().rev() {
                    let (n, bi, bib, bc, bcb, bdtb, ba, bd, bn, bo, bob) = gdlayer;
                    if contains_nan_or_inf(&bob) {
                        panic!("{l}"); // SAFE
                    }
                    if contains_nan_or_inf(&bo) {
                        panic!("{l}"); // SAFE
                    }
                    if contains_nan_or_inf(&bn) {
                        panic!("{l}"); // SAFE
                    }
                    if contains_nan_or_inf(&bd) {
                        panic!("{l}"); // SAFE
                    }
                    if contains_nan_or_inf(&ba) {
                        panic!("{l}"); // SAFE
                    }
                    if contains_nan_or_inf(&bdtb) {
                        panic!("{l}"); // NAN
                    }
                    if contains_nan_or_inf(&bcb) {
                        panic!("{l}"); // SAFE
                    }
                    if contains_nan_or_inf(&bc) {
                        panic!("{l}"); // SAFE
                    }
                    if contains_nan_or_inf(&bib) {
                        panic!("{l}"); // NAN
                    }
                    if contains_nan_or_inf(&bi) {
                        panic!("{l}"); // IDK
                    }
                    if contains_nan_or_inf(&n) {
                        panic!("{l}"); // IDK
                    }
                    // --- repeated checks
                    // if contains_nan_or_inf(&bdtb) {
                    //     panic!("{l}");
                    // }
                }
                if contains_nan_or_inf(&gdib) {
                    log::error!("{gdib}");
                    panic!();
                }
                if contains_nan_or_inf(&gdi) {
                    log::error!("{gdi}");
                    panic!();
                }
                if contains_nan_or_inf(&gct) {
                    log::error!("{gct}");
                    panic!();
                }
                if contains_nan_or_inf(&gcc) {
                    log::error!("{gcc}");
                    panic!();
                }
                if contains_nan_or_inf(&gelb) {
                    log::error!("{gelb}");
                    panic!();
                }
                if contains_nan_or_inf(&gel) {
                    log::error!("{gel}");
                    panic!();
                }
                if contains_nan_or_inf(&geib) {
                    log::error!("{geib}");
                    panic!();
                }
                if contains_nan_or_inf(&gei) {
                    log::error!("{gei}");
                    panic!();
                }
                
                
                
                // let grads_in_proj_w = grads_params.get::<AutoB::InnerBackend, 2>(model.encoder.in_proj.weight.id).unwrap();
                // let grads_in_proj_b = grads_params.get::<AutoB::InnerBackend, 1>(model.encoder.in_proj.bias.as_ref().unwrap().id).unwrap();

                
                
                // let grads = GradientsParams::from_grads(grads, &model);
                // let grads_len = grads.len();

                // tensorboard logging
                {
                    let mut log_write: HashMap<String, f32> = HashMap::new();
                    log_write.insert("loss".into(), f32_loss);
                    log_write.insert("loss_kl".into(), f32_kl_loss);
                    log_write.insert("loss_notes_on".into(), f32_notes_on_loss);
                    log_write.insert("loss_notes_ff".into(), f32_notes_off_loss);
                    log_write.insert("loss_instr".into(), f32_instr_loss);
                    log_write.insert("acc_avg".into(), avg_acc_perc);
                    log_write.insert("acc_note_on".into(), f32_acc_note_on * 100.);
                    log_write.insert("acc_note_off".into(), f32_acc_note_off * 100.);
                    log_write.insert("acc_instr".into(), f32_acc_instr * 100.);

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
                            "e: {epoch}; it {}/{patches_maxlen}; loss/acc: {f32_loss:.4}/{avg_acc_perc:.2}%; grads: {{grads_len}}; steps/min: {:.2}",
                            i + 1,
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
                // debug!("e: {epoch}; it {i}/{patches_maxlen}; updating model");
                
                // let ma_oee = AutoB::grad(&model.encoder.in_proj.weight.val().into_primitive(), &grads);
                
                use burn::optim::Optimizer;
                // model = optim.step(config.learning_rate, model, grads);
                model = optim.step(config.learning_rate, model, grads_params);
                
                
                {
                    
                    let in_proj = model.encoder.in_proj.weight.val().no_grad();
                    if contains_nan_or_inf(&in_proj) {
                        log::error!("{in_proj}");
                        panic!();
                    }
                }
                
                
                // debug!("e: {epoch}; it {i}/{patches_maxlen}; model updated");

                if checkpoint_timing.elapsed() > tokio::time::Duration::from_mins(5)
                    || total_batch_iterations == 0
                {
                    checkpoint_timing = tokio::time::Instant::now();
                    model
                        .clone()
                        .save_file(
                            artifact_sub_dir.join(&format!(
                                "model-vae-epoch-{epoch}-tit-{total_batch_iterations}"
                            )),
                            &CompactRecorder::new(),
                        )
                        .expect("Trained model should be saved successfully");
                    print_loss(i, total_batch_iterations, &mut last_total_batch_iterations);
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
            // log_writer.flush();
            // drop(caches);
            // debug!("e: {epoch}; end of epoch");
        }
        log::info!("finished training");

        log::info!("saving checkpoint");
        model
            .save_file(
                artifact_sub_dir.join(&format!(
                    "model-vae-final-epoch-{}-tit-{total_batch_iterations}",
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
