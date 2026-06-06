use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::{note_sequence::ChannelsNotes, train::MiniEpoch};
use crate::auto_regressive::generation::{GenerationConfig, SmfState};
use burn::prelude::*;
use burn::record::CompactRecorder;
use burn_mamba::mamba2_block::{Mamba2BlockCache, Mamba2BlockCacheConfig};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

/// Reads, quantize, encode, decode and save each song.
///
/// This is useful to check how the auto-encoding settings behave.
pub async fn auto_encode<B: Backend>(
    sub_dir: &str,
    auto_encoder_model: &crate::auto_encoder::SoftVqVaeConfig,
    outer_auto_encoder_filename_path: &str,
    outer_io: &OuterConfig,
    note_sequence_config: &NoteSequenceConfig,
    batch_size: usize,
    seed: u64,
) -> crate::Result<()> {
    // let gen_config = GenerationConfig::new();

    // tries to check the base artifact dir is correct
    let mut dir_increment = 0;
    let mut subdir_ext = format!("--{dir_increment:03}");
    let mut artifact_sub_dir;

    // always tries to create a new empty directory
    loop {
        artifact_sub_dir = crate::utils::get_sub_dir(&format!("{sub_dir}{subdir_ext}"));
        if std::fs::exists(&artifact_sub_dir)? {
            dir_increment += 1;
            subdir_ext = format!("--{dir_increment:03}");
            continue;
        }
        break;
    }

    #[allow(unused_variables)]
    let sub_dir = ();

    let () = crate::utils::create_artifact_sub_dir(&artifact_sub_dir);
    // let () = config
    //     .save(artifact_sub_dir.join("auto-encoder-config.json"))
    //     .expect("Config should be saved successfully");

    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    // a channel for each song, each with 16 parallel streams
    let (songs_tx, mut songs_rx): (
        async_channel::Sender<ChannelsNotes>,
        async_channel::Receiver<ChannelsNotes>,
    ) = async_channel::bounded::<ChannelsNotes>(1);
    let midi_reader_handle = tokio::spawn(crate::auto_encoder::train::midi_reader_worker(
        note_sequence_config.clone(),
        outer_io.clone(),
        rng.clone(),
        false,
        false,
        songs_tx,
    ));

    // a channel for each mini-epoch (a single or a couple of songs)
    let (mini_epoch_tx, mini_epoch_rx): (
        async_channel::Sender<MiniEpoch>,
        async_channel::Receiver<MiniEpoch>,
    ) = async_channel::bounded::<MiniEpoch>(2);
    let mini_epoch_builder_handle =
        tokio::spawn(crate::auto_encoder::train::mini_epoch_builder_worker(
            outer_io.clone(),
            songs_rx,
            mini_epoch_tx,
        ));

    let () = tokio::task::block_in_place(move || {
        let device: B::Device = Default::default();
        let (encoder_model, codebook_model, decoder_model): (
            crate::auto_encoder::Encoder<B>,
            crate::auto_encoder::Codebook<B>,
            crate::auto_encoder::Decoder<B>,
        ) = {
            let mut auto_encoder_model: crate::auto_encoder::SoftVqVaeModel<B> =
                auto_encoder_model.init(&device);
            auto_encoder_model = auto_encoder_model
                .load_file(
                    outer_auto_encoder_filename_path,
                    &CompactRecorder::new(),
                    &device,
                )
                .expect("Model should be loaded successfully");
            let crate::auto_encoder::SoftVqVaeModel {
                encoder,
                codebook,
                decoder,
            } = auto_encoder_model;
            (encoder, codebook, decoder)
        };

        let song_amount = 1;
        // let song_amount = 415;
        let mut i = 0;
        #[allow(clippy::iter_skip_zero)]
        loop {
            if i >= song_amount {
                break;
            }
            log::info!("starting generation for songs {i}-{}", i + batch_size);
            assert_eq!(batch_size, 1, "only batch_size=1 allowed for now");

            let mini_epoch = tokio::runtime::Handle::current()
                .block_on(async { mini_epoch_rx.clone().recv().await })
                .unwrap();

            let mut encoder_caches: Vec<Mamba2BlockCache<B>> =
                Vec::with_capacity(auto_encoder_model.encoder.n_layer);
            for _ in 0..auto_encoder_model.encoder.n_layer {
                let cache: Mamba2BlockCache<B> = Mamba2BlockCacheConfig::new(
                    batch_size * 16,
                    auto_encoder_model.encoder.mamba_block.clone(),
                )
                    .init(&device);
                encoder_caches.push(cache);
            }
            let mut decoder_caches: Vec<Mamba2BlockCache<B>> =
                Vec::with_capacity(auto_encoder_model.decoder.n_layer);
            for _ in 0..auto_encoder_model.decoder.n_layer {
                let cache: Mamba2BlockCache<B> = Mamba2BlockCacheConfig::new(
                    batch_size * 16,
                    auto_encoder_model.decoder.mamba_block.clone(),
                )
                    .init(&device);
                decoder_caches.push(cache);
            }

            let mut smfs = SmfState::new(batch_size, &note_sequence_config);

            let patches_maxlen = mini_epoch.channels[0].len();
            for j in 0..patches_maxlen {
                log::info!("patch {j}/{patches_maxlen}");
                let channels_ipatch: Tensor<B, 3> =
                    mini_epoch.single_patch_to_tensor(j, &outer_io, &device);
                assert_eq!(
                    [batch_size * 16, outer_io.patch_dim, outer_io.io_dim()],
                    channels_ipatch.dims()
                );
                
                
                // // save quantized tensor
                // use burn::module::Param;
                // #[derive(Module, Debug)]
                // pub struct Model<B: Backend> {
                //     pub quantized: Param<Tensor<B, 3>>,
                // }
                // {
                //     use burn_store::{ModuleSnapshot, SafetensorsStore};
                //     log::info!("[{}, {}, {}]", batch_size * 16, outer_io.patch_dim, outer_io.io_dim());
                //     let model = Model {
                //         quantized: Param::from_tensor(channels_ipatch.clone()),
                //     };
                //     let file_path = "/shared/data/harmony_quant";
                //     let mut store = SafetensorsStore::from_file(&format!("{file_path}.safetensors"));
                //     let () = model.save_into(&mut store).unwrap();
                //     log::info!("model saved");
                //     panic!();
                // }

                let (z_hat, encoder_caches_): (Tensor<B, 2>, Vec<Mamba2BlockCache<B>>) =
                    encoder_model.forward_with_caches(channels_ipatch, encoder_caches, None);
                encoder_caches = encoder_caches_;
                let (_probs, z): (_, Tensor<B, 2>) = codebook_model.forward(z_hat);
                assert_eq!([batch_size * 16, outer_io.latent_dim], z.dims());
                let (reconstructed, decoder_caches_): (Tensor<B, 3>, Vec<Mamba2BlockCache<B>>) =
                    decoder_model.forward_with_caches(z, outer_io.patch_dim, decoder_caches, None);
                decoder_caches = decoder_caches_;
                assert_eq!(
                    [batch_size * 16, outer_io.patch_dim, outer_io.io_dim()],
                    reconstructed.dims()
                );

                // currently skipping i==0
                // TODO: maybe it's always needed to be selected.
                let apply_activations = true;
                let _clean_latent = smfs.clean_decoded_latents(
                    reconstructed,
                    apply_activations,
                    j,
                    batch_size,
                    &outer_io,
                    note_sequence_config.quantization,
                    &mut rng,
                );

                for (s, smf) in smfs.smfs.iter().enumerate() {
                    smf.save(artifact_sub_dir.join(&format!("sanity-auto-encode-{i}-{j}.mid")))
                        .unwrap();
                }
            }

            log::info!("saving songs {i}-{}", i + batch_size);
            for (s, smf) in smfs.smfs.into_iter().enumerate() {
                smf.save(artifact_sub_dir.join(&format!("sanity-auto-encode-{i}.mid")))
                    .unwrap();
            }
            i += batch_size;
        }

        ()
    });
    let () = midi_reader_handle.await??;

    Ok(())
}
