use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::{note_sequence::ChannelsNotes, train::MiniEpoch};
use crate::auto_regressive::generation::SmfState;
use burn::prelude::*;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

/// Reads, quantize, sequence the notes and save each song.
///
/// This is useful to check how the note-sequencing settings behave.
pub async fn note_sequence(
    sub_dir: &str,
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
    let (songs_tx, songs_rx): (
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
        let device: Device = Default::default();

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

            let mut smfs = SmfState::new(batch_size, &note_sequence_config);

            let patches_maxlen = mini_epoch.channels[0].len();
            for j in 0..patches_maxlen {
                log::info!("patch {j}/{patches_maxlen}");
                let channels_ipatch: Tensor<3> =
                    mini_epoch.single_patch_to_tensor(j, &outer_io, &device);
                assert_eq!(
                    [batch_size * 16, outer_io.patch_dim, outer_io.io_dim()],
                    channels_ipatch.dims()
                );
                // log::info!("{channels_ipatch}");

                // currently skipping i==0
                // TODO: maybe it's always needed to be selected.
                let apply_activations = false;
                // faithful decode of the ground-truth one-hots → greedy (argmax),
                // and keep the first patch's notes (this is real data, not a seed).
                let greedy = true;
                // REAL 0/1 io: the note-on gate column is the io REST sentinel.
                let real_io = true;
                let allow_first_iter_notes = true;
                let _clean_latent = smfs.clean_decoded_latents(
                    channels_ipatch,
                    apply_activations,
                    greedy,
                    real_io,
                    allow_first_iter_notes,
                    false, // ground-truth musical-step dump (V1 per-tick timing path)
                    &[],   // no frozen lanes
                    j,
                    batch_size,
                    &outer_io,
                    note_sequence_config.quantization,
                    &mut rng,
                );

                for (_s, smf) in smfs.smfs.iter().enumerate() {
                    smf.save(artifact_sub_dir.join(&format!("sanity-note-sequence-{i}-{j}.mid")))
                        .unwrap();
                }
            }

            log::info!("saving songs {i}-{}", i + batch_size);
            for (_s, smf) in smfs.smfs.into_iter().enumerate() {
                smf.save(artifact_sub_dir.join(&format!("sanity-auto-encode-{i}.mid")))
                    .unwrap();
            }
            i += batch_size;
        }

        ()
    });
    let () = midi_reader_handle.await??;
    let () = mini_epoch_builder_handle.await??;

    Ok(())
}
