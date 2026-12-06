use crate::auto_regressive::train::TrainingConfig;
use crate::song::corpus::{LaneOrder, midi_reader_worker};
use crate::song::note_sequence::ChannelsNotes;
use burn::prelude::*;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::path::Path;

/// Reads, quantize and save each song.
///
/// This is useful to check how the quantization settings behave. The songs come from the
/// `corpus` directory. The dump goes to a new `{sub_dir}--NNN` directory in
/// `artifacts_path` (`--artifacts-path`).
pub async fn quantization(
    artifacts_path: &Path,
    corpus: &Path,
    sub_dir: &str,
    config: TrainingConfig,
) -> crate::Result<()> {
    // tries to check the base artifact dir is correct
    let mut dir_increment = 0;
    let mut subdir_ext = format!("--{dir_increment:03}");
    let mut artifact_sub_dir;

    // always tries to create a new empty directory
    loop {
        artifact_sub_dir =
            crate::utils::get_sub_dir(artifacts_path, &format!("{sub_dir}{subdir_ext}"));
        if std::fs::exists(&artifact_sub_dir)? {
            dir_increment += 1;
            subdir_ext = format!("--{dir_increment:03}");
            continue;
        }
        break;
    }

    #[allow(unused_variables)]
    let sub_dir = ();

    let () = crate::utils::create_artifact_sub_dir(artifacts_path, &artifact_sub_dir);
    let () = config
        .save(artifact_sub_dir.join("auto-encoder-config.json"))
        .expect("Config should be saved successfully");

    let rng = ChaCha8Rng::seed_from_u64(config.run.seed);

    // a channel for each song, each with 16 parallel streams
    let (songs_tx, songs_rx): (
        async_channel::Sender<ChannelsNotes>,
        async_channel::Receiver<ChannelsNotes>,
    ) = async_channel::bounded::<ChannelsNotes>(1);
    let midi_reader_handle = tokio::spawn(midi_reader_worker(
        corpus.to_path_buf(),
        config.note_sequence_config.clone(),
        config.io.clone(),
        rng.clone(),
        false,
        // a quantization dump is about the notes, not the arrangement: keep the `.mid`'s
        // own channel numbering so the written file lines up with the source.
        LaneOrder::Source,
        songs_tx,
    ));

    // smf saving
    let () = tokio::task::block_in_place(move || {
        let song_amount = 1;
        // let song_amount = 415;
        #[allow(clippy::iter_skip_zero)]
        for i in 0..song_amount {
            let song = tokio::runtime::Handle::current()
                .block_on(async { songs_rx.clone().recv().await })
                .unwrap();

            // sleep to visually separate the logs
            // std::thread::sleep(core::time::Duration::from_millis(3000));

            let smf = song.to_smf(&config.note_sequence_config);

            smf.save(artifact_sub_dir.join(format!("sanity-quantization-{i}.mid")))
                .unwrap();
        }
    });
    let () = midi_reader_handle.await??;

    Ok(())
}
