//! Corpus quantization diagnostic: read one song from `--corpus` and write a `.mid` file.

use crate::auto_regressive::train::TrainingConfig;
use crate::song::corpus::{LaneOrder, midi_reader_worker};
use crate::song::note_sequence::ChannelsNotes;
use burn::prelude::*;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::path::Path;

/// Read and quantize one song from `corpus`, then write its MIDI file under `artifacts_path`.
///
/// Writes `auto-encoder-config.json` and `sanity-quantization-0.mid` to a new
/// `{sub_dir}--NNN` directory inside `artifacts_path` (`--artifacts-path`).
pub async fn quantization(
    artifacts_path: &Path,
    corpus: &Path,
    sub_dir: &str,
    config: TrainingConfig,
) -> crate::Result<()> {
    // Find the first unused `{sub_dir}--NNN` directory under `artifacts_path`.
    let mut dir_increment = 0;
    let mut subdir_ext = format!("--{dir_increment:03}");
    let mut artifact_sub_dir;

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
        .expect("Failed to save config.");

    let rng = ChaCha8Rng::seed_from_u64(config.run.seed);

    // Bounded async channel carrying parsed songs from the reader task.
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
        // Keep source MIDI channel numbers so the output `.mid` matches the input song.
        LaneOrder::Source,
        songs_tx,
    ));

    // Write the quantized MIDI output.
    let () = tokio::task::block_in_place(move || {
        let song_amount = 1;
        #[allow(clippy::iter_skip_zero)]
        for i in 0..song_amount {
            let song = tokio::runtime::Handle::current()
                .block_on(async { songs_rx.clone().recv().await })
                .unwrap();

            let smf = song.to_smf(&config.note_sequence_config);

            smf.save(artifact_sub_dir.join(format!("sanity-quantization-{i}.mid")))
                .unwrap();
        }
    });
    let () = midi_reader_handle.await??;

    Ok(())
}
