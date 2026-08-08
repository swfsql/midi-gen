//! Reading the **corpus** — the `.mid` files on disk — into the in-memory
//! [`ChannelsNotes`] every stage consumes.
//!
//! The file-read effect is confined here: [`smf_to_channels_notes`] takes an already-parsed
//! in-memory `Smf`, so tests build songs directly and never touch the filesystem (see
//! CLAUDE.md §Tests).

use crate::Error;
use crate::song::io::IoConfig;
use crate::song::note_sequence::{ChannelsNotes, NoteSequence, NoteSequenceConfig};
use midly::Smf;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

/// Canonical per-song id: a stable hash of the `.mid` filename, so the same song is
/// recognised across corpus passes (loss scores, caches) regardless of read order.
pub fn song_hash(filename: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    filename.hash(&mut h);
    h.finish()
}

/// Emits [`SingleSong`]s.
///
/// When `sort_channels` is set, MIDI channel positions are placed in a fixed
/// **canonical** order (no shuffling): the 15 non-drum lanes are sorted by their
/// instrument program value, and the single drum lane is pinned to channel 9.
pub async fn midi_reader_worker(
    note_sequence_config: NoteSequenceConfig,
    io_config: IoConfig,
    mut rng: ChaCha8Rng,
    shuffle_songs: bool,
    sort_channels: bool,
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
            let mut channels_notes = smf_to_channels_notes(
                song.1.clone(),
                &note_sequence_config,
                &io_config,
                sort_channels,
            );
            // Stamp the canonical per-song id so the AE trainer can key per-lane
            // loss scores by `(song, original_channel)`.
            channels_notes.song_id = song_hash(&song.0);
            if let Err(_err) = songs_tx.send(channels_notes).await {
                break 'outer;
            }
        }
    }
    Ok(())
}

/// Parse one (already-loaded) SMF into the 16-lane [`ChannelsNotes`] the trainer
/// consumes. Shared by [`midi_reader_worker`] and the optional fixed sample-song
/// loader (`TrainingConfig::sample_song_path`) so both honour the same
/// channel-ordering convention.
///
/// When `sort_channels` is set the channel positions are placed in a fixed
/// **canonical** order (no shuffling): the 15 non-drum lanes are sorted by their
/// instrument program value, and the single drum lane is pinned to channel 9.
pub fn smf_to_channels_notes(
    smf: Smf<'static>,
    note_sequence_config: &NoteSequenceConfig,
    io_config: &IoConfig,
    sort_channels: bool,
) -> ChannelsNotes {
    let note_sequence =
        crate::song::note_sequence::notes_sequence(smf, note_sequence_config, io_config);

    let mut note_sequence_: Vec<(usize, NoteSequence)> =
        note_sequence.channels.into_iter().enumerate().collect();
    if sort_channels {
        // Canonical, song-independent channel ordering. We sort the non-drum lanes
        // by their instrument *program value* — an intrinsic property of the
        // instrument, so the resulting lane position reveals nothing about the
        // song's dynamics (note density, onset timing, etc.). The single drum lane
        // stays pinned to channel 9 (the MIDI drum convention the note-sequence
        // builder already enforces). Silent (no-instrument) lanes sort last via a
        // sentinel key; ties break by original channel index for determinism. No RNG
        // is used here.
        //
        // A lane's instrument is its first tick that selects one
        // (`InstrumentIndex.0` is monotonic in program value, with drums at the high
        // end — see `instruments.rs`).
        let lane_key = |ch: &NoteSequence| -> usize {
            ch.notes
                .iter()
                .find_map(|t| t.get_instrument())
                .map(|i| i.0)
                .unwrap_or(usize::MAX)
        };
        // Channel 9 is the canonical drum lane; lift it out, sort the remaining 15
        // by (instrument program, original index), then re-insert the drum lane at
        // position 9.
        let drum = note_sequence_.remove(9);
        note_sequence_.sort_by_key(|(orig, ch)| (lane_key(ch), *orig));
        note_sequence_.insert(9, drum);
    }

    let mut channels = core::array::from_fn(|_| NoteSequence::default());
    for i in 0..16 {
        let notes = core::mem::take(&mut note_sequence_[i].1);
        channels[i] = notes;
    }
    // `song_id` defaults to 0 here; the training reader stamps the real per-song
    // hash after this call (the only path that scores lanes).
    ChannelsNotes {
        channels,
        song_id: 0,
    }
}
