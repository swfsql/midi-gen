//! Reading the **corpus** — the `.mid` files on disk — into the in-memory
//! [`ChannelsNotes`] every stage consumes.
//!
//! The file-read effect is confined here: [`smf_to_channels_notes`] takes an already-parsed
//! in-memory `Smf`, so tests build songs directly and never touch the filesystem (see the
//! header of `src/integration/mod.rs`).
//!
//! [`LaneOrder`] puts each channel of a song in one lane (ADR-0006). Production uses
//! [`LaneOrder::Random`], which draws a new order on each parse. The sample song of the renders
//! uses [`LaneOrder::Sorted`], so that its renders compare across checkpoints and runs. The
//! quantization dump of `--stage sanity` uses [`LaneOrder::Source`].

use crate::Error;
use crate::song::instruments::DRUM_LANE;
use crate::song::io::IoConfig;
use crate::song::note_sequence::{ChannelsNotes, NoteSequence, NoteSequenceConfig};
use midly::Smf;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::path::{Path, PathBuf};

/// Which of the 16 lanes each parsed MIDI channel lands in.
///
/// **Lane 9 never moves.** [`DRUM_LANE`] is not a convention in this codebase, it is the
/// *definition* of drum-ness: the io writer picks the flat `DRUM_KEYS` segment over
/// `pitch class × octave` from the lane index alone
/// ([`write_io`](crate::song::note_sequence::SingleTickNotes::write_io)), the loss
/// routes the drum-key output head by it, the sampler decodes by it, and both MIDI emitters
/// reject a drum program off it. A reordering that moved drums would silently write kick/snare note
/// numbers as `key % 12` / `key / 12` and drop melodic keys through the `DRUM_KEYS` lookup,
/// at 2 of 16 lanes, with no error anywhere. So every variant below lifts lane 9 out,
/// reorders the other 15, and puts it back — a *structural* pin rather than a fix-up
/// afterwards (see [`smf_to_channels_notes`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
pub enum LaneOrder {
    /// The `.mid`'s own channel numbering, untouched.
    Source,

    /// A fixed, song-independent order: the 15 non-drum lanes ascending by their
    /// instrument's program value, ties broken by original channel index. No RNG.
    ///
    /// Deterministic and reproducible across runs, which is what the periodic diagnostic
    /// renders want. As *training* data it is a shortcut: a channel's first instrument is
    /// back-filled to musical step 0 by the parse
    /// ([`notes_sequence`](crate::song::note_sequence::notes_sequence)), so this key is
    /// exactly what the opening lead-in establishes for that lane — sorting by it makes the
    /// lane index a monotone code for the very quantity the instrument output head is
    /// supervised to predict in the lead-in. Silent lanes additionally sort last under a
    /// sentinel key, so the position also says whether a lane sounds at all.
    #[default]
    Sorted,

    /// A fresh uniform permutation of the 15 non-drum lanes per parse.
    ///
    /// The corpus is re-parsed every pass, so each visit to a song draws a new arrangement
    /// at no extra cost. It removes both of [`Sorted`](Self::Sorted)'s shortcuts: the model
    /// can no longer read an instrument group (nor a register, which correlates with it) off
    /// a lane index, and must take both from the io. Expect the lead-in's
    /// `instrument/{group,member}` metrics to look *worse* — that entropy is real and was
    /// previously being leaked through the lane numbering.
    Random,
}

/// Canonical per-song id: a stable hash of the `.mid` filename, so the same song is
/// recognised across corpus passes (loss scores, caches) regardless of read order.
pub fn song_hash(filename: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    filename.hash(&mut h);
    h.finish()
}

/// The `*.mid` files in the corpus directory `dir` (`--corpus`), in alphabetical order. The
/// files in a subdirectory of `dir` are not in the list.
pub fn corpus_files(dir: &Path) -> Result<glob::Paths, Error> {
    let dir = glob::Pattern::escape(&dir.to_string_lossy());
    Ok(glob::glob(&format!("{dir}/*.mid"))?)
}

/// Sends each song of the corpus directory `corpus` as a [`ChannelsNotes`].
///
/// `lane_order` picks where each channel lands (see [`LaneOrder`]); under
/// [`LaneOrder::Random`] the permutation is redrawn from `rng` on every visit to a song, so
/// the same `.mid` is seen in a different arrangement each corpus pass.
pub async fn midi_reader_worker(
    corpus: PathBuf,
    note_sequence_config: NoteSequenceConfig,
    io_config: IoConfig,
    mut rng: ChaCha8Rng,
    shuffle_songs: bool,
    lane_order: LaneOrder,
    songs_tx: async_channel::Sender<ChannelsNotes>,
) -> Result<(), Error> {
    let mut songs = vec![];
    for entry in corpus_files(&corpus)? {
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
                lane_order,
                &mut rng,
            );
            // Stamp the canonical per-song id so the AE trainer can key per-channel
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
/// consumes, placing the channels into lane slots per `lane_order` (see [`LaneOrder`]).
/// Shared by [`midi_reader_worker`] and the fixed sample-song loader
/// (`RunConfig::sample_song_file`), so both go through the same placement rules.
///
/// `rng` is drawn from only under [`LaneOrder::Random`].
pub fn smf_to_channels_notes(
    smf: Smf<'static>,
    note_sequence_config: &NoteSequenceConfig,
    io_config: &IoConfig,
    lane_order: LaneOrder,
    rng: &mut ChaCha8Rng,
) -> ChannelsNotes {
    let note_sequence =
        crate::song::note_sequence::notes_sequence(smf, note_sequence_config, io_config);

    let mut lanes: Vec<(usize, NoteSequence)> =
        note_sequence.channels.into_iter().enumerate().collect();

    match lane_order {
        LaneOrder::Source => {}
        LaneOrder::Sorted | LaneOrder::Random => {
            // Lift the drum lane out, reorder the remaining 15, re-insert it at
            // `DRUM_LANE`. The pin is structural on purpose: the pre-AR shuffle pinned it
            // afterwards with `find(|(i, _)| *i == 9).unwrap().0`, which reads the tuple's
            // stored ORIGINAL channel (always 9) rather than its position in the permuted
            // vec, so the follow-up `swap(9, 9)` was a no-op and the drums landed wherever
            // the shuffle put them. Lifting the lane out cannot express that bug.
            let drum = lanes.remove(DRUM_LANE);
            match lane_order {
                LaneOrder::Sorted => {
                    // A channel's instrument is its first musical step that selects one
                    // (`InstrumentIndex.0` is monotonic in program value, with drums at the
                    // high end — see `instruments.rs`). Silent (no-instrument) lanes sort
                    // last via a sentinel key; ties break by original channel index for
                    // determinism.
                    let lane_key = |ch: &NoteSequence| -> usize {
                        ch.notes
                            .iter()
                            .find_map(|t| t.get_instrument())
                            .map(|i| i.0)
                            .unwrap_or(usize::MAX)
                    };
                    lanes.sort_by_key(|(orig, ch)| (lane_key(ch), *orig));
                }
                LaneOrder::Random => lanes.shuffle(rng),
                LaneOrder::Source => unreachable!("handled by the outer match"),
            }
            lanes.insert(DRUM_LANE, drum);
        }
    }

    let mut channels = core::array::from_fn(|_| NoteSequence::default());
    for i in 0..16 {
        let notes = core::mem::take(&mut lanes[i].1);
        channels[i] = notes;
    }
    // `song_id` defaults to 0 here; the training reader stamps the real per-song
    // hash after this call (the only path that scores channels).
    ChannelsNotes {
        channels,
        song_id: 0,
    }
}

#[cfg(test)]
mod tests;
