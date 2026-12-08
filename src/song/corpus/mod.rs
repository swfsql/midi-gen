//! This module reads the **corpus** (the `.mid` files on disk) into the in-memory
//! [`ChannelsNotes`] that each stage uses.
//!
//! The file reads of the corpus stay in this module. [`smf_to_channels_notes`] takes an `Smf`
//! that is already parsed in memory. Thus the tests build songs directly and never touch the
//! filesystem (see the header of `src/integration/mod.rs`).
//!
//! [`LaneOrder`] puts each channel of a song in one lane (ADR-0006). Training uses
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

/// The lane of each parsed MIDI channel, among the 16 lanes.
///
/// **Lane 9 never moves.** [`DRUM_LANE`] is not a convention in this codebase. It is the
/// *definition* of drum-ness. The io writer selects the flat `DRUM_KEYS` segment, not
/// `pitch class × octave`, from the lane index alone
/// ([`write_io`](crate::song::note_sequence::SingleTickNotes::write_io)). The loss routes the
/// drum-key output head by the lane index, and the sampler decodes by it. Both MIDI writers
/// refuse a drum program on any other lane.
///
/// A reordering that moves the drums gives no error anywhere. It writes the kick and snare
/// note numbers as `key % 12` and `key / 12`, and it drops melodic keys through the
/// `DRUM_KEYS` lookup. This affects 2 of the 16 lanes. Thus each variant that reorders removes
/// lane 9, reorders the other 15 lanes, and inserts lane 9 again. This pin is *structural*,
/// not a fix after the reorder (see [`smf_to_channels_notes`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
pub enum LaneOrder {
    /// The channel numbers of the `.mid` file, unchanged.
    Source,

    /// A fixed rule with no RNG: the 15 non-drum lanes in ascending order of the program of
    /// their instrument. The original channel index breaks a tie.
    ///
    /// Each run gives the same order, which the periodic diagnostic renders need.
    ///
    /// As *training* data, it is a shortcut. The parse
    /// ([`notes_sequence`](crate::song::note_sequence::notes_sequence)) back-fills the first
    /// instrument of a channel to musical step 0. Thus this key is exactly the instrument that
    /// the lead-in names for that lane. A sort by this key makes the lane index a monotone code
    /// of the target of the instrument output head in the lead-in. A lane with no instrument
    /// also sorts last under a sentinel key. Thus the position also tells whether a lane
    /// sounds at all.
    #[default]
    Sorted,

    /// A new uniform permutation of the 15 non-drum lanes on each parse.
    ///
    /// The reader parses the corpus again on each pass. Thus each visit to a song draws a new
    /// arrangement at no extra cost.
    ///
    /// It removes both shortcuts of [`Sorted`](Self::Sorted). The model cannot read an
    /// instrument group from a lane index, nor a register, which correlates with it. It must
    /// take both from the io. Expect the `instrument/{group,member}` metrics of the lead-in to
    /// look *worse*. That entropy is real, and [`Sorted`](Self::Sorted) leaks it through the
    /// lane numbers.
    Random,
}

/// The id of a song: a stable hash of its `.mid` file name. The same song gets the same id on
/// each corpus pass, in any read order.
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
/// `lane_order` sets the lane of each channel (see [`LaneOrder`]). Under [`LaneOrder::Random`],
/// the worker draws a new permutation from `rng` on each visit to a song. Thus the receiver
/// gets the same `.mid` in a different arrangement on each corpus pass.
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
        // Shuffle the order of the songs.
        if shuffle_songs {
            songs.shuffle(&mut rng);
        }
        for song in songs.iter() {
            log::info!("The reader parses and sends the song {}.", song.0);
            let mut channels_notes = smf_to_channels_notes(
                song.1.clone(),
                &note_sequence_config,
                &io_config,
                lane_order,
                &mut rng,
            );
            // Stamp the id of the song, a hash of its file name.
            channels_notes.song_id = song_hash(&song.0);
            if let Err(_err) = songs_tx.send(channels_notes).await {
                break 'outer;
            }
        }
    }
    Ok(())
}

/// Parses one SMF, already loaded, into the 16-lane [`ChannelsNotes`] of the trainer. It puts
/// each channel in a lane by `lane_order` (see [`LaneOrder`]). [`midi_reader_worker`] and the
/// loader of the fixed sample song (`RunConfig::sample_song_file`) both call it. Thus both use
/// the same placement rules.
///
/// It draws from `rng` only under [`LaneOrder::Random`].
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
            // Remove the drum lane, reorder the other 15, and insert it again at
            // `DRUM_LANE`. The pin is structural on purpose. A fix after the reorder can read
            // the stored ORIGINAL channel of the tuple (always 9), not its position in the
            // permuted vec. Then the fix does nothing, and the drums stay where the reorder
            // put them. Code that removes the lane cannot express that bug.
            let drum = lanes.remove(DRUM_LANE);
            match lane_order {
                LaneOrder::Sorted => {
                    // The instrument of a channel comes from its first musical step that
                    // selects one. `InstrumentIndex.0` is monotonic in program value, with the
                    // drums at the high end (see `song::instruments`). A lane with no
                    // instrument sorts last under a sentinel key. The original channel index
                    // breaks a tie, so the order is deterministic.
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
    // `song_id` is 0 here. The training reader stamps the hash of the song after this call.
    ChannelsNotes {
        channels,
        song_id: 0,
    }
}

#[cfg(test)]
mod tests;
