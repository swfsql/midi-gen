//! Data plumbing for the AE trainer: the [`MiniEpoch`]/[`NotesPatch`] patch containers,
//! the shared song readers ([`midi_reader_worker`] / [`smf_to_channels_notes`] /
//! [`mini_epoch_builder_worker`]) and the small lane predicates the hunter shares.
//!
//! Everything here is host-side (parse → note-sequence → tensors); no model or
//! optimizer state. Re-exported through the parent `train` module, so external
//! paths (`crate::auto_encoder::train::MiniEpoch`, …) are unchanged.

use crate::Error;
use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::ChannelsNotes;
use crate::auto_encoder::note_sequence::NoteSequence;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::note_sequence::SingleTickNotes;
use burn::prelude::*;
use midly::Smf;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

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
/// When `sort_channels` is set, MIDI channel positions are placed in a fixed
/// **canonical** order (no shuffling): the 15 non-drum lanes are sorted by their
/// instrument program value, and the single drum lane is pinned to channel 9.
pub async fn midi_reader_worker(
    note_sequence_config: NoteSequenceConfig,
    io_config: OuterConfig,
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
            channels_notes.song_id =
                crate::auto_encoder::lane_score::LaneId::song_hash(&song.0);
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
    io_config: &OuterConfig,
    sort_channels: bool,
) -> ChannelsNotes {
    let note_sequence =
        crate::auto_encoder::note_sequence::notes_sequence(smf, note_sequence_config, io_config);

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

    /// Canonical per-song id, copied from the source [`ChannelsNotes::song_id`] so the
    /// trainer can build a [`crate::auto_encoder::lane_score::LaneId`] when pushing a
    /// lane into the pool. `0` for the content-only constructors that never score lanes.
    pub song_id: u64,
}

impl MiniEpoch {
    /// Replicates a single notes_patch to all 16 MIDI channels,
    /// each as a single starting chunk.
    pub fn from_single_notes_patch(notes_patch: NotesPatch) -> Self {
        Self {
            channels: core::array::from_fn(|_i| vec![notes_patch.clone()]),
            song_id: 0,
        }
    }

    /// Splits each lane into `patch_dim`-tick patches (with the V1 null/instrument
    /// lead-in prepended). The trailing partial chunk is **kept**, hold-padded to
    /// exactly `patch_dim` ([`NotesPatch::new_padded`], `valid_len` = real length) — so
    /// a consumer rendering the patches (the sanity dump) emits the full song plus a
    /// benign held tail of settled repeats, instead of silently truncating the ending
    /// (a whole lane shorter than `patch_dim` previously yielded ZERO patches).
    pub fn from_single_song(song: &ChannelsNotes, io_config: &OuterConfig) -> Self {
        let lanes = song;

        // split each lane into chunks of exactly `patch_dim` ticks.
        let mut level0_lanes: MiniEpoch =
            MiniEpoch::new(core::array::from_fn(|_i| Vec::new()), song.song_id);

        for i in 0..16 {
            assert!(lanes.channels.len() > i);
            assert!(lanes.channels[i].notes.len() > 0);

            // Build the lane's full tick stream with two lead-in ticks prepended
            // (rather than two whole lead-in patches), so within the first window:
            //   - tick 0: a null tick (no notes, no instrument) — a common/null/
            //     standard starting point during generation.
            //   - tick 1: an instrument-only tick (the first tick's instrument with
            //     its notes cleared) — lets the instrument be set/configured up
            //     front during generation.
            //   - tick 2..: the actual song ticks.
            // TODO: add another null/instrument lead-in in-between separate songs.
            let null_tick = SingleTickNotes::new(&io_config);
            let instrument_tick = lanes.channels[i].notes[0].clone().clear_notes();

            let mut ticks = Vec::with_capacity(2 + lanes.channels[i].notes.len());
            ticks.push(null_tick);
            ticks.push(instrument_tick);
            ticks.extend(lanes.channels[i].notes.iter().cloned());

            // `chunks` (not `chunks_exact`) so the trailing partial chunk (the song
            // ENDING) is kept, hold-padded to the exact `patch_dim` (see the fn doc).
            let level1_lane = &mut level0_lanes.channels[i];
            for chunk in ticks.chunks(io_config.patch_dim) {
                let patch = if chunk.len() == io_config.patch_dim {
                    NotesPatch::new(chunk.to_vec())
                } else {
                    NotesPatch::new_padded(chunk.to_vec(), io_config.patch_dim)
                };
                level1_lane.push(patch);
            }
        }

        level0_lanes
    }

    /// Like [`Self::from_single_song`], but rewrites each lane through the **stack
    /// expansion** ([`crate::auto_encoder::note_sequence::expand_lane`]) — the always-on
    /// V2 representation the AE per-lane training consumes (the hunter / lane loop). The
    /// expansion serializes each simultaneous multi-finger change into atomic
    /// single-change ticks (carrying the stack bit + Phase-B held keys) and folds the
    /// song-start instrument establishment into the lane's first tick, so no separate
    /// null/instrument lead-in is prepended. Lanes are independent / **ragged** (different
    /// expanded lengths) — fine for the per-lane AE, which reads one channel at a time.
    /// (The AR's 16-lane joint path does its own global alignment —
    /// `build_aligned_ar_song`; [`Self::from_single_song`] remains only for the V1-style
    /// sanity dump.)
    pub fn from_single_song_stacked(song: &ChannelsNotes, io_config: &OuterConfig) -> Self {
        let mut level0_lanes: MiniEpoch =
            MiniEpoch::new(core::array::from_fn(|_i| Vec::new()), song.song_id);
        for i in 0..16 {
            assert!(song.channels.len() > i);
            // Per-STEP settled-collection masks for the in-mask-mass READOUT (metric-only
            // — never io, never loss), computed on the pre-expansion musical steps and
            // mapped onto the expanded ticks below.
            let step_masks = crate::utils::frame_analysis::settled_step_masks(
                song.channels[i].notes.iter().map(|t| t.note_on.as_slice()),
            );
            let ticks = crate::auto_encoder::note_sequence::expand_lane(
                &song.channels[i].notes,
                io_config,
            );
            let tick_masks = step_masks_to_ticks(&ticks, &step_masks);
            let level1_lane = &mut level0_lanes.channels[i];
            // `chunks` (not `chunks_exact`) so the trailing partial chunk — the song's
            // ENDING (final cadence / note-offs), and the WHOLE of any lane shorter than
            // `patch_dim` — is kept instead of silently discarded. The last chunk is
            // hold-padded up to `patch_dim` and its real length recorded, so the tensor
            // shape stays exact (JIT / batched-stack) and the padding is masked out of
            // the loss. An empty lane yields no chunks (unchanged).
            for (chunk, mask_chunk) in
                ticks.chunks(io_config.patch_dim).zip(tick_masks.chunks(io_config.patch_dim))
            {
                let mut patch = if chunk.len() == io_config.patch_dim {
                    NotesPatch::new(chunk.to_vec())
                } else {
                    NotesPatch::new_padded(chunk.to_vec(), io_config.patch_dim)
                };
                // masks pad like the ticks (repeat the last — immaterial, the readout
                // is valid-masked like the loss).
                let mut collection = mask_chunk.to_vec();
                let last = collection.last().copied().unwrap_or(0);
                collection.resize(io_config.patch_dim, last);
                patch.collection = collection;
                level1_lane.push(patch);
            }
        }
        level0_lanes
    }

    // TODO: consider doing the tensor preparation in another device
    // https://burn.dev/books/burn/performance/good-practices/asynchronous-execution.html#using-different-backends-for-different-tasks
    // TODO: this will be different when patches are read sequentially
    //
    /// All 16 MIDI channels for a single patch.
    ///
    /// # Shapes
    ///   - Output channels_ipatch `[16, `[`OuterConfig::patch_dim`],  [`OuterConfig::io_dim`] ].
    pub fn single_patch_to_tensor(
        &self,
        ith_patch: usize,
        outer_io: &OuterConfig,
        device: &Device,
    ) -> Tensor<3> {
        let channels_ipatch: Vec<Tensor<2>> = self
            .channels
            .iter()
            .map(|patches: &Vec<NotesPatch>| {
                let ipatch = &patches[ith_patch];
                let single_channel_ipatch: Tensor<2> = ipatch.to_tensor(outer_io, device);
                single_channel_ipatch
            })
            .collect();
        let channels_ipatch: Tensor<3> = Tensor::stack(channels_ipatch, 0);
        assert_eq!(
            [16, outer_io.patch_dim, outer_io.io_dim()],
            channels_ipatch.dims()
        );
        channels_ipatch
    }

    /// All 16 MIDI channels for a contiguous **range** of patches
    /// `[start_patch, start_patch + count)`, flattened along time into one
    /// sequence tensor — the patches' ticks are concatenated end-to-end.
    ///
    /// This is the batched counterpart of [`Self::single_patch_to_tensor`]: it
    /// lets the whole AR inner-patch be built (and then encoded with a single
    /// parallel SSM scan) in one call instead of `count` per-patch round-trips.
    ///
    /// # Shapes
    ///   - Output `[16, count * `[`OuterConfig::patch_dim`]`, `[`OuterConfig::io_dim`]`]`
    ///     (with the per-tick codec `patch_dim == 1`, this is `[16, count, io_dim]`).
    pub fn patch_range_to_tensor(
        &self,
        start_patch: usize,
        count: usize,
        outer_io: &OuterConfig,
        device: &Device,
    ) -> Tensor<3> {
        let channels_seq: Vec<Tensor<2>> = self
            .channels
            .iter()
            .map(|patches: &Vec<NotesPatch>| {
                // concat each patch's `[patch_dim, io_dim]` ticks along time →
                // `[count * patch_dim, io_dim]` for this channel.
                let ticks: Vec<Tensor<1>> = patches[start_patch..start_patch + count]
                    .iter()
                    .flat_map(|patch| patch.patch.iter())
                    .map(|tick| tick.to_tensor(device, outer_io))
                    .collect();
                Tensor::stack(ticks, 0)
            })
            .collect();
        let channels_seq: Tensor<3> = Tensor::stack(channels_seq, 0);
        assert_eq!(
            [16, count * outer_io.patch_dim, outer_io.io_dim()],
            channels_seq.dims()
        );
        channels_seq
    }

    /// Per-(channel, target-tick) AR loss weights over the patch range
    /// `[start_patch, start_patch + count)`, flattened in time. The AR predicts the
    /// *next* tick, so the targets are flat ticks `1..T` (`T = count * patch_dim`) and
    /// the result is `[16, T-1]`. Two multiplicative factors per channel-tick:
    ///   - `active_channel_weight` on ticks that carry a sounding note
    ///     ([`SingleTickNotes::has_any_note`]); silent ticks keep weight `1.0` (they
    ///     are **not** masked — the AR must still learn to predict silence, just not be
    ///     drowned by it). Mirrors the spirit of the AE's gate `note_gate_pos_weight`.
    ///   - `transition_weight` on ticks whose content changed vs the previous tick
    ///     ([`SingleTickNotes::same_content`] is false: onset / release / instrument
    ///     change); holds keep weight `1.0`.
    ///
    /// With both weights `1.0` the result is all-ones (a no-op); the caller skips this
    /// build entirely in that case.
    pub fn patch_range_ar_weights(
        &self,
        start_patch: usize,
        count: usize,
        active_channel_weight: f32,
        transition_weight: f32,
        device: &Device,
    ) -> Tensor<2> {
        let mut rows: Vec<f32> = Vec::new();
        let mut t_targets = 0;
        for patches in self.channels.iter() {
            let ticks: Vec<&SingleTickNotes> = patches[start_patch..start_patch + count]
                .iter()
                .flat_map(|p| p.patch.iter())
                .collect();
            t_targets = ticks.len() - 1;
            for i in 1..ticks.len() {
                let active = if ticks[i].has_any_note() {
                    active_channel_weight
                } else {
                    1.0
                };
                let transition = if ticks[i].same_content(ticks[i - 1]) {
                    1.0
                } else {
                    transition_weight
                };
                rows.push(active * transition);
            }
        }
        let data = burn::tensor::TensorData::new(rows, [16, t_targets]);
        Tensor::from_data(data, device)
    }

    /// Per-channel 0/1 mask of **active-or-transition** target channel-ticks: `1.0`
    /// when a note is sounding (`has_any_note`) OR the content changed vs the previous
    /// tick (`!same_content`), else `0.0`. Laid out exactly like
    /// [`Self::patch_range_ar_weights`] (target ticks `1..T`). Used to log an accuracy
    /// restricted to the musically-interesting channel-ticks, since the aggregate
    /// accuracy is dominated by abundant silent holds and tells little about whether
    /// the AR actually learned the note dynamics.
    ///
    /// # Shapes
    ///   - Output `[16, T-1]` (`T = count * patch_dim`)
    pub fn patch_range_ar_active_mask(
        &self,
        start_patch: usize,
        count: usize,
        device: &Device,
    ) -> Tensor<2> {
        let mut rows: Vec<f32> = Vec::new();
        let mut t_targets = 0;
        for patches in self.channels.iter() {
            let ticks: Vec<&SingleTickNotes> = patches[start_patch..start_patch + count]
                .iter()
                .flat_map(|p| p.patch.iter())
                .collect();
            t_targets = ticks.len() - 1;
            for i in 1..ticks.len() {
                let active = ticks[i].has_any_note();
                let transition = !ticks[i].same_content(ticks[i - 1]);
                rows.push(if active || transition { 1.0 } else { 0.0 });
            }
        }
        let data = burn::tensor::TensorData::new(rows, [16, t_targets]);
        Tensor::from_data(data, device)
    }

    /// A single MIDI channel's `ith_patch`, as a `[patch_dim, io_dim]` tensor.
    ///
    /// Used by the lane-by-lane training path (one channel at a time), where the
    /// batch dimension is the number of songs rather than the 16 channels.
    pub fn single_lane_patch_to_tensor(
        &self,
        lane: usize,
        ith_patch: usize,
        outer_io: &OuterConfig,
        device: &Device,
    ) -> Tensor<2> {
        self.channels[lane][ith_patch].to_tensor(outer_io, device)
    }

    /// Whether channel `lane` is silent for the *entire* song (no note-on, no
    /// note-off, no instrument in any tick). Such lanes carry no information and
    /// are skipped during training to save VRAM/compute.
    pub fn lane_is_empty(&self, lane: usize) -> bool {
        self.channels[lane]
            .iter()
            .all(|patch| patch.patch.iter().all(|tick| tick.is_empty()))
    }

    /// Whether channel `lane` sounds at least one note (on or off) anywhere in the song.
    /// STRICTER than `!lane_is_empty`: a lane that only ever carries an INSTRUMENT (a
    /// program set but no note in any tick) returns `false` here. Such instrument-only
    /// lanes carry no note information to reconstruct, so they are skipped from training
    /// and from the sweep exactly like fully-silent lanes. (`lane_is_empty ⇒
    /// !lane_has_any_note`, so this gate subsumes the empty-lane skip.)
    pub fn lane_has_any_note(&self, lane: usize) -> bool {
        self.channels[lane]
            .iter()
            .any(|patch| patch.patch.iter().any(|tick| tick.has_any_note()))
    }
}

/// Represents a fixed-length sequence of notes.
#[derive(Default, Clone)]
pub struct NotesPatch {
    /// Each patch contains [`OuterConfig::patch_dim`] sequential quantized ticks.
    pub patch: Vec<SingleTickNotes>,

    /// Number of leading **real** ticks in `patch`. The remaining
    /// `patch.len() - valid_len` are hold-padding (copies of the last real tick) that
    /// only ever appear on a lane's **final** song-tail patch, produced by
    /// [`Self::new_padded`]; the loss masks them out (see
    /// [`SoftVqVaeModel::forward_regression_prefix`]). Equals `patch.len()` for every
    /// full patch, so all non-tail patches (and the whole AR / synthetic paths) carry no
    /// padding.
    pub valid_len: usize,

    /// Per-tick settled-collection pc bitmasks (bit `p` = pitch class `p` in the lane's
    /// running scale — see `utils::frame_analysis::settled_step_masks`), aligned with
    /// `patch` and padded like it. **Metric-only** by the standing V3 io principle: it
    /// feeds the in-mask-mass READOUT and never enters io or the loss. All-zero (the
    /// constructors' default) = "no reference" ⇒ the readout skips those ticks; only
    /// [`MiniEpoch::from_single_song_stacked`] fills real masks.
    pub collection: Vec<u16>,
}

impl NotesPatch {
    /// A patch of entirely real ticks (`valid_len == patch.len()`). All existing call
    /// sites use this; only the song-tail chunk uses [`Self::new_padded`].
    pub fn new(patch: Vec<SingleTickNotes>) -> Self {
        let valid_len = patch.len();
        let collection = vec![0; patch.len()];
        Self {
            patch,
            valid_len,
            collection,
        }
    }

    /// The **final, partial** song-tail chunk: `real` (`1..=patch_dim` real ticks)
    /// **hold-padded** up to `patch_dim` by repeating its last real tick, recording
    /// `valid_len = real.len()`. Hold-padding (rather than rest/null ticks) keeps the
    /// tensor shape exactly `patch_dim` — so the JIT reuses one compiled kernel and the
    /// batched stack (lane loop / sweep) stays aligned — while injecting **no** spurious
    /// note-off / instrument-off transition (the padding is a held continuation of the
    /// settled final state). The padding ticks are masked out of the loss / frontier by
    /// `valid_len`, so their content is immaterial; the repeat just keeps the unmasked
    /// diagnostics benign.
    pub fn new_padded(mut real: Vec<SingleTickNotes>, patch_dim: usize) -> Self {
        let valid_len = real.len();
        assert!(
            valid_len > 0 && valid_len <= patch_dim,
            "new_padded: valid_len {valid_len} out of range 1..={patch_dim}",
        );
        let last = real[valid_len - 1].clone();
        real.resize(patch_dim, last); // hold-pad with the settled final tick
        Self {
            patch: real,
            valid_len,
            collection: vec![0; patch_dim],
        }
    }

    pub fn from_single_tick_notes(notes: SingleTickNotes, outer_io: &OuterConfig) -> Self {
        Self {
            patch: vec![notes.clone(); outer_io.patch_dim],
            valid_len: outer_io.patch_dim,
            collection: vec![0; outer_io.patch_dim],
        }
    }

    /// Tensor representation of a fixed chunk (patch), for a single MIDI channel.
    ///
    /// # Shapes
    ///   - Output single_channel_ipatch `[`[`OuterConfig::patch_dim`],  [`OuterConfig::io_dim`] ].
    pub fn to_tensor(&self, outer_io: &OuterConfig, device: &Device) -> Tensor<2> {
        let ipatch_ticks: Vec<Tensor<1>> = self
            .patch
            .iter()
            .map(|tick| tick.to_tensor(&device, &outer_io))
            .collect();
        let single_channel_ipatch: Tensor<2> = Tensor::stack(ipatch_ticks, 0);
        single_channel_ipatch
    }
}

/// Reads [`ChannelsNotes`]s, emits [`MiniEpoch`]s.
pub async fn mini_epoch_builder_worker(
    io_config: OuterConfig,
    songs_rx: async_channel::Receiver<ChannelsNotes>,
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

/// Map per-STEP masks onto an expanded per-TICK stream: every expanded tick inherits
/// its musical step's mask. Alignment rides the stack grammar — a step's LAST tick has
/// `stack_bit == 0` (the clock convention), so the step index advances after each
/// settled tick. Missing steps (defensive) inherit `0` = "no reference".
pub(crate) fn step_masks_to_ticks(
    ticks: &[SingleTickNotes],
    step_masks: &[u16],
) -> Vec<u16> {
    let mut out = Vec::with_capacity(ticks.len());
    let mut step = 0usize;
    for tick in ticks {
        out.push(step_masks.get(step).copied().unwrap_or(0));
        if !tick.stack_bit {
            step += 1;
        }
    }
    out
}

/// Whether a lane has at least one note (on or off) within its first `ceiling`
/// patches — the window the main phase will actually read this epoch. A lane that
/// is pure note-silence across that window only feeds the main phase rests (which
/// the wide-silence phase already trains), wasting iterations that never reach
/// an active note, so it's discarded in favour of another lane. `ceiling` is
/// clamped to the lane's length by `take`.
pub(crate) fn lane_has_note_within(lane: &[NotesPatch], ceiling: usize) -> bool {
    lane.iter()
        .take(ceiling)
        .any(|patch| patch.patch.iter().any(|tick| tick.has_any_note()))
}
