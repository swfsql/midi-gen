use super::instruments::{DRUM_PROGRAMS, NON_DRUM_PROGRAMS};
use burn::config::Config;
use burn::prelude::*;

// TODO: consider adding:
// - on and off velocity (classification or gaussian, per tick)
// - channel_aftertouch (classification or gaussian, per tick)
// - pitch_bend (classification or gaussian, per tick)
// - cc1, cc7, cc10, cc91, cc93 (classification or gaussian, per tick)
// - map location (classification, per tick)
/// Outer/Autoencoder Config.
#[derive(Config, Debug, PartialEq)]
pub struct OuterConfig {
    /// How many notes can independently have the note-on status per outer tick.
    ///
    /// Ordering:
    /// - 1 No-note-on.
    /// - 128 notes-on.
    #[config(default = 129)]
    pub note_on_bins: usize,

    /// How many notes can independently have the note-off status per outer tick.
    ///
    /// Ordering:
    /// - 1 No-note-off.
    /// - 128 notes-off.
    #[config(default = 129)]
    pub note_off_bins: usize,

    /// Single channel instrument classification per outer tick.
    ///
    /// Ordering:
    /// - 1 No-instrument.
    /// - 114 Non-drum instruments.
    /// - 7 Drum instruments.
    #[config(default = "1 + NON_DRUM_PROGRAMS.len() + DRUM_PROGRAMS.len()")]
    pub instrument_bins: usize,

    /// Latent dimension.
    #[config(default = 8)]
    pub latent_dim: usize,

    /// How many ticks form a single patch.
    #[config(default = 32)]
    pub patch_dim: usize,
}

impl OuterConfig {
    /// How many classification bins, in total, are used for the io.
    ///
    /// - Instrument;
    ///
    /// See [`Self::instrument_bins`] for more info.
    pub const fn bins_dim(&self) -> usize {
        self.instrument_bins
    }

    /// The input/output dimension.
    ///
    /// See [`Self::io_lengths`] for more info.
    pub fn io_dim(&self) -> usize {
        self.io_lengths().into_iter().sum()
    }

    /// The input/output ordered lengths.
    ///
    /// - Note-on, see [`Self::note_on_bins`].
    /// - Note-off, see [`Self::note_off_bins`].
    /// - Instrument, see [`Self::instrument_bins`].
    pub fn io_lengths(&self) -> Vec<usize> {
        vec![
            self.note_on_bins,    // list of sigmoids
            self.note_off_bins,   // list of sigmoids
            self.instrument_bins, // classification
        ]
    }

    /// # Shapes
    ///   - Input `[batch_size, sequence, `[Self::io_dim]`]`.
    ///   - Output.0 notes_on `[batch_size, sequence, `[Self::note_on_bins]`]`.
    ///   - Output.1 notes_off_after `[batch_size, sequence, `[Self::note_off_bins]`]`.
    ///   - Output.2 instruments `[batch_size, sequence, `[Self::instrument_bins]`]`.
    ///
    /// See [`Self::io_lengths`] for more info.
    pub fn split<B: Backend>(&self, input: Tensor<B, 3>) -> [Tensor<B, 3>; 3] {
        let mut targets_split = input.split_with_sizes(self.io_lengths(), 2).into_iter();
        let notes_on = targets_split.next().unwrap();
        let notes_off_after = targets_split.next().unwrap();
        let instruments = targets_split.next().unwrap();
        assert!(targets_split.next().is_none());
        [notes_on, notes_off_after, instruments]
    }
}
