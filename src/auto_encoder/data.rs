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
    /// Number of classes **per note-on finger**: a categorical over
    /// `{rest, key0..key127}`.
    ///
    /// Ordering:
    /// - 1 No-note (rest sentinel).
    /// - 128 notes-on.
    ///
    /// Notes are encoded as a small set of polyphonic "fingers" (see
    /// [`Self::note_on_fingers`]) — each finger is a softmax over these classes —
    /// instead of a 129-way multi-hot. This focuses the loss on the few sounding
    /// keys rather than the overwhelmingly-off bins.
    #[config(default = 129)]
    pub note_on_bins: usize,

    /// Number of classes **per note-off finger**: a categorical over
    /// `{rest, key0..key127}`. See [`Self::note_on_bins`] and [`Self::note_off_fingers`].
    #[config(default = 129)]
    pub note_off_bins: usize,

    /// How many simultaneous note-on "fingers" (polyphony slots) are modelled per
    /// tick. Each finger is an independent [`Self::note_on_bins`]-way categorical;
    /// the active keys are sorted ascending and assigned to successive fingers,
    /// unused fingers select the rest class, and ticks with more active keys than
    /// fingers drop the highest-pitched overflow.
    #[config(default = 8)]
    pub note_on_fingers: usize,

    /// How many simultaneous note-off "fingers" are modelled per tick. See
    /// [`Self::note_on_fingers`].
    #[config(default = 8)]
    pub note_off_fingers: usize,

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

    /// When `true`, note "fingers" are assigned by **voice identity across ticks**
    /// (a key held from the previous tick keeps its finger slot) instead of being
    /// re-sorted by pitch every tick. Sticky assignment keeps the per-finger target
    /// stable for sustained notes — a held note stays a constant target rather than
    /// hopping between fingers as other notes come and go — which lowers the temporal
    /// entropy the model must fit. The decode collapses fingers back to a flat key
    /// set regardless, so this only changes the *training target* layout. Computed
    /// once per lane at note-sequence build time (see
    /// `note_sequence::assign_sticky_fingers`); `false` = the per-tick pitch-sorted
    /// layout (`note_sequence::encode_fingers`).
    #[config(default = false)]
    pub sticky_fingers: bool,

    /// Loss weight on the **active** note fingers (those whose target is a real key,
    /// not `rest`) relative to the rest fingers (which keep weight `1.0`). Most
    /// fingers are `rest`, so the per-finger note NLL is dominated by predicting
    /// silence; raising this focuses gradient on the few sounding keys — the melodic
    /// accuracy `on*` measures, which actually determines whether the song is right.
    /// `1.0` reproduces the plain per-finger mean NLL. See
    /// `loss::fingers::nll_loss_active_weighted`.
    #[config(default = 1.0)]
    pub note_active_loss_weight: f32,

    /// When `true`, the note heads use a **prediction-matched** (assignment-invariant)
    /// loss instead of the fixed finger↔finger pairing: per tick, predicted fingers are
    /// matched to target fingers by a min-cost assignment (Hungarian over the F×F NLL
    /// cost), and each target is supervised under its matched prediction. So "right key,
    /// wrong finger" is not punished — only the target KEY SET must be covered (which is
    /// all the decode `sample_to_multihot` keeps anyway), freeing `z` from encoding the
    /// per-tick finger-assignment bookkeeping. The matching is computed on the *detached*
    /// cost (DETR-style: a target selector, not part of the autodiff graph); gradient
    /// flows through the matched NLL. When on, the reported note accuracies (`on*`/`sil*`/
    /// overall) are ALSO computed under the matching, so they stay honest. Independent of
    /// the data-side `sticky_fingers` layout. `note_active_loss_weight` still applies
    /// (used in both the matching cost and the final mean). See
    /// `loss::fingers::nll_loss_matched_eval`.
    #[config(default = false)]
    pub note_matched_loss: bool,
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

    /// Total width of the note-on segment: `note_on_fingers * note_on_bins`
    /// (a per-finger one-hot over the key classes, concatenated finger-major).
    pub fn note_on_width(&self) -> usize {
        self.note_on_fingers * self.note_on_bins
    }

    /// Total width of the note-off segment: `note_off_fingers * note_off_bins`.
    pub fn note_off_width(&self) -> usize {
        self.note_off_fingers * self.note_off_bins
    }

    /// The input/output ordered lengths.
    ///
    /// - Note-on, see [`Self::note_on_width`] (per-finger categoricals).
    /// - Note-off, see [`Self::note_off_width`] (per-finger categoricals).
    /// - Instrument, see [`Self::instrument_bins`] (single categorical).
    pub fn io_lengths(&self) -> Vec<usize> {
        vec![
            self.note_on_width(),  // note_on_fingers categoricals
            self.note_off_width(), // note_off_fingers categoricals
            self.instrument_bins,  // classification
        ]
    }

    /// # Shapes
    ///   - Input `[batch_size, sequence, `[Self::io_dim]`]`.
    ///   - Output.0 notes_on `[batch_size, sequence, `[Self::note_on_width]`]`.
    ///   - Output.1 notes_off_after `[batch_size, sequence, `[Self::note_off_width]`]`.
    ///   - Output.2 instruments `[batch_size, sequence, `[Self::instrument_bins]`]`.
    ///
    /// See [`Self::io_lengths`] for more info.
    pub fn split(&self, input: Tensor<3>) -> [Tensor<3>; 3] {
        let mut targets_split = input.split_with_sizes(self.io_lengths(), 2).into_iter();
        let notes_on = targets_split.next().unwrap();
        let notes_off_after = targets_split.next().unwrap();
        let instruments = targets_split.next().unwrap();
        assert!(targets_split.next().is_none());
        [notes_on, notes_off_after, instruments]
    }
}
