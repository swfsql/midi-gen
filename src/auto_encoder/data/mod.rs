use super::instruments::{DRUM_PROGRAMS, NON_DRUM_PROGRAMS};
use burn::config::Config;
use burn::prelude::*;

/// Which per-lane note-on **finger layout** the parse path computes (drives
/// [`crate::auto_encoder::note_sequence::SingleTickNotes::note_on_finger_slots`], which
/// `to_tensor` reads). The layout is a relabeling of *which* finger plays each sounding
/// key — the IO contract, decoder heads, restrike and sampling are all finger-agnostic,
/// so this is a contained, reversible experiment knob.
///
/// - [`Sticky`](Self::Sticky): the shipped default. A held key keeps its finger; new keys
///   fill the lowest free fingers ascending. Causal/streaming, minimal state churn, but
///   no pitch ordering (finger index is history-arbitrary). See
///   [`crate::auto_encoder::note_sequence::assign_sticky_fingers`].
/// - [`MovingHand`](Self::MovingHand): an **offline, full-lookahead** layout that minimises
///   total finger pitch-movement (a finger parks on a pitch across rests for free; the
///   8-finger pool chains a new key onto the nearest parked finger only when no fresh
///   finger is free), then labels fingers by register so finger index tracks pitch (narrow
///   per-finger bands). Overflow drops the active key with least remaining duration
///   (incoming onsets kept), highest pitch as tiebreak. See
///   [`crate::auto_encoder::note_sequence::assign_moving_hand_fingers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FingerLayout {
    Sticky,
    MovingHand,
}

impl Default for FingerLayout {
    fn default() -> Self {
        FingerLayout::Sticky
    }
}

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

    /// How many simultaneous note-on "fingers" (polyphony slots) are modelled per
    /// tick. Each finger is an independent [`Self::note_on_bins`]-way categorical;
    /// the active keys are sorted ascending and assigned to successive fingers,
    /// unused fingers select the rest class, and ticks with more active keys than
    /// fingers drop the highest-pitched overflow.
    #[config(default = 8)]
    pub note_on_fingers: usize,

    /// Which note-on finger layout the parse path computes (see [`FingerLayout`]).
    /// Defaults to the shipped `Sticky`; `MovingHand` is the experimental
    /// movement-minimising layout (A/B it via the band diagnostic before a run).
    #[config(default = "crate::auto_encoder::data::FingerLayout::Sticky")]
    pub finger_layout: FingerLayout,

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

    /// **Silence↔detection axis** of the gate×key note loss. Positive-weight on the **gate**
    /// head's rare *active* fingers in its pos-weighted BCE (rest fingers keep weight `1.0`).
    /// The gate decides "is this finger on?"; most fingers are `rest`, so a plain BCE
    /// collapses to all-off (missed notes) — raising this up-weights active detection (gate
    /// recall) against silence, exactly like `restrike_pos_weight`. Higher → fires more
    /// (recall↑, specificity/silence↓); too low over-silences, too high over-fires spurious
    /// fingers. `1.0` is a plain gate BCE. Lives in the gate term's *weighted mean*, so it
    /// barely changes total loss scale — only which slots dominate. Working default ~8×.
    /// Orthogonal to `note_key_loss_weight` (touches only the gate). See `loss::gate_key::loss`.
    #[config(default = 1.0)]
    pub note_gate_pos_weight: f32,

    /// **Whether-note↔which-note axis** of the gate×key note loss: scale of the **key** head's
    /// masked 128-way NLL (which key, trained only on active fingers) relative to the gate BCE.
    /// `1.0` weights pitch equally with detection. Orthogonal to `note_gate_pos_weight` — does
    /// NOT affect silence, so leave it at `1.0` unless `on*` (`key_acc_active`) specifically
    /// lags an already-calibrated gate, then raise to give which-note more gradient share.
    /// Lowering relaxes the demand that `z` disambiguate all 128 pitches → a *lossy* codebook-
    /// ppl lever (discards pitch detail); prefer the tau-squeeze for AR-friendly ppl instead.
    /// See `loss::gate_key::loss`.
    #[config(default = 1.0)]
    pub note_key_loss_weight: f32,

    /// Loss weight on the rare **restrike** positives (a key re-articulated while it
    /// keeps sounding — note-on stays high) inside the masked per-finger restrike BCE.
    /// Restrike=1 is rare even among *active* fingers (most active ticks are sustains or
    /// clean onsets), so a plain BCE collapses to all-zero and merges repeated notes /
    /// drum rolls into a single held note. This up-weights the restrike=1 targets
    /// against the abundant restrike=0; `1.0` is a plain masked BCE. The masked-positive
    /// **recall** (logged) is the honest guard against that collapse. See `loss::restrike`.
    #[config(default = 6.0)]
    pub restrike_pos_weight: f32,

    /// Scale of the restrike BCE term in the total AE loss, relative to the note-on NLL
    /// (itself scaled by `note_loss_scale`), the instrument NLL and the KL term. See
    /// `loss::restrike`.
    #[config(default = 1.0)]
    pub restrike_loss_weight: f32,

    /// Loss weight on the rare **stack-bit** positives in the per-tick stack BCE. The
    /// stack bit is `1` on the frozen continuation ticks of a serialized multi-finger
    /// change (a "stack"), `0` on first-of-stack and normal ticks — so positives are rare
    /// (only ticks `2..c` of each `c≥2` step). Up-weights them against the abundant `0`s
    /// so the head doesn't collapse to all-zero (which would lose the clock-freeze
    /// grammar). `1.0` is a plain BCE; start near `restrike_pos_weight`. The logged
    /// stack recall is the collapse guard. See `loss::restrike` (reused).
    #[config(default = 6.0)]
    pub stack_pos_weight: f32,

    /// Scale of the stack-bit BCE term in the total AE loss, relative to the other heads.
    #[config(default = 1.0)]
    pub stack_loss_weight: f32,

    /// **Transition-weighted reconstruction**: per-tick loss weight on **transition**
    /// ticks — ticks whose io content differs from the previous tick in the window
    /// (onset / release / restrike / stack sub-change / instrument change) — with hold
    /// ticks (sustains / rests) staying at `1.0`. Most ticks are holds whose
    /// reconstruction the SSM state carries trivially, so a uniform per-tick mean gives
    /// the rare events that actually move the model only a few percent of the gradient.
    /// The weight folds into every reconstruction head's *weighted mean* (gate, key,
    /// restrike, instrument, stack), so the total loss scale barely changes — only the
    /// per-tick shares shift (same mechanism as the `*_pos_weight`s, on the time axis).
    /// The first tick of each patch window counts as a transition (no previous tick to
    /// compare; it is also where the detached SSM state is coldest). `1.0` disables
    /// (byte-identical unweighted path). The codebook regularizer is not tick-weighted.
    #[config(default = 1.0)]
    pub transition_loss_weight: f32,

    /// **Codebook sharpness** weight: scale of the mean per-tick assignment-entropy
    /// term `λ_sharp · mean_t H(p_t)` in the total loss. Minimizing it pushes each
    /// tick's soft assignment to commit to few codes (low per-tick perplexity — the
    /// AR-friendliness axis) and, unlike a forced tau, also hands the **encoder**
    /// gradient to move `ẑ` toward code directions (a commitment-loss effect) and the
    /// learned `tau` gradient to sharpen. Replaces the old global ±KL-to-uniform term:
    /// its `neg_kl` direction *maximized* per-tick entropy (per-tick-uniform
    /// assignments — diffuseness, not usage diversity), which kept `z = probs·codebook`
    /// a near-centroid blend: small magnitude, low contrast — a weak conditioning
    /// signal for the decoder. Pair with [`Self::codebook_usage_weight`] (the
    /// anti-collapse half of the mutual-information split). `0.0` disables.
    #[config(default = 0.01)]
    pub codebook_sharpness_weight: f32,

    /// **Codebook usage** weight: scale of the negative batch-usage entropy term
    /// `−λ_use · H(p̄)` (`p̄` = the window-mean assignment) in the total loss.
    /// Minimizing it *maximizes* the aggregate usage entropy — codes stay alive and
    /// spread over the window — without touching per-tick sharpness. Together with
    /// [`Self::codebook_sharpness_weight`] this is the mutual-information decomposition
    /// of the old single KL knob: sharp per tick, diverse across ticks. Keep this ≥ the
    /// sharpness weight so the collapse-to-one-code direction is never net-favored.
    /// `0.0` disables.
    #[config(default = 0.02)]
    pub codebook_usage_weight: f32,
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

    /// Total width of the **restrike** segment: one sigmoid bit per note-on finger
    /// (`note_on_fingers`). The restrike bit for finger `f` means "the note currently
    /// held in finger `f` is being re-articulated *now*" (a legato re-strike while
    /// note-on stays high) — present-tense, exploiting the sticky finger↔key binding so
    /// it needn't re-specify the key. Replaces the former note-off head, whose genuine
    /// note-ends were already inferable from the note-on falling edge.
    pub fn restrike_width(&self) -> usize {
        self.note_on_fingers
    }

    /// Width of the **stack-bit** segment: a single sigmoid bit per tick, `1` iff this
    /// tick holds the previous tick's clock value (the frozen continuation of a
    /// serialized multi-finger change). Always `1`. See the stack-expansion pass in
    /// [`crate::auto_encoder::note_sequence`].
    pub const fn stack_width(&self) -> usize {
        1
    }

    /// The input/output ordered lengths.
    ///
    /// - Note-on, see [`Self::note_on_width`] (per-finger categoricals).
    /// - Restrike, see [`Self::restrike_width`] (per-finger sigmoid bits).
    /// - Instrument, see [`Self::instrument_bins`] (single categorical).
    /// - Stack bit, see [`Self::stack_width`] (single sigmoid bit).
    pub fn io_lengths(&self) -> Vec<usize> {
        vec![
            self.note_on_width(),   // note_on_fingers categoricals
            self.restrike_width(),  // note_on_fingers sigmoid bits
            self.instrument_bins,   // classification
            self.stack_width(),     // single sigmoid bit
        ]
    }

    /// # Shapes
    ///   - Input `[batch_size, sequence, `[Self::io_dim]`]`.
    ///   - Output.0 notes_on `[batch_size, sequence, `[Self::note_on_width]`]`.
    ///   - Output.1 restrike `[batch_size, sequence, `[Self::restrike_width]`]`.
    ///   - Output.2 instruments `[batch_size, sequence, `[Self::instrument_bins]`]`.
    ///   - Output.3 stack `[batch_size, sequence, `[Self::stack_width]`]`.
    ///
    /// See [`Self::io_lengths`] for more info.
    pub fn split(&self, input: Tensor<3>) -> [Tensor<3>; 4] {
        let mut targets_split = input.split_with_sizes(self.io_lengths(), 2).into_iter();
        let notes_on = targets_split.next().unwrap();
        let restrike = targets_split.next().unwrap();
        let instruments = targets_split.next().unwrap();
        let stack = targets_split.next().unwrap();
        assert!(targets_split.next().is_none());
        [notes_on, restrike, instruments, stack]
    }
}

#[cfg(test)]
mod tests;
