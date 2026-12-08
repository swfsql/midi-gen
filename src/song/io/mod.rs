//! The **io** of one lane tick: its layout ([`IoConfig`]), and the loss weights of the output
//! heads.
//!
//! The model input and the model output share this layout exactly. That is why the rim copy is
//! a fixed map, and why the two rims can be tied. The width of one lane tick:
//!
//! ```text
//! io = fingers·(1 + pc + octave + drum) + fingers + groups + members + 1 + 1 + (1 + fingers)
//!    = 8·(1 + 12 + 11 + 65) + 8 + 18 + 8 + 1 + 1 + 9 = 757   # the production layout
//!      #                                       stack ─┘   │   └─ change (the named slot)
//!      #                                        acting ───┘
//! ```
//!
//! The block of each finger is `[rest | pitch class | octave | drum key]`. A melodic lane
//! writes the pitch class and the octave, and leaves the drum key zero. Lane 9 does the
//! reverse. Drum-ness is the lane index alone (ADR-0006).

use super::instruments::{
    DRUM_KEYS, DRUM_PROGRAMS, INSTRUMENT_GROUP_BINS, INSTRUMENT_MEMBER_BINS, NON_DRUM_PROGRAMS,
};
use burn::config::Config;
use burn::prelude::*;

/// Which per-lane note-on **finger layout** the parse path computes (drives
/// [`crate::song::note_sequence::SingleTickNotes::note_on_finger_slots`], which
/// `to_tensor` reads). The layout is a relabeling of *which* finger plays each sounding
/// key — the IO contract, the output heads, restrike and sampling are all finger-agnostic,
/// so this is a contained, reversible experiment knob.
///
/// - [`Sticky`](Self::Sticky): the shipped default. A held key keeps its finger; new keys
///   fill the lowest free fingers ascending. Causal/streaming, minimal state churn, but
///   no pitch ordering (finger index is history-arbitrary). See
///   [`crate::song::note_sequence::assign_sticky_fingers`].
/// - [`MovingHand`](Self::MovingHand): an **offline, full-lookahead** layout that minimises
///   total finger pitch-movement (a finger parks on a pitch across rests for free; the
///   8-finger pool chains a new key onto the nearest parked finger only when no fresh
///   finger is free), then labels fingers by register so finger index tracks pitch (narrow
///   per-finger bands). Overflow drops the active key with least remaining duration
///   (incoming onsets kept), highest pitch as tiebreak. See
///   [`crate::song::note_sequence::assign_moving_hand_fingers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
pub enum FingerLayout {
    #[default]
    Sticky,
    MovingHand,
}

// TODO: consider adding:
// - on and off velocity (classification or gaussian, per tick)
// - channel_aftertouch (classification or gaussian, per tick)
// - pitch_bend (classification or gaussian, per tick)
// - cc1, cc7, cc10, cc91, cc93 (classification or gaussian, per tick)
// - map location (classification, per tick)
/// The **io layout** of one lane's tick — the widths every output head, sampler and cleaner
/// reads — plus the loss weights of the output heads. One `.mid` channel's tick serializes as
/// `[note_on (fingers·`[`Self::note_on_finger_width`]`) | restrike (fingers) |
/// instrument_group | instrument_member | stack (1) | acting (1) | change (1 + fingers)]`;
/// see [`Self::io_lengths`] / [`Self::split`].
///
/// **Two alphabets, deliberately kept apart.** [`Self::note_on_bins`] (129) and
/// [`Self::instrument_bins`] (122) are the *class* spaces — what
/// [`crate::song::note_sequence::SingleTickNotes`] stores internally and what the
/// key-aligned generation decode emits. The io does **not** use them: a key is carried
/// as `pitch class × octave` (or, on the drum lane, one flat
/// [`crate::song::instruments::DRUM_KEYS`] slot) and an instrument as `group × member`.
/// The io axes are what the model reads and writes; the class spaces are what the rest of
/// the codebase speaks.
///
/// **Why factored.** A key's two coordinates are each learned from every note that shares
/// them, instead of 128 unrelated output columns. The output heads are **chained**, not independent
/// (`P(pc) · P(oct | pc)`, `P(group) · P(member | group)`, see
/// `auto_regressive::model`): a product of two independent softmaxes is a rank-1 table, so
/// a model torn between C2 and D4 would put equal mass on the phantoms C4 and D2. The
/// chain rule is an identity, so the pair represents exactly what one wide softmax does,
/// with the interaction zero-init — "independent unless the data earns otherwise".
#[derive(Config, Debug, PartialEq)]
pub struct IoConfig {
    /// Size of the note **class** space, `{rest, key0..key127}` — the alphabet of
    /// [`crate::song::note_sequence::SingleTickNotes::note_on`] / `note_off_after` and of
    /// the key-aligned multi-hots the MIDI-emitting decode consumes (class `k + 1` = key
    /// `k`, class `0` = rest).
    ///
    /// **Not an io width.** The io carries a key as
    /// [`Self::key_pc_bins`] × [`Self::key_octave_bins`] (melodic lanes) or one
    /// [`Self::drum_key_bins`] slot (the drum lane); see [`Self::note_on_finger_width`].
    #[config(default = 129)]
    pub note_on_bins: usize,

    /// io axis: **pitch class** of a melodic key, `key % 12`. Half of the chained key
    /// split, and the factor the `note_on/in_mask` metric reads directly (its mass on the
    /// running collection's pitch classes is now an exact marginal).
    #[config(default = 12)]
    pub key_pc_bins: usize,

    /// io axis: **octave** of a melodic key, `key / 12` — 11 of them across the 128-key
    /// range. Chained on the pitch class: the octave output head emits 11 logits and a zero-init
    /// interaction corrects them per pitch class.
    #[config(default = 11)]
    pub key_octave_bins: usize,

    /// io axis: the **drum lane's flat key vocabulary** ([`DRUM_KEYS`]).
    ///
    /// Channel 9 is excluded from the pitch-class × octave split on purpose. A GM
    /// percussion note number selects a *sound*, not a pitch, so neither coordinate
    /// carries structure there — factoring would pay the phantom cost for no structural
    /// gain (kick 36 and crash 49 would leak onto side stick 37 and hi-mid tom 48). Lane 9
    /// keeps one flat softmax over this vocabulary; melodic lanes leave the segment zero.
    #[config(default = "DRUM_KEYS.len()")]
    pub drum_key_bins: usize,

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
    #[config(default = "crate::song::io::FingerLayout::Sticky")]
    pub finger_layout: FingerLayout,

    /// Prepend the **opening lead-in**: the 16 lanes' instrument establishment **serialized
    /// one lane per tick** (see [`crate::song::note_sequence::expand_lane`]).
    ///
    /// Without it, which instruments the lanes take is decided in a single tick, so the 16
    /// choices are 16 marginals drawn independently from one state. With it the opening
    /// becomes an autoregressive chain: each lane picks its instrument (or none, which is
    /// also the "this lane is unused" decision) conditioned on every lane before it — the
    /// same serialization the stack expansion already applies *within* a lane, applied
    /// *across* lanes, at the one place cross-lane independence hurts most (mid-song the SSM
    /// state conditions the lanes; at the opening there is no state yet).
    ///
    /// Costs `LANES` global ticks per song. What supervises the opening *tick* is a model-side
    /// matter — the start latents predict it (see
    /// [`IoArConfig::start_latents`](crate::auto_regressive::model::IoArConfig::start_latents))
    /// — so this flag is purely about serializing the establishments. `false` = the A/B
    /// control.
    #[config(default = true)]
    pub opening_lead_in: bool,

    /// Size of the instrument **class** space — the alphabet of
    /// [`crate::song::note_sequence::SingleTickNotes::instrument`].
    ///
    /// Ordering:
    /// - 1 No-instrument.
    /// - 114 Non-drum instruments.
    /// - 7 Drum instruments.
    ///
    /// **Not an io width** — the io carries [`Self::instrument_group_bins`] ×
    /// [`Self::instrument_member_bins`] instead (same reasoning as
    /// [`Self::note_on_bins`]).
    #[config(default = "1 + NON_DRUM_PROGRAMS.len() + DRUM_PROGRAMS.len()")]
    pub instrument_bins: usize,

    /// io axis: the instrument **group** — no-instrument, the 16 GM families, drums (see
    /// [`crate::song::instruments::INSTRUMENT_GROUP_BINS`]). A program seen a handful of
    /// times inherits its family's statistics from this axis instead of owning a lone
    /// output column that rots.
    #[config(default = "INSTRUMENT_GROUP_BINS")]
    pub instrument_group_bins: usize,

    /// io axis: the instrument **member** — dense position within the group's used-program
    /// list, chained on the group. 15 of the `18 × 8` cells have no program behind them;
    /// the conditional head learns to leave them empty and
    /// [`crate::song::instruments::InstrumentPick::Impossible`] catches a sampled stray.
    #[config(default = "INSTRUMENT_MEMBER_BINS")]
    pub instrument_member_bins: usize,

    /// **Silence↔detection axis** of the note-gate×key loss. Positive-weight on the **note
    /// gate**'s rare *active* fingers in its pos-weighted BCE (rest fingers keep weight `1.0`).
    /// The note gate decides "is this finger on?"; most fingers are `rest`, so a plain BCE
    /// collapses to all-off (missed notes) — raising this up-weights active detection (note-gate
    /// recall) against silence, exactly like `restrike_pos_weight`. Higher → fires more
    /// (recall↑, specificity/silence↓); too low over-silences, too high over-fires spurious
    /// fingers. `1.0` is a plain note-gate BCE. Lives in the note-gate term's *weighted mean*, so
    /// it barely changes total loss scale — only which slots dominate. Working default ~8×.
    /// Orthogonal to `note_key_loss_weight` (touches only the note gate). See
    /// `loss::note_gate_key::loss`.
    #[config(default = 1.0)]
    pub note_gate_pos_weight: f32,

    /// Whether a **falling edge** — a finger that sounded on the previous tick and rests now
    /// — is weighted like a positive by `note_gate_pos_weight` instead of like a held rest.
    ///
    /// The pos-weight is a *class* rebalancer (rare actives against abundant rests) applied
    /// to a signal that also encodes *direction*. Its negatives lump two unlike things: a
    /// silent finger staying silent — abundant, and free under the rim copy — and
    /// a sounding finger letting go, which is rare, real work, and the one case the rim copy
    /// actively opposes (it predicts "hold the note"). So per event an onset carries
    /// `note_gate_pos_weight`× the gradient of the release that mirrors it, and the rim copy
    /// leans the same way in both. This weights by **change** rather than by class, which is
    /// what `changed_tick_loss_weight` already does one level up at the tick.
    ///
    /// Measured on `runescape-harmony.mid`'s first window: of 181 changed lane-ticks, 86
    /// carry a falling edge (31 of the 37 in the frontier's `isolated` population), against 90
    /// onsets — the two directions are near-equal in frequency and were an order of magnitude
    /// apart in weight. `TrainingConfig::active_weight_covers_releases` covers only the 8 of
    /// those 86 where the lane goes *fully* silent; this covers the event itself.
    ///
    /// Only the note-gate term moves: a released finger is at rest, and the which-note losses are
    /// rest-masked by construction. A window's first tick has no predecessor inside it and so
    /// never counts as falling (at most one tick per window, and the trainer's windows carry
    /// the SSM state across, not the loss). `false` = the A/B control.
    #[config(default = true)]
    pub note_gate_weight_covers_releases: bool,

    /// **Which-note axis**, first factor: scale of the **pitch-class** head's masked
    /// 12-way NLL (trained only on active fingers of melodic lanes) relative to the note-gate
    /// BCE. `1.0` weights it equally with detection. Orthogonal to
    /// `note_gate_pos_weight` — does NOT affect silence. See `loss::note_gate_key::loss`.
    #[config(default = 1.0)]
    pub note_pc_loss_weight: f32,

    /// **Which-note axis**, second factor: scale of the **octave** head's masked 11-way
    /// NLL, evaluated on logits already corrected by the target pitch class (the chain's
    /// conditioning). Raise this over `note_pc_loss_weight` only if the model lands the
    /// right note in the wrong register.
    #[config(default = 1.0)]
    pub note_octave_loss_weight: f32,

    /// Scale of the **drum lane's** flat [`Self::drum_key_bins`]-way key NLL, the lane-9
    /// replacement for the pitch-class and octave terms. Its own knob because the two
    /// populations are disjoint (a lane-tick trains one or the other, never both) and
    /// drums are ~a third of the corpus's note events.
    #[config(default = 1.0)]
    pub note_drum_key_loss_weight: f32,

    /// Loss weight on the rare **restrike** positives (a key re-articulated while it
    /// keeps sounding — note-on stays high) inside the masked per-finger restrike BCE.
    /// Restrike=1 is rare even among *active* fingers (most active ticks are sustains or
    /// clean onsets), so a plain BCE collapses to all-zero and merges repeated notes /
    /// drum rolls into a single held note. This up-weights the restrike=1 targets
    /// against the abundant restrike=0; `1.0` is a plain masked BCE. The masked-positive
    /// **recall** (logged) is the honest guard against that collapse. See `loss::restrike`.
    #[config(default = 6.0)]
    pub restrike_pos_weight: f32,

    /// Scale of the restrike BCE term in the total loss, relative to the note-on term
    /// (itself scaled by `note_loss_scale`) and the instrument NLL. See `loss::restrike`.
    #[config(default = 1.0)]
    pub restrike_loss_weight: f32,

    /// Loss weight on the rare **stack-bit** positives in the per-tick stack BCE. The
    /// stack bit is `1` on the frozen continuation ticks of a serialized multi-finger
    /// change (a "stack"), `0` on first-of-stack and normal ticks — so positives are rare
    /// (only ticks `2..c` of each `c≥2` musical step). Up-weights them against the abundant
    /// `0`s so the output head doesn't collapse to all-zero (which would lose the clock-freeze
    /// grammar). `1.0` is a plain BCE; start near `restrike_pos_weight`. The logged
    /// stack recall is the collapse guard. See `loss::restrike` (reused).
    #[config(default = 6.0)]
    pub stack_pos_weight: f32,

    /// Scale of the stack-bit BCE term in the total loss, relative to the other output heads.
    #[config(default = 1.0)]
    pub stack_loss_weight: f32,

    /// Scale of the **acting-lane** NLL — the 17-way "which lane changes at the next tick"
    /// categorical read across the 16 lanes' `acting` columns plus a `none` reference (see
    /// [`Self::acting_width`]).
    ///
    /// This is the scheduler of the whole serialized grammar: generation reads it to decide
    /// which lane is allowed to move, and every other lane is copied verbatim. An output head that
    /// under-trains here does not merely mispredict a column, it hands the tick to the wrong
    /// lane — so it carries the same `1.0` the instrument group does rather than a fraction.
    #[config(default = 1.0)]
    pub acting_loss_weight: f32,

    /// Scale of the **change-slot** NLL — the `1 + fingers`-way "which slot does the acting
    /// lane change" categorical, chained on the acting lane and masked to it (see
    /// [`Self::change_bins`]).
    #[config(default = 1.0)]
    pub change_loss_weight: f32,

    /// Scale of the instrument **member** NLL relative to the **group** NLL (which carries
    /// the total's implicit `1.0`). The member term is masked where the target group is
    /// no-instrument — a very common state, since a lane that never sounds holds it for the
    /// whole song and there is no member to predict there.
    #[config(default = 1.0)]
    pub instrument_member_loss_weight: f32,

    /// **Changed-tick-weighted loss**: per-tick loss weight on **changed**
    /// ticks — ticks whose io CONTENT differs from the previous tick in the window
    /// (onset / release / relocation / restrike / instrument change) — with hold
    /// ticks (sustains / rests) staying at `1.0`. Most ticks are holds whose
    /// prediction the rim copy reproduces for free, so a uniform per-tick mean
    /// gives the rare events that actually move the model only a few percent of the
    /// gradient. The weight folds into every output head's *weighted mean* (note gate, key,
    /// restrike, instrument, stack), so the total loss scale barely changes — only the per-tick
    /// shares shift (same mechanism as the `*_pos_weight`s, on the time axis).
    /// "Content" excludes the scheduler tail (`stack | acting | change`) — see
    /// `regression::content_width`. Those three move on every lane at every tick by
    /// construction, so comparing the whole io would mark everything changed and flatten this
    /// weight into a no-op. The first tick of each patch window counts as a changed tick (no
    /// previous tick to compare; it is also where the detached SSM state is coldest). `1.0`
    /// disables (byte-identical unweighted path).
    #[config(default = 1.0)]
    pub changed_tick_loss_weight: f32,
}

impl IoConfig {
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

    /// Width of **one note-on finger's** block:
    /// `[rest/note gate (1) | pitch class | octave | drum key]`.
    ///
    /// All 16 lanes share the width; which sub-segment is live depends on the lane. A
    /// melodic lane writes the pitch-class and octave one-hots and leaves the drum segment
    /// zero; the drum lane does the reverse. Both leave the note-gate column meaning the same
    /// thing, so silence and restrike stay lane-agnostic.
    pub fn note_on_finger_width(&self) -> usize {
        1 + self.key_pc_bins + self.key_octave_bins + self.drum_key_bins
    }

    /// Offset of the **pitch-class** sub-segment inside a finger's block (right after the
    /// note-gate column).
    pub const fn key_pc_offset(&self) -> usize {
        1
    }

    /// Offset of the **octave** sub-segment inside a finger's block.
    pub const fn key_octave_offset(&self) -> usize {
        1 + self.key_pc_bins
    }

    /// Offset of the **drum key** sub-segment inside a finger's block.
    pub const fn drum_key_offset(&self) -> usize {
        1 + self.key_pc_bins + self.key_octave_bins
    }

    /// Total width of the note-on segment: `note_on_fingers * note_on_finger_width`
    /// (per-finger blocks concatenated finger-major).
    pub fn note_on_width(&self) -> usize {
        self.note_on_fingers * self.note_on_finger_width()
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

    /// Width of the **stack-bit** segment: a single sigmoid bit per tick, `1` iff more ticks
    /// of this musical step follow. Always `1`. See the stack-expansion pass in
    /// [`crate::song::note_sequence`].
    ///
    /// On the aligned grid the bit is **global** — the lanes are serialized too, so "does
    /// this musical step continue?" has one answer and every lane's column carries it.
    pub const fn stack_width(&self) -> usize {
        1
    }

    /// Width of the **acting** segment: one sigmoid-shaped column per lane, `1` iff this
    /// lane is the one changing at this global tick. Always `1`.
    ///
    /// Across the 16 lanes it is a **one-hot**, and the loss reads it as one — a single
    /// 17-way categorical over `{lane 0 … lane 15, no lane acts}` rather than 16 independent
    /// bits (see `loss::acting`). That is the point of serializing the lanes: a sampled tick
    /// can move at most one lane, so a cross-lane leak has to *displace* a real event
    /// instead of riding alongside it.
    pub const fn acting_width(&self) -> usize {
        1
    }

    /// Width of the **change** segment: which slot the acting lane is changing,
    /// `[instrument | finger 0 … finger F-1]` (see
    /// [`ChangeSlot`](crate::song::note_sequence::ChangeSlot)).
    ///
    /// Chained on [`Self::acting_width`] exactly as the member is chained on the group:
    /// `P(which lane) · P(which slot | that lane)`. All-zero — and loss-masked — on a lane
    /// that is not acting, because there is no slot to name.
    pub const fn change_bins(&self) -> usize {
        1 + self.note_on_fingers
    }

    /// The input/output ordered lengths.
    ///
    /// - Note-on, see [`Self::note_on_width`] (per-finger `note gate × pc × octave × drum key`).
    /// - Restrike, see [`Self::restrike_width`] (per-finger sigmoid bits).
    /// - Instrument group, see [`Self::instrument_group_bins`] (single categorical).
    /// - Instrument member, see [`Self::instrument_member_bins`] (single categorical,
    ///   chained on the group).
    /// - Stack bit, see [`Self::stack_width`] (single sigmoid bit).
    pub fn io_lengths(&self) -> Vec<usize> {
        vec![
            self.note_on_width(),        // note_on_fingers blocks
            self.restrike_width(),       // note_on_fingers sigmoid bits
            self.instrument_group_bins,  // classification
            self.instrument_member_bins, // classification | group
            self.stack_width(),          // single sigmoid bit
            self.acting_width(),         // single column; a one-hot ACROSS the lanes
            self.change_bins(),          // classification | acting
        ]
    }

    /// # Shapes
    ///   - Input `[batch_size, sequence, `[Self::io_dim]`]`.
    ///   - Output.0 notes_on `[batch_size, sequence, `[Self::note_on_width]`]`.
    ///   - Output.1 restrike `[batch_size, sequence, `[Self::restrike_width]`]`.
    ///   - Output.2 instrument group `[batch_size, sequence, `[Self::instrument_group_bins]`]`.
    ///   - Output.3 instrument member `[batch_size, sequence, `[Self::instrument_member_bins]`]`.
    ///   - Output.4 stack `[batch_size, sequence, `[Self::stack_width]`]`.
    ///   - Output.5 acting `[batch_size, sequence, `[Self::acting_width]`]`.
    ///   - Output.6 change `[batch_size, sequence, `[Self::change_bins]`]`.
    ///
    /// See [`Self::io_lengths`] for more info.
    pub fn split(&self, input: Tensor<3>) -> [Tensor<3>; 7] {
        let mut targets_split = input.split_with_sizes(self.io_lengths(), 2).into_iter();
        let notes_on = targets_split.next().unwrap();
        let restrike = targets_split.next().unwrap();
        let instrument_group = targets_split.next().unwrap();
        let instrument_member = targets_split.next().unwrap();
        let stack = targets_split.next().unwrap();
        let acting = targets_split.next().unwrap();
        let change = targets_split.next().unwrap();
        assert!(targets_split.next().is_none());
        [
            notes_on,
            restrike,
            instrument_group,
            instrument_member,
            stack,
            acting,
            change,
        ]
    }
}

#[cfg(test)]
mod tests;
