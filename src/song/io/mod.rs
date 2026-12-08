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

/// The note-on **finger layout** of each lane that the parse path computes. It drives
/// [`crate::song::note_sequence::SingleTickNotes::note_on_finger_slots`], which `to_tensor`
/// reads. The layout only relabels *which* finger plays each sounding key. The io contract,
/// the output heads, the restrike and the sampling do not depend on the finger. Thus this
/// knob is contained and reversible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
pub enum FingerLayout {
    /// The causal layout, and the default of this enum. A held key keeps its finger. New keys
    /// fill the lowest free fingers, in ascending order. It streams, with little state churn.
    /// But it has no pitch order: the finger index depends on the history. See
    /// [`crate::song::note_sequence::assign_sticky_fingers`].
    #[default]
    Sticky,
    /// The **offline** layout with full look-ahead (ADR-0012). It minimizes the total pitch
    /// movement of the fingers. A finger parks on a pitch across rests at no cost. The pool
    /// of 8 fingers chains a new key onto the nearest parked finger only when no fresh finger
    /// is free. Then it labels the fingers by register, so the finger index follows the pitch
    /// (a narrow band for each finger).
    ///
    /// The overflow drops the sounding key with the least remaining duration, and keeps the
    /// incoming onsets. The highest pitch breaks a tie. See
    /// [`crate::song::note_sequence::assign_moving_hand_fingers`].
    MovingHand,
}

// TODO: consider adding:
// - on and off velocity (classification or gaussian, per tick)
// - channel_aftertouch (classification or gaussian, per tick)
// - pitch_bend (classification or gaussian, per tick)
// - cc1, cc7, cc10, cc91, cc93 (classification or gaussian, per tick)
// - map location (classification, per tick)
/// The **io layout** of one lane tick, and the loss weights of the output heads. Each output
/// head, the sampler and the legality projection read these widths. A lane tick serializes as
/// `[note_on (fingers·`[`Self::note_on_finger_width`]`) | restrike (fingers) |
/// instrument_group | instrument_member | stack (1) | acting (1) | change (1 + fingers)]`
/// (see [`Self::io_lengths`] and [`Self::split`]).
///
/// **Two alphabets, kept apart on purpose.** [`Self::note_on_bins`] (129) and
/// [`Self::instrument_bins`] (122) are the *class* spaces.
/// [`crate::song::note_sequence::SingleTickNotes`] stores them, and the key-aligned
/// generation decode writes them. The rest of the codebase uses the class spaces.
///
/// The io does **not** use them. The io carries a key as `pitch class × octave`, or as one
/// flat [`crate::song::instruments::DRUM_KEYS`] entry on the drum lane. It carries an
/// instrument as `group × member`. The model reads and writes these io axes.
///
/// **Why factored.** The model learns each coordinate of a key from each note that shares
/// it, not from 128 unrelated output columns. The output heads are **chained**, not
/// independent (`P(pc) · P(oct | pc)`, `P(group) · P(member | group)`, see
/// `auto_regressive::model`). A product of two independent softmaxes is a rank-1 table. Then
/// a model that hesitates between C2 and D4 puts equal mass on the phantoms C4 and D2.
///
/// The chain rule is an identity, so the pair represents exactly what one wide softmax does.
/// The interaction starts at zero: the coordinates are independent until the data shows
/// otherwise.
#[derive(Config, Debug, PartialEq)]
pub struct IoConfig {
    /// The size of the note **class** space, `{rest, key0..key127}`. It is the alphabet of
    /// [`crate::song::note_sequence::SingleTickNotes::note_on`] and `note_off_after`. It is
    /// also the alphabet of the key-aligned multi-hots that the MIDI-writing decode reads.
    /// Class `k + 1` is key `k`, and class `0` is rest.
    ///
    /// **Not an io width.** The io carries a key as [`Self::key_pc_bins`] ×
    /// [`Self::key_octave_bins`] on a melodic lane, or as one [`Self::drum_key_bins`] entry on
    /// the drum lane (see [`Self::note_on_finger_width`]).
    #[config(default = 129)]
    pub note_on_bins: usize,

    /// An io axis: the **pitch class** of a melodic key, `key % 12`. It is the first half of
    /// the chained key split. The `note_on/in_mask` metric reads this factor directly. Its
    /// mass on the pitch classes of the running collection is an exact marginal.
    #[config(default = 12)]
    pub key_pc_bins: usize,

    /// An io axis: the **octave** of a melodic key, `key / 12`. The 128-key range has 11 of
    /// them. It is chained on the pitch class. The octave output head gives 11 logits, and an
    /// interaction that starts at zero corrects them for each pitch class.
    #[config(default = 11)]
    pub key_octave_bins: usize,

    /// An io axis: the **flat key vocabulary of the drum lane** ([`DRUM_KEYS`]).
    ///
    /// The pitch-class × octave split leaves out channel 9 on purpose. A GM percussion note
    /// number selects a *sound*, not a pitch. Thus neither coordinate carries structure there.
    /// A factored key would pay the phantom cost for no structural gain. Kick 36 and crash 49
    /// would leak onto side stick 37 and hi-mid tom 48.
    ///
    /// Lane 9 keeps one flat softmax over this vocabulary. The melodic lanes leave the segment
    /// zero.
    #[config(default = "DRUM_KEYS.len()")]
    pub drum_key_bins: usize,

    /// The number of note-on fingers of each lane tick. [`Self::finger_layout`] gives each
    /// sounding key to one finger, and an unused finger takes the rest class. The layout also
    /// sets which keys drop when more keys sound than there are fingers.
    #[config(default = 8)]
    pub note_on_fingers: usize,

    /// The note-on finger layout that the parse path computes (see [`FingerLayout`]). The
    /// default is `Sticky`. `MovingHand` is the layout with minimum movement (ADR-0012).
    /// Compare the two with the band diagnostic before a run.
    #[config(default = "crate::song::io::FingerLayout::Sticky")]
    pub finger_layout: FingerLayout,

    /// Whether to prepend the **lead-in**, in which the 16 lanes name their instruments, **one
    /// lane for each tick** (see [`crate::song::note_sequence::expand_lane`]).
    ///
    /// Without it, one tick decides the instruments of all the lanes. Then the 16 choices are
    /// 16 marginals that the model draws independently from one state. With it, the opening is
    /// an autoregressive chain. Each lane picks its instrument, conditional on each lane before
    /// it. "No instrument" is also the decision that the lane is unused.
    ///
    /// The stack expansion applies the same serialization *in* a lane. The lead-in applies it
    /// *across* the lanes, at the one place where the cross-lane independence hurts most. Later
    /// in the song, the SSM state conditions the lanes. At the opening, there is no state yet.
    ///
    /// It costs `LANES` ticks for each song. The loss supervises the opening *tick*, which the
    /// output at the last start latent predicts (see
    /// [`IoArConfig::start_latents`](crate::auto_regressive::model::IoArConfig::start_latents)).
    /// Thus this flag only serializes the instrument names. `false` is the A/B control.
    #[config(default = true)]
    pub opening_lead_in: bool,

    /// The size of the instrument **class** space: the alphabet of
    /// [`crate::song::note_sequence::SingleTickNotes::instrument`].
    ///
    /// The order:
    /// - 1 No-instrument.
    /// - 114 Non-drum instruments.
    /// - 7 Drum instruments.
    ///
    /// **Not an io width.** The io carries [`Self::instrument_group_bins`] ×
    /// [`Self::instrument_member_bins`] instead, for the same reason as
    /// [`Self::note_on_bins`].
    #[config(default = "1 + NON_DRUM_PROGRAMS.len() + DRUM_PROGRAMS.len()")]
    pub instrument_bins: usize,

    /// An io axis: the instrument **group**. It holds no instrument, the 16 GM families and the
    /// drums (see [`crate::song::instruments::INSTRUMENT_GROUP_BINS`]). A rare program gets
    /// the statistics of its family from this axis. It does not own a lone output column that
    /// the training seldom updates.
    #[config(default = "INSTRUMENT_GROUP_BINS")]
    pub instrument_group_bins: usize,

    /// An io axis: the instrument **member**, the dense position in the list of the used
    /// programs of the group. It is chained on the group. 15 of the `18 × 8` cells have no
    /// program behind them. The chained output head learns to leave them empty, and
    /// [`crate::song::instruments::InstrumentPick::Impossible`] catches a stray sample.
    #[config(default = "INSTRUMENT_MEMBER_BINS")]
    pub instrument_member_bins: usize,

    /// **The silence↔detection axis** of the note-gate×key loss: the positive weight of the
    /// rare *active* fingers in the pos-weighted BCE of the **note gate**. The resting fingers
    /// keep the weight `1.0`.
    ///
    /// The note gate decides "is this finger on?". Most fingers rest, so a plain BCE collapses
    /// to all off (missed notes). A higher value raises the weight of active detection
    /// (note-gate recall) against silence, exactly like `restrike_pos_weight`. `1.0` is a plain
    /// note-gate BCE.
    ///
    /// A higher value fires more (recall↑, specificity and silence↓). A value that is too low
    /// silences too much. A value that is too high fires spurious fingers.
    ///
    /// The weight is in the *weighted mean* of the note-gate term. Thus it changes the total
    /// loss scale little, and only changes which fingers dominate. It is orthogonal to the
    /// which-note weights (`note_pc_loss_weight`, `note_octave_loss_weight`,
    /// `note_drum_key_loss_weight`), because it changes only the note gate. See
    /// `loss::note_gate_key::loss`.
    #[config(default = 1.0)]
    pub note_gate_pos_weight: f32,

    /// Whether `note_gate_pos_weight` weights a **falling edge** like a positive, not like a
    /// held rest. A falling edge is a finger that sounded on the previous tick and rests now.
    ///
    /// The pos-weight is a *class* rebalancer (rare actives against abundant rests). It applies
    /// to a signal that also encodes *direction*. Its negatives lump two unlike things:
    ///
    /// - a resting finger that stays at rest: abundant, and free under the rim copy,
    /// - a sounding finger that releases: rare, real work, and the one case that the rim copy
    ///   opposes (it predicts "hold the note").
    ///
    /// Thus, for each event, an onset carries `note_gate_pos_weight`× the gradient of the
    /// release that mirrors it. The rim copy also leans the same way in both. This knob weights
    /// by **change**, not by class. `changed_tick_loss_weight` does the same one level up, at
    /// the tick.
    ///
    /// In one measured window, 86 of 181 changed lane ticks carry a falling edge, against 90
    /// onsets. 31 of the 86 falling edges are in the 37 `isolated` changed ticks of the
    /// frontier. The two directions are almost equal in frequency.
    /// `TrainingConfig::active_weight_covers_releases` covers only the 8 of those 86 where the
    /// whole lane stops sounding. This knob covers the event itself.
    ///
    /// Only the note-gate term changes. A released finger is at rest, and the which-note losses
    /// mask the resting fingers by construction. The first tick of a window has no previous
    /// tick in the window, so it never counts as falling. This affects at most one tick of each
    /// window. The windows of the trainer carry the SSM state across, not the loss. `false` is
    /// the A/B control.
    #[config(default = true)]
    pub note_gate_weight_covers_releases: bool,

    /// **The which-note axis**, first factor: the scale of the masked 12-way NLL of the
    /// **pitch-class** output head, relative to the note-gate BCE. It trains only on the active
    /// fingers of the melodic lanes. `1.0` weights it equally with detection. It is orthogonal
    /// to `note_gate_pos_weight`, and it does NOT affect silence. See
    /// `loss::note_gate_key::loss`.
    #[config(default = 1.0)]
    pub note_pc_loss_weight: f32,

    /// **The which-note axis**, second factor: the scale of the masked 11-way NLL of the
    /// **octave** output head. The loss reads the logits after the target pitch class corrects
    /// them (the condition of the chain). Raise this above `note_pc_loss_weight` only if the
    /// model puts the right note in the wrong register.
    #[config(default = 1.0)]
    pub note_octave_loss_weight: f32,

    /// The scale of the flat [`Self::drum_key_bins`]-way key NLL of the **drum lane**. On lane
    /// 9, it replaces the pitch-class and octave terms. It has its own knob, because the two
    /// populations are disjoint: a lane tick trains one or the other, never both. Also, the
    /// drums are about a third of the note events of the corpus.
    #[config(default = 1.0)]
    pub note_drum_key_loss_weight: f32,

    /// The loss weight of the rare **restrike** positives in the masked restrike BCE of each
    /// finger. A restrike strikes a key again while it keeps sounding: the note-on stays high.
    ///
    /// Restrike=1 is rare even on *active* fingers, because most active finger ticks keep
    /// their key sounding or are clean onsets. Thus a plain BCE collapses to all zero. It then
    /// merges repeated notes and drum rolls into one long note. This weight raises the
    /// restrike=1 targets against the abundant restrike=0. `1.0` is a plain masked BCE.
    ///
    /// The logged **recall** of the masked positives is the honest guard against that
    /// collapse. See `loss::restrike`.
    #[config(default = 6.0)]
    pub restrike_pos_weight: f32,

    /// The scale of the restrike BCE term in the total loss, relative to the note-on term and
    /// the instrument NLL. `note_loss_scale` scales the note-on term. See `loss::restrike`.
    #[config(default = 1.0)]
    pub restrike_loss_weight: f32,

    /// The loss weight of the rare **stack-bit** positives in the stack BCE of each tick. The
    /// stack bit is `1` when more ticks of the musical step follow, and `0` on the settled
    /// tick. Thus the positives are rare: `c - 1` ticks of each musical step of `c ≥ 2` ticks.
    /// This weight raises them against the abundant `0`s, so that the output head does not
    /// collapse to all zero. That collapse would lose the clock freeze of the grammar.
    ///
    /// `1.0` is a plain BCE. Start near `restrike_pos_weight`. The logged stack recall is the
    /// guard against the collapse. The loss reuses `loss::restrike`.
    #[config(default = 6.0)]
    pub stack_pos_weight: f32,

    /// The scale of the stack-bit BCE term in the total loss, relative to the other output
    /// heads.
    #[config(default = 1.0)]
    pub stack_loss_weight: f32,

    /// The scale of the **acting-lane** NLL: the 17-way categorical "which lane changes at the
    /// next tick". It reads the `acting` columns of the 16 lanes and a `none` reference (see
    /// [`Self::acting_width`]).
    ///
    /// This is the scheduler of the whole serialized grammar. Generation reads it to decide
    /// which lane can move. Generation copies each other lane verbatim. An output head that
    /// under-trains here does not only mispredict a column. It gives the tick to the wrong
    /// lane. Thus it carries the same `1.0` as the instrument group, not a fraction.
    #[config(default = 1.0)]
    pub acting_loss_weight: f32,

    /// The scale of the **change-slot** NLL: the `1 + fingers`-way categorical of the named
    /// slot of the acting lane. It is chained on the acting lane and masked to it (see
    /// [`Self::change_bins`]).
    #[config(default = 1.0)]
    pub change_loss_weight: f32,

    /// The scale of the instrument **member** NLL, relative to the **group** NLL (which carries
    /// the implicit `1.0` of the total). The loss masks the member term where the target group
    /// is no instrument. This state is very common, because a lane that never sounds holds it
    /// for the whole song. There is no member to predict there.
    #[config(default = 1.0)]
    pub instrument_member_loss_weight: f32,

    /// **The changed-tick-weighted loss**: the loss weight of each **changed tick**. Its io
    /// content differs from the previous tick in the window. It is an onset, a release, a
    /// relocation, a restrike or an instrument change. A hold (its notes keep sounding, or it
    /// rests) stays at `1.0`. Most ticks are holds, and the rim copy predicts them for free.
    /// Thus a uniform mean over the ticks gives only a few percent of the gradient to the rare
    /// events that move the model.
    ///
    /// The weight folds into the *weighted mean* of each output head (note gate, key, restrike,
    /// instrument, stack, acting lane and change slot). Thus the total loss scale changes
    /// little, and only the shares of the ticks shift. This is the mechanism of the
    /// `*_pos_weight`s, on the time axis.
    ///
    /// "Content" excludes the scheduler tail (`stack | acting | change`, see
    /// `regression::content_width`). Those three columns move on each lane at each tick by
    /// construction. A comparison of the whole io would mark each tick as changed, and this
    /// weight would do nothing. The first tick of each window counts as a changed tick. It has
    /// no previous tick to compare, and the detached SSM state is coldest there. `1.0` turns
    /// the weight off (the unweighted path, byte for byte).
    #[config(default = 1.0)]
    pub changed_tick_loss_weight: f32,
}

impl IoConfig {
    /// The number of classification bins of the class spaces: the instrument class space only
    /// (see [`Self::instrument_bins`]). It is not an io width.
    pub const fn bins_dim(&self) -> usize {
        self.instrument_bins
    }

    /// The width of the io of one lane tick: the sum of [`Self::io_lengths`].
    pub fn io_dim(&self) -> usize {
        self.io_lengths().into_iter().sum()
    }

    /// The width of the block of **one note-on finger**:
    /// `[rest/note gate (1) | pitch class | octave | drum key]`.
    ///
    /// All 16 lanes share the width. The lane sets which sub-segment is live. A melodic lane
    /// writes the pitch-class and octave one-hots and leaves the drum segment zero. The drum
    /// lane does the reverse. In both, the note-gate column has the same meaning. Thus the
    /// silence and the restrike do not depend on the lane.
    pub fn note_on_finger_width(&self) -> usize {
        1 + self.key_pc_bins + self.key_octave_bins + self.drum_key_bins
    }

    /// The offset of the **pitch-class** sub-segment in the block of a finger, right after the
    /// note-gate column.
    pub const fn key_pc_offset(&self) -> usize {
        1
    }

    /// The offset of the **octave** sub-segment in the block of a finger.
    pub const fn key_octave_offset(&self) -> usize {
        1 + self.key_pc_bins
    }

    /// The offset of the **drum key** sub-segment in the block of a finger.
    pub const fn drum_key_offset(&self) -> usize {
        1 + self.key_pc_bins + self.key_octave_bins
    }

    /// The total width of the note-on segment: `note_on_fingers * note_on_finger_width`. It
    /// concatenates the block of each finger, finger-major.
    pub fn note_on_width(&self) -> usize {
        self.note_on_fingers * self.note_on_finger_width()
    }

    /// The total width of the **restrike** segment: one sigmoid bit for each note-on finger
    /// (`note_on_fingers`). The restrike bit of finger `f` means that the key that finger `f`
    /// holds strikes again *now*, while the note-on stays high. The bit is in the present
    /// tense. It uses the binding of a finger to its key, so it does not name the key again.
    /// There is no note-off output head, because the falling edge of the note-on gives each
    /// note end.
    pub fn restrike_width(&self) -> usize {
        self.note_on_fingers
    }

    /// The width of the **stack-bit** segment: one sigmoid bit for each tick, `1` if and only
    /// if more ticks of this musical step follow. It is always `1`. See the stack expansion in
    /// [`crate::song::note_sequence`].
    ///
    /// On the grid, the bit is **global**. The lanes are serialized too, so "does this musical
    /// step continue?" has one answer, and the column of each lane carries it.
    pub const fn stack_width(&self) -> usize {
        1
    }

    /// The width of the **acting** segment: one sigmoid-shaped column for each lane, `1` if and
    /// only if this lane is the acting lane of this tick. It is always `1`.
    ///
    /// Across the 16 lanes, it is a **one-hot**, and the loss reads it as one. It is one 17-way
    /// categorical over `{lane 0 … lane 15, no lane acts}`, not 16 independent bits (see
    /// `auto_regressive::model::regression`). That is the point of the lane serialization. A
    /// sampled tick can move at most one lane. Thus a cross-lane leak must *displace* a real
    /// event, and it cannot come in addition to that event.
    pub const fn acting_width(&self) -> usize {
        1
    }

    /// The width of the **change** segment: the named slot of the acting lane,
    /// `[instrument | finger 0 … finger F-1]` (see
    /// [`ChangeSlot`](crate::song::note_sequence::ChangeSlot)).
    ///
    /// It is chained on [`Self::acting_width`] exactly as the member is chained on the group:
    /// `P(which lane) · P(which slot | that lane)`. On a lane that is not acting, it is all
    /// zero and the loss masks it, because there is no change slot to name.
    pub const fn change_bins(&self) -> usize {
        1 + self.note_on_fingers
    }

    /// The widths of the io segments, in order.
    ///
    /// - Note-on, see [`Self::note_on_width`] (`note gate × pc × octave × drum key` for each
    ///   finger).
    /// - Restrike, see [`Self::restrike_width`] (one sigmoid bit for each finger).
    /// - Instrument group, see [`Self::instrument_group_bins`] (one categorical).
    /// - Instrument member, see [`Self::instrument_member_bins`] (one categorical, chained
    ///   on the group).
    /// - Stack bit, see [`Self::stack_width`] (one sigmoid bit).
    /// - Acting, see [`Self::acting_width`] (one column, a one-hot across the lanes).
    /// - Change, see [`Self::change_bins`] (one categorical, chained on the acting lane).
    pub fn io_lengths(&self) -> Vec<usize> {
        vec![
            self.note_on_width(),        // note_on_fingers blocks
            self.restrike_width(),       // note_on_fingers sigmoid bits
            self.instrument_group_bins,  // classification
            self.instrument_member_bins, // classification | group
            self.stack_width(),          // single sigmoid bit
            self.acting_width(),         // single column, a one-hot ACROSS the lanes
            self.change_bins(),          // classification | acting
        ]
    }

    /// Splits an io tensor into its 7 segments, in the order of [`Self::io_lengths`].
    ///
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
    /// See [`Self::io_lengths`].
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
