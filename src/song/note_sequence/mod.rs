//! The **note sequence**: from a parsed MIDI file to the stacked ticks of each lane and their
//! io.
//!
//! [`notes_sequence`] reads a parsed `.mid` (a `midly` `Smf`) into quantized **musical steps**. For each
//! musical step and each of the 16 channels, it keeps one [`SingleTickNotes`]: a 129-wide
//! note-on multi-hot, a 129-wide note-off-after multi-hot and a one-hot instrument. The note-off
//! stays inside this module, where it gives the restrikes. [`NoteSequenceConfig`] sets the
//! quantization, the TPQN and the tempo.
//!
//! **Fingers.** In each lane, [`assign_moving_hand_fingers`] gives each sounding key to one of
//! `note_on_fingers` fingers (ADR-0012). [`assign_sticky_fingers`] is the causal layout that
//! `FingerLayout::Sticky` selects. Generation keeps the finger slots of its own decode.
//!
//! **The stack expansion** ([`expand_lane`]). The model does not read musical steps. A musical
//! step in which `c` change slots of a lane move becomes a stack of `c` ticks, one change in
//! each tick (ADR-0001). The settled tick holds the whole musical step, and only it renders.
//! Each tick names its change ([`SingleTickNotes::change`]). The io carries that name as the
//! `acting` column and the `change` one-hot.
//!
//! The stack bit ([`SingleTickNotes::stack_bit`]) is
//! 1 when more ticks of the musical step follow. It is per lane on the stream of one lane, and
//! global on the grid. [`expand_lane`] also writes the part of each lane in the lead-in.
//!
//! **The io writer** ([`SingleTickNotes::write_io`]) writes the layout of [`IoConfig`]. A
//! resting finger carries its last struck key as an input, and all zeros before its first
//! strike. The key losses ignore a resting finger. On lane 9, a key outside `DRUM_KEYS` has no
//! slot, so its finger rests: the hit drops, and it does not become another sound. The
//! instrument `none` writes group 0 and an all-zero member segment. [`LaneTickOverlay`] holds
//! the columns that the grid owns.

use crate::auto_regressive::generation::SmfState;
use crate::song::instruments::InstrumentIndex;
use crate::song::io::{FingerLayout, IoConfig};
use burn::config::Config;
use burn::prelude::*;
use midly::num::*;
use midly::{MetaMessage, MidiMessage, Smf, TrackEvent, TrackEventKind};
use rand_distr::num_traits::Zero;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, PartialEq)]
pub struct ChannelsNotes {
    pub channels: [NoteSequence; 16],

    /// Canonical per-song id (filename hash), stamped by `midi_reader_worker` so the
    /// AE's channel-by-channel training can key per-channel loss scores by
    /// `(song, channel)` (see `crate::auto_encoder::lane_score::LaneId`). Defaults to `0`
    /// at the content-only construction sites (reconstruction / sanity dumps) that never
    /// score channels; only the training reader sets the real hash.
    pub song_id: u64,
}

/// Which slot of a lane's io one tick changes — the atomic command of the stacked
/// representation (see [`SingleTickNotes::change`]).
///
/// Apply order inside a musical step is exactly this enum's order: the instrument first
/// (the notes depend on it), then the changed fingers ascending.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChangeSlot {
    /// The lane's instrument — **both** io axes, since `group` and `member` name one event.
    Instrument,
    /// One note-on finger: a strike, a relocation, a release or a re-articulation.
    Finger(usize),
}

impl ChangeSlot {
    /// This slot's column in the io's `change` one-hot: the instrument first, then the
    /// fingers ascending (see [`IoConfig::change_bins`]).
    pub const fn index(self) -> usize {
        match self {
            Self::Instrument => 0,
            Self::Finger(f) => 1 + f,
        }
    }

    /// The inverse of [`Self::index`]; `None` for a column outside the segment.
    pub const fn from_index(index: usize, fingers: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Instrument),
            i if i <= fingers => Some(Self::Finger(i - 1)),
            _ => None,
        }
    }
}

/// The io columns the **aligned grid** owns rather than the gathered tick: whether this lane
/// is the one acting at this global tick, whether the musical step continues past it, and
/// whether the restrike **pulse** of the lane tick has expired (see
/// [`SingleTickNotes::write_io_with`]).
///
/// Every other per-tick view is a pure gather off `AlignedGrid::locals`, and these cannot be:
/// a lane waiting its turn — or already settled while another lane still moves — shows a lane
/// tick that *did* name a change when it was current, and the stack bit is one global answer
/// rather than sixteen. So the grid recomputes them per `(tick, lane)` and hands them here,
/// upstream of the io writer, which is where the loss and the metrics read them from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneTickOverlay {
    /// Is this lane the one changing at this global tick?
    pub acting: bool,
    /// Do more ticks of this musical step follow?
    pub stack_bit: bool,
    /// Is this lane **waiting** its turn — showing a lane tick from an EARLIER musical step?
    ///
    /// Then its restrike bits are stale and must be dropped. A restrike is a one-tick pulse
    /// belonging to the tick that names it, and that is the rule the rim copy reads
    /// (`logit_view` repeats a restrike only while the lane tick's own stack bit says the musical
    /// step continues, and clears it at the boundary). Without this the rim copy is *wrong* on a
    /// real recurring pattern — a lane that re-articulates and then waits out the next musical
    /// step keeps asserting the pulse for as many ticks as the wait lasts — and generation's
    /// carried lane tick, which drops it, would disagree with the grid it is supposed to
    /// reproduce.
    ///
    /// A lane that already acted **in this musical step** is not waiting: its settled tick
    /// belongs to the current musical step and its pulse is still live, which is what makes a
    /// stack of changes inside one lane read as one articulation.
    pub waiting: bool,
}

impl LaneTickOverlay {
    /// The tick's own bookkeeping, for the ragged (un-aligned) uses: a tick acts iff it
    /// names a change, and nothing is waiting outside the aligned grid.
    /// [`SingleTickNotes::write_io`] is exactly this.
    pub fn of(tick: &SingleTickNotes) -> Self {
        Self {
            acting: tick.change.is_some(),
            stack_bit: tick.stack_bit,
            waiting: false,
        }
    }
}

/// The notes of one lane at one position: one musical step in the parse, and one tick after
/// the stack expansion ([`expand_lane`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SingleTickNotes {
    /// Either 0. or 1.
    ///
    /// Shape: [ [`IoConfig::note_on_bins`] ].
    pub note_on: Vec<f32>,

    /// Either 0. or 1.
    ///
    /// A `note_off_after` at time=T closes a previously open note-on from time=T-1 and before.
    /// If both `note_on` and `note_off_after` happens at the same time=T,
    /// then the `note_off_after` closes a previously opened `note_on` (from time=T-1 and earlier),
    /// and the current `note_on` opens a new note.
    ///
    /// Shape: [ [`IoConfig::note_on_bins`] ] (shares the note-on 129-key space).
    /// It is not an output head. The restrike bit ([`Self::to_tensor`]) is derived from it.
    pub note_off_after: Vec<f32>,

    /// Either 0. or 1.
    /// One-hot encoding for classification, sums to 1.
    ///
    /// This is similar to [`InstrumentIndex`], but in here the first index,
    /// when set, is reserved to represent a "no-instrument" class.
    ///
    /// Shape: [ [`IoConfig::instrument_bins`] ].
    pub instrument: Vec<f32>,

    /// Precomputed per-finger assignment for the note-on head: class indices (`0` =
    /// rest), length [`IoConfig::note_on_fingers`]. `Some` once the lane was passed
    /// through the layout selected by [`crate::song::io::FingerLayout`]
    /// ([`assign_sticky_fingers`] / [`assign_moving_hand_fingers`]), or — at generation
    /// — taken from the decode itself
    /// (`crate::auto_regressive::generation::reconcile_finger_slots`); then
    /// [`Self::to_tensor`] writes these slots (and derives the restrike bits off them)
    /// instead of the per-tick pitch sort. `None` (ad-hoc null/seed ticks built off the
    /// parse path) → fall back to the per-tick pitch sort (`sorted_finger_slots`).
    pub note_on_finger_slots: Option<Vec<usize>>,

    /// **Phase-B held keys** for the note-on head's *input* encoding: per finger, the
    /// finger's last-struck key class (`1..=128`, `0` = never struck yet / no held key),
    /// length [`IoConfig::note_on_fingers`]. Set by the stack-expansion pass
    /// ([`expand_lane`]); `Some` only on expanded (AE-lane) ticks. When `Some`,
    /// [`Self::to_tensor`] overlays the held key onto a **rest** finger's key channel
    /// (the note-gate column stays `rest`, key carries the held position) — the input-only held-key
    /// signal. `None` (parse/seed/AR ticks) → no overlay (bare rest sentinel, the
    /// pre-Phase-B behavior).
    pub note_on_finger_held: Option<Vec<usize>>,

    /// **Which slot this tick changes** — the atomic command the tick carries, written to
    /// the io as the `acting` column plus the `change` one-hot (see
    /// [`IoConfig::change_bins`]).
    ///
    /// The stacked representation's whole premise is that a tick applies **one** change;
    /// this names it outright instead of leaving the model to recover it by diffing the lane
    /// tick against the previous one. `None` = this tick changes nothing — a hold, a rest, or a
    /// lane waiting its turn / already settled inside a globally serialized musical step.
    /// The io then writes a `0` acting column and an **all-zero** `change` segment, exactly
    /// the way a `none` instrument group leaves its member segment empty (and the change
    /// loss is masked there for the same reason: there is nothing to name).
    ///
    /// Set by the stack-expansion pass ([`expand_lane`]) and by the generation re-encode;
    /// `None` on parse / seed ticks, which carry no stack grammar.
    pub change: Option<ChangeSlot>,

    /// **Stack bit** (look-ahead): `1` iff **more stack ticks follow** this one — i.e. this
    /// is NOT the settled/last tick of a serialized multi-change musical step (a "stack");
    /// `false` on the last tick of a musical step and on normal single ticks. An input
    /// feature *and* a sigmoid output head (see [`IoConfig::stack_width`]). Drives the positional clock
    /// ([`crate::song::clock::ClockCursor::positions_ticks`]): the clock advances at a tick
    /// iff the PREVIOUS tick's stack bit was `0`, so a stack is known at its first tick and
    /// there is no circularity.
    ///
    /// **Per-lane on an expanded lane, GLOBAL on the aligned grid.** [`expand_lane`] sets it
    /// per lane (that lane's own serialized run), which is what
    /// `segment_musical_steps` reads to cut
    /// a lane into musical steps. The grid then serializes the *lanes* too, so a musical
    /// step spans `Σᵢ cᵢ` ticks and the question "does this musical step continue?" is one
    /// global answer: the aligned io writer overlays it onto **every** lane's column (see
    /// [`LaneTickOverlay`]), and the model predicts one shared value. `false` on parse/seed ticks
    /// (no stacks there).
    pub stack_bit: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct NoteSequence {
    /// A sequence of [`SingleTickNotes`]: one for each musical step in the parse, and one for
    /// each tick after the stack expansion.
    ///
    /// A fully silent `Notes` is represented by `None`.
    pub notes: Vec<SingleTickNotes>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NoteEvent {
    pub channel: u4,
    pub key: u7,
    /// In musical steps. The default should be 1.
    pub duration: u28,
    /// The musical step of the note-on.
    pub abs_musical_step: u28,

    /// The instrument this is being played on.
    pub instrument: Option<InstrumentIndex>,
}

/// Configuration examples:
///
/// - All examples assume timing==960TPQN (MIDI ticks per quarter note).
/// - For tempo==120bpm -> 500msPQN:
///   - quantization==256 -> 133.33 ms/musical step, 450 musical steps/min.
///   - quantization==192 -> 100.00 ms/musical step, 600 musical steps/min (default).
///   - quantization==64 -> 33.33 ms/musical step, 1800 musical steps/min.
///   - quantization==32 -> 16.17 ms/musical step, 3711 musical steps/min.
///   - quantization==19 -> 9.90 ms/musical step, 6061 musical steps/min.
///   - quantization==2 -> 1.04 ms/musical step, 57692 musical steps/min.
///   - quantization==1 -> 0.52 ms/musical step, 115385 musical steps/min.
/// - For tempo==180bpm -> 333msPQN:
///   - quantization==256 -> 177.6 ms/musical step, 338 musical steps/min.
///   - quantization==288 -> 99.9 ms/musical step 601 musical steps/min.
///   - quantization==256 -> 88.8 ms/musical step 676 musical steps/min.
///   - quantization==64 -> 22.2 ms/musical step 2703 musical steps/min.
///   - quantization==32 -> 11.1 ms/musical step 5405 musical steps/min.
///   - quantization==29 -> 10.06 ms/musical step 5964 musical steps/min.
///   - quantization==3 -> 1.04 ms/musical step 57692 musical steps/min.
///   - quantization==1 -> 0.35 ms/musical step 171429 musical steps/min.
///
/// See also [`Self::musical_steps_per_minute`] and [`Self::duration_per_musical_step`].
#[derive(Config, Debug, PartialEq)]
pub struct NoteSequenceConfig {
    /// The length of one musical step, in MIDI ticks. `1` means no quantization.
    ///
    /// Converted to a `u28` value.
    #[config(default = 192)]
    pub quantization: usize,

    /// Measured in MIDI ticks per quarter note (TPQN).
    ///
    /// Converted to a `u15` value.
    #[config(default = 960)]
    pub metrical_timing: usize,

    /// Measured in Quarter Notes per minute.
    ///
    /// The tempo_bpm is 60_000_000 / tempo.
    #[config(default = 120.)]
    pub tempo_bpm: f64,
}

impl ChannelsNotes {
    pub fn to_smf(&self, config: &NoteSequenceConfig) -> Smf<'_> {
        let ibatch = 0;
        let mut state = SmfState::new(ibatch + 1, config);

        let notes_len = self.channels[0].notes.len();
        // A transparent instrument-(re)set block (a fully-null musical step across all 16
        // channels, then an instrument musical step) renders with no clock advance and no
        // note events (held notes survive); only the program changes are emitted, at the
        // instrument musical step. The all-channels-null musical step is the marker; the
        // musical step right after it is the instrument musical step. See
        // `insert_instrument_change_ticks`.
        let mut prev_all_null = false;
        for imusical_step in 0..notes_len {
            assert_eq!(ibatch, 0);
            let all_null = (0..16).all(|c| self.channels[c].notes[imusical_step].is_empty());
            if all_null {
                prev_all_null = true;
                continue; // transparent null musical step: no events, no clock.
            }
            let instrument_only = core::mem::take(&mut prev_all_null);
            // let () = state.inc_delta(ibatch, 1.);
            for ichannel in 0..16 {
                // TODO: consider optimizing the layout to [imusical_step][ichannel]
                let channel = &self.channels[ichannel];
                let musical_step_notes = &channel.notes[imusical_step];

                // loop over the note-off keys
                for (key, _note_off_after) in musical_step_notes
                    .note_off_after
                    .iter()
                    .enumerate()
                    .skip(1) // skip the "no-off" sentinel at index 0
                    .filter(|(_key, off)| **off == 1.)
                {
                    let key = key - 1; // real MIDI key
                    let set_key = (ibatch, u4::new(ichannel as u8), u7::new(key as u8));
                    if state.active_notes.contains(&set_key) {
                        // log::info!("musical step: {imusical_step}; key: {key}; note-off (1)");
                        state.active_notes.remove(&set_key);
                        let event = MidiMessage::NoteOff {
                            key: u7::new(key as u8),
                            vel: u7::new(64),
                        };
                        let event = TrackEventKind::Midi {
                            channel: u4::new(ichannel as u8),
                            message: event,
                        };
                        let event = TrackEvent {
                            delta: state.get_and_reset_delta(ibatch),
                            kind: event,
                        };
                        state.smfs[ibatch].tracks[0].push(event);
                    } else {
                        // log::info!("musical step: {imusical_step}; key: {key}; ignored note-off (1)");
                        // ignore this note-off as the key's note-on wasn't active
                    }
                } // note-off loop

                // instrument
                let mut instr = musical_step_notes.get_instrument();
                let instr_key = (ibatch, u4::new(ichannel as u8));
                match (instr.map(|instr| instr.is_drum()), ichannel == 9) {
                    (Some(true), true) => {} // ok (drum on ch 9)
                    (Some(false), true) => {
                        // not ok (non-drum on ch 9)
                        // assume to be a drum instrument
                        instr = Some(InstrumentIndex::from_drum_program(u7::new(
                            instr.unwrap().0 as u8,
                        )));
                        // log::warn!("non-drum on ch 9; instr: {instr:?}; ichannel: {ichannel}");
                        // placeholder: disable channel
                        // instr = None;
                    }
                    (Some(true), false) => {
                        // not ok (drum on non-ch 9)
                        // log::warn!("drum on non-ch 9");
                        // placeholder: disable channel
                        instr = None;
                    }
                    (Some(false), false) => {} // ok (non-drum on non-ch 9)
                    (None, _) => {}            // ok (no-instrument on any channel)
                };
                let previous = state.active_instruments.insert(instr_key, instr).flatten();
                if previous != instr {
                    // instrument has changed
                    if let Some(instr) = instr {
                        // log::info!("instrument set");
                        let event = MidiMessage::ProgramChange {
                            program: instr.non_drum_program().or(instr.drum_program()).unwrap(),
                        };
                        let event = TrackEventKind::Midi {
                            channel: u4::new(ichannel as u8),
                            message: event,
                        };
                        let event = TrackEvent {
                            delta: state.get_and_reset_delta(ibatch),
                            kind: event,
                        };
                        state.smfs[ibatch].tracks[0].push(event);
                    } else {
                        // log::info!("instrument unset");
                        // if no-instrument is selected, we don't need to emit a program change.
                    }
                } // instrument
                // TODO: if this is the first iteration, maybe have a constant set of activated
                // instruments is better.

                // TODO: should some heuristic be taken for unset instruments?
                // placeholder: only allow note-on events for channels that has some instrument
                //
                // note: disallow note-ons for the prediction of the first iteration.
                if instrument_only {
                    // transparent instrument musical step: emit no note events so held notes
                    // are not cut (only the program change above is emitted).
                } else if instr.is_some() {
                    // loop over the note-on keys
                    for (key, note_on) in musical_step_notes.note_on.iter().enumerate().skip(1) {
                        let key = key - 1; // real MIDI key (index 0 is the "no-note" sentinel)
                        let set_key = (ibatch, u4::new(ichannel as u8), u7::new(key as u8));
                        match (state.active_notes.contains(&set_key), *note_on) {
                            (false, 0.) => {} // keep non note-on
                            (false, 1.) => {
                                // new note-on
                                // log::error!("musical step: {imusical_step}; key: {key}; new note-on");
                                state.active_notes.insert(set_key);
                                let event = MidiMessage::NoteOn {
                                    key: u7::new(key as u8),
                                    vel: u7::new(64),
                                };
                                let event = TrackEventKind::Midi {
                                    channel: u4::new(ichannel as u8),
                                    message: event,
                                };
                                let event = TrackEvent {
                                    delta: state.get_and_reset_delta(ibatch),
                                    kind: event,
                                };
                                state.smfs[ibatch].tracks[0].push(event);
                            }
                            (true, 0.) => {
                                // log::info!("musical step: {imusical_step}; key: {key}; note-off (2)");
                                // new (implicit) note-off
                                // the note-on is no longer active, so it's the same as a note-off
                                state.active_notes.remove(&set_key);
                                let event = MidiMessage::NoteOff {
                                    key: u7::new(key as u8),
                                    vel: u7::new(64),
                                };
                                let event = TrackEventKind::Midi {
                                    channel: u4::new(ichannel as u8),
                                    message: event,
                                };
                                let event = TrackEvent {
                                    delta: state.get_and_reset_delta(ibatch),
                                    kind: event,
                                };
                                state.smfs[ibatch].tracks[0].push(event);
                            }
                            (true, 1.) => {
                                // log::info!("musical step: {imusical_step}; key: {key}; keep note-on");
                                // keep note-on
                                // note: no need to emit any new MIDI event
                            }
                            other => panic!("invalid note_on: {other:?}"),
                        }
                    }
                }
                // note-on loop
                else if ichannel == 0 {
                    log::warn!("no instrument set!");
                }
            }
            if !instrument_only {
                // transparent instrument musical step adds no duration.
                let () = state.inc_delta(ibatch, config.quantization as f64);
            }
        }

        // end of track
        {
            let event = MetaMessage::EndOfTrack;
            let event = TrackEventKind::Meta(event);
            let event = TrackEvent {
                delta: state.get_and_reset_delta(ibatch),
                kind: event,
            };
            state.smfs[ibatch].tracks[0].push(event);
        }

        state.smfs.pop().unwrap()
    }
}

/// Per-tick **pitch-sorted** finger assignment of a 129-class multi-hot (index 0 =
/// "no note" rest sentinel, indices `1..=128` = MIDI key `k-1`): returns `fingers`
/// class indices (`0` = rest).
///
/// Active key-classes are sorted ascending and assigned to successive fingers;
/// fingers beyond the number of active keys get the rest class (index 0). If there
/// are more active keys than fingers, the highest-pitched overflow is dropped. The
/// non-sticky fallback used by ad-hoc null/seed ticks (the parse path uses
/// [`assign_sticky_fingers`] instead).
fn sorted_finger_slots(multi_hot: &[f32], fingers: usize) -> Vec<usize> {
    // active key-classes (skip the rest sentinel at 0), sorted ascending by index.
    let mut active: Vec<usize> = multi_hot
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_i, v)| **v != 0.)
        .map(|(i, _v)| i)
        .collect();
    active.sort_unstable();
    // unused fingers fall back to the rest class (index 0).
    (0..fingers)
        .map(|f| active.get(f).copied().unwrap_or(0))
        .collect()
}

/// Write one note-on finger's key coordinates into its io block.
///
/// `class` is the note class (`0` = rest, `1..=128` = MIDI key `class - 1`); `block` is
/// that finger's `[rest/note gate | pitch class | octave | drum key]` slice. Returns whether a
/// sounding key was written — the caller sets the rest sentinel and may overlay a Phase-B
/// held key when it did not.
///
/// The two lane kinds use disjoint sub-segments of the same block:
/// - **melodic** — `pitch class = key % key_pc_bins`, `octave = key / key_pc_bins`, the
///   chained split. The pitch-class axis size *is* the modulus, so a toy config stays
///   self-consistent.
/// - **drum** — one flat [`DRUM_KEYS`](crate::song::instruments::DRUM_KEYS) slot. A key the
///   corpus never plays has no slot, and the finger degrades to **rest**: dropping the hit
///   is honest, whereas aliasing it onto a neighbouring vocabulary entry would emit a
///   different percussion sound.
fn write_finger_key(block: &mut [f32], class: usize, config: &IoConfig, drum_lane: bool) -> bool {
    debug_assert_eq!(block.len(), config.note_on_finger_width());
    if class == 0 {
        return false;
    }
    let key = class - 1;
    if drum_lane {
        match crate::song::instruments::drum_key_index(key as u8) {
            Some(slot) => {
                debug_assert!(slot < config.drum_key_bins);
                block[config.drum_key_offset() + slot] = 1.;
                true
            }
            None => false,
        }
    } else {
        let (pc, octave) = (key % config.key_pc_bins, key / config.key_pc_bins);
        debug_assert!(octave < config.key_octave_bins);
        block[config.key_pc_offset() + pc] = 1.;
        block[config.key_octave_offset() + octave] = 1.;
        true
    }
}

/// Active key-classes of a 129-wide multi-hot (`1..=128`), ascending; skips the
/// rest sentinel at index 0. A `BTreeSet` so iteration is sorted ascending.
fn active_keys(multi_hot: &[f32]) -> std::collections::BTreeSet<usize> {
    multi_hot
        .iter()
        .enumerate()
        .skip(1) // skip the rest sentinel at index 0
        .filter(|(_i, v)| **v != 0.)
        .map(|(i, _v)| i)
        .collect()
}

/// One position of **sticky** finger assignment: a musical step in the parse, a tick at
/// generation. `active` is the set of active key-classes (`1..=128`, iterated ascending);
/// `prev` is the previous position's per-finger class assignment (`0` = rest). A key that
/// was on the previous position
/// keeps its finger; remaining active keys fill the free fingers in ascending
/// order; overflow (more keys than fingers) drops the highest-pitched unassigned
/// keys (matching [`sorted_finger_slots`]). Returns the new per-finger assignment.
fn next_sticky_fingers(
    active: &std::collections::BTreeSet<usize>,
    prev: &[usize],
    fingers: usize,
) -> Vec<usize> {
    let mut slots = vec![0usize; fingers];
    let mut taken: HashSet<usize> = HashSet::new();
    // 1. held keys keep their finger slot.
    for f in 0..fingers {
        let k = prev[f];
        if k != 0 && active.contains(&k) && taken.insert(k) {
            slots[f] = k;
        }
    }
    // 2. new keys (ascending) fill the free fingers (ascending); overflow dropped.
    let free: Vec<usize> = (0..fingers).filter(|f| slots[*f] == 0).collect();
    let mut free = free.into_iter();
    for &k in active.iter() {
        if taken.contains(&k) {
            continue;
        }
        match free.next() {
            Some(f) => {
                slots[f] = k;
                taken.insert(k);
            }
            None => break,
        }
    }
    slots
}

/// Assigns **sticky** note-on finger slots across the musical steps of a channel, in place
/// (see [`SingleTickNotes::assign_sticky_fingers_streaming`]). Must run after the
/// channel's notes are fully populated; the resulting per-musical-step slots then drive
/// [`SingleTickNotes::to_tensor`] instead of the per-tick pitch sort. Run per channel
/// over the whole contiguous channel, so a note held across a patch boundary keeps its
/// finger. A key re-struck every musical step (max-frequency spam) stays continuous in the
/// note-on head and keeps its finger. The re-strike shows up as the restrike bit.
pub fn assign_sticky_fingers(notes: &mut [SingleTickNotes], config: &IoConfig) {
    let mut prev_on = vec![0usize; config.note_on_fingers];
    for musical_step in notes.iter_mut() {
        musical_step.assign_sticky_fingers_streaming(&mut prev_on, config);
    }
}

/// One note interval on a single key: the key holds a finger for `[start, end)` (end
/// exclusive). Restrikes don't split it (the finger holds the key; the restrike bit
/// fires inside the run). A momentary overflow-drop can split a key's sounding run into
/// several intervals.
#[derive(Clone, Copy, Debug)]
struct NoteInterval {
    key: usize,   // class index 1..=128 (0 = rest sentinel is never an interval)
    start: usize, // first musical step, inclusive
    end: usize,   // one past the last musical step, exclusive
}

/// **Phase 1** of the moving-hand layout: per musical step, the ascending set of note-on
/// key-classes to keep (≤ `fingers`). When a musical step has more simultaneous keys than
/// fingers, drop the excess — keep incoming onsets, drop the active key with the **least remaining
/// duration** (it frees a finger soonest and loses the least sounding time), highest pitch
/// as the tiebreak. Overflow is rare (`note_on_fingers` is sized to cover ~p99.9 of musical
/// steps), so the remaining-duration scan is done lazily only at overflow musical steps.
fn moving_hand_kept_keys(notes: &[SingleTickNotes], fingers: usize) -> Vec<Vec<usize>> {
    let active: Vec<std::collections::BTreeSet<usize>> =
        notes.iter().map(|t| active_keys(&t.note_on)).collect();
    // remaining duration of key `k` from musical step `t`: the run of consecutive active
    // musical steps.
    let remaining = |t: usize, k: usize| -> usize {
        let mut n = 0;
        let mut u = t;
        while u < active.len() && active[u].contains(&k) {
            n += 1;
            u += 1;
        }
        n
    };
    let mut kept = Vec::with_capacity(notes.len());
    for t in 0..notes.len() {
        if active[t].len() <= fingers {
            kept.push(active[t].iter().copied().collect());
            continue;
        }
        // a key is an onset at `t` iff it was not physically sounding at `t-1` (raw active,
        // ignoring any earlier drop). Onsets are protected from being dropped.
        let prev = if t > 0 { Some(&active[t - 1]) } else { None };
        let onset = |k: usize| prev.is_none_or(|p| !p.contains(&k));
        let mut cand: Vec<usize> = active[t].iter().copied().collect();
        // ascending by keep-priority so the worst-to-keep come first: sustains before
        // onsets (false < true), then least remaining duration, then highest pitch.
        cand.sort_by(|&a, &b| {
            (onset(a), remaining(t, a), std::cmp::Reverse(a)).cmp(&(
                onset(b),
                remaining(t, b),
                std::cmp::Reverse(b),
            ))
        });
        let drop_n = cand.len() - fingers;
        let mut keep = cand[drop_n..].to_vec();
        keep.sort_unstable();
        kept.push(keep);
    }
    kept
}

/// Extracts note intervals from the per-musical-step kept-key sets (maximal runs of a kept
/// key).
fn moving_hand_intervals(kept: &[Vec<usize>]) -> Vec<NoteInterval> {
    let mut intervals = Vec::new();
    let mut open: HashMap<usize, usize> = HashMap::new(); // key -> start musical step
    for (t, now_vec) in kept.iter().enumerate() {
        let now: HashSet<usize> = now_vec.iter().copied().collect();
        let mut to_close: Vec<usize> = open.keys().copied().filter(|k| !now.contains(k)).collect();
        to_close.sort_unstable();
        for k in to_close {
            let start = open.remove(&k).unwrap();
            intervals.push(NoteInterval {
                key: k,
                start,
                end: t,
            });
        }
        for &k in now_vec {
            open.entry(k).or_insert(t);
        }
    }
    let end = kept.len();
    let mut rest: Vec<(usize, usize)> = open.into_iter().collect();
    rest.sort_unstable();
    for (key, start) in rest {
        intervals.push(NoteInterval { key, start, end });
    }
    intervals
}

/// **Phase 2** greedy min-movement assignment: walk the intervals in onset order over a
/// fixed pool of `fingers` "fingers" (each carries its last-played pitch across rests for
/// free). Each interval takes the free finger of least cost — `0` for a fresh (never-used)
/// finger or an exact return to the same key, else `|Δpitch|`. Fresh/return ties are
/// preferred over a non-zero nudge, so an alternation across distinct keys parks one finger
/// per key (zero movement) instead of oscillating a single finger. Returns the finger index
/// per interval (`usize::MAX` if none free — defensive; Phase 1 guarantees ≤ `fingers`
/// simultaneous). A greedy approximation of the exact min-cost path cover — good enough to
/// test the band-narrowing hypothesis; upgrade to min-cost flow if it pays off.
fn moving_hand_assign(intervals: &mut [NoteInterval], fingers: usize) -> Vec<usize> {
    intervals.sort_by_key(|iv| (iv.start, iv.key));
    let mut busy_until = vec![0usize; fingers]; // first free musical step (valid once `used`)
    let mut used = vec![false; fingers];
    let mut last_pitch = vec![0usize; fingers];
    let mut assign = vec![usize::MAX; intervals.len()];
    for (i, iv) in intervals.iter().enumerate() {
        // (cost, return_penalty, fresh_penalty, index); prefer exact-return, then fresh.
        let mut best: Option<(i64, u8, u8, usize)> = None;
        for f in 0..fingers {
            let free = !used[f] || busy_until[f] <= iv.start;
            if !free {
                continue;
            }
            let cand = if !used[f] {
                (0i64, 1u8, 0u8, f) // fresh: zero cost, not an exact return
            } else {
                let cost = (iv.key as i64 - last_pitch[f] as i64).abs();
                let ret = if last_pitch[f] == iv.key { 0 } else { 1 };
                (cost, ret, 1u8, f)
            };
            if best.is_none_or(|b| cand < b) {
                best = Some(cand);
            }
        }
        if let Some((_, _, _, f)) = best {
            assign[i] = f;
            busy_until[f] = iv.end;
            used[f] = true;
            last_pitch[f] = iv.key;
        }
    }
    assign
}

/// Assigns the **moving-hand** note-on finger slots across the musical steps of a channel,
/// in place (the movement-minimising, full-lookahead counterpart of
/// [`assign_sticky_fingers`]; selected per [`crate::song::io::FingerLayout`]). The stages:
/// Phase-1 overflow drop (`moving_hand_kept_keys`) → interval extraction (`moving_hand_intervals`) → greedy
/// min-movement assignment over an 8-finger pool (`moving_hand_assign`) → a one-shot
/// **register relabel** (finger index ordered by the median played pitch) so each finger's
/// key distribution is a narrow band and the labeling is forced toward sorted order at
/// saturation musical steps. Offline / non-causal (needs the whole channel), which is fine:
/// this only computes training-target encodings — generation never re-runs a layout, it KEEPS the
/// finger identity its own decode produced
/// (`crate::auto_regressive::generation::reconcile_finger_slots`), which is causal by
/// construction and reproduces whichever layout the model actually learned.
pub fn assign_moving_hand_fingers(notes: &mut [SingleTickNotes], config: &IoConfig) {
    let fingers = config.note_on_fingers;
    if notes.is_empty() {
        return;
    }
    let kept = moving_hand_kept_keys(notes, fingers);
    let mut intervals = moving_hand_intervals(&kept);
    let assign = moving_hand_assign(&mut intervals, fingers);

    // raw (pre-relabel) per-musical-step slots + per-finger played pitches for the register
    // sort.
    let mut slots: Vec<Vec<usize>> = vec![vec![0usize; fingers]; notes.len()];
    let mut pitches: Vec<Vec<usize>> = vec![Vec::new(); fingers];
    for (i, iv) in intervals.iter().enumerate() {
        let f = assign[i];
        if f == usize::MAX {
            continue; // dropped (defensive only)
        }
        pitches[f].push(iv.key);
        for slot in slots[iv.start..iv.end].iter_mut() {
            slot[f] = iv.key;
        }
    }

    // register relabel: order fingers by median played pitch (never-played → last, all-rest
    // so their index is immaterial). `order[new] = old`.
    let med: Vec<f64> = pitches
        .iter_mut()
        .map(|v| {
            if v.is_empty() {
                f64::INFINITY
            } else {
                v.sort_unstable();
                v[v.len() / 2] as f64
            }
        })
        .collect();
    let mut order: Vec<usize> = (0..fingers).collect();
    order.sort_by(|&a, &b| med[a].partial_cmp(&med[b]).unwrap().then(a.cmp(&b)));
    let mut new_of_old = vec![0usize; fingers];
    for (new, &old) in order.iter().enumerate() {
        new_of_old[old] = new;
    }

    for (musical_step, raw) in notes.iter_mut().zip(slots.iter()) {
        let mut relabeled = vec![0usize; fingers];
        for (f, &k) in raw.iter().enumerate() {
            relabeled[new_of_old[f]] = k;
        }
        musical_step.note_on_finger_slots = Some(relabeled);
    }
}

/// **Stack-expansion pass** — the always-on event serialization (V2 representation).
///
/// Given the **musical steps** of one lane (finger slots already assigned by
/// [`assign_moving_hand_fingers`]), rewrites them into the **expanded** tick stream the
/// AE consumes. For each musical step, let `c` count its changes. A change is a finger that
/// changes state against the previous settled musical step (strike / relocation / release /
/// restrike), or the instrument when it changes:
/// - `c ≤ 1`: a single **normal tick** (the change, if any, applied in place).
/// - `c ≥ 2`: a **stack of `c` ticks**, applying one change per tick in apply order (the
///   instrument change first — notes depend on it — then changed fingers in ascending
///   finger-index order); at stack tick `j` the first `j` changes are applied and the
///   rest stay at their state of the previous musical step. The last tick (`j = c`) is the
///   full musical step.
///
/// Every emitted tick **names** the change it applies in [`SingleTickNotes::change`] — the
/// `Instrument` slot or one `Finger` — so the model reads the command rather than having to
/// recover it by diffing consecutive lane ticks. A `c = 0` musical step emits its one hold
/// tick with `None`, and so does the lead-in's pre-turn lane tick. That count `c` — the
/// number of ticks a lane actually *names* a change on — is also what the aligned grid sums
/// over the 16 lanes to size a global musical step, so a lane holding still costs the grid
/// nothing.
///
/// The per-tick [`SingleTickNotes::stack_bit`] is `true` on the frozen continuation ticks
/// (`j ≥ 2`) and `false` on first-of-stack / normal ticks, so the clock advances once per
/// musical step then holds across the stack (see
/// [`crate::song::clock::ClockCursor::positions_ticks`]). Each tick also carries
/// its Phase-B held keys ([`SingleTickNotes::note_on_finger_held`], the per-finger
/// last-struck key carried across rests/sustains).
///
/// Per-lane / **ragged**: the output is generally longer than the input and is NOT
/// cross-lane aligned — the AR synthesizes the global grid (and its cross-lane freeze
/// ticks) later; the AE never sees those. A synthetic all-rest / no-instrument state
/// seeds `prev`, so the song-start instrument establishment is itself the first change
/// (a leading instrument-set / no-note tick = the generation seed).
///
/// # Opening lead-in
///
/// `lead_in` prepends this lane's slice of the **opening lead-in** (see
/// [`IoConfig::opening_lead_in`]) as one extra synthetic musical step ahead of the song: a
/// **pre-turn lane tick**, then this lane's instrument-only tick (the instrument of the first
/// musical step, notes cleared) as the single named change and settled tick of the lead-in.
/// Two ticks per lane, whatever the lane index — the *grid* is what spreads them out: it
/// serializes the lanes, so the 16 establishments take one global tick each and lane `c`
/// establishes at **global tick `c`**, the whole musical step `LANES` ticks wide, exactly
/// as before.
///
/// The lead-in is no longer a special construction, just the general rule applied to
/// musical step 0: a lane waiting its turn shows *the tick before its first change*, and at
/// musical step 0 there is no earlier musical step to supply one. That is what the pre-turn
/// lane tick is for, and it is the only thing it is for.
///
/// There is deliberately **no leading all-null global tick**: the model's own start latents
/// open the sequence (see
/// [`IoArConfig::start_latents`](crate::auto_regressive::model::IoArConfig::start_latents))
/// and their prediction is global tick `0`, so every grid tick is a supervised target and
/// nothing has to be handed to a seedless rollout.
///
/// `prev` then starts already carrying that instrument. So the first musical step of the song
/// does not re-emit the establishment as a change: the lead-in **consumes** it rather than
/// duplicating it. A lane whose first instrument is `none` (never sounds) still takes its
/// turn, emitting a change tick whose content is identical to the pre-turn lane tick —
/// deliberately, since "this lane is unused" is itself part of the opening arrangement the
/// model chooses.
pub fn expand_lane(
    lane: &[SingleTickNotes],
    config: &IoConfig,
    lead_in: bool,
) -> Vec<SingleTickNotes> {
    let fingers = config.note_on_fingers;
    let bins = config.note_on_bins;
    // previous SETTLED musical step (a musical step is its own settled tick). Before the song
    // it is a synthetic all-rest / no-instrument one, so the first instrument set is a change.
    let mut prev = SingleTickNotes::new(config);
    let mut prev_slots = vec![0usize; fingers];
    let mut lead_in_ticks: Vec<SingleTickNotes> = Vec::new();
    // The lead-in musical step, built before the main loop so `prev` can absorb its
    // instrument. Skipped on an empty lane (nothing to establish, and the grid has no musical
    // steps to align).
    if lead_in && !lane.is_empty() {
        let mut null = SingleTickNotes::new(config);
        null.note_on_finger_slots = Some(vec![0usize; fingers]);
        null.note_on_finger_held = Some(vec![0usize; fingers]);
        // The **pre-turn lane tick**: this lane before it has done anything. Every lane emits
        // exactly one of these, and the grid shows it for as long as the lane is waiting
        // its turn in the opening musical step — the general alignment rule is "a waiting
        // lane holds the tick before its first change", and at musical step 0 there is no
        // earlier musical step to supply one. Its stack bit is per-lane bookkeeping only; the
        // grid overlays the global one.
        null.stack_bit = true;
        lead_in_ticks.push(null.clone());
        // the settled tick: the instrument established, no notes yet. It is a change even
        // when the instrument is `none` — "this lane is unused" is itself part of the
        // opening arrangement, so every lane takes its turn and the musical step is `LANES`
        // wide.
        let mut instrument_tick = null.clone();
        instrument_tick.stack_bit = false;
        instrument_tick.change = Some(ChangeSlot::Instrument);
        instrument_tick.set_instrument(lane[0].get_instrument());
        lead_in_ticks.push(instrument_tick.clone());
        // the song's first musical step now sees the instrument as already set.
        prev = instrument_tick;
    }
    // Phase-B held key per finger (last-struck key class, 0 = never struck), carried
    // across the whole expanded lane.
    let mut held = vec![0usize; fingers];
    let mut out: Vec<SingleTickNotes> = Vec::with_capacity(lead_in_ticks.len() + lane.len());
    out.extend(lead_in_ticks);

    for cur in lane.iter() {
        let cur_slots: Vec<usize> = match &cur.note_on_finger_slots {
            Some(s) => {
                assert_eq!(s.len(), fingers);
                s.clone()
            }
            None => sorted_finger_slots(&cur.note_on, fingers),
        };
        // per-finger restrike at this musical step: finger holds key `k` and `k` is
        // re-articulated (a note_off_after coincident with the held note_on).
        let restrike_f: Vec<bool> = (0..fingers)
            .map(|f| {
                let k = cur_slots[f];
                k != 0 && cur.note_off_after.get(k).copied().unwrap_or(0.) != 0.
            })
            .collect();
        let changed_f: Vec<bool> = (0..fingers)
            .map(|f| prev_slots[f] != cur_slots[f] || restrike_f[f])
            .collect();
        let instr_changed = cur.get_instrument() != prev.get_instrument();
        // changed fingers in ascending index order (the apply order after the instrument).
        let ordered_fingers: Vec<usize> = (0..fingers).filter(|&f| changed_f[f]).collect();
        let instr_offset = if instr_changed { 1 } else { 0 };
        let c = ordered_fingers.len() + instr_offset;

        // emit ticks: `c <= 1` → one tick (all changes applied); `c >= 2` → ticks j=1..=c.
        let js: Vec<usize> = if c <= 1 { vec![c] } else { (1..=c).collect() };
        for &j in &js {
            // Stack bit = "MORE stack ticks follow this one" (this is NOT the settled/last
            // tick): `1` for j < c, `0` on the last tick (j == c) and normal single ticks.
            // A look-ahead of "is the next tick a continuation", so generation learns of a
            // stack at its FIRST tick (clock advances there, then holds to the stack end)
            // and a lane's `0` marks it settled → freezable.
            let stack_bit = j < c;
            let applied_instr = instr_changed && j >= 1;
            let applied_finger_count = j.saturating_sub(instr_offset);
            let applied_set: std::collections::HashSet<usize> = ordered_fingers
                [0..applied_finger_count]
                .iter()
                .copied()
                .collect();

            // applied slots: changed-and-applied (or unchanged) fingers take their cur key,
            // the rest revert to their key of the previous musical step.
            let mut slots = vec![0usize; fingers];
            for f in 0..fingers {
                slots[f] = if !changed_f[f] || applied_set.contains(&f) {
                    cur_slots[f]
                } else {
                    prev_slots[f]
                };
            }
            // Phase-B held key update: a finger holding a real key sets its last-struck key.
            for f in 0..fingers {
                if slots[f] != 0 {
                    held[f] = slots[f];
                }
            }

            // rebuild the tick from the applied slots + restrike (rebuild is order-
            // independent across fingers; a settled tick holds distinct keys per finger under
            // MovingHand, but an intermediate stack tick may transiently place two fingers on
            // one key during a register re-rank — see the note_on rebuild below, which folds
            // duplicates into a single note-on, and the collision test in tests.rs).
            let mut t = cur.clone();
            t.instrument = if applied_instr || !instr_changed {
                cur.instrument.clone()
            } else {
                prev.instrument.clone()
            };
            for v in t.note_on.iter_mut() {
                *v = 0.;
            }
            for v in t.note_off_after.iter_mut() {
                *v = 0.;
            }
            let mut any_on = false;
            let mut any_off = false;
            for f in 0..fingers {
                let k = slots[f];
                if k != 0 {
                    debug_assert!(k < bins);
                    t.note_on[k] = 1.;
                    any_on = true;
                    // restrike shows only where finger `f` is at its CUR state (applied or
                    // unchanged) and re-articulates its (held) key this musical step.
                    let at_cur = !changed_f[f] || applied_set.contains(&f);
                    if at_cur && restrike_f[f] && cur_slots[f] == k {
                        t.note_off_after[k] = 1.;
                        any_off = true;
                    }
                }
            }
            t.note_on[0] = if any_on { 0. } else { 1. };
            t.note_off_after[0] = if any_off { 0. } else { 1. };
            t.note_on_finger_slots = Some(slots);
            t.note_on_finger_held = Some(held.clone());
            t.stack_bit = stack_bit;
            // Name the one change this tick applies (`j = 0` is the degenerate `c == 0`
            // tick: a hold, which changes nothing). The apply order is the instrument
            // first, then `ordered_fingers` ascending, so tick `j` carries change `j`.
            t.change = (j >= 1).then(|| {
                if applied_instr && j == 1 {
                    ChangeSlot::Instrument
                } else {
                    ChangeSlot::Finger(ordered_fingers[j - 1 - instr_offset])
                }
            });
            out.push(t);
        }

        prev = cur.clone();
        prev_slots = cur_slots;
    }
    out
}

impl SingleTickNotes {
    /// Creates a new empty note information.
    ///
    /// - No notes are on nor off.
    /// - Instrument is set to none.
    pub fn new(config: &IoConfig) -> Self {
        let mut _self = Self {
            note_on: vec![0.; config.note_on_bins],
            // note-off shares the note-on 129-key space (rest sentinel + key0..127).
            note_off_after: vec![0.; config.note_on_bins],
            instrument: vec![0.; config.instrument_bins],
            note_on_finger_slots: None,
            note_on_finger_held: None,
            change: None,
            stack_bit: false,
        };
        _self.note_on[0] = 1.;
        _self.note_off_after[0] = 1.;
        _self.set_instrument(None);
        _self
    }

    /// Sets an "on" note key.
    ///
    /// See [`Self::note_on`] for more info.
    pub fn set_on(&mut self, key: u7) {
        let key = key.as_int() as usize;
        self.note_on[0] = 0.;
        self.note_on[key + 1] = 1.0;
    }

    /// Unsets an "on" note key.
    ///
    /// See [`Self::note_on`] for more info.
    pub fn unset_on(&mut self, key: u7) {
        let key = key.as_int() as usize;
        self.note_on[key + 1] = 0.;
        if self.note_on.iter().sum::<f32>() == 0. {
            self.note_on[0] = 1.;
        }
    }

    /// Sets an "off" note key.
    ///
    /// See [`Self::note_off_after`] for more info.
    pub fn set_off(&mut self, key: u7) {
        let key = key.as_int() as usize;
        self.note_off_after[0] = 0.;
        self.note_off_after[key + 1] = 1.0;
    }

    /// Unsets an "off" note key.
    ///
    /// See [`Self::note_off_after`] for more info.
    pub fn unset_off(&mut self, key: u7) {
        let key = key.as_int() as usize;
        self.note_off_after[key + 1] = 0.;
        if self.note_off_after.iter().sum::<f32>() == 0. {
            self.note_off_after[0] = 1.;
        }
    }

    /// Sets or replaces the selected instrument.
    ///
    /// Use `None` to "unset" the instrument, i.e. set to the "no-instrument" value.
    ///
    /// See [`Self::instrument`] for more info.
    pub fn set_instrument(&mut self, instrument: Option<InstrumentIndex>) {
        self.instrument = self.instrument.iter_mut().map(|_v| 0.).collect();
        if let Some(instrument) = instrument {
            assert!(
                self.instrument.len() > instrument.0 + 1,
                "{} not grater than {}",
                self.instrument.len(),
                instrument.0 + 1
            );
            self.instrument[instrument.0 + 1] = 1.;
        } else {
            assert!(!self.instrument.is_empty());
            self.instrument[0] = 1.;
        }
    }

    pub fn get_instrument(&self) -> Option<InstrumentIndex> {
        let idx = self
            .instrument
            .iter()
            .enumerate()
            .find(|(_i, v)| **v == 1.)
            .unwrap()
            .0;
        if idx == 0 {
            None
        } else {
            Some(InstrumentIndex(idx - 1))
        }
    }

    /// Fill [`Self::note_on`] and [`Self::note_off_after`] with zeros.
    pub fn clear_notes(mut self) -> Self {
        self.note_on.fill(0.);
        self.note_off_after.fill(0.);
        self.note_on[0] = 1.;
        self.note_off_after[0] = 1.;
        // any precomputed sticky slots refer to the now-cleared notes; drop them so
        // `to_tensor` re-encodes this (all-rest) tick from scratch.
        self.note_on_finger_slots = None;
        self.note_on_finger_held = None;
        self.stack_bit = false;
        self
    }

    /// Whether no key is set (neither "on" nor "off") and the "no-instrument" is set.
    pub fn is_empty(&self) -> bool {
        let note_on_empty = self.note_on.iter().skip(1).all(|key| (*key).is_zero());
        let note_off_empty = self
            .note_off_after
            .iter()
            .skip(1)
            .all(|key| (*key).is_zero());
        let instrument_empty = self
            .instrument
            .iter()
            .skip(1)
            .all(|instrument| (*instrument).is_zero());
        if note_on_empty {
            assert_eq!(self.note_on[0], 1.);
        }
        if note_off_empty {
            assert_eq!(self.note_off_after[0], 1.);
        }
        if instrument_empty {
            assert_eq!(self.instrument[0], 1.);
        }
        note_on_empty && note_off_empty && instrument_empty
    }

    /// Whether this tick carries any note — a note-on or a note-off-after key
    /// (ignoring the instrument, which is held on every tick). The negation is
    /// "note-silent": a tick that contributes only `rest` to the note output heads. Used
    /// to find channels whose readable window is pure silence and skip them in the main
    /// phase (the silence phases already train sustained rest).
    pub fn has_any_note(&self) -> bool {
        let note_on = self.note_on.iter().skip(1).any(|key| !(*key).is_zero());
        let note_off = self
            .note_off_after
            .iter()
            .skip(1)
            .any(|key| !(*key).is_zero());
        note_on || note_off
    }

    /// Whether two ticks carry the same musical content (note-on, note-off-after,
    /// instrument), ignoring the precomputed finger-slot bookkeeping. A held note /
    /// sustained rest keeps identical content across ticks, so this is the signal for
    /// a "hold"; its negation marks a **changed** tick (onset / release /
    /// instrument change), where the next-code prediction actually carries new
    /// information.
    pub fn same_content(&self, other: &Self) -> bool {
        self.note_on == other.note_on
            && self.note_off_after == other.note_off_after
            && self.instrument == other.instrument
    }

    /// Asserts the instance matches the config.
    pub fn check_config(&self, config: &IoConfig) {
        assert_eq!(self.note_on.len(), config.note_on_bins);
        assert_eq!(self.note_off_after.len(), config.note_on_bins);
        assert_eq!(self.instrument.len(), config.instrument_bins);
    }

    /// Returns a [ [`IoConfig::io_dim`] ] representation of this single tick note.
    ///
    /// The note-on multi-hot is re-encoded into per-finger one-hot blocks (see
    /// [`IoConfig::note_on_fingers`]); the **restrike** segment is one sigmoid bit
    /// per note-on finger, set iff that finger's key has a note-off-after this tick (a
    /// re-strike: an off coincident with the on); the instrument stays a single
    /// one-hot. Genuine note-ends carry no IO bit — they are recovered at render from
    /// the note-on falling edge.
    pub fn to_tensor(&self, device: &Device, config: &IoConfig, drum_lane: bool) -> Tensor<1> {
        let mut tensor = vec![0.; config.io_dim()];
        self.write_io(&mut tensor, config, drum_lane);
        Tensor::from_floats(tensor.as_slice(), device)
    }

    /// [`Self::to_tensor`]'s body, writing the io of one lane tick straight into a **host**
    /// buffer of exactly [`IoConfig::io_dim`] floats (assumed all-zero on entry).
    ///
    /// The AR builds a whole training window — `ticks × 16 lanes × io_dim` — as one host
    /// buffer and uploads it once, instead of allocating a device tensor per lane-tick
    /// (`192 × 16` tiny transfers per window). Same layout, same values; `to_tensor` is
    /// this plus the upload.
    /// `drum_lane` selects which key coordinates a finger's block carries: `false` writes
    /// the melodic `pitch class × octave` pair, `true` writes one flat
    /// [`DRUM_KEYS`](crate::song::instruments::DRUM_KEYS) slot. It is the lane's identity
    /// (channel 9), which is also the only thing the parse path uses to decide drum-ness.
    pub fn write_io(&self, tensor: &mut [f32], config: &IoConfig, drum_lane: bool) {
        self.write_io_with(tensor, config, drum_lane, LaneTickOverlay::of(self));
    }

    /// [`Self::write_io`] with the two **grid-level** columns supplied from outside (see
    /// [`LaneTickOverlay`]). The aligned grid gathers a lane tick from the lane's own expanded
    /// stream, but "is this lane the one acting right now" and "does this musical step
    /// continue" are properties of the *global* tick, not of the gathered lane tick — a lane
    /// waiting its turn or already settled shows a tick that named a change when it was current.
    pub fn write_io_with(
        &self,
        tensor: &mut [f32],
        config: &IoConfig,
        drum_lane: bool,
        overlay: LaneTickOverlay,
    ) {
        self.check_config(config);
        assert_eq!(config.io_dim(), tensor.len());
        let mut skip = 0;
        // per-finger note-on key assignment: sticky slots (precomputed per channel) if
        // present, else the per-tick pitch sort (ad-hoc null/seed ticks built off the
        // parse path). Both the note-on blocks and the restrike bits read from it, so
        // they stay finger-aligned.
        let slots: Vec<usize> = match &self.note_on_finger_slots {
            Some(slots) => {
                assert_eq!(slots.len(), config.note_on_fingers);
                slots.clone()
            }
            None => sorted_finger_slots(&self.note_on, config.note_on_fingers),
        };
        // note-on head: one block per finger, `[rest/note gate | pitch class | octave |
        // drum key]`. A finger either sounds (its coordinates are set, note-gate column left
        // at 0) or rests (note-gate column set) — `sounding` records which, since a drum key
        // outside the vocabulary degrades to rest and must not keep a restrike bit either.
        let width = config.note_on_finger_width();
        let held = self.note_on_finger_held.as_ref();
        if let Some(held) = held {
            assert_eq!(held.len(), config.note_on_fingers);
        }
        let mut sounding = vec![false; config.note_on_fingers];
        for (f, &class) in slots.iter().enumerate() {
            let block = &mut tensor[skip + f * width..skip + (f + 1) * width];
            sounding[f] = write_finger_key(block, class, config, drum_lane);
            if sounding[f] {
                continue;
            }
            block[0] = 1.; // rest sentinel
            // Phase-B held keys (input-only): a REST finger with a known last-struck key
            // overlays that key's coordinates while the rest sentinel stays set. The note-gate
            // column then reads `rest` while the key columns read the held position — a flat,
            // low-churn positional signal across rests and sustains. Before the finger's
            // first strike (`k == 0`) the coordinates stay ALL-ZEROES ("position unknown"
            // as no signal, not uniform max entropy — uniform key bins perturb the model
            // during silence and drag instrument accuracy down). Only present on expanded
            // lane ticks; the key losses stay rest-masked, so this is supervision-free.
            if let Some(&k) = held.map(|h| &h[f])
                && k != 0
            {
                write_finger_key(block, k, config, drum_lane);
            }
        }
        skip += config.note_on_width();
        // restrike head: one sigmoid bit per note-on finger, set iff the finger's key
        // `k` (a real key, not the rest sentinel) has a note-off-after this tick — i.e.
        // the note in this finger is being re-articulated *now*. Rest fingers stay 0.
        {
            let restrike = &mut tensor[skip..skip + config.restrike_width()];
            // …unless the lane tick is stale: a WAITING lane is showing a tick from an earlier
            // musical step, and a restrike is a pulse that belongs to the tick naming it (see
            // `LaneTickOverlay::waiting`).
            for (f, &k) in slots.iter().enumerate() {
                if !overlay.waiting && sounding[f] && self.note_off_after[k] != 0. {
                    restrike[f] = 1.;
                }
            }
        }
        skip += config.restrike_width();
        // instrument: the class-space one-hot mapped onto the io's group × member axes.
        // `none` writes group 0 and leaves the member segment ALL-ZERO — there is no
        // member to name, and the member loss is masked there (see `IoConfig`).
        let instrument = self
            .instrument
            .iter()
            .position(|v| *v != 0.)
            .and_then(|class| (class > 0).then(|| InstrumentIndex(class - 1)));
        let group = instrument.map_or(crate::song::instruments::GROUP_NONE, |i| i.group());
        debug_assert!(group < config.instrument_group_bins);
        tensor[skip + group] = 1.;
        skip += config.instrument_group_bins;
        if let Some(instrument) = instrument {
            let member = instrument.member();
            debug_assert!(member < config.instrument_member_bins);
            tensor[skip + member] = 1.;
        }
        skip += config.instrument_member_bins;
        // stack bit: 1.0 iff more ticks of this musical step follow. A single sigmoid
        // feature/output head (see `IoConfig::stack_width`).
        tensor[skip] = if overlay.stack_bit { 1. } else { 0. };
        skip += config.stack_width();
        // acting: 1.0 iff THIS lane is the one changing at this global tick. Read across the
        // 16 lanes it is a one-hot, and the loss reads it as exactly that — one 17-way
        // categorical (16 lanes + "no lane acts"), so at most one lane can move per tick.
        tensor[skip] = if overlay.acting { 1. } else { 0. };
        skip += config.acting_width();
        // change: WHICH slot this lane is changing — `[instrument | finger 0 .. finger F-1]`.
        // All-zero on a lane that is not acting, the same way a `none` instrument group
        // leaves its member segment empty; the change loss is masked there.
        if overlay.acting && let Some(change) = self.change {
            let index = change.index();
            debug_assert!(index < config.change_bins());
            tensor[skip + index] = 1.;
        }
        skip += config.change_bins();
        assert_eq!(skip, config.io_dim());
    }

    /// Streaming (one position at a time) **sticky** note-on finger assignment: computes
    /// this position's note-on finger slots from the previous position's per-finger
    /// assignment (`prev_on`, `0` = rest), stores them on `self`, and advances `prev_on` in
    /// place for the next position. The per-channel [`assign_sticky_fingers`] batch pass is
    /// just this applied down the musical steps of a channel; the generation/reconstruction
    /// re-encode (`SmfState::clean_decoded_ticks`) uses it directly, since there ticks arrive
    /// one at a time and the channel's finger state must carry across calls. The
    /// restrike bits are derived from these slots + `note_off_after` in [`Self::to_tensor`].
    pub fn assign_sticky_fingers_streaming(&mut self, prev_on: &mut Vec<usize>, config: &IoConfig) {
        let active_on = active_keys(&self.note_on);
        let slots_on = next_sticky_fingers(&active_on, prev_on, config.note_on_fingers);
        prev_on.clone_from(&slots_on);
        self.note_on_finger_slots = Some(slots_on);
    }
}

impl NoteSequenceConfig {
    /// See also [`Self::duration_per_musical_step`].
    pub fn musical_steps_per_minute(&self) -> f64 {
        // MIDI ticks per quarter note
        self.metrical_timing as f64
            // quarter notes per minute
            * self.tempo_bpm
            // MIDI ticks per musical step
            / self.quantization as f64
    }

    /// See also [`Self::musical_steps_per_minute`].
    pub fn duration_per_musical_step(&self) -> core::time::Duration {
        let musical_steps_per_minute = self.musical_steps_per_minute();
        core::time::Duration::from_micros((60_000_000. / musical_steps_per_minute).round() as u64)
    }
}

/// Returns an outer list for each channel. Each outer list has an inner list of [`NoteSequence`], where each has a list of [`SingleTickNotes`].
///
/// E.g.:
/// - A full 2/2 measure (4 quarter notes) in 960 TPQN at no quantization requires 960*4 = 3840 musical steps (sequence).
/// - A half 2/2 measure (2 quarter notes) in 960 TPQN at quantization=4 requires 960*2/4 = 480 musical steps (sequence).
/// - A quarter 2/2 measure (1 quarter note) in 960 TPQN at quantization=8 requires 960*1/8 = 120 musical steps (sequence).
///
/// The tracks are merged and then each channel is considered separately.
pub fn notes_sequence<'a>(
    smf: Smf<'a>,
    sequence_config: &NoteSequenceConfig,
    io_config: &IoConfig,
) -> ChannelsNotes {
    let normalized_tempo = 60_000_000f64 / sequence_config.tempo_bpm;
    let normalized_us_per_midi_tick: f64 =
        normalized_tempo / sequence_config.metrical_timing as f64;
    let us_per_musical_step: f64 =
        normalized_us_per_midi_tick * sequence_config.quantization as f64;
    // log::info!("norm tempo: {normalized_tempo}us/qn (config)");
    // log::info!("us_per_musical_step: {us_per_musical_step} (config)");

    let mut merged_events = merge_events(smf);
    let last_abs_midi_tick = merged_events.last().unwrap().abs_midi_tick_after_delta;
    // let last_abs_us = merged_events.last().unwrap().abs_us_after_delta;

    // let expected_duration = core::time::Duration::from_micros(last_abs_us as u64);
    // log::info!(
    //     "expected duration after merge: {:.3}s",
    //     expected_duration.as_secs_f64()
    // );

    // quantize events
    //
    // TODO: maybe this is wrong because some note-off can get collapsed into
    // a note-on, and this may mess up the system if it was a "impulse" note-off
    // (continuous note-ons with a impulse note-off in-between).
    // TODO: to deal with this, maybe notes need to be able to be re-arranged while being
    // quantized
    //
    // `abs_musical_steps[i]` is the musical step of `merged_events[i]`. The event keeps its
    // absolute MIDI tick. This loop also writes `abs_us_after_delta` (quantized) and
    // `inner.delta` (in musical steps, not in MIDI ticks). No code reads these two after this
    // loop.
    let mut last_abs_musical_step = u28::new(0);
    let mut abs_musical_steps: Vec<u28> = Vec::with_capacity(merged_events.len());
    for event in merged_events.iter_mut() {
        let abs_musical_step_rounded =
            (event.abs_us_after_delta / us_per_musical_step).round();
        assert!(abs_musical_step_rounded <= u32::MAX as f64);
        event.abs_us_after_delta = abs_musical_step_rounded * us_per_musical_step;
        let abs_musical_step = u28::new(abs_musical_step_rounded as u32);
        abs_musical_steps.push(abs_musical_step);
        event.inner.delta = abs_musical_step - last_abs_musical_step;
        last_abs_musical_step = abs_musical_step;
    }
    let expected_duration = core::time::Duration::from_micros(
        (last_abs_musical_step.as_int() as f64 * us_per_musical_step) as u64,
    );

    log::info!(
        "last MIDI tick/musical step: {last_abs_midi_tick}/{last_abs_musical_step}; expected quantized duration: {:.3}s",
        expected_duration.as_secs_f64()
    );

    // filter for notes only, and get their duration
    let mut active_notes: HashMap<(u4, u7), usize> = HashMap::new();
    let mut note_messages: Vec<NoteEvent> = vec![];
    let mut active_instruments: [Option<InstrumentIndex>; 16] = [None; 16]; // starts each as "no instrument"
    // let mut last_abs_musical_step = u28::new(0);
    for (event, &abs_musical_step) in merged_events.iter().zip(&abs_musical_steps) {
        if let midly::TrackEventKind::Midi { channel, message } = event.inner.kind {
            match message {
                midly::MidiMessage::NoteOff { key, vel: _vel } => {
                    if let Some(note_on) = active_notes.remove(&(channel, key)) {
                        let duration = note_messages[note_on].duration;
                        note_messages[note_on].duration = u28::new(u32::max(
                            (abs_musical_step - note_messages[note_on].abs_musical_step)
                                .as_int(),
                            duration.as_int(),
                        ));
                    }
                }
                midly::MidiMessage::NoteOn { key, vel } => {
                    if channel != 9 && vel == 0 {
                        // treat non-drum vel==0 as a note-off
                        if let Some(note_on) = active_notes.remove(&(channel, key)) {
                            let duration = note_messages[note_on].duration;
                            note_messages[note_on].duration = u28::new(u32::max(
                                (abs_musical_step - note_messages[note_on].abs_musical_step)
                                    .as_int(),
                                duration.as_int(),
                            ));
                        }
                    } else {
                        let previous_note_event_index: Option<usize> =
                            active_notes.insert((channel, key), note_messages.len());
                        if let Some(previous_note_event_index) = previous_note_event_index {
                            // only drums can have open-ended note-on
                            if channel != 9 {
                                // the previous non-drum note should be closed before the start of the
                                // new note
                                let prev_note =
                                    note_messages.get_mut(previous_note_event_index).unwrap();
                                let prev_note_duration = prev_note.duration;
                                prev_note.duration = u28::new(u32::max(
                                    (abs_musical_step - prev_note.abs_musical_step).as_int(),
                                    prev_note_duration.as_int(),
                                ));
                            }
                        }
                        let channel_idx = channel.as_int() as usize;
                        if active_instruments[channel_idx].is_none() {
                            // note on a previously unset instrument
                            // sets to the first drum/non-drum instrument
                            if channel_idx == 9 {
                                active_instruments[channel_idx] =
                                    Some(InstrumentIndex::from_drum_program(u7::new(0)));
                            } else {
                                active_instruments[channel_idx] =
                                    Some(InstrumentIndex::from_non_drum_program(u7::new(0)));
                            }
                        }

                        note_messages.push(NoteEvent {
                            channel,
                            key,
                            duration: u28::new(1),
                            abs_musical_step,
                            instrument: active_instruments[channel_idx],
                        });
                    }
                }
                midly::MidiMessage::ProgramChange { program } => {
                    let channel_idx = channel.as_int() as usize;
                    let instrument = if channel != 9 {
                        // non-drum channel
                        // TODO: restore the instrument setting
                        InstrumentIndex::from_non_drum_program(program)
                        // temporarily enforcing all non-drum instruments to be piano
                        // InstrumentIndex::from_non_drum_program(u7::new(0))
                    } else {
                        // drum channel
                        // TODO: restore the instrument setting
                        InstrumentIndex::from_drum_program(program)
                        // InstrumentIndex::from_drum_program(u7::new(0))
                        // temporarily disabling drum selection (but is later selected anyway)
                        // continue;
                    };
                    // skip 1 because index zero is reserved to "no-instrument".
                    active_instruments[channel_idx] = Some(instrument);
                }
                _ => {}
            }
        }
    }
    for ((ch, _k), _e) in active_notes {
        // only drums can have non-ending note-on
        assert_eq!(ch, u4::new(9));
    }

    let mut channels_notes: [Vec<SingleTickNotes>; 16] = std::array::from_fn(|_i| {
        vec![SingleTickNotes::new(io_config); last_abs_musical_step.as_int() as usize + 2]
    });
    let mut first_instrument_musical_steps: [Option<(InstrumentIndex, usize)>; 16] = [None; 16];
    for note in note_messages {
        let duration = if note.channel == 9 {
            // always consider drum notes to have a duration of at least 1
            note.duration.as_int().max(1) as usize
        } else {
            if note.duration == 0 {
                // ignore melodic notes with zero duration
                // continue;
                panic!("melodic note with zero duration");
            } else {
                note.duration.as_int() as usize
            }
        };
        let quantized_duration = (duration).max(1);
        let musical_step = (note.abs_musical_step.as_int()) as usize;
        let notes = &mut channels_notes[note.channel.as_int() as usize];
        let notes_on = &mut notes[musical_step..=musical_step + quantized_duration - 1];
        for note_on in notes_on.iter_mut() {
            note_on.set_on(note.key);
        }
        notes[musical_step + quantized_duration].set_off(note.key);

        // instrument
        assert_ne!(
            note.instrument, None,
            "A note event should have a no-instrument in here"
        );
        let channel_idx = note.channel.as_int() as usize;
        let instrument = note.instrument.unwrap();
        // let instrument = InstrumentIndex(0); // force piano
        if first_instrument_musical_steps[channel_idx].is_none() {
            // sets the first instrument information, if not yet set
            first_instrument_musical_steps[channel_idx] = Some((instrument, musical_step));
            // all musical steps of this channel preemptively get an instrument set
            for previous_note in notes[0..musical_step].iter_mut() {
                // TODO: consider sometimes randomly delaying the early initialization of the instruments
                // so the model better learns to change instruments on-the-fly;
                // uniform delay between 0 and musical_step should work.
                previous_note.set_instrument(Some(instrument));
            }
            for later_note in notes[musical_step..].iter_mut() {
                later_note.set_instrument(Some(instrument));
            }
        }
        let set_instrument = notes[musical_step].get_instrument();
        if set_instrument != Some(instrument) {
            // marks all notes in this channel, to the end of the song, to this instrument
            // note: in case the instrument changes later, the remaining then is also replaced
            for later_note in notes[musical_step..].iter_mut() {
                later_note.set_instrument(Some(instrument));
            }
        }
    }

    // The instrument now stays a sustained per-musical-step attribute (set on every musical
    // step above); its CHANGE is serialized as a stack event by the per-lane stack expansion
    // ([`expand_lane`], applied at AE-lane consumption), so no cross-lane null+instrument
    // block is inserted here. `ChannelsNotes` stays at musical-step granularity (16 channels
    // aligned), which `to_smf` (settled-tick rendering) and the AR's global alignment read.

    // Per-channel, sequential finger assignment — do it here, where the musical steps of
    // each channel are whole and contiguous, so a held note keeps its finger across the whole
    // channel (and thus across later patch boundaries). The layout is selected by
    // `IoConfig::finger_layout`; both produce the per-musical-step `note_on_finger_slots` the
    // restrike bit derives from.
    for channel in channels_notes.iter_mut() {
        match io_config.finger_layout {
            FingerLayout::Sticky => assign_sticky_fingers(channel, io_config),
            FingerLayout::MovingHand => assign_moving_hand_fingers(channel, io_config),
        }
    }

    let mut channels = core::array::from_fn(|_| NoteSequence::default());
    for i in 0..16 {
        let notes = core::mem::take(&mut channels_notes[i]);
        channels[i] = NoteSequence { notes };
    }
    ChannelsNotes {
        channels,
        song_id: 0,
    }
}

#[derive(Debug)]
pub struct MidiTickedEvent<'a> {
    pub inner: midly::TrackEvent<'a>,
    /// Absolute MIDI tick.
    pub abs_midi_tick_after_delta: u28,
    /// The delta in micro-seconds.
    pub delta_us: f64,
    /// The absolute micro-seconds (after delta).
    ///
    /// This may be a quantization-scaled value or not.
    pub abs_us_after_delta: f64,
}

fn next_event<'a>(
    track_indexes: &mut [usize],
    smf: &mut Smf<'a>,
) -> Option<(usize, TrackEvent<'a>)> {
    // get all tracks' next event
    let mut next_events: Vec<(usize, &TrackEvent)> = track_indexes
        .iter()
        .enumerate()
        .filter_map(|(itrack, event_index)| {
            smf.tracks[itrack].get(*event_index).map(|e| (itrack, e))
        })
        .collect();

    // sort by delta, where the earliest track is first
    next_events.sort_by_key(|a| a.1.delta);
    let next = next_events.first().map(|(a, b)| (*a, **b));
    drop(next_events);

    // subtract the earliest delta from every other track,
    // this makes the global MIDI tick advance in sync to all tracks
    if let Some((itrack, next_event)) = next {
        // advance the current track for the next iteration of this function
        track_indexes[itrack] += 1;

        let next_delta = next_event.delta;
        if next_delta == 0 {
            // no advances needed for the next events of other tracks
            return next;
        }

        for (jtrack, &jindex) in track_indexes.iter().enumerate() {
            // the itrack doesn't need any changes
            if jtrack == itrack {
                continue;
            };

            let jdelta = smf
                .tracks
                .get_mut(jtrack)
                .unwrap()
                .get_mut(jindex)
                .map(|e| &mut e.delta);
            if let Some(jdelta) = jdelta {
                // for the delta of the first event of all other tracks,
                // subtract the MIDI ticks amount that the global MIDI tick will later advance
                assert!(next_delta <= *jdelta);
                *jdelta -= next_delta;
            }
        }
    }
    // returns the next track with the earliest delta,
    // which will also be used to advance the global MIDI tick
    next
}

/// Returns (`track0event`, merged events).
pub fn merge_events<'a>(mut smf: Smf<'a>) -> Vec<MidiTickedEvent<'a>> {
    let mut current_tempo = u24::new(500_000); // assume starting with 120bpm, us/qn
    // note: the first events from track0 correctly re-sets the tempo, before any other events,
    // and this happens at a delta of zero
    let mut track_indexes = vec![0usize; smf.tracks.len()];

    let metrical_timing: f64 = match smf.header.timing {
        // MIDI ticks/qn
        midly::Timing::Metrical(metrical) => metrical.as_int() as f64, // 960
        midly::Timing::Timecode(_fps, _) => unimplemented!(),
    };
    // log::info!("metrical timing: {metrical_timing}");
    let mut current_us_per_midi_tick: f64 = current_tempo.as_int() as f64 / metrical_timing;
    // log::info!("current_us_per_midi_tick: {current_us_per_midi_tick}"); // 520.8333333333334

    let mut global_midi_tick = u28::new(0); // global MIDI tick
    let mut global_us = 0f64; // global MIDI tick (micro-seconds)
    let mut res = vec![]; // mapped values
    let mut ended_tracks = HashSet::new();
    while let Some((itrack, event)) = next_event(&mut track_indexes, &mut smf) {
        let delta = event.delta; // delta away from global MIDI tick
        let delta_us = delta.as_int() as f64 * current_us_per_midi_tick;
        global_midi_tick += delta; // global MIDI tick advances
        global_us += delta_us; // global microsecond accumulation advances

        // if ended_tracks.contains(&itrack) {
        //     panic!(
        //         "event after track ended; i: {i}; global_midi_tick: {global_midi_tick}; global_us: {global_us}"
        //     );
        // }

        if let midly::TrackEventKind::Meta(meta_message) = event.kind
            && let midly::MetaMessage::Tempo(tempo) = meta_message
        {
            current_tempo = tempo;
            current_us_per_midi_tick = current_tempo.as_int() as f64 / metrical_timing;
            // log::warn!("changed tempo to {current_tempo}");
            // log::info!("current_us_per_midi_tick: {current_us_per_midi_tick}");
        };

        match event.kind {
            TrackEventKind::Midi {
                channel: _channel,
                message,
            } => {
                match message {
                    MidiMessage::NoteOff {
                        key: _key,
                        vel: _vel,
                    } => {
                        // log::info!("MIDI tick {global_midi_tick}; note-off key: {key}");
                    }
                    MidiMessage::NoteOn {
                        key: _key,
                        vel: _vel,
                    } => {
                        // log::info!("MIDI tick {global_midi_tick}; note-on key: {key}");
                    }
                    MidiMessage::ProgramChange { .. } => {}
                    _ => continue,
                }
            }
            TrackEventKind::Meta(meta_message) => match meta_message {
                MetaMessage::Tempo(_) => {}
                MetaMessage::EndOfTrack => {
                    ended_tracks.insert(itrack);
                    continue;
                }
                _ => continue,
            },
            _ => continue,
        };

        res.push(MidiTickedEvent {
            inner: event,
            abs_midi_tick_after_delta: global_midi_tick,
            delta_us,
            abs_us_after_delta: global_us,
        });
    }
    // let last_valid_event_global_midi_tick = res.last().unwrap().abs_midi_tick_after_delta;
    // log::info!("last_valid_event_global_midi_tick: {last_valid_event_global_midi_tick}");
    // let last_valid_event_abs_us = res.last().unwrap().abs_us_after_delta;
    // log::info!("last_valid_event_abs_us: {last_valid_event_abs_us}");

    res
}

#[cfg(test)]
mod tests;
