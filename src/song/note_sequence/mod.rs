//! The **note sequence**: from a parsed MIDI file to the stacked ticks of each lane and their
//! io.
//!
//! [`notes_sequence`] reads a parsed `.mid` (a `midly` `Smf`) into quantized **musical
//! steps**. For each musical step and each of the 16 channels, it keeps one
//! [`SingleTickNotes`]: a 129-wide note-on multi-hot, a 129-wide note-off-after multi-hot and a
//! one-hot instrument. The note-off stays inside this module, where it gives the restrikes.
//! [`NoteSequenceConfig`] sets the quantization, the TPQN and the tempo.
//!
//! **Fingers.** In each lane, [`assign_moving_hand_fingers`] gives each sounding key to one of
//! `note_on_fingers` fingers (ADR-0012). [`assign_sticky_fingers`] is the causal layout that
//! `FingerLayout::Sticky` selects. Generation keeps the finger slots of its own decode
//! (`reconcile_finger_slots`).
//!
//! **The stack expansion** ([`expand_lane`]). The model does not read musical steps. A musical
//! step in which `c` change slots of a lane move becomes a stack of `c` ticks, one change in
//! each tick (ADR-0001). The settled tick holds the whole musical step, and only it renders.
//! Each tick names its change ([`SingleTickNotes::change`]). The io carries that name as the
//! `acting` column and the `change` one-hot.
//!
//! The stack bit ([`SingleTickNotes::stack_bit`]) is 1 when more ticks of the musical step
//! follow. It is per lane on the stream of one lane, and global on the grid. [`expand_lane`]
//! also writes the part of each lane in the lead-in.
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

/// The notes of one song: one [`NoteSequence`] for each of the 16 channels.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelsNotes {
    /// The note sequence of each channel, by channel index.
    /// [`smf_to_channels_notes`](crate::song::corpus::smf_to_channels_notes) puts each channel
    /// in a lane, and there the index is the lane.
    pub channels: [NoteSequence; 16],

    /// The id of the song: a hash of its file name
    /// ([`song_hash`](crate::song::corpus::song_hash)). The training reader
    /// ([`midi_reader_worker`](crate::song::corpus::midi_reader_worker)) writes it. The other
    /// construction sites leave it at `0`.
    pub song_id: u64,
}

/// The change slot that one tick changes in the io of its lane: the atomic command of the
/// stacked grammar (see [`SingleTickNotes::change`]).
///
/// The apply order inside a musical step is the order of this enum. The instrument comes
/// first, because the notes depend on it. The changed fingers follow in ascending order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChangeSlot {
    /// The instrument of the lane. It covers **both** io axes, because `group` and `member`
    /// name one event.
    Instrument,
    /// One note-on finger: a strike, a relocation, a release or a restrike.
    Finger(usize),
}

impl ChangeSlot {
    /// The column of this slot in the `change` one-hot of the io: the instrument first, then
    /// the fingers in ascending order (see [`IoConfig::change_bins`]).
    pub const fn index(self) -> usize {
        match self {
            Self::Instrument => 0,
            Self::Finger(f) => 1 + f,
        }
    }

    /// The inverse of [`Self::index`]. It gives `None` for a column outside the segment.
    pub const fn from_index(index: usize, fingers: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Instrument),
            i if i <= fingers => Some(Self::Finger(i - 1)),
            _ => None,
        }
    }
}

/// The io columns that the **grid** owns, and not the gathered lane tick. They tell three
/// things:
///
/// - whether this lane is the acting lane at this global tick,
/// - whether the musical step continues after this tick,
/// - whether the restrike **pulse** of the lane tick expired (see
///   [`SingleTickNotes::write_io_with`]).
///
/// Each other view of a tick is a pure gather from `AlignedGrid::locals`, but these cannot be.
/// A waiting lane or a frozen lane shows a lane tick that *did* name a change when it was
/// current. The stack bit is one global answer, not sixteen. So the grid computes them again
/// for each `(tick, lane)` and gives them to the io writer here. The loss and the metrics read
/// them from the io.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneTickOverlay {
    /// Whether this lane is the acting lane at this global tick.
    pub acting: bool,
    /// Whether more ticks of this musical step follow.
    pub stack_bit: bool,
    /// Whether this lane is a **waiting** lane: it shows a lane tick of an EARLIER musical step.
    ///
    /// Then its restrike bits are stale, and the io writer drops them. A restrike is a pulse of
    /// one tick that belongs to the tick that names it. The rim copy reads the same rule.
    /// `logit_view` repeats a restrike only while the stack bit of the lane tick says that the
    /// musical step continues. It clears the restrike at the boundary.
    ///
    /// Without this flag, the rim copy is *wrong* on a real recurring pattern. A lane
    /// restrikes, then waits through the next musical step. Its restrike bit would then stay
    /// set for each tick of the wait. Generation drops the pulse from its carried lane tick, so
    /// it would disagree with the grid that it must reproduce.
    ///
    /// A frozen lane (it acted **in this musical step**) is not waiting. Its settled tick
    /// belongs to the current musical step, and its pulse is still live. This is why a stack of
    /// changes in one lane reads as one articulation.
    pub waiting: bool,
}

impl LaneTickOverlay {
    /// The columns that the tick gives itself, for the uses outside the grid. A tick acts if
    /// and only if it names a change. No lane waits outside the grid.
    /// [`SingleTickNotes::write_io`] uses exactly this.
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
    /// A `note_off_after` at time T closes a note-on that opened at time T-1 or earlier. A
    /// `note_on` and a `note_off_after` can occur at the same time T. Then the `note_off_after`
    /// closes the earlier note (from time T-1 or before), and the `note_on` opens a new note.
    ///
    /// Shape: [ [`IoConfig::note_on_bins`] ]. It shares the 129-key space of the note-on.
    /// It is not an output head. The restrike bit ([`Self::to_tensor`]) comes from it.
    pub note_off_after: Vec<f32>,

    /// Either 0. or 1.
    /// A one-hot for classification. Its sum is 1.
    ///
    /// It is similar to [`InstrumentIndex`], but here the first index is the "no-instrument"
    /// class.
    ///
    /// Shape: [ [`IoConfig::instrument_bins`] ].
    pub instrument: Vec<f32>,

    /// The key of each note-on finger, as class indices (`0` = rest). Its length is
    /// [`IoConfig::note_on_fingers`].
    ///
    /// It is `Some` after the layout that [`crate::song::io::FingerLayout`] selects
    /// ([`assign_sticky_fingers`] or [`assign_moving_hand_fingers`]). At generation, it comes
    /// from the decode itself (`crate::auto_regressive::generation::reconcile_finger_slots`).
    /// Then [`Self::to_tensor`] writes these slots, and takes the restrike bits from them. When
    /// it is `None` (a tick built outside the parse path, such as the pre-song io),
    /// [`Self::to_tensor`] uses the pitch sort of the tick (`sorted_finger_slots`).
    pub note_on_finger_slots: Option<Vec<usize>>,

    /// The **held key** of each finger, for the *input* encoding of the note-on segment: the
    /// last struck key class of the finger (`1..=128`, `0` = not struck yet). Its length is
    /// [`IoConfig::note_on_fingers`].
    ///
    /// The stack expansion ([`expand_lane`]) and the generation re-encode set it. When it is
    /// `Some`, [`Self::to_tensor`] writes the held key into the key columns of a **resting**
    /// finger. The note-gate column stays at `rest`, and the key columns show the held position.
    /// This signal is input only. When it is `None` (a parse tick), there is no overlay: a
    /// resting finger writes only its rest sentinel.
    pub note_on_finger_held: Option<Vec<usize>>,

    /// **The change slot that this tick changes**: the atomic command of the tick. The io
    /// carries it as the `acting` column and the `change` one-hot (see
    /// [`IoConfig::change_bins`]).
    ///
    /// The premise of the stacked grammar is that a tick applies **one** change. This field
    /// names that change, so the model does not have to find it from a diff of the lane tick
    /// against the previous one. `None` means that this tick changes nothing: a hold, a rest, a
    /// waiting lane or a frozen lane. The io then writes a `0` acting column and an
    /// **all-zero** `change` segment. A `none` instrument group leaves its member segment empty
    /// in the same way. The loss masks the change there for the same reason: there is nothing
    /// to name.
    ///
    /// The stack expansion ([`expand_lane`]) and the generation re-encode set it. It is `None`
    /// on the parse ticks, which carry no stack grammar.
    pub change: Option<ChangeSlot>,

    /// **Stack bit** (look-ahead): `1` if and only if **more ticks of the stack follow** this
    /// one. So it is `false` on the settled tick of a musical step, which is the last tick of
    /// its stack or its only tick. It is an input feature *and* a sigmoid output head (see
    /// [`IoConfig::stack_width`]).
    ///
    /// It drives the positional clock ([`crate::song::clock::ClockCursor::positions_ticks`]).
    /// The clock advances at a tick if and only if the stack bit of the PREVIOUS tick was `0`.
    /// So the stack bit announces a stack at its first tick, and there is no circularity.
    ///
    /// **Per lane on an expanded lane, GLOBAL on the grid.** [`expand_lane`] sets it for each
    /// lane, from the serialized run of that lane. `segment_musical_steps` reads it to cut a
    /// lane into musical steps. It is `false` on the parse ticks, which have no stacks.
    ///
    /// The grid also serializes the *lanes*, so a musical step spans `Σᵢ cᵢ` ticks. Then "does
    /// this musical step continue" has one global answer. The io writer of the grid writes it
    /// into the column of **each** lane (see [`LaneTickOverlay`]), and the model predicts one
    /// shared value.
    pub stack_bit: bool,
}

/// The notes of one channel, in time order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NoteSequence {
    /// A sequence of [`SingleTickNotes`]: one for each musical step in the parse, and one for
    /// each tick after the stack expansion.
    pub notes: Vec<SingleTickNotes>,
}

/// One note of the parse: its channel, its key, its start and length in musical steps, and
/// its instrument.
#[derive(Clone, Debug, PartialEq)]
pub struct NoteEvent {
    /// The MIDI channel of the note.
    pub channel: u4,
    /// The MIDI key of the note.
    pub key: u7,
    /// The length of the note, in musical steps. The parse starts it at 1.
    pub duration: u28,
    /// The musical step of the note-on.
    pub abs_musical_step: u28,

    /// The instrument that plays the note.
    pub instrument: Option<InstrumentIndex>,
}

/// Configuration examples:
///
/// - All examples assume timing==960TPQN (MIDI ticks per quarter note).
/// - For tempo==120bpm -> 500msPQN:
///   - quantization==256 -> 133.33 ms/musical step, 450 musical steps/min.
///   - quantization==192 -> 100.00 ms/musical step, 600 musical steps/min (default).
///   - quantization==64 -> 33.33 ms/musical step, 1800 musical steps/min.
///   - quantization==32 -> 16.67 ms/musical step, 3600 musical steps/min.
///   - quantization==19 -> 9.90 ms/musical step, 6063 musical steps/min.
///   - quantization==2 -> 1.04 ms/musical step, 57600 musical steps/min.
///   - quantization==1 -> 0.52 ms/musical step, 115200 musical steps/min.
/// - For tempo==180bpm -> 333msPQN:
///   - quantization==512 -> 177.78 ms/musical step, 337.5 musical steps/min.
///   - quantization==288 -> 100.00 ms/musical step, 600 musical steps/min.
///   - quantization==256 -> 88.89 ms/musical step, 675 musical steps/min.
///   - quantization==64 -> 22.22 ms/musical step, 2700 musical steps/min.
///   - quantization==32 -> 11.11 ms/musical step, 5400 musical steps/min.
///   - quantization==29 -> 10.07 ms/musical step, 5959 musical steps/min.
///   - quantization==3 -> 1.04 ms/musical step, 57600 musical steps/min.
///   - quantization==1 -> 0.35 ms/musical step, 172800 musical steps/min.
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
    /// Renders the musical steps of the 16 channels as a MIDI file with one track, at the
    /// tempo and the timing of `config`.
    pub fn to_smf(&self, config: &NoteSequenceConfig) -> Smf<'_> {
        let ibatch = 0;
        let mut state = SmfState::new(ibatch + 1, config);

        let notes_len = self.channels[0].notes.len();
        // A transparent instrument block renders with no clock advance and no note events.
        // The block is a musical step that is null in all 16 channels, then an instrument
        // musical step. Held notes continue through it. This function emits only the program
        // changes, at the instrument musical step. The all-null musical step is the marker,
        // and the musical step after it is the instrument musical step.
        let mut prev_all_null = false;
        for imusical_step in 0..notes_len {
            assert_eq!(ibatch, 0);
            let all_null = (0..16).all(|c| self.channels[c].notes[imusical_step].is_empty());
            if all_null {
                prev_all_null = true;
                continue; // the all-null musical step: no events and no clock advance.
            }
            let instrument_only = core::mem::take(&mut prev_all_null);
            for ichannel in 0..16 {
                // TODO: consider a layout of [imusical_step][ichannel], for speed.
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
                        // ignore this note-off: the note-on of the key is not active
                    }
                } // note-off loop

                // instrument
                let mut instr = musical_step_notes.get_instrument();
                let instr_key = (ibatch, u4::new(ichannel as u8));
                match (instr.map(|instr| instr.is_drum()), ichannel == 9) {
                    (Some(true), true) => {} // ok (drum on ch 9)
                    (Some(false), true) => {
                        // not ok (non-drum on ch 9): use it as a drum instrument
                        instr = Some(InstrumentIndex::from_drum_program(u7::new(
                            instr.unwrap().0 as u8,
                        )));
                    }
                    (Some(true), false) => {
                        // not ok (drum on a channel other than 9): a placeholder rule disables
                        // the channel
                        instr = None;
                    }
                    (Some(false), false) => {} // ok (non-drum on non-ch 9)
                    (None, _) => {}            // ok (no-instrument on any channel)
                };
                let previous = state.active_instruments.insert(instr_key, instr).flatten();
                if previous != instr {
                    // the instrument changed
                    if let Some(instr) = instr {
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
                        // no-instrument needs no program change
                    }
                } // instrument

                // only a channel with an instrument emits note-on events
                if instrument_only {
                    // the instrument musical step of a transparent block: emit no note event,
                    // so that the held notes continue. The program change above is the only
                    // event.
                } else if instr.is_some() {
                    // loop over the note-on keys
                    for (key, note_on) in musical_step_notes.note_on.iter().enumerate().skip(1) {
                        let key = key - 1; // real MIDI key (index 0 is the "no-note" sentinel)
                        let set_key = (ibatch, u4::new(ichannel as u8), u7::new(key as u8));
                        match (state.active_notes.contains(&set_key), *note_on) {
                            (false, 0.) => {} // no note before, and no note now
                            (false, 1.) => {
                                // new note-on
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
                                // new (implicit) note-off: the key stops sounding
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
                                // the note continues: no new MIDI event
                            }
                            other => panic!("The note-on value is not 0 or 1: {other:?}."),
                        }
                    }
                }
                // note-on loop
                else if ichannel == 0 {
                    log::warn!("Channel 0 has no instrument.");
                }
            }
            if !instrument_only {
                // the instrument musical step of a transparent block adds no time.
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

/// The **pitch-sorted** finger assignment of one tick, from a multi-hot of 129 classes (index 0
/// = the "no note" rest sentinel, indices `1..=128` = MIDI key `k-1`). It returns `fingers`
/// class indices (`0` = rest).
///
/// The sounding key classes go to successive fingers, in ascending order. The fingers after
/// the last sounding key get the rest class (index 0). If there are more sounding keys than
/// fingers, the function drops the highest-pitched overflow. A tick with no finger slots (a
/// tick built outside the parse path) uses this assignment. The parse path uses the layout
/// that [`IoConfig::finger_layout`] selects.
fn sorted_finger_slots(multi_hot: &[f32], fingers: usize) -> Vec<usize> {
    // the sounding key classes (skip the rest sentinel at 0), in ascending index order.
    let mut active: Vec<usize> = multi_hot
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_i, v)| **v != 0.)
        .map(|(i, _v)| i)
        .collect();
    active.sort_unstable();
    // an unused finger takes the rest class (index 0).
    (0..fingers)
        .map(|f| active.get(f).copied().unwrap_or(0))
        .collect()
}

/// Writes the key coordinates of one note-on finger into its io block.
///
/// `class` is the note class (`0` = rest, `1..=128` = MIDI key `class - 1`). `block` is the
/// `[rest/note gate | pitch class | octave | drum key]` slice of that finger. It returns
/// whether it wrote a sounding key. When it did not, the caller sets the rest sentinel, and
/// can then write a held key.
///
/// The two lane kinds use disjoint sub-segments of the same block:
/// - **melodic**: `pitch class = key % key_pc_bins`, `octave = key / key_pc_bins`, the
///   chained split. The size of the pitch-class axis *is* the modulus, so a toy config stays
///   self-consistent.
/// - **drum**: one flat [`DRUM_KEYS`](crate::song::instruments::DRUM_KEYS) slot. A key that
///   the corpus never plays has no slot, and the finger becomes a **rest**. To drop the hit is
///   honest. To alias it onto a neighbouring entry of the vocabulary gives a different
///   percussion sound.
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

/// The sounding key classes of a 129-wide multi-hot (`1..=128`), in ascending order. It skips
/// the rest sentinel at index 0. The `BTreeSet` keeps the iteration in ascending order.
fn active_keys(multi_hot: &[f32]) -> std::collections::BTreeSet<usize> {
    multi_hot
        .iter()
        .enumerate()
        .skip(1) // skip the rest sentinel at index 0
        .filter(|(_i, v)| **v != 0.)
        .map(|(i, _v)| i)
        .collect()
}

/// One position of the **sticky** finger assignment: one musical step of the parse. `active`
/// is the set of sounding key classes (`1..=128`, in ascending order). `prev` is the class of
/// each finger at the previous position (`0` = rest).
///
/// A key that sounded at the previous position keeps its finger. The other sounding keys fill
/// the free fingers in ascending order. On overflow (more keys than fingers), the function
/// drops the highest-pitched keys that have no finger, as [`sorted_finger_slots`] does. It
/// returns the new class of each finger.
fn next_sticky_fingers(
    active: &std::collections::BTreeSet<usize>,
    prev: &[usize],
    fingers: usize,
) -> Vec<usize> {
    let mut slots = vec![0usize; fingers];
    let mut taken: HashSet<usize> = HashSet::new();
    // 1. a held key keeps its finger.
    for f in 0..fingers {
        let k = prev[f];
        if k != 0 && active.contains(&k) && taken.insert(k) {
            slots[f] = k;
        }
    }
    // 2. the new keys (ascending) fill the free fingers (ascending). The overflow drops.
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

/// Assigns the **sticky** note-on fingers over the musical steps of a channel, in place (see
/// [`SingleTickNotes::assign_sticky_fingers_streaming`]). Run it after the notes of the
/// channel are complete. [`SingleTickNotes::to_tensor`] then writes the slots of each musical
/// step, and not the pitch sort of each tick.
///
/// It runs over the whole contiguous channel, so a note held across a window boundary keeps
/// its finger. A key that strikes again at each musical step stays continuous in the note-on
/// segment and keeps its finger. The restrike bit shows each new strike.
pub fn assign_sticky_fingers(notes: &mut [SingleTickNotes], config: &IoConfig) {
    let mut prev_on = vec![0usize; config.note_on_fingers];
    for musical_step in notes.iter_mut() {
        musical_step.assign_sticky_fingers_streaming(&mut prev_on, config);
    }
}

/// One note interval on one key: the key holds a finger for `[start, end)` (`end`
/// exclusive). A restrike does not split it: the finger holds the key, and the restrike bit
/// fires inside the run. A short overflow drop can split the sounding run of a key into
/// several intervals.
#[derive(Clone, Copy, Debug)]
struct NoteInterval {
    key: usize,   // class index 1..=128 (the rest sentinel 0 is never an interval)
    start: usize, // first musical step, inclusive
    end: usize,   // one past the last musical step, exclusive
}

/// **Phase 1** of the moving-hand layout: for each musical step, the ascending set of note-on
/// key classes to keep (at most `fingers`). When a musical step has more keys at once than
/// fingers, the function drops the excess, in one order. A key that keeps sounding drops
/// before an onset. Among them, the key with the **least remaining duration** drops first:
/// that key frees a finger first and loses the least sounding time. The highest pitch breaks
/// a tie.
///
/// Overflow is rare (`note_on_fingers` covers about p99.9 of the musical steps). So the
/// function scans the remaining duration only at an overflow musical step.
fn moving_hand_kept_keys(notes: &[SingleTickNotes], fingers: usize) -> Vec<Vec<usize>> {
    let active: Vec<std::collections::BTreeSet<usize>> =
        notes.iter().map(|t| active_keys(&t.note_on)).collect();
    // the remaining duration of key `k` from musical step `t`: the run of consecutive musical
    // steps in which it sounds.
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
        // a key is an onset at `t` if and only if it did not sound at `t-1` (the raw sounding
        // set, with no earlier drop). The sort below puts the onsets last in the drop order.
        let prev = if t > 0 { Some(&active[t - 1]) } else { None };
        let onset = |k: usize| prev.is_none_or(|p| !p.contains(&k));
        let mut cand: Vec<usize> = active[t].iter().copied().collect();
        // ascending keep priority, so the worst keys to keep come first. The order: sustained
        // keys before onsets (false < true), then the least remaining duration, then the
        // highest pitch.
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

/// Extracts the note intervals from the kept-key sets of the musical steps: the maximal runs
/// of each kept key.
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

/// **Phase 2**, the greedy assignment with minimum movement. It walks the intervals in onset
/// order over a fixed pool of `fingers` fingers. Each finger keeps its last played pitch
/// across rests, at no cost. Each interval takes the free finger of least cost: `0` for a
/// fresh finger (never used) or for an exact return to the same key, else `|Δpitch|`. A cost
/// of 0 always wins over a non-zero move. So an alternation across distinct keys parks one
/// finger on each key (zero movement), and one finger does not oscillate between them.
///
/// It returns the finger index of each interval, or `usize::MAX` if no finger is free. That
/// case is defensive only: Phase 1 keeps at most `fingers` keys at once. The greedy pass is
/// an approximation of the exact min-cost path cover (see ADR-0012).
fn moving_hand_assign(intervals: &mut [NoteInterval], fingers: usize) -> Vec<usize> {
    intervals.sort_by_key(|iv| (iv.start, iv.key));
    let mut busy_until = vec![0usize; fingers]; // first free musical step (valid once `used`)
    let mut used = vec![false; fingers];
    let mut last_pitch = vec![0usize; fingers];
    let mut assign = vec![usize::MAX; intervals.len()];
    for (i, iv) in intervals.iter().enumerate() {
        // (cost, return_penalty, fresh_penalty, index). An exact return wins, then a fresh
        // finger.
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

/// Assigns the **moving-hand** note-on fingers over the musical steps of a channel, in place.
/// It is the counterpart of [`assign_sticky_fingers`] that minimizes movement with full
/// look-ahead. [`crate::song::io::FingerLayout`] selects it. The stages:
///
/// 1. the Phase-1 overflow drop (`moving_hand_kept_keys`),
/// 2. the interval extraction (`moving_hand_intervals`),
/// 3. the greedy assignment with minimum movement over a pool of `note_on_fingers` fingers
///    (`moving_hand_assign`),
/// 4. one **register relabel**, which orders the finger index by the median played pitch.
///
/// The relabel makes the key distribution of each finger a narrow band. It also pushes the
/// labels toward sorted order at the saturated musical steps.
///
/// The layout is offline and not causal: it needs the whole channel. This is acceptable,
/// because it only encodes the training data. Generation never runs a layout again. It KEEPS
/// the finger identity of its own decode
/// (`crate::auto_regressive::generation::reconcile_finger_slots`). That is causal by
/// construction, and it reproduces the layout that the model learned.
pub fn assign_moving_hand_fingers(notes: &mut [SingleTickNotes], config: &IoConfig) {
    let fingers = config.note_on_fingers;
    if notes.is_empty() {
        return;
    }
    let kept = moving_hand_kept_keys(notes, fingers);
    let mut intervals = moving_hand_intervals(&kept);
    let assign = moving_hand_assign(&mut intervals, fingers);

    // the raw slots of each musical step (before the relabel), and the played pitches of each
    // finger for the register sort.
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

    // the register relabel: order the fingers by the median played pitch. A finger that never
    // plays goes last. It rests at each position, so its index does not matter.
    // `order[new] = old`.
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

/// The **stack expansion**: the event serialization, which always runs.
///
/// It takes the **musical steps** of one lane, with the finger slots of the finger layout
/// (see [`assign_moving_hand_fingers`]). It writes them again as the **expanded** tick stream
/// that the grid reads. For each musical step, let `c` count its changes. A change is one of
/// these:
/// - a finger that changes state against the previous settled musical step (a strike, a
///   relocation, a release or a restrike),
/// - the instrument, when it changes.
///
/// The ticks of each musical step:
/// - `c ≤ 1`: one **normal tick**, with the change (if any) applied in place.
/// - `c ≥ 2`: a **stack of `c` ticks**, with one change for each tick, in the apply order.
///   The instrument change comes first, because the notes depend on it. The changed fingers
///   follow in ascending finger index. At stack tick `j`, the first `j` changes apply, and
///   the other changes stay at their state of the previous musical step. The last tick
///   (`j = c`) is the full musical step.
///
/// Each emitted tick **names** the change that it applies in [`SingleTickNotes::change`]: the
/// `Instrument` slot or one `Finger`. So the model reads the command, and does not have to
/// find it from a diff of consecutive lane ticks. A `c = 0` musical step emits its one hold
/// tick with `None`, and so does the pre-turn lane tick of the lead-in. The count `c` is the
/// number of ticks on which a lane *names* a change. The grid sums it over the 16 lanes to
/// size a global musical step. So a lane with no change costs the grid no tick.
///
/// The [`SingleTickNotes::stack_bit`] of a tick is `true` on each tick of a stack before its
/// last tick (`j < c`). It is `false` on the last tick of a stack and on a normal tick. So the
/// clock advances once for each musical step, then holds across the stack (see
/// [`crate::song::clock::ClockCursor::positions_ticks`]). Each tick also carries its held keys
/// ([`SingleTickNotes::note_on_finger_held`]): the last struck key of each finger, carried
/// across the rests and while the key sounds.
///
/// The output is for one lane, and **ragged**: it is usually longer than the input, and it is
/// NOT aligned across the lanes. The grid aligns the lanes later, with its waiting and frozen
/// lane ticks. A synthetic state (all fingers at rest, no instrument) starts `prev`, so the
/// instrument set at the start of the song is itself the first change.
///
/// # Opening lead-in
///
/// `lead_in` puts the slice of this lane of the **opening lead-in** (see
/// [`IoConfig::opening_lead_in`]) before the song, as one extra synthetic musical step. The
/// slice has two ticks: a **pre-turn lane tick**, then the instrument-only tick of this lane.
/// That tick holds the instrument of the first musical step, with no notes. It is the one named
/// change and the settled tick of the lead-in.
///
/// Each lane has two ticks, whatever its index. The *grid* places them: it serializes the
/// lanes, so each of the 16 lanes names its instrument in one global tick. Lane `c` names its
/// instrument at **global tick `c`**, and the whole musical step is `LANES` ticks wide.
///
/// The lead-in is the general rule, applied to musical step 0. A waiting lane shows *the tick
/// before its first change*, and at musical step 0 no earlier musical step supplies one. The
/// pre-turn lane tick fills that place, and it has no other use.
///
/// There is deliberately **no leading all-null global tick**. The start latents of the model
/// open the sequence (see
/// [`IoArConfig::start_latents`](crate::auto_regressive::model::IoArConfig::start_latents)),
/// and their prediction is global tick `0`. So each grid tick is a supervised target, and the
/// rollout needs no tick from outside.
///
/// `prev` then starts with that instrument. So the first musical step of the song does not emit
/// the instrument again as a change. The lead-in **consumes** it, and does not duplicate it. A
/// lane whose first instrument is `none` (it never sounds) still takes its turn. It emits a
/// change tick whose content is identical to the pre-turn lane tick. This is deliberate: "this
/// lane is unused" is itself part of the opening arrangement that the model chooses.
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
    // The lead-in musical step. The code builds it before the main loop, so that `prev` can
    // take its instrument. An empty lane skips it: it has no instrument to name, and the grid
    // has no musical steps to align.
    if lead_in && !lane.is_empty() {
        let mut null = SingleTickNotes::new(config);
        null.note_on_finger_slots = Some(vec![0usize; fingers]);
        null.note_on_finger_held = Some(vec![0usize; fingers]);
        // The **pre-turn lane tick**: this lane before it does anything. Each lane emits
        // exactly one of them. The grid shows it while the lane waits for its turn in the
        // opening musical step. The general alignment rule is "a waiting lane holds the tick
        // before its first change". At musical step 0, no earlier musical step supplies one.
        //
        // Its stack bit is bookkeeping of this lane only. The grid writes the global one over
        // it.
        null.stack_bit = true;
        lead_in_ticks.push(null.clone());
        // the settled tick: the instrument is set, with no notes yet. It is a change even when
        // the instrument is `none`. "This lane is unused" is itself part of the opening
        // arrangement, so each lane takes its turn and the musical step is `LANES` wide.
        let mut instrument_tick = null.clone();
        instrument_tick.stack_bit = false;
        instrument_tick.change = Some(ChangeSlot::Instrument);
        instrument_tick.set_instrument(lane[0].get_instrument());
        lead_in_ticks.push(instrument_tick.clone());
        // so the first musical step of the song sees the instrument as already set.
        prev = instrument_tick;
    }
    // the held key of each finger (the last struck key class, 0 = never struck), carried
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
        // the restrike of each finger at this musical step. The finger holds key `k`, and `k`
        // strikes again (a note_off_after at the same time as the held note_on).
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

        // emit the ticks. `c <= 1` → one tick (all changes applied). `c >= 2` → ticks j=1..=c.
        let js: Vec<usize> = if c <= 1 { vec![c] } else { (1..=c).collect() };
        for &j in &js {
            // The stack bit is "MORE ticks of the stack follow this one" (this is NOT the
            // settled tick). It is `1` for j < c. It is `0` on the last tick (j == c) and on a
            // normal tick. It looks ahead to "is the next tick a continuation". So generation
            // learns of a stack at its FIRST tick: the clock advances there, then holds to the
            // end of the stack. The `0` of a lane marks it as settled, so the lane can freeze.
            let stack_bit = j < c;
            let applied_instr = instr_changed && j >= 1;
            let applied_finger_count = j.saturating_sub(instr_offset);
            let applied_set: std::collections::HashSet<usize> = ordered_fingers
                [0..applied_finger_count]
                .iter()
                .copied()
                .collect();

            // the applied slots: a changed and applied finger (or an unchanged finger) takes its
            // cur key. The other fingers keep their key of the previous musical step.
            let mut slots = vec![0usize; fingers];
            for f in 0..fingers {
                slots[f] = if !changed_f[f] || applied_set.contains(&f) {
                    cur_slots[f]
                } else {
                    prev_slots[f]
                };
            }
            // the held key update: a finger that holds a real key sets its last struck key.
            for f in 0..fingers {
                if slots[f] != 0 {
                    held[f] = slots[f];
                }
            }

            // rebuild the tick from the applied slots and the restrikes. The rebuild does not
            // depend on the finger order. Under MovingHand, a settled tick holds a distinct key
            // on each finger. But an intermediate stack tick may put two fingers on one key for
            // a moment, during a register re-rank. The note_on rebuild below folds the
            // duplicates into one note-on (see the collision test in tests.rs).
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
                    // a restrike shows only where finger `f` is at its CUR state (applied or
                    // unchanged) and strikes its held key again at this musical step.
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
    /// Creates an empty [`SingleTickNotes`]:
    ///
    /// - no key is on or off,
    /// - the instrument is none.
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
                "The instrument width {} is not greater than {}.",
                self.instrument.len(),
                instrument.0 + 1
            );
            self.instrument[instrument.0 + 1] = 1.;
        } else {
            assert!(!self.instrument.is_empty());
            self.instrument[0] = 1.;
        }
    }

    /// The instrument of the one-hot [`Self::instrument`], or `None` for the no-instrument
    /// class. It panics when the one-hot has no class set.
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

    /// Clears each key of [`Self::note_on`] and [`Self::note_off_after`], and sets their rest
    /// sentinels. It also clears the finger slots, the held keys and the stack bit.
    pub fn clear_notes(mut self) -> Self {
        self.note_on.fill(0.);
        self.note_off_after.fill(0.);
        self.note_on[0] = 1.;
        self.note_off_after[0] = 1.;
        // the precomputed finger slots refer to the cleared notes. Drop them, so that
        // `to_tensor` encodes this all-rest tick again from the start.
        self.note_on_finger_slots = None;
        self.note_on_finger_held = None;
        self.stack_bit = false;
        self
    }

    /// Whether the tick has no key (on or off) and has the "no-instrument" class.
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

    /// Whether this tick carries any note: a note-on or a note-off-after key. It ignores the
    /// instrument, which each tick holds. The negation is "note-silent": a tick that gives
    /// only `rest` to the note output heads. The grid reads it to find the lane ticks that
    /// bear a note. The trainer skips a song when no lane tick of its grid bears a note.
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
    /// instrument). It ignores the precomputed finger slots. A held note or a sustained rest
    /// keeps identical content across ticks, so this is the signal for a hold. Its negation
    /// marks a **changed tick** (an onset, a release or an instrument change), where the
    /// prediction carries new information.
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
    /// The note-on multi-hot becomes one block for each finger (see
    /// [`IoConfig::note_on_fingers`]). The **restrike** segment is one sigmoid bit for each
    /// note-on finger. The bit is set if and only if the key of that finger has a
    /// note-off-after at this tick. That is a restrike: an off at the same time as the on.
    /// The instrument becomes the group and member one-hots. A real note end carries no io
    /// bit: the render finds it from the falling edge of the note-on.
    pub fn to_tensor(&self, device: &Device, config: &IoConfig, drum_lane: bool) -> Tensor<1> {
        let mut tensor = vec![0.; config.io_dim()];
        self.write_io(&mut tensor, config, drum_lane);
        Tensor::from_floats(tensor.as_slice(), device)
    }

    /// The body of [`Self::to_tensor`]. It writes the io of one lane tick directly into a
    /// **host** buffer of exactly [`IoConfig::io_dim`] floats, which must be all zero on entry.
    ///
    /// The grid builds a whole training window (`ticks × 16 lanes × io_dim`) as one host
    /// buffer, and uploads it once. It does not allocate a device tensor for each lane tick,
    /// which costs `ticks × 16` tiny transfers for each window. The layout and the values are
    /// the same. `to_tensor` is this function plus the upload.
    ///
    /// `drum_lane` selects the key coordinates of the block of a finger. `false` writes the
    /// melodic `pitch class × octave` pair. `true` writes one flat
    /// [`DRUM_KEYS`](crate::song::instruments::DRUM_KEYS) slot. It is the identity of the lane
    /// (channel 9), which is also the only input that the parse path uses to decide drum-ness.
    pub fn write_io(&self, tensor: &mut [f32], config: &IoConfig, drum_lane: bool) {
        self.write_io_with(tensor, config, drum_lane, LaneTickOverlay::of(self));
    }

    /// [`Self::write_io`], with the **grid-level** values from outside (see
    /// [`LaneTickOverlay`]). The grid gathers a lane tick from the expanded stream of its lane.
    /// But two questions belong to the *global* tick, not to the gathered lane tick. They are
    /// "is this lane the acting lane now" and "does this musical step continue". A waiting
    /// lane or a frozen lane shows a tick that named a change when it was current.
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
        // the note-on key of each finger. It is the precomputed finger slots if present, else
        // the pitch sort of this tick (a tick built outside the parse path). The note-on
        // blocks and the restrike bits both read from it, so they stay aligned by finger.
        let slots: Vec<usize> = match &self.note_on_finger_slots {
            Some(slots) => {
                assert_eq!(slots.len(), config.note_on_fingers);
                slots.clone()
            }
            None => sorted_finger_slots(&self.note_on, config.note_on_fingers),
        };
        // the note-on segment: one block for each finger, `[rest/note gate | pitch class |
        // octave | drum key]`. A finger either sounds (its coordinates are set, and the
        // note-gate column stays at 0) or rests (the note-gate column is set). `sounding`
        // records which. A drum key outside the vocabulary becomes a rest, so it must not keep
        // a restrike bit either.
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
            // The held keys (input only). A RESTING finger with a known last struck key writes
            // the coordinates of that key, and the rest sentinel stays set. The note-gate
            // column then reads `rest`, and the key columns read the held position. This is a
            // flat positional signal with little churn across rests and sounding keys.
            //
            // Before the first strike of the finger (`k == 0`), the coordinates stay
            // ALL-ZEROES: "position unknown" is no signal, not a uniform maximum entropy.
            // Uniform key bins perturb the model during silence and lower the instrument
            // accuracy. Only the stack expansion and the generation re-encode set held
            // keys. The key losses stay masked at a rest, so this signal has no supervision.
            if let Some(&k) = held.map(|h| &h[f])
                && k != 0
            {
                write_finger_key(block, k, config, drum_lane);
            }
        }
        skip += config.note_on_width();
        // the restrike segment: one sigmoid bit for each note-on finger. The bit is set if and
        // only if the key `k` of the finger has a note-off-after at this tick. `k` is a real
        // key, not the rest sentinel. Then the note of this finger strikes again *now*. A
        // resting finger stays 0.
        {
            let restrike = &mut tensor[skip..skip + config.restrike_width()];
            // …unless the lane tick is stale. A WAITING lane shows a tick of an earlier musical
            // step. A restrike is a pulse that belongs to the tick that names it (see
            // `LaneTickOverlay::waiting`).
            for (f, &k) in slots.iter().enumerate() {
                if !overlay.waiting && sounding[f] && self.note_off_after[k] != 0. {
                    restrike[f] = 1.;
                }
            }
        }
        skip += config.restrike_width();
        // instrument: the one-hot of the class space, mapped onto the group × member axes of
        // the io. `none` writes group 0 and leaves the member segment ALL-ZERO. There is no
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
        // stack bit: 1.0 if and only if more ticks of this musical step follow. One sigmoid
        // input feature and output head (see `IoConfig::stack_width`).
        tensor[skip] = if overlay.stack_bit { 1. } else { 0. };
        skip += config.stack_width();
        // acting: 1.0 if and only if THIS lane is the acting lane at this global tick. Across
        // the 16 lanes it is a one-hot. The loss reads it as one 17-way categorical (16 lanes
        // and "no lane acts"), so at most one lane can move at each tick.
        tensor[skip] = if overlay.acting { 1. } else { 0. };
        skip += config.acting_width();
        // change: the change slot that this lane changes, `[instrument | finger 0 .. finger
        // F-1]`. It is all-zero on a lane that does not act, as a `none` instrument group
        // leaves its member segment empty. The change loss is masked there.
        if overlay.acting && let Some(change) = self.change {
            let index = change.index();
            debug_assert!(index < config.change_bins());
            tensor[skip + index] = 1.;
        }
        skip += config.change_bins();
        assert_eq!(skip, config.io_dim());
    }

    /// The **sticky** note-on finger assignment of one position, one position at a time. It
    /// computes the note-on finger slots of this position from the class of each finger at the
    /// previous position (`prev_on`, `0` = rest). It stores them on `self`, and advances
    /// `prev_on` in place for the next position. The batch pass [`assign_sticky_fingers`]
    /// applies it down the musical steps of a channel. [`Self::to_tensor`] takes the restrike
    /// bits from these slots and `note_off_after`.
    pub fn assign_sticky_fingers_streaming(&mut self, prev_on: &mut Vec<usize>, config: &IoConfig) {
        let active_on = active_keys(&self.note_on);
        let slots_on = next_sticky_fingers(&active_on, prev_on, config.note_on_fingers);
        prev_on.clone_from(&slots_on);
        self.note_on_finger_slots = Some(slots_on);
    }
}

impl NoteSequenceConfig {
    /// The number of musical steps in one minute. See also
    /// [`Self::duration_per_musical_step`].
    pub fn musical_steps_per_minute(&self) -> f64 {
        // MIDI ticks per quarter note
        self.metrical_timing as f64
            // quarter notes per minute
            * self.tempo_bpm
            // MIDI ticks per musical step
            / self.quantization as f64
    }

    /// The duration of one musical step, rounded to whole microseconds. See also
    /// [`Self::musical_steps_per_minute`].
    pub fn duration_per_musical_step(&self) -> core::time::Duration {
        let musical_steps_per_minute = self.musical_steps_per_minute();
        core::time::Duration::from_micros((60_000_000. / musical_steps_per_minute).round() as u64)
    }
}

/// Parses `smf` into one [`NoteSequence`] for each of the 16 channels, with one
/// [`SingleTickNotes`] for each musical step.
///
/// Examples:
/// - A full 2/2 measure (4 quarter notes) in 960 TPQN at no quantization needs 960*4 = 3840
///   musical steps.
/// - A half 2/2 measure (2 quarter notes) in 960 TPQN at quantization=4 needs 960*2/4 = 480
///   musical steps.
/// - A quarter of a 2/2 measure (1 quarter note) in 960 TPQN at quantization=8 needs
///   960*1/8 = 120 musical steps.
///
/// The function merges the tracks, then reads each channel separately. It also assigns the
/// fingers of each channel with the layout that `io_config.finger_layout` selects.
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

    let mut merged_events = merge_events(smf);
    let last_abs_midi_tick = merged_events.last().unwrap().abs_midi_tick_after_delta;

    // quantize the events
    //
    // TODO: this can be wrong. Quantization can merge a note-off into a note-on. This may
    // break an "impulse" note-off (a short note-off between continuous note-ons). A fix may
    // need to reorder the notes during quantization.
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
        "Last MIDI tick: {last_abs_midi_tick}. Last musical step: {last_abs_musical_step}. \
         Expected quantized duration: {:.3}s.",
        expected_duration.as_secs_f64()
    );

    // filter for notes only, and get their duration
    let mut active_notes: HashMap<(u4, u7), usize> = HashMap::new();
    let mut note_messages: Vec<NoteEvent> = vec![];
    // each channel starts with "no instrument"
    let mut active_instruments: [Option<InstrumentIndex>; 16] = [None; 16];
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
                                // close the previous non-drum note before the new note starts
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
                            // a note on a channel with no instrument yet: set the first drum
                            // or non-drum program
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
                        InstrumentIndex::from_non_drum_program(program)
                    } else {
                        // drum channel
                        InstrumentIndex::from_drum_program(program)
                    };
                    active_instruments[channel_idx] = Some(instrument);
                }
                _ => {}
            }
        }
    }
    for ((ch, _k), _e) in active_notes {
        // only a drum note can stay open at the end of the song
        assert_eq!(ch, u4::new(9));
    }

    let mut channels_notes: [Vec<SingleTickNotes>; 16] = std::array::from_fn(|_i| {
        vec![SingleTickNotes::new(io_config); last_abs_musical_step.as_int() as usize + 2]
    });
    let mut first_instrument_musical_steps: [Option<(InstrumentIndex, usize)>; 16] = [None; 16];
    for note in note_messages {
        let duration = if note.channel == 9 {
            // a drum note always has a duration of at least 1
            note.duration.as_int().max(1) as usize
        } else {
            if note.duration == 0 {
                panic!("A melodic note has a zero duration.");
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
        assert_ne!(note.instrument, None, "The note event has no instrument.");
        let channel_idx = note.channel.as_int() as usize;
        let instrument = note.instrument.unwrap();
        if first_instrument_musical_steps[channel_idx].is_none() {
            // set the first instrument of the channel, if it is not set yet
            first_instrument_musical_steps[channel_idx] = Some((instrument, musical_step));
            // all musical steps of this channel get the instrument in advance
            for previous_note in notes[0..musical_step].iter_mut() {
                // TODO: consider a random delay of this early instrument set, uniform between 0
                // and `musical_step`. The model can then learn more about instrument changes
                // during the song.
                previous_note.set_instrument(Some(instrument));
            }
            for later_note in notes[musical_step..].iter_mut() {
                later_note.set_instrument(Some(instrument));
            }
        }
        let set_instrument = notes[musical_step].get_instrument();
        if set_instrument != Some(instrument) {
            // set this instrument on each musical step of this channel, to the end of the
            // song. A later instrument change replaces it again for the rest of the song.
            for later_note in notes[musical_step..].iter_mut() {
                later_note.set_instrument(Some(instrument));
            }
        }
    }

    // The instrument is an attribute of each musical step (set above). The stack expansion
    // of each lane ([`expand_lane`]) serializes its change as a stack event. So this function
    // inserts no null-and-instrument block across the channels. `ChannelsNotes` stays at the
    // resolution of the musical step, with the 16 channels aligned. `to_smf` (the render of
    // the settled ticks) and the grid read it.

    // The finger assignment, one channel at a time. It runs here, where the musical steps of
    // each channel are whole and contiguous. So a held note keeps its finger across the whole
    // channel, and thus across the later window boundaries. `IoConfig::finger_layout` selects
    // the layout. Both layouts give the `note_on_finger_slots` of each musical step, and the
    // restrike bit comes from them.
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

/// One event of the merged tracks, with its absolute time in MIDI ticks and in microseconds.
#[derive(Debug)]
pub struct MidiTickedEvent<'a> {
    /// The `midly` event. [`merge_events`] gives it a `delta` in MIDI ticks from the previous
    /// event that it read, kept or dropped. [`notes_sequence`] then writes the `delta` again,
    /// in musical steps.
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
    // get the next event of each track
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

    // subtract the earliest delta from each other track. Then the global MIDI tick advances
    // in sync for all tracks.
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
                // subtract the advance of the global MIDI tick from the delta of the next
                // event of each other track
                assert!(next_delta <= *jdelta);
                *jdelta -= next_delta;
            }
        }
    }
    // return the event with the earliest delta. The caller advances the global MIDI tick by
    // this delta.
    next
}

/// Merges the tracks of `smf` into one list of events, in time order. It keeps only the
/// note-on, note-off, program-change and tempo events. It panics on a file with timecode
/// timing.
pub fn merge_events<'a>(mut smf: Smf<'a>) -> Vec<MidiTickedEvent<'a>> {
    let mut current_tempo = u24::new(500_000); // assume a start at 120bpm, in us/qn
    // note: the first events of track 0 set the correct tempo, before any other event and at
    // a delta of zero
    let mut track_indexes = vec![0usize; smf.tracks.len()];

    let metrical_timing: f64 = match smf.header.timing {
        // MIDI ticks/qn
        midly::Timing::Metrical(metrical) => metrical.as_int() as f64, // 960
        midly::Timing::Timecode(_fps, _) => unimplemented!(),
    };
    let mut current_us_per_midi_tick: f64 = current_tempo.as_int() as f64 / metrical_timing;

    let mut global_midi_tick = u28::new(0); // global MIDI tick
    let mut global_us = 0f64; // global time, in microseconds
    let mut res = vec![]; // mapped values
    let mut ended_tracks = HashSet::new();
    while let Some((itrack, event)) = next_event(&mut track_indexes, &mut smf) {
        let delta = event.delta; // delta from the global MIDI tick
        let delta_us = delta.as_int() as f64 * current_us_per_midi_tick;
        global_midi_tick += delta; // global MIDI tick advances
        global_us += delta_us; // global microsecond accumulation advances

        if let midly::TrackEventKind::Meta(meta_message) = event.kind
            && let midly::MetaMessage::Tempo(tempo) = meta_message
        {
            current_tempo = tempo;
            current_us_per_midi_tick = current_tempo.as_int() as f64 / metrical_timing;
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
                    } => {}
                    MidiMessage::NoteOn {
                        key: _key,
                        vel: _vel,
                    } => {}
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

    res
}

#[cfg(test)]
mod tests;
