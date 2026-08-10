use midly::num::*;
use std::collections::HashMap;
use std::sync::LazyLock;

/// Only 114 programs from the full non-drum program range (0..=127) are used.
///
/// Note that there are 16 instrument groups (full range):
/// - Piano: 0..=7
/// - Chromatic Percussion: 8..=15
/// - Organ: 16..=23
/// - Guitar: 24..=31
/// - Bass: 32..=39
/// - Strings: 40..=47
/// - Ensemble: 48..=55
/// - Brass: 56..=63
/// - Reed: 64..=71
/// - Pipe: 72..=79
/// - Synth Lead: 80..=87
/// - Synth Pad: 88..=95
/// - Synth Effects: 96..=103
/// - Ethnic: 104..=111
/// - Percursive: 112..=119
/// - Sound Effects: 120..=127
// the zero padding keeps the program numbers column-aligned per group row
#[allow(clippy::zero_prefixed_literal)]
pub const NON_DRUM_PROGRAMS: [u8; 114] = [
    000u8, 001, 002, 004, 005, 006, 007, // Piano
    008, 009, 010, 011, 012, 013, 014, 015, // Chromatic Percussion
    016, 017, 018, 019, 020, 021, 022, 023, // Organ
    024, 025, 026, 027, 028, 030, // Guitar
    032, 033, 035, 036, 037, 038, 039, // Bass
    040, 041, 042, 043, 044, 045, 046, 047, // Strings
    048, 049, 050, 051, 052, 053, 054, 055, // Ensemble
    056, 057, 058, 059, 060, 061, 062, 063, // Brass
    065, 066, 067, 068, 069, 070, 071, // Reed
    072, 073, 074, 075, 076, 077, 078, 079, // Pipe
    081, 082, 083, 086, 087, // Synth Lead
    088, 089, 090, 091, 092, 093, 094, 095, // Synth Pad
    096, 097, 098, 099, 100, 101, 102, 103, // Synth Effects
    104, 106, 107, 108, 110, 111, // Ethnic
    112, 113, 114, 115, 116, 117, 118, 119, // Percursive
    121, 122, 123, 127, // Sound Effects
];
/// Only 7 programs are used.
pub const DRUM_PROGRAMS: [u8; 7] = [0, 8, 24, 25, 32, 40, 48];
/// From 0~127 ([`NON_DRUM_PROGRAMS`]) to 0..=113.
///
/// `static`, not `const`: a `const` `LazyLock` is materialized fresh at every use site,
/// so every lookup would rebuild the map.
pub static NON_DRUM_PROGRAMS_TO_INSTRUMENT_INDEX: LazyLock<HashMap<u8, usize>> =
    LazyLock::new(|| {
        NON_DRUM_PROGRAMS
            .into_iter()
            .enumerate()
            .map(|(index, program)| (program, index))
            .collect()
    });
/// From 0~48 ([`DRUM_PROGRAMS`]) to 114..=120.
///
/// `static` for the same reason as [`NON_DRUM_PROGRAMS_TO_INSTRUMENT_INDEX`].
pub static DRUM_PROGRAMS_TO_INSTRUMENT_INDEX: LazyLock<HashMap<u8, usize>> = LazyLock::new(|| {
    DRUM_PROGRAMS
        .into_iter()
        .enumerate()
        .map(|(index, program)| (program, index + NON_DRUM_PROGRAMS.len()))
        .collect()
});

/// The drum lane, by MIDI convention — and, in this codebase, the *only* thing that makes
/// a lane drums.
///
/// `note_sequence`'s parse reads no bank select, so a kit declared via bank 128 on any
/// other channel parses as melodic; a `ProgramChange` here resolves through
/// [`InstrumentIndex::from_drum_program`] (unknown programs falling back to the first kit),
/// and a note-on with no preceding program change defaults to that same kit. Everything
/// downstream — the flat [`DRUM_KEYS`] block in the io row, the generation cleaner's
/// upgrade/reject rule — keys off this one index.
pub const DRUM_LANE: usize = 9;

/// Every note number channel 9 plays in the corpus — 65 of them, ascending, spanning
/// `26..=108`.
///
/// Drums are the one lane whose keys are **not** factored into pitch class × octave: a GM
/// percussion note number selects a *sound* (36 = kick, 38 = snare, 42 = closed hi-hat),
/// not a pitch, so neither coordinate carries structure there and lane 9 keeps a flat
/// softmax over this vocabulary instead (see [`crate::song::io::IoConfig`]).
///
/// Measured over the 415-file corpus under the parse path's own rules: drum-ness is
/// `channel == 9` and nothing else (no bank select is read — a kit declared via bank 128
/// on another channel parses as melodic), a note-on needs no preceding `ProgramChange`,
/// and a **zero-velocity note-on on ch 9 is a hit**, not a note-off. A key outside this
/// table is dropped at parse and ignored at cleaning — the same treatment an impossible
/// instrument cell gets (see [`InstrumentPick`]).
// the zero padding keeps the note numbers column-aligned
#[allow(clippy::zero_prefixed_literal)]
pub const DRUM_KEYS: [u8; 65] = [
    026, 027, 028, 029, 031, 033, 034, 035, 036, 037, //
    038, 039, 040, 041, 042, 043, 044, 045, 046, 047, //
    048, 049, 050, 051, 052, 053, 054, 055, 056, 057, //
    058, 059, 060, 061, 062, 063, 064, 065, 066, 067, //
    068, 069, 070, 071, 072, 073, 074, 075, 076, 077, //
    078, 079, 080, 081, 082, 083, 084, 085, 086, 087, //
    089, 090, 091, 096, 108,
];

/// From a raw MIDI note number to its [`DRUM_KEYS`] slot.
///
/// `static` for the same reason as [`NON_DRUM_PROGRAMS_TO_INSTRUMENT_INDEX`].
pub static DRUM_KEY_TO_INDEX: LazyLock<HashMap<u8, usize>> = LazyLock::new(|| {
    DRUM_KEYS
        .into_iter()
        .enumerate()
        .map(|(index, key)| (key, index))
        .collect()
});

/// Vocabulary slot of a raw MIDI note number; `None` when the corpus never plays it.
pub fn drum_key_index(key: u8) -> Option<usize> {
    DRUM_KEY_TO_INDEX.get(&key).copied()
}

/// Inverse of [`drum_key_index`].
pub fn drum_key(index: usize) -> Option<u8> {
    DRUM_KEYS.get(index).copied()
}

// ---------------------------------------------------------------------------
// The grouped instrument axes: group (18) × member (8)
// ---------------------------------------------------------------------------

/// The "no instrument" group. Its member axis is unused — the io row leaves the member
/// segment all-zero and the member loss is masked out there.
pub const GROUP_NONE: usize = 0;
/// The drum-kit group; its members index [`DRUM_PROGRAMS`].
pub const GROUP_DRUMS: usize = 17;
/// Group axis width: no-instrument + the 16 GM families + drums.
pub const INSTRUMENT_GROUP_BINS: usize = 18;
/// Member axis width — the largest group is a full 8-program GM family.
pub const INSTRUMENT_MEMBER_BINS: usize = 8;

/// How many *used* programs each GM family contributes: the row lengths of
/// [`NON_DRUM_PROGRAMS`] (Piano 7, Guitar 6, Synth Lead 5, Sound Effects 4, …). Derived
/// from the table itself, so the two can never drift.
pub const FAMILY_SIZES: [usize; 16] = {
    let mut sizes = [0usize; 16];
    let mut i = 0;
    while i < NON_DRUM_PROGRAMS.len() {
        sizes[(NON_DRUM_PROGRAMS[i] / 8) as usize] += 1;
        i += 1;
    }
    sizes
};

/// Prefix sums of [`FAMILY_SIZES`]: GM family `f` owns the class indices
/// `FAMILY_OFFSETS[f] .. FAMILY_OFFSETS[f + 1]` of [`NON_DRUM_PROGRAMS`]. Exact because
/// the table is ascending and grouped by family.
pub const FAMILY_OFFSETS: [usize; 17] = {
    let mut offsets = [0usize; 17];
    let mut f = 0;
    while f < 16 {
        offsets[f + 1] = offsets[f] + FAMILY_SIZES[f];
        f += 1;
    }
    offsets
};

/// How many members group `group` actually has.
///
/// The two axes span `18 × 8 = 144` cells: 122 real classes, **15 with no program behind
/// them** (14 melodic family tails + drum slot 7), and the 7 spare cells under
/// [`GROUP_NONE`], whose member axis is ignored outright. Every hole sits at a group's
/// tail, which makes `member >= group_members(group)` the whole validity test. The chained
/// learns to leave those cells empty (`P(member | group)` is conditioned on the group, so
/// "Synth Lead has no 6th member" is expressible); [`InstrumentPick::Impossible`] is the
/// safety net for a sampled stray.
pub const fn group_members(group: usize) -> usize {
    if group == GROUP_NONE {
        0
    } else if group == GROUP_DRUMS {
        DRUM_PROGRAMS.len()
    } else if group <= 16 {
        FAMILY_SIZES[group - 1]
    } else {
        0
    }
}

/// The outcome of resolving a decoded `(group, member)` pair — see
/// [`instrument_from_group_member`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstrumentPick {
    /// Group [`GROUP_NONE`]: the "no instrument" class.
    NoInstrument,
    /// A real class.
    Instrument(InstrumentIndex),
    /// A cell the axes can express but no program occupies (Synth Lead 5..7, Sound
    /// Effects 4..7, Guitar/Ethnic 6..7, Piano/Bass/Reed 7, drums 7). Ignored by the
    /// generation cleaner, which then holds whatever the channel already had.
    Impossible,
}

/// Resolve a `(group, member)` pair back to a class. Inverse of
/// [`InstrumentIndex::group`] / [`InstrumentIndex::member`] on the 122 real cells.
pub fn instrument_from_group_member(group: usize, member: usize) -> InstrumentPick {
    if group == GROUP_NONE {
        return InstrumentPick::NoInstrument;
    }
    if group >= INSTRUMENT_GROUP_BINS || member >= group_members(group) {
        return InstrumentPick::Impossible;
    }
    let index = if group == GROUP_DRUMS {
        NON_DRUM_PROGRAMS.len() + member
    } else {
        FAMILY_OFFSETS[group - 1] + member
    };
    InstrumentPick::Instrument(InstrumentIndex(index))
}

/// First 114 values (0..=113) are for non-drum instruments. Last 7 values (114..=120) for drum instruments.
///
/// Check [`NON_DRUM_PROGRAMS`] and [`DRUM_PROGRAMS`] for more info.
#[derive(
    Default,
    Clone,
    Copy,
    Debug,
    PartialOrd,
    PartialEq,
    Eq,
    Hash,
    serde::Deserialize,
    serde::Serialize,
)]
pub struct InstrumentIndex(pub usize);
impl InstrumentIndex {
    /// `non_drum_program` expected to be one of [`NON_DRUM_PROGRAMS`]. Panics on a missing value.
    ///
    /// From 0~127 (assuming bank 0) to 0..=113.
    pub fn from_non_drum_program(non_drum_program: u7) -> Self {
        let non_drum_program = non_drum_program.as_int();
        Self(
            NON_DRUM_PROGRAMS_TO_INSTRUMENT_INDEX
                .get(&non_drum_program)
                .cloned()
                .unwrap(),
        )
    }
    /// `drum_program` expected to be one of [`DRUM_PROGRAMS`]. Missing values are assumed to be the first drum.
    ///
    /// From 0~48 (assuming bank 128) to 114..=120.
    pub fn from_drum_program(drum_program: u7) -> Self {
        let drum_program = drum_program.as_int();
        Self(
            DRUM_PROGRAMS_TO_INSTRUMENT_INDEX
                .get(&drum_program)
                .cloned()
                .unwrap_or(NON_DRUM_PROGRAMS.len()),
        )
    }
    /// From 0..=113 to [`NON_DRUM_PROGRAMS`] (0~127, assuming bank 0).
    pub fn non_drum_program(&self) -> Option<u7> {
        assert_eq!(NON_DRUM_PROGRAMS.len(), 114);
        match self.0 {
            0..=113 => Some(u7::new(NON_DRUM_PROGRAMS[self.0])),
            114..=120 => None,
            _ => panic!(),
        }
    }
    /// From 114..=120 to [`DRUM_PROGRAMS`] (0~48, assuming bank 128).
    pub fn drum_program(&self) -> Option<u7> {
        assert_eq!(NON_DRUM_PROGRAMS.len(), 114);
        assert_eq!(DRUM_PROGRAMS.len(), 7);
        match self.0 {
            0..=113 => None,
            114..=120 => Some(u7::new(DRUM_PROGRAMS[self.0 - NON_DRUM_PROGRAMS.len()])),
            _ => panic!(),
        }
    }
    pub fn is_drum(&self) -> bool {
        self.drum_program().is_some()
    }

    /// This class's slot on the 18-way **group** axis: [`GROUP_DRUMS`] for a drum kit,
    /// else `1 + program / 8` (its GM family). [`GROUP_NONE`] belongs to the absence of a
    /// class and so has no `InstrumentIndex`.
    pub fn group(&self) -> usize {
        if self.is_drum() {
            GROUP_DRUMS
        } else {
            1 + (NON_DRUM_PROGRAMS[self.0] / 8) as usize
        }
    }

    /// This class's **member** slot: its dense position within its group's used-program
    /// list (`0..group_members(group)`), *not* the GM slot `program % 8` — the corpus
    /// skips 14 programs, and packing the survivors leaves every hole at a group's tail.
    pub fn member(&self) -> usize {
        if self.is_drum() {
            self.0 - NON_DRUM_PROGRAMS.len()
        } else {
            self.0 - FAMILY_OFFSETS[self.group() - 1]
        }
    }
}

#[cfg(test)]
mod tests;
