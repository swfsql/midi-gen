use midly::num::*;
use std::collections::HashMap;
use std::sync::LazyLock;

/// The instrument classes cover only these 114 programs of the full non-drum program range
/// (0..=127).
///
/// The full range has 16 GM families:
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
/// - Percussive: 112..=119
/// - Sound Effects: 120..=127
// The zero padding keeps the program numbers of each family row aligned in columns.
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
    112, 113, 114, 115, 116, 117, 118, 119, // Percussive
    121, 122, 123, 127, // Sound Effects
];
/// The instrument classes cover only these 7 drum programs.
pub const DRUM_PROGRAMS: [u8; 7] = [0, 8, 24, 25, 32, 40, 48];
/// The map from a program of [`NON_DRUM_PROGRAMS`] (in 0..=127) to its instrument index
/// (0..=113).
///
/// `static`, not `const`: the compiler makes a new `const` `LazyLock` at each use site.
/// Then each lookup would build the map again.
pub static NON_DRUM_PROGRAMS_TO_INSTRUMENT_INDEX: LazyLock<HashMap<u8, usize>> =
    LazyLock::new(|| {
        NON_DRUM_PROGRAMS
            .into_iter()
            .enumerate()
            .map(|(index, program)| (program, index))
            .collect()
    });
/// The map from a program of [`DRUM_PROGRAMS`] (in 0..=48) to its instrument index
/// (114..=120).
///
/// `static` for the same reason as [`NON_DRUM_PROGRAMS_TO_INSTRUMENT_INDEX`].
pub static DRUM_PROGRAMS_TO_INSTRUMENT_INDEX: LazyLock<HashMap<u8, usize>> = LazyLock::new(|| {
    DRUM_PROGRAMS
        .into_iter()
        .enumerate()
        .map(|(index, program)| (program, index + NON_DRUM_PROGRAMS.len()))
        .collect()
});

/// The drum lane, by MIDI convention. In this codebase, it is also the *only* thing that makes
/// a lane drums.
///
/// The parse of `note_sequence` reads no bank select. Thus a kit that bank 128 declares on
/// another channel parses as melodic. A `ProgramChange` on this lane resolves through
/// [`InstrumentIndex::from_drum_program`], and an unknown program gives the first kit. A
/// note-on with no program change before it also gives that kit. Each later stage uses this
/// one index: the flat [`DRUM_KEYS`] block in the io, and the instrument rule of the
/// generation decode (upgrade or refuse).
pub const DRUM_LANE: usize = 9;

/// Each note number that channel 9 plays in the corpus: 65 of them, in ascending order, from
/// 26 to 108.
///
/// The drum lane is the one lane whose keys are **not** factored into pitch class × octave. A
/// GM percussion note number selects a *sound* (36 = kick, 38 = snare, 42 = closed hi-hat), not
/// a pitch. Thus neither coordinate carries structure there. Lane 9 keeps a flat softmax over
/// this vocabulary instead (see [`crate::song::slice::SliceConfig`]).
///
/// The table comes from the 415-file corpus, under the rules of the parse:
///
/// - Drum-ness is `channel == 9` and nothing else. The parse reads no bank select, so a kit
///   that bank 128 declares on another channel parses as melodic.
/// - A note-on needs no `ProgramChange` before it.
/// - A **zero-velocity note-on on channel 9 is a hit**, not a note-off.
///
/// The parse drops a key outside this table, and the generation decode ignores it. An
/// impossible instrument cell gets the same treatment (see [`InstrumentPick`]).
// The zero padding keeps the note numbers aligned in columns.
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

/// The map from a raw MIDI note number to its index in [`DRUM_KEYS`].
///
/// `static` for the same reason as [`NON_DRUM_PROGRAMS_TO_INSTRUMENT_INDEX`].
pub static DRUM_KEY_TO_INDEX: LazyLock<HashMap<u8, usize>> = LazyLock::new(|| {
    DRUM_KEYS
        .into_iter()
        .enumerate()
        .map(|(index, key)| (key, index))
        .collect()
});

/// The index of a raw MIDI note number in [`DRUM_KEYS`]. It gives `None` when the corpus never
/// plays that note number.
pub fn drum_key_index(key: u8) -> Option<usize> {
    DRUM_KEY_TO_INDEX.get(&key).copied()
}

/// The inverse of [`drum_key_index`].
pub fn drum_key(index: usize) -> Option<u8> {
    DRUM_KEYS.get(index).copied()
}

// ---------------------------------------------------------------------------
// The grouped instrument axes: group (18) × member (8)
// ---------------------------------------------------------------------------

/// The "no instrument" group. It has no member: the io leaves the member segment all zero,
/// and the member loss masks it.
pub const GROUP_NONE: usize = 0;
/// The drum-kit group. Its members index [`DRUM_PROGRAMS`].
pub const GROUP_DRUMS: usize = 17;
/// The width of the group axis: no instrument, the 16 GM families and the drums.
pub const INSTRUMENT_GROUP_BINS: usize = 18;
/// The width of the member axis. The largest group is a full GM family of 8 programs.
pub const INSTRUMENT_MEMBER_BINS: usize = 8;

/// The number of non-drum instrument classes in [`NON_DRUM_PROGRAMS`].
pub const NUM_MELODIC_INSTRUMENTS: usize = NON_DRUM_PROGRAMS.len();

/// The number of General MIDI melodic instrument families.
pub const NUM_MELODIC_GROUPS: usize = 16;

/// The number of drum kit programs in [`DRUM_PROGRAMS`].
pub const NUM_DRUM_KITS: usize = DRUM_PROGRAMS.len();

/// The number of drum keys in [`DRUM_KEYS`].
pub const NUM_DRUM_KEYS: usize = DRUM_KEYS.len();

/// The General MIDI family (`0..16`) for each melodic instrument in [`NON_DRUM_PROGRAMS`].
pub const MELODIC_GROUPS: [usize; NUM_MELODIC_INSTRUMENTS] = {
    let mut groups = [0usize; NUM_MELODIC_INSTRUMENTS];
    let mut i = 0;
    while i < NUM_MELODIC_INSTRUMENTS {
        groups[i] = (NON_DRUM_PROGRAMS[i] / 8) as usize;
        i += 1;
    }
    groups
};

/// Resolve a MIDI program (`0..=127`) to its index in [`NON_DRUM_PROGRAMS`] (`0..114`).
///
/// If the program is absent from [`NON_DRUM_PROGRAMS`], this function returns the nearest
/// program in the same General MIDI family.
pub fn melodic_instrument_index(program: u8) -> usize {
    if let Some(&idx) = NON_DRUM_PROGRAMS_TO_INSTRUMENT_INDEX.get(&program) {
        return idx;
    }
    let family = (program / 8) as usize;
    let start = FAMILY_OFFSETS[family];
    let end = FAMILY_OFFSETS[family + 1];
    let mut best = start;
    let mut best_dist = u8::MAX;
    for (offset, &candidate) in NON_DRUM_PROGRAMS[start..end].iter().enumerate() {
        let dist = candidate.abs_diff(program);
        if dist < best_dist {
            best_dist = dist;
            best = start + offset;
        }
    }
    best
}

/// Resolve a MIDI drum program (`0..=127`) to its index in [`DRUM_PROGRAMS`] (`0..7`).
///
/// An unlisted program maps to kit `0`.
pub fn drum_kit_index(program: u8) -> usize {
    DRUM_PROGRAMS_TO_INSTRUMENT_INDEX
        .get(&program)
        .map(|&idx| idx - NON_DRUM_PROGRAMS.len())
        .unwrap_or(0)
}

/// The number of *used* programs in each GM family: the row lengths of [`NON_DRUM_PROGRAMS`]
/// (Piano 7, Guitar 6, Synth Lead 5, Sound Effects 4, …). The code derives it from the table,
/// so the two can never drift.
pub const FAMILY_SIZES: [usize; 16] = {
    let mut sizes = [0usize; 16];
    let mut i = 0;
    while i < NON_DRUM_PROGRAMS.len() {
        sizes[(NON_DRUM_PROGRAMS[i] / 8) as usize] += 1;
        i += 1;
    }
    sizes
};

/// The prefix sums of [`FAMILY_SIZES`]. GM family `f` owns the class indices
/// `FAMILY_OFFSETS[f] .. FAMILY_OFFSETS[f + 1]` of [`NON_DRUM_PROGRAMS`]. This is exact,
/// because the table is ascending and grouped by family.
pub const FAMILY_OFFSETS: [usize; 17] = {
    let mut offsets = [0usize; 17];
    let mut f = 0;
    while f < 16 {
        offsets[f + 1] = offsets[f] + FAMILY_SIZES[f];
        f += 1;
    }
    offsets
};

/// The number of members that group `group` has.
///
/// The two axes span `18 × 8 = 144` cells:
///
/// - 122 real classes,
/// - **15 cells with no program behind them** (14 melodic family tails and drum member 7),
/// - the 7 spare cells under [`GROUP_NONE`], whose member axis has no use.
///
/// Each hole sits at the tail of a group. Thus `member >= group_members(group)` is the whole
/// validity test. The chained head learns to leave those cells empty. `P(member | group)` is
/// conditional on the group, so it can express "Synth Lead has no 6th member".
/// [`InstrumentPick::Impossible`] is the safety net for a stray sample.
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

/// What a decoded `(group, member)` pair resolves to (see [`instrument_from_group_member`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstrumentPick {
    /// Group [`GROUP_NONE`]: the "no instrument" class.
    NoInstrument,
    /// A real class.
    Instrument(InstrumentIndex),
    /// A cell that the axes can express but that no program occupies (Synth Lead 5..7, Sound
    /// Effects 4..7, Guitar/Ethnic 6..7, Piano/Bass/Reed 7, drums 7). The generation decode
    /// ignores it and keeps the instrument that the lane already had.
    Impossible,
}

/// Resolves a `(group, member)` pair to a class. It is the inverse of
/// [`InstrumentIndex::group`] and [`InstrumentIndex::member`] on the 122 real cells.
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

/// The index of an instrument class. The first 114 values (0..=113) are the non-drum
/// instruments. The last 7 values (114..=120) are the drum instruments.
///
/// See [`NON_DRUM_PROGRAMS`] and [`DRUM_PROGRAMS`].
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
    /// From 0..=127 (with bank 0) to 0..=113. `non_drum_program` must be one of
    /// [`NON_DRUM_PROGRAMS`]. It panics on another value.
    pub fn from_non_drum_program(non_drum_program: u7) -> Self {
        let non_drum_program = non_drum_program.as_int();
        Self(
            NON_DRUM_PROGRAMS_TO_INSTRUMENT_INDEX
                .get(&non_drum_program)
                .cloned()
                .unwrap(),
        )
    }
    /// From 0..=48 (with bank 128) to 114..=120. `drum_program` should be one of
    /// [`DRUM_PROGRAMS`]. Another value gives the first drum kit.
    pub fn from_drum_program(drum_program: u7) -> Self {
        let drum_program = drum_program.as_int();
        Self(
            DRUM_PROGRAMS_TO_INSTRUMENT_INDEX
                .get(&drum_program)
                .cloned()
                .unwrap_or(NON_DRUM_PROGRAMS.len()),
        )
    }
    /// From 0..=113 to [`NON_DRUM_PROGRAMS`] (0..=127, with bank 0). A drum index gives `None`.
    pub fn non_drum_program(&self) -> Option<u7> {
        assert_eq!(NON_DRUM_PROGRAMS.len(), 114);
        match self.0 {
            0..=113 => Some(u7::new(NON_DRUM_PROGRAMS[self.0])),
            114..=120 => None,
            _ => panic!(),
        }
    }
    /// From 114..=120 to [`DRUM_PROGRAMS`] (0..=48, with bank 128). A non-drum index gives
    /// `None`.
    pub fn drum_program(&self) -> Option<u7> {
        assert_eq!(NON_DRUM_PROGRAMS.len(), 114);
        assert_eq!(DRUM_PROGRAMS.len(), 7);
        match self.0 {
            0..=113 => None,
            114..=120 => Some(u7::new(DRUM_PROGRAMS[self.0 - NON_DRUM_PROGRAMS.len()])),
            _ => panic!(),
        }
    }
    /// Whether this class is a drum kit (an index in 114..=120).
    pub fn is_drum(&self) -> bool {
        self.drum_program().is_some()
    }

    /// The position of this class on the 18-way **group** axis: [`GROUP_DRUMS`] for a drum
    /// kit, else `1 + program / 8` (its GM family). [`GROUP_NONE`] means that there is no
    /// class, so it has no `InstrumentIndex`.
    pub fn group(&self) -> usize {
        if self.is_drum() {
            GROUP_DRUMS
        } else {
            1 + (NON_DRUM_PROGRAMS[self.0] / 8) as usize
        }
    }

    /// The **member** of this class: its dense position in the list of the used programs of
    /// its group (`0..group_members(group)`). It is *not* the GM position `program % 8`. The
    /// corpus skips 14 programs. The other programs pack densely, so each hole is at the tail
    /// of a group.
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
