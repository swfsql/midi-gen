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
}

#[cfg(test)]
mod tests;
