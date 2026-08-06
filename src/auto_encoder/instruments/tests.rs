//! Tests for the instrument program ↔ class-index tables.
//!
//! These are pure lookups (no tensors). The class index is what the AE's instrument
//! head predicts, so the program→index→program round-trip must be exact, the two
//! ranges (non-drum `0..=113`, drum `114..=120`) must stay disjoint, and the
//! documented fallbacks must hold — a silent off-by-one here would mis-render every
//! instrument.

use super::*;
use midly::num::u7;

#[test]
fn table_sizes_match_the_documented_counts() {
    assert_eq!(114, NON_DRUM_PROGRAMS.len());
    assert_eq!(7, DRUM_PROGRAMS.len());
    // The index maps must cover every entry (no duplicate programs collapsing rows).
    assert_eq!(114, NON_DRUM_PROGRAMS_TO_INSTRUMENT_INDEX.len());
    assert_eq!(7, DRUM_PROGRAMS_TO_INSTRUMENT_INDEX.len());
}

#[test]
fn non_drum_program_roundtrips_for_every_table_entry() {
    for (expected_index, &program) in NON_DRUM_PROGRAMS.iter().enumerate() {
        let idx = InstrumentIndex::from_non_drum_program(u7::new(program));
        assert_eq!(
            expected_index, idx.0,
            "program {program} mapped to a surprising index"
        );
        // 0..=113 is the non-drum range: not a drum, and it recovers its program.
        assert!(!idx.is_drum());
        assert_eq!(Some(u7::new(program)), idx.non_drum_program());
        assert_eq!(None, idx.drum_program());
    }
}

#[test]
fn drum_program_roundtrips_for_every_table_entry() {
    for (offset, &program) in DRUM_PROGRAMS.iter().enumerate() {
        let idx = InstrumentIndex::from_drum_program(u7::new(program));
        // drum indices are packed right after the 114 non-drum classes.
        assert_eq!(NON_DRUM_PROGRAMS.len() + offset, idx.0);
        assert!(idx.is_drum());
        assert_eq!(Some(u7::new(program)), idx.drum_program());
        assert_eq!(None, idx.non_drum_program());
    }
}

#[test]
fn non_drum_and_drum_index_ranges_are_disjoint() {
    let non_drum: std::collections::HashSet<usize> = NON_DRUM_PROGRAMS
        .iter()
        .map(|&p| InstrumentIndex::from_non_drum_program(u7::new(p)).0)
        .collect();
    let drum: std::collections::HashSet<usize> = DRUM_PROGRAMS
        .iter()
        .map(|&p| InstrumentIndex::from_drum_program(u7::new(p)).0)
        .collect();
    assert!(non_drum.is_disjoint(&drum));
    // Contiguous, gap-free 0..=120.
    let mut all: Vec<usize> = non_drum.union(&drum).copied().collect();
    all.sort_unstable();
    assert_eq!((0..=120).collect::<Vec<_>>(), all);
}

#[test]
fn unknown_drum_program_falls_back_to_the_first_drum() {
    // 7 is not in DRUM_PROGRAMS ([0, 8, 24, 25, 32, 40, 48]); documented to map to
    // the first drum class (index == NON_DRUM_PROGRAMS.len()).
    let idx = InstrumentIndex::from_drum_program(u7::new(7));
    assert_eq!(NON_DRUM_PROGRAMS.len(), idx.0);
    assert!(idx.is_drum());
}
