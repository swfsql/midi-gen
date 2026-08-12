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
fn family_tables_are_derived_consistently_from_the_program_list() {
    // Row lengths of NON_DRUM_PROGRAMS, as documented in its comment.
    assert_eq!(
        [7, 8, 8, 6, 7, 8, 8, 8, 7, 8, 5, 8, 8, 6, 8, 4],
        FAMILY_SIZES
    );
    assert_eq!(NON_DRUM_PROGRAMS.len(), FAMILY_SIZES.iter().sum::<usize>());
    assert_eq!(NON_DRUM_PROGRAMS.len(), FAMILY_OFFSETS[16]);
    // Each family's slice of the table really is that family.
    for (family, window) in FAMILY_OFFSETS.windows(2).enumerate() {
        for (offset, program) in NON_DRUM_PROGRAMS[window[0]..window[1]].iter().enumerate() {
            assert_eq!(
                family,
                (program / 8) as usize,
                "class {} sits in the wrong family slice",
                window[0] + offset
            );
        }
    }
    // The 18 × 8 = 144 cells split into: 121 classed cells + the `none` class, 15 cells
    // with no program behind them, and the 7 spare `none` cells whose member is ignored.
    let classed: usize = (0..INSTRUMENT_GROUP_BINS).map(group_members).sum();
    assert_eq!(NON_DRUM_PROGRAMS.len() + DRUM_PROGRAMS.len(), classed);
    let impossible: usize = (1..INSTRUMENT_GROUP_BINS)
        .map(|g| INSTRUMENT_MEMBER_BINS - group_members(g))
        .sum();
    assert_eq!(15, impossible);
    assert_eq!(
        INSTRUMENT_GROUP_BINS * INSTRUMENT_MEMBER_BINS,
        classed + impossible + INSTRUMENT_MEMBER_BINS
    );
    // 122 real io classes: the 121 programs plus no-instrument.
    assert_eq!(122, classed + 1);
}

#[test]
fn group_member_roundtrips_for_every_class_and_rejects_the_rest() {
    // Every real class survives class → (group, member) → class.
    for index in 0..NON_DRUM_PROGRAMS.len() + DRUM_PROGRAMS.len() {
        let idx = InstrumentIndex(index);
        let (group, member) = (idx.group(), idx.member());
        assert!(group != GROUP_NONE);
        assert!(
            member < group_members(group),
            "class {index} → ({group}, {member}) is out of its group"
        );
        assert_eq!(
            InstrumentPick::Instrument(idx),
            instrument_from_group_member(group, member)
        );
    }
    // Drums are one group; the melodic families are the other 16.
    assert_eq!(
        GROUP_DRUMS,
        InstrumentIndex(NON_DRUM_PROGRAMS.len()).group()
    );
    assert_eq!(1, InstrumentIndex(0).group()); // program 0 = Piano
    assert_eq!(0, InstrumentIndex(0).member());
    // Group 0 is the absence of a class, whatever member comes with it.
    for member in 0..INSTRUMENT_MEMBER_BINS {
        assert_eq!(
            InstrumentPick::NoInstrument,
            instrument_from_group_member(GROUP_NONE, member)
        );
    }
    // Every tail cell past a group's size is impossible — Synth Lead (group 11) has 5.
    assert_eq!(5, group_members(11));
    for member in 5..INSTRUMENT_MEMBER_BINS {
        assert_eq!(
            InstrumentPick::Impossible,
            instrument_from_group_member(11, member)
        );
    }
    // ... and so is any group past the axis.
    assert_eq!(
        InstrumentPick::Impossible,
        instrument_from_group_member(INSTRUMENT_GROUP_BINS, 0)
    );
}

#[test]
fn drum_key_vocabulary_roundtrips_and_rejects_unplayed_keys() {
    assert_eq!(65, DRUM_KEYS.len());
    assert_eq!(DRUM_KEYS.len(), DRUM_KEY_TO_INDEX.len());
    // Ascending and duplicate-free, so the slot order is the note order.
    assert!(DRUM_KEYS.windows(2).all(|w| w[0] < w[1]));
    assert_eq!((26, 108), (DRUM_KEYS[0], DRUM_KEYS[DRUM_KEYS.len() - 1]));
    for (slot, &key) in DRUM_KEYS.iter().enumerate() {
        assert_eq!(Some(slot), drum_key_index(key));
        assert_eq!(Some(key), drum_key(slot));
    }
    // 30 and 32 fall inside the span but the corpus never plays them: dropped, not
    // silently remapped onto a neighbour.
    assert_eq!(None, drum_key_index(30));
    assert_eq!(None, drum_key_index(32));
    assert_eq!(None, drum_key_index(0));
    assert_eq!(None, drum_key(DRUM_KEYS.len()));
}

#[test]
fn unknown_drum_program_falls_back_to_the_first_drum() {
    // 7 is not in DRUM_PROGRAMS ([0, 8, 24, 25, 32, 40, 48]); documented to map to
    // the first drum class (index == NON_DRUM_PROGRAMS.len()).
    let idx = InstrumentIndex::from_drum_program(u7::new(7));
    assert_eq!(NON_DRUM_PROGRAMS.len(), idx.0);
    assert!(idx.is_drum());
}
