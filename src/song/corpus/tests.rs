use super::*;
use crate::song::instruments::NON_DRUM_PROGRAMS;
use midly::num::*;
use midly::{Format, Header, MetaMessage, MidiMessage, Timing, TrackEvent, TrackEventKind};

const TPQN: u16 = 960;

fn ev(delta: u32, kind: TrackEventKind<'static>) -> TrackEvent<'static> {
    TrackEvent {
        delta: u28::new(delta),
        kind,
    }
}

fn note(ch: usize, key: u8, on: bool) -> TrackEventKind<'static> {
    TrackEventKind::Midi {
        channel: u4::new(ch as u8),
        message: if on {
            MidiMessage::NoteOn {
                key: u7::new(key),
                vel: u7::new(64),
            }
        } else {
            MidiMessage::NoteOff {
                key: u7::new(key),
                vel: u7::new(0),
            }
        },
    }
}

/// Position of a non-drum channel among the 15 that get reordered.
fn non_drum_rank(ch: usize) -> usize {
    if ch < DRUM_LANE { ch } else { ch - 1 }
}

/// The MIDI key channel `ch` plays — unique per channel, so a lane's key names the source
/// channel that landed in it. Lane 9 plays 36 (kick), a real `DRUM_KEYS` entry, so it
/// survives the drum vocabulary lookup.
fn channel_key(ch: usize) -> u8 {
    if ch == DRUM_LANE { 36 } else { 40 + ch as u8 }
}

/// Program for a non-drum channel, chosen so instrument indices **descend** in channel
/// order: [`LaneOrder::Sorted`] then has to fully reverse the source order, where an
/// already-sorted corpus would let an identity permutation pass the test.
fn channel_program(ch: usize) -> u8 {
    NON_DRUM_PROGRAMS[14 - non_drum_rank(ch)]
}

/// All 16 channels sounding one uniquely-keyed note each, with descending programs.
fn sixteen_lane_song() -> Smf<'static> {
    let mut track = vec![ev(
        0,
        TrackEventKind::Meta(MetaMessage::Tempo(u24::new(500_000))),
    )];
    for ch in 0..16 {
        if ch != DRUM_LANE {
            track.push(ev(
                0,
                TrackEventKind::Midi {
                    channel: u4::new(ch as u8),
                    message: MidiMessage::ProgramChange {
                        program: u7::new(channel_program(ch)),
                    },
                },
            ));
        }
        track.push(ev(0, note(ch, channel_key(ch), true)));
    }
    for ch in 0..16 {
        // the whole chord sounds for one quantized step, then releases together
        track.push(ev(
            if ch == 0 { 192 } else { 0 },
            note(ch, channel_key(ch), false),
        ));
    }
    track.push(ev(0, TrackEventKind::Meta(MetaMessage::EndOfTrack)));
    Smf {
        header: Header::new(Format::Parallel, Timing::Metrical(u15::new(TPQN))),
        tracks: vec![track],
    }
}

/// The first MIDI key a parsed lane plays, or `None` if it is silent.
fn lane_key(lane: &NoteSequence) -> Option<u8> {
    lane.notes.iter().find_map(|t| {
        t.note_on
            .iter()
            .enumerate()
            .skip(1) // index 0 is the rest sentinel
            .find(|(_, v)| **v == 1.)
            .map(|(i, _)| (i - 1) as u8)
    })
}

/// Which source channel ended up in each of the 16 lane slots, read back off the unique
/// per-channel keys of [`sixteen_lane_song`].
fn placement(channels_notes: &ChannelsNotes) -> Vec<usize> {
    channels_notes
        .channels
        .iter()
        .map(|lane| {
            let key = lane_key(lane).expect("every lane of this song sounds");
            if key == channel_key(DRUM_LANE) {
                DRUM_LANE
            } else {
                (key - 40) as usize
            }
        })
        .collect()
}

fn parsed(lane_order: LaneOrder, rng: &mut ChaCha8Rng) -> ChannelsNotes {
    smf_to_channels_notes(
        sixteen_lane_song(),
        &NoteSequenceConfig::new(),
        &IoConfig::new(),
        lane_order,
        rng,
    )
}

#[test]
fn source_lane_order_keeps_the_midi_channel_numbering() {
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    assert_eq!(
        (0..16).collect::<Vec<_>>(),
        placement(&parsed(LaneOrder::Source, &mut rng))
    );
}

#[test]
fn sorted_lane_order_ranks_by_program_around_the_pinned_drum_lane() {
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    // programs descend in channel order, so the 15 non-drum lanes come back reversed:
    // slots 0..=8 take the 9 highest channels, slots 10..=15 the rest, drums stay at 9.
    assert_eq!(
        vec![15, 14, 13, 12, 11, 10, 8, 7, 6, DRUM_LANE, 5, 4, 3, 2, 1, 0],
        placement(&parsed(LaneOrder::Sorted, &mut rng))
    );
}

/// The invariant the whole layout rests on: whatever the permutation, the drum lane is
/// still the lane the row writer, the loss's drum mask, the sampler and both MIDI emitters
/// address by index. The pre-AR shuffle pinned it with `find(..).0` — the tuple's stored
/// original channel, always 9 — so its `swap(9, 9)` was a no-op and drums moved freely.
#[test]
fn random_lane_order_always_pins_the_drum_lane() {
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    for _ in 0..64 {
        let got = placement(&parsed(LaneOrder::Random, &mut rng));
        assert_eq!(DRUM_LANE, got[DRUM_LANE], "drums left lane 9: {got:?}");
        // and the permutation is a bijection — no channel duplicated or dropped
        let mut sorted = got.clone();
        sorted.sort_unstable();
        assert_eq!(
            (0..16).collect::<Vec<_>>(),
            sorted,
            "not a permutation: {got:?}"
        );
    }
}

#[test]
fn random_lane_order_redraws_the_melodic_lanes_each_parse() {
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let draws: Vec<Vec<usize>> = (0..64)
        .map(|_| placement(&parsed(LaneOrder::Random, &mut rng)))
        .collect();
    let identity: Vec<usize> = (0..16).collect();
    assert!(
        draws.iter().any(|d| *d != identity),
        "every draw came back in source order"
    );
    // every non-drum slot must be reachable by more than one channel, or the "permutation"
    // is only shuffling a subset of the lanes
    for slot in (0..16).filter(|&s| s != DRUM_LANE) {
        let distinct: std::collections::BTreeSet<usize> = draws.iter().map(|d| d[slot]).collect();
        assert!(
            distinct.len() > 1,
            "lane slot {slot} only ever held channel {distinct:?}"
        );
    }
}
