//! Tests for the loss-hunting sampler's in-memory core.
//!
//! [`LaneHunter::new`] reads the corpus + persisted catalog off disk; everything else operates
//! on the already-loaded songs. The [`LaneHunter::from_songs`] split lets these tests build a
//! hunter from a hand-made in-memory `Smf` (no filesystem) and pin the sampler logic:
//! `discover_one` catalogs only note-bearing lanes, and `weighted_pick` biases selection by
//! `(score + floor)^beta` — with a near-zero-score lane essentially never drawn against a
//! high-score one.

use super::*;
use crate::auto_encoder::data::FingerLayout;
use midly::num::*;
use midly::{Format, Header, MetaMessage, MidiMessage, Timing, TrackEvent, TrackEventKind};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const TPQN: u16 = 960;

fn ev(delta: u32, kind: TrackEventKind<'static>) -> TrackEvent<'static> {
    TrackEvent {
        delta: u28::new(delta),
        kind,
    }
}
fn note(ch: u8, key: u8, on: bool) -> TrackEventKind<'static> {
    TrackEventKind::Midi {
        channel: u4::new(ch),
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

/// A one-track song sounding a note on each of `channels` (nothing elsewhere), as a resident
/// [`SongEntry`] keyed by the hash of `filename`.
fn song_entry(filename: &str, channels: &[u8]) -> (SongEntry, u64) {
    let mut track = vec![ev(
        0,
        TrackEventKind::Meta(MetaMessage::Tempo(u24::new(500_000))),
    )];
    for &ch in channels {
        // each channel sounds a register-spread note (on, then off a step later).
        track.push(ev(0, note(ch, 60 + ch, true)));
        track.push(ev(192, note(ch, 60 + ch, false)));
    }
    track.push(ev(0, TrackEventKind::Meta(MetaMessage::EndOfTrack)));
    let smf = Smf {
        header: Header::new(Format::Parallel, Timing::Metrical(u15::new(TPQN))),
        tracks: vec![track],
    };
    let song_id = LaneId::song_hash(filename);
    (
        SongEntry {
            song_id,
            smf: smf.make_static(),
        },
        song_id,
    )
}

/// `patch_dim = 1` so even a short lane yields ≥1 patch (else `lane_has_any_note` sees none).
fn outer() -> OuterConfig {
    OuterConfig::new()
        .with_note_on_fingers(2)
        .with_finger_layout(FingerLayout::MovingHand)
        .with_patch_dim(1)
}

/// Cold hunter (no persisted catalog) over the given resident songs, with the greedy-ish
/// sampler knobs the tests reason about (no exploration, no recency/unknown bonuses
/// unless `recency_rate` is set — its unit is score per full lane-corpus epoch).
fn hunter_with_recency(songs: Vec<SongEntry>, ids: Vec<u64>, recency_rate: f32) -> LaneHunter {
    let song_id_to_idx = ids.into_iter().enumerate().map(|(i, id)| (id, i)).collect();
    LaneHunter::from_songs(
        songs,
        song_id_to_idx,
        NoteSequenceConfig::new(),
        outer(),
        0.0, // explore_eps
        4.0, // score_beta
        0.0, // starvation_floor
        recency_rate,
        0.0, // unknown_weight
        4,   // cache_cap
        None,
    )
}

fn hunter(songs: Vec<SongEntry>, ids: Vec<u64>) -> LaneHunter {
    hunter_with_recency(songs, ids, 0.0)
}

#[test]
fn discover_one_catalogs_only_note_bearing_lanes() {
    let (entry, id) = song_entry("a.mid", &[0, 2]);
    let mut h = hunter(vec![entry], vec![id]);
    assert!(h.catalog.is_empty()); // cold: nothing catalogued until discovery
    h.discover_one();

    // exactly the two played channels are catalogued; the silent channels are skipped.
    assert_eq!(2, h.catalog.len());
    assert!(h.catalog.contains_key(&LaneId {
        song: id,
        channel: 0
    }));
    assert!(h.catalog.contains_key(&LaneId {
        song: id,
        channel: 2
    }));
    assert!(!h.catalog.contains_key(&LaneId {
        song: id,
        channel: 1
    }));
}

#[test]
fn weighted_pick_always_returns_a_catalogued_lane() {
    let (entry, id) = song_entry("a.mid", &[0, 3]);
    let mut h = hunter(vec![entry], vec![id]);
    h.discover_one();

    let scores = LaneScores::default(); // unscored ⇒ optimistic/uniform weights
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    for _ in 0..50 {
        let picked = h.weighted_pick(&scores, 0, &mut rng);
        assert!(h.catalog.contains_key(&picked));
    }
}

#[test]
fn weighted_pick_strongly_prefers_the_higher_scored_lane() {
    let (entry, id) = song_entry("a.mid", &[0, 1]);
    let mut h = hunter(vec![entry], vec![id]);
    h.discover_one();

    let low = LaneId {
        song: id,
        channel: 0,
    };
    let high = LaneId {
        song: id,
        channel: 1,
    };
    let mut scores = LaneScores::default();
    // score = mean_loss · max_iters: lane 0 fully-learned (≈0), lane 1 high-loss.
    scores.record(low, 0.0, 1, 1, 0);
    scores.record(high, 100.0, 1, 1, 0);

    // weight = (score + floor)^beta with floor 0, beta 4 ⇒ ratio ≈ (100^4)/(1e-6^4): the
    // high-loss lane wins every draw.
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    for _ in 0..50 {
        assert_eq!(high, h.weighted_pick(&scores, 0, &mut rng));
    }
}

#[test]
fn per_lane_recency_rate_divides_by_the_catalog_size() {
    let (entry, id) = song_entry("a.mid", &[0, 1]);
    let mut h = hunter_with_recency(vec![entry], vec![id], 0.5);
    h.discover_one(); // catalogs the 2 note-bearing lanes

    // Configured 0.5 per full lane-corpus epoch over a 2-lane catalog ⇒ 0.25 per lane
    // trained: after both lanes are trained once (clock += 2), an unvisited lane's
    // staleness bonus is 2 × 0.25 = the configured 0.5.
    assert_eq!(0.25, h.per_lane_recency_rate());
}

#[test]
fn weighted_pick_revives_the_staler_of_two_learned_lanes() {
    let (entry, id) = song_entry("a.mid", &[0, 1]);
    let mut h = hunter_with_recency(vec![entry], vec![id], 1.0);
    h.discover_one();

    let stale = LaneId {
        song: id,
        channel: 0,
    };
    let fresh = LaneId {
        song: id,
        channel: 1,
    };
    let mut scores = LaneScores::default();
    // Both fully learned (score 0); `stale` last visited at clock 0, `fresh` at clock 2.
    scores.record(stale, 0.0, 1, 1, 0);
    scores.record(fresh, 0.0, 1, 1, 2);

    // At clock 2 (= one full 2-lane corpus epoch since `stale`'s visit): stale's bonus is
    // the full configured rate 1.0 (age 2 × per-lane 0.5) vs fresh's 0 ⇒ weights 1^4 vs
    // (1e-6)^4 — the stale lane wins every draw.
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    for _ in 0..50 {
        assert_eq!(stale, h.weighted_pick(&scores, 2, &mut rng));
    }
}
