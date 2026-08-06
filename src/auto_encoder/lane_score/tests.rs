//! Tests for the per-lane loss tracker and lane catalog.
//!
//! Pure bookkeeping (no tensors): the `score = mean_loss × max_iters` rule, the
//! training-vs-sweep visit distinction, the sampler-time `effective_score` bonuses,
//! nearest-rank percentiles, and — most importantly — the CSV save/load round-trip,
//! since that persistence is what makes the RAM-leak restart loop lossless.

use super::*;

fn id(song: u64, channel: u8) -> LaneId {
    LaneId { song, channel }
}

/// A unique temp path per test (parallel-safe) that is removed on drop.
struct TmpCsv(std::path::PathBuf);
impl TmpCsv {
    fn new(tag: &str) -> Self {
        // tag is unique per test and the pid disambiguates parallel test binaries.
        let p = std::env::temp_dir().join(format!("midi_gen_{tag}_{}.csv", std::process::id()));
        TmpCsv(p)
    }
    fn path(&self) -> &std::path::Path {
        &self.0
    }
}
impl Drop for TmpCsv {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn song_hash_is_deterministic_and_distinguishes_names() {
    assert_eq!(LaneId::song_hash("a.mid"), LaneId::song_hash("a.mid"));
    assert_ne!(LaneId::song_hash("a.mid"), LaneId::song_hash("b.mid"));
}

#[test]
fn record_sets_score_unreached_and_counts_visits() {
    let mut s = LaneScores::default();
    let l = id(1, 2);
    s.record(l, 2.0, 10, 7, 100);
    // score = mean_loss × max_iters; unreached = max_iters − reached.
    assert_eq!(Some(20.0), s.score(&l));
    assert_eq!(7, s.training_reached(&l, 10));
    assert_eq!(1, s.len());

    // a second training visit refreshes and bumps the visit count (frontier now full).
    s.record(l, 1.0, 10, 10, 250);
    assert_eq!(Some(10.0), s.score(&l));
    assert_eq!(10, s.training_reached(&l, 10));
}

#[test]
fn record_sweep_updates_score_but_is_not_a_training_visit() {
    let mut s = LaneScores::default();
    let l = id(3, 0);
    s.record_sweep(l, 4.0, 5, 900);
    assert_eq!(Some(20.0), s.score(&l));
    // sweep never sets visits>0, so training_reached reads 0 (never trained).
    assert_eq!(0, s.training_reached(&l, 5));
}

#[test]
fn effective_score_adds_recency_and_unknown_bonuses() {
    let mut s = LaneScores::default();
    let l = id(7, 1);
    s.record(l, 2.0, 10, 7, 100); // score 20, unreached 3, last_seen 100
    // score + recency_rate·age + unknown_weight·unreached = 20 + 0.5·100 + 2·3 = 76.
    let eff = s.effective_score(&l, 200, 0.5, 2.0).unwrap();
    assert!((eff - 76.0).abs() < 1e-4);
    // an unseen lane has no effective score.
    assert_eq!(None, s.effective_score(&id(0, 0), 200, 0.5, 2.0));
}

#[test]
fn aggregates_over_all_lanes() {
    let mut s = LaneScores::default();
    s.record(id(1, 0), 1.0, 1, 1, 0); // score 1
    s.record(id(1, 1), 3.0, 1, 1, 0); // score 3
    assert_eq!(3.0, s.max_score());
    assert!((s.mean_loss() - 2.0).abs() < 1e-6); // (1+3)/2
    assert!((s.mean_score() - 2.0).abs() < 1e-6);
    assert_eq!(2, s.len());
    assert!(!s.is_empty());
}

#[test]
fn percentiles_are_nearest_rank() {
    let mut s = LaneScores::default();
    for (i, loss) in [1.0, 2.0, 3.0, 4.0, 5.0].into_iter().enumerate() {
        s.record(id(0, i as u8), loss, 1, 1, 0); // score == loss (max_iters 1)
    }
    // nearest-rank: idx = round((n−1)·q). q=0→v[0], q=0.5→v[2], q=1→v[4].
    assert_eq!(
        vec![1.0, 3.0, 5.0],
        s.mean_loss_percentiles(&[0.0, 0.5, 1.0])
    );
    assert_eq!(vec![1.0, 3.0, 5.0], s.score_percentiles(&[0.0, 0.5, 1.0]));

    // empty tracker → all NaN.
    let empty = LaneScores::default();
    assert!(empty.mean_loss_percentiles(&[0.5])[0].is_nan());
}

#[test]
fn lane_scores_csv_roundtrips() {
    let tmp = TmpCsv::new("lane_scores");
    let mut s = LaneScores::default();
    let l = id(42, 5);
    s.record(l, 2.5, 8, 6, 300); // score 20, unreached 2, last_seen 300
    let mut names = std::collections::HashMap::new();
    names.insert(42u64, "song42.mid".to_string());
    s.merge_names(&names);
    s.save(tmp.path()).unwrap();

    let loaded = LaneScores::load(tmp.path());
    assert_eq!(1, loaded.len());
    assert_eq!(Some(20.0), loaded.score(&l));
    assert_eq!(6, loaded.training_reached(&l, 8)); // visits survived (>0)
    // last_seen_step survived: effective_score with age 0 equals the raw score.
    assert!((loaded.effective_score(&l, 300, 1.0, 0.0).unwrap() - 20.0).abs() < 1e-4);
    // unreached survived: unknown bonus of weight 1 adds exactly 2.
    assert!((loaded.effective_score(&l, 300, 0.0, 1.0).unwrap() - 22.0).abs() < 1e-4);
}

#[test]
fn lane_scores_load_missing_file_is_empty() {
    let loaded = LaneScores::load(std::path::Path::new("/nonexistent/midi_gen_no_such.csv"));
    assert!(loaded.is_empty());
}

#[test]
fn lane_catalog_tracks_and_measures_frontier() {
    let mut cat = LaneCatalog::default();
    let a = id(1, 0);
    let b = id(1, 1);
    cat.insert(a, 10, "s.mid");
    cat.insert(b, 4, "s.mid");
    assert!(cat.contains(&a));
    assert_eq!(2, cat.len());
    // contains_song (the catalog-scan skip key) is true for a catalogued song's id and
    // false otherwise — so build_catalog re-parses only genuinely-unknown songs.
    assert!(cat.contains_song(1));
    assert!(!cat.contains_song(2));

    // cap 8 ⇒ max_iters(A)=min(10,8)=8, max_iters(B)=min(4,8)=4.
    let mut scores = LaneScores::default();
    scores.record(a, 1.0, 8, 8, 0); // A fully reached ⇒ 8/8 = 1.0
    // B never trained ⇒ 0/4 = 0.
    let (sum, count) = cat.frontier_sum(&scores, 8);
    assert_eq!(2, count);
    assert!((sum - 1.0).abs() < 1e-6); // (1.0 + 0.0)
}

#[test]
fn lane_catalog_csv_roundtrips() {
    let tmp = TmpCsv::new("lane_catalog");
    let mut cat = LaneCatalog::default();
    cat.insert(id(9, 3), 17, "nine.mid");
    cat.save(tmp.path()).unwrap();

    let loaded = LaneCatalog::load(tmp.path());
    assert_eq!(1, loaded.len());
    assert!(loaded.contains(&id(9, 3)));
    assert_eq!(Some(&"nine.mid".to_string()), loaded.names().get(&9));
}
