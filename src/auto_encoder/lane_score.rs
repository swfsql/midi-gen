//! Per-lane loss tracking for the auto-encoder's lane-by-lane training.
//!
//! A "lane" is one MIDI channel of one song — the AE's actual training unit (it
//! trains one lane at a time, batch dim = songs). This module keys a loss score
//! by a **canonical** `(song, channel)` identity ([`LaneId`]) so the same lane is
//! recognised across corpus passes, and reports the high percentiles of the
//! per-lane loss (the accuracy "floor" ↔ loss "ceiling").
//!
//! **Phase 1 (this file): measurement only.** Selection stays uniform; the tracker
//! passively records each lane visit and the trainer plots the percentiles. Phase 2
//! will reuse [`LaneScores`] to drive loss-weighted lane selection (sample easy /
//! low-score lanes less often), using the same `score` computed here.

use std::collections::HashMap;

/// Canonical identity of a single training lane.
///
/// `song` is a stable hash of the song's filename — it survives glob reordering and
/// song shuffling, unlike a positional index. `channel` is the **original** 0..15
/// MIDI channel index: the AE reader streams channels unsorted (`sort_channels =
/// false`), so the lane's array position IS its original channel. Keying on the
/// program-sorted slot would be unstable (ties on equal program), so we never do.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LaneId {
    pub song: u64,
    pub channel: u8,
}

impl LaneId {
    /// Stable per-song hash of a filename (fixed-seed SipHash — deterministic
    /// across runs, so a lane keeps its identity between sessions).
    pub fn song_hash(filename: &str) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        filename.hash(&mut h);
        h.finish()
    }
}

/// One lane's most-recent training statistics (last visit wins — fresh each visit,
/// the lane-granularity-loss-reweight preference over stale resampling estimates).
#[derive(Clone, Copy, Debug)]
pub struct LaneStat {
    /// Mean per-iteration loss of the lane's last visit. Length-normalised, so it is
    /// the comparable "ceiling" measure across lanes of different lengths.
    pub mean_loss: f32,
    /// Sampling priority `mean_loss * max_iters` (the reachable patch depth) — biases
    /// toward long, still-stuck lanes. Computed here for the Phase-2 sampler; Phase 1
    /// only logs its percentiles, it does not select on it.
    pub score: f32,
    /// Global optimizer step at which the lane was last visited (staleness / future
    /// recency-floor key).
    pub last_seen_step: usize,
    /// How many times the lane has been visited.
    pub visits: usize,
}

/// Per-`(song, channel)` lane loss tracker.
#[derive(Default)]
pub struct LaneScores {
    stats: HashMap<LaneId, LaneStat>,
}

impl LaneScores {
    /// Record one lane visit. `mean_loss` is the mean of the visit's per-iteration
    /// losses; `max_iters` is the lane's **reachable** patch depth
    /// (`min(lane_len, max_consecutive_patches)`), not the gated count actually run —
    /// matching the `score = mean_loss * max_iters` spec.
    pub fn record(&mut self, id: LaneId, mean_loss: f32, max_iters: usize, step: usize) {
        let e = self.stats.entry(id).or_insert(LaneStat {
            mean_loss,
            score: 0.,
            last_seen_step: step,
            visits: 0,
        });
        e.mean_loss = mean_loss;
        e.score = mean_loss * max_iters as f32;
        e.last_seen_step = step;
        e.visits += 1;
    }

    /// Distinct lanes seen so far.
    pub fn len(&self) -> usize {
        self.stats.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stats.is_empty()
    }

    /// Percentiles of per-lane **mean loss** across all lanes seen (the "ceiling"
    /// curve). `qs` are quantiles in `0..=1`; the result is one value per quantile.
    /// Empty tracker → all-NaN.
    pub fn mean_loss_percentiles(&self, qs: &[f32]) -> Vec<f32> {
        Self::percentiles(self.stats.values().map(|s| s.mean_loss), qs)
    }

    /// Percentiles of the **score** (`mean_loss * max_iters`) — the Phase-2 sampling
    /// key, logged so the two views can be compared against the ceiling.
    pub fn score_percentiles(&self, qs: &[f32]) -> Vec<f32> {
        Self::percentiles(self.stats.values().map(|s| s.score), qs)
    }

    /// Nearest-rank percentiles of an unsorted value stream. NaN values (none are
    /// produced here, but defensive) sort to the end.
    fn percentiles(it: impl Iterator<Item = f32>, qs: &[f32]) -> Vec<f32> {
        let mut v: Vec<f32> = it.collect();
        if v.is_empty() {
            return vec![f32::NAN; qs.len()];
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Greater));
        qs.iter()
            .map(|&q| {
                let q = q.clamp(0., 1.);
                let idx = ((v.len() - 1) as f32 * q).round() as usize;
                v[idx]
            })
            .collect()
    }
}
