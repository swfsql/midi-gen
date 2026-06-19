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
use std::path::Path;

/// CSV header line for the [`LaneScores`] save file. Written first on save and skipped
/// on load (it fails the `u64` parse of the first column, so the generic malformed-line
/// skip already drops it).
const LANE_SCORES_HEADER: &str = "song,channel,mean_loss,score,last_seen_step,visits,unreached";
/// CSV header line for the [`LaneCatalog`] save file (same skip-on-load mechanism).
/// `pub(crate)` so the loss-hunting sampler, which writes a byte-compatible catalog from
/// its own internal map, emits the identical header.
pub(crate) const LANE_CATALOG_HEADER: &str = "song,channel,len_patches";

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
    /// Reachable-but-**not-run** patches at the last visit (`max_iters − reached`): how
    /// many patches the 85%-accuracy ratchet (`train.rs`) left locked because the lane
    /// stalled at its frontier. The "unknown-iteration" bonus in
    /// [`LaneScores::effective_score`] funds these — it's a curriculum push toward each
    /// lane's first unlearned patch. `0` for fully-unlocked lanes and for the
    /// (ungated, full-depth) sweep, so the bonus is self-extinguishing.
    pub unreached: u32,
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
    /// (`min(lane_len, max_consecutive_patches)`), matching the `score = mean_loss *
    /// max_iters` spec. `reached` is the count of patches **actually run** this visit
    /// (the gated `lane_iters`): `Some(r)` updates [`LaneStat::unreached`] to
    /// `max_iters − r` (the locked tail the unknown-iteration bonus funds). The full-depth
    /// **sweep passes `None`** — it reads every patch ungated, so it has *no* gate signal
    /// and must NOT clobber the training-derived `unreached` (else the curriculum bonus,
    /// which only persists at the post-sweep checkpoint save, would always read back 0).
    pub fn record(
        &mut self,
        id: LaneId,
        mean_loss: f32,
        max_iters: usize,
        reached: Option<usize>,
        step: usize,
    ) {
        let e = self.stats.entry(id).or_insert(LaneStat {
            mean_loss,
            score: 0.,
            unreached: 0,
            last_seen_step: step,
            visits: 0,
        });
        e.mean_loss = mean_loss;
        e.score = mean_loss * max_iters as f32;
        if let Some(reached) = reached {
            e.unreached = max_iters.saturating_sub(reached) as u32;
        }
        e.last_seen_step = step;
        e.visits += 1;
    }

    /// This lane's current sampling score (`mean_loss * max_iters`), or `None` if it has
    /// never been visited. Used by the loss-hunting sampler to weight selection.
    pub fn score(&self, id: &LaneId) -> Option<f32> {
        self.stats.get(id).map(|s| s.score)
    }

    /// Sampling base for a lane: its raw [`Self::score`] plus two sampler-time bonuses —
    /// a **per-lane staleness bonus** `recency_rate × (current_step − last_seen_step)` and
    /// an **unknown-iteration bonus** `unknown_weight × unreached`. `None` if the lane has
    /// never been visited (the hunter then falls back to its optimistic max).
    ///
    /// - Staleness fixes the "a learned lane just drops in score and stops being drawn"
    ///   gap: a low-score lane unvisited for a long time slowly climbs back into
    ///   contention, scaled by how stale it actually is (revives the *specific* buried
    ///   lanes, unlike a uniform bump).
    /// - Unknown-iteration funds the locked tail of lanes stalled at the 85% frontier
    ///   ([`LaneStat::unreached`]): a curriculum push toward each lane's first unlearned
    ///   patch. Self-extinguishing as the frontier unlocks; `0` for the full-depth sweep.
    ///
    /// Both are sampler-time only (never stored — `score` stays the honest
    /// `mean_loss × max_iters`) and derived from already-persisted fields, so they're
    /// restart-safe for free. A `0` weight disables the corresponding term.
    pub fn effective_score(
        &self,
        id: &LaneId,
        current_step: usize,
        recency_rate: f32,
        unknown_weight: f32,
    ) -> Option<f32> {
        self.stats.get(id).map(|s| {
            let age = current_step.saturating_sub(s.last_seen_step) as f32;
            s.score + recency_rate * age + unknown_weight * s.unreached as f32
        })
    }

    /// The maximum score over all lanes seen — the **optimistic** value the hunter
    /// assigns to not-yet-scored lanes so they are explored before the known tail.
    /// `0.` when nothing has been seen yet.
    pub fn max_score(&self) -> f32 {
        self.stats.values().map(|s| s.score).fold(0., f32::max)
    }

    /// Mean per-lane **mean-loss** over all lanes seen — the average "ceiling" (the
    /// full-corpus sweep plots this alongside the percentiles). `0.` when empty.
    pub fn mean_loss(&self) -> f32 {
        if self.stats.is_empty() {
            return 0.;
        }
        self.stats.values().map(|s| s.mean_loss).sum::<f32>() / self.stats.len() as f32
    }

    /// Mean per-lane **score** (`mean_loss × max_iters`) over all lanes seen. `0.` when
    /// empty.
    pub fn mean_score(&self) -> f32 {
        if self.stats.is_empty() {
            return 0.;
        }
        self.stats.values().map(|s| s.score).sum::<f32>() / self.stats.len() as f32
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

    /// Persist to a CSV file (a header row, then one
    /// `song,channel,mean_loss,score,last_seen_step,visits` line per lane) so the
    /// accumulated ceiling survives the **periodic restart** used to shed the long-run
    /// RAM leak. Saved at each checkpoint; best-effort.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        use std::fmt::Write as _;
        let mut s = String::with_capacity(self.stats.len() * 48 + LANE_SCORES_HEADER.len() + 1);
        let _ = writeln!(s, "{LANE_SCORES_HEADER}");
        for (id, st) in &self.stats {
            let _ = writeln!(
                s,
                "{},{},{},{},{},{},{}",
                id.song,
                id.channel,
                st.mean_loss,
                st.score,
                st.last_seen_step,
                st.visits,
                st.unreached,
            );
        }
        std::fs::write(path, s)
    }

    /// Reload a [`Self::save`] file; a missing file → empty (fresh start) and malformed
    /// lines are skipped rather than failing the run. Called once at startup so a
    /// restarted process resumes the same ceiling accumulation.
    pub fn load(path: &Path) -> Self {
        let mut scores = Self::default();
        let Ok(content) = std::fs::read_to_string(path) else {
            return scores;
        };
        for line in content.lines() {
            let mut it = line.split(',').map(str::trim);
            let parsed = (|| {
                let song = it.next()?.parse::<u64>().ok()?;
                let channel = it.next()?.parse::<u8>().ok()?;
                let mean_loss = it.next()?.parse::<f32>().ok()?;
                let score = it.next()?.parse::<f32>().ok()?;
                let last_seen_step = it.next()?.parse::<usize>().ok()?;
                let visits = it.next()?.parse::<usize>().ok()?;
                // `unreached` was added later; tolerate older 6-column files (default 0).
                let unreached = it.next().and_then(|t| t.parse::<u32>().ok()).unwrap_or(0);
                Some((
                    LaneId { song, channel },
                    LaneStat {
                        mean_loss,
                        score,
                        unreached,
                        last_seen_step,
                        visits,
                    },
                ))
            })();
            if let Some((id, st)) = parsed {
                scores.stats.insert(id, st);
            }
        }
        scores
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

/// The **lane universe**: every catalogued non-empty `(song, channel)` lane and its
/// length in patches. Persisted next to [`LaneScores`] (`lane_catalog.csv`, one
/// `song,channel,len_patches` line) so the set of trainable lanes is known on restart
/// without re-parsing the corpus.
///
/// Maintained by **both** loaders now (it used to live only inside the loss-hunting
/// sampler): the full-corpus sweep seeds it, the uniform loader registers each lane it
/// streams, and the hunter (when used) keeps its own copy. It only ever **grows** (a
/// partial sweep + ongoing streaming converge to the whole corpus), so merging a fresh
/// pass never drops previously-known lanes.
#[derive(Default)]
pub struct LaneCatalog {
    entries: HashMap<LaneId, usize>,
}

impl LaneCatalog {
    /// Register (or refresh the length of) one lane. Idempotent — re-cataloguing a known
    /// lane just updates its recorded patch length.
    pub fn insert(&mut self, id: LaneId, len_patches: usize) {
        self.entries.insert(id, len_patches);
    }

    /// Whether this lane is already catalogued.
    pub fn contains(&self, id: &LaneId) -> bool {
        self.entries.contains_key(id)
    }

    /// Distinct lanes catalogued so far.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Persist to a CSV file (a header row, then `song,channel,len_patches` per line).
    /// Best-effort.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        use std::fmt::Write as _;
        let mut s = String::with_capacity(self.entries.len() * 24 + LANE_CATALOG_HEADER.len() + 1);
        let _ = writeln!(s, "{LANE_CATALOG_HEADER}");
        for (id, len) in &self.entries {
            let _ = writeln!(s, "{},{},{}", id.song, id.channel, len);
        }
        std::fs::write(path, s)
    }

    /// Reload a [`Self::save`] file; a missing file → empty (fresh start) and malformed
    /// lines are skipped. Called once at startup so a restart resumes the lane universe.
    pub fn load(path: &Path) -> Self {
        let mut catalog = Self::default();
        let Ok(content) = std::fs::read_to_string(path) else {
            return catalog;
        };
        for line in content.lines() {
            let mut it = line.split(',').map(str::trim);
            let parsed = (|| {
                let song = it.next()?.parse::<u64>().ok()?;
                let channel = it.next()?.parse::<u8>().ok()?;
                let len = it.next()?.parse::<usize>().ok()?;
                Some((LaneId { song, channel }, len))
            })();
            if let Some((id, len)) = parsed {
                catalog.entries.insert(id, len);
            }
        }
        catalog
    }
}
