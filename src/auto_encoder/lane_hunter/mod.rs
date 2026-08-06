//! Loss-hunting lane sampler (AE "Phase 2").
//!
//! The default loader streams whole songs (shuffled) and the trainer draws lanes
//! **uniformly** from whatever streamed. This sampler **inverts that control**: it
//! *hunts specific lanes* across the whole corpus, biased toward the high-loss tail
//! (per [`LaneScores`]), and the MIDI loading is merely a *consequence* of which lane
//! was chosen. The aim is to focus compute on lanes that are still wrong — spending
//! less on silence and on songs that share already-learned patterns — to speed up
//! `on*` accuracy.
//!
//! It runs in a **background prefetch worker** ([`prefetch_worker`], design A): the worker
//! owns the hunter and continuously produces ready-to-train lane batches into a bounded
//! channel, so the ~200ms song parse overlaps the GPU lane-train instead of stalling it.
//! The per-lane scores are shared (`Arc<Mutex<LaneScores>>`); the lock is held **only**
//! across the in-memory weighted pick, never across a parse or a channel send — and the
//! current epoch is read from a shared atomic (a couple-batch staleness in the score
//! feedback is harmless for a sampler). A bounded LRU of parsed songs + parse-on-miss still
//! backs the worker. The lane **catalog** (the global lane universe) is persisted next to
//! the scores so a restart — e.g. the 2h RAM-leak relaunch — resumes without re-parsing.
//!
//! Selection is score-weighted (`weight = (score + floor)^beta`) with two anti-starvation
//! terms so a learned lane doesn't just drop in score and stop being drawn: a constant
//! `starvation_floor` caps the concentration ratio, and a per-lane staleness bonus
//! (`recency_rate × lane-corpus-epochs-since-last-visit`, normalized live by the catalog
//! size — see `LaneScores::effective_score` and [`LaneHunter::per_lane_recency_rate`]) revives
//! long-unvisited lanes. Both default off-effect (`recency_rate = 0`, and the floor is a
//! configured constant). `beta` controls greediness. Forgetting of
//! song-idiosyncratic easy lanes is an accepted risk; watch `codebook/perplexity`.

use crate::auto_encoder::clock::{ClockCursor, clock_signals};
use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::lane_score::{LaneCatalog, LaneId, LaneScores};
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::train::{
    MiniEpoch, NotesPatch, lane_has_note_within, smf_to_channels_notes,
};
use crate::auto_encoder::{SoftVqVaeConfig, SoftVqVaeModel};
use burn::prelude::*;
use burn_mamba::mamba3::single_ssd::cache;
use burn_mamba::prelude::*;
use midly::Smf;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// A retry budget for the silence filter: if a weighted pick lands on a lane whose
/// readable window is pure silence, repick up to this many times before accepting it.
const SILENCE_RETRIES: usize = 8;

/// One corpus song held resident (SMF bytes only — the expensive note-sequence parse
/// is done lazily and cached).
struct SongEntry {
    song_id: u64,
    smf: Smf<'static>,
}

/// A catalogued non-empty lane: where to find it and how deep it goes.
#[derive(Clone, Copy)]
struct CatalogEntry {
    /// Index into [`LaneHunter::songs`].
    song_idx: usize,
    /// The lane's length in patches (persisted in the catalog for reference / resume).
    len_patches: usize,
}

/// Bounded LRU of parsed songs (one parse serves all of a song's lanes). Evicts the
/// least-recently-used entry on overflow. No `lru` crate is available, so this is a
/// tiny hand-rolled version keyed by song index with a monotonic recency clock.
struct SongCache {
    cap: usize,
    map: HashMap<usize, (u64, MiniEpoch)>,
    clock: u64,
}

impl SongCache {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            map: HashMap::new(),
            clock: 0,
        }
    }

    /// Touch + fetch a cached song, bumping its recency. `None` on miss.
    fn get(&mut self, idx: usize) -> Option<&MiniEpoch> {
        self.clock += 1;
        let clock = self.clock;
        let entry = self.map.get_mut(&idx)?;
        entry.0 = clock;
        Some(&entry.1)
    }

    /// Insert a freshly-parsed song, evicting the least-recently-used if at capacity.
    fn insert(&mut self, idx: usize, song: MiniEpoch) {
        self.clock += 1;
        if !self.map.contains_key(&idx) && self.map.len() >= self.cap {
            if let Some((&lru, _)) = self.map.iter().min_by_key(|(_, (r, _))| *r) {
                self.map.remove(&lru);
            }
        }
        self.map.insert(idx, (self.clock, song));
    }
}

/// Ensure song `idx` is parsed and cached, returning it. Free function (not a method)
/// so the borrows of the immutable corpus fields and the mutable cache stay disjoint.
fn ensure_song<'a>(
    songs: &[SongEntry],
    note_cfg: &NoteSequenceConfig,
    io: &OuterConfig,
    cache: &'a mut SongCache,
    idx: usize,
) -> &'a MiniEpoch {
    if cache.get(idx).is_none() {
        let channels = smf_to_channels_notes(songs[idx].smf.clone(), note_cfg, io, false);
        cache.insert(idx, MiniEpoch::from_single_song_stacked(&channels, io));
    }
    cache.get(idx).expect("just inserted")
}

/// The loss-hunting lane sampler. See the module docs.
pub struct LaneHunter {
    songs: Vec<SongEntry>,
    /// Discovered non-empty lanes (the global lane universe).
    catalog: HashMap<LaneId, CatalogEntry>,
    /// Per-song "already parsed/discovered" flag (parallel to `songs`).
    parsed: Vec<bool>,
    /// Song indices not yet parsed — drives discovery of new lanes.
    unexplored: VecDeque<usize>,
    cache: SongCache,
    note_cfg: NoteSequenceConfig,
    io: OuterConfig,
    /// Probability of parsing one new song (discovery) before a pick.
    explore_eps: f32,
    /// Exploit sharpness: `weight = base^beta` (1 = proportional, larger = greedier).
    score_beta: f32,
    /// Constant added to every lane's base before `^beta` (anti-starvation floor): caps
    /// the concentration ratio so a fully-learned (score≈0) lane never decays to weight≈0.
    starvation_floor: f32,
    /// Staleness bonus a lane's score gains per **full lane-corpus epoch** unvisited
    /// (every catalogued lane trained once). Divided by the catalog size — complete at
    /// startup, constant during a run — to get the per-lane-trained rate
    /// ([`Self::per_lane_recency_rate`]), so the configured value is
    /// corpus-size-independent. Revives lanes that have gone a long time unvisited
    /// (see [`LaneScores::effective_score`]). `0` disables it.
    recency_rate: f32,
    /// Weight on the unknown-iteration bonus (`× unreached`, see
    /// [`LaneScores::effective_score`]): funds lanes stalled at the 85% frontier. `0` off.
    unknown_weight: f32,
}

impl LaneHunter {
    /// Glob + load every song's SMF, then seed the catalog from a persisted file (if
    /// any) so the lane universe is known on restart without re-parsing the corpus.
    /// Songs absent from the persisted catalog remain `unexplored` (discovered lazily).
    pub fn new(
        glob_pattern: &str,
        note_cfg: NoteSequenceConfig,
        io: OuterConfig,
        explore_eps: f32,
        score_beta: f32,
        starvation_floor: f32,
        recency_rate: f32,
        unknown_weight: f32,
        cache_cap: usize,
        persisted_catalog: &Path,
    ) -> crate::Result<Self> {
        let mut songs: Vec<SongEntry> = Vec::new();
        let mut song_id_to_idx: HashMap<u64, usize> = HashMap::new();
        for entry in glob::glob(glob_pattern)? {
            let path = entry?;
            let filename = path.file_name().unwrap().to_string_lossy().to_string();
            let bytes = std::fs::read(&path)?;
            let smf = Smf::parse(&bytes)?.make_static();
            let song_id = LaneId::song_hash(&filename);
            song_id_to_idx.insert(song_id, songs.len());
            songs.push(SongEntry { song_id, smf });
        }

        // The persisted catalog is the only remaining file read; slurp it here so the
        // in-memory constructor stays effect-free (and unit-testable).
        let catalog_content = std::fs::read_to_string(persisted_catalog).ok();
        Ok(Self::from_songs(
            songs,
            song_id_to_idx,
            note_cfg,
            io,
            explore_eps,
            score_beta,
            starvation_floor,
            recency_rate,
            unknown_weight,
            cache_cap,
            catalog_content.as_deref(),
        ))
    }

    /// In-memory constructor: builds the hunter from already-loaded songs (no filesystem).
    /// `persisted_catalog_lines` is the *content* of the persisted lane catalog (each line
    /// `song_id,channel,len_patches`), or `None` for a cold start. Songs referenced by the
    /// catalog are marked pre-explored; the rest are discovered lazily. This is the effect-free
    /// core [`Self::new`] delegates to after reading the corpus + catalog off disk.
    #[allow(clippy::too_many_arguments)]
    fn from_songs(
        songs: Vec<SongEntry>,
        song_id_to_idx: HashMap<u64, usize>,
        note_cfg: NoteSequenceConfig,
        io: OuterConfig,
        explore_eps: f32,
        score_beta: f32,
        starvation_floor: f32,
        recency_rate: f32,
        unknown_weight: f32,
        cache_cap: usize,
        persisted_catalog_lines: Option<&str>,
    ) -> Self {
        let mut parsed = vec![false; songs.len()];
        let mut catalog: HashMap<LaneId, CatalogEntry> = HashMap::new();
        if let Some(content) = persisted_catalog_lines {
            for line in content.lines() {
                let mut it = line.split(',').map(str::trim);
                let parsed_line = (|| {
                    let song = it.next()?.parse::<u64>().ok()?;
                    let channel = it.next()?.parse::<u8>().ok()?;
                    let len = it.next()?.parse::<usize>().ok()?;
                    Some((song, channel, len))
                })();
                if let Some((song, channel, len)) = parsed_line {
                    // Map the persisted song id onto the current glob; skip lanes whose
                    // song is no longer in the corpus.
                    if let Some(&idx) = song_id_to_idx.get(&song) {
                        catalog.insert(
                            LaneId { song, channel },
                            CatalogEntry {
                                song_idx: idx,
                                len_patches: len,
                            },
                        );
                        parsed[idx] = true;
                    }
                }
            }
        }
        let unexplored: VecDeque<usize> = (0..songs.len()).filter(|&i| !parsed[i]).collect();

        log::info!(
            "lane hunter: {} songs, {} lanes pre-catalogued, {} songs to discover (eps {explore_eps}, beta {score_beta}, cache {cache_cap})",
            songs.len(),
            catalog.len(),
            unexplored.len(),
        );

        Self {
            songs,
            catalog,
            parsed,
            unexplored,
            cache: SongCache::new(cache_cap),
            note_cfg,
            io,
            explore_eps,
            score_beta,
            starvation_floor,
            recency_rate,
            unknown_weight,
        }
    }

    /// Parse the next unexplored song, register its non-empty lanes into the catalog,
    /// and cache it. Skips fully-empty songs. No-op once everything is discovered.
    fn discover_one(&mut self) {
        while let Some(idx) = self.unexplored.pop_front() {
            if self.parsed[idx] {
                continue;
            }
            self.parsed[idx] = true;
            let song_id = self.songs[idx].song_id;
            let channels =
                smf_to_channels_notes(self.songs[idx].smf.clone(), &self.note_cfg, &self.io, false);
            let mini = MiniEpoch::from_single_song_stacked(&channels, &self.io);
            let mut any = false;
            for ch in 0..16 {
                // Catalog only note-bearing lanes (skip fully-silent AND instrument-only).
                if mini.lane_has_any_note(ch) {
                    self.catalog.insert(
                        LaneId {
                            song: song_id,
                            channel: ch as u8,
                        },
                        CatalogEntry {
                            song_idx: idx,
                            len_patches: mini.channels[ch].len(),
                        },
                    );
                    any = true;
                }
            }
            self.cache.insert(idx, mini);
            if any {
                return;
            }
            // fully-empty song: keep popping
        }
    }

    /// The staleness rate per **lane trained**: the configured `recency_rate` (score per
    /// full lane-corpus epoch) divided by the catalog size, so that after every
    /// catalogued lane has been trained once (one full epoch of the lanes-trained clock),
    /// an unvisited lane's bonus has grown by exactly `recency_rate`. The denominator is
    /// the catalog, never a hardcoded corpus size — and since training always builds the
    /// FULL catalog before constructing the hunter (`build_catalog` at startup ⇒
    /// `unexplored` is empty and lazy discovery never fires), it is constant for the
    /// whole run; it can only differ across startups (songs added to / removed from the
    /// glob).
    fn per_lane_recency_rate(&self) -> f32 {
        self.recency_rate / self.catalog.len().max(1) as f32
    }

    /// Weighted pick over the catalog: `weight = (base + floor)^beta`, where `base` is the
    /// lane's [`LaneScores::effective_score`] (raw score + staleness bonus), or the
    /// optimistic max-score for not-yet-scored lanes (so they're drawn first → coverage).
    /// The `starvation_floor` keeps learned (score≈0) lanes from decaying to weight≈0; the
    /// staleness term inside `effective_score` revives long-unvisited lanes —
    /// `lanes_trained` is the lanes-trained clock (`epoch × batch_size`), and the rate is
    /// normalized per lane trained ([`Self::per_lane_recency_rate`]).
    fn weighted_pick(
        &self,
        scores: &LaneScores,
        lanes_trained: usize,
        rng: &mut ChaCha8Rng,
    ) -> LaneId {
        let optimistic = scores.max_score().max(1e-3);
        let per_lane_rate = self.per_lane_recency_rate();
        let mut total = 0.0f32;
        let mut weights: Vec<(LaneId, f32)> = Vec::with_capacity(self.catalog.len());
        for &lane_id in self.catalog.keys() {
            let base = scores
                .effective_score(&lane_id, lanes_trained, per_lane_rate, self.unknown_weight)
                .unwrap_or(optimistic);
            let w = (base + self.starvation_floor)
                .max(1e-6)
                .powf(self.score_beta);
            total += w;
            weights.push((lane_id, w));
        }
        let mut t = rng.random::<f32>() * total;
        for (lane_id, w) in &weights {
            t -= w;
            if t <= 0.0 {
                return *lane_id;
            }
        }
        // floating-point fallthrough → last candidate.
        weights.last().expect("catalog is non-empty").0
    }

    /// Select the next lane to train: optionally discover a new song, then weighted-pick
    /// a lane (retrying past pure-silence windows), and materialize it.
    ///
    /// The `scores` mutex is locked **only** around the in-memory weighted pick (a catalog
    /// scan, no I/O) and released before the ~200ms `ensure_song` parse and the silence
    /// check — so the prefetch worker never blocks the main loop's online score `record`
    /// (nor the checkpoint sweep) on a parse.
    ///
    /// # Returns
    ///   `(LaneId, lane patches)`.
    fn hunt_one(
        &mut self,
        scores: &Mutex<LaneScores>,
        lanes_trained: usize,
        read_ceiling: usize,
        rng: &mut ChaCha8Rng,
    ) -> (LaneId, Vec<NotesPatch>) {
        // Guarantee at least one lane to pick from (first calls of a fresh run).
        while self.catalog.is_empty() && !self.unexplored.is_empty() {
            self.discover_one();
        }
        assert!(
            !self.catalog.is_empty(),
            "lane hunter: corpus has no non-empty lanes"
        );
        // Occasionally grow the universe by discovering a new song.
        if !self.unexplored.is_empty() && rng.random::<f32>() < self.explore_eps {
            self.discover_one();
        }

        let mut chosen: Option<(LaneId, Vec<NotesPatch>)> = None;
        for attempt in 0..SILENCE_RETRIES {
            // Lock held ONLY for the weighted pick (in-memory), released before the parse.
            let lane_id = {
                let scores = scores.lock().expect("lane scores mutex poisoned");
                self.weighted_pick(&scores, lanes_trained, rng)
            };
            let song_idx = self.catalog[&lane_id].song_idx;
            let lane = {
                let mini = ensure_song(
                    &self.songs,
                    &self.note_cfg,
                    &self.io,
                    &mut self.cache,
                    song_idx,
                );
                mini.channels[lane_id.channel as usize].clone()
            };
            let has_note = lane_has_note_within(&lane, read_ceiling);
            chosen = Some((lane_id, lane));
            if has_note || attempt + 1 == SILENCE_RETRIES {
                break;
            }
        }
        chosen.expect("lane hunter: a pick was made")
    }

    /// Background lane-prefetch worker (design A). Owns the hunter and continuously produces
    /// ready-to-train batches of `batch_size` lanes into `out_tx`, so the ~200ms song parse
    /// overlaps the GPU lane-train. Reads the live per-lane `scores` (locked only across each
    /// in-memory pick) and the current `epoch` (a shared atomic) to size the silence-skip
    /// `read_ceiling` and drive the recency clock (`epoch × batch_size` = lanes trained).
    /// Exits cleanly when the receiver is dropped (the main loop finished or is restarting).
    #[allow(clippy::too_many_arguments)]
    pub async fn prefetch_worker(
        mut self,
        scores: Arc<Mutex<LaneScores>>,
        epoch: Arc<AtomicUsize>,
        batch_size: usize,
        max_consecutive_patches: usize,
        seed: u64,
        out_tx: async_channel::Sender<Vec<(LaneId, Vec<NotesPatch>)>>,
    ) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        loop {
            let ep = epoch.load(Ordering::Relaxed);
            // The staleness clock: one epoch trains one lane-batch, so lanes trained so far
            // = epoch × batch_size. Same clock `record` stamps into `last_seen_step`.
            let lanes_trained = ep * batch_size;
            // Same read-ceiling the main loop used before the worker took over: skip lanes
            // whose entire readable window this epoch is pure note-silence.
            let read_ceiling = (4 + (ep * batch_size * 20) / 341)
                .min(max_consecutive_patches)
                .max(1);
            let batch: Vec<(LaneId, Vec<NotesPatch>)> = (0..batch_size)
                .map(|_| self.hunt_one(&scores, lanes_trained, read_ceiling, &mut rng))
                .collect();
            // Blocks once the bounded channel is full (the worker runs at most a couple
            // batches ahead); `Err` ⇒ receiver dropped ⇒ shut down.
            if out_tx.send(batch).await.is_err() {
                break;
            }
        }
    }

    /// Persist the lane catalog as CSV (a header row, then `song_id,channel,len_patches`
    /// per line — byte-compatible with [`LaneCatalog`]) so a restart knows the lane
    /// universe without re-parsing the corpus. Best-effort.
    pub fn save_catalog(&self, path: &Path) -> std::io::Result<()> {
        use crate::auto_encoder::lane_score::LANE_CATALOG_HEADER;
        let mut s = String::with_capacity(self.catalog.len() * 24 + LANE_CATALOG_HEADER.len() + 1);
        let _ = writeln!(s, "{LANE_CATALOG_HEADER}");
        for (id, e) in &self.catalog {
            let _ = writeln!(s, "{},{},{}", id.song, id.channel, e.len_patches);
        }
        std::fs::write(path, s)
    }
}

/// Forward-only scoring of one ragged batch of lanes (each already truncated to its
/// sweep depth). The SSM forward is batched; shorter lanes are padded with their final
/// patch (whose loss is masked out by the `i < lens[j]` guard). Each lane's
/// `score = mean_loss × depth` is recorded into `scores`.
#[allow(clippy::too_many_arguments)]
fn score_lane_batch(
    model: &SoftVqVaeModel,
    model_config: &SoftVqVaeConfig,
    io: &OuterConfig,
    device: &Device,
    lanes_trained: usize,
    batch: &[(LaneId, Vec<NotesPatch>)],
    scores: &Mutex<LaneScores>,
) {
    if batch.is_empty() {
        return;
    }
    let b = batch.len();
    let clock_cfg = &model_config.common.clock;
    let lens: Vec<usize> = batch.iter().map(|(_, p)| p.len()).collect();
    let lmax = *lens.iter().max().unwrap();

    let mut enc: Mamba3Caches = cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
        model_config.encoder.n_layer,
        b,
        model_config.encoder.mamba_block.clone(),
    )
    .init(device)
    .into();
    let mut dec: Mamba3Caches = cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
        model_config.decoder.n_layer,
        b,
        model_config.decoder.mamba_block.clone(),
    )
    .init(device)
    .into();

    let mut loss_sum = vec![0f32; b];
    let mut cursors: Vec<ClockCursor> = vec![ClockCursor::default(); b];
    // Prev-tick boundary carried across patches, mirroring the training inner loop
    // (`None` = lane start ⇒ zeros inside the shift) — the sweep must match training
    // exactly (both feed the same `LaneScores`).
    let mut prev_boundary: Option<Tensor<2>> = None;

    for i in 0..lmax {
        // patch `i` of each lane, padding exhausted lanes with their final patch.
        let patches_i: Vec<&NotesPatch> =
            batch.iter().map(|(_, p)| &p[i.min(p.len() - 1)]).collect();
        let stacked: Vec<Tensor<2>> = patches_i.iter().map(|p| p.to_tensor(io, device)).collect();
        let inputs = Tensor::stack(stacked, 0);
        // Tail-padding validity mask `[b, patch_dim, 1]`: hold-padded song-tail ticks are
        // excluded from each lane's recon score, matching the training accumulation (both
        // feed the same `LaneScores`). `Some` only when some lane's patch this step is on
        // its padded tail; `None` otherwise (identical to the pre-tail-padding sweep).
        let valid_mask: Option<Tensor<3>> = {
            let pd = io.patch_dim;
            let vlens: Vec<usize> = patches_i.iter().map(|p| p.valid_len).collect();
            vlens.iter().any(|&v| v < pd).then(|| {
                let mut data = Vec::with_capacity(b * pd);
                for &v in &vlens {
                    for t in 0..pd {
                        data.push(if t < v { 1.0f32 } else { 0.0 });
                    }
                }
                Tensor::from_data(burn::tensor::TensorData::new(data, [b, pd, 1]), device)
            })
        };
        // Per-lane positional clock (advancing the carried cursors), when the AE clock is
        // enabled — mirrors the training inner loop.
        let clock_3: Option<Tensor<3>> = clock_cfg.enabled.then(|| {
            let per: Vec<Tensor<3>> = (0..b)
                .map(|j| {
                    let positions = cursors[j].positions_ticks(&patches_i[j].patch);
                    clock_signals(&clock_cfg.periods, &positions, device)
                })
                .collect();
            Tensor::cat(per, 0)
        });
        let next_prev_boundary = inputs.clone().narrow(1, io.patch_dim - 1, 1).squeeze_dim(1);
        let (losses, enc2, dec2) = model.sweep_losses(
            inputs,
            prev_boundary.take(),
            clock_3,
            valid_mask,
            enc,
            dec,
            io,
        );
        prev_boundary = Some(next_prev_boundary);
        enc = enc2;
        dec = dec2;
        for j in 0..b {
            if i < lens[j] {
                loss_sum[j] += losses[j];
            }
        }
    }
    // Lock only for the in-memory record loop (the GPU forward above ran lock-free), so the
    // prefetch worker's picks aren't blocked across the sweep's heavy compute.
    let mut scores = scores.lock().expect("lane scores mutex poisoned");
    for j in 0..b {
        let mean_loss = loss_sum[j] / lens[j].max(1) as f32;
        // Forward-only: `record_sweep` refreshes score/mean_loss but does NOT count as a
        // training visit (leaves `visits`, `last_seen_step` and the training-derived
        // `unreached` untouched) — the sweep has no 85%-frontier signal and must not pose as
        // training (else it would wipe the curriculum bonus + frontier shortfall at the
        // checkpoint save, and falsely reset the recency clock).
        scores.record_sweep(batch[j].0, mean_loss, lens[j], lanes_trained);
    }
}

/// **Parse-only** full-corpus catalog scan. Parses each glob song not already in `catalog`
/// and registers every note-bearing `(song, channel)` lane (its patch length + filename),
/// so the complete lane universe is known **before training starts** — the frontier metric
/// and the hunter then see the whole corpus from step 0 instead of waiting on the hunter's
/// lazy discovery or a (possibly `limit`ed) sweep.
///
/// Songs already present in `catalog` (a prior run / the RAM-leak restart loaded it off disk)
/// are **skipped** — their ~200ms parse is redundant. Deliberately does **no** forward pass /
/// scoring (that's the slow part — it stays in the sweep and in training), so on a cold start
/// this is cheap enough to run at every startup and on a restart it is nearly free.
/// `catalog` is merged into (never cleared). Returns the lanes catalogued this scan.
pub fn build_catalog(
    note_cfg: &NoteSequenceConfig,
    io: &OuterConfig,
    glob_pattern: &str,
    catalog: &mut LaneCatalog,
) -> crate::Result<usize> {
    let mut lane_count = 0usize;
    let mut skipped_songs = 0usize;
    for entry in glob::glob(glob_pattern)? {
        let path = entry?;
        let filename = path.file_name().unwrap().to_string_lossy().to_string();
        let song_id = LaneId::song_hash(&filename);
        // Songs already present in the loaded catalog (a prior run / RAM-leak restart) need
        // no re-parse — skip the ~200ms parse. `song_id` is derived from the filename alone,
        // so this check costs nothing.
        if catalog.contains_song(song_id) {
            skipped_songs += 1;
            continue;
        }
        let bytes = std::fs::read(&path)?;
        let smf = Smf::parse(&bytes)?.make_static();
        let channels = smf_to_channels_notes(smf, note_cfg, io, false);
        let mini = MiniEpoch::from_single_song_stacked(&channels, io);
        for ch in 0..16 {
            // Catalog only note-bearing lanes (skip fully-silent AND instrument-only).
            if !mini.lane_has_any_note(ch) {
                continue;
            }
            catalog.insert(
                LaneId {
                    song: song_id,
                    channel: ch as u8,
                },
                mini.channels[ch].len(),
                &filename,
            );
            lane_count += 1;
        }
    }
    log::info!(
        "catalog scan (parse-only): {lane_count} lanes newly parsed, {skipped_songs} songs skipped (already catalogued); {} catalogued total",
        catalog.len()
    );
    Ok(lane_count)
}

/// Run a **forward-only lane sweep** over the corpus (or a `limit`ed subset of it). Parses
/// each visited song once, merges every non-empty lane into `catalog`, and scores each
/// lane's reconstruction loss into `scores`, **overwriting** any stale value. Runs for
/// *both* the uniform and hunting loaders, so the loss-"ceiling" signal is an UNBIASED
/// snapshot (unlike the selection-biased, stale during-training samples).
///
/// Song order is a **deterministic shuffle** seeded by `seed`: every call (initial *and*
/// the optional per-checkpoint sweeps) reseeds from the same value, so a `limit`ed sweep
/// always visits the *same* subset in the *same* order — making partial sweeps reproducible
/// and comparable across restarts. `limit = None` sweeps the whole corpus.
///
/// Forward-only on the passed `valid` model (`model.valid()`): no autograd graph → low
/// VRAM → it batches `batch_size` lanes per step (see [`SoftVqVaeModel::sweep_losses`]).
/// Each lane is scored over its first `min(len, max_consecutive_patches)` patches (the same
/// reachable depth the during-training score uses) with `score = mean_loss × depth`.
/// Lanes are streamed and flushed in batches, so resident memory stays bounded.
///
/// `catalog` is **merged into** (never cleared): a `limit`ed sweep adds whatever lanes it
/// sees without dropping lanes a prior pass or the uniform loader already knew. Returns the
/// number of lanes scored in this sweep.
#[allow(clippy::too_many_arguments)]
pub fn sweep_lanes(
    model: &SoftVqVaeModel,
    model_config: &SoftVqVaeConfig,
    note_cfg: &NoteSequenceConfig,
    io: &OuterConfig,
    device: &Device,
    glob_pattern: &str,
    max_consecutive_patches: usize,
    batch_size: usize,
    limit: Option<usize>,
    seed: u64,
    scores: &Mutex<LaneScores>,
    catalog: &mut LaneCatalog,
    lanes_trained: usize,
) -> crate::Result<usize> {
    let batch_size = batch_size.max(1);
    let mut pending: Vec<(LaneId, Vec<NotesPatch>)> = Vec::new();
    let mut lane_count = 0usize;

    // Deterministic shuffle of the song list (reseeded every sweep), then truncate to the
    // optional `limit`, so partial sweeps are reproducible and stable across restarts.
    let mut paths: Vec<std::path::PathBuf> =
        glob::glob(glob_pattern)?.collect::<std::result::Result<_, _>>()?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    paths.shuffle(&mut rng);
    if let Some(limit) = limit {
        paths.truncate(limit);
    }

    // Score full `batch_size` chunks out of the pool (and, when `all`, the final remainder).
    let flush =
        |pending: &mut Vec<(LaneId, Vec<NotesPatch>)>, scores: &Mutex<LaneScores>, all: bool| {
            while pending.len() >= batch_size || (all && !pending.is_empty()) {
                let take = batch_size.min(pending.len());
                let batch: Vec<(LaneId, Vec<NotesPatch>)> = pending.drain(..take).collect();
                score_lane_batch(
                    model,
                    model_config,
                    io,
                    device,
                    lanes_trained,
                    &batch,
                    scores,
                );
            }
        };

    for path in paths {
        let filename = path.file_name().unwrap().to_string_lossy().to_string();
        let bytes = std::fs::read(&path)?;
        let smf = Smf::parse(&bytes)?.make_static();
        let song_id = LaneId::song_hash(&filename);
        let channels = smf_to_channels_notes(smf, note_cfg, io, false);
        let mini = MiniEpoch::from_single_song_stacked(&channels, io);
        for ch in 0..16 {
            // Skip lanes that never sound a note (fully silent OR instrument-only).
            if !mini.lane_has_any_note(ch) {
                continue;
            }
            let full_len = mini.channels[ch].len();
            let lane_id = LaneId {
                song: song_id,
                channel: ch as u8,
            };
            catalog.insert(lane_id, full_len, &filename);
            lane_count += 1;
            // Truncate to the reachable depth (matches the during-training `max_iters`),
            // which also bounds the resident lane size.
            let depth = full_len.min(max_consecutive_patches).max(1);
            let lane: Vec<NotesPatch> = mini.channels[ch][..depth].to_vec();
            pending.push((lane_id, lane));
        }
        drop(mini);
        flush(&mut pending, scores, false);
    }
    flush(&mut pending, scores, true);

    log::info!(
        "lane sweep: scored {lane_count} lanes ({} catalogued total)",
        catalog.len()
    );
    Ok(lane_count)
}

#[cfg(test)]
mod tests;
