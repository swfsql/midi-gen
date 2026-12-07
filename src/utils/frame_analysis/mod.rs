//! **V3 hand-frame feasibility diagnostic, iteration 2** (read-only, corpus-wide, no
//! model, no tensors).
//!
//! Probes the proposed V3 representation — io = a hand **frame** (an ascending tuple of
//! ≤ `note_on_fingers` concrete key classes: a set-theoretic "hand position") plus
//! per-finger **press** bits indexing into it, with keys DERIVED (frame position ×
//! index) and never named in io — by running a deterministic bounded-lookahead frame
//! segmentation over every note-bearing melodic channel and measuring whether the corpus
//! has the **rare-command structure** the idea depends on. This is the first
//! kill/green-light check before any model rework (the same genre as `finger_bands`,
//! whose transition-rarity numbers set the ppl strategy).
//!
//! **Analyzer semantics** (the doctrine choices, mirrored from the V3 spec):
//! - **Onset-driven with held-note pinning**: only *newly struck* keys constrain the
//!   frame; a sounding key struck under an earlier frame stays pinned to it (pianist
//!   pivot), so sustains and restrikes never force frame churn.
//! - **Frame events** (each = ONE io change in V3 — a single stack tick, like an
//!   instrument change), tried in cascade order:
//!   1. **extend** — the out-of-frame onsets fit in place (`|frame|+n ≤ F`);
//!   2. **slide** (slide variants only) — they don't fit but ALL lie beyond one edge of
//!      the frame: the hand shifts, evicting exactly enough positions from the opposite
//!      edge (a pianist hand shift; degenerates to a move if it would evict the whole
//!      hand). Slides close frame segments but NOT "hand-region runs" (below);
//!   3. **move** — rebuild from this musical step's onsets + a **bounded-lookahead fill**
//!      (earliest-first future onsets up to `F` positions — the hand pre-positions over
//!      the upcoming material; this is where the deliberate, structured non-causality
//!      lives). A channel's first placement is a move (counted, reported `channel-initial`).
//! - **Alteration hatch** (on/off variant): an out-of-frame onset within ±1 semitone of
//!   an *unused* frame position is absorbed as a per-finger alteration instead of
//!   triggering an event (`p−1` preferred, deterministic). The **audit** classifies
//!   each absorption against the channel's **core pc-set** (smallest pc set covering
//!   ≥ `CORE_COVERAGE` of the channel's onset mass): in-core = the hatch is eating scale
//!   material (⇒ must be first-class io or dropped), out-of-core = the intended
//!   chromatic escape.
//! - **Overflow**: more simultaneous onsets than `F` at a move drops the highest
//!   (MovingHand's convention).
//!
//! **Read the report as**: `ONSETS/EVENT` = how many notes each hand position serves —
//! the headline; ≲ a few ⇒ frames churn like notes and V3 is dead, ≳ 10–50 with a
//! factorable reusable alphabet ⇒ green light. **Hand-region runs** (onset musical steps
//! between MOVES; extends/slides don't close them) tell whether crawling melodies are
//! served by cheap shifts instead of full rebuilds — iteration 1's short segment medians
//! were the open caveat. The **factored vocab** line sizes the frame-command factors
//! separately: pc-set (the set-class-flavored alphabet) × voicing (shape given pc-set —
//! exact, since the shape determines its pc-set) × bass-octave anchor bits; iteration 1
//! showed the flat shape vocab (12–19k) doesn't enumerate but pc-sets fold ~10×. The
//! **per-channel** percentiles + the worst-channels listing locate frame-hostile material
//! (short-median channels) and check for corpus bimodality.
//!
//! **Iteration 3** adds two spec-sizing readouts. (1) The **symmetry ladder**: the frame
//! vocabulary re-interned under successively coarser folds — concrete → transposition
//! (shape) → octave (bass-anchored pc-set) → rotation (set class, canonical
//! cyclic-interval necklace) → inversion (prime form) — each rung's ppl drop = the bits
//! that symmetry explains, i.e. the budget a weight-sharing prior of that symmetry would
//! buy. ⚠️The T·I rung is measurement ONLY — prime forms conflate major/minor triads
//! (both fold to (3,4,5)); never bake inversion equivalence into the representation. A
//! side rung bins shape intervals (exact ≤ 12, bands beyond) to price coarsening large
//! leaps. (2) **Command accounting**: the actual incremental command symbols the V3 io
//! would emit — extend = quant-binned signed interval(s) to the nearest pre-extend
//! member; slide = direction + quant-binned interval(s) past the old edge; move
//! (non-initial) = quant-binned Δbass + the new frame's binned shape — interned per
//! class and reported as vocab / ppl / amortized bits per onset musical step, plus the 4-way
//! class-selection entropy (none/extend/slide/move): together the V3 event-io budget.
//!
//! **Iteration 4** tests the two-level (collection × window) hypothesis behind "group
//! ops as hand commands". (1) **Transition decomposition**: every frame event's old→new
//! pair classified hierarchically — same shape (pure transposition) → same necklace
//! (rotation-related) → same prime (inversion-related) → new prime — per event class:
//! the direct test of whether hand movements are group operations at the WINDOW level
//! (adjacent windows over a scale are generally NOT group-related — C-D-E-F-G vs
//! D-E-F-G-A are different set classes — so low T/rot/inv shares here argue the group
//! coordinates belong to the COLLECTION level). (2) **Running-collection probe**: the
//! same analyzer re-run on pc space — collection = ≤K pitch classes, extend vs move
//! (= MODULATION) events, lookahead fill — at K ∈ `COLLECTION_CAPS`, reporting
//! modulation rarity and the collection-class vocabulary. The K=`CANONICAL_COLLECTION_CAP`
//! tracker's per-musical-step masks feed the per-variant **two-level probe**: the fraction of
//! alterations and frame-stressing out-pitches that are in-collection — the mass that
//! degree-indexed presses over a collection would absorb without chromatic machinery.
//! Mask semantics: on a (non-initial) modulation musical step the PRE-move collection (a
//! pitch only counts absorbable if it didn't itself require the modulation); the post-update
//! collection otherwise; frame-initial events don't count out-pitches (channel seeds).
//!
//! **Iteration 5** re-expresses the window machinery in **DEGREE SPACE**: each pitch
//! maps to `octave·|C| + rank(pc in C) + 1`, where `C` is the channel's SETTLED segment
//! collection — the K=`CANONICAL_COLLECTION_CAP` tracker's segment-final mask (a
//! backward pass replaces each accretion stage with its segment's fully-grown
//! collection, so only real modulations (~1/channel) cause remapping; the ~2–3% chromatic
//! residue sits inside the K=9 slack and simply becomes extra degrees). The same
//! extend/slide/move cascade + command accounting then runs on the degree line (hatch
//! N/A — a scale step IS ±1 degree); the falsifiable prediction is that move/slide
//! symbol ppls collapse and the frame-command budget drops well below pitch-space's
//! ~0.83 b/onset musical step. Also adds the **time-weighted occupancy** readout (onset
//! musical steps under each settled collection class), fixing iteration-4's accretion smear on the
//! collection vocabulary. Design note (user, 2026-07-16): the channel↔collection
//! correlation must NOT be baked in as per-channel metadata or specialized embeddings —
//! the collection stays dynamic io the model reads/emits (like the instrument), so it
//! can in principle be changed mid-stream; degrees here are relative to whatever
//! collection is current, carrying no channel identity.
//!
//! **Iteration 6** adds the **SONG-level collection tracker**: all melodic channels'
//! onsets pooled per musical step (union, deduped) into one stream, tracked at the same
//! K's — testing whether run 5's long-tailed per-channel occupancy is a sparse-channel SUBSET
//! artifact (channels realizing fragments of a shared ambient scale). Reports song-level
//! modulation rarity + time-weighted occupancy, the per-song distinct-pc histogram
//! (how chromatic songs are; whether the K caps bind at song level), and extends the
//! per-variant two-level probe with a vs-SONG-collection column. MEASUREMENT only: per
//! the user constraint (2026-07-17), V3 gets NO per-channel and NO per-song embeddings —
//! the collection stays dynamic in-stream io (like the instrument); pooling is the
//! diagnostic's view, not an io shape.
//!
//! Iteration-1 baseline (2026-07-16, no slides): ONSETS/EVENT 8.5–31.8 over the k ×
//! hatch grid; moves were k-invariant under hatch OFF (36010 — mathematically forced:
//! eager earliest-first fill ≡ lazy extend accretion). Slides break that invariant by
//! design (memberships diverge once evictions happen). Iteration-2 run: crawling
//! confirmed (runs p50 ~20 ≫ segment p50 ~4; relocations ~1.3% of onset musical steps), hatch
//! 81–84% in-core ⇒ alteration must be first-class io, and the LAZY inversion (small k +
//! incremental commands beats eager prefill ⇒ near-causal analyzer). Iteration-3 run:
//! frame-command budget 0.7–1.9 b/onset musical step vs press ~4.9 b; set-class/prime vocab
//! saturates at 324/203 across all variants (a corpus constant); interval binning free.
//!
//! Drums (ch9) are excluded (unpitched — frames are meaningless there; V3 keeps a
//! separate representation for them). Works on RAW musical-step note-on content (no
//! finger assignment, no stack expansion — V3 replaces that machinery).

use crate::song::io::IoConfig;
use crate::song::note_sequence::{NoteSequenceConfig, notes_sequence};
use crate::utils::finger_bands::quant_delta;
use midly::Smf;
use std::collections::{BTreeSet, HashMap, HashSet};

/// Lookahead horizons (musical steps) for the move-rebuild fill. At the default
/// quantization (192 ⇒ 100 ms per musical step, 120 bpm) these are ≈ 0.4 s / 1 bar / 4
/// bars.
const LOOKAHEADS: [usize; 3] = [4, 20, 80];

/// Onset-mass coverage defining a channel's **core pc-set** for the alteration audit.
const CORE_COVERAGE: f64 = 0.90;

/// Minimum channel onsets to qualify for the worst-channels listing (tiny channels have
/// trivially poor ratios — one initial move over a handful of notes).
const WORST_MIN_ONSETS: u64 = 200;

/// Running-collection tracker capacities (pitch classes a "scale" may hold): 7 = strict
/// diatonic-sized, 9 = diatonic + accidental slack.
const COLLECTION_CAPS: [usize; 2] = [7, 9];

/// Lookahead (musical steps) for the collection tracker's modulation rebuilds.
const COLLECTION_LOOKAHEAD: usize = 20;

/// The tracker capacity whose per-musical-step masks feed the per-variant two-level probe.
const CANONICAL_COLLECTION_CAP: usize = 9;

/// Transition rows (event class) and columns (old→new frame relation).
const TR_EXTEND: usize = 0;
const TR_SLIDE: usize = 1;
const TR_MOVE: usize = 2;

/// One analyzer configuration (a report is emitted per configuration).
struct FrameParams {
    /// Frame capacity = `IoConfig::note_on_fingers` (positions a hand can cover).
    fingers: usize,
    /// Move-rebuild lookahead in musical steps (the bounded non-causality).
    lookahead: usize,
    /// ±1-semitone alteration hatch on out-of-frame onsets.
    alteration: bool,
    /// Slide events (edge-coherent shift instead of a full move).
    slide: bool,
}

/// A shape's occurrence count + the songs it appeared in (for cross-song reuse).
#[derive(Default)]
struct ShapeEntry {
    count: u64,
    songs: HashSet<u32>,
}

/// Channel identity for the worst-channels listing (built once; index-aligned with every
/// variant's `FrameStats::channel_counts`).
struct ChannelMeta {
    song: String,
    channel: usize,
    instrument: String,
}

/// Corpus accumulators for one analyzer configuration.
#[derive(Default)]
struct FrameStats {
    /// Note-bearing melodic channels analyzed.
    channels: u64,
    /// Musical steps scanned (including silent ones).
    musical_steps: u64,
    /// Musical steps with ≥ 1 onset.
    onset_musical_steps: u64,
    /// Total struck keys.
    onsets: u64,
    /// Frame rebuilds (includes each channel's initial placement — see `initial_moves`).
    moves: u64,
    /// Channel-initial placements (subset of `moves`; no Δbass, no real "change").
    initial_moves: u64,
    /// In-place frame growths.
    extends: u64,
    /// Edge-coherent shifts (slide variants only).
    slides: u64,
    /// Σ positions evicted over slides (mean = shift magnitude in positions).
    slide_evicted: u64,
    /// Σ |Δ bass| over slides (semitones).
    slide_dist: f64,
    /// Out-of-frame onsets absorbed by the ±1 hatch (alteration variants only).
    alterations: u64,
    /// Alterations whose absolute pitch class is in the channel's core pc-set (scale
    /// material — the hatch doing structural work, not chromatic escapes).
    alt_in_core: u64,
    /// Simultaneous onsets beyond `fingers` dropped at a move (highest-first).
    overflow_dropped: u64,
    /// Σ |Δ bass anchor| over non-initial moves (semitones) + its count.
    move_dist: f64,
    move_dist_n: u64,
    /// Onset musical steps served by each frame before ANY event changed it.
    seg_lens: Vec<u32>,
    /// Onset musical steps between MOVES (extends/slides don't close a hand-region run).
    move_runs: Vec<u32>,
    /// `[size]` = frame events that produced a frame of that many positions.
    frame_size_hist: Vec<u64>,
    /// Concrete frames (absolute key tuples) → occurrence count (vocab size readout).
    concrete: HashMap<Vec<u8>, u64>,
    /// Shapes (successive intervals — transposition-invariant) → count + song set.
    shapes: HashMap<Vec<u8>, ShapeEntry>,
    /// Shapes with quant-binned intervals ([`bin_interval`]) → count: the ladder's
    /// side rung pricing the coarsening of large leaps.
    shape_binned: HashMap<Vec<u8>, u64>,
    /// Pc-sets (intervals from bass mod 12, sorted, deduped) → count.
    pcsets: HashMap<Vec<u8>, u64>,
    /// Set classes (canonical cyclic-interval necklaces, [`interval_necklace`]) → count:
    /// the rotation fold of the ladder.
    necklace: HashMap<Vec<u8>, u64>,
    /// Prime forms (necklace ∧ inverted necklace, [`prime_necklace`]) → count: the T·I
    /// fold — measurement only, never a representation choice.
    prime: HashMap<Vec<u8>, u64>,
    /// Pc-set + bass-octave byte (`100 + octave`) → count: the anchored factor.
    pcset_reg: HashMap<Vec<u8>, u64>,
    /// Extend command symbols (per added pitch: quant-binned signed interval to the
    /// nearest pre-extend member) → count.
    cmd_extend: HashMap<Vec<u8>, u64>,
    /// Slide command symbols (direction byte + per admitted pitch: quant-binned
    /// interval past the old edge) → count.
    cmd_slide: HashMap<Vec<u8>, u64>,
    /// Move command symbols, non-initial only (quant-binned Δbass + the new frame's
    /// binned shape) → count.
    cmd_move: HashMap<Vec<u8>, u64>,
    /// Per onset musical step press bitmask over frame positions → count.
    press: HashMap<u16, u64>,
    /// Per channel `(onsets, events)` — index-aligned with the driver's `ChannelMeta` list.
    channel_counts: Vec<(u64, u64)>,
    /// `[event class][relation]` transition counts: rows [`TR_EXTEND`]/[`TR_SLIDE`]/
    /// [`TR_MOVE`] (moves non-initial); columns same-shape(T) / same-necklace(rot) /
    /// same-prime(inv) / new-prime.
    trans: [[u64; 4]; 3],
    /// Alterations whose pc is in the running collection at that musical step (two-level
    /// probe).
    alt_in_coll: u64,
    /// Frame-event out-pitches (post-hatch, non-initial events) + those in-collection.
    out_pitches: u64,
    out_in_coll: u64,
    /// The same two probe counters against the SONG-level pooled collection.
    alt_in_song: u64,
    out_in_song: u64,
}

/// Corpus accumulators for one running-collection tracker capacity.
#[derive(Default)]
struct CollectionStats {
    channels: u64,
    onsets: u64,
    /// Collection rebuilds = MODULATIONS (includes each channel's initial, see `initial`).
    moves: u64,
    initial: u64,
    /// In-place collection growths (a new degree admitted without a modulation).
    extends: u64,
    /// Collection classes at events: necklace (rotation fold) and prime (T·I fold).
    classes: HashMap<Vec<u8>, u64>,
    primes: HashMap<Vec<u8>, u64>,
    /// `[size]` = events that produced a collection of that many pcs.
    size_hist: Vec<u64>,
    /// Time-weighted occupancy: onset musical steps spent under each SETTLED segment
    /// collection's class (necklace / prime) — the accretion-smear-free vocabulary.
    occupancy: HashMap<Vec<u8>, u64>,
    occupancy_prime: HashMap<Vec<u8>, u64>,
}

/// Per-musical-step outputs of one [`track_collection`] pass over a channel.
struct CollectionTrace {
    /// Probe masks for the two-level probe (PRE-move on non-initial modulation musical
    /// steps).
    probe: Vec<u16>,
    /// Post-update collection at each musical step.
    post: Vec<u16>,
    /// Whether a modulation (collection move) fired at this musical step.
    moved: Vec<bool>,
}

/// Scan the corpus directory `corpus` and report the frame segmentation statistics for every
/// (slide × alteration-hatch × lookahead) configuration. See the module docs.
pub async fn frame_analysis(
    corpus: &std::path::Path,
    note_sequence_config: &NoteSequenceConfig,
    io_config: &IoConfig,
) -> crate::Result<()> {
    let fingers = io_config.note_on_fingers;
    assert!(fingers <= 16, "press bitmask is u16");
    let mut variants: Vec<(FrameParams, FrameStats)> = Vec::new();
    for slide in [false, true] {
        for alteration in [false, true] {
            for lookahead in LOOKAHEADS {
                variants.push((
                    FrameParams {
                        fingers,
                        lookahead,
                        alteration,
                        slide,
                    },
                    FrameStats::default(),
                ));
            }
        }
    }
    // degree-space variants: same cascade on the degree line; the hatch is N/A there
    // (a scale step IS ±1 degree — absorbing it would erase genuine melody).
    let mut degree_variants: Vec<(FrameParams, FrameStats)> = Vec::new();
    for slide in [false, true] {
        for lookahead in LOOKAHEADS {
            degree_variants.push((
                FrameParams {
                    fingers,
                    lookahead,
                    alteration: false,
                    slide,
                },
                FrameStats::default(),
            ));
        }
    }
    let mut channel_meta: Vec<ChannelMeta> = Vec::new();
    let mut coll_stats: Vec<(usize, CollectionStats)> = COLLECTION_CAPS
        .iter()
        .map(|&k| (k, CollectionStats::default()))
        .collect();
    let mut song_coll_stats: Vec<(usize, CollectionStats)> = COLLECTION_CAPS
        .iter()
        .map(|&k| (k, CollectionStats::default()))
        .collect();
    // [n] = songs whose melodic channels use exactly n distinct pcs over the whole song.
    let mut song_pc_hist = [0u64; 13];
    let mut unmapped = 0u64;
    let mut song_count = 0u32;

    let () = tokio::task::block_in_place(|| -> crate::Result<()> {
        for entry in crate::song::corpus::corpus_files(corpus)? {
            let path = entry?;
            let filename = path.file_name().unwrap().to_string_lossy().to_string();
            let bytes = std::fs::read(&path)?;
            let smf = Smf::parse(&bytes)?.make_static();
            let channels = notes_sequence(smf, note_sequence_config, io_config);
            let song_idx = song_count;
            song_count += 1;
            // first pass: per-channel onsets + metadata (the channel analyses run after the
            // song-level tracker so its masks exist).
            let mut melodic_channels: Vec<(Vec<Vec<usize>>, u16)> = Vec::new();
            for (ichannel, channel) in channels.channels.iter().enumerate() {
                if ichannel == 9 || channel.notes.is_empty() {
                    continue; // drums are unpitched — frames are meaningless there.
                }
                let onsets = channel_onsets(channel.notes.iter().map(|t| t.note_on.as_slice()));
                if onsets.iter().all(|o| o.is_empty()) {
                    continue;
                }
                let core_pcs = core_pc_mask(&onsets, CORE_COVERAGE);
                channel_meta.push(ChannelMeta {
                    song: filename.clone(),
                    channel: ichannel,
                    instrument: channel
                        .notes
                        .iter()
                        .find_map(|t| t.get_instrument())
                        .map(|i| i.0.to_string())
                        .unwrap_or_else(|| "-".into()),
                });
                melodic_channels.push((onsets, core_pcs));
            }
            if melodic_channels.is_empty() {
                continue;
            }
            // song-level pooled stream: the ambient-scale view (measurement only — io
            // stays in-stream; no per-song anything).
            let pooled = pool_onsets(melodic_channels.iter().map(|(o, _c)| o.as_slice()));
            let mut song_masks: Vec<u16> = Vec::new();
            for (cap, cs) in song_coll_stats.iter_mut() {
                let trace = track_collection(&pooled, *cap, COLLECTION_LOOKAHEAD, cs);
                let finals = segment_final_masks(&trace);
                for (t, o) in pooled.iter().enumerate() {
                    if !o.is_empty() && finals[t] != 0 {
                        record_occupancy(finals[t], cs);
                    }
                }
                if *cap == CANONICAL_COLLECTION_CAP {
                    song_masks = trace.probe;
                }
            }
            let song_pcs = pooled
                .iter()
                .flatten()
                .fold(0u16, |m, &p| m | 1 << ((p - 1) % 12));
            song_pc_hist[song_pcs.count_ones() as usize] += 1;
            // second pass: per-channel trackers + analyses.
            for (onsets, core_pcs) in &melodic_channels {
                let mut masks: Vec<u16> = Vec::new();
                let mut canonical_finals: Vec<u16> = Vec::new();
                for (cap, cs) in coll_stats.iter_mut() {
                    let trace = track_collection(onsets, *cap, COLLECTION_LOOKAHEAD, cs);
                    let finals = segment_final_masks(&trace);
                    // time-weighted occupancy: onset musical steps under the settled collection.
                    for (t, o) in onsets.iter().enumerate() {
                        if !o.is_empty() && finals[t] != 0 {
                            record_occupancy(finals[t], cs);
                        }
                    }
                    if *cap == CANONICAL_COLLECTION_CAP {
                        masks = trace.probe;
                        canonical_finals = finals;
                    }
                }
                for (params, stats) in variants.iter_mut() {
                    analyze_channel(
                        onsets,
                        *core_pcs,
                        &masks,
                        &song_masks,
                        song_idx,
                        params,
                        stats,
                    );
                }
                let (donsets, un) = degree_onsets(onsets, &canonical_finals);
                unmapped += un;
                let zeros = vec![0u16; donsets.len()];
                for (params, stats) in degree_variants.iter_mut() {
                    analyze_channel(&donsets, 0, &zeros, &zeros, song_idx, params, stats);
                }
            }
        }
        Ok(())
    })?;

    log::info!("scanned {song_count} songs (ch9/drums excluded)");
    log::info!(
        "=== running-collection tracker, per-CHANNEL (the frame analyzer on pc space; \
         lookahead {COLLECTION_LOOKAHEAD} musical steps; the K={CANONICAL_COLLECTION_CAP} masks \
         feed the probe's CHANNEL column) ===",
    );
    for (cap, cs) in &coll_stats {
        report_collections(*cap, cs);
    }
    log::info!(
        "=== running-collection tracker, SONG-level (all melodic channels pooled per musical step — \
         tests the sparse-channel subset hypothesis; MEASUREMENT only, io stays in-stream; \
         the K={CANONICAL_COLLECTION_CAP} masks feed the probe's SONG column) ===",
    );
    for (cap, cs) in &song_coll_stats {
        report_collections(*cap, cs);
    }
    let pc_hist: Vec<String> = song_pc_hist
        .iter()
        .enumerate()
        .filter(|(_n, c)| **c > 0)
        .map(|(n, &c)| format!("{n}:{c}"))
        .collect();
    log::info!(
        "  song distinct-pc content (melodic channels, whole song; pcs:songs): {}",
        pc_hist.join(" "),
    );
    let headlines: Vec<String> = variants
        .iter()
        .map(|(params, stats)| {
            let ope = report(params, stats);
            format!(
                "[k={} hatch {} slide {}] {ope:.1}",
                params.lookahead,
                if params.alteration { "ON" } else { "OFF" },
                if params.slide { "ON" } else { "OFF" },
            )
        })
        .collect();

    log::info!(
        "=== DEGREE-SPACE window analysis (pitch → octave·|C| + rank + 1 on the \
         K={CANONICAL_COLLECTION_CAP} SETTLED segment collection; accretion churn removed \
         by segment-final masks; hatch N/A — a scale step IS ±1 degree) === unmapped \
         onsets={unmapped} (overflow-dropped pcs)",
    );
    let dheadlines: Vec<String> = degree_variants
        .iter()
        .map(|(params, stats)| {
            let (ope, budget) = report_degree(params, stats);
            format!(
                "[k={} slide {}] {ope:.1} @ {budget:.3} b",
                params.lookahead,
                if params.slide { "ON" } else { "OFF" },
            )
        })
        .collect();

    // frame-hostile channels, flagship variant (k=20, hatch ON, slide ON): the material a
    // V3 rework would struggle with — check for bimodality / a hostile genre before
    // committing.
    let flagship = variants
        .iter()
        .position(|(p, _s)| p.lookahead == 20 && p.alteration && p.slide)
        .expect("flagship variant is constructed above");
    let stats = &variants[flagship].1;
    let mut worst: Vec<(f64, usize)> = stats
        .channel_counts
        .iter()
        .enumerate()
        .filter(|(_i, (on, _ev))| *on >= WORST_MIN_ONSETS)
        .map(|(i, (on, ev))| (*on as f64 / (*ev).max(1) as f64, i))
        .collect();
    worst.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    log::info!(
        "=== frame-hostile channels (flagship k=20 hatch ON slide ON; channels ≥{WORST_MIN_ONSETS} \
         onsets, worst onsets/event; {} qualifying of {}) ===",
        worst.len(),
        stats.channel_counts.len(),
    );
    for (ratio, i) in worst.iter().take(12) {
        let (on, ev) = stats.channel_counts[*i];
        let m = &channel_meta[*i];
        log::info!(
            "  {ratio:5.1} onsets/event  (onsets={on:>6}, events={ev:>5})  ch={:>2} instr={:>3}  {}",
            m.channel,
            m.instrument,
            m.song,
        );
    }

    log::info!(
        "=== verdict — ONSETS PER FRAME EVENT (how many notes one hand position serves; \
         ≲ a few = frames churn like notes ⇒ V3 dead, ≳ 10–50 with a factorable reusable \
         alphabet = green light) === {}",
        headlines.join("  |  "),
    );
    log::info!(
        "=== degree-space verdict — ONSETS/EVENT @ frame-command b/onset musical step (compare \
         the pitch-space flagship ≈ 0.83 b) === {}",
        dheadlines.join("  |  "),
    );
    Ok(())
}

/// Per-MUSICAL-STEP settled-collection masks for one channel's musical-step note-on multi-hots —
/// the reference of the trainer's **in-mask probability mass** readout (the canonical
/// K=[`CANONICAL_COLLECTION_CAP`] tracker + [`segment_final_masks`]). MEASUREMENT ONLY
/// by the standing V3 io principle: these masks feed metrics, never io and never the
/// loss — the model must DISCOVER the scale correlation, not be given it.
pub(crate) fn settled_musical_step_masks<'a>(
    note_ons: impl Iterator<Item = &'a [f32]>,
) -> Vec<u16> {
    let onsets = channel_onsets(note_ons);
    let mut stats = CollectionStats::default();
    let trace = track_collection(
        &onsets,
        CANONICAL_COLLECTION_CAP,
        COLLECTION_LOOKAHEAD,
        &mut stats,
    );
    segment_final_masks(&trace)
}

/// Per-musical-step **onset** lists from the note-on multi-hots of a channel. An onset is a
/// key active now that was not active at the previous musical step (ascending; index 0 = the
/// rest sentinel, skipped). Sustains and restrikes are NOT onsets: a restrike keeps its key
/// in the active sets of both musical steps. Held-note pinning falls out of this for free.
fn channel_onsets<'a>(note_ons: impl Iterator<Item = &'a [f32]>) -> Vec<Vec<usize>> {
    let mut prev: BTreeSet<usize> = BTreeSet::new();
    let mut out = Vec::new();
    for multi_hot in note_ons {
        let sounding: BTreeSet<usize> = multi_hot
            .iter()
            .enumerate()
            .skip(1) // skip the rest sentinel at index 0
            .filter(|(_k, v)| **v != 0.)
            .map(|(k, _v)| k)
            .collect();
        out.push(sounding.difference(&prev).copied().collect());
        prev = sounding;
    }
    out
}

/// The channel's **core pc-set** as a 12-bit mask. It takes pitch classes in descending
/// onset-count order (ascending pc as the tie-break) until they cover ≥ `coverage` of the
/// onset mass of the channel. Absolute pitch classes: key class `p` (1..=128) is MIDI key
/// `p−1`, so `pc = (p−1) % 12`.
fn core_pc_mask(onsets: &[Vec<usize>], coverage: f64) -> u16 {
    let mut hist = [0u64; 12];
    let mut total = 0u64;
    for musical_step in onsets {
        for &p in musical_step {
            hist[(p - 1) % 12] += 1;
            total += 1;
        }
    }
    let mut order: Vec<usize> = (0..12).collect();
    order.sort_by_key(|&pc| (std::cmp::Reverse(hist[pc]), pc));
    let target = (total as f64 * coverage).ceil() as u64;
    let mut mask = 0u16;
    let mut cum = 0u64;
    for &pc in &order {
        if cum >= target || hist[pc] == 0 {
            break;
        }
        mask |= 1 << pc;
        cum += hist[pc];
    }
    mask
}

/// Run the frame segmentation over one channel's per-musical-step onset lists. `core_pcs` = the
/// channel's core pc-set (alteration audit); `collection` = the canonical per-CHANNEL
/// running-collection masks and `song_collection` = the canonical SONG-level pooled
/// masks (two-level probe, both columns). See the module docs for the event cascade;
/// every branch here is pinned by a hand-derived test.
fn analyze_channel(
    onsets: &[Vec<usize>],
    core_pcs: u16,
    collection: &[u16],
    song_collection: &[u16],
    song_idx: u32,
    params: &FrameParams,
    stats: &mut FrameStats,
) {
    debug_assert_eq!(onsets.len(), collection.len());
    debug_assert!(onsets.len() <= song_collection.len() || song_collection.is_empty());
    let fingers = params.fingers;
    let mut frame: Vec<usize> = Vec::new(); // ascending, distinct key classes (1..=128)
    let mut seg: u32 = 0; // onset musical steps served by the current frame (any event closes)
    let mut run: u32 = 0; // onset musical steps since the last MOVE (hand-region run)
    let mut channel_onset_count = 0u64;
    let mut channel_events = 0u64;
    let mut any = false;
    for (t, onset) in onsets.iter().enumerate() {
        stats.musical_steps += 1;
        if onset.is_empty() {
            continue; // silence: the hand stays put for free.
        }
        any = true;
        stats.onset_musical_steps += 1;
        stats.onsets += onset.len() as u64;
        channel_onset_count += onset.len() as u64;
        let song_mask = song_collection.get(t).copied().unwrap_or(0);

        // classify this musical step's onsets: in-frame / hatch-absorbed / genuinely out.
        let mut out: Vec<usize> = Vec::new();
        let mut used = vec![false; frame.len()]; // positions claimed by in-frame onsets
        for &p in onset {
            if let Ok(i) = frame.binary_search(&p) {
                used[i] = true;
            } else {
                out.push(p);
            }
        }
        if params.alteration {
            out.retain(|&p| {
                // p ≥ 1 (the rest sentinel is never an onset), so p−1 can't underflow;
                // p−1 preferred over p+1 — deterministic tie-break.
                for q in [p - 1, p + 1] {
                    if let Ok(i) = frame.binary_search(&q)
                        && !used[i]
                    {
                        used[i] = true;
                        stats.alterations += 1;
                        if core_pcs & (1 << ((p - 1) % 12)) != 0 {
                            stats.alt_in_core += 1;
                        }
                        if collection[t] & (1 << ((p - 1) % 12)) != 0 {
                            stats.alt_in_coll += 1;
                        }
                        if song_mask & (1 << ((p - 1) % 12)) != 0 {
                            stats.alt_in_song += 1;
                        }
                        return false;
                    }
                }
                true
            });
        }

        // two-level probe: frame-stressing out-pitches (post-hatch, non-initial events)
        // classified against the running collection — the mass degree-presses absorb.
        if !frame.is_empty() {
            for &p in &out {
                stats.out_pitches += 1;
                if collection[t] & (1 << ((p - 1) % 12)) != 0 {
                    stats.out_in_coll += 1;
                }
                if song_mask & (1 << ((p - 1) % 12)) != 0 {
                    stats.out_in_song += 1;
                }
            }
        }

        if !out.is_empty() {
            // frame event (= exactly one io change in V3, a single stack tick).
            if !frame.is_empty() {
                stats.seg_lens.push(seg);
            }
            seg = 0;
            channel_events += 1;
            let initial = frame.is_empty();
            let over = frame.len() + out.len() > fingers;
            // slide precondition: all out onsets beyond ONE edge, and the shift keeps
            // at least one old position (else it's a full relocation = a move).
            let evict = frame.len() + out.len() - fingers.min(frame.len() + out.len());
            let up = !initial && out.iter().all(|&p| p > *frame.last().unwrap());
            let down = !initial && out.iter().all(|&p| p < frame[0]);
            if !initial && !over {
                // extend: the out onsets fit in place — the hand stretches, no relocation.
                // command symbol: per added pitch, its interval to the nearest member of
                // the PRE-extend frame (captured before the mutation).
                let sym: Vec<u8> = out
                    .iter()
                    .map(|&p| quant_delta(nearest_member_delta(p, &frame)))
                    .collect();
                *stats.cmd_extend.entry(sym).or_insert(0) += 1;
                let old_sig = frame_sig(&frame);
                frame.extend_from_slice(&out);
                frame.sort_unstable();
                stats.extends += 1;
                stats.trans[TR_EXTEND][relation(&old_sig, &frame_sig(&frame))] += 1;
            } else if params.slide && (up || down) && evict < frame.len() {
                // slide: shift the hand — evict from the edge opposite the new material.
                // command symbol: direction + per admitted pitch, its interval past the
                // OLD edge (captured before the mutation).
                let mut sym = vec![u8::from(up)];
                if up {
                    let top = *frame.last().unwrap();
                    sym.extend(out.iter().map(|&p| quant_delta((p - top) as i32)));
                } else {
                    let bot = frame[0];
                    sym.extend(out.iter().map(|&p| quant_delta((bot - p) as i32)));
                }
                *stats.cmd_slide.entry(sym).or_insert(0) += 1;
                let old_sig = frame_sig(&frame);
                let old_bass = frame[0];
                if up {
                    frame.drain(..evict);
                } else {
                    frame.truncate(frame.len() - evict);
                }
                frame.extend_from_slice(&out);
                frame.sort_unstable();
                stats.slides += 1;
                stats.slide_evicted += evict as u64;
                stats.slide_dist += (frame[0] as f64 - old_bass as f64).abs();
                stats.trans[TR_SLIDE][relation(&old_sig, &frame_sig(&frame))] += 1;
            } else {
                // move: rebuild from this musical step's onsets, then pre-position over the
                // material of the next `lookahead` musical steps (earliest-first) up to
                // capacity.
                if !initial {
                    stats.move_runs.push(run);
                }
                run = 0;
                let old_sig = (!initial).then(|| frame_sig(&frame));
                let old_bass = frame.first().copied();
                let mut nf: Vec<usize> = onset.clone();
                if nf.len() > fingers {
                    stats.overflow_dropped += (nf.len() - fingers) as u64;
                    nf.truncate(fingers); // onsets are ascending ⇒ drops the highest
                }
                'fill: for future in onsets.iter().take(t + 1 + params.lookahead).skip(t + 1) {
                    for &p in future {
                        if nf.len() == fingers {
                            break 'fill;
                        }
                        if !nf.contains(&p) {
                            nf.push(p);
                        }
                    }
                }
                nf.sort_unstable();
                if let (Some(ob), Some(&nb)) = (old_bass, nf.first()) {
                    stats.move_dist += (nb as f64 - ob as f64).abs();
                    stats.move_dist_n += 1;
                    // non-initial move command: quant-binned Δbass + the new frame's
                    // binned shape (the compositional respec, accounting-grade).
                    let mut sym = vec![quant_delta(nb as i32 - ob as i32)];
                    sym.extend(nf.windows(2).map(|w| bin_interval((w[1] - w[0]) as u8)));
                    *stats.cmd_move.entry(sym).or_insert(0) += 1;
                }
                frame = nf;
                stats.moves += 1;
                if initial {
                    stats.initial_moves += 1;
                }
                if let Some(old) = old_sig {
                    stats.trans[TR_MOVE][relation(&old, &frame_sig(&frame))] += 1;
                }
            }
            record_frame(&frame, song_idx, stats);
        }

        // press bitmask over the (final) frame's positions: exact members first, then —
        // hatch variants only — alterations claim their ±1 neighbor's bit; overflow-dropped
        // onsets set no bit.
        let mut mask: u16 = 0;
        let mut taken = vec![false; frame.len()];
        for &p in onset {
            if let Ok(i) = frame.binary_search(&p) {
                mask |= 1 << i;
                taken[i] = true;
            }
        }
        if params.alteration {
            for &p in onset {
                if frame.binary_search(&p).is_err() {
                    for q in [p - 1, p + 1] {
                        if let Ok(i) = frame.binary_search(&q)
                            && !taken[i]
                        {
                            taken[i] = true;
                            mask |= 1 << i;
                            break;
                        }
                    }
                }
            }
        }
        *stats.press.entry(mask).or_insert(0) += 1;
        seg += 1;
        run += 1;
    }
    if any {
        stats.channels += 1;
        if seg > 0 {
            stats.seg_lens.push(seg);
        }
        if run > 0 {
            stats.move_runs.push(run);
        }
        stats.channel_counts.push((channel_onset_count, channel_events));
    }
}

/// Record a just-changed frame in the vocabularies + the size histogram. Shape =
/// successive intervals (a single-pitch frame has the empty shape — "a bare hand,
/// anywhere"); pc-set = intervals from the bass mod 12, sorted + deduped; the anchored
/// variant appends the bass octave as `100 + (bass−1)/12` (unambiguous: pc bytes are
/// 0..=11 and exactly one anchor byte is appended).
fn record_frame(frame: &[usize], song_idx: u32, stats: &mut FrameStats) {
    debug_assert!(!frame.is_empty());
    let size = frame.len();
    if size >= stats.frame_size_hist.len() {
        stats.frame_size_hist.resize(size + 1, 0);
    }
    stats.frame_size_hist[size] += 1;
    let concrete: Vec<u8> = frame.iter().map(|&p| p as u8).collect();
    *stats.concrete.entry(concrete).or_insert(0) += 1;
    let shape: Vec<u8> = frame.windows(2).map(|w| (w[1] - w[0]) as u8).collect();
    let shape_b: Vec<u8> = shape.iter().map(|&d| bin_interval(d)).collect();
    *stats.shape_binned.entry(shape_b).or_insert(0) += 1;
    let entry = stats.shapes.entry(shape).or_default();
    entry.count += 1;
    entry.songs.insert(song_idx);
    let bass = frame[0];
    let mut pcs: Vec<u8> = frame.iter().map(|&p| ((p - bass) % 12) as u8).collect();
    pcs.sort_unstable();
    pcs.dedup();
    let neck = interval_necklace(&pcs);
    *stats.prime.entry(prime_necklace(&neck)).or_insert(0) += 1;
    *stats.necklace.entry(neck).or_insert(0) += 1;
    let mut pcr = pcs.clone();
    pcr.push(100 + ((bass - 1) / 12) as u8);
    *stats.pcsets.entry(pcs).or_insert(0) += 1;
    *stats.pcset_reg.entry(pcr).or_insert(0) += 1;
}

/// A frame's (shape, necklace, prime) signature for the transition decomposition. Same
/// derivations as [`record_frame`]; each is a function of the previous (shape → pcs →
/// necklace → prime), so equality checks nest hierarchically.
fn frame_sig(frame: &[usize]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    debug_assert!(!frame.is_empty());
    let shape: Vec<u8> = frame.windows(2).map(|w| (w[1] - w[0]) as u8).collect();
    let bass = frame[0];
    let mut pcs: Vec<u8> = frame.iter().map(|&p| ((p - bass) % 12) as u8).collect();
    pcs.sort_unstable();
    pcs.dedup();
    let neck = interval_necklace(&pcs);
    let prime = prime_necklace(&neck);
    (shape, neck, prime)
}

/// Old→new frame relation, checked hierarchically (same shape ⇒ same necklace ⇒ same
/// prime): 0 = same shape (pure transposition), 1 = same necklace (rotation-related),
/// 2 = same prime (inversion-related), 3 = new prime.
fn relation(old: &(Vec<u8>, Vec<u8>, Vec<u8>), new: &(Vec<u8>, Vec<u8>, Vec<u8>)) -> usize {
    if old.0 == new.0 {
        0
    } else if old.1 == new.1 {
        1
    } else if old.2 == new.2 {
        2
    } else {
        3
    }
}

/// Run the running-collection tracker over one channel: the frame analyzer's extend/move
/// cascade on PC space (collection = bitmask of ≤ `cap` pitch classes; a move = a
/// MODULATION, rebuilt from the musical step's pcs — dropping the highest on overflow — plus a
/// lookahead fill). Returns the per-musical-step [`CollectionTrace`] (probe masks with their
/// pre-/post-move semantics, post-update masks, modulation flags) and accumulates the
/// tracker's corpus stats.
fn track_collection(
    onsets: &[Vec<usize>],
    cap: usize,
    lookahead: usize,
    stats: &mut CollectionStats,
) -> CollectionTrace {
    let mut c: u16 = 0;
    let n = onsets.len();
    let mut trace = CollectionTrace {
        probe: Vec::with_capacity(n),
        post: Vec::with_capacity(n),
        moved: Vec::with_capacity(n),
    };
    let mut any = false;
    for (t, onset) in onsets.iter().enumerate() {
        let mut moved = false;
        let mut probe = c;
        if !onset.is_empty() {
            any = true;
            stats.onsets += onset.len() as u64;
            let musical_step_pcs = onset.iter().fold(0u16, |m, &p| m | 1 << ((p - 1) % 12));
            let new = musical_step_pcs & !c;
            if new != 0 {
                let initial = c == 0;
                if !initial && (c | new).count_ones() as usize <= cap {
                    // extend: a new degree admitted in place — no modulation.
                    c |= new;
                    stats.extends += 1;
                    probe = c;
                } else {
                    // move (modulation): rebuild from this musical step's pcs + lookahead fill.
                    let before = c;
                    let mut nc = musical_step_pcs;
                    while nc.count_ones() as usize > cap {
                        // overflow: drop the highest pc (deterministic; rare).
                        nc &= !(1 << (15 - nc.leading_zeros()));
                    }
                    'fill: for future in onsets.iter().take(t + 1 + lookahead).skip(t + 1) {
                        for &p in future {
                            if nc.count_ones() as usize == cap {
                                break 'fill;
                            }
                            nc |= 1 << ((p - 1) % 12);
                        }
                    }
                    c = nc;
                    moved = true;
                    stats.moves += 1;
                    if initial {
                        stats.initial += 1;
                    }
                    // probe mask: the collection a degree-press io could have addressed
                    // WITHOUT this modulation (initial placements have no "before").
                    probe = if initial { c } else { before };
                }
                record_collection(c, stats);
            }
        }
        trace.probe.push(probe);
        trace.post.push(c);
        trace.moved.push(moved);
    }
    if any {
        stats.channels += 1;
    }
    trace
}

/// Pool several channels' per-musical-step onset lists into one SONG-level stream: per
/// musical step, the union of all channels' onsets (sorted, deduped). Channels may be ragged;
/// the pooled length is the longest channel's.
fn pool_onsets<'a>(channels: impl Iterator<Item = &'a [Vec<usize>]>) -> Vec<Vec<usize>> {
    let mut pooled: Vec<Vec<usize>> = Vec::new();
    for channel in channels {
        if channel.len() > pooled.len() {
            pooled.resize(channel.len(), Vec::new());
        }
        for (t, onset) in channel.iter().enumerate() {
            pooled[t].extend_from_slice(onset);
        }
    }
    for musical_step in pooled.iter_mut() {
        musical_step.sort_unstable();
        musical_step.dedup();
    }
    pooled
}

/// Per-musical-step SETTLED segment collections. A backward pass replaces each accretion
/// stage with the final (fully-grown) mask of its modulation segment. So degree mappings only
/// shift at real modulations, never at extends. A segment starts at each `moved` musical step.
fn segment_final_masks(trace: &CollectionTrace) -> Vec<u16> {
    let n = trace.post.len();
    let mut finals = vec![0u16; n];
    let Some(&last) = trace.post.last() else {
        return finals;
    };
    let mut carry = last;
    for t in (0..n).rev() {
        finals[t] = carry;
        if trace.moved[t] && t > 0 {
            carry = trace.post[t - 1];
        }
    }
    finals
}

/// Record one onset musical step of time-weighted occupancy under a settled collection mask.
fn record_occupancy(mask: u16, stats: &mut CollectionStats) {
    debug_assert_ne!(0, mask);
    let pcs: Vec<u8> = (0..12u8).filter(|i| mask & (1 << i) != 0).collect();
    let rel: Vec<u8> = pcs.iter().map(|&pc| pc - pcs[0]).collect();
    let neck = interval_necklace(&rel);
    *stats
        .occupancy_prime
        .entry(prime_necklace(&neck))
        .or_insert(0) += 1;
    *stats.occupancy.entry(neck).or_insert(0) += 1;
}

/// Map a channel's onsets into DEGREE space against the settled segment collections:
/// pitch `p` (key class) → `octave·|C| + rank(pc in C) + 1` (1-based; monotone in
/// pitch). Pcs outside the settled collection (overflow-dropped at a modulation) are
/// skipped and counted as unmapped. Returns `(degree onsets, unmapped)`.
fn degree_onsets(onsets: &[Vec<usize>], finals: &[u16]) -> (Vec<Vec<usize>>, u64) {
    debug_assert_eq!(onsets.len(), finals.len());
    let mut out = Vec::with_capacity(onsets.len());
    let mut unmapped = 0u64;
    for (t, onset) in onsets.iter().enumerate() {
        let mask = finals[t];
        let n = mask.count_ones() as usize;
        let mut musical_step = Vec::with_capacity(onset.len());
        for &p in onset {
            let pc = (p - 1) % 12;
            if mask & (1 << pc) == 0 {
                unmapped += 1;
                continue;
            }
            let rank = (mask & ((1u16 << pc) - 1)).count_ones() as usize;
            musical_step.push((p - 1) / 12 * n + rank + 1);
        }
        out.push(musical_step);
    }
    (out, unmapped)
}

/// Record a just-changed collection's class (necklace + prime) and size.
fn record_collection(c: u16, stats: &mut CollectionStats) {
    let pcs: Vec<u8> = (0..12u8).filter(|i| c & (1 << i) != 0).collect();
    let size = pcs.len();
    if size >= stats.size_hist.len() {
        stats.size_hist.resize(size + 1, 0);
    }
    stats.size_hist[size] += 1;
    // anchor at the lowest pc — the rotation fold makes the anchor choice immaterial.
    let rel: Vec<u8> = pcs.iter().map(|&pc| pc - pcs[0]).collect();
    let neck = interval_necklace(&rel);
    *stats.primes.entry(prime_necklace(&neck)).or_insert(0) += 1;
    *stats.classes.entry(neck).or_insert(0) += 1;
}

/// Ascending frame interval → a small bin: exact within an octave (1..=12), `13` for
/// 13..=24, `14` beyond — prices coarsening large leaps in shapes/move commands.
fn bin_interval(d: u8) -> u8 {
    if d <= 12 {
        d
    } else if d <= 24 {
        13
    } else {
        14
    }
}

/// Signed interval from pitch `p` to its nearest member of `frame` (ascending,
/// non-empty). Equidistant ties prefer the LOWER member (first minimal |Δ| wins while
/// scanning ascending) — deterministic.
fn nearest_member_delta(p: usize, frame: &[usize]) -> i32 {
    let mut best: Option<(u32, i32)> = None;
    for &m in frame {
        let d = p as i32 - m as i32;
        let a = d.unsigned_abs();
        if best.is_none_or(|(ba, _bd)| a < ba) {
            best = Some((a, d));
        }
    }
    best.expect("frame is non-empty").1
}

/// **Rotation fold (set class)**: the canonical cyclic-interval necklace of a
/// bass-anchored pc-set (sorted, deduped, starts at 0). The cyclic successive-interval
/// vector (summing to 12; a single pc → `[12]`) is rotation-covariant with the choice
/// of anchor, so its lexicographically minimal rotation is a canonical representative
/// of the pc-set's transposition+rotation class — e.g. the C-major triad anchored at C
/// `{0,4,7}` and at E `{0,3,8}` both fold to `(3,5,4)`.
fn interval_necklace(pcs: &[u8]) -> Vec<u8> {
    debug_assert!(!pcs.is_empty() && pcs[0] == 0);
    let mut iv: Vec<u8> = pcs.windows(2).map(|w| w[1] - w[0]).collect();
    iv.push(12 - pcs[pcs.len() - 1]); // wrap back to the anchor
    canonical_rotation(&iv)
}

/// Lexicographically minimal rotation of a cyclic byte string (necklace canonical form).
fn canonical_rotation(iv: &[u8]) -> Vec<u8> {
    let n = iv.len();
    let mut best: Option<Vec<u8>> = None;
    for r in 0..n {
        let rot: Vec<u8> = (0..n).map(|i| iv[(r + i) % n]).collect();
        if best.as_ref().is_none_or(|b| rot < *b) {
            best = Some(rot);
        }
    }
    best.expect("necklace is non-empty")
}

/// **T·I fold (prime form)**: inversion reverses the cyclic interval vector, so the
/// prime form is the lexicographic min of the necklace and its reversed-then-canonical
/// twin. ⚠️Measurement only: this conflates major and minor triads (both `(3,4,5)`).
fn prime_necklace(neck: &[u8]) -> Vec<u8> {
    let mut rev = neck.to_vec();
    rev.reverse();
    let rev_canon = canonical_rotation(&rev);
    if rev_canon < neck.to_vec() {
        rev_canon
    } else {
        neck.to_vec()
    }
}

/// Perplexity `2^H` of an occurrence-count distribution (0 if empty).
fn ppl(counts: impl Iterator<Item = u64> + Clone) -> f64 {
    let total: u64 = counts.clone().sum();
    if total == 0 {
        return 0.;
    }
    let t = total as f64;
    counts
        .filter(|&c| c > 0)
        .map(|c| {
            let p = c as f64 / t;
            -p * p.log2()
        })
        .sum::<f64>()
        .exp2()
}

/// Nearest-rank percentile of a sorted slice (0 if empty).
fn percentile(sorted: &[u32], q: f64) -> u32 {
    if sorted.is_empty() {
        return 0;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// Nearest-rank percentile of a sorted f64 slice (0 if empty).
fn fpercentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// One transition row as `T x% / rot x% / inv x% / new-prime x% (n=…)`.
fn rel_str(row: &[u64; 4]) -> String {
    let n: u64 = row.iter().sum();
    if n == 0 {
        return "—".into();
    }
    let pct = |i: usize| row[i] as f64 / n as f64 * 100.;
    format!(
        "T {:.1}% / rot {:.1}% / inv {:.1}% / new-prime {:.1}% (n={n})",
        pct(0),
        pct(1),
        pct(2),
        pct(3),
    )
}

/// Emit one collection tracker's corpus report.
fn report_collections(cap: usize, stats: &CollectionStats) {
    let events = stats.moves + stats.extends;
    let mut counts: Vec<u64> = stats.classes.values().copied().collect();
    counts.sort_unstable_by(|a, b| b.cmp(a));
    let total: u64 = counts.iter().sum();
    let topn = |n: usize| counts.iter().take(n).sum::<u64>() as f64 / total.max(1) as f64 * 100.;
    let sizes: Vec<String> = stats
        .size_hist
        .iter()
        .enumerate()
        .filter(|(_s, c)| **c > 0)
        .map(|(s, &c)| format!("{s}:{:.1}%", c as f64 / events.max(1) as f64 * 100.))
        .collect();
    log::info!(
        "  K={cap}: modulations={} [initial {}], extends={} → onsets/modulation={:.1}, \
         onsets/event={:.1}; classes: necklace vocab={} ppl {:.1} (top-1 {:.1}%, top-3 \
         {:.1}%), prime vocab={} ppl {:.1}; sizes at events: {}",
        stats.moves,
        stats.initial,
        stats.extends,
        stats.onsets as f64 / stats.moves.max(1) as f64,
        stats.onsets as f64 / events.max(1) as f64,
        stats.classes.len(),
        ppl(stats.classes.values().copied()),
        topn(1),
        topn(3),
        stats.primes.len(),
        ppl(stats.primes.values().copied()),
        sizes.join(" "),
    );
    let mut occ: Vec<u64> = stats.occupancy.values().copied().collect();
    occ.sort_unstable_by(|a, b| b.cmp(a));
    let occ_total: u64 = occ.iter().sum();
    let occ_top =
        |n: usize| occ.iter().take(n).sum::<u64>() as f64 / occ_total.max(1) as f64 * 100.;
    log::info!(
        "       time-weighted occupancy (onset musical steps under the SETTLED segment \
         collection — accretion-smear-free): necklace vocab={} ppl {:.1} (top-1 {:.1}%, \
         top-3 {:.1}%, top-10 {:.1}%); prime vocab={} ppl {:.1}",
        stats.occupancy.len(),
        ppl(stats.occupancy.values().copied()),
        occ_top(1),
        occ_top(3),
        occ_top(10),
        stats.occupancy_prime.len(),
        ppl(stats.occupancy_prime.values().copied()),
    );
}

/// Emit one DEGREE-SPACE configuration's slim report (only the fields that are
/// meaningful on the degree line: events, segments/runs, degree-shapes, presses, and
/// the command accounting — the pitch-semantic readouts (pc-sets, ladder, factored,
/// two-level probe) don't apply). Returns `(onsets/event, frame-command b/onset musical step)`
/// for the degree verdict line.
fn report_degree(params: &FrameParams, stats: &FrameStats) -> (f64, f64) {
    let events = stats.moves + stats.extends + stats.slides;
    let ope = stats.onsets as f64 / events.max(1) as f64;
    log::info!(
        "=== degree-space [lookahead={} musical steps, slide {}] ===",
        params.lookahead,
        if params.slide { "ON" } else { "OFF" },
    );
    log::info!(
        "  frame events={events} (moves={} [channel-initial {}], slides={}, extends={}) → \
         ONSETS/EVENT={ope:.1} (onsets={})",
        stats.moves,
        stats.initial_moves,
        stats.slides,
        stats.extends,
        stats.onsets,
    );
    let mut segs = stats.seg_lens.clone();
    segs.sort_unstable();
    let seg_mean = segs.iter().map(|&s| s as f64).sum::<f64>() / segs.len().max(1) as f64;
    let mut runs = stats.move_runs.clone();
    runs.sort_unstable();
    let run_mean = runs.iter().map(|&s| s as f64).sum::<f64>() / runs.len().max(1) as f64;
    log::info!(
        "  segments: mean={seg_mean:.1} p50={} p90={}; hand-region runs: mean={run_mean:.1} \
         p50={} p90={} p99={}{}",
        percentile(&segs, 0.50),
        percentile(&segs, 0.90),
        percentile(&runs, 0.50),
        percentile(&runs, 0.90),
        percentile(&runs, 0.99),
        if params.slide {
            format!(
                "; slides mean evicted {:.2} pos, |Δbass-degree| mean {:.1}",
                stats.slide_evicted as f64 / stats.slides.max(1) as f64,
                stats.slide_dist / stats.slides.max(1) as f64,
            )
        } else {
            String::new()
        },
    );
    let ppl_press = ppl(stats.press.values().copied());
    log::info!(
        "  degree-shapes: vocab={} (ppl {:.1}); frame sizes p(8)={:.1}%; press patterns: \
         vocab={}, ppl={ppl_press:.1}",
        stats.shapes.len(),
        ppl(stats.shapes.values().map(|e| e.count)),
        stats.frame_size_hist.get(8).copied().unwrap_or(0) as f64 / events.max(1) as f64 * 100.,
        stats.press.len(),
    );
    let os = stats.onset_musical_steps.max(1) as f64;
    let none = stats.onset_musical_steps - (stats.moves + stats.extends + stats.slides);
    let h_class: f64 = [none, stats.extends, stats.slides, stats.moves]
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / os;
            -p * p.log2()
        })
        .sum();
    let ppl_ce = ppl(stats.cmd_extend.values().copied());
    let ppl_cs = ppl(stats.cmd_slide.values().copied());
    let ppl_cm = ppl(stats.cmd_move.values().copied());
    let amort = |count: u64, p: f64| count as f64 / os * p.max(1.).log2();
    let total = h_class
        + amort(stats.extends, ppl_ce)
        + amort(stats.slides, ppl_cs)
        + amort(stats.moves - stats.initial_moves, ppl_cm);
    log::info!(
        "  command accounting: class-select H={h_class:.3} b; extend vocab={} ppl {ppl_ce:.1}, \
         slide vocab={} ppl {ppl_cs:.1}, move[non-init] vocab={} ppl {ppl_cm:.1} → \
         frame-command total ≈ {total:.3} b/onset musical step (+ press {:.2} b)",
        stats.cmd_extend.len(),
        stats.cmd_slide.len(),
        stats.cmd_move.len(),
        ppl_press.max(1.).log2(),
    );
    (ope, total)
}

/// Emit one configuration's report; returns its onsets-per-event headline for the
/// cross-variant verdict line.
fn report(params: &FrameParams, stats: &FrameStats) -> f64 {
    let events = stats.moves + stats.extends + stats.slides;
    let ope = stats.onsets as f64 / events.max(1) as f64;
    let ospe = stats.onset_musical_steps as f64 / events.max(1) as f64;
    log::info!(
        "=== hand-frame analysis [lookahead={} musical steps, alteration hatch {}, slide {}] ===",
        params.lookahead,
        if params.alteration { "ON" } else { "OFF" },
        if params.slide { "ON" } else { "OFF" },
    );
    log::info!(
        "  channels={}, musical steps={}, onset musical steps={}, onsets={}",
        stats.channels,
        stats.musical_steps,
        stats.onset_musical_steps,
        stats.onsets,
    );
    log::info!(
        "  frame events={events} (moves={} [channel-initial {}], slides={}, extends={}) → \
         ONSETS/EVENT={ope:.1}, onset musical steps/event={ospe:.1}",
        stats.moves,
        stats.initial_moves,
        stats.slides,
        stats.extends,
    );
    let mut segs = stats.seg_lens.clone();
    segs.sort_unstable();
    let seg_mean = segs.iter().map(|&s| s as f64).sum::<f64>() / segs.len().max(1) as f64;
    log::info!(
        "  segments (onset musical steps under one frame): mean={seg_mean:.1} p50={} p90={} p99={} max={}",
        percentile(&segs, 0.50),
        percentile(&segs, 0.90),
        percentile(&segs, 0.99),
        segs.last().copied().unwrap_or(0),
    );
    let mut runs = stats.move_runs.clone();
    runs.sort_unstable();
    let run_mean = runs.iter().map(|&s| s as f64).sum::<f64>() / runs.len().max(1) as f64;
    log::info!(
        "  hand-region runs (onset musical steps between MOVES; slides/extends crawl within a run): \
         mean={run_mean:.1} p50={} p90={} p99={} max={}",
        percentile(&runs, 0.50),
        percentile(&runs, 0.90),
        percentile(&runs, 0.99),
        runs.last().copied().unwrap_or(0),
    );
    if params.slide {
        log::info!(
            "  slides={} (mean evicted {:.2} positions, |Δbass| mean {:.1} st)",
            stats.slides,
            stats.slide_evicted as f64 / stats.slides.max(1) as f64,
            stats.slide_dist / stats.slides.max(1) as f64,
        );
    }
    let alt_audit = if params.alteration {
        format!(
            " [audit: in-core (scale) {:.1}%, chromatic {:.1}%]",
            stats.alt_in_core as f64 / stats.alterations.max(1) as f64 * 100.,
            (stats.alterations - stats.alt_in_core) as f64 / stats.alterations.max(1) as f64 * 100.,
        )
    } else {
        String::new()
    };
    log::info!(
        "  alterations={} ({:.2}% of onsets){alt_audit}, overflow-dropped={} ({:.3}% of onsets), \
         move |Δbass| mean={:.1} st",
        stats.alterations,
        stats.alterations as f64 / stats.onsets.max(1) as f64 * 100.,
        stats.overflow_dropped,
        stats.overflow_dropped as f64 / stats.onsets.max(1) as f64 * 100.,
        stats.move_dist / stats.move_dist_n.max(1) as f64,
    );
    let sizes: Vec<String> = stats
        .frame_size_hist
        .iter()
        .enumerate()
        .filter(|(_s, c)| **c > 0)
        .map(|(s, &c)| format!("{s}:{:.1}%", c as f64 / events.max(1) as f64 * 100.))
        .collect();
    log::info!(
        "  frame sizes at events (positions: % of events): {}",
        sizes.join(" ")
    );
    log::info!(
        "  transitions (old→new frame relation): extend {}; slide {}; move[non-init] {}",
        rel_str(&stats.trans[TR_EXTEND]),
        rel_str(&stats.trans[TR_SLIDE]),
        rel_str(&stats.trans[TR_MOVE]),
    );
    log::info!(
        "  two-level probe (K={CANONICAL_COLLECTION_CAP}): vs the CHANNEL collection — \
         alterations in-collection {:.1}% of {}, frame-event out-pitches {:.1}% of {}; \
         vs the SONG collection — alterations {:.1}%, out-pitches {:.1}%",
        stats.alt_in_coll as f64 / stats.alterations.max(1) as f64 * 100.,
        stats.alterations,
        stats.out_in_coll as f64 / stats.out_pitches.max(1) as f64 * 100.,
        stats.out_pitches,
        stats.alt_in_song as f64 / stats.alterations.max(1) as f64 * 100.,
        stats.out_in_song as f64 / stats.out_pitches.max(1) as f64 * 100.,
    );
    let ppl_shape = ppl(stats.shapes.values().map(|e| e.count));
    let ppl_pcs = ppl(stats.pcsets.values().copied());
    let ppl_pcr = ppl(stats.pcset_reg.values().copied());
    log::info!(
        "  vocab: concrete={}, shapes={} (ppl {ppl_shape:.1}), pc-sets={} (ppl {ppl_pcs:.1})",
        stats.concrete.len(),
        stats.shapes.len(),
        stats.pcsets.len(),
    );
    log::info!(
        "  factored: pc-set ppl {ppl_pcs:.1} × voicing (shape|pc-set, exact — a shape \
         determines its pc-set) ppl {:.1}; bass-octave anchor adds {:.2} bits \
         (pc-set×octave: vocab={}, ppl {ppl_pcr:.1})",
        ppl_shape / ppl_pcs.max(1e-9),
        ppl_pcr.max(1.).log2() - ppl_pcs.max(1.).log2(),
        stats.pcset_reg.len(),
    );
    let ppl_conc = ppl(stats.concrete.values().copied());
    let ppl_shape_b = ppl(stats.shape_binned.values().copied());
    let ppl_neck = ppl(stats.necklace.values().copied());
    let ppl_prime = ppl(stats.prime.values().copied());
    let fold_bits = |from: f64, to: f64| from.max(1.).log2() - to.max(1.).log2();
    log::info!(
        "  symmetry ladder (fold chain; [+b] = bits that fold explains — the \
         weight-sharing budget; T·I is measurement ONLY): concrete {} (ppl {ppl_conc:.1}) \
         → T/shape {} (ppl {ppl_shape:.1}) [+{:.2}] → octave/pc-set {} (ppl {ppl_pcs:.1}) \
         [+{:.2}] → rotation/set-class {} (ppl {ppl_neck:.1}) [+{:.2}] → T·I/prime {} \
         (ppl {ppl_prime:.1}) [+{:.2}]; side: shape quant-binned {} (ppl {ppl_shape_b:.1}) \
         [+{:.2} vs shape]",
        stats.concrete.len(),
        stats.shapes.len(),
        fold_bits(ppl_conc, ppl_shape),
        stats.pcsets.len(),
        fold_bits(ppl_shape, ppl_pcs),
        stats.necklace.len(),
        fold_bits(ppl_pcs, ppl_neck),
        stats.prime.len(),
        fold_bits(ppl_neck, ppl_prime),
        stats.shape_binned.len(),
        fold_bits(ppl_shape, ppl_shape_b),
    );
    let mut by_count: Vec<&ShapeEntry> = stats.shapes.values().collect();
    by_count.sort_by_key(|e| std::cmp::Reverse(e.count));
    let total_ev: u64 = by_count.iter().map(|e| e.count).sum();
    let top10: u64 = by_count.iter().take(10).map(|e| e.count).sum();
    let multi_song: u64 = by_count
        .iter()
        .filter(|e| e.songs.len() >= 2)
        .map(|e| e.count)
        .sum();
    log::info!(
        "  shape reuse: top-10 shapes cover {:.1}% of events; multi-song shapes cover {:.1}%",
        top10 as f64 / total_ev.max(1) as f64 * 100.,
        multi_song as f64 / total_ev.max(1) as f64 * 100.,
    );
    let ppl_press = ppl(stats.press.values().copied());
    log::info!(
        "  press patterns (per onset musical step position bitmask): vocab={}, ppl={ppl_press:.1}",
        stats.press.len(),
    );
    // command accounting: the V3 event-io budget. Class selection (none/extend/slide/
    // move — ≤1 event per onset musical step, so the classes partition onset musical steps) + each
    // class's symbol alphabet, amortized to bits per onset musical step.
    let os = stats.onset_musical_steps.max(1) as f64;
    let none = stats.onset_musical_steps - (stats.moves + stats.extends + stats.slides);
    let h_class: f64 = [none, stats.extends, stats.slides, stats.moves]
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / os;
            -p * p.log2()
        })
        .sum();
    let ppl_ce = ppl(stats.cmd_extend.values().copied());
    let ppl_cs = ppl(stats.cmd_slide.values().copied());
    let ppl_cm = ppl(stats.cmd_move.values().copied());
    let amort = |count: u64, p: f64| count as f64 / os * p.max(1.).log2();
    let b_ext = amort(stats.extends, ppl_ce);
    let b_sli = amort(stats.slides, ppl_cs);
    let b_mov = amort(stats.moves - stats.initial_moves, ppl_cm);
    log::info!(
        "  command accounting: class-select H={h_class:.3} b/onset musical step (none {:.1}% / extend \
         {:.1}% / slide {:.1}% / move {:.1}%); symbols: extend vocab={} ppl {ppl_ce:.1} \
         ({b_ext:.3} b), slide vocab={} ppl {ppl_cs:.1} ({b_sli:.3} b), move[non-init] \
         vocab={} ppl {ppl_cm:.1} ({b_mov:.3} b)",
        none as f64 / os * 100.,
        stats.extends as f64 / os * 100.,
        stats.slides as f64 / os * 100.,
        stats.moves as f64 / os * 100.,
        stats.cmd_extend.len(),
        stats.cmd_slide.len(),
        stats.cmd_move.len(),
    );
    log::info!(
        "  frame-command total ≈ {:.3} b/onset musical step (+ press {:.2} b = log2 press ppl)",
        h_class + b_ext + b_sli + b_mov,
        ppl_press.max(1.).log2(),
    );
    let mut ratios: Vec<f64> = stats
        .channel_counts
        .iter()
        .map(|(on, ev)| *on as f64 / (*ev).max(1) as f64)
        .collect();
    ratios.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    log::info!(
        "  per-channel onsets/event (unweighted over {} channels): p10={:.1} p25={:.1} p50={:.1} \
         p75={:.1} p90={:.1}",
        ratios.len(),
        fpercentile(&ratios, 0.10),
        fpercentile(&ratios, 0.25),
        fpercentile(&ratios, 0.50),
        fpercentile(&ratios, 0.75),
        fpercentile(&ratios, 0.90),
    );
    ope
}

#[cfg(test)]
mod tests;
