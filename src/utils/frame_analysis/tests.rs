//! Tests for the hand-frame analyzer's segmentation logic. Every expected value is
//! hand-derived from the module-doc semantics (onset-driven, extend → slide → move
//! cascade, bounded lookahead fill, ±1 alteration hatch + core-pc audit, drop-highest
//! overflow, hand-region runs, transition decomposition, running-collection probe) —
//! never pinned to what the code returns.

use super::*;

fn params(fingers: usize, lookahead: usize, alteration: bool, slide: bool) -> FrameParams {
    FrameParams {
        fingers,
        lookahead,
        alteration,
        slide,
    }
}

/// An all-zero running-collection mask (the two-level probe disengaged).
fn no_coll(len: usize) -> Vec<u16> {
    vec![0; len]
}

/// A melody inside one 5-pitch set with a big lookahead: the initial placement covers
/// the whole set, so it is the channel's ONLY frame event.
#[test]
fn lookahead_fill_covers_a_whole_set_in_one_initial_move() {
    // C D E F G C D (key classes; distinct musical steps, one onset each).
    let onsets: Vec<Vec<usize>> = vec![
        vec![60],
        vec![62],
        vec![64],
        vec![65],
        vec![67],
        vec![60],
        vec![62],
    ];
    let mut stats = FrameStats::default();
    analyze_channel(
        &onsets,
        0,
        &no_coll(7),
        &no_coll(7),
        0,
        &params(8, 80, false, false),
        &mut stats,
    );

    // one initial move; fill collects 62,64,65,67 (dups skipped) → frame [60,62,64,65,67].
    assert_eq!(1, stats.moves);
    assert_eq!(1, stats.initial_moves);
    assert_eq!(0, stats.extends);
    assert_eq!(0, stats.slides);
    assert_eq!(0, stats.alterations);
    assert_eq!(7, stats.onsets);
    assert_eq!(7, stats.onset_musical_steps);
    assert_eq!(1, stats.channels);
    // the single frame serves all 7 onset musical steps; the hand-region run spans them too.
    assert_eq!(vec![7u32], stats.seg_lens);
    assert_eq!(vec![7u32], stats.move_runs);
    // per-channel capture: 7 onsets over 1 event.
    assert_eq!(vec![(7u64, 1u64)], stats.channel_counts);
    // concrete frame + its shape (successive intervals 2,2,1,2).
    assert_eq!(1, stats.concrete.len());
    assert!(stats.concrete.contains_key(&vec![60u8, 62, 64, 65, 67]));
    assert_eq!(1, stats.shapes.len());
    assert_eq!(1, stats.shapes[&vec![2u8, 2, 1, 2]].count);
    // press bitmasks: positions 0..4 hit as 60,62,64,65,67,60,62 → {1:2, 2:2, 4:1, 8:1, 16:1}.
    assert_eq!(2, stats.press[&0b00001]);
    assert_eq!(2, stats.press[&0b00010]);
    assert_eq!(1, stats.press[&0b00100]);
    assert_eq!(1, stats.press[&0b01000]);
    assert_eq!(1, stats.press[&0b10000]);
    // frame size 5, recorded once.
    assert_eq!(1, stats.frame_size_hist[5]);
    // the only move is channel-initial → no command, no transition, no out-pitch probe.
    assert!(stats.cmd_move.is_empty());
    assert_eq!(0u64, stats.trans.iter().flatten().sum::<u64>());
    assert_eq!(0, stats.out_pitches);
}

/// A short lookahead leaves future material uncovered, so in-reach growth arrives as an
/// extend (not a move), the segment lengths split at the event, and the hand-region run
/// stays unbroken (extends crawl within a run).
#[test]
fn out_of_frame_onset_that_fits_extends_in_place() {
    let onsets: Vec<Vec<usize>> = vec![vec![60], vec![62], vec![64]];
    let mut stats = FrameStats::default();
    analyze_channel(
        &onsets,
        0,
        &no_coll(3),
        &no_coll(3),
        0,
        &params(8, 1, false, false),
        &mut stats,
    );

    // t0: initial move, fill sees only t1 → frame [60,62]. t2: 64 fits → extend.
    assert_eq!(1, stats.moves);
    assert_eq!(1, stats.extends);
    // first frame served t0,t1 (2 onset musical steps); the extended frame served t2 (1).
    assert_eq!(vec![2u32, 1], stats.seg_lens);
    // no non-initial move ⇒ one unbroken hand-region run of all 3 onset musical steps.
    assert_eq!(vec![3u32], stats.move_runs);
    assert_eq!(vec![(3u64, 2u64)], stats.channel_counts);
    // two frame records: [60,62] (shape [2]) and [60,62,64] (shape [2,2]).
    assert_eq!(2, stats.concrete.len());
    assert_eq!(1, stats.shapes[&vec![2u8]].count);
    assert_eq!(1, stats.shapes[&vec![2u8, 2]].count);
    // extend command: 64's nearest pre-extend member is 62, Δ=+2 → quant_delta(2)=6.
    assert_eq!(1, stats.cmd_extend[&vec![6u8]]);
    // the only move is channel-initial → no move command interned.
    assert!(stats.cmd_move.is_empty());
    assert!(stats.cmd_slide.is_empty());
    // transition: old [60,62] pcs {0,2} vs new [60,62,64] pcs {0,2,4} — new prime.
    assert_eq!(1, stats.trans[TR_EXTEND][3]);
}

/// The ±1 hatch absorbs a chromatic neighbor without any frame event, and the audit
/// classifies the absorbed pitch against the channel's core pc-set AND the running
/// collection; with the hatch off the same onset forces a move (the frame is at
/// capacity), whose Δbass is counted.
#[test]
fn alteration_hatch_absorbs_a_chromatic_neighbor_and_audits_its_pitch_class() {
    let onsets: Vec<Vec<usize>> = vec![vec![60, 62, 64], vec![63]];
    // pc of key class 63 = (63−1) % 12 = 2.
    let core_with = 1u16 << 2;
    let core_without = 0u16;

    // hatch ON: 63 alters position 1 (63−1 = 62, preferred and unused) — no event.
    let mut on = FrameStats::default();
    analyze_channel(
        &onsets,
        core_with,
        &no_coll(2),
        &no_coll(2),
        0,
        &params(3, 4, true, false),
        &mut on,
    );
    assert_eq!(1, on.moves); // the initial placement only
    assert_eq!(0, on.extends);
    assert_eq!(1, on.alterations);
    assert_eq!(1, on.alt_in_core); // pc 2 is in the core ⇒ scale material
    assert_eq!(0, on.alt_in_coll); // zero collection mask ⇒ not in-collection
    assert_eq!(vec![2u32], on.seg_lens); // one frame serves both onset musical steps
    // t1's press mask claims the altered neighbor's bit (position 1).
    assert_eq!(1, on.press[&0b010]);
    // t0 pressed all three positions.
    assert_eq!(1, on.press[&0b111]);

    // same run with pc 2 outside the core ⇒ the alteration audits as chromatic — and
    // with pc 2 in the CHANNEL collection (but not the song's) the probe columns split.
    let mut chroma = FrameStats::default();
    analyze_channel(
        &onsets,
        core_without,
        &[0, 1 << 2],
        &no_coll(2),
        0,
        &params(3, 4, true, false),
        &mut chroma,
    );
    assert_eq!(1, chroma.alterations);
    assert_eq!(0, chroma.alt_in_core);
    assert_eq!(1, chroma.alt_in_coll);
    assert_eq!(0, chroma.alt_in_song);

    // hatch OFF: frame [60,62,64] is at capacity (F=3) so 63 can't extend → move.
    let mut off = FrameStats::default();
    analyze_channel(
        &onsets,
        core_with,
        &no_coll(2),
        &no_coll(2),
        0,
        &params(3, 4, false, false),
        &mut off,
    );
    assert_eq!(2, off.moves);
    assert_eq!(1, off.initial_moves);
    assert_eq!(0, off.alterations);
    // the move rebuilt from [63] with nothing ahead to fill → |Δbass| = |63−60| = 3.
    assert_eq!(1, off.move_dist_n);
    assert!((off.move_dist - 3.0).abs() < 1e-9);
    assert_eq!(vec![1u32, 1], off.seg_lens);
    // the non-initial move closes the first hand-region run (1 onset musical step).
    assert_eq!(vec![1u32, 1], off.move_runs);
    // the single-pitch frame has the empty shape ("a bare hand, anywhere").
    assert_eq!(1, off.shapes[&vec![]].count);
    // move command: Δbass=+3 → quant_delta(3)=7; the new 1-pitch frame has no intervals.
    assert_eq!(1, off.cmd_move[&vec![7u8]]);
    // the frame-stressing out-pitch 63 was counted (zero mask ⇒ not in-collection).
    assert_eq!(1, off.out_pitches);
    assert_eq!(0, off.out_in_coll);
}

/// Simultaneous onsets beyond capacity drop the highest at a move and set no press bit.
#[test]
fn overflow_at_a_move_drops_the_highest_and_presses_only_kept_positions() {
    let onsets: Vec<Vec<usize>> = vec![vec![60, 64, 67]];
    let mut stats = FrameStats::default();
    analyze_channel(
        &onsets,
        0,
        &no_coll(1),
        &no_coll(1),
        0,
        &params(2, 4, false, false),
        &mut stats,
    );

    assert_eq!(1, stats.moves);
    assert_eq!(1, stats.overflow_dropped); // 67 dropped, [60,64] kept
    assert!(stats.concrete.contains_key(&vec![60u8, 64]));
    // 60 → bit 0, 64 → bit 1; the dropped 67 sets nothing (hatch off).
    assert_eq!(1, stats.press[&0b11]);
    assert_eq!(vec![1u32], stats.seg_lens);
    assert_eq!(vec![(3u64, 1u64)], stats.channel_counts);
}

/// Material above the frame top slides the hand up: the bass position is evicted, the
/// rest keep their identity, and the hand-region run is NOT broken.
#[test]
fn upward_slide_evicts_the_bass_and_keeps_the_run_unbroken() {
    let onsets: Vec<Vec<usize>> = vec![vec![60, 64, 67], vec![69]];
    let mut stats = FrameStats::default();
    analyze_channel(
        &onsets,
        0,
        &no_coll(2),
        &no_coll(2),
        0,
        &params(3, 4, false, true),
        &mut stats,
    );

    // t0: initial move → [60,64,67] (full). t1: 69 > 67, evict = 3+1−3 = 1 < 3 → slide:
    // drop 60, admit 69 → [64,67,69].
    assert_eq!(1, stats.moves);
    assert_eq!(1, stats.slides);
    assert_eq!(0, stats.extends);
    assert_eq!(1, stats.slide_evicted);
    assert!((stats.slide_dist - 4.0).abs() < 1e-9); // |Δbass| = |64−60|
    assert!(stats.concrete.contains_key(&vec![64u8, 67, 69]));
    assert_eq!(1, stats.shapes[&vec![3u8, 2]].count);
    // both events close frame segments…
    assert_eq!(vec![1u32, 1], stats.seg_lens);
    // …but the slide crawls within ONE hand-region run.
    assert_eq!(vec![2u32], stats.move_runs);
    // t1 presses the slid frame's top position.
    assert_eq!(1, stats.press[&0b100]);
    // slide command: up (1), 69 past the old top 67 by 2 → quant_delta(2)=6.
    assert_eq!(1, stats.cmd_slide[&vec![1u8, 6]]);
    // transition: major triad (prime (3,4,5)) → [64,67,69] (necklace (2,7,3), prime
    // (2,3,7)) — a new prime.
    assert_eq!(1, stats.trans[TR_SLIDE][3]);
    // anchored pc-set records: [0,4,7]@octave (60−1)/12=4 and [0,3,5]@octave (64−1)/12=5.
    assert_eq!(1, stats.pcset_reg[&vec![0u8, 4, 7, 104]]);
    assert_eq!(1, stats.pcset_reg[&vec![0u8, 3, 5, 105]]);
    assert_eq!(vec![(4u64, 2u64)], stats.channel_counts);
}

/// Material below the frame bottom slides the hand down, evicting the top.
#[test]
fn downward_slide_evicts_the_top() {
    let onsets: Vec<Vec<usize>> = vec![vec![60, 64, 67], vec![55]];
    let mut stats = FrameStats::default();
    analyze_channel(
        &onsets,
        0,
        &no_coll(2),
        &no_coll(2),
        0,
        &params(3, 4, false, true),
        &mut stats,
    );

    assert_eq!(1, stats.moves);
    assert_eq!(1, stats.slides);
    assert_eq!(1, stats.slide_evicted); // 67 evicted
    assert!((stats.slide_dist - 5.0).abs() < 1e-9); // |Δbass| = |55−60|
    assert!(stats.concrete.contains_key(&vec![55u8, 60, 64]));
    // t1 presses the new bass position.
    assert_eq!(1, stats.press[&0b001]);
    // slide command: down (0), 55 past the old bottom 60 by 5 → quant_delta(5)=10.
    assert_eq!(1, stats.cmd_slide[&vec![0u8, 10]]);
}

/// Out-of-frame onsets on BOTH sides can't be a shift — the hand relocates (move), which
/// breaks the hand-region run. The two-level probe classifies each stressing pitch
/// against the running collection.
#[test]
fn straddling_onsets_force_a_move_not_a_slide() {
    let onsets: Vec<Vec<usize>> = vec![vec![60, 64, 67], vec![55, 69]];
    let mut stats = FrameStats::default();
    // pc(55) = 54%12 = 6 is in the t1 CHANNEL mask; the SONG mask also holds pc(69) = 8.
    analyze_channel(
        &onsets,
        0,
        &[0, 1 << 6],
        &[0, (1 << 6) | (1 << 8)],
        0,
        &params(3, 4, false, true),
        &mut stats,
    );

    assert_eq!(2, stats.moves);
    assert_eq!(0, stats.slides);
    assert!((stats.move_dist - 5.0).abs() < 1e-9); // |Δbass| = |55−60|
    assert_eq!(vec![1u32, 1], stats.move_runs);
    // move command: Δbass=−5 → quant_delta(−5)=9; new frame [55,69] interval 14 → bin 13.
    assert_eq!(1, stats.cmd_move[&vec![9u8, 13]]);
    // two-level probe: both out-pitches counted; only 55 (pc 6) is in the CHANNEL
    // collection, while the wider SONG collection holds both.
    assert_eq!(2, stats.out_pitches);
    assert_eq!(1, stats.out_in_coll);
    assert_eq!(2, stats.out_in_song);
}

/// A "slide" that would evict the whole hand is a relocation: it degrades to a move
/// (with its overflow handling), even though all onsets lie beyond one edge.
#[test]
fn whole_hand_displacement_degrades_to_a_move() {
    let onsets: Vec<Vec<usize>> = vec![vec![60, 62], vec![70, 72, 74]];
    let mut stats = FrameStats::default();
    analyze_channel(
        &onsets,
        0,
        &no_coll(2),
        &no_coll(2),
        0,
        &params(2, 4, false, true),
        &mut stats,
    );

    // t1: evict = 2+3−2 = 3 ≥ |frame| = 2 → move; [70,72,74] overflows to [70,72].
    assert_eq!(2, stats.moves);
    assert_eq!(0, stats.slides);
    assert_eq!(1, stats.overflow_dropped);
    assert!(stats.concrete.contains_key(&vec![70u8, 72]));
    // transition: [60,62] → [70,72] is the same shape [2] — a pure transposition.
    assert_eq!(1, stats.trans[TR_MOVE][0]);
}

/// The same interval pattern at two transpositions in two songs collapses to ONE shape
/// (count 2, both songs) while the concrete vocab keeps both — the cross-key reuse V3
/// is after.
#[test]
fn transposed_repeats_share_a_shape_across_songs_but_not_a_concrete_frame() {
    let mut stats = FrameStats::default();
    analyze_channel(
        &[vec![60], vec![62]],
        0,
        &no_coll(2),
        &no_coll(2),
        0,
        &params(8, 80, false, false),
        &mut stats,
    );
    analyze_channel(
        &[vec![62], vec![64]],
        0,
        &no_coll(2),
        &no_coll(2),
        1,
        &params(8, 80, false, false),
        &mut stats,
    );

    assert_eq!(2, stats.channels);
    assert_eq!(2, stats.concrete.len()); // [60,62] and [62,64]
    assert_eq!(1, stats.shapes.len()); // both are shape [2]
    let entry = &stats.shapes[&vec![2u8]];
    assert_eq!(2, entry.count);
    assert_eq!(2, entry.songs.len());
}

/// The transition decomposition's remaining buckets: a move between different
/// transpositions of the SAME set class family lands in rot/inv, not new-prime.
#[test]
fn transition_decomposition_distinguishes_rotation_and_inversion_relations() {
    // octave-duplicate extend: [60,62] + 74 (= 62+12) keeps the pc-set {0,2} — the
    // shapes differ ([2] vs [2,12]) but the necklace is unchanged → rotation bucket.
    let mut rot = FrameStats::default();
    analyze_channel(
        &[vec![60], vec![62], vec![74]],
        0,
        &no_coll(3),
        &no_coll(3),
        0,
        &params(8, 1, false, false),
        &mut rot,
    );
    assert_eq!(1, rot.trans[TR_EXTEND][1]);

    // major triad → minor triad at another transposition: shapes ([4,3] vs [3,4]) and
    // necklaces ((3,5,4) vs (3,4,5)) differ, primes agree → inversion bucket.
    let mut inv = FrameStats::default();
    analyze_channel(
        &[vec![60, 64, 67], vec![62, 65, 69]],
        0,
        &no_coll(2),
        &no_coll(2),
        0,
        &params(3, 4, false, false),
        &mut inv,
    );
    assert_eq!(2, inv.moves);
    assert_eq!(1, inv.trans[TR_MOVE][2]);
}

/// Onset extraction from raw multi-hots: sustains and restrikes are not onsets (a key
/// active on consecutive musical steps constrains nothing twice), releases re-arm.
#[test]
fn channel_onsets_marks_only_newly_active_keys() {
    // 129-wide multi-hots; key class 60 sounds at t0..t1 (sustain), rests at t2, re-onsets
    // at t3; key 64 joins at t1.
    let mut t0 = vec![0f32; 129];
    t0[60] = 1.;
    let mut t1 = vec![0f32; 129];
    t1[60] = 1.;
    t1[64] = 1.;
    let t2 = vec![0f32; 129];
    let mut t3 = vec![0f32; 129];
    t3[60] = 1.;
    let musical_steps = [t0, t1, t2, t3];
    let onsets = channel_onsets(musical_steps.iter().map(|t| t.as_slice()));
    assert_eq!(vec![vec![60usize], vec![64], vec![], vec![60]], onsets,);
}

/// The core pc-set takes pitch classes in descending onset-count order until the
/// coverage target is met; raising coverage to 1.0 pulls in the rare tail.
#[test]
fn core_pc_mask_covers_the_requested_onset_mass() {
    // 10 onsets of key class 1 (pc 0), 10 of class 5 (pc 4), 1 of class 8 (pc 7).
    let mut onsets: Vec<Vec<usize>> = vec![vec![1]; 10];
    onsets.extend(vec![vec![5]; 10]);
    onsets.push(vec![8]);
    // 90% of 21 = 18.9 → ceil 19: pc0 (10) + pc4 (20 ≥ 19) suffice; pc 7 excluded.
    assert_eq!((1 << 0) | (1 << 4), core_pc_mask(&onsets, 0.90));
    // full coverage pulls in the rare pc 7 as well.
    assert_eq!((1 << 0) | (1 << 4) | (1 << 7), core_pc_mask(&onsets, 1.0));
}

/// The rotation fold canonicalizes anchor choice within a collection; the T·I fold —
/// and ONLY that fold — conflates major and minor triads (the classic (037) warning).
#[test]
fn interval_necklace_is_rotation_canonical_and_prime_folds_inversion() {
    // C-major triad {0,4,7}: cyclic intervals (4,3,5) → minimal rotation (3,5,4).
    assert_eq!(vec![3u8, 5, 4], interval_necklace(&[0, 4, 7]));
    // C-minor triad {0,3,7}: cyclic intervals (3,4,5), already minimal.
    assert_eq!(vec![3u8, 4, 5], interval_necklace(&[0, 3, 7]));
    // distinct under T+rotation, identical under T·I: both prime to (3,4,5).
    assert_eq!(
        vec![3u8, 4, 5],
        prime_necklace(&interval_necklace(&[0, 4, 7]))
    );
    assert_eq!(
        vec![3u8, 4, 5],
        prime_necklace(&interval_necklace(&[0, 3, 7]))
    );
    // the same collection anchored at a different member folds to the same class:
    // C-major triad anchored at E is {0,3,8} (E,G,C).
    assert_eq!(interval_necklace(&[0, 4, 7]), interval_necklace(&[0, 3, 8]));
    // a single pc has the wrap-only necklace [12]; the whole-tone scale is
    // rotation-symmetric so every rotation is already canonical.
    assert_eq!(vec![12u8], interval_necklace(&[0]));
    assert_eq!(vec![2u8; 6], interval_necklace(&[0, 2, 4, 6, 8, 10]));
}

/// Ladder maps through `analyze_channel`: major and minor triads share a prime form but
/// keep distinct pc-sets and set classes.
#[test]
fn symmetry_ladder_conflates_major_and_minor_only_at_the_prime_fold() {
    let mut stats = FrameStats::default();
    analyze_channel(
        &[vec![60, 64, 67]],
        0,
        &no_coll(1),
        &no_coll(1),
        0,
        &params(3, 4, false, false),
        &mut stats,
    ); // major
    analyze_channel(
        &[vec![60, 63, 67]],
        0,
        &no_coll(1),
        &no_coll(1),
        1,
        &params(3, 4, false, false),
        &mut stats,
    ); // minor
    assert_eq!(2, stats.pcsets.len()); // [0,4,7] vs [0,3,7]
    assert_eq!(2, stats.necklace.len()); // (3,5,4) vs (3,4,5)
    assert_eq!(1, stats.prime.len()); // conflated only under inversion
    assert_eq!(2, stats.prime[&vec![3u8, 4, 5]]);
    // side rung: both shapes are within-octave so binning is the identity here.
    assert_eq!(1, stats.shape_binned[&vec![4u8, 3]]);
    assert_eq!(1, stats.shape_binned[&vec![3u8, 4]]);
}

/// The collection tracker modulates when the pc budget is exceeded, its probe masks
/// carry the PRE-move collection on modulation musical steps (while the post masks carry the
/// new one), and transposed triads fold to one collection class.
#[test]
fn track_collection_modulates_and_folds_transposed_collections() {
    // pcs 0,4,7 (C-major triad material) then 6,10,1 (F#-major triad material).
    let onsets: Vec<Vec<usize>> = vec![vec![1], vec![5], vec![8], vec![7], vec![11], vec![2]];
    let mut stats = CollectionStats::default();
    let trace = track_collection(&onsets, 3, 20, &mut stats);

    // t0: initial move {0} + fill {4,7} → cap; t3: pc 6 can't fit → modulation to
    // {6} + fill {10,1}.
    assert_eq!(2, stats.moves);
    assert_eq!(1, stats.initial);
    assert_eq!(0, stats.extends);
    assert_eq!(6, stats.onsets);
    assert_eq!(1, stats.channels);
    // probe masks: initial pushes the post-move collection {0,4,7} = 145; the t3
    // modulation pushes the PRE-move collection; afterwards the new {1,6,10} = 1090.
    let c_major = (1 << 0) | (1 << 4) | (1 << 7);
    let f_sharp = (1 << 1) | (1 << 6) | (1 << 10);
    assert_eq!(
        vec![c_major, c_major, c_major, c_major, f_sharp, f_sharp],
        trace.probe
    );
    // post masks switch AT the modulation musical step; the modulation is flagged there.
    assert_eq!(
        vec![c_major, c_major, c_major, f_sharp, f_sharp, f_sharp],
        trace.post
    );
    assert_eq!(vec![true, false, false, true, false, false], trace.moved);
    // settled segment masks equal the posts here (each segment is born fully grown).
    assert_eq!(trace.post, segment_final_masks(&trace));
    // both collections are major triads → ONE necklace class (3,5,4), count 2.
    assert_eq!(1, stats.classes.len());
    assert_eq!(2, stats.classes[&vec![3u8, 5, 4]]);
    assert_eq!(2, stats.primes[&vec![3u8, 4, 5]]);
}

/// A new degree within the pc budget joins by a collection extend (no modulation), the
/// masks reflect the grown collection immediately — and the SETTLED segment masks
/// back-propagate the fully-accreted collection over the whole segment.
#[test]
fn track_collection_extends_within_capacity() {
    let onsets: Vec<Vec<usize>> = vec![vec![1], vec![3]]; // pcs 0 then 2
    let mut stats = CollectionStats::default();
    let trace = track_collection(&onsets, 7, 0, &mut stats);

    assert_eq!(1, stats.moves); // the initial placement only
    assert_eq!(1, stats.extends);
    assert_eq!(vec![1u16, 0b101], trace.probe);
    assert_eq!(vec![1u16, 0b101], trace.post);
    assert_eq!(vec![true, false], trace.moved);
    // one segment ⇒ the accreted {0,2} maps the WHOLE segment, including t0.
    assert_eq!(vec![0b101u16, 0b101], segment_final_masks(&trace));
    // classes recorded at both events: {0} → [12], then {0,2} → (2,10).
    assert_eq!(1, stats.classes[&vec![12u8]]);
    assert_eq!(1, stats.classes[&vec![2u8, 10]]);
}

/// Degree mapping: pitch → octave·|C| + rank-in-collection + 1, monotone in pitch;
/// out-of-collection pcs are counted unmapped; a diatonic scale run maps to CONSECUTIVE
/// degrees.
#[test]
fn degree_onsets_maps_scale_runs_to_consecutive_degrees() {
    // C D E F G (keys 61,63,65,66,68 = pcs 0,2,4,5,7 at octave 5) over the C-major
    // collection {0,2,4,5,7,9,11} (|C| = 7): ranks 0..4 → degrees 36..40.
    let diatonic: u16 = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 9) | (1 << 11);
    let onsets: Vec<Vec<usize>> = vec![vec![61], vec![63], vec![65], vec![66], vec![68]];
    let (donsets, unmapped) = degree_onsets(&onsets, &[diatonic; 5]);
    assert_eq!(0, unmapped);
    assert_eq!(
        vec![vec![36usize], vec![37], vec![38], vec![39], vec![40]],
        donsets
    );

    // {0,2} collection: key 1 → degree 1, key 3 → 2, key 25 (pc 0, octave 2) → 5;
    // key 2 (pc 1) is not a degree → unmapped and skipped.
    let (d2, u2) = degree_onsets(&[vec![1, 2, 3], vec![25]], &[0b101u16, 0b101]);
    assert_eq!(1, u2);
    assert_eq!(vec![vec![1usize, 2], vec![5]], d2);
}

/// Pooling unions channels per musical step (deduped, sorted), padding ragged channels with
/// silence.
#[test]
fn pool_onsets_unions_and_dedups_channels_per_musical_step() {
    let a: Vec<Vec<usize>> = vec![vec![60, 64], vec![62]];
    let b: Vec<Vec<usize>> = vec![vec![64, 67]]; // shorter channel
    let pooled = pool_onsets([a.as_slice(), b.as_slice()].into_iter());
    assert_eq!(vec![vec![60usize, 64, 67], vec![62]], pooled);
}

/// Time-weighted occupancy folds the settled collection to its necklace/prime class.
#[test]
fn record_occupancy_folds_the_settled_collection_class() {
    let mut stats = CollectionStats::default();
    let c_major_triad = (1 << 0) | (1 << 4) | (1 << 7);
    record_occupancy(c_major_triad, &mut stats);
    record_occupancy(c_major_triad, &mut stats);
    assert_eq!(2, stats.occupancy[&vec![3u8, 5, 4]]);
    assert_eq!(2, stats.occupancy_prime[&vec![3u8, 4, 5]]);
}

/// End-to-end degree space: a scale run becomes consecutive degrees, so one initial
/// placement covers it and every degree-shape interval is 1.
#[test]
fn degree_space_scale_run_is_a_single_frame_of_unit_intervals() {
    let diatonic: u16 = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 9) | (1 << 11);
    let onsets: Vec<Vec<usize>> = vec![vec![61], vec![63], vec![65], vec![66], vec![68]];
    let (donsets, _u) = degree_onsets(&onsets, &[diatonic; 5]);
    let mut stats = FrameStats::default();
    analyze_channel(
        &donsets,
        0,
        &no_coll(5),
        &no_coll(5),
        0,
        &params(8, 80, false, false),
        &mut stats,
    );
    assert_eq!(1, stats.moves); // the initial placement serves the whole run
    assert_eq!(0, stats.extends);
    assert_eq!(1, stats.shapes[&vec![1u8, 1, 1, 1]].count); // consecutive degrees
}

/// Interval binning is exact within the octave and bands beyond; the nearest-member
/// delta is signed and prefers the lower member on equidistant ties.
#[test]
fn bin_interval_and_nearest_member_delta_are_exact() {
    assert_eq!(1, bin_interval(1));
    assert_eq!(12, bin_interval(12));
    assert_eq!(13, bin_interval(13));
    assert_eq!(13, bin_interval(24));
    assert_eq!(14, bin_interval(25));
    assert_eq!(14, bin_interval(127));
    assert_eq!(2, nearest_member_delta(64, &[60, 62]));
    assert_eq!(-1, nearest_member_delta(63, &[64, 68]));
    // 63 is equidistant between 62 and 64 → the lower member wins → +1.
    assert_eq!(1, nearest_member_delta(63, &[62, 64]));
}

/// Perplexity of a uniform 4-symbol distribution is exactly 4; nearest-rank percentiles
/// hit the documented ranks (u32 and f64 variants).
#[test]
fn ppl_and_percentile_helpers_are_exact() {
    assert!((ppl([2u64, 2, 2, 2].into_iter()) - 4.0).abs() < 1e-9);
    assert_eq!(0., ppl(std::iter::empty::<u64>()));
    let sorted = [1u32, 2, 3, 4, 5];
    assert_eq!(3, percentile(&sorted, 0.5));
    assert_eq!(5, percentile(&sorted, 1.0));
    assert_eq!(1, percentile(&sorted, 0.0));
    assert_eq!(0, percentile(&[], 0.5));
    let fsorted = [1.0f64, 2.0, 3.0];
    assert!((fpercentile(&fsorted, 0.5) - 2.0).abs() < 1e-9);
    assert_eq!(0., fpercentile(&[], 0.5));
}
