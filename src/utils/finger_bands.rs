//! Finger-layout band diagnostic: does `MovingHand` narrow each finger's pitch band
//! relative to `Sticky`?
//!
//! The bet behind the moving-hand layout is that ordering finger index by register turns
//! each finger's key-sequence into a **narrow pitch band** (low per-finger softmax
//! entropy), which is easier for the SSM/decoder and the codebook than sticky's
//! history-arbitrary, wide per-finger range. This scans the corpus, runs **both** layouts
//! over every lane, and reports each finger's key-distribution entropy (bits) and pitch
//! spread (σ, semitones). Lower for `MovingHand` ⇒ the hypothesis holds and a single-song
//! `on*`/ppl A/B is warranted; no narrowing ⇒ the idea is dead for an afternoon's cost.
//! No model, no tensors, read-only.

use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::{
    NoteSequenceConfig, SingleTickNotes, assign_moving_hand_fingers, assign_sticky_fingers,
    notes_sequence,
};
use midly::Smf;

/// Per-layout accumulators over the corpus.
struct Stats {
    /// `[finger][key class]` note-slot counts (key 1..=128; rest ignored).
    hist: Vec<Vec<u64>>,
    /// `[finger]` total tick-to-tick pitch movement: Σ|Δpitch| over consecutive notes on
    /// the same finger (a re-press of a *different* key; a rest-gap or a same-key re-press
    /// costs 0 — the finger parks). This is exactly the objective MovingHand minimises.
    movement: Vec<f64>,
    /// `[finger]` number of re-presses that *could* move (a prior note existed on the
    /// finger), so `movement/moves` is the mean jump per re-press.
    moves: Vec<u64>,
    /// `[finger]` count of readable ticks where the finger holds a real key (slot != rest).
    active: Vec<u64>,
    /// `[finger]` count of readable ticks where the finger is at rest (slot == rest).
    /// Together with `active` this gives the per-finger active fraction — and the corpus
    /// `rest/active` ratio is the loss weight that *equalises* the active-vs-rest note NLL
    /// (`OuterConfig::note_active_loss_weight`). A layout that spreads activity across more
    /// fingers (MovingHand) is far more balanced, so its equalising weight is much lower:
    /// reusing Sticky's high weight on it makes the active term a false-positive incentive
    /// (cheap to hallucinate a note, expensive to miss one) that runs away.
    rest: Vec<u64>,
}

impl Stats {
    fn new(fingers: usize, nbins: usize) -> Self {
        Stats {
            hist: vec![vec![0u64; nbins]; fingers],
            movement: vec![0.0; fingers],
            moves: vec![0; fingers],
            active: vec![0; fingers],
            rest: vec![0; fingers],
        }
    }
}

/// Scan the corpus, assign both finger layouts per lane, and report per-finger pitch-band
/// + tick-to-tick movement statistics for each. See the module docs.
pub async fn finger_bands(
    note_sequence_config: &NoteSequenceConfig,
    io_config: &OuterConfig,
) -> crate::Result<()> {
    let fingers = io_config.note_on_fingers;
    let nbins = io_config.note_on_bins; // 129: index 0 = rest, 1..=128 = key.
    let mut sticky = Stats::new(fingers, nbins);
    let mut moving = Stats::new(fingers, nbins);
    let mut song_count = 0usize;

    let () = tokio::task::block_in_place(|| -> crate::Result<()> {
        for entry in glob::glob(crate::MIDI_FILES_PATTERN)? {
            let path = entry?;
            let bytes = std::fs::read(&path)?;
            let smf = Smf::parse(&bytes)?.make_static();
            // `notes_sequence` already assigns the config's layout; we re-assign both
            // explicitly onto clones so the comparison is independent of the config.
            let channels = notes_sequence(smf, note_sequence_config, io_config);
            song_count += 1;
            for channel in channels.channels.iter() {
                if channel.notes.is_empty() {
                    continue;
                }
                let mut s = channel.notes.clone();
                assign_sticky_fingers(&mut s, io_config);
                accumulate(&s, fingers, &mut sticky);
                let mut m = channel.notes.clone();
                assign_moving_hand_fingers(&mut m, io_config);
                accumulate(&m, fingers, &mut moving);
            }
        }
        Ok(())
    })?;

    log::info!("scanned {song_count} songs");
    let s = report("Sticky", &sticky);
    let m = report("MovingHand", &moving);
    let pct = |a: f64, b: f64| (b - a) / a.max(1e-9) * 100.;
    log::info!(
        "=== verdict (lower = better) === count-weighted entropy: Sticky {:.3} → MovingHand \
         {:.3} bits ({:+.1}%); TOTAL movement: Sticky {:.0} → MovingHand {:.0} ({:+.1}%); mean \
         jump/re-press: Sticky {:.3} → MovingHand {:.3} semitones ({:+.1}%)",
        s.0,
        m.0,
        pct(s.0, m.0),
        s.1,
        m.1,
        pct(s.1, m.1),
        s.2,
        m.2,
        pct(s.2, m.2),
    );
    log::info!(
        "=== balancing note_active_loss_weight (= rest/active slot ratio; equalises the \
         active-vs-rest note NLL) === Sticky {:.2}  (active frac {:.1}%) → MovingHand {:.2}  \
         (active frac {:.1}%). MovingHand's is lower because it spreads activity across more \
         fingers; reusing Sticky's weight on it over-incentivises notes (false-positive runaway).",
        s.3,
        s.4 * 100.,
        m.3,
        m.4 * 100.,
    );
    Ok(())
}

/// Tally one lane's assigned finger slots: the per-finger key histogram and the
/// tick-to-tick movement (Σ|Δpitch| across consecutive notes on the same finger, parking
/// over rests/same-key for free). `last` tracks each finger's last non-rest key; `prev`
/// the previous tick's slot (to detect a re-press as `cur != prev`).
fn accumulate(notes: &[SingleTickNotes], fingers: usize, stats: &mut Stats) {
    let mut last = vec![0usize; fingers]; // last non-rest key (0 = none yet this lane)
    let mut prev = vec![0usize; fingers]; // previous tick's slot
    for tick in notes {
        let Some(slots) = &tick.note_on_finger_slots else {
            continue;
        };
        for f in 0..fingers {
            let cur = slots[f];
            if cur != 0 {
                stats.active[f] += 1;
                stats.hist[f][cur] += 1;
                if cur != prev[f] {
                    // a re-press on this finger (prev was rest or a different key).
                    if last[f] != 0 {
                        stats.movement[f] += (cur as f64 - last[f] as f64).abs();
                        stats.moves[f] += 1;
                    }
                    last[f] = cur;
                }
            } else {
                stats.rest[f] += 1;
            }
            prev[f] = cur;
        }
    }
}

/// Per-finger entropy (bits) + pitch µ/σ + tick-to-tick movement + active/rest balance,
/// plus the corpus aggregates. Returns `(count_weighted_entropy, total_movement,
/// mean_jump_per_repress, balancing_weight, active_fraction)` where `balancing_weight =
/// total_rest / total_active` (the `note_active_loss_weight` that equalises the note NLL).
fn report(name: &str, stats: &Stats) -> (f64, f64, f64, f64, f64) {
    log::info!("=== {name} per-finger pitch bands + movement ===");
    let mut tot_n = 0u64;
    let mut weighted_ent = 0.0f64;
    let mut tot_move = 0.0f64;
    let mut tot_moves = 0u64;
    let mut tot_active = 0u64;
    let mut tot_rest = 0u64;
    for (f, h) in stats.hist.iter().enumerate() {
        let n: u64 = h.iter().sum();
        if n == 0 {
            log::info!("  finger {f:>2}: (unused)");
            continue;
        }
        let ent: f64 = h
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = c as f64 / n as f64;
                -p * p.log2()
            })
            .sum();
        let mean: f64 =
            h.iter().enumerate().map(|(k, &c)| k as f64 * c as f64).sum::<f64>() / n as f64;
        let var: f64 = h
            .iter()
            .enumerate()
            .map(|(k, &c)| (k as f64 - mean).powi(2) * c as f64)
            .sum::<f64>()
            / n as f64;
        let std = var.sqrt();
        let mv = stats.movement[f];
        let mvs = stats.moves[f];
        let jump = mv / mvs.max(1) as f64;
        let act = stats.active[f];
        let rst = stats.rest[f];
        let afrac_pct = act as f64 / (act + rst).max(1) as f64 * 100.;
        log::info!(
            "  finger {f:>2}: n={n:>9}  entropy={ent:5.2} bits  µ={mean:6.1} σ={std:6.2}  \
             move={mv:>11.0} jump/re-press={jump:5.2}  active={afrac_pct:5.1}%"
        );
        tot_n += n;
        weighted_ent += ent * n as f64;
        tot_move += mv;
        tot_moves += mvs;
        tot_active += act;
        tot_rest += rst;
    }
    let went = weighted_ent / tot_n.max(1) as f64;
    let jump = tot_move / tot_moves.max(1) as f64;
    let balance_w = tot_rest as f64 / tot_active.max(1) as f64;
    let afrac = tot_active as f64 / (tot_active + tot_rest).max(1) as f64;
    log::info!(
        "  -- count-weighted entropy={went:.3} bits, TOTAL movement={tot_move:.0}, mean \
         jump/re-press={jump:.3} semitones, active frac={afrac_pct:.1}%, balancing \
         note_active_loss_weight={balance_w:.2}",
        afrac_pct = afrac * 100.,
    );
    (went, tot_move, jump, balance_w, afrac)
}
