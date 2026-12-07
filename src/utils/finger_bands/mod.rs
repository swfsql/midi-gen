//! Finger-layout band diagnostic: does `MovingHand` narrow each finger's pitch band
//! relative to `Sticky`?
//!
//! The bet behind the moving-hand layout is that ordering finger index by register turns
//! each finger's key-sequence into a **narrow pitch band** (low per-finger softmax
//! entropy), which is easier for the SSM/decoder and the codebook than sticky's
//! history-arbitrary, wide per-finger range. This scans the corpus, runs **both** layouts
//! over every channel, and reports each finger's key-distribution entropy (bits) and pitch
//! spread (σ, semitones). Lower for `MovingHand` ⇒ the hypothesis holds and a single-song
//! `on*`/ppl A/B is warranted; no narrowing ⇒ the idea is dead for an afternoon's cost.
//!
//! It also reports **finger replacements** per layout: how often a finger takes over a key
//! that a *different* finger owns (rest counted as a secondary form of sustain, so a finger
//! keeps owning its last key through rests). This is the cost the original sorted→sticky move
//! was about — sticky keeps each pitch on its finger, sorted/MovingHand re-shuffles them
//! every chord change — so we expect MovingHand to rack up far more replacements than Sticky.
//!
//! It *also* reports **transition-symbol rarity** — a model-free proxy for the codebook
//! (perplexity) demand. Each musical step is encoded as a transposition-invariant symbol of
//! its *change from the previous musical step* (per-finger onset/move/release/hold,
//! relativized so a transposed repeat collapses to one symbol); the corpus frequency table
//! then gives each musical step's self-information `−log₂ freq(symbol)`, the exact
//! model-free analog of code self-information. Its bucket means decompose the "input-transition perplexity" across a
//! (churn × prior-occupancy) grid, the cheap no-forward test of whether the peak-transition
//! hypothesis holds and which idea owns the mass: rare mass in COLD-onset cells → pre-drift
//! (C) reaches it; in WARM-dense cells → phantom-ticks (D) only; near-REST → parked-key (B).
//! It's an UPPER BOUND on code rarity (the encoder/codebook may compress structured
//! transitions away), so a forward `code_attribution` pass is the confirmation.
//! No model, no tensors, read-only.

use crate::song::io::IoConfig;
use crate::song::note_sequence::{
    NoteSequenceConfig, SingleTickNotes, assign_moving_hand_fingers, assign_sticky_fingers,
    notes_sequence,
};
use midly::Smf;

/// Per-layout accumulators over the corpus.
struct Stats {
    /// `[finger][key class]` note-slot counts (key 1..=128; rest ignored).
    hist: Vec<Vec<u64>>,
    /// `[finger]` total musical-step-to-musical-step pitch movement: Σ|Δpitch| over
    /// consecutive notes on the same finger (a re-press of a *different* key; a rest-gap or a same-key re-press
    /// costs 0 — the finger parks). This is exactly the objective MovingHand minimises.
    movement: Vec<f64>,
    /// `[finger]` number of re-presses that *could* move (a prior note existed on the
    /// finger), so `movement/moves` is the mean jump per re-press.
    moves: Vec<u64>,
    /// `[finger]` count of readable musical steps where the finger holds a real key (slot != rest).
    active: Vec<u64>,
    /// `[finger]` count of readable musical steps where the finger is at rest (slot == rest).
    /// Together with `active` this gives the per-finger active fraction — and the corpus
    /// `rest/active` ratio is the note-gate pos-weight that *equalises* the active-vs-rest
    /// contribution of the note-gate BCE (`IoConfig::note_gate_pos_weight`; the note gate
    /// is the per-finger active-vs-rest decision this balance measures). The *aggregate*
    /// ratio is layout-INVARIANT (the note count is fixed; redistributing the same notes
    /// across fingers can't change total active vs total rest), so both layouts report the
    /// same equalising weight (~20.5 on this corpus). MovingHand's win is per-finger
    /// UNIFORMITY: every finger sits near that one ratio, so a single global pos-weight
    /// balances them all — whereas Sticky's per-finger ratios fan from ~4 (the busy low
    /// finger) to thousands (the near-idle high fingers), so no single weight balances them
    /// (low fingers run toward false-positives long before the high fingers ever fire). Read
    /// the per-finger active% column for that spread; under MovingHand the aggregate weight
    /// IS the per-finger target.
    rest: Vec<u64>,
    /// `[finger]` count of **finger replacements** *initiated* by this finger: musical steps
    /// where this finger becomes active on a key that a **different** finger currently owns. A
    /// finger owns a key from the moment it presses it until it presses a different key
    /// (moving on releases the old key) — and, since **rest is a secondary form of sustain**,
    /// ownership persists *through rests* (a resting finger keeps owning its last active key).
    /// So a replacement is one finger taking over the key another finger was holding /
    /// sustaining. Counted **additively per musical step** (N simultaneous takeovers ⇒ +N).
    /// This is the cost sticky was built to minimise (sorted re-shuffles pitch↔finger every chord;
    /// sticky keeps them put), so MovingHand should show many more replacements than Sticky.
    replacements: Vec<u64>,
    /// Total readable musical steps scanned (denominator for the per-musical-step replacement rate).
    musical_steps: u64,
}

impl Stats {
    fn new(fingers: usize, nbins: usize) -> Self {
        Stats {
            hist: vec![vec![0u64; nbins]; fingers],
            movement: vec![0.0; fingers],
            moves: vec![0; fingers],
            active: vec![0; fingers],
            rest: vec![0; fingers],
            replacements: vec![0; fingers],
            musical_steps: 0,
        }
    }
}

/// Scan the corpus directory `corpus`, assign both finger layouts per channel, and report
/// per-finger pitch-band + musical-step-to-musical-step movement statistics for each. See the
/// module docs.
pub async fn finger_bands(
    corpus: &std::path::Path,
    note_sequence_config: &NoteSequenceConfig,
    io_config: &IoConfig,
) -> crate::Result<()> {
    let fingers = io_config.note_on_fingers;
    let nbins = io_config.note_on_bins; // 129: index 0 = rest, 1..=128 = key.
    let mut sticky = Stats::new(fingers, nbins);
    let mut moving = Stats::new(fingers, nbins);
    let mut sticky_t = TransStats::default();
    let mut moving_t = TransStats::default();
    let mut song_count = 0usize;

    let () = tokio::task::block_in_place(|| -> crate::Result<()> {
        for entry in crate::song::corpus::corpus_files(corpus)? {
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
                accumulate_transitions(&s, fingers, &mut sticky_t);
                let mut m = channel.notes.clone();
                assign_moving_hand_fingers(&mut m, io_config);
                accumulate(&m, fingers, &mut moving);
                accumulate_transitions(&m, fingers, &mut moving_t);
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
        "=== balancing note_gate_pos_weight (= rest/active slot ratio; equalises the \
         active-vs-rest note-gate BCE) === Sticky {:.2}  (active frac {:.1}%) → MovingHand {:.2}  \
         (active frac {:.1}%). Aggregate ratio is layout-INVARIANT (same note count), so both \
         match; MovingHand's win is per-finger UNIFORMITY — every finger sits near this ratio so \
         one global weight balances all, whereas Sticky fans from ~4 (busy low finger) to \
         thousands (idle high fingers). Under MovingHand this aggregate IS the per-finger target.",
        s.3,
        s.4 * 100.,
        m.3,
        m.4 * 100.,
    );
    log::info!(
        "=== finger replacements (one finger taking a key a DIFFERENT finger owns; rest = \
         sustain; additive per musical step; lower = better) === Sticky {:.0} total ({:.4}/musical step) → \
         MovingHand {:.0} total ({:.4}/musical step) ({:+.1}% per-musical-step). The sorted→sticky cost: \
         sticky keeps pitch↔finger put, sorted/MovingHand re-shuffles on every chord change.",
        s.5,
        s.6,
        m.5,
        m.6,
        pct(s.6, m.6),
    );
    let (sp, fp) = report_transitions("Sticky", &sticky_t);
    let (mp, mfp) = report_transitions("MovingHand", &moving_t);
    log::info!(
        "=== transition-rarity verdict === input-transition perplexity: Sticky {sp:.1} (floor \
         {fp:.1}) → MovingHand {mp:.1} (floor {mfp:.1}). SENSITIVE = the finger-indexed symbol \
         the codebook actually sees (layout-dependent); FLOOR = finger-order-sorted (musical \
         content, layout-invariant), so (sensitive−floor) in bits is the rarity the LAYOUT adds. \
         This is a pure-data UPPER BOUND on code rarity — the codebook may compress structured \
         transitions away — so read the per-cell grid for WHERE the rare mass sits (cold→C, \
         warm-dense→D, near-rest→B) and only then pay for a forward `code_attribution` to confirm \
         the codebook doesn't just absorb it.",
    );
    Ok(())
}

/// Tally one channel's assigned finger slots: the per-finger key histogram, the
/// musical-step-to-musical-step movement (Σ|Δpitch| across consecutive notes on the same
/// finger, parking over rests/same-key for free), and finger replacements (one finger taking
/// a key another finger owns; rest = sustain). `last` tracks each finger's last non-rest
/// key; `prev` the previous musical step's slot (to detect a re-press as `cur != prev`);
/// `owned` tracks each finger's single currently-owned key for the replacement count, kept separate from `last` so the
/// replacement bookkeeping (which clears a displaced finger's ownership) never disturbs the
/// movement metric.
fn accumulate(notes: &[SingleTickNotes], fingers: usize, stats: &mut Stats) {
    let mut last = vec![0usize; fingers]; // last non-rest key (0 = none yet this channel)
    let mut prev = vec![0usize; fingers]; // previous musical step's slot
    let mut owned = vec![0usize; fingers]; // each finger's currently-owned key (0 = none)
    for musical_step in notes {
        let Some(slots) = &musical_step.note_on_finger_slots else {
            continue;
        };
        stats.musical_steps += 1;
        // Finger-replacement pass (before this musical step's ownership update, so it reads
        // the owners established up to the *previous* musical step). A finger going active on
        // key `cur` that a *different* finger `g` still owns (currently or as a rest-sustained last
        // key) is a replacement, attributed to the taking finger; clearing `owned[g]` keeps
        // the single-owner-per-key invariant so a takeover is counted exactly once.
        for (f, &cur) in slots.iter().enumerate() {
            if cur == 0 {
                continue;
            }
            for (g, owned_key) in owned.iter_mut().enumerate() {
                if g != f && *owned_key == cur {
                    stats.replacements[f] += 1;
                    *owned_key = 0;
                }
            }
        }
        // Update ownership: each active finger now owns its key (a finger that moved releases
        // its old key by overwriting; a resting finger keeps owning — rest is sustain).
        for f in 0..fingers {
            let cur = slots[f];
            if cur != 0 {
                owned[f] = cur;
            }
        }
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

/// Per-finger entropy (bits) + pitch µ/σ + musical-step-to-musical-step movement + active/rest
/// balance + finger replacements, plus the corpus aggregates. Returns `(count_weighted_entropy,
/// total_movement, mean_jump_per_repress, balancing_weight, active_fraction,
/// total_replacements, replacements_per_musical_step)` where `balancing_weight = total_rest /
/// total_active` (the `note_gate_pos_weight` that equalises the note-gate BCE).
fn report(name: &str, stats: &Stats) -> (f64, f64, f64, f64, f64, f64, f64) {
    log::info!("=== {name} per-finger pitch bands + movement ===");
    let mut tot_n = 0u64;
    let mut weighted_ent = 0.0f64;
    let mut tot_move = 0.0f64;
    let mut tot_moves = 0u64;
    let mut tot_active = 0u64;
    let mut tot_rest = 0u64;
    let mut tot_repl = 0u64;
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
        let mean: f64 = h
            .iter()
            .enumerate()
            .map(|(k, &c)| k as f64 * c as f64)
            .sum::<f64>()
            / n as f64;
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
        let repl = stats.replacements[f];
        let repl_per_act = repl as f64 / act.max(1) as f64;
        log::info!(
            "  finger {f:>2}: n={n:>9}  entropy={ent:5.2} bits  µ={mean:6.1} σ={std:6.2}  \
             move={mv:>11.0} jump/re-press={jump:5.2}  active={afrac_pct:5.1}%  \
             repl={repl:>9} ({repl_per_act:.2}/active)"
        );
        tot_n += n;
        weighted_ent += ent * n as f64;
        tot_move += mv;
        tot_moves += mvs;
        tot_active += act;
        tot_rest += rst;
        tot_repl += repl;
    }
    let went = weighted_ent / tot_n.max(1) as f64;
    let jump = tot_move / tot_moves.max(1) as f64;
    let balance_w = tot_rest as f64 / tot_active.max(1) as f64;
    let afrac = tot_active as f64 / (tot_active + tot_rest).max(1) as f64;
    let repl_per_musical_step = tot_repl as f64 / stats.musical_steps.max(1) as f64;
    let repl_pct_active = tot_repl as f64 / tot_active.max(1) as f64 * 100.;
    log::info!(
        "  -- count-weighted entropy={went:.3} bits, TOTAL movement={tot_move:.0}, mean \
         jump/re-press={jump:.3} semitones, active frac={afrac_pct:.1}%, balancing \
         note_gate_pos_weight={balance_w:.2}",
        afrac_pct = afrac * 100.,
    );
    log::info!(
        "  -- finger replacements: total={tot_repl}, {repl_per_musical_step:.4}/musical step, \
         {repl_pct_active:.1}% of active note-slots (lower = cheaper for the SSM)"
    );
    (
        went,
        tot_move,
        jump,
        balance_w,
        afrac,
        tot_repl as f64,
        repl_per_musical_step,
    )
}

// ─────────────────────────────────────────────────────────────────────────────
// Transition-symbol rarity (model-free codebook-demand proxy). See the module docs.
// ─────────────────────────────────────────────────────────────────────────────

/// Coarse bass-register bin (5 bins over the 1..=128 key range; 5 = silent musical step)
/// appended to build the **register-folded** symbol variants. Each musical step is counted in
/// BOTH a shape-only (transposition-invariant) and a shape+register form, so one pass reports how much absolute
/// register inflates the perplexity — the cheap test for "is register (not transitions) the
/// codebook-ppl driver." If `floor`'s ppl barely moves when register is folded in, register
/// isn't the driver (the demand is carried state → only a forward pass can see it).
fn register_bin(bass_cur: Option<usize>) -> u8 {
    bass_cur
        .map(|b| (b.saturating_sub(1) / 26).min(4) as u8)
        .unwrap_or(5)
}

// churn rows: 0,1,2,3,4,5+ ; prior-occupancy cols: cold(0), low(1-2), mid(3-4), high(5+).
const CHURN_BUCKETS: usize = 6;
const OCC_BUCKETS: usize = 4;
const OCC_LABELS: [&str; OCC_BUCKETS] = ["cold", "low1-2", "mid3-4", "high5+"];

fn churn_bucket(churn: usize) -> usize {
    churn.min(CHURN_BUCKETS - 1)
}
fn occ_bucket(occ: usize) -> usize {
    match occ {
        0 => 0,
        1..=2 => 1,
        3..=4 => 2,
        _ => 3,
    }
}

// per-finger event types (high 3 bits of the packed byte, so a byte-sort groups by type).
const EV_REST: u8 = 0;
const EV_HOLD: u8 = 1;
const EV_RELEASE: u8 = 2;
const EV_ONSET: u8 = 3;
const EV_MOVE: u8 = 4;
const EV_REGISTER: u8 = 7; // marker byte appended to build the register-folded variant

fn pack(ev: u8, valbin: u8) -> u8 {
    (ev << 5) | (valbin & 0x1f)
}

/// Signed interval/Δ → a small bin (0..=16): exact for |d|≤4, signed coarse bands beyond
/// (5-7, 8-12, 13-19, ≥20). Keeps common melodic steps distinct while collapsing rare leaps
/// so the symbol alphabet doesn't fragment into all-unique (hence all-"rare") tokens.
/// (`pub(crate)`: also the interval quantizer of `frame_analysis`' command accounting.)
pub(crate) fn quant_delta(d: i32) -> u8 {
    let a = d.abs();
    if a <= 4 {
        (d + 4) as u8 // 0..=8, centered at 4
    } else {
        let band = if a <= 7 {
            0
        } else if a <= 12 {
            1
        } else if a <= 19 {
            2
        } else {
            3
        };
        let base = 9 + band * 2; // 9,11,13,15
        (if d > 0 { base + 1 } else { base }) as u8 // pos → even+1, neg → base
    }
}

/// Interns symbol byte-vectors → dense ids and counts their corpus frequency.
#[derive(Default)]
struct Interner {
    map: std::collections::HashMap<Vec<u8>, u32>,
    counts: Vec<u64>,
}
impl Interner {
    fn intern(&mut self, sym: Vec<u8>) -> u32 {
        if let Some(&id) = self.map.get(&sym) {
            self.counts[id as usize] += 1;
            return id;
        }
        let id = self.counts.len() as u32;
        self.map.insert(sym, id);
        self.counts.push(1);
        id
    }
    fn freq(&self, id: u32, total: u64) -> f64 {
        self.counts[id as usize] as f64 / total.max(1) as f64
    }
    /// Shannon entropy (bits) of the interned distribution ⇒ perplexity = `2^H`.
    fn entropy_bits(&self, total: u64) -> f64 {
        let t = total.max(1) as f64;
        self.counts
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = c as f64 / t;
                -p * p.log2()
            })
            .sum()
    }
}

/// Bucket-row label: `0..4` literal, last row is `N+`.
fn churn_label(c: usize) -> String {
    if c + 1 == CHURN_BUCKETS {
        format!("{c}+")
    } else {
        c.to_string()
    }
}

/// One counted record: an interned symbol/event id + its (churn, prior-occupancy) grid bucket.
/// Used for both the JOINT per-musical-step symbol (`recs`) and the PER-FINGER change events
/// (`pf_recs`, many per musical step), so the same `mass_grid`/`log_mass_grid` helpers serve both.
struct Rec {
    id: u32,
    churn: u8,
    occ: u8,
}

/// Per-layout transition accumulators.
///
/// JOINT per-musical-step symbols (one per musical step, the codebook-faithful granularity):
/// the {finger-indexed `sensitive`, finger-sorted `floor`} shape symbol × {shape-only,
/// shape+register}, plus the raw `absolute` slots. Shape-only is transposition-invariant; the
/// `_reg` pair folds in absolute bass register (`floor_reg` vs `floor` isolates register's ppl
/// inflation free of any layout artifact); `absolute` is the true stateless input ceiling.
///
/// PER-FINGER change events (`per_finger`/`pf_recs`, one per moving finger ⇒ a multi-finger
/// musical step counts as a MULTIPLE): each onset/move is `(event_type, ABSOLUTE key)` — no
/// relativization, no continuous-Δ assumption on the categorical key bins. Rests/holds aren't
/// events. Its perplexity is the per-finger-movement demand, weighting busy musical steps by
/// how many fingers actually moved.
#[derive(Default)]
struct TransStats {
    /// finger-indexed shape symbol (what the codebook sees) — layout-dependent.
    sensitive: Interner,
    /// finger-order-sorted shape symbol (musical content) — layout-invariant floor.
    floor: Interner,
    /// `sensitive` + absolute bass register.
    sensitive_reg: Interner,
    /// `floor` + absolute bass register.
    floor_reg: Interner,
    /// raw per-musical-step `slots` (absolute keys, no relativization/quantization) — the true
    /// STATELESS input ceiling. If the realized codebook ppl ≫ this, the codebook ppl is
    /// driven by carried state, not by any per-musical-step input property (the airtight closer).
    absolute: Interner,
    /// per-finger onset/move events `(type, absolute key)` — one per moving finger.
    per_finger: Interner,
    /// joint per-musical-step records (one per musical step).
    recs: Vec<Rec>,
    /// per-finger change-event records (one per moving finger; tagged with the buckets of its
    /// musical step).
    pf_recs: Vec<Rec>,
}

/// Walk one channel, encoding each musical step's transposition-invariant transition symbol.
/// `prev` holds the previous musical step's slots; the first readable musical step has no
/// genuine predecessor (the all-rest init is a channel boundary, not real silence) so it is
/// skipped. Moves use the per-finger Δ (anchor-free); onsets reference the previous musical
/// step's bass when warm, else their own chord's bass when cold — both
/// transposition-invariant. Sorting the per-finger bytes yields the layout-invariant "floor"
/// symbol (musical content sans finger identity).
fn accumulate_transitions(notes: &[SingleTickNotes], fingers: usize, stats: &mut TransStats) {
    let mut prev = vec![0usize; fingers];
    let mut have_prev = false;
    for musical_step in notes {
        let Some(slots) = &musical_step.note_on_finger_slots else {
            continue;
        };
        let prior_occ = prev.iter().filter(|&&k| k != 0).count();
        let bass_prev = prev.iter().copied().filter(|&k| k != 0).min();
        let bass_cur = slots.iter().copied().filter(|&k| k != 0).min();
        let mut sens = vec![0u8; fingers];
        let mut n_onset = 0usize;
        let mut n_move = 0usize;
        // per-finger change events for this musical step: (type, ABSOLUTE key), one per moving
        // finger.
        let mut pf_events: Vec<[u8; 2]> = Vec::new();
        for f in 0..fingers {
            let p = prev[f];
            let c = slots[f];
            sens[f] = if c == 0 {
                if p == 0 {
                    pack(EV_REST, 0)
                } else {
                    pack(EV_RELEASE, 0)
                }
            } else if p == 0 {
                n_onset += 1;
                pf_events.push([EV_ONSET, c as u8]);
                // warm: relative to the previous bass; cold (no prior note): own chord's bass.
                let anchor = if prior_occ > 0 { bass_prev } else { bass_cur };
                pack(EV_ONSET, quant_delta(c as i32 - anchor.unwrap_or(c) as i32))
            } else if p == c {
                pack(EV_HOLD, 0)
            } else {
                n_move += 1;
                pf_events.push([EV_MOVE, c as u8]);
                pack(EV_MOVE, quant_delta(c as i32 - p as i32))
            };
        }
        if have_prev {
            let mut floor = sens.clone();
            floor.sort_unstable();
            // register-folded variants: append the bass-register byte (sorts last, type 7).
            let reg_byte = pack(EV_REGISTER, register_bin(bass_cur));
            let mut sens_reg = sens.clone();
            sens_reg.push(reg_byte);
            let mut floor_reg = floor.clone();
            floor_reg.push(reg_byte);
            // raw absolute per-musical-step input (exact keys, no relativization) — stateless
            // ceiling.
            let abs: Vec<u8> = slots.iter().map(|&k| k as u8).collect();
            let churn = n_onset + n_move;
            let churn_b = churn_bucket(churn) as u8;
            let occ_b = occ_bucket(prior_occ) as u8;
            let sid = stats.sensitive.intern(sens);
            stats.floor.intern(floor);
            stats.sensitive_reg.intern(sens_reg);
            stats.floor_reg.intern(floor_reg);
            stats.absolute.intern(abs);
            stats.recs.push(Rec {
                id: sid,
                churn: churn_b,
                occ: occ_b,
            });
            // one record per moving finger ⇒ multi-finger churn counts as a multiple.
            for ev in &pf_events {
                let id = stats.per_finger.intern(ev.to_vec());
                stats.pf_recs.push(Rec {
                    id,
                    churn: churn_b,
                    occ: occ_b,
                });
            }
        }
        prev.copy_from_slice(slots);
        have_prev = true;
    }
}

/// Accumulate the (churn × prior-occupancy) self-information MASS grid from a record set:
/// `sum[c][o]` = Σ `−log₂ freq(id)`, `cnt[c][o]` = count. Returns `(sum, cnt, total_mass)`.
fn mass_grid(recs: &[Rec], interner: &Interner, total: u64) -> (Vec<Vec<f64>>, Vec<Vec<u64>>, f64) {
    let mut sum = vec![vec![0f64; OCC_BUCKETS]; CHURN_BUCKETS];
    let mut cnt = vec![vec![0u64; OCC_BUCKETS]; CHURN_BUCKETS];
    let mut total_mass = 0f64;
    for r in recs {
        let rarity = -interner.freq(r.id, total).log2();
        sum[r.churn as usize][r.occ as usize] += rarity;
        cnt[r.churn as usize][r.occ as usize] += 1;
        total_mass += rarity;
    }
    (sum, cnt, total_mass)
}

/// Log the mass grid (`cells = %mass (mean bits)`) + the top-3 cells by mass (the priority signal).
fn log_mass_grid(name: &str, sum: &[Vec<f64>], cnt: &[Vec<u64>], total_mass: f64) {
    let tm = total_mass.max(1e-9);
    log::info!(
        "  {:>9} {:>14} {:>14} {:>14} {:>14}",
        "churn\\occ",
        OCC_LABELS[0],
        OCC_LABELS[1],
        OCC_LABELS[2],
        OCC_LABELS[3],
    );
    for c in 0..CHURN_BUCKETS {
        let cell = |o: usize| -> String {
            let n = cnt[c][o];
            if n == 0 {
                return format!("{:>14}", "·");
            }
            format!(
                "{:>14}",
                format!(
                    "{:4.1}% {:4.1}b",
                    sum[c][o] / tm * 100.,
                    sum[c][o] / n as f64
                )
            )
        };
        log::info!(
            "  {:>9} {} {} {} {}",
            churn_label(c),
            cell(0),
            cell(1),
            cell(2),
            cell(3)
        );
    }
    let mut cells: Vec<(f64, usize, usize, u64, f64)> = Vec::new();
    for c in 0..CHURN_BUCKETS {
        for o in 0..OCC_BUCKETS {
            if cnt[c][o] > 0 {
                cells.push((
                    sum[c][o] / tm * 100.,
                    c,
                    o,
                    cnt[c][o],
                    sum[c][o] / cnt[c][o] as f64,
                ));
            }
        }
    }
    cells.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let top: Vec<String> = cells
        .iter()
        .take(3)
        .map(|(mass, c, o, n, mean)| {
            format!(
                "[churn {}, {}] {mass:.1}% ({mean:.1}b, n={n})",
                churn_label(*c),
                OCC_LABELS[*o]
            )
        })
        .collect();
    log::info!("  top mass cells ({name}): {}", top.join("  |  "));
}

/// Report the layout's perplexities — the JOINT per-musical-step symbols (shape-only / +register /
/// absolute ceiling) and the PER-FINGER change-event statistic — each with its
/// (churn × prior-occupancy) MASS grid. Returns `(ppl_sens, ppl_floor)` (shape-only joint) for
/// the cross-layout verdict.
fn report_transitions(name: &str, stats: &TransStats) -> (f64, f64) {
    let total = stats.recs.len() as u64;
    let ppl_sens = stats.sensitive.entropy_bits(total).exp2();
    let ppl_floor = stats.floor.entropy_bits(total).exp2();
    let ppl_sens_reg = stats.sensitive_reg.entropy_bits(total).exp2();
    let ppl_floor_reg = stats.floor_reg.entropy_bits(total).exp2();
    let ppl_abs = stats.absolute.entropy_bits(total).exp2();
    // bits absolute register adds, isolated from the layout (floor is layout-invariant).
    let reg_bits = ppl_floor_reg.max(1.0).log2() - ppl_floor.max(1.0).log2();

    log::info!(
        "=== transition-symbol rarity ({name}) === JOINT per-musical-step ppl — shape-only: sensitive \
         {ppl_sens:.1}, floor {ppl_floor:.1} (layout adds {:.2} bits); +register: sensitive \
         {ppl_sens_reg:.1}, floor {ppl_floor_reg:.1} (register adds {reg_bits:.2} bits over the \
         floor, layout-free). ABSOLUTE raw-slots ceiling (exact keys, no relativization): \
         {ppl_abs:.1} = the true STATELESS per-musical-step input ppl; realized codebook ppl ≫ this ⇒ \
         state-driven. {total} musical steps. Grid = shape-only %mass (mean bits), WHERE the demand sits.",
        ppl_sens.max(1.0).log2() - ppl_floor.max(1.0).log2(),
    );
    let (jsum, jcnt, jtm) = mass_grid(&stats.recs, &stats.sensitive, total);
    log_mass_grid(name, &jsum, &jcnt, jtm);

    // Per-finger change-event statistic: one event per moving finger (multi-finger = multiple),
    // absolute key, no relativization. Bucketed by the EVENT's musical step (so a 5-move
    // musical step drops 5 events into the churn-5 row). Perplexity is over the per-finger onset/move event alphabet.
    let total_pf = stats.pf_recs.len() as u64;
    let ppl_pf = stats.per_finger.entropy_bits(total_pf).exp2();
    log::info!(
        "=== per-finger change-event rarity ({name}) === per-finger-event ppl {ppl_pf:.1} over \
         {total_pf} onset/move events (each moving finger = 1 event ⇒ multi-finger churn counts \
         as a MULTIPLE; absolute key, no relativization/Δ on the categorical bins). Grid = %mass \
         (mean bits) by the event's musical step.",
    );
    let (psum, pcnt, ptm) = mass_grid(&stats.pf_recs, &stats.per_finger, total_pf);
    log_mass_grid(name, &psum, &pcnt, ptm);

    (ppl_sens, ppl_floor)
}

#[cfg(test)]
mod tests;
