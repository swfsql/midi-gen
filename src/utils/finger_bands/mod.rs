//! Finger-layout pitch band, replacement, and transition-rarity diagnostic.
//!
//! Scans `--corpus` and assigns both `Sticky` and `MovingHand` finger layouts to every channel.
//! For each layout, it logs per-finger entropy (bits), pitch spread (sigma, semitones), and
//! musical-step pitch movement.
//!
//! It also counts **finger replacements**, where a finger takes a key owned by another finger.
//! Ownership persists across rests, so a resting finger keeps owning its last sounding key.
//! `Sticky` keeps each pitch on one finger, while `MovingHand` reassigns fingers by register.
//!
//! Finally, it computes **transition-symbol rarity** across a `(churn x prior-occupancy)` grid.
//! Each musical step encodes its per-finger change from the previous musical step into a
//! transposition-invariant symbol. Corpus frequencies then give each symbol's self-information
//! `-log2 freq(symbol)` and perplexity `2^H`. This diagnostic reads files only and uses no
//! model or tensors.

use crate::song::io::IoConfig;
use crate::song::note_sequence::{
    NoteSequenceConfig, SingleTickNotes, assign_moving_hand_fingers, assign_sticky_fingers,
    notes_sequence,
};
use midly::Smf;

/// Per-layout accumulators over the corpus.
struct Stats {
    /// `[finger][key class]` counts for sounding keys (`1..=128`, ignoring rest).
    hist: Vec<Vec<u64>>,
    /// `[finger]` total pitch movement `Sigma |Delta pitch|` across consecutive notes on the same
    /// finger. Rest gaps and repeated keys add zero movement. `MovingHand` minimizes this sum.
    movement: Vec<f64>,
    /// `[finger]` count of re-presses with a prior key on that finger, so `movement / moves`
    /// gives mean jump per re-press.
    moves: Vec<u64>,
    /// `[finger]` count of musical steps where the finger holds a key (`finger != rest`).
    active: Vec<u64>,
    /// `[finger]` count of musical steps where the finger rests (`finger == rest`).
    ///
    /// Together with `active`, this gives each finger's active share and `rest / active` ratio
    /// (`IoConfig::note_gate_pos_weight` target). The aggregate ratio stays invariant across
    /// layouts because the total note count stays fixed. `MovingHand` makes per-finger shares
    /// uniform around that ratio, whereas `Sticky` spans from busy low fingers to near-idle
    /// high fingers.
    rest: Vec<u64>,
    /// `[finger]` count of finger replacements initiated by this finger.
    ///
    /// A replacement occurs when this finger takes a key owned by another finger. Ownership lasts
    /// until the owning finger strikes a different key, and persists across rests. Replacements
    /// add up per musical step (`N` simultaneous takeovers add `N`). `Sticky` keeps pitches on
    /// fixed fingers, while `MovingHand` reassigns fingers and incurs more replacements.
    replacements: Vec<u64>,
    /// Total musical steps scanned (denominator for the replacement rate).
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

/// Scan `corpus`, assign both finger layouts per channel, and log pitch-band, movement,
/// replacement, and transition-rarity statistics. See the module docs.
pub async fn finger_bands(
    corpus: &std::path::Path,
    note_sequence_config: &NoteSequenceConfig,
    io_config: &IoConfig,
) -> crate::Result<()> {
    let fingers = io_config.note_on_fingers;
    let nbins = io_config.note_on_bins; // Index 0 = rest, 1..=128 = keys.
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
            // `notes_sequence` assigns the config's layout, so assign both layouts explicitly
            // onto clones for an independent comparison.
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
        "=== verdict (lower is better) === entropy: Sticky {:.3} -> MovingHand {:.3} bits \
         ({:+.1}%)",
        s.0,
        m.0,
        pct(s.0, m.0),
    );
    log::info!(
        "movement: Sticky {:.0} -> MovingHand {:.0} ({:+.1}%), mean jump: Sticky {:.3} -> \
         MovingHand {:.3} semitones ({:+.1}%)",
        s.1,
        m.1,
        pct(s.1, m.1),
        s.2,
        m.2,
        pct(s.2, m.2),
    );
    log::info!(
        "=== note_gate_pos_weight balance (rest / active ratio) === Sticky {:.2} (active \
         {:.1}%) -> MovingHand {:.2} (active {:.1}%)",
        s.3,
        s.4 * 100.,
        m.3,
        m.4 * 100.,
    );
    log::info!(
        "=== finger replacements === Sticky {:.0} ({:.4}/musical step) -> MovingHand {:.0} \
         ({:.4}/musical step) ({:+.1}%)",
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
         {fp:.1}) -> MovingHand {mp:.1} (floor {mfp:.1})",
    );
    log::info!(
        "Sensitive uses finger-indexed symbols. Floor sorts fingers for layout-invariant \
         content.",
    );
    Ok(())
}

/// Tally one channel's finger assignments into `stats`.
///
/// Counts per-finger keys, pitch movement across consecutive notes on one finger, and finger
/// replacements. `last` holds each finger's last sounding key. `prev` holds the previous
/// musical step's key to detect new presses. `owned` holds each finger's owned key separately
/// from `last` so clearing ownership on a takeover does not perturb movement tracking.
fn accumulate(notes: &[SingleTickNotes], fingers: usize, stats: &mut Stats) {
    let mut last = vec![0usize; fingers]; // Last sounding key (`0` = none yet).
    let mut prev = vec![0usize; fingers]; // Previous musical step's key.
    let mut owned = vec![0usize; fingers]; // Each finger's owned key (`0` = none).
    for musical_step in notes {
        let Some(slots) = &musical_step.note_on_finger_slots else {
            continue;
        };
        stats.musical_steps += 1;
        // Check replacements against ownership from prior musical steps. Taking a key owned by
        // another finger `g` counts as a replacement and clears `owned[g]` once per takeover.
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
        // Update ownership: active fingers own their key, and resting fingers keep prior ownership.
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
                    // Count pitch movement on a re-press of a different key.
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

/// Log per-finger entropy, pitch spread, movement, active ratio, and replacements.
///
/// Returns `(count_weighted_entropy, total_movement, mean_jump_per_repress, balancing_weight,
/// active_fraction, total_replacements, replacements_per_musical_step)` where
/// `balancing_weight` equals `total_rest / total_active`.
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
         {repl_pct_active:.1}% of active finger musical steps"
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
// Transition-symbol rarity (model-free perplexity diagnostic). See the module docs.

/// Return a coarse bass-register bin (`0..=4` over keys `1..=128`, or `5` for silence).
///
/// Appending this bin forms the register-folded symbol variants. Comparing `floor_reg` against
/// `floor` measures how much absolute register increases perplexity without layout effects.
fn register_bin(bass_cur: Option<usize>) -> u8 {
    bass_cur
        .map(|b| (b.saturating_sub(1) / 26).min(4) as u8)
        .unwrap_or(5)
}

// Churn rows: 0, 1, 2, 3, 4, 5+. Occupancy columns: cold (0), low (1-2), mid (3-4), high (5+).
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

/// Map signed pitch interval `d` to bin `0..=16`.
///
/// Bins `0..=8` represent `-4..=4` exactly, and bins `9..=16` represent signed coarse bands
/// (`5-7`, `8-12`, `13-19`, `>=20`). `frame_analysis` also calls this function.
pub(crate) fn quant_delta(d: i32) -> u8 {
    let a = d.abs();
    if a <= 4 {
        (d + 4) as u8 // Center 0 at bin 4.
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
        let base = 9 + band * 2; // Bases: 9, 11, 13, 15.
        (if d > 0 { base + 1 } else { base }) as u8 // Positive uses odd bins, negative uses even.
    }
}

/// Intern symbol byte vectors into dense IDs and count corpus frequencies.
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
    /// Return Shannon entropy in bits (perplexity equals `2^H`).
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

/// Return row label `0..=4` or `N+` for the top bucket.
fn churn_label(c: usize) -> String {
    if c + 1 == CHURN_BUCKETS {
        format!("{c}+")
    } else {
        c.to_string()
    }
}

/// One counted symbol or event record with its `(churn, prior-occupancy)` bucket indices.
///
/// Shared by joint per-musical-step records (`recs`) and per-finger events (`pf_recs`).
struct Rec {
    id: u32,
    churn: u8,
    occ: u8,
}

/// Per-layout transition accumulators.
///
/// Tracks two granularities:
/// - Joint per-musical-step symbols (`sensitive`, `floor`, `_reg` variants, and `absolute`).
///   `floor_reg` vs `floor` isolates register perplexity without layout effects.
/// - Per-finger change events (`per_finger` and `pf_recs`), recording one `(event_type, key)`
///   tuple for each moving finger while skipping rests and holds.
#[derive(Default)]
struct TransStats {
    /// Finger-indexed shape symbol (layout-dependent).
    sensitive: Interner,
    /// Finger-sorted shape symbol (layout-invariant musical content).
    floor: Interner,
    /// `sensitive` plus absolute bass register.
    sensitive_reg: Interner,
    /// `floor` plus absolute bass register.
    floor_reg: Interner,
    /// Raw per-musical-step key tuple (stateless input ceiling).
    absolute: Interner,
    /// Per-finger onset and move events `(type, key)`.
    per_finger: Interner,
    /// Joint per-musical-step records.
    recs: Vec<Rec>,
    /// Per-finger event records tagged with their musical step's buckets.
    pf_recs: Vec<Rec>,
}

/// Walk one channel and record each musical step's transition symbols.
///
/// Skips the first musical step because its empty predecessor reflects a channel boundary
/// rather than prior silence. Moves use per-finger intervals, and onsets reference either the
/// previous bass (when warm) or the current chord's bass (when cold). Sorting per-finger bytes
/// produces the layout-invariant `floor` symbol.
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
        // Per-finger change events `(type, absolute key)` for this musical step.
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
                // Use previous bass when warm, or current chord's bass when cold.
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
            // Append the bass-register byte (`EV_REGISTER` = 7 sorts last).
            let reg_byte = pack(EV_REGISTER, register_bin(bass_cur));
            let mut sens_reg = sens.clone();
            sens_reg.push(reg_byte);
            let mut floor_reg = floor.clone();
            floor_reg.push(reg_byte);
            // Raw absolute per-musical-step keys (stateless ceiling).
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
            // Record one entry per moving finger so multi-finger churn scales by count.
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

/// Log joint and per-finger transition perplexities with their `(churn x prior-occupancy)`
/// mass grids. Returns `(ppl_sens, ppl_floor)` on shape-only joint symbols.
fn report_transitions(name: &str, stats: &TransStats) -> (f64, f64) {
    let total = stats.recs.len() as u64;
    let ppl_sens = stats.sensitive.entropy_bits(total).exp2();
    let ppl_floor = stats.floor.entropy_bits(total).exp2();
    let ppl_sens_reg = stats.sensitive_reg.entropy_bits(total).exp2();
    let ppl_floor_reg = stats.floor_reg.entropy_bits(total).exp2();
    let ppl_abs = stats.absolute.entropy_bits(total).exp2();
    // Isolate register bit cost using layout-invariant `floor` symbols.
    let reg_bits = ppl_floor_reg.max(1.0).log2() - ppl_floor.max(1.0).log2();

    log::info!(
        "=== transition-symbol rarity ({name}) === joint shape ppl: sensitive {ppl_sens:.1}, \
         floor {ppl_floor:.1} (layout +{:.2} bits)",
        ppl_sens.max(1.0).log2() - ppl_floor.max(1.0).log2(),
    );
    log::info!(
        "shape+register ppl: sensitive {ppl_sens_reg:.1}, floor {ppl_floor_reg:.1} (register \
         +{reg_bits:.2} bits). Raw ceiling ppl: {ppl_abs:.1} ({total} musical steps).",
    );
    let (jsum, jcnt, jtm) = mass_grid(&stats.recs, &stats.sensitive, total);
    log_mass_grid(name, &jsum, &jcnt, jtm);

    // Per-finger change events use absolute keys and bucket by the enclosing musical step.
    let total_pf = stats.pf_recs.len() as u64;
    let ppl_pf = stats.per_finger.entropy_bits(total_pf).exp2();
    log::info!(
        "=== per-finger change-event rarity ({name}) === ppl {ppl_pf:.1} over {total_pf} \
         onset/move events.",
    );
    let (psum, pcnt, ptm) = mass_grid(&stats.pf_recs, &stats.per_finger, total_pf);
    log_mass_grid(name, &psum, &pcnt, ptm);

    (ppl_sens, ppl_floor)
}

#[cfg(test)]
mod tests;
