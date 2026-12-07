use burn::prelude::*;
use rand::Rng;

/// The message of the three decode asserts: the two categorical draws below and
/// `decode_tick_output_heads` in [`crate::auto_regressive::generation`].
pub(crate) const DECODE_ON_AUTODIFF: &str = "a forward-only decode must not run on autodiff: \
    no backward frees its graph steps, so they accumulate at each tick. Decode on \
    `model.valid()`.";

/// How decoded output-head values arrive and are collapsed to discrete events — the decode
/// mode shared by the cleaning stage ([`SmfState::clean_decoded_ticks`]) and the
/// host-side collapse primitives here.
///
/// [`SmfState::clean_decoded_ticks`]: crate::auto_regressive::generation::SmfState::clean_decoded_ticks
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeSource {
    /// Decoder **logits**, stochastic draw (the generation free-run): sigmoid output heads are
    /// `Bernoulli(σ(logit))`, categorical output heads are softmax-weighted draws.
    Sampled,
    /// Decoder **logits**, argmax everywhere (the reconstruction faithfulness
    /// decode and any deterministic dump of decoder output).
    Greedy,
    /// **Real 0/1 io** (teacher-forced seed / pre-song io / ground-truth dumps)
    /// rather than decoder logits: the note-gate column is the io convention's
    /// **REST sentinel** (`1` = resting) — the INVERSE of the decoder's note-gate
    /// logit — and is decoded as such (see [`fingers::collapse_on_and_restrike_host`]).
    /// Real io is always decoded greedily (exact on one-hots), and its output heads are
    /// already 0/1 distributions, so the instrument softmax is skipped.
    RealIo,
}

impl DecodeSource {
    /// Deterministic collapse (argmax / thresholds)? Only [`Self::Sampled`] draws.
    pub fn is_greedy(self) -> bool {
        !matches!(self, Self::Sampled)
    }

    /// Is the input real 0/1 io (REST-sentinel note-gate read) instead of decoder logits?
    pub fn is_real_io(self) -> bool {
        matches!(self, Self::RealIo)
    }
}

/// Argmax of a slice, returning the **first** index on ties. `std`'s `Iterator::max_by`
/// returns the *last* maximum on ties, so we fold with a strict `>` to keep the earliest
/// (the documented greedy-decode contract). NaNs never win (`v > best` is false for NaN),
/// so ties among real values resolve to the lowest index. Empty slice → `0`.
fn argmax_first(vals: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best = i;
            best_v = v;
        }
    }
    best
}

pub mod binary_classification {
    use super::*;

    /// Binary classification.
    ///
    /// # Shapes
    ///   - Input tensor `[batch_size]`.
    ///   - Output `[batch_size]`.
    pub fn binary_class_batch<R: Rng + ?Sized>(
        tensor: Tensor<1>,
        apply_sigmoid: bool,
        rng: &mut R,
    ) -> Vec<bool> {
        // materialize the whole batch to host once, instead of one device->host
        // sync per element (which makes large patches pathologically slow).
        let probabilities = if apply_sigmoid {
            burn::tensor::activation::sigmoid(tensor)
        } else {
            tensor
        };
        probabilities
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(|p| rng.random_bool(p.to_f64()))
            .collect()
    }

    /// Binary classification.
    ///
    /// # Shapes
    ///   - Input tensor `[1]`.
    pub fn binary_class<R: Rng + ?Sized>(
        tensor: Tensor<1>,
        apply_sigmoid: bool,
        rng: &mut R,
    ) -> bool {
        assert_eq!([1], tensor.dims());
        let probability = if apply_sigmoid {
            burn::tensor::activation::sigmoid(tensor)
        } else {
            tensor
        };
        let probability_f64 = probability.into_scalar::<f32>().to_f64();
        rng.random_bool(probability_f64)
    }
}

pub mod categorical {
    use super::*;

    /// Multinominal classification.
    ///
    /// `greedy = true` takes the **argmax** of each row (deterministic, ties → first
    /// index) — the faithful "what did the model predict" decode used for
    /// reconstruction. `greedy = false` draws each row from its distribution (used
    /// for generation, where diversity is wanted). Argmax is invariant to the
    /// softmax, so `apply_softmax` only matters for the sampling branch.
    ///
    /// # Shapes
    ///   - Input tensor `[batch_size, num_classes]`.
    ///   - Output `[batch_size]`.
    pub fn multinomial_class_batch<R: Rng + ?Sized>(
        tensor: Tensor<2>,
        apply_softmax: bool,
        greedy: bool,
        rng: &mut R,
    ) -> Vec<usize> {
        let [batch_size, num_classes] = tensor.dims();
        let probabilities = if apply_softmax {
            burn::tensor::activation::softmax(tensor, 1)
        } else {
            tensor
        };
        assert!(
            !probabilities.device().is_autodiff(),
            "{DECODE_ON_AUTODIFF}"
        );
        // materialize the whole batch to host once, then pick each row.
        let flat = probabilities.into_data().try_to_vec::<f32>().unwrap();
        multinomial_pick_host(&flat, batch_size, num_classes, greedy, rng)
    }

    /// Host-side multinomial pick over a row-major `[batch_size, num_classes]` slice
    /// that has ALREADY been materialized to CPU. Split out from
    /// [`multinomial_class_batch`] so several output heads can share ONE device sync
    /// (a single [`burn::tensor::Transaction`]) and then each run its host-side pick
    /// here. `greedy` = argmax (ties → first index); else a weight-proportional draw.
    pub fn multinomial_pick_host<R: Rng + ?Sized>(
        flat: &[f32],
        batch_size: usize,
        num_classes: usize,
        greedy: bool,
        rng: &mut R,
    ) -> Vec<usize> {
        (0..batch_size)
            .map(|b| {
                let row = &flat[b * num_classes..(b + 1) * num_classes];
                if greedy {
                    // argmax (ties → first index).
                    argmax_first(row)
                } else {
                    let get_weight = |index: usize| -> f64 { row[index].to_f64() };
                    rand::seq::index::sample_weighted(rng, num_classes, get_weight, 1)
                        .unwrap()
                        .iter()
                        .next()
                        .unwrap()
                }
            })
            .collect()
    }

    /// Multinominal classification.
    ///
    /// # Shapes
    ///   - Input tensor `[num_classes]`.
    pub fn multinomial_class<R: Rng + ?Sized>(
        tensor: Tensor<1>,
        apply_softmax: bool,
        rng: &mut R,
    ) -> usize {
        let [num_classes] = tensor.dims();
        let probabilities = if apply_softmax {
            burn::tensor::activation::softmax(tensor, 0)
        } else {
            tensor
        };
        assert!(
            !probabilities.device().is_autodiff(),
            "{DECODE_ON_AUTODIFF}"
        );
        let probabilities = probabilities.into_data().try_to_vec::<f32>().unwrap();
        let get_weight = |index: usize| -> f64 { probabilities[index].to_f64() };
        let class = rand::seq::index::sample_weighted(rng, num_classes, get_weight, 1).unwrap();
        class.iter().next().unwrap()
    }
}

/// Host-side collapse of the **chained instrument head**, `P(group) · P(member | group)`.
pub mod instrument {
    use super::*;
    use crate::song::instruments::{GROUP_NONE, InstrumentPick, instrument_from_group_member};
    use crate::song::io::IoConfig;

    /// Draw each channel's instrument class (`0` = none, `n` = [`InstrumentIndex`]`(n − 1)`)
    /// from the group and member logits.
    ///
    /// The group goes first; its outcome then corrects the member logits before they are
    /// normalized, so the pair is drawn from the true joint rather than from a product of
    /// marginals. Two outcomes decode to `0`:
    /// - the group is [`GROUP_NONE`] — no instrument, and the member is not even consulted;
    /// - the `(group, member)` cell is **impossible** (15 of the 144 have no program behind
    ///   them — Synth Lead 5..7, Sound Effects 4..7, …). The conditional head learns to
    ///   leave them empty, so this is a safety net; a stray decodes as "no selection", which
    ///   the cleaner then resolves by holding whatever the channel already had.
    ///
    /// # Shapes
    ///   - `group_flat` `[channels, io.instrument_group_bins]` raw
    ///   - `member_flat` `[channels, io.instrument_member_bins]` raw
    ///   - `member_cond` `[channels, groups, members]` — the chained correction per group
    ///     ([`IoAr::cond_tables`]); `None` on real io
    ///   - output `[channels]` class indices
    ///
    /// [`InstrumentIndex`]: crate::song::instruments::InstrumentIndex
    /// [`IoAr::cond_tables`]: crate::auto_regressive::model::IoAr::cond_tables
    pub fn collapse_group_member_host<R: Rng + ?Sized>(
        group_flat: &[f32],
        member_flat: &[f32],
        member_cond: Option<&[f32]>,
        channels: usize,
        io: &IoConfig,
        source: DecodeSource,
        rng: &mut R,
    ) -> Vec<usize> {
        let greedy = source.is_greedy();
        let (groups, members) = (io.instrument_group_bins, io.instrument_member_bins);
        (0..channels)
            .map(|c| {
                let group = super::fingers::pick_class(
                    &group_flat[c * groups..(c + 1) * groups],
                    greedy,
                    rng,
                );
                if group == GROUP_NONE {
                    return 0;
                }
                let base = &member_flat[c * members..(c + 1) * members];
                let member = match member_cond {
                    Some(cond) => {
                        let at = (c * groups + group) * members;
                        let corrected: Vec<f32> = base
                            .iter()
                            .zip(&cond[at..at + members])
                            .map(|(l, d)| l + d)
                            .collect();
                        super::fingers::pick_class(&corrected, greedy, rng)
                    }
                    None => super::fingers::pick_class(base, greedy, rng),
                };
                match instrument_from_group_member(group, member) {
                    InstrumentPick::Instrument(index) => index.0 + 1,
                    InstrumentPick::NoInstrument | InstrumentPick::Impossible => 0,
                }
            })
            .collect()
    }

    /// Decode the **named** instrument — the [`ChangeSlot::Instrument`] tick — from the same
    /// `P(group) · P(member | group)` joint, with every outcome that would leave the lane
    /// holding what it already holds removed. The instrument twin of
    /// [`super::fingers::collapse_named_finger_host`], and it exists for the same reason: the
    /// scheduler named the slot, so the grammar guarantees the slot moves.
    ///
    /// `held_class` is what the lane holds now, and `None` means it holds nothing YET — its
    /// opening turn, where every outcome moves it (including `none`: "this lane is unused" is
    /// part of the arrangement the model chooses). Nothing is excluded there, but the
    /// correction is still applied — which is the whole point, since the base logits are the
    /// marginal over "what does this lane hold", and on a corpus where most lanes hold nothing
    /// that marginal says `none` for everybody.
    ///
    /// `settle` maps a decoded class to the class the lane would actually end up holding —
    /// the caller owns that policy (channel 9 upgrades to a kit, a drum program on a melodic
    /// lane is ignored, and a `none` decode holds the previous instrument), and folding it in
    /// here is what makes the exclusion exact: without it, the abundant `none` outcome would
    /// resolve straight back to the held instrument and be a no-op all over again.
    ///
    /// Returns the **decoded** class (`0` = none), so the caller's own resolution is
    /// unchanged, or `None` when no outcome moves the lane.
    ///
    /// # Shapes
    ///   - `group_logits` `[io.instrument_group_bins]` raw, `member_logits`
    ///     `[io.instrument_member_bins]` raw
    ///   - `member_cond` `[groups · members]` — this lane's chained member correction
    ///
    /// [`ChangeSlot::Instrument`]: crate::song::note_sequence::ChangeSlot::Instrument
    #[allow(clippy::too_many_arguments)]
    pub fn collapse_named_instrument_host<R: Rng + ?Sized>(
        group_logits: &[f32],
        member_logits: &[f32],
        member_cond: Option<&[f32]>,
        held_class: Option<usize>,
        settle: impl Fn(usize) -> usize,
        io: &IoConfig,
        greedy: bool,
        rng: &mut R,
    ) -> Option<usize> {
        use super::fingers::{pick_weighted, softmax_host};
        let (groups, members) = (io.instrument_group_bins, io.instrument_member_bins);
        assert_eq!(groups, group_logits.len());
        assert_eq!(members, member_logits.len());
        let group_p = softmax_host(group_logits);
        // in group order, then member order, so the greedy tie-break is deterministic.
        let mut atoms: Vec<(usize, f64)> = Vec::with_capacity(groups * members);
        for (group, pg) in group_p.into_iter().enumerate() {
            if group == GROUP_NONE {
                atoms.push((0, pg));
                continue;
            }
            let member_p = match member_cond {
                Some(cond) => {
                    let at = group * members;
                    let corrected: Vec<f32> = member_logits
                        .iter()
                        .zip(&cond[at..at + members])
                        .map(|(l, d)| l + d)
                        .collect();
                    softmax_host(&corrected)
                }
                None => softmax_host(member_logits),
            };
            for (member, pm) in member_p.into_iter().enumerate() {
                let class = match instrument_from_group_member(group, member) {
                    InstrumentPick::Instrument(index) => index.0 + 1,
                    InstrumentPick::NoInstrument | InstrumentPick::Impossible => 0,
                };
                atoms.push((class, pg * pm));
            }
        }
        if let Some(held) = held_class {
            for (class, w) in atoms.iter_mut() {
                if settle(*class) == held {
                    *w = 0.; // holds what it already holds — the no-op
                }
            }
        }
        let weights: Vec<f64> = atoms.iter().map(|&(_, w)| w).collect();
        pick_weighted(&weights, greedy, rng).map(|i| atoms[i].0)
    }
}

pub mod fingers {
    use super::*;
    use crate::song::instruments::{DRUM_LANE, drum_key};
    use crate::song::io::IoConfig;

    /// Numerically-plain logistic sigmoid for a single host-side logit.
    fn sigmoid_f32(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// Softmax of raw logits, host-side (shifted by the max for numerical stability).
    /// Empty ⇒ empty.
    pub(super) fn softmax_host(logits: &[f32]) -> Vec<f64> {
        let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return vec![0.0; logits.len()];
        }
        let mut w: Vec<f64> = logits.iter().map(|&l| ((l - max) as f64).exp()).collect();
        let sum: f64 = w.iter().sum();
        if sum > 0. {
            for v in w.iter_mut() {
                *v /= sum;
            }
        }
        w
    }

    /// Pick one atom out of a weighted set: the heaviest when greedy (ties → first index,
    /// matching [`argmax_first`]), else a weight-proportional draw. `None` when every
    /// weight is zero — the constrained draws below use that to say "there is nothing left
    /// to pick", rather than silently returning index 0.
    pub(super) fn pick_weighted<R: Rng + ?Sized>(
        weights: &[f64],
        greedy: bool,
        rng: &mut R,
    ) -> Option<usize> {
        if !weights.iter().any(|&w| w > 0.) {
            return None;
        }
        if greedy {
            let mut best = 0usize;
            let mut best_w = f64::NEG_INFINITY;
            for (i, &w) in weights.iter().enumerate() {
                if w > best_w {
                    best = i;
                    best_w = w;
                }
            }
            return Some(best);
        }
        rand::seq::index::sample_weighted(rng, weights.len(), |i| weights[i], 1)
            .ok()
            .and_then(|s| s.iter().next())
    }

    /// Pick one class from raw logits: argmax (ties → first index) when greedy, else a
    /// softmax-weighted draw (shifted by the max for numerical stability). Empty ⇒ `0`.
    pub(super) fn pick_class<R: Rng + ?Sized>(logits: &[f32], greedy: bool, rng: &mut R) -> usize {
        if greedy {
            return argmax_first(logits);
        }
        let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f64> = logits.iter().map(|&l| ((l - max) as f64).exp()).collect();
        rand::seq::index::sample_weighted(rng, logits.len(), |i| weights[i], 1)
            .unwrap()
            .iter()
            .next()
            .unwrap()
    }

    /// Host-side collapse of the per-finger note-on head — read as a **note-gate×key split**
    /// (Ladder-A · Step A) — together with the per-finger restrike head, into the two
    /// key-aligned per-channel multi-hots the MIDI-emitting decode consumes. Inputs are
    /// **raw logits** (no pre-applied activation): each finger's `classes = 1 + 128`
    /// values are a sigmoid **note gate** (column 0) + 128 **key** logits (columns 1..). The
    /// caller reads the note-on, restrike (and instrument) output heads in a single device
    /// sync and hands the raw logits here.
    ///
    /// Per finger: it sounds iff the note gate is on, where the **note-gate read depends on
    /// the input domain** ([`DecodeSource`]):
    /// - [`DecodeSource::Greedy`] — decoder LOGITS: column 0 is the note-gate logit (BCE
    ///   target = active); `σ(note gate) > 0.5` ⇔ `note gate > 0` (STRICT — `0.0` decodes OFF).
    /// - [`DecodeSource::Sampled`] — decoder LOGITS: `Bernoulli(σ(note gate))`.
    /// - [`DecodeSource::RealIo`] — REAL 0/1 io: column 0 is the io convention's
    ///   **REST sentinel** (`1` = resting) — the INVERSE of the note-gate logit — so the
    ///   finger sounds iff `col0 < 0.5`. Reading real io through the logit branch
    ///   fired every resting finger (its all-zero unknown-key block argmax'd to key 0
    ///   — the "continuous C0" artifact) and dropped every active one. Real io is
    ///   always decoded greedily — a mixed "sampled real io" state is unrepresentable.
    ///
    /// The key pick is greedy = argmax (exact on one-hots), sampled = softmax-weighted
    /// draw — over the **chain** on melodic lanes (pitch class, then the octave logits that
    /// pitch class corrects) and over the flat drum vocabulary on lane 9. The emitted class
    /// is `key + 1`, so index 0 stays the unused rest slot and the `channels * note_on_bins`
    /// layout is unchanged. The restrike bit applies to the key that finger picked; the
    /// strict `> 0` threshold is exact on both domains (real-io `0` = no restrike). Rest
    /// fingers emit nothing. Two fingers landing on the same key collapse to one note,
    /// OR-ing their restrike bits.
    ///
    /// Besides the two key-aligned multi-hots, the **per-finger slot assignment** the
    /// decode itself produced is returned (class index per finger, `0` = rest): the
    /// key-indexed collapse above is lossy about *which* finger played what, and the
    /// generation cleaning needs that identity to re-encode the tick in the model's own
    /// finger layout rather than re-deriving one (see
    /// `crate::auto_regressive::generation::reconcile_finger_slots`). Slots are reported
    /// **as decoded**, duplicates included: two fingers on one key is a legal transient
    /// mid-stack state (`expand_lane` emits it on a register re-rank), so whether a
    /// collision survives is the cleaning's call — it is the side that knows the tick's
    /// stack bit — not this decode's.
    ///
    /// # Shapes
    ///   - `on_logits_flat` `[channels*fingers, io.note_on_finger_width()]` raw, note gate at
    ///     column 0
    ///   - `restrike_logits_flat` `[channels*fingers]` raw sigmoid logits
    ///   - `octave_cond` `[channels*fingers, pc_bins, octave_bins]` — the chained octave
    ///     correction for every pitch class ([`IoAr::cond_tables`]). `None` on real io,
    ///     where the io already names its coordinates.
    ///   - output.0 note-on `[channels * note_on_bins]`, output.1 restrike likewise,
    ///     output.2 finger slots `[channels * fingers]` (class indices, `0` = rest)
    ///
    /// [`IoAr::cond_tables`]: crate::auto_regressive::model::IoAr::cond_tables
    pub fn collapse_on_and_restrike_host<R: Rng + ?Sized>(
        on_logits_flat: &[f32],
        restrike_logits_flat: &[f32],
        octave_cond: Option<&[f32]>,
        channels: usize,
        io: &IoConfig,
        source: DecodeSource,
        rng: &mut R,
    ) -> (Vec<bool>, Vec<bool>, Vec<usize>) {
        let greedy = source.is_greedy();
        let fingers = io.note_on_fingers;
        let classes = io.note_on_bins;
        let width = io.note_on_finger_width();
        let (pc_bins, oct_bins) = (io.key_pc_bins, io.key_octave_bins);
        let mut on = vec![false; channels * classes];
        let mut restrike = vec![false; channels * classes];
        let mut slots = vec![0usize; channels * fingers];
        for row in 0..channels * fingers {
            let base = row * width;
            let channel = row / fingers;
            // note gate: is this finger on? (domain-dependent read — see the doc above)
            let note_gate_logit = on_logits_flat[base];
            let note_gate_on = match source {
                // col0 is the io REST sentinel: 0 = active, 1 = rest
                DecodeSource::RealIo => note_gate_logit < 0.5,
                // σ(note gate) > 0.5, STRICT: exactly-0 decodes as rest
                DecodeSource::Greedy => note_gate_logit > 0.0,
                DecodeSource::Sampled => {
                    rng.random_bool(sigmoid_f32(note_gate_logit).to_f64().clamp(0., 1.))
                }
            };
            if !note_gate_on {
                continue; // rest finger emits nothing
            }
            // which key? The drum lane reads one flat vocabulary slot; every other lane
            // reads the CHAIN — pitch class first, then the octave whose logits that pitch
            // class corrects. Drawing the octave from the corrected row is what keeps the
            // sampled joint faithful: with two independent draws a model split between C2
            // and D4 would emit C4 and D2 half the time.
            let key = if channel == DRUM_LANE {
                let slot = pick_class(
                    &on_logits_flat[base + io.drum_key_offset()..base + width],
                    greedy,
                    rng,
                );
                match drum_key(slot) {
                    Some(key) => key as usize,
                    // outside the corpus's vocabulary — nothing to sound.
                    None => continue,
                }
            } else {
                let pc = pick_class(
                    &on_logits_flat[base + io.key_pc_offset()..base + io.key_pc_offset() + pc_bins],
                    greedy,
                    rng,
                );
                let oct_base = &on_logits_flat
                    [base + io.key_octave_offset()..base + io.key_octave_offset() + oct_bins];
                let octave = match octave_cond {
                    Some(cond) => {
                        let at = (row * pc_bins + pc) * oct_bins;
                        let corrected: Vec<f32> = oct_base
                            .iter()
                            .zip(&cond[at..at + oct_bins])
                            .map(|(l, d)| l + d)
                            .collect();
                        pick_class(&corrected, greedy, rng)
                    }
                    None => pick_class(oct_base, greedy, rng),
                };
                let key = octave * pc_bins + pc;
                // The pitch-class × octave grid is wider than the 128 MIDI keys, so its last
                // few cells name nothing. The conditioned octave head learns to leave them
                // empty; a sampled stray is dropped rather than folded onto a real key.
                if key >= classes - 1 {
                    continue;
                }
                key
            };
            let class = key + 1; // 1..=128
            // the slot is the finger's own pick (collisions preserved); the note-on
            // multi-hot merges them into the single sounding note.
            slots[row] = class;
            on[channel * classes + class] = true;
            // restrike bit for the key this finger picked.
            let rp = restrike_logits_flat[row];
            let strike = if greedy {
                rp > 0.0 // σ(restrike) > 0.5, STRICT: real-io 0 must decode as no-restrike
            } else {
                rng.random_bool(sigmoid_f32(rp).to_f64().clamp(0., 1.))
            };
            if strike {
                restrike[channel * classes + class] = true;
            }
        }
        (on, restrike, slots)
    }

    /// One finger's outcome as `(class, restrike)` — `class` `0` = rest, else `key + 1`.
    /// The `bool` is the restrike bit that rides the strike.
    pub type FingerOutcome = (usize, bool);

    /// The per-finger key distribution as `(class, probability)` pairs, over the classes the
    /// lane can actually name. Melodic lanes enumerate the CHAIN's joint —
    /// `P(pitch class) · P(octave | pitch class)`, each octave row corrected exactly as
    /// [`collapse_on_and_restrike_host`] corrects it before drawing — and the drum lane its
    /// flat vocabulary. Cells that name no MIDI key (the pitch-class × octave grid overruns
    /// 128, and `DRUM_KEYS` is shorter than its segment) are **dropped** rather than folded
    /// onto a neighbour, exactly as the unconstrained decode drops them.
    fn key_distribution(
        on_logits: &[f32],
        octave_cond: Option<&[f32]>,
        drum_lane: bool,
        io: &IoConfig,
    ) -> Vec<(usize, f64)> {
        let classes = io.note_on_bins;
        if drum_lane {
            let seg = &on_logits[io.drum_key_offset()..io.note_on_finger_width()];
            return softmax_host(seg)
                .into_iter()
                .enumerate()
                .filter_map(|(slot, p)| drum_key(slot).map(|k| (k as usize + 1, p)))
                .collect();
        }
        let (pc_bins, oct_bins) = (io.key_pc_bins, io.key_octave_bins);
        let pc_p = softmax_host(&on_logits[io.key_pc_offset()..io.key_pc_offset() + pc_bins]);
        let oct_base =
            &on_logits[io.key_octave_offset()..io.key_octave_offset() + oct_bins];
        let mut out = Vec::with_capacity(pc_bins * oct_bins);
        for (pc, ppc) in pc_p.into_iter().enumerate() {
            let corrected: Vec<f32> = match octave_cond {
                Some(cond) => {
                    let at = pc * oct_bins;
                    oct_base
                        .iter()
                        .zip(&cond[at..at + oct_bins])
                        .map(|(l, d)| l + d)
                        .collect()
                }
                None => oct_base.to_vec(),
            };
            for (octave, poct) in softmax_host(&corrected).into_iter().enumerate() {
                let key = octave * pc_bins + pc;
                if key >= classes - 1 {
                    continue; // names no MIDI key
                }
                out.push((key + 1, ppc * poct));
            }
        }
        out
    }

    /// Decode the **named** finger — the one slot the scheduler said changes at this tick —
    /// from the same distribution [`collapse_on_and_restrike_host`] uses, with the single
    /// **no-op atom removed**.
    ///
    /// # Why this exists
    ///
    /// The scheduler and the content heads are drawn independently from the logits of one
    /// tick, and nothing in the model ties them together: the `change` head names a slot, and
    /// that slot's own note gate — whose marginal the structural rim copy pins to "hold", because
    /// 15 of 16 lanes really are holding — routinely answers "no change". The projection then
    /// has a tick that names a change and a lane tick that does not contain one, which the corpus
    /// never shows and which cost HAR-036 three quarters of its generated events (measured:
    /// 88 of 248 teacher-forced change ticks were no-ops, 79 of them missed onsets, and on
    /// every one of those the pitch-class head already named the right class).
    ///
    /// So the projection projects the **value** too, not just the structure. `expand_lane`
    /// only names a finger whose key moves or which re-articulates, so "the named finger
    /// moves" is a property of the grammar and conditioning on it is a legality projection
    /// of exactly the kind the acting draw already is — not a thumb on the scale.
    ///
    /// # The outcome set
    ///
    /// A finger's next state is `rest` or `(key, restrike)`, with the model's own weights
    /// `P(rest) = 1 − σ(g)` and `P(key, r) = σ(g) · P(key) · (r ? σ(ρ) : 1 − σ(ρ))`, where `g` is
    /// the note-gate logit.
    /// Exactly one atom is a no-op — `(prev_class, false)`, or `rest` when the finger is
    /// already resting — and it is dropped before the draw. Everything else keeps its
    /// relative weight, so greedy stays "the model's most likely *change*" and sampled stays
    /// the model's own conditional. Dropped invalid keys lose their mass rather than
    /// donating it to `rest`, which is what the unconstrained decode does too.
    ///
    /// Returns `None` when nothing is left to pick (every key cell invalid and the finger
    /// already resting) — the caller then leaves the lane alone.
    ///
    /// # Shapes
    ///   - `on_logits` `[io.note_on_finger_width()]` — this finger's logits, raw, note gate at 0
    ///   - `restrike_logit` — this finger's raw sigmoid logit
    ///   - `octave_cond` `[pc_bins · octave_bins]` — this finger's chained octave correction
    #[allow(clippy::too_many_arguments)]
    pub fn collapse_named_finger_host<R: Rng + ?Sized>(
        on_logits: &[f32],
        restrike_logit: f32,
        octave_cond: Option<&[f32]>,
        prev_class: usize,
        drum_lane: bool,
        io: &IoConfig,
        greedy: bool,
        rng: &mut R,
    ) -> Option<FingerOutcome> {
        assert_eq!(io.note_on_finger_width(), on_logits.len());
        let p_on = f64::from(sigmoid_f32(on_logits[0]));
        let p_re = f64::from(sigmoid_f32(restrike_logit));
        let keys = key_distribution(on_logits, octave_cond, drum_lane, io);

        // atoms, in a fixed order so the greedy tie-break is deterministic: rest first,
        // then the keys in class order, each as (no restrike, restrike).
        let mut atoms: Vec<(FingerOutcome, f64)> = Vec::with_capacity(1 + 2 * keys.len());
        if prev_class != 0 {
            atoms.push(((0, false), 1. - p_on)); // release — the no-op only when already resting
        }
        for (class, p) in keys {
            if class != prev_class {
                atoms.push(((class, false), p_on * p * (1. - p_re)));
            }
            atoms.push(((class, true), p_on * p * p_re));
        }
        let weights: Vec<f64> = atoms.iter().map(|&(_, w)| w).collect();
        pick_weighted(&weights, greedy, rng).map(|i| atoms[i].0)
    }
}

pub mod schedule {
    use super::*;
    use crate::song::io::IoConfig;
    use crate::song::note_sequence::ChangeSlot;

    /// Collapse the **scheduler** of one tick: which lane changes, and which of its
    /// slots.
    ///
    /// `acting` is the 16 lanes' `acting` columns in lane order, read as ONE categorical
    /// with a 17th "no lane moves" outcome whose logit is a constant `0` (see
    /// `IoConfig::acting_width`). Drawing from the joint is the whole point of serializing
    /// the lanes — two lanes cannot come out of one draw, so a spurious event has to
    /// displace the real one instead of joining it.
    ///
    /// `change_flat` is `[lanes · change_bins]`; only the acting lane's segment is read,
    /// and only if a lane acts at all.
    ///
    /// **Real io is not a logit read.** A hard io has `acting = 1` on exactly one lane, or
    /// `0` everywhere when the musical step changes nothing — and `0` ties the constant `none`
    /// logit, which an argmax would resolve to lane 0. So the real-io branch tests the
    /// column outright rather than ranking it.
    pub fn collapse_schedule_host<R: Rng + ?Sized>(
        acting: &[f32],
        change_flat: &[f32],
        lanes: usize,
        io: &IoConfig,
        source: DecodeSource,
        rng: &mut R,
    ) -> (Option<usize>, Option<ChangeSlot>) {
        assert_eq!(lanes, acting.len());
        assert_eq!(lanes * io.change_bins(), change_flat.len());
        let actor = if source.is_real_io() {
            acting.iter().position(|&v| v > 0.5)
        } else {
            // the 17th outcome sits at index `lanes`, logit 0.
            let mut with_none = acting.to_vec();
            with_none.push(0.0);
            let pick = super::fingers::pick_class(&with_none, source.is_greedy(), rng);
            (pick < lanes).then_some(pick)
        };
        let change = actor.and_then(|c| {
            let bins = io.change_bins();
            let slot = super::fingers::pick_class(
                &change_flat[c * bins..(c + 1) * bins],
                source.is_greedy(),
                rng,
            );
            ChangeSlot::from_index(slot, io.note_on_fingers)
        });
        (actor, change)
    }
}

#[cfg(test)]
mod tests;
