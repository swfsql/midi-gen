//! The decode of the output heads: from the logits of one tick, or from the real io, to
//! discrete events. [`DecodeSource`] selects the rule: a random draw, an argmax, or a read of
//! the real 0/1 io.
//!
//! - [`binary_classification`] and [`categorical`] draw from a tensor or from a host slice.
//! - [`instrument`], [`fingers`] and [`schedule`] collapse the output heads of one tick on the
//!   host, after one device sync.
//! - The named-slot decodes ([`instrument::collapse_named_instrument_host`] and
//!   [`fingers::collapse_named_finger_host`]) remove each outcome that keeps the named slot as
//!   it is. Thus the named slot moves, as the legality projection requires.
//!
//! A forward-only decode reads the logits of `model.valid()`, never of an autodiff model. The
//! decode asserts give the message `DECODE_ON_AUTODIFF`.

use burn::prelude::*;
use rand::Rng;

/// The message of the three decode asserts: the two categorical draws below and
/// `decode_tick_output_heads` in [`crate::auto_regressive::generation`].
pub(crate) const DECODE_ON_AUTODIFF: &str = "a forward-only decode must not run on autodiff: \
    no backward frees its graph steps, so they accumulate at each tick. Decode on \
    `model.valid()`.";

/// The **decode source**: the kind of values that a decode reads, and the rule that collapses
/// them to discrete events. The legality projection ([`SmfState::clean_decoded_ticks`]) and
/// the host-side collapse functions of this module share it.
///
/// [`SmfState::clean_decoded_ticks`]: crate::auto_regressive::generation::SmfState::clean_decoded_ticks
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeSource {
    /// The **logits** of the model, with a random draw (for example, the free run). A sigmoid
    /// output head draws `Bernoulli(σ(logit))`. A categorical output head draws from its
    /// softmax.
    Sampled,
    /// The **logits** of the model, with an argmax on each output head. It is the decode of
    /// each deterministic render.
    Greedy,
    /// The **real 0/1 io**, not logits: the real ticks of a rollout, for example a
    /// teacher-forced input, the pre-song io or a ground-truth render. The note-gate column
    /// is the **rest sentinel** of the io (`1` = resting). It is the INVERSE of the note-gate
    /// logit, and the decode reads it as such (see [`fingers::collapse_on_and_restrike_host`]).
    /// The decode of real io is always greedy, which is exact on one-hots. Its output heads
    /// are already 0/1 distributions, and the greedy pick applies no softmax.
    RealIo,
}

impl DecodeSource {
    /// Whether the collapse is deterministic (an argmax or a threshold). Only
    /// [`Self::Sampled`] draws.
    pub fn is_greedy(self) -> bool {
        !matches!(self, Self::Sampled)
    }

    /// Whether the input is real 0/1 io, with the rest-sentinel read of the note gate, and not
    /// logits.
    pub fn is_real_io(self) -> bool {
        matches!(self, Self::RealIo)
    }
}

/// The argmax of a slice. A tie gives the **first** index, which is the contract of the greedy
/// decode. `std`'s `Iterator::max_by` gives the *last* maximum on a tie, so this fold uses a
/// strict `>`. A NaN never wins, because `v > best_v` is false for NaN. An empty slice gives
/// `0`.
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

/// Bernoulli draws from a tensor of probabilities or of sigmoid logits.
pub mod binary_classification {
    use super::*;

    /// Draw one `bool` for each element of `tensor`. The probability is `σ(x)` when
    /// `apply_sigmoid` is set, else `x`.
    ///
    /// # Shapes
    ///   - Input tensor `[batch_size]`.
    ///   - Output `[batch_size]`.
    pub fn binary_class_batch<R: Rng + ?Sized>(
        tensor: Tensor<1>,
        apply_sigmoid: bool,
        rng: &mut R,
    ) -> Vec<bool> {
        // move the whole batch to the host in one sync. One device-to-host sync for each
        // element makes a large batch very slow.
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

    /// Draw one `bool` from the one element of `tensor`, as [`binary_class_batch`] does.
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

/// Categorical picks from a tensor or from a host slice: an argmax, or a draw in proportion to
/// the weights.
pub mod categorical {
    use super::*;

    /// Pick one class for each row of `tensor`.
    ///
    /// `greedy = true` takes the **argmax** of each row. It is deterministic, and a tie gives
    /// the first index. It gives the class that the model predicts. `greedy = false` draws
    /// each row from its distribution, so that the generated songs vary. The softmax does not
    /// change the argmax, so `apply_softmax` matters only for the draw.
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
        // move the whole batch to the host in one sync, then pick each row.
        let flat = probabilities.into_data().try_to_vec::<f32>().unwrap();
        multinomial_pick_host(&flat, batch_size, num_classes, greedy, rng)
    }

    /// The host-side pick of [`multinomial_class_batch`], on a row-major
    /// `[batch_size, num_classes]` slice that is ALREADY on the host. Thus several output heads
    /// can share ONE device sync (a single [`burn::tensor::Transaction`]), and then each runs
    /// its pick here. `greedy` takes the argmax, and a tie gives the first index. Else the pick
    /// draws in proportion to the weights.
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

    /// Draw one class from `tensor`, in proportion to its probabilities. The softmax comes
    /// first when `apply_softmax` is set.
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

/// Host-side collapse of the **chained instrument output heads**,
/// `P(group) · P(member | group)`.
pub mod instrument {
    use super::*;
    use crate::song::instruments::{GROUP_NONE, InstrumentPick, instrument_from_group_member};
    use crate::song::io::IoConfig;

    /// Draw the instrument class of each lane (`0` = none, `n` = [`InstrumentIndex`]`(n − 1)`)
    /// from the group and member logits.
    ///
    /// The group draw comes first. Its outcome corrects the member logits before the softmax.
    /// Thus the pair comes from the true joint, not from a product of marginals. Two outcomes
    /// decode to `0`:
    /// - The group is [`GROUP_NONE`]: no instrument. The decode does not read the member.
    /// - The `(group, member)` cell is **impossible**. 15 of the 144 cells have no program
    ///   (Synth Lead 5..7, Sound Effects 4..7, …). The chained output head learns to leave
    ///   them empty, so this branch is a safety net. A stray sample decodes as "no
    ///   selection". The legality projection then keeps the instrument that the lane already
    ///   has.
    ///
    /// # Shapes
    ///   - `group_flat` `[channels, io.instrument_group_bins]` raw
    ///   - `member_flat` `[channels, io.instrument_member_bins]` raw
    ///   - `member_cond` `[channels, groups, members]`: the chained correction of each group
    ///     ([`IoAr::cond_tables`]). `None` on real io.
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

    /// Decode the **named** instrument (a [`ChangeSlot::Instrument`] tick) from the same
    /// `P(group) · P(member | group)` joint. The decode removes each outcome that keeps the
    /// instrument that the lane already holds. It is the instrument twin of
    /// [`super::fingers::collapse_named_finger_host`], for the same reason: the scheduler
    /// named this change slot, so the grammar guarantees that the named slot moves.
    ///
    /// `held_class` is the class that the lane holds now. `None` means that the lane holds no
    /// instrument. The caller passes `None` on the first turn of the lane, and also for a lane
    /// that holds `none` after its turn. On the first turn, each outcome moves the lane, `none`
    /// included: "this lane is unused" is part of the arrangement that the model chooses.
    ///
    /// With `None`, the decode removes no outcome, but it still applies the correction. The
    /// correction is necessary there. The base logits are the marginal over "what does this
    /// lane hold". On a corpus where most lanes hold nothing, that marginal says `none` for
    /// each lane.
    ///
    /// `settle` maps a decoded class to the class that the lane then holds. The caller owns
    /// that policy. On lane 9, a melodic class becomes a kit. A melodic lane ignores a drum
    /// program. A `none` decode keeps the previous instrument.
    ///
    /// The exclusion is exact only with `settle`. Without it, the frequent `none` outcome
    /// resolves back to the held instrument, and the decode gives a no-op again.
    ///
    /// It returns the **decoded** class (`0` = none), so the caller resolves it as usual. It
    /// returns `None` when no outcome moves the lane.
    ///
    /// # Shapes
    ///   - `group_logits` `[io.instrument_group_bins]` raw, `member_logits`
    ///     `[io.instrument_member_bins]` raw
    ///   - `member_cond` `[groups · members]`: the chained member correction of this lane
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
                    *w = 0.; // the no-op: the lane keeps what it holds
                }
            }
        }
        let weights: Vec<f64> = atoms.iter().map(|&(_, w)| w).collect();
        pick_weighted(&weights, greedy, rng).map(|i| atoms[i].0)
    }
}

/// Host-side collapse of the note-on and restrike output heads of each finger, and the pick
/// functions that the other collapses of this module share.
pub mod fingers {
    use super::*;
    use crate::song::instruments::{DRUM_LANE, drum_key};
    use crate::song::io::IoConfig;

    /// The plain logistic sigmoid of one host-side logit.
    fn sigmoid_f32(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// The host-side softmax of raw logits, shifted by the max for numerical stability. An
    /// empty slice gives an empty result. A max that is not finite gives all zeros.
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

    /// Pick one atom of a weighted set. When `greedy` is set, it picks the heaviest atom, and a
    /// tie gives the first index, as in [`argmax_first`]. Else it draws in proportion to the
    /// weights. It gives `None` when each weight is zero. The constrained draws below use
    /// `None` to say "nothing is left to pick", instead of a silent index 0.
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

    /// Pick one class from raw logits. When `greedy` is set, it takes the argmax, and a tie
    /// gives the first index. Else it draws from the softmax, shifted by the max for numerical
    /// stability. A greedy pick on an empty slice gives `0`.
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

    /// Host-side collapse of the note-on and restrike output heads of each finger. It reads
    /// the note-on output head as a **note gate × key split**. It gives the two key-aligned
    /// multi-hots of each lane that the MIDI-writing decode reads. The inputs are
    /// **raw logits**, with no activation. Each finger has `io.note_on_finger_width()` values:
    /// a sigmoid **note gate** (column 0), then the pitch-class, octave and drum-key logits.
    /// The caller reads the note-on, restrike and instrument output heads in one device sync,
    /// and gives the raw logits to this function.
    ///
    /// A finger sounds only when its note gate is on. The **read of the note gate depends on
    /// the input domain** ([`DecodeSource`]):
    /// - [`DecodeSource::Greedy`], LOGITS: column 0 is the note-gate logit (the BCE target is
    ///   "sounds"). `σ(note gate) > 0.5` ⇔ `note gate > 0`, STRICT: `0.0` decodes OFF.
    /// - [`DecodeSource::Sampled`], LOGITS: `Bernoulli(σ(note gate))`.
    /// - [`DecodeSource::RealIo`], REAL 0/1 io: column 0 is the **rest sentinel** of the io
    ///   (`1` = resting), the INVERSE of the note-gate logit. Thus the finger sounds only when
    ///   `col0 < 0.5`. A logit read of real io would fire each resting finger and drop each
    ///   sounding finger. The decode of real io is always greedy. [`DecodeSource`] cannot
    ///   express a sampled decode of real io.
    ///
    /// The greedy key pick is an argmax, which is exact on one-hots. The sampled key pick
    /// draws from the softmax. On a melodic lane, the pick follows the **chain**: the pitch
    /// class, then the octave logits that the pitch class corrects. On lane 9, the pick reads
    /// the flat drum vocabulary. The output class is `key + 1`. Thus class 0 stays the rest
    /// class, and the output keeps the `channels * note_on_bins` layout.
    ///
    /// The restrike bit applies to the key that the finger picked. The strict `> 0` threshold
    /// is exact on both domains (a real-io `0` is no restrike). A resting finger gives
    /// nothing. Two fingers on the same key collapse to one note, with the OR of their
    /// restrike bits.
    ///
    /// It also returns the class that the decode gives **each finger** (`0` = rest). The
    /// key-indexed multi-hots lose *which* finger played which key. The legality projection
    /// needs that identity to encode the tick again in the finger layout of the model (see
    /// `crate::auto_regressive::generation::reconcile_finger_slots`). It does not derive a new
    /// layout.
    ///
    /// The classes are **as decoded**, duplicates included. Two fingers on one key is a legal
    /// state in the middle of a stack: `expand_lane` gives it on a register re-rank.
    /// The legality projection knows the stack bit of the tick, so it decides whether a
    /// collision stays. This decode does not.
    ///
    /// # Shapes
    ///   - `on_logits_flat` `[channels*fingers, io.note_on_finger_width()]` raw, note gate at
    ///     column 0
    ///   - `restrike_logits_flat` `[channels*fingers]` raw sigmoid logits
    ///   - `octave_cond` `[channels*fingers, pc_bins, octave_bins]`: the chained octave
    ///     correction for each pitch class ([`IoAr::cond_tables`]). `None` on real io, where
    ///     the io already names its coordinates.
    ///   - output.0 note-on `[channels * note_on_bins]`, output.1 restrike in the same shape,
    ///     output.2 the finger classes `[channels * fingers]` (`0` = rest)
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
            // the note gate of this finger. The read depends on the domain (see the doc above).
            let note_gate_logit = on_logits_flat[base];
            let note_gate_on = match source {
                // col0 is the rest sentinel of the io: 0 = sounds, 1 = rest
                DecodeSource::RealIo => note_gate_logit < 0.5,
                // σ(note gate) > 0.5, STRICT: an exact 0 decodes as rest
                DecodeSource::Greedy => note_gate_logit > 0.0,
                DecodeSource::Sampled => {
                    rng.random_bool(sigmoid_f32(note_gate_logit).to_f64().clamp(0., 1.))
                }
            };
            if !note_gate_on {
                continue; // a resting finger gives nothing
            }
            // the key. The drum lane reads one entry of its flat vocabulary. Each other lane
            // reads the CHAIN: the pitch class first, then the octave whose logits that pitch
            // class corrects. The draw of the octave from the corrected logits keeps the
            // sampled joint true. With two independent draws, a model split between C2 and D4
            // would give C4 and D2 half the time.
            let key = if channel == DRUM_LANE {
                let slot = pick_class(
                    &on_logits_flat[base + io.drum_key_offset()..base + width],
                    greedy,
                    rng,
                );
                match drum_key(slot) {
                    Some(key) => key as usize,
                    // outside the vocabulary of the corpus: nothing sounds.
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
                // few cells name nothing. The chained octave output head learns to leave them
                // empty. The decode drops a sampled stray. It does not fold it onto a real key.
                if key >= classes - 1 {
                    continue;
                }
                key
            };
            let class = key + 1; // 1..=128
            // `slots` keeps the pick of each finger, collisions included. The note-on
            // multi-hot merges a collision into the one sounding note.
            slots[row] = class;
            on[channel * classes + class] = true;
            // the restrike bit of the key that this finger picked.
            let rp = restrike_logits_flat[row];
            let strike = if greedy {
                rp > 0.0 // σ(restrike) > 0.5, STRICT: a real-io 0 must decode as no restrike
            } else {
                rng.random_bool(sigmoid_f32(rp).to_f64().clamp(0., 1.))
            };
            if strike {
                restrike[channel * classes + class] = true;
            }
        }
        (on, restrike, slots)
    }

    /// The outcome of one finger, as `(class, restrike)`. `class` is `0` for rest, else
    /// `key + 1`. The `bool` is the restrike bit of the strike.
    pub type FingerOutcome = (usize, bool);

    /// The key distribution of one finger, as `(class, probability)` pairs over the classes
    /// that the lane can name. A melodic lane lists the joint of the CHAIN,
    /// `P(pitch class) · P(octave | pitch class)`. It corrects the octave logits of each
    /// pitch class exactly as [`collapse_on_and_restrike_host`] does before its draw. The drum
    /// lane lists its flat vocabulary.
    ///
    /// Some cells name no MIDI key: the pitch-class × octave grid is wider than 128, and
    /// `DRUM_KEYS` is shorter than its segment. This function **drops** them. It does not
    /// fold them onto a neighbour, the same as the unconstrained decode.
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

    /// Decode the **named** finger, the one change slot that the scheduler names at this tick.
    /// It uses the same distribution as [`collapse_on_and_restrike_host`], with the one
    /// **no-op atom removed**.
    ///
    /// # Why this exists
    ///
    /// The scheduler and the content output heads are independent draws from the logits of
    /// one tick. Nothing in the model ties them together. The `change` output head names a
    /// change slot. The note gate of that slot often answers "no change", because the rim
    /// copy pins its marginal to "hold": 15 of 16 lanes hold.
    ///
    /// The projection then has a tick that names a change and a lane tick with no change. The
    /// corpus never shows that tick. On a teacher-forced render, 88 of 248 change ticks
    /// decoded such a no-op (`BACKLOG.md` §Measured evidence). 79 of them were missed onsets.
    /// On each of those, the pitch-class output head named the right class.
    ///
    /// Thus the projection projects the **value** too, not only the structure. `expand_lane`
    /// names only a finger whose key moves or which strikes again, so "the named finger moves"
    /// is a property of the grammar. The condition on it is a legality projection of the same
    /// kind as the acting draw. It does not bias the model.
    ///
    /// # The outcome set
    ///
    /// The next state of a finger is `rest` or `(key, restrike)`, with the weights of the
    /// model: `P(rest) = 1 − σ(g)` and
    /// `P(key, r) = σ(g) · P(key) · (r ? σ(ρ) : 1 − σ(ρ))`. Here `g` is the note-gate logit.
    ///
    /// Exactly one atom is a no-op: `(prev_class, false)`, or `rest` when the finger already
    /// rests. The decode drops it before the draw. Each other atom keeps its relative weight.
    /// Thus greedy stays "the most likely *change* of the model", and sampled stays the
    /// conditional of the model. A dropped invalid key loses its mass, and does not give it to
    /// `rest`. The unconstrained decode does the same.
    ///
    /// It returns `None` when nothing is left to pick: each key cell is invalid, and the finger
    /// already rests. The caller then does not change the lane.
    ///
    /// # Shapes
    ///   - `on_logits` `[io.note_on_finger_width()]`: the raw logits of this finger, note gate
    ///     at 0
    ///   - `restrike_logit`: the raw sigmoid logit of this finger
    ///   - `octave_cond` `[pc_bins · octave_bins]`: the chained octave correction of this
    ///     finger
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

        // the atoms, in a fixed order, so the greedy tie-break is deterministic. Rest comes
        // first, then the keys in class order, each as (no restrike, restrike).
        let mut atoms: Vec<(FingerOutcome, f64)> = Vec::with_capacity(1 + 2 * keys.len());
        if prev_class != 0 {
            atoms.push(((0, false), 1. - p_on)); // the release: a no-op only on a resting finger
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

/// Host-side collapse of the **scheduler**: the acting lane of a tick, and its named slot.
pub mod schedule {
    use super::*;
    use crate::song::io::IoConfig;
    use crate::song::note_sequence::ChangeSlot;

    /// Collapse the **scheduler** of one tick: which lane changes, and which of its change
    /// slots.
    ///
    /// `acting` holds the `acting` columns of the 16 lanes, in lane order. The decode reads
    /// them as ONE categorical, with a 17th "no lane moves" outcome whose logit is a constant
    /// `0` (see `IoConfig::acting_width`). The draw from the joint is the purpose of the lane
    /// serialization. One draw cannot give two lanes. Thus a false event must take the place
    /// of the real one, and cannot join it.
    ///
    /// `change_flat` is `[lanes · change_bins]`. The decode reads only the segment of the
    /// acting lane, and only when a lane acts.
    ///
    /// **Real io is not a logit read.** A hard io has `acting = 1` on exactly one lane, or `0`
    /// on each lane when the musical step changes nothing. A `0` ties the constant `none`
    /// logit, and an argmax resolves that tie to lane 0. Thus the real-io branch tests the
    /// column directly, and does not rank it.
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
            // the 17th outcome is at index `lanes`, with logit 0.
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
