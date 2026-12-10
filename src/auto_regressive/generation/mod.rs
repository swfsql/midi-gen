//! **Generation**: the rollout that decodes the model tick by tick, and the MIDI writer.
//!
//! Tick 0 comes from the primed start latents ([`IoAr::prime`]). Each later tick feeds the
//! previous cleaned io tick. The rollout decodes the logits of the next tick into a hard 0/1
//! tick, emits its MIDI and feeds it back. The model input and its output are the same hard
//! io, so the rollout has no round trip.
//!
//! **The legality projection** (ADR-0009) keeps each decoded tick inside the grammar:
//!
//! 1. The acting draw names one lane and its named slot.
//! 2. Each other lane feeds back its stored io and emits nothing.
//! 3. The next lane tick of the acting lane is its previous one, with only the named slot
//!    decoded again. The restrike pulses clear either way.
//! 4. The named slot comes from the distribution of the model, with its one no-op value
//!    removed ([`crate::sampling::fingers::collapse_named_finger_host`],
//!    [`crate::sampling::instrument::collapse_named_instrument_host`]).
//!
//! So a resting named finger strikes on its own best key, and a sounding one releases, moves
//! or restrikes. A real io is exempt: it names its own values, and the grid makes the move.
//! The instrument decode removes its no-op only where the lane already holds an instrument.
//! That lane tick is also the only one that lifts the instrument lock of the MIDI writer.
//! "Instrument → other instrument" is the only instrument change of the corpus.
//!
//! **A named slot can have no legal move**: an instrument with no other choice, or a finger
//! whose key distribution names no MIDI key. The tick is then a hold with no acting lane, and
//! the musical step does not settle on it (ADR-0009). The stack-runaway guard limits a run of
//! such ticks.
//!
//! **The freeze is an io operation.** A frozen lane feeds back its stored io. The state of the
//! layer stack is joint over the 16 lanes, and a frozen lane must look static to it.
//!
//! **Timing.** A rollout whose inputs are all real (the teacher-forced render and the
//! ground-truth dump) takes its timing from the real grid (`Rollout::timing_from_real_grid`).
//! The musical-step position is a counter, so one wrong decoded stack bit would move it for the
//! rest of the render. With real timing, the model input does not depend on the decode. So the
//! whole span runs in one chunked forward (`chunked_span`), the same call as a training window.
//! A free run takes its timing from its own decode.
//!
//! The test `a_chunked_span_answers_every_tick_exactly_as_stepping_would` holds the chunked
//! span against the recurrent steps, with the clock on.
//!
//! **Batched decodes.** A free run is autoregressive, so its decodes ride the batch of the
//! model (`Rollout::outputs`). Each tick is one batched `step`. Each value of a rollout
//! (`settled`, `musical_step_pos`, `pos_in_musical_step`, `last_clean_info`, the `SmfState`)
//! exists once for each decode. The rows are decode-major, `ibatch · 16 + lane`, as in
//! [`SmfState::clean_decoded_ticks`]. Two tests hold the independence of the rows:
//!
//! - `a_batched_step_keeps_its_rows_independent`: no leak through the state.
//! - `a_batched_clean_keeps_its_rows_independent_and_lets_them_decode_differently`: no leak
//!   through the `SmfState`, and a sampled decode does not change the greedy decode beside it.
//!
//! A greedy decode draws nothing from the rng, and the rows run in index order. So the sampled
//! free run keeps its random stream.
//!
//! Forward-only work runs on `model.valid()`. The decode asserts refuse an autodiff model,
//! because a forward-only decode on autodiff never frees its graph steps.

use crate::auto_regressive::model::{ChainInputs, IoAr, IoArConfig, LANES};
use crate::auto_regressive::train::aligned::AlignedSong;
use crate::cli::AppArgs;
use crate::sampling::{DECODE_ON_AUTODIFF, DecodeSource};
use crate::song::instruments::InstrumentIndex;
use crate::song::io::IoConfig;
use crate::song::note_sequence::{ChannelsNotes, NoteSequenceConfig, SingleTickNotes};
use burn::prelude::*;
use burn_mamba::burn_stack::utils::ClassCursors;
use burn_mamba::prelude::*;
use core::time::Duration;
use midly::num::*;
use midly::{MidiMessage, TrackEvent, TrackEventKind};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::{HashMap, HashSet};

/// `--lane-diag`: offline dump of per-lane logits for one span.
///
/// Diagnostic only. Nothing in training, inference, or render paths reads it.
pub mod lane_diag;
pub mod render;

/// Configuration for song generation and diagnostic renders.
#[derive(Config, Debug)]
pub struct GenerationConfig {
    /// Model configuration.
    pub model: IoArConfig,

    /// Quantization, metrical timing, and tempo configuration for MIDI output.
    pub note_sequence_config: NoteSequenceConfig,

    /// The io layout of the model.
    pub io: IoConfig,

    /// Number of songs per batch. Must be 1.
    #[config(default = 1)]
    pub batch_size: usize,

    /// Number of ticks to free-run per song after the teacher-forced seed.
    ///
    /// Counts ticks, not musical steps, because a stack spans multiple ticks.
    #[config(default = 32)]
    pub max_ticks: usize,

    /// Number of songs to generate. [`Self::batch_size`] does not change the total count.
    #[config(default = 10)]
    pub items: usize,

    /// Seed for the random number generator and device.
    #[config(default = 0)]
    pub seed: u64,
}

impl GenerationConfig {
    /// Upper bound on the musical duration of a rollout.
    ///
    /// Reached only when each tick is one musical step (a stack adds no duration).
    pub fn max_duration(&self) -> Duration {
        let micros = self.note_sequence_config.duration_per_musical_step().as_micros()
            * self.max_ticks as u128;
        Duration::from_micros(micros as u64)
    }

    /// Set [`Self::max_ticks`] from `max_duration`, rounding down to whole musical steps.
    pub fn with_max_duration(mut self, max_duration: Duration) -> Self {
        let max_ticks = max_duration.as_micros()
            / self.note_sequence_config.duration_per_musical_step().as_micros();
        self.max_ticks = max_ticks as usize;
        self
    }
}

/// Batch index in [`SmfState`].
pub type Batch = usize;
/// MIDI channel number (`0..=15`).
pub type Channel = u4;
/// MIDI key number (`0..=127`).
pub type Key = u7;

/// Diagnostic phase-marker key at song start (C3, held 2 musical steps).
pub const MARKER_KEY_START: u8 = 48; // C3
/// Diagnostic phase-marker key at teacher-to-free-run switch (C5, held 2 musical steps).
pub const MARKER_KEY_SWITCH: u8 = 72; // C5
/// Diagnostic phase-marker key at song end (C4, held 4 musical steps).
pub const MARKER_KEY_END: u8 = 60; // C4 (middle C)

/// Timing and feedback protocol for [`SmfState::clean_decoded_ticks`].
#[derive(Clone, Copy, Debug)]
pub enum CleanMode {
    /// All-lanes pass for pre-collapsed settled ticks.
    ///
    /// Timing advances one quantization per tick. The transparent all-null and instrument
    /// tick protocol applies, and each lane keeps its own decoded values.
    Reconstruction,
    /// Serialized rollout pass driven by the decoded stack bit.
    ///
    /// Timing advances one quantization at the first tick of each musical step.
    /// Continuation ticks add no duration, and the transparent null-block protocol is off.
    /// Only the acting lane from the `acting` output head may change per tick.
    ///
    /// [`SmfState::clean_decoded_ticks`] returns [`TickSchedule`] for each batch row.
    /// The caller copies the stored io of every frozen lane onto the next input.
    Generation,
}

impl CleanMode {
    fn is_generation(&self) -> bool {
        matches!(self, Self::Generation)
    }
}

/// Resolved schedule of one tick under the serialized grammar.
///
/// [`SmfState::clean_decoded_ticks`] returns one schedule per batch row.
/// The caller uses it to freeze all other lanes on the next input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TickSchedule {
    /// Lane that changes at this tick, or `None` if no lane changes.
    pub actor: Option<usize>,
    /// Change slot of the acting lane. `None` when `actor` is `None`.
    pub change: Option<crate::song::note_sequence::ChangeSlot>,
    /// Global stack bit: `true` when more ticks of this musical step follow.
    pub more: bool,
}

/// Mutable state for incremental MIDI emission and the legality projection across a rollout.
pub struct SmfState<'a> {
    /// Output MIDI files, with shape [`GenerationConfig::batch_size`].
    pub smfs: Vec<midly::Smf<'a>>,
    /// Sounding keys, tracked as `(batch, channel, key)`.
    pub active_notes: HashSet<(Batch, Channel, Key)>,
    /// Assigned instrument for each `(batch, channel)` pair.
    pub active_instruments: HashMap<(Batch, Channel), Option<InstrumentIndex>>,
    /// Pending MIDI delta ticks, with shape [`GenerationConfig::batch_size`].
    ///
    /// See [`Self::inc_delta`] and [`Self::get_and_reset_delta`].
    delta_acc: Vec<usize>,
    /// Previous cleaned note-on finger assignment per `(batch, channel)` (`0` = rest).
    ///
    /// Carries the model's own decoded layout across [`SmfState::clean_decoded_ticks`] calls.
    /// Pins held keys to the finger holding them (see [`reconcile_finger_slots`]).
    /// [`SingleTickNotes::write_io`] derives restrike bits from these slots and `note_off_after`.
    prev_slots: HashMap<(Batch, usize), Vec<usize>>,
    /// Per-batch flag indicating that the previous decoded tick was empty.
    ///
    /// Used only by [`CleanMode::Reconstruction`] to mark the next tick as an instrument tick.
    prev_all_null: Vec<bool>,
    /// Per-batch flag set after the first tick under [`CleanMode::Generation`].
    ///
    /// Skips the clock advance on the very first tick.
    seen_first: Vec<bool>,
    /// Per-batch previous tick's global stack bit under [`CleanMode::Generation`].
    ///
    /// The MIDI delta time advances at a tick only when `prev_more` is `false`.
    prev_more: Vec<bool>,
    /// Last-struck key class (`1..=128`, `0` = never struck) per finger and `(batch, channel)`.
    ///
    /// Under [`CleanMode::Generation`], resting fingers copy their held key into encoded io.
    held_keys: HashMap<(Batch, usize), Vec<usize>>,
}

/// Resolve a decoded instrument class (`0` = none, `n` = [`InstrumentIndex`]`(n - 1)`).
///
/// Channel 9 is always the drum channel.
/// A non-drum instrument decoded on channel 9 becomes the standard drum program.
/// A drum instrument decoded on another channel becomes `None`.
/// The caller then keeps the channel's held instrument or leaves it unset.
fn resolve_decoded_instrument(instr_class: usize, ichannel: usize) -> Option<InstrumentIndex> {
    let instr = match instr_class {
        0 => return None,
        n => InstrumentIndex(n - 1),
    };
    match (instr.is_drum(), ichannel == 9) {
        (true, true) | (false, false) => Some(instr), // valid kind for the channel
        (false, true) => Some(InstrumentIndex::from_drum_program(u7::new(0))), // convert to drums
        (true, false) => None, // drum on non-drum channel: ignore and hold previous
    }
}

/// Reconcile a channel's note-on finger slots (`0` = rest) for the cleaned io.
///
/// Keeps the model's own finger assignment instead of deriving one from
/// [`FingerLayout::Sticky`](crate::song::io::FingerLayout::Sticky).
/// Deriving sticky slots drops register bands and across-rest parking built by
/// [`assign_moving_hand_fingers`](crate::song::note_sequence::assign_moving_hand_fingers).
///
/// `decoded` holds the decoded per-finger classes, and `prev` holds the previous slots.
/// `note_on` is the cleaned multi-hot (`note_on_bins` wide), without dropped notes.
/// `settled` is `true` when no stack tick follows.
///
/// [`expand_lane`](crate::song::note_sequence::expand_lane) can place two fingers on one key
/// mid-stack during a register re-rank.
/// Collisions pass through when `settled` is `false`.
/// When `settled` is `true`, the newcomer finger releases so the existing finger keeps the key.
///
/// Three passes:
/// 1. Pin held keys to the finger holding them.
///    This removes non-strike drift that would look like two slot changes in one tick.
///    At a settled tick, the lowest-index finger keeps any carried collision.
/// 2. Keep each remaining decoded key on its decoded finger.
/// 3. Place any displaced key onto the lowest free finger.
///    Distinct kept keys never exceed `fingers`, so room always exists.
fn reconcile_finger_slots(
    decoded: &[usize],
    prev: &[usize],
    note_on: &[f32],
    settled: bool,
    fingers: usize,
) -> Vec<usize> {
    debug_assert_eq!(fingers, decoded.len());
    debug_assert_eq!(fingers, prev.len());
    // A class survives when it still sounds on the cleaned tick (index 0 = rest).
    let kept = |class: usize| class != 0 && note_on.get(class).copied().unwrap_or(0.) != 0.;

    let mut slots = vec![0usize; fingers];
    let mut taken: HashSet<usize> = HashSet::new();

    // 1. Held keys keep their existing finger (lowest index wins carried collisions).
    for f in 0..fingers {
        let k = prev[f];
        if kept(k) && taken.insert(k) {
            slots[f] = k;
        }
    }
    // 2. Remaining decoded keys stay on their decoded finger.
    let mut displaced: Vec<usize> = Vec::new();
    for f in 0..fingers {
        let k = decoded[f];
        // Already pinned to this finger in pass 1.
        if !kept(k) || slots[f] == k {
            continue;
        }
        // Settled ticks forbid collisions, so release the newcomer finger.
        if settled && taken.contains(&k) {
            continue;
        }
        if slots[f] == 0 {
            slots[f] = k;
            taken.insert(k);
        } else {
            displaced.push(k); // A held key already holds this finger.
        }
    }
    // 3. Place displaced keys onto free fingers in ascending order.
    let free: Vec<usize> = (0..fingers).filter(|&f| slots[f] == 0).collect();
    let mut free = free.into_iter();
    for k in displaced {
        match free.next() {
            Some(f) => slots[f] = k,
            None => break,
        }
    }
    slots
}

/// Output heads of one tick, collapsed to host-side discrete events by
/// [`decode_tick_output_heads`].
struct TickOutputHeads {
    /// Key-aligned per-channel note-on multi-hot, `[16 * note_on_bins]` (class 0 = rest).
    notes_on: Vec<bool>,
    /// Key-aligned per-channel restrike multi-hot, with the same layout as `notes_on`.
    restrike: Vec<bool>,
    /// Per-channel decoded instrument class, `[16]` (`0` = none).
    instr: Vec<usize>,
    /// Global stack bit (`true` when more ticks of this musical step follow).
    ///
    /// Averaged across the 16 per-lane logits before the sigmoid.
    stack_bit: bool,
    /// Acting lane drawn from the 17-way acting categorical, or `None` for a hold.
    actor: Option<usize>,
    /// Change slot of the acting lane. `None` when `actor` is `None`.
    change: Option<crate::song::note_sequence::ChangeSlot>,
    /// Per-finger slot assignment, `[16 * note_on_fingers]` (`0` = rest).
    ///
    /// Preserves finger identity across the flat-key collapse (see [`reconcile_finger_slots`]).
    slots: Vec<usize>,
    /// Raw host logits read from the same [`burn::tensor::Transaction`].
    ///
    /// Used to decode the named slot again under the legality projection (see [`TickRaw`]).
    raw: TickRaw,
}

/// Raw host-side output-head logits for one tick, read by [`decode_tick_output_heads`].
///
/// Used to decode the named slot again with its no-op outcome removed.
/// Because the rim copy pins content marginals to hold, unconstrained draws often skip the
/// named change.
/// See [`crate::sampling::fingers::collapse_named_finger_host`].
struct TickRaw {
    /// Note-on logits, `[16 * fingers, io.note_on_finger_width()]`, row-major.
    on: Vec<f32>,
    /// Restrike logits, `[16 * fingers]`.
    restrike: Vec<f32>,
    /// Instrument group logits, `[16, io.instrument_group_bins]`.
    group: Vec<f32>,
    /// Instrument member logits, `[16, io.instrument_member_bins]`.
    member: Vec<f32>,
    /// Chained octave correction table, `[16 * fingers, pc_bins, octave_bins]`. `None` on real io.
    octave_cond: Option<Vec<f32>>,
    /// Chained member correction table, `[16, groups, members]`. `None` on real io.
    member_cond: Option<Vec<f32>>,
    /// Named-slot logit correction, `[16, io_dim]` (see [`IoArConfig::named_cond`]).
    ///
    /// Added only to the named slot's logits before decoding it again.
    /// Unconstrained collapses read the marginal logits instead.
    /// `None` on real io or when the option is off.
    ///
    /// [`IoArConfig::named_cond`]: crate::auto_regressive::model::IoArConfig::named_cond
    named_cond: Option<Vec<f32>>,
}

impl TickRaw {
    /// Decode `lane`'s finger `f` again under the rule that the named finger moves.
    ///
    /// Returns `None` when no legal move exists, and the caller keeps the lane unchanged.
    fn named_finger<R: rand::Rng + ?Sized>(
        &self,
        lane: usize,
        f: usize,
        prev_class: usize,
        io: &IoConfig,
        greedy: bool,
        rng: &mut R,
    ) -> Option<(usize, bool)> {
        let (fingers, width) = (io.note_on_fingers, io.note_on_finger_width());
        let finger_at = lane * fingers + f;
        let (pc_bins, oct_bins) = (io.key_pc_bins, io.key_octave_bins);
        // Add the scheduler-to-content correction to this finger's columns.
        let (block, restrike) = match self.named_slice(lane, io) {
            Some(d) => (
                self.on[finger_at * width..(finger_at + 1) * width]
                    .iter()
                    .zip(&d[f * width..(f + 1) * width])
                    .map(|(l, c)| l + c)
                    .collect::<Vec<f32>>(),
                self.restrike[finger_at] + d[io.note_on_width() + f],
            ),
            None => (
                self.on[finger_at * width..(finger_at + 1) * width].to_vec(),
                self.restrike[finger_at],
            ),
        };
        let cond_width = pc_bins * oct_bins;
        crate::sampling::fingers::collapse_named_finger_host(
            &block,
            restrike,
            self.octave_cond
                .as_deref()
                .map(|c| &c[finger_at * cond_width..(finger_at + 1) * cond_width]),
            prev_class,
            lane == crate::song::instruments::DRUM_LANE,
            io,
            greedy,
            rng,
        )
    }

    /// Named-slot correction slice `[io_dim]` for `lane`, or `None` when absent.
    fn named_slice<'a>(&'a self, lane: usize, io: &IoConfig) -> Option<&'a [f32]> {
        let d = self.named_cond.as_deref()?;
        let io_dim = io.io_dim();
        Some(&d[lane * io_dim..(lane + 1) * io_dim])
    }

    /// Decode `lane`'s instrument again under the rule that the named instrument moves.
    ///
    /// `settle` maps a decoded class to the class the lane holds after decoding.
    /// See [`crate::sampling::instrument::collapse_named_instrument_host`].
    fn named_instrument<R: rand::Rng + ?Sized>(
        &self,
        lane: usize,
        held_class: Option<usize>,
        settle: impl Fn(usize) -> usize,
        io: &IoConfig,
        greedy: bool,
        rng: &mut R,
    ) -> Option<usize> {
        let (groups, members) = (io.instrument_group_bins, io.instrument_member_bins);
        // Add the scheduler-to-content correction to both instrument axes.
        let at = io.note_on_width() + io.note_on_fingers;
        let add = |base: &[f32], off: usize| -> Vec<f32> {
            match self.named_slice(lane, io) {
                Some(d) => base
                    .iter()
                    .zip(&d[at + off..at + off + base.len()])
                    .map(|(l, c)| l + c)
                    .collect(),
                None => base.to_vec(),
            }
        };
        let group = add(&self.group[lane * groups..(lane + 1) * groups], 0);
        let member = add(&self.member[lane * members..(lane + 1) * members], groups);
        crate::sampling::instrument::collapse_named_instrument_host(
            &group,
            &member,
            self.member_cond
                .as_deref()
                .map(|c| &c[lane * groups * members..(lane + 1) * groups * members]),
            held_class,
            settle,
            io,
            greedy,
            rng,
        )
    }
}

/// Decode one batch element's single tick `[16, 1, io_dim]` into discrete events.
///
/// Collapses each finger to a key and restrike bit in flat `[16 * note_on_bins]` slices.
/// Reads all output heads and chained correction tables in one [`burn::tensor::Transaction`].
/// Chained draws happen host-side because each second factor needs the first draw's outcome.
fn decode_tick_output_heads(
    single_batch_decoded_tick: Tensor<3>,
    cond: Option<&CondTables>,
    io: &IoConfig,
    source: DecodeSource,
    rng: &mut ChaCha8Rng,
) -> TickOutputHeads {
    let [
        channels_notes_on,
        channels_restrike,
        channels_groups,
        channels_members,
        channels_stack,
        channels_acting,
        channels_change,
    ] = io.split(single_batch_decoded_tick);
    assert_eq!([16, 1, io.note_on_width()], channels_notes_on.dims());
    assert_eq!([16, 1, io.restrike_width()], channels_restrike.dims());
    assert_eq!([16, 1, io.instrument_group_bins], channels_groups.dims());
    assert_eq!([16, 1, io.instrument_member_bins], channels_members.dims());

    let on_p = channels_notes_on.reshape([16 * io.note_on_fingers, io.note_on_finger_width()]);
    let restrike_p = channels_restrike.reshape([16 * io.note_on_fingers]);
    // Keep both instrument axes raw so the host adds the group correction before normalizing.
    let group_p = channels_groups.reshape([16, io.instrument_group_bins]);
    let member_p = channels_members.reshape([16, io.instrument_member_bins]);
    // Average the 16 per-lane stack logits into one global stack logit before sigmoid.
    let stack_p =
        burn::tensor::activation::sigmoid(channels_stack.reshape([16]).mean().reshape([1]));
    // Keep acting and change raw so the host collapses the joint categorical.
    let acting_p = channels_acting.reshape([16]);
    let change_p = channels_change.reshape([16 * io.change_bins()]);
    assert!(!on_p.device().is_autodiff(), "{DECODE_ON_AUTODIFF}");
    // Sync all output heads and chained correction tables in one transaction.
    let mut tx = burn::tensor::Transaction::default()
        .register(on_p)
        .register(restrike_p)
        .register(group_p)
        .register(member_p)
        .register(stack_p)
        .register(acting_p)
        .register(change_p);
    if let Some(cond) = cond {
        tx = tx
            .register(cond.octave.clone())
            .register(cond.member.clone());
        if let Some(named) = &cond.named {
            tx = tx.register(named.clone());
        }
    }
    let data = tx.execute();
    let mut it = data.into_iter();
    let mut next = || it.next().expect("Transaction returned too few tensors.");
    let on_flat = next().try_to_vec::<f32>().unwrap();
    let restrike_flat = next().try_to_vec::<f32>().unwrap();
    let group_flat = next().try_to_vec::<f32>().unwrap();
    let member_flat = next().try_to_vec::<f32>().unwrap();
    let d_stack = next();
    let acting_flat = next().try_to_vec::<f32>().unwrap();
    let change_flat = next().try_to_vec::<f32>().unwrap();
    let (octave_cond, member_cond) = match cond {
        Some(_) => (
            Some(next().try_to_vec::<f32>().unwrap()),
            Some(next().try_to_vec::<f32>().unwrap()),
        ),
        None => (None, None),
    };
    // Read named_cond last because `tx` registers it last.
    let named_cond = cond
        .filter(|c| c.named.is_some())
        .map(|_| next().try_to_vec::<f32>().unwrap());
    // Use strict `> 0.5`: on real io, settled tick value 0 gives sigmoid(0) = 0.5.
    let stack_bit = d_stack.try_to_vec::<f32>().unwrap()[0] > 0.5;
    let (actor, change) = crate::sampling::schedule::collapse_schedule_host(
        &acting_flat,
        &change_flat,
        16,
        io,
        source,
        rng,
    );
    let (notes_on, restrike, slots) = crate::sampling::fingers::collapse_on_and_restrike_host(
        &on_flat,
        &restrike_flat,
        octave_cond.as_deref(),
        16,
        io,
        source,
        rng,
    );
    let instr = crate::sampling::instrument::collapse_group_member_host(
        &group_flat,
        &member_flat,
        member_cond.as_deref(),
        16,
        io,
        source,
        rng,
    );
    TickOutputHeads {
        notes_on,
        restrike,
        instr,
        stack_bit,
        actor,
        change,
        slots,
        raw: TickRaw {
            on: on_flat,
            restrike: restrike_flat,
            group: group_flat,
            member: member_flat,
            octave_cond,
            member_cond,
            named_cond,
        },
    }
}

/// Chained output-head correction tables for one tick from [`IoAr::cond_tables`].
///
/// `None` on real io, where hard 0/1 coordinates already define each value.
pub struct CondTables {
    /// Octave corrections, `[batch * 16, fingers, pitch_class, octave]`.
    pub octave: Tensor<4>,
    /// Instrument member corrections, `[batch * 16, groups, members]`.
    pub member: Tensor<3>,
    /// Named-slot corrections, `[batch * 16, io_dim]` (see [`IoArConfig::named_cond`]).
    ///
    /// Holds per-slot logit deltas in each slot's own columns. `None` when disabled.
    pub named: Option<Tensor<2>>,
}

impl CondTables {
    /// Slice this batch element's 16 lanes (`batch * 16 + lane`).
    fn narrow_batch(&self, ibatch: usize) -> Self {
        Self {
            octave: self.octave.clone().narrow(0, ibatch * 16, 16),
            member: self.member.clone().narrow(0, ibatch * 16, 16),
            named: self.named.clone().map(|n| n.narrow(0, ibatch * 16, 16)),
        }
    }
}

impl<'a> SmfState<'a> {
    /// Create an empty MIDI writer state with one track per batch row.
    pub fn new(batch_size: usize, config: &NoteSequenceConfig) -> Self {
        let smf_header = midly::Header::new(
            midly::Format::SingleTrack,
            midly::Timing::Metrical(u15::new(config.metrical_timing as u16)),
        );
        log::info!("Saved header: {smf_header:?}");
        let tempo = (60_000_000. / config.tempo_bpm).round() as u32;
        log::info!("Saved tempo: {tempo}");
        let tempo = midly::MetaMessage::Tempo(u24::new(tempo));
        let tempo = TrackEventKind::Meta(tempo);
        let tempo = TrackEvent {
            delta: u28::new(0),
            kind: tempo,
        };
        let mut smfs: Vec<midly::Smf> = Vec::with_capacity(batch_size);
        for _batch in 0..batch_size {
            let mut smf = midly::Smf::new(smf_header);
            smf.tracks.push(midly::Track::new());
            smf.tracks[0].push(tempo);
            smfs.push(smf);
        }
        Self {
            smfs,
            active_notes: HashSet::new(),
            active_instruments: HashMap::new(),
            delta_acc: vec![0; batch_size],
            prev_slots: HashMap::new(),
            prev_all_null: vec![false; batch_size],
            seen_first: vec![false; batch_size],
            prev_more: vec![false; batch_size],
            held_keys: HashMap::new(),
        }
    }
    /// Add `amount` MIDI ticks (rounded) to the pending delta time of batch row `i`.
    pub fn inc_delta(&mut self, i: usize, amount: f64) {
        self.delta_acc[i] += amount.round() as usize;
    }

    /// Return the pending delta time of batch row `i` and reset it to zero.
    pub fn get_and_reset_delta(&mut self, i: usize) -> u28 {
        let tmp = self.delta_acc[i];
        self.delta_acc[i] = 0;
        u28::new(tmp as u32)
    }

    /// Push one MIDI channel message onto batch row `ibatch`, consuming its pending delta time.
    fn push_midi(&mut self, ibatch: usize, channel: u4, message: MidiMessage) {
        let event = TrackEvent {
            delta: self.get_and_reset_delta(ibatch),
            kind: TrackEventKind::Midi { channel, message },
        };
        self.smfs[ibatch].tracks[0].push(event);
    }

    /// Emit a diagnostic phase-marker key on every free channel of `ibatch`.
    ///
    /// Bypasses decode state. One musical step after the last event, `key` sounds for
    /// `hold_musical_steps` musical steps on channels where `key` is not sounding.
    /// Skipping sounding keys keeps `active_notes` accurate mid-rollout.
    /// See [`MARKER_KEY_START`], [`MARKER_KEY_SWITCH`], and [`MARKER_KEY_END`].
    pub fn emit_marker_note(
        &mut self,
        ibatch: usize,
        quantization: usize,
        key: u8,
        hold_musical_steps: usize,
    ) {
        let vel = u7::new(64);
        let key = u7::new(key);
        let channels: Vec<u4> = (0..16u8)
            .map(u4::new)
            .filter(|&ch| !self.active_notes.contains(&(ibatch, ch, key)))
            .collect();
        // Advance one musical step before striking the marker on free channels.
        self.inc_delta(ibatch, quantization as f64);
        for &channel in &channels {
            let event = TrackEvent {
                delta: self.get_and_reset_delta(ibatch),
                kind: TrackEventKind::Midi {
                    channel,
                    message: MidiMessage::NoteOn { key, vel },
                },
            };
            self.smfs[ibatch].tracks[0].push(event);
        }
        // Hold the marker, then release it on the same channels.
        self.inc_delta(ibatch, (hold_musical_steps * quantization) as f64);
        for &channel in &channels {
            let event = TrackEvent {
                delta: self.get_and_reset_delta(ibatch),
                kind: TrackEventKind::Midi {
                    channel,
                    message: MidiMessage::NoteOff { key, vel },
                },
            };
            self.smfs[ibatch].tracks[0].push(event);
        }
    }

    /// Close a rollout: end sounding notes, then emit [`MARKER_KEY_END`] (C4, 4 musical steps).
    ///
    /// Advances one musical step after the last event before ending remaining notes.
    /// Playing one shared pitch makes each channel's instrument audible.
    pub fn emit_closing_diagnostic(&mut self, ibatch: usize, quantization: usize) {
        // Advance one musical step, then close remaining note-ons in sorted order.
        self.inc_delta(ibatch, quantization as f64);
        let mut dangling: Vec<(u4, u7)> = self
            .active_notes
            .iter()
            .filter(|(b, _, _)| *b == ibatch)
            .map(|&(_, channel, key)| (channel, key))
            .collect();
        dangling.sort_unstable_by_key(|(channel, key)| (channel.as_int(), key.as_int()));
        for (channel, key) in dangling {
            self.active_notes.remove(&(ibatch, channel, key));
            let event = TrackEvent {
                delta: self.get_and_reset_delta(ibatch),
                kind: TrackEventKind::Midi {
                    channel,
                    message: MidiMessage::NoteOff {
                        key,
                        vel: u7::new(64),
                    },
                },
            };
            self.smfs[ibatch].tracks[0].push(event);
        }
        self.emit_marker_note(ibatch, quantization, MARKER_KEY_END, 4);
    }

    /// Clean and emit one channel of one decoded tick.
    ///
    /// Applies the instrument lock, emits MIDI note and program events, updates finger slots,
    /// and writes held keys and the stack bit under [`CleanMode::Generation`].
    /// `notes_on` and `restrike` are key-aligned slices (`note_on_bins` wide).
    /// `decoded_slots` holds `note_on_fingers` class indices, and `note_clean` holds the output.
    #[allow(clippy::too_many_arguments)]
    fn emit_channel_tick(
        &mut self,
        ibatch: usize,
        ichannel: usize,
        notes_on: &[bool],
        restrike: &[bool],
        decoded_slots: &[usize],
        instr: usize,
        // True when the legality projection moved this lane's instrument slot, which lifts the
        // instrument lock for this lane tick.
        instrument_named: bool,
        stack_bit: bool,
        note_clean: &mut SingleTickNotes,
        mode: CleanMode,
        io: &IoConfig,
    ) {
        // Note-offs and restrikes both run inside the note-on loop below.

        // Lock the instrument once set unless `instrument_named` lifts the lock.
        // Initial sets (`None` to `Some`) always apply, and channels with no instrument drop notes.
        let instr_key = (ibatch, u4::new(ichannel as u8));
        let held = self.active_instruments.get(&instr_key).copied().flatten();
        // Keep the held instrument when locked, or accept an initial set when unset.
        // Under the serialized grammar, `instrument_named` lifts the lock for this lane tick.
        let instr = match resolve_decoded_instrument(instr, ichannel) {
            Some(decoded) if instrument_named => Some(decoded),
            resolved => {
                if held.is_some() {
                    held
                } else {
                    resolved
                }
            }
        };
        let previous = self.active_instruments.insert(instr_key, instr).flatten();
        // Carry the held instrument on every tick to match the training representation.
        note_clean.set_instrument(instr);
        if previous != instr {
            // Emit a ProgramChange on an initial set or a scheduler-named change.
            if let Some(instr) = instr {
                let message = MidiMessage::ProgramChange {
                    program: instr.non_drum_program().or(instr.drum_program()).unwrap(),
                };
                self.push_midi(ibatch, u4::new(ichannel as u8), message);
            }
        } // instrument

        // Emit note events only for channels with an instrument.
        if instr.is_some() {
            // loop over the note-on keys
            for (key, note_on) in notes_on.iter().skip(1).enumerate() {
                let set_key = (ibatch, u4::new(ichannel as u8), u7::new(key as u8));
                match (self.active_notes.contains(&set_key), *note_on) {
                    (false, false) => {} // Keep resting.
                    (false, true) => {
                        // New note-on.
                        note_clean.set_on(u7::new(key as u8));
                        self.active_notes.insert(set_key);
                        let message = MidiMessage::NoteOn {
                            key: u7::new(key as u8),
                            vel: u7::new(64),
                        };
                        self.push_midi(ibatch, u4::new(ichannel as u8), message);
                    }
                    (true, false) => {
                        // Note-off when a sounding key becomes inactive.
                        note_clean.set_off(u7::new(key as u8));
                        self.active_notes.remove(&set_key);
                        let message = MidiMessage::NoteOff {
                            key: u7::new(key as u8),
                            vel: u7::new(64),
                        };
                        self.push_midi(ibatch, u4::new(ichannel as u8), message);
                    }
                    (true, true) => {
                        // Key still sounds. `restrike` uses key + 1 (index 0 = rest sentinel).
                        // When set, close and reopen the note on the same tick.
                        note_clean.set_on(u7::new(key as u8));
                        if restrike[key + 1] {
                            // Set note_off_after so `SingleTickNotes::write_io` emits restrike.
                            note_clean.set_off(u7::new(key as u8));
                            for message in [
                                MidiMessage::NoteOff {
                                    key: u7::new(key as u8),
                                    vel: u7::new(64),
                                },
                                MidiMessage::NoteOn {
                                    key: u7::new(key as u8),
                                    vel: u7::new(64),
                                },
                            ] {
                                self.push_midi(ibatch, u4::new(ichannel as u8), message);
                            }
                        }
                    }
                }
            }
        } // note-on loop

        // Reconcile finger slots for encoded feedback while keeping the model's assignment.
        // Held keys stay pinned to their holding finger (see [`reconcile_finger_slots`]).
        // MIDI emission above ignores finger slots, and reconstruction discards this output.
        {
            let fingers = io.note_on_fingers;
            let prev = self
                .prev_slots
                .entry((ibatch, ichannel))
                .or_insert_with(|| vec![0usize; fingers]);
            // `stack_bit` is true when more ticks follow, so `!stack_bit` marks a settled tick.
            let slots = reconcile_finger_slots(
                decoded_slots,
                prev,
                &note_clean.note_on,
                !stack_bit,
                fingers,
            );
            *prev = slots.clone();
            note_clean.note_on_finger_slots = Some(slots);
        }

        // Generation feedback: carry each finger's last-struck key and the stack bit.
        // `SingleTickNotes::write_io` writes the held key on resting fingers.
        if mode.is_generation() {
            let fingers = io.note_on_fingers;
            let slots = note_clean
                .note_on_finger_slots
                .clone()
                .unwrap_or_else(|| vec![0usize; fingers]);
            let held = self
                .held_keys
                .entry((ibatch, ichannel))
                .or_insert_with(|| vec![0usize; fingers]);
            for f in 0..fingers {
                if slots[f] != 0 {
                    held[f] = slots[f]; // struck/held real key
                }
            }
            note_clean.note_on_finger_held = Some(held.clone());
            note_clean.stack_bit = stack_bit;
        }
    }

    /// Clean a decoded tensor, emit its MIDI events, and encode it back to io.
    ///
    /// Per tick, decodes output heads with `decode_tick_output_heads`, runs the timing protocol
    /// for `mode` ([`CleanMode`]), emits each channel via `Self::emit_channel_tick`, and
    /// encodes the cleaned ticks.
    ///
    /// # Shapes
    ///   - Input `decoded`: [[`GenerationConfig::batch_size`] * 16, `seq`, [`IoConfig::io_dim`]],
    ///     holding logits or real io under [`DecodeSource::RealIo`].
    ///   - Output: cleaned io ticks in the same shape, plus one [`TickSchedule`] per batch row.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn clean_decoded_ticks(
        &mut self,
        decoded: Tensor<3>,
        cond: Option<&CondTables>,
        // One DecodeSource per batch row, processed in index order.
        // Greedy rows draw nothing, so sampled rows keep their own RNG stream.
        sources: &[DecodeSource],
        mode: CleanMode,
        batch_size: usize,
        io: &IoConfig,
        quantization: usize,
        rng: &mut ChaCha8Rng,
    ) -> (Tensor<3>, Vec<TickSchedule>) {
        assert_eq!(
            batch_size,
            sources.len(),
            "Each batch row must name its decode source."
        );
        // Resolved schedule per batch row. Reconstruction has no scheduler and leaves defaults.
        let mut schedules = vec![
            TickSchedule {
                actor: None,
                change: None,
                more: false,
            };
            batch_size
        ];
        // Sequence length is `1` during generation rollouts or the span length in chunked calls.
        let [_, seq, _io] = decoded.dims();
        assert_eq!([batch_size * 16, seq, io.io_dim()], decoded.dims());
        // Chained corrections come from one `step` and match `batch * 16 + lane` rows.
        assert!(
            cond.is_none() || seq == 1,
            "Chained correction tables support only seq = 1, got {seq}."
        );
        let device = decoded.device();

        // Cleaned ticks `[batch][channel][tick]` that match emitted MIDI events,
        // encoded at the end.
        let mut decoded_clean: Vec<Vec<Vec<SingleTickNotes>>> =
            vec![vec![vec![SingleTickNotes::new(io); seq]; 16]; batch_size];

        // Loop over ticks in the sequence.
        let decoded_ticks = decoded.chunk(seq, 1);
        for (itick, decoded_tick) in decoded_ticks.into_iter().enumerate() {
            // Shape: [batch_size * 16, 1, io_dim].
            assert_eq!([batch_size * 16, 1, io.io_dim()], decoded_tick.dims());

            // Flags batch rows on a transparent reconstruction block, which adds no duration.
            let mut transparent = vec![false; batch_size];

            // Loop over batch rows.
            let batch_decoded_tick = decoded_tick.chunk(batch_size, 0);
            for (ibatch, single_batch_decoded_tick) in batch_decoded_tick.into_iter().enumerate() {
                assert_eq!([16, 1, io.io_dim()], single_batch_decoded_tick.dims());
                // Decode all output heads of this tick in one device sync.
                let TickOutputHeads {
                    notes_on: channels_notes_on,
                    restrike: channels_restrike,
                    instr: channels_instr,
                    stack_bit,
                    actor,
                    change,
                    slots: channels_slots,
                    raw,
                } = decode_tick_output_heads(
                    single_batch_decoded_tick,
                    // Slice this batch row's 16 lanes from the tick-wide tables.
                    cond.map(|c| c.narrow_batch(ibatch)).as_ref(),
                    io,
                    sources[ibatch],
                    rng,
                );

                // A channel is null when it holds no sounding key and no instrument.
                let is_null: Vec<bool> = (0..16)
                    .map(|c| {
                        let on = &channels_notes_on[c * io.note_on_bins..(c + 1) * io.note_on_bins];
                        on.iter().skip(1).all(|b| !*b) && channels_instr[c] == 0
                    })
                    .collect();

                // Generation timing: advance one quantization at each musical step's first tick.
                // Skip the first tick overall, and skip ticks whose predecessor set `prev_more`.
                // Thus all ticks of a stack land at the same musical instant.
                if mode.is_generation() {
                    if self.seen_first[ibatch] && !self.prev_more[ibatch] {
                        self.inc_delta(ibatch, quantization as f64);
                    }
                    self.seen_first[ibatch] = true;
                    // Store the decoded global stack bit to decide whether the next tick advances.
                    self.prev_more[ibatch] = stack_bit;
                    schedules[ibatch] = TickSchedule {
                        actor,
                        change,
                        more: stack_bit,
                    };
                }

                // Reconstruction instrument tick after an empty tick: keep held notes, update
                // instruments, emit ProgramChange events, and skip timing.
                if core::mem::take(&mut self.prev_all_null[ibatch]) {
                    transparent[ibatch] = true;
                    for ichannel in 0..16 {
                        let note_clean = &mut decoded_clean[ibatch][ichannel][itick];
                        let instr_key = (ibatch, u4::new(ichannel as u8));
                        let held = self.active_instruments.get(&instr_key).copied().flatten();
                        // Hold the existing instrument on null or invalid decodes.
                        let instr =
                            resolve_decoded_instrument(channels_instr[ichannel], ichannel).or(held);
                        note_clean.set_instrument(instr);
                        let previous = self.active_instruments.insert(instr_key, instr).flatten();
                        if previous != instr
                            && let Some(instr) = instr
                        {
                            let message = MidiMessage::ProgramChange {
                                program: instr.non_drum_program().or(instr.drum_program()).unwrap(),
                            };
                            self.push_midi(ibatch, u4::new(ichannel as u8), message);
                        }
                    }
                    continue;
                }

                // Reconstruction null-tick detection among channels with an instrument.
                // Trigger when all 16 channels are null or over half of instrumented channels drop.
                // Skipped in `CleanMode::Generation`, so `prev_all_null` stays `false` there.
                let block_null = !mode.is_generation() && {
                    let mut instrumented = 0usize;
                    let mut dropped = 0usize;
                    for (c, &null) in is_null.iter().enumerate() {
                        let key = (ibatch, u4::new(c as u8));
                        if self
                            .active_instruments
                            .get(&key)
                            .copied()
                            .flatten()
                            .is_some()
                        {
                            instrumented += 1;
                            if null {
                                dropped += 1;
                            }
                        }
                    }
                    is_null.iter().all(|&n| n) || (instrumented > 0 && dropped * 2 > instrumented)
                };
                if block_null {
                    self.prev_all_null[ibatch] = true;
                    transparent[ibatch] = true;
                    continue;
                }

                // Channel pass.
                // Under `CleanMode::Generation`, apply the legality projection: only `actor` moves,
                // and only in `change`. Other lanes copy their stored io.
                // Under `CleanMode::Reconstruction`, process all 16 lanes.
                let acting_lanes: Vec<usize> = if mode.is_generation() {
                    actor.into_iter().collect()
                } else {
                    (0..16).collect()
                };
                for ichannel in acting_lanes {
                    let bins = io.note_on_bins;
                    let fingers = io.note_on_fingers;
                    let notes_on = &channels_notes_on[ichannel * bins..(ichannel + 1) * bins];
                    let restrike = &channels_restrike[ichannel * bins..(ichannel + 1) * bins];
                    let decoded_slots =
                        &channels_slots[ichannel * fingers..(ichannel + 1) * fingers];
                    let instr = channels_instr[ichannel];
                    let note_clean = &mut decoded_clean[ibatch][ichannel][itick];
                    if !mode.is_generation() {
                        self.emit_channel_tick(
                            ibatch,
                            ichannel,
                            notes_on,
                            restrike,
                            decoded_slots,
                            instr,
                            // Reconstruction has no scheduler, so the instrument lock holds.
                            false,
                            stack_bit,
                            note_clean,
                            mode,
                            io,
                        );
                        continue;
                    }
                    // Project onto the previous cleaned slots plus the one named change.
                    let prev_slots = self
                        .prev_slots
                        .get(&(ibatch, ichannel))
                        .cloned()
                        .unwrap_or_else(|| vec![0usize; fingers]);
                    let mut slots = prev_slots.clone();
                    // Restrike is a pulse that clears on the next tick.
                    let mut restrike_f = vec![false; fingers];
                    let mut instr_now = 0usize;
                    let source = sources[ibatch];
                    let greedy = source.is_greedy();
                    let instr_key = (ibatch, u4::new(ichannel as u8));
                    // A lane with no map entry has not taken its opening turn yet.
                    // On that turn, setting `none` is a legal arrangement choice.
                    let first_turn = !self.active_instruments.contains_key(&instr_key);
                    let held = self.active_instruments.get(&instr_key).copied().flatten();
                    let held_class = held.map_or(0, |i: InstrumentIndex| i.0 + 1);
                    // True when the scheduler names Instrument and a legal move exists.
                    let mut instrument_named = false;

                    // Decode the named slot under the legality projection (ADR-0009).
                    // Scheduler and content heads are separate draws, and the rim copy pins
                    // marginals to hold (15 of 16 lanes hold). Removing the no-op outcome keeps the
                    // named slot moving.
                    //
                    // Real io is exempt: hard 0/1 coordinates already name a legal move.
                    // Verified by `the_projection_reproduces_the_expansion_tick_for_tick`.
                    match change {
                        Some(crate::song::note_sequence::ChangeSlot::Instrument) => {
                            instrument_named = true;
                            instr_now = instr;
                            // Decode the named instrument even on an opening turn because the
                            // marginal answers `none` when many lanes never sound.
                            //
                            // Exclude the current value only when the lane holds an instrument.
                            // In the corpus, instrument changes occur 87 times across 4902
                            // sounding channels. Both `none` to instrument and instrument to `none`
                            // occur 0 times. On an opening turn, `none` stays legal.
                            if !source.is_real_io() {
                                let settle = |class: usize| {
                                    match resolve_decoded_instrument(class, ichannel) {
                                        Some(i) => i.0 + 1,
                                        None => held_class,
                                    }
                                };
                                match raw.named_instrument(
                                    ichannel,
                                    held.is_some().then_some(held_class),
                                    settle,
                                    io,
                                    greedy,
                                    rng,
                                ) {
                                    Some(class) => instr_now = class,
                                    // Hold when no legal instrument change exists.
                                    None => instrument_named = false,
                                }
                            }
                        }
                        Some(crate::song::note_sequence::ChangeSlot::Finger(f)) if f < fingers => {
                            let (key, strike) = if source.is_real_io() {
                                let k = decoded_slots[f];
                                // Restrike is key-aligned. Read it at the key this finger took.
                                (k, k != 0 && restrike.get(k).copied().unwrap_or(false))
                            } else {
                                raw.named_finger(ichannel, f, prev_slots[f], io, greedy, rng)
                                    // Hold when no legal key exists so the no-op check handles it.
                                    .unwrap_or((prev_slots[f], false))
                            };
                            slots[f] = key;
                            restrike_f[f] = key != 0 && strike;
                        }
                        // Ignore an out-of-range finger index from a sampled stray.
                        _ => {}
                    }
                    // Check whether the named slot moved.
                    // A tick that moves nothing becomes a hold with `actor = None` and
                    // `change = None`.
                    //
                    // Keep the decoded stack bit unchanged rather than settling the musical step.
                    // Settling on a content miss lets content errors accelerate the clock.
                    // Keeping the stack bit limits the error to that tick.
                    // The stack-runaway guard (`LANES * (1 + fingers)` ticks) bounds no-ops.
                    let instrument_moves = match change {
                        Some(crate::song::note_sequence::ChangeSlot::Instrument) => {
                            // Compute the instrument outcome using `emit_channel_tick`'s lock rule.
                            let resolved = if instrument_named {
                                resolve_decoded_instrument(instr_now, ichannel).or(held)
                            } else if held.is_some() {
                                held
                            } else {
                                resolve_decoded_instrument(instr_now, ichannel)
                            };
                            first_turn || resolved != held
                        }
                        _ => false,
                    };
                    let moves = instrument_moves
                        || slots != prev_slots
                        || restrike_f.iter().any(|&r| r);
                    if !moves {
                        // Report a hold and leave per-lane state unchanged so the caller copies
                        // frozen io.
                        schedules[ibatch].actor = None;
                        schedules[ibatch].change = None;
                        continue;
                    }
                    let mut proj_on = vec![false; bins];
                    let mut proj_re = vec![false; bins];
                    proj_on[0] = true; // Unused rest slot.
                    for (f, &key) in slots.iter().enumerate() {
                        if key != 0 && key < bins {
                            proj_on[key] = true;
                            if restrike_f[f] {
                                proj_re[key] = true;
                            }
                        }
                    }
                    self.emit_channel_tick(
                        ibatch,
                        ichannel,
                        &proj_on,
                        &proj_re,
                        &slots,
                        instr_now,
                        instrument_named,
                        stack_bit,
                        note_clean,
                        mode,
                        io,
                    );
                    note_clean.change = change;
                } // channel loop
            } // batch loop

            // Reconstruction timing: advance after emitting (`ChannelsNotes::to_smf`).
            // Generation timing already advances before emitting.
            if !mode.is_generation() {
                for (ibatch, &is_transparent) in transparent.iter().enumerate() {
                    // Transparent reconstruction blocks add no duration.
                    if !is_transparent {
                        let () = self.inc_delta(ibatch, quantization as f64);
                    }
                }
            }
        } // tick loop

        // Encode `decoded_clean` into one `[batch * 16, seq, io_dim]` host buffer and upload once.
        let io_dim = io.io_dim();
        let mut host = vec![0.0f32; batch_size * 16 * seq * io_dim];
        for (ibatch, channels) in decoded_clean.iter().enumerate() {
            for (ichannel, ticks) in channels.iter().enumerate() {
                for (itick, tick) in ticks.iter().enumerate() {
                    let at = ((ibatch * 16 + ichannel) * seq + itick) * io_dim;
                    tick.write_io(
                        &mut host[at..at + io_dim],
                        io,
                        ichannel == crate::song::instruments::DRUM_LANE,
                    );
                }
            }
        }
        let clean = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(host, [batch_size * 16, seq, io_dim]),
            &device,
        )
        .cast(crate::PRECISION_D_TYPE);
        (clean, schedules)
    }
}

/// Build the teacher-forcing seed for a rollout from tick 0 (`[16, 1, io_dim]` per tick).
///
/// `n_ticks` counts music ticks. [`IoConfig::opening_lead_in`] prepends lead-in
/// establishment ticks in addition to `n_ticks`.
/// Start latents sit below `in_proj` and occupy no grid position.
/// Returns `lead_in + n_ticks` ticks, clipped to the song length.
pub fn build_aligned_seed_patches(
    seed_song: &ChannelsNotes,
    io: &IoConfig,
    n_ticks: usize,
    device: &Device,
) -> Vec<Tensor<3>> {
    if n_ticks == 0 {
        return Vec::new();
    }
    let (aligned, lead_in) = AlignedSong::new_after_lead_in(seed_song, io, n_ticks);
    let len = (n_ticks + lead_in).min(aligned.t_global());
    let io_dim = io.io_dim();
    let host = aligned.window_io(0, len, io);
    let width = LANES * io_dim;
    (0..len)
        .map(|t| {
            Tensor::<3>::from_data(
                burn::tensor::TensorData::new(
                    host[t * width..(t + 1) * width].to_vec(),
                    [LANES, 1, io_dim],
                ),
                device,
            )
            .cast(crate::PRECISION_D_TYPE)
        })
        .collect()
}

/// Roll out `model` into `config.items` songs and write `.mid` files into `out_dir`.
///
/// Used by standalone generation ([`generate`]) and periodic training renders.
/// Each tick feeds the previous cleaned io, decodes logits into hard 0/1 io, and emits MIDI.
/// Tick 0 comes from the primed start latents ([`IoAr::prime`]).
///
/// Frozen lanes copy their stored settled tick and emit nothing.
/// The model keeps one joint layer-stack state across all 16 lanes.
///
/// `model` must live on `device`, and `config.batch_size` must be 1.
pub fn generate_songs(
    model: &IoAr,
    config: &GenerationConfig,
    device: &Device,
    // Teacher-forced prefix as input ticks (`[16, 1, io_dim]`), or empty to prime.
    seed_patches: &[Tensor<3>],
    // One render per decode source, run together in one batched rollout.
    decodes: &[DecodeSource],
    out_dir: &std::path::Path,
    rng: &mut ChaCha8Rng,
) {
    let total = seed_patches.len() + config.max_ticks;
    let stems: Vec<(DecodeSource, String)> = decodes
        .iter()
        .map(|&d| (d, decode_stem("generation", d)))
        .collect();
    let outputs: Vec<(DecodeSource, &str)> =
        stems.iter().map(|(d, s)| (*d, s.as_str())).collect();
    rollout(
        Some(model),
        config,
        device,
        Rollout {
            real_ticks: seed_patches,
            // Emit the seed directly, then free-run on cleaned outputs.
            feed_real: seed_patches.len(),
            emit_real: seed_patches.len(),
            total,
            outputs: &outputs,
        },
        out_dir,
        rng,
        None,
    );
}

/// Feed and emission ranges for [`rollout`], shared across all three render kinds.
///
/// | render | `feed_real` | `emit_real` |
/// |---|---|---|
/// | free-run sample (`generate_songs`) | seed length | seed length |
/// | teacher-forced render ([`render::render_teacher_forced`]) | every tick | `0` |
/// | ground-truth render ([`render::emit_quantized_song`]) | every tick | every tick |
///
/// Tick 0 comes from primed start latents, so `emit_real = 0` renders tick 0 as predicted.
/// Models with no start latents read `real_ticks` or the pre-song io instead.
pub(crate) struct Rollout<'a> {
    /// Real aligned grid ticks, `[16, 1, io_dim]` per tick.
    pub(crate) real_ticks: &'a [Tensor<3>],
    /// Ticks `0..feed_real` feed `real_ticks`, and later ticks feed cleaned model outputs.
    pub(crate) feed_real: usize,
    /// Ticks `0..emit_real` emit `real_ticks` under [`DecodeSource::RealIo`].
    ///
    /// Later ticks decode and emit model predictions.
    pub(crate) emit_real: usize,
    /// Total number of ticks in the rollout.
    pub(crate) total: usize,
    /// Parallel decodes as `(source, stem)` pairs, one `.mid` file per entry.
    ///
    /// All entries share the model batch so one `step` advances every decode together.
    /// Each decode keeps its own freeze, musical-step clock, and [`SmfState`].
    /// Real ticks always use [`DecodeSource::RealIo`] regardless of `source`.
    ///
    /// Sampled renders follow the model distribution, whereas greedy renders follow argmax.
    /// Frontier metrics score argmax (`note gate >= 0`), whereas greedy decodes check
    /// `note gate > 0`. Comparing both shows calibration.
    pub(crate) outputs: &'a [(DecodeSource, &'a str)],
}

impl Rollout<'_> {
    /// Return `true` when timing, freeze, and MIDI deltas come from the real grid.
    ///
    /// Holds when `feed_real >= total` (teacher-forced and ground-truth renders).
    /// Taking the clock from decoded stack bits would drift on a single bit error.
    /// Real timing also makes inputs decode-independent, enabling one [`chunked_span`] call.
    fn timing_from_real_grid(&self) -> bool {
        self.feed_real >= self.total
    }
}

/// Precomputed per-tick timing from the real grid for [`Rollout::timing_from_real_grid`].
struct GridTiming {
    /// Musical-step index for each predicted tick.
    musical_step_pos: Vec<usize>,
    /// Tick offset within the musical step, used by the stack-runaway guard.
    pos_in_musical_step: Vec<usize>,
    /// Per-lane freeze flags, `[total * LANES]`.
    frozen: Vec<bool>,
    /// Per-tick global stack bit (`true` when the musical step continues).
    more: Vec<bool>,
}

/// Compute [`GridTiming`] from `real_ticks` stack bits in one device sync.
///
/// Ignores model stack predictions so teacher-forced outputs stay aligned to the grid.
fn real_grid_timing(
    real_ticks: &[Tensor<3>],
    total: usize,
    stack_idx: usize,
    acting_idx: usize,
) -> GridTiming {
    assert!(
        real_ticks.len() >= total,
        "Grid timing requires one real tick for each rollout tick."
    );
    // Read both scheduler columns across the span in one sync: [LANES, total].
    let span = Tensor::cat(real_ticks[..total].to_vec(), 1);
    let read = |idx: usize| -> Vec<f32> {
        span.clone()
            .narrow(2, idx, 1)
            .reshape([LANES * total])
            .into_data()
            .iter::<f32>()
            .collect()
    };
    let stack_host = read(stack_idx);
    let acting_host = read(acting_idx);

    let mut out = GridTiming {
        musical_step_pos: Vec::with_capacity(total),
        pos_in_musical_step: Vec::with_capacity(total),
        frozen: Vec::with_capacity(total * LANES),
        more: Vec::with_capacity(total),
    };
    let (mut prev_more, mut seen_first) = (false, false);
    let (mut musical_step_pos, mut pos_in_musical_step) = (0usize, 0usize);
    for t in 0..total {
        let new_musical_step = !prev_more;
        if new_musical_step {
            pos_in_musical_step = 0;
        } else {
            pos_in_musical_step += 1;
        }
        if seen_first && new_musical_step {
            musical_step_pos += 1;
        }
        seen_first = true;
        // The real grid holds one shared stack bit and one acting lane per tick.
        // Freeze every lane except the acting lane (or all 16 on a hold).
        prev_more = stack_host[t] > 0.5; // Lane 0 stack bit. All 16 lanes agree on the grid.
        out.more.push(prev_more);
        out.musical_step_pos.push(musical_step_pos);
        out.pos_in_musical_step.push(pos_in_musical_step);
        let actor = (0..LANES).find(|&l| acting_host[l * total + t] > 0.5);
        out.frozen
            .extend((0..LANES).map(|l| Some(l) != actor));
    }
    out
}

/// Blend `-30.0` into the stack logit of rows flagged by the runaway guard.
///
/// `force` has one flag per row (`decodes * LANES`), leaving unflagged rows unchanged.
/// Rebuilds io as `[prefix, forced_stack, tail]` to preserve `acting` and `change`.
fn force_settled(io: Tensor<3>, force: &[f32], stack_idx: usize, device: &Device) -> Tensor<3> {
    if !force.iter().any(|&f| f > 0.5) {
        return io;
    }
    let [rows, seq, io_dim] = io.dims();
    assert_eq!(rows, force.len());
    assert!(stack_idx < io_dim);
    let f = Tensor::<1>::from_floats(force, device)
        .reshape([rows, 1, 1])
        .cast(io.dtype());
    let stack = io.clone().narrow(2, stack_idx, 1);
    let forced = stack * (f.clone().neg() + 1.) + f * -30.0;
    let out = Tensor::cat(
        vec![
            io.clone().narrow(2, 0, stack_idx),
            forced,
            io.narrow(2, stack_idx + 1, io_dim - stack_idx - 1),
        ],
        2,
    );
    assert_eq!(
        [rows, seq, io_dim],
        out.dims(),
        "The runaway guard must keep the io shape."
    );
    out
}

/// Overlay scheduler columns and clear expired restrike pulses on carried io.
///
/// Frozen lanes keep stored content, while `stack`, `acting`, and `change` update globally.
/// Restrike is a musical-step pulse that clears on frozen lanes at `new_musical_step`.
///
/// Applied uniformly to all 16 lanes because the acting lane already agrees.
/// Generation twin of [`LaneTickOverlay`](crate::song::note_sequence::LaneTickOverlay).
///
/// `new_musical_step` has one flag per decode marking the first tick of a musical step.
pub(crate) fn pin_schedule_columns(
    io: Tensor<3>,
    schedules: &[TickSchedule],
    frozen: &[bool],
    new_musical_step: &[bool],
    decodes: usize,
    cfg: &IoConfig,
    device: &Device,
) -> Tensor<3> {
    let rows = decodes * LANES;
    let (fingers, change_bins) = (cfg.note_on_fingers, cfg.change_bins());
    let restrike_at = cfg.note_on_width();
    let instrument_w = cfg.instrument_group_bins + cfg.instrument_member_bins;
    let dtype = io.dtype();

    assert_eq!(decodes, schedules.len());
    assert_eq!(decodes, new_musical_step.len());
    let mut keep_restrike = vec![0.0f32; rows];
    let mut stack_col = vec![0.0f32; rows];
    let mut acting_col = vec![0.0f32; rows];
    let mut change_seg = vec![0.0f32; rows * change_bins];
    for (b, sched) in schedules.iter().enumerate() {
        for l in 0..LANES {
            let row = b * LANES + l;
            stack_col[row] = if sched.more { 1.0 } else { 0.0 };
            if frozen[row] {
                // A restrike pulse lasts only until the next musical step starts.
                keep_restrike[row] = if new_musical_step[b] { 0.0 } else { 1.0 };
                continue;
            }
            keep_restrike[row] = 1.0;
            acting_col[row] = 1.0;
            if let Some(change) = sched.change {
                change_seg[row * change_bins + change.index()] = 1.0;
            }
        }
    }
    let col = |v: Vec<f32>, w: usize| -> Tensor<3> {
        Tensor::<1>::from_floats(v.as_slice(), device)
            .reshape([rows, 1, w])
            .cast(dtype)
    };
    let restrike = io.clone().narrow(2, restrike_at, fingers) * col(keep_restrike, 1);
    Tensor::cat(
        vec![
            io.clone().narrow(2, 0, restrike_at),
            restrike,
            io.narrow(2, restrike_at + fingers, instrument_w),
            col(stack_col, 1),
            col(acting_col, 1),
            col(change_seg, change_bins),
        ],
        2,
    )
    .cast(dtype)
}

/// Run one chunked forward over a span when inputs are decode-independent.
///
/// Feeds ticks `0..total - 1`, where tick `i` predicts `i + 1` at `musical_step_pos[i + 1]`.
/// Returns logits `[1, total, LANES * io_dim]` and [`ChainInputs`].
///
/// Output tick `t` matches grid tick `t` only when start latents prime tick 0
/// ([`IoAr::primed_predictions`] equals 1). Without primed predictions, [`rollout`] steps
/// one tick at a time instead.
fn chunked_span(
    model: &IoAr,
    config: &GenerationConfig,
    real_ticks: &[Tensor<3>],
    musical_step_pos: &[usize],
    cursors: &mut ClassCursors,
    device: &Device,
) -> (Tensor<3>, ChainInputs) {
    let total = musical_step_pos.len();
    assert!(total >= 2, "A chunked span requires at least one input tick.");
    assert!(real_ticks.len() >= total);
    let width = LANES * config.io.io_dim();
    let inputs: Vec<Tensor<3>> = (0..total - 1)
        .map(|t| real_ticks[t].clone().reshape([1, 1, width]))
        .collect();
    let clock = config.model.clock.enabled.then(|| {
        crate::song::clock::clock_signals(
            &config.model.clock.periods,
            &musical_step_pos[1..total],
            device,
        )
    });
    let caches = model.layers.zero_caches(1, device);
    assert_eq!(
        1,
        model.primed_predictions(cursors),
        "A chunked span requires one primed prediction for tick 0."
    );
    let (logits, _caches, chain, _rim_gate_means) =
        model.forward_with_caches(Tensor::cat(inputs, 1), clock, caches, cursors);
    assert_eq!(
        total,
        logits.dims()[1],
        "The chunked forward must return one prediction for each tick of the span."
    );
    (logits, chain)
}

/// Output file stem for a [`DecodeSource`].
///
/// `Sampled` and `RealIo` keep `base`, while `Greedy` adds `-argmax`.
pub(crate) fn decode_stem(base: &str, decode: DecodeSource) -> String {
    match decode {
        DecodeSource::Sampled => base.to_string(),
        DecodeSource::Greedy => format!("{base}-argmax"),
        DecodeSource::RealIo => base.to_string(),
    }
}

/// Per-tick capture of decode 0 for `--lane-diag` (see [`lane_diag`]).
///
/// Diagnostic only. Runs inside `rollout` so diagnostics match generation semantics.
/// Off by default because it adds one device sync per tick.
#[derive(Default)]
pub struct RolloutCapture {
    /// Raw model logits `[ticks * LANES * io_dim]`, or real io when `predicted` is `0.0`.
    pub logits: Vec<f32>,
    /// Cleaned io fed forward `[ticks * LANES * io_dim]`, after freezing non-acting lanes.
    pub decoded: Vec<f32>,
    /// Per-tick flag `[ticks]`: `1.0` for model predictions and `0.0` for real grid ticks.
    pub predicted: Vec<f32>,
}

/// Run a rollout over `mode.total` ticks and write one `.mid` file per output entry.
pub(crate) fn rollout(
    // `None` renders the real grid with no model (requires `emit_real >= total`).
    model: Option<&IoAr>,
    config: &GenerationConfig,
    device: &Device,
    mode: Rollout<'_>,
    out_dir: &std::path::Path,
    rng: &mut ChaCha8Rng,
    // `Some` records decode 0 tick by tick (see [`RolloutCapture`]).
    mut capture: Option<&mut RolloutCapture>,
) {
    std::fs::create_dir_all(out_dir).ok();

    // Capture records one trajectory, so disallow multiple songs.
    assert!(
        capture.is_none() || config.items == 1,
        "A captured rollout must generate one song (items = {}).",
        config.items,
    );
    log::info!("Generation starts for {} songs", config.items);
    let mut i = 0;
    loop {
        if i >= config.items {
            break;
        }
        log::info!("Generate songs {i}-{}", i + config.batch_size);
        assert_eq!(config.batch_size, 1, "Rollout supports only batch_size = 1.");
        assert!(
            model.is_some() || mode.emit_real >= mode.total,
            "A rollout with no model can render only real ticks."
        );
        // Parallel decodes form the model batch while `batch_size == 1`.
        // Rows are decode-major (`ibatch * 16 + lane`), matching `clean_decoded_ticks`.
        let decodes = mode.outputs.len();
        assert!(decodes >= 1, "A rollout must write at least one render.");
        let sources: Vec<DecodeSource> = mode.outputs.iter().map(|(s, _)| *s).collect();
        assert!(
            sources.iter().all(|s| !s.is_real_io()),
            "Each output must use Sampled or Greedy. The rollout selects RealIo for real ticks."
        );
        let real_sources = vec![DecodeSource::RealIo; decodes];

        // Zero caches once per song. Empty when `model` is `None`.
        let mut caches: Vec<Mamba3Cache> = model
            .map(|model| model.layers.zero_caches(decodes, device))
            .unwrap_or_default();

        // Stream cursors emit start latents during `prime` at sequence start.
        let mut cursors = ClassCursors::stream();

        // Prepare one MIDI file per decode.
        let mut smfs = SmfState::new(decodes, &config.note_sequence_config);
        // Emit start marker (C3). Switch (C5) and end (C4) markers follow in the loop.
        for b in 0..decodes {
            smfs.emit_marker_note(
                b,
                config.note_sequence_config.quantization,
                MARKER_KEY_START,
                2,
            );
        }

        let io_dim = config.io.io_dim();
        // Scheduler tail of the io: [stack, acting, change].
        let change_idx = io_dim - config.io.change_bins();
        let acting_idx = change_idx - config.io.acting_width();
        let stack_idx = acting_idx - config.io.stack_width();
        let clock_cfg = config.model.clock.clone();
        // Pre-song io: silent, unset instrument, and stack bit set when `opening_lead_in` holds.
        // Also used as the tick-0 fallback when a model has no start latents.
        let pre_song_io: Tensor<3> = {
            let mut null = SingleTickNotes::new(&config.io);
            null.stack_bit = config.io.opening_lead_in;
            null.to_tensor(device, &config.io, false)
                .reshape([1, 1, io_dim])
                .expand([decodes * LANES, 1, io_dim])
        };
        // Tile one `[LANES, 1, io_dim]` tick across decodes in decode-major row order.
        let fan_out = |t: &Tensor<3>| -> Tensor<3> {
            match decodes {
                1 => t.clone(),
                _ => Tensor::cat(vec![t.clone(); decodes], 0),
            }
        };

        // Carried cleaned io per lane, seeded with `pre_song_io` so untouched lanes stay valid.
        // Frozen lanes keep their stored slice across ticks.
        let mut last_clean_info: Tensor<3> = pre_song_io.clone();
        let mut musical_step_pos = vec![0usize; decodes]; // Musical-step clock per decode.
        // Stack-runaway guard: bound each musical step at `LANES * (1 + fingers)` ticks.
        // Without it, repeated stack bit 1 predictions stall the clock.
        // The widest musical step in the corpus is 35 ticks, well below this cap.
        let max_stack_ticks = LANES * (1 + config.io.note_on_fingers);
        let lead_in_stack_ticks = config.io.opening_lead_in.then_some(LANES);
        let mut pos_in_musical_step = vec![0usize; decodes];

        // Timing and optional chunked span.
        let grid_timing = mode
            .timing_from_real_grid()
            .then(|| real_grid_timing(mode.real_ticks, mode.total, stack_idx, acting_idx));
        // When grid timing applies and `total >= 2` with primed predictions, run one chunked
        // forward instead of `total` recurrent steps.
        let chunkable = model.is_some_and(|m| m.primed_predictions(&cursors) == 1);
        let chunked: Option<(Tensor<3>, ChainInputs)> = match (&grid_timing, model) {
            (Some(timing), Some(model)) if mode.total >= 2 && chunkable => Some(chunked_span(
                model,
                config,
                mode.real_ticks,
                &timing.musical_step_pos,
                &mut cursors,
                device,
            )),
            _ => None,
        };

        // Tick 0 comes from primed start latents, and later ticks consume tick `t - 1`.
        let total = mode.total;
        for t in 0..total {
            // Emit teacher-to-free-run switch marker (C5) without changing decode or clock state.
            if t == mode.emit_real && t > 0 {
                for b in 0..decodes {
                    smfs.emit_marker_note(
                        b,
                        config.note_sequence_config.quantization,
                        MARKER_KEY_SWITCH,
                        2,
                    );
                }
            }
            // Update musical-step clock for tick t. The projection resolves the acting lane later.
            match &grid_timing {
                // Real grid timing keeps every decode aligned to the reference MIDI.
                Some(timing) => {
                    for b in 0..decodes {
                        musical_step_pos[b] = timing.musical_step_pos[t];
                        pos_in_musical_step[b] = timing.pos_in_musical_step[t];
                    }
                }
                // Free run advances each decode's clock from its own decoded stack bit.
                None => {
                    for b in 0..decodes {
                        let new_musical_step = !smfs.prev_more[b];
                        if new_musical_step {
                            pos_in_musical_step[b] = 0;
                        } else {
                            pos_in_musical_step[b] += 1;
                        }
                        if smfs.seen_first[b] && new_musical_step {
                            musical_step_pos[b] += 1;
                        }
                    }
                }
            }

            // Compute logits and correction tables for tick t.
            // Tick 0 uses `prime`. Chunked spans slice tick `t` and tile across decodes.
            let pre: Option<(Tensor<3>, Option<CondTables>)> =
                chunked.as_ref().map(|(logits, chain)| {
                    if t < mode.emit_real {
                        return (fan_out(&mode.real_ticks[t]), None);
                    }
                    let model = model.expect("A chunked rollout requires a model.");
                    let logits_t = logits.clone().narrow(1, t, 1).reshape([LANES, 1, io_dim]);
                    // Chain lane ticks follow `(b * seq + t) * LANES + lane`, with b = 1.
                    let chain_t = ChainInputs {
                        octave: chain.octave.clone().map(|c| c.narrow(0, t * LANES, LANES)),
                        member: chain.member.clone().map(|c| c.narrow(0, t * LANES, LANES)),
                        temporal_rim_gate: chain
                            .temporal_rim_gate
                            .clone()
                            .map(|g| g.narrow(0, t * LANES, LANES)),
                        named: chain.named.clone().map(|n| n.narrow(0, t * LANES, LANES)),
                    };
                    let (octave, member, named) = model.cond_tables(&chain_t, LANES);
                    let fan4 = |x: Tensor<4>| match decodes {
                        1 => x,
                        _ => Tensor::cat(vec![x; decodes], 0),
                    };
                    let fan3 = |x: Tensor<3>| match decodes {
                        1 => x,
                        _ => Tensor::cat(vec![x; decodes], 0),
                    };
                    let fan2 = |x: Tensor<2>| match decodes {
                        1 => x,
                        _ => Tensor::cat(vec![x; decodes], 0),
                    };
                    (
                        fan_out(&logits_t),
                        Some(CondTables {
                            octave: fan4(octave),
                            member: fan3(member),
                            named: named.map(&fan2),
                        }),
                    )
                });

            let primed: Option<(Tensor<2>, ChainInputs)> = if t == 0 && pre.is_none() {
                match model {
                    Some(model) => {
                        let (out, caches_) = model.prime(decodes, caches, &mut cursors);
                        caches = caches_;
                        out
                    }
                    None => None,
                }
            } else {
                None
            };
            let (io, cond): (Tensor<3>, Option<CondTables>) = if let Some(pre) = pre {
                pre
            } else if t == 0 {
                match primed.filter(|_| t >= mode.emit_real) {
                    // Discard primed logits when emitting tick 0 as truth, keeping state updates.
                    Some((logits, chain)) => {
                        let model = model.expect("A primed rollout requires a model.");
                        let (octave, member, named) =
                            model.cond_tables(&chain, decodes * LANES);
                        (
                            logits.reshape([decodes * LANES, 1, io_dim]),
                            Some(CondTables {
                                octave,
                                member,
                                named,
                            }),
                        )
                    }
                    None => (
                        mode.real_ticks
                            .first()
                            .map(&fan_out)
                            .unwrap_or_else(|| pre_song_io.clone()),
                        None,
                    ),
                }
            } else {
                // Pair tick t's prediction with tick t's musical-step clock (`[decodes, dim]`).
                let clock: Option<Tensor<2>> = clock_cfg.enabled.then(|| {
                    crate::song::clock::clock_signals(&clock_cfg.periods, &musical_step_pos, device)
                        .reshape([decodes, clock_cfg.dim()])
                });
                // Input is real tick `t - 1` while `t - 1 < feed_real`, else the cleaned io.
                let prev = if t - 1 < mode.feed_real {
                    fan_out(&mode.real_ticks[t - 1])
                } else {
                    last_clean_info.clone()
                };
                match model {
                    Some(model) => {
                        let ar_in = prev.reshape([decodes, LANES * io_dim]);
                        let (logits, caches_, chain) =
                            model.step(ar_in, clock, caches, &mut cursors);
                        caches = caches_;
                        if t < mode.emit_real {
                            // Discard predicted logits when emitting real io, keeping state.
                            (fan_out(&mode.real_ticks[t]), None)
                        } else {
                            // Materialize correction tables for host-side chained draws.
                            let (octave, member, named) =
                                model.cond_tables(&chain, decodes * LANES);
                            (
                                logits.reshape([decodes * LANES, 1, io_dim]),
                                Some(CondTables {
                                    octave,
                                    member,
                                    named,
                                }),
                            )
                        }
                    }
                    None => (fan_out(&mode.real_ticks[t]), None),
                }
            };

            // Stack-runaway guard for predicted ticks: blend `-30.0` at the cap per decode.
            let force: Vec<f32> = (0..decodes)
                .flat_map(|b| {
                    let cap = match lead_in_stack_ticks {
                        Some(n) if musical_step_pos[b] == 0 => n,
                        _ => max_stack_ticks,
                    };
                    let hit = t >= mode.emit_real && pos_in_musical_step[b] + 1 >= cap;
                    std::iter::repeat_n(if hit { 1.0f32 } else { 0.0 }, LANES)
                })
                .collect();
            let io = force_settled(io, &force, stack_idx, device);

            // Clean and emit tick `t`.
            // `cond.is_none()` marks real io because predictions carry correction tables.
            let is_real = cond.is_none();
            // Capture decode 0 raw logits before the projection consumes `io`.
            if let Some(cap) = capture.as_deref_mut() {
                cap.logits.extend(
                    io.clone()
                        .narrow(0, 0, LANES)
                        .reshape([LANES * io_dim])
                        .into_data()
                        .iter::<f32>(),
                );
                cap.predicted.push(if is_real { 0.0 } else { 1.0 });
            }
            let sources_now: &[DecodeSource] = if is_real { &real_sources } else { &sources };
            let (clean_info, schedules) = smfs.clean_decoded_ticks(
                io,
                // Real io needs no chained corrections.
                cond.as_ref().filter(|_| !is_real),
                sources_now,
                CleanMode::Generation,
                decodes,
                &config.io,
                config.note_sequence_config.quantization,
                rng,
            );

            // Update frozen lanes after the projection resolves the actor.
            // Under grid timing, the real grid overrides predicted stack bits and actors.
            let mut frozen = vec![true; decodes * LANES];
            match &grid_timing {
                Some(timing) => {
                    for b in 0..decodes {
                        smfs.prev_more[b] = timing.more[t];
                    }
                    for b in 0..decodes {
                        frozen[b * LANES..(b + 1) * LANES]
                            .copy_from_slice(&timing.frozen[t * LANES..(t + 1) * LANES]);
                    }
                }
                None => {
                    for (b, sched) in schedules.iter().enumerate() {
                        if let Some(actor) = sched.actor {
                            frozen[b * LANES + actor] = false;
                        }
                    }
                }
            }
            // Keep stored io for frozen lanes and take cleaned io for the acting lane.
            let keep_old = Tensor::<1>::from_floats(
                frozen
                    .iter()
                    .map(|&b| if b { 1.0f32 } else { 0.0 })
                    .collect::<Vec<_>>()
                    .as_slice(),
                device,
            );
            let mask3 = keep_old.reshape([decodes * LANES, 1, 1]).cast(clean_info.dtype());
            last_clean_info =
                last_clean_info.clone() * mask3.clone() + clean_info * (mask3.neg() + 1.);
            // Pin global scheduler columns and clear frozen restrike pulses at musical-step start.
            let new_musical_step: Vec<bool> = pos_in_musical_step.iter().map(|&p| p == 0).collect();
            last_clean_info = pin_schedule_columns(
                last_clean_info,
                &schedules,
                &frozen,
                &new_musical_step,
                decodes,
                &config.io,
                device,
            );

            // Capture decode 0 committed io after freezing non-acting lanes.
            if let Some(cap) = capture.as_deref_mut() {
                cap.decoded.extend(
                    last_clean_info
                        .clone()
                        .narrow(0, 0, LANES)
                        .reshape([LANES * io_dim])
                        .into_data()
                        .iter::<f32>(),
                );
            }
        }

        // End remaining notes and emit the closing C4 marker on every channel.
        for b in 0..decodes {
            smfs.emit_closing_diagnostic(b, config.note_sequence_config.quantization);
        }

        // Write one `.mid` file per decode (`-0` is the batch slot, with `batch_size == 1`).
        for (smf, (_, stem)) in smfs.smfs.into_iter().zip(mode.outputs) {
            smf.save(out_dir.join(format!("{stem}-{i}-0.mid"))).unwrap();
        }
        i += config.batch_size;
    }
    log::info!("Generation finished");
}

/// Standalone generation (`--stage ar --inference`): load a model and write `.mid` files.
///
/// Reads the checkpoint from `app_args.artifacts_path` and writes outputs to
/// `<artifacts>/inference/`.
#[allow(clippy::too_many_arguments)]
pub async fn generate(
    model_config: IoArConfig,
    note_sequence_config: NoteSequenceConfig,
    io: IoConfig,
    mut device: Device,
    app_args: &AppArgs,
    max_ticks: usize,
    items: usize,
    seed: u64,
) -> crate::Result<()> {
    crate::utils::device::configure_dtype(&mut device);
    device.seed(seed);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let () = tokio::task::block_in_place(move || {
        let model: IoAr = app_args
            .load_model(&model_config, &device)
            .expect("No trained model exists in the artifacts directory.");
        log::info!("Model loaded");

        let gen_config = GenerationConfig::new(model_config, note_sequence_config, io)
            .with_batch_size(1)
            .with_max_ticks(max_ticks)
            .with_items(items)
            .with_seed(seed);

        let out_dir = app_args.artifacts_path.join("inference");
        // Seedless free run from primed start latents, writing sampled and argmax renders.
        generate_songs(
            &model,
            &gen_config,
            &device,
            &[],
            &[DecodeSource::Sampled, DecodeSource::Greedy],
            &out_dir,
            &mut rng,
        );
    });

    Ok(())
}

#[cfg(test)]
mod tests;
