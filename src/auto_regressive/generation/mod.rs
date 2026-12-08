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

/// `--lane-diag`: an offline dump of one span's per-lane logits. Diagnostic only — nothing
/// in the training, inference or render paths reads it.
pub mod lane_diag;
pub mod render;

#[derive(Config, Debug)]
pub struct GenerationConfig {
    pub model: IoArConfig,

    /// Mostly about how MIDI ticks are normalized in time and quantized into musical steps.
    pub note_sequence_config: NoteSequenceConfig,

    /// The io layout the model was trained under.
    pub io: IoConfig,

    // TODO: allow parallel generation
    #[config(default = 1)]
    pub batch_size: usize,

    /// How many ticks to free-run per song (after the teacher-forced seed). Ticks, not
    /// musical steps — a stacked musical step spans several.
    #[config(default = 32)]
    pub max_ticks: usize,

    // TODO: support batch_size (parallel generation)
    /// How many songs to generate. [`Self::batch_size`] doesn't increase the total amount of songs.
    #[config(default = 10)]
    pub items: usize,

    #[config(default = 0)]
    pub seed: u64,
}

impl GenerationConfig {
    /// A rollout's max musical duration — the upper bound, reached only when every tick is
    /// its own musical step (a stack's continuation ticks add no duration).
    pub fn max_duration(&self) -> Duration {
        let micros = self.note_sequence_config.duration_per_musical_step().as_micros()
            * self.max_ticks as u128;
        Duration::from_micros(micros as u64)
    }

    /// Adjusts [`Self::max_ticks`] to be under `max_duration`.
    pub fn with_max_duration(mut self, max_duration: Duration) -> Self {
        let max_ticks = max_duration.as_micros()
            / self.note_sequence_config.duration_per_musical_step().as_micros();
        self.max_ticks = max_ticks as usize;
        self
    }
}

pub type Batch = usize;
pub type Channel = u4;
pub type Key = u7;

/// Diagnostic **phase-marker keys** (`SmfState::emit_marker_note`): distinct octaves of
/// C so the phases stay identifiable even if markers ever blend together — song start
/// C3, teacher→free-run switch C5, end-of-song C4 (middle C). Start/switch hold 2
/// musical steps, the end marker 4 (an extra discriminator).
pub const MARKER_KEY_START: u8 = 48; // C3
pub const MARKER_KEY_SWITCH: u8 = 72; // C5
pub const MARKER_KEY_END: u8 = 60; // C4 (middle C)

/// Which timing/feedback protocol [`SmfState::clean_decoded_ticks`] runs.
#[derive(Clone, Copy, Debug)]
pub enum CleanMode {
    /// V1 / AE reconstruction: the caller feeds pre-collapsed settled ticks, timing
    /// advances one quantization per tick, and the transparent null-block
    /// instrument-(re)set protocol applies (see `insert_instrument_change_ticks`).
    Reconstruction,
    /// **V2 AR rollout**: the generated stream still has stacks, so timing is driven
    /// by the decoded **stack bit** (advance one quantization at each new musical
    /// step's first tick; continuation ticks add no duration), the null-block protocol
    /// is skipped, and the re-encoded feedback carries Phase-B held keys + the global
    /// stack bit (matching the aligned training input).
    ///
    /// **Which lanes are frozen is no longer the caller's to say.** The lanes are
    /// serialized, so exactly one may move per tick and the tick's own `acting` head names
    /// it: the freeze is *every other lane*, decoded here and reported back in
    /// [`TickSchedule`]. The caller repeats the stored io of those lanes.
    Generation,
}

impl CleanMode {
    fn is_generation(&self) -> bool {
        matches!(self, Self::Generation)
    }
}

/// What one decode's tick resolved to under the serialized grammar: who moved, in which
/// slot, and whether the musical step continues.
///
/// Returned by [`SmfState::clean_decoded_ticks`] per batch row, because all three are
/// *decoded* — the caller cannot know them before the draw, and it needs all three to pin
/// the io of the frozen lanes for the next input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TickSchedule {
    /// The lane that changed, `None` if the musical step changes nothing anywhere.
    pub actor: Option<usize>,
    /// The slot it changed. `None` exactly when `actor` is.
    pub change: Option<crate::song::note_sequence::ChangeSlot>,
    /// The global stack bit: do more ticks of this musical step follow?
    pub more: bool,
}

pub struct SmfState<'a> {
    /// Shape: [[`GenerationConfig::batch_size`]].
    pub smfs: Vec<midly::Smf<'a>>,
    pub active_notes: HashSet<(Batch, Channel, Key)>,
    pub active_instruments: HashMap<(Batch, Channel), Option<InstrumentIndex>>,
    /// Shape: [[`GenerationConfig::batch_size`]].
    ///
    /// See [`Self::inc_delta`] and [`Self::get_and_reset_delta`].
    delta_acc: Vec<usize>,
    /// Per-`(batch, channel)` previous cleaned tick's **note-on** finger assignment
    /// (class indices, `0` = rest), carried across the streaming `clean_decoded_ticks`
    /// calls. It is the model's OWN decoded layout (not a re-derived one), and is what
    /// pins a sustained key to the finger already holding it — see
    /// [`reconcile_finger_slots`]. The restrike bits are derived off these slots +
    /// `note_off_after` in [`SingleTickNotes::to_tensor`].
    prev_slots: HashMap<(Batch, usize), Vec<usize>>,
    /// Per-batch flag: the previous decoded tick was a fully-null (all-lanes-silent,
    /// no-instrument) tick — the marker that the current tick is the **instrument
    /// tick** of a transparent instrument-(re)set block. Carried across the per-tick
    /// `clean_decoded_ticks` / `generation_step` calls. See `insert_instrument_change_ticks`.
    /// V1 path only (the V2 [`CleanMode::Generation`] path drives timing off the stack
    /// bit instead).
    prev_all_null: Vec<bool>,
    /// **V2 generation** per-batch flag: whether any tick has been emitted yet, so the
    /// per-musical-step clock advance (one quantization at the first tick of each new
    /// musical step) skips the very first tick. See the [`CleanMode::Generation`] branch of
    /// `clean_decoded_ticks`.
    seen_first: Vec<bool>,
    /// **V2 generation** per-batch: whether the PREVIOUS emitted tick's (look-ahead) global
    /// stack bit said "more coming". The musical-time delta advances at a tick iff this is
    /// `false` (the previous tick settled ⇒ this tick starts a new musical step).
    prev_more: Vec<bool>,
    /// **V2 generation** Phase-B held keys: per `(batch, channel)`, each finger's last-
    /// struck key class (`1..=128`, `0` = never struck). Carried across the streaming
    /// calls so the re-encoded feedback writes held keys on resting fingers (matching the
    /// training input), and so a finger that does not strike repeats its held key.
    held_keys: HashMap<(Batch, usize), Vec<usize>>,
}

/// Resolves a decoded instrument class (`0` = none, `n` = [`InstrumentIndex`]`(n-1)`)
/// into an `Option<InstrumentIndex>` under the channel-9 drum convention. The drum
/// channel (ch 9) is **fixed and trusted**, so it takes priority over the decoded kind:
/// a non-drum decoded ON ch 9 is UPGRADED to the standard drum program. A drum decoded
/// on a NON-drum channel is an invalid selection that is simply IGNORED (`None`, the
/// same as "no instrument selected") — the caller then holds the channel's current
/// instrument (or leaves it unset), so a melodic lane is never forced into drums and a
/// valid channel is never destroyed by a stray decode.
fn resolve_decoded_instrument(instr_class: usize, ichannel: usize) -> Option<InstrumentIndex> {
    let instr = match instr_class {
        0 => return None,
        n => InstrumentIndex(n - 1),
    };
    match (instr.is_drum(), ichannel == 9) {
        (true, true) | (false, false) => Some(instr), // right kind for the channel
        (false, true) => Some(InstrumentIndex::from_drum_program(u7::new(0))), // upgrade to drums
        (true, false) => None, // drum on a non-drum channel: ignore (hold previous / stay unset)
    }
}

/// The cleaned tick's per-finger note-on slot layout (class indices, `0` = rest) for one
/// channel — **the model's own decoded assignment**, kept rather than re-derived.
///
/// Re-deriving here (the old sticky pass) silently imposed
/// [`FingerLayout::Sticky`](crate::song::io::FingerLayout::Sticky) on the re-encoded
/// feedback no matter which layout the model was trained under: the decode collapses
/// fingers to flat keys, so a re-derivation loses the register bands and the across-rest
/// parking that
/// [`assign_moving_hand_fingers`](crate::song::note_sequence::assign_moving_hand_fingers)
/// builds. Keeping the decode's own slots is causal by construction and layout-agnostic.
///
/// Inputs: `decoded` = the decode's per-finger classes, `prev` = the previous cleaned
/// tick's slots for this channel, `note_on` = the CLEANED tick's `note_on` multi-hot
/// (class-indexed, `note_on_bins` wide) — cleaning can drop notes (a channel with no
/// instrument emits none), and a dropped key must not keep a finger — and `settled` =
/// this tick's decoded stack bit says no more stack ticks follow.
///
/// **Two fingers on one key is legal mid-stack**:
/// [`expand_lane`](crate::song::note_sequence::expand_lane) emits exactly that transient
/// on a register re-rank (one change per tick means the arriving finger takes the key a
/// tick before the leaving one gives it up), and the note-on multi-hot folds the pair into
/// the single sounding note. So a collision passes through untouched while `settled` is
/// false, and is resolved only where the grammar forbids it — the settled tick of a stack
/// and every single-change tick. There the newcomer is **released** (left resting) rather
/// than the key being dropped: the note keeps sounding on the finger that already held it,
/// which is the recoverable outcome.
///
/// Three passes:
/// 1. **Sustained keys are pinned** to the finger already holding them — the "erase
///    non-strike finger movement" cleaning rule. Both parse-path layouts hold a key on
///    one finger for its whole sounding run (a `NoteInterval` is never split by a
///    restrike), so this only erases spurious movement; a genuine relocation ends the
///    note and is unaffected. Without it a sustained key drifting one finger reads as
///    TWO slot changes in one tick, violating the one-change-per-tick stack grammar.
///    A collision carried in from a mid-stack `prev` resolves here at a settled tick:
///    the lowest-index holder keeps the key.
/// 2. The remaining decoded keys stay on the finger that decoded them.
/// 3. A key whose finger was taken by a pinned one falls back to the lowest free finger
///    (rare arbitration only). Distinct kept keys ≤ `fingers`, so there is always room.
fn reconcile_finger_slots(
    decoded: &[usize],
    prev: &[usize],
    note_on: &[f32],
    settled: bool,
    fingers: usize,
) -> Vec<usize> {
    debug_assert_eq!(fingers, decoded.len());
    debug_assert_eq!(fingers, prev.len());
    // a class survives iff it is still sounding on the CLEANED tick (index 0 = rest).
    let kept = |class: usize| class != 0 && note_on.get(class).copied().unwrap_or(0.) != 0.;

    let mut slots = vec![0usize; fingers];
    let mut taken: HashSet<usize> = HashSet::new();

    // 1. sustained keys keep the finger they already hold (lowest index wins a carried-in
    //    collision, since `insert` fails for the second holder).
    for f in 0..fingers {
        let k = prev[f];
        if kept(k) && taken.insert(k) {
            slots[f] = k;
        }
    }
    // 2. every other surviving decoded key stays where the model put it.
    let mut displaced: Vec<usize> = Vec::new();
    for f in 0..fingers {
        let k = decoded[f];
        // already pinned onto this very finger in pass 1 — nothing to place.
        if !kept(k) || slots[f] == k {
            continue;
        }
        // a settled tick admits no collision: this finger is the newcomer, so release it.
        if settled && taken.contains(&k) {
            continue;
        }
        if slots[f] == 0 {
            slots[f] = k;
            taken.insert(k);
        } else {
            displaced.push(k); // its finger is pinned by a sustained key
        }
    }
    // 3. displaced keys fill the free fingers ascending.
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

/// One tick's four decoded output heads, collapsed to host-side discrete events by
/// [`decode_tick_output_heads`].
struct TickOutputHeads {
    /// Key-aligned per-channel note-on multi-hot, `[16 * note_on_bins]` (class 0 = the
    /// unused rest slot).
    notes_on: Vec<bool>,
    /// Key-aligned per-channel restrike multi-hot, same layout as `notes_on`.
    restrike: Vec<bool>,
    /// Per-channel decoded instrument class, `[16]` (`0` = none).
    instr: Vec<usize>,
    /// The tick's decoded **global** stack bit ("more ticks of this musical step follow").
    /// One value: the lanes are serialized, so the question has one answer, and the 16
    /// per-lane columns are collapsed by their mean logit.
    stack_bit: bool,
    /// Which lane changes at this tick, drawn from the 17-way acting categorical; `None`
    /// when the musical step changes nothing anywhere. Every other lane is frozen.
    actor: Option<usize>,
    /// Which slot the acting lane changes. `None` exactly when `actor` is.
    change: Option<crate::song::note_sequence::ChangeSlot>,
    /// The decode's own per-finger slot assignment, `[16 * note_on_fingers]` (class
    /// indices, `0` = rest) — the finger identity that `notes_on`/`restrike` collapse
    /// away, kept so the re-encoded feedback can reproduce the model's layout instead of
    /// re-deriving one (see [`reconcile_finger_slots`]).
    slots: Vec<usize>,
    /// The raw host logits the collapses above read, kept so the ONE slot the scheduler named
    /// can be re-decoded under the grammar's "a named change moves something" guarantee
    /// (see [`TickRaw`]). Materializing them costs nothing — they came off the same
    /// [`burn::tensor::Transaction`].
    raw: TickRaw,
}

/// The tick's raw output-head logits, host-side, exactly as [`decode_tick_output_heads`] read them.
///
/// Only the **named** slot is ever re-decoded from these: the scheduler and the content
/// heads are independent draws off the logits of one tick, and the content head's marginal is
/// pinned to "hold" by the rim copy, so the two disagree often enough to cost most of a
/// free run's events. Re-decoding the named slot with its no-op removed is the value half of
/// the same legality projection the acting draw already applies to the structure (see
/// [`crate::sampling::fingers::collapse_named_finger_host`]).
struct TickRaw {
    /// `[16 · fingers, io.note_on_finger_width()]` note-on logits, row-major.
    on: Vec<f32>,
    /// `[16 · fingers]` restrike logits.
    restrike: Vec<f32>,
    /// `[16, io.instrument_group_bins]` / `[16, io.instrument_member_bins]`.
    group: Vec<f32>,
    member: Vec<f32>,
    /// The chained corrections, `None` on real io: `[16 · fingers, pc_bins, octave_bins]`
    /// and `[16, groups, members]`.
    octave_cond: Option<Vec<f32>>,
    member_cond: Option<Vec<f32>>,
    /// The **named-slot** correction, `[16, io_dim]` — the model's own "given this slot is the
    /// one that changes, here is the difference" (see
    /// [`IoArConfig::named_cond`](crate::auto_regressive::model::IoArConfig::named_cond)). It
    /// is added to the named slot's logits before they are drawn from, and only there: the
    /// unconstrained collapse above reads the MARGINAL, which is what the frozen lanes and the
    /// reconstruction path want. `None` on real io and when the knob is off.
    named_cond: Option<Vec<f32>>,
}

impl TickRaw {
    /// Re-decode lane `lane`'s finger `f` under "the named finger moves", given the class it
    /// currently holds. `None` = nothing left to pick, and the caller leaves the lane alone.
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
        // the scheduler → content correction, added to this finger's own columns.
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

    /// This lane's named-slot correction, `[io_dim]`, or `None` when there is none.
    fn named_slice<'a>(&'a self, lane: usize, io: &IoConfig) -> Option<&'a [f32]> {
        let d = self.named_cond.as_deref()?;
        let io_dim = io.io_dim();
        Some(&d[lane * io_dim..(lane + 1) * io_dim])
    }

    /// Re-decode lane `lane`'s instrument under "the named instrument moves". `settle` is the
    /// caller's "what would the lane end up holding" map — see
    /// [`crate::sampling::instrument::collapse_named_instrument_host`].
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
        // the scheduler → content correction, added to both instrument axes (they name one
        // event, and the named slot owns them together).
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
/// Samples each note-on finger to a key and its restrike bit together, collapsing both
/// to flat per-channel multi-hots (`16 * note_on_bins`) that stay key-aligned, so the
/// MIDI-emission logic stays key-indexed.
///
/// Every output head is decoded in ONE device sync: the raw note-on, restrike, instrument group
/// and member reads, the sigmoided stack head, and — when the tick is a prediction — the
/// chained heads' correction tables all ride a single [`burn::tensor::Transaction`], then
/// each runs its host-side collapse/pick. Nothing is softmaxed on the device, because the
/// **chained draws have to happen in order**: the octave logits are only meaningful once
/// the pitch class is drawn and its correction added, and likewise the member logits once
/// the group is drawn. Materializing the correction tables is what keeps that two-stage
/// draw at one sync instead of a second forward pass.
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
    // Both instrument axes stay RAW here: the member draw needs the group's correction
    // added before it is normalized, which happens host-side once the group is known.
    let group_p = channels_groups.reshape([16, io.instrument_group_bins]);
    let member_p = channels_members.reshape([16, io.instrument_member_bins]);
    // The stack bit is GLOBAL now: the 16 lanes carry one shared answer, so their columns
    // are averaged before the sigmoid. On real io they are identical and the mean is exact;
    // on a sampled decode it is the natural collapse of 16 opinions about one quantity.
    let stack_p =
        burn::tensor::activation::sigmoid(channels_stack.reshape([16]).mean().reshape([1]));
    // The acting columns stay RAW: they are one categorical ACROSS the lanes (plus a
    // constant `none`), collapsed host-side; likewise the change segments, of which only
    // the drawn lane's is read.
    let acting_p = channels_acting.reshape([16]);
    let change_p = channels_change.reshape([16 * io.change_bins()]);
    assert!(!on_p.device().is_autodiff(), "{DECODE_ON_AUTODIFF}");
    // ONE sync for the whole tick, chained corrections included — that is the point of
    // materializing the correction TABLES rather than re-running the output head per draw.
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
    let mut next = || it.next().expect("transaction returned too few tensors");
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
    // registered last, and only when the knob is on — so it is read last too.
    let named_cond = cond
        .filter(|c| c.named.is_some())
        .map(|_| next().try_to_vec::<f32>().unwrap());
    // global stack bit, STRICT `> 0.5`: the teacher-forced seed feeds real 0/1 io, where a
    // settled tick's stack value is exactly 0 → σ(0) = 0.5 and must decode as "settled" (a
    // `≥` froze the clock for the whole seed — no time advance, all notes piling onto one
    // musical step).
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

/// The chained heads' correction tables for one tick, already pulled off the model's
/// [`ChainInputs`] — see [`IoAr::cond_tables`]. `None` wherever the decode reads **real io**
/// instead of logits: a hard 0/1 io already names its own coordinates, and adding a
/// correction to a one-hot would only corrupt it.
pub struct CondTables {
    /// `[batch · 16, fingers, pitch class, octave]`.
    pub octave: Tensor<4>,
    /// `[batch · 16, groups, members]`.
    pub member: Tensor<3>,
    /// The named-slot correction, `[batch · 16, io_dim]` (see [`IoArConfig::named_cond`]).
    /// Not a per-outcome table: the delta for a slot lives in that slot's own columns, so the
    /// decode reads the columns of whichever slot the scheduler named. `None` when the knob is
    /// off.
    pub named: Option<Tensor<2>>,
}

impl CondTables {
    /// This batch element's 16 lanes. Rows are `batch · 16 + lane`, the same order the
    /// decoded io tensor uses.
    fn narrow_batch(&self, ibatch: usize) -> Self {
        Self {
            octave: self.octave.clone().narrow(0, ibatch * 16, 16),
            member: self.member.clone().narrow(0, ibatch * 16, 16),
            named: self.named.clone().map(|n| n.narrow(0, ibatch * 16, 16)),
        }
    }
}

impl<'a> SmfState<'a> {
    // TODO: call the following correctly
    // let smf_header = midly::Header::new(midly::Format::SingleTrack, midly::Timing::Metrical(u15::new(config.note_sequence_config.normalized_metrical_timing.unwrap() as u16)));
    // let tempo = (60_000_000. / config.note_sequence_config.normalized_tempo_bpm.unwrap() as f64).round() as u32;
    pub fn new(batch_size: usize, config: &NoteSequenceConfig) -> Self {
        let smf_header = midly::Header::new(
            midly::Format::SingleTrack,
            midly::Timing::Metrical(u15::new(config.metrical_timing as u16)),
        );
        log::info!("saved header: {smf_header:?}");
        let tempo = (60_000_000. / config.tempo_bpm).round() as u32;
        log::info!("saved tempo: {tempo}");
        // log::warn!("metrical timing: {metrical_timing}");
        // log::warn!("tempo: {tempo}");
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
    pub fn inc_delta(&mut self, i: usize, amount: f64) {
        self.delta_acc[i] += amount.round() as usize;
    }

    pub fn get_and_reset_delta(&mut self, i: usize) -> u28 {
        let tmp = self.delta_acc[i];
        self.delta_acc[i] = 0;
        u28::new(tmp as u32)
    }

    /// Push one MIDI channel message onto `ibatch`'s track, carrying (and resetting)
    /// the accumulated delta time.
    fn push_midi(&mut self, ibatch: usize, channel: u4, message: MidiMessage) {
        let event = TrackEvent {
            delta: self.get_and_reset_delta(ibatch),
            kind: TrackEventKind::Midi { channel, message },
        };
        self.smfs[ibatch].tracks[0].push(event);
    }

    /// Emit a **diagnostic phase marker** (MIDI-only, bypasses all decode state): one
    /// musical step after the last event, `key` sounds on every channel for
    /// `hold_musical_steps` musical steps, with whatever instrument each channel has
    /// established (unset = default piano; channel 9 = the GM percussion that key maps to). Channels whose
    /// `key` is currently sounding are skipped — the marker must never note-off a
    /// model-held note or perturb `active_notes` tracking mid-rollout. See
    /// [`MARKER_KEY_START`]/[`MARKER_KEY_SWITCH`]/[`MARKER_KEY_END`].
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
        // one musical step after the last event, the marker on all (free) channels…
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
        // …held, then released together.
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

    /// Close a rollout: end any still-sounding notes (one musical step after the last
    /// event), then play the **end-of-song marker** ([`MARKER_KEY_END`], middle C, 4 musical
    /// steps) on every channel — one shared pitch makes each channel's instrument audible at
    /// a glance.
    pub fn emit_closing_diagnostic(&mut self, ibatch: usize, quantization: usize) {
        // settle pending musical time, then close dangling note-ons (sorted for a
        // deterministic event order).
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

    /// Clean + emit ONE channel of one decoded tick — the per-channel body of
    /// [`Self::clean_decoded_ticks`]: instrument lock / initial set, note
    /// on/off/restrike MIDI emission, the finger-slot re-encode assignment, and
    /// (under [`CleanMode::Generation`]) the Phase-B held-keys + stack-bit feedback.
    /// `notes_on`/`restrike` are the channel's key-aligned multi-hot slices
    /// (`note_on_bins` wide), `decoded_slots` its `note_on_fingers`-wide decoded slot
    /// assignment, `instr` its decoded instrument class, and `note_clean` the cleaned
    /// tick being built for the re-encode.
    #[allow(clippy::too_many_arguments)]
    fn emit_channel_tick(
        &mut self,
        ibatch: usize,
        ichannel: usize,
        notes_on: &[bool],
        restrike: &[bool],
        decoded_slots: &[usize],
        instr: usize,
        // Does this tick CARRY the lane's instrument change? Set only by the generation
        // projection, and only when the scheduler named [`ChangeSlot::Instrument`] for this
        // lane and the draw found somewhere to move to. It lifts the instrument lock below
        // for exactly that lane-tick.
        //
        // [`ChangeSlot::Instrument`]: crate::song::note_sequence::ChangeSlot::Instrument
        instrument_named: bool,
        stack_bit: bool,
        note_clean: &mut SingleTickNotes,
        mode: CleanMode,
        io: &IoConfig,
    ) {
        // Genuine note-ends and re-strikes are both handled in the note-on
        // loop below (the note-on falling edge closes ended notes; the
        // restrike bit closes+reopens a still-sounding key), so there is no
        // separate note-off pass.

        // instrument-lock / jump suppression: outside the strict block
        // protocol an instrument is LOCKED once set — a channel that decodes a
        // different instrument (or drops to null) keeps its held one, so notes
        // continue and instruments never "jump" unbidden. Only an initial set
        // (no instrument yet → some) is allowed here; real (re)sets happen at
        // the instrument tick handled in the caller. A consequence is the "notes + no
        // instrument" OOD self-heals: with no instrument the note-on loop below
        // is skipped (notes dropped).
        let instr_key = (ibatch, u4::new(ichannel as u8));
        let held = self.active_instruments.get(&instr_key).copied().flatten();
        // locked once set; otherwise an initial set is accepted, while a null
        // or invalid (ignored) decode leaves it unset (notes then drop, since
        // the note-on loop needs an instrument).
        //
        // `instrument_named` is the one exception, and it is what the lock was always
        // standing in for: under the serialized grammar the scheduler says outright that
        // THIS lane-tick is an instrument change, so there is no longer any need to guess
        // whether a differing decode is a real change or noise. Every lane the scheduler did
        // not name is still locked — under the projection those lanes are not even decoded.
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
        // The re-encoded feedback carries the (held) instrument on EVERY tick,
        // matching the training representation where the instrument is set on
        // every tick — so the AR's next input isn't ambiguous about a channel's
        // current instrument.
        note_clean.set_instrument(instr);
        if previous != instr {
            // an initial set (None -> Some), or a scheduler-named change; emit its
            // program change.
            if let Some(instr) = instr {
                let message = MidiMessage::ProgramChange {
                    program: instr.non_drum_program().or(instr.drum_program()).unwrap(),
                };
                self.push_midi(ibatch, u4::new(ichannel as u8), message);
            }
        } // instrument

        // TODO: should some heuristic be taken for unset instruments?
        // placeholder: only allow note-on events for channels that has some instrument
        if instr.is_some() {
            // loop over the note-on keys
            for (key, note_on) in notes_on.iter().skip(1).enumerate() {
                let set_key = (ibatch, u4::new(ichannel as u8), u7::new(key as u8));
                match (self.active_notes.contains(&set_key), *note_on) {
                    (false, false) => {} // keep non note-on
                    (false, true) => {
                        // new note-on
                        note_clean.set_on(u7::new(key as u8));
                        self.active_notes.insert(set_key);
                        let message = MidiMessage::NoteOn {
                            key: u7::new(key as u8),
                            vel: u7::new(64),
                        };
                        self.push_midi(ibatch, u4::new(ichannel as u8), message);
                    }
                    (true, false) => {
                        // new (implicit) note-off
                        // the note-on is no longer active, so it's the same as a note-off
                        note_clean.set_off(u7::new(key as u8));
                        self.active_notes.remove(&set_key);
                        let message = MidiMessage::NoteOff {
                            key: u7::new(key as u8),
                            vel: u7::new(64),
                        };
                        self.push_midi(ibatch, u4::new(ichannel as u8), message);
                    }
                    (true, true) => {
                        // note still sounding. `restrike` is key-aligned
                        // (class index = key + 1, 0 = rest sentinel): if set,
                        // the note is re-articulated NOW → close then reopen
                        // (a fresh strike); otherwise hold (no event).
                        note_clean.set_on(u7::new(key as u8));
                        if restrike[key + 1] {
                            // mark the restrike on the re-encoded feedback so
                            // `to_tensor` reproduces the bit for the next AR step.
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

        // Note-on finger slots for the re-encoded feedback: keep the DECODE's own
        // per-finger assignment (the flat-key collapse above is lossy about finger
        // identity, and re-deriving one here would impose the sticky layout on a
        // model trained under whatever `IoConfig::finger_layout` says), with
        // sustained keys pinned to the finger already holding them — see
        // [`reconcile_finger_slots`]. The slots are read by `to_tensor` (which derives
        // the restrike bits off them + `note_off_after`); MIDI emission above is
        // finger-agnostic, so it is unaffected. No-op effect for the discarded
        // reconstruction output; matters for the generation rollout, whose re-encode
        // feeds the next AR step.
        {
            let fingers = io.note_on_fingers;
            let prev = self
                .prev_slots
                .entry((ibatch, ichannel))
                .or_insert_with(|| vec![0usize; fingers]);
            // `stack_bit` = "more stack ticks follow", so a settled tick is its negation:
            // that is where a two-fingers-one-key collision stops being legal.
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

        // V2 generation: carry Phase-B held keys + the per-channel stack bit on
        // the re-encoded feedback, matching the aligned training input. The
        // slots above already erase movement on non-striking fingers (a
        // sustained key keeps its finger/key); here we record each finger's
        // last-struck key so `to_tensor` writes it on the RESTING fingers (a
        // resting finger repeats its held key, so a lane where nothing strikes
        // reproduces its held state — no explicit freeze needed).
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

        // TODO: other effects (CC, etc) should continue from here
        // ...
    }

    /// Turn a decoded chunk into the canonical, re-encodable "clean" tick stream,
    /// emitting the corresponding MIDI events into the carried state. Per tick:
    /// decode the four output heads to discrete events (`decode_tick_output_heads`, with `source`
    /// selecting the logits/real-io domain and greedy/sampled collapse), run the
    /// timing + null-block protocol selected by `mode` ([`CleanMode`]), then clean +
    /// emit each channel (`Self::emit_channel_tick`) and re-encode the cleaned
    /// ticks back to a tensor.
    ///
    /// # Shapes
    ///   - Input `decoded`: [[`GenerationConfig::batch_size`] * 16, `seq`,
    ///     [`IoConfig::io_dim`]]. The logits of the decoded ticks, or the real io under
    ///     [`DecodeSource::RealIo`].
    ///   - Output: the clean ticks, in the same shape.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn clean_decoded_ticks(
        &mut self,
        decoded: Tensor<3>,
        cond: Option<&CondTables>,
        // **Per batch row** — one entry per element of `batch_size`. The rollout puts the
        // same tick's logits in several rows and collapses each differently (a sampled row
        // and an argmax row of one render), so the mode cannot be a single value. Rows are
        // decoded in index order, and a greedy row draws nothing, so a sampled row's rng
        // stream is unaffected by the greedy rows sharing the call.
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
            "every batch row names how its logits collapse"
        );
        // Per batch row, what this tick resolved to. Only the generation path fills it in
        // (reconstruction has no scheduler); the default is "nothing moved".
        let mut schedules = vec![
            TickSchedule {
                actor: None,
                change: None,
                more: false,
            };
            batch_size
        ];
        // sequence length is read from the tensor: the span length for a multi-tick decode,
        // `1` for the per-tick generation rollout.
        let [_, seq, _io] = decoded.dims();
        assert_eq!([batch_size * 16, seq, io.io_dim()], decoded.dims());
        // The chained corrections come from a single `step`, so they only exist for a
        // single tick; their rows are `batch · 16 + lane`, matching this tensor's rows.
        assert!(
            cond.is_none() || seq == 1,
            "chained conditioning tables are per-tick (seq must be 1, got {seq})"
        );
        let device = decoded.device();

        // decoded_clean represents what is actually emitted as MIDI events.
        //
        // this represents a "clean" decode, with heuristics avoiding "bad" states.
        // e.g. a note-off event for a key that wasn't active should be ignored.
        //
        // the clean version is later re-encoded and fed back as the next input.
        // `[batch][channel][tick]` — the cleaned ticks, re-encoded at the end.
        let mut decoded_clean: Vec<Vec<Vec<SingleTickNotes>>> =
            vec![vec![vec![SingleTickNotes::new(io); seq]; 16]; batch_size];

        // loop over the tick sequence
        let decoded_ticks = decoded.chunk(seq, 1);
        for (itick, decoded_tick) in decoded_ticks.into_iter().enumerate() {
            // batch_size=1, sequence=1
            assert_eq!([batch_size * 16, 1, io.io_dim()], decoded_tick.dims());

            // Per-batch: whether this tick belongs to a transparent instrument-(re)set
            // block (the all-lanes-null tick or the instrument tick after it). Such
            // ticks add no duration, so their clock advance below is skipped.
            let mut transparent = vec![false; batch_size];

            // loop over the batch sequence
            let batch_decoded_tick = decoded_tick.chunk(batch_size, 0);
            for (ibatch, single_batch_decoded_tick) in batch_decoded_tick.into_iter().enumerate() {
                assert_eq!([16, 1, io.io_dim()], single_batch_decoded_tick.dims());
                // Decode all four output heads of this tick to host-side discrete events in
                // ONE device sync. The locals keep the historical `channels_*` names of the
                // protocol and emission logic below.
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
                    // this batch element's 16 lanes out of the tick-wide tables
                    cond.map(|c| c.narrow_batch(ibatch)).as_ref(),
                    io,
                    sources[ibatch],
                    rng,
                );

                // Per-channel "null" = no note-on and no instrument: the building block
                // of the transparent instrument-(re)set protocol and of the robustness
                // heuristics below for imperfect (decoded) data. (Restrike is a subset of
                // note-on, so it adds nothing to the null test.)
                let is_null: Vec<bool> = (0..16)
                    .map(|c| {
                        let on = &channels_notes_on[c * io.note_on_bins..(c + 1) * io.note_on_bins];
                        on.iter().skip(1).all(|b| !*b) && channels_instr[c] == 0
                    })
                    .collect();

                // V2 generation timing (look-ahead stack bit): the clock advances ONE
                // quantization at each new musical step's first tick — i.e. iff the PREVIOUS
                // emitted tick did NOT say "more coming" (`prev_more == false`) — except the
                // very first tick. Continuation ticks (previous said more) add no duration,
                // so a stack's per-sub-tick note-ons all land at one musical instant → a
                // correctly-timed simultaneous chord.
                if mode.is_generation() {
                    if self.seen_first[ibatch] && !self.prev_more[ibatch] {
                        self.inc_delta(ibatch, quantization as f64);
                    }
                    self.seen_first[ibatch] = true;
                    // the musical step's continuation is one decoded global bit now, not a vote
                    // across the lanes; stored for the next tick's advance decision.
                    self.prev_more[ibatch] = stack_bit;
                    schedules[ibatch] = TickSchedule {
                        actor,
                        change,
                        more: stack_bit,
                    };
                }

                // The tick right after a (forced) all-null tick is the INSTRUMENT TICK of
                // the block — the one place an instrument may (re)set. Force no notes
                // (held notes survive), take each channel's decoded instrument (holding
                // the current one if it decoded null, so an instrument is never lost),
                // emit the program changes, and add no duration. See `insert_instrument_change_ticks`.
                if core::mem::take(&mut self.prev_all_null[ibatch]) {
                    transparent[ibatch] = true;
                    for ichannel in 0..16 {
                        let note_clean = &mut decoded_clean[ibatch][ichannel][itick];
                        let instr_key = (ibatch, u4::new(ichannel as u8));
                        let held = self.active_instruments.get(&instr_key).copied().flatten();
                        // hold the current instrument on a null / invalid (ignored) decode
                        // so an instrument is never lost, else take the (possibly upgraded)
                        // decoded one.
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

                // Transparent NULL tick detection (the block marker), robust to imperfect
                // decodes. Vote among the channels that currently HOLD an instrument
                // (unused/never-played channels are always null, so they're excluded): a
                // strict all-16-null tick (covers the song start, before any instrument),
                // or a majority of the instrumented channels dropping to null, is the
                // block's null tick — force all to null (transparent, no events/duration)
                // and flag the next tick as the instrument tick. A stray (minority) null
                // is a glitch, handled per-channel below by the instrument-lock.
                // Skipped entirely under `CleanMode::Generation` (no null-block
                // protocol); the short-circuit means `prev_all_null` never sets, which
                // also makes the `prev_all_null` block above a no-op in generation.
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

                // ---- the channel pass ----
                //
                // Under `CleanMode::Generation` the lanes are serialized, so this is the
                // grammar's **legality projection**: at most one lane moves, and it moves in
                // exactly the one slot the change head named. Every other lane — and every
                // other slot of the acting lane — is its previous value, copied. That is
                // what makes a spurious event have to *displace* a real one: there is no
                // room in a tick for both.
                //
                // Reconstruction keeps the old all-lanes pass (it feeds pre-collapsed
                // settled ticks and has no scheduler).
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
                    // TODO: consider optimizing the layout to [itick][ibatch][ichannel]
                    let note_clean = &mut decoded_clean[ibatch][ichannel][itick];
                    if !mode.is_generation() {
                        self.emit_channel_tick(
                            ibatch,
                            ichannel,
                            notes_on,
                            restrike,
                            decoded_slots,
                            instr,
                            // reconstruction has no scheduler, so the lock stands.
                            false,
                            stack_bit,
                            note_clean,
                            mode,
                            io,
                        );
                        continue;
                    }
                    // Project the decode onto "previous lane tick + the one named change". The
                    // previous per-finger slots are the lane's own cleaned history, so the
                    // copy is exact rather than re-decoded.
                    let prev_slots = self
                        .prev_slots
                        .get(&(ibatch, ichannel))
                        .cloned()
                        .unwrap_or_else(|| vec![0usize; fingers]);
                    let mut slots = prev_slots.clone();
                    // Restrike is a **pulse**: it belongs to the tick that names it and is
                    // gone by the next one, so a projected lane tick never carries an inherited
                    // one. The rim copy reads the same rule (see `logit_view`).
                    let mut restrike_f = vec![false; fingers];
                    let mut instr_now = 0usize;
                    let source = sources[ibatch];
                    let greedy = source.is_greedy();
                    let instr_key = (ibatch, u4::new(ichannel as u8));
                    // A lane with NO ENTRY has not taken its opening turn yet. That first
                    // establishment is the one legitimate no-content change in the corpus: a
                    // lane whose instrument is `none` still takes its lead-in turn, because
                    // "this lane is unused" is part of the arrangement the model chooses.
                    let first_turn = !self.active_instruments.contains_key(&instr_key);
                    let held = self.active_instruments.get(&instr_key).copied().flatten();
                    let held_class = held.map_or(0, |i: InstrumentIndex| i.0 + 1);
                    // Does this tick carry the lane's instrument change? Set where the
                    // scheduler names the slot AND there is something to move to; it lifts
                    // `emit_channel_tick`'s instrument lock for this one lane-tick.
                    let mut instrument_named = false;

                    // ---- the NAMED slot is decoded under "a named change moves something"
                    //
                    // The scheduler and the content heads are independent draws off the
                    // logits of one tick: the `change` head names a slot, and that slot's own
                    // output heads name a value, with nothing tying the two together. The
                    // content head's marginal is pinned to "hold" by the rim copy —
                    // 15 of 16 lanes really are holding — so the two disagree constantly, and the
                    // disagreement is not noise: on HAR-036, 88 of 248 teacher-forced change
                    // ticks decoded a no-op (79 of them missed onsets), and on every one of
                    // those the pitch-class head had already named the right class. Only the
                    // note gate refused, at a median logit of −1.22.
                    //
                    // `expand_lane` only names a finger whose key moves or which
                    // re-articulates, and only names the instrument when it really changes,
                    // so "the named slot moves" is a property of the GRAMMAR. Conditioning
                    // the draw on it is the value half of the same legality projection the
                    // acting draw already applies to the structure — the model's own
                    // distribution with one impossible atom removed, not a thumb on the
                    // scale. See `sampling::fingers::collapse_named_finger_host`.
                    //
                    // Real io is exempt: a hard io names its own coordinates and the grid
                    // guarantees the named slot moves, so the plain read is already exact
                    // (pinned by `the_projection_reproduces_the_expansion_tick_for_tick`).
                    match change {
                        Some(crate::song::note_sequence::ChangeSlot::Instrument) => {
                            instrument_named = true;
                            instr_now = instr;
                            // The named slot is re-decoded here whether or not the lane holds
                            // anything yet, because the correction is the point: the base
                            // group/member logits are the MARGINAL over "what does this lane
                            // hold", and on a corpus where a quarter of the lane slots never
                            // sound that marginal answers `none` for everybody. Reading it on
                            // a lane's OPENING turn establishes nothing, on any lane, ever —
                            // which emptied HAR-037's teacher-forced renders outright (zero
                            // `ProgramChange` events, so `emit_channel_tick` dropped every
                            // note that followed).
                            //
                            // What IS conditional is the exclusion. `instrument → other
                            // instrument` is the one instrument change the corpus demonstrates (87
                            // events); `none → instrument` and `instrument → none` occur zero
                            // times in 4902 sounding lanes. So only a lane that already holds
                            // an instrument is pushed off its current value; on its first turn
                            // every outcome moves it, `none` included — "this lane is unused"
                            // is part of the opening arrangement the model chooses.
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
                                    // nothing the lane could move to; it holds instead.
                                    None => instrument_named = false,
                                }
                            }
                        }
                        Some(crate::song::note_sequence::ChangeSlot::Finger(f)) if f < fingers => {
                            let (key, strike) = if source.is_real_io() {
                                let k = decoded_slots[f];
                                // the decoded restrike is key-aligned; read it at the key
                                // this finger just took (a released finger carries none).
                                (k, k != 0 && restrike.get(k).copied().unwrap_or(false))
                            } else {
                                raw.named_finger(ichannel, f, prev_slots[f], io, greedy, rng)
                                    // nothing left to pick: hold, and let the no-op path below
                                    // report the tick honestly.
                                    .unwrap_or((prev_slots[f], false))
                            };
                            slots[f] = key;
                            restrike_f[f] = key != 0 && strike;
                        }
                        // A change one-hot that named a finger outside the layout is a
                        // sampled stray; the lane holds still rather than inventing an event.
                        _ => {}
                    }
                    // ---- did the named change actually move anything? ----
                    //
                    // With the named slot drawn from its moving outcomes this is now the
                    // residual: an instrument slot on a lane with nothing to move to, a
                    // `change` column outside the layout, or a finger whose whole key
                    // distribution names no MIDI key. `expand_lane` emits none of them, so
                    // feeding one back would put the model on a lane tick it has never seen.
                    //
                    // In the data's own terms a tick that moves nothing is a HOLD, and holds
                    // are exactly the ticks with no actor — so the actor is dropped.
                    //
                    // **The musical step is NOT settled with it.** The grid does imply
                    // `no actor ⟹ stack = 0` (a musical step's `Σᵢ cᵢ` change-ticks tile it
                    // completely, so a tick with no actor is a musical step that changes nothing
                    // anywhere, one tick wide), and settling therefore looks like the
                    // in-distribution choice. It is the wrong trade: it lets a CONTENT miss
                    // rewrite the CLOCK, which is what wrecked HAR-036's renders — the free
                    // run spent 220 musical steps on 256 ticks against the grid's 131, so the
                    // song raced past at ~1.6× with most of its events dropped. Both options
                    // are off-distribution. This one keeps the model's own answer to "does
                    // this musical step continue", and it confines the damage to the tick that
                    // failed.
                    //
                    // A run of no-ops can then hold the clock, which is what the stack-runaway
                    // guard already bounds (`LANES · (1 + fingers)` ticks). Under the
                    // constrained draw above a repeat needs the *same* unmovable slot to be
                    // named again, which no longer happens for the case that used to be
                    // deterministic — the instrument lock.
                    let instrument_moves = match change {
                        Some(crate::song::note_sequence::ChangeSlot::Instrument) => {
                            // what `emit_channel_tick` will settle this lane on, under the
                            // same lock/override rule it applies.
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
                        // Report the tick as the hold it is and touch no per-lane state.
                        // Every lane is then frozen, so the caller re-feeds all sixteen
                        // stored io unchanged — with this tick's stack bit, untouched.
                        schedules[ibatch].actor = None;
                        schedules[ibatch].change = None;
                        continue;
                    }
                    let mut proj_on = vec![false; bins];
                    let mut proj_re = vec![false; bins];
                    proj_on[0] = true; // the unused rest slot, as the collapse emits it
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

            // V1 (recon / non-generation) timing: advance the tick clock AFTER emitting
            // this tick's events (matching `ChannelsNotes::to_smf`) — an event carries the
            // delta accumulated from *previous* ticks, so the first tick lands at time 0.
            // The V2 `CleanMode::Generation` path already advanced the clock BEFORE
            // emitting (per the stack bit), so it is excluded here.
            if !mode.is_generation() {
                for (ibatch, &is_transparent) in transparent.iter().enumerate() {
                    // transparent block ticks (null / instrument) add no duration.
                    if !is_transparent {
                        let () = self.inc_delta(ibatch, quantization as f64);
                    }
                }
            }
        } // tick loop

        // `decoded_clean` is in sync with the emitted MIDI events. It is re-encoded here, in
        // the shape of `decoded` (`[batch·16, seq, io]`), to be fed back as the next input.
        // One host buffer for the whole `[batch·16, seq, io]` block, uploaded once (the
        // per-tick `to_tensor` path would be `batch·16·seq` tiny device allocations).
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

/// Build the teacher-forcing **seed** for a rollout: the seed song's globally-aligned grid
/// from tick 0, as `[16, 1, io_dim]` per global tick — the AR's INPUT sequence, identical to
/// what training feeds.
///
/// **`n_ticks` counts ticks of actual song.** The grid's opening is the per-lane instrument
/// establishment, which under [`IoConfig::opening_lead_in`] is a whole synthetic musical step
/// `LANES` ticks wide (one lane per tick); those ticks are *prepended on top of* `n_ticks`
/// rather than eaten out of it, so the budget always buys the same amount of music however
/// the opening is laid out. (The start latents cost no tick here. They sit below `in_proj`,
/// and the output at the last one predicts grid tick 0, so they occupy no grid position.)
/// The returned vector is therefore `lead_in + n_ticks` long, clipped to the song.
///
/// The model is teacher-forced through that opening exactly as it was trained before it
/// free-runs. A seedless rollout is in-distribution too — it opens on the primed start
/// latents, which is how training's first window opens — so this seeds a *particular* song's
/// opening rather than letting the model choose one.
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

/// Roll out the model into `config.items` songs and write each as `.mid` into `out_dir`.
/// Reusable both by standalone generation ([`generate`]) and by the periodic samples
/// emitted during training.
///
/// **The rollout is the training loop with the targets removed.** Per tick: feed the
/// previous cleaned io tick, take the predicted next tick's logits, sample + clean them
/// into a real 0/1 tick (emitting its MIDI), and feed that back. There is no encode/decode
/// round trip — the model's input language and its output language are the
/// same hard io, so the free-run distribution matches training by construction. The opening
/// tick has no previous tick and is predicted from the **primed start latents** instead
/// ([`IoAr::prime`]), which is what makes a seedless rollout in-distribution.
///
/// **Per-lane freeze is purely io-level.** A lane that has settled while another still
/// stacks re-feeds its stored settled tick and emits nothing; the model's own prediction for
/// it is discarded. Nothing is done to the SSM state — it is one joint state over all 16
/// lanes, and a frozen lane is *supposed* to look static to it (that is exactly what the
/// aligned training grid shows).
///
/// All models must live on `device` (`batch_size = 1`).
pub fn generate_songs(
    model: &IoAr,
    config: &GenerationConfig,
    device: &Device,
    // Real-tick prefix to teacher-force at the start of each rollout, as the AR INPUT
    // sequence (each `[16, 1, io_dim]`). Empty = free-run from the primed start latents.
    seed_patches: &[Tensor<3>],
    // One render per decode, all in ONE batched rollout — see `Rollout::outputs`. Past the
    // seed each decode free-runs on its own cleaned output, so they genuinely diverge; they
    // share the `step` calls, not the trajectory.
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
            // the seed is both fed and emitted; past it the model free-runs on its own
            // cleaned output.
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

/// What a [`rollout`] feeds the model and what it emits, per tick. The three diagnostics
/// differ only in these counters:
///
/// | mode | `feed_real` | `emit_real` |
/// |---|---|---|
/// | free-run sample (`generate_songs`) | seed length | seed length |
/// | teacher-forced render ([`render::render_teacher_forced`]) | every tick | `0` |
/// | ground-truth reference ([`render::emit_quantized_song`]) | every tick | every tick |
///
/// Tick 0 consumes no io: it is predicted from the primed start latents, so `emit_real = 0`
/// renders even the opening tick as the model's own answer. A model without start latents
/// has nothing to predict it from and falls back to `real_ticks` (or the pre-song io when
/// empty).
pub(crate) struct Rollout<'a> {
    /// The song's real aligned grid, `[16, 1, io_dim]` per global tick.
    pub(crate) real_ticks: &'a [Tensor<3>],
    /// Ticks `0..feed_real` are fed to the model from `real_ticks`; past that the model
    /// consumes its own cleaned output (free-running).
    pub(crate) feed_real: usize,
    /// Ticks `0..emit_real` are EMITTED as the real io (decoded greedily, so the `.mid` is
    /// exact); past that the model's prediction is sampled and emitted.
    pub(crate) emit_real: usize,
    pub(crate) total: usize,
    /// **The rollout's parallel decodes**: one `(how the model's logits collapse, output
    /// file stem)` per `.mid` this rollout writes. They occupy the MODEL BATCH — every tick
    /// is one batched `step` over all of them, not one rollout each — so `n` renders of a
    /// span cost `n×` the arithmetic of one but the *same number of kernel launches*, which
    /// is what a batch-1 recurrent decode is actually bound by.
    ///
    /// Each entry carries its own freeze / musical-step / `SmfState` state, so a decode
    /// behaves exactly as it would in a rollout of its own — they share the model call and
    /// nothing else. Real ticks ignore the mode entirely: they are always
    /// [`DecodeSource::RealIo`], exact on one-hots.
    ///
    /// Two decodes of one span answer different questions and neither subsumes the other.
    /// **Sampled** is the honest render: it is the model's actual distribution, and it is
    /// what a listener hears — a note gate at `σ = 0.4` fires 40% of the time. **Greedy** is
    /// what every frontier metric scores (`note gate ≥ 0`, argmax on each softmax), so it is the
    /// render that should agree with the charts, and it isolates "is the mode right?" from "is the
    /// distribution's spread acceptable?". A large gap between them is calibration, not
    /// knowledge.
    pub(crate) outputs: &'a [(DecodeSource, &'a str)],
}

impl Rollout<'_> {
    /// Whether this rollout's **timing** — the musical-step clock, the per-lane freeze, and
    /// the emission's time advance — comes from the REAL grid rather than from what the model
    /// decoded. True exactly when every input tick is real (`feed_real >= total`): the
    /// teacher-forced render and the ground-truth dump.
    ///
    /// It has to. `musical_step_pos` is a **counter**, so taking it from the decoded stack bits
    /// makes one wrong bit offset the clock for the whole rest of the render — and at ~98% stack
    /// specificity that happens early. A teacher-forced render fed a drifting clock is not
    /// showing "the per-tick distribution with no drift"; it is showing the distribution under
    /// a progressively out-of-distribution clock.
    ///
    /// Taking it from the grid also makes the model's input **decode-independent**, which is
    /// what lets the whole span resolve in one chunked `forward` (see the rollout's
    /// `chunked`) instead of `total` recurrent steps.
    ///
    /// A free run must NOT do this: there the decode's own musical step count *is* the truth.
    fn timing_from_real_grid(&self) -> bool {
        self.feed_real >= self.total
    }
}

/// Per-tick timing read off the real grid, for the rollouts that follow it
/// ([`Rollout::timing_from_real_grid`]). Same recurrence the decode-driven path runs, fed the
/// real stack bits instead of the decoded ones — so the two cannot drift apart in definition.
struct GridTiming {
    /// Musical-step index per tick — the clock position of the tick being predicted.
    musical_step_pos: Vec<usize>,
    /// How many ticks into the current musical step, per tick (the stack-runaway guard's
    /// counter).
    pos_in_musical_step: Vec<usize>,
    /// `[total · LANES]`: is this lane frozen (settled while another lane still stacks)?
    frozen: Vec<bool>,
    /// Per tick, "some non-frozen lane is still stacking" — the next tick's advance decision.
    more: Vec<bool>,
}

/// Resolve [`GridTiming`] from the real ticks' stack bits, in ONE device sync.
///
/// The model's *predicted* stack bit is not consulted at all here, which is the point. A
/// prediction that opens a stack the grid closes on the very next tick simply does not extend
/// anything: the emitted notes still land at the grid's musical instant, and the bit is inert
/// because a teacher-forced rollout never feeds its own output back
/// (`last_clean_info` is unreachable while `feed_real >= total`). The model does see a
/// stack-open followed immediately by the next musical step — out of distribution, but only in
/// the render's MIDI, never in anything it conditions on.
fn real_grid_timing(
    real_ticks: &[Tensor<3>],
    total: usize,
    stack_idx: usize,
    acting_idx: usize,
) -> GridTiming {
    assert!(
        real_ticks.len() >= total,
        "grid timing needs a real tick per rollout tick"
    );
    // one sync for the whole span, both columns at once: `[LANES, total, 2]` → lane-major.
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
        // The grid carries one shared stack bit and one acting lane per tick, so both read
        // straight off the real io — there is no per-lane recurrence left to run. The freeze is
        // simply "everyone but the actor", and a tick where nothing moves freezes all 16.
        prev_more = stack_host[t] > 0.5; // lane 0's column; all 16 agree by construction
        out.more.push(prev_more);
        out.musical_step_pos.push(musical_step_pos);
        out.pos_in_musical_step.push(pos_in_musical_step);
        let actor = (0..LANES).find(|&l| acting_host[l * total + t] > 0.5);
        out.frozen
            .extend((0..LANES).map(|l| Some(l) != actor));
    }
    out
}

/// Blend a hard "no more coming" into the **stack column** of the rows the runaway guard
/// flagged, leaving every other column of every row exactly as it was.
///
/// `force` is one flag per row (`decodes · LANES`), and the write is a blend rather than an
/// overwrite so a decode that has not hit its cap keeps its own predicted column.
///
/// **The io is rebuilt as prefix ++ forced ++ TAIL.** The stack bit used to be the last thing
/// in the io, so there was no tail and dropping it was invisible; `acting` and `change`
/// now follow it, and a rebuild that stops at the stack column silently returns an io 10
/// floats short — which surfaces much later, as a width mismatch in the cleaning stage.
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
        "the guard must preserve the shape of the io"
    );
    out
}

/// Overlay the **scheduler columns** (and the expired restrike pulse) onto a rollout's
/// carried io.
///
/// A frozen lane re-feeds its stored io, and three of its columns are properties of
/// the *global* tick rather than of the lane: `acting` says who is moving **now**, `change`
/// names that lane's slot, and the stack bit counts down the shared musical step. A stored
/// io carries whatever they were when it was written, which is exactly wrong.
///
/// Restrike goes with them, but on its own schedule. It is a **pulse**, and the pulse's life
/// is the musical STEP, not the tick: `logit_view` repeats a restrike while the io's own
/// stack bit says the musical step continues and clears it at the boundary, and the aligned
/// grid says the same thing from the other side — a lane keeps its bit on the settled tick it
/// froze on, and drops it once it is merely *waiting* out a later musical step
/// ([`LaneTickOverlay::waiting`](crate::song::note_sequence::LaneTickOverlay::waiting)). So
/// the pulse is cleared on the non-acting lanes at the **first tick of a musical step** and
/// left alone inside one; that is exactly "clear every lane that has not acted since this
/// musical step began", because a lane that does act overwrites its whole io on the tick it
/// acts.
///
/// Clearing on every frozen tick instead — the obvious reading of "one-tick pulse" — throws
/// away a live articulation the moment another lane takes its turn, which is most of them
/// once the lanes are serialized.
///
/// The acting lane's own values already agree with the overlay (its `SingleTickNotes` named
/// the change), so applying it to all 16 lanes is uniform rather than conditional.
///
/// This is the generation-side twin of
/// [`LaneTickOverlay`](crate::song::note_sequence::LaneTickOverlay), which does the same job
/// when the aligned grid writes a training tick.
///
/// `new_musical_step` is one flag per decode: is this tick the first of a musical step?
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
                // a pulse survives the rest of the musical step it was struck in, and no
                // longer.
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

/// Resolve a whole span's predictions in **one chunked forward** — the same call training
/// makes over a window, and only valid when the model's input is decode-independent
/// ([`Rollout::timing_from_real_grid`]).
///
/// Inputs are real ticks `0 .. total−1`; the primed prediction answers tick 0 and each input
/// tick `i` answers target `i + 1`, carrying THAT tick's clock position
/// (`musical_step_pos[i + 1]`) — the
/// output-aligned pairing training uses. Returns logits `[1, total, LANES · io_dim]` and the
/// chain inputs, whose lane ticks run `tick · LANES + lane`.
///
/// **Output tick `t` is grid tick `t` only because the start latents supply the leading
/// prediction** ([`IoAr::primed_predictions`]): the `total − 1` input ticks answer targets `1 ..
/// total` and the primed prediction answers tick 0. Without start latents due —
/// `start_latents = 0`, or a cursor already past them — there is no output for tick 0 and
/// every index below would be off by one, so the caller must not take this path (`rollout`
/// falls back to stepping, which handles the missing opening tick explicitly).
///
/// Batch 1: with grid timing every decode of the span reads these same logits.
fn chunked_span(
    model: &IoAr,
    config: &GenerationConfig,
    real_ticks: &[Tensor<3>],
    musical_step_pos: &[usize],
    cursors: &mut ClassCursors,
    device: &Device,
) -> (Tensor<3>, ChainInputs) {
    let total = musical_step_pos.len();
    assert!(total >= 2, "a chunked span needs at least one input tick");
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
        "a chunked span reads output tick `t` as grid tick `t`, which holds only while the \
         start latents still owe the leading prediction for tick 0"
    );
    let (logits, _caches, chain, _rim_gate_means) =
        model.forward_with_caches(Tensor::cat(inputs, 1), clock, caches, cursors);
    assert_eq!(
        total,
        logits.dims()[1],
        "the chunked pass must answer every tick of the span (the primed prediction answers \
         tick 0)"
    );
    (logits, chain)
}

/// The output stem for a render, per decode mode: the sampled render keeps the historical
/// name (`generation-0-0.mid`, `teacher-forced-0-0.mid`) and the deterministic one is
/// suffixed, so a run directory holds both side by side and old tooling still finds the
/// file it expects.
pub(crate) fn decode_stem(base: &str, decode: DecodeSource) -> String {
    match decode {
        DecodeSource::Sampled => base.to_string(),
        DecodeSource::Greedy => format!("{base}-argmax"),
        DecodeSource::RealIo => base.to_string(),
    }
}

/// Per-tick record of a rollout's **first decode**, for `--lane-diag` (see
/// [`lane_diag`]). Diagnostic only: nothing in the render path
/// reads it, and `rollout` fills it exactly when a caller asks for one.
///
/// The point of capturing it *inside* the rollout rather than re-running the loop is the rule
/// the renders already follow — one loop, so the diagnostic cannot disagree with generation
/// about timing, cleaning or the per-lane freeze.
///
/// Costs one extra device sync per tick, so it is off by default.
#[derive(Default)]
pub struct RolloutCapture {
    /// `[ticks · LANES · io_dim]` — the model's raw logits. Meaningless on ticks emitted as
    /// truth (see [`Self::predicted`]), where the slot holds the real io instead.
    pub logits: Vec<f32>,
    /// `[ticks · LANES · io_dim]` — the CLEANED io actually fed forward: the model's own
    /// committed tick. In a free run this, not the song, is what later ticks are conditioned
    /// on, so it is what any free-run analysis has to compare against.
    pub decoded: Vec<f32>,
    /// `[ticks]` — `1.0` where the tick is the model's own prediction, `0.0` where it was
    /// emitted from the real grid (the teacher-forced seed).
    pub predicted: Vec<f32>,
}

pub(crate) fn rollout(
    // `None` renders the real grid alone (the ground-truth dump): no prediction is ever
    // consulted, so no model — and no step — is needed. Requires `emit_real >= total`.
    model: Option<&IoAr>,
    config: &GenerationConfig,
    device: &Device,
    mode: Rollout<'_>,
    out_dir: &std::path::Path,
    rng: &mut ChaCha8Rng,
    // `Some` records decode 0 tick by tick (see [`RolloutCapture`]); `None` is the render path.
    mut capture: Option<&mut RolloutCapture>,
) {
    std::fs::create_dir_all(out_dir).ok();

    // A capture is per-trajectory, but this loops `items` times and would silently concatenate
    // them into one array — which reads as a dump `items×` too long, far from here.
    assert!(
        capture.is_none() || config.items == 1,
        "a captured rollout must generate exactly one song (items = {}); \
         the capture has no way to separate the trajectories",
        config.items,
    );
    log::info!("starting generation for {} songs", config.items);
    let mut i = 0;
    loop {
        if i >= config.items {
            break;
        }
        log::info!("generating songs {i}-{}", i + config.batch_size);
        assert_eq!(config.batch_size, 1, "only batch_size=1 allowed for now");
        assert!(
            model.is_some() || mode.emit_real >= mode.total,
            "a model-less rollout can only render real ticks"
        );
        // The parallel decodes ARE the model batch (one song at a time, `batch_size == 1`
        // above). Everything below that used to be a per-rollout scalar is a `[decodes]`
        // vector, and everything that was `[LANES]` is `[decodes · LANES]`, laid out
        // decode-major to match `clean_decoded_ticks`' `ibatch * 16 + lane` rows.
        let decodes = mode.outputs.len();
        assert!(decodes >= 1, "a rollout writes at least one render");
        let sources: Vec<DecodeSource> = mode.outputs.iter().map(|(s, _)| *s).collect();
        assert!(
            sources.iter().all(|s| !s.is_real_io()),
            "an output names how the model's LOGITS collapse (Sampled / Greedy); RealIo is \
             the real-tick domain marker and the rollout picks it per tick"
        );
        let real_sources = vec![DecodeSource::RealIo; decodes];

        // prepare cache (once per song batch). Empty without a model: nothing steps it.
        let mut caches: Vec<Mamba3Cache> = model
            .map(|model| model.layers.zero_caches(decodes, device))
            .unwrap_or_default();

        // Class-latent placement for this rollout (once per song batch): the start latents
        // are due at the sequence start, `prime` emits them below, and every `step` after
        // that finds them behind the cursor. An open-ended stream — a rollout announces no
        // length, and `Start` latents need none.
        let mut cursors = ClassCursors::stream();

        // prepare smfs (one per decode — each writes its own `.mid`)
        let mut smfs = SmfState::new(decodes, &config.note_sequence_config);
        // Diagnostic phase markers (MIDI-only): song START here (C3); the teacher→free-run
        // SWITCH inside the loop (C5); END-of-song via `emit_closing_diagnostic` before
        // saving (C4). Distinct octaves of C so the phases stay identifiable even if they
        // blend.
        for b in 0..decodes {
            smfs.emit_marker_note(
                b,
                config.note_sequence_config.quantization,
                MARKER_KEY_START,
                2,
            );
        }

        let io_dim = config.io.io_dim();
        // the scheduler tail of the io, `[… | stack | acting | change]`.
        let change_idx = io_dim - config.io.change_bins();
        let acting_idx = change_idx - config.io.acting_width();
        let stack_idx = acting_idx - config.io.stack_width();
        let clock_cfg = config.model.clock.clone();
        // The pre-song io, which is also the FALLBACK opening tick for a model with no start
        // latents to prime (there is then
        // nothing to predict tick 0 from, so one has to be handed over — the behaviour at
        // `start_latents = 0`). It sounds nothing and holds no instrument, so every finger
        // writes only its rest sentinel and neither key sub-segment is touched — the io is
        // identical for the drum lane and the melodic ones, and one io can be expanded
        // across all 16.
        // Under the opening lead-in it carries stack bit **1**. The lead-in musical step
        // continues into the per-lane instrument establishment, so a `0` would feed an
        // out-of-distribution "already settled".
        let pre_song_io: Tensor<3> = {
            let mut null = SingleTickNotes::new(&config.io);
            null.stack_bit = config.io.opening_lead_in;
            null.to_tensor(device, &config.io, false)
                .reshape([1, 1, io_dim])
                .expand([decodes * LANES, 1, io_dim])
        };
        // One real grid tick fanned out over the decodes: `cat` (not `expand`/`repeat_dim`)
        // so the rows are TILED — decode 0's 16 lanes, then decode 1's — which is the row
        // order every batched consumer here assumes.
        let fan_out = |t: &Tensor<3>| -> Tensor<3> {
            match decodes {
                1 => t.clone(),
                _ => Tensor::cat(vec![t.clone(); decodes], 0),
            }
        };

        // The previous CLEANED io tick per lane — the model's input, and the freeze store:
        // a frozen lane keeps its slice pinned at its settled tick.
        // The carried io, seeded with the **pre-song io** rather than zeros. With the lanes
        // serialized this store is built up one lane at a time — a tick writes only the acting
        // lane and every other lane carries over — so a lane that has not taken a turn yet must
        // start from something in-distribution. All zeros is not: it has no rest sentinels and
        // no instrument group, an io the data can never produce.
        let mut last_clean_info: Tensor<3> = pre_song_io.clone();
        let mut musical_step_pos = vec![0usize; decodes]; // musical-step clock, per decode
        // Stack-runaway guard: by data construction a musical step serializes at most one
        // instrument change plus one change per finger, **per lane** — so with the lanes
        // serialized the bound is `LANES · (1 + fingers)` global ticks, not `1 + fingers`. A free-run that
        // keeps sampling stack bit 1 would otherwise never settle: nothing renders and the
        // clock stays frozen for the rest of the rollout. At the cap the stack column is
        // forced to "settled".
        //
        // Serializing the lanes makes this guard ~16× looser, and that is a real cost of the
        // change: under `Σ` **any** lane's spurious bit stalls the whole global musical step,
        // where under `max` one lane's was bounded by the musical step's widest. The measured
        // widest musical step over the corpus is 35 ticks, so the theoretical cap is far above
        // anything the data produces and the guard is a backstop rather than a live constraint.
        let max_stack_ticks = LANES * (1 + config.io.note_on_fingers);
        let lead_in_stack_ticks = config.io.opening_lead_in.then_some(LANES);
        let mut pos_in_musical_step = vec![0usize; decodes];

        // ---- timing, and (when it comes from the grid) the whole span in ONE forward ----
        let grid_timing = mode
            .timing_from_real_grid()
            .then(|| real_grid_timing(mode.real_ticks, mode.total, stack_idx, acting_idx));
        // With grid timing every model input — the io AND the clock — is known upfront and is
        // the same for every decode, so this is exactly the call training makes over a window:
        // one chunked pass yielding all `total` predictions (the primed prediction supplies
        // tick 0), instead of `total` recurrent steps. Batch 1: the decodes read the same logits.
        //
        // `total < 2` leaves no input tick at all (only the prime), which the chunked path
        // cannot express — it falls back to stepping. So does a model with no start latents
        // to prime: the chunked pass then answers ticks `1..total` and nothing answers tick
        // 0, which only the recurrent path below expresses (it hands tick 0 over as truth).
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

        // t=0 is predicted from the primed start latents (no io input); t≥1 consumes tick
        // t−1. Which ticks are fed / emitted from the real grid is [`Rollout`]'s two counters.
        let total = mode.total;
        for t in 0..total {
            // Teacher→free-run SWITCH marker: emitted between the last teacher-forced tick's
            // events and the first free-run tick's (pure MIDI — no decode or clock state is
            // touched).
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
            // ---- clock for tick t ----
            //
            // The freeze is NOT decided here any more: with the lanes serialized, which lane
            // may move is the tick's own `acting` draw, which happens inside the cleaning
            // below. Only the musical-step clock is knowable in advance, and it needs
            // nothing but the previous tick's "more coming".
            match &grid_timing {
                // The truth drives it, so every decode shares one timeline and the render
                // stays tick-aligned with the reference `.mid`.
                Some(timing) => {
                    for b in 0..decodes {
                        musical_step_pos[b] = timing.musical_step_pos[t];
                        pos_in_musical_step[b] = timing.pos_in_musical_step[t];
                    }
                }
                // Free run: each decode runs its own musical-step clock off its OWN decoded
                // stack bits, so the decodes diverge as soon as those bits do.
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

            // ---- model predict + this tick's io, with the chained heads' correction tables
            // when the tick is a prediction rather than real io ----
            //
            // Tick 0 has no previous tick to consume: the model is bootstrapped by PRIMING
            // the start latents (no io input at all) and their output predicts it, exactly
            // as training's first window does. Without start latents to prime there is nothing
            // to predict it from, and the tick falls back to the real grid (or the pre-song io).
            // The chunked pass already answered every tick: slice tick `t` out of it and fan
            // the one batch row over the decodes (they share the logits — with grid timing
            // nothing about the model input depended on the decode).
            let pre: Option<(Tensor<3>, Option<CondTables>)> =
                chunked.as_ref().map(|(logits, chain)| {
                    if t < mode.emit_real {
                        return (fan_out(&mode.real_ticks[t]), None);
                    }
                    let model = model.expect("a chunked rollout has a model");
                    let logits_t = logits.clone().narrow(1, t, 1).reshape([LANES, 1, io_dim]);
                    // chain lane ticks are `(b · seq + tick) · LANES + lane`, b = 1 here.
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
                    // the primed prediction is discarded when tick 0 is emitted as truth,
                    // but priming still had to run so the state opens the same way.
                    Some((logits, chain)) => {
                        let model = model.expect("a primed rollout has a model");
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
                // Training pairs each input tick with its TARGET tick's clock position, so
                // the clock here is tick `t`'s musical-step index (after this tick's
                // advance) — the position of the tick being predicted.
                // One clock row per decode — `clock_signals` is position-major, so the
                // `[1, decodes, 2K]` it returns reshapes straight into `[decodes, 2K]`.
                let clock: Option<Tensor<2>> = clock_cfg.enabled.then(|| {
                    crate::song::clock::clock_signals(&clock_cfg.periods, &musical_step_pos, device)
                        .reshape([decodes, clock_cfg.dim()])
                });
                // the consumed tick is `t−1`: real while the grid still covers it (the same
                // tick for every decode), else each decode's own cleaned output.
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
                            // emitted as truth; the prediction is discarded, but the step
                            // still had to run so the state keeps advancing.
                            (fan_out(&mode.real_ticks[t]), None)
                        } else {
                            // The chained heads finish host-side, once each first factor is
                            // drawn; these tables carry every outcome's correction.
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

            // stack-runaway guard (predicted ticks only — real ticks respect the cap by
            // construction): the cap-th tick of a musical step must settle, so overwrite the
            // predicted stack column (a logit here) with a hard "no more coming".
            //
            // Per decode: each runs its own musical-step clock, so they hit the cap on
            // different ticks. The forcing is a blend rather than an overwrite, so a decode
            // that has not hit its cap keeps its own predicted column.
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

            // ---- clean + emit (frozen lanes skipped) ----
            // Real ticks are REAL 0/1 io, reproduced exactly; predicted ticks are logits,
            // collapsed per `mode.predicted_decode`. The chained correction tables come with
            // a prediction and only with one, so they are the domain marker — including at
            // tick 0, which is a prediction whenever there were start latents to prime.
            // A real tick is real for every decode at once (`emit_real` is shared), so the
            // whole batch switches domain together.
            let is_real = cond.is_none();
            // Diagnostic tap (decode 0 only), before `io` is consumed below.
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
                // real io names its own coordinates; only a logits decode needs the chain
                cond.as_ref().filter(|_| !is_real),
                sources_now,
                CleanMode::Generation,
                decodes,
                &config.io,
                config.note_sequence_config.quantization,
                rng,
            );

            // ---- the freeze, now that the actor is known ----
            // The truth overrides the decode wherever it drives the timing: a prediction that
            // opens a stack the grid closes immediately must not stretch the render's
            // timeline, and the grid's own actor is who really moved. Nothing else reads the
            // decoded values there — `last_clean_info` is unreachable while every input is
            // real.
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
            // Next tick's input = this tick's cleaned io; a frozen lane keeps its stored io
            // (exactly the freeze the aligned training grid shows).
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
            // …then pin the three columns a frozen lane cannot carry over. They are properties
            // of the GLOBAL tick, not of the lane tick that was stored: `acting` names whoever is
            // moving now, `change` its slot, the stack bit counts down the shared musical step —
            // and restrike is a one-tick pulse, so an inherited one would re-articulate a note
            // that was struck ticks ago. This is the io side of the same overlay the aligned
            // grid applies when it writes a training tick (`LaneTickOverlay`).
            // `pos_in_musical_step` was set at the top of this tick by whichever timing branch
            // runs, and `0` is exactly "this tick opens a musical step" — which is when a frozen
            // lane's restrike pulse expires.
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

            // …and the committed tick, AFTER the freeze store folds in: a frozen lane's slice
            // is its stored settled tick, which is what the model will actually read next.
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

        // Diagnostic closing note: dangling note-offs + a single common pitch on every
        // channel, so each channel's instrument is audible at a glance.
        for b in 0..decodes {
            smfs.emit_closing_diagnostic(b, config.note_sequence_config.quantization);
        }

        // One file per decode. The trailing `-0` is the song slot within the batch, kept in
        // the name for continuity — `batch_size == 1` above, so it is always 0, and the
        // decode is named by the stem instead.
        for (smf, (_, stem)) in smfs.smfs.into_iter().zip(mode.outputs) {
            smf.save(out_dir.join(format!("{stem}-{i}-0.mid"))).unwrap();
        }
        i += config.batch_size;
    }
    log::info!("finished generation");
}

/// Standalone generation (`--stage ar --inference`): loads the trained model from the
/// artifacts dir and writes generated songs into `<artifacts>/inference/`.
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
            .expect("no trained model found in the artifacts directory");
        log::info!("model loaded");

        let gen_config = GenerationConfig::new(model_config, note_sequence_config, io)
            .with_batch_size(1)
            .with_max_ticks(max_ticks)
            .with_items(items)
            .with_seed(seed);

        let out_dir = app_args.artifacts_path.join("inference");
        // standalone generation has no source song to seed from → free-run from the prime.
        // Both decodes, as the periodic training renders do: the sampled one is the model's
        // actual distribution, the argmax one its mode.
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
