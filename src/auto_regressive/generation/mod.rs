use crate::auto_encoder::clock::cat_clock3;
use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::instruments::InstrumentIndex;
use crate::auto_encoder::note_sequence::{ChannelsNotes, NoteSequenceConfig, SingleTickNotes};
use crate::auto_encoder::train::{MiniEpoch, NotesPatch};
use crate::auto_encoder::{Codebook, Decoder, Encoder, SoftVqVaeConfig, SoftVqVaeModel};
use crate::auto_regressive::{AutoRegressive, AutoRegressiveConfig};
use crate::cli::AppArgs;
use crate::sampling::DecodeSource;
use burn::prelude::*;
use burn_mamba::mamba3::single_ssd::cache;
use burn_mamba::prelude::*;
use core::time::Duration;
use midly::num::*;
use midly::{MidiMessage, TrackEvent, TrackEventKind};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::{HashMap, HashSet};

#[derive(Config, Debug)]
pub struct GenerationConfig {
    pub auto_regressive_model: AutoRegressiveConfig,

    /// Configuration needed by the AutoEncoder.
    pub auto_encoder_model: crate::auto_encoder::SoftVqVaeConfig,

    /// The filename path for the auto-encoder model.
    ///
    /// e.g. `/some/path/auto-encoder-model` (without extension).
    pub outer_auto_encoder_filename_path: String,

    /// The filename path for the auto-regressive model.
    ///
    /// e.g. `/some/path/auto-regressive-model` (without extension).
    pub inner_auto_regressive_filename_path: String,

    /// Mostly about how ticks are normalized in time and quantized.
    ///
    /// Configuration needed by the AutoEncoder.
    pub note_sequence_config: NoteSequenceConfig,

    /// Configuration needed by the AutoEncoder.
    pub outer_io: OuterConfig,

    // TODO: allow parallel generation
    #[config(default = 1)]
    pub batch_size: usize,

    /// Maximum amount of inner-steps (outer-patches) for a single song.
    ///
    /// See [`Self::max_duration`] and [`Self::with_max_duration`] to see or configure this value.
    #[config(default = 32)]
    pub max_steps: usize,

    // TODO: support batch_size (parallel generation)
    /// How many songs to generate. [`Self::batch_size`] doesn't increase the total amount of songs.
    #[config(default = 10)]
    pub items: usize,

    #[config(default = 0)]
    pub seed: u64,
}

impl GenerationConfig {
    /// A song's max duration.
    pub fn max_duration(&self) -> Duration {
        let micros = self.note_sequence_config.duration_per_tick().as_micros()
            * (self.max_steps * self.outer_io.patch_dim) as u128;
        Duration::from_micros(micros as u64)
    }

    /// Adjusts [`Self::max_steps`] to be under `max_duration`.
    pub fn with_max_duration(mut self, max_duration: Duration) -> Self {
        let max_steps = max_duration.as_micros()
            / (self.note_sequence_config.duration_per_tick().as_micros()
                * self.outer_io.patch_dim as u128);
        self.max_steps = max_steps as usize;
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

/// Which timing/feedback protocol [`SmfState::clean_decoded_latents`] runs.
#[derive(Clone, Copy, Debug)]
pub enum CleanMode<'a> {
    /// V1 / AE reconstruction: the caller feeds pre-collapsed settled ticks, timing
    /// advances one quantization per tick, and the transparent null-block
    /// instrument-(re)set protocol applies (see `insert_instrument_change_ticks`).
    Reconstruction,
    /// **V2 AR rollout**: the generated stream still has stacks, so timing is driven
    /// by the decoded **stack bit** (advance one quantization at each new musical
    /// step's first tick; continuation ticks add no duration), the null-block protocol
    /// is skipped, and the re-encoded feedback carries Phase-B held keys + the
    /// per-channel stack bit (matching the aligned training input).
    Generation {
        /// Per `(batch, channel)` frozen flag (`batch_size * 16`): a frozen lane is
        /// settled while another lane still stacks — it emits nothing here (the caller
        /// repeats its stored `z`, and its enc/dec caches are not advanced).
        frozen: &'a [bool],
    },
}

impl CleanMode<'_> {
    fn is_generation(&self) -> bool {
        matches!(self, Self::Generation { .. })
    }

    /// Whether lane `ibatch * 16 + ichannel` is frozen. Reconstruction (and a missing
    /// entry) is never frozen.
    fn frozen(&self, lane: usize) -> bool {
        match self {
            Self::Reconstruction => false,
            Self::Generation { frozen } => frozen.get(lane).copied().unwrap_or(false),
        }
    }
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
    /// (class indices, `0` = rest), carried across the streaming `clean_decoded_latents`
    /// calls. It is the model's OWN decoded layout (not a re-derived one), and is what
    /// pins a sustained key to the finger already holding it — see
    /// [`reconcile_finger_slots`]. The restrike bits are derived off these slots +
    /// `note_off_after` in [`SingleTickNotes::to_tensor`].
    prev_slots: HashMap<(Batch, usize), Vec<usize>>,
    /// Per-batch flag: the previous decoded tick was a fully-null (all-lanes-silent,
    /// no-instrument) tick — the marker that the current tick is the **instrument
    /// tick** of a transparent instrument-(re)set block. Carried across the per-tick
    /// `clean_decoded_latents` / `generation_step` calls. See `insert_instrument_change_ticks`.
    /// V1 path only (the V2 [`CleanMode::Generation`] path drives timing off the stack
    /// bit instead).
    prev_all_null: Vec<bool>,
    /// **V2 generation** per-batch flag: whether any tick has been emitted yet, so the
    /// per-musical-step clock advance (one quantization at each new step's first tick)
    /// skips the very first tick. See the [`CleanMode::Generation`] branch of
    /// `clean_decoded_latents`.
    seen_first: Vec<bool>,
    /// **V2 generation** per-batch: whether the PREVIOUS emitted tick's (look-ahead) global
    /// stack bit said "more coming". The musical-time delta advances at a tick iff this is
    /// `false` (the previous tick settled ⇒ this tick starts a new step).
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
/// [`FingerLayout::Sticky`](crate::auto_encoder::data::FingerLayout::Sticky) on the
/// re-encoded feedback no matter which layout the AE was trained under: the decode
/// collapses fingers to flat keys, so a re-derivation loses the register bands and the
/// across-rest parking that
/// [`assign_moving_hand_fingers`](crate::auto_encoder::note_sequence::assign_moving_hand_fingers)
/// builds. Keeping the decode's own slots is causal by construction and layout-agnostic.
///
/// Inputs: `decoded` = the decode's per-finger classes, `prev` = the previous cleaned
/// tick's slots for this channel, `note_on` = the CLEANED tick's `note_on` multi-hot
/// (class-indexed, `note_on_bins` wide) — cleaning can drop notes (a channel with no
/// instrument emits none), and a dropped key must not keep a finger — and `settled` =
/// this tick's decoded stack bit says no more stack ticks follow.
///
/// **Two fingers on one key is legal mid-stack**: [`expand_lane`] emits exactly that
/// transient on a register re-rank (one change per tick means the arriving finger takes
/// the key a tick before the leaving one gives it up), and the note-on multi-hot folds
/// the pair into the single sounding note. So a collision passes through untouched while
/// `settled` is false, and is resolved only where the grammar forbids it — the settled
/// tick of a stack and every single-change tick. There the newcomer is **released**
/// (left resting) rather than the key being dropped: the note keeps sounding on the
/// finger that already held it, which is the recoverable outcome.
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

/// One tick's four decoded heads, collapsed to host-side discrete events by
/// [`decode_tick_heads`].
struct TickHeads {
    /// Key-aligned per-channel note-on multi-hot, `[16 * note_on_bins]` (class 0 = the
    /// unused rest slot).
    notes_on: Vec<bool>,
    /// Key-aligned per-channel restrike multi-hot, same layout as `notes_on`.
    restrike: Vec<bool>,
    /// Per-channel decoded instrument class, `[16]` (`0` = none).
    instr: Vec<usize>,
    /// Per-channel decoded stack bit, `[16]`; only meaningful under
    /// [`CleanMode::Generation`] (drives timing + the re-encoded feedback feature).
    stack_bits: Vec<bool>,
    /// The decode's own per-finger slot assignment, `[16 * note_on_fingers]` (class
    /// indices, `0` = rest) — the finger identity that `notes_on`/`restrike` collapse
    /// away, kept so the re-encoded feedback can reproduce the model's layout instead of
    /// re-deriving one (see [`reconcile_finger_slots`]).
    slots: Vec<usize>,
}

/// Decode one batch element's single tick `[16, 1, io_dim]` into discrete events.
///
/// Samples each note-on finger to a key and its restrike bit together, collapsing both
/// to flat per-channel multi-hots (`16 * note_on_bins`) that stay key-aligned, so the
/// MIDI-emission logic stays key-indexed. All heads of the tick are decoded in ONE
/// device sync: the raw note-on + restrike reads, the (conditionally softmaxed)
/// instrument read and the sigmoided stack head are batched into a single
/// [`burn::tensor::Transaction`], then each runs its host-side collapse/pick. The
/// note-on (gate×key split) and restrike heads are decoded from RAW logits inside
/// [`collapse_on_and_restrike_host`](crate::sampling::fingers::collapse_on_and_restrike_host)
/// (gate σ-threshold/Bernoulli + key argmax/softmax-draw, restrike
/// σ-threshold/Bernoulli), so they pass through un-activated regardless of `source`.
/// Only the instrument head is softmaxed here (its sampled draw needs probabilities;
/// skipped on real io — see [`DecodeSource::applies_instrument_softmax`]).
fn decode_tick_heads(
    single_batch_decoded_tick: Tensor<3>,
    outer_io: &OuterConfig,
    source: DecodeSource,
    rng: &mut ChaCha8Rng,
) -> TickHeads {
    let [
        channels_notes_on,
        channels_restrike,
        channels_instruments,
        channels_stack,
    ] = outer_io.split(single_batch_decoded_tick);
    assert_eq!([16, 1, outer_io.note_on_width()], channels_notes_on.dims());
    assert_eq!([16, 1, outer_io.restrike_width()], channels_restrike.dims());
    assert_eq!(
        [16, 1, outer_io.instrument_bins],
        channels_instruments.dims()
    );

    let on_p = channels_notes_on.reshape([16 * outer_io.note_on_fingers, outer_io.note_on_bins]);
    let restrike_p = channels_restrike.reshape([16 * outer_io.note_on_fingers]);
    let instr_p = channels_instruments.reshape([16, outer_io.instrument_bins]);
    let instr_p = if source.applies_instrument_softmax() {
        burn::tensor::activation::softmax(instr_p, 1)
    } else {
        instr_p
    };
    // per-channel stack bit (sigmoid of the 1-wide head); only meaningful in the
    // generation path (drives timing + the re-encoded feedback feature).
    let stack_p = burn::tensor::activation::sigmoid(channels_stack.reshape([16]));
    assert!(
        !on_p.device().is_autodiff(),
        "uses into_data, autodiff device is not allowed"
    );
    let [d_on, d_restrike, d_instr, d_stack]: [burn::tensor::TensorData; 4] =
        burn::tensor::Transaction::default()
            .register(on_p)
            .register(restrike_p)
            .register(instr_p)
            .register(stack_p)
            .execute()
            .try_into()
            .expect("transaction returned the wrong number of tensors");
    let on_flat = d_on.to_vec::<f32>().unwrap();
    let restrike_flat = d_restrike.to_vec::<f32>().unwrap();
    let instr_flat = d_instr.to_vec::<f32>().unwrap();
    // per-channel stack bit, STRICT `> 0.5`: the teacher-forced seed feeds real 0/1
    // io, where a settled tick's stack value is exactly 0 → σ(0) = 0.5 and must decode
    // as "settled" (a `≥` froze the clock for the whole seed — no time advance, all
    // notes piling onto one step).
    let stack_bits: Vec<bool> = d_stack
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|&v| v > 0.5)
        .collect();
    let (notes_on, restrike, slots) = crate::sampling::fingers::collapse_on_and_restrike_host(
        &on_flat,
        &restrike_flat,
        16,
        outer_io.note_on_fingers,
        outer_io.note_on_bins,
        source,
        rng,
    );
    let instr = crate::sampling::categorical::multinomial_pick_host(
        &instr_flat,
        16,
        outer_io.instrument_bins,
        source.is_greedy(),
        rng,
    );
    TickHeads {
        notes_on,
        restrike,
        instr,
        stack_bits,
        slots,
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
        let tempo = (60_000_000. / config.tempo_bpm as f64).round() as u32;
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
    /// step after the last event, `key` sounds on every channel for `hold_steps`
    /// musical steps, with whatever instrument each channel has established (unset =
    /// default piano; channel 9 = the GM percussion that key maps to). Channels whose
    /// `key` is currently sounding are skipped — the marker must never note-off a
    /// model-held note or perturb `active_notes` tracking mid-rollout. See
    /// [`MARKER_KEY_START`]/[`MARKER_KEY_SWITCH`]/[`MARKER_KEY_END`].
    pub fn emit_marker_note(
        &mut self,
        ibatch: usize,
        quantization: usize,
        key: u8,
        hold_steps: usize,
    ) {
        let vel = u7::new(64);
        let key = u7::new(key);
        let channels: Vec<u4> = (0..16u8)
            .map(u4::new)
            .filter(|&ch| !self.active_notes.contains(&(ibatch, ch, key)))
            .collect();
        // one step after the last event, the marker on all (free) channels…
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
        self.inc_delta(ibatch, (hold_steps * quantization) as f64);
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

    /// Close a rollout: end any still-sounding notes (one step after the last event),
    /// then play the **end-of-song marker** ([`MARKER_KEY_END`], middle C, 4 steps) on
    /// every channel — one shared pitch makes each channel's instrument audible at a
    /// glance.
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
    /// [`Self::clean_decoded_latents`]: instrument lock / initial set, note
    /// on/off/restrike MIDI emission, the finger-slot re-encode assignment, and
    /// (under [`CleanMode::Generation`]) the Phase-B held-keys + stack-bit feedback.
    /// `notes_on`/`restrike` are the channel's key-aligned multi-hot slices
    /// (`note_on_bins` wide), `decoded_slots` its `note_on_fingers`-wide decoded slot
    /// assignment, `instr` its decoded instrument class, and `note_clean` the cleaned
    /// tick being built for the re-encode.
    fn emit_channel_tick(
        &mut self,
        ibatch: usize,
        ichannel: usize,
        notes_on: &[bool],
        restrike: &[bool],
        decoded_slots: &[usize],
        instr: usize,
        stack_bit: bool,
        note_clean: &mut SingleTickNotes,
        mode: CleanMode<'_>,
        outer_io: &OuterConfig,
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
        let instr = if held.is_some() {
            held
        } else {
            resolve_decoded_instrument(instr, ichannel)
        };
        let previous = self.active_instruments.insert(instr_key, instr).flatten();
        // The re-encoded feedback carries the (held) instrument on EVERY tick,
        // matching the training representation where the instrument is set on
        // every tick — so the AR's next input isn't ambiguous about a channel's
        // current instrument.
        note_clean.set_instrument(instr);
        if previous != instr {
            // only an initial set (None -> Some) reaches here (jumps are locked
            // out above); emit its program change.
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
            for (key, note_on) in notes_on.into_iter().skip(1).enumerate() {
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
        // model trained under whatever `OuterConfig::finger_layout` says), with
        // sustained keys pinned to the finger already holding them — see
        // [`reconcile_finger_slots`]. The slots are read by `to_tensor` (which derives
        // the restrike bits off them + `note_off_after`); MIDI emission above is
        // finger-agnostic, so it is unaffected. No-op effect for the discarded
        // reconstruction output; matters for the generation rollout, whose re-encode
        // feeds the next AR step.
        {
            let fingers = outer_io.note_on_fingers;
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
        // reproduces its held state ≈ repeat-z — no explicit freeze needed).
        if mode.is_generation() {
            let fingers = outer_io.note_on_fingers;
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
    /// decode the four heads to discrete events ([`decode_tick_heads`], with `source`
    /// selecting the logits/real-io domain and greedy/sampled collapse), run the
    /// timing + null-block protocol selected by `mode` ([`CleanMode`]), then clean +
    /// emit each channel ([`Self::emit_channel_tick`]) and re-encode the cleaned
    /// ticks back to a tensor.
    ///
    /// # Shapes
    ///   - Input decoded_latents: [[`GenerationConfig::batch_size`] * 16, [`OuterConfig::patch_dim`], [`OuterConfig::io_dim`]].
    ///   - Output decoded_latents_clean: [[`GenerationConfig::batch_size`] * 16, [`OuterConfig::patch_dim`], [`OuterConfig::io_dim`]].
    pub fn clean_decoded_latents(
        &mut self,
        decoded_latents: Tensor<3>,
        source: DecodeSource,
        mode: CleanMode<'_>,
        batch_size: usize,
        outer_io: &OuterConfig,
        quantization: usize,
        rng: &mut ChaCha8Rng,
    ) -> Tensor<3> {
        // sequence length is read from the tensor: `patch_dim` for AE
        // reconstruction, `1` for the per-tick generation rollout.
        let [_, seq, _io] = decoded_latents.dims();
        assert_eq!(
            [batch_size * 16, seq, outer_io.io_dim()],
            decoded_latents.dims()
        );
        let device = decoded_latents.device();

        // decoded_clean represents what is actually emitted as MIDI events.
        //
        // this represents a "clean" decode, with heuristics avoiding "bad" states.
        // e.g. a note-off event for a key that wasn't active should be ignored.
        //
        // the clean version is later re-encoded to be used as the actual latent for the next prediction.
        let mut decoded_clean = vec![
            MiniEpoch::from_single_notes_patch(NotesPatch::new(vec![
                SingleTickNotes::new(outer_io);
                seq
            ]));
            batch_size
        ];

        // loop over the tick sequence
        let decoded_ticks = decoded_latents.chunk(seq, 1);
        for (itick, decoded_tick) in decoded_ticks.into_iter().enumerate() {
            // batch_size=1, sequence=1
            assert_eq!([batch_size * 16, 1, outer_io.io_dim()], decoded_tick.dims());

            // Per-batch: whether this tick belongs to a transparent instrument-(re)set
            // block (the all-lanes-null tick or the instrument tick after it). Such
            // ticks add no duration, so their clock advance below is skipped.
            let mut transparent = vec![false; batch_size];

            // loop over the batch sequence
            let batch_decoded_tick = decoded_tick.chunk(batch_size, 0);
            for (ibatch, single_batch_decoded_tick) in batch_decoded_tick.into_iter().enumerate() {
                assert_eq!([16, 1, outer_io.io_dim()], single_batch_decoded_tick.dims());
                // decode all four heads of this tick to host-side discrete events in
                // ONE device sync; the locals keep the historical `channels_*` names
                // the protocol/emission logic below is written against.
                let TickHeads {
                    notes_on: channels_notes_on,
                    restrike: channels_restrike,
                    instr: channels_instr,
                    stack_bits: channels_stack_bit,
                    slots: channels_slots,
                } = decode_tick_heads(single_batch_decoded_tick, outer_io, source, rng);

                // Per-channel "null" = no note-on and no instrument: the building block
                // of the transparent instrument-(re)set protocol and of the robustness
                // heuristics below for imperfect (decoded) data. (Restrike is a subset of
                // note-on, so it adds nothing to the null test.)
                let is_null: Vec<bool> = (0..16)
                    .map(|c| {
                        let on = &channels_notes_on
                            [c * outer_io.note_on_bins..(c + 1) * outer_io.note_on_bins];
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
                    // this tick's global "more coming" = any NON-frozen lane still stacking;
                    // stored for the next tick's advance decision (set after the channel loop).
                    let more =
                        (0..16).any(|c| !mode.frozen(ibatch * 16 + c) && channels_stack_bit[c]);
                    self.prev_more[ibatch] = more;
                }

                // The tick right after a (forced) all-null tick is the INSTRUMENT TICK of
                // the block — the one place an instrument may (re)set. Force no notes
                // (held notes survive), take each channel's decoded instrument (holding
                // the current one if it decoded null, so an instrument is never lost),
                // emit the program changes, and add no duration. See `insert_instrument_change_ticks`.
                if core::mem::take(&mut self.prev_all_null[ibatch]) {
                    transparent[ibatch] = true;
                    for ichannel in 0..16 {
                        let note_clean =
                            &mut decoded_clean[ibatch].channels[ichannel][0].patch[itick];
                        let instr_key = (ibatch, u4::new(ichannel as u8));
                        let held = self.active_instruments.get(&instr_key).copied().flatten();
                        // hold the current instrument on a null / invalid (ignored) decode
                        // so an instrument is never lost, else take the (possibly upgraded)
                        // decoded one.
                        let instr =
                            resolve_decoded_instrument(channels_instr[ichannel], ichannel).or(held);
                        note_clean.set_instrument(instr);
                        let previous = self.active_instruments.insert(instr_key, instr).flatten();
                        if previous != instr {
                            if let Some(instr) = instr {
                                let message = MidiMessage::ProgramChange {
                                    program: instr
                                        .non_drum_program()
                                        .or(instr.drum_program())
                                        .unwrap(),
                                };
                                self.push_midi(ibatch, u4::new(ichannel as u8), message);
                            }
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
                    for c in 0..16 {
                        let key = (ibatch, u4::new(c as u8));
                        if self
                            .active_instruments
                            .get(&key)
                            .copied()
                            .flatten()
                            .is_some()
                        {
                            instrumented += 1;
                            if is_null[c] {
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

                // loop over the channel sequence
                for (ichannel, (((notes_on, restrike), decoded_slots), instr)) in channels_notes_on
                    .chunks_exact(outer_io.note_on_bins)
                    .zip(channels_restrike.chunks_exact(outer_io.note_on_bins))
                    .zip(channels_slots.chunks_exact(outer_io.note_on_fingers))
                    .zip(channels_instr.into_iter())
                    .enumerate()
                {
                    assert_eq!(outer_io.note_on_bins, notes_on.len());
                    assert_eq!(outer_io.note_on_bins, restrike.len());
                    assert_eq!(outer_io.note_on_fingers, decoded_slots.len());
                    // V2 generation: a frozen lane is settled (nothing new) while another
                    // lane stacks — it emits nothing and the caller repeats its stored `z`,
                    // so skip its emission + re-encode entirely.
                    if mode.frozen(ibatch * 16 + ichannel) {
                        continue;
                    }
                    // TODO: consider optimizing the layout to [itick][ibatch][ichannel]
                    let note_clean = &mut decoded_clean[ibatch].channels[ichannel][0].patch[itick];
                    self.emit_channel_tick(
                        ibatch,
                        ichannel,
                        notes_on,
                        restrike,
                        decoded_slots,
                        instr,
                        channels_stack_bit[ichannel],
                        note_clean,
                        mode,
                        outer_io,
                    );
                } // channel loop
            } // batch loop

            // V1 (recon / non-generation) timing: advance the tick clock AFTER emitting
            // this tick's events (matching `ChannelsNotes::to_smf`) — an event carries the
            // delta accumulated from *previous* ticks, so the first tick lands at time 0.
            // The V2 `CleanMode::Generation` path already advanced the clock BEFORE
            // emitting (per the stack bit), so it is excluded here.
            if !mode.is_generation() {
                for ibatch in 0..batch_size {
                    // transparent block ticks (null / instrument) add no duration.
                    if !transparent[ibatch] {
                        let () = self.inc_delta(ibatch, quantization as f64);
                    }
                }
            }
        } // tick loop

        // the decoded_clean is in sync with actual emitted MIDI events.
        // it needs to be mapped back to tensors to be later used as the last prediction
        //
        //
        // it needs to be re-encoded to be used as the actual prediction
        //
        // refresher:
        // decoded chunk shape: [config.batch_size * 16, config.outer_io.patch_dim, config.outer_io.io_dim()]
        // pre-encode chunk has the same shape as above
        let decoded_clean: Vec<Tensor<3>> = decoded_clean
            .into_iter()
            .map(|dc| {
                // [16, seq, io]; built directly (single_patch_to_tensor hard-codes
                // the patch_dim length, which need not equal `seq` here).
                let channels: Vec<Tensor<2>> = (0..16)
                    .map(|ch| dc.channels[ch][0].to_tensor(outer_io, &device))
                    .collect();
                Tensor::stack::<3>(channels, 0)
            })
            .collect();
        let decoded_clean = Tensor::stack::<4>(decoded_clean, 0);
        assert_eq!(
            [batch_size, 16, seq, outer_io.io_dim()],
            decoded_clean.dims()
        );
        let decoded_clean = decoded_clean.reshape([batch_size * 16, seq, outer_io.io_dim()]);

        decoded_clean
    }
}

/// Build the V2 teacher-forcing **seed** for a rollout: the leading `n_ticks` of the seed
/// song's globally-aligned grid, as `[16, 1, io_dim]` per global tick (the AR INPUT
/// sequence). Each lane is stack-expanded (as training), then the 16 ragged lanes are
/// aligned onto the shared grid (step `s` spans `D(s)=maxᵢ cᵢ(s)`; a lane serializes its
/// `cᵢ` changes then repeats its settled expanded tick). The leading ticks are the
/// instrument-establishment + opening so the AR is primed exactly as it was trained.
pub fn build_aligned_seed_patches(
    seed_song: &ChannelsNotes,
    outer_io: &OuterConfig,
    n_ticks: usize,
    device: &Device,
) -> Vec<Tensor<3>> {
    use crate::auto_encoder::note_sequence::expand_lane;
    let expanded: Vec<Vec<SingleTickNotes>> = (0..16)
        .map(|c| expand_lane(&seed_song.channels[c].notes, outer_io))
        .collect();
    // segment each lane into musical steps (look-ahead stack bit: a run of "more coming"
    // ticks terminated by the settled/last tick with bit=0; a normal tick is a 1-tick step).
    let seg = |e: &[SingleTickNotes]| -> Vec<(usize, usize)> {
        let mut steps = Vec::new();
        let mut i = 0;
        while i < e.len() {
            let s = i;
            while i < e.len() && e[i].stack_bit {
                i += 1;
            }
            if i < e.len() {
                i += 1; // the settled (bit=0) tick that ends the step
            }
            steps.push((s, i - s));
        }
        steps
    };
    let steps: Vec<Vec<(usize, usize)>> = expanded.iter().map(|e| seg(e)).collect();
    let n_steps = steps.first().map(|s| s.len()).unwrap_or(0);
    let mut patches: Vec<Tensor<3>> = Vec::with_capacity(n_ticks);
    'outer: for s in 0..n_steps {
        let d = (0..16).map(|c| steps[c][s].1).max().unwrap_or(1).max(1);
        for dd in 0..d {
            if patches.len() >= n_ticks {
                break 'outer;
            }
            let chans: Vec<Tensor<2>> = (0..16)
                .map(|c| {
                    let (start, len) = steps[c][s];
                    let local = if dd < len {
                        start + dd
                    } else {
                        start + len - 1
                    };
                    expanded[c][local]
                        .to_tensor(device, outer_io)
                        .reshape([1, outer_io.io_dim()])
                })
                .collect();
            patches.push(Tensor::stack::<3>(chans, 0)); // [16, 1, io]
        }
    }
    patches
}

/// Roll out the auto-regressive model into `config.items` songs and write each as
/// `.mid` into `out_dir`. Reusable both by standalone generation ([`generate`])
/// and by the periodic samples emitted during auto-regressive training.
///
/// All models must live on `device` (`batch_size = 1`).
pub fn generate_songs(
    encoder_model: &Encoder,
    codebook_model: &Codebook,
    decoder_model: &Decoder,
    auto_regressive_model: &AutoRegressive,
    config: &GenerationConfig,
    device: &Device,
    // Real-tick prefix to teacher-force at the start of each rollout, as the AR
    // INPUT sequence `[null, instrument, song0, …]` (each `[batch*16, 1, io_dim]`).
    // Primes the AR with real context (instrument + opening) before free-running, so
    // the rollout doesn't sit in the silence fixed-point. Empty = free-run from null.
    seed_patches: &[Tensor<3>],
    out_dir: &std::path::Path,
    rng: &mut ChaCha8Rng,
) {
    std::fs::create_dir_all(out_dir).ok();

    let mut index = 0;
    let mut indexes = vec![0; config.auto_regressive_model.n_layer];

    log::info!("starting generation for {} songs", config.items);
    let mut i = 0;
    loop {
        if i >= config.items {
            break;
        }
        log::info!("generating songs {i}-{}", i + config.batch_size);
        assert_eq!(config.batch_size, 1, "only batch_size=1 allowed for now");

        // prepare cache (once per song batch)
        let mut caches: Mamba3Caches = cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
            config.auto_regressive_model.n_layer,
            config.batch_size,
            config.auto_encoder_model.encoder.mamba_block.clone(),
        )
        .init(device)
        .into();
        let mut encoder_caches: Mamba3Caches =
            cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
                config.auto_encoder_model.encoder.n_layer,
                16,
                config.auto_encoder_model.encoder.mamba_block.clone(),
            )
            .init(device)
            .into();
        let mut decoder_caches: Mamba3Caches =
            cache::Mamba3SingleSsdCachesConfig::new_from_block_config(
                config.auto_encoder_model.decoder.n_layer,
                16,
                config.auto_encoder_model.decoder.mamba_block.clone(),
            )
            .init(device)
            .into();

        // prepare smfs (once per song batch)
        let mut smfs = SmfState::new(config.batch_size, &config.note_sequence_config);
        // Diagnostic phase markers (MIDI-only): song START here (C3); the teacher→
        // free-run SWITCH inside the loop (C5); END-of-song via
        // `emit_closing_diagnostic` before saving (C4). Distinct octaves of C so the
        // phases stay identifiable even if they blend.
        for b in 0..config.batch_size {
            smfs.emit_marker_note(
                b,
                config.note_sequence_config.quantization,
                MARKER_KEY_START,
                2,
            );
        }

        // ===== V2 z-space rollout (batch_size == 1) =====
        // Per-tick 6-step flow: (1) AR(clean_z)→dirty_z; (2) peek-decode dirty_z (state
        // discarded); (3) clean+emit; (4) encode clean-info→clean_z (advances); (5) real-
        // decode clean_z (advances); feed clean_z back to (1). A FROZEN lane (settled while
        // another lane still stacks) re-feeds its stored clean_z and its enc/dec caches are
        // NOT advanced (`clone_caches`+`blend_caches` revert its slice). Clock/freeze read
        // `smfs.prev_more`/`seen_first` (both maintained inside `clean_decoded_latents`).
        let latent = config.outer_io.latent_dim;
        let io_dim = config.outer_io.io_dim();
        let k = config.auto_regressive_model.inner_io.codebook_size;
        let ae_clock_cfg = config.auto_encoder_model.common.clock.clone();
        let ar_clock_cfg = config.auto_regressive_model.clock.clone();
        let seed_len = seed_patches.len();
        let null_io: Tensor<3> = SingleTickNotes::new(&config.outer_io)
            .to_tensor(device, &config.outer_io)
            .reshape([1, 1, io_dim])
            .expand([16, 1, io_dim]);

        let mut clean_z: Tensor<2> = Tensor::zeros([16, latent], device); // AR input (per lane)
        let mut last_clean_z: Tensor<2> = Tensor::zeros([16, latent], device); // frozen repeat
        // Prev-tick conditioning (see `CommonConfig::prev_tick`): the previous CLEANED
        // io tick per lane, fed as `prev` to every AE call this tick (peek-decode,
        // re-encode, real-decode) — matching training's teacher-forced shift by
        // construction (the cleaned tick is real 0/1 io). Init zeros = the "before
        // first tick" convention; freeze-blended like `last_clean_z` so a frozen lane's
        // prev stays pinned at its settled tick.
        let prev_tick_on = config.auto_encoder_model.common.prev_tick;
        let mut last_clean_info: Tensor<3> = Tensor::zeros([16, 1, io_dim], device);
        let mut settled = vec![false; 16];
        let mut ae_pos = 0usize; // musical-step clock
        // Stack-runaway guard: by data construction a lane's step serializes at most one
        // instrument change + one change per finger, so a step never spans more than
        // `1 + note_on_fingers` ticks. A free-run that keeps sampling stack bit 1 would
        // otherwise never settle — nothing renders and the clock stays frozen for the
        // rest of the rollout. At the cap the stack column is forced to "settled" for
        // ALL lanes, ending the step together (lanes that settled earlier are already
        // frozen by the per-lane freeze).
        let max_stack_ticks = 1 + config.outer_io.note_on_fingers;
        let mut pos_in_step = 0usize;

        // t=0 is the initial input tick (no AR step); t≥1 feeds clean_z_{t-1} to the AR.
        // Seed ticks (t < seed_len) are teacher-forced (real io, greedy); then the AR
        // free-runs for `max_steps` ticks. Empty seed → t=0 is a null tick, pure free-run.
        let total = seed_len + config.max_steps * config.outer_io.patch_dim;
        for t in 0..total {
            // Teacher→free-run SWITCH marker: emitted between the last teacher-forced
            // tick's events and the first free-run tick's (pure MIDI — no decode or
            // clock state is touched; channels currently sounding C5 are skipped).
            if t == seed_len && t > 0 {
                for b in 0..config.batch_size {
                    smfs.emit_marker_note(
                        b,
                        config.note_sequence_config.quantization,
                        MARKER_KEY_SWITCH,
                        2,
                    );
                }
            }
            // ---- clock + freeze for tick t (from the previous tick's `prev_more`) ----
            let new_step = !smfs.prev_more[0];
            if new_step {
                for s in settled.iter_mut() {
                    *s = false;
                }
                pos_in_step = 0;
            } else {
                pos_in_step += 1;
            }
            if smfs.seen_first[0] && new_step {
                ae_pos += 1;
            }
            // The AR consumes tick t-1's `clean_z` to predict tick t. Training is
            // **output-aligned** (each input tick is paired with its TARGET tick's clock),
            // so the AR clock here is tick t's musical-step index — the SAME position the
            // AE clock uses for the tick being produced (`ae_pos` AFTER this tick's advance).
            let ar_clock_pos = ae_pos;
            let frozen: Vec<bool> = (0..16).map(|l| smfs.prev_more[0] && settled[l]).collect();
            let keep_old = Tensor::<1>::from_floats(
                frozen
                    .iter()
                    .map(|&b| if b { 1.0f32 } else { 0.0 })
                    .collect::<Vec<_>>()
                    .as_slice(),
                device,
            );
            let mask2 = keep_old.clone().reshape([16, 1]); // [16,1] broadcast over latent
            let ae_clock: Option<Tensor<3>> = ae_clock_cfg.enabled.then(|| {
                crate::auto_encoder::clock::clock_signals(&ae_clock_cfg.periods, &[ae_pos], device)
                    .repeat_dim(0, 16)
            });

            // ---- AR predict (t≥1) + this tick's io ----
            let io: Tensor<3> = if t == 0 {
                seed_patches
                    .first()
                    .cloned()
                    .unwrap_or_else(|| null_io.clone())
            } else {
                let ar_in = clean_z.clone().reshape([config.batch_size, 16 * latent]);
                // AR positional clock (when enabled), output-aligned to the tick being
                // predicted (see `ar_clock_pos` above). `[1, len=1, 2K]` → `[1, 2K]`.
                let ar_clock: Option<Tensor<2>> = ar_clock_cfg.enabled.then(|| {
                    crate::auto_encoder::clock::clock_signals(
                        &ar_clock_cfg.periods,
                        &[ar_clock_pos],
                        device,
                    )
                    .reshape([config.batch_size, ar_clock_cfg.dim()])
                });
                let (early, caches_) =
                    auto_regressive_model.step(ar_in, ar_clock, caches, &mut index, &mut indexes);
                caches = caches_;
                if t < seed_len {
                    seed_patches[t].clone() // teacher-forced (AR prediction ignored)
                } else {
                    // dequantize the predicted per-lane code → dirty z; PEEK-decode it on a
                    // clone of the decoder cache (its advanced state is discarded).
                    let probs = burn::tensor::activation::softmax(early.reshape([16, 1, k]), 2);
                    let dirty_z = codebook_model.dequantize(probs); // [16, 1, latent]
                    let (dirty_info, _discard, _gate_means) = decoder_model.forward_with_caches(
                        cat_clock3(dirty_z, &ae_clock),
                        prev_tick_on.then(|| last_clean_info.clone()),
                        crate::utils::cache::clone_caches(&decoder_caches),
                    );
                    dirty_info
                }
            };

            // stack-runaway guard (free-run only — the teacher-forced seed respects the
            // cap by construction): the cap-th tick of a step must settle, so overwrite
            // the decoded stack column (a logit here) with a hard "no more coming".
            let io = if t >= seed_len && pos_in_step + 1 >= max_stack_ticks {
                let forced = io.clone().narrow(2, io_dim - 1, 1).zeros_like() - 30.0;
                Tensor::cat(vec![io.narrow(2, 0, io_dim - 1), forced], 2)
            } else {
                io
            };

            // ---- 3. clean + emit (frozen lanes skipped) ----
            // teacher-forced seed ticks (and the t=0 null tick of a seedless run) are
            // REAL 0/1 io, reproduced exactly (greedy); free-run ticks are decoder
            // logits, sampled.
            let source = if t < seed_len.max(1) {
                DecodeSource::RealIo
            } else {
                DecodeSource::Sampled
            };
            let clean_info = smfs.clean_decoded_latents(
                io,
                source,
                CleanMode::Generation { frozen: &frozen },
                config.batch_size,
                &config.outer_io,
                config.note_sequence_config.quantization,
                rng,
            );

            // ---- 4. encode clean-info → clean-z (encoder advances; revert frozen) ----
            let enc_saved = crate::utils::cache::clone_caches(&encoder_caches);
            let (z_hat, enc_new) = encoder_model.forward_with_caches(
                cat_clock3(clean_info.clone(), &ae_clock),
                prev_tick_on.then(|| last_clean_info.clone()),
                encoder_caches,
            );
            let (_p, clean_z3) = codebook_model.forward(z_hat); // [16, 1, latent]
            encoder_caches =
                crate::utils::cache::blend_caches(enc_new, enc_saved, keep_old.clone());
            let decoded_z = clean_z3.reshape([16, latent]);
            // frozen lanes repeat their stored clean-z; others take the fresh one.
            let clean_z_new =
                last_clean_z.clone() * mask2.clone() + decoded_z * (mask2.clone().neg() + 1.);

            // ---- 5. real-decode clean-z (decoder advances; revert frozen) ----
            let dec_saved = crate::utils::cache::clone_caches(&decoder_caches);
            let (_d, dec_new, _gate_means) = decoder_model.forward_with_caches(
                cat_clock3(clean_z_new.clone().reshape([16, 1, latent]), &ae_clock),
                prev_tick_on.then(|| last_clean_info.clone()),
                decoder_caches,
            );
            decoder_caches =
                crate::utils::cache::blend_caches(dec_new, dec_saved, keep_old.clone());

            // ---- settled + freeze-store update (non-frozen lanes) ----
            // a lane emitting stack bit 0 ("no more coming") has settled for this step.
            let stack_col = clean_info
                .clone()
                .narrow(2, io_dim - 1, 1)
                .reshape([16])
                .into_data()
                .iter::<f32>()
                .collect::<Vec<_>>();
            for l in 0..16 {
                if !frozen[l] && stack_col[l] < 0.5 {
                    settled[l] = true;
                }
            }
            // Next tick's prev = this tick's cleaned io (frozen lanes keep their
            // stored settled tick, same blend as `last_clean_z`).
            let mask3 = keep_old.clone().reshape([16, 1, 1]);
            last_clean_info =
                last_clean_info.clone() * mask3.clone() + clean_info.clone() * (mask3.neg() + 1.);
            last_clean_z =
                last_clean_z.clone() * mask2.clone() + clean_z_new.clone() * (mask2.neg() + 1.);
            clean_z = clean_z_new;
        }

        // Diagnostic closing note: dangling note-offs + a single common pitch on every
        // channel, so each channel's instrument is audible at a glance.
        for b in 0..config.batch_size {
            smfs.emit_closing_diagnostic(b, config.note_sequence_config.quantization);
        }

        for (s, smf) in smfs.smfs.into_iter().enumerate() {
            smf.save(out_dir.join(format!("generation-{i}-{s}.mid")))
                .unwrap();
        }
        i += config.batch_size;
    }
    log::info!("finished generation");
}

/// Standalone auto-regressive generation (`--stage ar --inference`): loads the
/// trained AR model (artifacts dir) and the trained auto-encoder
/// (`--ae-artifacts-path`), then writes generated songs into
/// `<artifacts>/inference/`.
pub async fn generate(
    model_config: AutoRegressiveConfig,
    note_sequence_config: NoteSequenceConfig,
    outer_io: OuterConfig,
    mut device: Device,
    app_args: &AppArgs,
    max_steps: usize,
    items: usize,
    seed: u64,
) -> crate::Result<()> {
    crate::utils::device::configure_dtype(&mut device);
    device.seed(seed);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let ae_config: SoftVqVaeConfig = app_args
        .load_ae_model_config::<SoftVqVaeConfig>()
        .expect("no auto-encoder ae-model_config.json found in the AE artifacts directory");

    let () = tokio::task::block_in_place(move || {
        let ae_model: SoftVqVaeModel = app_args
            .load_ae_model(&ae_config, &device)
            .expect("no trained auto-encoder model found in the AE artifacts directory");
        log::info!("auto-encoder model loaded");
        let mut auto_regressive_model: AutoRegressive = app_args
            .load_model(&model_config, &device)
            .expect("no trained auto-regressive model found in the artifacts directory");
        // Re-apply the frozen ties against the loaded AE, mirroring training
        // (`train/trainer.rs`): the codebook tie and copy-β are frozen params, so the
        // load restores them from the record — but re-sourcing here re-derives them from
        // THIS AE, so standalone generation can't silently run stale frozen params
        // against a different/continued AE (the same train/gen-divergence class as the
        // AR clock). Idempotent: the AE is fixed, so this is a no-op when they matched.
        if model_config.tie_code_unembed {
            auto_regressive_model =
                auto_regressive_model.tie_code_unembed(ae_model.codebook.codebook.val());
        }
        if model_config.prev_copy {
            auto_regressive_model =
                auto_regressive_model.source_copy_scale(ae_model.codebook.tau_logit.val());
        }
        log::info!("auto-regressive model loaded");

        let gen_config = GenerationConfig::new(
            model_config,
            ae_config,
            String::new(),
            String::new(),
            note_sequence_config,
            outer_io,
        )
        .with_batch_size(1)
        .with_max_steps(max_steps)
        .with_items(items)
        .with_seed(seed);

        let out_dir = app_args.artifacts_path.join("inference");
        // standalone generation has no source song to seed from → free-run from null.
        generate_songs(
            &ae_model.encoder,
            &ae_model.codebook,
            &ae_model.decoder,
            &auto_regressive_model,
            &gen_config,
            &device,
            &[],
            &out_dir,
            &mut rng,
        );
    });

    Ok(())
}

#[cfg(test)]
mod tests;
