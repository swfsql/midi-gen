use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::instruments::InstrumentIndex;
use crate::auto_encoder::note_sequence::{ChannelsNotes, NoteSequenceConfig, SingleTickNotes};
use crate::auto_encoder::train::{MiniEpoch, NotesPatch};
use crate::auto_encoder::clock::{ClockCursor, cat_clock3};
use crate::auto_encoder::{Codebook, Decoder, Encoder, SoftVqVaeConfig, SoftVqVaeModel};
use crate::auto_regressive::{AutoRegressive, AutoRegressiveConfig};
use crate::cli::AppArgs;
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

pub struct SmfState<'a> {
    /// Shape: [[`GenerationConfig::batch_size`]].
    pub smfs: Vec<midly::Smf<'a>>,
    pub active_notes: HashSet<(Batch, Channel, Key)>,
    pub active_instruments: HashMap<(Batch, Channel), Option<InstrumentIndex>>,
    /// Shape: [[`GenerationConfig::batch_size`]].
    ///
    /// See [`Self::inc_delta`] and [`Self::get_and_reset_delta`].
    delta_acc: Vec<usize>,
    /// Per-`(batch, channel)` previous-tick sticky **note-on** finger assignment (class
    /// indices, `0` = rest), carried across the streaming `clean_decoded_latents` calls
    /// so the re-encoded feedback lays fingers out the way the model was trained (sticky
    /// is the only supported layout). The restrike bits are derived off these slots +
    /// `note_off_after` in [`SingleTickNotes::to_tensor`]. See
    /// [`SingleTickNotes::assign_sticky_fingers_streaming`].
    sticky_on: HashMap<(Batch, usize), Vec<usize>>,
    /// Per-batch flag: the previous decoded tick was a fully-null (all-lanes-silent,
    /// no-instrument) tick — the marker that the current tick is the **instrument
    /// tick** of a transparent instrument-(re)set block. Carried across the per-tick
    /// `clean_decoded_latents` / `generation_step` calls. See `insert_instrument_change_ticks`.
    /// V1 path only (the V2 `generation` path drives timing off the stack bit instead).
    prev_all_null: Vec<bool>,
    /// **V2 generation** per-batch flag: whether any tick has been emitted yet, so the
    /// per-musical-step clock advance (one quantization at each new step's first tick)
    /// skips the very first tick. See the `generation` branch of `clean_decoded_latents`.
    seen_first: Vec<bool>,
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
            sticky_on: HashMap::new(),
            prev_all_null: vec![false; batch_size],
            seen_first: vec![false; batch_size],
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

    //     assert_eq!([config.batch_size * 16, config.outer_io.patch_dim, config.outer_io.io_dim()], decoded.dims());
    /// # Shapes
    ///   - Input decoded_latents: [[`GenerationConfig::batch_size`] * 16, [`OuterConfig::patch_dim`], [`OuterConfig::io_dim`]].
    ///   - Output decoded_latents_clean: [[`GenerationConfig::batch_size`] * 16, [`OuterConfig::patch_dim`], [`OuterConfig::io_dim`]].
    pub fn clean_decoded_latents(
        &mut self,
        decoded_latents: Tensor<3>,
        apply_activations: bool,
        greedy: bool,
        allow_first_iter_notes: bool,
        // **V2 generation mode.** `false` (AE reconstruction): the caller feeds pre-
        // collapsed settled ticks and timing advances one quantization per tick (the V1
        // null-block path). `true` (AR rollout): the generated stream still has stacks, so
        // timing is driven by the decoded **stack bit** (advance one quantization at each
        // new musical step's first tick; frozen continuation ticks add no duration), the
        // null-block protocol is skipped, and the re-encoded feedback carries Phase-B held
        // keys + the per-channel stack bit (matching the aligned training input).
        generation: bool,
        iteration: usize,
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
                // let smf = &mut smfs.smfs[ibatch];
                let [
                    channels_notes_on,
                    channels_restrike,
                    channels_instruments,
                    channels_stack,
                ] = outer_io.split(single_batch_decoded_tick);
                assert_eq!([16, 1, outer_io.note_on_width()], channels_notes_on.dims());
                assert_eq!(
                    [16, 1, outer_io.restrike_width()],
                    channels_restrike.dims()
                );
                assert_eq!(
                    [16, 1, outer_io.instrument_bins],
                    channels_instruments.dims()
                );

                // sample each note-on finger to a key and its restrike bit together,
                // collapsing both to flat per-channel multi-hots (`16 * note_on_bins`)
                // that stay key-aligned, so the MIDI-emission logic below is unchanged.
                // Decode all three heads of this tick in ONE device sync: batch the raw
                // note-on + restrike reads and the softmaxed instrument read into a single
                // `Transaction`, then run the host-side gate×key collapse / instrument pick
                // (one device->host sync per tick instead of three).
                // The note-on (gate×key split) and restrike heads are decoded from RAW
                // logits inside `collapse_on_and_restrike_host` (gate σ-threshold/Bernoulli
                // + key argmax/softmax-draw, restrike σ-threshold/Bernoulli), so pass them
                // through un-activated regardless of `apply_activations`. Only the
                // instrument head is softmaxed here (its sampled draw needs probabilities).
                let on_p =
                    channels_notes_on.reshape([16 * outer_io.note_on_fingers, outer_io.note_on_bins]);
                let restrike_p = channels_restrike.reshape([16 * outer_io.note_on_fingers]);
                let instr_p = channels_instruments.reshape([16, outer_io.instrument_bins]);
                let instr_p = if apply_activations {
                    burn::tensor::activation::softmax(instr_p, 1)
                } else {
                    instr_p
                };
                // per-channel stack bit (sigmoid of the 1-wide head); only meaningful in
                // the `generation` path (drives timing + the re-encoded feedback feature).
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
                // per-channel stack bit (`>= 0.5`) and the GLOBAL stack bit (OR over lanes:
                // the tick freezes the clock iff any lane is mid-stack). Generation only.
                let channels_stack_bit: Vec<bool> =
                    d_stack.to_vec::<f32>().unwrap().iter().map(|&v| v >= 0.5).collect();
                let global_stack = channels_stack_bit.iter().any(|&b| b);
                let (channels_notes_on, channels_restrike) =
                    crate::sampling::fingers::collapse_on_and_restrike_host(
                        &on_flat,
                        &restrike_flat,
                        16,
                        outer_io.note_on_fingers,
                        outer_io.note_on_bins,
                        greedy,
                        rng,
                    );
                let channels_instr = crate::sampling::categorical::multinomial_pick_host(
                    &instr_flat,
                    16,
                    outer_io.instrument_bins,
                    greedy,
                    rng,
                );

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

                // V2 generation timing: the clock advances ONE quantization at each new
                // musical step's first tick (global stack bit 0), except the very first
                // tick; frozen continuation ticks (stack bit 1) add no duration, so a
                // stack's per-sub-tick note-ons all land at one musical instant → a
                // correctly-timed simultaneous chord. (Replaces the V1 null-block timing.)
                if generation {
                    if !global_stack && self.seen_first[ibatch] {
                        self.inc_delta(ibatch, quantization as f64);
                    }
                    self.seen_first[ibatch] = true;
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
                                let event = MidiMessage::ProgramChange {
                                    program: instr
                                        .non_drum_program()
                                        .or(instr.drum_program())
                                        .unwrap(),
                                };
                                let event = TrackEventKind::Midi {
                                    channel: u4::new(ichannel as u8),
                                    message: event,
                                };
                                let event = TrackEvent {
                                    delta: self.get_and_reset_delta(ibatch),
                                    kind: event,
                                };
                                self.smfs[ibatch].tracks[0].push(event);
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
                // Skipped entirely in the V2 generation path (no null-block protocol);
                // `!generation` short-circuits so `prev_all_null` never sets, which also
                // makes the `prev_all_null` block above a no-op in generation.
                let block_null = !generation && {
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
                for (ichannel, ((notes_on, restrike), instr)) in channels_notes_on
                    .chunks_exact(outer_io.note_on_bins)
                    .zip(channels_restrike.chunks_exact(outer_io.note_on_bins))
                    .zip(channels_instr.into_iter())
                    .enumerate()
                {
                    assert_eq!(outer_io.note_on_bins, notes_on.len());
                    assert_eq!(outer_io.note_on_bins, restrike.len());
                    // TODO: consider optimizing the layout to [itick][ibatch][ichannel]
                    let note_clean = &mut decoded_clean[ibatch].channels[ichannel][0].patch[itick];

                    // Genuine note-ends and re-strikes are both handled in the note-on
                    // loop below (the note-on falling edge closes ended notes; the
                    // restrike bit closes+reopens a still-sounding key), so there is no
                    // separate note-off pass.

                    // instrument-lock / jump suppression: outside the strict block
                    // protocol an instrument is LOCKED once set — a channel that decodes a
                    // different instrument (or drops to null) keeps its held one, so notes
                    // continue and instruments never "jump" unbidden. Only an initial set
                    // (no instrument yet → some) is allowed here; real (re)sets happen at
                    // the instrument tick handled above. A consequence is the "notes + no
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
                            let event = MidiMessage::ProgramChange {
                                program: instr.non_drum_program().or(instr.drum_program()).unwrap(),
                            };
                            let event = TrackEventKind::Midi {
                                channel: u4::new(ichannel as u8),
                                message: event,
                            };
                            let event = TrackEvent {
                                delta: self.get_and_reset_delta(ibatch),
                                kind: event,
                            };
                            self.smfs[ibatch].tracks[0].push(event);
                        }
                    } // instrument

                    // TODO: should some heuristic be taken for unset instruments?
                    // placeholder: only allow note-on events for channels that has some instrument
                    //
                    // In GENERATION, `iteration` is the rollout step, so `iteration == 0`
                    // is the seeded null tick and its note-ons are dropped
                    // (`allow_first_iter_notes = false`). In RECONSTRUCTION, `iteration`
                    // is the patch index, so this same guard would silence the WHOLE
                    // first patch — which holds the song's real opening (after the 2
                    // lead-in ticks). Reconstruction passes `allow_first_iter_notes =
                    // true` to keep those notes.
                    if instr.is_some() && (allow_first_iter_notes || iteration > 0) {
                        // loop over the note-on keys
                        for (key, note_on) in notes_on.into_iter().skip(1).enumerate() {
                            let set_key = (ibatch, u4::new(ichannel as u8), u7::new(key as u8));
                            match (self.active_notes.contains(&set_key), *note_on) {
                                (false, false) => {} // keep non note-on
                                (false, true) => {
                                    // new note-on
                                    note_clean.set_on(u7::new(key as u8));
                                    self.active_notes.insert(set_key);
                                    let event = MidiMessage::NoteOn {
                                        key: u7::new(key as u8),
                                        vel: u7::new(64),
                                    };
                                    let event = TrackEventKind::Midi {
                                        channel: u4::new(ichannel as u8),
                                        message: event,
                                    };
                                    let event = TrackEvent {
                                        delta: self.get_and_reset_delta(ibatch),
                                        kind: event,
                                    };
                                    self.smfs[ibatch].tracks[0].push(event);
                                }
                                (true, false) => {
                                    // new (implicit) note-off
                                    // the note-on is no longer active, so it's the same as a note-off
                                    note_clean.set_off(u7::new(key as u8));
                                    self.active_notes.remove(&set_key);
                                    let event = MidiMessage::NoteOff {
                                        key: u7::new(key as u8),
                                        vel: u7::new(64),
                                    };
                                    let event = TrackEventKind::Midi {
                                        channel: u4::new(ichannel as u8),
                                        message: event,
                                    };
                                    let event = TrackEvent {
                                        delta: self.get_and_reset_delta(ibatch),
                                        kind: event,
                                    };
                                    self.smfs[ibatch].tracks[0].push(event);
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
                                            let event = TrackEventKind::Midi {
                                                channel: u4::new(ichannel as u8),
                                                message,
                                            };
                                            let event = TrackEvent {
                                                delta: self.get_and_reset_delta(ibatch),
                                                kind: event,
                                            };
                                            self.smfs[ibatch].tracks[0].push(event);
                                        }
                                    }
                                }
                            }
                        }
                    } // note-on loop

                    // keep the re-encoded feedback consistent with sticky training:
                    // assign this tick's note-on finger slots from the channel's carried
                    // previous-tick assignment, so the re-encode (below) lays fingers out
                    // the same way the model was trained (a held key keeps its finger
                    // instead of re-sorting). The slots are read by `to_tensor` (which
                    // derives the restrike bits off them + `note_off_after`); the decode
                    // above already collapsed fingers→flat keys, so MIDI emission is
                    // unaffected. No-op effect for the discarded reconstruction output;
                    // matters for the generation rollout, whose re-encode feeds the next
                    // AR step.
                    {
                        let key = (ibatch, ichannel);
                        let prev_on = self
                            .sticky_on
                            .entry(key)
                            .or_insert_with(|| vec![0usize; outer_io.note_on_fingers]);
                        note_clean.assign_sticky_fingers_streaming(prev_on, outer_io);
                    }

                    // V2 generation: carry Phase-B held keys + the per-channel stack bit on
                    // the re-encoded feedback, matching the aligned training input. The
                    // sticky slots above already erase movement on non-striking fingers (a
                    // sustained key keeps its finger/key); here we record each finger's
                    // last-struck key so `to_tensor` writes it on the RESTING fingers (a
                    // resting finger repeats its held key, so a lane where nothing strikes
                    // reproduces its held state ≈ repeat-z — no explicit freeze needed).
                    if generation {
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
                        note_clean.stack_bit = channels_stack_bit[ichannel];
                    }

                    // TODO: other effects (CC, etc) should continue from here
                    // ...
                } // channel loop
            } // batch loop

            // V1 (recon / non-generation) timing: advance the tick clock AFTER emitting
            // this tick's events (matching `ChannelsNotes::to_smf`) — an event carries the
            // delta accumulated from *previous* ticks, so the first tick lands at time 0.
            // The V2 `generation` path already advanced the clock BEFORE emitting (per the
            // stack bit), so it is excluded here.
            if !generation {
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

/// This function maps `inputₜ₋₁` to `inputₜ` with the following:
///
/// 1. Encodes the `inputₜ₋₁` with the `encoder_model` to `ẑₜ₋₁`.
/// 2. Encodes `ẑₜ₋₁` with the `codebook_model` to `zₜ₋₁` (latents).
/// 3. Reshapes the MIDI channel (considered a "batch" dimension for the auto-encoder, but not for the auto-regression).
/// 4. Predicts the next timestep `źₜ` with the `auto_regressive_model` (early outputs).
/// 5. Samples from the early prediction `źₜ`, getting `zₜ` latent values -- this is done independently for each channel.
/// 6. Decode the sampled next-step `zₜ` value with the `decoder_model` to one quantized tick.
/// 7. Cleans-up the notes information with heuristics, emits MIDI messages and converts that information back to tensors (`inputₜ`).
///
/// The rollout is **per tick** (sequence length 1): one latent per channel in, one
/// reconstructed tick out.
///
/// # Shape
///   - Input input_patch: [[`GenerationConfig::batch_size`] * 16, 1, [`OuterConfig::io_dim`]].
///   - Output prediction_patch: [[`GenerationConfig::batch_size`] * 16, 1, [`OuterConfig::io_dim`]].
pub fn generation_step(
    input_patch: Tensor<3>,
    mut caches: Mamba3Caches,
    encoder_caches: Mamba3Caches,
    decoder_caches: Mamba3Caches,
    iteration: usize,
    // When `Some`, teacher-force this REAL tick: emit it (exactly, greedily) and feed
    // it forward instead of the AR's own sampled prediction. All three caches still
    // advance through encode → AR.step → decode (so positions stay in lock-step), only
    // the emitted/returned tick is overridden. Used to prime the rollout with the
    // song's real `null → instrument → song…` prefix. `None` = free-running generation.
    teacher_tick: Option<Tensor<3>>,
    encoder_model: &Encoder,
    codebook_model: &Codebook,
    decoder_model: &Decoder,
    auto_regressive_model: &AutoRegressive,
    smfs: &mut SmfState,
    config: &GenerationConfig,
    rng: &mut ChaCha8Rng,
    index: &mut usize,
    indexes: &mut Vec<usize>,
    // Per-song positional-clock cursors (see [`crate::auto_encoder::clock`]).
    clock_cursors: &mut Vec<ClockCursor>,
) -> (Tensor<3>, Mamba3Caches, Mamba3Caches, Mamba3Caches) {
    // ===== positional clock =====
    // The encoder/AR see the INPUT tick `t-1` (position `encoder_pos`); the decoder
    // renders the OUTPUT tick `t` (`decoder_pos` = `encoder_pos` + whether `t-1`
    // advances). V2: the clock = the MUSICAL STEP index (in training each lane's clock
    // advances once per step and holds across the stack), so it advances once per step —
    // driven by the INPUT tick's GLOBAL stack bit (OR over channels of the last io
    // feature): a frozen continuation tick (stack bit 1) does NOT advance.
    let device = input_patch.device();
    let ae_clock = &config.auto_encoder_model.common.clock;
    let ar_clock = &config.auto_regressive_model.clock;
    let input_frozen: Vec<bool> = {
        let io = config.outer_io.io_dim();
        let stack_col = input_patch
            .clone()
            .narrow(2, io - 1, 1)
            .reshape([config.batch_size * 16]);
        let v = stack_col.into_data().iter::<f32>().collect::<Vec<_>>();
        (0..config.batch_size)
            .map(|b| (0..16).any(|c| v[b * 16 + c] >= 0.5))
            .collect()
    };
    let encoder_pos: Vec<usize> = (0..config.batch_size)
        .map(|b| clock_cursors[b].advance(input_frozen[b]))
        .collect();
    let decoder_pos: Vec<usize> = (0..config.batch_size).map(|b| clock_cursors[b].pos).collect();
    // AE clock `[b*16, 1, 2K]`: each song's single-tick clock repeated over its 16 channels.
    let build_ae_clock = |positions: &[usize]| -> Option<Tensor<3>> {
        ae_clock.enabled.then(|| {
            let per: Vec<Tensor<3>> = (0..config.batch_size)
                .map(|b| {
                    crate::auto_encoder::clock::clock_signals(&ae_clock.periods, &[positions[b]], &device)
                        .repeat_dim(0, 16)
                })
                .collect();
            Tensor::cat(per, 0)
        })
    };
    let enc_clock = build_ae_clock(&encoder_pos);
    let dec_clock = build_ae_clock(&decoder_pos);
    // AR clock `[b, 2K]` at the AR input position (the previous tick `t-1`).
    let ar_step_clock: Option<Tensor<2>> = ar_clock.enabled.then(|| {
        let per: Vec<Tensor<2>> = (0..config.batch_size)
            .map(|b| {
                crate::auto_encoder::clock::clock_signals(&ar_clock.periods, &[encoder_pos[b]], &device)
                    .reshape([1, ar_clock.dim()])
            })
            .collect();
        Tensor::cat(per, 0)
    });

    // 1. Encode the previous tick `inputₜ₋₁` → `ẑₜ₋₁` (one latent per channel).
    let (z_hat, encoder_caches_): (Tensor<3>, Mamba3Caches) =
        encoder_model.forward_with_caches(cat_clock3(input_patch, &enc_clock), encoder_caches);
    // 2. Quantize `ẑₜ₋₁` → `zₜ₋₁`.
    let (_probs, z): (_, Tensor<3>) = codebook_model.forward(z_hat);
    assert_eq!(
        [config.batch_size * 16, 1, config.outer_io.latent_dim],
        z.dims()
    );
    let z = z.squeeze_dim::<2>(1); // [batch*16, latent]
    //
    // 3. Reshapes the MIDI channel (considered a "batch" dimension for the auto-encoder, but not for the auto-regression).
    let chunk_latents = z.reshape([config.batch_size, 16 * config.outer_io.latent_dim]);
    assert_eq!(
        config.batch_size * 16 * config.outer_io.latent_dim,
        config.auto_regressive_model.inner_io.io_dim()
    );

    // 4. Predicts the next timestep `źₜ` with the `auto_regressive_model` (early outputs).
    let (early_output, caches_) =
        auto_regressive_model.step(chunk_latents, ar_step_clock, caches, index, indexes);
    caches = caches_;
    assert_eq!(
        [
            config.batch_size,
            config.auto_regressive_model.inner_io.early_output_dim()
        ],
        early_output.dims()
    );

    // 5. Turn the predicted per-channel code distribution into the next latent `zₜ`:
    //    softmax over the codebook, then blend it back through the codebook
    //    (`z = probs·codebook_z`). The blend stays on the convex hull of code
    //    directions, so `zₜ` is always in-distribution for the decoder.
    let k = config.auto_regressive_model.inner_io.codebook_size;
    let bsz = config.batch_size * 16;
    // [b, 16*K] -> [b*16, 1, K] (one categorical per channel).
    let logits = early_output.reshape([bsz, 1, k]);
    // TODO: temperature / sampling for diversity; deterministic soft-blend for now.
    let probs = burn::tensor::activation::softmax(logits, 2);
    let channels_latents = codebook_model.dequantize(probs); // [b*16, 1, latent]
    assert_eq!(
        [bsz, 1, config.outer_io.latent_dim],
        channels_latents.dims()
    );

    // 6. Decode the sampled next-step `zₜ` into one quantized tick.
    let (decoded, decoder_caches_) =
        decoder_model.forward_with_caches(cat_clock3(channels_latents, &dec_clock), decoder_caches);
    assert_eq!(
        [config.batch_size * 16, 1, config.outer_io.io_dim()],
        decoded.dims()
    );

    // 7. Emit the tick and produce `inputₜ` for the next step. During the teacher
    //    -forced prefix we emit the REAL tick exactly (greedy) and feed it forward;
    //    otherwise we sample the decoded prediction (diversity). `decoded` (the AR's
    //    decode) was still computed above so the decoder cache/position advanced.
    let apply_activations = true;
    let decoded_clean = match teacher_tick {
        Some(real_tick) => {
            assert_eq!(
                [config.batch_size * 16, 1, config.outer_io.io_dim()],
                real_tick.dims()
            );
            smfs.clean_decoded_latents(
                real_tick,
                apply_activations,
                true, // greedy: reproduce the real tick exactly
                true, // the seed prefix is trusted real data (allow its notes)
                true, // generation (V2 stack-bit timing + Phase-B re-encode)
                iteration,
                config.batch_size,
                &config.outer_io,
                config.note_sequence_config.quantization,
                rng,
            )
        }
        None => smfs.clean_decoded_latents(
            decoded,
            apply_activations,
            false, // sample (diversity); only AE reconstruction decodes greedily
            true,  // allow notes every free-run tick (no null-tick-0 seed in V2)
            true,  // generation (V2 stack-bit timing + Phase-B re-encode)
            iteration,
            config.batch_size,
            &config.outer_io,
            config.note_sequence_config.quantization,
            rng,
        ),
    };
    (decoded_clean, caches, encoder_caches_, decoder_caches_)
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
                    let local = if dd < len { start + dd } else { start + len - 1 };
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

        // null initial tick, without any notes nor any instruments: a common
        // standard starting point for the per-tick generation rollout.
        let null_tick: Tensor<1> =
            SingleTickNotes::new(&config.outer_io).to_tensor(device, &config.outer_io);
        let null_patch: Tensor<3> = null_tick.reshape([1, 1, config.outer_io.io_dim()]).expand([
            config.batch_size * 16,
            1,
            config.outer_io.io_dim(),
        ]);

        // Initial AR input: the song's real null tick when seeding, else the synthetic
        // null. one generation step = one tick. The seed prefix emits `seed_len - 1`
        // real ticks (seed[0] is only the initial input, never emitted), THEN the AR
        // free-runs for `max_steps * patch_dim` ticks — so the rollout always renders
        // the FULL seed regardless of `max_steps`, and `max_steps` is the free-run
        // length after the prefix. Empty seed → pure free-run of `max_steps` ticks.
        let mut prediction = seed_patches.first().cloned().unwrap_or(null_patch);
        let free_run = config.max_steps * config.outer_io.patch_dim;
        let total = seed_patches.len().saturating_sub(1) + free_run;

        // Per-song positional-clock cursors (transparent null/instrument ticks don't
        // advance). `generation_step` reads the input tick (t-1) for the encoder/AR
        // position and the post-advance position (t) for the decoder.
        let mut clock_cursors: Vec<ClockCursor> = vec![ClockCursor::default(); config.batch_size];

        // Emit seed[0] (the first real tick — the instrument-establishment tick in V2)
        // through the generation emitter. seed[0] is otherwise only the AR INPUT for step
        // 0 (the loop emits seed[1..]), so without this it would never render. Its
        // instrument sets the channel; its stack bit drives the initial timing. Skipped
        // for pure free-run (no seed), where the model bootstraps itself.
        if !seed_patches.is_empty() {
            let _ = smfs.clean_decoded_latents(
                prediction.clone(),
                true, // apply_activations
                true, // greedy (real seed tick)
                true, // allow_first_iter_notes
                true, // generation (V2 stack-bit timing + Phase-B re-encode)
                0,    // iteration
                config.batch_size,
                &config.outer_io,
                config.note_sequence_config.quantization,
                rng,
            );
        }

        for j in 0..total {
            // While inside the prefix, emit (and feed forward) the NEXT real tick, so
            // the AR is fed the real `null → instrument → song…` input sequence; once
            // the prefix is exhausted `teacher` is `None` and the AR free-runs.
            let teacher = seed_patches.get(j + 1).cloned();
            let (prediction_, caches_, encoder_caches_, decoder_caches_) = generation_step(
                prediction,
                caches,
                encoder_caches,
                decoder_caches,
                j,
                teacher,
                encoder_model,
                codebook_model,
                decoder_model,
                auto_regressive_model,
                &mut smfs,
                config,
                rng,
                &mut index,
                &mut indexes,
                &mut clock_cursors,
            );
            prediction = prediction_;
            caches = caches_;
            encoder_caches = encoder_caches_;
            decoder_caches = decoder_caches_;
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
        let auto_regressive_model: AutoRegressive = app_args
            .load_model(&model_config, &device)
            .expect("no trained auto-regressive model found in the artifacts directory");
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
