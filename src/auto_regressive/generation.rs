use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::instruments::InstrumentIndex;
use crate::auto_encoder::note_sequence::{notes_sequence, NoteSequenceConfig, SingleTickNotes};
use crate::auto_encoder::train::{midi_reader_worker, MiniEpoch, NotesPatch};
use crate::auto_encoder::{Codebook, Decoder, Encoder, SoftVqVaeModel};
use crate::auto_regressive::{AutoRegressive, AutoRegressiveConfig, EarlyOutputChannels};
use crate::utils::quantization::quantization;
use burn::optim::AdamWConfig;
use burn::prelude::*;
use burn::record::CompactRecorder;
use burn::tensor::backend::AutodiffBackend;
use burn_mamba::mamba2_block::{Mamba2BlockCache, Mamba2BlockCacheConfig};
use core::time::Duration;
use midly::num::*;
use midly::{MidiMessage, TrackEvent, TrackEventKind};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use tensorboard_rs::summary_writer::SummaryWriter;
use tokio::sync::mpsc::{channel, Receiver, Sender};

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
    pub fn clean_decoded_latents<B: Backend>(
        &mut self,
        decoded_latents: Tensor<B, 3>,
        apply_activations: bool,
        iteration: usize,
        batch_size: usize,
        outer_io: &OuterConfig,
        quantization: usize,
        rng: &mut ChaCha8Rng,
    ) -> Tensor<B, 3> {
        assert_eq!(
            [batch_size * 16, outer_io.patch_dim, outer_io.io_dim()],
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
            MiniEpoch::from_single_notes_patch(
                NotesPatch::from_single_tick_notes(SingleTickNotes::new(outer_io), outer_io)
            );
            batch_size
        ];

        // loop over the tick sequence
        let decoded_ticks = decoded_latents.chunk(outer_io.patch_dim, 1);
        for (itick, decoded_tick) in decoded_ticks.into_iter().enumerate() {
            // batch_size=1, sequence=1
            assert_eq!([batch_size * 16, 1, outer_io.io_dim()], decoded_tick.dims());
            for ibatch in 0..batch_size {
                let () = self.inc_delta(ibatch, quantization as f64);
            }

            // loop over the batch sequence
            let batch_decoded_tick = decoded_tick.chunk(batch_size, 0);
            for (ibatch, single_batch_decoded_tick) in batch_decoded_tick.into_iter().enumerate() {
                assert_eq!([16, 1, outer_io.io_dim()], single_batch_decoded_tick.dims());
                // let smf = &mut smfs.smfs[ibatch];
                let [
                channels_notes_on,
                channels_notes_off_after,
                channels_instruments,
                ] = outer_io.split(single_batch_decoded_tick);
                assert_eq!([16, 1, outer_io.note_on_bins], channels_notes_on.dims());
                assert_eq!(
                    [16, 1, outer_io.note_off_bins],
                    channels_notes_off_after.dims()
                );
                assert_eq!(
                    [16, 1, outer_io.instrument_bins],
                    channels_instruments.dims()
                );

                let ons = channels_notes_on.clone().squeeze_dim::<2>(1).narrow(0, 1, 1).squeeze_dim::<1>(0);
                let ons = ons.sum().into_scalar().to_f32();


                let channels_notes_on = crate::sampling::binary_classification::binary_class_batch(
                    channels_notes_on.reshape([16 * outer_io.note_on_bins]),
                    apply_activations,
                    rng,
                );
                let channels_notes_off_after =
                    crate::sampling::binary_classification::binary_class_batch(
                        channels_notes_off_after.reshape([16 * outer_io.note_off_bins]),
                        apply_activations,
                        rng,
                    );
                let channels_instr = crate::sampling::categorical::multinomial_class_batch(
                    channels_instruments.reshape([16, outer_io.instrument_bins]),
                    apply_activations,
                    rng,
                );

                // loop over the channel sequence
                for (ichannel, ((notes_on, notes_off_after), instr)) in channels_notes_on
                    .chunks_exact(outer_io.note_on_bins)
                    .zip(channels_notes_off_after.chunks_exact(outer_io.note_off_bins))
                    .zip(channels_instr.into_iter())
                    .enumerate()
                {
                    assert_eq!(outer_io.note_on_bins, notes_on.len());
                    assert_eq!(outer_io.note_off_bins, notes_off_after.len());
                    // TODO: consider optimizing the layout to [itick][ibatch][ichannel]
                    let note_clean = &mut decoded_clean[ibatch].channels[ichannel][0].patch[itick];

                    let notes_off_sum = notes_off_after.iter().map(|b| if *b { 1.0 } else { 0. }).sum::<f32>();
                    let notes_on_sum = notes_on.iter().map(|b| if *b { 1.0 } else { 0. }).sum::<f32>();
                    let instr_cp = instr.clone();

                    // loop over the note-off keys
                    for (key, _note_off_after) in notes_off_after
                        .into_iter()
                        .skip(1)
                        .enumerate()
                        .filter(|(_key, off)| **off)
                    {
                        let set_key = (ibatch, u4::new(ichannel as u8), u7::new(key as u8));
                        if self.active_notes.contains(&set_key) {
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
                        } else {
                            // ignore this note-off as the key's note-on wasn't active
                        }
                    } // note-off loop

                    // instrument
                    // TODO: consider checking if the instrument is "changing too rapidly"
                    // - possibly avoid instr change while the channel has note-ons, or close all notes?
                    // - perhaps allow for a single change per chunk (happens during song transitions)?
                    //   - but test while letting it change as much as it wants
                    let mut instr = match instr {
                        0 => None,
                        instr => Some(InstrumentIndex(instr - 1)),
                    };
                    let instr_key = (ibatch, u4::new(ichannel as u8));
                    // TODO: do something about instruments on invalid channels
                    // - discard this whole decoded block and try-resampling?
                    // - assume invalid instruments as no-instrument, and disallow note keys?
                    // - if on ch 9, assume it's really a drum and resample just the drum-instrument?
                    //   - must first test and see if the notes for the channel makes sense.
                    //   - only use drum weights for the class choice?
                    //   - just fallback to the first drum instrument?
                    // - if not on ch 9, assume it's really a non-drum and resample just the non-drum instrument?
                    //   - must first test and see if the notes for the channel makes sense.
                    //   - only use non-drum weights for the class choice?
                    match (instr.map(|instr| instr.is_drum()), ichannel == 9) {
                        (Some(true), true) => {} // ok (drum on ch 9)
                        (Some(false), true) => {
                            // not ok (non-drum on ch 9)
                            log::warn!("non-drum on ch 9");
                            // placeholder: disable channel
                            instr = None;
                        }
                        (Some(true), false) => {
                            // not ok (drum on non-ch 9)
                            log::warn!("drum on non-ch 9");
                            // placeholder: disable channel
                            instr = None;
                        }
                        (Some(false), false) => {} // ok (non-drum on non-ch 9)
                        (None, _) => {}            // ok (no-instrument on any channel)
                    };
                    let previous = self
                        .active_instruments
                        .insert(instr_key, instr.clone())
                        .flatten();
                    if previous != instr {
                        // instrument has changed
                        note_clean.set_instrument(instr);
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
                        } else {
                            // if no-instrument is selected, we don't need to emit a program change.
                            //
                            // placeholder: unset all active notes note-on
                            // loop over all possible note-on keys
                            for key in 0..outer_io.note_on_bins {
                                self.active_notes.remove(&(
                                    ibatch,
                                    u4::new(ichannel as u8),
                                    u7::new(key as u8),
                                ));
                            }
                            // TODO: consider changing active_notes to map into a vec of all notes
                        }
                    } // instrument
                    // TODO: if this is the first iteration, maybe have a constant set of activated
                    // instruments is better.

                    // TODO: should some heuristic be taken for unset instruments?
                    // placeholder: only allow note-on events for channels that has some instrument
                    //
                    // note: disallow note-ons for the prediction of the first iteration.
                    if instr.is_some() && iteration > 0 {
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
                                    // keep note-on
                                    note_clean.set_on(u7::new(key as u8));
                                    // note: no need to emit any new MIDI event
                                }
                            }
                        }
                    } // note-on loop

                    // TODO: other effects (CC, etc) should continue from here
                    // ...
                } // channel loop
            } // batch loop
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
        let decoded_clean: Vec<Tensor<B, 3>> = decoded_clean
            .into_iter()
            .map(|dc| dc.single_patch_to_tensor(0, &outer_io, &device))
            .collect();
        let decoded_clean = Tensor::stack::<4>(decoded_clean, 0);
        assert_eq!(
            [batch_size, 16, outer_io.patch_dim, outer_io.io_dim()],
            decoded_clean.dims()
        );
        let decoded_clean =
            decoded_clean.reshape([batch_size * 16, outer_io.patch_dim, outer_io.io_dim()]);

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
/// 6. Decode the sampled next-step `zₜ` values with the `decoder_model` to a patch of quantized tick notes.
/// 7. Cleans-up the notes information with heuristics, emits MIDI messages and converts that information back to tensors (`inputₜ`).
///
/// # Shape
///   - Input input_patch: [[`GenerationConfig::batch_size`] * 16, [`OuterConfig::patch_dim`], [`OuterConfig::io_dim`]].
///   - Output prediction_patch: [[`GenerationConfig::batch_size`] * 16, [`OuterConfig::patch_dim`], [`OuterConfig::io_dim`]].
pub fn generation_step<B: Backend>(
    input_patch: Tensor<B, 3>,
    mut caches: Vec<Mamba2BlockCache<B>>,
    mut encoder_caches: Vec<Mamba2BlockCache<B>>,
    mut decoder_caches: Vec<Mamba2BlockCache<B>>,
    iteration: usize,
    encoder_model: &Encoder<B>,
    codebook_model: &Codebook<B>,
    decoder_model: &Decoder<B>,
    auto_regressive_model: &AutoRegressive<B>,
    smfs: &mut SmfState,
    config: &GenerationConfig,
    rng: &mut ChaCha8Rng,
) -> (
    Tensor<B, 3>,
    Vec<Mamba2BlockCache<B>>,
    Vec<Mamba2BlockCache<B>>,
    Vec<Mamba2BlockCache<B>>,
) {
    let device = input_patch.device();

    // 1. Encodes the `inputₜ₋₁` with the `encoder_model` to `ẑₜ₋₁`.
    let (z_hat, encoder_caches_): (Tensor<B, 2>, Vec<Mamba2BlockCache<B>>) =
        encoder_model.forward_with_caches(input_patch, encoder_caches, None);
    // 2. Encodes `ẑₜ₋₁` with the `codebook_model` to `zₜ₋₁` (latents).
    let (_probs, z): (_, Tensor<B, 2>) = codebook_model.forward(z_hat);
    assert_eq!(
        [config.batch_size * 16, config.outer_io.latent_dim],
        z.dims()
    );
    //
    // 3. Reshapes the MIDI channel (considered a "batch" dimension for the auto-encoder, but not for the auto-regression).
    let chunk_latents = z.reshape([config.batch_size, 16 * config.outer_io.latent_dim]);
    assert_eq!(
        config.batch_size * 16 * config.outer_io.latent_dim,
        config.auto_regressive_model.inner_io.io_dim()
    );

    // 4. Predicts the next timestep `źₜ` with the `auto_regressive_model` (early outputs).
    let (early_output, caches_) = auto_regressive_model.step(chunk_latents, caches);
    caches = caches_;
    assert_eq!(
        [
            config.batch_size,
            config.auto_regressive_model.inner_io.early_output_dim()
        ],
        early_output.dims()
    );

    // 5. Samples from the early prediction `źₜ`, getting `zₜ` latent values -- this is done independently for each channel.
    let early_output = early_output.unsqueeze_dim::<3>(1); // unsqueeze sequence
    assert_eq!(
        [
            1,
            1,
            config.auto_regressive_model.inner_io.early_output_dim()
        ],
        early_output.dims()
    );
    let early_output = EarlyOutputChannels::from_early_output(
        early_output,
        &config.auto_regressive_model.inner_io,
    );
    let mut channels_latents = vec![];
    for channel in early_output.channels {
        // 16 channels
        let mut channel_latents = vec![];
        for latent in channel.latents {
            // note: sequence=1
            assert_eq!(
                [
                    config.batch_size,
                    1,
                    config.auto_regressive_model.inner_io.gaussians_per_latent
                ],
                latent.pi_logits.dims()
            );
            assert_eq!(latent.pi_logits.dims(), latent.mu.dims());
            assert_eq!(latent.pi_logits.dims(), latent.logsigma.dims());
            // TODO: maybe conversion into CPU values can be avoided
            let latent_sample = crate::sampling::mdn::mdn(
                latent.pi_logits.squeeze_dims(&[0, 1]),
                latent.mu.squeeze_dims(&[0, 1]),
                latent.logsigma.squeeze_dims(&[0, 1]),
                rng,
            );
            let single_latent_sample: Tensor<B, 1> = Tensor::from_floats([latent_sample], &device);
            assert_eq!([1], single_latent_sample.dims());
            channel_latents.push(single_latent_sample);
        }
        let channel_latents = Tensor::cat(channel_latents, 0);
        assert_eq!(
            [config.auto_regressive_model.inner_io.latents_per_channel],
            channel_latents.dims()
        );
        channels_latents.push(channel_latents);
    }
    let channels_latents = Tensor::cat(channels_latents, 0).unsqueeze_dim(0);
    assert_eq!(
        [
            config.batch_size,
            config.auto_regressive_model.inner_io.io_dim()
        ],
        channels_latents.dims()
    );

    let channels_latents =
        channels_latents.reshape([config.batch_size * 16, config.outer_io.latent_dim]);

    // 6. Decode the sampled next-step `zₜ` values with the `decoder_model` to a patch of quantized tick notes.
    let (decoded, decoder_caches_) = decoder_model.forward_with_caches(
        channels_latents,
        config.outer_io.patch_dim,
        decoder_caches,
        None,
    );
    assert_eq!(
        [
            config.batch_size * 16,
            config.outer_io.patch_dim,
            config.outer_io.io_dim()
        ],
        decoded.dims()
    );

    // 7. Cleans-up the notes information with heuristics, emits MIDI messages and converts that information back to tensors (`inputₜ`).
    let apply_activations = true;
    let decoded_clean = smfs.clean_decoded_latents(
        decoded,
        apply_activations,
        iteration,
        config.batch_size,
        &config.outer_io,
        config.note_sequence_config.quantization,
        rng,
    );
    (decoded_clean, caches, encoder_caches_, decoder_caches_)
}

pub async fn generate<B: Backend>(sub_dir: &str, config: GenerationConfig) -> crate::Result<()> {
    // tries to check the base artifact dir is correct
    let mut subdir_ext = String::new();
    let mut dir_increment = 0;
    let mut artifact_sub_dir;

    // always tries to create a new empty directory
    loop {
        artifact_sub_dir = crate::utils::get_sub_dir(&format!("{sub_dir}{subdir_ext}"));
        if tokio::fs::try_exists(&artifact_sub_dir).await? {
            dir_increment += 1;
            subdir_ext = format!("--{dir_increment}");
            continue;
        }
        break;
    }

    #[allow(unused_variables)]
    let sub_dir = ();

    let () = crate::utils::create_artifact_sub_dir(&artifact_sub_dir);
    let () = config
        .save(artifact_sub_dir.join("generation-config.json"))
        .expect("Config should be saved successfully");

    let device: <B as Backend>::Device = Default::default();
    let () = B::seed(&device, config.seed);
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);

    let () = tokio::task::block_in_place(move || {
        let (encoder_model, codebook_model, decoder_model): (Encoder<B>, Codebook<B>, Decoder<B>) = {
            let mut auto_encoder_model: SoftVqVaeModel<B> = config.auto_encoder_model.init(&device);
            auto_encoder_model = auto_encoder_model
                .load_file(
                    &config.outer_auto_encoder_filename_path,
                    &CompactRecorder::new(),
                    &device,
                )
                .expect("Model should be loaded successfully");
            let SoftVqVaeModel {
                encoder,
                codebook,
                decoder,
            } = auto_encoder_model;
            (encoder, codebook, decoder)
        };
        log::info!("auto-encoder model loaded");

        let mut auto_regressive_model = config.auto_regressive_model.init::<B>(&device);
        auto_regressive_model = auto_regressive_model
            .load_file(
                &config.inner_auto_regressive_filename_path,
                &CompactRecorder::new(),
                &device,
            )
            .expect("Model should be loaded successfully");
        log::info!("auto-regressive model loaded");

        let mut total_batch_iterations = 0;
        let mut cleanup_timing = tokio::time::Instant::now();
        let mut print_timing = tokio::time::Instant::now();

        log::info!("staring generation for {} songs", config.items);
        let mut i = 0;
        loop {
            if i >= config.items {
                break;
            }
            log::info!(
                "starting generation for songs {i}-{}",
                i + config.batch_size
            );
            assert_eq!(config.batch_size, 1, "only batch_size=1 allowed for now");

            // prepare cache (once per song batch)
            let mut caches: Vec<Mamba2BlockCache<B>> =
                Vec::with_capacity(config.auto_regressive_model.n_layer);
            for _ in 0..config.auto_regressive_model.n_layer {
                let cache: Mamba2BlockCache<B> = Mamba2BlockCacheConfig::new(
                    config.batch_size,
                    config.auto_regressive_model.mamba_block.clone(),
                )
                    .init(&device);
                caches.push(cache);
            }
            let mut encoder_caches: Vec<Mamba2BlockCache<B>> =
                Vec::with_capacity(config.auto_encoder_model.encoder.n_layer);
            for _ in 0..config.auto_encoder_model.encoder.n_layer {
                let cache: Mamba2BlockCache<B> = Mamba2BlockCacheConfig::new(
                    16,
                    config.auto_encoder_model.encoder.mamba_block.clone(),
                )
                    .init(&device);
                encoder_caches.push(cache);
            }
            let mut decoder_caches: Vec<Mamba2BlockCache<B>> =
                Vec::with_capacity(config.auto_encoder_model.decoder.n_layer);
            for _ in 0..config.auto_encoder_model.decoder.n_layer {
                let cache: Mamba2BlockCache<B> = Mamba2BlockCacheConfig::new(
                    16,
                    config.auto_encoder_model.decoder.mamba_block.clone(),
                )
                    .init(&device);
                decoder_caches.push(cache);
            }

            // prepare smfs (once per song batch)
            let mut smfs = SmfState::new(config.batch_size, &config.note_sequence_config);

            // null initial chunk, without any notes nor any instruments.
            // this is useful as a common/null/standard starting point during generation.
            //
            // full outer_io.patch_dim chunk of null notes and null instruments
            let null_inner_patch = NotesPatch::new(vec![
                SingleTickNotes::new(&config.outer_io);
                config.outer_io.patch_dim
            ]);
            // replicate the null chunk to all channels as the first mini-batch of a mini-epoch.
            let null_mini_epoch = MiniEpoch::from_single_notes_patch(null_inner_patch);
            // transfer to tensors
            let null_patch: Tensor<B, 3> =
                null_mini_epoch.single_patch_to_tensor(0, &config.outer_io, &device);
            assert_eq!(
                [16, config.outer_io.patch_dim, config.outer_io.io_dim()],
                null_patch.dims()
            );
            // broadcast to batch_size
            let null_patch: Tensor<B, 3> = null_patch
                .unsqueeze_dim::<4>(0)
                .expand([
                    config.batch_size,
                    16,
                    config.outer_io.patch_dim,
                    config.outer_io.io_dim(),
                ])
                // merge batches with channels (channels are not considered together by the encoder)
                .reshape([
                    config.batch_size * 16,
                    config.outer_io.patch_dim,
                    config.outer_io.io_dim(),
                ]);

            let (mut prediction, caches_, encoder_caches_, decoder_caches_) = generation_step(
                null_patch,
                caches,
                encoder_caches,
                decoder_caches,
                0,
                &encoder_model,
                &codebook_model,
                &decoder_model,
                &auto_regressive_model,
                &mut smfs,
                &config,
                &mut rng,
            );
            caches = caches_;
            encoder_caches = encoder_caches_;
            decoder_caches = decoder_caches_;

            for j in 1..config.max_steps {
                // log::info!("i: {i}/{}; j: {j}/{}", config.items, config.max_steps);
                let (mut prediction_, caches_, encoder_caches_, decoder_caches_) = generation_step(
                    prediction,
                    caches,
                    encoder_caches,
                    decoder_caches,
                    j,
                    &encoder_model,
                    &codebook_model,
                    &decoder_model,
                    &auto_regressive_model,
                    &mut smfs,
                    &config,
                    &mut rng,
                );
                prediction = prediction_;
                caches = caches_;
                encoder_caches = encoder_caches_;
                decoder_caches = decoder_caches_;

                for (s, smf) in smfs.smfs.iter().enumerate() {
                    let event_len = &smf.tracks[0].len();
                    log::info!("s: {s}; events: {}", event_len);
                    smf.save(artifact_sub_dir.join(&format!("generation-pre-{i}-{j}.mid")))
                        .unwrap();
                }
            }

            log::info!("saving songs {i}-{}", i + config.batch_size);
            for (s, smf) in smfs.smfs.into_iter().enumerate() {
                smf.save(artifact_sub_dir.join(&format!("generation-{i}.mid")))
                    .unwrap();
            }
            i += config.batch_size;
        }
        log::info!("finished generation");

        ()
    });

    Ok(())
}
