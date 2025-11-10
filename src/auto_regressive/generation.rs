use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::instruments::InstrumentIndex;
use crate::auto_encoder::note_sequence::{NoteSequenceConfig, SingleTickNotes};
use crate::auto_encoder::train::{midi_reader_worker, MiniEpoch, NotesPatch, SingleSong};
use crate::auto_encoder::{Codebook, Decoder, Encoder, SoftVqVaeModel};
use crate::auto_regressive::{AutoRegressiveConfig, EarlyOutputChannels};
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

    /// The filename path for the auto-regressive model.
    ///
    /// e.g. `/some/path/auto-regressive-model` (without extension).
    pub inner_auto_regressive_filename_path: String,

    /// The filename path for the auto-encoder model.
    ///
    /// e.g. `/some/path/auto-encoder-model` (without extension).
    pub outer_auto_encoder_filename_path: String,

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
        let micros = self.note_sequence_config.duration_per_tick().as_micros() *
            (self.max_steps * self.outer_io.patch_dim) as u128;
        Duration::from_micros(micros as u64)
    }

    /// Adjusts [`Self::max_steps`] to be under `max_duration`.
    pub fn with_max_duration(mut self, max_duration: Duration) -> Self {
        let max_steps = max_duration.as_micros() / (self.note_sequence_config.duration_per_tick().as_micros() * self.outer_io.patch_dim as u128);
        self.max_steps = max_steps as usize;
        self
    }
}


pub async fn generate<B: Backend>(
    sub_dir: &str,
    config: GenerationConfig,
) -> crate::Result<()> {
    // tries to check the base artifact dir is correct
    let mut subdir_ext = String::new();
    let mut dir_increment = 0;
    let mut artifact_sub_dir;

    // always tries to create a new empty directory
    loop {
        artifact_sub_dir = crate::utils::get_sub_dir(&format!("{sub_dir}{subdir_ext}"));
        if tokio::fs::try_exists(&artifact_sub_dir).await?
        {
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
            auto_encoder_model = auto_encoder_model.load_file(
                config.outer_auto_encoder_filename_path,
                &CompactRecorder::new(),
                &device,
            )
                .expect("Model should be loaded successfully");
            let SoftVqVaeModel { encoder, codebook, decoder } = auto_encoder_model;
            (encoder, codebook, decoder)
        };
        log::info!("auto-encoder model loaded");

        let mut auto_regressive_model = config.auto_regressive_model.init::<B>(&device);
        auto_regressive_model = auto_regressive_model
            .load_file(
                config.inner_auto_regressive_filename_path,
                &CompactRecorder::new(),
                &device,
            )
            .expect("Model should be loaded successfully");
        log::info!("auto-regressive model loaded");

        let mut total_batch_iterations = 0;
        let mut cleanup_timing = tokio::time::Instant::now();
        let mut print_timing = tokio::time::Instant::now();

        log::info!("staring generation");
        for i in 0.. {
            if i >= config.items {
                break;
            }
            log::info!("it: {}/{}; starting generation", i + 1, config.items);
            assert_eq!(config.batch_size, 1, "only batch_size=1 allowed for now");
            // TODO: allow other batch_sizes, and correctly move i forward according to it

            // null initial chunk, without any notes nor any instruments.
            // this is useful as a common/null/standard starting point during generation.
            //
            // full outer_io.patch_dim chunk of null notes and null instruments
            let null_inner_patch = NotesPatch::new(vec![SingleTickNotes::new(&config.outer_io); config.outer_io.patch_dim]);
            // replicate the null chunk to all channels as the first mini-batch of a mini-epoch.
            let null_mini_epoch = MiniEpoch::from_single_notes_patch(null_inner_patch);
            // transfer to tensors
            let null_patch: Tensor<B, 3> = null_mini_epoch.single_patch_to_tensor(0, &config.outer_io, &device);
            assert_eq!([16, config.outer_io.patch_dim, config.outer_io.io_dim()], null_patch.dims());
            // broadcast to batch_size
            let null_patch = null_patch.unsqueeze_dim(0).expand([config.batch_size, 16, config.outer_io.patch_dim, config.outer_io.io_dim()])
                // merge batches with channels (channels are not considered together by the encoder)
                .reshape([config.batch_size * 16, config.outer_io.patch_dim, config.outer_io.io_dim()]);
            //
            // encode null chunk
            let z_hat: Tensor<B, 2> =
                encoder_model.forward(null_patch);
            let (_probs, z): (_, Tensor<B, 2>) =
                codebook_model.forward(z_hat);
            assert_eq!([config.batch_size * 16, config.outer_io.latent_dim], z.dims());
            //
            // reshape as input to the auto-regressive model
            let null_chunk_latents = z.reshape([config.batch_size, 16 * config.outer_io.latent_dim]);
            assert_eq!([config.batch_size, 16 * config.outer_io.latent_dim], null_chunk_latents.dims());
            assert_eq!(config.batch_size * 16 * config.outer_io.latent_dim, config.auto_regressive_model.inner_io.io_dim());

            // prepare cache (once per song)
            let mut caches: Vec<Mamba2BlockCache<B>> = Vec::with_capacity(config.auto_regressive_model.n_layer);
            for _ in 0..config.auto_regressive_model.n_layer {
                let cache: Mamba2BlockCache<B> = Mamba2BlockCacheConfig::new(config.batch_size, config.auto_regressive_model.mamba_block.clone()).init(&device);
                caches.push(cache);
            }

            // predicts next timestep
            let (early_output, caches_) = auto_regressive_model.step(
                null_chunk_latents,
                caches,
            );
            caches = caches_;
            assert_eq!([config.batch_size, config.auto_regressive_model.inner_io.early_output_dim()], early_output.dims());

            // sample auto-regressive output latents
            let early_output = early_output.unsqueeze_dim::<3>(1); // unsqueeze sequence
            assert_eq!([1, 1, config.auto_regressive_model.inner_io.early_output_dim()], early_output.dims());
            let early_output = EarlyOutputChannels::from_early_output(early_output, &config.auto_regressive_model.inner_io);
            let mut channels_latents = vec![];
            for channel in early_output.channels { // 16 channels
                let mut channel_latents = vec![];
                for latent in channel.latents {
                    // note: sequence=1
                    assert_eq!([config.batch_size, 1, config.auto_regressive_model.inner_io.gaussians_per_latent], latent.pi_logits.dims());
                    assert_eq!(latent.pi_logits.dims(), latent.mu.dims());
                    assert_eq!(latent.pi_logits.dims(), latent.logsigma.dims());
                    // TODO: maybe conversion into CPU values can be avoided
                    let latent_sample = crate::sampling::mdn::mdn(latent.pi_logits.squeeze_dims(&[0, 1]), latent.mu.squeeze_dims(&[0, 1]), latent.logsigma.squeeze_dims(&[0, 1]), &mut rng);
                    let single_latent_sample: Tensor<B, 1> = Tensor::from_floats([latent_sample], &device);
                    assert_eq!([1], single_latent_sample.dims());
                    channel_latents.push(single_latent_sample);
                }
                let channel_latents = Tensor::cat(channel_latents, 0);
                assert_eq!([config.auto_regressive_model.inner_io.latents_per_channel], channel_latents.dims());
                channels_latents.push(channel_latents);
            }
            let channels_latents = Tensor::cat(channels_latents, 0).unsqueeze_dim(0);
            assert_eq!([config.batch_size, config.auto_regressive_model.inner_io.io_dim()], channels_latents.dims());

            let channels_latents = channels_latents.reshape([config.batch_size * 16, config.outer_io.latent_dim]);

            // decode latents
            let decoded = decoder_model.forward(channels_latents);
            assert_eq!([config.batch_size * 16, config.outer_io.patch_dim, config.outer_io.io_dim()], decoded.dims());

            // decoded_clean represents what is actually emitted as MIDI events.
            //
            // this represents a "clean" decode, with heuristics avoiding "bad" states.
            // e.g. a note-off event for a key that wasn't active should be ignored.
            //
            // the clean version is later re-encoded to be used as the actual latent for the next prediction.
            let mut decoded_clean = vec![MiniEpoch::from_single_notes_patch(NotesPatch::from_single_tick_notes(SingleTickNotes::new(&config.outer_io), &config.outer_io)); config.batch_size];

            // map to MIDI ticks information
            type Batch = usize;
            type Channel = u4;
            type Key = u7;
            let smf_header = midly::Header::new(midly::Format::SingleTrack, midly::Timing::Metrical(u15::new(config.note_sequence_config.normalized_metrical_timing.unwrap() as u16)));
            let tempo = (60_000_000. / config.note_sequence_config.normalized_tempo_bpm.unwrap() as f64).round() as u32;
            let tempo = midly::MetaMessage::Tempo(u24::new(tempo));
            let tempo = TrackEventKind::Meta(tempo);
            let tempo = TrackEvent {
                delta: u28::new(0),
                kind: tempo,
            };
            let mut smfs: Vec<midly::Smf> = Vec::with_capacity(config.batch_size);
            for _batch in 0..config.batch_size {
                let mut smf = midly::Smf::new(smf_header);
                smf.tracks.push(midly::Track::new());
                smf.tracks[0].push(tempo);
                smfs.push(smf);
            }
            let mut active_notes: HashSet<(Batch, Channel, Key)> = HashSet::new();
            let mut active_instruments: HashMap<(Batch, Channel), Option<InstrumentIndex>> = HashMap::new();
            // note: every time delta_acc[k] is used as a delta value, it should be reset
            let consume_delta = |delta_acc: &mut usize| -> u28 {
                let tmp = *delta_acc;
                *delta_acc = 0;
                u28::new(tmp as u32)
            };
            let mut delta_acc: Vec<usize> = vec![0; config.batch_size];

            // loop over the tick sequence
            let decoded_ticks = decoded.chunk(config.outer_io.patch_dim, 1);
            for (itick, decoded_tick) in decoded_ticks.into_iter().enumerate() {
                // batch_size=1, sequence=1
                assert_eq!([config.batch_size * 16, 1, config.outer_io.io_dim()], decoded_tick.dims());

                // loop over the batch sequence
                let batch_decoded_tick = decoded_tick.chunk(config.batch_size, 0);
                for (ibatch, single_batch_decoded_tick) in batch_decoded_tick.into_iter().enumerate() {
                    assert_eq!([16, 1, config.outer_io.io_dim()], decoded_tick.dims());
                    let delta_acc = &mut delta_acc[ibatch];
                    let smf = &mut smfs[ibatch];
                    *delta_acc += 1;
                    let [channels_notes_on, channels_notes_off_after, channels_instruments] = config.outer_io.split(decoded_tick);
                    assert_eq!([16, 1, config.outer_io.note_on_bins], channels_notes_on.dims());
                    assert_eq!([16, 1, config.outer_io.note_off_bins], channels_notes_off_after.dims());
                    assert_eq!([16, 1, config.outer_io.instrument_bins], channels_instruments.dims());
                    let channels_notes_on = crate::sampling::binary_classification::binary_class_batch(channels_notes_on.reshape([16 * config.outer_io.note_on_bins]), &mut rng);
                    let channels_notes_off_after = crate::sampling::binary_classification::binary_class_batch(channels_notes_off_after.reshape([16 * config.outer_io.note_off_bins]), &mut rng);
                    let channels_instr = crate::sampling::categorical::multinomial_class_batch(channels_instruments.reshape([16, config.outer_io.instrument_bins]), &mut rng);

                    // loop over the channel sequence
                    for (ichannel, ((notes_on, notes_off_after), instr)) in channels_notes_on.chunks_exact(config.outer_io.note_on_bins).zip(channels_notes_off_after.chunks_exact(config.outer_io.note_off_bins)).zip(channels_instr.into_iter()).enumerate() {
                        assert_eq!(config.outer_io.note_on_bins, notes_on.len());
                        assert_eq!(config.outer_io.note_off_bins, notes_off_after.len());
                        // TODO: consider optimizing the layout to [itick][ibatch][ichannel]
                        let note_clean = &mut decoded_clean[ibatch].channels[ichannel][0].patch[itick];

                        // loop over the note-off keys
                        for (key, note_off_after) in notes_off_after.into_iter().enumerate().filter(|(_key, off)| **off) {
                            let set_key = (ibatch, u4::new(ichannel as u8), u7::new(key as u8));
                            if active_notes.contains(&set_key) {
                                note_clean.set_off(u7::new(key as u8));
                                active_notes.remove(&set_key);
                                let event = MidiMessage::NoteOff {
                                    key: u7::new(key as u8),
                                    vel: u7::new(64),
                                };
                                let event = TrackEventKind::Midi {
                                    channel: u4::new(ichannel as u8),
                                    message: event,
                                };
                                let event = TrackEvent {
                                    delta: consume_delta(delta_acc),
                                    kind: event,
                                };
                                smf.tracks[0].push(event);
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
                            instr => Some(InstrumentIndex(instr - 1))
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
                            (Some(false), true) => { // not ok (non-drum on ch 9)
                                // placeholder: disable channel
                                instr = None;
                            }
                            (Some(true), false) => { // not ok (drum on non-ch 9)
                                // placeholder: disable channel
                                instr = None;
                            }
                            (Some(false), false) => {} // ok (non-drum on non-ch 9)
                            (None, _) => {} // ok (no-instrument on any channel)
                        };
                        let previous = active_instruments.insert(instr_key, instr.clone()).unwrap();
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
                                    delta: consume_delta(delta_acc),
                                    kind: event,
                                };
                                smf.tracks[0].push(event);
                            } else {
                                // if no-instrument is selected, we don't need to emit a program change.
                                //
                                // placeholder: unset all active notes note-on
                                // loop over all possible note-on keys
                                for key in 0..config.outer_io.note_on_bins {
                                    active_notes.remove(&(ibatch, u4::new(ichannel as u8), u7::new(key as u8)));
                                }
                                // TODO: consider changing active_notes to map into a vec of all notes
                            }
                        } // instrument

                        // TODO: should some heuristic be taken for unset instruments?
                        // placeholder: only allow note-on events for channels that has some instrument
                        if instr.is_some() {
                            // loop over the note-on keys
                            for (key, note_on) in notes_on.into_iter().enumerate() {
                                let set_key = (ibatch, u4::new(ichannel as u8), u7::new(key as u8));
                                match (active_notes.contains(&set_key), *note_on) {
                                    (false, false) => {} // keep non note-on
                                    (false, true) => { // new note-on
                                        note_clean.set_on(u7::new(key as u8));
                                        active_notes.insert(set_key);
                                        let event = MidiMessage::NoteOn {
                                            key: u7::new(key as u8),
                                            vel: u7::new(64),
                                        };
                                        let event = TrackEventKind::Midi {
                                            channel: u4::new(ichannel as u8),
                                            message: event,
                                        };
                                        let event = TrackEvent {
                                            delta: consume_delta(delta_acc),
                                            kind: event,
                                        };
                                        smf.tracks[0].push(event);
                                    }
                                    (true, false) => { // new (implicit) note-off
                                        // the note-on is no longer active, so it's the same as a note-off
                                        note_clean.set_off(u7::new(key as u8));
                                        active_notes.remove(&set_key);
                                        let event = MidiMessage::NoteOff {
                                            key: u7::new(key as u8),
                                            vel: u7::new(64),
                                        };
                                        let event = TrackEventKind::Midi {
                                            channel: u4::new(ichannel as u8),
                                            message: event,
                                        };
                                        let event = TrackEvent {
                                            delta: consume_delta(delta_acc),
                                            kind: event,
                                        };
                                        smf.tracks[0].push(event);
                                    }
                                    (true, true) => { // keep note-on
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
            // it needs to be re-encoded to be used as the actual prediction
            //
            // refresher:
            // decoded chunk shape: [config.batch_size * 16, config.outer_io.patch_dim, config.outer_io.io_dim()]
            // pre-encode chunk has the same shape as above
            let decoded_clean: Vec<Tensor<B, 3>> = decoded_clean.into_iter().map(|dc|
                dc.single_patch_to_tensor(0, &config.outer_io, &device)
            ).collect();
            let decoded_clean = Tensor::stack::<4>(decoded_clean, 0);
            assert_eq!([config.batch_size, 16, config.outer_io.patch_dim, config.outer_io.io_dim()], decoded_clean.dims());
            let decoded_clean = decoded_clean.reshape([config.batch_size * 16, config.outer_io.patch_dim, config.outer_io.io_dim()]);

            // encode decoded_clean
            let z_hat: Tensor<B, 2> =
                encoder_model.forward(decoded_clean);
            let (_probs, z): (_, Tensor<B, 2>) =
                codebook_model.forward(z_hat);
            assert_eq!([config.batch_size * 16, config.outer_io.latent_dim], z.dims());
            //
            // reshape as input to the auto-regressive model
            let latents_clean = z.reshape([config.batch_size, 16 * config.outer_io.latent_dim]);

            // TODO: commit checkpoint


            // TODO: encode clear ticks, to be used as "actual inputs" for the auto-regression

            // TODO: refactor the whole decoding/cleaning/re-encoding of a chunk

            // TODO: after the first null chunk, the next chunk must be the instrument selection
            // taking the average of the logits in the sequence direction should be a good heuristic,
            // then assume the same averaged logits is replicated in the sequence direction


            for j in 0..config.max_steps {
                // sample last early-output
                // cleanup/adapt data
                // emit MIDI data
                // re-encode data (re-use sampled output if unchanged)
                // call another step

            }
        }
        log::info!("finished generation");


        while let Ok(lanes) =
            tokio::runtime::Handle::current().block_on(async { mini_epoch_rx.clone().recv().await })
        {

            // prepare cache (once per epoch)
            let layer0_block = &auto_regressive_model.layers[0].mamba_block;
            let [conv_dim, _, d_conv] = layer0_block.conv1d.weight.dims();
            let mut caches: Vec<Mamba2BlockCache<B>> = Vec::with_capacity(auto_regressive_model.layers.len());
            for _ in 0..auto_regressive_model.layers.len() {
                let conv = Tensor::zeros(
                    Shape::new([config.batch_size, conv_dim, d_conv]),
                    &train_device,
                );
                let ssm = Tensor::zeros(
                    Shape::new([
                        config.batch_size,
                        layer0_block.nheads(),
                        layer0_block.headdim(),
                        layer0_block.d_state,
                    ]),
                    &train_device,
                );
                let cache = Mamba2BlockCache { conv, ssm };
                caches.push(cache);
            }
            // debug!("e: {epoch}; RAM MIDI data created");

            let patches_maxlen = lanes.channels[0].len();
            let mut max_patch_index = 1;
            for i in 0.. {
                if i + 1 > max_patch_index
                    || i > patches_maxlen
                    || i >= config.max_steps
                {
                    break;
                }

                // the ticks must be patched, then encoded, codebooked into latents and then patched again.
                // those tensors don't yet require grads, but they are still done on the non-autodiff device
                let mut inner_patch_latents = vec![];
                for j in 0..config.inner_patch_dim {
                    let channels_ipatch: Tensor<B::InnerBackend, 3> = prepare_patch(&lanes, i * config.inner_patch_dim + j, &config.outer_io, &train_device);
                    assert_eq!(
                        [16, config.outer_io.patch_dim, config.outer_io.io_dim()],
                        channels_ipatch.dims()
                    );

                    let z_hat: Tensor<B::InnerBackend, 2> = encoder_model.forward(channels_ipatch);
                    let (_probs, z): (_, Tensor<B::InnerBackend, 2>) = codebook_model.forward(z_hat);
                    assert_eq!([16, config.outer_io.latent_dim], z.dims());

                    inner_patch_latents.push(z);
                }
                let inner_patch_latents: Tensor<B::InnerBackend, 3> = Tensor::stack(inner_patch_latents, 1);
                assert_eq!([16, config.inner_patch_dim, config.outer_io.latent_dim], inner_patch_latents.dims());

                // transfer over to the autodiff device
                let patch_latents: Tensor<B, 3> = Tensor::from_data(inner_patch_latents.into_data(), &train_device);

                let (output, caches_) = auto_regressive_model.forward_regression(patch_latents, caches, config.auto_regressive_model.inner_io.clone(), Some(config.chunk_size));
                // detach caches (and unset require_grad)
                // ie. caches should be the same as inputs (not params)
                let mut detached_cache = vec![];
                for cache in caches_ {
                    detached_cache.push(Mamba2BlockCache {
                        // 3.. 2.. 1.. detach!
                        // TODO: detach after require_grad unset may be redundant
                        conv: cache.conv.set_require_grad(false).detach(),
                        ssm: cache.ssm.set_require_grad(false).detach(),
                    });
                }
                caches = detached_cache;

                let f32_loss = output.loss.clone().detach().into_scalar().to_f32();
                let loss: Tensor<B, 1> = output.loss;
                assert_eq!([1], loss.dims());

                // TODO: have an accuracy measure? Or an actual loss decision
                if f32_loss <= 8_000. {
                    max_patch_index += 1;
                }

                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; calculating gradients");
                let grads = loss.backward();
                let grads = burn::optim::GradientsParams::from_grads(grads, &auto_regressive_model);
                let grads_len = grads.len();

                // tensorboard logging
                {
                    let mut log_write: HashMap<String, f32> = HashMap::new();
                    log_write.insert("loss".into(), f32_loss);
                    log_writer.add_scalars(
                        &log_subdir.to_string_lossy().to_string(),
                        &log_write,
                        total_batch_iterations,
                    );
                    // note: tensorboard flush may be delayed
                }

                if print_timing.elapsed() > std::time::Duration::from_secs(5) {
                    print_timing = tokio::time::Instant::now();
                    log::info!(
                        "e: {epoch}; it {}/{max_patch_index}; loss: {:.4}; grads: {grads_len};",
                        i + 1,
                        loss.clone().detach().into_scalar(),
                    );
                }


                // Update the model using the optimizer.
                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; updating model");
                use burn::optim::Optimizer;
                auto_regressive_model = optim.step(config.learning_rate, auto_regressive_model, grads);
                // debug!("e: {epoch}; it {i}/{max_sub_chunk_index}; model updated");


                if checkpoint_timing.elapsed() > tokio::time::Duration::from_mins(15)
                    || total_batch_iterations == 0
                {
                    log::info!("e: {epoch}; saving checkpoint (total it: {total_batch_iterations})");
                    auto_regressive_model
                        .clone()
                        .save_file(
                            artifact_sub_dir
                                .join(&format!("model-epoch-{epoch}-tit-{total_batch_iterations}")),
                            &CompactRecorder::new(),
                        )
                        .expect("Trained model should be saved successfully");
                    log::info!("e: {epoch}; checkpoint saved");
                }
                total_batch_iterations += 1;

                drop(loss);

                if cleanup_timing.elapsed() > std::time::Duration::from_secs(30) {
                    cleanup_timing = tokio::time::Instant::now();
                    let () = B::sync(&device);
                    let () = B::memory_cleanup(&device);
                }
            }
            drop(caches);
            // log::debug!("e: {epoch}; end of epoch");
        }
        log::info!("finished training");


        ()
    });
    let (join1, join2) = tokio::join!(midi_reader_handle, mini_epoch_builder_handle);
    let () = join1??;
    let () = join2??;

    Ok(())
}
