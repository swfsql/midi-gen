mod data;
mod trainer;

pub(crate) use data::*;

use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::ChannelsNotes;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::train::{
    midi_reader_worker, smf_to_channels_notes,
};
use crate::auto_encoder::SoftVqVaeConfig;
use crate::auto_regressive::AutoRegressiveConfig;
use crate::cli::AppArgs;
use crate::train_harness::RunConfig;
use burn::optim::AdamWConfig;
use burn::prelude::*;
use midly::Smf;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

/// Training-side configuration for the auto-regressive model.
///
/// The AR **model** config ([`AutoRegressiveConfig`]) is persisted separately
/// (`model_config.json`); the trained auto-encoder is loaded from the
/// `--ae-artifacts-path` directory (its model + `model_config.json`).
#[derive(Config, Debug)]
pub struct TrainingConfig {
    /// Mostly about how ticks are normalized in time and quantized.
    pub note_sequence_config: NoteSequenceConfig,

    /// Configuration needed by the AutoEncoder data pipeline.
    pub outer_io: OuterConfig,

    pub optimizer: AdamWConfig,

    /// Shared run-lifecycle knobs (seed, epochs, LR, checkpoint cadence, runtime cap,
    /// sample song) — see [`RunConfig`]. Persisted as a nested `"run"` JSON object.
    #[config(default = "RunConfig::new()")]
    pub run: RunConfig,

    /// How many inner (latent) timesteps are trained as a sequence (in parallel).
    ///
    /// Each inner timestep refers to the latent representation of a set of an "outer" patch: [`OuterConfig::patch_dim`].
    /// E.g. for `patch_dim`=32 on the AutoEncoder, then 32 quantized ticks become a single latent timestep by the AutoEncoder.
    /// For `inner_patch_dim`=8, then a sequence of 8 latent timestep are trained together as a sequence.
    /// This roughly means that 32*8=256 quantized (outer) ticks would be trained together.
    #[config(default = 8)]
    pub inner_patch_dim: usize,

    /// Maximum amount of mini-batches.
    ///
    /// Each mini-batch sequentially follows from the previous one.
    #[config(default = 1)]
    pub max_consecutive_inner_patches: usize,

    /// Rollout length (ticks, since `patch_dim == 1`) for the periodic generated
    /// `.mid` samples.
    #[config(default = 256)]
    pub sample_max_steps: usize,

    /// How many of the song's real leading ticks to **teacher-force** at the start of
    /// each periodic sample before the AR free-runs. By data construction the first
    /// three are `null`, `instrument`, `song0`, so a value `>= 3` primes the AR with
    /// the instrument selection and the opening note exactly as it was fed during
    /// training — breaking the cold-start silence fixed-point. `0` = free-run from null.
    #[config(default = 3)]
    pub sample_seed_ticks: usize,

    /// Loss weight on **active** (note-carrying) channel-ticks relative to silent
    /// ones (weight `1.0`). Silent channel-ticks are deliberately **not** masked —
    /// the AR must learn to predict silence too — only down-weighted so the abundant
    /// silence doesn't drown the sounding parts. `1.0` = uniform (no-op). Mirrors the
    /// spirit of the AE's gate `note_gate_pos_weight`. See `MiniEpoch::patch_range_ar_weights`.
    #[config(default = 1.0)]
    pub active_channel_loss_weight: f32,

    /// Loss weight on **transition** channel-ticks (content changed vs the previous
    /// tick: onset / release / instrument change) relative to holds (weight `1.0`).
    /// Focuses gradient on the rare musical changes that the trivial persistence
    /// ("copy the previous tick") baseline gets for free. `1.0` = uniform (no-op).
    /// Multiplies with [`Self::active_channel_loss_weight`].
    #[config(default = 1.0)]
    pub transition_loss_weight: f32,

}

pub async fn train(
    training_config: TrainingConfig,
    model_config: AutoRegressiveConfig,
    train_device: Device,
    app_args: &AppArgs,
) -> crate::Result<()> {
    let config = training_config;
    // persist the configs into the artifacts directory.
    app_args.save_training_config(&config);
    app_args.save_model_config(&model_config);

    // the trained auto-encoder lives in the --ae-artifacts-path directory.
    let ae_config: SoftVqVaeConfig = app_args
        .load_ae_model_config::<SoftVqVaeConfig>()
        .expect("no auto-encoder ae-model_config.json found in the AE artifacts directory");

    // stage-prefixed (`ar-tensorboard/`) so the AE and AR runs log to separate dirs.
    let log_dir = app_args
        .artifacts_path
        .join(format!("{}tensorboard", app_args.prefix()));
    std::fs::create_dir_all(&log_dir).ok();

    // Optional fixed seed song for the periodic generated samples: load the exact file
    // once (sorted channels, matching the AR reader's `sort_channels = true`) so every
    // sample is teacher-forced from the same song. `None` falls back to the current
    // batch's first song at generation time.
    // V2 generation seed: the RAW musical-step `ChannelsNotes` (the seed patches are the
    // aligned-grid leading ticks, built by `build_aligned_seed_patches` at sample time).
    let sample_channels: Option<ChannelsNotes> = config.run.sample_song_path.as_ref().map(|p| {
        let bytes = std::fs::read(p).unwrap_or_else(|e| panic!("sample_song_path {p:?}: {e}"));
        let smf = Smf::parse(&bytes)
            .unwrap_or_else(|e| panic!("sample_song_path {p:?}: parse failed: {e}"))
            .make_static();
        log::info!("using fixed generation seed song: {p}");
        smf_to_channels_notes(smf, &config.note_sequence_config, &config.outer_io, true)
    });

    let rng = ChaCha8Rng::seed_from_u64(config.run.seed);

    // a channel for each song, each with 16 parallel streams
    let (songs_tx, songs_rx): (
        async_channel::Sender<ChannelsNotes>,
        async_channel::Receiver<ChannelsNotes>,
    ) = async_channel::bounded::<ChannelsNotes>(2);
    let midi_reader_handle = tokio::spawn(midi_reader_worker(
        config.note_sequence_config.clone(),
        config.outer_io.clone(),
        rng.clone(),
        true,
        true,
        songs_tx,
    ));
    // V2: the AR consumes the RAW musical-step `ChannelsNotes` directly and does its own
    // per-lane stack expansion + global alignment (`build_aligned_ar_song`) — no
    // `mini_epoch_builder_worker` (which prepends the pre-stack null/instrument lead-in the
    // V2 AE never sees).

    let () = tokio::task::block_in_place(move || {
        trainer::run_training(
            &config,
            &model_config,
            ae_config,
            train_device,
            app_args,
            &log_dir,
            rng,
            sample_channels,
            songs_rx,
        )
    });
    // the data workers loop forever; stop them now that training has finished.
    midi_reader_handle.abort();

    Ok(())
}

#[cfg(test)]
mod tests;
