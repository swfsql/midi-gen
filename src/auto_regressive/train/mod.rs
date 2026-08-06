mod data;
mod trainer;
pub(crate) mod z_cache;

pub(crate) use data::*;

use crate::auto_encoder::SoftVqVaeConfig;
use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::note_sequence::ChannelsNotes;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::train::{midi_reader_worker, smf_to_channels_notes};
use crate::auto_regressive::AutoRegressiveConfig;
use crate::cli::AppArgs;
use crate::train_harness::RunConfig;
use burn::optim::AdamWConfig;
use burn::prelude::*;
use midly::Smf;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

/// Knobs for the on-disk cache of AE-encoded latents (see [`z_cache`]).
///
/// The cache makes each song's ~20-40 s GPU encode a once-ever cost instead of a
/// per-revisit one. Both directions default ON; the defaults are the production
/// behaviour, so nothing needs setting in the experiment config.
#[derive(Config, Debug)]
pub struct ZCacheConfig {
    /// Serve `ẑ` from disk when a valid blob exists. `false` = always re-encode (the
    /// pre-cache behaviour), useful for A/B-ing the cache itself.
    #[config(default = true)]
    pub read: bool,
    /// Persist newly-encoded whole-song `ẑ`. `false` = read-only, e.g. when pointing at
    /// a cache directory shared from another run.
    #[config(default = true)]
    pub write: bool,
    /// Soft ceiling on total cached bytes (`0` = unlimited). Past it the cacher stops
    /// writing NEW blobs and logs once; existing entries are kept and still served.
    /// The corpus is ~3.5 GB at `latent_dim = 32`, so this is a safety valve, not a
    /// routine constraint.
    #[config(default = 0)]
    pub max_bytes: u64,
}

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

    /// On-disk cache of the AE-encoded latents (see [`ZCacheConfig`]).
    #[config(default = "ZCacheConfig::new()")]
    pub z_cache: ZCacheConfig,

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
    // per-lane stack expansion + global alignment — no `mini_epoch_builder_worker` (which
    // prepends the pre-stack null/instrument lead-in the V2 AE never sees).

    // ---- ẑ disk cache (see `z_cache`) --------------------------------------------
    // Identity of the (frozen) AE and of the data layout: either changing must invalidate
    // every cached blob, so both are computed once here and carried into the workers.
    let z_cache_ctx = z_cache::ZCacheCtx {
        ae_hash: z_cache::ae_identity_hash(app_args),
        layout_hash: z_cache::layout_hash(&config.note_sequence_config, &config.outer_io),
        latent_dim: config.outer_io.latent_dim,
        dir: app_args
            .artifacts_path
            .join(format!("{}zcache", app_args.prefix())),
        catalog_path: app_args.artifacts_path.join(format!(
            "{}{}",
            app_args.prefix(),
            crate::cli::Z_CACHE_CATALOG_FILE
        )),
        catalog: std::sync::Arc::new(std::sync::Mutex::new(z_cache::ZCacheCatalog::default())),
    };
    std::fs::create_dir_all(&z_cache_ctx.dir).ok();
    {
        // The catalog is the ONLY authority on what is cached — the directory is never
        // scanned. A missing/partial file loads as empty, which just means a cold start.
        let mut catalog = z_cache::ZCacheCatalog::load(&z_cache_ctx.catalog_path);
        log::info!(
            "z_cache: {} songs already cached in {:?} (ae {:016x}, layout {:016x})",
            catalog.len(),
            z_cache_ctx.dir,
            z_cache_ctx.ae_hash,
            z_cache_ctx.layout_hash,
        );
        *z_cache_ctx.catalog.lock().unwrap() = std::mem::take(&mut catalog);
    }
    let needed_global = config.max_consecutive_inner_patches * config.inner_patch_dim;

    // reader → LOADER (cache read + host-side expand/segment/sidecars) → trainer
    let (prep_tx, prep_rx) = async_channel::bounded::<z_cache::PreparedSong>(2);
    let loader_handle = tokio::spawn(z_cache::z_cache_loader_worker(
        z_cache_ctx.clone(),
        config.outer_io.clone(),
        needed_global,
        config.z_cache.read,
        songs_rx,
        prep_tx,
    ));
    // trainer → CACHER (blob write + catalog update)
    let (cache_tx, cache_rx) = async_channel::bounded::<z_cache::CacheWrite>(2);
    let cacher_handle = tokio::spawn(z_cache::z_cacher_worker(
        z_cache_ctx.clone(),
        config.z_cache.max_bytes,
        z_cache::glob_song_names(),
        cache_rx,
    ));

    let () = tokio::task::block_in_place(|| {
        trainer::run_training(
            &config,
            &model_config,
            ae_config,
            train_device,
            app_args,
            &log_dir,
            rng,
            sample_channels,
            prep_rx,
            cache_tx.clone(),
            z_cache_ctx.clone(),
        )
    });
    // The producer-side workers loop forever; stop them now that training has finished.
    midi_reader_handle.abort();
    loader_handle.abort();
    // The CACHER is drained, not aborted: it may still hold a just-encoded whole-song `ẑ`,
    // and the overwhelmingly common exit here is the ~2 h `max_runtime_secs` cap — exactly
    // the moment where discarding a 20-40 s encode would hurt most. Dropping the last
    // sender closes the channel, which ends the worker once its queue is empty.
    drop(cache_tx);
    let _ = cacher_handle.await;

    Ok(())
}

#[cfg(test)]
mod tests;
