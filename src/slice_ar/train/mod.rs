//! Full-song training pipeline for [`SliceAr`](crate::slice_ar::model::SliceAr).
//!
//! All corpus `.mid` files load into memory as [`SliceSong`] values once at startup. Each epoch shuffles the corpus and groups similar-length songs into
//! mini-batches. Each mini-batch runs in one full-song pass, or in overlapping windows with
//! detached Mamba-3 caches when it exceeds `max_window_slices`.

mod trainer;

use crate::cli::AppArgs;
use crate::slice_ar::model::SliceArConfig;
use crate::song::corpus::{load_corpus, load_slice_song};
use crate::song::slice::{SliceConfig, SliceSong};
use crate::train_harness::RunConfig;
use burn::optim::AdamWConfig;
use burn::prelude::*;
use log::info;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Persisted configuration for a [`SliceAr`](crate::slice_ar::model::SliceAr) training run.
#[derive(Config, Debug)]
pub struct TrainingConfig {
    /// Beat-relative slice parsing and layout config (source of truth for the model).
    pub slice: SliceConfig,

    /// AdamW optimizer configuration.
    pub optimizer: AdamWConfig,

    /// Shared run lifecycle configuration (batch size, epochs, LR, checkpoints, runtime cap).
    #[config(default = "RunConfig::new()")]
    pub run: RunConfig,

    /// Maximum slices per forward/backward window.
    ///
    /// Songs up to this length train in a single full-song pass. Longer songs split into
    /// consecutive overlapping windows that carry Mamba-3 caches with `cache_detach`.
    #[config(default = 512)]
    pub max_window_slices: usize,

    /// Optional cap on consecutive windows trained per song per epoch (`None` trains full songs).
    ///
    /// Setting `Some(1)` trains only the opening `max_window_slices` of each song for fast
    /// architecture checks.
    #[config(default = "None")]
    pub max_windows_per_song: Option<usize>,

    /// Number of initial real slices fed as a seed prefix for the seeded checkpoint render.
    #[config(default = 32)]
    pub sample_seed_slices: usize,

    /// Number of free-run slices generated at each checkpoint render.
    #[config(default = 128)]
    pub sample_max_slices: usize,

    /// Softmax temperature for sampled checkpoint renders.
    #[config(default = 1.0)]
    pub sample_temperature: f32,

    /// Nucleus (top-p) cutoff for sampled checkpoint renders.
    #[config(default = 0.95)]
    pub sample_top_p: f32,

    /// Also emit a teacher-forced render of the sample song at each checkpoint when `true`.
    #[config(default = true)]
    pub sample_teacher_forced: bool,

    /// Call `Device::memory_cleanup()` every `N` training steps (`0` disables cleanup).
    #[config(default = 8)]
    pub vram_cleanup_every: usize,
}

impl TrainingConfig {
    /// Return the start slice index of window `i` under the 1-slice overlap rule.
    pub fn window_start(&self, i: usize) -> usize {
        assert!(
            self.max_window_slices >= 2,
            "max_window_slices must be at least 2"
        );
        i * (self.max_window_slices - 1)
    }
}

/// Entry point for `--stage ar --training`.
pub async fn train(
    config: TrainingConfig,
    model_config: SliceArConfig,
    train_device: Device,
    app_args: &AppArgs,
) -> crate::Result<()> {
    assert_eq!(
        config.slice.max_events_per_slice, model_config.max_events_per_slice,
        "TrainingConfig::slice and SliceArConfig disagree on max_events_per_slice"
    );
    app_args.save_training_config(&config);
    app_args.save_model_config(&model_config);

    let corpus_dir = app_args.corpus();
    let loaded = load_corpus(corpus_dir, &config.slice)?;
    let songs: Vec<SliceSong> = loaded
        .into_iter()
        .filter_map(|(name, song)| {
            if song.len() < 2 {
                info!("Skip short song {name} ({} slices).", song.len());
                None
            } else {
                Some(song)
            }
        })
        .collect();
    assert!(
        !songs.is_empty(),
        "corpus directory {:?} contained no playable MIDI songs",
        corpus_dir
    );

    let total_slices: usize = songs.iter().map(|s| s.len()).sum();
    let max_slices = songs.iter().map(|s| s.len()).max().unwrap_or(0);
    info!(
        "Loaded {} songs ({total_slices} slices total, mean {:.1}, max {max_slices}).",
        songs.len(),
        total_slices as f64 / songs.len() as f64
    );

    let sample_song: Option<SliceSong> = match &config.run.sample_song_file {
        Some(file) => {
            let path = corpus_dir.join(file);
            let song = load_slice_song(&path, &config.slice)?;
            info!(
                "Loaded sample song {file} ({} slices, {} notes).",
                song.len(),
                song.note_count()
            );
            Some(song)
        }
        None => songs.first().cloned(),
    };

    let log_dir = app_args
        .artifacts_path
        .join(format!("{}tensorboard", app_args.prefix()));
    let rng = ChaCha8Rng::seed_from_u64(config.run.seed);

    tokio::task::block_in_place(|| {
        trainer::run_training(
            &config,
            &model_config,
            train_device,
            app_args,
            &log_dir,
            rng,
            songs,
            sample_song,
        );
    });

    Ok(())
}
