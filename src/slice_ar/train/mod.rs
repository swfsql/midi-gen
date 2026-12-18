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
use std::collections::{HashMap, HashSet};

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

    /// File names of songs reserved from training for validation.
    #[config(default = "Vec::new()")]
    pub val_songs: Vec<String>,

    /// Optional map from song file name to style tier index (`0..num_style_tiers`).
    #[config(default = "HashMap::new()")]
    pub song_tiers: HashMap<String, u8>,

    /// Maximum melodic pitch shift in semitones per song per epoch (`0` disables transposition).
    #[config(default = 0)]
    pub transpose_semitones: u8,

    /// Randomly permute active voice indices per song per epoch when `true`.
    #[config(default = false)]
    pub permute_voices: bool,

    /// Probability of dropping a song's style tier to unconditioned during training.
    #[config(default = 0.15)]
    pub style_dropout: f64,

    /// Optional hard limit on total training steps (`None` trains to `num_epochs`).
    #[config(default = "None")]
    pub max_steps: Option<usize>,

    /// Optional slice count for a longer seedless checkpoint render (`0` disables it).
    #[config(default = 0)]
    pub sample_long_slices: usize,

    /// Evaluate the reserved validation split at each checkpoint when `true`.
    #[config(default = true)]
    pub eval_val_at_checkpoints: bool,

    /// Sorted step-length buckets for single-window full-song batching (empty uses fixed windows).
    #[config(default = "Vec::new()")]
    pub length_buckets: Vec<usize>,

    /// Target total steps per mini-batch across [`Self::length_buckets`] (`0` disables bucketing).
    #[config(default = 0)]
    pub batch_slices: usize,
}

impl TrainingConfig {
    /// Return the start slice index of window `i` under the 1-slice overlap rule.
    pub fn window_start(&self, i: usize) -> usize {
        Self::window_start_for(i, self.max_window_slices)
    }

    /// Return the start step index of window `i` for a given `window_len`.
    pub fn window_start_for(i: usize, window_len: usize) -> usize {
        assert!(window_len >= 2, "window_len must be at least 2");
        i * (window_len - 1)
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
    let val_set: HashSet<&str> = config.val_songs.iter().map(String::as_str).collect();
    let tier_of = |name: &str| -> Option<u8> {
        if model_config.num_style_tiers == 0 {
            return None;
        }
        config
            .song_tiers
            .get(name)
            .copied()
            .filter(|&t| (t as usize) < model_config.num_style_tiers)
    };

    let mut train_songs: Vec<(SliceSong, Option<u8>)> = Vec::new();
    let mut val_songs: Vec<(SliceSong, Option<u8>)> = Vec::new();
    for (name, song) in loaded {
        if song.len() < 2 {
            info!("Skip short song {name} ({} slices).", song.len());
            continue;
        }
        let tier = tier_of(&name);
        if val_set.contains(name.as_str()) {
            val_songs.push((song, tier));
        } else {
            train_songs.push((song, tier));
        }
    }
    assert!(
        !train_songs.is_empty(),
        "corpus directory {:?} contained no playable training MIDI songs",
        corpus_dir
    );

    let total_slices: usize = train_songs.iter().map(|(s, _)| s.len()).sum();
    let max_slices = train_songs.iter().map(|(s, _)| s.len()).max().unwrap_or(0);
    let val_slices: usize = val_songs.iter().map(|(s, _)| s.len()).sum();
    info!(
        "Loaded {} train songs ({total_slices} slices, mean {:.1}, max {max_slices}) and {} val songs ({val_slices} slices).",
        train_songs.len(),
        total_slices as f64 / train_songs.len() as f64,
        val_songs.len()
    );

    let sample_song: Option<(SliceSong, Option<u8>)> = match &config.run.sample_song_file {
        Some(file) => {
            let path = corpus_dir.join(file);
            let song = load_slice_song(&path, &config.slice)?;
            let tier = tier_of(file);
            info!(
                "Loaded sample song {file} ({} slices, {} notes, tier {tier:?}).",
                song.len(),
                song.note_count()
            );
            Some((song, tier))
        }
        None => val_songs
            .first()
            .cloned()
            .or_else(|| train_songs.first().cloned()),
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
            train_songs,
            val_songs,
            sample_song,
        );
    });

    Ok(())
}
