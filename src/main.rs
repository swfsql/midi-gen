//! The midi-gen binary. `--stage` selects the task:
//!
//! - `ar` (default): `--training` trains [`SliceAr`](midi_gen::slice_ar::model::SliceAr) and
//!   `--inference` generates `.mid` songs.
//! - `sanity`: parses the corpus and prints a beat-relative slice census without training.

use burn::prelude::*;
use log::info;
use midi_gen::cli::{AppArgs, Stage};
use midi_gen::slice_ar;
use midi_gen::song::corpus::load_corpus;

/// Experiment configs (binary-only).
pub mod _main;
use _main::config;

#[tokio::main(worker_threads = 4)]
async fn main() -> anyhow::Result<()> {
    let () = pretty_env_logger::formatted_timed_builder()
        .filter(Some("midi_gen"), log::LevelFilter::Info)
        .init();
    info!("Start midi-gen.");

    let app_args = AppArgs::parse()?;
    app_args.create_artifact_dir();

    match app_args.stage {
        Stage::Ar => ar_launch(&app_args).await?,
        Stage::Sanity => sanity(&app_args)?,
    }

    info!("Finished with success.");
    Ok(())
}

/// Replace `seed` with a fresh random seed when `randomize` is `true`.
fn resolve_random_seed(seed: &mut u64, randomize: bool) {
    if randomize {
        let s = rand::random::<u64>();
        info!("randomize_seed is set. New seed: {s}.");
        *seed = s;
    }
}

/// Run `--training` and/or `--inference` for `--stage ar`.
async fn ar_launch(app_args: &AppArgs) -> anyhow::Result<()> {
    let mut training_config = app_args
        .load_training_config()
        .unwrap_or_else(config::auto_regressive::a::training_config);
    let mut model_config = app_args
        .load_model_config()
        .unwrap_or_else(config::auto_regressive::a::model_config);

    // TrainingConfig::slice is the source of truth for the slice layout.
    model_config = model_config.with_slice_layout(&training_config.slice);

    resolve_random_seed(
        &mut training_config.run.seed,
        training_config.run.randomize_seed,
    );

    let mut device = Device::default();
    midi_gen::utils::device::configure_dtype(&mut device);
    device.seed(training_config.run.seed);
    let train_device = device.clone().autodiff().gradient_checkpointing();

    if app_args.training {
        slice_ar::train::train(
            training_config.clone(),
            model_config.clone(),
            train_device,
            app_args,
        )
        .await?;
    }
    if app_args.inference {
        slice_ar::generation::generate(
            model_config,
            training_config.slice,
            device,
            app_args,
            config::generation::a::MAX_SLICES,
            config::generation::a::ITEMS,
            config::generation::a::TEMPERATURE,
            config::generation::a::TOP_P,
            training_config.run.seed,
        )
        .await?;
    }
    if !app_args.training && !app_args.inference {
        println!("No task flag is set: --training or --inference.");
        println!("{}", midi_gen::cli::HELP);
    }
    Ok(())
}

/// Parse the corpus and print slice length, event density, and overflow statistics.
fn sanity(app_args: &AppArgs) -> anyhow::Result<()> {
    let slice_cfg = config::auto_regressive::a::slice();
    let songs = load_corpus(app_args.corpus(), &slice_cfg)?;
    if songs.is_empty() {
        println!("No .mid files found in {:?}.", app_args.corpus());
        return Ok(());
    }

    let mut lengths: Vec<usize> = songs.iter().map(|(_, s)| s.len()).collect();
    lengths.sort_unstable();
    let n = lengths.len();
    let total_slices: usize = lengths.iter().sum();
    let total_events: usize = songs.iter().map(|(_, s)| s.event_count()).sum();
    let total_notes: usize = songs.iter().map(|(_, s)| s.note_count()).sum();
    let wait_slices: usize = songs
        .iter()
        .flat_map(|(_, s)| s.slices.iter())
        .filter(|sl| sl.events.is_empty())
        .count();
    let overflow_slices: usize = songs
        .iter()
        .flat_map(|(_, s)| s.slices.iter().skip(1))
        .filter(|sl| sl.delta == 0)
        .count();
    let mut ev_counts: Vec<usize> = songs
        .iter()
        .flat_map(|(_, s)| s.slices.iter())
        .map(|sl| sl.events.len())
        .collect();
    ev_counts.sort_unstable();
    let max_ev_in_slice = ev_counts.last().copied().unwrap_or(0);
    let ev_pct = |p: usize| ev_counts[((ev_counts.len() - 1) * p) / 100];

    let pct = |p: usize| lengths[((n - 1) * p) / 100];
    println!("Corpus: {n} songs (ppq={}, max_events_per_slice={})", slice_cfg.ppq, slice_cfg.max_events_per_slice);
    println!(
        "Slices/song: min {}, p50 {}, p90 {}, p95 {}, max {}, mean {:.1}",
        lengths[0],
        pct(50),
        pct(90),
        pct(95),
        lengths[n - 1],
        total_slices as f64 / n as f64
    );
    println!(
        "Events/slice: p50 {}, p90 {}, p95 {}, p99 {}, max {}, mean {:.2} (wait slices: {}, overflow slices: {})",
        ev_pct(50),
        ev_pct(90),
        ev_pct(95),
        ev_pct(99),
        max_ev_in_slice,
        total_events as f64 / total_slices.max(1) as f64,
        wait_slices,
        overflow_slices
    );
    println!("Total slices: {total_slices}, total events: {total_events}, total notes: {total_notes}");

    let mut voices: Vec<usize> = songs.iter().map(|(_, s)| s.roster.active_count()).collect();
    voices.sort_unstable();
    let v_pct = |p: usize| voices[((n - 1) * p) / 100];
    println!(
        "Roster voices/song: min {}, p50 {}, p90 {}, max {}",
        voices[0],
        v_pct(50),
        v_pct(90),
        voices[n - 1]
    );
    Ok(())
}
