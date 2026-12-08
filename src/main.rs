//! The binary. `--stage` selects the task:
//!
//! - `ar` (the default): `--training` trains the io autoregressor, `--inference` generates
//!   `.mid` files, and `--lane-diag` dumps the logits of one span of a checkpoint. The dump
//!   returns before training, so it cannot change a run.
//! - `sanity`: a corpus diagnostic, with no training. It runs the hand-frame analysis of
//!   `utils::frame_analysis`. The other diagnostics are comments in `sanity`. To run one, remove
//!   its comment marks. Most of them parse the whole corpus.
//!
//! The configs come from the run directory (`--artifacts-path`) when it holds them. Else they
//! come from the experiment config (`_main::config::auto_regressive::a`). `ar_launch` copies the
//! io layout of the training config into the model config.

use burn::prelude::*;
use log::info;
use midi_gen::auto_regressive;
use midi_gen::cli::{AppArgs, Stage};
/// The experiment configs. Only the binary uses them.
pub mod _main;
use _main::config;

// The number of worker threads must be more than 1.
#[tokio::main(worker_threads = 4)]
async fn main() -> anyhow::Result<()> {
    let () = pretty_env_logger::formatted_timed_builder()
        .filter(Some("midi_gen"), log::LevelFilter::Info)
        .init();
    info!("The program starts.");

    let app_args = AppArgs::parse()?;
    app_args.create_artifact_dir();

    match app_args.stage {
        Stage::Ar => ar_launch(&app_args).await?,
        Stage::Sanity => sanity(&app_args).await?,
    }

    info!("The program finished with success.");
    Ok(())
}

/// If `randomize` is set, replace `seed` with a new thread-random value. The flag stays set.
///
/// The launcher calls it BEFORE the seed reaches the model-init device. Thus the drawn value
/// drives the whole run, and `train` persists it to the config. The persisted config also
/// keeps `randomize_seed = true`, so each relaunch draws a new seed.
fn resolve_random_seed(seed: &mut u64, randomize: &bool) {
    if *randomize {
        let s = rand::random::<u64>();
        info!("randomize_seed is set. The new thread-random seed is {s}.");
        *seed = s;
    }
}

/// The model stage. `--training` trains the io autoregressor, and `--inference` generates
/// `.mid` files.
async fn ar_launch(app_args: &AppArgs) -> anyhow::Result<()> {
    let mut training_config = app_args
        .load_training_config()
        .unwrap_or_else(config::auto_regressive::a::training_config);
    let mut model_config = app_args
        .load_model_config()
        .unwrap_or_else(config::auto_regressive::a::model_config);

    // The TRAINING config is the source of truth of the io layout, because it drives the data
    // pipeline. The model takes the layout here, so the two configs cannot drift apart.
    model_config = model_config.with_io_layout(&training_config.io);

    // Resolve a randomized seed ONCE here, before it seeds the model-init device. The drawn
    // value goes into the config, so `train` persists the value that the run uses.
    // `randomize_seed` stays set, so a relaunch draws a new seed.
    resolve_random_seed(
        &mut training_config.run.seed,
        &training_config.run.randomize_seed,
    );

    let mut device = Device::default();
    midi_gen::utils::device::configure_dtype(&mut device);
    device.seed(training_config.run.seed);
    // Gradient checkpointing: the backward recomputes the memory-bound activations, and does
    // not keep them. It spends compute to lower the peak VRAM (the 4.6GB cap).
    let train_device = device.clone().autodiff().gradient_checkpointing();

    // The diagnostic dump (BACKLOG.md open item 1). It reads the checkpoint, writes the
    // per-lane logits of one teacher-forced span and of one free run, then returns. It runs
    // before training, so it cannot change a run.
    if app_args.lane_diag {
        let () = tokio::task::block_in_place(|| {
            auto_regressive::generation::lane_diag::lane_diag(
                model_config.clone(),
                &training_config,
                device.clone(),
                app_args,
            )
        })?;
        return Ok(());
    }

    if app_args.training {
        auto_regressive::train::train(
            training_config.clone(),
            model_config.clone(),
            train_device.clone(),
            app_args,
        )
        .await?;
    }
    if app_args.inference {
        auto_regressive::generation::generate(
            model_config.clone(),
            training_config.note_sequence_config.clone(),
            training_config.io.clone(),
            device.clone(),
            app_args,
            config::generation::a::MAX_TICKS,
            config::generation::a::ITEMS,
            training_config.run.seed,
        )
        .await?;
    }
    if !app_args.training && !app_args.inference && !app_args.lane_diag {
        println!("No task flag is set: --training, --inference or --lane-diag.");
        println!("{}", midi_gen::cli::HELP);
    }
    Ok(())
}

/// The sanity dumps, with no training. It runs the hand-frame analysis. The other diagnostics
/// are comments below. To run one, remove its comment marks. Most of them parse the whole
/// corpus, so run only what the question needs.
async fn sanity(app_args: &AppArgs) -> anyhow::Result<()> {
    let tc = config::auto_regressive::a::training_config();
    let corpus = app_args.corpus();
    // The hand-frame analysis: it segments the corpus into sets and hand frames, with a
    // bounded look-ahead.
    let () =
        midi_gen::utils::frame_analysis::frame_analysis(corpus, &tc.note_sequence_config, &tc.io)
            .await?;
    // // The dump of the stacked grammar (one song, fast). Read the stacked serialization
    // // (clock freeze, stack bit and held keys) before a run.
    // let () = midi_gen::utils::stack_dump::stack_dump(corpus, &tc.note_sequence_config, &tc.io).await?;
    // // The band diagnostic of the finger layout. It compares the pitch band of each finger
    // // under MovingHand and under Sticky. It also gives the rarity grids of `finger_bands`.
    // let () = midi_gen::utils::finger_bands::finger_bands(corpus, &tc.note_sequence_config, &tc.io).await?;
    // // The polyphony scan of the whole corpus: the number of note-on fingers that it needs.
    // let () = midi_gen::utils::finger_count::finger_count(corpus, &tc.note_sequence_config, &tc.io).await?;
    Ok(())
}
