//! The binary. `--stage` selects the task:
//!
//! - `ar` (the default): `--training` trains the io autoregressor, `--inference` generates
//!   `.mid` files, and `--lane-diag` dumps the logits of one span of a checkpoint. The dump
//!   returns before training, so it cannot change a run.
//! - `sanity`: a corpus diagnostic, with no training. It runs the hand-frame analysis of
//!   `utils::frame_analysis`. The other diagnostics are comments in `sanity`. To run one, remove
//!   its comment marks. Each one parses the whole corpus.
//!
//! The configs come from the run directory (`--artifacts-path`) when it holds them. Else they
//! come from the experiment config (`_main::config::auto_regressive::a`). `ar_launch` copies the
//! io layout of the training config into the model config.

use burn::prelude::*;
use log::info;
use midi_gen::auto_regressive;
use midi_gen::cli::{AppArgs, Stage};
pub mod _main;
use _main::config;

// note: worker threads must be higher than 1.
#[tokio::main(worker_threads = 4)]
async fn main() -> anyhow::Result<()> {
    let () = pretty_env_logger::formatted_timed_builder()
        .filter(Some("midi_gen"), log::LevelFilter::Info)
        .init();
    info!("init");

    let app_args = AppArgs::parse()?;
    app_args.create_artifact_dir();

    match app_args.stage {
        Stage::Ar => ar_launch(&app_args).await?,
        Stage::Sanity => sanity(&app_args).await?,
    }

    info!("finished (success)");
    Ok(())
}

/// If `randomize` is set, replace `seed` with a fresh thread-random value and clear the flag.
/// Called by the launcher BEFORE the seed touches the model-init device, so the resolved
/// value drives the whole run and is what `train` persists to the config (a resume then reads
/// back a concrete seed with `randomize_seed = false` and reproduces).
fn resolve_random_seed(seed: &mut u64, randomize: &bool) {
    if *randomize {
        let s = rand::random::<u64>();
        info!("randomize_seed: drew thread-random seed {s}");
        *seed = s;
    }
}

/// The model stage: `--training` trains the io autoregressor; `--inference` generates `.mid`.
async fn ar_launch(app_args: &AppArgs) -> anyhow::Result<()> {
    let mut training_config = app_args
        .load_training_config()
        .unwrap_or_else(config::auto_regressive::a::training_config);
    let mut model_config = app_args
        .load_model_config()
        .unwrap_or_else(config::auto_regressive::a::model_config);

    // The io layout's source of truth is the TRAINING config (it drives the data pipeline);
    // the model adopts it here, so the two configs can never drift apart.
    model_config = model_config.with_io_layout(&training_config.io);

    // Resolve a randomized seed ONCE here, before it seeds the model-init device, and pin it
    // back into the config (clearing `randomize_seed`) so `train` persists the actual value
    // used and a resume reproduces this exact run.
    resolve_random_seed(
        &mut training_config.run.seed,
        &training_config.run.randomize_seed,
    );

    let mut device = Device::default();
    midi_gen::utils::device::configure_dtype(&mut device);
    device.seed(training_config.run.seed);
    // gradient checkpointing: recompute memory-bound activations during backward instead of
    // caching them, trading compute for lower peak VRAM (the 4.6GB cap).
    let train_device = device.clone().autodiff().gradient_checkpointing();

    // Diagnostic dump (BACKLOG.md open item 1): reads the checkpoint, writes one
    // teacher-forced span's per-lane logits, exits. Before training, so it can never touch a run.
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
        println!("neither --training nor --inference were enabled");
        println!("{}", midi_gen::cli::HELP);
    }
    Ok(())
}

/// Sanity dumps (no training): currently the V3 hand-frame feasibility analyzer; the earlier
/// diagnostics are commented below — uncomment to re-run (each is its own full corpus parse,
/// so run only what the question at hand needs).
async fn sanity(app_args: &AppArgs) -> anyhow::Result<()> {
    let tc = config::auto_regressive::a::training_config();
    let corpus = app_args.corpus();
    // V3 hand-frame feasibility: bounded-lookahead set/frame segmentation over the corpus.
    let () =
        midi_gen::utils::frame_analysis::frame_analysis(corpus, &tc.note_sequence_config, &tc.io)
            .await?;
    // // stack-grammar dump (one song, fast): eyeball the stacked event serialization (clock
    // // freeze + stack bit + Phase-B held keys) before a run.
    // let () = midi_gen::utils::stack_dump::stack_dump(corpus, &tc.note_sequence_config, &tc.io).await?;
    // // finger-layout band diagnostic: does MovingHand narrow per-finger pitch bands vs
    // // Sticky? Plus the transition-rarity grids.
    // let () = midi_gen::utils::finger_bands::finger_bands(corpus, &tc.note_sequence_config, &tc.io).await?;
    // // corpus-wide polyphony scan: how many note-on fingers do we need?
    // let () = midi_gen::utils::finger_count::finger_count(corpus, &tc.note_sequence_config, &tc.io).await?;
    Ok(())
}
