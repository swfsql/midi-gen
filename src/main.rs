#![allow(warnings)]

use burn::prelude::*;
use log::info;
use midi_gen::cli::{AppArgs, Stage};
use midi_gen::{auto_encoder, auto_regressive};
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
        Stage::Ae => ae_launch(&app_args).await?,
        Stage::Ar => ar_launch(&app_args).await?,
        Stage::Sanity => sanity(&app_args).await?,
    }

    info!("finished (success)");
    Ok(())
}

/// Auto-encoder stage: `--training` trains the VQ-VAE; `--inference` reconstructs
/// songs to `.mid`.
async fn ae_launch(app_args: &AppArgs) -> anyhow::Result<()> {
    let training_config = app_args
        .load_training_config()
        .unwrap_or_else(config::auto_encoder::a::training_config);
    let model_config = app_args
        .load_model_config()
        .unwrap_or_else(config::auto_encoder::a::model_config);

    let mut device = Device::default();
    midi_gen::utils::device::configure_dtype(&mut device);
    device.seed(training_config.seed);
    // gradient checkpointing: recompute memory-bound activations during backward
    // instead of caching them, trading compute for lower peak VRAM (the 4.6GB cap).
    let train_device = device.clone().autodiff().gradient_checkpointing();

    if app_args.training {
        auto_encoder::train::train(
            training_config.clone(),
            model_config.clone(),
            train_device.clone(),
            app_args,
        )
        .await?;
    }
    if app_args.inference {
        auto_encoder::train::infer(
            training_config.clone(),
            model_config.clone(),
            device.clone(),
            app_args,
            2, // songs to reconstruct
        )
        .await?;
    }
    if !app_args.training && !app_args.inference {
        println!("neither --training nor --inference were enabled");
        println!("{}", midi_gen::cli::HELP);
    }
    Ok(())
}

/// Auto-regressive stage: `--training` trains the AR model (loading the trained
/// auto-encoder from `--ae-artifacts-path`); `--inference` generates `.mid`.
async fn ar_launch(app_args: &AppArgs) -> anyhow::Result<()> {
    let training_config = app_args
        .load_training_config()
        .unwrap_or_else(config::auto_regressive::a::training_config);
    let model_config = app_args
        .load_model_config()
        .unwrap_or_else(config::auto_regressive::a::model_config);

    let mut device = Device::default();
    midi_gen::utils::device::configure_dtype(&mut device);
    device.seed(training_config.seed);
    // gradient checkpointing: recompute memory-bound activations during backward
    // instead of caching them, trading compute for lower peak VRAM (the 4.6GB cap).
    let train_device = device.clone().autodiff().gradient_checkpointing();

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
            training_config.outer_io.clone(),
            device.clone(),
            app_args,
            config::generation::a::MAX_STEPS,
            config::generation::a::ITEMS,
            training_config.seed,
        )
        .await?;
    }
    if !app_args.training && !app_args.inference {
        println!("neither --training nor --inference were enabled");
        println!("{}", midi_gen::cli::HELP);
    }
    Ok(())
}

/// Sanity dumps: finger-count diagnostic + quantization + note-sequence
/// round-trips (no training).
async fn sanity(_app_args: &AppArgs) -> anyhow::Result<()> {
    let tc = config::auto_encoder::a::training_config();
    // corpus-wide polyphony scan: how many note-on/off fingers do we need?
    let () = midi_gen::utils::finger_count::finger_count(&tc.note_sequence_config, &tc.outer_io)
        .await?;
    let () = midi_gen::utils::quantization::quantization("midi_gen-sanity-quant", tc.clone()).await?;
    let () = midi_gen::utils::note_sequence::note_sequence(
        "midi_gen-sanity-note-sequence",
        &tc.outer_io,
        &tc.note_sequence_config,
        1,
        tc.seed,
    )
    .await?;
    Ok(())
}
