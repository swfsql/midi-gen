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

/// If `randomize` is set, replace `seed` with a fresh thread-random value and clear the
/// flag. Called by both launchers BEFORE the seed touches the model-init device, so the
/// resolved value drives the whole run and is what `train` persists to the config (a
/// resume then reads back a concrete seed with `randomize_seed = false` and reproduces).
fn resolve_random_seed(seed: &mut u64, randomize: &bool) {
    if *randomize {
        let s = rand::random::<u64>();
        info!("randomize_seed: drew thread-random seed {s}");
        *seed = s;
    }
}

/// Auto-encoder stage: `--training` trains the VQ-VAE; `--inference` reconstructs
/// songs to `.mid`.
async fn ae_launch(app_args: &AppArgs) -> anyhow::Result<()> {
    let mut training_config = app_args
        .load_training_config()
        .unwrap_or_else(config::auto_encoder::a::training_config);
    let model_config = app_args
        .load_model_config()
        .unwrap_or_else(config::auto_encoder::a::model_config);

    // Resolve a randomized seed ONCE here, before it seeds the model-init device, and
    // pin it back into the config (clearing `randomize_seed`) so `train` persists the
    // actual value used and a resume reproduces this exact run.
    resolve_random_seed(
        &mut training_config.run.seed,
        &training_config.run.randomize_seed,
    );

    let mut device = Device::default();
    midi_gen::utils::device::configure_dtype(&mut device);
    device.seed(training_config.run.seed);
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
    let mut training_config = app_args
        .load_training_config()
        .unwrap_or_else(config::auto_regressive::a::training_config);
    let mut model_config = app_args
        .load_model_config()
        .unwrap_or_else(config::auto_regressive::a::model_config);

    // Source of truth for the data layout is the **AE's** OuterConfig (the layout
    // its encoder was trained under); the values baked into the AR config are just
    // placeholders. Load the AE training config and adopt its OuterConfig, then
    // re-apply the knobs the AR is free to choose independently of the AE.
    {
        let ae_training_config: auto_encoder::train::TrainingConfig = app_args
            .load_ae_training_config()
            .expect("no auto-encoder ae-training_config.json found in the AE artifacts directory");
        let ae_model_config: auto_encoder::SoftVqVaeConfig = app_args
            .load_ae_model_config()
            .expect("no auto-encoder ae-model_config.json found in the AE artifacts directory");
        let outer = ae_training_config
            .outer_io
            // Free AR-side knob: the per-tick codec makes the encoder patch_dim-agnostic
            // (it only sets the encoder-chunk / BPTT window, and caches are carried across
            // chunks), so the AR can use the smallest possible patch to minimise the
            // per-forward tick count `inner_patch_dim * patch_dim`.
            .with_patch_dim(1);
        // The AR input width tracks the AE latent dim, and its per-channel categorical
        // head tracks the AE codebook size — both sourced from the trained AE.
        model_config.inner_io = model_config
            .inner_io
            .clone()
            .with_latents_per_channel(outer.latent_dim)
            .with_codebook_size(ae_model_config.codebook.codebook_size);
        // The tied code readout scores per-channel queries against the AE codebook
        // vectors, so the query width IS the AE latent width — sourced here like the
        // rest of the layout instead of hand-syncing the config.
        if model_config.tie_code_unembed {
            model_config.code_factor_dim = Some(outer.latent_dim);
        }
        // The shared input embed is "pure sharing, no bottleneck" only at the AE's
        // actual latent width, so (when enabled) it is sourced here too instead of
        // hand-syncing the config against whichever AE is being trained on.
        if model_config.latent_factor_dim.is_some() {
            model_config.latent_factor_dim = Some(outer.latent_dim);
        }
        assert_eq!(
            16 * outer.latent_dim,
            model_config.inner_io.io_dim(),
            "AR per-tick input width must equal 16 * AE latent_dim"
        );
        assert_eq!(
            16 * ae_model_config.codebook.codebook_size,
            model_config.inner_io.early_output_dim(),
            "AR per-tick output width must equal 16 * AE codebook_size"
        );
        training_config.outer_io = outer;
    }

    // Resolve a randomized seed ONCE here, before it seeds the model-init device, and
    // pin it back into the config (clearing `randomize_seed`) so `train` persists the
    // actual value used and a resume reproduces this exact run.
    resolve_random_seed(
        &mut training_config.run.seed,
        &training_config.run.randomize_seed,
    );

    let mut device = Device::default();
    midi_gen::utils::device::configure_dtype(&mut device);
    device.seed(training_config.run.seed);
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
            training_config.run.seed,
        )
        .await?;
    }
    if !app_args.training && !app_args.inference {
        println!("neither --training nor --inference were enabled");
        println!("{}", midi_gen::cli::HELP);
    }
    Ok(())
}

/// Sanity dumps (no training): currently the V3 hand-frame feasibility analyzer; the
/// earlier diagnostics are commented below — uncomment to re-run (each is its own full
/// corpus parse, so run only what the question at hand needs).
async fn sanity(_app_args: &AppArgs) -> anyhow::Result<()> {
    let tc = config::auto_encoder::a::training_config();
    // V3 hand-frame feasibility: bounded-lookahead set/frame segmentation over the
    // corpus. The ONSETS/EVENT headline is the rare-command kill/green-light number
    // (≳ 10–50 with a small reusable shape vocab = green light for the V3 rework).
    let () =
        midi_gen::utils::frame_analysis::frame_analysis(&tc.note_sequence_config, &tc.outer_io)
            .await?;
    // // stack-grammar dump (one song, fast): eyeball the V2 stacked event serialization
    // // (clock freeze + stack bit + Phase-B held keys) before a run.
    // let () =
    //     midi_gen::utils::stack_dump::stack_dump(&tc.note_sequence_config, &tc.outer_io).await?;
    // // finger-layout band diagnostic: does MovingHand narrow per-finger pitch bands vs
    // // Sticky? Plus the transition-rarity (codebook-demand) grids.
    // let () =
    //     midi_gen::utils::finger_bands::finger_bands(&tc.note_sequence_config, &tc.outer_io).await?;
    // // corpus-wide polyphony scan: how many note-on/off fingers do we need?
    // let () =
    //     midi_gen::utils::finger_count::finger_count(&tc.note_sequence_config, &tc.outer_io).await?;
    // let () =
    //     midi_gen::utils::quantization::quantization("midi_gen-sanity-quant", tc.clone()).await?;
    // let () = midi_gen::utils::note_sequence::note_sequence(
    //     "midi_gen-sanity-note-sequence",
    //     &tc.outer_io,
    //     &tc.note_sequence_config,
    //     1,
    //     tc.run.seed,
    // )
    // .await?;
    Ok(())
}
