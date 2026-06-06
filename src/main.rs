#![allow(warnings)]

use burn::grad_clipping::GradientClippingConfig;
use burn::prelude::*;
use log::info;
use midi_gen::{
    auto_encoder::{self, note_sequence::NoteSequenceConfig},
    Precision,
};
use soundfont::SoundFont2;
pub mod _main;

use _main::config;
use midi_gen::auto_regressive;

// note: worker threads must be higher than 1.
#[tokio::main(worker_threads = 4)]
async fn main() -> anyhow::Result<()> {
    let () = pretty_env_logger::formatted_timed_builder()
        // .filter(Some("midi_gen"), log::LevelFilter::Error)
        .filter(Some("midi_gen"), log::LevelFilter::Info)
        // .filter(Some("midi_gen"), log::LevelFilter::Debug)
        .init();
    info!("init");

    // let sf = std::fs::read("/shared/data/soundfont/Older RuneScape.sf2")?;
    // let mut cursor = std::io::Cursor::new(sf);
    // #[allow(unused_variables)]
    // let sf2 = soundfont::SoundFont2::load(&mut cursor)?;

    // sanity checks
    {
        // run_quantization().await?;
        // run_note_sequence::<MyBackend>().await?;
        // run_auto_encode::<MyBackend>().await?;
    }

    run_training_auto_encoder().await?;
    // run_training(
    //     "/shared/artifacts/midi_gen-vae-A-00/model-vae-epoch-115-tit-51786",
    // )
    // .await?;
    // run_generation(
    //     "/shared/artifacts/midi_gen-vae-A-00/model-vae-epoch-115-tit-51786",
    //     "/shared/artifacts/midi_gen-A-00--13/model-epoch-11882-tit-11881",
    // )
    // .await?;

    info!("finished (success)");
    Ok(())
}
pub const LOAD_FILE: bool = false;

pub async fn run_quantization() -> midi_gen::Result<()> {
    log::info!("started run_quantization()");
    let (mut name, mut conf) = config::auto_encoder::a::train::config_00();
    name = "midi_gen-sanity-quant-A-00".into();
    let () = midi_gen::utils::quantization::quantization(&name, conf).await?;
    log::info!("finished run_quantization()");
    Ok(())
}

pub async fn run_note_sequence() -> midi_gen::Result<()> {
    log::info!("started run_note_sequence()");
    let (mut name, mut config) = config::auto_encoder::a::train::config_01();
    config.outer_io.patch_dim = 2195;
    name = "midi_gen-sanity-note-sequence-A-01".into();
    let () = midi_gen::utils::note_sequence::note_sequence(
        &name,
        &config.outer_io,
        &config.note_sequence_config,
        1,
        config.seed,
    )
        .await?;
    log::info!("finished run_note_sequence()");
    Ok(())
}

pub async fn run_auto_encode() -> midi_gen::Result<()> {
    log::info!("started run_auto_encode()");
    let (mut name, config) = config::auto_encoder::a::train::config_01();
    name = "midi_gen-sanity-auto-encode-A-01".into();
    // let auto_encoder_filepath = "/shared/artifacts/midi_gen-vae-A-01--6/model-vae-epoch-178-tit-2327";
    let auto_encoder_filepath = "/shared/artifacts/midi_gen-vae-A-01--7/model-vae-epoch-106-tit-1139";
    let () = midi_gen::utils::auto_encode::auto_encode(
        &name,
        &config.model,
        auto_encoder_filepath,
        &config.outer_io,
        &config.note_sequence_config,
        1,
        config.seed,
    )
        .await?;
    log::info!("finished run_auto_encode()");
    Ok(())
}

pub async fn run_training_auto_encoder()
    -> midi_gen::Result<()> {
    log::info!("started run_training_auto_encoder()");
    // let (name, conf) = config::auto_encoder::a::train::config_00();
    let (name, mut conf) = config::auto_encoder::a::train::config_02();
    // conf.outer_io.patch_dim = 2195; // harmony as a single patch
    let () = auto_encoder::train::train(&name, conf, LOAD_FILE).await?;
    log::info!("finished run_training_auto_encoder()");
    Ok(())
}

pub async fn run_training_auto_regressive(
    auto_encoder_filename_path: &str,
) -> midi_gen::Result<()> {
    log::info!("started run_training_auto_regressive()");
    let (name, conf) = config::auto_regressive::a::train::config_00(auto_encoder_filename_path);
    let () = auto_regressive::train::train(&name, conf, LOAD_FILE).await?;
    log::info!("finished run_training_auto_regressive()");
    Ok(())
}

pub async fn run_generation(
    auto_encoder_filename_path: &str,
    auto_regressive_filename_path: &str,
) -> midi_gen::Result<()> {
    log::info!("started run_generation()");
    let (name, conf) = config::generation::a::generation::config_00(
        auto_encoder_filename_path,
        auto_regressive_filename_path,
    );
    let () = auto_regressive::generation::generate(&name, conf).await?;
    log::info!("finished run_generation()");
    Ok(())
}
