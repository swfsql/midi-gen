#![allow(warnings)]

use burn::grad_clipping::GradientClippingConfig;
use burn::prelude::*;
use log::info;
use rmg2k::{
    auto_encoder::{self, note_sequence::NoteSequenceConfig},
    Precision,
};
use midi_gen as rmg2k;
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

    #[allow(dead_code)]
    #[cfg(all(feature = "ndarray", not(feature = "wgpu"), not(feature = "vulkan"), not(
        feature = "cuda"
    )))]
    type MyBackend = burn::backend::NdArray<Precision, i32>;
    #[allow(dead_code)]
    #[cfg(feature = "wgpu")]
    type MyBackend = burn::backend::Wgpu<Precision, i32>;
    #[allow(dead_code)]
    #[cfg(feature = "vulkan")]
    type MyBackend = burn::backend::Vulkan<Precision, i32>;
    #[allow(dead_code)]
    #[cfg(feature = "cuda")]
    type MyBackend = burn::backend::Cuda<Precision, i32>;

    // sanity checks
    {
        // run_quantization().await?;
        // run_note_sequence::<MyBackend>().await?;
        // run_auto_encode::<MyBackend>().await?;
    }

    run_training_auto_encoder::<burn::backend::Autodiff<MyBackend>>().await?;
    // run_training::<burn::backend::Autodiff<MyBackend>>(
    //     "/shared/artifacts/rmg2k-vae-A-00/model-vae-epoch-115-tit-51786",
    // )
    // .await?;
    // run_generation::<MyBackend>(
    //     "/shared/artifacts/rmg2k-vae-A-00/model-vae-epoch-115-tit-51786",
    //     "/shared/artifacts/rmg2k-A-00--13/model-epoch-11882-tit-11881",
    // )
    // .await?;

    info!("finished (success)");
    Ok(())
}
pub const LOAD_FILE: bool = false;

pub async fn run_quantization() -> rmg2k::Result<()> {
    log::info!("started run_quantization()");
    let (mut name, mut conf) = config::auto_encoder::a::train::config_00();
    name = "rmg2k-sanity-quant-A-00".into();
    let () = rmg2k::utils::quantization::quantization(&name, conf).await?;
    log::info!("finished run_quantization()");
    Ok(())
}

pub async fn run_note_sequence<B: Backend>() -> rmg2k::Result<()> {
    log::info!("started run_note_sequence()");
    let (mut name, mut config) = config::auto_encoder::a::train::config_01();
    config.outer_io.patch_dim = 2195;
    name = "rmg2k-sanity-note-sequence-A-01".into();
    let () = rmg2k::utils::note_sequence::note_sequence::<B>(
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

pub async fn run_auto_encode<B: Backend>() -> rmg2k::Result<()> {
    log::info!("started run_auto_encode()");
    let (mut name, config) = config::auto_encoder::a::train::config_01();
    name = "rmg2k-sanity-auto-encode-A-01".into();
    // let auto_encoder_filepath = "/shared/artifacts/rmg2k-vae-A-01--6/model-vae-epoch-178-tit-2327";
    let auto_encoder_filepath = "/shared/artifacts/rmg2k-vae-A-01--7/model-vae-epoch-106-tit-1139";
    let () = rmg2k::utils::auto_encode::auto_encode::<B>(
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

pub async fn run_training_auto_encoder<AutoB: burn::tensor::backend::AutodiffBackend>()
    -> rmg2k::Result<()> {
    log::info!("started run_training_auto_encoder()");
    // let (name, conf) = config::auto_encoder::a::train::config_00();
    let (name, mut conf) = config::auto_encoder::a::train::config_02();
    // conf.outer_io.patch_dim = 2195; // harmony as a single patch
    let () = auto_encoder::train::train::<AutoB>(&name, conf, LOAD_FILE).await?;
    log::info!("finished run_training_auto_encoder()");
    Ok(())
}

pub async fn run_training_auto_regressive<AutoB: burn::tensor::backend::AutodiffBackend>(
    auto_encoder_filename_path: &str,
) -> rmg2k::Result<()> {
    log::info!("started run_training_auto_regressive()");
    let (name, conf) = config::auto_regressive::a::train::config_00(auto_encoder_filename_path);
    let () = auto_regressive::train::train::<AutoB>(&name, conf, LOAD_FILE).await?;
    log::info!("finished run_training_auto_regressive()");
    Ok(())
}

pub async fn run_generation<B: Backend>(
    auto_encoder_filename_path: &str,
    auto_regressive_filename_path: &str,
) -> rmg2k::Result<()> {
    log::info!("started run_generation()");
    let (name, conf) = config::generation::a::generation::config_00(
        auto_encoder_filename_path,
        auto_regressive_filename_path,
    );
    let () = auto_regressive::generation::generate::<B>(&name, conf).await?;
    log::info!("finished run_generation()");
    Ok(())
}
