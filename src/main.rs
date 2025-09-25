use burn::prelude::*;
use burn_mamba::mamba2_block::Mamba2BlockConfig;
use log::{debug, info};
use mambascape::ModelConfig;
use mambascape::Precision;
use mambascape::model::PreOutputConfig;
use mambascape::train::TrainingConfig;
use midly::Smf;
use midly::num::*;
use soundfont::{
    SoundFont2,
    raw::{
        ControllerPalette, GeneralPalette, GeneratorType, ModulatorSource, ModulatorTransform,
        SourceDirection, SourcePolarity, SourceType,
    },
};
use std::collections::HashSet;

fn main() -> anyhow::Result<()> {
    let () = pretty_env_logger::formatted_timed_builder()
        // .filter(Some("mambascape"), log::LevelFilter::Error)
        .filter(Some("mambascape"), log::LevelFilter::Info)
        // .filter(Some("mambascape"), log::LevelFilter::Debug)
        .init();
    info!("init");

    let mut sf = std::fs::read("/shared/data/soundfont/Older RuneScape.sf2")?;
    let mut cursor = std::io::Cursor::new(sf);
    let sf2 = soundfont::SoundFont2::load(&mut cursor)?;

    // mambascape::statistics::gen_sf2_statistics(&sf2)?;
    // mambascape::statistics::gen_midi_statistics()?;

    #[cfg(feature = "ndarray")]
    type MyBackend = burn::backend::NdArray<Precision, i32>;
    #[cfg(feature = "wgpu")]
    type MyBackend = burn::backend::Wgpu<Precision, i32>;
    #[cfg(feature = "cuda")]
    type MyBackend = burn::backend::Cuda<Precision, i32>;

    // run::<MyBackend, burn::backend::Autodiff<MyBackend>>(&sf2)?;
    run_training::<MyBackend, burn::backend::Autodiff<MyBackend>>(&sf2)?;

    // gen_data("TODO")?;
    info!("finished (success)");
    Ok(())
}

pub fn run<B: Backend, AutoB: burn::tensor::backend::AutodiffBackend>(
    sf2: &SoundFont2,
) -> anyhow::Result<()> {
    log::info!("started run()");
    //let device: <B as Backend>::Device = Default::default();
    //let train_device: <AutoB as Backend>::Device = Default::default();

    let mut f = 0;
    for entry in glob::glob("/shared/data/runescape/*.mid")? {
        f += 1;

        let path = entry?;
        let filename = path.file_name().unwrap().to_string_lossy();
        let bytes = std::fs::read(&path)?;
        let smf = Smf::parse(&bytes)?;

        log::info!("{f} filename: {filename}");
        let data = mambascape::gen_data(&sf2, &smf)?;
        log::info!("{f} filename: {filename} data generated");
        // let (tensors, loss_masks): (Vec<_>, Vec<_>) =
        //     data.iter().map(|data| data.to_tensor::<B>(&device)).unzip();
        // let tensors = Tensor::stack::<2>(tensors, 0);
        // let loss_masks = Tensor::stack::<2>(loss_masks, 0);
        // assert_eq!(tensors.dims()[1], 64);
        // assert_eq!(loss_masks.dims()[1], 64);
        // log::info!("{f} filename: {filename} data to tensor ok");
        // log::info!("tensors: {tensors}");

        // break;
    }
    Ok(())
}

// 3.2 KB | 750-250 MB VRAM
fn config_01() -> (String, usize, Mamba2BlockConfig) {
    (
        "mambascape-01".into(),
        1, // layers
        Mamba2BlockConfig::new(2) // d_model
            .with_d_state(2)
            .with_d_conv(2)
            .with_expand(2)
            .with_headdim(2)
            .with_ngroups(1)
            .with_has_proj_bias(true)
    )
}

// 1 MB | 5840-250 MB VRAM @ chunk=256
fn config_02() -> (String, usize, Mamba2BlockConfig) {
    (
        "mambascape-02".into(),
        8, // layers
        Mamba2BlockConfig::new(16) // d_model
            .with_d_state(16)
            .with_d_conv(4)
            .with_expand(2)
            .with_headdim(4)
            .with_ngroups(1)
            .with_has_proj_bias(true)
    )
}

// X KB | X-250 MB VRAM
fn config_03() -> (String, usize, Mamba2BlockConfig) {
    (
        "mambascape-03".into(),
        16, // layers
        Mamba2BlockConfig::new(64) // d_model
            .with_d_state(32)
            .with_d_conv(4)
            .with_expand(2)
            .with_headdim(8)
            .with_ngroups(1)
            .with_has_proj_bias(true)
    )
}

pub fn run_training<B: Backend, AutoB: burn::tensor::backend::AutodiffBackend>(
    sf2: &SoundFont2,
) -> anyhow::Result<()> {
    log::info!("started run_training()");
    //let device: <B as Backend>::Device = Default::default();
    //let train_device: <AutoB as Backend>::Device = Default::default();

    // let mamba_block_config = Mamba2BlockConfig::new(8)
    //     .with_d_state(16)
    //     .with_d_conv(4)
    //     .with_expand(2)
    //     .with_headdim(4)
    //     .with_ngroups(1)
    //     .with_has_proj_bias(true);

    let config = config_03();

    let () = mambascape::train::train::<AutoB>(
        &config.0,
        TrainingConfig::new(
            ModelConfig::new(PreOutputConfig::new(), config.1, config.2),
            burn::optim::AdamConfig::new(),
        ),
        //train_device,
    );

    Ok(())
}
