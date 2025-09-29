use burn::nn::Linear;
use burn::nn::LinearConfig;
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
    run_training::<burn::backend::Autodiff<MyBackend>>(&sf2)?;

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

// 100 KB | 1100 MB VRAM
fn config_03() -> (String, usize, usize, usize, usize, usize, Mamba2BlockConfig) {
    (
        "mambascape-03".into(),
        2,   // num_epochs
        16,  // layers
        32,  // batch_size
        128, // seq_len
        32,  // chunk_size
        Mamba2BlockConfig::new(16) // d_model
            .with_d_state(16)
            .with_d_conv(4)
            .with_expand(2)
            .with_headdim(4)
            .with_ngroups(1)
            .with_has_proj_bias(true),
    )
}

// 9.5 MB | 4.0 GB VRAM
fn config_04() -> (String, usize, usize, usize, usize, usize, Mamba2BlockConfig) {
    (
        "mambascape-04".into(),
        20000, // num_epochs
        20,    // layers
        16,    // batch_size
        128,   // seq_len
        32,    // chunk_size
        Mamba2BlockConfig::new(192) // d_model
            .with_d_state(32)
            .with_d_conv(4)
            .with_expand(2)
            .with_headdim(8)
            .with_ngroups(1)
            .with_has_proj_bias(true),
    )
}

// 8.6 MB | 5 GB VRAM
fn config_05() -> (String, usize, usize, usize, usize, usize, Mamba2BlockConfig) {
    (
        "mambascape-05".into(),
        2,   // num_epochs
        10,  // layers
        12,  // batch_size
        128, // seq_len
        32,  // chunk_size
        Mamba2BlockConfig::new(256) // d_model
            .with_d_state(48)
            .with_d_conv(4)
            .with_expand(2)
            .with_headdim(8)
            .with_ngroups(1)
            .with_has_proj_bias(true),
    )
}

pub fn run_training<AutoB: burn::tensor::backend::AutodiffBackend>(
    sf2: &SoundFont2,
) -> anyhow::Result<()> {
    log::info!("started run_training()");

    let (sub_dir, num_epochs, layers, batch_size, seq_len, chunk_size, config) = config_04();

    let () = mambascape::train::train::<AutoB>(
        &sub_dir,
        TrainingConfig::new(
            ModelConfig::new(PreOutputConfig::new(), layers, config.clone()),
            burn::optim::AdamConfig::new(),
        )
        .with_num_epochs(num_epochs)
        .with_batch_size(batch_size)
        .with_max_seq_len(seq_len)
        .with_chunk_size(chunk_size),
    )?;

    Ok(())
}
