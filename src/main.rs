use burn::prelude::*;
use burn_mamba::mamba2_block::Mamba2BlockConfig;
use log::info;
use mambascape::ModelConfig;
use mambascape::Precision;
use mambascape::generation::GenerationConfig;
use mambascape::model::PreOutputConfig;
use mambascape::ticker_data::stats::StatsConfig;
use mambascape::train::TrainingConfig;
use soundfont::SoundFont2;

fn main() -> anyhow::Result<()> {
    let () = pretty_env_logger::formatted_timed_builder()
        // .filter(Some("mambascape"), log::LevelFilter::Error)
        .filter(Some("mambascape"), log::LevelFilter::Info)
        // .filter(Some("mambascape"), log::LevelFilter::Debug)
        .init();
    info!("init");

    let sf = std::fs::read("/shared/data/soundfont/Older RuneScape.sf2")?;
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

    let stats = mambascape::ticker_data::stats::gen_normalized_smf_stats()?;
    {
        assert_ne!(stats.channel_aftertouch.stddev, 0.);
    }

    // run::<MyBackend, burn::backend::Autodiff<MyBackend>>(&sf2)?;
    run_training::<burn::backend::Autodiff<MyBackend>>(&stats)?;
    // run_generation::<MyBackend>(&sf2, &stats)?;

    // gen_data("TODO")?;
    info!("finished (success)");
    Ok(())
}

// 100 KB | 1100 MB VRAM
#[allow(dead_code)]
fn train_config_03() -> (String, usize, usize, usize, usize, usize, Mamba2BlockConfig) {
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
#[allow(dead_code)]
fn train_config_04() -> (String, usize, usize, usize, usize, usize, Mamba2BlockConfig) {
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

// 9.5 MB | 4.0 GB VRAM
#[allow(dead_code)]
fn train_config_05() -> (String, usize, usize, usize, usize, usize, Mamba2BlockConfig) {
    (
        "mambascape-05".into(),
        20000, // num_epochs
        20,    // layers
        32,    // batch_size
        64,    // seq_len
        8,     // chunk_size
        Mamba2BlockConfig::new(192) // d_model
            .with_d_state(32)
            .with_d_conv(4)
            .with_expand(2)
            .with_headdim(8)
            .with_ngroups(1)
            .with_has_proj_bias(true),
    )
}

pub const LOAD_FILE: bool = false;
pub fn run_training<AutoB: burn::tensor::backend::AutodiffBackend>(
    stats: &StatsConfig,
) -> anyhow::Result<()> {
    log::info!("started run_training()");

    let (sub_dir, num_epochs, layers, batch_size, seq_len, chunk_size, config) = train_config_05();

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
        stats,
        LOAD_FILE,
    )?;

    Ok(())
}

// 9.5 MB | 4.0 GB VRAM
fn generation_config_04() -> (String, usize, usize, Mamba2BlockConfig) {
    (
        "mambascape-04".into(),
        10, // items
        20, // layers
        Mamba2BlockConfig::new(192) // d_model
            .with_d_state(32)
            .with_d_conv(4)
            .with_expand(2)
            .with_headdim(8)
            .with_ngroups(1)
            .with_has_proj_bias(true),
    )
}

pub fn run_generation<B: Backend>(_sf2: &SoundFont2, stats: &StatsConfig) -> anyhow::Result<()> {
    log::info!("started run_generation()");

    let (sub_dir, items, layers, config) = generation_config_04();

    let () = mambascape::generation::generate::<B>(
        &sub_dir,
        GenerationConfig::new(ModelConfig::new(
            PreOutputConfig::new(),
            layers,
            config.clone(),
        ))
        .with_items(items as u64),
        stats,
    )?;

    Ok(())
}
