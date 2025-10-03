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
    #[allow(unused_variables)]
    let sf2 = soundfont::SoundFont2::load(&mut cursor)?;

    // mambascape::statistics::gen_sf2_statistics(&sf2)?;
    // mambascape::statistics::gen_midi_statistics()?;

    #[allow(dead_code)]
    #[cfg(feature = "ndarray")]
    type MyBackend = burn::backend::NdArray<Precision, i32>;
    #[allow(dead_code)]
    #[cfg(feature = "wgpu")]
    type MyBackend = burn::backend::Wgpu<Precision, i32>;
    #[allow(dead_code)]
    #[cfg(feature = "cuda")]
    type MyBackend = burn::backend::Cuda<Precision, i32>;

    let stats = mambascape::ticker_data::stats::gen_normalized_smf_stats()?;
    info!("{stats:#?}");

    // run::<MyBackend, burn::backend::Autodiff<MyBackend>>(&sf2)?;
    run_training::<burn::backend::Autodiff<MyBackend>>(&stats)?;
    // run_generation::<MyBackend>(&sf2, &stats)?;

    // gen_data("TODO")?;
    info!("finished (success)");
    Ok(())
}

/// With 16 layers, this results in a 7.7 MB model.
fn block_config() -> Mamba2BlockConfig {
    Mamba2BlockConfig::new(192) // d_model
        .with_d_state(32)
        .with_d_conv(4)
        .with_expand(2)
        .with_headdim(8)
        .with_ngroups(1)
        .with_has_proj_bias(true)
}

/// For testing.
#[allow(dead_code)]
fn train_config_00() -> (String, usize, usize, usize, usize, usize, Mamba2BlockConfig) {
    (
        "mambascape-00".into(),
        9, // num_epochs
        1, // layers
        1, // batch_size
        9, // seq_len
        1, // chunk_size
        block_config(),
    )
}

/// Config focusing on batch-size.
///
/// This is likely appropriate for pre-training, focusing on the start of each song.
/// Iteration: 3-6s.
///
/// Model 7.7 MB | ~5.3 GB VRAM.
#[allow(dead_code)]
fn train_config_01() -> (String, usize, usize, usize, usize, usize, Mamba2BlockConfig) {
    (
        "mambascape-01".into(),
        20000, // num_epochs
        16,    // layers
        64,    // batch_size
        32,    // seq_len
        16,    // chunk_size
        block_config(),
    )
}

/// Config focusing on batch-size.
///
/// This is likely appropriate for pre-training, focusing on the start of each song.
/// Iteration: 3-6s.
///
/// Model 7.7 MB | ~5.1 GB VRAM.
#[allow(dead_code)]
fn train_config_02() -> (String, usize, usize, usize, usize, usize, Mamba2BlockConfig) {
    (
        "mambascape-02".into(),
        20000, // num_epochs
        16,    // layers
        36,    // batch_size
        64,    // seq_len
        16,    // chunk_size
        block_config(),
    )
}

/// Config focusing on both batch-size and sequence length.
///
/// This is likely appropriate for pre-training, focusing on the start of each song.
/// Iteration: 3-6s.
///
/// Model 7.7 MB | ~5.0 GB VRAM.
#[allow(dead_code)]
fn train_config_03() -> (String, usize, usize, usize, usize, usize, Mamba2BlockConfig) {
    (
        "mambascape-03".into(),
        20000, // num_epochs
        16,    // layers
        16,    // batch_size
        128,   // seq_len
        32,    // chunk_size
        block_config(),
    )
}

/// Config focusing on both batch-size and sequence length.
///
/// This is likely appropriate for pre-training, focusing on the start of each song.
/// Iteration: 3-6s.
///
/// Model 7.7 MB | ~4.2 GB VRAM.
#[allow(dead_code)]
fn train_config_04() -> (String, usize, usize, usize, usize, usize, Mamba2BlockConfig) {
    (
        "mambascape-04".into(),
        20000, // num_epochs
        16,    // layers
        6,     // batch_size
        256,   // seq_len
        32,    // chunk_size
        block_config(),
    )
}

/// Config focusing on sequence length.
///
/// This is likely appropriate for post-training, focusing on the longer ranges of each song.
/// Iteration: 30-60s.
///
/// Model 7.7 MB | <5 GB VRAM.
#[allow(dead_code)]
fn train_config_05() -> (String, usize, usize, usize, usize, usize, Mamba2BlockConfig) {
    (
        "mambascape-05".into(),
        20000, // num_epochs
        16,    // layers
        1,     // batch_size
        1280,  // seq_len
        32,    // chunk_size
        block_config(),
    )
}

pub const LOAD_FILE: bool = false;
pub fn run_training<AutoB: burn::tensor::backend::AutodiffBackend>(
    stats: &StatsConfig,
) -> anyhow::Result<()> {
    log::info!("started run_training()");

    // let (sub_dir, num_epochs, layers, batch_size, seq_len, chunk_size, config) = train_config_00();

    let (sub_dir, num_epochs, layers, batch_size, seq_len, chunk_size, config) = train_config_01();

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
fn generation_config() -> (String, usize, usize, Mamba2BlockConfig) {
    (
        "mambascape-gen".into(),
        10, // items
        16, // layers
        block_config(),
    )
}

pub fn run_generation<B: Backend>(_sf2: &SoundFont2, stats: &StatsConfig) -> anyhow::Result<()> {
    log::info!("started run_generation()");

    let (sub_dir, items, layers, config) = generation_config();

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
