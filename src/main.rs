use burn::grad_clipping::GradientClippingConfig;
use burn::prelude::*;
use log::info;
use rmg2k::{
    ModelConfig, Precision, generation::GenerationConfig, ticker_data::stats::StatsConfig,
    vae::NoteSequenceConfig,
};
use rune_music_genereitor_2000 as rmg2k;
use soundfont::SoundFont2;

pub mod config;

#[tokio::main(worker_threads = 4)]
async fn main() -> anyhow::Result<()> {
    let () = pretty_env_logger::formatted_timed_builder()
        // .filter(Some("rune_music_genereitor_2000"), log::LevelFilter::Error)
        .filter(Some("rune_music_genereitor_2000"), log::LevelFilter::Info)
        // .filter(Some("rune_music_genereitor_2000"), log::LevelFilter::Debug)
        .init();
    info!("init");
    info!("ma oee");

    let sf = std::fs::read("/shared/data/soundfont/Older RuneScape.sf2")?;
    let mut cursor = std::io::Cursor::new(sf);
    #[allow(unused_variables)]
    let sf2 = soundfont::SoundFont2::load(&mut cursor)?;

    // rmg2k::statistics::gen_sf2_statistics(&sf2)?;

    let () = tokio::task::block_in_place(|| rmg2k::statistics::gen_midi_statistics())?;

    #[allow(dead_code)]
    #[cfg(feature = "ndarray")]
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

    let stats = rmg2k::ticker_data::stats::gen_normalized_smf_stats()?;
    // info!("{stats:#?}");
    // return Ok(());

    run_training_vae::<burn::backend::Autodiff<MyBackend>>(&stats).await?;
    // run_training::<burn::backend::Autodiff<MyBackend>>(&stats).await?;
    // run_generation::<MyBackend>(&sf2, &stats).await?;

    // gen_data("TODO")?;
    info!("finished (success)");
    Ok(())
}
pub const LOAD_FILE: bool = false;

pub async fn run_training_vae<AutoB: burn::tensor::backend::AutodiffBackend>(
    stats: &StatsConfig,
) -> rmg2k::Result<()> {
    log::info!("started run_training()");

    let conf = config::vae::a::train::config_00();

    let () = rmg2k::vae::train::train::<AutoB>(
        &conf.name,
        rmg2k::vae::train::TrainingConfig::new(
            rmg2k::vae::model_soft::SoftVqVaeConfig::new(
                conf.seq_len,
                256,
                16,
                conf.latent_dim,
                64,
            ),
            burn::optim::AdamWConfig::new()
                .with_cautious_weight_decay(true)
                .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0))),
            NoteSequenceConfig::new()
                .with_normalized_tempo_bpm(Some(120.))
                .with_normalized_metrical_timing(Some(960))
                .with_quantization(192),
        )
        .with_num_epochs(conf.epochs)
        .with_max_seq_len(conf.seq_len)
        .with_max_mini_batch(500)
        .with_learning_rate(1e-4),
        stats,
        LOAD_FILE,
    )
    .await?;

    Ok(())
}

pub async fn run_training<AutoB: burn::tensor::backend::AutodiffBackend>(
    stats: &StatsConfig,
) -> rmg2k::Result<()> {
    log::info!("started run_training()");

    // let (sub_dir, num_epochs, layers, batch_size, seq_len, chunk_size, config) = train_config_00();

    let conf = config::b::train::config_01();
    // let (sub_dir, num_epochs, layers, batch_size, seq_len, chunk_size, config) =
    //     config::a::train::config_01();

    let () = rmg2k::model::train::train::<AutoB>(
        &conf.name,
        rmg2k::model::train::TrainingConfig::new(
            ModelConfig::new(conf.pre_output_config, conf.layers, conf.block_config),
            burn::optim::AdamWConfig::new()
                .with_cautious_weight_decay(true)
                .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0))),
        )
        .with_num_epochs(conf.epochs)
        .with_batch_size(conf.batch_size)
        .with_max_seq_len(conf.seq_len)
        .with_chunk_size(conf.chunk_size)
        .with_max_mini_batch(500)
        .with_learning_rate(1e-4),
        stats,
        LOAD_FILE,
    )
    .await?;

    Ok(())
}

pub async fn run_generation<B: Backend>(
    _sf2: &SoundFont2,
    stats: &StatsConfig,
) -> anyhow::Result<()> {
    log::info!("started run_generation()");

    let conf = config::b::generation::config_01();

    let () = tokio::task::block_in_place(|| {
        rmg2k::generation::generate::<B>(
            &conf.name,
            GenerationConfig::new(ModelConfig::new(
                conf.pre_output_config,
                conf.layers,
                conf.block_config,
            ))
            .with_items(conf.items as u64)
            .with_sequence_limit(256),
            stats,
        )
    })?;

    Ok(())
}
