//! Training the io autoregressor: the config, the async data pipeline, and the entry point.
//!
//! The pipeline is a small tokio graph, all `bounded(2)` so nothing runs far ahead:
//!
//! ```text
//! midi_reader_worker   glob → parse → note-sequence (shuffled)   CPU
//!        ↓ ChannelsNotes
//! prep_worker          expand + segment + align + collections    CPU
//!        ↓ PreparedSong
//! trainer              window slice → forward → backward → step  GPU
//! ```
//!
//! Only the trainer touches the device — one CUDA stream (`max_streams = 1`), so nothing may
//! overlap the train step. Unlike the two-stage era there is no encode to cache: the model
//! consumes the io directly, so the whole preparation is cheap host work.

pub(crate) mod aligned;
pub(crate) mod phases;
mod trainer;

use crate::auto_regressive::model::IoArConfig;
use crate::cli::AppArgs;
use crate::song::corpus::{midi_reader_worker, smf_to_channels_notes};
use crate::song::io::IoConfig;
use crate::song::note_sequence::{ChannelsNotes, NoteSequenceConfig};
use crate::train_harness::RunConfig;
use aligned::AlignedSong;
use burn::optim::AdamWConfig;
use burn::prelude::*;
use midly::Smf;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

/// One song, expanded and aligned, ready for the trainer to slice windows out of.
pub(crate) struct PreparedSong {
    /// The raw musical-step song — kept for the periodic sample's seed.
    pub(crate) song: ChannelsNotes,
    pub(crate) aligned: AlignedSong,
}

#[derive(Config, Debug)]
pub struct TrainingConfig {
    /// Mostly about how ticks are normalized in time and quantized.
    pub note_sequence_config: NoteSequenceConfig,

    /// The io layout + per-head loss weights — the single source of truth. The model
    /// config's layout fields are sourced from this at launch (`ar_launch`), so the two can
    /// never drift.
    pub io: IoConfig,

    pub optimizer: AdamWConfig,

    /// Shared run-lifecycle knobs (seed, epochs, LR, checkpoint cadence, runtime cap, sample
    /// song) — see [`RunConfig`]. Persisted as a nested `"run"` JSON object.
    #[config(default = "RunConfig::new()")]
    pub run: RunConfig,

    /// How many aligned ticks are trained per forward (one parallel SSM scan) — the
    /// truncated-BPTT window. Caches carry across windows; the final partial window of a song
    /// is hold-padded and masked out of the loss, so song endings still train.
    #[config(default = 192)]
    pub window_ticks: usize,

    /// Hard cap on how many consecutive windows one song contributes per epoch. The
    /// curriculum grows the live cap from 1 toward this (see [`Self::frontier_gate`]).
    #[config(default = 1)]
    pub max_consecutive_windows: usize,

    /// **Curriculum gate**: the window index advances once the product of the two
    /// transition-masked joint rates (stacked × isolated) clears this. Deliberately NOT the
    /// all-tick or active rate — under the structural rim copy holds are free, so those are
    /// inflated and would run the frontier ahead of what the model can actually do. An empty
    /// population reads as 1.0, so a hold-only window never stalls the curriculum.
    #[config(default = 0.95)]
    pub frontier_gate: f32,

    /// Rollout length (ticks) for the periodic generated `.mid` samples.
    #[config(default = 256)]
    pub sample_max_steps: usize,

    /// How many of the seed song's real leading aligned ticks to **teacher-force** before the
    /// sample free-runs. The opening ticks are the per-lane instrument establishment, so a
    /// value large enough to cover them primes the model exactly as training does and escapes
    /// the cold-start silence fixed point. `0` = free-run from a null tick.
    #[config(default = 32)]
    pub sample_seed_ticks: usize,

    /// Also render the **teacher-forced** diagnostic at each checkpoint (real io in, the
    /// model's own next-tick predictions out) — the drift-free counterpart to the free-run
    /// sample. See `generation::render`.
    #[config(default = true)]
    pub sample_teacher_forced: bool,

    /// Loss weight on **active** (note-carrying) channel-ticks relative to silent ones
    /// (weight `1.0`). Silent channel-ticks are deliberately **not** masked — the model must
    /// learn to predict silence too — only down-weighted so the abundant silence doesn't
    /// drown the sounding parts. `1.0` = uniform (no-op). Orthogonal to the io config's
    /// per-finger `note_gate_pos_weight` (this one is per lane-tick) and multiplicative with
    /// its per-tick `transition_loss_weight`.
    #[config(default = 1.0)]
    pub active_channel_loss_weight: f32,

    // ---- synthetic instrument set-phase (see [`phases`]) ----
    /// Run the synthetic instrument set-phase. It exists because one streamed song exercises
    /// only a handful of the 122 instrument classes, so the instrument readout would rot on
    /// the rest between visits.
    #[config(default = true)]
    pub set_phase: bool,
    /// Max iterations per set-phase invocation (it stops early at the accuracy target).
    #[config(default = 64)]
    pub set_phase_max_iters: usize,
    /// Instrument accuracy the set-phase converges to before returning.
    #[config(default = 0.99)]
    pub set_phase_acc_target: f32,
    /// How many synthetic openings (batch elements) per iteration. Each covers 16 instrument
    /// classes at once (one per lane), so `ceil(122/16) = 8` covers the whole alphabet.
    #[config(default = 8)]
    pub set_phase_batch: usize,
    /// How many HOLD ticks follow the instrument-set tick in the synthetic opening.
    #[config(default = 2)]
    pub set_phase_hold_ticks: usize,
    /// Also supervise the null→instrument transition. **Off by default**: which instrument a
    /// song opens with is a free choice, not a prediction, so training it against a uniformly
    /// drawn synthetic instrument teaches a uniform prior the corpus does not have. The hold
    /// transitions (which ARE determined) are always supervised.
    #[config(default = false)]
    pub set_phase_train_select: bool,
    /// Linear LR warmup over the set-phase's own persistent step counter.
    #[config(default = 415)]
    pub set_phase_warmup_steps: usize,
    /// While the set-phase sits at its target, a cheap forward-only probe confirms health and
    /// the phase is skipped for a doubling run of epochs (1, 2, 4, … up to this) before the
    /// next probe. `0` disables skipping (always probe/run).
    #[config(default = 8)]
    pub phase_skip_max_epochs: usize,
}

pub async fn train(
    training_config: TrainingConfig,
    model_config: IoArConfig,
    train_device: Device,
    app_args: &AppArgs,
) -> crate::Result<()> {
    let config = training_config;
    // persist the configs into the artifacts directory.
    app_args.save_training_config(&config);
    app_args.save_model_config(&model_config);

    let log_dir = app_args
        .artifacts_path
        .join(format!("{}tensorboard", app_args.prefix()));
    std::fs::create_dir_all(&log_dir).ok();

    // Optional fixed seed song for the periodic samples: load the exact file once (sorted
    // channels, matching the reader) so every sample is seeded from the same song. `None`
    // falls back to the first streamed song.
    let sample_song: Option<ChannelsNotes> = config.run.sample_song_path.as_ref().map(|p| {
        let bytes = std::fs::read(p).unwrap_or_else(|e| panic!("sample_song_path {p:?}: {e}"));
        let smf = Smf::parse(&bytes)
            .unwrap_or_else(|e| panic!("sample_song_path {p:?}: parse failed: {e}"))
            .make_static();
        log::info!("using fixed sample seed song: {p}");
        smf_to_channels_notes(smf, &config.note_sequence_config, &config.io, true)
    });

    let rng = ChaCha8Rng::seed_from_u64(config.run.seed);

    let (songs_tx, songs_rx) = async_channel::bounded::<ChannelsNotes>(2);
    let midi_reader_handle = tokio::spawn(midi_reader_worker(
        config.note_sequence_config.clone(),
        config.io.clone(),
        rng.clone(),
        true,
        true,
        songs_tx,
    ));

    // The curriculum can never read past this, so preparing more would be wasted work.
    let budget = config.window_ticks * config.max_consecutive_windows;
    let (prep_tx, prep_rx) = async_channel::bounded::<PreparedSong>(2);
    let prep_handle = tokio::spawn(prep_worker(config.io.clone(), budget, songs_rx, prep_tx));

    let () = tokio::task::block_in_place(|| {
        trainer::run_training(
            &config,
            &model_config,
            train_device,
            app_args,
            &log_dir,
            rng,
            sample_song,
            prep_rx,
        )
    });
    midi_reader_handle.abort();
    prep_handle.abort();

    Ok(())
}

/// Stack-expand, segment and align each streamed song — all host work, off the GPU thread.
async fn prep_worker(
    io: IoConfig,
    budget: usize,
    songs_rx: async_channel::Receiver<ChannelsNotes>,
    prepared_tx: async_channel::Sender<PreparedSong>,
) {
    while let Ok(song) = songs_rx.recv().await {
        let aligned = AlignedSong::new(&song, &io, budget);
        if prepared_tx
            .send(PreparedSong { song, aligned })
            .await
            .is_err()
        {
            break;
        }
    }
}
