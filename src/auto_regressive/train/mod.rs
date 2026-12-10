//! The training of the io autoregressor: the config, the async data pipeline and the entry
//! point.
//!
//! The pipeline is a small tokio graph. Each channel is `bounded(2)`, so no worker runs far
//! ahead:
//!
//! ```text
//! midi_reader_worker   glob → parse → note-sequence (shuffled)    CPU
//!        ↓ ChannelsNotes
//! prep_worker          expand + segment + align + collections     CPU
//!        ↓ PreparedSong
//! trainer              window slice → forward → backward → update GPU
//! ```
//!
//! Only the trainer uses the device. The device has one CUDA stream (`max_streams = 1`), so no
//! work can overlap the training step. The model reads the io directly, with no encode step.
//! Thus the full preparation is cheap host work, and the pipeline keeps no cache on disk.
//!
//! The trainer is hand-written, not Burn's `Learner`. It runs manual `AdamW` updates on the
//! autodiff backend and writes its metrics to TensorBoard. The `cli` helpers keep the model
//! and the optimizer as burnpack `.bpk` records. [`crate::train_harness`] holds the run
//! lifecycle: resume, the checkpoint cadence, the `COMPLETE` sentinel and the runtime cap.
//!
//! **The curriculum.** One epoch is one song. The window cap starts at 1 in each epoch. It
//! grows toward [`TrainingConfig::max_consecutive_windows`] when the frontier reaches
//! [`TrainingConfig::frontier_threshold`] (ADR-0011).
//!
//! **The training data is the corpus as it is** (ADR-0007). There is no synthetic phase and
//! no augmentation. A rare class learns from its parameterization: a rare program gets the
//! statistics of its instrument group.

pub(crate) mod aligned;
mod trainer;

use crate::auto_regressive::model::IoArConfig;
use crate::cli::AppArgs;
use crate::song::corpus::{LaneOrder, midi_reader_worker, smf_to_channels_notes};
use crate::song::io::IoConfig;
use crate::song::note_sequence::{ChannelsNotes, NoteSequenceConfig};
use crate::train_harness::RunConfig;
use aligned::AlignedSong;
use burn::optim::AdamWConfig;
use burn::prelude::*;
use midly::Smf;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

/// One song, expanded and aligned. The trainer cuts its windows from it.
pub(crate) struct PreparedSong {
    /// The song in musical steps. The periodic render uses it as its seed song.
    pub(crate) song: ChannelsNotes,
    /// The grid of the song and its window views.
    pub(crate) aligned: AlignedSong,
}

/// The persisted config of a training run (`ar-training_config.json`).
#[derive(Config, Debug)]
pub struct TrainingConfig {
    /// The parse of a song: mostly how the musical time of a song becomes musical steps.
    pub note_sequence_config: NoteSequenceConfig,

    /// The io layout and the loss weights of the output heads. It is the source of truth.
    /// `ar_launch` copies its layout fields into the model config, so the two always agree.
    pub io: IoConfig,

    /// The `AdamW` optimizer of the trainer.
    pub optimizer: AdamWConfig,

    /// The shared knobs of the run lifecycle (seed, epochs, LR, checkpoint cadence, runtime
    /// cap, sample song). See [`RunConfig`]. The JSON keeps it as a nested `"run"` object.
    #[config(default = "RunConfig::new()")]
    pub run: RunConfig,

    /// The number of grid ticks of one window. One forward (one parallel scan) trains one
    /// window, and the gradient stops at the window edge. The caches carry from one window to
    /// the next. A tail fill completes the last partial window of a song, and the loss masks
    /// the tail fill. Thus the end of each song also trains.
    #[config(default = 192)]
    pub window_ticks: usize,

    /// The maximum window cap: the most consecutive windows that one song gives in one
    /// epoch. The curriculum increases the window cap from 1 toward this value (see
    /// [`Self::frontier_threshold`]).
    #[config(default = 1)]
    pub max_consecutive_windows: usize,

    /// The **frontier threshold**. When the frontier reaches this value, the curriculum
    /// increases the window cap. The frontier is the joint-correct rate of the stacked changed
    /// ticks times that of the isolated changed ticks.
    ///
    /// The curriculum does not read the rate over all lane ticks or over the voiced lane
    /// ticks. The rim copy predicts each hold for free, so those rates are high from the
    /// start. They would move the frontier ahead of what the model can do (ADR-0002,
    /// ADR-0011). An empty population reads as 1.0, so a window of only holds does not stop
    /// the curriculum.
    #[config(default = 0.95)]
    pub frontier_threshold: f32,

    /// The length (in ticks) of the free run of each periodic render.
    #[config(default = 256)]
    pub sample_max_ticks: usize,

    /// The number of real grid ticks of the seed song that the periodic render
    /// **teacher-forces** before its free run. The count is in ticks of the song itself.
    ///
    /// The lead-in (`LANES` ticks under
    /// [`IoConfig::opening_lead_in`](crate::song::io::IoConfig::opening_lead_in)) comes in
    /// addition to this count. Thus the model always gets the full arrangement plus this much
    /// music, and the value keeps its meaning if the layout of the lead-in changes. The seed
    /// ticks prevent the silence fixed point of a cold start.
    ///
    /// At `0`, the free run starts from the primed start latents. This start is in the
    /// training distribution, because the first window of each song starts the same way. The
    /// model then chooses its own arrangement.
    #[config(default = 32)]
    pub sample_seed_ticks: usize,

    /// When `true`, each checkpoint also writes the **teacher-forced render**. Its inputs are
    /// the real io, and its outputs are the predictions of the model for the next tick. It has
    /// no drift, in contrast to the free-run render. See `generation::render`.
    #[config(default = true)]
    pub sample_teacher_forced: bool,

    /// The loss weight of a lane tick whose target sounds (a note in one or more fingers). It
    /// is relative to a lane tick whose target rests (weight `1.0`).
    ///
    /// The loss does **not** mask the lane ticks that rest, because the model must also
    /// predict rest. The weight only makes them smaller, so that the many rest lane ticks do
    /// not hide the parts that sound. At `1.0`, all lane ticks have the same weight. This
    /// weight is independent of the `note_gate_pos_weight` of the io config (that weight is
    /// for each finger). It multiplies the `changed_tick_loss_weight` of the io config.
    #[config(default = 1.0)]
    pub active_channel_loss_weight: f32,

    /// When `true`, a **release to full rest** of a lane also gets the weight
    /// [`Self::active_channel_loss_weight`].
    ///
    /// A release is the end of a note, so it uses the same weight, not a new one. Let `A` be
    /// `active_channel_loss_weight` and `T` be `changed_tick_loss_weight`. If the weight
    /// follows only the target, the weights of a lane tick are as follows:
    ///
    /// - hold of a note: `A`
    /// - onset: `T·A`
    /// - hold of a rest: `1`
    /// - release: `T`
    ///
    /// Only the release weight does not change with `A`. But the rim copy opposes the release.
    /// The rim copy predicts "hold the note", so the temporal path must veto it. Also,
    /// `note_gate_pos_weight` pushes the note gate toward ON. With `true`, the release weight
    /// is `T·A`, the same as the onset weight.
    ///
    /// Evidence: in one run, the frontier population `changed_isolated` stayed one lane tick
    /// short for thousands of training steps. That lane tick was a release at a phrase break
    /// of one musical step. The model gave the rim copy unchanged (note-gate logit +5.8, rim
    /// gate `g_rim_copy` fully open). It released the *same* lane and finger correctly at
    /// other ticks. A free run also fails most clearly at a release to rest: a note that
    /// never ends is a stuck note.
    ///
    /// A partial release (one finger of a number of fingers) does not change. Its target
    /// still sounds, so it already gets `A`. Set `false` for the A/B control. The default is
    /// the value for new configs. Burn's `Config` derive gives the JSON no defaults, so a
    /// persisted JSON without this field does not load.
    #[config(default = true)]
    pub active_weight_covers_releases: bool,

    /// The rule that puts each parsed channel in one of the 16 lanes (see [`LaneOrder`]).
    /// [`LaneOrder::Random`] draws a new placement of the 15 lanes that are not the drum lane
    /// at each visit to a song. Thus the lane index carries no instrument prior. The fixed
    /// seed song of the renders always uses [`LaneOrder::Sorted`], so that the periodic
    /// renders stay comparable.
    #[config(default = "LaneOrder::Random")]
    pub lane_order: LaneOrder,
}

/// **The window stride.** These methods are the only place of the stride arithmetic.
///
/// A window of `window_ticks` ticks has `window_ticks - 1` INPUT ticks and
/// `window_ticks - 1` targets:
///
/// - Its last tick is only a target. No prediction of the window starts *from* it.
/// - Its first tick is only an input. No prediction of the window ends at it. Window 0 is the
///   exception: the start latents predict its first tick.
///
/// Thus consecutive windows **overlap by one tick**: the last tick of window `i` is the first
/// input of window `i + 1`. A stride of the full `window_ticks` skips that tick. The carried
/// state then moves two grid ticks, but each trained prediction spans one, and the loss never
/// scores the prediction across the window edge.
///
/// Three call sites use this arithmetic: the stop condition of the epoch loop, the slice of
/// the window, and the window count of the curriculum.
impl TrainingConfig {
    /// The grid tick at which window `i` starts.
    pub const fn window_start(&self, i: usize) -> usize {
        i * (self.window_ticks - 1)
    }

    /// The number of windows of a grid of `t_global` ticks. The trainer uses a window while
    /// it covers ≥ 2 real ticks (⇒ ≥ 1 real target). A tail fill completes the last window to
    /// its full shape.
    pub const fn song_windows(&self, t_global: usize) -> usize {
        t_global.saturating_sub(2) / (self.window_ticks - 1) + 1
    }

    /// The number of grid ticks that the curriculum can reach: `max_consecutive_windows`
    /// windows at this stride. The preparation of the ticks after it is wasted host work.
    pub const fn window_budget(&self) -> usize {
        self.window_start(self.max_consecutive_windows) + 1
    }
}

/// Trains the model on the corpus of `app_args`: it saves the two configs, starts the
/// pipeline workers and runs the trainer until it stops.
pub async fn train(
    training_config: TrainingConfig,
    model_config: IoArConfig,
    train_device: Device,
    app_args: &AppArgs,
) -> crate::Result<()> {
    let config = training_config;
    // Save the configs into the run directory.
    app_args.save_training_config(&config);
    app_args.save_model_config(&model_config);

    let log_dir = app_args
        .artifacts_path
        .join(format!("{}tensorboard", app_args.prefix()));
    std::fs::create_dir_all(&log_dir).ok();

    let rng = ChaCha8Rng::seed_from_u64(config.run.seed);

    // The optional fixed seed song of the periodic renders. Load the file once, so that each
    // render uses the same seed song. With `None`, the renders use the first streamed song.
    //
    // Its lane placement is `Sorted`, for each training `lane_order`. Under `Random`, each
    // fixed permutation is equally in the training distribution. This one does not need the
    // run seed, so the renders stay comparable across checkpoints AND across runs. At this
    // order, the parse draws no value from the cloned rng.
    let sample_song: Option<ChannelsNotes> = config.run.sample_song_file.as_ref().map(|file| {
        let p = app_args.corpus().join(file);
        let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("sample_song_file {p:?}: {e}"));
        let smf = Smf::parse(&bytes)
            .unwrap_or_else(|e| panic!("sample_song_file {p:?}: the parse failed: {e}"))
            .make_static();
        log::info!("use the fixed seed song of the renders: {}", p.display());
        smf_to_channels_notes(
            smf,
            &config.note_sequence_config,
            &config.io,
            LaneOrder::Sorted,
            &mut rng.clone(),
        )
    });

    let (songs_tx, songs_rx) = async_channel::bounded::<ChannelsNotes>(2);
    let midi_reader_handle = tokio::spawn(midi_reader_worker(
        app_args.corpus().to_path_buf(),
        config.note_sequence_config.clone(),
        config.io.clone(),
        rng.clone(),
        true,
        config.lane_order,
        songs_tx,
    ));

    // The curriculum never reads after this tick, so more preparation is wasted work.
    let budget = config.window_budget();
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

/// Builds the grid of each streamed song, up to `budget` ticks. This is host work, on a thread
/// that is not the GPU thread.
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

/// The **extra weight** of each lane tick, `[targets · LANES]`, in the tick-major order of
/// the sidecars. The trainer gives it to `regression_loss` as `loss_weight` (the
/// `extra_weight` factor of `tick_w`).
///
/// - `active` holds the sound flags of the target ticks
///   ([`AlignedSong::window_active_filled`]).
/// - `prev_active` holds the same flags for the ONE grid tick before the first target.
///
/// Target 0 needs `prev_active`. A release is a target that rests after a tick that sounds,
/// and for target 0 that tick is not in the target range. In the first window of a song, that
/// tick is the pre-song io (each lane rests), so tick 0 is never a release.
///
/// See [`TrainingConfig::active_channel_loss_weight`] and
/// [`TrainingConfig::active_weight_covers_releases`].
pub(crate) fn lane_tick_weights(
    active: &[f32],
    prev_active: &[f32],
    active_w: f32,
    covers_releases: bool,
) -> Vec<f32> {
    let lanes = crate::auto_regressive::model::LANES;
    assert_eq!(lanes, prev_active.len());
    assert_eq!(0, active.len() % lanes);
    let sounding = |v: &[f32], at: usize| v[at] > 0.5;
    (0..active.len())
        .map(|at| {
            if sounding(active, at) {
                return active_w;
            }
            if !covers_releases {
                return 1.0;
            }
            // The same lane one target tick before: `at - LANES`, or `prev_active` for the
            // first target tick.
            let was = if at < lanes {
                sounding(prev_active, at)
            } else {
                sounding(active, at - lanes)
            };
            if was { active_w } else { 1.0 }
        })
        .collect()
}

#[cfg(test)]
mod tests;
