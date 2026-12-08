//! Training the io autoregressor: the config, the async data pipeline, and the entry point.
//!
//! The pipeline is a small tokio graph, all `bounded(2)` so nothing runs far ahead:
//!
//! ```text
//! midi_reader_worker   glob → parse → note-sequence (shuffled)    CPU
//!        ↓ ChannelsNotes
//! prep_worker          expand + segment + align + collections     CPU
//!        ↓ PreparedSong
//! trainer              window slice → forward → backward → update GPU
//! ```
//!
//! Only the trainer touches the device — one CUDA stream (`max_streams = 1`), so nothing may
//! overlap the training step. The model consumes the io directly, with no encode step, so the
//! whole preparation is cheap host work, and nothing is cached on disk.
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

    /// The io layout + the loss weights of the output heads — the single source of truth. The model
    /// config's layout fields are sourced from this at launch (`ar_launch`), so the two can
    /// never drift.
    pub io: IoConfig,

    pub optimizer: AdamWConfig,

    /// Shared run-lifecycle knobs (seed, epochs, LR, checkpoint cadence, runtime cap, sample
    /// song) — see [`RunConfig`]. Persisted as a nested `"run"` JSON object.
    #[config(default = "RunConfig::new()")]
    pub run: RunConfig,

    /// How many aligned ticks are trained per forward (one parallel SSM scan) — the
    /// truncated-BPTT window. Caches carry across windows. A tail fill completes the final
    /// partial window of a song, and the loss masks it out, so song endings still train.
    #[config(default = 192)]
    pub window_ticks: usize,

    /// Hard cap on how many consecutive windows one song contributes per epoch. The
    /// curriculum grows the live cap from 1 toward this (see [`Self::frontier_threshold`]).
    #[config(default = 1)]
    pub max_consecutive_windows: usize,

    /// **Frontier threshold**: the window index advances once the frontier, the product of
    /// the two changed-tick joint rates (stacked × isolated), clears this. Deliberately NOT
    /// the all-tick or active rate — under the rim copy holds are free, so those are
    /// inflated and would run the frontier ahead of what the model can actually do. An empty
    /// population reads as 1.0, so a hold-only window never stalls the curriculum.
    #[config(default = 0.95)]
    pub frontier_threshold: f32,

    /// Rollout length (ticks) for the periodic generated `.mid` samples.
    #[config(default = 256)]
    pub sample_max_ticks: usize,

    /// How many of the seed song's real aligned ticks to **teacher-force** before the sample
    /// free-runs — counted in ticks of actual song: the opening lead-in's per-lane
    /// instrument establishment (`LANES` ticks under
    /// [`IoConfig::opening_lead_in`](crate::song::io::IoConfig::opening_lead_in)) is
    /// teacher-forced *on top of* this, not out of it, so the model is always handed the
    /// whole arrangement plus this much music and the value keeps its meaning if the opening
    /// is ever laid out differently. That escapes the cold-start silence fixed point. `0` =
    /// free-run from the primed start latents, which is in-distribution by construction (it
    /// is exactly how training's first window opens) and lets the model choose its own
    /// arrangement.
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
    /// its per-tick `changed_tick_loss_weight`.
    #[config(default = 1.0)]
    pub active_channel_loss_weight: f32,

    /// Whether a lane's **release to full silence** counts as active for the weight above.
    ///
    /// It is the same weight, not a new one: a release is the end of a note, and keying the
    /// boost off the TARGET bearing a note put the two halves of a note's life on opposite
    /// sides of a 10× gap. Crossed with `changed_tick_loss_weight` the per-lane-tick weights
    /// are `{sustain: A, onset: T·A, rest: 1, release: T}` — the release cell is the only one
    /// that does not scale with `A`, and it is the cell the rim copy argues
    /// *against* (the rim copy predicts "hold the note", so the temporal path must actively veto
    /// it) while `note_gate_pos_weight` biases the note gate toward ON. `true` makes it `T·A`, on
    /// par with the onset it mirrors.
    ///
    /// Measured motivation (HAR-030 @ e7528): the run's frontier population `changed_isolated`
    /// sat pinned one lane-tick short for thousands of training steps on exactly such a tick
    /// — a phrase break of one musical step — where the model emitted the rim copy verbatim
    /// (note-gate logit +5.8, rim gate `g_rim_copy` wide open) while releasing the *same* lane and
    /// finger correctly elsewhere.
    /// Release-to-silence is also what free-running generation fails at most visibly: a note
    /// that never ends is a stuck note.
    ///
    /// A partial release — one finger of several — is unaffected: its target still bears a
    /// note, so it already carries `A`. Set `false` for the A/B control (the behavior every
    /// result before this was measured on); the DEFAULT is whatever new configs should have,
    /// since burn's `Config` derive gives deserialization no defaults at all — a persisted
    /// JSON missing this field fails to load rather than falling back here.
    #[config(default = true)]
    pub active_weight_covers_releases: bool,

    /// Where each parsed MIDI channel lands in the 16 lane slots (see [`LaneOrder`]).
    /// [`LaneOrder::Random`] redraws the placement of the 15 non-drum lanes on every visit
    /// to a song, so lane index carries no instrument prior; the fixed sample seed song
    /// stays [`LaneOrder::Sorted`] regardless, so the periodic renders stay comparable.
    #[config(default = "LaneOrder::Random")]
    pub lane_order: LaneOrder,
}

/// **The window stride, in one place.** A `window_ticks`-long window is `window_ticks - 1`
/// INPUT ticks and `window_ticks - 1` targets: its closing tick is a target only (nothing in
/// that window predicts *from* it) and its opening tick is an input only (nothing in that
/// window predicts it — bar window 0, where the start latents do). So consecutive windows
/// have to **overlap by one tick**: the closing tick of window `i` is the opening input of
/// window `i + 1`. Striding by the full `window_ticks` instead skipped it — the carried SSM
/// state jumped two grid ticks where every trained prediction spans one, and the prediction
/// across the boundary was never scored.
///
/// Three call sites read this arithmetic (the epoch loop's stop condition, the window's own
/// slice, and the curriculum's window count), which is how they drifted apart in the first
/// place; they all go through here now.
impl TrainingConfig {
    /// Grid tick that window `i` opens on.
    pub const fn window_start(&self, i: usize) -> usize {
        i * (self.window_ticks - 1)
    }

    /// How many windows a `t_global`-tick grid holds. A window is consumed while it still
    /// covers ≥ 2 real ticks (⇒ ≥ 1 real target). A tail fill completes the last one to
    /// shape.
    pub const fn song_windows(&self, t_global: usize) -> usize {
        t_global.saturating_sub(2) / (self.window_ticks - 1) + 1
    }

    /// Grid ticks the curriculum can ever reach — `max_consecutive_windows` windows at this
    /// stride. Preparing a song past it is wasted host work.
    pub const fn window_budget(&self) -> usize {
        self.window_start(self.max_consecutive_windows) + 1
    }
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

    let rng = ChaCha8Rng::seed_from_u64(config.run.seed);

    // Optional fixed seed song for the periodic samples: load the exact file once so every
    // sample is seeded from the same song. `None` falls back to the first streamed song.
    //
    // Its lane placement is `Sorted` whatever the training `lane_order` is: any fixed
    // permutation is equally in-distribution under `Random`, and this one is reproducible
    // without the run seed, so the diagnostic renders stay comparable across checkpoints
    // AND across runs. The throwaway rng clone is never drawn from at this order.
    let sample_song: Option<ChannelsNotes> = config.run.sample_song_file.as_ref().map(|file| {
        let p = app_args.corpus().join(file);
        let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("sample_song_file {p:?}: {e}"));
        let smf = Smf::parse(&bytes)
            .unwrap_or_else(|e| panic!("sample_song_file {p:?}: parse failed: {e}"))
            .make_static();
        log::info!("using fixed sample seed song: {}", p.display());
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

    // The curriculum can never read past this, so preparing more would be wasted work.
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

/// The per-lane-tick **extra weight** the trainer hands `regression_loss` as `loss_weight`
/// (the `extra_weight` factor of `tick_w`), `[targets · LANES]` in the sidecars' tick-major
/// order.
///
/// `active` is the target ticks' note-bearing flags ([`AlignedSong::window_active_filled`]);
/// `prev_active` the same flags for the ONE grid tick before the first target, which is what
/// makes target 0 answerable — a release is a silent target whose predecessor sounded, and
/// that predecessor lies outside the target range. On a song's first window the predecessor
/// is the pre-song io (every lane resting), so tick 0 is never a release.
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
            // the same lane one target tick earlier: `at - LANES`, or the handed-in
            // predecessor tick for the first target tick.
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
