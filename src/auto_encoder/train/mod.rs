use crate::Error;
use crate::auto_encoder::SoftVqVaeConfig;
use crate::auto_encoder::SoftVqVaeModel;
use crate::auto_encoder::auto_encoder::RegressionOutputVae;
use crate::auto_encoder::data::OuterConfig;
use crate::auto_encoder::lane_score::{LaneCatalog, LaneId, LaneScores};
use crate::auto_encoder::instruments::{DRUM_PROGRAMS, InstrumentIndex, NON_DRUM_PROGRAMS};
use crate::auto_encoder::note_sequence::ChannelsNotes;
use crate::auto_encoder::note_sequence::NoteSequence;
use crate::auto_encoder::note_sequence::NoteSequenceConfig;
use crate::auto_encoder::note_sequence::SingleTickNotes;
use crate::cli::AppArgs;
use crate::utils::cache::unset_grad_and_detach;
use crate::utils::sanity::sanity as san;
use burn::module::AutodiffModule;
use burn::prelude::*;
use burn::{
    data::dataloader::Progress,
    optim::{AdamWConfig, ModuleOptimizer},
    train::metric::{IterationSpeedMetric, LossInput, LossMetric, Metric, MetricMetadata, Numeric},
};
use burn_mamba::mamba3::single_ssd::cache;
use burn_mamba::prelude::*;
use burn_mamba::utils::{ConstantLr, Lr};
use midly::Smf;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tensorboard_rs::summary_writer::SummaryWriter;

mod data;
mod phases;
mod trainer;
pub use data::*;
use phases::*;

// TODO: allow appending multiple songs as a single training sequence
// currently, only one song is added as a training sequence (with the tail ticks of the song being lost)
// TODO: allow songs to be trained in parallel
// currently, a song is split in 16 parts and those are trained in parallel. There could be more songs, eg 4*16.
/// Training-side configuration for the auto-encoder.
///
/// The **model** config ([`SoftVqVaeConfig`]) is kept separate (persisted as
/// `model_config.json` by the CLI); this holds only the data/optimization knobs.
#[derive(Config, Debug)]
pub struct TrainingConfig {
    /// Mostly about how ticks are normalized in time and quantized.
    pub note_sequence_config: NoteSequenceConfig,

    pub outer_io: OuterConfig,

    pub optimizer: AdamWConfig,

    #[config(default = 1)]
    pub batch_size: usize,

    #[config(default = 2)]
    pub num_epochs: usize,

    /// Maximum amount of patches.
    ///
    /// Each patch sequentially follows from the previous one.
    #[config(default = 1)]
    pub max_consecutive_patches: usize,

    /// Curriculum-advance threshold on the **per-tick joint correctness** (`joint*`): the
    /// frontier unlocks the next patch only when this fraction of ticks are *fully*
    /// reconstructed (every note-on finger AND the instrument argmax-correct), measured as
    /// the **min** of the note-bearing and silent tick populations. Requiring BOTH catches
    /// missed notes (low `on*` drops the active half) *and* bad silence (the F-way
    /// accumulation drops the silent half) — a single all-ticks rate is silence-dominated
    /// and would pass a lane that nails silence while missing every note. Replaces the old
    /// `on* × sil* × instr ≥ 0.85` product of per-finger means, which hid the accumulation
    /// (an 8-finger lane at 90% per-finger rest acc ≈ 0.9^7.6 ≈ 45% clean ticks yet
    /// passed). Because joint ≈ `p^fingers`, this is far stricter for the same number: 0.85
    /// demands per-finger ≈ 0.98. Lower it (e.g. 0.6–0.7) if the frontier stalls; raise it
    /// as the model improves.
    #[config(default = 0.85)]
    pub frontier_joint_acc_target: f32,

    #[config(default = 0)]
    pub seed: u64,

    /// When `true`, ignore [`Self::seed`] and draw a fresh **thread-random** seed at
    /// startup instead (logged so a run can still be reproduced by pinning it back into
    /// `seed`). Lets repeated runs explore different shuffles / inits without editing
    /// the config. `false` (default) keeps the deterministic `seed`.
    #[config(default = false)]
    pub randomize_seed: bool,

    /// Nominal/legacy learning rate. Superseded by [`Self::lr`] (the schedule)
    /// for the actual per-step rate; kept for back-compat of persisted configs.
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,

    /// Learning-rate schedule driving the per-step rate passed to the optimizer
    /// (e.g. cosine annealing with linear warmup). Defaults to a constant rate so
    /// existing configs behave unchanged; override in the config (see
    /// `_main/config/auto_encoder/a.rs`) for warmup + cosine decay.
    #[config(default = "Lr::Constant(ConstantLr::new())")]
    pub lr: Lr,

    /// Codebook-temperature **annealing**. When `true`, the codebook's inverse
    /// temperature `tau_inv` is *scheduled* (geometrically from [`Self::tau_inv_start`]
    /// to [`Self::tau_inv_end`] over [`Self::tau_anneal_steps`] global steps, then held),
    /// overriding the learned `tau`. Higher `tau_inv` = a sharper per-tick code
    /// assignment (lower per-tick perplexity), which turns the soft-VQ into a more
    /// discrete vocabulary — the key lever for making the codebook distribution
    /// informative enough for the downstream auto-regressive prior. Start soft
    /// (explore, avoid early code collapse) and sharpen. `false` keeps the learned `tau`.
    #[config(default = false)]
    pub tau_anneal: bool,

    /// Starting inverse temperature for the anneal (must be `> 1`, the codebook's
    /// floor). The learned default sits at `tau_inv = 2` (`tau_logit = 0`).
    #[config(default = 2.0)]
    pub tau_inv_start: f32,

    /// Final (sharpened) inverse temperature the anneal ramps to and holds.
    #[config(default = 50.0)]
    pub tau_inv_end: f32,

    /// Global steps over which `tau_inv` geometrically ramps start→end.
    #[config(default = 5_000)]
    pub tau_anneal_steps: usize,

    /// How often (seconds) to checkpoint model+optim and emit a reconstruction
    /// sample during training.
    #[config(default = 600)]
    pub checkpoint_secs: u64,

    /// How many historical per-step checkpoint pairs (`model-*`/`optim-*`) to
    /// keep on disk; older ones are pruned after each save. The canonical
    /// `model`/`optim` files are never pruned. `0` = keep all (no pruning).
    #[config(default = 5)]
    pub checkpoint_history_limit: usize,

    /// (b) synthetic instrument "set"-phase — target instrument accuracy (0..1).
    ///
    /// Before the main loop, a pre-training phase trains *only* the synthetic
    /// null→instrument transition (step a null tick, broadcast its cache to all
    /// instruments, step every instrument at once) until instrument accuracy
    /// reaches this target, so `z` learns to *set* the instrument after the null
    /// state with maximal per-step class diversity (the fix for the historically
    /// stuck instrument accuracy). Note losses are already zeroed in
    /// `forward_regression` (instrument-only total loss).
    #[config(default = 0.99)]
    pub instrument_pretrain_acc_target: f32,

    /// Max iterations for the (b) set-phase before falling through to the main
    /// loop regardless of accuracy (safety guard). `0` disables the phase.
    #[config(default = 100)]
    pub instrument_pretrain_max_iters: usize,

    /// (c) synthetic instrument "change"-phase — run one extra synthetic step at
    /// the end of each lane-batch ("epoch").
    ///
    /// Starting from the end-of-batch SSM state (which holds each slot's current
    /// instrument), feed a single tick whose instrument is a *different* random
    /// instrument of the **same family** (drum→drum, non-drum→non-drum) with no
    /// notes, and train the reconstruction to emit it. This teaches the model to
    /// *change* the instrument via `z` (overriding the state-held one) rather than
    /// only ever holding the current instrument through the carried state. Note
    /// losses are already zeroed in `forward_regression`.
    #[config(default = true)]
    pub instrument_change_phase: bool,

    /// Linear LR-warmup length, in the (b) set-phase's *own* optimizer steps.
    ///
    /// The set-phase steps a cold / just-un-bypassed encoder+decoder; a full-rate
    /// step there can diverge (NaN/Inf), most often in the decoder. The warmup
    /// ramps the rate up gently. The counter is **global** — it persists across
    /// batches and is never reset — so warmup is paid once (during the first
    /// epoch's convergence) and the phase then runs at full `learning_rate`. `0`
    /// disables warmup. Counts the set-phase's inner iterations.
    #[config(default = 500)]
    pub set_phase_warmup_steps: usize,

    /// Gradient accumulation for the all-instruments phases (b set-phase, d1
    /// wide-silence).
    ///
    /// `true` micro-batches the `instrument_bins` instruments and
    /// accumulates their gradients into a single optimizer step, so peak autodiff VRAM
    /// matches the main phase (~`batch*patch_dim*2/3` live caches) instead of holding
    /// all `instrument_bins * 2` single-tick caches at once. The update is identical to
    /// the non-accumulated path (each micro-batch's loss is weighted by its share of
    /// `instrument_bins`), only the memory differs. `false` runs every instrument in
    /// one backward (the original behaviour) — faster per step but VRAM-heavy; use it
    /// only when the instrument count or model is small enough to fit.
    #[config(default = false)]
    pub wide_phase_grad_accum: bool,

    /// Maximum instrument batch size for the all-instruments phases (b set-phase, d1
    /// wide-silence).
    ///
    /// `Some(x)` caps each phase iteration to an `x`-sized *subset* of instruments
    /// instead of all of them, bounding the per-step compute/VRAM independently of
    /// `wide_phase_grad_accum` (which only changes how a given batch is split across
    /// backwards). No-instrument (row 0) is ALWAYS included; the remaining slots are
    /// drawn **circularly** from a per-epoch shuffle of the other instruments, so each
    /// iteration sees a *unique* set and successive iterations rotate coverage over the
    /// full instrument pool. The shuffle happens once per epoch (not per phase
    /// iteration); the draw cursor is shared by both all-instruments phases within an
    /// epoch. `x` has the same "cap to `x`" meaning for every value (`x >= instrument_bins`
    /// is just no effective cap; `Some(0)` is nonsensical but clamps to 1, not a special
    /// case). `None` disables the cap entirely: all instruments every iteration (original
    /// behaviour).
    pub wide_phase_max_batch: Option<usize>,

    /// Linear LR-warmup length, in the (c) change-phase's own optimizer steps.
    ///
    /// Global/persistent like [`Self::set_phase_warmup_steps`]. The change-phase
    /// runs once per lane-batch, so this counts in **epochs** (`N` warmup steps =
    /// `N` epochs of ramp). `0` disables warmup.
    #[config(default = 500)]
    pub change_phase_warmup_steps: usize,

    /// (d1) synthetic "wide-silence"-phase — enable.
    ///
    /// Like the set-phase it covers ALL `instrument_bins` instruments at once (null
    /// step → broadcast → per-instrument recurrent `step`), but it trains *silence*
    /// rather than just the instrument. Three ticks: (1) null, (2) instrument-select
    /// with **silent notes trained** (`note_loss_scale = 1`, unlike the set-phase
    /// which zeroes notes), (3) an **infinite-hold** tick — the cacheless constant-
    /// input fixed point ([`SoftVqVaeModel::step_infinite_regression`]) of feeding
    /// that silent instrument tick *forever* — so the model learns to sustain rest
    /// indefinitely after setting any instrument, not just for one extra step. Its
    /// shallow (2-3 tick) recurrent `step` chain covers the constant-input silence limit
    /// but not the clock⇄state dynamics of a silent lane over a real forward window — see
    /// the (d2) [`Self::deep_silence_phase`] for that. Runs after the pre-silence set-phase.
    #[config(default = true)]
    pub wide_silence_phase: bool,

    /// (d1) wide-silence target accuracy (0..1), averaged over note-on / note-on-silence /
    /// instrument across the select + infinite-hold ticks. Converge-to-target cadence.
    #[config(default = 0.99)]
    pub wide_silence_phase_acc_target: f32,

    /// Max iterations for the (d1) wide-silence-phase (safety guard). `0` disables it.
    #[config(default = 50)]
    pub wide_silence_phase_max_iters: usize,

    /// Linear LR-warmup length for the (d1) wide-silence-phase, in its own global,
    /// persistent optimizer steps. Same rationale as [`Self::set_phase_warmup_steps`].
    #[config(default = 500)]
    pub wide_silence_phase_warmup_steps: usize,

    /// (d2) synthetic "deep-silence"-phase — enable.
    ///
    /// Focused on **forever-silent, no-instrument** lanes. The (d1) wide-silence phase
    /// covers sustained rest via a 2-3 tick recurrent `step` chain (null → select →
    /// infinite-hold), but that shallow path never exercises the **clock ⇄ state
    /// dynamics over a real forward window** — a silent lane whose clock keeps advancing
    /// tick after tick while the state must keep emitting rest + no-instrument. This
    /// phase closes that gap: it runs **one `forward` iteration in the main-phase mode**
    /// (the chunked/parallel path, sequence length = [`OuterConfig::patch_dim`]) over an
    /// all-rest, no-instrument input (the first — no-instrument — slot of wide-silence)
    /// with the silent notes trained (`note_loss_scale = 1`), the clock advancing every
    /// tick. Runs **after** the wide-silence phase, and like it requires a set-phase
    /// before it (the null→instrument transition must be sharp first). Probe-gated per
    /// epoch like the other synthetic phases; runs **mandatorily before every
    /// checkpoint**. `false` disables it entirely.
    #[config(default = true)]
    pub deep_silence_phase: bool,

    /// (d2) deep-silence probe target accuracy (0..1), averaged over silence gate
    /// specificity and instrument accuracy over the forward window. Below this, the
    /// per-epoch phase runs its single iteration; at/above it, the phase is probe-skipped.
    #[config(default = 0.99)]
    pub deep_silence_phase_acc_target: f32,

    /// Linear LR-warmup length for the (d2) deep-silence-phase, in its own global,
    /// persistent optimizer steps. Same rationale as [`Self::set_phase_warmup_steps`].
    #[config(default = 500)]
    pub deep_silence_phase_warmup_steps: usize,

    /// Elevated accuracy target (0..1) for the two **pre-checkpoint** synthetic phases
    /// (an extra wide-silence then an extra set-phase, run right before each checkpoint
    /// is persisted). Deactivated lanes are never seen by the main phase — only by the
    /// synthetic phases — so at sampled reconstruction/generation they tend to drift into
    /// a spurious instrument and notes. Pushing the saved weights harder on the
    /// constant-input silence/instrument fixed points (a higher bar than the per-epoch
    /// [`Self::wide_silence_phase_acc_target`] / [`Self::instrument_pretrain_acc_target`])
    /// keeps deactivated lanes pinned to clean silence in the checkpoint that
    /// reconstruction and generation actually load. The per-phase iteration caps are
    /// unchanged ([`Self::wide_silence_phase_max_iters`] /
    /// [`Self::instrument_pretrain_max_iters`]); once the model is healthy these top-ups
    /// converge in a handful of iterations.
    #[config(default = 0.995)]
    pub checkpoint_phase_acc_target: f32,

    /// Skip the synthetic instrument phases (b set-phase ×2, d1 wide-silence) for a
    /// growing run of epochs once they sit at their accuracy targets, instead of
    /// paying a full optimizer step every epoch to re-confirm health.
    ///
    /// At the top of each epoch a phase is first checked with a cheap **forward-only
    /// `valid`-backend probe** (no autograd graph, no step). If the probe is at/above
    /// the phase's target, the phase is skipped for `1, 2, 4, …` epochs (doubling,
    /// capped at this value) before the next probe; a probe below target resets it to
    /// running every epoch until it recovers. Within an epoch, if an earlier phase
    /// actually ran (and thus perturbed the shared weights), the later phases are
    /// forced to probe rather than blind-skip, preserving the set→silence→set repair
    /// chain. `0` disables skipping entirely (every phase runs every epoch, as before).
    #[config(default = 8)]
    pub phase_skip_max_epochs: usize,

    /// Optional path to a specific `.mid` file to use as the held-out
    /// **reconstruction sample** (decoded to MIDI at every checkpoint). When set, that
    /// exact song is loaded once at startup and reconstructed every checkpoint, so the
    /// sample is stable and comparable across runs. When `None` (the default), the
    /// first song that happens to stream is captured instead (the original behaviour).
    pub sample_song_path: Option<String>,

    /// Optional **wall-clock runtime cap** for a single process, in seconds. When set,
    /// the training loop finalizes gracefully (right after a checkpoint save) once this
    /// many seconds have elapsed since the process started, returning `Ok` so an outer
    /// `while` loop can relaunch it. This is the mitigation for the long-run RAM leak
    /// (ours or burn's, unknown): periodically restarting the process sheds the leaked
    /// memory, and all run state — model/optim, the global step / LR / tau schedule, and
    /// the per-lane ceiling (persisted to `lane_scores.csv`) — resumes from the latest
    /// checkpoint, so the restart is seamless. The cap is checked at the end of each
    /// checkpoint, so it fires within one `checkpoint_secs` of the limit (keep
    /// `checkpoint_secs` ≤ this). `None` (default) = no cap (run to `num_epochs`).
    pub max_runtime_secs: Option<u64>,

    /// Hunt: probability of parsing one **new** song (discovering its lanes) before a
    /// pick. Governs how fast the lane universe is covered.
    #[config(default = 0.15)]
    pub hunt_explore_eps: f32,

    /// Hunt: exploit sharpness — selection `weight = (base)^beta`. **`0` = uniform**
    /// random access over lanes (the neutral baseline — strictly better than the old
    /// song-blocked uniform loader, which this replaced); `1` = proportional to
    /// loss-score; larger = greedier toward the worst lanes. The main tail-focus lever.
    #[config(default = 2.0)]
    pub hunt_score_beta: f32,

    /// Hunt: capacity (in songs) of the parsed-song LRU cache. One parse serves all of a
    /// song's lanes; the working set is the currently-hunted high-loss songs.
    #[config(default = 4)]
    pub hunt_song_cache: usize,

    /// Hunt: constant added to every lane's base before `^beta` (anti-starvation floor).
    /// Caps the sampling concentration ratio so a fully-learned (score≈0) lane never
    /// decays to weight≈0 and stops being re-checked. Sampler-time only (not stored).
    #[config(default = 1.0)]
    pub hunt_starvation_floor: f32,

    /// Hunt: staleness bonus a lane's score gains per **full lane-corpus epoch** it goes
    /// unvisited (every catalogued lane trained once). The hunter divides it live by the
    /// catalog size to a per-lane-trained rate and ages lanes on the lanes-trained clock
    /// (`epoch × batch_size`; see
    /// [`crate::auto_encoder::lane_score::LaneScores::effective_score`]) — so the value is
    /// corpus-size-independent: `0.25` means an unvisited lane climbs +0.25 per corpus
    /// pass, +0.75 after three. Revives the *specific* lanes that have gone a long time
    /// unvisited, scaled by how stale they are. `0` disables it. Derived from the
    /// persisted `last_seen_step`, so it's restart-safe and never stored.
    #[config(default = 0.0)]
    pub hunt_recency_rate: f32,

    /// Hunt: weight on the **unknown-iteration bonus** (`score += weight × unreached`,
    /// where `unreached = max_iters − reached` is the lane's locked tail at the 85%
    /// frontier; see [`crate::auto_encoder::lane_score::LaneScores::effective_score`]).
    /// A curriculum push toward each lane's first unlearned patch; self-extinguishing as
    /// the frontier unlocks, and `0` on the full-depth sweep. Sampler-time only (not
    /// stored). `0` disables.
    #[config(default = 1.0)]
    pub hunt_unknown_iter_weight: f32,

    /// Batch size of the **unconditional startup lane sweep** (forward-only, on the
    /// non-autodiff `valid` backend, so it builds no autograd graph and uses far less
    /// VRAM than a training step — a larger batch than `batch_size` is fine). The sweep
    /// runs at every training start (≈ every restart) for *both* loaders to (re)build the
    /// full lane catalog from step 0 and refresh every lane's loss score, de-staling the
    /// selection-biased during-training samples. Bigger = faster sweep, more VRAM.
    #[config(default = 6)]
    pub lane_sweep_batch_size: usize,

    /// Run the forward-only lane sweep **at training start** (so, once per restart under
    /// the RAM-leak loop). `true` (default) seeds the catalog + every lane's loss score
    /// from step 0; `false` skips it (the sweep is slow on the full corpus — disable it,
    /// or pair with [`Self::lane_sweep_limit`], if startup latency matters and the
    /// uniform loader / hunter can rebuild the catalog incrementally instead).
    #[config(default = true)]
    pub lane_sweep_initial: bool,

    /// Also run the lane sweep **at every checkpoint** (in addition to / instead of the
    /// startup one). `false` sweeps only at start. Enable to keep the unbiased
    /// `lane_sweep_*` ceiling fresh during a long single process, at the cost of one
    /// forward-only corpus pass per checkpoint — usually only worth it with a
    /// [`Self::lane_sweep_limit`] so each pass is cheap.
    #[config(default = true)]
    pub lane_sweep_at_checkpoint: bool,

    /// Cap on how many **songs** a single sweep reads/processes. `None` (default) sweeps
    /// the whole corpus; `Some(n)` visits only the first `n` of the seed-shuffled song
    /// order (see [`Self::lane_sweep_seed`]) — a cheaper partial sweep whose catalog/score
    /// coverage the uniform loader / hunter fill in over time.
    pub lane_sweep_limit: Option<usize>,

    /// Seed for the sweep's song-order shuffle. **Reset to this same value on every sweep**
    /// (startup and each checkpoint), so a [`Self::lane_sweep_limit`]ed sweep always visits
    /// the *same* subset of songs in the *same* order across restarts — making partial
    /// sweeps reproducible rather than drifting over a different subset each time.
    #[config(default = 0)]
    pub lane_sweep_seed: u64,
}

/// Auto-encoder training: persist the configs, set up the devices, then hand off to
/// the decomposed epoch driver in [`trainer`] (see `trainer::run_training` — the
/// `Env`/`TrainerState` split and the per-epoch methods live there).
pub async fn train(
    training_config: TrainingConfig,
    model_config: SoftVqVaeConfig,
    train_device: Device,
    app_args: &AppArgs,
) -> crate::Result<()> {
    let config = training_config;
    // persist the configs into the artifacts directory.
    app_args.save_training_config(&config);
    app_args.save_model_config(&model_config);

    // tensorboard run directory under the artifacts directory, stage-prefixed
    // (`ae-tensorboard/`) so the AE and AR runs log to separate dirs.
    let log_dir = app_args
        .artifacts_path
        .join(format!("{}tensorboard", app_args.prefix()));
    std::fs::create_dir_all(&log_dir).ok();

    // Data tensors are built on a non-autodiff device (flex/CPU) and transferred
    // to the autodiff `train_device` for the model (Burn's cross-backend path).
    let mut device = Device::flex();
    crate::utils::device::configure_dtype(&mut device);
    device.seed(config.seed);
    let rng = ChaCha8Rng::seed_from_u64(config.seed);

    // The AE's sole lane loader is the loss-hunting `LaneHunter` (spawned inside
    // `run_training`): it selects individual lanes across the whole corpus and parses
    // the songs they need (LRU-cached). `hunt_score_beta = 0` recovers
    // uniform-over-lanes selection, so the old song-streaming uniform loader is gone.
    // (The shared `midi_reader_worker` / `mini_epoch_builder_worker` live on for the AR
    // trainer, `infer`, and the sanity dumps — a different, song-streaming pipeline.)

    // actual training code
    let () = tokio::task::block_in_place(|| {
        trainer::run_training(
            &config,
            &model_config,
            &train_device,
            app_args,
            &log_dir,
            &device,
            rng,
        )
    });

    Ok(())
}

/// Auto-encoder inference: reconstruct `items` songs from the corpus into
/// `<artifacts>/inference/song-{k}/` as `.mid`, using the trained model loaded
/// from the artifacts directory.
pub async fn infer(
    training_config: TrainingConfig,
    model_config: SoftVqVaeConfig,
    mut device: Device,
    app_args: &AppArgs,
    items: usize,
) -> crate::Result<()> {
    let config = training_config;
    crate::utils::device::configure_dtype(&mut device);
    device.seed(config.seed);
    let rng = ChaCha8Rng::seed_from_u64(config.seed);

    let (songs_tx, songs_rx): (
        async_channel::Sender<ChannelsNotes>,
        async_channel::Receiver<ChannelsNotes>,
    ) = async_channel::bounded::<ChannelsNotes>(2);
    let midi_reader_handle = tokio::spawn(midi_reader_worker(
        config.note_sequence_config.clone(),
        config.outer_io.clone(),
        rng.clone(),
        false,
        false,
        songs_tx,
    ));
    let () = tokio::task::block_in_place(move || {
        let mut rng = rng;
        let model: SoftVqVaeModel = app_args
            .load_model(&model_config, &device)
            .expect("no trained auto-encoder model found in the artifacts directory");
        for k in 0..items {
            // Reconstruct from the raw musical-step `ChannelsNotes` (the reconstruct path
            // does its own per-lane stack expansion, matching training) — no
            // `mini_epoch_builder_worker` (which prepends the pre-stack null/instrument
            // lead-in the V2 AE never sees).
            let channels_notes = match tokio::runtime::Handle::current()
                .block_on(async { songs_rx.recv().await })
            {
                Ok(c) => c,
                Err(_) => break,
            };
            let out_dir = app_args.artifacts_path.join(format!("inference/song-{k}"));
            crate::utils::auto_encode::reconstruct_song(
                &model,
                &model_config,
                &channels_notes,
                &config.outer_io,
                &config.note_sequence_config,
                &device,
                &out_dir,
                &mut rng,
            );
            log::info!("saved reconstruction to {out_dir:?}");
        }
    });
    midi_reader_handle.abort();

    Ok(())
}
